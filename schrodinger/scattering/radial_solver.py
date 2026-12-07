"""
Partial Wave Radial Scattering Solver & Phase Shift Extraction (Milestone 35).

Solves the radial scattering Schrödinger equation for each partial wave l >= 0:
    u_l''(r) = g_l(r) * u_l(r),
    g_l(r)   = l*(l + 1)/r^2 + (2*mu / hbar^2) * V(r) - k^2

Features:
  - Regular origin startup u_l(r) ~ r^(l + 1) avoiding the centrifugal singularity
  - 4th-order Numerov radial integration on uniform grids aligned with any step
    discontinuities in V(r) (with exact continuous u, u' transfer across step edges)
  - Exact closed-form analytical shortcuts available for cross-checking piecewise-
    constant spherical wells/barriers (never bypassing numerical solver verification)
  - Two independent, zero-safe phase-shift matching schemes:
      1. 'log_derivative' (default): Wronskian matching using u(R) and 4th-order u'(R)
         tan(delta_l) = [k*u(R)*j_hat'(kR) - u'(R)*j_hat(kR)]
                      / [k*u(R)*n_hat'(kR) - u'(R)*n_hat(kR)]
      2. 'two_point': Quarter-wavelength separated asymptotic wavefunction matching
  - Normalized asymptotic amplitude A_l = 1 so u_l(r) ~ cos(delta_l) j_hat_l(kr) - sin(delta_l) n_hat_l(kr).
"""

from dataclasses import dataclass
import math
from typing import Literal, Optional, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NumericalInstabilityError
from schrodinger.logging_config import emit_numerical_warning, get_logger
from .bessel import SphericalBesselEngine
from .foundation import ScatteringKinematics
from .potentials import (
    ScatteringPotential,
    SphericalBarrierPotential,
    SphericalWellScatteringPotential,
    wrap_radial_potential_for_scattering
)


_logger = get_logger("scattering.radial_solver")
MatchingMethod = Literal["log_derivative", "two_point"]


@dataclass(frozen=True)
class RadialScatteringConfig:
    """Numerical configuration for partial-wave radial integration and phase extraction."""
    r_match: Optional[float] = None
    step_size: Optional[float] = None
    points_per_wavelength: int = 80
    min_steps: int = 400
    max_steps: int = 25000
    matching_method: MatchingMethod = "log_derivative"
    asymptotic_tail_tol: float = 1e-3

    def __post_init__(self) -> None:
        if self.r_match is not None and (not math.isfinite(self.r_match) or self.r_match <= 0.0):
            raise InvalidPhysicalParameterError(f"r_match must be finite and > 0. Got: {self.r_match}.")
        if self.step_size is not None and (not math.isfinite(self.step_size) or self.step_size <= 0.0):
            raise InvalidPhysicalParameterError(f"step_size must be finite and > 0. Got: {self.step_size}.")
        if self.matching_method not in ("log_derivative", "two_point"):
            raise InvalidPhysicalParameterError(
                f"matching_method must be 'log_derivative' or 'two_point'. Got: '{self.matching_method}'."
            )


@dataclass(frozen=True)
class PartialWaveRadialResult:
    """Complete radial scattering solution and extracted phase shift for a single partial wave l."""
    l: int
    energy: float
    wave_number: float
    phase_shift: float                 # Principal delta_l in (-pi/2, pi/2] (or unwrapped across sweeps)
    r_grid: np.ndarray                 # Radial coordinates [0, r_end]
    u_l: np.ndarray                    # Asymptotically normalized u_l(r) = r R_l(r)
    R_l: np.ndarray                    # Physical partial wave R_l(r) = u_l(r) / r
    r_match: float
    matching_method: str
    wronskian_check_error: float       # |W[j_hat, n_hat](k*r_match) - 1|
    asymptotic_potential_ratio: float  # |V(r_match)| / E
    matching_consistency_diff: float   # |delta_log_deriv - delta_two_point| modulo pi


class RadialScatteringSolver:
    """4th-order Numerov radial scattering integrator with zero-safe asymptotic matching."""

    @staticmethod
    def _choose_step_and_rmatch(
        potential: ScatteringPotential,
        kin: ScatteringKinematics,
        config: RadialScatteringConfig
    ) -> Tuple[float, float, float]:
        """Determines matching radius R_match, integration endpoint R_end, and uniform step h."""
        k = kin.wave_number
        r_m = float(config.r_match) if config.r_match is not None else float(potential.recommended_matching_radius)
        # Ensure k * r_m is large enough for accurate spherical Neumann evaluation at high l
        r_m = max(r_m, 1.5 / k)

        # Extra tail buffer (~ 1/2 wavelength) beyond r_match for 4th-order derivative & two-point matching
        quarter_wave = math.pi / (2.0 * k)
        r_end = r_m + max(1.25 * quarter_wave, 0.25 * r_m)

        if config.step_size is not None:
            h = float(config.step_size)
        else:
            h_wave = (2.0 * math.pi / k) / float(config.points_per_wavelength)
            h_range = potential.interaction_range / 40.0
            h_min_grid = r_end / float(config.min_steps)
            h = min(h_wave, h_range, h_min_grid)

        n_steps = int(math.ceil(r_end / h))
        if n_steps > config.max_steps:
            h = r_end / float(config.max_steps)
        return r_m, r_end, h

    @staticmethod
    def _eval_g(
        r: np.ndarray,
        l: int,
        potential: ScatteringPotential,
        kin: ScatteringKinematics
    ) -> np.ndarray:
        """Evaluates g_l(r) = l(l+1)/r^2 + (2*mu / hbar^2)*V(r) - k^2 for r > 0."""
        v_vals = np.asarray(potential.evaluate(r), dtype=np.float64)
        factor = (2.0 * kin.reduced_mass) / (kin.hbar ** 2)
        cent = (float(l * (l + 1)) / (r * r)) if l > 0 else 0.0
        return cent + factor * v_vals - (kin.wave_number ** 2)

    @classmethod
    def _integrate_numerov_segment(
        cls,
        r_seg: np.ndarray,
        g_seg: np.ndarray,
        u0: float,
        u1: float
    ) -> np.ndarray:
        """
        4th-order Numerov recurrence on uniform segment r_seg (step h):
            (1 - h^2/12 g_{i+1}) u_{i+1} = (2 + 5 h^2/6 g_i) u_i - (1 - h^2/12 g_{i-1}) u_{i-1}.
        Includes dynamic rescaling guards to avoid overflow for very large centrifugal barriers.
        """
        n = r_seg.size
        u = np.zeros(n, dtype=np.float64)
        u[0] = u0
        u[1] = u1
        h = float(r_seg[1] - r_seg[0])
        h2_12 = (h * h) / 12.0

        for i in range(1, n - 1):
            c_prev = 1.0 - h2_12 * g_seg[i - 1]
            c_curr = 2.0 + 10.0 * h2_12 * g_seg[i]
            c_next = 1.0 - h2_12 * g_seg[i + 1]
            if abs(c_next) < 1e-15:
                raise NumericalInstabilityError("Numerov denominator vanished; reduce radial step_size.")
            u_next = (c_curr * u[i] - c_prev * u[i - 1]) / c_next
            u[i + 1] = u_next
            if abs(u_next) > 1e120:
                u[:i + 2] *= 1e-120
        return u

    @staticmethod
    def _derivative_five_point(u: np.ndarray, idx: int, h: float) -> float:
        """4th-order centered finite-difference derivative u'(r_idx) (falls back to 2nd-order near edges)."""
        if 2 <= idx <= u.size - 3:
            return float((-u[idx + 2] + 8.0 * u[idx + 1] - 8.0 * u[idx - 1] + u[idx - 2]) / (12.0 * h))
        if 1 <= idx <= u.size - 2:
            return float((u[idx + 1] - u[idx - 1]) / (2.0 * h))
        return float((u[1] - u[0]) / h) if idx == 0 else float((u[-1] - u[-2]) / h)

    @classmethod
    def _integrate_radial(
        cls,
        l: int,
        potential: ScatteringPotential,
        kin: ScatteringKinematics,
        r_end: float,
        h: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integrates u_l''(r) = g_l(r) u_l(r) from r = 0 to r_end with regular origin
        behavior u_l(r) ~ r^(l+1) and exact boundary-aligned treatment of step discontinuities.
        """
        discs = [d for d in potential.discontinuity_radii if 0.0 < d < r_end]
        # Snap grid cleanly so every discontinuity (if single step well/barrier) sits on a grid node
        if len(discs) == 1:
            d0 = discs[0]
            n_in = max(20, int(round(d0 / h)))
            h_eff = d0 / float(n_in)
            n_out = max(20, int(math.ceil((r_end - d0) / h_eff)))
            n_tot = n_in + n_out
            r_grid = np.linspace(0.0, n_tot * h_eff, n_tot + 1)

            # Segment 1: [0, d0] evaluated strictly inside potential (r < d0)
            r_in_pos = r_grid[1:n_in + 1].copy()
            # Evaluate potential just left of d0 for the boundary node inside segment 1
            r_eval_in = r_in_pos.copy()
            r_eval_in[-1] = d0 - 1e-12 * h_eff
            g_in_pos = cls._eval_g(r_eval_in, l, potential, kin)

            # Regular origin startup: u(0) = 0, u(h) = h^(l+1), u(2h) via Taylor/RK4 startup
            # For l = 0, u(r) = r * (1 + g(0)*r^2/6 + ...); for l >= 1, u(r) = r^(l+1) * (1 + O(r^2))
            u_in = np.zeros(n_in + 1, dtype=np.float64)
            u_in[0] = 0.0
            u_in[1] = 1.0
            # Local power-law ratio u(2h)/u(h) with leading potential/energy correction
            v_h = float(potential.evaluate(0.5 * h_eff))
            k2_eff = (kin.wave_number ** 2) - (2.0 * kin.reduced_mass / (kin.hbar ** 2)) * v_h
            # Exact Taylor series for spherical Bessel j_l(sqrt(k2_eff)*r):
            # u(r) ~ r^(l+1) * [1 - k2_eff * r^2 / (2*(2l+3)) + k2_eff^2 * r^4 / (8*(2l+3)*(2l+5))]
            c2 = -k2_eff / (2.0 * (2 * l + 3))
            c4 = (k2_eff ** 2) / (8.0 * (2 * l + 3) * (2 * l + 5))
            f1 = 1.0 + c2 * (h_eff ** 2) + c4 * (h_eff ** 4)
            f2 = 1.0 + c2 * ((2.0 * h_eff) ** 2) + c4 * ((2.0 * h_eff) ** 4)
            u_in[2] = (2.0 ** (l + 1)) * (f2 / f1)

            # Numerov from index 2 onward inside [0, d0]
            h2_12 = (h_eff * h_eff) / 12.0
            for i in range(2, n_in):
                c_prev = 1.0 - h2_12 * g_in_pos[i - 2]
                c_curr = 2.0 + 10.0 * h2_12 * g_in_pos[i - 1]
                c_next = 1.0 - h2_12 * g_in_pos[i]
                u_in[i + 1] = (c_curr * u_in[i] - c_prev * u_in[i - 1]) / c_next
                if abs(u_in[i + 1]) > 1e120:
                    u_in[:i + 2] *= 1e-120

            # Compute left derivative u'(d0-) to 4th order using one-sided backward difference
            u_d0 = u_in[n_in]
            up_d0 = (25.0 * u_in[n_in] - 48.0 * u_in[n_in - 1] + 36.0 * u_in[n_in - 2]
                     - 16.0 * u_in[n_in - 3] + 3.0 * u_in[n_in - 4]) / (12.0 * h_eff)

            # Segment 2: [d0, r_end] outside discontinuity (r >= d0)
            r_out = r_grid[n_in:]
            g_out = cls._eval_g(r_out, l, potential, kin)
            # 4th-order RK4 single step from d0 to d0 + h_eff using exact (u_d0, up_d0)
            u_out_1 = cls._rk4_single_step(d0, u_d0, up_d0, h_eff, l, potential, kin)
            u_out = cls._integrate_numerov_segment(r_out, g_out, u_d0, u_out_1)

            u_full = np.concatenate([u_in[:-1], u_out])
            return r_grid, u_full

        # Smooth potential on [0, r_end]
        n_tot = max(40, int(math.ceil(r_end / h)))
        h_eff = r_end / float(n_tot)
        r_grid = np.linspace(0.0, r_end, n_tot + 1)
        g_pos = cls._eval_g(r_grid[1:], l, potential, kin)

        u = np.zeros(n_tot + 1, dtype=np.float64)
        u[0] = 0.0
        u[1] = 1.0

        # Regular origin series startup (handles both nonsingular potentials and 1/r Yukawa cusp)
        if potential.is_singular_at_origin:
            # For V(r) ~ g_c / r near r = 0: u_l(r) ~ r^(l+1) * [1 + (mu*g_c / (hbar^2*(l+1))) * r + O(r^2)]
            r_s = 0.5 * h_eff
            g_c = float(potential.evaluate(r_s)) * r_s
            c1 = (kin.reduced_mass * g_c) / ((kin.hbar ** 2) * (l + 1.0))
            f1 = 1.0 + c1 * h_eff
            f2 = 1.0 + c1 * (2.0 * h_eff)
            u[2] = (2.0 ** (l + 1)) * (f2 / f1)
        else:
            v0 = float(potential.evaluate(0.5 * h_eff))
            k2_eff = (kin.wave_number ** 2) - (2.0 * kin.reduced_mass / (kin.hbar ** 2)) * v0
            c2 = -k2_eff / (2.0 * (2 * l + 3))
            c4 = (k2_eff ** 2) / (8.0 * (2 * l + 3) * (2 * l + 5))
            f1 = 1.0 + c2 * (h_eff ** 2) + c4 * (h_eff ** 4)
            f2 = 1.0 + c2 * ((2.0 * h_eff) ** 2) + c4 * ((2.0 * h_eff) ** 4)
            u[2] = (2.0 ** (l + 1)) * (f2 / f1)

        h2_12 = (h_eff * h_eff) / 12.0
        for i in range(2, n_tot):
            c_prev = 1.0 - h2_12 * g_pos[i - 2]
            c_curr = 2.0 + 10.0 * h2_12 * g_pos[i - 1]
            c_next = 1.0 - h2_12 * g_pos[i]
            u[i + 1] = (c_curr * u[i] - c_prev * u[i - 1]) / c_next
            if abs(u[i + 1]) > 1e120:
                u[:i + 2] *= 1e-120

        return r_grid, u

    @classmethod
    def _rk4_single_step(
        cls,
        r0: float,
        u0: float,
        up0: float,
        h: float,
        l: int,
        potential: ScatteringPotential,
        kin: ScatteringKinematics
    ) -> float:
        """One 4th-order Runge-Kutta step for u'' = g(r) u across a discontinuity boundary."""
        def _g_scalar(rv: float) -> float:
            return float(cls._eval_g(np.array([rv], dtype=np.float64), l, potential, kin)[0])

        g0 = _g_scalar(r0 + 1e-12 * h)
        gm = _g_scalar(r0 + 0.5 * h)
        g1 = _g_scalar(r0 + h)

        k1_u, k1_p = up0, g0 * u0
        k2_u, k2_p = up0 + 0.5 * h * k1_p, gm * (u0 + 0.5 * h * k1_u)
        k3_u, k3_p = up0 + 0.5 * h * k2_p, gm * (u0 + 0.5 * h * k2_u)
        k4_u, k4_p = up0 + h * k3_p, g1 * (u0 + h * k3_u)
        return float(u0 + (h / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u))

    @staticmethod
    def analytical_spherical_well_phase_shift(
        l: int,
        depth: float,
        radius: float,
        kin: ScatteringKinematics
    ) -> float:
        """Exact analytical phase shift delta_l for an attractive spherical well V(r) = -depth (r < radius)."""
        k = kin.wave_number
        kappa = math.sqrt(k * k + (2.0 * kin.reduced_mass * depth) / (kin.hbar ** 2))
        x_in = kappa * radius
        x_out = k * radius

        u_a, du_dx_in = SphericalBesselEngine.riccati_j(l, x_in)
        up_a = kappa * du_dx_in

        jh, djh = SphericalBesselEngine.riccati_j(l, x_out)
        nh, dnh = SphericalBesselEngine.riccati_n(l, x_out)
        num = k * u_a * djh - up_a * jh
        den = k * u_a * dnh - up_a * nh
        return float(math.atan(num / den)) if abs(den) > 1e-30 else (0.5 * math.pi if num >= 0 else -0.5 * math.pi)

    @staticmethod
    def analytical_spherical_barrier_phase_shift(
        l: int,
        height: float,
        radius: float,
        kin: ScatteringKinematics
    ) -> float:
        """Exact analytical phase shift delta_l for a repulsive spherical barrier V(r) = +height (r < radius)."""
        from scipy import special
        k = kin.wave_number
        x_out = k * radius
        diff = kin.energy - height
        if abs(diff) <= 1e-14 * max(kin.energy, 1.0):
            # Threshold E == V_0: u_l(r) = r^(l+1), u_l'(a) / u_l(a) = (l+1)/a
            u_a = 1.0
            up_a = float(l + 1) / radius
        elif diff > 0.0:
            q = math.sqrt(2.0 * kin.reduced_mass * diff) / kin.hbar
            u_a, du_dx = SphericalBesselEngine.riccati_j(l, q * radius)
            up_a = q * du_dx
        else:
            kap = math.sqrt(2.0 * kin.reduced_mass * (-diff)) / kin.hbar
            x_in = kap * radius
            # Modified spherical Bessel i_l(x): u_l(r) = x * i_l(x)
            il = float(special.spherical_in(l, x_in, derivative=False))
            dil = float(special.spherical_in(l, x_in, derivative=True))
            u_a = x_in * il
            up_a = kap * (il + x_in * dil)

        jh, djh = SphericalBesselEngine.riccati_j(l, x_out)
        nh, dnh = SphericalBesselEngine.riccati_n(l, x_out)
        num = k * u_a * djh - up_a * jh
        den = k * u_a * dnh - up_a * nh
        return float(math.atan(num / den)) if abs(den) > 1e-30 else (0.5 * math.pi if num >= 0 else -0.5 * math.pi)

    @classmethod
    def solve_partial_wave(
        cls,
        l: int,
        potential: ScatteringPotential,
        kin: ScatteringKinematics,
        config: Optional[RadialScatteringConfig] = None
    ) -> PartialWaveRadialResult:
        """Integrates partial wave l and extracts its elastic phase shift delta_l."""
        pot = wrap_radial_potential_for_scattering(potential)
        if not pot.is_short_range:
            raise InvalidPhysicalParameterError(
                f"Potential '{pot.name}' is marked long-range and cannot use free-wave short-range matching."
            )
        if isinstance(l, bool) or not isinstance(l, (int, np.integer)) or int(l) < 0:
            raise InvalidPhysicalParameterError(f"Partial wave l must be an integer >= 0. Got: {l!r}.")
        li = int(l)
        cfg = config if config is not None else RadialScatteringConfig()

        r_match, r_end, h_est = cls._choose_step_and_rmatch(pot, kin, cfg)
        tail_ok, tail_ratio = pot.validate_asymptotic_decay(r_match, kin.energy, tol=cfg.asymptotic_tail_tol)
        if not tail_ok:
            emit_numerical_warning(
                _logger,
                f"Potential '{pot.name}' has |V(r_match)|/E = {tail_ratio:.3e} > {cfg.asymptotic_tail_tol:.1e} "
                f"at r_match={r_match:.3g}; consider increasing r_match."
            )

        r_grid, u_raw = cls._integrate_radial(li, pot, kin, r_end, h_est)
        h_actual = float(r_grid[1] - r_grid[0])
        k = kin.wave_number

        # Locate matching index strictly at or just past r_match (away from any discontinuity)
        idx_m = int(np.searchsorted(r_grid, r_match))
        idx_m = max(3, min(r_grid.size - 4, idx_m))
        if pot.discontinuity_radii:
            for d_r in pot.discontinuity_radii:
                if abs(r_grid[idx_m] - d_r) < 3.0 * h_actual:
                    idx_m = min(r_grid.size - 4, int(np.searchsorted(r_grid, d_r)) + 4)
        r_m_eff = float(r_grid[idx_m])

        # Method 1: Zero-safe Wronskian / log-derivative matching
        u_m = float(u_raw[idx_m])
        up_m = cls._derivative_five_point(u_raw, idx_m, h_actual)
        jh, djh = SphericalBesselEngine.riccati_j(li, k * r_m_eff)
        nh, dnh = SphericalBesselEngine.riccati_n(li, k * r_m_eff)
        w_err = abs((jh * dnh - djh * nh) - 1.0)

        num_w = k * u_m * djh - up_m * jh
        den_w = k * u_m * dnh - up_m * nh
        delta_wronskian = math.atan(num_w / den_w) if abs(den_w) > 1e-30 else (0.5 * math.pi if num_w >= 0 else -0.5 * math.pi)

        # Method 2: Quarter-wavelength separated two-point direct wavefunction matching
        qw_steps = max(2, int(round((math.pi / (2.0 * k)) / h_actual)))
        idx_2 = min(r_grid.size - 2, idx_m + qw_steps)
        r2 = float(r_grid[idx_2])
        u2 = float(u_raw[idx_2])
        jh2, _ = SphericalBesselEngine.riccati_j(li, k * r2)
        nh2, _ = SphericalBesselEngine.riccati_n(li, k * r2)
        num_2p = u2 * jh - u_m * jh2
        den_2p = u2 * nh - u_m * nh2
        delta_two_pt = math.atan(num_2p / den_2p) if abs(den_2p) > 1e-30 else (0.5 * math.pi if num_2p >= 0 else -0.5 * math.pi)

        # Principal difference modulo pi
        raw_diff = abs(delta_wronskian - delta_two_pt) % math.pi
        consistency_diff = min(raw_diff, math.pi - raw_diff)

        delta = delta_wronskian if cfg.matching_method == "log_derivative" else delta_two_pt

        # Normalize asymptotic amplitude A_l -> 1 using zero-safe Wronskian magnitude:
        # |A_l| = sqrt((num_w/k)^2 + (den_w/k)^2) since num_w = A*k*sin(delta), den_w = A*k*cos(delta)
        amp = math.hypot(num_w, den_w) / k
        if amp <= 1e-30:
            raise NumericalInstabilityError("Extracted asymptotic scattering amplitude vanished.")
        # Match sign so A_l > 0 in cos(delta) j_hat - sin(delta) n_hat
        sign_check = (den_w * math.cos(delta) + num_w * math.sin(delta))
        if sign_check < 0.0:
            amp = -amp
        u_norm = u_raw / amp

        # Physical R_l(r) = u_l(r) / r with exact L'Hôpital origin value for l = 0
        R_norm = np.zeros_like(u_norm)
        R_norm[1:] = u_norm[1:] / r_grid[1:]
        if li == 0:
            R_norm[0] = (-3.0 * u_norm[0] + 4.0 * u_norm[1] - u_norm[2]) / (2.0 * h_actual)
        else:
            R_norm[0] = 0.0

        return PartialWaveRadialResult(
            l=li,
            energy=kin.energy,
            wave_number=k,
            phase_shift=float(delta),
            r_grid=r_grid,
            u_l=u_norm,
            R_l=R_norm,
            r_match=r_m_eff,
            matching_method=cfg.matching_method,
            wronskian_check_error=float(w_err),
            asymptotic_potential_ratio=float(tail_ratio),
            matching_consistency_diff=float(consistency_diff)
        )
