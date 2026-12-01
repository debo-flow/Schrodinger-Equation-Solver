"""
Boundary Reflection Analysis, CAP Parameter Sweeps, and Open-Boundary Quantum
Scattering Engine (separating physical scattering from artificial boundary reflection).
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.adaptive.grid import GridManager, NonUniformGrid
from schrodinger.fem.assembly import FEMPotentialLike
from schrodinger.potentials import BarrierPotential, FreeParticle, StepPotential
from .types import BoundaryConditionManager, BoundarySide, OpenQuantumDomain
from .absorbing import AbsorberLike, AbsorbingBoundaryEngine, CAPProfileType
from .dynamics import OpenBoundaryTDSEConfig, OpenBoundaryTDSEResult, OpenBoundaryTDSESolver


def exact_free_gaussian_wavepacket(
    x: np.ndarray,
    t: float,
    x0: float,
    k0: float,
    sigma0: float,
    mass: float = 1.0,
    hbar: float = 1.0
) -> np.ndarray:
    """Exact analytical free-space 1D Gaussian wavepacket psi_free(x, t) for reflection reference."""
    x_arr = np.asarray(x, dtype=np.float64)
    alpha = 1.0 + 1j * (hbar * t) / (2.0 * mass * sigma0 * sigma0)
    xc = x0 + (hbar * k0 / mass) * t
    pref = (1.0 / ((2.0 * math.pi * sigma0 * sigma0) ** 0.25)) / np.sqrt(alpha)
    phase_global = np.exp(1j * (k0 * (x_arr - x0) - 0.5 * (hbar * k0 * k0 / mass) * t))
    env = np.exp(-((x_arr - xc) ** 2) / (4.0 * sigma0 * sigma0 * alpha))
    return (pref * phase_global * env).astype(np.complex128)


def exact_barrier_transmission_plane_wave(energy: float, height: float, width: float, mass: float = 1.0, hbar: float = 1.0) -> float:
    """Exact stationary plane-wave transmission T(E) through a rectangular barrier."""
    if energy <= 1e-14:
        return 0.0
    if abs(energy - height) < 1e-10:
        k = math.sqrt(2.0 * mass * energy) / hbar
        return 1.0 / (1.0 + 0.25 * (k * width) ** 2)
    if energy < height:
        kap = math.sqrt(2.0 * mass * (height - energy)) / hbar
        kl = kap * width
        if kl > 300.0:
            return 0.0
        sh = math.sinh(kl)
        return 1.0 / (1.0 + (height ** 2 * sh * sh) / (4.0 * energy * (height - energy)))
    q = math.sqrt(2.0 * mass * (energy - height)) / hbar
    sn = math.sin(q * width)
    return 1.0 / (1.0 + (height ** 2 * sn * sn) / (4.0 * energy * (energy - height)))


def exact_step_reflection_plane_wave(energy: float, step_height: float) -> float:
    """Exact stationary plane-wave reflection R(E) from a step V(x) = step_height * Theta(x)."""
    if energy <= step_height:
        return 1.0
    r_amp = (math.sqrt(energy) - math.sqrt(energy - step_height)) / (math.sqrt(energy) + math.sqrt(energy - step_height))
    return float(r_amp * r_amp)


def wavepacket_averaged_transmission(
    k0: float,
    sigma0: float,
    t_of_energy: Callable[[float], float],
    mass: float = 1.0,
    hbar: float = 1.0
) -> float:
    """
    Computes exact momentum-weighted transmission <T> = integral |phi(k)|^2 T(E(k)) dk
    over the right-moving momentum components k > 0 of a Gaussian wavepacket.
    """
    dk_sig = 1.0 / (2.0 * sigma0)
    k_lo = max(1e-5, k0 - 6.0 * dk_sig)
    k_hi = k0 + 6.0 * dk_sig
    ks = np.linspace(k_lo, k_hi, 601)
    # |phi(k)|^2 = sqrt(2 * sigma0^2 / pi) * exp(-2 * sigma0^2 * (k - k0)^2)
    weights = np.sqrt(2.0 * sigma0 * sigma0 / math.pi) * np.exp(-2.0 * sigma0 * sigma0 * ((ks - k0) ** 2))
    t_vals = np.array([t_of_energy(0.5 * (hbar * k) ** 2 / mass) for k in ks], dtype=np.float64)
    norm_w = float(np.trapezoid(weights, ks))
    return float(np.trapezoid(weights * t_vals, ks) / max(norm_w, 1e-15))


@dataclass
class BoundaryReflectionReport:
    """Quantitative audit of artificial boundary reflection vs. absorption efficiency."""
    label: str
    absorber_type: str
    reflected_probability_in_physical: float     # Final P_phys(t_end) after packet should have exited
    free_reference_l2_reflection: float          # ||psi_num - psi_free||^2 on physical domain
    absorbed_probability: float
    remaining_probability: float
    absorption_efficiency: float                 # Absorbed / (1 - analytical_tail)
    max_probability_balance_error: float
    is_numerically_stable: bool
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BoundaryReflectionAnalyzer:
    """
    Measures artificial boundary reflection using an exact free-space Gaussian reference
    on the physical region [phys_min, phys_max].
    """

    @staticmethod
    def measure_reflection(
        label: str,
        physical_x_min: float,
        physical_x_max: float,
        absorber: AbsorberLike,
        x0: float = 0.0,
        k0: float = 3.5,
        sigma0: float = 0.8,
        dx_target: float = 0.08,
        dt: float = 5e-3,
        t_end: Optional[float] = None,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> Tuple[BoundaryReflectionReport, OpenBoundaryTDSEResult]:
        if absorber is not None:
            dom = absorber.domain
        else:
            dom = OpenQuantumDomain(physical_x_min, physical_x_max, 0.0, 0.0)

        n_cells = max(24, int(round(dom.total_length / dx_target)))
        grid = GridManager.create_uniform(dom.total_x_min, dom.total_x_max, num_cells=n_cells)
        vg = (hbar * abs(k0)) / mass
        # Choose t_end so free packet center travels well past the physical boundary
        t_final = float(t_end) if t_end is not None else max(2.0, ((physical_x_max - x0) + 4.5 * sigma0) / max(vg, 0.5))

        solver = OpenBoundaryTDSESolver(mass=mass, hbar=hbar)
        psi0 = solver.gaussian_wavepacket(grid, x0=x0, k0=k0, sigma0=sigma0)
        res = solver.propagate(
            grid, psi0, FreeParticle(),
            config=OpenBoundaryTDSEConfig(dt=dt, t_end=t_final, save_every=max(1, int(round(t_final / (20 * dt))))),
            absorber=absorber, domain=dom
        )

        # Independent free-space analytical reference on the physical domain
        x = grid.x.astype(np.float64)
        w = grid.dual_weights.astype(np.float64)
        p_mask = dom.physical_mask(x)
        psi_free = exact_free_gaussian_wavepacket(x, t_final, x0=x0, k0=k0, sigma0=sigma0, mass=mass, hbar=hbar)
        psi_num = res.states[-1]
        free_tail_prob = float(np.sum(w[p_mask] * (np.abs(psi_free[p_mask]) ** 2)))
        ref_l2_refl = float(np.sum(w[p_mask] * (np.abs(psi_num[p_mask] - psi_free[p_mask]) ** 2)))

        exited_expected = max(1.0 - free_tail_prob, 1e-12)
        eff = min(1.0, max(0.0, res.final_absorbed_probability / exited_expected))

        report = BoundaryReflectionReport(
            label=label,
            absorber_type=res.absorber_type,
            reflected_probability_in_physical=res.final_physical_probability,
            free_reference_l2_reflection=ref_l2_refl,
            absorbed_probability=res.final_absorbed_probability,
            remaining_probability=res.final_remaining_probability,
            absorption_efficiency=eff,
            max_probability_balance_error=res.max_balance_error,
            is_numerically_stable=res.is_numerically_stable,
            elapsed_seconds=res.elapsed_seconds
        )
        return report, res


@dataclass
class CAPSweepPoint:
    """Single point in a CAP width/strength/profile parameter sweep."""
    profile_type: str
    absorber_width: float
    strength: float
    wavepacket_energy: float
    reflection_error: float
    absorbed_probability: float
    remaining_probability: float
    max_balance_error: float
    is_stable: bool
    elapsed_seconds: float


@dataclass
class CAPParameterSweepReport:
    """Structured CAP parameter study highlighting the reflection vs. strength/width trade-off."""
    wavepacket_energy: float
    points: List[CAPSweepPoint]
    best_point: CAPSweepPoint


class CAPParameterAnalyzer:
    """Performs reproducible CAP parameter sweeps over absorber widths, strengths, and profiles."""

    @staticmethod
    def sweep(
        widths: Sequence[float] = (2.0, 4.0),
        strengths: Sequence[float] = (0.5, 2.0, 8.0),
        profile_types: Sequence[CAPProfileType] = (CAPProfileType.POLYNOMIAL, CAPProfileType.SMOOTH_RAMP),
        physical_x_min: float = -6.0,
        physical_x_max: float = 6.0,
        x0: float = 0.0,
        k0: float = 3.5,
        sigma0: float = 0.8,
        dx_target: float = 0.1,
        dt: float = 6e-3
    ) -> CAPParameterSweepReport:
        energy = 0.5 * (k0 ** 2) + 1.0 / (8.0 * sigma0 * sigma0)
        pts: List[CAPSweepPoint] = []
        for prof in profile_types:
            for width in widths:
                for strength in strengths:
                    cap = AbsorbingBoundaryEngine.create_cap(
                        physical_x_min, physical_x_max,
                        absorber_width=float(width),
                        strength=float(strength),
                        profile_type=prof,
                        sides=BoundarySide.BOTH
                    )
                    rep, _ = BoundaryReflectionAnalyzer.measure_reflection(
                        label=f"CAP({prof.value}, W={width}, eta={strength})",
                        physical_x_min=physical_x_min,
                        physical_x_max=physical_x_max,
                        absorber=cap,
                        x0=x0, k0=k0, sigma0=sigma0, dx_target=dx_target, dt=dt
                    )
                    pts.append(CAPSweepPoint(
                        profile_type=prof.value,
                        absorber_width=float(width),
                        strength=float(strength),
                        wavepacket_energy=float(energy),
                        reflection_error=rep.free_reference_l2_reflection,
                        absorbed_probability=rep.absorbed_probability,
                        remaining_probability=rep.remaining_probability,
                        max_balance_error=rep.max_probability_balance_error,
                        is_stable=rep.is_numerically_stable,
                        elapsed_seconds=rep.elapsed_seconds
                    ))

        best = min(pts, key=lambda p: p.reflection_error)
        return CAPParameterSweepReport(wavepacket_energy=float(energy), points=pts, best_point=best)


@dataclass
class ScatteringWavepacketReport:
    """
    Open-boundary time-dependent scattering report distinguishing physical reflection
    (left-traveling flux past physical_x_min) and physical transmission (right-traveling
    flux past physical_x_max) from unabsorbed interior probability.
    """
    potential_name: str
    absorber_type: str
    measured_reflection: float
    measured_transmission: float
    remaining_in_physical: float
    analytical_reflection_ref: Optional[float]
    analytical_transmission_ref: Optional[float]
    reflection_error: Optional[float]
    transmission_error: Optional[float]
    total_absorbed: float
    max_balance_error: float
    elapsed_seconds: float


class OpenBoundaryScatteringEngine:
    """
    Integrates CAP/PML absorbing boundaries with time-dependent barrier and step
    scattering, measuring physical R and T via time-integrated probability currents
    crossing the physical domain boundaries before absorption.
    """

    @staticmethod
    def run_barrier_scattering(
        barrier_height: float = 5.0,
        barrier_width: float = 1.0,
        barrier_center: float = 0.0,
        k0: float = 3.2,
        sigma0: float = 0.9,
        x0: float = -4.0,
        physical_x_min: float = -8.0,
        physical_x_max: float = 8.0,
        absorber: AbsorberLike = None,
        dx_target: float = 0.08,
        dt: float = 5e-3,
        t_end: float = 5.5
    ) -> Tuple[ScatteringWavepacketReport, OpenBoundaryTDSEResult]:
        pot = BarrierPotential(height=barrier_height, width=barrier_width, center=barrier_center)
        abs_obj = absorber if absorber is not None else AbsorbingBoundaryEngine.create_cap(
            physical_x_min, physical_x_max, absorber_width=4.0, strength=3.0,
            profile_type=CAPProfileType.SMOOTH_RAMP
        )
        dom = abs_obj.domain
        grid = GridManager.create_uniform(dom.total_x_min, dom.total_x_max, max(40, int(round(dom.total_length / dx_target))))
        solver = OpenBoundaryTDSESolver(mass=1.0, hbar=1.0)
        psi0 = solver.gaussian_wavepacket(grid, x0=x0, k0=k0, sigma0=sigma0)
        res = solver.propagate(
            grid, psi0, pot,
            config=OpenBoundaryTDSEConfig(dt=dt, t_end=t_end, save_every=max(1, int(round(t_end / (25 * dt))))),
            absorber=abs_obj, domain=dom
        )

        # Physical R = outward flux at left + remaining probability left of barrier
        # Physical T = outward flux at right + remaining probability right of barrier
        x = grid.x.astype(np.float64)
        w = grid.dual_weights.astype(np.float64)
        dens_f = np.abs(res.states[-1]) ** 2
        p_mask = dom.physical_mask(x)
        rem_left = float(np.sum(w[p_mask & (x < barrier_center)] * dens_f[p_mask & (x < barrier_center)]))
        rem_right = float(np.sum(w[p_mask & (x > barrier_center)] * dens_f[p_mask & (x > barrier_center)]))

        meas_r = max(0.0, res.net_outward_flux_left + rem_left)
        meas_t = max(0.0, res.net_outward_flux_right + rem_right)
        t_ref = wavepacket_averaged_transmission(
            k0, sigma0, lambda e: exact_barrier_transmission_plane_wave(e, barrier_height, barrier_width)
        )
        r_ref = 1.0 - t_ref

        report = ScatteringWavepacketReport(
            potential_name=f"BarrierPotential(V0={barrier_height}, W={barrier_width})",
            absorber_type=res.absorber_type,
            measured_reflection=meas_r,
            measured_transmission=meas_t,
            remaining_in_physical=res.final_physical_probability,
            analytical_reflection_ref=r_ref,
            analytical_transmission_ref=t_ref,
            reflection_error=abs(meas_r - r_ref),
            transmission_error=abs(meas_t - t_ref),
            total_absorbed=res.final_absorbed_probability,
            max_balance_error=res.max_balance_error,
            elapsed_seconds=res.elapsed_seconds
        )
        return report, res

    @staticmethod
    def run_step_scattering(
        step_height: float = 3.0,
        step_position: float = 0.0,
        k0: float = 3.2,
        sigma0: float = 0.9,
        x0: float = -4.0,
        physical_x_min: float = -8.0,
        physical_x_max: float = 8.0,
        absorber: AbsorberLike = None,
        dx_target: float = 0.08,
        dt: float = 5e-3,
        t_end: float = 5.5
    ) -> Tuple[ScatteringWavepacketReport, OpenBoundaryTDSEResult]:
        pot = StepPotential(step_position=step_position, left_height=0.0, right_height=step_height)
        abs_obj = absorber if absorber is not None else AbsorbingBoundaryEngine.create_cap(
            physical_x_min, physical_x_max, absorber_width=4.0, strength=3.0,
            profile_type=CAPProfileType.SMOOTH_RAMP
        )
        dom = abs_obj.domain
        grid = GridManager.create_uniform(dom.total_x_min, dom.total_x_max, max(40, int(round(dom.total_length / dx_target))))
        solver = OpenBoundaryTDSESolver(mass=1.0, hbar=1.0)
        psi0 = solver.gaussian_wavepacket(grid, x0=x0, k0=k0, sigma0=sigma0)
        res = solver.propagate(
            grid, psi0, pot,
            config=OpenBoundaryTDSEConfig(dt=dt, t_end=t_end, save_every=max(1, int(round(t_end / (25 * dt))))),
            absorber=abs_obj, domain=dom
        )

        x = grid.x.astype(np.float64)
        w = grid.dual_weights.astype(np.float64)
        dens_f = np.abs(res.states[-1]) ** 2
        p_mask = dom.physical_mask(x)
        rem_left = float(np.sum(w[p_mask & (x < step_position)] * dens_f[p_mask & (x < step_position)]))
        rem_right = float(np.sum(w[p_mask & (x > step_position)] * dens_f[p_mask & (x > step_position)]))

        meas_r = max(0.0, res.net_outward_flux_left + rem_left)
        meas_t = max(0.0, res.net_outward_flux_right + rem_right)
        t_ref = wavepacket_averaged_transmission(
            k0, sigma0, lambda e: 1.0 - exact_step_reflection_plane_wave(e, step_height)
        )
        r_ref = 1.0 - t_ref

        report = ScatteringWavepacketReport(
            potential_name=f"StepPotential(V_R={step_height})",
            absorber_type=res.absorber_type,
            measured_reflection=meas_r,
            measured_transmission=meas_t,
            remaining_in_physical=res.final_physical_probability,
            analytical_reflection_ref=r_ref,
            analytical_transmission_ref=t_ref,
            reflection_error=abs(meas_r - r_ref),
            transmission_error=abs(meas_t - t_ref),
            total_absorbed=res.final_absorbed_probability,
            max_balance_error=res.max_balance_error,
            elapsed_seconds=res.elapsed_seconds
        )
        return report, res
