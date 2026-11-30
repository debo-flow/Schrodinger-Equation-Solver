"""
Periodic Split-Operator Fourier Method (Strang splitting) for the 1D Time-Dependent
Schrödinger Equation.

Time-independent potential V(x):
    U(dt) = exp(-i V dt / (2 hbar)) * F^{-1}[ exp(-i hbar k^2 dt / (2 m)) * F( exp(-i V dt / (2 hbar)) psi ) ]

Time-dependent potential V(x, t):
    Evaluates V(x, t_n + dt / 2) at the exact step midpoint for both half-kicks,
    preserving time-reversibility, exact discrete unitarity, and global O(dt^2) accuracy.

Limitations:
  - Assumes periodic boundary conditions; wavepackets hitting x_max wrap around to x_min.
  - Global time error scales as O(dt^2) (local error O(dt^3)) due to [T, V] != 0.
  - Excessive dt * max(|V|)/hbar or unresolved high-k components cause phase wrapping or aliasing.
"""

from dataclasses import dataclass, field
import math
from typing import Callable, List, Literal, Optional, Union
import numpy as np

from schrodinger.exceptions import BoundaryConditionError, InvalidPhysicalParameterError, NumericalInstabilityError
from schrodinger.logging_config import emit_numerical_warning
from .grid import FourierGrid, resolve_hbar
from .fft_engine import FourierTransformEngine
from .operators import PeriodicCompatibilityValidator, PotentialLike


TimeDependentPotentialFn = Callable[[np.ndarray, float], np.ndarray]


@dataclass
class SpectralEvolutionConfig:
    """Configuration for Fourier split-operator propagation."""
    dt: float = 5e-3
    t_end: float = 1.0
    save_every: int = 10
    aliasing_warning_threshold: float = 1e-3
    phase_step_warning_threshold: float = 1.0
    strict_periodicity: bool = True
    allow_nonperiodic_with_warning: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise InvalidPhysicalParameterError(f"dt must be finite and > 0. Received: {self.dt}.")
        if not math.isfinite(self.t_end) or self.t_end <= 0.0:
            raise InvalidPhysicalParameterError(f"t_end must be finite and > 0. Received: {self.t_end}.")
        if not isinstance(self.save_every, (int, np.integer)) or int(self.save_every) < 1:
            raise InvalidPhysicalParameterError(f"save_every must be an integer >= 1. Received: {self.save_every}.")


@dataclass
class SpectralEvolutionResult:
    """Time-evolution trajectories, observables, and stability diagnostics."""
    grid: FourierGrid
    times: np.ndarray
    states: np.ndarray
    probability_densities: np.ndarray
    norms: np.ndarray
    expectation_x: np.ndarray
    expectation_p: np.ndarray
    kinetic_energies: np.ndarray
    potential_energies: np.ndarray
    total_energies: np.ndarray
    nyquist_tail_fractions: np.ndarray
    max_norm_error: float
    max_energy_drift: float
    is_time_dependent_potential: bool
    stability_warnings: List[str] = field(default_factory=list)

    @property
    def final_state(self) -> np.ndarray:
        return self.states[-1]


class FourierTimeEvolutionSolver:
    """Unitary 2nd-order Strang Split-Operator Fourier propagator on a periodic FourierGrid."""

    def __init__(
        self,
        grid: FourierGrid,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ):
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        self.grid = grid
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        k64 = grid.k.astype(np.float64)
        self._t_k = (self.hbar ** 2) * (k64 ** 2) / (2.0 * self.mass)
        self._high_k_mask = np.abs(k64) >= 0.8 * grid.frequency_grid.nyquist_wavenumber

    def _measure_snapshot(
        self,
        psi: np.ndarray,
        v_x: np.ndarray
    ) -> tuple:
        dx = self.grid.dx
        dens = np.abs(psi) ** 2
        norm_sq = float(dx * np.sum(dens))
        norm = math.sqrt(max(0.0, norm_sq))
        ex = float(dx * np.sum(self.grid.x * dens) / max(norm_sq, 1e-15))

        hat_ortho = FourierTransformEngine.forward(psi, self.grid, norm="ortho")
        hat_sq = np.abs(hat_ortho) ** 2
        total_hat = max(float(np.sum(hat_sq)), 1e-15)
        nyq_frac = float(np.sum(hat_sq[self._high_k_mask]) / total_hat)

        p_k = self.hbar * self.grid.k.astype(np.float64)
        ep = float(dx * np.sum(p_k * hat_sq) / max(norm_sq, 1e-15))
        e_kin = float(dx * np.sum(self._t_k * hat_sq) / max(norm_sq, 1e-15))
        e_pot = float(dx * np.sum(v_x * dens) / max(norm_sq, 1e-15))
        return dens, norm, ex, ep, e_kin, e_pot, nyq_frac

    def propagate(
        self,
        psi0: np.ndarray,
        potential: Union[PotentialLike, TimeDependentPotentialFn],
        config: Optional[SpectralEvolutionConfig] = None,
        is_time_dependent: bool = False,
        normalize_initial: bool = True
    ) -> SpectralEvolutionResult:
        """
        Propagates `psi0` from t = 0 to t = config.t_end using 2nd-order Strang splitting.
        For time-dependent potentials, pass `is_time_dependent=True` and callable `potential(x, t)`.
        """
        cfg = config if config is not None else SpectralEvolutionConfig()
        arr0 = self.grid.validate_array(psi0)
        if arr0.ndim != 1:
            raise InvalidPhysicalParameterError("Initial state psi0 must be a 1D array.")

        psi = (self.grid.normalize(arr0) if normalize_initial else arr0.copy()).astype(self.grid.complex_dtype)
        n_steps = max(1, int(round(cfg.t_end / cfg.dt)))
        dt = float(cfg.t_end) / n_steps
        warns: List[str] = []

        if not is_time_dependent:
            compat = PeriodicCompatibilityValidator.inspect(potential, self.grid)  # type: ignore[arg-type]
            if not compat.compatible:
                if isinstance(potential, PeriodicCompatibilityValidator.INCOMPATIBLE_CLASSES):
                    raise BoundaryConditionError(compat.reason)
                if cfg.strict_periodicity and not cfg.allow_nonperiodic_with_warning:
                    raise BoundaryConditionError(compat.reason)
                warns.append(compat.reason)
                emit_numerical_warning(compat.reason)

            v_static = np.real(
                PeriodicCompatibilityValidator.evaluate_potential(potential, self.grid.x)  # type: ignore[arg-type]
            ).astype(np.float64)
            max_phase = dt * float(np.max(np.abs(v_static))) / self.hbar
            if max_phase > cfg.phase_step_warning_threshold:
                msg = f"Large potential phase step dt*max(|V|)/hbar = {max_phase:.2f}; consider reducing dt."
                warns.append(msg)
                emit_numerical_warning(msg)
            half_v_phase_static = np.exp(-0.5j * v_static * dt / self.hbar)
        else:
            if not callable(potential):
                raise InvalidPhysicalParameterError("Time-dependent potential must be callable(x, t).")
            v_static = np.real(np.asarray(potential(self.grid.x, 0.0))).astype(np.float64)
            half_v_phase_static = None

        kin_phase = np.exp(-1j * self._t_k * dt / self.hbar)

        times_list: List[float] = [0.0]
        states_list: List[np.ndarray] = [psi.copy()]
        dens0, norm0, ex0, ep0, ek0, ev0, nyq0 = self._measure_snapshot(psi, v_static)
        dens_list: List[np.ndarray] = [dens0]
        norms_list: List[float] = [norm0]
        ex_list: List[float] = [ex0]
        ep_list: List[float] = [ep0]
        ek_list: List[float] = [ek0]
        ev_list: List[float] = [ev0]
        nyq_list: List[float] = [nyq0]

        for step in range(1, n_steps + 1):
            t_curr = (step - 1) * dt
            t_next = step * dt
            if is_time_dependent:
                t_mid = t_curr + 0.5 * dt
                v_mid = np.real(np.asarray(potential(self.grid.x, t_mid))).astype(np.float64)  # type: ignore[misc]
                if not np.all(np.isfinite(v_mid)):
                    raise NumericalInstabilityError(f"Non-finite potential encountered at t={t_mid}.")
                half_v = np.exp(-0.5j * v_mid * dt / self.hbar)
            else:
                half_v = half_v_phase_static

            # Strang split step: V(dt/2) -> T(dt) -> V(dt/2)
            psi = psi * half_v
            psi_hat = FourierTransformEngine.forward(psi, self.grid)
            psi = FourierTransformEngine.inverse(psi_hat * kin_phase, self.grid)
            psi = psi * half_v

            if (step % cfg.save_every == 0) or (step == n_steps):
                v_eval = (
                    np.real(np.asarray(potential(self.grid.x, t_next))).astype(np.float64)  # type: ignore[misc]
                    if is_time_dependent else v_static
                )
                d_s, n_s, ex_s, ep_s, ek_s, ev_s, nyq_s = self._measure_snapshot(psi, v_eval)
                times_list.append(t_next)
                states_list.append(psi.copy())
                dens_list.append(d_s)
                norms_list.append(n_s)
                ex_list.append(ex_s)
                ep_list.append(ep_s)
                ek_list.append(ek_s)
                ev_list.append(ev_s)
                nyq_list.append(nyq_s)

        norms_arr = np.asarray(norms_list, dtype=np.float64)
        ek_arr = np.asarray(ek_list, dtype=np.float64)
        ev_arr = np.asarray(ev_list, dtype=np.float64)
        etot_arr = ek_arr + ev_arr
        nyq_arr = np.asarray(nyq_list, dtype=np.float64)

        max_norm_err = float(np.max(np.abs(norms_arr - norms_arr[0])))
        max_e_drift = float(np.max(np.abs(etot_arr - etot_arr[0])))
        if float(np.max(nyq_arr)) > cfg.aliasing_warning_threshold:
            msg = (
                f"High-frequency Nyquist energy fraction reached {float(np.max(nyq_arr)):.2e} "
                f"(threshold {cfg.aliasing_warning_threshold:.1e}); refine grid N to prevent aliasing."
            )
            warns.append(msg)
            emit_numerical_warning(msg)

        return SpectralEvolutionResult(
            grid=self.grid,
            times=np.asarray(times_list, dtype=np.float64),
            states=np.asarray(states_list, dtype=self.grid.complex_dtype),
            probability_densities=np.asarray(dens_list, dtype=np.float64),
            norms=norms_arr,
            expectation_x=np.asarray(ex_list, dtype=np.float64),
            expectation_p=np.asarray(ep_list, dtype=np.float64),
            kinetic_energies=ek_arr,
            potential_energies=ev_arr,
            total_energies=etot_arr,
            nyquist_tail_fractions=nyq_arr,
            max_norm_error=max_norm_err,
            max_energy_drift=max_e_drift,
            is_time_dependent_potential=is_time_dependent,
            stability_warnings=warns
        )
