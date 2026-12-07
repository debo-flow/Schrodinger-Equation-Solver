"""
Partial Wave S-Matrix, Scattering Amplitude, Differential/Total Cross-Sections,
Optical Theorem Verification, and Automatic Convergence Engine (Milestone 35).

Equations:
  - Partial-wave S-matrix:     S_l = eta_l * exp(2i * delta_l)  (eta_l = 1 elastic)
  - Scattering amplitude:      f(theta) = (1 / (2i * k)) * sum_l (2l + 1) (S_l - 1) P_l(cos theta)
                                        = (1 / k) * sum_l (2l + 1) exp(i delta_l) sin(delta_l) P_l(cos theta)
  - Differential cross-section: d(sigma)/d(Omega) = |f(theta)|^2
  - Total cross-section:       sigma_el   = (pi / k^2) * sum_l (2l + 1) |1 - S_l|^2
                                          = (4*pi / k^2) * sum_l (2l + 1) sin^2(delta_l)   (elastic)
                               sigma_inel = (pi / k^2) * sum_l (2l + 1) (1 - |S_l|^2)
                               sigma_tot  = sigma_el + sigma_inel = (4*pi / k) * Im[f(0)]  (Optical Theorem)
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import special

from schrodinger.exceptions import InvalidPhysicalParameterError
from .foundation import CrossSectionUnit, ScatteringKinematics, convert_cross_section
from .potentials import ScatteringPotential, wrap_radial_potential_for_scattering
from .radial_solver import (
    PartialWaveRadialResult,
    RadialScatteringConfig,
    RadialScatteringSolver
)


ArrayOrScalar = Union[float, np.ndarray]


class ConvergenceStatus(str, Enum):
    """Explicit partial-wave truncation convergence diagnostics."""
    CONVERGED = "converged"
    PARTIALLY_CONVERGED = "partially_converged"
    NOT_CONVERGED = "not_converged"
    RESOURCE_LIMIT_REACHED = "resource_limit_reached"


@dataclass(frozen=True)
class PartialWaveSMatrix:
    """
    Partial-wave S-matrix container S_l = eta_l * exp(2i * delta_l).
    Supports unitary elastic single-channel scattering (eta_l = 1) and is
    structurally extensible to inelastic/absorptive channels (0 <= eta_l <= 1).
    """
    l_values: Tuple[int, ...]
    phase_shifts: np.ndarray          # real delta_l [rad]
    inelasticities: np.ndarray        # eta_l in [0, 1] (1.0 for real potentials)
    elements: np.ndarray              # complex128 S_l = eta_l * exp(2i * delta_l)
    is_absorptive: bool
    max_unitarity_error: float        # max_l ||S_l| - 1|

    @classmethod
    def from_phase_shifts(
        cls,
        l_values: Tuple[int, ...],
        phase_shifts: np.ndarray,
        inelasticities: Optional[np.ndarray] = None,
        is_absorptive: bool = False
    ) -> "PartialWaveSMatrix":
        deltas = np.asarray(phase_shifts, dtype=np.float64)
        if inelasticities is None:
            etas = np.ones_like(deltas, dtype=np.float64)
        else:
            etas = np.asarray(inelasticities, dtype=np.float64)
            if etas.shape != deltas.shape or np.any(etas < 0.0) or np.any(etas > 1.0 + 1e-12):
                raise InvalidPhysicalParameterError("Inelasticity parameters eta_l must lie in [0, 1].")
        s_elems = etas * np.exp(2.0j * deltas)
        unit_err = float(np.max(np.abs(np.abs(s_elems) - 1.0))) if s_elems.size > 0 else 0.0
        return cls(
            l_values=l_values,
            phase_shifts=deltas,
            inelasticities=etas,
            elements=s_elems,
            is_absorptive=bool(is_absorptive or np.any(etas < 1.0 - 1e-12)),
            max_unitarity_error=unit_err
        )

    @property
    def is_unitary(self) -> bool:
        return (not self.is_absorptive) and (self.max_unitarity_error < 1e-12)


@dataclass(frozen=True)
class ScatteringConvergenceReport:
    """Tracks partial-wave convergence as l_max increases."""
    status: ConvergenceStatus
    l_max_used: int
    l_max_limit: int
    semiclassical_l_estimate: float   # k * R_eff impact-parameter guide
    rel_cross_section_change: float
    rel_amplitude_change: float
    last_phase_shift_abs: float
    tolerance: float
    cumulative_cross_sections: np.ndarray


@dataclass(frozen=True)
class ScatteringAnalysisResult:
    """Complete partial-wave scattering solution for a central short-range potential."""
    potential_name: str
    kinematics: ScatteringKinematics
    l_max: int
    partial_waves: Tuple[PartialWaveRadialResult, ...]
    s_matrix: PartialWaveSMatrix
    partial_cross_sections: np.ndarray   # sigma_l in native area units
    total_cross_section_value: float     # sum_l sigma_l in native area units
    elastic_cross_section_value: float
    inelastic_cross_section_value: float
    optical_theorem_value: float         # (4*pi / k) * Im[f(0)]
    optical_theorem_rel_error: float
    convergence: Optional[ScatteringConvergenceReport] = None

    def phase_shifts(self) -> np.ndarray:
        """Returns 1D float64 array [delta_0, delta_1, ..., delta_{l_max}] in radians."""
        return self.s_matrix.phase_shifts.copy()

    def phase_shift_table(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for idx, pw in enumerate(self.partial_waves):
            s_l = self.s_matrix.elements[idx]
            rows.append({
                "l": pw.l,
                "delta_l_rad": pw.phase_shift,
                "delta_l_deg": math.degrees(pw.phase_shift),
                "S_l_abs": float(abs(s_l)),
                "S_l_phase_rad": float(np.angle(s_l)),
                "sigma_l": float(self.partial_cross_sections[idx]),
                "matching_diff": pw.matching_consistency_diff
            })
        return rows

    def scattering_amplitude(
        self,
        theta: ArrayOrScalar,
        l_limit: Optional[int] = None
    ) -> Union[complex, np.ndarray]:
        """
        Evaluates complex scattering amplitude f(theta) for theta in [0, pi]:
            f(theta) = (1 / (2i * k)) * sum_{l=0}^{l_lim} (2l + 1) (S_l - 1) P_l(cos theta).
        """
        is_scalar = np.ndim(theta) == 0
        th = np.atleast_1d(np.asarray(theta, dtype=np.float64))
        if not np.all(np.isfinite(th)):
            raise InvalidPhysicalParameterError("Scattering angle theta contains NaN or Inf.")
        if np.any(th < -1e-12) or np.any(th > math.pi + 1e-12):
            raise InvalidPhysicalParameterError("Scattering angle theta must lie in [0, pi] radians.")

        cos_th = np.clip(np.cos(th), -1.0, 1.0)
        l_top = self.l_max if l_limit is None else min(int(l_limit), self.l_max)
        if l_top < 0:
            raise InvalidPhysicalParameterError("l_limit must be >= 0.")

        k = self.kinematics.wave_number
        acc = np.zeros(cos_th.shape, dtype=np.complex128)
        for l_idx in range(l_top + 1):
            a_l = (2 * l_idx + 1) * (self.s_matrix.elements[l_idx] - 1.0) / (2.0j * k)
            acc += a_l * special.eval_legendre(l_idx, cos_th)

        return complex(acc[0]) if is_scalar else acc.reshape(np.asarray(theta).shape)

    def differential_cross_section(
        self,
        theta: ArrayOrScalar,
        unit: CrossSectionUnit = "native",
        l_limit: Optional[int] = None
    ) -> Union[float, np.ndarray]:
        """Evaluates d(sigma)/d(Omega) = |f(theta)|^2 in 'native', 'a0^2', 'm^2', 'cm^2', or 'barn'."""
        f_vals = self.scattering_amplitude(theta, l_limit=l_limit)
        if np.ndim(theta) == 0:
            ds = float(abs(f_vals) ** 2)
        else:
            ds = np.abs(f_vals) ** 2
        return convert_cross_section(ds, self.kinematics.unit_system, to_unit=unit)

    def total_cross_section(self, unit: CrossSectionUnit = "native") -> float:
        """Returns total scattering cross-section sigma_total in the requested area unit."""
        return float(convert_cross_section(self.total_cross_section_value, self.kinematics.unit_system, to_unit=unit))

    def partial_wave_cross_sections(self, unit: CrossSectionUnit = "native") -> np.ndarray:
        """Returns array [sigma_0, sigma_1, ..., sigma_{l_max}] in the requested area unit."""
        return np.asarray(convert_cross_section(self.partial_cross_sections, self.kinematics.unit_system, to_unit=unit), dtype=np.float64)

    def evaluate_wavefunction_2d(
        self,
        r: np.ndarray,
        theta: np.ndarray
    ) -> np.ndarray:
        """
        Reconstructs truncated partial-wave scattering wavefunction on (r, theta):
            Psi(r, theta) = sum_{l=0}^{l_max} (2l + 1) * i^l * exp(i delta_l) * R_l(r) * P_l(cos theta),
        consistent with asymptotic plane wave exp(i k z) + f(theta) exp(i k r) / r.
        """
        rb, tb = np.broadcast_arrays(np.asarray(r, dtype=np.float64), np.asarray(theta, dtype=np.float64))
        cos_th = np.clip(np.cos(tb), -1.0, 1.0)
        psi = np.zeros(rb.shape, dtype=np.complex128)
        for idx, pw in enumerate(self.partial_waves):
            r_interp = np.interp(rb, pw.r_grid, pw.R_l)
            coeff = (2 * pw.l + 1) * (1j ** pw.l) * np.exp(1j * pw.phase_shift)
            psi += coeff * r_interp * special.eval_legendre(pw.l, cos_th)
        return psi


class ScatteringAnalyzer:
    """Computes fixed-l_max or adaptively converged partial-wave scattering observables."""

    @staticmethod
    def _assemble_result(
        potential: ScatteringPotential,
        kin: ScatteringKinematics,
        partial_waves: List[PartialWaveRadialResult],
        convergence: Optional[ScatteringConvergenceReport] = None
    ) -> ScatteringAnalysisResult:
        l_vals = tuple(pw.l for pw in partial_waves)
        deltas = np.array([pw.phase_shift for pw in partial_waves], dtype=np.float64)
        s_mat = PartialWaveSMatrix.from_phase_shifts(
            l_values=l_vals,
            phase_shifts=deltas,
            is_absorptive=potential.is_absorptive
        )
        k = kin.wave_number
        l_arr = np.asarray(l_vals, dtype=np.float64)
        weights = 2.0 * l_arr + 1.0

        sigma_el_l = (math.pi / (k * k)) * weights * (np.abs(1.0 - s_mat.elements) ** 2)
        sigma_inel_l = (math.pi / (k * k)) * weights * np.maximum(0.0, 1.0 - (np.abs(s_mat.elements) ** 2))
        sigma_tot_l = sigma_el_l + sigma_inel_l

        sig_el = float(np.sum(sigma_el_l))
        sig_inel = float(np.sum(sigma_inel_l))
        sig_tot = float(np.sum(sigma_tot_l))

        # Optical theorem check: sigma_tot == (4*pi / k) * Im[f(0)]
        f0 = complex(np.sum(weights * (s_mat.elements - 1.0) / (2.0j * k)))
        opt_val = float((4.0 * math.pi / k) * f0.imag)
        opt_err = abs(sig_tot - opt_val) / max(abs(sig_tot), 1e-30) if sig_tot > 0.0 else abs(opt_val)

        return ScatteringAnalysisResult(
            potential_name=potential.name,
            kinematics=kin,
            l_max=partial_waves[-1].l,
            partial_waves=tuple(partial_waves),
            s_matrix=s_mat,
            partial_cross_sections=sigma_tot_l,
            total_cross_section_value=sig_tot,
            elastic_cross_section_value=sig_el,
            inelastic_cross_section_value=sig_inel,
            optical_theorem_value=opt_val,
            optical_theorem_rel_error=float(opt_err),
            convergence=convergence
        )

    @classmethod
    def solve_fixed_l_max(
        cls,
        potential: ScatteringPotential,
        kin: ScatteringKinematics,
        l_max: int,
        radial_config: Optional[RadialScatteringConfig] = None
    ) -> ScatteringAnalysisResult:
        pot = wrap_radial_potential_for_scattering(potential)
        if isinstance(l_max, bool) or not isinstance(l_max, (int, np.integer)) or int(l_max) < 0:
            raise InvalidPhysicalParameterError(f"l_max must be an integer >= 0. Got: {l_max!r}.")
        pws = [
            RadialScatteringSolver.solve_partial_wave(l, pot, kin, config=radial_config)
            for l in range(int(l_max) + 1)
        ]
        return cls._assemble_result(pot, kin, pws, convergence=None)

    @classmethod
    def solve_auto_converged(
        cls,
        potential: ScatteringPotential,
        kin: ScatteringKinematics,
        tol: float = 1e-4,
        l_max_limit: int = 40,
        min_l_max: Optional[int] = None,
        radial_config: Optional[RadialScatteringConfig] = None
    ) -> ScatteringAnalysisResult:
        """
        Automatically increases l_max guided by the semiclassical impact-parameter
        bound l_est ~ k * R_eff until consecutive partial-wave contributions to
        sigma_tot, |f(0)|, and |delta_l| drop below `tol` (or `l_max_limit` is reached).
        """
        pot = wrap_radial_potential_for_scattering(potential)
        if not math.isfinite(tol) or tol <= 0.0:
            raise InvalidPhysicalParameterError(f"Convergence tolerance must be finite and > 0. Got: {tol}.")
        if isinstance(l_max_limit, bool) or not isinstance(l_max_limit, (int, np.integer)) or int(l_max_limit) < 1:
            raise InvalidPhysicalParameterError(f"l_max_limit must be an integer >= 1. Got: {l_max_limit}.")

        k = kin.wave_number
        l_semi = k * pot.interaction_range
        # Start checking convergence only after clearing the classical impact parameter + buffer
        l_min_check = int(min_l_max) if min_l_max is not None else min(int(l_max_limit), max(2, int(math.ceil(l_semi)) + 2))

        pws: List[PartialWaveRadialResult] = []
        cum_sigmas: List[float] = []
        prev_sig = 0.0
        prev_f0 = 0.0 + 0.0j
        rel_sig_chg = 1.0
        rel_amp_chg = 1.0
        last_delta_abs = 0.0
        status = ConvergenceStatus.NOT_CONVERGED
        consecutive_ok = 0

        for l_val in range(int(l_max_limit) + 1):
            pw = RadialScatteringSolver.solve_partial_wave(l_val, pot, kin, config=radial_config)
            pws.append(pw)
            sig_l = (4.0 * math.pi / (k * k)) * (2 * l_val + 1) * (math.sin(pw.phase_shift) ** 2)
            cur_sig = prev_sig + sig_l
            cum_sigmas.append(cur_sig)

            f0_l = ((2 * l_val + 1) / k) * np.exp(1j * pw.phase_shift) * math.sin(pw.phase_shift)
            cur_f0 = prev_f0 + f0_l

            rel_sig_chg = sig_l / max(cur_sig, 1e-30) if cur_sig > 1e-30 else 0.0
            rel_amp_chg = abs(f0_l) / max(abs(cur_f0), 1e-30) if abs(cur_f0) > 1e-30 else 0.0
            last_delta_abs = abs(pw.phase_shift)

            if l_val >= l_min_check:
                if rel_sig_chg <= tol and rel_amp_chg <= tol and last_delta_abs <= max(tol, 1e-6):
                    consecutive_ok += 1
                    if consecutive_ok >= 2:
                        status = ConvergenceStatus.CONVERGED
                        break
                else:
                    consecutive_ok = 0

            prev_sig = cur_sig
            prev_f0 = cur_f0

        if status != ConvergenceStatus.CONVERGED:
            if rel_sig_chg <= 10.0 * tol:
                status = ConvergenceStatus.PARTIALLY_CONVERGED
            else:
                status = ConvergenceStatus.RESOURCE_LIMIT_REACHED

        conv_rep = ScatteringConvergenceReport(
            status=status,
            l_max_used=pws[-1].l,
            l_max_limit=int(l_max_limit),
            semiclassical_l_estimate=float(l_semi),
            rel_cross_section_change=float(rel_sig_chg),
            rel_amplitude_change=float(rel_amp_chg),
            last_phase_shift_abs=float(last_delta_abs),
            tolerance=float(tol),
            cumulative_cross_sections=np.asarray(cum_sigmas, dtype=np.float64)
        )
        return cls._assemble_result(pot, kin, pws, convergence=conv_rep)
