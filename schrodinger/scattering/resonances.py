"""
Elastic Scattering Resonance Analysis & Breit-Wigner Fitting (Milestone 35).

Physical Identification Criteria for an Isolated Elastic Resonance in Partial Wave l:
  1. Continuous phase shift delta_l(E) crosses (m + 1/2) * pi UPWARD (d(delta_l)/dE > 0,
     satisfying Wigner causality / positive time delay tau = 2 hbar d(delta_l)/dE > 0).
  2. Local Breit-Wigner phase model:
         delta_l(E) = delta_bg + arctan( (Gamma / 2) / (E_R - E) )
     yields resonance energy E_R and width Gamma = 2 / (d delta_l / dE)|_{E_R}.
  3. Explicitly distinguishes narrow isolated resonance candidates from broad
     background peaks or downward phase crossings (never labeling every cross-section
     bump as a physical resonance).
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import curve_fit

from schrodinger.exceptions import InvalidPhysicalParameterError
from .foundation import ScatteringKinematics, ScatteringUnitSystem
from .potentials import ScatteringPotential, wrap_radial_potential_for_scattering
from .radial_solver import RadialScatteringConfig, RadialScatteringSolver


class ResonanceClassification(str, Enum):
    """Distinguishes well-fitted Breit-Wigner resonance candidates from ambiguous features."""
    ISOLATED_RESONANCE_CANDIDATE = "isolated_resonance_candidate"
    BROAD_RESONANCE_CANDIDATE = "broad_resonance_candidate"
    NON_RESONANT_OR_AMBIGUOUS = "non_resonant_or_ambiguous"


@dataclass(frozen=True)
class ResonanceCandidate:
    """Detected candidate resonance in partial wave l."""
    l: int
    resonance_energy: float
    width_gamma: float
    background_phase: float
    max_phase_slope: float           # max d(delta_l)/dE at crossing
    peak_partial_cross_section: float
    fit_r_squared: float
    classification: ResonanceClassification
    note: str


@dataclass(frozen=True)
class ResonanceScanResult:
    """Energy-dependent phase shift and partial cross-section scan for partial wave l."""
    potential_name: str
    l: int
    energies: np.ndarray
    phase_shifts_unwrapped: np.ndarray
    phase_derivatives: np.ndarray
    partial_cross_sections: np.ndarray
    candidates: Tuple[ResonanceCandidate, ...]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "potential": self.potential_name,
            "l": self.l,
            "num_energies": int(self.energies.size),
            "num_candidates": len(self.candidates),
            "candidates": [
                {
                    "E_R": c.resonance_energy,
                    "Gamma": c.width_gamma,
                    "R2": c.fit_r_squared,
                    "classification": c.classification.value
                }
                for c in self.candidates
            ]
        }


class ResonanceAnalyzer:
    """Detects and characterizes isolated elastic scattering resonances from delta_l(E)."""

    @staticmethod
    def breit_wigner_phase(
        energy: np.ndarray,
        e_res: float,
        gamma: float,
        delta_bg: float
    ) -> np.ndarray:
        """
        Continuous Breit-Wigner phase model increasing by +pi as E crosses E_R upward:
            delta(E) = delta_bg + arctan2(Gamma / 2, E_R - E)
        (equals delta_bg + pi/2 at E = E_R).
        """
        e_arr = np.asarray(energy, dtype=np.float64)
        return delta_bg + np.arctan2(0.5 * abs(gamma), e_res - e_arr)

    @classmethod
    def analyze_phase_curve(
        cls,
        energies: np.ndarray,
        phase_shifts: np.ndarray,
        l: int,
        reduced_mass: float = 1.0,
        hbar: float = 1.0,
        potential_name: str = "SyntheticCurve",
        min_fit_r2: float = 0.85
    ) -> ResonanceScanResult:
        """
        Analyzes a precomputed (or synthetic) energy-dependent phase-shift curve delta_l(E),
        unwrapping modulo pi, finding upward pi/2 (mod pi) crossings, and fitting Breit-Wigner widths.
        """
        e_arr = np.asarray(energies, dtype=np.float64)
        d_raw = np.asarray(phase_shifts, dtype=np.float64)
        if e_arr.ndim != 1 or e_arr.size < 5 or e_arr.shape != d_raw.shape:
            raise InvalidPhysicalParameterError("energies and phase_shifts must be 1D arrays of matching length >= 5.")
        if np.any(np.diff(e_arr) <= 0.0) or np.any(e_arr <= 0.0):
            raise InvalidPhysicalParameterError("energies must be strictly increasing and > 0.")

        # Unwrap modulo pi (since physical sin^2(delta_l) and tan(delta_l) are pi-periodic)
        d_unwrapped = 0.5 * np.unwrap(2.0 * d_raw)
        d_deriv = np.gradient(d_unwrapped, e_arr)

        k_sq = (2.0 * reduced_mass * e_arr) / (hbar * hbar)
        sigma_l = (4.0 * math.pi / k_sq) * (2 * int(l) + 1) * (np.sin(d_unwrapped) ** 2)

        # Shift by -pi/2 and look for upward crossings through integer multiples of pi:
        # i.e. sin(delta) reaches +-1 with d(delta)/dE > 0
        shifted = (d_unwrapped - 0.5 * math.pi) / math.pi
        candidates: List[ResonanceCandidate] = []

        for i in range(e_arr.size - 1):
            y0, y1 = float(shifted[i]), float(shifted[i + 1])
            if y1 <= y0:
                # Downward crossing violates positive Wigner time-delay causality -> skip
                continue
            k_cross = math.ceil(y0)
            if y0 < k_cross <= y1:
                # Linear interpolation for crossing energy E_0
                frac = (k_cross - y0) / (y1 - y0)
                e0 = float(e_arr[i] + frac * (e_arr[i + 1] - e_arr[i]))
                slope_est = float(max(d_deriv[i], d_deriv[i + 1], (d_unwrapped[i + 1] - d_unwrapped[i]) / (e_arr[i + 1] - e_arr[i])))
                if slope_est <= 1e-12:
                    continue
                gamma_est = 2.0 / slope_est
                delta_bg_est = float((k_cross - 0.5) * math.pi)

                # Local window around E_0 for Breit-Wigner nonlinear least-squares fit
                half_win = max(2.0 * gamma_est, 4.0 * float(e_arr[i + 1] - e_arr[i]))
                mask = np.abs(e_arr - e0) <= half_win
                if int(np.sum(mask)) < 4:
                    lo = max(0, i - 2)
                    hi = min(e_arr.size, i + 4)
                    mask = np.zeros(e_arr.size, dtype=bool)
                    mask[lo:hi] = True

                e_win = e_arr[mask]
                d_win = d_unwrapped[mask]
                e_fit, g_fit, bg_fit, r2 = e0, gamma_est, delta_bg_est, 0.0
                try:
                    popt, _ = curve_fit(
                        cls.breit_wigner_phase,
                        e_win,
                        d_win,
                        p0=[e0, max(gamma_est, 1e-6), delta_bg_est],
                        bounds=(
                            [float(e_win[0]), 1e-9, delta_bg_est - 0.5 * math.pi],
                            [float(e_win[-1]), float(e_arr[-1] - e_arr[0]) * 5.0, delta_bg_est + 0.5 * math.pi]
                        ),
                        maxfev=2000
                    )
                    e_fit, g_fit, bg_fit = float(popt[0]), float(popt[1]), float(popt[2])
                    pred = cls.breit_wigner_phase(e_win, e_fit, g_fit, bg_fit)
                    ss_res = float(np.sum((d_win - pred) ** 2))
                    ss_tot = float(np.sum((d_win - np.mean(d_win)) ** 2))
                    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
                except Exception:
                    r2 = 0.0

                peak_sig = float(np.max(sigma_l[mask]))
                if r2 >= min_fit_r2 and g_fit < 0.5 * e_fit:
                    cls_tag = ResonanceClassification.ISOLATED_RESONANCE_CANDIDATE
                    note = f"Upward pi/2 (mod pi) crossing with narrow Breit-Wigner fit (Gamma/E_R = {g_fit / e_fit:.3f})."
                elif r2 >= 0.70:
                    cls_tag = ResonanceClassification.BROAD_RESONANCE_CANDIDATE
                    note = f"Upward crossing with broad width (Gamma/E_R = {g_fit / max(e_fit, 1e-12):.2f}); verify against background phase."
                else:
                    cls_tag = ResonanceClassification.NON_RESONANT_OR_AMBIGUOUS
                    note = "Phase crossing does not cleanly match an isolated Breit-Wigner resonance profile."

                candidates.append(ResonanceCandidate(
                    l=int(l),
                    resonance_energy=e_fit,
                    width_gamma=g_fit,
                    background_phase=bg_fit,
                    max_phase_slope=slope_est,
                    peak_partial_cross_section=peak_sig,
                    fit_r_squared=r2,
                    classification=cls_tag,
                    note=note
                ))

        return ResonanceScanResult(
            potential_name=potential_name,
            l=int(l),
            energies=e_arr,
            phase_shifts_unwrapped=d_unwrapped,
            phase_derivatives=d_deriv,
            partial_cross_sections=sigma_l,
            candidates=tuple(candidates)
        )

    @classmethod
    def scan_potential(
        cls,
        potential: ScatteringPotential,
        l: int,
        e_min: float,
        e_max: float,
        num_points: int = 80,
        reduced_mass: Optional[float] = None,
        unit_system: ScatteringUnitSystem = "atomic",
        radial_config: Optional[RadialScatteringConfig] = None
    ) -> ResonanceScanResult:
        """Sweeps scattering energy across [e_min, e_max] for partial wave l and identifies resonance candidates."""
        pot = wrap_radial_potential_for_scattering(potential)
        if e_min <= 0.0 or e_max <= e_min or num_points < 5:
            raise InvalidPhysicalParameterError("Require 0 < e_min < e_max and num_points >= 5.")

        energies = np.linspace(float(e_min), float(e_max), int(num_points))
        phases = np.zeros(energies.size, dtype=np.float64)
        mu_used = 1.0
        hb_used = 1.0
        for idx, ev in enumerate(energies):
            kin = ScatteringKinematics.from_energy(energy=float(ev), reduced_mass=reduced_mass, unit_system=unit_system)
            mu_used = kin.reduced_mass
            hb_used = kin.hbar
            pw = RadialScatteringSolver.solve_partial_wave(l, pot, kin, config=radial_config)
            phases[idx] = pw.phase_shift

        return cls.analyze_phase_curve(
            energies=energies,
            phase_shifts=phases,
            l=l,
            reduced_mass=mu_used,
            hbar=hb_used,
            potential_name=pot.name
        )
