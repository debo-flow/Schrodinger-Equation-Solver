"""
Dedicated Long-Range Coulomb & Rutherford Scattering Pathway (Milestone 35).

Unscreened Coulomb potentials V(r) = Z_1 * Z_2 * k_e / r decay as 1/r (slower than 1/r^2),
introducing a persistent logarithmic phase distortion -eta * ln(2*k*r) at infinity.
Ordinary short-range free-wave phase-shift matching is MATHEMATICALLY INVALID for
unscreened Coulomb potentials and is strictly separated from this module.

Implemented Exact Quantities:
  - Sommerfeld parameter:    eta = (Z_1 * Z_2 * k_e * mu) / (hbar^2 * k)
  - Coulomb phase shifts:    sigma_l(eta) = arg Gamma(l + 1 + i*eta)  via `scipy.special.loggamma`
  - Coulomb amplitude:       f_C(theta) = -[eta / (2*k*sin^2(theta/2))] * exp(-i*eta*ln(sin^2(theta/2)) + 2i*sigma_0)
  - Rutherford cross-section: d(sigma_R)/d(Omega) = |f_C(theta)|^2 = [eta / (2*k*sin^2(theta/2))]^2
                              (total integrated cross-section diverges at theta -> 0)
  - Regular Coulomb radial wavefunction F_l(eta, rho) via exact log-space normalization
    C_l(eta) = 2^l * exp(-pi*eta/2) * |Gamma(l + 1 + i*eta)| / (2l + 1)! and Numerov
    integration of F_l''(rho) + [1 - 2*eta/rho - l(l+1)/rho^2] F_l(rho) = 0.
  - Screened (Yukawa/Debye) vs. Unscreened Rutherford angular cross-section comparison.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple, Union
import numpy as np
from scipy import special

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.hydrogen.foundation import COULOMB_KE_E2_SI
from .analysis import ScatteringAnalyzer
from .foundation import (
    CrossSectionUnit,
    ScatteringKinematics,
    ScatteringUnitSystem,
    convert_cross_section
)
from .potentials import ScreenedCoulombScatteringPotential
from .radial_solver import RadialScatteringConfig


ArrayOrScalar = Union[float, np.ndarray]


@dataclass(frozen=True)
class CoulombScatteringResult:
    """Exact analytical long-range Coulomb / Rutherford scattering diagnostics."""
    z1: float
    z2: float
    kinematics: ScatteringKinematics
    sommerfeld_eta: float
    coulomb_phase_shifts: np.ndarray     # [sigma_0, sigma_1, ..., sigma_{l_max}]
    l_values: Tuple[int, ...]

    def scattering_amplitude(self, theta: ArrayOrScalar) -> Union[complex, np.ndarray]:
        """Exact Coulomb scattering amplitude f_C(theta) for theta in (0, pi]."""
        is_scalar = np.ndim(theta) == 0
        th = np.atleast_1d(np.asarray(theta, dtype=np.float64))
        if not np.all(np.isfinite(th)) or np.any(th <= 0.0) or np.any(th > math.pi + 1e-12):
            raise InvalidPhysicalParameterError(
                "Unscreened Coulomb scattering amplitude diverges at theta = 0; require 0 < theta <= pi."
            )
        s2 = np.sin(0.5 * th) ** 2
        eta = self.sommerfeld_eta
        k = self.kinematics.wave_number
        sig0 = float(self.coulomb_phase_shifts[0])
        amp = -(eta / (2.0 * k * s2)) * np.exp(-1j * eta * np.log(s2) + 2.0j * sig0)
        return complex(amp[0]) if is_scalar else amp.reshape(np.asarray(theta).shape)

    def rutherford_cross_section(
        self,
        theta: ArrayOrScalar,
        unit: CrossSectionUnit = "native"
    ) -> Union[float, np.ndarray]:
        """Exact Rutherford differential cross-section d(sigma_R)/d(Omega) = |f_C(theta)|^2."""
        f_c = self.scattering_amplitude(theta)
        ds = float(abs(f_c) ** 2) if np.ndim(theta) == 0 else (np.abs(f_c) ** 2)
        return convert_cross_section(ds, self.kinematics.unit_system, to_unit=unit)


@dataclass(frozen=True)
class ScreenedVsCoulombComparison:
    """Direct angular comparison between short-range screened Coulomb and exact Rutherford scattering."""
    theta: np.ndarray
    screening_length: float
    screened_diff_cs: np.ndarray
    rutherford_diff_cs: np.ndarray
    relative_diff: np.ndarray
    screened_total_cs: float
    rutherford_total_cs_note: str


class CoulombScatteringEngine:
    """Dedicated long-range Coulomb scattering calculator using exact special-function identities."""

    @staticmethod
    def sommerfeld_parameter(
        z1: float,
        z2: float,
        kin: ScatteringKinematics
    ) -> float:
        """Computes dimensionless Sommerfeld parameter eta = (Z_1 * Z_2 * k_e * mu) / (hbar^2 * k)."""
        k_e = COULOMB_KE_E2_SI if kin.unit_system == "si" else 1.0
        return float((float(z1) * float(z2) * k_e * kin.reduced_mass) / ((kin.hbar ** 2) * kin.wave_number))

    @staticmethod
    def coulomb_phase_shift(l: int, eta: float) -> float:
        """Exact Coulomb phase shift sigma_l(eta) = arg Gamma(l + 1 + i*eta) via SciPy loggamma."""
        if isinstance(l, bool) or not isinstance(l, (int, np.integer)) or int(l) < 0:
            raise InvalidPhysicalParameterError(f"l must be an integer >= 0. Got: {l!r}.")
        return float(np.imag(special.loggamma(complex(int(l) + 1, float(eta)))))

    @staticmethod
    def coulomb_c_factor(l: int, eta: float) -> float:
        """
        Exact Gamow/Coulomb origin normalization constant computed in log-space:
            C_l(eta) = 2^l * exp(-pi * eta / 2) * |Gamma(l + 1 + i*eta)| / (2l + 1)!.
        """
        li = int(l)
        log_c = (
            li * math.log(2.0)
            - 0.5 * math.pi * float(eta)
            + float(np.real(special.loggamma(complex(li + 1, float(eta)))))
            - float(special.gammaln(2 * li + 2))
        )
        return float(math.exp(log_c)) if log_c > -700.0 else 0.0

    @classmethod
    def regular_coulomb_wavefunction(
        cls,
        l: int,
        eta: float,
        rho_max: float,
        num_points: int = 600
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluates regular Coulomb radial function F_l(eta, rho) on [0, rho_max] via
        exact origin power-series startup + 4th-order Numerov integration of
            F_l''(rho) = [2*eta/rho + l(l+1)/rho^2 - 1] F_l(rho).
        Asymptotically satisfies F_l(eta, rho) ~ sin(rho - eta*ln(2*rho) - l*pi/2 + sigma_l).
        """
        if rho_max <= 0.0 or num_points < 20:
            raise InvalidPhysicalParameterError("rho_max must be > 0 and num_points >= 20.")
        li = int(l)
        rho = np.linspace(0.0, float(rho_max), int(num_points))
        h = float(rho[1] - rho[0])
        c_l = cls.coulomb_c_factor(li, eta)

        # Exact power-series coefficients F_l = C_l * rho^(l+1) * sum_{k=0}^4 a_k * rho^k
        # Recurrence: k*(k + 2l + 1) * a_k = 2*eta*a_{k-1} - a_{k-2}
        a = [1.0, 0.0, 0.0, 0.0, 0.0]
        a[1] = eta / (li + 1.0)
        for k_ord in range(2, 5):
            a[k_ord] = (2.0 * eta * a[k_ord - 1] - a[k_ord - 2]) / (k_ord * (k_ord + 2 * li + 1.0))

        def _series(rv: float) -> float:
            poly = a[0] + rv * (a[1] + rv * (a[2] + rv * (a[3] + rv * a[4])))
            return c_l * (rv ** (li + 1)) * poly

        f_arr = np.zeros_like(rho)
        f_arr[0] = 0.0
        f_arr[1] = _series(rho[1])
        f_arr[2] = _series(rho[2])

        g_pos = (2.0 * eta) / rho[1:] + (float(li * (li + 1)) / (rho[1:] ** 2)) - 1.0
        h2_12 = (h * h) / 12.0
        for i in range(2, rho.size - 1):
            c_prev = 1.0 - h2_12 * g_pos[i - 2]
            c_curr = 2.0 + 10.0 * h2_12 * g_pos[i - 1]
            c_next = 1.0 - h2_12 * g_pos[i]
            f_arr[i + 1] = (c_curr * f_arr[i] - c_prev * f_arr[i - 1]) / c_next

        return rho, f_arr

    @classmethod
    def analyze(
        cls,
        z1: float,
        z2: float,
        energy: float,
        reduced_mass: Optional[float] = None,
        unit_system: ScatteringUnitSystem = "atomic",
        l_max: int = 10
    ) -> CoulombScatteringResult:
        kin = ScatteringKinematics.from_energy(energy=energy, reduced_mass=reduced_mass, unit_system=unit_system)
        eta = cls.sommerfeld_parameter(z1, z2, kin)
        l_vals = tuple(range(int(l_max) + 1))
        sigmas = np.array([cls.coulomb_phase_shift(lv, eta) for lv in l_vals], dtype=np.float64)
        return CoulombScatteringResult(
            z1=float(z1),
            z2=float(z2),
            kinematics=kin,
            sommerfeld_eta=eta,
            coulomb_phase_shifts=sigmas,
            l_values=l_vals
        )

    @classmethod
    def compare_screened_vs_unscreened(
        cls,
        z1: float,
        z2: float,
        energy: float,
        screening_length: float,
        theta: np.ndarray,
        l_max: int = 15,
        reduced_mass: Optional[float] = None,
        unit_system: ScatteringUnitSystem = "atomic"
    ) -> ScreenedVsCoulombComparison:
        """Compares finite-range Debye-screened Coulomb differential cross-section against exact Rutherford."""
        th = np.asarray(theta, dtype=np.float64)
        coul = cls.analyze(z1=z1, z2=z2, energy=energy, reduced_mass=reduced_mass, unit_system=unit_system, l_max=l_max)
        ruth_ds = np.asarray(coul.rutherford_cross_section(th), dtype=np.float64)

        scr_pot = ScreenedCoulombScatteringPotential(
            z1=z1, z2=z2, screening_length=screening_length, unit_system=unit_system
        )
        r_cfg = RadialScatteringConfig(r_match=min(10.0 * screening_length, 60.0), points_per_wavelength=60)
        scr_res = ScatteringAnalyzer.solve_fixed_l_max(scr_pot, coul.kinematics, l_max=l_max, radial_config=r_cfg)
        scr_ds = np.asarray(scr_res.differential_cross_section(th), dtype=np.float64)

        rel = np.abs(scr_ds - ruth_ds) / np.maximum(ruth_ds, 1e-30)
        return ScreenedVsCoulombComparison(
            theta=th,
            screening_length=float(screening_length),
            screened_diff_cs=scr_ds,
            rutherford_diff_cs=ruth_ds,
            relative_diff=rel,
            screened_total_cs=scr_res.total_cross_section(),
            rutherford_total_cs_note="Unscreened Coulomb total cross-section diverges as theta -> 0 (finite only with screening)."
        )
