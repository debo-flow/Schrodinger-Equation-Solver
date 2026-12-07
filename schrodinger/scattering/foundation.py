"""
Non-Relativistic Quantum Scattering Foundation, Kinematics & Cross-Section Units.

Relative two-body scattering kinematics:
  - Reduced mass:   mu = (m_1 * m_2) / (m_1 + m_2)  (or single effective mass)
  - Scattering E:   E = hbar^2 * k^2 / (2 * mu) > 0  (strictly positive continuum)
  - Wave number:    k = sqrt(2 * mu * E) / hbar
  - Momentum:       p = hbar * k

Cross-section unit conversions:
  - Atomic area unit:  1 a_0^2 = (5.29177210903e-11 m)^2 ~ 2.800285205e-21 m^2
  - Square meters:     1 m^2
  - Square cm:         1 m^2 = 1e4 cm^2
  - Barns:             1 barn = 1e-28 m^2 = 1e-24 cm^2
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Literal, Optional, Union
import numpy as np
from scipy import constants as sc

from schrodinger.exceptions import InvalidPhysicalParameterError


ScatteringUnitSystem = Literal["atomic", "si"]
CrossSectionUnit = Literal["native", "a0^2", "m^2", "cm^2", "barn"]


HBAR_SI: float = float(sc.hbar)
ELECTRON_MASS_SI: float = float(sc.m_e)
BOHR_RADIUS_SI: float = float(sc.physical_constants["Bohr radius"][0])
BOHR_AREA_M2: float = BOHR_RADIUS_SI ** 2
BARN_IN_M2: float = 1e-28
CM2_IN_M2: float = 1e-4


@dataclass(frozen=True)
class ScatteringConstants:
    """Self-consistent physical constants for atomic or SI scattering calculations."""
    unit_system: ScatteringUnitSystem
    hbar: float
    default_mass: float
    length_unit_label: str
    energy_unit_label: str
    area_unit_label: str
    area_to_m2: float

    @classmethod
    def for_unit_system(cls, unit_system: ScatteringUnitSystem = "atomic") -> "ScatteringConstants":
        if unit_system == "atomic":
            return cls(
                unit_system="atomic",
                hbar=1.0,
                default_mass=1.0,
                length_unit_label="a_0",
                energy_unit_label="Ha",
                area_unit_label="a_0^2",
                area_to_m2=BOHR_AREA_M2
            )
        if unit_system == "si":
            return cls(
                unit_system="si",
                hbar=HBAR_SI,
                default_mass=ELECTRON_MASS_SI,
                length_unit_label="m",
                energy_unit_label="J",
                area_unit_label="m^2",
                area_to_m2=1.0
            )
        raise InvalidPhysicalParameterError(
            f"Unsupported unit_system '{unit_system}'. Use 'atomic' or 'si'."
        )


def compute_reduced_mass(m1: float, m2: float) -> float:
    """Computes two-body reduced mass mu = (m1 * m2) / (m1 + m2) for positive finite masses."""
    a, b = float(m1), float(m2)
    if not (math.isfinite(a) and a > 0.0) or not ((math.isfinite(b) or math.isinf(b)) and b > 0.0):
        raise InvalidPhysicalParameterError(f"Particle masses must be > 0 (m2 may be inf). Got m1={m1}, m2={m2}.")
    if math.isinf(b):
        return a
    return (a * b) / (a + b)


@dataclass(frozen=True)
class ScatteringKinematics:
    """Validated positive-energy scattering kinematics distinguishing continuum states from bound states."""
    energy: float
    reduced_mass: float
    hbar: float
    wave_number: float
    relative_momentum: float
    de_broglie_wavelength: float
    unit_system: ScatteringUnitSystem
    constants: ScatteringConstants

    @classmethod
    def from_energy(
        cls,
        energy: float,
        reduced_mass: Optional[float] = None,
        m1: Optional[float] = None,
        m2: Optional[float] = None,
        unit_system: ScatteringUnitSystem = "atomic",
        hbar_override: Optional[float] = None
    ) -> "ScatteringKinematics":
        consts = ScatteringConstants.for_unit_system(unit_system)
        hb = consts.hbar if hbar_override is None else float(hbar_override)
        if not math.isfinite(hb) or hb <= 0.0:
            raise InvalidPhysicalParameterError(f"hbar must be finite and > 0. Got: {hb}.")

        e_val = float(energy)
        if not math.isfinite(e_val) or e_val <= 0.0:
            raise InvalidPhysicalParameterError(
                f"Scattering states require strictly positive continuum energy E > 0 "
                f"(negative energies belong to bound-state solvers). Received E = {energy}."
            )

        if reduced_mass is not None:
            mu = float(reduced_mass)
            if not math.isfinite(mu) or mu <= 0.0:
                raise InvalidPhysicalParameterError(f"reduced_mass must be finite and > 0. Got: {mu}.")
        elif m1 is not None and m2 is not None:
            mu = compute_reduced_mass(m1, m2)
        else:
            mu = consts.default_mass

        k = math.sqrt(2.0 * mu * e_val) / hb
        p = hb * k
        lam = (2.0 * math.pi) / k
        return cls(
            energy=e_val,
            reduced_mass=mu,
            hbar=hb,
            wave_number=k,
            relative_momentum=p,
            de_broglie_wavelength=lam,
            unit_system=unit_system,
            constants=consts
        )

    @classmethod
    def from_wave_number(
        cls,
        k: float,
        reduced_mass: Optional[float] = None,
        unit_system: ScatteringUnitSystem = "atomic",
        hbar_override: Optional[float] = None
    ) -> "ScatteringKinematics":
        consts = ScatteringConstants.for_unit_system(unit_system)
        hb = consts.hbar if hbar_override is None else float(hbar_override)
        mu = consts.default_mass if reduced_mass is None else float(reduced_mass)
        kv = float(k)
        if not math.isfinite(kv) or kv <= 0.0:
            raise InvalidPhysicalParameterError(f"Wave number k must be finite and > 0. Got: {k}.")
        energy = (hb * hb * kv * kv) / (2.0 * mu)
        return cls.from_energy(energy=energy, reduced_mass=mu, unit_system=unit_system, hbar_override=hb)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "energy": self.energy,
            "energy_unit": self.constants.energy_unit_label,
            "reduced_mass": self.reduced_mass,
            "wave_number_k": self.wave_number,
            "relative_momentum": self.relative_momentum,
            "de_broglie_wavelength": self.de_broglie_wavelength,
            "unit_system": self.unit_system
        }


def convert_cross_section(
    value: Union[float, np.ndarray],
    from_unit_system: ScatteringUnitSystem,
    to_unit: CrossSectionUnit = "native"
) -> Union[float, np.ndarray]:
    """
    Converts differential or total cross-sections between native units ('a0^2' or 'm^2')
    and physical area units ('m^2', 'cm^2', 'barn', 'a0^2').
    """
    consts = ScatteringConstants.for_unit_system(from_unit_system)
    if to_unit == "native":
        return value

    is_scalar = np.ndim(value) == 0
    arr_m2 = np.asarray(value, dtype=np.float64) * consts.area_to_m2

    if to_unit == "m^2":
        out = arr_m2
    elif to_unit == "cm^2":
        out = arr_m2 / CM2_IN_M2
    elif to_unit == "barn":
        out = arr_m2 / BARN_IN_M2
    elif to_unit == "a0^2":
        out = arr_m2 / BOHR_AREA_M2
    else:
        raise InvalidPhysicalParameterError(
            f"Unsupported cross-section unit '{to_unit}'. Use 'native', 'a0^2', 'm^2', 'cm^2', or 'barn'."
        )
    return float(out) if is_scalar else out
