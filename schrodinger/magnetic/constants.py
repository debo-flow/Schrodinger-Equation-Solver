"""
Trusted Physical Constants and Unit Conversions for Magnetic & Zeeman Physics.

All SI physical constants are sourced directly from `scipy.constants` (CODATA):
  - e      : elementary charge [C]
  - m_e    : electron mass [kg]
  - hbar   : reduced Planck constant [J * s]
  - h      : Planck constant [J * s]
  - mu_B   : Bohr magneton e * hbar / (2 * m_e) [J / T]
  - mu_0   : vacuum magnetic permeability [N / A^2]
  - g_s    : positive magnitude of the electron spin g-factor (~2.00231930436)
             Note: CODATA stores `electron g factor` as negative (-2.002319...);
             we expose the positive magnitude g_s > 0 so the negative electron
             charge sign is carried explicitly in mu_S = -g_s * (mu_B / hbar) * S.
"""

from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional
from scipy import constants as sc

from schrodinger.exceptions import InvalidPhysicalParameterError


MagneticUnitSystem = Literal["si", "atomic", "dimensionless"]


# Exact SciPy CODATA SI reference values
ELEMENTARY_CHARGE_SI: float = float(sc.e)
ELECTRON_MASS_SI: float = float(sc.m_e)
HBAR_SI: float = float(sc.hbar)
PLANCK_H_SI: float = float(sc.h)
SPEED_OF_LIGHT_SI: float = float(sc.c)
VACUUM_PERMEABILITY_SI: float = float(sc.mu_0)
BOHR_MAGNETON_SI: float = float(sc.physical_constants["Bohr magneton"][0])
ELECTRON_G_FACTOR_CODATA: float = abs(float(sc.physical_constants["electron g factor"][0]))
ELECTRON_G_FACTOR_DIRAC: float = 2.0
ELECTRON_ORBITAL_G_FACTOR: float = 1.0


@dataclass(frozen=True)
class MagneticConstants:
    """Self-consistent set of magnetic and quantum constants for a chosen unit system."""
    unit_system: MagneticUnitSystem
    elementary_charge: float
    electron_mass: float
    hbar: float
    planck_h: float
    bohr_magneton: float
    vacuum_permeability: float
    g_s: float
    g_l: float
    energy_unit_label: str
    field_unit_label: str
    moment_unit_label: str
    frequency_unit_label: str

    def __post_init__(self) -> None:
        for attr in ("elementary_charge", "electron_mass", "hbar", "planck_h", "bohr_magneton", "vacuum_permeability"):
            val = getattr(self, attr)
            if not math.isfinite(val) or val <= 0.0:
                raise InvalidPhysicalParameterError(f"Physical constant '{attr}' must be finite and > 0. Got: {val}.")
        if not math.isfinite(self.g_s) or self.g_s <= 0.0:
            raise InvalidPhysicalParameterError(f"Electron spin g-factor g_s must be finite and > 0. Got: {self.g_s}.")
        if not math.isfinite(self.g_l) or self.g_l < 0.0:
            raise InvalidPhysicalParameterError(f"Orbital g-factor g_l must be finite and >= 0. Got: {self.g_l}.")

    @property
    def mu_b(self) -> float:
        """Convenience alias for bohr_magneton."""
        return self.bohr_magneton

    @property
    def gyromagnetic_ratio_orbital(self) -> float:
        """Magnitude of orbital gyromagnetic ratio gamma_L = mu_B / hbar = e / (2 m_e)."""
        return self.bohr_magneton / self.hbar

    @property
    def gyromagnetic_ratio_spin(self) -> float:
        """Magnitude of spin gyromagnetic ratio gamma_S = g_s * mu_B / hbar."""
        return self.g_s * self.bohr_magneton / self.hbar

    def to_dict(self) -> Dict[str, object]:
        return {
            "unit_system": self.unit_system,
            "elementary_charge": self.elementary_charge,
            "electron_mass": self.electron_mass,
            "hbar": self.hbar,
            "planck_h": self.planck_h,
            "bohr_magneton": self.bohr_magneton,
            "vacuum_permeability": self.vacuum_permeability,
            "g_s": self.g_s,
            "g_l": self.g_l,
            "energy_unit": self.energy_unit_label,
            "field_unit": self.field_unit_label,
            "moment_unit": self.moment_unit_label,
            "frequency_unit": self.frequency_unit_label
        }


def get_magnetic_constants(
    unit_system: MagneticUnitSystem = "si",
    g_s: Optional[float] = None,
    g_l: float = ELECTRON_ORBITAL_G_FACTOR,
    bohr_magneton_override: Optional[float] = None,
    hbar_override: Optional[float] = None
) -> MagneticConstants:
    """
    Constructs a validated `MagneticConstants` bundle.

    Supported unit systems:
      - 'si' (default)  : Exact CODATA SI units (J, T, J/T, Hz) from `scipy.constants`.
      - 'atomic'        : Hartree atomic units (e = m_e = hbar = 1, h = 2*pi, mu_B = 0.5).
      - 'dimensionless' : Scaled computational units (e = m_e = hbar = mu_B = 1, h = 2*pi).
    """
    if unit_system not in ("si", "atomic", "dimensionless"):
        raise InvalidPhysicalParameterError(
            f"Unsupported magnetic unit_system '{unit_system}'. Use 'si', 'atomic', or 'dimensionless'."
        )

    g_s_val = ELECTRON_G_FACTOR_CODATA if g_s is None else float(g_s)

    if unit_system == "si":
        hb = HBAR_SI if hbar_override is None else float(hbar_override)
        h_val = PLANCK_H_SI if hbar_override is None else (2.0 * math.pi * hb)
        mu_b = BOHR_MAGNETON_SI if bohr_magneton_override is None else float(bohr_magneton_override)
        return MagneticConstants(
            unit_system="si",
            elementary_charge=ELEMENTARY_CHARGE_SI,
            electron_mass=ELECTRON_MASS_SI,
            hbar=hb,
            planck_h=h_val,
            bohr_magneton=mu_b,
            vacuum_permeability=VACUUM_PERMEABILITY_SI,
            g_s=g_s_val,
            g_l=float(g_l),
            energy_unit_label="J",
            field_unit_label="T",
            moment_unit_label="J/T",
            frequency_unit_label="Hz"
        )

    if unit_system == "atomic":
        hb = 1.0 if hbar_override is None else float(hbar_override)
        mu_b = 0.5 if bohr_magneton_override is None else float(bohr_magneton_override)
        return MagneticConstants(
            unit_system="atomic",
            elementary_charge=1.0,
            electron_mass=1.0,
            hbar=hb,
            planck_h=2.0 * math.pi * hb,
            bohr_magneton=mu_b,
            vacuum_permeability=1.0,
            g_s=g_s_val,
            g_l=float(g_l),
            energy_unit_label="Ha",
            field_unit_label="B_0 (a.u.)",
            moment_unit_label="a.u.",
            frequency_unit_label="a.u."
        )

    # Dimensionless scaled units (hbar = 1, mu_B = 1)
    hb = 1.0 if hbar_override is None else float(hbar_override)
    mu_b = 1.0 if bohr_magneton_override is None else float(bohr_magneton_override)
    return MagneticConstants(
        unit_system="dimensionless",
        elementary_charge=1.0,
        electron_mass=1.0,
        hbar=hb,
        planck_h=2.0 * math.pi * hb,
        bohr_magneton=mu_b,
        vacuum_permeability=1.0,
        g_s=g_s_val,
        g_l=float(g_l),
        energy_unit_label="a.u.",
        field_unit_label="a.u.",
        moment_unit_label="a.u.",
        frequency_unit_label="a.u."
    )


def joules_to_ev(energy_joules: float) -> float:
    """Converts SI energy from Joules to electron-volts (eV)."""
    return float(energy_joules) / ELEMENTARY_CHARGE_SI


def ev_to_joules(energy_ev: float) -> float:
    """Converts energy from electron-volts (eV) to SI Joules."""
    return float(energy_ev) * ELEMENTARY_CHARGE_SI


def energy_to_frequency_hz(delta_energy: float, constants: Optional[MagneticConstants] = None) -> float:
    """Computes transition frequency nu = |Delta E| / h."""
    c = constants if constants is not None else get_magnetic_constants("si")
    return abs(float(delta_energy)) / c.planck_h


def energy_to_wavenumber_cm_inv(delta_energy_joules: float) -> float:
    """Converts SI transition energy [J] to spectroscopic wavenumber [cm^-1]."""
    return abs(float(delta_energy_joules)) / (PLANCK_H_SI * SPEED_OF_LIGHT_SI * 100.0)
