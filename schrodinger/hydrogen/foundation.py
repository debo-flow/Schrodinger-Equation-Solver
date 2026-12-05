"""
Hydrogen Atom Physical Foundation & Coulomb Potential Bridge (Milestone 33).

Physical Model & Assumptions:
  - Non-relativistic, single-electron, spin-independent Coulomb Schrödinger model:
        [-hbar^2 / (2 * mu) * nabla^2 - Z * e^2 / (4 * pi * eps_0 * r)] Psi = E Psi
  - Reduced mass:
        mu = (m_e * m_N) / (m_e + m_N),   mu_r = mu / m_e.
  - Reduced-mass Bohr radius:
        a_mu = 4 * pi * eps_0 * hbar^2 / (mu * e^2) = a_0 / mu_r.
  - Excludes relativistic fine structure (Dirac kinetic/Darwin/spin-orbit),
    hyperfine nuclear-spin coupling, and QED Lamb shift (deferred to future work).
  - Reuses Milestone 30's `CoulombRadialPotential` directly so the r = 0 physical
    singularity is strictly preserved and never silently replaced with a finite value.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Literal, Optional
from scipy import constants as sc

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.radial.potentials import CoulombRadialPotential


HydrogenUnitSystem = Literal["atomic", "si"]


# CODATA SI constants sourced directly from scipy.constants
ELECTRON_MASS_SI: float = float(sc.m_e)
PROTON_MASS_SI: float = float(sc.m_p)
ATOMIC_MASS_UNIT_SI: float = float(sc.u)
ELEMENTARY_CHARGE_SI: float = float(sc.e)
EPSILON_0_SI: float = float(sc.epsilon_0)
HBAR_SI: float = float(sc.hbar)
PLANCK_H_SI: float = float(sc.h)
BOHR_RADIUS_SI: float = float(sc.physical_constants["Bohr radius"][0])
HARTREE_ENERGY_SI: float = float(sc.physical_constants["Hartree energy"][0])
HARTREE_TO_EV: float = float(sc.physical_constants["Hartree energy in eV"][0])
COULOMB_KE_E2_SI: float = (ELEMENTARY_CHARGE_SI ** 2) / (4.0 * math.pi * EPSILON_0_SI)


@dataclass(frozen=True)
class HydrogenModelConfig:
    """Validated physical specification for a hydrogen atom or hydrogen-like ion."""
    Z: int = 1
    unit_system: HydrogenUnitSystem = "atomic"
    use_reduced_mass: bool = True
    nuclear_mass_si: Optional[float] = None
    mass_number: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.Z, (int, bool)) or isinstance(self.Z, bool) or int(self.Z) < 1:
            raise InvalidPhysicalParameterError(
                f"Nuclear charge Z must be a positive integer (1, 2, 3, ...). Received: {self.Z!r}."
            )
        if self.unit_system not in ("atomic", "si"):
            raise InvalidPhysicalParameterError(
                f"unit_system must be 'atomic' or 'si'. Received: '{self.unit_system}'."
            )
        if self.nuclear_mass_si is not None:
            m_n = float(self.nuclear_mass_si)
            if not math.isfinite(m_n) or m_n <= 0.0:
                raise InvalidPhysicalParameterError(f"nuclear_mass_si must be finite and > 0. Got: {m_n}.")
        if self.mass_number is not None:
            if isinstance(self.mass_number, bool) or not isinstance(self.mass_number, int) or self.mass_number < 1:
                raise InvalidPhysicalParameterError(f"mass_number A must be an integer >= 1. Got: {self.mass_number}.")


@dataclass(frozen=True)
class HydrogenPhysicsConstants:
    """Self-consistent reduced-mass and length/energy scales for a hydrogen-like ion."""
    Z: int
    unit_system: HydrogenUnitSystem
    electron_mass_si: float
    nuclear_mass_si: float             # math.inf when infinite nuclear mass approximation is active
    reduced_mass_si: float
    reduced_mass_ratio: float          # mu_r = mu / m_e (<= 1.0)
    effective_mass: float              # mu_r in atomic units, mu [kg] in SI
    hbar: float                        # 1.0 in atomic units, hbar [J*s] in SI
    bohr_radius_inf_si: float          # a_0 [m]
    bohr_radius_mu: float              # a_mu in active length units (a_0 / mu_r in SI, 1 / mu_r in atomic)
    coulomb_coupling: float            # Z * e^2/(4*pi*eps0) in SI, Z in atomic
    is_infinite_nuclear_mass: bool
    nuclear_mass_note: str
    length_unit_label: str
    energy_unit_label: str

    @classmethod
    def from_config(cls, config: HydrogenModelConfig) -> "HydrogenPhysicsConstants":
        z_int = int(config.Z)
        if not config.use_reduced_mass:
            m_n = math.inf
            mu_si = ELECTRON_MASS_SI
            mu_r = 1.0
            is_inf = True
            note = "Infinite nuclear mass approximation (m_N -> inf, mu = m_e)."
        elif config.nuclear_mass_si is not None:
            m_n = float(config.nuclear_mass_si)
            mu_si = (ELECTRON_MASS_SI * m_n) / (ELECTRON_MASS_SI + m_n)
            mu_r = mu_si / ELECTRON_MASS_SI
            is_inf = False
            note = f"Finite nuclear mass m_N = {m_n:.6e} kg (user-specified)."
        elif config.mass_number is not None:
            m_n = float(config.mass_number) * ATOMIC_MASS_UNIT_SI
            mu_si = (ELECTRON_MASS_SI * m_n) / (ELECTRON_MASS_SI + m_n)
            mu_r = mu_si / ELECTRON_MASS_SI
            is_inf = False
            note = f"Finite nuclear mass m_N = {config.mass_number} u (mass number A={config.mass_number})."
        elif z_int == 1:
            m_n = PROTON_MASS_SI
            mu_si = (ELECTRON_MASS_SI * m_n) / (ELECTRON_MASS_SI + m_n)
            mu_r = mu_si / ELECTRON_MASS_SI
            is_inf = False
            note = "Standard 1H proton nuclear mass m_N = m_p (CODATA)."
        else:
            # For Z > 1 without an explicit isotope/nuclear mass, do not guess an arbitrary mass number
            m_n = math.inf
            mu_si = ELECTRON_MASS_SI
            mu_r = 1.0
            is_inf = True
            note = (
                f"Infinite nuclear mass approximation for Z={z_int} "
                "(pass nuclear_mass_si or mass_number for isotope-specific reduced mass)."
            )

        if config.unit_system == "si":
            a_mu = BOHR_RADIUS_SI / mu_r
            return cls(
                Z=z_int,
                unit_system="si",
                electron_mass_si=ELECTRON_MASS_SI,
                nuclear_mass_si=m_n,
                reduced_mass_si=mu_si,
                reduced_mass_ratio=mu_r,
                effective_mass=mu_si,
                hbar=HBAR_SI,
                bohr_radius_inf_si=BOHR_RADIUS_SI,
                bohr_radius_mu=a_mu,
                coulomb_coupling=float(z_int) * COULOMB_KE_E2_SI,
                is_infinite_nuclear_mass=is_inf,
                nuclear_mass_note=note,
                length_unit_label="m",
                energy_unit_label="J"
            )

        a_mu_au = 1.0 / mu_r
        return cls(
            Z=z_int,
            unit_system="atomic",
            electron_mass_si=ELECTRON_MASS_SI,
            nuclear_mass_si=m_n,
            reduced_mass_si=mu_si,
            reduced_mass_ratio=mu_r,
            effective_mass=mu_r,
            hbar=1.0,
            bohr_radius_inf_si=BOHR_RADIUS_SI,
            bohr_radius_mu=a_mu_au,
            coulomb_coupling=float(z_int),
            is_infinite_nuclear_mass=is_inf,
            nuclear_mass_note=note,
            length_unit_label="a_0",
            energy_unit_label="Ha"
        )

    def energy_to_ev(self, energy: float) -> float:
        """Converts energy in active unit system (Ha or J) to eV."""
        if self.unit_system == "si":
            return float(energy) / ELEMENTARY_CHARGE_SI
        return float(energy) * HARTREE_TO_EV

    def energy_to_hartree(self, energy: float) -> float:
        """Converts energy in active unit system (Ha or J) to Hartree."""
        if self.unit_system == "si":
            return float(energy) / HARTREE_ENERGY_SI
        return float(energy)

    def energy_to_joules(self, energy: float) -> float:
        """Converts energy in active unit system (Ha or J) to Joules."""
        if self.unit_system == "si":
            return float(energy)
        return float(energy) * HARTREE_ENERGY_SI

    def to_dict(self) -> Dict[str, Any]:
        return {
            "Z": self.Z,
            "unit_system": self.unit_system,
            "reduced_mass_si_kg": self.reduced_mass_si,
            "reduced_mass_ratio": self.reduced_mass_ratio,
            "bohr_radius_mu": self.bohr_radius_mu,
            "length_unit": self.length_unit_label,
            "energy_unit": self.energy_unit_label,
            "is_infinite_nuclear_mass": self.is_infinite_nuclear_mass,
            "nuclear_mass_note": self.nuclear_mass_note
        }


def create_hydrogen_coulomb_potential(constants: HydrogenPhysicsConstants) -> CoulombRadialPotential:
    """
    Constructs a Milestone 30 `CoulombRadialPotential` matching `constants` (SI or atomic).
    Preserves the exact physical 1/r singularity at r = 0 without arbitrary softening.
    """
    radial_units: Literal["dimensionless", "si"] = "si" if constants.unit_system == "si" else "dimensionless"
    return CoulombRadialPotential(
        nuclear_charge=float(constants.Z),
        unit_system=radial_units
    )
