"""
Physical Constants & Energy Scales for Atomic Fine Structure (Milestone 34).

Wraps Milestone 33's `HydrogenPhysicsConstants` and augments it with exact CODATA
fine-structure constant `alpha` and speed of light `c` from `scipy.constants`.
Supports optional `alpha_override` for controlled theoretical verification of the
non-relativistic limit (alpha -> 0).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional
from scipy import constants as sc

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.hydrogen.foundation import (
    HARTREE_ENERGY_SI,
    HARTREE_TO_EV,
    PLANCK_H_SI,
    HydrogenModelConfig,
    HydrogenPhysicsConstants,
    HydrogenUnitSystem
)


FINE_STRUCTURE_ALPHA: float = float(sc.alpha)
SPEED_OF_LIGHT_SI: float = float(sc.c)
SPEED_OF_LIGHT_AU: float = 1.0 / FINE_STRUCTURE_ALPHA


@dataclass(frozen=True)
class FineStructureConstants:
    """Self-consistent physical constants for hydrogenic fine-structure analysis."""
    hydrogen: HydrogenPhysicsConstants
    alpha: float
    speed_of_light: float           # c in m/s (SI) or 1/alpha (atomic units)
    rest_energy_mu: float           # mu * c^2 in active energy units (J or Ha)
    z_alpha: float                  # Perturbative expansion parameter Z * alpha

    @property
    def Z(self) -> int:
        return self.hydrogen.Z

    @property
    def unit_system(self) -> HydrogenUnitSystem:
        return self.hydrogen.unit_system

    @property
    def hbar(self) -> float:
        return self.hydrogen.hbar

    @property
    def effective_mass(self) -> float:
        return self.hydrogen.effective_mass

    @property
    def bohr_radius_mu(self) -> float:
        return self.hydrogen.bohr_radius_mu

    @property
    def energy_unit_label(self) -> str:
        return self.hydrogen.energy_unit_label

    @property
    def length_unit_label(self) -> str:
        return self.hydrogen.length_unit_label

    @classmethod
    def from_hydrogen(
        cls,
        hydrogen_constants: HydrogenPhysicsConstants,
        alpha_override: Optional[float] = None
    ) -> "FineStructureConstants":
        alpha_val = FINE_STRUCTURE_ALPHA if alpha_override is None else float(alpha_override)
        if not math.isfinite(alpha_val) or alpha_val < 0.0:
            raise InvalidPhysicalParameterError(
                f"Fine-structure constant alpha must be finite and >= 0. Got: {alpha_val}."
            )

        if hydrogen_constants.unit_system == "si":
            # Keep E_n = -mu c^2 (Z alpha)^2 / (2 n^2) consistent with alpha_override:
            # Since E_n = -mu (Z e^2 / (4 pi eps_0))^2 / (2 hbar^2 n^2),
            # scaling alpha scales 1/c^2 proportionally as (alpha / alpha_codata)^2 when alpha_override is used.
            c_val = SPEED_OF_LIGHT_SI if alpha_val == FINE_STRUCTURE_ALPHA else (
                SPEED_OF_LIGHT_SI * (FINE_STRUCTURE_ALPHA / alpha_val) if alpha_val > 0.0 else math.inf
            )
            rest_e = (
                hydrogen_constants.reduced_mass_si * (SPEED_OF_LIGHT_SI ** 2)
                if alpha_val == FINE_STRUCTURE_ALPHA
                else (
                    (hydrogen_constants.reduced_mass_si * (SPEED_OF_LIGHT_SI ** 2))
                    * ((FINE_STRUCTURE_ALPHA / alpha_val) ** 2)
                    if alpha_val > 0.0 else math.inf
                )
            )
            return cls(
                hydrogen=hydrogen_constants,
                alpha=alpha_val,
                speed_of_light=c_val,
                rest_energy_mu=rest_e,
                z_alpha=float(hydrogen_constants.Z) * alpha_val
            )

        # Atomic units: c = 1 / alpha, mu * c^2 = mu_r / alpha^2 Ha
        c_au = (1.0 / alpha_val) if alpha_val > 0.0 else math.inf
        rest_au = (hydrogen_constants.reduced_mass_ratio / (alpha_val ** 2)) if alpha_val > 0.0 else math.inf
        return cls(
            hydrogen=hydrogen_constants,
            alpha=alpha_val,
            speed_of_light=c_au,
            rest_energy_mu=rest_au,
            z_alpha=float(hydrogen_constants.Z) * alpha_val
        )

    @classmethod
    def create(
        cls,
        Z: int = 1,
        unit_system: HydrogenUnitSystem = "atomic",
        use_reduced_mass: bool = True,
        nuclear_mass_si: Optional[float] = None,
        mass_number: Optional[int] = None,
        alpha_override: Optional[float] = None
    ) -> "FineStructureConstants":
        cfg = HydrogenModelConfig(
            Z=Z,
            unit_system=unit_system,
            use_reduced_mass=use_reduced_mass,
            nuclear_mass_si=nuclear_mass_si,
            mass_number=mass_number
        )
        return cls.from_hydrogen(HydrogenPhysicsConstants.from_config(cfg), alpha_override=alpha_override)

    def fine_structure_scale(self, n: int) -> float:
        """
        Fundamental fine-structure energy prefactor mu * c^2 * (Z * alpha)^4 / (2 * n^3)
        in active energy units (Ha or J). Evaluates smoothly to 0.0 when alpha == 0.
        """
        if self.alpha == 0.0:
            return 0.0
        if self.unit_system == "atomic":
            # mu_r * Z^4 * alpha^2 / (2 * n^3) Ha
            return (self.hydrogen.reduced_mass_ratio * (float(self.Z) ** 4) * (self.alpha ** 2)) / (2.0 * (float(n) ** 3))
        # SI: (mu_r * Z^4 * alpha^2 / (2 * n^3)) * E_Hartree_SI
        return (
            (self.hydrogen.reduced_mass_ratio * (float(self.Z) ** 4) * (self.alpha ** 2))
            / (2.0 * (float(n) ** 3))
        ) * HARTREE_ENERGY_SI

    def energy_to_ev(self, energy: float) -> float:
        return self.hydrogen.energy_to_ev(energy)

    def energy_to_ghz(self, energy: float) -> float:
        """Converts energy splitting to frequency in GHz: |Delta E| / h * 1e-9."""
        e_j = abs(self.hydrogen.energy_to_joules(energy))
        return float((e_j / PLANCK_H_SI) * 1e-9)

    def energy_to_cm_inv(self, energy: float) -> float:
        """Converts energy splitting to spectroscopic wavenumber in cm^-1."""
        e_j = abs(self.hydrogen.energy_to_joules(energy))
        return float(e_j / (PLANCK_H_SI * SPEED_OF_LIGHT_SI * 100.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.hydrogen.to_dict(),
            "alpha": self.alpha,
            "Z_alpha": self.z_alpha,
            "speed_of_light": self.speed_of_light,
            "rest_energy_mu": self.rest_energy_mu
        }
