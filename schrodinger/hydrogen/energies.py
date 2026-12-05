"""
Analytical Non-Relativistic Hydrogen-Like Energy Level Engine (Milestone 33).

Formulas:
  - SI units:
        E_n = -mu * Z^2 * e^4 / [2 * (4 * pi * eps_0)^2 * hbar^2 * n^2]   [J]
  - Atomic units:
        E_n = -mu_r * Z^2 / (2 * n^2)                                     [Ha]
  - Infinite nuclear mass hydrogen ground state (Z=1, n=1, mu = m_e):
        E_1 = -0.5 Ha = -13.60569312... eV.
  - Proton reduced-mass hydrogen ground state (Z=1, n=1, mu = m_e m_p / (m_e + m_p)):
        E_1 = -13.59828726... eV.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional
from .foundation import (
    COULOMB_KE_E2_SI,
    ELECTRON_MASS_SI,
    HARTREE_TO_EV,
    HBAR_SI,
    HydrogenModelConfig,
    HydrogenPhysicsConstants,
    PLANCK_H_SI
)
from .quantum_numbers import HydrogenDegeneracyAnalyzer, HydrogenQuantumNumbers


EnergyUnit = Literal["native", "ev", "hartree", "joules"]


@dataclass(frozen=True)
class HydrogenEnergyLevel:
    """Analytical energy-level record for principal shell n."""
    n: int
    Z: int
    energy_native: float
    energy_unit: str
    energy_hartree: float
    energy_ev: float
    energy_joules: float
    binding_energy_ev: float
    orbital_degeneracy: int
    spin_orbital_degeneracy: int
    is_infinite_nuclear_mass: bool


class HydrogenEnergyEngine:
    """Computes analytical hydrogenic energy levels, binding energies, transitions, and mass comparisons."""

    def __init__(self, constants: HydrogenPhysicsConstants):
        self.constants = constants

    def energy(self, n: int, unit: EnergyUnit = "native") -> float:
        """Computes non-relativistic energy E_n in 'native' (Ha or J), 'ev', 'hartree', or 'joules'."""
        HydrogenQuantumNumbers(n=n)
        ni = int(n)
        c = self.constants
        if c.unit_system == "si":
            e_native = -(c.reduced_mass_si * ((float(c.Z) * COULOMB_KE_E2_SI) ** 2)) / (2.0 * (HBAR_SI ** 2) * (ni ** 2))
        else:
            e_native = -(c.reduced_mass_ratio * (float(c.Z) ** 2)) / (2.0 * (ni ** 2))

        if unit == "native":
            return float(e_native)
        if unit == "ev":
            return c.energy_to_ev(e_native)
        if unit == "hartree":
            return c.energy_to_hartree(e_native)
        if unit == "joules":
            return c.energy_to_joules(e_native)
        raise ValueError(f"Unsupported energy unit '{unit}'. Use 'native', 'ev', 'hartree', or 'joules'.")

    def ground_state_energy(self, unit: EnergyUnit = "native") -> float:
        return self.energy(1, unit=unit)

    def binding_energy(self, n: int, unit: EnergyUnit = "native") -> float:
        """Ionization / binding energy B_n = -E_n > 0 required to free the electron from shell n."""
        return -self.energy(n, unit=unit)

    def energy_difference(self, n_initial: int, n_final: int, unit: EnergyUnit = "native") -> float:
        """Signed transition energy Delta E = E_{n_final} - E_{n_initial}."""
        return self.energy(n_final, unit=unit) - self.energy(n_initial, unit=unit)

    def transition_frequency_hz(self, n_initial: int, n_final: int) -> float:
        """Photon frequency nu = |E_{n_final} - E_{n_initial}| / h in Hz."""
        de_j = abs(self.energy_difference(n_initial, n_final, unit="joules"))
        return float(de_j / PLANCK_H_SI)

    def level(self, n: int) -> HydrogenEnergyLevel:
        e_nat = self.energy(n, unit="native")
        e_ev = self.energy(n, unit="ev")
        return HydrogenEnergyLevel(
            n=int(n),
            Z=self.constants.Z,
            energy_native=e_nat,
            energy_unit=self.constants.energy_unit_label,
            energy_hartree=self.energy(n, unit="hartree"),
            energy_ev=e_ev,
            energy_joules=self.energy(n, unit="joules"),
            binding_energy_ev=-e_ev,
            orbital_degeneracy=HydrogenDegeneracyAnalyzer.orbital_degeneracy(n),
            spin_orbital_degeneracy=HydrogenDegeneracyAnalyzer.spin_orbital_degeneracy(n),
            is_infinite_nuclear_mass=self.constants.is_infinite_nuclear_mass
        )

    def energy_table(self, n_max: int = 5) -> List[Dict[str, Any]]:
        """Generates a structured energy-level and degeneracy table for n = 1 .. n_max."""
        rows: List[Dict[str, Any]] = []
        for n_val in range(1, int(n_max) + 1):
            lv = self.level(n_val)
            rows.append({
                "n": lv.n,
                "E_Hartree": lv.energy_hartree,
                "E_eV": lv.energy_ev,
                "E_Joules": lv.energy_joules,
                "Binding_eV": lv.binding_energy_ev,
                "g_orbital": lv.orbital_degeneracy,
                "g_total": lv.spin_orbital_degeneracy
            })
        return rows

    def compare_reduced_vs_infinite_mass(self, n: int = 1) -> Dict[str, Any]:
        """Explicitly distinguishes reduced-mass hydrogenic energy from the infinite nuclear mass limit."""
        inf_cfg = HydrogenModelConfig(Z=self.constants.Z, unit_system=self.constants.unit_system, use_reduced_mass=False)
        inf_eng = HydrogenEnergyEngine(HydrogenPhysicsConstants.from_config(inf_cfg))
        e_cur_ev = self.energy(n, unit="ev")
        e_inf_ev = inf_eng.energy(n, unit="ev")
        return {
            "n": int(n),
            "Z": self.constants.Z,
            "current_model_eV": e_cur_ev,
            "infinite_nuclear_mass_eV": e_inf_ev,
            "mass_shift_eV": e_cur_ev - e_inf_ev,
            "relative_shift": abs(e_cur_ev - e_inf_ev) / abs(e_inf_ev),
            "reduced_mass_ratio": self.constants.reduced_mass_ratio,
            "current_note": self.constants.nuclear_mass_note
        }
