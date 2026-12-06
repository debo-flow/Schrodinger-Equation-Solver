"""
Analytical Leading-Order Hydrogenic Fine Structure Engine (Milestone 34).

Evaluates:
  - Non-relativistic energy E_n
  - Individual corrections: Delta E_rel, Delta E_SO, Delta E_Darwin
  - Combined leading-order fine-structure formula:
        Delta E_{nj} = (mu * c^2 * (Z * alpha)^4 / (2 * n^3)) * [3 / (4 * n) - 1 / (j + 1/2)]
  - Verifies exact consistency |Delta E_rel + Delta E_SO + Delta E_Darwin - Delta E_{nj}| == 0
    without double-counting any term
  - Analyzes ideal Dirac (n, j) degeneracy (e.g., 2s_{1/2} and 2p_{1/2} coincide)
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from schrodinger.hydrogen.energies import HydrogenEnergyEngine
from schrodinger.hydrogen.quantum_numbers import HydrogenQuantumNumbers
from schrodinger.spin.coupling import ClebschGordanEngine
from schrodinger.spin.states import format_half_integer
from .angular import FineStructureQuantumNumbers
from .constants import FineStructureConstants
from .terms import (
    DarwinCorrection,
    RelativisticKineticCorrection,
    SpinOrbitInteraction
)


@dataclass(frozen=True)
class FineStructureStateResult:
    """Complete fine-structure energy breakdown for a single (n, l, j) hydrogenic state."""
    qn: FineStructureQuantumNumbers
    Z: int
    non_relativistic_energy: float
    relativistic_shift: float
    spin_orbit_shift: float
    darwin_shift: float
    total_fine_structure_shift: float
    combined_formula_shift: float
    decomposition_consistency_error: float
    corrected_energy: float
    # Convenience eV and spectroscopic conversions
    non_relativistic_energy_ev: float
    total_shift_ev: float
    corrected_energy_ev: float
    energy_unit: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.qn.spectroscopic_label,
            "n": self.qn.n,
            "l": self.qn.l,
            "j": format_half_integer(self.qn.j),
            "j_degeneracy": self.qn.j_degeneracy,
            "E_nonrel": self.non_relativistic_energy,
            "Delta_E_rel": self.relativistic_shift,
            "Delta_E_SO": self.spin_orbit_shift,
            "Delta_E_Darwin": self.darwin_shift,
            "Delta_E_FS": self.total_fine_structure_shift,
            "E_corrected": self.corrected_energy,
            "E_nonrel_eV": self.non_relativistic_energy_ev,
            "Delta_E_FS_eV": self.total_shift_ev,
            "E_corrected_eV": self.corrected_energy_ev
        }


@dataclass(frozen=True)
class FineStructureShellReport:
    """Complete fine-structure spectrum and (n, j) degeneracy grouping for principal shell n."""
    n: int
    Z: int
    states: Tuple[FineStructureStateResult, ...]
    j_level_groups: Tuple[Tuple[Fraction, float, Tuple[str, ...], int], ...]  # (j, E_nj, labels, total_deg)
    max_shell_splitting: float
    max_shell_splitting_ev: float
    max_shell_splitting_ghz: float
    energy_unit: str

    def to_table(self) -> List[Dict[str, Any]]:
        return [st.to_dict() for st in self.states]


class AnalyticalFineStructureEngine:
    """Leading-order O((Z*alpha)^4) analytical fine-structure calculator for hydrogen-like ions."""

    def __init__(self, constants: FineStructureConstants):
        self.constants = constants
        self.energy_engine = HydrogenEnergyEngine(constants.hydrogen)

    def combined_shift(self, n: int, j: Fraction) -> float:
        """
        Combined leading-order fine-structure formula:
            Delta E_{nj} = (mu * c^2 * (Z * alpha)^4 / (2 * n^3)) * [3 / (4 * n) - 1 / (j + 1/2)].
        Do NOT add individual relativistic, spin-orbit, or Darwin shifts on top of this value.
        """
        if self.constants.alpha == 0.0:
            return 0.0
        scale = self.constants.fine_structure_scale(n)
        return float(scale * (3.0 / (4.0 * float(n)) - 1.0 / (float(j) + 0.5)))

    def evaluate_state(
        self,
        n: int,
        l: int,
        j: Any,
        m_j: Any = None,
        verify_rel_quadrature: bool = False
    ) -> FineStructureStateResult:
        qn = FineStructureQuantumNumbers(n=n, l=l, j=j, m_j=m_j)
        e_nr = self.energy_engine.energy(qn.n, unit="native")

        rel_res = RelativisticKineticCorrection.evaluate(
            qn, self.constants, verify_with_quadrature=verify_rel_quadrature
        )
        so_res = SpinOrbitInteraction.first_order_shift(qn, self.constants)
        dar_res = DarwinCorrection.evaluate(qn, self.constants)

        sum_shift = rel_res.energy_shift + so_res.energy_shift + dar_res.energy_shift
        comb_shift = self.combined_shift(qn.n, qn.j)
        scale_ref = max(abs(comb_shift), 1e-30)
        consistency_err = abs(sum_shift - comb_shift) / scale_ref if abs(comb_shift) > 0.0 else abs(sum_shift)

        e_corr = e_nr + comb_shift
        return FineStructureStateResult(
            qn=qn,
            Z=self.constants.Z,
            non_relativistic_energy=e_nr,
            relativistic_shift=rel_res.energy_shift,
            spin_orbit_shift=so_res.energy_shift,
            darwin_shift=dar_res.energy_shift,
            total_fine_structure_shift=sum_shift,
            combined_formula_shift=comb_shift,
            decomposition_consistency_error=consistency_err,
            corrected_energy=e_corr,
            non_relativistic_energy_ev=self.constants.energy_to_ev(e_nr),
            total_shift_ev=self.constants.energy_to_ev(comb_shift),
            corrected_energy_ev=self.constants.energy_to_ev(e_corr),
            energy_unit=self.constants.energy_unit_label
        )

    def analyze_shell(self, n: int) -> FineStructureShellReport:
        """Evaluates all (l, j) fine-structure sublevels in principal shell n and groups degenerate (n, j) levels."""
        HydrogenQuantumNumbers(n=n)
        ni = int(n)
        states: List[FineStructureStateResult] = []
        by_j: Dict[Fraction, List[FineStructureStateResult]] = {}

        for lv in range(ni):
            for j_val in sorted(ClebschGordanEngine.allowed_total_j(lv, Fraction(1, 2))):
                st = self.evaluate_state(ni, lv, j_val, m_j=j_val)
                states.append(st)
                by_j.setdefault(j_val, []).append(st)

        states.sort(key=lambda s: (s.corrected_energy, s.qn.l))
        groups = tuple(
            (
                j_val,
                grp[0].corrected_energy,
                tuple(s.qn.spectroscopic_label for s in grp),
                sum(s.qn.j_degeneracy for s in grp)
            )
            for j_val, grp in sorted(by_j.items(), key=lambda kv: kv[0])
        )
        energies = [s.corrected_energy for s in states]
        max_split = max(energies) - min(energies) if len(energies) > 1 else 0.0

        return FineStructureShellReport(
            n=ni,
            Z=self.constants.Z,
            states=tuple(states),
            j_level_groups=groups,
            max_shell_splitting=max_split,
            max_shell_splitting_ev=self.constants.energy_to_ev(max_split),
            max_shell_splitting_ghz=self.constants.energy_to_ghz(max_split),
            energy_unit=self.constants.energy_unit_label
        )

    def splitting_between(self, state_a: FineStructureStateResult, state_b: FineStructureStateResult) -> Dict[str, float]:
        """Returns signed and spectroscopic energy splitting E_b - E_a."""
        de = state_b.corrected_energy - state_a.corrected_energy
        return {
            "delta_E_native": de,
            "delta_E_eV": self.constants.energy_to_ev(de),
            "frequency_GHz": self.constants.energy_to_ghz(de),
            "wavenumber_cm_inv": self.constants.energy_to_cm_inv(de)
        }
