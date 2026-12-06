"""
Fine Structure + External Magnetic Field (Zeeman / Paschen-Back) Bridge (Milestone 34).

Directly integrates Milestone 34's physical radial fine-structure terms with
Milestone 32's `WeakFieldZeemanAnalyzer`, `IntermediateFieldSolver`, and
`MagneticFieldSweepEngine` — strictly avoiding double-counting of either
fine-structure or magnetic interactions:

    H_subshell(n, l; B) = [E_n + Delta E_rel(n, l) + Delta E_Darwin(n, l)] * I
                          + (xi_{nl} / hbar^2) * (L . S)
                          + (mu_B / hbar) * (L + g_s S) . B

At B = 0, eigenvalues equal E_n + Delta E_{nj} identically.
For mu_B |B| << |xi_{nl}|, eigenvalues match weak-field Landé shifts E_{nj} + mu_B g_J m_J B.
For mu_B |B| ~ |xi_{nl}| or >> |xi_{nl}|, exact numerical diagonalization captures
full intermediate mixing and the Paschen-Back transition.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Optional, Tuple, Union

from schrodinger.hydrogen.energies import HydrogenEnergyEngine
from schrodinger.magnetic.constants import (
    MagneticConstants,
    MagneticUnitSystem,
    get_magnetic_constants
)
from schrodinger.magnetic.field import ExternalMagneticField
from schrodinger.magnetic.hamiltonian import ZeemanHamiltonianConfig
from schrodinger.magnetic.regimes import (
    IntermediateFieldResult,
    IntermediateFieldSolver,
    WeakFieldZeemanAnalyzer,
    WeakFieldZeemanResult
)
from schrodinger.magnetic.sweep import (
    MagneticFieldSweepConfig,
    MagneticFieldSweepEngine,
    MagneticFieldSweepResult
)
from .angular import FineStructureQuantumNumbers
from .constants import FineStructureConstants
from .terms import (
    DarwinCorrection,
    RelativisticKineticCorrection,
    SpinOrbitInteraction
)


@dataclass(frozen=True)
class FineStructureZeemanStateResult:
    """Combined fine-structure + magnetic-field analysis for an (n, l) hydrogenic subshell."""
    n: int
    l: int
    Z: int
    field: ExternalMagneticField
    xi_nl: float
    scalar_base_energy: float               # E_n + Delta E_rel(n, l) + Delta E_Darwin(n, l)
    intermediate_result: IntermediateFieldResult
    weak_field_result: WeakFieldZeemanResult
    zeeman_to_fine_structure_ratio: Optional[float]  # mu_B * |B| / |xi_{nl}|
    coupling_regime: str

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "subshell": f"n={self.n}, l={self.l}",
            "Z": self.Z,
            "B_magnitude": self.field.magnitude,
            "B_unit": self.field.unit_label,
            "xi_nl": self.xi_nl,
            "zeeman_to_fs_ratio": self.zeeman_to_fine_structure_ratio,
            "coupling_regime": self.coupling_regime,
            "energies": [float(e) for e in self.intermediate_result.energies]
        }


class FineStructureZeemanAnalyzer:
    """Couples Milestone 34 physical radial fine-structure scales with Milestone 32 Zeeman solvers."""

    @staticmethod
    def _matching_magnetic_constants(
        fs_constants: FineStructureConstants,
        g_s: Optional[float] = None
    ) -> MagneticConstants:
        m_unit: MagneticUnitSystem = "si" if fs_constants.unit_system == "si" else "atomic"
        return get_magnetic_constants(unit_system=m_unit, g_s=g_s)

    @staticmethod
    def _subshell_base_and_xi(
        n: int,
        l: int,
        fs_constants: FineStructureConstants
    ) -> Tuple[float, float]:
        """
        Computes scalar fine-structure base energy (E_n + Delta E_rel + Delta E_Darwin)
        and radial spin-orbit coupling constant xi_{nl} for subshell (n, l).
        """
        qn_ref = FineStructureQuantumNumbers(n=n, l=l, j=Fraction(2 * l + 1, 2))
        e_nr = HydrogenEnergyEngine(fs_constants.hydrogen).energy(n, unit="native")
        d_rel = RelativisticKineticCorrection.first_order_shift_analytical(qn_ref, fs_constants)
        d_dar = DarwinCorrection.evaluate(qn_ref, fs_constants).energy_shift
        xi_nl, _ = SpinOrbitInteraction.radial_coupling_xi(n=n, l=l, constants=fs_constants)
        return float(e_nr + d_rel + d_dar), float(xi_nl)

    @classmethod
    def analyze_subshell(
        cls,
        n: int,
        l: int,
        fs_constants: FineStructureConstants,
        field: Union[ExternalMagneticField, float],
        g_s: Optional[float] = None
    ) -> FineStructureZeemanStateResult:
        """Solves H_FS + H_Z for hydrogenic subshell (n, l) at magnetic field B."""
        mc = cls._matching_magnetic_constants(fs_constants, g_s=g_s)
        b_obj = (
            field if isinstance(field, ExternalMagneticField)
            else ExternalMagneticField.along_z(float(field), unit_label=mc.field_unit_label)
        )
        base_e, xi_nl = cls._subshell_base_and_xi(n=n, l=l, fs_constants=fs_constants)

        inter = IntermediateFieldSolver.solve(
            l=l,
            s="1/2",
            field=b_obj,
            spin_orbit_coupling=xi_nl,
            unperturbed_energy=base_e,
            constants=mc
        )
        weak = WeakFieldZeemanAnalyzer.analyze(
            l=l,
            s="1/2",
            field=b_obj,
            spin_orbit_coupling=xi_nl,
            unperturbed_energy=base_e,
            constants=mc
        )

        mag_scale = mc.bohr_magneton * b_obj.magnitude
        if abs(xi_nl) <= 1e-35:
            ratio: Optional[float] = None
            regime = "s_state_spin_zeeman" if l == 0 else "zero_spin_orbit"
        else:
            ratio = mag_scale / abs(xi_nl)
            if b_obj.is_zero:
                regime = "zero_field_fine_structure"
            elif ratio < 0.1:
                regime = "weak_field_zeeman"
            elif ratio > 3.0:
                regime = "strong_field_paschen_back"
            else:
                regime = "intermediate_mixing"

        return FineStructureZeemanStateResult(
            n=int(n),
            l=int(l),
            Z=fs_constants.Z,
            field=b_obj,
            xi_nl=xi_nl,
            scalar_base_energy=base_e,
            intermediate_result=inter,
            weak_field_result=weak,
            zeeman_to_fine_structure_ratio=ratio,
            coupling_regime=regime
        )

    @classmethod
    def sweep_subshell(
        cls,
        n: int,
        l: int,
        fs_constants: FineStructureConstants,
        b_start: float = 0.0,
        b_end: float = 2.0,
        num_points: int = 51,
        direction: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        g_s: Optional[float] = None
    ) -> MagneticFieldSweepResult:
        """Runs a Milestone 32 overlap-tracked magnetic field sweep using physical hydrogenic xi_{nl}."""
        mc = cls._matching_magnetic_constants(fs_constants, g_s=g_s)
        base_e, xi_nl = cls._subshell_base_and_xi(n=n, l=l, fs_constants=fs_constants)

        h_cfg = ZeemanHamiltonianConfig(
            model="combined",
            l=l,
            s="1/2",
            unit_system=mc.unit_system,
            g_s=mc.g_s,
            g_l=mc.g_l,
            unperturbed_energy=base_e,
            spin_orbit_coupling=xi_nl
        )
        s_cfg = MagneticFieldSweepConfig(
            b_start=b_start,
            b_end=b_end,
            num_points=num_points,
            direction=direction
        )
        return MagneticFieldSweepEngine.run(h_cfg, s_cfg, constants=mc)
