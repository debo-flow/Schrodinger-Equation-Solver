"""High-level `FineStructureEngine` facade unifying Milestone 34 capabilities."""

from typing import Any, Literal, Optional, Sequence, Tuple, Union

from schrodinger.hydrogen.atom import HydrogenAtom
from schrodinger.hydrogen.foundation import HydrogenUnitSystem
from schrodinger.magnetic.field import ExternalMagneticField
from schrodinger.magnetic.sweep import MagneticFieldSweepResult
from schrodinger.radial.solvers import RadialDiscretization
from .analytical import (
    AnalyticalFineStructureEngine,
    FineStructureShellReport,
    FineStructureStateResult
)
from .angular import FineStructureQuantumNumbers, TotalAngularMomentumCoupling
from .constants import FineStructureConstants
from .perturbation import (
    DegenerateSubspacePerturbationResult,
    FineStructurePerturbationEngine,
    NumericalFineStructureComparison,
    PerturbationValidityReport
)
from .terms import (
    DarwinCorrection,
    RelativisticKineticCorrection,
    SpinOrbitInteraction
)
from .zeeman import FineStructureZeemanAnalyzer, FineStructureZeemanStateResult


class FineStructureEngine:
    """Unified public entry point for spin-orbit coupling, atomic fine structure, and Zeeman integration."""

    quantum_numbers = FineStructureQuantumNumbers
    coupling = TotalAngularMomentumCoupling
    spin_orbit = SpinOrbitInteraction
    relativistic = RelativisticKineticCorrection
    darwin = DarwinCorrection
    perturbation = FineStructurePerturbationEngine
    zeeman = FineStructureZeemanAnalyzer

    def __init__(
        self,
        Z: int = 1,
        unit_system: HydrogenUnitSystem = "atomic",
        use_reduced_mass: bool = True,
        nuclear_mass_si: Optional[float] = None,
        mass_number: Optional[int] = None,
        alpha_override: Optional[float] = None
    ):
        self.constants = FineStructureConstants.create(
            Z=Z,
            unit_system=unit_system,
            use_reduced_mass=use_reduced_mass,
            nuclear_mass_si=nuclear_mass_si,
            mass_number=mass_number,
            alpha_override=alpha_override
        )
        self.analytical = AnalyticalFineStructureEngine(self.constants)

    @classmethod
    def from_hydrogen_atom(
        cls,
        atom: HydrogenAtom,
        alpha_override: Optional[float] = None
    ) -> "FineStructureEngine":
        inst = cls.__new__(cls)
        inst.constants = FineStructureConstants.from_hydrogen(atom.constants, alpha_override=alpha_override)
        inst.analytical = AnalyticalFineStructureEngine(inst.constants)
        return inst

    def state(
        self,
        n: int,
        l: int,
        j: Any,
        m_j: Any = None,
        verify_rel_quadrature: bool = False
    ) -> FineStructureStateResult:
        return self.analytical.evaluate_state(n=n, l=l, j=j, m_j=m_j, verify_rel_quadrature=verify_rel_quadrature)

    def shell(self, n: int) -> FineStructureShellReport:
        return self.analytical.analyze_shell(n=n)

    def splitting(self, n1: int, l1: int, j1: Any, n2: int, l2: int, j2: Any) -> dict:
        s1 = self.state(n1, l1, j1)
        s2 = self.state(n2, l2, j2)
        return self.analytical.splitting_between(s1, s2)

    def check_validity(self, n: int = 1) -> PerturbationValidityReport:
        return FineStructurePerturbationEngine.check_validity(n=n, constants=self.constants)

    def solve_degenerate_shell(self, n: int) -> DegenerateSubspacePerturbationResult:
        return FineStructurePerturbationEngine.solve_shell_perturbation(n=n, constants=self.constants)

    def solve_degenerate_subshell(self, n: int, l: int) -> DegenerateSubspacePerturbationResult:
        return FineStructurePerturbationEngine.solve_subshell_perturbation(n=n, l=l, constants=self.constants)

    def compare_numerical(
        self,
        n: int,
        l: int,
        j: Any,
        r_max: Optional[float] = None,
        num_points: int = 100,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> NumericalFineStructureComparison:
        return FineStructurePerturbationEngine.compare_numerical_radial(
            n=n, l=l, j=j, constants=self.constants, r_max=r_max,
            num_points=num_points, discretization=discretization, fem_order=fem_order
        )

    def convergence_study(
        self,
        n: int,
        l: int,
        j: Any,
        point_counts: Sequence[int] = (40, 70, 110),
        r_max: Optional[float] = None
    ) -> Tuple[NumericalFineStructureComparison, ...]:
        return FineStructurePerturbationEngine.convergence_study(
            n=n, l=l, j=j, constants=self.constants, point_counts=point_counts, r_max=r_max
        )

    def zeeman_subshell(
        self,
        n: int,
        l: int,
        field: Union[ExternalMagneticField, float],
        g_s: Optional[float] = None
    ) -> FineStructureZeemanStateResult:
        return FineStructureZeemanAnalyzer.analyze_subshell(
            n=n, l=l, fs_constants=self.constants, field=field, g_s=g_s
        )

    def zeeman_sweep(
        self,
        n: int,
        l: int,
        b_start: float = 0.0,
        b_end: float = 2.0,
        num_points: int = 51,
        direction: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        g_s: Optional[float] = None
    ) -> MagneticFieldSweepResult:
        return FineStructureZeemanAnalyzer.sweep_subshell(
            n=n, l=l, fs_constants=self.constants, b_start=b_start, b_end=b_end,
            num_points=num_points, direction=direction, g_s=g_s
        )
