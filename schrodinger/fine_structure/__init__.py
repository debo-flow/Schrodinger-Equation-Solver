"""
Spin-Orbit Coupling & Atomic Fine Structure Analysis Engine (Milestone 34, v1.9.0).

Extends Milestone 33 (`schrodinger.hydrogen`), Milestone 32 (`schrodinger.magnetic`),
Milestone 31 (`schrodinger.spin`), and Milestone 30 (`schrodinger.radial`) with
leading-order O((Z*alpha)^4) relativistic kinetic, spin-orbit (with Thomas factor),
and Darwin corrections, degenerate perturbation matrices, numerical radial validation,
Zeeman-fine-structure integration, and PlotManager visualizations.
"""

from .constants import (
    FINE_STRUCTURE_ALPHA,
    SPEED_OF_LIGHT_SI,
    SPEED_OF_LIGHT_AU,
    FineStructureConstants
)
from .angular import (
    FineStructureQuantumNumbers,
    TotalAngularMomentumCoupling
)
from .terms import (
    SpinOrbitTermResult,
    SpinOrbitInteraction,
    RelativisticTermResult,
    RelativisticKineticCorrection,
    DarwinTermResult,
    DarwinCorrection
)
from .analytical import (
    FineStructureStateResult,
    FineStructureShellReport,
    AnalyticalFineStructureEngine
)
from .perturbation import (
    PerturbationValidityReport,
    DegenerateSubspacePerturbationResult,
    NumericalFineStructureComparison,
    FineStructurePerturbationEngine
)
from .zeeman import (
    FineStructureZeemanStateResult,
    FineStructureZeemanAnalyzer
)
from .engine import FineStructureEngine

__all__ = [
    "FINE_STRUCTURE_ALPHA",
    "SPEED_OF_LIGHT_SI",
    "SPEED_OF_LIGHT_AU",
    "FineStructureConstants",
    "FineStructureQuantumNumbers",
    "TotalAngularMomentumCoupling",
    "SpinOrbitTermResult",
    "SpinOrbitInteraction",
    "RelativisticTermResult",
    "RelativisticKineticCorrection",
    "DarwinTermResult",
    "DarwinCorrection",
    "FineStructureStateResult",
    "FineStructureShellReport",
    "AnalyticalFineStructureEngine",
    "PerturbationValidityReport",
    "DegenerateSubspacePerturbationResult",
    "NumericalFineStructureComparison",
    "FineStructurePerturbationEngine",
    "FineStructureZeemanStateResult",
    "FineStructureZeemanAnalyzer",
    "FineStructureEngine"
]
