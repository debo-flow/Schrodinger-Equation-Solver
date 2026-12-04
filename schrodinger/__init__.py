"""
Schrödinger Equation Solver (v1.6.0)
Modular computational quantum mechanics platform for 1D, 2D, 3D, radial/spherical, and spin systems.
"""

from ._version import __version__, __release_status__
from .exceptions import (
    SchrodingerSolverError,
    InvalidPhysicalParameterError,
    InvalidPotentialError,
    InvalidGridError,
    BoundaryConditionError,
    HamiltonianConstructionError,
    EigenvalueSolverError,
    NumericalInstabilityError,
    NormalizationError,
    ResourceLimitError,
    DatasetError,
    WorkflowExecutionError,
    ExportError
)
from .logging_config import configure_logging, get_logger, emit_numerical_warning
from .api import (
    QuantumConfiguration,
    QuantumSystem,
    QuantumSolver,
    QuantumResult,
    QuantumSimulation,
    QuantumAnalysis,
    QuantumExperiment,
    QuantumResearchWorkflow
)
from .spectral import SpectralMethodEngine
from .fem import FEMEngine
from .adaptive import AdaptiveMeshRefinementEngine
from .boundaries import BoundaryConditionEngine
from .radial import RadialQuantumEngine
from .spin import QuantumSpinEngine

__all__ = [
    "__version__",
    "__release_status__",
    "SchrodingerSolverError",
    "InvalidPhysicalParameterError",
    "InvalidPotentialError",
    "InvalidGridError",
    "BoundaryConditionError",
    "HamiltonianConstructionError",
    "EigenvalueSolverError",
    "NumericalInstabilityError",
    "NormalizationError",
    "ResourceLimitError",
    "DatasetError",
    "WorkflowExecutionError",
    "ExportError",
    "configure_logging",
    "get_logger",
    "emit_numerical_warning",
    "QuantumConfiguration",
    "QuantumSystem",
    "QuantumSolver",
    "QuantumResult",
    "QuantumSimulation",
    "QuantumAnalysis",
    "QuantumExperiment",
    "QuantumResearchWorkflow",
    "SpectralMethodEngine",
    "FEMEngine",
    "AdaptiveMeshRefinementEngine",
    "BoundaryConditionEngine",
    "RadialQuantumEngine",
    "QuantumSpinEngine"
]
