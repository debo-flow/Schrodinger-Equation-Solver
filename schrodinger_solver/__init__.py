"""
Public convenience alias package for the Schrödinger Equation Solver (v1.1.0).
Re-exports the unified public API from `schrodinger` without duplicating code.
"""

from schrodinger import (
    __version__,
    __release_status__,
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
    ExportError,
    configure_logging,
    get_logger,
    emit_numerical_warning,
    QuantumConfiguration,
    QuantumSystem,
    QuantumSolver,
    QuantumResult,
    QuantumSimulation,
    QuantumAnalysis,
    QuantumExperiment,
    QuantumResearchWorkflow,
    SpectralMethodEngine
)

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
    "SpectralMethodEngine"
]
