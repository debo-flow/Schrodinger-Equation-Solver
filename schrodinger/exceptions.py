"""
Standardized exception hierarchy for the Schrödinger Equation Solver (v1.0.0).

Each specialized exception inherits from both `SchrodingerSolverError` and the
appropriate Python built-in exception (`ValueError`, `RuntimeError`, `MemoryError`,
`ArithmeticError`, `IOError`) to preserve 100% backward compatibility with existing
callers and tests.
"""

from typing import Any, Dict, Optional


class SchrodingerSolverError(Exception):
    """Base exception for all Schrödinger Equation Solver errors."""

    def __init__(self, message: str, context: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = str(message)
        self.context: Dict[str, Any] = dict(context) if context is not None else {}

    def format_diagnostic(self) -> str:
        if not self.context:
            return f"[{self.__class__.__name__}] {self.message}"
        details = ", ".join(f"{k}={v}" for k, v in sorted(self.context.items()))
        return f"[{self.__class__.__name__}] {self.message} ({details})"


class InvalidPhysicalParameterError(SchrodingerSolverError, ValueError):
    """Raised when physical constants or model parameters violate physical constraints."""


class InvalidPotentialError(SchrodingerSolverError, ValueError):
    """Raised when a potential specification is unknown, mismatched, or produces NaN."""


class InvalidGridError(SchrodingerSolverError, ValueError):
    """Raised when spatial grid bounds, resolution, or dimensions are invalid."""


class BoundaryConditionError(SchrodingerSolverError, ValueError):
    """Raised when boundary conditions are unsupported or incompatible with an algorithm."""


class HamiltonianConstructionError(SchrodingerSolverError, RuntimeError):
    """Raised when discrete Hamiltonian assembly or Hermiticity checks fail."""


class EigenvalueSolverError(SchrodingerSolverError, RuntimeError):
    """Raised when dense or sparse eigenvalue computation fails to converge or validate."""


class NumericalInstabilityError(SchrodingerSolverError, ArithmeticError):
    """Raised when severe ill-conditioning, overflow, or divergence threatens accuracy."""


class NormalizationError(SchrodingerSolverError, ArithmeticError):
    """Raised when wavefunction or density-matrix normalization fails."""


class ResourceLimitError(SchrodingerSolverError, MemoryError):
    """Raised when requested grid, matrix, or sweep sizes exceed configured resource limits."""


class DatasetError(SchrodingerSolverError, ValueError):
    """Raised when dataset schema validation, loading, or SHA-256 integrity checks fail."""


class WorkflowExecutionError(SchrodingerSolverError, RuntimeError):
    """Raised when a workflow stage fails or dependency graph validation detects a cycle."""


class ExportError(SchrodingerSolverError, IOError):
    """Raised when exporting figures, datasets, or scientific reports fails."""


__all__ = [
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
    "ExportError"
]
