"""
Advanced Boundary Conditions & Absorbing Boundary Engine (Milestone 29, v1.4.0).

Provides unified Dirichlet, Neumann, Robin, Periodic, and Mixed boundary
specifications, Complex Absorbing Potentials (CAP), a Schrödinger-specific
complex-coordinate-stretching Perfectly Matched Layer (PML) foundation,
FEM/FDM/Spectral boundary integrators, open-boundary TDSE propagation with
exact probability balance tracking, reflection/CAP parameter analysis,
scientific benchmarks, and visualization integration.
"""

from .types import (
    BoundarySide,
    BoundaryKind,
    BoundaryConditionSpec,
    DirichletBoundary,
    NeumannBoundary,
    RobinBoundary,
    PeriodicBoundary,
    MixedBoundary,
    OpenQuantumDomain,
    BoundaryValidationReport,
    BoundaryValidationEngine,
    BoundaryConditionManager
)
from .absorbing import (
    CAPProfileType,
    CAPProfile,
    ComplexAbsorbingPotential,
    PMLConfig,
    PMLBoundary,
    AbsorbingBoundaryEngine
)
from .solvers import (
    FEMBoundarySystem,
    FEMBoundaryIntegrator,
    FDMBoundarySystem,
    FDMBoundaryIntegrator,
    SpectralBoundaryValidator
)
from .dynamics import (
    OpenBoundaryTDSEConfig,
    OpenBoundaryTDSEResult,
    OpenBoundaryTDSESolver
)
from .analysis import (
    BoundaryReflectionReport,
    BoundaryReflectionAnalyzer,
    CAPSweepPoint,
    CAPParameterSweepReport,
    CAPParameterAnalyzer,
    ScatteringWavepacketReport,
    OpenBoundaryScatteringEngine
)
from .benchmarks import (
    BoundaryBenchmarkRecord,
    BoundaryBenchmarkResult,
    BoundaryBenchmarkSuite
)
from .engine import BoundaryConditionEngine

__all__ = [
    "BoundarySide",
    "BoundaryKind",
    "BoundaryConditionSpec",
    "DirichletBoundary",
    "NeumannBoundary",
    "RobinBoundary",
    "PeriodicBoundary",
    "MixedBoundary",
    "OpenQuantumDomain",
    "BoundaryValidationReport",
    "BoundaryValidationEngine",
    "BoundaryConditionManager",
    "CAPProfileType",
    "CAPProfile",
    "ComplexAbsorbingPotential",
    "PMLConfig",
    "PMLBoundary",
    "AbsorbingBoundaryEngine",
    "FEMBoundarySystem",
    "FEMBoundaryIntegrator",
    "FDMBoundarySystem",
    "FDMBoundaryIntegrator",
    "SpectralBoundaryValidator",
    "OpenBoundaryTDSEConfig",
    "OpenBoundaryTDSEResult",
    "OpenBoundaryTDSESolver",
    "BoundaryReflectionReport",
    "BoundaryReflectionAnalyzer",
    "CAPSweepPoint",
    "CAPParameterSweepReport",
    "CAPParameterAnalyzer",
    "ScatteringWavepacketReport",
    "OpenBoundaryScatteringEngine",
    "BoundaryBenchmarkRecord",
    "BoundaryBenchmarkResult",
    "BoundaryBenchmarkSuite",
    "BoundaryConditionEngine"
]
