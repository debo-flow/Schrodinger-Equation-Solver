"""
Finite Element Method (FEM) Quantum Solver (Milestone 27, v1.2.0).

Implements the Galerkin weak formulation of the stationary Schrödinger equation:
    (hbar^2 / 2m) integral(grad(phi_i*) . grad(psi)) + integral(phi_i* V psi)
        = E integral(phi_i* psi)
yielding the sparse generalized Hermitian eigenvalue problem:
    H c = E S c,   H = K + V.
"""

from .mesh import (
    FEMNode,
    FEMElement,
    FEMConnectivity,
    FEMMesh,
    FEMMesh1D,
    FEMMeshManager
)
from .basis import (
    FEMBasisFunction,
    LagrangeBasis,
    P1LagrangeBasis,
    P2LagrangeBasis,
    get_lagrange_basis
)
from .quadrature import (
    GaussLegendreRule,
    QuadratureValidationResult,
    FEMQuadratureEngine
)
from .assembly import (
    LocalElementMatrices,
    FEMElementMatrixAssembler,
    FEMGlobalAssembler,
    BoundaryConstraintInfo,
    FEMBoundaryConditionManager,
    FEMHamiltonian
)
from .solver import (
    FEMWavefunction,
    FEMSolverConfig,
    FEMEigenvalueResult,
    FEMGeneralizedEigenvalueSolver
)
from .mesh2d import (
    FEMTriangleElement,
    FEMMesh2D,
    P1TriangleBasis,
    FEM2DAssembler,
    FEM2DEigenvalueResult,
    FEM2DSolver
)
from .benchmarks import (
    exact_infinite_well_energies,
    exact_infinite_well_wavefunction,
    exact_finite_square_well_energies,
    FEMMethodComparisonRecord,
    ThreeWayComparisonReport,
    FEMConvergenceRecord,
    FEMConvergenceReport,
    FEMConvergenceAnalyzer,
    FEMBenchmarkResult,
    FEMBenchmarkSuite
)
from .engine import FEMEngine

__all__ = [
    "FEMNode",
    "FEMElement",
    "FEMConnectivity",
    "FEMMesh",
    "FEMMesh1D",
    "FEMMeshManager",
    "FEMBasisFunction",
    "LagrangeBasis",
    "P1LagrangeBasis",
    "P2LagrangeBasis",
    "get_lagrange_basis",
    "GaussLegendreRule",
    "QuadratureValidationResult",
    "FEMQuadratureEngine",
    "LocalElementMatrices",
    "FEMElementMatrixAssembler",
    "FEMGlobalAssembler",
    "BoundaryConstraintInfo",
    "FEMBoundaryConditionManager",
    "FEMHamiltonian",
    "FEMWavefunction",
    "FEMSolverConfig",
    "FEMEigenvalueResult",
    "FEMGeneralizedEigenvalueSolver",
    "FEMTriangleElement",
    "FEMMesh2D",
    "P1TriangleBasis",
    "FEM2DAssembler",
    "FEM2DEigenvalueResult",
    "FEM2DSolver",
    "FEMMethodComparisonRecord",
    "ThreeWayComparisonReport",
    "FEMConvergenceRecord",
    "FEMConvergenceReport",
    "FEMConvergenceAnalyzer",
    "FEMBenchmarkResult",
    "FEMBenchmarkSuite",
    "FEMEngine",
    "exact_infinite_well_energies",
    "exact_infinite_well_wavefunction",
    "exact_finite_square_well_energies"
]
