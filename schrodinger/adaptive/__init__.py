"""
Adaptive Mesh Refinement (AMR) & Non-Uniform Grid Engine (Milestone 28, v1.3.0).

Provides reusable non-uniform and refinement-tracked adaptive grids, grid quality
diagnostics, unequal-spacing non-uniform FDM operators, local heuristic and FEM
a posteriori error indicators, threshold/max/Dorfler/region/potential-aware marking,
2:1 balanced refinement and anti-oscillation coarsening, wavefunction transfer,
adaptive eigenvalue orchestration, adaptive TDSE interfaces, benchmarks, and plotting.
"""

from .grid import (
    GridNode,
    GridCell,
    GridQualityReport,
    GridQualityAnalyzer,
    NonUniformGrid,
    AdaptiveGrid,
    GridManager,
    validate_spectral_grid_compatibility
)
from .fdm import (
    NonUniformFDMOperators,
    NonUniformFDMResult,
    NonUniformFDMSolver
)
from .indicators import (
    ErrorIndicatorKind,
    LocalErrorReport,
    LocalErrorEstimator,
    FEMErrorEstimator
)
from .refinement import (
    RefinementStrategy,
    MarkingConfig,
    CoarseningConfig,
    RefinementDecision,
    RefinementMarker,
    MeshRefinementManager,
    MeshCoarseningManager,
    refine_fem_mesh_2d_uniform
)
from .transfer import (
    TransferErrorReport,
    WavefunctionTransferEngine
)
from .solver import (
    ConvergenceStatus,
    AdaptiveSolverConfig,
    RefinementHistoryEntry,
    AdaptiveEigenvalueResult,
    AdaptiveConvergenceAnalyzer,
    AdaptiveEigenvalueSolver,
    AdaptiveSimulationController,
    AdaptiveMeshRefinementEngine
)
from .dynamics import (
    AdaptiveTDSEConfig,
    AdaptiveTDSEResult,
    AdaptiveTimeEvolutionInterface,
    AdaptiveCrankNicolsonPrototype
)
from .benchmarks import (
    AMRMethodRecord,
    AMRBenchmarkResult,
    AMRBenchmarkSuite
)

__all__ = [
    "GridNode",
    "GridCell",
    "GridQualityReport",
    "GridQualityAnalyzer",
    "NonUniformGrid",
    "AdaptiveGrid",
    "GridManager",
    "validate_spectral_grid_compatibility",
    "NonUniformFDMOperators",
    "NonUniformFDMResult",
    "NonUniformFDMSolver",
    "ErrorIndicatorKind",
    "LocalErrorReport",
    "LocalErrorEstimator",
    "FEMErrorEstimator",
    "RefinementStrategy",
    "MarkingConfig",
    "CoarseningConfig",
    "RefinementDecision",
    "RefinementMarker",
    "MeshRefinementManager",
    "MeshCoarseningManager",
    "refine_fem_mesh_2d_uniform",
    "TransferErrorReport",
    "WavefunctionTransferEngine",
    "ConvergenceStatus",
    "AdaptiveSolverConfig",
    "RefinementHistoryEntry",
    "AdaptiveEigenvalueResult",
    "AdaptiveConvergenceAnalyzer",
    "AdaptiveEigenvalueSolver",
    "AdaptiveSimulationController",
    "AdaptiveMeshRefinementEngine",
    "AdaptiveTDSEConfig",
    "AdaptiveTDSEResult",
    "AdaptiveTimeEvolutionInterface",
    "AdaptiveCrankNicolsonPrototype",
    "AMRMethodRecord",
    "AMRBenchmarkResult",
    "AMRBenchmarkSuite"
]
