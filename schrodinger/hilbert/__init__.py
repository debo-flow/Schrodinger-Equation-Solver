"""
Tensor Product & Hilbert Space Engine (Milestone 37, v2.2.0).

Provides general-purpose finite-dimensional & nested composite Hilbert spaces,
canonical C-order basis indexing, dense/sparse tensor products, tensor
contractions, matrix-free composite operator application (LinearOperator),
subsystem reduction & partial trace, Schmidt decomposition & entanglement
analysis, foundational Tensor-Train / MPS compression, memory estimation,
and runnable performance benchmarks.
"""

from .memory import (
    MemoryPolicy,
    MemoryEstimate,
    MemoryEstimator,
    to_sparse_if_beneficial
)
from .space import (
    SubsystemSpec,
    HilbertSpace
)
from .indexing import (
    CANONICAL_BASIS_ORDER,
    BasisIndexer,
    permute_state_tensor,
    permute_operator_axes
)
from .products import (
    TensorProductEngine
)
from .contractions import (
    TensorContractionEngine
)
from .matrix_free import (
    LocalTensorTerm,
    MatrixFreeOperator,
    MatrixFreeHamiltonian
)
from .reduction import (
    SubsystemReductionResult,
    SubsystemReductionEngine
)
from .entanglement import (
    EntanglementClass,
    SchmidtDecompositionResult,
    EntanglementAnalysisReport,
    EntanglementAnalyzer
)
from .tensor_networks import (
    TensorTrainCompressionReport,
    TensorTrain
)
from .benchmarks import (
    BenchmarkRecord,
    TensorHilbertBenchmarkSuite
)
from .engine import (
    TensorHilbertEngine
)

__all__ = [
    "MemoryPolicy",
    "MemoryEstimate",
    "MemoryEstimator",
    "to_sparse_if_beneficial",
    "SubsystemSpec",
    "HilbertSpace",
    "CANONICAL_BASIS_ORDER",
    "BasisIndexer",
    "permute_state_tensor",
    "permute_operator_axes",
    "TensorProductEngine",
    "TensorContractionEngine",
    "LocalTensorTerm",
    "MatrixFreeOperator",
    "MatrixFreeHamiltonian",
    "SubsystemReductionResult",
    "SubsystemReductionEngine",
    "EntanglementClass",
    "SchmidtDecompositionResult",
    "EntanglementAnalysisReport",
    "EntanglementAnalyzer",
    "TensorTrainCompressionReport",
    "TensorTrain",
    "BenchmarkRecord",
    "TensorHilbertBenchmarkSuite",
    "TensorHilbertEngine"
]
