"""
Bosonic & Fermionic State Representation Engine (Milestone 39, v2.4.0).

Provides a unified Fock space architecture (F = F_0 (+) F_1 (+) ...),
dedicated `BosonicFockSpace` and `FermionicFockSpace` (with bitstring support),
unified dense/sparse `ManyBodyState`, occupation-number & mode-permutation
algebra, sparse-native second-quantization operator sequences, lossless state
transformations, Fock density matrices with sector-coherence diagnostics,
mode-bipartition entanglement, safe JSON serialization, and benchmarks.
"""

from .modes import (
    CANONICAL_FOCK_ORDER,
    ModeSpec,
    popcount,
    occupation_to_bitstring,
    bitstring_to_occupation,
    fermionic_bitstring_sign,
    fermionic_occupation_sign,
    permute_occupation
)
from .space import (
    FockMemoryEstimate,
    FockSpace,
    BosonicFockSpace,
    FermionicFockSpace
)
from .state import (
    StorageBackend,
    ParticleNumberDistribution,
    ManyBodyState
)
from .operators import (
    OperatorKind,
    ElementaryOp,
    OperatorSequence,
    FockOperatorEngine
)
from .transformations import (
    TransformationReport,
    StateTransformationEngine
)
from .density_observables import (
    FockDensityMatrixReport,
    FockDensityMatrix,
    ManyBodyObservables
)
from .entanglement import (
    ModeEntanglementReport,
    ModeEntanglementAnalyzer
)
from .serialization import (
    STATE_SERIALIZATION_VERSION,
    FockStateSerializer
)
from .benchmarks import (
    FockBenchmarkRecord,
    FockBenchmarkSuite
)
from .engine import (
    FockStateEngine
)

__all__ = [
    "CANONICAL_FOCK_ORDER",
    "ModeSpec",
    "popcount",
    "occupation_to_bitstring",
    "bitstring_to_occupation",
    "fermionic_bitstring_sign",
    "fermionic_occupation_sign",
    "permute_occupation",
    "FockMemoryEstimate",
    "FockSpace",
    "BosonicFockSpace",
    "FermionicFockSpace",
    "StorageBackend",
    "ParticleNumberDistribution",
    "ManyBodyState",
    "OperatorKind",
    "ElementaryOp",
    "OperatorSequence",
    "FockOperatorEngine",
    "TransformationReport",
    "StateTransformationEngine",
    "FockDensityMatrixReport",
    "FockDensityMatrix",
    "ManyBodyObservables",
    "ModeEntanglementReport",
    "ModeEntanglementAnalyzer",
    "STATE_SERIALIZATION_VERSION",
    "FockStateSerializer",
    "FockBenchmarkRecord",
    "FockBenchmarkSuite",
    "FockStateEngine"
]
