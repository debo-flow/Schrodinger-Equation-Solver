"""
Unified Public Facade: `FockStateEngine` (Milestone 39, v2.4.0).

Unifies `FockSpace`, `BosonicFockSpace`, `FermionicFockSpace`, `ManyBodyState`,
`FockOperatorEngine`, `StateTransformationEngine`, `FockDensityMatrix`,
`ManyBodyObservables`, `ModeEntanglementAnalyzer`, `FockStateSerializer`,
and `FockBenchmarkSuite`.
"""

from .benchmarks import FockBenchmarkSuite
from .density_observables import FockDensityMatrix, ManyBodyObservables
from .entanglement import ModeEntanglementAnalyzer
from .modes import ModeSpec, bitstring_to_occupation, occupation_to_bitstring, permute_occupation
from .operators import ElementaryOp, FockOperatorEngine, OperatorKind, OperatorSequence
from .serialization import FockStateSerializer
from .space import BosonicFockSpace, FermionicFockSpace, FockSpace
from .state import ManyBodyState, StorageBackend
from .transformations import StateTransformationEngine


class FockStateEngine:
    """Top-level unified facade for Milestone 39 Bosonic & Fermionic State Representations."""

    mode = ModeSpec
    space = FockSpace
    bosonic_space = BosonicFockSpace
    fermionic_space = FermionicFockSpace
    state = ManyBodyState
    backend = StorageBackend
    op_kind = OperatorKind
    op = ElementaryOp
    sequence = OperatorSequence
    operators = FockOperatorEngine
    transformations = StateTransformationEngine
    density_matrix = FockDensityMatrix
    observables = ManyBodyObservables
    entanglement = ModeEntanglementAnalyzer
    serializer = FockStateSerializer
    benchmarks = FockBenchmarkSuite

    occupation_to_bitstring = staticmethod(occupation_to_bitstring)
    bitstring_to_occupation = staticmethod(bitstring_to_occupation)
    permute_occupation = staticmethod(permute_occupation)
