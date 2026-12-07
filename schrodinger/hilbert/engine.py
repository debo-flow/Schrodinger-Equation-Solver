"""
Unified Public Facade: `TensorHilbertEngine` (Milestone 37, v2.2.0).

Connects `HilbertSpace`, `BasisIndexer`, `TensorProductEngine`,
`TensorContractionEngine`, `MatrixFreeOperator`, `MatrixFreeHamiltonian`,
`SubsystemReductionEngine`, `EntanglementAnalyzer`, `TensorTrain`,
`MemoryEstimator`, and `TensorHilbertBenchmarkSuite` with Milestone 36's
`MultiParticleHilbertSpace` and `MultiParticleState`.
"""

from typing import Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.multiparticle.particles import MultiParticleHilbertSpace
from schrodinger.multiparticle.states import MultiParticleState
from .benchmarks import TensorHilbertBenchmarkSuite
from .contractions import TensorContractionEngine
from .entanglement import EntanglementAnalyzer
from .indexing import BasisIndexer, permute_operator_axes, permute_state_tensor
from .matrix_free import LocalTensorTerm, MatrixFreeHamiltonian, MatrixFreeOperator
from .memory import MemoryEstimator, MemoryPolicy, to_sparse_if_beneficial
from .products import TensorProductEngine
from .reduction import SubsystemReductionEngine
from .space import HilbertSpace, SubsystemSpec
from .tensor_networks import TensorTrain


class TensorHilbertEngine:
    """Top-level unified facade for Milestone 37 tensor-product & Hilbert space operations."""

    space = HilbertSpace
    subsystem = SubsystemSpec
    indexer = BasisIndexer
    products = TensorProductEngine
    contractions = TensorContractionEngine
    matrix_free_operator = MatrixFreeOperator
    matrix_free_hamiltonian = MatrixFreeHamiltonian
    local_term = LocalTensorTerm
    reduction = SubsystemReductionEngine
    entanglement = EntanglementAnalyzer
    tensor_train = TensorTrain
    memory = MemoryEstimator
    memory_policy = MemoryPolicy
    benchmarks = TensorHilbertBenchmarkSuite

    permute_state = staticmethod(permute_state_tensor)
    permute_operator = staticmethod(permute_operator_axes)
    to_sparse_if_beneficial = staticmethod(to_sparse_if_beneficial)

    @staticmethod
    def from_multiparticle_state(mp_state: MultiParticleState) -> Tuple[np.ndarray, HilbertSpace]:
        """Bridges a Milestone 36 `MultiParticleState` into `(amplitudes, HilbertSpace)` without copying."""
        return mp_state.amplitudes, HilbertSpace.from_multiparticle(mp_state.hilbert_space)

    @staticmethod
    def bell_state(which: str = "phi_plus") -> Tuple[np.ndarray, HilbertSpace]:
        """Constructs one of the four canonical two-qubit Bell states in H_A (x) H_B."""
        hs = HilbertSpace.qubit("A") @ HilbertSpace.qubit("B")
        s = 1.0 / np.sqrt(2.0)
        if which == "phi_plus":
            vec = np.array([s, 0.0, 0.0, s], dtype=np.complex128)
        elif which == "phi_minus":
            vec = np.array([s, 0.0, 0.0, -s], dtype=np.complex128)
        elif which == "psi_plus":
            vec = np.array([0.0, s, s, 0.0], dtype=np.complex128)
        elif which == "psi_minus":
            vec = np.array([0.0, s, -s, 0.0], dtype=np.complex128)
        else:
            raise ValueError("which must be 'phi_plus', 'phi_minus', 'psi_plus', or 'psi_minus'.")
        return vec, hs
