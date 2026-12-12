"""
Unified Public Facade: `ExactDiagonalizationEngine` (Milestone 40, v2.5.0).

Unifies one-body/two-body matrix elements, sparse & matrix-free many-body
Hamiltonians, dense/sparse/matrix-free exact diagonalization, spectral analysis,
symmetry-sector decomposition, observables, canonical thermal states, overlap-
tracked parameter sweeps, QPT foundation indicators, and benchmarks.
"""

from .benchmarks import EDBenchmarkSuite
from .hamiltonian import (
    FockBasisHamiltonianBuilder,
    ManyBodyHamiltonian,
    MatrixFreeFockHamiltonian
)
from .matrix_elements import (
    OneBodyMatrixElements,
    SparseTwoBodyTensor,
    TwoBodyInteractionElements
)
from .observables_thermal import EDObservableEngine, ManyBodyThermalEngine
from .solver import EDSolverStrategy, ExactDiagonalizationSolver
from .sweeps import ParameterSweepEngine, ParameterizedHamiltonian
from .symmetry import SymmetryOperator, SymmetrySectorDecomposer


class ExactDiagonalizationEngine:
    """Top-level unified facade for Milestone 40 Exact Diagonalization & Many-Body Solvers."""

    one_body = OneBodyMatrixElements
    two_body_tensor = SparseTwoBodyTensor
    interactions = TwoBodyInteractionElements
    builder = FockBasisHamiltonianBuilder
    hamiltonian = ManyBodyHamiltonian
    matrix_free = MatrixFreeFockHamiltonian
    strategy = EDSolverStrategy
    solver = ExactDiagonalizationSolver
    symmetry = SymmetryOperator
    decomposer = SymmetrySectorDecomposer
    observables = EDObservableEngine
    thermal = ManyBodyThermalEngine
    parameterized = ParameterizedHamiltonian
    sweeps = ParameterSweepEngine
    benchmarks = EDBenchmarkSuite
