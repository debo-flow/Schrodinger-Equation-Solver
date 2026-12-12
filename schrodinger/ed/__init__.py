"""
Exact Diagonalization & Many-Body Hamiltonian Solver (Milestone 40, v2.5.0).

Extends Milestone 39 (`schrodinger.fock`) and Milestone 38 (`schrodinger.statistics`)
with one-body and two-body interaction matrix elements, sparse COO/CSR/CSC and
matrix-free Fock-space Hamiltonians, dense/sparse/matrix-free Hermitian exact
diagonalization, ground- and excited-state solvers, eigenstate reconstruction into
`ManyBodyState`, spectral analysis, symmetry-sector decomposition, many-body
observables and thermal states, overlap-tracked parameter sweeps, quantum phase
transition indicators, and runnable benchmarks.
"""

from .matrix_elements import (
    INTERACTION_INDEX_CONVENTION,
    OneBodyMatrixElements,
    SparseTwoBodyTensor,
    TwoBodyInteractionElements
)
from .hamiltonian import (
    HamiltonianBuildStats,
    HamiltonianValidationReport,
    MatrixFreeFockHamiltonian,
    FockBasisHamiltonianBuilder,
    ManyBodyHamiltonian
)
from .solver import (
    EDSolverStrategy,
    SpectralAnalysisReport,
    EDResult,
    GroundStateResult,
    ExactDiagonalizationSolver
)
from .symmetry import (
    SymmetryCheckReport,
    SymmetryOperator,
    SymmetrySectorResult,
    SymmetrySectorDecomposer
)
from .observables_thermal import (
    ThermalSpectrumReport,
    EDObservableEngine,
    ManyBodyThermalEngine
)
from .sweeps import (
    ParameterizedHamiltonian,
    ParameterSweepResult,
    QuantumPhaseIndicatorReport,
    ParameterSweepEngine
)
from .benchmarks import (
    EDBenchmarkRecord,
    EDBenchmarkSuite
)
from .engine import (
    ExactDiagonalizationEngine
)

__all__ = [
    "INTERACTION_INDEX_CONVENTION",
    "OneBodyMatrixElements",
    "SparseTwoBodyTensor",
    "TwoBodyInteractionElements",
    "HamiltonianBuildStats",
    "HamiltonianValidationReport",
    "MatrixFreeFockHamiltonian",
    "FockBasisHamiltonianBuilder",
    "ManyBodyHamiltonian",
    "EDSolverStrategy",
    "SpectralAnalysisReport",
    "EDResult",
    "GroundStateResult",
    "ExactDiagonalizationSolver",
    "SymmetryCheckReport",
    "SymmetryOperator",
    "SymmetrySectorResult",
    "SymmetrySectorDecomposer",
    "ThermalSpectrumReport",
    "EDObservableEngine",
    "ManyBodyThermalEngine",
    "ParameterizedHamiltonian",
    "ParameterSweepResult",
    "QuantumPhaseIndicatorReport",
    "ParameterSweepEngine",
    "EDBenchmarkRecord",
    "EDBenchmarkSuite",
    "ExactDiagonalizationEngine"
]
