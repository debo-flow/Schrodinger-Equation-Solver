"""
Reusable Quantum Spin Hamiltonian Foundation (Milestone 31).

Supports:
  - Spin-independent Hamiltonians (scalar E_0 * I_s or H_spatial (x) I_s)
  - General matrix-valued spin Hamiltonians (dense NumPy or sparse SciPy CSR)
  - Operator-built spin Hamiltonians (constructed from S_x, S_y, S_z, S^2, J_x, ...)
  - Strict Hermiticity validation, dense/sparse diagonalization, and eigenpair residuals.

Scope note: This module provides the general reusable Hamiltonian framework;
specialized physical models (full Zeeman perturbation analysis, spin-orbit fine
structure) belong to subsequent milestones.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.exceptions import (
    EigenvalueSolverError,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError
)
from .states import QuantumSpinState, StateAnalyzer
from .operators import AngularMomentumOperator


@dataclass(frozen=True)
class SpinEigenResult:
    """Verified eigensystem solution for a `SpinHamiltonian`."""
    energies: np.ndarray
    eigenstates: Tuple[QuantumSpinState, ...]
    residuals: np.ndarray
    max_residual: float
    hermiticity_error: float
    method_used: str
    hamiltonian_name: str

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "hamiltonian_name": self.hamiltonian_name,
            "method_used": self.method_used,
            "energies": [float(e) for e in self.energies],
            "residuals": [float(r) for r in self.residuals],
            "max_residual": self.max_residual,
            "hermiticity_error": self.hermiticity_error
        }


class SpinHamiltonian:
    """
    Validated Hermitian spin-dependent or spin-independent matrix Hamiltonian.
    Supports both dense and sparse representations cleanly without forcing dense
    allocation on large tensor-product Hilbert spaces.
    """

    def __init__(
        self,
        matrix: Union[np.ndarray, sparse.spmatrix, AngularMomentumOperator],
        name: str = "H_spin",
        basis_labels: Optional[Sequence[str]] = None,
        hbar: float = 1.0,
        hermiticity_tol: float = 1e-10
    ):
        if isinstance(matrix, AngularMomentumOperator):
            op = AngularMomentumOperator(matrix.matrix, name=name, hbar=matrix.hbar)
        else:
            op = AngularMomentumOperator(matrix, name=name, hbar=hbar)

        herm_err = op.hermiticity_error()
        if herm_err > hermiticity_tol:
            raise HamiltonianConstructionError(
                f"SpinHamiltonian '{name}' is not Hermitian "
                f"(relative ||H - H^dagger||_max = {herm_err:.2e} > {hermiticity_tol:.1e})."
            )

        if basis_labels is not None:
            labels = tuple(str(lbl) for lbl in basis_labels)
            if len(labels) != op.dimension:
                raise HamiltonianConstructionError(
                    f"basis_labels length ({len(labels)}) != Hamiltonian dimension ({op.dimension})."
                )
        else:
            labels = tuple(f"|e_{k}>" for k in range(op.dimension))

        self._operator = op
        self._hermiticity_error = herm_err
        self._basis_labels = labels
        self.name = str(name)

    @property
    def operator(self) -> AngularMomentumOperator:
        return self._operator

    @property
    def matrix(self) -> Union[np.ndarray, sparse.spmatrix]:
        return self._operator.matrix

    @property
    def dimension(self) -> int:
        return self._operator.dimension

    @property
    def is_sparse(self) -> bool:
        return self._operator.is_sparse

    @property
    def hermiticity_error(self) -> float:
        return self._hermiticity_error

    @property
    def basis_labels(self) -> Tuple[str, ...]:
        return self._basis_labels

    def to_dense(self) -> np.ndarray:
        return self._operator.to_dense()

    def to_sparse(self) -> sparse.csr_matrix:
        return self._operator.to_sparse()

    def apply(self, state: QuantumSpinState) -> QuantumSpinState:
        return self._operator.apply(state)

    def __add__(self, other: "SpinHamiltonian") -> "SpinHamiltonian":
        return SpinHamiltonian(
            self._operator + other._operator,
            name=f"({self.name}+{other.name})",
            basis_labels=self._basis_labels,
            hbar=self._operator.hbar
        )

    @classmethod
    def spin_independent(
        cls,
        spatial_or_scalar_hamiltonian: Union[float, np.ndarray, sparse.spmatrix],
        spin_dimension: int,
        name: str = "H_spin_independent"
    ) -> "SpinHamiltonian":
        """
        Lifts a spin-independent scalar energy E_0 or spatial Hamiltonian H_spatial
        into H_total = H_spatial (x) I_{spin_dimension}.
        """
        if not isinstance(spin_dimension, (int, np.integer)) or int(spin_dimension) < 1:
            raise InvalidPhysicalParameterError(f"spin_dimension must be >= 1. Got: {spin_dimension}.")
        d_s = int(spin_dimension)

        if np.ndim(spatial_or_scalar_hamiltonian) == 0:
            val = float(spatial_or_scalar_hamiltonian)
            if not math.isfinite(val):
                raise HamiltonianConstructionError("Scalar energy must be finite.")
            mat: Union[np.ndarray, sparse.spmatrix] = (
                val * sparse.identity(d_s, format="csr", dtype=np.complex128)
                if d_s > 64 else val * np.eye(d_s, dtype=np.complex128)
            )
            return cls(mat, name=name)

        if sparse.issparse(spatial_or_scalar_hamiltonian):
            h_sp = spatial_or_scalar_hamiltonian.tocsr().astype(np.complex128)
            h_tot = sparse.kron(h_sp, sparse.identity(d_s, format="csr", dtype=np.complex128), format="csr")
            return cls(h_tot, name=name)

        h_arr = np.asarray(spatial_or_scalar_hamiltonian, dtype=np.complex128)
        if h_arr.ndim != 2 or h_arr.shape[0] != h_arr.shape[1]:
            raise HamiltonianConstructionError("Spatial Hamiltonian matrix must be square 2D.")
        if h_arr.shape[0] * d_s > 64:
            h_tot_sp = sparse.kron(sparse.csr_matrix(h_arr), sparse.identity(d_s, format="csr", dtype=np.complex128), format="csr")
            return cls(h_tot_sp, name=name)
        return cls(np.kron(h_arr, np.eye(d_s, dtype=np.complex128)), name=name)

    @classmethod
    def from_linear_combination(
        cls,
        terms: Sequence[Tuple[complex, AngularMomentumOperator]],
        name: str = "H_spin_combo",
        basis_labels: Optional[Sequence[str]] = None
    ) -> "SpinHamiltonian":
        """Builds H = sum_k coeff_k * O_k from a sequence of (coefficient, operator) pairs."""
        if not terms:
            raise HamiltonianConstructionError("terms list cannot be empty.")
        c0, op0 = terms[0]
        acc = complex(c0) * op0
        for coeff, op in terms[1:]:
            acc = acc + (complex(coeff) * op)
        return cls(acc, name=name, basis_labels=basis_labels, hbar=op0.hbar)

    def solve(
        self,
        num_eigenvalues: Optional[int] = None,
        dense_threshold: int = 256,
        tolerance: float = 1e-11
    ) -> SpinEigenResult:
        return SpinHamiltonianSolver.solve(
            self,
            num_eigenvalues=num_eigenvalues,
            dense_threshold=dense_threshold,
            tolerance=tolerance
        )


class SpinHamiltonianSolver:
    """Eigenvalue and eigenstate solver for `SpinHamiltonian` with strict residual verification."""

    @staticmethod
    def solve(
        hamiltonian: SpinHamiltonian,
        num_eigenvalues: Optional[int] = None,
        dense_threshold: int = 256,
        tolerance: float = 1e-11
    ) -> SpinEigenResult:
        dim = hamiltonian.dimension
        k = dim if num_eigenvalues is None else int(num_eigenvalues)
        if k < 1 or k > dim:
            raise EigenvalueSolverError(f"Requested {k} eigenvalues for dimension-{dim} SpinHamiltonian.")

        use_dense = (not hamiltonian.is_sparse) or (dim <= dense_threshold) or (k >= dim - 1)
        if use_dense:
            h_dense = hamiltonian.to_dense()
            h_dense = 0.5 * (h_dense + h_dense.conj().T)
            evals, evecs = linalg.eigh(h_dense, subset_by_index=(0, k - 1))
            method = "dense_eigh"
        else:
            evals, evecs = eigsh(hamiltonian.to_sparse(), k=k, which="SA", tol=tolerance)
            order = np.argsort(np.real(evals))
            evals = np.real(evals[order])
            evecs = evecs[:, order]
            method = "sparse_eigsh"

        states: List[QuantumSpinState] = []
        residuals = np.zeros(k, dtype=np.float64)
        for idx in range(k):
            vec = evecs[:, idx].astype(np.complex128)
            st = QuantumSpinState(vec, basis_labels=hamiltonian.basis_labels, normalize=True)
            _, _, res = StateAnalyzer.verify_eigenstate(st, hamiltonian.operator, expected_eigenvalue=float(evals[idx]))
            residuals[idx] = res / max(abs(float(evals[idx])), 1.0)
            states.append(st)

        return SpinEigenResult(
            energies=np.asarray(evals, dtype=np.float64),
            eigenstates=tuple(states),
            residuals=residuals,
            max_residual=float(np.max(residuals)),
            hermiticity_error=hamiltonian.hermiticity_error,
            method_used=method,
            hamiltonian_name=hamiltonian.name
        )
