"""
Matrix-Free Composite Operator & Hamiltonian Framework (Milestone 37).

Applies local, tensor-product, and multi-subsystem composite operators directly
to state tensors via axis contractions (`TensorContractionEngine`) without ever
constructing the global D x D matrix:
    (c * A_i (x) B_j (x) I_rest) |Psi>

Integrates directly with `scipy.sparse.linalg.LinearOperator` and iterative
eigensolvers (`scipy.sparse.linalg.eigsh`), plus bridges to `MultiParticleState`
and explicit sparse/dense verification for small systems.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh

from schrodinger.exceptions import (
    EigenvalueSolverError,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError,
    NormalizationError
)
from .contractions import TensorContractionEngine
from .indexing import BasisIndexer
from .products import MatrixLike, TensorProductEngine
from .space import HilbertSpace


@dataclass(frozen=True)
class LocalTensorTerm:
    """
    Single weighted composite term acting on a subset of subsystems:
      - `factors`: sequence of `(subsystem_selector, local_2d_matrix)` pairs for
        1-subsystem factors (applied sequentially along each axis without forming
        Kronecker products; omitted subsystems implicitly act as identity I).
      - OR `joint_axes` + `joint_matrix`: an inseparable multi-subsystem matrix
        acting jointly on `joint_axes` (e.g., CNOT, SWAP, two-site interaction).
    """
    coefficient: complex = 1.0
    factors: Tuple[Tuple[Union[int, str], np.ndarray], ...] = ()
    joint_axes: Tuple[Union[int, str], ...] = ()
    joint_matrix: Optional[np.ndarray] = None
    label: str = "term"

    @classmethod
    def single_site(
        cls,
        subsystem: Union[int, str],
        matrix: MatrixLike,
        coefficient: complex = 1.0,
        label: str = "local"
    ) -> "LocalTensorTerm":
        arr = matrix.toarray().astype(np.complex128) if sparse.issparse(matrix) else np.asarray(matrix, dtype=np.complex128)
        return cls(coefficient=complex(coefficient), factors=((subsystem, arr),), label=label)

    @classmethod
    def product_term(
        cls,
        factors: Sequence[Tuple[Union[int, str], MatrixLike]],
        coefficient: complex = 1.0,
        label: str = "prod"
    ) -> "LocalTensorTerm":
        norm_factors: List[Tuple[Union[int, str], np.ndarray]] = []
        for sel, mat in factors:
            arr = mat.toarray().astype(np.complex128) if sparse.issparse(mat) else np.asarray(mat, dtype=np.complex128)
            norm_factors.append((sel, arr))
        return cls(coefficient=complex(coefficient), factors=tuple(norm_factors), label=label)

    @classmethod
    def multi_site(
        cls,
        subsystems: Sequence[Union[int, str]],
        matrix: MatrixLike,
        coefficient: complex = 1.0,
        label: str = "joint"
    ) -> "LocalTensorTerm":
        arr = matrix.toarray().astype(np.complex128) if sparse.issparse(matrix) else np.asarray(matrix, dtype=np.complex128)
        return cls(
            coefficient=complex(coefficient),
            joint_axes=tuple(subsystems),
            joint_matrix=arr,
            label=label
        )


class MatrixFreeOperator:
    """
    Lazy, matrix-free composite linear operator acting on a `HilbertSpace`.
    Represented as a sum of `LocalTensorTerm`s plus an optional diagonal array.
    Exposes a standard `scipy.sparse.linalg.LinearOperator` for iterative solvers.
    """

    def __init__(
        self,
        space: HilbertSpace,
        terms: Sequence[LocalTensorTerm] = (),
        diagonal: Optional[np.ndarray] = None,
        name: str = "O_mf"
    ):
        self.space = space
        self.indexer = BasisIndexer(space)
        self.name = str(name)
        self._resolved_terms: List[Tuple[complex, Tuple[Tuple[int, np.ndarray], ...], Tuple[int, ...], Optional[np.ndarray]]] = []

        for t_idx, term in enumerate(terms):
            if not isinstance(term, LocalTensorTerm):
                raise InvalidPhysicalParameterError(f"Term {t_idx} must be a LocalTensorTerm.")
            if term.factors and term.joint_matrix is not None:
                raise InvalidPhysicalParameterError(
                    f"Term '{term.label}' cannot specify both factorized `factors` and `joint_matrix`."
                )

            resolved_factors: List[Tuple[int, np.ndarray]] = []
            seen_axes = set()
            for sel, mat in term.factors:
                ax = space.subsystem_index(sel)
                if ax in seen_axes:
                    raise InvalidPhysicalParameterError(
                        f"Duplicate subsystem {ax} in LocalTensorTerm '{term.label}'; multiply local matrices first."
                    )
                seen_axes.add(ax)
                d_loc = space.dims[ax]
                if mat.shape != (d_loc, d_loc):
                    raise InvalidPhysicalParameterError(
                        f"Factor on subsystem {ax} has shape {mat.shape}, expected ({d_loc}, {d_loc})."
                    )
                resolved_factors.append((ax, mat))

            resolved_joint_axes: Tuple[int, ...] = ()
            resolved_joint_mat: Optional[np.ndarray] = None
            if term.joint_matrix is not None:
                resolved_joint_axes = space.subsystem_indices(term.joint_axes)
                d_sub = int(np.prod([space.dims[a] for a in resolved_joint_axes]))
                if term.joint_matrix.shape != (d_sub, d_sub):
                    raise InvalidPhysicalParameterError(
                        f"joint_matrix shape {term.joint_matrix.shape} != expected ({d_sub}, {d_sub})."
                    )
                resolved_joint_mat = term.joint_matrix

            self._resolved_terms.append((
                complex(term.coefficient),
                tuple(resolved_factors),
                resolved_joint_axes,
                resolved_joint_mat
            ))

        self.terms: Tuple[LocalTensorTerm, ...] = tuple(terms)
        self._diagonal: Optional[np.ndarray] = None
        if diagonal is not None:
            diag = np.asarray(diagonal, dtype=np.complex128).ravel()
            if diag.size != space.total_dim or not np.all(np.isfinite(diag)):
                raise InvalidPhysicalParameterError(
                    f"diagonal must be finite of length {space.total_dim}; got size {diag.size}."
                )
            self._diagonal = diag.copy()

        d = space.total_dim
        self._linop = LinearOperator(
            shape=(d, d),
            dtype=np.complex128,
            matvec=self._matvec,
            rmatvec=self._rmatvec
        )

    @property
    def dim(self) -> int:
        return self.space.total_dim

    @property
    def linear_operator(self) -> LinearOperator:
        return self._linop

    def _apply_terms(self, vec: np.ndarray, adjoint: bool = False) -> np.ndarray:
        psi_flat = self.space.validate_state_vector(vec, label="input vector")
        psi_t = self.indexer.reshape_state_to_tensor(psi_flat, copy=False)
        out_flat = np.zeros(self.dim, dtype=np.complex128)

        if self._diagonal is not None:
            diag = np.conj(self._diagonal) if adjoint else self._diagonal
            out_flat += diag * psi_flat

        for coeff, factors, joint_axes, joint_mat in self._resolved_terms:
            c = np.conj(coeff) if adjoint else coeff
            if abs(c) == 0.0:
                continue
            if joint_mat is not None:
                jm = joint_mat.conj().T if adjoint else joint_mat
                res_t = TensorContractionEngine.apply_multi_axis_operator_to_state_tensor(psi_t, jm, joint_axes)
                out_flat += c * res_t.reshape(self.dim)
            elif len(factors) == 0:
                # Pure identity term c * I
                out_flat += c * psi_flat
            else:
                cur_t = psi_t
                for ax, mat in factors:
                    m_use = mat.conj().T if adjoint else mat
                    cur_t = TensorContractionEngine.apply_local_operator_to_state_tensor(cur_t, m_use, ax)
                out_flat += c * cur_t.reshape(self.dim)

        return out_flat

    def _matvec(self, v: np.ndarray) -> np.ndarray:
        return self._apply_terms(v, adjoint=False)

    def _rmatvec(self, v: np.ndarray) -> np.ndarray:
        return self._apply_terms(v, adjoint=True)

    def apply(self, state_vec: np.ndarray) -> np.ndarray:
        """Applies O|Psi> matrix-free without allocating a global D x D matrix."""
        return self._matvec(state_vec)

    def dagger(self) -> "MatrixFreeOperator":
        """Returns the exact matrix-free Hermitian adjoint O^dagger."""
        adj_terms: List[LocalTensorTerm] = []
        for coeff, factors, joint_axes, joint_mat in self._resolved_terms:
            if joint_mat is not None:
                adj_terms.append(LocalTensorTerm(
                    coefficient=np.conj(coeff),
                    joint_axes=joint_axes,
                    joint_matrix=joint_mat.conj().T
                ))
            else:
                adj_terms.append(LocalTensorTerm(
                    coefficient=np.conj(coeff),
                    factors=tuple((ax, m.conj().T) for ax, m in factors)
                ))
        adj_diag = np.conj(self._diagonal) if self._diagonal is not None else None
        return MatrixFreeOperator(self.space, terms=adj_terms, diagonal=adj_diag, name=f"{self.name}†")

    def expectation(self, state_vec: np.ndarray, require_normalized: bool = True) -> complex:
        psi = self.space.validate_state_vector(state_vec, label="state")
        nrm = float(np.linalg.norm(psi))
        if require_normalized and abs(nrm - 1.0) > 1e-8:
            raise NormalizationError(f"State must be normalized before computing expectation (norm={nrm:.6g}).")
        return complex(np.vdot(psi, self.apply(psi)))

    def hermiticity_error(self, num_probes: int = 6, seed: int = 2026) -> float:
        """Randomized matrix-free Hermiticity probe: max |<u|O|v> - <O u|v>|."""
        rng = np.random.default_rng(seed)
        max_err = 0.0
        for _ in range(num_probes):
            u = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
            v = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
            u /= np.linalg.norm(u)
            v /= np.linalg.norm(v)
            lhs = complex(np.vdot(u, self.apply(v)))
            rhs = complex(np.vdot(self.apply(u), v))
            max_err = max(max_err, abs(lhs - rhs))
        return float(max_err)

    def is_hermitian(self, tol: float = 1e-10) -> bool:
        return self.hermiticity_error() <= tol

    def to_sparse(self) -> sparse.csr_matrix:
        """Explicitly materializes sparse CSR matrix (guarded by `MemoryPolicy`)."""
        d = self.dim
        acc = sparse.csr_matrix((d, d), dtype=np.complex128)
        if self._diagonal is not None:
            acc = acc + sparse.diags(self._diagonal, format="csr")

        for coeff, factors, joint_axes, joint_mat in self._resolved_terms:
            if abs(coeff) == 0.0:
                continue
            if joint_mat is not None:
                # Reorder axes via sparse permutation only if small enough; materialize via basis columns
                self.space.check_dense_operator_memory("to_sparse() for joint multi-axis term")
                cols = [
                    TensorContractionEngine.apply_multi_axis_operator_to_state_tensor(
                        self.indexer.basis_vector(j).reshape(self.space.dims), joint_mat, joint_axes
                    ).reshape(d)
                    for j in range(d)
                ]
                acc = acc + coeff * sparse.csr_matrix(np.column_stack(cols))
            else:
                acc = acc + coeff * TensorProductEngine.embed_sparse_operator(self.space, factors)
        return acc.tocsr()

    def to_dense(self) -> np.ndarray:
        """Materializes dense D x D matrix ONLY if permitted by `MemoryPolicy`."""
        self.space.check_dense_operator_memory(context=f"to_dense() on MatrixFreeOperator '{self.name}'")
        d = self.dim
        eye = np.eye(d, dtype=np.complex128)
        cols = [self.apply(eye[:, j]) for j in range(d)]
        return np.column_stack(cols)

    def __add__(self, other: "MatrixFreeOperator") -> "MatrixFreeOperator":
        if self.space.dims != other.space.dims:
            raise InvalidPhysicalParameterError("Cannot add MatrixFreeOperators on different HilbertSpaces.")
        diag = None
        if self._diagonal is not None and other._diagonal is not None:
            diag = self._diagonal + other._diagonal
        elif self._diagonal is not None:
            diag = self._diagonal.copy()
        elif other._diagonal is not None:
            diag = other._diagonal.copy()
        return MatrixFreeOperator(
            self.space,
            terms=self.terms + other.terms,
            diagonal=diag,
            name=f"({self.name}+{other.name})"
        )

    def __rmul__(self, scalar: complex) -> "MatrixFreeOperator":
        c = complex(scalar)
        scaled_terms = tuple(
            LocalTensorTerm(
                coefficient=c * t.coefficient,
                factors=t.factors,
                joint_axes=t.joint_axes,
                joint_matrix=t.joint_matrix,
                label=t.label
            )
            for t in self.terms
        )
        scaled_diag = (c * self._diagonal) if self._diagonal is not None else None
        return MatrixFreeOperator(self.space, terms=scaled_terms, diagonal=scaled_diag, name=f"({c:g}*{self.name})")

    @classmethod
    def from_local(
        cls,
        space: HilbertSpace,
        subsystem: Union[int, str],
        matrix: MatrixLike,
        coefficient: complex = 1.0,
        name: str = "A_loc"
    ) -> "MatrixFreeOperator":
        return cls(space, terms=[LocalTensorTerm.single_site(subsystem, matrix, coefficient=coefficient)], name=name)

    @classmethod
    def from_product(
        cls,
        space: HilbertSpace,
        factors: Sequence[Tuple[Union[int, str], MatrixLike]],
        coefficient: complex = 1.0,
        name: str = "A_prod"
    ) -> "MatrixFreeOperator":
        return cls(space, terms=[LocalTensorTerm.product_term(factors, coefficient=coefficient)], name=name)


class MatrixFreeHamiltonian(MatrixFreeOperator):
    """
    Hermitian matrix-free composite Hamiltonian supporting iterative ground/excited
    state diagonalization via `scipy.sparse.linalg.eigsh` without building H in RAM.
    """

    def __init__(
        self,
        space: HilbertSpace,
        terms: Sequence[LocalTensorTerm] = (),
        diagonal: Optional[np.ndarray] = None,
        name: str = "H_mf",
        validate_hermitian: bool = True
    ):
        super().__init__(space=space, terms=terms, diagonal=diagonal, name=name)
        if validate_hermitian and not self.is_hermitian(tol=1e-9):
            raise HamiltonianConstructionError(
                f"MatrixFreeHamiltonian '{name}' failed Hermiticity check "
                f"(probe error={self.hermiticity_error():.3e})."
            )

    def solve_lowest(
        self,
        k: int = 4,
        tol: float = 1e-9,
        maxiter: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes lowest `k` eigenvalues and eigenvectors via matrix-free `eigsh`
        (falling back to dense `eigh` only when k >= dim - 1 and memory allows).
        Returns `(energies, eigenvectors_columns, relative_residuals)`.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > self.dim:
            raise InvalidPhysicalParameterError(f"k must satisfy 1 <= k <= {self.dim}. Got: {k}.")

        if k >= self.dim - 1 or self.dim <= 32:
            h_dense = self.to_dense()
            evals_all, evecs_all = np.linalg.eigh(h_dense)
            evals = np.real(evals_all[:k])
            evecs = evecs_all[:, :k].astype(np.complex128)
        else:
            try:
                evals_raw, evecs_raw = eigsh(
                    self.linear_operator,
                    k=k,
                    which="SA",
                    tol=tol,
                    maxiter=maxiter
                )
            except Exception as exc:
                raise EigenvalueSolverError(f"Matrix-free eigsh failed on '{self.name}': {exc}") from exc
            order = np.argsort(np.real(evals_raw))
            evals = np.real(evals_raw[order])
            evecs = evecs_raw[:, order].astype(np.complex128)

        residuals = np.zeros(k, dtype=np.float64)
        for idx in range(k):
            v = evecs[:, idx]
            v /= np.linalg.norm(v)
            evecs[:, idx] = v
            hv = self.apply(v)
            residuals[idx] = float(np.linalg.norm(hv - evals[idx] * v)) / max(abs(float(evals[idx])), 1.0)
        return evals, evecs, residuals
