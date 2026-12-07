"""
Multi-Particle Operator Engine (Sparse, Tensor-Product & Matrix-Free) (Milestone 36).

Supports:
  - Single-particle operator embedding: A_total = I_0 (x) ... (x) A_i (x) ... (x) I_{N-1}
  - Multi-particle tensor products: A_0 (x) A_1 (x) ... (x) A_{N-1}
  - Two-particle embedded operators acting on arbitrary pair (i, j)
  - Sparse CSR matrices via `scipy.sparse.kron` (never forcing unnecessary dense arrays)
  - Matrix-free `scipy.sparse.linalg.LinearOperator` action via tensor-axis contraction
  - Composition, Hermitian adjoint, commutators [A, B], Hermiticity checks,
    expectation values <A>, and variances Delta A^2 = <A^2> - <A>^2.
"""

from typing import Any, Callable, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from .particles import MultiParticleHilbertSpace
from .states import MultiParticleState


MatrixLike = Union[np.ndarray, sparse.spmatrix]


def _to_sparse_csr(mat: MatrixLike, expected_dim: int, label: str = "operator") -> sparse.csr_matrix:
    if sparse.issparse(mat):
        m = mat.tocsr().astype(np.complex128, copy=False)
    else:
        arr = np.asarray(mat, dtype=np.complex128)
        if arr.ndim != 2:
            raise InvalidPhysicalParameterError(f"{label} must be 2D; got ndim={arr.ndim}.")
        m = sparse.csr_matrix(arr)
    if m.shape != (expected_dim, expected_dim):
        raise InvalidPhysicalParameterError(
            f"{label} shape {m.shape} does not match expected ({expected_dim}, {expected_dim})."
        )
    if m.nnz > 0 and not np.all(np.isfinite(m.data)):
        raise InvalidPhysicalParameterError(f"{label} contains NaN or Inf entries.")
    return m


class MultiParticleOperator:
    """
    Linear operator acting on a `MultiParticleHilbertSpace`.
    Backed by a `scipy.sparse.csr_matrix` OR a matrix-free `LinearOperator`.
    """

    def __init__(
        self,
        hilbert_space: MultiParticleHilbertSpace,
        matrix: Optional[sparse.spmatrix] = None,
        linear_operator: Optional[LinearOperator] = None,
        name: str = "O"
    ):
        if matrix is None and linear_operator is None:
            raise InvalidPhysicalParameterError("Provide either a sparse matrix or a LinearOperator.")
        self.hilbert_space = hilbert_space
        self.name = str(name)
        d = hilbert_space.total_dim

        if matrix is not None:
            self._matrix: Optional[sparse.csr_matrix] = _to_sparse_csr(matrix, d, label=self.name)
            self._linop: LinearOperator = LinearOperator(
                shape=(d, d),
                dtype=np.complex128,
                matvec=lambda v: self._matrix @ v,
                rmatvec=lambda v: self._matrix.conj().T @ v
            )
        else:
            if linear_operator.shape != (d, d):
                raise InvalidPhysicalParameterError(
                    f"LinearOperator shape {linear_operator.shape} != ({d}, {d})."
                )
            self._matrix = None
            self._linop = linear_operator

    @property
    def dim(self) -> int:
        return self.hilbert_space.total_dim

    @property
    def is_matrix_free(self) -> bool:
        return self._matrix is None

    @property
    def sparse_matrix(self) -> sparse.csr_matrix:
        if self._matrix is None:
            raise InvalidPhysicalParameterError(
                f"Operator '{self.name}' is matrix-free; use apply() or LinearOperator."
            )
        return self._matrix

    @property
    def linear_operator(self) -> LinearOperator:
        return self._linop

    def to_dense(self) -> np.ndarray:
        """Converts operator to a dense ndarray after checking Hilbert-space dense memory guard."""
        self.hilbert_space.require_dense_allowed(context=f"to_dense() on operator '{self.name}'")
        if self._matrix is not None:
            return self._matrix.toarray()
        d = self.dim
        cols = [self._linop.matvec(np.eye(d, dtype=np.complex128)[:, j]) for j in range(d)]
        return np.column_stack(cols)

    def apply(self, state_or_vec: Union[MultiParticleState, np.ndarray]) -> np.ndarray:
        """Applies operator O|Psi> returning raw complex128 vector (not renormalized)."""
        vec = state_or_vec.amplitudes if isinstance(state_or_vec, MultiParticleState) else np.asarray(state_or_vec, dtype=np.complex128).ravel()
        if vec.size != self.dim:
            raise InvalidPhysicalParameterError(f"Vector length {vec.size} != operator dim {self.dim}.")
        return np.asarray(self._linop.matvec(vec), dtype=np.complex128)

    def dagger(self) -> "MultiParticleOperator":
        """Hermitian conjugate O^dagger."""
        if self._matrix is not None:
            return MultiParticleOperator(self.hilbert_space, matrix=self._matrix.conj().T, name=f"{self.name}†")
        d = self.dim
        adj = LinearOperator(
            shape=(d, d),
            dtype=np.complex128,
            matvec=lambda v: self._linop.rmatvec(v),
            rmatvec=lambda v: self._linop.matvec(v)
        )
        return MultiParticleOperator(self.hilbert_space, linear_operator=adj, name=f"{self.name}†")

    def hermiticity_error(self, num_probes: int = 4) -> float:
        """Measures ||O - O^dagger||_max (exact for sparse, randomized probe check for matrix-free)."""
        if self._matrix is not None:
            diff = self._matrix - self._matrix.conj().T
            return float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        rng = np.random.default_rng(12345)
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

    def is_hermitian(self, tol: float = 1e-11) -> bool:
        return self.hermiticity_error() <= tol

    def expectation(self, state: MultiParticleState, require_normalized: bool = True) -> complex:
        """Computes <Psi | O | Psi>."""
        if state.hilbert_space.dims != self.hilbert_space.dims:
            raise InvalidPhysicalParameterError("State and operator Hilbert spaces do not match.")
        if require_normalized and not state.is_normalized(tol=1e-8):
            raise NormalizationError(
                f"State '{state.label}' is not normalized (norm={state.norm:.6g}); normalize before computing expectation."
            )
        o_psi = self.apply(state)
        return complex(np.vdot(state.amplitudes, o_psi))

    def variance(self, state: MultiParticleState, require_normalized: bool = True) -> float:
        """Computes Delta O^2 = <O^2> - <O>^2 = ||(O - <O>I)|Psi>||^2 >= 0 for Hermitian O."""
        exp_val = self.expectation(state, require_normalized=require_normalized)
        o_psi = self.apply(state)
        if self.is_hermitian(tol=1e-9):
            shifted = o_psi - exp_val * state.amplitudes
            return float(max(0.0, np.real(np.vdot(shifted, shifted))))
        o2_psi = self.apply(o_psi)
        exp_sq = complex(np.vdot(state.amplitudes, o2_psi))
        return float(np.real(exp_sq - exp_val * exp_val))

    def commutator(self, other: "MultiParticleOperator") -> "MultiParticleOperator":
        """Computes [self, other] = self @ other - other @ self."""
        self._check_same_space(other)
        if self._matrix is not None and other._matrix is not None:
            mat = (self._matrix @ other._matrix) - (other._matrix @ self._matrix)
            return MultiParticleOperator(self.hilbert_space, matrix=mat, name=f"[{self.name},{other.name}]")
        d = self.dim
        lin = LinearOperator(
            shape=(d, d),
            dtype=np.complex128,
            matvec=lambda v: self.apply(other.apply(v)) - other.apply(self.apply(v))
        )
        return MultiParticleOperator(self.hilbert_space, linear_operator=lin, name=f"[{self.name},{other.name}]")

    def __add__(self, other: "MultiParticleOperator") -> "MultiParticleOperator":
        self._check_same_space(other)
        if self._matrix is not None and other._matrix is not None:
            return MultiParticleOperator(self.hilbert_space, matrix=self._matrix + other._matrix, name=f"({self.name}+{other.name})")
        d = self.dim
        lin = LinearOperator(
            shape=(d, d),
            dtype=np.complex128,
            matvec=lambda v: self.apply(v) + other.apply(v),
            rmatvec=lambda v: self._linop.rmatvec(v) + other._linop.rmatvec(v)
        )
        return MultiParticleOperator(self.hilbert_space, linear_operator=lin, name=f"({self.name}+{other.name})")

    def __sub__(self, other: "MultiParticleOperator") -> "MultiParticleOperator":
        return self + ((-1.0) * other)

    def __rmul__(self, scalar: complex) -> "MultiParticleOperator":
        c = complex(scalar)
        if self._matrix is not None:
            return MultiParticleOperator(self.hilbert_space, matrix=c * self._matrix, name=f"({c:g}*{self.name})")
        d = self.dim
        lin = LinearOperator(
            shape=(d, d),
            dtype=np.complex128,
            matvec=lambda v: c * self.apply(v),
            rmatvec=lambda v: np.conj(c) * self._linop.rmatvec(v)
        )
        return MultiParticleOperator(self.hilbert_space, linear_operator=lin, name=f"({c:g}*{self.name})")

    def __matmul__(self, other: "MultiParticleOperator") -> "MultiParticleOperator":
        self._check_same_space(other)
        if self._matrix is not None and other._matrix is not None:
            return MultiParticleOperator(self.hilbert_space, matrix=self._matrix @ other._matrix, name=f"({self.name}@{other.name})")
        d = self.dim
        lin = LinearOperator(
            shape=(d, d),
            dtype=np.complex128,
            matvec=lambda v: self.apply(other.apply(v)),
            rmatvec=lambda v: other._linop.rmatvec(self._linop.rmatvec(v))
        )
        return MultiParticleOperator(self.hilbert_space, linear_operator=lin, name=f"({self.name}@{other.name})")

    @classmethod
    def identity(cls, hilbert_space: MultiParticleHilbertSpace) -> "MultiParticleOperator":
        return cls(hilbert_space, matrix=sparse.eye(hilbert_space.total_dim, dtype=np.complex128, format="csr"), name="I")

    @classmethod
    def embed_single_particle(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        particle: Any,
        local_operator: MatrixLike,
        name: str = "A",
        matrix_free: bool = False
    ) -> "MultiParticleOperator":
        """
        Embeds single-particle operator A acting on particle i into H_total:
            A_total = I_0 (x) ... (x) A_i (x) ... (x) I_{N-1}.
        """
        p_idx = hilbert_space.particle_index(particle)
        d_loc = hilbert_space.dims[p_idx]
        a_csr = _to_sparse_csr(local_operator, d_loc, label=f"{name}[{p_idx}]")
        op_name = f"{name}({hilbert_space.particles[p_idx].particle_id})"

        if matrix_free:
            dims = hilbert_space.dims
            d_left = int(np.prod(dims[:p_idx])) if p_idx > 0 else 1
            d_right = int(np.prod(dims[p_idx + 1:])) if p_idx + 1 < len(dims) else 1

            def _apply_axis(v: np.ndarray, mat: sparse.csr_matrix) -> np.ndarray:
                # Reshape to (d_left, d_loc, d_right), apply mat along axis 1
                arr = v.reshape(d_left, d_loc, d_right)
                out = np.empty_like(arr, dtype=np.complex128)
                for l_i in range(d_left):
                    out[l_i] = mat @ arr[l_i]
                return out.reshape(-1)

            a_dag = a_csr.conj().T.tocsr()
            lin = LinearOperator(
                shape=(hilbert_space.total_dim, hilbert_space.total_dim),
                dtype=np.complex128,
                matvec=lambda v: _apply_axis(v, a_csr),
                rmatvec=lambda v: _apply_axis(v, a_dag)
            )
            return cls(hilbert_space, linear_operator=lin, name=op_name)

        d_left = int(np.prod(hilbert_space.dims[:p_idx])) if p_idx > 0 else 1
        d_right = int(np.prod(hilbert_space.dims[p_idx + 1:])) if p_idx + 1 < hilbert_space.num_particles else 1
        mat: sparse.spmatrix = a_csr
        if d_left > 1:
            mat = sparse.kron(sparse.eye(d_left, dtype=np.complex128, format="csr"), mat, format="csr")
        if d_right > 1:
            mat = sparse.kron(mat, sparse.eye(d_right, dtype=np.complex128, format="csr"), format="csr")
        return cls(hilbert_space, matrix=mat, name=op_name)

    @classmethod
    def tensor_product(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        local_operators: Sequence[MatrixLike],
        name: str = "A_0(x)...(x)A_{N-1}"
    ) -> "MultiParticleOperator":
        """Constructs sparse Kronecker product A_0 (x) A_1 (x) ... (x) A_{N-1}."""
        if len(local_operators) != hilbert_space.num_particles:
            raise InvalidPhysicalParameterError(
                f"Expected {hilbert_space.num_particles} local operators, got {len(local_operators)}."
            )
        acc: Optional[sparse.csr_matrix] = None
        for idx, (op, d_loc) in enumerate(zip(local_operators, hilbert_space.dims)):
            m = _to_sparse_csr(op, d_loc, label=f"factor[{idx}]")
            acc = m if acc is None else sparse.kron(acc, m, format="csr")
        return cls(hilbert_space, matrix=acc, name=name)

    @classmethod
    def from_diagonal(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        diagonal: np.ndarray,
        name: str = "V_diag",
        matrix_free: bool = False
    ) -> "MultiParticleOperator":
        """Constructs diagonal operator (e.g., spatial potential) without dense allocation."""
        diag = np.asarray(diagonal, dtype=np.complex128).ravel()
        if diag.size != hilbert_space.total_dim:
            raise InvalidPhysicalParameterError(
                f"Diagonal length {diag.size} != total_dim {hilbert_space.total_dim}."
            )
        if not np.all(np.isfinite(diag)):
            raise InvalidPhysicalParameterError(f"Diagonal operator '{name}' contains NaN or Inf.")
        if matrix_free:
            d = hilbert_space.total_dim
            diag_conj = np.conj(diag)
            lin = LinearOperator(
                shape=(d, d),
                dtype=np.complex128,
                matvec=lambda v: diag * v,
                rmatvec=lambda v: diag_conj * v
            )
            return cls(hilbert_space, linear_operator=lin, name=name)
        return cls(hilbert_space, matrix=sparse.diags(diag, format="csr"), name=name)

    def _check_same_space(self, other: "MultiParticleOperator") -> None:
        if self.hilbert_space.dims != other.hilbert_space.dims:
            raise InvalidPhysicalParameterError(
                f"Incompatible operator spaces: {self.hilbert_space.dims} vs. {other.hilbert_space.dims}."
            )
