"""
Memory Estimation, Allocation Safeguards & Sparse Conversion Utilities (Milestone 37).

Every potentially large tensor, state vector, or operator allocation checks
`MemoryPolicy` BEFORE allocating NumPy/SciPy buffers, raising `ResourceLimitError`
with actionable diagnostics rather than exhausting RAM silently.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, ResourceLimitError
from schrodinger.logging_config import emit_numerical_warning, get_logger


_logger = get_logger("hilbert.memory")


@dataclass(frozen=True)
class MemoryPolicy:
    """Configurable memory and dimension limits for composite Hilbert spaces."""
    max_total_dim: int = 4_194_304               # 2^22 (~22 qubits for state vectors)
    max_state_bytes: int = 256 * 1024 * 1024     # 256 MiB per complex128 state vector
    max_dense_matrix_bytes: int = 64 * 1024 * 1024  # 64 MiB (~2048 x 2048 complex128)
    max_sparse_bytes: int = 512 * 1024 * 1024    # 512 MiB for sparse CSR operators
    warn_fraction: float = 0.75                  # Emit warning when reaching 75% of limit

    def __post_init__(self) -> None:
        for name, val in (
            ("max_total_dim", self.max_total_dim),
            ("max_state_bytes", self.max_state_bytes),
            ("max_dense_matrix_bytes", self.max_dense_matrix_bytes),
            ("max_sparse_bytes", self.max_sparse_bytes),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise InvalidPhysicalParameterError(f"{name} must be a positive integer. Got: {val!r}.")
        if not (0.0 < self.warn_fraction <= 1.0):
            raise InvalidPhysicalParameterError("warn_fraction must lie in (0, 1].")


@dataclass(frozen=True)
class MemoryEstimate:
    """Pre-allocation memory estimate for a composite space of dimension D = prod(d_i)."""
    dims: Tuple[int, ...]
    total_dim: int
    dtype_bytes: int
    state_vector_bytes: int
    dense_operator_bytes: int
    sparse_operator_est_bytes: int
    state_allowed: bool
    dense_operator_allowed: bool
    sparse_operator_allowed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dims": self.dims,
            "total_dim": self.total_dim,
            "state_vector_mib": self.state_vector_bytes / (1024.0 ** 2),
            "dense_operator_mib": self.dense_operator_bytes / (1024.0 ** 2),
            "sparse_operator_est_mib": self.sparse_operator_est_bytes / (1024.0 ** 2),
            "state_allowed": self.state_allowed,
            "dense_operator_allowed": self.dense_operator_allowed,
            "sparse_operator_allowed": self.sparse_operator_allowed
        }


class MemoryEstimator:
    """Computes exact arbitrary-precision dimension products and enforces `MemoryPolicy`."""

    @staticmethod
    def safe_product(dims: Sequence[int]) -> int:
        if len(dims) == 0:
            raise InvalidPhysicalParameterError("Dimension sequence must be non-empty.")
        prod = 1
        for d in dims:
            if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) < 1:
                raise InvalidPhysicalParameterError(f"Each subsystem dimension must be an integer >= 1. Got: {d!r}.")
            prod *= int(d)
        return prod

    @classmethod
    def estimate(
        cls,
        dims: Sequence[int],
        dtype: Any = np.complex128,
        avg_nnz_per_row: int = 8,
        policy: MemoryPolicy = MemoryPolicy()
    ) -> MemoryEstimate:
        dim_tuple = tuple(int(d) for d in dims)
        total_dim = cls.safe_product(dim_tuple)
        itemsize = int(np.dtype(dtype).itemsize)
        state_bytes = total_dim * itemsize
        dense_bytes = total_dim * total_dim * itemsize
        # CSR: data (itemsize) + int32 col idx (4B) per nnz + int32 indptr (4B) per row
        nnz_est = total_dim * max(1, int(avg_nnz_per_row))
        sparse_bytes = nnz_est * (itemsize + 4) + (total_dim + 1) * 4

        return MemoryEstimate(
            dims=dim_tuple,
            total_dim=total_dim,
            dtype_bytes=itemsize,
            state_vector_bytes=state_bytes,
            dense_operator_bytes=dense_bytes,
            sparse_operator_est_bytes=sparse_bytes,
            state_allowed=(total_dim <= policy.max_total_dim and state_bytes <= policy.max_state_bytes),
            dense_operator_allowed=(dense_bytes <= policy.max_dense_matrix_bytes),
            sparse_operator_allowed=(sparse_bytes <= policy.max_sparse_bytes)
        )

    @classmethod
    def check_state_allocation(
        cls,
        dims: Sequence[int],
        policy: MemoryPolicy = MemoryPolicy(),
        dtype: Any = np.complex128,
        context: str = "state vector allocation"
    ) -> MemoryEstimate:
        est = cls.estimate(dims, dtype=dtype, policy=policy)
        if est.total_dim > policy.max_total_dim:
            raise ResourceLimitError(
                f"Refusing {context}: total_dim={est.total_dim:,} exceeds "
                f"max_total_dim={policy.max_total_dim:,} (dims={est.dims})."
            )
        if est.state_vector_bytes > policy.max_state_bytes:
            raise ResourceLimitError(
                f"Refusing {context}: requires {est.state_vector_bytes / (1024 ** 2):.2f} MiB, "
                f"exceeding max_state_bytes={policy.max_state_bytes / (1024 ** 2):.2f} MiB."
            )
        if est.state_vector_bytes >= policy.warn_fraction * policy.max_state_bytes:
            emit_numerical_warning(
                _logger,
                f"{context} approaches state memory limit "
                f"({est.state_vector_bytes / (1024 ** 2):.2f} MiB / {policy.max_state_bytes / (1024 ** 2):.2f} MiB)."
            )
        return est

    @classmethod
    def check_dense_matrix_allocation(
        cls,
        rows: int,
        cols: int,
        policy: MemoryPolicy = MemoryPolicy(),
        dtype: Any = np.complex128,
        context: str = "dense matrix allocation"
    ) -> int:
        itemsize = int(np.dtype(dtype).itemsize)
        req_bytes = int(rows) * int(cols) * itemsize
        if req_bytes > policy.max_dense_matrix_bytes:
            raise ResourceLimitError(
                f"Refusing {context} of shape ({rows:,}, {cols:,}): requires "
                f"{req_bytes / (1024 ** 2):.2f} MiB, exceeding "
                f"max_dense_matrix_bytes={policy.max_dense_matrix_bytes / (1024 ** 2):.2f} MiB. "
                "Use sparse CSR matrices or MatrixFreeOperator instead."
            )
        if req_bytes >= policy.warn_fraction * policy.max_dense_matrix_bytes:
            emit_numerical_warning(
                _logger,
                f"{context} ({rows}x{cols}) approaches dense memory limit "
                f"({req_bytes / (1024 ** 2):.2f} MiB)."
            )
        return req_bytes

    @classmethod
    def check_sparse_allocation(
        cls,
        total_dim: int,
        est_nnz: int,
        policy: MemoryPolicy = MemoryPolicy(),
        dtype: Any = np.complex128,
        context: str = "sparse matrix allocation"
    ) -> int:
        itemsize = int(np.dtype(dtype).itemsize)
        req_bytes = int(est_nnz) * (itemsize + 4) + (int(total_dim) + 1) * 4
        if req_bytes > policy.max_sparse_bytes:
            raise ResourceLimitError(
                f"Refusing {context}: estimated {est_nnz:,} nonzeros ({req_bytes / (1024 ** 2):.2f} MiB) "
                f"exceeds max_sparse_bytes={policy.max_sparse_bytes / (1024 ** 2):.2f} MiB. "
                "Use MatrixFreeOperator instead."
            )
        return req_bytes


def to_sparse_if_beneficial(
    matrix: Union[np.ndarray, sparse.spmatrix],
    density_threshold: float = 0.25,
    zero_tol: float = 1e-15
) -> Union[np.ndarray, sparse.csr_matrix]:
    """
    Converts a dense matrix to `scipy.sparse.csr_matrix` when its nonzero density
    is at or below `density_threshold`; leaves already-sparse matrices in CSR format.
    """
    if sparse.issparse(matrix):
        return matrix.tocsr()
    arr = np.asarray(matrix, dtype=np.complex128)
    if arr.ndim != 2:
        raise InvalidPhysicalParameterError(f"Expected 2D matrix, got ndim={arr.ndim}.")
    total_entries = arr.size
    if total_entries == 0:
        return sparse.csr_matrix(arr)
    nnz = int(np.count_nonzero(np.abs(arr) > zero_tol))
    if (nnz / float(total_entries)) <= density_threshold:
        cleaned = np.where(np.abs(arr) > zero_tol, arr, 0.0 + 0.0j)
        return sparse.csr_matrix(cleaned)
    return arr
