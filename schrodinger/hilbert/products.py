"""
Advanced Tensor Product Engine (Dense, Sparse & Nested) (Milestone 37).

Implements:
  - Vector tensor products:  |psi_0> (x) |psi_1> (x) ... (x) |psi_{N-1}>
  - Dense matrix tensor products: A_0 (x) A_1 (x) ... (x) A_{N-1}
  - Sparse Kronecker products via `scipy.sparse.kron` (CSR)
  - Nested tensor-product flattening with pre-allocation memory validation
  - Operator embedding on arbitrary subsystem subsets without dense bloat
"""

from typing import Iterable, List, Optional, Sequence, Tuple, Union, Any
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError
from .memory import MemoryEstimator, MemoryPolicy
from .space import HilbertSpace


MatrixLike = Union[np.ndarray, sparse.spmatrix]


class TensorProductEngine:
    """Memory-aware dense and sparse Kronecker tensor-product operations."""

    @staticmethod
    def _flatten_nested(items: Sequence[Any]) -> List[Any]:
        """Recursively flattens nested tuples/lists of vectors or matrices (not ndarrays)."""
        flat: List[Any] = []
        for item in items:
            if isinstance(item, (list, tuple)) and not isinstance(item, np.ndarray):
                if len(item) == 0:
                    continue
                # Distinguish a raw numeric Python vector [1, 0] from a nested list of arrays/lists
                if all(isinstance(x, (int, float, complex, np.number)) for x in item):
                    flat.append(np.asarray(item, dtype=np.complex128))
                else:
                    flat.extend(TensorProductEngine._flatten_nested(item))
            else:
                flat.append(item)
        return flat

    @classmethod
    def vector_kron(
        cls,
        *vectors: Union[np.ndarray, Sequence[complex]],
        normalize: bool = False,
        policy: MemoryPolicy = MemoryPolicy()
    ) -> np.ndarray:
        """
        Computes |psi_0> (x) |psi_1> (x) ... (x) |psi_{N-1}> in canonical C-order.
        Supports nested sequences of vectors and validates memory limits beforehand.
        """
        raw = cls._flatten_nested(vectors)
        if len(raw) == 0:
            raise InvalidPhysicalParameterError("vector_kron requires at least one state vector.")

        vecs: List[np.ndarray] = []
        dims: List[int] = []
        for idx, v in enumerate(raw):
            arr = np.asarray(v, dtype=np.complex128).ravel()
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                raise InvalidPhysicalParameterError(f"Vector factor {idx} is empty or contains non-finite values.")
            vecs.append(arr)
            dims.append(arr.size)

        MemoryEstimator.check_state_allocation(dims, policy=policy, context="vector_kron")
        out = vecs[0].copy()
        for v in vecs[1:]:
            out = np.kron(out, v)

        if normalize:
            nrm = float(np.linalg.norm(out))
            if nrm <= 1e-15:
                raise InvalidPhysicalParameterError("Tensor-product vector has zero norm; cannot normalize.")
            out = out / nrm
        return out

    @classmethod
    def dense_matrix_kron(
        cls,
        *matrices: MatrixLike,
        policy: MemoryPolicy = MemoryPolicy()
    ) -> np.ndarray:
        """
        Computes dense Kronecker product A_0 (x) A_1 (x) ... (x) A_{N-1} after
        strictly checking `MemoryPolicy.max_dense_matrix_bytes`.
        """
        raw = cls._flatten_nested(matrices)
        if len(raw) == 0:
            raise InvalidPhysicalParameterError("dense_matrix_kron requires at least one matrix.")

        mats: List[np.ndarray] = []
        tot_r, tot_c = 1, 1
        for idx, m in enumerate(raw):
            arr = m.toarray().astype(np.complex128, copy=False) if sparse.issparse(m) else np.asarray(m, dtype=np.complex128)
            if arr.ndim != 2:
                raise InvalidPhysicalParameterError(f"Factor {idx} must be a 2D matrix; got ndim={arr.ndim}.")
            if not np.all(np.isfinite(arr)):
                raise InvalidPhysicalParameterError(f"Matrix factor {idx} contains non-finite values.")
            tot_r *= arr.shape[0]
            tot_c *= arr.shape[1]
            mats.append(arr)

        MemoryEstimator.check_dense_matrix_allocation(tot_r, tot_c, policy=policy, context="dense_matrix_kron")
        out = mats[0].copy()
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    @classmethod
    def sparse_matrix_kron(
        cls,
        *matrices: MatrixLike,
        policy: MemoryPolicy = MemoryPolicy(),
        fmt: str = "csr"
    ) -> sparse.spmatrix:
        """
        Computes sparse Kronecker product A_0 (x) A_1 (x) ... (x) A_{N-1} using
        `scipy.sparse.kron`, checking estimated nonzero memory before assembly.
        """
        raw = cls._flatten_nested(matrices)
        if len(raw) == 0:
            raise InvalidPhysicalParameterError("sparse_matrix_kron requires at least one matrix.")

        sp_mats: List[sparse.csr_matrix] = []
        tot_r, tot_nnz = 1, 1
        for idx, m in enumerate(raw):
            sm = m.tocsr().astype(np.complex128, copy=False) if sparse.issparse(m) else sparse.csr_matrix(np.asarray(m, dtype=np.complex128))
            if sm.ndim != 2:
                raise InvalidPhysicalParameterError(f"Factor {idx} must be 2D; got ndim={sm.ndim}.")
            if sm.nnz > 0 and not np.all(np.isfinite(sm.data)):
                raise InvalidPhysicalParameterError(f"Sparse factor {idx} contains non-finite values.")
            tot_r *= sm.shape[0]
            tot_nnz *= max(sm.nnz, 0)
            sp_mats.append(sm)

        MemoryEstimator.check_sparse_allocation(tot_r, tot_nnz, policy=policy, context="sparse_matrix_kron")
        acc: sparse.spmatrix = sp_mats[0]
        for sm in sp_mats[1:]:
            acc = sparse.kron(acc, sm, format=fmt)
        return acc.asformat(fmt)

    @classmethod
    def operator_kron(
        cls,
        *matrices: MatrixLike,
        prefer_sparse: bool = True,
        policy: MemoryPolicy = MemoryPolicy()
    ) -> MatrixLike:
        """Dispatches to sparse or dense Kronecker product based on preference and policy."""
        if prefer_sparse:
            return cls.sparse_matrix_kron(*matrices, policy=policy)
        return cls.dense_matrix_kron(*matrices, policy=policy)

    @classmethod
    def embed_sparse_operator(
        cls,
        space: HilbertSpace,
        subsystem_ops: Sequence[Tuple[Union[int, str], MatrixLike]]
    ) -> sparse.csr_matrix:
        """
        Builds sparse tensor product putting given local operators on specified
        subsystems and identity matrices I on all remaining subsystems.
        """
        op_map = {}
        for sel, mat in subsystem_ops:
            idx = space.subsystem_index(sel)
            if idx in op_map:
                raise InvalidPhysicalParameterError(f"Duplicate operator specified for subsystem {idx}.")
            d_loc = space.dims[idx]
            sm = mat.tocsr().astype(np.complex128, copy=False) if sparse.issparse(mat) else sparse.csr_matrix(np.asarray(mat, dtype=np.complex128))
            if sm.shape != (d_loc, d_loc):
                raise InvalidPhysicalParameterError(
                    f"Local operator on subsystem {idx} has shape {sm.shape}, expected ({d_loc}, {d_loc})."
                )
            op_map[idx] = sm

        factors: List[sparse.spmatrix] = []
        for idx, d_loc in enumerate(space.dims):
            if idx in op_map:
                factors.append(op_map[idx])
            else:
                factors.append(sparse.eye(d_loc, dtype=np.complex128, format="csr"))
        return cls.sparse_matrix_kron(*factors, policy=space.policy, fmt="csr")
