"""
Canonical Tensor Indexing, Basis Ordering & Subsystem Permutation Engine (Milestone 37).

CANONICAL BASIS ORDERING CONVENTION (`C_ROW_MAJOR_KRONECKER`):
  For H_total = H_0 (x) H_1 (x) ... (x) H_{N-1} with dimensions (d_0, d_1, ..., d_{N-1}):
  - Multi-index (i_0, i_1, ..., i_{N-1}) maps to flat index:
        flat = (((i_0 * d_1 + i_1) * d_2 + i_2) ... ) * d_{N-1} + i_{N-1}
  - Subsystem 0 is the MOST significant index; subsystem N-1 is the LEAST significant.
  - This matches `numpy.kron`, `scipy.sparse.kron`, `ndarray.reshape(dims, order='C')`,
    and Milestone 36's `MultiParticleHilbertSpace` identically.
  - Operator tensors have shape (d_0, ..., d_{N-1}, d_0, ..., d_{N-1}) where the first N
    axes are row (bra/output) indices and the last N axes are column (ket/input) indices.
"""

from typing import Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from .space import HilbertSpace


CANONICAL_BASIS_ORDER: str = "C_ROW_MAJOR_KRONECKER"


class BasisIndexer:
    """Bijective multi-index <-> flat-index mapping and ket-label utilities for `HilbertSpace`."""

    def __init__(self, space: HilbertSpace):
        self.space = space
        self.dims = space.dims
        self.num_subsystems = space.num_subsystems
        self.total_dim = space.total_dim
        # Precompute C-order strides for O(N) flat <-> multi conversion
        strides = [1] * self.num_subsystems
        for k in range(self.num_subsystems - 2, -1, -1):
            strides[k] = strides[k + 1] * self.dims[k + 1]
        self.strides: Tuple[int, ...] = tuple(strides)

    def multi_to_flat(self, multi_index: Sequence[int]) -> int:
        if len(multi_index) != self.num_subsystems:
            raise InvalidPhysicalParameterError(
                f"Expected {self.num_subsystems} local indices, got {len(multi_index)}."
            )
        flat = 0
        for axis, (idx, dim, stride) in enumerate(zip(multi_index, self.dims, self.strides)):
            iv = int(idx)
            if iv < 0 or iv >= dim:
                raise InvalidPhysicalParameterError(
                    f"Local index {iv} out of range [0, {dim - 1}] for subsystem {axis}."
                )
            flat += iv * stride
        return flat

    def flat_to_multi(self, flat_index: int) -> Tuple[int, ...]:
        fv = int(flat_index)
        if fv < 0 or fv >= self.total_dim:
            raise InvalidPhysicalParameterError(f"Flat index {fv} out of range [0, {self.total_dim - 1}].")
        rem = fv
        out = []
        for stride in self.strides:
            q, rem = divmod(rem, stride)
            out.append(q)
        return tuple(out)

    def ket_label(self, flat_or_multi: Union[int, Sequence[int]]) -> str:
        multi = self.flat_to_multi(flat_or_multi) if isinstance(flat_or_multi, (int, np.integer)) else tuple(int(i) for i in flat_or_multi)
        parts = [self.space.subsystems[a].label_for(idx) for a, idx in enumerate(multi)]
        return "|" + ",".join(parts) + ">"

    def basis_vector(self, flat_or_multi: Union[int, Sequence[int]]) -> np.ndarray:
        self.space.check_state_memory("canonical basis vector")
        flat = int(flat_or_multi) if isinstance(flat_or_multi, (int, np.integer)) else self.multi_to_flat(flat_or_multi)
        vec = np.zeros(self.total_dim, dtype=np.complex128)
        vec[flat] = 1.0 + 0.0j
        return vec

    def reshape_state_to_tensor(self, state_vec: np.ndarray, copy: bool = False) -> np.ndarray:
        """Returns view (when contiguous and copy=False) of shape (d_0, ..., d_{N-1})."""
        arr = self.space.validate_state_vector(state_vec)
        view = arr.reshape(self.dims)
        return view.copy() if copy else view

    def flatten_tensor_to_state(self, tensor: np.ndarray, copy: bool = False) -> np.ndarray:
        arr = np.asarray(tensor, dtype=np.complex128)
        if arr.shape != self.dims:
            raise InvalidPhysicalParameterError(f"State tensor shape {arr.shape} != dims {self.dims}.")
        flat = arr.reshape(self.total_dim)
        return flat.copy() if copy else flat

    def reshape_operator_to_tensor(self, op_matrix: np.ndarray) -> np.ndarray:
        """Reshapes (D, D) dense matrix into rank-2N tensor (d_0,...,d_{N-1}, d_0,...,d_{N-1})."""
        arr = np.asarray(op_matrix, dtype=np.complex128)
        self.space.validate_operator_shape(arr)
        return arr.reshape(self.dims + self.dims)

    def validate_permutation(self, permutation: Sequence[Union[int, str]]) -> Tuple[int, ...]:
        perm = tuple(self.space.subsystem_index(p) for p in permutation)
        if len(perm) != self.num_subsystems or len(set(perm)) != self.num_subsystems:
            raise InvalidPhysicalParameterError(
                f"permutation must contain each of the {self.num_subsystems} subsystems exactly once. Got: {permutation}."
            )
        return perm


def permute_state_tensor(
    state_vec: np.ndarray,
    space: HilbertSpace,
    permutation: Sequence[Union[int, str]]
) -> Tuple[np.ndarray, HilbertSpace]:
    """
    Permutes subsystem ordering of |Psi> according to `permutation` (where new
    axis k receives old subsystem `permutation[k]`).
    Returns `(permuted_flat_state, permuted_hilbert_space)`.
    """
    indexer = BasisIndexer(space)
    perm = indexer.validate_permutation(permutation)
    tensor = indexer.reshape_state_to_tensor(state_vec)
    perm_tensor = np.transpose(tensor, perm)
    new_space = HilbertSpace([space.subsystems[i] for i in perm], policy=space.policy)
    return np.ascontiguousarray(perm_tensor).reshape(space.total_dim), new_space


def permute_operator_axes(
    op_matrix: np.ndarray,
    space: HilbertSpace,
    permutation: Sequence[Union[int, str]]
) -> Tuple[np.ndarray, HilbertSpace]:
    """
    Permutes both row and column subsystem axes of a dense operator matrix O
    consistently with `permute_state_tensor`.
    """
    indexer = BasisIndexer(space)
    perm = indexer.validate_permutation(permutation)
    n = space.num_subsystems
    op_t = indexer.reshape_operator_to_tensor(op_matrix)
    full_perm = list(perm) + [p + n for p in perm]
    perm_t = np.transpose(op_t, full_perm)
    new_space = HilbertSpace([space.subsystems[i] for i in perm], policy=space.policy)
    return np.ascontiguousarray(perm_t).reshape(space.total_dim, space.total_dim), new_space
