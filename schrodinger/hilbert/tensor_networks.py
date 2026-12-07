"""
Foundational Tensor-Train / Matrix Product State (MPS) Representation (Milestone 37).

Represents an N-subsystem state tensor Psi[i_0, i_1, ..., i_{N-1}] as a chain of
rank-3 core tensors G_k of shape (r_k, d_k, r_{k+1}) with boundary bond dimensions
r_0 = r_N = 1:
    Psi[i_0, ..., i_{N-1}] = G_0[0, i_0, :] @ G_1[:, i_1, :] @ ... @ G_{N-1}[:, i_{N-1}, 0].

Compression uses sequential TT-SVD with configurable singular-value tolerance
`tol` and maximum bond dimension `max_bond_dim`, tracking exact Frobenius
truncation error bounds:
    ||Psi - Psi_TT||_2 <= sqrt(sum_k discarded_sv_sq_k).

Scope Notice:
  This module provides a clean, mathematically exact Tensor-Train / MPS
  foundation (decomposition, compression, bond-dimension reporting, norm,
  inner products, 1-site expectation values, and small-tensor reconstruction).
  Full DMRG / TEBD many-body variational algorithms are deferred to future milestones.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError
from .memory import MemoryEstimator, MemoryPolicy
from .space import HilbertSpace


@dataclass(frozen=True)
class TensorTrainCompressionReport:
    """Diagnostics for TT-SVD factorization and truncation."""
    physical_dims: Tuple[int, ...]
    bond_dimensions: Tuple[int, ...]      # length N + 1: (1, r_1, ..., r_{N-1}, 1)
    max_bond_dim_used: int
    full_elements: int
    tt_parameters: int
    compression_ratio: float              # full_elements / tt_parameters
    truncation_error_bound: float         # sqrt(sum of discarded singular values^2)
    relative_truncation_bound: float


class TensorTrain:
    """Matrix Product State (MPS) / Tensor-Train representation of a composite quantum state."""

    def __init__(
        self,
        cores: Sequence[np.ndarray],
        space: Optional[HilbertSpace] = None,
        truncation_error_bound: float = 0.0
    ):
        if len(cores) == 0:
            raise InvalidPhysicalParameterError("TensorTrain requires at least one core tensor.")
        validated: List[np.ndarray] = []
        phys_dims: List[int] = []
        bonds: List[int] = [1]

        for k, core in enumerate(cores):
            arr = np.asarray(core, dtype=np.complex128)
            if arr.ndim != 3:
                raise InvalidPhysicalParameterError(f"Core {k} must be rank-3 (r_left, d_k, r_right); got shape {arr.shape}.")
            if arr.shape[0] != bonds[-1]:
                raise InvalidPhysicalParameterError(
                    f"Bond dimension mismatch at site {k}: expected r_left={bonds[-1]}, got {arr.shape[0]}."
                )
            validated.append(arr.copy())
            phys_dims.append(int(arr.shape[1]))
            bonds.append(int(arr.shape[2]))

        if bonds[-1] != 1:
            raise InvalidPhysicalParameterError(f"Final right bond dimension must be 1; got {bonds[-1]}.")

        self.cores: Tuple[np.ndarray, ...] = tuple(validated)
        self.num_sites: int = len(self.cores)
        self.physical_dims: Tuple[int, ...] = tuple(phys_dims)
        self.bond_dimensions: Tuple[int, ...] = tuple(bonds)
        self.space: HilbertSpace = space if space is not None else HilbertSpace.from_dims(self.physical_dims)
        if self.space.dims != self.physical_dims:
            raise InvalidPhysicalParameterError(
                f"Provided HilbertSpace dims {self.space.dims} != TT physical_dims {self.physical_dims}."
            )
        self.truncation_error_bound: float = float(truncation_error_bound)

    @property
    def num_parameters(self) -> int:
        return int(sum(c.size for c in self.cores))

    @property
    def max_bond_dim(self) -> int:
        return int(max(self.bond_dimensions))

    @classmethod
    def from_state_vector(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        tol: float = 1e-12,
        max_bond_dim: Optional[int] = None
    ) -> Tuple["TensorTrain", TensorTrainCompressionReport]:
        """
        Factorizes a state vector |Psi> into a left-canonical Tensor-Train / MPS
        via sequential TT-SVD with relative singular-value truncation tolerance `tol`
        and optional `max_bond_dim`.
        """
        psi = space.validate_state_vector(state_vec, label="state_vec")
        orig_norm = float(np.linalg.norm(psi))
        if tol < 0.0 or not math.isfinite(tol):
            raise InvalidPhysicalParameterError(f"tol must be finite and >= 0. Got: {tol}.")
        if max_bond_dim is not None and (isinstance(max_bond_dim, bool) or max_bond_dim < 1):
            raise InvalidPhysicalParameterError(f"max_bond_dim must be an integer >= 1. Got: {max_bond_dim!r}.")

        dims = space.dims
        n = space.num_subsystems
        # Distribute global Frobenius tolerance across the (n - 1) SVD splits
        delta_per_split = (tol * orig_norm) / math.sqrt(max(1, n - 1)) if orig_norm > 0.0 else 0.0

        cores: List[np.ndarray] = []
        remainder = psi.copy()
        r_prev = 1
        discarded_sq = 0.0

        for k in range(n - 1):
            d_k = dims[k]
            mat = remainder.reshape(r_prev * d_k, -1)
            u_mat, s_vals, vh_mat = np.linalg.svd(mat, full_matrices=False)

            # Determine truncation rank: discard smallest singular values whose tail L2 norm <= delta_per_split
            if delta_per_split > 0.0 and s_vals.size > 1:
                tail_sq = np.cumsum((s_vals[::-1] ** 2))[::-1]
                # Keep largest r such that discarded tail_sq[r] <= delta_per_split^2
                keep_rank = int(s_vals.size)
                for r_try in range(1, s_vals.size):
                    if tail_sq[r_try] <= delta_per_split * delta_per_split:
                        keep_rank = r_try
                        break
            else:
                keep_rank = int(np.sum(s_vals > 0.0)) or 1

            if max_bond_dim is not None:
                keep_rank = min(keep_rank, int(max_bond_dim))
            keep_rank = max(1, keep_rank)

            if keep_rank < s_vals.size:
                discarded_sq += float(np.sum(s_vals[keep_rank:] ** 2))

            u_trunc = u_mat[:, :keep_rank]
            s_trunc = s_vals[:keep_rank]
            vh_trunc = vh_mat[:keep_rank, :]

            cores.append(u_trunc.reshape(r_prev, d_k, keep_rank))
            remainder = (s_trunc[:, None] * vh_trunc)
            r_prev = keep_rank

        cores.append(remainder.reshape(r_prev, dims[-1], 1))
        err_bound = math.sqrt(max(0.0, discarded_sq))
        tt = cls(cores, space=space, truncation_error_bound=err_bound)

        full_elems = space.total_dim
        tt_params = tt.num_parameters
        report = TensorTrainCompressionReport(
            physical_dims=dims,
            bond_dimensions=tt.bond_dimensions,
            max_bond_dim_used=tt.max_bond_dim,
            full_elements=full_elems,
            tt_parameters=tt_params,
            compression_ratio=float(full_elems) / float(max(1, tt_params)),
            truncation_error_bound=err_bound,
            relative_truncation_bound=err_bound / max(orig_norm, 1e-30)
        )
        return tt, report

    def to_state_vector(self, policy: Optional[MemoryPolicy] = None) -> np.ndarray:
        """Reconstructs the full dense state vector (guarded by `MemoryPolicy` for small tensors)."""
        pol = policy if policy is not None else self.space.policy
        MemoryEstimator.check_state_allocation(
            self.physical_dims, policy=pol, context="TensorTrain.to_state_vector()"
        )
        acc = self.cores[0]  # (1, d_0, r_1)
        for core in self.cores[1:]:
            acc = np.tensordot(acc, core, axes=([-1], [0]))
        return np.ascontiguousarray(acc).reshape(self.space.total_dim)

    def reconstruction_error(self, reference_state: np.ndarray) -> Tuple[float, float]:
        """Returns `(absolute_l2_error, relative_l2_error)` against `reference_state`."""
        ref = self.space.validate_state_vector(reference_state, label="reference_state")
        rec = self.to_state_vector()
        abs_err = float(np.linalg.norm(rec - ref))
        ref_nrm = float(np.linalg.norm(ref))
        return abs_err, abs_err / max(ref_nrm, 1e-30)

    def inner_product(self, other: "TensorTrain") -> complex:
        """Computes exact <self | other> in O(N * d * r^3) without reconstructing full state vectors."""
        if self.physical_dims != other.physical_dims:
            raise InvalidPhysicalParameterError("TensorTrains must share identical physical dimensions.")
        env = np.ones((1, 1), dtype=np.complex128)
        for c_bra, c_ket in zip(self.cores, other.cores):
            # env[a, b] * conj(c_bra[a, s, a']) * c_ket[b, s, b'] -> env_next[a', b']
            tmp = np.tensordot(env, np.conj(c_bra), axes=([0], [0]))  # (b, s, a')
            env = np.tensordot(tmp, c_ket, axes=([0, 1], [0, 1]))     # (a', b')
        return complex(env[0, 0])

    def norm(self) -> float:
        return math.sqrt(max(0.0, float(np.real(self.inner_product(self)))))

    def local_expectation(self, site: Union[int, str], local_op: Union[np.ndarray, sparse.spmatrix]) -> complex:
        """Evaluates <Psi_TT | O_site | Psi_TT> directly in MPS form without full reconstruction."""
        idx = self.space.subsystem_index(site)
        op = local_op.toarray().astype(np.complex128) if sparse.issparse(local_op) else np.asarray(local_op, dtype=np.complex128)
        d_loc = self.physical_dims[idx]
        if op.shape != (d_loc, d_loc):
            raise InvalidPhysicalParameterError(f"local_op shape {op.shape} != ({d_loc}, {d_loc}).")

        env = np.ones((1, 1), dtype=np.complex128)
        for k, core in enumerate(self.cores):
            if k == idx:
                # Apply op along physical index s of ket core: (b, s', b')
                op_core = np.tensordot(op, core, axes=([1], [1]))  # (s', b, b')
                op_core = np.moveaxis(op_core, 0, 1)               # (b, s', b')
                tmp = np.tensordot(env, np.conj(core), axes=([0], [0]))
                env = np.tensordot(tmp, op_core, axes=([0, 1], [0, 1]))
            else:
                tmp = np.tensordot(env, np.conj(core), axes=([0], [0]))
                env = np.tensordot(tmp, core, axes=([0, 1], [0, 1]))
        return complex(env[0, 0])
