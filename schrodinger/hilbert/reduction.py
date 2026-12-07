"""
Subsystem Reduction & Generalized Partial Trace Engine (Milestone 37).

Extends Milestone 18 & Milestone 36 reduced density matrix infrastructure to
general `HilbertSpace` objects with:
  - Subsystem selection (`keep_subsystems`) OR removal (`trace_out_subsystems`)
  - Composite subsystem grouping & arbitrary subsystem reordering
  - Pure-state direct tensor contraction M @ M^dagger (avoids forming full D x D rho)
  - Mixed-state multi-axis partial trace
  - Strict validation of Tr(rho) == 1, Hermiticity, positive semidefiniteness,
    and reduced subsystem dimensions.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from .indexing import BasisIndexer
from .memory import MemoryEstimator
from .space import HilbertSpace


@dataclass(frozen=True)
class SubsystemReductionResult:
    """Validated reduced density matrix and subsystem metadata."""
    reduced_space: HilbertSpace
    kept_indices: Tuple[int, ...]
    traced_out_indices: Tuple[int, ...]
    density_matrix: np.ndarray
    eigenvalues: np.ndarray
    trace: float
    hermiticity_error: float
    min_eigenvalue: float
    is_valid: bool
    purity: float
    von_neumann_entropy_nats: float
    von_neumann_entropy_bits: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reduced_space": self.reduced_space.name,
            "reduced_dims": self.reduced_space.dims,
            "kept_indices": self.kept_indices,
            "traced_out_indices": self.traced_out_indices,
            "trace": self.trace,
            "hermiticity_error": self.hermiticity_error,
            "min_eigenvalue": self.min_eigenvalue,
            "is_valid": self.is_valid,
            "purity": self.purity,
            "von_neumann_entropy_nats": self.von_neumann_entropy_nats,
            "von_neumann_entropy_bits": self.von_neumann_entropy_bits
        }


class SubsystemReductionEngine:
    """Pure and mixed subsystem partial trace, grouping, and reordering."""

    @staticmethod
    def _resolve_keep_and_trace(
        space: HilbertSpace,
        keep: Optional[Sequence[Union[int, str]]] = None,
        trace_out: Optional[Sequence[Union[int, str]]] = None
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        if (keep is None) == (trace_out is None):
            raise InvalidPhysicalParameterError("Specify exactly one of `keep` or `trace_out`.")
        if keep is not None:
            kept = space.subsystem_indices(keep)
            if len(kept) == 0:
                raise InvalidPhysicalParameterError("`keep` must select at least one subsystem.")
            traced = tuple(i for i in range(space.num_subsystems) if i not in kept)
        else:
            traced = space.subsystem_indices(trace_out)
            kept = tuple(i for i in range(space.num_subsystems) if i not in traced)
            if len(kept) == 0:
                raise InvalidPhysicalParameterError("Cannot trace out all subsystems; at least one must remain.")
        return kept, traced

    @staticmethod
    def _finalize(
        rho_red: np.ndarray,
        space: HilbertSpace,
        kept: Tuple[int, ...],
        traced: Tuple[int, ...],
        tol: float = 1e-10
    ) -> SubsystemReductionResult:
        mat = np.asarray(rho_red, dtype=np.complex128)
        red_space = space.subspace(kept)
        if mat.shape != (red_space.total_dim, red_space.total_dim):
            raise InvalidPhysicalParameterError(
                f"Reduced density matrix shape {mat.shape} != ({red_space.total_dim}, {red_space.total_dim})."
            )

        tr = float(np.real(np.trace(mat)))
        herm_err = float(np.max(np.abs(mat - mat.conj().T)))
        herm_sym = 0.5 * (mat + mat.conj().T)
        evals = np.linalg.eigvalsh(herm_sym)
        min_ev = float(np.min(evals))
        is_valid = (abs(tr - 1.0) <= tol) and (herm_err <= tol) and (min_ev >= -tol)

        pos = evals[evals > 1e-15]
        purity = float(np.sum(evals * evals))
        s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0
        s_bits = float(s_nats / math.log(2.0))

        return SubsystemReductionResult(
            reduced_space=red_space,
            kept_indices=kept,
            traced_out_indices=traced,
            density_matrix=mat,
            eigenvalues=np.sort(evals)[::-1],
            trace=tr,
            hermiticity_error=herm_err,
            min_eigenvalue=min_ev,
            is_valid=is_valid,
            purity=purity,
            von_neumann_entropy_nats=s_nats,
            von_neumann_entropy_bits=s_bits
        )

    @classmethod
    def reduce_pure_state(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        keep: Optional[Sequence[Union[int, str]]] = None,
        trace_out: Optional[Sequence[Union[int, str]]] = None,
        tol: float = 1e-10
    ) -> SubsystemReductionResult:
        """
        Computes rho_keep = Tr_{trace_out}(|Psi><Psi|) directly via reshaped
        amplitude contraction M @ M^dagger (no full D x D density matrix created).
        Preserves the exact ordering requested in `keep`.
        """
        psi = space.validate_state_vector(state_vec, label="pure state")
        nrm = float(np.linalg.norm(psi))
        if abs(nrm - 1.0) > 1e-8:
            raise NormalizationError(f"Pure state must be normalized before partial trace (norm={nrm:.6g}).")

        kept, traced = cls._resolve_keep_and_trace(space, keep=keep, trace_out=trace_out)
        dim_keep = int(np.prod([space.dims[i] for i in kept]))
        dim_trace = int(np.prod([space.dims[i] for i in traced])) if traced else 1

        MemoryEstimator.check_dense_matrix_allocation(
            dim_keep, dim_keep, policy=space.policy, context="reduced density matrix allocation"
        )

        psi_t = BasisIndexer(space).reshape_state_to_tensor(psi, copy=False)
        mat = np.transpose(psi_t, list(kept) + list(traced)).reshape(dim_keep, dim_trace)
        rho_keep = mat @ mat.conj().T
        return cls._finalize(rho_keep, space, kept, traced, tol=tol)

    @classmethod
    def reduce_density_matrix(
        cls,
        rho_total: np.ndarray,
        space: HilbertSpace,
        keep: Optional[Sequence[Union[int, str]]] = None,
        trace_out: Optional[Sequence[Union[int, str]]] = None,
        tol: float = 1e-10
    ) -> SubsystemReductionResult:
        """Computes general partial trace Tr_{trace_out}(rho_total) for pure or mixed density matrices."""
        rho = np.asarray(rho_total, dtype=np.complex128)
        space.validate_operator_shape(rho, label="rho_total")
        if abs(float(np.real(np.trace(rho))) - 1.0) > 1e-7:
            raise NormalizationError(f"Input density matrix must have unit trace; got Tr={np.real(np.trace(rho)):.6g}.")

        kept, traced = cls._resolve_keep_and_trace(space, keep=keep, trace_out=trace_out)
        n = space.num_subsystems
        dims = space.dims
        current = rho.reshape(dims + dims)
        n_cur = n
        for ax in sorted(traced, reverse=True):
            current = np.trace(current, axis1=ax, axis2=ax + n_cur)
            n_cur -= 1

        # Reorder remaining axes to match exact user ordering in `kept`
        rem_sorted = sorted(kept)
        perm_pos = [rem_sorted.index(k) for k in kept]
        k_len = len(kept)
        current = np.transpose(current, perm_pos + [p + k_len for p in perm_pos])
        dim_keep = int(np.prod([dims[i] for i in kept]))
        rho_keep = np.ascontiguousarray(current).reshape(dim_keep, dim_keep)
        return cls._finalize(rho_keep, space, kept, traced, tol=tol)

    @classmethod
    def reduce(
        cls,
        state_or_rho: np.ndarray,
        space: HilbertSpace,
        keep: Optional[Sequence[Union[int, str]]] = None,
        trace_out: Optional[Sequence[Union[int, str]]] = None,
        tol: float = 1e-10
    ) -> SubsystemReductionResult:
        """Unified dispatcher accepting either a pure state vector (1D or rank-N) or density matrix (D x D)."""
        arr = np.asarray(state_or_rho, dtype=np.complex128)
        if arr.ndim == 2 and arr.shape == (space.total_dim, space.total_dim):
            return cls.reduce_density_matrix(arr, space, keep=keep, trace_out=trace_out, tol=tol)
        return cls.reduce_pure_state(arr, space, keep=keep, trace_out=trace_out, tol=tol)
