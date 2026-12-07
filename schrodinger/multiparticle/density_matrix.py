"""
Multi-Particle Density Matrix & Partial Trace Engine (Milestone 36).

Integrates with Milestone 18's Quantum Information density-matrix conventions
while generalizing partial trace to arbitrary N-particle composite systems:
  - Pure states |Psi> -> rho_A = Tr_{complement}(|Psi><Psi|) computed directly
    from the reshaped amplitude tensor WITHOUT ever forming the full D x D
    composite density matrix (huge memory savings!)
  - Mixed composite density matrices rho -> arbitrary subsystem partial trace
  - Validates trace preservation Tr(rho) == 1, Hermiticity, positive
    semidefiniteness, purity Tr(rho^2), linear entropy, and von Neumann entropy.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from .particles import MultiParticleHilbertSpace
from .states import MultiParticleState


@dataclass(frozen=True)
class ReducedDensityMatrixReport:
    """Validated reduced density matrix and quantum information diagnostics."""
    kept_particles: Tuple[int, ...]
    kept_particle_ids: Tuple[str, ...]
    traced_out_particles: Tuple[int, ...]
    subsystem_dims: Tuple[int, ...]
    matrix: np.ndarray
    trace: float
    hermiticity_error: float
    min_eigenvalue: float
    is_valid_density_matrix: bool
    purity: float
    linear_entropy: float
    von_neumann_entropy_nats: float
    von_neumann_entropy_bits: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kept_particles": self.kept_particle_ids,
            "dim": int(self.matrix.shape[0]),
            "trace": self.trace,
            "hermiticity_error": self.hermiticity_error,
            "min_eigenvalue": self.min_eigenvalue,
            "is_valid": self.is_valid_density_matrix,
            "purity": self.purity,
            "linear_entropy": self.linear_entropy,
            "von_neumann_entropy_nats": self.von_neumann_entropy_nats,
            "von_neumann_entropy_bits": self.von_neumann_entropy_bits
        }


class MultiParticleDensityMatrix:
    """Composite and reduced density matrix operations for N-particle Hilbert spaces."""

    @staticmethod
    def validate_and_report(
        rho: np.ndarray,
        kept_indices: Tuple[int, ...],
        hilbert_space: MultiParticleHilbertSpace,
        tol: float = 1e-10
    ) -> ReducedDensityMatrixReport:
        mat = np.asarray(rho, dtype=np.complex128)
        tr = float(np.real(np.trace(mat)))
        herm_err = float(np.max(np.abs(mat - mat.conj().T)))
        herm_sym = 0.5 * (mat + mat.conj().T)
        evals = np.linalg.eigvalsh(herm_sym)
        min_ev = float(np.min(evals))
        valid = (abs(tr - 1.0) <= tol) and (herm_err <= tol) and (min_ev >= -tol)

        pos_ev = evals[evals > 1e-15]
        purity = float(np.sum(evals * evals))
        lin_ent = float(max(0.0, 1.0 - purity))
        s_nats = float(-np.sum(pos_ev * np.log(pos_ev))) if pos_ev.size > 0 else 0.0
        s_bits = float(s_nats / math.log(2.0))

        traced = tuple(i for i in range(hilbert_space.num_particles) if i not in kept_indices)
        kept_ids = tuple(hilbert_space.particles[i].particle_id for i in kept_indices)
        sub_dims = tuple(hilbert_space.dims[i] for i in kept_indices)

        return ReducedDensityMatrixReport(
            kept_particles=kept_indices,
            kept_particle_ids=kept_ids,
            traced_out_particles=traced,
            subsystem_dims=sub_dims,
            matrix=mat,
            trace=tr,
            hermiticity_error=herm_err,
            min_eigenvalue=min_ev,
            is_valid_density_matrix=valid,
            purity=purity,
            linear_entropy=lin_ent,
            von_neumann_entropy_nats=s_nats,
            von_neumann_entropy_bits=s_bits
        )

    @classmethod
    def from_pure_state(cls, state: MultiParticleState) -> np.ndarray:
        """Builds full composite density matrix |Psi><Psi| (guarded by dense memory limit)."""
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError("Pure state must be normalized before forming density matrix.")
        state.hilbert_space.require_dense_allowed(context="full composite density matrix |Psi><Psi|")
        return np.outer(state.amplitudes, np.conj(state.amplitudes))

    @classmethod
    def partial_trace_pure(
        cls,
        state: MultiParticleState,
        keep_particles: Sequence[Any]
    ) -> ReducedDensityMatrixReport:
        """
        Computes reduced density matrix rho_A = Tr_{complement}(|Psi><Psi|) directly
        from |Psi> via tensor contraction M @ M^dagger without forming the full D x D matrix.
        """
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError("State must be normalized before computing partial trace.")
        hs = state.hilbert_space
        kept = tuple(hs.particle_index(p) for p in keep_particles)
        if len(kept) == 0 or len(set(kept)) != len(kept):
            raise InvalidPhysicalParameterError("keep_particles must be a non-empty sequence of distinct particles.")
        traced = [i for i in range(hs.num_particles) if i not in kept]

        dim_keep = int(np.prod([hs.dims[i] for i in kept]))
        dim_trace = int(np.prod([hs.dims[i] for i in traced])) if traced else 1

        if dim_keep > hs.max_dense_dim:
            raise InvalidPhysicalParameterError(
                f"Kept subsystem dimension {dim_keep} exceeds max_dense_dim={hs.max_dense_dim}."
            )

        psi_t = np.transpose(state.as_tensor(), list(kept) + traced)
        mat = psi_t.reshape(dim_keep, dim_trace)
        rho_keep = mat @ mat.conj().T
        return cls.validate_and_report(rho_keep, kept, hs)

    @classmethod
    def partial_trace_mixed(
        cls,
        rho_total: np.ndarray,
        hilbert_space: MultiParticleHilbertSpace,
        keep_particles: Sequence[Any]
    ) -> ReducedDensityMatrixReport:
        """
        Computes partial trace Tr_{complement}(rho_total) for a general mixed composite
        density matrix over arbitrary N-particle subsystem choices.
        """
        d = hilbert_space.total_dim
        rho = np.asarray(rho_total, dtype=np.complex128)
        if rho.shape != (d, d):
            raise InvalidPhysicalParameterError(f"rho_total shape {rho.shape} != ({d}, {d}).")

        kept = tuple(hilbert_space.particle_index(p) for p in keep_particles)
        if len(kept) == 0 or len(set(kept)) != len(kept):
            raise InvalidPhysicalParameterError("keep_particles must be a non-empty sequence of distinct particles.")
        traced = [i for i in range(hilbert_space.num_particles) if i not in kept]

        n = hilbert_space.num_particles
        dims = hilbert_space.dims
        rho_t = rho.reshape(dims + dims)

        # Trace out each excluded particle axis pair (ax, ax + n) iteratively from highest index down
        current = rho_t
        n_cur = n
        for ax in sorted(traced, reverse=True):
            current = np.trace(current, axis1=ax, axis2=ax + n_cur)
            n_cur -= 1

        # Reorder remaining axes to match user-requested `kept` ordering
        remaining_sorted = sorted(kept)
        perm_pos = [remaining_sorted.index(k) for k in kept]
        k_len = len(kept)
        full_perm = perm_pos + [p + k_len for p in perm_pos]
        current = np.transpose(current, full_perm)

        dim_keep = int(np.prod([dims[i] for i in kept]))
        rho_keep = current.reshape(dim_keep, dim_keep)
        return cls.validate_and_report(rho_keep, kept, hilbert_space)

    @classmethod
    def single_particle_rdm(
        cls,
        state_or_rho: Union[MultiParticleState, np.ndarray],
        particle: Any,
        hilbert_space: Optional[MultiParticleHilbertSpace] = None
    ) -> ReducedDensityMatrixReport:
        if isinstance(state_or_rho, MultiParticleState):
            return cls.partial_trace_pure(state_or_rho, [particle])
        if hilbert_space is None:
            raise InvalidPhysicalParameterError("hilbert_space is required when passing a raw mixed density matrix.")
        return cls.partial_trace_mixed(state_or_rho, hilbert_space, [particle])

    @classmethod
    def two_particle_rdm(
        cls,
        state_or_rho: Union[MultiParticleState, np.ndarray],
        particle_a: Any,
        particle_b: Any,
        hilbert_space: Optional[MultiParticleHilbertSpace] = None
    ) -> ReducedDensityMatrixReport:
        if isinstance(state_or_rho, MultiParticleState):
            return cls.partial_trace_pure(state_or_rho, [particle_a, particle_b])
        if hilbert_space is None:
            raise InvalidPhysicalParameterError("hilbert_space is required when passing a raw mixed density matrix.")
        return cls.partial_trace_mixed(state_or_rho, hilbert_space, [particle_a, particle_b])
