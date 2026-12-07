"""
Particle Exchange, Permutations & Symmetrization Foundation (Milestone 36).

Provides the mathematical foundation for identical-particle exchange symmetry:
  - Arbitrary N-particle permutation operations on states (tensor transpose)
    and sparse permutation operators P_pi on H_total
  - Pairwise exchange operator P_{ij}
  - Properly normalized two-particle symmetric and antisymmetric states:
        |Psi_+> = (|a>|b> + |b>|a>) / sqrt(2 * (1 + |<a|b>|^2))
        |Psi_-> = (|a>|b> - |b>|a>) / sqrt(2 * (1 - |<a|b>|^2))
    correctly handling both identical states (Pauli exclusion raises for |Psi_->,
    |Psi_+> reduces to |a>|a>) and non-orthogonal single-particle states.
  - Validation of symmetric (bosonic) and antisymmetric (fermionic) state properties.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Sequence, Tuple
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError
from .operators import MultiParticleOperator
from .particles import MultiParticleHilbertSpace
from .states import MultiParticleState


class ExchangeSymmetryType(str, Enum):
    SYMMETRIC = "symmetric"
    ANTISYMMETRIC = "antisymmetric"
    MIXED_OR_ASYMMETRIC = "mixed_or_asymmetric"


@dataclass(frozen=True)
class ExchangeSymmetryReport:
    """Symmetry classification under pairwise particle exchange P_{ij}."""
    particle_i: int
    particle_j: int
    symmetry_type: ExchangeSymmetryType
    symmetric_error: float       # ||P_ij |Psi> - |Psi>||
    antisymmetric_error: float   # ||P_ij |Psi> + |Psi>||
    exchange_expectation: float  # <Psi | P_ij | Psi> in [-1, +1]


class ParticleExchangeEngine:
    """Permutation operators, exchange operations, and two-particle symmetrization."""

    @staticmethod
    def _validate_permutation(hilbert_space: MultiParticleHilbertSpace, permutation: Sequence[int]) -> Tuple[int, ...]:
        n = hilbert_space.num_particles
        perm = tuple(int(i) for i in permutation)
        if len(perm) != n or sorted(perm) != list(range(n)):
            raise InvalidPhysicalParameterError(
                f"permutation must be a rearrangement of 0..{n - 1}. Got: {permutation}."
            )
        for new_pos, old_pos in enumerate(perm):
            if hilbert_space.dims[new_pos] != hilbert_space.dims[old_pos]:
                raise InvalidPhysicalParameterError(
                    f"Cannot permute particles with different Hilbert dimensions: "
                    f"dim[{old_pos}]={hilbert_space.dims[old_pos]} != dim[{new_pos}]={hilbert_space.dims[new_pos]}."
                )
        return perm

    @classmethod
    def permute_state(cls, state: MultiParticleState, permutation: Sequence[int]) -> MultiParticleState:
        """Applies particle permutation directly via tensor axis transpose (no matrix allocation)."""
        perm = cls._validate_permutation(state.hilbert_space, permutation)
        # P_pi |i_0, i_1, ...> places old particle perm[k] at slot k
        transposed = np.transpose(state.as_tensor(), perm).reshape(-1)
        return MultiParticleState(
            state.hilbert_space,
            transposed,
            normalize=False,
            label=f"P_{perm}({state.label})"
        )

    @classmethod
    def swap_particles(cls, state: MultiParticleState, particle_i: Any, particle_j: Any) -> MultiParticleState:
        """Applies pairwise exchange P_{ij} |Psi>."""
        hs = state.hilbert_space
        i = hs.particle_index(particle_i)
        j = hs.particle_index(particle_j)
        perm = list(range(hs.num_particles))
        perm[i], perm[j] = perm[j], perm[i]
        return cls.permute_state(state, perm)

    @classmethod
    def permutation_operator(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        permutation: Sequence[int]
    ) -> MultiParticleOperator:
        """Constructs sparse unitary permutation matrix P_pi on H_total."""
        perm = cls._validate_permutation(hilbert_space, permutation)
        d = hilbert_space.total_dim
        flat_in = np.arange(d, dtype=np.int64)
        multi_in = np.unravel_index(flat_in, hilbert_space.dims)
        multi_out = tuple(multi_in[p] for p in perm)
        flat_out = np.ravel_multi_index(multi_out, hilbert_space.dims)
        data = np.ones(d, dtype=np.complex128)
        mat = sparse.csr_matrix((data, (flat_out, flat_in)), shape=(d, d), dtype=np.complex128)
        return MultiParticleOperator(hilbert_space, matrix=mat, name=f"P_{perm}")

    @classmethod
    def exchange_operator(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        particle_i: Any,
        particle_j: Any
    ) -> MultiParticleOperator:
        """Constructs sparse Hermitian-unitary pairwise exchange operator P_{ij}."""
        i = hilbert_space.particle_index(particle_i)
        j = hilbert_space.particle_index(particle_j)
        perm = list(range(hilbert_space.num_particles))
        perm[i], perm[j] = perm[j], perm[i]
        op = cls.permutation_operator(hilbert_space, perm)
        op.name = f"P_{i},{j}"
        return op

    @classmethod
    def two_particle_symmetrized(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        state_a: np.ndarray,
        state_b: np.ndarray,
        symmetric: bool = True
    ) -> MultiParticleState:
        """
        Constructs properly normalized two-particle symmetric (+1) or antisymmetric (-1) state:
            |Psi_+> = (|a>|b> + |b>|a>) / sqrt(2 * (1 + |<a|b>|^2))
            |Psi_-> = (|a>|b> - |b>|a>) / sqrt(2 * (1 - |<a|b>|^2))
        Handles identical and non-orthogonal single-particle states accurately; raises
        InvalidPhysicalParameterError if antisymmetrizing identical (collinear) states.
        """
        if hilbert_space.num_particles != 2 or hilbert_space.dims[0] != hilbert_space.dims[1]:
            raise InvalidPhysicalParameterError(
                "Two-particle symmetrization requires a 2-particle space with equal single-particle dimensions."
            )
        d = hilbert_space.dims[0]
        va = np.asarray(state_a, dtype=np.complex128).ravel()
        vb = np.asarray(state_b, dtype=np.complex128).ravel()
        if va.size != d or vb.size != d:
            raise InvalidPhysicalParameterError(f"Single-particle vectors must have length {d}.")
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        if na <= 1e-15 or nb <= 1e-15:
            raise InvalidPhysicalParameterError("Single-particle states must have nonzero norm.")
        va = va / na
        vb = vb / nb

        overlap_sq = float(abs(np.vdot(va, vb)) ** 2)
        if symmetric:
            raw = np.kron(va, vb) + np.kron(vb, va)
            norm_exact = math.sqrt(2.0 * (1.0 + overlap_sq))
            return MultiParticleState(
                hilbert_space, raw / norm_exact, normalize=False, label="|Psi_+>", known_product=(overlap_sq > 1.0 - 1e-12)
            )

        if 1.0 - overlap_sq <= 1e-12:
            raise InvalidPhysicalParameterError(
                "Antisymmetric state vanishes identically for collinear single-particle states |a> = e^{i phi}|b> "
                "(Pauli exclusion principle)."
            )
        raw = np.kron(va, vb) - np.kron(vb, va)
        norm_exact = math.sqrt(2.0 * (1.0 - overlap_sq))
        return MultiParticleState(
            hilbert_space, raw / norm_exact, normalize=False, label="|Psi_->", known_product=False
        )

    @classmethod
    def classify_exchange_symmetry(
        cls,
        state: MultiParticleState,
        particle_i: Any = 0,
        particle_j: Any = 1,
        tol: float = 1e-8
    ) -> ExchangeSymmetryReport:
        """Checks whether |Psi> is symmetric, antisymmetric, or neither under exchange P_{ij}."""
        hs = state.hilbert_space
        i = hs.particle_index(particle_i)
        j = hs.particle_index(particle_j)
        swapped = cls.swap_particles(state, i, j)
        sym_err = float(np.linalg.norm(swapped.amplitudes - state.amplitudes))
        anti_err = float(np.linalg.norm(swapped.amplitudes + state.amplitudes))
        exp_p = float(np.real(state.inner_product(swapped)))

        if sym_err <= tol:
            kind = ExchangeSymmetryType.SYMMETRIC
        elif anti_err <= tol:
            kind = ExchangeSymmetryType.ANTISYMMETRIC
        else:
            kind = ExchangeSymmetryType.MIXED_OR_ASYMMETRIC

        return ExchangeSymmetryReport(
            particle_i=i,
            particle_j=j,
            symmetry_type=kind,
            symmetric_error=sym_err,
            antisymmetric_error=anti_err,
            exchange_expectation=exp_p
        )
