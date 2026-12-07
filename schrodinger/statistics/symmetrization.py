"""
Bosonic Symmetrization & Fermionic Antisymmetrization Projectors (Milestone 38).

Implements:
  - Bosonic projector:       S = (1 / N!) * sum_{pi in S_N} P_pi
  - Fermionic projector:     A = (1 / N!) * sum_{pi in S_N} sign(pi) P_pi
  - Direct N-particle symmetric / antisymmetric state construction from single-
    particle orbitals (with occupation-aware distinct-permutation deduplication
    for bosons so duplicate orbitals avoid redundant factorial work)
  - Strict Pauli exclusion detection: if A|Psi> == 0 (e.g., two fermions in
    identical or linearly dependent orbitals), NEVER silently normalizes a zero
    vector; raises `NormalizationError` or returns an explicit vanished report.
"""

from dataclasses import dataclass
import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import (
    InvalidPhysicalParameterError,
    NormalizationError,
    ResourceLimitError
)
from schrodinger.hilbert.products import TensorProductEngine
from schrodinger.hilbert.space import HilbertSpace
from .particles import ParticleStatistics
from .permutation import Permutation, PermutationEngine


@dataclass(frozen=True)
class SymmetrizationResult:
    """Result of bosonic symmetrization or fermionic antisymmetrization."""
    statistics: ParticleStatistics
    state: Optional[np.ndarray]          # Normalized state vector, or None if vanished
    projected_norm: float                # ||S|Psi>||_2 or ||A|Psi>||_2 before renormalization
    vanished: bool                       # True when Pauli exclusion / symmetry kills the state
    exchange_residual: float
    note: str


class SymmetrizationEngine:
    """N-particle bosonic symmetrization and fermionic antisymmetrization utilities."""

    @staticmethod
    def _validate_orbitals(
        space: HilbertSpace,
        orbitals: Sequence[np.ndarray]
    ) -> List[np.ndarray]:
        n = space.num_subsystems
        if len(orbitals) != n:
            raise InvalidPhysicalParameterError(f"Expected {n} single-particle orbitals, got {len(orbitals)}.")
        d = space.dims[0]
        if any(dim != d for dim in space.dims):
            raise InvalidPhysicalParameterError("All identical-particle subsystems must have equal dimension.")
        out: List[np.ndarray] = []
        for idx, orb in enumerate(orbitals):
            v = np.asarray(orb, dtype=np.complex128).ravel()
            if v.size != d or not np.all(np.isfinite(v)):
                raise InvalidPhysicalParameterError(f"Orbital {idx} must be finite of length {d}.")
            nrm = float(np.linalg.norm(v))
            if nrm <= 1e-15:
                raise InvalidPhysicalParameterError(f"Orbital {idx} has zero norm.")
            out.append(v / nrm)
        return out

    @classmethod
    def project_state(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        statistics: ParticleStatistics,
        zero_tol: float = 1e-12,
        raise_on_vanish: bool = True,
        max_factorial_n: int = PermutationEngine.DEFAULT_MAX_FACTORIAL_N
    ) -> SymmetrizationResult:
        """
        Applies exact bosonic projector S = (1/N!) sum P_pi or fermionic projector
        A = (1/N!) sum sign(pi) P_pi to an arbitrary N-particle state vector.
        """
        psi = space.validate_state_vector(state_vec, label="state_vec")
        n = space.num_subsystems
        if not (statistics.is_symmetric or statistics.is_antisymmetric):
            raise InvalidPhysicalParameterError("statistics must be bosonic/symmetric or fermionic/antisymmetric.")

        acc = np.zeros(space.total_dim, dtype=np.complex128)
        for perm in PermutationEngine.iter_symmetric_group(n, max_n=max_factorial_n):
            p_psi = PermutationEngine.apply_to_state(psi, space, perm)
            if statistics.is_antisymmetric:
                acc += float(perm.sign) * p_psi
            else:
                acc += p_psi
        acc /= float(math.factorial(n))

        proj_norm = float(np.linalg.norm(acc))
        if proj_norm <= zero_tol:
            msg = (
                "Antisymmetrized fermionic projection vanished identically (Pauli exclusion / "
                "zero projection onto antisymmetric subspace)."
                if statistics.is_antisymmetric
                else "Symmetrized projection vanished identically (state orthogonal to symmetric subspace)."
            )
            if raise_on_vanish:
                raise NormalizationError(msg)
            return SymmetrizationResult(
                statistics=statistics,
                state=None,
                projected_norm=proj_norm,
                vanished=True,
                exchange_residual=0.0,
                note=msg
            )

        normed = acc / proj_norm
        rep = PermutationEngine.validate_exchange_symmetry(normed, space, expected=statistics)
        res = rep.fermionic_max_residual if statistics.is_antisymmetric else rep.bosonic_max_residual
        return SymmetrizationResult(
            statistics=statistics,
            state=normed,
            projected_norm=proj_norm,
            vanished=False,
            exchange_residual=res,
            note=f"Successfully projected onto {statistics.value} subspace (||P_sym|Psi>||={proj_norm:.5g})."
        )

    @classmethod
    def symmetrize_orbitals(
        cls,
        orbitals: Sequence[np.ndarray],
        space: HilbertSpace,
        max_distinct_terms: int = 40320
    ) -> SymmetrizationResult:
        """
        Constructs normalized N-boson symmetric state from single-particle orbitals.
        Uses occupation-aware deduplication when identical orbitals are repeated,
        avoiding redundant N! terms (e.g., all-identical |a,a,...,a> builds in 1 term).
        """
        orbs = cls._validate_orbitals(space, orbitals)
        n = len(orbs)
        space.check_state_memory("bosonic symmetrized state")

        # Group numerically identical orbitals to avoid duplicate permutation work
        unique_orbs: List[np.ndarray] = []
        orb_keys: List[int] = []
        counts: List[int] = []
        for v in orbs:
            matched = -1
            for u_idx, u in enumerate(unique_orbs):
                if np.linalg.norm(v - u) <= 1e-13:
                    matched = u_idx
                    break
            if matched >= 0:
                orb_keys.append(matched)
                counts[matched] += 1
            else:
                orb_keys.append(len(unique_orbs))
                unique_orbs.append(v)
                counts.append(1)

        # Multinomial number of distinct permutations: N! / prod(n_k!)
        num_distinct = math.factorial(n)
        for c in counts:
            num_distinct //= math.factorial(c)
        if num_distinct > max_distinct_terms:
            raise ResourceLimitError(
                f"Symmetrizing {n} orbitals produces {num_distinct:,} distinct permutations "
                f"(exceeds max_distinct_terms={max_distinct_terms:,}). Use OccupationBasis / FockState instead."
            )

        # Generate distinct multiset permutations cleanly via recursive backtracking
        acc = np.zeros(space.total_dim, dtype=np.complex128)
        rem_counts = list(counts)
        current: List[int] = []

        def _backtrack() -> None:
            nonlocal acc
            if len(current) == n:
                acc += TensorProductEngine.vector_kron(*(unique_orbs[k] for k in current), policy=space.policy)
                return
            for k in range(len(unique_orbs)):
                if rem_counts[k] > 0:
                    rem_counts[k] -= 1
                    current.append(k)
                    _backtrack()
                    current.pop()
                    rem_counts[k] += 1

        _backtrack()
        raw_norm = float(np.linalg.norm(acc))
        if raw_norm <= 1e-14:
            raise NormalizationError("Bosonic symmetrized orbital state unexpectedly vanished.")
        normed = acc / raw_norm
        rep = PermutationEngine.validate_exchange_symmetry(normed, space, expected=ParticleStatistics.BOSONIC)
        return SymmetrizationResult(
            statistics=ParticleStatistics.BOSONIC,
            state=normed,
            projected_norm=raw_norm / math.sqrt(float(num_distinct)),
            vanished=False,
            exchange_residual=rep.bosonic_max_residual,
            note=f"Constructed normalized N={n} bosonic state from {num_distinct} distinct multiset permutations."
        )

    @classmethod
    def antisymmetrize_orbitals(
        cls,
        orbitals: Sequence[np.ndarray],
        space: HilbertSpace,
        zero_tol: float = 1e-12,
        raise_on_pauli: bool = True,
        max_factorial_n: int = PermutationEngine.DEFAULT_MAX_FACTORIAL_N
    ) -> SymmetrizationResult:
        """
        Constructs normalized N-fermion antisymmetric state from single-particle orbitals.
        Explicitly checks orbital Gram matrix rank for Pauli exclusion / linear
        dependence BEFORE constructing tensor sums.
        """
        orbs = cls._validate_orbitals(space, orbitals)
        n = len(orbs)
        # Gram matrix G_ij = <phi_i | phi_j> detects identical or linearly dependent orbitals in O(N^2 d)
        gram = np.zeros((n, n), dtype=np.complex128)
        for i in range(n):
            for j in range(n):
                gram[i, j] = np.vdot(orbs[i], orbs[j])
        gram_evals = np.linalg.eigvalsh(0.5 * (gram + gram.conj().T))
        det_gram = float(np.real(np.linalg.det(gram)))

        if float(np.min(gram_evals)) <= zero_tol or det_gram <= zero_tol:
            msg = (
                f"Pauli exclusion / linear dependence detected: orbital Gram matrix is singular "
                f"(min_eig={float(np.min(gram_evals)):.3e}, det={det_gram:.3e}); antisymmetric state vanishes."
            )
            if raise_on_pauli:
                raise NormalizationError(msg)
            return SymmetrizationResult(
                statistics=ParticleStatistics.FERMIONIC,
                state=None,
                projected_norm=0.0,
                vanished=True,
                exchange_residual=0.0,
                note=msg
            )

        prod_state = TensorProductEngine.vector_kron(*orbs, policy=space.policy)
        return cls.project_state(
            prod_state,
            space,
            statistics=ParticleStatistics.FERMIONIC,
            zero_tol=zero_tol,
            raise_on_vanish=raise_on_pauli,
            max_factorial_n=max_factorial_n
        )
