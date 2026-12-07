"""
Slater Determinant (Fermionic) & Bosonic Permanent Foundations (Milestone 38).

1. Slater Determinant (`SlaterDeterminant`):
     |Psi_F> = (1 / sqrt(N! * det(G))) * sum_{pi in S_N} sign(pi) |phi_{pi(0)}> (x) ... (x) |phi_{pi(N-1)}>
   - Supports both orthonormal orbitals (G = I, det(G) = 1) and general linearly
     independent non-orthogonal orbitals (exact Gram normalization sqrt(det(G))).
   - Explicitly rejects linearly dependent or identical orbitals (Pauli exclusion).
   - Evaluates exact determinant overlaps <Phi | Psi> = det(<phi_i | psi_j>) / sqrt(det G_phi * det G_psi)
     in O(N^3) WITHOUT ever expanding into the M^N full tensor space!
   - Evaluates wavefunctions at coordinates (i_0, ..., i_{N-1}) via det[phi_a(i_b)] / sqrt(N! det G).

2. Bosonic Permanent (`ryser_permanent`, `BosonicPermanent`):
     per(M) = sum_{pi in S_N} prod_{i=0}^{N-1} M[i, pi(i)]
   - Uses Ryser's exact O(n * 2^n) inclusion-exclusion algorithm (NEVER a determinant).
   - Enforces strict practical dimension cap (`DEFAULT_MAX_PERMANENT_DIM = 16`) because
     permanent computation is #P-hard.
   - Evaluates exact bosonic permanent overlaps <Phi_B | Psi_B> = per(S) / sqrt(per(G_phi) * per(G_psi))
     and validates directly against explicitly symmetrized states for small systems.
"""

import math
from typing import List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import (
    InvalidPhysicalParameterError,
    NormalizationError,
    ResourceLimitError
)
from schrodinger.hilbert.memory import MemoryEstimator
from schrodinger.hilbert.space import HilbertSpace
from .particles import ParticleStatistics
from .permutation import PermutationEngine


DEFAULT_MAX_PERMANENT_DIM: int = 16


def ryser_permanent(matrix: np.ndarray, max_dim: int = DEFAULT_MAX_PERMANENT_DIM) -> complex:
    """
    Exact permanent of an n x n complex matrix via Ryser's O(n * 2^n) formula:
        per(M) = (-1)^n * sum_{emptyset != S subset {0..n-1}} (-1)^|S| * prod_i (sum_{j in S} M[i, j]).
    Uses Gray-code subset traversal so each step updates row sums in O(n) time.
    """
    m = np.asarray(matrix, dtype=np.complex128)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise InvalidPhysicalParameterError(f"ryser_permanent requires a square 2D matrix; got shape {m.shape}.")
    n = m.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    if n == 1:
        return complex(m[0, 0])
    if n > max_dim:
        raise ResourceLimitError(
            f"Refusing exact permanent computation for {n}x{n} matrix (exceeds max_dim={max_dim}; "
            "permanent is #P-hard with O(n * 2^n) Ryser complexity)."
        )

    row_sums = np.zeros(n, dtype=np.complex128)
    total = 0.0 + 0.0j
    prev_gray = 0
    subset_size = 0

    for step in range(1, 1 << n):
        gray = step ^ (step >> 1)
        diff_bit = gray ^ prev_gray
        col = int(diff_bit.bit_length() - 1)
        if gray & diff_bit:
            row_sums += m[:, col]
            subset_size += 1
        else:
            row_sums -= m[:, col]
            subset_size -= 1
        prev_gray = gray

        prod = complex(np.prod(row_sums))
        if subset_size % 2 == 1:
            total -= prod
        else:
            total += prod

    return (-total) if (n % 2 == 1) else total


class SlaterDeterminant:
    """
    Fermionic N-particle Slater determinant state represented compactly by its
    N single-particle orbital vectors (shape N x d), supporting orthogonal and
    non-orthogonal linearly independent orbitals.
    """

    def __init__(
        self,
        orbitals: Sequence[np.ndarray],
        linear_dep_tol: float = 1e-11
    ):
        if len(orbitals) == 0:
            raise InvalidPhysicalParameterError("SlaterDeterminant requires at least 1 orbital.")
        rows: List[np.ndarray] = []
        d_ref: Optional[int] = None
        for idx, orb in enumerate(orbitals):
            v = np.asarray(orb, dtype=np.complex128).ravel()
            if v.size == 0 or not np.all(np.isfinite(v)):
                raise InvalidPhysicalParameterError(f"Orbital {idx} is empty or contains non-finite values.")
            if d_ref is None:
                d_ref = v.size
            elif v.size != d_ref:
                raise InvalidPhysicalParameterError(f"Orbital {idx} has dim {v.size} != {d_ref}.")
            nrm = float(np.linalg.norm(v))
            if nrm <= 1e-15:
                raise NormalizationError(f"Orbital {idx} has zero norm; Slater determinant vanishes.")
            rows.append(v / nrm)

        self.num_particles: int = len(rows)
        self.single_particle_dim: int = int(d_ref)
        if self.num_particles > self.single_particle_dim:
            raise NormalizationError(
                f"Pauli exclusion: {self.num_particles} fermionic orbitals cannot be linearly independent "
                f"in a {self.single_particle_dim}-dimensional single-particle space."
            )

        self.orbital_matrix: np.ndarray = np.vstack(rows)  # shape (N, d)
        # Overlap (Gram) matrix G_ij = <phi_i | phi_j>
        self.gram_matrix: np.ndarray = np.conj(self.orbital_matrix) @ self.orbital_matrix.T
        gram_herm = 0.5 * (self.gram_matrix + self.gram_matrix.conj().T)
        evals = np.linalg.eigvalsh(gram_herm)
        self.min_gram_eigenvalue: float = float(np.min(evals))
        self.gram_determinant: float = float(np.real(np.prod(evals)))

        if self.min_gram_eigenvalue <= linear_dep_tol or self.gram_determinant <= linear_dep_tol:
            raise NormalizationError(
                f"Linearly dependent or duplicate orbitals detected in SlaterDeterminant "
                f"(min Gram eigenvalue={self.min_gram_eigenvalue:.3e}, det(G)={self.gram_determinant:.3e}): "
                "antisymmetric state vanishes identically (Pauli exclusion)."
            )

        self.orthogonality_error: float = float(np.max(np.abs(self.gram_matrix - np.eye(self.num_particles))))
        self.is_orthogonal_orbitals: bool = self.orthogonality_error <= 1e-10
        self._norm_factor: float = 1.0 / math.sqrt(float(math.factorial(self.num_particles)) * self.gram_determinant)

    def amplitude_at(self, basis_indices: Sequence[int]) -> complex:
        """
        Evaluates exact antisymmetric tensor amplitude <i_0, ..., i_{N-1} | Psi_F>
        in O(N^3) via det[phi_a(i_b)] / sqrt(N! * det(G)).
        """
        if len(basis_indices) != self.num_particles:
            raise InvalidPhysicalParameterError(f"Expected {self.num_particles} basis indices, got {len(basis_indices)}.")
        idxs = [int(i) for i in basis_indices]
        if len(set(idxs)) != self.num_particles:
            # Two identical columns => determinant is identically 0
            return 0.0 + 0.0j
        sub = self.orbital_matrix[:, idxs]  # shape (N, N): sub[a, b] = phi_a(i_b)
        return complex(self._norm_factor * np.linalg.det(sub))

    def inner_product(self, other: "SlaterDeterminant") -> complex:
        """
        Exact O(N^3) overlap <self | other> = det(<phi_i | psi_j>) / sqrt(det(G_phi) * det(G_psi))
        valid for both orthogonal and non-orthogonal orbitals.
        """
        if self.num_particles != other.num_particles or self.single_particle_dim != other.single_particle_dim:
            raise InvalidPhysicalParameterError("SlaterDeterminants must have matching (N, d).")
        s_mat = np.conj(self.orbital_matrix) @ other.orbital_matrix.T
        denom = math.sqrt(self.gram_determinant * other.gram_determinant)
        return complex(np.linalg.det(s_mat) / denom)

    def to_antisymmetric_tensor(self, space: Optional[HilbertSpace] = None) -> np.ndarray:
        """
        Expands Slater determinant into an explicit flat antisymmetric state vector
        of length d^N (guarded by `MemoryPolicy` for small systems).
        """
        hs = space if space is not None else HilbertSpace.from_dims([self.single_particle_dim] * self.num_particles)
        hs.check_state_memory("SlaterDeterminant.to_antisymmetric_tensor()")
        if hs.num_subsystems != self.num_particles or any(dim != self.single_particle_dim for dim in hs.dims):
            raise InvalidPhysicalParameterError("Provided HilbertSpace incompatible with SlaterDeterminant.")

        out = np.zeros(hs.total_dim, dtype=np.complex128)
        n = self.num_particles
        d = self.single_particle_dim
        # Only strictly distinct multi-index tuples can be nonzero; compute determinant once per sorted combination
        import itertools
        from .permutation import Permutation

        for comb in itertools.combinations(range(d), n):
            base_amp = self.amplitude_at(comb)
            if abs(base_amp) <= 1e-16:
                continue
            for perm in PermutationEngine.iter_symmetric_group(n):
                multi = tuple(comb[perm(k)] for k in range(n))
                flat = 0
                for idx_v in multi:
                    flat = flat * d + idx_v
                out[flat] = float(perm.sign) * base_amp
        return out


class BosonicPermanent:
    """
    Bosonic N-particle permanent state represented compactly by N single-particle
    orbitals (duplicates allowed!), normalized via exact Ryser permanent per(G).
    """

    def __init__(
        self,
        orbitals: Sequence[np.ndarray],
        max_permanent_dim: int = DEFAULT_MAX_PERMANENT_DIM
    ):
        if len(orbitals) == 0:
            raise InvalidPhysicalParameterError("BosonicPermanent requires at least 1 orbital.")
        rows: List[np.ndarray] = []
        d_ref: Optional[int] = None
        for idx, orb in enumerate(orbitals):
            v = np.asarray(orb, dtype=np.complex128).ravel()
            if v.size == 0 or not np.all(np.isfinite(v)):
                raise InvalidPhysicalParameterError(f"Orbital {idx} is empty or contains non-finite values.")
            if d_ref is None:
                d_ref = v.size
            elif v.size != d_ref:
                raise InvalidPhysicalParameterError(f"Orbital {idx} has dim {v.size} != {d_ref}.")
            nrm = float(np.linalg.norm(v))
            if nrm <= 1e-15:
                raise NormalizationError(f"Orbital {idx} has zero norm.")
            rows.append(v / nrm)

        self.num_particles: int = len(rows)
        self.single_particle_dim: int = int(d_ref)
        self.max_permanent_dim: int = int(max_permanent_dim)
        self.orbital_matrix: np.ndarray = np.vstack(rows)
        self.gram_matrix: np.ndarray = np.conj(self.orbital_matrix) @ self.orbital_matrix.T
        per_g = ryser_permanent(self.gram_matrix, max_dim=self.max_permanent_dim)
        self.gram_permanent: float = float(np.real(per_g))
        if self.gram_permanent <= 1e-15:
            raise NormalizationError("Bosonic Gram permanent is non-positive; cannot normalize state.")
        self._norm_factor: float = 1.0 / math.sqrt(float(math.factorial(self.num_particles)) * self.gram_permanent)

    def amplitude_at(self, basis_indices: Sequence[int]) -> complex:
        """Evaluates <i_0, ..., i_{N-1} | Psi_B> = per[phi_a(i_b)] / sqrt(N! * per(G))."""
        if len(basis_indices) != self.num_particles:
            raise InvalidPhysicalParameterError(f"Expected {self.num_particles} basis indices, got {len(basis_indices)}.")
        idxs = [int(i) for i in basis_indices]
        sub = self.orbital_matrix[:, idxs]
        return complex(self._norm_factor * ryser_permanent(sub, max_dim=self.max_permanent_dim))

    def inner_product(self, other: "BosonicPermanent") -> complex:
        """Exact bosonic overlap <self | other> = per(<phi_i | psi_j>) / sqrt(per(G_phi) * per(G_psi))."""
        if self.num_particles != other.num_particles or self.single_particle_dim != other.single_particle_dim:
            raise InvalidPhysicalParameterError("BosonicPermanents must have matching (N, d).")
        s_mat = np.conj(self.orbital_matrix) @ other.orbital_matrix.T
        per_s = ryser_permanent(s_mat, max_dim=min(self.max_permanent_dim, other.max_permanent_dim))
        return complex(per_s / math.sqrt(self.gram_permanent * other.gram_permanent))

    def to_symmetric_tensor(self, space: Optional[HilbertSpace] = None) -> np.ndarray:
        """Expands permanent state into an explicit flat symmetric vector of length d^N (memory-guarded)."""
        hs = space if space is not None else HilbertSpace.from_dims([self.single_particle_dim] * self.num_particles)
        hs.check_state_memory("BosonicPermanent.to_symmetric_tensor()")
        out = np.zeros(hs.total_dim, dtype=np.complex128)
        d = self.single_particle_dim
        n = self.num_particles
        import itertools
        for comb in itertools.combinations_with_replacement(range(d), n):
            amp = self.amplitude_at(comb)
            if abs(amp) <= 1e-16:
                continue
            # Assign identical symmetric amplitude to all distinct permutations of `comb`
            seen = set()
            for p_multi in itertools.permutations(comb):
                if p_multi in seen:
                    continue
                seen.add(p_multi)
                flat = 0
                for idx_v in p_multi:
                    flat = flat * d + idx_v
                out[flat] = amp
        return out
