"""
Second-Quantization Creation, Annihilation & Number Operators (Milestone 38).

Canonical Mode Ordering Convention (0 < 1 < ... < M - 1):
    |n_0, n_1, ..., n_{M-1}> = (a_0^dagger)^{n_0} ... (a_{M-1}^dagger)^{n_{M-1}} |0>
                               / sqrt(n_0! ... n_{M-1}!)

Matrix Elements on Occupation Basis States:
  - Bosons:
      a_k^dagger |..., n_k, ...> = sqrt(n_k + 1) |..., n_k + 1, ...>
      a_k        |..., n_k, ...> = sqrt(n_k)     |..., n_k - 1, ...>   (0 if n_k == 0)
      [a_i, a_j^dagger] = delta_{ij},   [a_i, a_j] = 0,   [a_i^dagger, a_j^dagger] = 0
  - Fermions (Jordan-Wigner / canonical mode-order sign):
      sgn_k(n) = (-1)^{sum_{j < k} n_j}
      c_k^dagger |..., n_k=0, ...> = sgn_k(n) |..., n_k=1, ...>        (0 if n_k == 1)
      c_k        |..., n_k=1, ...> = sgn_k(n) |..., n_k=0, ...>        (0 if n_k == 0)
      {c_i, c_j^dagger} = delta_{ij},   {c_i, c_j} = 0,   {c_i^dagger, c_j^dagger} = 0

Truncation Note for Bosons:
  Because the full bosonic Fock space is infinite-dimensional, any finite numerical
  representation truncates total particle number at N <= max_particles (or per-mode
  occupancy at n_k <= max_occ_per_mode). On states strictly inside the truncation
  boundary (N <= max_particles - 1 and n_k <= max_occ_per_mode - 1), [a_i, a_j^dagger]
  equals delta_{ij} to machine precision; boundary states where a_i^dagger maps
  outside the truncated basis are handled transparently and documented explicitly.
  For fermions, the full Fock space (N in 0..M, dim = 2^M) is naturally finite with
  zero truncation error.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, ResourceLimitError
from schrodinger.hilbert.memory import MemoryEstimator, MemoryPolicy
from .occupation import FockState, OccupationBasis
from .particles import ParticleStatistics


@dataclass(frozen=True)
class AlgebraValidationReport:
    """Verification residuals for canonical bosonic CCR or fermionic CAR relations."""
    statistics: ParticleStatistics
    num_modes: int
    fock_dim: int
    checked_interior_dim: int
    max_mixed_error: float        # max_{i,j} ||[a_i, a_j^dag] - delta_ij|| or ||{c_i, c_j^dag} - delta_ij||
    max_ann_ann_error: float      # max_{i,j} ||[a_i, a_j]|| or ||{c_i, c_j}||
    max_cre_cre_error: float      # max_{i,j} ||[a_i^dag, a_j^dag]|| or ||{c_i^dag, c_j^dag}||
    passed: bool
    note: str


class SecondQuantizationEngine:
    """
    Constructs multi-sector Fock spaces (N in [0, max_particles]) and sparse CSR
    creation, annihilation, and number operators for bosons or fermions.
    """

    def __init__(
        self,
        num_modes: int,
        statistics: ParticleStatistics,
        max_particles: Optional[int] = None,
        max_occ_per_mode: Optional[int] = None,
        policy: Optional[MemoryPolicy] = None
    ):
        if isinstance(num_modes, bool) or not isinstance(num_modes, int) or num_modes < 1:
            raise InvalidPhysicalParameterError(f"num_modes must be an integer >= 1. Got: {num_modes!r}.")
        if not (statistics.is_symmetric or statistics.is_antisymmetric):
            raise InvalidPhysicalParameterError("SecondQuantizationEngine requires bosonic or fermionic statistics.")

        self.num_modes: int = num_modes
        self.statistics: ParticleStatistics = statistics
        self.policy: MemoryPolicy = policy if policy is not None else MemoryPolicy()

        if statistics.is_antisymmetric:
            self.max_particles: int = num_modes if max_particles is None else min(int(max_particles), num_modes)
            self.max_occ_per_mode: int = 1
        else:
            if max_particles is None:
                raise InvalidPhysicalParameterError(
                    "Bosonic Fock spaces are infinite-dimensional; specify `max_particles` explicitly."
                )
            if isinstance(max_particles, bool) or not isinstance(max_particles, int) or max_particles < 0:
                raise InvalidPhysicalParameterError(f"max_particles must be an integer >= 0. Got: {max_particles!r}.")
            self.max_particles = max_particles
            self.max_occ_per_mode = max_particles if max_occ_per_mode is None else int(max_occ_per_mode)

        # Validate total Fock dimension across N = 0..max_particles BEFORE enumeration
        sector_dims = [
            OccupationBasis.compute_dimension(num_modes, n, statistics, self.max_occ_per_mode)
            for n in range(self.max_particles + 1)
        ]
        total_dim = int(sum(sector_dims))
        if total_dim > self.policy.max_total_dim:
            raise ResourceLimitError(
                f"Multi-sector Fock space dimension {total_dim:,} (M={num_modes}, N<= {self.max_particles}) "
                f"exceeds max_total_dim={self.policy.max_total_dim:,}."
            )
        MemoryEstimator.check_state_allocation([total_dim], policy=self.policy, context="SecondQuantizationEngine")

        all_states: List[FockState] = []
        self._sector_ranges: Dict[int, Tuple[int, int]] = {}
        offset = 0
        for n in range(self.max_particles + 1):
            basis_n = OccupationBasis(
                num_modes=num_modes,
                num_particles=n,
                statistics=statistics,
                policy=self.policy,
                max_occ_per_mode=self.max_occ_per_mode
            )
            all_states.extend(basis_n.states)
            self._sector_ranges[n] = (offset, offset + basis_n.dim)
            offset += basis_n.dim

        self.states: Tuple[FockState, ...] = tuple(all_states)
        self.dim: int = len(self.states)
        self._lookup: Dict[Tuple[int, ...], int] = {st.occupations: idx for idx, st in enumerate(self.states)}

    @staticmethod
    def fermionic_sign(occupations: Sequence[int], mode: int) -> float:
        """Canonical phase (-1)^{sum_{j < mode} n_j} for mode ordering 0 < 1 < ... < M - 1."""
        preceding = sum(int(occupations[j]) for j in range(int(mode)))
        return -1.0 if (preceding % 2 == 1) else 1.0

    def _validate_mode(self, mode: int) -> int:
        if isinstance(mode, bool) or not isinstance(mode, (int, np.integer)):
            raise InvalidPhysicalParameterError(f"mode must be an integer. Got: {mode!r}.")
        mi = int(mode)
        if mi < 0 or mi >= self.num_modes:
            raise InvalidPhysicalParameterError(f"mode {mi} out of range [0, {self.num_modes - 1}].")
        return mi

    def vacuum_state(self) -> np.ndarray:
        """Returns normalized vacuum state vector |0, 0, ..., 0>."""
        vec = np.zeros(self.dim, dtype=np.complex128)
        vec[self._lookup[tuple(0 for _ in range(self.num_modes))]] = 1.0 + 0.0j
        return vec

    def fock_vector(self, occupations: Sequence[int]) -> np.ndarray:
        """Returns canonical Fock basis vector |n_0, ..., n_{M-1}>."""
        key = tuple(int(x) for x in occupations)
        if key not in self._lookup:
            raise InvalidPhysicalParameterError(f"Occupation {key} is outside this Fock space.")
        vec = np.zeros(self.dim, dtype=np.complex128)
        vec[self._lookup[key]] = 1.0 + 0.0j
        return vec

    def apply_creation_to_fock(self, state: FockState, mode: int) -> Tuple[complex, Optional[FockState]]:
        """Single-ket transition a_mode^dagger |state> -> (coeff, next_state or None)."""
        m = self._validate_mode(mode)
        if state.num_modes != self.num_modes:
            raise InvalidPhysicalParameterError("FockState mode count does not match engine.")
        occ = list(state.occupations)
        n_m = occ[m]

        if self.statistics.is_antisymmetric:
            if n_m >= 1:
                return 0.0 + 0.0j, None
            sgn = self.fermionic_sign(occ, m)
            occ[m] = 1
            return complex(sgn), FockState(tuple(occ), self.statistics)

        # Bosonic creation
        if state.num_particles + 1 > self.max_particles or n_m + 1 > self.max_occ_per_mode:
            return 0.0 + 0.0j, None
        coeff = math.sqrt(float(n_m + 1))
        occ[m] = n_m + 1
        return complex(coeff), FockState(tuple(occ), self.statistics)

    def apply_annihilation_to_fock(self, state: FockState, mode: int) -> Tuple[complex, Optional[FockState]]:
        """Single-ket transition a_mode |state> -> (coeff, next_state or None)."""
        m = self._validate_mode(mode)
        if state.num_modes != self.num_modes:
            raise InvalidPhysicalParameterError("FockState mode count does not match engine.")
        occ = list(state.occupations)
        n_m = occ[m]
        if n_m == 0:
            return 0.0 + 0.0j, None

        if self.statistics.is_antisymmetric:
            sgn = self.fermionic_sign(occ, m)
            occ[m] = 0
            return complex(sgn), FockState(tuple(occ), self.statistics)

        coeff = math.sqrt(float(n_m))
        occ[m] = n_m - 1
        return complex(coeff), FockState(tuple(occ), self.statistics)

    def creation_operator(self, mode: int) -> sparse.csr_matrix:
        """Sparse CSR creation operator a_mode^dagger (or c_mode^dagger) on the Fock space."""
        m = self._validate_mode(mode)
        rows: List[int] = []
        cols: List[int] = []
        data: List[complex] = []
        for col_idx, st in enumerate(self.states):
            coeff, nxt = self.apply_creation_to_fock(st, m)
            if nxt is not None and abs(coeff) > 0.0:
                row_idx = self._lookup.get(nxt.occupations)
                if row_idx is not None:
                    rows.append(row_idx)
                    cols.append(col_idx)
                    data.append(coeff)
        return sparse.csr_matrix((data, (rows, cols)), shape=(self.dim, self.dim), dtype=np.complex128)

    def annihilation_operator(self, mode: int) -> sparse.csr_matrix:
        """Sparse CSR annihilation operator a_mode (or c_mode) = (a_mode^dagger)^dagger."""
        return self.creation_operator(mode).conj().T.tocsr()

    def number_operator(self, mode: int) -> sparse.csr_matrix:
        """Sparse diagonal mode number operator n_mode = a_mode^dagger a_mode."""
        m = self._validate_mode(mode)
        diag = np.array([float(st.occupations[m]) for st in self.states], dtype=np.complex128)
        return sparse.diags(diag, format="csr")

    def total_number_operator(self) -> sparse.csr_matrix:
        """Sparse diagonal total particle number operator N_hat = sum_m n_m."""
        diag = np.array([float(st.num_particles) for st in self.states], dtype=np.complex128)
        return sparse.diags(diag, format="csr")

    def validate_canonical_algebra(self, tol: float = 1e-12) -> AlgebraValidationReport:
        """
        Verifies canonical bosonic commutation relations [a_i, a_j^dag] = delta_ij,
        [a_i, a_j] = 0, [a_i^dag, a_j^dag] = 0 (on the untruncated interior subspace
        N <= max_particles - 1 and n_k <= max_occ_per_mode - 1), OR exact fermionic
        anticommutation relations {c_i, c_j^dag} = delta_ij, {c_i, c_j} = 0,
        {c_i^dag, c_j^dag} = 0 across the entire Fock space.
        """
        a_ops = [self.annihilation_operator(m) for m in range(self.num_modes)]
        ad_ops = [self.creation_operator(m) for m in range(self.num_modes)]

        if self.statistics.is_antisymmetric:
            interior_idx = np.arange(self.dim, dtype=np.int64)
            sign_op = +1.0  # Anticommutator A B + B A
        else:
            interior_idx = np.array(
                [
                    idx for idx, st in enumerate(self.states)
                    if st.num_particles < self.max_particles
                    and all(occ < self.max_occ_per_mode for occ in st.occupations)
                ],
                dtype=np.int64
            )
            sign_op = -1.0  # Commutator A B - B A

        if interior_idx.size == 0:
            raise InvalidPhysicalParameterError(
                "Need max_particles >= 1 (and max_occ_per_mode >= 1) to have a non-empty interior subspace for CCR checks."
            )

        proj = sparse.csr_matrix(
            (np.ones(interior_idx.size, dtype=np.complex128), (interior_idx, np.arange(interior_idx.size))),
            shape=(self.dim, interior_idx.size),
            dtype=np.complex128
        )
        # Identity restricted to interior columns
        id_int = proj.copy()

        max_mixed = 0.0
        max_aa = 0.0
        max_adad = 0.0

        def _max_abs_sp(mat: sparse.spmatrix) -> float:
            m_csr = mat.tocsr()
            return float(np.max(np.abs(m_csr.data))) if m_csr.nnz > 0 else 0.0

        for i in range(self.num_modes):
            for j in range(self.num_modes):
                mixed = (a_ops[i] @ ad_ops[j] + sign_op * (ad_ops[j] @ a_ops[i])) @ proj
                if i == j:
                    mixed = mixed - id_int
                max_mixed = max(max_mixed, _max_abs_sp(mixed))

                aa = (a_ops[i] @ a_ops[j] + sign_op * (a_ops[j] @ a_ops[i])) @ proj
                max_aa = max(max_aa, _max_abs_sp(aa))

                adad = (ad_ops[i] @ ad_ops[j] + sign_op * (ad_ops[j] @ ad_ops[i])) @ proj
                max_adad = max(max_adad, _max_abs_sp(adad))

        passed = (max_mixed <= tol) and (max_aa <= tol) and (max_adad <= tol)
        note = (
            "Verified exact fermionic CAR across full 2^M Fock space."
            if self.statistics.is_antisymmetric
            else f"Verified exact bosonic CCR on {interior_idx.size}/{self.dim} interior states (excluding N={self.max_particles} truncation boundary)."
        )
        return AlgebraValidationReport(
            statistics=self.statistics,
            num_modes=self.num_modes,
            fock_dim=self.dim,
            checked_interior_dim=int(interior_idx.size),
            max_mixed_error=max_mixed,
            max_ann_ann_error=max_aa,
            max_cre_cre_error=max_adad,
            passed=passed,
            note=note
        )
