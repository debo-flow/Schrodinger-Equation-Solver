"""
Occupation-Number (Fock) Representation & Symmetry-Adapted Basis Engine (Milestone 38).

Exact Fixed-N Subspace Dimensions for M orthogonal single-particle modes and N particles:
  - Bosons:    D_B = C(M + N - 1, N)     (n_k in {0, 1, ..., N}, sum n_k = N)
  - Fermions:  D_F = C(M, N)             (n_k in {0, 1},         sum n_k = N)

Avoids generating the full basis when D_B or D_F exceeds `MemoryPolicy.max_total_dim`,
and provides exact bidirectional mapping between Fock states |n_0, ..., n_{M-1}>
and first-quantized symmetric/antisymmetric tensors for small systems.
"""

from dataclasses import dataclass
import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, ResourceLimitError
from schrodinger.hilbert.memory import MemoryEstimator, MemoryPolicy
from schrodinger.hilbert.space import HilbertSpace
from .particles import ParticleStatistics
from .permutation import PermutationEngine


@dataclass(frozen=True)
class FockState:
    """Single occupation-number basis ket |n_0, n_1, ..., n_{M-1}>."""
    occupations: Tuple[int, ...]
    statistics: ParticleStatistics

    def __post_init__(self) -> None:
        if len(self.occupations) == 0:
            raise InvalidPhysicalParameterError("FockState requires at least 1 mode.")
        if not (self.statistics.is_symmetric or self.statistics.is_antisymmetric):
            raise InvalidPhysicalParameterError("FockState requires bosonic/symmetric or fermionic/antisymmetric statistics.")
        for mode, n_k in enumerate(self.occupations):
            if isinstance(n_k, bool) or not isinstance(n_k, int) or n_k < 0:
                raise InvalidPhysicalParameterError(f"Mode {mode} occupation must be an integer >= 0. Got: {n_k!r}.")
            if self.statistics.is_antisymmetric and n_k > 1:
                raise InvalidPhysicalParameterError(
                    f"Pauli exclusion violation at mode {mode}: fermionic occupation n_{mode}={n_k} > 1."
                )

    @property
    def num_modes(self) -> int:
        return len(self.occupations)

    @property
    def num_particles(self) -> int:
        return int(sum(self.occupations))

    @property
    def occupied_modes(self) -> Tuple[int, ...]:
        """Ordered list of modes repeated by occupation count (strictly increasing for fermions)."""
        out: List[int] = []
        for mode, n_k in enumerate(self.occupations):
            out.extend([mode] * n_k)
        return tuple(out)

    @property
    def label(self) -> str:
        return "|" + ",".join(str(x) for x in self.occupations) + ">"

    @classmethod
    def vacuum(cls, num_modes: int, statistics: ParticleStatistics) -> "FockState":
        return cls(tuple(0 for _ in range(int(num_modes))), statistics=statistics)

    def to_first_quantized_tensor(self, space: Optional[HilbertSpace] = None) -> np.ndarray:
        """
        Converts |n_0, ..., n_{M-1}> into its exact normalized first-quantized
        symmetric (bosonic) or antisymmetric (fermionic) tensor state vector of length M^N.
        """
        n = self.num_particles
        m = self.num_modes
        if n == 0:
            return np.array([1.0 + 0.0j], dtype=np.complex128)
        hs = space if space is not None else HilbertSpace.from_dims([m] * n)
        hs.check_state_memory("FockState.to_first_quantized_tensor()")

        modes = self.occupied_modes
        out = np.zeros(hs.total_dim, dtype=np.complex128)
        if self.statistics.is_antisymmetric:
            norm = 1.0 / math.sqrt(float(math.factorial(n)))
            for perm in PermutationEngine.iter_symmetric_group(n):
                flat = 0
                for k in range(n):
                    flat = flat * m + modes[perm(k)]
                out[flat] = float(perm.sign) * norm
            return out

        # Bosonic: distinct multiset permutations with exact weight 1 / sqrt(N! / prod(n_k!))
        num_distinct = math.factorial(n)
        for n_k in self.occupations:
            num_distinct //= math.factorial(n_k)
        amp = 1.0 / math.sqrt(float(num_distinct))
        seen = set()
        for p_modes in itertools.permutations(modes):
            if p_modes in seen:
                continue
            seen.add(p_modes)
            flat = 0
            for idx_v in p_modes:
                flat = flat * m + idx_v
            out[flat] = amp
        return out


class OccupationBasis:
    """
    Symmetry-adapted occupation-number basis for N identical particles in M modes
    (or multi-sector Fock space across N in [n_min, n_max]).
    """

    def __init__(
        self,
        num_modes: int,
        num_particles: int,
        statistics: ParticleStatistics,
        policy: Optional[MemoryPolicy] = None,
        max_occ_per_mode: Optional[int] = None
    ):
        if isinstance(num_modes, bool) or not isinstance(num_modes, int) or num_modes < 1:
            raise InvalidPhysicalParameterError(f"num_modes must be an integer >= 1. Got: {num_modes!r}.")
        if isinstance(num_particles, bool) or not isinstance(num_particles, int) or num_particles < 0:
            raise InvalidPhysicalParameterError(f"num_particles must be an integer >= 0. Got: {num_particles!r}.")
        if not (statistics.is_symmetric or statistics.is_antisymmetric):
            raise InvalidPhysicalParameterError("OccupationBasis requires bosonic or fermionic statistics.")
        if statistics.is_antisymmetric and num_particles > num_modes:
            raise InvalidPhysicalParameterError(
                f"Fermionic Pauli exclusion: num_particles={num_particles} > num_modes={num_modes}."
            )

        self.num_modes: int = num_modes
        self.num_particles: int = num_particles
        self.statistics: ParticleStatistics = statistics
        self.policy: MemoryPolicy = policy if policy is not None else MemoryPolicy()
        self.max_occ_per_mode: int = (
            1 if statistics.is_antisymmetric
            else (num_particles if max_occ_per_mode is None else int(max_occ_per_mode))
        )

        # Compute exact dimension BEFORE enumerating basis states
        self.dim: int = self.compute_dimension(num_modes, num_particles, statistics, max_occ_per_mode)
        if self.dim > self.policy.max_total_dim:
            raise ResourceLimitError(
                f"OccupationBasis({statistics.value}, M={num_modes}, N={num_particles}) dimension "
                f"{self.dim:,} exceeds max_total_dim={self.policy.max_total_dim:,}."
            )
        MemoryEstimator.check_state_allocation([self.dim], policy=self.policy, context="OccupationBasis")

        states = self._generate_states()
        self.states: Tuple[FockState, ...] = tuple(states)
        self._lookup: Dict[Tuple[int, ...], int] = {st.occupations: idx for idx, st in enumerate(self.states)}

    @staticmethod
    def compute_dimension(
        num_modes: int,
        num_particles: int,
        statistics: ParticleStatistics,
        max_occ_per_mode: Optional[int] = None
    ) -> int:
        """Exact analytical dimension: D_B = C(M+N-1, N) (unconstrained bosons), D_F = C(M, N) (fermions)."""
        m, n = int(num_modes), int(num_particles)
        if statistics.is_antisymmetric:
            return 0 if n > m else math.comb(m, n)
        if max_occ_per_mode is None or max_occ_per_mode >= n:
            return math.comb(m + n - 1, n)
        # Inclusion-exclusion for capped bosonic occupancy n_k <= cap
        cap = int(max_occ_per_mode)
        total = 0
        for j in range(m + 1):
            rem = n - j * (cap + 1)
            if rem < 0:
                break
            term = math.comb(m, j) * math.comb(m + rem - 1, rem)
            total += (-term if j % 2 == 1 else term)
        return total

    def _generate_states(self) -> List[FockState]:
        m, n = self.num_modes, self.num_particles
        if self.statistics.is_antisymmetric:
            out: List[FockState] = []
            for comb in itertools.combinations(range(m), n):
                occ = [0] * m
                for mode in comb:
                    occ[mode] = 1
                out.append(FockState(tuple(occ), self.statistics))
            return out

        out_b: List[FockState] = []
        cap = self.max_occ_per_mode

        def _gen(mode_idx: int, remaining: int, prefix: List[int]) -> None:
            if mode_idx == m - 1:
                if 0 <= remaining <= cap:
                    out_b.append(FockState(tuple(prefix + [remaining]), self.statistics))
                return
            hi = min(remaining, cap)
            for occ_val in range(hi, -1, -1):
                prefix.append(occ_val)
                _gen(mode_idx + 1, remaining - occ_val, prefix)
                prefix.pop()

        _gen(0, n, [])
        return out_b

    def index_of(self, state_or_occ: object) -> int:
        key = state_or_occ.occupations if isinstance(state_or_occ, FockState) else tuple(int(x) for x in state_or_occ)
        if key not in self._lookup:
            raise InvalidPhysicalParameterError(f"Occupation state {key} not present in this OccupationBasis.")
        return self._lookup[key]

    def basis_vector(self, state_or_occ: object) -> np.ndarray:
        idx = self.index_of(state_or_occ)
        vec = np.zeros(self.dim, dtype=np.complex128)
        vec[idx] = 1.0 + 0.0j
        return vec

    def to_hilbert_space(self) -> HilbertSpace:
        return HilbertSpace.atomic(
            self.dim,
            name=f"Fock({self.statistics.value},M={self.num_modes},N={self.num_particles})",
            basis_labels=tuple(st.label for st in self.states),
            space_kind="fock_subspace",
            policy=self.policy
        )
