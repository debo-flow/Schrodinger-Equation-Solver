"""
Unified Fock Space Architecture: `FockSpace`, `BosonicFockSpace`, `FermionicFockSpace` (Milestone 39).

Mathematical Structure:
    F = F_{N_1} (+) F_{N_2} (+) ... (+) F_{N_k}    subset    (+) _{N=0}^{infty} F_N

Explicitly distinguishes:
  - Fixed-particle-number Hilbert space F_N (`is_fixed_particle_number == True`)
  - Variable-particle-number / multi-sector Fock space (`is_fixed_particle_number == False`)

Provides exact DP combinatorial dimension estimation (supporting global AND
per-mode occupancy caps and mode restrictions) plus lazy iterative basis
generation (`iter_sector_occupations`, `iter_occupations`) so large Fock spaces
can be queried and manipulated sparsely without ever materializing all basis states.
"""

from dataclasses import dataclass
import itertools
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from schrodinger.exceptions import InvalidPhysicalParameterError, ResourceLimitError
from schrodinger.hilbert.memory import MemoryEstimator, MemoryPolicy
from schrodinger.hilbert.space import HilbertSpace
from schrodinger.statistics.occupation import FockState, OccupationBasis
from schrodinger.statistics.particles import ParticleStatistics
from .modes import (
    CANONICAL_FOCK_ORDER,
    ModeSpec,
    bitstring_to_occupation,
    occupation_to_bitstring
)


@dataclass(frozen=True)
class FockMemoryEstimate:
    """Pre-allocation dimension & memory footprint estimate for a `FockSpace`."""
    statistics: ParticleStatistics
    num_modes: int
    particle_sectors: Tuple[int, ...]
    sector_dimensions: Dict[int, int]
    total_dim: int
    dense_state_bytes: int
    dense_allowed: bool
    basis_enumeration_allowed: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statistics": self.statistics.value,
            "num_modes": self.num_modes,
            "particle_sectors": self.particle_sectors,
            "sector_dimensions": dict(self.sector_dimensions),
            "total_dim": self.total_dim,
            "dense_state_mib": self.dense_state_bytes / (1024.0 ** 2),
            "dense_allowed": self.dense_allowed,
            "basis_enumeration_allowed": self.basis_enumeration_allowed
        }


def _count_bounded_compositions(caps: Sequence[int], total_n: int) -> int:
    """
    Exact dynamic-programming count of integer tuples (n_0, ..., n_{M-1})
    satisfying 0 <= n_k <= caps[k] and sum(n_k) == total_n.
    Uses exact O(1) binomial closed forms whenever caps are unconstrained.
    """
    n = int(total_n)
    m = len(caps)
    if n < 0:
        return 0
    if n == 0:
        return 1
    if m == 0:
        return 0
    if sum(caps) < n:
        return 0

    # Fast exact closed forms for common unconstrained cases
    if all(c >= n for c in caps):
        return math.comb(m + n - 1, n)
    if all(c in (0, 1) for c in caps):
        active = sum(1 for c in caps if c == 1)
        return 0 if n > active else math.comb(active, n)

    dp = [0] * (n + 1)
    dp[0] = 1
    for cap in caps:
        if cap == 0:
            continue
        nxt = [0] * (n + 1)
        window = 0
        for s in range(n + 1):
            window += dp[s]
            if s - cap - 1 >= 0:
                window -= dp[s - cap - 1]
            nxt[s] = window
        dp = nxt
    return dp[n]


class FockSpace:
    """
    Unified Fock space F = (+) _{N in sectors} F_N over M single-particle modes.
    Supports lazy combinatorial basis iteration, exact sector dimension queries,
    cached basis-index lookup (built only on demand and guarded by `MemoryPolicy`),
    and clean integration with Milestone 37 & 38 abstractions.
    """

    def __init__(
        self,
        num_modes: int,
        statistics: ParticleStatistics,
        particle_sectors: Optional[Sequence[int]] = None,
        num_particles: Optional[int] = None,
        min_particles: Optional[int] = None,
        max_particles: Optional[int] = None,
        max_occ_per_mode: Optional[int] = None,
        modes: Optional[Sequence[ModeSpec]] = None,
        allowed_modes: Optional[Sequence[int]] = None,
        policy: Optional[MemoryPolicy] = None,
        name: Optional[str] = None
    ):
        if isinstance(num_modes, bool) or not isinstance(num_modes, int) or num_modes < 1:
            raise InvalidPhysicalParameterError(f"num_modes must be an integer >= 1. Got: {num_modes!r}.")
        if not (statistics.is_symmetric or statistics.is_antisymmetric):
            raise InvalidPhysicalParameterError("FockSpace requires bosonic/symmetric or fermionic/antisymmetric statistics.")

        self.num_modes: int = num_modes
        self.statistics: ParticleStatistics = statistics
        self.policy: MemoryPolicy = policy if policy is not None else MemoryPolicy()

        # Resolve mode metadata
        if modes is not None:
            if len(modes) != num_modes:
                raise InvalidPhysicalParameterError(f"len(modes)={len(modes)} != num_modes={num_modes}.")
            seen_ids = set()
            mode_list: List[ModeSpec] = []
            for ms in modes:
                if not isinstance(ms, ModeSpec):
                    raise InvalidPhysicalParameterError("All entries in `modes` must be ModeSpec instances.")
                if ms.mode_id in seen_ids:
                    raise InvalidPhysicalParameterError(f"Duplicate mode_id '{ms.mode_id}'.")
                seen_ids.add(ms.mode_id)
                mode_list.append(ms)
            self.modes: Tuple[ModeSpec, ...] = tuple(mode_list)
        else:
            self.modes = tuple(ModeSpec(mode_id=f"m{k}") for k in range(num_modes))

        # Resolve particle sectors
        if num_particles is not None:
            if particle_sectors is not None or min_particles is not None or max_particles is not None:
                raise InvalidPhysicalParameterError(
                    "Specify either `num_particles`, `particle_sectors`, or `(min_particles, max_particles)`."
                )
            if isinstance(num_particles, bool) or not isinstance(num_particles, int) or num_particles < 0:
                raise InvalidPhysicalParameterError(f"num_particles must be an integer >= 0. Got: {num_particles!r}.")
            resolved_sectors = (num_particles,)
        elif particle_sectors is not None:
            if len(particle_sectors) == 0:
                raise InvalidPhysicalParameterError("particle_sectors must be non-empty.")
            sec_set = set()
            for n_val in particle_sectors:
                if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val < 0:
                    raise InvalidPhysicalParameterError(f"Invalid particle number {n_val!r} in particle_sectors.")
                sec_set.add(n_val)
            resolved_sectors = tuple(sorted(sec_set))
        else:
            n_lo = 0 if min_particles is None else int(min_particles)
            if statistics.is_antisymmetric:
                n_hi = num_modes if max_particles is None else int(max_particles)
            else:
                if max_particles is None:
                    raise InvalidPhysicalParameterError(
                        "Variable-N bosonic Fock space is infinite-dimensional; specify `max_particles` or `particle_sectors`."
                    )
                n_hi = int(max_particles)
            if n_lo < 0 or n_hi < n_lo:
                raise InvalidPhysicalParameterError(f"Require 0 <= min_particles <= max_particles. Got [{n_lo}, {n_hi}].")
            resolved_sectors = tuple(range(n_lo, n_hi + 1))

        self.particle_sectors: Tuple[int, ...] = resolved_sectors
        self.max_particles: int = self.particle_sectors[-1]
        self.min_particles: int = self.particle_sectors[0]

        # Resolve per-mode occupancy caps (incorporating statistics, global cap, ModeSpec cap, and allowed_modes)
        allowed_set = set(range(num_modes)) if allowed_modes is None else set(int(i) for i in allowed_modes)
        if any(i < 0 or i >= num_modes for i in allowed_set):
            raise InvalidPhysicalParameterError(f"allowed_modes contains out-of-range indices for M={num_modes}.")

        caps: List[int] = []
        for idx, mspec in enumerate(self.modes):
            if idx not in allowed_set:
                caps.append(0)
                continue
            cap = 1 if statistics.is_antisymmetric else self.max_particles
            if max_occ_per_mode is not None:
                if isinstance(max_occ_per_mode, bool) or not isinstance(max_occ_per_mode, int) or max_occ_per_mode < 0:
                    raise InvalidPhysicalParameterError(f"Invalid max_occ_per_mode: {max_occ_per_mode!r}.")
                cap = min(cap, max_occ_per_mode)
            if mspec.max_occupation is not None:
                cap = min(cap, mspec.max_occupation)
            caps.append(cap)
        self.mode_caps: Tuple[int, ...] = tuple(caps)
        self.max_occ_per_mode: int = max(self.mode_caps) if self.mode_caps else 0

        # Exact sector dimensions computed without enumerating basis states
        sec_dims: Dict[int, int] = {}
        for n_val in self.particle_sectors:
            d_n = _count_bounded_compositions(self.mode_caps, n_val)
            sec_dims[n_val] = d_n
        self.sector_dimensions: Dict[int, int] = sec_dims
        self.total_dim: int = int(sum(sec_dims.values()))

        if self.total_dim == 0:
            raise InvalidPhysicalParameterError(
                f"FockSpace({statistics.value}, M={num_modes}, sectors={self.particle_sectors}, "
                f"caps={self.mode_caps}) has zero valid states (check Pauli exclusion or occupancy caps)."
            )

        self.name: str = name if name is not None else (
            f"FockSpace({statistics.value}, M={num_modes}, "
            f"{'N=' + str(self.particle_sectors[0]) if self.is_fixed_particle_number else 'sectors=' + str(self.particle_sectors)})"
        )
        self.basis_ordering: str = CANONICAL_FOCK_ORDER

        # Lazy caches populated ONLY when full dense indexing is explicitly requested
        self._cached_occupations: Optional[Tuple[Tuple[int, ...], ...]] = None
        self._cached_lookup: Optional[Dict[Tuple[int, ...], int]] = None
        self._sector_offsets: Dict[int, Tuple[int, int]] = {}
        off = 0
        for n_val in self.particle_sectors:
            d_n = self.sector_dimensions[n_val]
            self._sector_offsets[n_val] = (off, off + d_n)
            off += d_n

    # ------------------------------------------------------------------
    # Properties & Compatibility
    # ------------------------------------------------------------------
    @property
    def is_fixed_particle_number(self) -> bool:
        return len(self.particle_sectors) == 1

    @property
    def is_bosonic(self) -> bool:
        return self.statistics.is_symmetric

    @property
    def is_fermionic(self) -> bool:
        return self.statistics.is_antisymmetric

    def mode_index(self, selector: Union[int, str]) -> int:
        if isinstance(selector, str):
            for idx, m in enumerate(self.modes):
                if m.mode_id == selector:
                    return idx
            raise InvalidPhysicalParameterError(f"Unknown mode_id '{selector}' in {self.name}.")
        if isinstance(selector, bool) or not isinstance(selector, (int,)):
            raise InvalidPhysicalParameterError(f"Invalid mode selector: {selector!r}.")
        idx = int(selector)
        if idx < 0 or idx >= self.num_modes:
            raise InvalidPhysicalParameterError(f"Mode index {idx} out of range [0, {self.num_modes - 1}].")
        return idx

    def is_compatible_with(self, other: "FockSpace") -> bool:
        return (
            self.num_modes == other.num_modes
            and self.statistics == other.statistics
            and self.particle_sectors == other.particle_sectors
            and self.mode_caps == other.mode_caps
            and self.basis_ordering == other.basis_ordering
        )

    def sector_dimension(self, num_particles: int) -> int:
        return self.sector_dimensions.get(int(num_particles), 0)

    def sector_slice(self, num_particles: int) -> slice:
        n_val = int(num_particles)
        if n_val not in self._sector_offsets:
            raise InvalidPhysicalParameterError(f"Sector N={n_val} is not included in {self.name}.")
        lo, hi = self._sector_offsets[n_val]
        return slice(lo, hi)

    def estimate_memory(self) -> FockMemoryEstimate:
        dense_b = self.total_dim * 16
        dense_ok = (self.total_dim <= self.policy.max_total_dim) and (dense_b <= self.policy.max_state_bytes)
        return FockMemoryEstimate(
            statistics=self.statistics,
            num_modes=self.num_modes,
            particle_sectors=self.particle_sectors,
            sector_dimensions=dict(self.sector_dimensions),
            total_dim=self.total_dim,
            dense_state_bytes=dense_b,
            dense_allowed=dense_ok,
            basis_enumeration_allowed=dense_ok
        )

    def require_dense_allowed(self, context: str = "dense Fock basis/vector allocation") -> None:
        MemoryEstimator.check_state_allocation([self.total_dim], policy=self.policy, context=context)

    # ------------------------------------------------------------------
    # Validation & Lazy Basis Iteration
    # ------------------------------------------------------------------
    def validate_occupation(self, occupations: Sequence[int]) -> Tuple[int, ...]:
        if len(occupations) != self.num_modes:
            raise InvalidPhysicalParameterError(
                f"Occupation tuple length {len(occupations)} != num_modes {self.num_modes}."
            )
        occ_t: List[int] = []
        tot = 0
        for k, val in enumerate(occupations):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise InvalidPhysicalParameterError(f"Mode {k} occupation must be int >= 0. Got: {val!r}.")
            if self.is_fermionic and val > 1:
                raise InvalidPhysicalParameterError(
                    f"Pauli exclusion violation at mode {k}: fermionic occupation n_{k}={val} > 1."
                )
            if val > self.mode_caps[k]:
                raise InvalidPhysicalParameterError(
                    f"Mode {k} occupation {val} exceeds mode cap {self.mode_caps[k]} in {self.name}."
                )
            occ_t.append(val)
            tot += val
        if tot not in self.sector_dimensions:
            raise InvalidPhysicalParameterError(
                f"Total particle number N={tot} is not in allowed sectors {self.particle_sectors} of {self.name}."
            )
        return tuple(occ_t)

    def iter_sector_occupations(self, num_particles: int) -> Iterator[Tuple[int, ...]]:
        """Lazily yields occupation tuples in canonical reverse-lexicographic order for sector N."""
        n = int(num_particles)
        if n not in self.sector_dimensions or self.sector_dimensions[n] == 0:
            return
        m = self.num_modes
        caps = self.mode_caps

        if self.is_fermionic:
            active_modes = [k for k in range(m) if caps[k] >= 1]
            for comb in itertools.combinations(active_modes, n):
                occ = [0] * m
                for mode in comb:
                    occ[mode] = 1
                yield tuple(occ)
            return

        # Precompute suffix maximum capacities for exact branch pruning
        suffix_cap = [0] * (m + 1)
        for k in range(m - 1, -1, -1):
            suffix_cap[k] = suffix_cap[k + 1] + caps[k]

        prefix: List[int] = []

        def _gen(idx: int, rem: int) -> Iterator[Tuple[int, ...]]:
            if idx == m - 1:
                if 0 <= rem <= caps[idx]:
                    yield tuple(prefix + [rem])
                return
            hi = min(rem, caps[idx])
            lo = max(0, rem - suffix_cap[idx + 1])
            for occ_val in range(hi, lo - 1, -1):
                prefix.append(occ_val)
                yield from _gen(idx + 1, rem - occ_val)
                prefix.pop()

        yield from _gen(0, n)

    def iter_occupations(self) -> Iterator[Tuple[int, ...]]:
        """Lazily yields all valid occupation tuples across all sectors in canonical order."""
        for n_val in self.particle_sectors:
            yield from self.iter_sector_occupations(n_val)

    def iter_fock_states(self) -> Iterator[FockState]:
        """Lazily yields Milestone 38 `FockState` objects in canonical order."""
        for occ in self.iter_occupations():
            yield FockState(occ, self.statistics)

    def _ensure_basis_cache(self) -> None:
        if self._cached_occupations is None:
            self.require_dense_allowed(context=f"enumerating full Fock basis of dim={self.total_dim:,}")
            occs = tuple(self.iter_occupations())
            self._cached_occupations = occs
            self._cached_lookup = {occ: idx for idx, occ in enumerate(occs)}

    def basis_occupations(self) -> Tuple[Tuple[int, ...], ...]:
        self._ensure_basis_cache()
        return self._cached_occupations  # type: ignore[return-value]

    def index_of(self, occ_or_state: Union[Sequence[int], FockState]) -> int:
        occ = self.validate_occupation(occ_or_state.occupations if isinstance(occ_or_state, FockState) else occ_or_state)
        self._ensure_basis_cache()
        return self._cached_lookup[occ]  # type: ignore[index]

    def occupation_at(self, index: int) -> Tuple[int, ...]:
        self._ensure_basis_cache()
        iv = int(index)
        if iv < 0 or iv >= self.total_dim:
            raise InvalidPhysicalParameterError(f"Basis index {iv} out of range [0, {self.total_dim - 1}].")
        return self._cached_occupations[iv]  # type: ignore[index]

    def sector_subspace(self, num_particles: int) -> "FockSpace":
        """Extracts a fixed-N `FockSpace` for a single sector N."""
        n_val = int(num_particles)
        if n_val not in self.sector_dimensions or self.sector_dimensions[n_val] == 0:
            raise InvalidPhysicalParameterError(f"Sector N={n_val} is not valid in {self.name}.")
        cls = BosonicFockSpace if self.is_bosonic else FermionicFockSpace
        return cls(
            num_modes=self.num_modes,
            num_particles=n_val,
            max_occ_per_mode=self.max_occ_per_mode if self.is_bosonic else 1,
            modes=self.modes,
            allowed_modes=[k for k in range(self.num_modes) if self.mode_caps[k] > 0],
            policy=self.policy
        )

    def to_occupation_basis(self) -> OccupationBasis:
        """Converts a fixed-N `FockSpace` with uniform caps into Milestone 38's `OccupationBasis`."""
        if not self.is_fixed_particle_number:
            raise InvalidPhysicalParameterError(
                "Milestone 38 `OccupationBasis` represents a single fixed-N sector; use `sector_subspace(N)` first."
            )
        return OccupationBasis(
            num_modes=self.num_modes,
            num_particles=self.particle_sectors[0],
            statistics=self.statistics,
            policy=self.policy,
            max_occ_per_mode=self.max_occ_per_mode
        )

    def to_hilbert_space(self) -> HilbertSpace:
        self._ensure_basis_cache()
        labels = tuple("|" + ",".join(str(x) for x in occ) + ">" for occ in self.basis_occupations())
        return HilbertSpace.atomic(
            self.total_dim,
            name=self.name,
            basis_labels=labels,
            space_kind="fock_space",
            metadata={"statistics": self.statistics.value, "sectors": self.particle_sectors},
            policy=self.policy
        )

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "num_modes": self.num_modes,
            "statistics": self.statistics.value,
            "particle_sectors": list(self.particle_sectors),
            "mode_caps": list(self.mode_caps),
            "modes": [m.to_dict() for m in self.modes],
            "basis_ordering": self.basis_ordering,
            "total_dim": self.total_dim
        }

    @classmethod
    def from_metadata_dict(cls, data: Dict[str, Any], policy: Optional[MemoryPolicy] = None) -> "FockSpace":
        stats = ParticleStatistics(str(data["statistics"]))
        modes = [ModeSpec.from_dict(m) for m in data["modes"]]
        caps = [int(c) for c in data["mode_caps"]]
        # Encode per-mode caps back onto ModeSpec if needed
        resolved_modes = [
            ModeSpec(
                mode_id=m.mode_id,
                energy=m.energy,
                spin_label=m.spin_label,
                max_occupation=caps[i],
                metadata=m.metadata
            )
            for i, m in enumerate(modes)
        ]
        target_cls = BosonicFockSpace if stats.is_symmetric else FermionicFockSpace
        return target_cls(
            num_modes=int(data["num_modes"]),
            particle_sectors=[int(n) for n in data["particle_sectors"]],
            modes=resolved_modes,
            policy=policy,
            name=str(data.get("name", "")) or None
        )


class BosonicFockSpace(FockSpace):
    """Dedicated bosonic Fock space with D_B(M, N) = C(M + N - 1, N) (or bounded per-mode caps)."""

    def __init__(
        self,
        num_modes: int,
        num_particles: Optional[int] = None,
        particle_sectors: Optional[Sequence[int]] = None,
        min_particles: Optional[int] = None,
        max_particles: Optional[int] = None,
        max_occ_per_mode: Optional[int] = None,
        modes: Optional[Sequence[ModeSpec]] = None,
        allowed_modes: Optional[Sequence[int]] = None,
        policy: Optional[MemoryPolicy] = None,
        name: Optional[str] = None
    ):
        super().__init__(
            num_modes=num_modes,
            statistics=ParticleStatistics.BOSONIC,
            particle_sectors=particle_sectors,
            num_particles=num_particles,
            min_particles=min_particles,
            max_particles=max_particles,
            max_occ_per_mode=max_occ_per_mode,
            modes=modes,
            allowed_modes=allowed_modes,
            policy=policy,
            name=name
        )


class FermionicFockSpace(FockSpace):
    """
    Dedicated fermionic Fock space with D_F(M, N) = C(M, N), strict Pauli exclusion
    (n_k in {0, 1}), and compact integer bitstring basis helpers.
    """

    def __init__(
        self,
        num_modes: int,
        num_particles: Optional[int] = None,
        particle_sectors: Optional[Sequence[int]] = None,
        min_particles: Optional[int] = None,
        max_particles: Optional[int] = None,
        max_occ_per_mode: Optional[int] = None,
        modes: Optional[Sequence[ModeSpec]] = None,
        allowed_modes: Optional[Sequence[int]] = None,
        policy: Optional[MemoryPolicy] = None,
        name: Optional[str] = None
    ):
        if max_occ_per_mode is not None and int(max_occ_per_mode) > 1:
            raise InvalidPhysicalParameterError(
                f"FermionicFockSpace enforces Pauli exclusion (max_occ_per_mode <= 1); got {max_occ_per_mode}."
            )
        super().__init__(
            num_modes=num_modes,
            statistics=ParticleStatistics.FERMIONIC,
            particle_sectors=particle_sectors,
            num_particles=num_particles,
            min_particles=min_particles,
            max_particles=max_particles,
            max_occ_per_mode=1 if max_occ_per_mode is None else int(max_occ_per_mode),
            modes=modes,
            allowed_modes=allowed_modes,
            policy=policy,
            name=name
        )

    def iter_sector_bitstrings(self, num_particles: int) -> Iterator[int]:
        """Lazily yields integer bitstrings for sector N in canonical order."""
        for occ in self.iter_sector_occupations(num_particles):
            yield occupation_to_bitstring(occ)

    def iter_bitstrings(self) -> Iterator[int]:
        """Lazily yields integer bitstrings across all sectors in canonical order."""
        for n_val in self.particle_sectors:
            yield from self.iter_sector_bitstrings(n_val)

    def validate_bitstring(self, bitstring: int) -> Tuple[int, ...]:
        occ = bitstring_to_occupation(bitstring, self.num_modes)
        return self.validate_occupation(occ)
