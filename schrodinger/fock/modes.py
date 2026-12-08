"""
Mode Specifications, Canonical Fock Ordering & Bitstring / Occupation Algebra (Milestone 39).

CANONICAL BASIS ORDERING CONVENTION (`ASCENDING_SECTOR_REVLEX_OCCUPATION`):
  1. Modes are canonically ordered 0 < 1 < ... < M - 1:
         |n_0, n_1, ..., n_{M-1}> = (a_0^dag)^{n_0} ... (a_{M-1}^dag)^{n_{M-1}} |0> / sqrt(prod n_k!).
  2. Multi-sector Fock spaces order sectors by ascending particle number N.
  3. Within each fixed-N sector, occupation tuples are ordered in reverse-
     lexicographic order (identical to `itertools.combinations(range(M), N)`
     for fermions and Milestone 38's `OccupationBasis`).
  4. Fermionic bitstrings encode mode k in bit k: n_k = (bitstring >> k) & 1.
     Preceding occupied modes j < k are counted by `popcount(bitstring & ((1 << k) - 1))`.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.statistics.particles import ParticleStatistics


CANONICAL_FOCK_ORDER: str = "ASCENDING_SECTOR_REVLEX_OCCUPATION"


def popcount(value: int) -> int:
    """Python 3.9+ compatible population count (number of set bits in a non-negative integer)."""
    v = int(value)
    if v < 0:
        raise InvalidPhysicalParameterError(f"Bitstring must be non-negative. Got: {v}.")
    if hasattr(int, "bit_count"):
        return v.bit_count()
    return bin(v).count("1")


@dataclass(frozen=True)
class ModeSpec:
    """Metadata descriptor for a single physical single-particle mode in a Fock space."""
    mode_id: str
    energy: Optional[float] = None
    spin_label: Optional[str] = None
    max_occupation: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.mode_id, str) or not self.mode_id.strip():
            raise InvalidPhysicalParameterError("mode_id must be a non-empty string.")
        if self.max_occupation is not None:
            if isinstance(self.max_occupation, bool) or not isinstance(self.max_occupation, int) or self.max_occupation < 0:
                raise InvalidPhysicalParameterError(
                    f"max_occupation must be an integer >= 0 or None. Got: {self.max_occupation!r}."
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode_id": self.mode_id,
            "energy": self.energy,
            "spin_label": self.spin_label,
            "max_occupation": self.max_occupation,
            "metadata": dict(self.metadata)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModeSpec":
        return cls(
            mode_id=str(data["mode_id"]),
            energy=None if data.get("energy") is None else float(data["energy"]),
            spin_label=None if data.get("spin_label") is None else str(data["spin_label"]),
            max_occupation=None if data.get("max_occupation") is None else int(data["max_occupation"]),
            metadata=dict(data.get("metadata", {}))
        )


def occupation_to_bitstring(occupations: Sequence[int]) -> int:
    """Encodes a fermionic occupation tuple (n_0, ..., n_{M-1}) with n_k in {0, 1} into an integer bitstring."""
    bits = 0
    for mode, occ in enumerate(occupations):
        iv = int(occ)
        if iv not in (0, 1):
            raise InvalidPhysicalParameterError(
                f"Pauli exclusion violation at mode {mode}: fermionic occupation must be 0 or 1, got {occ}."
            )
        if iv == 1:
            bits |= (1 << mode)
    return bits


def bitstring_to_occupation(bitstring: int, num_modes: int) -> Tuple[int, ...]:
    """Decodes an integer bitstring into a fermionic occupation tuple of length `num_modes`."""
    b = int(bitstring)
    m = int(num_modes)
    if b < 0 or b >= (1 << m):
        raise InvalidPhysicalParameterError(f"Bitstring {b} out of range [0, {(1 << m) - 1}] for M={m} modes.")
    return tuple((b >> k) & 1 for k in range(m))


def fermionic_bitstring_sign(bitstring: int, mode: int) -> float:
    """Computes canonical fermionic Jordan-Wigner phase (-1)^{sum_{j < mode} n_j} in O(1) bit ops."""
    mask = (1 << int(mode)) - 1
    return -1.0 if (popcount(int(bitstring) & mask) & 1) else 1.0


def fermionic_occupation_sign(occupations: Sequence[int], mode: int) -> float:
    """Computes canonical fermionic phase (-1)^{sum_{j < mode} n_j} on an occupation tuple."""
    preceding = sum(int(occupations[j]) for j in range(int(mode)))
    return -1.0 if (preceding & 1) else 1.0


def permute_occupation(
    occupations: Sequence[int],
    mode_permutation: Sequence[int],
    statistics: ParticleStatistics
) -> Tuple[float, Tuple[int, ...]]:
    """
    Permutes single-particle modes so that old mode `k` moves to new mode `mode_permutation[k]`.
    Returns `(sign, new_occupations)`:
      - For bosons: `sign == +1.0`.
      - For fermions: `sign == (-1)^{inversions}` produced by sorting the mapped occupied modes
        back into canonical ascending order 0 < 1 < ... < M - 1.
    """
    m = len(occupations)
    perm = tuple(int(p) for p in mode_permutation)
    if len(perm) != m or sorted(perm) != list(range(m)):
        raise InvalidPhysicalParameterError(f"mode_permutation must be a bijection on 0..{m - 1}. Got: {mode_permutation}.")

    new_occ = [0] * m
    for old_mode, occ in enumerate(occupations):
        new_occ[perm[old_mode]] = int(occ)

    if statistics.is_symmetric:
        return 1.0, tuple(new_occ)

    # Fermions: count inversions in mapped positions of originally occupied modes (0 < ... < M-1)
    mapped_positions = [perm[old_mode] for old_mode, occ in enumerate(occupations) if int(occ) == 1]
    inversions = 0
    for i in range(len(mapped_positions)):
        for j in range(i + 1, len(mapped_positions)):
            if mapped_positions[i] > mapped_positions[j]:
                inversions += 1
    sign = -1.0 if (inversions & 1) else 1.0
    return sign, tuple(new_occ)
