"""
Symmetric Group S_N Permutation & Exchange Symmetry Engine (Milestone 38).

Left Group Action Convention (consistent with Milestone 37 `C_ROW_MAJOR_KRONECKER`):
  A permutation `pi` on {0, ..., N-1} maps particle slot `k` -> `pi(k)`.
  Its unitary action P_pi on a product state is:
      P_pi (|a_0> (x) |a_1> (x) ... (x) |a_{N-1}>)
        = |a_{pi^{-1}(0)}> (x) |a_{pi^{-1}(1)}> (x) ... (x) |a_{pi^{-1}(N-1)}>
  which corresponds directly to `np.transpose(state_tensor, pi.inverse().mapping)`.
  This guarantees the exact left group homomorphism:
      P_sigma (P_pi |Psi>) == P_{sigma o pi} |Psi>,
  where (sigma o pi)(k) = sigma(pi(k)).
"""

from dataclasses import dataclass
import itertools
import math
from typing import Iterator, List, Sequence, Tuple
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, ResourceLimitError
from schrodinger.hilbert.indexing import BasisIndexer, permute_operator_axes, permute_state_tensor
from schrodinger.hilbert.memory import MemoryEstimator
from schrodinger.hilbert.space import HilbertSpace
from .particles import ParticleStatistics


@dataclass(frozen=True)
class Permutation:
    """Element of the symmetric group S_N represented by image tuple (pi(0), ..., pi(N-1))."""
    mapping: Tuple[int, ...]

    def __post_init__(self) -> None:
        n = len(self.mapping)
        if n == 0 or sorted(self.mapping) != list(range(n)):
            raise InvalidPhysicalParameterError(
                f"Invalid permutation mapping {self.mapping}; must be a bijection on 0..{max(0, n - 1)}."
            )

    @property
    def n(self) -> int:
        return len(self.mapping)

    def __call__(self, index: int) -> int:
        iv = int(index)
        if iv < 0 or iv >= self.n:
            raise InvalidPhysicalParameterError(f"Index {iv} out of range [0, {self.n - 1}].")
        return self.mapping[iv]

    def compose(self, other: "Permutation") -> "Permutation":
        """Returns (self o other)(k) = self(other(k))."""
        if self.n != other.n:
            raise InvalidPhysicalParameterError(f"Cannot compose permutations of sizes {self.n} and {other.n}.")
        return Permutation(tuple(self.mapping[other.mapping[k]] for k in range(self.n)))

    def __matmul__(self, other: "Permutation") -> "Permutation":
        return self.compose(other)

    def inverse(self) -> "Permutation":
        inv = [0] * self.n
        for k, img in enumerate(self.mapping):
            inv[img] = k
        return Permutation(tuple(inv))

    def cycles(self) -> Tuple[Tuple[int, ...], ...]:
        """Disjoint cycle decomposition (including fixed points as 1-cycles)."""
        visited = [False] * self.n
        out: List[Tuple[int, ...]] = []
        for start in range(self.n):
            if visited[start]:
                continue
            cyc: List[int] = []
            cur = start
            while not visited[cur]:
                visited[cur] = True
                cyc.append(cur)
                cur = self.mapping[cur]
            out.append(tuple(cyc))
        return tuple(out)

    @property
    def parity(self) -> int:
        """0 for even permutation, 1 for odd permutation (sum of cycle_len - 1 mod 2)."""
        swaps = sum(len(c) - 1 for c in self.cycles())
        return swaps % 2

    @property
    def sign(self) -> int:
        """+1 for even permutation, -1 for odd permutation."""
        return 1 if self.parity == 0 else -1

    @property
    def is_even(self) -> bool:
        return self.parity == 0

    @classmethod
    def identity(cls, n: int) -> "Permutation":
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidPhysicalParameterError(f"n must be an integer >= 1. Got: {n!r}.")
        return cls(tuple(range(n)))

    @classmethod
    def transposition(cls, n: int, i: int, j: int) -> "Permutation":
        if i < 0 or i >= n or j < 0 or j >= n:
            raise InvalidPhysicalParameterError(f"Transposition indices ({i}, {j}) out of range for n={n}.")
        arr = list(range(n))
        arr[i], arr[j] = arr[j], arr[i]
        return cls(tuple(arr))


@dataclass(frozen=True)
class ExchangeValidationReport:
    """Symmetry validation residuals of an N-particle state under particle exchanges."""
    expected_statistics: ParticleStatistics
    classified_statistics: ParticleStatistics
    bosonic_max_residual: float        # max_{i<j} ||P_ij |Psi> - |Psi>||_2
    fermionic_max_residual: float      # max_{i<j} ||P_ij |Psi> + |Psi>||_2
    is_valid_for_expected: bool
    num_checked_generators: int


class PermutationEngine:
    """Symmetric group S_N generator, state/operator permutation actions, and symmetry validator."""

    DEFAULT_MAX_FACTORIAL_N: int = 8  # 8! = 40,320 permutations safety cap

    @classmethod
    def iter_symmetric_group(cls, n: int, max_n: int = DEFAULT_MAX_FACTORIAL_N) -> Iterator[Permutation]:
        """Yields all N! permutations in S_N after checking factorial safety limit."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidPhysicalParameterError(f"n must be an integer >= 1. Got: {n!r}.")
        if n > max_n:
            raise ResourceLimitError(
                f"Refusing to enumerate all {n}! = {math.factorial(n):,} permutations in S_{n} "
                f"(exceeds max_n={max_n}). Use occupation-number representations or Slater/Ryser methods instead."
            )
        for tup in itertools.permutations(range(n)):
            yield Permutation(tup)

    @staticmethod
    def _validate_identical_dims(space: HilbertSpace, perm: Permutation) -> None:
        if space.num_subsystems != perm.n:
            raise InvalidPhysicalParameterError(
                f"Permutation size {perm.n} != HilbertSpace num_subsystems {space.num_subsystems}."
            )
        inv = perm.inverse().mapping
        for new_slot, old_slot in enumerate(inv):
            if space.dims[new_slot] != space.dims[old_slot]:
                raise InvalidPhysicalParameterError(
                    f"Cannot apply permutation {perm.mapping}: dim[{old_slot}]={space.dims[old_slot]} "
                    f"!= dim[{new_slot}]={space.dims[new_slot]}."
                )

    @classmethod
    def apply_to_state(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        perm: Permutation
    ) -> np.ndarray:
        """Applies P_pi |Psi> via zero-matrix tensor transpose (left group action)."""
        cls._validate_identical_dims(space, perm)
        out, _ = permute_state_tensor(state_vec, space, perm.inverse().mapping)
        return out

    @classmethod
    def apply_exchange_to_state(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        i: int,
        j: int
    ) -> np.ndarray:
        """Applies pairwise exchange P_{ij} |Psi>."""
        return cls.apply_to_state(state_vec, space, Permutation.transposition(space.num_subsystems, i, j))

    @classmethod
    def permute_operator(
        cls,
        op_matrix: np.ndarray,
        space: HilbertSpace,
        perm: Permutation
    ) -> np.ndarray:
        """Computes P_pi O P_pi^dagger on a dense operator matrix via axis permutation."""
        cls._validate_identical_dims(space, perm)
        out, _ = permute_operator_axes(op_matrix, space, perm.inverse().mapping)
        return out

    @classmethod
    def sparse_permutation_operator(
        cls,
        space: HilbertSpace,
        perm: Permutation
    ) -> sparse.csr_matrix:
        """Constructs sparse unitary permutation matrix P_pi on H_total (memory-guarded)."""
        cls._validate_identical_dims(space, perm)
        d = space.total_dim
        MemoryEstimator.check_sparse_allocation(d, d, policy=space.policy, context=f"sparse P_{perm.mapping}")
        flat_in = np.arange(d, dtype=np.int64)
        multi_in = np.unravel_index(flat_in, space.dims)
        inv = perm.inverse().mapping
        # Output multi-index has axis k equal to input axis inv[k]
        multi_out = tuple(multi_in[old_ax] for old_ax in inv)
        flat_out = np.ravel_multi_index(multi_out, space.dims)
        return sparse.csr_matrix(
            (np.ones(d, dtype=np.complex128), (flat_out, flat_in)),
            shape=(d, d),
            dtype=np.complex128
        )

    @classmethod
    def sparse_exchange_operator(cls, space: HilbertSpace, i: int, j: int) -> sparse.csr_matrix:
        return cls.sparse_permutation_operator(space, Permutation.transposition(space.num_subsystems, i, j))

    @classmethod
    def validate_exchange_symmetry(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        expected: ParticleStatistics = ParticleStatistics.BOSONIC,
        tol: float = 1e-8
    ) -> ExchangeValidationReport:
        """
        Checks exchange symmetry on adjacent transpositions P_{k, k+1} (which generate
        the entire symmetric group S_N in O(N) operations rather than O(N!)).
        """
        psi = space.validate_state_vector(state_vec, label="state_vec")
        n = space.num_subsystems
        if n == 1:
            return ExchangeValidationReport(
                expected_statistics=expected,
                classified_statistics=expected,
                bosonic_max_residual=0.0,
                fermionic_max_residual=0.0,
                is_valid_for_expected=True,
                num_checked_generators=0
            )

        bos_max = 0.0
        ferm_max = 0.0
        for k in range(n - 1):
            swapped = cls.apply_exchange_to_state(psi, space, k, k + 1)
            bos_max = max(bos_max, float(np.linalg.norm(swapped - psi)))
            ferm_max = max(ferm_max, float(np.linalg.norm(swapped + psi)))

        if bos_max <= tol:
            classified = ParticleStatistics.BOSONIC
        elif ferm_max <= tol:
            classified = ParticleStatistics.FERMIONIC
        else:
            classified = ParticleStatistics.DISTINGUISHABLE

        if expected.is_symmetric:
            ok = (bos_max <= tol)
        elif expected.is_antisymmetric:
            ok = (ferm_max <= tol)
        else:
            ok = True

        return ExchangeValidationReport(
            expected_statistics=expected,
            classified_statistics=classified,
            bosonic_max_residual=bos_max,
            fermionic_max_residual=ferm_max,
            is_valid_for_expected=ok,
            num_checked_generators=n - 1
        )
