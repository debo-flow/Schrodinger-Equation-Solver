"""
Unified Many-Body Quantum State Representation (Dense, Sparse Dict & Fermionic Bitstring) (Milestone 39).

`ManyBodyState` provides a single mathematically consistent interface over three
storage backends:
  - `'dense'`     : contiguous complex128 NumPy vector of length `fock_space.total_dim`
  - `'sparse'`    : dictionary mapping occupation tuples `Tuple[int, ...]` -> complex amplitude
  - `'bitstring'` : (fermionic only) dictionary mapping integer bitstrings -> complex amplitude

Sparse and bitstring backends allow exact representation, addition, inner
products, operator application, and sector analysis in huge Fock spaces (e.g.,
M = 40 modes where 2^40 dense allocation is impossible) while checking
`MemoryPolicy` before any dense conversion.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.statistics.occupation import FockState
from schrodinger.statistics.particles import ParticleStatistics
from .modes import bitstring_to_occupation, occupation_to_bitstring, popcount
from .space import BosonicFockSpace, FermionicFockSpace, FockSpace


class StorageBackend(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    BITSTRING = "bitstring"


@dataclass(frozen=True)
class ParticleNumberDistribution:
    """Particle-number sector probabilities and moments for a `ManyBodyState`."""
    probabilities: Dict[int, float]
    mean: float
    variance: float
    std: float
    is_definite_particle_number: bool
    definite_n: Optional[int]


class ManyBodyState:
    """
    Unified bosonic or fermionic many-body quantum state residing in a `FockSpace`.
    Supports fixed-N states, variable-N superpositions, complex amplitudes,
    dense/sparse/bitstring storage, sector projection, inner products, overlaps,
    fidelity, and Gram-Schmidt orthogonalization.
    """

    AUTO_DENSE_THRESHOLD: int = 4096
    DEFAULT_ZERO_TOL: float = 1e-15

    def __init__(
        self,
        fock_space: FockSpace,
        backend: StorageBackend = StorageBackend.SPARSE,
        dense_vector: Optional[np.ndarray] = None,
        sparse_amplitudes: Optional[Dict[Tuple[int, ...], complex]] = None,
        bitstring_amplitudes: Optional[Dict[int, complex]] = None,
        normalize: bool = False,
        allow_zero: bool = True,
        zero_tol: float = DEFAULT_ZERO_TOL,
        label: str = "|Psi>"
    ):
        if not isinstance(fock_space, FockSpace):
            raise InvalidPhysicalParameterError("fock_space must be a FockSpace instance.")
        self.fock_space: FockSpace = fock_space
        self.backend: StorageBackend = StorageBackend(backend)
        self.label: str = str(label)
        self.zero_tol: float = float(zero_tol)

        self._dense: Optional[np.ndarray] = None
        self._sparse: Optional[Dict[Tuple[int, ...], complex]] = None
        self._bitstrings: Optional[Dict[int, complex]] = None

        if self.backend == StorageBackend.DENSE:
            if dense_vector is None:
                raise InvalidPhysicalParameterError("dense_vector required for DENSE backend.")
            fock_space.require_dense_allowed("ManyBodyState(DENSE)")
            vec = np.asarray(dense_vector, dtype=np.complex128).ravel()
            if vec.size != fock_space.total_dim:
                raise InvalidPhysicalParameterError(
                    f"Dense state length {vec.size} != FockSpace total_dim {fock_space.total_dim}."
                )
            if not np.all(np.isfinite(vec)):
                raise InvalidPhysicalParameterError("State amplitudes contain NaN or Inf.")
            self._dense = vec.copy()
        elif self.backend == StorageBackend.SPARSE:
            src = {} if sparse_amplitudes is None else sparse_amplitudes
            cleaned: Dict[Tuple[int, ...], complex] = {}
            for occ, amp in src.items():
                occ_v = fock_space.validate_occupation(occ)
                c = complex(amp)
                if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                    raise InvalidPhysicalParameterError(f"Non-finite amplitude for occupation {occ_v}.")
                if abs(c) > self.zero_tol:
                    cleaned[occ_v] = cleaned.get(occ_v, 0.0j) + c
                    if abs(cleaned[occ_v]) <= self.zero_tol:
                        del cleaned[occ_v]
            self._sparse = cleaned
        else:
            if not fock_space.is_fermionic:
                raise InvalidPhysicalParameterError("BITSTRING storage backend is only valid for FermionicFockSpace.")
            src_b = {} if bitstring_amplitudes is None else bitstring_amplitudes
            cleaned_b: Dict[int, complex] = {}
            for b_key, amp in src_b.items():
                bi = int(b_key)
                occ_v = bitstring_to_occupation(bi, fock_space.num_modes)
                fock_space.validate_occupation(occ_v)
                c = complex(amp)
                if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                    raise InvalidPhysicalParameterError(f"Non-finite amplitude for bitstring {bi}.")
                if abs(c) > self.zero_tol:
                    cleaned_b[bi] = cleaned_b.get(bi, 0.0j) + c
                    if abs(cleaned_b[bi]) <= self.zero_tol:
                        del cleaned_b[bi]
            self._bitstrings = cleaned_b

        nrm = self.norm
        if nrm <= 1e-15:
            if normalize or not allow_zero:
                raise NormalizationError("Zero-norm many-body state cannot be normalized.")
        elif normalize:
            self._scale_inplace(1.0 / nrm)

    # ------------------------------------------------------------------
    # Convenient Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_occupation(
        cls,
        fock_space: FockSpace,
        occupations: Sequence[int],
        amplitude: complex = 1.0 + 0.0j,
        backend: Optional[StorageBackend] = None,
        normalize: bool = True
    ) -> "ManyBodyState":
        occ = fock_space.validate_occupation(occupations)
        chosen = cls._auto_backend(fock_space, backend)
        lbl = "|" + ",".join(str(x) for x in occ) + ">"
        if chosen == StorageBackend.BITSTRING:
            return cls(
                fock_space,
                backend=StorageBackend.BITSTRING,
                bitstring_amplitudes={occupation_to_bitstring(occ): complex(amplitude)},
                normalize=normalize,
                label=lbl
            )
        if chosen == StorageBackend.SPARSE:
            return cls(
                fock_space,
                backend=StorageBackend.SPARSE,
                sparse_amplitudes={occ: complex(amplitude)},
                normalize=normalize,
                label=lbl
            )
        vec = np.zeros(fock_space.total_dim, dtype=np.complex128)
        vec[fock_space.index_of(occ)] = complex(amplitude)
        return cls(fock_space, backend=StorageBackend.DENSE, dense_vector=vec, normalize=normalize, label=lbl)

    @classmethod
    def from_amplitudes(
        cls,
        fock_space: FockSpace,
        amplitudes: Dict[Tuple[int, ...], complex],
        backend: Optional[StorageBackend] = None,
        normalize: bool = True,
        allow_zero: bool = False,
        label: str = "|Psi>"
    ) -> "ManyBodyState":
        chosen = cls._auto_backend(fock_space, backend)
        if chosen == StorageBackend.BITSTRING:
            b_map = {occupation_to_bitstring(fock_space.validate_occupation(k)): complex(v) for k, v in amplitudes.items()}
            return cls(fock_space, backend=chosen, bitstring_amplitudes=b_map, normalize=normalize, allow_zero=allow_zero, label=label)
        if chosen == StorageBackend.SPARSE:
            return cls(fock_space, backend=chosen, sparse_amplitudes=amplitudes, normalize=normalize, allow_zero=allow_zero, label=label)
        fock_space.require_dense_allowed("ManyBodyState.from_amplitudes(DENSE)")
        vec = np.zeros(fock_space.total_dim, dtype=np.complex128)
        for k, v in amplitudes.items():
            vec[fock_space.index_of(k)] += complex(v)
        return cls(fock_space, backend=StorageBackend.DENSE, dense_vector=vec, normalize=normalize, allow_zero=allow_zero, label=label)

    @classmethod
    def from_dense_vector(
        cls,
        fock_space: FockSpace,
        vector: np.ndarray,
        normalize: bool = True,
        allow_zero: bool = False,
        label: str = "|Psi>"
    ) -> "ManyBodyState":
        return cls(
            fock_space,
            backend=StorageBackend.DENSE,
            dense_vector=vector,
            normalize=normalize,
            allow_zero=allow_zero,
            label=label
        )

    @classmethod
    def vacuum(cls, fock_space: FockSpace, backend: Optional[StorageBackend] = None) -> "ManyBodyState":
        return cls.from_occupation(fock_space, tuple(0 for _ in range(fock_space.num_modes)), backend=backend, normalize=True)

    @classmethod
    def zero(cls, fock_space: FockSpace, backend: Optional[StorageBackend] = None) -> "ManyBodyState":
        chosen = cls._auto_backend(fock_space, backend)
        if chosen == StorageBackend.DENSE:
            return cls(fock_space, backend=chosen, dense_vector=np.zeros(fock_space.total_dim, dtype=np.complex128), normalize=False, allow_zero=True, label="0")
        if chosen == StorageBackend.BITSTRING:
            return cls(fock_space, backend=chosen, bitstring_amplitudes={}, normalize=False, allow_zero=True, label="0")
        return cls(fock_space, backend=chosen, sparse_amplitudes={}, normalize=False, allow_zero=True, label="0")

    @classmethod
    def _auto_backend(cls, fock_space: FockSpace, requested: Optional[StorageBackend]) -> StorageBackend:
        if requested is not None:
            return StorageBackend(requested)
        if fock_space.is_fermionic and fock_space.total_dim > cls.AUTO_DENSE_THRESHOLD:
            return StorageBackend.BITSTRING
        if fock_space.total_dim > cls.AUTO_DENSE_THRESHOLD:
            return StorageBackend.SPARSE
        return StorageBackend.SPARSE  # Default sparse dict preserves O(nnz) memory for arbitrary spaces

    # ------------------------------------------------------------------
    # Properties & Storage Accessors
    # ------------------------------------------------------------------
    @property
    def statistics(self) -> ParticleStatistics:
        return self.fock_space.statistics

    @property
    def num_modes(self) -> int:
        return self.fock_space.num_modes

    @property
    def nnz(self) -> int:
        if self._dense is not None:
            return int(np.count_nonzero(np.abs(self._dense) > self.zero_tol))
        if self._sparse is not None:
            return len(self._sparse)
        return len(self._bitstrings)  # type: ignore[arg-type]

    @property
    def norm(self) -> float:
        if self._dense is not None:
            return float(np.linalg.norm(self._dense))
        if self._sparse is not None:
            return math.sqrt(sum((abs(v) ** 2) for v in self._sparse.values()))
        return math.sqrt(sum((abs(v) ** 2) for v in self._bitstrings.values()))  # type: ignore[union-attr]

    def is_zero(self, tol: float = 1e-13) -> bool:
        return self.norm <= tol

    def is_normalized(self, tol: float = 1e-10) -> bool:
        return abs(self.norm - 1.0) <= tol

    def _scale_inplace(self, scalar: complex) -> None:
        c = complex(scalar)
        if self._dense is not None:
            self._dense *= c
        elif self._sparse is not None:
            self._sparse = {k: c * v for k, v in self._sparse.items() if abs(c * v) > self.zero_tol}
        else:
            self._bitstrings = {k: c * v for k, v in self._bitstrings.items() if abs(c * v) > self.zero_tol}  # type: ignore[union-attr]

    def iter_items(self) -> Iterable[Tuple[Tuple[int, ...], complex]]:
        """Yields non-negligible `(occupation_tuple, complex_amplitude)` pairs."""
        if self._sparse is not None:
            return self._sparse.items()
        if self._bitstrings is not None:
            m = self.num_modes
            return ((bitstring_to_occupation(b, m), amp) for b, amp in self._bitstrings.items())
        # Dense
        occs = self.fock_space.basis_occupations()
        return ((occs[i], complex(v)) for i, v in enumerate(self._dense) if abs(v) > self.zero_tol)  # type: ignore[arg-type]

    def amplitude(self, occupations: Sequence[int]) -> complex:
        occ = self.fock_space.validate_occupation(occupations)
        if self._sparse is not None:
            return complex(self._sparse.get(occ, 0.0j))
        if self._bitstrings is not None:
            return complex(self._bitstrings.get(occupation_to_bitstring(occ), 0.0j))
        return complex(self._dense[self.fock_space.index_of(occ)])  # type: ignore[index]

    def to_dense_vector(self) -> np.ndarray:
        """Returns dense complex128 vector in canonical basis ordering (guarded by `MemoryPolicy`)."""
        if self._dense is not None:
            return self._dense.copy()
        self.fock_space.require_dense_allowed("ManyBodyState.to_dense_vector()")
        vec = np.zeros(self.fock_space.total_dim, dtype=np.complex128)
        for occ, amp in self.iter_items():
            vec[self.fock_space.index_of(occ)] = amp
        return vec

    def to_scipy_sparse_vector(self) -> sparse.csr_matrix:
        """Returns (D, 1) SciPy CSR column vector."""
        self.fock_space.require_dense_allowed("ManyBodyState.to_scipy_sparse_vector() indexing")
        rows: List[int] = []
        data: List[complex] = []
        for occ, amp in self.iter_items():
            rows.append(self.fock_space.index_of(occ))
            data.append(amp)
        cols = [0] * len(rows)
        return sparse.csr_matrix((data, (rows, cols)), shape=(self.fock_space.total_dim, 1), dtype=np.complex128)

    def to_sparse_dict(self) -> Dict[Tuple[int, ...], complex]:
        return {occ: complex(amp) for occ, amp in self.iter_items()}

    def to_bitstring_dict(self) -> Dict[int, complex]:
        if not self.fock_space.is_fermionic:
            raise InvalidPhysicalParameterError("Bitstring dictionary only exists for fermionic states.")
        if self._bitstrings is not None:
            return dict(self._bitstrings)
        return {occupation_to_bitstring(occ): complex(amp) for occ, amp in self.iter_items()}

    def to_backend(self, backend: StorageBackend) -> "ManyBodyState":
        target = StorageBackend(backend)
        if target == self.backend:
            return self.copy()
        if target == StorageBackend.DENSE:
            return ManyBodyState(self.fock_space, backend=target, dense_vector=self.to_dense_vector(), normalize=False, allow_zero=True, label=self.label)
        if target == StorageBackend.BITSTRING:
            return ManyBodyState(self.fock_space, backend=target, bitstring_amplitudes=self.to_bitstring_dict(), normalize=False, allow_zero=True, label=self.label)
        return ManyBodyState(self.fock_space, backend=target, sparse_amplitudes=self.to_sparse_dict(), normalize=False, allow_zero=True, label=self.label)

    def copy(self) -> "ManyBodyState":
        if self._dense is not None:
            return ManyBodyState(self.fock_space, backend=StorageBackend.DENSE, dense_vector=self._dense.copy(), normalize=False, allow_zero=True, label=self.label)
        if self._bitstrings is not None:
            return ManyBodyState(self.fock_space, backend=StorageBackend.BITSTRING, bitstring_amplitudes=dict(self._bitstrings), normalize=False, allow_zero=True, label=self.label)
        return ManyBodyState(self.fock_space, backend=StorageBackend.SPARSE, sparse_amplitudes=dict(self._sparse), normalize=False, allow_zero=True, label=self.label)  # type: ignore[arg-type]

    def normalized(self) -> "ManyBodyState":
        nrm = self.norm
        if nrm <= 1e-15:
            raise NormalizationError("Cannot normalize a zero-norm ManyBodyState.")
        out = self.copy()
        out._scale_inplace(1.0 / nrm)
        return out

    # ------------------------------------------------------------------
    # Algebraic Operations & Compatibility Checks
    # ------------------------------------------------------------------
    def _require_compatible(self, other: "ManyBodyState") -> None:
        if not isinstance(other, ManyBodyState):
            raise InvalidPhysicalParameterError("Expected a ManyBodyState instance.")
        if not self.fock_space.is_compatible_with(other.fock_space):
            raise InvalidPhysicalParameterError(
                f"Incompatible FockSpaces: '{self.fock_space.name}' vs. '{other.fock_space.name}'."
            )

    def __rmul__(self, scalar: complex) -> "ManyBodyState":
        c = complex(scalar)
        out = self.copy()
        out._scale_inplace(c)
        return out

    def __mul__(self, scalar: complex) -> "ManyBodyState":
        return self.__rmul__(scalar)

    def __add__(self, other: "ManyBodyState") -> "ManyBodyState":
        self._require_compatible(other)
        if self._dense is not None and other._dense is not None:
            return ManyBodyState(
                self.fock_space,
                backend=StorageBackend.DENSE,
                dense_vector=self._dense + other._dense,
                normalize=False,
                allow_zero=True,
                label=f"({self.label}+{other.label})"
            )
        if self._bitstrings is not None and other._bitstrings is not None:
            merged = dict(self._bitstrings)
            for k, v in other._bitstrings.items():
                merged[k] = merged.get(k, 0.0j) + v
            return ManyBodyState(
                self.fock_space,
                backend=StorageBackend.BITSTRING,
                bitstring_amplitudes=merged,
                normalize=False,
                allow_zero=True,
                label=f"({self.label}+{other.label})"
            )
        merged_s = self.to_sparse_dict()
        for occ, amp in other.iter_items():
            merged_s[occ] = merged_s.get(occ, 0.0j) + amp
        return ManyBodyState(
            self.fock_space,
            backend=StorageBackend.SPARSE,
            sparse_amplitudes=merged_s,
            normalize=False,
            allow_zero=True,
            label=f"({self.label}+{other.label})"
        )

    def __sub__(self, other: "ManyBodyState") -> "ManyBodyState":
        return self + ((-1.0) * other)

    def inner_product(self, other: "ManyBodyState") -> complex:
        """Exact Dirac inner product <self | other> = sum_I conj(self_I) * other_I."""
        self._require_compatible(other)
        if self._dense is not None and other._dense is not None:
            return complex(np.vdot(self._dense, other._dense))
        if self._bitstrings is not None and other._bitstrings is not None:
            small, big, swap = (
                (self._bitstrings, other._bitstrings, False)
                if len(self._bitstrings) <= len(other._bitstrings)
                else (other._bitstrings, self._bitstrings, True)
            )
            acc = 0.0 + 0.0j
            for k, v in small.items():
                if k in big:
                    acc += (np.conj(big[k]) * v) if swap else (np.conj(v) * big[k])
            return complex(acc)
        # General sparse/mixed inner product in O(min(nnz_a, nnz_b))
        d1 = self.to_sparse_dict()
        d2 = other.to_sparse_dict()
        acc = 0.0 + 0.0j
        if len(d1) <= len(d2):
            for occ, v1 in d1.items():
                if occ in d2:
                    acc += np.conj(v1) * d2[occ]
        else:
            for occ, v2 in d2.items():
                if occ in d1:
                    acc += np.conj(d1[occ]) * v2
        return complex(acc)

    def overlap(self, other: "ManyBodyState") -> float:
        """State overlap |<self | other>|^2."""
        return float(abs(self.inner_product(other)) ** 2)

    def fidelity(self, other: "ManyBodyState", tol: float = 1e-8) -> float:
        """Pure-state fidelity |<self | other>|^2 requiring normalized states."""
        if not (self.is_normalized(tol=tol) and other.is_normalized(tol=tol)):
            raise NormalizationError("Fidelity requires both pure states to be normalized.")
        return self.overlap(other)

    def is_close(self, other: "ManyBodyState", tol: float = 1e-10, ignore_global_phase: bool = False) -> bool:
        self._require_compatible(other)
        if ignore_global_phase:
            n1, n2 = self.norm, other.norm
            if n1 <= tol and n2 <= tol:
                return True
            if abs(n1 - n2) > tol:
                return False
            ip = abs(self.inner_product(other))
            return abs(ip - n1 * n2) <= tol * max(1.0, n1 * n2)
        return (self - other).norm <= tol

    def project_onto_basis(self, occupations: Sequence[int]) -> complex:
        """Returns amplitude <occupations | self>."""
        return self.amplitude(occupations)

    @staticmethod
    def gram_schmidt(states: Sequence["ManyBodyState"], tol: float = 1e-11) -> List["ManyBodyState"]:
        """Orthonormalizes a sequence of compatible `ManyBodyState`s via modified Gram-Schmidt."""
        if len(states) == 0:
            return []
        basis: List[ManyBodyState] = []
        for st in states:
            cur = st.copy()
            for q in basis:
                proj = q.inner_product(cur)
                if abs(proj) > tol:
                    cur = cur - proj * q
            nrm = cur.norm
            if nrm > tol:
                basis.append(cur.normalized())
        return basis

    # ------------------------------------------------------------------
    # Particle-Number Sector Management
    # ------------------------------------------------------------------
    def particle_number_distribution(self) -> ParticleNumberDistribution:
        """Computes P(N), <N>, Var(N), and checks whether state has definite particle number."""
        nrm_sq = self.norm ** 2
        if nrm_sq <= 1e-15:
            raise NormalizationError("Cannot compute particle-number distribution of a zero state.")
        probs: Dict[int, float] = {}
        if self._bitstrings is not None:
            for b, amp in self._bitstrings.items():
                n_val = popcount(b)
                probs[n_val] = probs.get(n_val, 0.0) + (abs(amp) ** 2) / nrm_sq
        else:
            for occ, amp in self.iter_items():
                n_val = int(sum(occ))
                probs[n_val] = probs.get(n_val, 0.0) + (abs(amp) ** 2) / nrm_sq

        probs = {k: v for k, v in sorted(probs.items()) if v > 1e-15}
        mean_n = float(sum(n * p for n, p in probs.items()))
        mean_n2 = float(sum((n * n) * p for n, p in probs.items()))
        var_n = float(max(0.0, mean_n2 - mean_n * mean_n))
        active = [n for n, p in probs.items() if p > 1e-12]
        is_def = (len(active) == 1)
        return ParticleNumberDistribution(
            probabilities=probs,
            mean=mean_n,
            variance=var_n,
            std=math.sqrt(var_n),
            is_definite_particle_number=is_def,
            definite_n=active[0] if is_def else None
        )

    def project_sector(self, num_particles: int, normalize: bool = False) -> "ManyBodyState":
        """Projects |Psi> -> |Psi_N> within the SAME `FockSpace` (retaining sector amplitude norm)."""
        n_val = int(num_particles)
        if n_val not in self.fock_space.sector_dimensions:
            raise InvalidPhysicalParameterError(f"Sector N={n_val} not in {self.fock_space.name}.")
        if self._dense is not None:
            out = np.zeros_like(self._dense)
            sl = self.fock_space.sector_slice(n_val)
            out[sl] = self._dense[sl]
            return ManyBodyState(self.fock_space, backend=StorageBackend.DENSE, dense_vector=out, normalize=normalize, allow_zero=True, label=f"P_{n_val}({self.label})")
        if self._bitstrings is not None:
            sub_b = {b: amp for b, amp in self._bitstrings.items() if popcount(b) == n_val}
            return ManyBodyState(self.fock_space, backend=StorageBackend.BITSTRING, bitstring_amplitudes=sub_b, normalize=normalize, allow_zero=True, label=f"P_{n_val}({self.label})")
        sub_s = {occ: amp for occ, amp in self._sparse.items() if sum(occ) == n_val}  # type: ignore[union-attr]
        return ManyBodyState(self.fock_space, backend=StorageBackend.SPARSE, sparse_amplitudes=sub_s, normalize=normalize, allow_zero=True, label=f"P_{n_val}({self.label})")

    def extract_sector_state(self, num_particles: int, normalize: bool = True) -> "ManyBodyState":
        """Extracts sector N into its own dedicated fixed-N `FockSpace`."""
        sub_space = self.fock_space.sector_subspace(num_particles)
        proj = self.project_sector(num_particles, normalize=False)
        if proj.is_zero():
            if normalize:
                raise NormalizationError(f"State '{self.label}' has zero weight in sector N={num_particles}.")
            return ManyBodyState.zero(sub_space, backend=self.backend)
        if self.backend == StorageBackend.DENSE:
            sl = self.fock_space.sector_slice(num_particles)
            return ManyBodyState(sub_space, backend=StorageBackend.DENSE, dense_vector=self._dense[sl].copy(), normalize=normalize, allow_zero=not normalize, label=f"{self.label}[N={num_particles}]")  # type: ignore[index]
        if self.backend == StorageBackend.BITSTRING:
            return ManyBodyState(sub_space, backend=StorageBackend.BITSTRING, bitstring_amplitudes=proj.to_bitstring_dict(), normalize=normalize, allow_zero=not normalize, label=f"{self.label}[N={num_particles}]")
        return ManyBodyState(sub_space, backend=StorageBackend.SPARSE, sparse_amplitudes=proj.to_sparse_dict(), normalize=normalize, allow_zero=not normalize, label=f"{self.label}[N={num_particles}]")

    def decompose_sectors(self) -> Dict[int, "ManyBodyState"]:
        """Decomposes |Psi> = sum_N |Psi_N> returning unnormalized orthogonal components in the same `FockSpace`."""
        out: Dict[int, ManyBodyState] = {}
        for n_val in self.fock_space.particle_sectors:
            p = self.project_sector(n_val, normalize=False)
            if not p.is_zero():
                out[n_val] = p
        return out
