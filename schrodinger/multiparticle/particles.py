"""
Multi-Particle Quantum Foundation & Composite Hilbert Space Architecture (Milestone 36).

Represents heterogeneous N-particle systems {Particle_0, ..., Particle_{N-1}}
where each particle may have its own mass, spin, spatial grid (or abstract
finite-dimensional Hilbert space), initial state, and metadata.

Tensor-Product Convention:
  H_total = H_0 (x) H_1 (x) ... (x) H_{N-1}
  with C-order multi-index mapping matching `numpy.kron` and `scipy.sparse.kron`.
"""

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import (
    InvalidGridError,
    InvalidPhysicalParameterError,
    ResourceLimitError
)
from schrodinger.spin.states import (
    QuantumNumberLike,
    format_half_integer,
    validate_angular_momentum_number
)


@dataclass(frozen=True)
class SpatialGridSpec:
    """Uniform 1D spatial discretization specification for a single quantum particle."""
    x_min: float = -5.0
    x_max: float = 5.0
    num_points: int = 32
    spatial_dim: int = 1

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x_min) and math.isfinite(self.x_max)) or self.x_max <= self.x_min:
            raise InvalidGridError(f"Require finite x_min < x_max. Got [{self.x_min}, {self.x_max}].")
        if isinstance(self.num_points, bool) or not isinstance(self.num_points, int) or self.num_points < 2:
            raise InvalidGridError(f"num_points must be an integer >= 2. Got: {self.num_points!r}.")
        if isinstance(self.spatial_dim, bool) or not isinstance(self.spatial_dim, int) or self.spatial_dim < 1:
            raise InvalidGridError(f"spatial_dim must be an integer >= 1. Got: {self.spatial_dim!r}.")

    @property
    def coordinates(self) -> np.ndarray:
        """1D coordinate array of length `num_points`."""
        return np.linspace(self.x_min, self.x_max, self.num_points, dtype=np.float64)

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / float(self.num_points - 1)

    @property
    def spatial_hilbert_dim(self) -> int:
        return int(self.num_points ** self.spatial_dim)


@dataclass(frozen=True)
class QuantumParticle:
    """
    Validated configuration for an individual particle in a multi-particle quantum system.

    Supports:
      - Spatial-only particles (`grid` provided, `include_spin_in_hilbert=False`)
      - Spin-only finite-level particles (`grid=None`, `hilbert_dim=None` -> dim = 2s + 1)
      - Combined spatial (x) spin particles (`grid` provided, `include_spin_in_hilbert=True`)
      - Abstract finite-dimensional particles (`grid=None`, explicit `hilbert_dim`)
    """
    particle_id: str = "p0"
    particle_type: str = "generic"
    mass: float = 1.0
    spin: Fraction = Fraction(0, 1)
    charge: float = 0.0
    spatial_dim: int = 1
    grid: Optional[SpatialGridSpec] = None
    hilbert_dim: Optional[int] = None
    include_spin_in_hilbert: bool = False
    initial_state: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        particle_id: str = "p0",
        particle_type: str = "generic",
        mass: float = 1.0,
        spin: QuantumNumberLike = 0,
        charge: float = 0.0,
        spatial_dim: int = 1,
        grid: Optional[SpatialGridSpec] = None,
        hilbert_dim: Optional[int] = None,
        include_spin_in_hilbert: bool = False,
        initial_state: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        if not isinstance(particle_id, str) or not particle_id.strip():
            raise InvalidPhysicalParameterError("particle_id must be a non-empty string.")
        m_val = float(mass)
        if not math.isfinite(m_val) or m_val <= 0.0:
            raise InvalidPhysicalParameterError(f"Particle mass must be finite and > 0. Got: {mass}.")
        s_frac = validate_angular_momentum_number(spin, name="spin")
        q_val = float(charge)
        if not math.isfinite(q_val):
            raise InvalidPhysicalParameterError(f"Particle charge must be finite. Got: {charge}.")
        if isinstance(spatial_dim, bool) or not isinstance(spatial_dim, int) or spatial_dim < 1:
            raise InvalidPhysicalParameterError(f"spatial_dim must be an integer >= 1. Got: {spatial_dim}.")

        spin_dim = int(2 * s_frac + 1)
        if grid is not None:
            if grid.spatial_dim != spatial_dim:
                spatial_dim = grid.spatial_dim
            computed_dim = grid.spatial_hilbert_dim * (spin_dim if include_spin_in_hilbert else 1)
            if hilbert_dim is not None and int(hilbert_dim) != computed_dim:
                raise InvalidPhysicalParameterError(
                    f"Provided hilbert_dim={hilbert_dim} conflicts with grid/spin dimension {computed_dim}."
                )
            resolved_dim = computed_dim
        elif hilbert_dim is not None:
            if isinstance(hilbert_dim, bool) or not isinstance(hilbert_dim, int) or hilbert_dim < 1:
                raise InvalidPhysicalParameterError(f"hilbert_dim must be an integer >= 1. Got: {hilbert_dim!r}.")
            resolved_dim = int(hilbert_dim)
        else:
            # Pure spin particle if no spatial grid or explicit hilbert_dim is given
            resolved_dim = spin_dim

        init_vec: Optional[np.ndarray] = None
        if initial_state is not None:
            arr = np.asarray(initial_state, dtype=np.complex128).ravel()
            if arr.size != resolved_dim:
                raise InvalidPhysicalParameterError(
                    f"initial_state length {arr.size} does not match particle '{particle_id}' hilbert_dim={resolved_dim}."
                )
            if not np.all(np.isfinite(arr)):
                raise InvalidPhysicalParameterError(f"initial_state for '{particle_id}' contains NaN or Inf.")
            nrm = float(np.linalg.norm(arr))
            if nrm <= 1e-15:
                raise InvalidPhysicalParameterError(f"initial_state for '{particle_id}' has zero norm.")
            init_vec = arr / nrm

        object.__setattr__(self, "particle_id", particle_id.strip())
        object.__setattr__(self, "particle_type", str(particle_type))
        object.__setattr__(self, "mass", m_val)
        object.__setattr__(self, "spin", s_frac)
        object.__setattr__(self, "charge", q_val)
        object.__setattr__(self, "spatial_dim", int(spatial_dim))
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "hilbert_dim", resolved_dim)
        object.__setattr__(self, "include_spin_in_hilbert", bool(include_spin_in_hilbert))
        object.__setattr__(self, "initial_state", init_vec)
        object.__setattr__(self, "metadata", dict(metadata) if metadata is not None else {})

    @property
    def spin_dim(self) -> int:
        return int(2 * self.spin + 1)

    @property
    def is_boson(self) -> bool:
        return self.spin.denominator == 1

    @property
    def is_fermion(self) -> bool:
        return self.spin.denominator == 2

    @property
    def has_spatial_grid(self) -> bool:
        return self.grid is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "particle_id": self.particle_id,
            "particle_type": self.particle_type,
            "mass": self.mass,
            "spin": format_half_integer(self.spin),
            "charge": self.charge,
            "spatial_dim": self.spatial_dim,
            "hilbert_dim": self.hilbert_dim,
            "include_spin_in_hilbert": self.include_spin_in_hilbert,
            "statistics_kind": "boson" if self.is_boson else "fermion",
            "metadata": dict(self.metadata)
        }


@dataclass(frozen=True)
class HilbertMemoryEstimate:
    """Memory footprint estimate (bytes) for state vectors and dense/sparse operators."""
    total_dim: int
    state_vector_bytes: int
    dense_operator_bytes: int
    sparse_operator_est_bytes: int
    dense_allowed: bool


class MultiParticleHilbertSpace:
    """
    Tensor-product Hilbert space H_total = H_0 (x) H_1 (x) ... (x) H_{N-1}
    for N distinguishable particles with explicit memory and dimension safeguards.
    """

    DEFAULT_MAX_TOTAL_DIM: int = 2_000_000
    DEFAULT_MAX_DENSE_DIM: int = 2048
    DEFAULT_MAX_STATE_BYTES: int = 256 * 1024 * 1024  # 256 MiB per state vector

    def __init__(
        self,
        particles: Sequence[QuantumParticle],
        max_total_dim: int = DEFAULT_MAX_TOTAL_DIM,
        max_dense_dim: int = DEFAULT_MAX_DENSE_DIM,
        max_state_bytes: int = DEFAULT_MAX_STATE_BYTES
    ):
        if len(particles) == 0:
            raise InvalidPhysicalParameterError("MultiParticleHilbertSpace requires at least 1 particle.")
        seen_ids = set()
        for idx, p in enumerate(particles):
            if not isinstance(p, QuantumParticle):
                raise InvalidPhysicalParameterError(f"Element {idx} is not a QuantumParticle.")
            if p.particle_id in seen_ids:
                raise InvalidPhysicalParameterError(
                    f"Duplicate particle_id '{p.particle_id}'. Each particle must have a unique ID."
                )
            seen_ids.add(p.particle_id)

        self.particles: Tuple[QuantumParticle, ...] = tuple(particles)
        self.num_particles: int = len(self.particles)
        self.dims: Tuple[int, ...] = tuple(int(p.hilbert_dim) for p in self.particles)
        self.max_total_dim = int(max_total_dim)
        self.max_dense_dim = int(max_dense_dim)
        self.max_state_bytes = int(max_state_bytes)

        # Compute product dimension safely using Python arbitrary-precision int before NumPy allocation
        total = 1
        for d in self.dims:
            total *= d
            if total > self.max_total_dim:
                raise ResourceLimitError(
                    f"Composite Hilbert space dimension exceeds max_total_dim={self.max_total_dim:,} "
                    f"(partial product={total:,} for dims={self.dims}). "
                    "Reduce per-particle grid/basis size or raise max_total_dim explicitly."
                )
        self.total_dim: int = total
        if self.total_dim * 16 > self.max_state_bytes:
            raise ResourceLimitError(
                f"Single complex128 state vector requires {self.total_dim * 16:,} bytes, "
                f"exceeding max_state_bytes={self.max_state_bytes:,}."
            )

    def particle_index(self, particle_or_index: Any) -> int:
        """Resolves either an integer index or string particle_id to a validated 0-based index."""
        if isinstance(particle_or_index, str):
            for idx, p in enumerate(self.particles):
                if p.particle_id == particle_or_index:
                    return idx
            raise InvalidPhysicalParameterError(f"Unknown particle_id '{particle_or_index}'.")
        if isinstance(particle_or_index, bool) or not isinstance(particle_or_index, (int, np.integer)):
            raise InvalidPhysicalParameterError(f"Invalid particle selector: {particle_or_index!r}.")
        idx = int(particle_or_index)
        if idx < 0 or idx >= self.num_particles:
            raise InvalidPhysicalParameterError(
                f"Particle index {idx} out of bounds for {self.num_particles}-particle system."
            )
        return idx

    def estimate_memory(self, avg_nnz_per_row: int = 10) -> HilbertMemoryEstimate:
        """Estimates memory footprint of state vectors and dense vs. sparse operators."""
        d = self.total_dim
        state_b = d * 16
        dense_b = d * d * 16
        # CSR: data (16B) + indices (4B) per nnz + indptr (4B) per row
        sparse_b = d * avg_nnz_per_row * 20 + (d + 1) * 4
        return HilbertMemoryEstimate(
            total_dim=d,
            state_vector_bytes=state_b,
            dense_operator_bytes=dense_b,
            sparse_operator_est_bytes=sparse_b,
            dense_allowed=(d <= self.max_dense_dim)
        )

    def require_dense_allowed(self, context: str = "dense matrix allocation") -> None:
        if self.total_dim > self.max_dense_dim:
            est = self.estimate_memory()
            raise ResourceLimitError(
                f"Refusing {context} for total_dim={self.total_dim:,} > max_dense_dim={self.max_dense_dim:,} "
                f"(would allocate {est.dense_operator_bytes / (1024 ** 2):.1f} MiB). "
                "Use sparse operators or matrix-free LinearOperator methods instead."
            )

    def multi_index_to_flat(self, indices: Sequence[int]) -> int:
        """Converts (i_0, i_1, ..., i_{N-1}) to flat index in C/Kronecker order."""
        if len(indices) != self.num_particles:
            raise InvalidPhysicalParameterError(
                f"Expected {self.num_particles} basis indices, got {len(indices)}."
            )
        flat = 0
        for axis, (idx, dim) in enumerate(zip(indices, self.dims)):
            iv = int(idx)
            if iv < 0 or iv >= dim:
                raise InvalidPhysicalParameterError(
                    f"Basis index {iv} out of range [0, {dim - 1}] for particle {axis}."
                )
            flat = flat * dim + iv
        return flat

    def flat_to_multi_index(self, flat_index: int) -> Tuple[int, ...]:
        """Converts flat index in [0, total_dim - 1] back to (i_0, i_1, ..., i_{N-1})."""
        fv = int(flat_index)
        if fv < 0 or fv >= self.total_dim:
            raise InvalidPhysicalParameterError(f"Flat index {fv} out of range [0, {self.total_dim - 1}].")
        return tuple(int(v) for v in np.unravel_index(fv, self.dims))

    def basis_vector(self, indices: Sequence[int]) -> np.ndarray:
        """Returns canonical computational basis ket |i_0, i_1, ..., i_{N-1}>."""
        flat = self.multi_index_to_flat(indices)
        vec = np.zeros(self.total_dim, dtype=np.complex128)
        vec[flat] = 1.0 + 0.0j
        return vec

    def basis_label(self, flat_index: int) -> str:
        multi = self.flat_to_multi_index(flat_index)
        return "|" + ",".join(str(i) for i in multi) + ">"

    def all_spatial_1d(self) -> bool:
        """True iff every particle has a 1D spatial grid and no extra spin tensor factor."""
        return all(
            p.grid is not None and p.spatial_dim == 1 and not p.include_spin_in_hilbert
            for p in self.particles
        )

    def to_dict(self) -> Dict[str, Any]:
        est = self.estimate_memory()
        return {
            "num_particles": self.num_particles,
            "dims": self.dims,
            "total_dim": self.total_dim,
            "state_vector_bytes": est.state_vector_bytes,
            "dense_allowed": est.dense_allowed,
            "particles": [p.to_dict() for p in self.particles]
        }
