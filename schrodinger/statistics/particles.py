"""
Identical Particle Framework & Spin-Statistics Classification (Milestone 38).

Scientific Note on Spin & Statistics:
  In 3+1D relativistic quantum field theory, the spin-statistics theorem proves
  that integer-spin particles obey bosonic (symmetric) exchange statistics and
  half-integer-spin particles obey fermionic (antisymmetric) exchange statistics.
  Because the Schrödinger equation is non-relativistic, it does NOT derive this
  theorem; instead, bosonic or fermionic exchange symmetry is imposed as a
  quantum-mechanical postulate on the multi-particle Hilbert space.
  `IdenticalParticleSystem` validates conventional spin-statistics pairings by
  default while allowing advanced users to opt into abstract exchange symmetries
  explicitly labeled as non-conventional.
"""

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import math
from typing import Any, Dict, Optional, Tuple

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.hilbert.memory import MemoryPolicy
from schrodinger.hilbert.space import HilbertSpace, SubsystemSpec
from schrodinger.multiparticle.particles import (
    MultiParticleHilbertSpace,
    QuantumParticle,
    SpatialGridSpec
)
from schrodinger.spin.states import (
    QuantumNumberLike,
    format_half_integer,
    validate_angular_momentum_number
)


class ParticleStatistics(str, Enum):
    """Quantum exchange statistics classification."""
    DISTINGUISHABLE = "distinguishable"
    BOSONIC = "bosonic"
    FERMIONIC = "fermionic"
    ABSTRACT_SYMMETRIC = "abstract_symmetric"
    ABSTRACT_ANTISYMMETRIC = "abstract_antisymmetric"

    @property
    def is_identical(self) -> bool:
        return self != ParticleStatistics.DISTINGUISHABLE

    @property
    def is_symmetric(self) -> bool:
        return self in (ParticleStatistics.BOSONIC, ParticleStatistics.ABSTRACT_SYMMETRIC)

    @property
    def is_antisymmetric(self) -> bool:
        return self in (ParticleStatistics.FERMIONIC, ParticleStatistics.ABSTRACT_ANTISYMMETRIC)


@dataclass(frozen=True)
class SpinStatisticsMetadata:
    """Metadata recording spin, exchange symmetry, and relativistic QFT convention status."""
    spin: Fraction
    spin_label: str
    statistics: ParticleStatistics
    conventional_3d_statistics: ParticleStatistics
    follows_3d_spin_statistics: bool
    note: str

    @classmethod
    def classify(
        cls,
        spin: QuantumNumberLike,
        statistics: Optional[ParticleStatistics] = None,
        allow_nonconventional: bool = False
    ) -> "SpinStatisticsMetadata":
        s_frac = validate_angular_momentum_number(spin, name="spin")
        s_lbl = format_half_integer(s_frac)
        conv = ParticleStatistics.BOSONIC if s_frac.denominator == 1 else ParticleStatistics.FERMIONIC
        chosen = conv if statistics is None else statistics

        if chosen == ParticleStatistics.DISTINGUISHABLE:
            return cls(
                spin=s_frac,
                spin_label=s_lbl,
                statistics=chosen,
                conventional_3d_statistics=conv,
                follows_3d_spin_statistics=True,
                note="Distinguishable particles: no exchange symmetrization constraint imposed."
            )

        if chosen in (ParticleStatistics.BOSONIC, ParticleStatistics.FERMIONIC):
            matches = (chosen == conv)
            if not matches and not allow_nonconventional:
                raise InvalidPhysicalParameterError(
                    f"Spin s={s_lbl} conventionally corresponds to {conv.value} statistics in 3D, "
                    f"not {chosen.value}. Pass statistics=ParticleStatistics.ABSTRACT_SYMMETRIC / "
                    "ABSTRACT_ANTISYMMETRIC or allow_nonconventional=True for abstract models."
                )
            return cls(
                spin=s_frac,
                spin_label=s_lbl,
                statistics=chosen,
                conventional_3d_statistics=conv,
                follows_3d_spin_statistics=matches,
                note=(
                    f"Standard 3D spin-statistics pairing (s={s_lbl} -> {chosen.value}; "
                    "postulated in non-relativistic QM from relativistic QFT)."
                    if matches
                    else f"Non-conventional override: spin s={s_lbl} paired with {chosen.value} exchange."
                )
            )

        # Abstract symmetric / antisymmetric exchange
        matches = (
            (chosen == ParticleStatistics.ABSTRACT_SYMMETRIC and conv == ParticleStatistics.BOSONIC)
            or (chosen == ParticleStatistics.ABSTRACT_ANTISYMMETRIC and conv == ParticleStatistics.FERMIONIC)
        )
        return cls(
            spin=s_frac,
            spin_label=s_lbl,
            statistics=chosen,
            conventional_3d_statistics=conv,
            follows_3d_spin_statistics=matches,
            note=f"Abstract exchange symmetry ({chosen.value}) with spin s={s_lbl}."
        )


class IdenticalParticleSystem:
    """
    Validated configuration for N identical quantum particles sharing identical
    intrinsic mass, spin, charge, and single-particle Hilbert space H_1.

    Bridges directly into Milestone 37's `HilbertSpace` (H_1^{(x)N}) and
    Milestone 36's `MultiParticleHilbertSpace` without duplicating abstractions.
    """

    def __init__(
        self,
        num_particles: int,
        single_particle_space: Optional[HilbertSpace] = None,
        single_particle_dim: Optional[int] = None,
        mass: float = 1.0,
        spin: QuantumNumberLike = 0,
        charge: float = 0.0,
        statistics: Optional[ParticleStatistics] = None,
        particle_type: str = "identical_particle",
        grid: Optional[SpatialGridSpec] = None,
        include_spin_in_hilbert: bool = False,
        allow_nonconventional_statistics: bool = False,
        policy: Optional[MemoryPolicy] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        if isinstance(num_particles, bool) or not isinstance(num_particles, int) or num_particles < 1:
            raise InvalidPhysicalParameterError(f"num_particles must be an integer >= 1. Got: {num_particles!r}.")
        m_val = float(mass)
        if not math.isfinite(m_val) or m_val <= 0.0:
            raise InvalidPhysicalParameterError(f"Particle mass must be finite and > 0. Got: {mass}.")
        q_val = float(charge)
        if not math.isfinite(q_val):
            raise InvalidPhysicalParameterError(f"Particle charge must be finite. Got: {charge}.")

        self.num_particles: int = num_particles
        self.mass: float = m_val
        self.charge: float = q_val
        self.particle_type: str = str(particle_type)
        self.grid: Optional[SpatialGridSpec] = grid
        self.include_spin_in_hilbert: bool = bool(include_spin_in_hilbert)
        self.policy: MemoryPolicy = policy if policy is not None else MemoryPolicy()
        self.metadata: Dict[str, Any] = dict(metadata) if metadata is not None else {}

        self.spin_statistics: SpinStatisticsMetadata = SpinStatisticsMetadata.classify(
            spin=spin,
            statistics=statistics,
            allow_nonconventional=allow_nonconventional_statistics
        )
        self.spin: Fraction = self.spin_statistics.spin
        self.statistics: ParticleStatistics = self.spin_statistics.statistics

        # Resolve single-particle Hilbert space H_1
        spin_dim = int(2 * self.spin + 1)
        if single_particle_space is not None:
            if single_particle_space.num_subsystems != 1:
                # Flatten into a single-particle internal (x) spatial composite descriptor of total_dim
                d1 = single_particle_space.total_dim
                self.single_particle_space = HilbertSpace.atomic(
                    d1,
                    name=single_particle_space.name,
                    space_kind="single_particle_composite",
                    metadata={"internal_dims": single_particle_space.dims},
                    policy=self.policy
                )
            else:
                self.single_particle_space = single_particle_space
            if single_particle_dim is not None and int(single_particle_dim) != self.single_particle_space.total_dim:
                raise InvalidPhysicalParameterError(
                    f"single_particle_dim={single_particle_dim} conflicts with single_particle_space dim "
                    f"{self.single_particle_space.total_dim}."
                )
        elif grid is not None:
            d1 = grid.spatial_hilbert_dim * (spin_dim if include_spin_in_hilbert else 1)
            if single_particle_dim is not None and int(single_particle_dim) != d1:
                raise InvalidPhysicalParameterError(f"single_particle_dim={single_particle_dim} conflicts with grid/spin dim {d1}.")
            self.single_particle_space = HilbertSpace.atomic(
                d1,
                name="H1",
                space_kind="grid_1d_spin" if include_spin_in_hilbert else "grid_1d",
                policy=self.policy
            )
        elif single_particle_dim is not None:
            self.single_particle_space = HilbertSpace.atomic(int(single_particle_dim), name="H1", policy=self.policy)
        else:
            self.single_particle_space = HilbertSpace.atomic(spin_dim, name="H1", space_kind="spin", policy=self.policy)

        self.single_particle_dim: int = self.single_particle_space.total_dim

        # Pauli exclusion check on available single-particle modes for fermions
        if self.statistics.is_antisymmetric and self.num_particles > self.single_particle_dim:
            raise InvalidPhysicalParameterError(
                f"Fermionic system with N={self.num_particles} particles cannot occupy "
                f"only M={self.single_particle_dim} single-particle modes (Pauli exclusion: require N <= M)."
            )

        # Build canonical N-particle tensor-product Hilbert space H_1^{(x)N}
        leaf_spec = self.single_particle_space.subsystems[0]
        subsystems = [
            SubsystemSpec(
                dim=leaf_spec.dim,
                name=f"p{i}",
                basis_labels=leaf_spec.basis_labels,
                space_kind=leaf_spec.space_kind,
                metadata={"particle_slot": i, "identical_type": self.particle_type}
            )
            for i in range(self.num_particles)
        ]
        self.hilbert_space: HilbertSpace = HilbertSpace(
            subsystems,
            name=f"{self.particle_type}[{self.statistics.value}, N={self.num_particles}, d={self.single_particle_dim}]",
            policy=self.policy
        )

    @property
    def physical_subspace_dim(self) -> int:
        """Exact dimension of the physical bosonic, fermionic, or distinguishable Hilbert space."""
        n, m = self.num_particles, self.single_particle_dim
        if self.statistics.is_symmetric:
            return math.comb(m + n - 1, n)
        if self.statistics.is_antisymmetric:
            return math.comb(m, n)
        return m ** n

    def to_multiparticle_hilbert_space(self) -> MultiParticleHilbertSpace:
        """Creates an equivalent Milestone 36 `MultiParticleHilbertSpace` of N identical `QuantumParticle`s."""
        particles = [
            QuantumParticle(
                particle_id=f"p{i}",
                particle_type=self.particle_type,
                mass=self.mass,
                spin=self.spin,
                charge=self.charge,
                grid=self.grid,
                hilbert_dim=None if self.grid is not None else self.single_particle_dim,
                include_spin_in_hilbert=self.include_spin_in_hilbert,
                metadata={"statistics": self.statistics.value}
            )
            for i in range(self.num_particles)
        ]
        return MultiParticleHilbertSpace(
            particles,
            max_total_dim=self.policy.max_total_dim,
            max_state_bytes=self.policy.max_state_bytes
        )

    @classmethod
    def validate_identical_multiparticle_space(cls, mp_space: MultiParticleHilbertSpace) -> None:
        """Validates that all particles in a `MultiParticleHilbertSpace` share identical intrinsic properties."""
        ref = mp_space.particles[0]
        for p in mp_space.particles[1:]:
            if not (
                math.isclose(p.mass, ref.mass, rel_tol=1e-12, abs_tol=1e-12)
                and p.spin == ref.spin
                and math.isclose(p.charge, ref.charge, rel_tol=1e-12, abs_tol=1e-12)
                and p.hilbert_dim == ref.hilbert_dim
                and p.grid == ref.grid
                and p.include_spin_in_hilbert == ref.include_spin_in_hilbert
            ):
                raise InvalidPhysicalParameterError(
                    f"Particles '{ref.particle_id}' and '{p.particle_id}' have incompatible intrinsic "
                    "properties (mass, spin, charge, grid, or Hilbert dimension) and cannot be treated as identical."
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_particles": self.num_particles,
            "single_particle_dim": self.single_particle_dim,
            "full_tensor_dim": self.hilbert_space.total_dim,
            "physical_subspace_dim": self.physical_subspace_dim,
            "mass": self.mass,
            "spin": self.spin_statistics.spin_label,
            "charge": self.charge,
            "statistics": self.statistics.value,
            "follows_3d_spin_statistics": self.spin_statistics.follows_3d_spin_statistics,
            "spin_statistics_note": self.spin_statistics.note
        }
