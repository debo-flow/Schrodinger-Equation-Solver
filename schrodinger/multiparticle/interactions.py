"""
Reusable Particle Interaction Framework & Pairwise Interaction Graph (Milestone 36).

Central pair interactions V_ij(r_i, r_j) = V(|r_i - r_j|) supported:
  - NoInteraction
  - HarmonicInteraction     : 0.5 * k * (|r_i - r_j| - r_eq)^2
  - GaussianInteraction     : strength * exp(-(|r_i - r_j| / width)^2)
  - FiniteRangeInteraction  : strength for |r_i - r_j| <= range_radius else 0
  - SoftCoreInteraction     : coupling / sqrt(|r_i - r_j|^2 + softening^2)  (explicitly softened)
  - CoulombPairInteraction  : coupling / |r_i - r_j|  (strictly preserves singularity; NEVER silently regularized)
  - CallablePairInteraction : user-defined pairwise function V(r_i, r_j)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, InvalidPotentialError
from .particles import MultiParticleHilbertSpace


class PairInteraction(ABC):
    """Abstract base class for pairwise two-particle interactions V_ij(r_i, r_j)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable interaction descriptor."""

    @property
    def is_translation_invariant(self) -> bool:
        """True iff V_ij depends strictly on relative separation r_i - r_j."""
        return True

    @property
    def is_singular_at_coincidence(self) -> bool:
        """True iff V_ij diverges when r_i == r_j."""
        return False

    @abstractmethod
    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        """Evaluates V_ij(r_i, r_j) elementwise on broadcastable coordinate arrays."""


class NoInteraction(PairInteraction):
    """Zero pairwise interaction V_ij = 0."""

    @property
    def name(self) -> str:
        return "NoInteraction"

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        ri, rj = np.broadcast_arrays(np.asarray(r_i, dtype=np.float64), np.asarray(r_j, dtype=np.float64))
        return np.zeros_like(ri, dtype=np.float64)


class HarmonicInteraction(PairInteraction):
    """Harmonic spring coupling V_ij = 0.5 * spring_constant * (|r_i - r_j| - eq_distance)^2."""

    def __init__(self, spring_constant: float = 1.0, eq_distance: float = 0.0):
        k = float(spring_constant)
        r0 = float(eq_distance)
        if not math.isfinite(k) or k < 0.0:
            raise InvalidPotentialError(f"Harmonic spring_constant must be finite and >= 0. Got: {spring_constant}.")
        if not math.isfinite(r0) or r0 < 0.0:
            raise InvalidPotentialError(f"eq_distance must be finite and >= 0. Got: {eq_distance}.")
        self.spring_constant = k
        self.eq_distance = r0

    @property
    def name(self) -> str:
        return f"HarmonicInteraction(k={self.spring_constant:g}, r0={self.eq_distance:g})"

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        dist = np.abs(np.asarray(r_i, dtype=np.float64) - np.asarray(r_j, dtype=np.float64))
        return 0.5 * self.spring_constant * ((dist - self.eq_distance) ** 2)


class GaussianInteraction(PairInteraction):
    """Smooth Gaussian pair potential V_ij = strength * exp(-(|r_i - r_j| / width)^2)."""

    def __init__(self, strength: float = 2.0, width: float = 1.0):
        s, w = float(strength), float(width)
        if not math.isfinite(s):
            raise InvalidPotentialError(f"Gaussian strength must be finite. Got: {strength}.")
        if not math.isfinite(w) or w <= 0.0:
            raise InvalidPotentialError(f"Gaussian width must be finite and > 0. Got: {width}.")
        self.strength = s
        self.width = w

    @property
    def name(self) -> str:
        return f"GaussianInteraction(g={self.strength:g}, a={self.width:g})"

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        diff = np.asarray(r_i, dtype=np.float64) - np.asarray(r_j, dtype=np.float64)
        return self.strength * np.exp(-((diff / self.width) ** 2))


class FiniteRangeInteraction(PairInteraction):
    """Finite-range step interaction V_ij = strength for |r_i - r_j| <= range_radius else 0."""

    def __init__(self, strength: float = 2.0, range_radius: float = 1.0):
        s, r_cut = float(strength), float(range_radius)
        if not math.isfinite(s):
            raise InvalidPotentialError("FiniteRangeInteraction strength must be finite.")
        if not math.isfinite(r_cut) or r_cut <= 0.0:
            raise InvalidPotentialError("FiniteRangeInteraction range_radius must be finite and > 0.")
        self.strength = s
        self.range_radius = r_cut

    @property
    def name(self) -> str:
        return f"FiniteRangeInteraction(V0={self.strength:g}, R={self.range_radius:g})"

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        dist = np.abs(np.asarray(r_i, dtype=np.float64) - np.asarray(r_j, dtype=np.float64))
        return np.where(dist <= self.range_radius, self.strength, 0.0)


class SoftCoreInteraction(PairInteraction):
    """
    Explicitly softened 1D/quasi-1D Coulomb model:
        V_ij = coupling / sqrt((r_i - r_j)^2 + softening^2).
    Used when physical transverse confinement justifies a non-singular soft core.
    """

    def __init__(self, coupling: float = 1.0, softening: float = 0.5):
        g, a = float(coupling), float(softening)
        if not math.isfinite(g):
            raise InvalidPotentialError("SoftCoreInteraction coupling must be finite.")
        if not math.isfinite(a) or a <= 0.0:
            raise InvalidPotentialError("SoftCoreInteraction softening must be finite and > 0.")
        self.coupling = g
        self.softening = a

    @property
    def name(self) -> str:
        return f"SoftCoreInteraction(g={self.coupling:g}, a={self.softening:g})"

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        diff = np.asarray(r_i, dtype=np.float64) - np.asarray(r_j, dtype=np.float64)
        return self.coupling / np.sqrt(diff * diff + self.softening * self.softening)


class CoulombPairInteraction(PairInteraction):
    """
    Exact unsoftened pairwise Coulomb interaction V_ij = coupling / |r_i - r_j|.
    NEVER silently regularized: raises InvalidPotentialError if evaluated at r_i == r_j.
    Requires staggered/non-coincident grids or explicit SoftCoreInteraction in 1D.
    """

    def __init__(self, coupling: float = 1.0):
        g = float(coupling)
        if not math.isfinite(g):
            raise InvalidPotentialError("CoulombPairInteraction coupling must be finite.")
        self.coupling = g

    @property
    def name(self) -> str:
        return f"CoulombPairInteraction(g={self.coupling:g})"

    @property
    def is_singular_at_coincidence(self) -> bool:
        return True

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        dist = np.abs(np.asarray(r_i, dtype=np.float64) - np.asarray(r_j, dtype=np.float64))
        if np.any(dist <= 0.0):
            raise InvalidPotentialError(
                "CoulombPairInteraction evaluated at coincident particle coordinates r_i == r_j "
                "(1/|r_i - r_j| singularity is strictly preserved and never silently softened). "
                "Use staggered grids or explicitly choose SoftCoreInteraction."
            )
        return self.coupling / dist


class CallablePairInteraction(PairInteraction):
    """User-defined pairwise interaction V_ij(r_i, r_j)."""

    def __init__(
        self,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        label: str = "UserPairInteraction",
        translation_invariant: bool = False
    ):
        if not callable(func):
            raise InvalidPotentialError("func must be callable(r_i, r_j).")
        self._func = func
        self._label = str(label)
        self._trans_inv = bool(translation_invariant)

    @property
    def name(self) -> str:
        return self._label

    @property
    def is_translation_invariant(self) -> bool:
        return self._trans_inv

    def evaluate_pair(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        ri, rj = np.broadcast_arrays(np.asarray(r_i, dtype=np.float64), np.asarray(r_j, dtype=np.float64))
        vals = np.asarray(self._func(ri, rj), dtype=np.float64)
        if vals.shape != ri.shape or not np.all(np.isfinite(vals)):
            raise InvalidPotentialError(f"Interaction '{self._label}' returned non-finite values or wrong shape.")
        return vals


@dataclass(frozen=True)
class InteractionEdge:
    """Directed-canonical undirected pairwise interaction edge (i < j) in an N-particle graph."""
    particle_i: int
    particle_j: int
    interaction: PairInteraction


class InteractionGraph:
    """Validated pairwise interaction graph over N registered quantum particles."""

    def __init__(self, hilbert_space: MultiParticleHilbertSpace):
        self.hilbert_space = hilbert_space
        self._edges: List[InteractionEdge] = []

    def add_interaction(self, particle_a: Any, particle_b: Any, interaction: PairInteraction) -> InteractionEdge:
        ia = self.hilbert_space.particle_index(particle_a)
        ib = self.hilbert_space.particle_index(particle_b)
        if ia == ib:
            raise InvalidPhysicalParameterError(
                f"Self-interaction on particle {ia} is invalid; pair interactions require two distinct particles."
            )
        if not isinstance(interaction, PairInteraction):
            raise InvalidPotentialError("interaction must inherit from PairInteraction.")
        i_low, j_high = (ia, ib) if ia < ib else (ib, ia)
        edge = InteractionEdge(particle_i=i_low, particle_j=j_high, interaction=interaction)
        self._edges.append(edge)
        return edge

    @property
    def edges(self) -> Tuple[InteractionEdge, ...]:
        return tuple(self._edges)

    def interactions_for_pair(self, particle_a: Any, particle_b: Any) -> Tuple[PairInteraction, ...]:
        ia = self.hilbert_space.particle_index(particle_a)
        ib = self.hilbert_space.particle_index(particle_b)
        i_low, j_high = (ia, ib) if ia < ib else (ib, ia)
        return tuple(e.interaction for e in self._edges if e.particle_i == i_low and e.particle_j == j_high)

    def adjacency_summary(self) -> Dict[str, List[str]]:
        adj: Dict[str, List[str]] = {p.particle_id: [] for p in self.hilbert_space.particles}
        for e in self._edges:
            id_i = self.hilbert_space.particles[e.particle_i].particle_id
            id_j = self.hilbert_space.particles[e.particle_j].particle_id
            adj[id_i].append(f"{id_j} ({e.interaction.name})")
            adj[id_j].append(f"{id_i} ({e.interaction.name})")
        return adj
