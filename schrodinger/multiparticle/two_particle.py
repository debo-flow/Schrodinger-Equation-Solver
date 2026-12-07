"""
Dedicated Two-Particle Quantum System Framework & COM/Relative Coordinates (Milestone 36).

Center-of-Mass & Relative Coordinates:
  - Total mass:          M  = m_1 + m_2
  - Reduced mass:        mu = (m_1 * m_2) / (m_1 + m_2)
  - Center of mass:      R  = (m_1 * r_1 + m_2 * r_2) / M
  - Relative coordinate: r  = r_1 - r_2
  - Inverse transform:   r_1 = R + (m_2 / M) * r,   r_2 = R - (m_1 / M) * r

Separability:
  H(r_1, r_2) separates into H_CM(R) + H_rel(r) ONLY when:
    1. V_12 depends strictly on relative separation r = r_1 - r_2, AND
    2. Either V_ext = 0 for both particles, OR both particles experience harmonic
       traps with the SAME angular frequency omega (0.5 * m_i * omega^2 * r_i^2),
       since 0.5*m_1*w^2*r_1^2 + 0.5*m_2*w^2*r_2^2 = 0.5*M*w^2*R^2 + 0.5*mu*w^2*r^2.
  Arbitrary external potentials or unequal trap frequencies break separation and
  are explicitly flagged as non-separable.
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from .hamiltonian import ExternalPotentialTerm, MultiParticleHamiltonian
from .interactions import HarmonicInteraction, InteractionGraph, NoInteraction, PairInteraction
from .particles import MultiParticleHilbertSpace, QuantumParticle, SpatialGridSpec


@dataclass(frozen=True)
class TwoParticleCoordinates:
    """Mass parameters and exact linear coordinate transforms for two distinguishable particles."""
    m1: float
    m2: float
    total_mass: float
    reduced_mass: float

    @classmethod
    def from_masses(cls, m1: float, m2: float) -> "TwoParticleCoordinates":
        a, b = float(m1), float(m2)
        if not (math.isfinite(a) and a > 0.0 and math.isfinite(b) and b > 0.0):
            raise InvalidPhysicalParameterError(f"Both masses must be finite and > 0. Got m1={m1}, m2={m2}.")
        return cls(m1=a, m2=b, total_mass=a + b, reduced_mass=(a * b) / (a + b))

    def to_com_relative(self, r1: np.ndarray, r2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Maps lab coordinates (r1, r2) -> (R_com, r_rel)."""
        a1 = np.asarray(r1, dtype=np.float64)
        a2 = np.asarray(r2, dtype=np.float64)
        r_com = (self.m1 * a1 + self.m2 * a2) / self.total_mass
        r_rel = a1 - a2
        return r_com, r_rel

    def to_lab(self, r_com: np.ndarray, r_rel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Maps (R_com, r_rel) -> lab coordinates (r1, r2)."""
        rc = np.asarray(r_com, dtype=np.float64)
        rr = np.asarray(r_rel, dtype=np.float64)
        r1 = rc + (self.m2 / self.total_mass) * rr
        r2 = rc - (self.m1 / self.total_mass) * rr
        return r1, r2


@dataclass(frozen=True)
class SeparabilityReport:
    """Explicit analysis of whether H(r1, r2) separates into H_CM(R) + H_rel(r)."""
    is_separable: bool
    reason: str
    com_frequency: Optional[float] = None
    rel_frequency: Optional[float] = None


class TwoParticleSystem:
    """
    Dedicated helper for two distinguishable 1D quantum particles with equal or
    unequal masses, optional harmonic/custom external traps, and pair interactions.
    """

    def __init__(
        self,
        particle_1: QuantumParticle,
        particle_2: QuantumParticle,
        interaction: Optional[PairInteraction] = None,
        omega_1: Optional[float] = None,
        omega_2: Optional[float] = None,
        v_ext_1: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        v_ext_2: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        hbar: float = 1.0
    ):
        self.particle_1 = particle_1
        self.particle_2 = particle_2
        self.coords = TwoParticleCoordinates.from_masses(particle_1.mass, particle_2.mass)
        self.hilbert_space = MultiParticleHilbertSpace([particle_1, particle_2])
        self.interaction: PairInteraction = interaction if interaction is not None else NoInteraction()
        self.omega_1 = float(omega_1) if omega_1 is not None else None
        self.omega_2 = float(omega_2) if omega_2 is not None else None
        self.v_ext_1 = v_ext_1
        self.v_ext_2 = v_ext_2
        self.hbar = float(hbar)

    def check_separability(self) -> SeparabilityReport:
        """
        Determines whether the two-particle Hamiltonian separates into H_CM(R) + H_rel(r)
        without blindly assuming separability for arbitrary external potentials.
        """
        if not self.interaction.is_translation_invariant:
            return SeparabilityReport(
                is_separable=False,
                reason=f"Pair interaction '{self.interaction.name}' is not translation-invariant in (r1 - r2)."
            )

        if self.v_ext_1 is not None or self.v_ext_2 is not None:
            return SeparabilityReport(
                is_separable=False,
                reason="Arbitrary user-defined external potentials generally couple R_CM and r_rel."
            )

        if self.omega_1 is None and self.omega_2 is None:
            return SeparabilityReport(
                is_separable=True,
                reason="No external potentials and translation-invariant pair interaction: exact H = T_CM + H_rel.",
                com_frequency=0.0,
                rel_frequency=(
                    math.sqrt(self.interaction.spring_constant / self.coords.reduced_mass)
                    if isinstance(self.interaction, HarmonicInteraction) and self.interaction.eq_distance == 0.0
                    else None
                )
            )

        if (
            self.omega_1 is not None
            and self.omega_2 is not None
            and math.isclose(self.omega_1, self.omega_2, rel_tol=1e-12, abs_tol=1e-12)
        ):
            w = self.omega_1
            w_rel: Optional[float] = w
            if isinstance(self.interaction, HarmonicInteraction) and self.interaction.eq_distance == 0.0:
                w_rel = math.sqrt(w * w + self.interaction.spring_constant / self.coords.reduced_mass)
            elif not isinstance(self.interaction, NoInteraction):
                w_rel = None
            return SeparabilityReport(
                is_separable=True,
                reason=(
                    f"Equal harmonic trap frequencies (omega_1 = omega_2 = {w:g}) with translation-invariant "
                    "interaction separate identically into H_CM(R) + H_rel(r)."
                ),
                com_frequency=w,
                rel_frequency=w_rel
            )

        return SeparabilityReport(
            is_separable=False,
            reason=(
                f"Unequal harmonic trap frequencies (omega_1={self.omega_1}, omega_2={self.omega_2}) "
                "introduce a cross term proportional to (omega_1^2 - omega_2^2) * R * r."
            )
        )

    def analytical_harmonic_energies(self, num_levels: int = 6) -> Optional[np.ndarray]:
        """
        Exact analytical benchmark energies when the system reduces to two
        independent harmonic normal modes (either non-interacting traps with arbitrary
        omega_1, omega_2, OR equal-omega harmonic traps + zero-offset HarmonicInteraction).
        Returns None when no closed-form harmonic benchmark applies.
        """
        w_a: Optional[float] = None
        w_b: Optional[float] = None

        if isinstance(self.interaction, NoInteraction) and self.omega_1 is not None and self.omega_2 is not None:
            w_a, w_b = self.omega_1, self.omega_2
        else:
            sep = self.check_separability()
            if sep.is_separable and sep.com_frequency is not None and sep.rel_frequency is not None and sep.com_frequency > 0.0:
                w_a, w_b = sep.com_frequency, sep.rel_frequency

        if w_a is None or w_b is None:
            return None

        vals: List[float] = []
        n_cap = max(8, int(num_levels) + 2)
        for n1 in range(n_cap):
            for n2 in range(n_cap):
                vals.append(self.hbar * (w_a * (n1 + 0.5) + w_b * (n2 + 0.5)))
        vals.sort()
        return np.asarray(vals[:int(num_levels)], dtype=np.float64)

    def build_hamiltonian(self, matrix_free: bool = False) -> MultiParticleHamiltonian:
        ext_terms: List[ExternalPotentialTerm] = []
        if self.omega_1 is not None:
            m1, w1 = self.particle_1.mass, self.omega_1
            ext_terms.append(ExternalPotentialTerm(0, lambda x, _m=m1, _w=w1: 0.5 * _m * (_w ** 2) * (x ** 2), label="HO_1"))
        if self.omega_2 is not None:
            m2, w2 = self.particle_2.mass, self.omega_2
            ext_terms.append(ExternalPotentialTerm(1, lambda x, _m=m2, _w=w2: 0.5 * _m * (_w ** 2) * (x ** 2), label="HO_2"))
        if self.v_ext_1 is not None:
            ext_terms.append(ExternalPotentialTerm(0, self.v_ext_1, label="V_ext_1"))
        if self.v_ext_2 is not None:
            ext_terms.append(ExternalPotentialTerm(1, self.v_ext_2, label="V_ext_2"))

        graph = InteractionGraph(self.hilbert_space)
        if not isinstance(self.interaction, NoInteraction):
            graph.add_interaction(0, 1, self.interaction)

        return MultiParticleHamiltonian(
            hilbert_space=self.hilbert_space,
            hbar=self.hbar,
            external_potentials=ext_terms,
            interaction_graph=graph,
            matrix_free=matrix_free
        )
