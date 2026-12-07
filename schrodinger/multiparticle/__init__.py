"""
Multi-Particle Quantum System Framework (Milestone 36, v2.1.0).

Extends the Schrödinger Equation Solver to N-particle distinguishable quantum
systems with tensor-product Hilbert spaces, sparse and matrix-free operators,
pairwise interactions, center-of-mass/relative coordinates, reduced density
matrices, particle exchange foundations, and PlotManager visualizations.
"""

from .particles import (
    SpatialGridSpec,
    QuantumParticle,
    HilbertMemoryEstimate,
    MultiParticleHilbertSpace
)
from .states import (
    MultiParticleState
)
from .operators import (
    MultiParticleOperator
)
from .interactions import (
    PairInteraction,
    NoInteraction,
    HarmonicInteraction,
    GaussianInteraction,
    FiniteRangeInteraction,
    SoftCoreInteraction,
    CoulombPairInteraction,
    CallablePairInteraction,
    InteractionEdge,
    InteractionGraph
)
from .hamiltonian import (
    ExternalPotentialTerm,
    MultiParticleHamiltonian
)
from .two_particle import (
    TwoParticleCoordinates,
    SeparabilityReport,
    TwoParticleSystem
)
from .observables import (
    ObservableExpectation,
    MultiParticleObservables
)
from .density_matrix import (
    ReducedDensityMatrixReport,
    MultiParticleDensityMatrix
)
from .exchange import (
    ExchangeSymmetryType,
    ExchangeSymmetryReport,
    ParticleExchangeEngine
)
from .simulation import (
    MultiParticleSolverConfig,
    MultiParticleResult,
    MultiParticleSystem,
    MultiParticleEngine
)

__all__ = [
    "SpatialGridSpec",
    "QuantumParticle",
    "HilbertMemoryEstimate",
    "MultiParticleHilbertSpace",
    "MultiParticleState",
    "MultiParticleOperator",
    "PairInteraction",
    "NoInteraction",
    "HarmonicInteraction",
    "GaussianInteraction",
    "FiniteRangeInteraction",
    "SoftCoreInteraction",
    "CoulombPairInteraction",
    "CallablePairInteraction",
    "InteractionEdge",
    "InteractionGraph",
    "ExternalPotentialTerm",
    "MultiParticleHamiltonian",
    "TwoParticleCoordinates",
    "SeparabilityReport",
    "TwoParticleSystem",
    "ObservableExpectation",
    "MultiParticleObservables",
    "ReducedDensityMatrixReport",
    "MultiParticleDensityMatrix",
    "ExchangeSymmetryType",
    "ExchangeSymmetryReport",
    "ParticleExchangeEngine",
    "MultiParticleSolverConfig",
    "MultiParticleResult",
    "MultiParticleSystem",
    "MultiParticleEngine"
]
