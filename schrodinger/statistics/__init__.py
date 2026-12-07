"""
Identical Particles & Quantum Statistics Engine (Milestone 38, v2.3.0).

Integrates with Milestone 36 (`schrodinger.multiparticle`) and Milestone 37
(`schrodinger.hilbert`) to provide identical-particle systems, symmetric-group
S_N permutations, bosonic symmetrization, fermionic antisymmetrization, Slater
determinants, Ryser bosonic permanents, occupation-number Fock bases, second-
quantization creation/annihilation operators, symmetry-verified Hamiltonians,
and identical-particle observables & density matrices.
"""

from .particles import (
    ParticleStatistics,
    SpinStatisticsMetadata,
    IdenticalParticleSystem
)
from .permutation import (
    Permutation,
    ExchangeValidationReport,
    PermutationEngine
)
from .symmetrization import (
    SymmetrizationResult,
    SymmetrizationEngine
)
from .determinant_permanent import (
    ryser_permanent,
    SlaterDeterminant,
    BosonicPermanent
)
from .occupation import (
    FockState,
    OccupationBasis
)
from .second_quantization import (
    AlgebraValidationReport,
    SecondQuantizationEngine
)
from .hamiltonians import (
    HamiltonianSymmetryReport,
    IdenticalParticleHamiltonian,
    FockSpaceHamiltonian
)
from .observables import (
    IdenticalDensityMatrixReport,
    IdenticalParticleObservables
)
from .benchmarks import (
    StatisticsBenchmarkRecord,
    StatisticsBenchmarkSuite
)
from .engine import (
    QuantumStatisticsEngine
)

__all__ = [
    "ParticleStatistics",
    "SpinStatisticsMetadata",
    "IdenticalParticleSystem",
    "Permutation",
    "ExchangeValidationReport",
    "PermutationEngine",
    "SymmetrizationResult",
    "SymmetrizationEngine",
    "ryser_permanent",
    "SlaterDeterminant",
    "BosonicPermanent",
    "FockState",
    "OccupationBasis",
    "AlgebraValidationReport",
    "SecondQuantizationEngine",
    "HamiltonianSymmetryReport",
    "IdenticalParticleHamiltonian",
    "FockSpaceHamiltonian",
    "IdenticalDensityMatrixReport",
    "IdenticalParticleObservables",
    "StatisticsBenchmarkRecord",
    "StatisticsBenchmarkSuite",
    "QuantumStatisticsEngine"
]
