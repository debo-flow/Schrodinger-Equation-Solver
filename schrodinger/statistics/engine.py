"""
Unified Public Facade: `QuantumStatisticsEngine` (Milestone 38, v2.3.0).

Integrates `IdenticalParticleSystem`, `PermutationEngine`, `SymmetrizationEngine`,
`SlaterDeterminant`, `BosonicPermanent`, `OccupationBasis`, `SecondQuantizationEngine`,
`IdenticalParticleHamiltonian`, `FockSpaceHamiltonian`, `IdenticalParticleObservables`,
and `StatisticsBenchmarkSuite`.
"""

from .benchmarks import StatisticsBenchmarkSuite
from .determinant_permanent import BosonicPermanent, SlaterDeterminant, ryser_permanent
from .hamiltonians import FockSpaceHamiltonian, IdenticalParticleHamiltonian
from .observables import IdenticalParticleObservables
from .occupation import FockState, OccupationBasis
from .particles import IdenticalParticleSystem, ParticleStatistics, SpinStatisticsMetadata
from .permutation import Permutation, PermutationEngine
from .second_quantization import SecondQuantizationEngine
from .symmetrization import SymmetrizationEngine


class QuantumStatisticsEngine:
    """Top-level unified facade for identical particles & quantum statistics."""

    statistics = ParticleStatistics
    spin_metadata = SpinStatisticsMetadata
    system = IdenticalParticleSystem
    permutation = Permutation
    permutations = PermutationEngine
    symmetrization = SymmetrizationEngine
    slater_determinant = SlaterDeterminant
    bosonic_permanent = BosonicPermanent
    ryser_permanent = staticmethod(ryser_permanent)
    fock_state = FockState
    occupation_basis = OccupationBasis
    second_quantization = SecondQuantizationEngine
    first_quantized_hamiltonian = IdenticalParticleHamiltonian
    fock_hamiltonian = FockSpaceHamiltonian
    observables = IdenticalParticleObservables
    benchmarks = StatisticsBenchmarkSuite
