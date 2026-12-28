"""Quantum Scattering & Partial Wave Analysis Engine (1D Tunneling + 3D Partial Waves)."""
from .foundation import ScatteringUnitSystem, CrossSectionUnit, ScatteringConstants, ScatteringKinematics, convert_cross_section
from .potentials import (
    ScatteringPotential, FreeScatteringPotential, SphericalWellScatteringPotential,
    SphericalBarrierPotential, GaussianScatteringPotential, YukawaScatteringPotential,
    ScreenedCoulombScatteringPotential, RegularizedCoulombPotential, CallableScatteringPotential,
    wrap_radial_potential_for_scattering,
)
from .bessel import SphericalBesselEngine
from .radial_solver import MatchingMethod, RadialScatteringConfig, PartialWaveRadialResult, RadialScatteringSolver
from .analysis import ConvergenceStatus, PartialWaveSMatrix, ScatteringConvergenceReport, ScatteringAnalysisResult, ScatteringAnalyzer
from .resonances import ResonanceClassification, ResonanceCandidate, ResonanceScanResult, ResonanceAnalyzer as PartialWaveResonanceAnalyzer
from .coulomb import CoulombScatteringResult, ScreenedVsCoulombComparison, CoulombScatteringEngine
from .spin_channels import SpinChannelSpec, CoupledChannelPotential, ChannelSMatrix, SpinDependentScatteringFoundation
from .engine import QuantumScatteringSystem, QuantumScatteringEngine
from .scattering_states import ScatteringState, ScatteringStateBuilder
from .transfer_matrix import PotentialSlab, TransferMatrixStabilityReport, TransferMatrixResult, TransferMatrixEngine
from .transmission import TransmissionCalculator
from .reflection import ReflectionCalculator
from .scattering_engine import ScatteringConfig, ScatteringEngine
from .tunneling_engine import TunnelingResult, TunnelingSweepResult, TunnelingEngine
from .resonance_analysis import ResonancePeak, ReflectionRegion, ResonanceAnalysisReport, ResonanceAnalyzer as TunnelingResonanceAnalyzer

class ResonanceAnalyzer(TunnelingResonanceAnalyzer, PartialWaveResonanceAnalyzer):
    """Unified resonance analyzer supporting both 1D tunneling and 3D partial-wave scattering."""
