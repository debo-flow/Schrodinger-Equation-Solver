"""
Quantum Scattering & Partial Wave Analysis Engine (Milestone 35, v2.0.0).

Extends the Schrödinger Equation Solver to positive-energy (E > 0) quantum
scattering from central short-range potentials and dedicated long-range
Coulomb scattering, reusing Milestone 30's `RadialPotential` architecture,
Milestone 31/34 angular momentum systems, and Milestone 20's `PlotManager`.
"""

from .foundation import (
    ScatteringUnitSystem,
    CrossSectionUnit,
    ScatteringConstants,
    ScatteringKinematics,
    convert_cross_section
)
from .potentials import (
    ScatteringPotential,
    FreeScatteringPotential,
    SphericalWellScatteringPotential,
    SphericalBarrierPotential,
    GaussianScatteringPotential,
    YukawaScatteringPotential,
    ScreenedCoulombScatteringPotential,
    RegularizedCoulombPotential,
    CallableScatteringPotential,
    wrap_radial_potential_for_scattering
)
from .bessel import SphericalBesselEngine
from .radial_solver import (
    MatchingMethod,
    RadialScatteringConfig,
    PartialWaveRadialResult,
    RadialScatteringSolver
)
from .analysis import (
    ConvergenceStatus,
    PartialWaveSMatrix,
    ScatteringConvergenceReport,
    ScatteringAnalysisResult,
    ScatteringAnalyzer
)
from .resonances import (
    ResonanceClassification,
    ResonanceCandidate,
    ResonanceScanResult,
    ResonanceAnalyzer
)
from .coulomb import (
    CoulombScatteringResult,
    ScreenedVsCoulombComparison,
    CoulombScatteringEngine
)
from .spin_channels import (
    SpinChannelSpec,
    CoupledChannelPotential,
    ChannelSMatrix,
    SpinDependentScatteringFoundation
)
from .engine import (
    QuantumScatteringSystem,
    QuantumScatteringEngine
)

__all__ = [
    "ScatteringUnitSystem",
    "CrossSectionUnit",
    "ScatteringConstants",
    "ScatteringKinematics",
    "convert_cross_section",
    "ScatteringPotential",
    "FreeScatteringPotential",
    "SphericalWellScatteringPotential",
    "SphericalBarrierPotential",
    "GaussianScatteringPotential",
    "YukawaScatteringPotential",
    "ScreenedCoulombScatteringPotential",
    "RegularizedCoulombPotential",
    "CallableScatteringPotential",
    "wrap_radial_potential_for_scattering",
    "SphericalBesselEngine",
    "MatchingMethod",
    "RadialScatteringConfig",
    "PartialWaveRadialResult",
    "RadialScatteringSolver",
    "ConvergenceStatus",
    "PartialWaveSMatrix",
    "ScatteringConvergenceReport",
    "ScatteringAnalysisResult",
    "ScatteringAnalyzer",
    "ResonanceClassification",
    "ResonanceCandidate",
    "ResonanceScanResult",
    "ResonanceAnalyzer",
    "CoulombScatteringResult",
    "ScreenedVsCoulombComparison",
    "CoulombScatteringEngine",
    "SpinChannelSpec",
    "CoupledChannelPotential",
    "ChannelSMatrix",
    "SpinDependentScatteringFoundation",
    "QuantumScatteringSystem",
    "QuantumScatteringEngine"
]
