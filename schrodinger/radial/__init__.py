"""
Radial Schrödinger Equation & Spherical Coordinate Solver (Milestone 30, v1.5.0).

Solves 3D central-potential Schrödinger problems via separation of variables:
    Psi_{nlm}(r, theta, phi) = R_{nl}(r) Y_l^m(theta, phi),   u_{nl}(r) = r R_{nl}(r)
    [-hbar^2/(2m) d^2/dr^2 + hbar^2 l(l+1)/(2m r^2) + V(r)] u_{nl}(r) = E_{nl} u_{nl}(r)
with exact origin regularity u(0) = 0, radial probability P(r) = |u(r)|^2 = r^2 |R(r)|^2,
FDM/FEM/AMR solver integration, spherical harmonics, and analytical benchmarks.
"""

from .coordinates import (
    SphericalCoordinates,
    SphericalCoordinateSystem,
    SphericalCoordinateEngine,
    SphericalGrid,
    SphericalIntegrationEngine
)
from .grid import (
    RadialGridQuality,
    RadialGrid,
    RadialMesh,
    RadialGridAnalyzer,
    RadialGridManager
)
from .angular import (
    AngularMomentumState,
    AngularMomentumEngine,
    CentrifugalPotential,
    SphericalHarmonicEngine
)
from .potentials import (
    RadialPotentialMetadata,
    RadialPotential,
    FreeRadialPotential,
    SphericalInfiniteWell,
    SphericalFiniteWell,
    HarmonicOscillator3DRadial,
    CoulombRadialPotential,
    YukawaRadialPotential,
    SphericalBarrierPotential,
    RadialDoubleWellPotential,
    RadialPotentialLibrary
)
from .hamiltonian import (
    RadialBoundaryConfig,
    RadialHamiltonian,
    RadialWavefunction,
    FullWavefunction3D,
    FullWavefunctionReconstructor
)
from .solvers import (
    RadialSolverConfig,
    RadialEigenvalueResult,
    RadialFDMSolver,
    RadialFEMSolver,
    RadialAdaptiveSolver,
    RadialEigenvalueSolver
)
from .analysis import (
    EffectivePotentialProfile,
    CentralPotentialAnalyzer,
    RadialBenchmarkRecord,
    RadialBenchmarkSuite,
    RadialVerificationReport,
    RadialVerificationEngine,
    exact_hydrogen_energy,
    exact_hydrogen_radial_wavefunction,
    exact_3d_harmonic_oscillator_energy,
    spherical_bessel_zeros,
    exact_spherical_infinite_well_energies
)
from .engine import RadialQuantumEngine

__all__ = [
    "SphericalCoordinates",
    "SphericalCoordinateSystem",
    "SphericalCoordinateEngine",
    "SphericalGrid",
    "SphericalIntegrationEngine",
    "RadialGridQuality",
    "RadialGrid",
    "RadialMesh",
    "RadialGridAnalyzer",
    "RadialGridManager",
    "AngularMomentumState",
    "AngularMomentumEngine",
    "CentrifugalPotential",
    "SphericalHarmonicEngine",
    "RadialPotentialMetadata",
    "RadialPotential",
    "FreeRadialPotential",
    "SphericalInfiniteWell",
    "SphericalFiniteWell",
    "HarmonicOscillator3DRadial",
    "CoulombRadialPotential",
    "YukawaRadialPotential",
    "SphericalBarrierPotential",
    "RadialDoubleWellPotential",
    "RadialPotentialLibrary",
    "RadialBoundaryConfig",
    "RadialHamiltonian",
    "RadialWavefunction",
    "FullWavefunction3D",
    "FullWavefunctionReconstructor",
    "RadialSolverConfig",
    "RadialEigenvalueResult",
    "RadialFDMSolver",
    "RadialFEMSolver",
    "RadialAdaptiveSolver",
    "RadialEigenvalueSolver",
    "EffectivePotentialProfile",
    "CentralPotentialAnalyzer",
    "RadialBenchmarkRecord",
    "RadialBenchmarkSuite",
    "RadialVerificationReport",
    "RadialVerificationEngine",
    "exact_hydrogen_energy",
    "exact_hydrogen_radial_wavefunction",
    "exact_3d_harmonic_oscillator_energy",
    "spherical_bessel_zeros",
    "exact_spherical_infinite_well_energies",
    "RadialQuantumEngine"
]
