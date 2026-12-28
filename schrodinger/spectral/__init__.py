"""
Spectral Methods & Fourier-Based Quantum Solver (Milestone 26, v1.1.0).

Provides periodic Fourier grids, complex-preserving FFT operations, spectral
differentiation, matrix-free Fourier kinetic and Hamiltonian operators, iterative
spectral eigenvalue solvers, split-operator Fourier time evolution, FDM-vs-spectral
convergence analysis, analytical benchmarks, and visualization integration.
"""

from .grid import (
    HBAR_SI,
    FourierFrequencyGrid,
    FourierGrid,
    SpectralGridManager
)
from .fft_engine import (
    FFTRoundtripReport,
    FourierTransformEngine
)
from .differentiation import (
    DerivativeValidationResult,
    SpectralDifferentiationEngine
)
from .operators import (
    PeriodicCompatibilityReport,
    PeriodicCompatibilityValidator,
    FourierKineticOperator,
    SpectralHamiltonian
)
from .solver import (
    SpectralWavefunction,
    SpectralSolverConfig,
    SpectralEigenvalueResult,
    SpectralEigenvalueSolver
)
from .dynamics import (
    SpectralEvolutionConfig,
    SpectralEvolutionResult,
    FourierTimeEvolutionSolver
)
from .benchmarks import (
    PeriodicHarmonicPotential,
    PeriodicCosinePotential,
    exact_mathieu_periodic_energies,
    exact_periodic_free_particle_energies,
    MethodComparisonRecord,
    ConvergenceStudyReport,
    SpectralConvergenceAnalyzer,
    SpectralBenchmarkResult,
    SpectralBenchmarkSuite
)
from .engine import SpectralMethodEngine

__all__ = [
    "HBAR_SI",
    "FourierFrequencyGrid",
    "FourierGrid",
    "SpectralGridManager",
    "FFTRoundtripReport",
    "FourierTransformEngine",
    "DerivativeValidationResult",
    "SpectralDifferentiationEngine",
    "PeriodicCompatibilityReport",
    "PeriodicCompatibilityValidator",
    "FourierKineticOperator",
    "SpectralHamiltonian",
    "SpectralWavefunction",
    "SpectralSolverConfig",
    "SpectralEigenvalueResult",
    "SpectralEigenvalueSolver",
    "SpectralEvolutionConfig",
    "SpectralEvolutionResult",
    "FourierTimeEvolutionSolver",
    "PeriodicHarmonicPotential",
    "PeriodicCosinePotential",
    "exact_mathieu_periodic_energies",
    "exact_periodic_free_particle_energies",
    "MethodComparisonRecord",
    "ConvergenceStudyReport",
    "SpectralConvergenceAnalyzer",
    "SpectralBenchmarkResult",
    "SpectralBenchmarkSuite",
    "SpectralMethodEngine"
]
