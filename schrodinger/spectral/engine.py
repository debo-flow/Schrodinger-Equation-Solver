"""High-level facade integrating all Milestone 26 spectral methods components."""

from typing import Any, Dict, Literal, Optional, Sequence, Union
import numpy as np

from schrodinger.numerical.grid import Precision
from .grid import FourierGrid, SpectralGridManager
from .fft_engine import FourierTransformEngine
from .differentiation import SpectralDifferentiationEngine
from .operators import FourierKineticOperator, PotentialLike, SpectralHamiltonian
from .solver import SpectralEigenvalueResult, SpectralEigenvalueSolver, SpectralSolverConfig
from .dynamics import (
    FourierTimeEvolutionSolver,
    SpectralEvolutionConfig,
    SpectralEvolutionResult,
    TimeDependentPotentialFn
)
from .benchmarks import ConvergenceStudyReport, SpectralBenchmarkSuite, SpectralConvergenceAnalyzer


class SpectralMethodEngine:
    """Unified entry point for Fourier spectral grids, derivatives, TISE, TDSE, and benchmarks."""

    def __init__(
        self,
        x_min: float = 0.0,
        x_max: float = 2.0 * np.pi,
        points: int = 64,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        precision: Precision = Precision.FLOAT64
    ):
        self.grid = SpectralGridManager.create_periodic_grid(x_min, x_max, points, precision=precision)
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = hbar
        self.fft = FourierTransformEngine
        self.differentiation = SpectralDifferentiationEngine
        self.kinetic = FourierKineticOperator(self.grid, mass=self.mass, unit_system=unit_system, hbar=hbar)

    def build_hamiltonian(
        self,
        potential: PotentialLike,
        strict_periodicity: bool = True,
        allow_nonperiodic_with_warning: bool = False,
        allow_complex_potential: bool = False
    ) -> SpectralHamiltonian:
        return SpectralHamiltonian(
            grid=self.grid,
            potential=potential,
            mass=self.mass,
            unit_system=self.unit_system,
            hbar=self.hbar,
            strict_periodicity=strict_periodicity,
            allow_nonperiodic_with_warning=allow_nonperiodic_with_warning,
            allow_complex_potential=allow_complex_potential
        )

    def solve_eigenstates(
        self,
        potential: PotentialLike,
        num_eigenvalues: int = 5,
        method: Literal["auto", "matrix_free_eigsh", "lobpcg", "galerkin"] = "auto",
        tolerance: float = 1e-10,
        strict_periodicity: bool = True,
        allow_nonperiodic_with_warning: bool = False
    ) -> SpectralEigenvalueResult:
        ham = self.build_hamiltonian(
            potential,
            strict_periodicity=strict_periodicity,
            allow_nonperiodic_with_warning=allow_nonperiodic_with_warning
        )
        cfg = SpectralSolverConfig(num_eigenvalues=num_eigenvalues, method=method, tolerance=tolerance)
        return SpectralEigenvalueSolver(cfg).solve(ham)

    def propagate_wavepacket(
        self,
        psi0: np.ndarray,
        potential: Union[PotentialLike, TimeDependentPotentialFn],
        dt: float = 5e-3,
        t_end: float = 1.0,
        save_every: int = 10,
        is_time_dependent: bool = False
    ) -> SpectralEvolutionResult:
        solver = FourierTimeEvolutionSolver(
            self.grid, mass=self.mass, unit_system=self.unit_system, hbar=self.hbar
        )
        cfg = SpectralEvolutionConfig(dt=dt, t_end=t_end, save_every=save_every)
        return solver.propagate(psi0, potential, config=cfg, is_time_dependent=is_time_dependent)

    @staticmethod
    def run_analytical_benchmarks() -> Dict[str, Any]:
        return SpectralBenchmarkSuite.run_all()

    @staticmethod
    def compare_against_fdm(
        potential: Any,
        x_min: float,
        x_max: float,
        reference_energies: Sequence[float],
        point_counts: Sequence[int] = (16, 24, 32, 48),
        num_states: int = 4
    ) -> ConvergenceStudyReport:
        return SpectralConvergenceAnalyzer.compare_methods(
            potential=potential,
            x_min=x_min,
            x_max=x_max,
            reference_energies=reference_energies,
            point_counts=point_counts,
            num_states=num_states
        )
