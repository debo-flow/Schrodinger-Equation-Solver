"""High-level `RadialQuantumEngine` facade unifying Milestone 30 spherical/radial capabilities."""

from typing import Any, Dict, Literal, Optional, Sequence
from .coordinates import SphericalCoordinateSystem, SphericalIntegrationEngine
from .grid import RadialGrid, RadialGridManager
from .angular import AngularMomentumEngine, SphericalHarmonicEngine
from .potentials import RadialPotentialLibrary
from .hamiltonian import (
    FullWavefunction3D,
    FullWavefunctionReconstructor,
    RadialBoundaryConfig,
    RadialPotentialLike,
    RadialWavefunction
)
from .solvers import (
    RadialDiscretization,
    RadialEigenvalueResult,
    RadialEigenvalueSolver,
    RadialSolverConfig
)
from .analysis import (
    CentralPotentialAnalyzer,
    RadialBenchmarkSuite,
    RadialVerificationEngine,
    RadialVerificationReport
)


class RadialQuantumEngine:
    """Unified public entry point for radial Schrödinger equation & spherical-coordinate quantum mechanics."""

    coordinates = SphericalCoordinateSystem
    integration = SphericalIntegrationEngine
    grids = RadialGridManager
    angular = AngularMomentumEngine
    harmonics = SphericalHarmonicEngine
    potentials = RadialPotentialLibrary
    analyzer = CentralPotentialAnalyzer
    verifier = RadialVerificationEngine

    @staticmethod
    def solve(
        potential: RadialPotentialLike,
        r_max: float = 20.0,
        l: int = 0,
        num_eigenvalues: int = 4,
        num_points: int = 120,
        grid_grading: Literal["uniform", "power", "exponential"] = "power",
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_config: Optional[RadialBoundaryConfig] = None,
        radial_grid: Optional[RadialGrid] = None
    ) -> RadialEigenvalueResult:
        if radial_grid is not None:
            grid = radial_grid
        elif grid_grading == "uniform":
            grid = RadialGridManager.uniform(r_max=r_max, num_points=num_points)
        elif grid_grading == "exponential":
            grid = RadialGridManager.exponential_graded(r_max=r_max, num_points=num_points)
        else:
            grid = RadialGridManager.power_graded(r_max=r_max, num_points=num_points, power=2.0)

        cfg = RadialSolverConfig(
            num_eigenvalues=num_eigenvalues,
            discretization=discretization,
            fem_order=fem_order
        )
        return RadialEigenvalueSolver(cfg).solve(
            grid, potential, l=l, mass=mass, unit_system=unit_system,
            hbar=hbar, boundary_config=boundary_config
        )

    @staticmethod
    def solve_channels(
        potential: RadialPotentialLike,
        l_values: Sequence[int] = (0, 1, 2),
        r_max: float = 20.0,
        num_eigenvalues: int = 3,
        num_points: int = 120,
        grid_grading: Literal["uniform", "power", "exponential"] = "power",
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_config: Optional[RadialBoundaryConfig] = None,
        radial_grid: Optional[RadialGrid] = None
    ) -> Dict[int, RadialEigenvalueResult]:
        if radial_grid is not None:
            grid = radial_grid
        elif grid_grading == "uniform":
            grid = RadialGridManager.uniform(r_max=r_max, num_points=num_points)
        elif grid_grading == "exponential":
            grid = RadialGridManager.exponential_graded(r_max=r_max, num_points=num_points)
        else:
            grid = RadialGridManager.power_graded(r_max=r_max, num_points=num_points, power=2.0)

        cfg = RadialSolverConfig(
            num_eigenvalues=num_eigenvalues,
            discretization=discretization,
            fem_order=fem_order
        )
        return RadialEigenvalueSolver(cfg).solve_channels(
            grid, potential, l_values=l_values, mass=mass,
            unit_system=unit_system, hbar=hbar, boundary_config=boundary_config
        )

    @staticmethod
    def reconstruct_3d_state(radial_wf: RadialWavefunction, m: int = 0) -> FullWavefunction3D:
        return FullWavefunctionReconstructor.reconstruct(radial_wf, m=m)

    @staticmethod
    def verify(result: RadialEigenvalueResult, m_test: int = 0) -> RadialVerificationReport:
        return RadialVerificationEngine.verify(result, m_test=m_test)

    @staticmethod
    def run_benchmarks() -> Dict[str, Any]:
        return RadialBenchmarkSuite.run_all()
