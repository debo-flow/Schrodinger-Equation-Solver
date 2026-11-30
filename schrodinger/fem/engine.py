"""High-level FEMEngine facade unifying 1D/2D meshes, assembly, solvers, and benchmarks."""

from typing import Any, Dict, Literal, Optional, Sequence, Tuple
import numpy as np

from schrodinger.numerical.grid import BoundaryCondition, Precision
from .mesh import FEMMesh1D, FEMMeshManager
from .assembly import FEMHamiltonian, FEMPotentialLike
from .solver import FEMEigenvalueResult, FEMGeneralizedEigenvalueSolver, FEMSolverConfig
from .mesh2d import FEM2DEigenvalueResult, FEM2DSolver, FEMMesh2D, Potential2DLike
from .benchmarks import (
    FEMBenchmarkSuite,
    FEMConvergenceAnalyzer,
    FEMConvergenceReport,
    ThreeWayComparisonReport
)


class FEMEngine:
    """Unified entry point for Milestone 27 Finite Element Method quantum simulations."""

    def __init__(
        self,
        mesh: Optional[FEMMesh1D] = None,
        x_min: float = 0.0,
        x_max: float = 1.0,
        num_elements: int = 40,
        order: int = 2,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64
    ):
        self.mesh = (
            mesh if mesh is not None
            else FEMMeshManager.uniform_1d(x_min, x_max, num_elements=num_elements, order=order, precision=precision)
        )
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = hbar
        self.boundary_condition = boundary_condition

    def build_hamiltonian(
        self,
        potential: FEMPotentialLike,
        quadrature_order: Optional[int] = None,
        allow_complex_potential: bool = False
    ) -> FEMHamiltonian:
        return FEMHamiltonian(
            mesh=self.mesh,
            potential=potential,
            mass=self.mass,
            unit_system=self.unit_system,
            hbar=self.hbar,
            boundary_condition=self.boundary_condition,
            quadrature_order=quadrature_order,
            allow_complex_potential=allow_complex_potential
        )

    def solve_1d(
        self,
        potential: FEMPotentialLike,
        num_eigenvalues: int = 5,
        method: Literal["auto", "sparse_shift_invert", "dense"] = "auto",
        tolerance: float = 1e-10,
        quadrature_order: Optional[int] = None
    ) -> FEMEigenvalueResult:
        ham = self.build_hamiltonian(potential, quadrature_order=quadrature_order)
        cfg = FEMSolverConfig(num_eigenvalues=num_eigenvalues, method=method, tolerance=tolerance)
        return FEMGeneralizedEigenvalueSolver(cfg).solve(ham)

    @staticmethod
    def solve_2d_foundation(
        x_bounds: Tuple[float, float],
        y_bounds: Tuple[float, float],
        nx: int,
        ny: int,
        potential: Potential2DLike,
        num_eigenvalues: int = 4,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> FEM2DEigenvalueResult:
        mesh2d = FEMMesh2D.structured_rectangle(x_bounds, y_bounds, nx=nx, ny=ny)
        return FEM2DSolver.solve(
            mesh2d, potential, num_eigenvalues=num_eigenvalues, mass=mass,
            unit_system=unit_system, hbar=hbar, boundary_condition=boundary_condition
        )

    @staticmethod
    def run_analytical_benchmarks() -> Dict[str, Any]:
        return FEMBenchmarkSuite.run_all()

    @staticmethod
    def compare_fdm_spectral_fem(
        amplitude: float = 2.0,
        dof_counts: Sequence[int] = (16, 24, 32),
        num_states: int = 3
    ) -> ThreeWayComparisonReport:
        return FEMConvergenceAnalyzer.compare_fdm_spectral_fem_periodic(
            amplitude=amplitude, dof_counts=dof_counts, num_states=num_states
        )

    @staticmethod
    def run_refinement_study(**kwargs: Any) -> FEMConvergenceReport:
        return FEMConvergenceAnalyzer.run_mesh_refinement_study(**kwargs)
