"""
Scientific Benchmarks 1-5 comparing Uniform FEM, Adaptive FEM, Uniform FDM, and
Adaptive/Non-Uniform FDM on identical physical problems and boundary conditions.

Benchmarks:
  1. Infinite Square Well [0, 1]
  2. Harmonic Oscillator on [-8, 8]
  3. Finite Square Well (depth=12, width=2 on [-6, 6])
  4. Smooth Double-Well Potential (0.5 x^4 - 2 x^2 on [-5, 5])
  5. Tunneling Through a Finite Barrier (central barrier V_0=6, W=1 inside [-4, 4])

Every benchmark measures eigenvalue error, wavefunction L2 error (when reference
available), normalization error, DOF/element count, wall-clock runtime, peak memory,
and full convergence history without assuming adaptive methods are always faster.
"""

from dataclasses import asdict, dataclass
import math
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

from schrodinger.fem.assembly import FEMHamiltonian, FEMPotentialLike
from schrodinger.fem.benchmarks import (
    exact_finite_square_well_energies,
    exact_infinite_well_energies,
    exact_infinite_well_wavefunction
)
from schrodinger.fem.mesh import FEMMeshManager
from schrodinger.fem.quadrature import FEMQuadratureEngine
from schrodinger.fem.solver import FEMGeneralizedEigenvalueSolver, FEMSolverConfig
from schrodinger.numerical.grid import BoundaryCondition, SpatialGrid
from schrodinger.optimization import OptimizationConfig, OptimizationEngine
from schrodinger.potentials import (
    BarrierPotential,
    DoubleWell,
    FiniteSquareWell,
    HarmonicOscillator,
    InfiniteSquareWell
)
from .grid import GridManager
from .indicators import ErrorIndicatorKind
from .refinement import MarkingConfig, RefinementStrategy
from .solver import AdaptiveEigenvalueSolver, AdaptiveSimulationController, AdaptiveSolverConfig


@dataclass
class AMRMethodRecord:
    """Measured accuracy, resource cost, and convergence metadata for one method."""
    method_name: str
    num_cells: int
    num_dofs: int
    energies: List[float]
    max_abs_energy_error: float
    max_rel_energy_error: float
    ground_wf_l2_error: Optional[float]
    max_normalization_error: float
    elapsed_seconds: float
    peak_memory_mb: float
    convergence_status: str
    iterations: int


@dataclass
class AMRBenchmarkResult:
    """Four-way comparison outcome for one physical benchmark problem."""
    benchmark_id: int
    name: str
    reference_energies: List[float]
    records: List[AMRMethodRecord]
    adaptive_fem_history: List[Dict[str, Any]]
    passed: bool


class AMRBenchmarkSuite:
    """Independent scientific benchmark suite comparing Uniform vs. Adaptive FEM and FDM."""

    @staticmethod
    def _profile(fn: Callable[[], Any]) -> tuple:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return out, float(dt), float(peak_b / (1024.0 ** 2))

    @classmethod
    def _run_four_way(
        cls,
        benchmark_id: int,
        name: str,
        x_min: float,
        x_max: float,
        potential: FEMPotentialLike,
        reference_energies: np.ndarray,
        num_states: int = 3,
        fem_order: int = 2,
        initial_cells: int = 12,
        protected_nodes: Optional[Sequence[float]] = None,
        exact_ground_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        energy_tol: float = 1e-4,
        max_cells: int = 180
    ) -> AMRBenchmarkResult:
        ref = np.asarray(reference_energies[:num_states], dtype=np.float64)
        records: List[AMRMethodRecord] = []

        # 1. Adaptive FEM (runs first so uniform methods can be compared at matching DOF count)
        afem_cfg = AdaptiveSolverConfig(
            backend="fem",
            fem_order=fem_order,  # type: ignore[arg-type]
            num_eigenvalues=num_states,
            indicator_kind=ErrorIndicatorKind.FEM_RESIDUAL_AND_JUMP,
            marking=MarkingConfig(
                strategy=RefinementStrategy.POTENTIAL_AWARE if protected_nodes else RefinementStrategy.DORFLER_BULK,
                dorfler_theta=0.6,
                max_refine_fraction=0.4,
                max_refinement_level=5,
                max_cells=max_cells
            ),
            energy_abs_tolerance=energy_tol,
            energy_rel_tolerance=energy_tol,
            max_iterations=8
        )
        afem_res = AdaptiveSimulationController.run_adaptive_simulation(
            x_min, x_max, potential, initial_cells=initial_cells,
            protected_nodes=protected_nodes, config=afem_cfg
        )
        afem_e_err = np.abs(afem_res.energies - ref)
        afem_wf_err: Optional[float] = None
        if exact_ground_fn is not None:
            wf0 = afem_res.raw_result.wavefunctions[0]  # type: ignore[union-attr]
            ov = float(np.real(FEMQuadratureEngine.integrate_mesh(
                lambda x: wf0.evaluate(x) * exact_ground_fn(x), wf0.mesh, order=5
            )))
            sgn = 1.0 if ov >= 0.0 else -1.0
            afem_wf_err = math.sqrt(max(0.0, float(np.real(FEMQuadratureEngine.integrate_mesh(
                lambda x: (sgn * wf0.evaluate(x) - exact_ground_fn(x)) ** 2, wf0.mesh, order=5
            )))))

        records.append(AMRMethodRecord(
            method_name=f"adaptive_fem_p{fem_order}",
            num_cells=afem_res.final_grid.num_cells,
            num_dofs=afem_res.raw_result.num_dofs,  # type: ignore[union-attr]
            energies=afem_res.energies.tolist(),
            max_abs_energy_error=float(np.max(afem_e_err)),
            max_rel_energy_error=float(np.max(afem_e_err / np.maximum(np.abs(ref), 1e-12))),
            ground_wf_l2_error=afem_wf_err,
            max_normalization_error=afem_res.raw_result.max_normalization_error,
            elapsed_seconds=afem_res.total_elapsed_seconds,
            peak_memory_mb=afem_res.peak_memory_mb,
            convergence_status=afem_res.status.value,
            iterations=afem_res.total_iterations
        ))

        matched_cells = afem_res.final_grid.num_cells
        matched_dofs = afem_res.raw_result.num_dofs  # type: ignore[union-attr]

        # 2. Uniform FEM at the exact same element count
        def _run_ufem():
            m = FEMMeshManager.uniform_1d(x_min, x_max, num_elements=matched_cells, order=fem_order)
            h = FEMHamiltonian(m, potential, boundary_condition=BoundaryCondition.DIRICHLET)
            return FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=num_states)).solve(h)

        ufem_res, t_uf, mem_uf = cls._profile(_run_ufem)
        ufem_err = np.abs(ufem_res.energies - ref)
        ufem_wf_err: Optional[float] = None
        if exact_ground_fn is not None:
            wf0 = ufem_res.wavefunctions[0]
            ov = float(np.real(FEMQuadratureEngine.integrate_mesh(
                lambda x: wf0.evaluate(x) * exact_ground_fn(x), wf0.mesh, order=5
            )))
            sgn = 1.0 if ov >= 0.0 else -1.0
            ufem_wf_err = math.sqrt(max(0.0, float(np.real(FEMQuadratureEngine.integrate_mesh(
                lambda x: (sgn * wf0.evaluate(x) - exact_ground_fn(x)) ** 2, wf0.mesh, order=5
            )))))
        records.append(AMRMethodRecord(
            method_name=f"uniform_fem_p{fem_order}",
            num_cells=matched_cells,
            num_dofs=ufem_res.num_dofs,
            energies=ufem_res.energies.tolist(),
            max_abs_energy_error=float(np.max(ufem_err)),
            max_rel_energy_error=float(np.max(ufem_err / np.maximum(np.abs(ref), 1e-12))),
            ground_wf_l2_error=ufem_wf_err,
            max_normalization_error=ufem_res.max_normalization_error,
            elapsed_seconds=t_uf,
            peak_memory_mb=mem_uf,
            convergence_status="SINGLE_PASS",
            iterations=1
        ))

        # 3. Uniform FDM at matching DOF count
        fdm_opt = OptimizationEngine(
            OptimizationConfig(accuracy_order=2, enable_cache=False, monitor_performance=False, run_stability_check=False)
        )
        sg = SpatialGrid(x_min, x_max, matched_dofs, boundary_condition=BoundaryCondition.DIRICHLET)
        ufdm_res, t_ud, mem_ud = cls._profile(
            lambda: fdm_opt.solve_system(sg, potential, num_eigenvalues=num_states, mass=1.0, hbar=1.0)  # type: ignore[arg-type]
        )
        e_ud = np.asarray(ufdm_res.energies[:num_states], dtype=np.float64)
        ud_err = np.abs(e_ud - ref)
        records.append(AMRMethodRecord(
            method_name="uniform_fdm_2nd",
            num_cells=matched_dofs - 1,
            num_dofs=matched_dofs,
            energies=e_ud.tolist(),
            max_abs_energy_error=float(np.max(ud_err)),
            max_rel_energy_error=float(np.max(ud_err / np.maximum(np.abs(ref), 1e-12))),
            ground_wf_l2_error=None,
            max_normalization_error=float(max(abs(w.norm - 1.0) for w in ufdm_res.wavefunctions[:num_states])),
            elapsed_seconds=t_ud,
            peak_memory_mb=mem_ud,
            convergence_status="SINGLE_PASS",
            iterations=1
        ))

        # 4. Adaptive Non-Uniform FDM
        afdm_cfg = AdaptiveSolverConfig(
            backend="fdm",
            num_eigenvalues=num_states,
            indicator_kind=ErrorIndicatorKind.CURVATURE_HEURISTIC,
            marking=MarkingConfig(
                strategy=RefinementStrategy.DORFLER_BULK,
                dorfler_theta=0.6,
                max_refine_fraction=0.4,
                max_refinement_level=5,
                max_cells=max(matched_dofs, 80)
            ),
            energy_abs_tolerance=max(energy_tol, 1e-3),
            energy_rel_tolerance=max(energy_tol, 1e-3),
            max_iterations=6
        )
        afdm_res = AdaptiveSimulationController.run_adaptive_simulation(
            x_min, x_max, potential, initial_cells=max(initial_cells, 20),
            protected_nodes=protected_nodes, config=afdm_cfg
        )
        afdm_err = np.abs(afdm_res.energies - ref)
        records.append(AMRMethodRecord(
            method_name="adaptive_nonuniform_fdm",
            num_cells=afdm_res.final_grid.num_cells,
            num_dofs=afdm_res.final_grid.num_nodes,
            energies=afdm_res.energies.tolist(),
            max_abs_energy_error=float(np.max(afdm_err)),
            max_rel_energy_error=float(np.max(afdm_err / np.maximum(np.abs(ref), 1e-12))),
            ground_wf_l2_error=None,
            max_normalization_error=afdm_res.raw_result.max_normalization_error,
            elapsed_seconds=afdm_res.total_elapsed_seconds,
            peak_memory_mb=afdm_res.peak_memory_mb,
            convergence_status=afdm_res.status.value,
            iterations=afdm_res.total_iterations
        ))

        passed = bool(records[0].max_abs_energy_error < 1e-2 and records[0].max_normalization_error < 1e-9)
        return AMRBenchmarkResult(
            benchmark_id=benchmark_id,
            name=name,
            reference_energies=ref.tolist(),
            records=records,
            adaptive_fem_history=[asdict(h) for h in afem_res.history],
            passed=passed
        )

    @classmethod
    def benchmark_1_infinite_square_well(cls) -> AMRBenchmarkResult:
        return cls._run_four_way(
            1, "Infinite Square Well [0, 1]", 0.0, 1.0,
            InfiniteSquareWell(width=1.0, center=0.5),
            exact_infinite_well_energies(1.0, 3),
            num_states=3, fem_order=2, initial_cells=8,
            exact_ground_fn=lambda x: exact_infinite_well_wavefunction(x, 1, 0.0, 1.0),
            energy_tol=1e-5
        )

    @classmethod
    def benchmark_2_harmonic_oscillator(cls) -> AMRBenchmarkResult:
        return cls._run_four_way(
            2, "Harmonic Oscillator on [-8, 8]", -8.0, 8.0,
            HarmonicOscillator(mass=1.0, omega=1.0),
            np.array([0.5, 1.5, 2.5]),
            num_states=3, fem_order=2, initial_cells=14,
            energy_tol=1e-4
        )

    @classmethod
    def benchmark_3_finite_square_well(cls) -> AMRBenchmarkResult:
        ref = exact_finite_square_well_energies(depth=12.0, width=2.0)
        return cls._run_four_way(
            3, "Finite Square Well (V0=12, W=2)", -6.0, 6.0,
            FiniteSquareWell(depth=12.0, width=2.0, center=0.0),
            ref, num_states=min(3, len(ref)), fem_order=2, initial_cells=12,
            protected_nodes=[-1.0, 1.0], energy_tol=1e-4
        )

    @classmethod
    def benchmark_4_double_well(cls) -> AMRBenchmarkResult:
        pot = DoubleWell(a=0.5, b=2.0, c=0.0)
        ref_mesh = FEMMeshManager.uniform_1d(-5.0, 5.0, num_elements=150, order=2)
        ref = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=3)).solve(
            FEMHamiltonian(ref_mesh, pot, boundary_condition=BoundaryCondition.DIRICHLET)
        ).energies
        return cls._run_four_way(
            4, "Smooth Double-Well (0.5x^4 - 2x^2)", -5.0, 5.0,
            pot, ref, num_states=3, fem_order=2, initial_cells=12, energy_tol=1e-4
        )

    @classmethod
    def benchmark_5_finite_barrier_tunneling(cls) -> AMRBenchmarkResult:
        """Confined symmetric box [-4, 4] split by a central tunneling barrier V_0=6 on [-0.5, 0.5]."""
        pot = BarrierPotential(height=6.0, width=1.0, center=0.0)
        ref_mesh = FEMMeshManager.piecewise_1d([-4.0, -0.5, 0.5, 4.0], [50, 30, 50], order=2)
        ref = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=3)).solve(
            FEMHamiltonian(ref_mesh, pot, boundary_condition=BoundaryCondition.DIRICHLET)
        ).energies
        return cls._run_four_way(
            5, "Tunneling Through Confined Finite Barrier", -4.0, 4.0,
            pot, ref, num_states=3, fem_order=2, initial_cells=14,
            protected_nodes=[-0.5, 0.5], energy_tol=1e-4
        )

    @classmethod
    def run_all(cls) -> Dict[str, Any]:
        results = [
            cls.benchmark_1_infinite_square_well(),
            cls.benchmark_2_harmonic_oscillator(),
            cls.benchmark_3_finite_square_well(),
            cls.benchmark_4_double_well(),
            cls.benchmark_5_finite_barrier_tunneling()
        ]
        passed = sum(1 for r in results if r.passed)
        return {
            "total": len(results),
            "passed": passed,
            "all_passed": (passed == len(results)),
            "benchmarks": [asdict(r) for r in results]
        }
