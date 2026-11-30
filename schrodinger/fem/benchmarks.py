"""
Independent Analytical Benchmarks (A-E), P1 vs. P2 Mesh Convergence Analyzer,
and Boundary-Consistent 3-Way Comparison (FDM vs. Fourier Spectral vs. FEM).

Boundary consistency rule:
  - 3-way comparisons (FDM vs. Fourier Spectral vs. FEM) are executed strictly on
    periodic problems (`BoundaryCondition.PERIODIC` across all 3 methods).
  - Dirichlet comparisons (FDM vs. FEM) are executed strictly with `BoundaryCondition.DIRICHLET`.
  Methods are never compared under incompatible boundary conditions.
"""

from dataclasses import asdict, dataclass
import math
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np
from scipy.optimize import brentq

from schrodinger.numerical.grid import BoundaryCondition, SpatialGrid
from schrodinger.optimization import OptimizationConfig, OptimizationEngine
from schrodinger.potentials import (
    DoubleWell,
    FiniteSquareWell,
    HarmonicOscillator,
    InfiniteSquareWell,
    Potential
)
from schrodinger.spectral import (
    FourierGrid,
    PeriodicCosinePotential,
    SpectralEigenvalueSolver,
    SpectralHamiltonian,
    SpectralSolverConfig,
    exact_mathieu_periodic_energies
)
from .mesh import FEMMesh1D, FEMMeshManager
from .quadrature import FEMQuadratureEngine
from .assembly import FEMHamiltonian, FEMPotentialLike
from .solver import FEMGeneralizedEigenvalueSolver, FEMSolverConfig


def exact_infinite_well_energies(width: float, num_states: int, mass: float = 1.0, hbar: float = 1.0) -> np.ndarray:
    n = np.arange(1, num_states + 1, dtype=np.float64)
    return (n ** 2) * (math.pi ** 2) * (hbar ** 2) / (2.0 * mass * (width ** 2))


def exact_infinite_well_wavefunction(x: np.ndarray, n: int, x_min: float, width: float) -> np.ndarray:
    return math.sqrt(2.0 / width) * np.sin(n * math.pi * (x - x_min) / width)


def exact_finite_square_well_energies(
    depth: float,
    width: float,
    mass: float = 1.0,
    hbar: float = 1.0
) -> np.ndarray:
    """
    Independent analytical bound-state energies for V(x) = -depth on [-width/2, width/2],
    0 outside, solved via Brent root-finding on the exact even/odd parity transcendental equations.
    """
    z0 = 0.5 * width * math.sqrt(2.0 * mass * depth) / hbar
    roots: List[float] = []
    eps = 1e-11

    # Even parity: z * tan(z) = sqrt(z0^2 - z^2) on (k*pi, k*pi + pi/2)
    k = 0
    while k * math.pi < z0:
        a = k * math.pi + eps
        b = min((k + 0.5) * math.pi - eps, z0 - eps)
        if b > a:
            f = lambda z: z * math.tan(z) - math.sqrt(max(0.0, z0 * z0 - z * z))
            if f(a) * f(b) <= 0.0:
                roots.append(float(brentq(f, a, b, xtol=1e-13)))
        k += 1

    # Odd parity: -z / tan(z) = sqrt(z0^2 - z^2) on (k*pi + pi/2, (k+1)*pi)
    k = 0
    while (k + 0.5) * math.pi < z0:
        a = (k + 0.5) * math.pi + eps
        b = min((k + 1.0) * math.pi - eps, z0 - eps)
        if b > a:
            f = lambda z: -z / math.tan(z) - math.sqrt(max(0.0, z0 * z0 - z * z))
            if f(a) * f(b) <= 0.0:
                roots.append(float(brentq(f, a, b, xtol=1e-13)))
        k += 1

    roots.sort()
    energies = [-depth + (hbar ** 2) * (z ** 2) / (2.0 * mass * (0.5 * width) ** 2) for z in roots]
    return np.asarray(energies, dtype=np.float64)


@dataclass
class FEMMethodComparisonRecord:
    """Metrics for one numerical method at one discretization size."""
    method_name: str
    dof_count: int
    energies: List[float]
    max_abs_energy_error: float
    max_rel_energy_error: Optional[float]
    ground_wf_l2_error: Optional[float]
    max_residual: float
    max_normalization_error: float
    max_orthogonality_error: float
    elapsed_seconds: float
    peak_memory_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ThreeWayComparisonReport:
    """Structured comparison across FDM, Fourier Spectral, and FEM under identical BCs."""
    problem_name: str
    boundary_condition: str
    reference_energies: List[float]
    records: List[FEMMethodComparisonRecord]

    def records_for(self, method_name: str) -> List[FEMMethodComparisonRecord]:
        return [r for r in self.records if r.method_name == method_name]


@dataclass
class FEMConvergenceRecord:
    """Single mesh refinement step metrics."""
    basis_order: int
    mesh_type: str
    num_elements: int
    num_dofs: int
    h_max: float
    max_abs_energy_error: float
    ground_energy_error: float
    ground_wf_l2_error: Optional[float]
    max_residual: float
    elapsed_seconds: float


@dataclass
class FEMConvergenceReport:
    """Multi-level FEM refinement report with empirical convergence orders."""
    problem_name: str
    basis_order: int
    mesh_type: str
    records: List[FEMConvergenceRecord]
    empirical_energy_orders: List[float]
    empirical_wf_orders: List[float]


class FEMConvergenceAnalyzer:
    """Runs uniform/non-uniform FEM refinement studies and FDM/Spectral/FEM comparisons."""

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

    @staticmethod
    def _compute_orders(hs: Sequence[float], errs: Sequence[float]) -> List[float]:
        orders: List[float] = []
        for i in range(1, len(hs)):
            if errs[i - 1] > 1e-14 and errs[i] > 1e-14 and hs[i - 1] > hs[i]:
                p = math.log(errs[i - 1] / errs[i]) / math.log(hs[i - 1] / hs[i])
                orders.append(float(p))
        return orders

    @classmethod
    def run_mesh_refinement_study(
        cls,
        potential: FEMPotentialLike,
        x_min: float,
        x_max: float,
        reference_energies: Sequence[float],
        element_counts: Sequence[int] = (10, 20, 40, 80),
        basis_order: int = 1,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        num_states: int = 3,
        mass: float = 1.0,
        hbar: float = 1.0,
        exact_ground_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        focus_points: Optional[Sequence[float]] = None,
        problem_name: str = "fem_refinement_study"
    ) -> FEMConvergenceReport:
        ref = np.asarray(reference_energies[:num_states], dtype=np.float64)
        mesh_type = "non_uniform_clustered" if focus_points else "uniform"
        records: List[FEMConvergenceRecord] = []

        for n_el in sorted(set(int(e) for e in element_counts)):
            if focus_points:
                mesh = FEMMeshManager.clustered_1d(x_min, x_max, n_el, focus_points=focus_points, order=basis_order)
            else:
                mesh = FEMMeshManager.uniform_1d(x_min, x_max, n_el, order=basis_order)

            ham = FEMHamiltonian(mesh, potential, mass=mass, hbar=hbar, boundary_condition=boundary_condition)
            res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=num_states)).solve(ham)

            e_errs = np.abs(res.energies - ref)
            wf_l2: Optional[float] = None
            if exact_ground_fn is not None:
                wf0 = res.wavefunctions[0]
                # Align sign with exact reference via L2 overlap
                ov = float(np.real(FEMQuadratureEngine.integrate_mesh(
                    lambda x_q: np.conj(wf0.evaluate(x_q)) * exact_ground_fn(x_q), mesh, order=max(basis_order + 3, 5)
                )))
                sign = 1.0 if ov >= 0.0 else -1.0
                l2_sq = float(np.real(FEMQuadratureEngine.integrate_mesh(
                    lambda x_q: np.abs(sign * wf0.evaluate(x_q) - exact_ground_fn(x_q)) ** 2,
                    mesh,
                    order=max(basis_order + 3, 5)
                )))
                wf_l2 = float(math.sqrt(max(0.0, l2_sq)))

            records.append(
                FEMConvergenceRecord(
                    basis_order=basis_order,
                    mesh_type=mesh_type,
                    num_elements=mesh.num_elements,
                    num_dofs=mesh.num_nodes,
                    h_max=mesh.h_max,
                    max_abs_energy_error=float(np.max(e_errs)),
                    ground_energy_error=float(e_errs[0]),
                    ground_wf_l2_error=wf_l2,
                    max_residual=res.max_residual,
                    elapsed_seconds=res.elapsed_seconds
                )
            )

        hs = [r.h_max for r in records]
        e_orders = cls._compute_orders(hs, [r.max_abs_energy_error for r in records])
        wf_orders = (
            cls._compute_orders(hs, [r.ground_wf_l2_error for r in records if r.ground_wf_l2_error is not None])
            if exact_ground_fn is not None else []
        )
        return FEMConvergenceReport(
            problem_name=problem_name,
            basis_order=basis_order,
            mesh_type=mesh_type,
            records=records,
            empirical_energy_orders=e_orders,
            empirical_wf_orders=wf_orders
        )

    @classmethod
    def compare_fdm_spectral_fem_periodic(
        cls,
        amplitude: float = 2.0,
        length: float = 2.0 * math.pi,
        dof_counts: Sequence[int] = (16, 24, 32),
        num_states: int = 3
    ) -> ThreeWayComparisonReport:
        """
        Boundary-consistent 3-way comparison on V(x) = amplitude * cos(2*pi*x / length)
        with PERIODIC boundary conditions across FDM, Fourier Spectral, FEM-P1, and FEM-P2.
        """
        pot = PeriodicCosinePotential(amplitude=amplitude, period=length)
        ref = exact_mathieu_periodic_energies(amplitude, length, num_states=num_states)
        fdm_eng = OptimizationEngine(
            OptimizationConfig(accuracy_order=2, enable_cache=False, monitor_performance=False, run_stability_check=False)
        )
        records: List[FEMMethodComparisonRecord] = []

        for n_dof in sorted(set(int(d) for d in dof_counts)):
            # 1. FDM (2nd-order periodic)
            sg = SpatialGrid(0.0, length, n_dof, boundary_condition=BoundaryCondition.PERIODIC)
            fdm_res, t_f, mem_f = cls._profile(
                lambda _g=sg: fdm_eng.solve_system(_g, pot, num_eigenvalues=num_states, mass=1.0, hbar=1.0)
            )
            e_f = np.asarray(fdm_res.energies[:num_states], dtype=np.float64)
            err_f = np.abs(e_f - ref)
            records.append(FEMMethodComparisonRecord(
                method_name="fdm_2nd_order",
                dof_count=n_dof,
                energies=e_f.tolist(),
                max_abs_energy_error=float(np.max(err_f)),
                max_rel_energy_error=float(np.max(err_f / np.maximum(np.abs(ref), 1e-12))),
                ground_wf_l2_error=None,
                max_residual=float(fdm_res.max_residual),
                max_normalization_error=float(max(abs(w.norm - 1.0) for w in fdm_res.wavefunctions[:num_states])),
                max_orthogonality_error=0.0,
                elapsed_seconds=t_f,
                peak_memory_mb=mem_f
            ))

            # 2. Fourier Spectral (Galerkin)
            fg = FourierGrid(0.0, length, n_dof)
            sh = SpectralHamiltonian(fg, pot, mass=1.0, hbar=1.0)
            sp_res, t_s, mem_s = cls._profile(
                lambda _h=sh: SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=num_states, method="galerkin")).solve(_h)
            )
            err_s = np.abs(sp_res.energies - ref)
            records.append(FEMMethodComparisonRecord(
                method_name="fourier_spectral",
                dof_count=n_dof,
                energies=sp_res.energies.tolist(),
                max_abs_energy_error=float(np.max(err_s)),
                max_rel_energy_error=float(np.max(err_s / np.maximum(np.abs(ref), 1e-12))),
                ground_wf_l2_error=None,
                max_residual=sp_res.max_residual,
                max_normalization_error=sp_res.max_normalization_error,
                max_orthogonality_error=sp_res.max_orthogonality_error,
                elapsed_seconds=t_s,
                peak_memory_mb=mem_s
            ))

            # 3. FEM-P1 (periodic: n_dof free DOFs => n_dof elements)
            mesh_p1 = FEMMeshManager.uniform_1d(0.0, length, num_elements=n_dof, order=1)
            fem1_res, t_1, mem_1 = cls._profile(
                lambda _m=mesh_p1: FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=num_states)).solve(
                    FEMHamiltonian(_m, pot, boundary_condition=BoundaryCondition.PERIODIC)
                )
            )
            err_1 = np.abs(fem1_res.energies - ref)
            records.append(FEMMethodComparisonRecord(
                method_name="fem_p1",
                dof_count=fem1_res.num_free_dofs,
                energies=fem1_res.energies.tolist(),
                max_abs_energy_error=float(np.max(err_1)),
                max_rel_energy_error=float(np.max(err_1 / np.maximum(np.abs(ref), 1e-12))),
                ground_wf_l2_error=None,
                max_residual=fem1_res.max_residual,
                max_normalization_error=fem1_res.max_normalization_error,
                max_orthogonality_error=fem1_res.max_orthogonality_error,
                elapsed_seconds=t_1,
                peak_memory_mb=mem_1
            ))

            # 4. FEM-P2 (periodic: n_dof free DOFs => n_dof // 2 elements)
            n_el_p2 = max(4, n_dof // 2)
            mesh_p2 = FEMMeshManager.uniform_1d(0.0, length, num_elements=n_el_p2, order=2)
            fem2_res, t_2, mem_2 = cls._profile(
                lambda _m=mesh_p2: FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=num_states)).solve(
                    FEMHamiltonian(_m, pot, boundary_condition=BoundaryCondition.PERIODIC)
                )
            )
            err_2 = np.abs(fem2_res.energies - ref)
            records.append(FEMMethodComparisonRecord(
                method_name="fem_p2",
                dof_count=fem2_res.num_free_dofs,
                energies=fem2_res.energies.tolist(),
                max_abs_energy_error=float(np.max(err_2)),
                max_rel_energy_error=float(np.max(err_2 / np.maximum(np.abs(ref), 1e-12))),
                ground_wf_l2_error=None,
                max_residual=fem2_res.max_residual,
                max_normalization_error=fem2_res.max_normalization_error,
                max_orthogonality_error=fem2_res.max_orthogonality_error,
                elapsed_seconds=t_2,
                peak_memory_mb=mem_2
            ))

        return ThreeWayComparisonReport(
            problem_name="Periodic Cosine Potential (Mathieu)",
            boundary_condition="PERIODIC",
            reference_energies=ref.tolist(),
            records=records
        )


@dataclass
class FEMBenchmarkResult:
    """Single FEM analytical benchmark outcome."""
    benchmark_id: str
    name: str
    max_abs_energy_error: float
    max_rel_energy_error: float
    wf_l2_error: Optional[float]
    max_norm_error: float
    max_residual: float
    tolerance: float
    passed: bool
    details: Dict[str, Any]


class FEMBenchmarkSuite:
    """Independent analytical & reference benchmarks A-E for Milestone 27."""

    @staticmethod
    def benchmark_a_infinite_square_well(num_elements: int = 40, order: int = 2) -> FEMBenchmarkResult:
        """Benchmark A: 1D Infinite Square Well [0, 1] vs exact E_n = n^2 pi^2 / 2 and sin(n pi x)."""
        pot = InfiniteSquareWell(width=1.0, center=0.5)
        mesh = FEMMeshManager.uniform_1d(0.0, 1.0, num_elements=num_elements, order=order)
        ham = FEMHamiltonian(mesh, pot, mass=1.0, hbar=1.0, boundary_condition=BoundaryCondition.DIRICHLET)
        res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=5)).solve(ham)
        ref = exact_infinite_well_energies(1.0, 5)
        abs_errs = np.abs(res.energies - ref)
        rel_errs = abs_errs / ref

        # Exact continuous L2 ground wavefunction error
        wf0 = res.wavefunctions[0]
        ov = float(np.real(FEMQuadratureEngine.integrate_mesh(
            lambda x: wf0.evaluate(x) * exact_infinite_well_wavefunction(x, 1, 0.0, 1.0), mesh, order=6
        )))
        sign = 1.0 if ov >= 0.0 else -1.0
        l2_err = math.sqrt(max(0.0, float(np.real(FEMQuadratureEngine.integrate_mesh(
            lambda x: (sign * wf0.evaluate(x) - exact_infinite_well_wavefunction(x, 1, 0.0, 1.0)) ** 2, mesh, order=6
        )))))
        tol = 1e-5 if order == 2 else 5e-2
        passed = bool(float(np.max(rel_errs)) <= tol and l2_err <= 1e-4 and res.max_normalization_error < 1e-10)
        return FEMBenchmarkResult(
            "A", f"1D Infinite Square Well (P{order})", float(np.max(abs_errs)), float(np.max(rel_errs)),
            float(l2_err), res.max_normalization_error, res.max_residual, tol, passed,
            {"numerical_energies": res.energies.tolist(), "analytical_energies": ref.tolist()}
        )

    @staticmethod
    def benchmark_b_harmonic_oscillator(num_elements: int = 60, order: int = 2) -> FEMBenchmarkResult:
        """
        Benchmark B: 1D Harmonic Oscillator on [-8, 8] where psi_4(+/-8) ~ 10^{-11} justifies
        Dirichlet truncation without distorting bound eigenvalues.
        """
        pot = HarmonicOscillator(mass=1.0, omega=1.0)
        mesh = FEMMeshManager.uniform_1d(-8.0, 8.0, num_elements=num_elements, order=order)
        ham = FEMHamiltonian(mesh, pot, mass=1.0, hbar=1.0, boundary_condition=BoundaryCondition.DIRICHLET)
        res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=5)).solve(ham)
        ref = np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)
        abs_errs = np.abs(res.energies - ref)
        rel_errs = abs_errs / ref
        tol = 1e-4 if order == 2 else 2e-2
        passed = bool(float(np.max(abs_errs)) <= tol and res.max_normalization_error < 1e-10)
        return FEMBenchmarkResult(
            "B", f"1D Harmonic Oscillator on [-8, 8] (P{order})", float(np.max(abs_errs)), float(np.max(rel_errs)),
            None, res.max_normalization_error, res.max_residual, tol, passed,
            {"numerical_energies": res.energies.tolist(), "analytical_energies": ref.tolist()}
        )

    @staticmethod
    def benchmark_c_finite_square_well(order: int = 2) -> FEMBenchmarkResult:
        """
        Benchmark C: Finite Square Well (depth=12, width=2) with element boundaries aligned
        strictly to the potential discontinuities at x = -1 and x = +1, verified against
        independent transcendental root-finding.
        """
        pot = FiniteSquareWell(depth=12.0, width=2.0, center=0.0)
        ref = exact_finite_square_well_energies(depth=12.0, width=2.0, mass=1.0, hbar=1.0)
        mesh = FEMMeshManager.piecewise_1d([-6.0, -1.0, 1.0, 6.0], [20, 20, 20], order=order)
        ham = FEMHamiltonian(mesh, pot, mass=1.0, hbar=1.0, boundary_condition=BoundaryCondition.DIRICHLET)
        res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=len(ref))).solve(ham)
        abs_errs = np.abs(res.energies - ref)
        rel_errs = abs_errs / np.maximum(np.abs(ref), 1e-12)
        tol = 1e-4 if order == 2 else 2e-2
        passed = bool(float(np.max(abs_errs)) <= tol and res.max_normalization_error < 1e-10)
        return FEMBenchmarkResult(
            "C", f"Finite Square Well (Aligned Piecewise Mesh, P{order})", float(np.max(abs_errs)),
            float(np.max(rel_errs)), None, res.max_normalization_error, res.max_residual, tol, passed,
            {"numerical_energies": res.energies.tolist(), "transcendental_reference": ref.tolist()}
        )

    @staticmethod
    def benchmark_d_smooth_double_well() -> FEMBenchmarkResult:
        """
        Benchmark D: Smooth symmetric double-well V(x) = 0.5 x^4 - 2.0 x^2 on [-5, 5].
        Compares P2 FEM (N_el=50) against independent high-resolution P2 reference (N_el=150)
        and verifies tunneling doublet structure (E_1 - E_0 < E_2 - E_1).
        """
        pot = DoubleWell(a=0.5, b=2.0, c=0.0)
        ref_mesh = FEMMeshManager.uniform_1d(-5.0, 5.0, num_elements=150, order=2)
        ref_res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=4)).solve(
            FEMHamiltonian(ref_mesh, pot, boundary_condition=BoundaryCondition.DIRICHLET)
        )
        test_mesh = FEMMeshManager.uniform_1d(-5.0, 5.0, num_elements=50, order=2)
        res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=4)).solve(
            FEMHamiltonian(test_mesh, pot, boundary_condition=BoundaryCondition.DIRICHLET)
        )
        abs_errs = np.abs(res.energies - ref_res.energies)
        rel_errs = abs_errs / np.maximum(np.abs(ref_res.energies), 1e-12)
        doublet_gap = float(res.energies[1] - res.energies[0])
        excited_gap = float(res.energies[2] - res.energies[1])
        tol = 1e-5
        passed = bool(float(np.max(abs_errs)) <= tol and doublet_gap < excited_gap and res.max_normalization_error < 1e-10)
        return FEMBenchmarkResult(
            "D", "Smooth Double-Well Potential (P2)", float(np.max(abs_errs)), float(np.max(rel_errs)),
            None, res.max_normalization_error, res.max_residual, tol, passed,
            {"energies": res.energies.tolist(), "doublet_splitting": doublet_gap, "excited_gap": excited_gap}
        )

    @staticmethod
    def benchmark_e_nonuniform_mesh_advantage() -> FEMBenchmarkResult:
        """
        Benchmark E: Non-uniform mesh vs. uniform mesh at identical element count (N_el=36, P1)
        on a narrow Finite Square Well (width=1.0, depth=18.0) on [-7, 7], demonstrating that
        concentrating elements around the well walls yields lower energy error.
        """
        pot = FiniteSquareWell(depth=18.0, width=1.0, center=0.0)
        ref = exact_finite_square_well_energies(depth=18.0, width=1.0)
        k = len(ref)

        uni_mesh = FEMMeshManager.uniform_1d(-7.0, 7.0, num_elements=36, order=1)
        uni_res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=k)).solve(
            FEMHamiltonian(uni_mesh, pot, boundary_condition=BoundaryCondition.DIRICHLET)
        )
        uni_err = float(np.max(np.abs(uni_res.energies - ref)))

        # Non-uniform piecewise mesh putting 20 elements inside [-0.5, 0.5] and 8 on each tail (total = 36)
        nonuni_mesh = FEMMeshManager.piecewise_1d([-7.0, -0.5, 0.5, 7.0], [8, 20, 8], order=1)
        nonuni_res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=k)).solve(
            FEMHamiltonian(nonuni_mesh, pot, boundary_condition=BoundaryCondition.DIRICHLET)
        )
        nonuni_err = float(np.max(np.abs(nonuni_res.energies - ref)))
        rel_err = float(np.max(np.abs(nonuni_res.energies - ref) / np.maximum(np.abs(ref), 1e-12)))

        passed = bool(nonuni_err < uni_err and nonuni_res.max_normalization_error < 1e-10)
        return FEMBenchmarkResult(
            "E", "Non-Uniform vs. Uniform Mesh Accuracy (P1)", nonuni_err, rel_err,
            None, nonuni_res.max_normalization_error, nonuni_res.max_residual, uni_err, passed,
            {
                "uniform_max_error": uni_err,
                "nonuniform_max_error": nonuni_err,
                "improvement_factor": uni_err / max(nonuni_err, 1e-15),
                "mesh_grading_ratio": nonuni_mesh.mesh_grading_ratio
            }
        )

    @classmethod
    def run_all(cls) -> Dict[str, Any]:
        results = [
            cls.benchmark_a_infinite_square_well(),
            cls.benchmark_b_harmonic_oscillator(),
            cls.benchmark_c_finite_square_well(),
            cls.benchmark_d_smooth_double_well(),
            cls.benchmark_e_nonuniform_mesh_advantage()
        ]
        passed = sum(1 for r in results if r.passed)
        return {
            "total": len(results),
            "passed": passed,
            "all_passed": (passed == len(results)),
            "benchmarks": [asdict(r) for r in results]
        }
