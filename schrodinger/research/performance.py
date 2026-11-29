from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
import importlib.util
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np
from scipy import linalg

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from schrodinger.potentials import HarmonicOscillator, FreeParticle
from schrodinger.operators import KineticEnergyOperator, PotentialEnergyOperator, Hamiltonian
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.dynamics import TimeDependentSchrodingerEngine, IntegratorType, InitialStateBuilder
from schrodinger.multidim import (
    Grid2D,
    Grid3D,
    IsotropicHarmonicOscillator2D,
    IsotropicHarmonicOscillator3D,
    EigenvalueSolver2D,
    EigenvalueSolver3D,
    MultiDimensionalSolverConfig
)


@dataclass
class AccelerationCapabilities:
    """Runtime detection of optional acceleration libraries (CPU is always supported)."""
    cpu_baseline_available: bool
    numba_available: bool
    cupy_available: bool
    active_backend: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkloadProfile:
    """CPU wall-clock and peak memory profile for a single quantum workload."""
    label: str
    dimensions: int
    matrix_dimension: int
    elapsed_seconds: float
    peak_memory_mb: float
    sparse_nnz: Optional[int] = None
    extra: Dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.extra is None:
            self.extra = {}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScalingBenchmarkReport:
    """Grid-size scaling study estimating empirical complexity exponent t ~ N^alpha."""
    label: str
    matrix_dimensions: List[int]
    elapsed_seconds: List[float]
    peak_memory_mb: List[float]
    estimated_time_complexity_exponent: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ScientificPerformanceEngine:
    """
    Benchmarks CPU execution time, peak memory (`tracemalloc`), dense vs. sparse
    Hamiltonians, 1D/2D/3D workloads, grid-size scaling complexity, and time
    integrators, with controlled parallel execution for independent tasks.
    """

    @staticmethod
    def detect_acceleration() -> AccelerationCapabilities:
        has_numba = importlib.util.find_spec("numba") is not None
        has_cupy = importlib.util.find_spec("cupy") is not None
        return AccelerationCapabilities(
            cpu_baseline_available=True,
            numba_available=has_numba,
            cupy_available=has_cupy,
            active_backend="cpu_numpy_scipy"
        )

    @staticmethod
    def profile_callable(
        label: str,
        fn: Callable[[], Any],
        dimensions: int = 1,
        matrix_dimension: int = 0
    ) -> Tuple[Any, WorkloadProfile]:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        t0 = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        prof = WorkloadProfile(
            label=label,
            dimensions=dimensions,
            matrix_dimension=matrix_dimension,
            elapsed_seconds=float(elapsed),
            peak_memory_mb=float(peak_b / (1024.0 ** 2))
        )
        return result, prof

    @classmethod
    def benchmark_dense_vs_sparse(
        cls,
        grid_points: int = 250,
        num_eigenvalues: int = 4
    ) -> Dict[str, WorkloadProfile]:
        """Compares dense `eigh` against Milestone 11 sparse/tridiagonal optimization on identical 1D H."""
        grid = SpatialGrid(-8.0, 8.0, grid_points, boundary_condition=BoundaryCondition.DIRICHLET)
        ho = HarmonicOscillator(mass=1.0, omega=1.0)
        fd = FiniteDifferenceEngine(grid)
        h_sparse = Hamiltonian(KineticEnergyOperator(fd), PotentialEnergyOperator(grid, ho)).build_sparse(interior_only=True)
        n_dim = int(h_sparse.shape[0])

        _, dense_prof = cls.profile_callable(
            "dense_eigh_1d",
            lambda: linalg.eigh(h_sparse.toarray(), subset_by_index=(0, num_eigenvalues - 1)),
            dimensions=1, matrix_dimension=n_dim
        )

        opt = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False, run_stability_check=False))
        _, sparse_prof = cls.profile_callable(
            "optimized_sparse_1d",
            lambda: opt.solve_system(grid, ho, num_eigenvalues=num_eigenvalues),
            dimensions=1, matrix_dimension=n_dim
        )
        sparse_prof.sparse_nnz = int(h_sparse.nnz)
        return {"dense": dense_prof, "sparse": sparse_prof}

    @classmethod
    def benchmark_dimensional_workloads(
        cls,
        n_1d: int = 200,
        n_2d: int = 25,
        n_3d: int = 11,
        num_eigenvalues: int = 3
    ) -> Dict[str, WorkloadProfile]:
        """Profiles representative 1D, 2D, and 3D harmonic oscillator eigenvalue workloads."""
        g1 = SpatialGrid(-6.0, 6.0, n_1d)
        opt = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False, run_stability_check=False))
        _, p1 = cls.profile_callable(
            "1d_qho", lambda: opt.solve_system(g1, HarmonicOscillator(), num_eigenvalues=num_eigenvalues),
            dimensions=1, matrix_dimension=n_1d - 2
        )

        g2 = Grid2D((-5.0, 5.0), (-5.0, 5.0), nx=n_2d, ny=n_2d)
        _, p2 = cls.profile_callable(
            "2d_qho",
            lambda: EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=num_eigenvalues)).solve(g2, IsotropicHarmonicOscillator2D()),
            dimensions=2, matrix_dimension=(n_2d - 2) ** 2
        )

        g3 = Grid3D((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5), nx=n_3d, ny=n_3d, nz=n_3d)
        _, p3 = cls.profile_callable(
            "3d_qho",
            lambda: EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=num_eigenvalues)).solve(g3, IsotropicHarmonicOscillator3D()),
            dimensions=3, matrix_dimension=(n_3d - 2) ** 3
        )
        return {"1D": p1, "2D": p2, "3D": p3}

    @classmethod
    def benchmark_grid_scaling(
        cls,
        point_counts: Sequence[int] = (60, 120, 240),
        num_eigenvalues: int = 3
    ) -> ScalingBenchmarkReport:
        """Measures 1D runtime and memory scaling across grid resolutions."""
        dims: List[int] = []
        times: List[float] = []
        mems: List[float] = []
        opt = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False, run_stability_check=False))

        for n in sorted(set(int(p) for p in point_counts)):
            grid = SpatialGrid(-7.0, 7.0, n)
            _, prof = cls.profile_callable(
                f"1d_n{n}", lambda _g=grid: opt.solve_system(_g, HarmonicOscillator(), num_eigenvalues=num_eigenvalues),
                dimensions=1, matrix_dimension=n - 2
            )
            dims.append(n - 2)
            times.append(max(prof.elapsed_seconds, 1e-7))
            mems.append(prof.peak_memory_mb)

        exp_est: Optional[float] = None
        if len(dims) >= 2:
            slope, _ = np.polyfit(np.log(dims), np.log(times), 1)
            exp_est = float(slope)

        return ScalingBenchmarkReport(
            label="1d_grid_scaling",
            matrix_dimensions=dims,
            elapsed_seconds=times,
            peak_memory_mb=mems,
            estimated_time_complexity_exponent=exp_est
        )

    @classmethod
    def benchmark_time_integrators(
        cls,
        grid_points: int = 128,
        t_end: float = 0.1
    ) -> Dict[str, WorkloadProfile]:
        """Compares RK4, Crank-Nicolson, and Split-Operator execution time and memory."""
        grid = SpatialGrid(-10.0, 10.0, grid_points, boundary_condition=BoundaryCondition.DIRICHLET)
        wf0 = InitialStateBuilder.gaussian_wavepacket(grid, x0=-1.0, sigma=0.8, k0=1.5)
        tdse = TimeDependentSchrodingerEngine(mass=1.0, hbar=1.0)
        fp = FreeParticle()

        specs = [
            ("rk4", IntegratorType.RK4, 1e-3),
            ("crank_nicolson", IntegratorType.CRANK_NICOLSON, 5e-3),
            ("split_operator", IntegratorType.SPLIT_OPERATOR, 5e-3)
        ]
        profiles: Dict[str, WorkloadProfile] = {}
        for name, method, dt in specs:
            _, prof = cls.profile_callable(
                f"integrator_{name}",
                lambda _m=method, _dt=dt: tdse.propagate(
                    grid, fp, wf0, t_end=t_end, dt=_dt, method=_m,
                    store_intermediate_states=False, compute_observables=False
                ),
                dimensions=1, matrix_dimension=grid_points
            )
            profiles[name] = prof
        return profiles

    @staticmethod
    def run_independent_parallel(
        callables: Sequence[Callable[[], Any]],
        max_workers: int = 2
    ) -> List[Any]:
        """Executes independent experiments deterministically in input order with bounded workers."""
        if not callables:
            return []
        workers = max(1, min(int(max_workers), len(callables)))
        if workers == 1:
            return [fn() for fn in callables]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fn) for fn in callables]
            return [f.result() for f in futures]
