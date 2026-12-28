"""
Analytical periodic benchmarks (A-E) and FDM vs. Fourier Spectral vs. Fourier Pseudospectral
accuracy, convergence, runtime, and memory comparison framework.

Exact Mathieu reference derivation (Benchmarks C & D):
  For H = -(hbar^2 / 2m) d^2/dx^2 + V_0 cos(2*pi*x / L) on periodic [0, L):
    Let z = pi*x / L and E_R = hbar^2 * pi^2 / (2 * m * L^2), q = V_0 / (2 * E_R).
    L-periodic solutions in x correspond strictly to pi-periodic Mathieu functions
    ce_{2r}(z, q) and se_{2r}(z, q), giving exact eigenvalues:
      E in { E_R * a_0(q), E_R * b_2(q), E_R * a_2(q), E_R * b_4(q), E_R * a_4(q), ... }.
  For the periodic harmonic-like potential V(x) = V_0 * (1 - cos(2*pi*x / L))
  with V_0 = m * omega^2 * (L / (2*pi))^2:
    V(x) = 0.5 * m * omega^2 * x^2 + O(x^4) near x = 0, is C^infinity periodic on [-L/2, L/2),
    and has exact eigenvalues E = V_0 + E_R * lambda(q) (by x -> x + L/2 translational symmetry).
"""

from dataclasses import dataclass, asdict
import math
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence
import numpy as np
from scipy.special import mathieu_a, mathieu_b

from schrodinger.numerical.grid import BoundaryCondition, SpatialGrid
from schrodinger.potentials import FreeParticle, Potential
from schrodinger.optimization import OptimizationConfig, OptimizationEngine
from schrodinger.reliability.error_estimation import ErrorEstimationEngine
from .grid import FourierGrid, resolve_hbar
from .fft_engine import FourierTransformEngine
from .differentiation import SpectralDifferentiationEngine
from .operators import FourierKineticOperator, SpectralHamiltonian
from .solver import SpectralEigenvalueSolver, SpectralSolverConfig
from .dynamics import FourierTimeEvolutionSolver, SpectralEvolutionConfig


class PeriodicCosinePotential(Potential):
    """Smooth periodic cosine potential V(x) = amplitude * cos(2 * pi * x / period)."""

    def __init__(
        self,
        amplitude: float = 2.0,
        period: float = 2.0 * math.pi,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        self.amplitude = float(amplitude)
        self.period = float(period)

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        return self.amplitude * np.cos((2.0 * np.pi / self.period) * x_arr)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self._evaluate(x)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.evaluate(x)


class PeriodicHarmonicPotential(Potential):
    """
    Mathematically justified C^infinity periodic harmonic-like potential on [-L/2, L/2):
        V(x) = m * omega^2 * (L / (2*pi))^2 * (1 - cos(2*pi*x / L))
             = 0.5 * m * omega^2 * x^2 - (m*omega^2 / 24) * (2*pi/L)^2 * x^4 + ...
    """

    def __init__(
        self,
        length: float = 2.0 * math.pi,
        mass: float = 1.0,
        omega: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        self.length = float(length)
        self.mass = float(mass)
        self.omega = float(omega)
        self.amplitude = self.mass * (self.omega ** 2) * ((self.length / (2.0 * math.pi)) ** 2)

    def _evaluate(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        return self.amplitude * (1.0 - np.cos((2.0 * np.pi / self.length) * x_arr))

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self._evaluate(x)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.evaluate(x)


def exact_mathieu_periodic_energies(
    amplitude: float,
    length: float,
    num_states: int,
    mass: float = 1.0,
    hbar: float = 1.0,
    constant_offset: float = 0.0
) -> np.ndarray:
    """
    Computes exact L-periodic eigenvalues for V(x) = constant_offset +/- amplitude * cos(2*pi*x/L)
    using SciPy's independent Mathieu characteristic value functions.
    """
    e_r = (hbar ** 2) * (math.pi ** 2) / (2.0 * mass * (length ** 2))
    q = abs(float(amplitude)) / (2.0 * e_r)
    vals: List[float] = [float(constant_offset + e_r * mathieu_a(0, q))]
    r = 1
    while len(vals) < num_states + 4:
        vals.append(float(constant_offset + e_r * mathieu_b(2 * r, q)))
        vals.append(float(constant_offset + e_r * mathieu_a(2 * r, q)))
        r += 1
    vals.sort()
    return np.asarray(vals[:num_states], dtype=np.float64)


def exact_periodic_free_particle_energies(
    length: float,
    num_states: int,
    mass: float = 1.0,
    hbar: float = 1.0
) -> np.ndarray:
    """Exact sorted L-periodic free-particle eigenvalues E_n = hbar^2 (2*pi*n/L)^2 / (2m)."""
    vals: List[float] = [0.0]
    n = 1
    while len(vals) < num_states + 2:
        e_n = (hbar ** 2) * ((2.0 * math.pi * n / length) ** 2) / (2.0 * mass)
        vals.append(float(e_n))
        vals.append(float(e_n))
        n += 1
    return np.asarray(vals[:num_states], dtype=np.float64)


@dataclass
class MethodComparisonRecord:
    """Accuracy, residual, runtime, and peak memory metrics for one solver at one resolution."""
    method_name: str
    grid_points: int
    energies: List[float]
    max_abs_energy_error: float
    max_rel_energy_error: Optional[float]
    ground_eigenfunction_l2_error: Optional[float]
    max_residual: float
    max_normalization_error: float
    max_orthogonality_error: float
    elapsed_seconds: float
    peak_memory_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConvergenceStudyReport:
    """Multi-resolution comparison between FDM, Fourier Spectral (Galerkin), and Fourier Pseudospectral."""
    problem_name: str
    grid_points_tested: List[int]
    reference_energies: List[float]
    records: List[MethodComparisonRecord]

    def records_for(self, method_name: str) -> List[MethodComparisonRecord]:
        return [r for r in self.records if r.method_name == method_name]


class SpectralConvergenceAnalyzer:
    """
    Compares:
      1. Existing Finite Difference Method (2nd-order periodic `OptimizationEngine`)
      2. Fourier Spectral Method (Galerkin projection in plane-wave basis)
      3. Fourier Pseudospectral Method (matrix-free FFT collocation eigensolver)
    """

    @staticmethod
    def _measure_profile(fn: Callable[[], Any]) -> tuple:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        t0 = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return out, float(elapsed), float(peak_b / (1024.0 ** 2))

    @classmethod
    def compare_methods(
        cls,
        potential: Potential,
        x_min: float,
        x_max: float,
        reference_energies: Sequence[float],
        point_counts: Sequence[int] = (16, 24, 32, 48),
        num_states: int = 4,
        mass: float = 1.0,
        hbar: float = 1.0,
        problem_name: str = "periodic_cosine_potential"
    ) -> ConvergenceStudyReport:
        ref = np.asarray(reference_energies[:num_states], dtype=np.float64)
        fdm_engine = OptimizationEngine(
            OptimizationConfig(accuracy_order=2, enable_cache=False, monitor_performance=False, run_stability_check=False)
        )
        records: List[MethodComparisonRecord] = []

        # High-resolution spectral reference eigenfunction for ground-state L2 comparison
        ref_n = max(max(point_counts) * 2, 128)
        ref_grid = FourierGrid(x_min, x_max, ref_n)
        ref_h = SpectralHamiltonian(ref_grid, potential, mass=mass, hbar=hbar)
        ref_sol = SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=1, method="galerkin")).solve(ref_h)
        ref_ground_coeffs = FourierTransformEngine.fourier_coefficients(ref_sol.wavefunctions[0].psi, ref_grid)

        def _eval_ref_ground(x_pts: np.ndarray) -> np.ndarray:
            # Evaluate Fourier series of high-res ground state at arbitrary x_pts
            k_ref = ref_grid.k.astype(np.float64)
            return np.dot(np.exp(1j * np.outer(x_pts, k_ref)), ref_ground_coeffs)

        for n in sorted(set(int(p) for p in point_counts)):
            # 1. Existing Finite Difference Method (periodic)
            sg = SpatialGrid(x_min, x_max, n, boundary_condition=BoundaryCondition.PERIODIC)
            fdm_res, t_fdm, mem_fdm = cls._measure_profile(
                lambda _g=sg: fdm_engine.solve_system(_g, potential, num_eigenvalues=num_states, mass=mass, hbar=hbar)
            )
            e_fdm = np.asarray(fdm_res.energies[:num_states], dtype=np.float64)
            m_fdm = ErrorEstimationEngine.compute_discrete_metrics(e_fdm, ref)
            ref_psi_fdm = _eval_ref_ground(sg.grid)
            fm_fdm = ErrorEstimationEngine.compute_function_metrics(
                sg.grid, fdm_res.wavefunctions[0].psi, ref_psi_fdm, align_phase=True
            )
            fdm_norm_err = max(abs(wf.norm - 1.0) for wf in fdm_res.wavefunctions[:num_states])
            records.append(
                MethodComparisonRecord(
                    method_name="fdm_2nd_order",
                    grid_points=n,
                    energies=e_fdm.tolist(),
                    max_abs_energy_error=m_fdm.max_absolute_error,
                    max_rel_energy_error=m_fdm.max_relative_error,
                    ground_eigenfunction_l2_error=fm_fdm.continuous_l2_error,
                    max_residual=float(fdm_res.max_residual),
                    max_normalization_error=float(fdm_norm_err),
                    max_orthogonality_error=0.0,
                    elapsed_seconds=t_fdm,
                    peak_memory_mb=mem_fdm
                )
            )

            # 2. Fourier Spectral Method (Galerkin) & 3. Fourier Pseudospectral (Matrix-Free)
            fg = FourierGrid(x_min, x_max, n)
            sh = SpectralHamiltonian(fg, potential, mass=mass, hbar=hbar)
            ref_psi_fg = _eval_ref_ground(fg.x)

            for label, solver_method in (
                ("fourier_spectral_galerkin", "galerkin"),
                ("fourier_pseudospectral", "lobpcg" if n > 3 * num_states + 4 else "matrix_free_eigsh")
            ):
                s_cfg = SpectralSolverConfig(num_eigenvalues=num_states, method=solver_method, tolerance=1e-11)  # type: ignore[arg-type]
                sp_res, t_sp, mem_sp = cls._measure_profile(
                    lambda _c=s_cfg: SpectralEigenvalueSolver(_c).solve(sh)
                )
                m_sp = ErrorEstimationEngine.compute_discrete_metrics(sp_res.energies, ref)
                # Phase-aligned periodic L2 error
                psi_num = sp_res.wavefunctions[0].psi
                ov = fg.inner_product(psi_num, ref_psi_fg)
                aligned = psi_num * (ov / abs(ov)) if abs(ov) > 1e-15 else psi_num
                wf_l2_err = fg.norm(aligned - ref_psi_fg)

                records.append(
                    MethodComparisonRecord(
                        method_name=label,
                        grid_points=n,
                        energies=sp_res.energies.tolist(),
                        max_abs_energy_error=m_sp.max_absolute_error,
                        max_rel_energy_error=m_sp.max_relative_error,
                        ground_eigenfunction_l2_error=float(wf_l2_err),
                        max_residual=sp_res.max_residual,
                        max_normalization_error=sp_res.max_normalization_error,
                        max_orthogonality_error=sp_res.max_orthogonality_error,
                        elapsed_seconds=t_sp,
                        peak_memory_mb=mem_sp
                    )
                )

        return ConvergenceStudyReport(
            problem_name=problem_name,
            grid_points_tested=sorted(set(int(p) for p in point_counts)),
            reference_energies=ref.tolist(),
            records=records
        )


@dataclass
class SpectralBenchmarkResult:
    """Single analytical benchmark verification outcome."""
    benchmark_id: str
    name: str
    max_error: float
    tolerance: float
    norm_error: float
    passed: bool
    details: Dict[str, Any]


class SpectralBenchmarkSuite:
    """Independent analytical verification benchmarks A-E for Milestone 26."""

    @staticmethod
    def benchmark_a_periodic_free_particle(points: int = 32, length: float = 2.0 * math.pi) -> SpectralBenchmarkResult:
        """Benchmark A: Periodic free particle V(x) = 0 vs exact E_n = hbar^2 (2*pi*n/L)^2 / (2m)."""
        grid = FourierGrid(0.0, length, points=points)
        ham = SpectralHamiltonian(grid, FreeParticle(), mass=1.0, hbar=1.0)
        res = SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=5, method="galerkin")).solve(ham)
        ref = exact_periodic_free_particle_energies(length, num_states=5, mass=1.0, hbar=1.0)
        err = float(np.max(np.abs(res.energies - ref)))
        tol = 1e-11
        return SpectralBenchmarkResult(
            "A", "Periodic Free Particle", err, tol, res.max_normalization_error,
            (err <= tol and res.max_normalization_error <= 1e-12),
            {"numerical_energies": res.energies.tolist(), "analytical_energies": ref.tolist()}
        )

    @staticmethod
    def benchmark_b_periodic_plane_wave(points: int = 32, mode_n: int = 3, length: float = 2.0 * math.pi) -> SpectralBenchmarkResult:
        """Benchmark B: Exact plane wave psi(x) = exp(i k_n x)/sqrt(L) derivative, kinetic & spectrum checks."""
        grid = FourierGrid(0.0, length, points=points)
        k_n = 2.0 * math.pi * mode_n / length
        psi = np.exp(1j * k_n * grid.x) / math.sqrt(length)

        d1 = SpectralDifferentiationEngine.first_derivative(psi, grid)
        d2 = SpectralDifferentiationEngine.second_derivative(psi, grid)
        kin = FourierKineticOperator(grid, mass=1.0, hbar=1.0)
        t_psi = kin.apply(psi)
        e_exact = 0.5 * (k_n ** 2)

        err_d1 = float(np.max(np.abs(d1 - 1j * k_n * psi)))
        err_d2 = float(np.max(np.abs(d2 + (k_n ** 2) * psi)))
        err_t = float(np.max(np.abs(t_psi - e_exact * psi)))
        max_err = max(err_d1, err_d2, err_t)
        norm_err = abs(grid.norm(psi) - 1.0)
        tol = 1e-11
        return SpectralBenchmarkResult(
            "B", "Periodic Plane Wave", max_err, tol, norm_err,
            (max_err <= tol and norm_err <= 1e-12),
            {"k_n": k_n, "exact_kinetic_energy": e_exact, "err_d1": err_d1, "err_d2": err_d2, "err_T": err_t}
        )

    @staticmethod
    def benchmark_c_periodic_harmonic_like(points: int = 48, length: float = 2.0 * math.pi) -> SpectralBenchmarkResult:
        """Benchmark C: Smooth periodic harmonic-like potential V(x) = V_0*(1 - cos(2*pi*x/L)) vs exact Mathieu."""
        pot = PeriodicHarmonicPotential(length=length, mass=1.0, omega=1.5)
        grid = FourierGrid(-0.5 * length, 0.5 * length, points=points)
        ham = SpectralHamiltonian(grid, pot, mass=1.0, hbar=1.0)
        res = SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=4, method="lobpcg", tolerance=1e-11)).solve(ham)
        ref = exact_mathieu_periodic_energies(pot.amplitude, length, num_states=4, constant_offset=pot.amplitude)
        err = float(np.max(np.abs(res.energies - ref)))
        tol = 1e-9
        return SpectralBenchmarkResult(
            "C", "Periodic Harmonic-Like Potential (Mathieu)", err, tol, res.max_normalization_error,
            (err <= tol and res.max_residual <= 1e-8),
            {"numerical_energies": res.energies.tolist(), "mathieu_reference": ref.tolist(), "max_residual": res.max_residual}
        )

    @staticmethod
    def benchmark_d_periodic_cosine(points: int = 48, amplitude: float = 2.5, length: float = 2.0 * math.pi) -> SpectralBenchmarkResult:
        """Benchmark D: Periodic cosine potential V(x) = V_0 * cos(2*pi*x/L) vs exact Mathieu eigenvalues."""
        pot = PeriodicCosinePotential(amplitude=amplitude, period=length)
        grid = FourierGrid(0.0, length, points=points)
        ham = SpectralHamiltonian(grid, pot, mass=1.0, hbar=1.0)
        res = SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=5, method="lobpcg", tolerance=1e-11)).solve(ham)
        ref = exact_mathieu_periodic_energies(amplitude, length, num_states=5, constant_offset=0.0)
        err = float(np.max(np.abs(res.energies - ref)))
        tol = 1e-9
        return SpectralBenchmarkResult(
            "D", "Periodic Cosine Potential (Mathieu)", err, tol, res.max_normalization_error,
            (err <= tol and res.max_residual <= 1e-8),
            {"numerical_energies": res.energies.tolist(), "mathieu_reference": ref.tolist(), "max_residual": res.max_residual}
        )

    @staticmethod
    def benchmark_e_periodic_wavepacket_propagation(points: int = 64, t_end: float = 0.8) -> SpectralBenchmarkResult:
        """
        Benchmark E: Periodic free-particle wavepacket propagation compared against exact
        analytical Fourier mode sum psi(x, t) = sum_m c_m exp(i k_m x - i E_m t / hbar).
        """
        length = 2.0 * math.pi
        grid = FourierGrid(0.0, length, points=points)
        # Smooth periodic multi-mode wavepacket with exact closed-form evolution
        modes = [0, 1, 2, -1, 3]
        raw_weights = np.array([0.5, 0.8, 0.4, 0.3, 0.2], dtype=np.complex128)
        weights = raw_weights / np.linalg.norm(raw_weights)
        psi0 = np.zeros(points, dtype=np.complex128)
        psi_exact_end = np.zeros(points, dtype=np.complex128)

        for n_mode, w in zip(modes, weights):
            k_m = 2.0 * math.pi * n_mode / length
            e_m = 0.5 * (k_m ** 2)
            basis = np.exp(1j * k_m * grid.x) / math.sqrt(length)
            psi0 += w * basis
            psi_exact_end += w * np.exp(-1j * e_m * t_end) * basis

        evo = FourierTimeEvolutionSolver(grid, mass=1.0, hbar=1.0).propagate(
            psi0,
            FreeParticle(),
            SpectralEvolutionConfig(dt=1e-2, t_end=t_end, save_every=5)
        )
        wf_err = grid.norm(evo.final_state - psi_exact_end)
        tol = 1e-11
        return SpectralBenchmarkResult(
            "E", "Periodic Wavepacket Propagation", wf_err, tol, evo.max_norm_error,
            (wf_err <= tol and evo.max_norm_error <= 1e-12 and evo.max_energy_drift <= 1e-12),
            {"l2_wavefunction_error": wf_err, "max_norm_error": evo.max_norm_error, "max_energy_drift": evo.max_energy_drift}
        )

    @classmethod
    def run_all(cls) -> Dict[str, Any]:
        results = [
            cls.benchmark_a_periodic_free_particle(),
            cls.benchmark_b_periodic_plane_wave(),
            cls.benchmark_c_periodic_harmonic_like(),
            cls.benchmark_d_periodic_cosine(),
            cls.benchmark_e_periodic_wavepacket_propagation()
        ]
        passed = sum(1 for r in results if r.passed)
        return {
            "total": len(results),
            "passed": passed,
            "all_passed": (passed == len(results)),
            "benchmarks": [asdict(r) for r in results]
        }
