"""
Final Scientific Benchmark Suite (v1.0.0) covering all 18 required quantum models.

Explicitly distinguishes:
  - ANALYTICAL_VERIFICATION: Compared against an independent closed-form or exact
    transcendental mathematical solution.
  - NUMERICAL_CROSS_VALIDATION: Compared against an independent numerical method
    (e.g., dense vs. sparse, variational vs. finite-difference, perturbation vs. exact matrix).
  - PHYSICAL_CONSISTENCY_CHECK: Verified via conservation laws, Hermiticity, and bounds.

NEVER claims EXPERIMENTAL_VALIDATION without actual laboratory measurement data.
"""

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Literal, Optional, Union
import numpy as np

from ._version import __version__
from .numerical.grid import SpatialGrid, BoundaryCondition
from .potentials import (
    InfiniteSquareWell,
    FiniteSquareWell,
    HarmonicOscillator,
    QuarticAnharmonicOscillator,
    FreeParticle,
    BarrierPotential,
    DoubleWell
)
from .optimization import OptimizationEngine, OptimizationConfig
from .scattering import ScatteringEngine
from .dynamics import TimeDependentSchrodingerEngine, IntegratorType, InitialStateBuilder
from .coupled import CoupledQuantumSystem
from .perturbation import MonomialPotential, PerturbationSystem, VariationalSolver
from .quantum_info import EntanglementAnalyzer
from .statistical import TwoLevelThermalSystem, QuantumOscillatorThermalModel, ThermalDensityMatrix
from .multidim import (
    Grid2D,
    Grid3D,
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D,
    MultiDimensionalSolverConfig,
    EigenvalueSolver2D,
    EigenvalueSolver3D,
    MultiDimensionalAnalyticalBenchmarks
)
from .reliability import ReferenceSolutionManager, ErrorEstimationEngine


VerificationCategory = Literal[
    "ANALYTICAL_VERIFICATION",
    "NUMERICAL_CROSS_VALIDATION",
    "PHYSICAL_CONSISTENCY_CHECK"
]


@dataclass
class BenchmarkEntry:
    benchmark_id: int
    name: str
    verification_category: VerificationCategory
    numerical_value: Any
    reference_value: Any
    absolute_error: Optional[float]
    relative_error: Optional[float]
    tolerance: float
    passed: bool
    solver_configuration: Dict[str, Any]
    elapsed_seconds: float
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FinalScientificBenchmarkSuite:
    """Executes and reports all 18 Milestone 25 scientific benchmarks."""

    def __init__(self) -> None:
        self.refs = ReferenceSolutionManager()
        self.opt = OptimizationEngine(
            OptimizationConfig(enable_cache=False, monitor_performance=False, run_stability_check=False)
        )

    def run_all(self) -> Dict[str, Any]:
        entries: List[BenchmarkEntry] = [
            self._b01_infinite_square_well(),
            self._b02_finite_square_well(),
            self._b03_harmonic_oscillator(),
            self._b04_anharmonic_oscillator(),
            self._b05_free_particle(),
            self._b06_quantum_tunneling(),
            self._b07_gaussian_wavepacket(),
            self._b08_double_well(),
            self._b09_coupled_two_channel(),
            self._b10_perturbative_harmonic_oscillator(),
            self._b11_variational_ground_state(),
            self._b12_two_level_quantum_system(),
            self._b13_bell_state(),
            self._b14_thermal_harmonic_oscillator(),
            self._b15_2d_infinite_square_well(),
            self._b16_2d_harmonic_oscillator(),
            self._b17_3d_infinite_cubic_box(),
            self._b18_3d_harmonic_oscillator()
        ]
        passed = sum(1 for e in entries if e.passed)
        return {
            "version": __version__,
            "total_benchmarks": len(entries),
            "passed": passed,
            "failed": len(entries) - passed,
            "all_passed": (passed == len(entries)),
            "experimental_validation_claimed": False,
            "benchmarks": [e.to_dict() for e in entries]
        }

    def _b01_infinite_square_well(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(0.0, 1.0, 200, boundary_condition=BoundaryCondition.DIRICHLET)
        res = self.opt.solve_system(grid, InfiniteSquareWell(1.0, 0.5), num_eigenvalues=3)
        ref = self.refs.infinite_square_well(1.0, 0.5, num_states=3).reference_data["energies"]
        m = ErrorEstimationEngine.compute_discrete_metrics(res.energies, ref)
        tol = 2e-2
        return BenchmarkEntry(
            1, "Infinite Square Well", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), ref.tolist(), m.max_absolute_error, m.max_relative_error,
            tol, m.max_absolute_error <= tol, {"points": 200, "states": 3},
            time.perf_counter() - t0, "Closed-form E_n = n^2 pi^2 / (2 L^2)."
        )

    def _b02_finite_square_well(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(-8.0, 8.0, 280, boundary_condition=BoundaryCondition.DIRICHLET)
        fsw = FiniteSquareWell(depth=12.0, width=2.0, center=0.0)
        ref = self.refs.finite_square_well(depth=12.0, width=2.0).reference_data["energies"]
        res = self.opt.solve_system(grid, fsw, num_eigenvalues=len(ref))
        m = ErrorEstimationEngine.compute_discrete_metrics(res.energies, ref)
        tol = 3e-2
        return BenchmarkEntry(
            2, "Finite Square Well", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), ref.tolist(), m.max_absolute_error, m.max_relative_error,
            tol, m.max_absolute_error <= tol, {"points": 280, "depth": 12.0, "width": 2.0},
            time.perf_counter() - t0, "Independent transcendental even/odd root reference."
        )

    def _b03_harmonic_oscillator(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(-8.0, 8.0, 220, boundary_condition=BoundaryCondition.DIRICHLET)
        res = self.opt.solve_system(grid, HarmonicOscillator(1.0, 1.0), num_eigenvalues=4)
        ref = self.refs.harmonic_oscillator(num_states=4).reference_data["energies"]
        m = ErrorEstimationEngine.compute_discrete_metrics(res.energies, ref)
        tol = 5e-3
        return BenchmarkEntry(
            3, "1D Harmonic Oscillator", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), ref.tolist(), m.max_absolute_error, m.max_relative_error,
            tol, m.max_absolute_error <= tol, {"points": 220, "states": 4},
            time.perf_counter() - t0, "Closed-form E_n = hbar*omega*(n + 1/2)."
        )

    def _b04_anharmonic_oscillator(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        pot = QuarticAnharmonicOscillator(quadratic_coeff=0.5, quartic_coeff=0.1)
        g_coarse = SpatialGrid(-7.0, 7.0, 160)
        g_fine = SpatialGrid(-7.0, 7.0, 320)
        e_c = float(self.opt.solve_system(g_coarse, pot, num_eigenvalues=1).energies[0])
        e_f = float(self.opt.solve_system(g_fine, pot, num_eigenvalues=1).energies[0])
        err = abs(e_c - e_f)
        tol = 1e-3
        return BenchmarkEntry(
            4, "Quartic Anharmonic Oscillator", "NUMERICAL_CROSS_VALIDATION",
            e_c, e_f, err, err / abs(e_f), tol, (err <= tol and e_f > 0.5),
            {"coarse_points": 160, "fine_points": 320, "quartic": 0.1},
            time.perf_counter() - t0, "No elementary closed form; cross-validated via 2x grid refinement and E_0 > 0.5."
        )

    def _b05_free_particle(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        k_val = 2.0 * math.pi / 4.0
        ref = self.refs.free_particle(k=k_val, mass=1.0, hbar=1.0).reference_data["energy"]
        grid = SpatialGrid(0.0, 4.0, 120, boundary_condition=BoundaryCondition.PERIODIC)
        res = self.opt.solve_system(grid, FreeParticle(), num_eigenvalues=3)
        # First excited periodic pair has k = +/- 2*pi/L
        num_e = float(res.energies[1])
        err = abs(num_e - ref)
        tol = 1e-2
        return BenchmarkEntry(
            5, "Free Particle (Periodic Box)", "ANALYTICAL_VERIFICATION",
            num_e, ref, err, err / ref, tol, err <= tol, {"L": 4.0, "points": 120, "bc": "periodic"},
            time.perf_counter() - t0, "Exact dispersion E(k) = hbar^2 k^2 / (2m) for k = 2*pi/L."
        )

    def _b06_quantum_tunneling(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        barrier = BarrierPotential(height=5.0, width=1.0, center=0.0)
        state = ScatteringEngine().solve_scattering(barrier, energy=3.0)
        ref = self.refs.tunneling_barrier(energy=3.0, barrier_height=5.0, barrier_width=1.0).reference_data["transmission"]
        err = abs(state.transmission - ref)
        cons = abs(state.transmission + state.reflection - 1.0)
        tol = 1e-6
        return BenchmarkEntry(
            6, "Quantum Tunneling (Rectangular Barrier)", "ANALYTICAL_VERIFICATION",
            state.transmission, ref, err, err / ref, tol, (err <= tol and cons <= 1e-10),
            {"E": 3.0, "V0": 5.0, "L": 1.0}, time.perf_counter() - t0,
            f"Exact analytical barrier T(E) & conservation |R+T-1|={cons:.1e}."
        )

    def _b07_gaussian_wavepacket(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(-12.0, 12.0, 200, boundary_condition=BoundaryCondition.DIRICHLET)
        wf0 = InitialStateBuilder.gaussian_wavepacket(grid, x0=-2.0, sigma=0.8, k0=2.0)
        res = TimeDependentSchrodingerEngine().propagate(
            grid, FreeParticle(), wf0, t_end=0.5, dt=5e-3, method=IntegratorType.SPLIT_OPERATOR, save_every=10
        )
        ref = self.refs.gaussian_wavepacket(grid.grid, t=0.5, x0=-2.0, sigma=0.8, k0=2.0).reference_data["psi"]
        fm = ErrorEstimationEngine.compute_function_metrics(grid.grid, res.evolution.final_state.psi, ref, align_phase=False)
        tol = 5e-3
        return BenchmarkEntry(
            7, "Free Gaussian Wavepacket Dispersion", "ANALYTICAL_VERIFICATION",
            fm.continuous_l2_error, 0.0, fm.continuous_l2_error, fm.continuous_relative_l2_error,
            tol, fm.continuous_l2_error <= tol, {"integrator": "split_operator", "t_end": 0.5, "dt": 5e-3},
            time.perf_counter() - t0, "Exact complex free-particle propagator comparison."
        )

    def _b08_double_well(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(-5.0, 5.0, 220)
        res = self.opt.solve_system(grid, DoubleWell(a=0.5, b=2.0, c=0.0), num_eigenvalues=4)
        splitting = float(res.energies[1] - res.energies[0])
        gap_next = float(res.energies[2] - res.energies[1])
        passed = (splitting > 0.0) and (splitting < gap_next) and (res.max_residual < 1e-6)
        return BenchmarkEntry(
            8, "Symmetric Double-Well Potential", "PHYSICAL_CONSISTENCY_CHECK",
            {"E0": float(res.energies[0]), "E1": float(res.energies[1]), "doublet_splitting": splitting},
            {"expected": "0 < E1 - E0 < E2 - E1"}, res.max_residual, None, 1e-6, passed,
            {"points": 220, "a": 0.5, "b": 2.0}, time.perf_counter() - t0,
            "Verified tunneling doublet hierarchy and eigenpair residual."
        )

    def _b09_coupled_two_channel(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(0.0, math.pi, 60)
        well = InfiniteSquareWell(width=math.pi, center=0.5 * math.pi)
        delta = 0.25
        c_sys = CoupledQuantumSystem.from_channels(grid, [well, well], couplings={(0, 1): delta})
        c_res = c_sys.solve_eigenstates(num_eigenvalues=2)
        e_split = float(c_res.energies[1] - c_res.energies[0])
        ref_split = 2.0 * delta
        err = abs(e_split - ref_split)
        tol = 1e-4
        return BenchmarkEntry(
            9, "Coupled Two-Channel System", "ANALYTICAL_VERIFICATION",
            e_split, ref_split, err, err / ref_split, tol, err <= tol,
            {"channels": 2, "coupling": delta}, time.perf_counter() - t0,
            "Exact identical-channel splitting E_+ - E_- = 2*|Delta|."
        )

    def _b10_perturbative_harmonic_oscillator(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(-8.0, 8.0, 200)
        lam = 0.02
        p_sys = PerturbationSystem.from_single_channel(
            grid, HarmonicOscillator(), MonomialPotential(power=4, coeff=1.0),
            lambda_strength=lam, num_unperturbed_states=10
        )
        nd = p_sys.solve_non_degenerate(target_states=[0], order=2)[0]
        ref = self.refs.perturbative_harmonic_oscillator(n=0, kind="quartic", strength=lam).reference_data["E_approx_2nd"]
        err = abs(nd.total_approximate_energy - ref)
        tol = 1e-3
        return BenchmarkEntry(
            10, "Perturbative Harmonic Oscillator (Quartic)", "ANALYTICAL_VERIFICATION",
            nd.total_approximate_energy, ref, err, err / ref, tol, err <= tol,
            {"lambda": lam, "order": 2, "basis": 10}, time.perf_counter() - t0,
            "Compared against exact analytical 2nd-order quartic QHO formula."
        )

    def _b11_variational_ground_state(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        grid = SpatialGrid(-7.0, 7.0, 180)
        v_res = VariationalSolver(grid, HarmonicOscillator()).optimize(
            lambda x, p: np.exp(-max(p[0], 0.05) * (x ** 2)), initial_params=[0.9], compare_with_numerical=True
        )
        err = abs(v_res.optimal_energy - 0.5)
        tol = 2e-3
        return BenchmarkEntry(
            11, "Variational Ground-State Energy", "ANALYTICAL_VERIFICATION",
            v_res.optimal_energy, 0.5, err, err / 0.5, tol,
            bool(v_res.upper_bound_verified) and err <= tol,
            {"trial": "Gaussian exp(-a*x^2)"}, time.perf_counter() - t0,
            "Verified Rayleigh-Ritz upper bound and convergence to exact E_0 = 0.5."
        )

    def _b12_two_level_quantum_system(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        tls = TwoLevelThermalSystem(e0=0.0, e1=2.0)
        rep = tls.solve(tls.schottky_peak_temperature)
        ref_peak = 0.4392288
        err = abs(rep.heat_capacity - ref_peak)
        tol = 1e-4
        return BenchmarkEntry(
            12, "Two-Level Quantum System (Schottky Peak)", "ANALYTICAL_VERIFICATION",
            rep.heat_capacity, ref_peak, err, err / ref_peak, tol, err <= tol,
            {"gap": 2.0, "T_peak": tls.schottky_peak_temperature}, time.perf_counter() - t0,
            "Exact universal two-level Schottky heat capacity maximum."
        )

    def _b13_bell_state(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        bell = EntanglementAnalyzer.bell_state("phi+")
        rep = EntanglementAnalyzer.analyze_bipartite(bell, dim_a=2, dim_b=2, base=2.0)
        ref = self.refs.bell_state("phi+").reference_data["entanglement_entropy_bits"]
        err = abs((rep.entanglement_entropy or 0.0) - ref)
        tol = 1e-10
        return BenchmarkEntry(
            13, "Bell State Entanglement", "ANALYTICAL_VERIFICATION",
            rep.entanglement_entropy, ref, err, err / ref, tol,
            (err <= tol and rep.schmidt is not None and rep.schmidt.schmidt_rank == 2),
            {"state": "phi+", "dim": "2x2"}, time.perf_counter() - t0,
            "Exact Schmidt rank 2 and entanglement entropy S = 1.0 bit."
        )

    def _b14_thermal_harmonic_oscillator(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        model = QuantumOscillatorThermalModel(omega=1.0)
        cmp_rep = model.compare_with_truncated_numerical(temperature=1.5, num_states=40)
        tol = 1e-6
        return BenchmarkEntry(
            14, "Thermal Harmonic Oscillator", "ANALYTICAL_VERIFICATION",
            cmp_rep.numerical_internal_energy, cmp_rep.analytical_internal_energy,
            cmp_rep.internal_energy_error,
            cmp_rep.internal_energy_error / cmp_rep.analytical_internal_energy,
            tol, cmp_rep.internal_energy_error <= tol,
            {"T": 1.5, "num_states": 40}, time.perf_counter() - t0,
            "Truncated numerical canonical sum vs exact U = (hbar*omega/2) coth(beta*hbar*omega/2)."
        )

    def _b15_2d_infinite_square_well(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        g2 = Grid2D((0.0, 1.0), (0.0, 1.0), nx=31, ny=31)
        res = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(g2, InfiniteSquareWell2D())
        cmp = MultiDimensionalAnalyticalBenchmarks.compare_result("infinite_square_well_2d", res)
        tol = 1e-2
        return BenchmarkEntry(
            15, "2D Infinite Square Well", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), cmp.analytical_energies.tolist(),
            cmp.max_absolute_error, cmp.max_relative_error, tol,
            (cmp.max_relative_error <= tol and cmp.degeneracy_match),
            {"grid": "31x31", "states": 4}, time.perf_counter() - t0,
            "Analytical 2D box eigenvalues and 2-fold (1,2)/(2,1) degeneracy."
        )

    def _b16_2d_harmonic_oscillator(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        g2 = Grid2D((-5.5, 5.5), (-5.5, 5.5), nx=31, ny=31)
        res = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=6)).solve(g2, IsotropicHarmonicOscillator2D())
        cmp = MultiDimensionalAnalyticalBenchmarks.compare_result("harmonic_oscillator_2d", res)
        tol = 3e-2
        return BenchmarkEntry(
            16, "2D Isotropic Harmonic Oscillator", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), cmp.analytical_energies.tolist(),
            cmp.max_absolute_error, cmp.max_relative_error, tol,
            (cmp.max_absolute_error <= tol and cmp.degeneracy_match),
            {"grid": "31x31", "states": 6}, time.perf_counter() - t0,
            "Analytical E(nx, ny) = nx + ny + 1 with shell degeneracies 1, 2, 3."
        )

    def _b17_3d_infinite_cubic_box(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        g3 = Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=13, ny=13, nz=13)
        res = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(g3, InfiniteCubicBox3D())
        cmp = MultiDimensionalAnalyticalBenchmarks.compare_result("infinite_cubic_box_3d", res)
        tol = 3e-2
        return BenchmarkEntry(
            17, "3D Infinite Cubic Box", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), cmp.analytical_energies.tolist(),
            cmp.max_absolute_error, cmp.max_relative_error, tol,
            (cmp.max_relative_error <= tol and cmp.degeneracy_match),
            {"grid": "13x13x13", "states": 4}, time.perf_counter() - t0,
            "Analytical 3D box eigenvalues and 3-fold excited degeneracy."
        )

    def _b18_3d_harmonic_oscillator(self) -> BenchmarkEntry:
        t0 = time.perf_counter()
        g3 = Grid3D((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5), nx=13, ny=13, nz=13)
        res = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(g3, IsotropicHarmonicOscillator3D())
        cmp = MultiDimensionalAnalyticalBenchmarks.compare_result("harmonic_oscillator_3d", res)
        tol = 0.15
        return BenchmarkEntry(
            18, "3D Isotropic Harmonic Oscillator", "ANALYTICAL_VERIFICATION",
            res.energies.tolist(), cmp.analytical_energies.tolist(),
            cmp.max_absolute_error, cmp.max_relative_error, tol,
            (cmp.max_absolute_error <= tol and cmp.degeneracy_match),
            {"grid": "13x13x13", "states": 4}, time.perf_counter() - t0,
            "Analytical E(nx, ny, nz) = nx + ny + nz + 3/2 with 3-fold 1st excited shell."
        )

    def export_report(self, filepath: Union[str, Path]) -> Path:
        report = self.run_all()
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=4, default=str), encoding="utf-8")
        return path
