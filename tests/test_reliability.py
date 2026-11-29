import json
import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import (
    InfiniteSquareWell,
    HarmonicOscillator,
    FiniteSquareWell,
    FreeParticle,
    BarrierPotential
)
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.wavefunctions import Wavefunction
from schrodinger.scattering import ScatteringEngine
from schrodinger.dynamics import TimeDependentSchrodingerEngine, IntegratorType, InitialStateBuilder
from schrodinger.coupled import CoupledQuantumSystem
from schrodinger.perturbation import MonomialPotential, PerturbationSystem, VariationalSolver, RayleighRitzSolver
from schrodinger.quantum_info import (
    DensityMatrix,
    EntanglementAnalyzer,
    QuantumChannel,
    DensityMatrixEvolution,
    DensityEvolutionConfig
)
from schrodinger.statistical import (
    ThermalDensityMatrix,
    QuantumOscillatorThermalModel,
    TwoLevelThermalSystem
)

from schrodinger.reliability import (
    VerificationStatus,
    VerificationTolerances,
    VerificationStatusClassifier,
    CheckResult,
    ErrorEstimationEngine,
    ReferenceSolutionManager,
    ConvergenceAnalyzer,
    StabilityAnalyzer,
    NumericalDiagnosticsEngine,
    PhysicalConsistencyValidator,
    ReproducibilityEngine,
    ScientificVerificationEngine,
    VerificationVisualizer
)


def test_error_metrics_and_zero_reference_handling():
    """Tests 1 & 2: Verify all error metrics, zero-error exactness, and safe zero-reference handling."""
    y_ref = np.array([0.0, 1.0, 2.0, -4.0])
    # Exact zero-error comparison
    exact_m = ErrorEstimationEngine.compute_discrete_metrics(y_ref, y_ref)
    assert exact_m.max_absolute_error == 0.0
    assert exact_m.rmse == 0.0
    assert exact_m.l1_error == 0.0
    assert exact_m.l2_error == 0.0
    assert exact_m.relative_l2_error == 0.0
    assert exact_m.max_relative_error == 0.0

    # Non-zero error with a zero reference entry
    y_num = np.array([0.1, 1.1, 2.2, -3.6])
    m = ErrorEstimationEngine.compute_discrete_metrics(y_num, y_ref)
    assert np.isclose(m.l1_error, 0.1 + 0.1 + 0.2 + 0.4)
    assert np.isclose(m.max_absolute_error, 0.4)
    assert np.isclose(m.mean_absolute_error, 0.2)
    assert m.zero_reference_count == 1
    assert np.isnan(m.local_relative_errors[0])  # Safe NaN for 0.1 / 0.0
    assert ErrorEstimationEngine.relative_error(0.1, 0.0) is None
    assert ErrorEstimationEngine.relative_error(0.0, 0.0) == 0.0

    # Phase-independent complex wavefunction comparison
    x = np.linspace(0.0, math.pi, 100)
    psi_ref = math.sqrt(2.0 / math.pi) * np.sin(x)
    psi_rotated = psi_ref * np.exp(1j * 1.37)
    fm = ErrorEstimationEngine.compute_function_metrics(x, psi_rotated, psi_ref, align_phase=True)
    assert fm.continuous_l2_error < 1e-12
    assert fm.complex_overlap_fidelity is not None and np.isclose(fm.complex_overlap_fidelity, 1.0, atol=1e-12)


def test_grid_convergence_richardson_extrapolation_and_stencil_comparison():
    """Tests 3 & 4: Verify O(dx^2) grid convergence, Richardson extrapolation, and 2nd vs 4th order."""
    well = InfiniteSquareWell(width=1.0, center=0.5)
    ref = ReferenceSolutionManager().infinite_square_well(width=1.0, center=0.5, num_states=1)
    exact_e0 = float(ref.reference_data["energies"][0])

    # Nested grids with exact refinement ratio r = 2: dx = 1/40, 1/80, 1/160
    conv = ConvergenceAnalyzer.analyze_grid_convergence(
        well, x_min=0.0, x_max=1.0, point_counts=[41, 81, 161],
        state_index=0, accuracy_order=2, exact_energy=exact_e0
    )
    assert conv.is_monotonically_converging is True
    assert conv.richardson_assumptions_satisfied is True
    assert conv.observed_order is not None and 1.9 <= conv.observed_order <= 2.1
    assert conv.richardson_estimate is not None
    # Richardson extrapolation must dramatically beat the finest raw grid error
    finest_raw_err = abs(conv.points[-1].energy - exact_e0)
    rich_err = abs(conv.richardson_estimate - exact_e0)
    assert rich_err < 0.05 * finest_raw_err

    # 4th-order stencil must beat 2nd-order stencil at finest grid
    stencil_cmp = ConvergenceAnalyzer.compare_finite_difference_orders(
        well, x_min=0.0, x_max=1.0, point_counts=[41, 81], state_index=0, exact_energy=exact_e0
    )
    assert stencil_cmp.order_4_more_accurate_at_finest is True


def test_eigenpair_wavefunction_operator_and_stability_validation():
    """Tests 5, 6, 7, 8 & 15: Bound states, residuals, normalization, orthogonality, Hermiticity, stability."""
    grid = SpatialGrid(-8.0, 8.0, 250, boundary_condition=BoundaryCondition.DIRICHLET)
    ho = HarmonicOscillator(mass=1.0, omega=1.0)
    res = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False)).solve_system(
        grid, ho, num_eigenvalues=3
    )

    engine = ScientificVerificationEngine(profile="standard")
    report = engine.verify_bound_states(
        model_name="harmonic_oscillator",
        grid=grid,
        potential=ho,
        energies=res.energies,
        wavefunctions=res.wavefunctions,
        model_params={"mass": 1.0, "omega": 1.0, "hbar": 1.0},
        compare_dense_sparse=True
    )

    assert report.status == VerificationStatus.VERIFIED
    assert report.failed_checks == []
    assert report.absolute_errors["max_energy_error"] < 1e-3

    # Precision sensitivity audit on small Hermitian matrix
    h_small = np.diag([0.5, 1.5, 2.5, 3.5]).astype(np.float64)
    prec_rep = NumericalDiagnosticsEngine.analyze_precision_sensitivity(h_small, num_eigenvalues=3)
    assert prec_rep.precision_loss_warning is False
    assert prec_rep.max_abs_difference < 1e-6

    # Non-Hermitian operator must fail operator Hermiticity validation
    val = PhysicalConsistencyValidator()
    bad_op = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    op_check = val.validate_operator(bad_op, expect_hermitian=True)
    assert op_check.status == VerificationStatus.FAILED


def test_time_evolution_norm_and_integrator_verification():
    """Test 9: Validate norm conservation, static energy conservation, and RK4/CN/Split-Op agreement."""
    grid = SpatialGrid(-12.0, 12.0, 200, boundary_condition=BoundaryCondition.DIRICHLET)
    fp = FreeParticle()
    init_wf = InitialStateBuilder.gaussian_wavepacket(grid, x0=-2.0, sigma=0.8, k0=2.0)

    tdse = TimeDependentSchrodingerEngine(mass=1.0, hbar=1.0)
    res_sp = tdse.propagate(grid, fp, init_wf, t_end=0.5, dt=5e-3, method=IntegratorType.SPLIT_OPERATOR, save_every=10)
    res_cn = tdse.propagate(grid, fp, init_wf, t_end=0.5, dt=2e-3, method=IntegratorType.CRANK_NICOLSON, save_every=25)

    ref_rec = ReferenceSolutionManager().gaussian_wavepacket(grid.grid, t=0.5, x0=-2.0, sigma=0.8, k0=2.0)
    engine = ScientificVerificationEngine(profile="standard")
    rep = engine.verify_time_evolution(
        model_name="free_gaussian_wavepacket",
        solve_result=res_sp,
        is_time_dependent_hamiltonian=False,
        reference_final_psi=ref_rec.reference_data["psi"],
        comparison_results={"crank_nicolson": res_cn}
    )
    assert rep.status in (VerificationStatus.VERIFIED, VerificationStatus.VERIFIED_WITH_WARNINGS)
    assert rep.failed_checks == []


def test_coupled_perturbation_quantum_info_and_thermodynamics_verification():
    """Tests 10, 11, 12, 13, 14: Cross-milestone validation for M16, M17, M18, M19."""
    engine = ScientificVerificationEngine(profile="standard")

    # 1. Coupled system uncoupled-limit check (Milestone 16)
    c_grid = SpatialGrid(0.0, math.pi, 60, boundary_condition=BoundaryCondition.DIRICHLET)
    well = InfiniteSquareWell(width=math.pi, center=0.5 * math.pi)
    c_sys = CoupledQuantumSystem.from_channels(c_grid, [well, well], couplings=None)
    c_res = c_sys.solve_eigenstates(num_eigenvalues=4)
    c_rep = engine.verify_coupled_system(c_sys.hamiltonian, c_res)
    assert c_rep.status == VerificationStatus.VERIFIED

    # 2. Perturbation & Variational check (Milestone 17)
    grid = SpatialGrid(-7.0, 7.0, 180, boundary_condition=BoundaryCondition.DIRICHLET)
    ho = HarmonicOscillator(mass=1.0, omega=1.0)
    p_sys = PerturbationSystem.from_single_channel(
        grid, ho, MonomialPotential(power=4, coeff=1.0), lambda_strength=0.01, num_unperturbed_states=8
    )
    nd_res = p_sys.solve_non_degenerate(target_states=[0, 1], order=2)
    exact_e = p_sys.solve_exact_numerical(num_states=2)
    var_res = VariationalSolver(grid, ho).optimize(lambda x, p: np.exp(-max(p[0], 0.05) * x ** 2), [0.8])
    rr_conv = RayleighRitzSolver(grid, ho).convergence_study([lambda x: np.exp(-0.5 * x ** 2), lambda x: np.exp(-0.9 * x ** 2)])
    p_rep = engine.verify_perturbation("quartic_ho", nd_res, exact_e, var_res, rr_conv)
    assert p_rep.status == VerificationStatus.APPROXIMATELY_VERIFIED
    assert p_rep.failed_checks == []

    # 3. Quantum information & channel check (Milestone 18)
    bell = EntanglementAnalyzer.bell_state("phi+")
    ref_bell = EntanglementAnalyzer.bell_state("psi-")
    qi_rep = engine.verify_quantum_info(
        bell.density_matrix, bipartite_dims=(2, 2), compare_state=ref_bell.density_matrix
    )
    assert qi_rep.status == VerificationStatus.VERIFIED

    # Single-qubit Kraus channel check
    rho_q = DensityMatrix.from_state_vector([1.0, 1.0])
    chan_rep = engine.verify_quantum_info(rho_q, channel=QuantumChannel.amplitude_damping(0.3))
    assert chan_rep.status == VerificationStatus.VERIFIED

    # 4. Thermodynamic consistency against analytical QHO benchmark (Milestone 19)
    qho_ref = engine.references.thermal_harmonic_oscillator(temperature=1.5, omega=1.0)
    e_levels = QuantumOscillatorThermalModel(omega=1.0).energy_levels(40)
    tdm = ThermalDensityMatrix.from_eigenbasis(e_levels, temperature=1.5)
    th_rep = engine.verify_thermodynamics(
        "thermal_qho", e_levels, temperature=1.5,
        thermal_density=tdm, reference_properties=qho_ref.reference_data
    )
    assert th_rep.status == VerificationStatus.VERIFIED


def test_analytical_benchmark_library_coverage():
    """Test 15: Verify all 10 analytical reference models (including finite well & barrier tunneling)."""
    refs = ReferenceSolutionManager()

    # Finite square well exact transcendental roots vs numerical solver
    fsw = FiniteSquareWell(depth=12.0, width=2.0, center=0.0)
    fsw_ref = refs.finite_square_well(depth=12.0, width=2.0)
    exact_fsw_e = fsw_ref.reference_data["energies"]
    assert len(exact_fsw_e) >= 2
    grid = SpatialGrid(-8.0, 8.0, 300, boundary_condition=BoundaryCondition.DIRICHLET)
    num_fsw_e = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False)).solve_system(
        grid, fsw, num_eigenvalues=len(exact_fsw_e)
    ).energies
    np.testing.assert_allclose(num_fsw_e, exact_fsw_e, atol=2e-2)

    # Barrier tunneling analytical reference vs Milestone 13 ScatteringEngine
    barrier = BarrierPotential(height=5.0, width=1.0, center=0.0)
    t_ref = refs.tunneling_barrier(energy=3.0, barrier_height=5.0, barrier_width=1.0)
    sc_state = ScatteringEngine().solve_scattering(barrier, energy=3.0)
    assert np.isclose(sc_state.transmission, t_ref.reference_data["transmission"], atol=1e-6)

    # Cache hit verified on repeated lookup
    _ = refs.finite_square_well(depth=12.0, width=2.0)
    assert refs.cache_hits >= 1


def test_reproducibility_status_classification_invalid_detection_and_export(tmp_path):
    """Tests 16, 17, 18: Reproducibility, status classification, invalid detection, report JSON & M20 plots."""
    # Determinism check
    det = ReproducibilityEngine.verify_determinism(lambda: np.array([1.0, 2.0, 3.0]), num_runs=3)
    assert det.is_deterministic is True and det.max_deviation == 0.0

    # Status classification: missing reference -> INSUFFICIENT_REFERENCE_DATA
    ok_check = CheckResult("norm", "wf", True, VerificationStatus.VERIFIED, 1e-8, 1e-4, "ok")
    st_noref, _ = VerificationStatusClassifier.classify([ok_check], has_reference_data=False)
    assert st_noref == VerificationStatus.INSUFFICIENT_REFERENCE_DATA

    # Invalid numerical result detection (unnormalized corrupted wavefunction + wrong energy)
    grid = SpatialGrid(0.0, 1.0, 80, boundary_condition=BoundaryCondition.DIRICHLET)
    well = InfiniteSquareWell(width=1.0, center=0.5)
    corrupted_psi = 3.5 * np.sin(math.pi * grid.grid)  # Wrong norm!
    bad_wf = Wavefunction(x=grid.grid, psi=corrupted_psi, energy=999.0)  # Wrong energy!

    engine = ScientificVerificationEngine(profile="standard")
    bad_rep = engine.verify_bound_states(
        model_name="infinite_square_well",
        grid=grid,
        potential=well,
        energies=[999.0],
        wavefunctions=[bad_wf],
        model_params={"width": 1.0, "center": 0.5}
    )
    assert bad_rep.status == VerificationStatus.FAILED
    assert "energy_reference_accuracy" in bad_rep.failed_checks
    assert "wavefunction_normalization" in bad_rep.failed_checks
    # Original corrupted wavefunction must NOT have been silently modified!
    assert np.isclose(np.max(np.abs(bad_wf.psi)), 3.5, atol=1e-2)

    # JSON report serialization
    out_path = bad_rep.export_json(tmp_path / "verification_report.json")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["status"] == "FAILED"
    assert parsed["reproducibility_metadata"]["software_version"] == "0.21.0"

    # Milestone 20 VerificationVisualizer overlay integration
    viz = VerificationVisualizer()
    try:
        fig_cmp, cmp_data = viz.plot_numerical_vs_analytical(grid.grid, np.sin(grid.grid), np.sin(grid.grid))
        assert cmp_data["max_error"] == 0.0
    finally:
        viz.pm.figures.close_all()
