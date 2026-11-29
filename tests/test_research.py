import json
import math
import threading
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import HarmonicOscillator
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.quantum_info import (
    DensityMatrix,
    DensityMatrixEvolution,
    DensityEvolutionConfig,
    EntanglementAnalyzer
)
from schrodinger.laboratory import ExperimentBuilder, SimulationController
from schrodinger.reliability import VerificationStatus

from schrodinger.research import (
    SimulationTask,
    SimulationPipeline,
    QuantumSimulationOrchestrator,
    WorkflowStage,
    WorkflowBuilder,
    WorkflowExecutor,
    WorkflowHistoryManager,
    AdvancedSweepSpec,
    AdaptiveSweepConfig,
    AdvancedParameterSweepEngine,
    ScientificParameterOptimizer,
    SensitivityUncertaintyAnalyzer,
    AdvancedStateDynamicsAnalyzer,
    DatasetMetadata,
    QuantumDataset,
    DatasetManager,
    ScientificPerformanceEngine,
    ConfigurationHasher,
    ResultIntegrityChecker,
    ReproducibilityManager,
    ResearchReportBuilder,
    ResultComparisonEngine,
    ScientificFigureCollector,
    ReportExporter,
    ResearchVisualizationEngine,
    ResearchWorkbench,
    run_all_research_examples
)


def test_simulation_orchestration_1d_2d_3d_and_pipeline():
    """Tests 1, 19, 20 & 22: Unified 1D, 2D, and 3D orchestration with DAG pipeline and M21/M23 integration."""
    orch = QuantumSimulationOrchestrator(enable_cache=True)

    t1 = SimulationTask("t1_1d", "harmonic_oscillator", dimensions=1, parameters={"omega": 1.0}, numerical={"grid_points": 140, "num_eigenvalues": 3})
    t2 = SimulationTask("t2_2d", "harmonic_oscillator_2d", dimensions=2, parameters={"omega": 1.0}, numerical={"nx": 25, "ny": 25, "num_eigenvalues": 3}, depends_on=["t1_1d"])
    t3 = SimulationTask("t3_3d", "infinite_cubic_box_3d", dimensions=3, numerical={"nx": 11, "ny": 11, "num_eigenvalues": 2}, depends_on=["t2_2d"])

    pipe = SimulationPipeline("multi_dim_pipe", [t3, t1, t2])  # Deliberately unordered to test topological sort
    results = orch.run_pipeline(pipe)

    assert list(results.keys()) == ["t1_1d", "t2_2d", "t3_3d"]
    assert results["t1_1d"]["verification_status"] == "VERIFIED"
    assert results["t2_2d"]["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")
    assert results["t3_3d"]["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")

    # Cache hit on repeated identical 1D task
    t1_repeat = SimulationTask("t1_1d_dup", "harmonic_oscillator", dimensions=1, parameters={"omega": 1.0}, numerical={"grid_points": 140, "num_eigenvalues": 3})
    rec_dup = orch.run_task(t1_repeat)
    assert rec_dup["from_cache"] is True

    # Circular dependency rejected
    c1 = SimulationTask("c1", "harmonic_oscillator", dimensions=1, depends_on=["c2"])
    c2 = SimulationTask("c2", "harmonic_oscillator", dimensions=1, depends_on=["c1"])
    with pytest.raises(ValueError, match="Circular dependency"):
        SimulationPipeline("bad", [c1, c2]).ordered_tasks()


def test_workflow_execution_dependencies_failure_and_resume():
    """Tests 2, 3 & 4: 13-stage workflow DAG validation, failure handling, cancellation & safe resume."""
    calls = {"exec": 0}

    def _init(ctx):
        ctx["value"] = 10

    def _exec(ctx):
        calls["exec"] += 1
        if calls["exec"] == 1:
            raise RuntimeError("Injected numerical error")
        ctx["result"] = ctx["value"] * 2

    wf = (
        WorkflowBuilder("test_research_wf")
        .chain_default_13_stages({
            WorkflowStage.PARAMETER_INITIALIZATION: _init,
            WorkflowStage.SIMULATION_EXECUTION: _exec
        })
        .build()
    )
    hist = WorkflowHistoryManager()
    executor = WorkflowExecutor(hist)

    # First run must FAIL cleanly (never silently report COMPLETED)
    assert executor.execute(wf) is False
    assert wf.status == "FAILED"
    assert wf.monitor.failed_stages == [WorkflowStage.SIMULATION_EXECUTION]

    # Safe resumption completes remaining stages without re-running completed initialization
    assert executor.execute(wf, resume=True) is True
    assert wf.status == "COMPLETED"
    assert wf.context["result"] == 20
    assert wf.monitor.states[WorkflowStage.PARAMETER_INITIALIZATION].attempts == 1
    assert len(hist.entries) == 2

    # Cancellation check
    wf_cancel = WorkflowBuilder("cancel_wf").chain_default_13_stages().build()
    ev = threading.Event()
    ev.set()
    assert executor.execute(wf_cancel, cancel_event=ev) is False
    assert wf_cancel.status == "CANCELLED"

    # Circular workflow dependency rejected
    with pytest.raises(ValueError, match="Circular dependency"):
        (
            WorkflowBuilder("cyclic")
            .add_stage(WorkflowStage.RESEARCH_CONFIGURATION, depends_on=[WorkflowStage.SIMULATION_EXECUTION])
            .add_stage(WorkflowStage.SIMULATION_EXECUTION, depends_on=[WorkflowStage.RESEARCH_CONFIGURATION])
            .build()
        )


def test_advanced_parameter_sweeps_reproducible_lhs_and_adaptive(tmp_path):
    """Tests 5 & 6: Accurate linear/LHS/adaptive sweeps, reproducible seeding, and CSV/JSON/NPZ exports."""
    base = SimulationTask(
        "qho_sw", "harmonic_oscillator", dimensions=1,
        parameters={"mass": 1.0, "omega": 1.0, "x_min": -7.0, "x_max": 7.0},
        numerical={"grid_points": 120, "num_eigenvalues": 2}
    )
    engine = AdvancedParameterSweepEngine()

    # Reproducible seeded Latin Hypercube Sampling
    lhs_specs = [
        AdvancedSweepSpec("parameters.omega", mode="lhs", low=0.5, high=2.0, num_samples=4),
        AdvancedSweepSpec("parameters.mass", mode="lhs", low=0.8, high=1.4, num_samples=4)
    ]
    sw1 = engine.run_sweep(base, lhs_specs, seed=123)
    sw2 = engine.run_sweep(base, lhs_specs, seed=123)
    assert sw1.combinations == sw2.combinations
    assert len(sw1.successful_indices) == 4

    # Adaptive refinement inserts new points automatically
    sw_adapt = engine.run_sweep(
        base,
        [AdvancedSweepSpec("parameters.omega", mode="linear", low=0.5, high=2.0, num_samples=3)],
        adaptive=AdaptiveSweepConfig(target_scalar_key="ground_energy", max_refinement_rounds=1, points_per_round=1)
    )
    assert len(sw_adapt.records) == 4

    # Export to JSON, CSV, and NPZ
    j_out = sw_adapt.export_json(tmp_path / "sw.json")
    c_out = sw_adapt.export_csv(tmp_path / "sw.csv")
    n_out = sw_adapt.export_npz(tmp_path / "sw.npz")
    assert j_out.exists() and c_out.exists() and n_out.exists()
    with np.load(n_out) as zf:
        assert "output__ground_energy" in zf.files


def test_scientific_parameter_optimization_methods_and_bounds():
    """Tests 7 & 8: Convergence and strict bound enforcement across Nelder-Mead, L-BFGS-B, DE & least_squares."""
    # Target minimum at x = 2.0, y = -1.0 -> f(x, y) = (x - 2)^2 + (y + 1)^2
    quad_obj = lambda p: float((p[0] - 2.0) ** 2 + (p[1] + 1.0) ** 2)
    bounds = [(0.0, 5.0), (-3.0, 3.0)]

    for method in ("Nelder-Mead", "Powell", "L-BFGS-B", "differential_evolution"):
        res = ScientificParameterOptimizer.optimize(
            quad_obj, initial_params=[0.5, 1.5], parameter_names=["x", "y"],
            method=method, bounds=bounds, tolerance=1e-5, max_iterations=150, seed=42
        )
        assert res.bounds_satisfied is True
        assert res.optimal_objective < 1e-4
        assert np.isclose(res.optimal_parameters["x"], 2.0, atol=2e-2)
        assert np.isclose(res.optimal_parameters["y"], -1.0, atol=2e-2)

    # Nonlinear least-squares calibration of E_n(omega) = omega * (n + 0.5) for target omega = 1.75
    target_spectrum = np.array([0.5, 1.5, 2.5]) * 1.75
    ls_res = ScientificParameterOptimizer.fit_least_squares(
        lambda p: p[0] * np.array([0.5, 1.5, 2.5]) - target_spectrum,
        initial_params=[0.9], parameter_names=["omega"], bounds=[(0.1, 5.0)]
    )
    assert ls_res.converged is True
    assert np.isclose(ls_res.optimal_parameters["omega"], 1.75, atol=1e-6)


def test_sensitivity_analysis_and_uncertainty_propagation():
    """Tests 9 & 10: Local dO/dp ranking, analytical & seeded MC uncertainty propagation, grid sensitivity."""
    # Exact model: O(a, b) = 3 * a + 0.5 * b^2 -> dO/da = 3.0, dO/db = b
    model_fn = lambda p: 3.0 * p["a"] + 0.5 * (p["b"] ** 2)
    nominal = {"a": 2.0, "b": 1.0}  # O = 6.5, rel_a = 6/6.5, rel_b = 1/6.5

    sens = SensitivityUncertaintyAnalyzer.local_sensitivity(model_fn, nominal, observable_name="energy")
    assert sens.most_influential_parameter == "a"
    assert np.isclose(sens.entries[0].absolute_sensitivity_dO_dp, 3.0, atol=1e-5)
    assert np.isclose(sens.entries[1].absolute_sensitivity_dO_dp, 1.0, atol=1e-5)

    # Analytical linear propagation: Var = (3*0.1)^2 + (1*0.2)^2 = 0.09 + 0.04 = 0.13
    lin_u = SensitivityUncertaintyAnalyzer.propagate_linear_uncertainty(model_fn, nominal, {"a": 0.1, "b": 0.2})
    assert np.isclose(lin_u.variance, 0.13, atol=1e-5)

    # Seeded Monte Carlo reproducibility & agreement with linear std dev
    mc1 = SensitivityUncertaintyAnalyzer.propagate_monte_carlo(model_fn, nominal, {"a": 0.1, "b": 0.2}, num_samples=300, seed=7)
    mc2 = SensitivityUncertaintyAnalyzer.propagate_monte_carlo(model_fn, nominal, {"a": 0.1, "b": 0.2}, num_samples=300, seed=7)
    assert mc1.mean == mc2.mean and mc1.confidence_interval == mc2.confidence_interval
    assert np.isclose(mc1.std_dev, lin_u.std_dev, rtol=0.15)

    # Grid-resolution sensitivity
    g_sens = SensitivityUncertaintyAnalyzer.grid_resolution_uncertainty(lambda n: 0.5 + 10.0 / (n ** 2), [50, 100, 200])
    assert g_sens.finest_step_change < g_sens.max_variation_from_finest


def test_dataset_serialization_integrity_and_reproducibility_manifests(tmp_path):
    """Tests 11, 12 & 13: Versioned binary NPZ datasets, SHA-256 tamper detection, and manifests."""
    dm = DatasetManager(tmp_path / "datasets")
    ds = QuantumDataset(
        metadata=DatasetMetadata(
            dataset_id="qho_benchmark", dataset_type="eigenvalues",
            unit_system="dimensionless", grid_info={"points": 100}
        ),
        scalars={"ground_energy": 0.5},
        arrays={"energies": np.array([0.5, 1.5, 2.5]), "density": np.linspace(0.0, 1.0, 50)}
    )

    saved_dir = dm.save(ds)
    assert (saved_dir / "metadata.json").exists()
    assert (saved_dir / "arrays.npz").exists()
    assert (saved_dir / "table.csv").exists()

    # Verify large arrays are NOT serialized into metadata.json
    meta_raw = json.loads((saved_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "density" not in meta_raw["scalars"]
    assert "density" in meta_raw["metadata"]["array_checksums"]

    reloaded = dm.load("qho_benchmark", version="v1")
    np.testing.assert_allclose(reloaded.arrays["energies"], [0.5, 1.5, 2.5])

    # Reproducibility manifest & integrity verification
    repro = ReproducibilityManager()
    manifest = repro.create_manifest(
        simulation_configuration={"model": "harmonic_oscillator", "omega": 1.0},
        dataset=ds
    )
    m_path = manifest.export_json(tmp_path / "manifest.json")
    assert m_path.exists()
    assert ConfigurationHasher.has_changed({"a": 1}, {"a": 2}) is True

    ic_ok = ResultIntegrityChecker.verify_dataset_directory(manifest, saved_dir)
    assert ic_ok.passed is True

    # Tamper with arrays.npz -> integrity checker MUST fail!
    np.savez_compressed(saved_dir / "arrays.npz", energies=np.array([9.9, 1.5, 2.5]), density=np.zeros(50))
    ic_bad = ResultIntegrityChecker.verify_dataset_directory(manifest, saved_dir)
    assert ic_bad.passed is False


def test_density_matrix_time_dynamics_performance_reporting_and_workbench(tmp_path):
    """Tests 14, 15, 16, 17, 18 & 21: State dynamics, profiling, viz, PDF/HTML/MD/JSON reports & Workbench."""
    # Density matrix & unitary evolution integration (M18)
    rho_plus = DensityMatrix.from_state_vector([1.0, 1.0])
    h_q = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    dm_evo = DensityMatrixEvolution.propagate(rho_plus, h_q, DensityEvolutionConfig(t_end=0.5, dt=1e-2))
    dm_rep = AdvancedStateDynamicsAnalyzer.analyze_density_evolution(dm_evo)
    assert dm_rep.metrics["conservation_verified"] is True

    bell = EntanglementAnalyzer.bell_state("phi+")
    ent_rep = AdvancedStateDynamicsAnalyzer.analyze_thermal_and_quantum_state(bell.density_matrix, bipartite_dims=(2, 2))
    assert ent_rep.metrics["is_entangled"] is True

    # Performance profiling (CPU baseline, dense vs sparse, scaling, integrators)
    caps = ScientificPerformanceEngine.detect_acceleration()
    assert caps.cpu_baseline_available is True
    ds_prof = ScientificPerformanceEngine.benchmark_dense_vs_sparse(grid_points=80, num_eigenvalues=2)
    assert ds_prof["dense"].elapsed_seconds >= 0.0 and ds_prof["sparse"].sparse_nnz > 0
    scaling = ScientificPerformanceEngine.benchmark_grid_scaling(point_counts=[40, 80], num_eigenvalues=2)
    assert len(scaling.matrix_dimensions) == 2

    # Milestone 22 lab controller interoperability check
    ctrl = SimulationController()
    try:
        lab_res = ctrl.run(ExperimentBuilder.from_template("infinite_square_well").set_numerical(grid_points=80, num_eigenvalues=2).build())
        assert lab_res.verification_status == VerificationStatus.VERIFIED
    finally:
        ctrl.close()

    # Visualizations, 17-section Report (JSON/MD/HTML/PDF) & 10-section Workbench
    viz = ResearchVisualizationEngine()
    collector = ScientificFigureCollector()
    try:
        fig_sc, sc_data = viz.plot_performance_scaling(scaling, backend="matplotlib")
        assert isinstance(fig_sc, MplFigure)
        assert len(sc_data["elapsed_seconds"]) == 2
        collector.add("scaling", fig_sc)

        report = (
            ResearchReportBuilder("Integration Study", "Verify end-to-end M24 reporting.", "harmonic_oscillator")
            .set_results({"ground_energy": 0.5}, analytical_reference={"ground_energy": 0.5})
            .set_verification_and_errors({"status": "VERIFIED"})
            .set_performance(scaling.to_dict())
            .set_visualizations(collector.labels)
            .build()
        )
        assert ReportExporter.export_json(report, tmp_path / "rep.json").exists()
        assert ReportExporter.export_markdown(report, tmp_path / "rep.md").exists()
        assert ReportExporter.export_html(report, tmp_path / "rep.html").exists()
        pdf_path = ReportExporter.export_pdf(report, tmp_path / "rep.pdf", figures=collector)
        assert pdf_path.exists() and pdf_path.stat().st_size > 0

        wb = ResearchWorkbench()
        wb.attach_report(report)
        wb.attach_figure("performance_profiler", fig_sc, caption="Grid Scaling Profile")
        wb_html = wb.export_html(tmp_path / "workbench.html").read_text(encoding="utf-8")
        assert "10. Reproducibility Center" in wb_html
        assert "Grid Scaling Profile" in wb_html
    finally:
        viz.pm.figures.close_all()


def test_all_seven_research_examples_and_1d_regression(tmp_path):
    """Tests 15 & 23: Execute all 7 built-in research examples and verify 1D solver regression."""
    summaries = run_all_research_examples(output_dir=tmp_path / "examples")
    assert len(summaries) == 7
    assert summaries["example_1"]["verification_status"] == "VERIFIED"
    assert summaries["example_2"]["verification_status"] == "VERIFIED"
    assert summaries["example_3"]["verification_status"] == "APPROXIMATELY_VERIFIED"
    assert summaries["example_4"]["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")
    assert summaries["example_5"]["verification_status"] == "VERIFIED"
    assert summaries["example_6"]["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")
    assert summaries["example_7"]["is_monotonically_converging"] is True

    # 1D regression check
    g1 = SpatialGrid(-7.0, 7.0, 160, boundary_condition=BoundaryCondition.DIRICHLET)
    res1 = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False)).solve_system(
        g1, HarmonicOscillator(), num_eigenvalues=2
    )
    np.testing.assert_allclose(res1.energies, [0.5, 1.5], atol=2e-3)
