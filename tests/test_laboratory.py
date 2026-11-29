import json
import math
import threading
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np

from schrodinger.reliability import VerificationStatus
from schrodinger.laboratory import (
    ExperimentConfiguration,
    ExperimentBuilder,
    ExperimentTemplateLibrary,
    ResourceLimits,
    ComputationalResourceManager,
    WorkflowStage,
    StageStatus,
    WorkflowPipeline,
    ExecutionStatus,
    QuantumExperiment,
    ExperimentRegistry,
    ExperimentExecutor,
    SimulationController,
    ParameterSweepSpec,
    ParameterSweepEngine,
    MultiExperimentComparisonEngine,
    ExperimentDataManager,
    ExperimentReproducibilityEngine,
    ExperimentReportGenerator,
    InteractiveExperimentLaboratory,
    run_experiment_a_harmonic_oscillator,
    run_experiment_b_quantum_tunneling,
    run_experiment_c_gaussian_wavepacket,
    run_experiment_d_perturbation_comparison,
    run_experiment_e_thermal_system,
    run_experiment_f_coupled_channels
)


def test_experiment_creation_configuration_and_invalid_detection():
    """Tests 1, 2 & 17: Experiment creation, unique IDs, config validation, and invalid config rejection."""
    exp1 = ExperimentBuilder.from_template("infinite_square_well").with_title("ISW Run 1").build()
    exp2 = ExperimentBuilder.from_template("infinite_square_well").with_title("ISW Run 2").build()
    assert exp1.experiment_id != exp2.experiment_id
    assert exp1.status == ExecutionStatus.CREATED

    # Invalid domain x_max <= x_min rejected
    with pytest.raises(ValueError, match="Invalid spatial domain"):
        ExperimentBuilder.from_template("harmonic_oscillator").set_physical(x_min=5.0, x_max=-5.0).build()

    # Incompatible num_eigenvalues >= active grid points rejected
    with pytest.raises(ValueError, match="num_eigenvalues"):
        ExperimentBuilder.from_template("harmonic_oscillator").set_numerical(grid_points=12, num_eigenvalues=15).build()

    # Negative temperature rejected
    with pytest.raises(ValueError, match="temperature"):
        ExperimentBuilder.from_template("thermal_quantum_system").set_physical(temperature=-2.0).build()


def test_experiment_template_library_immutability_and_coverage():
    """Test 3: All 14 required templates load cleanly and customization does not mutate originals."""
    names = ExperimentTemplateLibrary.list_templates()
    assert len(names) == 14
    expected = {
        "infinite_square_well", "harmonic_oscillator", "finite_potential_well",
        "quantum_tunneling", "double_well_potential", "gaussian_wavepacket_propagation",
        "wavepacket_scattering", "coupled_quantum_channel", "quantum_perturbation",
        "variational_ground_state", "density_matrix", "quantum_entanglement",
        "thermal_quantum_system", "quantum_state_evolution"
    }
    assert set(names) == expected

    # Customizing a template must never mutate the registry definition
    orig = ExperimentTemplateLibrary.get_template("harmonic_oscillator")
    assert orig.default_configuration.physical.omega == 1.0
    custom_cfg = ExperimentTemplateLibrary.create_configuration("harmonic_oscillator", physical={"omega": 3.5})
    assert custom_cfg.physical.omega == 3.5
    assert ExperimentTemplateLibrary.get_template("harmonic_oscillator").default_configuration.physical.omega == 1.0


def test_simulation_execution_verification_async_and_cancellation():
    """Tests 4, 5, 13, 14 & 15: Sync/async execution, cancellation, M21 verification, workflow & resource monitoring."""
    ctrl = SimulationController()
    try:
        # 1. Synchronous execution with M21 verification + resource tracking + 9 workflow stages
        exp = (
            ExperimentBuilder.from_template("harmonic_oscillator")
            .set_numerical(grid_points=160, num_eigenvalues=3)
            .build()
        )
        res = ctrl.run(exp)
        assert res.succeeded is True
        assert res.verification_status == VerificationStatus.VERIFIED
        assert len(res.workflow_stages) == 9
        assert all(s["status"] == "COMPLETED" for s in res.workflow_stages)
        assert res.resource_usage is not None
        assert res.resource_usage.execution_duration_seconds >= 0.0
        assert res.reproducibility_metadata is not None

        # 2. Asynchronous execution
        exp_async = ExperimentBuilder.from_template("quantum_entanglement").build()
        fut = ctrl.run_async(exp_async)
        res_async = fut.result(timeout=15.0)
        assert res_async.succeeded is True
        assert res_async.verification_status == VerificationStatus.VERIFIED
        assert res_async.scalar_outputs["schmidt_rank"] == 2

        # 3. Cancellation via cancel_event
        exp_cancel = ExperimentBuilder.from_template("infinite_square_well").build()
        ev = threading.Event()
        ev.set()
        res_cancel = ctrl.run(exp_cancel, cancel_event=ev)
        assert res_cancel.execution_status == ExecutionStatus.CANCELLED
    finally:
        ctrl.close()


def test_workflow_stage_retry_and_failed_simulation_handling():
    """Tests 8 & 14: Safe failed-stage detection, retry preserving completed stages, and resource limit failure."""
    pipe = WorkflowPipeline("exp_retry_test")
    call_counts = {"init": 0, "exec": 0}

    def _init(ctx):
        call_counts["init"] += 1
        ctx["ready"] = True

    def _exec(ctx):
        call_counts["exec"] += 1
        if call_counts["exec"] == 1:
            raise RuntimeError("Transient solver failure")
        ctx["done"] = True

    pipe.register_handler(WorkflowStage.INITIALIZATION, _init)
    pipe.register_handler(WorkflowStage.EXECUTION, _exec)

    assert pipe.run() is False
    assert pipe.monitor.failed_stages == [WorkflowStage.EXECUTION]
    assert call_counts["init"] == 1

    # Retry only failed stage: INITIALIZATION must NOT re-run
    assert pipe.run(retry_failed_only=True) is True
    assert call_counts["init"] == 1
    assert call_counts["exec"] == 2
    assert pipe.monitor.records[WorkflowStage.EXECUTION].status == StageStatus.COMPLETED

    # Resource limit enforcement safely returns FAILED result without crashing
    tight_limits = ResourceLimits(max_grid_points=50)
    ctrl = SimulationController(resource_limits=tight_limits)
    try:
        big_exp = ExperimentBuilder.from_template("infinite_square_well").set_numerical(grid_points=200).build()
        res_fail = ctrl.run(big_exp)
        assert res_fail.execution_status == ExecutionStatus.FAILED
        assert res_fail.error_message is not None and "resource limits" in res_fail.error_message
    finally:
        ctrl.close()


def test_parameter_sweep_and_multi_experiment_comparison():
    """Tests 6 & 7: Parameter sweeps (linear/log/multi), failure tracking, and multi-experiment comparison."""
    base_cfg = (
        ExperimentBuilder.from_template("harmonic_oscillator")
        .set_numerical(grid_points=140, num_eigenvalues=3)
        .build_configuration()
    )
    sweep_engine = ParameterSweepEngine()
    sweep = sweep_engine.run_sweep(
        base_cfg,
        [ParameterSweepSpec("physical.omega", scale="log", start=0.5, stop=2.0, num_points=3)]
    )
    assert sweep.total_runs == 3
    assert sweep.success_count == 3
    assert sweep.failure_count == 0

    # Compare omega=0.5 vs omega=2.0: ground energies are 0.25 vs 1.0 -> diff ≈ 0.75
    comp = MultiExperimentComparisonEngine.compare(sweep.successful_results[0], sweep.successful_results[-1])
    assert comp.max_energy_difference is not None
    assert np.isclose(comp.energy_differences[0], 0.75, atol=2e-3)
    assert comp.probability_density_l2_difference is not None and comp.probability_density_l2_difference > 0.1

    # Sweep gracefully records invalid parameter configurations instead of crashing
    bad_sweep = sweep_engine.run_sweep(
        base_cfg,
        [ParameterSweepSpec("physical.omega", scale="custom", values=[1.0, -2.0])]
    )
    assert bad_sweep.success_count == 1
    assert bad_sweep.failure_count == 1
    assert bad_sweep.failed_indices == [1]


def test_persistence_duplication_reproducibility_reports_and_corrupted_files(tmp_path):
    """Tests 9, 10, 11, 12, 16 & 18: Serialization, loading, duplication, reproducibility, reports & corruption."""
    ctrl = SimulationController()
    try:
        exp = (
            ExperimentBuilder.from_template("infinite_square_well")
            .set_numerical(grid_points=120, num_eigenvalues=3, generate_visualizations=True)
            .build()
        )
        res = ctrl.run(exp)
        assert res.succeeded is True

        # Registry duplication creates distinct ID
        dup = ctrl.registry.duplicate(exp.experiment_id)
        assert dup.experiment_id != exp.experiment_id

        # Save and reload via ExperimentDataManager
        dm = ExperimentDataManager(tmp_path / "lab_store")
        saved_dir = dm.save_experiment(res)
        assert (saved_dir / "configuration.json").exists()
        assert (saved_dir / "result.json").exists()
        assert (saved_dir / "arrays.npz").exists()
        assert (saved_dir / "dataset.csv").exists()
        assert (saved_dir / "reproducibility.json").exists()

        loaded = dm.load_experiment(exp.experiment_id)
        assert loaded.experiment_id == exp.experiment_id
        assert loaded.verification_status == res.verification_status
        np.testing.assert_allclose(loaded.array_outputs["energies"], res.array_outputs["energies"])

        # Reproducibility verification from saved config
        _, repro_rep = ExperimentReproducibilityEngine.reproduce_from_storage(dm, exp.experiment_id, tolerance=1e-10)
        assert repro_rep.is_reproducible is True
        assert repro_rep.configuration_identical is True

        # Multi-format Report Generation (JSON, Markdown, HTML) + 9-section Interactive Lab HTML
        report = ExperimentReportGenerator.build(exp, res)
        j_path = report.export_json(tmp_path / "report.json")
        m_path = report.export_markdown(tmp_path / "report.md")
        h_path = report.export_html(tmp_path / "report.html")
        assert json.loads(j_path.read_text(encoding="utf-8"))["verification_status"] == "VERIFIED"
        assert "# Infinite Square Well Experiment" in m_path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in h_path.read_text(encoding="utf-8")

        lab = InteractiveExperimentLaboratory()
        lab.attach_experiment_result(exp, res, report)
        lab.attach_history(ctrl.registry.history())
        lab_html = lab.export_html(tmp_path / "lab_ui.html").read_text(encoding="utf-8")
        assert "9. Scientific Report Viewer" in lab_html
        assert "2. Experiment Template Library" in lab_html

        # Test 18: Corrupted experiment file handling
        corrupt_dir = dm.experiment_dir("corrupt_exp")
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "configuration.json").write_text("{bad json", encoding="utf-8")
        (corrupt_dir / "result.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="Corrupted JSON"):
            dm.load_experiment("corrupt_exp")

        with pytest.raises(FileNotFoundError):
            dm.load_experiment("nonexistent_id")
    finally:
        ctrl.close()


def test_all_six_scientific_experiment_examples():
    """Verify all 6 required scientific examples (Experiments A through F) execute and validate cleanly."""
    res_a = run_experiment_a_harmonic_oscillator()
    assert res_a["verification_status"] == "VERIFIED"
    np.testing.assert_allclose(res_a["ground_energies"], [0.25, 0.5, 0.75, 1.0], atol=2e-3)

    res_b = run_experiment_b_quantum_tunneling()
    assert res_b["verification_status"] == "VERIFIED"
    assert len(res_b["transmissions"]) == 6

    res_c = run_experiment_c_gaussian_wavepacket()
    assert res_c["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")
    assert res_c["final_width"] > res_c["initial_width"]

    res_d = run_experiment_d_perturbation_comparison()
    assert res_d["verification_status"] == "APPROXIMATELY_VERIFIED"
    assert res_d["max_second_order_errors"][0] < res_d["max_second_order_errors"][-1]

    res_e = run_experiment_e_thermal_system()
    assert res_e["verification_status"] == "VERIFIED"
    assert res_e["internal_energies"][-1] > res_e["internal_energies"][0]

    res_f = run_experiment_f_coupled_channels()
    assert res_f["verification_status"] == "VERIFIED"
    # Zero coupling -> channel 1 remains 0; non-zero coupling -> population transfers into channel 1
    assert res_f["final_channel_populations"][0][1] < 1e-10
    assert res_f["final_channel_populations"][-1][1] > 0.1
