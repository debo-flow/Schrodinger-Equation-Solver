import json
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np

import schrodinger
import schrodinger_solver
from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    QuantumConfiguration,
    QuantumSystem,
    QuantumSolver,
    QuantumResult,
    QuantumAnalysis,
    QuantumResearchWorkflow,
    SchrodingerSolverError,
    InvalidPhysicalParameterError,
    InvalidPotentialError,
    InvalidGridError,
    configure_logging,
    get_logger
)
from schrodinger.numerical.grid import Precision
from schrodinger.reliability import (
    VerificationStatus,
    GlobalErrorAnalyzer,
    NumericalStabilityValidator,
    PrecisionManager,
    RegressionTestManager,
    ScientificConsistencyChecker
)
from schrodinger.research import WorkflowStage
from schrodinger.benchmarks_v1 import FinalScientificBenchmarkSuite
from schrodinger.demos import run_all_demos
from schrodinger.ui import UnifiedQuantumPlatformUI


def test_version_consistency_and_public_alias_imports():
    """Verify v1.0.0 version alignment across `schrodinger` and `schrodinger_solver`."""
    assert isinstance(schrodinger.__version__, str) and len(schrodinger.__version__.split(".")) == 3
    assert schrodinger_solver.__version__ == "1.0.0"
    assert __version__ == "1.0.0"
    assert schrodinger.QuantumSimulation is schrodinger_solver.QuantumSimulation


def test_public_api_1d_2d_3d_solve_verify_plot_and_export(tmp_path):
    """End-to-end test of target `QuantumSimulation` public API across 1D, 2D, and 3D."""
    sim1 = QuantumSimulation(dimension=1, potential="harmonic_oscillator", mass=1.0, omega=1.0, grid_points=180)
    res1 = sim1.solve(number_of_states=5)
    assert isinstance(res1, QuantumResult)
    assert len(res1.energies) == 5
    np.testing.assert_allclose(res1.energies, [0.5, 1.5, 2.5, 3.5, 4.5], atol=5e-3)

    ver1 = res1.verify()
    assert ver1.status == VerificationStatus.VERIFIED

    obs1 = res1.analyze(state_index=0)
    assert obs1["heisenberg_satisfied"] is True

    fig_wf, _ = res1.plot_wavefunctions(backend="matplotlib")
    fig_sp, _ = res1.plot_energy_spectrum(backend="matplotlib")
    assert fig_wf is not None and fig_sp is not None

    for ext in ("json", "csv", "npz", "md"):
        p = res1.export(tmp_path / f"res1.{ext}")
        assert p.exists() and p.stat().st_size > 0

    # 2D & 3D via identical unified API
    res2 = QuantumSimulation(dimension=2, potential="harmonic_oscillator", grid_points=25).solve(number_of_states=3)
    assert res2.dimension == 2 and len(res2.energies) == 3
    assert res2.verify().status in (VerificationStatus.VERIFIED, VerificationStatus.VERIFIED_WITH_WARNINGS)

    res3 = QuantumSimulation(dimension=3, potential="infinite_cubic_box", grid_points=11).solve(number_of_states=2)
    assert res3.dimension == 3 and len(res3.energies) == 2
    assert res3.verify().status in (VerificationStatus.VERIFIED, VerificationStatus.VERIFIED_WITH_WARNINGS)


def test_exception_hierarchy_logging_and_workflow_facade():
    """Verify standardized exceptions (with built-in compatibility), logging, and workflow API."""
    with pytest.raises(InvalidPhysicalParameterError):
        QuantumSimulation(mass=-1.0)
    with pytest.raises(ValueError):  # Backward compatibility with built-in ValueError
        QuantumSimulation(mass=-1.0)
    with pytest.raises(InvalidGridError):
        QuantumConfiguration(dimension=4)  # type: ignore[arg-type]
    with pytest.raises(InvalidPotentialError):
        QuantumSimulation(dimension=1, potential="nonexistent_potential")

    logger = configure_logging(level="WARNING", capture_in_memory=True)
    child = get_logger("test_release")
    child.warning("Diagnostic warning check")
    assert logger.name == "schrodinger"

    qrw = QuantumResearchWorkflow("v1_release_wf").configure_default_stages({
        WorkflowStage.SIMULATION_EXECUTION: lambda ctx: ctx.update({"ran": True})
    })
    ok, wf = qrw.run()
    assert ok is True and wf.status == "COMPLETED" and wf.context["ran"] is True


def test_global_numerical_reliability_audit_tools():
    """Verify Milestone 25 global audit utilities."""
    agg = GlobalErrorAnalyzer.aggregate([
        {"abs_error": 1e-4, "rel_error": 2e-4},
        {"abs_error": 3e-4, "rel_error": 5e-4}
    ])
    assert agg["global_max_abs_error"] == 3e-4

    stab_val = NumericalStabilityValidator()
    st, info = stab_val.validate_operator_stability(np.diag([1.0, 2.0, 3.0]), eigenvalues=[1.0, 2.0, 3.0])
    assert st == VerificationStatus.VERIFIED and info["status"] == "VERIFIED"

    pm = PrecisionManager()
    assert pm.machine_epsilon(Precision.FLOAT64) < pm.machine_epsilon(Precision.FLOAT32)
    assert pm.recommend_precision(500)["recommended"] == "float64"

    reg = RegressionTestManager()
    reg.register("qho_ground", lambda: 0.5, 0.5, tolerance=1e-12)
    assert reg.run_all()["all_passed"] is True

    assert ScientificConsistencyChecker.check_probability_conservation([0.25, 0.75]).passed is True
    assert ScientificConsistencyChecker.check_heisenberg_uncertainty(0.5, 1.0, hbar=1.0).passed is True
    assert ScientificConsistencyChecker.check_variational_upper_bound(0.51, 0.50).passed is True


def test_final_18_scientific_benchmarks_suite(tmp_path):
    """Execute all 18 required Milestone 25 benchmarks and export report."""
    suite = FinalScientificBenchmarkSuite()
    report = suite.run_all()
    assert report["total_benchmarks"] == 18
    assert report["experimental_validation_claimed"] is False
    assert report["all_passed"] is True

    out = suite.export_report(tmp_path / "benchmarks_v1.json")
    assert json.loads(out.read_text(encoding="utf-8"))["passed"] == 18


def test_final_12_demos_and_22_section_unified_ui(tmp_path):
    """Execute all 12 final demonstrations and verify 22-section UI HTML generation."""
    demos = run_all_demos(output_dir=tmp_path / "demos")
    assert len(demos) == 12
    assert demos["demo_1"]["status"] == "VERIFIED"
    assert demos["demo_2"]["status"] == "VERIFIED"
    assert demos["demo_3"]["conservation_error"] < 1e-10
    assert demos["demo_8"]["validation_passed"] is True
    assert (tmp_path / "demos" / "demo12_report.json").exists()

    ui = UnifiedQuantumPlatformUI()
    assert len(ui.SECTIONS) == 22
    ui.attach_json_summary("main_dashboard", {"version": "1.0.0", "demos_executed": 12}, heading="Overview")
    ui.set_error("performance_monitoring", "Sample error notification")
    html_path = ui.export_html(tmp_path / "platform_ui.html")
    text = html_path.read_text(encoding="utf-8")
    assert "22. Report Generation" in text
    assert "Sample error notification" in text
