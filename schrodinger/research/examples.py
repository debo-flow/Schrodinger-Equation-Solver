from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import DoubleWell
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.multidim import MultiDimensionalAnalyticalBenchmarks

from .orchestrator import SimulationTask, QuantumSimulationOrchestrator
from .sweeps import AdvancedSweepSpec, AdvancedParameterSweepEngine
from .optimization import ScientificParameterOptimizer
from .state_dynamics import AdvancedStateDynamicsAnalyzer
from .datasets import DatasetMetadata, QuantumDataset, DatasetManager
from .reproducibility import ReproducibilityManager
from .reporting import (
    ResearchReportBuilder,
    ReportExporter,
    ResearchVisualizationEngine,
    ScientificFigureCollector
)


def example_1_harmonic_oscillator_frequency_study(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 1: Harmonic oscillator energy vs. frequency (Config -> Exec -> Verify -> Viz -> Export)."""
    base = SimulationTask(
        task_id="ex1_qho", model_name="harmonic_oscillator", dimensions=1,
        parameters={"mass": 1.0, "hbar": 1.0, "omega": 1.0, "x_min": -8.0, "x_max": 8.0},
        numerical={"grid_points": 160, "num_eigenvalues": 3}
    )
    sweep = AdvancedParameterSweepEngine().run_sweep(
        base, [AdvancedSweepSpec("parameters.omega", mode="linear", low=0.5, high=2.0, num_samples=4)]
    )
    combos, e0_vals = sweep.extract_series("ground_energy")
    omegas = [c["parameters.omega"] for c in combos]
    ana_e0 = [0.5 * w for w in omegas]

    viz = ResearchVisualizationEngine()
    fig, _ = viz.plot_parameter_response(omegas, e0_vals, "ω", "E_0", analytical_values=ana_e0)
    try:
        if output_dir is not None:
            out = Path(output_dir) / "example_1"
            sweep.export_json(out / "sweep.json")
            sweep.export_csv(out / "sweep.csv")
            ds = QuantumDataset(
                DatasetMetadata("ex1_qho_freq", "parameter_sweep"),
                scalars={"max_error": float(np.max(np.abs(np.asarray(e0_vals) - np.asarray(ana_e0))))},
                arrays={"omega": np.asarray(omegas), "ground_energy": np.asarray(e0_vals)}
            )
            DatasetManager(out / "datasets").save(ds)
            rep = (
                ResearchReportBuilder("Example 1: QHO Energy vs Frequency", "Verify E_0(omega) = 0.5*omega.", "harmonic_oscillator")
                .set_results({"omegas": omegas, "ground_energies": e0_vals}, analytical_reference={"ground_energies": ana_e0})
                .set_verification_and_errors({"status": sweep.records[-1]["verification_status"]})
                .build()
            )
            ReportExporter.export_markdown(rep, out / "report.md")
    finally:
        viz.pm.figures.close_all()

    return {
        "example": "Example 1: Harmonic Oscillator Energy vs Frequency",
        "omegas": omegas,
        "ground_energies": e0_vals,
        "verification_status": sweep.records[-1]["verification_status"]
    }


def example_2_tunneling_vs_barrier_height(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 2: Quantum tunneling transmission vs. barrier height."""
    base = SimulationTask(
        task_id="ex2_tunneling", model_name="quantum_tunneling", dimensions=1,
        parameters={"initial_energy": 3.0, "height": 5.0, "width": 1.0}
    )
    sweep = AdvancedParameterSweepEngine().run_sweep(
        base, [AdvancedSweepSpec("parameters.height", mode="linear", low=2.0, high=8.0, num_samples=4)]
    )
    combos, t_vals = sweep.extract_series("transmission")
    heights = [c["parameters.height"] for c in combos]

    viz = ResearchVisualizationEngine()
    fig, _ = viz.plot_parameter_response(heights, t_vals, "Barrier Height V_0", "Transmission T")
    try:
        if output_dir is not None:
            out = Path(output_dir) / "example_2"
            sweep.export_csv(out / "tunneling.csv")
            sweep.export_npz(out / "tunneling.npz")
    finally:
        viz.pm.figures.close_all()

    return {
        "example": "Example 2: Quantum Tunneling vs Barrier Height",
        "heights": heights,
        "transmissions": t_vals,
        "verification_status": sweep.records[0]["verification_status"]
    }


def example_3_double_well_parameter_optimization(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 3: Optimize double-well depth parameter `b` to match a target ground energy."""
    grid = SpatialGrid(-5.0, 5.0, 120, boundary_condition=BoundaryCondition.DIRICHLET)
    opt_eng = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False, run_stability_check=False))
    target_e0 = -0.5

    def _objective(vec: np.ndarray) -> float:
        b_val = float(vec[0])
        if b_val <= 0.2:
            return 1e6
        res = opt_eng.solve_system(grid, DoubleWell(a=0.5, b=b_val, c=0.0), num_eigenvalues=1)
        return float((res.energies[0] - target_e0) ** 2)

    opt_res = ScientificParameterOptimizer.optimize(
        _objective, initial_params=[1.2], parameter_names=["b"],
        method="Nelder-Mead", bounds=[(0.5, 4.0)], tolerance=1e-4, max_iterations=40
    )
    viz = ResearchVisualizationEngine()
    fig, _ = viz.plot_optimization_convergence(opt_res)
    try:
        if output_dir is not None:
            out = Path(output_dir) / "example_3"
            rep = (
                ResearchReportBuilder("Example 3: Double-Well Optimization", "Calibrate parameter b to target E_0.", "double_well_potential")
                .set_results(opt_res.to_summary_dict())
                .set_verification_and_errors({"status": "APPROXIMATELY_VERIFIED" if opt_res.converged else "FAILED"})
                .build()
            )
            ReportExporter.export_json(rep, out / "report.json")
    finally:
        viz.pm.figures.close_all()

    return {
        "example": "Example 3: Double-Well Parameter Optimization",
        "optimal_b": opt_res.optimal_parameters["b"],
        "optimal_objective": opt_res.optimal_objective,
        "verification_status": "APPROXIMATELY_VERIFIED" if opt_res.converged else "FAILED"
    }


def example_4_gaussian_wavepacket_evolution(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 4: Gaussian wavepacket time evolution with unified state/dynamics analysis."""
    orch = QuantumSimulationOrchestrator()
    task = SimulationTask(
        task_id="ex4_wavepacket", model_name="gaussian_wavepacket_propagation", dimensions=1,
        parameters={"x_min": -12.0, "x_max": 12.0, "initial_state_params": {"x0": -2.0, "sigma": 0.8, "k0": 2.0}},
        numerical={"grid_points": 180, "dt": 5e-3, "t_end": 0.5, "save_every": 10}
    )
    rec = orch.run_task(task)
    dyn_rep = AdvancedStateDynamicsAnalyzer.analyze_wavepacket_evolution(rec["raw_result"].raw_objects["solve_result"])

    if output_dir is not None:
        out = Path(output_dir) / "example_4"
        ds = QuantumDataset(
            DatasetMetadata("ex4_wavepacket", "time_evolution"),
            scalars=dyn_rep.metrics,
            arrays=dyn_rep.trajectories
        )
        DatasetManager(out / "datasets").save(ds)

    return {
        "example": "Example 4: Gaussian Wavepacket Time Evolution",
        "max_norm_deviation": dyn_rep.metrics["max_norm_deviation"],
        "final_expectation_x": dyn_rep.metrics["final_expectation_x"],
        "verification_status": rec["verification_status"]
    }


def example_5_thermal_harmonic_oscillator(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 5: Thermal harmonic oscillator analysis across temperatures."""
    base = SimulationTask(
        task_id="ex5_thermal", model_name="thermal_quantum_system", dimensions=1,
        parameters={"omega": 1.0, "temperature": 1.0, "x_min": -8.0, "x_max": 8.0},
        numerical={"grid_points": 100, "num_eigenvalues": 20}
    )
    sweep = AdvancedParameterSweepEngine().run_sweep(
        base, [AdvancedSweepSpec("parameters.temperature", mode="custom", values=[0.4, 1.0, 2.0])]
    )
    combos, u_vals = sweep.extract_series("internal_energy")
    temps = [c["parameters.temperature"] for c in combos]

    if output_dir is not None:
        out = Path(output_dir) / "example_5"
        sweep.export_json(out / "thermal_sweep.json")

    return {
        "example": "Example 5: Thermal Harmonic Oscillator Analysis",
        "temperatures": temps,
        "internal_energies": u_vals,
        "verification_status": sweep.records[-1]["verification_status"]
    }


def example_6_2d_harmonic_oscillator_study(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 6: 2D quantum harmonic oscillator parameter study vs. omega."""
    base = SimulationTask(
        task_id="ex6_2d_qho", model_name="harmonic_oscillator_2d", dimensions=2,
        parameters={"mass": 1.0, "omega": 1.0, "x_min": -5.0, "x_max": 5.0, "y_min": -5.0, "y_max": 5.0},
        numerical={"nx": 25, "ny": 25, "num_eigenvalues": 3}
    )
    sweep = AdvancedParameterSweepEngine().run_sweep(
        base, [AdvancedSweepSpec("parameters.omega", mode="custom", values=[0.8, 1.2])]
    )
    combos, e0_vals = sweep.extract_series("ground_energy")

    if output_dir is not None:
        out = Path(output_dir) / "example_6"
        sweep.export_json(out / "qho_2d_study.json")

    return {
        "example": "Example 6: 2D Quantum Harmonic Oscillator Parameter Study",
        "omegas": [c["parameters.omega"] for c in combos],
        "ground_energies": e0_vals,
        "verification_status": sweep.records[-1]["verification_status"]
    }


def example_7_3d_cubic_box_convergence(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Example 7: 3D infinite potential box grid convergence study with manifest and report export."""
    conv = MultiDimensionalAnalyticalBenchmarks.grid_convergence_study(
        "infinite_cubic_box_3d", points_per_axis=[9, 13], accuracy_order=2
    )
    manifest = ReproducibilityManager().create_manifest(
        simulation_configuration={"model": "infinite_cubic_box_3d", "points_per_axis": [9, 13]},
        grid_configuration={"dimensions": 3, "points_per_axis": [9, 13]},
        solver_algorithm="sparse_shift_invert"
    )
    if output_dir is not None:
        out = Path(output_dir) / "example_7"
        manifest.export_json(out / "manifest.json")
        rep = (
            ResearchReportBuilder("Example 7: 3D Cubic Box Convergence", "Demonstrate 3D O(h^2) grid convergence.", "infinite_cubic_box_3d")
            .set_results({"ground_energies": conv.ground_energies})
            .set_verification_and_errors(
                {"status": "VERIFIED" if conv.is_monotonically_converging else "FAILED"},
                convergence={"errors": conv.ground_energy_errors, "estimated_order": conv.estimated_convergence_order}
            )
            .set_reproducibility(manifest)
            .build()
        )
        ReportExporter.export_html(rep, out / "report.html")

    return {
        "example": "Example 7: 3D Infinite Potential Box Convergence Study",
        "ground_energies": conv.ground_energies,
        "ground_energy_errors": conv.ground_energy_errors,
        "is_monotonically_converging": conv.is_monotonically_converging,
        "verification_status": "VERIFIED" if conv.is_monotonically_converging else "FAILED"
    }


def run_all_research_examples(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    return {
        "example_1": example_1_harmonic_oscillator_frequency_study(output_dir=output_dir),
        "example_2": example_2_tunneling_vs_barrier_height(output_dir=output_dir),
        "example_3": example_3_double_well_parameter_optimization(output_dir=output_dir),
        "example_4": example_4_gaussian_wavepacket_evolution(output_dir=output_dir),
        "example_5": example_5_thermal_harmonic_oscillator(output_dir=output_dir),
        "example_6": example_6_2d_harmonic_oscillator_study(output_dir=output_dir),
        "example_7": example_7_3d_cubic_box_convergence(output_dir=output_dir)
    }
