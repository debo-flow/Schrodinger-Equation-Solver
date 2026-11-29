import math
from typing import Any, Dict
from .configuration import ExperimentBuilder
from .executor import SimulationController
from .analysis import ParameterSweepSpec, ParameterSweepEngine
from .reporting import ExperimentReportGenerator


def run_experiment_a_harmonic_oscillator() -> Dict[str, Any]:
    """Experiment A: Harmonic Oscillator Energy Analysis vs. oscillator frequency omega."""
    base_cfg = (
        ExperimentBuilder.from_template("harmonic_oscillator")
        .with_title("Experiment A: Harmonic Oscillator Frequency Analysis")
        .set_numerical(grid_points=160, num_eigenvalues=3)
        .build_configuration()
    )
    sweep = ParameterSweepEngine().run_sweep(
        base_cfg,
        [ParameterSweepSpec("physical.omega", scale="linear", start=0.5, stop=2.0, num_points=4)]
    )
    combos, ground_energies = sweep.extract_series("ground_energy")
    return {
        "name": "Experiment A: Harmonic Oscillator Energy Analysis",
        "omega_values": [c["physical.omega"] for c in combos],
        "ground_energies": ground_energies,
        "verification_status": sweep.successful_results[-1].verification_status.value,
        "sweep_result": sweep
    }


def run_experiment_b_quantum_tunneling() -> Dict[str, Any]:
    """Experiment B: Quantum Tunneling Parameter Study vs. barrier width and particle energy."""
    base_cfg = (
        ExperimentBuilder.from_template("quantum_tunneling")
        .with_title("Experiment B: Quantum Tunneling Parameter Study")
        .build_configuration()
    )
    sweep = ParameterSweepEngine().run_sweep(
        base_cfg,
        [
            ParameterSweepSpec("physical.potential_params.width", scale="custom", values=[0.5, 1.0, 1.5]),
            ParameterSweepSpec("physical.initial_energy", scale="custom", values=[2.0, 4.0])
        ]
    )
    combos, transmissions = sweep.extract_series("transmission")
    return {
        "name": "Experiment B: Quantum Tunneling Parameter Study",
        "combinations": combos,
        "transmissions": transmissions,
        "verification_status": sweep.successful_results[0].verification_status.value,
        "sweep_result": sweep
    }


def run_experiment_c_gaussian_wavepacket() -> Dict[str, Any]:
    """Experiment C: Gaussian Wavepacket Propagation, translation, and spreading."""
    exp = (
        ExperimentBuilder.from_template("gaussian_wavepacket_propagation")
        .with_title("Experiment C: Gaussian Wavepacket Propagation")
        .set_numerical(grid_points=200, dt=5e-3, t_end=0.6, save_every=10)
        .build()
    )
    ctrl = SimulationController()
    try:
        res = ctrl.run(exp)
        rep = ExperimentReportGenerator.build(exp, res)
        return {
            "name": "Experiment C: Gaussian Wavepacket Propagation",
            "initial_width": res.scalar_outputs["initial_width"],
            "final_width": res.scalar_outputs["final_width"],
            "final_expectation_x": res.scalar_outputs["final_expectation_x"],
            "verification_status": res.verification_status.value,
            "report": rep
        }
    finally:
        ctrl.close()


def run_experiment_d_perturbation_comparison() -> Dict[str, Any]:
    """Experiment D: 1st- vs. 2nd-Order Perturbation Theory Comparison against numerical eigenvalues."""
    base_cfg = (
        ExperimentBuilder.from_template("quantum_perturbation")
        .with_title("Experiment D: Perturbation Theory Comparison")
        .set_numerical(grid_points=160, num_eigenvalues=8)
        .build_configuration()
    )
    sweep = ParameterSweepEngine().run_sweep(
        base_cfg,
        [ParameterSweepSpec("physical.perturbation_strength", scale="custom", values=[0.005, 0.01, 0.02])]
    )
    combos, errors = sweep.extract_series("max_second_order_error")
    return {
        "name": "Experiment D: Perturbation Theory Comparison",
        "lambda_values": [c["physical.perturbation_strength"] for c in combos],
        "max_second_order_errors": errors,
        "verification_status": sweep.successful_results[0].verification_status.value,
        "sweep_result": sweep
    }


def run_experiment_e_thermal_system() -> Dict[str, Any]:
    """Experiment E: Thermal Quantum System thermodynamics vs. temperature."""
    base_cfg = (
        ExperimentBuilder.from_template("thermal_quantum_system")
        .with_title("Experiment E: Thermal Quantum System")
        .set_numerical(grid_points=100, num_eigenvalues=20)
        .build_configuration()
    )
    sweep = ParameterSweepEngine().run_sweep(
        base_cfg,
        [ParameterSweepSpec("physical.temperature", scale="custom", values=[0.3, 0.8, 1.5])]
    )
    combos, u_vals = sweep.extract_series("internal_energy")
    _, cv_vals = sweep.extract_series("heat_capacity")
    return {
        "name": "Experiment E: Thermal Quantum System",
        "temperatures": [c["physical.temperature"] for c in combos],
        "internal_energies": u_vals,
        "heat_capacities": cv_vals,
        "verification_status": sweep.successful_results[-1].verification_status.value,
        "sweep_result": sweep
    }


def run_experiment_f_coupled_channels() -> Dict[str, Any]:
    """Experiment F: Coupled Quantum Channels population transfer vs. coupling strength."""
    base_cfg = (
        ExperimentBuilder.from_template("coupled_quantum_channel")
        .with_title("Experiment F: Coupled Quantum Channels")
        .set_numerical(grid_points=60, num_eigenvalues=4, dt=1e-2, t_end=0.8, save_every=10)
        .build_configuration()
    )
    sweep = ParameterSweepEngine().run_sweep(
        base_cfg,
        [ParameterSweepSpec("physical.coupling_strength", scale="custom", values=[0.0, 0.3, 0.6])]
    )
    combos, final_pops = sweep.extract_series("final_channel_populations")
    return {
        "name": "Experiment F: Coupled Quantum Channels",
        "coupling_strengths": [c["physical.coupling_strength"] for c in combos],
        "final_channel_populations": final_pops,
        "verification_status": sweep.successful_results[-1].verification_status.value,
        "sweep_result": sweep
    }


def run_all_examples() -> Dict[str, Dict[str, Any]]:
    """Executes all 6 scientific benchmark experiments (A through F)."""
    return {
        "A": run_experiment_a_harmonic_oscillator(),
        "B": run_experiment_b_quantum_tunneling(),
        "C": run_experiment_c_gaussian_wavepacket(),
        "D": run_experiment_d_perturbation_comparison(),
        "E": run_experiment_e_thermal_system(),
        "F": run_experiment_f_coupled_channels()
    }
