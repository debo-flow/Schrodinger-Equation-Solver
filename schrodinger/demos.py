"""
Final End-to-End Demonstration Suite (Demos 1–12) for Schrödinger Equation Solver v1.0.0.
Every demonstration executes using documented public APIs and returns verified outputs.
"""

import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .api import QuantumSimulation
from .potentials import BarrierPotential, FreeParticle, InfiniteSquareWell, HarmonicOscillator
from .numerical.grid import SpatialGrid, BoundaryCondition
from .scattering import ScatteringEngine
from .dynamics import TimeDependentSchrodingerEngine, IntegratorType, InitialStateBuilder
from .coupled import CoupledQuantumSystem
from .perturbation import MonomialPotential, PerturbationSystem
from .quantum_info import DensityMatrix, QuantumInformationEngine
from .statistical import ThermalQuantumSystem, ThermalValidationEngine
from .research import (
    SimulationTask,
    AdvancedSweepSpec,
    AdvancedParameterSweepEngine,
    ReproducibilityManager,
    ResearchReportBuilder,
    ReportExporter
)


def demo_1_harmonic_oscillator_1d() -> Dict[str, Any]:
    """DEMO 1: Solve a 1D harmonic oscillator via public `QuantumSimulation` API."""
    sim = QuantumSimulation(dimension=1, potential="harmonic_oscillator", mass=1.0, omega=1.0, grid_points=200)
    res = sim.solve(number_of_states=5)
    ver = res.verify()
    return {"demo": "DEMO 1: 1D Harmonic Oscillator", "energies": res.energies.tolist(), "status": ver.status.value}


def demo_2_infinite_square_well() -> Dict[str, Any]:
    """DEMO 2: Calculate eigenstates of a 1D infinite square well."""
    sim = QuantumSimulation(dimension=1, potential="infinite_square_well", grid_points=200)
    res = sim.solve(number_of_states=4)
    ver = res.verify()
    return {"demo": "DEMO 2: Infinite Square Well", "energies": res.energies.tolist(), "status": ver.status.value}


def demo_3_quantum_tunneling() -> Dict[str, Any]:
    """DEMO 3: Simulate quantum tunneling through a rectangular barrier."""
    barrier = BarrierPotential(height=5.0, width=1.0, center=0.0)
    state = ScatteringEngine().solve_scattering(barrier, energy=3.0)
    return {
        "demo": "DEMO 3: Quantum Tunneling",
        "transmission": state.transmission,
        "reflection": state.reflection,
        "conservation_error": abs(state.transmission + state.reflection - 1.0)
    }


def demo_4_gaussian_wavepacket() -> Dict[str, Any]:
    """DEMO 4: Propagate a free Gaussian wavepacket."""
    grid = SpatialGrid(-12.0, 12.0, 180, boundary_condition=BoundaryCondition.DIRICHLET)
    wf0 = InitialStateBuilder.gaussian_wavepacket(grid, x0=-2.0, sigma=0.8, k0=2.0)
    res = TimeDependentSchrodingerEngine().propagate(
        grid, FreeParticle(), wf0, t_end=0.5, dt=5e-3, method=IntegratorType.SPLIT_OPERATOR, save_every=10
    )
    return {
        "demo": "DEMO 4: Gaussian Wavepacket Propagation",
        "final_norm": float(res.evolution.norms[-1]),
        "final_expectation_x": float(res.observables.expectation_x[-1]) if res.observables else None
    }


def demo_5_coupled_channel_system() -> Dict[str, Any]:
    """DEMO 5: Analyze a coupled two-channel quantum system."""
    grid = SpatialGrid(0.0, math.pi, 60)
    well = InfiniteSquareWell(width=math.pi, center=0.5 * math.pi)
    c_sys = CoupledQuantumSystem.from_channels(grid, [well, well], couplings={(0, 1): 0.25})
    c_res = c_sys.solve_eigenstates(num_eigenvalues=4)
    return {
        "demo": "DEMO 5: Coupled Two-Channel System",
        "energies": c_res.energies.tolist(),
        "ground_channel_populations": c_res.eigenstates[0].channel_populations.tolist()
    }


def demo_6_perturbation_theory() -> Dict[str, Any]:
    """DEMO 6: Calculate 1st- and 2nd-order perturbative energy corrections."""
    grid = SpatialGrid(-8.0, 8.0, 180)
    p_sys = PerturbationSystem.from_single_channel(
        grid, HarmonicOscillator(), MonomialPotential(power=4, coeff=1.0),
        lambda_strength=0.02, num_unperturbed_states=8
    )
    nd = p_sys.solve_non_degenerate(target_states=[0, 1], order=2)
    return {
        "demo": "DEMO 6: Perturbative Energy Corrections",
        "second_order_energies": [r.total_approximate_energy for r in nd]
    }


def demo_7_density_matrix() -> Dict[str, Any]:
    """DEMO 7: Analyze a mixed quantum density matrix."""
    rho = DensityMatrix.from_ensemble([[1.0, 0.0], [0.0, 1.0]], [0.7, 0.3])
    rep = QuantumInformationEngine(log_base=2.0).analyze_state(rho)
    return {
        "demo": "DEMO 7: Quantum Density Matrix Analysis",
        "classification": rep.state_classification,
        "purity": rep.purity,
        "von_neumann_entropy_bits": rep.von_neumann_entropy
    }


def demo_8_thermal_oscillator() -> Dict[str, Any]:
    """DEMO 8: Calculate canonical thermal properties of a harmonic oscillator."""
    grid = SpatialGrid(-8.0, 8.0, 120)
    t_sys = ThermalQuantumSystem.from_single_channel(grid, HarmonicOscillator(), num_eigenvalues=20)
    rep = ThermalValidationEngine().validate_system(t_sys, temperature=1.5)
    return {
        "demo": "DEMO 8: Thermal Harmonic Oscillator",
        "internal_energy": rep.internal_energy,
        "thermal_entropy": rep.thermal_entropy,
        "heat_capacity": rep.heat_capacity,
        "validation_passed": rep.validation_passed
    }


def demo_9_harmonic_oscillator_2d() -> Dict[str, Any]:
    """DEMO 9: Solve a 2D harmonic oscillator via public `QuantumSimulation` API."""
    sim = QuantumSimulation(dimension=2, potential="harmonic_oscillator", grid_points=29)
    res = sim.solve(number_of_states=6)
    ver = res.verify()
    return {"demo": "DEMO 9: 2D Harmonic Oscillator", "energies": res.energies.tolist(), "status": ver.status.value}


def demo_10_infinite_cubic_box_3d() -> Dict[str, Any]:
    """DEMO 10: Solve a 3D infinite cubic box via public `QuantumSimulation` API."""
    sim = QuantumSimulation(dimension=3, potential="infinite_cubic_box", grid_points=13)
    res = sim.solve(number_of_states=4)
    ver = res.verify()
    return {"demo": "DEMO 10: 3D Infinite Cubic Box", "energies": res.energies.tolist(), "status": ver.status.value}


def demo_11_parameter_sweep() -> Dict[str, Any]:
    """DEMO 11: Perform an automated parameter sweep over oscillator frequency."""
    base = SimulationTask(
        "demo11_qho", "harmonic_oscillator", dimensions=1,
        parameters={"omega": 1.0, "x_min": -7.0, "x_max": 7.0},
        numerical={"grid_points": 140, "num_eigenvalues": 2}
    )
    sw = AdvancedParameterSweepEngine().run_sweep(
        base, [AdvancedSweepSpec("parameters.omega", mode="linear", low=0.5, high=2.0, num_samples=4)]
    )
    combos, e0s = sw.extract_series("ground_energy")
    return {
        "demo": "DEMO 11: Automated Parameter Sweep",
        "omegas": [c["parameters.omega"] for c in combos],
        "ground_energies": e0s
    }


def demo_12_complete_research_report(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """DEMO 12: Generate and export a complete reproducible scientific research report."""
    sim = QuantumSimulation(dimension=1, potential="harmonic_oscillator", mass=1.0, omega=1.0, grid_points=200)
    res = sim.solve(number_of_states=4)
    ver = res.verify()
    obs = res.analyze(state_index=0)
    manifest = ReproducibilityManager().create_manifest(
        simulation_configuration=sim.configuration.to_dict(),
        solver_algorithm="OptimizationEngine"
    )
    report = (
        ResearchReportBuilder("DEMO 12: QHO Complete Research Report", "Verify 1D QHO spectrum & observables.", "harmonic_oscillator")
        .set_results({"energies": res.energies.tolist()}, analytical_reference={"energies": [0.5, 1.5, 2.5, 3.5]}, observables=obs)
        .set_verification_and_errors({"status": ver.status.value}, errors=ver.absolute_errors)
        .set_reproducibility(manifest)
        .build()
    )
    exported: Dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        exported["json"] = str(ReportExporter.export_json(report, out / "demo12_report.json"))
        exported["markdown"] = str(ReportExporter.export_markdown(report, out / "demo12_report.md"))
        exported["html"] = str(ReportExporter.export_html(report, out / "demo12_report.html"))
    return {
        "demo": "DEMO 12: Complete Scientific Research Report",
        "status": ver.status.value,
        "exported_files": exported
    }


def run_all_demos(output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    """Executes all 12 final demonstrations sequentially."""
    return {
        "demo_1": demo_1_harmonic_oscillator_1d(),
        "demo_2": demo_2_infinite_square_well(),
        "demo_3": demo_3_quantum_tunneling(),
        "demo_4": demo_4_gaussian_wavepacket(),
        "demo_5": demo_5_coupled_channel_system(),
        "demo_6": demo_6_perturbation_theory(),
        "demo_7": demo_7_density_matrix(),
        "demo_8": demo_8_thermal_harmonic_oscillator(),
        "demo_9": demo_9_harmonic_oscillator_2d(),
        "demo_10": demo_10_infinite_cubic_box_3d(),
        "demo_11": demo_11_parameter_sweep(),
        "demo_12": demo_12_complete_research_report(output_dir=output_dir)
    }
