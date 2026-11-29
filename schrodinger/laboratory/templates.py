from copy import deepcopy
from dataclasses import dataclass, asdict
import math
from typing import Any, Dict, List
from .configuration import ExperimentConfiguration, PhysicalParameters, NumericalParameters


@dataclass(frozen=True)
class ExperimentTemplate:
    """Immutable definition of a reusable quantum experiment template."""
    name: str
    title: str
    description: str
    mathematical_model: str
    required_modules: List[str]
    expected_outputs: List[str]
    validation_criteria: List[str]
    default_configuration: ExperimentConfiguration

    def instantiate(self, **overrides: Any) -> ExperimentConfiguration:
        """
        Returns a fresh, customizable copy of this template's configuration without
        mutating the original template definition.
        """
        cfg = self.default_configuration.copy()
        cfg.template_name = self.name
        if "title" in overrides:
            cfg.title = str(overrides["title"])
        if "objective" in overrides:
            cfg.objective = str(overrides["objective"])
        if "physical" in overrides and isinstance(overrides["physical"], dict):
            for k, v in overrides["physical"].items():
                if not hasattr(cfg.physical, k):
                    raise KeyError(f"Unknown physical parameter '{k}'.")
                setattr(cfg.physical, k, deepcopy(v))
        if "numerical" in overrides and isinstance(overrides["numerical"], dict):
            for k, v in overrides["numerical"].items():
                if not hasattr(cfg.numerical, k):
                    raise KeyError(f"Unknown numerical parameter '{k}'.")
                setattr(cfg.numerical, k, deepcopy(v))
        cfg.assert_valid()
        return cfg

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "mathematical_model": self.mathematical_model,
            "required_modules": list(self.required_modules),
            "expected_outputs": list(self.expected_outputs),
            "validation_criteria": list(self.validation_criteria),
            "example_configuration": self.default_configuration.to_dict()
        }


def _build_templates() -> Dict[str, ExperimentTemplate]:
    templates: List[ExperimentTemplate] = [
        ExperimentTemplate(
            name="infinite_square_well",
            title="Infinite Square Well Experiment",
            description="Computes discrete bound eigenvalues and sinusoidal eigenstates inside rigid Dirichlet walls.",
            mathematical_model="H = -hbar^2/(2m) d^2/dx^2 + V_ISW(x), E_n = n^2 pi^2 hbar^2 / (2 m L^2)",
            required_modules=["schrodinger.potentials", "schrodinger.optimization", "schrodinger.reliability"],
            expected_outputs=["energies", "wavefunctions", "observables", "verification_report"],
            validation_criteria=["Hermitian H", "Eigenpair residual < 1e-5", "Analytical ISW energy & L2 match"],
            default_configuration=ExperimentConfiguration(
                title="Infinite Square Well Experiment",
                model_name="infinite_square_well",
                objective="Verify discrete particle-in-a-box eigenvalues and eigenstates against closed-form analytical solutions.",
                physical=PhysicalParameters(x_min=0.0, x_max=1.0, potential_params={"width": 1.0, "center": 0.5}),
                numerical=NumericalParameters(grid_points=200, num_eigenvalues=4)
            )
        ),
        ExperimentTemplate(
            name="harmonic_oscillator",
            title="Harmonic Oscillator Experiment",
            description="Solves the 1D quantum harmonic oscillator and verifies uniform level spacing hbar*omega.",
            mathematical_model="H = -hbar^2/(2m) d^2/dx^2 + 1/2 m omega^2 (x - x_c)^2, E_n = hbar omega (n + 1/2)",
            required_modules=["schrodinger.potentials", "schrodinger.optimization", "schrodinger.reliability"],
            expected_outputs=["energies", "wavefunctions", "level_spacings", "verification_report"],
            validation_criteria=["Hermitian H", "Uniform level spacing", "Analytical QHO benchmark agreement"],
            default_configuration=ExperimentConfiguration(
                title="Harmonic Oscillator Experiment",
                model_name="harmonic_oscillator",
                objective="Compute and verify bound eigenstates of the 1D Quantum Harmonic Oscillator.",
                physical=PhysicalParameters(x_min=-8.0, x_max=8.0, omega=1.0, potential_params={"center": 0.0}),
                numerical=NumericalParameters(grid_points=240, num_eigenvalues=4)
            )
        ),
        ExperimentTemplate(
            name="finite_potential_well",
            title="Finite Potential Well Experiment",
            description="Finds bound eigenstates of a finite-depth well and compares against exact transcendental roots.",
            mathematical_model="V(x) = -V_0 inside [-L/2, L/2], 0 outside; even/odd transcendental roots.",
            required_modules=["schrodinger.potentials", "schrodinger.optimization", "schrodinger.reliability"],
            expected_outputs=["energies", "wavefunctions", "bound_state_count", "verification_report"],
            validation_criteria=["Bound energies in (-V_0, 0)", "Transcendental reference agreement"],
            default_configuration=ExperimentConfiguration(
                title="Finite Potential Well Experiment",
                model_name="finite_potential_well",
                objective="Analyze bound states and evanescent barrier penetration in a finite square well.",
                physical=PhysicalParameters(x_min=-8.0, x_max=8.0, potential_params={"depth": 12.0, "width": 2.0, "center": 0.0}),
                numerical=NumericalParameters(grid_points=260, num_eigenvalues=3)
            )
        ),
        ExperimentTemplate(
            name="quantum_tunneling",
            title="Quantum Tunneling Experiment",
            description="Computes stationary transmission T(E), reflection R(E), and resonances through a potential barrier.",
            mathematical_model="Stationary scattering off V_0 barrier of width L; R + T = 1.",
            required_modules=["schrodinger.potentials", "schrodinger.scattering", "schrodinger.reliability"],
            expected_outputs=["transmission", "reflection", "scattering_state", "spectrum_report"],
            validation_criteria=["Probability conservation |R + T - 1| < 1e-8", "Analytical barrier T(E) agreement"],
            default_configuration=ExperimentConfiguration(
                title="Quantum Tunneling Experiment",
                model_name="quantum_tunneling",
                objective="Measure quantum tunneling transmission and reflection across a rectangular potential barrier.",
                physical=PhysicalParameters(
                    x_min=-6.0, x_max=6.0, initial_energy=3.0,
                    potential_params={"height": 5.0, "width": 1.0, "center": 0.0}
                ),
                numerical=NumericalParameters(grid_points=200)
            )
        ),
        ExperimentTemplate(
            name="double_well_potential",
            title="Double-Well Potential Experiment",
            description="Solves a symmetric bistable double-well potential exhibiting tunneling doublet splitting.",
            mathematical_model="V(x) = a (x - x_c)^4 - b (x - x_c)^2 + c",
            required_modules=["schrodinger.potentials", "schrodinger.optimization", "schrodinger.reliability"],
            expected_outputs=["energies", "wavefunctions", "doublet_splittings"],
            validation_criteria=["Hermitian H", "Eigenpair residuals < 1e-5", "Orthonormal eigenstates"],
            default_configuration=ExperimentConfiguration(
                title="Double-Well Potential Experiment",
                model_name="double_well_potential",
                objective="Study ground and excited tunneling doublet splittings in a symmetric double well.",
                physical=PhysicalParameters(x_min=-5.0, x_max=5.0, potential_params={"a": 0.5, "b": 2.0, "c": 0.0}),
                numerical=NumericalParameters(grid_points=240, num_eigenvalues=4)
            )
        ),
        ExperimentTemplate(
            name="gaussian_wavepacket_propagation",
            title="Gaussian Wavepacket Propagation",
            description="Propagates a free Gaussian wavepacket and validates group velocity and analytical spreading.",
            mathematical_model="i hbar d(psi)/dt = -(hbar^2/2m) d^2(psi)/dx^2; sigma(t) = sigma_0 sqrt(1 + (hbar t / (2 m sigma_0^2))^2)",
            required_modules=["schrodinger.wavepackets", "schrodinger.dynamics", "schrodinger.reliability"],
            expected_outputs=["times", "expectation_x", "spatial_widths", "norms", "final_state"],
            validation_criteria=["Norm conservation < 1e-4", "Analytical spreading & complex L2 verification"],
            default_configuration=ExperimentConfiguration(
                title="Gaussian Wavepacket Propagation",
                model_name="gaussian_wavepacket_propagation",
                objective="Verify free-particle Gaussian wavepacket translation and quantum dispersion.",
                physical=PhysicalParameters(
                    x_min=-14.0, x_max=14.0,
                    initial_state_type="gaussian",
                    initial_state_params={"x0": -2.5, "sigma": 0.8, "k0": 2.0}
                ),
                numerical=NumericalParameters(
                    grid_points=256, dt=5e-3, t_end=0.8, save_every=10, integration_algorithm="split_operator"
                )
            )
        ),
        ExperimentTemplate(
            name="wavepacket_scattering",
            title="Wavepacket Scattering Experiment",
            description="Evolves an incident Gaussian wavepacket colliding with a finite rectangular barrier.",
            mathematical_model="i hbar d(psi)/dt = [T + V_barrier(x)] psi(x, t)",
            required_modules=["schrodinger.wavepackets", "schrodinger.dynamics", "schrodinger.potentials"],
            expected_outputs=["times", "transmitted_probability", "reflected_probability", "norms"],
            validation_criteria=["Unitary norm conservation", "Static Hamiltonian energy conservation"],
            default_configuration=ExperimentConfiguration(
                title="Wavepacket Scattering Experiment",
                model_name="wavepacket_scattering",
                objective="Simulate time-dependent reflection and tunneling of a localized wavepacket at a barrier.",
                physical=PhysicalParameters(
                    x_min=-14.0, x_max=14.0,
                    potential_params={"height": 3.0, "width": 1.0, "center": 1.0},
                    initial_state_type="gaussian",
                    initial_state_params={"x0": -3.5, "sigma": 0.8, "k0": 2.5}
                ),
                numerical=NumericalParameters(
                    grid_points=256, dt=5e-3, t_end=1.2, save_every=15, integration_algorithm="split_operator"
                )
            )
        ),
        ExperimentTemplate(
            name="coupled_quantum_channel",
            title="Coupled Quantum Channel Experiment",
            description="Solves a multi-channel coupled Hamiltonian and simulates coherent Rabi population transfer.",
            mathematical_model="H = T I_N + V(x), V_{ij} = V_{ji}^*",
            required_modules=["schrodinger.coupled", "schrodinger.reliability"],
            expected_outputs=["energies", "channel_populations", "population_trajectory", "verification_report"],
            validation_criteria=["Hermitian block H", "Complete-state norm = 1", "Channel population conservation"],
            default_configuration=ExperimentConfiguration(
                title="Coupled Quantum Channel Experiment",
                model_name="coupled_quantum_channel",
                objective="Analyze hybridized eigenstates and time-dependent channel population transfer.",
                physical=PhysicalParameters(x_min=0.0, x_max=math.pi, num_channels=2, coupling_strength=0.4),
                numerical=NumericalParameters(
                    grid_points=100, num_eigenvalues=4, dt=5e-3, t_end=1.0, save_every=10, integration_algorithm="crank_nicolson"
                )
            )
        ),
        ExperimentTemplate(
            name="quantum_perturbation",
            title="Quantum Perturbation Experiment",
            description="Compares 1st- and 2nd-order Rayleigh-Schrödinger perturbation theory against exact numerical eigenvalues.",
            mathematical_model="H = H_0(QHO) + lambda * x^p",
            required_modules=["schrodinger.perturbation", "schrodinger.reliability"],
            expected_outputs=["unperturbed_energies", "first_order_energies", "second_order_energies", "exact_numerical_energies"],
            validation_criteria=["2nd-order improves over 1st-order at small lambda", "APPROXIMATELY_VERIFIED status"],
            default_configuration=ExperimentConfiguration(
                title="Quantum Perturbation Experiment",
                model_name="quantum_perturbation",
                objective="Benchmark 1st- and 2nd-order perturbation corrections for an anharmonic oscillator.",
                physical=PhysicalParameters(x_min=-8.0, x_max=8.0, omega=1.0, perturbation_strength=0.02, perturbation_power=4),
                numerical=NumericalParameters(grid_points=200, num_eigenvalues=10, verification_profile="standard")
            )
        ),
        ExperimentTemplate(
            name="variational_ground_state",
            title="Variational Ground-State Experiment",
            description="Optimizes a parameterized Gaussian trial state via Rayleigh-Ritz minimization and verifies E[psi] >= E_0.",
            mathematical_model="E[psi(alpha)] = <psi|H|psi>/<psi|psi> >= E_0",
            required_modules=["schrodinger.perturbation", "schrodinger.reliability"],
            expected_outputs=["optimal_energy", "optimal_parameters", "reference_ground_energy", "upper_bound_verified"],
            validation_criteria=["Variational upper bound E[psi] >= E_0", "Optimizer convergence"],
            default_configuration=ExperimentConfiguration(
                title="Variational Ground-State Experiment",
                model_name="variational_ground_state",
                objective="Estimate the ground-state energy variationally and verify the Rayleigh-Ritz upper bound.",
                physical=PhysicalParameters(x_min=-7.0, x_max=7.0, omega=1.0, perturbation_strength=0.1),
                numerical=NumericalParameters(grid_points=200)
            )
        ),
        ExperimentTemplate(
            name="density_matrix",
            title="Density Matrix Experiment",
            description="Constructs a quantum state density matrix, computes purity/entropy/coherence, and applies a Kraus channel.",
            mathematical_model="rho = sum_i p_i |psi_i><psi_i|, E(rho) = sum_k K_k rho K_k^dagger",
            required_modules=["schrodinger.quantum_info", "schrodinger.reliability"],
            expected_outputs=["purity", "von_neumann_entropy", "l1_coherence", "channel_output"],
            validation_criteria=["Hermiticity", "Positive semidefiniteness", "Unit trace", "CPTP channel preservation"],
            default_configuration=ExperimentConfiguration(
                title="Density Matrix Experiment",
                model_name="density_matrix",
                objective="Analyze pure/mixed state purity, von Neumann entropy, coherence, and amplitude damping.",
                physical=PhysicalParameters(
                    ensemble_probabilities=[0.75, 0.25],
                    potential_params={"damping_gamma": 0.2}
                ),
                numerical=NumericalParameters()
            )
        ),
        ExperimentTemplate(
            name="quantum_entanglement",
            title="Quantum Entanglement Experiment",
            description="Performs partial trace and Schmidt decomposition on a bipartite Bell state.",
            mathematical_model="|Phi+> = (|00> + |11>)/sqrt(2), rho_A = Tr_B(rho_AB), E = S(rho_A)",
            required_modules=["schrodinger.quantum_info", "schrodinger.reliability"],
            expected_outputs=["schmidt_rank", "schmidt_coefficients", "entanglement_entropy", "reduced_rho_a"],
            validation_criteria=["Schmidt reconstruction error < 1e-10", "Exact Bell entropy = 1 bit"],
            default_configuration=ExperimentConfiguration(
                title="Quantum Entanglement Experiment",
                model_name="quantum_entanglement",
                objective="Quantify bipartite entanglement via reduced density matrices and Schmidt decomposition.",
                physical=PhysicalParameters(bell_state_label="phi+"),
                numerical=NumericalParameters()
            )
        ),
        ExperimentTemplate(
            name="thermal_quantum_system",
            title="Thermal Quantum System Experiment",
            description="Computes canonical thermal density matrix, Z, U, F, S, C_V, and temperature sweep for a QHO.",
            mathematical_model="rho(beta) = exp(-beta H) / Z, F = -k_B T ln Z, C_V = Var(E)/(k_B T^2)",
            required_modules=["schrodinger.statistical", "schrodinger.reliability"],
            expected_outputs=["partition_function", "internal_energy", "helmholtz_free_energy", "thermal_entropy", "heat_capacity"],
            validation_criteria=["F = U - TS", "C_V fluctuation == dU/dT", "Analytical thermal QHO match"],
            default_configuration=ExperimentConfiguration(
                title="Thermal Quantum System Experiment",
                model_name="thermal_quantum_system",
                objective="Evaluate finite-temperature canonical thermodynamics of a quantum harmonic oscillator.",
                physical=PhysicalParameters(x_min=-8.0, x_max=8.0, omega=1.0, temperature=1.5),
                numerical=NumericalParameters(grid_points=140, num_eigenvalues=25)
            )
        ),
        ExperimentTemplate(
            name="quantum_state_evolution",
            title="Quantum State Evolution Experiment",
            description="Evolves a coherent state or eigenstate superposition in a harmonic oscillator potential.",
            mathematical_model="i hbar d(psi)/dt = [T + 1/2 m omega^2 x^2] psi(x, t)",
            required_modules=["schrodinger.wavepackets", "schrodinger.dynamics", "schrodinger.reliability"],
            expected_outputs=["times", "expectation_x", "expectation_p", "total_energy", "norms"],
            validation_criteria=["Unitary norm conservation", "Static energy conservation", "Coherent oscillation <x(t)>"],
            default_configuration=ExperimentConfiguration(
                title="Quantum State Evolution Experiment",
                model_name="quantum_state_evolution",
                objective="Simulate unitary time evolution of a displaced coherent state in a harmonic potential.",
                physical=PhysicalParameters(
                    x_min=-10.0, x_max=10.0, omega=1.0,
                    initial_state_type="coherent",
                    initial_state_params={"alpha_real": 1.2, "alpha_imag": 0.0}
                ),
                numerical=NumericalParameters(
                    grid_points=200, dt=5e-3, t_end=1.0, save_every=10, integration_algorithm="split_operator"
                )
            )
        )
    ]
    return {t.name: t for t in templates}


class ExperimentTemplateLibrary:
    """Registry of 14 immutable predefined quantum experiment templates."""

    _TEMPLATES: Dict[str, ExperimentTemplate] = _build_templates()

    @classmethod
    def list_templates(cls) -> List[str]:
        return sorted(cls._TEMPLATES.keys())

    @classmethod
    def get_template(cls, name: str) -> ExperimentTemplate:
        key = name.strip().lower()
        if key not in cls._TEMPLATES:
            raise KeyError(
                f"Unknown experiment template '{name}'. Available: {cls.list_templates()}"
            )
        return cls._TEMPLATES[key]

    @classmethod
    def create_configuration(cls, name: str, **overrides: Any) -> ExperimentConfiguration:
        return cls.get_template(name).instantiate(**overrides)

    @classmethod
    def catalog(cls) -> List[Dict[str, Any]]:
        return [cls._TEMPLATES[k].summary_dict() for k in cls.list_templates()]
