from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import (
    InfiniteSquareWell,
    HarmonicOscillator,
    FiniteSquareWell,
    DoubleWell,
    BarrierPotential,
    FreeParticle
)
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.scattering import ScatteringConfig, ScatteringEngine, ResonanceAnalyzer
from schrodinger.wavepackets import (
    GaussianWavepacketGenerator,
    CoherentStateGenerator,
    WavepacketDynamicsAnalyzer
)
from schrodinger.dynamics import IntegratorType, TimeDependentSchrodingerEngine
from schrodinger.coupled import CoupledQuantumSystem, MultiComponentWavefunction
from schrodinger.perturbation import (
    MonomialPotential,
    PerturbationSystem,
    VariationalSolver
)
from schrodinger.quantum_info import (
    DensityMatrix,
    QuantumChannel,
    EntanglementAnalyzer,
    QuantumInformationEngine
)
from schrodinger.statistical import (
    ThermalQuantumSystem,
    ThermalValidationEngine,
    QuantumOscillatorThermalModel
)
from schrodinger.reliability import (
    VerificationStatus,
    ScientificVerificationEngine,
    ReproducibilityEngine,
    ReferenceSolutionManager
)
from schrodinger.visualization import VisualizationEngine, PlotConfiguration

from .configuration import ExperimentConfiguration
from .models import ExecutionStatus, QuantumExperiment, ExperimentResult, ExperimentRegistry
from .resources import ComputationalResourceManager, ResourceLimits
from .workflow import WorkflowPipeline, WorkflowStage
from .analysis import ExperimentAnalysisEngine


_BC_MAP = {
    "dirichlet": BoundaryCondition.DIRICHLET,
    "neumann": BoundaryCondition.NEUMANN,
    "periodic": BoundaryCondition.PERIODIC
}

_INTEGRATOR_MAP = {
    "crank_nicolson": IntegratorType.CRANK_NICOLSON,
    "rk4": IntegratorType.RK4,
    "split_operator": IntegratorType.SPLIT_OPERATOR
}


class ExperimentExecutor:
    """
    Orchestrates the 9-stage automated experiment workflow by dispatching strictly
    to existing Milestone 1–21 computational, verification, and visualization engines.
    Supports deterministic result caching, cancellation, and safe exception capture.
    """

    def __init__(
        self,
        resource_manager: Optional[ComputationalResourceManager] = None,
        enable_cache: bool = True,
        cache_size: int = 32
    ):
        self.resources = resource_manager if resource_manager is not None else ComputationalResourceManager()
        self.enable_cache = bool(enable_cache)
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @staticmethod
    def _config_fingerprint(config: ExperimentConfiguration) -> str:
        payload = {
            "model": config.model_name,
            "physical": config.to_dict()["physical"],
            "numerical": config.to_dict()["numerical"]
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @staticmethod
    def _build_grid(config: ExperimentConfiguration) -> SpatialGrid:
        bc = _BC_MAP[config.numerical.boundary_condition]
        return SpatialGrid(
            x_min=config.physical.x_min,
            x_max=config.physical.x_max,
            points=config.numerical.grid_points,
            boundary_condition=bc
        )

    def _run_model_computation(
        self,
        config: ExperimentConfiguration,
        cancel_event: threading.Event
    ) -> Dict[str, Any]:
        """Dispatches computation to the appropriate Milestone 1–19 engine."""
        if cancel_event.is_set():
            raise InterruptedError("Simulation cancelled before execution.")

        p = config.physical
        n = config.numerical
        model = config.model_name
        out: Dict[str, Any] = {
            "scalar_outputs": {},
            "array_outputs": {},
            "solver_info": {},
            "raw_objects": {}
        }

        if model in ("infinite_square_well", "harmonic_oscillator", "finite_potential_well", "double_well_potential"):
            grid = self._build_grid(config)
            if model == "infinite_square_well":
                width = float(p.potential_params.get("width", p.x_max - p.x_min))
                center = float(p.potential_params.get("center", 0.5 * (p.x_min + p.x_max)))
                potential = InfiniteSquareWell(width=width, center=center, unit_system=p.unit_system)
                model_params = {"width": width, "center": center, "mass": p.mass, "hbar": p.hbar}
            elif model == "harmonic_oscillator":
                center = float(p.potential_params.get("center", 0.0))
                potential = HarmonicOscillator(mass=p.mass, omega=p.omega, center=center, unit_system=p.unit_system)
                model_params = {"mass": p.mass, "omega": p.omega, "hbar": p.hbar, "center": center}
            elif model == "finite_potential_well":
                depth = float(p.potential_params.get("depth", 12.0))
                width = float(p.potential_params.get("width", 2.0))
                center = float(p.potential_params.get("center", 0.0))
                potential = FiniteSquareWell(depth=depth, width=width, center=center, unit_system=p.unit_system)
                model_params = {"depth": depth, "width": width, "mass": p.mass, "hbar": p.hbar, "center": center}
            else:
                a_c = float(p.potential_params.get("a", 0.5))
                b_c = float(p.potential_params.get("b", 2.0))
                c_c = float(p.potential_params.get("c", 0.0))
                potential = DoubleWell(a=a_c, b=b_c, c=c_c, unit_system=p.unit_system)
                model_params = {"a": a_c, "b": b_c, "c": c_c, "mass": p.mass, "hbar": p.hbar}

            opt = OptimizationEngine(
                OptimizationConfig(
                    accuracy_order=n.accuracy_order,
                    enable_cache=False,
                    monitor_performance=False,
                    run_stability_check=True
                )
            )
            res = opt.solve_system(
                grid, potential, num_eigenvalues=n.num_eigenvalues,
                mass=p.mass, hbar=p.hbar, unit_system=p.unit_system
            )
            out["scalar_outputs"] = {
                "energies": [float(e) for e in res.energies],
                "ground_energy": float(res.energies[0]),
                "expectation_x": [float(wf.expectation_x) for wf in res.wavefunctions]
            }
            out["array_outputs"] = {
                "x": grid.grid.copy(),
                "energies": np.asarray(res.energies, dtype=np.float64),
                "wavefunctions": np.vstack([wf.psi for wf in res.wavefunctions]),
                "probability_densities": np.vstack([wf.probability_density for wf in res.wavefunctions])
            }
            out["solver_info"] = {"engine": "OptimizationEngine", "accuracy_order": n.accuracy_order}
            out["raw_objects"] = {
                "grid": grid,
                "potential": potential,
                "wavefunctions": res.wavefunctions,
                "energies": res.energies,
                "model_params": model_params
            }
            return out

        if model == "quantum_tunneling":
            height = float(p.potential_params.get("height", 5.0))
            width = float(p.potential_params.get("width", 1.0))
            center = float(p.potential_params.get("center", 0.0))
            barrier = BarrierPotential(height=height, width=width, center=center, unit_system=p.unit_system)
            s_cfg = ScatteringConfig(mass=p.mass, hbar=p.hbar)
            sc_state = ScatteringEngine(s_cfg).solve_scattering(barrier, energy=p.initial_energy)

            e_scan = np.linspace(0.25, max(2.2 * height, p.initial_energy + 2.0), 40)
            res_rep = ResonanceAnalyzer(s_cfg).analyze_spectrum(barrier, energies=e_scan)

            out["scalar_outputs"] = {
                "incident_energy": float(p.initial_energy),
                "transmission": float(sc_state.transmission),
                "reflection": float(sc_state.reflection),
                "conservation_error": float(abs(sc_state.transmission + sc_state.reflection - 1.0)),
                "num_resonances_detected": len(res_rep.resonances)
            }
            out["array_outputs"] = {
                "x": sc_state.x.copy(),
                "psi": sc_state.psi.copy(),
                "probability_density": sc_state.probability_density.copy(),
                "scan_energies": res_rep.energies.copy(),
                "scan_transmissions": res_rep.transmissions.copy(),
                "scan_reflections": res_rep.reflections.copy()
            }
            out["solver_info"] = {"engine": "ScatteringEngine", "method": "TransferMatrix"}
            out["raw_objects"] = {
                "barrier": barrier,
                "scattering_state": sc_state,
                "resonance_report": res_rep,
                "barrier_params": {"height": height, "width": width, "center": center}
            }
            return out

        if model in ("gaussian_wavepacket_propagation", "wavepacket_scattering", "quantum_state_evolution"):
            grid = self._build_grid(config)
            if model == "gaussian_wavepacket_propagation":
                potential = FreeParticle(unit_system=p.unit_system)
            elif model == "wavepacket_scattering":
                height = float(p.potential_params.get("height", 3.0))
                width = float(p.potential_params.get("width", 1.0))
                center = float(p.potential_params.get("center", 1.0))
                potential = BarrierPotential(height=height, width=width, center=center, unit_system=p.unit_system)
            else:
                potential = HarmonicOscillator(mass=p.mass, omega=p.omega, unit_system=p.unit_system)

            init_sigma: Optional[float] = None
            if p.initial_state_type == "coherent":
                alpha = complex(
                    float(p.initial_state_params.get("alpha_real", 1.2)),
                    float(p.initial_state_params.get("alpha_imag", 0.0))
                )
                init_wf = CoherentStateGenerator.generate(
                    grid, alpha=alpha, mass=p.mass, omega=p.omega, hbar=p.hbar
                )
            else:
                x0 = float(p.initial_state_params.get("x0", -2.5))
                sigma = float(p.initial_state_params.get("sigma", 0.8))
                k0 = float(p.initial_state_params.get("k0", 2.0))
                init_sigma = sigma
                init_wf = GaussianWavepacketGenerator.generate(
                    grid, x0=x0, sigma=sigma, k0=k0, mass=p.mass, hbar=p.hbar
                )

            analyzer = WavepacketDynamicsAnalyzer(mass=p.mass, hbar=p.hbar, accuracy_order=n.accuracy_order)
            dyn = analyzer.simulate(
                grid=grid,
                potential=potential,
                initial_state=init_wf,
                t_end=n.t_end,
                dt=n.dt,
                t_start=n.t_start,
                method=_INTEGRATOR_MAP[n.integration_algorithm],
                save_every=n.save_every,
                initial_gaussian_sigma=(init_sigma if model == "gaussian_wavepacket_propagation" else None)
            )
            out["scalar_outputs"] = {
                "initial_expectation_x": float(dyn.expectation_x[0]),
                "final_expectation_x": float(dyn.expectation_x[-1]),
                "initial_width": float(dyn.spatial_widths[0]),
                "final_width": float(dyn.spatial_widths[-1]),
                "final_norm": float(dyn.norms[-1]),
                "max_norm_deviation": float(np.max(np.abs(dyn.norms - 1.0))),
                "initial_energy": float(dyn.total_energy[0]),
                "final_energy": float(dyn.total_energy[-1])
            }
            if model == "wavepacket_scattering":
                center_b = float(p.potential_params.get("center", 1.0))
                final_dens = dyn.probability_densities[-1]
                right_mask = grid.grid > center_b
                t_est = float(np.trapezoid(final_dens[right_mask], grid.grid[right_mask])) if np.sum(right_mask) >= 2 else 0.0
                out["scalar_outputs"]["transmitted_probability"] = t_est
                out["scalar_outputs"]["reflected_probability"] = float(max(0.0, 1.0 - t_est))

            out["array_outputs"] = {
                "x": grid.grid.copy(),
                "times": dyn.times.copy(),
                "expectation_x": dyn.expectation_x.copy(),
                "spatial_widths": dyn.spatial_widths.copy(),
                "norms": dyn.norms.copy(),
                "total_energy": dyn.total_energy.copy(),
                "final_density": dyn.probability_densities[-1].copy()
            }
            out["solver_info"] = {"engine": "WavepacketDynamicsAnalyzer", "integrator": n.integration_algorithm}
            out["raw_objects"] = {
                "grid": grid,
                "potential": potential,
                "dynamics": dyn,
                "solve_result": dyn.solver_result,
                "init_sigma": init_sigma
            }
            return out

        if model == "coupled_quantum_channel":
            grid = self._build_grid(config)
            width = float(p.x_max - p.x_min)
            center = float(0.5 * (p.x_min + p.x_max))
            well = InfiniteSquareWell(width=width, center=center, unit_system=p.unit_system)
            channels = [well for _ in range(p.num_channels)]
            couplings = {(i, i + 1): p.coupling_strength for i in range(p.num_channels - 1)} if p.coupling_strength != 0.0 else None

            c_sys = CoupledQuantumSystem.from_channels(
                grid, channels, couplings=couplings, mass=p.mass, hbar=p.hbar, unit_system=p.unit_system
            )
            c_res = c_sys.solve_eigenstates(num_eigenvalues=n.num_eigenvalues, accuracy_order=n.accuracy_order)

            # Initialize localized state in channel 0 for coherent population transfer
            psi_0 = np.sin(math.pi * (grid.grid - p.x_min) / width)
            comps = np.zeros((p.num_channels, grid.points), dtype=np.complex128)
            comps[0, :] = psi_0
            init_mc = MultiComponentWavefunction(grid.grid, comps, energy=float(c_res.energies[0]))
            evo_res = c_sys.evolve(
                init_mc, t_end=n.t_end, dt=n.dt, t_start=n.t_start,
                method="crank_nicolson", save_every=n.save_every
            )

            out["scalar_outputs"] = {
                "energies": [float(e) for e in c_res.energies],
                "ground_energy": float(c_res.energies[0]),
                "coupling_strength": float(p.coupling_strength),
                "final_channel_populations": [float(v) for v in evo_res.final_state.channel_populations],
                "max_norm_deviation": float(evo_res.max_norm_deviation)
            }
            out["array_outputs"] = {
                "x": grid.grid.copy(),
                "energies": c_res.energies.copy(),
                "times": evo_res.times.copy(),
                "populations_over_time": evo_res.channel_trajectory.populations_over_time.copy()
            }
            out["solver_info"] = {"engine": "CoupledQuantumSystem", "num_channels": p.num_channels}
            out["raw_objects"] = {
                "coupled_system": c_sys,
                "solver_result": c_res,
                "evolution_result": evo_res
            }
            return out

        if model == "quantum_perturbation":
            grid = self._build_grid(config)
            ho = HarmonicOscillator(mass=p.mass, omega=p.omega, unit_system=p.unit_system)
            h_prime = MonomialPotential(power=p.perturbation_power, coeff=1.0, unit_system=p.unit_system)
            n_basis = max(n.num_eigenvalues, 8)
            p_sys = PerturbationSystem.from_single_channel(
                grid, ho, h_prime, lambda_strength=p.perturbation_strength,
                num_unperturbed_states=n_basis, mass=p.mass, hbar=p.hbar, accuracy_order=n.accuracy_order
            )
            n_target = min(3, n_basis)
            nd_res = p_sys.solve_non_degenerate(target_states=list(range(n_target)), order=2)
            exact_e = p_sys.solve_exact_numerical(num_states=n_target)

            e1_tot = [float(r.unperturbed_energy + r.lambda_strength * r.first_order_correction) for r in nd_res]
            e2_tot = [float(r.total_approximate_energy) for r in nd_res]
            out["scalar_outputs"] = {
                "unperturbed_energies": [float(r.unperturbed_energy) for r in nd_res],
                "first_order_energies": e1_tot,
                "second_order_energies": e2_tot,
                "exact_numerical_energies": [float(e) for e in exact_e],
                "energies": e2_tot,
                "max_second_order_error": float(np.max(np.abs(np.asarray(e2_tot) - exact_e)))
            }
            out["array_outputs"] = {
                "second_order_energies": np.asarray(e2_tot, dtype=np.float64),
                "exact_numerical_energies": np.asarray(exact_e, dtype=np.float64)
            }
            out["solver_info"] = {"engine": "PerturbationSystem", "order": 2, "basis_size": n_basis}
            out["raw_objects"] = {
                "perturbation_system": p_sys,
                "nd_results": nd_res,
                "exact_energies": exact_e
            }
            return out

        if model == "variational_ground_state":
            grid = self._build_grid(config)
            ho = HarmonicOscillator(mass=p.mass, omega=p.omega, unit_system=p.unit_system)
            pot = ho + MonomialPotential(power=4, coeff=p.perturbation_strength, unit_system=p.unit_system) if p.perturbation_strength > 0 else ho
            v_solver = VariationalSolver(grid, pot, mass=p.mass, hbar=p.hbar, unit_system=p.unit_system, accuracy_order=n.accuracy_order)

            def _gaussian_trial(x_arr: np.ndarray, params: np.ndarray) -> np.ndarray:
                a = params[0]
                return np.zeros_like(x_arr) if a <= 0.02 else np.exp(-a * (x_arr ** 2))

            v_res = v_solver.optimize(_gaussian_trial, initial_params=[0.8], method="Nelder-Mead", compare_with_numerical=True)
            out["scalar_outputs"] = {
                "optimal_energy": float(v_res.optimal_energy),
                "optimal_parameters": [float(x) for x in v_res.optimal_parameters],
                "reference_ground_energy": v_res.reference_ground_energy,
                "energy_error_vs_reference": v_res.energy_error_vs_reference,
                "upper_bound_verified": v_res.upper_bound_verified,
                "energies": [float(v_res.optimal_energy)]
            }
            out["array_outputs"] = {
                "x": grid.grid.copy(),
                "optimal_psi": v_res.optimal_wavefunction.psi.copy()
            }
            out["solver_info"] = {"engine": "VariationalSolver", "optimizer": v_res.optimizer_method}
            out["raw_objects"] = {"variational_result": v_res}
            return out

        if model == "density_matrix":
            probs = p.ensemble_probabilities if len(p.ensemble_probabilities) == 2 else [0.75, 0.25]
            rho = DensityMatrix.from_ensemble([[1.0, 0.0], [0.0, 1.0]], probs)
            gamma = float(p.potential_params.get("damping_gamma", 0.2))
            chan = QuantumChannel.amplitude_damping(gamma)
            qi_rep = QuantumInformationEngine(log_base=2.0).analyze_state(rho, channel=chan)

            out["scalar_outputs"] = {
                "purity": qi_rep.purity,
                "von_neumann_entropy": qi_rep.von_neumann_entropy,
                "linear_entropy": qi_rep.linear_entropy,
                "l1_coherence": qi_rep.coherence_info["l1_norm_coherence"],
                "channel_output_purity": qi_rep.channel_info["output_purity"] if qi_rep.channel_info else None
            }
            out["array_outputs"] = {"density_matrix": rho.matrix.copy()}
            out["solver_info"] = {"engine": "QuantumInformationEngine", "channel": chan.name}
            out["raw_objects"] = {"rho": rho, "channel": chan, "qi_report": qi_rep}
            return out

        if model == "quantum_entanglement":
            bell = EntanglementAnalyzer.bell_state(p.bell_state_label)  # type: ignore[arg-type]
            ent_rep = EntanglementAnalyzer.analyze_bipartite(bell, dim_a=2, dim_b=2, base=2.0)
            out["scalar_outputs"] = {
                "bell_state": p.bell_state_label,
                "is_entangled": ent_rep.is_entangled,
                "schmidt_rank": ent_rep.schmidt.schmidt_rank if ent_rep.schmidt else None,
                "entanglement_entropy": ent_rep.entanglement_entropy,
                "subsystem_a_entropy": ent_rep.subsystem_a_entropy
            }
            out["array_outputs"] = {
                "density_matrix": bell.density_matrix.matrix.copy(),
                "reduced_rho_a": ent_rep.reduced_rho_a.matrix.copy(),
                "schmidt_coefficients": (
                    ent_rep.schmidt.schmidt_coefficients.copy() if ent_rep.schmidt is not None else np.array([])
                )
            }
            out["solver_info"] = {"engine": "EntanglementAnalyzer", "decomposition": "SchmidtSVD"}
            out["raw_objects"] = {"rho": bell.density_matrix, "entanglement_report": ent_rep}
            return out

        if model == "thermal_quantum_system":
            grid = self._build_grid(config)
            ho = HarmonicOscillator(mass=p.mass, omega=p.omega, unit_system=p.unit_system)
            t_sys = ThermalQuantumSystem.from_single_channel(
                grid, ho, num_eigenvalues=n.num_eigenvalues, mass=p.mass, hbar=p.hbar, accuracy_order=n.accuracy_order
            )
            tdm = t_sys.thermal_density_matrix(p.temperature)
            val_rep = ThermalValidationEngine().validate_system(t_sys, temperature=p.temperature)
            qho_ref = QuantumOscillatorThermalModel(omega=p.omega, hbar=p.hbar, unit_system=p.unit_system).analytical_properties(p.temperature)

            out["scalar_outputs"] = {
                "temperature": float(p.temperature),
                "beta": float(val_rep.beta),
                "partition_function": float(val_rep.partition_function),
                "log_partition_function": float(val_rep.log_partition_function),
                "internal_energy": float(val_rep.internal_energy),
                "helmholtz_free_energy": float(val_rep.helmholtz_free_energy),
                "thermal_entropy": float(val_rep.thermal_entropy),
                "heat_capacity": float(val_rep.heat_capacity),
                "ground_state_population": float(val_rep.ground_state_population),
                "energies": [float(e) for e in t_sys.energies[:5]]
            }
            out["array_outputs"] = {
                "energies": t_sys.energies.copy(),
                "thermal_populations": np.asarray(val_rep.thermal_populations, dtype=np.float64)
            }
            out["solver_info"] = {"engine": "ThermalQuantumSystem", "ensemble": "canonical"}
            out["raw_objects"] = {
                "thermal_system": t_sys,
                "thermal_density": tdm,
                "thermal_validation": val_rep,
                "analytical_reference": qho_ref
            }
            return out

        raise ValueError(f"Unsupported model_name '{model}'.")

    def _run_verification(
        self,
        config: ExperimentConfiguration,
        exec_data: Dict[str, Any]
    ) -> Tuple[VerificationStatus, Any]:
        """Integrates Milestone 21 ScientificVerificationEngine for every experiment model."""
        verifier = ScientificVerificationEngine(profile=config.numerical.verification_profile)
        raw = exec_data["raw_objects"]
        model = config.model_name

        if model in ("infinite_square_well", "harmonic_oscillator", "finite_potential_well", "double_well_potential"):
            name_map = {"finite_potential_well": "finite_square_well"}
            rep = verifier.verify_bound_states(
                model_name=name_map.get(model, model),
                grid=raw["grid"],
                potential=raw["potential"],
                energies=raw["energies"],
                wavefunctions=raw["wavefunctions"],
                model_params=raw["model_params"],
                accuracy_order=config.numerical.accuracy_order
            )
            return rep.status, rep

        if model == "quantum_tunneling":
            bp = raw["barrier_params"]
            ref_rec = ReferenceSolutionManager().tunneling_barrier(
                energy=config.physical.initial_energy,
                barrier_height=bp["height"],
                barrier_width=bp["width"],
                mass=config.physical.mass,
                hbar=config.physical.hbar
            )
            sc = raw["scattering_state"]
            t_err = abs(sc.transmission - ref_rec.reference_data["transmission"])
            cons_err = abs(sc.transmission + sc.reflection - 1.0)
            passed = (t_err <= verifier.tolerances.energy_abs_tol) and (cons_err <= verifier.tolerances.probability_conservation_tol)
            status = VerificationStatus.VERIFIED if passed else VerificationStatus.FAILED
            return status, None

        if model in ("gaussian_wavepacket_propagation", "wavepacket_scattering", "quantum_state_evolution"):
            ref_psi = None
            if model == "gaussian_wavepacket_propagation" and raw.get("init_sigma") is not None:
                p = config.physical
                ref_rec = ReferenceSolutionManager().gaussian_wavepacket(
                    x=raw["grid"].grid,
                    t=config.numerical.t_end - config.numerical.t_start,
                    x0=float(p.initial_state_params.get("x0", -2.5)),
                    sigma=float(raw["init_sigma"]),
                    k0=float(p.initial_state_params.get("k0", 2.0)),
                    mass=p.mass,
                    hbar=p.hbar
                )
                ref_psi = ref_rec.reference_data["psi"]
            rep = verifier.verify_time_evolution(
                model_name=model,
                solve_result=raw["solve_result"],
                is_time_dependent_hamiltonian=False,
                reference_final_psi=ref_psi
            )
            return rep.status, rep

        if model == "coupled_quantum_channel":
            rep = verifier.verify_coupled_system(
                raw["coupled_system"].hamiltonian,
                raw["solver_result"],
                raw["evolution_result"]
            )
            return rep.status, rep

        if model == "quantum_perturbation":
            rep = verifier.verify_perturbation(
                model_name=model,
                nd_results=raw["nd_results"],
                exact_numerical_energies=raw["exact_energies"]
            )
            return rep.status, rep

        if model == "variational_ground_state":
            rep = verifier.verify_perturbation(
                model_name=model,
                nd_results=[],
                variational_result=raw["variational_result"]
            )
            return rep.status, rep

        if model == "density_matrix":
            rep = verifier.verify_quantum_info(raw["rho"], channel=raw["channel"])
            return rep.status, rep

        if model == "quantum_entanglement":
            rep = verifier.verify_quantum_info(raw["rho"], bipartite_dims=(2, 2))
            return rep.status, rep

        if model == "thermal_quantum_system":
            rep = verifier.verify_thermodynamics(
                model_name="thermal_qho",
                energies=raw["thermal_system"].energies,
                temperature=config.physical.temperature,
                thermal_density=raw["thermal_density"],
                reference_properties=raw["analytical_reference"],
                unit_system=config.physical.unit_system
            )
            return rep.status, rep

        return VerificationStatus.INSUFFICIENT_REFERENCE_DATA, None

    def _run_visualization(
        self,
        config: ExperimentConfiguration,
        exec_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Optional Milestone 20 visualization generation."""
        if not config.numerical.generate_visualizations:
            return {}

        viz = VisualizationEngine(PlotConfiguration(backend=config.numerical.visualization_backend))
        raw = exec_data["raw_objects"]
        model = config.model_name
        artifacts: Dict[str, Any] = {}

        if model in ("infinite_square_well", "harmonic_oscillator", "finite_potential_well", "double_well_potential"):
            fig, pdata = viz.eigenstates.plot_eigenstates_on_potential(
                raw["grid"], raw["potential"], raw["wavefunctions"], backend=config.numerical.visualization_backend
            )
            artifacts["primary_figure"] = fig
            artifacts["primary_plot_data"] = pdata
        elif model == "quantum_tunneling":
            fig, pdata = viz.scattering.plot_transmission_reflection(
                raw["resonance_report"], backend=config.numerical.visualization_backend
            )
            artifacts["primary_figure"] = fig
            artifacts["primary_plot_data"] = pdata
        elif model == "coupled_quantum_channel":
            fig, pdata = viz.coupled.plot_population_dynamics(
                raw["evolution_result"], backend=config.numerical.visualization_backend
            )
            artifacts["primary_figure"] = fig
            artifacts["primary_plot_data"] = pdata
        elif model == "quantum_perturbation":
            fig, pdata = viz.perturbation.plot_energy_corrections(
                raw["nd_results"], exact_numerical_energies=raw["exact_energies"],
                backend=config.numerical.visualization_backend
            )
            artifacts["primary_figure"] = fig
            artifacts["primary_plot_data"] = pdata
        elif model in ("density_matrix", "quantum_entanglement"):
            fig, pdata = viz.quantum_info.plot_density_matrix_heatmap(
                raw["rho"], backend=config.numerical.visualization_backend
            )
            artifacts["primary_figure"] = fig
            artifacts["primary_plot_data"] = pdata

        return artifacts

    def execute(
        self,
        experiment: QuantumExperiment,
        cancel_event: Optional[threading.Event] = None,
        progress_callback: Optional[Callable[[WorkflowStage, float], None]] = None
    ) -> ExperimentResult:
        """Executes the full 9-stage experiment pipeline synchronously with cancellation & monitoring."""
        assert experiment.experiment_id is not None
        cancel = cancel_event if cancel_event is not None else threading.Event()
        started_utc = datetime.now(timezone.utc).isoformat()
        experiment.status = ExecutionStatus.RUNNING

        pipeline = WorkflowPipeline(experiment.experiment_id)
        cfg = experiment.configuration
        resource_est = self.resources.estimate_experiment(cfg)

        self.resources.start_monitoring()

        def _stage_configuration(ctx: Dict[str, Any]) -> None:
            ctx["config"] = cfg.copy()

        def _stage_validation(ctx: Dict[str, Any]) -> None:
            ctx["config"].assert_valid()
            if not resource_est.within_limits:
                raise MemoryError(
                    "Experiment exceeds configured resource limits: " + " | ".join(resource_est.limit_violations)
                )

        def _stage_initialization(ctx: Dict[str, Any]) -> None:
            ctx["fingerprint"] = self._config_fingerprint(ctx["config"])
            ctx["reproducibility"] = ReproducibilityEngine.capture_metadata(
                model_name=cfg.model_name,
                solver_config=cfg.to_dict()["numerical"],
                model_parameters=cfg.to_dict()["physical"],
                physical_constants={"mass": cfg.physical.mass, "hbar": cfg.physical.hbar, "unit_system": cfg.physical.unit_system},
                grid_params={"x_min": cfg.physical.x_min, "x_max": cfg.physical.x_max, "points": cfg.numerical.grid_points},
                time_step_params={"t_start": cfg.numerical.t_start, "t_end": cfg.numerical.t_end, "dt": cfg.numerical.dt},
                numerical_precision=cfg.numerical.precision,
                algorithm_selection=cfg.numerical.integration_algorithm,
                solver_tolerances={"solver_tolerance": cfg.numerical.solver_tolerance, "verification_profile": cfg.numerical.verification_profile},
                random_seed=cfg.numerical.random_seed
            )

        def _stage_execution(ctx: Dict[str, Any]) -> None:
            fp = ctx["fingerprint"]
            if self.enable_cache and fp in self._cache:
                self._cache.move_to_end(fp)
                self.cache_hits += 1
                ctx["exec_data"] = self._cache[fp]
                pipeline.monitor.log("Reused cached simulation output for identical configuration.")
                return
            self.cache_misses += 1
            exec_data = self._run_model_computation(ctx["config"], cancel)
            ctx["exec_data"] = exec_data
            if self.enable_cache:
                self._cache[fp] = exec_data
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)

        def _stage_analysis(ctx: Dict[str, Any]) -> None:
            ctx["analysis"] = ExperimentAnalysisEngine.analyze(ctx["config"], ctx["exec_data"])

        def _stage_verification(ctx: Dict[str, Any]) -> None:
            v_status, v_report = self._run_verification(ctx["config"], ctx["exec_data"])
            ctx["verification_status"] = v_status
            ctx["verification_report"] = v_report

        def _stage_visualization(ctx: Dict[str, Any]) -> None:
            ctx["visualizations"] = self._run_visualization(ctx["config"], ctx["exec_data"])

        def _stage_reporting(ctx: Dict[str, Any]) -> None:
            ctx["report_ready"] = True

        def _stage_completion(ctx: Dict[str, Any]) -> None:
            ctx["completed"] = True

        handlers = {
            WorkflowStage.CONFIGURATION: _stage_configuration,
            WorkflowStage.VALIDATION: _stage_validation,
            WorkflowStage.INITIALIZATION: _stage_initialization,
            WorkflowStage.EXECUTION: _stage_execution,
            WorkflowStage.ANALYSIS: _stage_analysis,
            WorkflowStage.VERIFICATION: _stage_verification,
            WorkflowStage.VISUALIZATION: _stage_visualization,
            WorkflowStage.REPORTING: _stage_reporting,
            WorkflowStage.COMPLETION: _stage_completion
        }

        for st, fn in handlers.items():
            def _wrapped(ctx: Dict[str, Any], _st=st, _fn=fn) -> None:
                _fn(ctx)
                if progress_callback is not None:
                    progress_callback(_st, pipeline.monitor.progress_fraction)
            pipeline.register_handler(st, _wrapped)

        ok = pipeline.run(cancel_check=cancel.is_set)
        exec_data = pipeline.context.get("exec_data", {})
        array_out = exec_data.get("array_outputs", {})
        out_bytes = sum(int(arr.nbytes) for arr in array_out.values() if isinstance(arr, np.ndarray))
        usage = self.resources.stop_monitoring(cfg, output_bytes=out_bytes)
        finished_utc = datetime.now(timezone.utc).isoformat()

        if cancel.is_set():
            final_status = ExecutionStatus.CANCELLED
            err_msg: Optional[str] = "Experiment execution cancelled."
        elif ok:
            final_status = ExecutionStatus.COMPLETED
            err_msg = None
        else:
            final_status = ExecutionStatus.FAILED
            failed_list = pipeline.monitor.failed_stages
            err_msg = (
                pipeline.monitor.records[failed_list[0]].error_message
                if failed_list
                else "Experiment execution failed."
            )

        experiment.status = final_status
        return ExperimentResult(
            experiment_id=experiment.experiment_id,
            configuration=cfg.copy(),
            execution_status=final_status,
            started_at_utc=started_utc,
            finished_at_utc=finished_utc,
            scalar_outputs=exec_data.get("scalar_outputs", {}),
            array_outputs=array_out,
            analysis_summary=pipeline.context.get("analysis", {}),
            verification_status=pipeline.context.get(
                "verification_status",
                VerificationStatus.FAILED if final_status == ExecutionStatus.FAILED else VerificationStatus.INSUFFICIENT_REFERENCE_DATA
            ),
            verification_report=pipeline.context.get("verification_report"),
            reproducibility_metadata=pipeline.context.get("reproducibility"),
            resource_estimate=resource_est,
            resource_usage=usage,
            workflow_stages=pipeline.monitor.summary(),
            execution_logs=list(pipeline.monitor.logs),
            visualization_artifacts=pipeline.context.get("visualizations", {}),
            error_message=err_msg,
            solver_info=exec_data.get("solver_info", {}),
            raw_objects=exec_data.get("raw_objects", {})
        )


class ExperimentScheduler:
    """
    Controlled CPU thread-pool scheduler supporting asynchronous submission,
    status tracking, and cancellation without uncontrolled thread spawning.
    """

    def __init__(
        self,
        executor: Optional[ExperimentExecutor] = None,
        max_workers: int = 2
    ):
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1.")
        self.executor = executor if executor is not None else ExperimentExecutor()
        self.max_workers = int(max_workers)
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers)
        self._futures: Dict[str, Future] = {}
        self._cancel_events: Dict[str, threading.Event] = {}

    def submit(self, experiment: QuantumExperiment) -> Future:
        assert experiment.experiment_id is not None
        experiment.status = ExecutionStatus.QUEUED
        ev = threading.Event()
        self._cancel_events[experiment.experiment_id] = ev
        fut = self._pool.submit(self.executor.execute, experiment, ev)
        self._futures[experiment.experiment_id] = fut
        return fut

    def cancel(self, experiment_id: str) -> bool:
        ev = self._cancel_events.get(experiment_id)
        if ev is not None:
            ev.set()
        fut = self._futures.get(experiment_id)
        if fut is not None:
            return fut.cancel() or (ev is not None)
        return False

    def wait(self, experiment_id: str, timeout: Optional[float] = None) -> ExperimentResult:
        if experiment_id not in self._futures:
            raise KeyError(f"Experiment '{experiment_id}' was not submitted to this scheduler.")
        return self._futures[experiment_id].result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)


class SimulationController:
    """High-level laboratory controller coordinating Registry, Executor, and Scheduler."""

    def __init__(
        self,
        registry: Optional[ExperimentRegistry] = None,
        resource_limits: Optional[ResourceLimits] = None,
        max_workers: int = 2
    ):
        self.registry = registry if registry is not None else ExperimentRegistry()
        self.resource_manager = ComputationalResourceManager(limits=resource_limits)
        self.executor = ExperimentExecutor(resource_manager=self.resource_manager)
        self.scheduler = ExperimentScheduler(executor=self.executor, max_workers=max_workers)

    def run(
        self,
        experiment: QuantumExperiment,
        cancel_event: Optional[threading.Event] = None
    ) -> ExperimentResult:
        assert experiment.experiment_id is not None
        if experiment.experiment_id not in self.registry.list_ids():
            self.registry.register(experiment)
        res = self.executor.execute(experiment, cancel_event=cancel_event)
        self.registry.store_result(res)
        return res

    def run_async(self, experiment: QuantumExperiment) -> Future:
        assert experiment.experiment_id is not None
        if experiment.experiment_id not in self.registry.list_ids():
            self.registry.register(experiment)
        fut = self.scheduler.submit(experiment)
        fut.add_done_callback(
            lambda f: self.registry.store_result(f.result()) if (not f.cancelled() and f.exception() is None) else None
        )
        return fut

    def cancel(self, experiment_id: str) -> bool:
        return self.scheduler.cancel(experiment_id)

    def close(self) -> None:
        self.scheduler.shutdown(wait=True)
