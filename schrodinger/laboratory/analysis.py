from copy import deepcopy
from dataclasses import dataclass, field, asdict
import itertools
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from schrodinger.reliability.error_estimation import ErrorEstimationEngine
from .configuration import ExperimentConfiguration
from .models import ExecutionStatus, QuantumExperiment, ExperimentResult
from .resources import ComputationalResourceManager, ResourceEstimate


class ExperimentAnalysisEngine:
    """
    Derives model-specific physical summary statistics directly from simulation
    outputs without hardcoding scientific conclusions.
    """

    @staticmethod
    def analyze(config: ExperimentConfiguration, exec_data: Dict[str, Any]) -> Dict[str, Any]:
        scalars = exec_data.get("scalar_outputs", {})
        arrays = exec_data.get("array_outputs", {})
        model = config.model_name
        summary: Dict[str, Any] = {"model_name": model}

        if "energies" in scalars and len(scalars["energies"]) > 0:
            e_arr = np.asarray(scalars["energies"], dtype=np.float64)
            spacings = np.diff(e_arr) if e_arr.size > 1 else np.array([], dtype=np.float64)
            summary["energy_spectrum"] = {
                "num_levels": int(e_arr.size),
                "ground_energy": float(e_arr[0]),
                "highest_energy": float(e_arr[-1]),
                "level_spacings": [float(s) for s in spacings],
                "mean_level_spacing": float(np.mean(spacings)) if spacings.size > 0 else 0.0,
                "spacing_std": float(np.std(spacings)) if spacings.size > 0 else 0.0
            }

        if "probability_densities" in arrays and "x" in arrays:
            x = arrays["x"]
            dens0 = arrays["probability_densities"][0]
            peak_idx = int(np.argmax(dens0))
            summary["probability_distribution"] = {
                "ground_peak_position": float(x[peak_idx]),
                "ground_peak_density": float(dens0[peak_idx])
            }

        if model in ("gaussian_wavepacket_propagation", "wavepacket_scattering", "quantum_state_evolution"):
            w0 = float(scalars.get("initial_width", 1.0))
            wf = float(scalars.get("final_width", 1.0))
            summary["time_evolution"] = {
                "net_displacement_x": float(scalars.get("final_expectation_x", 0.0) - scalars.get("initial_expectation_x", 0.0)),
                "spreading_ratio": float(wf / w0) if w0 > 0 else 1.0,
                "energy_change": float(scalars.get("final_energy", 0.0) - scalars.get("initial_energy", 0.0)),
                "max_norm_deviation": float(scalars.get("max_norm_deviation", 0.0))
            }

        if model == "quantum_tunneling":
            summary["scattering"] = {
                "transmission": float(scalars.get("transmission", 0.0)),
                "reflection": float(scalars.get("reflection", 0.0)),
                "conservation_error": float(scalars.get("conservation_error", 0.0))
            }

        if model == "coupled_quantum_channel" and "populations_over_time" in arrays:
            pops = arrays["populations_over_time"]
            summary["coupled_channels"] = {
                "initial_populations": [float(v) for v in pops[0]],
                "final_populations": [float(v) for v in pops[-1]],
                "max_population_transfer_ch0": float(np.max(np.abs(pops[:, 0] - pops[0, 0])))
            }

        if model == "quantum_perturbation":
            e0 = np.asarray(scalars.get("unperturbed_energies", []), dtype=np.float64)
            e1 = np.asarray(scalars.get("first_order_energies", []), dtype=np.float64)
            e2 = np.asarray(scalars.get("second_order_energies", []), dtype=np.float64)
            ex = np.asarray(scalars.get("exact_numerical_energies", []), dtype=np.float64)
            if e1.size > 0 and ex.size == e1.size:
                err1 = float(np.max(np.abs(e1 - ex)))
                err2 = float(np.max(np.abs(e2 - ex)))
                summary["perturbation"] = {
                    "max_first_order_error": err1,
                    "max_second_order_error": err2,
                    "second_order_improves": bool(err2 <= err1 + 1e-14),
                    "total_ground_shift": float(e2[0] - e0[0])
                }

        if model in ("density_matrix", "quantum_entanglement"):
            summary["quantum_information"] = {
                k: v for k, v in scalars.items()
            }

        if model == "thermal_quantum_system":
            summary["thermodynamics"] = {
                "temperature": scalars.get("temperature"),
                "internal_energy": scalars.get("internal_energy"),
                "thermal_entropy": scalars.get("thermal_entropy"),
                "heat_capacity": scalars.get("heat_capacity"),
                "ground_state_population": scalars.get("ground_state_population")
            }

        return summary


@dataclass
class ParameterSweepSpec:
    """
    Defines a 1D parameter sweep axis targeting a dotted configuration path such as:
      - 'physical.omega'
      - 'physical.mass'
      - 'physical.temperature'
      - 'physical.coupling_strength'
      - 'physical.perturbation_strength'
      - 'physical.potential_params.width'
      - 'numerical.grid_points'
    """
    parameter_path: str
    scale: Literal["linear", "log", "custom"] = "linear"
    start: Optional[float] = None
    stop: Optional[float] = None
    num_points: int = 5
    values: Optional[Sequence[Any]] = None

    def generate_values(self) -> List[Any]:
        if self.scale == "custom":
            if not self.values:
                raise ValueError(f"Custom sweep for '{self.parameter_path}' requires non-empty `values`.")
            return list(self.values)
        if self.start is None or self.stop is None:
            raise ValueError(f"Sweep '{self.parameter_path}' requires both `start` and `stop`.")
        if self.num_points < 2:
            raise ValueError("num_points must be >= 2 for linear/log sweeps.")
        if self.scale == "linear":
            return [float(v) for v in np.linspace(self.start, self.stop, self.num_points)]
        if self.scale == "log":
            if self.start <= 0.0 or self.stop <= 0.0:
                raise ValueError(f"Log sweep for '{self.parameter_path}' requires strictly positive start and stop.")
            return [float(v) for v in np.geomspace(self.start, self.stop, self.num_points)]
        raise ValueError(f"Unsupported sweep scale '{self.scale}'.")


@dataclass
class ParameterSweepResult:
    """Aggregated results, failure tracking, and cost estimate of a parameter sweep."""
    parameter_paths: List[str]
    combinations: List[Dict[str, Any]]
    results: List[ExperimentResult]
    successful_results: List[ExperimentResult]
    failed_indices: List[int]
    failed_configurations: List[Dict[str, Any]]
    resource_estimate: ResourceEstimate
    total_runs: int
    success_count: int
    failure_count: int

    def extract_series(self, scalar_key: str) -> Tuple[List[Dict[str, Any]], List[Any]]:
        """Extracts aligned (parameter_combo, scalar_output_value) pairs for successful runs."""
        params_out: List[Dict[str, Any]] = []
        vals_out: List[Any] = []
        for combo, res in zip(self.combinations, self.results):
            if res.succeeded and scalar_key in res.scalar_outputs:
                params_out.append(combo)
                vals_out.append(res.scalar_outputs[scalar_key])
        return params_out, vals_out


class ParameterSweepEngine:
    """
    Executes single- or multi-parameter Cartesian sweeps over ExperimentConfigurations,
    tracking failures safely, estimating resource cost, and reusing executor caches.
    """

    def __init__(self, executor=None):
        from .executor import ExperimentExecutor
        self.executor = executor if executor is not None else ExperimentExecutor(enable_cache=True)

    @staticmethod
    def apply_parameter_path(config: ExperimentConfiguration, path: str, value: Any) -> None:
        """Applies a dotted path like 'physical.potential_params.width' to a configuration copy."""
        parts = path.split(".")
        if len(parts) < 2 or parts[0] not in ("physical", "numerical"):
            raise ValueError(
                f"Parameter path '{path}' must start with 'physical.' or 'numerical.'."
            )
        target: Any = getattr(config, parts[0])
        for key in parts[1:-1]:
            if isinstance(target, dict):
                target = target.setdefault(key, {})
            elif hasattr(target, key):
                target = getattr(target, key)
            else:
                raise KeyError(f"Invalid intermediate path segment '{key}' in '{path}'.")

        leaf = parts[-1]
        if isinstance(target, dict):
            target[leaf] = value
        elif hasattr(target, leaf):
            curr = getattr(target, leaf)
            if isinstance(curr, int) and not isinstance(curr, bool) and isinstance(value, float) and value.is_integer():
                value = int(value)
            setattr(target, leaf, value)
        else:
            raise KeyError(f"Unknown leaf parameter '{leaf}' in '{path}'.")

    def generate_combinations(self, specs: Sequence[ParameterSweepSpec]) -> List[Dict[str, Any]]:
        if not specs:
            raise ValueError("Parameter sweep requires at least one ParameterSweepSpec.")
        paths = [s.parameter_path for s in specs]
        value_lists = [s.generate_values() for s in specs]
        combos: List[Dict[str, Any]] = []
        for prod in itertools.product(*value_lists):
            combos.append({p: v for p, v in zip(paths, prod)})
        return combos

    def run_sweep(
        self,
        base_config: ExperimentConfiguration,
        specs: Sequence[ParameterSweepSpec],
        fail_fast: bool = False
    ) -> ParameterSweepResult:
        combos = self.generate_combinations(specs)
        est = self.executor.resources.estimate_experiment(base_config, sweep_size=len(combos))
        if not est.within_limits:
            raise MemoryError("Parameter sweep exceeds resource limits: " + " | ".join(est.limit_violations))

        results: List[ExperimentResult] = []
        successful: List[ExperimentResult] = []
        failed_idx: List[int] = []
        failed_cfgs: List[Dict[str, Any]] = []

        for idx, combo in enumerate(combos):
            cfg = base_config.copy()
            cfg.title = f"{base_config.title} [sweep #{idx + 1}]"
            try:
                for p_path, p_val in combo.items():
                    self.apply_parameter_path(cfg, p_path, p_val)
                cfg.assert_valid()
                exp = QuantumExperiment(configuration=cfg)
                res = self.executor.execute(exp)
            except Exception as exc:
                res = ExperimentResult(
                    experiment_id=f"failed_sweep_{idx}",
                    configuration=cfg,
                    execution_status=ExecutionStatus.FAILED,
                    started_at_utc="",
                    finished_at_utc="",
                    error_message=str(exc)
                )

            results.append(res)
            if res.succeeded:
                successful.append(res)
            else:
                failed_idx.append(idx)
                failed_cfgs.append({"index": idx, "parameters": combo, "error": res.error_message})
                if fail_fast:
                    break

        return ParameterSweepResult(
            parameter_paths=[s.parameter_path for s in specs],
            combinations=combos,
            results=results,
            successful_results=successful,
            failed_indices=failed_idx,
            failed_configurations=failed_cfgs,
            resource_estimate=est,
            total_runs=len(results),
            success_count=len(successful),
            failure_count=len(failed_idx)
        )


@dataclass
class ExperimentComparisonReport:
    """Structured comparison between two compatible ExperimentResults."""
    experiment_a_id: str
    experiment_b_id: str
    unit_system: str
    energy_differences: Optional[List[float]]
    max_energy_difference: Optional[float]
    probability_density_l2_difference: Optional[float]
    scalar_observable_differences: Dict[str, float]
    verification_status_a: str
    verification_status_b: str
    execution_time_a: Optional[float]
    execution_time_b: Optional[float]
    speedup_ratio_a_over_b: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MultiExperimentComparisonEngine:
    """
    Compares numerical outputs, probability densities, observables, verification
    statuses, and CPU runtime performance across experiments while enforcing
    physical-unit compatibility.
    """

    @staticmethod
    def compare(
        result_a: ExperimentResult,
        result_b: ExperimentResult
    ) -> ExperimentComparisonReport:
        if not (result_a.succeeded and result_b.succeeded):
            raise ValueError("Cannot compare failed or incomplete experiment results.")

        unit_a = result_a.configuration.physical.unit_system
        unit_b = result_b.configuration.physical.unit_system
        if unit_a != unit_b:
            raise ValueError(
                f"Incompatible unit systems in comparison: '{unit_a}' vs '{unit_b}'."
            )

        # Compare common energy eigenvalues
        e_diffs: Optional[List[float]] = None
        max_e_diff: Optional[float] = None
        if "energies" in result_a.scalar_outputs and "energies" in result_b.scalar_outputs:
            ea = np.asarray(result_a.scalar_outputs["energies"], dtype=np.float64)
            eb = np.asarray(result_b.scalar_outputs["energies"], dtype=np.float64)
            k = min(ea.size, eb.size)
            if k > 0:
                diffs = np.abs(ea[:k] - eb[:k])
                e_diffs = [float(d) for d in diffs]
                max_e_diff = float(np.max(diffs))

        # Compare ground probability density when grids match
        prob_l2: Optional[float] = None
        if (
            "x" in result_a.array_outputs
            and "x" in result_b.array_outputs
            and "probability_densities" in result_a.array_outputs
            and "probability_densities" in result_b.array_outputs
        ):
            xa, xb = result_a.array_outputs["x"], result_b.array_outputs["x"]
            da = result_a.array_outputs["probability_densities"][0]
            db = result_b.array_outputs["probability_densities"][0]
            if xa.shape == xb.shape and np.allclose(xa, xb):
                fm = ErrorEstimationEngine.compute_function_metrics(xa, da, db, align_phase=False)
                prob_l2 = fm.continuous_l2_error
            else:
                # Interpolate onto overlapping common domain
                x_lo = max(float(xa[0]), float(xb[0]))
                x_hi = min(float(xa[-1]), float(xb[-1]))
                if x_hi > x_lo:
                    x_common = np.linspace(x_lo, x_hi, min(len(xa), len(xb)))
                    fm = ErrorEstimationEngine.compute_function_metrics(
                        x_common, np.interp(x_common, xa, da), np.interp(x_common, xb, db), align_phase=False
                    )
                    prob_l2 = fm.continuous_l2_error

        # Compare shared numeric scalar observables
        scalar_diffs: Dict[str, float] = {}
        shared_keys = set(result_a.scalar_outputs.keys()) & set(result_b.scalar_outputs.keys())
        for k in sorted(shared_keys):
            va, vb = result_a.scalar_outputs[k], result_b.scalar_outputs[k]
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool) and not isinstance(vb, bool):
                scalar_diffs[k] = float(abs(va - vb))

        ta = result_a.resource_usage.execution_duration_seconds if result_a.resource_usage else None
        tb = result_b.resource_usage.execution_duration_seconds if result_b.resource_usage else None
        speedup = float(ta / tb) if (ta is not None and tb is not None and tb > 1e-12) else None

        return ExperimentComparisonReport(
            experiment_a_id=result_a.experiment_id,
            experiment_b_id=result_b.experiment_id,
            unit_system=unit_a,
            energy_differences=e_diffs,
            max_energy_difference=max_e_diff,
            probability_density_l2_difference=prob_l2,
            scalar_observable_differences=scalar_diffs,
            verification_status_a=result_a.verification_status.value,
            verification_status_b=result_b.verification_status.value,
            execution_time_a=ta,
            execution_time_b=tb,
            speedup_ratio_a_over_b=speedup
        )
