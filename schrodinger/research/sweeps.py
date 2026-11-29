import csv
from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from .orchestrator import SimulationTask, QuantumSimulationOrchestrator


SweepMode = Literal["linear", "log", "custom", "random_uniform", "random_normal", "lhs"]


@dataclass
class AdvancedSweepSpec:
    """
    Parameter sampling axis specification targeting dotted SimulationTask paths:
      - 'parameters.omega'
      - 'parameters.mass'
      - 'parameters.height'
      - 'parameters.width'
      - 'parameters.temperature'
      - 'numerical.grid_points'
      - 'numerical.nx'
    """
    parameter_path: str
    mode: SweepMode = "linear"
    low: Optional[float] = None
    high: Optional[float] = None
    num_samples: int = 5
    values: Optional[Sequence[Any]] = None
    mean: Optional[float] = None
    std: Optional[float] = None

    def generate_1d(self, rng: np.random.Generator) -> List[Any]:
        if self.mode == "custom":
            if not self.values:
                raise ValueError(f"Custom sweep '{self.parameter_path}' requires non-empty values.")
            return list(self.values)

        if self.mode == "random_normal":
            if self.mean is None or self.std is None or self.std <= 0.0:
                raise ValueError("random_normal sweep requires finite mean and std > 0.")
            return [float(v) for v in rng.normal(self.mean, self.std, size=int(self.num_samples))]

        if self.low is None or self.high is None:
            raise ValueError(f"Sweep '{self.parameter_path}' ({self.mode}) requires `low` and `high`.")
        if self.num_samples < 1:
            raise ValueError("num_samples must be >= 1.")

        if self.mode == "linear":
            return [float(v) for v in np.linspace(self.low, self.high, int(self.num_samples))]
        if self.mode == "log":
            if self.low <= 0.0 or self.high <= 0.0:
                raise ValueError(f"Log sweep '{self.parameter_path}' requires low > 0 and high > 0.")
            return [float(v) for v in np.geomspace(self.low, self.high, int(self.num_samples))]
        if self.mode == "random_uniform":
            if self.high < self.low:
                raise ValueError("high must be >= low for random_uniform.")
            return [float(v) for v in rng.uniform(self.low, self.high, size=int(self.num_samples))]
        if self.mode == "lhs":
            if self.high < self.low:
                raise ValueError("high must be >= low for Latin Hypercube Sampling.")
            n = int(self.num_samples)
            bins = np.linspace(0.0, 1.0, n + 1)
            u = rng.uniform(bins[:-1], bins[1:])
            rng.shuffle(u)
            return [float(self.low + val * (self.high - self.low)) for val in u]

        raise ValueError(f"Unsupported sweep mode '{self.mode}'.")


@dataclass
class AdaptiveSweepConfig:
    """Configuration for 1D adaptive interval refinement around steep observable gradients."""
    target_scalar_key: str = "ground_energy"
    max_refinement_rounds: int = 2
    points_per_round: int = 2
    gradient_threshold: float = 1e-4


@dataclass
class AdvancedParameterSweepResult:
    """Aggregated results, timings, failures, and export helpers for a parameter sweep."""
    parameter_paths: List[str]
    sampling_strategy: str
    seed: Optional[int]
    combinations: List[Dict[str, Any]]
    records: List[Dict[str, Any]]
    successful_indices: List[int]
    failed_indices: List[int]
    failures: List[Dict[str, Any]]
    total_execution_time_seconds: float

    def extract_series(self, scalar_key: str) -> Tuple[List[Dict[str, Any]], List[float]]:
        combos: List[Dict[str, Any]] = []
        vals: List[float] = []
        for idx in self.successful_indices:
            rec = self.records[idx]
            if scalar_key in rec.get("scalar_outputs", {}):
                val = rec["scalar_outputs"][scalar_key]
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    combos.append(self.combinations[idx])
                    vals.append(float(val))
        return combos, vals

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "parameter_paths": self.parameter_paths,
            "sampling_strategy": self.sampling_strategy,
            "seed": self.seed,
            "total_runs": len(self.records),
            "success_count": len(self.successful_indices),
            "failure_count": len(self.failed_indices),
            "total_execution_time_seconds": self.total_execution_time_seconds,
            "runs": [
                {
                    "parameters": c,
                    "succeeded": r.get("succeeded", False),
                    "verification_status": r.get("verification_status"),
                    "scalar_outputs": r.get("scalar_outputs", {}),
                    "error_message": r.get("error_message")
                }
                for c, r in zip(self.combinations, self.records)
            ]
        }
        path.write_text(json.dumps(payload, indent=indent, default=str), encoding="utf-8")
        return path

    def export_csv(self, filepath: Union[str, Path], scalar_keys: Optional[Sequence[str]] = None) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        if scalar_keys is None:
            keys_set = set()
            for idx in self.successful_indices:
                for k, v in self.records[idx].get("scalar_outputs", {}).items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        keys_set.add(k)
            s_keys = sorted(keys_set)
        else:
            s_keys = list(scalar_keys)

        headers = list(self.parameter_paths) + ["succeeded", "verification_status"] + s_keys
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for combo, rec in zip(self.combinations, self.records):
                row = [combo.get(p) for p in self.parameter_paths]
                row.append(rec.get("succeeded", False))
                row.append(rec.get("verification_status", ""))
                so = rec.get("scalar_outputs", {})
                row.extend(so.get(k, "") for k in s_keys)
                writer.writerow(row)
        return path

    def export_npz(self, filepath: Union[str, Path], scalar_keys: Optional[Sequence[str]] = None) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {}
        for p in self.parameter_paths:
            safe_k = p.replace(".", "__")
            vals = [self.combinations[i][p] for i in self.successful_indices]
            if vals and all(isinstance(v, (int, float)) for v in vals):
                arrays[f"param__{safe_k}"] = np.asarray(vals, dtype=np.float64)

        keys = list(scalar_keys) if scalar_keys is not None else ["ground_energy", "transmission", "internal_energy"]
        for sk in keys:
            _, s_vals = self.extract_series(sk)
            if s_vals:
                arrays[f"output__{sk}"] = np.asarray(s_vals, dtype=np.float64)

        np.savez_compressed(path, **arrays)
        return path


class AdvancedParameterSweepEngine:
    """
    Executes reproducible linear, logarithmic, custom, multi-dimensional Cartesian,
    random, Latin Hypercube, and adaptively refined parameter sweeps over 1D/2D/3D
    SimulationTasks with parameter-dependency resolution and caching.
    """

    def __init__(self, orchestrator: Optional[QuantumSimulationOrchestrator] = None):
        self.orchestrator = orchestrator if orchestrator is not None else QuantumSimulationOrchestrator(enable_cache=True)

    @staticmethod
    def _set_task_path(task: SimulationTask, path: str, value: Any) -> None:
        parts = path.split(".")
        if len(parts) < 2 or parts[0] not in ("parameters", "numerical"):
            raise ValueError(f"Sweep path '{path}' must start with 'parameters.' or 'numerical.'.")
        target = task.parameters if parts[0] == "parameters" else task.numerical
        for seg in parts[1:-1]:
            if seg not in target or not isinstance(target[seg], dict):
                target[seg] = {}
            target = target[seg]
        leaf = parts[-1]
        if leaf in ("grid_points", "nx", "ny", "nz", "num_eigenvalues", "num_channels") and isinstance(value, float):
            value = int(round(value))
        target[leaf] = value

    def generate_combinations(
        self,
        specs: Sequence[AdvancedSweepSpec],
        seed: Optional[int] = 42,
        dependency_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    ) -> Tuple[List[Dict[str, Any]], str]:
        if not specs:
            raise ValueError("At least one AdvancedSweepSpec is required.")
        rng = np.random.default_rng(seed)

        modes = {s.mode for s in specs}
        if modes <= {"lhs", "random_uniform", "random_normal"} and len(specs) > 1:
            # Joint space-filling sample vectors of equal length
            n_set = {s.num_samples for s in specs}
            if len(n_set) != 1:
                raise ValueError("Joint LHS/random sweeps require identical num_samples across all axes.")
            n = next(iter(n_set))
            columns = [s.generate_1d(rng) for s in specs]
            combos = [
                {specs[j].parameter_path: columns[j][i] for j in range(len(specs))}
                for i in range(n)
            ]
            strategy = "joint_" + "_".join(sorted(modes))
        else:
            value_lists = [s.generate_1d(rng) for s in specs]
            combos = [
                {specs[j].parameter_path: prod[j] for j in range(len(specs))}
                for prod in itertools.product(*value_lists)
            ]
            strategy = "cartesian_" + "_".join(sorted(modes))

        if dependency_fn is not None:
            for c in combos:
                derived = dependency_fn(dict(c))
                c.update(derived)

        return combos, strategy

    def _evaluate_combo(
        self,
        base_task: SimulationTask,
        combo: Dict[str, Any],
        run_index: int
    ) -> Dict[str, Any]:
        task = base_task.copy()
        task.task_id = f"{base_task.task_id}_sweep_{run_index}"
        try:
            for path, val in combo.items():
                self._set_task_path(task, path, val)
            return self.orchestrator.run_task(task)
        except Exception as exc:
            return {
                "task_id": task.task_id,
                "model_name": task.model_name,
                "dimensions": task.dimensions,
                "succeeded": False,
                "execution_status": "FAILED",
                "verification_status": "FAILED",
                "scalar_outputs": {},
                "error_message": str(exc)
            }

    def run_sweep(
        self,
        base_task: SimulationTask,
        specs: Sequence[AdvancedSweepSpec],
        seed: Optional[int] = 42,
        dependency_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        adaptive: Optional[AdaptiveSweepConfig] = None
    ) -> AdvancedParameterSweepResult:
        t0 = time.perf_counter()
        combos, strategy = self.generate_combinations(specs, seed=seed, dependency_fn=dependency_fn)
        records: List[Dict[str, Any]] = []

        for idx, combo in enumerate(combos):
            records.append(self._evaluate_combo(base_task, combo, idx))

        # Optional 1D adaptive refinement inserting points inside highest-variation intervals
        if adaptive is not None and len(specs) == 1:
            p_path = specs[0].parameter_path
            key = adaptive.target_scalar_key
            for _ in range(adaptive.max_refinement_rounds):
                valid_pairs = sorted(
                    [
                        (float(c[p_path]), float(r["scalar_outputs"][key]))
                        for c, r in zip(combos, records)
                        if r.get("succeeded") and key in r.get("scalar_outputs", {})
                    ],
                    key=lambda item: item[0]
                )
                if len(valid_pairs) < 2:
                    break
                intervals = []
                for i in range(len(valid_pairs) - 1):
                    x0, y0 = valid_pairs[i]
                    x1, y1 = valid_pairs[i + 1]
                    delta_y = abs(y1 - y0)
                    if delta_y >= adaptive.gradient_threshold and abs(x1 - x0) > 1e-12:
                        intervals.append((delta_y, 0.5 * (x0 + x1)))
                intervals.sort(key=lambda item: item[0], reverse=True)
                new_xs = [mid for _, mid in intervals[: adaptive.points_per_round]]
                if not new_xs:
                    break
                for x_mid in new_xs:
                    new_combo = {p_path: float(x_mid)}
                    if dependency_fn is not None:
                        new_combo.update(dependency_fn(dict(new_combo)))
                    combos.append(new_combo)
                    records.append(self._evaluate_combo(base_task, new_combo, len(combos) - 1))
            strategy = f"{strategy}+adaptive"

        succ_idx = [i for i, r in enumerate(records) if r.get("succeeded")]
        fail_idx = [i for i, r in enumerate(records) if not r.get("succeeded")]
        failures = [
            {"index": i, "parameters": combos[i], "error": records[i].get("error_message")}
            for i in fail_idx
        ]

        return AdvancedParameterSweepResult(
            parameter_paths=[s.parameter_path for s in specs],
            sampling_strategy=strategy,
            seed=seed,
            combinations=combos,
            records=records,
            successful_indices=succ_idx,
            failed_indices=fail_idx,
            failures=failures,
            total_execution_time_seconds=float(time.perf_counter() - t0)
        )
