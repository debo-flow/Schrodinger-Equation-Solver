import csv
from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from schrodinger.reliability.status import VerificationStatus
from schrodinger.reliability.reproducibility import ReproducibilityEngine
from .configuration import ExperimentConfiguration
from .models import ExecutionStatus, QuantumExperiment, ExperimentResult


EXPERIMENT_DATA_SCHEMA_VERSION: str = "1.0.0"


class ExperimentDataManager:
    """
    Persists and reloads experiments using a consistent versioned directory schema:
      <root>/<experiment_id>/
        ├── configuration.json   (validated ExperimentConfiguration)
        ├── result.json          (metadata, scalars, analysis, verification, logs)
        ├── arrays.npz           (deduplicated NumPy arrays)
        ├── dataset.csv          (tabular 1D numerical series)
        └── reproducibility.json (Milestone 21 ReproducibilityMetadata)
    """

    def __init__(self, storage_root: Union[str, Path]):
        self.root = Path(storage_root)
        self.root.mkdir(parents=True, exist_ok=True)

    def experiment_dir(self, experiment_id: str) -> Path:
        return self.root / str(experiment_id)

    def save_experiment(self, result: ExperimentResult) -> Path:
        """Saves configuration, scalar results, deduplicated NPZ arrays, CSV, and metadata."""
        exp_dir = self.experiment_dir(result.experiment_id)
        exp_dir.mkdir(parents=True, exist_ok=True)

        # 1. Configuration JSON
        result.configuration.export_json(exp_dir / "configuration.json")

        # 2. Deduplicated NPZ arrays (only save non-empty unique arrays)
        array_keys: List[str] = []
        if result.array_outputs:
            arrays_to_save = {
                k: np.asarray(v) for k, v in result.array_outputs.items()
                if isinstance(v, np.ndarray) and v.size > 0
            }
            if arrays_to_save:
                np.savez_compressed(exp_dir / "arrays.npz", **arrays_to_save)
                array_keys = sorted(arrays_to_save.keys())

        # 3. Result metadata JSON (no duplicate bulk arrays)
        result_payload = {
            "schema_version": EXPERIMENT_DATA_SCHEMA_VERSION,
            "experiment_id": result.experiment_id,
            "execution_status": result.execution_status.value,
            "verification_status": result.verification_status.value,
            "started_at_utc": result.started_at_utc,
            "finished_at_utc": result.finished_at_utc,
            "scalar_outputs": result.scalar_outputs,
            "analysis_summary": result.analysis_summary,
            "solver_info": result.solver_info,
            "resource_estimate": result.resource_estimate.to_dict() if result.resource_estimate else None,
            "resource_usage": result.resource_usage.to_dict() if result.resource_usage else None,
            "workflow_stages": result.workflow_stages,
            "execution_logs": result.execution_logs,
            "error_message": result.error_message,
            "array_keys": array_keys,
            "verification_report": (
                result.verification_report.to_dict() if result.verification_report is not None else None
            )
        }
        (exp_dir / "result.json").write_text(
            json.dumps(result_payload, indent=4, default=str), encoding="utf-8"
        )

        # 4. Reproducibility metadata JSON
        if result.reproducibility_metadata is not None:
            result.reproducibility_metadata.export_json(exp_dir / "reproducibility.json")

        # 5. CSV numerical dataset export (energies or primary 1D curve)
        self._export_csv_dataset(result, exp_dir / "dataset.csv")

        return exp_dir

    @staticmethod
    def _export_csv_dataset(result: ExperimentResult, filepath: Path) -> None:
        with filepath.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if "x" in result.array_outputs and "probability_densities" in result.array_outputs:
                x = result.array_outputs["x"]
                dens = result.array_outputs["probability_densities"]
                headers = ["x"] + [f"density_state_{i}" for i in range(dens.shape[0])]
                writer.writerow(headers)
                for j in range(len(x)):
                    writer.writerow([float(x[j])] + [float(dens[i, j]) for i in range(dens.shape[0])])
            elif "times" in result.array_outputs and "norms" in result.array_outputs:
                t = result.array_outputs["times"]
                norms = result.array_outputs["norms"]
                ex = result.array_outputs.get("expectation_x")
                headers = ["time", "norm"] + (["expectation_x"] if ex is not None else [])
                writer.writerow(headers)
                for j in range(len(t)):
                    row = [float(t[j]), float(norms[j])]
                    if ex is not None:
                        row.append(float(ex[j]))
                    writer.writerow(row)
            elif "energies" in result.scalar_outputs:
                writer.writerow(["state_index", "energy"])
                for idx, e_val in enumerate(result.scalar_outputs["energies"]):
                    writer.writerow([idx, float(e_val)])
            else:
                writer.writerow(["metric", "value"])
                for k, v in sorted(result.scalar_outputs.items()):
                    if isinstance(v, (int, float, str, bool)):
                        writer.writerow([k, v])

    def load_experiment(self, experiment_id: str) -> ExperimentResult:
        """Loads and validates a previously saved experiment from disk."""
        exp_dir = self.experiment_dir(experiment_id)
        if not exp_dir.exists():
            raise FileNotFoundError(f"Saved experiment directory not found: {exp_dir}")

        cfg_path = exp_dir / "configuration.json"
        res_path = exp_dir / "result.json"
        if not cfg_path.exists() or not res_path.exists():
            raise FileNotFoundError(f"Incomplete experiment storage in '{exp_dir}'.")

        cfg = ExperimentConfiguration.import_json(cfg_path)
        try:
            payload = json.loads(res_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted result file '{res_path}': {exc}") from exc

        if not isinstance(payload, dict) or "schema_version" not in payload:
            raise ValueError(f"Invalid or corrupted experiment result schema in '{res_path}'.")
        if payload["schema_version"] != EXPERIMENT_DATA_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible experiment schema version '{payload['schema_version']}' "
                f"(expected '{EXPERIMENT_DATA_SCHEMA_VERSION}')."
            )

        arrays: Dict[str, np.ndarray] = {}
        npz_path = exp_dir / "arrays.npz"
        if npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as data:
                    for key in data.files:
                        arrays[key] = data[key].copy()
            except Exception as exc:
                raise ValueError(f"Corrupted NPZ numerical array archive '{npz_path}': {exc}") from exc

        try:
            exec_status = ExecutionStatus(payload["execution_status"])
            ver_status = VerificationStatus(payload["verification_status"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid status metadata in '{res_path}': {exc}") from exc

        return ExperimentResult(
            experiment_id=str(payload["experiment_id"]),
            configuration=cfg,
            execution_status=exec_status,
            started_at_utc=str(payload.get("started_at_utc", "")),
            finished_at_utc=str(payload.get("finished_at_utc", "")),
            scalar_outputs=dict(payload.get("scalar_outputs", {})),
            array_outputs=arrays,
            analysis_summary=dict(payload.get("analysis_summary", {})),
            verification_status=ver_status,
            workflow_stages=list(payload.get("workflow_stages", [])),
            execution_logs=list(payload.get("execution_logs", [])),
            error_message=payload.get("error_message"),
            solver_info=dict(payload.get("solver_info", {}))
        )

    def duplicate_saved(self, experiment_id: str, new_title: Optional[str] = None) -> QuantumExperiment:
        """Creates a brand-new QuantumExperiment cloned from a persisted configuration."""
        loaded = self.load_experiment(experiment_id)
        cfg = loaded.configuration.copy()
        cfg.title = new_title if new_title is not None else f"{cfg.title} (Duplicate)"
        return QuantumExperiment(configuration=cfg)

    def list_saved_experiments(self) -> List[str]:
        return sorted(
            p.name for p in self.root.iterdir()
            if p.is_dir() and (p / "result.json").exists()
        )


@dataclass
class ConfigurationDiffReport:
    """Field-by-field differences between two ExperimentConfigurations."""
    is_identical: bool
    differences: Dict[str, Tuple[Any, Any]]


@dataclass
class ReproducibilityComparisonReport:
    """Audit comparing an original ExperimentResult with a reconstructed repeat run."""
    original_experiment_id: str
    reproduced_experiment_id: str
    configuration_identical: bool
    max_scalar_deviation: float
    max_array_deviation: float
    tolerance: float
    is_reproducible: bool
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperimentReproducibilityEngine:
    """
    Reconstructs experiments from saved JSON configurations, diffs configurations,
    and verifies deterministic repeatability across re-executions.
    """

    @staticmethod
    def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in d.items():
            full_k = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(ExperimentReproducibilityEngine._flatten_dict(v, full_k))
            else:
                out[full_k] = v
        return out

    @classmethod
    def diff_configurations(
        cls,
        config_a: ExperimentConfiguration,
        config_b: ExperimentConfiguration
    ) -> ConfigurationDiffReport:
        fa = cls._flatten_dict(config_a.to_dict())
        fb = cls._flatten_dict(config_b.to_dict())
        all_keys = sorted(set(fa.keys()) | set(fb.keys()))
        diffs: Dict[str, Tuple[Any, Any]] = {}
        for k in all_keys:
            if k == "title":
                continue
            va, vb = fa.get(k), fb.get(k)
            if va != vb:
                diffs[k] = (va, vb)
        return ConfigurationDiffReport(is_identical=(len(diffs) == 0), differences=diffs)

    @classmethod
    def reproduce_from_storage(
        cls,
        data_manager: ExperimentDataManager,
        experiment_id: str,
        tolerance: float = 1e-10
    ) -> Tuple[ExperimentResult, ReproducibilityComparisonReport]:
        """Reloads a saved experiment, re-executes it cleanly, and compares outputs."""
        from .executor import ExperimentExecutor
        original = data_manager.load_experiment(experiment_id)
        reconstructed = QuantumExperiment(configuration=original.configuration.copy())
        reproduced = ExperimentExecutor(enable_cache=False).execute(reconstructed)

        cfg_diff = cls.diff_configurations(original.configuration, reproduced.configuration)
        max_scalar = 0.0
        for k, v_orig in original.scalar_outputs.items():
            v_rep = reproduced.scalar_outputs.get(k)
            if isinstance(v_orig, (int, float)) and isinstance(v_rep, (int, float)) and not isinstance(v_orig, bool):
                max_scalar = max(max_scalar, float(abs(v_orig - v_rep)))
            elif isinstance(v_orig, list) and isinstance(v_rep, list) and len(v_orig) == len(v_rep):
                if all(isinstance(x, (int, float)) for x in v_orig):
                    max_scalar = max(max_scalar, float(np.max(np.abs(np.asarray(v_orig) - np.asarray(v_rep)))))

        max_arr = 0.0
        for k, a_orig in original.array_outputs.items():
            a_rep = reproduced.array_outputs.get(k)
            if a_rep is not None and a_orig.shape == a_rep.shape:
                max_arr = max(max_arr, float(np.max(np.abs(a_orig - a_rep))))

        ok = (
            original.succeeded
            and reproduced.succeeded
            and cfg_diff.is_identical
            and max_scalar <= tolerance
            and max_arr <= tolerance
        )
        note = (
            "Repeated execution reproduced original outputs within strict numerical tolerance."
            if ok
            else f"Deviation detected (scalar={max_scalar:.2e}, array={max_arr:.2e}, tol={tolerance:.2e})."
        )
        report = ReproducibilityComparisonReport(
            original_experiment_id=original.experiment_id,
            reproduced_experiment_id=reproduced.experiment_id,
            configuration_identical=cfg_diff.is_identical,
            max_scalar_deviation=max_scalar,
            max_array_deviation=max_arr,
            tolerance=float(tolerance),
            is_reproducible=ok,
            notes=note
        )
        return reproduced, report
