from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np
import scipy


SOLVER_VERSION: str = "0.21.0"


def _optional_version(module_name: str) -> Optional[str]:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


@dataclass
class ReproducibilityMetadata:
    """Complete JSON-serializable metadata required to reproduce a quantum experiment."""
    experiment_id: str
    timestamp_utc: str
    software_version: str
    python_version: str
    platform_info: str
    dependency_versions: Dict[str, Optional[str]]
    model_name: str
    model_parameters: Dict[str, Any]
    physical_constants: Dict[str, Any]
    grid_parameters: Optional[Dict[str, Any]]
    time_step_parameters: Optional[Dict[str, Any]]
    solver_configuration: Dict[str, Any]
    numerical_precision: str
    algorithm_selection: str
    solver_tolerances: Dict[str, Any]
    random_seed: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path


@dataclass
class DeterminismCheckResult:
    """Audit result verifying repeated deterministic execution consistency."""
    num_runs: int
    max_deviation: float
    tolerance: float
    is_deterministic: bool


class ReproducibilityEngine:
    """
    Captures experiment fingerprints, runtime/dependency versions, solver configs,
    and executes deterministic repeatability audits.
    """

    @staticmethod
    def capture_metadata(
        model_name: str,
        solver_config: Optional[Dict[str, Any]] = None,
        model_parameters: Optional[Dict[str, Any]] = None,
        physical_constants: Optional[Dict[str, Any]] = None,
        grid_params: Optional[Dict[str, Any]] = None,
        time_step_params: Optional[Dict[str, Any]] = None,
        numerical_precision: str = "float64",
        algorithm_selection: str = "auto",
        solver_tolerances: Optional[Dict[str, Any]] = None,
        random_seed: Optional[int] = None
    ) -> ReproducibilityMetadata:
        deps: Dict[str, Optional[str]] = {
            "numpy": str(np.__version__),
            "scipy": str(scipy.__version__),
            "sympy": _optional_version("sympy"),
            "matplotlib": _optional_version("matplotlib"),
            "plotly": _optional_version("plotly")
        }

        cfg = dict(solver_config) if solver_config is not None else {}
        m_params = dict(model_parameters) if model_parameters is not None else {}
        p_const = dict(physical_constants) if physical_constants is not None else {"mass": 1.0, "hbar": 1.0}
        tols = dict(solver_tolerances) if solver_tolerances is not None else {}

        fingerprint_payload = {
            "version": SOLVER_VERSION,
            "model": model_name,
            "model_parameters": m_params,
            "physical_constants": p_const,
            "grid": grid_params,
            "time_step": time_step_params,
            "solver_config": cfg,
            "precision": numerical_precision,
            "algorithm": algorithm_selection,
            "seed": random_seed
        }
        exp_id = "exp_" + hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]

        return ReproducibilityMetadata(
            experiment_id=exp_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            software_version=SOLVER_VERSION,
            python_version=sys.version.split()[0],
            platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
            dependency_versions=deps,
            model_name=model_name,
            model_parameters=m_params,
            physical_constants=p_const,
            grid_parameters=dict(grid_params) if grid_params is not None else None,
            time_step_parameters=dict(time_step_params) if time_step_params is not None else None,
            solver_configuration=cfg,
            numerical_precision=numerical_precision,
            algorithm_selection=algorithm_selection,
            solver_tolerances=tols,
            random_seed=random_seed
        )

    @staticmethod
    def verify_determinism(
        run_fn: Callable[[], Union[float, np.ndarray]],
        num_runs: int = 3,
        tolerance: float = 1e-12
    ) -> DeterminismCheckResult:
        """Executes `run_fn` multiple times and verifies bit/tolerance-level repeatability."""
        if num_runs < 2:
            raise ValueError("num_runs must be >= 2.")
        outputs: List[np.ndarray] = [np.atleast_1d(np.asarray(run_fn())) for _ in range(int(num_runs))]
        ref = outputs[0]
        max_dev = 0.0
        for arr in outputs[1:]:
            if arr.shape != ref.shape:
                raise ValueError(f"Non-deterministic output shapes: {arr.shape} != {ref.shape}.")
            max_dev = max(max_dev, float(np.max(np.abs(arr - ref))))
        return DeterminismCheckResult(
            num_runs=int(num_runs),
            max_deviation=max_dev,
            tolerance=float(tolerance),
            is_deterministic=(max_dev <= tolerance)
        )
