from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import scipy

from .datasets import DatasetImporter, DatasetValidator, QuantumDataset


RESEARCH_PLATFORM_VERSION: str = "0.24.0"


def _pkg_version(name: str) -> Optional[str]:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


@dataclass
class EnvironmentSnapshot:
    """Captures software, Python, dependency, and host operating environment versions."""
    project_version: str
    python_version: str
    os_name: str
    os_release: str
    machine_architecture: str
    dependency_versions: Dict[str, Optional[str]]
    captured_at_utc: str

    @classmethod
    def capture(cls) -> "EnvironmentSnapshot":
        return cls(
            project_version=RESEARCH_PLATFORM_VERSION,
            python_version=sys.version.split()[0],
            os_name=platform.system(),
            os_release=platform.release(),
            machine_architecture=platform.machine(),
            dependency_versions={
                "numpy": str(np.__version__),
                "scipy": str(scipy.__version__),
                "sympy": _pkg_version("sympy"),
                "matplotlib": _pkg_version("matplotlib"),
                "plotly": _pkg_version("plotly"),
                "h5py": _pkg_version("h5py"),
                "numba": _pkg_version("numba"),
                "cupy": _pkg_version("cupy")
            },
            captured_at_utc=datetime.now(timezone.utc).isoformat()
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConfigurationHasher:
    """Deterministic SHA-256 hashing and change detection for research configurations."""

    @staticmethod
    def hash_config(config_dict: Dict[str, Any]) -> str:
        canonical = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @classmethod
    def has_changed(cls, config_a: Dict[str, Any], config_b: Dict[str, Any]) -> bool:
        return cls.hash_config(config_a) != cls.hash_config(config_b)


@dataclass
class SimulationManifest:
    """
    Complete reproducibility manifest documenting both recorded parameters and
    uncontrolled environmental factors.
    """
    manifest_id: str
    simulation_version: str
    configuration_hash: str
    environment: Dict[str, Any]
    physical_constants: Dict[str, Any]
    numerical_precision: str
    grid_configuration: Dict[str, Any]
    boundary_conditions: Any
    solver_algorithm: str
    solver_tolerances: Dict[str, Any]
    random_seed: Optional[int]
    potential_parameters: Dict[str, Any]
    simulation_configuration: Dict[str, Any]
    dataset_checksums: Dict[str, str]
    executed_at_utc: str
    recorded_factors: List[str] = field(default_factory=lambda: [
        "project_version", "python_and_dependency_versions", "physical_constants",
        "grid_and_boundary_conditions", "solver_algorithm_and_tolerances",
        "numerical_precision", "random_seed", "configuration_sha256", "array_sha256_checksums"
    ])
    uncontrolled_factors: List[str] = field(default_factory=lambda: [
        "underlying_BLAS_LAPACK_multithreaded_reduction_order",
        "CPU_microarchitecture_FMA_instruction_rounding",
        "OS_thread_scheduling_and_wall_clock_timing_jitter"
    ])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path

    @classmethod
    def import_json(cls, filepath: Union[str, Path]) -> "SimulationManifest":
        raw = json.loads(Path(filepath).read_text(encoding="utf-8"))
        return cls(**raw)


@dataclass
class IntegrityCheckReport:
    """Outcome of verifying exported dataset checksums against a SimulationManifest."""
    manifest_id: str
    dataset_valid: bool
    checksums_match: bool
    mismatched_keys: List[str]
    missing_keys: List[str]
    passed: bool


class ResultIntegrityChecker:
    """Verifies exported dataset integrity and matches SHA-256 checksums against a manifest."""

    @staticmethod
    def verify_dataset_directory(
        manifest: SimulationManifest,
        dataset_dir: Union[str, Path]
    ) -> IntegrityCheckReport:
        try:
            ds = DatasetImporter.import_package(dataset_dir)
            ds_valid, _ = DatasetValidator.validate(ds)
        except Exception:
            return IntegrityCheckReport(
                manifest_id=manifest.manifest_id,
                dataset_valid=False,
                checksums_match=False,
                mismatched_keys=list(manifest.dataset_checksums.keys()),
                missing_keys=list(manifest.dataset_checksums.keys()),
                passed=False
            )

        actual = ds.refresh_checksums()
        mismatched: List[str] = []
        missing: List[str] = []
        for k, exp_hash in manifest.dataset_checksums.items():
            if k not in actual:
                missing.append(k)
            elif actual[k] != exp_hash:
                mismatched.append(k)

        match = (len(mismatched) == 0 and len(missing) == 0)
        return IntegrityCheckReport(
            manifest_id=manifest.manifest_id,
            dataset_valid=ds_valid,
            checksums_match=match,
            mismatched_keys=mismatched,
            missing_keys=missing,
            passed=(ds_valid and match)
        )


class ReproducibilityManager:
    """Builds SimulationManifests, compares configurations, and preserves manifest history."""

    def __init__(self) -> None:
        self._manifests: Dict[str, SimulationManifest] = {}

    def create_manifest(
        self,
        simulation_configuration: Dict[str, Any],
        physical_constants: Optional[Dict[str, Any]] = None,
        grid_configuration: Optional[Dict[str, Any]] = None,
        boundary_conditions: Any = "dirichlet",
        solver_algorithm: str = "auto",
        solver_tolerances: Optional[Dict[str, Any]] = None,
        numerical_precision: str = "float64",
        random_seed: Optional[int] = 42,
        potential_parameters: Optional[Dict[str, Any]] = None,
        dataset: Optional[QuantumDataset] = None
    ) -> SimulationManifest:
        env = EnvironmentSnapshot.capture()
        cfg_hash = ConfigurationHasher.hash_config(simulation_configuration)
        checksums = dataset.refresh_checksums() if dataset is not None else {}
        mid = f"man_{cfg_hash[:12]}"

        manifest = SimulationManifest(
            manifest_id=mid,
            simulation_version=RESEARCH_PLATFORM_VERSION,
            configuration_hash=cfg_hash,
            environment=env.to_dict(),
            physical_constants=dict(physical_constants or {"mass": 1.0, "hbar": 1.0}),
            numerical_precision=numerical_precision,
            grid_configuration=dict(grid_configuration or {}),
            boundary_conditions=boundary_conditions,
            solver_algorithm=solver_algorithm,
            solver_tolerances=dict(solver_tolerances or {}),
            random_seed=random_seed,
            potential_parameters=dict(potential_parameters or {}),
            simulation_configuration=dict(simulation_configuration),
            dataset_checksums=checksums,
            executed_at_utc=datetime.now(timezone.utc).isoformat()
        )
        self._manifests[mid] = manifest
        return manifest

    def list_manifests(self) -> List[str]:
        return list(self._manifests.keys())

    def get_manifest(self, manifest_id: str) -> SimulationManifest:
        if manifest_id not in self._manifests:
            raise KeyError(f"Manifest '{manifest_id}' not found.")
        return self._manifests[manifest_id]
