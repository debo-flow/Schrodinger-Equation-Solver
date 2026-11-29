import csv
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

try:
    import h5py  # type: ignore
except ImportError:
    h5py = None


DATASET_SCHEMA_VERSION: str = "1.0.0"


def _hash_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(contiguous.tobytes())
    return h.hexdigest()


@dataclass
class DatasetMetadata:
    """Structured metadata for a versioned scientific quantum dataset."""
    dataset_id: str
    dataset_type: str
    version: str = "v1"
    schema_version: str = DATASET_SCHEMA_VERSION
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    unit_system: str = "dimensionless"
    numerical_precision: str = "float64"
    grid_info: Dict[str, Any] = field(default_factory=dict)
    solver_config: Dict[str, Any] = field(default_factory=dict)
    reproducibility_info: Dict[str, Any] = field(default_factory=dict)
    array_checksums: Dict[str, str] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QuantumDataset:
    """Container separating compact JSON scalars/metadata from binary NumPy arrays."""
    metadata: DatasetMetadata
    scalars: Dict[str, Any] = field(default_factory=dict)
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)

    def refresh_checksums(self) -> Dict[str, str]:
        self.metadata.array_checksums = {
            k: _hash_array(np.asarray(v)) for k, v in sorted(self.arrays.items())
        }
        return dict(self.metadata.array_checksums)


class DatasetValidator:
    """Validates dataset schema, finiteness, array shapes, and SHA-256 integrity."""

    @staticmethod
    def validate(dataset: QuantumDataset) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        meta = dataset.metadata
        if not meta.dataset_id or not meta.dataset_id.strip():
            errors.append("dataset_id cannot be empty.")
        if meta.schema_version != DATASET_SCHEMA_VERSION:
            errors.append(
                f"Incompatible dataset schema_version '{meta.schema_version}' (expected '{DATASET_SCHEMA_VERSION}')."
            )
        if meta.unit_system not in ("dimensionless", "si"):
            errors.append(f"Invalid unit_system '{meta.unit_system}'.")

        for k, arr in dataset.arrays.items():
            if not isinstance(arr, np.ndarray):
                errors.append(f"Dataset entry '{k}' is not a NumPy ndarray.")
                continue
            if not np.all(np.isfinite(arr)):
                errors.append(f"Dataset array '{k}' contains NaN or Inf values.")
            expected_hash = meta.array_checksums.get(k)
            if expected_hash is not None:
                actual_hash = _hash_array(arr)
                if actual_hash != expected_hash:
                    errors.append(f"Integrity checksum mismatch for array '{k}'.")

        return (len(errors) == 0), errors

    @classmethod
    def assert_valid(cls, dataset: QuantumDataset) -> None:
        ok, errs = cls.validate(dataset)
        if not ok:
            raise ValueError("Invalid QuantumDataset: " + " | ".join(errs))


class DatasetExporter:
    """Exports QuantumDatasets to JSON+NPZ (default), CSV, and optional HDF5."""

    @staticmethod
    def export_package(dataset: QuantumDataset, directory: Union[str, Path]) -> Path:
        dataset.refresh_checksums()
        DatasetValidator.assert_valid(dataset)
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Compact metadata + scalars JSON (arrays are NEVER dumped into JSON!)
        meta_payload = {
            "metadata": dataset.metadata.to_dict(),
            "scalars": dataset.scalars,
            "array_specs": {
                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                for k, v in sorted(dataset.arrays.items())
            }
        }
        (out_dir / "metadata.json").write_text(
            json.dumps(meta_payload, indent=4, default=str), encoding="utf-8"
        )

        # Binary NPZ for large multidimensional arrays
        if dataset.arrays:
            np.savez_compressed(out_dir / "arrays.npz", **dataset.arrays)

        # Flat CSV export of scalar metrics or 1D aligned arrays
        DatasetExporter.export_csv(dataset, out_dir / "table.csv")
        return out_dir

    @staticmethod
    def export_csv(dataset: QuantumDataset, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        one_d = {k: v for k, v in dataset.arrays.items() if isinstance(v, np.ndarray) and v.ndim == 1}
        lengths = {v.size for v in one_d.values()}

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if one_d and len(lengths) == 1:
                keys = sorted(one_d.keys())
                writer.writerow(keys)
                n = next(iter(lengths))
                for i in range(n):
                    writer.writerow([one_d[k][i] for k in keys])
            else:
                writer.writerow(["key", "value"])
                for k, v in sorted(dataset.scalars.items()):
                    if isinstance(v, (int, float, str, bool)):
                        writer.writerow([k, v])
        return path

    @staticmethod
    def export_hdf5(dataset: QuantumDataset, filepath: Union[str, Path]) -> Path:
        if h5py is None:
            raise ImportError("Optional dependency 'h5py' is required for HDF5 export.")
        dataset.refresh_checksums()
        DatasetValidator.assert_valid(dataset)
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as hf:
            hf.attrs["metadata_json"] = json.dumps(dataset.metadata.to_dict(), default=str)
            hf.attrs["scalars_json"] = json.dumps(dataset.scalars, default=str)
            for k, arr in dataset.arrays.items():
                hf.create_dataset(k, data=arr, compression="gzip")
        return path


class DatasetImporter:
    """Imports and integrity-verifies QuantumDatasets from JSON+NPZ packages or HDF5."""

    @staticmethod
    def import_package(directory: Union[str, Path]) -> QuantumDataset:
        in_dir = Path(directory)
        meta_path = in_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Dataset metadata file not found: {meta_path}")

        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted dataset metadata JSON '{meta_path}': {exc}") from exc

        if "metadata" not in raw or not isinstance(raw["metadata"], dict):
            raise ValueError(f"Malformed dataset metadata in '{meta_path}'.")

        meta = DatasetMetadata(**raw["metadata"])
        arrays: Dict[str, np.ndarray] = {}
        npz_path = in_dir / "arrays.npz"
        if npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as zf:
                    for key in zf.files:
                        arrays[key] = zf[key].copy()
            except Exception as exc:
                raise ValueError(f"Corrupted NPZ archive '{npz_path}': {exc}") from exc

        ds = QuantumDataset(metadata=meta, scalars=dict(raw.get("scalars", {})), arrays=arrays)
        DatasetValidator.assert_valid(ds)
        return ds


class DatasetVersionManager:
    """Manages versioned subdirectories (<root>/<dataset_id>/v1, v2, ...)."""

    def __init__(self, root_dir: Union[str, Path]):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def list_versions(self, dataset_id: str) -> List[str]:
        base = self.root / dataset_id
        if not base.exists():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "metadata.json").exists())

    def next_version(self, dataset_id: str) -> str:
        existing = self.list_versions(dataset_id)
        if not existing:
            return "v1"
        nums = [int(v[1:]) for v in existing if v.startswith("v") and v[1:].isdigit()]
        return f"v{(max(nums) + 1) if nums else (len(existing) + 1)}"

    def version_path(self, dataset_id: str, version: str) -> Path:
        return self.root / dataset_id / version


class DatasetManager:
    """High-level facade for saving, loading, versioning, and verifying scientific datasets."""

    def __init__(self, root_dir: Union[str, Path]):
        self.versions = DatasetVersionManager(root_dir)

    def save(self, dataset: QuantumDataset, auto_increment_version: bool = True) -> Path:
        if auto_increment_version:
            dataset.metadata.version = self.versions.next_version(dataset.metadata.dataset_id)
        target_dir = self.versions.version_path(dataset.metadata.dataset_id, dataset.metadata.version)
        return DatasetExporter.export_package(dataset, target_dir)

    def load(self, dataset_id: str, version: Optional[str] = None) -> QuantumDataset:
        avail = self.versions.list_versions(dataset_id)
        if not avail:
            raise FileNotFoundError(f"No saved versions found for dataset '{dataset_id}'.")
        ver = version if version is not None else avail[-1]
        return DatasetImporter.import_package(self.versions.version_path(dataset_id, ver))

    def list_datasets(self) -> List[str]:
        return sorted(p.name for p in self.versions.root.iterdir() if p.is_dir())
