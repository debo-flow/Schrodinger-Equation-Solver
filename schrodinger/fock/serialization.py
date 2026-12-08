"""
Safe, Versioned JSON Serialization & Reproducibility for Many-Body States (Milestone 39).

Security & Validation Guarantees:
  - Uses strictly safe UTF-8 JSON (`json.dumps` / `json.loads`). NEVER uses
    `pickle`, `marshal`, or arbitrary Python object deserialization.
  - Serializes format version, canonical ordering metadata, `FockSpace` metadata
    (modes, statistics, particle sectors, per-mode caps), storage backend, and
    non-zero complex amplitudes as explicit `[occupations, real, imag]` records.
  - Re-validates schema, version compatibility, finiteness, Pauli exclusion,
    particle sectors, and mode caps upon loading before returning a `ManyBodyState`.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from schrodinger.exceptions import DatasetError, ExportError
from schrodinger.hilbert.memory import MemoryPolicy
from .modes import CANONICAL_FOCK_ORDER
from .space import FockSpace
from .state import ManyBodyState, StorageBackend


STATE_SERIALIZATION_VERSION: str = "2.4.0"


class FockStateSerializer:
    """Safe JSON serializer/deserializer for `ManyBodyState` objects."""

    @staticmethod
    def to_dict(state: ManyBodyState) -> Dict[str, Any]:
        """Converts `ManyBodyState` to a validated JSON-serializable dictionary."""
        entries: List[List[Any]] = []
        # Sort canonically by (sum(occ), occ) for deterministic, reproducible files
        items = sorted(state.iter_items(), key=lambda kv: (sum(kv[0]), tuple(-x for x in kv[0])))
        for occ, amp in items:
            entries.append([list(occ), float(amp.real), float(amp.imag)])

        return {
            "format": "schrodinger_many_body_state",
            "format_version": STATE_SERIALIZATION_VERSION,
            "canonical_ordering": CANONICAL_FOCK_ORDER,
            "label": state.label,
            "backend": state.backend.value,
            "zero_tol": state.zero_tol,
            "fock_space": state.fock_space.to_metadata_dict(),
            "amplitudes": entries
        }

    @classmethod
    def from_dict(
        cls,
        payload: Dict[str, Any],
        policy: Optional[MemoryPolicy] = None
    ) -> ManyBodyState:
        """Reconstructs and strictly validates a `ManyBodyState` from a parsed JSON dict."""
        if not isinstance(payload, dict):
            raise DatasetError("Serialized state payload must be a JSON object.")
        if payload.get("format") != "schrodinger_many_body_state":
            raise DatasetError(f"Unexpected state format tag: {payload.get('format')!r}.")
        ver = str(payload.get("format_version", ""))
        if not ver.startswith("2.4."):
            raise DatasetError(f"Unsupported serialization format_version '{ver}'; expected '2.4.x'.")
        if payload.get("canonical_ordering") != CANONICAL_FOCK_ORDER:
            raise DatasetError(f"Incompatible canonical_ordering '{payload.get('canonical_ordering')}'.")

        try:
            f_space = FockSpace.from_metadata_dict(payload["fock_space"], policy=policy)
            backend = StorageBackend(str(payload.get("backend", "sparse")))
            zero_tol = float(payload.get("zero_tol", ManyBodyState.DEFAULT_ZERO_TOL))
            label = str(payload.get("label", "|Psi>"))
            raw_amps = payload["amplitudes"]
            if not isinstance(raw_amps, list):
                raise DatasetError("'amplitudes' field must be a list.")

            sparse_map: Dict[Tuple[int, ...], complex] = {}
            for rec in raw_amps:
                if not isinstance(rec, list) or len(rec) != 3:
                    raise DatasetError(f"Malformed amplitude record: {rec!r}.")
                occ_raw, re_v, im_v = rec
                re_f, im_f = float(re_v), float(im_v)
                if not (math.isfinite(re_f) and math.isfinite(im_f)):
                    raise DatasetError("Serialized amplitude contains NaN or Inf.")
                occ_t = f_space.validate_occupation([int(x) for x in occ_raw])
                sparse_map[occ_t] = complex(re_f, im_f)

            st = ManyBodyState(
                f_space,
                backend=StorageBackend.SPARSE,
                sparse_amplitudes=sparse_map,
                normalize=False,
                allow_zero=True,
                zero_tol=zero_tol,
                label=label
            )
            return st.to_backend(backend)
        except DatasetError:
            raise
        except Exception as exc:
            raise DatasetError(f"Failed to validate and reconstruct ManyBodyState: {exc}") from exc

    @classmethod
    def to_json(cls, state: ManyBodyState, indent: int = 2) -> str:
        return json.dumps(cls.to_dict(state), indent=indent)

    @classmethod
    def from_json(cls, json_str: str, policy: Optional[MemoryPolicy] = None) -> ManyBodyState:
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"Invalid JSON state document: {exc}") from exc
        return cls.from_dict(data, policy=policy)

    @classmethod
    def save(cls, state: ManyBodyState, filepath: Union[str, Path]) -> Path:
        out = Path(filepath)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(cls.to_json(state), encoding="utf-8")
        except OSError as exc:
            raise ExportError(f"Failed to save ManyBodyState to '{out}': {exc}") from exc
        return out

    @classmethod
    def load(cls, filepath: Union[str, Path], policy: Optional[MemoryPolicy] = None) -> ManyBodyState:
        path = Path(filepath)
        if not path.exists():
            raise DatasetError(f"Serialized state file not found: '{path}'.")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DatasetError(f"Failed to read state file '{path}': {exc}") from exc
        return cls.from_json(text, policy=policy)
