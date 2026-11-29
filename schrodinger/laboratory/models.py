from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid
import numpy as np

from schrodinger.reliability.status import VerificationStatus
from schrodinger.reliability.verification_pipeline import ScientificReport
from schrodinger.reliability.reproducibility import ReproducibilityMetadata
from .configuration import ExperimentConfiguration
from .resources import ResourceEstimate, ResourceUsage


class ExecutionStatus(Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class QuantumExperiment:
    """First-class experiment entity pairing a unique ID with its validated configuration."""
    configuration: ExperimentConfiguration
    experiment_id: Optional[str] = None
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: ExecutionStatus = ExecutionStatus.CREATED

    def __post_init__(self) -> None:
        self.configuration.assert_valid()
        if not self.experiment_id:
            self.experiment_id = f"qexp_{uuid.uuid4().hex[:12]}"

    @property
    def title(self) -> str:
        return self.configuration.title

    @property
    def model_name(self) -> str:
        return self.configuration.model_name

    def duplicate(self, new_title: Optional[str] = None) -> "QuantumExperiment":
        """Creates an independent duplicate experiment with a brand-new unique identifier."""
        cfg_copy = self.configuration.copy()
        if new_title is not None:
            cfg_copy.title = new_title
        else:
            cfg_copy.title = f"{cfg_copy.title} (Copy)"
        return QuantumExperiment(configuration=cfg_copy)


@dataclass
class ExperimentResult:
    """Structured container capturing simulation outputs, verification, analysis, and logs."""
    experiment_id: str
    configuration: ExperimentConfiguration
    execution_status: ExecutionStatus
    started_at_utc: str
    finished_at_utc: str
    scalar_outputs: Dict[str, Any] = field(default_factory=dict)
    array_outputs: Dict[str, np.ndarray] = field(default_factory=dict)
    analysis_summary: Dict[str, Any] = field(default_factory=dict)
    verification_status: VerificationStatus = VerificationStatus.INSUFFICIENT_REFERENCE_DATA
    verification_report: Optional[ScientificReport] = None
    reproducibility_metadata: Optional[ReproducibilityMetadata] = None
    resource_estimate: Optional[ResourceEstimate] = None
    resource_usage: Optional[ResourceUsage] = None
    workflow_stages: List[Dict[str, Any]] = field(default_factory=list)
    execution_logs: List[str] = field(default_factory=list)
    visualization_artifacts: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    solver_info: Dict[str, Any] = field(default_factory=dict)
    raw_objects: Dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.execution_status == ExecutionStatus.COMPLETED

    def summary_dict(self) -> Dict[str, Any]:
        """JSON-safe summary excluding bulky NumPy arrays and live Python objects."""
        return {
            "experiment_id": self.experiment_id,
            "title": self.configuration.title,
            "model_name": self.configuration.model_name,
            "execution_status": self.execution_status.value,
            "verification_status": self.verification_status.value,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "scalar_outputs": self.scalar_outputs,
            "analysis_summary": self.analysis_summary,
            "solver_info": self.solver_info,
            "resource_usage": self.resource_usage.to_dict() if self.resource_usage is not None else None,
            "error_message": self.error_message
        }


class ExperimentRegistry:
    """In-memory catalog tracking created experiments and their historical results."""

    def __init__(self) -> None:
        self._experiments: Dict[str, QuantumExperiment] = {}
        self._results: Dict[str, ExperimentResult] = {}

    def register(self, experiment: QuantumExperiment) -> QuantumExperiment:
        assert experiment.experiment_id is not None
        if experiment.experiment_id in self._experiments:
            raise ValueError(f"Experiment ID '{experiment.experiment_id}' is already registered.")
        self._experiments[experiment.experiment_id] = experiment
        return experiment

    def get(self, experiment_id: str) -> QuantumExperiment:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment '{experiment_id}' not found in registry.")
        return self._experiments[experiment_id]

    def store_result(self, result: ExperimentResult) -> None:
        self._results[result.experiment_id] = result
        if result.experiment_id in self._experiments:
            self._experiments[result.experiment_id].status = result.execution_status

    def get_result(self, experiment_id: str) -> ExperimentResult:
        if experiment_id not in self._results:
            raise KeyError(f"No stored result for experiment '{experiment_id}'.")
        return self._results[experiment_id]

    def duplicate(self, experiment_id: str, new_title: Optional[str] = None) -> QuantumExperiment:
        orig = self.get(experiment_id)
        dup = orig.duplicate(new_title=new_title)
        return self.register(dup)

    def list_ids(self) -> List[str]:
        return list(self._experiments.keys())

    def history(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for eid, exp in self._experiments.items():
            res = self._results.get(eid)
            rows.append({
                "experiment_id": eid,
                "title": exp.title,
                "model_name": exp.model_name,
                "status": exp.status.value,
                "verification_status": res.verification_status.value if res is not None else None,
                "created_at_utc": exp.created_at_utc
            })
        return rows
