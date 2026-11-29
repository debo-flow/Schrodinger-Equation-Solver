from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from enum import Enum
import time
from typing import Any, Callable, Dict, List, Optional, Sequence


class WorkflowStage(Enum):
    """Canonical 9-stage experiment automation workflow."""
    CONFIGURATION = "CONFIGURATION"
    VALIDATION = "VALIDATION"
    INITIALIZATION = "INITIALIZATION"
    EXECUTION = "EXECUTION"
    ANALYSIS = "ANALYSIS"
    VERIFICATION = "VERIFICATION"
    VISUALIZATION = "VISUALIZATION"
    REPORTING = "REPORTING"
    COMPLETION = "COMPLETION"


class StageStatus(Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"


@dataclass
class StageRecord:
    """Execution audit record for a single workflow stage."""
    stage: WorkflowStage
    status: StageStatus = StageStatus.PENDING
    started_at_utc: Optional[str] = None
    finished_at_utc: Optional[str] = None
    duration_seconds: float = 0.0
    attempts: int = 0
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage.value,
            "status": self.status.value,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "duration_seconds": self.duration_seconds,
            "attempts": self.attempts,
            "error_message": self.error_message
        }


class ExperimentMonitor:
    """Tracks workflow stage transitions, progress percentage, and timestamped execution logs."""

    def __init__(self, experiment_id: str, stages: Sequence[WorkflowStage]):
        self.experiment_id = experiment_id
        self.records: Dict[WorkflowStage, StageRecord] = {
            st: StageRecord(stage=st) for st in stages
        }
        self._order: List[WorkflowStage] = list(stages)
        self.logs: List[str] = []

    def log(self, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        self.logs.append(f"[{ts} UTC] [{self.experiment_id}] {message}")

    def mark_running(self, stage: WorkflowStage) -> None:
        rec = self.records[stage]
        rec.status = StageStatus.RUNNING
        rec.started_at_utc = datetime.now(timezone.utc).isoformat()
        rec.attempts += 1
        rec.error_message = None
        self.log(f"Stage {stage.value} started (attempt {rec.attempts}).")

    def mark_completed(self, stage: WorkflowStage, duration: float) -> None:
        rec = self.records[stage]
        rec.status = StageStatus.COMPLETED
        rec.finished_at_utc = datetime.now(timezone.utc).isoformat()
        rec.duration_seconds = float(duration)
        self.log(f"Stage {stage.value} completed in {duration:.4f}s.")

    def mark_skipped(self, stage: WorkflowStage, reason: str = "") -> None:
        rec = self.records[stage]
        rec.status = StageStatus.SKIPPED
        rec.finished_at_utc = datetime.now(timezone.utc).isoformat()
        self.log(f"Stage {stage.value} skipped. {reason}".strip())

    def mark_failed(self, stage: WorkflowStage, duration: float, error: str) -> None:
        rec = self.records[stage]
        rec.status = StageStatus.FAILED
        rec.finished_at_utc = datetime.now(timezone.utc).isoformat()
        rec.duration_seconds = float(duration)
        rec.error_message = str(error)
        self.log(f"Stage {stage.value} FAILED: {error}")

    def mark_cancelled(self, stage: WorkflowStage) -> None:
        rec = self.records[stage]
        rec.status = StageStatus.CANCELLED
        rec.finished_at_utc = datetime.now(timezone.utc).isoformat()
        self.log(f"Stage {stage.value} cancelled by controller.")

    @property
    def progress_fraction(self) -> float:
        if not self._order:
            return 1.0
        done = sum(
            1 for st in self._order
            if self.records[st].status in (StageStatus.COMPLETED, StageStatus.SKIPPED)
        )
        return float(done / len(self._order))

    @property
    def failed_stages(self) -> List[WorkflowStage]:
        return [st for st in self._order if self.records[st].status == StageStatus.FAILED]

    def summary(self) -> List[Dict[str, Any]]:
        return [self.records[st].to_dict() for st in self._order]


class WorkflowPipeline:
    """
    Configurable multi-stage workflow runner supporting sequential execution,
    intermediate context preservation, cancellation checks, and safe retry of
    failed stages without re-running completed upstream stages.
    """

    DEFAULT_STAGES: List[WorkflowStage] = list(WorkflowStage)

    def __init__(
        self,
        experiment_id: str,
        stages: Optional[Sequence[WorkflowStage]] = None
    ):
        self.stages: List[WorkflowStage] = list(stages) if stages is not None else list(self.DEFAULT_STAGES)
        self.monitor = ExperimentMonitor(experiment_id, self.stages)
        self._handlers: Dict[WorkflowStage, Callable[[Dict[str, Any]], None]] = {}
        self.context: Dict[str, Any] = {}

    def register_handler(self, stage: WorkflowStage, fn: Callable[[Dict[str, Any]], None]) -> None:
        if stage not in self.monitor.records:
            raise KeyError(f"Stage {stage.value} is not part of this workflow pipeline.")
        self._handlers[stage] = fn

    def run(
        self,
        cancel_check: Optional[Callable[[], bool]] = None,
        retry_failed_only: bool = False
    ) -> bool:
        """
        Executes registered stages in order. If `retry_failed_only=True`, stages
        already marked COMPLETED or SKIPPED are preserved and only FAILED/PENDING
        stages execute. Returns True if all stages succeeded without cancellation.
        """
        for stage in self.stages:
            rec = self.monitor.records[stage]
            if retry_failed_only and rec.status in (StageStatus.COMPLETED, StageStatus.SKIPPED):
                continue

            if cancel_check is not None and cancel_check():
                self.monitor.mark_cancelled(stage)
                return False

            handler = self._handlers.get(stage)
            if handler is None:
                self.monitor.mark_skipped(stage, reason="No handler registered.")
                continue

            self.monitor.mark_running(stage)
            t0 = time.perf_counter()
            try:
                handler(self.context)
            except Exception as exc:
                self.monitor.mark_failed(stage, time.perf_counter() - t0, str(exc))
                return False
            self.monitor.mark_completed(stage, time.perf_counter() - t0)

        return True
