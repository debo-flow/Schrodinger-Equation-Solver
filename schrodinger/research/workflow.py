from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import uuid


class WorkflowStage(Enum):
    """Canonical 13-stage computational quantum research workflow."""
    RESEARCH_CONFIGURATION = "RESEARCH_CONFIGURATION"
    PHYSICAL_MODEL_SELECTION = "PHYSICAL_MODEL_SELECTION"
    PARAMETER_INITIALIZATION = "PARAMETER_INITIALIZATION"
    POTENTIAL_CONSTRUCTION = "POTENTIAL_CONSTRUCTION"
    HAMILTONIAN_CONSTRUCTION = "HAMILTONIAN_CONSTRUCTION"
    NUMERICAL_SOLVER_SELECTION = "NUMERICAL_SOLVER_SELECTION"
    SIMULATION_EXECUTION = "SIMULATION_EXECUTION"
    OBSERVABLE_ANALYSIS = "OBSERVABLE_ANALYSIS"
    SCIENTIFIC_VERIFICATION = "SCIENTIFIC_VERIFICATION"
    RESULT_COMPARISON = "RESULT_COMPARISON"
    VISUALIZATION = "VISUALIZATION"
    REPORT_GENERATION = "REPORT_GENERATION"
    DATASET_EXPORT = "DATASET_EXPORT"


@dataclass(frozen=True)
class WorkflowDependency:
    """Directed dependency declaring that `stage` requires `depends_on` to complete first."""
    stage: WorkflowStage
    depends_on: WorkflowStage


@dataclass
class StageExecutionState:
    stage: WorkflowStage
    status: str = "PENDING"
    duration_seconds: float = 0.0
    attempts: int = 0
    error: Optional[str] = None
    finished_at_utc: Optional[str] = None


class WorkflowValidator:
    """Validates workflow DAG structure, checks for missing stages, and detects cycles."""

    @staticmethod
    def validate_and_order(
        stages: Sequence[WorkflowStage],
        dependencies: Sequence[WorkflowDependency]
    ) -> List[WorkflowStage]:
        if not stages:
            raise ValueError("ResearchWorkflow must include at least one WorkflowStage.")

        stage_set = set(stages)
        if len(stage_set) != len(stages):
            raise ValueError("Duplicate WorkflowStage entries detected in workflow.")

        in_deg: Dict[WorkflowStage, int] = {st: 0 for st in stages}
        adj: Dict[WorkflowStage, List[WorkflowStage]] = {st: [] for st in stages}

        for dep in dependencies:
            if dep.stage not in stage_set or dep.depends_on not in stage_set:
                raise KeyError(
                    f"Dependency {dep.stage.value} -> {dep.depends_on.value} references a stage not in workflow."
                )
            if dep.stage == dep.depends_on:
                raise ValueError(f"Stage {dep.stage.value} cannot depend on itself.")
            adj[dep.depends_on].append(dep.stage)
            in_deg[dep.stage] += 1

        # Preserve registration order among zero-in-degree stages
        queue = deque(st for st in stages if in_deg[st] == 0)
        ordered: List[WorkflowStage] = []

        while queue:
            curr = queue.popleft()
            ordered.append(curr)
            for nxt in adj[curr]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)

        if len(ordered) != len(stages):
            raise ValueError("Circular dependency detected in ResearchWorkflow.")
        return ordered


class WorkflowExecutionMonitor:
    """Tracks stage status transitions, timestamps, failure diagnostics, and execution logs."""

    def __init__(self, workflow_id: str, stages: Sequence[WorkflowStage]):
        self.workflow_id = workflow_id
        self.states: Dict[WorkflowStage, StageExecutionState] = {
            st: StageExecutionState(stage=st) for st in stages
        }
        self._order: List[WorkflowStage] = list(stages)
        self.logs: List[str] = []

    def log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        self.logs.append(f"[{ts} UTC] [{self.workflow_id}] {msg}")

    def mark_running(self, st: WorkflowStage) -> None:
        s = self.states[st]
        s.status = "RUNNING"
        s.attempts += 1
        s.error = None
        self.log(f"{st.value} -> RUNNING (attempt {s.attempts})")

    def mark_completed(self, st: WorkflowStage, duration: float) -> None:
        s = self.states[st]
        s.status = "COMPLETED"
        s.duration_seconds = float(duration)
        s.finished_at_utc = datetime.now(timezone.utc).isoformat()
        self.log(f"{st.value} -> COMPLETED ({duration:.4f}s)")

    def mark_failed(self, st: WorkflowStage, duration: float, err: str) -> None:
        s = self.states[st]
        s.status = "FAILED"
        s.duration_seconds = float(duration)
        s.error = str(err)
        s.finished_at_utc = datetime.now(timezone.utc).isoformat()
        self.log(f"{st.value} -> FAILED: {err}")

    def mark_cancelled(self, st: WorkflowStage) -> None:
        s = self.states[st]
        s.status = "CANCELLED"
        s.finished_at_utc = datetime.now(timezone.utc).isoformat()
        self.log(f"{st.value} -> CANCELLED")

    def mark_skipped(self, st: WorkflowStage) -> None:
        s = self.states[st]
        s.status = "SKIPPED"
        s.finished_at_utc = datetime.now(timezone.utc).isoformat()
        self.log(f"{st.value} -> SKIPPED")

    @property
    def failed_stages(self) -> List[WorkflowStage]:
        return [st for st in self._order if self.states[st].status == "FAILED"]

    @property
    def progress(self) -> float:
        done = sum(1 for st in self._order if self.states[st].status in ("COMPLETED", "SKIPPED"))
        return float(done / max(len(self._order), 1))

    def summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "stage": st.value,
                "status": self.states[st].status,
                "duration_seconds": self.states[st].duration_seconds,
                "attempts": self.states[st].attempts,
                "error": self.states[st].error
            }
            for st in self._order
        ]


class ResearchWorkflow:
    """Configurable dependency-aware research workflow holding stages, handlers, and shared context."""

    def __init__(
        self,
        name: str,
        stages: Sequence[WorkflowStage],
        dependencies: Sequence[WorkflowDependency],
        handlers: Dict[WorkflowStage, Callable[[Dict[str, Any]], None]],
        workflow_id: Optional[str] = None
    ):
        self.workflow_id = workflow_id or f"rwf_{uuid.uuid4().hex[:10]}"
        self.name = str(name)
        self.ordered_stages = WorkflowValidator.validate_and_order(stages, dependencies)
        self.dependencies = list(dependencies)
        self.handlers = dict(handlers)
        self.monitor = WorkflowExecutionMonitor(self.workflow_id, self.ordered_stages)
        self.context: Dict[str, Any] = {}
        self.status: str = "CREATED"


class WorkflowBuilder:
    """Fluent builder for sequential or custom DAG 13-stage ResearchWorkflows."""

    def __init__(self, name: str):
        self.name = str(name)
        self._stages: List[WorkflowStage] = []
        self._deps: List[WorkflowDependency] = []
        self._handlers: Dict[WorkflowStage, Callable[[Dict[str, Any]], None]] = {}

    def add_stage(
        self,
        stage: WorkflowStage,
        handler: Optional[Callable[[Dict[str, Any]], None]] = None,
        depends_on: Optional[Sequence[WorkflowStage]] = None
    ) -> "WorkflowBuilder":
        if stage not in self._stages:
            self._stages.append(stage)
        if handler is not None:
            self._handlers[stage] = handler
        if depends_on:
            for dep in depends_on:
                self._deps.append(WorkflowDependency(stage=stage, depends_on=dep))
        return self

    def add_dependency(self, stage: WorkflowStage, depends_on: WorkflowStage) -> "WorkflowBuilder":
        self._deps.append(WorkflowDependency(stage=stage, depends_on=depends_on))
        return self

    def chain_default_13_stages(
        self,
        handlers: Optional[Dict[WorkflowStage, Callable[[Dict[str, Any]], None]]] = None
    ) -> "WorkflowBuilder":
        """Populates the canonical 13 sequential stages with strict predecessor dependencies."""
        all_stages = list(WorkflowStage)
        h_map = handlers or {}
        for idx, st in enumerate(all_stages):
            deps = [all_stages[idx - 1]] if idx > 0 else None
            self.add_stage(st, handler=h_map.get(st), depends_on=deps)
        return self

    def build(self, workflow_id: Optional[str] = None) -> ResearchWorkflow:
        return ResearchWorkflow(
            name=self.name,
            stages=self._stages,
            dependencies=self._deps,
            handlers=self._handlers,
            workflow_id=workflow_id
        )


class WorkflowHistoryManager:
    """Tracks completed, failed, and resumed research workflow executions."""

    def __init__(self) -> None:
        self._history: List[Dict[str, Any]] = []

    def record(self, workflow: ResearchWorkflow) -> Dict[str, Any]:
        entry = {
            "workflow_id": workflow.workflow_id,
            "name": workflow.name,
            "status": workflow.status,
            "progress": workflow.monitor.progress,
            "failed_stages": [s.value for s in workflow.monitor.failed_stages],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stages": workflow.monitor.summary()
        }
        self._history.append(entry)
        return entry

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return list(self._history)


class WorkflowExecutor:
    """
    Executes ResearchWorkflows with dependency enforcement, cancellation support,
    safe resumption, and strict failure propagation (a failed stage can NEVER
    silently produce a COMPLETED workflow).
    """

    def __init__(self, history_manager: Optional[WorkflowHistoryManager] = None):
        self.history = history_manager if history_manager is not None else WorkflowHistoryManager()

    def execute(
        self,
        workflow: ResearchWorkflow,
        cancel_event: Optional[threading.Event] = None,
        resume: bool = False
    ) -> bool:
        cancel = cancel_event if cancel_event is not None else threading.Event()
        workflow.status = "RUNNING"

        for stage in workflow.ordered_stages:
            st_state = workflow.monitor.states[stage]
            if resume and st_state.status in ("COMPLETED", "SKIPPED"):
                continue

            if cancel.is_set():
                workflow.monitor.mark_cancelled(stage)
                workflow.status = "CANCELLED"
                self.history.record(workflow)
                return False

            # Verify all upstream dependencies succeeded
            for dep in workflow.dependencies:
                if dep.stage == stage:
                    dep_status = workflow.monitor.states[dep.depends_on].status
                    if dep_status not in ("COMPLETED", "SKIPPED"):
                        workflow.monitor.mark_failed(
                            stage, 0.0,
                            f"Prerequisite stage {dep.depends_on.value} did not complete (status={dep_status})."
                        )
                        workflow.status = "FAILED"
                        self.history.record(workflow)
                        return False

            handler = workflow.handlers.get(stage)
            if handler is None:
                workflow.monitor.mark_skipped(stage)
                continue

            workflow.monitor.mark_running(stage)
            t0 = time.perf_counter()
            try:
                handler(workflow.context)
            except Exception as exc:
                workflow.monitor.mark_failed(stage, time.perf_counter() - t0, str(exc))
                workflow.status = "FAILED"
                self.history.record(workflow)
                return False

            workflow.monitor.mark_completed(stage, time.perf_counter() - t0)

        # Guarantee no failed stage exists before marking COMPLETED
        if workflow.monitor.failed_stages:
            workflow.status = "FAILED"
            self.history.record(workflow)
            return False

        workflow.status = "COMPLETED"
        self.history.record(workflow)
        return True
