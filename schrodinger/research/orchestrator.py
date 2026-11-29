from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import hashlib
import json
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from schrodinger.laboratory.configuration import (
    ExperimentConfiguration,
    ExperimentBuilder,
    SUPPORTED_MODELS as MODELS_1D
)
from schrodinger.laboratory.templates import ExperimentTemplateLibrary
from schrodinger.laboratory.models import QuantumExperiment, ExecutionStatus
from schrodinger.laboratory.executor import ExperimentExecutor
from schrodinger.multidim.grid import Grid2D, Grid3D
from schrodinger.multidim.potentials import (
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    AnisotropicHarmonicOscillator2D,
    DoubleWell2D,
    FiniteBarrier2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D,
    AnisotropicHarmonicOscillator3D,
    RadialCoulombSoftCore3D
)
from schrodinger.multidim.solver import (
    MultiDimensionalSolverConfig,
    EigenvalueSolver2D,
    EigenvalueSolver3D
)
from schrodinger.multidim.observables import MultiDimensionalObservableEngine
from schrodinger.multidim.integration import MultiDimensionalVerificationAdapter
from schrodinger.reliability.status import VerificationStatus


MODELS_2D = {
    "infinite_square_well_2d",
    "harmonic_oscillator_2d",
    "anisotropic_harmonic_oscillator_2d",
    "double_well_2d",
    "finite_barrier_2d"
}

MODELS_3D = {
    "infinite_cubic_box_3d",
    "harmonic_oscillator_3d",
    "anisotropic_harmonic_oscillator_3d",
    "radial_coulomb_3d"
}


@dataclass
class SimulationTask:
    """
    Unified 1D/2D/3D simulation task specification with optional task dependencies.
    Dispatched transparently to Milestone 1–23 engines by QuantumSimulationOrchestrator.
    """
    task_id: str
    model_name: str
    dimensions: Literal[1, 2, 3] = 1
    parameters: Dict[str, Any] = field(default_factory=dict)
    numerical: Dict[str, Any] = field(default_factory=dict)
    unit_system: Literal["dimensionless", "si"] = "dimensionless"
    depends_on: List[str] = field(default_factory=list)
    title: Optional[str] = None
    objective: str = "Unified quantum research simulation."

    def copy(self) -> "SimulationTask":
        return deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SimulationConfigurationManager:
    """Validates SimulationTask definitions and maps 1D tasks to Milestone 22 configurations."""

    @staticmethod
    def validate_task(task: SimulationTask) -> List[str]:
        errors: List[str] = []
        if not task.task_id or not task.task_id.strip():
            errors.append("task_id cannot be empty.")
        if task.dimensions not in (1, 2, 3):
            errors.append(f"dimensions must be 1, 2, or 3 (received {task.dimensions}).")
        if task.unit_system not in ("dimensionless", "si"):
            errors.append(f"unit_system must be 'dimensionless' or 'si' (received '{task.unit_system}').")

        if task.dimensions == 1 and task.model_name not in MODELS_1D:
            errors.append(f"Unknown 1D model '{task.model_name}'. Supported: {sorted(MODELS_1D)}")
        elif task.dimensions == 2 and task.model_name not in MODELS_2D:
            errors.append(f"Unknown 2D model '{task.model_name}'. Supported: {sorted(MODELS_2D)}")
        elif task.dimensions == 3 and task.model_name not in MODELS_3D:
            errors.append(f"Unknown 3D model '{task.model_name}'. Supported: {sorted(MODELS_3D)}")

        mass = float(task.parameters.get("mass", 1.0))
        hbar = float(task.parameters.get("hbar", 1.0))
        if mass <= 0.0:
            errors.append(f"mass must be > 0 (received {mass}).")
        if hbar <= 0.0:
            errors.append(f"hbar must be > 0 (received {hbar}).")

        if task.dimensions == 2:
            nx = int(task.numerical.get("nx", 25))
            ny = int(task.numerical.get("ny", 25))
            if nx < 5 or ny < 5:
                errors.append(f"2D grid resolution must be >= 5 per axis (received nx={nx}, ny={ny}).")
        elif task.dimensions == 3:
            nx = int(task.numerical.get("nx", 11))
            ny = int(task.numerical.get("ny", 11))
            nz = int(task.numerical.get("nz", 11))
            if nx < 5 or ny < 5 or nz < 5:
                errors.append(f"3D grid resolution must be >= 5 per axis (received {nx}x{ny}x{nz}).")
        return errors

    @classmethod
    def assert_valid(cls, task: SimulationTask) -> None:
        errs = cls.validate_task(task)
        if errs:
            raise ValueError("Invalid SimulationTask: " + " | ".join(errs))

    @staticmethod
    def to_1d_experiment_config(task: SimulationTask) -> ExperimentConfiguration:
        """Converts a 1D SimulationTask into a validated Milestone 22 ExperimentConfiguration."""
        cfg = ExperimentTemplateLibrary.create_configuration(task.model_name)
        cfg.title = task.title if task.title else f"Research Task: {task.task_id}"
        cfg.objective = task.objective
        cfg.physical.unit_system = task.unit_system

        for k, v in task.parameters.items():
            if hasattr(cfg.physical, k):
                setattr(cfg.physical, k, deepcopy(v))
            else:
                cfg.physical.potential_params[k] = deepcopy(v)

        for k, v in task.numerical.items():
            if hasattr(cfg.numerical, k):
                setattr(cfg.numerical, k, deepcopy(v))

        cfg.assert_valid()
        return cfg


class SimulationDependencyResolver:
    """Resolves DAG execution order for SimulationPipelines and rejects cycles or missing tasks."""

    @staticmethod
    def resolve(tasks: Sequence[SimulationTask]) -> List[SimulationTask]:
        if not tasks:
            raise ValueError("SimulationPipeline must contain at least one SimulationTask.")

        by_id: Dict[str, SimulationTask] = {}
        for t in tasks:
            if t.task_id in by_id:
                raise ValueError(f"Duplicate task_id '{t.task_id}' in pipeline.")
            by_id[t.task_id] = t

        in_degree: Dict[str, int] = {t.task_id: 0 for t in tasks}
        dependents: Dict[str, List[str]] = {t.task_id: [] for t in tasks}

        for t in tasks:
            for dep in t.depends_on:
                if dep not in by_id:
                    raise KeyError(f"Task '{t.task_id}' depends on missing task '{dep}'.")
                if dep == t.task_id:
                    raise ValueError(f"Task '{t.task_id}' cannot depend on itself.")
                dependents[dep].append(t.task_id)
                in_degree[t.task_id] += 1

        queue = deque(tid for tid, deg in in_degree.items() if deg == 0)
        ordered: List[SimulationTask] = []

        while queue:
            curr = queue.popleft()
            ordered.append(by_id[curr])
            for nxt in dependents[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(ordered) != len(tasks):
            raise ValueError("Circular dependency detected among simulation tasks.")
        return ordered


class SimulationResultManager:
    """Stores, indexes, and caches normalized simulation records."""

    def __init__(self, cache_size: int = 64):
        self._records: Dict[str, Dict[str, Any]] = {}
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @staticmethod
    def fingerprint(task: SimulationTask) -> str:
        payload = {
            "model_name": task.model_name,
            "dimensions": task.dimensions,
            "parameters": task.parameters,
            "numerical": task.numerical,
            "unit_system": task.unit_system
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def get_cached(self, task: SimulationTask) -> Optional[Dict[str, Any]]:
        fp = self.fingerprint(task)
        if fp in self._cache:
            self._cache.move_to_end(fp)
            self.cache_hits += 1
            return self._cache[fp]
        self.cache_misses += 1
        return None

    def store(self, task: SimulationTask, record: Dict[str, Any], cache_it: bool = True) -> None:
        self._records[task.task_id] = record
        if cache_it:
            fp = self.fingerprint(task)
            self._cache[fp] = record
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def get(self, task_id: str) -> Dict[str, Any]:
        if task_id not in self._records:
            raise KeyError(f"No simulation result stored for task '{task_id}'.")
        return self._records[task_id]

    def list_task_ids(self) -> List[str]:
        return list(self._records.keys())


class SimulationExecutionEngine:
    """
    Executes validated 1D, 2D, and 3D SimulationTasks strictly by delegating to
    Milestone 22 (1D) and Milestone 23 (2D/3D) computational engines.
    """

    def __init__(self, executor_1d: Optional[ExperimentExecutor] = None):
        self.executor_1d = executor_1d if executor_1d is not None else ExperimentExecutor(enable_cache=True)

    def _execute_1d(self, task: SimulationTask) -> Dict[str, Any]:
        cfg = SimulationConfigurationManager.to_1d_experiment_config(task)
        exp = QuantumExperiment(configuration=cfg, experiment_id=task.task_id)
        res = self.executor_1d.execute(exp)
        return {
            "task_id": task.task_id,
            "model_name": task.model_name,
            "dimensions": 1,
            "unit_system": task.unit_system,
            "succeeded": res.succeeded,
            "execution_status": res.execution_status.value,
            "verification_status": res.verification_status.value,
            "scalar_outputs": dict(res.scalar_outputs),
            "array_outputs": dict(res.array_outputs),
            "analysis_summary": dict(res.analysis_summary),
            "solver_info": dict(res.solver_info),
            "execution_time_seconds": (
                res.resource_usage.execution_duration_seconds if res.resource_usage else 0.0
            ),
            "verification_report": res.verification_report,
            "error_message": res.error_message,
            "raw_result": res
        }

    def _execute_2d(self, task: SimulationTask) -> Dict[str, Any]:
        t0 = time.perf_counter()
        p = task.parameters
        n = task.numerical
        mass = float(p.get("mass", 1.0))
        hbar = float(p.get("hbar", 1.0))

        default_lo, default_hi = (0.0, 1.0) if task.model_name == "infinite_square_well_2d" else (-5.5, 5.5)
        x_range = (float(p.get("x_min", default_lo)), float(p.get("x_max", default_hi)))
        y_range = (float(p.get("y_min", default_lo)), float(p.get("y_max", default_hi)))
        nx = int(n.get("nx", 29))
        ny = int(n.get("ny", 29))
        grid = Grid2D(x_range, y_range, nx=nx, ny=ny)

        if task.model_name == "infinite_square_well_2d":
            lx = float(p.get("lx", x_range[1] - x_range[0]))
            ly = float(p.get("ly", y_range[1] - y_range[0]))
            center = (0.5 * (x_range[0] + x_range[1]), 0.5 * (y_range[0] + y_range[1]))
            pot = InfiniteSquareWell2D(lx=lx, ly=ly, center=center, unit_system=task.unit_system)
        elif task.model_name == "harmonic_oscillator_2d":
            pot = IsotropicHarmonicOscillator2D(mass=mass, omega=float(p.get("omega", 1.0)), unit_system=task.unit_system)
        elif task.model_name == "anisotropic_harmonic_oscillator_2d":
            pot = AnisotropicHarmonicOscillator2D(
                mass=mass, omega_x=float(p.get("omega_x", 1.0)), omega_y=float(p.get("omega_y", 1.5)),
                unit_system=task.unit_system
            )
        elif task.model_name == "double_well_2d":
            pot = DoubleWell2D(
                a=float(p.get("a", 0.5)), b=float(p.get("b", 2.0)),
                ky=float(p.get("ky", 1.0)), coupling=float(p.get("coupling", 0.0)),
                unit_system=task.unit_system
            )
        elif task.model_name == "finite_barrier_2d":
            pot = FiniteBarrier2D(
                height=float(p.get("height", 5.0)),
                width_x=float(p.get("width_x", 1.0)),
                width_y=float(p.get("width_y", 1.0)),
                unit_system=task.unit_system
            )
        else:
            raise ValueError(f"Unsupported 2D model '{task.model_name}'.")

        s_cfg = MultiDimensionalSolverConfig(
            num_eigenvalues=int(n.get("num_eigenvalues", 4)),
            accuracy_order=int(n.get("accuracy_order", 2)),
            tolerance=float(n.get("tolerance", 1e-8))
        )
        res = EigenvalueSolver2D(s_cfg).solve(grid, pot, mass=mass, hbar=hbar)
        obs = MultiDimensionalObservableEngine.analyze(res.wavefunctions[0], pot, mass=mass, hbar=hbar)
        ver = MultiDimensionalVerificationAdapter(
            profile=str(n.get("verification_profile", "standard"))  # type: ignore[arg-type]
        ).verify_result(task.model_name, res, model_params={"mass": mass, "hbar": hbar}, energy_tolerance=float(n.get("energy_tolerance", 0.05)))
        elapsed = time.perf_counter() - t0

        return {
            "task_id": task.task_id,
            "model_name": task.model_name,
            "dimensions": 2,
            "unit_system": task.unit_system,
            "succeeded": True,
            "execution_status": ExecutionStatus.COMPLETED.value,
            "verification_status": ver.status.value,
            "scalar_outputs": {
                "energies": [float(e) for e in res.energies],
                "ground_energy": float(res.energies[0]),
                "max_residual": float(res.max_residual),
                "kinetic_energy": obs.kinetic_energy,
                "potential_energy": obs.potential_energy,
                "total_energy": obs.total_energy,
                "degeneracies": res.degeneracies
            },
            "array_outputs": {
                "x": grid.x.copy(),
                "y": grid.y.copy(),
                "energies": res.energies.copy(),
                "ground_density": res.wavefunctions[0].probability_density.copy()
            },
            "analysis_summary": {
                "expectation_position": obs.expectation_position,
                "variance_position": obs.variance_position,
                "angular_momentum": obs.expectation_angular_momentum
            },
            "solver_info": {"engine": "EigenvalueSolver2D", "method": res.method_used, "matrix_dimension": res.matrix_dimension},
            "execution_time_seconds": float(elapsed),
            "verification_report": ver,
            "error_message": None,
            "raw_result": res
        }

    def _execute_3d(self, task: SimulationTask) -> Dict[str, Any]:
        t0 = time.perf_counter()
        p = task.parameters
        n = task.numerical
        mass = float(p.get("mass", 1.0))
        hbar = float(p.get("hbar", 1.0))

        default_lo, default_hi = (0.0, 1.0) if task.model_name == "infinite_cubic_box_3d" else (-4.5, 4.5)
        x_range = (float(p.get("x_min", default_lo)), float(p.get("x_max", default_hi)))
        y_range = (float(p.get("y_min", default_lo)), float(p.get("y_max", default_hi)))
        z_range = (float(p.get("z_min", default_lo)), float(p.get("z_max", default_hi)))
        nx = int(n.get("nx", 13))
        ny = int(n.get("ny", 13))
        nz = int(n.get("nz", 13))
        grid = Grid3D(x_range, y_range, z_range, nx=nx, ny=ny, nz=nz)

        if task.model_name == "infinite_cubic_box_3d":
            lx = float(p.get("lx", x_range[1] - x_range[0]))
            ly = float(p.get("ly", y_range[1] - y_range[0]))
            lz = float(p.get("lz", z_range[1] - z_range[0]))
            center = (0.5 * (x_range[0] + x_range[1]), 0.5 * (y_range[0] + y_range[1]), 0.5 * (z_range[0] + z_range[1]))
            pot = InfiniteCubicBox3D(lx=lx, ly=ly, lz=lz, center=center, unit_system=task.unit_system)
        elif task.model_name == "harmonic_oscillator_3d":
            pot = IsotropicHarmonicOscillator3D(mass=mass, omega=float(p.get("omega", 1.0)), unit_system=task.unit_system)
        elif task.model_name == "anisotropic_harmonic_oscillator_3d":
            pot = AnisotropicHarmonicOscillator3D(
                mass=mass,
                omega_x=float(p.get("omega_x", 1.0)),
                omega_y=float(p.get("omega_y", 1.2)),
                omega_z=float(p.get("omega_z", 1.5)),
                unit_system=task.unit_system
            )
        elif task.model_name == "radial_coulomb_3d":
            pot = RadialCoulombSoftCore3D(
                strength=float(p.get("strength", 1.0)),
                softening=float(p.get("softening", 0.3)),
                unit_system=task.unit_system
            )
        else:
            raise ValueError(f"Unsupported 3D model '{task.model_name}'.")

        s_cfg = MultiDimensionalSolverConfig(
            num_eigenvalues=int(n.get("num_eigenvalues", 4)),
            accuracy_order=int(n.get("accuracy_order", 2)),
            tolerance=float(n.get("tolerance", 1e-7))
        )
        res = EigenvalueSolver3D(s_cfg).solve(grid, pot, mass=mass, hbar=hbar)
        obs = MultiDimensionalObservableEngine.analyze(res.wavefunctions[0], pot, mass=mass, hbar=hbar)
        ver = MultiDimensionalVerificationAdapter(
            profile=str(n.get("verification_profile", "standard"))  # type: ignore[arg-type]
        ).verify_result(task.model_name, res, model_params={"mass": mass, "hbar": hbar}, energy_tolerance=float(n.get("energy_tolerance", 0.25)))
        elapsed = time.perf_counter() - t0

        return {
            "task_id": task.task_id,
            "model_name": task.model_name,
            "dimensions": 3,
            "unit_system": task.unit_system,
            "succeeded": True,
            "execution_status": ExecutionStatus.COMPLETED.value,
            "verification_status": ver.status.value,
            "scalar_outputs": {
                "energies": [float(e) for e in res.energies],
                "ground_energy": float(res.energies[0]),
                "max_residual": float(res.max_residual),
                "kinetic_energy": obs.kinetic_energy,
                "potential_energy": obs.potential_energy,
                "total_energy": obs.total_energy,
                "degeneracies": res.degeneracies
            },
            "array_outputs": {
                "x": grid.x.copy(),
                "y": grid.y.copy(),
                "z": grid.z.copy(),
                "energies": res.energies.copy(),
                "ground_density": res.wavefunctions[0].probability_density.copy()
            },
            "analysis_summary": {
                "expectation_position": obs.expectation_position,
                "angular_momentum": obs.expectation_angular_momentum
            },
            "solver_info": {"engine": "EigenvalueSolver3D", "method": res.method_used, "matrix_dimension": res.matrix_dimension},
            "execution_time_seconds": float(elapsed),
            "verification_report": ver,
            "error_message": None,
            "raw_result": res
        }

    def execute_task(self, task: SimulationTask) -> Dict[str, Any]:
        SimulationConfigurationManager.assert_valid(task)
        if task.dimensions == 1:
            return self._execute_1d(task)
        if task.dimensions == 2:
            return self._execute_2d(task)
        return self._execute_3d(task)


class SimulationPipeline:
    """DAG collection of dependent SimulationTasks resolved and executed in topological order."""

    def __init__(self, name: str, tasks: Optional[Sequence[SimulationTask]] = None):
        self.name = str(name)
        self._tasks: List[SimulationTask] = list(tasks) if tasks is not None else []

    def add_task(self, task: SimulationTask) -> "SimulationPipeline":
        self._tasks.append(task)
        return self

    def ordered_tasks(self) -> List[SimulationTask]:
        return SimulationDependencyResolver.resolve(self._tasks)


class QuantumSimulationOrchestrator:
    """
    Unified high-level orchestrator for all 1D, 2D, and 3D quantum simulations,
    pipelines, caching, and result retrieval.
    """

    def __init__(
        self,
        enable_cache: bool = True,
        cache_size: int = 64
    ):
        self.enable_cache = bool(enable_cache)
        self.config_manager = SimulationConfigurationManager()
        self.execution_engine = SimulationExecutionEngine()
        self.result_manager = SimulationResultManager(cache_size=cache_size)

    def run_task(self, task: SimulationTask) -> Dict[str, Any]:
        self.config_manager.assert_valid(task)
        if self.enable_cache:
            cached = self.result_manager.get_cached(task)
            if cached is not None:
                cloned = dict(cached)
                cloned["task_id"] = task.task_id
                cloned["from_cache"] = True
                self.result_manager.store(task, cloned, cache_it=False)
                return cloned

        record = self.execution_engine.execute_task(task)
        record["from_cache"] = False
        record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        self.result_manager.store(task, record, cache_it=self.enable_cache)
        return record

    def run_pipeline(
        self,
        pipeline: SimulationPipeline,
        stop_on_failure: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        ordered = pipeline.ordered_tasks()
        outputs: Dict[str, Dict[str, Any]] = {}
        for task in ordered:
            try:
                rec = self.run_task(task)
            except Exception as exc:
                rec = {
                    "task_id": task.task_id,
                    "model_name": task.model_name,
                    "dimensions": task.dimensions,
                    "succeeded": False,
                    "execution_status": ExecutionStatus.FAILED.value,
                    "verification_status": VerificationStatus.FAILED.value,
                    "error_message": str(exc)
                }
            outputs[task.task_id] = rec
            if stop_on_failure and not rec.get("succeeded", False):
                break
        return outputs
