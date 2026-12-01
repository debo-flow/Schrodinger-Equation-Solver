"""
Adaptive Eigenvalue Solver Orchestration, Multi-State Convergence Analyzer,
Resource-Limited Simulation Controller, and High-Level `AdaptiveMeshRefinementEngine`.

Stopping criteria distinguish explicitly between genuine numerical convergence and
termination due to resource caps:
  - CONVERGED
  - CONVERGED_WITH_WARNINGS
  - MAX_ITERATIONS_REACHED
  - MAX_ELEMENTS_REACHED
  - MAX_REFINEMENT_LEVEL_REACHED
  - NOT_CONVERGED
  - FAILED
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import time
import tracemalloc
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import (
    InvalidGridError,
    InvalidPhysicalParameterError,
    ResourceLimitError
)
from schrodinger.fem.assembly import FEMHamiltonian, FEMPotentialLike
from schrodinger.fem.quadrature import FEMQuadratureEngine
from schrodinger.fem.solver import FEMEigenvalueResult, FEMGeneralizedEigenvalueSolver, FEMSolverConfig
from schrodinger.logging_config import emit_numerical_warning, get_logger
from schrodinger.numerical.grid import BoundaryCondition, Precision
from .grid import AdaptiveGrid, GridManager, GridQualityReport, validate_spectral_grid_compatibility
from .fdm import NonUniformFDMResult, NonUniformFDMSolver
from .indicators import ErrorIndicatorKind, FEMErrorEstimator, LocalErrorEstimator, LocalErrorReport
from .refinement import (
    CoarseningConfig,
    MarkingConfig,
    MeshCoarseningManager,
    MeshRefinementManager,
    RefinementMarker,
    RefinementStrategy
)
from .transfer import TransferErrorReport, WavefunctionTransferEngine


_logger = get_logger("adaptive.solver")
AdaptiveBackend = Literal["fem", "fdm"]


class ConvergenceStatus(Enum):
    CONVERGED = "CONVERGED"
    CONVERGED_WITH_WARNINGS = "CONVERGED_WITH_WARNINGS"
    MAX_ITERATIONS_REACHED = "MAX_ITERATIONS_REACHED"
    MAX_ELEMENTS_REACHED = "MAX_ELEMENTS_REACHED"
    MAX_REFINEMENT_LEVEL_REACHED = "MAX_REFINEMENT_LEVEL_REACHED"
    NOT_CONVERGED = "NOT_CONVERGED"
    FAILED = "FAILED"


@dataclass
class AdaptiveSolverConfig:
    """Complete configuration for adaptive eigenvalue refinement and stopping criteria."""
    backend: AdaptiveBackend = "fem"
    fem_order: Literal[1, 2] = 2
    num_eigenvalues: int = 3
    target_states: Optional[Tuple[int, ...]] = None  # None -> refine for all `num_eigenvalues` states
    indicator_kind: ErrorIndicatorKind = ErrorIndicatorKind.FEM_RESIDUAL_AND_JUMP
    marking: MarkingConfig = field(default_factory=MarkingConfig)
    coarsening: CoarseningConfig = field(default_factory=CoarseningConfig)
    enforce_2_to_1_balance: bool = True
    energy_abs_tolerance: float = 1e-5
    energy_rel_tolerance: float = 1e-5
    global_error_tolerance: Optional[float] = None
    wavefunction_tolerance: Optional[float] = None
    max_iterations: int = 10
    min_iterations: int = 1
    max_memory_mb: float = 512.0
    solver_tolerance: float = 1e-10
    require_all_active_criteria: bool = False  # If True, all specified tolerances must hold simultaneously

    def __post_init__(self) -> None:
        if self.backend not in ("fem", "fdm"):
            raise InvalidPhysicalParameterError(
                f"AdaptiveSolverConfig.backend must be 'fem' or 'fdm'. Received: '{self.backend}'. "
                "Fourier spectral methods require uniform periodic grids and are incompatible with AMR."
            )
        if self.fem_order not in (1, 2):
            raise InvalidPhysicalParameterError(f"fem_order must be 1 or 2. Received: {self.fem_order}.")
        if self.num_eigenvalues < 1:
            raise InvalidPhysicalParameterError("num_eigenvalues must be >= 1.")
        if self.max_iterations < 1:
            raise InvalidPhysicalParameterError("max_iterations must be >= 1.")
        if self.energy_abs_tolerance <= 0.0 or self.energy_rel_tolerance <= 0.0:
            raise InvalidPhysicalParameterError("Energy convergence tolerances must be > 0.")
        if self.max_memory_mb <= 0.0:
            raise InvalidPhysicalParameterError("max_memory_mb must be > 0.")
        if self.target_states is not None:
            for s in self.target_states:
                if s < 0 or s >= self.num_eigenvalues:
                    raise InvalidPhysicalParameterError(
                        f"target_states index {s} out of range [0, {self.num_eigenvalues - 1}]."
                    )


@dataclass
class RefinementHistoryEntry:
    """Telemetry snapshot recorded at every AMR iteration."""
    iteration: int
    num_cells: int
    num_dofs: int
    h_min: float
    h_max: float
    max_level: int
    energies: List[float]
    max_energy_abs_change: Optional[float]
    max_energy_rel_change: Optional[float]
    max_wf_l2_change: Optional[float]
    global_error_estimate: float
    max_local_indicator: float
    max_residual: float
    max_normalization_error: float
    cells_refined: int
    cells_coarsened: int
    iteration_seconds: float
    peak_memory_mb: float
    transfer_max_l2_error: Optional[float] = None


@dataclass
class AdaptiveEigenvalueResult:
    """Final adaptive solution, full refinement history, and explicit convergence diagnosis."""
    status: ConvergenceStatus
    backend: AdaptiveBackend
    final_grid: AdaptiveGrid
    initial_grid: AdaptiveGrid
    energies: np.ndarray
    raw_result: Union[FEMEigenvalueResult, NonUniformFDMResult]
    final_error_report: LocalErrorReport
    final_quality_report: GridQualityReport
    history: List[RefinementHistoryEntry]
    total_iterations: int
    total_elapsed_seconds: float
    peak_memory_mb: float
    termination_reason: str
    warnings: List[str] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.status in (ConvergenceStatus.CONVERGED, ConvergenceStatus.CONVERGED_WITH_WARNINGS)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "converged": self.converged,
            "backend": self.backend,
            "total_iterations": self.total_iterations,
            "initial_cells": self.initial_grid.num_cells,
            "final_cells": self.final_grid.num_cells,
            "final_max_level": self.final_grid.max_level,
            "energies": [float(e) for e in self.energies],
            "global_error_estimate": self.final_error_report.global_estimate,
            "total_elapsed_seconds": self.total_elapsed_seconds,
            "peak_memory_mb": self.peak_memory_mb,
            "termination_reason": self.termination_reason,
            "warnings": list(self.warnings),
            "history": [asdict(h) for h in self.history]
        }


class AdaptiveConvergenceAnalyzer:
    """Evaluates multi-state energy, global error, and wavefunction convergence criteria."""

    @staticmethod
    def evaluate_step(
        energies_new: np.ndarray,
        energies_old: Optional[np.ndarray],
        target_indices: Tuple[int, ...],
        global_error_estimate: float,
        wf_l2_change: Optional[float],
        config: AdaptiveSolverConfig
    ) -> Tuple[bool, Optional[float], Optional[float], str]:
        if energies_old is None:
            return False, None, None, "Initial mesh solve completed; no prior iteration for delta check."

        idx = np.asarray(target_indices, dtype=np.int64)
        e_new = energies_new[idx]
        e_old = energies_old[idx]
        abs_diff = float(np.max(np.abs(e_new - e_old)))
        rel_diff = float(np.max(np.abs(e_new - e_old) / np.maximum(np.abs(e_new), 1e-12)))

        energy_ok = (abs_diff <= config.energy_abs_tolerance) or (rel_diff <= config.energy_rel_tolerance)
        checks = [energy_ok]
        reasons = []
        if energy_ok:
            reasons.append(f"energy delta (abs={abs_diff:.2e}, rel={rel_diff:.2e})")

        if config.global_error_tolerance is not None:
            g_ok = (global_error_estimate <= config.global_error_tolerance)
            checks.append(g_ok)
            if g_ok:
                reasons.append(f"global estimator ({global_error_estimate:.2e})")

        if config.wavefunction_tolerance is not None and wf_l2_change is not None:
            w_ok = (wf_l2_change <= config.wavefunction_tolerance)
            checks.append(w_ok)
            if w_ok:
                reasons.append(f"wavefunction L2 delta ({wf_l2_change:.2e})")

        converged = all(checks) if config.require_all_active_criteria else (energy_ok and all(checks))
        if converged:
            return True, abs_diff, rel_diff, "Converged on " + ", ".join(reasons) + "."
        return False, abs_diff, rel_diff, f"Not yet converged (abs_dE={abs_diff:.2e}, rel_dE={rel_diff:.2e})."


class AdaptiveEigenvalueSolver:
    """
    Executes the full 12-step Adaptive Mesh Refinement loop for 1D FEM (P1/P2)
    and 1D Non-Uniform FDM stationary Schrödinger problems.
    """

    def __init__(self, config: Optional[AdaptiveSolverConfig] = None):
        self.config = config if config is not None else AdaptiveSolverConfig()

    def _solve_single_level(
        self,
        grid: AdaptiveGrid,
        potential: FEMPotentialLike,
        mass: float,
        unit_system: Literal["dimensionless", "si"],
        hbar: Optional[float]
    ) -> Union[FEMEigenvalueResult, NonUniformFDMResult]:
        if self.config.backend == "fem":
            mesh = grid.to_fem_mesh(order=self.config.fem_order)
            ham = FEMHamiltonian(
                mesh=mesh,
                potential=potential,
                mass=mass,
                unit_system=unit_system,
                hbar=hbar,
                boundary_condition=grid.boundary_condition
            )
            return FEMGeneralizedEigenvalueSolver(
                FEMSolverConfig(
                    num_eigenvalues=self.config.num_eigenvalues,
                    tolerance=self.config.solver_tolerance
                )
            ).solve(ham)

        return NonUniformFDMSolver.solve(
            grid=grid,
            potential=potential,
            num_eigenvalues=self.config.num_eigenvalues,
            mass=mass,
            unit_system=unit_system,
            hbar=hbar,
            boundary_condition=grid.boundary_condition,
            tolerance=self.config.solver_tolerance
        )

    def _compute_error_report(
        self,
        grid: AdaptiveGrid,
        result: Union[FEMEigenvalueResult, NonUniformFDMResult],
        potential: FEMPotentialLike,
        target_indices: Tuple[int, ...]
    ) -> LocalErrorReport:
        kind = self.config.indicator_kind
        if isinstance(result, FEMEigenvalueResult):
            selected_wfs = [result.wavefunctions[i] for i in target_indices]
            if kind in (
                ErrorIndicatorKind.FEM_RESIDUAL_AND_JUMP,
                ErrorIndicatorKind.FEM_ELEMENT_RESIDUAL,
                ErrorIndicatorKind.FEM_GRADIENT_JUMP
            ):
                return FEMErrorEstimator.estimate_fem_error(selected_wfs, potential, mode=kind)
            # Heuristic indicators evaluated on vertex nodal values
            nodal_states = [wf.evaluate(grid.x.astype(np.float64)) for wf in selected_wfs]
            if kind == ErrorIndicatorKind.DENSITY_GRADIENT_HEURISTIC:
                return LocalErrorEstimator.probability_density_variation(grid, nodal_states, state_indices=target_indices)
            if kind == ErrorIndicatorKind.POTENTIAL_VARIATION_HEURISTIC:
                return LocalErrorEstimator.potential_variation(grid, potential)
            return LocalErrorEstimator.wavefunction_curvature(grid, nodal_states, state_indices=target_indices)

        # Non-uniform FDM backend: use curvature, density variation, or potential variation
        selected_arrs = [result.wavefunctions[i] for i in target_indices]
        if kind == ErrorIndicatorKind.DENSITY_GRADIENT_HEURISTIC:
            return LocalErrorEstimator.probability_density_variation(grid, selected_arrs, state_indices=target_indices)
        if kind == ErrorIndicatorKind.POTENTIAL_VARIATION_HEURISTIC:
            return LocalErrorEstimator.potential_variation(grid, potential)
        return LocalErrorEstimator.wavefunction_curvature(grid, selected_arrs, state_indices=target_indices)

    @staticmethod
    def _wavefunction_step_delta(
        prev_transferred: Optional[List[Any]],
        curr_result: Union[FEMEigenvalueResult, NonUniformFDMResult],
        grid: AdaptiveGrid,
        target_indices: Tuple[int, ...]
    ) -> Optional[float]:
        if prev_transferred is None:
            return None
        max_delta = 0.0
        if isinstance(curr_result, FEMEigenvalueResult):
            mesh = curr_result.wavefunctions[0].mesh
            for idx, prev_wf in zip(target_indices, prev_transferred):
                curr_wf = curr_result.wavefunctions[idx]
                ov = curr_wf.overlap(prev_wf)
                phase = (ov / abs(ov)) if abs(ov) > 1e-15 else 1.0
                diff_sq = float(np.real(FEMQuadratureEngine.integrate_mesh(
                    lambda x_q: np.abs(curr_wf.evaluate(x_q) - phase * prev_wf.evaluate(x_q)) ** 2,
                    mesh,
                    order=4
                )))
                max_delta = max(max_delta, math.sqrt(max(0.0, diff_sq)))
        else:
            w = grid.dual_weights.astype(np.float64)
            for idx, prev_arr in zip(target_indices, prev_transferred):
                curr_arr = curr_result.wavefunctions[idx]
                ov = complex(np.sum(w * np.conj(curr_arr) * prev_arr))
                phase = (ov / abs(ov)) if abs(ov) > 1e-15 else 1.0
                delta = grid.norm(curr_arr - phase * prev_arr)
                max_delta = max(max_delta, delta)
        return float(max_delta)

    def solve(
        self,
        initial_grid: AdaptiveGrid,
        potential: FEMPotentialLike,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ) -> AdaptiveEigenvalueResult:
        """Runs the complete AMR loop with resource guards and structured convergence reporting."""
        cfg = self.config
        target_indices = (
            cfg.target_states if cfg.target_states is not None
            else tuple(range(cfg.num_eigenvalues))
        )

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        t_start = time.perf_counter()
        grid = initial_grid
        history: List[RefinementHistoryEntry] = []
        warnings_list: List[str] = []

        prev_energies: Optional[np.ndarray] = None
        prev_transferred: Optional[List[Any]] = None
        last_transfer_err: Optional[float] = None
        status = ConvergenceStatus.MAX_ITERATIONS_REACHED
        termination_reason = f"Reached max_iterations ({cfg.max_iterations}) without satisfying convergence criteria."
        curr_result: Optional[Union[FEMEigenvalueResult, NonUniformFDMResult]] = None
        err_report: Optional[LocalErrorReport] = None

        try:
            for iteration in range(1, cfg.max_iterations + 1):
                t_it = time.perf_counter()
                curr_result = self._solve_single_level(grid, potential, mass=mass, unit_system=unit_system, hbar=hbar)
                err_report = self._compute_error_report(grid, curr_result, potential, target_indices)

                wf_delta = self._wavefunction_step_delta(prev_transferred, curr_result, grid, target_indices)
                is_conv, abs_de, rel_de, conv_msg = AdaptiveConvergenceAnalyzer.evaluate_step(
                    energies_new=curr_result.energies,
                    energies_old=prev_energies,
                    target_indices=target_indices,
                    global_error_estimate=err_report.global_estimate,
                    wf_l2_change=wf_delta,
                    config=cfg
                )

                _, peak_b = tracemalloc.get_traced_memory()
                peak_mb = float(peak_b / (1024.0 ** 2))
                num_dofs = curr_result.num_dofs if isinstance(curr_result, FEMEigenvalueResult) else grid.num_nodes

                # Check stopping on convergence (after min_iterations)
                if is_conv and iteration > cfg.min_iterations:
                    history.append(RefinementHistoryEntry(
                        iteration=iteration,
                        num_cells=grid.num_cells,
                        num_dofs=num_dofs,
                        h_min=grid.h_min,
                        h_max=grid.h_max,
                        max_level=grid.max_level,
                        energies=[float(e) for e in curr_result.energies],
                        max_energy_abs_change=abs_de,
                        max_energy_rel_change=rel_de,
                        max_wf_l2_change=wf_delta,
                        global_error_estimate=err_report.global_estimate,
                        max_local_indicator=err_report.max_indicator,
                        max_residual=curr_result.max_residual,
                        max_normalization_error=curr_result.max_normalization_error,
                        cells_refined=0,
                        cells_coarsened=0,
                        iteration_seconds=float(time.perf_counter() - t_it),
                        peak_memory_mb=peak_mb,
                        transfer_max_l2_error=last_transfer_err
                    ))
                    q_rep = grid.quality_report()
                    warnings_list.extend(q_rep.warnings)
                    if isinstance(curr_result, FEMEigenvalueResult):
                        warnings_list.extend(curr_result.warnings)
                    status = (
                        ConvergenceStatus.CONVERGED_WITH_WARNINGS
                        if warnings_list else ConvergenceStatus.CONVERGED
                    )
                    termination_reason = conv_msg
                    break

                # Memory guardrail
                if peak_mb > cfg.max_memory_mb:
                    msg = f"AMR memory usage ({peak_mb:.1f} MB) exceeded max_memory_mb ({cfg.max_memory_mb:.1f} MB)."
                    warnings_list.append(msg)
                    emit_numerical_warning(msg)
                    status = ConvergenceStatus.NOT_CONVERGED
                    termination_reason = msg
                    history.append(RefinementHistoryEntry(
                        iteration=iteration, num_cells=grid.num_cells, num_dofs=num_dofs,
                        h_min=grid.h_min, h_max=grid.h_max, max_level=grid.max_level,
                        energies=[float(e) for e in curr_result.energies],
                        max_energy_abs_change=abs_de, max_energy_rel_change=rel_de,
                        max_wf_l2_change=wf_delta, global_error_estimate=err_report.global_estimate,
                        max_local_indicator=err_report.max_indicator, max_residual=curr_result.max_residual,
                        max_normalization_error=curr_result.max_normalization_error,
                        cells_refined=0, cells_coarsened=0,
                        iteration_seconds=float(time.perf_counter() - t_it),
                        peak_memory_mb=peak_mb, transfer_max_l2_error=last_transfer_err
                    ))
                    break

                # If this is the final allowed iteration, record and stop without mutating the final grid
                if iteration == cfg.max_iterations:
                    history.append(RefinementHistoryEntry(
                        iteration=iteration, num_cells=grid.num_cells, num_dofs=num_dofs,
                        h_min=grid.h_min, h_max=grid.h_max, max_level=grid.max_level,
                        energies=[float(e) for e in curr_result.energies],
                        max_energy_abs_change=abs_de, max_energy_rel_change=rel_de,
                        max_wf_l2_change=wf_delta, global_error_estimate=err_report.global_estimate,
                        max_local_indicator=err_report.max_indicator, max_residual=curr_result.max_residual,
                        max_normalization_error=curr_result.max_normalization_error,
                        cells_refined=0, cells_coarsened=0,
                        iteration_seconds=float(time.perf_counter() - t_it),
                        peak_memory_mb=peak_mb, transfer_max_l2_error=last_transfer_err
                    ))
                    status = ConvergenceStatus.MAX_ITERATIONS_REACHED
                    termination_reason = (
                        f"Reached max_iterations ({cfg.max_iterations}) before meeting tolerances "
                        f"(last abs_dE={abs_de if abs_de is not None else float('nan'):.2e})."
                    )
                    warnings_list.append(termination_reason)
                    break

                # Mark cells for refinement and optional coarsening
                decision = RefinementMarker.mark(grid, err_report, cfg.marking, potential=potential)
                n_refined = int(decision.cells_to_refine.size)
                next_grid = grid
                n_coarsened = 0

                if n_refined > 0:
                    next_grid = MeshRefinementManager.refine(
                        grid,
                        decision.cells_to_refine,
                        enforce_balance=cfg.enforce_2_to_1_balance,
                        max_cells=cfg.marking.max_cells
                    )
                if cfg.coarsening.enabled and next_grid.num_cells == grid.num_cells:
                    next_grid, n_coarsened = MeshCoarseningManager.coarsen(
                        grid, err_report, cfg.coarsening, exclude_cells=decision.cells_to_refine
                    )

                history.append(RefinementHistoryEntry(
                    iteration=iteration,
                    num_cells=grid.num_cells,
                    num_dofs=num_dofs,
                    h_min=grid.h_min,
                    h_max=grid.h_max,
                    max_level=grid.max_level,
                    energies=[float(e) for e in curr_result.energies],
                    max_energy_abs_change=abs_de,
                    max_energy_rel_change=rel_de,
                    max_wf_l2_change=wf_delta,
                    global_error_estimate=err_report.global_estimate,
                    max_local_indicator=err_report.max_indicator,
                    max_residual=curr_result.max_residual,
                    max_normalization_error=curr_result.max_normalization_error,
                    cells_refined=int(next_grid.num_cells - grid.num_cells) if n_refined > 0 else 0,
                    cells_coarsened=n_coarsened,
                    iteration_seconds=float(time.perf_counter() - t_it),
                    peak_memory_mb=peak_mb,
                    transfer_max_l2_error=last_transfer_err
                ))

                # Determine if refinement stopped due to resource caps or empty marking
                if next_grid.num_cells == grid.num_cells and n_coarsened == 0:
                    if decision.blocked_by_max_cells:
                        status = ConvergenceStatus.MAX_ELEMENTS_REACHED
                        termination_reason = f"Reached max_cells limit ({cfg.marking.max_cells}) prior to convergence."
                    elif decision.blocked_by_max_level > 0 or decision.blocked_by_min_size > 0:
                        status = ConvergenceStatus.MAX_REFINEMENT_LEVEL_REACHED
                        termination_reason = (
                            f"Refinement blocked by max_refinement_level ({cfg.marking.max_refinement_level}) "
                            f"or min_cell_size ({cfg.marking.min_cell_size:.1e})."
                        )
                    else:
                        status = ConvergenceStatus.NOT_CONVERGED
                        termination_reason = "No cells marked for refinement/coarsening, but convergence tolerance not reached."
                    warnings_list.append(termination_reason)
                    break

                # Transfer target eigenstates onto `next_grid` for convergence delta tracking
                transfer_errs: List[float] = []
                transferred_states: List[Any] = []
                if isinstance(curr_result, FEMEigenvalueResult):
                    next_mesh = next_grid.to_fem_mesh(order=cfg.fem_order)
                    t_method = "l2_project" if next_grid.num_cells < grid.num_cells else "interpolate"
                    for s_idx in target_indices:
                        wf_t, t_rep = WavefunctionTransferEngine.transfer_fem(
                            curr_result.wavefunctions[s_idx],
                            next_mesh,
                            method=t_method,  # type: ignore[arg-type]
                            boundary_condition=next_grid.boundary_condition
                        )
                        transferred_states.append(wf_t)
                        transfer_errs.append(t_rep.l2_transfer_error)
                else:
                    for s_idx in target_indices:
                        arr_t, t_rep = WavefunctionTransferEngine.transfer_grid_wavefunction(
                            grid, curr_result.wavefunctions[s_idx], next_grid, method="cubic"
                        )
                        transferred_states.append(arr_t)
                        transfer_errs.append(t_rep.l2_transfer_error)

                last_transfer_err = float(max(transfer_errs)) if transfer_errs else 0.0
                prev_transferred = transferred_states
                prev_energies = curr_result.energies.copy()
                grid = next_grid

        except Exception as exc:
            if not was_tracing:
                tracemalloc.stop()
            _logger.error("Adaptive eigenvalue solver failed: %s", exc)
            raise

        _, final_peak_b = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        assert curr_result is not None and err_report is not None
        return AdaptiveEigenvalueResult(
            status=status,
            backend=cfg.backend,
            final_grid=grid,
            initial_grid=initial_grid,
            energies=curr_result.energies,
            raw_result=curr_result,
            final_error_report=err_report,
            final_quality_report=grid.quality_report(),
            history=history,
            total_iterations=len(history),
            total_elapsed_seconds=float(time.perf_counter() - t_start),
            peak_memory_mb=float(final_peak_b / (1024.0 ** 2)),
            termination_reason=termination_reason,
            warnings=warnings_list
        )


class AdaptiveSimulationController:
    """High-level controller combining initial grid generation, potential-aware seeding, and AMR solving."""

    @staticmethod
    def run_adaptive_simulation(
        x_min: float,
        x_max: float,
        potential: FEMPotentialLike,
        initial_cells: int = 16,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        protected_nodes: Optional[Sequence[float]] = None,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        config: Optional[AdaptiveSolverConfig] = None
    ) -> AdaptiveEigenvalueResult:
        if protected_nodes:
            pts = np.linspace(float(x_min), float(x_max), int(initial_cells) + 1)
            for p in protected_nodes:
                pf = float(p)
                if x_min < pf < x_max:
                    idx = int(np.argmin(np.abs(pts[1:-1] - pf))) + 1
                    pts[idx] = pf
            pts = np.unique(np.round(pts, 12))
            pts[0], pts[-1] = float(x_min), float(x_max)
            init_grid = AdaptiveGrid(pts, boundary_condition=boundary_condition, protected_nodes=protected_nodes)
        else:
            init_grid = GridManager.create_uniform(x_min, x_max, initial_cells, boundary_condition=boundary_condition)

        solver = AdaptiveEigenvalueSolver(config=config)
        return solver.solve(init_grid, potential, mass=mass, unit_system=unit_system, hbar=hbar)


class AdaptiveMeshRefinementEngine:
    """Unified public facade for Milestone 28 Adaptive Mesh Refinement & Non-Uniform Grid Engine."""

    grids = GridManager
    transfer = WavefunctionTransferEngine
    indicators = LocalErrorEstimator
    fem_indicators = FEMErrorEstimator

    @staticmethod
    def validate_spectral_compatibility(grid: Any) -> Any:
        return validate_spectral_grid_compatibility(grid)

    @staticmethod
    def solve_adaptive(
        x_min: float,
        x_max: float,
        potential: FEMPotentialLike,
        initial_cells: int = 16,
        num_eigenvalues: int = 3,
        backend: AdaptiveBackend = "fem",
        fem_order: Literal[1, 2] = 2,
        strategy: RefinementStrategy = RefinementStrategy.DORFLER_BULK,
        energy_tolerance: float = 1e-5,
        max_iterations: int = 10,
        max_cells: int = 400,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        protected_nodes: Optional[Sequence[float]] = None,
        mass: float = 1.0,
        hbar: Optional[float] = None,
        enable_coarsening: bool = False
    ) -> AdaptiveEigenvalueResult:
        cfg = AdaptiveSolverConfig(
            backend=backend,
            fem_order=fem_order,
            num_eigenvalues=num_eigenvalues,
            marking=MarkingConfig(strategy=strategy, max_cells=max_cells),
            coarsening=CoarseningConfig(enabled=enable_coarsening),
            energy_abs_tolerance=energy_tolerance,
            energy_rel_tolerance=energy_tolerance,
            max_iterations=max_iterations
        )
        return AdaptiveSimulationController.run_adaptive_simulation(
            x_min=x_min,
            x_max=x_max,
            potential=potential,
            initial_cells=initial_cells,
            boundary_condition=boundary_condition,
            protected_nodes=protected_nodes,
            mass=mass,
            hbar=hbar,
            config=cfg
        )
