import math
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials.base import Potential
from schrodinger.optimization.optimization_engine import OptimizationEngine, OptimizationConfig
from .error_estimation import ErrorEstimationEngine


@dataclass
class GridConvergencePoint:
    """Numerical observable/eigenvalue recorded at spatial spacing dx."""
    num_points: int
    dx: float
    energy: float
    energy_error_vs_exact: Optional[float]
    wavefunction_l2_error: Optional[float]
    expectation_x: float
    expectation_x_error: Optional[float]


@dataclass
class GridConvergenceReport:
    """Grid convergence rates, discretization error estimate, and Richardson extrapolation."""
    state_index: int
    accuracy_order: int
    points: List[GridConvergencePoint]
    observed_order: Optional[float]
    log_log_regression_order: Optional[float]
    wavefunction_convergence_order: Optional[float]
    richardson_estimate: Optional[float]
    richardson_discretization_error: Optional[float]
    richardson_assumptions_satisfied: bool
    richardson_notes: str
    is_monotonically_converging: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StencilComparisonReport:
    """Comparison of 2nd-order vs. 4th-order finite-difference convergence on identical grids."""
    order_2_report: GridConvergenceReport
    order_4_report: GridConvergenceReport
    order_4_more_accurate_at_finest: bool
    finest_grid_error_ratio: Optional[float]


class ConvergenceAnalyzer:
    """
    Performs spatial grid refinement studies, finite-difference order comparisons,
    empirical convergence-order estimation, and Richardson extrapolation with
    explicit verification of asymptotic assumptions.
    """

    @staticmethod
    def richardson_extrapolation(
        f_coarse: float,
        f_medium: float,
        f_fine: float,
        refinement_ratio: float = 2.0,
        assumed_order: Optional[float] = None
    ) -> Tuple[Optional[float], Optional[float], Optional[float], bool, str]:
        """
        Applies three-grid Richardson extrapolation for nested grids with spacing
        h_0 = r^2 h, h_1 = r h, h_2 = h:
            p = log(|(f_medium - f_coarse) / (f_fine - f_medium)|) / log(r)
            f_Rich = (r^p * f_fine - f_medium) / (r^p - 1)
        Returns (f_rich, observed_p, est_disc_error, assumptions_satisfied, notes).
        """
        if refinement_ratio <= 1.0:
            raise ValueError(f"refinement_ratio must be > 1.0. Received: {refinement_ratio}")

        d1 = f_medium - f_coarse
        d2 = f_fine - f_medium

        if abs(d2) < 1e-15:
            return (
                float(f_fine),
                assumed_order,
                0.0,
                True,
                "Differences reached machine precision; fine-grid solution is already converged."
            )

        # Monotonicity check: errors must shrink with refinement and have consistent sign
        if abs(d2) >= abs(d1):
            return (
                None,
                None,
                abs(d2),
                False,
                f"Non-monotonic refinement (|f_fine - f_med|={abs(d2):.2e} >= |f_med - f_coarse|={abs(d1):.2e}); "
                "not in asymptotic regime for Richardson extrapolation."
            )

        observed_p = math.log(abs(d1) / abs(d2)) / math.log(refinement_ratio)
        if not math.isfinite(observed_p) or observed_p <= 0.1:
            return (
                None,
                observed_p if math.isfinite(observed_p) else None,
                abs(d2),
                False,
                f"Observed order p={observed_p:.3f} is outside valid positive asymptotic regime."
            )

        same_sign = (d1 * d2) > 0.0
        p_use = float(assumed_order) if assumed_order is not None else observed_p
        denom = (refinement_ratio ** p_use) - 1.0
        f_rich = float(((refinement_ratio ** p_use) * f_fine - f_medium) / denom)
        est_err = abs(f_rich - f_fine)

        if not same_sign:
            return (
                f_rich,
                float(observed_p),
                float(est_err),
                False,
                f"Oscillatory convergence detected (sign flip in differences); observed p={observed_p:.2f} unreliable."
            )

        return (
            f_rich,
            float(observed_p),
            float(est_err),
            True,
            f"Asymptotic monotonic convergence confirmed (r={refinement_ratio:.3g}, p={observed_p:.3f})."
        )

    @classmethod
    def analyze_grid_convergence(
        cls,
        potential: Potential,
        x_min: float,
        x_max: float,
        point_counts: Sequence[int],
        state_index: int = 0,
        mass: float = 1.0,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        exact_energy: Optional[float] = None,
        exact_wavefunction_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        exact_expectation_x: Optional[float] = None
    ) -> GridConvergenceReport:
        """Solves the TISE across increasing spatial resolutions and analyzes convergence."""
        counts = sorted(set(int(n) for n in point_counts))
        if len(counts) < 2:
            raise ValueError("Grid convergence analysis requires at least 2 distinct point counts.")

        opt = OptimizationEngine(
            OptimizationConfig(
                accuracy_order=accuracy_order,
                enable_cache=False,
                monitor_performance=False,
                run_stability_check=False
            )
        )

        pts: List[GridConvergencePoint] = []
        for n_pts in counts:
            grid = SpatialGrid(x_min, x_max, n_pts, boundary_condition=BoundaryCondition.DIRICHLET)
            res = opt.solve_system(
                grid, potential, num_eigenvalues=state_index + 1,
                mass=mass, hbar=hbar, unit_system=potential.unit_system
            )
            e_num = float(res.energies[state_index])
            wf = res.wavefunctions[state_index]
            exp_x = float(wf.expectation_x)

            e_err = abs(e_num - exact_energy) if exact_energy is not None else None
            wf_l2: Optional[float] = None
            if exact_wavefunction_fn is not None:
                psi_ref = exact_wavefunction_fn(grid.grid)
                wf_metrics = ErrorEstimationEngine.compute_function_metrics(
                    grid.grid, wf.psi, psi_ref, align_phase=True
                )
                wf_l2 = wf_metrics.continuous_l2_error

            ex_err = abs(exp_x - exact_expectation_x) if exact_expectation_x is not None else None
            pts.append(
                GridConvergencePoint(
                    num_points=n_pts,
                    dx=grid.dx,
                    energy=e_num,
                    energy_error_vs_exact=e_err,
                    wavefunction_l2_error=wf_l2,
                    expectation_x=exp_x,
                    expectation_x_error=ex_err
                )
            )

        # Log-log regression order against exact reference if provided
        reg_order: Optional[float] = None
        if exact_energy is not None:
            dxs = np.array([p.dx for p in pts], dtype=np.float64)
            errs = np.array([p.energy_error_vs_exact for p in pts], dtype=np.float64)
            valid = (dxs > 0) & (errs > 1e-14)
            if np.sum(valid) >= 2:
                slope, _ = np.polyfit(np.log(dxs[valid]), np.log(errs[valid]), 1)
                reg_order = float(slope)

        wf_order: Optional[float] = None
        if exact_wavefunction_fn is not None:
            dxs = np.array([p.dx for p in pts], dtype=np.float64)
            w_errs = np.array([p.wavefunction_l2_error for p in pts], dtype=np.float64)
            valid_w = (dxs > 0) & (w_errs > 1e-14)
            if np.sum(valid_w) >= 2:
                slope_w, _ = np.polyfit(np.log(dxs[valid_w]), np.log(w_errs[valid_w]), 1)
                wf_order = float(slope_w)

        # Three-grid Richardson extrapolation on the three finest grids
        rich_est: Optional[float] = None
        obs_order: Optional[float] = None
        rich_err: Optional[float] = None
        rich_ok = False
        rich_notes = "At least 3 grid resolutions are required for Richardson extrapolation."

        if len(pts) >= 3:
            p0, p1, p2 = pts[-3], pts[-2], pts[-1]
            r1 = p0.dx / p1.dx
            r2 = p1.dx / p2.dx
            if abs(r1 - r2) / max(r1, r2) <= 0.05:
                r_avg = 0.5 * (r1 + r2)
                rich_est, obs_order, rich_err, rich_ok, rich_notes = cls.richardson_extrapolation(
                    p0.energy, p1.energy, p2.energy, refinement_ratio=r_avg
                )
            else:
                rich_notes = (
                    f"Non-uniform grid refinement ratios (r1={r1:.3f}, r2={r2:.3f}); "
                    "constant-ratio Richardson formula requires matching refinement ratios."
                )

        if exact_energy is not None:
            e_errs = [p.energy_error_vs_exact for p in pts]
            is_mono = all(e_errs[i] <= e_errs[i - 1] * (1.0 + 1e-9) for i in range(1, len(e_errs)))  # type: ignore[operator]
        elif len(pts) >= 3:
            diffs = [abs(pts[i].energy - pts[i - 1].energy) for i in range(1, len(pts))]
            is_mono = all(diffs[i] <= diffs[i - 1] * (1.0 + 1e-9) for i in range(1, len(diffs)))
        else:
            is_mono = True

        return GridConvergenceReport(
            state_index=int(state_index),
            accuracy_order=int(accuracy_order),
            points=pts,
            observed_order=obs_order,
            log_log_regression_order=reg_order,
            wavefunction_convergence_order=wf_order,
            richardson_estimate=rich_est,
            richardson_discretization_error=rich_err,
            richardson_assumptions_satisfied=rich_ok,
            richardson_notes=rich_notes,
            is_monotonically_converging=is_mono
        )

    @classmethod
    def compare_finite_difference_orders(
        cls,
        potential: Potential,
        x_min: float,
        x_max: float,
        point_counts: Sequence[int],
        state_index: int = 0,
        mass: float = 1.0,
        hbar: float = 1.0,
        exact_energy: Optional[float] = None
    ) -> StencilComparisonReport:
        """Compares 2nd-order vs. 4th-order finite-difference discretization convergence."""
        rep2 = cls.analyze_grid_convergence(
            potential, x_min, x_max, point_counts,
            state_index=state_index, mass=mass, hbar=hbar,
            accuracy_order=2, exact_energy=exact_energy
        )
        rep4 = cls.analyze_grid_convergence(
            potential, x_min, x_max, point_counts,
            state_index=state_index, mass=mass, hbar=hbar,
            accuracy_order=4, exact_energy=exact_energy
        )

        err2 = rep2.points[-1].energy_error_vs_exact
        err4 = rep4.points[-1].energy_error_vs_exact
        if err2 is not None and err4 is not None:
            better = err4 <= err2
            ratio = float(err2 / err4) if err4 > 1e-15 else None
        else:
            better = (rep4.richardson_discretization_error or 0.0) <= (rep2.richardson_discretization_error or float("inf"))
            ratio = None

        return StencilComparisonReport(
            order_2_report=rep2,
            order_4_report=rep4,
            order_4_more_accurate_at_finest=better,
            finest_grid_error_ratio=ratio
        )
