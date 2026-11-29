from dataclasses import dataclass, field, asdict
import math
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize, differential_evolution, least_squares


OptimizerMethod = Literal[
    "Nelder-Mead",
    "Powell",
    "BFGS",
    "L-BFGS-B",
    "differential_evolution",
    "least_squares"
]


@dataclass
class OptimizationHistoryPoint:
    evaluation: int
    parameters: List[float]
    objective_value: float


@dataclass
class ScientificOptimizationResult:
    """Structured scientific optimization output with convergence diagnostics and scope caveat."""
    method: str
    parameter_names: List[str]
    optimal_parameters: Dict[str, float]
    optimal_vector: np.ndarray
    initial_objective: float
    optimal_objective: float
    converged: bool
    num_evaluations: int
    iterations: int
    elapsed_seconds: float
    bounds_satisfied: bool
    optimality_scope: str
    message: str
    history: List[OptimizationHistoryPoint] = field(default_factory=list)
    seed: Optional[int] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "parameter_names": self.parameter_names,
            "optimal_parameters": self.optimal_parameters,
            "initial_objective": self.initial_objective,
            "optimal_objective": self.optimal_objective,
            "converged": self.converged,
            "num_evaluations": self.num_evaluations,
            "iterations": self.iterations,
            "elapsed_seconds": self.elapsed_seconds,
            "bounds_satisfied": self.bounds_satisfied,
            "optimality_scope": self.optimality_scope,
            "message": self.message,
            "seed": self.seed
        }


class ScientificParameterOptimizer:
    """
    General-purpose parameter optimization engine for quantum simulations supporting:
      - Nelder-Mead, Powell (derivative-free local)
      - BFGS, L-BFGS-B (gradient-based local)
      - differential_evolution (bounded stochastic global search)
      - least_squares (bounded residual fitting / calibration)
      - Weighted multi-objective scalarization

    Does NOT assume differentiability and never claims an unproven global optimum.
    """

    SUPPORTED_METHODS = {
        "Nelder-Mead", "Powell", "BFGS", "L-BFGS-B",
        "differential_evolution", "least_squares"
    }

    @staticmethod
    def _validate_bounds(
        dim: int,
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]]
    ) -> Optional[List[Tuple[Optional[float], Optional[float]]]]:
        if bounds is None:
            return None
        if len(bounds) != dim:
            raise ValueError(f"bounds length ({len(bounds)}) must match parameter dimension ({dim}).")
        cleaned: List[Tuple[Optional[float], Optional[float]]] = []
        for idx, (lo, hi) in enumerate(bounds):
            if lo is not None and hi is not None and hi <= lo:
                raise ValueError(f"Invalid bound on parameter {idx}: ({lo}, {hi}).")
            cleaned.append((float(lo) if lo is not None else None, float(hi) if hi is not None else None))
        return cleaned

    @staticmethod
    def _check_bounds_satisfied(
        x: np.ndarray,
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]],
        tol: float = 1e-8
    ) -> bool:
        if bounds is None:
            return True
        for val, (lo, hi) in zip(x, bounds):
            if lo is not None and val < lo - tol:
                return False
            if hi is not None and val > hi + tol:
                return False
        return True

    @classmethod
    def optimize(
        cls,
        objective_fn: Callable[[np.ndarray], float],
        initial_params: Sequence[float],
        parameter_names: Optional[Sequence[str]] = None,
        method: OptimizerMethod = "Nelder-Mead",
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
        tolerance: float = 1e-6,
        max_iterations: int = 200,
        seed: Optional[int] = 42
    ) -> ScientificOptimizationResult:
        if method not in cls.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported optimizer '{method}'. Supported: {sorted(cls.SUPPORTED_METHODS)}")
        if method == "least_squares":
            raise ValueError("Use ScientificParameterOptimizer.fit_least_squares() for residual-vector fitting.")

        x0 = np.asarray(initial_params, dtype=np.float64).ravel()
        if x0.size == 0 or not np.all(np.isfinite(x0)):
            raise ValueError("initial_params must be a non-empty finite 1D sequence.")
        dim = int(x0.size)
        names = list(parameter_names) if parameter_names is not None else [f"p_{i}" for i in range(dim)]
        if len(names) != dim:
            raise ValueError("parameter_names length must match initial_params length.")
        val_bounds = cls._validate_bounds(dim, bounds)

        history: List[OptimizationHistoryPoint] = []
        eval_counter = [0]

        def _safe_objective(x_vec: np.ndarray) -> float:
            eval_counter[0] += 1
            try:
                val = float(objective_fn(np.asarray(x_vec, dtype=np.float64)))
                if not math.isfinite(val):
                    val = 1e30
            except Exception:
                val = 1e30
            history.append(
                OptimizationHistoryPoint(
                    evaluation=eval_counter[0],
                    parameters=[float(v) for v in x_vec],
                    objective_value=val
                )
            )
            return val

        init_val = float(objective_fn(x0))
        t0 = time.perf_counter()

        if method == "differential_evolution":
            if val_bounds is None or any(lo is None or hi is None for lo, hi in val_bounds):
                raise ValueError("differential_evolution requires finite (low, high) bounds for every parameter.")
            de_bounds = [(float(lo), float(hi)) for lo, hi in val_bounds]  # type: ignore[arg-type]
            res = differential_evolution(
                _safe_objective,
                bounds=de_bounds,
                tol=tolerance,
                maxiter=max_iterations,
                seed=seed,
                polish=False
            )
            scope = "bounded_stochastic_global_search_not_mathematically_certified"
        else:
            # Nelder-Mead & BFGS ignore bounds in older SciPy unless supported; enforce penalty if needed
            supports_bounds = method in ("L-BFGS-B", "Powell", "Nelder-Mead")
            if val_bounds is not None and not supports_bounds:
                def _penalized(x_vec: np.ndarray) -> float:
                    penalty = 0.0
                    for v, (lo, hi) in zip(x_vec, val_bounds):
                        if lo is not None and v < lo:
                            penalty += 1e6 * (lo - v) ** 2
                        if hi is not None and v > hi:
                            penalty += 1e6 * (v - hi) ** 2
                    return _safe_objective(x_vec) + penalty
                target_fn = _penalized
                use_bounds = None
            else:
                target_fn = _safe_objective
                use_bounds = val_bounds

            res = minimize(
                target_fn,
                x0=x0,
                method=method,
                bounds=use_bounds,
                tol=tolerance,
                options={"maxiter": max_iterations}
            )
            scope = "local_optimum_only"

        elapsed = time.perf_counter() - t0
        opt_x = np.asarray(res.x, dtype=np.float64)
        opt_val = float(res.fun)
        bounds_ok = cls._check_bounds_satisfied(opt_x, val_bounds)

        return ScientificOptimizationResult(
            method=method,
            parameter_names=names,
            optimal_parameters={n: float(v) for n, v in zip(names, opt_x)},
            optimal_vector=opt_x,
            initial_objective=init_val,
            optimal_objective=opt_val,
            converged=bool(res.success),
            num_evaluations=eval_counter[0],
            iterations=int(getattr(res, "nit", 0)),
            elapsed_seconds=float(elapsed),
            bounds_satisfied=bounds_ok,
            optimality_scope=scope,
            message=str(res.message),
            history=history,
            seed=seed
        )

    @classmethod
    def fit_least_squares(
        cls,
        residual_fn: Callable[[np.ndarray], np.ndarray],
        initial_params: Sequence[float],
        parameter_names: Optional[Sequence[str]] = None,
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
        tolerance: float = 1e-8,
        max_nfev: int = 200
    ) -> ScientificOptimizationResult:
        """Fits model parameters by minimizing 0.5 * ||residual_fn(p)||_2^2 via SciPy least_squares."""
        x0 = np.asarray(initial_params, dtype=np.float64).ravel()
        dim = int(x0.size)
        names = list(parameter_names) if parameter_names is not None else [f"p_{i}" for i in range(dim)]
        val_bounds = cls._validate_bounds(dim, bounds)

        if val_bounds is not None:
            lb = [(-np.inf if lo is None else lo) for lo, _ in val_bounds]
            ub = [(np.inf if hi is None else hi) for _, hi in val_bounds]
            ls_bounds: Any = (lb, ub)
        else:
            ls_bounds = (-np.inf, np.inf)

        history: List[OptimizationHistoryPoint] = []
        counter = [0]

        def _wrapped(p: np.ndarray) -> np.ndarray:
            counter[0] += 1
            r = np.asarray(residual_fn(p), dtype=np.float64).ravel()
            cost = 0.5 * float(np.sum(r ** 2))
            history.append(OptimizationHistoryPoint(counter[0], [float(v) for v in p], cost))
            return r

        init_r = np.asarray(residual_fn(x0), dtype=np.float64).ravel()
        init_cost = 0.5 * float(np.sum(init_r ** 2))
        t0 = time.perf_counter()
        res = least_squares(_wrapped, x0=x0, bounds=ls_bounds, ftol=tolerance, xtol=tolerance, max_nfev=max_nfev)
        elapsed = time.perf_counter() - t0
        opt_x = np.asarray(res.x, dtype=np.float64)

        return ScientificOptimizationResult(
            method="least_squares",
            parameter_names=names,
            optimal_parameters={n: float(v) for n, v in zip(names, opt_x)},
            optimal_vector=opt_x,
            initial_objective=init_cost,
            optimal_objective=float(res.cost),
            converged=bool(res.success),
            num_evaluations=counter[0],
            iterations=int(res.nfev),
            elapsed_seconds=float(elapsed),
            bounds_satisfied=cls._check_bounds_satisfied(opt_x, val_bounds),
            optimality_scope="local_nonlinear_least_squares_optimum",
            message=str(res.message),
            history=history
        )

    @classmethod
    def optimize_multi_objective(
        cls,
        objectives: Sequence[Callable[[np.ndarray], float]],
        weights: Sequence[float],
        initial_params: Sequence[float],
        parameter_names: Optional[Sequence[str]] = None,
        method: OptimizerMethod = "Nelder-Mead",
        bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
        tolerance: float = 1e-6,
        max_iterations: int = 200
    ) -> ScientificOptimizationResult:
        """Weighted-sum multi-objective scalarization with non-negative normalized weights."""
        if not objectives or len(objectives) != len(weights):
            raise ValueError("objectives and weights must be non-empty sequences of equal length.")
        w_arr = np.asarray(weights, dtype=np.float64)
        if np.any(w_arr < 0.0) or np.sum(w_arr) <= 0.0:
            raise ValueError("Multi-objective weights must be non-negative with positive sum.")
        w_norm = w_arr / np.sum(w_arr)

        def _combined(p: np.ndarray) -> float:
            return float(sum(w * obj(p) for w, obj in zip(w_norm, objectives)))

        return cls.optimize(
            _combined,
            initial_params=initial_params,
            parameter_names=parameter_names,
            method=method,
            bounds=bounds,
            tolerance=tolerance,
            max_iterations=max_iterations
        )
