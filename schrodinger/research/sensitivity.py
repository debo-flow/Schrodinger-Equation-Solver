from dataclasses import dataclass, asdict
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class ParameterSensitivityEntry:
    parameter_name: str
    nominal_value: float
    step_size: float
    absolute_sensitivity_dO_dp: float
    relative_sensitivity: Optional[float]
    influence_rank: int


@dataclass
class LocalSensitivityResult:
    """Finite-difference local parameter sensitivities dO/dp ranked by influence."""
    observable_name: str
    nominal_observable: float
    entries: List[ParameterSensitivityEntry]
    most_influential_parameter: str
    assumptions_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UncertaintyPropagationResult:
    """Linear and/or Monte Carlo uncertainty propagation summary."""
    observable_name: str
    method: str
    mean: float
    std_dev: float
    variance: float
    confidence_level: Optional[float]
    confidence_interval: Optional[Tuple[float, float]]
    num_samples: Optional[int]
    seed: Optional[int]
    parameter_variance_contributions: Dict[str, float]
    uncertainty_distinction_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GridSensitivityResult:
    """Discretization uncertainty across spatial grid resolutions (numerical error only)."""
    observable_name: str
    grid_points: List[int]
    observable_values: List[float]
    max_variation_from_finest: float
    finest_step_change: float
    distinction_note: str


@dataclass
class ToleranceSensitivityResult:
    """Solver tolerance sensitivity summary (numerical error only)."""
    observable_name: str
    tolerances: List[float]
    observable_values: List[float]
    max_variation: float
    is_tolerance_insensitive: bool


class SensitivityUncertaintyAnalyzer:
    """
    Performs local finite-difference sensitivity analysis (dO/dp), influence ranking,
    first-order analytical uncertainty propagation, reproducible Monte Carlo
    uncertainty analysis, grid-resolution uncertainty studies, and solver-tolerance
    sensitivity audits.

    Explicitly separates numerical discretization/solver error from physical or
    experimental parameter uncertainty.
    """

    @staticmethod
    def local_sensitivity(
        observable_fn: Callable[[Dict[str, float]], float],
        nominal_params: Dict[str, float],
        observable_name: str = "observable",
        relative_step: float = 1e-3,
        absolute_step_floor: float = 1e-6
    ) -> LocalSensitivityResult:
        if not nominal_params:
            raise ValueError("nominal_params cannot be empty.")
        if relative_step <= 0.0:
            raise ValueError("relative_step must be strictly positive.")

        o0 = float(observable_fn(dict(nominal_params)))
        raw_entries: List[Dict[str, Any]] = []

        for name, val in nominal_params.items():
            h = max(abs(val) * relative_step, absolute_step_floor)
            p_plus = dict(nominal_params)
            p_minus = dict(nominal_params)
            p_plus[name] = val + h
            p_minus[name] = val - h

            o_plus = float(observable_fn(p_plus))
            o_minus = float(observable_fn(p_minus))
            dO_dp = (o_plus - o_minus) / (2.0 * h)

            if abs(o0) > 1e-12:
                rel_sens: Optional[float] = float(dO_dp * (val / o0))
            else:
                rel_sens = None

            raw_entries.append({
                "name": name,
                "val": float(val),
                "h": float(h),
                "abs_sens": float(dO_dp),
                "rel_sens": rel_sens,
                "score": abs(rel_sens) if rel_sens is not None else abs(dO_dp)
            })

        # Rank descending by dimensionless relative sensitivity magnitude (or |dO/dp| if O == 0)
        raw_entries.sort(key=lambda item: item["score"], reverse=True)
        entries = [
            ParameterSensitivityEntry(
                parameter_name=item["name"],
                nominal_value=item["val"],
                step_size=item["h"],
                absolute_sensitivity_dO_dp=item["abs_sens"],
                relative_sensitivity=item["rel_sens"],
                influence_rank=rank
            )
            for rank, item in enumerate(raw_entries, start=1)
        ]

        return LocalSensitivityResult(
            observable_name=observable_name,
            nominal_observable=o0,
            entries=entries,
            most_influential_parameter=entries[0].parameter_name,
            assumptions_note=(
                "Central finite-difference local sensitivity assumes local smoothness of O(p) "
                "over +/- step_size and captures first-order parametric influence only."
            )
        )

    @classmethod
    def propagate_linear_uncertainty(
        cls,
        observable_fn: Callable[[Dict[str, float]], float],
        nominal_params: Dict[str, float],
        param_std_devs: Dict[str, float],
        observable_name: str = "observable",
        relative_step: float = 1e-3
    ) -> UncertaintyPropagationResult:
        """
        First-order uncorrelated uncertainty propagation:
            Var(O) ≈ sum_i (dO / dp_i)^2 * sigma_{p_i}^2
        """
        for k, s in param_std_devs.items():
            if k not in nominal_params:
                raise KeyError(f"Uncertainty specified for unknown parameter '{k}'.")
            if s < 0.0 or not math.isfinite(s):
                raise ValueError(f"Standard deviation for '{k}' must be finite and >= 0.")

        sens = cls.local_sensitivity(
            observable_fn, nominal_params, observable_name=observable_name, relative_step=relative_step
        )
        contributions: Dict[str, float] = {}
        total_var = 0.0
        for entry in sens.entries:
            sig = float(param_std_devs.get(entry.parameter_name, 0.0))
            var_i = (entry.absolute_sensitivity_dO_dp * sig) ** 2
            contributions[entry.parameter_name] = float(var_i)
            total_var += var_i

        std_o = math.sqrt(max(0.0, total_var))
        return UncertaintyPropagationResult(
            observable_name=observable_name,
            method="first_order_linear_propagation",
            mean=sens.nominal_observable,
            std_dev=float(std_o),
            variance=float(total_var),
            confidence_level=None,
            confidence_interval=None,
            num_samples=None,
            seed=None,
            parameter_variance_contributions=contributions,
            uncertainty_distinction_note=(
                "Propagates user-supplied parametric uncertainty under linear independent-error "
                "assumptions; distinct from numerical discretization error and experimental apparatus error."
            )
        )

    @staticmethod
    def propagate_monte_carlo(
        observable_fn: Callable[[Dict[str, float]], float],
        nominal_params: Dict[str, float],
        param_std_devs: Dict[str, float],
        num_samples: int = 100,
        confidence_level: float = 0.95,
        seed: int = 42,
        observable_name: str = "observable"
    ) -> UncertaintyPropagationResult:
        """Seeded Monte Carlo uncertainty propagation with empirical percentile confidence interval."""
        if num_samples < 10:
            raise ValueError("Monte Carlo uncertainty propagation requires num_samples >= 10.")
        if not (0.0 < confidence_level < 1.0):
            raise ValueError("confidence_level must lie strictly in (0, 1).")

        rng = np.random.default_rng(seed)
        samples = np.empty(int(num_samples), dtype=np.float64)

        for i in range(int(num_samples)):
            p_sample = dict(nominal_params)
            for name, sig in param_std_devs.items():
                if sig > 0.0:
                    p_sample[name] = float(rng.normal(nominal_params[name], sig))
            samples[i] = float(observable_fn(p_sample))

        alpha = 1.0 - confidence_level
        ci_low = float(np.percentile(samples, 100.0 * (0.5 * alpha)))
        ci_high = float(np.percentile(samples, 100.0 * (1.0 - 0.5 * alpha)))
        mean_val = float(np.mean(samples))
        var_val = float(np.var(samples, ddof=1))

        return UncertaintyPropagationResult(
            observable_name=observable_name,
            method="monte_carlo_gaussian_sampling",
            mean=mean_val,
            std_dev=math.sqrt(max(0.0, var_val)),
            variance=var_val,
            confidence_level=float(confidence_level),
            confidence_interval=(ci_low, ci_high),
            num_samples=int(num_samples),
            seed=int(seed),
            parameter_variance_contributions={},
            uncertainty_distinction_note=(
                f"Monte Carlo parametric spread over {num_samples} seeded Gaussian draws "
                f"(confidence={confidence_level:.2%}); distinct from numerical solver discretization error."
            )
        )

    @staticmethod
    def grid_resolution_uncertainty(
        eval_at_points_fn: Callable[[int], float],
        point_counts: Sequence[int],
        observable_name: str = "ground_energy"
    ) -> GridSensitivityResult:
        """Quantifies numerical discretization uncertainty across grid refinements."""
        counts = sorted(set(int(n) for n in point_counts))
        if len(counts) < 2:
            raise ValueError("grid_resolution_uncertainty requires at least 2 grid sizes.")
        vals = [float(eval_at_points_fn(n)) for n in counts]
        finest = vals[-1]
        max_var = max(abs(v - finest) for v in vals)
        last_step = abs(vals[-1] - vals[-2])
        return GridSensitivityResult(
            observable_name=observable_name,
            grid_points=counts,
            observable_values=vals,
            max_variation_from_finest=float(max_var),
            finest_step_change=float(last_step),
            distinction_note=(
                "Measures purely numerical spatial-discretization sensitivity; "
                "this is numerical approximation error, not physical uncertainty."
            )
        )

    @staticmethod
    def solver_tolerance_sensitivity(
        eval_at_tol_fn: Callable[[float], float],
        tolerances: Sequence[float],
        observable_name: str = "ground_energy",
        insensitivity_threshold: float = 1e-6
    ) -> ToleranceSensitivityResult:
        tols = sorted([float(t) for t in tolerances], reverse=True)
        if len(tols) < 2:
            raise ValueError("solver_tolerance_sensitivity requires at least 2 tolerances.")
        vals = [float(eval_at_tol_fn(t)) for t in tols]
        max_var = float(max(vals) - min(vals))
        return ToleranceSensitivityResult(
            observable_name=observable_name,
            tolerances=tols,
            observable_values=vals,
            max_variation=max_var,
            is_tolerance_insensitive=(max_var <= insensitivity_threshold)
        )
