"""
System-wide numerical reliability audit components introduced in Milestone 25 (v1.0.0):
  - GlobalErrorAnalyzer
  - NumericalStabilityValidator
  - PrecisionManager
  - RegressionTestManager
  - ScientificConsistencyChecker
"""

from dataclasses import dataclass, asdict
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.numerical.grid import Precision
from schrodinger.exceptions import NumericalInstabilityError
from .status import VerificationStatus, CheckResult, VerificationTolerances, VerificationStatusClassifier
from .error_estimation import ErrorEstimationEngine
from .stability import StabilityAnalyzer, NumericalDiagnosticsEngine


class GlobalErrorAnalyzer:
    """Aggregates error metrics across heterogeneous verification runs into a global accuracy audit."""

    @staticmethod
    def aggregate(error_records: Sequence[Dict[str, float]]) -> Dict[str, Any]:
        if not error_records:
            return {
                "num_records": 0,
                "global_max_abs_error": 0.0,
                "global_mean_abs_error": 0.0,
                "global_max_rel_error": None
            }

        abs_vals = [float(r["abs_error"]) for r in error_records if "abs_error" in r and r["abs_error"] is not None]
        rel_vals = [float(r["rel_error"]) for r in error_records if "rel_error" in r and r["rel_error"] is not None]
        return {
            "num_records": len(error_records),
            "global_max_abs_error": float(max(abs_vals)) if abs_vals else 0.0,
            "global_mean_abs_error": float(np.mean(abs_vals)) if abs_vals else 0.0,
            "global_max_rel_error": float(max(rel_vals)) if rel_vals else None
        }


class NumericalStabilityValidator:
    """Validates operator conditioning, finiteness, and stability boundaries without mutating data."""

    def __init__(self, tolerances: Optional[VerificationTolerances] = None):
        self.tol = tolerances if tolerances is not None else VerificationTolerances()

    def validate_operator_stability(
        self,
        operator: Union[np.ndarray, sparse.spmatrix],
        eigenvalues: Optional[Sequence[float]] = None,
        raise_on_failure: bool = False
    ) -> Tuple[VerificationStatus, Dict[str, Any]]:
        diag = StabilityAnalyzer.analyze_operator(
            operator,
            eigenvalues=eigenvalues,
            condition_warn=self.tol.condition_number_warn,
            near_degeneracy_tol=self.tol.near_degeneracy_tol
        )
        checks: List[CheckResult] = [
            CheckResult(
                name="finite_operator_entries",
                category="stability",
                passed=(not diag.has_overflow_or_nan),
                status=VerificationStatus.FAILED if diag.has_overflow_or_nan else VerificationStatus.VERIFIED,
                measured_value=1.0 if diag.has_overflow_or_nan else 0.0,
                tolerance=0.0,
                justification="Operator entries must be finite."
            ),
            CheckResult(
                name="condition_number_bound",
                category="stability",
                passed=(diag.condition_number_estimate < self.tol.condition_number_warn),
                status=(
                    VerificationStatus.FAILED
                    if diag.condition_number_estimate >= self.tol.condition_number_fail
                    else (
                        VerificationStatus.VERIFIED_WITH_WARNINGS
                        if diag.condition_number_estimate >= self.tol.condition_number_warn
                        else VerificationStatus.VERIFIED
                    )
                ),
                measured_value=diag.condition_number_estimate,
                tolerance=self.tol.condition_number_warn,
                justification=f"Condition number estimate = {diag.condition_number_estimate:.2e}.",
                is_warning_only=(diag.condition_number_estimate < self.tol.condition_number_fail)
            )
        ]

        status, justification = VerificationStatusClassifier.classify(checks, has_reference_data=True)
        if raise_on_failure and status == VerificationStatus.FAILED:
            raise NumericalInstabilityError(
                f"Operator stability validation failed: {justification}",
                context={"condition_number": diag.condition_number_estimate}
            )
        return status, {"status": status.value, "justification": justification, "diagnostics": diag.to_dict()}


class PrecisionManager:
    """
    Manages explicit floating-point precision metadata and runs non-mutating
    precision sensitivity audits (`float64` vs `float32`).
    """

    def __init__(self, default_precision: Precision = Precision.FLOAT64):
        self.default_precision = default_precision

    @staticmethod
    def machine_epsilon(precision: Precision) -> float:
        dtype = np.float64 if precision == Precision.FLOAT64 else np.float32
        return float(np.finfo(dtype).eps)

    @staticmethod
    def recommend_precision(matrix_dimension: int, expected_condition_number: Optional[float] = None) -> Dict[str, Any]:
        needs_64 = (matrix_dimension > 100) or (expected_condition_number is not None and expected_condition_number > 1e4)
        return {
            "recommended": "float64" if needs_64 else "float32_or_float64",
            "reason": (
                "1D/2D/3D finite-difference Laplacians scale in conditioning as O(1/dx^2); "
                "float64 prevents cancellation loss."
                if needs_64
                else "Small well-conditioned problem; float64 still recommended as default."
            )
        }

    @staticmethod
    def audit_hamiltonian_precision(
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        num_eigenvalues: int = 4
    ) -> Dict[str, Any]:
        rep = NumericalDiagnosticsEngine.analyze_precision_sensitivity(
            hamiltonian, num_eigenvalues=num_eigenvalues
        )
        return asdict(rep)


class RegressionTestManager:
    """Tracks deterministic numerical regression checks against reference baseline values."""

    def __init__(self) -> None:
        self._cases: Dict[str, Tuple[Callable[[], np.ndarray], np.ndarray, float]] = {}

    def register(
        self,
        name: str,
        compute_fn: Callable[[], Union[float, Sequence[float], np.ndarray]],
        reference_values: Union[float, Sequence[float], np.ndarray],
        tolerance: float = 1e-4
    ) -> None:
        ref = np.atleast_1d(np.asarray(reference_values, dtype=np.float64))
        self._cases[str(name)] = (
            lambda: np.atleast_1d(np.asarray(compute_fn(), dtype=np.float64)),
            ref,
            float(tolerance)
        )

    def run_all(self) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        passed_count = 0
        for name, (fn, ref, tol) in self._cases.items():
            actual = fn()
            metrics = ErrorEstimationEngine.compute_discrete_metrics(actual, ref)
            ok = metrics.max_absolute_error <= tol
            if ok:
                passed_count += 1
            results[name] = {
                "passed": ok,
                "max_abs_error": metrics.max_absolute_error,
                "tolerance": tol
            }
        return {
            "total": len(self._cases),
            "passed": passed_count,
            "failed": len(self._cases) - passed_count,
            "all_passed": (passed_count == len(self._cases)),
            "cases": results
        }


class ScientificConsistencyChecker:
    """Verifies fundamental physical conservation and consistency laws across results."""

    @staticmethod
    def check_probability_conservation(probabilities: Sequence[float], tolerance: float = 1e-6) -> CheckResult:
        p_arr = np.asarray(probabilities, dtype=np.float64)
        non_neg = bool(np.all(p_arr >= -tolerance))
        sum_err = abs(float(np.sum(p_arr)) - 1.0)
        passed = non_neg and (sum_err <= tolerance)
        return CheckResult(
            name="probability_conservation",
            category="physical_consistency",
            passed=passed,
            status=VerificationStatus.VERIFIED if passed else VerificationStatus.FAILED,
            measured_value=sum_err,
            tolerance=tolerance,
            justification=f"non_negative={non_neg}, |sum(P) - 1| = {sum_err:.2e}."
        )

    @staticmethod
    def check_heisenberg_uncertainty(delta_x: float, delta_p: float, hbar: float = 1.0, tolerance: float = 1e-4) -> CheckResult:
        product = float(delta_x * delta_p)
        bound = 0.5 * float(hbar)
        passed = product >= bound - tolerance
        return CheckResult(
            name="heisenberg_uncertainty_bound",
            category="physical_consistency",
            passed=passed,
            status=VerificationStatus.VERIFIED if passed else VerificationStatus.FAILED,
            measured_value=product,
            tolerance=bound,
            justification=f"Delta_x * Delta_p = {product:.6f} >= hbar/2 = {bound:.6f}."
        )

    @staticmethod
    def check_variational_upper_bound(trial_energy: float, exact_ground_energy: float, tolerance: float = 1e-6) -> CheckResult:
        diff = float(trial_energy - exact_ground_energy)
        passed = diff >= -tolerance
        return CheckResult(
            name="variational_upper_bound",
            category="physical_consistency",
            passed=passed,
            status=VerificationStatus.VERIFIED if passed else VerificationStatus.FAILED,
            measured_value=diff,
            tolerance=-tolerance,
            justification=f"E_trial - E_0 = {diff:+.3e} >= 0."
        )
