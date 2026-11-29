from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple


class VerificationStatus(Enum):
    """Explicit, mathematically justified verification outcome classifications."""
    VERIFIED = "VERIFIED"
    VERIFIED_WITH_WARNINGS = "VERIFIED_WITH_WARNINGS"
    APPROXIMATELY_VERIFIED = "APPROXIMATELY_VERIFIED"
    FAILED = "FAILED"
    INSUFFICIENT_REFERENCE_DATA = "INSUFFICIENT_REFERENCE_DATA"


@dataclass
class CheckResult:
    """Single auditable verification check with measured value, tolerance, and rationale."""
    name: str
    category: str
    passed: bool
    status: VerificationStatus
    measured_value: Optional[float]
    tolerance: Optional[float]
    justification: str
    is_warning_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class VerificationTolerances:
    """Configurable tolerances governing strict vs. approximate verification profiles."""
    profile: Literal["strict", "standard", "approximate"] = "standard"
    energy_abs_tol: float = 1e-3
    energy_rel_tol: float = 1e-3
    approx_energy_tol: float = 5e-2
    wavefunction_l2_tol: float = 1e-2
    residual_tol: float = 1e-5
    hermiticity_tol: float = 1e-9
    norm_tol: float = 1e-4
    orthogonality_tol: float = 1e-4
    probability_conservation_tol: float = 1e-4
    psd_tol: float = 1e-9
    trace_tol: float = 1e-8
    thermodynamic_identity_tol: float = 1e-4
    condition_number_warn: float = 1e8
    condition_number_fail: float = 1e14
    near_degeneracy_tol: float = 1e-5
    zero_reference_tol: float = 1e-12

    def __post_init__(self) -> None:
        if self.profile not in ("strict", "standard", "approximate"):
            raise ValueError(f"Unknown tolerance profile: '{self.profile}'.")
        for field_name in (
            "energy_abs_tol", "energy_rel_tol", "approx_energy_tol",
            "wavefunction_l2_tol", "residual_tol", "hermiticity_tol",
            "norm_tol", "orthogonality_tol", "probability_conservation_tol",
            "psd_tol", "trace_tol", "thermodynamic_identity_tol",
            "condition_number_warn", "condition_number_fail",
            "near_degeneracy_tol", "zero_reference_tol"
        ):
            val = getattr(self, field_name)
            if val <= 0.0:
                raise ValueError(f"Tolerance '{field_name}' must be strictly positive. Received: {val}")

    @classmethod
    def from_profile(cls, profile: Literal["strict", "standard", "approximate"]) -> "VerificationTolerances":
        if profile == "strict":
            return cls(
                profile="strict",
                energy_abs_tol=1e-5,
                energy_rel_tol=1e-5,
                approx_energy_tol=1e-3,
                wavefunction_l2_tol=1e-3,
                residual_tol=1e-7,
                hermiticity_tol=1e-11,
                norm_tol=1e-6,
                orthogonality_tol=1e-6,
                probability_conservation_tol=1e-6,
                thermodynamic_identity_tol=1e-6
            )
        if profile == "approximate":
            return cls(
                profile="approximate",
                energy_abs_tol=2e-2,
                energy_rel_tol=2e-2,
                approx_energy_tol=1e-1,
                wavefunction_l2_tol=5e-2,
                residual_tol=1e-4,
                norm_tol=1e-3,
                orthogonality_tol=1e-3,
                probability_conservation_tol=1e-3,
                thermodynamic_identity_tol=1e-3
            )
        if profile == "standard":
            return cls(profile="standard")
        raise ValueError(f"Unknown verification profile: '{profile}'.")


class VerificationStatusClassifier:
    """
    Aggregates individual CheckResults into a single VerificationStatus with an
    explicit mathematical justification. Never returns VERIFIED without verified
    checks and (when required) reference validation.
    """

    @staticmethod
    def classify(
        checks: Sequence[CheckResult],
        has_reference_data: bool = True,
        is_approximate_method: bool = False
    ) -> Tuple[VerificationStatus, str]:
        if not checks:
            return (
                VerificationStatus.INSUFFICIENT_REFERENCE_DATA,
                "No verification checks were executed; cannot certify numerical validity."
            )

        hard_failures = [c for c in checks if (not c.passed) and (not c.is_warning_only)]
        if hard_failures:
            names = ", ".join(c.name for c in hard_failures)
            return (
                VerificationStatus.FAILED,
                f"{len(hard_failures)} required verification check(s) failed: {names}."
            )

        if not has_reference_data:
            return (
                VerificationStatus.INSUFFICIENT_REFERENCE_DATA,
                "Internal mathematical invariants passed, but no independent reference solution was available."
            )

        approx_checks = [c for c in checks if c.status == VerificationStatus.APPROXIMATELY_VERIFIED]
        warning_checks = [
            c for c in checks
            if c.is_warning_only and (not c.passed or c.status == VerificationStatus.VERIFIED_WITH_WARNINGS)
        ]

        if is_approximate_method or approx_checks:
            return (
                VerificationStatus.APPROXIMATELY_VERIFIED,
                f"Approximation method passed {len(checks)} check(s) within approximate tolerances "
                f"({len(warning_checks)} warning(s)); results remain approximate rather than exact."
            )

        if warning_checks:
            warn_names = ", ".join(c.name for c in warning_checks)
            return (
                VerificationStatus.VERIFIED_WITH_WARNINGS,
                f"All required accuracy and physical checks passed with {len(warning_checks)} diagnostic warning(s): {warn_names}."
            )

        return (
            VerificationStatus.VERIFIED,
            f"All {len(checks)} independent accuracy, stability, and physical consistency checks passed within strict tolerances."
        )
