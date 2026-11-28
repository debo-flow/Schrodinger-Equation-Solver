import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence
import numpy as np
from .thermal_density import ThermalConstants, stable_boltzmann_weights


@dataclass
class PartitionFunctionResult:
    """Canonical partition function and truncation error diagnostics."""
    temperature: float
    beta: float
    log_partition_function: float
    log_partition_shifted: float
    partition_function: float
    ground_energy: float
    num_states_used: int
    is_truncated: bool
    last_level_weight: float
    estimated_relative_truncation_error: Optional[float]
    overflow_detected: bool
    warnings: List[str]


class PartitionFunctionEngine:
    """
    Computes canonical partition functions Z = sum_n exp(-beta * E_n) and
    ln(Z) using overflow-safe shifted log-sum-exp arithmetic, with truncation
    error estimation and temperature scanning.
    """

    @staticmethod
    def calculate(
        energies: Sequence[float],
        temperature: Optional[float] = None,
        beta: Optional[float] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        is_truncated: bool = False,
        truncation_warning_threshold: float = 1e-3
    ) -> PartitionFunctionResult:
        if (temperature is None) == (beta is None):
            raise ValueError("Specify exactly one of `temperature` or `beta`.")

        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        if temperature is not None:
            beta_val = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
            temp_val = float(temperature)
        else:
            beta_val = float(beta)  # type: ignore[arg-type]
            temp_val = ThermalConstants.temperature_from_beta(beta_val, unit_system=unit_system, k_b=kb_val)

        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        if e_arr.size == 0 or not np.all(np.isfinite(e_arr)):
            raise ValueError("energies must be a non-empty sequence of finite numbers.")

        probs, log_z, log_z_shifted = stable_boltzmann_weights(e_arr, beta_val)
        last_weight = float(probs[-1])
        warnings: List[str] = []

        overflow = False
        if math.isinf(log_z):
            z_val = float("inf") if log_z > 0 else 0.0
            if log_z > 0:
                overflow = True
                warnings.append("Partition function Z overflowed; use log_partition_function instead.")
        elif log_z > 709.0:
            z_val = float("inf")
            overflow = True
            warnings.append(
                f"ln(Z) = {log_z:.2f} exceeds float64 exp limit; partition_function set to inf."
            )
        elif log_z < -745.0:
            z_val = 0.0
            warnings.append(
                f"ln(Z) = {log_z:.2f} underflowed float64 exp limit; use log_partition_function."
            )
        else:
            z_val = float(math.exp(log_z))

        # Geometric tail upper estimate when spectrum is truncated:
        # If delta_E = E_{N-1} - E_{N-2} > 0, omitted tail sum ~ p_{N-1} / (exp(beta * delta_E) - 1)
        est_trunc_err: Optional[float] = None
        if is_truncated:
            if e_arr.size >= 2 and not math.isinf(beta_val):
                tail_gap = float(e_arr[-1] - e_arr[-2])
                if tail_gap > 1e-12 and beta_val > 0.0:
                    arg = beta_val * tail_gap
                    if arg > 700.0:
                        est_trunc_err = 0.0
                    else:
                        geom_tail = last_weight / math.expm1(arg)
                        est_trunc_err = float(max(last_weight, geom_tail))
                else:
                    est_trunc_err = last_weight
            else:
                est_trunc_err = last_weight

            if est_trunc_err is not None and est_trunc_err > truncation_warning_threshold:
                warnings.append(
                    f"Significant spectrum truncation error estimated ({est_trunc_err:.2e} > "
                    f"{truncation_warning_threshold:.2e}); include more excited states for T={temp_val:.4g}."
                )

        return PartitionFunctionResult(
            temperature=temp_val,
            beta=beta_val,
            log_partition_function=log_z,
            log_partition_shifted=log_z_shifted,
            partition_function=z_val,
            ground_energy=float(e_arr[0]),
            num_states_used=int(e_arr.size),
            is_truncated=bool(is_truncated),
            last_level_weight=last_weight,
            estimated_relative_truncation_error=est_trunc_err,
            overflow_detected=overflow,
            warnings=warnings
        )

    @classmethod
    def scan_temperatures(
        cls,
        energies: Sequence[float],
        temperatures: Sequence[float],
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        is_truncated: bool = False
    ) -> List[PartitionFunctionResult]:
        """Evaluates Z(T) and ln Z(T) across a sequence of temperatures."""
        return [
            cls.calculate(
                energies=energies,
                temperature=float(t),
                unit_system=unit_system,
                k_b=k_b,
                is_truncated=is_truncated
            )
            for t in temperatures
        ]
