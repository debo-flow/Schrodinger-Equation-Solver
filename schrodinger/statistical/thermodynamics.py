import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence
import numpy as np
from .thermal_density import ThermalConstants, stable_boltzmann_weights
from .partition_function import PartitionFunctionEngine


@dataclass
class InternalEnergyResult:
    """Canonical internal energy U = <H> = -d(ln Z)/d(beta) and eigenstate contributions."""
    temperature: float
    beta: float
    internal_energy: float
    derivative_internal_energy: Optional[float]
    method_discrepancy: Optional[float]
    energy_variance: float
    energy_fluctuation: float
    eigenstate_contributions: np.ndarray
    probabilities: np.ndarray


@dataclass
class FreeEnergyResult:
    """Helmholtz free energy F = -k_B T ln Z."""
    temperature: float
    beta: float
    helmholtz_free_energy: float
    log_partition_function: float
    internal_energy: float
    entropic_term_ts: float


@dataclass
class ThermalEntropyResult:
    """
    Thermodynamic entropy S = -k_B Tr(rho ln rho) = k_B [ln Z + beta U],
    explicitly distinguished from dimensionless quantum information entropy.
    """
    temperature: float
    beta: float
    thermal_entropy_direct: float
    thermal_entropy_thermodynamic: float
    formulation_discrepancy: float
    dimensionless_entropy_nats: float
    dimensionless_entropy_bits: float
    k_b: float
    unit_system: str


@dataclass
class HeatCapacityResult:
    """Canonical constant-volume heat capacity C_V via fluctuation relation and dU/dT."""
    temperature: float
    beta: float
    heat_capacity_fluctuation: float
    heat_capacity_numerical_derivative: Optional[float]
    method_discrepancy: Optional[float]
    energy_variance: float
    energy_fluctuation: float
    relative_energy_fluctuation: Optional[float]
    warnings: List[str]


class InternalEnergyAnalyzer:
    """Computes canonical internal energy U = <H>, eigenstate contributions, and -d(ln Z)/d(beta)."""

    @staticmethod
    def analyze(
        energies: Sequence[float],
        temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        compare_derivative: bool = True
    ) -> InternalEnergyResult:
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        probs, _, _ = stable_boltzmann_weights(e_arr, beta)

        contributions = probs * e_arr
        u_direct = float(np.sum(contributions))
        variance = float(np.sum(probs * ((e_arr - u_direct) ** 2)))
        variance = max(0.0, variance)
        fluct = math.sqrt(variance)

        u_deriv: Optional[float] = None
        discrepancy: Optional[float] = None
        if compare_derivative and not math.isinf(beta) and beta > 0.0:
            dbeta = max(1e-6 * beta, 1e-10)
            if beta - dbeta > 0.0:
                _, log_z_plus, _ = stable_boltzmann_weights(e_arr, beta + dbeta)
                _, log_z_minus, _ = stable_boltzmann_weights(e_arr, beta - dbeta)
                u_deriv = float(-(log_z_plus - log_z_minus) / (2.0 * dbeta))
                discrepancy = float(abs(u_direct - u_deriv))

        return InternalEnergyResult(
            temperature=float(temperature),
            beta=beta,
            internal_energy=u_direct,
            derivative_internal_energy=u_deriv,
            method_discrepancy=discrepancy,
            energy_variance=variance,
            energy_fluctuation=fluct,
            eigenstate_contributions=contributions,
            probabilities=probs
        )


class FreeEnergyAnalyzer:
    """Computes Helmholtz free energy F = -k_B T ln Z using overflow-safe shifted energies."""

    @staticmethod
    def analyze(
        energies: Sequence[float],
        temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> FreeEnergyResult:
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        probs, log_z, log_z_shifted = stable_boltzmann_weights(e_arr, beta)

        e0 = float(e_arr[0])
        u_val = float(np.sum(probs * e_arr))
        if temperature == 0.0:
            f_val = e0
            ts_val = 0.0
        else:
            # F = E_0 - k_B T ln(Z_shifted) avoids -k_B T * (-beta E_0) cancellation
            f_val = float(e0 - kb_val * temperature * log_z_shifted)
            ts_val = float(u_val - f_val)

        return FreeEnergyResult(
            temperature=float(temperature),
            beta=beta,
            helmholtz_free_energy=f_val,
            log_partition_function=log_z,
            internal_energy=u_val,
            entropic_term_ts=ts_val
        )


class ThermalEntropyAnalyzer:
    """
    Computes thermodynamic entropy via both:
      1. Direct eigenvalue form: S = -k_B sum_n p_n ln(p_n)
      2. Thermodynamic identity: S = k_B [ln(Z_shifted) + beta * (U - E_0)]
    and reports dimensionless quantum information entropies (nats and bits).
    """

    @staticmethod
    def analyze(
        energies: Sequence[float],
        temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        zero_threshold: float = 1e-300
    ) -> ThermalEntropyResult:
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        probs, _, log_z_shifted = stable_boltzmann_weights(e_arr, beta)

        pos = probs[probs > zero_threshold]
        s_nats_direct = float(max(0.0, -np.sum(pos * np.log(pos))))
        s_direct = float(kb_val * s_nats_direct)

        if math.isinf(beta):
            # At T = 0, S = k_B * ln(g_0) = k_B * log_z_shifted
            s_thermo = float(kb_val * max(0.0, log_z_shifted))
        else:
            e0 = float(e_arr[0])
            u_shifted = float(np.sum(probs * (e_arr - e0)))
            s_thermo = float(kb_val * max(0.0, log_z_shifted + beta * u_shifted))

        return ThermalEntropyResult(
            temperature=float(temperature),
            beta=beta,
            thermal_entropy_direct=s_direct,
            thermal_entropy_thermodynamic=s_thermo,
            formulation_discrepancy=float(abs(s_direct - s_thermo)),
            dimensionless_entropy_nats=s_nats_direct,
            dimensionless_entropy_bits=float(s_nats_direct / math.log(2.0)),
            k_b=kb_val,
            unit_system=unit_system
        )


class HeatCapacityAnalyzer:
    """
    Computes constant-volume heat capacity C_V via:
      1. Canonical fluctuation relation: C_V = (<H^2> - <H>^2) / (k_B T^2) = k_B beta^2 Var(E)
      2. Numerical central finite difference: dU / dT
    Detects low-temperature underflow and numerical boundary instability.
    """

    @staticmethod
    def analyze(
        energies: Sequence[float],
        temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        compare_numerical_derivative: bool = True
    ) -> HeatCapacityResult:
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        probs, _, _ = stable_boltzmann_weights(e_arr, beta)

        u_val = float(np.sum(probs * e_arr))
        variance = float(max(0.0, np.sum(probs * ((e_arr - u_val) ** 2))))
        fluct = math.sqrt(variance)
        rel_fluct = float(fluct / abs(u_val)) if abs(u_val) > 1e-15 else None
        warnings: List[str] = []

        if temperature == 0.0:
            cv_fluct = 0.0
            cv_num: Optional[float] = 0.0 if compare_numerical_derivative else None
            disc: Optional[float] = 0.0 if compare_numerical_derivative else None
            warnings.append("Exact T=0 limit evaluated; C_V = 0 by Third Law of Thermodynamics.")
            return HeatCapacityResult(
                temperature=0.0,
                beta=beta,
                heat_capacity_fluctuation=cv_fluct,
                heat_capacity_numerical_derivative=cv_num,
                method_discrepancy=disc,
                energy_variance=0.0,
                energy_fluctuation=0.0,
                relative_energy_fluctuation=0.0,
                warnings=warnings
            )

        # Safe evaluation of k_B * beta^2 * Var(E): avoid inf * 0 = NaN at ultra-low T
        if variance == 0.0:
            cv_fluct = 0.0
        else:
            cv_fluct = float(kb_val * (beta ** 2) * variance)
            if not math.isfinite(cv_fluct):
                cv_fluct = 0.0
                warnings.append("Overflow/underflow near T -> 0 boundary when multiplying beta^2 * Var(E).")

        # Check if first excitation gap is frozen out (beta * gap > 600)
        unique_gaps = np.diff(e_arr)
        pos_gaps = unique_gaps[unique_gaps > 1e-12]
        if pos_gaps.size > 0 and beta * float(pos_gaps[0]) > 600.0:
            warnings.append(
                f"Thermal freeze-out regime (beta * dE_1 = {beta * float(pos_gaps[0]):.1f} > 600); "
                "excited populations underflow float64 precision."
            )

        cv_num = None
        disc = None
        if compare_numerical_derivative:
            dt = max(1e-5 * temperature, 1e-12)
            if temperature - dt > 0.0:
                u_plus = InternalEnergyAnalyzer.analyze(
                    e_arr, temperature + dt, unit_system=unit_system, k_b=kb_val, compare_derivative=False
                ).internal_energy
                u_minus = InternalEnergyAnalyzer.analyze(
                    e_arr, temperature - dt, unit_system=unit_system, k_b=kb_val, compare_derivative=False
                ).internal_energy
                cv_num = float((u_plus - u_minus) / (2.0 * dt))
                disc = float(abs(cv_fluct - cv_num))
            else:
                warnings.append("Temperature too close to T=0 boundary for central finite-difference dU/dT.")

        return HeatCapacityResult(
            temperature=float(temperature),
            beta=beta,
            heat_capacity_fluctuation=cv_fluct,
            heat_capacity_numerical_derivative=cv_num,
            method_discrepancy=disc,
            energy_variance=variance,
            energy_fluctuation=fluct,
            relative_energy_fluctuation=rel_fluct,
            warnings=warnings
        )
