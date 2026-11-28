import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional
import numpy as np
from .thermal_density import ThermalConstants, ThermalDensityMatrix, HBAR_SI
from .partition_function import PartitionFunctionEngine
from .thermodynamics import (
    InternalEnergyAnalyzer,
    FreeEnergyAnalyzer,
    ThermalEntropyAnalyzer,
    HeatCapacityAnalyzer
)
from .thermal_populations import ThermalPopulationAnalyzer


@dataclass
class OscillatorComparisonReport:
    """Comparison of exact infinite-spectrum QHO thermodynamics vs. truncated numerical sum."""
    temperature: float
    beta: float
    num_states_truncated: int
    analytical_log_z: float
    numerical_log_z: float
    log_z_error: float
    analytical_internal_energy: float
    numerical_internal_energy: float
    internal_energy_error: float
    analytical_free_energy: float
    numerical_free_energy: float
    free_energy_error: float
    analytical_entropy: float
    numerical_entropy: float
    entropy_error: float
    analytical_heat_capacity: float
    numerical_heat_capacity: float
    heat_capacity_error: float


class QuantumOscillatorThermalModel:
    """
    Exact analytical and truncated numerical thermal benchmark for the 1D Quantum
    Harmonic Oscillator:
        E_n = hbar * omega * (n + 1/2),   n = 0, 1, 2, ...
        Z   = exp(-beta * hbar * omega / 2) / (1 - exp(-beta * hbar * omega))
        U   = (hbar * omega / 2) * coth(beta * hbar * omega / 2)
    """

    def __init__(
        self,
        omega: float = 1.0,
        hbar: Optional[float] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ):
        if not math.isfinite(omega) or omega <= 0.0:
            raise ValueError(f"Angular frequency omega must be strictly positive. Received: {omega}")
        self.omega = float(omega)
        self.unit_system = unit_system
        self.k_b = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        if hbar is not None:
            if hbar <= 0.0:
                raise ValueError("hbar must be strictly positive.")
            self.hbar = float(hbar)
        else:
            self.hbar = HBAR_SI if unit_system == "si" else 1.0
        self.quantum_energy = self.hbar * self.omega

    def energy_levels(self, num_states: int) -> np.ndarray:
        if num_states < 1:
            raise ValueError("num_states must be >= 1.")
        n = np.arange(int(num_states), dtype=np.float64)
        return self.quantum_energy * (n + 0.5)

    def analytical_properties(self, temperature: float) -> Dict[str, float]:
        """Evaluates exact infinite-sum canonical thermodynamics of the 1D QHO."""
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=self.unit_system, k_b=self.k_b)
        hw = self.quantum_energy

        if temperature == 0.0:
            return {
                "temperature": 0.0,
                "beta": beta,
                "log_partition_function": float("-inf"),
                "partition_function": 0.0,
                "internal_energy": 0.5 * hw,
                "helmholtz_free_energy": 0.5 * hw,
                "thermal_entropy": 0.0,
                "heat_capacity": 0.0
            }

        x = beta * hw  # dimensionless hbar * omega / (k_B T)
        if x > 700.0:
            log_z = -0.5 * x
            z_val = 0.0
            u_val = 0.5 * hw
            f_val = 0.5 * hw
            s_val = 0.0
            cv_val = 0.0
        else:
            # 1 - exp(-x) = -expm1(-x) avoids catastrophic cancellation for small x
            one_minus_exp = -math.expm1(-x)
            log_z = -0.5 * x - math.log(one_minus_exp)
            z_val = float("inf") if log_z > 709.0 else math.exp(log_z)

            mean_n = 1.0 / math.expm1(x)
            u_val = hw * (0.5 + mean_n)
            f_val = 0.5 * hw + self.k_b * temperature * math.log(one_minus_exp)
            s_val = self.k_b * (x * mean_n - math.log(one_minus_exp))

            half_x = 0.5 * x
            if half_x > 350.0:
                cv_val = 0.0
            else:
                cv_val = self.k_b * ((half_x / math.sinh(half_x)) ** 2)

        return {
            "temperature": float(temperature),
            "beta": beta,
            "log_partition_function": float(log_z),
            "partition_function": float(z_val),
            "internal_energy": float(u_val),
            "helmholtz_free_energy": float(f_val),
            "thermal_entropy": float(s_val),
            "heat_capacity": float(cv_val)
        }

    def analytical_occupation(self, n: int, temperature: float) -> float:
        """Exact occupation p_n = (1 - exp(-beta*hbar*omega)) * exp(-n*beta*hbar*omega)."""
        if n < 0:
            raise ValueError("Quantum number n must be >= 0.")
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=self.unit_system, k_b=self.k_b)
        if math.isinf(beta):
            return 1.0 if n == 0 else 0.0
        x = beta * self.quantum_energy
        if x > 700.0:
            return 1.0 if n == 0 else 0.0
        return float((-math.expm1(-x)) * math.exp(-n * x))

    def compare_with_truncated_numerical(
        self,
        temperature: float,
        num_states: int = 50
    ) -> OscillatorComparisonReport:
        """Compares exact infinite-sum QHO formulas against an N-state truncated numerical spectrum."""
        ana = self.analytical_properties(temperature)
        e_trunc = self.energy_levels(num_states)

        pf = PartitionFunctionEngine.calculate(
            e_trunc, temperature=temperature, unit_system=self.unit_system, k_b=self.k_b, is_truncated=True
        )
        u_res = InternalEnergyAnalyzer.analyze(
            e_trunc, temperature=temperature, unit_system=self.unit_system, k_b=self.k_b, compare_derivative=False
        )
        f_res = FreeEnergyAnalyzer.analyze(
            e_trunc, temperature=temperature, unit_system=self.unit_system, k_b=self.k_b
        )
        s_res = ThermalEntropyAnalyzer.analyze(
            e_trunc, temperature=temperature, unit_system=self.unit_system, k_b=self.k_b
        )
        cv_res = HeatCapacityAnalyzer.analyze(
            e_trunc, temperature=temperature, unit_system=self.unit_system, k_b=self.k_b, compare_numerical_derivative=False
        )

        log_z_err = (
            0.0
            if (math.isinf(ana["log_partition_function"]) and math.isinf(pf.log_partition_function))
            else abs(ana["log_partition_function"] - pf.log_partition_function)
        )

        return OscillatorComparisonReport(
            temperature=float(temperature),
            beta=ana["beta"],
            num_states_truncated=int(num_states),
            analytical_log_z=ana["log_partition_function"],
            numerical_log_z=pf.log_partition_function,
            log_z_error=float(log_z_err),
            analytical_internal_energy=ana["internal_energy"],
            numerical_internal_energy=u_res.internal_energy,
            internal_energy_error=float(abs(ana["internal_energy"] - u_res.internal_energy)),
            analytical_free_energy=ana["helmholtz_free_energy"],
            numerical_free_energy=f_res.helmholtz_free_energy,
            free_energy_error=float(abs(ana["helmholtz_free_energy"] - f_res.helmholtz_free_energy)),
            analytical_entropy=ana["thermal_entropy"],
            numerical_entropy=s_res.thermal_entropy_direct,
            entropy_error=float(abs(ana["thermal_entropy"] - s_res.thermal_entropy_direct)),
            analytical_heat_capacity=ana["heat_capacity"],
            numerical_heat_capacity=cv_res.heat_capacity_fluctuation,
            heat_capacity_error=float(abs(ana["heat_capacity"] - cv_res.heat_capacity_fluctuation))
        )


@dataclass
class TwoLevelThermalReport:
    """Analytical and matrix-based thermal diagnostics for H = diag(E_0, E_1)."""
    temperature: float
    beta: float
    e0: float
    e1: float
    energy_gap: float
    thermal_density_matrix: ThermalDensityMatrix
    partition_function: float
    log_partition_function: float
    p0: float
    p1: float
    internal_energy: float
    helmholtz_free_energy: float
    thermal_entropy: float
    heat_capacity: float
    schottky_peak_temperature: float


class TwoLevelThermalSystem:
    """
    Canonical two-level quantum thermal benchmark system:
        H = [[E_0, 0],
             [0, E_1]]
    Includes exact analytical Schottky-anomaly thermodynamics and validated
    ThermalDensityMatrix construction.
    """

    SCHOTTKY_PEAK_X: float = 2.39935728051547  # Solution of x/2 = coth(x/2)

    def __init__(
        self,
        e0: float = 0.0,
        e1: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ):
        if not (math.isfinite(e0) and math.isfinite(e1)):
            raise ValueError("Energy levels e0 and e1 must be finite.")
        self.e0 = float(min(e0, e1))
        self.e1 = float(max(e0, e1))
        self.gap = self.e1 - self.e0
        self.unit_system = unit_system
        self.k_b = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)

    @property
    def hamiltonian(self) -> np.ndarray:
        return np.array([[self.e0, 0.0], [0.0, self.e1]], dtype=np.complex128)

    @property
    def schottky_peak_temperature(self) -> float:
        """Temperature at which the two-level heat capacity C_V attains its Schottky maximum."""
        if self.gap == 0.0:
            return 0.0
        return float(self.gap / (self.k_b * self.SCHOTTKY_PEAK_X))

    def analytical_properties(self, temperature: float) -> Dict[str, float]:
        """Evaluates exact closed-form two-level thermodynamics."""
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=self.unit_system, k_b=self.k_b)
        delta = self.gap

        if temperature == 0.0:
            if delta == 0.0:
                return {
                    "temperature": 0.0,
                    "beta": beta,
                    "log_partition_function": math.log(2.0) if self.e0 == 0.0 else float("-inf"),
                    "partition_function": 2.0 if self.e0 == 0.0 else 0.0,
                    "p0": 0.5,
                    "p1": 0.5,
                    "internal_energy": self.e0,
                    "helmholtz_free_energy": self.e0,
                    "thermal_entropy": self.k_b * math.log(2.0),
                    "heat_capacity": 0.0
                }
            return {
                "temperature": 0.0,
                "beta": beta,
                "log_partition_function": float("-inf") if self.e0 > 0 else (float("inf") if self.e0 < 0 else 0.0),
                "partition_function": 0.0 if self.e0 > 0 else (float("inf") if self.e0 < 0 else 1.0),
                "p0": 1.0,
                "p1": 0.0,
                "internal_energy": self.e0,
                "helmholtz_free_energy": self.e0,
                "thermal_entropy": 0.0,
                "heat_capacity": 0.0
            }

        x = beta * delta
        if x > 700.0:
            log_z_shifted = 0.0
            p0, p1 = 1.0, 0.0
            u_val = self.e0
            s_val = 0.0
            cv_val = 0.0
        else:
            exp_mx = math.exp(-x)
            log_z_shifted = math.log1p(exp_mx)
            p0 = 1.0 / (1.0 + exp_mx)
            p1 = exp_mx / (1.0 + exp_mx)
            u_val = self.e0 + delta * p1
            s_val = self.k_b * (log_z_shifted + x * p1)
            half_x = 0.5 * x
            cv_val = self.k_b * ((half_x / math.cosh(half_x)) ** 2) if delta > 0.0 else 0.0

        log_z = -beta * self.e0 + log_z_shifted
        z_val = float("inf") if log_z > 709.0 else (0.0 if log_z < -745.0 else math.exp(log_z))
        f_val = self.e0 - self.k_b * temperature * log_z_shifted

        return {
            "temperature": float(temperature),
            "beta": beta,
            "log_partition_function": float(log_z),
            "partition_function": float(z_val),
            "p0": float(p0),
            "p1": float(p1),
            "internal_energy": float(u_val),
            "helmholtz_free_energy": float(f_val),
            "thermal_entropy": float(s_val),
            "heat_capacity": float(cv_val)
        }

    def solve(self, temperature: float) -> TwoLevelThermalReport:
        """Constructs ThermalDensityMatrix and returns complete analytical/numerical report."""
        tdm = ThermalDensityMatrix.from_hamiltonian(
            self.hamiltonian, temperature=temperature, unit_system=self.unit_system, k_b=self.k_b
        )
        ana = self.analytical_properties(temperature)
        return TwoLevelThermalReport(
            temperature=float(temperature),
            beta=ana["beta"],
            e0=self.e0,
            e1=self.e1,
            energy_gap=self.gap,
            thermal_density_matrix=tdm,
            partition_function=ana["partition_function"],
            log_partition_function=ana["log_partition_function"],
            p0=ana["p0"],
            p1=ana["p1"],
            internal_energy=ana["internal_energy"],
            helmholtz_free_energy=ana["helmholtz_free_energy"],
            thermal_entropy=ana["thermal_entropy"],
            heat_capacity=ana["heat_capacity"],
            schottky_peak_temperature=self.schottky_peak_temperature
        )
