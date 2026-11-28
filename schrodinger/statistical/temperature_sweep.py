from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence
import numpy as np
from .thermal_density import ThermalConstants
from .partition_function import PartitionFunctionEngine
from .thermodynamics import (
    InternalEnergyAnalyzer,
    FreeEnergyAnalyzer,
    ThermalEntropyAnalyzer,
    HeatCapacityAnalyzer
)
from .thermal_populations import ThermalPopulationAnalyzer


@dataclass
class TemperatureSweepReport:
    """Structured thermodynamic dataset over a linear or logarithmic temperature grid."""
    temperatures: np.ndarray
    betas: np.ndarray
    scale: Literal["linear", "log", "custom"]
    log_partition_functions: np.ndarray
    partition_functions: np.ndarray
    internal_energies: np.ndarray
    helmholtz_free_energies: np.ndarray
    thermal_entropies: np.ndarray
    heat_capacities: np.ndarray
    energy_variances: np.ndarray
    purities: np.ndarray
    populations: np.ndarray
    low_temperature_summary: Dict[str, float]
    high_temperature_summary: Dict[str, float]
    anomalies: List[str]
    is_thermodynamically_consistent: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperatures": self.temperatures.tolist(),
            "betas": self.betas.tolist(),
            "scale": self.scale,
            "log_partition_functions": self.log_partition_functions.tolist(),
            "partition_functions": self.partition_functions.tolist(),
            "internal_energies": self.internal_energies.tolist(),
            "helmholtz_free_energies": self.helmholtz_free_energies.tolist(),
            "thermal_entropies": self.thermal_entropies.tolist(),
            "heat_capacities": self.heat_capacities.tolist(),
            "energy_variances": self.energy_variances.tolist(),
            "purities": self.purities.tolist(),
            "low_temperature_summary": self.low_temperature_summary,
            "high_temperature_summary": self.high_temperature_summary,
            "anomalies": self.anomalies,
            "is_thermodynamically_consistent": self.is_thermodynamically_consistent
        }


class TemperatureSweepEngine:
    """
    Evaluates canonical thermodynamic properties and level occupations over
    linear, logarithmic, or custom temperature ranges while checking physical
    monotonicity (dU/dT >= 0, dS/dT >= 0, C_V >= 0) and numerical anomalies.
    """

    @staticmethod
    def generate_grid(
        t_min: float,
        t_max: float,
        num_points: int = 25,
        scale: Literal["linear", "log"] = "linear"
    ) -> np.ndarray:
        if num_points < 2:
            raise ValueError("num_points must be >= 2.")
        if t_max <= t_min:
            raise ValueError(f"t_max ({t_max}) must exceed t_min ({t_min}).")
        if scale == "linear":
            if t_min < 0.0:
                raise ValueError("t_min must be >= 0.")
            return np.linspace(t_min, t_max, int(num_points), dtype=np.float64)
        if scale == "log":
            if t_min <= 0.0:
                raise ValueError("Logarithmic temperature sampling requires t_min > 0.")
            return np.geomspace(t_min, t_max, int(num_points), dtype=np.float64)
        raise ValueError("scale must be 'linear' or 'log'.")

    @classmethod
    def run_sweep(
        cls,
        energies: Sequence[float],
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
        num_points: int = 25,
        scale: Literal["linear", "log"] = "linear",
        temperatures: Optional[Sequence[float]] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        is_truncated: bool = False
    ) -> TemperatureSweepReport:
        if temperatures is not None:
            t_grid = np.sort(np.asarray(temperatures, dtype=np.float64).ravel())
            if t_grid.size < 2:
                raise ValueError("temperatures must contain at least 2 points.")
            used_scale: Literal["linear", "log", "custom"] = "custom"
        else:
            if t_min is None or t_max is None:
                raise ValueError("Provide either `temperatures` or both `t_min` and `t_max`.")
            t_grid = cls.generate_grid(t_min, t_max, num_points=num_points, scale=scale)
            used_scale = scale

        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        m = t_grid.size
        n_levels = e_arr.size

        betas = np.zeros(m, dtype=np.float64)
        log_zs = np.zeros(m, dtype=np.float64)
        zs = np.zeros(m, dtype=np.float64)
        u_vals = np.zeros(m, dtype=np.float64)
        f_vals = np.zeros(m, dtype=np.float64)
        s_vals = np.zeros(m, dtype=np.float64)
        cv_vals = np.zeros(m, dtype=np.float64)
        var_vals = np.zeros(m, dtype=np.float64)
        purities = np.zeros(m, dtype=np.float64)
        pops = np.zeros((m, n_levels), dtype=np.float64)
        anomalies: List[str] = []

        for idx, t_val in enumerate(t_grid):
            t_f = float(t_val)
            pf = PartitionFunctionEngine.calculate(
                e_arr, temperature=t_f, unit_system=unit_system, k_b=k_b, is_truncated=is_truncated
            )
            u_res = InternalEnergyAnalyzer.analyze(
                e_arr, t_f, unit_system=unit_system, k_b=k_b, compare_derivative=False
            )
            f_res = FreeEnergyAnalyzer.analyze(e_arr, t_f, unit_system=unit_system, k_b=k_b)
            s_res = ThermalEntropyAnalyzer.analyze(e_arr, t_f, unit_system=unit_system, k_b=k_b)
            cv_res = HeatCapacityAnalyzer.analyze(
                e_arr, t_f, unit_system=unit_system, k_b=k_b, compare_numerical_derivative=False
            )
            pop_res = ThermalPopulationAnalyzer.analyze(e_arr, t_f, unit_system=unit_system, k_b=k_b)

            betas[idx] = pf.beta
            log_zs[idx] = pf.log_partition_function
            zs[idx] = pf.partition_function
            u_vals[idx] = u_res.internal_energy
            f_vals[idx] = f_res.helmholtz_free_energy
            s_vals[idx] = s_res.thermal_entropy_direct
            cv_vals[idx] = cv_res.heat_capacity_fluctuation
            var_vals[idx] = u_res.energy_variance
            pops[idx, :] = pop_res.probabilities
            purities[idx] = float(np.sum(pop_res.probabilities ** 2))

            if not pop_res.is_normalized:
                anomalies.append(f"Population normalization failed at T={t_f:.4g}.")
            if cv_vals[idx] < -1e-12:
                anomalies.append(f"Negative heat capacity detected at T={t_f:.4g}: C_V={cv_vals[idx]:.2e}.")

        # Thermodynamic monotonicity checks: U(T) and S(T) must be non-decreasing with T
        if np.any(np.diff(u_vals) < -1e-9):
            anomalies.append("Internal energy U(T) decreased with increasing temperature.")
        if np.any(np.diff(s_vals) < -1e-9):
            anomalies.append("Thermal entropy S(T) decreased with increasing temperature.")

        low_summary = {
            "temperature": float(t_grid[0]),
            "internal_energy": float(u_vals[0]),
            "thermal_entropy": float(s_vals[0]),
            "heat_capacity": float(cv_vals[0]),
            "ground_state_population": float(pops[0, 0]),
            "purity": float(purities[0])
        }
        high_summary = {
            "temperature": float(t_grid[-1]),
            "internal_energy": float(u_vals[-1]),
            "thermal_entropy": float(s_vals[-1]),
            "heat_capacity": float(cv_vals[-1]),
            "ground_state_population": float(pops[-1, 0]),
            "purity": float(purities[-1])
        }

        return TemperatureSweepReport(
            temperatures=t_grid,
            betas=betas,
            scale=used_scale,
            log_partition_functions=log_zs,
            partition_functions=zs,
            internal_energies=u_vals,
            helmholtz_free_energies=f_vals,
            thermal_entropies=s_vals,
            heat_capacities=cv_vals,
            energy_variances=var_vals,
            purities=purities,
            populations=pops,
            low_temperature_summary=low_summary,
            high_temperature_summary=high_summary,
            anomalies=anomalies,
            is_thermodynamically_consistent=(len(anomalies) == 0)
        )
