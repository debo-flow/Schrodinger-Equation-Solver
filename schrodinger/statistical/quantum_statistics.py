import math
from dataclasses import dataclass
from typing import Literal, Optional, Union
import numpy as np
from .thermal_density import ThermalConstants


@dataclass
class QuantumStatisticsResult:
    """Single-particle occupation distribution comparison summary."""
    statistics_type: Literal["bose_einstein", "fermi_dirac"]
    energies: np.ndarray
    temperature: float
    beta: float
    chemical_potential: float
    occupations: np.ndarray
    classical_maxwell_boltzmann: np.ndarray
    max_deviation_from_classical: float
    scope_note: str


class QuantumStatisticsEngine:
    """
    Overflow-safe single-particle Bose-Einstein and Fermi-Dirac statistical
    distribution functions:
        n_B(E) = 1 / (exp(beta * (E - mu)) - 1),   requires E > mu
        n_F(E) = 1 / (exp(beta * (E - mu)) + 1)

    NOTE: These represent equilibrium single-particle occupation numbers for ideal
    non-interacting quantum gases, NOT a full interacting many-body solver.
    """

    @staticmethod
    def bose_einstein(
        energies: Union[float, np.ndarray],
        temperature: float,
        chemical_potential: float = 0.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> Union[float, np.ndarray]:
        """
        Evaluates Bose-Einstein occupation n_B(E) = 1 / (exp(beta*(E - mu)) - 1).
        Strictly enforces E > mu to avoid unphysical negative occupations or singularity.
        """
        is_scalar = np.isscalar(energies) or (isinstance(energies, np.ndarray) and energies.ndim == 0)
        e_arr = np.atleast_1d(energies).astype(np.float64)
        if not np.all(np.isfinite(e_arr)):
            raise ValueError("energies must be finite.")
        if not math.isfinite(chemical_potential):
            raise ValueError("chemical_potential mu must be finite.")
        if np.any(e_arr <= chemical_potential):
            raise ValueError(
                f"Bose-Einstein distribution requires all energies E > chemical_potential ({chemical_potential})."
            )

        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)

        if math.isinf(beta):
            out = np.zeros_like(e_arr, dtype=np.float64)
        else:
            x = beta * (e_arr - chemical_potential)
            out = np.zeros_like(e_arr, dtype=np.float64)
            active = x < 700.0
            if np.any(active):
                out[active] = 1.0 / np.expm1(x[active])

        return float(out[0]) if is_scalar else out

    @staticmethod
    def fermi_dirac(
        energies: Union[float, np.ndarray],
        temperature: float,
        chemical_potential: float = 0.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> Union[float, np.ndarray]:
        """
        Evaluates Fermi-Dirac occupation n_F(E) = 1 / (exp(beta*(E - mu)) + 1) in [0, 1].
        Handles exact T = 0 (step function) and extreme exponents without overflow.
        """
        is_scalar = np.isscalar(energies) or (isinstance(energies, np.ndarray) and energies.ndim == 0)
        e_arr = np.atleast_1d(energies).astype(np.float64)
        if not np.all(np.isfinite(e_arr)):
            raise ValueError("energies must be finite.")
        if not math.isfinite(chemical_potential):
            raise ValueError("chemical_potential mu must be finite.")

        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)

        if math.isinf(beta):
            out = np.where(e_arr < chemical_potential, 1.0, np.where(e_arr > chemical_potential, 0.0, 0.5))
        else:
            x = beta * (e_arr - chemical_potential)
            out = np.empty_like(x, dtype=np.float64)
            pos = x >= 0.0
            if np.any(pos):
                emx = np.exp(np.maximum(-x[pos], -745.0))
                out[pos] = emx / (1.0 + emx)
            neg = ~pos
            if np.any(neg):
                ex = np.exp(np.maximum(x[neg], -745.0))
                out[neg] = 1.0 / (1.0 + ex)

        return float(out[0]) if is_scalar else out

    @staticmethod
    def maxwell_boltzmann(
        energies: Union[float, np.ndarray],
        temperature: float,
        chemical_potential: float = 0.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> Union[float, np.ndarray]:
        """Evaluates classical Maxwell-Boltzmann limit n_MB(E) = exp(-beta*(E - mu))."""
        is_scalar = np.isscalar(energies) or (isinstance(energies, np.ndarray) and energies.ndim == 0)
        e_arr = np.atleast_1d(energies).astype(np.float64)
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)

        if math.isinf(beta):
            out = np.where(e_arr > chemical_potential, 0.0, np.where(e_arr == chemical_potential, 1.0, float("inf")))
        else:
            arg = -beta * (e_arr - chemical_potential)
            out = np.where(arg > 709.0, float("inf"), np.exp(np.maximum(arg, -745.0)))
        return float(out[0]) if is_scalar else out

    @classmethod
    def analyze_distribution(
        cls,
        statistics_type: Literal["bose_einstein", "fermi_dirac"],
        energies: np.ndarray,
        temperature: float,
        chemical_potential: float = 0.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> QuantumStatisticsResult:
        """Evaluates quantum occupation alongside the classical Maxwell-Boltzmann limit."""
        e_arr = np.asarray(energies, dtype=np.float64).ravel()
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)

        if statistics_type == "bose_einstein":
            occ = np.asarray(
                cls.bose_einstein(e_arr, temperature, chemical_potential, unit_system=unit_system, k_b=kb_val),
                dtype=np.float64
            )
        elif statistics_type == "fermi_dirac":
            occ = np.asarray(
                cls.fermi_dirac(e_arr, temperature, chemical_potential, unit_system=unit_system, k_b=kb_val),
                dtype=np.float64
            )
        else:
            raise ValueError("statistics_type must be 'bose_einstein' or 'fermi_dirac'.")

        mb = np.asarray(
            cls.maxwell_boltzmann(e_arr, temperature, chemical_potential, unit_system=unit_system, k_b=kb_val),
            dtype=np.float64
        )
        finite_mask = np.isfinite(mb) & np.isfinite(occ)
        max_dev = float(np.max(np.abs(occ[finite_mask] - mb[finite_mask]))) if np.any(finite_mask) else float("inf")

        return QuantumStatisticsResult(
            statistics_type=statistics_type,
            energies=e_arr,
            temperature=float(temperature),
            beta=beta,
            chemical_potential=float(chemical_potential),
            occupations=occ,
            classical_maxwell_boltzmann=mb,
            max_deviation_from_classical=max_dev,
            scope_note=(
                "Single-particle ideal quantum gas distribution function; distinct from an "
                "interacting many-body Fock-space quantum solver."
            )
        )
