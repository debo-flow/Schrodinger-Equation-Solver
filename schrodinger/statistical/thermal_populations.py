from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence
import numpy as np
from .thermal_density import ThermalConstants, stable_boltzmann_weights


@dataclass
class DegenerateLevelPopulation:
    """Grouped population summary for an energy level with degeneracy >= 1."""
    level_index: int
    energy: float
    degeneracy: int
    state_indices: List[int]
    per_state_probability: float
    total_level_probability: float


@dataclass
class ThermalPopulationReport:
    """Thermal Boltzmann occupation distribution and degenerate manifold report."""
    temperature: float
    beta: float
    energies: np.ndarray
    probabilities: np.ndarray
    total_probability: float
    normalization_error: float
    ground_state_probability: float
    ground_manifold_probability: float
    excited_states_probability: float
    most_probable_level: int
    effective_number_of_states: float
    degenerate_levels: List[DegenerateLevelPopulation]
    is_normalized: bool


class ThermalPopulationAnalyzer:
    """
    Computes and analyzes canonical thermal occupation probabilities:
        p_n = exp(-beta * E_n) / Z
    handling degenerate energy manifolds and verifying sum(p_n) = 1.
    """

    @staticmethod
    def group_degenerate_levels(
        energies: np.ndarray,
        probabilities: np.ndarray,
        degeneracy_tolerance: float = 1e-8
    ) -> List[DegenerateLevelPopulation]:
        """Groups eigenstates whose energies agree within `degeneracy_tolerance`."""
        levels: List[DegenerateLevelPopulation] = []
        n = energies.size
        if n == 0:
            return levels

        group_indices = [0]
        level_idx = 0
        for i in range(1, n):
            if abs(energies[i] - energies[group_indices[0]]) <= degeneracy_tolerance:
                group_indices.append(i)
            else:
                e_mean = float(np.mean(energies[group_indices]))
                tot_p = float(np.sum(probabilities[group_indices]))
                deg = len(group_indices)
                levels.append(
                    DegenerateLevelPopulation(
                        level_index=level_idx,
                        energy=e_mean,
                        degeneracy=deg,
                        state_indices=list(group_indices),
                        per_state_probability=tot_p / float(deg),
                        total_level_probability=tot_p
                    )
                )
                level_idx += 1
                group_indices = [i]

        e_mean = float(np.mean(energies[group_indices]))
        tot_p = float(np.sum(probabilities[group_indices]))
        deg = len(group_indices)
        levels.append(
            DegenerateLevelPopulation(
                level_index=level_idx,
                energy=e_mean,
                degeneracy=deg,
                state_indices=list(group_indices),
                per_state_probability=tot_p / float(deg),
                total_level_probability=tot_p
            )
        )
        return levels

    @classmethod
    def analyze(
        cls,
        energies: Sequence[float],
        temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        degeneracy_tolerance: float = 1e-8,
        norm_tolerance: float = 1e-8
    ) -> ThermalPopulationReport:
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        probs, _, _ = stable_boltzmann_weights(e_arr, beta, ground_degeneracy_tol=degeneracy_tolerance)

        total_prob = float(np.sum(probs))
        norm_err = abs(total_prob - 1.0)
        levels = cls.group_degenerate_levels(e_arr, probs, degeneracy_tolerance=degeneracy_tolerance)

        ground_manifold_p = levels[0].total_level_probability
        excited_p = float(max(0.0, total_prob - ground_manifold_p))
        most_prob_lvl = int(np.argmax([lvl.total_level_probability for lvl in levels]))
        # Participation ratio / inverse purity = 1 / sum(p_n^2)
        purity = float(np.sum(probs ** 2))
        eff_states = float(1.0 / purity) if purity > 0.0 else float(e_arr.size)

        return ThermalPopulationReport(
            temperature=float(temperature),
            beta=beta,
            energies=e_arr,
            probabilities=probs,
            total_probability=total_prob,
            normalization_error=float(norm_err),
            ground_state_probability=float(probs[0]),
            ground_manifold_probability=float(ground_manifold_p),
            excited_states_probability=excited_p,
            most_probable_level=most_prob_lvl,
            effective_number_of_states=eff_states,
            degenerate_levels=levels,
            is_normalized=(norm_err <= norm_tolerance)
        )

    @classmethod
    def population_vs_temperature(
        cls,
        energies: Sequence[float],
        temperatures: Sequence[float],
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> np.ndarray:
        """Returns 2D array of shape (len(temperatures), len(energies)) of p_n(T)."""
        e_arr = np.sort(np.asarray(energies, dtype=np.float64).ravel())
        out = np.zeros((len(temperatures), e_arr.size), dtype=np.float64)
        for idx, t in enumerate(temperatures):
            rep = cls.analyze(e_arr, float(t), unit_system=unit_system, k_b=k_b)
            out[idx, :] = rep.probabilities
        return out
