from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from schrodinger.wavefunctions.wavefunction import Wavefunction
from schrodinger.wavefunctions.orthogonality import OrthogonalityAnalyzer
from schrodinger.dynamics.time_dependent_engine import TimeDependentSolveResult
from schrodinger.coupled.coupled_evolution import CoupledEvolutionResult
from schrodinger.quantum_info.density_matrix import DensityMatrix
from schrodinger.quantum_info.purity_entropy import QuantumPurityAnalyzer, QuantumEntropyAnalyzer
from schrodinger.quantum_info.coherence import QuantumCoherenceAnalyzer
from schrodinger.quantum_info.entanglement import EntanglementAnalyzer
from schrodinger.quantum_info.fidelity import QuantumFidelityAnalyzer
from schrodinger.quantum_info.density_evolution import DensityEvolutionResult
from schrodinger.statistical.thermal_density import ThermalDensityMatrix


@dataclass
class UnifiedStateDynamicsReport:
    """Consolidated state, overlap, fidelity, coherence, entropy, and conservation report."""
    analysis_type: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    trajectories: Dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "analysis_type": self.analysis_type,
            "metrics": self.metrics,
            "diagnostics": self.diagnostics
        }


class AdvancedStateDynamicsAnalyzer:
    """
    Unifies advanced state and dynamics analytics across Milestones 14, 15, 16, 18, and 19
    without duplicating underlying operator or entropy calculations.
    """

    @staticmethod
    def analyze_stationary_states(wavefunctions: Sequence[Wavefunction]) -> UnifiedStateDynamicsReport:
        if not wavefunctions:
            raise ValueError("wavefunctions cannot be empty.")
        n = len(wavefunctions)
        x = wavefunctions[0].x
        overlap_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                overlap_mat[i, j] = abs(OrthogonalityAnalyzer.calculate_overlap(wavefunctions[i].psi, wavefunctions[j].psi, x))
        off_diag = overlap_mat - np.diag(np.diag(overlap_mat))
        return UnifiedStateDynamicsReport(
            analysis_type="stationary_eigenstates",
            metrics={
                "num_states": n,
                "energies": [float(w.energy) for w in wavefunctions],
                "max_off_diagonal_overlap": float(np.max(off_diag)) if n > 1 else 0.0,
                "expectation_x": [float(w.expectation_x) for w in wavefunctions]
            },
            trajectories={"overlap_matrix": overlap_mat}
        )

    @staticmethod
    def analyze_wavepacket_evolution(
        solve_result: TimeDependentSolveResult,
        is_time_dependent_hamiltonian: bool = False
    ) -> UnifiedStateDynamicsReport:
        evo = solve_result.evolution
        x = evo.grid.grid
        psi_0 = evo.initial_state.psi
        survival_fidelities = np.array(
            [abs(OrthogonalityAnalyzer.calculate_overlap(psi_0, st, x)) ** 2 for st in evo.states],
            dtype=np.float64
        )
        metrics: Dict[str, Any] = {
            "num_snapshots": len(evo.states),
            "max_norm_deviation": float(np.max(np.abs(evo.norms - 1.0))),
            "final_survival_fidelity": float(survival_fidelities[-1]),
            "min_survival_fidelity": float(np.min(survival_fidelities))
        }
        trajs: Dict[str, np.ndarray] = {
            "times": evo.times.copy(),
            "norms": evo.norms.copy(),
            "survival_fidelity": survival_fidelities
        }
        diags: List[str] = []
        if solve_result.observables is not None:
            e = solve_result.observables.total_energy
            e_drift = float(np.max(np.abs(e - e[0])))
            metrics["max_energy_drift"] = e_drift
            metrics["final_expectation_x"] = float(solve_result.observables.expectation_x[-1])
            metrics["final_expectation_p"] = float(solve_result.observables.expectation_p[-1])
            trajs["expectation_x"] = solve_result.observables.expectation_x.copy()
            trajs["total_energy"] = e.copy()
            if (not is_time_dependent_hamiltonian) and e_drift > 1e-2:
                diags.append(f"Elevated energy drift ({e_drift:.2e}) for static Hamiltonian.")

        return UnifiedStateDynamicsReport("wavepacket_evolution", metrics, trajs, diags)

    @staticmethod
    def analyze_coupled_dynamics(evolution_result: CoupledEvolutionResult) -> UnifiedStateDynamicsReport:
        traj = evolution_result.channel_trajectory
        return UnifiedStateDynamicsReport(
            analysis_type="coupled_channel_dynamics",
            metrics={
                "num_channels": evolution_result.initial_state.num_channels,
                "initial_populations": [float(v) for v in traj.initial_populations],
                "final_populations": [float(v) for v in traj.final_populations],
                "net_population_transfer": [float(v) for v in traj.net_population_transfer],
                "max_population_transfer": [float(v) for v in traj.max_population_transfer],
                "max_conservation_error": float(traj.max_conservation_error)
            },
            trajectories={
                "times": traj.times.copy(),
                "populations_over_time": traj.populations_over_time.copy()
            }
        )

    @staticmethod
    def analyze_density_evolution(
        evolution: DensityEvolutionResult,
        reference_state: Optional[DensityMatrix] = None,
        log_base: float = 2.0
    ) -> UnifiedStateDynamicsReport:
        ref = reference_state if reference_state is not None else evolution.initial_state
        fidelities = np.array(
            [QuantumFidelityAnalyzer.mixed_state_fidelity(ref, st) for st in evolution.states],
            dtype=np.float64
        )
        entropies = np.array(
            [QuantumEntropyAnalyzer.von_neumann_entropy(st, base=log_base) for st in evolution.states],
            dtype=np.float64
        )
        return UnifiedStateDynamicsReport(
            analysis_type="density_matrix_evolution",
            metrics={
                "conservation_verified": evolution.conservation_verified,
                "max_trace_error": evolution.max_trace_error,
                "max_purity_drift": evolution.max_purity_drift,
                "max_entropy_drift": float(np.max(np.abs(entropies - entropies[0]))),
                "initial_l1_coherence": float(evolution.l1_coherence_over_time[0]),
                "final_l1_coherence": float(evolution.l1_coherence_over_time[-1]),
                "final_fidelity_vs_reference": float(fidelities[-1])
            },
            trajectories={
                "times": evolution.times.copy(),
                "fidelities": fidelities,
                "von_neumann_entropies": entropies,
                "l1_coherences": evolution.l1_coherence_over_time.copy(),
                "purities": evolution.purities.copy()
            }
        )

    @staticmethod
    def analyze_thermal_and_quantum_state(
        state: DensityMatrix,
        bipartite_dims: Optional[tuple] = None,
        thermal_source: Optional[ThermalDensityMatrix] = None
    ) -> UnifiedStateDynamicsReport:
        pur = QuantumPurityAnalyzer.analyze(state)
        ent = QuantumEntropyAnalyzer.analyze(state, base=2.0)
        coh = QuantumCoherenceAnalyzer.analyze(state)
        metrics: Dict[str, Any] = {
            "classification": pur.classification,
            "purity": pur.purity,
            "rank": pur.rank,
            "von_neumann_entropy_bits": ent.von_neumann_entropy,
            "linear_entropy": ent.linear_entropy,
            "l1_coherence": coh.l1_norm_coherence
        }
        if bipartite_dims is not None:
            ent_rep = EntanglementAnalyzer.analyze_bipartite(state, bipartite_dims[0], bipartite_dims[1], base=2.0)
            metrics["is_entangled"] = ent_rep.is_entangled
            metrics["subsystem_a_entropy"] = ent_rep.subsystem_a_entropy
            metrics["entanglement_entropy"] = ent_rep.entanglement_entropy
        if thermal_source is not None:
            metrics["temperature"] = thermal_source.temperature
            metrics["beta"] = thermal_source.beta
            metrics["log_partition_function"] = thermal_source.log_partition_function
        return UnifiedStateDynamicsReport("density_and_thermal_state", metrics)
