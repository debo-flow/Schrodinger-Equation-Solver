import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .density_matrix import DensityMatrix, QuantumStateValidator
from .quantum_state import QuantumState
from .purity_entropy import QuantumPurityAnalyzer, QuantumEntropyAnalyzer
from .observables import DensityMatrixObservables, OperatorLike
from .coherence import QuantumCoherenceAnalyzer
from .partial_trace import PartialTraceEngine
from .entanglement import EntanglementAnalyzer
from .fidelity import QuantumFidelityAnalyzer
from .quantum_channels import QuantumChannel
from .density_evolution import (
    DensityEvolutionConfig,
    DensityMatrixEvolution,
    HamiltonianInput
)


@dataclass
class QuantumInformationReport:
    """Comprehensive JSON-compatible Quantum Information & Density Matrix report."""
    state_classification: str
    dimension: int
    trace: float
    hermiticity_error: float
    min_eigenvalue: float
    purity: float
    rank: int
    log_base: float
    von_neumann_entropy: float
    linear_entropy: float
    renyi_entropies: Dict[str, float]
    coherence_info: Dict[str, Any]
    observable_expectations: Dict[str, float]
    reduced_density_info: Optional[Dict[str, Any]]
    entanglement_info: Optional[Dict[str, Any]]
    state_comparison_info: Optional[Dict[str, Any]]
    channel_info: Optional[Dict[str, Any]]
    evolution_conservation_info: Optional[Dict[str, Any]]
    warnings: List[str]
    validation_passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path


class QuantumInformationEngine:
    """
    Unified high-level orchestrator for Milestone 18 Quantum Information workflows.
    Executes validation, purity/entropy analysis, coherence metrics, observable
    expectations, partial trace, bipartite entanglement analysis, state fidelity/distance,
    quantum channel application, closed-system time evolution, and JSON reporting.
    """

    def __init__(self, log_base: float = 2.0):
        self.log_base = QuantumEntropyAnalyzer._validate_base(log_base)

    def analyze_state(
        self,
        state: Union[QuantumState, DensityMatrix],
        observables: Optional[Dict[str, OperatorLike]] = None,
        reference_basis_unitary: Optional[np.ndarray] = None,
        bipartite_dims: Optional[Tuple[int, int]] = None,
        reference_state: Optional[Union[QuantumState, DensityMatrix]] = None,
        channel: Optional[QuantumChannel] = None,
        evolution_hamiltonian: Optional[HamiltonianInput] = None,
        evolution_config: Optional[DensityEvolutionConfig] = None
    ) -> QuantumInformationReport:
        """Runs the complete quantum information workflow and compiles a JSON-ready report."""
        rho = state.density_matrix if isinstance(state, QuantumState) else state
        val = QuantumStateValidator.assert_valid(rho)
        warnings: List[str] = []

        pur_rep = QuantumPurityAnalyzer.analyze(rho)
        ent_rep = QuantumEntropyAnalyzer.analyze(rho, base=self.log_base)
        coh_rep = QuantumCoherenceAnalyzer.analyze(
            rho, basis_unitary=reference_basis_unitary, base=self.log_base
        )
        if not ent_rep.bounds_valid:
            warnings.append("Entropy values fell outside theoretical bounds.")

        # Custom Hermitian observables
        obs_out: Dict[str, float] = {}
        if observables is not None:
            for name, op in observables.items():
                obs_out[name] = float(DensityMatrixObservables.expectation(rho, op, require_hermitian=True))

        # Partial trace & bipartite entanglement
        reduced_info: Optional[Dict[str, Any]] = None
        entanglement_info: Optional[Dict[str, Any]] = None
        eff_dims = bipartite_dims
        if eff_dims is None and rho.subsystem_dims is not None and len(rho.subsystem_dims) == 2:
            eff_dims = (rho.subsystem_dims[0], rho.subsystem_dims[1])

        if eff_dims is not None:
            dim_a, dim_b = eff_dims
            ent_an = EntanglementAnalyzer.analyze_bipartite(
                rho, dim_a=dim_a, dim_b=dim_b, base=self.log_base
            )
            reduced_info = {
                "subsystem_dims": [dim_a, dim_b],
                "rho_a_dimension": ent_an.reduced_rho_a.dimension,
                "rho_a_trace": float(np.real(ent_an.reduced_rho_a.trace)),
                "rho_a_purity": QuantumPurityAnalyzer.purity(ent_an.reduced_rho_a),
                "rho_b_dimension": ent_an.reduced_rho_b.dimension,
                "rho_b_trace": float(np.real(ent_an.reduced_rho_b.trace)),
                "rho_b_purity": QuantumPurityAnalyzer.purity(ent_an.reduced_rho_b)
            }
            entanglement_info = {
                "is_global_state_pure": ent_an.is_global_state_pure,
                "subsystem_a_entropy": ent_an.subsystem_a_entropy,
                "subsystem_b_entropy": ent_an.subsystem_b_entropy,
                "entanglement_entropy": ent_an.entanglement_entropy,
                "is_entangled": ent_an.is_entangled,
                "schmidt_rank": ent_an.schmidt.schmidt_rank if ent_an.schmidt is not None else None,
                "schmidt_coefficients": (
                    [float(c) for c in ent_an.schmidt.schmidt_coefficients]
                    if ent_an.schmidt is not None
                    else None
                ),
                "classification_note": ent_an.classification_note
            }

        # State comparison (fidelity & trace distance)
        comp_info: Optional[Dict[str, Any]] = None
        if reference_state is not None:
            fid_rep = QuantumFidelityAnalyzer.compare(state, reference_state)
            comp_info = {
                "fidelity": fid_rep.fidelity,
                "trace_distance": fid_rep.trace_distance,
                "hilbert_schmidt_distance": fid_rep.hilbert_schmidt_distance,
                "pure_state_overlap": fid_rep.pure_state_overlap,
                "fuchs_van_de_graaf_satisfied": fid_rep.fuchs_van_de_graaf_satisfied
            }
            if not fid_rep.fuchs_van_de_graaf_satisfied:
                warnings.append("Fuchs-van de Graaf inequality check failed.")

        # Quantum channel application
        chan_info: Optional[Dict[str, Any]] = None
        if channel is not None:
            ch_rep = channel.apply_with_report(rho)
            chan_info = {
                "channel_name": ch_rep.channel_name,
                "num_kraus_operators": channel.completeness_report.num_operators,
                "completeness_error": channel.completeness_report.completeness_error,
                "output_purity": QuantumPurityAnalyzer.purity(ch_rep.output_state),
                "output_von_neumann_entropy": QuantumEntropyAnalyzer.von_neumann_entropy(
                    ch_rep.output_state, base=self.log_base
                ),
                "trace_change": ch_rep.trace_change,
                "min_eigenvalue": ch_rep.min_eigenvalue,
                "trace_preserved": ch_rep.trace_preserved,
                "positivity_preserved": ch_rep.positivity_preserved
            }
            if not (ch_rep.trace_preserved and ch_rep.positivity_preserved):
                warnings.append("Quantum channel output failed trace or positivity check.")

        # Closed-system von Neumann evolution
        evo_info: Optional[Dict[str, Any]] = None
        if evolution_hamiltonian is not None:
            cfg = evolution_config if evolution_config is not None else DensityEvolutionConfig()
            evo_res = DensityMatrixEvolution.propagate(rho, evolution_hamiltonian, config=cfg)
            evo_info = {
                "method_used": evo_res.method_used,
                "num_steps": evo_res.num_steps,
                "max_trace_error": evo_res.max_trace_error,
                "max_hermiticity_error": evo_res.max_hermiticity_error,
                "min_eigenvalue_over_time": evo_res.min_eigenvalue_over_time,
                "max_purity_drift": evo_res.max_purity_drift,
                "final_l1_coherence": float(evo_res.l1_coherence_over_time[-1]),
                "conservation_verified": evo_res.conservation_verified
            }
            warnings.extend(evo_res.warnings)

        return QuantumInformationReport(
            state_classification=pur_rep.classification,
            dimension=rho.dimension,
            trace=val.trace_real,
            hermiticity_error=val.hermiticity_error,
            min_eigenvalue=val.min_eigenvalue,
            purity=pur_rep.purity,
            rank=pur_rep.rank,
            log_base=self.log_base,
            von_neumann_entropy=ent_rep.von_neumann_entropy,
            linear_entropy=ent_rep.linear_entropy,
            renyi_entropies={str(k): v for k, v in ent_rep.renyi_entropies.items()},
            coherence_info={
                "reference_basis": coh_rep.reference_basis,
                "l1_norm_coherence": coh_rep.l1_norm_coherence,
                "max_l1_norm_coherence": coh_rep.max_l1_norm_coherence,
                "relative_entropy_coherence": coh_rep.relative_entropy_coherence,
                "is_coherent": coh_rep.is_coherent,
                "basis_dependence_note": coh_rep.basis_dependence_note
            },
            observable_expectations=obs_out,
            reduced_density_info=reduced_info,
            entanglement_info=entanglement_info,
            state_comparison_info=comp_info,
            channel_info=chan_info,
            evolution_conservation_info=evo_info,
            warnings=warnings,
            validation_passed=(val.is_valid and len(warnings) == 0)
        )
