"""
Many-Body ED Observables & Canonical Thermal Density Matrices (Milestone 40).

Integrates `EDResult` with Milestone 39's `ManyBodyObservables`,
`ModeEntanglementAnalyzer`, and `FockDensityMatrix`:
  1. `EDObservableEngine`: energy & variance, operator expectations <psi|A|psi>
     with mandatory Hermitian observable validation, particle-number statistics,
     mode occupations, 1-RDM, pair correlations, and mode entanglement.
  2. `ManyBodyThermalEngine`:
       - Pure ground-state density matrix rho = |psi_0><psi_0|
       - Degenerate ground-state equal-weight ensemble
       - Canonical thermal state rho(beta) = exp(-beta H) / Z via overflow-safe
         log-sum-exp arithmetic, explicitly auditing whether the calculation uses
         the COMPLETE spectrum or a TRUNCATED low-energy spectrum (refusing
         truncated thermal claims unless `allow_truncated=True` is passed).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.fock.density_observables import FockDensityMatrix, ManyBodyObservables
from schrodinger.fock.entanglement import ModeEntanglementAnalyzer, ModeEntanglementReport
from schrodinger.fock.state import ManyBodyState
from .hamiltonian import ManyBodyHamiltonian
from .solver import EDResult


@dataclass(frozen=True)
class ThermalSpectrumReport:
    """Canonical thermal observables and explicit complete-vs-truncated spectrum audit."""
    beta: float
    temperature: float
    is_complete_spectrum: bool
    num_states_used: int
    total_hilbert_dim: int
    log_partition_function: float
    partition_function: float
    internal_energy: float
    energy_variance: float
    heat_capacity: float
    free_energy: float
    entropy_nats: float
    boltzmann_weights: np.ndarray
    density_matrix: Optional[FockDensityMatrix]
    note: str


class EDObservableEngine:
    """Validated expectation values, variances, and correlation analysis on ED eigenstates."""

    @staticmethod
    def operator_expectation_and_variance(
        state: ManyBodyState,
        operator: Union[np.ndarray, sparse.spmatrix, ManyBodyHamiltonian],
        require_hermitian: bool = True,
        tol: float = 1e-9
    ) -> Tuple[complex, float]:
        """
        Computes (<psi|A|psi>, Var(A) = <A^2> - <A>^2) for a normalized `ManyBodyState`,
        validating Hermiticity of `operator` when `require_hermitian=True`.
        """
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError(f"State '{state.label}' must be normalized.")
        vec = state.to_dense_vector()

        if isinstance(operator, ManyBodyHamiltonian):
            if require_hermitian:
                rep = operator.validate(tol=tol)
                if not rep.is_hermitian:
                    raise InvalidPhysicalParameterError("Observable Hamiltonian is not Hermitian.")
            av = operator.as_linear_operator().matvec(vec)
            a2v = operator.as_linear_operator().matvec(av)
        else:
            op_sp = operator.tocsr().astype(np.complex128) if sparse.issparse(operator) else sparse.csr_matrix(np.asarray(operator, dtype=np.complex128))
            if op_sp.shape != (vec.size, vec.size):
                raise InvalidPhysicalParameterError(f"Operator shape {op_sp.shape} != ({vec.size}, {vec.size}).")
            if require_hermitian:
                diff = op_sp - op_sp.conj().T
                h_err = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
                if h_err > tol:
                    raise InvalidPhysicalParameterError(f"Observable operator is not Hermitian (err={h_err:.3e}).")
            av = op_sp @ vec
            a2v = op_sp @ av

        mean = complex(np.vdot(vec, av))
        mean2 = complex(np.vdot(vec, a2v))
        var = float(max(0.0, np.real(mean2 - mean * np.conj(mean))))
        return mean, var

    @classmethod
    def eigenstate_report(
        cls,
        ed_result: EDResult,
        state_index: int = 0,
        modes_a: Optional[Sequence[Union[int, str]]] = None
    ) -> Dict[str, Any]:
        """Comprehensive observable summary for `ed_result.states[state_index]`."""
        if state_index < 0 or state_index >= len(ed_result.states):
            raise InvalidPhysicalParameterError(f"state_index {state_index} out of range.")
        st = ed_result.states[state_index]
        e_exp, e_var = cls.operator_expectation_and_variance(st, ed_result.hamiltonian)
        n_dist = ManyBodyObservables.particle_number_distribution(st)
        occ = ManyBodyObservables.mode_occupations(st)
        occ_var = ManyBodyObservables.mode_occupation_variances(st)
        rdm1 = ManyBodyObservables.one_body_rdm(st)
        g2 = ManyBodyObservables.pair_correlation_matrix(st)

        ent: Optional[ModeEntanglementReport] = None
        if modes_a is not None:
            ent = ModeEntanglementAnalyzer.analyze_mode_bipartition(st, modes_a=modes_a)

        return {
            "state_index": state_index,
            "eigenvalue": float(ed_result.energies[state_index]),
            "energy_expectation": float(np.real(e_exp)),
            "energy_variance": e_var,
            "residual": float(ed_result.residuals[state_index]),
            "particle_number_mean": n_dist.mean,
            "particle_number_variance": n_dist.variance,
            "mode_occupations": occ,
            "mode_occupation_variances": occ_var,
            "one_body_rdm": rdm1,
            "pair_correlations": g2,
            "mode_entanglement": ent
        }


class ManyBodyThermalEngine:
    """Pure ground-state, degenerate-ground-state, and canonical thermal density matrices."""

    @staticmethod
    def ground_state_density_matrix(
        ed_result: EDResult,
        mixed_if_degenerate: bool = True,
        as_sparse: bool = False
    ) -> FockDensityMatrix:
        """
        Returns rho = |psi_0><psi_0| for a unique ground state, or the uniform
        microcanonical mixture (1/g) sum_{i=0}^{g-1} |psi_i><psi_i| across the
        numerically identified ground-state manifold when `mixed_if_degenerate=True`.
        """
        deg = ed_result.spectral_analysis.ground_degeneracy_estimate
        if deg == 1 or not mixed_if_degenerate:
            return FockDensityMatrix.from_pure_state(ed_result.ground_state, as_sparse=as_sparse, label="rho_GS")
        weights = [1.0 / float(deg)] * deg
        return FockDensityMatrix.from_ensemble(
            ed_result.states[:deg], weights, as_sparse=as_sparse, label=f"rho_GS_deg{deg}"
        )

    @staticmethod
    def canonical_thermal_state(
        ed_result: EDResult,
        beta: float,
        allow_truncated: bool = False,
        build_density_matrix: bool = True,
        as_sparse: bool = False
    ) -> ThermalSpectrumReport:
        """
        Computes canonical ensemble rho(beta) = exp(-beta H) / Z using overflow-safe
        log-sum-exp arithmetic.
        Refuses silently treating a partial low-energy spectrum as complete: raises
        unless `ed_result.is_complete_spectrum` is True OR `allow_truncated=True`.
        """
        b = float(beta)
        if not math.isfinite(b) or b <= 0.0:
            raise InvalidPhysicalParameterError(f"Inverse temperature beta must be finite and > 0. Got: {beta}.")

        if not ed_result.is_complete_spectrum and not allow_truncated:
            raise InvalidPhysicalParameterError(
                f"EDResult only contains {ed_result.energies.size}/{ed_result.hamiltonian.dim} eigenstates. "
                "Compute the complete spectrum (`num_eigenstates=None`) for exact thermal averages, "
                "or explicitly pass `allow_truncated=True` for a documented low-energy truncation."
            )

        evals = ed_result.energies
        e0 = float(evals[0])
        shifted = -b * (evals - e0)
        # Overflow-safe log-sum-exp
        w_unnorm = np.exp(shifted)
        z_shifted = float(np.sum(w_unnorm))
        log_z = -b * e0 + math.log(z_shifted)
        z_val = math.exp(log_z) if log_z < 700.0 else float("inf")
        weights = w_unnorm / z_shifted

        u_mean = float(np.dot(weights, evals))
        e_var = float(max(0.0, np.dot(weights, (evals - u_mean) ** 2)))
        c_v = (b * b) * e_var
        f_free = -log_z / b
        pos = weights[weights > 1e-16]
        s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0

        rho: Optional[FockDensityMatrix] = None
        if build_density_matrix:
            rho = FockDensityMatrix.from_ensemble(
                ed_result.states, weights.tolist(), as_sparse=as_sparse,
                label=f"rho_thermal(beta={b:.3g})"
            )

        note = (
            f"Exact canonical thermal state from complete spectrum ({evals.size}/{ed_result.hamiltonian.dim} states)."
            if ed_result.is_complete_spectrum
            else (
                f"TRUNCATED canonical approximation using lowest {evals.size}/{ed_result.hamiltonian.dim} states "
                f"(highest included weight p_last={weights[-1]:.3e}; valid only when beta*(E_cut - E0) >> 1)."
            )
        )
        return ThermalSpectrumReport(
            beta=b,
            temperature=1.0 / b,
            is_complete_spectrum=ed_result.is_complete_spectrum,
            num_states_used=int(evals.size),
            total_hilbert_dim=ed_result.hamiltonian.dim,
            log_partition_function=log_z,
            partition_function=z_val,
            internal_energy=u_mean,
            energy_variance=e_var,
            heat_capacity=c_v,
            free_energy=f_free,
            entropy_nats=s_nats,
            boltzmann_weights=weights,
            density_matrix=rho,
            note=note
        )
