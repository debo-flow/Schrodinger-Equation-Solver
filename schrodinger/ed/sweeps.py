"""
Parameter-Dependent Hamiltonians H(lambda) = H_0 + lambda V, Overlap-Tracked
Eigenstate Sweeps & Finite-Size Quantum Phase Transition Indicators (Milestone 40).

Scientific Integrity Note:
  Peaks in -d^2 E_0 / d lambda^2, minimum excitation gaps, and peaks in ground-state
  fidelity susceptibility chi_F(lambda) on finite systems are **finite-size indicators**
  of rapid ground-state reorganization (level crossings or avoided crossings). They
  do NOT by themselves prove a thermodynamic quantum phase transition (which requires
  finite-size scaling across increasing system sizes L -> infty).
"""

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.fock.state import ManyBodyState
from .hamiltonian import ManyBodyHamiltonian
from .observables_thermal import EDObservableEngine
from .solver import EDResult, EDSolverStrategy, ExactDiagonalizationSolver


class ParameterizedHamiltonian:
    """Represents H(lambda) = H_0 + lambda * V on a fixed `FockSpace`."""

    def __init__(
        self,
        h0: ManyBodyHamiltonian,
        perturbation_v: ManyBodyHamiltonian,
        parameter_name: str = "lambda"
    ):
        if not h0.fock_space.is_compatible_with(perturbation_v.fock_space):
            raise InvalidPhysicalParameterError("H_0 and V must act on compatible FockSpaces.")
        self.h0 = h0
        self.perturbation_v = perturbation_v
        self.parameter_name = str(parameter_name)

    def at(self, lam: float) -> ManyBodyHamiltonian:
        lv = float(lam)
        if abs(lv) <= 1e-15:
            return self.h0
        return self.h0 + self.perturbation_v.scaled(lv)


@dataclass
class ParameterSweepResult:
    """Overlap-tracked eigenvalues, gaps, observables, and ground states along a parameter sweep."""
    parameter_name: str
    lambdas: np.ndarray                                # Shape (P,)
    sorted_energies: np.ndarray                        # Shape (P, k) ascending energy order
    tracked_energies: np.ndarray                       # Shape (P, k) overlap-tracked continuous branches
    ground_gaps: np.ndarray                            # Shape (P,) E_1 - E_0 (or first gap > degen_tol)
    ground_degeneracies: np.ndarray                    # Shape (P,) int
    ground_states: Tuple[ManyBodyState, ...]           # Length P
    adjacent_ground_overlaps: np.ndarray               # Shape (P - 1,) |<psi_0(lam_i) | psi_0(lam_{i+1})>|
    tracked_expectations: Dict[str, np.ndarray]        # name -> shape (P, k) on tracked branches
    tracking_min_overlap: float                        # Min assigned overlap along sweep


@dataclass(frozen=True)
class QuantumPhaseIndicatorReport:
    """Finite-size quantum phase transition indicator curves (NOT a proof of thermodynamic QPT)."""
    parameter_name: str
    lambdas: np.ndarray
    ground_energy: np.ndarray
    dE0_dlambda: np.ndarray
    d2E0_dlambda2: np.ndarray
    ground_gaps: np.ndarray
    fidelity_susceptibility_midpoints: np.ndarray      # Midpoints between adjacent lambdas, shape (P - 1,)
    fidelity_susceptibility: np.ndarray                # chi_F = 2 * (1 - |<psi_0(i)|psi_0(i+1)>|) / (dlam)^2
    min_gap_lambda: float
    min_gap_value: float
    peak_susceptibility_lambda: Optional[float]
    peak_susceptibility_value: Optional[float]
    finite_size_warning: str


class ParameterSweepEngine:
    """Overlap-tracked parameter sweeps and finite-size QPT indicator analysis."""

    @staticmethod
    def sweep(
        param_ham: ParameterizedHamiltonian,
        lambdas: Sequence[float],
        num_states: int = 4,
        strategy: EDSolverStrategy = EDSolverStrategy.AUTO,
        observables: Optional[Dict[str, Union[np.ndarray, sparse.spmatrix, ManyBodyHamiltonian]]] = None,
        degeneracy_tol: float = 1e-8
    ) -> ParameterSweepResult:
        lam_arr = np.asarray(lambdas, dtype=np.float64).ravel()
        if lam_arr.size < 2 or not np.all(np.isfinite(lam_arr)):
            raise InvalidPhysicalParameterError("lambdas must contain at least 2 finite values.")
        p_cnt = lam_arr.size
        k = min(int(num_states), param_ham.h0.dim)

        sorted_e = np.zeros((p_cnt, k), dtype=np.float64)
        tracked_e = np.zeros((p_cnt, k), dtype=np.float64)
        gaps = np.zeros(p_cnt, dtype=np.float64)
        degs = np.zeros(p_cnt, dtype=np.int64)
        gs_list: List[ManyBodyState] = []
        adj_gs_ov = np.zeros(p_cnt - 1, dtype=np.float64)
        obs_map = observables or {}
        tracked_obs: Dict[str, np.ndarray] = {name: np.zeros((p_cnt, k), dtype=np.float64) for name in obs_map}

        prev_tracked_vecs: Optional[np.ndarray] = None  # shape (D, k)
        min_assigned_ov = 1.0

        for idx, lv in enumerate(lam_arr):
            h_cur = param_ham.at(float(lv))
            ed = ExactDiagonalizationSolver.solve(
                h_cur, num_eigenstates=k, strategy=strategy, degeneracy_tol=degeneracy_tol
            )
            sorted_e[idx, :] = ed.energies
            gaps[idx] = float(ed.spectral_analysis.ground_state_gap) if ed.spectral_analysis.ground_state_gap is not None else 0.0
            degs[idx] = int(ed.spectral_analysis.ground_degeneracy_estimate)
            gs_list.append(ed.ground_state)

            cur_vecs = ed.eigenvectors  # (D, k)
            if prev_tracked_vecs is None:
                perm = np.arange(k, dtype=np.int64)
            else:
                # Overlap matrix O[branch_a, new_state_b] = |<prev_a | cur_b>|^2
                ov_mat = np.abs(prev_tracked_vecs.conj().T @ cur_vecs) ** 2
                row_ind, col_ind = linear_sum_assignment(-ov_mat)
                perm = np.zeros(k, dtype=np.int64)
                for r, c in zip(row_ind, col_ind):
                    perm[r] = c
                    min_assigned_ov = min(min_assigned_ov, float(ov_mat[r, c]))
                # Adjacent ground-state fidelity |<psi_0(i-1) | psi_0(i)>|
                adj_gs_ov[idx - 1] = float(abs(gs_list[idx - 1].inner_product(gs_list[idx])))

            tracked_e[idx, :] = ed.energies[perm]
            prev_tracked_vecs = cur_vecs[:, perm].copy()

            for name, op in obs_map.items():
                for branch_i in range(k):
                    st_b = ed.states[int(perm[branch_i])]
                    val, _ = EDObservableEngine.operator_expectation_and_variance(st_b, op)
                    tracked_obs[name][idx, branch_i] = float(np.real(val))

        return ParameterSweepResult(
            parameter_name=param_ham.parameter_name,
            lambdas=lam_arr,
            sorted_energies=sorted_e,
            tracked_energies=tracked_e,
            ground_gaps=gaps,
            ground_degeneracies=degs,
            ground_states=tuple(gs_list),
            adjacent_ground_overlaps=adj_gs_ov,
            tracked_expectations=tracked_obs,
            tracking_min_overlap=min_assigned_ov
        )

    @staticmethod
    def analyze_phase_indicators(sweep_result: ParameterSweepResult) -> QuantumPhaseIndicatorReport:
        """
        Computes dE0/dlambda, d^2 E0/dlambda^2, ground-state gap profile, and
        finite-difference ground-state fidelity susceptibility chi_F(lambda).
        """
        lams = sweep_result.lambdas
        e0 = sweep_result.sorted_energies[:, 0]
        de1 = np.gradient(e0, lams)
        de2 = np.gradient(de1, lams) if lams.size >= 3 else np.zeros_like(e0)

        d_lams = np.diff(lams)
        midpoints = 0.5 * (lams[:-1] + lams[1:])
        chi_f = np.zeros_like(midpoints)
        for i in range(midpoints.size):
            dl = float(d_lams[i])
            if abs(dl) > 1e-14:
                f_ov = min(1.0, max(0.0, float(sweep_result.adjacent_ground_overlaps[i])))
                chi_f[i] = 2.0 * (1.0 - f_ov) / (dl * dl)

        min_gap_idx = int(np.argmin(sweep_result.ground_gaps))
        peak_chi_idx = int(np.argmax(chi_f)) if chi_f.size > 0 else -1

        return QuantumPhaseIndicatorReport(
            parameter_name=sweep_result.parameter_name,
            lambdas=lams,
            ground_energy=e0,
            dE0_dlambda=de1,
            d2E0_dlambda2=de2,
            ground_gaps=sweep_result.ground_gaps,
            fidelity_susceptibility_midpoints=midpoints,
            fidelity_susceptibility=chi_f,
            min_gap_lambda=float(lams[min_gap_idx]),
            min_gap_value=float(sweep_result.ground_gaps[min_gap_idx]),
            peak_susceptibility_lambda=float(midpoints[peak_chi_idx]) if peak_chi_idx >= 0 else None,
            peak_susceptibility_value=float(chi_f[peak_chi_idx]) if peak_chi_idx >= 0 else None,
            finite_size_warning=(
                "Finite-size indicators only: gap minima and fidelity susceptibility peaks on a finite "
                "system indicate rapid ground-state reorganization or level crossings, NOT proof of a "
                "thermodynamic quantum phase transition without finite-size scaling (L -> infinity)."
            )
        )
