"""
Identical-Particle Observables & Density Matrix Integration (Milestone 38).

1. Second-Quantized Observables on `OccupationBasis`:
   - Mode occupation numbers:  <n_p> = <Psi | a_p^dag a_p | Psi>
   - Total particle number:    <N>   = sum_p <n_p>
   - One-body density matrix (1-RDM): gamma_{p, q} = <Psi | a_p^dag a_q | Psi>
     (Hermitian, Tr(gamma) == N; eigenvalues in [0, 1] for fermions, [0, N] for bosons)
   - Pair correlation matrix:  g2_{p, q} = <Psi | a_p^dag a_q^dag a_q a_p | Psi>
     (shows Pauli antibunching g2_{p,p} == 0 for fermions vs. bosonic bunching)

2. Density Matrix Integration & Critical Conceptual Distinction:
   - **Particle-label reduction (`particle_label_rdm`):** Traces out particle labels
     1..N-1 in first quantization (H_1^{(x)N}), giving rho_1 = (1/N) * gamma^T.
     Because identical particles cannot be physically addressed by label, even a
     single uncorrelated Slater determinant |0,1> has Tr(rho_1^2) = 1/N < 1!
   - **Mode-subspace reduction (`mode_subspace_rdm`):** Partitions the M physical
     single-particle modes into mode subset A and complement B and traces out
     modes in B in occupation-number representation. A single Slater determinant
     has purity == 1 and entropy == 0 under mode reduction.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.hilbert.reduction import SubsystemReductionEngine, SubsystemReductionResult
from schrodinger.hilbert.space import HilbertSpace
from .hamiltonians import FockSpaceHamiltonian
from .occupation import OccupationBasis
from .particles import ParticleStatistics
from .permutation import PermutationEngine


@dataclass(frozen=True)
class IdenticalDensityMatrixReport:
    """Validated density matrix diagnostics for identical-particle systems."""
    reduction_kind: str                  # 'full_state' | 'particle_label_rdm' | 'mode_subspace_rdm'
    statistics: ParticleStatistics
    matrix: np.ndarray
    trace: float
    hermiticity_error: float
    min_eigenvalue: float
    is_valid: bool
    purity: float
    von_neumann_entropy_nats: float
    exchange_invariance_error: Optional[float]
    note: str


class IdenticalParticleObservables:
    """One-body density matrices, pair correlations, and density-matrix reductions."""

    @staticmethod
    def _validate_fock_state(psi: np.ndarray, basis: OccupationBasis) -> np.ndarray:
        vec = np.asarray(psi, dtype=np.complex128).ravel()
        if vec.size != basis.dim or not np.all(np.isfinite(vec)):
            raise InvalidPhysicalParameterError(f"State vector must be finite of length {basis.dim}.")
        nrm = float(np.linalg.norm(vec))
        if abs(nrm - 1.0) > 1e-8:
            raise NormalizationError(f"Fock state vector must be normalized (norm={nrm:.6g}).")
        return vec

    @classmethod
    def mode_occupations(cls, psi: np.ndarray, basis: OccupationBasis) -> np.ndarray:
        """Returns expected occupation <n_p> for every mode p = 0..M-1."""
        vec = cls._validate_fock_state(psi, basis)
        probs = np.abs(vec) ** 2
        occ_mat = np.array([st.occupations for st in basis.states], dtype=np.float64)
        return np.asarray(probs @ occ_mat, dtype=np.float64)

    @classmethod
    def total_particle_number(cls, psi: np.ndarray, basis: OccupationBasis) -> float:
        return float(np.sum(cls.mode_occupations(psi, basis)))

    @classmethod
    def one_body_density_matrix(cls, psi: np.ndarray, basis: OccupationBasis) -> np.ndarray:
        """
        Computes exact M x M one-body reduced density matrix (1-RDM):
            gamma_{p, q} = <Psi | a_p^dag a_q | Psi>.
        Satisfies Tr(gamma) == N, gamma == gamma^dag, and Pauli bound 0 <= eig(gamma) <= 1 for fermions.
        """
        vec = cls._validate_fock_state(psi, basis)
        m = basis.num_modes
        is_f = basis.statistics.is_antisymmetric
        max_occ = basis.max_occ_per_mode
        gamma = np.zeros((m, m), dtype=np.complex128)

        for col_idx, st in enumerate(basis.states):
            c_col = vec[col_idx]
            if abs(c_col) <= 1e-16:
                continue
            occ = st.occupations
            for q in range(m):
                if occ[q] == 0:
                    continue
                for p in range(m):
                    coeff, nxt = FockSpaceHamiltonian._apply_one_body_hop(occ, p, q, is_f, max_occ)
                    if nxt is not None:
                        row_idx = basis.index_of(nxt)
                        gamma[p, q] += np.conj(vec[row_idx]) * coeff * c_col
        return gamma

    @classmethod
    def one_body_expectation(
        cls,
        psi: np.ndarray,
        basis: OccupationBasis,
        single_particle_op: np.ndarray
    ) -> complex:
        """Evaluates <Psi | sum_{p,q} O_{pq} a_p^dag a_q | Psi> = Tr(O @ gamma^T) = sum_{p,q} O_{pq} gamma_{pq}."""
        op = np.asarray(single_particle_op, dtype=np.complex128)
        m = basis.num_modes
        if op.shape != (m, m):
            raise InvalidPhysicalParameterError(f"single_particle_op shape {op.shape} != ({m}, {m}).")
        gamma = cls.one_body_density_matrix(psi, basis)
        return complex(np.sum(op * gamma))

    @classmethod
    def pair_correlation_matrix(cls, psi: np.ndarray, basis: OccupationBasis) -> np.ndarray:
        """
        Computes M x M density-density pair correlation matrix:
            G2_{p, q} = <Psi | a_p^dag a_q^dag a_q a_p | Psi> = <n_p n_q - delta_{pq} n_p>.
        For fermions, G2_{p, p} == 0 identically (Pauli exclusion hole).
        """
        vec = cls._validate_fock_state(psi, basis)
        probs = np.abs(vec) ** 2
        occ_mat = np.array([st.occupations for st in basis.states], dtype=np.float64)  # (D, M)
        m = basis.num_modes
        g2 = np.zeros((m, m), dtype=np.float64)
        for p in range(m):
            np_col = occ_mat[:, p]
            g2[p, p] = float(np.dot(probs, np_col * (np_col - 1.0)))
            for q in range(p + 1, m):
                val = float(np.dot(probs, np_col * occ_mat[:, q]))
                g2[p, q] = g2[q, p] = val
        return g2

    @classmethod
    def validate_first_quantized_density_matrix(
        cls,
        rho: np.ndarray,
        space: HilbertSpace,
        statistics: ParticleStatistics,
        tol: float = 1e-10
    ) -> IdenticalDensityMatrixReport:
        """
        Validates Tr(rho)=1, Hermiticity, positivity, and permutation symmetry
        P_ij rho P_ij^dag == rho (plus P_ij rho == +- rho for pure physical states).
        """
        mat = np.asarray(rho, dtype=np.complex128)
        space.validate_operator_shape(mat, label="rho")
        tr = float(np.real(np.trace(mat)))
        herm_err = float(np.max(np.abs(mat - mat.conj().T)))
        evals = np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))
        min_ev = float(np.min(evals))
        purity = float(np.sum(evals ** 2))
        pos = evals[evals > 1e-15]
        s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0

        # Check exchange invariance P_{k,k+1} rho P_{k,k+1}^dag == rho
        max_exch = 0.0
        for k in range(space.num_subsystems - 1):
            p_mat = PermutationEngine.sparse_exchange_operator(space, k, k + 1)
            rot = p_mat @ mat @ p_mat.conj().T
            max_exch = max(max_exch, float(np.max(np.abs(rot - mat))))

        valid = (abs(tr - 1.0) <= tol) and (herm_err <= tol) and (min_ev >= -tol) and (max_exch <= tol)
        return IdenticalDensityMatrixReport(
            reduction_kind="full_state",
            statistics=statistics,
            matrix=mat,
            trace=tr,
            hermiticity_error=herm_err,
            min_eigenvalue=min_ev,
            is_valid=valid,
            purity=purity,
            von_neumann_entropy_nats=s_nats,
            exchange_invariance_error=max_exch,
            note="Validated full first-quantized density matrix under Tr=1, Hermiticity, PSD, and P_ij rho P_ij^dag = rho."
        )

    @classmethod
    def particle_label_rdm(
        cls,
        state_or_rho: np.ndarray,
        space: HilbertSpace,
        statistics: ParticleStatistics,
        keep_num_particles: int = 1
    ) -> IdenticalDensityMatrixReport:
        """
        First-quantized particle-label partial trace keeping `keep_num_particles` labels.
        Note: Because exchange symmetry correlates particle labels even for single
        Slater determinants, particle-label entropy reflects exchange symmetrization
        and should NOT be conflated with physical mode entanglement.
        """
        if keep_num_particles < 1 or keep_num_particles >= space.num_subsystems:
            raise InvalidPhysicalParameterError("keep_num_particles must satisfy 1 <= k < N.")
        red: SubsystemReductionResult = SubsystemReductionEngine.reduce(
            state_or_rho, space, keep=list(range(keep_num_particles))
        )
        return IdenticalDensityMatrixReport(
            reduction_kind="particle_label_rdm",
            statistics=statistics,
            matrix=red.density_matrix,
            trace=red.trace,
            hermiticity_error=red.hermiticity_error,
            min_eigenvalue=red.min_eigenvalue,
            is_valid=red.is_valid,
            purity=red.purity,
            von_neumann_entropy_nats=red.von_neumann_entropy_nats,
            exchange_invariance_error=None,
            note=(
                "Particle-label partial trace in first quantization (includes baseline exchange "
                "entropy even for unentangled Slater determinants; compare with `mode_subspace_rdm`)."
            )
        )

    @classmethod
    def mode_subspace_rdm(
        cls,
        fock_psi: np.ndarray,
        basis: OccupationBasis,
        keep_modes: Sequence[int],
        tol: float = 1e-10
    ) -> IdenticalDensityMatrixReport:
        """
        Physical mode-subspace partial trace rho_A = Tr_{modes not in A}(|Psi><Psi|)
        directly in occupation-number representation. For a single Slater determinant
        or single Fock basis state |n_0, ..., n_{M-1}>, rho_A is pure (S == 0).
        """
        vec = cls._validate_fock_state(fock_psi, basis)
        m = basis.num_modes
        kept = tuple(int(k) for k in keep_modes)
        if len(kept) == 0 or len(kept) >= m or len(set(kept)) != len(kept) or any(k < 0 or k >= m for k in kept):
            raise InvalidPhysicalParameterError("keep_modes must be a non-empty proper subset of 0..M-1.")
        traced = tuple(i for i in range(m) if i not in kept)

        # Group Fock amplitudes by (occ_A, occ_B) directly
        a_configs: Dict[Tuple[int, ...], int] = {}
        b_configs: Dict[Tuple[int, ...], int] = {}
        entries: List[Tuple[int, int, complex]] = []
        for idx, st in enumerate(basis.states):
            amp = vec[idx]
            if abs(amp) <= 1e-16:
                continue
            occ_a = tuple(st.occupations[k] for k in kept)
            occ_b = tuple(st.occupations[k] for k in traced)
            ia = a_configs.setdefault(occ_a, len(a_configs))
            ib = b_configs.setdefault(occ_b, len(b_configs))
            entries.append((ia, ib, amp))

        mat_ab = np.zeros((len(a_configs), len(b_configs)), dtype=np.complex128)
        for ia, ib, amp in entries:
            mat_ab[ia, ib] += amp

        rho_a = mat_ab @ mat_ab.conj().T
        tr = float(np.real(np.trace(rho_a)))
        herm_err = float(np.max(np.abs(rho_a - rho_a.conj().T)))
        evals = np.linalg.eigvalsh(0.5 * (rho_a + rho_a.conj().T))
        min_ev = float(np.min(evals))
        purity = float(np.sum(evals ** 2))
        pos = evals[evals > 1e-15]
        s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0
        valid = (abs(tr - 1.0) <= tol) and (herm_err <= tol) and (min_ev >= -tol)

        return IdenticalDensityMatrixReport(
            reduction_kind="mode_subspace_rdm",
            statistics=basis.statistics,
            matrix=rho_a,
            trace=tr,
            hermiticity_error=herm_err,
            min_eigenvalue=min_ev,
            is_valid=valid,
            purity=purity,
            von_neumann_entropy_nats=s_nats,
            exchange_invariance_error=None,
            note=f"Physical mode-subspace reduction keeping modes {kept} (traced modes {traced}); purity=1 for single Fock states."
        )
