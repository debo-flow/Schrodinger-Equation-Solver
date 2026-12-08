"""
Mode-Bipartition Entanglement Analysis for Bosonic & Fermionic Fock States (Milestone 39).

Scientific Distinction (Identical Particles):
  For identical particles, individual particle labels are unphysical; physical
  subsystems correspond to disjoint partitions of the M single-particle modes:
      Modes = A union B   (A intersect B = empty).
  In occupation-number Fock space, the full Fock space factorizes into mode
  tensor products F(M) ~= F(A) (x) F(B) (up to canonical fermionic mode-reordering
  parity signs (-1)^{inversions} when moving modes in A to the left of B).

  `ModeEntanglementAnalyzer` computes:
    - Exact fermionic mode-reordering parity sign for arbitrary (including
      non-contiguous / interleaved) mode subsets A and B
    - Mode-reduced density matrix rho_A = Tr_B(|Psi><Psi|)
    - SVD Schmidt coefficients s_k, Schmidt rank, purity, and von Neumann entropy
    - Mode occupation covariance matrix Cov(n_p, n_q) = <n_p n_q> - <n_p><n_q>.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from .modes import permute_occupation
from .state import ManyBodyState


@dataclass(frozen=True)
class ModeEntanglementReport:
    """Mode-bipartition reduced density matrix, Schmidt spectrum, and entropy diagnostics."""
    modes_a: Tuple[int, ...]
    modes_b: Tuple[int, ...]
    mode_a_occupations: Tuple[Tuple[int, ...], ...]
    reduced_density_matrix_a: np.ndarray
    schmidt_coefficients: np.ndarray
    schmidt_rank: int
    trace: float
    hermiticity_error: float
    min_eigenvalue: float
    purity: float
    von_neumann_entropy_nats: float
    von_neumann_entropy_bits: float
    is_mode_separable: bool
    note: str


class ModeEntanglementAnalyzer:
    """Computes physical mode-bipartition entanglement and occupation correlations."""

    @classmethod
    def analyze_mode_bipartition(
        cls,
        state: ManyBodyState,
        modes_a: Sequence[Union[int, str]],
        rank_tol: float = 1e-10
    ) -> ModeEntanglementReport:
        """
        Computes exact mode-bipartition RDM rho_A = Tr_B(|Psi><Psi|) and SVD
        Schmidt decomposition for any normalized pure `ManyBodyState` (fixed-N
        or variable-N, bosonic or fermionic, contiguous or interleaved modes_a).
        """
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError(f"Mode entanglement analysis requires a normalized pure state (norm={state.norm:.6g}).")

        space = state.fock_space
        m = space.num_modes
        a_idxs = tuple(space.mode_index(sel) for sel in modes_a)
        if len(a_idxs) == 0 or len(a_idxs) >= m or len(set(a_idxs)) != len(a_idxs):
            raise InvalidPhysicalParameterError("modes_a must be a non-empty proper subset of distinct modes.")
        b_idxs = tuple(k for k in range(m) if k not in a_idxs)

        # Build mode permutation mapping old mode k -> new position in [modes_a | modes_b]
        ordered = list(a_idxs) + list(b_idxs)
        old_to_new = [0] * m
        for new_pos, old_k in enumerate(ordered):
            old_to_new[old_k] = new_pos

        len_a = len(a_idxs)
        a_lookup: Dict[Tuple[int, ...], int] = {}
        b_lookup: Dict[Tuple[int, ...], int] = {}
        a_list: List[Tuple[int, ...]] = []
        entries: List[Tuple[int, int, complex]] = []

        for occ, amp in state.iter_items():
            # Critical for fermions with non-contiguous modes_a: include exact parity sign!
            sgn, perm_occ = permute_occupation(occ, old_to_new, space.statistics)
            occ_a = perm_occ[:len_a]
            occ_b = perm_occ[len_a:]
            if occ_a not in a_lookup:
                a_lookup[occ_a] = len(a_list)
                a_list.append(occ_a)
            ia = a_lookup[occ_a]
            ib = b_lookup.setdefault(occ_b, len(b_lookup))
            entries.append((ia, ib, sgn * amp))

        mat_ab = np.zeros((len(a_list), len(b_lookup)), dtype=np.complex128)
        for ia, ib, val in entries:
            mat_ab[ia, ib] += val

        # SVD of M_AB gives exact Schmidt spectrum and rho_A = M_AB @ M_AB^dagger
        _, s_vals, _ = np.linalg.svd(mat_ab, full_matrices=False)
        rho_a = mat_ab @ mat_ab.conj().T
        tr = float(np.real(np.trace(rho_a)))
        herm_err = float(np.max(np.abs(rho_a - rho_a.conj().T)))
        evals = np.linalg.eigvalsh(0.5 * (rho_a + rho_a.conj().T))
        min_ev = float(np.min(evals))

        lambdas = s_vals ** 2
        rank = int(np.sum(s_vals > rank_tol))
        purity = float(np.sum(lambdas ** 2))
        pos = lambdas[lambdas > 1e-15]
        s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0
        s_bits = float(s_nats / math.log(2.0))

        return ModeEntanglementReport(
            modes_a=a_idxs,
            modes_b=b_idxs,
            mode_a_occupations=tuple(a_list),
            reduced_density_matrix_a=rho_a,
            schmidt_coefficients=s_vals,
            schmidt_rank=rank,
            trace=tr,
            hermiticity_error=herm_err,
            min_eigenvalue=min_ev,
            purity=purity,
            von_neumann_entropy_nats=s_nats,
            von_neumann_entropy_bits=s_bits,
            is_mode_separable=(rank == 1),
            note=(
                f"Physical mode-bipartition entanglement across A={a_idxs} | B={b_idxs} "
                f"(distinct from particle-label partial trace; includes exact fermionic parity signs)."
            )
        )

    @classmethod
    def mode_occupation_covariance(cls, state: ManyBodyState) -> np.ndarray:
        """Computes M x M mode occupation covariance matrix Cov(n_p, n_q) = <n_p n_q> - <n_p><n_q>."""
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError("State must be normalized before computing mode covariances.")
        m = state.num_modes
        means = np.zeros(m, dtype=np.float64)
        second = np.zeros((m, m), dtype=np.float64)
        for occ, amp in state.iter_items():
            pr = abs(amp) ** 2
            arr = np.asarray(occ, dtype=np.float64)
            means += pr * arr
            second += pr * np.outer(arr, arr)
        return second - np.outer(means, means)
