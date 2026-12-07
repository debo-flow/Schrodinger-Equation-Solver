"""
Identical-Particle Hamiltonians: Exchange-Invariance Validation & Fock-Space Solvers (Milestone 38).

1. First-Quantized Symmetry Verification (`IdenticalParticleHamiltonian`):
   - Validates that any candidate N-particle Hamiltonian H commutes with every
     adjacent particle exchange generator P_{k, k+1}: [H, P_{k, k+1}] = 0.
   - NEVER silently projects a symmetry-breaking Hamiltonian (e.g., unequal
     external traps or asymmetric pair couplings) into a bosonic/fermionic
     subspace; explicitly raises `HamiltonianConstructionError` (or returns a
     failed `HamiltonianSymmetryReport` when `strict=False`).

2. Second-Quantized Fock-Space Hamiltonian (`FockSpaceHamiltonian`):
   - Constructs symmetry-adapted sparse CSR Hamiltonians directly on a fixed-N
     `OccupationBasis` (dimension D_B = C(M+N-1, N) or D_F = C(M, N), exponentially
     smaller than M^N):
         H = sum_{p,q} h_{pq} a_p^dag a_q
           + (1/2) sum_{p,q,r,s} V_{pqrs} a_p^dag a_q^dag a_s a_r
   - Supports dense `eigh` and sparse iterative `eigsh` eigenvalue solves.
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from schrodinger.exceptions import (
    EigenvalueSolverError,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError
)
from schrodinger.hilbert.memory import MemoryEstimator
from schrodinger.hilbert.space import HilbertSpace
from schrodinger.multiparticle.hamiltonian import ExternalPotentialTerm, MultiParticleHamiltonian
from schrodinger.multiparticle.interactions import InteractionGraph, PairInteraction
from .occupation import FockState, OccupationBasis
from .particles import IdenticalParticleSystem, ParticleStatistics
from .permutation import Permutation, PermutationEngine
from .second_quantization import SecondQuantizationEngine


@dataclass(frozen=True)
class HamiltonianSymmetryReport:
    """Validation of permutation invariance [H, P_pi] = 0 for an identical-particle Hamiltonian."""
    is_permutation_invariant: bool
    max_commutator_norm: float
    checked_exchanges: int
    hermiticity_error: float
    note: str


class IdenticalParticleHamiltonian:
    """First-quantized identical-particle Hamiltonian builder and exchange-invariance validator."""

    @classmethod
    def check_permutation_invariance(
        cls,
        hamiltonian_matrix: Union[np.ndarray, sparse.spmatrix],
        space: HilbertSpace,
        tol: float = 1e-10
    ) -> HamiltonianSymmetryReport:
        """
        Checks ||[H, P_{k, k+1}]||_max == 0 across all N - 1 adjacent transpositions
        (necessary and sufficient for full S_N permutation invariance).
        """
        h_csr = hamiltonian_matrix.tocsr().astype(np.complex128) if sparse.issparse(hamiltonian_matrix) else sparse.csr_matrix(np.asarray(hamiltonian_matrix, dtype=np.complex128))
        space.validate_operator_shape(h_csr, label="hamiltonian_matrix")

        diff_herm = h_csr - h_csr.conj().T
        herm_err = float(np.max(np.abs(diff_herm.data))) if diff_herm.nnz > 0 else 0.0

        n = space.num_subsystems
        max_comm = 0.0
        for k in range(n - 1):
            p_op = PermutationEngine.sparse_exchange_operator(space, k, k + 1)
            comm = (h_csr @ p_op) - (p_op @ h_csr)
            if comm.nnz > 0:
                max_comm = max(max_comm, float(np.max(np.abs(comm.data))))

        invariant = max_comm <= tol
        note = (
            f"Hamiltonian commutes with all {max(0, n - 1)} S_{n} exchange generators (max ||[H, P_ij]|| = {max_comm:.2e})."
            if invariant
            else f"Symmetry violation: H does NOT commute with particle exchange (max ||[H, P_ij]|| = {max_comm:.3e} > {tol:.1e})."
        )
        return HamiltonianSymmetryReport(
            is_permutation_invariant=invariant,
            max_commutator_norm=max_comm,
            checked_exchanges=max(0, n - 1),
            hermiticity_error=herm_err,
            note=note
        )

    @classmethod
    def build_spatial_first_quantized(
        cls,
        system: IdenticalParticleSystem,
        v_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        pair_interaction: Optional[PairInteraction] = None,
        hbar: float = 1.0,
        validate_symmetry: bool = True
    ) -> Tuple[MultiParticleHamiltonian, HamiltonianSymmetryReport]:
        """
        Builds a symmetric first-quantized Hamiltonian using Milestone 36's
        `MultiParticleHamiltonian` with identical V_ext on every particle and
        identical symmetric V_ij on every pair i < j, verifying [H, P_ij] == 0.
        """
        mp_hs = system.to_multiparticle_hilbert_space()
        ext_terms: List[ExternalPotentialTerm] = []
        if v_ext is not None:
            for i in range(system.num_particles):
                ext_terms.append(ExternalPotentialTerm(i, v_ext, label="V_ext_identical"))

        graph = InteractionGraph(mp_hs)
        if pair_interaction is not None:
            # Verify pair interaction is symmetric V(x, y) == V(y, x) on sample coordinates
            if system.grid is not None:
                c = system.grid.coordinates
                if not pair_interaction.is_singular_at_coincidence:
                    v_mat = pair_interaction.evaluate_pair(c[:, None], c[None, :])
                    asym = float(np.max(np.abs(v_mat - v_mat.T)))
                    if asym > 1e-11:
                        raise HamiltonianConstructionError(
                            f"PairInteraction '{pair_interaction.name}' is asymmetric in (r_i, r_j) "
                            f"(max |V(x,y) - V(y,x)| = {asym:.3e}) and breaks particle exchange symmetry."
                        )
            for i in range(system.num_particles):
                for j in range(i + 1, system.num_particles):
                    graph.add_interaction(i, j, pair_interaction)

        ham = MultiParticleHamiltonian(
            hilbert_space=mp_hs,
            hbar=hbar,
            external_potentials=ext_terms,
            interaction_graph=graph,
            matrix_free=False
        )
        rep = (
            cls.check_permutation_invariance(ham.to_sparse(), system.hilbert_space)
            if validate_symmetry
            else HamiltonianSymmetryReport(True, 0.0, 0, ham.hermiticity_error(), "Symmetry check skipped.")
        )
        if validate_symmetry and not rep.is_permutation_invariant:
            raise HamiltonianConstructionError(rep.note)
        return ham, rep


class FockSpaceHamiltonian:
    """
    Symmetry-adapted second-quantized Hamiltonian directly on a fixed-N `OccupationBasis`:
        H = sum_{p,q} h_{pq} a_p^dag a_q
          + (1/2) sum_{p,q,r,s} V_{pqrs} a_p^dag a_q^dag a_s a_r
    Never constructs the M^N distinguishable space; scales with D_B or D_F directly.
    """

    def __init__(
        self,
        basis: OccupationBasis,
        one_body_matrix: Optional[np.ndarray] = None,
        two_body_tensor: Optional[np.ndarray] = None,
        name: str = "H_fock"
    ):
        self.basis = basis
        self.name = str(name)
        m = basis.num_modes

        if one_body_matrix is not None:
            h1 = np.asarray(one_body_matrix, dtype=np.complex128)
            if h1.shape != (m, m) or not np.all(np.isfinite(h1)):
                raise InvalidPhysicalParameterError(f"one_body_matrix must be finite ({m}, {m}); got {h1.shape}.")
            if float(np.max(np.abs(h1 - h1.conj().T))) > 1e-10:
                raise HamiltonianConstructionError("one_body_matrix h_{pq} must be Hermitian.")
            self.one_body_matrix: Optional[np.ndarray] = h1.copy()
        else:
            self.one_body_matrix = None

        if two_body_tensor is not None:
            v2 = np.asarray(two_body_tensor, dtype=np.complex128)
            if v2.shape != (m, m, m, m) or not np.all(np.isfinite(v2)):
                raise InvalidPhysicalParameterError(f"two_body_tensor must be finite ({m},{m},{m},{m}); got {v2.shape}.")
            self.two_body_tensor: Optional[np.ndarray] = v2.copy()
        else:
            self.two_body_tensor = None

        self.sparse_matrix: sparse.csr_matrix = self._assemble_sparse()
        diff_h = self.sparse_matrix - self.sparse_matrix.conj().T
        self.hermiticity_error: float = float(np.max(np.abs(diff_h.data))) if diff_h.nnz > 0 else 0.0
        if self.hermiticity_error > 1e-9:
            raise HamiltonianConstructionError(
                f"Assembled FockSpaceHamiltonian '{self.name}' is not Hermitian "
                f"(error={self.hermiticity_error:.3e}); check V_pqrs Hermiticity symmetry V_pqrs == conj(V_rspq)."
            )

    @property
    def dim(self) -> int:
        return self.basis.dim

    @staticmethod
    def _apply_one_body_hop(
        occ: Tuple[int, ...],
        p: int,
        q: int,
        is_fermion: bool,
        max_occ: int
    ) -> Tuple[complex, Optional[Tuple[int, ...]]]:
        """Applies a_p^dag a_q |occ> directly inside fixed-N sector."""
        if occ[q] == 0:
            return 0.0 + 0.0j, None
        if p == q:
            return complex(float(occ[q])), occ

        if is_fermion:
            if occ[p] >= 1:
                return 0.0 + 0.0j, None
            sgn_q = SecondQuantizationEngine.fermionic_sign(occ, q)
            mid = list(occ)
            mid[q] = 0
            sgn_p = SecondQuantizationEngine.fermionic_sign(mid, p)
            mid[p] = 1
            return complex(sgn_q * sgn_p), tuple(mid)

        if occ[p] + 1 > max_occ:
            return 0.0 + 0.0j, None
        coeff = math.sqrt(float(occ[q]) * float(occ[p] + 1))
        nxt = list(occ)
        nxt[q] -= 1
        nxt[p] += 1
        return complex(coeff), tuple(nxt)

    @staticmethod
    def _apply_two_body_term(
        occ: Tuple[int, ...],
        p: int,
        q: int,
        r: int,
        s: int,
        is_fermion: bool,
        max_occ: int
    ) -> Tuple[complex, Optional[Tuple[int, ...]]]:
        """Applies a_p^dag a_q^dag a_s a_r |occ> directly inside fixed-N sector."""
        cur = list(occ)
        amp = 1.0

        # 1. Annihilate r
        if cur[r] == 0:
            return 0.0 + 0.0j, None
        if is_fermion:
            amp *= SecondQuantizationEngine.fermionic_sign(cur, r)
            cur[r] = 0
        else:
            amp *= math.sqrt(float(cur[r]))
            cur[r] -= 1

        # 2. Annihilate s
        if cur[s] == 0:
            return 0.0 + 0.0j, None
        if is_fermion:
            amp *= SecondQuantizationEngine.fermionic_sign(cur, s)
            cur[s] = 0
        else:
            amp *= math.sqrt(float(cur[s]))
            cur[s] -= 1

        # 3. Create q
        if is_fermion:
            if cur[q] >= 1:
                return 0.0 + 0.0j, None
            amp *= SecondQuantizationEngine.fermionic_sign(cur, q)
            cur[q] = 1
        else:
            if cur[q] + 1 > max_occ:
                return 0.0 + 0.0j, None
            cur[q] += 1
            amp *= math.sqrt(float(cur[q]))

        # 4. Create p
        if is_fermion:
            if cur[p] >= 1:
                return 0.0 + 0.0j, None
            amp *= SecondQuantizationEngine.fermionic_sign(cur, p)
            cur[p] = 1
        else:
            if cur[p] + 1 > max_occ:
                return 0.0 + 0.0j, None
            cur[p] += 1
            amp *= math.sqrt(float(cur[p]))

        return complex(amp), tuple(cur)

    def _assemble_sparse(self) -> sparse.csr_matrix:
        b = self.basis
        d = b.dim
        is_f = b.statistics.is_antisymmetric
        max_occ = b.max_occ_per_mode

        rows: List[int] = []
        cols: List[int] = []
        data: List[complex] = []

        if self.one_body_matrix is not None:
            nz_p, nz_q = np.nonzero(np.abs(self.one_body_matrix) > 1e-15)
            h_terms = [(int(p), int(q), complex(self.one_body_matrix[p, q])) for p, q in zip(nz_p, nz_q)]
            for col_idx, st in enumerate(b.states):
                occ = st.occupations
                for p, q, h_val in h_terms:
                    coeff, nxt = self._apply_one_body_hop(occ, p, q, is_f, max_occ)
                    if nxt is not None:
                        rows.append(b.index_of(nxt))
                        cols.append(col_idx)
                        data.append(h_val * coeff)

        if self.two_body_tensor is not None:
            nz = np.argwhere(np.abs(self.two_body_tensor) > 1e-15)
            v_terms = [
                (int(p), int(q), int(r), int(s), 0.5 * complex(self.two_body_tensor[p, q, r, s]))
                for p, q, r, s in nz
            ]
            for col_idx, st in enumerate(b.states):
                occ = st.occupations
                for p, q, r, s, v_half in v_terms:
                    coeff, nxt = self._apply_two_body_term(occ, p, q, r, s, is_f, max_occ)
                    if nxt is not None:
                        rows.append(b.index_of(nxt))
                        cols.append(col_idx)
                        data.append(v_half * coeff)

        mat = sparse.coo_matrix((data, (rows, cols)), shape=(d, d), dtype=np.complex128).tocsr()
        mat.sum_duplicates()
        return mat

    @classmethod
    def hubbard_1d(
        cls,
        num_sites: int,
        num_particles: int,
        statistics: ParticleStatistics,
        hopping_t: float = 1.0,
        onsite_u: float = 2.0,
        nearest_neighbor_v: float = 0.0,
        periodic: bool = False
    ) -> "FockSpaceHamiltonian":
        """
        Convenience constructor for a 1D spinless Bose-Hubbard or spinless
        Fermi-Hubbard lattice Hamiltonian on `num_sites` modes:
            H = -t sum_<i,j> (a_i^dag a_j + h.c.)
              + (U/2) sum_i n_i (n_i - 1)
              + V sum_<i,j> n_i n_j.
        """
        basis = OccupationBasis(num_modes=num_sites, num_particles=num_particles, statistics=statistics)
        h1 = np.zeros((num_sites, num_sites), dtype=np.complex128)
        v2 = np.zeros((num_sites, num_sites, num_sites, num_sites), dtype=np.complex128)

        num_bonds = num_sites if (periodic and num_sites > 2) else (num_sites - 1)
        for i in range(num_bonds):
            j = (i + 1) % num_sites
            h1[i, j] -= hopping_t
            h1[j, i] -= hopping_t
            if nearest_neighbor_v != 0.0:
                v2[i, j, i, j] += nearest_neighbor_v
                v2[j, i, j, i] += nearest_neighbor_v

        if onsite_u != 0.0:
            for i in range(num_sites):
                v2[i, i, i, i] += onsite_u

        return cls(basis, one_body_matrix=h1, two_body_tensor=v2, name=f"Hubbard1D({statistics.value},M={num_sites},N={num_particles})")

    def solve_lowest(self, k: int = 4, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solves lowest `k` eigenstates in the symmetry-adapted Fock basis."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > self.dim:
            raise InvalidPhysicalParameterError(f"k must satisfy 1 <= k <= {self.dim}. Got: {k}.")

        if self.dim <= 256 or k >= self.dim - 1:
            MemoryEstimator.check_dense_matrix_allocation(self.dim, self.dim, policy=self.basis.policy, context="Fock eigh")
            evals_all, evecs_all = np.linalg.eigh(self.sparse_matrix.toarray())
            evals = np.real(evals_all[:k])
            evecs = evecs_all[:, :k].astype(np.complex128)
        else:
            try:
                evals_raw, evecs_raw = eigsh(self.sparse_matrix, k=k, which="SA", tol=tol)
            except Exception as exc:
                raise EigenvalueSolverError(f"FockSpaceHamiltonian eigsh failed: {exc}") from exc
            order = np.argsort(np.real(evals_raw))
            evals = np.real(evals_raw[order])
            evecs = evecs_raw[:, order].astype(np.complex128)

        residuals = np.zeros(k, dtype=np.float64)
        for idx in range(k):
            v = evecs[:, idx]
            v /= np.linalg.norm(v)
            evecs[:, idx] = v
            hv = self.sparse_matrix @ v
            residuals[idx] = float(np.linalg.norm(hv - evals[idx] * v)) / max(abs(float(evals[idx])), 1.0)
        return evals, evecs, residuals
