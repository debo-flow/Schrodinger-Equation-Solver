"""
Symmetry Sector Decomposition for Many-Body Hamiltonians (Milestone 40).

Mathematical Safeguard:
  NEVER assumes a symmetry is conserved without verifying [H, S] == 0 first.
  Supports:
    - Diagonal occupation symmetries (Particle Number N_hat, Total Spin S_z,
      custom diagonal occupation labels): restricts directly via O(D) index
      selection without dense matrix diagonalization of S.
    - Cyclic unitary symmetries (Spatial Inversion Parity Pi, Lattice
      Translation T for periodic chains): constructs exact orthonormal
      eigenspace bases Q_q via analytical group projectors P_q = (1/L) sum_r q^{-r} U^r.
    - General user-defined commuting Hermitian operators S: extracts eigenspaces
      via Hermitian `eigh` (memory-guarded).
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.linalg import eigh, qr

from schrodinger.exceptions import (
    HamiltonianConstructionError,
    InvalidPhysicalParameterError
)
from schrodinger.fock.modes import permute_occupation
from schrodinger.fock.space import FockSpace
from schrodinger.fock.state import ManyBodyState, StorageBackend
from schrodinger.hilbert.memory import MemoryEstimator
from .hamiltonian import ManyBodyHamiltonian
from .solver import EDResult, EDSolverStrategy, ExactDiagonalizationSolver


@dataclass(frozen=True)
class SymmetryCheckReport:
    """Validation report for [H, S] == 0."""
    symmetry_name: str
    is_conserved: bool
    commutator_norm: float
    tolerance: float
    note: str


class SymmetryOperator:
    """
    Represents a symmetry operator S acting on a `FockSpace`, either via an
    exact diagonal occupation quantum-number function (fast O(D) sector slicing)
    or a sparse unitary/Hermitian matrix on the Fock basis.
    """

    def __init__(
        self,
        fock_space: FockSpace,
        name: str,
        sparse_matrix: Optional[sparse.csr_matrix] = None,
        diagonal_labels: Optional[Sequence[Any]] = None,
        is_unitary: bool = False,
        cyclic_order: Optional[int] = None
    ):
        self.fock_space = fock_space
        self.name = str(name)
        self.diagonal_labels: Optional[Tuple[Any, ...]] = tuple(diagonal_labels) if diagonal_labels is not None else None
        self.is_unitary: bool = bool(is_unitary)
        self.cyclic_order: Optional[int] = int(cyclic_order) if cyclic_order is not None else None

        if sparse_matrix is None and self.diagonal_labels is None:
            raise InvalidPhysicalParameterError("Provide either `sparse_matrix` or `diagonal_labels`.")
        if self.diagonal_labels is not None and len(self.diagonal_labels) != fock_space.total_dim:
            raise InvalidPhysicalParameterError("diagonal_labels length must equal fock_space.total_dim.")
        if sparse_matrix is not None:
            sp = sparse_matrix.tocsr().astype(np.complex128)
            if sp.shape != (fock_space.total_dim, fock_space.total_dim):
                raise InvalidPhysicalParameterError(
                    f"Symmetry operator shape {sp.shape} != ({fock_space.total_dim}, {fock_space.total_dim})."
                )
            self._sparse: Optional[sparse.csr_matrix] = sp
        else:
            self._sparse = None

    @property
    def is_diagonal_in_fock_basis(self) -> bool:
        return self.diagonal_labels is not None

    def to_sparse(self) -> sparse.csr_matrix:
        if self._sparse is not None:
            return self._sparse.copy()
        # Construct diagonal matrix from numeric diagonal labels
        diag_vals = np.array([complex(float(lbl)) for lbl in self.diagonal_labels], dtype=np.complex128)  # type: ignore[arg-type]
        return sparse.diags(diag_vals, format="csr")

    @classmethod
    def particle_number(cls, fock_space: FockSpace) -> "SymmetryOperator":
        occs = fock_space.basis_occupations()
        labels = [int(sum(occ)) for occ in occs]
        return cls(fock_space, name="ParticleNumber(N)", diagonal_labels=labels)

    @classmethod
    def total_sz(
        cls,
        fock_space: FockSpace,
        spin_values: Optional[Sequence[float]] = None
    ) -> "SymmetryOperator":
        """
        Total spin projection S_z = sum_k s_k n_k. If `spin_values` is omitted,
        infers +1/2 for `spin_label == 'up'` and -1/2 for `spin_label == 'down'`
        from `fock_space.modes`.
        """
        if spin_values is None:
            s_vals: List[float] = []
            for mode in fock_space.modes:
                if mode.spin_label == "up":
                    s_vals.append(0.5)
                elif mode.spin_label == "down":
                    s_vals.append(-0.5)
                else:
                    raise InvalidPhysicalParameterError(
                        f"Mode '{mode.mode_id}' has spin_label={mode.spin_label!r}; pass explicit `spin_values`."
                    )
        else:
            if len(spin_values) != fock_space.num_modes:
                raise InvalidPhysicalParameterError("spin_values length must match fock_space.num_modes.")
            s_vals = [float(x) for x in spin_values]

        occs = fock_space.basis_occupations()
        labels = [round(sum(s_vals[k] * occ[k] for k in range(fock_space.num_modes)), 8) for occ in occs]
        return cls(fock_space, name="TotalSz", diagonal_labels=labels)

    @classmethod
    def from_mode_permutation(
        cls,
        fock_space: FockSpace,
        mode_permutation: Sequence[int],
        name: str = "ModePermutation",
        cyclic_order: Optional[int] = None
    ) -> "SymmetryOperator":
        """Builds exact unitary Fock-basis permutation matrix (including fermionic parity signs)."""
        occs = fock_space.basis_occupations()
        lookup = {occ: idx for idx, occ in enumerate(occs)}
        d = len(occs)
        rows: List[int] = []
        cols: List[int] = []
        data: List[complex] = []

        for col_idx, occ in enumerate(occs):
            sgn, new_occ = permute_occupation(occ, mode_permutation, fock_space.statistics)
            row_idx = lookup.get(new_occ)
            if row_idx is None:
                raise InvalidPhysicalParameterError(
                    f"Mode permutation '{name}' maps {occ} -> {new_occ}, which lies outside '{fock_space.name}'."
                )
            rows.append(row_idx)
            cols.append(col_idx)
            data.append(complex(sgn))

        mat = sparse.csr_matrix((data, (rows, cols)), shape=(d, d), dtype=np.complex128)
        return cls(fock_space, name=name, sparse_matrix=mat, is_unitary=True, cyclic_order=cyclic_order)

    @classmethod
    def spatial_parity(cls, fock_space: FockSpace, orbitals_per_site: int = 1) -> "SymmetryOperator":
        """Spatial inversion site i -> (L - 1 - i) preserving internal orbital/spin index."""
        ops = int(orbitals_per_site)
        if ops < 1 or fock_space.num_modes % ops != 0:
            raise InvalidPhysicalParameterError("num_modes must be divisible by orbitals_per_site.")
        n_sites = fock_space.num_modes // ops
        perm = [0] * fock_space.num_modes
        for site in range(n_sites):
            new_site = n_sites - 1 - site
            for orb in range(ops):
                perm[site * ops + orb] = new_site * ops + orb
        return cls.from_mode_permutation(fock_space, perm, name="SpatialParity(Pi)", cyclic_order=2)

    @classmethod
    def lattice_translation(cls, fock_space: FockSpace, orbitals_per_site: int = 1) -> "SymmetryOperator":
        """Periodic 1-site translation site i -> (i + 1) mod L preserving internal spin/orbital index."""
        ops = int(orbitals_per_site)
        if ops < 1 or fock_space.num_modes % ops != 0:
            raise InvalidPhysicalParameterError("num_modes must be divisible by orbitals_per_site.")
        n_sites = fock_space.num_modes // ops
        perm = [0] * fock_space.num_modes
        for site in range(n_sites):
            new_site = (site + 1) % n_sites
            for orb in range(ops):
                perm[site * ops + orb] = new_site * ops + orb
        return cls.from_mode_permutation(
            fock_space, perm, name=f"LatticeTranslation(L={n_sites})", cyclic_order=n_sites
        )

    @classmethod
    def custom_hermitian(
        cls,
        fock_space: FockSpace,
        matrix: Union[np.ndarray, sparse.spmatrix],
        name: str = "CustomSymmetry",
        tol: float = 1e-10
    ) -> "SymmetryOperator":
        sp = matrix.tocsr().astype(np.complex128) if sparse.issparse(matrix) else sparse.csr_matrix(np.asarray(matrix, dtype=np.complex128))
        diff = sp - sp.conj().T
        h_err = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        if h_err > tol:
            raise InvalidPhysicalParameterError(f"Custom symmetry operator '{name}' is not Hermitian (err={h_err:.3e}).")
        return cls(fock_space, name=name, sparse_matrix=sp, is_unitary=False)


@dataclass
class SymmetrySectorResult:
    """Diagonalization result for a single symmetry sector q."""
    symmetry_name: str
    sector_label: Any
    sector_dim: int
    energies: np.ndarray
    reconstructed_states: Tuple[ManyBodyState, ...]
    max_residual: float


class SymmetrySectorDecomposer:
    """Verifies [H, S] == 0 and block-diagonalizes `ManyBodyHamiltonian` by symmetry sectors."""

    @staticmethod
    def check_commutation(
        hamiltonian: ManyBodyHamiltonian,
        symmetry: SymmetryOperator,
        tol: float = 1e-9
    ) -> SymmetryCheckReport:
        if not hamiltonian.fock_space.is_compatible_with(symmetry.fock_space):
            raise InvalidPhysicalParameterError("Hamiltonian and SymmetryOperator FockSpaces are incompatible.")
        h_sp = hamiltonian.to_sparse("csr")
        s_sp = symmetry.to_sparse()
        comm = (h_sp @ s_sp) - (s_sp @ h_sp)
        norm = float(np.max(np.abs(comm.data))) if comm.nnz > 0 else 0.0
        ok = norm <= tol
        note = (
            f"Verified [H, {symmetry.name}] == 0 (max entry {norm:.2e} <= {tol:.1e})."
            if ok
            else f"Symmetry NOT conserved: ||[H, {symmetry.name}]||_max = {norm:.3e} > {tol:.1e}."
        )
        return SymmetryCheckReport(
            symmetry_name=symmetry.name,
            is_conserved=ok,
            commutator_norm=norm,
            tolerance=float(tol),
            note=note
        )

    @classmethod
    def _build_sector_bases(
        cls,
        symmetry: SymmetryOperator,
        tol: float = 1e-8
    ) -> Dict[Any, Union[np.ndarray, sparse.csc_matrix]]:
        """
        Returns mapping sector_label -> orthonormal basis transform Q_q (shape D x d_q).
        For diagonal basis symmetries, returns an index array (`np.ndarray` of int64)
        for zero-overhead slicing H[idx][:, idx].
        """
        if symmetry.is_diagonal_in_fock_basis:
            groups: Dict[Any, List[int]] = {}
            for idx, lbl in enumerate(symmetry.diagonal_labels):  # type: ignore[arg-type]
                groups.setdefault(lbl, []).append(idx)
            return {lbl: np.array(indices, dtype=np.int64) for lbl, indices in sorted(groups.items(), key=lambda kv: kv[0])}

        d = symmetry.fock_space.total_dim
        MemoryEstimator.check_dense_matrix_allocation(d, d, policy=symmetry.fock_space.policy, context="non-diagonal symmetry eigenspaces")

        # Cyclic unitary symmetry (e.g., Parity L=2 or Lattice Translation L=n_sites)
        if symmetry.is_unitary and symmetry.cyclic_order is not None:
            order = symmetry.cyclic_order
            u_sp = symmetry.to_sparse()
            powers = [sparse.eye(d, dtype=np.complex128, format="csr")]
            for _ in range(1, order):
                powers.append((powers[-1] @ u_sp).tocsr())

            sectors: Dict[Any, sparse.csc_matrix] = {}
            for m in range(order):
                if order == 2:
                    lbl: Any = +1 if m == 0 else -1
                    eigval = 1.0 if m == 0 else -1.0
                else:
                    lbl = f"k={m}*(2pi/{order})"
                    eigval = np.exp(-2j * np.pi * m / order)

                proj = np.zeros((d, d), dtype=np.complex128)
                for r in range(order):
                    proj += (np.conj(eigval) ** r) * powers[r].toarray()
                proj /= float(order)

                # Extract orthonormal column basis of projector image via SVD
                u_mat, s_vals, _ = np.linalg.svd(proj, full_matrices=False)
                rank = int(np.sum(s_vals > 0.5))
                if rank > 0:
                    sectors[lbl] = sparse.csc_matrix(u_mat[:, :rank])
            return sectors

        # General commuting Hermitian operator S
        s_dense = symmetry.to_sparse().toarray()
        s_herm = 0.5 * (s_dense + s_dense.conj().T)
        evals, evecs = eigh(s_herm)
        sectors_h: Dict[Any, sparse.csc_matrix] = {}
        i = 0
        while i < d:
            j = i + 1
            while j < d and abs(evals[j] - evals[i]) <= tol:
                j += 1
            lbl_val = round(float(np.mean(evals[i:j])), 8)
            sectors_h[lbl_val] = sparse.csc_matrix(evecs[:, i:j])
            i = j
        return sectors_h

    @classmethod
    def solve_by_sectors(
        cls,
        hamiltonian: ManyBodyHamiltonian,
        symmetry: SymmetryOperator,
        num_states_per_sector: Optional[int] = None,
        sectors_to_solve: Optional[Sequence[Any]] = None,
        commutator_tol: float = 1e-9,
        state_backend: StorageBackend = StorageBackend.SPARSE
    ) -> Tuple[SymmetryCheckReport, Dict[Any, SymmetrySectorResult]]:
        """
        Verifies [H, S] == 0, projects H into each symmetry sector, diagonalizes
        each block independently, and reconstructs full-space `ManyBodyState` eigenstates.
        """
        check = cls.check_commutation(hamiltonian, symmetry, tol=commutator_tol)
        if not check.is_conserved:
            raise HamiltonianConstructionError(check.note)

        h_sp = hamiltonian.to_sparse("csr")
        bases = cls._build_sector_bases(symmetry)
        selected_keys = list(bases.keys()) if sectors_to_solve is None else [k for k in sectors_to_solve if k in bases]
        if len(selected_keys) == 0:
            raise InvalidPhysicalParameterError(
                f"None of requested sectors {sectors_to_solve} exist in {symmetry.name} (available: {list(bases.keys())})."
            )

        results: Dict[Any, SymmetrySectorResult] = {}
        for key in selected_keys:
            basis_obj = bases[key]
            if isinstance(basis_obj, np.ndarray):
                # Fast diagonal index slice
                idx = basis_obj
                d_q = idx.size
                h_sub = h_sp[idx, :][:, idx].toarray()
            else:
                q_mat = basis_obj  # (D, d_q)
                d_q = q_mat.shape[1]
                h_sub = (q_mat.conj().T @ (h_sp @ q_mat)).toarray()

            h_sub = 0.5 * (h_sub + h_sub.conj().T)
            k_q = d_q if num_states_per_sector is None else min(int(num_states_per_sector), d_q)
            evals_q, evecs_q = eigh(h_sub, subset_by_index=[0, k_q - 1])
            evals_q = np.real(evals_q).astype(np.float64)

            states_q: List[ManyBodyState] = []
            max_res = 0.0
            for c_idx in range(k_q):
                c_vec = evecs_q[:, c_idx].astype(np.complex128)
                if isinstance(basis_obj, np.ndarray):
                    full_v = np.zeros(hamiltonian.dim, dtype=np.complex128)
                    full_v[basis_obj] = c_vec
                else:
                    full_v = np.asarray(basis_obj @ c_vec, dtype=np.complex128).ravel()
                full_v /= np.linalg.norm(full_v)
                res = float(np.linalg.norm((h_sp @ full_v) - evals_q[c_idx] * full_v))
                max_res = max(max_res, res)

                st = ManyBodyState.from_dense_vector(
                    hamiltonian.fock_space, full_v, normalize=False, label=f"|{symmetry.name}={key}, n={c_idx}>"
                )
                states_q.append(st if state_backend == StorageBackend.DENSE else st.to_backend(state_backend))

            results[key] = SymmetrySectorResult(
                symmetry_name=symmetry.name,
                sector_label=key,
                sector_dim=d_q,
                energies=evals_q,
                reconstructed_states=tuple(states_q),
                max_residual=max_res
            )

        return check, results
