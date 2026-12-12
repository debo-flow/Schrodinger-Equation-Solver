"""
Exact Diagonalization Engine, Ground/Excited Solvers & Spectral Analysis (Milestone 40).

Supports three validated Hermitian solver backends:
  - `'dense'`       : `scipy.linalg.eigh` (complete or partial spectrum for small/moderate spaces)
  - `'sparse'`      : `scipy.sparse.linalg.eigsh` on assembled CSR matrix
  - `'matrix_free'` : `scipy.sparse.linalg.eigsh` on `MatrixFreeFockHamiltonian` `LinearOperator`
  - `'auto'`        : selects `'dense'` for dim <= 512 (or when k >= dim - 1), otherwise `'sparse'`

Enforces strict scientific safeguards:
  1. Validates Hermiticity BEFORE invoking any Hermitian eigensolver (never calls
     `eigh`/`eigsh` on an unvalidated or non-Hermitian matrix).
  2. Verifies eigenvalue residuals ||H psi_i - E_i psi_i||_2, normalization, and
     eigenvector orthonormality max |<psi_i | psi_j> - delta_ij|.
  3. Reconstructs eigenstates directly into Milestone 39 `ManyBodyState` objects
     preserving full `FockSpace` metadata, statistics, and canonical ordering.
  4. Explicitly distinguishes complete spectra (`is_complete_spectrum == True`) from
     truncated low-energy spectra, and labels numerical near-degeneracies cautiously.
"""

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from schrodinger.exceptions import (
    EigenvalueSolverError,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError
)
from schrodinger.fock.state import ManyBodyState, StorageBackend
from schrodinger.hilbert.memory import MemoryEstimator
from .hamiltonian import ManyBodyHamiltonian


class EDSolverStrategy(str, Enum):
    AUTO = "auto"
    DENSE = "dense"
    SPARSE = "sparse"
    MATRIX_FREE = "matrix_free"


@dataclass(frozen=True)
class SpectralAnalysisReport:
    """Spectral gaps, degeneracy clusters, and partial-vs-complete DOS diagnostics."""
    num_computed: int
    total_hilbert_dim: int
    is_complete_spectrum: bool
    ground_energy: float
    excitation_energies: np.ndarray            # E_k - E_0
    level_spacings: np.ndarray                 # E_{k+1} - E_k
    ground_state_gap: Optional[float]          # First strictly positive gap > degen_tol above E_0
    ground_degeneracy_estimate: int            # Numerically identified states within degen_tol of E_0
    degeneracy_clusters: Tuple[Tuple[float, int], ...]  # (mean_energy, multiplicity)
    degeneracy_tol: float
    dos_bin_edges: Optional[np.ndarray]
    dos_counts: Optional[np.ndarray]
    note: str


@dataclass
class EDResult:
    """Complete result bundle from `ExactDiagonalizationSolver`."""
    hamiltonian: ManyBodyHamiltonian
    strategy_used: EDSolverStrategy
    energies: np.ndarray                       # Ascending real eigenvalues, shape (k,)
    eigenvectors: np.ndarray                   # Orthonormal columns, shape (D, k)
    states: Tuple[ManyBodyState, ...]          # Reconstructed Milestone 39 ManyBodyState objects
    residuals: np.ndarray                      # ||H psi_i - E_i psi_i||_2 for each eigenstate
    max_residual: float
    orthogonality_error: float                 # max |V^dag V - I_k|
    hermiticity_error: float
    is_complete_spectrum: bool
    elapsed_ms: float
    spectral_analysis: SpectralAnalysisReport

    @property
    def ground_energy(self) -> float:
        return float(self.energies[0])

    @property
    def ground_state(self) -> ManyBodyState:
        return self.states[0]

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "hamiltonian": self.hamiltonian.name,
            "dim": self.hamiltonian.dim,
            "num_eigenstates": int(self.energies.size),
            "is_complete_spectrum": self.is_complete_spectrum,
            "strategy": self.strategy_used.value,
            "ground_energy": self.ground_energy,
            "ground_state_gap": self.spectral_analysis.ground_state_gap,
            "ground_degeneracy_estimate": self.spectral_analysis.ground_degeneracy_estimate,
            "max_residual": self.max_residual,
            "orthogonality_error": self.orthogonality_error,
            "hermiticity_error": self.hermiticity_error,
            "elapsed_ms": self.elapsed_ms
        }


@dataclass
class GroundStateResult:
    """Dedicated ground-state diagnostics bundle."""
    energy: float
    state: ManyBodyState
    residual: float
    norm: float
    degeneracy_estimate: int
    ground_gap: Optional[float]
    degenerate_subspace_states: Tuple[ManyBodyState, ...]
    strategy_used: EDSolverStrategy
    elapsed_ms: float
    note: str


class ExactDiagonalizationSolver:
    """Hermitian Exact Diagonalization engine over `ManyBodyHamiltonian`."""

    AUTO_DENSE_MAX_DIM: int = 512

    @staticmethod
    def analyze_spectrum(
        energies: np.ndarray,
        total_dim: int,
        degeneracy_tol: float = 1e-8,
        dos_bins: Optional[int] = None
    ) -> SpectralAnalysisReport:
        evals = np.sort(np.real(np.asarray(energies, dtype=np.float64).ravel()))
        k = evals.size
        is_complete = (k == int(total_dim))
        e0 = float(evals[0])
        exc = evals - e0
        spacings = np.diff(evals) if k > 1 else np.array([], dtype=np.float64)

        # Group numerically close eigenvalues into clusters
        clusters: List[Tuple[float, int]] = []
        i = 0
        while i < k:
            j = i + 1
            while j < k and abs(evals[j] - evals[i]) <= degeneracy_tol:
                j += 1
            clusters.append((float(np.mean(evals[i:j])), j - i))
            i = j

        gs_deg = clusters[0][1]
        gs_gap = float(clusters[1][0] - clusters[0][0]) if len(clusters) > 1 else None

        bin_edges: Optional[np.ndarray] = None
        counts: Optional[np.ndarray] = None
        if dos_bins is not None and int(dos_bins) >= 1 and k >= 2:
            counts_arr, edges_arr = np.histogram(evals, bins=int(dos_bins))
            counts = counts_arr.astype(np.float64)
            bin_edges = edges_arr.astype(np.float64)

        scope_note = (
            f"Complete exact spectrum ({k}/{total_dim} eigenvalues)."
            if is_complete
            else f"Partial low-energy spectrum ({k}/{total_dim} eigenvalues; NOT the complete density of states)."
        )
        deg_note = (
            f" {gs_deg} states lie within degeneracy_tol={degeneracy_tol:.1e} of E0 "
            "(verify via symmetry operators before declaring exact degeneracy)."
            if gs_deg > 1
            else ""
        )
        return SpectralAnalysisReport(
            num_computed=k,
            total_hilbert_dim=int(total_dim),
            is_complete_spectrum=is_complete,
            ground_energy=e0,
            excitation_energies=exc,
            level_spacings=spacings,
            ground_state_gap=gs_gap,
            ground_degeneracy_estimate=gs_deg,
            degeneracy_clusters=tuple(clusters),
            degeneracy_tol=float(degeneracy_tol),
            dos_bin_edges=bin_edges,
            dos_counts=counts,
            note=scope_note + deg_note
        )

    @classmethod
    def solve(
        cls,
        hamiltonian: ManyBodyHamiltonian,
        num_eigenstates: Optional[int] = 6,
        strategy: EDSolverStrategy = EDSolverStrategy.AUTO,
        tol: float = 1e-10,
        maxiter: Optional[int] = None,
        v0: Optional[np.ndarray] = None,
        degeneracy_tol: float = 1e-8,
        state_backend: Optional[StorageBackend] = None,
        hermiticity_tol: Optional[float] = None,
        dos_bins: Optional[int] = None
    ) -> EDResult:
        """
        Diagonalizes `hamiltonian` for the lowest `num_eigenstates` (or full spectrum
        when `num_eigenstates is None` or equals `dim`), after validating Hermiticity.
        """
        d = hamiltonian.dim
        k = d if num_eigenstates is None else int(num_eigenstates)
        if isinstance(k, bool) or k < 1:
            raise InvalidPhysicalParameterError(f"num_eigenstates must be >= 1 or None; got {num_eigenstates!r}.")
        if k > d:
            raise InvalidPhysicalParameterError(
                f"Requested num_eigenstates={k} exceeds FockSpace dimension D={d} "
                f"for '{hamiltonian.name}'."
            )

        # Mandatory Hermiticity check BEFORE calling any Hermitian eigensolver
        h_val = hamiltonian.validate(tol=hermiticity_tol)
        if not h_val.is_hermitian:
            raise HamiltonianConstructionError(
                f"Refusing Hermitian exact diagonalization on non-Hermitian Hamiltonian '{hamiltonian.name}' "
                f"(||H - H†|| = {h_val.hermiticity_error:.3e})."
            )

        # Strategy selection
        chosen = EDSolverStrategy(strategy)
        if chosen == EDSolverStrategy.AUTO:
            if d <= cls.AUTO_DENSE_MAX_DIM or k >= d - 1:
                chosen = EDSolverStrategy.DENSE
            else:
                chosen = EDSolverStrategy.SPARSE
        elif chosen in (EDSolverStrategy.SPARSE, EDSolverStrategy.MATRIX_FREE) and k >= d - 1:
            if d <= 2048:
                chosen = EDSolverStrategy.DENSE
            else:
                raise InvalidPhysicalParameterError(
                    f"Iterative ARPACK `eigsh` requires num_eigenstates < dim - 1 (got k={k}, dim={d})."
                )

        t0 = time.perf_counter()
        if d == 1:
            val0 = float(np.real(hamiltonian.to_sparse("csr")[0, 0]))
            evals = np.array([val0], dtype=np.float64)
            evecs = np.array([[1.0 + 0.0j]], dtype=np.complex128)
            chosen = EDSolverStrategy.DENSE
        elif chosen == EDSolverStrategy.DENSE:
            MemoryEstimator.check_dense_matrix_allocation(d, d, policy=hamiltonian.fock_space.policy, context="ED dense eigh")
            h_dense = hamiltonian.to_dense()
            # Symmetrize floating-point noise after Hermiticity was verified
            h_herm = 0.5 * (h_dense + h_dense.conj().T)
            if h_val.is_real_valued:
                w_all, v_all = eigh(np.real(h_herm), subset_by_index=[0, k - 1])
            else:
                w_all, v_all = eigh(h_herm, subset_by_index=[0, k - 1])
            evals = np.real(w_all).astype(np.float64)
            evecs = v_all.astype(np.complex128)
        elif chosen == EDSolverStrategy.SPARSE:
            h_sp = hamiltonian.to_sparse("csr")
            try:
                w_raw, v_raw = eigsh(h_sp, k=k, which="SA", tol=tol, maxiter=maxiter, v0=v0)
            except Exception as exc:
                raise EigenvalueSolverError(f"Sparse eigsh failed for '{hamiltonian.name}': {exc}") from exc
            order = np.argsort(np.real(w_raw))
            evals = np.real(w_raw[order]).astype(np.float64)
            evecs = v_raw[:, order].astype(np.complex128)
        else:  # MATRIX_FREE
            linop = hamiltonian.as_linear_operator()
            try:
                w_raw, v_raw = eigsh(linop, k=k, which="SA", tol=tol, maxiter=maxiter, v0=v0)
            except Exception as exc:
                raise EigenvalueSolverError(f"Matrix-free eigsh failed for '{hamiltonian.name}': {exc}") from exc
            order = np.argsort(np.real(w_raw))
            evals = np.real(w_raw[order]).astype(np.float64)
            evecs = v_raw[:, order].astype(np.complex128)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Canonical phase gauge + residual verification + ManyBodyState reconstruction
        op_apply = hamiltonian.as_linear_operator() if chosen == EDSolverStrategy.MATRIX_FREE else hamiltonian.to_sparse("csr")
        residuals = np.zeros(k, dtype=np.float64)
        reconstructed: List[ManyBodyState] = []

        target_bk = state_backend
        if target_bk is None:
            target_bk = StorageBackend.BITSTRING if hamiltonian.fock_space.is_fermionic and d > 256 else StorageBackend.DENSE

        for idx in range(k):
            v = evecs[:, idx]
            v = v / np.linalg.norm(v)
            # Canonical deterministic phase: make largest-magnitude entry real & positive
            max_i = int(np.argmax(np.abs(v)))
            if abs(v[max_i]) > 1e-15:
                v = v * np.exp(-1j * np.angle(v[max_i]))
            evecs[:, idx] = v

            hv = op_apply.matvec(v) if chosen == EDSolverStrategy.MATRIX_FREE else (op_apply @ v)
            residuals[idx] = float(np.linalg.norm(hv - evals[idx] * v))

            st_dense = ManyBodyState.from_dense_vector(
                hamiltonian.fock_space, v, normalize=False, allow_zero=False, label=f"|psi_{idx}>"
            )
            reconstructed.append(st_dense if target_bk == StorageBackend.DENSE else st_dense.to_backend(target_bk))

        gram = evecs.conj().T @ evecs
        orth_err = float(np.max(np.abs(gram - np.eye(k))))
        spec_rep = cls.analyze_spectrum(evals, total_dim=d, degeneracy_tol=degeneracy_tol, dos_bins=dos_bins)

        return EDResult(
            hamiltonian=hamiltonian,
            strategy_used=chosen,
            energies=evals,
            eigenvectors=evecs,
            states=tuple(reconstructed),
            residuals=residuals,
            max_residual=float(np.max(residuals)),
            orthogonality_error=orth_err,
            hermiticity_error=h_val.hermiticity_error,
            is_complete_spectrum=(k == d),
            elapsed_ms=elapsed_ms,
            spectral_analysis=spec_rep
        )

    @classmethod
    def solve_ground_state(
        cls,
        hamiltonian: ManyBodyHamiltonian,
        probe_states: int = 4,
        strategy: EDSolverStrategy = EDSolverStrategy.AUTO,
        tol: float = 1e-10,
        degeneracy_tol: float = 1e-8,
        state_backend: Optional[StorageBackend] = None
    ) -> GroundStateResult:
        """
        Dedicated ground-state calculation probing lowest `min(probe_states, dim)`
        states to detect numerical near-degeneracy and ground-state gap.
        """
        k_req = min(max(1, int(probe_states)), hamiltonian.dim)
        if strategy in (EDSolverStrategy.SPARSE, EDSolverStrategy.MATRIX_FREE) and hamiltonian.dim > 2:
            k_req = min(k_req, hamiltonian.dim - 2)
        res = cls.solve(
            hamiltonian,
            num_eigenstates=k_req,
            strategy=strategy,
            tol=tol,
            degeneracy_tol=degeneracy_tol,
            state_backend=state_backend
        )
        deg = res.spectral_analysis.ground_degeneracy_estimate
        deg_states = res.states[:deg]
        note = (
            f"Unique ground state within tol={degeneracy_tol:.1e} (gap={res.spectral_analysis.ground_state_gap})."
            if deg == 1
            else f"{deg} states fall within {degeneracy_tol:.1e} of E0 (potential degeneracy; inspect symmetry sectors)."
        )
        return GroundStateResult(
            energy=res.ground_energy,
            state=res.ground_state,
            residual=float(res.residuals[0]),
            norm=res.ground_state.norm,
            degeneracy_estimate=deg,
            ground_gap=res.spectral_analysis.ground_state_gap,
            degenerate_subspace_states=deg_states,
            strategy_used=res.strategy_used,
            elapsed_ms=res.elapsed_ms,
            note=note
        )

    @classmethod
    def solve_excited_states(
        cls,
        hamiltonian: ManyBodyHamiltonian,
        num_states: int = 6,
        strategy: EDSolverStrategy = EDSolverStrategy.AUTO,
        tol: float = 1e-10,
        degeneracy_tol: float = 1e-8,
        state_backend: Optional[StorageBackend] = None
    ) -> EDResult:
        """Computes the lowest `num_states` eigenstates with full spectral & orthogonality diagnostics."""
        return cls.solve(
            hamiltonian,
            num_eigenstates=num_states,
            strategy=strategy,
            tol=tol,
            degeneracy_tol=degeneracy_tol,
            state_backend=state_backend
        )
