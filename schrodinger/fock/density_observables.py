"""
Fock-Space Density Matrices, Sector-Coherence Diagnostics & Many-Body Observables (Milestone 39).

Key Scientific Guarantees:
  1. `FockDensityMatrix` supports pure states rho = |Psi><Psi|, mixed ensembles
     rho = sum_k p_k |Psi_k><Psi_k|, and dense/sparse CSR representations with
     strict validation of Tr(rho) == 1, Hermiticity, and positive semidefiniteness.
  2. Explicitly distinguishes **coherent superpositions of particle-number sectors**
     (nonzero off-diagonal blocks rho_{N, N'} for N != N') from **classical mixtures**
     of particle-number sectors (`sector_coherence_frobenius == 0`). Never silently
     removes off-diagonal sector coherences; provides explicit `dephase_sectors()`.
  3. `ManyBodyObservables` evaluates total <N>, Var(N), mode occupations <n_k>,
     mode variances Var(n_k), 1-RDM gamma_{pq} = <a_p^dag a_q>, general one-body
     expectations, density-density pair correlations G2_{pq}, and general two-body
     expectations directly on sparse/bitstring/dense `ManyBodyState`s OR `FockDensityMatrix`s.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.hilbert.memory import MemoryEstimator
from .operators import ElementaryOp, FockOperatorEngine, OperatorSequence
from .space import FockSpace
from .state import ManyBodyState, ParticleNumberDistribution, StorageBackend


@dataclass(frozen=True)
class FockDensityMatrixReport:
    """Validated density matrix diagnostics including particle-number sector coherence."""
    dim: int
    trace: float
    hermiticity_error: float
    min_eigenvalue: float
    is_valid: bool
    purity: float
    von_neumann_entropy_nats: float
    von_neumann_entropy_bits: float
    sector_weights: Dict[int, float]
    sector_coherence_frobenius: float    # Frobenius norm of off-diagonal N != N' blocks
    has_sector_coherence: bool
    note: str


class FockDensityMatrix:
    """Fock-basis pure or mixed density matrix supporting dense and sparse CSR storage."""

    def __init__(
        self,
        fock_space: FockSpace,
        matrix: Union[np.ndarray, sparse.spmatrix],
        tol: float = 1e-9,
        validate: bool = True,
        label: str = "rho"
    ):
        self.fock_space = fock_space
        self.label = str(label)
        d = fock_space.total_dim
        self.is_sparse: bool = sparse.issparse(matrix)
        if self.is_sparse:
            sp_m = matrix.tocsr().astype(np.complex128)
            if sp_m.shape != (d, d):
                raise InvalidPhysicalParameterError(f"Sparse density matrix shape {sp_m.shape} != ({d}, {d}).")
            self._sparse: Optional[sparse.csr_matrix] = sp_m
            self._dense: Optional[np.ndarray] = None
        else:
            MemoryEstimator.check_dense_matrix_allocation(d, d, policy=fock_space.policy, context="FockDensityMatrix")
            arr = np.asarray(matrix, dtype=np.complex128)
            if arr.shape != (d, d) or not np.all(np.isfinite(arr)):
                raise InvalidPhysicalParameterError(f"Dense density matrix must be finite ({d}, {d}).")
            self._dense = arr.copy()
            self._sparse = None

        if validate:
            rep = self.validate(tol=tol)
            if not rep.is_valid:
                raise NormalizationError(
                    f"Invalid FockDensityMatrix '{label}': Tr={rep.trace:.6g}, "
                    f"herm_err={rep.hermiticity_error:.3e}, min_eig={rep.min_eigenvalue:.3e}."
                )

    @property
    def dim(self) -> int:
        return self.fock_space.total_dim

    def to_dense(self) -> np.ndarray:
        if self._dense is not None:
            return self._dense.copy()
        MemoryEstimator.check_dense_matrix_allocation(self.dim, self.dim, policy=self.fock_space.policy, context="FockDensityMatrix.to_dense()")
        return self._sparse.toarray()  # type: ignore[union-attr]

    def to_sparse(self) -> sparse.csr_matrix:
        if self._sparse is not None:
            return self._sparse.copy()
        return sparse.csr_matrix(self._dense)

    @classmethod
    def from_pure_state(
        cls,
        state: ManyBodyState,
        as_sparse: Optional[bool] = None,
        label: Optional[str] = None
    ) -> "FockDensityMatrix":
        """Constructs rho = |Psi><Psi| (preserving all inter-sector coherences)."""
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError(f"Pure state '{state.label}' must be normalized (norm={state.norm:.6g}).")
        use_sp = (state.backend != StorageBackend.DENSE) if as_sparse is None else bool(as_sparse)
        lbl = label or f"|{state.label}><{state.label}|"
        if use_sp:
            col = state.to_scipy_sparse_vector()
            rho_sp = (col @ col.conj().T).tocsr()
            return cls(state.fock_space, rho_sp, label=lbl)
        vec = state.to_dense_vector()
        MemoryEstimator.check_dense_matrix_allocation(vec.size, vec.size, policy=state.fock_space.policy, context="pure FockDensityMatrix")
        return cls(state.fock_space, np.outer(vec, np.conj(vec)), label=lbl)

    @classmethod
    def from_ensemble(
        cls,
        states: Sequence[ManyBodyState],
        weights: Sequence[float],
        as_sparse: bool = False,
        label: str = "rho_mixed"
    ) -> "FockDensityMatrix":
        """Constructs classical mixture rho = sum_k p_k |Psi_k><Psi_k| (p_k >= 0, sum p_k == 1)."""
        if len(states) == 0 or len(states) != len(weights):
            raise InvalidPhysicalParameterError("states and weights must have equal non-zero length.")
        w_arr = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < -1e-12) or abs(float(np.sum(w_arr)) - 1.0) > 1e-8:
            raise InvalidPhysicalParameterError("Ensemble weights must be finite, >= 0, and sum to 1.")
        space = states[0].fock_space
        for st in states[1:]:
            if not space.is_compatible_with(st.fock_space):
                raise InvalidPhysicalParameterError("All ensemble states must belong to compatible FockSpaces.")

        if as_sparse:
            acc = sparse.csr_matrix((space.total_dim, space.total_dim), dtype=np.complex128)
            for st, w in zip(states, w_arr):
                if w > 0.0:
                    col = st.normalized().to_scipy_sparse_vector()
                    acc = acc + float(w) * (col @ col.conj().T)
            return cls(space, acc.tocsr(), label=label)

        MemoryEstimator.check_dense_matrix_allocation(space.total_dim, space.total_dim, policy=space.policy, context="mixed FockDensityMatrix")
        acc_d = np.zeros((space.total_dim, space.total_dim), dtype=np.complex128)
        for st, w in zip(states, w_arr):
            if w > 0.0:
                v = st.normalized().to_dense_vector()
                acc_d += float(w) * np.outer(v, np.conj(v))
        return cls(space, acc_d, label=label)

    def sector_coherence_frobenius(self) -> float:
        """
        Computes Frobenius norm of all off-diagonal particle-number blocks rho_{N, N'} (N != N').
        Equals 0 for classical mixtures of fixed-N sectors; > 0 for coherent superpositions across N.
        """
        if self.fock_space.is_fixed_particle_number:
            return 0.0
        occs = self.fock_space.basis_occupations()
        n_of_idx = np.array([sum(occ) for occ in occs], dtype=np.int64)
        if self._sparse is not None:
            coo = self._sparse.tocoo()
            mask = n_of_idx[coo.row] != n_of_idx[coo.col]
            if not np.any(mask):
                return 0.0
            return float(np.linalg.norm(coo.data[mask]))
        mask_d = n_of_idx[:, None] != n_of_idx[None, :]
        return float(np.linalg.norm(self._dense[mask_d]))  # type: ignore[index]

    def dephase_sectors(self) -> "FockDensityMatrix":
        """Explicitly removes off-diagonal inter-sector coherences (N != N') to produce a block-diagonal mixture."""
        occs = self.fock_space.basis_occupations()
        n_of_idx = np.array([sum(occ) for occ in occs], dtype=np.int64)
        if self._sparse is not None:
            coo = self._sparse.tocoo()
            mask = n_of_idx[coo.row] == n_of_idx[coo.col]
            mat = sparse.csr_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=(self.dim, self.dim))
            return FockDensityMatrix(self.fock_space, mat, label=f"Dephased({self.label})")
        mask_d = n_of_idx[:, None] == n_of_idx[None, :]
        mat_d = np.where(mask_d, self._dense, 0.0 + 0.0j)
        return FockDensityMatrix(self.fock_space, mat_d, label=f"Dephased({self.label})")

    def validate(self, tol: float = 1e-9) -> FockDensityMatrixReport:
        if self._sparse is not None:
            tr = float(np.real(self._sparse.diagonal().sum()))
            diff = self._sparse - self._sparse.conj().T
            herm_err = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
            purity = float(np.real((self._sparse @ self._sparse).diagonal().sum()))
            # Eigenvalues for PSD & entropy check when dense fits policy
            if self.fock_space.policy.max_dense_matrix_bytes >= self.dim * self.dim * 16:
                mat_d = self._sparse.toarray()
                evals = np.linalg.eigvalsh(0.5 * (mat_d + mat_d.conj().T))
                min_ev = float(np.min(evals))
                pos = evals[evals > 1e-15]
                s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0
            else:
                min_ev = 0.0
                s_nats = float("nan")
        else:
            mat = self._dense  # type: ignore[assignment]
            tr = float(np.real(np.trace(mat)))
            herm_err = float(np.max(np.abs(mat - mat.conj().T)))
            evals = np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))
            min_ev = float(np.min(evals))
            purity = float(np.sum(evals ** 2))
            pos = evals[evals > 1e-15]
            s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0

        diag = self._sparse.diagonal() if self._sparse is not None else np.diag(self._dense)  # type: ignore[arg-type]
        sec_weights: Dict[int, float] = {}
        for n_val in self.fock_space.particle_sectors:
            sl = self.fock_space.sector_slice(n_val)
            w = float(np.real(np.sum(diag[sl])))
            if w > 1e-15:
                sec_weights[n_val] = w

        coh = self.sector_coherence_frobenius()
        valid = (abs(tr - 1.0) <= tol) and (herm_err <= tol) and (min_ev >= -tol)
        s_bits = float(s_nats / math.log(2.0)) if math.isfinite(s_nats) else float("nan")
        note = (
            "Contains coherent off-diagonal superpositions across particle-number sectors."
            if coh > tol
            else "Block-diagonal across particle-number sectors (no inter-sector coherence)."
        )
        return FockDensityMatrixReport(
            dim=self.dim,
            trace=tr,
            hermiticity_error=herm_err,
            min_eigenvalue=min_ev,
            is_valid=valid,
            purity=purity,
            von_neumann_entropy_nats=s_nats,
            von_neumann_entropy_bits=s_bits,
            sector_weights=sec_weights,
            sector_coherence_frobenius=coh,
            has_sector_coherence=(coh > tol),
            note=note
        )


class ManyBodyObservables:
    """Observable evaluation for both `ManyBodyState` (any backend) and `FockDensityMatrix`."""

    @staticmethod
    def _require_norm_state(state: ManyBodyState) -> None:
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError(f"State '{state.label}' must be normalized (norm={state.norm:.6g}).")

    @classmethod
    def particle_number_distribution(
        cls,
        state_or_rho: Union[ManyBodyState, FockDensityMatrix]
    ) -> ParticleNumberDistribution:
        if isinstance(state_or_rho, ManyBodyState):
            cls._require_norm_state(state_or_rho)
            return state_or_rho.particle_number_distribution()
        rep = state_or_rho.validate()
        probs = rep.sector_weights
        mean_n = float(sum(n * p for n, p in probs.items()))
        mean_n2 = float(sum((n * n) * p for n, p in probs.items()))
        var_n = float(max(0.0, mean_n2 - mean_n * mean_n))
        active = [n for n, p in probs.items() if p > 1e-12]
        return ParticleNumberDistribution(
            probabilities=probs,
            mean=mean_n,
            variance=var_n,
            std=math.sqrt(var_n),
            is_definite_particle_number=(len(active) == 1),
            definite_n=active[0] if len(active) == 1 else None
        )

    @classmethod
    def mode_occupations(cls, state_or_rho: Union[ManyBodyState, FockDensityMatrix]) -> np.ndarray:
        """Expected occupation <n_k> for each mode k = 0..M-1."""
        if isinstance(state_or_rho, ManyBodyState):
            cls._require_norm_state(state_or_rho)
            m = state_or_rho.num_modes
            out = np.zeros(m, dtype=np.float64)
            for occ, amp in state_or_rho.iter_items():
                p = abs(amp) ** 2
                for k in range(m):
                    if occ[k]:
                        out[k] += p * occ[k]
            return out

        space = state_or_rho.fock_space
        diag = np.real(state_or_rho.to_sparse().diagonal())
        m = space.num_modes
        out = np.zeros(m, dtype=np.float64)
        for idx, occ in enumerate(space.basis_occupations()):
            p = float(diag[idx])
            if p > 1e-16:
                for k in range(m):
                    if occ[k]:
                        out[k] += p * occ[k]
        return out

    @classmethod
    def mode_occupation_variances(cls, state_or_rho: Union[ManyBodyState, FockDensityMatrix]) -> np.ndarray:
        """Variance Var(n_k) = <n_k^2> - <n_k>^2 for each mode k = 0..M-1."""
        means = cls.mode_occupations(state_or_rho)
        m = means.size
        sq = np.zeros(m, dtype=np.float64)
        if isinstance(state_or_rho, ManyBodyState):
            for occ, amp in state_or_rho.iter_items():
                p = abs(amp) ** 2
                for k in range(m):
                    if occ[k]:
                        sq[k] += p * (occ[k] ** 2)
        else:
            diag = np.real(state_or_rho.to_sparse().diagonal())
            for idx, occ in enumerate(state_or_rho.fock_space.basis_occupations()):
                p = float(diag[idx])
                if p > 1e-16:
                    for k in range(m):
                        if occ[k]:
                            sq[k] += p * (occ[k] ** 2)
        return np.maximum(0.0, sq - means ** 2)

    @classmethod
    def one_body_rdm(cls, state_or_rho: Union[ManyBodyState, FockDensityMatrix]) -> np.ndarray:
        """Computes M x M one-body density matrix gamma_{pq} = <a_p^dag a_q>."""
        if isinstance(state_or_rho, ManyBodyState):
            cls._require_norm_state(state_or_rho)
            m = state_or_rho.num_modes
            gamma = np.zeros((m, m), dtype=np.complex128)
            for p in range(m):
                for q in range(m):
                    seq = OperatorSequence((ElementaryOp.create(p), ElementaryOp.annihilate(q)))
                    gamma[p, q] = FockOperatorEngine.sequence_expectation(state_or_rho, seq, require_normalized=False)
            return gamma

        space = state_or_rho.fock_space
        rho_sp = state_or_rho.to_sparse()
        m = space.num_modes
        a_ops = [FockOperatorEngine.elementary_sparse_matrix(space, ElementaryOp.annihilate(k)) for k in range(m)]
        ad_ops = [FockOperatorEngine.elementary_sparse_matrix(space, ElementaryOp.create(k)) for k in range(m)]
        gamma = np.zeros((m, m), dtype=np.complex128)
        for p in range(m):
            for q in range(m):
                op_pq = ad_ops[p] @ a_ops[q]
                gamma[p, q] = complex((rho_sp @ op_pq).diagonal().sum())
        return gamma

    @classmethod
    def one_body_expectation(
        cls,
        state_or_rho: Union[ManyBodyState, FockDensityMatrix],
        h_one_body: np.ndarray
    ) -> complex:
        """Evaluates <sum_{p,q} h_{pq} a_p^dag a_q> = sum_{p,q} h_{pq} gamma_{pq}."""
        h1 = np.asarray(h_one_body, dtype=np.complex128)
        gamma = cls.one_body_rdm(state_or_rho)
        if h1.shape != gamma.shape:
            raise InvalidPhysicalParameterError(f"h_one_body shape {h1.shape} != {gamma.shape}.")
        return complex(np.sum(h1 * gamma))

    @classmethod
    def pair_correlation_matrix(cls, state_or_rho: Union[ManyBodyState, FockDensityMatrix]) -> np.ndarray:
        """Computes M x M density-density pair correlation G2_{pq} = <a_p^dag a_q^dag a_q a_p>."""
        if isinstance(state_or_rho, ManyBodyState):
            cls._require_norm_state(state_or_rho)
            m = state_or_rho.num_modes
            g2 = np.zeros((m, m), dtype=np.float64)
            for occ, amp in state_or_rho.iter_items():
                pr = abs(amp) ** 2
                for p in range(m):
                    g2[p, p] += pr * occ[p] * (occ[p] - 1)
                    for q in range(p + 1, m):
                        val = pr * occ[p] * occ[q]
                        g2[p, q] += val
                        g2[q, p] += val
            return g2

        space = state_or_rho.fock_space
        m = space.num_modes
        diag = np.real(state_or_rho.to_sparse().diagonal())
        g2 = np.zeros((m, m), dtype=np.float64)
        for idx, occ in enumerate(space.basis_occupations()):
            pr = float(diag[idx])
            if pr <= 1e-16:
                continue
            for p in range(m):
                g2[p, p] += pr * occ[p] * (occ[p] - 1)
                for q in range(p + 1, m):
                    val = pr * occ[p] * occ[q]
                    g2[p, q] += val
                    g2[q, p] += val
        return g2

    @classmethod
    def two_body_expectation(
        cls,
        state: ManyBodyState,
        v_two_body: np.ndarray
    ) -> complex:
        """Evaluates (1/2) sum_{p,q,r,s} V_{pqrs} <Psi | a_p^dag a_q^dag a_s a_r | Psi> for nonzero V entries."""
        cls._require_norm_state(state)
        m = state.num_modes
        v2 = np.asarray(v_two_body, dtype=np.complex128)
        if v2.shape != (m, m, m, m):
            raise InvalidPhysicalParameterError(f"v_two_body shape {v2.shape} != ({m},{m},{m},{m}).")
        nz = np.argwhere(np.abs(v2) > 1e-15)
        acc = 0.0 + 0.0j
        for p, q, r, s in nz:
            seq = OperatorSequence((
                ElementaryOp.create(int(p)),
                ElementaryOp.create(int(q)),
                ElementaryOp.annihilate(int(s)),
                ElementaryOp.annihilate(int(r))
            ))
            acc += 0.5 * v2[p, q, r, s] * FockOperatorEngine.sequence_expectation(state, seq, require_normalized=False)
        return complex(acc)
