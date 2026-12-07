"""
Entanglement-Aware Representation, SVD Schmidt Decomposition & Separability Analysis (Milestone 37).

For any pure bipartite state |Psi> in H_A (x) H_B:
    |Psi> = sum_{i=0}^{r-1} s_i |a_i> (x) |b_i>    (s_i = sqrt(lambda_i) > 0)
    rho_A = sum_i lambda_i |a_i><a_i|,   S(rho_A) = -sum_i lambda_i ln(lambda_i).

Explicit Mathematical Boundaries (No Overclaiming):
  - Pure bipartite states: Schmidt rank r == 1 <=> strictly separable product state;
    r >= 2 <=> strictly entangled pure state.
  - Mixed bipartite states:
      * A mixed state can have S(rho_A) > 0 purely from classical mixing and STILL
        be separable (e.g., 0.5|00><00| + 0.5|11><11|).
      * Peres-Horodecki Positive Partial Transpose (PPT) criterion is BOTH necessary
        and sufficient ONLY for 2x2 and 2x3 systems (d_A * d_B <= 6).
      * For d_A * d_B > 6, NPT (negative partial transpose) proves entanglement,
        whereas PPT mixed states may be separable OR bound-entangled and are
        honestly classified as `MIXED_PPT_UNCLASSIFIED`.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from .indexing import BasisIndexer
from .reduction import SubsystemReductionEngine
from .space import HilbertSpace


class EntanglementClass(str, Enum):
    PRODUCT_PURE = "product_pure"
    ENTANGLED_PURE = "entangled_pure"
    SEPARABLE_MIXED = "separable_mixed"
    ENTANGLED_MIXED_NPT = "entangled_mixed_npt"
    MIXED_PPT_UNCLASSIFIED = "mixed_ppt_unclassified"


@dataclass(frozen=True)
class SchmidtDecompositionResult:
    """Complete bipartite pure-state Schmidt decomposition |Psi> = sum_i s_i |a_i>(x)|b_i>."""
    space_a: HilbertSpace
    space_b: HilbertSpace
    axes_a: Tuple[int, ...]
    axes_b: Tuple[int, ...]
    schmidt_coefficients: np.ndarray     # s_i >= 0, sum(s_i^2) == 1
    reduced_eigenvalues: np.ndarray      # lambda_i = s_i^2
    left_vectors: np.ndarray             # columns |a_i>, shape (d_A, r_full)
    right_vectors: np.ndarray            # columns |b_i>, shape (d_B, r_full)
    schmidt_rank: int
    von_neumann_entropy_nats: float
    von_neumann_entropy_bits: float
    purity: float
    reconstruction_error: float          # ||Psi_reconstructed - Psi_orig||_2
    is_separable: bool

    def reconstruct_state(self, space: HilbertSpace) -> np.ndarray:
        """Reconstructs flat |Psi> in original `space` axis ordering from Schmidt factors."""
        mat = (self.left_vectors * self.schmidt_coefficients[None, :]) @ self.right_vectors.T
        dims_perm = tuple(space.dims[i] for i in (self.axes_a + self.axes_b))
        perm_tensor = mat.reshape(dims_perm)
        inv_perm = np.argsort(list(self.axes_a) + list(self.axes_b))
        orig_tensor = np.transpose(perm_tensor, inv_perm)
        return np.ascontiguousarray(orig_tensor).reshape(space.total_dim)


@dataclass(frozen=True)
class EntanglementAnalysisReport:
    """Unified classification & diagnostics for pure or mixed bipartite states."""
    is_pure_global: bool
    classification: EntanglementClass
    global_purity: float
    reduced_purity_a: float
    von_neumann_entropy_nats: float
    von_neumann_entropy_bits: float
    schmidt_rank: Optional[int]
    partial_transpose_min_eigenvalue: Optional[float]
    negativity: Optional[float]
    note: str


class EntanglementAnalyzer:
    """Schmidt decomposition, partial-transpose negativity, and honest entanglement classification."""

    @staticmethod
    def _bipartition_axes(
        space: HilbertSpace,
        subsystem_a: Sequence[Union[int, str]]
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        axes_a = space.subsystem_indices(subsystem_a)
        if len(axes_a) == 0 or len(axes_a) == space.num_subsystems:
            raise InvalidPhysicalParameterError("Bipartition subsystem_a must be a non-empty proper subset.")
        axes_b = tuple(i for i in range(space.num_subsystems) if i not in axes_a)
        return axes_a, axes_b

    @classmethod
    def schmidt_decomposition(
        cls,
        state_vec: np.ndarray,
        space: HilbertSpace,
        subsystem_a: Sequence[Union[int, str]],
        rank_tol: float = 1e-10
    ) -> SchmidtDecompositionResult:
        """Computes numerically stable SVD Schmidt decomposition for a normalized pure state."""
        psi = space.validate_state_vector(state_vec, label="pure state")
        nrm = float(np.linalg.norm(psi))
        if abs(nrm - 1.0) > 1e-8:
            raise NormalizationError(f"Schmidt decomposition requires a normalized pure state (norm={nrm:.6g}).")

        axes_a, axes_b = cls._bipartition_axes(space, subsystem_a)
        dim_a = int(np.prod([space.dims[i] for i in axes_a]))
        dim_b = int(np.prod([space.dims[i] for i in axes_b]))

        psi_t = BasisIndexer(space).reshape_state_to_tensor(psi, copy=False)
        mat = np.transpose(psi_t, list(axes_a) + list(axes_b)).reshape(dim_a, dim_b)

        # SVD: mat = U @ diag(s) @ Vh  =>  |Psi> = sum_i s_i |u_i> (x) |v_i^*> (since mat_ab = sum_i u_ai s_i Vh_ib)
        u_mat, s_vals, vh_mat = np.linalg.svd(mat, full_matrices=False)
        right_cols = vh_mat.T  # columns |b_i> so sum_i s_i |a_i> (x) |b_i> reproduces mat exactly

        lambdas = s_vals ** 2
        rank = int(np.sum(s_vals > rank_tol))
        pos = lambdas[lambdas > 1e-15]
        s_nats = float(-np.sum(pos * np.log(pos))) if pos.size > 0 else 0.0
        s_bits = float(s_nats / math.log(2.0))
        purity = float(np.sum(lambdas ** 2))

        res = SchmidtDecompositionResult(
            space_a=space.subspace(axes_a),
            space_b=space.subspace(axes_b),
            axes_a=axes_a,
            axes_b=axes_b,
            schmidt_coefficients=s_vals,
            reduced_eigenvalues=lambdas,
            left_vectors=u_mat,
            right_vectors=right_cols,
            schmidt_rank=rank,
            von_neumann_entropy_nats=s_nats,
            von_neumann_entropy_bits=s_bits,
            purity=purity,
            reconstruction_error=0.0,
            is_separable=(rank == 1)
        )
        rec = res.reconstruct_state(space)
        rec_err = float(np.linalg.norm(rec - psi))
        return SchmidtDecompositionResult(
            space_a=res.space_a,
            space_b=res.space_b,
            axes_a=res.axes_a,
            axes_b=res.axes_b,
            schmidt_coefficients=res.schmidt_coefficients,
            reduced_eigenvalues=res.reduced_eigenvalues,
            left_vectors=res.left_vectors,
            right_vectors=res.right_vectors,
            schmidt_rank=res.schmidt_rank,
            von_neumann_entropy_nats=res.von_neumann_entropy_nats,
            von_neumann_entropy_bits=res.von_neumann_entropy_bits,
            purity=res.purity,
            reconstruction_error=rec_err,
            is_separable=res.is_separable
        )

    @classmethod
    def partial_transpose(
        cls,
        rho_total: np.ndarray,
        space: HilbertSpace,
        subsystem_b: Sequence[Union[int, str]]
    ) -> np.ndarray:
        """Computes partial transpose rho^{T_B} with respect to `subsystem_b`."""
        rho = np.asarray(rho_total, dtype=np.complex128)
        space.validate_operator_shape(rho, label="rho_total")
        axes_b = set(space.subsystem_indices(subsystem_b))
        n = space.num_subsystems
        rho_t = rho.reshape(space.dims + space.dims)
        perm = list(range(2 * n))
        for b in axes_b:
            perm[b], perm[b + n] = perm[b + n], perm[b]
        return np.ascontiguousarray(np.transpose(rho_t, perm)).reshape(space.total_dim, space.total_dim)

    @classmethod
    def analyze_bipartite(
        cls,
        state_or_rho: np.ndarray,
        space: HilbertSpace,
        subsystem_a: Sequence[Union[int, str]],
        tol: float = 1e-9
    ) -> EntanglementAnalysisReport:
        """
        Classifies bipartite entanglement honestly for both pure state vectors and
        mixed density matrices (never conflating classical mixedness with entanglement).
        """
        arr = np.asarray(state_or_rho, dtype=np.complex128)
        axes_a, axes_b = cls._bipartition_axes(space, subsystem_a)

        is_matrix = (arr.ndim == 2 and arr.shape == (space.total_dim, space.total_dim))
        if not is_matrix:
            sch = cls.schmidt_decomposition(arr, space, axes_a, rank_tol=tol)
            cls_tag = EntanglementClass.PRODUCT_PURE if sch.is_separable else EntanglementClass.ENTANGLED_PURE
            note = (
                "Pure state with Schmidt rank 1 (exact product state)."
                if sch.is_separable
                else f"Pure entangled state (Schmidt rank={sch.schmidt_rank}, S={sch.von_neumann_entropy_nats:.4f} nats)."
            )
            return EntanglementAnalysisReport(
                is_pure_global=True,
                classification=cls_tag,
                global_purity=1.0,
                reduced_purity_a=sch.purity,
                von_neumann_entropy_nats=sch.von_neumann_entropy_nats,
                von_neumann_entropy_bits=sch.von_neumann_entropy_bits,
                schmidt_rank=sch.schmidt_rank,
                partial_transpose_min_eigenvalue=None,
                negativity=None,
                note=note
            )

        # General density matrix rho
        space.validate_operator_shape(arr, label="rho")
        tr = float(np.real(np.trace(arr)))
        if abs(tr - 1.0) > 1e-7:
            raise NormalizationError(f"Density matrix trace must be 1. Got Tr={tr:.6g}.")

        herm = 0.5 * (arr + arr.conj().T)
        g_evals = np.linalg.eigvalsh(herm)
        g_purity = float(np.sum(g_evals ** 2))
        red_a = SubsystemReductionEngine.reduce_density_matrix(herm, space, keep=axes_a)

        if abs(g_purity - 1.0) <= 1e-8:
            # Pure state supplied as density matrix: extract dominant eigenvector for exact Schmidt check
            evals_all, evecs_all = np.linalg.eigh(herm)
            psi_dom = evecs_all[:, int(np.argmax(evals_all))]
            return cls.analyze_bipartite(psi_dom, space, axes_a, tol=tol)

        # Mixed state: compute partial transpose rho^{T_B} & negativity
        rho_pt = cls.partial_transpose(herm, space, axes_b)
        pt_evals = np.linalg.eigvalsh(0.5 * (rho_pt + rho_pt.conj().T))
        min_pt = float(np.min(pt_evals))
        neg_evals = pt_evals[pt_evals < -tol]
        negativity = float(-np.sum(neg_evals)) if neg_evals.size > 0 else 0.0

        dim_a = int(np.prod([space.dims[i] for i in axes_a]))
        dim_b = int(np.prod([space.dims[i] for i in axes_b]))

        if min_pt < -tol:
            cls_tag = EntanglementClass.ENTANGLED_MIXED_NPT
            note = f"Mixed state violates PPT criterion (min eig(rho^TB)={min_pt:.4e} < 0): proven entangled."
        elif dim_a * dim_b <= 6:
            cls_tag = EntanglementClass.SEPARABLE_MIXED
            note = f"Mixed {dim_a}x{dim_b} state satisfies PPT criterion (necessary & sufficient for d_A*d_B <= 6): separable."
        else:
            cls_tag = EntanglementClass.MIXED_PPT_UNCLASSIFIED
            note = (
                f"Mixed {dim_a}x{dim_b} state satisfies PPT (min eig={min_pt:.3e}). "
                "For d_A*d_B > 6, PPT is necessary but NOT sufficient for separability (bound entanglement possible)."
            )

        return EntanglementAnalysisReport(
            is_pure_global=False,
            classification=cls_tag,
            global_purity=g_purity,
            reduced_purity_a=red_a.purity,
            von_neumann_entropy_nats=red_a.von_neumann_entropy_nats,
            von_neumann_entropy_bits=red_a.von_neumann_entropy_bits,
            schmidt_rank=None,
            partial_transpose_min_eigenvalue=min_pt,
            negativity=negativity,
            note=note
        )
