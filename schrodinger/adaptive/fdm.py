"""
Non-Uniform Grid Finite Difference Method (FDM) Operators & Self-Adjoint Solver.

Mathematical foundation for unequal spacings h_- = x_i - x_{i-1}, h_+ = x_{i+1} - x_i:
  1. Second-order non-uniform first derivative (3-point Lagrange):
       psi'(x_i) ≈ -[h_+ / (h_- (h_- + h_+))] psi_{i-1}
                   + [(h_+ - h_-) / (h_- h_+)] psi_i
                   + [h_- / (h_+ (h_- + h_+))] psi_{i+1}
  2. Non-uniform 3-point second derivative (finite-volume / conservative form):
       psi''(x_i) ≈ [2 / (h_- + h_+)] * [ (psi_{i+1} - psi_i) / h_+ - (psi_i - psi_{i-1}) / h_- ]
     Notice that letting w_i = (h_- + h_+) / 2 be the dual-cell volume weight and
     M = diag(w_i), the flux operator L = M D_2 is strictly symmetric!
     Therefore H = -(hbar^2 / 2m) D_2 + V is strictly self-adjoint in the weighted
     inner product <u, v>_M = sum_i w_i u_i* v_i.
     Applying the exact similarity transform psi_tilde = M^{1/2} psi yields a strictly
     symmetric sparse Hamiltonian:
         H_sym = M^{1/2} H M^{-1/2} = -(hbar^2 / 2m) M^{-1/2} L M^{-1/2} + V
     guaranteeing strictly real eigenvalues and M-orthonormal wavefunctions.
"""

from dataclasses import dataclass
import math
import time
from typing import Callable, List, Literal, Optional, Tuple, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.exceptions import (
    BoundaryConditionError,
    EigenvalueSolverError,
    InvalidGridError,
    InvalidPhysicalParameterError
)
from schrodinger.fem.assembly import FEMPotentialLike, evaluate_potential_1d
from schrodinger.logging_config import emit_numerical_warning
from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.spectral.grid import resolve_hbar
from .grid import NonUniformGrid


class NonUniformFDMOperators:
    """Constructs unequal-spacing 1st/2nd derivative matrices and M-self-adjoint Hamiltonians."""

    @staticmethod
    def first_derivative_matrix(grid: NonUniformGrid) -> sparse.csr_matrix:
        """
        Builds 2nd-order non-uniform first derivative matrix D_1 (3-point Lagrange interior,
        3-point one-sided Lagrange at boundaries) of shape (N, N).
        Exact for all quadratic polynomials on arbitrary non-uniform grids.
        """
        x = grid.x.astype(np.float64)
        n = x.size
        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []

        # Left boundary (x0, x1, x2)
        h0, h1 = x[1] - x[0], x[2] - x[1]
        rows.extend([0, 0, 0])
        cols.extend([0, 1, 2])
        data.extend([
            -(2.0 * h0 + h1) / (h0 * (h0 + h1)),
            (h0 + h1) / (h0 * h1),
            -h0 / (h1 * (h0 + h1))
        ])

        # Interior nodes i = 1 .. n-2
        hm = x[1:-1] - x[:-2]
        hp = x[2:] - x[1:-1]
        hs = hm + hp
        idx = np.arange(1, n - 1, dtype=np.int64)
        rows.extend(idx.tolist() * 3)
        cols.extend((idx - 1).tolist() + idx.tolist() + (idx + 1).tolist())
        data.extend(
            (-hp / (hm * hs)).tolist()
            + ((hp - hm) / (hm * hp)).tolist()
            + (hm / (hp * hs)).tolist()
        )

        # Right boundary (x_{n-3}, x_{n-2}, x_{n-1})
        hm2, hm1 = x[-2] - x[-3], x[-1] - x[-2]
        rows.extend([n - 1, n - 1, n - 1])
        cols.extend([n - 3, n - 2, n - 1])
        data.extend([
            hm1 / (hm2 * (hm2 + hm1)),
            -(hm2 + hm1) / (hm2 * hm1),
            (hm2 + 2.0 * hm1) / (hm1 * (hm2 + hm1))
        ])
        return sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()

    @staticmethod
    def second_derivative_matrix(
        grid: NonUniformGrid,
        boundary_condition: Optional[BoundaryCondition] = None
    ) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
        """
        Constructs the non-uniform 3-point second derivative matrix D_2 on active DOFs
        along with the positive dual-cell weight vector `weights` and active node indices.

        For interior node i:
            (D_2 psi)_i = [2 / (h_- + h_+)] * [ (psi_{i+1} - psi_i)/h_+ - (psi_i - psi_{i-1})/h_- ].
        Returns (D_2, weights_active, active_indices).
        """
        bc = boundary_condition if boundary_condition is not None else grid.boundary_condition
        x = grid.x.astype(np.float64)
        h = np.diff(x)
        n = x.size

        if bc == BoundaryCondition.DIRICHLET:
            # Active DOFs are interior nodes 1 .. n-2; boundary values psi_0 = psi_{n-1} = 0
            m = n - 2
            if m < 1:
                raise BoundaryConditionError("Dirichlet non-uniform FDM requires at least 3 nodes.")
            hm = h[:-1]  # length m
            hp = h[1:]   # length m
            w = 0.5 * (hm + hp)
            active = np.arange(1, n - 1, dtype=np.int64)

            diag = -(1.0 / hp + 1.0 / hm) / w
            upper = (1.0 / hp[:-1]) / w[:-1] if m > 1 else np.array([], dtype=np.float64)
            lower = (1.0 / hm[1:]) / w[1:] if m > 1 else np.array([], dtype=np.float64)
            d2 = sparse.diags([lower, diag, upper], offsets=[-1, 0, 1], shape=(m, m), format="csr")
            return d2, w, active

        if bc == BoundaryCondition.NEUMANN:
            # Zero-flux natural finite-volume boundary: flux = 0 at x_min and x_max
            w = grid.dual_weights.astype(np.float64)
            active = np.arange(n, dtype=np.int64)
            diag = np.zeros(n, dtype=np.float64)
            upper = np.zeros(n - 1, dtype=np.float64)
            lower = np.zeros(n - 1, dtype=np.float64)

            # Left boundary: (psi_1 - psi_0) / (h_0 * w_0)
            diag[0] = -1.0 / (h[0] * w[0])
            upper[0] = 1.0 / (h[0] * w[0])
            # Interior
            hm, hp = h[:-1], h[1:]
            diag[1:-1] = -(1.0 / hp + 1.0 / hm) / w[1:-1]
            upper[1:] = (1.0 / hp) / w[1:-1]
            lower[:-1] = (1.0 / hm) / w[1:-1]
            # Right boundary: -(psi_{n-1} - psi_{n-2}) / (h_{n-2} * w_{n-1})
            diag[-1] = -1.0 / (h[-1] * w[-1])
            lower[-1] = 1.0 / (h[-1] * w[-1])
            d2 = sparse.diags([lower, diag, upper], offsets=[-1, 0, 1], shape=(n, n), format="csr")
            return d2, w, active

        if bc == BoundaryCondition.PERIODIC:
            # Periodic wrap: node n-1 is identified with node 0; active nodes are 0 .. n-2
            m = n - 1
            active = np.arange(m, dtype=np.int64)
            hm = np.roll(h, 1)  # h_- at node 0 is h[-1]
            hp = h              # h_+ at node 0 is h[0]
            w = 0.5 * (hm + hp)
            rows, cols, data = [], [], []
            for i in range(m):
                ip = (i + 1) % m
                im = (i - 1) % m
                rows.extend([i, i, i])
                cols.extend([im, i, ip])
                data.extend([
                    (1.0 / hm[i]) / w[i],
                    -(1.0 / hp[i] + 1.0 / hm[i]) / w[i],
                    (1.0 / hp[i]) / w[i]
                ])
            d2 = sparse.coo_matrix((data, (rows, cols)), shape=(m, m)).tocsr()
            return d2, w, active

        raise BoundaryConditionError(f"Unsupported boundary condition for NonUniformFDM: {bc}.")

    @classmethod
    def build_symmetrized_hamiltonian(
        cls,
        grid: NonUniformGrid,
        potential: FEMPotentialLike,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_condition: Optional[BoundaryCondition] = None
    ) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray]:
        """
        Builds:
          - H_raw = -(hbar^2 / 2m) D_2 + V (M-self-adjoint)
          - H_sym = M^{1/2} H_raw M^{-1/2} (strictly symmetric sparse CSR)
          - weights_active (dual cell weights M = diag(w))
          - active_indices
        """
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        kin_pre = (hb ** 2) / (2.0 * float(mass))

        d2, w, active = cls.second_derivative_matrix(grid, boundary_condition=boundary_condition)
        x_act = grid.x.astype(np.float64)[active]
        v_act = np.real(evaluate_potential_1d(potential, x_act))
        v_diag = sparse.diags(v_act, offsets=0, format="csr")

        h_raw = (-kin_pre * d2 + v_diag).tocsr()
        sqrt_w = np.sqrt(w)
        inv_sqrt_w = 1.0 / sqrt_w
        h_sym = (sparse.diags(sqrt_w, 0) @ h_raw @ sparse.diags(inv_sqrt_w, 0)).tocsr()
        # Clean sub-roundoff asymmetry
        h_sym = (0.5 * (h_sym + h_sym.T)).tocsr()
        return h_raw, h_sym, w, active


@dataclass
class NonUniformFDMResult:
    """Solution bundle for the non-uniform 1D FDM eigenvalue solver."""
    grid: NonUniformGrid
    energies: np.ndarray
    wavefunctions: np.ndarray  # Shape (k, grid.num_nodes), normalized in dual-cell L2 norm
    residuals: np.ndarray
    max_residual: float
    max_normalization_error: float
    max_orthogonality_error: float
    symmetry_error: float
    elapsed_seconds: float


class NonUniformFDMSolver:
    """Solves the 1D stationary Schrödinger equation on arbitrary non-uniform grids."""

    @staticmethod
    def solve(
        grid: NonUniformGrid,
        potential: FEMPotentialLike,
        num_eigenvalues: int = 5,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_condition: Optional[BoundaryCondition] = None,
        tolerance: float = 1e-10,
        seed: int = 42
    ) -> NonUniformFDMResult:
        bc = boundary_condition if boundary_condition is not None else grid.boundary_condition
        q_rep = grid.quality_report()
        for w_msg in q_rep.warnings:
            emit_numerical_warning(w_msg)

        t0 = time.perf_counter()
        h_raw, h_sym, w_act, active = NonUniformFDMOperators.build_symmetrized_hamiltonian(
            grid, potential, mass=mass, unit_system=unit_system, hbar=hbar, boundary_condition=bc
        )
        m = h_sym.shape[0]
        k = int(num_eigenvalues)
        if k < 1 or k > m:
            raise EigenvalueSolverError(f"Requested {k} states for non-uniform FDM with {m} active DOFs.")

        diff = h_sym - h_sym.T
        sym_err = (float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0) / max(
            float(np.max(np.abs(h_sym.data))) if h_sym.nnz > 0 else 1.0, 1.0
        )

        v_min = float(np.min(np.real(evaluate_potential_1d(potential, grid.x.astype(np.float64)[active]))))
        if m <= 250 or k >= m - 2:
            evals, y_vecs = linalg.eigh(h_sym.toarray(), subset_by_index=(0, k - 1))
        else:
            rng = np.random.default_rng(seed)
            v0 = rng.standard_normal(m)
            evals, y_vecs = eigsh(
                h_sym.tocsc(), k=k, sigma=v_min - 1.0, which="LM",
                tol=tolerance, ncv=min(m, max(2 * k + 15, 25)), v0=v0
            )
            order = np.argsort(np.real(evals))
            evals = np.real(evals[order])
            y_vecs = y_vecs[:, order]

        inv_sqrt_w = 1.0 / np.sqrt(w_act)
        full_wfs = np.zeros((k, grid.num_nodes), dtype=np.float64)
        residuals = np.zeros(k, dtype=np.float64)
        act_wfs: List[np.ndarray] = []
        max_norm_err = 0.0

        for idx in range(k):
            y = np.real(y_vecs[:, idx])
            psi_act = inv_sqrt_w * y
            nrm = math.sqrt(max(float(np.sum(w_act * (psi_act ** 2))), 1e-15))
            psi_act = psi_act / nrm
            if psi_act[int(np.argmax(np.abs(psi_act)))] < 0:
                psi_act = -psi_act
            act_wfs.append(psi_act)

            # Residual in M-weighted norm: ||H_raw psi - E psi||_M / max(|E|, 1)
            r_vec = h_raw @ psi_act - evals[idx] * psi_act
            r_norm = math.sqrt(max(float(np.sum(w_act * (r_vec ** 2))), 0.0))
            residuals[idx] = r_norm / max(abs(float(evals[idx])), 1.0)

            psi_full = np.zeros(grid.num_nodes, dtype=np.float64)
            psi_full[active] = psi_act
            if bc == BoundaryCondition.PERIODIC:
                psi_full[-1] = psi_full[0]
            full_wfs[idx] = psi_full
            max_norm_err = max(max_norm_err, abs(grid.norm(psi_full) - 1.0))

        max_ortho = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                ov = abs(float(np.sum(w_act * act_wfs[i] * act_wfs[j])))
                max_ortho = max(max_ortho, ov)

        return NonUniformFDMResult(
            grid=grid,
            energies=np.asarray(evals, dtype=np.float64),
            wavefunctions=full_wfs,
            residuals=residuals,
            max_residual=float(np.max(residuals)),
            max_normalization_error=float(max_norm_err),
            max_orthogonality_error=float(max_ortho),
            symmetry_error=float(sym_err),
            elapsed_seconds=float(time.perf_counter() - t0)
        )
