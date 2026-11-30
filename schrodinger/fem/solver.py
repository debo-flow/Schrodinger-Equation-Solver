"""
Generalized Eigenvalue Solver (H c = E S c) and continuous finite element
wavefunction reconstruction engine.

Critically preserves the non-identity SPD mass matrix S:
  - Never solves H c = E c ignoring S.
  - Enforces continuous L2 normalization c^dagger S c = 1 and S-orthogonality
    c_i^dagger S c_j = delta_{ij}.
  - Supports arbitrary-point evaluation inside elements, expectation values,
    nodal analysis, and complex-valued wavefunctions.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Literal, Optional
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.exceptions import (
    EigenvalueSolverError,
    InvalidPhysicalParameterError,
    NormalizationError
)
from schrodinger.logging_config import emit_numerical_warning, get_logger
from .mesh import FEMMesh1D
from .basis import LagrangeBasis, get_lagrange_basis
from .quadrature import FEMQuadratureEngine
from .assembly import FEMBoundaryConditionManager, FEMHamiltonian


_logger = get_logger("fem.solver")
FEMSolverMethod = Literal["auto", "sparse_shift_invert", "dense"]


@dataclass
class FEMWavefunction:
    """
    Continuous piecewise-polynomial FEM wavefunction psi_h(x) = sum_i c_i phi_i(x).
    Supports real or complex coefficients, arbitrary-point interpolation, mass-matrix
    normalization, expectation values, overlaps, and nodal counting.
    """
    mesh: FEMMesh1D
    basis: LagrangeBasis
    coefficients: np.ndarray  # Full-mesh DOF coefficients (length == mesh.num_nodes)
    mass_matrix_full: sparse.csr_matrix
    energy: float
    state_index: int
    mass: float = 1.0
    hbar: float = 1.0
    residual: float = 0.0

    @property
    def x(self) -> np.ndarray:
        """Global DOF coordinates."""
        return self.mesh.node_coordinates

    @property
    def psi(self) -> np.ndarray:
        """Nodal values psi_h(x_i) (exact DOF coefficients by Lagrange Kronecker property)."""
        return self.coefficients

    @property
    def probability_density(self) -> np.ndarray:
        return np.abs(self.coefficients) ** 2

    @property
    def norm(self) -> float:
        """Exact continuous L2 norm via mass matrix: sqrt(c^dagger S c)."""
        c = self.coefficients
        val = float(np.real(np.vdot(c, self.mass_matrix_full @ c)))
        return float(math.sqrt(max(0.0, val)))

    def quadrature_norm(self, order: Optional[int] = None) -> float:
        """Independent element-wise Gauss-Legendre verification of sqrt(integral |psi(x)|^2 dx)."""
        q_ord = order if order is not None else max(self.basis.order + 2, 4)
        val = float(np.real(FEMQuadratureEngine.integrate_mesh(
            lambda x_pts: np.abs(self.evaluate(x_pts)) ** 2, self.mesh, order=q_ord
        )))
        return float(math.sqrt(max(0.0, val)))

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Evaluates the continuous reconstructed wavefunction psi_h(x) at arbitrary x in [x_min, x_max]."""
        pts = np.asarray(points, dtype=np.float64)
        orig_shape = pts.shape
        flat = pts.ravel()
        e_idx = self.mesh.locate_elements(flat)
        verts = self.mesh.vertices.astype(np.float64)
        x_a = verts[e_idx]
        x_b = verts[e_idx + 1]
        xi = self.basis.map_to_reference(flat, x_a, x_b)
        phi = self.basis.evaluate(xi)  # (M, n_loc)
        local_dofs = self.mesh.connectivity.table[e_idx]  # (M, n_loc)
        local_c = self.coefficients[local_dofs]  # (M, n_loc)
        out = np.sum(phi * local_c, axis=1)
        return out.reshape(orig_shape)

    def evaluate_derivative(self, points: np.ndarray) -> np.ndarray:
        """Evaluates the piecewise derivative d(psi_h)/dx at arbitrary points in [x_min, x_max]."""
        pts = np.asarray(points, dtype=np.float64)
        orig_shape = pts.shape
        flat = pts.ravel()
        e_idx = self.mesh.locate_elements(flat)
        verts = self.mesh.vertices.astype(np.float64)
        x_a = verts[e_idx]
        x_b = verts[e_idx + 1]
        xi = self.basis.map_to_reference(flat, x_a, x_b)
        dphi_dxi = self.basis.evaluate_derivative(xi)
        inv_j = 2.0 / (x_b - x_a)
        local_dofs = self.mesh.connectivity.table[e_idx]
        local_c = self.coefficients[local_dofs]
        out = inv_j * np.sum(dphi_dxi * local_c, axis=1)
        return out.reshape(orig_shape)

    def overlap(self, other: "FEMWavefunction") -> complex:
        """Exact L2 inner product <self | other> = c_self^dagger S c_other."""
        if other.mesh.num_nodes != self.mesh.num_nodes:
            raise InvalidPhysicalParameterError("Cannot compute mass-matrix overlap between incompatible meshes.")
        return complex(np.vdot(self.coefficients, self.mass_matrix_full @ other.coefficients))

    def expectation_x(self, quadrature_order: int = 5) -> float:
        val = FEMQuadratureEngine.integrate_mesh(
            lambda x_pts: x_pts * (np.abs(self.evaluate(x_pts)) ** 2), self.mesh, order=quadrature_order
        )
        return float(np.real(val))

    def expectation_x2(self, quadrature_order: int = 6) -> float:
        val = FEMQuadratureEngine.integrate_mesh(
            lambda x_pts: (x_pts ** 2) * (np.abs(self.evaluate(x_pts)) ** 2), self.mesh, order=quadrature_order
        )
        return float(np.real(val))

    def expectation_p(self, quadrature_order: int = 5) -> float:
        val = FEMQuadratureEngine.integrate_mesh(
            lambda x_pts: np.conj(self.evaluate(x_pts)) * (-1j * self.hbar * self.evaluate_derivative(x_pts)),
            self.mesh,
            order=quadrature_order
        )
        return float(np.real(val))

    def expectation_kinetic(self, kinetic_matrix_full: sparse.csr_matrix) -> float:
        """Exact weak-form kinetic expectation <psi | T | psi> = c^dagger K c."""
        c = self.coefficients
        return float(np.real(np.vdot(c, kinetic_matrix_full @ c)))

    def delta_x(self) -> float:
        ex = self.expectation_x()
        ex2 = self.expectation_x2()
        return float(math.sqrt(max(0.0, ex2 - ex * ex)))

    def count_interior_nodes(self, samples_per_element: int = 8) -> int:
        """Counts sign-change zeros of real-valued eigenfunctions strictly inside the domain."""
        if np.iscomplexobj(self.coefficients) and np.max(np.abs(self.coefficients.imag)) > 1e-8:
            return 0
        dense_x = np.linspace(self.mesh.x_min, self.mesh.x_max, max(20, self.mesh.num_elements * samples_per_element + 1))
        vals = np.real(self.evaluate(dense_x))[1:-1]
        peak = float(np.max(np.abs(vals)))
        if peak <= 1e-12:
            return 0
        significant = vals[np.abs(vals) > 1e-6 * peak]
        if significant.size < 2:
            return 0
        return int(np.sum(np.sign(significant[:-1]) * np.sign(significant[1:]) < 0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_index": self.state_index,
            "energy": self.energy,
            "norm": self.norm,
            "residual": self.residual,
            "expectation_x": self.expectation_x(),
            "delta_x": self.delta_x(),
            "interior_nodes": self.count_interior_nodes()
        }


@dataclass
class FEMSolverConfig:
    """Configuration for FEMGeneralizedEigenvalueSolver."""
    num_eigenvalues: int = 5
    method: FEMSolverMethod = "auto"
    tolerance: float = 1e-10
    max_iterations: int = 3000
    dense_threshold: int = 220
    shift: Optional[float] = None
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.num_eigenvalues, (int, np.integer)) or int(self.num_eigenvalues) < 1:
            raise InvalidPhysicalParameterError(f"num_eigenvalues must be >= 1. Received: {self.num_eigenvalues}.")
        if self.tolerance <= 0.0 or not math.isfinite(self.tolerance):
            raise InvalidPhysicalParameterError(f"tolerance must be finite and > 0. Received: {self.tolerance}.")
        if self.max_iterations < 10:
            raise InvalidPhysicalParameterError(f"max_iterations must be >= 10. Received: {self.max_iterations}.")


@dataclass
class FEMEigenvalueResult:
    """Verified FEM generalized eigenvalue solution bundle."""
    energies: np.ndarray
    wavefunctions: List[FEMWavefunction]
    residuals: np.ndarray
    max_residual: float
    max_normalization_error: float
    max_orthogonality_error: float
    hermiticity_error: float
    mass_symmetry_error: float
    method_used: str
    elapsed_seconds: float
    num_elements: int
    num_dofs: int
    num_free_dofs: int
    basis_order: int
    warnings: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "energies": [float(e) for e in self.energies],
            "residuals": [float(r) for r in self.residuals],
            "max_residual": self.max_residual,
            "max_normalization_error": self.max_normalization_error,
            "max_orthogonality_error": self.max_orthogonality_error,
            "hermiticity_error": self.hermiticity_error,
            "mass_symmetry_error": self.mass_symmetry_error,
            "method_used": self.method_used,
            "elapsed_seconds": self.elapsed_seconds,
            "num_elements": self.num_elements,
            "num_dofs": self.num_dofs,
            "num_free_dofs": self.num_free_dofs,
            "basis_order": self.basis_order,
            "warnings": list(self.warnings)
        }


class FEMGeneralizedEigenvalueSolver:
    """
    Solves the sparse generalized Hermitian eigenvalue problem:
        H_free c = E S_free c
    using shift-invert ARPACK (`scipy.sparse.linalg.eigsh` with `M=S_free`) for large
    sparse systems and exact LAPACK `scipy.linalg.eigh(H, S)` for small systems.
    """

    def __init__(self, config: Optional[FEMSolverConfig] = None):
        self.config = config if config is not None else FEMSolverConfig()

    @staticmethod
    def _standardize_phase(vec: np.ndarray) -> np.ndarray:
        idx = int(np.argmax(np.abs(vec)))
        val = vec[idx]
        if abs(val) > 1e-15:
            vec = vec * np.conj(val / abs(val))
        if np.iscomplexobj(vec) and float(np.max(np.abs(vec.imag))) < 1e-11 * max(1.0, float(np.max(np.abs(vec)))):
            return vec.real.astype(np.float64)
        return vec

    def _solve_dense(self, h_mat: sparse.csr_matrix, s_mat: sparse.csr_matrix, k: int) -> tuple:
        h_dense = h_mat.toarray()
        s_dense = s_mat.toarray()
        evals, evecs = linalg.eigh(h_dense, s_dense, subset_by_index=(0, k - 1))
        return np.asarray(evals, dtype=np.float64), [evecs[:, i] for i in range(k)]

    def _solve_sparse_shift_invert(
        self,
        h_mat: sparse.csr_matrix,
        s_mat: sparse.csr_matrix,
        k: int,
        sigma: float
    ) -> tuple:
        n_free = h_mat.shape[0]
        if k >= n_free - 1:
            raise EigenvalueSolverError(
                f"sparse_shift_invert requires num_eigenvalues ({k}) < num_free_dofs - 1 ({n_free - 1})."
            )
        rng = np.random.default_rng(self.config.seed)
        v0 = rng.standard_normal(n_free)
        ncv = min(n_free, max(2 * k + 15, 25))
        evals, evecs = eigsh(
            h_mat.tocsc(),
            k=k,
            M=s_mat.tocsc(),
            sigma=sigma,
            which="LM",
            tol=self.config.tolerance,
            maxiter=self.config.max_iterations,
            ncv=ncv,
            v0=v0
        )
        order = np.argsort(np.real(evals))
        evals = np.asarray(np.real(evals[order]), dtype=np.float64)
        return evals, [evecs[:, idx] for idx in order]

    def solve(self, hamiltonian: FEMHamiltonian) -> FEMEigenvalueResult:
        """Solves H c = E S c, reconstructs FEMWavefunctions, and verifies residuals/S-orthonormality."""
        herm_err = hamiltonian.hermiticity_error()
        mass_sym_err = hamiltonian.mass_symmetry_error()
        if herm_err > 1e-9:
            raise EigenvalueSolverError(
                f"FEMGeneralizedEigenvalueSolver requires a Hermitian Hamiltonian (hermiticity_error={herm_err:.2e})."
            )

        n_free = hamiltonian.num_free_dofs
        k = int(self.config.num_eigenvalues)
        if k > n_free:
            raise EigenvalueSolverError(
                f"Requested {k} eigenvalues, exceeding free FEM DOFs ({n_free})."
            )

        t0 = time.perf_counter()
        warns: List[str] = []
        method = self.config.method
        if method == "auto":
            method = "dense" if (n_free <= self.config.dense_threshold or k >= n_free - 2) else "sparse_shift_invert"

        sigma = (
            float(self.config.shift)
            if self.config.shift is not None
            else hamiltonian.potential_min_estimate() - 1.0
        )
        _logger.info(
            "Solving FEM generalized eigenproblem (E=%d, order=P%d, free_dofs=%d, k=%d, method=%s).",
            hamiltonian.mesh.num_elements, hamiltonian.mesh.order, n_free, k, method
        )

        try:
            if method == "dense":
                evals, raw_free = self._solve_dense(hamiltonian.H, hamiltonian.S, k)
            elif method == "sparse_shift_invert":
                try:
                    evals, raw_free = self._solve_sparse_shift_invert(hamiltonian.H, hamiltonian.S, k, sigma)
                except Exception as exc:
                    if n_free <= 800:
                        warns.append(f"Sparse shift-invert fell back to dense eigh ({exc}).")
                        method = "dense"
                        evals, raw_free = self._solve_dense(hamiltonian.H, hamiltonian.S, k)
                    else:
                        raise
            else:
                raise InvalidPhysicalParameterError(f"Unsupported FEM solver method: '{method}'.")
        except EigenvalueSolverError:
            raise
        except Exception as exc:
            raise EigenvalueSolverError(f"FEM generalized eigenvalue solver '{method}' failed: {exc}") from exc

        # Enforce S-normalization c^dagger S c = 1, expand to full DOFs, and validate generalized residuals
        basis = get_lagrange_basis(hamiltonian.mesh.order)
        wavefunctions: List[FEMWavefunction] = []
        residuals = np.zeros(k, dtype=np.float64)
        max_norm_err = 0.0
        free_normalized: List[np.ndarray] = []

        for idx in range(k):
            c_f = np.asarray(raw_free[idx])
            s_cf = hamiltonian.S @ c_f
            s_norm_sq = float(np.real(np.vdot(c_f, s_cf)))
            if s_norm_sq <= 1e-15:
                raise NormalizationError(f"FEM eigenvector {idx} has non-positive mass-matrix norm ({s_norm_sq:.2e}).")
            c_f = self._standardize_phase(c_f / math.sqrt(s_norm_sq))
            free_normalized.append(c_f)

            # Generalized eigenpair residual: ||H c - E S c||_2 / (||S c||_2 * max(|E|, 1))
            sc_norm = max(float(np.linalg.norm(hamiltonian.S @ c_f)), 1e-15)
            res_vec = hamiltonian.H @ c_f - evals[idx] * (hamiltonian.S @ c_f)
            rel_res = float(np.linalg.norm(res_vec) / (sc_norm * max(abs(float(evals[idx])), 1.0)))
            residuals[idx] = rel_res

            c_full = FEMBoundaryConditionManager.expand_vector(c_f, hamiltonian.constraints)
            wf = FEMWavefunction(
                mesh=hamiltonian.mesh,
                basis=basis,
                coefficients=c_full,
                mass_matrix_full=hamiltonian.S_full,
                energy=float(evals[idx]),
                state_index=idx,
                mass=hamiltonian.mass,
                hbar=hamiltonian.hbar,
                residual=rel_res
            )
            norm_err = abs(wf.norm - 1.0)
            if norm_err > 1e-5:
                raise NormalizationError(f"Reconstructed FEM wavefunction {idx} norm error too high: {norm_err:.2e}.")
            max_norm_err = max(max_norm_err, norm_err)
            wavefunctions.append(wf)

        # S-orthogonality check: |c_i^dagger S c_j|
        max_ortho_err = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                ov = abs(complex(np.vdot(free_normalized[i], hamiltonian.S @ free_normalized[j])))
                max_ortho_err = max(max_ortho_err, ov)

        max_res = float(np.max(residuals))
        if max_res > max(1e-5, 1e3 * self.config.tolerance):
            msg = f"Elevated FEM generalized eigenpair residual ({max_res:.2e})."
            warns.append(msg)
            emit_numerical_warning(msg)

        elapsed = time.perf_counter() - t0
        return FEMEigenvalueResult(
            energies=evals,
            wavefunctions=wavefunctions,
            residuals=residuals,
            max_residual=max_res,
            max_normalization_error=float(max_norm_err),
            max_orthogonality_error=float(max_ortho_err),
            hermiticity_error=float(herm_err),
            mass_symmetry_error=float(mass_sym_err),
            method_used=method,
            elapsed_seconds=float(elapsed),
            num_elements=hamiltonian.mesh.num_elements,
            num_dofs=hamiltonian.mesh.num_nodes,
            num_free_dofs=n_free,
            basis_order=hamiltonian.mesh.order,
            warnings=warns
        )
