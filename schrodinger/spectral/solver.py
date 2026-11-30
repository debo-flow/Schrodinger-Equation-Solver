"""
Spectral eigenvalue solver integrating matrix-free Fourier pseudospectral methods
(kinetic-preconditioned LOBPCG and Lanczos eigsh) and Fourier-Galerkin projection.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Literal, Optional
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, eigsh, lobpcg

from schrodinger.exceptions import (
    EigenvalueSolverError,
    InvalidPhysicalParameterError,
    NormalizationError
)
from schrodinger.logging_config import emit_numerical_warning, get_logger
from .grid import FourierGrid
from .fft_engine import FourierTransformEngine
from .differentiation import SpectralDifferentiationEngine
from .operators import SpectralHamiltonian


_logger = get_logger("spectral.solver")
SpectralSolverMethod = Literal["auto", "matrix_free_eigsh", "lobpcg", "galerkin"]


@dataclass
class SpectralWavefunction:
    """Normalized periodic eigenfunction with real-space and momentum-space representations."""
    grid: FourierGrid
    psi: np.ndarray
    energy: float
    state_index: int
    unit_system: Literal["dimensionless", "si"] = "dimensionless"
    hbar: float = 1.0
    mass: float = 1.0
    residual: float = 0.0

    @property
    def x(self) -> np.ndarray:
        return self.grid.x

    @property
    def probability_density(self) -> np.ndarray:
        return np.abs(self.psi) ** 2

    @property
    def norm(self) -> float:
        return self.grid.norm(self.psi)

    def momentum_representation(self, shifted: bool = True) -> tuple:
        return FourierTransformEngine.to_momentum_space(
            self.psi, self.grid, unit_system=self.unit_system, hbar=self.hbar, shifted=shifted
        )

    def fourier_coefficients(self) -> np.ndarray:
        return FourierTransformEngine.fourier_coefficients(self.psi, self.grid)

    @property
    def expectation_x(self) -> float:
        return float(self.grid.integrate(self.grid.x * self.probability_density))

    @property
    def expectation_p(self) -> float:
        dpsi = SpectralDifferentiationEngine.first_derivative(self.psi, self.grid)
        val = self.grid.inner_product(self.psi, -1j * self.hbar * dpsi)
        return float(val.real)

    @property
    def delta_p(self) -> float:
        p_mean = self.expectation_p
        d2psi = SpectralDifferentiationEngine.second_derivative(self.psi, self.grid)
        p2_mean = float(self.grid.inner_product(self.psi, -(self.hbar ** 2) * d2psi).real)
        return float(math.sqrt(max(0.0, p2_mean - p_mean * p_mean)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_index": self.state_index,
            "energy": self.energy,
            "norm": self.norm,
            "residual": self.residual,
            "expectation_x": self.expectation_x,
            "expectation_p": self.expectation_p,
            "delta_p": self.delta_p
        }


@dataclass
class SpectralSolverConfig:
    """Configuration for SpectralEigenvalueSolver."""
    num_eigenvalues: int = 5
    method: SpectralSolverMethod = "auto"
    tolerance: float = 1e-10
    max_iterations: int = 2000
    galerkin_modes: Optional[int] = None
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.num_eigenvalues, (int, np.integer)) or int(self.num_eigenvalues) < 1:
            raise InvalidPhysicalParameterError(
                f"num_eigenvalues must be an integer >= 1. Received: {self.num_eigenvalues}."
            )
        if self.tolerance <= 0.0 or not math.isfinite(self.tolerance):
            raise InvalidPhysicalParameterError(f"tolerance must be finite and > 0. Received: {self.tolerance}.")
        if self.max_iterations < 10:
            raise InvalidPhysicalParameterError(f"max_iterations must be >= 10. Received: {self.max_iterations}.")


@dataclass
class SpectralEigenvalueResult:
    """Verified spectral eigenvalue and eigenfunction solution bundle."""
    energies: np.ndarray
    wavefunctions: List[SpectralWavefunction]
    residuals: np.ndarray
    max_residual: float
    max_normalization_error: float
    max_orthogonality_error: float
    hermiticity_error: float
    method_used: str
    elapsed_seconds: float
    grid_points: int
    warnings: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "energies": [float(e) for e in self.energies],
            "residuals": [float(r) for r in self.residuals],
            "max_residual": self.max_residual,
            "max_normalization_error": self.max_normalization_error,
            "max_orthogonality_error": self.max_orthogonality_error,
            "hermiticity_error": self.hermiticity_error,
            "method_used": self.method_used,
            "elapsed_seconds": self.elapsed_seconds,
            "grid_points": self.grid_points,
            "warnings": list(self.warnings)
        }


class SpectralEigenvalueSolver:
    """
    Solves the periodic stationary Schrödinger equation H psi = E psi using:
      - `lobpcg`: Matrix-free LOBPCG with exact Fourier kinetic preconditioner
                  M^{-1}(k) = (T(k) + shift)^{-1} (O(N log N) per iteration).
      - `matrix_free_eigsh`: Matrix-free SciPy ARPACK Lanczos (`eigsh(which='SA')`).
      - `galerkin`: Fourier-Galerkin Hermitian projection in plane-wave basis.
      - `auto`: Uses `galerkin` for tiny grids (N <= max(32, 3k+4)) and matrix-free
                kinetic-preconditioned `lobpcg` (with `matrix_free_eigsh` fallback)
                for larger grids so dense matrices are never built unnecessarily.
    """

    def __init__(self, config: Optional[SpectralSolverConfig] = None):
        self.config = config if config is not None else SpectralSolverConfig()

    @staticmethod
    def _build_kinetic_preconditioner(hamiltonian: SpectralHamiltonian) -> LinearOperator:
        """Positive-definite diagonal kinetic preconditioner in Fourier space."""
        grid = hamiltonian.grid
        t_k = hamiltonian.kinetic.eigenvalues_k.astype(np.float64)
        v_min = float(np.min(np.real(hamiltonian.potential_values)))
        v_max = float(np.max(np.real(hamiltonian.potential_values)))
        shift = max(1.0, abs(v_min) + 0.5 * (v_max - v_min) + 1.0)
        inv_diag = 1.0 / (t_k + shift)

        def _apply(x: np.ndarray) -> np.ndarray:
            arr = np.asarray(x, dtype=grid.real_dtype)
            axis = 0 if arr.ndim == 2 else -1
            hat = FourierTransformEngine.forward(arr, grid, axis=axis)
            shape = [1] * arr.ndim
            shape[axis] = grid.points
            out = FourierTransformEngine.inverse(hat * inv_diag.reshape(shape), grid, axis=axis)
            return out.real.astype(grid.real_dtype, copy=False)

        n = grid.points
        return LinearOperator((n, n), matvec=_apply, matmat=_apply, dtype=grid.real_dtype)

    @staticmethod
    def _standardize_phase(psi: np.ndarray) -> np.ndarray:
        """Aligns global phase so the maximum-magnitude component is real and positive."""
        idx = int(np.argmax(np.abs(psi)))
        val = psi[idx]
        if abs(val) > 1e-15:
            phase = val / abs(val)
            psi = psi * np.conj(phase)
        if np.iscomplexobj(psi) and float(np.max(np.abs(psi.imag))) < 1e-11 * max(1.0, float(np.max(np.abs(psi)))):
            return psi.real.astype(np.float64)
        return psi

    def _solve_galerkin(self, hamiltonian: SpectralHamiltonian, k: int) -> tuple:
        grid = hamiltonian.grid
        h_mat, selected = hamiltonian.build_galerkin_matrix(num_modes=self.config.galerkin_modes)
        m_count = h_mat.shape[0]
        if k > m_count:
            raise EigenvalueSolverError(
                f"Requested {k} eigenvalues but Fourier-Galerkin subspace has only {m_count} modes."
            )
        evals, evecs_k = linalg.eigh(h_mat, subset_by_index=(0, k - 1))
        states: List[np.ndarray] = []
        n = grid.points
        scale = n / math.sqrt(grid.length)
        for j in range(k):
            full_c = np.zeros(n, dtype=np.complex128)
            full_c[selected] = evecs_k[:, j]
            psi_x = scale * np.fft.ifft(full_c)
            states.append(psi_x)
        return np.asarray(evals, dtype=np.float64), states

    def _solve_matrix_free_eigsh(self, hamiltonian: SpectralHamiltonian, k: int) -> tuple:
        n = hamiltonian.grid.points
        if k >= n - 1:
            raise EigenvalueSolverError(
                f"matrix_free_eigsh requires num_eigenvalues ({k}) < grid.points - 1 ({n - 1})."
            )
        h_op = hamiltonian.as_linear_operator(real_valued=True)
        rng = np.random.default_rng(self.config.seed)
        v0 = rng.standard_normal(n).astype(hamiltonian.grid.real_dtype)
        ncv = min(n, max(2 * k + 15, 25))
        evals, vecs = eigsh(
            h_op,
            k=k,
            which="SA",
            tol=self.config.tolerance,
            maxiter=max(self.config.max_iterations, 10 * n),
            ncv=ncv,
            v0=v0
        )
        order = np.argsort(evals)
        evals = np.asarray(evals[order], dtype=np.float64)
        states = [vecs[:, idx] for idx in order]
        return evals, states

    def _solve_lobpcg(self, hamiltonian: SpectralHamiltonian, k: int) -> tuple:
        grid = hamiltonian.grid
        n = grid.points
        if n <= 3 * k + 4:
            raise EigenvalueSolverError(
                f"lobpcg requires grid.points ({n}) > 3 * num_eigenvalues + 4 ({3 * k + 4})."
            )
        h_op = hamiltonian.as_linear_operator(real_valued=True)
        m_op = self._build_kinetic_preconditioner(hamiltonian)

        # Deterministic smooth low-frequency initial subspace (sin/cos plane waves + tiny jitter)
        rng = np.random.default_rng(self.config.seed)
        x0 = np.zeros((n, k), dtype=grid.real_dtype)
        theta = 2.0 * np.pi * (grid.x - grid.x_min) / grid.length
        for j in range(k):
            if j == 0:
                col = np.ones(n, dtype=np.float64)
            elif j % 2 == 1:
                col = np.cos(((j + 1) // 2) * theta)
            else:
                col = np.sin((j // 2) * theta)
            col = col + 1e-3 * rng.standard_normal(n)
            x0[:, j] = col.astype(grid.real_dtype)
        # Orthonormalize initial subspace
        q, _ = np.linalg.qr(x0)
        x0 = q[:, :k].astype(grid.real_dtype)

        evals, vecs = lobpcg(
            h_op,
            x0,
            M=m_op,
            tol=self.config.tolerance,
            maxiter=min(self.config.max_iterations, 500),
            largest=False
        )
        order = np.argsort(evals)
        evals = np.asarray(evals[order], dtype=np.float64)
        states = [vecs[:, idx] for idx in order]
        return evals, states

    def solve(self, hamiltonian: SpectralHamiltonian) -> SpectralEigenvalueResult:
        """Computes lowest eigenstates, reconstructs wavefunctions, and verifies residuals."""
        if not hamiltonian.is_hermitian:
            raise EigenvalueSolverError(
                "SpectralEigenvalueSolver requires a Hermitian Hamiltonian (real-valued potential)."
            )

        grid = hamiltonian.grid
        k = int(self.config.num_eigenvalues)
        if k > grid.points:
            raise EigenvalueSolverError(
                f"Requested {k} eigenvalues, exceeding FourierGrid size ({grid.points})."
            )

        t0 = time.perf_counter()
        warns: List[str] = []
        method = self.config.method
        if method == "auto":
            if self.config.galerkin_modes is not None or grid.points <= max(32, 3 * k + 4):
                method = "galerkin"
            else:
                method = "lobpcg"

        _logger.info("Solving spectral eigenproblem (N=%d, k=%d, method=%s).", grid.points, k, method)

        try:
            if method == "galerkin":
                evals, raw_states = self._solve_galerkin(hamiltonian, k)
            elif method == "matrix_free_eigsh":
                evals, raw_states = self._solve_matrix_free_eigsh(hamiltonian, k)
            elif method == "lobpcg":
                try:
                    evals, raw_states = self._solve_lobpcg(hamiltonian, k)
                except Exception as exc:
                    warns.append(f"LOBPCG fell back to matrix_free_eigsh ({exc}).")
                    method = "matrix_free_eigsh"
                    evals, raw_states = self._solve_matrix_free_eigsh(hamiltonian, k)
            else:
                raise InvalidPhysicalParameterError(f"Unsupported spectral solver method '{method}'.")
        except EigenvalueSolverError:
            raise
        except Exception as exc:
            raise EigenvalueSolverError(f"Spectral eigenvalue solver '{method}' failed: {exc}") from exc

        # Reconstruct normalized periodic wavefunctions and compute eigenpair residuals
        wavefunctions: List[SpectralWavefunction] = []
        residuals = np.zeros(k, dtype=np.float64)
        max_norm_err = 0.0

        for idx in range(k):
            psi = self._standardize_phase(grid.normalize(raw_states[idx]))
            nrm = grid.norm(psi)
            norm_err = abs(nrm - 1.0)
            if norm_err > 1e-4:
                raise NormalizationError(f"Eigenfunction {idx} normalization error too large: {norm_err:.2e}.")
            max_norm_err = max(max_norm_err, norm_err)

            h_psi = hamiltonian.apply(psi)
            res_vec = h_psi - evals[idx] * psi
            rel_res = grid.norm(res_vec) / max(abs(float(evals[idx])), 1.0)
            residuals[idx] = float(rel_res)

            wavefunctions.append(
                SpectralWavefunction(
                    grid=grid,
                    psi=psi,
                    energy=float(evals[idx]),
                    state_index=idx,
                    unit_system=hamiltonian.unit_system,
                    hbar=hamiltonian.hbar,
                    mass=hamiltonian.mass,
                    residual=float(rel_res)
                )
            )

        # Mutual orthogonality check
        max_ortho_err = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                ov = abs(grid.inner_product(wavefunctions[i].psi, wavefunctions[j].psi))
                max_ortho_err = max(max_ortho_err, ov)

        herm_err = hamiltonian.check_hermiticity(num_probes=6, seed=self.config.seed)
        max_res = float(np.max(residuals))
        if max_res > max(1e-5, 1e3 * self.config.tolerance):
            msg = f"Elevated spectral eigenpair residual ({max_res:.2e}); consider refining grid or increasing max_iterations."
            warns.append(msg)
            emit_numerical_warning(msg)

        elapsed = time.perf_counter() - t0
        return SpectralEigenvalueResult(
            energies=evals,
            wavefunctions=wavefunctions,
            residuals=residuals,
            max_residual=max_res,
            max_normalization_error=float(max_norm_err),
            max_orthogonality_error=float(max_ortho_err),
            hermiticity_error=float(herm_err),
            method_used=method,
            elapsed_seconds=float(elapsed),
            grid_points=grid.points,
            warnings=warns
        )
