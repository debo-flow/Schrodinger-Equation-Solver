from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Tuple
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from schrodinger.solvers.degeneracy import DegeneracyAnalyzer
from .grid import MultiDimensionalGrid, Grid2D, Grid3D, GridBoundaryManager
from .potentials import MultiDimensionalPotential
from .hamiltonian import MultiDimensionalHamiltonian, Hamiltonian2D, Hamiltonian3D
from .wavefunction import MultiDimensionalWavefunction, Wavefunction2D, Wavefunction3D


@dataclass
class MultiDimensionalSolverConfig:
    """Configuration for sparse Hermitian multi-dimensional eigenvalue solving."""
    num_eigenvalues: int = 4
    accuracy_order: int = 2
    tolerance: float = 1e-8
    max_iterations: int = 5000
    degeneracy_tolerance: float = 1e-4
    hermitian_tolerance: float = 1e-9
    dense_threshold: int = 250
    shift_invert_threshold: int = 2800
    max_matrix_dimension: int = 65000
    random_seed: int = 42
    interior_only: bool = True

    def __post_init__(self) -> None:
        if self.num_eigenvalues < 1:
            raise ValueError("num_eigenvalues must be >= 1.")
        if self.accuracy_order not in (2, 4):
            raise ValueError("accuracy_order must be 2 or 4.")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be strictly positive.")
        if self.max_iterations < 50:
            raise ValueError("max_iterations must be >= 50.")


@dataclass
class MultiDimensionalSolverResult:
    """Structured output container for 1D/2D/3D eigenvalue computations."""
    dimensions: int
    grid: MultiDimensionalGrid
    potential: MultiDimensionalPotential
    hamiltonian_sparse: sparse.csr_matrix
    energies: np.ndarray
    wavefunctions: List[MultiDimensionalWavefunction]
    residuals: List[float]
    normalized_residuals: List[float]
    max_residual: float
    degeneracies: List[List[int]]
    method_used: str
    matrix_dimension: int
    solve_time_seconds: float
    converged: bool


class MultiDimensionalEigenpairValidator:
    """Validates Hermiticity, eigenpair residuals, ordering, and degeneracy detection."""

    @staticmethod
    def validate_hermitian(h_mat: sparse.spmatrix, tolerance: float = 1e-9) -> float:
        is_herm, dev = HermiticityAnalyzer(tolerance=tolerance).is_hermitian(h_mat)
        if not is_herm:
            raise ValueError(
                f"Hamiltonian failed pre-solve Hermiticity check: max |H - H^dagger| = {dev:.2e}."
            )
        return float(dev)

    @staticmethod
    def compute_residuals(
        h_mat: sparse.spmatrix,
        energies: np.ndarray,
        eigenvectors: np.ndarray
    ) -> Tuple[List[float], List[float]]:
        abs_res: List[float] = []
        norm_res: List[float] = []
        for idx in range(len(energies)):
            v = eigenvectors[:, idx]
            v_norm = float(np.linalg.norm(v))
            v_unit = v / v_norm if v_norm > 0 else v
            r = float(np.linalg.norm(h_mat.dot(v_unit) - energies[idx] * v_unit))
            abs_res.append(r)
            norm_res.append(float(r / (abs(energies[idx]) + 1.0)))
        return abs_res, norm_res


class SparseHermitianSolver:
    """
    Computes lowest k eigenpairs of large sparse Hermitian multi-dimensional
    Hamiltonians using deterministic ARPACK (`eigsh`) with Gershgorin shift-invert
    for moderate systems and memory-frugal direct Lanczos (`which='SA'`) for large
    3D systems. Refuses dense diagonalization above `dense_threshold`.
    """

    @staticmethod
    def _gershgorin_lower_bound(h_mat: sparse.csr_matrix) -> float:
        diag = np.real(h_mat.diagonal())
        abs_h = h_mat.copy()
        abs_h.data = np.abs(abs_h.data)
        row_abs_sum = np.asarray(abs_h.sum(axis=1)).ravel()
        off_diag_sum = row_abs_sum - np.abs(diag)
        return float(np.min(diag - off_diag_sum)) - 1.0

    @classmethod
    def solve(
        cls,
        h_mat: sparse.csr_matrix,
        config: MultiDimensionalSolverConfig
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        MultiDimensionalEigenpairValidator.validate_hermitian(h_mat, tolerance=config.hermitian_tolerance)
        n = h_mat.shape[0]
        if n > config.max_matrix_dimension:
            raise MemoryError(
                f"Hamiltonian dimension {n:,} exceeds max_matrix_dimension={config.max_matrix_dimension:,}."
            )

        k = config.num_eigenvalues
        if k >= n:
            raise ValueError(
                f"Requested num_eigenvalues ({k}) must be strictly less than active matrix dimension ({n})."
            )

        # Tiny grids only: dense eigh is exact and instant
        if n <= config.dense_threshold or k >= n - 2:
            if n > 1500:
                raise MemoryError(
                    f"Refusing dense diagonalization for large matrix ({n}x{n}); request fewer eigenvalues."
                )
            h_dense = h_mat.toarray()
            h_dense = 0.5 * (h_dense + np.conj(h_dense.T))
            vals, vecs = linalg.eigh(h_dense, subset_by_index=(0, k - 1))
            return np.asarray(vals, dtype=np.float64), np.asarray(vecs, dtype=np.complex128), "dense_eigh"

        rng = np.random.default_rng(config.random_seed)
        v0 = rng.standard_normal(n)
        if np.iscomplexobj(h_mat):
            v0 = v0 + 1j * rng.standard_normal(n)

        # Prefer shift-invert for medium dimensions (handles degenerate manifolds reliably & fast);
        # use pure sparse Lanczos ('SA') for large 3D matrices to avoid LU fill-in memory spikes.
        if n <= config.shift_invert_threshold:
            sigma = cls._gershgorin_lower_bound(h_mat)
            try:
                vals, vecs = eigsh(
                    h_mat, k=k, sigma=sigma, which="LM",
                    tol=config.tolerance, maxiter=config.max_iterations, v0=v0
                )
                order = np.argsort(vals)
                return np.asarray(vals[order], dtype=np.float64), np.asarray(vecs[:, order], dtype=np.complex128), "sparse_shift_invert"
            except Exception:
                pass

        vals, vecs = eigsh(
            h_mat, k=k, which="SA",
            tol=config.tolerance, maxiter=config.max_iterations, v0=v0
        )
        order = np.argsort(vals)
        return np.asarray(vals[order], dtype=np.float64), np.asarray(vecs[:, order], dtype=np.complex128), "sparse_lanczos_sa"


class MultiDimensionalEigenvalueSolver:
    """
    Solves the 1D, 2D, or 3D TISE, reconstructs normalized multidimensional
    wavefunctions, computes residuals, and detects spectral degeneracies.
    """

    def __init__(self, config: Optional[MultiDimensionalSolverConfig] = None):
        self.config = config if config is not None else MultiDimensionalSolverConfig()

    def solve_hamiltonian(
        self,
        hamiltonian: MultiDimensionalHamiltonian,
        num_eigenvalues: Optional[int] = None
    ) -> MultiDimensionalSolverResult:
        cfg = self.config
        if num_eigenvalues is not None and num_eigenvalues != cfg.num_eigenvalues:
            cfg = MultiDimensionalSolverConfig(
                num_eigenvalues=int(num_eigenvalues),
                accuracy_order=cfg.accuracy_order,
                tolerance=cfg.tolerance,
                max_iterations=cfg.max_iterations,
                degeneracy_tolerance=cfg.degeneracy_tolerance,
                hermitian_tolerance=cfg.hermitian_tolerance,
                dense_threshold=cfg.dense_threshold,
                shift_invert_threshold=cfg.shift_invert_threshold,
                max_matrix_dimension=cfg.max_matrix_dimension,
                random_seed=cfg.random_seed,
                interior_only=cfg.interior_only
            )

        t0 = time.perf_counter()
        h_sparse = hamiltonian.build_sparse(
            accuracy_order=cfg.accuracy_order,
            interior_only=cfg.interior_only
        )
        energies, raw_vecs, method = SparseHermitianSolver.solve(h_sparse, cfg)
        abs_res, norm_res = MultiDimensionalEigenpairValidator.compute_residuals(h_sparse, energies, raw_vecs)
        max_res = float(max(norm_res)) if norm_res else 0.0
        degeneracies = DegeneracyAnalyzer.find_degeneracies(energies, tolerance=cfg.degeneracy_tolerance)

        grid = hamiltonian.grid
        act_shape = grid.active_shape(interior_only=cfg.interior_only)
        wfs: List[MultiDimensionalWavefunction] = []

        for idx in range(len(energies)):
            active_arr = raw_vecs[:, idx].reshape(act_shape)
            full_arr = GridBoundaryManager.pad_to_full(active_arr, grid.axes, interior_only=cfg.interior_only)
            if grid.dimensions == 2 and isinstance(grid, Grid2D):
                wf: MultiDimensionalWavefunction = Wavefunction2D(grid=grid, psi=full_arr, energy=float(energies[idx]), normalize=True)
            elif grid.dimensions == 3 and isinstance(grid, Grid3D):
                wf = Wavefunction3D(grid=grid, psi=full_arr, energy=float(energies[idx]), normalize=True)
            else:
                wf = MultiDimensionalWavefunction(grid=grid, psi=full_arr, energy=float(energies[idx]), normalize=True)
            wfs.append(wf)

        elapsed = time.perf_counter() - t0
        res_tol = max(cfg.tolerance * 1000.0, 1e-5)

        return MultiDimensionalSolverResult(
            dimensions=grid.dimensions,
            grid=grid,
            potential=hamiltonian.potential,
            hamiltonian_sparse=h_sparse,
            energies=energies,
            wavefunctions=wfs,
            residuals=abs_res,
            normalized_residuals=norm_res,
            max_residual=max_res,
            degeneracies=degeneracies,
            method_used=method,
            matrix_dimension=int(h_sparse.shape[0]),
            solve_time_seconds=float(elapsed),
            converged=(max_res <= res_tol)
        )

    def solve(
        self,
        grid: MultiDimensionalGrid,
        potential: MultiDimensionalPotential,
        num_eigenvalues: Optional[int] = None,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> MultiDimensionalSolverResult:
        ham = MultiDimensionalHamiltonian(grid=grid, potential=potential, mass=mass, hbar=hbar)
        return self.solve_hamiltonian(ham, num_eigenvalues=num_eigenvalues)


class EigenvalueSolver2D(MultiDimensionalEigenvalueSolver):
    """2D specialization validating Grid2D and 2D potentials."""

    def solve(
        self,
        grid: Grid2D,
        potential: MultiDimensionalPotential,
        num_eigenvalues: Optional[int] = None,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> MultiDimensionalSolverResult:
        ham = Hamiltonian2D(grid=grid, potential=potential, mass=mass, hbar=hbar)
        return self.solve_hamiltonian(ham, num_eigenvalues=num_eigenvalues)


class EigenvalueSolver3D(MultiDimensionalEigenvalueSolver):
    """3D specialization validating Grid3D and 3D potentials."""

    def solve(
        self,
        grid: Grid3D,
        potential: MultiDimensionalPotential,
        num_eigenvalues: Optional[int] = None,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> MultiDimensionalSolverResult:
        ham = Hamiltonian3D(grid=grid, potential=potential, mass=mass, hbar=hbar)
        return self.solve_hamiltonian(ham, num_eigenvalues=num_eigenvalues)
