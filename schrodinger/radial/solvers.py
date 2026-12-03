"""
Radial Eigenvalue Solvers integrating FDM (uniform & non-uniform), FEM (P1 & P2),
and Adaptive Mesh Refinement (Milestone 28) for the reduced radial Schrödinger equation:
    [-hbar^2 / (2m) d^2/dr^2 + hbar^2 l(l+1)/(2m r^2) + V(r)] u_{n_r, l}(r) = E_{n_r, l} u_{n_r, l}(r).
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Literal, Optional, Sequence
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import eigsh

from schrodinger.adaptive.indicators import ErrorIndicatorKind
from schrodinger.adaptive.refinement import MarkingConfig, RefinementStrategy
from schrodinger.adaptive.solver import AdaptiveEigenvalueSolver, AdaptiveSolverConfig
from schrodinger.exceptions import (
    EigenvalueSolverError,
    InvalidPhysicalParameterError,
    NormalizationError
)
from schrodinger.fem.solver import FEMEigenvalueResult
from schrodinger.logging_config import emit_numerical_warning, get_logger
from schrodinger.spectral.grid import resolve_hbar
from .grid import RadialGrid
from .angular import AngularMomentumState, CentrifugalPotential
from .potentials import RadialPotential
from .hamiltonian import (
    RadialBoundaryConfig,
    RadialHamiltonian,
    RadialPotentialLike,
    RadialWavefunction,
    evaluate_radial_potential
)


_logger = get_logger("radial.solvers")
RadialDiscretization = Literal["fem", "fdm", "adaptive_fem", "adaptive_fdm"]


@dataclass
class RadialSolverConfig:
    """Configuration for radial FDM, FEM, and Adaptive eigenvalue solvers."""
    num_eigenvalues: int = 5
    discretization: RadialDiscretization = "fem"
    fem_order: Literal[1, 2] = 2
    solver_mode: Literal["auto", "sparse_shift_invert", "dense"] = "auto"
    tolerance: float = 1e-10
    max_iterations: int = 3000
    dense_threshold: int = 240
    shift: Optional[float] = None
    seed: int = 42
    quadrature_order: Optional[int] = None
    # Adaptive radial AMR parameters (used when discretization is adaptive_fem / adaptive_fdm)
    adaptive_tolerance: float = 1e-5
    adaptive_max_iterations: int = 8
    adaptive_max_cells: int = 300

    def __post_init__(self) -> None:
        if not isinstance(self.num_eigenvalues, (int, np.integer)) or int(self.num_eigenvalues) < 1:
            raise InvalidPhysicalParameterError("num_eigenvalues must be an integer >= 1.")
        if self.discretization not in ("fem", "fdm", "adaptive_fem", "adaptive_fdm"):
            raise InvalidPhysicalParameterError(f"Unsupported radial discretization: '{self.discretization}'.")
        if self.fem_order not in (1, 2):
            raise InvalidPhysicalParameterError("fem_order must be 1 (P1) or 2 (P2).")
        if self.tolerance <= 0.0 or not math.isfinite(self.tolerance):
            raise InvalidPhysicalParameterError("tolerance must be finite and > 0.")


@dataclass
class RadialEigenvalueResult:
    """Verified radial eigenproblem solution bundle for a single angular momentum channel l."""
    l: int
    energies: np.ndarray
    wavefunctions: List[RadialWavefunction]
    residuals: np.ndarray
    max_residual: float
    max_normalization_error: float
    max_orthogonality_error: float
    hermiticity_error: float
    discretization: str
    method_used: str
    elapsed_seconds: float
    num_free_dofs: int
    radial_grid: RadialGrid
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "l": self.l,
            "energies": [float(e) for e in self.energies],
            "residuals": [float(r) for r in self.residuals],
            "max_residual": self.max_residual,
            "max_normalization_error": self.max_normalization_error,
            "max_orthogonality_error": self.max_orthogonality_error,
            "hermiticity_error": self.hermiticity_error,
            "discretization": self.discretization,
            "method_used": self.method_used,
            "elapsed_seconds": self.elapsed_seconds,
            "num_free_dofs": self.num_free_dofs,
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata)
        }


def _standardize_radial_sign(vec: np.ndarray) -> np.ndarray:
    """Fixes global sign so the first significant lobe near the origin is positive."""
    peak = float(np.max(np.abs(vec)))
    if peak <= 1e-15:
        return vec
    sig_indices = np.where(np.abs(vec) > 1e-3 * peak)[0]
    if sig_indices.size > 0 and float(np.real(vec[sig_indices[0]])) < 0.0:
        return -vec
    return vec


class RadialFDMSolver:
    """Solves the reduced radial equation on uniform or non-uniform RadialGrids via M-symmetrized FDM."""

    @staticmethod
    def solve(
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l: int = 0,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_config: Optional[RadialBoundaryConfig] = None,
        config: Optional[RadialSolverConfig] = None
    ) -> RadialEigenvalueResult:
        cfg = config if config is not None else RadialSolverConfig(discretization="fdm")
        t0 = time.perf_counter()
        warns: List[str] = list(radial_grid.analyze().warnings)

        ham = RadialHamiltonian(
            radial_grid=radial_grid,
            potential=potential,
            l=l,
            mass=mass,
            unit_system=unit_system,
            hbar=hbar,
            discretization="fdm",
            boundary_config=boundary_config
        )
        herm_err = ham.hermiticity_error()
        if herm_err > 1e-9:
            raise EigenvalueSolverError(f"Radial FDM Hamiltonian is non-Hermitian (error={herm_err:.2e}).")

        n_free = ham.num_free_dofs
        k = int(cfg.num_eigenvalues)
        if k > n_free:
            raise EigenvalueSolverError(f"Requested {k} radial states, exceeding {n_free} active FDM DOFs.")

        mode = cfg.solver_mode
        if mode == "auto":
            mode = "dense" if (n_free <= cfg.dense_threshold or k >= n_free - 2) else "sparse_shift_invert"

        sigma = float(cfg.shift) if cfg.shift is not None else ham.effective_potential_min_estimate() - 1.0
        if mode == "dense":
            evals, y_vecs = linalg.eigh(ham.H_active.toarray(), subset_by_index=(0, k - 1))
        else:
            rng = np.random.default_rng(cfg.seed)
            v0 = rng.standard_normal(n_free)
            evals, y_vecs = eigsh(
                ham.H_active.tocsc(), k=k, sigma=sigma, which="LM",
                tol=cfg.tolerance, maxiter=cfg.max_iterations,
                ncv=min(n_free, max(2 * k + 15, 25)), v0=v0
            )
            order = np.argsort(np.real(evals))
            evals = np.real(evals[order])
            y_vecs = y_vecs[:, order]

        assert ham.fdm_system is not None
        w_act = ham.fdm_system.weights_active
        inv_sqrt_w = 1.0 / np.sqrt(w_act)
        active = ham.fdm_system.active_indices
        h_raw = ham.fdm_system.H_active

        wfs: List[RadialWavefunction] = []
        residuals = np.zeros(k, dtype=np.float64)
        act_list: List[np.ndarray] = []
        max_norm_err = 0.0

        for n_r in range(k):
            u_act = inv_sqrt_w * np.real(y_vecs[:, n_r])
            nrm = math.sqrt(max(float(np.sum(w_act * (u_act ** 2))), 1e-15))
            u_act = _standardize_radial_sign(u_act / nrm)
            act_list.append(u_act)

            r_vec = h_raw @ u_act - evals[n_r] * u_act
            rel_res = math.sqrt(max(float(np.sum(w_act * (r_vec ** 2))), 0.0)) / max(abs(float(evals[n_r])), 1.0)
            residuals[n_r] = rel_res

            u_full = np.zeros(radial_grid.num_nodes, dtype=np.float64)
            u_full[active] = u_act
            wf = RadialWavefunction(
                radial_grid=radial_grid,
                u_values=u_full,
                r_coordinates=radial_grid.r,
                l=ham.l,
                n_r=n_r,
                energy=float(evals[n_r]),
                mass=ham.mass,
                hbar=ham.hbar,
                residual=rel_res,
                discretization="fdm"
            )
            max_norm_err = max(max_norm_err, abs(wf.norm - 1.0))
            wfs.append(wf)

        max_ortho = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                max_ortho = max(max_ortho, abs(float(np.sum(w_act * act_list[i] * act_list[j]))))

        return RadialEigenvalueResult(
            l=ham.l,
            energies=np.asarray(evals, dtype=np.float64),
            wavefunctions=wfs,
            residuals=residuals,
            max_residual=float(np.max(residuals)),
            max_normalization_error=float(max_norm_err),
            max_orthogonality_error=float(max_ortho),
            hermiticity_error=float(herm_err),
            discretization="fdm",
            method_used=mode,
            elapsed_seconds=float(time.perf_counter() - t0),
            num_free_dofs=n_free,
            radial_grid=radial_grid,
            warnings=warns
        )


class RadialFEMSolver:
    """
    Solves the reduced radial generalized eigenproblem H c = E S c using P1 or P2
    Lagrange finite elements (NO extra r^2 factor since u(r) = r R(r) satisfies
    integral |u(r)|^2 dr = 1).
    """

    @staticmethod
    def solve(
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l: int = 0,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_config: Optional[RadialBoundaryConfig] = None,
        config: Optional[RadialSolverConfig] = None
    ) -> RadialEigenvalueResult:
        cfg = config if config is not None else RadialSolverConfig(discretization="fem")
        t0 = time.perf_counter()
        warns: List[str] = list(radial_grid.analyze().warnings)

        ham = RadialHamiltonian(
            radial_grid=radial_grid,
            potential=potential,
            l=l,
            mass=mass,
            unit_system=unit_system,
            hbar=hbar,
            discretization="fem",
            fem_order=cfg.fem_order,
            boundary_config=boundary_config,
            quadrature_order=cfg.quadrature_order
        )
        herm_err = ham.hermiticity_error()
        if herm_err > 1e-9:
            raise EigenvalueSolverError(f"Radial FEM Hamiltonian is non-Hermitian (error={herm_err:.2e}).")

        n_free = ham.num_free_dofs
        k = int(cfg.num_eigenvalues)
        if k > n_free:
            raise EigenvalueSolverError(f"Requested {k} radial states, exceeding {n_free} free FEM DOFs.")

        mode = cfg.solver_mode
        if mode == "auto":
            mode = "dense" if (n_free <= cfg.dense_threshold or k >= n_free - 2) else "sparse_shift_invert"

        sigma = float(cfg.shift) if cfg.shift is not None else ham.effective_potential_min_estimate() - 1.0
        if mode == "dense":
            evals, evecs = linalg.eigh(ham.H_active.toarray(), ham.S_active.toarray(), subset_by_index=(0, k - 1))
        else:
            rng = np.random.default_rng(cfg.seed)
            v0 = rng.standard_normal(n_free)
            evals, evecs = eigsh(
                ham.H_active.tocsc(), k=k, M=ham.S_active.tocsc(), sigma=sigma, which="LM",
                tol=cfg.tolerance, maxiter=cfg.max_iterations,
                ncv=min(n_free, max(2 * k + 15, 25)), v0=v0
            )
            order = np.argsort(np.real(evals))
            evals = np.real(evals[order])
            evecs = evecs[:, order]

        assert ham.fem_system is not None and ham.fem_mesh is not None
        p_mat = ham.fem_system.prolongation
        s_free = ham.S_active
        h_free = ham.H_active
        s_full = ham.fem_system.S_full

        wfs: List[RadialWavefunction] = []
        residuals = np.zeros(k, dtype=np.float64)
        free_list: List[np.ndarray] = []
        max_norm_err = 0.0

        for n_r in range(k):
            c_f = np.real(evecs[:, n_r])
            s_norm_sq = float(np.real(np.vdot(c_f, s_free @ c_f)))
            if s_norm_sq <= 1e-15:
                raise NormalizationError(f"Radial FEM eigenvector {n_r} has non-positive mass norm.")
            c_f = _standardize_radial_sign(c_f / math.sqrt(s_norm_sq))
            free_list.append(c_f)

            sc = s_free @ c_f
            sc_nrm = max(float(np.linalg.norm(sc)), 1e-15)
            rel_res = float(np.linalg.norm(h_free @ c_f - evals[n_r] * sc) / (sc_nrm * max(abs(float(evals[n_r])), 1.0)))
            residuals[n_r] = rel_res

            c_full = np.asarray(p_mat @ c_f).ravel()
            wf = RadialWavefunction(
                radial_grid=radial_grid,
                u_values=c_full,
                r_coordinates=ham.fem_mesh.node_coordinates,
                l=ham.l,
                n_r=n_r,
                energy=float(evals[n_r]),
                mass=ham.mass,
                hbar=ham.hbar,
                residual=rel_res,
                discretization="fem",
                fem_mesh=ham.fem_mesh,
                mass_matrix_full=s_full
            )
            max_norm_err = max(max_norm_err, abs(wf.norm - 1.0))
            wfs.append(wf)

        max_ortho = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                max_ortho = max(max_ortho, abs(float(np.real(np.vdot(free_list[i], s_free @ free_list[j])))))

        return RadialEigenvalueResult(
            l=ham.l,
            energies=np.asarray(evals, dtype=np.float64),
            wavefunctions=wfs,
            residuals=residuals,
            max_residual=float(np.max(residuals)),
            max_normalization_error=float(max_norm_err),
            max_orthogonality_error=float(max_ortho),
            hermiticity_error=float(herm_err),
            discretization=f"fem_p{cfg.fem_order}",
            method_used=mode,
            elapsed_seconds=float(time.perf_counter() - t0),
            num_free_dofs=n_free,
            radial_grid=radial_grid,
            warnings=warns
        )


class RadialAdaptiveSolver:
    """
    Integrates Milestone 28's `AdaptiveEigenvalueSolver` with the reduced radial
    Schrödinger equation (automatically concentrating resolution near r = 0 cusps,
    centrifugal barriers, and potential discontinuities).
    """

    @staticmethod
    def solve(
        initial_radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l: int = 0,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        config: Optional[RadialSolverConfig] = None
    ) -> RadialEigenvalueResult:
        cfg = config if config is not None else RadialSolverConfig(discretization="adaptive_fem")
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        st = AngularMomentumState(l=l, m=0, hbar=hb)
        cent = CentrifugalPotential(l=st.l, mass=mass, unit_system=unit_system, hbar=hb)

        def _v_eff(r_pts: np.ndarray) -> np.ndarray:
            arr = np.asarray(r_pts, dtype=np.float64)
            out = np.zeros_like(arr, dtype=np.float64)
            pos = arr > 0.0
            if np.any(pos):
                out[pos] = evaluate_radial_potential(potential, arr[pos]) + cent.evaluate(arr[pos])
            return out

        protected = (
            potential.metadata.discontinuity_radii
            if isinstance(potential, RadialPotential) else None
        )
        init_adp = initial_radial_grid.to_adaptive_grid(protected_nodes=protected)
        backend: Literal["fem", "fdm"] = "fem" if cfg.discretization == "adaptive_fem" else "fdm"
        amr_cfg = AdaptiveSolverConfig(
            backend=backend,
            fem_order=cfg.fem_order,
            num_eigenvalues=cfg.num_eigenvalues,
            indicator_kind=(
                ErrorIndicatorKind.FEM_RESIDUAL_AND_JUMP
                if backend == "fem" else ErrorIndicatorKind.CURVATURE_HEURISTIC
            ),
            marking=MarkingConfig(
                strategy=RefinementStrategy.DORFLER_BULK,
                dorfler_theta=0.6,
                max_refine_fraction=0.4,
                max_refinement_level=6,
                max_cells=cfg.adaptive_max_cells
            ),
            energy_abs_tolerance=cfg.adaptive_tolerance,
            energy_rel_tolerance=cfg.adaptive_tolerance,
            max_iterations=cfg.adaptive_max_iterations,
            solver_tolerance=cfg.tolerance
        )
        amr_res = AdaptiveEigenvalueSolver(amr_cfg).solve(
            init_adp, _v_eff, mass=mass, unit_system=unit_system, hbar=hb
        )
        final_rg = RadialGrid.from_nonuniform_grid(amr_res.final_grid)
        wfs: List[RadialWavefunction] = []

        if isinstance(amr_res.raw_result, FEMEigenvalueResult):
            for n_r, wf_f in enumerate(amr_res.raw_result.wavefunctions):
                c_std = _standardize_radial_sign(np.real(wf_f.coefficients))
                wfs.append(RadialWavefunction(
                    radial_grid=final_rg,
                    u_values=c_std,
                    r_coordinates=wf_f.mesh.node_coordinates,
                    l=st.l,
                    n_r=n_r,
                    energy=float(wf_f.energy),
                    mass=mass,
                    hbar=hb,
                    residual=float(wf_f.residual),
                    discretization="fem",
                    fem_mesh=wf_f.mesh,
                    mass_matrix_full=wf_f.mass_matrix_full
                ))
            n_free = amr_res.raw_result.num_free_dofs
            herm_e = amr_res.raw_result.hermiticity_error
        else:
            for n_r in range(len(amr_res.energies)):
                u_std = _standardize_radial_sign(np.real(amr_res.raw_result.wavefunctions[n_r]))
                wfs.append(RadialWavefunction(
                    radial_grid=final_rg,
                    u_values=u_std,
                    r_coordinates=final_rg.r,
                    l=st.l,
                    n_r=n_r,
                    energy=float(amr_res.energies[n_r]),
                    mass=mass,
                    hbar=hb,
                    residual=float(amr_res.raw_result.residuals[n_r]),
                    discretization="fdm"
                ))
            n_free = final_rg.num_nodes - 2
            herm_e = amr_res.raw_result.symmetry_error

        return RadialEigenvalueResult(
            l=st.l,
            energies=amr_res.energies,
            wavefunctions=wfs,
            residuals=amr_res.raw_result.residuals,
            max_residual=amr_res.raw_result.max_residual,
            max_normalization_error=amr_res.raw_result.max_normalization_error,
            max_orthogonality_error=amr_res.raw_result.max_orthogonality_error,
            hermiticity_error=float(herm_e),
            discretization=cfg.discretization,
            method_used=f"amr_{amr_res.status.value}",
            elapsed_seconds=amr_res.total_elapsed_seconds,
            num_free_dofs=n_free,
            radial_grid=final_rg,
            warnings=list(amr_res.warnings),
            metadata={
                "amr_status": amr_res.status.value,
                "amr_iterations": amr_res.total_iterations,
                "initial_cells": initial_radial_grid.num_cells,
                "final_cells": final_rg.num_cells
            }
        )


class RadialEigenvalueSolver:
    """Unified radial eigensolver dispatching across FEM, FDM, and AMR for single or multiple l channels."""

    def __init__(self, config: Optional[RadialSolverConfig] = None):
        self.config = config if config is not None else RadialSolverConfig()

    def solve(
        self,
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l: int = 0,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_config: Optional[RadialBoundaryConfig] = None
    ) -> RadialEigenvalueResult:
        _logger.info("Solving radial eigenproblem (l=%d, discretization=%s).", l, self.config.discretization)
        if self.config.discretization == "fdm":
            return RadialFDMSolver.solve(
                radial_grid, potential, l=l, mass=mass, unit_system=unit_system,
                hbar=hbar, boundary_config=boundary_config, config=self.config
            )
        if self.config.discretization == "fem":
            return RadialFEMSolver.solve(
                radial_grid, potential, l=l, mass=mass, unit_system=unit_system,
                hbar=hbar, boundary_config=boundary_config, config=self.config
            )
        return RadialAdaptiveSolver.solve(
            radial_grid, potential, l=l, mass=mass, unit_system=unit_system,
            hbar=hbar, config=self.config
        )

    def solve_channels(
        self,
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l_values: Sequence[int] = (0, 1, 2),
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_config: Optional[RadialBoundaryConfig] = None
    ) -> Dict[int, RadialEigenvalueResult]:
        """Solves multiple orbital angular momentum channels l independently."""
        out: Dict[int, RadialEigenvalueResult] = {}
        for l_val in l_values:
            st = AngularMomentumState(l=l_val)
            out[st.l] = self.solve(
                radial_grid, potential, l=st.l, mass=mass, unit_system=unit_system,
                hbar=hbar, boundary_config=boundary_config
            )
        return out
