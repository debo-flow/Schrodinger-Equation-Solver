"""
FEM, Non-Uniform/Uniform FDM, and Spectral Boundary Condition Integrators.

Weak-form boundary math (FEM):
  - Robin alpha*psi + beta*(dpsi/dn) = g (beta != 0):
      Adds +(hbar^2 / 2m) * (alpha / beta) to the boundary diagonal of H,
      and +(hbar^2 / 2m) * (g / beta) to the boundary RHS load vector f.
  - Neumann dpsi/dn = g:
      Adds 0 to H and +(hbar^2 / 2m) * g to boundary RHS f.
  - Dirichlet psi = g_D:
      Eliminates boundary DOF from free system (P^T H P, P^T S P) and lifts
      known boundary values g_D to RHS for inhomogeneous BVP solves.
  - Periodic psi(a) = exp(-i*phi)*psi(b):
      Couples node N-1 to node 0 via unitary prolongation P with phase factor.
  - PML (complex coordinate stretching):
      K_ij = (hbar^2 / 2m) integral (1 / s(x)) phi_i' phi_j' dx,
      V_ij = integral s(x) V(x) phi_i phi_j dx,
      S_ij = integral s(x) phi_i phi_j dx.

Conservative finite-volume FDM math (works identically on uniform AND non-uniform grids):
  - At boundary node 0 with dual weight w_0 = h_0 / 2:
      -(hbar^2 / 2m) psi''(x_0) = (hbar^2 / 2m) [ (2/h_0^2)(psi_0 - psi_1) + (2*alpha_L/(h_0*beta_L)) psi_0 ]
                                  - (hbar^2 / 2m) * (2*g_L / (h_0*beta_L))
  - Preserves exact M-weighted symmetry M H_raw = (M H_raw)^T for real Robin/Neumann BCs!
"""

from dataclasses import dataclass
import math
from typing import Literal, Optional, Tuple, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh, spsolve

from schrodinger.adaptive.grid import NonUniformGrid
from schrodinger.exceptions import (
    BoundaryConditionError,
    EigenvalueSolverError,
    InvalidGridError,
    InvalidPhysicalParameterError
)
from schrodinger.fem.assembly import (
    FEMElementMatrixAssembler,
    FEMGlobalAssembler,
    FEMPotentialLike,
    evaluate_potential_1d
)
from schrodinger.fem.basis import get_lagrange_basis
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.fem.quadrature import FEMQuadratureEngine
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.spectral.grid import FourierGrid, resolve_hbar
from .types import (
    BoundaryValidationEngine,
    DirichletBoundary,
    MixedBoundary,
    NeumannBoundary,
    PeriodicBoundary,
    RobinBoundary
)
from .absorbing import AbsorberLike, ComplexAbsorbingPotential, PMLBoundary


@dataclass
class FEMBoundarySystem:
    """Assembled sparse FEM matrices and boundary prolongation/load data."""
    mesh: FEMMesh1D
    boundary: MixedBoundary
    H_full: sparse.csr_matrix
    S_full: sparse.csr_matrix
    H_free: sparse.csr_matrix
    S_free: sparse.csr_matrix
    prolongation: sparse.csr_matrix
    dirichlet_lift: np.ndarray        # Full-mesh vector holding prescribed Dirichlet endpoint values
    boundary_rhs_full: np.ndarray     # Natural/Robin boundary flux RHS vector
    is_complex: bool
    is_hermitian: bool
    absorber_type: Optional[str]


class FEMBoundaryIntegrator:
    """
    Integrates Dirichlet, Neumann, Robin, Periodic, Mixed, CAP, and PML boundaries
    into the 1D FEM generalized system H c = E S c and inhomogeneous BVPs (H - E S) c = f.
    """

    @staticmethod
    def _assemble_pml_fem(
        mesh: FEMMesh1D,
        potential: FEMPotentialLike,
        pml: PMLBoundary,
        mass: float,
        hbar: float,
        quadrature_order: int = 5
    ) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """Assembles complex-symmetric stretched-coordinate PML matrices (S_pml, H_pml)."""
        basis = get_lagrange_basis(mesh.order)
        rule = FEMQuadratureEngine.get_rule(quadrature_order)
        phi_q = basis.evaluate(rule.points)
        dphi_q = basis.evaluate_derivative(rule.points)
        kin_pre = (hbar ** 2) / (2.0 * mass)

        verts = mesh.vertices.astype(np.float64)
        jac = 0.5 * (verts[1:] - verts[:-1])
        x_q = jac[:, None] * rule.points[None, :] + 0.5 * (verts[:-1] + verts[1:])[:, None]
        s_q = pml.evaluate_stretch(x_q)          # (E, Q), complex
        inv_s_q = 1.0 / s_q
        v_q = evaluate_potential_1d(potential, x_q).astype(np.complex128)

        m_all = np.einsum("e,q,eq,qi,qj->eij", jac, rule.weights, s_q, phi_q, phi_q)
        k_all = np.einsum("e,q,eq,qi,qj->eij", kin_pre / jac, rule.weights, inv_s_q, dphi_q, dphi_q)
        v_all = np.einsum("e,q,eq,qi,qj->eij", jac, rule.weights, s_q * v_q, phi_q, phi_q)
        h_all = k_all + v_all

        conn = mesh.connectivity.table
        n_loc = conn.shape[1]
        n = mesh.num_nodes
        rows = np.repeat(conn, n_loc, axis=1).ravel()
        cols = np.tile(conn, (1, n_loc)).ravel()

        s_mat = sparse.coo_matrix((m_all.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        h_mat = sparse.coo_matrix((h_all.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        return s_mat, h_mat

    @classmethod
    def assemble(
        cls,
        mesh: FEMMesh1D,
        potential: FEMPotentialLike,
        boundary: MixedBoundary,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        absorber: AbsorberLike = None,
        quadrature_order: Optional[int] = None
    ) -> FEMBoundarySystem:
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        kin_pre = (hb ** 2) / (2.0 * float(mass))
        n = mesh.num_nodes

        # 1. Assemble bulk matrices (Standard, CAP, or PML)
        absorber_type: Optional[str] = None
        if isinstance(absorber, PMLBoundary):
            absorber_type = "PML"
            s_full, h_full = cls._assemble_pml_fem(
                mesh, potential, absorber, mass=float(mass), hbar=hb,
                quadrature_order=quadrature_order or 5
            )
            is_complex = True
        else:
            if isinstance(absorber, ComplexAbsorbingPotential):
                absorber_type = "CAP"
                pot_fn: FEMPotentialLike = lambda x_pts: absorber.apply_to_potential(
                    evaluate_potential_1d(potential, x_pts), x_pts
                )
                allow_cplx = True
            else:
                pot_fn = potential
                allow_cplx = boundary.is_complex

            basis = get_lagrange_basis(mesh.order)
            elem_asm = FEMElementMatrixAssembler(
                basis, mass=float(mass), unit_system=unit_system, hbar=hb, quadrature_order=quadrature_order
            )
            s_full, _, _, h_full = FEMGlobalAssembler.assemble_sparse(
                mesh, elem_asm, pot_fn, allow_complex_potential=allow_cplx
            )
            is_complex = bool(np.iscomplexobj(h_full.data) or boundary.is_complex)

        dtype = np.complex128 if is_complex else np.float64
        h_lil = h_full.astype(dtype).tolil()
        s_csr = s_full.astype(dtype).tocsr()
        rhs_full = np.zeros(n, dtype=dtype)
        dirichlet_lift = np.zeros(n, dtype=dtype)

        # 2. Apply endpoint boundary conditions
        if boundary.is_periodic:
            phase = complex(np.exp(1j * boundary.left.bloch_phase))  # type: ignore[attr-defined]
            # psi(x_max) = exp(i * bloch_phase) * psi(x_min)
            n_free = n - 1
            rows = np.arange(n, dtype=np.int64)
            cols = np.arange(n, dtype=np.int64)
            cols[-1] = 0
            data = np.ones(n, dtype=dtype)
            data[-1] = phase if is_complex else float(phase.real)
            p_mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, n_free))
            h_full_csr = h_lil.tocsr()
            h_free = (p_mat.getH() @ h_full_csr @ p_mat).tocsr()
            s_free = (p_mat.getH() @ s_csr @ p_mat).tocsr()
        else:
            free_mask = np.ones(n, dtype=bool)
            for node_idx, spec in ((0, boundary.left), (n - 1, boundary.right)):
                if isinstance(spec, DirichletBoundary):
                    free_mask[node_idx] = False
                    dirichlet_lift[node_idx] = complex(spec.value) if is_complex else float(complex(spec.value).real)
                elif isinstance(spec, NeumannBoundary):
                    flux = complex(spec.flux)
                    rhs_full[node_idx] += (kin_pre * flux) if is_complex else float(kin_pre * flux.real)
                elif isinstance(spec, RobinBoundary):
                    if spec.is_dirichlet_limit:
                        eq_d = spec.as_equivalent_dirichlet()
                        free_mask[node_idx] = False
                        dirichlet_lift[node_idx] = complex(eq_d.value) if is_complex else float(complex(eq_d.value).real)
                    else:
                        ab = spec.ratio_alpha_over_beta
                        gb = spec.ratio_g_over_beta
                        h_lil[node_idx, node_idx] += (kin_pre * ab) if is_complex else float(kin_pre * ab.real)
                        rhs_full[node_idx] += (kin_pre * gb) if is_complex else float(kin_pre * gb.real)
                else:
                    raise BoundaryConditionError(f"Unsupported endpoint boundary type: {type(spec)}.")

            free_idx = np.where(free_mask)[0]
            if free_idx.size < 1:
                raise BoundaryConditionError("All FEM DOFs were eliminated by boundary constraints.")
            p_mat = sparse.csr_matrix(
                (np.ones(free_idx.size, dtype=dtype), (free_idx, np.arange(free_idx.size, dtype=np.int64))),
                shape=(n, free_idx.size)
            )
            h_full_csr = h_lil.tocsr()
            h_free = (p_mat.getH() @ h_full_csr @ p_mat).tocsr()
            s_free = (p_mat.getH() @ s_csr @ p_mat).tocsr()

        diff = h_free - h_free.getH()
        max_diff = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        scale = float(np.max(np.abs(h_free.data))) if h_free.nnz > 0 else 1.0
        is_herm = (max_diff / max(scale, 1.0)) < 1e-11 and absorber_type is None

        return FEMBoundarySystem(
            mesh=mesh,
            boundary=boundary,
            H_full=h_full_csr,
            S_full=s_csr,
            H_free=h_free,
            S_free=s_free,
            prolongation=p_mat,
            dirichlet_lift=dirichlet_lift,
            boundary_rhs_full=rhs_full,
            is_complex=is_complex,
            is_hermitian=is_herm,
            absorber_type=absorber_type
        )

    @classmethod
    def solve_eigenproblem(
        cls,
        system: FEMBoundarySystem,
        num_eigenvalues: int = 5,
        tolerance: float = 1e-10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solves H_free c = E S_free c for homogeneous boundary conditions.
        Supports both Hermitian (real spectrum) and non-Hermitian CAP/PML (complex resonance spectrum).
        Returns (energies, full_eigenvectors_array) of shape (k, mesh.num_nodes).
        """
        if not system.boundary.is_homogeneous:
            raise BoundaryConditionError(
                "Cannot solve homogeneous eigenproblem H c = E S c with non-homogeneous boundary values. "
                "Use solve_boundary_value_problem(...) instead."
            )
        n_free = system.H_free.shape[0]
        k = int(num_eigenvalues)
        if k < 1 or k > n_free:
            raise EigenvalueSolverError(f"Requested {k} eigenvalues for {n_free} free FEM DOFs.")

        if system.is_hermitian:
            if n_free <= 220 or k >= n_free - 2:
                evals, evecs = linalg.eigh(system.H_free.toarray(), system.S_free.toarray(), subset_by_index=(0, k - 1))
            else:
                evals, evecs = eigsh(system.H_free.tocsc(), k=k, M=system.S_free.tocsc(), sigma=-1.0, which="LM", tol=tolerance)
                order = np.argsort(np.real(evals))
                evals, evecs = np.real(evals[order]), evecs[:, order]
            full_vecs = np.zeros((k, system.mesh.num_nodes), dtype=np.complex128 if system.is_complex else np.float64)
            for idx in range(k):
                c_f = evecs[:, idx]
                nrm = math.sqrt(max(float(np.real(np.vdot(c_f, system.S_free @ c_f))), 1e-15))
                c_f = c_f / nrm
                full_vecs[idx] = np.asarray(system.prolongation @ c_f).ravel()
            return np.asarray(evals, dtype=np.float64), full_vecs

        # Non-Hermitian complex generalized eigenproblem (CAP / PML resonances)
        evals_c, evecs_c = linalg.eig(system.H_free.toarray(), system.S_free.toarray())
        order = np.argsort(np.real(evals_c))[:k]
        evals_sel = evals_c[order]
        full_vecs = np.zeros((k, system.mesh.num_nodes), dtype=np.complex128)
        for j, idx in enumerate(order):
            c_f = evecs_c[:, idx]
            nrm = math.sqrt(max(float(np.real(np.vdot(c_f, system.S_free @ c_f))), 1e-15))
            full_vecs[j] = np.asarray(system.prolongation @ (c_f / nrm)).ravel()
        return evals_sel, full_vecs

    @classmethod
    def solve_boundary_value_problem(
        cls,
        system: FEMBoundarySystem,
        energy_shift: complex = 0.0,
        source_rhs_full: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Solves the stationary inhomogeneous FEM boundary value problem:
            (H - energy_shift * S) c = f_source + f_boundary
        subject to arbitrary non-homogeneous Dirichlet, Neumann, or Robin conditions.
        """
        n = system.mesh.num_nodes
        dtype = np.complex128 if (system.is_complex or abs(complex(energy_shift).imag) > 1e-15) else np.float64
        a_full = (system.H_full.astype(dtype) - energy_shift * system.S_full.astype(dtype)).tocsr()
        rhs = system.boundary_rhs_full.astype(dtype).copy()
        if source_rhs_full is not None:
            rhs += np.asarray(source_rhs_full, dtype=dtype)

        # Lift prescribed Dirichlet values: A_free c_free = P^H (rhs - A_full g_D)
        p = system.prolongation.astype(dtype)
        rhs_eff = rhs - a_full @ system.dirichlet_lift.astype(dtype)
        a_free = (p.getH() @ a_full @ p).tocsc()
        rhs_free = np.asarray(p.getH() @ rhs_eff).ravel()
        c_free = spsolve(a_free, rhs_free)
        return np.asarray(p @ c_free).ravel() + system.dirichlet_lift.astype(dtype)


@dataclass
class FDMBoundarySystem:
    """Assembled sparse FDM operator on uniform or non-uniform 1D grids with general BCs/absorbers."""
    grid: NonUniformGrid
    boundary: MixedBoundary
    H_active: sparse.csr_matrix
    weights_active: np.ndarray
    active_indices: np.ndarray
    boundary_rhs_active: np.ndarray
    dirichlet_lift_full: np.ndarray
    is_complex: bool
    absorber_type: Optional[str]


class FDMBoundaryIntegrator:
    """
    Conservative unequal-spacing FDM boundary integrator supporting Dirichlet, Neumann,
    Robin, Periodic, Mixed, CAP, and Schrödinger PML on both uniform and non-uniform grids.
    """

    @staticmethod
    def _ensure_nonuniform(grid: Union[SpatialGrid, NonUniformGrid]) -> NonUniformGrid:
        if isinstance(grid, NonUniformGrid):
            return grid
        if isinstance(grid, SpatialGrid):
            return NonUniformGrid.from_spatial_grid(grid)
        raise InvalidGridError(f"FDMBoundaryIntegrator expects SpatialGrid or NonUniformGrid; received {type(grid)}.")

    @classmethod
    def assemble(
        cls,
        grid: Union[SpatialGrid, NonUniformGrid],
        potential: FEMPotentialLike,
        boundary: MixedBoundary,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        absorber: AbsorberLike = None
    ) -> FDMBoundarySystem:
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        nu_grid = cls._ensure_nonuniform(grid)
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        kin_pre = (hb ** 2) / (2.0 * float(mass))

        x = nu_grid.x.astype(np.float64)
        h = np.diff(x)
        n = x.size

        absorber_type: Optional[str] = None
        is_pml = isinstance(absorber, PMLBoundary)
        is_cap = isinstance(absorber, ComplexAbsorbingPotential)
        if is_pml:
            absorber_type = "PML"
        elif is_cap:
            absorber_type = "CAP"

        is_complex = bool(is_pml or is_cap or boundary.is_complex)
        dtype = np.complex128 if is_complex else np.float64

        v_phys = evaluate_potential_1d(potential, x)
        if is_cap:
            v_eff = absorber.apply_to_potential(v_phys, x)  # type: ignore[union-attr]
        else:
            v_eff = v_phys.astype(dtype)

        # PML complex coordinate stretch at nodes and cell midpoints (equals 1.0 everywhere if not PML)
        if is_pml:
            s_node = absorber.evaluate_stretch(x)  # type: ignore[union-attr]
            s_mid = absorber.evaluate_stretch(0.5 * (x[:-1] + x[1:]))  # type: ignore[union-attr]
        else:
            s_node = np.ones(n, dtype=dtype)
            s_mid = np.ones(n - 1, dtype=dtype)

        dirichlet_lift = np.zeros(n, dtype=dtype)

        if boundary.is_periodic:
            # Periodic active nodes: 0 .. n-2; node n-1 == exp(i*phi) * node 0
            m = n - 1
            active = np.arange(m, dtype=np.int64)
            phase = complex(np.exp(1j * boundary.left.bloch_phase))  # type: ignore[attr-defined]
            phase_val = phase if is_complex else float(phase.real)
            hm = np.roll(h, 1)
            hp = h
            w_act = 0.5 * (hm + hp)
            s_mid_m = np.roll(s_mid, 1)
            s_mid_p = s_mid
            rows, cols, data = [], [], []
            for i in range(m):
                im = (i - 1) % m
                ip = (i + 1) % m
                c_m = -kin_pre / (s_node[i] * w_act[i] * s_mid_m[i] * hm[i])
                c_p = -kin_pre / (s_node[i] * w_act[i] * s_mid_p[i] * hp[i])
                c_0 = -(c_m + c_p) + v_eff[i]
                if i == 0:
                    c_m = c_m * np.conj(phase_val)
                if i == m - 1:
                    c_p = c_p * phase_val
                rows.extend([i, i, i])
                cols.extend([im, i, ip])
                data.extend([c_m, c_0, c_p])
            h_act = sparse.coo_matrix((data, (rows, cols)), shape=(m, m), dtype=dtype).tocsr()
            rhs_act = np.zeros(m, dtype=dtype)
            return FDMBoundarySystem(
                grid=nu_grid, boundary=boundary, H_active=h_act, weights_active=w_act,
                active_indices=active, boundary_rhs_active=rhs_act, dirichlet_lift_full=dirichlet_lift,
                is_complex=is_complex, absorber_type=absorber_type
            )

        # Non-periodic left/right endpoints
        left_is_dir = isinstance(boundary.left, DirichletBoundary) or (
            isinstance(boundary.left, RobinBoundary) and boundary.left.is_dirichlet_limit
        )
        right_is_dir = isinstance(boundary.right, DirichletBoundary) or (
            isinstance(boundary.right, RobinBoundary) and boundary.right.is_dirichlet_limit
        )
        if left_is_dir:
            val_l = boundary.left.value if isinstance(boundary.left, DirichletBoundary) else boundary.left.as_equivalent_dirichlet().value  # type: ignore[union-attr]
            dirichlet_lift[0] = complex(val_l) if is_complex else float(complex(val_l).real)
        if right_is_dir:
            val_r = boundary.right.value if isinstance(boundary.right, DirichletBoundary) else boundary.right.as_equivalent_dirichlet().value  # type: ignore[union-attr]
            dirichlet_lift[n - 1] = complex(val_r) if is_complex else float(complex(val_r).real)

        start = 1 if left_is_dir else 0
        stop = (n - 1) if right_is_dir else n
        active = np.arange(start, stop, dtype=np.int64)
        m = active.size
        if m < 1:
            raise BoundaryConditionError("No active FDM nodes remain after Dirichlet elimination.")

        w_full = nu_grid.dual_weights.astype(np.float64)
        w_act = w_full[active]
        rhs_act = np.zeros(m, dtype=dtype)
        rows, cols, data = [], [], []

        for local_i, g_i in enumerate(active):
            if 0 < g_i < n - 1:
                hm, hp = h[g_i - 1], h[g_i]
                c_m = -kin_pre / (s_node[g_i] * w_full[g_i] * s_mid[g_i - 1] * hm)
                c_p = -kin_pre / (s_node[g_i] * w_full[g_i] * s_mid[g_i] * hp)
                c_0 = -(c_m + c_p) + v_eff[g_i]
                rows.append(local_i); cols.append(local_i); data.append(c_0)

                if g_i - 1 >= start:
                    rows.append(local_i); cols.append(local_i - 1); data.append(c_m)
                else:
                    rhs_act[local_i] -= c_m * dirichlet_lift[0]

                if g_i + 1 < stop:
                    rows.append(local_i); cols.append(local_i + 1); data.append(c_p)
                else:
                    rhs_act[local_i] -= c_p * dirichlet_lift[n - 1]

            elif g_i == 0:
                # Left natural/Robin boundary (w_0 = h_0 / 2)
                h0 = h[0]
                c_p = -kin_pre / (s_node[0] * w_full[0] * s_mid[0] * h0)
                c_0 = -c_p + v_eff[0]
                if isinstance(boundary.left, NeumannBoundary):
                    rhs_act[local_i] += kin_pre * complex(boundary.left.flux) / (s_node[0] * w_full[0]) if is_complex else float(kin_pre * complex(boundary.left.flux).real / w_full[0])
                elif isinstance(boundary.left, RobinBoundary):
                    ab = boundary.left.ratio_alpha_over_beta
                    gb = boundary.left.ratio_g_over_beta
                    c_0 += (kin_pre * ab / (s_node[0] * w_full[0])) if is_complex else float(kin_pre * ab.real / w_full[0])
                    rhs_act[local_i] += (kin_pre * gb / (s_node[0] * w_full[0])) if is_complex else float(kin_pre * gb.real / w_full[0])
                rows.append(local_i); cols.append(local_i); data.append(c_0)
                if 1 < stop:
                    rows.append(local_i); cols.append(local_i + 1); data.append(c_p)
                else:
                    rhs_act[local_i] -= c_p * dirichlet_lift[n - 1]

            else:
                # Right natural/Robin boundary (g_i == n - 1, w_{n-1} = h_{n-2} / 2)
                hn = h[-1]
                c_m = -kin_pre / (s_node[-1] * w_full[-1] * s_mid[-1] * hn)
                c_0 = -c_m + v_eff[-1]
                if isinstance(boundary.right, NeumannBoundary):
                    rhs_act[local_i] += kin_pre * complex(boundary.right.flux) / (s_node[-1] * w_full[-1]) if is_complex else float(kin_pre * complex(boundary.right.flux).real / w_full[-1])
                elif isinstance(boundary.right, RobinBoundary):
                    ab = boundary.right.ratio_alpha_over_beta
                    gb = boundary.right.ratio_g_over_beta
                    c_0 += (kin_pre * ab / (s_node[-1] * w_full[-1])) if is_complex else float(kin_pre * ab.real / w_full[-1])
                    rhs_act[local_i] += (kin_pre * gb / (s_node[-1] * w_full[-1])) if is_complex else float(kin_pre * gb.real / w_full[-1])
                rows.append(local_i); cols.append(local_i); data.append(c_0)
                if (n - 2) >= start:
                    rows.append(local_i); cols.append(local_i - 1); data.append(c_m)
                else:
                    rhs_act[local_i] -= c_m * dirichlet_lift[0]

        h_act = sparse.coo_matrix((data, (rows, cols)), shape=(m, m), dtype=dtype).tocsr()
        return FDMBoundarySystem(
            grid=nu_grid,
            boundary=boundary,
            H_active=h_act,
            weights_active=w_act,
            active_indices=active,
            boundary_rhs_active=rhs_act,
            dirichlet_lift_full=dirichlet_lift,
            is_complex=is_complex,
            absorber_type=absorber_type
        )

    @classmethod
    def solve_eigenproblem(
        cls,
        system: FDMBoundarySystem,
        num_eigenvalues: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solves H_active psi = E psi via exact M-symmetrization when real/Hermitian, or complex eig."""
        if not system.boundary.is_homogeneous:
            raise BoundaryConditionError("Non-homogeneous FDM boundary conditions require solve_boundary_value_problem(...).")
        m = system.H_active.shape[0]
        k = int(num_eigenvalues)
        if k < 1 or k > m:
            raise EigenvalueSolverError(f"Requested {k} eigenvalues for {m} active FDM nodes.")

        w = system.weights_active
        sqrt_w = np.sqrt(w)
        inv_sqrt_w = 1.0 / sqrt_w

        if not system.is_complex:
            h_sym = (sparse.diags(sqrt_w, 0) @ system.H_active @ sparse.diags(inv_sqrt_w, 0)).toarray()
            h_sym = 0.5 * (h_sym + h_sym.T)
            evals, y_vecs = linalg.eigh(h_sym, subset_by_index=(0, k - 1))
            full_wfs = np.zeros((k, system.grid.num_nodes), dtype=np.float64)
            for idx in range(k):
                psi_act = inv_sqrt_w * y_vecs[:, idx]
                nrm = math.sqrt(max(float(np.sum(w * (psi_act ** 2))), 1e-15))
                psi_act /= nrm
                full_wfs[idx, system.active_indices] = psi_act
                if system.boundary.is_periodic:
                    full_wfs[idx, -1] = full_wfs[idx, 0]
            return np.asarray(evals, dtype=np.float64), full_wfs

        # Complex/non-Hermitian operator
        evals_c, vecs_c = linalg.eig(system.H_active.toarray())
        order = np.argsort(np.real(evals_c))[:k]
        evals_sel = evals_c[order]
        full_wfs = np.zeros((k, system.grid.num_nodes), dtype=np.complex128)
        for j, idx in enumerate(order):
            psi_act = vecs_c[:, idx]
            nrm = math.sqrt(max(float(np.sum(w * (np.abs(psi_act) ** 2))), 1e-15))
            full_wfs[j, system.active_indices] = psi_act / nrm
            if system.boundary.is_periodic:
                phase = complex(np.exp(1j * system.boundary.left.bloch_phase))  # type: ignore[attr-defined]
                full_wfs[j, -1] = phase * full_wfs[j, 0]
        return evals_sel, full_wfs

    @classmethod
    def solve_boundary_value_problem(
        cls,
        system: FDMBoundarySystem,
        energy_shift: complex = 0.0,
        source_rhs_full: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Solves (H_active - energy_shift * I) psi_active = rhs_source + rhs_boundary."""
        dtype = np.complex128 if (system.is_complex or abs(complex(energy_shift).imag) > 1e-15) else np.float64
        m = system.H_active.shape[0]
        a_mat = (system.H_active.astype(dtype) - energy_shift * sparse.identity(m, format="csr", dtype=dtype)).tocsc()
        rhs = system.boundary_rhs_active.astype(dtype).copy()
        if source_rhs_full is not None:
            rhs += np.asarray(source_rhs_full, dtype=dtype)[system.active_indices]
        psi_act = spsolve(a_mat, rhs)
        psi_full = system.dirichlet_lift_full.astype(dtype).copy()
        psi_full[system.active_indices] = psi_act
        if system.boundary.is_periodic:
            phase = complex(np.exp(1j * system.boundary.left.bloch_phase))  # type: ignore[attr-defined]
            psi_full[-1] = phase * psi_full[0]
        return psi_full


class SpectralBoundaryValidator:
    """
    Strictly guards Fourier spectral methods against incompatible non-periodic
    boundary conditions (Dirichlet, Neumann, Robin, or PML).
    """

    @staticmethod
    def validate_for_fourier(
        grid: FourierGrid,
        boundary: MixedBoundary,
        absorber: AbsorberLike = None
    ) -> None:
        rep = BoundaryValidationEngine.validate(boundary, solver_type="spectral", grid=grid, is_eigenvalue_problem=True)
        if not rep.valid:
            raise BoundaryConditionError(rep.reason)
        if isinstance(absorber, PMLBoundary):
            raise BoundaryConditionError(
                "Coordinate-stretched PML breaks the diagonal Fourier kinetic operator T(k) = hbar^2 k^2 / (2m). "
                "Use OpenBoundaryTDSESolver (FDM Crank-Nicolson) or FEMBoundaryIntegrator for PML simulations."
            )
