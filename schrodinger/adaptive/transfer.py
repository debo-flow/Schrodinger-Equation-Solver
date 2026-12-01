"""
Wavefunction Interpolation & Projection Transfer Engine between Coarse, Refined,
and Coarsened Meshes (FEM and Non-Uniform FDM).

Supports:
  - Exact FEM basis evaluation transfer (exact embedding when target mesh is a refinement
    of the source mesh, preserving real/complex values and Dirichlet boundaries).
  - L2 mass-matrix Galerkin projection for FEM coarsening/arbitrary target meshes:
      S_target c_target = b,   b_i = integral psi_source(x) phi_i^target(x) dx.
  - Piecewise-cubic / linear non-uniform grid interpolation (real & complex) with
    boundary enforcement, optional renormalization, and post-transfer L2 error audit.
"""

from dataclasses import dataclass
import math
from typing import Literal, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import spsolve

from schrodinger.exceptions import InvalidGridError, NormalizationError
from schrodinger.fem.assembly import FEMElementMatrixAssembler, FEMGlobalAssembler
from schrodinger.fem.basis import get_lagrange_basis
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.fem.quadrature import FEMQuadratureEngine
from schrodinger.fem.solver import FEMWavefunction
from schrodinger.numerical.grid import BoundaryCondition
from .grid import NonUniformGrid


@dataclass
class TransferErrorReport:
    """Diagnostics quantifying probability preservation and L2 accuracy after mesh transfer."""
    source_norm: float
    transferred_norm_before_correction: float
    transferred_norm_after_correction: float
    norm_drift_before_correction: float
    l2_transfer_error: float
    method_used: str


class WavefunctionTransferEngine:
    """Transfers real or complex quantum states cleanly between adapted 1D meshes."""

    @staticmethod
    def transfer_fem(
        source_wf: FEMWavefunction,
        target_mesh: FEMMesh1D,
        method: Literal["interpolate", "l2_project"] = "interpolate",
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        renormalize: bool = True
    ) -> Tuple[FEMWavefunction, TransferErrorReport]:
        """
        Transfers `source_wf` from `source_wf.mesh` to `target_mesh`.
          - `interpolate`: Evaluates source FEM basis expansion at target DOF coordinates.
            Mathematically exact (zero transfer error) for nested mesh refinement with same order.
          - `l2_project`: Solves S_target c_target = integral psi_source * phi_target dx
            using Gauss-Legendre quadrature (optimal L2 projection for coarsening).
        """
        src_mesh = source_wf.mesh
        if not (math.isclose(src_mesh.x_min, target_mesh.x_min, abs_tol=1e-11)
                and math.isclose(src_mesh.x_max, target_mesh.x_max, abs_tol=1e-11)):
            raise InvalidGridError("Source and target FEM meshes must share the same spatial domain.")

        target_basis = get_lagrange_basis(target_mesh.order)
        elem_asm = FEMElementMatrixAssembler(target_basis, mass=source_wf.mass, hbar=source_wf.hbar)
        s_target, _, _, _ = FEMGlobalAssembler.assemble_sparse(target_mesh, elem_asm, lambda x: np.zeros_like(x))

        src_norm = source_wf.norm
        if method == "interpolate":
            c_target = np.asarray(source_wf.evaluate(target_mesh.node_coordinates.astype(np.float64)))
        elif method == "l2_project":
            q_ord = max(target_basis.order + source_wf.basis.order + 2, 5)
            rule = FEMQuadratureEngine.get_rule(q_ord)
            phi_q = target_basis.evaluate(rule.points)  # (Q, n_loc)
            verts = target_mesh.vertices.astype(np.float64)
            jac = 0.5 * (verts[1:] - verts[:-1])
            x_q = jac[:, None] * rule.points[None, :] + 0.5 * (verts[:-1] + verts[1:])[:, None]
            psi_src_q = source_wf.evaluate(x_q)  # (E, Q)
            b_loc = np.einsum("e,q,eq,qi->ei", jac, rule.weights, psi_src_q, phi_q)
            conn = target_mesh.connectivity.table
            is_cplx = np.iscomplexobj(psi_src_q)
            rhs = np.zeros(target_mesh.num_nodes, dtype=np.complex128 if is_cplx else np.float64)
            np.add.at(rhs, conn, b_loc)
            if is_cplx:
                c_re = spsolve(s_target.tocsc(), rhs.real)
                c_im = spsolve(s_target.tocsc(), rhs.imag)
                c_target = c_re + 1j * c_im
            else:
                c_target = spsolve(s_target.tocsc(), rhs)
        else:
            raise InvalidGridError(f"Unsupported FEM transfer method: '{method}'.")

        # Preserve boundary values explicitly
        if boundary_condition == BoundaryCondition.DIRICHLET:
            c_target[0] = 0.0
            c_target[-1] = 0.0
        elif boundary_condition == BoundaryCondition.PERIODIC:
            avg = 0.5 * (c_target[0] + c_target[-1])
            c_target[0] = avg
            c_target[-1] = avg

        norm_before = math.sqrt(max(0.0, float(np.real(np.vdot(c_target, s_target @ c_target)))))
        if norm_before <= 1e-15:
            raise NormalizationError("Transferred FEM wavefunction collapsed to zero norm.")
        if renormalize:
            c_target = c_target / norm_before

        new_wf = FEMWavefunction(
            mesh=target_mesh,
            basis=target_basis,
            coefficients=c_target,
            mass_matrix_full=s_target,
            energy=source_wf.energy,
            state_index=source_wf.state_index,
            mass=source_wf.mass,
            hbar=source_wf.hbar,
            residual=0.0
        )

        # Estimate continuous L2 discrepancy on the finer union of quadrature points
        eval_mesh = target_mesh if target_mesh.num_elements >= src_mesh.num_elements else src_mesh
        l2_sq = float(np.real(FEMQuadratureEngine.integrate_mesh(
            lambda x_p: np.abs(new_wf.evaluate(x_p) - source_wf.evaluate(x_p)) ** 2,
            eval_mesh,
            order=5
        )))
        report = TransferErrorReport(
            source_norm=src_norm,
            transferred_norm_before_correction=norm_before,
            transferred_norm_after_correction=new_wf.norm,
            norm_drift_before_correction=abs(norm_before - src_norm),
            l2_transfer_error=float(math.sqrt(max(0.0, l2_sq))),
            method_used=f"fem_{method}"
        )
        return new_wf, report

    @staticmethod
    def transfer_grid_wavefunction(
        source_grid: NonUniformGrid,
        psi_source: np.ndarray,
        target_grid: NonUniformGrid,
        method: Literal["cubic", "linear"] = "cubic",
        renormalize: bool = True
    ) -> Tuple[np.ndarray, TransferErrorReport]:
        """
        Transfers a real or complex nodal wavefunction between two `NonUniformGrid`s
        preserving boundary conditions, monitoring norm drift, and estimating L2 error.
        """
        arr = np.asarray(psi_source)
        if arr.shape != (source_grid.num_nodes,):
            raise InvalidGridError(f"psi_source shape {arr.shape} != source_grid.num_nodes ({source_grid.num_nodes}).")
        if not (math.isclose(source_grid.x_min, target_grid.x_min, abs_tol=1e-11)
                and math.isclose(source_grid.x_max, target_grid.x_max, abs_tol=1e-11)):
            raise InvalidGridError("Source and target grids must share the same spatial domain.")

        xs = source_grid.x.astype(np.float64)
        xt = target_grid.x.astype(np.float64)
        src_norm = source_grid.norm(arr)
        is_cplx = np.iscomplexobj(arr)

        if method == "cubic" and xs.size >= 4:
            bc_type = "periodic" if (
                source_grid.boundary_condition == BoundaryCondition.PERIODIC
                and abs(arr[0] - arr[-1]) < 1e-10
            ) else "not-a-knot"
            if is_cplx:
                re = CubicSpline(xs, arr.real, bc_type=bc_type)(xt)
                im = CubicSpline(xs, arr.imag, bc_type=bc_type)(xt)
                psi_t = re + 1j * im
            else:
                psi_t = CubicSpline(xs, arr.astype(np.float64), bc_type=bc_type)(xt)
        elif method == "linear" or xs.size < 4:
            if is_cplx:
                psi_t = np.interp(xt, xs, arr.real) + 1j * np.interp(xt, xs, arr.imag)
            else:
                psi_t = np.interp(xt, xs, arr.astype(np.float64))
        else:
            raise InvalidGridError(f"Unsupported grid transfer method: '{method}'.")

        if target_grid.boundary_condition == BoundaryCondition.DIRICHLET:
            psi_t[0] = 0.0
            psi_t[-1] = 0.0
        elif target_grid.boundary_condition == BoundaryCondition.PERIODIC:
            avg = 0.5 * (psi_t[0] + psi_t[-1])
            psi_t[0] = avg
            psi_t[-1] = avg

        norm_before = target_grid.norm(psi_t)
        if norm_before <= 1e-15:
            raise NormalizationError("Transferred grid wavefunction collapsed to zero norm.")
        if renormalize:
            psi_t = psi_t / norm_before

        # Post-transfer L2 error evaluated on target grid against linear-interpolated source reference
        if is_cplx:
            ref_on_t = np.interp(xt, xs, arr.real) + 1j * np.interp(xt, xs, arr.imag)
        else:
            ref_on_t = np.interp(xt, xs, arr.astype(np.float64))
        l2_err = target_grid.norm(psi_t - ref_on_t)

        report = TransferErrorReport(
            source_norm=src_norm,
            transferred_norm_before_correction=norm_before,
            transferred_norm_after_correction=target_grid.norm(psi_t),
            norm_drift_before_correction=abs(norm_before - src_norm),
            l2_transfer_error=l2_err,
            method_used=f"grid_{method}"
        )
        return psi_t, report
