"""
Local element matrix assembly, sparse global CSR assembly, boundary condition
enforcement (Dirichlet essential, Neumann natural, Periodic DOF tying), and
FEMHamiltonian representation.

Weak formulation:
    K_{ij} = (hbar^2 / 2m) integral( (d phi_i / dx) * (d phi_j / dx) dx )
    V_{ij} = integral( phi_i(x) * V(x) * phi_j(x) dx )
    M_{ij} = integral( phi_i(x) * phi_j(x) dx )
    H = K + V,    H c = E S c  (where S = M is the global SPD mass matrix).
"""

from dataclasses import dataclass
import math
from typing import Callable, Literal, Optional, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import (
    BoundaryConditionError,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.logging_config import emit_numerical_warning
from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.potentials import Potential
from schrodinger.spectral.grid import resolve_hbar
from .mesh import FEMMesh1D
from .basis import LagrangeBasis, get_lagrange_basis
from .quadrature import FEMQuadratureEngine


FEMPotentialLike = Union[Potential, Callable[[np.ndarray], np.ndarray]]


def evaluate_potential_1d(potential: FEMPotentialLike, x: np.ndarray) -> np.ndarray:
    """Evaluates a Potential instance or callable on arbitrary quadrature coordinate arrays."""
    if isinstance(potential, Potential):
        if potential.__class__.__name__ == "InfiniteSquareWell":
            left = potential.center - potential.width / 2.0
            right = potential.center + potential.width / 2.0
            vals = np.where((x >= left - 1e-12) & (x <= right + 1e-12), 0.0, np.inf)
        else:
            vals = potential.evaluate(x) if hasattr(potential, "evaluate") else potential(x)
    elif callable(potential):
        vals = potential(x)
    else:
        raise InvalidPotentialError(f"Unsupported FEM potential type: {type(potential)}.")
    arr = np.asarray(vals)
    if arr.shape != x.shape:
        arr = np.broadcast_to(arr, x.shape).copy()
    if not np.all(np.isfinite(arr)):
        raise InvalidPotentialError("Potential evaluated to NaN or Inf at FEM quadrature points.")
    return arr


@dataclass
class LocalElementMatrices:
    """Local element matrices (mass, kinetic stiffness, potential, Hamiltonian)."""
    element_index: int
    mass: np.ndarray
    kinetic: np.ndarray
    potential: np.ndarray
    hamiltonian: np.ndarray


class FEMElementMatrixAssembler:
    """Computes local 1D element matrices M_e, K_e, V_e, and H_e = K_e + V_e."""

    def __init__(
        self,
        basis: LagrangeBasis,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        quadrature_order: Optional[int] = None
    ):
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"Particle mass must be finite and > 0. Received: {mass}.")
        self.basis = basis
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        self.kinetic_prefactor = (self.hbar ** 2) / (2.0 * self.mass)

        q_ord = (
            int(quadrature_order)
            if quadrature_order is not None
            else FEMQuadratureEngine.recommended_order(basis.order, potential_polynomial_degree=4)
        )
        if q_ord < basis.order + 1:
            emit_numerical_warning(
                f"Quadrature order {q_ord} may under-integrate order-{basis.order} FEM basis mass/potential matrices."
            )
        self.rule = FEMQuadratureEngine.get_rule(q_ord)

        # Precompute reference shape values and derivatives at quadrature points (reused for all elements)
        self._phi_q = self.basis.evaluate(self.rule.points)  # shape (Q, n_loc)
        self._dphi_q = self.basis.evaluate_derivative(self.rule.points)  # shape (Q, n_loc)

        # Reference mass and stiffness matrices (scaled per element by J and 1/J respectively)
        w = self.rule.weights
        self._ref_mass = np.einsum("q,qi,qj->ij", w, self._phi_q, self._phi_q)
        self._ref_stiff = np.einsum("q,qi,qj->ij", w, self._dphi_q, self._dphi_q)

    def assemble_element(
        self,
        element_index: int,
        x_a: float,
        x_b: float,
        potential: FEMPotentialLike,
        allow_complex_potential: bool = False
    ) -> LocalElementMatrices:
        """Assembles exact local M_e, K_e, V_e, and H_e on [x_a, x_b]."""
        jac = self.basis.jacobian(x_a, x_b)
        x_q = self.basis.map_to_global(self.rule.points, x_a, x_b)
        v_q = evaluate_potential_1d(potential, x_q)

        is_complex = bool(np.iscomplexobj(v_q) and np.max(np.abs(np.imag(v_q))) > 1e-14)
        if is_complex and not allow_complex_potential:
            raise InvalidPotentialError(
                "Complex-valued potential breaks Hamiltonian Hermiticity. "
                "Set allow_complex_potential=True only for explicitly non-Hermitian models."
            )

        m_loc = jac * self._ref_mass
        k_loc = (self.kinetic_prefactor / jac) * self._ref_stiff
        v_eval = v_q if is_complex else np.real(v_q)
        v_loc = jac * np.einsum("q,q,qi,qj->ij", self.rule.weights, v_eval, self._phi_q, self._phi_q)
        h_loc = k_loc + v_loc
        return LocalElementMatrices(
            element_index=element_index,
            mass=m_loc,
            kinetic=k_loc,
            potential=v_loc,
            hamiltonian=h_loc
        )

    def assemble_all_vectorized(
        self,
        mesh: FEMMesh1D,
        potential: FEMPotentialLike,
        allow_complex_potential: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Vectorized batch assembly of local mass, kinetic, and potential tensors
        of shape (E, n_loc, n_loc) across all mesh elements in a single NumPy pass.
        """
        verts = mesh.vertices.astype(np.float64)
        x_a = verts[:-1]
        x_b = verts[1:]
        jac = 0.5 * (x_b - x_a)  # shape (E,)

        # Quadrature physical coordinates: shape (E, Q)
        x_q = jac[:, None] * self.rule.points[None, :] + 0.5 * (x_a + x_b)[:, None]
        v_q = evaluate_potential_1d(potential, x_q)

        is_complex = bool(np.iscomplexobj(v_q) and np.max(np.abs(np.imag(v_q))) > 1e-14)
        if is_complex and not allow_complex_potential:
            raise InvalidPotentialError(
                "Complex-valued potential breaks Hamiltonian Hermiticity. "
                "Set allow_complex_potential=True only for explicitly non-Hermitian models."
            )
        v_eval = v_q if is_complex else np.real(v_q)

        m_all = jac[:, None, None] * self._ref_mass[None, :, :]
        k_all = (self.kinetic_prefactor / jac)[:, None, None] * self._ref_stiff[None, :, :]
        v_all = np.einsum(
            "e,q,eq,qi,qj->eij",
            jac,
            self.rule.weights,
            v_eval,
            self._phi_q,
            self._phi_q
        )
        return m_all, k_all, v_all


class FEMGlobalAssembler:
    """Assembles global sparse CSR matrices S (mass), K (kinetic), V (potential), and H = K + V."""

    @staticmethod
    def assemble_sparse(
        mesh: FEMMesh1D,
        element_assembler: FEMElementMatrixAssembler,
        potential: FEMPotentialLike,
        allow_complex_potential: bool = False
    ) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        if mesh.order != element_assembler.basis.order:
            raise HamiltonianConstructionError(
                f"Mesh order ({mesh.order}) does not match basis order ({element_assembler.basis.order})."
            )
        m_all, k_all, v_all = element_assembler.assemble_all_vectorized(
            mesh, potential, allow_complex_potential=allow_complex_potential
        )
        conn = mesh.connectivity.table  # (E, n_loc)
        n_loc = conn.shape[1]
        n_dofs = mesh.num_nodes

        rows = np.repeat(conn, n_loc, axis=1).ravel()
        cols = np.tile(conn, (1, n_loc)).ravel()

        s_mat = sparse.coo_matrix((m_all.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
        k_mat = sparse.coo_matrix((k_all.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
        v_mat = sparse.coo_matrix((v_all.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
        h_mat = (k_mat + v_mat).tocsr()
        return s_mat, k_mat, v_mat, h_mat


@dataclass
class BoundaryConstraintInfo:
    """Tracks boundary condition type, free DOFs, and prolongation operator P."""
    boundary_condition: BoundaryCondition
    total_dofs: int
    free_dofs: int
    constrained_node_indices: np.ndarray
    prolongation_matrix: sparse.csr_matrix  # Maps reduced free vector c_free -> full DOF vector c_full


class FEMBoundaryConditionManager:
    """
    Applies essential and natural boundary conditions consistently to the FEM weak form:
      - DIRICHLET (essential, psi(a) = psi(b) = 0):
          Eliminates boundary DOFs via restriction P^T H P and P^T S P so no spurious
          penalty/boundary eigenvalues pollute the physical spectrum and S_free stays SPD.
      - NEUMANN (natural, dpsi/dx|_a = dpsi/dx|_b = 0):
          Boundary flux term [phi_i dpsi/dx]_a^b vanishes naturally in the weak form;
          all DOFs remain free (P = I).
      - PERIODIC (essential continuity, psi(a) = psi(b)):
          Identifies right boundary DOF with left boundary DOF via prolongation P
          (c_{N-1} = c_0), preserving exact symmetry/SPD structure for 3-way FDM/Spectral/FEM tests.
    """

    @staticmethod
    def build_constraints(
        mesh: FEMMesh1D,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> BoundaryConstraintInfo:
        n = mesh.num_nodes

        if boundary_condition == BoundaryCondition.DIRICHLET:
            if n <= 2:
                raise BoundaryConditionError(
                    "Dirichlet FEM mesh requires at least 1 interior DOF (num_nodes >= 3)."
                )
            free_idx = np.arange(1, n - 1, dtype=np.int64)
            rows = free_idx
            cols = np.arange(free_idx.size, dtype=np.int64)
            data = np.ones(free_idx.size, dtype=np.float64)
            p_mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, free_idx.size))
            return BoundaryConstraintInfo(
                boundary_condition=boundary_condition,
                total_dofs=n,
                free_dofs=int(free_idx.size),
                constrained_node_indices=mesh.boundary_node_indices,
                prolongation_matrix=p_mat
            )

        if boundary_condition == BoundaryCondition.NEUMANN:
            p_mat = sparse.identity(n, format="csr", dtype=np.float64)
            return BoundaryConstraintInfo(
                boundary_condition=boundary_condition,
                total_dofs=n,
                free_dofs=n,
                constrained_node_indices=np.array([], dtype=np.int64),
                prolongation_matrix=p_mat
            )

        if boundary_condition == BoundaryCondition.PERIODIC:
            if n < 3:
                raise BoundaryConditionError("Periodic FEM mesh requires at least 3 nodes.")
            # Free DOFs are 0 .. n-2; DOF n-1 is tied to DOF 0
            n_free = n - 1
            rows = np.arange(n, dtype=np.int64)
            cols = np.arange(n, dtype=np.int64)
            cols[-1] = 0
            data = np.ones(n, dtype=np.float64)
            p_mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, n_free))
            return BoundaryConstraintInfo(
                boundary_condition=boundary_condition,
                total_dofs=n,
                free_dofs=n_free,
                constrained_node_indices=np.array([n - 1], dtype=np.int64),
                prolongation_matrix=p_mat
            )

        raise BoundaryConditionError(f"Unsupported FEM boundary condition: {boundary_condition}.")

    @staticmethod
    def reduce_matrix(mat: sparse.csr_matrix, constraints: BoundaryConstraintInfo) -> sparse.csr_matrix:
        """Applies Galerkin restriction P^T A P preserving symmetry and positive definiteness."""
        p = constraints.prolongation_matrix
        return (p.T @ mat @ p).tocsr()

    @staticmethod
    def expand_vector(c_free: np.ndarray, constraints: BoundaryConstraintInfo) -> np.ndarray:
        """Maps reduced free-DOF eigenvector back to the full mesh DOF vector c_full = P c_free."""
        return np.asarray(constraints.prolongation_matrix @ c_free)


class FEMHamiltonian:
    """
    Assembled sparse 1D Finite Element Hamiltonian H = K + V and Mass matrix S,
    supporting both full-DOF and boundary-reduced generalized systems H_free c = E S_free c.
    """

    def __init__(
        self,
        mesh: FEMMesh1D,
        potential: FEMPotentialLike,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        quadrature_order: Optional[int] = None,
        allow_complex_potential: bool = False
    ):
        self.mesh = mesh
        self.potential = potential
        self.basis = get_lagrange_basis(mesh.order)
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        self.boundary_condition = boundary_condition

        self.element_assembler = FEMElementMatrixAssembler(
            basis=self.basis,
            mass=self.mass,
            unit_system=self.unit_system,
            hbar=self.hbar,
            quadrature_order=quadrature_order
        )
        self.S_full, self.K_full, self.V_full, self.H_full = FEMGlobalAssembler.assemble_sparse(
            mesh=self.mesh,
            element_assembler=self.element_assembler,
            potential=potential,
            allow_complex_potential=allow_complex_potential
        )
        self.constraints = FEMBoundaryConditionManager.build_constraints(mesh, boundary_condition)
        self.S = FEMBoundaryConditionManager.reduce_matrix(self.S_full, self.constraints)
        self.K = FEMBoundaryConditionManager.reduce_matrix(self.K_full, self.constraints)
        self.V = FEMBoundaryConditionManager.reduce_matrix(self.V_full, self.constraints)
        self.H = FEMBoundaryConditionManager.reduce_matrix(self.H_full, self.constraints)

    @property
    def num_free_dofs(self) -> int:
        return self.constraints.free_dofs

    @property
    def is_hermitian(self) -> bool:
        return self.hermiticity_error() < 1e-11

    def hermiticity_error(self) -> float:
        """Computes max |H - H^dagger| / max(1, max |H|) on the reduced Hamiltonian."""
        diff = self.H - self.H.getH()
        max_diff = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        scale = float(np.max(np.abs(self.H.data))) if self.H.nnz > 0 else 1.0
        return max_diff / max(scale, 1.0)

    def mass_symmetry_error(self) -> float:
        """Computes max |S - S^T| / max(1, max |S|) on the reduced mass matrix."""
        diff = self.S - self.S.T
        max_diff = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        scale = float(np.max(np.abs(self.S.data))) if self.S.nnz > 0 else 1.0
        return max_diff / max(scale, 1.0)

    def potential_min_estimate(self) -> float:
        """Estimates lower bound on V(x) across mesh nodes for shift-invert eigensolver shifts."""
        vals = evaluate_potential_1d(self.potential, self.mesh.node_coordinates.astype(np.float64))
        return float(np.min(np.real(vals)))
