"""
Two-Dimensional Triangular Finite Element Method (FEM) Foundation (v1.2.0).

Scope (explicitly documented):
  - Implements structured and general 2D triangular meshes (`FEMMesh2D`),
    strict geometric validation (rejecting collinear, zero-area, or inverted
    degenerate triangles), P1 linear triangular barycentric shape functions,
    7-point degree-5 symmetric Dunavant/Radon triangle quadrature, sparse CSR
    assembly of the 2D weak formulation:
        (hbar^2 / 2m) integral_Omega grad(phi_i*) . grad(phi_j) dOmega
        + integral_Omega phi_i* V(x, y) phi_j dOmega
        = E integral_Omega phi_i* phi_j dOmega,
    Dirichlet/Neumann boundary condition enforcement, and a generalized sparse
    eigenvalue solver `FEM2DSolver`.
  - Higher-order 2D elements (P2 triangles), unstructured Delaunay meshing,
    adaptive 2D refinement, and 3D FEM are outside Milestone 27 scope.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Callable, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.exceptions import (
    BoundaryConditionError,
    EigenvalueSolverError,
    InvalidGridError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.multidim.potentials import MultiDimensionalPotential
from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.spectral.grid import resolve_hbar
from .mesh import FEMConnectivity, FEMMesh


Potential2DLike = Union[MultiDimensionalPotential, Callable[[np.ndarray, np.ndarray], np.ndarray]]


def _evaluate_potential_2d(potential: Potential2DLike, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if isinstance(potential, MultiDimensionalPotential):
        if potential.dimensions != 2:
            raise InvalidPotentialError(f"Expected 2D potential, received {potential.dimensions}D.")
        if potential.__class__.__name__ == 'InfiniteSquareWell2D':
            vals = np.zeros_like(x, dtype=np.float64)
        else:
            vals = potential.evaluate(x, y) if hasattr(potential, 'evaluate') else potential(x, y)
    elif callable(potential):
        vals = potential(x, y)
    else:
        raise InvalidPotentialError(f"Unsupported 2D FEM potential type: {type(potential)}.")
    arr = np.asarray(vals)
    if arr.shape != x.shape:
        arr = np.broadcast_to(arr, x.shape).copy()
    if not np.all(np.isfinite(arr)):
        raise InvalidPotentialError("2D potential evaluated to NaN or Inf at triangle quadrature points.")
    return arr


@dataclass(frozen=True)
class FEMTriangleElement:
    """Single 2D P1 linear triangular element with counter-clockwise vertex ordering."""
    index: int
    vertex_indices: Tuple[int, int, int]
    area: float
    min_edge: float
    max_edge: float

    @property
    def aspect_ratio(self) -> float:
        return self.max_edge / max(self.min_edge, 1e-15)


class FEMMesh2D(FEMMesh):
    """
    2D triangular finite element mesh for P1 linear Lagrange elements.
    Validates element geometry on construction and rejects degenerate or inverted triangles.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        triangles: np.ndarray,
        boundary_node_indices: Optional[Sequence[int]] = None,
        min_area_tolerance: float = 1e-14
    ):
        pts = np.asarray(nodes, dtype=np.float64)
        tris = np.asarray(triangles, dtype=np.int64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            raise InvalidGridError(f"FEMMesh2D nodes must have shape (N >= 3, 2). Received: {pts.shape}.")
        if not np.all(np.isfinite(pts)):
            raise InvalidGridError("FEMMesh2D node coordinates contain NaN or Inf.")
        if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
            raise InvalidGridError(f"FEMMesh2D triangles must have shape (E >= 1, 3). Received: {tris.shape}.")
        if int(np.min(tris)) < 0 or int(np.max(tris)) >= pts.shape[0]:
            raise InvalidGridError("Triangle vertex index out of bounds for nodes array.")

        # Validate non-degenerate geometry & strictly positive counter-clockwise signed area
        p0 = pts[tris[:, 0]]
        p1 = pts[tris[:, 1]]
        p2 = pts[tris[:, 2]]
        # Reject repeated vertices within any triangle
        if np.any((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 0] == tris[:, 2])):
            raise InvalidGridError("Degenerate triangle detected: repeated vertex index within element.")

        signed_areas = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
        if np.any(np.abs(signed_areas) <= min_area_tolerance):
            bad = int(np.where(np.abs(signed_areas) <= min_area_tolerance)[0][0])
            raise InvalidGridError(
                f"Degenerate triangle element {bad} detected (area={signed_areas[bad]:.3e} <= {min_area_tolerance:.1e})."
            )
        if np.any(signed_areas < 0.0):
            bad = int(np.where(signed_areas < 0.0)[0][0])
            raise InvalidGridError(
                f"Inverted (clockwise) triangle element {bad} detected (signed area={signed_areas[bad]:.3e} < 0). "
                "Vertices must be ordered counter-clockwise."
            )

        pts.setflags(write=False)
        tris.setflags(write=False)
        signed_areas.setflags(write=False)

        self._nodes = pts
        self._triangles = tris
        self._areas = signed_areas
        self._connectivity = FEMConnectivity(tris, num_nodes=pts.shape[0])

        if boundary_node_indices is not None:
            b_idx = np.unique(np.asarray(boundary_node_indices, dtype=np.int64))
        else:
            b_idx = self._detect_boundary_nodes(tris)
        b_idx.setflags(write=False)
        self._boundary_indices = b_idx

    @staticmethod
    def _detect_boundary_nodes(triangles: np.ndarray) -> np.ndarray:
        """Identifies topological boundary edges (shared by exactly 1 triangle) and returns their nodes."""
        edge_counts = {}
        for t in triangles:
            for u, v in ((int(t[0]), int(t[1])), (int(t[1]), int(t[2])), (int(t[2]), int(t[0]))):
                key = (u, v) if u < v else (v, u)
                edge_counts[key] = edge_counts.get(key, 0) + 1
        b_nodes = set()
        for (u, v), count in edge_counts.items():
            if count == 1:
                b_nodes.add(u)
                b_nodes.add(v)
        return np.array(sorted(b_nodes), dtype=np.int64)

    @classmethod
    def structured_rectangle(
        cls,
        x_bounds: Tuple[float, float],
        y_bounds: Tuple[float, float],
        nx: int,
        ny: int
    ) -> "FEMMesh2D":
        """
        Builds a uniform counter-clockwise P1 triangular mesh on [x_min, x_max] x [y_min, y_max]
        by splitting each of the nx * ny rectangles into 2 triangles (2 * nx * ny elements total).
        """
        if nx < 2 or ny < 2:
            raise InvalidGridError(f"structured_rectangle requires nx >= 2 and ny >= 2. Received: ({nx}, {ny}).")
        x0, x1 = float(x_bounds[0]), float(x_bounds[1])
        y0, y1 = float(y_bounds[0]), float(y_bounds[1])
        if x1 <= x0 or y1 <= y0:
            raise InvalidGridError(f"Invalid 2D rectangle bounds: x={x_bounds}, y={y_bounds}.")

        xs = np.linspace(x0, x1, int(nx) + 1)
        ys = np.linspace(y0, y1, int(ny) + 1)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        nodes = np.column_stack([xx.ravel(), yy.ravel()])

        n_y_pts = int(ny) + 1
        tris = []
        for i in range(int(nx)):
            for j in range(int(ny)):
                v00 = i * n_y_pts + j
                v10 = (i + 1) * n_y_pts + j
                v01 = i * n_y_pts + (j + 1)
                v11 = (i + 1) * n_y_pts + (j + 1)
                # Both triangles strictly counter-clockwise
                tris.append([v00, v10, v11])
                tris.append([v00, v11, v01])

        b_nodes = []
        for i in range(int(nx) + 1):
            for j in range(int(ny) + 1):
                if i == 0 or i == int(nx) or j == 0 or j == int(ny):
                    b_nodes.append(i * n_y_pts + j)

        return cls(nodes=nodes, triangles=np.asarray(tris, dtype=np.int64), boundary_node_indices=b_nodes)

    @property
    def dimension(self) -> int:
        return 2

    @property
    def nodes(self) -> np.ndarray:
        return self._nodes

    @property
    def triangles(self) -> np.ndarray:
        return self._triangles

    @property
    def areas(self) -> np.ndarray:
        return self._areas

    @property
    def total_area(self) -> float:
        return float(np.sum(self._areas))

    @property
    def num_nodes(self) -> int:
        return int(self._nodes.shape[0])

    @property
    def num_elements(self) -> int:
        return int(self._triangles.shape[0])

    @property
    def boundary_node_indices(self) -> np.ndarray:
        return self._boundary_indices

    @property
    def connectivity(self) -> FEMConnectivity:
        return self._connectivity

    def element_info(self, index: int) -> FEMTriangleElement:
        tri = self._triangles[index]
        p = self._nodes[tri]
        e01 = float(np.linalg.norm(p[1] - p[0]))
        e12 = float(np.linalg.norm(p[2] - p[1]))
        e20 = float(np.linalg.norm(p[0] - p[2]))
        return FEMTriangleElement(
            index=index,
            vertex_indices=(int(tri[0]), int(tri[1]), int(tri[2])),
            area=float(self._areas[index]),
            min_edge=min(e01, e12, e20),
            max_edge=max(e01, e12, e20)
        )


class P1TriangleBasis:
    """
    2D Linear Lagrange (P1) barycentric shape functions on triangles with
    7-point degree-5 symmetric Dunavant/Radon triangle quadrature.
    """

    # 7-point degree-5 symmetric quadrature on reference triangle (sum of weights == 1.0)
    _S15 = math.sqrt(15.0)
    _A1 = (6.0 - _S15) / 21.0
    _B1 = (9.0 + 2.0 * _S15) / 21.0
    _W1 = (155.0 - _S15) / 1200.0
    _A2 = (6.0 + _S15) / 21.0
    _B2 = (9.0 - 2.0 * _S15) / 21.0
    _W2 = (155.0 + _S15) / 1200.0

    QUAD_BARYCENTRIC = np.array([
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [_B1, _A1, _A1],
        [_A1, _B1, _A1],
        [_A1, _A1, _B1],
        [_B2, _A2, _A2],
        [_A2, _B2, _A2],
        [_A2, _A2, _B2]
    ], dtype=np.float64)

    QUAD_WEIGHTS = np.array([9.0 / 40.0, _W1, _W1, _W1, _W2, _W2, _W2], dtype=np.float64)

    @staticmethod
    def gradients(vertices: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Computes constant shape-function gradients grad(lambda_i) of shape (3, 2)
        and positive triangle area A for vertices of shape (3, 2).
        """
        v = np.asarray(vertices, dtype=np.float64)
        x0, y0 = v[0]
        x1, y1 = v[1]
        x2, y2 = v[2]
        two_area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if two_area <= 1e-14:
            raise InvalidGridError(f"Degenerate or inverted triangle (2*Area = {two_area:.3e}).")
        grads = np.array([
            [y1 - y2, x2 - x1],
            [y2 - y0, x0 - x2],
            [y0 - y1, x1 - x0]
        ], dtype=np.float64) / two_area
        return grads, 0.5 * two_area

    @staticmethod
    def local_mass_matrix(area: float) -> np.ndarray:
        """Exact P1 triangle mass matrix M_{ij} = (Area / 12) * (1 + delta_{ij})."""
        return (area / 12.0) * (np.ones((3, 3), dtype=np.float64) + np.eye(3, dtype=np.float64))

    @classmethod
    def local_stiffness_matrix(cls, vertices: np.ndarray, kinetic_prefactor: float) -> np.ndarray:
        """Exact P1 triangle kinetic stiffness matrix K_{ij} = (hbar^2 / 2m) * Area * (grad_i . grad_j)."""
        grads, area = cls.gradients(vertices)
        return (kinetic_prefactor * area) * (grads @ grads.T)

    @classmethod
    def local_potential_matrix(cls, vertices: np.ndarray, potential: Potential2DLike) -> np.ndarray:
        """Degree-5 quadrature local potential matrix V_{ij} = integral_T lambda_i V(x, y) lambda_j dA."""
        _, area = cls.gradients(vertices)
        # Physical quadrature coordinates: shape (7, 2)
        phys_q = cls.QUAD_BARYCENTRIC @ vertices
        v_q = np.real(_evaluate_potential_2d(potential, phys_q[:, 0], phys_q[:, 1]))
        b = cls.QUAD_BARYCENTRIC  # phi_i at quadrature points == barycentric coords
        return area * np.einsum("q,q,qi,qj->ij", cls.QUAD_WEIGHTS, v_q, b, b)


class FEM2DAssembler:
    """Vectorized sparse CSR assembly of 2D P1 triangular mass S, kinetic K, potential V, and H = K + V."""

    @staticmethod
    def assemble_sparse(
        mesh: FEMMesh2D,
        potential: Potential2DLike,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ) -> Tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        kin_pre = (hb ** 2) / (2.0 * float(mass))

        tris = mesh.triangles  # (E, 3)
        verts = mesh.nodes[tris]  # (E, 3, 2)
        areas = mesh.areas  # (E,)
        two_a = 2.0 * areas

        x0, y0 = verts[:, 0, 0], verts[:, 0, 1]
        x1, y1 = verts[:, 1, 0], verts[:, 1, 1]
        x2, y2 = verts[:, 2, 0], verts[:, 2, 1]

        # Vectorized gradients: shape (E, 3, 2)
        grads = np.empty((mesh.num_elements, 3, 2), dtype=np.float64)
        grads[:, 0, 0] = (y1 - y2) / two_a
        grads[:, 0, 1] = (x2 - x1) / two_a
        grads[:, 1, 0] = (y2 - y0) / two_a
        grads[:, 1, 1] = (x0 - x2) / two_a
        grads[:, 2, 0] = (y0 - y1) / two_a
        grads[:, 2, 1] = (x1 - x0) / two_a

        # Local stiffness and mass tensors: shape (E, 3, 3)
        k_all = (kin_pre * areas)[:, None, None] * np.einsum("eid,ejd->eij", grads, grads)
        ref_m = (np.ones((3, 3), dtype=np.float64) + np.eye(3, dtype=np.float64)) / 12.0
        m_all = areas[:, None, None] * ref_m[None, :, :]

        # Vectorized 7-point potential integration: phys_q shape (E, 7, 2)
        b = P1TriangleBasis.QUAD_BARYCENTRIC
        w = P1TriangleBasis.QUAD_WEIGHTS
        phys_q = np.einsum("qi,eid->eqd", b, verts)
        v_q = np.real(_evaluate_potential_2d(potential, phys_q[:, :, 0], phys_q[:, :, 1]))
        v_all = np.einsum("e,q,eq,qi,qj->eij", areas, w, v_q, b, b)

        rows = np.repeat(tris, 3, axis=1).ravel()
        cols = np.tile(tris, (1, 3)).ravel()
        n = mesh.num_nodes

        s_mat = sparse.coo_matrix((m_all.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        k_mat = sparse.coo_matrix((k_all.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        v_mat = sparse.coo_matrix((v_all.ravel(), (rows, cols)), shape=(n, n)).tocsr()
        h_mat = (k_mat + v_mat).tocsr()
        return s_mat, k_mat, v_mat, h_mat


@dataclass
class FEM2DEigenvalueResult:
    """Solution bundle for the 2D P1 triangular FEM foundation solver."""
    mesh: FEMMesh2D
    energies: np.ndarray
    eigenvectors: np.ndarray  # Shape (num_states, num_nodes), S-normalized
    residuals: np.ndarray
    max_residual: float
    max_normalization_error: float
    num_free_dofs: int
    elapsed_seconds: float
    boundary_condition: BoundaryCondition


class FEM2DSolver:
    """Generalized sparse eigensolver for the 2D P1 triangular FEM foundation."""

    @staticmethod
    def solve(
        mesh: FEMMesh2D,
        potential: Potential2DLike,
        num_eigenvalues: int = 4,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        tolerance: float = 1e-9,
        seed: int = 42
    ) -> FEM2DEigenvalueResult:
        if boundary_condition not in (BoundaryCondition.DIRICHLET, BoundaryCondition.NEUMANN):
            raise BoundaryConditionError(
                f"FEM2DSolver foundation supports DIRICHLET or NEUMANN BCs. Received: {boundary_condition}."
            )
        t0 = time.perf_counter()
        s_full, _, _, h_full = FEM2DAssembler.assemble_sparse(
            mesh, potential, mass=mass, unit_system=unit_system, hbar=hbar
        )
        n = mesh.num_nodes

        if boundary_condition == BoundaryCondition.DIRICHLET:
            mask = np.ones(n, dtype=bool)
            mask[mesh.boundary_node_indices] = False
            free_idx = np.where(mask)[0]
            if free_idx.size < num_eigenvalues:
                raise EigenvalueSolverError(
                    f"Requested {num_eigenvalues} states but 2D mesh has only {free_idx.size} interior DOFs."
                )
            p_mat = sparse.csr_matrix(
                (np.ones(free_idx.size), (free_idx, np.arange(free_idx.size))),
                shape=(n, free_idx.size)
            )
        else:
            p_mat = sparse.identity(n, format="csr", dtype=np.float64)

        h_free = (p_mat.T @ h_full @ p_mat).tocsc()
        s_free = (p_mat.T @ s_full @ p_mat).tocsc()
        n_free = h_free.shape[0]
        k = int(num_eigenvalues)

        v_min = float(np.min(np.real(_evaluate_potential_2d(potential, mesh.nodes[:, 0], mesh.nodes[:, 1]))))
        sigma = v_min - 1.0

        if n_free <= 180 or k >= n_free - 2:
            evals, evecs = linalg.eigh(h_free.toarray(), s_free.toarray(), subset_by_index=(0, k - 1))
        else:
            rng = np.random.default_rng(seed)
            v0 = rng.standard_normal(n_free)
            evals, evecs = eigsh(
                h_free, k=k, M=s_free, sigma=sigma, which="LM",
                tol=tolerance, ncv=min(n_free, max(2 * k + 15, 25)), v0=v0
            )
            order = np.argsort(np.real(evals))
            evals = np.real(evals[order])
            evecs = evecs[:, order]

        full_vecs = np.zeros((k, n), dtype=np.float64)
        residuals = np.zeros(k, dtype=np.float64)
        max_norm_err = 0.0

        for idx in range(k):
            c_f = np.real(evecs[:, idx])
            nrm = math.sqrt(max(float(c_f @ (s_free @ c_f)), 1e-15))
            c_f = c_f / nrm
            if c_f[int(np.argmax(np.abs(c_f)))] < 0:
                c_f = -c_f
            sc_nrm = max(float(np.linalg.norm(s_free @ c_f)), 1e-15)
            res = float(np.linalg.norm(h_free @ c_f - evals[idx] * (s_free @ c_f)) / (sc_nrm * max(abs(float(evals[idx])), 1.0)))
            residuals[idx] = res
            c_full = np.asarray(p_mat @ c_f).ravel()
            full_vecs[idx] = c_full
            max_norm_err = max(max_norm_err, abs(math.sqrt(max(float(c_full @ (s_full @ c_full)), 0.0)) - 1.0))

        return FEM2DEigenvalueResult(
            mesh=mesh,
            energies=np.asarray(evals, dtype=np.float64),
            eigenvectors=full_vecs,
            residuals=residuals,
            max_residual=float(np.max(residuals)),
            max_normalization_error=float(max_norm_err),
            num_free_dofs=n_free,
            elapsed_seconds=float(time.perf_counter() - t0),
            boundary_condition=boundary_condition
        )
