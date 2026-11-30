"""
Finite Element Mesh Engine supporting uniform, non-uniform, graded, and locally
refined 1D interval meshes with P1/P2 degree-of-freedom connectivity and
interoperability with `SpatialGrid`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from schrodinger.numerical.grid import BoundaryCondition, Precision, SpatialGrid


@dataclass(frozen=True)
class FEMNode:
    """Single geometric or degree-of-freedom node in an FEM mesh."""
    index: int
    coordinates: Tuple[float, ...]
    is_boundary: bool = False
    boundary_tag: Optional[str] = None


@dataclass(frozen=True)
class FEMElement:
    """Single finite element connecting global DOF indices."""
    index: int
    node_indices: Tuple[int, ...]
    measure: float  # Length in 1D, Area in 2D
    order: int = 1


class FEMConnectivity:
    """
    Stores element-to-DOF connectivity matrix of shape (num_elements, dofs_per_element)
    and provides fast node-to-element lookup for sparse assembly and point queries.
    """

    def __init__(self, element_dofs: np.ndarray, num_nodes: int):
        arr = np.asarray(element_dofs, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
            raise InvalidGridError(
                f"Connectivity table must be 2D with shape (num_elements >= 1, dofs >= 2). Received: {arr.shape}."
            )
        if int(np.min(arr)) < 0 or int(np.max(arr)) >= int(num_nodes):
            raise InvalidGridError("Connectivity indices out of range for mesh node count.")
        arr.setflags(write=False)
        self._table = arr
        self._num_nodes = int(num_nodes)

    @property
    def table(self) -> np.ndarray:
        return self._table

    @property
    def num_elements(self) -> int:
        return int(self._table.shape[0])

    @property
    def dofs_per_element(self) -> int:
        return int(self._table.shape[1])

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    def element_nodes(self, element_index: int) -> np.ndarray:
        return self._table[element_index]

    def node_to_elements(self) -> Dict[int, Tuple[int, ...]]:
        mapping: Dict[int, list] = {i: [] for i in range(self._num_nodes)}
        for e_idx in range(self.num_elements):
            for n_idx in self._table[e_idx]:
                mapping[int(n_idx)].append(e_idx)
        return {k: tuple(v) for k, v in mapping.items()}


class FEMMesh(ABC):
    """Abstract base class for 1D and 2D finite element meshes."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Spatial dimension of the mesh."""

    @property
    @abstractmethod
    def num_nodes(self) -> int:
        """Total number of global degrees of freedom (nodes)."""

    @property
    @abstractmethod
    def num_elements(self) -> int:
        """Total number of elements."""

    @property
    @abstractmethod
    def boundary_node_indices(self) -> np.ndarray:
        """Sorted 1D array of global boundary node indices."""

    @property
    @abstractmethod
    def connectivity(self) -> FEMConnectivity:
        """Element-to-global-DOF connectivity table."""


class FEMMesh1D(FEMMesh):
    """
    1D interval finite element mesh supporting arbitrary non-uniform vertex layouts
    and Lagrange element orders (order=1 for P1 linear, order=2 for P2 quadratic).

    Vertex coordinates x_0 < x_1 < ... < x_E define E elements [x_e, x_{e+1}].
    For P2 elements, midpoint nodes are automatically inserted at (x_e + x_{e+1}) / 2
    so global DOF coordinates remain strictly sorted and C^0 continuous across elements.
    """

    def __init__(
        self,
        vertices: Sequence[float],
        order: int = 1,
        precision: Precision = Precision.FLOAT64
    ):
        if order not in (1, 2):
            raise InvalidPhysicalParameterError(
                f"FEMMesh1D currently supports Lagrange order 1 (P1) or 2 (P2). Received: {order}."
            )
        dtype = np.float64 if precision == Precision.FLOAT64 else np.float32
        v = np.asarray(vertices, dtype=np.float64)
        if v.ndim != 1 or v.size < 2:
            raise InvalidGridError("FEMMesh1D requires a 1D sequence of at least 2 vertex coordinates.")
        if not np.all(np.isfinite(v)):
            raise InvalidGridError("Mesh vertex coordinates must be finite.")

        diffs = np.diff(v)
        if np.any(diffs <= 0.0):
            raise InvalidGridError(
                "Mesh vertices must be strictly increasing (zero-length or inverted elements detected)."
            )

        self._order = int(order)
        self._precision = precision
        self._dtype = dtype
        self._vertices = v.astype(dtype, copy=True)
        self._vertices.setflags(write=False)

        self._element_lengths = diffs.astype(dtype, copy=True)
        self._element_lengths.setflags(write=False)
        self._num_elements = int(v.size - 1)

        # Construct global DOF coordinates and element-to-DOF connectivity
        if self._order == 1:
            dof_coords = v.copy()
            conn = np.column_stack([
                np.arange(self._num_elements, dtype=np.int64),
                np.arange(1, self._num_elements + 1, dtype=np.int64)
            ])
        else:
            # P2: global DOFs alternate [v_0, m_0, v_1, m_1, ..., m_{E-1}, v_E]
            n_dofs = 2 * self._num_elements + 1
            dof_coords = np.empty(n_dofs, dtype=np.float64)
            dof_coords[0::2] = v
            dof_coords[1::2] = 0.5 * (v[:-1] + v[1:])
            e_idx = np.arange(self._num_elements, dtype=np.int64)
            conn = np.column_stack([2 * e_idx, 2 * e_idx + 1, 2 * e_idx + 2])

        self._nodes_coords = dof_coords.astype(dtype, copy=True)
        self._nodes_coords.setflags(write=False)
        self._connectivity = FEMConnectivity(conn, num_nodes=self._nodes_coords.size)

        self._boundary_indices = np.array([0, self._nodes_coords.size - 1], dtype=np.int64)
        self._boundary_indices.setflags(write=False)

    @property
    def dimension(self) -> int:
        return 1

    @property
    def order(self) -> int:
        return self._order

    @property
    def precision(self) -> Precision:
        return self._precision

    @property
    def x_min(self) -> float:
        return float(self._vertices[0])

    @property
    def x_max(self) -> float:
        return float(self._vertices[-1])

    @property
    def domain_length(self) -> float:
        return float(self._vertices[-1] - self._vertices[0])

    @property
    def vertices(self) -> np.ndarray:
        return self._vertices

    @property
    def node_coordinates(self) -> np.ndarray:
        """All global DOF coordinates (identical to vertices for P1; includes midpoints for P2)."""
        return self._nodes_coords

    @property
    def x(self) -> np.ndarray:
        return self._nodes_coords

    @property
    def num_vertices(self) -> int:
        return int(self._vertices.size)

    @property
    def num_nodes(self) -> int:
        return int(self._nodes_coords.size)

    @property
    def num_elements(self) -> int:
        return self._num_elements

    @property
    def element_lengths(self) -> np.ndarray:
        return self._element_lengths

    @property
    def h_min(self) -> float:
        return float(np.min(self._element_lengths))

    @property
    def h_max(self) -> float:
        return float(np.max(self._element_lengths))

    @property
    def mesh_grading_ratio(self) -> float:
        return float(self.h_max / max(self.h_min, 1e-15))

    @property
    def is_uniform(self) -> bool:
        return bool(np.allclose(self._element_lengths, self._element_lengths[0], rtol=1e-10, atol=1e-12))

    @property
    def boundary_node_indices(self) -> np.ndarray:
        return self._boundary_indices

    @property
    def left_boundary_node(self) -> int:
        return 0

    @property
    def right_boundary_node(self) -> int:
        return self.num_nodes - 1

    @property
    def connectivity(self) -> FEMConnectivity:
        return self._connectivity

    def nodes(self) -> Tuple[FEMNode, ...]:
        last = self.num_nodes - 1
        out = []
        for idx, coord in enumerate(self._nodes_coords):
            tag = "left" if idx == 0 else ("right" if idx == last else None)
            out.append(FEMNode(index=idx, coordinates=(float(coord),), is_boundary=(tag is not None), boundary_tag=tag))
        return tuple(out)

    def elements(self) -> Tuple[FEMElement, ...]:
        table = self._connectivity.table
        return tuple(
            FEMElement(
                index=e,
                node_indices=tuple(int(n) for n in table[e]),
                measure=float(self._element_lengths[e]),
                order=self._order
            )
            for e in range(self._num_elements)
        )

    def element_bounds(self, element_index: int) -> Tuple[float, float]:
        return float(self._vertices[element_index]), float(self._vertices[element_index + 1])

    def locate_elements(self, points: np.ndarray) -> np.ndarray:
        """
        Finds the containing element index for each coordinate in `points` via binary search.
        Raises InvalidGridError if any point lies outside [x_min, x_max].
        """
        pts = np.asarray(points, dtype=np.float64)
        tol = 1e-12 * max(1.0, self.domain_length)
        if np.any(pts < self.x_min - tol) or np.any(pts > self.x_max + tol):
            raise InvalidGridError(
                f"Evaluation points lie outside FEMMesh1D domain [{self.x_min}, {self.x_max}]."
            )
        clipped = np.clip(pts, self.x_min, self.x_max)
        idx = np.searchsorted(self._vertices, clipped, side="right") - 1
        return np.clip(idx, 0, self._num_elements - 1)

    def refine_uniform(self, subdivisions: int = 2) -> "FEMMesh1D":
        """Subdivides every element into `subdivisions` equal sub-elements."""
        if not isinstance(subdivisions, (int, np.integer)) or int(subdivisions) < 2:
            raise InvalidPhysicalParameterError("subdivisions must be an integer >= 2.")
        sub = int(subdivisions)
        pieces = []
        for e in range(self._num_elements):
            a, b = float(self._vertices[e]), float(self._vertices[e + 1])
            seg = np.linspace(a, b, sub + 1)
            pieces.append(seg[:-1] if e < self._num_elements - 1 else seg)
        new_verts = np.concatenate(pieces)
        return FEMMesh1D(new_verts, order=self._order, precision=self._precision)

    def refine_elements(self, element_indices: Sequence[int]) -> "FEMMesh1D":
        """Locally bisects only the specified element indices, producing a graded non-uniform mesh."""
        target = set(int(i) for i in element_indices)
        for idx in target:
            if idx < 0 or idx >= self._num_elements:
                raise InvalidGridError(f"Element index {idx} out of bounds [0, {self._num_elements - 1}].")
        verts = [float(self._vertices[0])]
        for e in range(self._num_elements):
            a, b = float(self._vertices[e]), float(self._vertices[e + 1])
            if e in target:
                verts.append(0.5 * (a + b))
            verts.append(b)
        return FEMMesh1D(verts, order=self._order, precision=self._precision)

    @classmethod
    def from_spatial_grid(cls, grid: SpatialGrid, order: int = 1) -> "FEMMesh1D":
        """Reuses an existing `SpatialGrid` node layout as FEM mesh vertices."""
        return cls(vertices=grid.grid, order=order, precision=grid.precision)

    def to_spatial_grid(
        self,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> SpatialGrid:
        """Converts a uniform FEMMesh1D back into an interoperable `SpatialGrid`."""
        if not self.is_uniform:
            raise InvalidGridError("Non-uniform FEMMesh1D cannot be represented as a uniform SpatialGrid.")
        return SpatialGrid(
            x_min=self.x_min,
            x_max=self.x_max,
            points=self.num_nodes,
            precision=self._precision,
            boundary_condition=boundary_condition
        )


class FEMMeshManager:
    """Factory helpers for uniform, graded, feature-clustered, and multi-region 1D FEM meshes."""

    @staticmethod
    def uniform_1d(
        x_min: float,
        x_max: float,
        num_elements: int,
        order: int = 1,
        precision: Precision = Precision.FLOAT64
    ) -> FEMMesh1D:
        if not isinstance(num_elements, (int, np.integer)) or int(num_elements) < 1:
            raise InvalidGridError(f"num_elements must be an integer >= 1. Received: {num_elements}.")
        if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
            raise InvalidGridError(f"Invalid domain bounds: ({x_min}, {x_max}).")
        verts = np.linspace(float(x_min), float(x_max), int(num_elements) + 1)
        return FEMMesh1D(verts, order=order, precision=precision)

    @staticmethod
    def clustered_1d(
        x_min: float,
        x_max: float,
        num_elements: int,
        focus_points: Sequence[float],
        clustering_strength: float = 3.0,
        order: int = 1,
        precision: Precision = Precision.FLOAT64
    ) -> FEMMesh1D:
        """
        Generates a smooth non-uniform 1D mesh with higher element density near `focus_points`
        (e.g., potential well walls, barrier interfaces, or double-well minima).
        Guarantees exact vertex placement at every in-domain focus point.
        """
        if not isinstance(num_elements, (int, np.integer)) or int(num_elements) < 2:
            raise InvalidGridError("clustered_1d requires num_elements >= 2.")
        if not math.isfinite(clustering_strength) or clustering_strength <= 0.0:
            raise InvalidPhysicalParameterError("clustering_strength must be > 0.")

        a, b = float(x_min), float(x_max)
        length = b - a
        sigma = length / (4.0 * clustering_strength)
        valid_focus = sorted(float(p) for p in focus_points if a < float(p) < b)

        # Build smooth density monitor w(x) = 1 + sum clustering_strength * exp(-(x - f)^2 / (2 sigma^2))
        fine_x = np.linspace(a, b, 2001)
        weight = np.ones_like(fine_x)
        for fp in valid_focus:
            weight += clustering_strength * np.exp(-0.5 * ((fine_x - fp) / sigma) ** 2)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (weight[:-1] + weight[1:]) * np.diff(fine_x))])
        cdf /= cdf[-1]

        targets = np.linspace(0.0, 1.0, int(num_elements) + 1)
        verts = np.interp(targets, cdf, fine_x)
        verts[0], verts[-1] = a, b

        # Snap nearest interior vertices to exact focus points (avoids splitting discontinuities inside elements)
        for fp in valid_focus:
            interior_idx = int(np.argmin(np.abs(verts[1:-1] - fp))) + 1
            verts[interior_idx] = fp

        # Remove any accidental near-duplicates and re-sort
        verts = np.unique(np.round(verts, 12))
        verts[0], verts[-1] = a, b
        return FEMMesh1D(verts, order=order, precision=precision)

    @staticmethod
    def piecewise_1d(
        breakpoints: Sequence[float],
        elements_per_region: Sequence[int],
        order: int = 1,
        precision: Precision = Precision.FLOAT64
    ) -> FEMMesh1D:
        """
        Constructs a multi-region mesh with exact vertices at `breakpoints` (ideal for
        finite square wells, barriers, and step potentials so discontinuities align with
        element boundaries).
        """
        bp = [float(x) for x in breakpoints]
        if len(bp) < 2 or len(elements_per_region) != len(bp) - 1:
            raise InvalidGridError("len(elements_per_region) must equal len(breakpoints) - 1.")
        pieces = []
        for i, n_el in enumerate(elements_per_region):
            if int(n_el) < 1 or bp[i + 1] <= bp[i]:
                raise InvalidGridError("Breakpoints must be strictly increasing with >= 1 element per region.")
            seg = np.linspace(bp[i], bp[i + 1], int(n_el) + 1)
            pieces.append(seg[:-1] if i < len(elements_per_region) - 1 else seg)
        return FEMMesh1D(np.concatenate(pieces), order=order, precision=precision)
