"""
Non-uniform spatial grid engine, adaptive refinement-level grid tracking,
grid quality analysis, and explicit Fourier-spectral compatibility guards.
"""

from dataclasses import dataclass
import math
from typing import Callable, Dict, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import (
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError
)
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.numerical.grid import BoundaryCondition, Precision, SpatialGrid
from schrodinger.spectral.grid import FourierGrid


@dataclass(frozen=True)
class GridNode:
    """Single node in a 1D non-uniform or adaptive grid."""
    index: int
    x: float
    dual_weight: float
    is_boundary: bool = False
    boundary_tag: Optional[str] = None
    protected: bool = False


@dataclass(frozen=True)
class GridCell:
    """Single cell/interval [x_left, x_right] in a 1D non-uniform or adaptive grid."""
    index: int
    left_node: int
    right_node: int
    x_left: float
    x_right: float
    length: float
    center: float
    refinement_level: int = 0


@dataclass(frozen=True)
class GridQualityReport:
    """Comprehensive spacing and grading quality metrics for a 1D grid."""
    num_nodes: int
    num_cells: int
    domain_length: float
    h_min: float
    h_max: float
    h_mean: float
    global_grading_ratio: float
    max_adjacent_ratio: float
    is_uniform: bool
    is_2_to_1_balanced: bool
    max_refinement_level: int
    warnings: Tuple[str, ...]


class GridQualityAnalyzer:
    """Evaluates local spacing smoothness, 2:1 balance, and numerical conditioning risks."""

    @staticmethod
    def analyze(
        grid: "NonUniformGrid",
        max_recommended_adjacent_ratio: float = 2.05,
        max_recommended_global_ratio: float = 1e4
    ) -> GridQualityReport:
        h = grid.cell_lengths
        h_min = float(np.min(h))
        h_max = float(np.max(h))
        h_mean = float(np.mean(h))
        global_ratio = h_max / max(h_min, 1e-15)

        if h.size > 1:
            adj_ratios = np.maximum(h[1:] / np.maximum(h[:-1], 1e-15), h[:-1] / np.maximum(h[1:], 1e-15))
            max_adj = float(np.max(adj_ratios))
        else:
            max_adj = 1.0

        levels = grid.cell_levels if isinstance(grid, AdaptiveGrid) else np.zeros(h.size, dtype=np.int64)
        max_lvl = int(np.max(levels)) if levels.size > 0 else 0
        is_balanced = bool(max_adj <= max_recommended_adjacent_ratio)
        if isinstance(grid, AdaptiveGrid) and levels.size > 1:
            is_balanced = is_balanced and bool(int(np.max(np.abs(np.diff(levels)))) <= 1)

        warns = []
        if max_adj > max_recommended_adjacent_ratio:
            warns.append(
                f"Abrupt adjacent cell size transition detected (max h_(i+1)/h_i = {max_adj:.2f} > 2.0); "
                "enable 2:1 mesh balancing to prevent FDM/FEM conditioning loss."
            )
        if global_ratio > max_recommended_global_ratio:
            warns.append(
                f"Extreme global grading ratio ({global_ratio:.2e}) may increase stiffness condition number."
            )
        if h_min < 1e-9 * max(1.0, grid.domain_length):
            warns.append(f"Very small element size h_min={h_min:.2e} approaches floating-point spacing limits.")

        return GridQualityReport(
            num_nodes=grid.num_nodes,
            num_cells=grid.num_cells,
            domain_length=grid.domain_length,
            h_min=h_min,
            h_max=h_max,
            h_mean=h_mean,
            global_grading_ratio=float(global_ratio),
            max_adjacent_ratio=max_adj,
            is_uniform=grid.is_uniform,
            is_2_to_1_balanced=is_balanced,
            max_refinement_level=max_lvl,
            warnings=tuple(warns)
        )


class NonUniformGrid:
    """
    Reusable 1D non-uniform spatial grid supporting arbitrary strictly increasing node
    placements, dual-cell quadrature weights, quality analysis, and conversion to
    `SpatialGrid` (when uniform) and `FEMMesh1D` (always).
    """

    def __init__(
        self,
        nodes: Sequence[float],
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64,
        protected_nodes: Optional[Sequence[float]] = None
    ):
        pts = np.asarray(nodes, dtype=np.float64)
        if pts.ndim != 1 or pts.size < 3:
            raise InvalidGridError("NonUniformGrid requires a 1D array of at least 3 strictly increasing nodes.")
        if not np.all(np.isfinite(pts)):
            raise InvalidGridError("NonUniformGrid node coordinates must be finite.")
        diffs = np.diff(pts)
        if np.any(diffs <= 0.0):
            raise InvalidGridError("NonUniformGrid nodes must be strictly increasing with positive spacing.")

        dtype = np.float64 if precision == Precision.FLOAT64 else np.float32
        self._precision = precision
        self._boundary_condition = boundary_condition
        self._x = pts.astype(dtype, copy=True)
        self._x.setflags(write=False)

        self._h = diffs.astype(dtype, copy=True)
        self._h.setflags(write=False)

        # Dual-cell (control-volume) weights: w_0 = h_0/2, w_i = (h_{i-1}+h_i)/2, w_{N-1} = h_{N-2}/2
        w = np.empty(pts.size, dtype=np.float64)
        w[0] = 0.5 * diffs[0]
        w[-1] = 0.5 * diffs[-1]
        w[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
        self._dual_weights = w.astype(dtype, copy=True)
        self._dual_weights.setflags(write=False)

        self._boundary_indices = np.array([0, pts.size - 1], dtype=np.int64)
        self._boundary_indices.setflags(write=False)

        # Track protected coordinates (e.g., potential discontinuities that coarsening must never erase)
        prot = {float(pts[0]), float(pts[-1])}
        if protected_nodes is not None:
            for p in protected_nodes:
                pf = float(p)
                if pts[0] <= pf <= pts[-1]:
                    prot.add(pf)
        self._protected_coords: Tuple[float, ...] = tuple(sorted(prot))

    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def grid(self) -> np.ndarray:
        """Compatibility alias matching `SpatialGrid.grid`."""
        return self._x

    @property
    def points(self) -> int:
        return int(self._x.size)

    @property
    def num_nodes(self) -> int:
        return int(self._x.size)

    @property
    def num_cells(self) -> int:
        return int(self._h.size)

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    @property
    def domain_length(self) -> float:
        return float(self._x[-1] - self._x[0])

    @property
    def cell_lengths(self) -> np.ndarray:
        return self._h

    @property
    def cell_centers(self) -> np.ndarray:
        return 0.5 * (self._x[:-1] + self._x[1:])

    @property
    def dual_weights(self) -> np.ndarray:
        return self._dual_weights

    @property
    def h_min(self) -> float:
        return float(np.min(self._h))

    @property
    def h_max(self) -> float:
        return float(np.max(self._h))

    @property
    def is_uniform(self) -> bool:
        return bool(np.allclose(self._h, self._h[0], rtol=1e-10, atol=1e-12))

    @property
    def boundary_condition(self) -> BoundaryCondition:
        return self._boundary_condition

    @property
    def precision(self) -> Precision:
        return self._precision

    @property
    def boundary_node_indices(self) -> np.ndarray:
        return self._boundary_indices

    @property
    def protected_coordinates(self) -> Tuple[float, ...]:
        return self._protected_coords

    def is_node_protected(self, node_index: int, tolerance: float = 1e-9) -> bool:
        if node_index == 0 or node_index == self.num_nodes - 1:
            return True
        coord = float(self._x[node_index])
        return any(abs(coord - p) <= tolerance * max(1.0, self.domain_length) for p in self._protected_coords)

    def nodes(self) -> Tuple[GridNode, ...]:
        last = self.num_nodes - 1
        out = []
        for idx, coord in enumerate(self._x):
            tag = "left" if idx == 0 else ("right" if idx == last else None)
            out.append(
                GridNode(
                    index=idx,
                    x=float(coord),
                    dual_weight=float(self._dual_weights[idx]),
                    is_boundary=(tag is not None),
                    boundary_tag=tag,
                    protected=self.is_node_protected(idx)
                )
            )
        return tuple(out)

    def cells(self) -> Tuple[GridCell, ...]:
        return tuple(
            GridCell(
                index=i,
                left_node=i,
                right_node=i + 1,
                x_left=float(self._x[i]),
                x_right=float(self._x[i + 1]),
                length=float(self._h[i]),
                center=float(0.5 * (self._x[i] + self._x[i + 1])),
                refinement_level=0
            )
            for i in range(self.num_cells)
        )

    def quality_report(self) -> GridQualityReport:
        return GridQualityAnalyzer.analyze(self)

    def integrate(self, field: np.ndarray) -> Union[float, complex]:
        """Non-uniform composite trapezoidal integral (exact with dual_weights)."""
        arr = np.asarray(field)
        if arr.shape != self._x.shape:
            raise InvalidGridError(f"Field shape {arr.shape} != grid shape {self._x.shape}.")
        val = np.sum(self._dual_weights.astype(np.float64) * arr)
        return complex(val) if np.iscomplexobj(arr) else float(val)

    def norm(self, psi: np.ndarray) -> float:
        """Non-uniform L2 norm sqrt(sum_i w_i |psi_i|^2)."""
        arr = np.asarray(psi)
        if arr.shape != self._x.shape:
            raise InvalidGridError(f"Wavefunction shape {arr.shape} != grid shape {self._x.shape}.")
        return float(math.sqrt(max(0.0, float(np.sum(self._dual_weights.astype(np.float64) * (np.abs(arr) ** 2))))))

    def to_fem_mesh(self, order: int = 1) -> FEMMesh1D:
        """Converts this non-uniform grid directly into a conforming 1D FEMMesh1D (P1 or P2)."""
        return FEMMesh1D(self._x.astype(np.float64), order=order, precision=self._precision)

    def to_spatial_grid(self) -> SpatialGrid:
        """Converts back to uniform SpatialGrid only if spacing is genuinely uniform."""
        if not self.is_uniform:
            raise InvalidGridError(
                "Cannot convert a non-uniform grid to uniform SpatialGrid without resampling. "
                "Use NonUniformFDMSolver or FEMMesh1D directly."
            )
        return SpatialGrid(
            x_min=self.x_min,
            x_max=self.x_max,
            points=self.num_nodes,
            precision=self._precision,
            boundary_condition=self._boundary_condition
        )

    @classmethod
    def from_spatial_grid(cls, grid: SpatialGrid) -> "NonUniformGrid":
        return cls(
            nodes=grid.grid,
            boundary_condition=grid.boundary_condition,
            precision=grid.precision
        )

    @classmethod
    def from_fem_mesh(
        cls,
        mesh: FEMMesh1D,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> "NonUniformGrid":
        return cls(
            nodes=mesh.vertices,
            boundary_condition=boundary_condition,
            precision=mesh.precision
        )


class AdaptiveGrid(NonUniformGrid):
    """
    Refinement-aware extension of `NonUniformGrid` tracking per-cell refinement levels
    and anti-oscillation cooldown ages across AMR iterations.
    """

    def __init__(
        self,
        nodes: Sequence[float],
        cell_levels: Optional[Sequence[int]] = None,
        cell_ages: Optional[Sequence[int]] = None,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64,
        protected_nodes: Optional[Sequence[float]] = None,
        generation: int = 0
    ):
        super().__init__(
            nodes=nodes,
            boundary_condition=boundary_condition,
            precision=precision,
            protected_nodes=protected_nodes
        )
        n_cells = self.num_cells
        if cell_levels is None:
            lvls = np.zeros(n_cells, dtype=np.int64)
        else:
            lvls = np.asarray(cell_levels, dtype=np.int64)
            if lvls.shape != (n_cells,) or int(np.min(lvls)) < 0:
                raise InvalidGridError(f"cell_levels must have shape ({n_cells},) with non-negative integers.")
        lvls.setflags(write=False)
        self._cell_levels = lvls

        if cell_ages is None:
            ages = np.zeros(n_cells, dtype=np.int64)
        else:
            ages = np.asarray(cell_ages, dtype=np.int64)
            if ages.shape != (n_cells,) or int(np.min(ages)) < 0:
                raise InvalidGridError(f"cell_ages must have shape ({n_cells},) with non-negative integers.")
        ages.setflags(write=False)
        self._cell_ages = ages
        self._generation = int(generation)

    @property
    def cell_levels(self) -> np.ndarray:
        return self._cell_levels

    @property
    def cell_ages(self) -> np.ndarray:
        return self._cell_ages

    @property
    def max_level(self) -> int:
        return int(np.max(self._cell_levels)) if self._cell_levels.size > 0 else 0

    @property
    def generation(self) -> int:
        return self._generation

    def cells(self) -> Tuple[GridCell, ...]:
        return tuple(
            GridCell(
                index=i,
                left_node=i,
                right_node=i + 1,
                x_left=float(self._x[i]),
                x_right=float(self._x[i + 1]),
                length=float(self._h[i]),
                center=float(0.5 * (self._x[i] + self._x[i + 1])),
                refinement_level=int(self._cell_levels[i])
            )
            for i in range(self.num_cells)
        )


class GridManager:
    """Factory for uniform, manually placed, density-controlled, clustered, and hybrid grids."""

    @staticmethod
    def create_uniform(
        x_min: float,
        x_max: float,
        num_cells: int,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64
    ) -> AdaptiveGrid:
        if num_cells < 2 or not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
            raise InvalidGridError(f"Invalid uniform grid configuration: [{x_min}, {x_max}], num_cells={num_cells}.")
        pts = np.linspace(float(x_min), float(x_max), int(num_cells) + 1)
        return AdaptiveGrid(pts, boundary_condition=boundary_condition, precision=precision)

    @staticmethod
    def create_from_nodes(
        nodes: Sequence[float],
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64,
        protected_nodes: Optional[Sequence[float]] = None
    ) -> AdaptiveGrid:
        return AdaptiveGrid(
            nodes=nodes,
            boundary_condition=boundary_condition,
            precision=precision,
            protected_nodes=protected_nodes
        )

    @staticmethod
    def create_density_controlled(
        x_min: float,
        x_max: float,
        num_cells: int,
        density_fn: Callable[[np.ndarray], np.ndarray],
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64,
        protected_nodes: Optional[Sequence[float]] = None
    ) -> AdaptiveGrid:
        """Generates a smooth non-uniform grid whose local node density is proportional to `density_fn(x) > 0`."""
        if num_cells < 2 or x_max <= x_min:
            raise InvalidGridError("Invalid domain or num_cells for density-controlled grid.")
        fine = np.linspace(float(x_min), float(x_max), 4001)
        w = np.asarray(density_fn(fine), dtype=np.float64)
        if w.shape != fine.shape or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise InvalidPhysicalParameterError("density_fn(x) must return strictly positive finite values.")
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[:-1] + w[1:]) * np.diff(fine))])
        cdf /= cdf[-1]
        pts = np.interp(np.linspace(0.0, 1.0, int(num_cells) + 1), cdf, fine)
        pts[0], pts[-1] = float(x_min), float(x_max)

        if protected_nodes:
            for p in protected_nodes:
                pf = float(p)
                if x_min < pf < x_max:
                    idx = int(np.argmin(np.abs(pts[1:-1] - pf))) + 1
                    pts[idx] = pf
            pts = np.unique(np.round(pts, 12))
            pts[0], pts[-1] = float(x_min), float(x_max)

        return AdaptiveGrid(
            pts,
            boundary_condition=boundary_condition,
            precision=precision,
            protected_nodes=protected_nodes
        )

    @staticmethod
    def create_hybrid(
        breakpoints: Sequence[float],
        cells_per_region: Sequence[int],
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64
    ) -> AdaptiveGrid:
        """
        Builds a hybrid piecewise grid combining uniform subregions of differing resolution,
        automatically marking all interior breakpoints as protected coordinates.
        """
        bp = [float(b) for b in breakpoints]
        if len(bp) < 2 or len(cells_per_region) != len(bp) - 1:
            raise InvalidGridError("len(cells_per_region) must equal len(breakpoints) - 1.")
        segs = []
        for i, n_c in enumerate(cells_per_region):
            if int(n_c) < 1 or bp[i + 1] <= bp[i]:
                raise InvalidGridError("Breakpoints must be strictly increasing with >= 1 cell per region.")
            s = np.linspace(bp[i], bp[i + 1], int(n_c) + 1)
            segs.append(s[:-1] if i < len(cells_per_region) - 1 else s)
        return AdaptiveGrid(
            np.concatenate(segs),
            boundary_condition=boundary_condition,
            precision=precision,
            protected_nodes=bp
        )


def validate_spectral_grid_compatibility(
    grid: Union[NonUniformGrid, AdaptiveGrid, SpatialGrid, FourierGrid]
) -> FourierGrid:
    """
    Explicitly enforces Fourier spectral grid requirements:
      - Rejects non-uniform grids with `InvalidGridError`.
      - Rejects non-periodic grids with `BoundaryConditionError`.
    Never silently maps an arbitrary non-uniform grid onto a Fourier spectral solver.
    """
    if isinstance(grid, FourierGrid):
        return grid
    if isinstance(grid, NonUniformGrid):
        if not grid.is_uniform:
            raise InvalidGridError(
                f"Fourier spectral methods require a strictly uniform periodic grid "
                f"(received NonUniformGrid with h_max/h_min = {grid.h_max / max(grid.h_min, 1e-15):.2f}). "
                "Use AdaptiveEigenvalueSolver with backend='fem' or 'fdm' for non-uniform/adaptive meshes."
            )
        if grid.boundary_condition != BoundaryCondition.PERIODIC:
            raise BoundaryConditionError(
                f"Fourier spectral methods require BoundaryCondition.PERIODIC (received {grid.boundary_condition})."
            )
        return FourierGrid(grid.x_min, grid.x_max, points=grid.num_cells, precision=grid.precision)
    if isinstance(grid, SpatialGrid):
        return FourierGrid.from_spatial_grid(grid)
    raise InvalidGridError(f"Unsupported grid type for Fourier spectral validation: {type(grid)}.")
