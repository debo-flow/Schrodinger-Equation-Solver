"""
Radial Grid Engine enforcing r >= 0, careful origin handling, uniform and
origin-clustered non-uniform radial discretizations, quality diagnostics, and
full interoperability with `SpatialGrid`, `NonUniformGrid`, `AdaptiveGrid`, and `FEMMesh1D`.
"""

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.adaptive.grid import AdaptiveGrid, GridQualityAnalyzer, GridQualityReport, NonUniformGrid
from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.numerical.grid import BoundaryCondition, Precision, SpatialGrid


@dataclass(frozen=True)
class RadialGridQuality:
    """Radial-specific spacing and origin-resolution diagnostics."""
    r_min: float
    r_max: float
    includes_origin: bool
    first_step_dr: float
    dr_min: float
    dr_max: float
    grading_ratio: float
    max_adjacent_ratio: float
    is_uniform: bool
    num_nodes: int
    num_cells: int
    warnings: Tuple[str, ...]


class RadialGrid:
    """
    1D radial grid on [r_min, r_max] with strict r_min >= 0 enforcement.
    Reuses `NonUniformGrid` / `AdaptiveGrid` internally so non-uniform FDM, FEM,
    AMR, and Milestone 29 boundary integrators work seamlessly without duplication.
    """

    def __init__(
        self,
        r_nodes: Sequence[float],
        precision: Precision = Precision.FLOAT64,
        outer_boundary: BoundaryCondition = BoundaryCondition.DIRICHLET
    ):
        pts = np.asarray(r_nodes, dtype=np.float64)
        if pts.ndim != 1 or pts.size < 3:
            raise InvalidGridError("RadialGrid requires at least 3 strictly increasing radial nodes.")
        if not np.all(np.isfinite(pts)):
            raise InvalidGridError("RadialGrid coordinates must be finite.")
        if float(pts[0]) < 0.0:
            raise InvalidGridError(f"Radial coordinates must satisfy r >= 0 (received r_min = {pts[0]}).")
        if np.any(np.diff(pts) <= 0.0):
            raise InvalidGridError("RadialGrid nodes must be strictly increasing (dr > 0).")
        if outer_boundary == BoundaryCondition.PERIODIC:
            raise InvalidGridError(
                "Periodic boundary conditions are physically invalid for a radial coordinate r in [r_min, r_max]."
            )

        self._precision = precision
        self._outer_boundary = outer_boundary
        self._base = NonUniformGrid(pts, boundary_condition=BoundaryCondition.DIRICHLET, precision=precision)

    @property
    def r(self) -> np.ndarray:
        """Radial node array (1D, non-negative, strictly increasing)."""
        return self._base.x

    @property
    def r_min(self) -> float:
        return self._base.x_min

    @property
    def r_max(self) -> float:
        return self._base.x_max

    @property
    def includes_origin(self) -> bool:
        return self.r_min <= 1e-15

    @property
    def dr(self) -> np.ndarray:
        """Local radial cell widths dr_i = r_{i+1} - r_i."""
        return self._base.cell_lengths

    @property
    def dual_weights(self) -> np.ndarray:
        """Dual-cell radial quadrature weights w_i."""
        return self._base.dual_weights

    @property
    def dr_min(self) -> float:
        return self._base.h_min

    @property
    def dr_max(self) -> float:
        return self._base.h_max

    @property
    def num_nodes(self) -> int:
        return self._base.num_nodes

    @property
    def num_cells(self) -> int:
        return self._base.num_cells

    @property
    def is_uniform(self) -> bool:
        return self._base.is_uniform

    @property
    def precision(self) -> Precision:
        return self._precision

    @property
    def outer_boundary(self) -> BoundaryCondition:
        return self._outer_boundary

    @property
    def origin_node_index(self) -> int:
        return 0

    @property
    def outer_boundary_index(self) -> int:
        return self.num_nodes - 1

    @property
    def interior_indices(self) -> np.ndarray:
        return np.arange(1, self.num_nodes - 1, dtype=np.int64)

    @property
    def positive_r_indices(self) -> np.ndarray:
        """Indices where r > 0 strictly (avoids r = 0 coordinate singularity)."""
        return np.where(self.r > 0.0)[0]

    def integrate_u(self, values: np.ndarray) -> Union[float, complex]:
        """Integrates a reduced radial integrand (e.g., |u(r)|^2) with dual-cell weights."""
        return self._base.integrate(values)

    def norm_u(self, u: np.ndarray) -> float:
        """L2 norm of reduced radial wavefunction: sqrt(integral |u(r)|^2 dr)."""
        return self._base.norm(u)

    def to_nonuniform_grid(self) -> NonUniformGrid:
        return self._base

    def to_adaptive_grid(self, protected_nodes: Optional[Sequence[float]] = None) -> AdaptiveGrid:
        return AdaptiveGrid(
            nodes=self.r.astype(np.float64),
            boundary_condition=BoundaryCondition.DIRICHLET,
            precision=self._precision,
            protected_nodes=protected_nodes
        )

    def to_spatial_grid(self) -> SpatialGrid:
        if not self.is_uniform:
            raise InvalidGridError("Non-uniform RadialGrid cannot be converted directly to uniform SpatialGrid.")
        return SpatialGrid(
            x_min=self.r_min,
            x_max=self.r_max,
            points=self.num_nodes,
            precision=self._precision,
            boundary_condition=BoundaryCondition.DIRICHLET
        )

    def to_fem_mesh(self, order: int = 2) -> FEMMesh1D:
        return FEMMesh1D(self.r.astype(np.float64), order=order, precision=self._precision)

    def refine_uniform(self, subdivisions: int = 2) -> "RadialGrid":
        if not isinstance(subdivisions, (int, np.integer)) or int(subdivisions) < 2:
            raise InvalidPhysicalParameterError("subdivisions must be an integer >= 2.")
        sub = int(subdivisions)
        r = self.r.astype(np.float64)
        pieces = []
        for i in range(self.num_cells):
            seg = np.linspace(r[i], r[i + 1], sub + 1)
            pieces.append(seg[:-1] if i < self.num_cells - 1 else seg)
        return RadialGrid(np.concatenate(pieces), precision=self._precision, outer_boundary=self._outer_boundary)

    def analyze(self) -> RadialGridQuality:
        return RadialGridAnalyzer.analyze(self)

    @classmethod
    def from_nonuniform_grid(cls, grid: NonUniformGrid) -> "RadialGrid":
        return cls(grid.x.astype(np.float64), precision=grid.precision)

    @classmethod
    def from_spatial_grid(cls, grid: SpatialGrid) -> "RadialGrid":
        return cls(grid.grid.astype(np.float64), precision=grid.precision)


class RadialMesh:
    """Thin convenience adapter pairing a `RadialGrid` with a conforming P1/P2 `FEMMesh1D`."""

    def __init__(self, radial_grid: RadialGrid, order: int = 2):
        self.radial_grid = radial_grid
        self.fem_mesh = radial_grid.to_fem_mesh(order=order)

    @property
    def order(self) -> int:
        return self.fem_mesh.order

    @property
    def num_elements(self) -> int:
        return self.fem_mesh.num_elements

    @property
    def num_dofs(self) -> int:
        return self.fem_mesh.num_nodes

    @property
    def r_dofs(self) -> np.ndarray:
        return self.fem_mesh.node_coordinates


class RadialGridAnalyzer:
    """Diagnoses radial grid origin resolution, grading smoothness, and domain truncation."""

    @staticmethod
    def analyze(grid: RadialGrid) -> RadialGridQuality:
        q: GridQualityReport = GridQualityAnalyzer.analyze(grid.to_nonuniform_grid())
        warns = list(q.warnings)
        if not grid.includes_origin:
            warns.append(
                f"RadialGrid starts at r_min = {grid.r_min:.3e} > 0; origin regularity u(0)=0 is approximated at r_min."
            )
        if grid.dr[0] > 0.25 * max(1.0, grid.r_max / 10.0):
            warns.append(
                f"Coarse first radial step dr_0 = {grid.dr[0]:.3f} may under-resolve steep Coulomb/centrifugal behavior near r = 0."
            )
        return RadialGridQuality(
            r_min=grid.r_min,
            r_max=grid.r_max,
            includes_origin=grid.includes_origin,
            first_step_dr=float(grid.dr[0]),
            dr_min=q.h_min,
            dr_max=q.h_max,
            grading_ratio=q.global_grading_ratio,
            max_adjacent_ratio=q.max_adjacent_ratio,
            is_uniform=q.is_uniform,
            num_nodes=grid.num_nodes,
            num_cells=grid.num_cells,
            warnings=tuple(warns)
        )


class RadialGridManager:
    """Factory methods for uniform, power-graded, exponential-graded, and piecewise radial grids."""

    @staticmethod
    def uniform(
        r_max: float,
        num_points: int = 200,
        r_min: float = 0.0,
        precision: Precision = Precision.FLOAT64,
        outer_boundary: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> RadialGrid:
        if r_min < 0.0 or r_max <= r_min or not (math.isfinite(r_min) and math.isfinite(r_max)):
            raise InvalidGridError(f"Invalid radial domain [{r_min}, {r_max}].")
        if not isinstance(num_points, (int, np.integer)) or int(num_points) < 3:
            raise InvalidGridError("num_points must be an integer >= 3.")
        return RadialGrid(
            np.linspace(float(r_min), float(r_max), int(num_points)),
            precision=precision,
            outer_boundary=outer_boundary
        )

    @staticmethod
    def power_graded(
        r_max: float,
        num_points: int = 160,
        power: float = 2.0,
        r_min: float = 0.0,
        precision: Precision = Precision.FLOAT64,
        outer_boundary: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> RadialGrid:
        """
        Polynomial origin-clustered radial grid: r(s) = r_min + (r_max - r_min) * s^power, s in [0, 1].
        For power = 2.0, concentrates fine spacing near r = 0 (ideal for Coulomb -Z/r cusps and
        high-l centrifugal barriers) while smoothly spanning large r_max for excited states.
        """
        if power < 1.0 or not math.isfinite(power):
            raise InvalidPhysicalParameterError(f"power must be finite and >= 1.0. Received: {power}.")
        if r_min < 0.0 or r_max <= r_min:
            raise InvalidGridError(f"Invalid radial domain [{r_min}, {r_max}].")
        if int(num_points) < 3:
            raise InvalidGridError("num_points must be >= 3.")
        s = np.linspace(0.0, 1.0, int(num_points))
        r = float(r_min) + (float(r_max) - float(r_min)) * (s ** float(power))
        r[0], r[-1] = float(r_min), float(r_max)
        return RadialGrid(r, precision=precision, outer_boundary=outer_boundary)

    @staticmethod
    def exponential_graded(
        r_max: float,
        num_points: int = 160,
        stretch: float = 4.0,
        r_min: float = 0.0,
        precision: Precision = Precision.FLOAT64,
        outer_boundary: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> RadialGrid:
        """
        Smooth exponential-shifted radial grid:
            r(s) = r_min + (r_max - r_min) * (exp(stretch * s) - 1) / (exp(stretch) - 1), s in [0, 1].
        Provides quasi-logarithmic spacing near r = 0 while strictly including r = 0.
        """
        if stretch <= 0.0 or not math.isfinite(stretch):
            raise InvalidPhysicalParameterError(f"stretch must be > 0. Received: {stretch}.")
        if r_min < 0.0 or r_max <= r_min or int(num_points) < 3:
            raise InvalidGridError("Invalid radial domain or num_points.")
        s = np.linspace(0.0, 1.0, int(num_points))
        r = float(r_min) + (float(r_max) - float(r_min)) * (np.expm1(stretch * s) / math.expm1(stretch))
        r[0], r[-1] = float(r_min), float(r_max)
        return RadialGrid(r, precision=precision, outer_boundary=outer_boundary)

    @staticmethod
    def piecewise(
        breakpoints: Sequence[float],
        cells_per_region: Sequence[int],
        precision: Precision = Precision.FLOAT64,
        outer_boundary: BoundaryCondition = BoundaryCondition.DIRICHLET
    ) -> RadialGrid:
        """Multi-region radial grid aligning exact nodes to radial potential discontinuities (e.g., finite well wall)."""
        bp = [float(b) for b in breakpoints]
        if len(bp) < 2 or bp[0] < 0.0 or len(cells_per_region) != len(bp) - 1:
            raise InvalidGridError("Invalid radial breakpoints or cells_per_region.")
        pieces = []
        for i, n_c in enumerate(cells_per_region):
            if int(n_c) < 1 or bp[i + 1] <= bp[i]:
                raise InvalidGridError("Breakpoints must be strictly increasing with >= 1 cell per region.")
            seg = np.linspace(bp[i], bp[i + 1], int(n_c) + 1)
            pieces.append(seg[:-1] if i < len(cells_per_region) - 1 else seg)
        return RadialGrid(np.concatenate(pieces), precision=precision, outer_boundary=outer_boundary)
