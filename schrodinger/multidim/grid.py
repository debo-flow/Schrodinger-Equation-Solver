from dataclasses import dataclass
import math
from typing import Any, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import integrate

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition, Precision


@dataclass
class GridMemoryEstimate:
    """Pre-allocation memory estimate for a multi-dimensional Cartesian grid and sparse Hamiltonian."""
    dimensions: int
    shape: Tuple[int, ...]
    total_points: int
    interior_points: int
    coordinate_meshgrid_mb: float
    single_complex_state_mb: float
    sparse_hamiltonian_mb: float
    estimated_total_mb: float
    max_allowed_mb: float
    within_limit: bool
    recommendation: str


class GridCoordinateManager:
    """Generates 1D coordinate axes and lazy Cartesian meshgrids ('ij' indexing)."""

    @staticmethod
    def build_axis_grids(
        bounds: Sequence[Tuple[float, float]],
        points: Sequence[int],
        boundary_conditions: Sequence[BoundaryCondition],
        precision: Precision
    ) -> Tuple[SpatialGrid, ...]:
        axes: List[SpatialGrid] = []
        for (lo, hi), n_pts, bc in zip(bounds, points, boundary_conditions):
            axes.append(
                SpatialGrid(
                    x_min=float(lo),
                    x_max=float(hi),
                    points=int(n_pts),
                    precision=precision,
                    boundary_condition=bc
                )
            )
        return tuple(axes)

    @staticmethod
    def meshgrid(
        axes: Sequence[SpatialGrid],
        interior_only: bool = False
    ) -> Tuple[np.ndarray, ...]:
        arrays = [ax.interior_points if interior_only else ax.grid for ax in axes]
        if len(arrays) == 1:
            return (arrays[0].copy(),)
        return tuple(np.meshgrid(*arrays, indexing="ij"))


class GridBoundaryManager:
    """Identifies boundary vs. interior nodes and pads active solutions back onto full grids."""

    @staticmethod
    def boundary_mask(shape: Tuple[int, ...]) -> np.ndarray:
        """Returns boolean array of `shape` that is True on all outer boundary faces."""
        mask = np.zeros(shape, dtype=bool)
        for axis in range(len(shape)):
            sl_first = [slice(None)] * len(shape)
            sl_last = [slice(None)] * len(shape)
            sl_first[axis] = 0
            sl_last[axis] = -1
            mask[tuple(sl_first)] = True
            mask[tuple(sl_last)] = True
        return mask

    @staticmethod
    def interior_mask(shape: Tuple[int, ...]) -> np.ndarray:
        return ~GridBoundaryManager.boundary_mask(shape)

    @staticmethod
    def interior_slices(
        axes: Sequence[SpatialGrid],
        interior_only: bool = True
    ) -> Tuple[slice, ...]:
        slices: List[slice] = []
        for ax in axes:
            if interior_only and ax.boundary_condition == BoundaryCondition.DIRICHLET:
                slices.append(slice(1, -1))
            else:
                slices.append(slice(None))
        return tuple(slices)

    @staticmethod
    def pad_to_full(
        active_field: np.ndarray,
        axes: Sequence[SpatialGrid],
        interior_only: bool = True
    ) -> np.ndarray:
        """Embeds an active-grid field into the full grid with zero Dirichlet boundaries."""
        full_shape = tuple(ax.points for ax in axes)
        if active_field.shape == full_shape:
            return active_field.copy()
        full = np.zeros(full_shape, dtype=active_field.dtype)
        slices = GridBoundaryManager.interior_slices(axes, interior_only=interior_only)
        full[slices] = active_field
        return full


class GridIntegrationEngine:
    """
    Separable multi-dimensional numerical integration engine supporting composite
    Simpson's rule and trapezoidal quadrature across 1D, 2D, and 3D grids.
    """

    @staticmethod
    def integrate_field(
        field: np.ndarray,
        axes: Sequence[SpatialGrid],
        method: Literal["simpson", "trapezoid"] = "simpson"
    ) -> Union[float, complex]:
        arr = np.asarray(field)
        expected_shape = tuple(ax.points for ax in axes)
        if arr.shape != expected_shape:
            raise ValueError(f"Field shape {arr.shape} does not match grid shape {expected_shape}.")

        val: Any = arr
        for axis_idx in range(len(axes) - 1, -1, -1):
            x_axis = axes[axis_idx].grid
            if method == "simpson":
                val = integrate.simpson(y=val, x=x_axis, axis=axis_idx)
            elif method == "trapezoid":
                val = integrate.trapezoid(y=val, x=x_axis, axis=axis_idx)
            else:
                raise ValueError(f"Unsupported integration method '{method}'. Use 'simpson' or 'trapezoid'.")

        if np.iscomplexobj(arr):
            return complex(val)
        return float(val)

    @staticmethod
    def axis_trapezoid_weights(ax: SpatialGrid) -> np.ndarray:
        """Returns 1D composite trapezoidal integration weights for a uniform axis."""
        w = np.full(ax.points, ax.dx, dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
        return w

    @classmethod
    def integration_weights(cls, axes: Sequence[SpatialGrid]) -> np.ndarray:
        """Returns separable multi-dimensional trapezoidal weight tensor of shape (N_x, ...)."""
        w_axes = [cls.axis_trapezoid_weights(ax) for ax in axes]
        result = w_axes[0]
        for w_next in w_axes[1:]:
            result = np.multiply.outer(result, w_next)
        return result


class MultiDimensionalGrid:
    """
    Dimension-aware uniform Cartesian grid supporting 1D, 2D, and 3D quantum systems.
    Reuses Milestone 3's `SpatialGrid` along each coordinate axis and enforces
    pre-allocation memory limits.
    """

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        points: Sequence[int],
        boundary_conditions: Optional[Sequence[BoundaryCondition]] = None,
        precision: Precision = Precision.FLOAT64,
        max_memory_mb: float = 512.0,
        axis_names: Optional[Sequence[str]] = None
    ):
        ndim = len(bounds)
        if ndim not in (1, 2, 3):
            raise ValueError(f"MultiDimensionalGrid supports 1D, 2D, or 3D only. Received {ndim}D.")
        if len(points) != ndim:
            raise ValueError(f"points length ({len(points)}) must match bounds length ({ndim}).")
        if max_memory_mb <= 0.0:
            raise ValueError("max_memory_mb must be strictly positive.")

        if boundary_conditions is None:
            bcs = tuple(BoundaryCondition.DIRICHLET for _ in range(ndim))
        else:
            if len(boundary_conditions) != ndim:
                raise ValueError("boundary_conditions length must match grid dimensions.")
            bcs = tuple(boundary_conditions)

        for idx, ((lo, hi), n_pts) in enumerate(zip(bounds, points)):
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
                raise ValueError(f"Invalid bounds on axis {idx}: ({lo}, {hi}).")
            if not isinstance(n_pts, (int, np.integer)) or int(n_pts) < 3:
                raise ValueError(f"Grid points on axis {idx} must be an integer >= 3. Received: {n_pts}")

        est = self.estimate_memory(
            points=tuple(int(n) for n in points),
            precision=precision,
            max_memory_mb=max_memory_mb
        )
        if not est.within_limit:
            raise MemoryError(
                f"Requested {ndim}D grid {est.shape} ({est.total_points:,} points) requires "
                f"~{est.estimated_total_mb:.1f} MB, exceeding max_memory_mb={max_memory_mb:.1f} MB. "
                f"{est.recommendation}"
            )

        self._ndim = ndim
        self._precision = precision
        self._max_memory_mb = float(max_memory_mb)
        self._memory_estimate = est
        self._axes: Tuple[SpatialGrid, ...] = GridCoordinateManager.build_axis_grids(
            bounds=bounds, points=points, boundary_conditions=bcs, precision=precision
        )

        default_names = ("x", "y", "z")[:ndim]
        if axis_names is not None:
            if len(axis_names) != ndim:
                raise ValueError("axis_names length must match grid dimensions.")
            self._axis_names = tuple(str(a) for a in axis_names)
        else:
            self._axis_names = default_names

    @staticmethod
    def estimate_memory(
        points: Sequence[int],
        precision: Precision = Precision.FLOAT64,
        max_memory_mb: float = 512.0
    ) -> GridMemoryEstimate:
        """Estimates memory footprint before allocating multi-dimensional arrays or sparse H."""
        shape = tuple(int(n) for n in points)
        ndim = len(shape)
        total_pts = int(np.prod(shape))
        interior_pts = int(np.prod([max(1, n - 2) for n in shape]))

        scalar_bytes = 8.0 if precision == Precision.FLOAT64 else 4.0
        complex_bytes = 2.0 * scalar_bytes

        # ndim coordinate arrays + 1 complex wavefunction + CSR matrix (2*ndim+1 nonzeros per row * 12 bytes + row ptr)
        mesh_mb = (ndim * total_pts * scalar_bytes) / (1024.0 ** 2)
        state_mb = (total_pts * complex_bytes) / (1024.0 ** 2)
        nnz_per_row = 2 * ndim + 1
        sparse_h_mb = (interior_pts * (nnz_per_row * (scalar_bytes + 4.0) + 4.0)) / (1024.0 ** 2)
        total_est_mb = mesh_mb + 2.0 * state_mb + sparse_h_mb

        within = total_est_mb <= max_memory_mb
        if ndim == 3 and total_pts > 64000:
            rec = "For CPU 3D solves, keep N_x, N_y, N_z <= 35 (<= 42,875 points) for responsive Lanczos iterations."
        elif ndim == 2 and total_pts > 40000:
            rec = "For CPU 2D solves, 41x41 to 101x101 typically balances high accuracy and low memory."
        else:
            rec = "Grid resolution is well-suited for CPU sparse eigenvalue computation."

        return GridMemoryEstimate(
            dimensions=ndim,
            shape=shape,
            total_points=total_pts,
            interior_points=interior_pts,
            coordinate_meshgrid_mb=float(mesh_mb),
            single_complex_state_mb=float(state_mb),
            sparse_hamiltonian_mb=float(sparse_h_mb),
            estimated_total_mb=float(total_est_mb),
            max_allowed_mb=float(max_memory_mb),
            within_limit=within,
            recommendation=rec
        )

    @property
    def dimensions(self) -> int:
        return self._ndim

    @property
    def axes(self) -> Tuple[SpatialGrid, ...]:
        return self._axes

    @property
    def axis_names(self) -> Tuple[str, ...]:
        return self._axis_names

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(ax.points for ax in self._axes)

    @property
    def total_points(self) -> int:
        return int(np.prod(self.shape))

    @property
    def spacings(self) -> Tuple[float, ...]:
        return tuple(ax.dx for ax in self._axes)

    @property
    def cell_volume(self) -> float:
        return float(np.prod(self.spacings))

    @property
    def bounds(self) -> Tuple[Tuple[float, float], ...]:
        return tuple((ax.x_min, ax.x_max) for ax in self._axes)

    @property
    def lengths(self) -> Tuple[float, ...]:
        return tuple(ax.x_max - ax.x_min for ax in self._axes)

    @property
    def boundary_conditions(self) -> Tuple[BoundaryCondition, ...]:
        return tuple(ax.boundary_condition for ax in self._axes)

    @property
    def precision(self) -> Precision:
        return self._precision

    @property
    def memory_estimate(self) -> GridMemoryEstimate:
        return self._memory_estimate

    def active_shape(self, interior_only: bool = True) -> Tuple[int, ...]:
        return tuple(
            (ax.points - 2 if (interior_only and ax.boundary_condition == BoundaryCondition.DIRICHLET) else ax.points)
            for ax in self._axes
        )

    def active_points(self, interior_only: bool = True) -> int:
        return int(np.prod(self.active_shape(interior_only=interior_only)))

    def coordinates(self, interior_only: bool = False) -> Tuple[np.ndarray, ...]:
        return GridCoordinateManager.meshgrid(self._axes, interior_only=interior_only)

    def boundary_mask(self) -> np.ndarray:
        return GridBoundaryManager.boundary_mask(self.shape)

    def interior_mask(self) -> np.ndarray:
        return GridBoundaryManager.interior_mask(self.shape)

    def integrate(
        self,
        field: np.ndarray,
        method: Literal["simpson", "trapezoid"] = "simpson"
    ) -> Union[float, complex]:
        return GridIntegrationEngine.integrate_field(field, self._axes, method=method)

    def integration_weights(self) -> np.ndarray:
        return GridIntegrationEngine.integration_weights(self._axes)


class Grid1D(MultiDimensionalGrid):
    """1D specialization interoperable with Milestone 3's SpatialGrid."""

    def __init__(
        self,
        x_range: Tuple[float, float],
        nx: int,
        boundary_condition: BoundaryCondition = BoundaryCondition.DIRICHLET,
        precision: Precision = Precision.FLOAT64,
        max_memory_mb: float = 512.0
    ):
        super().__init__(
            bounds=[x_range],
            points=[nx],
            boundary_conditions=[boundary_condition],
            precision=precision,
            max_memory_mb=max_memory_mb,
            axis_names=("x",)
        )

    @classmethod
    def from_spatial_grid(cls, grid: SpatialGrid) -> "Grid1D":
        return cls(
            x_range=(grid.x_min, grid.x_max),
            nx=grid.points,
            boundary_condition=grid.boundary_condition,
            precision=grid.precision
        )

    @property
    def spatial_grid(self) -> SpatialGrid:
        return self._axes[0]

    @property
    def x(self) -> np.ndarray:
        return self._axes[0].grid

    @property
    def dx(self) -> float:
        return self._axes[0].dx


class Grid2D(MultiDimensionalGrid):
    """2D Cartesian spatial grid on [x_min, x_max] x [y_min, y_max]."""

    def __init__(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        nx: int,
        ny: int,
        boundary_conditions: Optional[Tuple[BoundaryCondition, BoundaryCondition]] = None,
        precision: Precision = Precision.FLOAT64,
        max_memory_mb: float = 512.0
    ):
        super().__init__(
            bounds=[x_range, y_range],
            points=[nx, ny],
            boundary_conditions=boundary_conditions,
            precision=precision,
            max_memory_mb=max_memory_mb,
            axis_names=("x", "y")
        )

    @property
    def x(self) -> np.ndarray:
        return self._axes[0].grid

    @property
    def y(self) -> np.ndarray:
        return self._axes[1].grid

    @property
    def dx(self) -> float:
        return self._axes[0].dx

    @property
    def dy(self) -> float:
        return self._axes[1].dx

    @property
    def nx(self) -> int:
        return self._axes[0].points

    @property
    def ny(self) -> int:
        return self._axes[1].points


class Grid3D(MultiDimensionalGrid):
    """3D Cartesian spatial grid on [x_min, x_max] x [y_min, y_max] x [z_min, z_max]."""

    def __init__(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float],
        nx: int,
        ny: int,
        nz: int,
        boundary_conditions: Optional[Tuple[BoundaryCondition, BoundaryCondition, BoundaryCondition]] = None,
        precision: Precision = Precision.FLOAT64,
        max_memory_mb: float = 512.0
    ):
        super().__init__(
            bounds=[x_range, y_range, z_range],
            points=[nx, ny, nz],
            boundary_conditions=boundary_conditions,
            precision=precision,
            max_memory_mb=max_memory_mb,
            axis_names=("x", "y", "z")
        )

    @property
    def x(self) -> np.ndarray:
        return self._axes[0].grid

    @property
    def y(self) -> np.ndarray:
        return self._axes[1].grid

    @property
    def z(self) -> np.ndarray:
        return self._axes[2].grid

    @property
    def dx(self) -> float:
        return self._axes[0].dx

    @property
    def dy(self) -> float:
        return self._axes[1].dx

    @property
    def dz(self) -> float:
        return self._axes[2].dx

    @property
    def nx(self) -> int:
        return self._axes[0].points

    @property
    def ny(self) -> int:
        return self._axes[1].points

    @property
    def nz(self) -> int:
        return self._axes[2].points
