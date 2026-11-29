from abc import ABC, abstractmethod
import math
from typing import Any, Callable, Dict, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.potentials.base import Potential
from .grid import MultiDimensionalGrid


class MultiDimensionalPotential(ABC):
    """
    Abstract dimension-aware potential V(r) for 2D or 3D quantum systems.
    Strictly validates coordinate dimensionality, finite inputs, and unit systems.
    """

    def __init__(
        self,
        dimensions: int,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        if dimensions not in (1, 2, 3):
            raise ValueError(f"Supported dimensions are 1, 2, or 3. Received: {dimensions}")
        if unit_system not in ("dimensionless", "si"):
            raise ValueError("unit_system must be 'dimensionless' or 'si'.")
        self._dimensions = int(dimensions)
        self._unit_system = unit_system

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def unit_system(self) -> Literal["dimensionless", "si"]:
        return self._unit_system

    def analytical_reference_info(self) -> Optional[Dict[str, Any]]:
        """Optional dictionary describing known analytical reference solutions."""
        return None

    def __call__(self, *coords: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Evaluates V(x, y) for 2D or V(x, y, z) for 3D.
        Supports scalar floats as well as broadcasted/meshgrid NumPy arrays.
        """
        if len(coords) != self._dimensions:
            raise ValueError(
                f"{self.__class__.__name__} expects exactly {self._dimensions} coordinate "
                f"argument(s), received {len(coords)}."
            )

        all_scalars = all(np.isscalar(c) or (isinstance(c, np.ndarray) and c.ndim == 0) for c in coords)
        arrays = [np.atleast_1d(np.asarray(c, dtype=np.float64)) for c in coords]

        for idx, arr in enumerate(arrays):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Coordinate argument {idx} contains NaN or Inf values.")

        try:
            broadcasted = tuple(np.broadcast_arrays(*arrays))
        except ValueError as exc:
            raise ValueError(f"Incompatible coordinate array shapes: {[a.shape for a in arrays]}") from exc

        result = np.asarray(self._evaluate(*broadcasted), dtype=np.float64)
        if np.any(np.isnan(result)):
            raise ArithmeticError(f"{self.__class__.__name__} produced NaN values during evaluation.")
        return float(result.ravel()[0]) if all_scalars else result

    def evaluate_on_grid(
        self,
        grid: MultiDimensionalGrid,
        interior_only: bool = False
    ) -> np.ndarray:
        """Evaluates V(r) over a matching MultiDimensionalGrid."""
        if grid.dimensions != self._dimensions:
            raise ValueError(
                f"Dimension mismatch: {self.__class__.__name__} is {self._dimensions}D "
                f"but grid is {grid.dimensions}D."
            )
        coords = grid.coordinates(interior_only=interior_only)
        return np.asarray(self(*coords), dtype=np.float64)

    @abstractmethod
    def _evaluate(self, *coords: np.ndarray) -> np.ndarray:
        pass


# ==============================================================================
# 2D POTENTIALS
# ==============================================================================

class InfiniteSquareWell2D(MultiDimensionalPotential):
    """2D rectangular infinite potential well: V = 0 inside [x_c +/- L_x/2] x [y_c +/- L_y/2], +inf outside."""

    def __init__(
        self,
        lx: float = 1.0,
        ly: float = 1.0,
        center: Tuple[float, float] = (0.5, 0.5),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=2, unit_system=unit_system)
        if lx <= 0 or ly <= 0 or not (math.isfinite(lx) and math.isfinite(ly)):
            raise ValueError("Box lengths lx and ly must be finite and strictly positive.")
        if len(center) != 2 or not all(math.isfinite(c) for c in center):
            raise ValueError("center must be a finite 2-tuple (x_c, y_c).")
        self.lx = float(lx)
        self.ly = float(ly)
        self.center = (float(center[0]), float(center[1]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        tol = 1e-12
        in_x = np.abs(x - self.center[0]) <= 0.5 * self.lx + tol
        in_y = np.abs(y - self.center[1]) <= 0.5 * self.ly + tol
        return np.where(in_x & in_y, 0.0, np.inf)

    def analytical_reference_info(self) -> Dict[str, Any]:
        return {
            "model": "infinite_square_well_2d",
            "formula": "E(nx, ny) = (hbar^2 * pi^2 / (2m)) * (nx^2/Lx^2 + ny^2/Ly^2), nx, ny >= 1",
            "lx": self.lx,
            "ly": self.ly,
            "center": self.center
        }


class IsotropicHarmonicOscillator2D(MultiDimensionalPotential):
    """2D isotropic harmonic oscillator: V(x, y) = 1/2 m omega^2 ((x - x_c)^2 + (y - y_c)^2)."""

    def __init__(
        self,
        mass: float = 1.0,
        omega: float = 1.0,
        center: Tuple[float, float] = (0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=2, unit_system=unit_system)
        if mass <= 0 or omega <= 0 or not (math.isfinite(mass) and math.isfinite(omega)):
            raise ValueError("mass and omega must be finite and strictly positive.")
        if len(center) != 2 or not all(math.isfinite(c) for c in center):
            raise ValueError("center must be a finite 2-tuple (x_c, y_c).")
        self.mass = float(mass)
        self.omega = float(omega)
        self.center = (float(center[0]), float(center[1]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        k = 0.5 * self.mass * (self.omega ** 2)
        return k * ((x - self.center[0]) ** 2 + (y - self.center[1]) ** 2)

    def analytical_reference_info(self) -> Dict[str, Any]:
        return {
            "model": "harmonic_oscillator_2d",
            "formula": "E(nx, ny) = hbar * omega * (nx + ny + 1), nx, ny >= 0",
            "mass": self.mass,
            "omega": self.omega,
            "center": self.center
        }


class AnisotropicHarmonicOscillator2D(MultiDimensionalPotential):
    """2D anisotropic harmonic oscillator: V(x, y) = 1/2 m (omega_x^2 (x-x_c)^2 + omega_y^2 (y-y_c)^2)."""

    def __init__(
        self,
        mass: float = 1.0,
        omega_x: float = 1.0,
        omega_y: float = 1.5,
        center: Tuple[float, float] = (0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=2, unit_system=unit_system)
        if mass <= 0 or omega_x <= 0 or omega_y <= 0:
            raise ValueError("mass, omega_x, and omega_y must be strictly positive.")
        self.mass = float(mass)
        self.omega_x = float(omega_x)
        self.omega_y = float(omega_y)
        self.center = (float(center[0]), float(center[1]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 0.5 * self.mass * (
            (self.omega_x ** 2) * ((x - self.center[0]) ** 2)
            + (self.omega_y ** 2) * ((y - self.center[1]) ** 2)
        )

    def analytical_reference_info(self) -> Dict[str, Any]:
        return {
            "model": "anisotropic_harmonic_oscillator_2d",
            "formula": "E(nx, ny) = hbar * (omega_x*(nx + 1/2) + omega_y*(ny + 1/2))",
            "omega_x": self.omega_x,
            "omega_y": self.omega_y
        }


class SeparablePotential2D(MultiDimensionalPotential):
    """2D separable potential V(x, y) = V_x(x) + V_y(y) composed from 1D Potentials or callables."""

    def __init__(
        self,
        vx: Union[Potential, Callable[[np.ndarray], np.ndarray]],
        vy: Union[Potential, Callable[[np.ndarray], np.ndarray]],
        unit_system: Optional[Literal["dimensionless", "si"]] = None
    ):
        u_x = vx.unit_system if isinstance(vx, Potential) else None
        u_y = vy.unit_system if isinstance(vy, Potential) else None
        if u_x is not None and u_y is not None and u_x != u_y:
            raise ValueError(f"Unit mismatch in SeparablePotential2D: '{u_x}' != '{u_y}'.")
        resolved_unit: Literal["dimensionless", "si"] = unit_system or u_x or u_y or "dimensionless"
        super().__init__(dimensions=2, unit_system=resolved_unit)
        self.vx = vx
        self.vy = vy

    def _evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(self.vx(x), dtype=np.float64) + np.asarray(self.vy(y), dtype=np.float64)


class DoubleWell2D(MultiDimensionalPotential):
    """
    2D symmetric double-well potential:
        V(x, y) = a * (x - x_c)^4 - b * (x - x_c)^2 + 1/2 * k_y * (y - y_c)^2 + coupling * (x - x_c)^2 * (y - y_c)^2 + c
    Supports both separable (coupling=0) and non-separable 2D bistable tunneling wells.
    """

    def __init__(
        self,
        a: float = 0.5,
        b: float = 2.0,
        ky: float = 1.0,
        coupling: float = 0.0,
        c: float = 0.0,
        center: Tuple[float, float] = (0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=2, unit_system=unit_system)
        if a <= 0 or b <= 0 or ky <= 0:
            raise ValueError("a, b, and ky must be strictly positive for a confining 2D double well.")
        if coupling < 0:
            raise ValueError("coupling must be >= 0 to guarantee boundedness below.")
        self.a = float(a)
        self.b = float(b)
        self.ky = float(ky)
        self.coupling = float(coupling)
        self.c = float(c)
        self.center = (float(center[0]), float(center[1]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        dx = x - self.center[0]
        dy = y - self.center[1]
        return self.a * (dx ** 4) - self.b * (dx ** 2) + 0.5 * self.ky * (dy ** 2) + self.coupling * (dx ** 2) * (dy ** 2) + self.c


class FiniteBarrier2D(MultiDimensionalPotential):
    """2D finite rectangular barrier of height V_0 inside [x_c +/- wx/2] x [y_c +/- wy/2]."""

    def __init__(
        self,
        height: float = 5.0,
        width_x: float = 1.0,
        width_y: float = 1.0,
        center: Tuple[float, float] = (0.0, 0.0),
        baseline: float = 0.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=2, unit_system=unit_system)
        if width_x <= 0 or width_y <= 0:
            raise ValueError("Barrier widths width_x and width_y must be strictly positive.")
        if height <= baseline:
            raise ValueError("Barrier height must exceed baseline.")
        self.height = float(height)
        self.width_x = float(width_x)
        self.width_y = float(width_y)
        self.center = (float(center[0]), float(center[1]))
        self.baseline = float(baseline)

    def _evaluate(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        in_x = np.abs(x - self.center[0]) <= 0.5 * self.width_x
        in_y = np.abs(y - self.center[1]) <= 0.5 * self.width_y
        return np.where(in_x & in_y, self.height, self.baseline)


# ==============================================================================
# 3D POTENTIALS
# ==============================================================================

class InfiniteCubicBox3D(MultiDimensionalPotential):
    """3D rectangular/cubic infinite potential box: V = 0 inside box, +inf outside."""

    def __init__(
        self,
        lx: float = 1.0,
        ly: float = 1.0,
        lz: float = 1.0,
        center: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=3, unit_system=unit_system)
        if lx <= 0 or ly <= 0 or lz <= 0:
            raise ValueError("Box dimensions lx, ly, lz must be strictly positive.")
        if len(center) != 3 or not all(math.isfinite(c) for c in center):
            raise ValueError("center must be a finite 3-tuple (x_c, y_c, z_c).")
        self.lx = float(lx)
        self.ly = float(ly)
        self.lz = float(lz)
        self.center = (float(center[0]), float(center[1]), float(center[2]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        tol = 1e-12
        in_x = np.abs(x - self.center[0]) <= 0.5 * self.lx + tol
        in_y = np.abs(y - self.center[1]) <= 0.5 * self.ly + tol
        in_z = np.abs(z - self.center[2]) <= 0.5 * self.lz + tol
        return np.where(in_x & in_y & in_z, 0.0, np.inf)

    def analytical_reference_info(self) -> Dict[str, Any]:
        return {
            "model": "infinite_cubic_box_3d",
            "formula": "E(nx, ny, nz) = (hbar^2 * pi^2 / (2m)) * (nx^2/Lx^2 + ny^2/Ly^2 + nz^2/Lz^2)",
            "lx": self.lx,
            "ly": self.ly,
            "lz": self.lz
        }


class IsotropicHarmonicOscillator3D(MultiDimensionalPotential):
    """3D isotropic harmonic oscillator: V(r) = 1/2 m omega^2 |r - r_c|^2."""

    def __init__(
        self,
        mass: float = 1.0,
        omega: float = 1.0,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=3, unit_system=unit_system)
        if mass <= 0 or omega <= 0:
            raise ValueError("mass and omega must be strictly positive.")
        if len(center) != 3 or not all(math.isfinite(c) for c in center):
            raise ValueError("center must be a finite 3-tuple (x_c, y_c, z_c).")
        self.mass = float(mass)
        self.omega = float(omega)
        self.center = (float(center[0]), float(center[1]), float(center[2]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        k = 0.5 * self.mass * (self.omega ** 2)
        return k * (
            (x - self.center[0]) ** 2
            + (y - self.center[1]) ** 2
            + (z - self.center[2]) ** 2
        )

    def analytical_reference_info(self) -> Dict[str, Any]:
        return {
            "model": "harmonic_oscillator_3d",
            "formula": "E(nx, ny, nz) = hbar * omega * (nx + ny + nz + 3/2)",
            "mass": self.mass,
            "omega": self.omega
        }


class AnisotropicHarmonicOscillator3D(MultiDimensionalPotential):
    """3D anisotropic harmonic oscillator with independent frequencies (omega_x, omega_y, omega_z)."""

    def __init__(
        self,
        mass: float = 1.0,
        omega_x: float = 1.0,
        omega_y: float = 1.2,
        omega_z: float = 1.5,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=3, unit_system=unit_system)
        if mass <= 0 or omega_x <= 0 or omega_y <= 0 or omega_z <= 0:
            raise ValueError("mass and all frequencies must be strictly positive.")
        self.mass = float(mass)
        self.omega_x = float(omega_x)
        self.omega_y = float(omega_y)
        self.omega_z = float(omega_z)
        self.center = (float(center[0]), float(center[1]), float(center[2]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 0.5 * self.mass * (
            (self.omega_x ** 2) * ((x - self.center[0]) ** 2)
            + (self.omega_y ** 2) * ((y - self.center[1]) ** 2)
            + (self.omega_z ** 2) * ((z - self.center[2]) ** 2)
        )


class SeparablePotential3D(MultiDimensionalPotential):
    """3D separable potential V(x, y, z) = V_x(x) + V_y(y) + V_z(z)."""

    def __init__(
        self,
        vx: Union[Potential, Callable[[np.ndarray], np.ndarray]],
        vy: Union[Potential, Callable[[np.ndarray], np.ndarray]],
        vz: Union[Potential, Callable[[np.ndarray], np.ndarray]],
        unit_system: Optional[Literal["dimensionless", "si"]] = None
    ):
        units = {p.unit_system for p in (vx, vy, vz) if isinstance(p, Potential)}
        if len(units) > 1:
            raise ValueError(f"Incompatible unit systems in SeparablePotential3D: {units}.")
        resolved_unit: Literal["dimensionless", "si"] = unit_system or (next(iter(units)) if units else "dimensionless")
        super().__init__(dimensions=3, unit_system=resolved_unit)
        self.vx = vx
        self.vy = vy
        self.vz = vz

    def _evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (
            np.asarray(self.vx(x), dtype=np.float64)
            + np.asarray(self.vy(y), dtype=np.float64)
            + np.asarray(self.vz(z), dtype=np.float64)
        )


class SphericallySymmetricPotential3D(MultiDimensionalPotential):
    """General spherically symmetric 3D potential V(r) evaluated on Cartesian coordinates."""

    def __init__(
        self,
        radial_function: Callable[[np.ndarray], np.ndarray],
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(dimensions=3, unit_system=unit_system)
        if not callable(radial_function):
            raise TypeError("radial_function must be callable: f(r) -> V(r).")
        if len(center) != 3 or not all(math.isfinite(c) for c in center):
            raise ValueError("center must be a finite 3-tuple.")
        self.radial_function = radial_function
        self.center = (float(center[0]), float(center[1]), float(center[2]))

    def _evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        r = np.sqrt(
            (x - self.center[0]) ** 2
            + (y - self.center[1]) ** 2
            + (z - self.center[2]) ** 2
        )
        return np.asarray(self.radial_function(r), dtype=np.float64)


class RadialCoulombSoftCore3D(SphericallySymmetricPotential3D):
    """
    Regularized 3D soft-core Coulomb potential:
        V(r) = -strength / sqrt(r^2 + softening^2)
    Avoids Cartesian grid singularity at r = 0 while preserving -k/r asymptotic tail.
    """

    def __init__(
        self,
        strength: float = 1.0,
        softening: float = 0.25,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        if strength == 0.0 or not math.isfinite(strength):
            raise ValueError("strength must be finite and non-zero.")
        if softening <= 0.0 or not math.isfinite(softening):
            raise ValueError("softening length must be finite and strictly positive.")
        self.strength = float(strength)
        self.softening = float(softening)
        super().__init__(
            radial_function=lambda r: -self.strength / np.sqrt((r ** 2) + (self.softening ** 2)),
            center=center,
            unit_system=unit_system
        )
