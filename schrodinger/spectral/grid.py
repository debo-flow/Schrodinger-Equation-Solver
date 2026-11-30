"""
Fourier spatial and frequency grid engine for periodic spectral methods.

Mathematical convention:
  A periodic domain [x_min, x_max) of length L = x_max - x_min with N samples
  uses the half-open uniform grid:
      x_j = x_min + j * dx,   dx = L / N,   j = 0, 1, ..., N - 1.
  Excluding x_max prevents duplicate sampling of the periodic endpoint x_N = x_0,
  which is mandatory for discrete Fourier orthogonality and spectral accuracy.
"""

from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import BoundaryConditionError, InvalidGridError, InvalidPhysicalParameterError
from schrodinger.numerical.grid import BoundaryCondition, Precision, SpatialGrid


HBAR_SI: float = 1.054571817e-34


def resolve_hbar(
    unit_system: Literal["dimensionless", "si"] = "dimensionless",
    hbar: Optional[float] = None
) -> float:
    """Resolves reduced Planck constant hbar for dimensionless or SI units."""
    if unit_system not in ("dimensionless", "si"):
        raise InvalidPhysicalParameterError(
            f"unit_system must be 'dimensionless' or 'si'. Received: '{unit_system}'."
        )
    if hbar is not None:
        val = float(hbar)
        if not math.isfinite(val) or val <= 0.0:
            raise InvalidPhysicalParameterError(f"hbar must be finite and > 0. Received: {hbar}.")
        return val
    return 1.0 if unit_system == "dimensionless" else HBAR_SI


@dataclass(frozen=True)
class FourierFrequencyGrid:
    """
    Immutable wavenumber and frequency grid aligned with NumPy's standard FFT ordering:
      - k = 2 * pi * fftfreq(N, d=dx)
      - dk = 2 * pi / L
      - k_max = pi / dx (Nyquist wavenumber)
    """
    points: int
    length: float
    dx: float
    dk: float
    frequencies: np.ndarray
    wavenumbers: np.ndarray
    k_squared: np.ndarray
    nyquist_wavenumber: float
    nyquist_index: Optional[int]
    precision: Precision

    @classmethod
    def build(
        cls,
        points: int,
        length: float,
        precision: Precision = Precision.FLOAT64
    ) -> "FourierFrequencyGrid":
        if not isinstance(points, (int, np.integer)) or int(points) < 4:
            raise InvalidGridError(f"FourierFrequencyGrid requires integer points >= 4. Received: {points}.")
        if not math.isfinite(length) or length <= 0.0:
            raise InvalidGridError(f"Domain length must be finite and > 0. Received: {length}.")

        n = int(points)
        dx = float(length) / n
        dk = 2.0 * math.pi / float(length)
        dtype = np.float64 if precision == Precision.FLOAT64 else np.float32

        freqs = np.fft.fftfreq(n, d=dx).astype(dtype, copy=False)
        k = (2.0 * np.pi * freqs).astype(dtype, copy=False)
        k_sq = (k * k).astype(dtype, copy=False)
        nyq_idx = (n // 2) if (n % 2 == 0) else None
        nyq_k = float(math.pi / dx)

        freqs.setflags(write=False)
        k.setflags(write=False)
        k_sq.setflags(write=False)

        return cls(
            points=n,
            length=float(length),
            dx=dx,
            dk=dk,
            frequencies=freqs,
            wavenumbers=k,
            k_squared=k_sq,
            nyquist_wavenumber=nyq_k,
            nyquist_index=nyq_idx,
            precision=precision
        )

    def momentum(
        self,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ) -> np.ndarray:
        """Returns physical momentum grid p = hbar * k in NumPy FFT ordering."""
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        return hb * self.wavenumbers

    def shifted_wavenumbers(self) -> np.ndarray:
        """Returns monotonically ordered wavenumbers via np.fft.fftshift for plotting."""
        return np.fft.fftshift(self.wavenumbers)


class FourierGrid:
    """
    Periodic 1D spatial grid paired with its cached FourierFrequencyGrid.

    Integrates cleanly with Milestone 3's `SpatialGrid` while strictly enforcing
    periodic boundary conditions and half-open endpoint sampling.
    """

    def __init__(
        self,
        x_min: float,
        x_max: float,
        points: int,
        precision: Precision = Precision.FLOAT64,
        boundary_condition: BoundaryCondition = BoundaryCondition.PERIODIC
    ):
        if boundary_condition != BoundaryCondition.PERIODIC:
            raise BoundaryConditionError(
                f"FourierGrid requires BoundaryCondition.PERIODIC (received {boundary_condition}). "
                "Fourier spectral methods assume periodicity; do not silently treat Dirichlet or Neumann "
                "problems as periodic."
            )
        if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
            raise InvalidGridError(f"Invalid periodic domain bounds: ({x_min}, {x_max}).")
        if not isinstance(points, (int, np.integer)) or int(points) < 4:
            raise InvalidGridError(f"FourierGrid requires integer points >= 4. Received: {points}.")

        self._x_min = float(x_min)
        self._x_max = float(x_max)
        self._length = float(x_max - x_min)
        self._points = int(points)
        self._dx = self._length / self._points
        self._precision = precision
        self._boundary_condition = BoundaryCondition.PERIODIC

        self._real_dtype = np.float64 if precision == Precision.FLOAT64 else np.float32
        self._complex_dtype = np.complex128 if precision == Precision.FLOAT64 else np.complex64

        self._x = np.linspace(
            self._x_min, self._x_max, self._points, endpoint=False, dtype=self._real_dtype
        )
        self._x.setflags(write=False)
        self._frequency_grid = SpectralGridManager.get_frequency_grid(
            points=self._points, length=self._length, precision=precision
        )

    @classmethod
    def from_spatial_grid(cls, grid: SpatialGrid) -> "FourierGrid":
        """Converts a periodic SpatialGrid into a FourierGrid; rejects non-periodic grids."""
        if grid.boundary_condition != BoundaryCondition.PERIODIC:
            raise BoundaryConditionError(
                f"Cannot construct FourierGrid from SpatialGrid with boundary_condition={grid.boundary_condition}. "
                "Only BoundaryCondition.PERIODIC is compatible with Fourier spectral methods."
            )
        return cls(
            x_min=grid.x_min,
            x_max=grid.x_max,
            points=grid.points,
            precision=grid.precision,
            boundary_condition=BoundaryCondition.PERIODIC
        )

    def to_spatial_grid(self) -> SpatialGrid:
        """Creates an interoperable periodic SpatialGrid covering the same domain and resolution."""
        return SpatialGrid(
            x_min=self._x_min,
            x_max=self._x_max,
            points=self._points,
            precision=self._precision,
            boundary_condition=BoundaryCondition.PERIODIC
        )

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def x_max(self) -> float:
        return self._x_max

    @property
    def length(self) -> float:
        return self._length

    @property
    def points(self) -> int:
        return self._points

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def dk(self) -> float:
        return self._frequency_grid.dk

    @property
    def precision(self) -> Precision:
        return self._precision

    @property
    def real_dtype(self) -> np.dtype:
        return np.dtype(self._real_dtype)

    @property
    def complex_dtype(self) -> np.dtype:
        return np.dtype(self._complex_dtype)

    @property
    def boundary_condition(self) -> BoundaryCondition:
        return self._boundary_condition

    @property
    def x(self) -> np.ndarray:
        return self._x

    @property
    def grid(self) -> np.ndarray:
        """Alias matching SpatialGrid.grid for interface consistency."""
        return self._x

    @property
    def frequency_grid(self) -> FourierFrequencyGrid:
        return self._frequency_grid

    @property
    def k(self) -> np.ndarray:
        return self._frequency_grid.wavenumbers

    @property
    def k_squared(self) -> np.ndarray:
        return self._frequency_grid.k_squared

    def validate_array(self, array: np.ndarray, axis: int = -1) -> np.ndarray:
        """Validates array finiteness and matching length along `axis` without discarding complex data."""
        arr = np.asarray(array)
        if arr.ndim == 0:
            raise InvalidGridError("Expected a 1D or N-D array compatible with FourierGrid; received scalar.")
        if arr.shape[axis] != self._points:
            raise InvalidGridError(
                f"Array length along axis {axis} ({arr.shape[axis]}) does not match FourierGrid.points ({self._points})."
            )
        if not np.all(np.isfinite(arr)):
            raise InvalidGridError("Input array contains NaN or Inf values.")
        return arr

    def integrate(self, field: np.ndarray) -> Union[float, complex]:
        """
        Spectrally accurate periodic trapezoidal quadrature on [x_min, x_max):
            integral(f) ≈ dx * sum_{j=0}^{N-1} f(x_j).
        Converges exponentially for analytic periodic functions.
        """
        arr = self.validate_array(field)
        if arr.ndim != 1:
            raise InvalidGridError("FourierGrid.integrate expects a 1D array.")
        val = self._dx * np.sum(arr)
        return complex(val) if np.iscomplexobj(arr) else float(val)

    def inner_product(self, psi_a: np.ndarray, psi_b: np.ndarray) -> complex:
        """Periodic L2 inner product <psi_a | psi_b> = dx * sum(conj(psi_a) * psi_b)."""
        a = self.validate_array(psi_a)
        b = self.validate_array(psi_b)
        return complex(self._dx * np.vdot(a, b))

    def norm(self, psi: np.ndarray) -> float:
        """Periodic L2 norm sqrt(integral |psi(x)|^2 dx)."""
        arr = self.validate_array(psi)
        return float(math.sqrt(max(0.0, float(self._dx * np.sum(np.abs(arr) ** 2)))))

    def normalize(self, psi: np.ndarray) -> np.ndarray:
        """Returns a normalized copy of `psi` with periodic L2 norm equal to 1."""
        arr = self.validate_array(psi)
        nrm = self.norm(arr)
        if nrm <= 1e-15:
            raise InvalidGridError("Cannot normalize near-zero wavefunction on FourierGrid.")
        return arr / nrm


class SpectralGridManager:
    """Factory and cache manager for reusable FourierGrid and FourierFrequencyGrid instances."""

    _freq_cache: Dict[Tuple[int, float, Precision], FourierFrequencyGrid] = {}

    @classmethod
    def get_frequency_grid(
        cls,
        points: int,
        length: float,
        precision: Precision = Precision.FLOAT64
    ) -> FourierFrequencyGrid:
        key = (int(points), round(float(length), 14), precision)
        if key not in cls._freq_cache:
            if len(cls._freq_cache) >= 128:
                cls._freq_cache.clear()
            cls._freq_cache[key] = FourierFrequencyGrid.build(points=points, length=length, precision=precision)
        return cls._freq_cache[key]

    @staticmethod
    def create_periodic_grid(
        x_min: float,
        x_max: float,
        points: int,
        precision: Precision = Precision.FLOAT64
    ) -> FourierGrid:
        return FourierGrid(x_min=x_min, x_max=x_max, points=points, precision=precision)

    @staticmethod
    def create_centered_grid(
        length: float,
        points: int,
        precision: Precision = Precision.FLOAT64
    ) -> FourierGrid:
        """Creates a symmetric periodic grid on [-L/2, L/2)."""
        if not math.isfinite(length) or length <= 0.0:
            raise InvalidGridError(f"Period length must be finite and > 0. Received: {length}.")
        return FourierGrid(-0.5 * length, 0.5 * length, points=points, precision=precision)

    @classmethod
    def clear_cache(cls) -> None:
        cls._freq_cache.clear()
