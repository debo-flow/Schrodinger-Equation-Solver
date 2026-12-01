"""
Spherical Coordinate Foundation (Physics / ISO 80000-2 Convention).

Conventions:
  - r     in [0, infinity)  : radial distance from origin
  - theta in [0, pi]        : polar angle (colatitude from +z axis)
  - phi   in [0, 2*pi)      : azimuthal angle in xy-plane from +x axis

Transformations:
  x = r * sin(theta) * cos(phi)
  y = r * sin(theta) * sin(phi)
  z = r * cos(theta)
  dV = r^2 * sin(theta) dr dtheta dphi
  dOmega = sin(theta) dtheta dphi
"""

from dataclasses import dataclass
import math
from typing import Callable, Tuple, Union
import numpy as np
from scipy.integrate import trapezoid

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError


ArrayOrScalar = Union[float, np.ndarray]


@dataclass(frozen=True)
class SphericalCoordinates:
    """Validated container for spherical coordinates (r, theta, phi)."""
    r: np.ndarray
    theta: np.ndarray
    phi: np.ndarray

    def __post_init__(self) -> None:
        r_arr = np.asarray(self.r, dtype=np.float64)
        t_arr = np.asarray(self.theta, dtype=np.float64)
        p_arr = np.asarray(self.phi, dtype=np.float64)
        try:
            r_b, t_b, p_b = np.broadcast_arrays(r_arr, t_arr, p_arr)
        except ValueError as exc:
            raise InvalidGridError(f"Spherical coordinate arrays are not broadcast-compatible: {exc}") from exc

        if not (np.all(np.isfinite(r_b)) and np.all(np.isfinite(t_b)) and np.all(np.isfinite(p_b))):
            raise InvalidGridError("Spherical coordinates must be finite.")
        if np.any(r_b < -1e-14):
            raise InvalidGridError(f"Radial coordinate r must be >= 0 (min r = {float(np.min(r_b)):.3e}).")
        if np.any(t_b < -1e-12) or np.any(t_b > math.pi + 1e-12):
            raise InvalidGridError(
                f"Polar angle theta must lie in [0, pi] (received [{float(np.min(t_b)):.3e}, {float(np.max(t_b)):.3e}])."
            )

        r_clean = np.maximum(r_b, 0.0).copy()
        t_clean = np.clip(t_b, 0.0, math.pi).copy()
        p_clean = np.mod(p_b, 2.0 * math.pi).copy()
        r_clean.setflags(write=False)
        t_clean.setflags(write=False)
        p_clean.setflags(write=False)
        object.__setattr__(self, "r", r_clean)
        object.__setattr__(self, "theta", t_clean)
        object.__setattr__(self, "phi", p_clean)


class SphericalCoordinateSystem:
    """Exact bidirectional Cartesian <-> Spherical coordinate transformations and Jacobians."""

    @staticmethod
    def cartesian_to_spherical(
        x: ArrayOrScalar,
        y: ArrayOrScalar,
        z: ArrayOrScalar
    ) -> SphericalCoordinates:
        """Converts Cartesian (x, y, z) to physics-convention spherical (r, theta, phi)."""
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        xb, yb, zb = np.broadcast_arrays(xa, ya, za)
        if not (np.all(np.isfinite(xb)) and np.all(np.isfinite(yb)) and np.all(np.isfinite(zb))):
            raise InvalidGridError("Cartesian coordinates must be finite.")

        r = np.sqrt(xb * xb + yb * yb + zb * zb)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_theta = np.where(r > 0.0, np.clip(zb / r, -1.0, 1.0), 1.0)
        theta = np.arccos(cos_theta)
        phi = np.mod(np.arctan2(yb, xb), 2.0 * math.pi)
        return SphericalCoordinates(r=r, theta=theta, phi=phi)

    @staticmethod
    def spherical_to_cartesian(
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Converts physics-convention spherical (r, theta, phi) to Cartesian (x, y, z)."""
        sc = SphericalCoordinates(r=np.asarray(r), theta=np.asarray(theta), phi=np.asarray(phi))
        sin_t = np.sin(sc.theta)
        x = sc.r * sin_t * np.cos(sc.phi)
        y = sc.r * sin_t * np.sin(sc.phi)
        z = sc.r * np.cos(sc.theta)
        return x, y, z

    @staticmethod
    def volume_element(r: ArrayOrScalar, theta: ArrayOrScalar) -> np.ndarray:
        """Spherical Jacobian factor J(r, theta) = r^2 * sin(theta) in dV = r^2 sin(theta) dr dtheta dphi."""
        ra = np.asarray(r, dtype=np.float64)
        ta = np.asarray(theta, dtype=np.float64)
        if np.any(ra < -1e-14):
            raise InvalidGridError("Radial coordinate r must be >= 0 for volume element.")
        if np.any(ta < -1e-12) or np.any(ta > math.pi + 1e-12):
            raise InvalidGridError("Polar angle theta must lie in [0, pi] for volume element.")
        return (np.maximum(ra, 0.0) ** 2) * np.sin(np.clip(ta, 0.0, math.pi))

    @staticmethod
    def solid_angle_element(theta: ArrayOrScalar) -> np.ndarray:
        """Solid angle Jacobian sin(theta) in dOmega = sin(theta) dtheta dphi."""
        ta = np.asarray(theta, dtype=np.float64)
        if np.any(ta < -1e-12) or np.any(ta > math.pi + 1e-12):
            raise InvalidGridError("Polar angle theta must lie in [0, pi].")
        return np.sin(np.clip(ta, 0.0, math.pi))


# Alias matching architectural naming suggestions
SphericalCoordinateEngine = SphericalCoordinateSystem


class SphericalGrid:
    """
    Separable 3D spherical quadrature grid (r, theta, phi) using Gauss-Legendre
    nodes in cos(theta) for exact spherical harmonic angular integration and
    uniform periodic trapezoidal nodes in phi in [0, 2*pi).
    """

    def __init__(
        self,
        r_nodes: np.ndarray,
        n_theta: int = 32,
        n_phi: int = 64
    ):
        r_arr = np.asarray(r_nodes, dtype=np.float64)
        if r_arr.ndim != 1 or r_arr.size < 2 or not np.all(np.isfinite(r_arr)):
            raise InvalidGridError("SphericalGrid requires a 1D finite array of at least 2 radial nodes.")
        if float(r_arr[0]) < 0.0 or np.any(np.diff(r_arr) <= 0.0):
            raise InvalidGridError("SphericalGrid radial nodes must satisfy 0 <= r_0 < r_1 < ... < r_{N-1}.")
        if not isinstance(n_theta, (int, np.integer)) or int(n_theta) < 4:
            raise InvalidGridError(f"n_theta must be an integer >= 4. Received: {n_theta}.")
        if not isinstance(n_phi, (int, np.integer)) or int(n_phi) < 4:
            raise InvalidGridError(f"n_phi must be an integer >= 4. Received: {n_phi}.")

        self._r = r_arr.copy()
        self._r.setflags(write=False)

        # Gauss-Legendre in mu = cos(theta) in [-1, 1]: d(mu) = -sin(theta) d(theta)
        mu, w_mu = np.polynomial.legendre.leggauss(int(n_theta))
        # Reverse so theta increases from near 0 to near pi
        mu = mu[::-1].copy()
        w_mu = w_mu[::-1].copy()
        theta = np.arccos(np.clip(mu, -1.0, 1.0))
        theta.setflags(write=False)
        w_mu.setflags(write=False)

        # Periodic uniform grid in phi in [0, 2*pi) (exact for Fourier harmonics |m| < n_phi/2)
        phi = np.linspace(0.0, 2.0 * math.pi, int(n_phi), endpoint=False)
        phi.setflags(write=False)
        dphi = (2.0 * math.pi) / int(n_phi)

        self._theta = theta
        self._theta_weights = w_mu  # Incorporates sin(theta) dtheta directly
        self._phi = phi
        self._dphi = float(dphi)

    @property
    def r(self) -> np.ndarray:
        return self._r

    @property
    def theta(self) -> np.ndarray:
        return self._theta

    @property
    def theta_weights(self) -> np.ndarray:
        return self._theta_weights

    @property
    def phi(self) -> np.ndarray:
        return self._phi

    @property
    def dphi(self) -> float:
        return self._dphi

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self._r.size), int(self._theta.size), int(self._phi.size))

    def angular_meshgrid(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns 2D (theta, phi) arrays of shape (n_theta, n_phi)."""
        return np.meshgrid(self._theta, self._phi, indexing="ij")

    def full_meshgrid(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns 3D (r, theta, phi) arrays of shape (n_r, n_theta, n_phi)."""
        return np.meshgrid(self._r, self._theta, self._phi, indexing="ij")


class SphericalIntegrationEngine:
    """High-accuracy numerical integration over solid angle dOmega and 3D spherical volume dV."""

    @staticmethod
    def integrate_solid_angle(
        func_values: np.ndarray,
        grid: SphericalGrid
    ) -> Union[float, complex]:
        """
        Integrates f(theta, phi) over the unit sphere S^2 using Gauss-Legendre in cos(theta)
        and periodic trapezoidal quadrature in phi:
            integral f(theta, phi) sin(theta) dtheta dphi.
        Exact for all spherical harmonic products Y_l^m* Y_{l'}^{m'} with l + l' < 2*n_theta
        and |m - m'| < n_phi.
        """
        arr = np.asarray(func_values)
        expected = (grid.theta.size, grid.phi.size)
        if arr.shape != expected:
            raise InvalidGridError(f"Angular integrand shape {arr.shape} != expected {expected}.")
        # Integrate over phi then over cos(theta)
        phi_int = np.sum(arr, axis=1) * grid.dphi
        total = np.sum(phi_int * grid.theta_weights)
        return complex(total) if np.iscomplexobj(arr) else float(np.real(total))

    @staticmethod
    def integrate_radial(
        values: np.ndarray,
        r: np.ndarray,
        include_r2_jacobian: bool = False
    ) -> Union[float, complex]:
        """Integrates a 1D radial function over r with optional r^2 spherical factor."""
        arr = np.asarray(values)
        r_arr = np.asarray(r, dtype=np.float64)
        if arr.shape != r_arr.shape:
            raise InvalidGridError(f"Radial array shape {arr.shape} != r shape {r_arr.shape}.")
        integrand = arr * (r_arr ** 2) if include_r2_jacobian else arr
        val = trapezoid(integrand, r_arr)
        return complex(val) if np.iscomplexobj(arr) else float(np.real(val))

    @staticmethod
    def integrate_volume_3d(
        field_3d: np.ndarray,
        grid: SphericalGrid
    ) -> Union[float, complex]:
        """
        Integrates a 3D field f(r, theta, phi) over dV = r^2 sin(theta) dr dtheta dphi
        on a `SphericalGrid` of shape (n_r, n_theta, n_phi).
        """
        arr = np.asarray(field_3d)
        if arr.shape != grid.shape:
            raise InvalidGridError(f"3D spherical field shape {arr.shape} != grid.shape {grid.shape}.")
        # Angular integral per radial shell: shape (n_r,)
        ang_per_r = np.tensordot(np.sum(arr, axis=2) * grid.dphi, grid.theta_weights, axes=([1], [0]))
        val = trapezoid(ang_per_r * (grid.r ** 2), grid.r)
        return complex(val) if np.iscomplexobj(arr) else float(np.real(val))

    @staticmethod
    def integrate_separable_3d(
        radial_fn_values: np.ndarray,
        angular_fn_values: np.ndarray,
        grid: SphericalGrid
    ) -> Union[float, complex]:
        """
        Efficiently integrates a separable 3D field g(r) * h(theta, phi) over dV
        without allocating a 3D array: (integral g(r) r^2 dr) * (integral h dOmega).
        """
        r_int = SphericalIntegrationEngine.integrate_radial(radial_fn_values, grid.r, include_r2_jacobian=True)
        a_int = SphericalIntegrationEngine.integrate_solid_angle(angular_fn_values, grid)
        prod = r_int * a_int
        return complex(prod) if (isinstance(prod, complex) and abs(prod.imag) > 0.0) else float(np.real(prod))
