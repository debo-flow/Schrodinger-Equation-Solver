"""
Spherical Bessel, Neumann, Hankel & Riccati-Bessel Function Engine (Milestone 35).

Wraps `scipy.special.spherical_jn` and `scipy.special.spherical_yn` directly:
  - Spherical Bessel:       j_l(x),  j_l'(x)
  - Spherical Neumann:      n_l(x),  n_l'(x)
  - Spherical Hankel:       h_l^(1)(x) = j_l(x) + i * n_l(x)
                            h_l^(2)(x) = j_l(x) - i * n_l(x)
  - Riccati-Bessel:         j_hat_l(x) = x * j_l(x),  j_hat_l'(x) = j_l(x) + x * j_l'(x)
                            n_hat_l(x) = x * n_l(x),  n_hat_l'(x) = n_l(x) + x * n_l'(x)
  - Exact Wronskian:        W[j_l, n_l](x) = 1 / x^2,   W[j_hat_l, n_hat_l](x) = +1.
"""

from typing import Tuple, Union
import numpy as np
from scipy import special

from schrodinger.exceptions import InvalidPhysicalParameterError


ArrayOrScalar = Union[float, np.ndarray]


class SphericalBesselEngine:
    """Validated SciPy-backed spherical Bessel, Neumann, Hankel, and Riccati-Bessel utilities."""

    @staticmethod
    def _validate_l_x(l: int, x: ArrayOrScalar, allow_zero: bool = True) -> Tuple[int, np.ndarray, bool]:
        if isinstance(l, bool) or not isinstance(l, (int, np.integer)) or int(l) < 0:
            raise InvalidPhysicalParameterError(f"Angular momentum l must be an integer >= 0. Got: {l!r}.")
        is_scalar = np.ndim(x) == 0
        arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        if not np.all(np.isfinite(arr)):
            raise InvalidPhysicalParameterError("Argument x contains NaN or Inf.")
        if allow_zero:
            if np.any(arr < 0.0):
                raise InvalidPhysicalParameterError("Argument x must be >= 0.")
        else:
            if np.any(arr <= 0.0):
                raise InvalidPhysicalParameterError("Argument x must be strictly > 0 (singular at x = 0).")
        return int(l), arr, is_scalar

    @classmethod
    def j(cls, l: int, x: ArrayOrScalar, derivative: bool = False) -> Union[float, np.ndarray]:
        """Spherical Bessel function j_l(x) or its first derivative j_l'(x)."""
        li, arr, is_scalar = cls._validate_l_x(l, x, allow_zero=True)
        out = np.asarray(special.spherical_jn(li, arr, derivative=derivative), dtype=np.float64)
        return float(out[0]) if is_scalar else out.reshape(np.asarray(x).shape)

    @classmethod
    def n(cls, l: int, x: ArrayOrScalar, derivative: bool = False) -> Union[float, np.ndarray]:
        """Spherical Neumann (second-kind) function n_l(x) or n_l'(x) for x > 0."""
        li, arr, is_scalar = cls._validate_l_x(l, x, allow_zero=False)
        out = np.asarray(special.spherical_yn(li, arr, derivative=derivative), dtype=np.float64)
        return float(out[0]) if is_scalar else out.reshape(np.asarray(x).shape)

    @classmethod
    def h1(cls, l: int, x: ArrayOrScalar, derivative: bool = False) -> Union[complex, np.ndarray]:
        """Outgoing spherical Hankel function of the first kind h_l^(1)(x) = j_l(x) + i n_l(x)."""
        jv = cls.j(l, x, derivative=derivative)
        nv = cls.n(l, x, derivative=derivative)
        out = np.asarray(jv) + 1j * np.asarray(nv)
        return complex(out.item()) if np.ndim(x) == 0 else out

    @classmethod
    def h2(cls, l: int, x: ArrayOrScalar, derivative: bool = False) -> Union[complex, np.ndarray]:
        """Incoming spherical Hankel function of the second kind h_l^(2)(x) = j_l(x) - i n_l(x)."""
        jv = cls.j(l, x, derivative=derivative)
        nv = cls.n(l, x, derivative=derivative)
        out = np.asarray(jv) - 1j * np.asarray(nv)
        return complex(out.item()) if np.ndim(x) == 0 else out

    @classmethod
    def riccati_j(cls, l: int, x: ArrayOrScalar) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Returns (j_hat_l(x), j_hat_l'(x)) where j_hat_l(x) = x * j_l(x)."""
        li, arr, is_scalar = cls._validate_l_x(l, x, allow_zero=True)
        jv = np.asarray(special.spherical_jn(li, arr, derivative=False), dtype=np.float64)
        djv = np.asarray(special.spherical_jn(li, arr, derivative=True), dtype=np.float64)
        val = arr * jv
        dval = jv + arr * djv
        if is_scalar:
            return float(val[0]), float(dval[0])
        shp = np.asarray(x).shape
        return val.reshape(shp), dval.reshape(shp)

    @classmethod
    def riccati_n(cls, l: int, x: ArrayOrScalar) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Returns (n_hat_l(x), n_hat_l'(x)) where n_hat_l(x) = x * n_l(x) for x > 0."""
        li, arr, is_scalar = cls._validate_l_x(l, x, allow_zero=False)
        nv = np.asarray(special.spherical_yn(li, arr, derivative=False), dtype=np.float64)
        dnv = np.asarray(special.spherical_yn(li, arr, derivative=True), dtype=np.float64)
        val = arr * nv
        dval = nv + arr * dnv
        if is_scalar:
            return float(val[0]), float(dval[0])
        shp = np.asarray(x).shape
        return val.reshape(shp), dval.reshape(shp)

    @classmethod
    def wronskian_riccati(cls, l: int, x: float) -> float:
        """Evaluates W[j_hat_l, n_hat_l](x) = j_hat_l * n_hat_l' - j_hat_l' * n_hat_l (identically +1)."""
        jh, djh = cls.riccati_j(l, float(x))
        nh, dnh = cls.riccati_n(l, float(x))
        return float(jh * dnh - djh * nh)

    @classmethod
    def verify_recurrence(cls, l: int, x: float) -> Tuple[bool, float]:
        """Verifies recurrence f_{l-1}(x) + f_{l+1}(x) = ((2l+1)/x) f_l(x) for j_l and n_l (l >= 1)."""
        if l < 1:
            raise InvalidPhysicalParameterError("Three-term recurrence verification requires l >= 1.")
        xv = float(x)
        err_j = abs((cls.j(l - 1, xv) + cls.j(l + 1, xv)) - ((2 * l + 1) / xv) * cls.j(l, xv))
        err_n = abs((cls.n(l - 1, xv) + cls.n(l + 1, xv)) - ((2 * l + 1) / xv) * cls.n(l, xv))
        scale = max(abs(cls.j(l, xv)), abs(cls.n(l, xv)), 1.0)
        rel = max(err_j, err_n) / scale
        return rel < 1e-11, float(rel)
