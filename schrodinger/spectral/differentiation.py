"""
Fourier spectral differentiation engine supporting 1st, 2nd, and arbitrary n-th order
derivatives in real space and Fourier space.

Mathematical convention:
  For psi(x) = sum_k c_k exp(i k x),
      d^n psi / dx^n = sum_k (i k)^n c_k exp(i k x).

Nyquist convention (even N):
  For odd derivative orders n = 1, 3, ..., the Nyquist frequency k_{N/2} = -pi/dx
  is unsymmetric; setting its multiplier to 0 ensures that real periodic functions
  differentiate to strictly real functions and that the 1st derivative operator is
  skew-Hermitian (so p = -i hbar d/dx is strictly Hermitian).
  For even orders n = 2, 4, ..., (-k^2)^{n/2} is real and retains the Nyquist mode,
  preserving negative semi-definiteness of d^2/dx^2 and positive semi-definiteness of T.

Limitations:
  Non-periodic functions or functions with discontinuities exhibit Gibbs oscillations
  and degrade from exponential convergence to O(1/N) or non-convergent pointwise error.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.logging_config import emit_numerical_warning
from .grid import FourierGrid
from .fft_engine import FourierTransformEngine


@dataclass
class DerivativeValidationResult:
    """Analytical validation report for a spectral derivative test function."""
    name: str
    order: int
    points: int
    max_absolute_error: float
    l2_error: float
    passed: bool


class SpectralDifferentiationEngine:
    """Vectorized 1st, 2nd, and higher-order Fourier spectral differentiation."""

    @staticmethod
    def derivative_multiplier(
        grid: FourierGrid,
        order: int = 1,
        zero_nyquist_for_odd: bool = True
    ) -> np.ndarray:
        """Returns the Fourier-space multiplier (i * k)^order in NumPy FFT order."""
        if not isinstance(order, (int, np.integer)) or int(order) < 0:
            raise InvalidPhysicalParameterError(f"Derivative order must be a non-negative integer. Received: {order}.")
        n_ord = int(order)
        if n_ord == 0:
            return np.ones(grid.points, dtype=grid.complex_dtype)

        if n_ord > 6:
            emit_numerical_warning(
                f"High-order spectral derivative (order={n_ord}) amplifies roundoff noise as (k_max)^{n_ord}."
            )
        if grid.precision.value == "float32" and n_ord >= 3:
            emit_numerical_warning(
                f"Order-{n_ord} spectral derivative in float32 may lose precision due to k^{n_ord} scaling."
            )

        k64 = grid.k.astype(np.float64)
        if n_ord % 2 == 0:
            # Purely real multiplier: (-1)^(n/2) * k^n
            sign = -1.0 if ((n_ord // 2) % 2 == 1) else 1.0
            mult = (sign * np.power(k64, n_ord)).astype(grid.real_dtype)
        else:
            mult = np.power(1j * k64, n_ord).astype(grid.complex_dtype)
            if zero_nyquist_for_odd and grid.frequency_grid.nyquist_index is not None:
                mult[grid.frequency_grid.nyquist_index] = 0.0
        return mult

    @classmethod
    def differentiate_fourier(
        cls,
        psi_hat: np.ndarray,
        grid: FourierGrid,
        order: int = 1,
        axis: int = -1,
        zero_nyquist_for_odd: bool = True
    ) -> np.ndarray:
        """Applies (i * k)^order directly in Fourier space (vectorized over arbitrary axes)."""
        arr = grid.validate_array(psi_hat, axis=axis)
        mult = cls.derivative_multiplier(grid, order=order, zero_nyquist_for_odd=zero_nyquist_for_odd)
        shape = [1] * arr.ndim
        shape[axis] = grid.points
        return (arr * mult.reshape(shape)).astype(grid.complex_dtype, copy=False)

    @classmethod
    def differentiate(
        cls,
        psi: np.ndarray,
        grid: FourierGrid,
        order: int = 1,
        axis: int = -1,
        zero_nyquist_for_odd: bool = True
    ) -> np.ndarray:
        """
        Computes d^order(psi) / dx^order via FFT -> multiply by (i*k)^order -> IFFT.
        Preserves complex outputs for complex inputs; returns real array for real inputs
        only when the imaginary residual is purely numerical roundoff.
        """
        arr = grid.validate_array(psi, axis=axis)
        if order == 0:
            return arr.copy()

        hat = FourierTransformEngine.forward(arr, grid, axis=axis)
        d_hat = cls.differentiate_fourier(
            hat, grid, order=order, axis=axis, zero_nyquist_for_odd=zero_nyquist_for_odd
        )
        d_psi = FourierTransformEngine.inverse(d_hat, grid, axis=axis)

        if np.isrealobj(arr):
            scale = max(1.0, float(np.max(np.abs(d_psi))))
            imag_tol = 1e-10 if grid.precision.value == "float64" else 1e-4
            if float(np.max(np.abs(d_psi.imag))) <= imag_tol * scale:
                return d_psi.real.astype(grid.real_dtype, copy=False)
        return d_psi

    @classmethod
    def first_derivative(cls, psi: np.ndarray, grid: FourierGrid, axis: int = -1) -> np.ndarray:
        """Computes d(psi)/dx using Fourier spectral differentiation."""
        return cls.differentiate(psi, grid, order=1, axis=axis)

    @classmethod
    def second_derivative(cls, psi: np.ndarray, grid: FourierGrid, axis: int = -1) -> np.ndarray:
        """Computes d^2(psi)/dx^2 using Fourier spectral differentiation."""
        return cls.differentiate(psi, grid, order=2, axis=axis)

    @classmethod
    def validate_analytical_suite(
        cls,
        points: int = 64,
        tolerance: float = 1e-10
    ) -> List[DerivativeValidationResult]:
        """
        Validates 1st and 2nd spectral derivatives on smooth periodic analytical test functions:
          - sin(x), cos(3x), exp(sin(x)), periodic Gaussian-like exp(2*cos(x)), exp(i*4*x).
        """
        grid = FourierGrid(0.0, 2.0 * np.pi, points=points)
        x = grid.x
        cases: List[tuple] = [
            ("sin(x)", 1, np.sin(x), np.cos(x)),
            ("sin(x)", 2, np.sin(x), -np.sin(x)),
            ("cos(3x)", 1, np.cos(3.0 * x), -3.0 * np.sin(3.0 * x)),
            ("cos(3x)", 2, np.cos(3.0 * x), -9.0 * np.cos(3.0 * x)),
            ("exp(2*cos(x))", 1, np.exp(2.0 * np.cos(x)), -2.0 * np.sin(x) * np.exp(2.0 * np.cos(x))),
            (
                "exp(2*cos(x))", 2, np.exp(2.0 * np.cos(x)),
                (4.0 * np.sin(x) ** 2 - 2.0 * np.cos(x)) * np.exp(2.0 * np.cos(x))
            ),
            ("exp(sin(x))", 1, np.exp(np.sin(x)), np.cos(x) * np.exp(np.sin(x))),
            ("exp(i*4*x)", 1, np.exp(4j * x), 4j * np.exp(4j * x)),
            ("exp(i*4*x)", 2, np.exp(4j * x), -16.0 * np.exp(4j * x))
        ]
        results: List[DerivativeValidationResult] = []
        for name, order, f_val, exact in cases:
            num = cls.differentiate(f_val, grid, order=order)
            diff = num - exact
            max_err = float(np.max(np.abs(diff)))
            l2_err = grid.norm(diff)
            results.append(
                DerivativeValidationResult(
                    name=name,
                    order=order,
                    points=points,
                    max_absolute_error=max_err,
                    l2_error=l2_err,
                    passed=(max_err <= tolerance)
                )
            )
        return results
