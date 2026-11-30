"""
Complex-preserving NumPy FFT engine for spectral quantum mechanics.

Normalization conventions explicitly supported:
  1. 'backward' (NumPy default):
       X_m = sum_j x_j exp(-i 2pi m j / N),   x_j = (1/N) sum_m X_m exp(+i 2pi m j / N)
  2. 'ortho' (Unitary DFT):
       X_m = (1/sqrt(N)) sum_j x_j exp(-i 2pi m j / N)   (preserves discrete l2 norm)
  3. Continuous physics momentum-space wavefunction (to_momentum_space):
       psi_tilde(k_m) = (dx / sqrt(2*pi)) * exp(-i k_m x_min) * FFT(psi)_m
     satisfying Parseval's identity in continuous units:
       sum_m |psi_tilde(k_m)|^2 * dk == sum_j |psi(x_j)|^2 * dx == 1.
  4. Fourier series coefficients (fourier_coefficients) for psi(x) = sum_m c_m exp(i k_m x):
       c_m = (1/N) * exp(-i k_m x_min) * FFT(psi)_m.
"""

from dataclasses import dataclass
import math
from typing import Literal, Optional, Tuple
import numpy as np

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from .grid import FourierGrid, resolve_hbar


FFTNormMode = Literal["backward", "ortho", "forward"]


@dataclass
class FFTRoundtripReport:
    """Validation diagnostics for forward + inverse FFT reconstruction."""
    max_absolute_error: float
    l2_relative_error: float
    parseval_error: float
    precision: str
    passed: bool


class FourierTransformEngine:
    """
    FFT computation engine preserving complex wavefunctions, domain-shift phases,
    momentum-space normalization, and spectral filtering utilities.
    """

    @staticmethod
    def _cast_for_grid(arr: np.ndarray, grid: FourierGrid) -> np.ndarray:
        target = grid.complex_dtype
        return arr.astype(target, copy=False)

    @classmethod
    def forward(
        cls,
        psi: np.ndarray,
        grid: FourierGrid,
        norm: FFTNormMode = "backward",
        axis: int = -1
    ) -> np.ndarray:
        """Computes complex forward 1D FFT along `axis` without discarding imaginary data."""
        arr = grid.validate_array(psi, axis=axis)
        res = np.fft.fft(cls._cast_for_grid(arr, grid), axis=axis, norm=norm)
        return res.astype(grid.complex_dtype, copy=False)

    @classmethod
    def inverse(
        cls,
        psi_hat: np.ndarray,
        grid: FourierGrid,
        norm: FFTNormMode = "backward",
        axis: int = -1
    ) -> np.ndarray:
        """Computes complex inverse 1D FFT along `axis` preserving complex amplitudes."""
        arr = grid.validate_array(psi_hat, axis=axis)
        res = np.fft.ifft(cls._cast_for_grid(arr, grid), axis=axis, norm=norm)
        return res.astype(grid.complex_dtype, copy=False)

    @classmethod
    def fourier_coefficients(
        cls,
        psi: np.ndarray,
        grid: FourierGrid,
        axis: int = -1
    ) -> np.ndarray:
        """
        Extracts exact Fourier series coefficients c_k satisfying:
            psi(x) = sum_k c_k * exp(i * k * x)
        including the origin-shift phase factor exp(-i * k * x_min).
        """
        raw = cls.forward(psi, grid, norm="backward", axis=axis)
        phase = np.exp(-1j * grid.k.astype(np.float64) * grid.x_min)
        shape = [1] * raw.ndim
        shape[axis] = grid.points
        coeffs = (raw / grid.points) * phase.reshape(shape)
        return coeffs.astype(grid.complex_dtype, copy=False)

    @classmethod
    def reconstruct_from_coefficients(
        cls,
        coeffs: np.ndarray,
        grid: FourierGrid,
        axis: int = -1
    ) -> np.ndarray:
        """Reconstructs psi(x) = sum_k c_k * exp(i * k * x) from Fourier coefficients c_k."""
        arr = grid.validate_array(coeffs, axis=axis)
        phase = np.exp(1j * grid.k.astype(np.float64) * grid.x_min)
        shape = [1] * arr.ndim
        shape[axis] = grid.points
        scaled = arr * grid.points * phase.reshape(shape)
        return cls.inverse(scaled, grid, norm="backward", axis=axis)

    @classmethod
    def to_momentum_space(
        cls,
        psi: np.ndarray,
        grid: FourierGrid,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        shifted: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Converts real-space wavefunction psi(x) to continuous-normalized momentum-space
        wavefunction psi_tilde(p) satisfying:
            integral |psi_tilde(p)|^2 dp == integral |psi(x)|^2 dx.

        Returns (p_grid, psi_tilde_p).
        """
        arr = grid.validate_array(psi)
        if arr.ndim != 1:
            raise InvalidGridError("to_momentum_space expects a 1D spatial wavefunction.")
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        p_grid = grid.frequency_grid.momentum(unit_system=unit_system, hbar=hb)
        raw = cls.forward(arr, grid, norm="backward")
        phase = np.exp(-1j * grid.k.astype(np.float64) * grid.x_min)
        # psi_tilde(p) = (dx / sqrt(2 * pi * hbar)) * exp(-i k x_min) * FFT(psi)
        psi_p = (grid.dx / math.sqrt(2.0 * math.pi * hb)) * phase * raw
        psi_p = psi_p.astype(grid.complex_dtype, copy=False)
        if shifted:
            return np.fft.fftshift(p_grid), np.fft.fftshift(psi_p)
        return p_grid, psi_p

    @classmethod
    def from_momentum_space(
        cls,
        psi_p: np.ndarray,
        grid: FourierGrid,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        is_shifted: bool = False
    ) -> np.ndarray:
        """Inverse of `to_momentum_space`, recovering real-space psi(x)."""
        arr = grid.validate_array(psi_p)
        if arr.ndim != 1:
            raise InvalidGridError("from_momentum_space expects a 1D momentum wavefunction.")
        hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
        work = np.fft.ifftshift(arr) if is_shifted else arr
        phase = np.exp(1j * grid.k.astype(np.float64) * grid.x_min)
        raw = work * (math.sqrt(2.0 * math.pi * hb) / grid.dx) * phase
        return cls.inverse(raw, grid, norm="backward")

    @classmethod
    def low_pass_filter(
        cls,
        psi: np.ndarray,
        grid: FourierGrid,
        k_cutoff: Optional[float] = None,
        cutoff_fraction: float = 0.6667,
        smooth_order: Optional[int] = None,
        axis: int = -1
    ) -> np.ndarray:
        """
        Applies a spectral low-pass or exponential Hou-Li filter in Fourier space.
        By default performs standard 2/3-rule dealiasing (cutoff_fraction=2/3).
        """
        arr = grid.validate_array(psi, axis=axis)
        k_abs = np.abs(grid.k.astype(np.float64))
        k_nyq = grid.frequency_grid.nyquist_wavenumber

        if k_cutoff is not None:
            if k_cutoff <= 0.0:
                raise InvalidPhysicalParameterError("k_cutoff must be strictly positive.")
            kc = float(k_cutoff)
        else:
            if not (0.0 < cutoff_fraction <= 1.0):
                raise InvalidPhysicalParameterError("cutoff_fraction must lie in (0, 1].")
            kc = cutoff_fraction * k_nyq

        if smooth_order is not None:
            if smooth_order < 2:
                raise InvalidPhysicalParameterError("smooth_order must be >= 2.")
            # Exponential spectral filter: exp(-36 * (|k|/k_nyq)^p)
            mask = np.exp(-36.0 * np.power(k_abs / max(k_nyq, 1e-15), int(smooth_order)))
        else:
            mask = (k_abs <= kc + 1e-12).astype(np.float64)

        shape = [1] * arr.ndim
        shape[axis] = grid.points
        hat = cls.forward(arr, grid, axis=axis)
        filtered = cls.inverse(hat * mask.reshape(shape), grid, axis=axis)
        if np.isrealobj(arr) and np.max(np.abs(filtered.imag)) < 1e-12 * max(1.0, float(np.max(np.abs(filtered)))):
            return filtered.real.astype(grid.real_dtype, copy=False)
        return filtered

    @classmethod
    def validate_roundtrip(
        cls,
        psi: np.ndarray,
        grid: FourierGrid,
        tolerance: Optional[float] = None
    ) -> FFTRoundtripReport:
        """Validates IFFT(FFT(psi)) == psi and discrete Parseval identity."""
        arr = grid.validate_array(psi)
        if arr.ndim != 1:
            raise InvalidGridError("validate_roundtrip expects a 1D array.")
        tol = tolerance if tolerance is not None else (1e-12 if grid.precision.value == "float64" else 1e-5)

        hat = cls.forward(arr, grid, norm="ortho")
        rec = cls.inverse(hat, grid, norm="ortho")
        diff = rec - arr.astype(grid.complex_dtype, copy=False)
        max_err = float(np.max(np.abs(diff)))
        denom = max(float(np.linalg.norm(arr)), 1e-15)
        rel_l2 = float(np.linalg.norm(diff) / denom)

        norm_x = float(np.sum(np.abs(arr) ** 2))
        norm_k = float(np.sum(np.abs(hat) ** 2))
        parseval_err = abs(norm_x - norm_k) / max(norm_x, 1e-15)

        return FFTRoundtripReport(
            max_absolute_error=max_err,
            l2_relative_error=rel_l2,
            parseval_error=float(parseval_err),
            precision=grid.precision.value,
            passed=(max_err <= tol and parseval_err <= tol)
        )
