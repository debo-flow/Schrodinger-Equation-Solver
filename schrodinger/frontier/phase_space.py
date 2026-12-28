"""Discrete Wigner phase-space quasiprobability W(x, p) & negativity (Lab 21)."""
from __future__ import annotations
import numpy as np
from typing import Dict, Any


def compute_wigner_1d(x: np.ndarray, psi: np.ndarray, hbar: float = 1.0) -> Dict[str, Any]:
    """Computes discrete 1D Wigner function W(x, p) via O(N^2 log N) FFT."""
    x_arr = np.asarray(x, dtype=np.float64)
    psi_arr = np.asarray(psi, dtype=np.complex128)
    n = len(x_arr)
    dx = float(x_arr[1] - x_arr[0])
    norm = np.sqrt(np.sum(np.abs(psi_arr) ** 2) * dx)
    if norm <= 0:
        raise ValueError("Wavefunction must have positive norm.")
    psi_arr = psi_arr / norm

    half = n // 2
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        corr = np.zeros(n, dtype=np.complex128)
        for k_idx in range(n):
            k = k_idx if k_idx < half else k_idx - n
            if 0 <= i + k < n and 0 <= i - k < n:
                corr[k_idx] = psi_arr[i + k] * np.conj(psi_arr[i - k])
        W[:, i] = np.fft.fftshift(np.fft.fft(corr).real) * (dx / (np.pi * hbar))

    dp = np.pi * hbar / (n * dx)
    p = (np.arange(n) - half) * dp
    total_norm = float(np.sum(W) * dx * dp)
    negativity = float(np.sum(np.abs(W)) * dx * dp - 1.0)
    return {
        "x": x_arr,
        "p": p,
        "W": W,
        "norm": total_norm,
        "negativity": max(0.0, negativity),
        "w_min": float(np.min(W)),
        "w_max": float(np.max(W)),
        "marginal_x": np.sum(W, axis=0) * dp,
        "marginal_p": np.sum(W, axis=1) * dx,
    }
