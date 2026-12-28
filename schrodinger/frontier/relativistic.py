"""1+1D Relativistic Dirac Equation Split-Operator FFT (Lab 23: Klein Tunneling & Zitterbewegung)."""
from __future__ import annotations
import numpy as np
from typing import Dict, Any


def evolve_dirac_1d(
    mode: str = "klein_step",
    v0: float = 320.0,
    width: float = 0.01,
    k0: float = 12.0,
    c: float = 10.0,
    n_points: int = 256,
    dt: float = 0.004,
    steps: int = 120,
) -> Dict[str, Any]:
    """Exact unitary 2-component spinor Split-Operator FFT propagator for 1+1D Dirac equation."""
    if mode == "zitter":
        c = 3.0
    mc2 = c * c
    x = np.linspace(-10.0, 10.0, n_points, endpoint=False)
    dx = float(x[1] - x[0])
    k = 2.0 * np.pi * np.fft.fftfreq(n_points, d=dx)
    Ek = np.sqrt((c * k) ** 2 + mc2 ** 2)

    if mode == "klein_step":
        V = 0.5 * v0 * (1.0 + np.tanh((x - 0.5) / max(0.005, width)))
    elif mode == "klein_barrier":
        V = np.where((x >= 0.0) & (x <= 2.0), v0, 0.0)
    else:
        V = np.zeros_like(x)

    E0 = float(np.sqrt((c * k0) ** 2 + mc2 ** 2))
    env = np.exp(-((x + 4.5) ** 2) / (4.0 * 0.72 ** 2)) * np.exp(1j * k0 * x)
    if mode == "zitter":
        u1 = env * (E0 + mc2) + env * (c * k0)
        u2 = env * (c * k0) - env * (E0 + mc2)
    else:
        u1 = env * (E0 + mc2)
        u2 = env * (c * k0)
    norm0 = float(np.sqrt(np.sum(np.abs(u1) ** 2 + np.abs(u2) ** 2) * dx))
    u1 /= norm0
    u2 /= norm0

    cosE = np.cos(Ek * dt)
    sinE = np.sin(Ek * dt)
    phase_v = np.exp(-0.5j * V * dt)

    exp_x_hist = []
    for _ in range(steps):
        u1 *= phase_v
        u2 *= phase_v
        U1 = np.fft.fft(u1)
        U2 = np.fft.fft(u2)
        U1n = (cosE - 1j * (mc2 / Ek) * sinE) * U1 - 1j * (c * k / Ek) * sinE * U2
        U2n = -1j * (c * k / Ek) * sinE * U1 + (cosE + 1j * (mc2 / Ek) * sinE) * U2
        u1 = np.fft.ifft(U1n) * phase_v
        u2 = np.fft.ifft(U2n) * phase_v
        dens = np.abs(u1) ** 2 + np.abs(u2) ** 2
        exp_x_hist.append(float(np.sum(x * dens) * dx))

    dens = np.abs(u1) ** 2 + np.abs(u2) ** 2
    final_norm = float(np.sum(dens) * dx)
    transmission = float(np.sum(dens[x > 0.5]) * dx)
    return {
        "x": x,
        "V": V,
        "u1": u1,
        "u2": u2,
        "density": dens,
        "norm": final_norm,
        "transmission": transmission,
        "expectation_x": np.array(exp_x_hist),
        "E0": E0,
        "mc2": mc2,
    }
