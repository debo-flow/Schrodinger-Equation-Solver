"""Tully Model I Avoided Crossing (Exact 2-Surface) & Adjoint Inverse Potential Design (Lab 47)."""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence
import numpy as np


def _tully_diabatic(x: np.ndarray, A: float = 0.01, B: float = 1.6, C: float = 0.005, D: float = 1.0):
    v11 = np.where(x >= 0.0, A * (1.0 - np.exp(-B * x)), -A * (1.0 - np.exp(B * x)))
    return v11, -v11, C * np.exp(-D * (x ** 2))


def simulate_tully_model_1(p0: float = 15.0, C: float = 0.005, mass: float = 2000.0, n_grid: int = 256, steps: int = 120, dt: float = 10.0) -> Dict[str, Any]:
    x = np.linspace(-15.0, 15.0, int(n_grid), endpoint=False)
    dx = float(x[1] - x[0])
    k = 2.0 * np.pi * np.fft.fftfreq(int(n_grid), d=dx)
    v11, v22, v12 = _tully_diabatic(x, C=float(C))

    v_avg, dv = 0.5 * (v11 + v22), 0.5 * (v11 - v22)
    rad = np.sqrt(dv ** 2 + v12 ** 2)
    rad_safe = np.where(rad > 1e-15, rad, 1.0)
    half_dt = 0.5 * float(dt)
    c_r, s_r, ep = np.cos(rad * half_dt), np.sin(rad * half_dt) / rad_safe, np.exp(-1j * v_avg * half_dt)
    u11, u22, u12 = ep * (c_r - 1j * dv * s_r), ep * (c_r + 1j * dv * s_r), ep * (-1j * v12 * s_r)
    kin_phase = np.exp(-1j * ((k ** 2) / (2.0 * float(mass))) * float(dt))

    psi1 = (np.exp(-((x + 5.0) ** 2) / (4.0 * 0.8 ** 2)) * np.exp(1j * float(p0) * x)).astype(np.complex128)
    psi1 /= math.sqrt(float(np.sum(np.abs(psi1) ** 2) * dx))
    psi2 = np.zeros_like(psi1)

    for _ in range(int(steps)):
        p1, p2 = u11 * psi1 + u12 * psi2, u12 * psi1 + u22 * psi2
        p1, p2 = np.fft.ifft(np.fft.fft(p1) * kin_phase), np.fft.ifft(np.fft.fft(p2) * kin_phase)
        psi1, psi2 = u11 * p1 + u12 * p2, u12 * p1 + u22 * p2

    p_lo, p_hi = 0.0, 0.0
    for i in range(len(x)):
        if x[i] > 0.0:
            _, vecs = np.linalg.eigh(np.array([[v11[i], v12[i]], [v12[i], v22[i]]], dtype=np.float64))
            v_loc = np.array([psi1[i], psi2[i]], dtype=np.complex128)
            p_lo += abs(complex(np.vdot(vecs[:, 0], v_loc))) ** 2 * dx
            p_hi += abs(complex(np.vdot(vecs[:, 1], v_loc))) ** 2 * dx
    return {"p0": float(p0), "C": float(C), "norm": float(np.sum(np.abs(psi1) ** 2 + np.abs(psi2) ** 2) * dx), "transmission_lower": float(p_lo), "transmission_upper": float(p_hi), "total_transmission": float(p_lo + p_hi)}


def design_inverse_potential_1d(target_energies: Sequence[float] = (0.50, 1.50, 2.90), n_grid: int = 80, steps: int = 160, lr: float = 0.08) -> Dict[str, Any]:
    targets = np.asarray(target_energies, dtype=np.float64)
    k_states = len(targets)
    x = np.linspace(-5.0, 5.0, int(n_grid))
    dx = float(x[1] - x[0])
    pref = 0.5 / (dx * dx)
    T_mat = np.diag(np.full(int(n_grid), 2.0 * pref)) + np.diag(np.full(int(n_grid) - 1, -pref), 1) + np.diag(np.full(int(n_grid) - 1, -pref), -1)
    V = 0.5 * (x ** 2)
    m_adam, v_adam = np.zeros_like(V), np.zeros_like(V)
    evals = np.zeros(k_states, dtype=np.float64)
    for t in range(1, int(steps) + 1):
        all_e, all_v = np.linalg.eigh(T_mat + np.diag(V))
        evals = all_e[:k_states]
        grad = np.zeros_like(V)
        for n in range(k_states):
            grad += 2.0 * (evals[n] - targets[n]) * (all_v[:, n] ** 2)
        lap_v = np.zeros_like(V)
        lap_v[1:-1] = V[:-2] - 2.0 * V[1:-1] + V[2:]
        grad -= 2e-4 * lap_v
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad ** 2)
        V = V - float(lr) * (m_adam / (1.0 - 0.9 ** t)) / (np.sqrt(v_adam / (1.0 - 0.999 ** t)) + 1e-8)
    return {"x": x, "potential": V, "target_energies": targets.tolist(), "achieved_energies": evals.tolist(), "max_energy_error": float(np.max(np.abs(evals - targets)))}
