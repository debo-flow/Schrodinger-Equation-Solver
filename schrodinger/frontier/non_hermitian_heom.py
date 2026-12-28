"""Non-Markovian Spin-Boson HEOM, Hatano-Nelson Skin Effect & EP2 Encircling (Lab 45)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def simulate_spin_boson_heom(lam: float = 0.35, gamma: float = 0.25, depth: int = 8, omega0: float = 1.0, t_max: float = 12.0, dt: float = 0.05) -> Dict[str, Any]:
    D = int(depth) + 1
    c0 = 2.0 * float(lam) * float(gamma)
    H_s = 0.5 * float(omega0) * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Q = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def _rhs(hier: np.ndarray) -> np.ndarray:
        out = np.zeros_like(hier)
        for n in range(D):
            rn = hier[n]
            term = -1j * (H_s @ rn - rn @ H_s) - (n * float(gamma)) * rn
            if n + 1 < D:
                term -= 1j * (Q @ hier[n + 1] - hier[n + 1] @ Q)
            if n > 0:
                term -= 1j * n * c0 * (Q @ hier[n - 1] - hier[n - 1] @ Q)
            out[n] = term
        return out

    def _evolve_from(rho0: np.ndarray):
        hier = np.zeros((D, 2, 2), dtype=np.complex128)
        hier[0] = rho0
        steps = max(1, int(round(float(t_max) / float(dt))))
        traj = [rho0.copy()]
        for _ in range(steps):
            k1 = _rhs(hier); k2 = _rhs(hier + 0.5 * float(dt) * k1); k3 = _rhs(hier + 0.5 * float(dt) * k2); k4 = _rhs(hier + float(dt) * k3)
            hier = hier + (float(dt) / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            traj.append(hier[0].copy())
        return np.array(traj)

    traj_p = _evolve_from(0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128))
    traj_m = _evolve_from(0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128))
    trace_dist = np.array([0.5 * float(np.sum(np.linalg.svd(a - b, compute_uv=False))) for a, b in zip(traj_p, traj_m)])
    diffs = np.diff(trace_dist)
    blp = float(np.sum(diffs[diffs > 0.0]))
    return {"times": np.arange(len(trace_dist)) * float(dt), "trace_distance": trace_dist, "blp_non_markovianity": blp, "is_non_markovian": bool(blp > 1e-4), "final_trace": float(np.real(np.trace(traj_p[-1])))}


def solve_hatano_nelson_skin(L: int = 40, t_R: float = 1.5, t_L: float = 0.5) -> Dict[str, Any]:
    L_i = int(L)
    H_obc = np.zeros((L_i, L_i), dtype=np.complex128)
    for j in range(L_i - 1):
        H_obc[j, j + 1] = float(t_R)
        H_obc[j + 1, j] = float(t_L)
    H_pbc = H_obc.copy()
    H_pbc[L_i - 1, 0] = float(t_R); H_pbc[0, L_i - 1] = float(t_L)
    e_obc, v_obc = np.linalg.eig(H_obc)
    e_pbc = np.linalg.eigvals(H_pbc)
    edge_slice = max(1, L_i // 4)
    ew = []
    for k in range(L_i):
        p = np.abs(v_obc[:, k]) ** 2
        p /= np.sum(p)
        ew.append(float(np.sum(p[:edge_slice]) if t_R >= t_L else np.sum(p[-edge_slice:])))
    return {"L": L_i, "e_obc": e_obc, "e_pbc": e_pbc, "max_obc_imag": float(np.max(np.abs(e_obc.imag))), "max_pbc_imag": float(np.max(np.abs(e_pbc.imag))), "mean_skin_edge_weight": float(np.mean(ew))}


def simulate_ep2_encircling(loop_time: float = 14.0, direction: str = "ccw", steps: int = 400) -> Dict[str, Any]:
    kappa = 1.0
    sgn = 1.0 if direction.lower() == "ccw" else -1.0
    dt = float(loop_time) / int(steps)
    psi = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    for s in range(int(steps)):
        phi = sgn * 2.0 * math.pi * ((s + 0.5) / int(steps))
        delta = 0.5 * math.sin(phi)
        gamma = 1.0 + 0.5 * (1.0 - math.cos(phi))
        H = np.array([[delta - 1j * gamma, kappa], [kappa, -delta + 1j * gamma]], dtype=np.complex128)
        k1 = -1j * (H @ psi); k2 = -1j * (H @ (psi + 0.5 * dt * k1)); k3 = -1j * (H @ (psi + 0.5 * dt * k2)); k4 = -1j * (H @ (psi + dt * k3))
        psi = psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        psi /= np.linalg.norm(psi)
    return {"direction": direction.lower(), "final_state": psi, "p0": float(abs(psi[0]) ** 2), "p1": float(abs(psi[1]) ** 2), "relative_phase_rad": float(np.angle(psi[1] * np.conj(psi[0])))}
