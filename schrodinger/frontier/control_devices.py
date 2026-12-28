"""Optimal Control (DRAG & GRAPE), Transmon CPB & Kitaev Majorana Chain (Labs 37 & 38)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np
from scipy.linalg import expm


def simulate_transmon_drag_grape(method: str = "drag", alpha_ghz: float = -0.25, tg_ns: float = 14.0, beta: float = 0.5, n_slices: int = 36, grape_iters: int = 35) -> Dict[str, Any]:
    alpha = 2.0 * math.pi * float(alpha_ghz)
    tg = float(tg_ns)
    n = int(n_slices)
    dt = tg / n
    ts = (np.arange(n) + 0.5) * dt
    sig = tg / 4.5
    t0 = 0.5 * tg
    g = np.maximum(np.exp(-0.5 * ((ts - t0) / sig) ** 2) - math.exp(-0.5 * (t0 / sig) ** 2), 0.0)
    ox = g * (math.pi / (float(np.sum(g)) * dt))
    dox = -(ts - t0) / (sig ** 2) * ox
    oy = np.zeros_like(ox) if method == "naive" else -(float(beta) / alpha) * dox

    s2 = math.sqrt(2.0)
    Hx = 0.5 * np.array([[0, 1, 0], [1, 0, s2], [0, s2, 0]], dtype=np.complex128)
    Hy = 0.5 * np.array([[0, -1j, 0], [1j, 0, -1j * s2], [0, 1j * s2, 0]], dtype=np.complex128)
    H0 = np.diag([0.0, 0.0, alpha]).astype(np.complex128)

    def _propagate(ux: np.ndarray, uy: np.ndarray):
        U = np.eye(3, dtype=np.complex128)
        pops = np.zeros((n + 1, 3), dtype=np.float64)
        pops[0, 0] = 1.0
        for k in range(n):
            U = expm(-1j * (H0 + ux[k] * Hx + uy[k] * Hy) * dt) @ U
            pops[k + 1] = np.abs(U[:, 0]) ** 2
        X_tgt = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        fid = float((abs(np.trace(X_tgt.conj().T @ U[:2, :2])) ** 2) / 4.0)
        return U, pops, fid, float(abs(U[2, 0]) ** 2)

    if method == "grape":
        ux, uy = ox.copy(), oy.copy()
        P_tgt = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128)
        for _ in range(int(grape_iters)):
            Us = [expm(-1j * (H0 + ux[k] * Hx + uy[k] * Hy) * dt) for k in range(n)]
            fwd = [np.eye(3, dtype=np.complex128)]
            for k in range(n):
                fwd.append(Us[k] @ fwd[-1])
            ov = np.trace(P_tgt.conj().T @ fwd[-1])
            if (abs(ov) ** 2) / 4.0 > 0.9999:
                break
            bwd = [None] * (n + 1)
            bwd[n] = P_tgt
            for k in range(n - 1, -1, -1):
                bwd[k] = Us[k].conj().T @ bwd[k + 1]
            for k in range(n):
                gx = 0.5 * float(np.real(np.conj(ov) * np.trace(bwd[k + 1].conj().T @ (-1j * dt * (Hx @ Us[k])) @ fwd[k])))
                gy = 0.5 * float(np.real(np.conj(ov) * np.trace(bwd[k + 1].conj().T @ (-1j * dt * (Hy @ Us[k])) @ fwd[k])))
                ux[k] += 0.08 * gx
                uy[k] += 0.08 * gy
        ox, oy = ux, uy

    _, pops, fid, leak = _propagate(ox, oy)
    return {"method": method, "times_ns": ts, "omega_x": ox, "omega_y": oy, "populations": pops, "gate_fidelity": fid, "infidelity": max(0.0, 1.0 - fid), "leakage_p2": leak}


def solve_transmon_cpb(ej_ec: float = 35.0, ng: float = 0.25, n_cutoff: int = 18) -> Dict[str, Any]:
    def _eigs(ng_val: float) -> np.ndarray:
        ns = np.arange(-int(n_cutoff), int(n_cutoff) + 1, dtype=np.float64)
        off = np.full(len(ns) - 1, -0.5 * float(ej_ec), dtype=np.float64)
        return np.linalg.eigvalsh(np.diag(4.0 * ((ns - ng_val) ** 2)) + np.diag(off, 1) + np.diag(off, -1))
    e_cur, e_0, e_half = _eigs(float(ng)), _eigs(0.0), _eigs(0.5)
    w01, w12 = float(e_cur[1] - e_cur[0]), float(e_cur[2] - e_cur[1])
    return {
        "ej_ec": float(ej_ec),
        "ng": float(ng),
        "energies": e_cur[:5].tolist(),
        "omega_01": w01,
        "omega_12": w12,
        "anharmonicity": float(w12 - w01),
        "charge_dispersion_01": float(abs((e_0[1] - e_0[0]) - (e_half[1] - e_half[0]))),
    }


def solve_kitaev_majorana_chain(mu: float = 0.8, t: float = 1.0, delta: float = 0.8, L: int = 28) -> Dict[str, Any]:
    L_i = int(L)
    A = np.diag(np.full(L_i, -float(mu)))
    B = np.zeros((L_i, L_i), dtype=np.float64)
    for i in range(L_i - 1):
        A[i, i + 1] = A[i + 1, i] = -float(t)
        B[i, i + 1] = float(delta)
        B[i + 1, i] = -float(delta)
    evals, evecs = np.linalg.eigh(0.5 * np.block([[A, B], [-B, -A]]))
    pos_e = np.sort(np.abs(evals[evals >= -1e-12]))
    idx0 = int(np.argmin(np.abs(evals)))
    v0 = evecs[:, idx0]
    sw = np.abs(v0[:L_i]) ** 2 + np.abs(v0[L_i:]) ** 2
    return {
        "energies": evals,
        "lowest_abs_energy": float(pos_e[0]),
        "bulk_gap_estimate": float(pos_e[1]) if len(pos_e) > 1 else float(pos_e[0]),
        "is_topological": bool(abs(float(mu)) < 2.0 * abs(float(t))),
        "edge_localization_weight": float(np.sum(sw[:3]) + np.sum(sw[-3:])),
    }
