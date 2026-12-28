"""Quantum Chaos (2D Billiards & OTOC), Feynman Path Integrals/PIMC & Quantum Metrology (Labs 39-41)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh


def _mean_level_spacing_ratio(energies: np.ndarray) -> float:
    e = np.sort(np.asarray(energies, dtype=np.float64))
    s = np.diff(e)
    s = s[s > 1e-12]
    if len(s) < 2:
        return 0.0
    return float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])))


def solve_quantum_billiard(shape: str = "stadium", grid_n: int = 26, num_states: int = 35) -> Dict[str, Any]:
    n = int(grid_n)
    if shape == "rect":
        xs = np.linspace(0.0, 1.0, n + 2)[1:-1]
        ys = np.linspace(0.0, math.sqrt(math.pi / 2.0), n + 2)[1:-1]
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        mask = np.ones((n, n), dtype=bool)
    elif shape == "sinai":
        xs = np.linspace(0.0, 1.0, n + 2)[1:-1]
        ys = np.linspace(0.0, 1.0, n + 2)[1:-1]
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        mask = (X ** 2 + Y ** 2) > (0.38 ** 2)
    else:
        xs = np.linspace(0.0, 1.0, n + 2)[1:-1]
        ys = np.linspace(0.0, 0.5, n + 2)[1:-1]
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        mask = (X <= 0.5) | (((X - 0.5) ** 2 + Y ** 2) <= (0.5 ** 2))
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])

    idx_map = np.full((n, n), -1, dtype=np.int64)
    active = np.argwhere(mask)
    m_act = len(active)
    for k, (i, j) in enumerate(active):
        idx_map[i, j] = k

    rows, cols, vals = [], [], []
    inv_dx2, inv_dy2 = 1.0 / (dx * dx), 1.0 / (dy * dy)
    diag_val = 2.0 * (inv_dx2 + inv_dy2)
    for k, (i, j) in enumerate(active):
        rows.append(k); cols.append(k); vals.append(diag_val)
        for ni, nj, w in ((i - 1, j, -inv_dx2), (i + 1, j, -inv_dx2), (i, j - 1, -inv_dy2), (i, j + 1, -inv_dy2)):
            if 0 <= ni < n and 0 <= nj < n and idx_map[ni, nj] >= 0:
                rows.append(k); cols.append(int(idx_map[ni, nj])); vals.append(w)

    H = sparse.csr_matrix((vals, (rows, cols)), shape=(m_act, m_act))
    evals, _ = eigsh(H, k=min(int(num_states), m_act - 2), which="SM", tol=1e-8)
    evals = np.sort(evals)
    return {"shape": shape, "num_active_points": m_act, "energies": evals, "mean_spacing_ratio": _mean_level_spacing_ratio(evals[5:])}


def simulate_ising_otoc(num_qubits: int = 5, hx: float = 1.05, hz: float = 0.55, t_max: float = 5.0, steps: int = 30) -> Dict[str, Any]:
    n = int(num_qubits)
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    H = np.zeros((dim, dim), dtype=np.float64)
    for i in range(n):
        zi = 1.0 - 2.0 * ((idx >> i) & 1)
        H[idx, idx] += float(hz) * zi
        if i + 1 < n:
            H[idx, idx] += zi * (1.0 - 2.0 * ((idx >> (i + 1)) & 1))
        H[idx, idx ^ (1 << i)] += float(hx)
    evals, evecs = np.linalg.eigh(H)
    W_eig = (evecs.T * (1.0 - 2.0 * ((idx >> 0) & 1))[None, :]) @ evecs
    V_eig = (evecs.T * (1.0 - 2.0 * ((idx >> (n - 1)) & 1))[None, :]) @ evecs
    times = np.linspace(0.0, float(t_max), int(steps) + 1)
    otoc = np.zeros(len(times), dtype=np.float64)
    for ti, t in enumerate(times):
        phase = np.exp(1j * evals * t)
        M = ((phase[:, None] * W_eig) * phase.conj()[None, :]) @ V_eig
        otoc[ti] = float(np.real(np.trace(M @ M)) / dim)
    return {"times": times, "otoc": otoc, "initial_otoc": float(otoc[0]), "min_otoc": float(np.min(otoc))}


def simulate_feynman_phasors(potential: str = "harmonic", hbar: float = 1.0, x_b: float = 1.2, T: float = 1.0, n_paths: int = 41) -> Dict[str, Any]:
    ts = np.linspace(0.0, float(T), 60)
    dt = float(ts[1] - ts[0])
    x_cl = float(x_b) * np.sin(ts) / math.sin(float(T))
    amps = np.linspace(-1.5, 1.5, int(n_paths))
    actions = np.zeros(int(n_paths), dtype=np.float64)
    phasors = np.zeros(int(n_paths), dtype=np.complex128)
    for idx, a in enumerate(amps):
        path = x_cl + a * np.sin(math.pi * ts / float(T))
        xdot = np.diff(path) / dt
        xm = 0.5 * (path[:-1] + path[1:])
        V = (0.5 * xm ** 2 + 0.25 * xm ** 4) if potential == "quartic" else ((0.25 * xm ** 4 - 1.2 * xm ** 2) if potential == "double_well" else 0.5 * xm ** 2)
        S = float(np.sum((0.5 * xdot ** 2 - V) * dt))
        actions[idx] = S
        phasors[idx] = np.exp(1j * S / float(hbar))
    return {"fluctuation_amplitudes": amps, "actions": actions, "phasors": phasors, "classical_action": float(actions[int(n_paths) // 2]), "sum_amplitude": float(abs(np.mean(phasors)))}


def simulate_pimc_harmonic(beta: float = 4.0, n_beads: int = 20, n_sweeps: int = 800, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    P = int(n_beads)
    tau = float(beta) / P
    x = np.zeros(P, dtype=np.float64)
    step = math.sqrt(tau) * 1.4
    samples_x2 = []
    burn = int(n_sweeps) // 4
    for sw in range(int(n_sweeps)):
        for i in range(P):
            x_old = x[i]
            x_new = x_old + rng.uniform(-step, step)
            xm, xp = x[(i - 1) % P], x[(i + 1) % P]
            dS = ((x_new - xm) ** 2 + (xp - x_new) ** 2 - (x_old - xm) ** 2 - (xp - x_old) ** 2) / (2.0 * tau) + 0.5 * tau * (x_new ** 2 - x_old ** 2)
            if dS <= 0.0 or rng.random() < math.exp(-dS):
                x[i] = x_new
        dx_cm = rng.uniform(-0.8, 0.8)
        dS_cm = 0.5 * tau * float(np.sum((x + dx_cm) ** 2 - x ** 2))
        if dS_cm <= 0.0 or rng.random() < math.exp(-dS_cm):
            x += dx_cm
        if sw >= burn:
            samples_x2.append(float(np.mean(x ** 2)))
    exact_x2 = 0.5 / math.tanh(0.5 * float(beta))
    mean_pimc = float(np.mean(samples_x2))
    return {"beta": float(beta), "mean_x2_pimc": mean_pimc, "mean_x2_exact": float(exact_x2), "rel_error": abs(mean_pimc - exact_x2) / exact_x2}


def compute_quantum_metrology(N: int = 8, r_sqz: float = 1.15, eta: float = 0.92) -> Dict[str, Any]:
    n_f = float(N)
    e = float(np.clip(eta, 1e-4, 1.0))
    fq_sql = e * n_f
    fq_sqz = (e * n_f) / (e * math.exp(-2.0 * float(r_sqz)) + (1.0 - e))
    fq_noon = (e ** n_f) * (n_f ** 2)
    return {
        "N": int(N), "eta": e,
        "F_Q_sql": float(fq_sql), "F_Q_squeezed": float(fq_sqz), "F_Q_noon": float(fq_noon),
        "dphi_sql": float(1.0 / math.sqrt(fq_sql)),
        "dphi_squeezed": float(1.0 / math.sqrt(fq_sqz)),
        "dphi_noon": float(1.0 / math.sqrt(max(fq_noon, 1e-30))),
        "squeezed_gain_db": float(10.0 * math.log10(fq_sqz / fq_sql)),
    }
