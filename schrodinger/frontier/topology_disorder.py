"""1D Bloch Bands, Hofstadter Butterfly & Peierls LLL, and 1D Anderson Localization (Labs 24, 29, 34)."""
from __future__ import annotations
import math
from typing import Any, Dict, List
import numpy as np


def solve_bloch_bands_1d(v0: float = 4.0, v2: float = 0.0, num_harmonics: int = 11, nk: int = 41) -> Dict[str, Any]:
    m_half = int(num_harmonics) // 2
    gs = np.arange(-m_half, m_half + 1, dtype=np.float64)
    n_pw = len(gs)
    ks = np.linspace(-math.pi, math.pi, int(nk))
    bands = np.zeros((int(nk), n_pw), dtype=np.float64)
    V_mat = np.zeros((n_pw, n_pw), dtype=np.float64)
    for i in range(n_pw):
        if i + 1 < n_pw:
            V_mat[i, i + 1] = V_mat[i + 1, i] = 0.5 * float(v0)
        if i + 2 < n_pw:
            V_mat[i, i + 2] = V_mat[i + 2, i] = 0.5 * float(v2)
    for idx, k in enumerate(ks):
        kin = 0.5 * ((k + 2.0 * math.pi * gs) ** 2)
        bands[idx] = np.linalg.eigvalsh(np.diag(kin) + V_mat)
    band_gap_1 = float(np.min(bands[:, 1]) - np.max(bands[:, 0]))
    mid = int(nk) // 2
    dk = float(ks[1] - ks[0])
    d2e_dk2 = (bands[mid + 1, 0] - 2.0 * bands[mid, 0] + bands[mid - 1, 0]) / (dk ** 2)
    eff_mass = float(1.0 / d2e_dk2) if abs(d2e_dk2) > 1e-12 else float("inf")
    return {"k_grid": ks, "bands": bands, "band_gap_1": band_gap_1, "effective_mass_gamma": eff_mass}


def solve_hofstadter_butterfly(q_max: int = 14) -> Dict[str, Any]:
    fluxes: List[float] = []
    energies: List[float] = []
    for q in range(2, int(q_max) + 1):
        for p in range(1, q):
            if math.gcd(p, q) != 1:
                continue
            alpha = p / q
            for ky in (0.0, math.pi / q):
                H = np.zeros((q, q), dtype=np.float64)
                for m in range(q):
                    H[m, m] = -2.0 * math.cos(2.0 * math.pi * alpha * m - ky)
                    H[m, (m + 1) % q] -= 1.0
                    H[(m + 1) % q, m] -= 1.0
                if q == 2:
                    H[0, 1] = H[1, 0] = -2.0
                for e in np.linalg.eigvalsh(H):
                    fluxes.append(alpha)
                    energies.append(float(e))
    return {"fluxes": np.array(fluxes), "energies": np.array(energies), "q_max": int(q_max)}


def solve_peierls_torus_lll(L: int = 16, p: int = 1, t: float = 1.0) -> Dict[str, Any]:
    L_i = int(L)
    alpha = float(p) / L_i
    all_e = []
    for m_y in range(L_i):
        ky = 2.0 * math.pi * m_y / L_i
        H = np.zeros((L_i, L_i), dtype=np.float64)
        for x in range(L_i):
            H[x, x] = -2.0 * t * math.cos(ky - 2.0 * math.pi * alpha * x)
            H[x, (x + 1) % L_i] -= t
            H[(x + 1) % L_i, x] -= t
        all_e.extend(np.linalg.eigvalsh(H).tolist())
    all_e_arr = np.sort(np.array(all_e, dtype=np.float64))
    e0 = float(all_e_arr[0])
    return {
        "L": L_i,
        "flux_ratio": alpha,
        "energies": all_e_arr,
        "E_lll_numerical": e0,
        "E_lll_continuum": float(-4.0 * t + 2.0 * math.pi * t * alpha),
        "lll_degeneracy": int(np.sum(np.abs(all_e_arr - e0) < 1e-6)),
    }


def solve_anderson_chain_1d(L: int = 100, W: float = 2.5, t: float = 1.0, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    onsite = rng.uniform(-0.5 * float(W), 0.5 * float(W), size=int(L))
    off = np.full(int(L) - 1, -float(t), dtype=np.float64)
    H = np.diag(onsite) + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(H)
    iprs = np.sum(np.abs(evecs) ** 4, axis=0)
    v = np.array([1.0, 0.0], dtype=np.float64)
    log_growth = 0.0
    for eps_i in onsite:
        v_next = np.array([(eps_i / float(t)) * v[0] - v[1], v[0]], dtype=np.float64)
        nrm = float(np.linalg.norm(v_next))
        log_growth += math.log(max(nrm, 1e-30))
        v = v_next / nrm
    lyap = log_growth / int(L)
    return {
        "L": int(L),
        "W": float(W),
        "energies": evals,
        "iprs": iprs,
        "mean_ipr": float(np.mean(iprs)),
        "lyapunov_center": float(lyap),
        "localization_length": float(1.0 / lyap) if lyap > 1e-12 else float("inf"),
    }
