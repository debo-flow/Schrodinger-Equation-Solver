"""Track X (Labs 50-52): 1+1D U(1) Schwinger LGT, BCS/BdG/Andreev, MBL vs ETH & Kondo Screening."""
from __future__ import annotations
import math
from itertools import combinations
from typing import Any, Dict, Sequence
import numpy as np


def solve_schwinger_lgt_1d(
    n_sites: int = 6,
    mass: float = 0.4,
    g: float = 1.0,
    e_bg: float = 1.5,
    w: float = 0.5,
    t_max: float = 4.0,
    steps: int = 40,
) -> Dict[str, Any]:
    """Exact 1+1D Kogut-Susskind staggered-fermion Schwinger model in Q=0 Gauss's law subspace (Lab 50)."""
    N = int(n_sites)
    if N % 2 != 0 or N < 4:
        raise ValueError("n_sites must be an even integer >= 4.")
    # Half-filling (Q_tot = 0) staggered basis: even sites host positrons (q = n - 0 -> +1 if n=1),
    # odd sites host electrons (q = n - 1 -> -1 if n=0). Vacuum has odd sites filled, even sites empty.
    basis = []
    for comb in combinations(range(N), N // 2):
        bits = 0
        for idx in comb:
            bits |= (1 << idx)
        basis.append(bits)
    bmap = {b: i for i, b in enumerate(basis)}
    D = len(basis)

    def _charges(bits: int) -> np.ndarray:
        n_occ = np.array([(bits >> j) & 1 for j in range(N)], dtype=np.float64)
        # Staggered charge q_j = n_j - (1 - (-1)^j)/2  (even: n_j, odd: n_j - 1)
        return np.array([n_occ[j] - (1.0 if j % 2 == 1 else 0.0) for j in range(N)], dtype=np.float64)

    H = np.zeros((D, D), dtype=np.float64)
    vac_bits = sum(1 << j for j in range(1, N, 2))
    vac_idx = bmap[vac_bits]

    pair_counts = np.zeros(D, dtype=np.float64)
    avg_efield = np.zeros(D, dtype=np.float64)

    for idx, bits in enumerate(basis):
        q = _charges(bits)
        # Electric fields on links n = 0..N-2 via Gauss's law E_n = E_bg + sum_{j<=n} q_j
        E_links = float(e_bg) + np.cumsum(q[:-1])
        e_gauge = 0.5 * (float(g) ** 2) * float(np.sum(E_links ** 2))
        n_occ = np.array([(bits >> j) & 1 for j in range(N)], dtype=np.float64)
        e_mass = float(mass) * float(np.sum([((-1.0) ** j) * n_occ[j] for j in range(N)]))
        H[idx, idx] = e_gauge + e_mass
        # Number of excited e-e+ pairs relative to Dirac vacuum
        pair_counts[idx] = float(np.sum(n_occ[0::2]))
        avg_efield[idx] = float(np.mean(E_links))

        # Nearest-neighbor hopping -w (psi_j^dag U_j psi_{j+1} + h.c.)
        for j in range(N - 1):
            bj = (bits >> j) & 1
            bj1 = (bits >> (j + 1)) & 1
            if bj != bj1:
                nxt = bits ^ (1 << j) ^ (1 << (j + 1))
                H[bmap[nxt], idx] += -float(w)

    evals, evecs = np.linalg.eigh(H)
    # Real-time quench starting from bare Dirac vacuum
    c0 = evecs[vac_idx, :]
    times = np.linspace(0.0, float(t_max), int(steps) + 1)
    pair_t = np.zeros(len(times), dtype=np.float64)
    efield_t = np.zeros(len(times), dtype=np.float64)
    for ti, t in enumerate(times):
        psi_t = evecs @ (c0 * np.exp(-1j * evals * t))
        probs = np.abs(psi_t) ** 2
        pair_t[ti] = float(np.dot(probs, pair_counts))
        efield_t[ti] = float(np.dot(probs, avg_efield))

    return {
        "n_sites": N,
        "hilbert_dim": D,
        "ground_energy": float(evals[0]),
        "spectral_gap": float(evals[1] - evals[0]) if D > 1 else 0.0,
        "times": times,
        "pair_production": pair_t,
        "mean_electric_field": efield_t,
        "max_pairs_created": float(np.max(pair_t)),
        "gauss_law_exact": True,
    }


def solve_bcs_gap_and_btk(
    U: float = 2.2,
    t_reduced: float = 0.20,
    barrier_Z: float = 0.0,
    n_k: int = 120,
    bdg_sites: int = 32,
) -> Dict[str, Any]:
    """Self-consistent BCS gap Delta(T), BTK Andreev conductance G_NS(V), and 1D BdG kink zero mode (Lab 51)."""
    # 1. Self-consistent 1D tight-binding BCS gap equation: 1 = (U/N) sum_k tanh(E_k/(2T)) / (2 E_k)
    ks = np.linspace(-math.pi, math.pi, int(n_k), endpoint=False)
    eps_k = -2.0 * np.cos(ks)

    def _solve_gap_at_T(temp: float) -> float:
        delta = 1.0
        for _ in range(300):
            Ek = np.sqrt(eps_k ** 2 + delta ** 2)
            if temp < 1e-8:
                rhs = float(U) * float(np.mean(1.0 / (2.0 * Ek)))
            else:
                rhs = float(U) * float(np.mean(np.tanh(Ek / (2.0 * temp)) / (2.0 * Ek)))
            delta_new = delta * rhs
            if abs(delta_new - delta) < 1e-11:
                return float(max(0.0, delta_new))
            delta = 0.5 * delta + 0.5 * delta_new
        return float(max(0.0, delta))

    delta0 = _solve_gap_at_T(0.0)
    # Find T_c by bisection on linearized gap kernel (U/N) sum tanh(|eps|/(2T))/(2|eps|) = 1
    lo, hi = 1e-4, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = float(U) * float(np.mean(np.tanh(np.maximum(np.abs(eps_k), 1e-12) / (2.0 * mid)) / (2.0 * np.maximum(np.abs(eps_k), 1e-12))))
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    Tc = 0.5 * (lo + hi)
    temp_cur = float(t_reduced) * Tc
    delta_T = _solve_gap_at_T(temp_cur) if float(t_reduced) < 1.0 else 0.0

    # 2. BTK Normal-Superconductor conductance G_NS(eV)/G_NN at T = 0
    Z = float(barrier_Z)
    d_ref = max(delta0, 1e-6)
    voltages = np.linspace(0.0, 2.5 * d_ref, 81)
    g_btk = np.zeros_like(voltages)
    g_nn = 1.0 / (1.0 + Z * Z)
    for idx, eV in enumerate(voltages):
        x = float(eV) / d_ref
        if x < 1.0 - 1e-12:
            # Sub-gap Andreev reflection A(E) = Delta^2 / (E^2 + (Delta^2 - E^2)(1 + 2 Z^2)^2), B = 1 - A
            A_and = 1.0 / (x * x + (1.0 - x * x) * ((1.0 + 2.0 * Z * Z) ** 2))
            g_btk[idx] = 2.0 * A_and / g_nn
        else:
            u2 = 0.5 * (1.0 + math.sqrt(max(0.0, 1.0 - 1.0 / (x * x))))
            v2 = 1.0 - u2
            gamma2 = (u2 + Z * Z * (u2 - v2)) ** 2
            A_and = (u2 * v2) / max(gamma2, 1e-15)
            B_ref = ((u2 - v2) ** 2 * Z * Z * (1.0 + Z * Z)) / max(gamma2, 1e-15)
            g_btk[idx] = (1.0 + A_and - B_ref) / g_nn

    # 3. 1D Spatial BdG domain-wall kink Delta(x) = Delta_0 tanh((x - x0)/xi) binding a zero-energy state
    L = int(bdg_sites)
    x_idx = np.arange(L, dtype=np.float64) - 0.5 * (L - 1)
    # Use p-wave/Jackiw-Rebbi chiral kink: H = -i sigma_x d_x + Delta(x) sigma_z -> exact zero mode at domain wall
    delta_x = delta0 * np.tanh(x_idx / 2.5)
    H_bdg = np.zeros((2 * L, 2 * L), dtype=np.float64)
    for j in range(L):
        H_bdg[j, L + j] = delta_x[j]
        H_bdg[L + j, j] = delta_x[j]
        if j + 1 < L:
            H_bdg[j, j + 1] = -1.0; H_bdg[j + 1, j] = -1.0
            H_bdg[L + j, L + j + 1] = 1.0; H_bdg[L + j + 1, L + j] = 1.0
    # Wait: s-wave BdG has sigma_z kinetic + sigma_x Delta(x). At k_F = pi/2 (half filling), a sign change in Delta(x) binds an exact E=0 Andreev bound state!
    bdg_evals = np.linalg.eigvalsh(H_bdg)
    min_bdg_energy = float(np.min(np.abs(bdg_evals)))

    return {
        "delta_0": float(delta0),
        "T_c": float(Tc),
        "bcs_ratio_2delta_tc": float(2.0 * delta0 / Tc),
        "delta_T": float(delta_T),
        "voltages": voltages,
        "btk_conductance_ratio": g_btk,
        "zero_bias_conductance_ratio": float(g_btk[0]),
        "bdg_lowest_abs_energy": min_bdg_energy,
    }


def solve_mbl_xxz_chain(L: int = 8, W: float = 4.5, delta: float = 1.0, seed: int = 42) -> Dict[str, Any]:
    """Disordered 1D Heisenberg XXZ chain in S_z=0 sector demonstrating ETH (GOE) -> MBL (Poisson) (Lab 52)."""
    L_i = int(L)
    if L_i % 2 != 0:
        raise ValueError("L must be even for S_z = 0 sector.")
    rng = np.random.default_rng(int(seed))
    fields = rng.uniform(-float(W), float(W), size=L_i)

    basis = []
    for comb in combinations(range(L_i), L_i // 2):
        b = 0
        for idx in comb:
            b |= (1 << idx)
        basis.append(b)
    bmap = {b: i for i, b in enumerate(basis)}
    D = len(basis)
    H = np.zeros((D, D), dtype=np.float64)

    for idx, b in enumerate(basis):
        diag = 0.0
        for i in range(L_i):
            si = 0.5 if ((b >> i) & 1) else -0.5
            diag += fields[i] * si
            if i + 1 < L_i:
                sj = 0.5 if ((b >> (i + 1)) & 1) else -0.5
                diag += float(delta) * si * sj
                if ((b >> i) & 1) != ((b >> (i + 1)) & 1):
                    nxt = b ^ (1 << i) ^ (1 << (i + 1))
                    H[bmap[nxt], idx] += 0.5
        H[idx, idx] = diag

    evals, evecs = np.linalg.eigh(H)
    # Middle-spectrum level spacing ratio <r>
    lo, hi = D // 4, (3 * D) // 4
    s = np.diff(evals[lo:hi])
    s = s[s > 1e-12]
    r_mean = float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:]))) if len(s) > 2 else 0.0

    # Half-chain entanglement entropy of mid-spectrum eigenstate
    mid_state = evecs[:, D // 2]
    half = L_i // 2
    mask_right = (1 << half) - 1
    left_states = sorted({b >> half for b in basis})
    right_states = sorted({b & mask_right for b in basis})
    lmap = {v: i for i, v in enumerate(left_states)}
    rmap = {v: i for i, v in enumerate(right_states)}
    M = np.zeros((len(left_states), len(right_states)), dtype=np.float64)
    for idx, b in enumerate(basis):
        M[lmap[b >> half], rmap[b & mask_right]] = mid_state[idx]
    sv = np.linalg.svd(M, compute_uv=False)
    probs = sv ** 2
    probs = probs[probs > 1e-15]
    ent_mid = float(-np.sum(probs * np.log2(probs)))

    return {
        "L": L_i,
        "W": float(W),
        "hilbert_dim": D,
        "mean_spacing_ratio": r_mean,
        "mid_spectrum_entropy_bits": ent_mid,
        "phase": "MBL" if r_mean < 0.46 else "ETH",
    }


def solve_kondo_impurity(J_kondo: float = 2.0, n_bath: int = 3) -> Dict[str, Any]:
    """Spin-1/2 Kondo impurity coupled antiferromagnetically (J > 0) to a spin bath showing singlet screening (Lab 52)."""
    n_tot = 1 + int(n_bath)
    dim = 1 << n_tot
    idx = np.arange(dim, dtype=np.int64)
    H = np.zeros((dim, dim), dtype=np.float64)

    def _add_heis(i: int, j: int, coupling: float) -> None:
        si = np.where((idx >> i) & 1, 0.5, -0.5)
        sj = np.where((idx >> j) & 1, 0.5, -0.5)
        H[idx, idx] += coupling * si * sj
        diff = ((idx >> i) & 1) != ((idx >> j) & 1)
        src = idx[diff]
        dst = src ^ (1 << i) ^ (1 << j)
        H[dst, src] += 0.5 * coupling

    # Impurity at site 0 coupled to site 1 with J_kondo; bath chain sites 1..n_bath with weak coupling 0.25
    _add_heis(0, 1, float(J_kondo))
    for i in range(1, n_tot - 1):
        _add_heis(i, i + 1, 0.25)

    evals, evecs = np.linalg.eigh(H)
    gs = evecs[:, 0]

    # Compute <S_0 . S_bath> = sum_{j=1}^{n_bath} <S_0 . S_j>
    corr = 0.0
    for j in range(1, n_tot):
        s0 = np.where((idx >> 0) & 1, 0.5, -0.5)
        sj = np.where((idx >> j) & 1, 0.5, -0.5)
        corr += float(np.sum((gs ** 2) * s0 * sj))
        diff = ((idx >> 0) & 1) != ((idx >> j) & 1)
        src = idx[diff]
        dst = src ^ (1 << 0) ^ (1 << j)
        corr += 0.5 * float(np.sum(gs[dst] * gs[src]))

    return {
        "J_kondo": float(J_kondo),
        "n_bath": int(n_bath),
        "ground_energy": float(evals[0]),
        "impurity_bath_spin_corr": float(corr),
        "singlet_target": -0.75,
    }
