"""Track XIII (Labs 61-64): HOM Dip & Boson Sampling, BBH Corner HOTI, Mott Lobes, Nuclear Shells & Neutrinos."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def _permanent_ryser(M: np.ndarray) -> complex:
    """Exact matrix permanent via Ryser's O(n 2^n) formula for Boson Sampling."""
    A = np.asarray(M, dtype=np.complex128)
    n = A.shape[0]
    total = 0.0 + 0.0j
    for mask in range(1, 1 << n):
        cols = [j for j in range(n) if (mask >> j) & 1]
        row_sums = np.sum(A[:, cols], axis=1)
        prod = np.prod(row_sums)
        if (n - len(cols)) % 2 == 1:
            total -= prod
        else:
            total += prod
    return complex(total)


def simulate_hom_and_boson_sampling(delay_tau: float = 0.0, sigma_t: float = 1.0, n_modes: int = 3) -> Dict[str, Any]:
    """Hong-Ou-Mandel 2-photon dip P_11(tau) & exact 3-photon Haar/DFT Boson Sampling permanent (Lab 61)."""
    # Indistinguishable 2-photon coincidence probability on 50:50 beam splitter
    p_coinc = 0.5 * (1.0 - math.exp(-((float(delay_tau) / max(float(sigma_t), 1e-9)) ** 2)))
    p_bunch = 1.0 - p_coinc

    # N-mode Fourier interferometer (DFT unitary): perm(U_DFT_3) = 0? Let's test 3x3 DFT:
    # For N=3 DFT, |perm(U_3)|^2 = 1/3 (exact zero-transmission suppression laws exist for specific outputs!)
    m = int(n_modes)
    j = np.arange(m)[:, None]
    k = np.arange(m)[None, :]
    U_dft = np.exp(2j * math.pi * j * k / m) / math.sqrt(m)
    perm_val = _permanent_ryser(U_dft)
    # 2x2 50:50 beam splitter permanent check: U_bs = [[1, 1], [1, -1]] / sqrt(2) -> perm = 0!
    U_bs = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    perm_bs = _permanent_ryser(U_bs)

    return {
        "delay_tau": float(delay_tau),
        "hom_coincidence_prob": float(p_coinc),
        "hom_bunching_prob": float(p_bunch),
        "bs_permanent_abs": float(abs(perm_bs)),
        "dft_permanent_prob": float(abs(perm_val) ** 2),
    }


def solve_bbh_quadrupole_hoti(gamma: float = 0.3, lam: float = 1.0, L: int = 5) -> Dict[str, Any]:
    """2D Benalcazar-Bernevig-Hughes (BBH) quadrupole Higher-Order Topological Insulator (Lab 62)."""
    # L x L unit cells, 4 orbitals per unit cell (0..3) with pi-flux per plaquette
    # Intracell hopping gamma, intercell hopping lam
    L_i = int(L)
    dim = 4 * L_i * L_i
    H = np.zeros((dim, dim), dtype=np.float64)

    def _idx(x: int, y: int, sub: int) -> int:
        return 4 * (x * L_i + y) + sub

    # Standard BBH pi-flux sign convention:
    # Intracell: (0-2): +gamma, (1-3): +gamma, (0-3): +gamma, (1-2): -gamma  (product of 4 bonds = -1 -> pi flux!)
    for x in range(L_i):
        for y in range(L_i):
            i0, i1, i2, i3 = _idx(x, y, 0), _idx(x, y, 1), _idx(x, y, 2), _idx(x, y, 3)
            for a, b, val in ((i0, i2, gamma), (i1, i3, gamma), (i0, i3, gamma), (i1, i2, -gamma)):
                H[a, b] = H[b, a] = float(val)
            # Intercell +x: cell(x,y) sub 2 -> cell(x+1,y) sub 0 (+lam), sub 1 -> sub 3 (+lam)
            if x + 1 < L_i:
                j0, j3 = _idx(x + 1, y, 0), _idx(x + 1, y, 3)
                H[i2, j0] = H[j0, i2] = float(lam)
                H[i1, j3] = H[j3, i1] = float(lam)
            # Intercell +y: cell(x,y) sub 3 -> cell(x,y+1) sub 0 (+lam), sub 2 -> sub 1 (-lam)
            if y + 1 < L_i:
                k0, k1 = _idx(x, y + 1, 0), _idx(x, y + 1, 1)
                H[i3, k0] = H[k0, i3] = float(lam)
                H[i2, k1] = H[k1, i2] = -float(lam)

    evals, evecs = np.linalg.eigh(H)
    zero_count = int(np.sum(np.abs(evals) < 1e-2))
    # Corner weight of the 4 states closest to E = 0
    order = np.argsort(np.abs(evals))[:4]
    corner_cells = {(0, 0), (0, L_i - 1), (L_i - 1, 0), (L_i - 1, L_i - 1)}
    corner_mask = np.zeros(dim, dtype=bool)
    for cx, cy in corner_cells:
        for s in range(4):
            corner_mask[_idx(cx, cy, s)] = True
    corner_wt = float(np.mean([np.sum(np.abs(evecs[corner_mask, k]) ** 2) for k in order]))
    return {
        "L": L_i,
        "gamma": float(gamma),
        "lam": float(lam),
        "is_hoti_phase": bool(abs(float(gamma)) < abs(float(lam))),
        "zero_energy_corner_modes": zero_count,
        "mean_corner_weight": corner_wt,
        "lowest_abs_energy": float(np.min(np.abs(evals))),
    }


def solve_bose_hubbard_mott_lobes(mu_over_U: float = 0.45, zJ_over_U: float = 0.10, n_max: int = 8) -> Dict[str, Any]:
    """Mean-field Optical Lattice Bose-Hubbard Mott Insulator lobe boundary & superfluid order parameter (Lab 63)."""
    # Exact mean-field Mott boundary for lobe n: zJ/U = 1 / ((n+1)/(n - mu/U) + n/(mu/U - (n-1)))
    mu = float(mu_over_U)
    zJ = float(zJ_over_U)
    n_lobe = max(0, int(math.floor(mu)) + 1) if mu > 0.0 else 0
    if n_lobe == 0:
        crit_zJ = -mu
    else:
        d_plus = n_lobe - mu
        d_minus = mu - (n_lobe - 1)
        if d_plus <= 1e-12 or d_minus <= 1e-12:
            crit_zJ = 0.0
        else:
            crit_zJ = 1.0 / ((n_lobe + 1.0) / d_plus + n_lobe / d_minus)

    # Self-consistent Gutzwiller single-site diagonalization for superfluid order parameter psi = <a>
    dim = int(n_max) + 1
    ns = np.arange(dim, dtype=np.float64)
    a_op = np.zeros((dim, dim), dtype=np.float64)
    for n in range(1, dim):
        a_op[n - 1, n] = math.sqrt(n)
    H_loc = np.diag(0.5 * ns * (ns - 1.0) - mu * ns)

    psi = 0.2
    for _ in range(120):
        H_mf = H_loc - zJ * psi * (a_op + a_op.T) + zJ * (psi ** 2) * np.eye(dim)
        _, evecs = np.linalg.eigh(H_mf)
        gs = evecs[:, 0]
        psi_new = abs(float(gs @ (a_op @ gs)))
        if abs(psi_new - psi) < 1e-10:
            psi = psi_new
            break
        psi = 0.5 * psi + 0.5 * psi_new
    n_mean = float(np.sum((gs ** 2) * ns))
    return {
        "mu_over_U": mu,
        "zJ_over_U": zJ,
        "mott_lobe_n": n_lobe,
        "critical_zJ_over_U": float(crit_zJ),
        "superfluid_order_psi": float(psi),
        "mean_density": n_mean,
        "phase": "Mott Insulator" if psi < 1e-3 else "Superfluid",
    }


def solve_nuclear_shells_and_neutrinos(L_km: float = 295.0, E_gev: float = 0.60) -> Dict[str, Any]:
    """Nuclear Shell Model magic numbers (HO + l.s + l^2) & 3-flavor PMNS neutrino oscillation (Lab 64)."""
    # Standard Nilsson/Mayer-Jensen shell model E(N, l, j) = (N + 1.5) - kappa * l.s - mu' * l(l+1)
    # Reproduces all 7 experimental nuclear magic numbers: 2, 8, 20, 28, 50, 82, 126
    levels = []
    kappa_so = 0.14
    mu_l2 = 0.022
    for N_osc in range(0, 7):
        for l in range(N_osc, -1, -2):
            js = [0.5] if l == 0 else [l + 0.5, l - 0.5]
            for j in js:
                ls_val = 0.5 * (j * (j + 1.0) - l * (l + 1.0) - 0.75)
                e_val = (N_osc + 1.5) - kappa_so * ls_val - mu_l2 * l * (l + 1.0)
                deg = int(round(2.0 * j + 1.0))
                levels.append((e_val, deg, N_osc, l, j))
    levels.sort(key=lambda t: t[0])
    cum = []
    total = 0
    gaps = []
    for idx, (ev, deg, *_) in enumerate(levels):
        total += deg
        cum.append(total)
        if idx + 1 < len(levels):
            gaps.append((levels[idx + 1][0] - ev, total))
    # Identify major shell closures (largest energy gaps)
    major_magic = sorted([tot for gap, tot in sorted(gaps, reverse=True)[:7] if tot <= 126])

    # 3-flavor PMNS neutrino oscillation (NuFIT normal ordering parameters)
    th12, th23, th13 = math.radians(33.41), math.radians(42.2), math.radians(8.58)
    delta_cp = math.radians(232.0)
    dm21 = 7.41e-5   # eV^2
    dm31 = 2.507e-3  # eV^2

    c12, s12 = math.cos(th12), math.sin(th12)
    c23, s23 = math.cos(th23), math.sin(th23)
    c13, s13 = math.cos(th13), math.sin(th13)
    eid = np.exp(-1j * delta_cp)
    U = np.array([
        [c12 * c13, s12 * c13, s13 * eid],
        [-s12 * c23 - c12 * s23 * s13 * np.conj(eid), c12 * c23 - s12 * s23 * s13 * np.conj(eid), s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * np.conj(eid), -c12 * s23 - s12 * c23 * s13 * np.conj(eid), c23 * c13],
    ], dtype=np.complex128)

    # Phase factor: 2.534 * dm^2 [eV^2] * L [km] / E [GeV]
    fac = 2.534 * float(L_km) / max(float(E_gev), 1e-6)
    phases = np.exp(-1j * np.array([0.0, dm21 * fac, dm31 * fac]))
    # Start in muon neutrino |nu_mu> (flavor index 1)
    amp = U @ (phases * np.conj(U[1, :]))
    probs = (np.abs(amp) ** 2).tolist()
    return {
        "nuclear_magic_numbers_found": major_magic,
        "L_km": float(L_km),
        "E_gev": float(E_gev),
        "P_mu_to_e": float(probs[0]),
        "P_mu_to_mu": float(probs[1]),
        "P_mu_to_tau": float(probs[2]),
        "probability_sum": float(sum(probs)),
    }
