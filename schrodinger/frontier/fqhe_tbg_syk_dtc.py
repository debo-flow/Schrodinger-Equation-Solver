"""Track XI (Labs 53-56): FQHE Laughlin nu=1/3, Magic-Angle TBG, SYK4 Holography, DTC & Quantum Otto."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def solve_fqhe_laughlin(m_laughlin: int = 3, n_particles: int = 3) -> Dict[str, Any]:
    """Laughlin nu = 1/m fractional quantum Hall state properties & Haldane V_1 pseudopotential gap (Lab 53)."""
    m = int(m_laughlin)
    if m % 2 == 0 or m < 1:
        raise ValueError("Fermionic Laughlin exponent m must be an odd positive integer (e.g. 3, 5).")
    nu = 1.0 / m
    # Exact 2-particle Haldane pseudopotentials V_l = (1/2^{2l+1}) * sqrt(pi) * (2l)! / (l!)^2 (Coulomb in LLL)
    v_pseudo = []
    for l in range(6):
        v_l = 0.5 * math.sqrt(math.pi) * math.gamma(l + 0.5) / math.gamma(l + 1.0)
        v_pseudo.append(float(v_l))

    # Verify Laughlin polynomial antisymmetry & vanishing power z^m on 3-particle disk sample
    zs = np.array([1.0 + 0.2j, -0.5 + 0.9j, -0.4 - 0.8j], dtype=np.complex128)
    def _psi_L(z: np.ndarray) -> complex:
        prod = 1.0 + 0.0j
        for i in range(len(z)):
            for j in range(i + 1, len(z)):
                prod *= (z[i] - z[j]) ** m
        return prod * math.exp(-0.25 * float(np.sum(np.abs(z) ** 2)))

    p_orig = _psi_L(zs)
    p_swap = _psi_L(np.array([zs[1], zs[0], zs[2]]))
    antisym_ratio = complex(p_swap / p_orig)

    return {
        "m": m,
        "filling_fraction": nu,
        "quasiparticle_charge_e": nu,
        "anyon_exchange_phase_rad": float(math.pi / m),
        "haldane_pseudopotentials": v_pseudo,
        "antisymmetry_ratio": antisym_ratio,
        "total_angular_momentum": int(m * n_particles * (n_particles - 1) // 2),
    }


def solve_twisted_bilayer_graphene(theta_deg: float = 1.05, w_aa: float = 0.0797, w_ab: float = 0.0975, nk: int = 21) -> Dict[str, Any]:
    """Bistritzer-MacDonald continuum model of Twisted Bilayer Graphene showing flat band at magic angle (Lab 54)."""
    # Dimensionless BM parameter alpha = w_ab / (v_F * k_theta), with v_F * k_D = 11.0 eV -> k_theta = 2 k_D sin(theta/2)
    theta = math.radians(float(theta_deg))
    hv_kD = 10.6  # eV (standard BM scale giving magic angle ~1.05 deg for w_ab = 0.11 eV)
    k_theta = 2.0 * math.sin(0.5 * theta)
    hv_ktheta = hv_kD * k_theta
    alpha = float(w_ab) / max(hv_ktheta, 1e-9)

    # Exact 8x8 first-shell BM tripod model around Dirac K point: 1 central state + 3 moire neighbors q1, q2, q3
    q_vecs = [
        np.array([0.0, -1.0]),
        np.array([0.5 * math.sqrt(3.0), 0.5]),
        np.array([-0.5 * math.sqrt(3.0), 0.5]),
    ]
    w0 = float(w_aa) / max(hv_ktheta, 1e-9)
    w1 = float(w_ab) / max(hv_ktheta, 1e-9)
    phi = 2.0 * math.pi / 3.0
    T_mats = [
        np.array([[w0, w1], [w1, w0]], dtype=np.complex128),
        np.array([[w0, w1 * np.exp(-1j * phi)], [w1 * np.exp(1j * phi), w0]], dtype=np.complex128),
        np.array([[w0, w1 * np.exp(1j * phi)], [w1 * np.exp(-1j * phi), w0]], dtype=np.complex128),
    ]

    def _bm_h(k: np.ndarray) -> np.ndarray:
        H = np.zeros((8, 8), dtype=np.complex128)
        H[0:2, 0:2] = np.array([[0.0, k[0] - 1j * k[1]], [k[0] + 1j * k[1], 0.0]], dtype=np.complex128)
        for j in range(3):
            kj = k + q_vecs[j]
            s = 2 * (j + 1)
            H[s:s+2, s:s+2] = np.array([[0.0, kj[0] - 1j * kj[1]], [kj[0] + 1j * kj[1], 0.0]], dtype=np.complex128)
            H[0:2, s:s+2] = T_mats[j]
            H[s:s+2, 0:2] = T_mats[j].conj().T
        return H * hv_ktheta

    # Renormalized Fermi velocity v_eff / v_F via small-k slope of lowest positive band
    dk = 1e-3
    e_k = np.linalg.eigvalsh(_bm_h(np.array([dk, 0.0])))
    v_eff_ratio = float(e_k[4] / (hv_ktheta * dk))

    # Flat-band bandwidth along K -> M path
    ks = np.linspace(0.0, 0.5, int(nk))
    bands = np.array([np.linalg.eigvalsh(_bm_h(np.array([k, 0.0]))) for k in ks])
    flat_bandwidth_mev = float((np.max(bands[:, 4]) - np.min(bands[:, 4])) * 1000.0)
    # Analytical perturbative BM formula v_eff / v_F = (1 - 3 alpha^2) / (1 + 6 alpha^2)
    v_bm_pert = abs((1.0 - 3.0 * alpha * alpha) / (1.0 + 6.0 * alpha * alpha))
    return {
        "theta_deg": float(theta_deg),
        "alpha": float(alpha),
        "v_eff_over_vF": v_eff_ratio,
        "v_eff_bm_pert": float(v_bm_pert),
        "flat_bandwidth_mev": flat_bandwidth_mev,
    }


def solve_syk4_model(n_majorana: int = 10, J: float = 1.0, seed: int = 42) -> Dict[str, Any]:
    """Exact SYK_4 Majorana black-hole holography model (N even Majoranas -> D = 2^{N/2}) (Lab 55)."""
    N = int(n_majorana)
    if N % 2 != 0 or N < 6:
        raise ValueError("n_majorana must be an even integer >= 6.")
    n_q = N // 2
    dim = 1 << n_q

    # Build Jordan-Wigner Majorana matrices gamma_0 .. gamma_{N-1} obeying {gamma_a, gamma_b} = 2 delta_{ab}
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    def _kron_list(ops):
        out = ops[0]
        for op in ops[1:]:
            out = np.kron(out, op)
        return out

    gammas = []
    for j in range(n_q):
        ops_x = [Z] * j + [X] + [I2] * (n_q - 1 - j)
        ops_y = [Z] * j + [Y] + [I2] * (n_q - 1 - j)
        gammas.append(_kron_list(ops_x))
        gammas.append(_kron_list(ops_y))

    rng = np.random.default_rng(int(seed))
    sigma = math.sqrt(6.0 * (float(J) ** 2) / (N ** 3))
    H = np.zeros((dim, dim), dtype=np.complex128)
    for a in range(N):
        for b in range(a + 1, N):
            gab = gammas[a] @ gammas[b]
            for c in range(b + 1, N):
                gabc = gab @ gammas[c]
                for d in range(c + 1, N):
                    j_abcd = float(rng.normal(0.0, sigma))
                    H += j_abcd * (gabc @ gammas[d])
    H = 0.5 * (H + H.conj().T)

    # Project into even-fermion-parity sector (Q_parity = prod_j Z_j = +1) for clean RMT level spacing
    idx = np.arange(dim)
    par = np.array([1 if (bin(int(i)).count("1") % 2 == 0) else -1 for i in idx])
    even_idx = np.where(par == 1)[0]
    H_even = H[np.ix_(even_idx, even_idx)]
    evals = np.linalg.eigvalsh(H_even)
    s = np.diff(evals)
    s = s[s > 1e-12]
    r_mean = float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:]))) if len(s) > 2 else 0.0

    return {
        "n_majorana": N,
        "hilbert_dim": dim,
        "even_sector_dim": len(even_idx),
        "ground_energy": float(evals[0]),
        "energies_even": evals,
        "mean_spacing_ratio": r_mean,
        "mss_chaos_bound_2pi": float(2.0 * math.pi),
    }


def simulate_discrete_time_crystal(L: int = 6, epsilon: float = 0.08, J_dis: float = 1.2, h_dis: float = 0.5, periods: int = 24, seed: int = 42) -> Dict[str, Any]:
    """MBL-stabilized Discrete Time Crystal (kicked Ising Floquet chain) showing subharmonic 2T response (Lab 56)."""
    L_i = int(L)
    dim = 1 << L_i
    idx = np.arange(dim, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    Js = rng.uniform(0.5 * float(J_dis), 1.5 * float(J_dis), size=L_i - 1) * (0.5 * math.pi)
    hs = rng.uniform(-float(h_dis), float(h_dis), size=L_i)

    # Diagonal Ising + longitudinal disorder operator H_Z
    hz_diag = np.zeros(dim, dtype=np.float64)
    for i in range(L_i):
        zi = np.where((idx >> i) & 1, 1.0, -1.0)
        hz_diag += hs[i] * zi
        if i + 1 < L_i:
            zj = np.where((idx >> (i + 1)) & 1, 1.0, -1.0)
            hz_diag += Js[i] * zi * zj
    U_z = np.exp(-1j * hz_diag)

    # Imperfect global pi-flip exp(-i (pi/2)*(1 - epsilon) sum X_i) = prod_i (cos(theta) I - i sin(theta) X_i)
    th = 0.5 * math.pi * (1.0 - float(epsilon))
    ct, st = math.cos(th), -1j * math.sin(th)

    psi = np.zeros(dim, dtype=np.complex128)
    psi[(1 << L_i) - 1] = 1.0  # Polarized |up, up, ..., up>
    z0_diag = np.where((idx >> (L_i // 2)) & 1, 1.0, -1.0)

    mz_hist = [float(np.sum((np.abs(psi) ** 2) * z0_diag))]
    for _ in range(int(periods)):
        psi = U_z * psi
        for i in range(L_i):
            bit = 1 << i
            psi = ct * psi + st * psi[idx ^ bit]
        mz_hist.append(float(np.sum((np.abs(psi) ** 2) * z0_diag)))

    mz_arr = np.array(mz_hist, dtype=np.float64)
    # Subharmonic 2T order parameter: mean((-1)^n * M_z(nT))
    signs = np.array([(-1.0) ** n for n in range(len(mz_arr))])
    subharmonic_order = float(np.mean(signs * mz_arr))
    return {
        "L": L_i,
        "epsilon": float(epsilon),
        "magnetization_t": mz_arr,
        "subharmonic_2T_order": subharmonic_order,
        "is_dtc_locked": bool(subharmonic_order > 0.5),
    }


def compute_quantum_otto_engine(omega_c: float = 1.0, omega_h: float = 2.0, T_c: float = 0.8, T_h: float = 3.0) -> Dict[str, Any]:
    """Exact Quantum Harmonic Otto Engine work, heat & efficiency bounded by Carnot (Lab 56)."""
    wc, wh, tc, th = float(omega_c), float(omega_h), float(T_c), float(T_h)
    nc = 0.5 / math.tanh(0.5 * wc / tc)
    nh = 0.5 / math.tanh(0.5 * wh / th)
    # Adiabatic compression (wc -> wh), hot isochore, adiabatic expansion (wh -> wc), cold isochore
    Q_h = wh * (nh - nc)
    Q_c = wc * (nc - nh)
    W_net = Q_h + Q_c  # positive work extracted when nh > nc (i.e. wh/th < wc/tc)
    eta_otto = 1.0 - (wc / wh)
    eta_carnot = 1.0 - (tc / th)
    return {
        "Q_hot": float(Q_h),
        "Q_cold": float(Q_c),
        "work_extracted": float(W_net),
        "efficiency_otto": float(eta_otto),
        "efficiency_carnot": float(eta_carnot),
        "respects_carnot": bool(eta_otto <= eta_carnot + 1e-12 if W_net > 0 else True),
    }
