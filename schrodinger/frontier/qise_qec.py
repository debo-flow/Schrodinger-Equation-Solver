"""QISE & QEC: CHSH Bell Nonlocality, R-rho-R MLE State Tomography & [[9,1,3]] Surface Code (Lab 35)."""
from __future__ import annotations
import math
from typing import Any, Dict, Iterable, List, Tuple
import numpy as np


def simulate_chsh_werner(visibility: float = 0.95, theta_b_deg: float = 22.5, shots: int = 0, seed: int = 42) -> Dict[str, Any]:
    V = float(np.clip(visibility, 0.0, 1.0))
    a, ap = 0.0, math.pi / 4.0
    b = math.radians(float(theta_b_deg))
    bp = b + math.pi / 4.0
    pairs = [(a, b), (a, bp), (ap, b), (ap, bp)]
    exact_corrs = [V * math.cos(2.0 * (ta - tb)) for ta, tb in pairs]
    S_exact = abs(exact_corrs[0] - exact_corrs[1] + exact_corrs[2] + exact_corrs[3])
    if int(shots) > 0:
        rng = np.random.default_rng(int(seed))
        samp_corrs = []
        for e_val in exact_corrs:
            k_plus = int(rng.binomial(int(shots), np.clip(0.5 * (1.0 + e_val), 0.0, 1.0)))
            samp_corrs.append((2.0 * k_plus - int(shots)) / int(shots))
        S_sampled = abs(samp_corrs[0] - samp_corrs[1] + samp_corrs[2] + samp_corrs[3])
    else:
        samp_corrs, S_sampled = list(exact_corrs), S_exact
    return {
        "visibility": V,
        "S_exact": float(S_exact),
        "S_sampled": float(S_sampled),
        "violates_bell": bool(S_exact > 2.0 + 1e-12),
        "tsirelson_bound": float(2.0 * math.sqrt(2.0)),
        "correlators_exact": exact_corrs,
        "correlators_sampled": samp_corrs,
    }


def reconstruct_qubit_mle_qst(theta_deg: float = 55.0, phi_deg: float = 40.0, purity_radius: float = 1.0, shots_per_basis: int = 200, seed: int = 42, max_iter: int = 80) -> Dict[str, Any]:
    th, ph = math.radians(float(theta_deg)), math.radians(float(phi_deg))
    r_mag = float(np.clip(purity_radius, 0.0, 1.0))
    r_true = np.array([r_mag * math.sin(th) * math.cos(ph), r_mag * math.sin(th) * math.sin(ph), r_mag * math.cos(th)])
    I2 = np.eye(2, dtype=np.complex128)
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    rho_true = 0.5 * (I2 + r_true[0] * paulis[0] + r_true[1] * paulis[1] + r_true[2] * paulis[2])
    rng = np.random.default_rng(int(seed))
    n_shots = int(shots_per_basis)
    povms, freqs = [], []
    r_lin = np.zeros(3, dtype=np.float64)
    for axis_i in range(3):
        k_plus = int(rng.binomial(n_shots, np.clip(0.5 * (1.0 + r_true[axis_i]), 0.0, 1.0)))
        k_minus = n_shots - k_plus
        r_lin[axis_i] = (k_plus - k_minus) / n_shots
        povms.append((0.5 * (I2 + paulis[axis_i])) / 3.0)
        povms.append((0.5 * (I2 - paulis[axis_i])) / 3.0)
        freqs.append(k_plus / (3.0 * n_shots))
        freqs.append(k_minus / (3.0 * n_shots))
    rho_lin = 0.5 * (I2 + r_lin[0] * paulis[0] + r_lin[1] * paulis[1] + r_lin[2] * paulis[2])
    rho = 0.5 * I2.copy()
    for _ in range(int(max_iter)):
        R_op = np.zeros((2, 2), dtype=np.complex128)
        for E_k, f_k in zip(povms, freqs):
            p_k = float(np.real(np.trace(E_k @ rho)))
            if p_k > 1e-12 and f_k > 0.0:
                R_op += (f_k / p_k) * E_k
        rho_next = R_op @ rho @ R_op
        rho_next = 0.5 * (rho_next + rho_next.conj().T)
        tr = float(np.real(np.trace(rho_next)))
        if tr > 0:
            rho_next /= tr
        if np.linalg.norm(rho_next - rho) < 1e-10:
            rho = rho_next
            break
        rho = rho_next
    ev_t, ec_t = np.linalg.eigh(rho_true)
    sqrt_t = (ec_t * np.sqrt(np.maximum(ev_t, 0.0))) @ ec_t.conj().T
    M = sqrt_t @ rho @ sqrt_t
    M = 0.5 * (M + M.conj().T)
    fid = float(np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh(M), 0.0))) ** 2)
    return {
        "rho_true": rho_true,
        "rho_linear": rho_lin,
        "rho_mle": rho,
        "min_eig_linear": float(np.min(np.linalg.eigvalsh(rho_lin))),
        "min_eig_mle": float(np.min(np.linalg.eigvalsh(rho))),
        "trace_mle": float(np.real(np.trace(rho))),
        "fidelity_mle": float(np.clip(fid, 0.0, 1.0)),
    }


def simulate_surface_code_d3(x_errors: Iterable[int] = (), z_errors: Iterable[int] = ()) -> Dict[str, Any]:
    """Distance-3 rotated surface code [[9, 1, 3]] stabilizer syndrome, lookup decoder & logical check."""
    # Rotated 3x3 lattice:
    # Z-stabilizers detect X-errors; X-stabilizers detect Z-errors
    # All 4 Z-checks commute with all 4 X-checks (even overlap)
    z_checks = [(0, 1, 3, 4), (4, 5, 7, 8), (1, 2), (6, 7)]
    x_checks = [(1, 2, 4, 5), (3, 4, 6, 7), (0, 3), (5, 8)]
    x_vec = np.zeros(9, dtype=np.int8)
    z_vec = np.zeros(9, dtype=np.int8)
    for q in x_errors:
        x_vec[int(q)] ^= 1
    for q in z_errors:
        z_vec[int(q)] ^= 1

    def _syndrome(err_vec: np.ndarray, checks: List[Tuple[int, ...]]) -> Tuple[int, ...]:
        return tuple(int(np.sum(err_vec[list(c)]) % 2) for c in checks)

    z_syn = _syndrome(x_vec, z_checks)
    x_syn = _syndrome(z_vec, x_checks)

    def _decode_single(syn: Tuple[int, ...], checks: List[Tuple[int, ...]]) -> np.ndarray:
        corr = np.zeros(9, dtype=np.int8)
        if not any(syn):
            return corr
        for q in range(9):
            cand = np.zeros(9, dtype=np.int8)
            cand[q] = 1
            if _syndrome(cand, checks) == syn:
                return cand
        return corr

    x_corr = _decode_single(z_syn, z_checks)
    z_corr = _decode_single(x_syn, x_checks)
    x_res = x_vec ^ x_corr
    z_res = z_vec ^ z_corr
    # Note: X_0 X_3 is an X-stabilizer, so X_0 and X_3 are gauge-equivalent (same Z-syndrome (1,0,0,0))!
    # Therefore Z_L must commute with X_0 X_3 -> Z_L = Z_0 Z_3 Z_6 has 2-qubit overlap with (0,3)!
    #Wait: X_0 X_3 has 2-qubit overlap with Z_0 Z_3 Z_6 (even -> commutes!), so X_0 ^ X_3 = X_0 X_3 has parity 0 on (0,3,6)!
    # And Z_6 Z_7 is a Z-stabilizer, so Z_6 ^ Z_7 commutes with X_L = X_0 X_1 X_2 (0 overlap) and X_6 X_7 X_8 (2 overlap)!
    logical_x_flip = bool(int(np.sum(x_res[[0, 3, 6]]) % 2) == 1)
    logical_z_flip = bool(int(np.sum(z_res[[0, 1, 2]]) % 2) == 1)
    clean_syndrome_after = (not any(_syndrome(x_res, z_checks))) and (not any(_syndrome(z_res, x_checks)))
    return {
        "z_syndrome": z_syn,
        "x_syndrome": x_syn,
        "x_correction": np.where(x_corr == 1)[0].tolist(),
        "z_correction": np.where(z_corr == 1)[0].tolist(),
        "logical_error": bool(logical_x_flip or logical_z_flip or not clean_syndrome_after),
        "clean_syndrome_after_recovery": clean_syndrome_after,
    }
