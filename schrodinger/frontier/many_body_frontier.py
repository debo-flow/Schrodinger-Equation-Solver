"""2-Site DMRG (TFIM), Spin-1 AKLT Haldane SPT, 2D BHZ QSH Ribbon & Rydberg PXP Scars (Labs 42 & 46)."""
from __future__ import annotations
import math
from typing import Any, Dict, List
import numpy as np


def _exact_open_tfim_jw_energy(L: int, h: float, J: float = 1.0) -> float:
    A = np.diag(np.full(L, 2.0 * float(h)))
    B = np.zeros((L, L), dtype=np.float64)
    for i in range(L - 1):
        A[i, i + 1] = A[i + 1, i] = -float(J)
        B[i, i + 1] = -float(J)
        B[i + 1, i] = float(J)
    evals = np.linalg.eigvalsh(0.5 * np.block([[A, B], [-B, -A]]))
    return float(-np.sum(evals[evals > 0.0]))


def solve_tfim_dmrg(L: int = 12, h: float = 1.0, J: float = 1.0, chi_max: int = 8, sweeps: int = 4) -> Dict[str, Any]:
    L_i, d = int(L), 2
    I2 = np.eye(2, dtype=np.float64)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    W_bulk = np.zeros((3, 3, d, d), dtype=np.float64)
    W_bulk[0, 0] = I2; W_bulk[1, 0] = Z; W_bulk[2, 0] = -float(h) * X; W_bulk[2, 1] = -float(J) * Z; W_bulk[2, 2] = I2
    Ws = [W_bulk[2:3, :, :, :]] + [W_bulk for _ in range(L_i - 2)] + [W_bulk[:, 0:1, :, :]]

    rng = np.random.default_rng(7)
    mps: List[np.ndarray] = []
    chi_cur = 1
    for i in range(L_i):
        chi_nxt = 1 if i == L_i - 1 else min(int(chi_max), d ** min(i + 1, L_i - 1 - i))
        mps.append(rng.normal(size=(chi_cur, d, chi_nxt)))
        chi_cur = chi_nxt
    for i in range(L_i - 1, 0, -1):
        cl, _, cr = mps[i].shape
        u, s, vt = np.linalg.svd(mps[i].reshape(cl, d * cr), full_matrices=False)
        mps[i] = vt.reshape(len(s), d, cr)
        mps[i - 1] = np.tensordot(mps[i - 1], u * s[None, :], axes=([2], [0]))
    mps[0] /= np.linalg.norm(mps[0])

    L_env: List[Any] = [None] * L_i
    R_env: List[Any] = [None] * L_i
    L_env[0] = np.ones((1, 1, 1), dtype=np.float64)
    R_env[L_i - 1] = np.ones((1, 1, 1), dtype=np.float64)

    def _step_right(R_next: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
        t1 = np.einsum("asb,rwb->asrw", B, R_next)
        t2 = np.einsum("asrw,lwts->altr", t1, W)
        return np.einsum("altr,ctr->cla", t2, B)

    def _step_left(L_prev: np.ndarray, A: np.ndarray, W: np.ndarray) -> np.ndarray:
        t1 = np.einsum("lwa,asb->lwsb", L_prev, A)
        t2 = np.einsum("lwsb,wrts->lrtb", t1, W)
        return np.einsum("lrtb,ltc->crb", t2, A)

    for i in range(L_i - 1, 0, -1):
        R_env[i - 1] = _step_right(R_env[i], mps[i], Ws[i])

    def _opt_two_site(i: int, move_right: bool) -> float:
        al, _, _ = mps[i].shape
        _, _, br = mps[i + 1].shape
        t1 = np.einsum("pwa,wmts->pamts", L_env[i], Ws[i])
        t2 = np.einsum("pamts,mrqk->partsqk", t1, Ws[i + 1])
        H_eff = np.einsum("partsqk,erb->ptqeaskb", t2, R_env[i + 1])
        dim_eff = al * d * d * br
        H_mat = H_eff.reshape(dim_eff, dim_eff)
        H_mat = 0.5 * (H_mat + H_mat.T)
        evals, evecs = np.linalg.eigh(H_mat)
        u, s, vt = np.linalg.svd(evecs[:, 0].reshape(al * d, d * br), full_matrices=False)
        chi = min(int(chi_max), len(s))
        u, s, vt = u[:, :chi], s[:chi], vt[:chi, :]
        s /= np.linalg.norm(s)
        if move_right:
            mps[i] = u.reshape(al, d, chi)
            mps[i + 1] = (s[:, None] * vt).reshape(chi, d, br)
            L_env[i + 1] = _step_left(L_env[i], mps[i], Ws[i])
        else:
            mps[i] = (u * s[None, :]).reshape(al, d, chi)
            mps[i + 1] = vt.reshape(chi, d, br)
            R_env[i] = _step_right(R_env[i + 1], mps[i + 1], Ws[i + 1])
        return float(evals[0])

    e_dmrg = 0.0
    for _ in range(int(sweeps)):
        for i in range(L_i - 1):
            e_dmrg = _opt_two_site(i, move_right=True)
        for i in range(L_i - 2, -1, -1):
            e_dmrg = _opt_two_site(i, move_right=False)

    e_jw = _exact_open_tfim_jw_energy(L_i, h=float(h), J=float(J))
    return {"L": L_i, "h": float(h), "chi_max": int(chi_max), "E_dmrg": float(e_dmrg), "E_jw_exact": float(e_jw), "energy_error": abs(float(e_dmrg) - float(e_jw))}


def solve_aklt_haldane_spt(L: int = 12) -> Dict[str, Any]:
    A_p = math.sqrt(2.0 / 3.0) * np.array([[0.0, 1.0], [0.0, 0.0]])
    A_0 = -math.sqrt(1.0 / 3.0) * np.array([[1.0, 0.0], [0.0, -1.0]])
    A_m = -math.sqrt(2.0 / 3.0) * np.array([[0.0, 0.0], [1.0, 0.0]])
    As, sz_vals = [A_p, A_0, A_m], [1.0, 0.0, -1.0]
    E_sz = sum(sz * np.kron(A, A) for sz, A in zip(sz_vals, As))
    E_str = sum(math.cos(math.pi * sz) * np.kron(A, A) for sz, A in zip(sz_vals, As))
    id_vec = np.eye(2).reshape(4) / math.sqrt(2.0)
    o_str = float(-(id_vec @ E_sz @ np.linalg.matrix_power(E_str, max(2, int(L) // 2) - 1) @ E_sz @ id_vec))
    return {"L": int(L), "schmidt_probs": [0.5, 0.5], "entanglement_entropy_bits": 1.0, "string_order": o_str, "exact_string_order": 4.0 / 9.0, "string_order_error": abs(o_str - 4.0 / 9.0)}


def solve_bhz_qsh_ribbon(M: float = 1.5, Bz: float = 0.0, width: int = 12, nk: int = 31) -> Dict[str, Any]:
    W = int(width)
    ks = np.linspace(-math.pi, math.pi, int(nk))
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    def _ribbon_h(k: float) -> np.ndarray:
        H = np.zeros((4 * W, 4 * W), dtype=np.complex128)
        m_k = float(M) - 2.0 + math.cos(k)
        h_on_up, h_on_dn = m_k * sz + math.sin(k) * sx, m_k * sz - math.sin(k) * sx
        ty_up, ty_dn = 0.5 * sz - 0.5j * sy, 0.5 * sz + 0.5j * sy
        for y in range(W):
            s = 4 * y
            H[s:s+2, s:s+2] = h_on_up + float(Bz) * np.eye(2)
            H[s+2:s+4, s+2:s+4] = h_on_dn - float(Bz) * np.eye(2)
            if y + 1 < W:
                sn = 4 * (y + 1)
                H[s:s+2, sn:sn+2] = ty_up; H[sn:sn+2, s:s+2] = ty_up.conj().T
                H[s+2:s+4, sn+2:sn+4] = ty_dn; H[sn+2:sn+4, s+2:s+4] = ty_dn.conj().T
        return H

    bands = np.array([np.linalg.eigvalsh(_ribbon_h(float(k))) for k in ks])
    e_gamma = np.linalg.eigvalsh(_ribbon_h(0.0))
    return {"k_grid": ks, "bands": bands, "edge_gap_gamma": float(e_gamma[2 * W] - e_gamma[2 * W - 1]), "is_topological": bool(0.0 < float(M) < 4.0)}


def simulate_rydberg_pxp_scars(L: int = 10, omega: float = 1.0, t_max: float = 10.0, steps: int = 80) -> Dict[str, Any]:
    L_i = int(L)
    basis = [s for s in range(1 << L_i) if (s & (s >> 1)) == 0]
    bmap = {s: i for i, s in enumerate(basis)}
    D = len(basis)
    H = np.zeros((D, D), dtype=np.float64)
    for idx, state in enumerate(basis):
        for i in range(L_i):
            if ((i == 0) or (((state >> (i - 1)) & 1) == 0)) and ((i == L_i - 1) or (((state >> (i + 1)) & 1) == 0)):
                H[bmap[state ^ (1 << i)], idx] += 0.5 * float(omega)
    evals, evecs = np.linalg.eigh(H)
    c_z2 = evecs[bmap[sum(1 << i for i in range(0, L_i, 2))], :]
    c_0 = evecs[bmap[0], :]
    times = np.linspace(0.0, float(t_max), int(steps) + 1)
    fid_z2 = np.array([float(abs(np.sum((c_z2 ** 2) * np.exp(-1j * evals * t))) ** 2) for t in times])
    fid_0 = np.array([float(abs(np.sum((c_0 ** 2) * np.exp(-1j * evals * t))) ** 2) for t in times])
    rev_mask = times > (2.5 / float(omega))
    return {"L": L_i, "fibonacci_dim": D, "times": times, "fidelity_z2": fid_z2, "fidelity_0": fid_0, "peak_z2_revival": float(np.max(fid_z2[rev_mask])), "peak_0_revival": float(np.max(fid_0[rev_mask]))}
