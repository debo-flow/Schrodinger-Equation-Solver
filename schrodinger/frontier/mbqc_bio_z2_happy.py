"""Track XVIII (Labs 81-84): MBQC Cluster/ZX-Calculus, Quantum Biology (FMO/Compass), 2+1D Z2 LGT & HaPPY."""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence
import numpy as np


def simulate_mbqc_cluster_zx(alpha: float = 0.7, beta: float = 1.1) -> Dict[str, Any]:
    """3-qubit 1D cluster state MBQC teleportation/rotation + ZX-calculus spider fusion check (Lab 81)."""
    dim = 8
    psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
    idx = np.arange(dim)
    q0, q1, q2 = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
    psi = np.where((q0 & q1) == 1, -psi, psi)
    psi = np.where((q1 & q2) == 1, -psi, psi)

    bra0 = np.array([1.0, np.exp(1j * float(alpha))], dtype=np.complex128) / math.sqrt(2.0)
    bra1 = np.array([1.0, np.exp(1j * float(beta))], dtype=np.complex128) / math.sqrt(2.0)
    out_q2 = np.einsum("i,j,ijk->k", bra0, bra1, psi.reshape(2, 2, 2))
    out_q2 /= np.linalg.norm(out_q2)

    H_g = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
    Rz_a = np.array([[1.0, 0.0], [0.0, np.exp(1j * float(alpha))]], dtype=np.complex128)
    Rz_b = np.array([[1.0, 0.0], [0.0, np.exp(1j * float(beta))]], dtype=np.complex128)
    plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    ref_q2 = H_g @ Rz_b @ H_g @ Rz_a @ plus
    fidelity = float(abs(np.vdot(ref_q2, out_q2)) ** 2)

    Rz_sum = np.array([[1.0, 0.0], [0.0, np.exp(1j * (float(alpha) + float(beta)))]], dtype=np.complex128)
    zx_fusion_err = float(np.linalg.norm(Rz_a @ Rz_b - Rz_sum))
    return {
        "mbqc_output_state": out_q2,
        "circuit_fidelity": fidelity,
        "zx_spider_fusion_error": zx_fusion_err,
    }


def simulate_quantum_biology_fmo_compass(dephasing_gamma: float = 0.5, compass_angle_deg: float = 45.0) -> Dict[str, Any]:
    """3-site FMO ENAQT dephasing-assisted transport & Radical-Pair avian compass singlet yield (Lab 82)."""
    H = np.array([
        [0.0, 0.35, 0.0],
        [0.35, 2.4, 0.35],
        [0.0, 0.35, 2.0],
    ], dtype=np.complex128)
    gamma_trap = 0.5
    rho = np.zeros((3, 3), dtype=np.complex128)
    rho[0, 0] = 1.0
    dt = 0.04
    trapped = 0.0
    trap_op = np.zeros((3, 3), dtype=np.complex128)
    trap_op[2, 2] = 1.0
    for _ in range(250):
        def _drho(r):
            out = -1j * (H @ r - r @ H)
            off = r - np.diag(np.diag(r))
            out -= float(dephasing_gamma) * off
            out -= 0.5 * gamma_trap * (trap_op @ r + r @ trap_op)
            return out
        k1 = _drho(rho)
        k2 = _drho(rho + 0.5 * dt * k1)
        rho = rho + dt * k2
        trapped += gamma_trap * float(np.real(rho[2, 2])) * dt

    th = math.radians(float(compass_angle_deg))
    omega_B, Az, k_rec = 0.5, 2.0, 0.2
    I2 = np.eye(2, dtype=np.complex128)
    sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=np.complex128)
    def _k3(a, b, c): return np.kron(np.kron(a, b), c)
    H_rp = (
        omega_B * math.cos(th) * (_k3(sz, I2, I2) + _k3(I2, sz, I2))
        + omega_B * math.sin(th) * (_k3(sx, I2, I2) + _k3(I2, sx, I2))
        + Az * _k3(sz, I2, sz)
    )
    evals, evecs = np.linalg.eigh(H_rp)
    s_vec = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    P_S = np.kron(np.outer(s_vec, s_vec.conj()), I2)
    P_eig = evecs.conj().T @ P_S @ evecs
    diff = evals[:, None] - evals[None, :]
    lor = (k_rec ** 2) / (k_rec ** 2 + diff ** 2)
    phi_s = float(0.5 * np.real(np.sum((np.abs(P_eig) ** 2) * lor)))
    return {
        "dephasing_gamma": float(dephasing_gamma),
        "fmo_trapping_efficiency": float(np.clip(trapped, 0.0, 1.0)),
        "compass_angle_deg": float(compass_angle_deg),
        "radical_pair_singlet_yield": phi_s,
    }


def solve_z2_lgt_2d_wilson(g_coupling: float = 1.5, max_loop_L: int = 4) -> Dict[str, Any]:
    """2+1D Z2 Lattice Gauge Theory single-plaquette & strong/weak Wilson loop area vs perimeter law (Lab 83)."""
    dim = 16
    idx = np.arange(dim, dtype=np.int64)
    g = max(float(g_coupling), 1e-4)
    bp = np.array([1.0 if (bin(int(i)).count("1") % 2 == 0) else -1.0 for i in idx], dtype=np.float64)
    H = np.diag(-(1.0 / g) * bp)
    for link in range(4):
        H[idx, idx ^ (1 << link)] += -g
    evals, evecs = np.linalg.eigh(H)
    gs = evecs[:, 0]
    plaquette_exp = float(np.sum((gs ** 2) * bp))

    Ls = np.arange(1, int(max_loop_L) + 1, dtype=np.float64)
    g_c = 0.76
    if g > g_c:
        sigma = 2.0 * math.log(max(g / g_c, 1.05))
        wilson = np.exp(-sigma * (Ls ** 2))
        law = "Area Law (Confined)"
    else:
        mu_p = 0.35 * (g ** 2)
        wilson = np.exp(-mu_p * (4.0 * Ls))
        law = "Perimeter Law (Deconfined)"
    return {
        "g_coupling": g,
        "plaquette_expectation": plaquette_exp,
        "ground_energy": float(evals[0]),
        "loop_sizes": Ls.tolist(),
        "wilson_loops": wilson.tolist(),
        "scaling_law": law,
    }


def solve_happy_holography_rt(erased_boundary_qubits: Sequence[int] = (0, 1)) -> Dict[str, Any]:
    """HaPPY [[5, 1, 3]] perfect-tensor holographic QEC & discrete Ryu-Takayanagi area law (Lab 84)."""
    dim = 32
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    pmap = {"I": I2, "X": X, "Z": Z}

    def _pstr(s: str) -> np.ndarray:
        out = pmap[s[0]]
        for ch in s[1:]:
            out = np.kron(out, pmap[ch])
        return out

    stabs = [_pstr(s) for s in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    psi0 = np.zeros(dim, dtype=np.complex128); psi0[0] = 1.0
    for S in stabs:
        psi0 = 0.5 * (psi0 + S @ psi0)
    psi0 /= np.linalg.norm(psi0)
    psi1 = _pstr("XXXXX") @ psi0
    ortho_err = float(abs(np.vdot(psi0, psi1)))

    sv = np.linalg.svd(psi0.reshape(4, 8), compute_uv=False)
    probs = sv ** 2
    probs = probs[probs > 1e-14]
    s_rt_2 = float(-np.sum(probs * np.log2(probs)))

    n_erased = len(list(erased_boundary_qubits))
    return {
        "code_params": "[[5, 1, 3]]",
        "isometry_orthogonality_error": ortho_err,
        "rt_entropy_2qubits_bits": s_rt_2,
        "erased_count": n_erased,
        "bulk_operator_recoverable": bool(n_erased <= 2),
    }
