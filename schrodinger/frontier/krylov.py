"""Matrix-Free Lanczos Ground State & Short-Iterative Lanczos DQPT Quenches (Lab 26)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def _tfim_pbc_matvec(v: np.ndarray, n_qubits: int, J: float, h: float) -> np.ndarray:
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    diag = np.zeros(dim, dtype=np.float64)
    for i in range(n_qubits):
        j = (i + 1) % n_qubits
        zi = 1.0 - 2.0 * ((idx >> i) & 1)
        zj = 1.0 - 2.0 * ((idx >> j) & 1)
        diag -= J * (zi * zj)
    out = diag * v
    if h != 0.0:
        for i in range(n_qubits):
            out = out - h * v[idx ^ (1 << i)]
    return out


def exact_tfim_pbc_jw_ground_energy(n_qubits: int, h: float = 1.0, J: float = 1.0) -> float:
    ms = np.arange(n_qubits, dtype=np.float64)
    ks = (2.0 * np.pi / n_qubits) * (ms + 0.5)
    eps = 2.0 * np.sqrt((J ** 2) + (h ** 2) - 2.0 * J * h * np.cos(ks))
    return float(-0.5 * np.sum(eps))


def solve_tfim_lanczos(num_qubits: int = 8, h: float = 1.0, J: float = 1.0, num_states: int = 2) -> Dict[str, Any]:
    n = int(num_qubits)
    dim = 1 << n
    linop = LinearOperator(
        shape=(dim, dim),
        matvec=lambda v: _tfim_pbc_matvec(np.asarray(v, dtype=np.float64), n, float(J), float(h)),
        dtype=np.float64,
    )
    k = min(int(num_states), dim - 2)
    evals, evecs = eigsh(linop, k=k, which="SA", tol=1e-10)
    order = np.argsort(evals)
    evals, evecs = evals[order], evecs[:, order]
    jw_ref = exact_tfim_pbc_jw_ground_energy(n, h=float(h), J=float(J))
    return {
        "num_qubits": n,
        "hilbert_dim": dim,
        "energies": evals.tolist(),
        "ground_energy": float(evals[0]),
        "jw_exact_ground_energy": jw_ref,
        "ground_energy_error": abs(float(evals[0]) - jw_ref),
        "spectral_gap": float(evals[1] - evals[0]) if len(evals) > 1 else 0.0,
        "ground_state": evecs[:, 0],
    }


def _sil_step(psi: np.ndarray, matvec, dt: float, m: int = 12) -> np.ndarray:
    n = len(psi)
    m_eff = min(m, n)
    V = np.zeros((m_eff, n), dtype=np.complex128)
    alpha = np.zeros(m_eff, dtype=np.float64)
    beta = np.zeros(max(m_eff - 1, 0), dtype=np.float64)
    norm0 = float(np.linalg.norm(psi))
    if norm0 == 0.0:
        return psi.copy()
    V[0] = psi / norm0
    k_used = m_eff
    for j in range(m_eff):
        w = matvec(V[j])
        if j > 0:
            w = w - beta[j - 1] * V[j - 1]
        a = float(np.real(np.vdot(V[j], w)))
        alpha[j] = a
        w = w - a * V[j]
        for r in range(j + 1):
            w = w - np.vdot(V[r], w) * V[r]
        if j + 1 < m_eff:
            b = float(np.linalg.norm(w))
            if b < 1e-13:
                k_used = j + 1
                break
            beta[j] = b
            V[j + 1] = w / b
    T = np.diag(alpha[:k_used])
    if k_used > 1:
        T += np.diag(beta[:k_used - 1], 1) + np.diag(beta[:k_used - 1], -1)
    evals, evecs = np.linalg.eigh(T)
    e1_prop = evecs @ (np.exp(-1j * evals * dt) * evecs[0, :].conj())
    return norm0 * (e1_prop @ V[:k_used])


def simulate_tfim_dqpt(num_qubits: int = 8, h_f: float = 2.0, J: float = 1.0, t_max: float = 3.0, steps: int = 60, krylov_dim: int = 12) -> Dict[str, Any]:
    n = int(num_qubits)
    dim = 1 << n
    psi0 = np.zeros(dim, dtype=np.complex128)
    psi0[0] = psi0[-1] = 1.0 / math.sqrt(2.0)
    psi = psi0.copy()
    dt = float(t_max) / int(steps)
    times = np.linspace(0.0, float(t_max), int(steps) + 1)
    loschmidt_rate = np.zeros(int(steps) + 1, dtype=np.float64)
    norms = np.ones(int(steps) + 1, dtype=np.float64)
    mv = lambda v: _tfim_pbc_matvec(v, n, float(J), float(h_f))
    for s in range(1, int(steps) + 1):
        psi = _sil_step(psi, mv, dt, m=int(krylov_dim))
        norms[s] = float(np.linalg.norm(psi))
        ov = abs(complex(np.vdot(psi0, psi)))
        loschmidt_rate[s] = -2.0 * math.log(max(ov, 1e-15)) / n
    return {
        "times": times,
        "loschmidt_rate": loschmidt_rate,
        "max_rate": float(np.max(loschmidt_rate)),
        "max_unitarity_error": float(np.max(np.abs(norms - 1.0))),
        "has_dqpt_cusp": bool(float(h_f) > float(J) and float(np.max(loschmidt_rate)) > 0.25),
    }
