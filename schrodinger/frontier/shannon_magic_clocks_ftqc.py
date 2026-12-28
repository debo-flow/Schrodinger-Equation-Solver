"""Track XXII (Labs 97-100): Quantum Shannon Capacities, Magic Polytope/Mana, Optical Clocks & FTQC Estimator."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def _h2(p: float) -> float:
    x = float(np.clip(p, 0.0, 1.0))
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return float(-(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x)))


def compute_quantum_channel_capacities(p: float = 0.15) -> Dict[str, Any]:
    """Exact Quantum Shannon Capacities for Erasure, Depolarizing (Hashing Bound) & Amplitude Damping (Lab 97)."""
    ep = float(np.clip(p, 0.0, 1.0))
    p_err = 0.75 * ep
    qs = np.linspace(0.0, 1.0, 101)
    q_amp_damp = max(0.0, float(max(_h2((1.0 - ep) * q) - _h2(ep * q) for q in qs)))
    return {
        "p": ep,
        "erasure_classical_C": float(1.0 - ep),
        "erasure_quantum_Q": float(max(0.0, 1.0 - 2.0 * ep)),
        "erasure_entanglement_assisted_Cea": float(2.0 * (1.0 - ep)),
        "depolarizing_hashing_Q": float(max(0.0, 1.0 - _h2(p_err) - p_err * math.log2(3.0))),
        "amplitude_damping_Q": float(q_amp_damp),
    }


def compute_magic_polytope_mana(state: str = "T") -> Dict[str, Any]:
    """Qubit Stabilizer Octahedron L1-norm magic & Qutrit discrete Wigner negativity / Mana (Lab 98)."""
    st = state.upper()
    if st == "T":
        bloch = np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0])
    elif st == "H_MAGIC":
        bloch = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    else:
        bloch = np.array([0.0, 0.0, 1.0])
    l1_norm = float(np.sum(np.abs(bloch)))

    w = np.exp(2j * math.pi / 3.0)
    X3 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.complex128)
    Z3 = np.diag([1.0, w, w * w]).astype(np.complex128)
    A0 = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)
    psi3 = (np.array([0.0, 1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)) if st in ("T", "STRANGE", "H_MAGIC") else np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    rho3 = np.outer(psi3, psi3.conj())
    w_vals = []
    for q in range(3):
        for p in range(3):
            D_qp = (w ** ((q * p * 2) % 3)) * (np.linalg.matrix_power(X3, q) @ np.linalg.matrix_power(Z3, p))
            A_qp = D_qp @ A0 @ D_qp.conj().T
            w_vals.append(float(np.real(np.trace(A_qp @ rho3)) / 3.0))
    w_arr = np.array(w_vals)
    mana = float(math.log2(max(1.0, float(np.sum(np.abs(w_arr))))))
    return {
        "state": st,
        "qubit_bloch_l1": l1_norm,
        "is_qubit_magic": bool(l1_norm > 1.0 + 1e-9),
        "qutrit_wigner_min": float(np.min(w_arr)),
        "qutrit_mana_bits": mana,
    }


def simulate_optical_clock_squeezing(N_atoms: int = 20, chi_t: float = 0.08) -> Dict[str, Any]:
    """One-Axis Twisting (OAT) spin-squeezed optical lattice clock Wineland parameter xi_R^2 (Lab 99)."""
    N = int(N_atoms)
    mu = 2.0 * float(chi_t)
    jx = 0.5 * N * (math.cos(float(chi_t)) ** (N - 1))
    A = 1.0 - (math.cos(mu) ** (N - 2))
    B = 4.0 * math.sin(float(chi_t)) * (math.cos(float(chi_t)) ** (N - 2))
    v_min = 0.25 * N * (1.0 + 0.25 * (N - 1) * (A - math.hypot(A, B)))
    xi_R2 = float((N * v_min) / max(jx * jx, 1e-18))
    return {
        "N_atoms": N,
        "chi_t": float(chi_t),
        "mean_spin_Jx": float(jx),
        "wineland_xi_R2": xi_R2,
        "squeezing_gain_db": float(-10.0 * math.log10(max(xi_R2, 1e-12))),
        "beats_sql": bool(xi_R2 < 1.0 - 1e-6),
    }


def estimate_ftqc_resources(
    logical_qubits: int = 100,
    t_count: int = 10 ** 7,
    p_phys: float = 1e-3,
    p_thresh: float = 1e-2,
    cycle_time_us: float = 1.0,
) -> Dict[str, Any]:
    """Surface-code + 15-to-1 T-factory Fault-Tolerant Quantum Computing (FTQC) resource estimator (Lab 100)."""
    Q_log, N_T = int(logical_qubits), int(t_count)
    p, pth = float(p_phys), float(p_thresh)
    if p >= pth:
        raise ValueError("Physical error rate p_phys must be strictly below threshold p_thresh.")
    d_sel, p_L = 3, 1.0
    for d in range(3, 65, 2):
        p_L = 0.1 * ((p / pth) ** (0.5 * (d + 1)))
        if Q_log * N_T * d * p_L <= 0.01:
            d_sel = d
            break
    data_phys = int(round(1.5 * Q_log * (2 * d_sel * d_sel)))
    d_t = max(7, d_sel - 2)
    factory_phys = 16 * (2 * d_t * d_t)
    return {
        "logical_qubits": Q_log,
        "t_count": N_T,
        "code_distance_d": d_sel,
        "logical_error_per_cycle": float(p_L),
        "data_physical_qubits": data_phys,
        "factory_physical_qubits": factory_phys,
        "total_physical_qubits": data_phys + factory_phys,
        "runtime_seconds": float(N_T * d_sel * float(cycle_time_us) * 1e-6),
    }
