"""Track XX (Labs 89-92): Lattice Surgery & 15-to-1 MSD, Quantum Darwinism, Altermagnets & Polariton/Dicke."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def simulate_lattice_surgery_msd(p_in: float = 0.01, rounds: int = 2, code_distance: int = 5) -> Dict[str, Any]:
    """Bravyi-Kitaev 15-to-1 Magic State Distillation (p_out ~ 35 p^3) & Lattice Surgery ZZ merge overhead (Lab 89)."""
    p = float(p_in)
    history = [p]
    for _ in range(int(rounds)):
        p_next = min(0.5, 35.0 * (p ** 3) * ((1.0 - p) ** 12) + 105.0 * (p ** 4))
        history.append(float(p_next))
        p = p_next
    d = int(code_distance)
    physical_qubits_2patches = 2 * (2 * d * d - 1) + 2 * d
    return {
        "p_in": float(p_in),
        "p_out": float(p),
        "distillation_history": history,
        "suppression_factor": float(p_in / max(p, 1e-30)),
        "lattice_surgery_cycles": d,
        "lattice_surgery_physical_qubits": physical_qubits_2patches,
    }


def simulate_quantum_darwinism(n_env: int = 8, coupling_angle: float = 0.5 * math.pi) -> Dict[str, Any]:
    """Pure-dephasing c-branching Quantum Darwinism showing redundant objectivity plateau I(S:E_f) ~ H(S) (Lab 90)."""
    N = int(n_env)
    overlap = math.cos(float(coupling_angle))

    def _bin_ent(lam: float) -> float:
        l1 = max(1e-15, min(1.0 - 1e-15, lam))
        l2 = 1.0 - l1
        return float(-(l1 * math.log2(l1) + l2 * math.log2(l2)))

    H_S = _bin_ent(0.5 * (1.0 + abs(overlap) ** N))
    fractions, mutual_infos = [], []
    for m in range(0, N + 1):
        H_Em = _bin_ent(0.5 * (1.0 + abs(overlap) ** m)) if m > 0 else 0.0
        H_SEm = _bin_ent(0.5 * (1.0 + abs(overlap) ** (N - m))) if m < N else 0.0
        fractions.append(m / N)
        mutual_infos.append(float(max(0.0, H_S + H_Em - H_SEm)))

    return {
        "n_env": N,
        "H_S_bits": H_S,
        "fractions": fractions,
        "mutual_information_bits": mutual_infos,
        "plateau_at_quarter": float(mutual_infos[max(1, N // 4)]),
        "has_classical_plateau": bool(mutual_infos[max(1, N // 4)] > 0.9 * H_S and H_S > 0.9),
    }


def solve_altermagnet_berry_dipole(t: float = 1.0, t_J: float = 0.4, tilt_v: float = 0.25, mass_m: float = 0.2, nk: int = 32) -> Dict[str, Any]:
    """2D d-wave altermagnet (zero net magnetization + momentum spin splitting) & tilted Dirac Berry dipole (Lab 91)."""
    ks = np.linspace(-math.pi, math.pi, int(nk), endpoint=False)
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    e0 = -2.0 * float(t) * (np.cos(KX) + np.cos(KY))
    split = float(t_J) * (np.cos(KX) - np.cos(KY))
    e_up, e_dn = e0 + split, e0 - split
    net_mag_sum = float(np.mean(e_up - e_dn))
    max_spin_splitting = float(np.max(np.abs(e_up - e_dn)))

    q = np.linspace(-2.5, 2.5, 101)
    dq = float(q[1] - q[0])
    QX, QY = np.meshgrid(q, q, indexing="ij")
    m_v = float(mass_m)
    E_dirac = float(tilt_v) * QX + np.sqrt(QX ** 2 + QY ** 2 + m_v ** 2)
    omega_z = -0.5 * m_v / ((QX ** 2 + QY ** 2 + m_v ** 2) ** 1.5)
    f0 = 1.0 / (np.exp(np.clip((E_dirac - 0.6) / 0.08, -50.0, 50.0)) + 1.0)
    df_dkx = np.gradient(f0, dq, axis=0)
    berry_dipole_x = float(np.sum(df_dkx * omega_z) * (dq ** 2) / ((2.0 * math.pi) ** 2))
    return {
        "net_magnetization_symmetry_sum": net_mag_sum,
        "max_spin_splitting": max_spin_splitting,
        "berry_curvature_dipole_x": berry_dipole_x,
    }


def solve_polariton_dicke_cavity(omega_c: float = 1.0, omega_a: float = 1.0, g_rabi: float = 0.2, g_dicke: float = 0.7) -> Dict[str, Any]:
    """Exciton-polariton Hopfield mixing & Dicke superradiant phase transition (g_c = sqrt(w_c w_a)/2) (Lab 92)."""
    H_pol = np.array([[float(omega_c), float(g_rabi)], [float(g_rabi), float(omega_a)]], dtype=np.float64)
    ev, ec = np.linalg.eigh(H_pol)
    g_c = 0.5 * math.sqrt(float(omega_c) * float(omega_a))
    if float(g_dicke) > g_c:
        ratio = (g_c / float(g_dicke)) ** 2
        photon_order = ((float(g_dicke) / float(omega_c)) ** 2) * (1.0 - ratio ** 2)
        phase = "Superradiant"
    else:
        photon_order, phase = 0.0, "Normal"
    return {
        "lower_polariton_energy": float(ev[0]),
        "upper_polariton_energy": float(ev[1]),
        "rabi_splitting": float(ev[1] - ev[0]),
        "hopfield_photon_weight": float(ec[0, 0] ** 2),
        "hopfield_exciton_weight": float(ec[1, 0] ** 2),
        "dicke_g_critical": float(g_c),
        "dicke_photon_order": float(photon_order),
        "dicke_phase": phase,
    }
