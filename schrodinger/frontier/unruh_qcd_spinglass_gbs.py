"""Track XIX (Labs 85-88): Unruh/Casimir Vacuum, SU(2)/QCD Running alpha_s, Spin Glasses & CV Gaussian GBS."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def compute_unruh_casimir_vacuum(accel_ms2: float = 2.47e20, plate_dist_nm: float = 100.0) -> Dict[str, Any]:
    """Unruh temperature T_U = hbar*a/(2*pi*c*k_B) & exact 3D Casimir pressure F/A = -pi^2 hbar c / (240 d^4) (Lab 85)."""
    hbar = 1.054571817e-34
    c = 299792458.0
    k_B = 1.380649e-23
    T_unruh = (hbar * float(accel_ms2)) / (2.0 * math.pi * c * k_B)

    d_m = float(plate_dist_nm) * 1e-9
    casimir_pressure_pa = -(math.pi ** 2) * hbar * c / (240.0 * (d_m ** 4))
    casimir_energy_j_m2 = -(math.pi ** 2) * hbar * c / (720.0 * (d_m ** 3))
    return {
        "accel_ms2": float(accel_ms2),
        "unruh_temperature_K": float(T_unruh),
        "plate_dist_nm": float(plate_dist_nm),
        "casimir_pressure_Pa": float(casimir_pressure_pa),
        "casimir_energy_J_m2": float(casimir_energy_j_m2),
    }


def solve_su2_qcd_running_alpha(Q_gev: float = 91.1876, n_flavors: int = 5, beta_su2: float = 2.2) -> Dict[str, Any]:
    """1-loop QCD asymptotic freedom alpha_s(Q) anchored at M_Z + SU(2) 1-plaquette Bessel expectation (Lab 86)."""
    from scipy.special import iv
    M_Z = 91.1876
    alpha_mz = 0.1179
    b0 = (33.0 - 2.0 * int(n_flavors)) / (12.0 * math.pi)
    denom = 1.0 + alpha_mz * b0 * math.log((float(Q_gev) / M_Z) ** 2)
    alpha_s = float(alpha_mz / max(denom, 1e-6))
    su2_plaq = float(iv(2, float(beta_su2)) / max(iv(1, float(beta_su2)), 1e-30))
    return {
        "Q_gev": float(Q_gev),
        "n_flavors": int(n_flavors),
        "alpha_s": alpha_s,
        "su2_plaquette_exact": su2_plaq,
        "is_asymptotically_free": bool(int(n_flavors) < 16.5),
    }


def simulate_spin_glass_annealing(n_spins: int = 5, T_anneal: float = 45.0, steps: int = 180, seed: int = 42) -> Dict[str, Any]:
    """Adiabatic quantum annealing of a frustrated Sherrington-Kirkpatrick spin glass (Lab 87)."""
    n = int(n_spins)
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    J = rng.normal(0.0, 1.0 / math.sqrt(n), size=(n, n))
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    h_loc = rng.normal(0.0, 0.3, size=n)

    hp_diag = np.zeros(dim, dtype=np.float64)
    for i in range(n):
        zi = np.where((idx >> i) & 1, 1.0, -1.0)
        hp_diag += h_loc[i] * zi
        for j in range(i + 1, n):
            zj = np.where((idx >> j) & 1, 1.0, -1.0)
            hp_diag += J[i, j] * zi * zj

    H_D = np.zeros((dim, dim), dtype=np.float64)
    for i in range(n):
        H_D[idx, idx ^ (1 << i)] += -1.0

    gs_energy = float(np.min(hp_diag))
    gs_mask = (np.abs(hp_diag - gs_energy) < 1e-10)

    psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
    dt = float(T_anneal) / int(steps)
    min_gap = float("inf")
    for k in range(int(steps)):
        s = (k + 0.5) / int(steps)
        H_s = 2.0 * (1.0 - s) * H_D + s * np.diag(hp_diag)
        ev, ec = np.linalg.eigh(H_s)
        min_gap = min(min_gap, float(ev[1] - ev[0]))
        psi = ec @ (np.exp(-1j * ev * dt) * (ec.T @ psi))

    success_prob = float(np.sum(np.abs(psi[gs_mask]) ** 2))
    return {
        "n_spins": n,
        "exact_ground_energy": gs_energy,
        "min_spectral_gap": float(min_gap),
        "annealing_success_prob": success_prob,
    }


def simulate_cv_gaussian_gbs(r_sqz: float = 1.0) -> Dict[str, Any]:
    """Two-Mode Squeezed Vacuum (TMSV) covariance matrix, Duan EPR inseparability & 2-mode GBS (Lab 88)."""
    r = float(r_sqz)
    c2, s2 = math.cosh(2.0 * r), math.sinh(2.0 * r)
    V = 0.5 * np.array([
        [c2, 0.0, s2, 0.0],
        [0.0, c2, 0.0, -s2],
        [s2, 0.0, c2, 0.0],
        [0.0, -s2, 0.0, c2],
    ], dtype=np.float64)
    duan_val = float(2.0 * math.exp(-2.0 * r))
    n_bar = math.sinh(r) ** 2
    p_11 = (math.tanh(r) ** 2) / (math.cosh(r) ** 2)
    ent_bits = (n_bar + 1.0) * math.log2(n_bar + 1.0) - (n_bar * math.log2(n_bar) if n_bar > 1e-12 else 0.0)
    return {
        "r_sqz": r,
        "covariance_matrix": V,
        "duan_epr_value": duan_val,
        "is_epr_entangled": bool(duan_val < 2.0 - 1e-9),
        "mean_photons_per_mode": float(n_bar),
        "gbs_p11_prob": float(p_11),
        "entanglement_entropy_bits": float(ent_bits),
    }
