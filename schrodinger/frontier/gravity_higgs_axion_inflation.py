"""Track XXI (Labs 93-96): Black Hole Page Curve/Islands, Higgs SSB, Axion Haloscopes & Primordial Inflation."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def compute_black_hole_page_curve(S_bh0: float = 100.0, n_steps: int = 101) -> Dict[str, Any]:
    """Unitary Black Hole Page curve S_rad(t) = min(S_Hawking(t), S_BH(t)) with QES Island transition (Lab 93)."""
    ts = np.linspace(0.0, 1.0, int(n_steps))
    s_hawking = float(S_bh0) * ts
    s_bh = float(S_bh0) * (1.0 - ts)
    s_page = np.minimum(s_hawking, s_bh)
    idx_page = int(np.argmax(s_page))
    t_scrambling = math.log(max(float(S_bh0), 2.0)) / max(float(S_bh0), 1.0)
    return {
        "t_normalized": ts,
        "S_hawking": s_hawking,
        "S_bh": s_bh,
        "S_page_unitary": s_page,
        "page_time_fraction": float(ts[idx_page]),
        "peak_entropy": float(s_page[idx_page]),
        "final_radiation_entropy": float(s_page[-1]),
        "scrambling_time_ratio": float(t_scrambling),
    }


def solve_higgs_electroweak_ssb(v_gev: float = 246.22, m_H_gev: float = 125.25, g_su2: float = 0.6528, gp_u1: float = 0.3499) -> Dict[str, Any]:
    """Electroweak Higgs Mexican-hat SSB: lambda, mu^2, M_W, M_Z, Weinberg angle & rho parameter (Lab 94)."""
    v, m_H = float(v_gev), float(m_H_gev)
    lam = (m_H ** 2) / (2.0 * (v ** 2))
    mu_gev = math.sqrt(lam) * v
    M_W = 0.5 * float(g_su2) * v
    M_Z = 0.5 * math.sqrt(float(g_su2) ** 2 + float(gp_u1) ** 2) * v
    sin2_theta_w = (float(gp_u1) ** 2) / (float(g_su2) ** 2 + float(gp_u1) ** 2)
    rho_tree = (M_W / (M_Z * math.sqrt(1.0 - sin2_theta_w))) ** 2
    return {
        "vev_gev": v,
        "lambda_quartic": float(lam),
        "mu_gev": float(mu_gev),
        "M_W_gev": float(M_W),
        "M_Z_gev": float(M_Z),
        "sin2_theta_W": float(sin2_theta_w),
        "rho_tree_level": float(rho_tree),
        "goldstone_modes": 3,
    }


def compute_axion_haloscope_primakoff(
    m_a_uev: float = 10.0,
    B_tesla: float = 8.0,
    V_liters: float = 136.0,
    Q_factor: float = 5e4,
    C_form: float = 0.4,
    g_agamma_gev_inv: float = 1.5e-15,
) -> Dict[str, Any]:
    """Sikivie axion haloscope Primakoff cavity power & frequency nu = m_a c^2 / h (Lab 95)."""
    freq_ghz = float(m_a_uev) * 0.2417989242
    p_sig_w = (
        1.9e-23
        * ((float(B_tesla) / 8.0) ** 2)
        * (float(V_liters) / 136.0)
        * (float(C_form) / 0.4)
        * (float(Q_factor) / 5e4)
        * ((float(g_agamma_gev_inv) / 1.5e-15) ** 2)
        * (10.0 / max(float(m_a_uev), 1e-6))
    )
    p_primakoff = (0.5 * float(g_agamma_gev_inv) * float(B_tesla) * 0.990) ** 2
    return {
        "m_a_uev": float(m_a_uev),
        "cavity_freq_ghz": float(freq_ghz),
        "signal_power_watts": float(p_sig_w),
        "primakoff_prob_1m": float(p_primakoff),
    }


def solve_primordial_inflation_cmb(model: str = "starobinsky", N_efolds: float = 55.0) -> Dict[str, Any]:
    """Slow-roll primordial inflation observables (epsilon, eta, n_s, r) vs Planck CMB bounds (Lab 96)."""
    N = float(N_efolds)
    m = model.lower()
    if m == "starobinsky":
        eps, eta = 3.0 / (4.0 * N * N), -1.0 / N
    elif m == "quadratic":
        eps = eta = 1.0 / (2.0 * N + 1.0)
    else:
        eps, eta = 1.0 / N, 1.5 / N
    n_s = 1.0 - 6.0 * eps + 2.0 * eta
    r_tensor = 16.0 * eps
    return {
        "model": m,
        "N_efolds": N,
        "epsilon": float(eps),
        "eta": float(eta),
        "spectral_index_ns": float(n_s),
        "tensor_to_scalar_r": float(r_tensor),
        "consistent_with_planck_bicep": bool(0.955 <= n_s <= 0.975 and r_tensor < 0.036),
    }
