"""Track XV (Labs 69-72): phi^4 & Sine-Gordon Solitons, Analog Hawking BEC, Skyrmions, Fluxonium & dc-SQUID."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def solve_phi4_sine_gordon_solitons(velocity: float = 0.3, n_grid: int = 401) -> Dict[str, Any]:
    """Exact 1+1D phi^4 kink & Sine-Gordon soliton rest/boosted energies and topological charges (Lab 69)."""
    v = float(np.clip(velocity, -0.95, 0.95))
    gamma = 1.0 / math.sqrt(1.0 - v * v)
    x = np.linspace(-12.0, 12.0, int(n_grid))
    dx = float(x[1] - x[0])

    # 1. phi^4 kink: V(phi) = 0.25*(phi^2 - 1)^2, static kink phi(x) = tanh(x / sqrt(2)), exact E_rest = 2*sqrt(2)/3
    phi4 = np.tanh(gamma * x / math.sqrt(2.0))
    dphi4_dx = np.gradient(phi4, dx)
    dphi4_dt = -v * dphi4_dx
    e_dens_4 = 0.5 * (dphi4_dt ** 2 + dphi4_dx ** 2) + 0.25 * ((phi4 ** 2 - 1.0) ** 2)
    e_phi4_num = float(np.sum(e_dens_4) * dx)
    e_phi4_exact = gamma * (2.0 * math.sqrt(2.0) / 3.0)
    q_phi4 = 0.5 * float(phi4[-1] - phi4[0])

    # 2. Sine-Gordon soliton: V(phi) = 1 - cos(phi), static kink phi = 4 arctan(exp(x)), exact E_rest = 8.0
    phi_sg = 4.0 * np.arctan(np.exp(gamma * x))
    dsg_dx = np.gradient(phi_sg, dx)
    dsg_dt = -v * dsg_dx
    e_dens_sg = 0.5 * (dsg_dt ** 2 + dsg_dx ** 2) + (1.0 - np.cos(phi_sg))
    e_sg_num = float(np.sum(e_dens_sg) * dx)
    e_sg_exact = gamma * 8.0
    q_sg = float(phi_sg[-1] - phi_sg[0]) / (2.0 * math.pi)

    return {
        "velocity": v,
        "lorentz_gamma": gamma,
        "phi4_energy_num": e_phi4_num,
        "phi4_energy_exact": e_phi4_exact,
        "phi4_topological_charge": q_phi4,
        "sg_energy_num": e_sg_num,
        "sg_energy_exact": e_sg_exact,
        "sg_topological_charge": q_sg,
    }


def simulate_analog_hawking_bec(v_flow: float = 1.2, c_sub: float = 1.6, c_sup: float = 0.6, xi: float = 0.8) -> Dict[str, Any]:
    """Transonic 1D BEC acoustic black hole horizon, surface gravity kappa_H & Hawking temperature T_H (Lab 70)."""
    x = np.linspace(-8.0, 8.0, 401)
    # Speed of sound profile transitioning from c_sub (> v_flow, exterior) to c_sup (< v_flow, interior)
    cs = 0.5 * (float(c_sub) + float(c_sup)) - 0.5 * (float(c_sub) - float(c_sup)) * np.tanh(x / float(xi))
    v = np.full_like(x, float(v_flow))
    mach = v / cs
    # Horizon x_H where v(x) == cs(x)
    idx_h = int(np.argmin(np.abs(v - cs)))
    d_diff = np.gradient(v - cs, float(x[1] - x[0]))
    kappa_H = abs(float(d_diff[idx_h]))
    T_H = kappa_H / (2.0 * math.pi)
    omegas = np.linspace(0.05, 3.0, 60)
    planck_occ = 1.0 / (np.exp(np.minimum(omegas / max(T_H, 1e-8), 500.0)) - 1.0)
    return {
        "x": x,
        "mach_number": mach,
        "has_horizon": bool(np.min(mach) < 1.0 < np.max(mach)),
        "horizon_position": float(x[idx_h]),
        "surface_gravity_kappa": kappa_H,
        "hawking_temperature": float(T_H),
        "planck_spectrum": planck_occ,
    }


def simulate_magnetic_skyrmion(radius: float = 2.0, helicity_rad: float = 0.0, n_grid: int = 81) -> Dict[str, Any]:
    """2D chiral magnetic skyrmion texture m(x, y) verifying integer topological charge Q = +/- 1 (Lab 71)."""
    L = 10.0
    xs = np.linspace(-L, L, int(n_grid))
    dx = float(xs[1] - xs[0])
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    R = np.sqrt(X ** 2 + Y ** 2)
    phi = np.arctan2(Y, X)
    # Profile theta(r) = 2 * arctan((R0 / r)^2) -> theta(0) = pi (core down), theta(inf) = 0 (bg up)
    theta = 2.0 * np.arctan((float(radius) / np.maximum(R, 1e-12)) ** 2)
    mx = np.sin(theta) * np.cos(phi + float(helicity_rad))
    my = np.sin(theta) * np.sin(phi + float(helicity_rad))
    mz = np.cos(theta)

    dmx_dx, dmx_dy = np.gradient(mx, dx, dx)
    dmy_dx, dmy_dy = np.gradient(my, dx, dx)
    dmz_dx, dmz_dy = np.gradient(mz, dx, dx)
    # Topological charge density m . (dm/dx x dm/dy) / (4 pi)
    cx = dmy_dx * dmz_dy - dmz_dx * dmy_dy
    cy = dmz_dx * dmx_dy - dmx_dx * dmz_dy
    cz = dmx_dx * dmy_dy - dmy_dx * dmx_dy
    q_dens = (mx * cx + my * cy + mz * cz) / (4.0 * math.pi)
    q_total = float(np.sum(q_dens) * dx * dx)
    return {
        "radius": float(radius),
        "skyrmion_charge_raw": q_total,
        "skyrmion_charge_int": int(round(q_total)),
        "core_mz": float(mz[int(n_grid) // 2, int(n_grid) // 2]),
        "edge_mz": float(mz[0, 0]),
    }


def solve_fluxonium_and_squid(
    E_C: float = 1.0,
    E_L: float = 0.5,
    E_J: float = 4.0,
    phi_ext: float = math.pi,
    n_basis: int = 32,
) -> Dict[str, Any]:
    """Fluxonium qubit diagonalization in harmonic oscillator basis + dc-SQUID critical current (Lab 72)."""
    from scipy.linalg import expm
    m = int(n_basis)
    # Harmonic oscillator part H_0 = 4 E_C n^2 + 0.5 E_L phi^2 => hbar*omega_LC = sqrt(8 E_C E_L)
    w_lc = math.sqrt(8.0 * float(E_C) * float(E_L))
    phi_zpf = (2.0 * float(E_C) / float(E_L)) ** 0.25
    a = np.zeros((m, m), dtype=np.float64)
    for k in range(1, m):
        a[k - 1, k] = math.sqrt(k)
    phi_op = phi_zpf * (a + a.T)
    # Exact cos(phi - phi_ext) via matrix exponential
    exp_iphi = expm(1j * (phi_op - float(phi_ext) * np.eye(m)))
    cos_op = 0.5 * (exp_iphi + exp_iphi.conj().T).real
    H = np.diag(w_lc * (np.arange(m, dtype=np.float64) + 0.5)) - float(E_J) * cos_op
    H = 0.5 * (H + H.T)
    evals = np.linalg.eigvalsh(H)
    w01 = float(evals[1] - evals[0])
    w12 = float(evals[2] - evals[1])

    # dc-SQUID flux modulation I_c(Phi) / (2 I_0) = |cos(pi * Phi / Phi_0)|
    flux_ratio = float(phi_ext) / (2.0 * math.pi)
    squid_ic_ratio = abs(math.cos(math.pi * flux_ratio))
    return {
        "energies": evals[:5].tolist(),
        "omega_01": w01,
        "omega_12": w12,
        "anharmonicity": float(w12 - w01),
        "squid_ic_ratio": float(squid_ic_ratio),
    }
