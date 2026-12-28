"""Track XVII (Labs 77-80): Attosecond HHG, BCS-BEC Feshbach Crossover, NV Diamond ODMR & Optomechanics/Magnonics."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def simulate_attosecond_hhg(
    E0: float = 0.08,
    omega_l: float = 0.057,
    softening: float = 1.4142,
    n_grid: int = 128,
    n_cycles: float = 2.0,
    steps: int = 600,
) -> Dict[str, Any]:
    """Strong-field 1D soft-core atom Split-Step FFT & three-step HHG cutoff E_c = I_p + 3.17 U_p (Lab 77)."""
    x = np.linspace(-30.0, 30.0, int(n_grid), endpoint=False)
    dx = float(x[1] - x[0])
    V_atom = -1.0 / np.sqrt(x ** 2 + float(softening) ** 2)

    pref = 0.5 / (dx * dx)
    H0 = np.diag(2.0 * pref + V_atom) + np.diag(np.full(len(x) - 1, -pref), 1) + np.diag(np.full(len(x) - 1, -pref), -1)
    evals, evecs = np.linalg.eigh(H0)
    Ip = float(-evals[0])
    psi = evecs[:, 0].astype(np.complex128)
    psi /= math.sqrt(float(np.sum(np.abs(psi) ** 2) * dx))

    Up = (float(E0) ** 2) / (4.0 * (float(omega_l) ** 2))
    cutoff_energy = Ip + 3.17 * Up
    cutoff_harmonic = cutoff_energy / float(omega_l)

    T_tot = float(n_cycles) * (2.0 * math.pi / float(omega_l))
    dt = T_tot / int(steps)
    k = 2.0 * np.pi * np.fft.fftfreq(len(x), d=dx)
    kin_phase = np.exp(-0.5j * (k ** 2) * dt)
    mask = np.cos(0.5 * math.pi * np.clip((np.abs(x) - 22.0) / 8.0, 0.0, 1.0)) ** 0.25

    accel = np.zeros(int(steps), dtype=np.float64)
    dV_dx = x / ((x ** 2 + float(softening) ** 2) ** 1.5)
    for s in range(int(steps)):
        t = (s + 0.5) * dt
        env = math.sin(math.pi * t / T_tot) ** 2
        E_t = float(E0) * env * math.sin(float(omega_l) * t)
        pot_half = np.exp(-0.5j * (V_atom + x * E_t) * dt)
        psi = np.fft.ifft(np.fft.fft(psi * pot_half) * kin_phase) * pot_half * mask
        dens = np.abs(psi) ** 2
        accel[s] = -float(np.sum(dens * dV_dx) * dx) - E_t

    win = np.hanning(len(accel))
    spec = np.abs(np.fft.rfft(accel * win)) ** 2
    harm_orders = (2.0 * math.pi * np.fft.rfftfreq(len(accel), d=dt)) / float(omega_l)
    return {
        "I_p_ha": Ip,
        "U_p_ha": float(Up),
        "cutoff_energy_ha": float(cutoff_energy),
        "cutoff_harmonic_order": float(cutoff_harmonic),
        "harmonic_orders": harm_orders,
        "hhg_spectrum": spec,
        "surviving_norm": float(np.sum(np.abs(psi) ** 2) * dx),
    }


def solve_bcs_bec_feshbach(
    inv_kFa: float = 0.0,
    B_gauss: float = 202.1,
    B0_gauss: float = 202.1,
    delta_B: float = 7.8,
    a_bg_bohr: float = 174.0,
) -> Dict[str, Any]:
    """Feshbach resonance a(B) & Leggett mean-field BCS-BEC crossover across 1/(k_F a) (Lab 78)."""
    det = float(B_gauss) - float(B0_gauss)
    a_s = float("inf") if abs(det) < 1e-9 else float(a_bg_bohr) * (1.0 - float(delta_B) / det)

    x_param = float(inv_kFa)
    u = np.linspace(1e-4, 18.0, 600)
    du = float(u[1] - u[0])

    def _residuals(mu: float, delta: float):
        xi = u * u - mu
        E = np.sqrt(xi * xi + delta * delta)
        n_lhs = 1.5 * float(np.sum((u ** 2) * (1.0 - xi / E)) * du)
        g_lhs = (2.0 / math.pi) * float(np.sum((u ** 2) * (1.0 / E - 1.0 / (u ** 2))) * du)
        return n_lhs - 1.0, g_lhs + x_param

    mu_cur = 1.0 if x_param < -1.0 else (-x_param * x_param if x_param > 1.0 else 0.59)
    d_cur = 0.68 if abs(x_param) <= 1.0 else (max(0.05, (8.0 / math.e ** 2) * math.exp(0.5 * math.pi * x_param)) if x_param < -1.0 else math.sqrt(16.0 * x_param / (3.0 * math.pi)))
    for _ in range(30):
        f1, f2 = _residuals(mu_cur, d_cur)
        if abs(f1) < 1e-6 and abs(f2) < 1e-6:
            break
        eps = 1e-4
        f1m, f2m = _residuals(mu_cur + eps, d_cur)
        f1d, f2d = _residuals(mu_cur, d_cur + eps)
        J = np.array([[(f1m - f1) / eps, (f1d - f1) / eps], [(f2m - f2) / eps, (f2d - f2) / eps]])
        try:
            step = np.linalg.solve(J, np.array([-f1, -f2]))
        except np.linalg.LinAlgError:
            break
        mu_cur += 0.7 * float(step[0])
        d_cur = max(1e-4, d_cur + 0.7 * float(step[1]))

    regime = "BCS" if x_param < -0.5 else ("BEC" if x_param > 0.5 else "Unitary Crossover")
    return {
        "inv_kFa": x_param,
        "feshbach_a_bohr": float(a_s),
        "mu_over_EF": float(mu_cur),
        "delta_over_EF": float(d_cur),
        "bertsch_xi_qmc": 0.370,
        "regime": regime,
    }


def solve_nv_diamond_odmr(B_gauss: float = 50.0, theta_deg: float = 0.0, D_ghz: float = 2.87, E_ghz: float = 0.005) -> Dict[str, Any]:
    """Spin-1 NV- center in diamond Hamiltonian & ODMR Zeeman doublet spectrum (Lab 79)."""
    gamma_e_ghz_per_g = 0.002802495
    th = math.radians(float(theta_deg))
    Bz = float(B_gauss) * math.cos(th)
    Bx = float(B_gauss) * math.sin(th)

    s2 = 1.0 / math.sqrt(2.0)
    Sx = s2 * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
    Sy = s2 * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
    Sz = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.complex128)

    H = float(D_ghz) * (Sz @ Sz) + float(E_ghz) * (Sx @ Sx - Sy @ Sy) + gamma_e_ghz_per_g * (Bx * Sx + Bz * Sz)
    evals = np.linalg.eigvalsh(H)
    f_minus = float(evals[1] - evals[0])
    f_plus = float(evals[2] - evals[0])
    splitting_ghz = f_plus - f_minus

    freqs = np.linspace(float(D_ghz) - 0.35, float(D_ghz) + 0.35, 141)
    lw = 0.008
    odmr = 1.0 - 0.15 * ((lw ** 2) / ((freqs - f_minus) ** 2 + lw ** 2) + (lw ** 2) / ((freqs - f_plus) ** 2 + lw ** 2))
    return {
        "eigenvalues_ghz": evals.tolist(),
        "f_minus_ghz": f_minus,
        "f_plus_ghz": f_plus,
        "zeeman_splitting_ghz": float(splitting_ghz),
        "freqs_ghz": freqs,
        "odmr_fluorescence": odmr,
    }


def solve_optomechanics_magnonics(
    g_coupling: float = 0.40,
    detuning: float = 0.0,
    kappa: float = 0.25,
    gamma_m: float = 0.01,
) -> Dict[str, Any]:
    """Cavity optomechanics OMIT transparency & cavity magnon-polariton avoided crossing (Lab 80)."""
    C = 4.0 * (float(g_coupling) ** 2) / max(float(kappa) * float(gamma_m), 1e-12)
    H_eff = np.array([
        [0.5 * float(detuning) - 0.5j * float(kappa), float(g_coupling)],
        [float(g_coupling), -0.5 * float(detuning) - 0.5j * float(gamma_m)],
    ], dtype=np.complex128)
    eigs = np.linalg.eigvals(H_eff)
    splitting = float(abs(eigs[0].real - eigs[1].real))

    dp = np.linspace(-1.5, 1.5, 151)
    chi_m = 1.0 / (0.5 * float(gamma_m) - 1j * dp)
    denom = 0.5 * float(kappa) - 1j * dp + (float(g_coupling) ** 2) * chi_m
    t_omit = np.abs(1.0 - 0.5 * float(kappa) / denom) ** 2
    t_center = float(t_omit[len(dp) // 2])
    return {
        "cooperativity_C": float(C),
        "normal_mode_splitting": splitting,
        "omit_center_transmission": t_center,
        "probe_detuning": dp,
        "omit_transmission": t_omit,
    }
