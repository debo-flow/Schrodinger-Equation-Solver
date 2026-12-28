"""Track XII (Labs 57-60): Bosonic GKP/Kerr-Cat QEC, Kitaev Honeycomb Liquid, NEGF Transport & 3D Weyl."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def simulate_gkp_kerr_cat(delta_gkp: float = 0.30, alpha_cat: float = 2.0, n_grid: int = 256) -> Dict[str, Any]:
    """Finite-energy GKP |0_L> grid state stabilizer check & Kerr-Cat parity/photon-number diagnostics (Lab 57)."""
    x = np.linspace(-8.0, 8.0, int(n_grid), endpoint=False)
    dx = float(x[1] - x[0])
    d = float(delta_gkp)
    spacing = 2.0 * math.sqrt(math.pi)
    psi = np.zeros_like(x)
    for s in range(-4, 5):
        center = s * spacing
        psi += math.exp(-0.5 * (d * center) ** 2) * np.exp(-0.5 * ((x - center) / d) ** 2)
    psi /= math.sqrt(float(np.sum(psi ** 2) * dx))

    # GKP displacement stabilizer S_q = exp(i * 2*sqrt(pi) * q) expectation value
    sq_exp = float(np.real(np.sum((psi ** 2) * np.exp(1j * spacing * x)) * dx))
    # Momentum-space stabilizer S_p = exp(-i * 2*sqrt(pi) * p)
    k = 2.0 * np.pi * np.fft.fftfreq(len(x), d=dx)
    psi_k = np.fft.fft(psi)
    pk = np.abs(psi_k) ** 2
    pk /= float(np.sum(pk))
    sp_exp = float(np.real(np.sum(pk * np.exp(-1j * spacing * k))))

    # Even Kerr-Cat state |C+> ~ |alpha> + |-alpha> mean photon number
    a2 = float(alpha_cat) ** 2
    n_bar_even = a2 * math.tanh(a2)
    n_bar_odd = a2 / math.tanh(max(a2, 1e-8))
    return {
        "delta_gkp": d,
        "gkp_Sq_expectation": sq_exp,
        "gkp_Sp_expectation": sp_exp,
        "kerr_cat_nbar_even": float(n_bar_even),
        "kerr_cat_nbar_odd": float(n_bar_odd),
    }


def solve_kitaev_honeycomb(Jx: float = 1.0, Jy: float = 1.0, Jz: float = 1.0, kappa: float = 0.0, nk: int = 24) -> Dict[str, Any]:
    """Kitaev 2D honeycomb spin liquid exact Majorana dispersion, gap & FHS Chern number (Lab 58)."""
    # Reciprocal lattice basis for honeycomb
    b1 = 2.0 * math.pi * np.array([1.0, -1.0 / math.sqrt(3.0)])
    b2 = 2.0 * math.pi * np.array([0.0, 2.0 / math.sqrt(3.0)])
    n1 = np.array([0.5, 0.5 * math.sqrt(3.0)])
    n2 = np.array([-0.5, 0.5 * math.sqrt(3.0)])

    # Check triangle inequality for gapless B-phase vs gapped Abelian A-phase
    js = sorted([abs(float(Jx)), abs(float(Jy)), abs(float(Jz))])
    in_b_phase = bool(js[0] + js[1] > js[2])

    vecs = np.zeros((int(nk), int(nk), 2), dtype=np.complex128)
    min_gap = float("inf")
    for ix in range(int(nk)):
        for iy in range(int(nk)):
            k = (ix / int(nk)) * b1 + (iy / int(nk)) * b2
            fk = float(Jx) * np.exp(1j * np.dot(k, n1)) + float(Jy) * np.exp(1j * np.dot(k, n2)) + float(Jz)
            # Three-spin TRS-breaking mass term Delta(k) = 4 kappa (sin(k.n1) - sin(k.n2) + sin(k.(n2 - n1)))
            dk = 4.0 * float(kappa) * (math.sin(float(np.dot(k, n1))) - math.sin(float(np.dot(k, n2))) + math.sin(float(np.dot(k, n2 - n1))))
            H = np.array([[dk, 1j * fk], [-1j * np.conj(fk), -dk]], dtype=np.complex128)
            ev, ec = np.linalg.eigh(H)
            min_gap = min(min_gap, float(ev[1] - ev[0]))
            vecs[ix, iy] = ec[:, 0]

    chern_int = 0
    if abs(float(kappa)) > 1e-6:
        flux = 0.0
        for ix in range(int(nk)):
            for iy in range(int(nk)):
                u00 = vecs[ix, iy]
                u10 = vecs[(ix + 1) % int(nk), iy]
                u11 = vecs[(ix + 1) % int(nk), (iy + 1) % int(nk)]
                u01 = vecs[ix, (iy + 1) % int(nk)]
                flux += float(np.angle(np.vdot(u00, u10) * np.vdot(u10, u11) * np.vdot(u11, u01) * np.vdot(u01, u00)))
        chern_int = int(round(flux / (2.0 * math.pi)))

    return {
        "phase": "Non-Abelian Ising (C!=0)" if (in_b_phase and abs(chern_int) == 1) else ("Gapless B-Phase" if in_b_phase else "Gapped Abelian A-Phase"),
        "min_gap": float(min_gap),
        "chern_number": chern_int,
        "in_b_phase": in_b_phase,
    }


def solve_negf_transport_1d(
    n_sites: int = 12,
    t: float = 1.0,
    barrier_height: float = 0.0,
    double_barrier: bool = False,
    n_energies: int = 61,
) -> Dict[str, Any]:
    """1D Mesoscopic NEGF Landauer-Buttiker transmission T(E) = Tr[Gamma_L G^r Gamma_R G^a] (Lab 59)."""
    N = int(n_sites)
    H = np.zeros((N, N), dtype=np.complex128)
    for i in range(N - 1):
        H[i, i + 1] = H[i + 1, i] = -float(t)
    if double_barrier and N >= 7:
        H[2, 2] = float(barrier_height)
        H[N - 3, N - 3] = float(barrier_height)
    elif float(barrier_height) != 0.0:
        H[N // 2, N // 2] = float(barrier_height)

    energies = np.linspace(-1.92 * float(t), 1.92 * float(t), int(n_energies))
    T_vals = np.zeros(len(energies), dtype=np.float64)
    I_N = np.eye(N, dtype=np.complex128)

    for idx, E in enumerate(energies):
        # Exact 1D semi-infinite tight-binding lead self-energy: Sigma(E) = (E - i*sqrt(4 t^2 - E^2)) / 2
        val = max(0.0, 4.0 * (float(t) ** 2) - float(E) ** 2)
        sigma = 0.5 * (float(E) - 1j * math.sqrt(val))
        SigL = np.zeros((N, N), dtype=np.complex128); SigL[0, 0] = sigma
        SigR = np.zeros((N, N), dtype=np.complex128); SigR[N - 1, N - 1] = sigma
        GamL = 1j * (SigL - SigL.conj().T)
        GamR = 1j * (SigR - SigR.conj().T)
        Gr = np.linalg.inv((float(E) + 1e-12j) * I_N - H - SigL - SigR)
        T_vals[idx] = float(np.real(np.trace(GamL @ Gr @ GamR @ Gr.conj().T)))

    return {
        "energies": energies,
        "transmission": T_vals,
        "max_transmission": float(np.max(T_vals)),
        "mean_transmission": float(np.mean(T_vals)),
        "quantized_conductance_G0": float(np.max(T_vals)),
    }


def solve_veselago_weyl(theta_inc_deg: float = 30.0, n_ratio: float = -1.0, b_weyl: float = 1.0) -> Dict[str, Any]:
    """Graphene p-n Veselago negative refraction + 3D Weyl semimetal node separation & chirality (Lab 60)."""
    # Veselago Snell's law: n1 sin(theta_i) = n2 sin(theta_t) with n2/n1 = n_ratio < 0
    sin_t = math.sin(math.radians(float(theta_inc_deg))) / float(n_ratio)
    theta_trans_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_t))))

    # 3D 2-band Weyl semimetal: H(k) = sin(kx) sx + sin(ky) sy + (2 + cos(k0) - cos(kx) - cos(ky) - cos(kz)) sz
    k0 = float(np.clip(b_weyl, 0.2, 2.5))
    # Weyl nodes sit at (0, 0, +k0) and (0, 0, -k0)
    # Chirality chi = sign(det(Jacobian of d(k))) at (0, 0, +/- k0):
    # d_x ~ kx, d_y ~ ky, d_z ~ +/- sin(k0) * (kz -/+ k0) => det = +/- sin(k0)
    chi_plus = int(np.sign(math.sin(k0)))
    chi_minus = int(np.sign(-math.sin(k0)))
    return {
        "theta_inc_deg": float(theta_inc_deg),
        "theta_trans_deg": float(theta_trans_deg),
        "negative_refraction": bool(theta_trans_deg < 0.0 and float(theta_inc_deg) > 0.0),
        "weyl_node_kz": [float(-k0), float(k0)],
        "node_chiralities": [chi_minus, chi_plus],
        "net_chirality": chi_minus + chi_plus,
        "fermi_arc_length": float(2.0 * k0),
    }
