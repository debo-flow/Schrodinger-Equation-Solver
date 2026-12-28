"""Condensed Matter, Topology & Driven Systems (Labs 24, 29, 30, 34)."""
from __future__ import annotations
import numpy as np
from scipy.special import j0
from typing import Dict, Any


def solve_ssh_chain(v: float = 0.5, w: float = 1.5, num_cells: int = 16) -> Dict[str, Any]:
    """Su-Schrieffer-Heeger (SSH) 1D topological dimer chain with Zak phase."""
    n = 2 * num_cells
    H = np.zeros((n, n), dtype=np.float64)
    for c in range(num_cells):
        a, b = 2 * c, 2 * c + 1
        H[a, b] = H[b, a] = v
        if c + 1 < num_cells:
            H[b, 2 * (c + 1)] = H[2 * (c + 1), b] = w
    energies, states = np.linalg.eigh(H)
    zak_phase = float(np.pi if abs(w) > abs(v) else 0.0)
    mid = n // 2
    zero_mode_gap = float(abs(energies[mid] - energies[mid - 1]))
    return {
        "energies": energies,
        "states": states,
        "zak_phase": zak_phase,
        "is_topological": bool(abs(w) > abs(v)),
        "zero_mode_gap": zero_mode_gap,
    }


def solve_landau_zener(delta: float = 1.0, velocity: float = 2.0, steps: int = 6000) -> Dict[str, Any]:
    """Exact 2x2 Magnus sweep vs analytical Landau-Zener formula P_LZ = exp(-pi*Delta^2 / (2*v))."""
    t_max = max(45.0, 40.0 * delta / max(velocity, 0.1))
    times = np.linspace(-t_max, t_max, steps)
    dt = float(times[1] - times[0])
    psi = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    for t in times:
        tm = t + 0.5 * dt
        ez = 0.5 * velocity * tm
        ex = 0.5 * delta
        w = np.hypot(ez, ex)
        if w > 0:
            c_w, s_w = np.cos(w * dt), np.sin(w * dt)
            nz, nx = ez / w, ex / w
            u00 = c_w - 1j * nz * s_w
            u11 = c_w + 1j * nz * s_w
            u01 = -1j * nx * s_w
            psi = np.array([u00 * psi[0] + u01 * psi[1], u01 * psi[0] + u11 * psi[1]])
    p_diab_num = float(abs(psi[0]) ** 2)
    p_diab_exact = float(np.exp(-np.pi * (delta ** 2) / (2.0 * velocity)))
    return {
        "p_diabatic_numerical": p_diab_num,
        "p_diabatic_exact": p_diab_exact,
        "error": abs(p_diab_num - p_diab_exact),
    }


def solve_haldane_chern(M: float = 0.5, t2: float = 0.25, phi: float = 0.5 * np.pi, nk: int = 24) -> Dict[str, Any]:
    """2D Haldane Chern insulator via Fukui-Hatsugai-Suzuki (FHS) plaquette Berry curvature."""
    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, 0.5 * np.sqrt(3.0)])
    b1 = 2.0 * np.pi * np.array([1.0, -1.0 / np.sqrt(3.0)])
    b2 = 2.0 * np.pi * np.array([0.0, 2.0 / np.sqrt(3.0)])
    d1 = np.array([0.0, 1.0 / np.sqrt(3.0)])
    d2 = np.array([-0.5, -0.5 / np.sqrt(3.0)])
    d3 = np.array([0.5, -0.5 / np.sqrt(3.0)])
    deltas = [d1, d2, d3]
    vs = [a1, a2 - a1, -a2]

    vecs = np.zeros((nk, nk, 2), dtype=np.complex128)
    for ix in range(nk):
        for iy in range(nk):
            k = (ix / nk) * b1 + (iy / nk) * b2
            dx = sum(np.cos(np.dot(k, d)) for d in deltas)
            dy = -sum(np.sin(np.dot(k, d)) for d in deltas)
            dz = M - 2.0 * t2 * np.sin(phi) * sum(np.sin(np.dot(k, v)) for v in vs)
            H = np.array([[dz, dx - 1j * dy], [dx + 1j * dy, -dz]], dtype=np.complex128)
            _, evecs = np.linalg.eigh(H)
            vecs[ix, iy] = evecs[:, 0]

    total_flux = 0.0
    for ix in range(nk):
        for iy in range(nk):
            u00 = vecs[ix, iy]
            u10 = vecs[(ix + 1) % nk, iy]
            u11 = vecs[(ix + 1) % nk, (iy + 1) % nk]
            u01 = vecs[ix, (iy + 1) % nk]
            link = np.vdot(u00, u10) * np.vdot(u10, u11) * np.vdot(u11, u01) * np.vdot(u01, u00)
            total_flux += float(np.angle(link))
    chern = total_flux / (2.0 * np.pi)
    crit_m = float(3.0 * np.sqrt(3.0) * abs(t2 * np.sin(phi)))
    return {
        "chern_raw": chern,
        "chern_integer": int(round(chern)),
        "critical_mass": crit_m,
        "is_topological": abs(M) < crit_m,
    }


def solve_floquet_cdt(drive_ratio: float = 2.4048, omega: float = 5.0, J: float = 1.0, steps_per_period: int = 200) -> Dict[str, Any]:
    """Exact 2x2 Floquet propagator U(T, 0) demonstrating Coherent Destruction of Tunneling (CDT)."""
    T = 2.0 * np.pi / omega
    A = drive_ratio * omega
    dt = T / steps_per_period
    U = np.eye(2, dtype=np.complex128)
    for s in range(steps_per_period):
        tm = (s + 0.5) * dt
        ez = 0.5 * A * np.cos(omega * tm)
        ex = -0.5 * J
        w = np.hypot(ez, ex)
        c_w, s_w = np.cos(w * dt), np.sin(w * dt)
        nz, nx = ez / w, ex / w
        step_u = np.array([[c_w - 1j * nz * s_w, -1j * nx * s_w], [-1j * nx * s_w, c_w + 1j * nz * s_w]], dtype=np.complex128)
        U = step_u @ U
    eigs = np.linalg.eigvals(U)
    quasi = np.sort(np.angle(eigs) / (-T))
    j_eff_num = float(abs(quasi[1] - quasi[0]))
    j_eff_bessel = float(abs(J * j0(drive_ratio)))
    return {
        "U_period": U,
        "quasienergies": quasi,
        "J_eff_numerical": j_eff_num,
        "J_eff_bessel": j_eff_bessel,
        "unitarity_error": float(np.linalg.norm(U.conj().T @ U - np.eye(2))),
    }
