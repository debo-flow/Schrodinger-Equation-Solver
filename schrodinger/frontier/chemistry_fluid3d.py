"""1D Helium RT-TDDFT, 2-Spin J-Coupling LISA Coherence & 3D GPE Vortex Ring SSFM (Labs 48 & 49)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np
from .quantum_matter import solve_dft_1d_helium


def simulate_rt_tddft_1d(Z: float = 2.0, softening: float = 1.0, kick: float = 0.01, n_points: int = 101, steps: int = 160, dt: float = 0.05) -> Dict[str, Any]:
    gs = solve_dft_1d_helium(Z=Z, softening=softening, xc="exx", n_points=int(n_points))
    x = gs["x"]
    dx = float(x[1] - x[0])
    v_ext = -float(Z) / np.sqrt(x ** 2 + float(softening) ** 2)
    v_ee = 1.0 / np.sqrt((x[:, None] - x[None, :]) ** 2 + float(softening) ** 2)
    phi = np.sqrt(np.maximum(gs["density"] * 0.5, 0.0)).astype(np.complex128) * np.exp(1j * float(kick) * x)
    k = 2.0 * np.pi * np.fft.fftfreq(len(x), d=dx)
    kin_phase = np.exp(-0.5j * (k ** 2) * float(dt))
    dipoles = np.zeros(int(steps) + 1, dtype=np.float64)
    dipoles[0] = float(np.sum(2.0 * (np.abs(phi) ** 2) * x) * dx)
    for s in range(1, int(steps) + 1):
        v_ks = v_ext + 0.5 * (v_ee @ (2.0 * (np.abs(phi) ** 2))) * dx
        pot_half = np.exp(-0.5j * v_ks * float(dt))
        phi = np.fft.ifft(np.fft.fft(phi * pot_half) * kin_phase) * pot_half
        dipoles[s] = float(np.sum(2.0 * (np.abs(phi) ** 2) * x) * dx)
    times = np.arange(int(steps) + 1, dtype=np.float64) * float(dt)
    spec = np.fft.rfft((dipoles - dipoles[0]) * np.exp(-0.08 * times))
    freqs = 2.0 * np.pi * np.fft.rfftfreq(len(times), d=float(dt))
    cs = np.maximum(0.0, -freqs * spec.imag / max(float(kick), 1e-12))
    return {"times": times, "dipole": dipoles, "frequencies": freqs, "absorption_spectrum": cs, "peak_frequency": float(freqs[int(np.argmax(cs))]) if len(freqs) > 1 else 0.0, "final_orbital_norm": float(np.sum(np.abs(phi) ** 2) * dx)}


def simulate_two_spin_j_coupling(Jt: float = 0.25) -> Dict[str, Any]:
    I2 = np.eye(2, dtype=np.complex128)
    ix = 0.5 * np.array([[0, 1], [1, 0]], dtype=np.complex128)
    iy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    iz = 0.5 * np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I1x, I1y, I1z, I2z = np.kron(ix, I2), np.kron(iy, I2), np.kron(iz, I2), np.kron(I2, iz)
    evals, evecs = np.linalg.eigh(2.0 * math.pi * (I1z @ I2z))
    U = (evecs * np.exp(-1j * evals * float(Jt))) @ evecs.conj().T
    op_t = U @ I1x @ U.conj().T
    anti = 2.0 * (I1y @ I2z)
    return {
        "Jt": float(Jt),
        "in_phase_coeff": float(np.real(np.trace(op_t @ I1x)) / np.real(np.trace(I1x @ I1x))),
        "antiphase_coeff": float(np.real(np.trace(op_t @ anti)) / np.real(np.trace(anti @ anti))),
        "exact_in_phase": float(math.cos(math.pi * float(Jt))),
        "exact_antiphase": float(math.sin(math.pi * float(Jt))),
    }


def evolve_gpe_3d_vortex_ring(grid_n: int = 16, g: float = 8.0, ring_radius: float = 1.6, dt: float = 0.01, steps: int = 20) -> Dict[str, Any]:
    G = int(grid_n)
    coords = np.linspace(-5.0, 5.0, G, endpoint=False)
    dx = float(coords[1] - coords[0])
    dV = dx ** 3
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    V_trap = 0.5 * (X ** 2 + Y ** 2 + Z ** 2)
    rho = np.sqrt(X ** 2 + Y ** 2)
    rdist = np.sqrt((rho - float(ring_radius)) ** 2 + Z ** 2)
    psi = (np.exp(-0.22 * (X ** 2 + Y ** 2 + Z ** 2)) * (rdist / np.sqrt(rdist ** 2 + 0.65 ** 2)) * np.exp(1j * np.arctan2(Z, rho - float(ring_radius)))).astype(np.complex128)
    psi /= math.sqrt(float(np.sum(np.abs(psi) ** 2) * dV))
    k1 = 2.0 * np.pi * np.fft.fftfreq(G, d=dx)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    kin_phase = np.exp(-0.5j * (KX ** 2 + KY ** 2 + KZ ** 2) * float(dt))
    for _ in range(int(steps)):
        pot_half = np.exp(-0.5j * (V_trap + float(g) * (np.abs(psi) ** 2)) * float(dt))
        psi = np.fft.ifftn(np.fft.fftn(psi * pot_half) * kin_phase) * pot_half
    dens = np.abs(psi) ** 2
    norm_final = float(np.sum(dens) * dV)
    mid = G // 2
    return {"grid_n": G, "voxels": G ** 3, "norm": norm_final, "norm_error": abs(norm_final - 1.0), "xy_slice": dens[:, :, mid], "xz_slice": dens[:, mid, :]}
