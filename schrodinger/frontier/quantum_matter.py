"""Nonlinear GPE BEC, 1D Kohn-Sham DFT, Cavity QED, 2-Qubit H2 VQE & Circuits (Labs 28, 31-33, 36)."""
from __future__ import annotations
import numpy as np
from typing import Dict, Any, Sequence


def evolve_gpe_1d(g: float = -2.0, n_points: int = 256, dt: float = 0.005, steps: int = 200) -> Dict[str, Any]:
    """1D Gross-Pitaevskii Split-Step Fourier propagator (bright/dark solitons)."""
    x = np.linspace(-12.0, 12.0, n_points, endpoint=False)
    dx = float(x[1] - x[0])
    k = 2.0 * np.pi * np.fft.fftfreq(n_points, d=dx)
    V = 0.05 * x ** 2 if g >= 0 else np.zeros_like(x)
    psi = (1.0 / np.cosh(x)) if g < 0 else np.exp(-0.25 * x ** 2) * np.tanh(x)
    psi = psi.astype(np.complex128)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx)

    kin_phase = np.exp(-0.5j * (k ** 2) * dt)
    for _ in range(steps):
        psi *= np.exp(-0.5j * (V + g * np.abs(psi) ** 2) * dt)
        psi = np.fft.ifft(np.fft.fft(psi) * kin_phase)
        psi *= np.exp(-0.5j * (V + g * np.abs(psi) ** 2) * dt)
    norm = float(np.sum(np.abs(psi) ** 2) * dx)
    return {"x": x, "psi": psi, "density": np.abs(psi) ** 2, "norm": norm}


def solve_dft_1d_helium(Z: float = 2.0, softening: float = 1.0, xc: str = "exx", n_points: int = 161, max_iter: int = 60, mix: float = 0.5) -> Dict[str, Any]:
    """Self-consistent 1D soft-core Helium Kohn-Sham DFT solver (Lab 31)."""
    x = np.linspace(-8.0, 8.0, n_points)
    dx = float(x[1] - x[0])
    v_ext = -Z / np.sqrt(x ** 2 + softening ** 2)
    diff = x[:, None] - x[None, :]
    v_ee = 1.0 / np.sqrt(diff ** 2 + softening ** 2)

    main = np.full(n_points, 1.0 / (dx ** 2))
    off = np.full(n_points - 1, -0.5 / (dx ** 2))
    T_mat = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)

    n_dens = 2.0 * np.exp(-x ** 2) / np.sqrt(np.pi)
    n_dens *= 2.0 / (np.sum(n_dens) * dx)
    eps_1s = 0.0
    e_tot = 0.0
    for it in range(1, max_iter + 1):
        v_H = (v_ee @ n_dens) * dx
        if xc == "exx":
            v_xc = -0.5 * v_H
        elif xc == "hartree":
            v_xc = np.zeros_like(v_H)
        else:
            v_xc = -0.5 * (n_dens ** (1.0 / 3.0))
        H = T_mat + np.diag(v_ext + v_H + v_xc)
        evals, evecs = np.linalg.eigh(H)
        eps_1s = float(evals[0])
        phi0 = evecs[:, 0] / np.sqrt(np.sum(evecs[:, 0] ** 2) * dx)
        n_new = 2.0 * (phi0 ** 2)
        err = float(np.sum(np.abs(n_new - n_dens)) * dx)
        n_dens = (1.0 - mix) * n_dens + mix * n_new
        e_H = 0.5 * float(np.sum(n_dens * v_H) * dx)
        e_xc = -0.5 * e_H if xc == "exx" else (0.0 if xc == "hartree" else -0.375 * float(np.sum(n_dens ** (4.0 / 3.0)) * dx))
        e_tot = 2.0 * eps_1s - e_H + (e_xc - float(np.sum(n_dens * v_xc) * dx))
        if err < 1e-7:
            break
    return {
        "x": x,
        "density": n_dens,
        "eps_1s": eps_1s,
        "total_energy": float(e_tot),
        "iterations": it,
        "electron_count": float(np.sum(n_dens) * dx),
    }


def solve_jaynes_cummings(n_bar: float = 16.0, lam: float = 1.0, delta: float = 0.0, n_max: int = 55) -> Dict[str, Any]:
    """Exact 2x2 block Jaynes-Cummings collapse & revival dynamics (Lab 33)."""
    from scipy.special import gammaln
    ns = np.arange(n_max)
    log_p = -n_bar + ns * np.log(max(n_bar, 1e-12)) - gammaln(ns + 1.0)
    pn = np.exp(log_p)
    pn /= np.sum(pn)
    t_rev = float(2.0 * np.pi * np.sqrt(max(n_bar, 0.25)) / lam)
    times = np.linspace(0.0, 1.2 * t_rev, 300)
    rabi = np.sqrt(delta ** 2 + 4.0 * (lam ** 2) * (ns + 1.0))
    inversion = np.array([
        float(np.sum(pn * ((delta ** 2 + 4.0 * (lam ** 2) * (ns + 1.0) * np.cos(rabi * t)) / (rabi ** 2))))
        for t in times
    ])
    return {"times": times, "inversion": inversion, "t_revival": t_rev, "photon_probs": pn}


def solve_h2_vqe_2qubit(theta: float = -0.22, noise_p: float = 0.0) -> Dict[str, Any]:
    """2-Qubit Bravyi-Kitaev H2 (R = 1.40 a0, STO-3G) UCCSD-1 VQE + depolarizing noise (Lab 32)."""
    g0, g1, g2, g3, g4 = -0.327608, 0.171201, -0.222796, 0.168623, 0.120546
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    H = (
        g0 * np.kron(I2, I2)
        + g1 * np.kron(Z, I2)
        + g2 * np.kron(I2, Z)
        + g3 * np.kron(Z, Z)
        + g4 * (np.kron(X, X) + np.kron(Y, Y))
    )
    exact_e = float(np.min(np.linalg.eigvalsh(H)))
    psi = np.array([0.0, np.cos(theta / 2.0), np.sin(theta / 2.0), 0.0], dtype=np.complex128)
    rho = np.outer(psi, psi.conj())
    rho_noisy = (1.0 - noise_p) * rho + noise_p * 0.25 * np.eye(4, dtype=np.complex128)
    e_vqe = float(np.real(np.trace(rho_noisy @ H)))
    # Exact ground eigenstate in the {|01>, |10>} parity-conserving UCCSD-1 subspace
    H_sub = np.real(H[np.ix_([1, 2], [1, 2])])
    sub_vals, sub_vecs = np.linalg.eigh(H_sub)
    v0 = sub_vecs[:, 0]
    theta_opt = float(2.0 * np.arctan2(v0[1], v0[0]))
    e_opt = float(sub_vals[0])
    return {
        "energy": e_vqe,
        "exact_fci_energy": exact_e,
        "optimal_theta": theta_opt,
        "optimal_energy": e_opt,
        "error_mha": abs(e_vqe - exact_e) * 1000.0,
    }


def simulate_quantum_circuit(num_qubits: int = 3, gates: Sequence[tuple] = ()) -> Dict[str, Any]:
    """Statevector quantum circuit simulator (Lab 36)."""
    dim = 1 << num_qubits
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0
    G1 = {
        "H": np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
        "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
        "T": np.array([[1, 0], [0, np.exp(0.25j * np.pi)]], dtype=np.complex128),
    }
    for gate in gates:
        name = gate[0].upper()
        if name in G1:
            q = int(gate[1])
            U = G1[name]
            psi_t = psi.reshape([2] * num_qubits)
            psi_t = np.tensordot(U, psi_t, axes=([1], [q]))
            psi_t = np.moveaxis(psi_t, 0, q)
            psi = psi_t.reshape(dim)
        elif name in ("CNOT", "CX", "CZ"):
            ctrl, tgt = int(gate[1]), int(gate[2])
            new_psi = psi.copy()
            c_mask = 1 << (num_qubits - 1 - ctrl)
            t_mask = 1 << (num_qubits - 1 - tgt)
            for idx in range(dim):
                if idx & c_mask:
                    if name == "CZ":
                        if idx & t_mask:
                            new_psi[idx] = -psi[idx]
                    else:
                        new_psi[idx ^ t_mask] = psi[idx]
            psi = new_psi
    return {"statevector": psi, "probabilities": np.abs(psi) ** 2, "norm": float(np.linalg.norm(psi))}
