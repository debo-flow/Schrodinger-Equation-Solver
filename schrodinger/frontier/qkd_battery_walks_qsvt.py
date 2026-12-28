"""Track XVI (Labs 73-76): BB84/E91 QKD, Dicke Quantum Batteries, 1D Quantum Walks & QSP/QSVT."""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence
import numpy as np


def simulate_bb84_e91_qkd(n_bits: int = 2000, eve_fraction: float = 0.0, channel_noise: float = 0.0, seed: int = 42) -> Dict[str, Any]:
    """BB84 quantum key distribution with intercept-resend eavesdropper Eve & E91 CHSH security bound (Lab 73)."""
    rng = np.random.default_rng(int(seed))
    N = int(n_bits)
    alice_bits = rng.integers(0, 2, size=N)
    alice_bases = rng.integers(0, 2, size=N)
    bob_bases = rng.integers(0, 2, size=N)

    transmitted_bits = alice_bits.copy()
    transmitted_bases = alice_bases.copy()
    # Intercept-resend Eve: measures in random basis; if basis mismatches Alice, randomizes state
    eve_mask = rng.random(N) < float(eve_fraction)
    eve_bases = rng.integers(0, 2, size=N)
    eve_mismatch = eve_mask & (eve_bases != alice_bases)
    transmitted_bits[eve_mismatch] = rng.integers(0, 2, size=int(np.sum(eve_mismatch)))
    transmitted_bases[eve_mask] = eve_bases[eve_mask]

    # Bob measurement
    bob_bits = transmitted_bits.copy()
    bob_mismatch = (bob_bases != transmitted_bases)
    bob_bits[bob_mismatch] = rng.integers(0, 2, size=int(np.sum(bob_mismatch)))
    if float(channel_noise) > 0.0:
        flips = rng.random(N) < float(channel_noise)
        bob_bits[flips] ^= 1

    sifted_mask = (alice_bases == bob_bases)
    sifted_len = int(np.sum(sifted_mask))
    qber = float(np.mean(alice_bits[sifted_mask] != bob_bits[sifted_mask])) if sifted_len > 0 else 0.0
    # E91 CHSH visibility degrades linearly with eavesdropping/depolarization
    e91_S = float(2.0 * math.sqrt(2.0) * max(0.0, 1.0 - 2.0 * qber))
    return {
        "n_bits": N,
        "sifted_length": sifted_len,
        "qber": qber,
        "eavesdropper_detected": bool(qber > 0.11),
        "e91_chsh_S": e91_S,
    }


def simulate_dicke_quantum_battery(N_cells: int = 8, g: float = 1.0, omega: float = 1.0) -> Dict[str, Any]:
    """Collective Dicke spin-cavity quantum battery comparing charging power vs N parallel cells (Lab 74)."""
    # Collective spin J = N/2 (dimension N+1) coupled to resonant cavity mode (n_photons = N initially)
    # In exact resonant Tavis-Cummings subspace, collective Rabi frequency scales as Omega_coll ~ g * sqrt(N)
    N = int(N_cells)
    # Build exact resonant Dicke excitation-conserving block: |m_exc = 0..N> (cavity has N-m photons, spins have m excitations)
    dim = N + 1
    H = np.zeros((dim, dim), dtype=np.float64)
    J = 0.5 * N
    for m in range(N):
        # Transition |m> (spin m_z = m - J, photon n = N - m) <-> |m+1> (m_z = m+1-J, n = N-m-1)
        m_z = m - J
        j_plus = math.sqrt(max(0.0, J * (J + 1.0) - m_z * (m_z + 1.0)))
        n_phot = N - m
        # Collective Tavis-Cummings coupling g * J_+ * a gives sqrt(N) collective charging speedup over N parallel cells
        H[m, m + 1] = H[m + 1, m] = float(g) * j_plus * math.sqrt(n_phot)

    evals, evecs = np.linalg.eigh(H)
    c0 = evecs[0, :]
    exc_vals = np.arange(dim, dtype=np.float64)
    # Scan time to find first peak charging energy and maximum charging power P_coll = E_max / t_peak
    t_single = 0.5 * math.pi / float(g)  # Exact 1-cell Rabi inversion time pi / (2 g)
    ts = np.linspace(0.005, 1.2 * t_single, 300)
    energies = np.array([float(np.dot(np.abs(evecs @ (c0 * np.exp(-1j * evals * t))) ** 2, exc_vals)) * float(omega) for t in ts])
    idx_pk = int(np.argmax(energies))
    t_peak = float(ts[idx_pk])
    e_peak = float(energies[idx_pk])
    p_collective = e_peak / t_peak
    p_parallel = (N * float(omega)) / t_single
    return {
        "N_cells": N,
        "e_peak_collective": e_peak,
        "t_peak_collective": t_peak,
        "power_collective": p_collective,
        "power_parallel": p_parallel,
        "quantum_charging_advantage": float(p_collective / p_parallel),
    }


def simulate_quantum_walk_1d(steps: int = 40) -> Dict[str, Any]:
    """1D Discrete-Time Hadamard Quantum Walk demonstrating ballistic sigma(t) ~ t vs classical sqrt(t) (Lab 75)."""
    T = int(steps)
    L = 2 * T + 1
    center = T
    # Symmetric initial coin state (|0> + i|1>) / sqrt(2) gives symmetric ballistic distribution
    psi = np.zeros((2, L), dtype=np.complex128)
    psi[0, center] = 1.0 / math.sqrt(2.0)
    psi[1, center] = 1j / math.sqrt(2.0)
    inv_s2 = 1.0 / math.sqrt(2.0)

    xs = np.arange(L, dtype=np.float64) - center
    stds = [0.0]
    for _ in range(T):
        # Hadamard coin
        c0 = inv_s2 * (psi[0] + psi[1])
        c1 = inv_s2 * (psi[0] - psi[1])
        # Conditional shift: coin 0 shifts left (-1), coin 1 shifts right (+1)
        nxt = np.zeros_like(psi)
        nxt[0, :-1] = c0[1:]
        nxt[1, 1:] = c1[:-1]
        psi = nxt
        p = np.abs(psi[0]) ** 2 + np.abs(psi[1]) ** 2
        mean_x = float(np.sum(xs * p))
        stds.append(math.sqrt(max(0.0, float(np.sum(((xs - mean_x) ** 2) * p)))))

    probs_final = np.abs(psi[0]) ** 2 + np.abs(psi[1]) ** 2
    return {
        "steps": T,
        "positions": xs,
        "probabilities": probs_final,
        "norm": float(np.sum(probs_final)),
        "quantum_std_final": float(stds[-1]),
        "classical_std_final": float(math.sqrt(T)),
        "ballistic_ratio": float(stds[-1] / math.sqrt(max(T, 1))),
    }


def simulate_qsp_qsvt(degree: int = 4, n_points: int = 41) -> Dict[str, Any]:
    """Quantum Signal Processing (QSP) SU(2) polynomial Chebyshev T_d(x) & QSVT verification (Lab 76)."""
    # Exact QSP theorem: with all signal phases phi_k = 0 and W(x) = [[x, i*sqrt(1-x^2)], [i*sqrt(1-x^2), x]],
    # W(x)^d has top-left matrix element P(x) = T_d(x) (exact d-th Chebyshev polynomial of the first kind)!
    d = int(degree)
    xs = np.linspace(-1.0, 1.0, int(n_points))
    p_qsp = np.zeros_like(xs)
    t_exact = np.cos(d * np.arccos(np.clip(xs, -1.0, 1.0)))

    for idx, x in enumerate(xs):
        s = math.sqrt(max(0.0, 1.0 - float(x) ** 2))
        W = np.array([[float(x), 1j * s], [1j * s, float(x)]], dtype=np.complex128)
        U = np.linalg.matrix_power(W, d)
        p_qsp[idx] = float(np.real(U[0, 0]))

    max_err = float(np.max(np.abs(p_qsp - t_exact)))
    return {
        "degree": d,
        "x_grid": xs,
        "P_qsp": p_qsp,
        "T_chebyshev_exact": t_exact,
        "max_polynomial_error": max_err,
    }
