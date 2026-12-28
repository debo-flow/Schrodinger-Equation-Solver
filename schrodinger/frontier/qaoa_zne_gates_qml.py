"""Track XIV (Labs 65-68): QAOA Max-Cut & QPE, ZNE/PEC Error Mitigation, MS/Rydberg Gates & QML Barren Plateaus."""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize


def solve_qaoa_maxcut(n_nodes: int = 4, edges: Sequence[Tuple[int, int]] = ((0, 1), (1, 2), (2, 3), (3, 0))) -> Dict[str, Any]:
    """Exact statevector p=1 QAOA Max-Cut solver beating uniform random cut baseline (Lab 65)."""
    n = int(n_nodes)
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int64)
    # Cost diagonal C(z) = sum_{(u,v)} (1 - Z_u Z_v) / 2
    cost_diag = np.zeros(dim, dtype=np.float64)
    for u, v in edges:
        zu = np.where((idx >> int(u)) & 1, -1.0, 1.0)
        zv = np.where((idx >> int(v)) & 1, -1.0, 1.0)
        cost_diag += 0.5 * (1.0 - zu * zv)

    max_cut = float(np.max(cost_diag))
    psi_plus = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)

    def _eval_cut(params: np.ndarray) -> float:
        gamma, beta = float(params[0]), float(params[1])
        psi = psi_plus * np.exp(-1j * gamma * cost_diag)
        cb, sb = math.cos(beta), -1j * math.sin(beta)
        for q in range(n):
            psi = cb * psi + sb * psi[idx ^ (1 << q)]
        return float(np.sum((np.abs(psi) ** 2) * cost_diag))

    res = minimize(lambda p: -_eval_cut(p), x0=np.array([0.6, 0.4]), method="Nelder-Mead")
    best_cut = float(-res.fun)
    return {
        "n_nodes": n,
        "max_cut_exact": max_cut,
        "qaoa_p1_expected_cut": best_cut,
        "approximation_ratio": float(best_cut / max(max_cut, 1e-12)),
        "optimal_params": res.x.tolist(),
    }


def simulate_qpe_shor_order(true_phase: float = 0.3125, n_counting: int = 5) -> Dict[str, Any]:
    """Exact Quantum Phase Estimation (QPE) extracting eigenphase phi in [0, 1) (Lab 65)."""
    m = int(n_counting)
    M = 1 << m
    # Amplitude of outcome k: (1/M) sum_{j=0}^{M-1} exp(2*pi*i * j * (true_phase - k/M))
    js = np.arange(M, dtype=np.float64)
    probs = np.zeros(M, dtype=np.float64)
    for k in range(M):
        amp = np.mean(np.exp(2j * math.pi * js * (float(true_phase) - k / M)))
        probs[k] = float(abs(amp) ** 2)
    best_k = int(np.argmax(probs))
    est_phase = best_k / M
    return {
        "true_phase": float(true_phase),
        "estimated_phase": float(est_phase),
        "peak_probability": float(probs[best_k]),
        "phase_error": abs(float(est_phase) - float(true_phase)),
    }


def simulate_zne_pec_mitigation(ideal_val: float = 1.0, noise_p: float = 0.08, scales: Sequence[float] = (1.0, 3.0, 5.0)) -> Dict[str, Any]:
    """Zero-Noise Extrapolation (Richardson & linear folding) + PEC depolarizing bias reduction (Lab 66)."""
    # Depolarizing decay E(c) = ideal_val * (1 - p)^c
    cs = np.asarray(scales, dtype=np.float64)
    vals = float(ideal_val) * ((1.0 - float(noise_p)) ** cs)
    # Richardson polynomial extrapolation to c = 0
    coeffs = np.polyfit(cs, vals, deg=len(cs) - 1)
    zne_rich = float(np.polyval(coeffs, 0.0))
    # Linear extrapolation from first 2 points (1, 3)
    zne_lin = float(vals[0] + (vals[0] - vals[1]) * (cs[0] / (cs[1] - cs[0])))
    # Exact PEC inverse factor 1 / (1 - p) with sampling overhead gamma = (1 + p) / (1 - p)
    pec_val = float(vals[0] / (1.0 - float(noise_p)))
    pec_overhead = float((1.0 + float(noise_p)) / (1.0 - float(noise_p)))
    return {
        "ideal_value": float(ideal_val),
        "raw_noisy_value": float(vals[0]),
        "zne_linear": zne_lin,
        "zne_richardson": zne_rich,
        "pec_unbiased": pec_val,
        "pec_sampling_overhead": pec_overhead,
        "raw_error": abs(float(vals[0]) - float(ideal_val)),
        "zne_richardson_error": abs(zne_rich - float(ideal_val)),
    }


def simulate_ms_and_rydberg_cz_gates(detuning_err: float = 0.0, blockade_V: float = 20.0, omega: float = 1.0) -> Dict[str, Any]:
    """Molmer-Sorensen trapped-ion XX(pi/2) gate & Rydberg blockade CZ gate phase/fidelity (Lab 67)."""
    # 1. Molmer-Sorensen gate: U_MS = exp(-i (pi/4)*(1 + detuning_err) X_0 X_1) acting on |00> -> Bell state
    theta_ms = 0.25 * math.pi * (1.0 + float(detuning_err))
    # |psi_ms> = cos(theta)|00> - i sin(theta)|11>, target Bell = (|00> - i|11>)/sqrt(2)
    fid_ms = float((math.cos(theta_ms) + math.sin(theta_ms)) ** 2 / 2.0)

    # 2. Rydberg blockade CZ gate: |11> state acquires dynamical phase via blockade-shifted excited state
    # In strong blockade (V >> omega), |11> is prevented from double excitation; exact pi-2pi-pi pulse yields phase pi
    blockade_err = (float(omega) / max(float(blockade_V), 1e-6)) ** 2
    cz_phase_rad = math.pi * (1.0 - 0.5 * blockade_err)
    fid_cz = float(max(0.0, 1.0 - 0.25 * (cz_phase_rad - math.pi) ** 2 - 0.5 * blockade_err))
    return {
        "ms_bell_fidelity": fid_ms,
        "rydberg_cz_phase_rad": float(cz_phase_rad),
        "rydberg_cz_fidelity": fid_cz,
        "blockade_ratio_V_over_Omega": float(blockade_V) / max(float(omega), 1e-6),
    }


def simulate_qml_barren_plateau(qubit_counts: Sequence[int] = (2, 4, 6), depth: int = 4, n_samples: int = 24, seed: int = 42) -> Dict[str, Any]:
    """Hardware-efficient PQC gradient variance Var[d<Z_0>/dtheta_0] demonstrating barren plateaus (Lab 68)."""
    rng = np.random.default_rng(int(seed))
    variances = []
    for n in qubit_counts:
        n_i = int(n)
        dim = 1 << n_i
        idx = np.arange(dim, dtype=np.int64)
        z0 = np.where((idx >> 0) & 1, -1.0, 1.0)
        grads = []

        def _exp_z0(thetas: np.ndarray) -> float:
            psi = np.zeros(dim, dtype=np.complex128)
            psi[0] = 1.0
            for d_i in range(int(depth)):
                for q in range(n_i):
                    th = 0.5 * float(thetas[d_i, q])
                    c, s = math.cos(th), math.sin(th)
                    bit = 1 << q
                    is_one = ((idx & bit) != 0)
                    partner = psi[idx ^ bit]
                    psi = np.where(is_one, c * psi + s * partner, c * psi - s * partner)
                # Entangling CZ ring
                for q in range(n_i - 1):
                    both = (((idx >> q) & 1) & ((idx >> (q + 1)) & 1)) != 0
                    psi = np.where(both, -psi, psi)
            return float(np.sum((np.abs(psi) ** 2) * z0))

        for _ in range(int(n_samples)):
            th = rng.uniform(0.0, 2.0 * math.pi, size=(int(depth), n_i))
            th_p = th.copy(); th_p[0, 0] += 0.5 * math.pi
            th_m = th.copy(); th_m[0, 0] -= 0.5 * math.pi
            # Exact parameter-shift gradient
            grads.append(0.5 * (_exp_z0(th_p) - _exp_z0(th_m)))
        variances.append(float(np.var(grads)))

    return {
        "qubit_counts": [int(n) for n in qubit_counts],
        "grad_variances": variances,
        "shows_decay": bool(variances[-1] < variances[0]),
    }
