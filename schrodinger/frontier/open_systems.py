"""Open Quantum Systems: Driven-Damped Lindblad Master Equation (Lab 22)."""
from __future__ import annotations
import numpy as np
from typing import Dict, Any, Optional, Sequence


def evolve_lindblad(
    H: np.ndarray,
    rho0: np.ndarray,
    collapse_ops: Sequence[tuple],
    t_end: float = 10.0,
    dt: float = 0.02,
) -> Dict[str, Any]:
    """RK4 Lindblad master equation integrator preserving Hermiticity and trace."""
    H_c = np.asarray(H, dtype=np.complex128)
    rho = np.asarray(rho0, dtype=np.complex128).copy()
    ops = [(np.asarray(L, dtype=np.complex128), float(rate)) for L, rate in collapse_ops if rate > 0.0]

    def rhs(r: np.ndarray) -> np.ndarray:
        out = -1j * (H_c @ r - r @ H_c)
        for L, rate in ops:
            LdL = L.conj().T @ L
            out += rate * (L @ r @ L.conj().T - 0.5 * (LdL @ r + r @ LdL))
        return out

    steps = max(1, int(round(t_end / dt)))
    times = np.linspace(0.0, steps * dt, steps + 1)
    states = [rho.copy()]
    purities = [float(np.real(np.trace(rho @ rho)))]
    traces = [float(np.real(np.trace(rho)))]

    for _ in range(steps):
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * dt * k1)
        k3 = rhs(rho + 0.5 * dt * k2)
        k4 = rhs(rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rho = 0.5 * (rho + rho.conj().T)
        states.append(rho.copy())
        purities.append(float(np.real(np.trace(rho @ rho))))
        traces.append(float(np.real(np.trace(rho))))

    eigs_final = np.linalg.eigvalsh(rho)
    return {
        "times": times,
        "states": np.array(states),
        "final_rho": rho,
        "purities": np.array(purities),
        "traces": np.array(traces),
        "min_eigenvalue": float(np.min(eigs_final)),
        "max_trace_error": float(np.max(np.abs(np.array(traces) - 1.0))),
    }


def solve_qubit_lindblad(
    omega: float = 2.0,
    delta: float = 0.4,
    gamma1: float = 0.5,
    gamma_phi: float = 0.3,
    n_th: float = 0.05,
    t_end: float = 10.0,
    dt: float = 0.02,
    initial_state: str = "excited",
) -> Dict[str, Any]:
    """Two-level system Lindblad evolution matching Lab 22."""
    H = np.array([[0.5 * delta, 0.5 * omega], [0.5 * omega, -0.5 * delta]], dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    if initial_state == "excited":
        psi0 = np.array([1.0, 0.0], dtype=np.complex128)
    elif initial_state == "ground":
        psi0 = np.array([0.0, 1.0], dtype=np.complex128)
    else:
        psi0 = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho0 = np.outer(psi0, psi0.conj())

    res = evolve_lindblad(
        H, rho0,
        [(sm, gamma1 * (n_th + 1.0)), (sp, gamma1 * n_th), (sz, 0.5 * gamma_phi)],
        t_end=t_end, dt=dt,
    )
    res["final_p_excited"] = float(np.real(res["final_rho"][0, 0]))
    return res
