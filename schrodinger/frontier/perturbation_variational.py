"""Quartic Anharmonic Perturbation Theory (RS-PT1/PT2) vs. Variational & Rayleigh-Ritz (Lab 27)."""
from __future__ import annotations
import math
from typing import Any, Dict
import numpy as np


def compare_anharmonic_pt_variational(lam: float = 0.50, omega: float = 1.0, n_basis: int = 12, n_ref: int = 36) -> Dict[str, Any]:
    w, l = float(omega), float(lam)
    e0 = 0.5 * w
    e1 = 0.75 / (w ** 2)
    e2 = -21.0 / (8.0 * (w ** 5))
    e_pt1 = e0 + l * e1
    e_pt2 = e0 + l * e1 + (l ** 2) * e2

    roots = np.roots([1.0, 0.0, -(w ** 2), -6.0 * l])
    real_pos = [float(r.real) for r in roots if abs(r.imag) < 1e-10 and r.real > 0]
    alpha_opt = max(real_pos) if real_pos else w
    e_var_opt = 0.25 * alpha_opt + (w ** 2) / (4.0 * alpha_opt) + 0.75 * l / (alpha_opt ** 2)

    def _rayleigh_ritz_fock(m: int) -> np.ndarray:
        # Pad by +4 so matrix elements <i|x^4|j> for i,j < m are exact without edge truncation
        m_pad = m + 4
        a = np.zeros((m_pad, m_pad), dtype=np.float64)
        for k in range(1, m_pad):
            a[k - 1, k] = math.sqrt(k)
        x_mat = (a + a.T) / math.sqrt(2.0 * w)
        x2 = x_mat @ x_mat
        x4 = (x2 @ x2)[:m, :m]
        H = np.diag(w * (np.arange(m, dtype=np.float64) + 0.5)) + l * x4
        return np.linalg.eigvalsh(H)

    e_rr = _rayleigh_ritz_fock(int(n_basis))
    e_exact = _rayleigh_ritz_fock(max(int(n_ref), int(n_basis) + 12))
    return {
        "lambda": l,
        "omega": w,
        "E_unperturbed": float(e0),
        "E_pt1": float(e_pt1),
        "E_pt2": float(e_pt2),
        "alpha_opt": float(alpha_opt),
        "E_variational_opt": float(e_var_opt),
        "E_rayleigh_ritz": float(e_rr[0]),
        "E_exact": float(e_exact[0]),
        "variational_bound_holds": bool(e_var_opt >= e_exact[0] - 1e-12 and e_rr[0] >= e_exact[0] - 1e-12),
    }
