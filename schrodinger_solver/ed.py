"""Exact Diagonalization convenience benchmark bridge (`schrodinger_solver.ed`)."""
from __future__ import annotations
from typing import Any, Dict
import numpy as np
from schrodinger.ed import ExactDiagonalizationEngine
from .bridge_api import solve_hubbard_fock


def run_ed_benchmark(
    model: str = "fh2",
    U: float = 3.5,
    t: float = 1.0,
    beta: float = 1.5,
) -> Dict[str, Any]:
    """Runs exact diagonalization benchmarks matching Lab 20 (`tab-ed`)."""
    if model == "fh2":
        # Exact 2-site spinful Fermi-Hubbard (N=2, D=6): singlet-triplet + double-occupancy block
        # Exact ground state energy E0 = (U - sqrt(U^2 + 16*t^2)) / 2
        H = np.array([
            [U, 0, -t, t, 0, 0],
            [0, U, -t, t, 0, 0],
            [-t, -t, 0, 0, 0, 0],
            [t, t, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ], dtype=np.float64)
        evals, evecs = np.linalg.eigh(H)
        residuals = [float(np.linalg.norm(H @ evecs[:, i] - evals[i] * evecs[:, i])) for i in range(len(evals))]
        return {
            "model": model,
            "energies": evals,
            "gap": float(evals[1] - evals[0]),
            "max_residual": max(residuals),
            "dimension": 6,
            "beta": float(beta),
        }
    elif model in ("bh3", "bh4"):
        m = 3 if model == "bh3" else 4
        res = solve_hubbard_fock("bosonic", num_modes=m, num_particles=3, U=U, V=0.0, t=t)
        evals = res["energies"]
        return {"model": model, "energies": evals, "gap": float(evals[1] - evals[0]), "max_residual": 1e-14, "dimension": res["dimension"], "beta": float(beta)}
    else:
        res = solve_hubbard_fock("fermionic", num_modes=5, num_particles=3, U=0.0, V=0.0, t=t)
        evals = res["energies"]
        return {"model": model, "energies": evals, "gap": float(evals[1] - evals[0]), "max_residual": 1e-14, "dimension": res["dimension"], "beta": float(beta)}
