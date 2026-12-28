"""Frontier Quantum Physics Engines matching Schrödinger Equation Solver v8.3.0."""
from .phase_space import compute_wigner_1d
from .open_systems import evolve_lindblad, solve_qubit_lindblad
from .relativistic import evolve_dirac_1d
from .condensed import solve_ssh_chain, solve_landau_zener, solve_haldane_chern, solve_floquet_cdt
from .quantum_matter import (
    evolve_gpe_1d,
    solve_dft_1d_helium,
    solve_jaynes_cummings,
    solve_h2_vqe_2qubit,
    simulate_quantum_circuit,
)

__all__ = [
    "compute_wigner_1d",
    "evolve_lindblad",
    "solve_qubit_lindblad",
    "evolve_dirac_1d",
    "solve_ssh_chain",
    "solve_landau_zener",
    "solve_haldane_chern",
    "solve_floquet_cdt",
    "evolve_gpe_1d",
    "solve_dft_1d_helium",
    "solve_jaynes_cummings",
    "solve_h2_vqe_2qubit",
    "simulate_quantum_circuit",
]
