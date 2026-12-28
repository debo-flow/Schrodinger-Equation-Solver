"""
Public convenience package for Schrödinger Equation Solver (v8.3.0).
Re-exports all engines from `schrodinger` plus the functional bridge API used by
the v8.3.0 web workbench (`index.html`).
"""

from schrodinger import *  # noqa: F401, F403
from schrodinger import __version__, __release_status__
from .bridge_api import (
    solve_tise_1d,
    rectangular_barrier_scattering,
    gaussian_wavepacket,
    evolve_tdse_1d,
    solve_2d_analytic_state,
    canonical_ensemble_observables,
    solve_periodic_spectral_1d,
    solve_fem_1d,
    solve_amr_1d,
    evolve_open_boundary_1d,
    solve_radial_fem,
    spin_measurement_demo,
    solve_zeeman_hamiltonian,
    hydrogen_state_report,
    hydrogen_fine_structure_shell,
    solve_partial_wave_scattering,
    solve_two_particle_1d,
    composite_mps_diagnostics,
    solve_hubbard_fock,
    build_fock_preset_state,
)
