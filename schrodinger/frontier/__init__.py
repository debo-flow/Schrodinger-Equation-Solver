"""Frontier Quantum Physics Engines — Full 100-Lab v8.3.0 Parity (Tracks VI–XXII, Labs 21–100)."""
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
from .chemistry import solve_diatomic_sto3g, solve_h2_cis_ccsd_bfgs
from .krylov import exact_tfim_pbc_jw_ground_energy, solve_tfim_lanczos, simulate_tfim_dqpt
from .perturbation_variational import compare_anharmonic_pt_variational
from .topology_disorder import (
    solve_bloch_bands_1d,
    solve_hofstadter_butterfly,
    solve_peierls_torus_lll,
    solve_anderson_chain_1d,
)
from .qise_qec import simulate_chsh_werner, reconstruct_qubit_mle_qst, simulate_surface_code_d3
from .control_devices import (
    simulate_transmon_drag_grape,
    solve_transmon_cpb,
    solve_kitaev_majorana_chain,
)
from .chaos_path_metrology import (
    solve_quantum_billiard,
    simulate_ising_otoc,
    simulate_feynman_phasors,
    simulate_pimc_harmonic,
    compute_quantum_metrology,
)
from .many_body_frontier import (
    solve_tfim_dmrg,
    solve_aklt_haldane_spt,
    solve_bhz_qsh_ribbon,
    simulate_rydberg_pxp_scars,
)
from .clifford_qldpc import (
    CliffordTableau,
    simulate_clifford_mipt,
    build_bb_qldpc_72_12_6,
    decode_min_sum_bp,
)
from .non_hermitian_heom import (
    simulate_spin_boson_heom,
    solve_hatano_nelson_skin,
    simulate_ep2_encircling,
)
from .nonadiabatic_inverse import simulate_tully_model_1, design_inverse_potential_1d
from .chemistry_fluid3d import (
    simulate_rt_tddft_1d,
    simulate_two_spin_j_coupling,
    evolve_gpe_3d_vortex_ring,
)
from .gauge_bcs_mbl import (
    solve_schwinger_lgt_1d,
    solve_bcs_gap_and_btk,
    solve_mbl_xxz_chain,
    solve_kondo_impurity,
)
from .fqhe_tbg_syk_dtc import (
    solve_fqhe_laughlin,
    solve_twisted_bilayer_graphene,
    solve_syk4_model,
    simulate_discrete_time_crystal,
    compute_quantum_otto_engine,
)
from .bosonic_kitaev_negf_weyl import (
    simulate_gkp_kerr_cat,
    solve_kitaev_honeycomb,
    solve_negf_transport_1d,
    solve_veselago_weyl,
)
from .optics_hoti_mott_nuclear import (
    simulate_hom_and_boson_sampling,
    solve_bbh_quadrupole_hoti,
    solve_bose_hubbard_mott_lobes,
    solve_nuclear_shells_and_neutrinos,
)
from .qaoa_zne_gates_qml import (
    solve_qaoa_maxcut,
    simulate_qpe_shor_order,
    simulate_zne_pec_mitigation,
    simulate_ms_and_rydberg_cz_gates,
    simulate_qml_barren_plateau,
)
from .qft_hawking_skyrmion_fluxonium import (
    solve_phi4_sine_gordon_solitons,
    simulate_analog_hawking_bec,
    simulate_magnetic_skyrmion,
    solve_fluxonium_and_squid,
)
from .qkd_battery_walks_qsvt import (
    simulate_bb84_e91_qkd,
    simulate_dicke_quantum_battery,
    simulate_quantum_walk_1d,
    simulate_qsp_qsvt,
)
from .strong_field_nv_optomech import (
    simulate_attosecond_hhg,
    solve_bcs_bec_feshbach,
    solve_nv_diamond_odmr,
    solve_optomechanics_magnonics,
)
from .mbqc_bio_z2_happy import (
    simulate_mbqc_cluster_zx,
    simulate_quantum_biology_fmo_compass,
    solve_z2_lgt_2d_wilson,
    solve_happy_holography_rt,
)
from .unruh_qcd_spinglass_gbs import (
    compute_unruh_casimir_vacuum,
    solve_su2_qcd_running_alpha,
    simulate_spin_glass_annealing,
    simulate_cv_gaussian_gbs,
)
from .ftqec_darwinism_altermagnet_polariton import (
    simulate_lattice_surgery_msd,
    simulate_quantum_darwinism,
    solve_altermagnet_berry_dipole,
    solve_polariton_dicke_cavity,
)
from .gravity_higgs_axion_inflation import (
    compute_black_hole_page_curve,
    solve_higgs_electroweak_ssb,
    compute_axion_haloscope_primakoff,
    solve_primordial_inflation_cmb,
)
from .shannon_magic_clocks_ftqc import (
    compute_quantum_channel_capacities,
    compute_magic_polytope_mana,
    simulate_optical_clock_squeezing,
    estimate_ftqc_resources,
)

__all__ = [
    "compute_wigner_1d", "evolve_lindblad", "solve_qubit_lindblad", "evolve_dirac_1d",
    "solve_ssh_chain", "solve_landau_zener", "solve_haldane_chern", "solve_floquet_cdt",
    "evolve_gpe_1d", "solve_dft_1d_helium", "solve_jaynes_cummings", "solve_h2_vqe_2qubit",
    "simulate_quantum_circuit", "solve_diatomic_sto3g", "solve_h2_cis_ccsd_bfgs",
    "exact_tfim_pbc_jw_ground_energy", "solve_tfim_lanczos", "simulate_tfim_dqpt",
    "compare_anharmonic_pt_variational", "solve_bloch_bands_1d", "solve_hofstadter_butterfly",
    "solve_peierls_torus_lll", "solve_anderson_chain_1d", "simulate_chsh_werner",
    "reconstruct_qubit_mle_qst", "simulate_surface_code_d3", "simulate_transmon_drag_grape",
    "solve_transmon_cpb", "solve_kitaev_majorana_chain", "solve_quantum_billiard",
    "simulate_ising_otoc", "simulate_feynman_phasors", "simulate_pimc_harmonic",
    "compute_quantum_metrology", "solve_tfim_dmrg", "solve_aklt_haldane_spt",
    "solve_bhz_qsh_ribbon", "simulate_rydberg_pxp_scars", "CliffordTableau",
    "simulate_clifford_mipt", "build_bb_qldpc_72_12_6", "decode_min_sum_bp",
    "simulate_spin_boson_heom", "solve_hatano_nelson_skin", "simulate_ep2_encircling",
    "simulate_tully_model_1", "design_inverse_potential_1d", "simulate_rt_tddft_1d",
    "simulate_two_spin_j_coupling", "evolve_gpe_3d_vortex_ring",
    "solve_schwinger_lgt_1d", "solve_bcs_gap_and_btk", "solve_mbl_xxz_chain", "solve_kondo_impurity",
    "solve_fqhe_laughlin", "solve_twisted_bilayer_graphene", "solve_syk4_model",
    "simulate_discrete_time_crystal", "compute_quantum_otto_engine",
    "simulate_gkp_kerr_cat", "solve_kitaev_honeycomb", "solve_negf_transport_1d", "solve_veselago_weyl",
    "simulate_hom_and_boson_sampling", "solve_bbh_quadrupole_hoti",
    "solve_bose_hubbard_mott_lobes", "solve_nuclear_shells_and_neutrinos",
    "solve_qaoa_maxcut", "simulate_qpe_shor_order", "simulate_zne_pec_mitigation",
    "simulate_ms_and_rydberg_cz_gates", "simulate_qml_barren_plateau",
    "solve_phi4_sine_gordon_solitons", "simulate_analog_hawking_bec",
    "simulate_magnetic_skyrmion", "solve_fluxonium_and_squid",
    "simulate_bb84_e91_qkd", "simulate_dicke_quantum_battery",
    "simulate_quantum_walk_1d", "simulate_qsp_qsvt",
    "simulate_attosecond_hhg", "solve_bcs_bec_feshbach", "solve_nv_diamond_odmr", "solve_optomechanics_magnonics",
    "simulate_mbqc_cluster_zx", "simulate_quantum_biology_fmo_compass", "solve_z2_lgt_2d_wilson", "solve_happy_holography_rt",
    "compute_unruh_casimir_vacuum", "solve_su2_qcd_running_alpha", "simulate_spin_glass_annealing", "simulate_cv_gaussian_gbs",
    "simulate_lattice_surgery_msd", "simulate_quantum_darwinism", "solve_altermagnet_berry_dipole", "solve_polariton_dicke_cavity",
    "compute_black_hole_page_curve", "solve_higgs_electroweak_ssb", "compute_axion_haloscope_primakoff", "solve_primordial_inflation_cmb",
    "compute_quantum_channel_capacities", "compute_magic_polytope_mana", "simulate_optical_clock_squeezing", "estimate_ftqc_resources",
]
