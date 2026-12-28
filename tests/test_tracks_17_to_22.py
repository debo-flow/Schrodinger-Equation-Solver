"""Comprehensive pytest suite for Tracks XVII–XXII (Labs 77–100) Python Frontier Engines."""
import math
import numpy as np
import schrodinger_solver as ss


def test_track_17_hhg_feshbach_nv_and_optomechanics():
    hhg = ss.simulate_attosecond_hhg(E0=0.08, omega_l=0.057, n_grid=128, n_cycles=2.0, steps=600)
    assert hhg["I_p_ha"] > 0.45 and hhg["cutoff_harmonic_order"] > 10.0
    assert 0.5 < hhg["surviving_norm"] <= 1.0001

    bcs = ss.solve_bcs_bec_feshbach(inv_kFa=-1.5, B_gauss=204.0)
    unitary = ss.solve_bcs_bec_feshbach(inv_kFa=0.0, B_gauss=202.1)
    bec = ss.solve_bcs_bec_feshbach(inv_kFa=1.5, B_gauss=200.0)
    assert math.isinf(unitary["feshbach_a_bohr"])
    assert bcs["mu_over_EF"] > unitary["mu_over_EF"] > bec["mu_over_EF"]
    assert bec["mu_over_EF"] < 0.0 and 0.45 < unitary["mu_over_EF"] < 0.70

    nv = ss.solve_nv_diamond_odmr(B_gauss=50.0, theta_deg=0.0, D_ghz=2.87, E_ghz=0.0)
    assert abs(nv["f_minus_ghz"] - (2.87 - 0.140125)) < 1e-3
    assert abs(nv["f_plus_ghz"] - (2.87 + 0.140125)) < 1e-3

    om = ss.solve_optomechanics_magnonics(g_coupling=0.40, detuning=0.0, kappa=0.25, gamma_m=0.01)
    assert om["cooperativity_C"] > 200.0 and om["normal_mode_splitting"] > 0.70 and om["omit_center_transmission"] > 0.90


def test_track_18_mbqc_bio_z2_lgt_and_happy():
    mbqc = ss.simulate_mbqc_cluster_zx(alpha=0.7, beta=1.1)
    assert abs(mbqc["circuit_fidelity"] - 1.0) < 1e-12
    assert mbqc["zx_spider_fusion_error"] < 1e-12

    fmo_coh = ss.simulate_quantum_biology_fmo_compass(dephasing_gamma=0.0, compass_angle_deg=0.0)
    fmo_opt = ss.simulate_quantum_biology_fmo_compass(dephasing_gamma=1.0, compass_angle_deg=90.0)
    assert fmo_opt["fmo_trapping_efficiency"] > fmo_coh["fmo_trapping_efficiency"]
    assert abs(fmo_coh["radical_pair_singlet_yield"] - fmo_opt["radical_pair_singlet_yield"]) > 0.01

    z2_conf = ss.solve_z2_lgt_2d_wilson(g_coupling=2.0)
    z2_dec = ss.solve_z2_lgt_2d_wilson(g_coupling=0.25)
    assert z2_conf["scaling_law"].startswith("Area") and z2_dec["scaling_law"].startswith("Perimeter")
    assert z2_dec["plaquette_expectation"] > z2_conf["plaquette_expectation"]

    h_ok = ss.solve_happy_holography_rt(erased_boundary_qubits=(0, 1))
    h_fail = ss.solve_happy_holography_rt(erased_boundary_qubits=(0, 1, 2))
    assert h_ok["isometry_orthogonality_error"] < 1e-12
    assert abs(h_ok["rt_entropy_2qubits_bits"] - 2.0) < 1e-10
    assert h_ok["bulk_operator_recoverable"] is True and h_fail["bulk_operator_recoverable"] is False


def test_track_19_unruh_qcd_spinglass_and_gbs():
    uv = ss.compute_unruh_casimir_vacuum(accel_ms2=2.47e20, plate_dist_nm=100.0)
    assert 0.95 < uv["unruh_temperature_K"] < 1.05 and uv["casimir_pressure_Pa"] < -10.0

    q_lo = ss.solve_su2_qcd_running_alpha(Q_gev=10.0, beta_su2=2.2)
    q_mz = ss.solve_su2_qcd_running_alpha(Q_gev=91.1876, beta_su2=2.2)
    q_hi = ss.solve_su2_qcd_running_alpha(Q_gev=1000.0, beta_su2=2.2)
    assert q_lo["alpha_s"] > q_mz["alpha_s"] > q_hi["alpha_s"]
    assert 0.45 < q_mz["su2_plaquette_exact"] < 0.55

    sg = ss.simulate_spin_glass_annealing(n_spins=5, T_anneal=45.0, steps=180, seed=42)
    assert sg["min_spectral_gap"] > 0.0 and sg["annealing_success_prob"] > 0.5

    gbs = ss.simulate_cv_gaussian_gbs(r_sqz=1.0)
    assert gbs["is_epr_entangled"] is True and gbs["duan_epr_value"] < 0.30
    assert gbs["entanglement_entropy_bits"] > 1.5 and gbs["gbs_p11_prob"] > 0.1


def test_track_20_msd_darwinism_altermagnet_and_polariton():
    msd = ss.simulate_lattice_surgery_msd(p_in=0.01, rounds=2, code_distance=5)
    assert msd["p_out"] < 1e-10 and msd["suppression_factor"] > 1e8

    darw = ss.simulate_quantum_darwinism(n_env=8, coupling_angle=0.5 * math.pi)
    assert darw["has_classical_plateau"] is True and abs(darw["plateau_at_quarter"] - 1.0) < 1e-10

    alt = ss.solve_altermagnet_berry_dipole(t=1.0, t_J=0.4, tilt_v=0.25, mass_m=0.2)
    assert abs(alt["net_magnetization_symmetry_sum"]) < 1e-12
    assert abs(alt["max_spin_splitting"] - 1.6) < 1e-10 and abs(alt["berry_curvature_dipole_x"]) > 1e-4

    pol_sup = ss.solve_polariton_dicke_cavity(omega_c=1.0, omega_a=1.0, g_rabi=0.2, g_dicke=0.7)
    pol_nor = ss.solve_polariton_dicke_cavity(omega_c=1.0, omega_a=1.0, g_rabi=0.2, g_dicke=0.3)
    assert abs(pol_sup["rabi_splitting"] - 0.4) < 1e-12
    assert abs(pol_sup["hopfield_photon_weight"] + pol_sup["hopfield_exciton_weight"] - 1.0) < 1e-12
    assert pol_sup["dicke_phase"] == "Superradiant" and pol_sup["dicke_photon_order"] > 0.1
    assert pol_nor["dicke_phase"] == "Normal" and pol_nor["dicke_photon_order"] == 0.0


def test_track_21_page_curve_higgs_axion_and_inflation():
    pg = ss.compute_black_hole_page_curve(S_bh0=100.0)
    assert abs(pg["page_time_fraction"] - 0.5) < 1e-12
    assert abs(pg["peak_entropy"] - 50.0) < 1e-12 and abs(pg["final_radiation_entropy"]) < 1e-12

    ew = ss.solve_higgs_electroweak_ssb()
    assert abs(ew["rho_tree_level"] - 1.0) < 1e-12
    assert 79.0 < ew["M_W_gev"] < 82.0 and 90.0 < ew["M_Z_gev"] < 92.5 and 0.21 < ew["sin2_theta_W"] < 0.24

    ax = ss.compute_axion_haloscope_primakoff(m_a_uev=10.0, B_tesla=8.0)
    assert abs(ax["cavity_freq_ghz"] - 2.417989) < 1e-4 and ax["signal_power_watts"] > 1e-24

    star = ss.solve_primordial_inflation_cmb("starobinsky", N_efolds=55.0)
    quad = ss.solve_primordial_inflation_cmb("quadratic", N_efolds=55.0)
    assert star["consistent_with_planck_bicep"] is True and star["tensor_to_scalar_r"] < 0.005
    assert quad["consistent_with_planck_bicep"] is False and quad["tensor_to_scalar_r"] > 0.10


def test_track_22_shannon_magic_clocks_and_ftqc():
    sh = ss.compute_quantum_channel_capacities(p=0.15)
    assert abs(sh["erasure_quantum_Q"] - 0.70) < 1e-12 and abs(sh["erasure_entanglement_assisted_Cea"] - 1.70) < 1e-12
    assert sh["depolarizing_hashing_Q"] > 0.30 and sh["amplitude_damping_Q"] > 0.50

    m0 = ss.compute_magic_polytope_mana("0")
    mT = ss.compute_magic_polytope_mana("T")
    assert m0["is_qubit_magic"] is False and m0["qutrit_mana_bits"] < 1e-12
    assert mT["is_qubit_magic"] is True and abs(mT["qubit_bloch_l1"] - math.sqrt(2.0)) < 1e-12
    assert abs(mT["qutrit_mana_bits"] - math.log2(5.0 / 3.0)) < 1e-10

    clk = ss.simulate_optical_clock_squeezing(N_atoms=20, chi_t=0.08)
    assert clk["beats_sql"] is True and clk["wineland_xi_R2"] < 0.45 and clk["squeezing_gain_db"] > 3.5

    r_lo = ss.estimate_ftqc_resources(logical_qubits=100, t_count=10 ** 7, p_phys=1e-3)
    r_hi = ss.estimate_ftqc_resources(logical_qubits=100, t_count=10 ** 10, p_phys=1e-3)
    assert r_lo["code_distance_d"] >= 15 and r_hi["code_distance_d"] >= r_lo["code_distance_d"]
    assert r_lo["total_physical_qubits"] > 50_000 and r_lo["runtime_seconds"] > 0.0
