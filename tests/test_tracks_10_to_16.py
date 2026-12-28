"""Comprehensive pytest suite for Tracks X–XVI (Labs 50–76) Python Frontier Engines."""
import math
import numpy as np
import schrodinger_solver as ss


def test_track_10_schwinger_bcs_and_mbl_kondo():
    # Lab 50: Schwinger LGT pair creation
    lgt = ss.solve_schwinger_lgt_1d(n_sites=6, mass=0.4, g=1.0, e_bg=1.5, steps=40)
    assert lgt["hilbert_dim"] == 20 and lgt["gauss_law_exact"] is True
    assert lgt["max_pairs_created"] > 0.2

    # Lab 51: BCS gap, BTK Andreev conductance doubling (Z=0 -> 2.0), BdG kink zero mode
    bcs = ss.solve_bcs_gap_and_btk(U=2.2, t_reduced=0.2, barrier_Z=0.0)
    assert bcs["delta_0"] > 0.1 and 3.0 < bcs["bcs_ratio_2delta_tc"] < 4.2
    assert abs(bcs["zero_bias_conductance_ratio"] - 2.0) < 1e-10
    assert bcs["bdg_lowest_abs_energy"] < 0.05

    # Lab 52: MBL vs ETH & Kondo singlet screening
    eth = ss.solve_mbl_xxz_chain(L=8, W=0.6, delta=1.0, seed=42)
    mbl = ss.solve_mbl_xxz_chain(L=8, W=6.0, delta=1.0, seed=42)
    assert eth["mid_spectrum_entropy_bits"] > mbl["mid_spectrum_entropy_bits"]
    kondo = ss.solve_kondo_impurity(J_kondo=3.0, n_bath=3)
    assert abs(kondo["impurity_bath_spin_corr"] - (-0.75)) < 0.08


def test_track_11_fqhe_tbg_syk4_and_dtc_otto():
    # Lab 53: FQHE Laughlin nu = 1/3
    fqhe = ss.solve_fqhe_laughlin(m_laughlin=3, n_particles=3)
    assert abs(fqhe["filling_fraction"] - 1.0 / 3.0) < 1e-12
    assert abs(fqhe["antisymmetry_ratio"] + 1.0) < 1e-12
    assert fqhe["haldane_pseudopotentials"][0] > fqhe["haldane_pseudopotentials"][1]

    # Lab 54: Twisted Bilayer Graphene magic-angle velocity suppression
    tbg_magic = ss.solve_twisted_bilayer_graphene(theta_deg=1.05)
    tbg_large = ss.solve_twisted_bilayer_graphene(theta_deg=3.00)
    assert tbg_magic["v_eff_over_vF"] < 0.35 * tbg_large["v_eff_over_vF"]

    # Lab 55: SYK_4 black-hole holography
    syk = ss.solve_syk4_model(n_majorana=10, J=1.0, seed=42)
    assert syk["hilbert_dim"] == 32 and syk["ground_energy"] < 0.0
    assert syk["mean_spacing_ratio"] > 0.35

    # Lab 56: Discrete Time Crystal & Quantum Otto Engine
    dtc = ss.simulate_discrete_time_crystal(L=6, epsilon=0.06, periods=20, seed=42)
    assert dtc["is_dtc_locked"] is True and dtc["subharmonic_2T_order"] > 0.6
    otto = ss.compute_quantum_otto_engine(omega_c=1.0, omega_h=2.0, T_c=0.8, T_h=3.0)
    assert otto["work_extracted"] > 0.0 and otto["respects_carnot"] is True


def test_track_12_gkp_kitaev_negf_and_weyl():
    # Lab 57: GKP grid state & Kerr-Cat
    gkp = ss.simulate_gkp_kerr_cat(delta_gkp=0.30, alpha_cat=2.0)
    assert gkp["gkp_Sq_expectation"] > 0.6 and gkp["gkp_Sp_expectation"] > 0.6

    # Lab 58: Kitaev honeycomb liquid (A-phase vs B-phase vs Non-Abelian C = +/- 1)
    k_a = ss.solve_kitaev_honeycomb(Jx=0.2, Jy=0.2, Jz=1.0, kappa=0.0, nk=16)
    k_b = ss.solve_kitaev_honeycomb(Jx=1.0, Jy=1.0, Jz=1.0, kappa=0.0, nk=18)
    k_na = ss.solve_kitaev_honeycomb(Jx=1.0, Jy=1.0, Jz=1.0, kappa=0.15, nk=18)
    assert k_a["in_b_phase"] is False and k_a["min_gap"] > 0.5
    assert k_b["in_b_phase"] is True and k_b["min_gap"] < 0.25
    assert abs(k_na["chern_number"]) == 1

    # Lab 59: Mesoscopic NEGF quantized ballistic conductance T = 1
    negf_clean = ss.solve_negf_transport_1d(n_sites=10, barrier_height=0.0)
    negf_bar = ss.solve_negf_transport_1d(n_sites=10, barrier_height=2.0)
    assert abs(negf_clean["max_transmission"] - 1.0) < 1e-10
    assert negf_bar["mean_transmission"] < negf_clean["mean_transmission"]

    # Lab 60: Veselago negative refraction & 3D Weyl semimetal
    vw = ss.solve_veselago_weyl(theta_inc_deg=30.0, n_ratio=-1.0, b_weyl=1.0)
    assert vw["negative_refraction"] is True and abs(vw["theta_trans_deg"] + 30.0) < 1e-10
    assert vw["net_chirality"] == 0 and vw["node_chiralities"] == [-1, 1]


def test_track_13_hom_bbh_mott_and_nuclear_neutrinos():
    # Lab 61: HOM dip goes to 0 at tau = 0, BS permanent = 0
    hom0 = ss.simulate_hom_and_boson_sampling(delay_tau=0.0, sigma_t=1.0)
    hom_far = ss.simulate_hom_and_boson_sampling(delay_tau=5.0, sigma_t=1.0)
    assert hom0["hom_coincidence_prob"] < 1e-12 and hom0["bs_permanent_abs"] < 1e-12
    assert abs(hom_far["hom_coincidence_prob"] - 0.5) < 1e-6

    # Lab 62: BBH 2D quadrupole HOTI 4 corner modes
    bbh_topo = ss.solve_bbh_quadrupole_hoti(gamma=0.25, lam=1.0, L=5)
    bbh_triv = ss.solve_bbh_quadrupole_hoti(gamma=1.5, lam=0.3, L=5)
    assert bbh_topo["zero_energy_corner_modes"] == 4 and bbh_topo["mean_corner_weight"] > 0.85
    assert bbh_triv["zero_energy_corner_modes"] == 0

    # Lab 63: Optical lattice Bose-Hubbard Mott Insulator vs Superfluid
    mott = ss.solve_bose_hubbard_mott_lobes(mu_over_U=0.45, zJ_over_U=0.05)
    sf = ss.solve_bose_hubbard_mott_lobes(mu_over_U=0.45, zJ_over_U=0.35)
    assert mott["phase"] == "Mott Insulator" and abs(mott["mean_density"] - 1.0) < 1e-4
    assert sf["phase"] == "Superfluid" and sf["superfluid_order_psi"] > 0.1

    # Lab 64: Nuclear magic numbers & 3-flavor PMNS neutrino oscillation unitarity
    nuc = ss.solve_nuclear_shells_and_neutrinos(L_km=295.0, E_gev=0.60)
    assert set([2, 8, 20, 28]).issubset(set(nuc["nuclear_magic_numbers_found"]))
    assert abs(nuc["probability_sum"] - 1.0) < 1e-12
    assert nuc["P_mu_to_e"] > 0.01


def test_track_14_qaoa_qpe_zne_gates_and_qml():
    # Lab 65: QAOA Max-Cut & QPE
    qaoa = ss.solve_qaoa_maxcut(n_nodes=4)
    assert qaoa["max_cut_exact"] == 4.0 and qaoa["approximation_ratio"] > 0.70
    qpe = ss.simulate_qpe_shor_order(true_phase=0.3125, n_counting=5)  # 10/32 exact
    assert qpe["phase_error"] < 1e-12 and qpe["peak_probability"] > 0.999999

    # Lab 66: ZNE & PEC error mitigation
    mit = ss.simulate_zne_pec_mitigation(ideal_val=1.0, noise_p=0.08)
    assert mit["zne_richardson_error"] < 0.05 * mit["raw_error"]
    assert abs(mit["pec_unbiased"] - 1.0) < 1e-12

    # Lab 67: MS & Rydberg CZ hardware gates
    gates = ss.simulate_ms_and_rydberg_cz_gates(detuning_err=0.0, blockade_V=25.0, omega=1.0)
    assert abs(gates["ms_bell_fidelity"] - 1.0) < 1e-12
    assert gates["rydberg_cz_fidelity"] > 0.99

    # Lab 68: QML Barren Plateaus
    bp = ss.simulate_qml_barren_plateau(qubit_counts=(2, 4, 6), depth=4, n_samples=20, seed=42)
    assert bp["shows_decay"] is True


def test_track_15_solitons_hawking_skyrmion_and_fluxonium():
    # Lab 69: phi^4 kink & Sine-Gordon soliton relativistic energies + topological charges
    sol = ss.solve_phi4_sine_gordon_solitons(velocity=0.3)
    assert abs(sol["phi4_energy_num"] - sol["phi4_energy_exact"]) / sol["phi4_energy_exact"] < 1e-2
    assert abs(sol["sg_energy_num"] - sol["sg_energy_exact"]) / sol["sg_energy_exact"] < 1e-2
    assert abs(sol["phi4_topological_charge"] - 1.0) < 1e-3 and abs(sol["sg_topological_charge"] - 1.0) < 1e-3

    # Lab 70: Analog Hawking sonic horizon
    hawk = ss.simulate_analog_hawking_bec()
    assert hawk["has_horizon"] is True and hawk["hawking_temperature"] > 0.0

    # Lab 71: Magnetic skyrmion integer topological charge |Q| = 1
    sk = ss.simulate_magnetic_skyrmion(radius=2.0, n_grid=81)
    assert abs(sk["skyrmion_charge_int"]) == 1 and sk["core_mz"] < -0.9 and sk["edge_mz"] > 0.9

    # Lab 72: Fluxonium qubit & dc-SQUID modulation
    flx_pi = ss.solve_fluxonium_and_squid(phi_ext=math.pi)
    flx_0 = ss.solve_fluxonium_and_squid(phi_ext=0.0)
    assert flx_pi["omega_01"] < flx_0["omega_01"]
    assert abs(flx_pi["squid_ic_ratio"]) < 1e-12 and abs(flx_0["squid_ic_ratio"] - 1.0) < 1e-12


def test_track_16_qkd_battery_walks_and_qsvt():
    # Lab 73: BB84 QKD clean vs eavesdropper Eve (~25% QBER)
    qkd_clean = ss.simulate_bb84_e91_qkd(n_bits=2000, eve_fraction=0.0, seed=42)
    qkd_eve = ss.simulate_bb84_e91_qkd(n_bits=2000, eve_fraction=1.0, seed=42)
    assert qkd_clean["qber"] == 0.0 and qkd_clean["eavesdropper_detected"] is False
    assert 0.20 < qkd_eve["qber"] < 0.30 and qkd_eve["eavesdropper_detected"] is True

    # Lab 74: Dicke quantum battery collective charging speedup
    bat = ss.simulate_dicke_quantum_battery(N_cells=8, g=1.0, omega=1.0)
    assert bat["quantum_charging_advantage"] > 1.2

    # Lab 75: 1D Quantum Walk ballistic spreading sigma(t) >> sqrt(t)
    qw = ss.simulate_quantum_walk_1d(steps=40)
    assert abs(qw["norm"] - 1.0) < 1e-12
    assert qw["ballistic_ratio"] > 2.5

    # Lab 76: QSP / QSVT exact Chebyshev T_d(x) polynomial generation
    qsp = ss.simulate_qsp_qsvt(degree=5, n_points=41)
    assert qsp["max_polynomial_error"] < 1e-12
