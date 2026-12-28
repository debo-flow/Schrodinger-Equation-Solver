"""Comprehensive pytest suite for Tracks VI–IX (Labs 24–49) Python Frontier Engines."""
import math
import numpy as np
import schrodinger_solver as ss


def test_lab24_bloch_bands_and_lab25_sto3g_chemistry():
    bloch = ss.solve_bloch_bands_1d(v0=4.0, v2=0.0, num_harmonics=11, nk=41)
    assert bloch["band_gap_1"] > 2.5 and bloch["effective_mass_gamma"] > 0.0

    h2_eq = ss.solve_diatomic_sto3g("h2", R=1.40)
    assert abs(h2_eq["E_rhf"] - (-1.1167)) < 2e-3
    assert abs(h2_eq["E_fci"] - (-1.1373)) < 2e-3
    assert h2_eq["E_fci"] < h2_eq["E_mp2"] < h2_eq["E_rhf"]

    h2_stretch = ss.solve_diatomic_sto3g("h2", R=5.0)
    assert h2_stretch["E_fci"] < h2_stretch["E_rhf"] - 0.15
    assert h2_stretch["E_uhf"] < h2_stretch["E_rhf"] - 0.10

    heh = ss.solve_diatomic_sto3g("heh+", R=1.4632)
    assert abs(heh["E_rhf"] - (-2.8606)) < 5e-3
    assert heh["E_fci"] <= heh["E_rhf"] + 1e-12


def test_lab26_matrix_free_lanczos_and_dqpt():
    res = ss.solve_tfim_lanczos(num_qubits=8, h=1.0, J=1.0, num_states=2)
    assert res["hilbert_dim"] == 256 and res["ground_energy_error"] < 1e-9 and res["spectral_gap"] > 0.0
    dqpt = ss.simulate_tfim_dqpt(num_qubits=8, h_f=2.0, J=1.0, t_max=3.0, steps=50)
    assert dqpt["max_unitarity_error"] < 1e-9 and dqpt["has_dqpt_cusp"] is True


def test_lab27_perturbation_vs_variational_and_lab29_hofstadter_lab34_anderson():
    pv = ss.compare_anharmonic_pt_variational(lam=0.50, omega=1.0, n_basis=12)
    assert pv["variational_bound_holds"] is True
    assert pv["E_pt2"] < pv["E_exact"] < pv["E_variational_opt"]

    bfly = ss.solve_hofstadter_butterfly(q_max=10)
    assert len(bfly["energies"]) > 100 and np.min(bfly["energies"]) >= -4.01 and np.max(bfly["energies"]) <= 4.01

    torus = ss.solve_peierls_torus_lll(L=16, p=1, t=1.0)
    assert torus["lll_degeneracy"] == 16 and abs(torus["E_lll_numerical"] - torus["E_lll_continuum"]) < 0.05

    and_clean = ss.solve_anderson_chain_1d(L=80, W=0.0, seed=42)
    and_dis = ss.solve_anderson_chain_1d(L=80, W=4.0, seed=42)
    assert and_dis["mean_ipr"] > 3.0 * and_clean["mean_ipr"] and and_dis["localization_length"] < 15.0


def test_lab35_chsh_mle_qst_and_surface_code_d3():
    bell_hi = ss.simulate_chsh_werner(visibility=0.95, theta_b_deg=22.5, shots=1000, seed=7)
    bell_lo = ss.simulate_chsh_werner(visibility=0.50, theta_b_deg=22.5, shots=0)
    assert bell_hi["violates_bell"] is True and bell_hi["S_exact"] > 2.6
    assert bell_lo["violates_bell"] is False and bell_lo["S_exact"] < 2.0

    qst = ss.reconstruct_qubit_mle_qst(theta_deg=55.0, phi_deg=40.0, purity_radius=1.0, shots_per_basis=400, seed=7)
    assert abs(qst["trace_mle"] - 1.0) < 1e-10 and qst["min_eig_mle"] >= -1e-10 and qst["fidelity_mle"] > 0.95

    for q in range(9):
        rx = ss.simulate_surface_code_d3(x_errors=[q])
        rz = ss.simulate_surface_code_d3(z_errors=[q])
        assert rx["logical_error"] is False and rx["clean_syndrome_after_recovery"] is True
        assert rz["logical_error"] is False and rz["clean_syndrome_after_recovery"] is True
    rlog = ss.simulate_surface_code_d3(x_errors=[0, 1, 2])
    assert rlog["z_syndrome"] == (0, 0, 0, 0) and rlog["logical_error"] is True


def test_lab37_drag_grape_and_lab38_transmon_kitaev():
    naive = ss.simulate_transmon_drag_grape(method="naive", alpha_ghz=-0.25, tg_ns=12.0)
    drag = ss.simulate_transmon_drag_grape(method="drag", alpha_ghz=-0.25, tg_ns=12.0, beta=0.5)
    grape = ss.simulate_transmon_drag_grape(method="grape", alpha_ghz=-0.25, tg_ns=12.0, grape_iters=25)
    assert drag["leakage_p2"] < naive["leakage_p2"]
    assert grape["gate_fidelity"] >= drag["gate_fidelity"] - 1e-3 and grape["gate_fidelity"] > 0.98

    cpb = ss.solve_transmon_cpb(ej_ec=1.0, ng=0.25)
    trm = ss.solve_transmon_cpb(ej_ec=40.0, ng=0.25)
    assert trm["charge_dispersion_01"] < 1e-3 * cpb["charge_dispersion_01"] and trm["anharmonicity"] < -0.5

    kit_topo = ss.solve_kitaev_majorana_chain(mu=0.8, t=1.0, delta=0.8, L=28)
    kit_triv = ss.solve_kitaev_majorana_chain(mu=3.0, t=1.0, delta=0.8, L=28)
    assert kit_topo["is_topological"] is True and kit_topo["lowest_abs_energy"] < 1e-3 and kit_topo["edge_localization_weight"] > 0.85
    assert kit_triv["is_topological"] is False and kit_triv["lowest_abs_energy"] > 0.4


def test_lab39_chaos_lab40_path_integral_and_lab41_metrology():
    bil_rect = ss.solve_quantum_billiard(shape="rect", grid_n=22, num_states=30)
    bil_stad = ss.solve_quantum_billiard(shape="stadium", grid_n=22, num_states=30)
    assert bil_stad["mean_spacing_ratio"] > bil_rect["mean_spacing_ratio"]

    otoc = ss.simulate_ising_otoc(num_qubits=5, hx=1.05, hz=0.55, t_max=5.0, steps=25)
    assert abs(otoc["initial_otoc"] - 1.0) < 1e-10 and otoc["min_otoc"] < 0.7

    ph = ss.simulate_feynman_phasors(potential="harmonic", hbar=1.0, x_b=1.2)
    assert ph["sum_amplitude"] > 0.0
    pimc = ss.simulate_pimc_harmonic(beta=4.0, n_beads=16, n_sweeps=800, seed=42)
    assert pimc["rel_error"] < 0.25

    met_ideal = ss.compute_quantum_metrology(N=10, r_sqz=1.15, eta=1.0)
    assert abs(met_ideal["dphi_sql"] - 1.0 / math.sqrt(10.0)) < 1e-12
    assert abs(met_ideal["dphi_noon"] - 0.1) < 1e-12 and met_ideal["dphi_squeezed"] < met_ideal["dphi_sql"]


def test_lab42_dmrg_aklt_and_lab46_bhz_pxp():
    dmrg = ss.solve_tfim_dmrg(L=10, h=1.0, J=1.0, chi_max=8, sweeps=4)
    assert dmrg["energy_error"] < 1e-4
    aklt = ss.solve_aklt_haldane_spt(L=12)
    assert aklt["schmidt_probs"] == [0.5, 0.5] and aklt["string_order_error"] < 1e-12

    bhz_0 = ss.solve_bhz_qsh_ribbon(M=1.5, Bz=0.0, width=12, nk=15)
    bhz_b = ss.solve_bhz_qsh_ribbon(M=1.5, Bz=0.25, width=12, nk=15)
    assert bhz_0["is_topological"] is True and bhz_0["edge_gap_gamma"] < 0.05 and bhz_b["edge_gap_gamma"] > 0.4

    pxp = ss.simulate_rydberg_pxp_scars(L=8, omega=1.0, t_max=10.0, steps=80)
    assert pxp["fibonacci_dim"] == 55 and pxp["peak_z2_revival"] > pxp["peak_0_revival"]


def test_lab43_clifford_mipt_and_lab44_bb_qldpc():
    vol = ss.simulate_clifford_mipt(L=32, p=0.02, depth=20, seed=42)
    area = ss.simulate_clifford_mipt(L=32, p=0.40, depth=20, seed=42)
    assert vol["final_entropy_bits"] > area["final_entropy_bits"]

    bb = ss.build_bb_qldpc_72_12_6()
    assert bb["n"] == 72 and bb["k"] == 12 and bb["rank_X"] == 30 and bb["rank_Z"] == 30
    assert bb["css_commutation_violations"] == 0 and bb["row_weight"] == 6

    err = np.zeros(72, dtype=np.uint8)
    err[[3, 41]] = 1
    syn = (bb["H_Z"].astype(np.int32) @ err.astype(np.int32)) % 2
    dec = ss.decode_min_sum_bp(bb["H_Z"], syn, p_err=0.05, alpha=0.80, max_iter=35)
    assert dec["converged"] is True and dec["estimated_weight"] == 2


def test_lab45_heom_skin_ep2_lab47_tully_inverse_and_lab48_49():
    heom = ss.simulate_spin_boson_heom(lam=0.40, gamma=0.20, depth=6, t_max=10.0, dt=0.05)
    assert abs(heom["final_trace"] - 1.0) < 1e-8 and heom["is_non_markovian"] is True

    hn = ss.solve_hatano_nelson_skin(L=30, t_R=1.6, t_L=0.4)
    assert hn["max_obc_imag"] < 1e-8 and hn["max_pbc_imag"] > 0.8 and hn["mean_skin_edge_weight"] > 0.90

    ep_ccw = ss.simulate_ep2_encircling(loop_time=12.0, direction="ccw", steps=300)
    ep_cw = ss.simulate_ep2_encircling(loop_time=12.0, direction="cw", steps=300)
    assert abs(ep_ccw["p0"] + ep_ccw["p1"] - 1.0) < 1e-10
    assert abs(ep_ccw["p0"] - ep_cw["p0"]) > 0.05 or abs(ep_ccw["relative_phase_rad"] - ep_cw["relative_phase_rad"]) > 0.1

    tully = ss.simulate_tully_model_1(p0=15.0, C=0.005, n_grid=256, steps=120, dt=10.0)
    assert abs(tully["norm"] - 1.0) < 1e-8 and tully["total_transmission"] > 0.80

    inv = ss.design_inverse_potential_1d(target_energies=(0.50, 1.50, 2.90), n_grid=64, steps=140)
    assert inv["max_energy_error"] < 0.08

    ccsd = ss.solve_h2_cis_ccsd_bfgs(R=1.40, run_bfgs=True)
    assert ccsd["ccsd_minus_fci_ha"] < 1e-12 and 1.25 < ccsd["R_eq_bohr"] < 1.50

    rt = ss.simulate_rt_tddft_1d(Z=2.0, softening=1.0, steps=120, dt=0.05)
    assert abs(rt["final_orbital_norm"] - 1.0) < 1e-8 and np.max(rt["absorption_spectrum"]) > 0.0

    lisa = ss.simulate_two_spin_j_coupling(Jt=0.5)
    assert abs(lisa["in_phase_coeff"] - 0.0) < 1e-10 and abs(lisa["antiphase_coeff"] - 1.0) < 1e-10

    gpe3d = ss.evolve_gpe_3d_vortex_ring(grid_n=16, g=8.0, steps=15)
    assert gpe3d["voxels"] == 4096 and gpe3d["norm_error"] < 1e-10
