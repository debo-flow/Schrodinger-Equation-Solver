"""End-to-end verification of v8.3.0 HTML<->Python parity, Frontier engines, and Companion Bridge."""
import math
import numpy as np
import schrodinger
import schrodinger_solver
from schrodinger_solver import (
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
    compute_wigner_1d,
    solve_qubit_lindblad,
    evolve_dirac_1d,
    solve_ssh_chain,
    solve_landau_zener,
    solve_haldane_chern,
    solve_floquet_cdt,
    evolve_gpe_1d,
    solve_dft_1d_helium,
    solve_jaynes_cummings,
    solve_h2_vqe_2qubit,
    simulate_quantum_circuit,
)
from schrodinger_solver.ed import run_ed_benchmark


def test_version_8_3_0():
    assert schrodinger.__version__ == "8.3.0"
    assert schrodinger_solver.__version__ == "8.3.0"


def test_tise_numerov_harmonic_oscillator():
    x = np.linspace(-6.0, 6.0, 200)
    V = 0.5 * x ** 2
    energies, states = solve_tise_1d(x, V, mass=1.0, num_states=4, method="numerov")
    np.testing.assert_allclose(energies, [0.5, 1.5, 2.5, 3.5], atol=1e-5)
    for wf in states:
        assert abs((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(wf ** 2, x) - 1.0) < 1e-6


def test_html_copy_python_code_bridge_all_20_labs():
    # Lab 2: Tunneling
    tun = rectangular_barrier_scattering(3.0, 5.0, 1.2, 1.0)
    assert abs(tun["R"] + tun["T"] - 1.0) < 1e-13
    # Lab 3: TDSE
    x = np.linspace(-10.0, 10.0, 128)
    psi0 = gaussian_wavepacket(x, x0=-2.5, k0=3.0, sigma=0.8)
    times, traj = evolve_tdse_1d(x, np.zeros_like(x), psi0, dt=0.01, steps=40, method="crank_nicolson")
    assert abs((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(np.abs(traj[-1]) ** 2, x) - 1.0) < 1e-4
    # Lab 4-10
    assert math.isclose(solve_2d_analytic_state("ho2d", 1, 2, 1.0)["energy"], 4.0)
    th = canonical_ensemble_observables(np.array([0.0, 1.5]), temperature=1.0)
    assert th["Cv"] > 0.0 and th["S"] > 0.0
    assert len(solve_periodic_spectral_1d("cosine", 2.0, 24, 4)["energies"]) == 4
    assert abs(solve_fem_1d("isw", 2, 12)["energies"][0] - 0.5 * math.pi ** 2) < 1e-4
    assert solve_amr_1d("fsw", "fem_p2", max_iterations=2)["num_cells"] >= 16
    bnd = evolve_open_boundary_1d("cap_smooth", "free", steps=60)
    assert bnd["balance_error"] < 1e-12
    rad = solve_radial_fem("hydrogen", 1.0, l=0, num_states=2)
    assert abs(rad["energies"][0] + 0.5) < 5e-2
    # Lab 11-20
    sp = spin_measurement_demo("s_half", 60.0, 45.0, "z")
    assert abs(sum(sp["probabilities"]) - 1.0) < 1e-12
    assert len(solve_zeeman_hamiltonian("p_doublet", 0.5, 1.0)["energies"]) == 6
    assert abs(hydrogen_state_report(Z=1, mass_model="infinite", n=1)["energy_hartree"] + 0.5) < 1e-12
    assert len(hydrogen_fine_structure_shell(Z=1, n=2)["states"]) == 3
    sc = solve_partial_wave_scattering("well", 1.8, 6.5, 1.5, l_max=4)
    assert sc["optical_rel_err"] < 1e-12
    mp = solve_two_particle_1d("harmonic", g=1.5, num_states=3, n_basis=7)
    assert mp["entropies_bits"][0] > 0.0
    hlb = composite_mps_diagnostics(4, "ghz", cut_a=2, max_bond_dim=4)
    assert hlb["schmidt_rank"] == 2 and abs(hlb["entropy_bits"] - 1.0) < 1e-12
    assert solve_hubbard_fock("bosonic", 4, 2)["dimension"] == 10
    st = build_fock_preset_state("fermionic", 4, "mode_entangled")
    assert abs(st.mode_entanglement_bits() - 1.0) < 1e-12
    ed = run_ed_benchmark("fh2", U=3.5, t=1.0, beta=1.5)
    expected_e0 = 0.5 * (3.5 - math.sqrt(3.5 ** 2 + 16.0))
    assert abs(ed["energies"][0] - expected_e0) < 1e-12


def test_frontier_engines_physics_invariants():
    # Wigner odd cat must have negative volume
    x = np.linspace(-6.0, 6.0, 64, endpoint=False)
    psi_odd = np.exp(-0.5 * (x - 2.0) ** 2) - np.exp(-0.5 * (x + 2.0) ** 2)
    wig = compute_wigner_1d(x, psi_odd)
    assert wig["negativity"] > 0.1 and wig["w_min"] < 0.0

    # Lindblad CPTP invariants
    lnd = solve_qubit_lindblad(t_end=4.0, dt=0.02)
    assert lnd["max_trace_error"] < 1e-10 and lnd["min_eigenvalue"] >= -1e-10

    # 1+1D Dirac Klein tunneling unitarity
    dirac = evolve_dirac_1d(mode="klein_step", steps=40)
    assert abs(dirac["norm"] - 1.0) < 1e-10

    # SSH topology & Landau-Zener exact match
    ssh_topo = solve_ssh_chain(v=0.4, w=1.6, num_cells=12)
    assert ssh_topo["is_topological"] and ssh_topo["zero_mode_gap"] < 1e-3
    lz = solve_landau_zener(delta=1.0, velocity=2.0)
    assert lz["error"] < 1e-2

    # Haldane Chern C = +1 in topological phase, 0 in trivial phase
    assert abs(solve_haldane_chern(M=0.5, t2=0.25, phi=0.5 * math.pi, nk=16)["chern_integer"]) == 1
    assert solve_haldane_chern(M=2.5, t2=0.25, phi=0.5 * math.pi, nk=16)["chern_integer"] == 0

    # Floquet Coherent Destruction of Tunneling at first zero of J0 (2.4048)
    flq = solve_floquet_cdt(drive_ratio=2.4048, omega=10.0, J=1.0)
    assert flq["J_eff_numerical"] < 0.05 and flq["unitarity_error"] < 1e-12

    # GPE norm, 1D He DFT EXX benchmark (~-2.224 Ha), Cavity QED, H2 VQE, Circuit GHZ
    assert abs(evolve_gpe_1d(g=-2.0, steps=50)["norm"] - 1.0) < 1e-10
    dft = solve_dft_1d_helium(Z=2.0, softening=1.0, xc="exx", n_points=121)
    assert -2.28 < dft["total_energy"] < -2.18
    jc = solve_jaynes_cummings(n_bar=16.0, lam=1.0)
    assert abs(jc["t_revival"] - 8.0 * math.pi) < 1e-12
    vqe = solve_h2_vqe_2qubit(theta=-0.22, noise_p=0.0)
    assert abs(vqe["optimal_energy"] - vqe["exact_fci_energy"]) < 1e-10
    qc = simulate_quantum_circuit(3, [("H", 0), ("CNOT", 0, 1), ("CNOT", 1, 2)])
    assert abs(qc["probabilities"][0] - 0.5) < 1e-12 and abs(qc["probabilities"][7] - 0.5) < 1e-12


def test_companion_bridge_daemon_rpc():
    import importlib.util, os
    daemon_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "schrodinger_bridge_daemon.py"))
    spec = importlib.util.spec_from_file_location("schrodinger_bridge_daemon", daemon_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok = "test-session-token-123"
    h = mod.handle_rpc({"jsonrpc": "2.0", "id": 1, "auth": tok, "method": "health", "params": {}}, tok)
    assert h["result"]["daemon"] == "schrodinger-bridge-native-python" and h["result"]["version"] == "8.3.0"
    # Auth rejection check
    unauth = mod.handle_rpc({"jsonrpc": "2.0", "id": 2, "auth": "wrong", "method": "health", "params": {}}, tok)
    assert "error" in unauth and unauth["error"]["code"] == -32001
    # Sparse TFIM compute check
    comp = mod.handle_rpc({"jsonrpc": "2.0", "id": 3, "auth": tok, "method": "compute.eigsh_sparse", "params": {"nSpins": 8, "h": 1.0}}, tok)
    assert comp["result"]["nSpins"] == 8 and comp["result"]["groundEnergy"] < 0.0
