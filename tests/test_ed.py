import math
import pytest
import numpy as np

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    RadialQuantumEngine,
    QuantumSpinEngine,
    MagneticZeemanEngine,
    HydrogenAtom,
    FineStructureEngine,
    QuantumScatteringSystem,
    QuantumScatteringEngine,
    TensorHilbertEngine,
    BosonicFockSpace,
    FermionicFockSpace,
    ManyBodyState,
    ManyBodyHamiltonian,
    EDSolverStrategy,
    ExactDiagonalizationSolver,
    SymmetryOperator,
    ParameterizedHamiltonian,
    ExactDiagonalizationEngine,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError
)
from schrodinger.ed import (
    EDBenchmarkSuite,
    EDObservableEngine,
    ManyBodyThermalEngine,
    OneBodyMatrixElements,
    ParameterSweepEngine,
    SparseTwoBodyTensor,
    SymmetrySectorDecomposer,
    TwoBodyInteractionElements
)
from schrodinger.fock import ManyBodyObservables, StorageBackend
from schrodinger.radial import HarmonicOscillator3DRadial


def test_benchmark_a_b_e_non_interacting_fermions_bosons_and_ho_basis():
    """Benchmarks A, B & E: Non-interacting fermions (Pauli filling), bosons (condensation), and HO basis."""
    sp_energies = [0.5, 1.5, 2.5, 3.5, 4.5]  # Exact 1D harmonic oscillator levels (omega=1)

    # Benchmark A & E: 3 non-interacting fermions -> ground state occupies lowest 3 distinct modes (0.5+1.5+2.5 = 4.5)
    f_sp = FermionicFockSpace(num_modes=5, num_particles=3)
    h_f = ManyBodyHamiltonian(f_sp, one_body=OneBodyMatrixElements.harmonic_oscillator_eigenbasis(5, omega=1.0))
    gs_f = ExactDiagonalizationSolver.solve_ground_state(h_f)
    assert math.isclose(gs_f.energy, sum(sp_energies[:3]), abs_tol=1e-13)
    assert gs_f.residual < 1e-13 and gs_f.degeneracy_estimate == 1
    np.testing.assert_allclose(ManyBodyObservables.mode_occupations(gs_f.state), [1, 1, 1, 0, 0], atol=1e-13)

    # Benchmark B & E: 3 non-interacting bosons -> ground state condenses into lowest mode (3 * 0.5 = 1.5)
    b_sp = BosonicFockSpace(num_modes=5, num_particles=3)
    h_b = ManyBodyHamiltonian(b_sp, one_body=OneBodyMatrixElements.harmonic_oscillator_eigenbasis(5, omega=1.0))
    gs_b = ExactDiagonalizationSolver.solve_ground_state(h_b)
    assert math.isclose(gs_b.energy, 3.0 * sp_energies[0], abs_tol=1e-13)
    assert gs_b.residual < 1e-13 and gs_b.degeneracy_estimate == 1
    np.testing.assert_allclose(ManyBodyObservables.mode_occupations(gs_b.state), [3, 0, 0, 0, 0], atol=1e-13)


def test_benchmark_c_d_two_site_hubbard_and_direct_two_particle_interaction():
    """Benchmarks C & D: Analytic 2-site spinful Fermi-Hubbard spectrum & direct 2-particle matrix comparison."""
    # Benchmark C: 2-site spinful Fermi-Hubbard at half-filling (N = 2, 4 spin-orbitals, D = C(4,2) = 6)
    t_val, u_val = 1.2, 3.5
    h_hub = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=2, num_particles=2, hopping_t=t_val, onsite_u=u_val)
    val_rep = h_hub.validate()
    assert val_rep.is_hermitian and val_rep.hermiticity_error < 1e-14

    ed_hub = ExactDiagonalizationSolver.solve(h_hub, num_eigenstates=None)
    assert ed_hub.is_complete_spectrum and ed_hub.max_residual < 1e-13
    # Exact analytical 6 eigenvalues: {(U - sqrt(U^2 + 16 t^2))/2, 0, 0, 0, U, (U + sqrt(U^2 + 16 t^2))/2}
    rad = math.sqrt(u_val * u_val + 16.0 * t_val * t_val)
    expected_evals = np.sort([0.5 * (u_val - rad), 0.0, 0.0, 0.0, u_val, 0.5 * (u_val + rad)])
    np.testing.assert_allclose(ed_hub.energies, expected_evals, atol=1e-12)

    # Benchmark D: Direct 2-fermion & 2-boson interaction matrix element check (direct +/- exchange)
    # 2 modes {0, 1}, V_{0101} = V_{1010} = 2.0 (direct), V_{0110} = V_{1001} = 0.7 (exchange)
    entries = {
        (0, 1, 0, 1): 2.0,
        (1, 0, 1, 0): 2.0,
        (0, 1, 1, 0): 0.7,
        (1, 0, 0, 1): 0.7,
        (0, 0, 0, 0): 1.5,
        (1, 1, 1, 1): 1.5
    }
    v2 = SparseTwoBodyTensor(num_modes=2, entries=entries)
    v2.validate()

    # Fermionic N=2 (only state |1,1>): <01|H_2|01> == V_{0101} - V_{0110} == 2.0 - 0.7 = 1.3
    hf2 = ManyBodyHamiltonian(FermionicFockSpace(2, num_particles=2), two_body=v2)
    np.testing.assert_allclose(hf2.to_dense(), [[1.3]], atol=1e-14)

    # Bosonic N=2 (states |2,0>, |1,1>, |0,2>): diag == [V_{0000}=1.5, V_{0101}+V_{0110}=2.7, V_{1111}=1.5]
    hb2 = ManyBodyHamiltonian(BosonicFockSpace(2, num_particles=2), two_body=v2)
    np.testing.assert_allclose(hb2.to_dense(), np.diag([1.5, 2.7, 1.5]), atol=1e-14)


def test_benchmark_f_g_h_matrix_free_orthogonality_and_symmetry_sectors():
    """Benchmarks F, G & H: Dense vs Sparse vs Matrix-Free agreement, orthogonality, and S_z / Parity sectors."""
    # Complex Peierls-phase 1D Bose-Hubbard (tests complex Hermitian ED across all 3 strategies)
    h1_complex = OneBodyMatrixElements.tight_binding_1d(num_sites=4, hopping_t=1.0 * np.exp(0.3j), periodic=True)
    v2_b = TwoBodyInteractionElements.density_density(4, {(0, 1): 0.4, (1, 2): 0.4, (2, 3): 0.4, (3, 0): 0.4}, onsite_u=[2.0] * 4)
    b_sp = BosonicFockSpace(num_modes=4, num_particles=3)  # D_B = C(6,3) = 20
    h_c = ManyBodyHamiltonian(b_sp, one_body=h1_complex, two_body=v2_b, name="ComplexBoseHubbard")

    ed_dense = ExactDiagonalizationSolver.solve(h_c, num_eigenstates=5, strategy=EDSolverStrategy.DENSE)
    ed_sparse = ExactDiagonalizationSolver.solve(h_c, num_eigenstates=5, strategy=EDSolverStrategy.SPARSE)
    ed_mf = ExactDiagonalizationSolver.solve(h_c, num_eigenstates=5, strategy=EDSolverStrategy.MATRIX_FREE)

    # Benchmark F: Dense == Sparse == Matrix-Free to machine precision
    np.testing.assert_allclose(ed_sparse.energies, ed_dense.energies, atol=1e-10)
    np.testing.assert_allclose(ed_mf.energies, ed_dense.energies, atol=1e-10)
    assert ed_mf.max_residual < 1e-9

    # Benchmark G: Eigenvector orthonormality <psi_i | psi_j> == delta_ij
    assert ed_dense.orthogonality_error < 1e-13
    assert ed_sparse.orthogonality_error < 1e-11
    assert ed_mf.orthogonality_error < 1e-11

    # Benchmark H1: Diagonal S_z symmetry sector decomposition on 3-site spinful Fermi-Hubbard (N=3, D=C(6,3)=20)
    h_fh = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=3, num_particles=3, hopping_t=1.0, onsite_u=3.0)
    ed_full = ExactDiagonalizationSolver.solve(h_fh, num_eigenstates=None)
    sz_op = SymmetryOperator.total_sz(h_fh.fock_space)
    chk_sz, sec_sz = SymmetrySectorDecomposer.solve_by_sectors(h_fh, sz_op)
    assert chk_sz.is_conserved and chk_sz.commutator_norm < 1e-13
    all_sec_evals = np.sort(np.concatenate([r.energies for r in sec_sz.values()]))
    np.testing.assert_allclose(all_sec_evals, ed_full.energies, atol=1e-12)

    # Benchmark H2: Non-diagonal Spatial Inversion Parity on 2-site spinful Fermi-Hubbard (N=2, D=6)
    h_fh2 = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=2, num_particles=2, hopping_t=1.0, onsite_u=2.5)
    ed_full2 = ExactDiagonalizationSolver.solve(h_fh2, num_eigenstates=None)
    par_op = SymmetryOperator.spatial_parity(h_fh2.fock_space, orbitals_per_site=2)
    chk_p, sec_p = SymmetrySectorDecomposer.solve_by_sectors(h_fh2, par_op)
    assert chk_p.is_conserved and chk_p.commutator_norm < 1e-13
    par_evals = np.sort(np.concatenate([r.energies for r in sec_p.values()]))
    np.testing.assert_allclose(par_evals, ed_full2.energies, atol=1e-12)

    # Non-commuting symmetry explicitly rejected
    h_broken = ManyBodyHamiltonian(
        BosonicFockSpace(3, num_particles=2),
        one_body=OneBodyMatrixElements.diagonal([0.0, 1.0, 5.0])
    )
    bad_par = SymmetryOperator.spatial_parity(h_broken.fock_space)
    with pytest.raises(HamiltonianConstructionError):
        SymmetrySectorDecomposer.solve_by_sectors(h_broken, bad_par)


def test_benchmark_i_thermal_states_sweeps_qpt_and_backward_compat():
    """Benchmark I: Thermal state vs direct calculation + overlap-tracked sweeps, QPT indicators & backward compat."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Benchmark I: Complete spectrum thermal state vs independent direct exp(-beta H) / Z
    h_hub = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=2, num_particles=2, hopping_t=1.0, onsite_u=3.0)
    ed_all = ExactDiagonalizationSolver.solve(h_hub, num_eigenstates=None)
    beta = 1.5
    th = ManyBodyThermalEngine.canonical_thermal_state(ed_all, beta=beta)
    assert th.is_complete_spectrum and th.density_matrix is not None

    evals = ed_all.energies
    z_direct = float(np.sum(np.exp(-beta * evals)))
    u_direct = float(np.sum(evals * np.exp(-beta * evals)) / z_direct)
    f_direct = -math.log(z_direct) / beta
    assert math.isclose(th.partition_function, z_direct, rel_tol=1e-12)
    assert math.isclose(th.internal_energy, u_direct, rel_tol=1e-12)
    assert math.isclose(th.free_energy, f_direct, rel_tol=1e-12)
    assert th.density_matrix.validate().is_valid

    # Truncated spectrum refused unless allow_truncated=True
    ed_part = ExactDiagonalizationSolver.solve(h_hub, num_eigenstates=2)
    with pytest.raises(InvalidPhysicalParameterError):
        ManyBodyThermalEngine.canonical_thermal_state(ed_part, beta=beta, allow_truncated=False)
    th_trunc = ManyBodyThermalEngine.canonical_thermal_state(ed_part, beta=beta, allow_truncated=True)
    assert not th_trunc.is_complete_spectrum and "TRUNCATED" in th_trunc.note

    # Parameter sweep + overlap tracking across a level crossing + QPT indicators
    h0 = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=3, num_particles=2, hopping_t=1.0, onsite_u=0.0)
    hv = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=3, num_particles=2, hopping_t=0.0, onsite_u=1.0)
    pham = ParameterizedHamiltonian(h0, hv, parameter_name="U")
    sw = ParameterSweepEngine.sweep(pham, np.linspace(0.0, 6.0, 9), num_states=3, observables={"H_int": hv})
    qpt = ParameterSweepEngine.analyze_phase_indicators(sw)
    assert sw.tracked_energies.shape == (9, 3) and sw.tracking_min_overlap > 0.5
    assert qpt.peak_susceptibility_value is not None and qpt.peak_susceptibility_value >= 0.0
    assert "Finite-size indicators only" in qpt.finite_size_warning

    # Spatial 1D contact & softened Coulomb integral validation + unregularized singularity rejection
    x = np.linspace(-4.0, 4.0, 81)
    phi0 = (1.0 / np.pi) ** 0.25 * np.exp(-0.5 * x * x)
    phi1 = (1.0 / np.pi) ** 0.25 * np.sqrt(2.0) * x * np.exp(-0.5 * x * x)
    orbs = np.vstack([phi0, phi1]).astype(np.complex128)
    h1_sp = OneBodyMatrixElements.from_spatial_orbitals_1d(x, orbs, v_ext=lambda r: 0.5 * r * r)
    assert abs(np.real(h1_sp.matrix[0, 0]) - 0.5) < 2e-2 and abs(np.real(h1_sp.matrix[1, 1]) - 1.5) < 2e-2
    v_c = TwoBodyInteractionElements.contact_1d(x, orbs, coupling_g=1.0)
    # Exact int |phi0|^4 dx = 1 / sqrt(2 pi) ~= 0.39894
    assert abs(np.real(v_c.entries[(0, 0, 0, 0)]) - 1.0 / math.sqrt(2.0 * math.pi)) < 5e-3
    with pytest.raises(InvalidPhysicalParameterError):
        TwoBodyInteractionElements.softened_coulomb_1d(x, orbs, coupling_g=1.0, softening=0.0)

    # Smoke-test runnable ED benchmark
    recs = EDBenchmarkSuite.benchmark_parameter_sweep(num_points=4)
    assert len(recs) == 1

    # Backward compatibility across Milestones 1-39
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45).energies[0] - 1.5) < 1e-3
    sp_ops = QuantumSpinEngine.spin_system("1/2")
    assert QuantumSpinEngine.algebra.validate_algebra(sp_ops.S_x, sp_ops.S_y, sp_ops.S_z, sp_ops.S_squared).passed
    assert len(MagneticZeemanEngine.solve_spin_zeeman(1.0).energies) == 2
    assert math.isclose(HydrogenAtom(Z=1, use_reduced_mass=False).energy(1, unit="hartree"), -0.5, rel_tol=1e-14)
    assert FineStructureEngine(Z=1).state(2, 1, "3/2").corrected_energy > FineStructureEngine(Z=1).state(2, 1, "1/2").corrected_energy
    assert QuantumScatteringSystem(QuantumScatteringEngine.free_potential(), energy=2.0).solve(l_max=2).total_cross_section() < 1e-10
    bell, hs_b = TensorHilbertEngine.bell_state("phi_plus")
    assert TensorHilbertEngine.entanglement.schmidt_decomposition(bell, hs_b, ["A"]).schmidt_rank == 2
    assert BosonicFockSpace(3, num_particles=2).total_dim == 6
