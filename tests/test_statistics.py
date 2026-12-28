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
    MultiParticleSystem,
    QuantumParticle,
    HilbertSpace,
    TensorHilbertEngine,
    ParticleStatistics,
    IdenticalParticleSystem,
    SlaterDeterminant,
    OccupationBasis,
    SecondQuantizationEngine,
    FockSpaceHamiltonian,
    QuantumStatisticsEngine,
    InvalidPhysicalParameterError,
    HamiltonianConstructionError,
    NormalizationError,
    ResourceLimitError
)
from schrodinger.multiparticle import HarmonicInteraction, SpatialGridSpec
from schrodinger.radial import HarmonicOscillator3DRadial
from schrodinger.statistics import (
    BosonicPermanent,
    FockState,
    IdenticalParticleHamiltonian,
    IdenticalParticleObservables,
    Permutation,
    PermutationEngine,
    StatisticsBenchmarkSuite,
    SymmetrizationEngine,
    ryser_permanent
)


def test_a_b_c_two_boson_two_fermion_and_pauli_exclusion():
    """Tests A, B, C: |psi_B> = (|01>+|10>)/sqrt2, |psi_F> = (|01>-|10>)/sqrt2, Pauli exclusion."""
    hs2 = HilbertSpace.from_dims([2, 2], names=["p0", "p1"])
    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)

    # Test A: Two-particle bosonic state
    res_b = SymmetrizationEngine.symmetrize_orbitals([ket0, ket1], hs2)
    assert not res_b.vanished and res_b.exchange_residual < 1e-14
    expected_b = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    np.testing.assert_allclose(res_b.state, expected_b, atol=1e-14)
    assert math.isclose(float(np.linalg.norm(res_b.state)), 1.0, abs_tol=1e-15)
    assert PermutationEngine.validate_exchange_symmetry(res_b.state, hs2, ParticleStatistics.BOSONIC).is_valid_for_expected

    # Identical bosonic orbitals |0, 0> -> exact |00> with unit norm
    res_b_same = SymmetrizationEngine.symmetrize_orbitals([ket0, ket0], hs2)
    np.testing.assert_allclose(res_b_same.state, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-14)

    # Test B: Two-particle fermionic state
    res_f = SymmetrizationEngine.antisymmetrize_orbitals([ket0, ket1], hs2)
    assert not res_f.vanished and res_f.exchange_residual < 1e-14
    expected_f = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
    np.testing.assert_allclose(res_f.state, expected_f, atol=1e-14)
    p01_psi = PermutationEngine.apply_exchange_to_state(res_f.state, hs2, 0, 1)
    np.testing.assert_allclose(p01_psi, -res_f.state, atol=1e-14)

    # Test C: Pauli exclusion -> identical fermionic orbitals MUST vanish and raise
    with pytest.raises(NormalizationError):
        SymmetrizationEngine.antisymmetrize_orbitals([ket0, ket0], hs2, raise_on_pauli=True)
    rep_pauli = SymmetrizationEngine.antisymmetrize_orbitals([ket0, ket0], hs2, raise_on_pauli=False)
    assert rep_pauli.vanished and rep_pauli.state is None

    # Spin-statistics validation: spin-1/2 with bosonic rejected unless non-conventional/abstract explicitly requested
    with pytest.raises(InvalidPhysicalParameterError):
        IdenticalParticleSystem(num_particles=2, single_particle_dim=3, spin="1/2", statistics=ParticleStatistics.BOSONIC)
    abs_sys = IdenticalParticleSystem(
        num_particles=2, single_particle_dim=3, spin="1/2", statistics=ParticleStatistics.ABSTRACT_SYMMETRIC
    )
    assert not abs_sys.spin_statistics.follows_3d_spin_statistics


def test_d_e_slater_determinant_and_bosonic_permanent():
    """Tests D & E: Slater determinant (orthogonal & non-orthogonal) and Ryser bosonic permanent."""
    hs2 = HilbertSpace.from_dims([3, 3], names=["p0", "p1"])
    a = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    b = np.array([0.6, 0.8j, 0.0], dtype=np.complex128)  # complex & non-orthogonal to a (<a|b> = 0.6)

    # Test D: Slater determinant vs explicit antisymmetrization
    sd = SlaterDeterminant([a, b])
    assert not sd.is_orthogonal_orbitals
    vec_sd = sd.to_antisymmetric_tensor(hs2)
    vec_ex = SymmetrizationEngine.antisymmetrize_orbitals([a, b], hs2).state
    assert math.isclose(float(np.linalg.norm(vec_sd)), 1.0, abs_tol=1e-14)
    # States match up to global phase (exact here: overlap |<sd|ex>| == 1)
    assert math.isclose(abs(np.vdot(vec_sd, vec_ex)), 1.0, abs_tol=1e-13)
    assert PermutationEngine.validate_exchange_symmetry(vec_sd, hs2, ParticleStatistics.FERMIONIC).is_valid_for_expected
    assert math.isclose(abs(sd.inner_product(sd)), 1.0, abs_tol=1e-14)

    # Test E: Ryser permanent & BosonicPermanent vs explicit symmetrization
    m_test = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.complex128)
    # Manual 3x3 permanent: 1(45+48) + 2(36+42) + 3(32+35) = 93 + 156 + 201 = 450
    assert math.isclose(np.real(ryser_permanent(m_test)), 450.0, abs_tol=1e-12)

    hs3 = HilbertSpace.from_dims([3, 3, 3])
    c = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    bp = BosonicPermanent([a, b, c])
    vec_bp = bp.to_symmetric_tensor(hs3)
    vec_sym = SymmetrizationEngine.symmetrize_orbitals([a, b, c], hs3).state
    assert math.isclose(float(np.linalg.norm(vec_bp)), 1.0, abs_tol=1e-13)
    assert math.isclose(abs(np.vdot(vec_bp, vec_sym)), 1.0, abs_tol=1e-13)


def test_f_g_h_occupation_dimensions_second_quantization_and_fermionic_signs():
    """Tests F, G, H: D_B = C(M+N-1,N), D_F = C(M,N), bosonic CCR, fermionic CAR & multi-mode signs."""
    # Test F: Occupation basis dimensions
    for m, n in ((4, 2), (5, 3), (6, 2)):
        b_bos = OccupationBasis(m, n, ParticleStatistics.BOSONIC)
        b_fer = OccupationBasis(m, n, ParticleStatistics.FERMIONIC)
        assert b_bos.dim == math.comb(m + n - 1, n)
        assert b_fer.dim == math.comb(m, n)

    # Test G: Bosonic CCR and Fermionic CAR validation
    sq_bos = SecondQuantizationEngine(num_modes=3, statistics=ParticleStatistics.BOSONIC, max_particles=3)
    rep_ccr = sq_bos.validate_canonical_algebra()
    assert rep_ccr.passed and rep_ccr.max_mixed_error < 1e-13 and rep_ccr.max_ann_ann_error < 1e-13

    sq_fer = SecondQuantizationEngine(num_modes=4, statistics=ParticleStatistics.FERMIONIC)
    rep_car = sq_fer.validate_canonical_algebra()
    assert sq_fer.dim == 16 and rep_car.passed and rep_car.max_mixed_error < 1e-13

    # Test H: Explicit fermionic sign check on |1, 0, 1, 0>
    # Preceding modes before mode 1: {0} -> 1 occupied -> sign = -1
    # Preceding modes before mode 3: {0, 2} -> 2 occupied -> sign = +1
    st_1010 = FockState((1, 0, 1, 0), ParticleStatistics.FERMIONIC)
    c_m1, nxt_m1 = sq_fer.apply_creation_to_fock(st_1010, mode=1)
    c_m3, nxt_m3 = sq_fer.apply_creation_to_fock(st_1010, mode=3)
    assert c_m1 == -1.0 and nxt_m1 == FockState((1, 1, 1, 0), ParticleStatistics.FERMIONIC)
    assert c_m3 == +1.0 and nxt_m3 == FockState((1, 0, 1, 1), ParticleStatistics.FERMIONIC)

    # Verify boson sqrt(n+1) factor: a_0^dag |2, 0, 0> = sqrt(3) |3, 0, 0>
    st_200 = FockState((2, 0, 0), ParticleStatistics.BOSONIC)
    cb, nxt_b = sq_bos.apply_creation_to_fock(st_200, mode=0)
    assert math.isclose(np.real(cb), math.sqrt(3.0), rel_tol=1e-14)
    assert nxt_b == FockState((3, 0, 0), ParticleStatistics.BOSONIC)


def test_i_j_hamiltonian_symmetry_observables_and_density_matrices():
    """Tests I & J: [H, P_ij] == 0 vs symmetry-breaking rejection, Fock Hubbard, 1-RDM, pair corr & RDMs."""
    # Test I1: Symmetric identical-particle spatial Hamiltonian commutes with P_01
    grid = SpatialGridSpec(-3.0, 3.0, 10)
    sys_b = IdenticalParticleSystem(num_particles=2, mass=1.0, spin=0, grid=grid)
    ham, sym_rep = IdenticalParticleHamiltonian.build_spatial_first_quantized(
        sys_b, v_ext=lambda x: 0.5 * x * x, pair_interaction=HarmonicInteraction(spring_constant=1.0)
    )
    assert sym_rep.is_permutation_invariant and sym_rep.max_commutator_norm < 1e-12

    # Test I2: Symmetry-breaking Hamiltonian (unequal traps) detected explicitly (NOT silently projected)
    hs2 = HilbertSpace.from_dims([2, 2])
    h_asym = np.diag([0.0, 1.0, 5.0, 6.0]).astype(np.complex128)
    rep_asym = IdenticalParticleHamiltonian.check_permutation_invariance(h_asym, hs2)
    assert not rep_asym.is_permutation_invariant and rep_asym.max_commutator_norm > 1.0

    # Test I3 & J: 4-site 2-particle Hubbard model (fermions vs bosons) + 1-RDM, G2 & mode vs particle RDM
    h_ferm = FockSpaceHamiltonian.hubbard_1d(4, 2, ParticleStatistics.FERMIONIC, hopping_t=1.0, onsite_u=3.0)
    ev_f, evec_f, res_f = h_ferm.solve_lowest(k=2)
    assert np.max(res_f) < 1e-10
    gs_f = evec_f[:, 0]
    gamma_f = IdenticalParticleObservables.one_body_density_matrix(gs_f, h_ferm.basis)
    assert math.isclose(float(np.real(np.trace(gamma_f))), 2.0, abs_tol=1e-12)
    g2_f = IdenticalParticleObservables.pair_correlation_matrix(gs_f, h_ferm.basis)
    np.testing.assert_allclose(np.diag(g2_f), 0.0, atol=1e-13)  # Exact Pauli hole G2_{p,p} == 0

    # Contrast particle-label RDM (entropy = ln 2) vs mode-subspace RDM (entropy = 0) on single Slater determinant |1,1,0,0>
    b_f = h_ferm.basis
    slater_fock = b_f.basis_vector((1, 1, 0, 0))
    slater_1st = FockState((1, 1, 0, 0), ParticleStatistics.FERMIONIC).to_first_quantized_tensor()
    hs_1st = HilbertSpace.from_dims([4, 4])

    rdm_full = IdenticalParticleObservables.validate_first_quantized_density_matrix(
        np.outer(slater_1st, np.conj(slater_1st)), hs_1st, ParticleStatistics.FERMIONIC
    )
    assert rdm_full.is_valid and rdm_full.exchange_invariance_error < 1e-13

    rdm_particle = IdenticalParticleObservables.particle_label_rdm(slater_1st, hs_1st, ParticleStatistics.FERMIONIC)
    rdm_mode = IdenticalParticleObservables.mode_subspace_rdm(slater_fock, b_f, keep_modes=[0, 1])
    assert rdm_particle.is_valid and math.isclose(rdm_particle.von_neumann_entropy_nats, math.log(2.0), abs_tol=1e-12)
    assert rdm_mode.is_valid and math.isclose(rdm_mode.von_neumann_entropy_nats, 0.0, abs_tol=1e-12)


def test_k_stability_group_law_limits_benchmarks_and_backward_compatibility():
    """Test K: S_N left group law, nearly dependent orbitals, limits, benchmarks, Milestones 1-37 compat."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Left group homomorphism P_sigma(P_pi |psi>) == P_{sigma o pi} |psi> on complex 3-particle state
    hs3 = HilbertSpace.from_dims([2, 2, 2])
    rng = np.random.default_rng(99)
    psi_c = rng.standard_normal(8) + 1j * rng.standard_normal(8)
    psi_c /= np.linalg.norm(psi_c)
    p1 = Permutation((1, 2, 0))
    p2 = Permutation((1, 0, 2))
    lhs = PermutationEngine.apply_to_state(PermutationEngine.apply_to_state(psi_c, hs3, p2), hs3, p1)
    rhs = PermutationEngine.apply_to_state(psi_c, hs3, p1 @ p2)
    np.testing.assert_allclose(lhs, rhs, atol=1e-14)
    assert (p1 @ p1.inverse()) == Permutation.identity(3)

    # Nearly linearly dependent complex orbitals rejected cleanly
    u = np.array([1.0, 1j, 0.0], dtype=np.complex128)
    u_near = u + 1e-13 * np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    with pytest.raises(NormalizationError):
        SlaterDeterminant([u, u_near])

    # Resource safeguards
    with pytest.raises(ResourceLimitError):
        list(PermutationEngine.iter_symmetric_group(10, max_n=8))
    with pytest.raises(ResourceLimitError):
        ryser_permanent(np.eye(20), max_dim=16)

    # Smoke-test runnable benchmarks
    recs = StatisticsBenchmarkSuite.benchmark_symmetrization_vs_fock(configs=((2, 4),))
    assert len(recs) == 3

    # Backward compatibility across Milestones 1-37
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
