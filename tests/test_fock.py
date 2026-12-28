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
    ParticleStatistics,
    SlaterDeterminant,
    FockSpace,
    BosonicFockSpace,
    FermionicFockSpace,
    ManyBodyState,
    FockDensityMatrix,
    FockStateEngine,
    DatasetError,
    InvalidPhysicalParameterError,
    ResourceLimitError
)
from schrodinger.fock import (
    ElementaryOp,
    FockBenchmarkSuite,
    FockOperatorEngine,
    FockStateSerializer,
    ManyBodyObservables,
    ModeEntanglementAnalyzer,
    ModeSpec,
    OperatorSequence,
    StateTransformationEngine,
    StorageBackend
)
from schrodinger.hilbert import MemoryPolicy
from schrodinger.radial import HarmonicOscillator3DRadial
from schrodinger.statistics import BosonicPermanent


def test_a_b_c_d_e_fock_dimensions_occupations_and_pauli_exclusion():
    """Tests A, B, C, D, E: D_B = C(M+N-1,N), D_F = C(M,N), |2,1,0>, |1,0,1,0>, Pauli rejection of |1,2,0>."""
    # Test A & B: Exact combinatorial dimensions across multiple (M, N)
    for m, n in ((3, 3), (5, 2), (6, 3), (8, 4)):
        b_sp = BosonicFockSpace(num_modes=m, num_particles=n)
        f_sp = FermionicFockSpace(num_modes=m, num_particles=n)
        assert b_sp.total_dim == math.comb(m + n - 1, n)
        assert f_sp.total_dim == math.comb(m, n)
        assert len(list(b_sp.iter_occupations())) == b_sp.total_dim
        assert len(list(f_sp.iter_occupations())) == f_sp.total_dim

    # Test C: Bosonic occupation |2, 1, 0>
    b3 = BosonicFockSpace(num_modes=3, num_particles=3)
    st_210 = ManyBodyState.from_occupation(b3, (2, 1, 0))
    assert st_210.is_normalized()
    dist_b = st_210.particle_number_distribution()
    assert dist_b.is_definite_particle_number and dist_b.definite_n == 3
    np.testing.assert_allclose(ManyBodyObservables.mode_occupations(st_210), [2.0, 1.0, 0.0], atol=1e-14)

    # Test D: Fermionic occupation |1, 0, 1, 0>
    f4 = FermionicFockSpace(num_modes=4, num_particles=2)
    st_1010 = ManyBodyState.from_occupation(f4, (1, 0, 1, 0), backend=StorageBackend.BITSTRING)
    assert st_1010.is_normalized()
    assert st_1010.particle_number_distribution().definite_n == 2
    np.testing.assert_allclose(ManyBodyObservables.mode_occupations(st_1010), [1.0, 0.0, 1.0, 0.0], atol=1e-14)

    # Test E: Pauli exclusion rejects |1, 2, 0>
    f3 = FermionicFockSpace(num_modes=3, max_particles=3)
    with pytest.raises(InvalidPhysicalParameterError):
        ManyBodyState.from_occupation(f3, (1, 2, 0))

    # Incompatible FockSpace combination rejected
    with pytest.raises(InvalidPhysicalParameterError):
        _ = st_210 + st_1010


def test_f_g_h_bosonic_ccr_fermionic_car_and_sign_convention():
    """Tests F, G, H: [a_i, a_i^dag] = I, {c_i, c_j^dag} = delta_ij I, and multi-mode fermionic signs."""
    # Test F: Bosonic CCR across multi-sector space (N <= 3)
    b_multi = BosonicFockSpace(num_modes=3, min_particles=0, max_particles=3)
    rep_b = FockOperatorEngine.validate_canonical_algebra(b_multi)
    assert rep_b.passed and rep_b.max_mixed_error < 1e-13 and rep_b.max_ann_ann_error < 1e-13

    # Verify direct sparse-native [a_0, a_0^dag]|2,0,0> == |2,0,0>
    st_200 = ManyBodyState.from_occupation(b_multi, (2, 0, 0), backend=StorageBackend.SPARSE)
    lhs = FockOperatorEngine.annihilate(FockOperatorEngine.create(st_200, 0), 0)
    rhs = FockOperatorEngine.create(FockOperatorEngine.annihilate(st_200, 0), 0)
    assert (lhs - rhs).is_close(st_200, tol=1e-13)

    # Test G: Fermionic CAR across full 2^4 = 16 Fock space
    f_multi = FermionicFockSpace(num_modes=4)
    rep_f = FockOperatorEngine.validate_canonical_algebra(f_multi)
    assert f_multi.total_dim == 16 and rep_f.passed and rep_f.max_mixed_error < 1e-13

    # Test H: Fermionic sign convention on |1, 0, 1, 0> (both SPARSE and BITSTRING backends)
    for bkend in (StorageBackend.SPARSE, StorageBackend.BITSTRING, StorageBackend.DENSE):
        st = ManyBodyState.from_occupation(f_multi, (1, 0, 1, 0), backend=bkend)
        # Mode 1 has 1 preceding occupied mode (mode 0) -> sign -1
        c1_st = FockOperatorEngine.create(st, 1)
        assert math.isclose(np.real(c1_st.amplitude((1, 1, 1, 0))), -1.0, abs_tol=1e-14)
        # Mode 3 has 2 preceding occupied modes (modes 0, 2) -> sign +1
        c3_st = FockOperatorEngine.create(st, 3)
        assert math.isclose(np.real(c3_st.amplitude((1, 0, 1, 1))), +1.0, abs_tol=1e-14)

    # Fixed-N automatic sector transition: create on N=2 fixed space returns N=3 fixed space
    f4_n2 = FermionicFockSpace(num_modes=4, num_particles=2)
    st_n2 = ManyBodyState.from_occupation(f4_n2, (1, 0, 1, 0), backend=StorageBackend.BITSTRING)
    st_n3 = FockOperatorEngine.create(st_n2, 1)
    assert st_n3.fock_space.particle_sectors == (3,)
    assert math.isclose(np.real(st_n3.amplitude((1, 1, 1, 0))), -1.0, abs_tol=1e-14)


def test_i_j_sectors_and_state_transformations():
    """Tests I & J: Multi-sector superposition, sector extraction/reconstruction, Fock <-> tensor & Slater/Permanent."""
    # Test I: Coherent superposition across N=0, N=1, N=2 bosonic sectors
    b_sp = BosonicFockSpace(num_modes=3, min_particles=0, max_particles=2)
    psi_multi = ManyBodyState.from_amplitudes(
        b_sp,
        {(0, 0, 0): 0.5, (1, 0, 0): 0.5j, (1, 1, 0): math.sqrt(0.5)},
        normalize=False
    )
    assert psi_multi.is_normalized(tol=1e-13)
    dist = psi_multi.particle_number_distribution()
    assert not dist.is_definite_particle_number
    assert math.isclose(dist.probabilities[0], 0.25, abs_tol=1e-13)
    assert math.isclose(dist.probabilities[1], 0.25, abs_tol=1e-13)
    assert math.isclose(dist.probabilities[2], 0.50, abs_tol=1e-13)
    assert math.isclose(dist.mean, 1.25, abs_tol=1e-13)

    sectors = psi_multi.decompose_sectors()
    assert set(sectors.keys()) == {0, 1, 2}
    # Orthogonal sectors reconstruct exact original state
    assert abs(sectors[0].inner_product(sectors[2])) < 1e-15
    rebuilt = sectors[0] + sectors[1] + sectors[2]
    assert rebuilt.is_close(psi_multi, tol=1e-14)

    # Test J1: Fock <-> First-quantized tensor exact roundtrip (fermions & bosons)
    f3_n2 = FermionicFockSpace(num_modes=3, num_particles=2)
    st_f = ManyBodyState.from_amplitudes(f3_n2, {(1, 1, 0): 0.6, (0, 1, 1): 0.8j}, normalize=True)
    vec_1st, hs_1st, rep_to = StateTransformationEngine.fock_to_first_quantized(st_f)
    st_f_back, rep_back = StateTransformationEngine.first_quantized_to_fock(vec_1st, hs_1st, ParticleStatistics.FERMIONIC)
    assert rep_to.is_exact and rep_back.is_exact
    assert st_f_back.is_close(st_f, tol=1e-13)

    # Test J2: SlaterDeterminant -> ManyBodyState matches direct first-quantized expansion
    a = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    b = np.array([0.6, 0.8j, 0.0], dtype=np.complex128)
    sd = SlaterDeterminant([a, b])
    mb_sd, rep_sd = StateTransformationEngine.slater_determinant_to_many_body(sd)
    assert rep_sd.is_exact and mb_sd.is_normalized(tol=1e-13)
    vec_sd_from_fock, _, _ = StateTransformationEngine.fock_to_first_quantized(mb_sd)
    vec_sd_direct = sd.to_antisymmetric_tensor()
    assert math.isclose(abs(np.vdot(vec_sd_from_fock, vec_sd_direct)), 1.0, abs_tol=1e-13)

    # Test J3: BosonicPermanent -> ManyBodyState preserves unit norm & amplitudes
    bp = BosonicPermanent([a, b])
    mb_bp, rep_bp = StateTransformationEngine.bosonic_permanent_to_many_body(bp)
    assert rep_bp.is_exact and mb_bp.is_normalized(tol=1e-13)


def test_k_l_m_n_density_matrix_serialization_sparse_entanglement_and_compat(tmp_path):
    """Tests K, L, M, N + memory guards + benchmarks + backward compatibility across Milestones 1-38."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Test K: Density matrix validation + coherent vs. classical multi-sector distinction
    b_sp = BosonicFockSpace(num_modes=2, min_particles=0, max_particles=2)
    st_0 = ManyBodyState.from_occupation(b_sp, (0, 0))
    st_2 = ManyBodyState.from_occupation(b_sp, (1, 1))
    st_coh = ((1.0 / math.sqrt(2.0)) * (st_0 + 1j * st_2)).normalized()

    rho_coh = FockDensityMatrix.from_pure_state(st_coh, as_sparse=False)
    rep_coh = rho_coh.validate()
    assert rep_coh.is_valid and rep_coh.has_sector_coherence and rep_coh.sector_coherence_frobenius > 0.5
    assert math.isclose(rep_coh.purity, 1.0, abs_tol=1e-12)

    rho_mix = FockDensityMatrix.from_ensemble([st_0, st_2], [0.5, 0.5])
    rep_mix = rho_mix.validate()
    assert rep_mix.is_valid and not rep_mix.has_sector_coherence
    assert math.isclose(rep_mix.purity, 0.5, abs_tol=1e-12)
    np.testing.assert_allclose(rho_coh.dephase_sectors().to_dense(), rho_mix.to_dense(), atol=1e-13)

    # Test L: Safe JSON serialization save & reload (bosonic & fermionic)
    f_sp = FermionicFockSpace(
        num_modes=4,
        num_particles=2,
        modes=[ModeSpec(f"orb_{i}", energy=float(i)) for i in range(4)]
    )
    st_f = ManyBodyState.from_amplitudes(
        f_sp, {(1, 0, 1, 0): 0.6, (0, 1, 0, 1): 0.8j}, backend=StorageBackend.BITSTRING, normalize=True
    )
    f_path = tmp_path / "fermion_state.json"
    FockStateSerializer.save(st_f, f_path)
    st_f_loaded = FockStateSerializer.load(f_path)
    assert st_f_loaded.is_close(st_f, tol=1e-14)
    assert st_f_loaded.backend == StorageBackend.BITSTRING
    assert st_f_loaded.fock_space.modes[2].energy == 2.0

    # Reject corrupt/wrong format JSON safely
    with pytest.raises(DatasetError):
        FockStateSerializer.from_json('{"format": "evil", "format_version": "9.9.9"}')

    # Test M: Sparse vs Dense vs Bitstring numerical identity on all observables
    st_f_dense = st_f.to_backend(StorageBackend.DENSE)
    st_f_sparse = st_f.to_backend(StorageBackend.SPARSE)
    np.testing.assert_allclose(ManyBodyObservables.one_body_rdm(st_f), ManyBodyObservables.one_body_rdm(st_f_dense), atol=1e-14)
    np.testing.assert_allclose(ManyBodyObservables.pair_correlation_matrix(st_f_sparse), ManyBodyObservables.pair_correlation_matrix(st_f_dense), atol=1e-14)

    # Test N: Mode entanglement with contiguous AND interleaved fermionic mode cuts
    # State 0.6|1,0,1,0> + 0.8i|0,1,0,1>:
    #   - Contiguous cut A={0,1} | B={2,3}: |10>_A |10>_B and |01>_A |01>_B -> Schmidt coeffs (0.8, 0.6)
    #   - Interleaved cut A={0,2} | B={1,3}: |11>_A |00>_B and |00>_A |11>_B -> Schmidt coeffs (0.8, 0.6)
    ent_cont = ModeEntanglementAnalyzer.analyze_mode_bipartition(st_f, modes_a=[0, 1])
    ent_inter = ModeEntanglementAnalyzer.analyze_mode_bipartition(st_f, modes_a=[0, 2])
    expected_s = -(0.36 * math.log(0.36) + 0.64 * math.log(0.64))
    assert ent_cont.schmidt_rank == 2 and ent_inter.schmidt_rank == 2
    assert math.isclose(ent_cont.von_neumann_entropy_nats, expected_s, rel_tol=1e-12)
    assert math.isclose(ent_inter.von_neumann_entropy_nats, expected_s, rel_tol=1e-12)
    # Single Slater determinant has zero mode entanglement
    st_slater = ManyBodyState.from_occupation(f_sp, (1, 1, 0, 0))
    ent_prod = ModeEntanglementAnalyzer.analyze_mode_bipartition(st_slater, modes_a=[0, 2])
    assert ent_prod.is_mode_separable and math.isclose(ent_prod.von_neumann_entropy_nats, 0.0, abs_tol=1e-14)

    # Resource guard refuses excessive dense enumeration on huge Fock space while allowing sparse bitstring state!
    huge_f = FermionicFockSpace(num_modes=30, num_particles=15, policy=MemoryPolicy(max_total_dim=10_000))
    assert huge_f.total_dim == math.comb(30, 15)
    occ_huge = tuple([1] * 15 + [0] * 15)
    st_huge = ManyBodyState.from_occupation(huge_f, occ_huge, backend=StorageBackend.BITSTRING)
    assert st_huge.is_normalized()
    with pytest.raises(ResourceLimitError):
        _ = st_huge.to_dense_vector()

    # Smoke-test runnable benchmarks
    recs = FockBenchmarkSuite.benchmark_basis_generation(configs=((5, 2),))
    assert len(recs) == 2

    # Backward compatibility across Milestones 1-38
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
