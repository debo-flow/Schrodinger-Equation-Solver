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
    QuantumParticle,
    MultiParticleSystem,
    HilbertSpace,
    TensorProductEngine,
    MatrixFreeOperator,
    MatrixFreeHamiltonian,
    TensorTrain,
    TensorHilbertEngine,
    ResourceLimitError
)
from schrodinger.hilbert import (
    BasisIndexer,
    EntanglementAnalyzer,
    EntanglementClass,
    LocalTensorTerm,
    MemoryEstimator,
    MemoryPolicy,
    SubsystemReductionEngine,
    TensorContractionEngine,
    TensorHilbertBenchmarkSuite,
    permute_operator_axes,
    permute_state_tensor
)
from schrodinger.multiparticle import MultiParticleHilbertSpace, MultiParticleState
from schrodinger.radial import HarmonicOscillator3DRadial


def test_a_two_qubit_product_state_and_nested_hilbert_space():
    """Test A: |psi> = |0> (x) |1>, dimensions, C-order indexing, normalization, nested composition."""
    h_a = HilbertSpace.qubit("A")
    h_b = HilbertSpace.qubit("B")
    h_ab = h_a @ h_b
    assert h_ab.dims == (2, 2) and h_ab.total_dim == 4 and h_ab.is_composite

    psi = TensorProductEngine.vector_kron([1.0, 0.0], [0.0, 1.0], normalize=True)
    assert psi.shape == (4,)
    assert math.isclose(float(np.linalg.norm(psi)), 1.0, abs_tol=1e-15)
    np.testing.assert_allclose(psi, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128))

    idx = BasisIndexer(h_ab)
    assert idx.multi_to_flat((0, 1)) == 1
    assert idx.flat_to_multi(1) == (0, 1)
    assert idx.ket_label(1) == "|0,1>"

    # Nested composite space (H_A (x) H_B) (x) H_C preserves hierarchy and flat C-order dims
    h_c = HilbertSpace.atomic(3, name="C")
    h_nested = h_ab @ h_c
    assert h_nested.is_nested and h_nested.dims == (2, 2, 3) and h_nested.total_dim == 12


def test_b_bell_state_schmidt_rdm_and_mixed_classification_boundaries():
    """Test B: Bell state |Phi+> -> Schmidt coeffs (1/sqrt2, 1/sqrt2), rank 2, rho_A = I/2, S = ln(2)."""
    bell, hs = TensorHilbertEngine.bell_state("phi_plus")
    assert math.isclose(float(np.linalg.norm(bell)), 1.0, abs_tol=1e-15)

    sch = EntanglementAnalyzer.schmidt_decomposition(bell, hs, subsystem_a=["A"])
    assert sch.schmidt_rank == 2 and not sch.is_separable
    np.testing.assert_allclose(sch.schmidt_coefficients, [1.0 / math.sqrt(2.0)] * 2, atol=1e-14)
    np.testing.assert_allclose(sch.reduced_eigenvalues, [0.5, 0.5], atol=1e-14)
    assert math.isclose(sch.von_neumann_entropy_nats, math.log(2.0), rel_tol=1e-13)
    assert math.isclose(sch.von_neumann_entropy_bits, 1.0, rel_tol=1e-13)
    assert sch.reconstruction_error < 1e-14

    rdm_a = SubsystemReductionEngine.reduce_pure_state(bell, hs, keep=["A"])
    assert rdm_a.is_valid
    np.testing.assert_allclose(rdm_a.density_matrix, 0.5 * np.eye(2), atol=1e-14)
    assert math.isclose(rdm_a.von_neumann_entropy_nats, math.log(2.0), rel_tol=1e-13)

    # Mixed separable classical mixture 0.5|00><00| + 0.5|11><11| has S(rho_A) = ln(2) yet IS separable!
    rho_sep = np.diag([0.5, 0.0, 0.0, 0.5]).astype(np.complex128)
    rep_sep = EntanglementAnalyzer.analyze_bipartite(rho_sep, hs, subsystem_a=["A"])
    assert not rep_sep.is_pure_global
    assert rep_sep.classification == EntanglementClass.SEPARABLE_MIXED
    assert math.isclose(rep_sep.von_neumann_entropy_nats, math.log(2.0), rel_tol=1e-13)

    # Werner state p |Phi+><Phi+| + (1-p) I/4 is entangled for p = 0.8 (> 1/3)
    rho_werner = 0.8 * np.outer(bell, np.conj(bell)) + 0.2 * 0.25 * np.eye(4)
    rep_w = EntanglementAnalyzer.analyze_bipartite(rho_werner, hs, subsystem_a=["A"])
    assert rep_w.classification == EntanglementClass.ENTANGLED_MIXED_NPT
    assert rep_w.negativity is not None and rep_w.negativity > 0.0

    # Higher-dimensional (3x3) PPT mixed state is honestly reported as MIXED_PPT_UNCLASSIFIED
    hs_33 = HilbertSpace.from_dims([3, 3], names=["A", "B"])
    rho_max_mix = np.eye(9, dtype=np.complex128) / 9.0
    rep_33 = EntanglementAnalyzer.analyze_bipartite(rho_max_mix, hs_33, subsystem_a=["A"])
    assert rep_33.classification == EntanglementClass.MIXED_PPT_UNCLASSIFIED


def test_c_d_composite_and_matrix_free_operators_plus_eigsh():
    """Tests C & D: sigma_z (x) I explicit vs sparse vs matrix-free, complex operators, matrix-free eigsh."""
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    eye2 = np.eye(2, dtype=np.complex128)

    hs2 = HilbertSpace.qubit("A") @ HilbertSpace.qubit("B")
    op_dense = TensorProductEngine.dense_matrix_kron(sz, eye2)
    op_sparse = TensorProductEngine.sparse_matrix_kron(sz, eye2)
    op_mf = MatrixFreeOperator.from_local(hs2, "A", sz, name="Sz_A")

    rng = np.random.default_rng(101)
    psi = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    psi /= np.linalg.norm(psi)
    np.testing.assert_allclose(op_mf.apply(psi), op_dense @ psi, atol=1e-14)
    np.testing.assert_allclose(op_sparse @ psi, op_dense @ psi, atol=1e-14)

    # 3-qubit complex Heisenberg-like matrix-free Hamiltonian vs explicit dense diagonalization
    hs3 = HilbertSpace.from_dims([2, 2, 2], names=["q0", "q1", "q2"])
    terms = [
        LocalTensorTerm.product_term([("q0", sx), ("q1", sx)], coefficient=1.0),
        LocalTensorTerm.product_term([("q0", sy), ("q1", sy)], coefficient=1.0),
        LocalTensorTerm.product_term([("q0", sz), ("q1", sz)], coefficient=0.7),
        LocalTensorTerm.product_term([("q1", sz), ("q2", sz)], coefficient=0.5),
        LocalTensorTerm.single_site("q2", sx, coefficient=0.4),
    ]
    h_mf = MatrixFreeHamiltonian(hs3, terms=terms, name="Heisenberg3")
    h_dense = h_mf.to_dense()
    h_sparse = h_mf.to_sparse()

    psi3 = rng.standard_normal(8) + 1j * rng.standard_normal(8)
    psi3 /= np.linalg.norm(psi3)
    np.testing.assert_allclose(h_mf.apply(psi3), h_dense @ psi3, atol=1e-13)
    np.testing.assert_allclose(h_sparse @ psi3, h_dense @ psi3, atol=1e-13)

    evals_mf, evecs_mf, res_mf = h_mf.solve_lowest(k=3)
    evals_exact = np.linalg.eigvalsh(h_dense)[:3]
    np.testing.assert_allclose(evals_mf, evals_exact, atol=1e-10)
    assert np.max(res_mf) < 1e-10


def test_e_f_partial_trace_permutations_and_tensor_contractions():
    """Tests E & F: Multi-subsystem partial trace, axis permutation consistency, tensor contractions."""
    hs = HilbertSpace.from_dims([2, 3, 2], names=["A", "B", "C"])
    rng = np.random.default_rng(55)
    psi = rng.standard_normal(12) + 1j * rng.standard_normal(12)
    psi /= np.linalg.norm(psi)
    rho_full = np.outer(psi, np.conj(psi))

    # Independent reference partial trace over B (axis 1) keeping (A, C)
    psi_t = psi.reshape(2, 3, 2)
    rho_ac_ref = np.einsum("ijk,ljm->iklm", psi_t, np.conj(psi_t)).reshape(4, 4)

    r_pure = SubsystemReductionEngine.reduce_pure_state(psi, hs, keep=["A", "C"])
    r_mixed = SubsystemReductionEngine.reduce_density_matrix(rho_full, hs, trace_out=["B"])
    assert r_pure.is_valid and r_mixed.is_valid
    np.testing.assert_allclose(r_pure.density_matrix, rho_ac_ref, atol=1e-14)
    np.testing.assert_allclose(r_mixed.density_matrix, rho_ac_ref, atol=1e-14)

    # Subsystem reordering (C, A) vs manual transpose of (A, C)
    r_ca = SubsystemReductionEngine.reduce_pure_state(psi, hs, keep=["C", "A"])
    rho_ca_ref = np.einsum("ijk,ljm->kiml", psi_t, np.conj(psi_t)).reshape(4, 4)
    np.testing.assert_allclose(r_ca.density_matrix, rho_ca_ref, atol=1e-14)

    # State & operator permutation invariance: <Psi'|O'|Psi'> == <Psi|O|Psi>
    op_rand = rng.standard_normal((12, 12)) + 1j * rng.standard_normal((12, 12))
    psi_p, hs_p = permute_state_tensor(psi, hs, ["C", "A", "B"])
    op_p, _ = permute_operator_axes(op_rand, hs, ["C", "A", "B"])
    assert hs_p.dims == (2, 2, 3)
    assert np.isclose(np.vdot(psi_p, op_p @ psi_p), np.vdot(psi, op_rand @ psi), atol=1e-13)

    # TensorContractionEngine matches matrix multiplication
    a = rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))
    b = rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))
    np.testing.assert_allclose(TensorContractionEngine.contract(a, b, axes_a=1, axes_b=0), a @ b, atol=1e-14)
    np.testing.assert_allclose(TensorContractionEngine.einsum_contract("ij,jk->ik", a, b), a @ b, atol=1e-14)


def test_g_h_tensor_train_memory_guards_benchmarks_and_backward_compatibility():
    """Tests G & H: TensorTrain exact/truncated reconstruction, memory guards, benchmarks, Milestones 1-36 compat."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Test G1: 5-qubit GHZ state has exact bond dimension 2
    hs5 = HilbertSpace.from_dims([2] * 5, names=[f"q{i}" for i in range(5)])
    ghz = np.zeros(32, dtype=np.complex128)
    ghz[0] = ghz[-1] = 1.0 / math.sqrt(2.0)
    tt, rep = TensorTrain.from_state_vector(ghz, hs5, tol=1e-12)
    abs_err, rel_err = tt.reconstruction_error(ghz)
    assert rep.max_bond_dim_used == 2
    assert abs_err < 1e-13 and rel_err < 1e-13
    assert math.isclose(tt.norm(), 1.0, abs_tol=1e-13)

    # Local MPS expectation <Z_0> == 0 on GHZ without full reconstruction
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    assert abs(tt.local_expectation("q0", sz)) < 1e-13

    # Test G2: Truncated random state honors Frobenius truncation error bound
    rng = np.random.default_rng(77)
    rand_psi = rng.standard_normal(32) + 1j * rng.standard_normal(32)
    rand_psi /= np.linalg.norm(rand_psi)
    tt_trunc, rep_t = TensorTrain.from_state_vector(rand_psi, hs5, tol=1e-12, max_bond_dim=2)
    err_trunc, _ = tt_trunc.reconstruction_error(rand_psi)
    assert rep_t.max_bond_dim_used <= 2
    assert err_trunc <= rep_t.truncation_error_bound + 1e-12

    # Test H: Memory safeguards reject unsafe dense and state allocations before allocating
    tiny_policy = MemoryPolicy(max_total_dim=1024, max_state_bytes=16_384, max_dense_matrix_bytes=4_096)
    with pytest.raises(ResourceLimitError):
        MemoryEstimator.check_state_allocation([2] * 12, policy=tiny_policy)  # dim=4096 > 1024
    with pytest.raises(ResourceLimitError):
        TensorProductEngine.dense_matrix_kron(np.eye(8), np.eye(8), policy=tiny_policy)  # 64x64*16 = 64 KiB > 4 KiB

    # Smoke-test runnable benchmark suite (small sizes for fast CI)
    recs = TensorHilbertBenchmarkSuite.benchmark_kronecker_and_application(qubit_counts=(4,))
    assert len(recs) >= 2 and all(r.numerical_error < 1e-12 for r in recs)

    # Bridge with Milestone 36 MultiParticleState + Backward Compatibility (Milestones 1-36)
    mp_hs = MultiParticleHilbertSpace([QuantumParticle("A", spin="1/2"), QuantumParticle("B", spin="1/2")])
    mp_bell = MultiParticleState.superposition(
        [MultiParticleState.basis_state(mp_hs, (0, 0)), MultiParticleState.basis_state(mp_hs, (1, 1))],
        [1.0, 1.0]
    )
    vec_b, hs_b = TensorHilbertEngine.from_multiparticle_state(mp_bell)
    assert EntanglementAnalyzer.schmidt_decomposition(vec_b, hs_b, ["A"]).schmidt_rank == 2

    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45).energies[0] - 1.5) < 1e-3
    sp_ops = QuantumSpinEngine.spin_system("1/2")
    assert QuantumSpinEngine.algebra.validate_algebra(sp_ops.S_x, sp_ops.S_y, sp_ops.S_z, sp_ops.S_squared).passed
    assert len(MagneticZeemanEngine.solve_spin_zeeman(1.0).energies) == 2
    assert math.isclose(HydrogenAtom(Z=1, use_reduced_mass=False).energy(1, unit="hartree"), -0.5, rel_tol=1e-14)
    assert FineStructureEngine(Z=1).state(2, 1, "3/2").corrected_energy > FineStructureEngine(Z=1).state(2, 1, "1/2").corrected_energy
    assert QuantumScatteringSystem(QuantumScatteringEngine.free_potential(), energy=2.0).solve(l_max=2).total_cross_section() < 1e-10
