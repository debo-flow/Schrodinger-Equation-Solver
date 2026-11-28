import json
import math
import pytest
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials.models import HarmonicOscillator, InfiniteSquareWell
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.coupled import CoupledPotential, CoupledQuantumSystem
from schrodinger.wavepackets import GaussianWavepacketGenerator

from schrodinger.quantum_info import (
    DensityMatrix,
    DensityMatrixBuilder,
    QuantumStateValidator,
    QuantumState,
    QuantumPurityAnalyzer,
    QuantumEntropyAnalyzer,
    DensityMatrixObservables,
    QuantumCoherenceAnalyzer,
    PartialTraceEngine,
    SchmidtDecompositionEngine,
    EntanglementAnalyzer,
    QuantumFidelityAnalyzer,
    UnitaryOperator,
    KrausOperatorEngine,
    QuantumChannel,
    DensityEvolutionConfig,
    DensityMatrixEvolution,
    QuantumInformationEngine
)


def test_pure_and_mixed_density_matrix_construction_and_validation():
    """Tests 1, 2, 3, 4, 5: Pure/mixed construction & Hermiticity, PSD, unit-trace checks."""
    ket = np.array([1.0, 1j], dtype=np.complex128) / math.sqrt(2.0)
    rho_pure = DensityMatrix.from_state_vector(ket)
    val_pure = rho_pure.validate()
    assert val_pure.is_valid is True
    assert val_pure.is_hermitian is True
    assert val_pure.is_positive_semidefinite is True
    assert val_pure.has_unit_trace is True

    # Mixed state: 0.7 |0><0| + 0.3 |1><1|
    rho_mixed = DensityMatrix.from_ensemble([[1.0, 0.0], [0.0, 1.0]], [0.7, 0.3])
    assert rho_mixed.is_valid is True
    np.testing.assert_allclose(np.diag(rho_mixed.matrix), [0.7, 0.3])

    # Convex algebraic combination via scalar multiplication and addition
    rho_0 = DensityMatrix.from_state_vector([1.0, 0.0])
    rho_1 = DensityMatrix.from_state_vector([0.0, 1.0])
    rho_combo = 0.7 * rho_0 + 0.3 * rho_1
    assert rho_combo.is_valid is True
    np.testing.assert_allclose(rho_combo.matrix, rho_mixed.matrix)

    # Test 3: Non-Hermitian rejection
    with pytest.raises(ValueError, match="Hermiticity violated"):
        DensityMatrix([[0.5, 0.3], [0.1, 0.5]])

    # Test 4: Negative eigenvalue (non-PSD) rejection
    with pytest.raises(ValueError, match="Positive semidefiniteness violated"):
        DensityMatrix([[1.2, 0.0], [0.0, -0.2]])

    # Test 5: Non-unit trace rejection
    with pytest.raises(ValueError, match="Unit trace violated"):
        DensityMatrix([[0.6, 0.0], [0.0, 0.6]])

    # Unnormalized intermediate (0.5 * rho_0) must never pass physical analyzers
    with pytest.raises(ValueError, match="Unit trace violated"):
        QuantumPurityAnalyzer.purity(0.5 * rho_0)


def test_purity_and_entropies():
    """Tests 6, 7, 8, 9, 10: Pure/mixed purity, von Neumann, linear, and Rényi entropies."""
    # Pure state: purity = 1, all entropies = 0
    rho_pure = DensityMatrix.from_state_vector([1.0, 0.0, 0.0])
    p_pure = QuantumPurityAnalyzer.analyze(rho_pure)
    assert p_pure.is_pure is True
    assert p_pure.classification == "pure"
    assert np.isclose(p_pure.purity, 1.0, atol=1e-12)
    assert p_pure.rank == 1

    e_pure = QuantumEntropyAnalyzer.analyze(rho_pure, base=2.0)
    assert np.isclose(e_pure.von_neumann_entropy, 0.0, atol=1e-12)
    assert np.isclose(e_pure.linear_entropy, 0.0, atol=1e-12)
    assert np.isclose(e_pure.renyi_entropies[2.0], 0.0, atol=1e-12)
    assert e_pure.bounds_valid is True

    # Maximally mixed d=4 state: purity = 1/4, S_2 = 2 bits, S_L = 3/4
    rho_mm = DensityMatrix.maximally_mixed(4)
    p_mm = QuantumPurityAnalyzer.analyze(rho_mm)
    assert p_mm.is_pure is False
    assert p_mm.is_maximally_mixed is True
    assert np.isclose(p_mm.purity, 0.25, atol=1e-12)
    assert p_mm.rank == 4

    e_mm = QuantumEntropyAnalyzer.analyze(rho_mm, base=2.0, renyi_alphas=(0.5, 1.0, 2.0))
    assert np.isclose(e_mm.von_neumann_entropy, 2.0, atol=1e-12)
    assert np.isclose(e_mm.linear_entropy, 0.75, atol=1e-12)
    assert np.isclose(e_mm.normalized_linear_entropy, 1.0, atol=1e-12)
    assert np.isclose(e_mm.renyi_entropies[0.5], 2.0, atol=1e-12)
    assert np.isclose(e_mm.renyi_entropies[2.0], 2.0, atol=1e-12)

    # Non-uniform binary mixture (0.25, 0.75):
    # S_vN = -0.25 log2(0.25) - 0.75 log2(0.75), S_2 = -log2(0.25^2 + 0.75^2)
    rho_bin = DensityMatrix.from_ensemble([[1.0, 0.0], [0.0, 1.0]], [0.25, 0.75])
    expected_vn = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
    expected_r2 = -math.log2(0.25 ** 2 + 0.75 ** 2)
    assert np.isclose(QuantumEntropyAnalyzer.von_neumann_entropy(rho_bin, base=2.0), expected_vn, atol=1e-12)
    assert np.isclose(QuantumEntropyAnalyzer.renyi_entropy(rho_bin, alpha=2.0, base=2.0), expected_r2, atol=1e-12)
    assert np.isclose(QuantumEntropyAnalyzer.von_neumann_entropy(rho_bin, base=math.e), expected_vn * math.log(2.0), atol=1e-12)


def test_quantum_coherence_and_basis_dependence():
    """Test 11: l1-norm coherence, relative entropy of coherence, and basis dependence."""
    plus = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_plus = DensityMatrix.from_state_vector(plus)
    rho_zero = DensityMatrix.from_state_vector([1.0, 0.0])

    # In computational basis {|0>, |1>}: |+> has C_l1 = 1.0, |0> has C_l1 = 0.0
    rep_plus = QuantumCoherenceAnalyzer.analyze(rho_plus)
    rep_zero = QuantumCoherenceAnalyzer.analyze(rho_zero)
    assert rep_plus.is_coherent is True
    assert np.isclose(rep_plus.l1_norm_coherence, 1.0, atol=1e-12)
    assert np.isclose(rep_plus.relative_entropy_coherence, 1.0, atol=1e-12)
    assert rep_zero.is_coherent is False
    assert np.isclose(rep_zero.l1_norm_coherence, 0.0, atol=1e-12)

    # Rotate to Hadamard basis {|+>, |->}: |+> becomes incoherent (C_l1 = 0) and |0> becomes coherent (C_l1 = 1)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    assert np.isclose(QuantumCoherenceAnalyzer.l1_norm_coherence(rho_plus, basis_unitary=hadamard), 0.0, atol=1e-12)
    assert np.isclose(QuantumCoherenceAnalyzer.l1_norm_coherence(rho_zero, basis_unitary=hadamard), 1.0, atol=1e-12)


def test_partial_trace_schmidt_and_entanglement():
    """Tests 12, 13, 14: Partial trace, Bell-state entanglement entropy, Schmidt decomposition, mixed caveat."""
    # 1. Product state |0> (x) |+> -> reduced states are pure, Schmidt rank = 1, S = 0
    prod = EntanglementAnalyzer.product_state([1.0, 0.0], [1.0, 1.0])
    rep_prod = EntanglementAnalyzer.analyze_bipartite(prod, dim_a=2, dim_b=2, base=2.0)
    assert rep_prod.is_entangled is False
    assert rep_prod.schmidt is not None and rep_prod.schmidt.schmidt_rank == 1
    assert np.isclose(rep_prod.entanglement_entropy, 0.0, atol=1e-12)
    assert np.isclose(QuantumPurityAnalyzer.purity(rep_prod.reduced_rho_a), 1.0, atol=1e-12)

    # 2. Bell state |Phi+> -> reduced states are I/2, Schmidt rank = 2, S = 1 bit
    bell = EntanglementAnalyzer.bell_state("phi+")
    rep_bell = EntanglementAnalyzer.analyze_bipartite(bell, dim_a=2, dim_b=2, base=2.0)
    assert rep_bell.is_entangled is True
    assert rep_bell.schmidt is not None
    assert rep_bell.schmidt.schmidt_rank == 2
    np.testing.assert_allclose(rep_bell.schmidt.schmidt_coefficients, [1 / math.sqrt(2), 1 / math.sqrt(2)], atol=1e-12)
    assert np.isclose(rep_bell.entanglement_entropy, 1.0, atol=1e-12)
    np.testing.assert_allclose(rep_bell.reduced_rho_a.matrix, 0.5 * np.eye(2), atol=1e-12)

    # 3. Non-maximal pure entangled state: cos(theta)|00> + sin(theta)|11>
    theta = math.pi / 6.0  # cos^2 = 0.75, sin^2 = 0.25
    psi_part = np.array([math.cos(theta), 0.0, 0.0, math.sin(theta)], dtype=np.complex128)
    sch = SchmidtDecompositionEngine.decompose(psi_part, dim_a=2, dim_b=2, entropy_base=2.0)
    assert sch.schmidt_rank == 2
    assert sch.reconstruction_error < 1e-14
    np.testing.assert_allclose(sch.schmidt_coefficients, [math.cos(theta), math.sin(theta)], atol=1e-12)

    # 4. Three-qubit GHZ state partial trace over subsystem 2 -> classically correlated 2-qubit state
    ghz = np.zeros(8, dtype=np.complex128)
    ghz[0] = ghz[7] = 1.0 / math.sqrt(2.0)
    rho_ghz = DensityMatrix.from_state_vector(ghz, subsystem_dims=(2, 2, 2))
    rho_01 = PartialTraceEngine.partial_trace(rho_ghz, trace_out=[2])
    expected_01 = np.diag([0.5, 0.0, 0.0, 0.5])
    np.testing.assert_allclose(rho_01.matrix, expected_01, atol=1e-12)

    # 5. Mixed classically correlated state rho_01: subsystem entropy is 1 bit, but must NOT claim entanglement
    rep_mixed = EntanglementAnalyzer.analyze_bipartite(rho_01, dim_a=2, dim_b=2, base=2.0)
    assert rep_mixed.is_global_state_pure is False
    assert np.isclose(rep_mixed.subsystem_a_entropy, 1.0, atol=1e-12)
    assert rep_mixed.is_entangled is None
    assert rep_mixed.schmidt is None


def test_fidelity_and_distance_measures():
    """Tests 15, 16, 17: Pure fidelity, mixed Uhlmann fidelity, trace & Hilbert-Schmidt distances."""
    s0 = QuantumState.from_ket([1.0, 0.0])
    s1 = QuantumState.from_ket([0.0, 1.0])
    s_plus = QuantumState.from_ket([1.0, 1.0])

    # Pure-state fidelity
    assert np.isclose(QuantumFidelityAnalyzer.fidelity(s0, s0), 1.0, atol=1e-12)
    assert np.isclose(QuantumFidelityAnalyzer.fidelity(s0, s1), 0.0, atol=1e-12)
    assert np.isclose(QuantumFidelityAnalyzer.fidelity(s0, s_plus), 0.5, atol=1e-12)

    # Mixed-state fidelity for commuting diagonal states: (sum sqrt(p_i q_i))^2
    rho_a = DensityMatrix(np.diag([0.8, 0.2]))
    rho_b = DensityMatrix(np.diag([0.3, 0.7]))
    expected_fid = (math.sqrt(0.8 * 0.3) + math.sqrt(0.2 * 0.7)) ** 2
    expected_tr = 0.5 * (abs(0.8 - 0.3) + abs(0.2 - 0.7))

    comp = QuantumFidelityAnalyzer.compare(rho_a, rho_b)
    assert np.isclose(comp.fidelity, expected_fid, atol=1e-10)
    assert np.isclose(comp.trace_distance, expected_tr, atol=1e-10)
    assert comp.fuchs_van_de_graaf_satisfied is True
    # Symmetry check
    assert np.isclose(QuantumFidelityAnalyzer.mixed_state_fidelity(rho_b, rho_a), expected_fid, atol=1e-10)


def test_unitary_and_kraus_quantum_channels():
    """Tests 19, 20, 21: Unitary ops, Kraus completeness, trace preservation, positivity."""
    # Valid unitary (Hadamard)
    h_gate = UnitaryOperator(np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0), name="Hadamard")
    rho_0 = DensityMatrix.from_state_vector([1.0, 0.0])
    rho_plus = h_gate.apply(rho_0)
    assert np.isclose(QuantumCoherenceAnalyzer.l1_norm_coherence(rho_plus), 1.0, atol=1e-12)

    # Invalid non-unitary rejected
    with pytest.raises(ValueError, match="not unitary"):
        UnitaryOperator([[1.0, 1.0], [0.0, 1.0]])

    # Invalid incomplete Kraus set rejected
    with pytest.raises(ValueError, match="failed Kraus completeness"):
        QuantumChannel([0.5 * np.eye(2)], name="Incomplete")

    # Benchmark channels: bit-flip, phase-flip, depolarizing, amplitude damping
    rho_test = DensityMatrix.from_state_vector([math.sqrt(0.3), math.sqrt(0.7) * 1j])
    for chan in [
        QuantumChannel.bit_flip(0.25),
        QuantumChannel.phase_flip(0.4),
        QuantumChannel.depolarizing(0.3),
        QuantumChannel.amplitude_damping(0.5)
    ]:
        assert chan.completeness_report.is_trace_preserving is True
        app = chan.apply_with_report(rho_test)
        assert app.trace_preserved is True
        assert app.positivity_preserved is True
        assert app.validation.is_valid is True

    # Full amplitude damping (gamma = 1) maps |1><1| cleanly to |0><0|
    rho_1 = DensityMatrix.from_state_vector([0.0, 1.0])
    decayed = QuantumChannel.amplitude_damping(1.0).apply(rho_1)
    np.testing.assert_allclose(decayed.matrix, rho_0.matrix, atol=1e-12)

    # Full depolarizing (p = 1) maps any qubit state to maximally mixed I/2
    depol = QuantumChannel.depolarizing(1.0).apply(rho_test)
    np.testing.assert_allclose(depol.matrix, 0.5 * np.eye(2), atol=1e-12)


def test_density_matrix_observables_and_coupled_channel_integration():
    """Verify Tr(rho A) matches Wavefunction observables and coupled state spatial partial trace."""
    grid = SpatialGrid(x_min=-6.0, x_max=6.0, points=120, boundary_condition=BoundaryCondition.DIRICHLET)
    ho = HarmonicOscillator(mass=1.0, omega=1.0)
    opt = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False))
    wfs = opt.solve_system(grid, ho, num_eigenvalues=2).wavefunctions

    # Ground-state density matrix on interior grid
    rho_g = DensityMatrix.from_wavefunction(wfs[0], grid=grid, interior_only=True)
    exp_e = DensityMatrixObservables.energy_expectation(rho_g, grid, ho, mass=1.0, hbar=1.0)
    exp_x = DensityMatrixObservables.position_expectation(rho_g, grid)
    var_x = DensityMatrixObservables.position_variance(rho_g, grid)
    exp_p = DensityMatrixObservables.momentum_expectation(rho_g, grid)

    assert np.isclose(exp_e, wfs[0].energy, atol=1e-5)
    assert np.isclose(exp_x, 0.0, atol=1e-4)
    assert np.isclose(var_x, 0.5, atol=1e-2)
    assert np.isclose(exp_p, 0.0, atol=1e-4)

    # Coupled 2-channel integration: partial trace over spatial points yields 2x2 channel density matrix
    well = InfiniteSquareWell(width=math.pi, center=0.5 * math.pi)
    c_grid = SpatialGrid(x_min=0.0, x_max=math.pi, points=60, boundary_condition=BoundaryCondition.DIRICHLET)
    c_sys = CoupledQuantumSystem.from_channels(c_grid, [well, well], couplings={(0, 1): 0.2})
    c_res = c_sys.solve_eigenstates(num_eigenvalues=1)

    rho_full = DensityMatrix.from_multi_component(c_res.eigenstates[0], grid=c_grid, interior_only=True)
    rho_channel = PartialTraceEngine.partial_trace(rho_full, trace_out=[1])
    assert rho_channel.dimension == 2
    np.testing.assert_allclose(np.real(np.diag(rho_channel.matrix)), [0.5, 0.5], atol=1e-4)


def test_unitary_density_matrix_evolution_and_wavefunction_equivalence():
    """Test 18: Unitary von Neumann evolution (static & time-dependent) matches TDSE wavefunction evolution."""
    # 1. Exact qubit Larmor precession under H = (omega/2) * Z: coherence oscillates in phase, purity invariant
    omega = 2.0
    h_qubit = 0.5 * omega * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    rho_plus = DensityMatrix.from_state_vector([1.0, 1.0])

    cfg_u = DensityEvolutionConfig(t_end=math.pi / 2.0, dt=1e-2, method="unitary_propagator")
    res_u = DensityMatrixEvolution.propagate(rho_plus, h_qubit, config=cfg_u)
    assert res_u.conservation_verified is True
    assert res_u.max_trace_error < 1e-12
    assert res_u.max_purity_drift < 1e-12
    # After t = pi / omega = pi/2, |+> evolves to |-> (off-diagonal element flips from +0.5 to -0.5)
    assert np.isclose(res_u.final_state.matrix[0, 1], -0.5, atol=1e-10)

    # Cross-check with RK4 commutator integrator on time-dependent Hamiltonian
    def h_td(t: float) -> np.ndarray:
        return 0.5 * np.array([[0.0, math.cos(t)], [math.cos(t), 0.0]], dtype=np.complex128)

    res_td_u = DensityMatrixEvolution.propagate(
        rho_plus, h_td, DensityEvolutionConfig(t_end=0.5, dt=5e-3, method="unitary_propagator")
    )
    res_td_rk = DensityMatrixEvolution.propagate(
        rho_plus, h_td, DensityEvolutionConfig(t_end=0.5, dt=5e-3, method="rk4_commutator")
    )
    assert res_td_u.conservation_verified is True
    assert res_td_rk.conservation_verified is True
    assert QuantumFidelityAnalyzer.trace_distance(res_td_u.final_state, res_td_rk.final_state) < 1e-5

    # 2. Pure spatial wavepacket evolution equivalence against Milestone 14 TDSE
    grid = SpatialGrid(x_min=-5.0, x_max=5.0, points=60, boundary_condition=BoundaryCondition.DIRICHLET)
    ho = HarmonicOscillator(mass=1.0, omega=1.0)
    init_wf = GaussianWavepacketGenerator.generate(
        grid, x0=0.8, sigma=0.7, k0=0.0, enforce_dirichlet_boundaries=True
    )
    comp = DensityMatrixEvolution.compare_with_wavefunction_evolution(
        initial_wf=init_wf, grid=grid, potential=ho, t_end=0.4, dt=5e-3, equivalence_tolerance=5e-3
    )
    assert comp.is_equivalent is True
    assert comp.final_fidelity > 0.999


def test_unified_quantum_information_engine_and_json_report(tmp_path):
    """Verify unified QuantumInformationEngine workflow and structured JSON report export."""
    bell = EntanglementAnalyzer.bell_state("psi-")
    ref_bell = EntanglementAnalyzer.bell_state("phi+")
    h_2q = np.diag([0.0, 1.0, 1.0, 2.0]).astype(np.complex128)
    pauli_zz = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)

    engine = QuantumInformationEngine(log_base=2.0)
    report = engine.analyze_state(
        state=bell,
        observables={"ZZ": pauli_zz},
        bipartite_dims=(2, 2),
        reference_state=ref_bell,
        evolution_hamiltonian=h_2q,
        evolution_config=DensityEvolutionConfig(t_end=0.5, dt=1e-2)
    )

    assert report.validation_passed is True
    assert report.state_classification == "pure"
    assert np.isclose(report.observable_expectations["ZZ"], -1.0, atol=1e-12)
    assert report.entanglement_info is not None and report.entanglement_info["is_entangled"] is True
    assert report.state_comparison_info is not None and np.isclose(report.state_comparison_info["fidelity"], 0.0, atol=1e-12)
    assert report.evolution_conservation_info is not None and report.evolution_conservation_info["conservation_verified"] is True

    out_path = tmp_path / "quantum_info_report.json"
    saved = report.export_json(out_path)
    assert saved.exists()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed["validation_passed"] is True
    assert parsed["entanglement_info"]["schmidt_rank"] == 2
