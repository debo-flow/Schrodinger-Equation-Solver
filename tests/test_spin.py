from fractions import Fraction
import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    RadialQuantumEngine,
    QuantumSpinEngine,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError,
    NormalizationError
)
from schrodinger.radial import HarmonicOscillator3DRadial, SphericalHarmonicEngine
from schrodinger.spin import (
    SpinQuantumNumber,
    QuantumSpinState,
    StateAnalyzer,
    PauliMatrices,
    AngularMomentumOperator,
    SpinOperators,
    OrbitalAngularMomentumOperators,
    AngularMomentumAlgebra,
    SpinMeasurementSimulator,
    ClebschGordanEngine,
    CombinedAngularMomentumSystem,
    SpinHamiltonian,
    SpinHamiltonianSolver
)
from schrodinger.spin.visualization import SpinVisualizationEngine


def test_a_spin_half_pauli_states_and_commutators():
    """Category A: Pauli matrices, S_z eigenvalues, spin-up/down, Bloch vector, and SU(2) commutators."""
    sx, sy, sz = PauliMatrices.all()
    np.testing.assert_allclose(sx, [[0, 1], [1, 0]])
    np.testing.assert_allclose(sy, [[0, -1j], [1j, 0]])
    np.testing.assert_allclose(sz, [[1, 0], [0, -1]])

    ops = SpinOperators(s="1/2", hbar=1.0)
    assert ops.dimension == 2
    np.testing.assert_allclose(ops.S_x.to_dense(), 0.5 * sx, atol=1e-14)
    np.testing.assert_allclose(ops.S_y.to_dense(), 0.5 * sy, atol=1e-14)
    np.testing.assert_allclose(ops.S_z.to_dense(), 0.5 * sz, atol=1e-14)
    np.testing.assert_allclose(ops.S_squared.to_dense(), 0.75 * np.eye(2), atol=1e-14)

    evals_z, _ = ops.S_z.eigensystem()
    np.testing.assert_allclose(np.sort(evals_z), [-0.5, 0.5], atol=1e-14)

    up = QuantumSpinState.spin_up()
    down = QuantumSpinState.spin_down()
    assert up.is_orthogonal_to(down)
    assert StateAnalyzer.verify_eigenstate(up, ops.S_z, expected_eigenvalue=0.5)[0]
    assert StateAnalyzer.verify_eigenstate(down, ops.S_z, expected_eigenvalue=-0.5)[0]
    np.testing.assert_allclose(up.bloch_vector(), [0.0, 0.0, 1.0], atol=1e-14)

    # Commutators & anticommutator check {sigma_x, sigma_y} = 0
    rep = AngularMomentumAlgebra.validate_algebra(ops.S_x, ops.S_y, ops.S_z, ops.S_squared, hbar=1.0)
    assert rep.passed is True
    ac = AngularMomentumAlgebra.anticommutator(ops.S_x, ops.S_y)
    np.testing.assert_allclose(ac.to_dense(), np.zeros((2, 2)), atol=1e-14)

    # Reject invalid spin quantum numbers
    for bad_s in (-0.5, 0.3, -1, True):
        with pytest.raises(InvalidPhysicalParameterError):
            SpinQuantumNumber(bad_s)
    with pytest.raises(InvalidPhysicalParameterError):
        SpinQuantumNumber("1/2", 0)  # Integer m_s invalid for half-integer s
    with pytest.raises(InvalidPhysicalParameterError):
        SpinQuantumNumber(1, 2)      # |m_s| > s


def test_b_spin_one_matrices_eigenvalues_and_ladders():
    """Category B: Exact 3x3 spin-1 matrices, S_z eigenvalues {-1, 0, +1}, and ladder behavior."""
    ops = SpinOperators(s=1, hbar=1.0)
    assert ops.dimension == 3
    inv_rt2 = 1.0 / math.sqrt(2.0)

    expected_sx = inv_rt2 * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
    expected_sy = inv_rt2 * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
    expected_sz = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)

    np.testing.assert_allclose(ops.S_x.to_dense(), expected_sx, atol=1e-14)
    np.testing.assert_allclose(ops.S_y.to_dense(), expected_sy, atol=1e-14)
    np.testing.assert_allclose(ops.S_z.to_dense(), expected_sz, atol=1e-14)
    np.testing.assert_allclose(ops.S_squared.to_dense(), 2.0 * np.eye(3), atol=1e-14)

    # Ladder checks: S_+ |1, 0> = sqrt(2) |1, +1>, S_+ |1, +1> = 0, S_- |1, 0> = sqrt(2) |1, -1>
    st_p1 = ops.basis_state(1)
    st_0 = ops.basis_state(0)
    st_m1 = ops.basis_state(-1)
    np.testing.assert_allclose(ops.S_plus.apply(st_0).vector, math.sqrt(2.0) * st_p1.vector, atol=1e-14)
    np.testing.assert_allclose(ops.S_plus.apply(st_p1).vector, np.zeros(3), atol=1e-14)
    np.testing.assert_allclose(ops.S_minus.apply(st_0).vector, math.sqrt(2.0) * st_m1.vector, atol=1e-14)


def test_c_d_orbital_angular_momentum_algebra_and_sparse_consistency():
    """Categories C & D: Orbital l=0, 1, 2, spherical harmonic consistency, SU(2) algebra, sparse mode."""
    # l = 0 trivial 1D space
    orb0 = OrbitalAngularMomentumOperators(l=0)
    assert orb0.dimension == 1
    assert orb0.L_squared.to_dense()[0, 0] == 0.0
    assert AngularMomentumAlgebra.validate_algebra(orb0.L_x, orb0.L_y, orb0.L_z, orb0.L_squared).passed

    # l = 1, 2 and non-unit hbar = 2.5
    for l_val in (1, 2):
        orb = OrbitalAngularMomentumOperators(l=l_val, hbar=2.5)
        assert orb.dimension == 2 * l_val + 1
        expected_l2 = (2.5 ** 2) * l_val * (l_val + 1)
        np.testing.assert_allclose(orb.L_squared.to_dense(), expected_l2 * np.eye(orb.dimension), atol=1e-12)
        assert AngularMomentumAlgebra.validate_algebra(orb.L_x, orb.L_y, orb.L_z, orb.L_squared, hbar=2.5).passed

        # Ladder relation check for m = 0 -> m = +1
        st0 = orb.basis_state(0)
        st1 = orb.basis_state(1)
        coeff = 2.5 * math.sqrt(l_val * (l_val + 1))
        np.testing.assert_allclose(orb.L_plus.apply(st0).vector, coeff * st1.vector, atol=1e-12)

    # Consistency with Milestone 30 SphericalHarmonicEngine
    orb1 = OrbitalAngularMomentumOperators(l=1)
    st_10 = orb1.basis_state(0)
    th = np.array([0.3, 1.1, 2.2])
    ph = np.array([0.5, 1.7, 4.0])
    np.testing.assert_allclose(
        orb1.evaluate_angular_wavefunction(st_10, th, ph),
        SphericalHarmonicEngine.evaluate(1, 0, th, ph),
        atol=1e-14
    )

    # Half-integer rejected for orbital l
    with pytest.raises(InvalidPhysicalParameterError):
        OrbitalAngularMomentumOperators(l=0.5)  # type: ignore[arg-type]

    # Sparse spin-3/2 matches dense algebra identically
    sp_sparse = SpinOperators(s="3/2", use_sparse=True)
    assert sp_sparse.S_x.is_sparse is True
    assert AngularMomentumAlgebra.validate_algebra(sp_sparse.S_x, sp_sparse.S_y, sp_sparse.S_z, sp_sparse.S_squared).passed


def test_e_quantum_states_analysis_and_directional_measurement():
    """Category E: Complex states, normalization, expectation/variance, arbitrary direction measurement, shots."""
    ops = SpinOperators(s="1/2", hbar=1.0)
    theta, phi = math.pi / 3.0, math.pi / 4.0
    psi = QuantumSpinState.from_bloch_angles(theta, phi)
    assert psi.is_normalized

    # Bloch direction n = (sin theta cos phi, sin theta sin phi, cos theta)
    n_vec = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))
    np.testing.assert_allclose(psi.bloch_vector(), n_vec, atol=1e-13)
    np.testing.assert_allclose(ops.expectation_vector(psi), 0.5 * np.array(n_vec), atol=1e-13)

    # Measuring along psi's own Bloch direction yields +1/2 with probability 1 and zero variance
    sim = SpinMeasurementSimulator(ops)
    res_n = sim.measure(psi, direction=n_vec)
    assert math.isclose(res_n.expected_value, 0.5, abs_tol=1e-12)
    assert res_n.variance < 1e-12
    assert math.isclose(res_n.total_probability, 1.0, abs_tol=1e-14)
    assert math.isclose(res_n.outcomes[-1].probability, 1.0, abs_tol=1e-12)

    # Measuring along z yields P(+1/2) = cos^2(theta/2) = 0.75, P(-1/2) = sin^2(theta/2) = 0.25
    res_z = sim.measure(psi, direction="z")
    assert math.isclose(res_z.outcomes[0].probability, 0.25, abs_tol=1e-12)
    assert math.isclose(res_z.outcomes[1].probability, 0.75, abs_tol=1e-12)
    assert math.isclose(res_z.expected_value, 0.5 * math.cos(theta), abs_tol=1e-12)

    # Reproducible seeded stochastic shot sampling stays separate from exact calculation
    s1 = sim.sample_measurements(psi, direction="z", num_shots=2000, seed=123)
    s2 = sim.sample_measurements(psi, direction="z", num_shots=2000, seed=123)
    assert s1.counts == s2.counts
    assert abs(s1.empirical_probabilities[1] - 0.75) < 0.04

    # Zero-norm state raises NormalizationError
    with pytest.raises(NormalizationError):
        QuantumSpinState([0.0, 0.0], j="1/2", normalize=True)


def test_f_combined_orbital_spin_and_clebsch_gordan():
    """Category F: Tensor-product J = L + S, Clebsch-Gordan exact values, selection rules, basis transforms."""
    # 1. Two spin-1/2 particles -> singlet (j=0) and triplet (j=1)
    assert math.isclose(ClebschGordanEngine.coefficient("1/2", "1/2", "1/2", "-1/2", 1, 0), 1.0 / math.sqrt(2.0), abs_tol=1e-14)
    assert math.isclose(ClebschGordanEngine.coefficient("1/2", "1/2", "1/2", "-1/2", 0, 0), 1.0 / math.sqrt(2.0), abs_tol=1e-14)
    assert math.isclose(ClebschGordanEngine.coefficient("1/2", "-1/2", "1/2", "1/2", 0, 0), -1.0 / math.sqrt(2.0), abs_tol=1e-14)

    # Selection rule violations return exact 0.0
    assert ClebschGordanEngine.coefficient(1, 1, "1/2", "1/2", "3/2", "1/2") == 0.0  # m1 + m2 != m
    assert ClebschGordanEngine.coefficient(1, 0, 1, 0, 3, 0) == 0.0                # j > j1 + j2

    # 2. Combined orbital l=1 and spin s=1/2 -> dim = 6, allowed j = {3/2, 1/2}
    ok_ortho, err_ortho = ClebschGordanEngine.validate_orthogonality(1, "1/2")
    assert ok_ortho and err_ortho < 1e-13

    comb = CombinedAngularMomentumSystem(l_or_j1=1, s_or_j2="1/2", hbar=1.0)
    assert comb.dimension == 6
    assert comb.allowed_j == (Fraction(3, 2), Fraction(1, 2))
    assert AngularMomentumAlgebra.validate_algebra(comb.J_x, comb.J_y, comb.J_z, comb.J_squared, hbar=1.0).passed

    # Exact CG value: <1, 0; 1/2, +1/2 | 3/2, +1/2> = sqrt(2/3), <1, 1; 1/2, -1/2 | 3/2, +1/2> = sqrt(1/3)
    assert math.isclose(ClebschGordanEngine.coefficient(1, 0, "1/2", "1/2", "3/2", "1/2"), math.sqrt(2.0 / 3.0), abs_tol=1e-14)
    assert math.isclose(ClebschGordanEngine.coefficient(1, 1, "1/2", "-1/2", "3/2", "1/2"), math.sqrt(1.0 / 3.0), abs_tol=1e-14)

    # Coupled state |j=3/2, m_j=+1/2> in uncoupled space is exact eigenstate of J^2 (15/4) and J_z (+1/2)
    st_32 = comb.coupled_state("3/2", "1/2", representation="uncoupled")
    is_j2, lam_j2, _ = StateAnalyzer.verify_eigenstate(st_32, comb.J_squared, expected_eigenvalue=3.75)
    is_jz, lam_jz, _ = StateAnalyzer.verify_eigenstate(st_32, comb.J_z, expected_eigenvalue=0.5)
    assert is_j2 and is_jz and math.isclose(lam_j2.real, 3.75, abs_tol=1e-13) and math.isclose(lam_jz.real, 0.5, abs_tol=1e-13)

    # C^T J^2 C is strictly diagonal with exact j(j+1) eigenvalues
    j2_coupled = comb.operator_in_coupled_basis(comb.J_squared).to_dense()
    expected_diag = np.array([3.75, 3.75, 3.75, 3.75, 0.75, 0.75])
    np.testing.assert_allclose(j2_coupled, np.diag(expected_diag), atol=1e-12)

    # Uncoupled <-> Coupled basis transformation round-trip
    u_state = comb.uncoupled_state(0, "1/2")
    c_state = comb.to_coupled_basis(u_state)
    roundtrip = comb.to_uncoupled_basis(c_state)
    np.testing.assert_allclose(roundtrip.vector, u_state.vector, atol=1e-13)
    # Verify uncoupled |1, 0>(x)|1/2, +1/2> has 2/3 probability in j=3/2 and 1/3 in j=1/2
    c_probs = c_state.basis_probabilities()
    assert math.isclose(c_probs["|j=3/2, m_j=1/2>"], 2.0 / 3.0, abs_tol=1e-13)
    assert math.isclose(c_probs["|j=1/2, m_j=1/2>"], 1.0 / 3.0, abs_tol=1e-13)


def test_g_spin_hamiltonians_visualization_and_backward_compatibility():
    """Category G + Visualization + Backward compatibility + v1.6.0 version check."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Reject non-Hermitian matrix
    with pytest.raises(HamiltonianConstructionError):
        SpinHamiltonian(np.array([[1.0, 2.0], [0.0, -1.0]], dtype=np.complex128))

    # Spin-independent spatial lift: diag([1.0, 3.0]) (x) I_2 -> doubly degenerate [1, 1, 3, 3]
    h_indep = SpinHamiltonian.spin_independent(np.diag([1.0, 3.0]), spin_dimension=2)
    res_ind = h_indep.solve()
    np.testing.assert_allclose(res_ind.energies, [1.0, 1.0, 3.0, 3.0], atol=1e-14)
    assert res_ind.max_residual < 1e-13

    # Operator-constructed spin-1/2 Hamiltonian: H = 3*S_x + 4*S_z -> eigenvalues +- (1/2)*sqrt(3^2 + 4^2) = +-2.5
    ops = QuantumSpinEngine.spin_system("1/2")
    h_spin = SpinHamiltonian.from_linear_combination([(3.0, ops.S_x), (4.0, ops.S_z)], name="H_tilted")
    res_spin = SpinHamiltonianSolver.solve(h_spin)
    np.testing.assert_allclose(res_spin.energies, [-2.5, 2.5], atol=1e-13)
    assert res_spin.max_residual < 1e-13

    # Visualization integration
    viz = SpinVisualizationEngine()
    psi_half = QuantumSpinState.from_bloch_angles(math.pi / 3.0, math.pi / 4.0)
    meas = QuantumSpinEngine.measure_spin(psi_half, direction=(1.0, 0.0, 1.0))
    comb = QuantumSpinEngine.combined_system(l=1, s="1/2")
    try:
        f1, _ = viz.plot_spin_expectation_vector(psi_half, backend="matplotlib")
        f2, _ = viz.plot_measurement_probabilities(meas, backend="matplotlib")
        f3, _ = viz.plot_state_distribution(psi_half, backend="matplotlib")
        f4, _ = viz.plot_combined_basis_comparison(comb, comb.uncoupled_state(0, "1/2"), backend="matplotlib")
        f5, _ = viz.plot_eigenvalue_spectrum(res_spin, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4, f5))
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility: v1.0-v1.5 solvers remain unaffected
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    rad_res = RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45)
    assert abs(rad_res.energies[0] - 1.5) < 1e-3
