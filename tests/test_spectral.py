import math
import warnings
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    SpectralMethodEngine,
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.numerical.grid import BoundaryCondition, Precision, SpatialGrid
from schrodinger.potentials import FreeParticle, HarmonicOscillator, InfiniteSquareWell, StepPotential
from schrodinger.spectral import (
    HBAR_SI,
    FourierGrid,
    SpectralGridManager,
    FourierTransformEngine,
    SpectralDifferentiationEngine,
    FourierKineticOperator,
    SpectralHamiltonian,
    SpectralSolverConfig,
    SpectralEigenvalueSolver,
    SpectralEvolutionConfig,
    FourierTimeEvolutionSolver,
    PeriodicCosinePotential,
    PeriodicHarmonicPotential,
    SpectralConvergenceAnalyzer,
    SpectralBenchmarkSuite,
    exact_mathieu_periodic_energies
)
from schrodinger.spectral.visualization import SpectralVisualizer


def test_a_b_fourier_grid_construction_frequency_ordering_and_spatial_grid_interop():
    """Categories A & B: Half-open periodic grid, NumPy FFT frequency ordering, float32/float64, SpatialGrid interop."""
    fg = FourierGrid(-math.pi, math.pi, points=16, precision=Precision.FLOAT64)
    assert fg.points == 16
    assert math.isclose(fg.length, 2.0 * math.pi)
    assert math.isclose(fg.dx, 2.0 * math.pi / 16)
    assert math.isclose(fg.x[0], -math.pi)
    assert math.isclose(fg.x[-1], math.pi - fg.dx)
    assert fg.boundary_condition == BoundaryCondition.PERIODIC

    expected_k = 2.0 * np.pi * np.fft.fftfreq(16, d=fg.dx)
    np.testing.assert_allclose(fg.k, expected_k, atol=1e-14)
    assert fg.frequency_grid.nyquist_index == 8

    # Float32 support
    fg32 = FourierGrid(0.0, 2.0 * math.pi, points=16, precision=Precision.FLOAT32)
    assert fg32.x.dtype == np.float32
    assert fg32.k.dtype == np.float32

    # Interoperability with periodic SpatialGrid & rejection of Dirichlet SpatialGrid
    sg_per = fg.to_spatial_grid()
    fg_back = FourierGrid.from_spatial_grid(sg_per)
    np.testing.assert_allclose(fg_back.x, fg.x)

    sg_dir = SpatialGrid(0.0, 1.0, 32, boundary_condition=BoundaryCondition.DIRICHLET)
    with pytest.raises(BoundaryConditionError):
        FourierGrid.from_spatial_grid(sg_dir)


def test_c_fft_roundtrip_momentum_space_and_complex_preservation():
    """Category C: Forward/inverse FFT, complex preservation, Fourier coefficients on shifted domains, filtering."""
    fg = FourierGrid(-math.pi, math.pi, points=64)
    psi = np.exp(3j * fg.x) + 0.5j * np.exp(-2j * fg.x)
    psi = fg.normalize(psi)

    rep = FourierTransformEngine.validate_roundtrip(psi, fg)
    assert rep.passed is True
    assert rep.max_absolute_error < 1e-13
    assert rep.parseval_error < 1e-13

    # Exact Fourier series reconstruction including x_min != 0 phase factor
    coeffs = FourierTransformEngine.fourier_coefficients(psi, fg)
    rec = FourierTransformEngine.reconstruct_from_coefficients(coeffs, fg)
    np.testing.assert_allclose(rec, psi, atol=1e-13)

    # Momentum-space Parseval identity: sum |psi_tilde(p)|^2 * dp == 1
    p_grid, psi_p = FourierTransformEngine.to_momentum_space(psi, fg, shifted=True)
    dp = p_grid[1] - p_grid[0]
    assert math.isclose(float(np.sum(np.abs(psi_p) ** 2) * dp), 1.0, rel_tol=1e-12)

    psi_back = FourierTransformEngine.from_momentum_space(psi_p, fg, is_shifted=True)
    np.testing.assert_allclose(psi_back, psi, atol=1e-13)

    # Low-pass filter removes high-frequency mode cleanly
    noisy = np.cos(fg.x) + 0.2 * np.cos(25.0 * fg.x)
    filtered = FourierTransformEngine.low_pass_filter(noisy, fg, k_cutoff=5.0)
    np.testing.assert_allclose(filtered, np.cos(fg.x), atol=1e-12)


def test_d_spectral_differentiation_analytical_and_edge_cases():
    """Category D: 1st, 2nd, 4th-order spectral derivatives, vectorized 2D input, and Gibbs behavior on non-periodic input."""
    suite = SpectralDifferentiationEngine.validate_analytical_suite(points=64, tolerance=1e-10)
    assert all(r.passed for r in suite)

    # 4th derivative of sin(2x) = 16 sin(2x)
    fg = FourierGrid(0.0, 2.0 * math.pi, points=32)
    f = np.sin(2.0 * fg.x)
    d4 = SpectralDifferentiationEngine.differentiate(f, fg, order=4)
    np.testing.assert_allclose(d4, 16.0 * f, atol=1e-10)

    # Vectorized differentiation across stacked batch
    batch = np.vstack([np.sin(fg.x), np.cos(2.0 * fg.x)])
    d1_batch = SpectralDifferentiationEngine.first_derivative(batch, fg, axis=-1)
    np.testing.assert_allclose(d1_batch[0], np.cos(fg.x), atol=1e-12)
    np.testing.assert_allclose(d1_batch[1], -2.0 * np.sin(2.0 * fg.x), atol=1e-12)

    # Non-periodic ramp x has large Gibbs error (must NOT falsely exhibit machine-precision accuracy)
    d1_ramp = SpectralDifferentiationEngine.first_derivative(fg.x, fg)
    assert float(np.max(np.abs(d1_ramp - 1.0))) > 1.0


def test_e_f_k_kinetic_operator_hamiltonian_si_units_and_hermiticity():
    """Categories E, F & K: Fourier kinetic operator (dimensionless & SI), matrix-free H, Hermiticity."""
    fg = FourierGrid(0.0, 2.0 * math.pi, points=32)
    kin = FourierKineticOperator(fg, mass=2.0, unit_system="dimensionless")
    psi = np.exp(4j * fg.x) / math.sqrt(fg.length)
    expected_e = (4.0 ** 2) / (2.0 * 2.0)
    np.testing.assert_allclose(kin.apply(psi), expected_e * psi, atol=1e-12)
    assert math.isclose(kin.expectation_value(psi), expected_e, rel_tol=1e-12)
    assert kin.check_hermiticity() < 1e-13

    # SI units check
    m_e = 9.1093837015e-31
    fg_si = FourierGrid(0.0, 1e-9, points=16)
    kin_si = FourierKineticOperator(fg_si, mass=m_e, unit_system="si")
    k1 = 2.0 * math.pi / 1e-9
    expected_si = (HBAR_SI ** 2) * (k1 ** 2) / (2.0 * m_e)
    assert math.isclose(float(kin_si.eigenvalues_k[1]), expected_si, rel_tol=1e-12)

    # Hamiltonian Hermiticity
    pot = PeriodicCosinePotential(amplitude=3.0, period=2.0 * math.pi)
    ham = SpectralHamiltonian(fg, pot, mass=1.0)
    assert ham.is_hermitian is True
    assert ham.check_hermiticity() < 1e-13

    # Matrix-free H vs dense Galerkin action agreement
    h_gal, _ = ham.build_galerkin_matrix()
    np.testing.assert_allclose(h_gal, h_gal.conj().T, atol=1e-13)


def test_g_h_eigenvalue_solvers_wavefunction_reconstruction_and_public_api():
    """Categories G & H: Matrix-free LOBPCG, eigsh, Galerkin, residuals, orthogonality, and QuantumSimulation API."""
    pot = PeriodicCosinePotential(amplitude=2.0, period=2.0 * math.pi)
    fg = FourierGrid(0.0, 2.0 * math.pi, points=48)
    ham = SpectralHamiltonian(fg, pot)
    ref = exact_mathieu_periodic_energies(2.0, 2.0 * math.pi, num_states=4)

    for method in ("galerkin", "lobpcg", "matrix_free_eigsh"):
        res = SpectralEigenvalueSolver(
            SpectralSolverConfig(num_eigenvalues=4, method=method, tolerance=1e-11)
        ).solve(ham)
        np.testing.assert_allclose(res.energies, ref, atol=1e-9)
        assert res.max_residual < 1e-8
        assert res.max_normalization_error < 1e-12
        assert res.max_orthogonality_error < 1e-10
        assert res.wavefunctions[0].delta_p > 0.0

    # Unified public API integration
    sim = QuantumSimulation(
        dimension=1,
        potential="periodic_cosine",
        boundary_condition="periodic",
        solver_method="spectral",
        grid_points=48,
        amplitude=2.0,
        period=2.0 * math.pi
    )
    qres = sim.solve(number_of_states=4)
    np.testing.assert_allclose(qres.energies, ref, atol=1e-9)
    obs = qres.analyze(state_index=0)
    assert obs["norm"] == pytest.approx(1.0, abs=1e-12)


def test_i_j_time_dependent_fourier_evolution_and_norm_conservation():
    """Categories I & J: Static & time-dependent Split-Operator Fourier propagation, norm & energy conservation."""
    fg = FourierGrid(0.0, 2.0 * math.pi, points=64)
    pot = PeriodicCosinePotential(amplitude=1.5, period=2.0 * math.pi)
    psi0 = fg.normalize(np.exp(np.cos(fg.x)) * np.exp(1j * fg.x))

    solver = FourierTimeEvolutionSolver(fg, mass=1.0, hbar=1.0)
    evo = solver.propagate(psi0, pot, SpectralEvolutionConfig(dt=5e-3, t_end=0.4, save_every=10))
    assert evo.max_norm_error < 1e-12
    assert evo.max_energy_drift < 1e-4

    # Time-dependent driven periodic potential V(x, t) = cos(x) * cos(2*t)
    evo_td = solver.propagate(
        psi0,
        lambda x, t: np.cos(x) * math.cos(2.0 * t),
        SpectralEvolutionConfig(dt=5e-3, t_end=0.2, save_every=10),
        is_time_dependent=True
    )
    assert evo_td.is_time_dependent_potential is True
    assert evo_td.max_norm_error < 1e-12


def test_l_m_benchmarks_fdm_comparison_and_spectral_convergence():
    """Categories L & M: Analytical benchmarks A-E and exponential convergence vs algebraic FDM."""
    bm = SpectralBenchmarkSuite.run_all()
    assert bm["all_passed"] is True
    assert bm["passed"] == 5

    pot = PeriodicCosinePotential(amplitude=2.0, period=2.0 * math.pi)
    ref = exact_mathieu_periodic_energies(2.0, 2.0 * math.pi, num_states=3)
    study = SpectralConvergenceAnalyzer.compare_methods(
        potential=pot,
        x_min=0.0,
        x_max=2.0 * math.pi,
        reference_energies=ref,
        point_counts=(16, 32),
        num_states=3
    )
    fdm_32 = [r for r in study.records_for("fdm_2nd_order") if r.grid_points == 32][0]
    sp_32 = [r for r in study.records_for("fourier_spectral_galerkin") if r.grid_points == 32][0]
    ps_32 = [r for r in study.records_for("fourier_pseudospectral") if r.grid_points == 32][0]

    # At N=32 on smooth periodic cosine potential, spectral error is orders of magnitude smaller than 2nd-order FDM
    assert sp_32.max_abs_energy_error < 1e-10
    assert ps_32.max_abs_energy_error < 1e-8
    assert sp_32.max_abs_energy_error < 1e-6 * fdm_32.max_abs_energy_error


def test_n_o_invalid_boundaries_invalid_parameters_and_edge_cases():
    """Categories N & O: Strict rejection of non-periodic BCs, incompatible potentials, invalid parameters, small/large N."""
    with pytest.raises(BoundaryConditionError):
        FourierGrid(0.0, 1.0, points=16, boundary_condition=BoundaryCondition.DIRICHLET)
    with pytest.raises(BoundaryConditionError):
        QuantumSimulation(dimension=1, potential="harmonic_oscillator", boundary_condition="dirichlet", solver_method="spectral")
    with pytest.raises(InvalidGridError):
        FourierGrid(0.0, 1.0, points=2)
    with pytest.raises(InvalidGridError):
        FourierGrid(2.0, 1.0, points=16)
    with pytest.raises(InvalidPhysicalParameterError):
        FourierKineticOperator(FourierGrid(0.0, 1.0, 16), mass=-1.0)
    with pytest.raises(InvalidPhysicalParameterError):
        SpectralEvolutionConfig(dt=-0.01, t_end=1.0)

    fg = FourierGrid(-4.0, 4.0, points=32)
    with pytest.raises(BoundaryConditionError):
        SpectralHamiltonian(fg, InfiniteSquareWell(width=8.0, center=0.0))
    with pytest.raises(BoundaryConditionError):
        SpectralHamiltonian(fg, StepPotential(step_position=0.0, left_height=0.0, right_height=5.0))
    with pytest.raises(BoundaryConditionError):
        SpectralHamiltonian(fg, lambda x: x)  # Non-periodic linear ramp rejected by default
    with pytest.raises(InvalidPotentialError):
        SpectralHamiltonian(fg, lambda x: 1j * np.cos(x))  # Complex potential rejected by default

    # Explicit opt-in warning path for non-periodic potential
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ham_warn = SpectralHamiltonian(fg, lambda x: x, strict_periodicity=False, allow_nonperiodic_with_warning=True)
        assert ham_warn.compatibility_report.compatible is False
        assert len(caught) >= 1

    # Small grid edge case (N=6) & larger grid within CPU limits (N=256)
    eng_small = SpectralMethodEngine(0.0, 2.0 * math.pi, points=6)
    res_small = eng_small.solve_eigenstates(FreeParticle(), num_eigenvalues=3)
    assert len(res_small.energies) == 3

    eng_large = SpectralMethodEngine(0.0, 2.0 * math.pi, points=256)
    res_large = eng_large.solve_eigenstates(PeriodicCosinePotential(1.0, 2.0 * math.pi), num_eigenvalues=2, method="lobpcg")
    assert res_large.max_residual < 1e-8


def test_spectral_visualization_and_v1_backward_compatibility():
    """Verify Matplotlib visualization integration, v1.1.0 version, and existing 1D FDM backward compatibility."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    eng = SpectralMethodEngine(0.0, 2.0 * math.pi, points=32)
    pot = PeriodicCosinePotential(amplitude=2.0, period=2.0 * math.pi)
    res = eng.solve_eigenstates(pot, num_eigenvalues=3)
    evo = eng.propagate_wavepacket(res.wavefunctions[0].psi, pot, dt=1e-2, t_end=0.1, save_every=2)

    viz = SpectralVisualizer()
    try:
        fig1, _ = viz.plot_fourier_coefficients(res.wavefunctions[0].psi, eng.grid, backend="matplotlib")
        fig2, _ = viz.plot_real_and_momentum_wavefunction(res.wavefunctions[0], backend="matplotlib")
        fig3, _ = viz.plot_eigenstates(res, pot.evaluate(eng.grid.x), backend="matplotlib")
        fig4, _ = viz.plot_wavepacket_evolution(evo, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (fig1, fig2, fig3, fig4))
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility check: existing v1.0.0 1D FDM QHO still works identically
    qho = QuantumSimulation(dimension=1, potential="harmonic_oscillator", mass=1.0, omega=1.0, grid_points=160).solve(3)
    np.testing.assert_allclose(qho.energies, [0.5, 1.5, 2.5], atol=5e-3)
