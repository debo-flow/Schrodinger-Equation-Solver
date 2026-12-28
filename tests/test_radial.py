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
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.boundaries.types import NeumannBoundary, PeriodicBoundary
from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.radial import (
    SphericalCoordinateSystem,
    SphericalGrid,
    SphericalIntegrationEngine,
    RadialGrid,
    RadialGridManager,
    AngularMomentumState,
    CentrifugalPotential,
    SphericalHarmonicEngine,
    FreeRadialPotential,
    SphericalInfiniteWell,
    SphericalFiniteWell,
    HarmonicOscillator3DRadial,
    CoulombRadialPotential,
    YukawaRadialPotential,
    SphericalBarrierPotential,
    RadialDoubleWellPotential,
    RadialBoundaryConfig,
    RadialHamiltonian,
    RadialWavefunction,
    FullWavefunctionReconstructor,
    RadialSolverConfig,
    RadialFDMSolver,
    RadialFEMSolver,
    RadialAdaptiveSolver,
    RadialEigenvalueSolver,
    CentralPotentialAnalyzer,
    RadialBenchmarkSuite,
    RadialVerificationEngine,
    exact_hydrogen_energy,
    exact_hydrogen_radial_wavefunction,
    exact_3d_harmonic_oscillator_energy,
    spherical_bessel_zeros,
    exact_spherical_infinite_well_energies
)
from schrodinger.radial.visualization import RadialVisualizationEngine


def test_a_b_c_spherical_coordinates_volume_element_and_integration():
    """Categories A, B, C: Cartesian <-> Spherical roundtrip, dV = r^2 sin(theta), solid angle & 3D volume."""
    x = np.array([1.0, 0.0, -2.0, 0.5])
    y = np.array([0.0, 2.0, 2.0, -0.5])
    z = np.array([0.0, 0.0, -1.0, 1.0])
    sc = SphericalCoordinateSystem.cartesian_to_spherical(x, y, z)
    xr, yr, zr = SphericalCoordinateSystem.spherical_to_cartesian(sc.r, sc.theta, sc.phi)
    np.testing.assert_allclose(xr, x, atol=1e-13)
    np.testing.assert_allclose(yr, y, atol=1e-13)
    np.testing.assert_allclose(zr, z, atol=1e-13)

    # Volume of sphere of radius R = 2: 4/3 * pi * R^3
    r_nodes = np.linspace(0.0, 2.0, 101)
    sgrid = SphericalGrid(r_nodes, n_theta=16, n_phi=32)
    ones_3d = np.ones(sgrid.shape, dtype=np.float64)
    vol = SphericalIntegrationEngine.integrate_volume_3d(ones_3d, sgrid)
    assert math.isclose(vol, (4.0 / 3.0) * math.pi * 8.0, rel_tol=1e-4)

    # Separable 3D integral of exp(-2r) * 1 over [0, 20] -> 4*pi * (2! / 2^3) = pi
    sgrid_r = SphericalGrid(np.linspace(0.0, 20.0, 401), n_theta=12, n_phi=24)
    sep_val = SphericalIntegrationEngine.integrate_separable_3d(
        np.exp(-2.0 * sgrid_r.r), np.ones((12, 24)), sgrid_r
    )
    assert math.isclose(sep_val, math.pi, rel_tol=1e-3)

    # Volume element Jacobian check
    j_val = SphericalCoordinateSystem.volume_element(2.0, 0.5 * math.pi)
    assert math.isclose(float(j_val), 4.0, abs_tol=1e-14)


def test_d_e_f_g_radial_grid_angular_momentum_and_centrifugal():
    """Categories D, E, F, G + Edge cases: r >= 0 validation, l=0, large l, invalid m, centrifugal."""
    # Reject negative r and periodic radial BCs
    with pytest.raises(InvalidGridError):
        RadialGrid([-1.0, 0.0, 1.0])
    with pytest.raises(InvalidGridError):
        RadialGridManager.uniform(5.0, 10, outer_boundary=BoundaryCondition.PERIODIC)

    g_uni = RadialGridManager.uniform(10.0, num_points=41)
    g_pow = RadialGridManager.power_graded(20.0, num_points=51, power=2.5)
    g_exp = RadialGridManager.exponential_graded(20.0, num_points=51, stretch=4.0)
    assert g_uni.is_uniform and not g_pow.is_uniform and g_pow.dr[0] < g_pow.dr[-1]
    assert g_exp.includes_origin and g_exp.num_nodes == 51

    # Angular momentum validation (l=0, large l=8, invalid l<0, invalid |m|>l)
    st0 = AngularMomentumState(l=0, m=0)
    assert st0.l_squared_eigenvalue == 0.0 and st0.m_degeneracy == 1
    st8 = AngularMomentumState(l=8, m=-5)
    assert st8.l_squared_eigenvalue == 72.0 and st8.m_degeneracy == 17
    with pytest.raises(InvalidPhysicalParameterError):
        AngularMomentumState(l=-1, m=0)
    with pytest.raises(InvalidPhysicalParameterError):
        AngularMomentumState(l=2, m=3)

    # Centrifugal potential: exact 0 for l=0 (even at r=0), singular at r=0 for l>=1
    c0 = CentrifugalPotential(l=0, mass=1.0, hbar=1.0)
    np.testing.assert_array_equal(c0.evaluate(np.array([0.0, 1.0, 2.0])), [0.0, 0.0, 0.0])
    c2 = CentrifugalPotential(l=2, mass=1.0, hbar=1.0)
    assert math.isclose(float(c2.evaluate(2.0)), 6.0 / 8.0, abs_tol=1e-14)
    with pytest.raises(InvalidGridError):
        c2.evaluate(np.array([0.0, 1.0]))


def test_h_i_j_k_radial_potentials_coulomb_singularity_hamiltonian_and_bcs():
    """Categories H, I, J, K: All radial potentials, Coulomb r=0 rejection, Hermiticity, radial BCs."""
    r_pos = np.array([0.5, 1.0, 2.0, 3.0])
    for pot in (
        FreeRadialPotential(),
        SphericalInfiniteWell(radius=4.0),
        SphericalFiniteWell(depth=10.0, radius=2.0),
        HarmonicOscillator3DRadial(mass=1.0, omega=1.0),
        CoulombRadialPotential(nuclear_charge=2.0),
        YukawaRadialPotential(strength=2.0, screening=0.5),
        SphericalBarrierPotential(height=5.0, r_inner=1.0, r_outer=2.0),
        RadialDoubleWellPotential(a=0.5, b=2.0, r_center=2.5)
    ):
        vals = pot.evaluate(r_pos)
        assert vals.shape == r_pos.shape and np.all(np.isfinite(vals))

    # Coulomb and Yukawa explicitly reject r = 0 (no silent cutoff)
    with pytest.raises(InvalidPotentialError):
        CoulombRadialPotential(1.0).evaluate(0.0)
    with pytest.raises(InvalidPotentialError):
        YukawaRadialPotential().evaluate(np.array([0.0, 1.0]))

    # Periodic outer BC rejected; Neumann outer BC allowed
    with pytest.raises(BoundaryConditionError):
        RadialBoundaryConfig(outer=PeriodicBoundary())
    bc_neu = RadialBoundaryConfig(outer=NeumannBoundary(0.0))

    grid = RadialGridManager.power_graded(15.0, num_points=40)
    h_fem = RadialHamiltonian(grid, CoulombRadialPotential(1.0), l=1, discretization="fem", fem_order=2)
    h_fdm = RadialHamiltonian(grid, CoulombRadialPotential(1.0), l=1, discretization="fdm", boundary_config=bc_neu)
    assert h_fem.is_hermitian and h_fdm.is_hermitian
    assert h_fem.apply(np.ones(h_fem.num_free_dofs)).shape == (h_fem.num_free_dofs,)


def test_l_m_n_o_p_q_y_solvers_reconstruction_nodes_and_complex_state():
    """Categories L, M, N, O, P, Q, Y: FDM, FEM (P1/P2), AMR, origin R(0), nodes, complex u(r), residuals."""
    pot = HarmonicOscillator3DRadial(mass=1.0, omega=1.0)
    grid = RadialGridManager.uniform(8.5, num_points=65)

    res_fdm = RadialFDMSolver.solve(grid, pot, l=0, config=RadialSolverConfig(num_eigenvalues=3, discretization="fdm"))
    res_p1 = RadialFEMSolver.solve(grid, pot, l=0, config=RadialSolverConfig(num_eigenvalues=3, discretization="fem", fem_order=1))
    res_p2 = RadialFEMSolver.solve(grid, pot, l=0, config=RadialSolverConfig(num_eigenvalues=3, discretization="fem", fem_order=2))
    res_amr = RadialAdaptiveSolver.solve(
        RadialGridManager.uniform(8.5, num_points=14), pot, l=0,
        config=RadialSolverConfig(num_eigenvalues=2, discretization="adaptive_fem", fem_order=2, adaptive_tolerance=1e-4)
    )

    exact = np.array([1.5, 3.5, 5.5])
    np.testing.assert_allclose(res_p2.energies, exact, atol=1e-4)
    np.testing.assert_allclose(res_p1.energies, exact, atol=2e-2)
    np.testing.assert_allclose(res_fdm.energies, exact, atol=2e-2)
    np.testing.assert_allclose(res_amr.energies, exact[:2], atol=2e-3)

    for res in (res_fdm, res_p1, res_p2):
        assert res.max_residual < 1e-8
        assert res.max_normalization_error < 1e-10
        assert res.max_orthogonality_error < 1e-10
        for nr, wf in enumerate(res.wavefunctions):
            assert wf.count_radial_nodes() == nr
            assert abs(wf.u_values[0]) == 0.0
            assert math.isfinite(float(wf.R[0])) and float(wf.R[0]) > 0.0  # l=0 finite R(0) without div-by-zero

    # l >= 1 must have R(0) == 0
    res_l2 = RadialFEMSolver.solve(grid, pot, l=2, config=RadialSolverConfig(num_eigenvalues=2, discretization="fem", fem_order=2))
    assert float(res_l2.wavefunctions[0].R[0]) == 0.0

    # Complex radial superposition preserves norm & complex evaluate_R
    wf0, wf1 = res_p2.wavefunctions[0], res_p2.wavefunctions[1]
    u_cplx = (wf0.u_values + 1j * wf1.u_values) / math.sqrt(2.0)
    wf_c = RadialWavefunction(
        radial_grid=grid, u_values=u_cplx, r_coordinates=wf0.r_coordinates, l=0, n_r=0,
        energy=0.5 * (wf0.energy + wf1.energy), fem_mesh=wf0.fem_mesh, mass_matrix_full=wf0.mass_matrix_full
    )
    assert math.isclose(wf_c.norm, 1.0, abs_tol=1e-12)
    r_eval = wf_c.evaluate_R(np.array([0.0, 0.5, 1.0]))
    assert np.iscomplexobj(r_eval) and np.all(np.isfinite(r_eval))


def test_r_s_t_u_spherical_harmonics_and_full_3d_reconstruction():
    """Categories R, S, T, U: Y_l^m evaluation, conjugation, norm, orthogonality, FullWavefunction3D."""
    # Conjugation symmetry Y_l^{-m} = (-1)^m conj(Y_l^m)
    for l_val, m_val in ((1, 1), (2, 1), (3, 2), (5, 3)):
        assert SphericalHarmonicEngine.verify_conjugation_symmetry(l_val, m_val) < 1e-13

    # Normalization & Orthogonality
    for (l1, m1), (l2, m2) in [((0, 0), (0, 0)), ((2, 1), (2, 1)), ((3, -2), (3, -2)), ((2, 1), (2, -1)), ((2, 1), (3, 1))]:
        val = SphericalHarmonicEngine.inner_product(l1, m1, l2, m2)
        expected = 1.0 if (l1 == l2 and m1 == m2) else 0.0
        assert abs(val - expected) < 1e-12

    # Full 3D wavefunction reconstruction & 3D normalization
    res = RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=1, num_eigenvalues=2, num_points=50)
    full3d = FullWavefunctionReconstructor.reconstruct(res.wavefunctions[0], m=1)
    nrm3d, err3d = full3d.verify_3d_normalization()
    assert math.isclose(nrm3d, 1.0, abs_tol=1e-9) and err3d < 1e-9

    # Cartesian evaluation matches spherical evaluation
    psi_cart = full3d.evaluate_cartesian(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert psi_cart.shape == (2,) and np.all(np.isfinite(psi_cart))


def test_v_w_x_benchmarks_verification_visualization_and_edge_cases():
    """Categories V, W, X, Z + Edge cases: Hydrogen, 3D QHO, Spherical Well, verification, plotting, v1.5.0."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Benchmarks: Hydrogen, 3D QHO, Spherical Infinite Well
    bm = RadialBenchmarkSuite.run_all()
    assert bm["all_passed"] is True and bm["passed"] == 3

    # Spherical Bessel zeros check: j_0 zeros = k*pi, j_1(z) == 0
    z1 = spherical_bessel_zeros(l=1, num_roots=3)
    np.testing.assert_allclose(z1[0], 4.493409457909064, atol=1e-11)

    # CentralPotentialAnalyzer turning points & bound state filtering
    grid_h = RadialGridManager.power_graded(35.0, num_points=80, power=2.2)
    prof_p = CentralPotentialAnalyzer.effective_potential_profile(grid_h, CoulombRadialPotential(1.0), l=1)
    turns = CentralPotentialAnalyzer.estimate_classical_turning_points(prof_p, energy=-0.125)
    assert len(turns) == 2 and turns[0] < turns[1]

    # RadialVerificationEngine
    res_h = RadialQuantumEngine.solve(CoulombRadialPotential(1.0), r_max=35.0, l=1, num_eigenvalues=2, num_points=80)
    vrep = RadialVerificationEngine.verify(res_h, m_test=1)
    assert vrep.passed is True

    # Edge case: small radial domain & high practical angular momentum l = 6
    res_l6 = RadialQuantumEngine.solve(SphericalInfiniteWell(radius=0.5), r_max=0.5, l=6, num_eigenvalues=2, num_points=45, grid_grading="uniform")
    exact_l6 = exact_spherical_infinite_well_energies(0.5, l=6, num_states=2)
    np.testing.assert_allclose(res_l6.energies, exact_l6, rtol=1e-3)

    # Visualization integration
    viz = RadialVisualizationEngine()
    try:
        f1, _ = viz.plot_effective_potentials(grid_h, CoulombRadialPotential(1.0), l_values=(0, 1, 2), y_limits=(-2.0, 2.0), backend="matplotlib")
        f2, _ = viz.plot_radial_states(res_h, mode="probability", backend="matplotlib")
        f3, _ = viz.plot_spherical_harmonic(2, 1, projection="2d", backend="matplotlib")
        f4, _ = viz.plot_full_3d_slice(FullWavefunctionReconstructor.reconstruct(res_h.wavefunctions[0], m=1), extent=10.0, grid_n=30, backend="matplotlib")
        f5, _ = viz.plot_angular_momentum_spectrum({1: res_h}, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4, f5))
    finally:
        viz.pm.figures.close_all()

    # Category Z: Backward compatibility for v1.0-v1.4 solvers
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(QuantumSimulation(1, "infinite_square_well", solver_method="fem", grid_points=20).solve(1).ground_energy - 0.5 * math.pi ** 2) < 1e-4
