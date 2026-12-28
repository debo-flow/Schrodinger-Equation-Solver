import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    FEMEngine,
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.numerical.grid import BoundaryCondition, SpatialGrid
from schrodinger.potentials import (
    FreeParticle,
    InfiniteSquareWell,
    HarmonicOscillator,
    FiniteSquareWell,
    BarrierPotential,
    StepPotential,
    QuarticAnharmonicOscillator
)
from schrodinger.multidim.potentials import InfiniteSquareWell2D
from schrodinger.fem import (
    FEMMesh1D,
    FEMMesh2D,
    FEMMeshManager,
    P1LagrangeBasis,
    P2LagrangeBasis,
    FEMQuadratureEngine,
    FEMElementMatrixAssembler,
    FEMGlobalAssembler,
    FEMHamiltonian,
    FEMGeneralizedEigenvalueSolver,
    FEMSolverConfig,
    P1TriangleBasis,
    FEM2DSolver,
    FEMConvergenceAnalyzer,
    FEMBenchmarkSuite,
    exact_infinite_well_energies,
    exact_infinite_well_wavefunction
)
from schrodinger.fem.visualization import FEMVisualizer


def test_a_b_c_mesh_generation_nonuniform_and_connectivity():
    """Categories A, B, C: Uniform, non-uniform, piecewise, refinement, connectivity, SpatialGrid interop."""
    m1 = FEMMeshManager.uniform_1d(0.0, 2.0, num_elements=10, order=1)
    assert m1.num_elements == 10 and m1.num_nodes == 11 and m1.is_uniform
    np.testing.assert_array_equal(m1.boundary_node_indices, [0, 10])
    assert m1.connectivity.table.shape == (10, 2)

    m2 = FEMMeshManager.uniform_1d(0.0, 2.0, num_elements=10, order=2)
    assert m2.num_nodes == 21 and m2.connectivity.table.shape == (10, 3)

    # Non-uniform clustered and piecewise meshes
    mc = FEMMeshManager.clustered_1d(-5.0, 5.0, num_elements=20, focus_points=[-1.0, 1.0], order=1)
    assert mc.is_uniform is False and mc.mesh_grading_ratio > 1.2
    assert np.min(np.abs(mc.vertices - 1.0)) < 1e-10

    mp = FEMMeshManager.piecewise_1d([-4.0, -1.0, 1.0, 4.0], [4, 8, 4], order=2)
    assert mp.num_elements == 16 and mp.num_nodes == 33

    # Refinement
    m1_ref = m1.refine_uniform(2)
    assert m1_ref.num_elements == 20
    m1_loc = m1.refine_elements([0, 9])
    assert m1_loc.num_elements == 12 and m1_loc.is_uniform is False

    # SpatialGrid interoperability
    sg = SpatialGrid(0.0, 1.0, 11)
    m_from_sg = FEMMesh1D.from_spatial_grid(sg, order=1)
    np.testing.assert_allclose(m_from_sg.node_coordinates, sg.grid)


def test_d_e_f_g_basis_functions_derivatives_and_quadrature():
    """Categories D, E, F, G: P1 & P2 interpolation, partition of unity, derivatives, Gauss-Legendre exactness."""
    for basis in (P1LagrangeBasis(), P2LagrangeBasis()):
        ok, kron_err, pu_err = basis.verify_properties()
        assert ok is True and kron_err < 1e-14 and pu_err < 1e-14

    # P2 reproduces quadratic polynomial f(x) = 3x^2 - 2x + 1 and its derivative 6x - 2 exactly
    p2 = P2LagrangeBasis()
    x_a, x_b = 1.0, 3.0
    x_nodes = np.array([1.0, 2.0, 3.0])
    coeffs = 3.0 * x_nodes ** 2 - 2.0 * x_nodes + 1.0
    xi_test = np.linspace(-1.0, 1.0, 15)
    x_test = p2.map_to_global(xi_test, x_a, x_b)
    np.testing.assert_allclose(p2.interpolate_element(coeffs, xi_test), 3.0 * x_test ** 2 - 2.0 * x_test + 1.0, atol=1e-13)
    dphi_dx = p2.evaluate_global_derivative(xi_test, x_a, x_b)
    np.testing.assert_allclose(dphi_dx @ coeffs, 6.0 * x_test - 2.0, atol=1e-13)

    # Gauss-Legendre exactness up to degree 2n - 1
    q_res = FEMQuadratureEngine.validate_polynomial_exactness(quadrature_order=5)
    assert all(r.passed for r in q_res) and len(q_res) == 10


def test_h_i_j_k_l_m_local_global_sparse_assembly_and_boundary_conditions():
    """Categories H, I, J, K, L, M: Exact P1 local M/K/V formulas, sparse assembly, SPD mass, Dirichlet vs Neumann."""
    h = 0.5
    p1_asm = FEMElementMatrixAssembler(P1LagrangeBasis(), mass=1.0, hbar=1.0, quadrature_order=4)
    loc = p1_asm.assemble_element(0, 0.0, h, lambda x: np.full_like(x, 4.0))

    # Exact analytical P1 element matrices on length h:
    # M = (h/6)*[[2,1],[1,2]], K = (1/(2h))*[[1,-1],[-1,1]], V = 4 * M
    np.testing.assert_allclose(loc.mass, (h / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]]), atol=1e-14)
    np.testing.assert_allclose(loc.kinetic, (1.0 / (2.0 * h)) * np.array([[1.0, -1.0], [-1.0, 1.0]]), atol=1e-14)
    np.testing.assert_allclose(loc.potential, 4.0 * loc.mass, atol=1e-14)
    np.testing.assert_allclose(loc.hamiltonian, loc.kinetic + loc.potential, atol=1e-14)

    # Global sparse assembly & Hermiticity/SPD checks
    mesh = FEMMeshManager.uniform_1d(0.0, 1.0, num_elements=12, order=2)
    ham_d = FEMHamiltonian(mesh, FreeParticle(), boundary_condition=BoundaryCondition.DIRICHLET)
    ham_n = FEMHamiltonian(mesh, FreeParticle(), boundary_condition=BoundaryCondition.NEUMANN)

    assert ham_d.num_free_dofs == mesh.num_nodes - 2
    assert ham_n.num_free_dofs == mesh.num_nodes
    assert ham_d.hermiticity_error() < 1e-14
    assert ham_d.mass_symmetry_error() < 1e-14
    # Mass matrix S must be strictly SPD (all eigenvalues > 0)
    s_eigs = np.linalg.eigvalsh(ham_d.S.toarray())
    assert float(np.min(s_eigs)) > 0.0

    # Dirichlet and Neumann MUST give distinct spectra for free particle on [0, 1]:
    # Neumann ground state is constant with E_0 = 0; Dirichlet ground state is sin(pi x) with E_0 = pi^2 / 2
    res_d = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=2)).solve(ham_d)
    res_n = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=2)).solve(ham_n)
    assert abs(res_n.energies[0]) < 1e-11
    assert abs(res_d.energies[0] - 0.5 * math.pi ** 2) < 1e-6


def test_n_o_p_generalized_solver_reconstruction_normalization_and_complex_state():
    """Categories N, O, P: Sparse shift-invert & dense generalized solvers, interpolation, quadrature norm, complex psi."""
    mesh = FEMMeshManager.uniform_1d(0.0, 1.0, num_elements=30, order=2)
    ham = FEMHamiltonian(mesh, InfiniteSquareWell(width=1.0, center=0.5), boundary_condition=BoundaryCondition.DIRICHLET)
    res_dense = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=4, method="dense")).solve(ham)
    res_sparse = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=4, method="sparse_shift_invert")).solve(ham)

    np.testing.assert_allclose(res_sparse.energies, res_dense.energies, atol=1e-9)
    assert res_sparse.max_residual < 1e-9
    assert res_sparse.max_normalization_error < 1e-12
    assert res_sparse.max_orthogonality_error < 1e-11

    wf0, wf1 = res_sparse.wavefunctions[0], res_sparse.wavefunctions[1]
    assert math.isclose(wf0.norm, 1.0, abs_tol=1e-12)
    assert math.isclose(wf0.quadrature_norm(), 1.0, abs_tol=1e-10)
    assert abs(wf0.overlap(wf1)) < 1e-11
    assert wf0.count_interior_nodes() == 0
    assert wf1.count_interior_nodes() == 1
    assert math.isclose(wf0.expectation_x(), 0.5, abs_tol=1e-6)

    # Complex superposition reconstruction preserves imaginary component & unit norm
    c_sup = (wf0.coefficients + 1j * wf1.coefficients) / math.sqrt(2.0)
    from schrodinger.fem.solver import FEMWavefunction
    wf_c = FEMWavefunction(mesh, P2LagrangeBasis(), c_sup, ham.S_full, energy=0.5 * (wf0.energy + wf1.energy), state_index=0)
    assert math.isclose(wf_c.norm, 1.0, abs_tol=1e-12)
    probe = wf_c.evaluate(np.array([0.25, 0.5, 0.75]))
    assert np.iscomplexobj(probe) and float(np.max(np.abs(probe.imag))) > 0.1


def test_q_r_s_t_benchmarks_convergence_and_three_way_comparison():
    """Categories Q, R, S, T: Benchmarks A-E, P1 vs P2 convergence rates, and FDM vs Spectral vs FEM comparison."""
    bm = FEMBenchmarkSuite.run_all()
    assert bm["all_passed"] is True
    assert bm["passed"] == 5

    # P1 vs P2 convergence on Infinite Square Well: P1 ~ O(h^2), P2 ~ O(h^4)
    pot = InfiniteSquareWell(width=1.0, center=0.5)
    ref = exact_infinite_well_energies(1.0, 3)
    rep_p1 = FEMConvergenceAnalyzer.run_mesh_refinement_study(
        pot, 0.0, 1.0, ref, element_counts=(8, 16, 32), basis_order=1,
        exact_ground_fn=lambda x: exact_infinite_well_wavefunction(x, 1, 0.0, 1.0)
    )
    rep_p2 = FEMConvergenceAnalyzer.run_mesh_refinement_study(
        pot, 0.0, 1.0, ref, element_counts=(8, 16, 32), basis_order=2,
        exact_ground_fn=lambda x: exact_infinite_well_wavefunction(x, 1, 0.0, 1.0)
    )
    assert rep_p1.empirical_energy_orders[-1] > 1.8
    assert rep_p2.empirical_energy_orders[-1] > 3.7
    assert rep_p2.records[-1].max_abs_energy_error < 1e-4 * rep_p1.records[-1].max_abs_energy_error

    # Boundary-consistent 3-way periodic comparison (FDM vs Spectral vs FEM-P1 vs FEM-P2)
    comp = FEMConvergenceAnalyzer.compare_fdm_spectral_fem_periodic(amplitude=2.0, dof_counts=(16, 24), num_states=3)
    fdm_24 = [r for r in comp.records_for("fdm_2nd_order") if r.dof_count == 24][0]
    fem2_24 = [r for r in comp.records_for("fem_p2") if r.dof_count == 24][0]
    sp_24 = [r for r in comp.records_for("fourier_spectral") if r.dof_count == 24][0]
    assert fem2_24.max_abs_energy_error < fdm_24.max_abs_energy_error
    assert sp_24.max_abs_energy_error < fem2_24.max_abs_energy_error


def test_u_2d_triangular_foundation_and_degenerate_rejection():
    """Category U: 2D P1 triangular mesh, degenerate/inverted element rejection, 2D infinite box benchmark."""
    # Reject collinear (zero-area) triangle
    bad_nodes = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(InvalidGridError):
        FEMMesh2D(bad_nodes, np.array([[0, 1, 2]]))

    # Reject clockwise (negative-area) triangle
    cw_nodes = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(InvalidGridError):
        FEMMesh2D(cw_nodes, np.array([[0, 1, 2]]))

    # Exact 2D square box [0,1]x[0,1]: E_{11} = pi^2, E_{12} = E_{21} = 2.5 * pi^2
    mesh2d = FEMMesh2D.structured_rectangle((0.0, 1.0), (0.0, 1.0), nx=12, ny=12)
    assert math.isclose(mesh2d.total_area, 1.0, abs_tol=1e-14)
    res2d = FEM2DSolver.solve(mesh2d, InfiniteSquareWell2D(lx=1.0, ly=1.0, center=(0.5, 0.5)), num_eigenvalues=3)
    expected = np.array([math.pi ** 2, 2.5 * math.pi ** 2, 2.5 * math.pi ** 2])
    # Variational upper bound property of conforming FEM: E_h >= E_exact
    assert np.all(res2d.energies >= expected - 1e-9)
    np.testing.assert_allclose(res2d.energies, expected, rtol=0.05)
    assert res2d.max_residual < 1e-8
    assert res2d.max_normalization_error < 1e-11


def test_invalid_inputs_potentials_visualization_and_backward_compatibility():
    """Edge cases, invalid inputs, compatible potentials, visualization, public API, and v1.2.0 version."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    with pytest.raises(InvalidGridError):
        FEMMesh1D([0.0, 1.0, 0.5])  # Non-monotonic vertices
    with pytest.raises(InvalidPhysicalParameterError):
        FEMMeshManager.uniform_1d(0.0, 1.0, num_elements=5, order=3)
    with pytest.raises(InvalidPotentialError):
        FEMHamiltonian(FEMMeshManager.uniform_1d(0.0, 1.0, 10), lambda x: 1j * x)
    with pytest.raises(BoundaryConditionError):
        FEMHamiltonian(FEMMeshManager.uniform_1d(0.0, 1.0, 1, order=1), FreeParticle(), boundary_condition=BoundaryCondition.DIRICHLET)

    # Compatible existing potentials (Barrier, Step, Quartic) solve cleanly
    eng = FEMEngine(x_min=-4.0, x_max=4.0, num_elements=30, order=2)
    for pot in (
        BarrierPotential(height=3.0, width=1.0, center=0.0),
        StepPotential(step_position=0.0, left_height=0.0, right_height=4.0),
        QuarticAnharmonicOscillator(quadratic_coeff=0.5, quartic_coeff=0.2)
    ):
        r = eng.solve_1d(pot, num_eigenvalues=2)
        assert r.max_residual < 1e-8

    # Public QuantumSimulation API with solver_method="fem"
    sim_fem = QuantumSimulation(dimension=1, potential="infinite_square_well", solver_method="fem", fem_order=2, grid_points=25)
    res_fem = sim_fem.solve(number_of_states=3)
    np.testing.assert_allclose(res_fem.energies, exact_infinite_well_energies(1.0, 3), atol=1e-4)
    assert res_fem.analyze(0)["interior_nodes"] == 0

    # Visualization integration
    viz = FEMVisualizer()
    try:
        f1, _ = viz.plot_mesh_1d(eng.mesh, backend="matplotlib")
        f2, _ = viz.plot_basis_functions(order=2, backend="matplotlib")
        f3, _ = viz.plot_eigenstates(res_fem.raw_result, InfiniteSquareWell(width=1.0, center=0.5), backend="matplotlib")
        f4, _ = viz.plot_mesh_2d(FEMMesh2D.structured_rectangle((0, 1), (0, 1), 6, 6), backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4))
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility: v1.0.0 FDM & v1.1.0 Spectral still work identically
    q_fdm = QuantumSimulation(dimension=1, potential="harmonic_oscillator", grid_points=150).solve(2)
    np.testing.assert_allclose(q_fdm.energies, [0.5, 1.5], atol=5e-3)
    q_sp = QuantumSimulation(dimension=1, potential="free_particle", boundary_condition="periodic", solver_method="spectral", grid_points=16).solve(2)
    assert abs(q_sp.energies[0]) < 1e-12
