import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    AdaptiveMeshRefinementEngine,
    BoundaryConditionError,
    InvalidGridError
)
from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.potentials import (
    BarrierPotential,
    DoubleWell,
    FiniteSquareWell,
    HarmonicOscillator,
    InfiniteSquareWell,
    StepPotential
)
from schrodinger.fem import (
    FEMHamiltonian,
    FEMGeneralizedEigenvalueSolver,
    FEMSolverConfig,
    FEMMesh2D,
    exact_infinite_well_energies
)
from schrodinger.adaptive import (
    NonUniformGrid,
    AdaptiveGrid,
    GridManager,
    GridQualityAnalyzer,
    validate_spectral_grid_compatibility,
    NonUniformFDMOperators,
    NonUniformFDMSolver,
    ErrorIndicatorKind,
    LocalErrorEstimator,
    FEMErrorEstimator,
    RefinementStrategy,
    MarkingConfig,
    CoarseningConfig,
    RefinementMarker,
    MeshRefinementManager,
    MeshCoarseningManager,
    refine_fem_mesh_2d_uniform,
    WavefunctionTransferEngine,
    ConvergenceStatus,
    AdaptiveSolverConfig,
    AdaptiveEigenvalueSolver,
    AdaptiveTDSEConfig,
    AdaptiveCrankNicolsonPrototype,
    AMRBenchmarkSuite
)
from schrodinger.adaptive.visualization import AdaptiveVisualizationEngine


def test_a_b_c_d_nonuniform_grid_validity_spacing_and_quality():
    """Categories A, B, C, D: Construction, ordering validation, local spacing, hybrid/density grids, quality."""
    g_nu = GridManager.create_from_nodes([0.0, 0.1, 0.25, 0.6, 1.0], protected_nodes=[0.25])
    assert g_nu.num_nodes == 5 and g_nu.num_cells == 4
    assert not g_nu.is_uniform
    assert math.isclose(g_nu.h_min, 0.1) and math.isclose(g_nu.h_max, 0.4)
    assert g_nu.is_node_protected(2) is True

    q = GridQualityAnalyzer.analyze(g_nu)
    assert q.global_grading_ratio == pytest.approx(4.0)
    assert q.max_adjacent_ratio == pytest.approx(0.35 / 0.15)
    assert len(q.warnings) >= 1  # Exceeds 2:1 adjacent jump

    g_dens = GridManager.create_density_controlled(
        -4.0, 4.0, num_cells=20, density_fn=lambda x: 1.0 + 4.0 * np.exp(-x * x), protected_nodes=[0.0]
    )
    assert g_dens.num_cells == 20 and g_dens.h_min < g_dens.h_max

    g_hyb = GridManager.create_hybrid([-5.0, -1.0, 1.0, 5.0], [4, 12, 4])
    assert g_hyb.num_cells == 20 and g_hyb.is_node_protected(4)

    # Invalid meshes rejected
    with pytest.raises(InvalidGridError):
        NonUniformGrid([0.0, 0.5, 0.5, 1.0])
    with pytest.raises(InvalidGridError):
        NonUniformGrid([0.0, 1.0])


def test_e_f_g_h_i_indicators_marking_coarsening_and_balance():
    """Categories E, F, G, H, I: Heuristic & FEM indicators (real & complex), marking strategies, coarsening, 2:1 balance."""
    grid = GridManager.create_uniform(-4.0, 4.0, num_cells=16)
    # Rapidly varying complex localized wavepacket near x = 0
    psi_cplx = np.exp(-1.5 * grid.x ** 2) * np.exp(4j * grid.x)
    psi_cplx /= grid.norm(psi_cplx)

    curv = LocalErrorEstimator.wavefunction_curvature(grid, [psi_cplx])
    dens = LocalErrorEstimator.probability_density_variation(grid, [psi_cplx])
    assert curv.is_heuristic is True and dens.is_heuristic is True
    assert curv.max_indicator > 0.0 and dens.max_indicator > 0.0
    # Peak indicator must lie near the center where wavepacket is localized
    peak_idx = int(np.argmax(curv.raw_indicators))
    assert abs(grid.cell_centers[peak_idx]) < 1.5

    # Threshold, Max-Error, Dorfler, and Region-Based marking
    d_thresh = RefinementMarker.mark(grid, curv, MarkingConfig(strategy=RefinementStrategy.THRESHOLD, threshold=1e-4))
    d_max = RefinementMarker.mark(grid, curv, MarkingConfig(strategy=RefinementStrategy.MAX_ERROR, max_error_fraction=0.5))
    d_bulk = RefinementMarker.mark(grid, curv, MarkingConfig(strategy=RefinementStrategy.DORFLER_BULK, dorfler_theta=0.6))
    d_reg = RefinementMarker.mark(grid, curv, MarkingConfig(strategy=RefinementStrategy.REGION_BASED, focus_regions=[(-0.5, 0.5)]))
    assert all(0 < d.cells_to_refine.size < grid.num_cells for d in (d_thresh, d_max, d_bulk, d_reg))

    # 2:1 balanced multi-level refinement
    g1 = MeshRefinementManager.refine(grid, [7, 8], enforce_balance=True)
    g2 = MeshRefinementManager.refine(g1, [8, 9], enforce_balance=True)
    assert g2.max_level == 2
    assert GridQualityAnalyzer.analyze(g2).is_2_to_1_balanced is True

    # Coarsening: respects min_cell_age cooldown and protected boundary/feature nodes
    g_aged = AdaptiveGrid(
        g1.x, cell_levels=g1.cell_levels, cell_ages=np.full(g1.num_cells, 3),
        protected_nodes=g1.protected_coordinates
    )
    eta_low_mid = LocalErrorEstimator.wavefunction_curvature(g_aged, [np.sin(0.25 * np.pi * (g_aged.x + 4.0))])
    # Force low indicators on refined cells to verify safe merge
    from dataclasses import replace
    mock_rep = replace(eta_low_mid, raw_indicators=np.where(g_aged.cell_levels > 0, 1e-8, 1.0))
    g_coarse, merges = MeshCoarseningManager.coarsen(
        g_aged, mock_rep, CoarseningConfig(enabled=True, coarsen_threshold_ratio=0.05, min_cell_age=2)
    )
    assert merges >= 1 and g_coarse.num_cells == g_aged.num_cells - merges
    assert math.isclose(g_coarse.x_min, grid.x_min) and math.isclose(g_coarse.x_max, grid.x_max)


def test_j_k_l_fem_reassembly_and_nonuniform_fdm_derivatives():
    """Categories J, K, L: FEM refinement & reassembly, unequal-spacing 1st/2nd FDM derivatives & solver."""
    # Exactness of non-uniform D_1 and D_2 on quadratic polynomial f(x) = 2x^2 - 3x + 1
    g_nu = GridManager.create_from_nodes([0.0, 0.12, 0.31, 0.58, 0.77, 1.0])
    x = g_nu.x
    f = 2.0 * x ** 2 - 3.0 * x + 1.0
    d1 = NonUniformFDMOperators.first_derivative_matrix(g_nu)
    np.testing.assert_allclose(d1 @ f, 4.0 * x - 3.0, atol=1e-12)

    # Interior 3-point unequal-spacing D_2 on Dirichlet function g(x) = x*(1-x) has exact g''(x) = -2
    g_dir = x * (1.0 - x)
    d2, w_act, active = NonUniformFDMOperators.second_derivative_matrix(g_nu, BoundaryCondition.DIRICHLET)
    np.testing.assert_allclose(d2 @ g_dir[active], np.full(active.size, -2.0), atol=1e-12)

    # Symmetrized non-uniform FDM solves ISW cleanly with real symmetric operator
    g_isw = GridManager.create_density_controlled(0.0, 1.0, num_cells=40, density_fn=lambda t: 1.0 + np.sin(np.pi * t))
    fdm_res = NonUniformFDMSolver.solve(g_isw, InfiniteSquareWell(width=1.0, center=0.5), num_eigenvalues=3)
    assert fdm_res.symmetry_error < 1e-13
    assert fdm_res.max_residual < 1e-9
    assert fdm_res.max_normalization_error < 1e-12
    np.testing.assert_allclose(fdm_res.energies, exact_infinite_well_energies(1.0, 3), rtol=5e-3)

    # FEM refinement + reassembly + a posteriori FEM estimator
    g_fem0 = GridManager.create_uniform(0.0, 1.0, num_cells=8)
    m0 = g_fem0.to_fem_mesh(order=2)
    res0 = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=2)).solve(
        FEMHamiltonian(m0, InfiniteSquareWell(width=1.0, center=0.5))
    )
    fem_err = FEMErrorEstimator.estimate_fem_error(res0.wavefunctions, InfiniteSquareWell(width=1.0, center=0.5))
    assert fem_err.is_heuristic is False and fem_err.global_estimate > 0.0
    g_fem1 = MeshRefinementManager.refine(g_fem0, [0, 3, 4, 7])
    res1 = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=2)).solve(
        FEMHamiltonian(g_fem1.to_fem_mesh(order=2), InfiniteSquareWell(width=1.0, center=0.5))
    )
    assert res1.energies[0] <= res0.energies[0] + 1e-12  # Conforming FEM variational monotonicity


def test_m_n_wavefunction_transfer_and_normalization():
    """Categories M & N: Exact nested FEM transfer, L2 projection coarsening, complex grid transfer."""
    g_coarse = GridManager.create_uniform(0.0, 1.0, num_cells=10)
    g_fine = MeshRefinementManager.refine(g_coarse, [2, 3, 6, 7])

    m_c = g_coarse.to_fem_mesh(order=2)
    m_f = g_fine.to_fem_mesh(order=2)
    res_c = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=2)).solve(
        FEMHamiltonian(m_c, InfiniteSquareWell(width=1.0, center=0.5))
    )

    # Coarse -> Fine interpolation is exact for nested P2 meshes
    wf_fine, rep_up = WavefunctionTransferEngine.transfer_fem(res_c.wavefunctions[0], m_f, method="interpolate")
    assert rep_up.l2_transfer_error < 1e-12
    assert math.isclose(wf_fine.norm, 1.0, abs_tol=1e-12)
    assert abs(wf_fine.coefficients[0]) == 0.0 and abs(wf_fine.coefficients[-1]) == 0.0

    # Fine -> Coarse L2 projection preserves unit norm accurately
    wf_back, rep_down = WavefunctionTransferEngine.transfer_fem(wf_fine, m_c, method="l2_project")
    assert math.isclose(wf_back.norm, 1.0, abs_tol=1e-12)
    assert rep_down.l2_transfer_error < 1e-10

    # Complex grid wavefunction transfer
    psi_c = np.sin(math.pi * g_coarse.x) * np.exp(2j * g_coarse.x)
    psi_c /= g_coarse.norm(psi_c)
    psi_t, rep_g = WavefunctionTransferEngine.transfer_grid_wavefunction(g_coarse, psi_c, g_fine, method="cubic")
    assert np.iscomplexobj(psi_t)
    assert math.isclose(g_fine.norm(psi_t), 1.0, abs_tol=1e-12)
    assert rep_g.norm_drift_before_correction < 1e-2


def test_o_p_q_r_s_adaptive_solver_stopping_criteria_potential_aware_and_limits():
    """Categories O, P, Q, R, S: Multi-state AMR convergence, potential-aware refinement, explicit cap statuses."""
    # Multi-state convergence on Finite Square Well with discontinuities
    amr = AdaptiveMeshRefinementEngine.solve_adaptive(
        x_min=-6.0, x_max=6.0,
        potential=FiniteSquareWell(depth=12.0, width=2.0, center=0.0),
        initial_cells=12, num_eigenvalues=3, backend="fem", fem_order=2,
        strategy=RefinementStrategy.POTENTIAL_AWARE,
        energy_tolerance=1e-4, max_iterations=8, max_cells=160,
        protected_nodes=[-1.0, 1.0]
    )
    assert amr.converged is True
    assert amr.final_grid.num_cells > amr.initial_grid.num_cells
    assert amr.raw_result.max_normalization_error < 1e-10

    # Resource cap: max_cells stops honestly with MAX_ELEMENTS_REACHED (never falsely labeled CONVERGED)
    cfg_cap = AdaptiveSolverConfig(
        backend="fem", fem_order=1, num_eigenvalues=2,
        marking=MarkingConfig(max_cells=12),
        energy_abs_tolerance=1e-12, energy_rel_tolerance=1e-12, max_iterations=6
    )
    res_cap = AdaptiveEigenvalueSolver(cfg_cap).solve(GridManager.create_uniform(0.0, 1.0, 12), InfiniteSquareWell(1.0, 0.5))
    assert res_cap.status == ConvergenceStatus.MAX_ELEMENTS_REACHED
    assert res_cap.converged is False

    # Resource cap: max_iterations stops honestly with MAX_ITERATIONS_REACHED
    cfg_it = AdaptiveSolverConfig(
        backend="fem", fem_order=1, num_eigenvalues=2,
        marking=MarkingConfig(max_cells=500),
        energy_abs_tolerance=1e-14, energy_rel_tolerance=1e-14, max_iterations=2
    )
    res_it = AdaptiveEigenvalueSolver(cfg_it).solve(GridManager.create_uniform(0.0, 1.0, 8), InfiniteSquareWell(1.0, 0.5))
    assert res_it.status == ConvergenceStatus.MAX_ITERATIONS_REACHED
    assert res_it.converged is False

    # Public API integration (`solver_method="adaptive_fem"` and `"adaptive_fdm"`)
    q_amr = QuantumSimulation(
        dimension=1, potential="infinite_square_well", solver_method="adaptive_fem",
        grid_points=8, adaptive_tolerance=1e-4
    ).solve(number_of_states=2)
    np.testing.assert_allclose(q_amr.energies, exact_infinite_well_energies(1.0, 2), atol=1e-3)


def test_t_u_visualization_spectral_incompatibility_2d_refinement_and_tdse_prototype():
    """Categories T & U + 2D conforming refinement + experimental adaptive TDSE + v1.3.0 version."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Category U: Fourier spectral explicitly rejects non-uniform and non-periodic grids
    g_nu = GridManager.create_from_nodes([0.0, 0.2, 0.7, 1.0], boundary_condition=BoundaryCondition.PERIODIC)
    with pytest.raises(InvalidGridError):
        validate_spectral_grid_compatibility(g_nu)
    g_uni_dir = GridManager.create_uniform(0.0, 1.0, 16, boundary_condition=BoundaryCondition.DIRICHLET)
    with pytest.raises(BoundaryConditionError):
        validate_spectral_grid_compatibility(g_uni_dir)

    # 2D conforming 1-to-4 triangular refinement preserves total area & conformity
    m2d_c = FEMMesh2D.structured_rectangle((0.0, 1.0), (0.0, 1.0), nx=4, ny=4)
    m2d_f = refine_fem_mesh_2d_uniform(m2d_c)
    assert m2d_f.num_elements == 4 * m2d_c.num_elements
    assert math.isclose(m2d_f.total_area, m2d_c.total_area, abs_tol=1e-14)

    # Experimental adaptive TDSE prototype preserves norm during mesh adaptation
    g_td = GridManager.create_uniform(-8.0, 8.0, num_cells=40)
    psi0 = np.exp(-((g_td.x + 2.0) ** 2) / 1.2) * np.exp(2j * g_td.x)
    td_res = AdaptiveCrankNicolsonPrototype(mass=1.0).propagate(
        g_td, psi0, BarrierPotential(height=3.0, width=1.0, center=0.5),
        AdaptiveTDSEConfig(dt=1e-2, t_end=0.2, save_every=5, adapt_every=10)
    )
    assert td_res.max_norm_error < 1e-10

    # Category T: Visualization data & Matplotlib figures
    amr = AdaptiveMeshRefinementEngine.solve_adaptive(
        0.0, 1.0, InfiniteSquareWell(1.0, 0.5), initial_cells=8, num_eigenvalues=2, max_iterations=4
    )
    viz = AdaptiveVisualizationEngine()
    try:
        f1, _ = viz.plot_mesh_comparison(amr.initial_grid, amr.final_grid, backend="matplotlib")
        f2, _ = viz.plot_error_indicators(amr.final_grid, amr.final_error_report, backend="matplotlib")
        f3, _ = viz.plot_adaptive_solution_overlay(amr, InfiniteSquareWell(1.0, 0.5), backend="matplotlib")
        f4, _ = viz.plot_convergence_history(amr, backend="matplotlib")
        f5, _ = viz.plot_2d_refinement_comparison(m2d_c, m2d_f, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4, f5))
    finally:
        viz.pm.figures.close_all()

    # Run AMR benchmark suite smoke check (Benchmark 1)
    b1 = AMRBenchmarkSuite.benchmark_1_infinite_square_well()
    assert b1.passed is True and len(b1.records) == 4
