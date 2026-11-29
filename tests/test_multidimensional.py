import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure
import plotly.graph_objects as go

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import HarmonicOscillator
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from schrodinger.reliability import VerificationStatus
from schrodinger.visualization import ScientificExportEngine

from schrodinger.multidim import (
    Grid1D,
    Grid2D,
    Grid3D,
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    AnisotropicHarmonicOscillator2D,
    SeparablePotential2D,
    DoubleWell2D,
    FiniteBarrier2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D,
    AnisotropicHarmonicOscillator3D,
    SeparablePotential3D,
    SphericallySymmetricPotential3D,
    RadialCoulombSoftCore3D,
    Hamiltonian2D,
    Hamiltonian3D,
    Wavefunction2D,
    Wavefunction3D,
    MultiDimensionalProbabilityAnalyzer,
    MultiDimensionalSolverConfig,
    EigenvalueSolver2D,
    EigenvalueSolver3D,
    MultiDimensionalObservableEngine,
    MultiDimensionalAnalyticalBenchmarks,
    MultiDimensionalVisualizer,
    MultiDimensionalVerificationAdapter,
    MultiDimensionalExperimentRunner,
    MultiDimensionalBenchmarkRunner,
    run_all_multidim_examples
)


def test_grid_2d_3d_construction_spacing_integration_and_memory_limits():
    """Tests 1, 2, 3, 4 & 17: 2D/3D grid construction, spacing, multi-D quadrature, and memory guardrails."""
    g2 = Grid2D((0.0, 2.0), (-1.0, 3.0), nx=21, ny=41)
    assert g2.dimensions == 2
    assert np.isclose(g2.dx, 0.1)
    assert np.isclose(g2.dy, 0.1)
    assert g2.active_shape(interior_only=True) == (19, 39)
    assert int(np.sum(g2.boundary_mask())) == (21 * 41 - 19 * 39)

    # 2D integral of sin(pi*x/2) * 1 over [0, 2] x [-1, 3] = (4/pi) * 4 = 16/pi
    xm, ym = g2.coordinates()
    f2 = np.sin(0.5 * math.pi * xm)
    assert np.isclose(g2.integrate(f2, method="simpson"), 16.0 / math.pi, rtol=1e-4)

    # 3D grid & integral of 1 over [0, 2] x [0, 3] x [0, 4] = 24.0
    g3 = Grid3D((0.0, 2.0), (0.0, 3.0), (0.0, 4.0), nx=9, ny=11, nz=13)
    assert g3.dimensions == 3
    assert np.isclose(g3.integrate(np.ones(g3.shape), method="simpson"), 24.0, atol=1e-10)

    # Memory limit guardrail rejects huge 3D allocation cleanly before allocating
    with pytest.raises(MemoryError, match="exceeding max_memory_mb"):
        Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=400, ny=400, nz=400, max_memory_mb=64.0)

    # Invalid spacing / bounds rejected
    with pytest.raises(ValueError, match="Invalid bounds"):
        Grid2D((2.0, 1.0), (0.0, 1.0), nx=10, ny=10)


def test_multidim_potential_library_and_dimension_validation():
    """Test 5: Evaluate all required 2D/3D potentials and reject dimension mismatches."""
    g2 = Grid2D((-2.0, 2.0), (-2.0, 2.0), nx=11, ny=11)
    g3 = Grid3D((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), nx=7, ny=7, nz=7)

    p2_list = [
        InfiniteSquareWell2D(2.0, 2.0, center=(0.0, 0.0)),
        IsotropicHarmonicOscillator2D(1.0, 1.0),
        AnisotropicHarmonicOscillator2D(1.0, 1.0, 2.0),
        SeparablePotential2D(HarmonicOscillator(omega=1.0), HarmonicOscillator(omega=1.5)),
        DoubleWell2D(a=0.5, b=2.0, ky=1.0),
        FiniteBarrier2D(height=4.0, width_x=1.0, width_y=1.0)
    ]
    for pot in p2_list:
        vals = pot.evaluate_on_grid(g2, interior_only=True)
        assert vals.shape == g2.active_shape(interior_only=True)
        assert np.all(np.isfinite(vals))

    p3_list = [
        InfiniteCubicBox3D(2.0, 2.0, 2.0, center=(0.0, 0.0, 0.0)),
        IsotropicHarmonicOscillator3D(1.0, 1.0),
        AnisotropicHarmonicOscillator3D(1.0, 1.0, 1.2, 1.5),
        SeparablePotential3D(HarmonicOscillator(), HarmonicOscillator(), HarmonicOscillator()),
        SphericallySymmetricPotential3D(lambda r: 0.5 * (r ** 2)),
        RadialCoulombSoftCore3D(strength=1.0, softening=0.3)
    ]
    for pot in p3_list:
        vals = pot.evaluate_on_grid(g3, interior_only=True)
        assert vals.shape == g3.active_shape(interior_only=True)
        assert np.all(np.isfinite(vals))

    # Reject applying a 2D potential to a 3D grid or wrong coordinate count
    with pytest.raises(ValueError, match="Dimension mismatch"):
        p2_list[1].evaluate_on_grid(g3)
    with pytest.raises(ValueError, match="expects exactly 2"):
        p2_list[1](0.0, 0.0, 0.0)


def test_hamiltonian_2d_3d_sparse_hermiticity_and_validation():
    """Tests 6, 7 & 8: Sparse 2D/3D Hamiltonian construction, CSR sparsity, Hermiticity, and dense guard."""
    g2 = Grid2D((-4.0, 4.0), (-4.0, 4.0), nx=25, ny=25)
    h2 = Hamiltonian2D(g2, IsotropicHarmonicOscillator2D()).build_sparse()
    assert h2.shape == (23 * 23, 23 * 23)
    assert HermiticityAnalyzer().is_hermitian(h2)[0] is True
    # 5-point 2D stencil has at most 5 nonzeros per row
    assert h2.nnz <= 5 * h2.shape[0]

    g3 = Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=11, ny=11, nz=11)
    h3_obj = Hamiltonian3D(g3, InfiniteCubicBox3D(1.0, 1.0, 1.0))
    h3 = h3_obj.build_sparse()
    assert h3.shape == (9 ** 3, 9 ** 3)
    assert HermiticityAnalyzer().is_hermitian(h3)[0] is True
    assert h3.nnz <= 7 * h3.shape[0]

    # Dense build guard refuses large matrix
    with pytest.raises(MemoryError, match="Refusing to allocate dense"):
        h3_obj.build_dense(max_dense_dim=500)


def test_2d_benchmarks_residuals_normalization_observables_and_degeneracies():
    """Tests 9, 10, 11, 12, 13, 14 & 15: 2D box & QHO accuracy, residuals, normalization, observables & L_z."""
    # 1. 2D Infinite Square Well: E(1,1)=pi^2, E(1,2)=E(2,1)=2.5*pi^2 (2-fold degenerate)
    g2_box = Grid2D((0.0, 1.0), (0.0, 1.0), nx=35, ny=35)
    pot_box = InfiniteSquareWell2D(1.0, 1.0, center=(0.5, 0.5))
    res_box = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(g2_box, pot_box)

    assert res_box.converged is True
    assert res_box.max_residual < 1e-7
    cmp_box = MultiDimensionalAnalyticalBenchmarks.compare_result("infinite_square_well_2d", res_box)
    assert cmp_box.max_relative_error < 1e-2
    assert cmp_box.degeneracy_match is True
    assert [1, 2] in cmp_box.detected_degeneracies

    # Wavefunction normalization, orthogonality & quadrant probability conservation
    wf0 = res_box.wavefunctions[0]
    assert np.isclose(wf0.norm, 1.0, atol=1e-4)
    assert wf0.is_orthogonal_to(res_box.wavefunctions[1], tolerance=1e-4)
    # By symmetry, half-box [0, 0.5] x [0, 1] contains 50% of ground-state probability
    assert np.isclose(wf0.probability_in_region([(0.0, 0.5), (0.0, 1.0)]), 0.5, atol=2e-2)

    # 2. 2D Isotropic Harmonic Oscillator: E = 1, 2, 2, 3, 3, 3
    g2_ho = Grid2D((-6.0, 6.0), (-6.0, 6.0), nx=35, ny=35)
    pot_ho = IsotropicHarmonicOscillator2D(1.0, 1.0)
    res_ho = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=6)).solve(g2_ho, pot_ho)
    cmp_ho = MultiDimensionalAnalyticalBenchmarks.compare_result("harmonic_oscillator_2d", res_ho)
    assert cmp_ho.max_absolute_error < 2e-2
    assert cmp_ho.degeneracy_match is True

    # Observables on ground state: <x>=<y>=0, <p_x>=<p_y>=0, <T>=<V>=0.5, <L_z>=0
    obs = MultiDimensionalObservableEngine.analyze(res_ho.wavefunctions[0], pot_ho)
    assert np.isclose(obs.expectation_position["x"], 0.0, atol=1e-4)
    assert np.isclose(obs.expectation_position["y"], 0.0, atol=1e-4)
    assert np.isclose(obs.kinetic_energy, 0.5, atol=2e-2)
    assert np.isclose(obs.potential_energy, 0.5, atol=2e-2)
    assert np.isclose(obs.expectation_angular_momentum["L_z"], 0.0, atol=1e-4)

    # Verify complex m_l = +1 vortex eigenstate (x + i*y) exp(-(x^2+y^2)/2) gives <L_z> = +1.0
    xm, ym = g2_ho.coordinates()
    psi_ml1 = (xm + 1j * ym) * np.exp(-0.5 * (xm ** 2 + ym ** 2))
    wf_vortex = Wavefunction2D(g2_ho, psi_ml1, energy=2.0, normalize=True)
    lz_op = MultiDimensionalObservableEngine.build_angular_momentum_operator(g2_ho, "z", hbar=1.0)
    lz_exp = MultiDimensionalObservableEngine.expectation_operator(lz_op, wf_vortex)
    assert np.isclose(lz_exp, 1.0, atol=2e-2)


def test_3d_cubic_box_and_3d_harmonic_oscillator_benchmarks():
    """Tests 9, 10, 11, 14 & 15: 3D cubic box & 3D QHO ground + 3-fold degenerate excited levels."""
    # 3D Infinite Cubic Box: E(1,1,1) = 1.5*pi^2, E(2,1,1)=E(1,2,1)=E(1,1,2) = 3.0*pi^2
    g3_box = Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=15, ny=15, nz=15)
    pot_box = InfiniteCubicBox3D(1.0, 1.0, 1.0, center=(0.5, 0.5, 0.5))
    res_box = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(g3_box, pot_box)

    assert res_box.converged is True
    assert res_box.max_residual < 1e-6
    assert np.isclose(res_box.wavefunctions[0].norm, 1.0, atol=1e-3)
    cmp_box = MultiDimensionalAnalyticalBenchmarks.compare_result("infinite_cubic_box_3d", res_box, degeneracy_tolerance=1e-2)
    assert cmp_box.max_relative_error < 2e-2
    assert cmp_box.degeneracy_match is True
    assert [1, 2, 3] in cmp_box.detected_degeneracies

    # 3D Isotropic Harmonic Oscillator: E = 1.5, 2.5, 2.5, 2.5
    g3_ho = Grid3D((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5), nx=15, ny=15, nz=15)
    pot_ho = IsotropicHarmonicOscillator3D(1.0, 1.0)
    res_ho = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(g3_ho, pot_ho)
    cmp_ho = MultiDimensionalAnalyticalBenchmarks.compare_result("harmonic_oscillator_3d", res_ho, degeneracy_tolerance=1e-2)
    assert cmp_ho.max_absolute_error < 0.1
    assert cmp_ho.degeneracy_match is True


def test_multidim_grid_convergence():
    """Test 16: Verify O(h^2) monotonic grid convergence in 2D and 3D."""
    conv_2d = MultiDimensionalAnalyticalBenchmarks.grid_convergence_study(
        "infinite_square_well_2d", points_per_axis=[11, 21, 31], accuracy_order=2
    )
    assert conv_2d.is_monotonically_converging is True
    assert conv_2d.estimated_convergence_order is not None
    assert 1.85 <= conv_2d.estimated_convergence_order <= 2.15

    conv_3d = MultiDimensionalAnalyticalBenchmarks.grid_convergence_study(
        "infinite_cubic_box_3d", points_per_axis=[9, 13, 17], accuracy_order=2
    )
    assert conv_3d.is_monotonically_converging is True
    assert conv_3d.ground_energy_errors[-1] < conv_3d.ground_energy_errors[0]


def test_multidim_visualization_milestone21_milestone22_and_examples(tmp_path):
    """Tests 18, 19 & 20: 2D/3D visualizations, export, M21 verification, M22 runner & 5 examples."""
    g2 = Grid2D((-5.0, 5.0), (-5.0, 5.0), nx=25, ny=25)
    pot2 = IsotropicHarmonicOscillator2D(1.0, 1.0)

    # Milestone 22 experiment runner (includes Milestone 21 verification)
    exp_res = MultiDimensionalExperimentRunner.run_experiment(
        title="2D QHO Automated Run",
        model_name="harmonic_oscillator_2d",
        grid=g2,
        potential=pot2,
        num_eigenvalues=3
    )
    assert exp_res.succeeded is True
    assert exp_res.verification_status in (VerificationStatus.VERIFIED, VerificationStatus.VERIFIED_WITH_WARNINGS)
    assert exp_res.verification_report is not None

    # Performance profiling
    perf = MultiDimensionalBenchmarkRunner.profile_solve(g2, pot2, num_eigenvalues=2)
    assert perf.solve_time_seconds >= 0.0 and perf.sparse_nnz > 0

    # 2D & 3D visualizations + Milestone 20 PNG/SVG/HTML export
    viz = MultiDimensionalVisualizer()
    try:
        wf2 = exp_res.raw_objects["solver_result"].wavefunctions[0]
        fig2d, d2d = viz.plot_2d_density_heatmap(wf2, component="density", backend="matplotlib")
        assert isinstance(fig2d, MplFigure)
        assert d2d["z"].shape == g2.shape
        png_out = ScientificExportEngine.export_figure(fig2d, tmp_path / "wf2d.png", dpi=100)
        assert png_out.exists() and png_out.stat().st_size > 0

        fig_pot, _ = viz.plot_2d_potential_landscape(g2, pot2, surface_3d=False, backend="plotly")
        assert isinstance(fig_pot, go.Figure)

        g3 = Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=11, ny=11, nz=11)
        res3 = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=1)).solve(g3, InfiniteCubicBox3D())
        fig_sl, d_sl = viz.plot_3d_slices(res3.wavefunctions[0], backend="matplotlib")
        assert isinstance(fig_sl, MplFigure)
        assert d_sl["xy_slice"].shape == (11, 11)

        fig_iso, d_iso = viz.plot_3d_isosurface(res3.wavefunctions[0])
        assert isinstance(fig_iso, go.Figure)
        assert d_iso["max_density"] > 0.0
    finally:
        viz.pm.figures.close_all()

    # All 5 runnable examples execute cleanly
    ex_all = run_all_multidim_examples(render_plots=False)
    assert len(ex_all) == 5
    assert ex_all["example_1"]["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")
    assert ex_all["example_2"]["verification_status"] in ("VERIFIED", "VERIFIED_WITH_WARNINGS")
    assert ex_all["example_5"]["doublet_splitting"] >= 0.0


def test_1d_backward_compatibility_regression():
    """Test 21: Existing 1D SpatialGrid & OptimizationEngine APIs continue working unmodified."""
    grid_1d = SpatialGrid(-7.0, 7.0, 200, boundary_condition=BoundaryCondition.DIRICHLET)
    ho_1d = HarmonicOscillator(mass=1.0, omega=1.0)
    res_1d = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False)).solve_system(
        grid_1d, ho_1d, num_eigenvalues=3
    )
    np.testing.assert_allclose(res_1d.energies, [0.5, 1.5, 2.5], atol=1e-3)

    # Grid1D interoperates cleanly with existing SpatialGrid
    g1 = Grid1D.from_spatial_grid(grid_1d)
    assert g1.dimensions == 1
    assert np.allclose(g1.x, grid_1d.grid)
