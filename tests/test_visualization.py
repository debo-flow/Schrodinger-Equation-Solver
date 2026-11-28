import csv
import json
import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure
import plotly.graph_objects as go

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import (
    InfiniteSquareWell,
    FiniteSquareWell,
    HarmonicOscillator,
    DoubleWell,
    MorsePotential,
    PoschlTellerPotential,
    QuarticAnharmonicOscillator,
    PeriodicPotential,
    StepPotential,
    BarrierPotential,
    CoulombLikePotential,
    FreeParticle
)
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.scattering import ScatteringEngine, ResonanceAnalyzer
from schrodinger.wavepackets import GaussianWavepacketGenerator, WavepacketDynamicsAnalyzer
from schrodinger.dynamics import IntegratorType
from schrodinger.coupled import CoupledQuantumSystem
from schrodinger.perturbation import (
    MonomialPotential,
    PerturbationSystem,
    PerturbationConvergenceAnalyzer,
    RayleighRitzSolver
)
from schrodinger.quantum_info import (
    DensityMatrix,
    EntanglementAnalyzer,
    QuantumFidelityAnalyzer
)
from schrodinger.statistical import (
    TemperatureSweepEngine,
    ThermalPopulationAnalyzer,
    QuantumStatisticsEngine
)
from schrodinger.visualization import (
    PlotConfiguration,
    ColorScaleManager,
    VisualizationEngine,
    AnimationConfig,
    InteractiveParameterExplorer,
    ScientificDashboard
)


def _solve_ho(points: int = 120, num_states: int = 3):
    grid = SpatialGrid(-6.0, 6.0, points, boundary_condition=BoundaryCondition.DIRICHLET)
    ho = HarmonicOscillator(mass=1.0, omega=1.0)
    res = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False)).solve_system(
        grid, ho, num_eigenvalues=num_states
    )
    return grid, ho, res.wavefunctions


def test_wavefunction_and_complex_component_plot_data():
    """Tests 1 & 6: Wavefunction real/imag/abs/density/complex plotting across both backends."""
    grid = SpatialGrid(-8.0, 8.0, 150)
    wf = GaussianWavepacketGenerator.generate(grid, x0=0.5, sigma=0.8, k0=2.0)

    viz = VisualizationEngine()
    try:
        fig_mpl, data_c = viz.wavefunctions.plot_wavefunction([wf], component="complex", backend="matplotlib")
        assert isinstance(fig_mpl, MplFigure)
        assert data_c["grid_points"] == 150
        comps = data_c["series"][0]["components"]
        np.testing.assert_allclose(comps["real"], np.real(wf.psi))
        np.testing.assert_allclose(comps["imag"], np.imag(wf.psi))
        np.testing.assert_allclose(comps["abs"], np.abs(wf.psi))
        # Verify imaginary part is genuinely non-zero due to carrier exp(i*k0*x)
        assert np.max(np.abs(comps["imag"])) > 0.1

        fig_ply, data_d = viz.wavefunctions.plot_wavefunction([wf], component="density", backend="plotly")
        assert isinstance(fig_ply, go.Figure)
        np.testing.assert_allclose(data_d["series"][0]["components"]["density"], wf.probability_density)
    finally:
        viz.close_all()


def test_probability_density_and_interval_integration():
    """Test 2: Probability density, CDF monotonicity, and spatial interval integration."""
    grid, _, wfs = _solve_ho(points=150, num_states=2)
    viz = VisualizationEngine()
    try:
        fig, data = viz.probabilities.plot_probability_analysis(
            wfs, highlight_interval=(-1.0, 1.0), show_cumulative=True, backend="matplotlib"
        )
        assert isinstance(fig, MplFigure)
        st0 = data["states"][0]
        assert np.isclose(st0["normalization_integral"], 1.0, atol=1e-4)
        assert np.isclose(st0["cumulative"][-1], 1.0, atol=1e-3)
        assert np.all(np.diff(st0["cumulative"]) >= -1e-12)
        # Ground-state QHO probability inside [-1, 1] is erf(1) ≈ 0.8427
        assert 0.80 < st0["interval_probability"] < 0.88
    finally:
        viz.close_all()


def test_energy_eigenstate_overlay_preserves_physical_energies():
    """Test 3: Energy level annotations match physical eigenvalues separately from visual scaling."""
    grid, ho, wfs = _solve_ho(points=120, num_states=3)
    viz = VisualizationEngine()
    try:
        fig, data = viz.eigenstates.plot_eigenstates_on_potential(
            grid, ho, wfs, amplitude_scale=0.4, show_probability_density=True, backend="matplotlib"
        )
        assert isinstance(fig, MplFigure)
        assert data["visualization_scale"] == 0.4
        np.testing.assert_allclose(data["physical_energies"], [wf.energy for wf in wfs])
        np.testing.assert_allclose(data["energy_differences"], np.diff([wf.energy for wf in wfs]))
        # Original wavefunctions must never be mutated by visualization scaling
        assert np.isclose(wfs[0].energy, data["physical_energies"][0])
    finally:
        viz.close_all()


def test_all_potential_models_discontinuities_infinities_and_turning_points():
    """Test 4: Evaluate and plot all built-in potentials including infinities and turning points."""
    grid = SpatialGrid(-4.0, 4.0, 161)
    potentials = [
        InfiniteSquareWell(width=4.0, center=0.0),
        FiniteSquareWell(depth=5.0, width=2.0, center=0.0),
        HarmonicOscillator(omega=1.0),
        DoubleWell(),
        MorsePotential(dissociation_energy=6.0, width_parameter=0.5),
        PoschlTellerPotential(depth=3.0, alpha=1.0),
        QuarticAnharmonicOscillator(quadratic_coeff=0.5, quartic_coeff=0.1),
        PeriodicPotential(amplitude=1.0, period=2.0),
        StepPotential(step_position=0.0, left_height=0.0, right_height=3.0),
        BarrierPotential(height=4.0, width=1.0, center=0.0),
        CoulombLikePotential(strength=1.0, softening=0.2)
    ]

    viz = VisualizationEngine()
    try:
        # Infinite square well flags physical infinities cleanly without crashing
        fig_isw, data_isw = viz.potentials.plot_potential(grid, [potentials[0]], backend="matplotlib")
        assert isinstance(fig_isw, MplFigure)
        assert data_isw["potentials"][0]["has_infinite_walls"] is True
        assert len(data_isw["potentials"][0]["infinite_wall_positions"]) >= 2

        # Harmonic oscillator classical turning points for E = 2.0 (0.5*x^2 = 2 -> x = +/- 2.0)
        fig_ho, data_ho = viz.potentials.plot_potential(
            grid, [potentials[2]], energy_levels=[2.0], highlight_turning_points=True, backend="plotly"
        )
        assert isinstance(fig_ho, go.Figure)
        tps = data_ho["turning_points"][2.0]
        assert len(tps) == 2
        np.testing.assert_allclose(sorted(tps), [-2.0, 2.0], atol=0.06)

        # All remaining potentials render cleanly
        fig_cmp, data_cmp = viz.potentials.plot_potential(grid, potentials[3:], backend="matplotlib")
        assert isinstance(fig_cmp, MplFigure)
        assert len(data_cmp["potentials"]) == len(potentials) - 3
    finally:
        viz.close_all()


def test_scattering_and_animation_visualization():
    """Tests 6 & 7: Scattering waves, R+T spectra, and precomputed TDSE animation frames."""
    viz = VisualizationEngine()
    try:
        barrier = BarrierPotential(height=5.0, width=1.0, center=0.0)
        state = ScatteringEngine().solve_scattering(barrier, energy=3.0)
        fig_s, data_s = viz.scattering.plot_scattering_state(state, potential=barrier, backend="matplotlib")
        assert isinstance(fig_s, MplFigure)
        assert data_s["conservation_error"] < 1e-10

        res_rep = ResonanceAnalyzer().analyze_spectrum(barrier, energies=np.linspace(0.5, 10.0, 40))
        fig_rt, data_rt = viz.scattering.plot_transmission_reflection(res_rep, backend="plotly")
        assert isinstance(fig_rt, go.Figure)
        np.testing.assert_allclose(data_rt["probability_sum"], 1.0, atol=1e-9)

        # Time-dependent wavepacket animation from precomputed trajectory
        grid = SpatialGrid(-10.0, 10.0, 128, boundary_condition=BoundaryCondition.DIRICHLET)
        wf0 = GaussianWavepacketGenerator.generate(grid, x0=-2.0, sigma=0.7, k0=2.0)
        dyn = WavepacketDynamicsAnalyzer().simulate(
            grid, FreeParticle(), wf0, t_end=0.4, dt=1e-2, method=IntegratorType.SPLIT_OPERATOR, save_every=4
        )
        fig_a, anim, f_data = viz.animations.animate_evolution(
            dyn, potential=FreeParticle(), anim_config=AnimationConfig(fps=15, max_frames=10), backend="matplotlib"
        )
        assert isinstance(fig_a, MplFigure)
        assert anim is not None
        assert f_data["num_frames"] >= 2
        assert np.allclose(f_data["norms"], 1.0, atol=1e-3)

        fig_a_ply, anim_none, _ = viz.animations.animate_evolution(
            dyn, anim_config=AnimationConfig(max_frames=8), backend="plotly"
        )
        assert isinstance(fig_a_ply, go.Figure)
        assert anim_none is None
        assert len(fig_a_ply.frames) >= 2
    finally:
        viz.close_all()


def test_coupled_and_perturbation_visualization():
    """Tests 8 & 9: Coupled channel plots and perturbation / Rayleigh-Ritz comparison data."""
    viz = VisualizationEngine()
    try:
        # Coupled system
        c_grid = SpatialGrid(0.0, math.pi, 60, boundary_condition=BoundaryCondition.DIRICHLET)
        well = InfiniteSquareWell(width=math.pi, center=0.5 * math.pi)
        c_sys = CoupledQuantumSystem.from_channels(c_grid, [well, well], couplings={(0, 1): 0.25})
        c_res = c_sys.solve_eigenstates(num_eigenvalues=2)

        fig_mc, data_mc = viz.coupled.plot_multi_component_state(c_res.eigenstates[0], layout="overlay")
        assert isinstance(fig_mc, MplFigure)
        np.testing.assert_allclose(data_mc["channel_populations"], [0.5, 0.5], atol=1e-4)

        fig_cp, data_cp = viz.coupled.plot_channel_populations(c_res)
        assert isinstance(fig_cp, MplFigure)
        assert data_cp["population_matrix"].shape == (2, 2)

        # Perturbation & Rayleigh-Ritz
        grid, ho, _ = _solve_ho(points=120, num_states=2)
        p_sys = PerturbationSystem.from_single_channel(
            grid, ho, MonomialPotential(power=4, coeff=1.0), lambda_strength=0.02, num_unperturbed_states=6
        )
        nd_res = p_sys.solve_non_degenerate(target_states=[0, 1], order=2)
        exact = p_sys.solve_exact_numerical(num_states=2)
        fig_p, data_p = viz.perturbation.plot_energy_corrections(nd_res, exact_numerical_energies=exact)
        assert isinstance(fig_p, MplFigure)
        assert len(data_p["second_order_energies"]) == 2

        conv = PerturbationConvergenceAnalyzer().scan_lambda(
            0, p_sys.unperturbed_energies, p_sys.perturbation_matrix,
            [0.01, 0.02], lambda l: float(p_sys.solve_exact_numerical(1, lambda_strength=l)[0])
        )
        fig_lc, data_lc = viz.perturbation.plot_lambda_convergence(conv)
        assert isinstance(fig_lc, MplFigure)
        assert len(data_lc["lambdas"]) == 2

        rr_conv = RayleighRitzSolver(grid, ho).convergence_study(
            [lambda x: np.exp(-0.5 * x ** 2), lambda x: np.exp(-0.8 * x ** 2)], basis_sizes=[1, 2]
        )
        fig_rr, data_rr = viz.perturbation.plot_rayleigh_ritz_convergence(rr_conv, reference_ground_energy=0.5)
        assert isinstance(fig_rr, MplFigure)
        assert len(data_rr["ground_energies"]) == 2
    finally:
        viz.close_all()


def test_quantum_info_and_statistical_visualization():
    """Tests 5 & 10: Density matrix heatmaps, entanglement, thermodynamic sweeps & distributions."""
    viz = VisualizationEngine()
    try:
        bell = EntanglementAnalyzer.bell_state("phi+")
        fig_hm, data_hm = viz.quantum_info.plot_density_matrix_heatmap(bell.density_matrix, mode="all")
        assert isinstance(fig_hm, MplFigure)
        assert data_hm["dimension"] == 4
        assert np.isclose(data_hm["trace"], 1.0, atol=1e-12)

        ent_rep = EntanglementAnalyzer.analyze_bipartite(bell, dim_a=2, dim_b=2)
        fig_sch, data_sch = viz.quantum_info.plot_schmidt_and_entanglement(ent_rep)
        assert isinstance(fig_sch, MplFigure)
        assert len(data_sch["schmidt_coefficients"]) == 2

        fid_rep = QuantumFidelityAnalyzer.compare(bell, EntanglementAnalyzer.bell_state("psi-"))
        fig_fid, data_fid = viz.quantum_info.plot_fidelity_comparison([fid_rep], ["Bell Pair"])
        assert isinstance(fig_fid, MplFigure)
        assert np.isclose(data_fid["fidelities"][0], 0.0, atol=1e-12)

        # Statistical mechanics plots
        sweep = TemperatureSweepEngine.run_sweep([0.0, 1.0, 2.0, 3.0], t_min=0.1, t_max=5.0, num_points=12, scale="log")
        fig_th, data_th = viz.statistical.plot_thermodynamic_overview(sweep, log_x=True)
        assert isinstance(fig_th, MplFigure)
        assert data_th["log_x"] is True
        assert len(data_th["heat_capacities"]) == 12

        pop_rep = ThermalPopulationAnalyzer.analyze([0.0, 1.0, 2.0], temperature=1.0)
        fig_pop, _ = viz.statistical.plot_thermal_populations(pop_rep)
        assert isinstance(fig_pop, MplFigure)

        e_grid = np.linspace(0.2, 5.0, 30)
        be = QuantumStatisticsEngine.analyze_distribution("bose_einstein", e_grid, temperature=1.0, chemical_potential=0.0)
        fd = QuantumStatisticsEngine.analyze_distribution("fermi_dirac", e_grid, temperature=1.0, chemical_potential=2.0)
        fig_qs, data_qs = viz.statistical.plot_quantum_statistics([be, fd])
        assert isinstance(fig_qs, MplFigure)
        assert len(data_qs["distributions"]) == 2
    finally:
        viz.close_all()


def test_export_engine_interactive_explorer_dashboard_and_invalid_params(tmp_path):
    """Tests 11 & 12: PNG/SVG/PDF/HTML/CSV/JSON exports, parameter caching, dashboard & error checks."""
    viz = VisualizationEngine()
    try:
        grid, ho, wfs = _solve_ho(points=100, num_states=2)
        fig_mpl, data = viz.wavefunctions.plot_wavefunction(wfs, component="real", backend="matplotlib")
        fig_ply, _ = viz.wavefunctions.plot_wavefunction(wfs, component="real", backend="plotly")

        # Static PNG, SVG, PDF + transparent background
        for ext in ("png", "svg", "pdf"):
            out = viz.exporter.export_figure(fig_mpl, tmp_path / f"wf.{ext}", dpi=120, transparent=(ext == "png"))
            assert out.exists() and out.stat().st_size > 0

        # Interactive HTML & JSON/CSV numerical exports
        html_out = viz.exporter.export_figure(fig_ply, tmp_path / "wf.html")
        assert html_out.exists() and html_out.stat().st_size > 0

        json_out = viz.exporter.export_data_json(data, tmp_path / "wf_data.json")
        parsed = json.loads(json_out.read_text(encoding="utf-8"))
        assert parsed["grid_points"] == 100

        csv_out = viz.exporter.export_data_csv(
            {"x": wfs[0].x, "psi0_real": np.real(wfs[0].psi), "density": wfs[0].probability_density},
            tmp_path / "wf_data.csv"
        )
        with csv_out.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["x", "psi0_real", "density"]
        assert len(rows) == 101

        # InteractiveParameterExplorer validation, caching, and reset-to-default
        explorer = InteractiveParameterExplorer(viz.plot_manager)
        explorer.render_eigenstates(backend="matplotlib")
        assert explorer.cache_misses == 1 and explorer.cache_hits == 0
        explorer.render_eigenstates(backend="matplotlib")
        assert explorer.cache_hits == 1

        explorer.update_parameters(omega=2.0)
        explorer.render_eigenstates(backend="matplotlib")
        assert explorer.cache_misses == 2

        explorer.reset_defaults()
        assert explorer.parameters["omega"] == 1.0

        # Dashboard HTML generation with all 11 sections + error state
        dash = ScientificDashboard(title="Test Quantum Dashboard")
        assert len(dash.sections) == 11
        dash.register_figure("wavefunction_lab", fig_ply, description="Interactive Wavefunctions", parameters={"omega": 1.0})
        dash.register_figure("energy_spectrum", fig_mpl, description="Static Figure Embed")
        dash.set_section_error("tunneling_explorer", "Example error state")
        dash_path = dash.export_html(tmp_path / "dashboard.html")
        content = dash_path.read_text(encoding="utf-8")
        assert "11. Thermal Physics Explorer" in content
        assert "Example error state" in content

        # Invalid visualization parameter checks
        with pytest.raises(ValueError, match="Unsupported visualization backend"):
            PlotConfiguration(backend="invalid_backend")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="outside allowed range"):
            explorer.update_parameters(omega=-5.0)
        with pytest.raises(ValueError, match="Unsupported static figure format"):
            viz.exporter.export_figure(fig_mpl, tmp_path / "bad.bmp")
        with pytest.raises(ValueError, match="Unknown color palette"):
            ColorScaleManager.get_palette("nonexistent")
    finally:
        viz.close_all()
        assert viz.figures.open_count == 0
