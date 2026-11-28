from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials import (
    HarmonicOscillator,
    FiniteSquareWell,
    BarrierPotential,
    FreeParticle
)
from schrodinger.optimization import OptimizationEngine, OptimizationConfig
from schrodinger.scattering import ScatteringConfig, ScatteringEngine, ResonanceAnalyzer
from schrodinger.wavepackets import GaussianWavepacketGenerator, WavepacketDynamicsAnalyzer
from schrodinger.dynamics import IntegratorType
from schrodinger.perturbation import MonomialPotential, PerturbationSystem
from schrodinger.statistical import TemperatureSweepEngine

from .config import BackendType, PlotManager
from .wavefunction_visualizer import EnergyEigenstateVisualizer, ProbabilityDensityVisualizer
from .scattering_visualizer import ScatteringVisualizer
from .animation_engine import AnimationEngine, AnimationConfig
from .perturbation_visualizer import PerturbationVisualizer
from .statistical_visualizer import StatisticalMechanicsVisualizer


@dataclass
class ParameterSpec:
    """Validated range specification for an interactive physics parameter."""
    name: str
    default: float
    min_value: float
    max_value: float
    step: float
    description: str

    def validate(self, value: float) -> float:
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Parameter '{self.name}' must be a finite number. Received: {value}")
        val = float(value)
        if val < self.min_value or val > self.max_value:
            raise ValueError(
                f"Parameter '{self.name}'={val} is outside allowed range [{self.min_value}, {self.max_value}]."
            )
        return val


class InteractiveParameterExplorer:
    """
    Decoupled interactive parameter exploration controller.
    Validates user parameter ranges, caches computed solver outputs by parameter
    fingerprint to prevent redundant recalculations, supports reset-to-default,
    and delegates rendering to Milestone 20 visualizers.
    """

    DEFAULT_SPECS: Dict[str, ParameterSpec] = {
        "mass": ParameterSpec("mass", 1.0, 0.1, 10.0, 0.1, "Particle mass m"),
        "potential_depth": ParameterSpec("potential_depth", 8.0, 0.5, 50.0, 0.5, "Finite well depth V_0"),
        "potential_width": ParameterSpec("potential_width", 2.0, 0.2, 10.0, 0.2, "Well width L"),
        "omega": ParameterSpec("omega", 1.0, 0.2, 5.0, 0.1, "Harmonic oscillator frequency ω"),
        "barrier_height": ParameterSpec("barrier_height", 5.0, 0.5, 30.0, 0.5, "Tunneling barrier height V_0"),
        "barrier_width": ParameterSpec("barrier_width", 1.2, 0.1, 5.0, 0.1, "Tunneling barrier width L"),
        "perturbation_strength": ParameterSpec("perturbation_strength", 0.02, -0.5, 0.5, 0.005, "Perturbation λ"),
        "wavepacket_x0": ParameterSpec("wavepacket_x0", -2.5, -8.0, 8.0, 0.25, "Initial wavepacket center x_0"),
        "wavepacket_k0": ParameterSpec("wavepacket_k0", 2.0, -6.0, 6.0, 0.25, "Initial wavepacket momentum k_0"),
        "temperature": ParameterSpec("temperature", 1.5, 0.05, 20.0, 0.1, "Thermal temperature T"),
        "t_end": ParameterSpec("t_end", 1.0, 0.1, 5.0, 0.1, "Time evolution duration t_end"),
        "dt": ParameterSpec("dt", 5e-3, 5e-4, 5e-2, 5e-4, "Time evolution step dt")
    }

    def __init__(
        self,
        plot_manager: Optional[PlotManager] = None,
        cache_size: int = 32
    ):
        self.pm = plot_manager if plot_manager is not None else PlotManager()
        self._specs: Dict[str, ParameterSpec] = dict(self.DEFAULT_SPECS)
        self._values: Dict[str, float] = {k: spec.default for k, spec in self._specs.items()}
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @property
    def parameters(self) -> Dict[str, float]:
        return dict(self._values)

    @property
    def specifications(self) -> Dict[str, ParameterSpec]:
        return dict(self._specs)

    def update_parameters(self, **kwargs: float) -> Dict[str, float]:
        """Validates and updates one or more parameters."""
        for key, val in kwargs.items():
            if key not in self._specs:
                raise KeyError(f"Unknown explorer parameter '{key}'. Available: {sorted(self._specs.keys())}")
            self._values[key] = self._specs[key].validate(val)
        return self.parameters

    def reset_defaults(self) -> Dict[str, float]:
        """Resets all parameters to their documented default values."""
        self._values = {k: spec.default for k, spec in self._specs.items()}
        return self.parameters

    def _cache_key(self, task_name: str, relevant_keys: List[str]) -> str:
        payload = {"task": task_name, "params": {k: self._values[k] for k in sorted(relevant_keys)}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _get_or_compute(self, task_name: str, relevant_keys: List[str], compute_fn) -> Any:
        key = self._cache_key(task_name, relevant_keys)
        if key in self._cache:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return self._cache[key]
        self.cache_misses += 1
        result = compute_fn()
        self._cache[key] = result
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result

    def render_eigenstates(
        self,
        num_states: int = 4,
        grid_points: int = 200,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Renders Harmonic Oscillator eigenstates for current (mass, omega)."""
        def _compute():
            grid = SpatialGrid(-7.0, 7.0, grid_points, boundary_condition=BoundaryCondition.DIRICHLET)
            ho = HarmonicOscillator(mass=self._values["mass"], omega=self._values["omega"])
            eng = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False, run_stability_check=False))
            res = eng.solve_system(grid, ho, num_eigenvalues=num_states, mass=self._values["mass"], hbar=1.0)
            return grid, ho, res.wavefunctions

        grid, ho, wfs = self._get_or_compute("eigenstates", ["mass", "omega"], _compute)
        viz = EnergyEigenstateVisualizer(self.pm)
        return viz.plot_eigenstates_on_potential(grid, ho, wfs, backend=backend)

    def render_tunneling(
        self,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Renders barrier tunneling T(E) and R(E) for current (mass, barrier_height, barrier_width)."""
        def _compute():
            barrier = BarrierPotential(height=self._values["barrier_height"], width=self._values["barrier_width"])
            energies = np.linspace(0.2, max(2.0 * self._values["barrier_height"], 6.0), 120)
            analyzer = ResonanceAnalyzer(ScatteringConfig(mass=self._values["mass"], hbar=1.0))
            return analyzer.analyze_spectrum(barrier, energies=energies)

        report = self._get_or_compute("tunneling", ["mass", "barrier_height", "barrier_width"], _compute)
        return ScatteringVisualizer(self.pm).plot_transmission_reflection(report, backend=backend)

    def render_wavepacket_animation(
        self,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """Renders wavepacket evolution animation for current (mass, wavepacket_x0, wavepacket_k0, t_end, dt)."""
        def _compute():
            grid = SpatialGrid(-12.0, 12.0, 180, boundary_condition=BoundaryCondition.DIRICHLET)
            wf0 = GaussianWavepacketGenerator.generate(
                grid, x0=self._values["wavepacket_x0"], sigma=0.7, k0=self._values["wavepacket_k0"], mass=self._values["mass"]
            )
            analyzer = WavepacketDynamicsAnalyzer(mass=self._values["mass"], hbar=1.0)
            return analyzer.simulate(
                grid, FreeParticle(), wf0,
                t_end=self._values["t_end"], dt=self._values["dt"],
                method=IntegratorType.SPLIT_OPERATOR, save_every=4
            )

        dyn = self._get_or_compute("wavepacket", ["mass", "wavepacket_x0", "wavepacket_k0", "t_end", "dt"], _compute)
        return AnimationEngine(self.pm).animate_evolution(dyn, potential=FreeParticle(), anim_config=AnimationConfig(max_frames=30), backend=backend)

    def render_perturbation(
        self,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Renders quartic perturbation comparison for current (mass, omega, perturbation_strength)."""
        def _compute():
            grid = SpatialGrid(-7.0, 7.0, 180, boundary_condition=BoundaryCondition.DIRICHLET)
            ho = HarmonicOscillator(mass=self._values["mass"], omega=self._values["omega"])
            sys = PerturbationSystem.from_single_channel(
                grid, ho, MonomialPotential(power=4, coeff=1.0),
                lambda_strength=self._values["perturbation_strength"],
                num_unperturbed_states=8, mass=self._values["mass"]
            )
            nd_res = sys.solve_non_degenerate(target_states=[0, 1, 2], order=2)
            exact = sys.solve_exact_numerical(num_states=3)
            return nd_res, exact

        nd_res, exact = self._get_or_compute("perturbation", ["mass", "omega", "perturbation_strength"], _compute)
        return PerturbationVisualizer(self.pm).plot_energy_corrections(nd_res, exact_numerical_energies=exact, backend=backend)

    def render_thermodynamics(
        self,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Renders thermodynamic properties up to current temperature for current omega."""
        def _compute():
            energies = [self._values["omega"] * (n + 0.5) for n in range(15)]
            t_max = max(self._values["temperature"], 0.5)
            return TemperatureSweepEngine.run_sweep(energies, t_min=0.05, t_max=t_max, num_points=30, scale="log")

        sweep = self._get_or_compute("thermodynamics", ["omega", "temperature"], _compute)
        return StatisticalMechanicsVisualizer(self.pm).plot_thermodynamic_overview(sweep, log_x=True, backend=backend)


class InteractiveAnalysisEngine:
    """
    High-level interactive analysis service that wires InteractiveParameterExplorer
    to ScientificDashboard without embedding any physics inside dashboard code.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()
        self.explorer = InteractiveParameterExplorer(self.pm)

    def build_default_dashboard(self, backend: BackendType = "plotly"):
        """Populates an 11-section ScientificDashboard from validated solver outputs."""
        from .dashboard import ScientificDashboard
        from schrodinger.potentials import InfiniteSquareWell, MorsePotential
        from schrodinger.coupled import CoupledQuantumSystem
        from schrodinger.quantum_info import EntanglementAnalyzer
        from .potential_visualizer import PotentialVisualizer
        from .wavefunction_visualizer import WavefunctionVisualizer
        from .coupled_visualizer import CoupledSystemVisualizer
        from .quantum_info_visualizer import QuantumInformationVisualizer

        dash = ScientificDashboard(title="Schrödinger Equation Solver — Interactive Scientific Dashboard")

        # 1. System Explorer & 4. Energy Spectrum
        fig_eig, _ = self.explorer.render_eigenstates(backend=backend)
        dash.register_figure("system_explorer", fig_eig, description="Interactive Harmonic Oscillator Eigenstates & Energy Levels", parameters=self.explorer.parameters)
        dash.register_figure("energy_spectrum", fig_eig, description="Bound-State Energy Eigenvalues on Potential Well")

        # 2. Potential Visualizer
        grid = SpatialGrid(-6.0, 6.0, 200)
        fig_pot, _ = PotentialVisualizer(self.pm).plot_potential(
            grid, [HarmonicOscillator(omega=1.0), MorsePotential(dissociation_energy=8.0, width_parameter=0.5)], backend=backend
        )
        dash.register_figure("potential_visualizer", fig_pot, description="Comparison of Quantum Potential Energy Curves")

        # 3. Wavefunction Lab & 5. Probability Analysis
        wfs = OptimizationEngine(OptimizationConfig(enable_cache=False, monitor_performance=False)).solve_system(
            grid, HarmonicOscillator(omega=1.0), num_eigenvalues=3
        ).wavefunctions
        fig_wf, _ = WavefunctionVisualizer(self.pm).plot_wavefunction(wfs, component="real", backend=backend)
        fig_prob, _ = ProbabilityDensityVisualizer(self.pm).plot_probability_analysis(
            wfs[:2], highlight_interval=(-1.5, 1.5), backend=backend
        )
        dash.register_figure("wavefunction_lab", fig_wf, description="Normalized Quantum Wavefunctions")
        dash.register_figure("probability_analysis", fig_prob, description="Probability Densities & Cumulative Distributions")

        # 6. Tunneling Explorer
        fig_tun, _ = self.explorer.render_tunneling(backend=backend)
        dash.register_figure("tunneling_explorer", fig_tun, description="Barrier Tunneling Transmission & Reflection Spectra")

        # 7. Wavepacket Animation Lab
        fig_anim, _, _ = self.explorer.render_wavepacket_animation(backend=backend)
        dash.register_figure("wavepacket_animation", fig_anim, description="Time-Dependent Gaussian Wavepacket Propagation")

        # 8. Coupled Systems Explorer
        c_grid = SpatialGrid(0.0, np.pi, 80)
        well = InfiniteSquareWell(width=np.pi, center=0.5 * np.pi)
        c_res = CoupledQuantumSystem.from_channels(c_grid, [well, well], couplings={(0, 1): 0.25}).solve_eigenstates(num_eigenvalues=4)
        fig_coup, _ = CoupledSystemVisualizer(self.pm).plot_channel_populations(c_res, backend=backend)
        dash.register_figure("coupled_systems", fig_coup, description="Two-Channel Coupled Eigenstate Populations")

        # 9. Perturbation Analysis
        fig_pert, _ = self.explorer.render_perturbation(backend=backend)
        dash.register_figure("perturbation_analysis", fig_pert, description="Quartic Anharmonic Perturbation vs. Numerical Energies")

        # 10. Quantum Information Lab
        bell = EntanglementAnalyzer.bell_state("phi+")
        fig_qi, _ = QuantumInformationVisualizer(self.pm).plot_density_matrix_heatmap(bell.density_matrix, backend=backend)
        dash.register_figure("quantum_information", fig_qi, description="Bell-State Density Matrix Heatmap")

        # 11. Thermal Physics Explorer
        fig_th, _ = self.explorer.render_thermodynamics(backend=backend)
        dash.register_figure("thermal_physics", fig_th, description="Canonical Thermodynamic Quantities vs. Temperature")

        return dash
