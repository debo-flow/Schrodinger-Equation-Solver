from typing import Optional
from .config import PlotConfiguration, FigureManager, PlotManager
from .export_engine import ScientificExportEngine
from .wavefunction_visualizer import (
    WavefunctionVisualizer,
    ProbabilityDensityVisualizer,
    EnergyEigenstateVisualizer
)
from .potential_visualizer import PotentialVisualizer
from .scattering_visualizer import ScatteringVisualizer
from .animation_engine import AnimationEngine
from .coupled_visualizer import CoupledSystemVisualizer
from .perturbation_visualizer import PerturbationVisualizer
from .quantum_info_visualizer import QuantumInformationVisualizer
from .statistical_visualizer import StatisticalMechanicsVisualizer
from .interactive_explorer import InteractiveParameterExplorer, InteractiveAnalysisEngine
from .dashboard import ScientificDashboard


class VisualizationEngine:
    """
    Unified facade for Milestone 20 providing centralized access to all domain
    visualizers, animation generation, interactive exploration, figure lifecycle
    management, and publication-quality export.
    """

    def __init__(self, config: Optional[PlotConfiguration] = None):
        self.config = config if config is not None else PlotConfiguration()
        self.figures = FigureManager()
        self.plot_manager = PlotManager(config=self.config, figure_manager=self.figures)
        self.exporter = ScientificExportEngine()

        self.wavefunctions = WavefunctionVisualizer(self.plot_manager)
        self.probabilities = ProbabilityDensityVisualizer(self.plot_manager)
        self.eigenstates = EnergyEigenstateVisualizer(self.plot_manager)
        self.potentials = PotentialVisualizer(self.plot_manager)
        self.scattering = ScatteringVisualizer(self.plot_manager)
        self.animations = AnimationEngine(self.plot_manager)
        self.coupled = CoupledSystemVisualizer(self.plot_manager)
        self.perturbation = PerturbationVisualizer(self.plot_manager)
        self.quantum_info = QuantumInformationVisualizer(self.plot_manager)
        self.statistical = StatisticalMechanicsVisualizer(self.plot_manager)
        self.explorer = InteractiveParameterExplorer(self.plot_manager)
        self.interactive = InteractiveAnalysisEngine(self.plot_manager)

    def create_dashboard(self, title: str = "Schrödinger Equation Solver — Dashboard") -> ScientificDashboard:
        return ScientificDashboard(title=title)

    def close_all(self) -> None:
        """Closes all managed Matplotlib figures to release memory cleanly."""
        self.figures.close_all()
