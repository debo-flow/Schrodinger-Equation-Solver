"""
Unified Stable Public API for the Schrödinger Equation Solver (v1.4.0).

Exposes:
  - QuantumConfiguration
  - QuantumSystem
  - QuantumSolver
  - QuantumResult
  - QuantumSimulation
  - QuantumAnalysis
  - QuantumExperiment
  - QuantumResearchWorkflow
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import numpy as np

from ._version import __version__
from .exceptions import (
    BoundaryConditionError,
    InvalidPhysicalParameterError,
    InvalidPotentialError,
    InvalidGridError,
    ExportError
)
from .logging_config import get_logger
from .numerical.grid import SpatialGrid, BoundaryCondition
from .potentials import (
    Potential,
    FreeParticle,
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
    CoulombLikePotential
)
from .optimization import OptimizationEngine, OptimizationConfig
from .observables import ObservableEngine, UncertaintyAnalyzer
from .multidim import (
    Grid2D,
    Grid3D,
    MultiDimensionalPotential,
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    AnisotropicHarmonicOscillator2D,
    DoubleWell2D,
    FiniteBarrier2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D,
    AnisotropicHarmonicOscillator3D,
    RadialCoulombSoftCore3D,
    MultiDimensionalSolverConfig,
    EigenvalueSolver2D,
    EigenvalueSolver3D,
    MultiDimensionalObservableEngine,
    MultiDimensionalVerificationAdapter
)
from .spectral import (
    FourierGrid,
    PeriodicCompatibilityValidator,
    SpectralHamiltonian,
    SpectralEigenvalueSolver,
    SpectralSolverConfig,
    PeriodicCosinePotential,
    PeriodicHarmonicPotential
)
from .fem import (
    FEMMesh1D,
    FEMMesh2D,
    FEMMeshManager,
    FEMHamiltonian,
    FEMGeneralizedEigenvalueSolver,
    FEMSolverConfig,
    FEM2DSolver
)
from .adaptive import (
    AdaptiveGrid,
    AdaptiveEigenvalueResult,
    AdaptiveEigenvalueSolver,
    AdaptiveSolverConfig,
    GridManager,
    MarkingConfig,
    RefinementStrategy
)
from .boundaries import (
    BoundaryConditionManager,
    MixedBoundary,
    FEMBoundarySystem,
    FEMBoundaryIntegrator,
    FDMBoundarySystem,
    FDMBoundaryIntegrator,
    SpectralBoundaryValidator
)
from .reliability import (
    ScientificVerificationEngine,
    ScientificReport
)
from .laboratory import QuantumExperiment
from .research import (
    WorkflowStage,
    WorkflowBuilder,
    WorkflowExecutor,
    ResearchWorkflow
)

_logger = get_logger("api")


@dataclass
class QuantumConfiguration:
    """Unified, validated configuration for 1D, 2D, and 3D simulations (FDM, Spectral, FEM, AMR, Open BCs)."""
    dimension: Literal[1, 2, 3] = 1
    potential: Union[str, Potential, MultiDimensionalPotential] = "harmonic_oscillator"
    mass: float = 1.0
    hbar: float = 1.0
    omega: float = 1.0
    unit_system: Literal["dimensionless", "si"] = "dimensionless"
    domain: Optional[Tuple[Tuple[float, float], ...]] = None
    grid_points: Optional[Union[int, Tuple[int, ...]]] = None
    boundary_condition: Literal["dirichlet", "neumann", "periodic"] = "dirichlet"
    boundary_spec: Optional[MixedBoundary] = None
    absorber: Optional[Any] = None
    accuracy_order: int = 2
    solver_method: Literal["auto", "fdm", "spectral", "fem", "adaptive_fem", "adaptive_fdm"] = "auto"
    fem_order: Literal[1, 2] = 2
    adaptive_tolerance: float = 1e-5
    adaptive_max_iterations: int = 10
    adaptive_max_cells: int = 400
    potential_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dimension not in (1, 2, 3):
            raise InvalidGridError(f"dimension must be 1, 2, or 3. Received: {self.dimension}")
        if not math.isfinite(self.mass) or self.mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {self.mass}")
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            raise InvalidPhysicalParameterError(f"hbar must be finite and > 0. Received: {self.hbar}")
        if not math.isfinite(self.omega) or self.omega <= 0.0:
            raise InvalidPhysicalParameterError(f"omega must be finite and > 0. Received: {self.omega}")
        if self.unit_system not in ("dimensionless", "si"):
            raise InvalidPhysicalParameterError("unit_system must be 'dimensionless' or 'si'.")
        if self.accuracy_order not in (2, 4):
            raise InvalidPhysicalParameterError(f"accuracy_order must be 2 or 4. Received: {self.accuracy_order}")
        if self.solver_method not in ("auto", "fdm", "spectral", "fem", "adaptive_fem", "adaptive_fdm"):
            raise InvalidPhysicalParameterError(f"Unsupported solver_method: '{self.solver_method}'.")
        if self.fem_order not in (1, 2):
            raise InvalidPhysicalParameterError(f"fem_order must be 1 (P1) or 2 (P2). Received: {self.fem_order}")
        if self.boundary_spec is not None and not isinstance(self.boundary_spec, MixedBoundary):
            raise BoundaryConditionError(
                f"boundary_spec must be a MixedBoundary instance (use BoundaryConditionManager). "
                f"Received: {type(self.boundary_spec)}."
            )
        if self.dimension != 1 and (self.boundary_spec is not None or self.absorber is not None):
            raise BoundaryConditionError(
                "Advanced MixedBoundary specs and CAP/PML absorbers currently support dimension=1 only."
            )
        if self.solver_method == "spectral":
            if self.dimension != 1:
                raise InvalidGridError("Spectral Fourier solver currently supports dimension=1 periodic systems only.")
            if self.boundary_spec is not None:
                if not self.boundary_spec.is_periodic:
                    raise BoundaryConditionError(
                        "solver_method='spectral' requires PeriodicBoundary on both endpoints."
                    )
            elif self.boundary_condition != "periodic":
                raise BoundaryConditionError(
                    "solver_method='spectral' requires boundary_condition='periodic'. "
                    "Do not silently apply Fourier spectral methods to Dirichlet or Neumann problems."
                )
        if self.solver_method == "fem" and self.dimension == 3:
            raise InvalidGridError("3D FEM is not implemented; use dimension=1 or dimension=2 (P1 foundation).")
        if self.solver_method in ("adaptive_fem", "adaptive_fdm") and self.dimension != 1:
            raise InvalidGridError(f"solver_method='{self.solver_method}' currently supports dimension=1 only.")

    def to_dict(self) -> Dict[str, Any]:
        pot_repr = self.potential if isinstance(self.potential, str) else self.potential.__class__.__name__
        return {
            "version": __version__,
            "dimension": self.dimension,
            "potential": pot_repr,
            "mass": self.mass,
            "hbar": self.hbar,
            "omega": self.omega,
            "unit_system": self.unit_system,
            "domain": self.domain,
            "grid_points": self.grid_points,
            "boundary_condition": self.boundary_condition,
            "boundary_spec": self.boundary_spec.to_metadata() if self.boundary_spec is not None else None,
            "absorber": self.absorber.to_metadata() if hasattr(self.absorber, "to_metadata") else None,
            "accuracy_order": self.accuracy_order,
            "solver_method": self.solver_method,
            "fem_order": self.fem_order,
            "potential_params": dict(self.potential_params)
        }


class QuantumSystem:
    """Encapsulates a validated physical potential and compatible 1D, 2D, or 3D spatial grid/mesh."""

    def __init__(self, configuration: QuantumConfiguration):
        self.configuration = configuration
        self.dimension = configuration.dimension
        self.potential_name, self.potential = self._resolve_potential(configuration)
        self.grid = self._resolve_grid(configuration, self.potential_name)

    @staticmethod
    def _resolve_potential(cfg: QuantumConfiguration) -> Tuple[str, Union[Potential, MultiDimensionalPotential]]:
        if isinstance(cfg.potential, (Potential, MultiDimensionalPotential)):
            if isinstance(cfg.potential, MultiDimensionalPotential) and cfg.potential.dimensions != cfg.dimension:
                raise InvalidPotentialError(
                    f"Potential dimension ({cfg.potential.dimensions}D) != configuration dimension ({cfg.dimension}D)."
                )
            if isinstance(cfg.potential, Potential) and cfg.dimension != 1:
                raise InvalidPotentialError(
                    f"1D Potential '{cfg.potential.__class__.__name__}' cannot be used with dimension={cfg.dimension}."
                )
            return cfg.potential.__class__.__name__.lower(), cfg.potential

        key = str(cfg.potential).strip().lower()
        p = dict(cfg.potential_params)

        if cfg.dimension == 1:
            if key in ("harmonic_oscillator", "qho"):
                return "harmonic_oscillator", HarmonicOscillator(
                    mass=cfg.mass, omega=cfg.omega, center=float(p.get("center", 0.0)), unit_system=cfg.unit_system
                )
            if key in ("infinite_square_well", "isw", "box"):
                return "infinite_square_well", InfiniteSquareWell(
                    width=float(p.get("width", 1.0)), center=float(p.get("center", 0.5)), unit_system=cfg.unit_system
                )
            if key in ("finite_square_well", "finite_potential_well"):
                return "finite_square_well", FiniteSquareWell(
                    depth=float(p.get("depth", 12.0)), width=float(p.get("width", 2.0)),
                    center=float(p.get("center", 0.0)), unit_system=cfg.unit_system
                )
            if key in ("double_well", "double_well_potential"):
                return "double_well", DoubleWell(
                    a=float(p.get("a", 0.5)), b=float(p.get("b", 2.0)), c=float(p.get("c", 0.0)),
                    unit_system=cfg.unit_system
                )
            if key == "morse":
                return "morse", MorsePotential(
                    dissociation_energy=float(p.get("dissociation_energy", 8.0)),
                    width_parameter=float(p.get("width_parameter", 0.5)),
                    equilibrium_position=float(p.get("equilibrium_position", 0.0)),
                    unit_system=cfg.unit_system
                )
            if key in ("poschl_teller", "poeschl_teller"):
                return "poschl_teller", PoschlTellerPotential(
                    depth=float(p.get("depth", 4.0)), alpha=float(p.get("alpha", 1.0)), unit_system=cfg.unit_system
                )
            if key in ("anharmonic", "quartic_anharmonic"):
                return "quartic_anharmonic", QuarticAnharmonicOscillator(
                    quadratic_coeff=float(p.get("quadratic_coeff", 0.5 * cfg.mass * cfg.omega ** 2)),
                    quartic_coeff=float(p.get("quartic_coeff", 0.1)),
                    unit_system=cfg.unit_system
                )
            if key == "periodic":
                return "periodic", PeriodicPotential(
                    amplitude=float(p.get("amplitude", 2.0)), period=float(p.get("period", 2.0)),
                    unit_system=cfg.unit_system
                )
            if key == "periodic_cosine":
                return "periodic_cosine", PeriodicCosinePotential(
                    amplitude=float(p.get("amplitude", 2.0)),
                    period=float(p.get("period", 2.0 * math.pi)),
                    unit_system=cfg.unit_system
                )
            if key == "periodic_harmonic":
                return "periodic_harmonic", PeriodicHarmonicPotential(
                    length=float(p.get("length", 2.0 * math.pi)),
                    mass=cfg.mass, omega=cfg.omega, unit_system=cfg.unit_system
                )
            if key == "barrier":
                return "barrier", BarrierPotential(
                    height=float(p.get("height", 5.0)), width=float(p.get("width", 1.0)),
                    center=float(p.get("center", 0.0)), unit_system=cfg.unit_system
                )
            if key == "step":
                return "step", StepPotential(
                    step_position=float(p.get("step_position", 0.0)),
                    left_height=float(p.get("left_height", 0.0)),
                    right_height=float(p.get("right_height", 3.0)),
                    unit_system=cfg.unit_system
                )
            if key in ("coulomb", "coulomb_like"):
                return "coulomb_like", CoulombLikePotential(
                    strength=float(p.get("strength", 1.0)), softening=float(p.get("softening", 0.2)),
                    unit_system=cfg.unit_system
                )
            if key == "free_particle":
                return "free_particle", FreeParticle(unit_system=cfg.unit_system)
            raise InvalidPotentialError(f"Unknown 1D potential '{cfg.potential}'.")

        if cfg.dimension == 2:
            if key in ("harmonic_oscillator", "harmonic_oscillator_2d", "isotropic_harmonic_oscillator"):
                return "harmonic_oscillator_2d", IsotropicHarmonicOscillator2D(
                    mass=cfg.mass, omega=cfg.omega, unit_system=cfg.unit_system
                )
            if key in ("anisotropic_harmonic_oscillator", "anisotropic_harmonic_oscillator_2d"):
                return "anisotropic_harmonic_oscillator_2d", AnisotropicHarmonicOscillator2D(
                    mass=cfg.mass,
                    omega_x=float(p.get("omega_x", cfg.omega)),
                    omega_y=float(p.get("omega_y", 1.5 * cfg.omega)),
                    unit_system=cfg.unit_system
                )
            if key in ("infinite_square_well", "infinite_square_well_2d", "box"):
                lx = float(p.get("lx", 1.0))
                ly = float(p.get("ly", 1.0))
                center = tuple(p.get("center", (0.5 * lx, 0.5 * ly)))
                return "infinite_square_well_2d", InfiniteSquareWell2D(
                    lx=lx, ly=ly, center=center, unit_system=cfg.unit_system  # type: ignore[arg-type]
                )
            if key in ("double_well", "double_well_2d"):
                return "double_well_2d", DoubleWell2D(
                    a=float(p.get("a", 0.5)), b=float(p.get("b", 2.0)),
                    ky=float(p.get("ky", 1.0)), coupling=float(p.get("coupling", 0.0)),
                    unit_system=cfg.unit_system
                )
            if key in ("finite_barrier", "finite_barrier_2d"):
                return "finite_barrier_2d", FiniteBarrier2D(
                    height=float(p.get("height", 5.0)),
                    width_x=float(p.get("width_x", 1.0)),
                    width_y=float(p.get("width_y", 1.0)),
                    unit_system=cfg.unit_system
                )
            raise InvalidPotentialError(f"Unknown 2D potential '{cfg.potential}'.")

        if key in ("harmonic_oscillator", "harmonic_oscillator_3d"):
            return "harmonic_oscillator_3d", IsotropicHarmonicOscillator3D(
                mass=cfg.mass, omega=cfg.omega, unit_system=cfg.unit_system
            )
        if key in ("anisotropic_harmonic_oscillator", "anisotropic_harmonic_oscillator_3d"):
            return "anisotropic_harmonic_oscillator_3d", AnisotropicHarmonicOscillator3D(
                mass=cfg.mass,
                omega_x=float(p.get("omega_x", cfg.omega)),
                omega_y=float(p.get("omega_y", 1.2 * cfg.omega)),
                omega_z=float(p.get("omega_z", 1.5 * cfg.omega)),
                unit_system=cfg.unit_system
            )
        if key in ("infinite_cubic_box", "infinite_cubic_box_3d", "infinite_square_well", "box"):
            lx = float(p.get("lx", 1.0))
            ly = float(p.get("ly", 1.0))
            lz = float(p.get("lz", 1.0))
            center = tuple(p.get("center", (0.5 * lx, 0.5 * ly, 0.5 * lz)))
            return "infinite_cubic_box_3d", InfiniteCubicBox3D(
                lx=lx, ly=ly, lz=lz, center=center, unit_system=cfg.unit_system  # type: ignore[arg-type]
            )
        if key in ("radial_coulomb", "radial_coulomb_3d", "coulomb"):
            return "radial_coulomb_3d", RadialCoulombSoftCore3D(
                strength=float(p.get("strength", 1.0)), softening=float(p.get("softening", 0.3)),
                unit_system=cfg.unit_system
            )
        raise InvalidPotentialError(f"Unknown 3D potential '{cfg.potential}'.")

    @staticmethod
    def _resolve_grid(
        cfg: QuantumConfiguration, pot_name: str
    ) -> Union[SpatialGrid, FourierGrid, FEMMesh1D, FEMMesh2D, AdaptiveGrid, Grid2D, Grid3D]:
        bc_map = {
            "dirichlet": BoundaryCondition.DIRICHLET,
            "neumann": BoundaryCondition.NEUMANN,
            "periodic": BoundaryCondition.PERIODIC
        }
        bc = bc_map[cfg.boundary_condition]
        is_box = ("well" in pot_name and "finite" not in pot_name and "double" not in pot_name) or ("box" in pot_name)

        if cfg.dimension == 1:
            absorber_dom = (
                (cfg.absorber.domain.total_x_min, cfg.absorber.domain.total_x_max)
                if (cfg.absorber is not None and hasattr(cfg.absorber, "domain"))
                else None
            )

            if cfg.solver_method == "spectral":
                dom = cfg.domain[0] if cfg.domain is not None else (
                    absorber_dom if absorber_dom is not None else (
                        (-math.pi, math.pi) if pot_name == "periodic_harmonic" else (0.0, 2.0 * math.pi)
                    )
                )
                pts = int(cfg.grid_points) if isinstance(cfg.grid_points, int) else (
                    int(cfg.grid_points[0]) if cfg.grid_points is not None else 64
                )
                return FourierGrid(dom[0], dom[1], points=pts)

            if cfg.solver_method in ("adaptive_fem", "adaptive_fdm"):
                dom = cfg.domain[0] if cfg.domain is not None else (
                    absorber_dom if absorber_dom is not None else ((0.0, 1.0) if is_box else (-8.0, 8.0))
                )
                n_cells = int(cfg.grid_points) if isinstance(cfg.grid_points, int) else (
                    int(cfg.grid_points[0]) if cfg.grid_points is not None else 16
                )
                return GridManager.create_uniform(dom[0], dom[1], num_cells=n_cells, boundary_condition=bc)

            if cfg.solver_method == "fem":
                dom = cfg.domain[0] if cfg.domain is not None else (
                    absorber_dom if absorber_dom is not None else ((0.0, 1.0) if is_box else (-8.0, 8.0))
                )
                n_el = int(cfg.grid_points) if isinstance(cfg.grid_points, int) else (
                    int(cfg.grid_points[0]) if cfg.grid_points is not None else 60
                )
                return FEMMeshManager.uniform_1d(dom[0], dom[1], num_elements=n_el, order=cfg.fem_order)

            dom = cfg.domain[0] if cfg.domain is not None else (
                absorber_dom if absorber_dom is not None else ((0.0, 1.0) if is_box else (-8.0, 8.0))
            )
            pts = int(cfg.grid_points) if isinstance(cfg.grid_points, int) else (
                int(cfg.grid_points[0]) if cfg.grid_points is not None else 250
            )
            return SpatialGrid(dom[0], dom[1], pts, boundary_condition=bc)

        if cfg.dimension == 2:
            default_dom = ((0.0, 1.0), (0.0, 1.0)) if is_box else ((-6.0, 6.0), (-6.0, 6.0))
            dom = cfg.domain if cfg.domain is not None else default_dom
            if isinstance(cfg.grid_points, int):
                nx = ny = cfg.grid_points
            elif cfg.grid_points is not None:
                nx, ny = int(cfg.grid_points[0]), int(cfg.grid_points[1])
            else:
                nx = ny = (16 if cfg.solver_method == "fem" else 35)
            if cfg.solver_method == "fem":
                return FEMMesh2D.structured_rectangle(dom[0], dom[1], nx=nx, ny=ny)
            return Grid2D(dom[0], dom[1], nx=nx, ny=ny, boundary_conditions=(bc, bc))

        default_dom3 = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)) if is_box else ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5))
        dom3 = cfg.domain if cfg.domain is not None else default_dom3
        if isinstance(cfg.grid_points, int):
            nx = ny = nz = cfg.grid_points
        elif cfg.grid_points is not None:
            nx, ny, nz = int(cfg.grid_points[0]), int(cfg.grid_points[1]), int(cfg.grid_points[2])
        else:
            nx = ny = nz = 15
        return Grid3D(dom3[0], dom3[1], dom3[2], nx=nx, ny=ny, nz=nz, boundary_conditions=(bc, bc, bc))


class QuantumResult:
    """Standardized result object returned by `QuantumSimulation.solve(...)`."""

    def __init__(
        self,
        system: QuantumSystem,
        energies: np.ndarray,
        wavefunctions: List[Any],
        raw_result: Any,
        solver_info: Dict[str, Any]
    ):
        self.system = system
        self.dimension = system.dimension
        e_arr = np.asarray(energies)
        self.energies = e_arr.astype(np.complex128 if np.iscomplexobj(e_arr) else np.float64)
        self.wavefunctions = list(wavefunctions)
        self.raw_result = raw_result
        self.solver_info = dict(solver_info)
        self._verification_report: Optional[ScientificReport] = None

    @property
    def ground_energy(self) -> Union[float, complex]:
        val = self.energies[0]
        return complex(val) if np.iscomplexobj(self.energies) else float(val)

    def verify(
        self,
        profile: Literal["strict", "standard", "approximate"] = "standard"
    ) -> ScientificReport:
        cfg = self.system.configuration
        if self.dimension == 1:
            verifier = ScientificVerificationEngine(profile=profile)
            params = dict(cfg.potential_params)
            params.update({"mass": cfg.mass, "hbar": cfg.hbar, "omega": cfg.omega})
            if isinstance(self.system.grid, FourierGrid):
                grid_1d = self.system.grid.to_spatial_grid()
            elif isinstance(self.system.grid, FEMMesh1D):
                bc_map = {
                    "dirichlet": BoundaryCondition.DIRICHLET,
                    "neumann": BoundaryCondition.NEUMANN,
                    "periodic": BoundaryCondition.PERIODIC
                }
                grid_1d = self.system.grid.to_spatial_grid(bc_map[cfg.boundary_condition])
            elif isinstance(self.system.grid, AdaptiveGrid):
                grid_1d = SpatialGrid(
                    self.system.grid.x_min, self.system.grid.x_max,
                    max(64, self.system.grid.num_nodes),
                    boundary_condition=self.system.grid.boundary_condition
                )
            else:
                grid_1d = self.system.grid
            self._verification_report = verifier.verify_bound_states(
                model_name=self.system.potential_name,
                grid=grid_1d,  # type: ignore[arg-type]
                potential=self.system.potential,  # type: ignore[arg-type]
                energies=np.real(self.energies),
                wavefunctions=self.wavefunctions,
                model_params=params,
                solver_config=self.solver_info,
                accuracy_order=cfg.accuracy_order
            )
        else:
            adapter = MultiDimensionalVerificationAdapter(profile=profile)
            self._verification_report = adapter.verify_result(
                model_name=self.system.potential_name,
                result=self.raw_result,
                model_params={"mass": cfg.mass, "hbar": cfg.hbar, "omega": cfg.omega}
            )
        return self._verification_report

    def analyze(self, state_index: int = 0) -> Dict[str, Any]:
        return QuantumAnalysis.analyze_state(self, state_index=state_index)

    def plot_wavefunctions(
        self,
        component: Literal["real", "imag", "abs", "density", "complex"] = "density",
        backend: Literal["matplotlib", "plotly"] = "matplotlib",
        state_index: int = 0
    ) -> Tuple[Any, Dict[str, Any]]:
        try:
            from .visualization import VisualizationEngine, PlotConfiguration
            from .multidim.visualization import MultiDimensionalVisualizer
            from .spectral.visualization import SpectralVisualizer
            from .fem.visualization import FEMVisualizer
            from .adaptive.visualization import AdaptiveVisualizationEngine
        except ImportError as exc:
            raise ExportError(
                "Optional visualization packages (`matplotlib`/`plotly`) are required for plotting. "
                "Install with `pip install '.[viz]'`."
            ) from exc

        viz = VisualizationEngine(PlotConfiguration(backend=backend))
        if isinstance(self.raw_result, (FEMBoundarySystem, FDMBoundarySystem)):
            x = (
                self.raw_result.mesh.node_coordinates
                if isinstance(self.raw_result, FEMBoundarySystem)
                else self.raw_result.grid.x
            )
            psi = np.asarray(self.wavefunctions[state_index])
            y = np.abs(psi) ** 2 if component in ("density", "abs") else (np.imag(psi) if component == "imag" else np.real(psi))
            if backend == "matplotlib":
                fig, ax = viz.figures.create_figure(viz.config)
                ax.plot(x, y, linewidth=viz.config.line_width, label=f"n={state_index}")
                viz.plot_manager.style_matplotlib_axis(
                    ax, title=f"State n={state_index} ({self.system.potential_name})",
                    xlabel="Position $x$", ylabel=component
                )
                return fig, {"x": x, "y": y}
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", name=f"n={state_index}"))
            viz.plot_manager.apply_plotly_layout(fig, title=f"State n={state_index}", xlabel="x", ylabel=component)
            return fig, {"x": x, "y": y}

        if isinstance(self.raw_result, AdaptiveEigenvalueResult):
            return AdaptiveVisualizationEngine(viz.plot_manager).plot_adaptive_solution_overlay(
                self.raw_result, self.system.potential, state_index=state_index, backend=backend  # type: ignore[arg-type]
            )
        if isinstance(self.system.grid, FourierGrid):
            return SpectralVisualizer(viz.plot_manager).plot_real_and_momentum_wavefunction(
                self.wavefunctions[state_index], backend=backend
            )
        if isinstance(self.system.grid, FEMMesh1D):
            mode = "density" if component in ("density", "abs") else "wavefunction"
            return FEMVisualizer(viz.plot_manager).plot_eigenstates(
                self.raw_result, self.system.potential, mode=mode, backend=backend  # type: ignore[arg-type]
            )
        if isinstance(self.system.grid, FEMMesh2D):
            return FEMVisualizer(viz.plot_manager).plot_mesh_2d(
                self.system.grid, result=self.raw_result, state_index=state_index, backend=backend
            )
        if self.dimension == 1:
            return viz.wavefunctions.plot_wavefunction(self.wavefunctions, component=component, backend=backend)
        if self.dimension == 2:
            md_viz = MultiDimensionalVisualizer(viz.plot_manager)
            comp2 = "density" if component == "complex" else component
            return md_viz.plot_2d_density_heatmap(self.wavefunctions[state_index], component=comp2, backend=backend)  # type: ignore[arg-type]
        return MultiDimensionalVisualizer(viz.plot_manager).plot_3d_slices(self.wavefunctions[state_index], backend=backend)

    def plot_energy_spectrum(
        self,
        backend: Literal["matplotlib", "plotly"] = "matplotlib"
    ) -> Tuple[Any, Dict[str, Any]]:
        try:
            from .visualization import VisualizationEngine, PlotConfiguration
            from .spectral.visualization import SpectralVisualizer
            from .fem.visualization import FEMVisualizer
            from .adaptive.visualization import AdaptiveVisualizationEngine
        except ImportError as exc:
            raise ExportError("Optional visualization packages (`matplotlib`/`plotly`) are required for plotting.") from exc

        viz = VisualizationEngine(PlotConfiguration(backend=backend))
        if isinstance(self.raw_result, AdaptiveEigenvalueResult):
            return AdaptiveVisualizationEngine(viz.plot_manager).plot_convergence_history(
                self.raw_result, backend=backend
            )
        if isinstance(self.system.grid, FourierGrid):
            sv = SpectralVisualizer(viz.plot_manager)
            v_vals = PeriodicCompatibilityValidator.evaluate_potential(
                self.system.potential, self.system.grid.x  # type: ignore[arg-type]
            )
            return sv.plot_eigenstates(self.raw_result, v_vals, backend=backend)
        if isinstance(self.system.grid, FEMMesh1D) and not isinstance(self.raw_result, FEMBoundarySystem):
            return FEMVisualizer(viz.plot_manager).plot_eigenstates(
                self.raw_result, self.system.potential, backend=backend  # type: ignore[arg-type]
            )
        if self.dimension == 1 and not isinstance(self.raw_result, (FEMBoundarySystem, FDMBoundarySystem)):
            return viz.eigenstates.plot_eigenstates_on_potential(
                self.system.grid,  # type: ignore[arg-type]
                self.system.potential,  # type: ignore[arg-type]
                self.wavefunctions,
                backend=backend
            )

        cfg = viz.config
        indices = list(range(len(self.energies)))
        e_real = np.real(self.energies)
        if backend == "matplotlib":
            fig, ax = viz.figures.create_figure(cfg)
            for idx, e_val in enumerate(e_real):
                ax.hlines(float(e_val), idx - 0.35, idx + 0.35, colors="#1f77b4", linewidth=2.8)
            ax.scatter(indices, e_real, color="#d62728", zorder=4)
            viz.plot_manager.style_matplotlib_axis(
                ax, title=f"{self.dimension}D Energy Spectrum ({self.system.potential_name})",
                xlabel="Eigenstate Index $n$", ylabel=cfg.axis_label("E_n", "energy"), legend=False
            )
            return fig, {"indices": indices, "energies": self.energies}

        import plotly.graph_objects as go
        fig = go.Figure(go.Scatter(x=indices, y=e_real, mode="markers+lines", name="Re(E_n)"))
        viz.plot_manager.apply_plotly_layout(
            fig, title=f"{self.dimension}D Energy Spectrum ({self.system.potential_name})",
            xlabel="State Index n", ylabel="Energy Re(E_n)"
        )
        return fig, {"indices": indices, "energies": self.energies}

    def to_dict(self) -> Dict[str, Any]:
        e_list = [
            str(complex(e)) if np.iscomplexobj(self.energies) else float(e)
            for e in self.energies
        ]
        return {
            "version": __version__,
            "configuration": self.system.configuration.to_dict(),
            "solver_info": self.solver_info,
            "energies": e_list,
            "verification": self._verification_report.to_dict() if self._verification_report is not None else None
        }

    def export(self, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower().lstrip(".")

        if ext == "json":
            path.write_text(json.dumps(self.to_dict(), indent=4, default=str), encoding="utf-8")
            return path
        if ext == "npz":
            arrays = {"energies": self.energies}
            if self.wavefunctions:
                arrays["ground_density"] = (
                    self.wavefunctions[0].probability_density
                    if hasattr(self.wavefunctions[0], "probability_density")
                    else np.abs(self.wavefunctions[0]) ** 2
                )
            np.savez_compressed(path, **arrays)
            return path
        if ext == "csv":
            import csv
            is_cplx = np.iscomplexobj(self.energies)
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if is_cplx:
                    writer.writerow(["state_index", "energy_real", "energy_imag"])
                    for idx, e_val in enumerate(self.energies):
                        writer.writerow([idx, float(np.real(e_val)), float(np.imag(e_val))])
                else:
                    writer.writerow(["state_index", "energy"])
                    for idx, e_val in enumerate(self.energies):
                        writer.writerow([idx, float(e_val)])
            return path
        if ext == "md":
            ver_st = self._verification_report.status.value if self._verification_report else "NOT_RUN"
            e_fmt = [
                f"{complex(e).real:.6f}{complex(e).imag:+.6f}j" if np.iscomplexobj(self.energies) else round(float(e), 6)
                for e in self.energies
            ]
            lines = [
                f"# Quantum Simulation Result ({self.system.potential_name}, {self.dimension}D)",
                "",
                f"- **Version:** `{__version__}`",
                f"- **Verification Status:** `{ver_st}`",
                f"- **Energies:** `{e_fmt}`"
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path
        raise ExportError(f"Unsupported export extension '.{ext}'. Supported: .json, .csv, .npz, .md.")


class QuantumSolver:
    """Unified stationary solver dispatching to FDM (1D/2D/3D), Spectral (1D), FEM (1D/2D), AMR (1D), or Advanced Boundaries (1D)."""

    @staticmethod
    def solve(system: QuantumSystem, number_of_states: int = 5) -> QuantumResult:
        if not isinstance(number_of_states, int) or number_of_states < 1:
            raise InvalidPhysicalParameterError(f"number_of_states must be an integer >= 1. Received: {number_of_states}")
        cfg = system.configuration
        bc_map = {
            "dirichlet": BoundaryCondition.DIRICHLET,
            "neumann": BoundaryCondition.NEUMANN,
            "periodic": BoundaryCondition.PERIODIC
        }
        bc = bc_map[cfg.boundary_condition]
        _logger.info(
            "Solving %dD system '%s' for %d eigenstate(s) (method=%s).",
            system.dimension, system.potential_name, number_of_states, cfg.solver_method
        )

        # Advanced 1D boundary specification (Dirichlet/Neumann/Robin/Mixed/Bloch) or CAP/PML absorber
        if system.dimension == 1 and (cfg.boundary_spec is not None or cfg.absorber is not None):
            bc_spec = cfg.boundary_spec if cfg.boundary_spec is not None else BoundaryConditionManager.from_legacy(bc)

            if cfg.solver_method == "spectral":
                f_grid = system.grid if isinstance(system.grid, FourierGrid) else FourierGrid.from_spatial_grid(system.grid)  # type: ignore[arg-type]
                SpectralBoundaryValidator.validate_for_fourier(f_grid, bc_spec, absorber=cfg.absorber)
                if cfg.absorber is not None:
                    raise BoundaryConditionError(
                        "Stationary Fourier Spectral eigensolver requires a Hermitian real periodic Hamiltonian. "
                        "Use solver_method='fem' or 'fdm' (or OpenBoundaryTDSESolver) for CAP/PML absorbers."
                    )
                ham_sp = SpectralHamiltonian(
                    f_grid, system.potential, mass=cfg.mass, unit_system=cfg.unit_system, hbar=cfg.hbar  # type: ignore[arg-type]
                )
                sp_res = SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=number_of_states)).solve(ham_sp)
                return QuantumResult(
                    system=system,
                    energies=sp_res.energies,
                    wavefunctions=sp_res.wavefunctions,
                    raw_result=sp_res,
                    solver_info={"engine": "SpectralEigenvalueSolver", "method": sp_res.method_used}
                )

            if cfg.solver_method == "fem":
                mesh1d = system.grid if isinstance(system.grid, FEMMesh1D) else FEMMesh1D.from_spatial_grid(system.grid, order=cfg.fem_order)  # type: ignore[arg-type]
                fem_sys = FEMBoundaryIntegrator.assemble(
                    mesh1d,
                    system.potential,  # type: ignore[arg-type]
                    boundary=bc_spec,
                    mass=cfg.mass,
                    unit_system=cfg.unit_system,
                    hbar=cfg.hbar,
                    absorber=cfg.absorber
                )
                evals, vecs = FEMBoundaryIntegrator.solve_eigenproblem(fem_sys, num_eigenvalues=number_of_states)
                return QuantumResult(
                    system=system,
                    energies=evals,
                    wavefunctions=[vecs[i] for i in range(number_of_states)],
                    raw_result=fem_sys,
                    solver_info={
                        "engine": "FEMBoundaryIntegrator",
                        "basis_order": f"P{mesh1d.order}",
                        "absorber_type": fem_sys.absorber_type or "NONE",
                        "is_hermitian": fem_sys.is_hermitian
                    }
                )

            if cfg.solver_method in ("auto", "fdm"):
                fdm_sys = FDMBoundaryIntegrator.assemble(
                    system.grid,  # type: ignore[arg-type]
                    system.potential,  # type: ignore[arg-type]
                    boundary=bc_spec,
                    mass=cfg.mass,
                    unit_system=cfg.unit_system,
                    hbar=cfg.hbar,
                    absorber=cfg.absorber
                )
                evals, vecs = FDMBoundaryIntegrator.solve_eigenproblem(fdm_sys, num_eigenvalues=number_of_states)
                return QuantumResult(
                    system=system,
                    energies=evals,
                    wavefunctions=[vecs[i] for i in range(number_of_states)],
                    raw_result=fdm_sys,
                    solver_info={
                        "engine": "FDMBoundaryIntegrator",
                        "absorber_type": fdm_sys.absorber_type or "NONE",
                        "is_complex": fdm_sys.is_complex
                    }
                )

        if cfg.solver_method in ("adaptive_fem", "adaptive_fdm"):
            backend = "fem" if cfg.solver_method == "adaptive_fem" else "fdm"
            a_cfg = AdaptiveSolverConfig(
                backend=backend,  # type: ignore[arg-type]
                fem_order=cfg.fem_order,
                num_eigenvalues=number_of_states,
                marking=MarkingConfig(strategy=RefinementStrategy.DORFLER_BULK, max_cells=cfg.adaptive_max_cells),
                energy_abs_tolerance=cfg.adaptive_tolerance,
                energy_rel_tolerance=cfg.adaptive_tolerance,
                max_iterations=cfg.adaptive_max_iterations
            )
            amr_res = AdaptiveEigenvalueSolver(a_cfg).solve(
                system.grid, system.potential, mass=cfg.mass, unit_system=cfg.unit_system, hbar=cfg.hbar  # type: ignore[arg-type]
            )
            system.grid = amr_res.final_grid
            wfs = (
                list(amr_res.raw_result.wavefunctions)
                if hasattr(amr_res.raw_result, "wavefunctions") else []
            )
            return QuantumResult(
                system=system,
                energies=amr_res.energies,
                wavefunctions=wfs,
                raw_result=amr_res,
                solver_info={
                    "engine": "AdaptiveEigenvalueSolver",
                    "backend": backend,
                    "status": amr_res.status.value,
                    "iterations": amr_res.total_iterations,
                    "final_cells": amr_res.final_grid.num_cells
                }
            )

        if system.dimension == 1 and cfg.solver_method == "spectral":
            f_grid = system.grid if isinstance(system.grid, FourierGrid) else FourierGrid.from_spatial_grid(system.grid)  # type: ignore[arg-type]
            ham = SpectralHamiltonian(
                f_grid, system.potential, mass=cfg.mass, unit_system=cfg.unit_system, hbar=cfg.hbar  # type: ignore[arg-type]
            )
            sp_res = SpectralEigenvalueSolver(SpectralSolverConfig(num_eigenvalues=number_of_states)).solve(ham)
            return QuantumResult(
                system=system,
                energies=sp_res.energies,
                wavefunctions=sp_res.wavefunctions,
                raw_result=sp_res,
                solver_info={"engine": "SpectralEigenvalueSolver", "method": sp_res.method_used}
            )

        if cfg.solver_method == "fem":
            if system.dimension == 1:
                mesh1d = system.grid if isinstance(system.grid, FEMMesh1D) else FEMMesh1D.from_spatial_grid(system.grid, order=cfg.fem_order)  # type: ignore[arg-type]
                ham_f = FEMHamiltonian(
                    mesh1d, system.potential, mass=cfg.mass, unit_system=cfg.unit_system,  # type: ignore[arg-type]
                    hbar=cfg.hbar, boundary_condition=bc
                )
                fem_res = FEMGeneralizedEigenvalueSolver(FEMSolverConfig(num_eigenvalues=number_of_states)).solve(ham_f)
                return QuantumResult(
                    system=system,
                    energies=fem_res.energies,
                    wavefunctions=fem_res.wavefunctions,
                    raw_result=fem_res,
                    solver_info={
                        "engine": "FEMGeneralizedEigenvalueSolver",
                        "method": fem_res.method_used,
                        "basis_order": f"P{fem_res.basis_order}",
                        "num_elements": fem_res.num_elements
                    }
                )
            res2_fem = FEM2DSolver.solve(
                system.grid, system.potential, num_eigenvalues=number_of_states,  # type: ignore[arg-type]
                mass=cfg.mass, unit_system=cfg.unit_system, hbar=cfg.hbar, boundary_condition=bc
            )
            return QuantumResult(
                system=system,
                energies=res2_fem.energies,
                wavefunctions=[res2_fem.eigenvectors[i] for i in range(number_of_states)],
                raw_result=res2_fem,
                solver_info={"engine": "FEM2DSolver", "basis_order": "P1_triangle", "num_free_dofs": res2_fem.num_free_dofs}
            )

        if system.dimension == 1:
            opt = OptimizationEngine(
                OptimizationConfig(
                    accuracy_order=cfg.accuracy_order,
                    enable_cache=False,
                    monitor_performance=False,
                    run_stability_check=True
                )
            )
            res = opt.solve_system(
                system.grid,  # type: ignore[arg-type]
                system.potential,  # type: ignore[arg-type]
                num_eigenvalues=number_of_states,
                mass=cfg.mass,
                hbar=cfg.hbar,
                unit_system=cfg.unit_system
            )
            return QuantumResult(
                system=system,
                energies=res.energies,
                wavefunctions=res.wavefunctions,
                raw_result=res,
                solver_info={"engine": "OptimizationEngine", "accuracy_order": cfg.accuracy_order}
            )

        s_cfg = MultiDimensionalSolverConfig(
            num_eigenvalues=number_of_states,
            accuracy_order=cfg.accuracy_order
        )
        if system.dimension == 2:
            res2 = EigenvalueSolver2D(s_cfg).solve(
                system.grid, system.potential, mass=cfg.mass, hbar=cfg.hbar  # type: ignore[arg-type]
            )
            return QuantumResult(
                system=system,
                energies=res2.energies,
                wavefunctions=res2.wavefunctions,
                raw_result=res2,
                solver_info={"engine": "EigenvalueSolver2D", "method": res2.method_used, "matrix_dimension": res2.matrix_dimension}
            )

        res3 = EigenvalueSolver3D(s_cfg).solve(
            system.grid, system.potential, mass=cfg.mass, hbar=cfg.hbar  # type: ignore[arg-type]
        )
        return QuantumResult(
            system=system,
            energies=res3.energies,
            wavefunctions=res3.wavefunctions,
            raw_result=res3,
            solver_info={"engine": "EigenvalueSolver3D", "method": res3.method_used, "matrix_dimension": res3.matrix_dimension}
        )


class QuantumAnalysis:
    """High-level observable and uncertainty analyzer for 1D, 2D, and 3D QuantumResults."""

    @staticmethod
    def analyze_state(result: QuantumResult, state_index: int = 0) -> Dict[str, Any]:
        if state_index < 0 or state_index >= len(result.wavefunctions):
            raise IndexError(f"state_index {state_index} out of bounds for {len(result.wavefunctions)} state(s).")
        cfg = result.system.configuration
        wf = result.wavefunctions[state_index]
        e_val = result.energies[state_index]
        e_out: Union[float, complex] = complex(e_val) if np.iscomplexobj(result.energies) else float(e_val)

        if isinstance(result.raw_result, FEMBoundarySystem):
            c = np.asarray(wf)
            nrm = math.sqrt(max(0.0, float(np.real(np.vdot(c, result.raw_result.S_full @ c)))))
            return {
                "dimension": 1,
                "state_index": state_index,
                "energy": e_out,
                "norm": nrm,
                "absorber_type": result.raw_result.absorber_type or "NONE",
                "boundary": result.raw_result.boundary.to_metadata()
            }

        if isinstance(result.raw_result, FDMBoundarySystem):
            g = result.raw_result.grid
            arr = np.asarray(wf)
            dens = np.abs(arr) ** 2
            ex = float(np.real(g.integrate(g.x.astype(np.float64) * dens)))
            return {
                "dimension": 1,
                "state_index": state_index,
                "energy": e_out,
                "norm": float(g.norm(arr)),
                "expectation_x": ex,
                "absorber_type": result.raw_result.absorber_type or "NONE",
                "boundary": result.raw_result.boundary.to_metadata()
            }

        if isinstance(result.raw_result, AdaptiveEigenvalueResult):
            amr = result.raw_result
            if hasattr(wf, "expectation_x"):
                return {
                    "dimension": 1,
                    "state_index": state_index,
                    "energy": float(wf.energy),
                    "norm": float(wf.norm),
                    "expectation_x": float(wf.expectation_x()),
                    "delta_x": float(wf.delta_x()),
                    "amr_status": amr.status.value,
                    "final_cells": amr.final_grid.num_cells
                }
            g = amr.final_grid
            dens = np.abs(wf) ** 2
            ex = float(np.real(g.integrate(g.x.astype(np.float64) * dens)))
            return {
                "dimension": 1,
                "state_index": state_index,
                "energy": float(np.real(result.energies[state_index])),
                "norm": float(g.norm(wf)),
                "expectation_x": ex,
                "amr_status": amr.status.value,
                "final_cells": g.num_cells
            }

        if isinstance(result.system.grid, FourierGrid):
            return {
                "dimension": 1,
                "state_index": state_index,
                "energy": float(wf.energy),
                "norm": float(wf.norm),
                "expectation_x": float(wf.expectation_x),
                "expectation_p": float(wf.expectation_p),
                "delta_p": float(wf.delta_p),
                "residual": float(wf.residual)
            }

        if isinstance(result.system.grid, FEMMesh1D):
            return {
                "dimension": 1,
                "state_index": state_index,
                "energy": float(wf.energy),
                "norm": float(wf.norm),
                "expectation_x": float(wf.expectation_x()),
                "expectation_p": float(wf.expectation_p()),
                "delta_x": float(wf.delta_x()),
                "interior_nodes": int(wf.count_interior_nodes()),
                "residual": float(wf.residual)
            }

        if isinstance(result.system.grid, FEMMesh2D):
            return {
                "dimension": 2,
                "state_index": state_index,
                "energy": float(np.real(result.energies[state_index])),
                "num_nodes": result.system.grid.num_nodes,
                "num_elements": result.system.grid.num_elements,
                "residual": float(result.raw_result.residuals[state_index])
            }

        if result.dimension == 1:
            obs_eng = ObservableEngine(
                result.system.grid,  # type: ignore[arg-type]
                mass=cfg.mass,
                hbar=cfg.hbar,
                accuracy_order=cfg.accuracy_order
            )
            ex = obs_eng.expectation_x(wf)
            ep = obs_eng.expectation_p(wf)
            unc = UncertaintyAnalyzer(obs_eng).analyze(wf)
            return {
                "dimension": 1,
                "state_index": state_index,
                "energy": float(wf.energy),
                "expectation_x": float(ex),
                "expectation_p": float(ep),
                "delta_x": float(unc.delta_x),
                "delta_p": float(unc.delta_p),
                "uncertainty_product": float(unc.uncertainty_product),
                "heisenberg_satisfied": bool(unc.heisenberg_satisfied)
            }

        rep = MultiDimensionalObservableEngine.analyze(
            wf,
            result.system.potential,  # type: ignore[arg-type]
            mass=cfg.mass,
            hbar=cfg.hbar,
            accuracy_order=cfg.accuracy_order
        )
        return {
            "dimension": result.dimension,
            "state_index": state_index,
            "energy": float(wf.energy),
            "expectation_position": rep.expectation_position,
            "variance_position": rep.variance_position,
            "expectation_momentum": rep.expectation_momentum,
            "kinetic_energy": rep.kinetic_energy,
            "potential_energy": rep.potential_energy,
            "total_energy": rep.total_energy,
            "angular_momentum": rep.expectation_angular_momentum
        }


class QuantumSimulation:
    """Primary user-facing entry point for 1D, 2D, and 3D simulations (FDM, Spectral, FEM, AMR, Open BCs)."""

    def __init__(
        self,
        dimension: Literal[1, 2, 3] = 1,
        potential: Union[str, Potential, MultiDimensionalPotential] = "harmonic_oscillator",
        mass: float = 1.0,
        omega: float = 1.0,
        hbar: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        domain: Optional[Tuple[Tuple[float, float], ...]] = None,
        grid_points: Optional[Union[int, Tuple[int, ...]]] = None,
        boundary_condition: Literal["dirichlet", "neumann", "periodic"] = "dirichlet",
        boundary_spec: Optional[MixedBoundary] = None,
        absorber: Optional[Any] = None,
        accuracy_order: int = 2,
        solver_method: Literal["auto", "fdm", "spectral", "fem", "adaptive_fem", "adaptive_fdm"] = "auto",
        fem_order: Literal[1, 2] = 2,
        adaptive_tolerance: float = 1e-5,
        adaptive_max_iterations: int = 10,
        adaptive_max_cells: int = 400,
        **potential_params: Any
    ):
        self.configuration = QuantumConfiguration(
            dimension=dimension,
            potential=potential,
            mass=mass,
            hbar=hbar,
            omega=omega,
            unit_system=unit_system,
            domain=domain,
            grid_points=grid_points,
            boundary_condition=boundary_condition,
            boundary_spec=boundary_spec,
            absorber=absorber,
            accuracy_order=accuracy_order,
            solver_method=solver_method,
            fem_order=fem_order,
            adaptive_tolerance=adaptive_tolerance,
            adaptive_max_iterations=adaptive_max_iterations,
            adaptive_max_cells=adaptive_max_cells,
            potential_params=potential_params
        )
        self.system = QuantumSystem(self.configuration)

    def solve(self, number_of_states: int = 5) -> QuantumResult:
        return QuantumSolver.solve(self.system, number_of_states=number_of_states)


class QuantumResearchWorkflow:
    """Public facade wrapping Milestone 24's 13-stage ResearchWorkflow."""

    def __init__(self, name: str):
        self._builder = WorkflowBuilder(name)
        self._executor = WorkflowExecutor()
        self._workflow: Optional[ResearchWorkflow] = None

    def configure_default_stages(self, handlers: Dict[WorkflowStage, Any]) -> "QuantumResearchWorkflow":
        self._builder.chain_default_13_stages(handlers=handlers)
        return self

    def run(self, resume: bool = False) -> Tuple[bool, ResearchWorkflow]:
        if self._workflow is None:
            self._workflow = self._builder.build()
        ok = self._executor.execute(self._workflow, resume=resume)
        return ok, self._workflow
