from copy import deepcopy
from dataclasses import dataclass, field, asdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union


CONFIG_SCHEMA_VERSION: str = "1.0.0"

SUPPORTED_MODELS = {
    "infinite_square_well",
    "harmonic_oscillator",
    "finite_potential_well",
    "quantum_tunneling",
    "double_well_potential",
    "gaussian_wavepacket_propagation",
    "wavepacket_scattering",
    "coupled_quantum_channel",
    "quantum_perturbation",
    "variational_ground_state",
    "density_matrix",
    "quantum_entanglement",
    "thermal_quantum_system",
    "quantum_state_evolution"
}


@dataclass
class PhysicalParameters:
    """Physical model parameters shared across quantum experiment types."""
    mass: float = 1.0
    hbar: float = 1.0
    unit_system: Literal["dimensionless", "si"] = "dimensionless"
    x_min: float = -6.0
    x_max: float = 6.0
    potential_params: Dict[str, Any] = field(default_factory=dict)
    initial_state_type: str = "gaussian"
    initial_state_params: Dict[str, Any] = field(default_factory=dict)
    initial_energy: float = 2.0
    perturbation_strength: float = 0.02
    perturbation_power: int = 4
    temperature: float = 1.0
    coupling_strength: float = 0.25
    num_channels: int = 2
    omega: float = 1.0
    bell_state_label: str = "phi+"
    ensemble_probabilities: List[float] = field(default_factory=lambda: [0.7, 0.3])

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not math.isfinite(self.mass) or self.mass <= 0.0:
            errors.append(f"mass must be finite and > 0 (received {self.mass}).")
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            errors.append(f"hbar must be finite and > 0 (received {self.hbar}).")
        if self.unit_system not in ("dimensionless", "si"):
            errors.append(f"unit_system must be 'dimensionless' or 'si' (received '{self.unit_system}').")
        if not (math.isfinite(self.x_min) and math.isfinite(self.x_max)) or self.x_max <= self.x_min:
            errors.append(f"Invalid spatial domain [{self.x_min}, {self.x_max}]: x_max must exceed x_min.")
        if not math.isfinite(self.omega) or self.omega <= 0.0:
            errors.append(f"omega must be finite and > 0 (received {self.omega}).")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            errors.append(f"temperature must be finite and >= 0 (received {self.temperature}).")
        if not math.isfinite(self.perturbation_strength):
            errors.append(f"perturbation_strength must be finite (received {self.perturbation_strength}).")
        if not isinstance(self.perturbation_power, int) or self.perturbation_power < 0:
            errors.append(f"perturbation_power must be an integer >= 0 (received {self.perturbation_power}).")
        if not math.isfinite(self.coupling_strength):
            errors.append(f"coupling_strength must be finite (received {self.coupling_strength}).")
        if not isinstance(self.num_channels, int) or self.num_channels < 1:
            errors.append(f"num_channels must be an integer >= 1 (received {self.num_channels}).")
        if not math.isfinite(self.initial_energy):
            errors.append(f"initial_energy must be finite (received {self.initial_energy}).")
        if self.bell_state_label not in ("phi+", "phi-", "psi+", "psi-"):
            errors.append(f"Invalid bell_state_label '{self.bell_state_label}'.")
        if self.ensemble_probabilities:
            if any((not math.isfinite(p) or p < 0.0) for p in self.ensemble_probabilities):
                errors.append("ensemble_probabilities must be finite and non-negative.")
            elif abs(sum(self.ensemble_probabilities) - 1.0) > 1e-6:
                errors.append(f"ensemble_probabilities must sum to 1.0 (sum={sum(self.ensemble_probabilities):.6f}).")
        return errors


@dataclass
class NumericalParameters:
    """Numerical discretization, integration, precision, and verification settings."""
    grid_points: int = 200
    dt: float = 5e-3
    t_start: float = 0.0
    t_end: float = 1.0
    save_every: int = 5
    precision: Literal["float64", "float32"] = "float64"
    solver_tolerance: float = 1e-8
    num_eigenvalues: int = 4
    accuracy_order: int = 2
    integration_algorithm: Literal["crank_nicolson", "rk4", "split_operator"] = "split_operator"
    boundary_condition: Literal["dirichlet", "neumann", "periodic"] = "dirichlet"
    verification_profile: Literal["strict", "standard", "approximate"] = "standard"
    generate_visualizations: bool = False
    visualization_backend: Literal["matplotlib", "plotly"] = "matplotlib"
    random_seed: Optional[int] = 42

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not isinstance(self.grid_points, int) or self.grid_points < 10:
            errors.append(f"grid_points must be an integer >= 10 (received {self.grid_points}).")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            errors.append(f"dt must be finite and > 0 (received {self.dt}).")
        if not (math.isfinite(self.t_start) and math.isfinite(self.t_end)) or self.t_end <= self.t_start:
            errors.append(f"t_end ({self.t_end}) must exceed t_start ({self.t_start}).")
        if not isinstance(self.save_every, int) or self.save_every < 1:
            errors.append(f"save_every must be >= 1 (received {self.save_every}).")
        if self.precision not in ("float64", "float32"):
            errors.append(f"precision must be 'float64' or 'float32' (received '{self.precision}').")
        if not math.isfinite(self.solver_tolerance) or self.solver_tolerance <= 0.0:
            errors.append(f"solver_tolerance must be > 0 (received {self.solver_tolerance}).")
        if not isinstance(self.num_eigenvalues, int) or self.num_eigenvalues < 1:
            errors.append(f"num_eigenvalues must be >= 1 (received {self.num_eigenvalues}).")
        if self.accuracy_order not in (2, 4):
            errors.append(f"accuracy_order must be 2 or 4 (received {self.accuracy_order}).")
        if self.integration_algorithm not in ("crank_nicolson", "rk4", "split_operator"):
            errors.append(f"Unsupported integration_algorithm '{self.integration_algorithm}'.")
        if self.boundary_condition not in ("dirichlet", "neumann", "periodic"):
            errors.append(f"Unsupported boundary_condition '{self.boundary_condition}'.")
        if self.verification_profile not in ("strict", "standard", "approximate"):
            errors.append(f"Unsupported verification_profile '{self.verification_profile}'.")
        if self.visualization_backend not in ("matplotlib", "plotly"):
            errors.append(f"Unsupported visualization_backend '{self.visualization_backend}'.")
        return errors


@dataclass
class ExperimentConfiguration:
    """
    Complete, validated, JSON-serializable specification for a quantum experiment.
    Detects both parameter-level and cross-parameter incompatibilities.
    """
    title: str
    model_name: str
    objective: str = "Automated quantum simulation and verification."
    physical: PhysicalParameters = field(default_factory=PhysicalParameters)
    numerical: NumericalParameters = field(default_factory=NumericalParameters)
    template_name: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    schema_version: str = CONFIG_SCHEMA_VERSION

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.title or not self.title.strip():
            errors.append("Experiment title cannot be empty.")
        if self.model_name not in SUPPORTED_MODELS:
            errors.append(
                f"Unsupported model_name '{self.model_name}'. Supported: {sorted(SUPPORTED_MODELS)}"
            )

        errors.extend(self.physical.validate())
        errors.extend(self.numerical.validate())

        # Cross-parameter compatibility checks
        active_points = (
            self.numerical.grid_points - 2
            if self.numerical.boundary_condition == "dirichlet"
            else self.numerical.grid_points
        )
        if self.model_name in {
            "infinite_square_well", "harmonic_oscillator", "finite_potential_well",
            "double_well_potential", "quantum_perturbation", "thermal_quantum_system"
        }:
            if self.numerical.num_eigenvalues >= active_points:
                errors.append(
                    f"num_eigenvalues ({self.numerical.num_eigenvalues}) must be strictly less than "
                    f"active grid points ({active_points})."
                )

        if self.model_name == "quantum_tunneling" and self.physical.initial_energy <= 0.0:
            errors.append(
                f"quantum_tunneling requires positive incident initial_energy (received {self.physical.initial_energy})."
            )

        if self.model_name == "coupled_quantum_channel" and self.physical.num_channels < 2:
            errors.append(
                f"coupled_quantum_channel requires num_channels >= 2 (received {self.physical.num_channels})."
            )

        if self.model_name in {"gaussian_wavepacket_propagation", "wavepacket_scattering", "quantum_state_evolution"}:
            sigma = float(self.physical.initial_state_params.get("sigma", 0.7))
            k0 = float(self.physical.initial_state_params.get("k0", 0.0))
            if sigma <= 0.0:
                errors.append(f"Wavepacket sigma must be strictly positive (received {sigma}).")
            dx = (self.physical.x_max - self.physical.x_min) / max(self.numerical.grid_points - 1, 1)
            if dx > 0 and abs(k0) >= math.pi / dx:
                errors.append(
                    f"Wavepacket |k0|={abs(k0):.3f} exceeds spatial Nyquist limit pi/dx={math.pi / dx:.3f}."
                )

        if self.model_name == "infinite_square_well" and self.numerical.integration_algorithm == "split_operator":
            # Only relevant if trying to evolve with infinite walls under split-operator
            pass

        return errors

    def assert_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError("Invalid ExperimentConfiguration: " + " | ".join(errors))

    def copy(self) -> "ExperimentConfiguration":
        return deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        self.assert_valid()
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfiguration":
        if not isinstance(data, dict):
            raise ValueError("Configuration data must be a dictionary.")
        for req in ("title", "model_name"):
            if req not in data:
                raise ValueError(f"Missing required configuration field '{req}'.")

        phys_raw = data.get("physical", {})
        num_raw = data.get("numerical", {})
        if not isinstance(phys_raw, dict) or not isinstance(num_raw, dict):
            raise ValueError("'physical' and 'numerical' sections must be JSON objects.")

        try:
            phys = PhysicalParameters(**phys_raw)
            num = NumericalParameters(**num_raw)
        except TypeError as exc:
            raise ValueError(f"Unknown or malformed parameter in configuration: {exc}") from exc

        cfg = cls(
            title=str(data["title"]),
            model_name=str(data["model_name"]),
            objective=str(data.get("objective", "Automated quantum simulation and verification.")),
            physical=phys,
            numerical=num,
            template_name=data.get("template_name"),
            tags=list(data.get("tags", [])),
            schema_version=str(data.get("schema_version", CONFIG_SCHEMA_VERSION))
        )
        cfg.assert_valid()
        return cfg

    @classmethod
    def import_json(cls, filepath: Union[str, Path]) -> "ExperimentConfiguration":
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted JSON configuration file '{path}': {exc}") from exc
        return cls.from_dict(raw)


class ExperimentBuilder:
    """Fluent builder for constructing validated QuantumExperiment instances."""

    def __init__(self, model_name: str, title: Optional[str] = None):
        self._config = ExperimentConfiguration(
            title=title if title is not None else f"Experiment: {model_name}",
            model_name=model_name
        )

    @classmethod
    def from_template(cls, template_name: str) -> "ExperimentBuilder":
        from .templates import ExperimentTemplateLibrary
        cfg = ExperimentTemplateLibrary.create_configuration(template_name)
        builder = cls(model_name=cfg.model_name, title=cfg.title)
        builder._config = cfg
        return builder

    @classmethod
    def from_configuration(cls, config: ExperimentConfiguration) -> "ExperimentBuilder":
        builder = cls(model_name=config.model_name, title=config.title)
        builder._config = config.copy()
        return builder

    def with_title(self, title: str) -> "ExperimentBuilder":
        self._config.title = str(title)
        return self

    def with_objective(self, objective: str) -> "ExperimentBuilder":
        self._config.objective = str(objective)
        return self

    def with_tags(self, *tags: str) -> "ExperimentBuilder":
        self._config.tags = [str(t) for t in tags]
        return self

    def set_physical(self, **kwargs: Any) -> "ExperimentBuilder":
        for k, v in kwargs.items():
            if not hasattr(self._config.physical, k):
                raise KeyError(f"Unknown physical parameter '{k}'.")
            setattr(self._config.physical, k, deepcopy(v))
        return self

    def set_potential_params(self, **kwargs: Any) -> "ExperimentBuilder":
        self._config.physical.potential_params.update(deepcopy(kwargs))
        return self

    def set_initial_state(self, state_type: str, **params: Any) -> "ExperimentBuilder":
        self._config.physical.initial_state_type = str(state_type)
        self._config.physical.initial_state_params.update(deepcopy(params))
        return self

    def set_numerical(self, **kwargs: Any) -> "ExperimentBuilder":
        for k, v in kwargs.items():
            if not hasattr(self._config.numerical, k):
                raise KeyError(f"Unknown numerical parameter '{k}'.")
            setattr(self._config.numerical, k, deepcopy(v))
        return self

    def build_configuration(self) -> ExperimentConfiguration:
        cfg = self._config.copy()
        cfg.assert_valid()
        return cfg

    def build(self, experiment_id: Optional[str] = None):
        from .models import QuantumExperiment
        cfg = self.build_configuration()
        return QuantumExperiment(configuration=cfg, experiment_id=experiment_id)
