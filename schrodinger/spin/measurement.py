"""
Quantum Spin Measurement Simulator along X, Y, Z, or Arbitrary Unit Vector n.

Strictly separates exact quantum-mechanical Born-rule probability calculations
(`measure(...)`) from reproducible stochastic shot sampling (`sample_measurements(...)`).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from .states import QuantumSpinState, StateAnalyzer
from .operators import AngularMomentumOperator, SpinOperators


AxisOrDirection = Union[Literal["x", "y", "z", "X", "Y", "Z"], Tuple[float, float, float], np.ndarray]


def _resolve_unit_direction(direction: AxisOrDirection) -> Tuple[float, float, float]:
    if isinstance(direction, str):
        key = direction.strip().lower()
        if key == "x":
            return (1.0, 0.0, 0.0)
        if key == "y":
            return (0.0, 1.0, 0.0)
        if key == "z":
            return (0.0, 0.0, 1.0)
        raise InvalidPhysicalParameterError(f"Unknown measurement axis '{direction}'. Use 'x', 'y', 'z', or a 3-vector.")
    vec = np.asarray(direction, dtype=np.float64)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise InvalidPhysicalParameterError("Direction must be a finite 3-element vector (n_x, n_y, n_z).")
    nrm = float(np.linalg.norm(vec))
    if nrm <= 1e-15:
        raise InvalidPhysicalParameterError("Measurement direction cannot be the zero vector.")
    u = vec / nrm
    return (float(u[0]), float(u[1]), float(u[2]))


@dataclass(frozen=True)
class SpinMeasurementOutcome:
    """Single projective measurement outcome along S_n."""
    eigenvalue: float
    probability: float
    eigenstate: QuantumSpinState


@dataclass(frozen=True)
class SpinMeasurementResult:
    """Exact quantum-mechanical measurement distribution for S_n = n . S."""
    direction: Tuple[float, float, float]
    operator: AngularMomentumOperator
    outcomes: Tuple[SpinMeasurementOutcome, ...]
    expected_value: float
    variance: float
    standard_deviation: float
    total_probability: float

    def probabilities_array(self) -> np.ndarray:
        return np.array([o.probability for o in self.outcomes], dtype=np.float64)

    def eigenvalues_array(self) -> np.ndarray:
        return np.array([o.eigenvalue for o in self.outcomes], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": self.direction,
            "expected_value": self.expected_value,
            "variance": self.variance,
            "standard_deviation": self.standard_deviation,
            "total_probability": self.total_probability,
            "outcomes": [
                {"eigenvalue": o.eigenvalue, "probability": o.probability}
                for o in self.outcomes
            ]
        }


@dataclass(frozen=True)
class StochasticMeasurementSample:
    """Separate reproducible Monte Carlo measurement sample drawn from exact Born probabilities."""
    direction: Tuple[float, float, float]
    num_shots: int
    seed: int
    eigenvalues: Tuple[float, ...]
    counts: Tuple[int, ...]
    empirical_probabilities: Tuple[float, ...]
    exact_probabilities: Tuple[float, ...]
    sample_mean: float
    exact_mean: float


class SpinMeasurementSimulator:
    """Exact projective spin measurement simulator with optional seeded shot sampling."""

    def __init__(self, spin_ops: SpinOperators):
        self.spin_ops = spin_ops

    def measure(
        self,
        state: QuantumSpinState,
        direction: AxisOrDirection = "z"
    ) -> SpinMeasurementResult:
        """
        Computes exact eigenvalues, eigenstates, Born probabilities, expectation value,
        and standard deviation for measuring S_n = n_x S_x + n_y S_y + n_z S_z.
        """
        if state.dimension != self.spin_ops.dimension:
            raise InvalidPhysicalParameterError(
                f"State dimension ({state.dimension}) != spin-{self.spin_ops.s} dimension ({self.spin_ops.dimension})."
            )
        unit_n = _resolve_unit_direction(direction)
        s_n = self.spin_ops.directional(unit_n)
        grouped = StateAnalyzer.measurement_probabilities(state, s_n)

        outcomes: List[SpinMeasurementOutcome] = []
        for lam, prob, vec in grouped:
            eig_state = QuantumSpinState(
                vec,
                j=self.spin_ops.s,
                basis_labels=state.basis_labels,
                normalize=True
            )
            outcomes.append(SpinMeasurementOutcome(eigenvalue=lam, probability=prob, eigenstate=eig_state))

        exp_val = float(np.real(StateAnalyzer.expectation_value(state, s_n)))
        var = StateAnalyzer.variance(state, s_n)
        tot_p = float(sum(o.probability for o in outcomes))
        return SpinMeasurementResult(
            direction=unit_n,
            operator=s_n,
            outcomes=tuple(outcomes),
            expected_value=exp_val,
            variance=var,
            standard_deviation=math.sqrt(var),
            total_probability=tot_p
        )

    def sample_measurements(
        self,
        state: QuantumSpinState,
        direction: AxisOrDirection = "z",
        num_shots: int = 1000,
        seed: int = 42
    ) -> StochasticMeasurementSample:
        """
        Draws reproducible Monte Carlo measurement shots from the exact Born distribution.
        Kept strictly separate from exact analytical probability calculation.
        """
        if not isinstance(num_shots, (int, np.integer)) or int(num_shots) < 1:
            raise InvalidPhysicalParameterError(f"num_shots must be an integer >= 1. Received: {num_shots}.")
        exact = self.measure(state, direction=direction)
        probs = exact.probabilities_array()
        probs = probs / np.sum(probs)
        evals = exact.eigenvalues_array()

        rng = np.random.default_rng(int(seed))
        counts = rng.multinomial(int(num_shots), probs)
        emp_probs = counts / float(num_shots)
        sample_mean = float(np.sum(emp_probs * evals))
        return StochasticMeasurementSample(
            direction=exact.direction,
            num_shots=int(num_shots),
            seed=int(seed),
            eigenvalues=tuple(float(v) for v in evals),
            counts=tuple(int(c) for c in counts),
            empirical_probabilities=tuple(float(p) for p in emp_probs),
            exact_probabilities=tuple(float(p) for p in probs),
            sample_mean=sample_mean,
            exact_mean=exact.expected_value
        )
