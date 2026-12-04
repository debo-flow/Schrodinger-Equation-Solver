"""
Quantum Spin & Angular Momentum Engine (Milestone 31, v1.6.0).

Provides general spin-s and orbital-l Hilbert spaces, Pauli matrices, exact
ladder-operator constructions, angular momentum algebra verification, quantum
state analysis, directional spin measurement simulation, SymPy-backed
Clebsch-Gordan coefficients, coupled/uncoupled combined angular momentum
systems (J = L + S), a reusable spin Hamiltonian foundation, and PlotManager
visualizations.
"""

from .states import (
    QuantumNumberLike,
    SpinQuantumNumber,
    validate_angular_momentum_number,
    validate_magnetic_number,
    allowed_magnetic_numbers,
    format_half_integer,
    QuantumSpinState,
    StateAnalysisReport,
    StateAnalyzer
)
from .operators import (
    PauliMatrices,
    AngularMomentumOperator,
    SpinOperators,
    OrbitalAngularMomentumOperators,
    AlgebraValidationReport,
    AngularMomentumAlgebra
)
from .measurement import (
    SpinMeasurementOutcome,
    SpinMeasurementResult,
    StochasticMeasurementSample,
    SpinMeasurementSimulator
)
from .coupling import (
    ClebschGordanEngine,
    UncoupledBasisLabel,
    CoupledBasisLabel,
    CombinedAngularMomentumSystem
)
from .hamiltonian import (
    SpinEigenResult,
    SpinHamiltonian,
    SpinHamiltonianSolver
)
from .engine import QuantumSpinEngine

__all__ = [
    "QuantumNumberLike",
    "SpinQuantumNumber",
    "validate_angular_momentum_number",
    "validate_magnetic_number",
    "allowed_magnetic_numbers",
    "format_half_integer",
    "QuantumSpinState",
    "StateAnalysisReport",
    "StateAnalyzer",
    "PauliMatrices",
    "AngularMomentumOperator",
    "SpinOperators",
    "OrbitalAngularMomentumOperators",
    "AlgebraValidationReport",
    "AngularMomentumAlgebra",
    "SpinMeasurementOutcome",
    "SpinMeasurementResult",
    "StochasticMeasurementSample",
    "SpinMeasurementSimulator",
    "ClebschGordanEngine",
    "UncoupledBasisLabel",
    "CoupledBasisLabel",
    "CombinedAngularMomentumSystem",
    "SpinEigenResult",
    "SpinHamiltonian",
    "SpinHamiltonianSolver",
    "QuantumSpinEngine"
]
