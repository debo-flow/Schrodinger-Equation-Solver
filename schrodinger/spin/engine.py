"""High-level `QuantumSpinEngine` facade unifying Milestone 31 spin and angular momentum tools."""

from typing import Literal, Optional, Tuple
from .states import QuantumNumberLike, QuantumSpinState, StateAnalyzer
from .operators import (
    AngularMomentumAlgebra,
    OrbitalAngularMomentumOperators,
    PauliMatrices,
    SpinOperators
)
from .measurement import (
    AxisOrDirection,
    SpinMeasurementResult,
    SpinMeasurementSimulator,
    StochasticMeasurementSample
)
from .coupling import ClebschGordanEngine, CombinedAngularMomentumSystem
from .hamiltonian import SpinEigenResult, SpinHamiltonian, SpinHamiltonianSolver


class QuantumSpinEngine:
    """Unified public entry point for quantum spin, orbital angular momentum, CG coupling, and spin Hamiltonians."""

    pauli = PauliMatrices
    states = QuantumSpinState
    analyzer = StateAnalyzer
    algebra = AngularMomentumAlgebra
    clebsch_gordan = ClebschGordanEngine
    hamiltonian = SpinHamiltonian
    solver = SpinHamiltonianSolver

    @staticmethod
    def spin_system(
        s: QuantumNumberLike = "1/2",
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        use_sparse: Optional[bool] = None
    ) -> SpinOperators:
        return SpinOperators(s=s, unit_system=unit_system, hbar=hbar, use_sparse=use_sparse)

    @staticmethod
    def orbital_system(
        l: int = 1,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        use_sparse: Optional[bool] = None
    ) -> OrbitalAngularMomentumOperators:
        return OrbitalAngularMomentumOperators(l=l, unit_system=unit_system, hbar=hbar, use_sparse=use_sparse)

    @staticmethod
    def combined_system(
        l: int = 1,
        s: QuantumNumberLike = "1/2",
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        orbital_first: bool = True,
        use_sparse: Optional[bool] = None
    ) -> CombinedAngularMomentumSystem:
        return CombinedAngularMomentumSystem(
            l_or_j1=l,
            s_or_j2=s,
            unit_system=unit_system,
            hbar=hbar,
            orbital_first=orbital_first,
            use_sparse=use_sparse
        )

    @staticmethod
    def measure_spin(
        state: QuantumSpinState,
        direction: AxisOrDirection = "z",
        s: Optional[QuantumNumberLike] = None,
        hbar: Optional[float] = None
    ) -> SpinMeasurementResult:
        s_resolved = s if s is not None else (state.j if state.j is not None else 0.5 * (state.dimension - 1))
        ops = SpinOperators(s=s_resolved, hbar=hbar)
        return SpinMeasurementSimulator(ops).measure(state, direction=direction)

    @staticmethod
    def sample_spin_measurement(
        state: QuantumSpinState,
        direction: AxisOrDirection = "z",
        num_shots: int = 1000,
        seed: int = 42,
        s: Optional[QuantumNumberLike] = None,
        hbar: Optional[float] = None
    ) -> StochasticMeasurementSample:
        s_resolved = s if s is not None else (state.j if state.j is not None else 0.5 * (state.dimension - 1))
        ops = SpinOperators(s=s_resolved, hbar=hbar)
        return SpinMeasurementSimulator(ops).sample_measurements(
            state, direction=direction, num_shots=num_shots, seed=seed
        )
