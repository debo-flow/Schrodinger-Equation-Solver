"""
High-Level `HydrogenAtom`, `HydrogenState`, and `HydrogenAtomEngine` API (Milestone 33).

Example usage:
    atom = HydrogenAtom(Z=1)
    state = atom.state(n=2, l=1, m=0)
    e = state.energy(unit="ev")
    psi = state.wavefunction(r, theta, phi)
    rho = state.probability_density(r, theta, phi)
    p_r = state.radial_probability(r)
"""

from fractions import Fraction
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.magnetic.field import ExternalMagneticField
from schrodinger.radial.solvers import RadialDiscretization
from schrodinger.spin.states import QuantumNumberLike
from .energies import EnergyUnit, HydrogenEnergyEngine, HydrogenEnergyLevel
from .foundation import (
    HydrogenModelConfig,
    HydrogenPhysicsConstants,
    HydrogenUnitSystem,
    create_hydrogen_coulomb_potential
)
from .magnetic import HydrogenMagneticBridge, HydrogenMagneticStateAnalysis
from .numerical import (
    HydrogenConvergenceStudy,
    HydrogenNumericalValidator,
    NumericalHydrogenComparison
)
from .observables import HydrogenObservablesEngine, HydrogenObservablesReport
from .orbitals import (
    AtomicOrbital,
    HydrogenProbabilityAnalyzer,
    RadialProbabilityReport
)
from .quantum_numbers import (
    DegeneracyLevelInfo,
    HydrogenDegeneracyAnalyzer,
    HydrogenQuantumNumbers
)
from .wavefunctions import ArrayOrScalar, HydrogenRadialWavefunction, HydrogenWavefunction


class HydrogenState:
    """High-level single-electron hydrogenic quantum state |n, l, m, m_s>."""

    def __init__(self, quantum_numbers: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants):
        self.quantum_numbers = quantum_numbers
        self.constants = constants
        self._energy_engine = HydrogenEnergyEngine(constants)
        self._wf = HydrogenWavefunction(quantum_numbers, constants)
        self._orbital = AtomicOrbital(quantum_numbers, constants)

    @property
    def n(self) -> int:
        return self.quantum_numbers.n

    @property
    def l(self) -> int:
        return self.quantum_numbers.l

    @property
    def m(self) -> int:
        return self.quantum_numbers.m_l

    @property
    def m_s(self) -> Fraction:
        return self.quantum_numbers.m_s

    @property
    def label(self) -> str:
        return self.quantum_numbers.state_label

    @property
    def orbital(self) -> AtomicOrbital:
        return self._orbital

    @property
    def radial_wavefunction_obj(self) -> HydrogenRadialWavefunction:
        return self._wf.radial

    def energy(self, unit: EnergyUnit = "native") -> float:
        return self._energy_engine.energy(self.n, unit=unit)

    def binding_energy(self, unit: EnergyUnit = "native") -> float:
        return self._energy_engine.binding_energy(self.n, unit=unit)

    def radial_wavefunction(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Physical radial wavefunction R_{nl}(r)."""
        return self._wf.radial.evaluate_R(r)

    def reduced_radial_wavefunction(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Reduced radial wavefunction u_{nl}(r) = r R_{nl}(r)."""
        return self._wf.radial.evaluate_u(r)

    def radial_probability(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Radial probability density P_{nl}(r) = r^2 |R_{nl}(r)|^2."""
        return self._wf.radial.radial_probability_density(r)

    def wavefunction(
        self,
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[complex, np.ndarray]:
        """Full 3D complex wavefunction Psi_{nlm}(r, theta, phi) = R_{nl}(r) Y_l^m(theta, phi)."""
        return self._wf.evaluate_spherical(r, theta, phi)

    def wavefunction_cartesian(
        self,
        x: ArrayOrScalar,
        y: ArrayOrScalar,
        z: ArrayOrScalar
    ) -> Union[complex, np.ndarray]:
        return self._wf.evaluate_cartesian(x, y, z)

    def probability_density(
        self,
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[float, np.ndarray]:
        """Full 3D spatial probability density |Psi_{nlm}(r, theta, phi)|^2."""
        return self._wf.probability_density_3d(r, theta, phi)

    def probability_inside(self, radius: float) -> float:
        """Probability P(r <= radius) inside a sphere of radius R."""
        return HydrogenProbabilityAnalyzer.probability_inside(self._wf.radial, radius)

    def probability_between(self, r_min: float, r_max: float) -> float:
        """Probability P(r_min <= r <= r_max) inside a spherical shell."""
        return HydrogenProbabilityAnalyzer.probability_between(self._wf.radial, r_min, r_max)

    def radial_probability_report(self) -> RadialProbabilityReport:
        return HydrogenProbabilityAnalyzer.analyze(self._wf.radial)

    def observables(self, verify_with_quadrature: bool = True) -> HydrogenObservablesReport:
        return HydrogenObservablesEngine.compute_all(
            self.quantum_numbers, self.constants, verify_with_quadrature=verify_with_quadrature
        )

    def verify_normalization(self) -> Tuple[float, float]:
        return self._wf.verify_full_normalization()

    def compare_numerical(
        self,
        r_max: Optional[float] = None,
        num_points: int = 90,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> NumericalHydrogenComparison:
        return HydrogenNumericalValidator.compare_state(
            qn=self.quantum_numbers,
            constants=self.constants,
            r_max=r_max,
            num_points=num_points,
            discretization=discretization,
            fem_order=fem_order
        )

    def zeeman_analysis(
        self,
        field: Union[ExternalMagneticField, float],
        g_s: Optional[float] = None
    ) -> HydrogenMagneticStateAnalysis:
        return HydrogenMagneticBridge.analyze_state(
            qn=self.quantum_numbers,
            h_constants=self.constants,
            field=field,
            g_s=g_s
        )


class HydrogenAtom:
    """
    High-level model of a hydrogen atom (Z = 1) or hydrogen-like ion (Z = 2, 3, ...).
    Supports both atomic and SI units and distinguishes reduced-mass vs. infinite nuclear mass.
    """

    def __init__(
        self,
        Z: int = 1,
        unit_system: HydrogenUnitSystem = "atomic",
        use_reduced_mass: bool = True,
        nuclear_mass_si: Optional[float] = None,
        mass_number: Optional[int] = None
    ):
        self.config = HydrogenModelConfig(
            Z=Z,
            unit_system=unit_system,
            use_reduced_mass=use_reduced_mass,
            nuclear_mass_si=nuclear_mass_si,
            mass_number=mass_number
        )
        self.constants = HydrogenPhysicsConstants.from_config(self.config)
        self.potential = create_hydrogen_coulomb_potential(self.constants)
        self.energy_engine = HydrogenEnergyEngine(self.constants)

    @property
    def Z(self) -> int:
        return self.constants.Z

    def state(
        self,
        n: int,
        l: int = 0,
        m: int = 0,
        m_s: QuantumNumberLike = Fraction(1, 2)
    ) -> HydrogenState:
        """Returns a validated `HydrogenState` |n, l, m, m_s>."""
        qn = HydrogenQuantumNumbers(n=n, l=l, m_l=m, m_s=m_s)
        return HydrogenState(qn, self.constants)

    def real_orbital(self, label: str) -> AtomicOrbital:
        """Returns a real orbital linear combination such as '1s', '2p_x', '3d_z2', '3d_xy'."""
        return AtomicOrbital.from_real_label(label, self.constants)

    def energy(self, n: int, unit: EnergyUnit = "native") -> float:
        return self.energy_engine.energy(n, unit=unit)

    def energy_level(self, n: int) -> HydrogenEnergyLevel:
        return self.energy_engine.level(n)

    def energy_table(self, n_max: int = 5) -> List[Dict[str, Any]]:
        return self.energy_engine.energy_table(n_max=n_max)

    def degeneracy(self, n: int) -> DegeneracyLevelInfo:
        return HydrogenDegeneracyAnalyzer.shell_summary(n)

    def convergence_study(
        self,
        n: int = 1,
        l: int = 0,
        point_counts: Sequence[int] = (30, 50, 80, 110),
        r_max: Optional[float] = None,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> HydrogenConvergenceStudy:
        qn = HydrogenQuantumNumbers(n=n, l=l, m_l=0)
        return HydrogenNumericalValidator.convergence_study(
            qn=qn, constants=self.constants, point_counts=point_counts,
            r_max=r_max, discretization=discretization, fem_order=fem_order
        )


class HydrogenAtomEngine:
    """Top-level facade mirroring the architecture of Milestones 26-32."""

    atom = HydrogenAtom
    quantum_numbers = HydrogenQuantumNumbers
    degeneracy = HydrogenDegeneracyAnalyzer
    probability = HydrogenProbabilityAnalyzer
    observables = HydrogenObservablesEngine
    numerical = HydrogenNumericalValidator
    magnetic = HydrogenMagneticBridge

    @staticmethod
    def create(
        Z: int = 1,
        unit_system: HydrogenUnitSystem = "atomic",
        use_reduced_mass: bool = True,
        nuclear_mass_si: Optional[float] = None,
        mass_number: Optional[int] = None
    ) -> HydrogenAtom:
        return HydrogenAtom(
            Z=Z,
            unit_system=unit_system,
            use_reduced_mass=use_reduced_mass,
            nuclear_mass_si=nuclear_mass_si,
            mass_number=mass_number
        )
