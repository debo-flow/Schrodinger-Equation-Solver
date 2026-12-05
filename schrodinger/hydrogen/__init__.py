"""
Hydrogen Atom & Atomic Structure Solver (Milestone 33, v1.8.0).

Integrates Milestone 30 (Radial Solver & Spherical Harmonics), Milestone 31
(Quantum Spin & Angular Momentum), and Milestone 32 (Magnetic Field & Zeeman
Effect) to provide a non-relativistic analytical and numerical platform for
hydrogen and hydrogen-like ions (Z = 1, 2, 3, ...).
"""

from .foundation import (
    HydrogenUnitSystem,
    HydrogenModelConfig,
    HydrogenPhysicsConstants,
    create_hydrogen_coulomb_potential
)
from .quantum_numbers import (
    HydrogenQuantumNumbers,
    orbital_letter,
    DegeneracyLevelInfo,
    HydrogenDegeneracyAnalyzer
)
from .energies import (
    HydrogenEnergyLevel,
    HydrogenEnergyEngine
)
from .wavefunctions import (
    HydrogenRadialWavefunction,
    HydrogenWavefunction
)
from .orbitals import (
    RealOrbitalSpec,
    REAL_ORBITAL_REGISTRY,
    AtomicOrbital,
    RadialProbabilityReport,
    HydrogenProbabilityAnalyzer
)
from .observables import (
    HydrogenObservablesReport,
    HydrogenObservablesEngine
)
from .numerical import (
    NumericalHydrogenComparison,
    HydrogenConvergencePoint,
    HydrogenConvergenceStudy,
    HydrogenNumericalValidator
)
from .magnetic import (
    HydrogenMagneticStateAnalysis,
    HydrogenMagneticBridge
)
from .atom import (
    HydrogenState,
    HydrogenAtom,
    HydrogenAtomEngine
)

__all__ = [
    "HydrogenUnitSystem",
    "HydrogenModelConfig",
    "HydrogenPhysicsConstants",
    "create_hydrogen_coulomb_potential",
    "HydrogenQuantumNumbers",
    "orbital_letter",
    "DegeneracyLevelInfo",
    "HydrogenDegeneracyAnalyzer",
    "HydrogenEnergyLevel",
    "HydrogenEnergyEngine",
    "HydrogenRadialWavefunction",
    "HydrogenWavefunction",
    "RealOrbitalSpec",
    "REAL_ORBITAL_REGISTRY",
    "AtomicOrbital",
    "RadialProbabilityReport",
    "HydrogenProbabilityAnalyzer",
    "HydrogenObservablesReport",
    "HydrogenObservablesEngine",
    "NumericalHydrogenComparison",
    "HydrogenConvergencePoint",
    "HydrogenConvergenceStudy",
    "HydrogenNumericalValidator",
    "HydrogenMagneticStateAnalysis",
    "HydrogenMagneticBridge",
    "HydrogenState",
    "HydrogenAtom",
    "HydrogenAtomEngine"
]
