"""
Magnetic Field & Zeeman Effect Simulator (Milestone 32, v1.7.0).

Extends Milestone 31 (`schrodinger.spin`) and Milestone 30 (`schrodinger.radial`)
with SI-first physical constants, orbital and spin magnetic moment operators,
external magnetic field models, Zeeman interaction Hamiltonians, weak-field
(Landé g_J), strong-field (Paschen-Back), and intermediate-field (H_0 + H_SO + H_Z)
regimes, overlap-tracked magnetic field sweeps, Wigner-Eckart dipole transition
analysis, and PlotManager visualizations.
"""

from .constants import (
    MagneticUnitSystem,
    MagneticConstants,
    get_magnetic_constants,
    joules_to_ev,
    ev_to_joules,
    energy_to_frequency_hz,
    energy_to_wavenumber_cm_inv
)
from .field import (
    MagneticFieldModel,
    ExternalMagneticField,
    UniformMagneticField
)
from .moments import (
    OrbitalMagneticMoment,
    SpinMagneticMoment,
    TotalMagneticMoment
)
from .hamiltonian import (
    ZeemanHamiltonianConfig,
    ZeemanHamiltonianBuilder
)
from .regimes import (
    lande_g_factor,
    WeakFieldLevel,
    WeakFieldZeemanResult,
    WeakFieldZeemanAnalyzer,
    StrongFieldLevel,
    StrongFieldZeemanResult,
    StrongFieldZeemanAnalyzer,
    IntermediateFieldStateInfo,
    IntermediateFieldResult,
    IntermediateFieldSolver
)
from .sweep import (
    MagneticFieldSweepConfig,
    FieldPointAnalysis,
    MagneticFieldSweepResult,
    MagneticFieldSweepEngine
)
from .transitions import (
    Polarization,
    SpectralTransition,
    DipoleTransitionResult,
    DipoleTransitionAnalyzer
)
from .engine import MagneticZeemanEngine

__all__ = [
    "MagneticUnitSystem",
    "MagneticConstants",
    "get_magnetic_constants",
    "joules_to_ev",
    "ev_to_joules",
    "energy_to_frequency_hz",
    "energy_to_wavenumber_cm_inv",
    "MagneticFieldModel",
    "ExternalMagneticField",
    "UniformMagneticField",
    "OrbitalMagneticMoment",
    "SpinMagneticMoment",
    "TotalMagneticMoment",
    "ZeemanHamiltonianConfig",
    "ZeemanHamiltonianBuilder",
    "lande_g_factor",
    "WeakFieldLevel",
    "WeakFieldZeemanResult",
    "WeakFieldZeemanAnalyzer",
    "StrongFieldLevel",
    "StrongFieldZeemanResult",
    "StrongFieldZeemanAnalyzer",
    "IntermediateFieldStateInfo",
    "IntermediateFieldResult",
    "IntermediateFieldSolver",
    "MagneticFieldSweepConfig",
    "FieldPointAnalysis",
    "MagneticFieldSweepResult",
    "MagneticFieldSweepEngine",
    "Polarization",
    "SpectralTransition",
    "DipoleTransitionResult",
    "DipoleTransitionAnalyzer",
    "MagneticZeemanEngine"
]
