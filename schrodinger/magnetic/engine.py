"""High-level `MagneticZeemanEngine` facade unifying Milestone 32 capabilities."""

from typing import Optional, Sequence, Tuple, Union
from schrodinger.spin.hamiltonian import SpinEigenResult, SpinHamiltonianSolver
from schrodinger.spin.states import QuantumNumberLike
from .constants import MagneticConstants, MagneticUnitSystem, get_magnetic_constants
from .field import ExternalMagneticField
from .moments import OrbitalMagneticMoment, SpinMagneticMoment, TotalMagneticMoment
from .hamiltonian import ZeemanHamiltonianBuilder, ZeemanHamiltonianConfig
from .regimes import (
    IntermediateFieldResult,
    IntermediateFieldSolver,
    StrongFieldZeemanAnalyzer,
    StrongFieldZeemanResult,
    WeakFieldZeemanAnalyzer,
    WeakFieldZeemanResult,
    lande_g_factor
)
from .sweep import (
    MagneticFieldSweepConfig,
    MagneticFieldSweepEngine,
    MagneticFieldSweepResult
)
from .transitions import DipoleTransitionAnalyzer, DipoleTransitionResult


class MagneticZeemanEngine:
    """Unified public entry point for magnetic moments, Zeeman splitting, field sweeps, and dipole spectra."""

    constants = staticmethod(get_magnetic_constants)
    field = ExternalMagneticField
    hamiltonian = ZeemanHamiltonianBuilder
    weak_field = WeakFieldZeemanAnalyzer
    strong_field = StrongFieldZeemanAnalyzer
    intermediate_field = IntermediateFieldSolver
    sweeps = MagneticFieldSweepEngine
    transitions = DipoleTransitionAnalyzer
    lande_g = staticmethod(lande_g_factor)

    @staticmethod
    def orbital_moment(
        l: int,
        unit_system: MagneticUnitSystem = "si",
        g_l: float = 1.0
    ) -> OrbitalMagneticMoment:
        return OrbitalMagneticMoment(l=l, unit_system=unit_system, g_l=g_l)

    @staticmethod
    def spin_moment(
        s: QuantumNumberLike = "1/2",
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None
    ) -> SpinMagneticMoment:
        return SpinMagneticMoment(s=s, unit_system=unit_system, g_s=g_s)

    @staticmethod
    def total_moment(
        l: int = 1,
        s: QuantumNumberLike = "1/2",
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0
    ) -> TotalMagneticMoment:
        return TotalMagneticMoment(l=l, s=s, unit_system=unit_system, g_s=g_s, g_l=g_l)

    @staticmethod
    def solve_spin_zeeman(
        field: Union[ExternalMagneticField, float],
        s: QuantumNumberLike = "1/2",
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        unperturbed_energy: float = 0.0
    ) -> SpinEigenResult:
        c = get_magnetic_constants(unit_system=unit_system, g_s=g_s)
        b_obj = field if isinstance(field, ExternalMagneticField) else ExternalMagneticField.along_z(field, c.field_unit_label)
        ham = ZeemanHamiltonianBuilder.spin_zeeman(s=s, field=b_obj, constants=c, unperturbed_energy=unperturbed_energy)
        return SpinHamiltonianSolver.solve(ham)

    @staticmethod
    def solve_orbital_zeeman(
        field: Union[ExternalMagneticField, float],
        l: int = 1,
        unit_system: MagneticUnitSystem = "si",
        g_l: float = 1.0,
        unperturbed_energy: float = 0.0
    ) -> SpinEigenResult:
        c = get_magnetic_constants(unit_system=unit_system, g_l=g_l)
        b_obj = field if isinstance(field, ExternalMagneticField) else ExternalMagneticField.along_z(field, c.field_unit_label)
        ham = ZeemanHamiltonianBuilder.orbital_zeeman(l=l, field=b_obj, constants=c, unperturbed_energy=unperturbed_energy)
        return SpinHamiltonianSolver.solve(ham)

    @staticmethod
    def solve_intermediate(
        l: int,
        s: QuantumNumberLike,
        field: Union[ExternalMagneticField, float],
        spin_orbit_coupling: float,
        unperturbed_energy: float = 0.0,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        include_analytical_references: bool = False
    ) -> IntermediateFieldResult:
        return IntermediateFieldSolver.solve(
            l=l,
            s=s,
            field=field,
            spin_orbit_coupling=spin_orbit_coupling,
            unperturbed_energy=unperturbed_energy,
            unit_system=unit_system,
            g_s=g_s,
            g_l=g_l,
            include_analytical_references=include_analytical_references
        )

    @staticmethod
    def run_sweep(
        b_start: float,
        b_end: float,
        num_points: int = 51,
        model: str = "combined",
        l: int = 1,
        s: QuantumNumberLike = "1/2",
        spin_orbit_coupling: float = 0.0,
        unperturbed_energy: float = 0.0,
        direction: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        spacing: str = "linear",
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        selected_states: Optional[Sequence[int]] = None
    ) -> MagneticFieldSweepResult:
        h_cfg = ZeemanHamiltonianConfig(
            model=model,  # type: ignore[arg-type]
            l=l,
            s=s,
            unit_system=unit_system,
            g_s=g_s,
            g_l=g_l,
            unperturbed_energy=unperturbed_energy,
            spin_orbit_coupling=spin_orbit_coupling
        )
        s_cfg = MagneticFieldSweepConfig(
            b_start=b_start,
            b_end=b_end,
            num_points=num_points,
            direction=direction,
            spacing=spacing,  # type: ignore[arg-type]
            selected_states=None if selected_states is None else tuple(selected_states)
        )
        return MagneticFieldSweepEngine.run(h_cfg, s_cfg)
