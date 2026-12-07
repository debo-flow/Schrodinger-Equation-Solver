"""
High-Level `QuantumScatteringSystem` & `QuantumScatteringEngine` API (Milestone 35).

Conceptual usage:
    potential = GaussianScatteringPotential(depth=5.0, width=1.0)
    system = QuantumScatteringSystem(potential=potential, reduced_mass=1.0, energy=2.0)
    result = system.solve(l_max=6)
    deltas = result.phase_shifts()
    f_th   = result.scattering_amplitude(theta=0.5)
    ds     = result.differential_cross_section(theta=0.5)
    sigma  = result.total_cross_section()
"""

from typing import Optional, Sequence, Tuple
import numpy as np

from schrodinger.radial.potentials import RadialPotential
from .analysis import ScatteringAnalysisResult, ScatteringAnalyzer
from .bessel import SphericalBesselEngine
from .coulomb import CoulombScatteringEngine
from .foundation import (
    CrossSectionUnit,
    ScatteringKinematics,
    ScatteringUnitSystem
)
from .potentials import (
    FreeScatteringPotential,
    GaussianScatteringPotential,
    RegularizedCoulombPotential,
    ScatteringPotential,
    ScreenedCoulombScatteringPotential,
    SphericalBarrierPotential,
    SphericalWellScatteringPotential,
    YukawaScatteringPotential,
    wrap_radial_potential_for_scattering
)
from .radial_solver import RadialScatteringConfig, RadialScatteringSolver
from .resonances import ResonanceAnalyzer, ResonanceScanResult
from .spin_channels import SpinDependentScatteringFoundation


class QuantumScatteringSystem:
    """High-level non-relativistic central-potential quantum scattering system (E > 0)."""

    def __init__(
        self,
        potential: RadialPotential,
        energy: float,
        reduced_mass: Optional[float] = None,
        m1: Optional[float] = None,
        m2: Optional[float] = None,
        unit_system: ScatteringUnitSystem = "atomic",
        hbar_override: Optional[float] = None,
        radial_config: Optional[RadialScatteringConfig] = None
    ):
        self.potential: ScatteringPotential = wrap_radial_potential_for_scattering(potential)
        self.kinematics = ScatteringKinematics.from_energy(
            energy=energy,
            reduced_mass=reduced_mass,
            m1=m1,
            m2=m2,
            unit_system=unit_system,
            hbar_override=hbar_override
        )
        self.radial_config = radial_config

    def solve(
        self,
        l_max: Optional[int] = None,
        auto_converge: bool = False,
        tol: float = 1e-4,
        l_max_limit: int = 40
    ) -> ScatteringAnalysisResult:
        """
        Solves partial waves either up to a fixed `l_max` or automatically until
        partial-wave convergence tolerance `tol` is satisfied.
        """
        if auto_converge or l_max is None:
            return ScatteringAnalyzer.solve_auto_converged(
                potential=self.potential,
                kin=self.kinematics,
                tol=tol,
                l_max_limit=l_max_limit,
                radial_config=self.radial_config
            )
        return ScatteringAnalyzer.solve_fixed_l_max(
            potential=self.potential,
            kin=self.kinematics,
            l_max=int(l_max),
            radial_config=self.radial_config
        )

    def energy_spectrum(
        self,
        energies: Sequence[float],
        l_max: Optional[int] = None,
        tol: float = 1e-4,
        unit: CrossSectionUnit = "native"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluates total cross-section sigma_total(E) across an array of energies."""
        e_arr = np.asarray(energies, dtype=np.float64)
        sig_arr = np.zeros_like(e_arr)
        for idx, ev in enumerate(e_arr):
            sub_sys = QuantumScatteringSystem(
                potential=self.potential,
                energy=float(ev),
                reduced_mass=self.kinematics.reduced_mass,
                unit_system=self.kinematics.unit_system,
                hbar_override=self.kinematics.hbar,
                radial_config=self.radial_config
            )
            res = sub_sys.solve(l_max=l_max, auto_converge=(l_max is None), tol=tol)
            sig_arr[idx] = res.total_cross_section(unit=unit)
        return e_arr, sig_arr

    def scan_resonances(
        self,
        l: int,
        e_min: float,
        e_max: float,
        num_points: int = 80
    ) -> ResonanceScanResult:
        return ResonanceAnalyzer.scan_potential(
            potential=self.potential,
            l=l,
            e_min=e_min,
            e_max=e_max,
            num_points=num_points,
            reduced_mass=self.kinematics.reduced_mass,
            unit_system=self.kinematics.unit_system,
            radial_config=self.radial_config
        )


class QuantumScatteringEngine:
    """Top-level facade mirroring Milestones 26-34 public engine design."""

    system = QuantumScatteringSystem
    bessel = SphericalBesselEngine
    radial_solver = RadialScatteringSolver
    analyzer = ScatteringAnalyzer
    resonances = ResonanceAnalyzer
    coulomb = CoulombScatteringEngine
    spin_channels = SpinDependentScatteringFoundation

    # Built-in central scattering potential constructors
    free_potential = FreeScatteringPotential
    spherical_well = SphericalWellScatteringPotential
    spherical_barrier = SphericalBarrierPotential
    gaussian_potential = GaussianScatteringPotential
    yukawa_potential = YukawaScatteringPotential
    screened_coulomb = ScreenedCoulombScatteringPotential
    regularized_coulomb = RegularizedCoulombPotential
