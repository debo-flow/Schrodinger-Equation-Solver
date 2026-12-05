"""
Milestone 32 Magnetic Field & Zeeman Integration for Hydrogenic States (Milestone 33).

Directly reuses Milestone 32's `ExternalMagneticField`, `OrbitalMagneticMoment`,
`SpinMagneticMoment`, `ZeemanHamiltonianBuilder`, and `WeakFieldZeemanAnalyzer`
without duplicating magnetic interaction equations.

Scope note: Models non-relativistic orbital and spin magnetic interactions of
hydrogenic (n, l) subshells; relativistic fine structure and Lamb shift belong
to future milestones.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

from schrodinger.magnetic.constants import (
    MagneticConstants,
    MagneticUnitSystem,
    get_magnetic_constants
)
from schrodinger.magnetic.field import ExternalMagneticField
from schrodinger.magnetic.hamiltonian import ZeemanHamiltonianBuilder
from schrodinger.magnetic.moments import (
    OrbitalMagneticMoment,
    SpinMagneticMoment,
    TotalMagneticMoment
)
from schrodinger.magnetic.regimes import (
    WeakFieldZeemanAnalyzer,
    WeakFieldZeemanResult
)
from schrodinger.spin.hamiltonian import SpinEigenResult
from .energies import HydrogenEnergyEngine
from .foundation import HydrogenPhysicsConstants
from .quantum_numbers import HydrogenQuantumNumbers


@dataclass(frozen=True)
class HydrogenMagneticStateAnalysis:
    """Magnetic moments and Zeeman energy shifts for a hydrogenic state |n, l, m_l, m_s>."""
    qn: HydrogenQuantumNumbers
    field: ExternalMagneticField
    magnetic_constants: MagneticConstants
    unperturbed_energy: float
    orbital_mu_z: float
    spin_mu_z: float
    total_mu_z: float
    zeeman_shift_uncoupled: float
    shifted_energy: float
    subshell_zeeman_spectrum: SpinEigenResult
    energy_unit: str
    moment_unit: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.qn.state_label,
            "B_magnitude": self.field.magnitude,
            "B_unit": self.field.unit_label,
            "E_0": self.unperturbed_energy,
            "mu_Lz": self.orbital_mu_z,
            "mu_Sz": self.spin_mu_z,
            "mu_total_z": self.total_mu_z,
            "Delta_E_Zeeman": self.zeeman_shift_uncoupled,
            "E_shifted": self.shifted_energy,
            "energy_unit": self.energy_unit,
            "moment_unit": self.moment_unit
        }


class HydrogenMagneticBridge:
    """Connects hydrogenic (n, l, m_l, m_s) states to Milestone 32 magnetic/Zeeman engines."""

    @staticmethod
    def _matching_magnetic_constants(
        h_constants: HydrogenPhysicsConstants,
        g_s: Optional[float] = None
    ) -> MagneticConstants:
        m_unit: MagneticUnitSystem = "si" if h_constants.unit_system == "si" else "atomic"
        return get_magnetic_constants(unit_system=m_unit, g_s=g_s)

    @classmethod
    def analyze_state(
        cls,
        qn: HydrogenQuantumNumbers,
        h_constants: HydrogenPhysicsConstants,
        field: Union[ExternalMagneticField, float],
        g_s: Optional[float] = None
    ) -> HydrogenMagneticStateAnalysis:
        """
        Computes orbital/spin magnetic moments and exact combined Zeeman splitting of the
        (n, l) hydrogenic subshell in a uniform external magnetic field using Milestone 32.
        """
        mc = cls._matching_magnetic_constants(h_constants, g_s=g_s)
        b_obj = (
            field if isinstance(field, ExternalMagneticField)
            else ExternalMagneticField.along_z(float(field), unit_label=mc.field_unit_label)
        )
        e0 = HydrogenEnergyEngine(h_constants).energy(qn.n, unit="native")

        orb_mom = OrbitalMagneticMoment(l=qn.l, constants=mc)
        sp_mom = SpinMagneticMoment(s=qn.s, constants=mc)
        mu_lz = orb_mom.z_eigenvalue(qn.m_l)
        mu_sz = sp_mom.z_eigenvalue(qn.m_s)
        mu_tot_z = mu_lz + mu_sz

        # Exact Zeeman Hamiltonian in H_orbital (x) H_spin via Milestone 32
        ham = ZeemanHamiltonianBuilder.combined_zeeman(
            l=qn.l,
            s=qn.s,
            field=b_obj,
            constants=mc,
            unperturbed_energy=e0
        )
        subshell_res = ham.solve()

        # Expectation value of H_Z in the uncoupled |l, m_l> (x) |s, m_s> state
        tot_mom = TotalMagneticMoment(l=qn.l, s=qn.s, constants=mc)
        st_unc = tot_mom.combined.uncoupled_state(qn.m_l, qn.m_s)
        mu_vec = tot_mom.expectation_vector(st_unc)
        de_z = float(-sum(mu_vec[i] * b_obj.vector[i] for i in range(3)))

        return HydrogenMagneticStateAnalysis(
            qn=qn,
            field=b_obj,
            magnetic_constants=mc,
            unperturbed_energy=e0,
            orbital_mu_z=mu_lz,
            spin_mu_z=mu_sz,
            total_mu_z=mu_tot_z,
            zeeman_shift_uncoupled=de_z,
            shifted_energy=e0 + de_z,
            subshell_zeeman_spectrum=subshell_res,
            energy_unit=mc.energy_unit_label,
            moment_unit=mc.moment_unit_label
        )

    @classmethod
    def weak_field_subshell_zeeman(
        cls,
        n: int,
        l: int,
        h_constants: HydrogenPhysicsConstants,
        field: Union[ExternalMagneticField, float],
        spin_orbit_coupling: float,
        g_s: Optional[float] = None
    ) -> WeakFieldZeemanResult:
        """
        Delegates weak-field Landé g_J Zeeman analysis of hydrogenic subshell (n, l)
        to Milestone 32's `WeakFieldZeemanAnalyzer` for a user-provided spin-orbit scale xi.
        """
        HydrogenQuantumNumbers(n=n, l=l)
        mc = cls._matching_magnetic_constants(h_constants, g_s=g_s)
        e0 = HydrogenEnergyEngine(h_constants).energy(n, unit="native")
        return WeakFieldZeemanAnalyzer.analyze(
            l=l,
            s="1/2",
            field=field,
            spin_orbit_coupling=spin_orbit_coupling,
            unperturbed_energy=e0,
            constants=mc
        )
