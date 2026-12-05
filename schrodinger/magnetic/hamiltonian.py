"""
Zeeman Interaction Hamiltonians & Intermediate-Field Total Hamiltonians (Milestone 32).

Constructs validated Hermitian `SpinHamiltonian` instances (reusing Milestone 31):
  - Orbital-only Zeeman:  H_Z = -mu_L . B = +(g_l * mu_B / hbar) L . B
  - Spin-only Zeeman:     H_Z = -mu_S . B = +(g_s * mu_B / hbar) S . B
  - Combined L + S Zeeman:
        H_Z = -mu . B = +(mu_B / hbar) (g_l * L (x) I_S + g_s * I_L (x) S) . B
  - Intermediate-field total Hamiltonian within a fixed (L, S) term:
        H = H_0 + H_SO + H_Z,
        H_0  = E_0 * I,
        H_SO = (xi / hbar^2) * (L_x S_x + L_y S_y + L_z S_z).
"""

from dataclasses import dataclass
import math
from typing import Literal, Optional, Sequence
import numpy as np

from schrodinger.exceptions import HamiltonianConstructionError, InvalidPhysicalParameterError
from schrodinger.spin.coupling import CombinedAngularMomentumSystem
from schrodinger.spin.hamiltonian import SpinHamiltonian
from schrodinger.spin.operators import AngularMomentumOperator
from schrodinger.spin.states import QuantumNumberLike, allowed_magnetic_numbers, format_half_integer
from .constants import MagneticConstants, MagneticUnitSystem, get_magnetic_constants
from .field import ExternalMagneticField
from .moments import OrbitalMagneticMoment, SpinMagneticMoment, TotalMagneticMoment


ZeemanModelKind = Literal["orbital", "spin", "combined"]


@dataclass(frozen=True)
class ZeemanHamiltonianConfig:
    """Configuration for constructing Zeeman and intermediate-field Hamiltonians."""
    model: ZeemanModelKind = "combined"
    l: int = 1
    s: QuantumNumberLike = "1/2"
    unit_system: MagneticUnitSystem = "si"
    g_s: Optional[float] = None
    g_l: float = 1.0
    unperturbed_energy: float = 0.0
    spin_orbit_coupling: float = 0.0
    use_sparse: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.model not in ("orbital", "spin", "combined"):
            raise InvalidPhysicalParameterError(f"model must be 'orbital', 'spin', or 'combined'. Got: '{self.model}'.")
        if not math.isfinite(self.unperturbed_energy):
            raise InvalidPhysicalParameterError("unperturbed_energy must be finite.")
        if not math.isfinite(self.spin_orbit_coupling):
            raise InvalidPhysicalParameterError("spin_orbit_coupling must be finite.")


class ZeemanHamiltonianBuilder:
    """Factory constructing Hermitian Zeeman and H_0 + H_SO + H_Z Hamiltonians."""

    @staticmethod
    def _dot_neg_moment_field(
        mu_x: AngularMomentumOperator,
        mu_y: AngularMomentumOperator,
        mu_z: AngularMomentumOperator,
        field: ExternalMagneticField
    ) -> AngularMomentumOperator:
        """Evaluates H_Z = -(mu_x B_x + mu_y B_y + mu_z B_z)."""
        bx, by, bz = field.components
        op = (-bx) * mu_x + (-by) * mu_y + (-bz) * mu_z
        op.name = "H_Zeeman"
        return op

    @classmethod
    def orbital_zeeman(
        cls,
        l: int,
        field: ExternalMagneticField,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_l: float = 1.0,
        unperturbed_energy: float = 0.0,
        use_sparse: Optional[bool] = None
    ) -> SpinHamiltonian:
        """Constructs H = E_0 I + (g_l * mu_B / hbar) L . B in the (2l+1)-dim orbital space."""
        mom = OrbitalMagneticMoment(l=l, constants=constants, unit_system=unit_system, g_l=g_l, use_sparse=use_sparse)
        hz_op = cls._dot_neg_moment_field(mom.mu_x, mom.mu_y, mom.mu_z, field)
        if abs(unperturbed_energy) > 0.0:
            hz_op = hz_op + (float(unperturbed_energy) * mom.orbital_ops.identity)
        labels = tuple(f"|{mom.l}, {m}>" for m in mom.orbital_ops.m_values)
        return SpinHamiltonian(hz_op, name=f"H_Zeeman_orbital(l={mom.l})", basis_labels=labels, hbar=mom.constants.hbar)

    @classmethod
    def spin_zeeman(
        cls,
        s: QuantumNumberLike,
        field: ExternalMagneticField,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        unperturbed_energy: float = 0.0,
        use_sparse: Optional[bool] = None
    ) -> SpinHamiltonian:
        """Constructs H = E_0 I + (g_s * mu_B / hbar) S . B in the (2s+1)-dim spin space."""
        mom = SpinMagneticMoment(s=s, constants=constants, unit_system=unit_system, g_s=g_s, use_sparse=use_sparse)
        hz_op = cls._dot_neg_moment_field(mom.mu_x, mom.mu_y, mom.mu_z, field)
        if abs(unperturbed_energy) > 0.0:
            hz_op = hz_op + (float(unperturbed_energy) * mom.spin_ops.identity)
        s_str = format_half_integer(mom.s)
        labels = tuple(f"|{s_str}, {format_half_integer(m)}>" for m in allowed_magnetic_numbers(mom.s))
        return SpinHamiltonian(hz_op, name=f"H_Zeeman_spin(s={s_str})", basis_labels=labels, hbar=mom.constants.hbar)

    @classmethod
    def combined_zeeman(
        cls,
        l: int,
        s: QuantumNumberLike,
        field: ExternalMagneticField,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        unperturbed_energy: float = 0.0,
        use_sparse: Optional[bool] = None
    ) -> SpinHamiltonian:
        """Constructs H = E_0 I + (mu_B / hbar) (g_l L (x) I_S + g_s I_L (x) S) . B."""
        tot = TotalMagneticMoment(
            l=l, s=s, constants=constants, unit_system=unit_system, g_s=g_s, g_l=g_l, use_sparse=use_sparse
        )
        hz_op = cls._dot_neg_moment_field(tot.mu_x, tot.mu_y, tot.mu_z, field)
        if abs(unperturbed_energy) > 0.0:
            hz_op = hz_op + (float(unperturbed_energy) * tot.combined.identity)
        labels = tuple(lbl.format_ket() for lbl in tot.combined.uncoupled_labels)
        return SpinHamiltonian(
            hz_op,
            name=f"H_Zeeman_combined(l={tot.l},s={format_half_integer(tot.s)})",
            basis_labels=labels,
            hbar=tot.constants.hbar
        )

    @staticmethod
    def spin_orbit_operator(
        combined: CombinedAngularMomentumSystem,
        spin_orbit_coupling: float
    ) -> AngularMomentumOperator:
        """
        Constructs H_SO = (xi / hbar^2) * (L_x S_x + L_y S_y + L_z S_z) within a fixed (L, S) term.
        In the coupled basis |j, m_j>, eigenvalues are exact:
            E_SO(j) = (xi / 2) * [j(j + 1) - l(l + 1) - s(s + 1)].

        Limitation: Assumes a constant radial spin-orbit coupling matrix element xi = <n, l | xi(r) | n, l>
        within a single (n, l) shell and neglects off-diagonal mixing between different principal shells n.
        """
        xi = float(spin_orbit_coupling)
        if not math.isfinite(xi):
            raise HamiltonianConstructionError("spin_orbit_coupling xi must be finite.")
        l_dot_s = (combined.L_x @ combined.S_x) + (combined.L_y @ combined.S_y) + (combined.L_z @ combined.S_z)
        h_so = (xi / (combined.hbar ** 2)) * l_dot_s
        h_so.name = "H_SO"
        return h_so

    @classmethod
    def total_intermediate_hamiltonian(
        cls,
        l: int,
        s: QuantumNumberLike,
        field: ExternalMagneticField,
        spin_orbit_coupling: float,
        unperturbed_energy: float = 0.0,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        use_sparse: Optional[bool] = None
    ) -> SpinHamiltonian:
        """Constructs full intermediate-field Hamiltonian H = H_0 + H_SO + H_Z in the uncoupled basis."""
        tot = TotalMagneticMoment(
            l=l, s=s, constants=constants, unit_system=unit_system, g_s=g_s, g_l=g_l, use_sparse=use_sparse
        )
        hz_op = cls._dot_neg_moment_field(tot.mu_x, tot.mu_y, tot.mu_z, field)
        hso_op = cls.spin_orbit_operator(tot.combined, spin_orbit_coupling)
        total_op = hso_op + hz_op
        if abs(unperturbed_energy) > 0.0:
            total_op = total_op + (float(unperturbed_energy) * tot.combined.identity)
        labels = tuple(lbl.format_ket() for lbl in tot.combined.uncoupled_labels)
        return SpinHamiltonian(
            total_op,
            name=f"H_total_LS(l={tot.l},s={format_half_integer(tot.s)})",
            basis_labels=labels,
            hbar=tot.constants.hbar
        )

    @classmethod
    def from_config(
        cls,
        config: ZeemanHamiltonianConfig,
        field: ExternalMagneticField,
        constants: Optional[MagneticConstants] = None
    ) -> SpinHamiltonian:
        """Unified dispatcher building orbital, spin, combined, or intermediate-field Hamiltonians."""
        c = constants if constants is not None else get_magnetic_constants(
            unit_system=config.unit_system, g_s=config.g_s, g_l=config.g_l
        )
        if config.model == "orbital":
            return cls.orbital_zeeman(
                l=config.l, field=field, constants=c,
                unperturbed_energy=config.unperturbed_energy, use_sparse=config.use_sparse
            )
        if config.model == "spin":
            return cls.spin_zeeman(
                s=config.s, field=field, constants=c,
                unperturbed_energy=config.unperturbed_energy, use_sparse=config.use_sparse
            )
        if abs(config.spin_orbit_coupling) > 0.0:
            return cls.total_intermediate_hamiltonian(
                l=config.l, s=config.s, field=field,
                spin_orbit_coupling=config.spin_orbit_coupling,
                unperturbed_energy=config.unperturbed_energy,
                constants=c, use_sparse=config.use_sparse
            )
        return cls.combined_zeeman(
            l=config.l, s=config.s, field=field, constants=c,
            unperturbed_energy=config.unperturbed_energy, use_sparse=config.use_sparse
        )
