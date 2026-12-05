"""
Orbital, Spin, and Total Magnetic Moment Operators (Milestone 32).

Wraps Milestone 31's `OrbitalAngularMomentumOperators`, `SpinOperators`, and
`CombinedAngularMomentumSystem` without duplicating matrix constructions.

Electron sign convention (negative charge -e):
  - Orbital:  mu_L = -g_l * (mu_B / hbar) * L   (g_l = 1 for an electron)
  - Spin:     mu_S = -g_s * (mu_B / hbar) * S   (g_s ~ 2.00231930436 CODATA, configurable)
  - Total:    mu   = mu_L (x) I_S + I_L (x) mu_S = -(mu_B / hbar) * (g_l L + g_s S)
"""

import math
from typing import Optional
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.spin.coupling import CombinedAngularMomentumSystem
from schrodinger.spin.operators import (
    AngularMomentumOperator,
    OrbitalAngularMomentumOperators,
    SpinOperators
)
from schrodinger.spin.states import QuantumNumberLike, QuantumSpinState, StateAnalyzer
from .constants import MagneticConstants, MagneticUnitSystem, get_magnetic_constants


class OrbitalMagneticMoment:
    """
    Orbital magnetic dipole moment operator mu_L = -g_l * (mu_B / hbar) * L
    for an electron in an orbital angular momentum manifold l >= 0.
    """

    def __init__(
        self,
        l: int,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_l: float = 1.0,
        use_sparse: Optional[bool] = None
    ):
        self.constants = constants if constants is not None else get_magnetic_constants(unit_system=unit_system, g_l=g_l)
        self.orbital_ops = OrbitalAngularMomentumOperators(
            l=l,
            hbar=self.constants.hbar,
            use_sparse=use_sparse
        )
        self.l = self.orbital_ops.l
        self.dimension = self.orbital_ops.dimension
        pref = -self.constants.g_l * (self.constants.bohr_magneton / self.constants.hbar)

        self.mu_x: AngularMomentumOperator = pref * self.orbital_ops.L_x
        self.mu_x.name = "mu_Lx"
        self.mu_y: AngularMomentumOperator = pref * self.orbital_ops.L_y
        self.mu_y.name = "mu_Ly"
        self.mu_z: AngularMomentumOperator = pref * self.orbital_ops.L_z
        self.mu_z.name = "mu_Lz"
        self.mu_squared: AngularMomentumOperator = (pref ** 2) * self.orbital_ops.L_squared
        self.mu_squared.name = "mu_L^2"

    @property
    def magnitude(self) -> float:
        """Exact quantum magnitude sqrt(<mu_L^2>) = g_l * mu_B * sqrt(l(l + 1))."""
        return self.constants.g_l * self.constants.bohr_magneton * math.sqrt(self.l * (self.l + 1))

    def z_eigenvalue(self, m_l: int) -> float:
        """Exact eigenvalue of mu_Lz on |l, m_l>: -g_l * mu_B * m_l."""
        self.orbital_ops.basis_state(m_l)  # validates -l <= m_l <= l
        return -self.constants.g_l * self.constants.bohr_magneton * float(m_l)

    def expectation_vector(self, state: QuantumSpinState) -> np.ndarray:
        """Returns 3D expectation vector (<mu_Lx>, <mu_Ly>, <mu_Lz>)."""
        if state.dimension != self.dimension:
            raise InvalidPhysicalParameterError(
                f"State dimension ({state.dimension}) != orbital manifold dimension ({self.dimension})."
            )
        return np.array([
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_x))),
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_y))),
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_z)))
        ], dtype=np.float64)

    def expectation_magnitude_rms(self, state: QuantumSpinState) -> float:
        """Returns sqrt(<mu_L^2>) in the given state."""
        val = float(np.real(StateAnalyzer.expectation_value(state, self.mu_squared)))
        return math.sqrt(max(0.0, val))


class SpinMagneticMoment:
    """
    Intrinsic spin magnetic dipole moment operator mu_S = -g_s * (mu_B / hbar) * S
    for a spin-s particle (default electron spin s = 1/2, CODATA g_s).
    """

    def __init__(
        self,
        s: QuantumNumberLike = "1/2",
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        use_sparse: Optional[bool] = None
    ):
        self.constants = constants if constants is not None else get_magnetic_constants(unit_system=unit_system, g_s=g_s)
        self.spin_ops = SpinOperators(
            s=s,
            hbar=self.constants.hbar,
            use_sparse=use_sparse
        )
        self.s = self.spin_ops.s
        self.dimension = self.spin_ops.dimension
        pref = -self.constants.g_s * (self.constants.bohr_magneton / self.constants.hbar)

        self.mu_x: AngularMomentumOperator = pref * self.spin_ops.S_x
        self.mu_x.name = "mu_Sx"
        self.mu_y: AngularMomentumOperator = pref * self.spin_ops.S_y
        self.mu_y.name = "mu_Sy"
        self.mu_z: AngularMomentumOperator = pref * self.spin_ops.S_z
        self.mu_z.name = "mu_Sz"
        self.mu_squared: AngularMomentumOperator = (pref ** 2) * self.spin_ops.S_squared
        self.mu_squared.name = "mu_S^2"

    @property
    def magnitude(self) -> float:
        """Exact quantum magnitude sqrt(<mu_S^2>) = g_s * mu_B * sqrt(s(s + 1))."""
        sf = float(self.s)
        return self.constants.g_s * self.constants.bohr_magneton * math.sqrt(sf * (sf + 1.0))

    def z_eigenvalue(self, m_s: QuantumNumberLike) -> float:
        """Exact eigenvalue of mu_Sz on |s, m_s>: -g_s * mu_B * m_s."""
        st = self.spin_ops.basis_state(m_s)
        return float(np.real(StateAnalyzer.expectation_value(st, self.mu_z)))

    def spin_up_z_moment(self) -> float:
        """Exact mu_Sz for spin-up |1/2, +1/2>: -0.5 * g_s * mu_B (antiparallel to +z)."""
        if self.dimension != 2:
            raise InvalidPhysicalParameterError("spin_up_z_moment() is defined for spin-1/2 (dim=2) systems.")
        return self.z_eigenvalue("1/2")

    def spin_down_z_moment(self) -> float:
        """Exact mu_Sz for spin-down |1/2, -1/2>: +0.5 * g_s * mu_B (parallel to +z)."""
        if self.dimension != 2:
            raise InvalidPhysicalParameterError("spin_down_z_moment() is defined for spin-1/2 (dim=2) systems.")
        return self.z_eigenvalue("-1/2")

    def expectation_vector(self, state: QuantumSpinState) -> np.ndarray:
        """Returns 3D expectation vector (<mu_Sx>, <mu_Sy>, <mu_Sz>)."""
        if state.dimension != self.dimension:
            raise InvalidPhysicalParameterError(
                f"State dimension ({state.dimension}) != spin manifold dimension ({self.dimension})."
            )
        return np.array([
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_x))),
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_y))),
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_z)))
        ], dtype=np.float64)

    def expectation_magnitude_rms(self, state: QuantumSpinState) -> float:
        val = float(np.real(StateAnalyzer.expectation_value(state, self.mu_squared)))
        return math.sqrt(max(0.0, val))


class TotalMagneticMoment:
    """
    Combined orbital + spin magnetic moment in H_total = H_orbital (x) H_spin:
        mu = mu_L (x) I_S + I_L (x) mu_S = -(mu_B / hbar) * (g_l * L + g_s * S).
    Reuses Milestone 31's `CombinedAngularMomentumSystem` directly.
    """

    def __init__(
        self,
        l: int,
        s: QuantumNumberLike = "1/2",
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        use_sparse: Optional[bool] = None
    ):
        self.constants = constants if constants is not None else get_magnetic_constants(
            unit_system=unit_system, g_s=g_s, g_l=g_l
        )
        self.combined = CombinedAngularMomentumSystem(
            l_or_j1=l,
            s_or_j2=s,
            hbar=self.constants.hbar,
            orbital_first=True,
            use_sparse=use_sparse
        )
        self.l = int(self.combined.j1)
        self.s = self.combined.j2
        self.dimension = self.combined.dimension

        pref_l = -self.constants.g_l * (self.constants.bohr_magneton / self.constants.hbar)
        pref_s = -self.constants.g_s * (self.constants.bohr_magneton / self.constants.hbar)

        self.mu_Lx = pref_l * self.combined.L_x
        self.mu_Ly = pref_l * self.combined.L_y
        self.mu_Lz = pref_l * self.combined.L_z

        self.mu_Sx = pref_s * self.combined.S_x
        self.mu_Sy = pref_s * self.combined.S_y
        self.mu_Sz = pref_s * self.combined.S_z

        self.mu_x = self.mu_Lx + self.mu_Sx
        self.mu_x.name = "mu_x"
        self.mu_y = self.mu_Ly + self.mu_Sy
        self.mu_y.name = "mu_y"
        self.mu_z = self.mu_Lz + self.mu_Sz
        self.mu_z.name = "mu_z"
        self.mu_squared = (self.mu_x @ self.mu_x) + (self.mu_y @ self.mu_y) + (self.mu_z @ self.mu_z)
        self.mu_squared.name = "mu^2"

    def expectation_vector(self, state: QuantumSpinState) -> np.ndarray:
        """Returns (<mu_x>, <mu_y>, <mu_z>) in the uncoupled basis representation."""
        if state.dimension != self.dimension:
            raise InvalidPhysicalParameterError(
                f"State dimension ({state.dimension}) != combined dimension ({self.dimension})."
            )
        return np.array([
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_x))),
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_y))),
            float(np.real(StateAnalyzer.expectation_value(state, self.mu_z)))
        ], dtype=np.float64)
