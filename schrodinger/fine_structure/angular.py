"""
Total Angular Momentum Framework (J = L + S) for Spin-1/2 Atomic Fine Structure.

Directly reuses Milestone 31's `CombinedAngularMomentumSystem`, `ClebschGordanEngine`,
and half-integer quantum number validators without duplicating any operator or
Clebsch-Gordan logic.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Literal, Optional, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.hydrogen.quantum_numbers import HydrogenQuantumNumbers, orbital_letter
from schrodinger.spin.coupling import ClebschGordanEngine, CombinedAngularMomentumSystem
from schrodinger.spin.operators import AngularMomentumOperator
from schrodinger.spin.states import (
    QuantumNumberLike,
    QuantumSpinState,
    format_half_integer,
    validate_magnetic_number
)


@dataclass(frozen=True)
class FineStructureQuantumNumbers:
    """
    Validated coupled fine-structure quantum numbers |n, l, s=1/2; j, m_j>.
    Enforces:
      - n >= 1, 0 <= l <= n - 1
      - j = 1/2 ONLY when l = 0
      - j in {l - 1/2, l + 1/2} when l >= 1
      - m_j in {-j, -j + 1, ..., +j}
    """
    n: int
    l: int
    j: Fraction
    m_j: Fraction
    s: Fraction = Fraction(1, 2)

    def __init__(
        self,
        n: int,
        l: int,
        j: QuantumNumberLike,
        m_j: Optional[QuantumNumberLike] = None
    ):
        # Validate (n, l) via Milestone 33
        HydrogenQuantumNumbers(n=n, l=l, m_l=0)
        ni, li = int(n), int(l)
        s_frac = Fraction(1, 2)

        allowed_j = ClebschGordanEngine.allowed_total_j(li, s_frac)
        mj_in = j if m_j is None else m_j
        j_frac, mj_frac = validate_magnetic_number(j, mj_in, j_name="j", m_name="m_j")
        if j_frac not in allowed_j:
            allowed_str = [format_half_integer(v) for v in allowed_j]
            raise InvalidPhysicalParameterError(
                f"Invalid total angular momentum j={format_half_integer(j_frac)} for l={li}, s=1/2. "
                f"Allowed values: {allowed_str}."
            )

        object.__setattr__(self, "n", ni)
        object.__setattr__(self, "l", li)
        object.__setattr__(self, "s", s_frac)
        object.__setattr__(self, "j", j_frac)
        object.__setattr__(self, "m_j", mj_frac)

    @property
    def subshell_letter(self) -> str:
        return orbital_letter(self.l)

    @property
    def spectroscopic_label(self) -> str:
        """Standard fine-structure notation, e.g. '1s_1/2', '2p_1/2', '2p_3/2', '3d_5/2'."""
        return f"{self.n}{self.subshell_letter}_{format_half_integer(self.j)}"

    @property
    def ket_label(self) -> str:
        return f"|{self.spectroscopic_label}, m_j={format_half_integer(self.m_j)}>"

    @property
    def j_degeneracy(self) -> int:
        """Magnetic multiplicity (2j + 1) of the (n, l, j) level."""
        return int(2 * self.j + 1)

    @property
    def l_dot_s_eigenvalue_hbar2(self) -> float:
        """Exact eigenvalue of (L . S) / hbar^2 = 0.5 * [j(j+1) - l(l+1) - 3/4]."""
        jf = float(self.j)
        lf = float(self.l)
        return 0.5 * (jf * (jf + 1.0) - lf * (lf + 1.0) - 0.75)

    def to_hydrogen_qn(self, m_l: int = 0, m_s: QuantumNumberLike = Fraction(1, 2)) -> HydrogenQuantumNumbers:
        return HydrogenQuantumNumbers(n=self.n, l=self.l, m_l=m_l, m_s=m_s)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "l": self.l,
            "s": "1/2",
            "j": format_half_integer(self.j),
            "m_j": format_half_integer(self.m_j),
            "label": self.spectroscopic_label,
            "ket": self.ket_label,
            "j_degeneracy": self.j_degeneracy,
            "L_dot_S_over_hbar2": self.l_dot_s_eigenvalue_hbar2
        }


class TotalAngularMomentumCoupling:
    """
    Spin-1/2 total angular momentum framework J = L + S for an orbital shell l.
    Wraps Milestone 31's `CombinedAngularMomentumSystem` directly so J_x, J_y, J_z,
    J^2, L.S, and Clebsch-Gordan basis transforms share one single implementation.
    """

    def __init__(self, l: int, hbar: float = 1.0, use_sparse: Optional[bool] = None):
        self.system = CombinedAngularMomentumSystem(
            l_or_j1=l,
            s_or_j2=Fraction(1, 2),
            hbar=hbar,
            orbital_first=True,
            use_sparse=use_sparse
        )
        self.l = int(self.system.j1)
        self.s = self.system.j2
        self.hbar = self.system.hbar
        self.dimension = self.system.dimension
        self.allowed_j = self.system.allowed_j

        # Expose J = L + S and L . S = 0.5 * (J^2 - L^2 - S^2)
        self.J_x = self.system.J_x
        self.J_y = self.system.J_y
        self.J_z = self.system.J_z
        self.J_squared = self.system.J_squared
        self.L_squared = self.system.L_squared
        self.S_squared = self.system.S_squared

        self.L_dot_S: AngularMomentumOperator = (
            (self.system.L_x @ self.system.S_x)
            + (self.system.L_y @ self.system.S_y)
            + (self.system.L_z @ self.system.S_z)
        )
        self.L_dot_S.name = "L.S"

    def verify_l_dot_s_identity(self) -> Tuple[bool, float]:
        """Verifies L.S == 0.5 * (J^2 - L^2 - S^2) across the full (2l+1)*2 Hilbert space."""
        rhs = 0.5 * (self.J_squared - self.L_squared - self.S_squared)
        diff = self.L_dot_S.to_dense() - rhs.to_dense()
        scale = max(self.hbar ** 2, 1e-30)
        err = float(np.max(np.abs(diff)) / scale)
        return err < 1e-12, err

    def uncoupled_state(self, m_l: int, m_s: QuantumNumberLike) -> QuantumSpinState:
        return self.system.uncoupled_state(m_l, m_s)

    def coupled_state(
        self,
        j: QuantumNumberLike,
        m_j: QuantumNumberLike,
        representation: Literal["uncoupled", "coupled"] = "uncoupled"
    ) -> QuantumSpinState:
        return self.system.coupled_state(j, m_j, representation=representation)

    def to_coupled_basis(self, state_uncoupled: QuantumSpinState) -> QuantumSpinState:
        return self.system.to_coupled_basis(state_uncoupled)

    def to_uncoupled_basis(self, state_coupled: QuantumSpinState) -> QuantumSpinState:
        return self.system.to_uncoupled_basis(state_coupled)

    def operator_in_coupled_basis(self, op_uncoupled: AngularMomentumOperator) -> AngularMomentumOperator:
        return self.system.operator_in_coupled_basis(op_uncoupled)
