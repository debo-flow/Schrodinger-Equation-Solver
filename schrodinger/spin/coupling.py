"""
Clebsch-Gordan Coefficient Engine (SymPy-Backed) & Combined Orbital-Spin
Angular Momentum Systems (H_total = H_1 (x) H_2, J = J_1 + J_2).

Phase & Basis Conventions:
  - Phase convention: Standard Condon-Shortley convention (all Clebsch-Gordan
    coefficients <j1, m1; j2, m2 | j, m> are real, with <j1, j1; j2, j - j1 | j, j> > 0).
  - Uncoupled basis |j1, m1; j2, m2> = |j1, m1> (x) |j2, m2>:
      Row-major Kronecker ordering with descending m1 in [+j1, ..., -j1] (outer)
      and descending m2 in [+j2, ..., -j2] (inner).
  - Coupled basis |j, m_j>:
      Ordered by descending total j in [j1 + j2, j1 + j2 - 1, ..., |j1 - j2|],
      and within each j-multiplet by descending m_j in [+j, ..., -j].
  - Unitary transformation matrix C has columns equal to coupled basis vectors
    expressed in the uncoupled basis:
        C[uncoupled_idx, coupled_idx] = <j1, m1; j2, m2 | j, m_j>,
    satisfying C^T C = I, C^T J^2 C = diag(hbar^2 j(j+1)), C^T J_z C = diag(hbar m_j).
"""

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
from scipy import sparse
from sympy import Rational
from sympy.physics.quantum.cg import CG

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.spectral.grid import resolve_hbar
from .states import (
    QuantumNumberLike,
    QuantumSpinState,
    allowed_magnetic_numbers,
    format_half_integer,
    validate_angular_momentum_number,
    validate_magnetic_number
)
from .operators import (
    AngularMomentumOperator,
    OrbitalAngularMomentumOperators,
    SpinOperators
)


def _to_sympy_rational(frac: Fraction) -> Rational:
    return Rational(frac.numerator, frac.denominator)


@dataclass(frozen=True)
class UncoupledBasisLabel:
    """Label for a single uncoupled tensor-product basis state |j1, m1> (x) |j2, m2>."""
    j1: Fraction
    m1: Fraction
    j2: Fraction
    m2: Fraction

    def format_ket(self) -> str:
        return (
            f"|{format_half_integer(self.j1)}, {format_half_integer(self.m1)}> "
            f"(x) |{format_half_integer(self.j2)}, {format_half_integer(self.m2)}>"
        )


@dataclass(frozen=True)
class CoupledBasisLabel:
    """Label for a single coupled total angular momentum basis state |j, m_j>."""
    j: Fraction
    m_j: Fraction

    def format_ket(self) -> str:
        return f"|j={format_half_integer(self.j)}, m_j={format_half_integer(self.m_j)}>"


class ClebschGordanEngine:
    """
    Exact Condon-Shortley Clebsch-Gordan coefficient calculator <j1, m1; j2, m2 | j, m>
    backed by SymPy's `CG` engine with explicit selection-rule enforcement and
    unitarity / orthogonality validation.
    """

    @staticmethod
    def allowed_total_j(j1: QuantumNumberLike, j2: QuantumNumberLike) -> Tuple[Fraction, ...]:
        """Returns allowed total angular momentum values j from j1 + j2 down to |j1 - j2|."""
        f1 = validate_angular_momentum_number(j1, name="j1")
        f2 = validate_angular_momentum_number(j2, name="j2")
        j_max = f1 + f2
        j_min = abs(f1 - f2)
        n_vals = int(j_max - j_min) + 1
        return tuple(j_max - k for k in range(n_vals))

    @staticmethod
    def selection_rules_satisfied(
        j1: QuantumNumberLike,
        m1: QuantumNumberLike,
        j2: QuantumNumberLike,
        m2: QuantumNumberLike,
        j: QuantumNumberLike,
        m: QuantumNumberLike
    ) -> bool:
        """Checks triangle inequality |j1 - j2| <= j <= j1 + j2, integer parity, and m1 + m2 == m."""
        f1, fm1 = validate_magnetic_number(j1, m1, j_name="j1", m_name="m1")
        f2, fm2 = validate_magnetic_number(j2, m2, j_name="j2", m_name="m2")
        fj, fm = validate_magnetic_number(j, m, j_name="j", m_name="m")
        if fm1 + fm2 != fm:
            return False
        if fj < abs(f1 - f2) or fj > f1 + f2:
            return False
        if (f1 + f2 - fj).denominator != 1:
            return False
        return True

    @classmethod
    def coefficient_symbolic(
        cls,
        j1: QuantumNumberLike,
        m1: QuantumNumberLike,
        j2: QuantumNumberLike,
        m2: QuantumNumberLike,
        j: QuantumNumberLike,
        m: QuantumNumberLike
    ):
        """
        Returns the exact SymPy symbolic expression for <j1, m1; j2, m2 | j, m>.
        Validates all six quantum numbers and enforces selection rules explicitly.
        """
        f1, fm1 = validate_magnetic_number(j1, m1, j_name="j1", m_name="m1")
        f2, fm2 = validate_magnetic_number(j2, m2, j_name="j2", m_name="m2")
        fj, fm = validate_magnetic_number(j, m, j_name="j", m_name="m")

        if not cls.selection_rules_satisfied(f1, fm1, f2, fm2, fj, fm):
            return Rational(0)

        expr = CG(
            _to_sympy_rational(f1),
            _to_sympy_rational(fm1),
            _to_sympy_rational(f2),
            _to_sympy_rational(fm2),
            _to_sympy_rational(fj),
            _to_sympy_rational(fm)
        ).doit()
        return expr

    @classmethod
    def coefficient(
        cls,
        j1: QuantumNumberLike,
        m1: QuantumNumberLike,
        j2: QuantumNumberLike,
        m2: QuantumNumberLike,
        j: QuantumNumberLike,
        m: QuantumNumberLike
    ) -> float:
        """Returns real float64 Clebsch-Gordan coefficient <j1, m1; j2, m2 | j, m>."""
        expr = cls.coefficient_symbolic(j1, m1, j2, m2, j, m)
        val = complex(expr.evalf(30))
        if abs(val.imag) > 1e-13:
            raise InvalidPhysicalParameterError(
                f"Unexpected complex CG coefficient ({val}) under real Condon-Shortley convention."
            )
        return float(val.real)

    @classmethod
    def transformation_matrix(
        cls,
        j1: QuantumNumberLike,
        j2: QuantumNumberLike
    ) -> Tuple[np.ndarray, Tuple[UncoupledBasisLabel, ...], Tuple[CoupledBasisLabel, ...]]:
        """
        Constructs the full orthogonal transformation matrix C of shape (D, D) where
            D = (2*j1 + 1) * (2*j2 + 1),
            C[row(m1, m2), col(j, m_j)] = <j1, m1; j2, m2 | j, m_j>.
        """
        f1 = validate_angular_momentum_number(j1, name="j1")
        f2 = validate_angular_momentum_number(j2, name="j2")
        m1_list = allowed_magnetic_numbers(f1)
        m2_list = allowed_magnetic_numbers(f2)
        j_list = cls.allowed_total_j(f1, f2)

        uncoupled_labels = tuple(
            UncoupledBasisLabel(f1, m1, f2, m2)
            for m1 in m1_list
            for m2 in m2_list
        )
        coupled_labels = tuple(
            CoupledBasisLabel(j_val, m_j)
            for j_val in j_list
            for m_j in allowed_magnetic_numbers(j_val)
        )
        dim = len(uncoupled_labels)
        if len(coupled_labels) != dim:
            raise InvalidPhysicalParameterError("Internal dimension mismatch between coupled and uncoupled bases.")

        c_mat = np.zeros((dim, dim), dtype=np.float64)
        for col, c_lbl in enumerate(coupled_labels):
            for row, u_lbl in enumerate(uncoupled_labels):
                if u_lbl.m1 + u_lbl.m2 == c_lbl.m_j:
                    c_mat[row, col] = cls.coefficient(f1, u_lbl.m1, f2, u_lbl.m2, c_lbl.j, c_lbl.m_j)
        return c_mat, uncoupled_labels, coupled_labels

    @classmethod
    def validate_orthogonality(cls, j1: QuantumNumberLike, j2: QuantumNumberLike) -> Tuple[bool, float]:
        """Verifies C^T C = I and C C^T = I for all coupled/uncoupled states of (j1, j2)."""
        c_mat, _, _ = cls.transformation_matrix(j1, j2)
        eye = np.eye(c_mat.shape[0], dtype=np.float64)
        err1 = float(np.max(np.abs(c_mat.T @ c_mat - eye)))
        err2 = float(np.max(np.abs(c_mat @ c_mat.T - eye)))
        err = max(err1, err2)
        return err < 1e-12, err


class CombinedAngularMomentumSystem:
    """
    Combined angular momentum space H_total = H_1 (x) H_2 (typically H_orbital (x) H_spin)
    supporting both uncoupled |j1, m1> (x) |j2, m2> and coupled |j, m_j> representations.

    Operators in the uncoupled basis:
        J_alpha = J_{1, alpha} (x) I_2 + I_1 (x) J_{2, alpha},   alpha in {x, y, z},
        J^2 = J_x^2 + J_y^2 + J_z^2.
    """

    def __init__(
        self,
        l_or_j1: QuantumNumberLike,
        s_or_j2: QuantumNumberLike = Fraction(1, 2),
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        orbital_first: bool = True,
        use_sparse: Optional[bool] = None
    ):
        self.j1 = validate_angular_momentum_number(l_or_j1, name="l" if orbital_first else "j1", require_integer=orbital_first)
        self.j2 = validate_angular_momentum_number(s_or_j2, name="s" if orbital_first else "j2")
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        self.orbital_first = orbital_first

        self.dim1 = int(2 * self.j1 + 1)
        self.dim2 = int(2 * self.j2 + 1)
        self.dimension = self.dim1 * self.dim2
        sparse_mode = (self.dimension > 64) if use_sparse is None else bool(use_sparse)

        if orbital_first:
            self.ops1 = OrbitalAngularMomentumOperators(int(self.j1), unit_system=unit_system, hbar=self.hbar, use_sparse=sparse_mode)
            l1x, l1y, l1z, l1sq, i1 = self.ops1.L_x, self.ops1.L_y, self.ops1.L_z, self.ops1.L_squared, self.ops1.identity
        else:
            self.ops1 = SpinOperators(self.j1, unit_system=unit_system, hbar=self.hbar, use_sparse=sparse_mode)
            l1x, l1y, l1z, l1sq, i1 = self.ops1.S_x, self.ops1.S_y, self.ops1.S_z, self.ops1.S_squared, self.ops1.identity

        self.ops2 = SpinOperators(self.j2, unit_system=unit_system, hbar=self.hbar, use_sparse=sparse_mode)
        s2x, s2y, s2z, s2sq, i2 = self.ops2.S_x, self.ops2.S_y, self.ops2.S_z, self.ops2.S_squared, self.ops2.identity

        def _kron(a: AngularMomentumOperator, b: AngularMomentumOperator, name: str) -> AngularMomentumOperator:
            if sparse_mode:
                mat = sparse.kron(a.to_sparse(), b.to_sparse(), format="csr")
            else:
                mat = np.kron(a.to_dense(), b.to_dense())
            return AngularMomentumOperator(mat, name=name, hbar=self.hbar)

        # Embedded subsystem operators in H_1 (x) H_2
        self.L_x = _kron(l1x, i2, "L_x(x)I")
        self.L_y = _kron(l1y, i2, "L_y(x)I")
        self.L_z = _kron(l1z, i2, "L_z(x)I")
        self.L_squared = _kron(l1sq, i2, "L^2(x)I")

        self.S_x = _kron(i1, s2x, "I(x)S_x")
        self.S_y = _kron(i1, s2y, "I(x)S_y")
        self.S_z = _kron(i1, s2z, "I(x)S_z")
        self.S_squared = _kron(i1, s2sq, "I(x)S^2")

        # Total angular momentum J = L + S
        self.J_x = self.L_x + self.S_x
        self.J_x.name = "J_x"
        self.J_y = self.L_y + self.S_y
        self.J_y.name = "J_y"
        self.J_z = self.L_z + self.S_z
        self.J_z.name = "J_z"
        self.J_plus = self.J_x + (1j * self.J_y)
        self.J_plus.name = "J_+"
        self.J_minus = self.J_x - (1j * self.J_y)
        self.J_minus.name = "J_-"
        self.J_squared = (self.J_x @ self.J_x) + (self.J_y @ self.J_y) + (self.J_z @ self.J_z)
        self.J_squared.name = "J^2"
        self.identity = _kron(i1, i2, f"I_{self.dimension}")

        # Coupled/Uncoupled basis labels & exact Clebsch-Gordan matrix C
        self.allowed_j = ClebschGordanEngine.allowed_total_j(self.j1, self.j2)
        self._cg_matrix, self.uncoupled_labels, self.coupled_labels = ClebschGordanEngine.transformation_matrix(
            self.j1, self.j2
        )
        self._uncoupled_str_labels = tuple(lbl.format_ket() for lbl in self.uncoupled_labels)
        self._coupled_str_labels = tuple(lbl.format_ket() for lbl in self.coupled_labels)

    @property
    def cg_matrix(self) -> np.ndarray:
        """
        Orthogonal Clebsch-Gordan matrix C where columns are coupled basis states |j, m_j>
        expressed in the uncoupled basis |j1, m1> (x) |j2, m2>.
        """
        return self._cg_matrix.copy()

    def uncoupled_state(self, m1: QuantumNumberLike, m2: QuantumNumberLike) -> QuantumSpinState:
        """Returns exact uncoupled tensor-product basis state |j1, m1> (x) |j2, m2>."""
        _, fm1 = validate_magnetic_number(self.j1, m1, j_name="j1", m_name="m1")
        _, fm2 = validate_magnetic_number(self.j2, m2, j_name="j2", m_name="m2")
        idx1 = int(self.j1 - fm1)
        idx2 = int(self.j2 - fm2)
        vec = np.zeros(self.dimension, dtype=np.complex128)
        vec[idx1 * self.dim2 + idx2] = 1.0 + 0.0j
        return QuantumSpinState(vec, basis_labels=self._uncoupled_str_labels, normalize=False)

    def coupled_state(
        self,
        j: QuantumNumberLike,
        m_j: QuantumNumberLike,
        representation: Literal["uncoupled", "coupled"] = "uncoupled"
    ) -> QuantumSpinState:
        """
        Returns the total angular momentum eigenstate |j, m_j>.
          - representation='uncoupled': returns the expansion sum C |j1, m1> (x) |j2, m2>
            (acts directly with J_x, J_y, J_z, J^2 in the uncoupled Hilbert space).
          - representation='coupled': returns the unit basis vector e_k in the |j, m_j> basis.
        """
        fj, fm = validate_magnetic_number(j, m_j, j_name="j", m_name="m_j")
        if fj not in self.allowed_j:
            raise InvalidPhysicalParameterError(
                f"Total angular momentum j={fj} is not allowed for j1={self.j1}, j2={self.j2}. "
                f"Allowed values: {[format_half_integer(v) for v in self.allowed_j]}."
            )
        col = self.coupled_labels.index(CoupledBasisLabel(fj, fm))
        if representation == "coupled":
            vec = np.zeros(self.dimension, dtype=np.complex128)
            vec[col] = 1.0 + 0.0j
            return QuantumSpinState(vec, basis_labels=self._coupled_str_labels, normalize=False)
        return QuantumSpinState(
            self._cg_matrix[:, col].astype(np.complex128),
            basis_labels=self._uncoupled_str_labels,
            normalize=False
        )

    def to_coupled_basis(self, state_uncoupled: QuantumSpinState) -> QuantumSpinState:
        """Transforms a state from uncoupled |j1,m1>(x)|j2,m2> coordinates to coupled |j,m_j> coordinates: C^T |psi>."""
        return state_uncoupled.transform_basis(
            self._cg_matrix.T.astype(np.complex128),
            new_basis_labels=self._coupled_str_labels,
            validate_unitary=False
        )

    def to_uncoupled_basis(self, state_coupled: QuantumSpinState) -> QuantumSpinState:
        """Transforms a state from coupled |j,m_j> coordinates back to uncoupled |j1,m1>(x)|j2,m2> coordinates: C |psi>."""
        return state_coupled.transform_basis(
            self._cg_matrix.astype(np.complex128),
            new_basis_labels=self._uncoupled_str_labels,
            validate_unitary=False
        )

    def operator_in_coupled_basis(self, operator_uncoupled: AngularMomentumOperator) -> AngularMomentumOperator:
        """Applies unitary similarity transform C^T A C to express an operator in the coupled |j, m_j> basis."""
        if operator_uncoupled.dimension != self.dimension:
            raise InvalidPhysicalParameterError(
                f"Operator dimension ({operator_uncoupled.dimension}) != combined system dimension ({self.dimension})."
            )
        a_dense = operator_uncoupled.to_dense()
        c = self._cg_matrix.astype(np.complex128)
        transformed = c.T @ a_dense @ c
        return AngularMomentumOperator(transformed, name=f"({operator_uncoupled.name})_coupled", hbar=self.hbar)
