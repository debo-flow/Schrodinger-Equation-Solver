"""
Pauli Matrices, General Spin-s Operators, Orbital Angular Momentum-l Operators
(integrated with Milestone 30 spherical harmonics), and Angular Momentum Algebra.

Ladder conventions (Condon-Shortley, descending m = +j, j-1, ..., -j):
  J_+ |j, m> = hbar * sqrt(j(j+1) - m(m+1)) |j, m+1>
  J_- |j, m> = hbar * sqrt(j(j+1) - m(m-1)) |j, m-1>
  J_x = (J_+ + J_-) / 2
  J_y = (J_+ - J_-) / (2i)
  J_z |j, m> = hbar * m |j, m>
  J^2 = J_x^2 + J_y^2 + J_z^2 = hbar^2 * j(j+1) * I
"""

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, Literal, Optional, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.radial.angular import AngularMomentumState, SphericalHarmonicEngine
from schrodinger.spectral.grid import resolve_hbar
from .states import (
    QuantumNumberLike,
    QuantumSpinState,
    allowed_magnetic_numbers,
    format_half_integer,
    validate_angular_momentum_number,
    validate_magnetic_number
)


class PauliMatrices:
    """Exact 2x2 Pauli matrices sigma_x, sigma_y, sigma_z and 2x2 identity."""

    @staticmethod
    def sigma_x() -> np.ndarray:
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)

    @staticmethod
    def sigma_y() -> np.ndarray:
        return np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)

    @staticmethod
    def sigma_z() -> np.ndarray:
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    @staticmethod
    def identity() -> np.ndarray:
        return np.eye(2, dtype=np.complex128)

    @classmethod
    def all(cls) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return cls.sigma_x(), cls.sigma_y(), cls.sigma_z()


class AngularMomentumOperator:
    """
    Reusable matrix-valued quantum operator supporting both dense NumPy arrays
    and sparse SciPy CSR matrices, algebraic operations, Hermitian conjugation,
    validation, and eigen-decomposition.
    """

    def __init__(
        self,
        matrix: Union[np.ndarray, sparse.spmatrix],
        name: str = "J",
        hbar: float = 1.0
    ):
        if sparse.issparse(matrix):
            mat: Union[np.ndarray, sparse.spmatrix] = matrix.tocsr().astype(np.complex128)
            shape = mat.shape
            if len(shape) != 2 or shape[0] != shape[1] or shape[0] < 1:
                raise InvalidPhysicalParameterError(f"Operator matrix must be square and non-empty. Got {shape}.")
            if mat.nnz > 0 and not np.all(np.isfinite(mat.data)):
                raise InvalidPhysicalParameterError(f"Operator '{name}' contains non-finite entries.")
        else:
            arr = np.asarray(matrix, dtype=np.complex128)
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
                raise InvalidPhysicalParameterError(f"Operator matrix must be square and non-empty. Got {arr.shape}.")
            if not np.all(np.isfinite(arr)):
                raise InvalidPhysicalParameterError(f"Operator '{name}' contains non-finite entries.")
            mat = arr
        self._matrix = mat
        self.name = str(name)
        self.hbar = float(hbar)

    @property
    def matrix(self) -> Union[np.ndarray, sparse.spmatrix]:
        return self._matrix

    @property
    def is_sparse(self) -> bool:
        return sparse.issparse(self._matrix)

    @property
    def dimension(self) -> int:
        return int(self._matrix.shape[0])

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.dimension, self.dimension)

    def to_dense(self) -> np.ndarray:
        if sparse.issparse(self._matrix):
            return self._matrix.toarray().astype(np.complex128)
        return np.asarray(self._matrix, dtype=np.complex128).copy()

    def to_sparse(self) -> sparse.csr_matrix:
        if sparse.issparse(self._matrix):
            return self._matrix.tocsr()
        return sparse.csr_matrix(self._matrix)

    def dagger(self) -> "AngularMomentumOperator":
        """Hermitian conjugate A^dagger."""
        if sparse.issparse(self._matrix):
            return AngularMomentumOperator(self._matrix.getH().tocsr(), name=f"{self.name}^dag", hbar=self.hbar)
        return AngularMomentumOperator(self._matrix.conj().T, name=f"{self.name}^dag", hbar=self.hbar)

    def hermiticity_error(self) -> float:
        """Relative Hermiticity error ||A - A^dagger||_max / max(||A||_max, 1)."""
        if sparse.issparse(self._matrix):
            diff = self._matrix - self._matrix.getH()
            err = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
            scale = float(np.max(np.abs(self._matrix.data))) if self._matrix.nnz > 0 else 1.0
            return err / max(scale, 1.0)
        err = float(np.max(np.abs(self._matrix - self._matrix.conj().T)))
        scale = max(float(np.max(np.abs(self._matrix))), 1.0)
        return err / scale

    def is_hermitian(self, tol: float = 1e-11) -> bool:
        return self.hermiticity_error() < tol

    def apply(self, state: QuantumSpinState) -> QuantumSpinState:
        """Applies A|psi> and returns an unnormalized QuantumSpinState (preserves zero/scaling)."""
        if state.dimension != self.dimension:
            raise InvalidPhysicalParameterError(
                f"Operator '{self.name}' (dim={self.dimension}) cannot act on state of dim={state.dimension}."
            )
        out = np.asarray(self._matrix @ state.vector, dtype=np.complex128).ravel()
        return QuantumSpinState(out, j=state.j, basis_labels=state.basis_labels, normalize=False)

    def _binary_check(self, other: "AngularMomentumOperator") -> None:
        if self.dimension != other.dimension:
            raise InvalidPhysicalParameterError(
                f"Operator dimension mismatch: '{self.name}' ({self.dimension}) vs '{other.name}' ({other.dimension})."
            )

    def __add__(self, other: "AngularMomentumOperator") -> "AngularMomentumOperator":
        self._binary_check(other)
        if self.is_sparse or other.is_sparse:
            return AngularMomentumOperator(self.to_sparse() + other.to_sparse(), name=f"({self.name}+{other.name})", hbar=self.hbar)
        return AngularMomentumOperator(self.to_dense() + other.to_dense(), name=f"({self.name}+{other.name})", hbar=self.hbar)

    def __sub__(self, other: "AngularMomentumOperator") -> "AngularMomentumOperator":
        self._binary_check(other)
        if self.is_sparse or other.is_sparse:
            return AngularMomentumOperator(self.to_sparse() - other.to_sparse(), name=f"({self.name}-{other.name})", hbar=self.hbar)
        return AngularMomentumOperator(self.to_dense() - other.to_dense(), name=f"({self.name}-{other.name})", hbar=self.hbar)

    def __matmul__(self, other: "AngularMomentumOperator") -> "AngularMomentumOperator":
        self._binary_check(other)
        if self.is_sparse or other.is_sparse:
            return AngularMomentumOperator(self.to_sparse() @ other.to_sparse(), name=f"({self.name}*{other.name})", hbar=self.hbar)
        return AngularMomentumOperator(self.to_dense() @ other.to_dense(), name=f"({self.name}*{other.name})", hbar=self.hbar)

    def __rmul__(self, scalar: complex) -> "AngularMomentumOperator":
        c = complex(scalar)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise InvalidPhysicalParameterError(f"Operator scalar factor must be finite. Got: {scalar}.")
        return AngularMomentumOperator(c * self._matrix, name=f"({scalar}*{self.name})", hbar=self.hbar)

    def __mul__(self, scalar: complex) -> "AngularMomentumOperator":
        return self.__rmul__(scalar)

    def eigensystem(self) -> Tuple[np.ndarray, np.ndarray]:
        """Computes eigenvalues and orthonormal eigenvectors (uses eigh when Hermitian)."""
        dense = self.to_dense()
        if self.is_hermitian():
            dense = 0.5 * (dense + dense.conj().T)
            return np.linalg.eigh(dense)
        return np.linalg.eig(dense)


def _build_general_j_operators(
    j_frac: Fraction,
    hbar: float,
    symbol: str,
    use_sparse: Optional[bool] = None
) -> Dict[str, AngularMomentumOperator]:
    """
    Constructs exact (2j+1)x(2j+1) angular momentum matrices via ladder relations:
      J_+ |j, m> = hbar * sqrt(j(j+1) - m(m+1)) |j, m+1>
      J_- = J_+^dagger
      J_x = (J_+ + J_-) / 2
      J_y = (J_+ - J_-) / (2i)
      J_z = diag(hbar * m)
      J^2 = J_x^2 + J_y^2 + J_z^2
    Uses sparse CSR matrices automatically when dim > 64 (or when `use_sparse=True`).
    """
    dim = int(2 * j_frac + 1)
    j_f = float(j_frac)
    m_vals = np.array([float(m) for m in allowed_magnetic_numbers(j_frac)], dtype=np.float64)
    sparse_mode = (dim > 64) if use_sparse is None else bool(use_sparse)

    # Superdiagonal entries of J_+: index (k-1, k) maps m_k -> m_{k-1} = m_k + 1
    if dim > 1:
        m_sub = m_vals[1:]
        super_diag = hbar * np.sqrt(np.maximum(0.0, j_f * (j_f + 1.0) - m_sub * (m_sub + 1.0)))
    else:
        super_diag = np.array([], dtype=np.float64)

    if sparse_mode:
        jp = sparse.diags([super_diag.astype(np.complex128)], [1], shape=(dim, dim), format="csr")
        jm = jp.getH().tocsr()
        jx = 0.5 * (jp + jm)
        jy = (-0.5j) * (jp - jm)
        jz = sparse.diags([(hbar * m_vals).astype(np.complex128)], [0], shape=(dim, dim), format="csr")
        j2 = (jx @ jx + jy @ jy + jz @ jz).tocsr()
    else:
        jp = np.diag(super_diag.astype(np.complex128), k=1)
        jm = jp.conj().T
        jx = 0.5 * (jp + jm)
        jy = (-0.5j) * (jp - jm)
        jz = np.diag((hbar * m_vals).astype(np.complex128))
        j2 = jx @ jx + jy @ jy + jz @ jz

    return {
        "x": AngularMomentumOperator(jx, name=f"{symbol}_x", hbar=hbar),
        "y": AngularMomentumOperator(jy, name=f"{symbol}_y", hbar=hbar),
        "z": AngularMomentumOperator(jz, name=f"{symbol}_z", hbar=hbar),
        "plus": AngularMomentumOperator(jp, name=f"{symbol}_+", hbar=hbar),
        "minus": AngularMomentumOperator(jm, name=f"{symbol}_-", hbar=hbar),
        "squared": AngularMomentumOperator(j2, name=f"{symbol}^2", hbar=hbar),
        "identity": AngularMomentumOperator(
            sparse.identity(dim, format="csr", dtype=np.complex128) if sparse_mode else np.eye(dim, dtype=np.complex128),
            name=f"I_{dim}",
            hbar=hbar
        )
    }


class SpinOperators:
    """General quantum spin-s operator suite (S_x, S_y, S_z, S^2, S_+, S_-) for any s = 0, 1/2, 1, 3/2, ..."""

    def __init__(
        self,
        s: QuantumNumberLike = Fraction(1, 2),
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        use_sparse: Optional[bool] = None
    ):
        self.s = validate_angular_momentum_number(s, name="s")
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        self.dimension = int(2 * self.s + 1)
        self.m_values = allowed_magnetic_numbers(self.s)
        ops = _build_general_j_operators(self.s, self.hbar, symbol="S", use_sparse=use_sparse)
        self.S_x = ops["x"]
        self.S_y = ops["y"]
        self.S_z = ops["z"]
        self.S_plus = ops["plus"]
        self.S_minus = ops["minus"]
        self.S_squared = ops["squared"]
        self.identity = ops["identity"]

    def directional(self, direction: Tuple[float, float, float]) -> AngularMomentumOperator:
        """Constructs S_n = n_x S_x + n_y S_y + n_z S_z for normalized 3D vector n."""
        vec = np.asarray(direction, dtype=np.float64)
        if vec.shape != (3,) or not np.all(np.isfinite(vec)):
            raise InvalidPhysicalParameterError("direction must be a finite 3-element vector (n_x, n_y, n_z).")
        nrm = float(np.linalg.norm(vec))
        if nrm <= 1e-15:
            raise InvalidPhysicalParameterError("Measurement direction vector cannot be the zero vector.")
        nx, ny, nz = vec / nrm
        op = nx * self.S_x + ny * self.S_y + nz * self.S_z
        op.name = f"S_n({nx:.3f},{ny:.3f},{nz:.3f})"
        return op

    def basis_state(self, m_s: QuantumNumberLike) -> QuantumSpinState:
        return QuantumSpinState.basis_state(self.s, m_s)

    def expectation_vector(self, state: QuantumSpinState) -> np.ndarray:
        """Returns 3D spin expectation vector (<S_x>, <S_y>, <S_z>)."""
        from .states import StateAnalyzer
        return np.array([
            float(np.real(StateAnalyzer.expectation_value(state, self.S_x))),
            float(np.real(StateAnalyzer.expectation_value(state, self.S_y))),
            float(np.real(StateAnalyzer.expectation_value(state, self.S_z)))
        ], dtype=np.float64)


class OrbitalAngularMomentumOperators:
    """
    Orbital angular momentum operator suite (L_x, L_y, L_z, L^2, L_+, L_-) for integer l >= 0.
    Integrates directly with Milestone 30's `AngularMomentumState` and `SphericalHarmonicEngine`
    (zero duplication of spherical harmonic evaluations).
    """

    def __init__(
        self,
        l: int,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        use_sparse: Optional[bool] = None
    ):
        self.l_fraction = validate_angular_momentum_number(l, name="l", require_integer=True)
        self.l = int(self.l_fraction)
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        # Validate consistency with Milestone 30 AngularMomentumState
        self.radial_angular_state = AngularMomentumState(l=self.l, m=0, hbar=self.hbar)
        self.dimension = 2 * self.l + 1
        self.m_values = tuple(range(self.l, -self.l - 1, -1))
        ops = _build_general_j_operators(self.l_fraction, self.hbar, symbol="L", use_sparse=use_sparse)
        self.L_x = ops["x"]
        self.L_y = ops["y"]
        self.L_z = ops["z"]
        self.L_plus = ops["plus"]
        self.L_minus = ops["minus"]
        self.L_squared = ops["squared"]
        self.identity = ops["identity"]

    def basis_state(self, m: int) -> QuantumSpinState:
        validate_magnetic_number(self.l, m, j_name="l", m_name="m")
        return QuantumSpinState.basis_state(self.l, int(m))

    def evaluate_angular_wavefunction(
        self,
        state: QuantumSpinState,
        theta: Union[float, np.ndarray],
        phi: Union[float, np.ndarray]
    ) -> np.ndarray:
        """
        Reconstructs psi(theta, phi) = sum_{m=-l}^{l} c_m Y_l^m(theta, phi)
        by reusing Milestone 30's `SphericalHarmonicEngine.evaluate`.
        """
        if state.dimension != self.dimension:
            raise InvalidPhysicalParameterError(
                f"Orbital state dimension ({state.dimension}) != 2l+1 ({self.dimension})."
            )
        tb, pb = np.broadcast_arrays(np.asarray(theta, dtype=np.float64), np.asarray(phi, dtype=np.float64))
        total = np.zeros(tb.shape, dtype=np.complex128)
        for idx, m_val in enumerate(self.m_values):
            amp = state.vector[idx]
            if abs(amp) > 1e-16:
                total += amp * SphericalHarmonicEngine.evaluate(self.l, m_val, tb, pb)
        return total


@dataclass(frozen=True)
class AlgebraValidationReport:
    """Audit of fundamental SU(2) angular momentum commutation relations and Hermiticity."""
    passed: bool
    comm_xy_error: float
    comm_yz_error: float
    comm_zx_error: float
    comm_j2_x_error: float
    comm_j2_y_error: float
    comm_j2_z_error: float
    hermiticity_errors: Dict[str, float]


class AngularMomentumAlgebra:
    """Operator algebra utilities: commutators, anticommutators, and SU(2) algebra verification."""

    @staticmethod
    def commutator(a: AngularMomentumOperator, b: AngularMomentumOperator) -> AngularMomentumOperator:
        """[A, B] = A B - B A."""
        out = (a @ b) - (b @ a)
        out.name = f"[{a.name}, {b.name}]"
        return out

    @staticmethod
    def anticommutator(a: AngularMomentumOperator, b: AngularMomentumOperator) -> AngularMomentumOperator:
        """{A, B} = A B + B A."""
        out = (a @ b) + (b @ a)
        out.name = f"{{{a.name}, {b.name}}}"
        return out

    @staticmethod
    def _max_diff(op1: AngularMomentumOperator, op2: AngularMomentumOperator) -> float:
        diff = op1 - op2
        if diff.is_sparse:
            return float(np.max(np.abs(diff.matrix.data))) if diff.matrix.nnz > 0 else 0.0  # type: ignore[union-attr]
        return float(np.max(np.abs(diff.to_dense())))

    @staticmethod
    def _max_norm(op: AngularMomentumOperator) -> float:
        if op.is_sparse:
            return float(np.max(np.abs(op.matrix.data))) if op.matrix.nnz > 0 else 0.0  # type: ignore[union-attr]
        return float(np.max(np.abs(op.to_dense())))

    @classmethod
    def validate_algebra(
        cls,
        jx: AngularMomentumOperator,
        jy: AngularMomentumOperator,
        jz: AngularMomentumOperator,
        j_squared: Optional[AngularMomentumOperator] = None,
        hbar: Optional[float] = None,
        tol: float = 1e-10
    ) -> AlgebraValidationReport:
        """
        Validates:
          [J_x, J_y] = i hbar J_z,  [J_y, J_z] = i hbar J_x,  [J_z, J_x] = i hbar J_y,
          [J^2, J_x] = [J^2, J_y] = [J^2, J_z] = 0,
          and Hermiticity of J_x, J_y, J_z, J^2.
        """
        hb = jx.hbar if hbar is None else float(hbar)
        j2 = j_squared if j_squared is not None else (jx @ jx + jy @ jy + jz @ jz)
        scale1 = max(hb ** 2, cls._max_norm(jz) * hb, 1.0)
        scale2 = max(hb ** 3, cls._max_norm(j2) * hb, 1.0)

        err_xy = cls._max_diff(cls.commutator(jx, jy), (1j * hb) * jz) / scale1
        err_yz = cls._max_diff(cls.commutator(jy, jz), (1j * hb) * jx) / scale1
        err_zx = cls._max_diff(cls.commutator(jz, jx), (1j * hb) * jy) / scale1

        err_j2x = cls._max_norm(cls.commutator(j2, jx)) / scale2
        err_j2y = cls._max_norm(cls.commutator(j2, jy)) / scale2
        err_j2z = cls._max_norm(cls.commutator(j2, jz)) / scale2

        herm = {
            jx.name: jx.hermiticity_error(),
            jy.name: jy.hermiticity_error(),
            jz.name: jz.hermiticity_error(),
            j2.name: j2.hermiticity_error()
        }
        passed = (
            max(err_xy, err_yz, err_zx, err_j2x, err_j2y, err_j2z) < tol
            and max(herm.values()) < tol
        )
        return AlgebraValidationReport(
            passed=passed,
            comm_xy_error=err_xy,
            comm_yz_error=err_yz,
            comm_zx_error=err_zx,
            comm_j2_x_error=err_j2x,
            comm_j2_y_error=err_j2y,
            comm_j2_z_error=err_j2z,
            hermiticity_errors=herm
        )
