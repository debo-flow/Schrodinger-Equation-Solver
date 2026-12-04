"""
Quantum Spin Foundation, Exact Half-Integer Validation, Spin State Vectors,
and Reusable Quantum State Analysis System (Milestone 31).

Basis ordering convention:
  For angular momentum j in {0, 1/2, 1, 3/2, ...}, basis index k in {0, ..., 2j}
  corresponds to magnetic quantum number m = j - k (descending from +j to -j).
"""

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import (
    InvalidPhysicalParameterError,
    NormalizationError
)


QuantumNumberLike = Union[int, float, Fraction, str]
MatrixLike = Union[np.ndarray, sparse.spmatrix]


def _parse_half_integer(value: QuantumNumberLike, name: str) -> Fraction:
    """Parses and validates an exact integer or half-integer (2*value in Z)."""
    if isinstance(value, bool):
        raise InvalidPhysicalParameterError(f"{name} cannot be a boolean. Received: {value!r}.")
    if isinstance(value, Fraction):
        frac = value
    elif isinstance(value, (int, np.integer)):
        frac = Fraction(int(value), 1)
    elif isinstance(value, str):
        try:
            frac = Fraction(value.strip())
        except ValueError as exc:
            raise InvalidPhysicalParameterError(f"Could not parse {name}='{value}' as an integer or half-integer.") from exc
    elif isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise InvalidPhysicalParameterError(f"{name} must be finite. Received: {value}.")
        two_val = round(2.0 * fval)
        if abs(2.0 * fval - two_val) > 1e-12:
            raise InvalidPhysicalParameterError(
                f"{name} must be an integer or half-integer (0, 1/2, 1, 3/2, ...). Received: {value}."
            )
        frac = Fraction(two_val, 2)
    else:
        raise InvalidPhysicalParameterError(f"Unsupported type for {name}: {type(value)}.")

    if frac.denominator not in (1, 2):
        raise InvalidPhysicalParameterError(
            f"{name} must be an integer or half-integer (denominator 1 or 2). Received: {frac}."
        )
    return frac


def validate_angular_momentum_number(
    j: QuantumNumberLike,
    name: str = "s",
    require_integer: bool = False
) -> Fraction:
    """Validates spin or total angular momentum quantum number j >= 0 (2j in Z_{>=0})."""
    frac = _parse_half_integer(j, name)
    if frac < 0:
        raise InvalidPhysicalParameterError(f"{name} must be >= 0. Received: {frac}.")
    if require_integer and frac.denominator != 1:
        raise InvalidPhysicalParameterError(
            f"{name} must be a non-negative integer (0, 1, 2, ...). Received: {frac}."
        )
    return frac


def validate_magnetic_number(
    j: QuantumNumberLike,
    m: QuantumNumberLike,
    j_name: str = "s",
    m_name: str = "m_s"
) -> Tuple[Fraction, Fraction]:
    """Validates that m in {-j, -j + 1, ..., j - 1, j} with matching half-integer parity."""
    j_frac = validate_angular_momentum_number(j, name=j_name)
    m_frac = _parse_half_integer(m, name=m_name)
    if m_frac < -j_frac or m_frac > j_frac:
        raise InvalidPhysicalParameterError(
            f"Magnetic quantum number {m_name}={m_frac} violates -{j_name} <= {m_name} <= {j_name} "
            f"for {j_name}={j_frac}."
        )
    diff = j_frac - m_frac
    if diff.denominator != 1:
        raise InvalidPhysicalParameterError(
            f"Magnetic quantum number {m_name}={m_frac} is incompatible with {j_name}={j_frac} "
            f"({j_name} - {m_name} must be an integer)."
        )
    return j_frac, m_frac


def allowed_magnetic_numbers(j: QuantumNumberLike) -> Tuple[Fraction, ...]:
    """Returns allowed magnetic quantum numbers m in descending order: (+j, j-1, ..., -j)."""
    j_frac = validate_angular_momentum_number(j, name="j")
    dim = int(2 * j_frac + 1)
    return tuple(j_frac - k for k in range(dim))


def format_half_integer(val: Fraction) -> str:
    """Formats a validated Fraction cleanly as '1/2', '-3/2', or '1'."""
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


@dataclass(frozen=True)
class SpinQuantumNumber:
    """Validated quantum spin specification (s, m_s) with Hilbert space metadata."""
    s: Fraction
    m_s: Fraction

    def __init__(self, s: QuantumNumberLike, m_s: Optional[QuantumNumberLike] = None):
        s_frac = validate_angular_momentum_number(s, name="s")
        m_frac = s_frac if m_s is None else validate_magnetic_number(s_frac, m_s, j_name="s", m_name="m_s")[1]
        object.__setattr__(self, "s", s_frac)
        object.__setattr__(self, "m_s", m_frac)

    @property
    def dimension(self) -> int:
        """Hilbert space dimension dim(H) = 2s + 1."""
        return int(2 * self.s + 1)

    @property
    def basis_index(self) -> int:
        """Index in the standard descending-m_s basis (0 -> +s, 2s -> -s)."""
        return int(self.s - self.m_s)

    @property
    def is_half_integer(self) -> bool:
        return self.s.denominator == 2

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "s": format_half_integer(self.s),
            "m_s": format_half_integer(self.m_s),
            "s_float": float(self.s),
            "m_s_float": float(self.m_s),
            "dimension": self.dimension,
            "basis_index": self.basis_index,
            "statistics": "fermionic" if self.is_half_integer else "bosonic"
        }


class QuantumSpinState:
    """
    Complex-valued state vector |psi> in a finite-dimensional angular momentum
    or tensor-product Hilbert space.
    """

    def __init__(
        self,
        amplitudes: Sequence[complex],
        j: Optional[QuantumNumberLike] = None,
        basis_labels: Optional[Sequence[str]] = None,
        normalize: bool = True
    ):
        vec = np.asarray(amplitudes, dtype=np.complex128)
        if vec.ndim != 1 or vec.size < 1:
            raise InvalidPhysicalParameterError("State amplitudes must be a non-empty 1D complex vector.")
        if not np.all(np.isfinite(vec)):
            raise InvalidPhysicalParameterError("State amplitudes contain NaN or Inf.")

        j_frac: Optional[Fraction] = None
        if j is not None:
            j_frac = validate_angular_momentum_number(j, name="j")
            expected_dim = int(2 * j_frac + 1)
            if vec.size != expected_dim:
                raise InvalidPhysicalParameterError(
                    f"State dimension {vec.size} does not match dim(H) = 2j + 1 = {expected_dim} for j={j_frac}."
                )

        if basis_labels is not None:
            labels = tuple(str(lbl) for lbl in basis_labels)
            if len(labels) != vec.size:
                raise InvalidPhysicalParameterError(
                    f"basis_labels length ({len(labels)}) != state dimension ({vec.size})."
                )
        elif j_frac is not None:
            j_str = format_half_integer(j_frac)
            labels = tuple(f"|{j_str}, {format_half_integer(m)}>" for m in allowed_magnetic_numbers(j_frac))
        else:
            labels = tuple(f"|e_{k}>" for k in range(vec.size))

        nrm = float(np.linalg.norm(vec))
        if normalize:
            if nrm <= 1e-15:
                raise NormalizationError("Cannot normalize a zero-norm quantum state.")
            vec = vec / nrm

        vec.setflags(write=False)
        self._vector = vec
        self._j = j_frac
        self._basis_labels = labels

    @property
    def vector(self) -> np.ndarray:
        """Read-only complex128 state vector."""
        return self._vector

    @property
    def dimension(self) -> int:
        return int(self._vector.size)

    @property
    def j(self) -> Optional[Fraction]:
        return self._j

    @property
    def basis_labels(self) -> Tuple[str, ...]:
        return self._basis_labels

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self._vector))

    @property
    def is_normalized(self) -> bool:
        return abs(self.norm - 1.0) < 1e-10

    def normalized(self) -> "QuantumSpinState":
        return QuantumSpinState(self._vector, j=self._j, basis_labels=self._basis_labels, normalize=True)

    def inner_product(self, other: "QuantumSpinState") -> complex:
        """Dirac bracket <self | other> = sum_k conj(self_k) * other_k."""
        if self.dimension != other.dimension:
            raise InvalidPhysicalParameterError(
                f"Cannot take inner product of states with dimensions {self.dimension} and {other.dimension}."
            )
        return complex(np.vdot(self._vector, other._vector))

    def overlap_probability(self, other: "QuantumSpinState") -> float:
        """Transition probability |<self | other>|^2."""
        ov = self.inner_product(other)
        return float(abs(ov) ** 2)

    def is_orthogonal_to(self, other: "QuantumSpinState", tol: float = 1e-10) -> bool:
        return abs(self.inner_product(other)) < tol

    def basis_probabilities(self) -> Dict[str, float]:
        """Born-rule probability |c_k|^2 for each computational basis state."""
        nrm_sq = max(float(np.vdot(self._vector, self._vector).real), 1e-30)
        probs = (np.abs(self._vector) ** 2) / nrm_sq
        return {lbl: float(p) for lbl, p in zip(self._basis_labels, probs)}

    def basis_decomposition(self) -> Dict[str, complex]:
        """Mapping from basis state label to complex amplitude c_k."""
        return {lbl: complex(amp) for lbl, amp in zip(self._basis_labels, self._vector)}

    def transform_basis(
        self,
        unitary_matrix: np.ndarray,
        new_basis_labels: Optional[Sequence[str]] = None,
        validate_unitary: bool = True
    ) -> "QuantumSpinState":
        """
        Applies a unitary basis transformation |psi'> = U |psi>.
        To transform from old basis to new basis whose columns in old coordinates are V,
        pass U = V^dagger.
        """
        u_mat = np.asarray(unitary_matrix, dtype=np.complex128)
        if u_mat.shape != (self.dimension, self.dimension):
            raise InvalidPhysicalParameterError(
                f"Transformation matrix shape {u_mat.shape} != ({self.dimension}, {self.dimension})."
            )
        if validate_unitary:
            err = float(np.max(np.abs(u_mat.conj().T @ u_mat - np.eye(self.dimension))))
            if err > 1e-9:
                raise InvalidPhysicalParameterError(
                    f"Basis transformation matrix is not unitary (||U^H U - I||_max = {err:.2e})."
                )
        new_vec = u_mat @ self._vector
        return QuantumSpinState(
            new_vec,
            j=None if new_basis_labels is not None else self._j,
            basis_labels=new_basis_labels if new_basis_labels is not None else self._basis_labels,
            normalize=False
        )

    def tensor(self, other: "QuantumSpinState") -> "QuantumSpinState":
        """Constructs tensor product state |self> (x) |other> in row-major Kronecker ordering."""
        prod = np.kron(self._vector, other._vector)
        labels = tuple(f"{a} (x) {b}" for a in self._basis_labels for b in other._basis_labels)
        return QuantumSpinState(prod, j=None, basis_labels=labels, normalize=False)

    def bloch_vector(self) -> np.ndarray:
        """
        For a spin-1/2 (2D) state, returns the 3D Bloch vector r = (<sigma_x>, <sigma_y>, <sigma_z>).
        """
        if self.dimension != 2:
            raise InvalidPhysicalParameterError(
                f"Bloch vector is defined for 2-level (spin-1/2) states only (dim={self.dimension})."
            )
        psi = self._vector / self.norm
        a, b = psi[0], psi[1]
        rx = 2.0 * float(np.real(np.conj(a) * b))
        ry = 2.0 * float(np.imag(np.conj(a) * b))
        rz = float(abs(a) ** 2 - abs(b) ** 2)
        return np.array([rx, ry, rz], dtype=np.float64)

    @classmethod
    def basis_state(cls, j: QuantumNumberLike, m: QuantumNumberLike) -> "QuantumSpinState":
        """Constructs the exact eigenstate |j, m> of J^2 and J_z."""
        j_frac, m_frac = validate_magnetic_number(j, m, j_name="j", m_name="m")
        dim = int(2 * j_frac + 1)
        idx = int(j_frac - m_frac)
        vec = np.zeros(dim, dtype=np.complex128)
        vec[idx] = 1.0 + 0.0j
        return cls(vec, j=j_frac, normalize=False)

    @classmethod
    def spin_up(cls) -> "QuantumSpinState":
        """Spin-1/2 |+z> eigenstate |1/2, +1/2> = [1, 0]^T."""
        return cls.basis_state(Fraction(1, 2), Fraction(1, 2))

    @classmethod
    def spin_down(cls) -> "QuantumSpinState":
        """Spin-1/2 |-z> eigenstate |1/2, -1/2> = [0, 1]^T."""
        return cls.basis_state(Fraction(1, 2), Fraction(-1, 2))

    @classmethod
    def from_bloch_angles(cls, theta: float, phi: float) -> "QuantumSpinState":
        """
        Constructs spin-1/2 state |theta, phi> = cos(theta/2)|up> + exp(i*phi)*sin(theta/2)|down>,
        which is the +hbar/2 eigenstate along n = (sin theta cos phi, sin theta sin phi, cos theta).
        """
        if not (math.isfinite(theta) and math.isfinite(phi)):
            raise InvalidPhysicalParameterError("Bloch angles theta and phi must be finite.")
        a = math.cos(0.5 * theta)
        b = complex(math.cos(phi), math.sin(phi)) * math.sin(0.5 * theta)
        return cls([a, b], j=Fraction(1, 2), normalize=True)

    @classmethod
    def superposition(
        cls,
        j: QuantumNumberLike,
        coefficients: Dict[QuantumNumberLike, complex],
        normalize: bool = True
    ) -> "QuantumSpinState":
        """Constructs sum_m c_m |j, m> from a dictionary mapping m -> complex amplitude."""
        j_frac = validate_angular_momentum_number(j, name="j")
        if not coefficients:
            raise InvalidPhysicalParameterError("superposition coefficients dictionary cannot be empty.")
        dim = int(2 * j_frac + 1)
        vec = np.zeros(dim, dtype=np.complex128)
        for m_key, amp in coefficients.items():
            _, m_frac = validate_magnetic_number(j_frac, m_key, j_name="j", m_name="m")
            vec[int(j_frac - m_frac)] += complex(amp)
        return cls(vec, j=j_frac, normalize=normalize)


def _as_matrix(op: Any) -> MatrixLike:
    """Extracts the underlying NumPy/SciPy matrix from an operator object or raw array."""
    if hasattr(op, "matrix"):
        return op.matrix
    return op


def _matvec(op: Any, vec: np.ndarray) -> np.ndarray:
    mat = _as_matrix(op)
    if sparse.issparse(mat):
        return np.asarray(mat @ vec, dtype=np.complex128).ravel()
    return np.asarray(np.asarray(mat, dtype=np.complex128) @ vec, dtype=np.complex128).ravel()


@dataclass(frozen=True)
class StateAnalysisReport:
    """Summary of observable statistics and eigenstate verification for <psi|A|psi>."""
    operator_name: str
    norm: float
    expectation_value: complex
    variance: float
    standard_deviation: float
    is_eigenstate: bool
    eigenstate_residual: float
    measurement_outcomes: Tuple[Tuple[float, float], ...]  # (eigenvalue, probability)


class StateAnalyzer:
    """Reusable quantum state analysis: expectation, variance, eigenstate check, and Born probabilities."""

    @staticmethod
    def expectation_value(state: QuantumSpinState, operator: Any) -> complex:
        """Computes <psi|A|psi> / <psi|psi> with exact complex inner product."""
        psi = state.vector
        nrm_sq = float(np.real(np.vdot(psi, psi)))
        if nrm_sq <= 1e-30:
            raise NormalizationError("Cannot evaluate expectation value on a zero-norm state.")
        a_psi = _matvec(operator, psi)
        if a_psi.shape != psi.shape:
            raise InvalidPhysicalParameterError(
                f"Operator output shape {a_psi.shape} incompatible with state shape {psi.shape}."
            )
        val = complex(np.vdot(psi, a_psi)) / nrm_sq
        return float(val.real) + 0.0j if abs(val.imag) < 1e-13 * max(abs(val.real), 1.0) else val

    @staticmethod
    def variance(state: QuantumSpinState, operator: Any) -> float:
        """Computes Delta A^2 = <A^2> - <A>^2 >= 0 for a Hermitian observable A."""
        psi = state.vector / state.norm
        a_psi = _matvec(operator, psi)
        mean_a = complex(np.vdot(psi, a_psi))
        # Use ||(A - <A>I)|psi>||^2 for superior numerical stability against catastrophic cancellation
        shifted = a_psi - mean_a * psi
        var = float(np.real(np.vdot(shifted, shifted)))
        return max(0.0, var)

    @staticmethod
    def standard_deviation(state: QuantumSpinState, operator: Any) -> float:
        return math.sqrt(StateAnalyzer.variance(state, operator))

    @staticmethod
    def verify_eigenstate(
        state: QuantumSpinState,
        operator: Any,
        expected_eigenvalue: Optional[complex] = None,
        tolerance: float = 1e-9
    ) -> Tuple[bool, complex, float]:
        """
        Verifies whether A|psi> = lambda|psi>.
        Returns (is_eigenstate, estimated_eigenvalue, residual_norm).
        """
        psi = state.vector / state.norm
        a_psi = _matvec(operator, psi)
        lam = complex(np.vdot(psi, a_psi)) if expected_eigenvalue is None else complex(expected_eigenvalue)
        res = float(np.linalg.norm(a_psi - lam * psi))
        scale = max(abs(lam), 1.0)
        return (res / scale) < tolerance, lam, res

    @staticmethod
    def measurement_probabilities(
        state: QuantumSpinState,
        hermitian_operator: Any,
        degeneracy_tol: float = 1e-9
    ) -> List[Tuple[float, float, np.ndarray]]:
        """
        Computes exact Born-rule projective measurement outcomes for a Hermitian observable.
        Correctly sums probabilities across degenerate eigenspaces!
        Returns list of (eigenvalue, probability, projected_normalized_post_state_or_eigenvector)
        sorted by ascending eigenvalue.
        """
        mat = _as_matrix(hermitian_operator)
        dense = mat.toarray().astype(np.complex128) if sparse.issparse(mat) else np.asarray(mat, dtype=np.complex128)
        if dense.shape != (state.dimension, state.dimension):
            raise InvalidPhysicalParameterError(
                f"Operator shape {dense.shape} != state dimension ({state.dimension}, {state.dimension})."
            )
        herm_err = float(np.max(np.abs(dense - dense.conj().T)))
        scale = max(float(np.max(np.abs(dense))), 1.0)
        if herm_err > 1e-9 * scale:
            raise InvalidPhysicalParameterError(
                f"Measurement probabilities require a Hermitian operator (hermiticity error = {herm_err:.2e})."
            )
        dense = 0.5 * (dense + dense.conj().T)
        evals, evecs = np.linalg.eigh(dense)
        psi = state.vector / state.norm

        # Group degenerate eigenvalues
        grouped: List[Tuple[float, float, np.ndarray]] = []
        i = 0
        n = evals.size
        while i < n:
            j = i + 1
            while j < n and abs(evals[j] - evals[i]) <= degeneracy_tol * max(abs(evals[i]), 1.0):
                j += 1
            lam = float(np.mean(evals[i:j]))
            sub_basis = evecs[:, i:j]              # shape (dim, deg)
            coeffs = sub_basis.conj().T @ psi      # shape (deg,)
            prob = float(np.sum(np.abs(coeffs) ** 2))
            proj = sub_basis @ coeffs
            proj_nrm = float(np.linalg.norm(proj))
            post_vec = (proj / proj_nrm) if proj_nrm > 1e-14 else sub_basis[:, 0]
            grouped.append((lam, prob, post_vec))
            i = j
        return grouped

    @classmethod
    def analyze(
        cls,
        state: QuantumSpinState,
        operator: Any,
        operator_name: str = "A"
    ) -> StateAnalysisReport:
        exp_val = cls.expectation_value(state, operator)
        var = cls.variance(state, operator)
        is_eig, _, res = cls.verify_eigenstate(state, operator)
        outcomes = tuple((lam, prob) for lam, prob, _ in cls.measurement_probabilities(state, operator))
        return StateAnalysisReport(
            operator_name=operator_name,
            norm=state.norm,
            expectation_value=exp_val,
            variance=var,
            standard_deviation=math.sqrt(var),
            is_eigenstate=is_eig,
            eigenstate_residual=res,
            measurement_outcomes=outcomes
        )
