import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union
import numpy as np
from .density_matrix import DensityMatrix, QuantumStateValidator, DensityMatrixValidationResult


class UnitaryOperator:
    """
    Validated unitary quantum operator U satisfying U^dagger U = U U^dagger = I.
    Transforms pure kets |psi'> = U |psi> and density matrices rho' = U rho U^dagger.
    """

    def __init__(
        self,
        matrix: Union[np.ndarray, Sequence[Sequence[complex]]],
        name: str = "UnitaryOperator",
        tolerance: float = 1e-10
    ):
        arr = np.array(matrix, dtype=np.complex128, copy=True)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
            raise ValueError(f"Unitary matrix must be non-empty square 2D. Received shape: {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Unitary matrix contains non-finite values.")

        eye = np.eye(arr.shape[0], dtype=np.complex128)
        err_left = float(np.max(np.abs(np.conj(arr.T) @ arr - eye)))
        err_right = float(np.max(np.abs(arr @ np.conj(arr.T) - eye)))
        self._unitarity_error = max(err_left, err_right)
        if self._unitarity_error > tolerance:
            raise ValueError(
                f"Operator '{name}' is not unitary: max |U^dagger U - I| = {self._unitarity_error:.2e} > {tolerance:.2e}."
            )

        self._matrix = arr
        self.name = name

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix

    @property
    def dimension(self) -> int:
        return int(self._matrix.shape[0])

    @property
    def unitarity_error(self) -> float:
        return self._unitarity_error

    def apply_to_ket(self, ket: Sequence[complex]) -> np.ndarray:
        vec = np.asarray(ket, dtype=np.complex128).ravel()
        if vec.size != self.dimension:
            raise ValueError(f"Ket length ({vec.size}) != operator dimension ({self.dimension}).")
        return self._matrix @ vec

    def apply(self, rho: DensityMatrix) -> DensityMatrix:
        """Applies unitary transformation rho' = U * rho * U^dagger."""
        QuantumStateValidator.assert_valid(rho)
        if rho.dimension != self.dimension:
            raise ValueError(f"DensityMatrix dimension ({rho.dimension}) != operator dimension ({self.dimension}).")
        out = self._matrix @ rho.matrix @ np.conj(self._matrix.T)
        out = 0.5 * (out + np.conj(out.T))
        return DensityMatrix(out, subsystem_dims=rho.subsystem_dims, grid=rho.grid, validate=True)


@dataclass
class KrausCompletenessReport:
    """Verification of the trace-preserving completeness relation sum_k K_k^dagger K_k = I."""
    num_operators: int
    input_dimension: int
    output_dimension: int
    completeness_error: float
    is_trace_preserving: bool


@dataclass
class ChannelApplicationReport:
    """Output and physical conservation diagnostics after applying a QuantumChannel."""
    channel_name: str
    output_state: DensityMatrix
    validation: DensityMatrixValidationResult
    trace_change: float
    min_eigenvalue: float
    trace_preserved: bool
    positivity_preserved: bool


class KrausOperatorEngine:
    """
    Validates Kraus operator completeness (sum_k K_k^dagger K_k = I) and evaluates
    the completely positive trace-preserving (CPTP) map:
        E(rho) = sum_k K_k * rho * K_k^dagger
    """

    @staticmethod
    def validate_completeness(
        kraus_operators: Sequence[np.ndarray],
        tolerance: float = 1e-10
    ) -> KrausCompletenessReport:
        if not kraus_operators:
            raise ValueError("At least one Kraus operator is required.")

        first = np.asarray(kraus_operators[0], dtype=np.complex128)
        if first.ndim != 2 or first.shape[0] < 1 or first.shape[1] < 1:
            raise ValueError(f"Kraus operators must be non-empty 2D matrices. Received shape: {first.shape}")

        d_out, d_in = int(first.shape[0]), int(first.shape[1])
        accum = np.zeros((d_in, d_in), dtype=np.complex128)

        for idx, op in enumerate(kraus_operators):
            k_arr = np.asarray(op, dtype=np.complex128)
            if k_arr.shape != (d_out, d_in):
                raise ValueError(
                    f"Kraus operator {idx} shape {k_arr.shape} does not match expected {(d_out, d_in)}."
                )
            if not np.all(np.isfinite(k_arr)):
                raise ValueError(f"Kraus operator {idx} contains non-finite entries.")
            accum += np.conj(k_arr.T) @ k_arr

        comp_err = float(np.max(np.abs(accum - np.eye(d_in, dtype=np.complex128))))
        return KrausCompletenessReport(
            num_operators=len(kraus_operators),
            input_dimension=d_in,
            output_dimension=d_out,
            completeness_error=comp_err,
            is_trace_preserving=(comp_err <= tolerance)
        )

    @classmethod
    def apply(
        cls,
        rho: DensityMatrix,
        kraus_operators: Sequence[np.ndarray],
        completeness_tolerance: float = 1e-10
    ) -> DensityMatrix:
        """Applies sum_k K_k rho K_k^dagger after verifying state validity and completeness."""
        QuantumStateValidator.assert_valid(rho)
        comp = cls.validate_completeness(kraus_operators, tolerance=completeness_tolerance)
        if not comp.is_trace_preserving:
            raise ValueError(
                f"Kraus operators are not trace-preserving: max |sum K_k^dagger K_k - I| = "
                f"{comp.completeness_error:.2e} > {completeness_tolerance:.2e}."
            )
        if rho.dimension != comp.input_dimension:
            raise ValueError(
                f"DensityMatrix dimension ({rho.dimension}) != channel input dimension ({comp.input_dimension})."
            )

        out = np.zeros((comp.output_dimension, comp.output_dimension), dtype=np.complex128)
        for op in kraus_operators:
            k_arr = np.asarray(op, dtype=np.complex128)
            out += k_arr @ rho.matrix @ np.conj(k_arr.T)

        out = 0.5 * (out + np.conj(out.T))
        dims = rho.subsystem_dims if comp.output_dimension == comp.input_dimension else None
        return DensityMatrix(out, subsystem_dims=dims, validate=True)


class QuantumChannel:
    """
    CPTP quantum channel represented by validated Kraus operators.
    Includes analytical single-qubit benchmark channels:
      - Bit-flip channel
      - Phase-flip channel
      - Depolarizing channel
      - Amplitude damping channel
    """

    def __init__(
        self,
        kraus_operators: Sequence[np.ndarray],
        name: str = "QuantumChannel",
        completeness_tolerance: float = 1e-10
    ):
        self._kraus: List[np.ndarray] = [np.array(k, dtype=np.complex128, copy=True) for k in kraus_operators]
        self._completeness = KrausOperatorEngine.validate_completeness(
            self._kraus, tolerance=completeness_tolerance
        )
        if not self._completeness.is_trace_preserving:
            raise ValueError(
                f"QuantumChannel '{name}' failed Kraus completeness check: "
                f"error = {self._completeness.completeness_error:.2e} > {completeness_tolerance:.2e}."
            )
        self.name = name
        self._completeness_tolerance = float(completeness_tolerance)

    @property
    def kraus_operators(self) -> List[np.ndarray]:
        return [k.copy() for k in self._kraus]

    @property
    def completeness_report(self) -> KrausCompletenessReport:
        return self._completeness

    def apply(self, rho: DensityMatrix) -> DensityMatrix:
        return KrausOperatorEngine.apply(
            rho, self._kraus, completeness_tolerance=self._completeness_tolerance
        )

    def apply_with_report(self, rho: DensityMatrix) -> ChannelApplicationReport:
        trace_before = float(np.real(rho.trace))
        rho_out = self.apply(rho)
        val_report = rho_out.validate()
        trace_change = abs(val_report.trace_real - trace_before)
        return ChannelApplicationReport(
            channel_name=self.name,
            output_state=rho_out,
            validation=val_report,
            trace_change=float(trace_change),
            min_eigenvalue=val_report.min_eigenvalue,
            trace_preserved=val_report.has_unit_trace,
            positivity_preserved=val_report.is_positive_semidefinite
        )

    @classmethod
    def from_unitary(cls, unitary: UnitaryOperator) -> "QuantumChannel":
        return cls([unitary.matrix], name=f"UnitaryChannel({unitary.name})")

    @staticmethod
    def _validate_probability(p: float, param_name: str) -> float:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"{param_name} must lie in [0.0, 1.0]. Received: {p}")
        return float(p)

    @classmethod
    def bit_flip(cls, probability: float) -> "QuantumChannel":
        """Single-qubit bit-flip channel: E(rho) = (1 - p) rho + p X rho X."""
        p = cls._validate_probability(probability, "probability")
        eye = np.eye(2, dtype=np.complex128)
        pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        return cls(
            [math.sqrt(1.0 - p) * eye, math.sqrt(p) * pauli_x],
            name=f"BitFlip(p={p})"
        )

    @classmethod
    def phase_flip(cls, probability: float) -> "QuantumChannel":
        """Single-qubit phase-flip channel: E(rho) = (1 - p) rho + p Z rho Z."""
        p = cls._validate_probability(probability, "probability")
        eye = np.eye(2, dtype=np.complex128)
        pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        return cls(
            [math.sqrt(1.0 - p) * eye, math.sqrt(p) * pauli_z],
            name=f"PhaseFlip(p={p})"
        )

    @classmethod
    def depolarizing(cls, probability: float) -> "QuantumChannel":
        """
        Single-qubit depolarizing channel:
            E(rho) = (1 - p) rho + p * (I / 2)
        implemented via K_0 = sqrt(1 - 3p/4) I and K_{1,2,3} = sqrt(p/4) {X, Y, Z}.
        """
        p = cls._validate_probability(probability, "probability")
        eye = np.eye(2, dtype=np.complex128)
        px = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        py = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        pz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        k0 = math.sqrt(max(0.0, 1.0 - 0.75 * p)) * eye
        s = math.sqrt(0.25 * p)
        return cls([k0, s * px, s * py, s * pz], name=f"Depolarizing(p={p})")

    @classmethod
    def amplitude_damping(cls, gamma: float) -> "QuantumChannel":
        """
        Single-qubit amplitude damping channel modeling spontaneous decay |1> -> |0>
        with probability gamma in [0, 1].
        """
        g = cls._validate_probability(gamma, "gamma")
        k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g)]], dtype=np.complex128)
        k1 = np.array([[0.0, math.sqrt(g)], [0.0, 0.0]], dtype=np.complex128)
        return cls([k0, k1], name=f"AmplitudeDamping(gamma={g})")
