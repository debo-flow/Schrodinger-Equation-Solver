from dataclasses import dataclass
from typing import Literal, Optional, Sequence
import numpy as np
from .density_matrix import DensityMatrix, QuantumStateValidator
from .purity_entropy import QuantumEntropyAnalyzer


@dataclass
class CoherenceReport:
    """Basis-dependent quantum coherence analysis summary."""
    dimension: int
    reference_basis: str
    l1_norm_coherence: float
    max_l1_norm_coherence: float
    relative_entropy_coherence: float
    max_off_diagonal_magnitude: float
    is_coherent: bool
    off_diagonal_matrix: np.ndarray
    basis_dependence_note: str


@dataclass
class CoherenceComparisonReport:
    """Comparison of quantum coherence between two states in a common reference basis."""
    l1_coherence_a: float
    l1_coherence_b: float
    l1_difference: float
    relative_entropy_a: float
    relative_entropy_b: float
    more_coherent_state: Literal["state_a", "state_b", "equal"]


@dataclass
class CoherenceTrajectoryReport:
    """Coherence evolution metrics across a time-dependent simulation."""
    times: np.ndarray
    l1_coherence_over_time: np.ndarray
    relative_entropy_over_time: np.ndarray
    initial_l1_coherence: float
    final_l1_coherence: float
    max_l1_coherence: float
    min_l1_coherence: float


class QuantumCoherenceAnalyzer:
    """
    Quantifies quantum coherence relative to a selected orthonormal reference basis:
      - l1-norm coherence: C_{l1}(rho) = sum_{i != j} |rho_{ij}|
      - Relative entropy of coherence: C_rel(rho) = S(rho_diag) - S(rho)

    NOTE: Quantum coherence is strictly basis-dependent. Changing the reference basis
    via unitary transformation U (rho -> U^dagger rho U) alters off-diagonal elements.
    """

    @staticmethod
    def transform_to_basis(
        rho: DensityMatrix,
        basis_unitary: np.ndarray,
        unitary_tolerance: float = 1e-9
    ) -> DensityMatrix:
        """
        Transforms rho into the reference basis whose columns are the columns of `basis_unitary`:
            rho_basis = U^dagger * rho * U
        """
        QuantumStateValidator.assert_valid(rho)
        u = np.asarray(basis_unitary, dtype=np.complex128)
        if u.shape != (rho.dimension, rho.dimension):
            raise ValueError(
                f"basis_unitary shape {u.shape} must match density matrix shape {(rho.dimension, rho.dimension)}."
            )
        err = float(np.max(np.abs(np.conj(u.T) @ u - np.eye(rho.dimension))))
        if err > unitary_tolerance:
            raise ValueError(
                f"basis_unitary is not unitary: max |U^dagger U - I| = {err:.2e} > {unitary_tolerance:.2e}."
            )
        transformed = np.conj(u.T) @ rho.matrix @ u
        return DensityMatrix(transformed, subsystem_dims=rho.subsystem_dims, grid=rho.grid, validate=True)

    @classmethod
    def l1_norm_coherence(
        cls,
        rho: DensityMatrix,
        basis_unitary: Optional[np.ndarray] = None
    ) -> float:
        """Computes C_{l1}(rho) = sum_{i != j} |rho_{ij}|."""
        target = cls.transform_to_basis(rho, basis_unitary) if basis_unitary is not None else rho
        QuantumStateValidator.assert_valid(target)
        abs_mat = np.abs(target.matrix)
        return float(np.sum(abs_mat) - np.sum(np.diag(abs_mat)))

    @classmethod
    def relative_entropy_coherence(
        cls,
        rho: DensityMatrix,
        base: float = 2.0,
        basis_unitary: Optional[np.ndarray] = None
    ) -> float:
        """Computes C_rel(rho) = S(rho_diag) - S(rho) >= 0."""
        target = cls.transform_to_basis(rho, basis_unitary) if basis_unitary is not None else rho
        QuantumStateValidator.assert_valid(target)

        diag_vals = np.real(np.diag(target.matrix))
        rho_diag = DensityMatrix(np.diag(diag_vals.astype(np.complex128)), validate=True)
        s_diag = QuantumEntropyAnalyzer.von_neumann_entropy(rho_diag, base=base)
        s_rho = QuantumEntropyAnalyzer.von_neumann_entropy(target, base=base)
        return float(max(0.0, s_diag - s_rho))

    @classmethod
    def analyze(
        cls,
        rho: DensityMatrix,
        basis_unitary: Optional[np.ndarray] = None,
        base: float = 2.0,
        coherence_tolerance: float = 1e-10,
        basis_name: Optional[str] = None
    ) -> CoherenceReport:
        """Performs full coherence analysis of `rho` in the computational or custom basis."""
        target = cls.transform_to_basis(rho, basis_unitary) if basis_unitary is not None else rho
        QuantumStateValidator.assert_valid(target)

        off_diag = target.matrix.copy()
        np.fill_diagonal(off_diag, 0.0 + 0.0j)
        max_off = float(np.max(np.abs(off_diag))) if target.dimension > 1 else 0.0
        l1_val = float(np.sum(np.abs(off_diag)))
        rel_val = cls.relative_entropy_coherence(target, base=base)
        max_l1 = float(target.dimension - 1)

        ref_label = (
            basis_name
            if basis_name is not None
            else ("custom_unitary_basis" if basis_unitary is not None else "computational_standard_basis")
        )

        return CoherenceReport(
            dimension=target.dimension,
            reference_basis=ref_label,
            l1_norm_coherence=l1_val,
            max_l1_norm_coherence=max_l1,
            relative_entropy_coherence=rel_val,
            max_off_diagonal_magnitude=max_off,
            is_coherent=(l1_val > coherence_tolerance),
            off_diagonal_matrix=off_diag,
            basis_dependence_note=(
                f"Coherence values are evaluated relative to '{ref_label}'; "
                "rotating the reference basis changes off-diagonal coherence."
            )
        )

    @classmethod
    def compare(
        cls,
        rho_a: DensityMatrix,
        rho_b: DensityMatrix,
        basis_unitary: Optional[np.ndarray] = None,
        base: float = 2.0,
        tolerance: float = 1e-8
    ) -> CoherenceComparisonReport:
        l1_a = cls.l1_norm_coherence(rho_a, basis_unitary=basis_unitary)
        l1_b = cls.l1_norm_coherence(rho_b, basis_unitary=basis_unitary)
        rel_a = cls.relative_entropy_coherence(rho_a, base=base, basis_unitary=basis_unitary)
        rel_b = cls.relative_entropy_coherence(rho_b, base=base, basis_unitary=basis_unitary)

        diff = l1_a - l1_b
        if abs(diff) <= tolerance:
            more_coh: Literal["state_a", "state_b", "equal"] = "equal"
        elif diff > 0.0:
            more_coh = "state_a"
        else:
            more_coh = "state_b"

        return CoherenceComparisonReport(
            l1_coherence_a=l1_a,
            l1_coherence_b=l1_b,
            l1_difference=float(diff),
            relative_entropy_a=rel_a,
            relative_entropy_b=rel_b,
            more_coherent_state=more_coh
        )

    @classmethod
    def analyze_evolution(
        cls,
        times: Sequence[float],
        states: Sequence[DensityMatrix],
        basis_unitary: Optional[np.ndarray] = None,
        base: float = 2.0
    ) -> CoherenceTrajectoryReport:
        """Tracks l1-norm and relative entropy coherence across time-evolved density matrices."""
        if len(times) != len(states) or len(times) == 0:
            raise ValueError("times and states must be non-empty sequences of equal length.")

        l1_series = np.array(
            [cls.l1_norm_coherence(st, basis_unitary=basis_unitary) for st in states],
            dtype=np.float64
        )
        rel_series = np.array(
            [cls.relative_entropy_coherence(st, base=base, basis_unitary=basis_unitary) for st in states],
            dtype=np.float64
        )
        return CoherenceTrajectoryReport(
            times=np.asarray(times, dtype=np.float64),
            l1_coherence_over_time=l1_series,
            relative_entropy_over_time=rel_series,
            initial_l1_coherence=float(l1_series[0]),
            final_l1_coherence=float(l1_series[-1]),
            max_l1_coherence=float(np.max(l1_series)),
            min_l1_coherence=float(np.min(l1_series))
        )
