import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union
import numpy as np
from scipy import linalg
from .density_matrix import DensityMatrix, QuantumStateValidator
from .quantum_state import QuantumState


@dataclass
class QuantumFidelityReport:
    """Summary of state overlap, fidelity, trace distance, and Hilbert-Schmidt distance."""
    dimension: int
    fidelity: float
    trace_distance: float
    hilbert_schmidt_distance: float
    pure_state_overlap: Optional[float]
    fuchs_van_de_graaf_satisfied: bool


class QuantumFidelityAnalyzer:
    """
    Computes quantum state similarity and distance metrics for pure and mixed states:
      - Pure overlap: |<psi | phi>|
      - Pure fidelity: |<psi | phi>|^2
      - Mixed Uhlmann-Jozsa fidelity: F(rho, sigma) = [Tr(sqrt(sqrt(rho) sigma sqrt(rho)))]^2
      - Trace distance: D(rho, sigma) = (1/2) Tr|rho - sigma|
      - Hilbert-Schmidt distance: D_HS(rho, sigma) = sqrt(Tr[(rho - sigma)^2])
    """

    @staticmethod
    def _matrix_psd_sqrt(matrix: np.ndarray) -> np.ndarray:
        """Computes positive-semidefinite square root of a Hermitian PSD matrix safely."""
        sym = 0.5 * (matrix + np.conj(matrix.T))
        vals, vecs = linalg.eigh(sym)
        # Clamp tiny negative floating-point roundoff after validation
        safe_sqrt = np.sqrt(np.maximum(vals, 0.0))
        return (vecs * safe_sqrt[np.newaxis, :]) @ np.conj(vecs.T)

    @staticmethod
    def pure_state_overlap(
        ket_a: Sequence[complex],
        ket_b: Sequence[complex]
    ) -> float:
        """Computes |<psi_a | psi_b>| for two pure state vectors."""
        va = np.asarray(ket_a, dtype=np.complex128).ravel()
        vb = np.asarray(ket_b, dtype=np.complex128).ravel()
        if va.size != vb.size or va.size == 0:
            raise ValueError("State vectors must be non-empty and have matching dimensions.")
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-15 or nb <= 1e-15:
            raise ValueError("State vectors cannot have zero norm.")
        overlap = abs(complex(np.vdot(va / na, vb / nb)))
        return float(min(1.0, overlap))

    @classmethod
    def pure_state_fidelity(
        cls,
        ket_a: Sequence[complex],
        ket_b: Sequence[complex]
    ) -> float:
        """Computes F(|psi_a>, |psi_b>) = |<psi_a | psi_b>|^2."""
        ov = cls.pure_state_overlap(ket_a, ket_b)
        return float(min(1.0, ov ** 2))

    @classmethod
    def mixed_state_fidelity(
        cls,
        rho: DensityMatrix,
        sigma: DensityMatrix
    ) -> float:
        """
        Computes Uhlmann-Jozsa fidelity:
            F(rho, sigma) = [Tr(sqrt(sqrt(rho) * sigma * sqrt(rho)))]^2
        """
        QuantumStateValidator.assert_valid(rho)
        QuantumStateValidator.assert_valid(sigma)
        if rho.dimension != sigma.dimension:
            raise ValueError(
                f"Dimension mismatch in fidelity: {rho.dimension} != {sigma.dimension}."
            )

        sqrt_rho = cls._matrix_psd_sqrt(rho.matrix)
        inner = sqrt_rho @ sigma.matrix @ sqrt_rho
        inner_sym = 0.5 * (inner + np.conj(inner.T))
        eigs = linalg.eigvalsh(inner_sym)
        trace_sqrt = float(np.sum(np.sqrt(np.maximum(eigs, 0.0))))
        fid = trace_sqrt ** 2
        if fid > 1.0 and fid <= 1.0 + 1e-7:
            fid = 1.0
        return float(max(0.0, min(1.0, fid)))

    @classmethod
    def fidelity(
        cls,
        state_a: Union[QuantumState, DensityMatrix],
        state_b: Union[QuantumState, DensityMatrix]
    ) -> float:
        """Computes fidelity for any combination of QuantumState or DensityMatrix."""
        if (
            isinstance(state_a, QuantumState)
            and isinstance(state_b, QuantumState)
            and state_a.is_pure
            and state_b.is_pure
            and state_a.state_vector is not None
            and state_b.state_vector is not None
        ):
            return cls.pure_state_fidelity(state_a.state_vector, state_b.state_vector)

        rho = state_a.density_matrix if isinstance(state_a, QuantumState) else state_a
        sigma = state_b.density_matrix if isinstance(state_b, QuantumState) else state_b
        return cls.mixed_state_fidelity(rho, sigma)

    @staticmethod
    def trace_distance(
        state_a: Union[QuantumState, DensityMatrix],
        state_b: Union[QuantumState, DensityMatrix]
    ) -> float:
        """
        Computes trace distance D(rho, sigma) = (1/2) * Tr|rho - sigma|
        = (1/2) * sum_i |lambda_i(rho - sigma)|.
        """
        rho = state_a.density_matrix if isinstance(state_a, QuantumState) else state_a
        sigma = state_b.density_matrix if isinstance(state_b, QuantumState) else state_b
        QuantumStateValidator.assert_valid(rho)
        QuantumStateValidator.assert_valid(sigma)
        if rho.dimension != sigma.dimension:
            raise ValueError(
                f"Dimension mismatch in trace_distance: {rho.dimension} != {sigma.dimension}."
            )

        diff = rho.matrix - sigma.matrix
        diff_sym = 0.5 * (diff + np.conj(diff.T))
        eigs = linalg.eigvalsh(diff_sym)
        dist = 0.5 * float(np.sum(np.abs(eigs)))
        return float(max(0.0, min(1.0, dist)))

    @staticmethod
    def hilbert_schmidt_distance(
        state_a: Union[QuantumState, DensityMatrix],
        state_b: Union[QuantumState, DensityMatrix]
    ) -> float:
        """Computes Hilbert-Schmidt distance sqrt(Tr[(rho - sigma)^2])."""
        rho = state_a.density_matrix if isinstance(state_a, QuantumState) else state_a
        sigma = state_b.density_matrix if isinstance(state_b, QuantumState) else state_b
        QuantumStateValidator.assert_valid(rho)
        QuantumStateValidator.assert_valid(sigma)
        if rho.dimension != sigma.dimension:
            raise ValueError(
                f"Dimension mismatch in hilbert_schmidt_distance: {rho.dimension} != {sigma.dimension}."
            )
        diff = rho.matrix - sigma.matrix
        return float(np.linalg.norm(diff, ord="fro"))

    @classmethod
    def compare(
        cls,
        state_a: Union[QuantumState, DensityMatrix],
        state_b: Union[QuantumState, DensityMatrix],
        fvdg_tolerance: float = 1e-7
    ) -> QuantumFidelityReport:
        """Computes all similarity/distance metrics and verifies Fuchs-van de Graaf bounds."""
        rho = state_a.density_matrix if isinstance(state_a, QuantumState) else state_a
        sigma = state_b.density_matrix if isinstance(state_b, QuantumState) else state_b

        fid = cls.fidelity(state_a, state_b)
        tr_dist = cls.trace_distance(rho, sigma)
        hs_dist = cls.hilbert_schmidt_distance(rho, sigma)

        overlap: Optional[float] = None
        if (
            isinstance(state_a, QuantumState)
            and isinstance(state_b, QuantumState)
            and state_a.is_pure
            and state_b.is_pure
            and state_a.state_vector is not None
            and state_b.state_vector is not None
        ):
            overlap = cls.pure_state_overlap(state_a.state_vector, state_b.state_vector)

        # Fuchs-van de Graaf bounds: 1 - sqrt(F) <= D(rho, sigma) <= sqrt(1 - F)
        lower_bound = 1.0 - math.sqrt(max(0.0, fid))
        upper_bound = math.sqrt(max(0.0, 1.0 - fid))
        fvdg_ok = (lower_bound - fvdg_tolerance <= tr_dist <= upper_bound + fvdg_tolerance)

        return QuantumFidelityReport(
            dimension=rho.dimension,
            fidelity=fid,
            trace_distance=tr_dist,
            hilbert_schmidt_distance=hs_dist,
            pure_state_overlap=overlap,
            fuchs_van_de_graaf_satisfied=fvdg_ok
        )
