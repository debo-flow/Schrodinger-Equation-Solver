import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Sequence
import numpy as np
from .density_matrix import DensityMatrix, QuantumStateValidator


@dataclass
class PurityAnalysisReport:
    """Pure vs. mixed state classification and spectral decomposition summary."""
    dimension: int
    trace: float
    purity: float
    min_possible_purity: float
    rank: int
    classification: Literal["pure", "mixed"]
    is_pure: bool
    is_maximally_mixed: bool
    eigenvalues: np.ndarray
    state_probabilities: np.ndarray
    eigenvectors: np.ndarray


@dataclass
class EntropyReport:
    """Quantum entropy summary (von Neumann, linear, and Rényi entropies)."""
    dimension: int
    log_base: float
    von_neumann_entropy: float
    max_possible_entropy: float
    linear_entropy: float
    normalized_linear_entropy: float
    renyi_entropies: Dict[float, float]
    bounds_valid: bool
    clipped_small_eigenvalues_count: int
    numerical_approximation_note: str


@dataclass
class EntropyComparisonReport:
    """Comparison of quantum entropies between two states rho_a and rho_b."""
    log_base: float
    von_neumann_a: float
    von_neumann_b: float
    von_neumann_difference: float
    linear_a: float
    linear_b: float
    linear_difference: float
    more_mixed_state: Literal["state_a", "state_b", "equal"]


class QuantumPurityAnalyzer:
    """
    Classifies quantum states as pure or mixed using Tr(rho^2),
    effective rank, and spectral probability decomposition.
    """

    @staticmethod
    def purity(rho: DensityMatrix) -> float:
        """Computes purity P(rho) = Tr(rho^2) = sum_i lambda_i^2."""
        QuantumStateValidator.assert_valid(rho)
        eigs = rho.eigenvalues()
        return float(np.sum(eigs ** 2))

    @classmethod
    def analyze(
        cls,
        rho: DensityMatrix,
        pure_tolerance: float = 1e-7,
        rank_tolerance: float = 1e-10
    ) -> PurityAnalysisReport:
        if pure_tolerance <= 0 or rank_tolerance <= 0:
            raise ValueError("Tolerances must be strictly positive.")
        QuantumStateValidator.assert_valid(rho)

        vals, vecs = rho.eigendecomposition()
        # Clamp numerical roundoff below 0 only after PSD validation succeeded
        probs = np.where(vals > rank_tolerance, vals, 0.0)
        rank = int(np.sum(vals > rank_tolerance))
        pur = float(np.sum(vals ** 2))
        dim = rho.dimension
        min_pur = 1.0 / float(dim)

        is_pure = abs(pur - 1.0) <= pure_tolerance
        is_max_mixed = abs(pur - min_pur) <= pure_tolerance
        classification: Literal["pure", "mixed"] = "pure" if is_pure else "mixed"

        return PurityAnalysisReport(
            dimension=dim,
            trace=float(np.real(rho.trace)),
            purity=pur,
            min_possible_purity=min_pur,
            rank=rank,
            classification=classification,
            is_pure=is_pure,
            is_maximally_mixed=is_max_mixed,
            eigenvalues=vals,
            state_probabilities=probs,
            eigenvectors=vecs
        )


class QuantumEntropyAnalyzer:
    """
    Computes von Neumann, linear, and Rényi quantum entropies with safe handling
    of zero and near-zero eigenvalues.
    """

    @staticmethod
    def _validate_base(base: float) -> float:
        if not math.isfinite(base) or base <= 0.0 or math.isclose(base, 1.0):
            raise ValueError(f"Logarithm base must be finite, > 0, and != 1. Received: {base}")
        return float(base)

    @staticmethod
    def _positive_eigenvalues(rho: DensityMatrix, zero_threshold: float = 1e-15) -> tuple:
        QuantumStateValidator.assert_valid(rho)
        eigs = rho.eigenvalues()
        clipped_count = int(np.sum(eigs < zero_threshold))
        pos = eigs[eigs >= zero_threshold]
        return pos, clipped_count

    @classmethod
    def von_neumann_entropy(
        cls,
        rho: DensityMatrix,
        base: float = 2.0,
        zero_threshold: float = 1e-15
    ) -> float:
        """
        Computes S_b(rho) = -sum_{lambda_i > 0} lambda_i * log_b(lambda_i).
        """
        b = cls._validate_base(base)
        pos, _ = cls._positive_eigenvalues(rho, zero_threshold=zero_threshold)
        if pos.size == 0:
            return 0.0
        entropy_nats = -float(np.sum(pos * np.log(pos)))
        val = entropy_nats / math.log(b)
        return float(max(0.0, val))

    @staticmethod
    def linear_entropy(rho: DensityMatrix, normalized: bool = False) -> float:
        """
        Computes S_L(rho) = 1 - Tr(rho^2).
        If `normalized=True` and d > 1, scales by d / (d - 1) into [0, 1].
        """
        pur = QuantumPurityAnalyzer.purity(rho)
        s_lin = max(0.0, 1.0 - pur)
        if normalized and rho.dimension > 1:
            s_lin *= float(rho.dimension) / float(rho.dimension - 1)
        return float(s_lin)

    @classmethod
    def renyi_entropy(
        cls,
        rho: DensityMatrix,
        alpha: float = 2.0,
        base: float = 2.0,
        zero_threshold: float = 1e-15
    ) -> float:
        """
        Computes Rényi entropy of order alpha > 0:
            S_alpha(rho) = (1 / (1 - alpha)) * log_b(Tr(rho^alpha))
        Reduces smoothly to von Neumann entropy as alpha -> 1.
        """
        b = cls._validate_base(base)
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Rényi order alpha must be finite and strictly positive. Received: {alpha}")
        if abs(alpha - 1.0) < 1e-8:
            return cls.von_neumann_entropy(rho, base=b, zero_threshold=zero_threshold)

        pos, _ = cls._positive_eigenvalues(rho, zero_threshold=zero_threshold)
        if pos.size == 0:
            return 0.0

        # Log-sum-exp for numerical stability at large alpha
        log_terms = alpha * np.log(pos)
        max_lt = float(np.max(log_terms))
        log_tr_rho_alpha = max_lt + math.log(float(np.sum(np.exp(log_terms - max_lt))))
        val = (log_tr_rho_alpha / (1.0 - alpha)) / math.log(b)
        return float(max(0.0, val))

    @classmethod
    def analyze(
        cls,
        rho: DensityMatrix,
        base: float = 2.0,
        renyi_alphas: Sequence[float] = (0.5, 2.0),
        zero_threshold: float = 1e-15,
        bound_tolerance: float = 1e-8
    ) -> EntropyReport:
        b = cls._validate_base(base)
        _, clipped_count = cls._positive_eigenvalues(rho, zero_threshold=zero_threshold)

        s_vn = cls.von_neumann_entropy(rho, base=b, zero_threshold=zero_threshold)
        s_lin = cls.linear_entropy(rho, normalized=False)
        s_lin_norm = cls.linear_entropy(rho, normalized=True)
        max_s = math.log(rho.dimension) / math.log(b) if rho.dimension > 1 else 0.0

        renyi_map: Dict[float, float] = {
            float(a): cls.renyi_entropy(rho, alpha=float(a), base=b, zero_threshold=zero_threshold)
            for a in renyi_alphas
        }

        bounds_ok = (
            (-bound_tolerance <= s_vn <= max_s + bound_tolerance)
            and (-bound_tolerance <= s_lin <= (1.0 - 1.0 / rho.dimension) + bound_tolerance)
        )

        return EntropyReport(
            dimension=rho.dimension,
            log_base=b,
            von_neumann_entropy=s_vn,
            max_possible_entropy=float(max_s),
            linear_entropy=s_lin,
            normalized_linear_entropy=s_lin_norm,
            renyi_entropies=renyi_map,
            bounds_valid=bounds_ok,
            clipped_small_eigenvalues_count=clipped_count,
            numerical_approximation_note=(
                f"Eigenvalues below {zero_threshold:.1e} treated as 0 under 0*log(0)=0 convention; "
                "values are finite-precision Hermitian eigensolver approximations."
            )
        )

    @classmethod
    def compare(
        cls,
        rho_a: DensityMatrix,
        rho_b: DensityMatrix,
        base: float = 2.0,
        tolerance: float = 1e-8
    ) -> EntropyComparisonReport:
        s_a = cls.von_neumann_entropy(rho_a, base=base)
        s_b = cls.von_neumann_entropy(rho_b, base=base)
        l_a = cls.linear_entropy(rho_a)
        l_b = cls.linear_entropy(rho_b)

        diff = s_a - s_b
        if abs(diff) <= tolerance:
            more_mixed: Literal["state_a", "state_b", "equal"] = "equal"
        elif diff > 0.0:
            more_mixed = "state_a"
        else:
            more_mixed = "state_b"

        return EntropyComparisonReport(
            log_base=float(base),
            von_neumann_a=s_a,
            von_neumann_b=s_b,
            von_neumann_difference=float(diff),
            linear_a=l_a,
            linear_b=l_b,
            linear_difference=float(l_a - l_b),
            more_mixed_state=more_mixed
        )
