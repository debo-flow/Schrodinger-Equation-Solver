import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import integrate, sparse


@dataclass
class ScalarErrorMetrics:
    """Pointwise and global discrete error metrics between numerical and reference arrays."""
    num_elements: int
    local_absolute_errors: np.ndarray
    local_relative_errors: np.ndarray
    mean_absolute_error: float
    rmse: float
    max_absolute_error: float
    l1_error: float
    l2_error: float
    l_inf_error: float
    relative_l2_error: Optional[float]
    max_relative_error: Optional[float]
    zero_reference_count: int

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "num_elements": self.num_elements,
            "mean_absolute_error": self.mean_absolute_error,
            "rmse": self.rmse,
            "max_absolute_error": self.max_absolute_error,
            "l1_error": self.l1_error,
            "l2_error": self.l2_error,
            "l_inf_error": self.l_inf_error,
            "relative_l2_error": self.relative_l2_error,
            "max_relative_error": self.max_relative_error,
            "zero_reference_count": self.zero_reference_count
        }


@dataclass
class FunctionErrorMetrics:
    """Discrete and continuous spatial norm errors for 1D wavefunctions or functions."""
    discrete_metrics: ScalarErrorMetrics
    continuous_l1_error: float
    continuous_l2_error: float
    continuous_l_inf_error: float
    continuous_relative_l2_error: Optional[float]
    complex_overlap_fidelity: Optional[float]
    aligned_phase_radians: Optional[float]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "discrete": self.discrete_metrics.to_summary_dict(),
            "continuous_l1_error": self.continuous_l1_error,
            "continuous_l2_error": self.continuous_l2_error,
            "continuous_l_inf_error": self.continuous_l_inf_error,
            "continuous_relative_l2_error": self.continuous_relative_l2_error,
            "complex_overlap_fidelity": self.complex_overlap_fidelity,
            "aligned_phase_radians": self.aligned_phase_radians
        }


class ErrorEstimationEngine:
    """
    Computes local and global numerical error metrics (absolute, safe relative,
    MAE, RMSE, L1, L2, L-infinity, relative norm, continuous integral norms,
    phase-independent complex wavefunction errors, and operator residuals).
    Never modifies caller input arrays.
    """

    @staticmethod
    def absolute_error(
        y_num: Union[float, complex, Sequence[Any], np.ndarray],
        y_ref: Union[float, complex, Sequence[Any], np.ndarray]
    ) -> Union[float, np.ndarray]:
        is_scalar = np.isscalar(y_num) and np.isscalar(y_ref)
        a = np.asarray(y_num)
        b = np.asarray(y_ref)
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch in absolute_error: {a.shape} != {b.shape}.")
        err = np.abs(a - b)
        return float(err) if is_scalar else err.astype(np.float64)

    @staticmethod
    def relative_error(
        y_num: Union[float, complex],
        y_ref: Union[float, complex],
        zero_threshold: float = 1e-12
    ) -> Optional[float]:
        """Safe scalar relative error |y_num - y_ref| / |y_ref| handling zero references."""
        abs_err = float(abs(y_num - y_ref))
        ref_mag = float(abs(y_ref))
        if ref_mag < zero_threshold:
            return 0.0 if abs_err < zero_threshold else None
        return float(abs_err / ref_mag)

    @staticmethod
    def compute_discrete_metrics(
        y_num: Sequence[Any],
        y_ref: Sequence[Any],
        zero_threshold: float = 1e-12
    ) -> ScalarErrorMetrics:
        """Computes local pointwise and global discrete error norms."""
        a = np.atleast_1d(np.asarray(y_num))
        b = np.atleast_1d(np.asarray(y_ref))
        if a.shape != b.shape or a.size == 0:
            raise ValueError(f"Incompatible or empty shapes in compute_discrete_metrics: {a.shape} vs {b.shape}.")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("Inputs to compute_discrete_metrics must be strictly finite.")

        diff = a - b
        local_abs = np.abs(diff).astype(np.float64)
        ref_abs = np.abs(b).astype(np.float64)

        zero_mask = ref_abs < zero_threshold
        local_rel = np.full(local_abs.shape, np.nan, dtype=np.float64)
        nonzero_mask = ~zero_mask
        if np.any(nonzero_mask):
            local_rel[nonzero_mask] = local_abs[nonzero_mask] / ref_abs[nonzero_mask]
        both_zero = zero_mask & (local_abs < zero_threshold)
        local_rel[both_zero] = 0.0

        l1 = float(np.sum(local_abs))
        l2 = float(np.sqrt(np.sum(local_abs ** 2)))
        l_inf = float(np.max(local_abs))
        mae = float(l1 / local_abs.size)
        rmse = float(np.sqrt(np.mean(local_abs ** 2)))

        ref_l2 = float(np.sqrt(np.sum(ref_abs ** 2)))
        if ref_l2 < zero_threshold:
            rel_l2: Optional[float] = 0.0 if l2 < zero_threshold else None
        else:
            rel_l2 = float(l2 / ref_l2)

        valid_rel = local_rel[np.isfinite(local_rel)]
        max_rel: Optional[float] = float(np.max(valid_rel)) if valid_rel.size > 0 else None

        return ScalarErrorMetrics(
            num_elements=int(local_abs.size),
            local_absolute_errors=local_abs,
            local_relative_errors=local_rel,
            mean_absolute_error=mae,
            rmse=rmse,
            max_absolute_error=l_inf,
            l1_error=l1,
            l2_error=l2,
            l_inf_error=l_inf,
            relative_l2_error=rel_l2,
            max_relative_error=max_rel,
            zero_reference_count=int(np.sum(zero_mask))
        )

    @staticmethod
    def align_global_phase(
        psi_num: np.ndarray,
        psi_ref: np.ndarray,
        x: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        """
        Aligns global phase of `psi_num` to `psi_ref` using the complex continuous inner product:
            e^(i * theta*) = <psi_num | psi_ref> / |<psi_num | psi_ref>|
        Returns (aligned_psi, phase_radians, overlap_fidelity).
        """
        a = np.asarray(psi_num, dtype=np.complex128)
        b = np.asarray(psi_ref, dtype=np.complex128)
        inner = complex(integrate.simpson(y=np.conj(a) * b, x=x))
        norm_a = math.sqrt(max(0.0, float(integrate.simpson(y=np.abs(a) ** 2, x=x))))
        norm_b = math.sqrt(max(0.0, float(integrate.simpson(y=np.abs(b) ** 2, x=x))))

        if abs(inner) > 1e-15:
            theta = float(np.angle(inner))
            aligned = a * np.exp(1j * theta)
        else:
            theta = 0.0
            aligned = a.copy()

        denom = norm_a * norm_b
        fidelity = float(min(1.0, (abs(inner) / denom) ** 2)) if denom > 1e-15 else 0.0
        return aligned, theta, fidelity

    @classmethod
    def compute_function_metrics(
        cls,
        x: np.ndarray,
        f_num: np.ndarray,
        f_ref: np.ndarray,
        align_phase: bool = False,
        zero_threshold: float = 1e-12
    ) -> FunctionErrorMetrics:
        """
        Computes both discrete and continuous integral L1/L2/L-inf error norms
        for 1D functions or complex wavefunctions over spatial grid `x`.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        a = np.asarray(f_num, dtype=np.complex128)
        b = np.asarray(f_ref, dtype=np.complex128)
        if x_arr.ndim != 1 or a.shape != x_arr.shape or b.shape != x_arr.shape:
            raise ValueError("x, f_num, and f_ref must be 1D arrays of identical length.")

        fidelity: Optional[float] = None
        phase_rad: Optional[float] = None
        if align_phase:
            a_eval, phase_rad, fidelity = cls.align_global_phase(a, b, x_arr)
        else:
            a_eval = a

        disc = cls.compute_discrete_metrics(a_eval, b, zero_threshold=zero_threshold)
        abs_diff = np.abs(a_eval - b)

        cont_l1 = float(integrate.simpson(y=abs_diff, x=x_arr))
        cont_l2_sq = float(max(0.0, integrate.simpson(y=abs_diff ** 2, x=x_arr)))
        cont_l2 = math.sqrt(cont_l2_sq)
        cont_linf = float(np.max(abs_diff))

        ref_l2_sq = float(max(0.0, integrate.simpson(y=np.abs(b) ** 2, x=x_arr)))
        ref_l2 = math.sqrt(ref_l2_sq)
        if ref_l2 < zero_threshold:
            cont_rel_l2: Optional[float] = 0.0 if cont_l2 < zero_threshold else None
        else:
            cont_rel_l2 = float(cont_l2 / ref_l2)

        return FunctionErrorMetrics(
            discrete_metrics=disc,
            continuous_l1_error=cont_l1,
            continuous_l2_error=cont_l2,
            continuous_l_inf_error=cont_linf,
            continuous_relative_l2_error=cont_rel_l2,
            complex_overlap_fidelity=fidelity,
            aligned_phase_radians=phase_rad
        )

    @staticmethod
    def eigenpair_residual(
        operator: Union[np.ndarray, sparse.spmatrix],
        eigenvalue: float,
        eigenvector: np.ndarray,
        normalize_vector: bool = True
    ) -> Tuple[float, float]:
        """
        Computes absolute eigenpair residual r = ||H v - E v||_2 and normalized residual
        r_norm = r / (|E| + 1.0).
        """
        vec = np.asarray(eigenvector, dtype=np.complex128).ravel()
        if normalize_vector:
            nrm = float(np.linalg.norm(vec))
            if nrm <= 1e-15:
                raise ValueError("Eigenvector has zero Euclidean norm.")
            vec = vec / nrm

        hv = operator.dot(vec) if sparse.issparse(operator) else operator @ vec
        res = float(np.linalg.norm(hv - eigenvalue * vec))
        res_norm = float(res / (abs(eigenvalue) + 1.0))
        return res, res_norm
