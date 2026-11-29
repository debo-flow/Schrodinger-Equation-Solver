import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh


@dataclass
class StabilityDiagnosticsReport:
    """Matrix conditioning, spectral gaps, near-degeneracy, and precision diagnostics."""
    matrix_dimension: int
    condition_number_estimate: float
    condition_estimation_method: str
    is_ill_conditioned: bool
    spectral_gaps: List[float]
    min_spectral_gap: Optional[float]
    near_degenerate_pairs: List[List[int]]
    has_overflow_or_nan: bool
    has_underflow_risk: bool
    cancellation_risk_detected: bool
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PrecisionSensitivityReport:
    """Explicit float64 vs. float32 sensitivity audit (never mutates original precision)."""
    num_states_compared: int
    energies_float64: List[float]
    energies_float32: List[float]
    max_abs_difference: float
    max_rel_difference: Optional[float]
    precision_loss_warning: bool
    notes: str


class StabilityAnalyzer:
    """
    Evaluates numerical conditioning, spectral gaps, near-degeneracy risks,
    overflow/underflow hazards, and cancellation errors for dense or sparse operators.
    """

    @staticmethod
    def estimate_condition_number(
        matrix: Union[np.ndarray, sparse.spmatrix],
        dense_threshold: int = 400
    ) -> tuple:
        """
        Estimates the 2-norm condition number kappa_2(A) = sigma_max / sigma_min.
        Uses exact dense SVD/eigenvalues for small matrices and sparse Gershgorin/Lanczos
        bounds for large sparse operators.
        """
        n = matrix.shape[0]
        if n <= dense_threshold:
            dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
            if not np.all(np.isfinite(dense)):
                return float("inf"), "dense_nonfinite"
            svals = linalg.svdvals(dense)
            s_max = float(svals[0])
            s_min = float(svals[-1])
            kappa = float("inf") if s_min <= 1e-15 else float(s_max / s_min)
            return kappa, "dense_svd"

        # Sparse Hermitian spectral radius estimate via Gershgorin + smallest magnitude eigsh
        csr = matrix.tocsr() if sparse.issparse(matrix) else sparse.csr_matrix(matrix)
        if not np.all(np.isfinite(csr.data)):
            return float("inf"), "sparse_nonfinite"

        diag = np.abs(csr.diagonal())
        abs_csr = csr.copy()
        abs_csr.data = np.abs(abs_csr.data)
        row_sums = np.asarray(abs_csr.sum(axis=1)).ravel()
        gershgorin_max = float(np.max(row_sums))

        try:
            lam_max = float(abs(eigsh(csr, k=1, which="LM", return_eigenvectors=False, tol=1e-4)[0]))
            lam_min = float(abs(eigsh(csr, k=1, which="SM", return_eigenvectors=False, tol=1e-4)[0]))
            kappa = float("inf") if lam_min <= 1e-15 else float(lam_max / lam_min)
            return kappa, "sparse_lanczos"
        except Exception:
            min_diag = float(np.min(diag[diag > 0])) if np.any(diag > 0) else 1e-15
            return float(gershgorin_max / max(min_diag, 1e-15)), "sparse_gershgorin_bound"

    @staticmethod
    def analyze_spectral_gaps(
        eigenvalues: Sequence[float],
        near_degeneracy_tol: float = 1e-5
    ) -> tuple:
        """Computes adjacent spectral gaps and flags near-degenerate level pairs."""
        e_arr = np.sort(np.asarray(eigenvalues, dtype=np.float64).ravel())
        if e_arr.size < 2:
            return [], None, []

        gaps = [float(g) for g in np.diff(e_arr)]
        min_gap = float(np.min(gaps))
        near_pairs: List[List[int]] = [
            [i, i + 1] for i, g in enumerate(gaps) if g <= near_degeneracy_tol
        ]
        return gaps, min_gap, near_pairs

    @classmethod
    def analyze_operator(
        cls,
        matrix: Union[np.ndarray, sparse.spmatrix],
        eigenvalues: Optional[Sequence[float]] = None,
        condition_warn: float = 1e8,
        near_degeneracy_tol: float = 1e-5
    ) -> StabilityDiagnosticsReport:
        """Runs comprehensive numerical stability diagnostics on a Hamiltonian/operator."""
        n = int(matrix.shape[0])
        data = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()

        has_nonfinite = bool(not np.all(np.isfinite(data)))
        nonzero = np.abs(data[np.isfinite(data) & (data != 0)])
        has_underflow = bool(nonzero.size > 0 and float(np.min(nonzero)) < 1e-300)

        # Cancellation risk: extreme dynamic range (> 1e12) between non-zero entries
        dynamic_range = (
            float(np.max(nonzero) / np.min(nonzero))
            if nonzero.size > 0 and float(np.min(nonzero)) > 0.0
            else 1.0
        )
        cancellation_risk = dynamic_range > 1e12

        kappa, method = cls.estimate_condition_number(matrix)
        is_ill = (not math.isfinite(kappa)) or (kappa >= condition_warn)

        warnings: List[str] = []
        if has_nonfinite:
            warnings.append("Operator contains NaN or Inf values (overflow/invalid evaluation).")
        if has_underflow:
            warnings.append("Operator contains subnormal entries (< 1e-300); underflow risk detected.")
        if cancellation_risk:
            warnings.append(
                f"Large entry dynamic range ({dynamic_range:.2e} > 1e12) poses floating-point cancellation risk."
            )
        if is_ill:
            warnings.append(f"High condition number estimate ({kappa:.2e} >= {condition_warn:.2e}).")

        gaps: List[float] = []
        min_gap: Optional[float] = None
        near_pairs: List[List[int]] = []
        if eigenvalues is not None and len(eigenvalues) >= 2:
            gaps, min_gap, near_pairs = cls.analyze_spectral_gaps(
                eigenvalues, near_degeneracy_tol=near_degeneracy_tol
            )
            if near_pairs:
                warnings.append(
                    f"Near-degenerate eigenvalues detected at pairs {near_pairs} "
                    f"(min gap = {min_gap:.2e} <= {near_degeneracy_tol:.2e})."
                )

        return StabilityDiagnosticsReport(
            matrix_dimension=n,
            condition_number_estimate=float(kappa),
            condition_estimation_method=method,
            is_ill_conditioned=is_ill,
            spectral_gaps=gaps,
            min_spectral_gap=min_gap,
            near_degenerate_pairs=near_pairs,
            has_overflow_or_nan=has_nonfinite,
            has_underflow_risk=has_underflow,
            cancellation_risk_detected=cancellation_risk,
            warnings=warnings
        )


class NumericalDiagnosticsEngine:
    """
    Performs floating-point precision sensitivity audits (float64 vs. float32)
    and array-level overflow/underflow/cancellation checks without modifying user inputs.
    """

    @staticmethod
    def analyze_precision_sensitivity(
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        num_eigenvalues: int = 4,
        warning_threshold: float = 1e-4
    ) -> PrecisionSensitivityReport:
        """
        Compares lowest eigenvalues computed in float64 vs. float32 on a defensive copy
        of `hamiltonian` to quantify precision loss without altering caller precision.
        """
        h64 = (
            hamiltonian.toarray().astype(np.complex128 if np.iscomplexobj(hamiltonian) else np.float64)
            if sparse.issparse(hamiltonian)
            else np.array(hamiltonian, dtype=np.complex128 if np.iscomplexobj(hamiltonian) else np.float64, copy=True)
        )
        k = min(int(num_eigenvalues), h64.shape[0])
        h32 = h64.astype(np.complex64 if np.iscomplexobj(h64) else np.float32)

        e64 = linalg.eigvalsh(0.5 * (h64 + np.conj(h64.T)))[:k].astype(np.float64)
        e32 = linalg.eigvalsh(0.5 * (h32 + np.conj(h32.T)))[:k].astype(np.float64)

        diffs = np.abs(e64 - e32)
        max_abs = float(np.max(diffs))
        denom = np.abs(e64)
        valid = denom > 1e-12
        max_rel: Optional[float] = float(np.max(diffs[valid] / denom[valid])) if np.any(valid) else None
        warn = max_abs > warning_threshold

        note = (
            f"Max |E_f64 - E_f32| = {max_abs:.2e}; float32 exhibits significant precision loss."
            if warn
            else f"Max |E_f64 - E_f32| = {max_abs:.2e}; eigenvalues are insensitive to single precision."
        )

        return PrecisionSensitivityReport(
            num_states_compared=k,
            energies_float64=[float(e) for e in e64],
            energies_float32=[float(e) for e in e32],
            max_abs_difference=max_abs,
            max_rel_difference=max_rel,
            precision_loss_warning=warn,
            notes=note
        )

    @staticmethod
    def diagnose_array(array: np.ndarray, name: str = "array") -> Dict[str, Any]:
        """Inspects an array for NaN, Inf, subnormal underflow, and large dynamic range."""
        arr = np.asarray(array)
        non_finite = int(np.sum(~np.isfinite(arr)))
        finite = arr[np.isfinite(arr)]
        mags = np.abs(finite)
        nz = mags[mags > 0]
        min_nz = float(np.min(nz)) if nz.size > 0 else 0.0
        max_nz = float(np.max(nz)) if nz.size > 0 else 0.0
        dyn = float(max_nz / min_nz) if min_nz > 0 else 1.0
        return {
            "name": name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "non_finite_count": non_finite,
            "min_nonzero_magnitude": min_nz,
            "max_magnitude": max_nz,
            "dynamic_range": dyn,
            "underflow_risk": bool(nz.size > 0 and min_nz < 1e-300),
            "cancellation_risk": bool(dyn > 1e12)
        }
