import math
from typing import Literal, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from schrodinger.quantum_info.density_matrix import (
    DensityMatrix,
    DensityMatrixValidationResult,
    QuantumStateValidator
)


KB_SI: float = 1.380649e-23        # J / K (exact 2019 SI)
HBAR_SI: float = 1.054571817e-34   # J * s


class ThermalConstants:
    """Unit-aware Boltzmann constant and inverse temperature utilities."""

    @staticmethod
    def boltzmann_constant(
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> float:
        if k_b is not None:
            if not math.isfinite(k_b) or k_b <= 0.0:
                raise ValueError(f"Boltzmann constant k_b must be finite and strictly positive. Received: {k_b}")
            return float(k_b)
        if unit_system == "dimensionless":
            return 1.0
        if unit_system == "si":
            return KB_SI
        raise ValueError("unit_system must be 'dimensionless' or 'si'.")

    @staticmethod
    def inverse_temperature(
        temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> float:
        """
        Computes inverse temperature beta = 1 / (k_B * T).
        Returns +inf for exact zero temperature (T == 0.0).
        """
        if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"Temperature must be finite and >= 0. Received: {temperature}")
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        if temperature == 0.0:
            return float("inf")
        return float(1.0 / (kb_val * temperature))

    @staticmethod
    def temperature_from_beta(
        beta: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> float:
        if isinstance(beta, bool) or math.isnan(beta) or beta < 0.0:
            raise ValueError(f"Inverse temperature beta must be >= 0. Received: {beta}")
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        if math.isinf(beta):
            return 0.0
        if beta == 0.0:
            return float("inf")
        return float(1.0 / (kb_val * beta))


def stable_boltzmann_weights(
    energies: np.ndarray,
    beta: float,
    ground_degeneracy_tol: float = 1e-12
) -> Tuple[np.ndarray, float, float]:
    """
    Computes normalized canonical Boltzmann probabilities p_n = exp(-beta * E_n) / Z
    together with (log_Z, log_Z_shifted) using overflow-safe shifted log-sum-exp.

    Handles exact beta = +inf (T = 0) and beta = 0 (T = +inf) cleanly.
    """
    e_arr = np.asarray(energies, dtype=np.float64).ravel()
    if e_arr.size == 0 or not np.all(np.isfinite(e_arr)):
        raise ValueError("energies must be a non-empty array of finite real values.")
    if math.isnan(beta) or beta < 0.0:
        raise ValueError(f"Inverse temperature beta must be >= 0. Received: {beta}")

    e0 = float(np.min(e_arr))
    if math.isinf(beta):
        ground_mask = np.abs(e_arr - e0) <= ground_degeneracy_tol
        g0 = int(np.sum(ground_mask))
        probs = np.where(ground_mask, 1.0 / float(g0), 0.0)
        log_z_shifted = math.log(float(g0))
        return probs, float("-inf") if e0 > 0 else (float("inf") if e0 < 0 else log_z_shifted), log_z_shifted

    if beta == 0.0:
        n = float(e_arr.size)
        probs = np.full(e_arr.size, 1.0 / n, dtype=np.float64)
        log_z = math.log(n)
        return probs, log_z, log_z

    # Shifted exponents <= 0 -> strictly overflow-free
    shifted = -beta * (e_arr - e0)
    # Clip extreme underflow only for exp; log-sum-exp remains exact because max(shifted) == 0
    exp_shifted = np.exp(np.maximum(shifted, -745.0))
    sum_exp = float(np.sum(exp_shifted))
    log_z_shifted = math.log(sum_exp)
    log_z = -beta * e0 + log_z_shifted
    probs = exp_shifted / sum_exp
    return probs, float(log_z), float(log_z_shifted)


class ThermalDensityMatrix:
    """
    Represents a canonical thermal quantum state:
        rho(beta) = exp(-beta * H) / Z
    Backed by Milestone 18's validated `DensityMatrix` so all quantum information
    and validation routines are reused without duplication.
    """

    def __init__(
        self,
        density_matrix: DensityMatrix,
        temperature: float,
        beta: float,
        energies: np.ndarray,
        probabilities: np.ndarray,
        log_partition_function: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        is_truncated: bool = False,
        full_dimension: Optional[int] = None
    ):
        QuantumStateValidator.assert_valid(density_matrix)
        self._density_matrix = density_matrix
        self.temperature = float(temperature)
        self.beta = float(beta)
        self.energies = np.asarray(energies, dtype=np.float64)
        self.probabilities = np.asarray(probabilities, dtype=np.float64)
        self.log_partition_function = float(log_partition_function)
        self.unit_system = unit_system
        self.k_b = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        self.is_truncated = bool(is_truncated)
        self.full_dimension = int(full_dimension) if full_dimension is not None else density_matrix.dimension

    @property
    def density_matrix(self) -> DensityMatrix:
        """Returns the underlying validated Milestone 18 DensityMatrix."""
        return self._density_matrix

    @property
    def matrix(self) -> np.ndarray:
        return self._density_matrix.matrix

    @property
    def dimension(self) -> int:
        return self._density_matrix.dimension

    @property
    def trace(self) -> complex:
        return self._density_matrix.trace

    @property
    def partition_function(self) -> float:
        """Returns Z = exp(ln Z), or +inf if ln Z exceeds float64 exponent range."""
        if math.isinf(self.log_partition_function):
            return float("inf") if self.log_partition_function > 0 else 0.0
        if self.log_partition_function > 709.0:
            return float("inf")
        if self.log_partition_function < -745.0:
            return 0.0
        return float(math.exp(self.log_partition_function))

    def validate(
        self,
        hermitian_tolerance: float = 1e-10,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ) -> DensityMatrixValidationResult:
        return self._density_matrix.validate(
            hermitian_tolerance=hermitian_tolerance,
            psd_tolerance=psd_tolerance,
            trace_tolerance=trace_tolerance
        )

    def to_density_matrix(self) -> DensityMatrix:
        return self._density_matrix.copy()

    @classmethod
    def from_eigenbasis(
        cls,
        energies: Sequence[float],
        eigenvectors: Optional[np.ndarray] = None,
        temperature: Optional[float] = None,
        beta: Optional[float] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        subsystem_dims: Optional[Sequence[int]] = None,
        is_truncated: bool = False,
        full_dimension: Optional[int] = None,
        hermitian_tolerance: float = 1e-10,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ) -> "ThermalDensityMatrix":
        """
        Builds rho(beta) = sum_n p_n |psi_n><psi_n| directly from eigenvalues (and optional eigenvectors).
        If `eigenvectors` is None, constructs rho in the energy eigenbasis (diagonal).
        """
        if (temperature is None) == (beta is None):
            raise ValueError("Specify exactly one of `temperature` or `beta`.")

        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        if temperature is not None:
            beta_val = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)
            temp_val = float(temperature)
        else:
            beta_val = float(beta)  # type: ignore[arg-type]
            temp_val = ThermalConstants.temperature_from_beta(beta_val, unit_system=unit_system, k_b=kb_val)

        e_arr = np.asarray(energies, dtype=np.float64).ravel()
        order = np.argsort(e_arr)
        e_sorted = e_arr[order]
        probs, log_z, _ = stable_boltzmann_weights(e_sorted, beta_val)

        if eigenvectors is None:
            rho_mat = np.diag(probs.astype(np.complex128))
            full_dim = e_sorted.size if full_dimension is None else full_dimension
        else:
            vecs = np.asarray(eigenvectors, dtype=np.complex128)
            if vecs.ndim != 2 or vecs.shape[1] != e_arr.size:
                raise ValueError(
                    f"eigenvectors shape {vecs.shape} incompatible with {e_arr.size} eigenvalues."
                )
            vecs_sorted = vecs[:, order]
            rho_mat = (vecs_sorted * probs[np.newaxis, :]) @ np.conj(vecs_sorted.T)
            rho_mat = 0.5 * (rho_mat + np.conj(rho_mat.T))
            full_dim = vecs.shape[0] if full_dimension is None else full_dimension

        dm = DensityMatrix(
            rho_mat,
            subsystem_dims=subsystem_dims,
            validate=True,
            hermitian_tolerance=hermitian_tolerance,
            psd_tolerance=psd_tolerance,
            trace_tolerance=trace_tolerance
        )
        return cls(
            density_matrix=dm,
            temperature=temp_val,
            beta=beta_val,
            energies=e_sorted,
            probabilities=probs,
            log_partition_function=log_z,
            unit_system=unit_system,
            k_b=kb_val,
            is_truncated=is_truncated,
            full_dimension=full_dim
        )

    @classmethod
    def from_hamiltonian(
        cls,
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        temperature: Optional[float] = None,
        beta: Optional[float] = None,
        num_eigenvalues: Optional[int] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        subsystem_dims: Optional[Sequence[int]] = None,
        hermitian_tolerance: float = 1e-8,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ) -> "ThermalDensityMatrix":
        """
        Constructs rho(beta) = exp(-beta * H) / Z from a dense or sparse Hermitian Hamiltonian.
        For large sparse Hamiltonians, pass `num_eigenvalues` to compute the truncated lowest-k
        thermal density matrix without dense O(N^3) diagonalization.
        """
        if hamiltonian.ndim != 2 or hamiltonian.shape[0] != hamiltonian.shape[1] or hamiltonian.shape[0] < 1:
            raise ValueError(f"Hamiltonian must be non-empty square 2D. Received shape: {hamiltonian.shape}")

        dim = int(hamiltonian.shape[0])
        is_herm, dev = HermiticityAnalyzer(tolerance=hermitian_tolerance).is_hermitian(hamiltonian)
        if not is_herm:
            raise ValueError(
                f"Hamiltonian is not Hermitian: max |H - H^dagger| = {dev:.2e} > {hermitian_tolerance:.2e}."
            )

        use_sparse = sparse.issparse(hamiltonian) and num_eigenvalues is not None and num_eigenvalues < dim - 1
        if use_sparse:
            k = int(num_eigenvalues)  # type: ignore[arg-type]
            if k < 1:
                raise ValueError("num_eigenvalues must be >= 1.")
            vals, vecs = eigsh(hamiltonian, k=k, which="SA")
            order = np.argsort(vals)
            vals = np.asarray(vals[order], dtype=np.float64)
            vecs = np.asarray(vecs[:, order], dtype=np.complex128)
            is_truncated = k < dim
        else:
            h_dense = (
                hamiltonian.toarray().astype(np.complex128)
                if sparse.issparse(hamiltonian)
                else np.asarray(hamiltonian, dtype=np.complex128)
            )
            if not np.all(np.isfinite(h_dense)):
                raise ValueError("Hamiltonian contains NaN or Inf values.")
            h_sym = 0.5 * (h_dense + np.conj(h_dense.T))
            vals, vecs = linalg.eigh(h_sym)
            if num_eigenvalues is not None and num_eigenvalues < dim:
                k = int(num_eigenvalues)
                if k < 1:
                    raise ValueError("num_eigenvalues must be >= 1.")
                vals = vals[:k]
                vecs = vecs[:, :k]
                is_truncated = True
            else:
                is_truncated = False

        return cls.from_eigenbasis(
            energies=vals,
            eigenvectors=vecs,
            temperature=temperature,
            beta=beta,
            unit_system=unit_system,
            k_b=k_b,
            subsystem_dims=subsystem_dims,
            is_truncated=is_truncated,
            full_dimension=dim,
            hermitian_tolerance=max(hermitian_tolerance, 1e-10),
            psd_tolerance=psd_tolerance,
            trace_tolerance=trace_tolerance
        )
