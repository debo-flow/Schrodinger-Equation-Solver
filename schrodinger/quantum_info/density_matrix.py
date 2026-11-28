import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import linalg, sparse
from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.wavefunctions.wavefunction import Wavefunction
from schrodinger.coupled.multi_wavefunction import MultiComponentWavefunction


@dataclass
class DensityMatrixValidationResult:
    """Explicit physical validation diagnostics for a density matrix."""
    dimension: int
    is_finite: bool
    is_hermitian: bool
    hermiticity_error: float
    is_positive_semidefinite: bool
    min_eigenvalue: float
    has_unit_trace: bool
    trace_real: float
    trace_imag: float
    trace_error: float
    is_valid: bool
    violations: List[str]


class QuantumStateValidator:
    """
    Validates the three fundamental physical postulates of a density matrix:
      1. Hermiticity: rho == rho^dagger
      2. Positive semidefiniteness: min eigenvalue >= -psd_tolerance
      3. Unit trace: Tr(rho) == 1
    Never silently modifies invalid physical states.
    """

    @staticmethod
    def validate_array(
        matrix: np.ndarray,
        hermitian_tolerance: float = 1e-10,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ) -> DensityMatrixValidationResult:
        arr = np.asarray(matrix, dtype=np.complex128)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
            raise ValueError(f"Density matrix must be a non-empty square 2D array. Received shape: {arr.shape}")

        dim = int(arr.shape[0])
        violations: List[str] = []

        is_finite = bool(np.all(np.isfinite(arr)))
        if not is_finite:
            violations.append("Density matrix contains NaN or Inf entries.")
            return DensityMatrixValidationResult(
                dimension=dim,
                is_finite=False,
                is_hermitian=False,
                hermiticity_error=float("inf"),
                is_positive_semidefinite=False,
                min_eigenvalue=float("nan"),
                has_unit_trace=False,
                trace_real=float("nan"),
                trace_imag=float("nan"),
                trace_error=float("inf"),
                is_valid=False,
                violations=violations
            )

        herm_err = float(np.max(np.abs(arr - np.conj(arr.T))))
        is_herm = herm_err <= hermitian_tolerance
        if not is_herm:
            violations.append(
                f"Hermiticity violated: max |rho - rho^dagger| = {herm_err:.2e} > {hermitian_tolerance:.2e}."
            )

        tr = complex(np.trace(arr))
        tr_err = float(abs(tr - 1.0))
        has_unit_trace = tr_err <= trace_tolerance
        if not has_unit_trace:
            violations.append(
                f"Unit trace violated: Tr(rho) = {tr.real:.8f}{tr.imag:+.2e}j (|Tr - 1| = {tr_err:.2e})."
            )

        if is_herm:
            sym = 0.5 * (arr + np.conj(arr.T))
            eigs = linalg.eigvalsh(sym)
            min_eig = float(eigs[0])
        else:
            raw_eigs = linalg.eigvals(arr)
            min_eig = float(np.min(np.real(raw_eigs)))

        is_psd = min_eig >= -psd_tolerance
        if not is_psd:
            violations.append(
                f"Positive semidefiniteness violated: min eigenvalue = {min_eig:.2e} < -{psd_tolerance:.2e}."
            )

        return DensityMatrixValidationResult(
            dimension=dim,
            is_finite=True,
            is_hermitian=is_herm,
            hermiticity_error=herm_err,
            is_positive_semidefinite=is_psd,
            min_eigenvalue=min_eig,
            has_unit_trace=has_unit_trace,
            trace_real=float(tr.real),
            trace_imag=float(tr.imag),
            trace_error=tr_err,
            is_valid=(len(violations) == 0),
            violations=violations
        )

    @classmethod
    def validate(
        cls,
        rho: "DensityMatrix",
        hermitian_tolerance: float = 1e-10,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ) -> DensityMatrixValidationResult:
        return cls.validate_array(
            rho.matrix,
            hermitian_tolerance=hermitian_tolerance,
            psd_tolerance=psd_tolerance,
            trace_tolerance=trace_tolerance
        )

    @classmethod
    def assert_valid(
        cls,
        rho: "DensityMatrix",
        hermitian_tolerance: float = 1e-10,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ) -> DensityMatrixValidationResult:
        report = cls.validate(
            rho,
            hermitian_tolerance=hermitian_tolerance,
            psd_tolerance=psd_tolerance,
            trace_tolerance=trace_tolerance
        )
        if not report.is_valid:
            raise ValueError("Invalid density matrix: " + " | ".join(report.violations))
        return report


class DensityMatrix:
    """
    Represents a finite-dimensional or discretized quantum density operator rho in C^(d x d).
    Enforces Hermiticity, positive semidefiniteness, and unit trace when `validate=True`.
    """

    def __init__(
        self,
        matrix: Union[np.ndarray, Sequence[Sequence[complex]], sparse.spmatrix],
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None,
        validate: bool = True,
        hermitian_tolerance: float = 1e-10,
        psd_tolerance: float = 1e-10,
        trace_tolerance: float = 1e-8
    ):
        if sparse.issparse(matrix):
            arr = matrix.toarray().astype(np.complex128)
        else:
            arr = np.array(matrix, dtype=np.complex128, copy=True)

        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
            raise ValueError(f"DensityMatrix requires a non-empty square 2D matrix. Received shape: {arr.shape}")

        dim = int(arr.shape[0])
        if subsystem_dims is not None:
            dims_tuple = tuple(int(d) for d in subsystem_dims)
            if any(d < 1 for d in dims_tuple):
                raise ValueError(f"All subsystem dimensions must be >= 1. Received: {dims_tuple}")
            if int(np.prod(dims_tuple)) != dim:
                raise ValueError(
                    f"Product of subsystem_dims {dims_tuple} ({int(np.prod(dims_tuple))}) "
                    f"does not match matrix dimension {dim}."
                )
            self._subsystem_dims: Optional[Tuple[int, ...]] = dims_tuple
        else:
            self._subsystem_dims = None

        self._matrix = arr
        self._grid = grid
        self._hermitian_tolerance = float(hermitian_tolerance)
        self._psd_tolerance = float(psd_tolerance)
        self._trace_tolerance = float(trace_tolerance)

        if validate:
            QuantumStateValidator.assert_valid(
                self,
                hermitian_tolerance=self._hermitian_tolerance,
                psd_tolerance=self._psd_tolerance,
                trace_tolerance=self._trace_tolerance
            )

    @property
    def matrix(self) -> np.ndarray:
        """Underlying complex128 density matrix array."""
        return self._matrix

    @property
    def dimension(self) -> int:
        return int(self._matrix.shape[0])

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.dimension, self.dimension)

    @property
    def subsystem_dims(self) -> Optional[Tuple[int, ...]]:
        return self._subsystem_dims

    @property
    def grid(self) -> Optional[SpatialGrid]:
        return self._grid

    @property
    def trace(self) -> complex:
        return complex(np.trace(self._matrix))

    def validate(
        self,
        hermitian_tolerance: Optional[float] = None,
        psd_tolerance: Optional[float] = None,
        trace_tolerance: Optional[float] = None
    ) -> DensityMatrixValidationResult:
        return QuantumStateValidator.validate(
            self,
            hermitian_tolerance=self._hermitian_tolerance if hermitian_tolerance is None else hermitian_tolerance,
            psd_tolerance=self._psd_tolerance if psd_tolerance is None else psd_tolerance,
            trace_tolerance=self._trace_tolerance if trace_tolerance is None else trace_tolerance
        )

    @property
    def is_valid(self) -> bool:
        return self.validate().is_valid

    def eigenvalues(self) -> np.ndarray:
        """Returns sorted real eigenvalues via a Hermitian eigensolver."""
        sym = 0.5 * (self._matrix + np.conj(self._matrix.T))
        return np.asarray(linalg.eigvalsh(sym), dtype=np.float64)

    def eigendecomposition(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (eigenvalues, eigenvectors) sorted in descending probability order
        such that rho = sum_k lambda_k |v_k><v_k|.
        """
        sym = 0.5 * (self._matrix + np.conj(self._matrix.T))
        vals, vecs = linalg.eigh(sym)
        order = np.argsort(vals)[::-1]
        return np.asarray(vals[order], dtype=np.float64), np.asarray(vecs[:, order], dtype=np.complex128)

    def copy(self) -> "DensityMatrix":
        return DensityMatrix(
            self._matrix,
            subsystem_dims=self._subsystem_dims,
            grid=self._grid,
            validate=False,
            hermitian_tolerance=self._hermitian_tolerance,
            psd_tolerance=self._psd_tolerance,
            trace_tolerance=self._trace_tolerance
        )

    def tensor_product(self, other: "DensityMatrix") -> "DensityMatrix":
        """Constructs composite density matrix rho_A (x) rho_B."""
        if not isinstance(other, DensityMatrix):
            raise TypeError(f"Expected DensityMatrix. Received: {type(other)}")
        QuantumStateValidator.assert_valid(self)
        QuantumStateValidator.assert_valid(other)

        dims_a = self._subsystem_dims if self._subsystem_dims is not None else (self.dimension,)
        dims_b = other._subsystem_dims if other._subsystem_dims is not None else (other.dimension,)
        kron_mat = np.kron(self._matrix, other._matrix)
        return DensityMatrix(kron_mat, subsystem_dims=dims_a + dims_b, validate=True)

    def __add__(self, other: "DensityMatrix") -> "DensityMatrix":
        if not isinstance(other, DensityMatrix):
            return NotImplemented
        if self.dimension != other.dimension:
            raise ValueError(f"Dimension mismatch in addition: {self.dimension} != {other.dimension}.")
        dims = self._subsystem_dims if self._subsystem_dims == other._subsystem_dims else None
        return DensityMatrix(self._matrix + other._matrix, subsystem_dims=dims, grid=self._grid, validate=False)

    def __sub__(self, other: "DensityMatrix") -> "DensityMatrix":
        if not isinstance(other, DensityMatrix):
            return NotImplemented
        if self.dimension != other.dimension:
            raise ValueError(f"Dimension mismatch in subtraction: {self.dimension} != {other.dimension}.")
        dims = self._subsystem_dims if self._subsystem_dims == other._subsystem_dims else None
        return DensityMatrix(self._matrix - other._matrix, subsystem_dims=dims, grid=self._grid, validate=False)

    def __mul__(self, scalar: Union[int, float, complex]) -> "DensityMatrix":
        if isinstance(scalar, bool) or not isinstance(scalar, (int, float, complex, np.number)):
            return NotImplemented
        if not np.isfinite(scalar):
            raise ValueError(f"Scalar multiplier must be finite. Received: {scalar}")
        return DensityMatrix(
            scalar * self._matrix,
            subsystem_dims=self._subsystem_dims,
            grid=self._grid,
            validate=False
        )

    def __rmul__(self, scalar: Union[int, float, complex]) -> "DensityMatrix":
        return self.__mul__(scalar)

    @classmethod
    def from_state_vector(
        cls,
        state_vector: Sequence[complex],
        normalize: bool = True,
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None
    ) -> "DensityMatrix":
        """Constructs pure-state density matrix rho = |psi><psi|."""
        ket = np.asarray(state_vector, dtype=np.complex128).ravel()
        if ket.size == 0 or not np.all(np.isfinite(ket)):
            raise ValueError("State vector must be non-empty and strictly finite.")
        norm = float(np.linalg.norm(ket))
        if norm <= 1e-15:
            raise ValueError("State vector cannot have zero norm.")
        if normalize:
            ket = ket / norm
        elif abs(norm - 1.0) > 1e-6:
            raise ValueError(f"State vector is not normalized (||psi|| = {norm:.6f}).")
        mat = np.outer(ket, np.conj(ket))
        return cls(mat, subsystem_dims=subsystem_dims, grid=grid, validate=True)

    @classmethod
    def from_ensemble(
        cls,
        state_vectors: Sequence[Sequence[complex]],
        probabilities: Sequence[float],
        normalize_states: bool = True,
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None,
        prob_tolerance: float = 1e-8
    ) -> "DensityMatrix":
        """Constructs mixed-state density matrix rho = sum_i p_i |psi_i><psi_i|."""
        if not state_vectors:
            raise ValueError("Ensemble must contain at least one state.")
        if len(state_vectors) != len(probabilities):
            raise ValueError(
                f"Number of states ({len(state_vectors)}) must match probabilities ({len(probabilities)})."
            )

        probs = np.asarray(probabilities, dtype=np.float64)
        if not np.all(np.isfinite(probs)):
            raise ValueError("Ensemble probabilities must be finite real numbers.")
        if np.any(probs < -prob_tolerance):
            raise ValueError("Ensemble probabilities must be non-negative.")
        if abs(float(np.sum(probs)) - 1.0) > prob_tolerance:
            raise ValueError(f"Ensemble probabilities must sum to 1.0 (sum = {float(np.sum(probs)):.8f}).")

        first_ket = np.asarray(state_vectors[0], dtype=np.complex128).ravel()
        dim = first_ket.size
        rho_mat = np.zeros((dim, dim), dtype=np.complex128)

        for p_i, raw_ket in zip(probs, state_vectors):
            ket = np.asarray(raw_ket, dtype=np.complex128).ravel()
            if ket.size != dim:
                raise ValueError(f"Inconsistent state vector dimension: {ket.size} != {dim}.")
            if not np.all(np.isfinite(ket)):
                raise ValueError("Ensemble state vector contains non-finite values.")
            norm = float(np.linalg.norm(ket))
            if norm <= 1e-15:
                raise ValueError("Ensemble state vector cannot have zero norm.")
            if normalize_states:
                ket = ket / norm
            elif abs(norm - 1.0) > 1e-6:
                raise ValueError(f"Ensemble state vector is not normalized (||psi|| = {norm:.6f}).")
            rho_mat += float(max(0.0, p_i)) * np.outer(ket, np.conj(ket))

        return cls(rho_mat, subsystem_dims=subsystem_dims, grid=grid, validate=True)

    @classmethod
    def convex_combination(
        cls,
        density_matrices: Sequence["DensityMatrix"],
        weights: Sequence[float],
        prob_tolerance: float = 1e-8
    ) -> "DensityMatrix":
        """Constructs valid convex mixture rho = sum_i p_i rho_i."""
        if not density_matrices:
            raise ValueError("convex_combination requires at least one DensityMatrix.")
        if len(density_matrices) != len(weights):
            raise ValueError("Number of density matrices must match number of weights.")

        w_arr = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < -prob_tolerance):
            raise ValueError("Weights must be finite and non-negative.")
        if abs(float(np.sum(w_arr)) - 1.0) > prob_tolerance:
            raise ValueError(f"Weights must sum to 1.0 (sum = {float(np.sum(w_arr)):.8f}).")

        base = density_matrices[0]
        total = np.zeros((base.dimension, base.dimension), dtype=np.complex128)
        for w, dm in zip(w_arr, density_matrices):
            QuantumStateValidator.assert_valid(dm)
            if dm.dimension != base.dimension:
                raise ValueError("All DensityMatrix objects in convex_combination must have equal dimension.")
            total += float(max(0.0, w)) * dm.matrix

        return cls(total, subsystem_dims=base.subsystem_dims, grid=base.grid, validate=True)

    @classmethod
    def from_wavefunction(
        cls,
        wf: Wavefunction,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False
    ) -> "DensityMatrix":
        """
        Constructs a discrete pure-state DensityMatrix from a continuous spatial Wavefunction.
        The discrete ket v = psi / ||psi||_2 guarantees exact unit trace Tr(rho) = 1.
        """
        psi_slice = wf.psi[1:-1] if interior_only else wf.psi
        target_grid = grid if grid is not None else SpatialGrid(float(wf.x[0]), float(wf.x[-1]), len(wf.x))
        return cls.from_state_vector(psi_slice, normalize=True, grid=target_grid)

    @classmethod
    def from_multi_component(
        cls,
        state: MultiComponentWavefunction,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False
    ) -> "DensityMatrix":
        """
        Constructs a composite pure-state DensityMatrix from a Milestone 16
        MultiComponentWavefunction with subsystem_dims = (num_channels, num_spatial_points),
        enabling partial trace over spatial degrees of freedom to extract the reduced
        N x N channel density matrix.
        """
        comp_slice = state.components[:, 1:-1] if interior_only else state.components
        n_ch, n_pts = comp_slice.shape
        target_grid = grid if grid is not None else SpatialGrid(float(state.x[0]), float(state.x[-1]), len(state.x))
        return cls.from_state_vector(
            comp_slice.reshape(-1),
            normalize=True,
            subsystem_dims=(n_ch, n_pts),
            grid=target_grid
        )

    @classmethod
    def maximally_mixed(
        cls,
        dimension: int,
        subsystem_dims: Optional[Sequence[int]] = None
    ) -> "DensityMatrix":
        """Constructs the maximally mixed state rho = I / d."""
        if not isinstance(dimension, (int, np.integer)) or dimension < 1:
            raise ValueError(f"dimension must be >= 1. Received: {dimension}")
        mat = np.eye(int(dimension), dtype=np.complex128) / float(dimension)
        return cls(mat, subsystem_dims=subsystem_dims, validate=True)


class DensityMatrixBuilder:
    """
    Factory engine for building physical DensityMatrix objects from pure states,
    weighted ensembles, wavefunctions, coupled multi-component states, or thermal
    Gibbs ensembles.
    """

    @staticmethod
    def pure_state(
        state: Union[Sequence[complex], Wavefunction, MultiComponentWavefunction],
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False
    ) -> DensityMatrix:
        if isinstance(state, Wavefunction):
            return DensityMatrix.from_wavefunction(state, grid=grid, interior_only=interior_only)
        if isinstance(state, MultiComponentWavefunction):
            return DensityMatrix.from_multi_component(state, grid=grid, interior_only=interior_only)
        return DensityMatrix.from_state_vector(state, normalize=True, subsystem_dims=subsystem_dims, grid=grid)

    @staticmethod
    def mixed_ensemble(
        states: Sequence[Union[Sequence[complex], Wavefunction, MultiComponentWavefunction]],
        probabilities: Sequence[float],
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False
    ) -> DensityMatrix:
        if not states:
            raise ValueError("states must be non-empty.")
        if isinstance(states[0], Wavefunction):
            dms = [
                DensityMatrix.from_wavefunction(s, grid=grid, interior_only=interior_only)  # type: ignore[arg-type]
                for s in states
            ]
            return DensityMatrix.convex_combination(dms, probabilities)
        if isinstance(states[0], MultiComponentWavefunction):
            dms = [
                DensityMatrix.from_multi_component(s, grid=grid, interior_only=interior_only)  # type: ignore[arg-type]
                for s in states
            ]
            return DensityMatrix.convex_combination(dms, probabilities)
        return DensityMatrix.from_ensemble(
            states, probabilities, subsystem_dims=subsystem_dims, grid=grid  # type: ignore[arg-type]
        )

    @staticmethod
    def thermal_state(
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        beta: float,
        subsystem_dims: Optional[Sequence[int]] = None
    ) -> DensityMatrix:
        """
        Constructs the canonical Gibbs thermal density matrix:
            rho(beta) = exp(-beta * H) / Tr(exp(-beta * H))
        using overflow-safe eigenvalue shifting.
        """
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"Inverse temperature beta must be finite and >= 0. Received: {beta}")
        h_dense = hamiltonian.toarray() if sparse.issparse(hamiltonian) else np.asarray(hamiltonian, dtype=np.complex128)
        if h_dense.ndim != 2 or h_dense.shape[0] != h_dense.shape[1]:
            raise ValueError("Hamiltonian must be a square 2D matrix.")
        if np.max(np.abs(h_dense - np.conj(h_dense.T))) > 1e-9:
            raise ValueError("Hamiltonian must be Hermitian to construct a thermal state.")

        h_sym = 0.5 * (h_dense + np.conj(h_dense.T))
        vals, vecs = linalg.eigh(h_sym)
        shifted = -beta * (vals - vals[0])
        boltzmann = np.exp(np.clip(shifted, -700.0, 0.0))
        weights = boltzmann / np.sum(boltzmann)
        rho_mat = (vecs * weights[np.newaxis, :]) @ np.conj(vecs.T)
        return DensityMatrix(rho_mat, subsystem_dims=subsystem_dims, validate=True)
