"""
Matrix-free Fourier kinetic energy operator, periodic compatibility validator,
and Fourier-based spectral Hamiltonian.

Kinetic operator in Fourier space:
    T(k) = (hbar^2 * k^2) / (2 * m)

Hamiltonian application:
    H psi = F^{-1}[ T(k) * F(psi) ] + V(x) * psi
"""

from dataclasses import dataclass
import math
from typing import Callable, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.sparse.linalg import LinearOperator

from schrodinger.exceptions import (
    BoundaryConditionError,
    HamiltonianConstructionError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.logging_config import emit_numerical_warning
from schrodinger.potentials import Potential, InfiniteSquareWell, StepPotential
from .grid import FourierGrid, resolve_hbar
from .fft_engine import FourierTransformEngine


PotentialLike = Union[Potential, Callable[[np.ndarray], np.ndarray], np.ndarray]


@dataclass
class PeriodicCompatibilityReport:
    """Audit report checking whether a potential is compatible with periodic BCs."""
    compatible: bool
    boundary_value_jump: float
    relative_jump: float
    is_complex_potential: bool
    warnings: Tuple[str, ...]
    reason: str


class PeriodicCompatibilityValidator:
    """
    Validates potential compatibility with periodic Fourier spectral methods.
    Explicitly rejects hard-wall/step potentials and flags boundary discontinuities
    rather than silently treating non-periodic problems as periodic.
    """

    INCOMPATIBLE_CLASSES = (InfiniteSquareWell, StepPotential)

    @classmethod
    def inspect(
        cls,
        potential: PotentialLike,
        grid: FourierGrid,
        jump_tolerance: float = 1e-6,
        allow_complex: bool = False
    ) -> PeriodicCompatibilityReport:
        if isinstance(potential, cls.INCOMPATIBLE_CLASSES):
            return PeriodicCompatibilityReport(
                compatible=False,
                boundary_value_jump=float("inf"),
                relative_jump=float("inf"),
                is_complex_potential=False,
                warnings=(),
                reason=(
                    f"Potential '{potential.__class__.__name__}' is fundamentally incompatible with "
                    "periodic boundary conditions required by Fourier spectral methods."
                )
            )

        v_left_edge = cls.evaluate_potential(potential, np.array([grid.x_min], dtype=np.float64))[0]
        v_right_edge = cls.evaluate_potential(potential, np.array([grid.x_max], dtype=np.float64))[0]
        v_grid = cls.evaluate_potential(potential, grid.x)

        if not np.all(np.isfinite(v_grid)) or not (np.isfinite(v_left_edge) and np.isfinite(v_right_edge)):
            return PeriodicCompatibilityReport(
                compatible=False,
                boundary_value_jump=float("inf"),
                relative_jump=float("inf"),
                is_complex_potential=bool(np.iscomplexobj(v_grid)),
                warnings=(),
                reason="Potential evaluates to NaN or Inf on the periodic domain."
            )

        is_complex = bool(np.iscomplexobj(v_grid) and np.max(np.abs(np.imag(v_grid))) > 1e-14)
        if is_complex and not allow_complex:
            return PeriodicCompatibilityReport(
                compatible=False,
                boundary_value_jump=0.0,
                relative_jump=0.0,
                is_complex_potential=True,
                warnings=(),
                reason=(
                    "Complex-valued potentials break Hamiltonian Hermiticity and probability conservation. "
                    "Pass allow_complex_potential=True only for explicitly non-Hermitian absorbing/optical models."
                )
            )

        jump = float(abs(v_right_edge - v_left_edge))
        v_span = max(float(np.max(np.abs(v_grid))), 1.0)
        rel_jump = jump / v_span
        warns = []

        # Also inspect discrete first-derivative wrap-around continuity for non-array callables
        if not isinstance(potential, np.ndarray):
            eps = 1e-5 * grid.length
            dv_left = (
                cls.evaluate_potential(potential, np.array([grid.x_min + eps]))[0]
                - cls.evaluate_potential(potential, np.array([grid.x_min]))[0]
            ) / eps
            dv_right = (
                cls.evaluate_potential(potential, np.array([grid.x_max]))[0]
                - cls.evaluate_potential(potential, np.array([grid.x_max - eps]))[0]
            ) / eps
            dv_scale = max(abs(dv_left), abs(dv_right), 1.0)
            if abs(dv_right - dv_left) / dv_scale > 1e-2:
                warns.append(
                    f"Potential derivative has a kink across the periodic boundary (|Delta V'|={abs(dv_right - dv_left):.2e}); "
                    "convergence will degrade from exponential to algebraic."
                )

        if rel_jump > jump_tolerance:
            return PeriodicCompatibilityReport(
                compatible=False,
                boundary_value_jump=jump,
                relative_jump=rel_jump,
                is_complex_potential=is_complex,
                warnings=tuple(warns),
                reason=(
                    f"Potential is not periodic on [{grid.x_min}, {grid.x_max}): "
                    f"|V(x_max) - V(x_min)| = {jump:.3e} (relative jump {rel_jump:.3e} > {jump_tolerance:.1e}). "
                    "Use a periodic potential or explicitly opt into allow_nonperiodic_with_warning=True "
                    "for localized states whose tails vanish at the boundaries."
                )
            )

        return PeriodicCompatibilityReport(
            compatible=True,
            boundary_value_jump=jump,
            relative_jump=rel_jump,
            is_complex_potential=is_complex,
            warnings=tuple(warns),
            reason="Potential satisfies periodic boundary continuity."
        )

    @staticmethod
    def evaluate_potential(potential: PotentialLike, x: np.ndarray) -> np.ndarray:
        """Evaluates a Potential object, callable, or pre-sampled array on `x`."""
        if isinstance(potential, np.ndarray):
            if potential.shape != x.shape:
                # For boundary probe on pre-sampled arrays, approximate wrap-around endpoint with first/last
                if x.size == 1:
                    return np.array([potential[0] if x[0] <= 0 else potential[-1]])
                raise InvalidPotentialError(
                    f"Pre-sampled potential array shape {potential.shape} does not match grid shape {x.shape}."
                )
            return potential
        if isinstance(potential, Potential):
            if hasattr(potential, "evaluate"):
                return np.asarray(potential.evaluate(x))
            return np.asarray(potential(x))
        if callable(potential):
            return np.asarray(potential(x))
        raise InvalidPotentialError(f"Unsupported potential type: {type(potential)}.")


class FourierKineticOperator:
    """
    Matrix-free 1D kinetic energy operator in Fourier space:
        T(k) = (hbar^2 * k^2) / (2 * m).
    Avoids constructing dense matrices for FFT-based applications.
    """

    def __init__(
        self,
        grid: FourierGrid,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ):
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        self.grid = grid
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)

        k64 = grid.k.astype(np.float64)
        self._t_k = ((self.hbar ** 2) * (k64 ** 2) / (2.0 * self.mass)).astype(grid.real_dtype)
        self._t_k.setflags(write=False)

    @property
    def eigenvalues_k(self) -> np.ndarray:
        """Exact kinetic energy eigenvalues T(k) = hbar^2 k^2 / (2m) in FFT ordering."""
        return self._t_k

    def apply(self, psi: np.ndarray, axis: int = -1) -> np.ndarray:
        """Computes T psi = F^{-1}[ T(k) * F(psi) ] preserving real/complex structure."""
        arr = self.grid.validate_array(psi, axis=axis)
        hat = FourierTransformEngine.forward(arr, self.grid, axis=axis)
        shape = [1] * arr.ndim
        shape[axis] = self.grid.points
        res = FourierTransformEngine.inverse(hat * self._t_k.reshape(shape), self.grid, axis=axis)
        if np.isrealobj(arr):
            return res.real.astype(self.grid.real_dtype, copy=False)
        return res

    def expectation_value(self, psi: np.ndarray) -> float:
        """Computes <psi | T | psi> directly in Fourier space without an extra inverse FFT."""
        arr = self.grid.validate_array(psi)
        hat = FourierTransformEngine.forward(arr, self.grid, norm="ortho")
        # dx * sum(|psi|^2) == dx * sum(|hat_ortho|^2)
        val = self.grid.dx * float(np.sum(self._t_k * (np.abs(hat) ** 2)))
        norm_sq = self.grid.dx * float(np.sum(np.abs(arr) ** 2))
        if norm_sq <= 1e-15:
            raise HamiltonianConstructionError("Cannot compute kinetic expectation for zero wavefunction.")
        return float(val / norm_sq)

    def as_linear_operator(self, real_valued: bool = False) -> LinearOperator:
        """Exposes T as a matrix-free SciPy LinearOperator."""
        n = self.grid.points
        dtype = self.grid.real_dtype if real_valued else self.grid.complex_dtype
        fn = (lambda v: self.apply(np.asarray(v, dtype=self.grid.real_dtype))) if real_valued else self.apply
        return LinearOperator((n, n), matvec=fn, rmatvec=fn, dtype=dtype)

    def check_hermiticity(self, num_probes: int = 8, seed: int = 42) -> float:
        """Returns max |<u | T v> - <T u | v>| / (||u|| ||T v||) across complex random probes."""
        rng = np.random.default_rng(seed)
        max_err = 0.0
        for _ in range(num_probes):
            u = rng.standard_normal(self.grid.points) + 1j * rng.standard_normal(self.grid.points)
            v = rng.standard_normal(self.grid.points) + 1j * rng.standard_normal(self.grid.points)
            tu = self.apply(u)
            tv = self.apply(v)
            lhs = self.grid.inner_product(u, tv)
            rhs = self.grid.inner_product(tu, v)
            scale = max(self.grid.norm(u) * self.grid.norm(tv), 1e-15)
            max_err = max(max_err, abs(lhs - rhs) / scale)
        return float(max_err)


class SpectralHamiltonian:
    """
    Matrix-free Fourier spectral Hamiltonian H = T + V on a periodic FourierGrid.

    Supports:
      - Matrix-free O(N log N) application H psi = F^{-1}[T(k) F(psi)] + V(x) psi
      - Matrix-free SciPy LinearOperator for iterative eigensolvers
      - Fourier-Galerkin matrix construction in plane-wave basis (optional mode truncation)
      - Hermiticity validation for real-valued potentials
    """

    def __init__(
        self,
        grid: FourierGrid,
        potential: PotentialLike,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        strict_periodicity: bool = True,
        allow_nonperiodic_with_warning: bool = False,
        allow_complex_potential: bool = False,
        periodicity_tolerance: float = 1e-6
    ):
        self.grid = grid
        self.potential = potential
        self.kinetic = FourierKineticOperator(grid, mass=mass, unit_system=unit_system, hbar=hbar)
        self.mass = self.kinetic.mass
        self.hbar = self.kinetic.hbar
        self.unit_system = unit_system

        compat = PeriodicCompatibilityValidator.inspect(
            potential, grid, jump_tolerance=periodicity_tolerance, allow_complex=allow_complex_potential
        )
        self.compatibility_report = compat

        if not compat.compatible:
            if isinstance(potential, PeriodicCompatibilityValidator.INCOMPATIBLE_CLASSES):
                raise BoundaryConditionError(compat.reason)
            if compat.is_complex_potential and not allow_complex_potential:
                raise InvalidPotentialError(compat.reason)
            if strict_periodicity and not allow_nonperiodic_with_warning:
                raise BoundaryConditionError(compat.reason)
            emit_numerical_warning(
                f"Proceeding with non-periodic potential on FourierGrid: {compat.reason}"
            )
        else:
            for w in compat.warnings:
                emit_numerical_warning(w)

        v_raw = PeriodicCompatibilityValidator.evaluate_potential(potential, grid.x)
        if np.iscomplexobj(v_raw) and np.max(np.abs(v_raw.imag)) > 1e-14:
            self._is_hermitian_potential = False
            self._v_x = v_raw.astype(grid.complex_dtype, copy=True)
        else:
            self._is_hermitian_potential = True
            self._v_x = np.real(v_raw).astype(grid.real_dtype, copy=True)
        self._v_x.setflags(write=False)

    @property
    def potential_values(self) -> np.ndarray:
        return self._v_x

    @property
    def is_hermitian(self) -> bool:
        return self._is_hermitian_potential

    def apply(self, psi: np.ndarray, axis: int = -1) -> np.ndarray:
        """Matrix-free Hamiltonian action H psi = T psi + V(x) psi."""
        arr = self.grid.validate_array(psi, axis=axis)
        t_psi = self.kinetic.apply(arr, axis=axis)
        shape = [1] * arr.ndim
        shape[axis] = self.grid.points
        return t_psi + self._v_x.reshape(shape) * arr

    def expectation_value(self, psi: np.ndarray) -> complex:
        """Computes <psi | H | psi> / <psi | psi>."""
        arr = self.grid.validate_array(psi)
        norm_sq = self.grid.dx * float(np.sum(np.abs(arr) ** 2))
        if norm_sq <= 1e-15:
            raise HamiltonianConstructionError("Cannot evaluate Hamiltonian expectation for zero wavefunction.")
        h_psi = self.apply(arr)
        val = self.grid.inner_product(arr, h_psi) / norm_sq
        return float(val.real) if (self._is_hermitian_potential and abs(val.imag) < 1e-12 * max(1.0, abs(val.real))) else val

    def as_linear_operator(self, real_valued: Optional[bool] = None) -> LinearOperator:
        """
        Exposes H as a matrix-free SciPy LinearOperator.
        When the potential is real, H preserves real vectors so real_valued=True halves memory/cost.
        """
        use_real = self._is_hermitian_potential if real_valued is None else bool(real_valued)
        if use_real and not self._is_hermitian_potential:
            raise HamiltonianConstructionError("Complex potential cannot be wrapped as a real-valued LinearOperator.")
        n = self.grid.points
        dtype = self.grid.real_dtype if use_real else self.grid.complex_dtype

        def _matvec(v: np.ndarray) -> np.ndarray:
            vec = np.asarray(v, dtype=dtype)
            out = self.apply(vec)
            return out.real.astype(self.grid.real_dtype, copy=False) if use_real else out

        def _matmat(x: np.ndarray) -> np.ndarray:
            mat = np.asarray(x, dtype=dtype)
            out = self.apply(mat, axis=0)
            return out.real.astype(self.grid.real_dtype, copy=False) if use_real else out

        return LinearOperator((n, n), matvec=_matvec, rmatvec=_matvec, matmat=_matmat, dtype=dtype)

    def build_galerkin_matrix(self, num_modes: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Builds the Fourier-Galerkin Hamiltonian matrix in the orthonormal plane-wave
        basis phi_m(x) = (1/sqrt(L)) * exp(i k_m (x - x_min)):
            H_{ab} = T(k_a) delta_{ab} + (1/N) * FFT(V)[(idx_a - idx_b) mod N].

        If `num_modes < N`, projects onto the lowest `num_modes` Fourier modes (sorted by |k|).
        Returns (H_galerkin, selected_fft_indices).
        """
        n = self.grid.points
        if num_modes is None:
            m_count = n
        else:
            m_count = int(num_modes)
            if m_count < 1 or m_count > n:
                raise InvalidPhysicalParameterError(f"num_modes must lie in [1, {n}]. Received: {num_modes}.")

        if m_count > 1024:
            emit_numerical_warning(
                f"Constructing dense {m_count}x{m_count} Fourier-Galerkin matrix (~{16 * m_count * m_count / 1e6:.1f} MB). "
                "Prefer matrix-free iterative solvers for large N."
            )

        # Select lowest-|k| modes (deterministic tie-break by k value)
        order = np.lexsort((self.grid.k, np.abs(self.grid.k)))
        selected = order[:m_count]

        v_hat = np.fft.fft(self._v_x.astype(np.complex128)) / n
        diff_idx = (selected[:, None] - selected[None, :]) % n
        h_mat = v_hat[diff_idx].astype(self.grid.complex_dtype, copy=True)
        h_mat[np.arange(m_count), np.arange(m_count)] += self.kinetic.eigenvalues_k[selected]
        return h_mat, selected

    def check_hermiticity(self, num_probes: int = 10, seed: int = 42) -> float:
        """Validates matrix-free Hermiticity |<u | H v> - <H u | v>| / (||u|| ||H v||)."""
        rng = np.random.default_rng(seed)
        max_err = 0.0
        for _ in range(num_probes):
            u = rng.standard_normal(self.grid.points) + 1j * rng.standard_normal(self.grid.points)
            v = rng.standard_normal(self.grid.points) + 1j * rng.standard_normal(self.grid.points)
            hu = self.apply(u)
            hv = self.apply(v)
            lhs = self.grid.inner_product(u, hv)
            rhs = self.grid.inner_product(hu, v)
            scale = max(self.grid.norm(u) * self.grid.norm(hv), 1e-15)
            max_err = max(max_err, abs(lhs - rhs) / scale)
        return float(max_err)
