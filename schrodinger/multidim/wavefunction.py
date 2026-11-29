import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from .grid import (
    MultiDimensionalGrid,
    Grid2D,
    Grid3D,
    GridBoundaryManager,
    GridIntegrationEngine
)


class MultiDimensionalWavefunctionNormalizer:
    """
    Normalizes 1D, 2D, and 3D wavefunctions using continuous multidimensional
    quadrature so integral |psi(r)|^2 d^d r = 1 and standardizes global phase.
    """

    @staticmethod
    def calculate_norm(
        psi: np.ndarray,
        grid: MultiDimensionalGrid,
        method: Literal["simpson", "trapezoid"] = "simpson"
    ) -> float:
        density = np.abs(psi) ** 2
        integral = float(np.real(grid.integrate(density, method=method)))
        return math.sqrt(max(0.0, integral))

    @classmethod
    def normalize(
        cls,
        psi: np.ndarray,
        grid: MultiDimensionalGrid,
        method: Literal["simpson", "trapezoid"] = "simpson",
        standardize_phase: bool = True
    ) -> Tuple[np.ndarray, float]:
        arr = np.asarray(psi, dtype=np.complex128)
        if arr.shape != grid.shape:
            raise ValueError(f"Wavefunction shape {arr.shape} != grid shape {grid.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Wavefunction contains NaN or Inf values.")

        norm = cls.calculate_norm(arr, grid, method=method)
        if norm <= 1e-15 or not math.isfinite(norm):
            raise ValueError(f"Cannot normalize zero or non-finite wavefunction (norm={norm}).")

        normed = arr / norm
        if standardize_phase:
            peak_idx = int(np.argmax(np.abs(normed)))
            peak_val = normed.ravel()[peak_idx]
            if abs(peak_val) > 0.0:
                normed = normed * np.exp(-1j * float(np.angle(peak_val)))
            if np.max(np.abs(np.imag(normed))) < 1e-12:
                normed = np.real(normed).astype(np.complex128)
        return normed, norm


class MultiDimensionalProbabilityAnalyzer:
    """Analyzes multi-dimensional probability densities, region integrals, marginals, and nodal crossings."""

    @staticmethod
    def region_probability(
        wf: "MultiDimensionalWavefunction",
        region_bounds: Sequence[Tuple[float, float]],
        method: Literal["simpson", "trapezoid"] = "trapezoid"
    ) -> float:
        """
        Computes integral_{region} |psi(r)|^2 d^d r inside an axis-aligned box
        [(x_a, x_b), (y_a, y_b), ...].
        """
        if len(region_bounds) != wf.dimensions:
            raise ValueError(
                f"region_bounds must specify {wf.dimensions} intervals, received {len(region_bounds)}."
            )
        coords = wf.grid.coordinates(interior_only=False)
        mask = np.ones(wf.grid.shape, dtype=bool)
        for coord, (lo, hi) in zip(coords, region_bounds):
            if hi < lo:
                raise ValueError(f"Invalid region interval ({lo}, {hi}).")
            mask &= (coord >= lo) & (coord <= hi)

        masked_density = np.where(mask, wf.probability_density, 0.0)
        prob = float(np.real(wf.grid.integrate(masked_density, method=method)))
        return float(np.clip(prob, 0.0, 1.0))

    @staticmethod
    def marginal_density(
        wf: "MultiDimensionalWavefunction",
        keep_axis: int,
        method: Literal["simpson", "trapezoid"] = "simpson"
    ) -> np.ndarray:
        """Integrates out all axes except `keep_axis` to yield a 1D marginal probability density."""
        if keep_axis < 0 or keep_axis >= wf.dimensions:
            raise IndexError(f"keep_axis {keep_axis} out of range for {wf.dimensions}D state.")
        dens = wf.probability_density
        for ax_idx in range(wf.dimensions - 1, -1, -1):
            if ax_idx == keep_axis:
                continue
            x_axis = wf.grid.axes[ax_idx].grid
            if method == "simpson":
                from scipy import integrate
                dens = integrate.simpson(y=dens, x=x_axis, axis=ax_idx)
            else:
                from scipy import integrate
                dens = integrate.trapezoid(y=dens, x=x_axis, axis=ax_idx)
        return np.asarray(dens, dtype=np.float64)

    @staticmethod
    def count_nodal_sign_changes(wf: "MultiDimensionalWavefunction") -> Dict[str, int]:
        """
        Counts interior sign-change transitions along each coordinate axis for the
        phase-aligned real component (diagnostic indicator of nodal lines/surfaces).
        """
        real_psi = np.real(wf.psi)
        peak = float(np.max(np.abs(real_psi)))
        if peak <= 1e-15:
            return {name: 0 for name in wf.grid.axis_names}
        thresh = 1e-4 * peak
        interior = real_psi[GridBoundaryManager.interior_slices(wf.grid.axes, interior_only=True)]

        counts: Dict[str, int] = {}
        for axis_idx, name in enumerate(wf.grid.axis_names):
            # Take central slice along other axes and count sign flips along `axis_idx`
            sl = [s // 2 for s in interior.shape]
            sl[axis_idx] = slice(None)
            line = interior[tuple(sl)]
            flips = 0
            last_sign = 0
            for val in line:
                if abs(val) > thresh:
                    s = 1 if val > 0 else -1
                    if last_sign != 0 and s != last_sign:
                        flips += 1
                    last_sign = s
            counts[name] = flips
        return counts


class MultiDimensionalWavefunction:
    """
    Represents a normalized real or complex quantum wavefunction psi(r) on a
    1D, 2D, or 3D MultiDimensionalGrid.
    """

    def __init__(
        self,
        grid: MultiDimensionalGrid,
        psi: np.ndarray,
        energy: float = 0.0,
        normalize: bool = True,
        integration_method: Literal["simpson", "trapezoid"] = "simpson"
    ):
        self._grid = grid
        self._energy = float(energy)
        self._integration_method = integration_method

        arr = np.asarray(psi, dtype=np.complex128)
        if arr.shape != grid.shape:
            raise ValueError(f"psi shape {arr.shape} does not match grid shape {grid.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Wavefunction contains NaN or Inf values.")

        if normalize:
            self._psi, _ = MultiDimensionalWavefunctionNormalizer.normalize(
                arr, grid, method=integration_method, standardize_phase=True
            )
        else:
            self._psi = arr.copy()

    @property
    def grid(self) -> MultiDimensionalGrid:
        return self._grid

    @property
    def dimensions(self) -> int:
        return self._grid.dimensions

    @property
    def psi(self) -> np.ndarray:
        return self._psi

    @property
    def energy(self) -> float:
        return self._energy

    @property
    def probability_density(self) -> np.ndarray:
        return np.abs(self._psi) ** 2

    @property
    def norm(self) -> float:
        return MultiDimensionalWavefunctionNormalizer.calculate_norm(
            self._psi, self._grid, method=self._integration_method
        )

    @property
    def expectation_position(self) -> Tuple[float, ...]:
        """Returns (<x>, ...) expectation values across all Cartesian dimensions."""
        dens = self.probability_density
        coords = self._grid.coordinates(interior_only=False)
        return tuple(
            float(np.real(self._grid.integrate(c * dens, method=self._integration_method)))
            for c in coords
        )

    def probability_in_region(self, region_bounds: Sequence[Tuple[float, float]]) -> float:
        return MultiDimensionalProbabilityAnalyzer.region_probability(self, region_bounds)

    def inner_product(self, other: "MultiDimensionalWavefunction") -> complex:
        if self._grid.shape != other._grid.shape or self._grid.bounds != other._grid.bounds:
            raise ValueError("Wavefunctions must share identical grids for inner product.")
        integrand = np.conj(self._psi) * other._psi
        return complex(self._grid.integrate(integrand, method=self._integration_method))

    def overlap_probability(self, other: "MultiDimensionalWavefunction") -> float:
        return float(min(1.0, abs(self.inner_product(other)) ** 2))

    def is_orthogonal_to(self, other: "MultiDimensionalWavefunction", tolerance: float = 1e-4) -> bool:
        return abs(self.inner_product(other)) <= tolerance

    @classmethod
    def superposition(
        cls,
        states: Sequence["MultiDimensionalWavefunction"],
        coefficients: Sequence[complex]
    ) -> "MultiDimensionalWavefunction":
        if not states or len(states) != len(coefficients):
            raise ValueError("states and coefficients must be non-empty sequences of equal length.")
        base = states[0]
        coeff_arr = np.asarray(coefficients, dtype=np.complex128)
        if not np.all(np.isfinite(coeff_arr)) or np.linalg.norm(coeff_arr) <= 1e-15:
            raise ValueError("Superposition coefficients must be finite and non-zero.")

        combined = np.zeros_like(base.psi, dtype=np.complex128)
        w_sum = 0.0
        e_sum = 0.0
        for st, c in zip(states, coeff_arr):
            if st.grid.shape != base.grid.shape or st.grid.bounds != base.grid.bounds:
                raise ValueError("All states in superposition must share identical grids.")
            combined += c * st.psi
            p = float(abs(c) ** 2)
            w_sum += p
            e_sum += p * st.energy

        return cls(grid=base.grid, psi=combined, energy=e_sum / w_sum, normalize=True)


class Wavefunction2D(MultiDimensionalWavefunction):
    """2D wavefunction specialization with convenience properties <x>, <y>."""

    def __init__(
        self,
        grid: Grid2D,
        psi: np.ndarray,
        energy: float = 0.0,
        normalize: bool = True,
        integration_method: Literal["simpson", "trapezoid"] = "simpson"
    ):
        if grid.dimensions != 2:
            raise ValueError("Wavefunction2D requires a 2D grid.")
        super().__init__(grid=grid, psi=psi, energy=energy, normalize=normalize, integration_method=integration_method)

    @property
    def expectation_x(self) -> float:
        return self.expectation_position[0]

    @property
    def expectation_y(self) -> float:
        return self.expectation_position[1]


class Wavefunction3D(MultiDimensionalWavefunction):
    """3D wavefunction specialization with <x>, <y>, <z> and 2D orthogonal slicing."""

    def __init__(
        self,
        grid: Grid3D,
        psi: np.ndarray,
        energy: float = 0.0,
        normalize: bool = True,
        integration_method: Literal["simpson", "trapezoid"] = "simpson"
    ):
        if grid.dimensions != 3:
            raise ValueError("Wavefunction3D requires a 3D grid.")
        super().__init__(grid=grid, psi=psi, energy=energy, normalize=normalize, integration_method=integration_method)

    @property
    def expectation_x(self) -> float:
        return self.expectation_position[0]

    @property
    def expectation_y(self) -> float:
        return self.expectation_position[1]

    @property
    def expectation_z(self) -> float:
        return self.expectation_position[2]

    def slice_2d(
        self,
        plane: Literal["xy", "xz", "yz"] = "xy",
        index: Optional[int] = None,
        density: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Extracts a 2D slice of |psi|^2 (if density=True) or psi along the chosen plane.
        Returns (axis1, axis2, slice_2d_array, fixed_coordinate_value).
        """
        data = self.probability_density if density else self._psi
        g3 = self._grid
        if plane == "xy":
            idx = (g3.shape[2] // 2) if index is None else int(index)
            return g3.axes[0].grid, g3.axes[1].grid, data[:, :, idx], float(g3.axes[2].grid[idx])
        if plane == "xz":
            idx = (g3.shape[1] // 2) if index is None else int(index)
            return g3.axes[0].grid, g3.axes[2].grid, data[:, idx, :], float(g3.axes[1].grid[idx])
        if plane == "yz":
            idx = (g3.shape[0] // 2) if index is None else int(index)
            return g3.axes[1].grid, g3.axes[2].grid, data[idx, :, :], float(g3.axes[0].grid[idx])
        raise ValueError(f"Unknown slice plane '{plane}'. Expected 'xy', 'xz', or 'yz'.")
