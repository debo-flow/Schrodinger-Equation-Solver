from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import eval_hermite

from .grid import Grid2D, Grid3D
from .potentials import (
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D
)
from .solver import (
    MultiDimensionalSolverConfig,
    MultiDimensionalSolverResult,
    EigenvalueSolver2D,
    EigenvalueSolver3D
)


@dataclass
class BenchmarkComparisonReport:
    """Comparison of numerical 2D/3D eigenvalues and degeneracies against analytical references."""
    model_name: str
    num_states: int
    numerical_energies: np.ndarray
    analytical_energies: np.ndarray
    quantum_numbers: List[Tuple[int, ...]]
    absolute_errors: np.ndarray
    relative_errors: np.ndarray
    max_absolute_error: float
    max_relative_error: float
    expected_degeneracies: List[List[int]]
    detected_degeneracies: List[List[int]]
    degeneracy_match: bool
    ground_wavefunction_l2_error: Optional[float]
    boundary_assumptions: str


@dataclass
class MultiDimensionalConvergenceReport:
    """Grid convergence profile across increasing 2D/3D spatial resolutions."""
    model_name: str
    points_per_axis: List[int]
    grid_spacings: List[float]
    ground_energies: List[float]
    ground_energy_errors: List[float]
    estimated_convergence_order: Optional[float]
    is_monotonically_converging: bool


class MultiDimensionalAnalyticalBenchmarks:
    """
    Closed-form analytical spectra, degeneracies, and separable ground/excited
    eigenfunctions for 2D/3D Infinite Boxes and Isotropic Harmonic Oscillators.
    """

    @staticmethod
    def _group_exact_degeneracies(energies: np.ndarray, tol: float = 1e-9) -> List[List[int]]:
        groups: List[List[int]] = []
        if len(energies) < 2:
            return groups
        curr = [0]
        for i in range(1, len(energies)):
            if abs(energies[i] - energies[curr[0]]) <= tol:
                curr.append(i)
            else:
                if len(curr) > 1:
                    groups.append(curr)
                curr = [i]
        if len(curr) > 1:
            groups.append(curr)
        return groups

    @staticmethod
    def infinite_square_well_2d(
        lx: float = 1.0,
        ly: float = 1.0,
        mass: float = 1.0,
        hbar: float = 1.0,
        num_states: int = 6
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Exact sorted E(nx, ny) = (hbar^2 * pi^2 / (2m)) * (nx^2/Lx^2 + ny^2/Ly^2)."""
        pref = (hbar ** 2) * (math.pi ** 2) / (2.0 * mass)
        n_max = int(math.ceil(math.sqrt(num_states * 4))) + 4
        pairs: List[Tuple[float, Tuple[int, int]]] = []
        for nx in range(1, n_max + 1):
            for ny in range(1, n_max + 1):
                e = pref * ((nx / lx) ** 2 + (ny / ly) ** 2)
                pairs.append((e, (nx, ny)))
        pairs.sort(key=lambda item: (item[0], item[1]))
        top = pairs[:num_states]
        return np.array([p[0] for p in top], dtype=np.float64), [p[1] for p in top]

    @staticmethod
    def infinite_square_well_2d_eigenfunction(
        grid: Grid2D,
        nx: int,
        ny: int,
        lx: float = 1.0,
        ly: float = 1.0,
        center: Tuple[float, float] = (0.5, 0.5)
    ) -> np.ndarray:
        x_m, y_m = grid.coordinates(interior_only=False)
        x0 = center[0] - 0.5 * lx
        y0 = center[1] - 0.5 * ly
        psi_x = math.sqrt(2.0 / lx) * np.sin(nx * math.pi * (x_m - x0) / lx)
        psi_y = math.sqrt(2.0 / ly) * np.sin(ny * math.pi * (y_m - y0) / ly)
        return psi_x * psi_y

    @staticmethod
    def infinite_cubic_box_3d(
        lx: float = 1.0,
        ly: float = 1.0,
        lz: float = 1.0,
        mass: float = 1.0,
        hbar: float = 1.0,
        num_states: int = 8
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Exact sorted E(nx, ny, nz) = (hbar^2 * pi^2 / (2m)) * (nx^2/Lx^2 + ny^2/Ly^2 + nz^2/Lz^2)."""
        pref = (hbar ** 2) * (math.pi ** 2) / (2.0 * mass)
        n_max = int(math.ceil((num_states * 6) ** (1.0 / 3.0))) + 4
        triples: List[Tuple[float, Tuple[int, int, int]]] = []
        for nx in range(1, n_max + 1):
            for ny in range(1, n_max + 1):
                for nz in range(1, n_max + 1):
                    e = pref * ((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2)
                    triples.append((e, (nx, ny, nz)))
        triples.sort(key=lambda item: (item[0], item[1]))
        top = triples[:num_states]
        return np.array([p[0] for p in top], dtype=np.float64), [p[1] for p in top]

    @staticmethod
    def infinite_cubic_box_3d_eigenfunction(
        grid: Grid3D,
        nx: int,
        ny: int,
        nz: int,
        lx: float = 1.0,
        ly: float = 1.0,
        lz: float = 1.0,
        center: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    ) -> np.ndarray:
        xm, ym, zm = grid.coordinates(interior_only=False)
        x0 = center[0] - 0.5 * lx
        y0 = center[1] - 0.5 * ly
        z0 = center[2] - 0.5 * lz
        return (
            math.sqrt(8.0 / (lx * ly * lz))
            * np.sin(nx * math.pi * (xm - x0) / lx)
            * np.sin(ny * math.pi * (ym - y0) / ly)
            * np.sin(nz * math.pi * (zm - z0) / lz)
        )

    @staticmethod
    def harmonic_oscillator_2d(
        omega: float = 1.0,
        hbar: float = 1.0,
        num_states: int = 6
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Exact sorted E(nx, ny) = hbar * omega * (nx + ny + 1)."""
        pairs: List[Tuple[float, Tuple[int, int]]] = []
        n_shell = 0
        while len(pairs) < num_states:
            for nx in range(n_shell + 1):
                ny = n_shell - nx
                pairs.append((hbar * omega * (n_shell + 1.0), (nx, ny)))
            n_shell += 1
        top = pairs[:num_states]
        return np.array([p[0] for p in top], dtype=np.float64), [p[1] for p in top]

    @staticmethod
    def harmonic_oscillator_2d_ground(
        grid: Grid2D,
        mass: float = 1.0,
        omega: float = 1.0,
        hbar: float = 1.0,
        center: Tuple[float, float] = (0.0, 0.0)
    ) -> np.ndarray:
        xm, ym = grid.coordinates(interior_only=False)
        alpha = math.sqrt(mass * omega / hbar)
        pref = math.sqrt(mass * omega / (math.pi * hbar))
        return pref * np.exp(-0.5 * (alpha ** 2) * ((xm - center[0]) ** 2 + (ym - center[1]) ** 2))

    @staticmethod
    def harmonic_oscillator_3d(
        omega: float = 1.0,
        hbar: float = 1.0,
        num_states: int = 10
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Exact sorted E(nx, ny, nz) = hbar * omega * (nx + ny + nz + 3/2)."""
        triples: List[Tuple[float, Tuple[int, int, int]]] = []
        n_shell = 0
        while len(triples) < num_states:
            for nx in range(n_shell + 1):
                for ny in range(n_shell - nx + 1):
                    nz = n_shell - nx - ny
                    triples.append((hbar * omega * (n_shell + 1.5), (nx, ny, nz)))
            n_shell += 1
        top = triples[:num_states]
        return np.array([p[0] for p in top], dtype=np.float64), [p[1] for p in top]

    @staticmethod
    def harmonic_oscillator_3d_ground(
        grid: Grid3D,
        mass: float = 1.0,
        omega: float = 1.0,
        hbar: float = 1.0,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> np.ndarray:
        xm, ym, zm = grid.coordinates(interior_only=False)
        alpha = math.sqrt(mass * omega / hbar)
        pref = (mass * omega / (math.pi * hbar)) ** 0.75
        return pref * np.exp(
            -0.5 * (alpha ** 2) * ((xm - center[0]) ** 2 + (ym - center[1]) ** 2 + (zm - center[2]) ** 2)
        )

    @classmethod
    def compare_result(
        cls,
        model_name: str,
        result: MultiDimensionalSolverResult,
        mass: float = 1.0,
        hbar: float = 1.0,
        degeneracy_tolerance: float = 1e-2
    ) -> BenchmarkComparisonReport:
        """Benchmarks a 2D/3D solver result against its exact separable analytical solution."""
        k = len(result.energies)
        pot = result.potential
        ground_ref: Optional[np.ndarray] = None
        assumptions = "Homogeneous Dirichlet boundaries aligned with analytical confinement or exponential tail decay."

        if model_name == "infinite_square_well_2d" and isinstance(pot, InfiniteSquareWell2D) and isinstance(result.grid, Grid2D):
            ana_e, qnums = cls.infinite_square_well_2d(pot.lx, pot.ly, mass=mass, hbar=hbar, num_states=k)
            ground_ref = cls.infinite_square_well_2d_eigenfunction(result.grid, 1, 1, pot.lx, pot.ly, pot.center)
        elif model_name == "harmonic_oscillator_2d" and isinstance(pot, IsotropicHarmonicOscillator2D) and isinstance(result.grid, Grid2D):
            ana_e, qnums = cls.harmonic_oscillator_2d(pot.omega, hbar=hbar, num_states=k)
            ground_ref = cls.harmonic_oscillator_2d_ground(result.grid, mass=mass, omega=pot.omega, hbar=hbar, center=pot.center)
        elif model_name == "infinite_cubic_box_3d" and isinstance(pot, InfiniteCubicBox3D) and isinstance(result.grid, Grid3D):
            ana_e, qnums = cls.infinite_cubic_box_3d(pot.lx, pot.ly, pot.lz, mass=mass, hbar=hbar, num_states=k)
            ground_ref = cls.infinite_cubic_box_3d_eigenfunction(result.grid, 1, 1, 1, pot.lx, pot.ly, pot.lz, pot.center)
        elif model_name == "harmonic_oscillator_3d" and isinstance(pot, IsotropicHarmonicOscillator3D) and isinstance(result.grid, Grid3D):
            ana_e, qnums = cls.harmonic_oscillator_3d(pot.omega, hbar=hbar, num_states=k)
            ground_ref = cls.harmonic_oscillator_3d_ground(result.grid, mass=mass, omega=pot.omega, hbar=hbar, center=pot.center)
        else:
            raise ValueError(f"Unsupported or mismatched benchmark model '{model_name}'.")

        abs_err = np.abs(result.energies - ana_e)
        rel_err = abs_err / np.maximum(np.abs(ana_e), 1e-12)

        exp_deg = cls._group_exact_degeneracies(ana_e, tol=1e-9)
        det_deg = cls._group_exact_degeneracies(result.energies, tol=degeneracy_tolerance)

        wf_l2: Optional[float] = None
        if ground_ref is not None:
            psi0 = result.wavefunctions[0].psi
            inner = complex(result.grid.integrate(np.conj(psi0) * ground_ref))
            aligned = psi0 * np.exp(1j * float(np.angle(inner))) if abs(inner) > 1e-15 else psi0
            diff_sq = np.abs(aligned - ground_ref) ** 2
            wf_l2 = math.sqrt(max(0.0, float(np.real(result.grid.integrate(diff_sq)))))

        return BenchmarkComparisonReport(
            model_name=model_name,
            num_states=k,
            numerical_energies=result.energies,
            analytical_energies=ana_e,
            quantum_numbers=qnums,
            absolute_errors=abs_err,
            relative_errors=rel_err,
            max_absolute_error=float(np.max(abs_err)),
            max_relative_error=float(np.max(rel_err)),
            expected_degeneracies=exp_deg,
            detected_degeneracies=det_deg,
            degeneracy_match=(exp_deg == det_deg),
            ground_wavefunction_l2_error=wf_l2,
            boundary_assumptions=assumptions
        )

    @classmethod
    def grid_convergence_study(
        cls,
        model_name: str,
        points_per_axis: Sequence[int],
        accuracy_order: int = 2
    ) -> MultiDimensionalConvergenceReport:
        """Demonstrates O(h^p) energy convergence as 2D or 3D grid spacing h shrinks."""
        counts = sorted(set(int(n) for n in points_per_axis))
        if len(counts) < 2:
            raise ValueError("Convergence study requires at least 2 distinct grid resolutions.")

        dxs: List[float] = []
        e_vals: List[float] = []
        e_errs: List[float] = []

        cfg = MultiDimensionalSolverConfig(num_eigenvalues=1, accuracy_order=accuracy_order)

        for n in counts:
            if model_name == "infinite_square_well_2d":
                grid = Grid2D((0.0, 1.0), (0.0, 1.0), nx=n, ny=n)
                pot = InfiniteSquareWell2D(1.0, 1.0, center=(0.5, 0.5))
                res = EigenvalueSolver2D(cfg).solve(grid, pot)
                exact = float(cls.infinite_square_well_2d(1.0, 1.0, num_states=1)[0][0])
            elif model_name == "harmonic_oscillator_2d":
                grid = Grid2D((-5.5, 5.5), (-5.5, 5.5), nx=n, ny=n)
                pot = IsotropicHarmonicOscillator2D(1.0, 1.0)
                res = EigenvalueSolver2D(cfg).solve(grid, pot)
                exact = 1.0
            elif model_name == "infinite_cubic_box_3d":
                grid = Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=n, ny=n, nz=n)
                pot = InfiniteCubicBox3D(1.0, 1.0, 1.0, center=(0.5, 0.5, 0.5))
                res = EigenvalueSolver3D(cfg).solve(grid, pot)
                exact = float(cls.infinite_cubic_box_3d(1.0, 1.0, 1.0, num_states=1)[0][0])
            elif model_name == "harmonic_oscillator_3d":
                grid = Grid3D((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0), nx=n, ny=n, nz=n)
                pot = IsotropicHarmonicOscillator3D(1.0, 1.0)
                res = EigenvalueSolver3D(cfg).solve(grid, pot)
                exact = 1.5
            else:
                raise ValueError(f"Unsupported convergence benchmark model '{model_name}'.")

            dxs.append(float(grid.spacings[0]))
            e0 = float(res.energies[0])
            e_vals.append(e0)
            e_errs.append(abs(e0 - exact))

        valid = [(dx, err) for dx, err in zip(dxs, e_errs) if err > 1e-13]
        est_order: Optional[float] = None
        if len(valid) >= 2:
            slope, _ = np.polyfit(np.log([v[0] for v in valid]), np.log([v[1] for v in valid]), 1)
            est_order = float(slope)

        mono = all(e_errs[i] <= e_errs[i - 1] * (1.0 + 1e-9) for i in range(1, len(e_errs)))
        return MultiDimensionalConvergenceReport(
            model_name=model_name,
            points_per_axis=counts,
            grid_spacings=dxs,
            ground_energies=e_vals,
            ground_energy_errors=e_errs,
            estimated_convergence_order=est_order,
            is_monotonically_converging=mono
        )
