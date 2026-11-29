from typing import Any, Dict
from .grid import Grid2D, Grid3D
from .potentials import (
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D,
    DoubleWell2D
)
from .solver import MultiDimensionalSolverConfig, EigenvalueSolver2D, EigenvalueSolver3D
from .observables import MultiDimensionalObservableEngine
from .visualization import MultiDimensionalVisualizer
from .integration import MultiDimensionalVerificationAdapter


def example_1_infinite_square_well_2d(render_plot: bool = False) -> Dict[str, Any]:
    """Example 1: 2D Infinite Square Well eigenstates, degeneracies, verification, and heatmap."""
    grid = Grid2D((0.0, 1.0), (0.0, 1.0), nx=31, ny=31)
    pot = InfiniteSquareWell2D(lx=1.0, ly=1.0, center=(0.5, 0.5))
    res = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(grid, pot)
    obs = MultiDimensionalObservableEngine.analyze(res.wavefunctions[0], pot)
    ver = MultiDimensionalVerificationAdapter().verify_result("infinite_square_well_2d", res)

    fig = None
    if render_plot:
        viz = MultiDimensionalVisualizer()
        fig, _ = viz.plot_2d_density_heatmap(res.wavefunctions[0])
        viz.pm.figures.close(fig)

    return {
        "example": "Example 1: 2D Infinite Square Well",
        "energies": res.energies.tolist(),
        "degeneracies": res.degeneracies,
        "ground_position": obs.expectation_position,
        "verification_status": ver.status.value
    }


def example_2_harmonic_oscillator_2d(render_plot: bool = False) -> Dict[str, Any]:
    """Example 2: 2D Isotropic Harmonic Oscillator spectrum (1, 2, 2, 3, 3, 3) and contours."""
    grid = Grid2D((-5.5, 5.5), (-5.5, 5.5), nx=31, ny=31)
    pot = IsotropicHarmonicOscillator2D(mass=1.0, omega=1.0)
    res = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=6)).solve(grid, pot)
    obs = MultiDimensionalObservableEngine.analyze(res.wavefunctions[0], pot)
    ver = MultiDimensionalVerificationAdapter().verify_result("harmonic_oscillator_2d", res)

    if render_plot:
        viz = MultiDimensionalVisualizer()
        fig, _ = viz.plot_2d_eigenstates_grid(res.wavefunctions[:4])
        viz.pm.figures.close(fig)

    return {
        "example": "Example 2: 2D Harmonic Oscillator",
        "energies": res.energies.tolist(),
        "degeneracies": res.degeneracies,
        "ground_total_energy": obs.total_energy,
        "verification_status": ver.status.value
    }


def example_3_infinite_cubic_box_3d(render_plot: bool = False) -> Dict[str, Any]:
    """Example 3: 3D Infinite Cubic Box ground + 3-fold excited states and 2D orthogonal slices."""
    grid = Grid3D((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), nx=13, ny=13, nz=13)
    pot = InfiniteCubicBox3D(lx=1.0, ly=1.0, lz=1.0, center=(0.5, 0.5, 0.5))
    res = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(grid, pot)
    ver = MultiDimensionalVerificationAdapter().verify_result("infinite_cubic_box_3d", res, energy_tolerance=0.25)

    if render_plot:
        viz = MultiDimensionalVisualizer()
        fig, _ = viz.plot_3d_slices(res.wavefunctions[0])
        viz.pm.figures.close(fig)

    return {
        "example": "Example 3: 3D Infinite Cubic Box",
        "energies": res.energies.tolist(),
        "degeneracies": res.degeneracies,
        "verification_status": ver.status.value
    }


def example_4_harmonic_oscillator_3d(render_plot: bool = False) -> Dict[str, Any]:
    """Example 4: 3D Isotropic Harmonic Oscillator ground (1.5) + 3-fold 1st excited (2.5)."""
    grid = Grid3D((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5), nx=13, ny=13, nz=13)
    pot = IsotropicHarmonicOscillator3D(mass=1.0, omega=1.0)
    res = EigenvalueSolver3D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(grid, pot)
    ver = MultiDimensionalVerificationAdapter().verify_result("harmonic_oscillator_3d", res, energy_tolerance=0.15)

    if render_plot:
        viz = MultiDimensionalVisualizer()
        fig, _ = viz.plot_3d_slices(res.wavefunctions[0])
        viz.pm.figures.close(fig)

    return {
        "example": "Example 4: 3D Harmonic Oscillator",
        "energies": res.energies.tolist(),
        "degeneracies": res.degeneracies,
        "verification_status": ver.status.value
    }


def example_5_double_well_2d(render_plot: bool = False) -> Dict[str, Any]:
    """Example 5: 2D Double-Well tunneling doublet splitting and potential landscape."""
    grid = Grid2D((-4.0, 4.0), (-4.0, 4.0), nx=31, ny=31)
    pot = DoubleWell2D(a=0.5, b=2.0, ky=1.5, coupling=0.1)
    res = EigenvalueSolver2D(MultiDimensionalSolverConfig(num_eigenvalues=4)).solve(grid, pot)
    obs = MultiDimensionalObservableEngine.analyze(res.wavefunctions[0], pot)
    ver = MultiDimensionalVerificationAdapter().verify_result("double_well_2d", res)

    if render_plot:
        viz = MultiDimensionalVisualizer()
        fig, _ = viz.plot_2d_potential_landscape(grid, pot)
        viz.pm.figures.close(fig)

    return {
        "example": "Example 5: 2D Double-Well Potential",
        "energies": res.energies.tolist(),
        "doublet_splitting": float(res.energies[1] - res.energies[0]),
        "ground_position": obs.expectation_position,
        "verification_status": ver.status.value
    }


def run_all_multidim_examples(render_plots: bool = False) -> Dict[str, Dict[str, Any]]:
    return {
        "example_1": example_1_infinite_square_well_2d(render_plot=render_plots),
        "example_2": example_2_harmonic_oscillator_2d(render_plot=render_plots),
        "example_3": example_3_infinite_cubic_box_3d(render_plot=render_plots),
        "example_4": example_4_harmonic_oscillator_3d(render_plot=render_plots),
        "example_5": example_5_double_well_2d(render_plot=render_plots)
    }
