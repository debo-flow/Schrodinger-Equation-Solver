# Schrödinger Equation Solver v1.0.0 — Complete User & Reference Guide

## 1. Installation Guide
### Standard Core Installation (CPU-only: NumPy, SciPy, SymPy)
```bash
pip install .
```
### With Scientific Visualization (Matplotlib & Plotly)
```bash
pip install ".[viz]"
```
### Editable Development & Test Environment
```bash
pip install -e ".[dev]"
pytest
```
### Optional Extensions
* HDF5 datasets: `pip install ".[hdf5]"`
* Optional Numba / GPU (CuPy): `pip install ".[accel]"` or `pip install ".[gpu]"` (never required for CPU execution).

## 2. Quick Start Guide
```python
from schrodinger_solver import QuantumSimulation

simulation = QuantumSimulation(
    dimension=1,
    potential="harmonic_oscillator",
    mass=1.0,
    omega=1.0
)

result = simulation.solve(number_of_states=5)
print("Energies:", result.energies)

ver = result.verify()
print("Verification:", ver.status.value)

result.export("outputs/qho_results.json")
```
If `matplotlib` or `plotly` is installed:
```python
fig_wf, _ = result.plot_wavefunctions()
fig_spec, _ = result.plot_energy_spectrum()
```

## 3. Public API Reference Summary
* **`QuantumConfiguration`** — Validated configuration across 1D/2D/3D, units (`dimensionless` or `si`), boundary conditions, and finite-difference order (2 or 4).
* **`QuantumSystem`** — Resolves string potential names or custom `Potential`/`MultiDimensionalPotential` instances with compatible spatial grids.
* **`QuantumSolver`** — Dispatches to `OptimizationEngine` (1D), `EigenvalueSolver2D` (2D), or `EigenvalueSolver3D` (3D).
* **`QuantumResult`** — Provides `.energies`, `.wavefunctions`, `.analyze(state_index)`, `.verify(profile)`, `.plot_wavefunctions()`, `.plot_energy_spectrum()`, and `.export(filepath)`.
* **`QuantumSimulation`** — One-step facade wrapping configuration, system construction, and solving.
* **`QuantumExperiment` & `QuantumResearchWorkflow`** — Orchestration and 13-stage dependency-aware research pipelines.
* **Exceptions (`schrodinger.exceptions`):** `SchrodingerSolverError` and 12 domain subclasses (`InvalidPhysicalParameterError`, `InvalidPotentialError`, `InvalidGridError`, `BoundaryConditionError`, `HamiltonianConstructionError`, `EigenvalueSolverError`, `NumericalInstabilityError`, `NormalizationError`, `ResourceLimitError`, `DatasetError`, `WorkflowExecutionError`, `ExportError`).

## 4. Performance Guide
* **1D Grids:** Use `OptimizationEngine` (tridiagonal/banded direct shortcuts) for $O(N)$ memory and fast solves up to $N \sim 10^4$.
* **2D Grids:** $31\times 31$ to $81\times 81$ solves rapidly via sparse shift-invert `eigsh`.
* **3D Grids:** Keep $N_x, N_y, N_z \le 25$–$35$ on standard CPUs to stay within sparse memory budgets; `Grid3D` enforces `max_memory_mb` before allocating arrays.
* **Large Datasets:** Always store multidimensional arrays in compressed `.npz` (or `.h5`) via `DatasetManager` rather than JSON.

## 5. Troubleshooting Guide
* **`InvalidPotentialError` / dimension mismatch:** Ensure 1D potentials are paired with `dimension=1`, and 2D/3D potentials with matching `dimension=2` or `3`.
* **`MemoryError` / `ResourceLimitError` on 3D grids:** Reduce `grid_points` per axis or increase `max_memory_mb` cautiously after inspecting `Grid3D.estimate_memory(...)`.
* **Elevated energy error on unbounded potentials:** Widen the spatial domain so bound-state exponential tails vanish cleanly before the boundaries.
* **Missing plotting backend:** Install optional visualization dependencies via `pip install ".[viz]"`.

## 6. Scientific Limitations
1. **Single-Particle Non-Relativistic Regime:** Covers non-relativistic 1D/2D/3D single-particle Schrödinger equations (plus finite-dimensional coupled channels, density matrices, and finite-sector grand canonical models). Does **not** implement general interacting many-body ab initio electronic structure, relativistic Dirac/Klein–Gordon equations, QFT, or curvilinear-coordinate PDE solvers.
2. **Open-System Continuous Dynamics:** Closed-system von Neumann evolution and discrete-time CPTP Kraus channels are supported; continuous-time Lindblad master equations are not implemented.
3. **Mixed-State Entanglement:** Subsystem von Neumann entropy certifies entanglement strictly for **pure** bipartite states; mixed-state entanglement witnesses/PPT are not implemented.
4. **Verification vs. Experimental Validation:** Analytical benchmarks and numerical cross-checks verify mathematical and algorithmic accuracy only—never experimental laboratory validation.
