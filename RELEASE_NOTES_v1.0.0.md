# Release Notes — Schrödinger Equation Solver v1.0.0

**Milestone 25 — First Stable Feature-Complete Release**

## Highlights
- Unified top-level public API importable as both `schrodinger` and `schrodinger_solver`.
- Full 1D, 2D, and 3D stationary Schrödinger solvers, 1D time-dependent propagators (RK4, Crank–Nicolson, Split-Operator), scattering/tunneling, coupled channels, perturbation/variational theory, quantum information/density matrices, quantum statistical mechanics, visualization, independent verification, experiment automation, and research workflows.
- Clean PEP 621 packaging (`pyproject.toml`) keeping CPU-only NumPy/SciPy/SymPy as the sole mandatory dependencies while making visualization (`[viz]`), HDF5 (`[hdf5]`), Numba (`[accel]`), and CuPy (`[gpu]`) strictly optional.
- Standardized `SchrodingerSolverError` exception hierarchy and centralized logging.
- 18-model scientific benchmark suite and 12 end-to-end demonstrations.

## Final Scientific Capability Matrix

| Capability | Classification | Evidence / Notes |
| :--- | :--- | :--- |
| 1D quantum mechanics | **FULLY IMPLEMENTED** | `schrodinger.solvers`, `optimization`, `tests/test_eigenvalue_solver.py`, `test_v1_release.py` |
| 2D quantum mechanics | **FULLY IMPLEMENTED** | `schrodinger.multidim` (`Grid2D`, `Hamiltonian2D`, `EigenvalueSolver2D`), `tests/test_multidimensional.py` |
| 3D quantum mechanics | **FULLY IMPLEMENTED** | `schrodinger.multidim` (`Grid3D`, `Hamiltonian3D`, `EigenvalueSolver3D`), `tests/test_multidimensional.py` |
| Stationary equation solving | **FULLY IMPLEMENTED** | 1D/2D/3D TISE solvers with 2nd/4th-order stencils and sparse/dense backends |
| Time-dependent equation solving | **PARTIALLY IMPLEMENTED** | Fully implemented for 1D single-channel & coupled-channel TDSE (RK4, CN, Split-Operator); 2D/3D TDSE not implemented |
| Eigenvalue analysis | **FULLY IMPLEMENTED** | Residuals, sorting, degeneracy detection, dense vs. sparse cross-checks |
| Wavefunction analysis | **FULLY IMPLEMENTED** | 1D/2D/3D normalization, phase alignment, orthogonality, overlap, superpositions, nodal checks |
| Quantum observables | **FULLY IMPLEMENTED** | 1D/2D/3D position, momentum, energies, uncertainties; Cartesian $L_x, L_y, L_z$ (no curvilinear operators) |
| Quantum tunneling | **FULLY IMPLEMENTED** | 1D stationary transfer matrix + time-dependent wavepacket barrier scattering |
| Quantum scattering | **FULLY IMPLEMENTED** | 1D asymptotic states, $R(E)$, $T(E)$, resonances, probability current conservation |
| Coupled-channel systems | **FULLY IMPLEMENTED** | 1D $N$-channel Hermitian block Hamiltonians, eigenstates, and Rabi time evolution |
| Perturbation theory | **FULLY IMPLEMENTED** | 1st/2nd-order non-degenerate, degenerate subspace splitting, wavefunction corrections, $\lambda$-scans |
| Variational methods | **FULLY IMPLEMENTED** | Parameterized Rayleigh–Ritz minimization and non-orthogonal basis generalized eigensolver |
| Density matrix analysis | **FULLY IMPLEMENTED** | Pure/mixed states, Hermiticity/PSD/trace validation, purity, entropies, coherence, Kraus channels, von Neumann evolution |
| Quantum entanglement | **PARTIALLY IMPLEMENTED** | Exact Schmidt decomposition & entanglement entropy for pure bipartite states; mixed-state PPT/witnesses not implemented |
| Quantum statistical mechanics | **FULLY IMPLEMENTED** | Canonical, microcanonical, finite-sector grand canonical ensembles, BE/FD distributions, temperature sweeps |
| Scientific visualization | **FULLY IMPLEMENTED** | Decoupled Matplotlib/Plotly visualizers across 1D/2D/3D + PNG/SVG/PDF/HTML export (`[viz]`) |
| Numerical verification | **FULLY IMPLEMENTED** | 5-status read-only verification pipeline, Richardson extrapolation, 10+18 analytical benchmarks |
| Automated experiments | **FULLY IMPLEMENTED** | 14 templates, 9-stage retryable workflow, sync/async controller, sweeps, JSON/CSV/NPZ persistence |
| Research workflows | **FULLY IMPLEMENTED** | 13-stage DAG workflows, unified 1D/2D/3D orchestrator, cancellation, resumption |
| Parameter optimization | **FULLY IMPLEMENTED** | SciPy Nelder-Mead, Powell, BFGS, L-BFGS-B, Differential Evolution, Least Squares, multi-objective |
| Sensitivity analysis | **FULLY IMPLEMENTED** | Local $\partial O/\partial p$, influence ranking, linear & Monte Carlo propagation, grid/tolerance sensitivity |
| Dataset management | **FULLY IMPLEMENTED** | Versioned JSON metadata + binary NPZ + CSV + optional HDF5 with SHA-256 integrity checks |
| Reproducible simulations | **FULLY IMPLEMENTED** | Environment snapshots, config hashing, manifests, checksum verification, uncontrolled-factor disclosure |
| Scientific report generation | **FULLY IMPLEMENTED** | JSON, Markdown, HTML, and multi-page PDF reports separating numerical vs. analytical values |

## Pre-Release Verification Checklist (Run Locally Before Tagging `v1.0.0`)
1. Review `LICENSE` and `CITATION.cff` to confirm exact copyright holder and license terms.
2. Clean install in a fresh virtual environment:
```bash
pip install .
python -c "from schrodinger_solver import QuantumSimulation; print(QuantumSimulation().solve(3).energies)"
```
3. Install dev dependencies and run the complete test suite:
```bash
pip install -e ".[dev]"
pytest -v
```
4. Execute the 18-benchmark suite and 12 final demonstrations:
```bash
python -c "from schrodinger.benchmarks_v1 import FinalScientificBenchmarkSuite; r = FinalScientificBenchmarkSuite().run_all(); print(r['passed'], '/', r['total_benchmarks'])"
python -c "from schrodinger.demos import run_all_demos; print(list(run_all_demos().keys()))"
```
