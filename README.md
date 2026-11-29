# Schrödinger Equation Solver

**A Python-based computational quantum mechanics platform for numerically solving and analyzing the Schrödinger equation, exploring quantum states, and visualizing physical systems.**

*Modular 1D, 2D, and 3D quantum simulation, independent numerical verification, automated experimentation, and reproducible scientific workflows.*

[![Python 3.9+](https://img.shields.io/badge/python-%3E%3D3.9-3776AB.svg)](https://www.python.org/downloads/)
[![Release v1.0.0](https://img.shields.io/badge/release-v1.0.0-1d4ed8.svg)](https://github.com/debo-flow/Schrodinger-Equation-Solver/releases/tag/v1.0.0)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-2ca02c.svg)](LICENSE)

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Mathematical Foundation](#mathematical-foundation)
4. [Supported Physics Models](#supported-physics-models)
5. [Technical Architecture](#technical-architecture)
6. [Technology Stack](#technology-stack)
7. [Installation Guide](#installation-guide)
8. [Quick Start](#quick-start)
9. [Examples and Demonstrations](#examples-and-demonstrations)
10. [Scientific Visualization](#scientific-visualization)
11. [Testing and Validation](#testing-and-validation)
12. [Performance](#performance)
13. [Scientific Reliability](#scientific-reliability)
14. [Project Roadmap](#project-roadmap)
15. [Project Limitations](#project-limitations)
16. [Contributing](#contributing)
17. [License](#license)
18. [Citation](#citation)
19. [Acknowledgements](#acknowledgements)

---

## Project Overview

**Schrödinger Equation Solver** (`v1.0.0`) is an open-source scientific computing library written in Python for solving non-relativistic quantum mechanical problems across one, two, and three spatial dimensions. It was developed to bridge analytical quantum mechanics and reproducible numerical computation within a strictly modular architecture where physical models, discretization operators, linear algebra solvers, verification pipelines, visualization backends, and experiment orchestration remain decoupled.

### Computational Pipeline

```text
Mathematical Physics   (Hamiltonians, Potentials, Ensembles, Quantum Postulates)
         │
         ▼
Numerical Methods      (Spatial Grids, 2nd/4th-Order Finite Differences, Sparse CSR, FFT)
         │
         ▼
Quantum Simulation     (1D/2D/3D TISE, 1D TDSE, Scattering, Coupled, Perturbation, Thermal)
         │
         ▼
Scientific Analysis    (Observables, Uncertainty, Entropy, Verification, Sensitivity)
         │
         ▼
Visualization & Export (Matplotlib, Plotly, Dashboards, JSON/CSV/NPZ/PDF Reports)
```

### Intended Users
* **Physics and chemistry students** studying bound states, tunneling, wavepacket dispersion, perturbation theory, density matrices, and quantum statistical mechanics.
* **Computational researchers and educators** prototyping 1D, 2D, and 3D single-particle models with built-in analytical benchmarking, convergence studies, and reproducibility manifests.
* **Scientific software developers** seeking a clean, extensible Python reference architecture for sparse Hermitian eigenvalue problems and unitary time propagation.

---

## Key Features

### A. Quantum Mechanics
* **Stationary Schrödinger Equation (TISE):** 1D, 2D, and 3D bound-state eigenvalue and eigenfunction solvers with 2nd- and 4th-order finite-difference stencils.
* **Time-Dependent Schrödinger Equation (TDSE):** 1D unitary and explicit time propagation via Fourth-Order Runge–Kutta (`RK4`), Crank–Nicolson, and Split-Operator Fourier Transform.
* **Eigenvalue & Wavefunction Analysis:** Eigenpair residual verification, spectral degeneracy detection, continuous Simpson/trapezoidal normalization, global phase standardization, orthogonality checks, and superposition builders.
* **Quantum Observables & Uncertainty:** Position and momentum expectations/variances, Heisenberg uncertainty ($\Delta x\,\Delta p \ge \hbar/2$), spatial region probabilities, and 2D/3D Cartesian orbital angular momentum ($\hat{L}_x, \hat{L}_y, \hat{L}_z$).

### B. Quantum Systems
* **1D Potentials:** Free particle, infinite square well, finite square well, harmonic oscillator, double well, Morse, Pöschl–Teller, quartic anharmonic, periodic lattice, step, rectangular barrier, regularized soft-core Coulomb, and algebraically/piecewise composable custom potentials.
* **Quantum Tunneling & Scattering:** Stationary 1D transfer-matrix solver, reflection $R(E)$ and transmission $T(E)$ spectra, probability current conservation ($R + T = 1$), resonance detection, and time-dependent wavepacket barrier scattering.
* **Coupled-Channel Systems:** 1D $N$-channel Hermitian block Hamiltonians, multi-component normalized wavefunctions, channel population analysis, and coherent Rabi time evolution.
* **Multi-Dimensional Systems (2D & 3D):** Uniform Cartesian grids (`Grid2D`, `Grid3D`), 2D/3D potential libraries, sparse Kronecker-sum Laplacians, and sparse Hermitian eigensolvers.

### C. Advanced Quantum Physics
* **Perturbation Theory & Variational Methods:** 1st- and 2nd-order non-degenerate Rayleigh–Schrödinger corrections, first-order wavefunction corrections, degenerate subspace splitting, parameterized variational minimization, and Rayleigh–Ritz generalized eigenvalue convergence.
* **Quantum Information (`schrodinger.quantum_info`):** Pure and mixed density matrices, Hermiticity/positivity/trace validation, purity, von Neumann/linear/Rényi entropies, basis-dependent coherence, partial trace, pure-state bipartite Schmidt decomposition, Uhlmann–Jozsa fidelity, trace distance, CPTP Kraus channels, and closed-system Liouville–von Neumann evolution.
* **Quantum Statistical Mechanics (`schrodinger.statistical`):** Canonical thermal density matrices $\rho(\beta) = e^{-\beta H}/Z$, overflow-safe log-sum-exp partition functions, internal energy $U$, Helmholtz free energy $F$, thermal entropy $S$, heat capacity $C_V$, energy fluctuations, microcanonical ensembles, finite-sector grand canonical ensembles, and Bose–Einstein / Fermi–Dirac occupation distributions.

### D. Scientific Computing
* **Sparse Matrix Architecture:** Single-pass CSR assembly, 1D tridiagonal/banded direct shortcuts, Gershgorin lower-bound shift-invert ARPACK (`eigsh`), and Lanczos iteration for large 2D/3D systems.
* **Independent Verification (`schrodinger.reliability`):** Read-only 5-status classification (`VERIFIED`, `VERIFIED_WITH_WARNINGS`, `APPROXIMATELY_VERIFIED`, `FAILED`, `INSUFFICIENT_REFERENCE_DATA`), local/global discrete and continuous error norms, Richardson extrapolation, condition number estimation, and `float64` vs. `float32` precision audits.

### E. Research Tools
* **Experiment Laboratory (`schrodinger.laboratory`):** 14 immutable experiment templates, 9-stage retryable workflows, synchronous/asynchronous execution with cancellation, resource limits, and JSON/CSV/NPZ persistence.
* **Research Workflows (`schrodinger.research`):** Unified 1D/2D/3D simulation orchestrator, 13-stage dependency-aware DAG workflows, linear/log/random/Latin Hypercube/adaptive parameter sweeps, SciPy parameter optimization (`Nelder-Mead`, `Powell`, `BFGS`, `L-BFGS-B`, `differential_evolution`, `least_squares`), local/Monte Carlo sensitivity & uncertainty propagation, SHA-256 versioned datasets, reproducibility manifests, and JSON/Markdown/HTML/PDF report generation.

---

## Mathematical Foundation

### Time-Independent Schrödinger Equation (TISE)
Stationary quantum states $\psi(\mathbf{r})$ of a non-relativistic spinless particle of mass $m$ in a static potential $V(\mathbf{r})$ satisfy the Hermitian eigenvalue problem:

$$\hat{H}\psi(\mathbf{r}) = E\psi(\mathbf{r})$$

where the Hamiltonian operator in $d \in \{1, 2, 3\}$ Cartesian dimensions is:

$$\hat{H} = -\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf{r}), \qquad \nabla^2 = \sum_{\alpha=1}^{d} \frac{\partial^2}{\partial r_\alpha^2}$$

* **Wavefunction & Probability Density:** $\psi(\mathbf{r}) \in L^2(\mathbb{R}^d)$ is a complex-valued probability amplitude whose squared modulus $\rho(\mathbf{r}) = \vert{}\psi(\mathbf{r})\vert{}^2 = \psi^*(\mathbf{r})\psi(\mathbf{r})$ defines the spatial probability density normalized via:

$$\int_{\Omega} \vert{}\psi(\mathbf{r})\vert{}^2 \, d^d r = 1$$

* **Energy Eigenvalues & Hermiticity:** For real potentials $V(\mathbf{r}) \in \mathbb{R}$, $\hat{H} = \hat{H}^\dagger$ ensures real energy eigenvalues $E_n \in \mathbb{R}$ and orthogonal eigenstates $\langle \psi_m \vert{} \psi_n \rangle = \delta_{mn}$ for distinct energies.

### Time-Dependent Schrödinger Equation (TDSE)
In 1D, time evolution of a quantum state $\psi(x, t)$ is governed by:

$$i\hbar \frac{\partial \psi(x, t)}{\partial t} = \hat{H}(t)\psi(x, t)$$

For a time-independent Hermitian Hamiltonian, the propagator $\hat{U}(t, t_0) = \exp\!\left(-\frac{i}{\hbar}\hat{H}(t - t_0)\right)$ is unitary, conserving total probability norm and expectation energy $\langle \hat{H} \rangle$.

### Discretization & Boundary Conditions
Continuous spatial domains are discretized on uniform Cartesian grids with spacing $\Delta x_\alpha$ supporting homogeneous **Dirichlet** ($\psi\vert{}_{\partial\Omega} = 0$), **Neumann** ($\partial_n \psi\vert{}_{\partial\Omega} = 0$), and **Periodic** boundary conditions. Second derivatives are approximated with 2nd-order ($O(\Delta x^2)$) or 4th-order ($O(\Delta x^4)$) central finite differences and lifted to 2D/3D via sparse Kronecker sums:

$$T_{2D} = -\frac{\hbar^2}{2m}\left(D_x \otimes I_y + I_x \otimes D_y\right), \qquad T_{3D} = -\frac{\hbar^2}{2m}\left(D_x \otimes I_y \otimes I_z + I_x \otimes D_y \otimes I_z + I_x \otimes I_y \otimes D_z\right)$$

Both dimensionless natural units ($\hbar = m = k_B = 1$) and SI units are supported with explicit unit-consistency enforcement. Full derivations are documented in [`docs/mathematical_foundation.md`](docs/mathematical_foundation.md) and [`docs/multidimensional_solver.md`](docs/multidimensional_solver.md).

---

## Supported Physics Models

| Physics Model | Description | Implementation Status |
| :--- | :--- | :--- |
| **1D Stationary TISE** | Bound states for 12 built-in potentials + algebraic/piecewise custom potentials | **Fully Implemented** |
| **2D Stationary TISE** | Infinite box, isotropic/anisotropic QHO, separable, double well, finite barrier | **Fully Implemented** |
| **3D Stationary TISE** | Infinite cubic box, isotropic/anisotropic QHO, separable, spherical, soft-core Coulomb | **Fully Implemented** |
| **1D Time-Dependent TDSE** | RK4, Crank–Nicolson, and Split-Operator FFT (static & time-dependent potentials) | **Fully Implemented** |
| **2D / 3D Time-Dependent TDSE** | Multidimensional time propagation | **Not Implemented** |
| **1D Quantum Tunneling & Scattering** | Transfer-matrix $R(E)$, $T(E)$, resonances, and wavepacket barrier scattering | **Fully Implemented** |
| **1D Coupled-Channel Systems** | $N$-channel Hermitian block Hamiltonians, eigenstates, and Rabi population transfer | **Fully Implemented** |
| **Perturbation & Variational Theory** | 1st/2nd-order non-degenerate, degenerate splitting, variational & Rayleigh–Ritz | **Fully Implemented** |
| **Density Matrices & Quantum Channels** | Purity, von Neumann/linear/Rényi entropy, coherence, Kraus CPTP channels, von Neumann evolution | **Fully Implemented** |
| **Bipartite Quantum Entanglement** | Partial trace, pure-state Schmidt decomposition & entanglement entropy (no mixed-state PPT/witnesses) | **Partially Implemented** |
| **Quantum Statistical Mechanics** | Canonical, microcanonical, finite-sector grand canonical ensembles, BE/FD distributions | **Fully Implemented** |
| **Many-Body / Relativistic / Open Lindblad** | Interacting many-body Fock solvers, Dirac/Klein–Gordon, continuous Lindblad dynamics | **Not Implemented** |

---

## Technical Architecture

```text
Schrodinger-Equation-Solver/
├── schrodinger/                     # Core Python package (v1.0.0)
│   ├── __init__.py                  # Unified public API exports & version
│   ├── _version.py                  # Single source of truth: __version__ = "1.0.0"
│   ├── api.py                       # QuantumSimulation, System, Solver, Result, Analysis
│   ├── exceptions.py                # SchrodingerSolverError & 12 domain exceptions
│   ├── logging_config.py            # Centralized logging & numerical warning utilities
│   ├── benchmarks_v1.py             # 18-model scientific benchmark validation suite
│   ├── demos.py                     # 12 end-to-end public API demonstrations
│   ├── ui.py                        # Decoupled 22-section HTML5 platform interface
│   ├── core/                        # Abstract interfaces & base definitions
│   ├── potentials/                  # 1D foundational & advanced potential library
│   ├── numerical/                   # SpatialGrid & 2nd/4th-order FiniteDifferenceEngine
│   ├── operators/                   # Kinetic, potential & sparse/dense Hamiltonians
│   ├── analysis/                    # Hermiticity & spectral bounds validation
│   ├── solvers/                     # Dense/sparse Hermitian eigensolvers & degeneracy
│   ├── wavefunctions/               # Reconstruction, normalization, phase, orthogonality
│   ├── observables/                 # Position, momentum & Heisenberg uncertainty
│   ├── verification/                # Core analytical benchmark verification
│   ├── optimization/                # Tridiagonal/banded/shift-invert & LRU caching
│   ├── scattering/                  # Transfer-matrix tunneling & resonance analysis
│   ├── dynamics/                    # RK4, Crank–Nicolson & Split-Operator TDSE
│   ├── wavepackets/                 # Gaussian, plane-wave, coherent & superpositions
│   ├── coupled/                     # Multi-channel coupled Hamiltonians & Rabi dynamics
│   ├── perturbation/                # Perturbation theory, variational & Rayleigh–Ritz
│   ├── quantum_info/                # Density matrices, entropy, entanglement & channels
│   ├── statistical/                 # Thermal states, ensembles & BE/FD statistics
│   ├── visualization/               # Decoupled Matplotlib/Plotly visualizers & dashboard
│   ├── reliability/                 # Read-only verification, convergence & global audit
│   ├── laboratory/                  # 14 templates, 9-stage workflows & data storage
│   ├── multidim/                    # 1D/2D/3D Cartesian grids, potentials & solvers
│   └── research/                    # Orchestration, sweeps, optimization, datasets & reports
├── schrodinger_solver/
│   └── __init__.py                  # Convenience public import alias for `schrodinger`
├── docs/                            # 25 technical guides covering Milestones 1–25
├── tests/                           # Comprehensive Pytest unit, physics & release suites
├── pyproject.toml                   # PEP 621 package & optional dependency metadata
├── requirements.txt                 # Core, visualization, and test dependencies
├── CHANGELOG.md                     # Version history from v0.1.0 to v1.0.0
├── CITATION.cff                     # Machine-readable software citation metadata
├── CONTRIBUTING.md                  # Contribution guidelines & PR checklist
├── LICENSE                          # BSD-3-Clause License
├── RELEASE_NOTES_v1.0.0.md          # v1.0.0 release summary & capability matrix
├── setup_project.sh                 # Project setup helper script
└── README.md
```

### Major Module Responsibilities
| Package / Module | Primary Responsibility |
| :--- | :--- |
| `schrodinger.api` & `schrodinger_solver` | Unified user-facing entry points (`QuantumSimulation`, `QuantumResult`, etc.) |
| `schrodinger.potentials`, `numerical`, `operators`, `solvers`, `wavefunctions`, `observables` | Foundational 1D spatial discretization, Hamiltonian assembly, solving, and observables |
| `schrodinger.optimization` | Fast direct tridiagonal/banded solvers, shift-invert ARPACK, and computation caching |
| `schrodinger.scattering`, `dynamics`, `wavepackets` | 1D stationary scattering/tunneling and time-dependent wavepacket propagation |
| `schrodinger.coupled`, `perturbation`, `quantum_info`, `statistical` | Advanced multi-channel, perturbative/variational, quantum information, and thermal physics |
| `schrodinger.multidim` | 1D/2D/3D Cartesian grids, potentials, sparse Kronecker-sum Hamiltonians, and solvers |
| `schrodinger.visualization` & `schrodinger.ui` | Decoupled Matplotlib/Plotly figures, animations, figure export, and HTML5 interfaces |
| `schrodinger.reliability` | Independent read-only verification, error norms, Richardson extrapolation, and stability audits |
| `schrodinger.laboratory` & `schrodinger.research` | Automated experiments, DAG research workflows, LHS sweeps, optimization, sensitivity, datasets, and reporting |

---

## Technology Stack

| Technology | Requirement | Role in Project |
| :--- | :--- | :--- |
| **Python** | `>=3.9` (Core) | Primary language, type annotations, modular package architecture |
| **NumPy** | `>=1.24.0` (Core) | Vectorized grids, complex wavefunctions, FFTs, binary `.npz` storage |
| **SciPy** | `>=1.10.0` (Core) | Sparse CSR matrices, `eigh`/`eigsh`/`eigh_tridiagonal`, Simpson quadrature, optimization, special functions |
| **SymPy** | `>=1.12` (Core) | Symbolic expression support for mathematical foundations |
| **Matplotlib** | `>=3.7.0` (Optional `[viz]`) | Publication-quality static plots (PNG, SVG, PDF), animations, multi-page PDF reports |
| **Plotly** | `>=5.18.0` (Optional `[viz]`) | Interactive 1D/2D/3D web figures, isosurfaces, playback sliders, HTML dashboards |
| **Pytest** | `>=7.4.0` (Optional `[dev]`) | Automated unit, integration, physics benchmark, and regression test suite |
| **h5py / Numba / CuPy** | Optional (`[hdf5]`, `[accel]`, `[gpu]`) | Optional HDF5 dataset export and runtime-probed acceleration (CPU-only execution is always supported) |

---

## Installation Guide

### 1. Prerequisites
* Python `3.9` or newer
* `pip` and `git`

### 2. Clone the Repository
```bash
git clone [https://github.com/debo-flow/Schrodinger-Equation-Solver.git](https://github.com/debo-flow/Schrodinger-Equation-Solver.git)
cd Schrodinger-Equation-Solver
```

### 3. Create and Activate a Virtual Environment
**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 4. Install the Package and Dependencies
* **Core CPU-only installation (`numpy`, `scipy`, `sympy`):**
  ```bash
  pip install .
  ```
* **With scientific visualization (`matplotlib`, `plotly`):**
  ```bash
  pip install ".[viz]"
  ```
* **Editable development installation with test and visualization dependencies:**
  ```bash
  pip install -e ".[dev]"
  ```
* **Optional extensions:**
  ```bash
  pip install ".[hdf5]"   # Optional HDF5 dataset support
  pip install ".[all]"    # Visualization + HDF5
  ```

### 5. Verify the Installation
```bash
python -c "import schrodinger_solver as qs; print(qs.__version__, qs.QuantumSimulation().solve(3).energies)"
```

---

## Quick Start

The unified public API is importable from either `schrodinger_solver` or `schrodinger`.

### 1D Quantum Harmonic Oscillator
```python
from schrodinger_solver import QuantumSimulation

simulation = QuantumSimulation(
    dimension=1,
    potential="harmonic_oscillator",
    mass=1.0,
    omega=1.0,
    grid_points=250
)

result = simulation.solve(number_of_states=5)
print("Calculated eigenvalues:", result.energies)

# Independent Milestone 21 analytical verification
verification = result.verify(profile="standard")
print("Verification status:", verification.status.value)

# Ground-state observables & Heisenberg uncertainty check
observables = result.analyze(state_index=0)
print("Heisenberg satisfied:", observables["heisenberg_satisfied"])

# Export structured results (.json, .csv, .npz, or .md)
result.export("outputs/harmonic_oscillator.json")

# Optional plots (requires `pip install ".[viz]"`)
fig_wf, _ = result.plot_wavefunctions(component="density", backend="matplotlib")
fig_spec, _ = result.plot_energy_spectrum(backend="matplotlib")
```

### 2D and 3D Stationary Simulations
```python
from schrodinger_solver import QuantumSimulation

# 2D Isotropic Harmonic Oscillator: analytical E(nx, ny) = nx + ny + 1
res_2d = QuantumSimulation(
    dimension=2,
    potential="harmonic_oscillator",
    grid_points=35
).solve(number_of_states=6)
print("2D QHO energies:", res_2d.energies)

# 3D Infinite Cubic Box: analytical E(nx, ny, nz) = (pi^2 / 2) * (nx^2 + ny^2 + nz^2)
res_3d = QuantumSimulation(
    dimension=3,
    potential="infinite_cubic_box",
    grid_points=15
).solve(number_of_states=4)
print("3D Box energies:", res_3d.energies)
```

---

## Examples and Demonstrations

Built-in runnable demonstrations and research examples are packaged directly in `schrodinger/demos.py`, `schrodinger/laboratory/examples.py`, `schrodinger/multidim/examples.py`, and `schrodinger/research/examples.py`.

| Example | Physical System & Model | Execution Command | Expected Qualitative Output & Interpretation |
| :--- | :--- | :--- | :--- |
| **Infinite Square Well (1D)** | Rigid box $V=0$ on $[0, 1]$, $E_n = n^2\pi^2/2$ | `python -c "from schrodinger.demos import demo_2_infinite_square_well; print(demo_2_infinite_square_well())"` | Energies scale quadratically ($1:4:9:16$); verification status `VERIFIED`. |
| **Harmonic Oscillator (1D)** | Parabolic well $V = \frac{1}{2}m\omega^2 x^2$, $E_n = \hbar\omega(n+\frac{1}{2})$ | `python -c "from schrodinger.demos import demo_1_harmonic_oscillator_1d; print(demo_1_harmonic_oscillator_1d())"` | Uniformly spaced eigenvalues $[0.5, 1.5, 2.5, 3.5, 4.5]$; status `VERIFIED`. |
| **Quantum Tunneling** | Rectangular barrier ($V_0=5.0, L=1.0, E=3.0$) | `python -c "from schrodinger.demos import demo_3_quantum_tunneling; print(demo_3_quantum_tunneling())"` | Sub-barrier non-zero transmission $0 < T < 1$ with conservation error $\vert{}R + T - 1\vert{} < 10^{-10}$. |
| **Gaussian Wavepacket** | Free particle ($x_0=-2, \sigma=0.8, k_0=2, t_{\text{end}}=0.5$) | `python -c "from schrodinger.demos import demo_4_gaussian_wavepacket; print(demo_4_gaussian_wavepacket())"` | Norm stays $\approx 1.0$; center translates at group velocity $v_g = \hbar k_0 / m$ while spreading. |
| **Double-Well Potential (2D)** | Bistable quartic well $V(x, y) = a x^4 - b x^2 + \frac{1}{2}k_y y^2 + c x^2 y^2$ | `python -c "from schrodinger.multidim.examples import example_5_double_well_2d; print(example_5_double_well_2d())"` | Symmetric/antisymmetric tunneling doublet splitting $E_1 - E_0$ smaller than excited gaps. |
| **2D Quantum System** | 2D isotropic harmonic oscillator ($29\times 29$ grid) | `python -c "from schrodinger.demos import demo_9_harmonic_oscillator_2d; print(demo_9_harmonic_oscillator_2d())"` | Shell energies $\approx [1, 2, 2, 3, 3, 3]$ exhibiting $(1, 2, 3)$ degeneracies. |
| **3D Quantum System** | 3D infinite cubic box ($13\times 13\times 13$ grid) | `python -c "from schrodinger.demos import demo_10_infinite_cubic_box_3d; print(demo_10_infinite_cubic_box_3d())"` | Non-degenerate ground state $E_{111} \approx \frac{3\pi^2}{2}$ followed by a 3-fold degenerate excited triplet. |

Run all 12 release demonstrations or all 7 research workflow examples:
```bash
python -c "from schrodinger.demos import run_all_demos; print(list(run_all_demos().keys()))"
python -c "from schrodinger.research.examples import run_all_research_examples; print(list(run_all_research_examples().keys()))"
```

---

## Scientific Visualization

The visualization subsystem (`schrodinger.visualization`, `schrodinger.multidim.visualization`, `schrodinger.research.reporting`, and `schrodinger.ui`) is strictly decoupled from core physics calculations and supports both **Matplotlib** (static publication figures) and **Plotly** (interactive browser exploration).

### Available Visualizations
* **1D Plots:** Potential curves with classical turning points and discontinuity breaks, real/imaginary/complex wavefunctions, probability densities with cumulative distributions (CDF), eigenstates overlaid on potentials (with explicit separation between physical energies $E_n$ and visual scaling), scattering waves and $R(E)/T(E)$ spectra, and precomputed TDSE wavepacket animations.
* **Advanced Plots:** Multi-channel coupled densities and Rabi trajectories, perturbation level-shift and Rayleigh–Ritz convergence curves, complex density-matrix heatmaps, Schmidt spectra, thermodynamic $T$-sweeps ($U, F, S, C_V, \ln Z$), Bose–Einstein/Fermi–Dirac distributions, parameter-response curves, optimization convergence, and sensitivity rankings.
* **2D & 3D Plots:** 2D probability density heatmaps and contours, 2D potential landscapes/surfaces, 3D orthogonal XY/XZ/YZ probability slices, and interactive Plotly 3D isosurfaces.
* **Export Formats:** Raster `PNG` (configurable DPI/transparency), vector `SVG` and `PDF`, interactive `HTML`, plus underlying numerical data in `CSV` and `JSON` via `ScientificExportEngine`.

### Generating Figures Locally
No pre-rendered static screenshots are committed to the repository in `v1.0.0`. Generate figures locally with `[viz]` installed:
```python
from schrodinger_solver import QuantumSimulation
from schrodinger.visualization import ScientificExportEngine

res = QuantumSimulation(dimension=1, potential="harmonic_oscillator").solve(number_of_states=4)
fig, _ = res.plot_energy_spectrum(backend="matplotlib")
ScientificExportEngine.export_figure(fig, "docs/images/harmonic_eigenstates.png", dpi=300)
```

---

## Testing and Validation

Automated verification is implemented with **Pytest** under `tests/`, spanning unit tests, integration tests, analytical benchmarks, grid/time-step convergence studies, multidimensional solvers, dataset integrity, visualization data validation, and v1.0.0 release API checks.

### Running the Test Suite
```bash
# Run all tests
pytest -v

# Run targeted suites
pytest tests/test_v1_release.py -v
pytest tests/test_multidimensional.py -v
pytest tests/test_reliability.py -v
```

### Running the 18-Model Scientific Benchmark Suite
```bash
python -c "from schrodinger.benchmarks_v1 import FinalScientificBenchmarkSuite; r = FinalScientificBenchmarkSuite().run_all(); print(f\"{r['passed']}/{r['total_benchmarks']} passed | all_passed={r['all_passed']}\")"
```

The benchmark suite covers: Infinite Square Well, Finite Square Well, 1D Harmonic Oscillator, Quartic Anharmonic Oscillator, Free Particle, Quantum Tunneling, Gaussian Wavepacket, Double Well, Coupled Two-Channel System, Perturbative Harmonic Oscillator, Variational Ground State, Two-Level System, Bell State, Thermal Harmonic Oscillator, 2D Infinite Square Well, 2D Harmonic Oscillator, 3D Infinite Cubic Box, and 3D Harmonic Oscillator.

---

## Performance

* **Sparse vs. Dense Computation:** 1D Hamiltonians route to $O(N)$ tridiagonal (`eigh_tridiagonal`) or banded (`eig_banded`) solvers when applicable, and sparse CSR operators otherwise. 2D and 3D Hamiltonians assemble sparse Kronecker-sum CSR matrices by default (5-point stencil in 2D, 7-point stencil in 3D for 2nd-order differences) and block accidental dense allocations above configurable thresholds.
* **Memory Guardrails:** `MultiDimensionalGrid.estimate_memory(...)` estimates coordinate, wavefunction, and sparse matrix memory before allocation and raises a `MemoryError` when `max_memory_mb` is exceeded. `ComputationalResourceManager` monitors CPU time and peak memory (`tracemalloc`) during automated experiments.
* **Multidimensional Scaling:** Because active matrix dimension scales as $N_x N_y$ in 2D and $N_x N_y N_z$ in 3D, typical CPU-friendly grids are $31\times 31$ to $101\times 101$ in 2D and $13^3$ to $35^3$ in 3D.
* **Caching & Optional Acceleration:** `OptimizationEngine`, `ExperimentExecutor`, and `QuantumSimulationOrchestrator` provide bounded SHA-256 LRU caching. `ScientificPerformanceEngine` profiles dense vs. sparse, grid scaling, and time integrators, supports bounded CPU thread-pool parallelism for independent tasks, and probes optional `numba`/`cupy` availability while keeping CPU-only NumPy/SciPy as the fully supported baseline.

---

## Scientific Reliability

The verification layer (`schrodinger.reliability`) operates in strictly **read-only** mode—it never silently mutates solver outputs, alters floating-point precision, or coerces invalid density matrices into valid states.

* **Invariant Audits:** Checks operator Hermiticity ($\max |H - H^\dagger|$), eigenpair residuals ($\|H\psi_n - E_n\psi_n\|_2 / (|E_n| + 1)$), continuous normalization ($\int |\psi|^2 d^d r = 1$), mutual orthogonality, probability conservation ($R + T = 1$ and $\|\psi(t)\|^2 = 1$), density-matrix positivity/trace, and thermodynamic identities ($F = U - TS$, $C_V = \operatorname{Var}(E)/(k_B T^2)$).
* **Convergence & Stability:** Computes discrete and continuous $L_1$/$L_2$/$L_\infty$ errors, global-phase-aligned complex wavefunction errors, empirical convergence orders $p$, three-grid Richardson extrapolation (with explicit assumption checks), matrix condition number estimates, and `float64` vs. `float32` sensitivity diagnostics.
* **Verification vs. Experimental Validation:** Analytical comparisons and numerical cross-checks certify **mathematical and numerical consistency** of idealized models only. They do **not** constitute experimental validation against physical laboratory measurements.

---

## Project Roadmap

The project was developed incrementally across **25 milestones** culminating in `v1.0.0`:

| Phase | Milestones | Scope | Status (`v1.0.0`) |
| :--- | :--- | :--- | :--- |
| **1. Mathematical Foundations** | M1–M2 | Core interfaces, unit conventions, foundational 1D potentials | Completed |
| **2. Numerical Engine** | M3–M6 | Spatial discretization, 2nd/4th-order finite differences, Hamiltonians, Hermiticity validation | Completed |
| **3. Quantum Solvers** | M7–M12 | Eigenvalue solvers, wavefunctions, observables, analytical verification, solver optimization, advanced 1D potentials | Completed |
| **4. Advanced Quantum Physics** | M13–M19 | Scattering/tunneling, TDSE, wavepackets, coupled channels, perturbation/variational theory, quantum info, statistical mechanics | Completed (see limitations for mixed-state entanglement) |
| **5. Scientific Visualization** | M20 | Decoupled Matplotlib/Plotly visualizers, animations, parameter explorer, 11-section dashboard, figure export | Completed |
| **6. Verification & Reliability** | M21 | Independent read-only verification pipeline, 10-model reference library, Richardson extrapolation, reproducibility | Completed |
| **7. Research Automation** | M22, M24 | 14 experiment templates, 9/13-stage workflows, LHS/adaptive sweeps, optimization, sensitivity, binary datasets, reports | Completed |
| **8. Multidimensional Computation** | M23 | 1D/2D/3D Cartesian grids, 2D/3D potentials, sparse Kronecker-sum Hamiltonians, 2D/3D eigensolvers & visualization | Completed (stationary TISE; 2D/3D TDSE planned post-v1.0) |
| **9. Final Integration & Release** | M25 | Unified `schrodinger_solver` public API, exception hierarchy, logging, 18-benchmark suite, 12 demos, packaging (`v1.0.0`) | Completed |

---

## Project Limitations

* **Physical Scope:** Models non-relativistic single-particle 1D/2D/3D Schrödinger systems, 1D coupled channels, finite-dimensional density matrices, and finite-sector grand canonical ensembles. Interacting many-body electronic structure (Hartree–Fock/DFT/CI), relativistic quantum mechanics (Dirac/Klein–Gordon), quantum field theory, continuous-time Lindblad open-system master equations, and curvilinear-coordinate PDE solvers are **not implemented** in `v1.0.0`.
* **Time-Dependent Dimensionality:** TDSE time propagation (`RK4`, `Crank–Nicolson`, `Split-Operator`) is implemented for 1D single-channel and 1D coupled-channel systems only; 2D and 3D time evolution is not yet implemented.
* **Entanglement Scope:** Subsystem von Neumann entropy and Schmidt decomposition certify entanglement strictly for **pure** bipartite states; mixed-state entanglement witnesses (e.g., PPT/negativity) are not implemented.
* **Discretization & Boundary Artifacts:** Finite spatial domains clip unbounded wavefunction tails if the box is too narrow; discrete spacing $\Delta x$ caps representable wavenumbers at the Nyquist limit $k_{\max} = \pi / \Delta x$; discontinuous step/barrier potentials reduce local finite-difference convergence order.
* **Memory & Hardware Constraints:** 3D Cartesian grids grow cubically ($O(N^3)$), limiting practical CPU resolutions without coarse meshes or high-memory workstations.
* **No Experimental Validation:** Passing software tests and analytical benchmarks verifies numerical accuracy against mathematical models, not experimental laboratory apparatus.

---

## Contributing

Contributions that strengthen numerical accuracy, test coverage, documentation, or modular extensions are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for full engineering standards and the PR checklist.

1. Fork the repository on GitHub.
2. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. Install development dependencies (`pip install -e ".[dev]"`), implement your changes with type hints and docstrings, and add independent analytical or reference tests under `tests/`.
4. Verify that the complete test suite passes:
   ```bash
   pytest -v
   ```
5. Commit your changes and open a Pull Request against `main`.

---

## License

This project is licensed under the **BSD-3-Clause License**. See the [`LICENSE`](LICENSE) file for full license text.

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) (also accessible via GitHub's **Cite this repository** button).

```bibtex
@software{schrodinger_equation_solver_v1_0_0,
  author  = {debo-flow},
  title   = {Schrödinger Equation Solver},
  version = {1.0.0},
  url     = {[https://github.com/debo-flow/Schrodinger-Equation-Solver](https://github.com/debo-flow/Schrodinger-Equation-Solver)}
}
```

---

## Acknowledgements

Built on the open-source Python scientific computing ecosystem, including **NumPy**, **SciPy**, **SymPy**, **Matplotlib**, **Plotly**, and **Pytest**.
