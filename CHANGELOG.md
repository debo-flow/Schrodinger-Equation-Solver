# Changelog

All notable changes to the **Schrödinger Equation Solver** project are documented in this file.

## [1.0.0] — Milestone 25: Feature-Complete Stable Release
### Added
- **Unified Public API (`schrodinger` & `schrodinger_solver`):** `QuantumSimulation`, `QuantumSystem`, `QuantumSolver`, `QuantumResult`, `QuantumConfiguration`, `QuantumAnalysis`, `QuantumExperiment`, and `QuantumResearchWorkflow`.
- **Standardized Exception Hierarchy & Logging:** `SchrodingerSolverError` with 12 domain-specific subclasses inheriting standard Python exceptions for backward compatibility, plus centralized `configure_logging()` / `get_logger()`.
- **System-Wide Numerical Audit Tools:** `GlobalErrorAnalyzer`, `NumericalStabilityValidator`, `PrecisionManager`, `RegressionTestManager`, and `ScientificConsistencyChecker`.
- **Final 18-Benchmark Scientific Suite (`schrodinger.benchmarks_v1`):** Independent analytical verification, numerical cross-validation, and physical consistency classification across 1D, 2D, and 3D quantum models.
- **Unified 22-Section User Interface (`schrodinger.ui`):** Decoupled responsive HTML5 workbench spanning all computational, verification, experiment, and research modules.
- **Final 12 End-to-End Demonstrations (`schrodinger.demos`):** Runnable demonstrations exercising all major public APIs.
- **Release Packaging:** PEP 621 `pyproject.toml` with optional dependency groups (`[viz]`, `[hdf5]`, `[accel]`, `[gpu]`, `[dev]`), `CONTRIBUTING.md`, `CITATION.cff`, and `RELEASE_NOTES_v1.0.0.md`.

### Changed
- Standardized version metadata across the repository via `schrodinger._version` (`1.0.0`).
- Lazy-loaded optional visualization backends (`matplotlib`, `plotly`) in top-level public APIs so core CPU computation works without optional packages installed.

## [0.24.0] — Milestone 24: Research Workflows & Scientific Computing Integration
- Unified 1D/2D/3D orchestration, 13-stage dependency-aware research workflows, LHS/adaptive parameter sweeps, SciPy parameter optimization, sensitivity & uncertainty propagation, versioned binary datasets, performance profiling, reproducibility manifests, 17-section reports, and 10-tab Research Workbench.

## [0.23.0] — Milestone 23: Multi-Dimensional (1D/2D/3D) Schrödinger Solver
- `Grid1D`/`Grid2D`/`Grid3D`, 2D/3D potential library, sparse Kronecker-sum Hamiltonians, sparse Hermitian 2D/3D eigensolvers, Cartesian observables & angular momentum, 2D/3D analytical benchmarks, and 2D/3D visualization.

## [0.22.0] — Milestone 22: Quantum Experiment Design & Automated Simulation Laboratory
- Versioned experiment configs, 14 immutable templates, 9-stage workflow with retry, sync/async controller, sweeps, comparisons, persistence, reporting, and 9-section Lab UI.

## [0.21.0] — Milestone 21: Scientific Verification, Error Estimation & Reliability Engine
- Read-only 5-status verification pipeline, local/global discrete & continuous error norms, 10-model analytical reference library, grid convergence & Richardson extrapolation, stability diagnostics, and reproducibility metadata.

## [0.20.0] — Milestone 20: Quantum Visualization & Interactive Analysis Engine
- Decoupled Matplotlib/Plotly visualizers across all domains, animation engine, interactive parameter explorer, 11-section dashboard, and PNG/SVG/PDF/HTML/CSV/JSON export.

## [0.18.0–0.19.0] — Milestones 18–19: Quantum Information & Statistical Mechanics
- Density matrices, purity, von Neumann/linear/Rényi entropies, coherence, partial trace, Schmidt decomposition, fidelity/trace distance, Kraus channels, von Neumann evolution, canonical/microcanonical/grand canonical ensembles, and Bose–Einstein/Fermi–Dirac statistics.

## [0.13.0–0.17.0] — Milestones 13–17: Scattering, TDSE, Wavepackets, Coupled Systems & Perturbation
- Transfer-matrix tunneling & resonances, RK4/Crank–Nicolson/Split-Operator TDSE, Gaussian/coherent/superposition wavepackets, multi-channel coupled Hamiltonians, Rayleigh–Schrödinger perturbation theory, variational & Rayleigh–Ritz solvers.

## [0.1.0–0.12.0] — Milestones 1–12: Core 1D TISE Architecture
- Potential library, uniform spatial grids, 2nd/4th-order finite differences, sparse Hamiltonians, Hermiticity validation, dense/sparse eigensolvers, wavefunction reconstruction, observables, analytical verification, solver optimization, and advanced 1D potentials.
