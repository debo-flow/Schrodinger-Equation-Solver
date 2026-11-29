# Advanced Quantum Simulation, Research Workflows & Scientific Computing Integration

This document details the architecture, orchestration model, workflow dependency graph, sampling/optimization/sensitivity methods, dataset storage schema, performance profiling, reproducibility guarantees, and 7 end-to-end research examples implemented in `schrodinger.research` (introduced in `v0.24.0`).

## 1. Unified Simulation Orchestration (`orchestrator.py`)
`QuantumSimulationOrchestrator` routes `SimulationTask` specifications to existing computational engines without reimplementing solvers:
* **1D Workloads:** Dispatches to `ExperimentExecutor` (covering stationary bound states, tunneling/scattering, Gaussian wavepackets, wavepacket scattering, coupled channels, perturbation theory, variational ground states, density matrices, entanglement, thermal systems, and coherent evolution).
* **2D & 3D Workloads:** Dispatches to `EigenvalueSolver2D`, `EigenvalueSolver3D`, `MultiDimensionalObservableEngine`, and `MultiDimensionalVerificationAdapter`.
* **DAG Task Pipelines:** `SimulationDependencyResolver` topologically sorts multi-task `SimulationPipeline` graphs and detects circular dependencies before execution begins.

## 2. 13-Stage Automated Research Workflow (`workflow.py`)
`ResearchWorkflow` tracks 13 standardized stages:
1. `RESEARCH_CONFIGURATION`
2. `PHYSICAL_MODEL_SELECTION`
3. `PARAMETER_INITIALIZATION`
4. `POTENTIAL_CONSTRUCTION`
5. `HAMILTONIAN_CONSTRUCTION`
6. `NUMERICAL_SOLVER_SELECTION`
7. `SIMULATION_EXECUTION`
8. `OBSERVABLE_ANALYSIS`
9. `SCIENTIFIC_VERIFICATION`
10. `RESULT_COMPARISON`
11. `VISUALIZATION`
12. `REPORT_GENERATION`
13. `DATASET_EXPORT`

`WorkflowValidator` verifies acyclic dependency graphs and prerequisite completeness prior to execution. If any stage raises an error, execution halts immediately, marks the workflow `FAILED`, preserves completed upstream context for safe resumption (`resume=True`), and never silently reports success.

## 3. Advanced Parameter Sweeps (`sweeps.py`)
`AdvancedParameterSweepEngine` extends parameter sweeps with:
* **Linear (`linear`)**, **Logarithmic (`log`)**, and **Custom (`custom`)** grids.
* **Multi-Dimensional Cartesian Products** across arbitrary parameter paths.
* **Seeded Random Sampling (`random_uniform`, `random_normal`)** using `np.random.default_rng(seed)`.
* **Latin Hypercube Sampling (`lhs`)** stratifying each parameter axis into $N$ equal-probability bins for space-filling multi-parameter exploration.
* **Parameter Dependencies:** Optional callable rules deriving coupled parameters from sampled primary parameters.
* **Adaptive Refinement:** Automatically inserts midpoint samples inside intervals displaying the largest scalar observable variation $|\Delta O|$.

## 4. Scientific Parameter Optimization (`optimization.py`)
`ScientificParameterOptimizer` wraps SciPy optimizers:
* **Derivative-Free Local:** `Nelder-Mead`, `Powell` (suitable for noisy or non-differentiable objectives).
* **Gradient-Based Local:** `BFGS`, `L-BFGS-B` (supports box bounds).
* **Nonlinear Residual Fitting:** `least_squares` (supports parameter bounds for spectrum/observable calibration).
* **Stochastic Global Search:** `differential_evolution` (seeded, bounded).

**Scientific Honesty Constraint:** Local optimizers explicitly report `optimality_scope="local_optimum_only"`; even stochastic global searches report `optimality_scope="bounded_stochastic_global_search_not_mathematically_certified"` rather than certifying an unproven mathematical global minimum.

## 5. Sensitivity & Uncertainty Analysis (`sensitivity.py`)
* **Local Sensitivity:** Central finite difference $\frac{\partial O}{\partial p_i} \approx \frac{O(p_i + h) - O(p_i - h)}{2h}$ and dimensionless relative sensitivity $S_i^{\text{rel}} = \frac{p_i}{O}\frac{\partial O}{\partial p_i}$, ranked by absolute influence.
* **Linear Uncertainty Propagation:** For independent parameter uncertainties $\sigma_{p_i}$, $\sigma_O = \sqrt{\sum_i (\partial O / \partial p_i)^2 \sigma_{p_i}^2}$.
* **Monte Carlo Uncertainty Propagation:** Reproducible seeded sampling over parameter distributions yielding sample mean, standard deviation, and percentile confidence intervals.
* **Numerical vs. Physical Uncertainty:** Grid-resolution sensitivity (`grid_resolution_uncertainty`) and solver-tolerance sensitivity (`solver_tolerance_sensitivity`) quantify *numerical approximation error* only—explicitly separated from physical or experimental measurement uncertainty.

## 6. Scientific Dataset Schema (`datasets.py`)
`DatasetManager` stores versioned datasets (`schema_version = "1.0.0"`) inside `<root>/<dataset_id>/<version>/`:
* `metadata.json` — Physical units, numerical precision, grid configuration, solver configuration, reproducibility manifest, and SHA-256 array checksums.
* `arrays.npz` — Compressed binary NumPy storage for all multi-dimensional arrays (never serialized as huge JSON text).
* `table.csv` — Flat tabular export of scalar/1D series.
* `dataset.h5` (optional) — Written when `h5py` is installed and HDF5 export is requested.

## 7. Performance Profiling & Optional Acceleration (`performance.py`)
`ScientificPerformanceEngine` measures wall-clock duration, peak memory (`tracemalloc`), dense vs. sparse Hamiltonian cost, 1D/2D/3D workloads, grid-size scaling exponents ($t \propto N^\alpha$), and integrator runtimes. Optional `numba` and `cupy` backends are probed dynamically without introducing mandatory dependencies; CPU execution is always the fully validated baseline.

## 8. Reproducibility & Uncontrolled Factors (`reproducibility.py`)
Every `SimulationManifest` records software/Python/dependency versions, OS/CPU metadata, physical constants, precision, grid, boundary conditions, solver tolerances, random seeds, configuration SHA-256 hashes, and dataset checksums—while explicitly enumerating uncontrolled environmental factors (hardware floating-point rounding order, multithreaded BLAS reduction order, and OS thread scheduling).

## 9. Runnable Research Examples (Examples 1–7)
Implemented in `schrodinger/research/examples.py`, each demonstrating **Configuration → Execution → Analysis → Verification → Visualization → Export**:
1. **Example 1:** Harmonic oscillator energy vs. frequency sweep.
2. **Example 2:** Quantum tunneling transmission vs. barrier height sweep.
3. **Example 3:** Double-well potential parameter optimization to target ground energy.
4. **Example 4:** Gaussian wavepacket time evolution with state/dynamics analysis.
5. **Example 5:** Thermal harmonic oscillator thermodynamic analysis across temperatures.
6. **Example 6:** 2D quantum harmonic oscillator parameter study.
7. **Example 7:** 3D infinite potential box grid convergence study.
