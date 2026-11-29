# Quantum Experiment Design & Automated Simulation Laboratory

This document describes the orchestration architecture, template library, workflow pipeline, data persistence schema, reproducibility guarantees, and worked scientific examples (Experiments A–F) implemented in `schrodinger.laboratory` (introduced in `v0.22.0`).

## 1. Orchestration Architecture
`schrodinger.laboratory` strictly separates **experiment orchestration** from **numerical physics**:
* **Zero Solver Duplication:** `ExperimentExecutor` dispatches directly to existing computational engines (`OptimizationEngine`, `ScatteringEngine`, `ResonanceAnalyzer`, `TimeDependentSchrodingerEngine`, `WavepacketDynamicsAnalyzer`, `CoupledQuantumSystem`, `PerturbationSystem`, `VariationalSolver`, `QuantumInformationEngine`, `ThermalQuantumSystem`), verifies outputs via `ScientificVerificationEngine`, and optionally builds `VisualizationEngine` figures.
* **9-Stage Tracked Workflow (`WorkflowPipeline`):**
  `CONFIGURATION` → `VALIDATION` → `INITIALIZATION` → `EXECUTION` → `ANALYSIS` → `VERIFICATION` → `VISUALIZATION` → `REPORTING` → `COMPLETION`.
  Each stage records timestamps, status, and errors. Failed stages can be safely retried without recomputing already-completed upstream stages.
* **Resource Safety (`ComputationalResourceManager`):** Estimates matrix dimensions, sweep count, and peak memory before launch; warns on expensive configurations; enforces configurable CPU time and memory ceilings; and tracks runtime via `time.perf_counter` and `tracemalloc`.

## 2. Predefined Experiment Template Library (14 Templates)
All templates are immutable definitions stored in `ExperimentTemplateLibrary`. Calling `ExperimentBuilder.from_template(name)` produces a fresh, customizable `ExperimentConfiguration` without mutating the registry template:

1. `infinite_square_well` — Rigid box confinement bound states
2. `harmonic_oscillator` — Parabolic potential eigenstates and uniform spacing
3. `finite_potential_well` — Evanescent bound states vs. transcendental reference
4. `quantum_tunneling` — Barrier transmission/reflection $T(E), R(E)$ and resonances
5. `double_well_potential` — Symmetric bistable tunneling doublet splitting
6. `gaussian_wavepacket_propagation` — Free-particle dispersion and group velocity
7. `wavepacket_scattering` — Time-dependent Gaussian wavepacket scattering off a barrier
8. `coupled_quantum_channel` — Multi-channel Hermitian block Hamiltonian & Rabi dynamics
9. `quantum_perturbation` — Non-degenerate 1st/2nd-order quartic perturbation vs. numerical
10. `variational_ground_state` — Rayleigh–Ritz parameterized ground-state upper bound
11. `density_matrix` — Pure/mixed density matrix purity, entropy, coherence & channels
12. `quantum_entanglement` — Bipartite Bell-state Schmidt decomposition & entropy
13. `thermal_quantum_system` — Canonical thermal density matrix, $U$, $F$, $S$, $C_V$ & sweep
14. `quantum_state_evolution` — Superposition / coherent state TDSE time propagation

## 3. Data Persistence & Versioned Schema (`v1.0.0`)
`ExperimentDataManager` stores each experiment inside `<storage_root>/<experiment_id>/`:
* `configuration.json` — Versioned experiment configuration (`schema_version: "1.0.0"`)
* `result.json` — Scalar results, analysis summaries, verification report, resource usage, and logs
* `arrays.npz` — Deduplicated NumPy arrays (wavefunctions, grids, densities, trajectories)
* `dataset.csv` — Tabular 1D numerical series (eigenvalues or spatial/time curves)
* `reproducibility.json` — Full `ReproducibilityMetadata`

Corrupted JSON, missing required fields, or incompatible schema versions raise explicit `ValueError` diagnostics rather than failing silently.

## 4. Scientific Experiment Examples (A–F)

### Experiment A: Harmonic Oscillator Energy Analysis
* **Mathematical Model:** $V(x) = \frac{1}{2}m\omega^2 x^2$, exact spectrum $E_n = \hbar\omega(n + \frac{1}{2})$.
* **Procedure:** Linearly sweep $\omega \in [0.5, 1.0, 1.5, 2.0]$ at fixed $m = \hbar = 1$ using `ParameterSweepEngine`.
* **Expected Qualitative Behavior:** Every bound energy eigenvalue scales linearly with $\omega$, preserving uniform level spacing $\Delta E = \hbar\omega$.
* **Validation:** Verified against `ReferenceSolutionManager.harmonic_oscillator` (`VERIFIED`).

### Experiment B: Quantum Tunneling Parameter Study
* **Mathematical Model:** Rectangular barrier $V_0$ of width $L$, exact transmission $T(E, L)$.
* **Procedure:** Multi-parameter sweep over barrier width $L \in [0.5, 1.0, 1.5]$ and incident energy $E \in [2.0, 4.0, 6.0]$ ($V_0 = 5.0$).
* **Expected Qualitative Behavior:** For $E < V_0$, transmission decays exponentially with width $L$; above barrier ($E > V_0$), $T$ rises toward unity with interference oscillations. Conservation $\vert{}R + T - 1\vert{} < 10^{-10}$ holds everywhere.
* **Validation:** Audited against exact rectangular barrier formulas.

### Experiment C: Gaussian Wavepacket Propagation
* **Mathematical Model:** Free particle $V(x) = 0$, $\psi(x, 0) = (2\pi\sigma_0^2)^{-1/4} e^{-(x-x_0)^2/(4\sigma_0^2) + i k_0 x}$.
* **Procedure:** Execute `gaussian_wavepacket_propagation` via Split-Operator propagation and compare $\langle x(t) \rangle$ and $\sigma(t)$ against exact free dispersion.
* **Expected Qualitative Behavior:** Packet center translates linearly at $v_g = \hbar k_0 / m$ while spatial width expands monotonically as $\sigma(t) = \sigma_0 \sqrt{1 + (\hbar t / (2m\sigma_0^2))^2}$.
* **Validation:** Norm preservation, static energy conservation, and exact complex $L^2$ agreement (`VERIFIED`).

### Experiment D: Perturbation Theory Comparison
* **Mathematical Model:** Quartic anharmonic oscillator $\hat{H} = \hat{H}_0 + \lambda x^4$.
* **Procedure:** Sweep $\lambda \in [0.005, 0.01, 0.02]$ and compare 1st-order vs. 2nd-order Rayleigh–Schrödinger energies against independent exact numerical eigenvalues.
* **Expected Qualitative Behavior:** For small $\lambda$, 2nd-order corrections reduce error by an order of magnitude compared to 1st-order; status is explicitly classified as `APPROXIMATELY_VERIFIED` rather than exact.

### Experiment E: Thermal Quantum System
* **Mathematical Model:** Canonical quantum harmonic oscillator at temperature $T$ with $\beta = 1/(k_B T)$.
* **Procedure:** Execute `thermal_quantum_system` and sweep $T \in [0.3, 0.8, 1.5]$.
* **Expected Qualitative Behavior:** Internal energy rises from zero-point energy $\frac{1}{2}\hbar\omega$ toward $k_B T$, entropy increases monotonically, ground-state population drops, and $C_V$ approaches $k_B$ (equipartition).
* **Validation:** Verified against exact analytical QHO thermodynamics (`VERIFIED`).

### Experiment F: Coupled Quantum Channels
* **Mathematical Model:** Two identical infinite square wells coupled by constant Hermitian off-diagonal term $\Delta$.
* **Procedure:** Sweep coupling strength $\Delta \in [0.0, 0.3, 0.6]$ and evolve an initial state localized in channel 0.
* **Expected Qualitative Behavior:** At $\Delta = 0$, no population transfers; for $\Delta > 0$, eigenstates hybridize ($50\%/50\%$) with energy splitting $\pm \Delta$, and time evolution drives coherent Rabi oscillations $P_1(t) = \sin^2(\Delta t/\hbar)$.
* **Validation:** Uncoupled-limit consistency, Hermiticity, and multi-component probability conservation (`VERIFIED`).

### Report Output Structure (JSON / Markdown / HTML)
Every experiment report generated by `ExperimentReportGenerator` exposes:
`experiment_id`, `experiment_title`, `objective`, `mathematical_model`, `physical_parameters`, `numerical_configuration`, `solver_information`, `simulation_results`, `energy_eigenvalues`, `relevant_observables`, `verification_status`, `verification_justification`, `numerical_error_estimates`, `execution_time_seconds`, `resource_usage`, `visualization_references`, `reproducibility_metadata`, and `known_limitations`.
