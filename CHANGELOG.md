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
## [1.1.0] — Milestone 26: Spectral Methods & Fourier-Based Quantum Solver
### Added
- **Spectral Methods Package (`schrodinger.spectral`):**
  - `FourierGrid`, `FourierFrequencyGrid`, and `SpectralGridManager` implementing strict half-open periodic grids $[x_{\min}, x_{\max})$ with `SpatialGrid` interoperability and `float32`/`float64` support.
  - `FourierTransformEngine` with complex-preserving FFT/IFFT, domain-shift Fourier series coefficients $c_k$, continuous-normalized momentum-space conversion $\tilde{\psi}(p)$, spectral filtering, and roundtrip Parseval verification.
  - `SpectralDifferentiationEngine` computing 1st, 2nd, and higher-order derivatives via $(ik)^n$ with even-$N$ Nyquist handling.
  - `PeriodicCompatibilityValidator`, `FourierKineticOperator` (dimensionless & SI units), and matrix-free `SpectralHamiltonian` ($O(N \log N)$ application plus Fourier-Galerkin matrix construction).
  - `SpectralEigenvalueSolver` supporting matrix-free kinetic-preconditioned `lobpcg`, matrix-free `eigsh`, and Fourier-Galerkin projection with eigenpair residual, normalization, and orthogonality checks.
  - `FourierTimeEvolutionSolver` implementing 2nd-order Strang Split-Operator propagation for static and midpoint-evaluated time-dependent periodic potentials with Nyquist aliasing diagnostics.
  - `SpectralConvergenceAnalyzer` comparing existing 2nd-order FDM against Fourier Spectral (Galerkin) and Fourier Pseudospectral methods, plus `SpectralBenchmarkSuite` (Benchmarks A–E with exact analytical and Mathieu references).
  - `SpectralVisualizer` integrated directly with `schrodinger.visualization.config.PlotManager` and `SpectralMethodEngine` facade.
- **Public API Integration:** Optional backward-compatible `solver_method="spectral"` and `"periodic_cosine"` / `"periodic_harmonic"` models in `QuantumSimulation` and `SpectralMethodEngine` export in `schrodinger` / `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/spectral_methods.md` and `tests/test_spectral.py`.
## [1.2.0] — Milestone 27: Finite Element Method (FEM) Quantum Solver
### Added
- **Finite Element Method Package (`schrodinger.fem`):**
  - `FEMMesh`, `FEMMesh1D`, `FEMNode`, `FEMElement`, `FEMConnectivity`, and `FEMMeshManager` supporting uniform, feature-clustered, piecewise discontinuity-aligned, and locally refined 1D meshes with `SpatialGrid` interoperability.
  - `P1LagrangeBasis` (linear) and `P2LagrangeBasis` (quadratic) shape functions, derivatives, affine Jacobians, interpolation, and partition-of-unity verification.
  - `FEMQuadratureEngine` with cached Gauss–Legendre rules, vectorized mesh integration, and polynomial exactness validation.
  - `FEMElementMatrixAssembler`, `FEMGlobalAssembler`, `FEMBoundaryConditionManager` (Dirichlet essential DOF elimination, Neumann natural BCs, Periodic DOF tying), and sparse `FEMHamiltonian` ($H = K + V$, SPD mass matrix $S$).
  - `FEMGeneralizedEigenvalueSolver` solving $H c = E S c$ via sparse shift-invert ARPACK (`eigsh` with `M=S`) and LAPACK `eigh`, plus `FEMWavefunction` for continuous arbitrary-point reconstruction, mass-matrix normalization, overlaps, and observables.
  - **2D Triangular FEM Foundation (`mesh2d.py`):** `FEMMesh2D` (with degenerate/inverted triangle rejection), `P1TriangleBasis` (with 7-point degree-5 triangle quadrature), vectorized sparse `FEM2DAssembler`, and `FEM2DSolver`.
  - **Benchmarks & Comparisons (`benchmarks.py`):** `FEMBenchmarkSuite` (Benchmarks A–E), `FEMConvergenceAnalyzer` (P1 vs. P2 uniform/non-uniform refinement), and boundary-consistent 3-way FDM vs. Fourier Spectral vs. FEM comparison.
  - **Visualization & Facade:** `FEMVisualizer` integrated with `PlotManager` (1D meshes, basis functions, eigenstates, convergence, 3-way comparison, 2D triangular meshes) and `FEMEngine`.
- **Public API Integration:** Added `solver_method="fem"`, `fem_order=1|2` in `QuantumSimulation` and exported `FEMEngine` in `schrodinger` / `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/finite_element_method.md` and `tests/test_fem.py`.
## [1.3.0] — Milestone 28: Adaptive Mesh Refinement & Non-Uniform Grid Engine
### Added
- **Adaptive Mesh Refinement Package (`schrodinger.adaptive`):**
  - `NonUniformGrid`, `AdaptiveGrid`, `GridNode`, `GridCell`, `GridManager`, `GridQualityAnalyzer`, and `validate_spectral_grid_compatibility` supporting uniform, non-uniform, density-controlled, hybrid, and refinement-tracked 1D grids with explicit Fourier-spectral incompatibility enforcement.
  - `NonUniformFDMOperators` and `NonUniformFDMSolver` implementing unequal-spacing 1st/2nd derivatives and exact dual-cell $M$-symmetrized sparse Hamiltonians.
  - `LocalErrorEstimator` (curvature, probability-density variation, potential variation heuristics) and `FEMErrorEstimator` (element interior residual + inter-element flux-jump a posteriori indicators) supporting complex wavefunctions and multi-state RMS aggregation.
  - `RefinementMarker` (Threshold, Max-Error, Dörfler bulk, Region-based, Potential-aware), `MeshRefinementManager` (with 2:1 balance enforcement), `MeshCoarseningManager` (with cooldown age and protected-node safeguards), and conforming 2D 1-to-4 red refinement (`refine_fem_mesh_2d_uniform`).
  - `WavefunctionTransferEngine` supporting exact nested FEM basis interpolation, $L^2$ Galerkin projection for coarsening, and cubic/linear non-uniform grid transfer with norm and error audits.
  - `AdaptiveEigenvalueSolver`, `AdaptiveConvergenceAnalyzer`, `AdaptiveSimulationController`, and `AdaptiveMeshRefinementEngine` with 7 explicit `ConvergenceStatus` codes and memory/element/iteration caps.
  - Experimental `AdaptiveTimeEvolutionInterface` and `AdaptiveCrankNicolsonPrototype` for adaptive-mesh 1D wavepacket propagation.
  - `AMRBenchmarkSuite` (Benchmarks 1–5 comparing Uniform FEM, Adaptive FEM, Uniform FDM, and Adaptive Non-Uniform FDM) and `AdaptiveVisualizationEngine` integrated with `PlotManager`.
- **Public API Integration:** Added `solver_method="adaptive_fem"` and `"adaptive_fdm"` to `QuantumSimulation` and exported `AdaptiveMeshRefinementEngine` in `schrodinger` / `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/adaptive_mesh_refinement.md` and `tests/test_adaptive.py`.
## [1.4.0] — Milestone 29: Advanced Boundary Conditions & Absorbing Boundary Engine
### Added
- **Advanced Boundary Conditions Package (`schrodinger.boundaries`):**
  - Unified boundary hierarchy (`DirichletBoundary`, `NeumannBoundary`, `RobinBoundary`, `PeriodicBoundary`, `MixedBoundary`, `OpenQuantumDomain`, `BoundaryValidationEngine`, `BoundaryConditionManager`) with full complex-value support, outward-normal sign conventions, and limiting-case consistency.
  - **Complex Absorbing Potential (`ComplexAbsorbingPotential`, `CAPProfile`):** Polynomial, smooth exponential, $C^2$ smooth-ramp, and custom absorbing profiles strictly separated from the physical domain with verified damping sign convention $V_{\text{eff}} = V - iW(x)$.
  - **Schrödinger PML Foundation (`PMLBoundary`, `PMLConfig`):** Complex coordinate stretching $s(x) = 1 + e^{i\theta}\sigma(x)$ integrated with both 1D FEM and 1D uniform/non-uniform FDM.
  - **Solver Integrators (`solvers.py`):** `FEMBoundaryIntegrator` (homogeneous & inhomogeneous Dirichlet/Neumann/Robin/Bloch-Periodic/CAP/PML), `FDMBoundaryIntegrator` (conservative unequal-spacing finite-volume formulation), and `SpectralBoundaryValidator` (explicitly rejecting non-periodic and PML configurations on `FourierGrid`).
  - **Open-Boundary TDSE & Probability Accounting (`dynamics.py`):** `OpenBoundaryTDSESolver` tracking remaining, physical-domain, and absorbed probabilities, outward interface probability currents, and exact Crank–Nicolson probability balance.
  - **Reflection, CAP Sweeps & Open Scattering (`analysis.py`, `benchmarks.py`):** `BoundaryReflectionAnalyzer` (against exact free-space Gaussian reference), `CAPParameterAnalyzer`, `OpenBoundaryScatteringEngine` (barrier & step scattering vs. momentum-averaged analytical $R, T$), and `BoundaryBenchmarkSuite` (Benchmarks 1–5).
  - **Visualization & Facade (`visualization.py`, `engine.py`):** `BoundaryVisualizer` integrated with `PlotManager` and `BoundaryConditionEngine` exported at package root.
- **Documentation & Tests:** Added `docs/advanced_boundaries.md`, `tests/test_boundaries.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `schrodinger/api.py`, `README.md`, and `CHANGELOG.md`.

## [1.5.0] — Milestone 30: Radial Schrödinger Equation & Spherical Coordinate Solver
### Added
- **Radial & Spherical Coordinate Package (`schrodinger.radial`):**
  - `SphericalCoordinates`, `SphericalCoordinateSystem`, `SphericalGrid`, and `SphericalIntegrationEngine` implementing physics-convention $(r, \theta, \phi)$ conversions, volume element $dV = r^2\sin\theta\,dr\,d\theta\,d\phi$, and Gauss–Legendre / periodic-trapezoidal solid-angle & 3D volume quadrature.
  - `RadialGrid`, `RadialMesh`, `RadialGridAnalyzer`, and `RadialGridManager` enforcing $r \ge 0$ with uniform, power-graded, exponential-graded, and discontinuity-aligned piecewise radial grids interoperable with `NonUniformGrid`, `AdaptiveGrid`, and `FEMMesh1D`.
  - `AngularMomentumState`, `AngularMomentumEngine`, `CentrifugalPotential` ($\hbar^2 l(l+1)/(2mr^2)$), and `SphericalHarmonicEngine` ($Y_l^m(\theta, \phi)$ with Condon–Shortley phase, conjugation symmetry, and $S^2$ orthonormality validation).
  - `RadialPotential` library (`FreeRadialPotential`, `SphericalInfiniteWell`, `SphericalFiniteWell`, `HarmonicOscillator3DRadial`, `CoulombRadialPotential` in atomic & SI units, `YukawaRadialPotential`, `SphericalBarrierPotential`, `RadialDoubleWellPotential`) preserving physical $1/r$ singularities without silent cutoffs.
  - `RadialHamiltonian`, `RadialBoundaryConfig`, `RadialWavefunction` (safe L'Hôpital $R(0) = u'(0^+)$ reconstruction, node counting, radial expectation values), and `FullWavefunction3D` ($\Psi_{nlm} = R_{nl} Y_l^m$).
  - `RadialFDMSolver`, `RadialFEMSolver` (P1/P2 reduced radial $Hc = ESc$), `RadialAdaptiveSolver` (Milestone 28 AMR integration), and `RadialEigenvalueSolver` (multi-$l$ channel sweeps).
  - `CentralPotentialAnalyzer`, `RadialBenchmarkSuite` (Hydrogen-like atom, 3D harmonic oscillator, and spherical infinite well via exact `brentq` spherical Bessel zeros), `RadialVerificationEngine`, `RadialVisualizationEngine`, and `RadialQuantumEngine`.
- **Documentation & Tests:** Added `docs/radial_schrodinger.md`, `tests/test_radial.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `schrodinger/__init__.py`, `schrodinger_solver/__init__.py`, `README.md`, and `CHANGELOG.md`.
## [1.6.0] — Milestone 31: Quantum Spin & Angular Momentum Engine
### Added
- **Quantum Spin & Angular Momentum Package (`schrodinger.spin`):**
  - `SpinQuantumNumber`, `QuantumSpinState`, `StateAnalyzer`, and exact half-integer quantum number validation (`s = 0, 1/2, 1, 3/2, ...`, `m_s = -s, ..., +s`, `dim(H) = 2s + 1`) with complex superposition, normalization, Bloch vector, basis transformation, and eigenstate verification support.
  - `PauliMatrices`, `AngularMomentumOperator`, `SpinOperators`, `OrbitalAngularMomentumOperators` (reusing Milestone 30's `AngularMomentumState` and `SphericalHarmonicEngine`), and `AngularMomentumAlgebra` (commutators, anticommutators, and full $\mathfrak{su}(2)$ commutation/Hermiticity validation).
  - `SpinMeasurementSimulator` computing exact Born-rule probabilities and eigenstates along $X, Y, Z$, or arbitrary unit vector $\hat{\mathbf{n}}$, with separate reproducible seeded Monte Carlo shot sampling.
  - `ClebschGordanEngine` (SymPy-backed exact Condon–Shortley $\langle j_1, m_1; j_2, m_2 | j, m\rangle$ with explicit selection rules and orthogonality checks) and `CombinedAngularMomentumSystem` ($\mathcal{H}_l \otimes \mathcal{H}_s$, $\mathbf{J} = \mathbf{L} + \mathbf{S}$, uncoupled vs. coupled basis transformations).
  - `SpinHamiltonian` and `SpinHamiltonianSolver` supporting spin-independent lifts, operator-built spin Hamiltonians, strict Hermiticity validation, dense/sparse diagonalization, and residual checks.
  - `SpinVisualizationEngine` (integrated with `PlotManager`) and top-level `QuantumSpinEngine` facade exported in `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/quantum_spin.md` (with 5 runnable examples), `tests/test_spin.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [1.7.0] — Milestone 32: Magnetic Field & Zeeman Effect Simulator
### Added
- **Magnetic Field & Zeeman Effect Package (`schrodinger.magnetic`):**
  - `MagneticConstants`, `get_magnetic_constants`, and unit conversion helpers (`constants.py`) sourcing CODATA SI constants ($e, m_e, \hbar, h, \mu_0, \mu_B, g_s$) directly from `scipy.constants`, alongside `"atomic"` and `"dimensionless"` unit modes.
  - `MagneticFieldModel` and `ExternalMagneticField` (`UniformMagneticField`) (`field.py`) with 3D vector validation, spherical orientation, magnitude/direction helpers, and extensibility hooks for future $\mathbf{B}(\mathbf{r}, t)$ fields.
  - `OrbitalMagneticMoment`, `SpinMagneticMoment`, and `TotalMagneticMoment` (`moments.py`) wrapping Milestone 31 operators with the exact negative electron charge convention $\boldsymbol{\mu}_L = -(\mu_B/\hbar)\mathbf{L}$ and $\boldsymbol{\mu}_S = -g_s(\mu_B/\hbar)\mathbf{S}$.
  - `ZeemanHamiltonianConfig` and `ZeemanHamiltonianBuilder` (`hamiltonian.py`) constructing validated Hermitian orbital-only, spin-only, combined, and intermediate-field ($H_0 + H_{\text{SO}} + H_Z$) Hamiltonians.
  - `lande_g_factor`, `WeakFieldZeemanAnalyzer` (with explicit $J=0$ handling and regime-validity warnings), `StrongFieldZeemanAnalyzer` (Paschen–Back uncoupled basis with optional first-order spin-orbit correction), and `IntermediateFieldSolver` (`regimes.py`).
  - `MagneticFieldSweepEngine` (`sweep.py`) supporting linear/logarithmic sweeps, degeneracy detection, computational point limits, and Hungarian eigenvector-overlap state tracking across crossings.
  - `DipoleTransitionAnalyzer` (`transitions.py`) computing electric-dipole frequencies $\nu = |\Delta E|/h$, $\pi / \sigma^+ / \sigma^-$ polarizations, and exact Wigner–Eckart matrix-element intensities via `ClebschGordanEngine`.
  - `ZeemanVisualizationEngine` (`visualization.py`, integrated with `PlotManager` + static/HTML export) and top-level `MagneticZeemanEngine` facade (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/magnetic_zeeman.md` (with 8 runnable examples), `tests/test_magnetic.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [1.8.0] — Milestone 33: Hydrogen Atom & Atomic Structure Solver
### Added
- **Hydrogen Atom & Atomic Structure Package (`schrodinger.hydrogen`):**
  - `HydrogenModelConfig`, `HydrogenPhysicsConstants`, and `create_hydrogen_coulomb_potential` (`foundation.py`) implementing reduced mass $\mu = m_e m_N / (m_e + m_N)$ vs. infinite nuclear mass approximations in atomic and SI units while reusing Milestone 30's exact singular `CoulombRadialPotential`.
  - `HydrogenQuantumNumbers`, `orbital_letter`, and `HydrogenDegeneracyAnalyzer` (`quantum_numbers.py`) validating $(n, l, m_l, s=\tfrac{1}{2}, m_s)$ with spectroscopic notation and ideal Coulomb degeneracies $g_n = n^2$ ($2n^2$ with spin).
  - `HydrogenEnergyEngine` (`energies.py`) calculating analytical levels $E_n$, binding energies, transition frequencies, and reduced-mass vs. infinite-mass comparisons for $Z = 1, 2, 3, \dots$.
  - `HydrogenRadialWavefunction` and `HydrogenWavefunction` (`wavefunctions.py`) implementing log-gamma (`gammaln`) overflow-safe Laguerre radial functions, exact Golub–Welsch radial nodes, and full 3D states $\Psi_{nlm} = R_{nl} Y_l^m$ reusing Milestone 30's `SphericalHarmonicEngine`.
  - `AtomicOrbital` (complex orbitals + real unitary combinations $s, p_x, p_y, p_z, d_{xy}, d_{xz}, d_{yz}, d_{x^2-y^2}, d_{z^2}$) and `HydrogenProbabilityAnalyzer` (`orbitals.py`) clearly separating $|R(r)|^2$, $P(r) = r^2|R(r)|^2$, and $|\Psi|^2$, with enclosed-radius integrals and most-probable radius $r_{\text{mp}}$.
  - `HydrogenObservablesEngine` (`observables.py`) evaluating $\langle r \rangle, \langle r^2 \rangle, \langle 1/r \rangle, \langle 1/r^2 \rangle, \langle 1/r^3 \rangle$, radial moments with strict convergence/divergence guards, and Coulomb virial theorem verification ($\langle T \rangle = -E_n$, $\langle V \rangle = 2 E_n$).
  - `HydrogenNumericalValidator` (`numerical.py`) integrating Milestone 30 radial FDM/FEM solvers with analytical overlap, convergence studies, and finite-domain truncation tail diagnostics.
  - `HydrogenMagneticBridge` (`magnetic.py`) integrating Milestone 32 magnetic moments and Zeeman Hamiltonians for hydrogenic states.
  - `HydrogenVisualizationEngine` (`visualization.py`, integrated with `PlotManager`) and top-level `HydrogenAtom`, `HydrogenState`, and `HydrogenAtomEngine` (`atom.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/hydrogen_atom.md` (with 10 runnable examples), `tests/test_hydrogen.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [1.9.0] — Milestone 34: Spin-Orbit Coupling & Fine Structure Analysis

### Added
- **Spin-Orbit Coupling & Fine Structure Package (`schrodinger.fine_structure`):**
  - `FineStructureConstants` (`constants.py`) wrapping Milestone 33 reduced-mass/infinite-mass hydrogen constants with CODATA fine-structure constant $\alpha$ and speed of light $c$ from `scipy.constants`, plus `alpha_override` for verifying the $\alpha \to 0$ non-relativistic limit and spectroscopic conversions ($\text{eV}$, $\text{GHz}$, $\text{cm}^{-1}$).
  - `FineStructureQuantumNumbers` and `TotalAngularMomentumCoupling` (`angular.py`) validating coupled states $|n, l, s=\tfrac{1}{2}; j, m_j\rangle$ ($j = \tfrac{1}{2}$ exclusively for $l = 0$; $j = l \pm \tfrac{1}{2}$ for $l \ge 1$) and reusing Milestone 31's `CombinedAngularMomentumSystem` and `ClebschGordanEngine`.
  - `SpinOrbitInteraction` (Thomas factor $1/2$, $\mathbf{L}\cdot\mathbf{S} = \tfrac{1}{2}(J^2 - L^2 - S^2)$, exact zero for $l = 0$ without hiding the divergent $\langle 1/r^3 \rangle$ integral), `RelativisticKineticCorrection` (stable $-\langle (E_n - V)^2 \rangle / (2\mu c^2)$ quadrature avoiding 4th-order differentiation), and `DarwinCorrection` (exact Coulomb distributional identity $\nabla^2(1/r) = -4\pi\delta^3(\mathbf{r})$ for $l = 0$, vanishing for $l > 0$) (`terms.py`).
  - `AnalyticalFineStructureEngine` (`analytical.py`) evaluating the combined leading-order shift $\Delta E_{nj} = \frac{\mu c^2 (Z\alpha)^4}{2n^3}\left[\frac{3}{4n} - \frac{1}{j + 1/2}\right]$, verifying algebraic consistency against $\Delta E_{\text{rel}} + \Delta E_{\text{SO}} + \Delta E_{\text{D}}$ without double-counting, and grouping ideal Dirac $(n, j)$ degeneracies (e.g., $2s_{1/2}$ and $2p_{1/2}$).
  - `FineStructurePerturbationEngine` (`perturbation.py`) constructing and diagonalizing Hermitian $2(2l+1)$ subshell and full $2n^2$ degenerate principal-shell perturbation matrices, perturbative validity diagnostics ($Z\alpha < 0.25$), and Milestone 30 radial FEM numerical verification + convergence studies (including convergent L'Hôpital $u'(0^+)$ Darwin evaluation).
  - `FineStructureZeemanAnalyzer` (`zeeman.py`) feeding physical radial spin-orbit constants $\xi_{nl}$ and scalar relativistic/Darwin bases directly into Milestone 32's `WeakFieldZeemanAnalyzer`, `IntermediateFieldSolver`, and `MagneticFieldSweepEngine` without double-counting.
  - `FineStructureVisualizationEngine` (`visualization.py`, integrated with `PlotManager` for Matplotlib static and Plotly interactive diagrams with PNG/PDF/SVG/HTML export) and top-level `FineStructureEngine` facade (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Interactive Web Simulator (`index.html`):** Upgraded the live GitHub Pages lab to `v1.9.0` with **Tab 14: Spin-Orbit & Fine Structure** (H, $\text{He}^+$, $\text{Li}^{2+}$, $\text{Be}^{3+}$, shells $n = 1\text{–}4$, reduced vs. infinite nuclear mass, $\alpha \to 0$ toggle, $\mu\text{eV}/\text{GHz}/\text{cm}^{-1}$ unit switcher, Relativistic/Spin-Orbit/Darwin breakdown bars, and live $0 \to B_{\max}$ fine-structure + Paschen–Back sweep).
- **Documentation & Verification:** Added `docs/fine_structure.md` (with 8 runnable examples) and `tests/test_fine_structure.py` covering angular momentum coupling, individual perturbation terms, analytical/numerical benchmarks, Zeeman integration, and backward compatibility with Milestones 1–33.

### Changed
- Updated package metadata and exports in `schrodinger/_version.py`, `pyproject.toml`, `schrodinger/__init__.py`, `schrodinger_solver/__init__.py`, and `README.md` to `v1.9.0`.
## [2.0.0] — Milestone 35: Quantum Scattering & Partial Wave Analysis
### Added
- **Quantum Scattering & Partial Wave Analysis Package (`schrodinger.scattering`):**
  - `ScatteringConstants`, `ScatteringKinematics`, and `convert_cross_section` (`foundation.py`) enforcing positive continuum energies $E = \hbar^2 k^2 / (2\mu) > 0$ in atomic and SI units with exact area conversions ($\text{a}_0^2, \text{m}^2, \text{cm}^2, \text{barn}$).
  - Central scattering potential hierarchy (`potentials.py`) extending Milestone 30's `RadialPotential`: `FreeScatteringPotential`, `SphericalWellScatteringPotential`, `SphericalBarrierPotential`, `GaussianScatteringPotential`, `YukawaScatteringPotential`, `ScreenedCoulombScatteringPotential`, `RegularizedCoulombPotential`, and `CallableScatteringPotential`, with explicit rejection of unscreened `CoulombRadialPotential` in short-range solvers.
  - `SphericalBesselEngine` (`bessel.py`) wrapping SciPy spherical Bessel $j_l$, Neumann $n_l$, Hankel $h_l^{(1,2)}$, Riccati–Bessel $\hat{j}_l, \hat{n}_l$, Wronskian, and recurrence checks.
  - `RadialScatteringSolver` (`radial_solver.py`) using regular origin startup $u_l \sim r^{l+1}$, boundary-aligned 4th-order Numerov integration, zero-safe Wronskian/log-derivative phase matching, quarter-wavelength two-point cross-checks, and analytical spherical well/barrier references.
  - `PartialWaveSMatrix`, `ScatteringAnalysisResult`, and `ScatteringAnalyzer` (`analysis.py`) evaluating S-matrix unitarity ($|S_l|=1$, extensible to $\eta_l \le 1$), complex scattering amplitudes $f(\theta)$, differential & total cross-sections, optical theorem consistency, and semiclassical impact-parameter-guided automatic $l_{\max}$ convergence.
  - `ResonanceAnalyzer` (`resonances.py`) performing continuous phase unwrapping, upward $\pi/2 \pmod \pi$ Wigner-causal crossing detection, and Breit–Wigner $(E_R, \Gamma)$ fitting with candidate classification.
  - `CoulombScatteringEngine` (`coulomb.py`) implementing dedicated long-range Coulomb scattering: Sommerfeld parameter $\eta$, exact $\sigma_l = \arg\Gamma(l+1+i\eta)$, regular Coulomb wavefunctions $F_l(\eta, \rho)$, Rutherford cross-section $d\sigma_R/d\Omega$, and Screened vs. Unscreened comparisons.
  - `SpinDependentScatteringFoundation` (`spin_channels.py`) reusing Milestones 31 & 34 for coupled spin-channel specs, matrix potentials, and multi-channel unitary S-matrices.
  - `ScatteringVisualizationEngine` (`visualization.py`, integrated with `PlotManager` for static, polar, Argand, and Plotly figures + export) and high-level `QuantumScatteringSystem` & `QuantumScatteringEngine` (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/quantum_scattering.md` (with 12 runnable examples), `tests/test_scattering.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [2.1.0] — Milestone 36: Multi-Particle Quantum System Framework
### Added
- **Multi-Particle Quantum System Package (`schrodinger.multiparticle`):**
  - `SpatialGridSpec`, `QuantumParticle`, `HilbertMemoryEstimate`, and `MultiParticleHilbertSpace` (`particles.py`) supporting heterogeneous $N$-particle systems ($\mathcal{H}_{\text{total}} = \bigotimes_i \mathcal{H}_i$) with distinct masses, spins, Hilbert dimensions, C-order multi-index mapping, and explicit memory/dimension safeguards (`ResourceLimitError`).
  - `MultiParticleState` (`states.py`) representing separable product states, arbitrary superpositions, and entangled composite states with normalization, inner products, overlaps, basis decomposition, and bipartite Schmidt-rank separability diagnostics.
  - `MultiParticleOperator` (`operators.py`) providing sparse CSR Kronecker embedding (`scipy.sparse.kron`), matrix-free `LinearOperator` axis contraction, composition, Hermitian conjugation, commutators, expectation values, and variances.
  - Pairwise interaction framework (`interactions.py`): `NoInteraction`, `HarmonicInteraction`, `GaussianInteraction`, `FiniteRangeInteraction`, `SoftCoreInteraction`, `CoulombPairInteraction` (strictly rejecting coincident coordinates $r_i = r_j$ without silent softening), `CallablePairInteraction`, and validated `InteractionGraph`.
  - `MultiParticleHamiltonian` (`hamiltonian.py`) assembling $H = \sum_i T_i + \sum_i V_{\text{ext}}(r_i) + \sum_{i<j} V_{ij}(r_i, r_j)$ in sparse CSR or matrix-free form with Hermiticity verification.
  - `TwoParticleCoordinates`, `SeparabilityReport`, and `TwoParticleSystem` (`two_particle.py`) implementing COM/relative transformations, explicit separability verification, and exact coupled harmonic oscillator benchmarks.
  - `MultiParticleObservables` (`observables.py`), `MultiParticleDensityMatrix` (`density_matrix.py`, pure/mixed $N$-partite partial trace with trace, Hermiticity, positivity, purity, and von Neumann entropy validation), and `ParticleExchangeEngine` (`exchange.py`, tensor permutations, sparse $P_\pi$, and properly normalized symmetric/antisymmetric two-particle states).
  - `MultiParticleSystem`, `MultiParticleEngine`, `MultiParticleSolverConfig`, and `MultiParticleResult` (`simulation.py`, supporting dense `eigh`, sparse `eigsh`, matrix-free `eigsh`, and Krylov `expm_multiply` time evolution) plus `MultiParticleVisualizationEngine` (`visualization.py`, integrated with `PlotManager`).
- **Documentation & Tests:** Added `docs/multiparticle.md` (with 10 runnable examples), `tests/test_multiparticle.py`, and updated `pyproject.toml`, `schrodinger/_version.py`, `schrodinger/__init__.py`, `schrodinger_solver/__init__.py`, `README.md`, and `CHANGELOG.md`.
## [2.2.0] — Milestone 37: Tensor Product & Hilbert Space Engine
### Added
- **Tensor Product & Hilbert Space Package (`schrodinger.hilbert`):**
  - `MemoryPolicy`, `MemoryEstimate`, `MemoryEstimator`, and `to_sparse_if_beneficial` (`memory.py`) enforcing pre-allocation dimension/byte safeguards (`ResourceLimitError`) before dense, sparse, or state allocations.
  - `SubsystemSpec` and `HilbertSpace` (`space.py`) supporting atomic, $N$-subsystem, and nested tensor-product Hilbert spaces with basis labels, metadata, and direct bridge (`HilbertSpace.from_multiparticle`) to Milestone 36.
  - `BasisIndexer`, `CANONICAL_BASIS_ORDER`, `permute_state_tensor`, and `permute_operator_axes` (`indexing.py`) enforcing canonical C-row-major Kronecker ordering across all states, operators, partial traces, and permutations.
  - `TensorProductEngine` (`products.py`) for dense, sparse CSR (`scipy.sparse.kron`), and nested vector/matrix tensor products and sparse subsystem operator embedding.
  - `TensorContractionEngine` (`contractions.py`) wrapping complex-safe `tensordot`, `einsum`, zero-copy views, and single-/multi-axis operator contractions.
  - `LocalTensorTerm`, `MatrixFreeOperator`, and `MatrixFreeHamiltonian` (`matrix_free.py`) applying composite operators via axis contractions and `scipy.sparse.linalg.LinearOperator` with iterative `eigsh` support.
  - `SubsystemReductionResult` and `SubsystemReductionEngine` (`reduction.py`) generalizing pure ($M M^\dagger$) and mixed partial traces with subsystem selection, removal, grouping, and reordering.
  - `EntanglementClass`, `SchmidtDecompositionResult`, `EntanglementAnalysisReport`, and `EntanglementAnalyzer` (`entanglement.py`) providing SVD Schmidt decomposition, von Neumann entropy, PPT negativity, and honest pure/mixed separability boundaries.
  - `TensorTrain` and `TensorTrainCompressionReport` (`tensor_networks.py`) implementing foundational TT-SVD / MPS compression, bond-dimension truncation, reconstruction error tracking, MPS norms, inner products, and 1-site expectations.
  - `TensorHilbertBenchmarkSuite` (`benchmarks.py`) and unified `TensorHilbertEngine` facade (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/hilbert_tensor_engine.md` (with 7 runnable examples and Feature Capability Matrix), `tests/test_hilbert_tensor.py` (Tests A–H + backward compatibility), and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [2.3.0] — Milestone 38: Identical Particles & Quantum Statistics
### Added
- **Identical Particles & Quantum Statistics Package (`schrodinger.statistics`):**
  - `ParticleStatistics`, `SpinStatisticsMetadata`, and `IdenticalParticleSystem` (`particles.py`) enforcing intrinsic particle identity, spin-statistics metadata (explicitly distinguishing non-relativistic QM postulates from relativistic QFT), and seamless bridging to Milestones 36 & 37.
  - `Permutation`, `ExchangeValidationReport`, and `PermutationEngine` (`permutation.py`) implementing the symmetric group $S_N$ (composition, inverse, cycles, parity, left group homomorphism $P_\sigma P_\pi = P_{\sigma\circ\pi}$, factorial safety caps, and $O(N)$ adjacent-transposition symmetry validation).
  - `SymmetrizationResult` and `SymmetrizationEngine` (`symmetrization.py`) implementing $N$-particle bosonic symmetrization (with multiset deduplication for repeated orbitals) and fermionic antisymmetrization (with strict Gram-rank Pauli exclusion detection).
  - `SlaterDeterminant`, `BosonicPermanent`, and `ryser_permanent` (`determinant_permanent.py`) supporting orthogonal and non-orthogonal Slater determinants ($O(N^3)$ overlaps) and exact Gray-code Ryser permanents ($O(n\,2^n)$ with `max_dim=16` safeguard).
  - `FockState` and `OccupationBasis` (`occupation.py`) implementing exact $D_B = \binom{M+N-1}{N}$ and $D_F = \binom{M}{N}$ occupation-number bases with pre-allocation memory limits and first-quantized tensor conversion.
  - `AlgebraValidationReport` and `SecondQuantizationEngine` (`second_quantization.py`) constructing sparse CSR bosonic/fermionic creation, annihilation, and number operators with exact $\sqrt{n}$ occupation factors, canonical preceding-mode fermionic signs, and automated CCR/CAR validation.
  - `HamiltonianSymmetryReport`, `IdenticalParticleHamiltonian`, and `FockSpaceHamiltonian` (`hamiltonians.py`) validating first-quantized permutation invariance $[H, P_{ij}] = 0$ without silent projection and assembling symmetry-adapted sparse Fock-space Hamiltonians (including 1D Bose-/Fermi-Hubbard constructors).
  - `IdenticalDensityMatrixReport` and `IdenticalParticleObservables` (`observables.py`) computing 1-RDMs $\gamma_{pq}$, pair correlations $G^{(2)}_{pq}$, and explicitly distinguishing particle-label vs. physical mode-subspace partial traces.
  - `StatisticsBenchmarkSuite` (`benchmarks.py`) and top-level `QuantumStatisticsEngine` facade (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/identical_particles.md` (theory, non-relativistic scope, Feature Capability Matrix, and 6 runnable examples), `tests/test_statistics.py` (Tests A–K + backward compatibility), and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [2.4.0] — Milestone 39: Bosonic & Fermionic State Representation
### Added
- **Bosonic & Fermionic Fock-Space Engine (`schrodinger.fock`):**
  - `ModeSpec`, `CANONICAL_FOCK_ORDER`, `popcount`, `occupation_to_bitstring`, `bitstring_to_occupation`, `fermionic_bitstring_sign`, `fermionic_occupation_sign`, and `permute_occupation` (`modes.py`) establishing canonical mode ordering and $O(1)$ bitwise fermionic sign algebra.
  - `FockMemoryEstimate`, `FockSpace`, `BosonicFockSpace`, and `FermionicFockSpace` (`space.py`) supporting fixed-$N$ and multi-sector $\mathcal{F} = \bigoplus_N \mathcal{F}_N$ spaces, per-mode occupancy caps, exact DP dimension estimation, and lazy iterative basis generation with `MemoryPolicy` guards.
  - `StorageBackend`, `ParticleNumberDistribution`, and `ManyBodyState` (`state.py`) unifying dense, sparse occupation-dictionary, and fermionic bitstring storage with cross-space compatibility checks, inner products, overlaps, fidelity, Gram-Schmidt orthogonalization, and particle-number sector projection/decomposition.
  - `OperatorKind`, `ElementaryOp`, `OperatorSequence`, and `FockOperatorEngine` (`operators.py`) providing sparse-native creation/annihilation/number application, automatic fixed-$N$ sector transitions, sparse CSR matrix builders, and CCR/CAR validation.
  - `TransformationReport` and `StateTransformationEngine` (`transformations.py`) implementing lossless backend conversions, audited Fock-space embedding/projection, mode permutations, fixed-$N$ Fock $\leftrightarrow$ first-quantized tensor conversion, and direct `SlaterDeterminant` / `BosonicPermanent` $\to$ `ManyBodyState` expansion.
  - `FockDensityMatrixReport`, `FockDensityMatrix`, and `ManyBodyObservables` (`density_observables.py`) integrating pure/mixed Fock density matrices with explicit inter-sector coherence diagnostics, 1-RDMs, pair correlations, and 1-body/2-body observables.
  - `ModeEntanglementReport` and `ModeEntanglementAnalyzer` (`entanglement.py`) computing exact mode-bipartition RDMs, SVD Schmidt spectra, von Neumann entropy (with exact fermionic parity signs for arbitrary interleaved cuts), and mode-occupation covariances.
  - `FockStateSerializer` (`serialization.py`, safe versioned JSON with zero `pickle`), `FockBenchmarkSuite` (`benchmarks.py`), and top-level `FockStateEngine` (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/fock_states.md` (14 theory sections, Feature Capability Matrix, and 8 runnable examples), `tests/test_fock.py` (Tests A–N + backward compatibility), and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
## [2.5.0] — Milestone 40: Exact Diagonalization & Many-Body Hamiltonian Solver
### Added
- **Exact Diagonalization & Many-Body Hamiltonian Package (`schrodinger.ed`):**
  - `OneBodyMatrixElements`, `SparseTwoBodyTensor`, and `TwoBodyInteractionElements` (`matrix_elements.py`) implementing physicists'-notation ($H_2 = \frac{1}{2}\sum V_{pqrs} a_p^\dagger a_q^\dagger a_s a_r$) one-body and sparse two-body integrals from analytic models, tight-binding chains, 1D spatial orbitals (integration by parts), 1D contact, Gaussian, harmonic, and explicitly softened Coulomb potentials with strict Hermiticity and symmetry checks.
  - `ManyBodyHamiltonian`, `FockBasisHamiltonianBuilder`, and `MatrixFreeFockHamiltonian` (`hamiltonian.py`) providing sparse COO/CSR/CSC Fock-basis assembly with `max_nnz` and `MemoryPolicy` guards, true matrix-free `LinearOperator` action, and spinful Fermi-Hubbard / Bose-Hubbard constructors.
  - `EDSolverStrategy`, `SpectralAnalysisReport`, `EDResult`, `GroundStateResult`, and `ExactDiagonalizationSolver` (`solver.py`) supporting dense (`eigh`), sparse (`eigsh`), and matrix-free (`LinearOperator` + `eigsh`) Hermitian exact diagonalization with mandatory pre-solve Hermiticity validation, residual/orthogonality verification, and eigenvector reconstruction into `ManyBodyState`.
  - `SymmetryOperator` and `SymmetrySectorDecomposer` (`symmetry.py`) validating $[H, S] = 0$ prior to decomposing into conserved particle-number, total $S_z$, spatial parity, lattice momentum, or custom Hermitian symmetry sectors.
  - `EDObservableEngine` and `ManyBodyThermalEngine` (`observables_thermal.py`) integrating ED eigenstates with observables, mode entanglement, degenerate ground-state ensembles, and canonical thermal density matrices (explicitly auditing complete vs. truncated spectra).
  - `ParameterizedHamiltonian`, `ParameterSweepEngine`, and `QuantumPhaseIndicatorReport` (`sweeps.py`) providing overlap-tracked sweeps ($H(\lambda) = H_0 + \lambda V$ via `linear_sum_assignment`) and finite-size quantum phase transition indicators ($dE_0/d\lambda$, $d^2E_0/d\lambda^2$, gap scaling, fidelity susceptibility $\chi_F$).
  - `EDBenchmarkSuite` (`benchmarks.py`) and top-level `ExactDiagonalizationEngine` (`engine.py`) exported from `schrodinger` and `schrodinger_solver`.
- **Documentation & Tests:** Added `docs/exact_diagonalization.md` (18 theory sections, Feature Capability Matrix, and 8 runnable examples), `tests/test_ed.py` (Scientific Benchmarks A–I + sweeps + backward compatibility), and updated `pyproject.toml`, `schrodinger/_version.py`, `README.md`, and `CHANGELOG.md`.
