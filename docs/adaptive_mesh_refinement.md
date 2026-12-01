# Adaptive Mesh Refinement & Non-Uniform Grid Engine

This guide documents the mathematical formulation, local error indicators, refinement/coarsening policies, non-uniform FDM operators, wavefunction transfer, convergence classification, and scientific limitations of `schrodinger.adaptive` (introduced in `v1.3.0`).

## 1. Non-Uniform Grids & Self-Adjoint Non-Uniform FDM
On an arbitrary strictly increasing 1D grid $x_0 < x_1 < \dots < x_{N-1}$ with local spacings $h_- = x_i - x_{i-1}$ and $h_+ = x_{i+1} - x_i$, uniform finite-difference stencils are invalid. `NonUniformFDMOperators` implements:

* **2nd-Order Non-Uniform First Derivative:**
  $$\psi'(x_i) \approx -\frac{h_+}{h_-(h_- + h_+)}\psi_{i-1} + \frac{h_+ - h_-}{h_- h_+}\psi_i + \frac{h_-}{h_+(h_- + h_+)}\psi_{i+1}$$
* **Conservative 3-Point Non-Uniform Second Derivative:**
  $$\psi''(x_i) \approx \frac{2}{h_- + h_+}\left[\frac{\psi_{i+1} - \psi_i}{h_+} - \frac{\psi_i - \psi_{i-1}}{h_-}\right]$$
* **Exact Symmetrization:** Letting $w_i = \frac{1}{2}(h_- + h_+)$ be the dual-cell control-volume weight ($M = \operatorname{diag}(w_i)$), the Hamiltonian $H_{\text{raw}} = -\frac{\hbar^2}{2m}D_2 + V$ is self-adjoint in the $M$-weighted inner product $\langle u, v\rangle_M = \sum_i w_i u_i^* v_i$. `NonUniformFDMSolver` applies the exact similarity transform $H_{\text{sym}} = M^{1/2} H_{\text{raw}} M^{-1/2}$ so the sparse eigensolver operates on a strictly symmetric matrix, guaranteeing real eigenvalues and $M$-orthonormal eigenfunctions.

## 2. Local Error Indicators: Heuristic vs. A Posteriori Estimators
`schrodinger.adaptive.indicators` explicitly separates heuristic proxies from residual-based FEM a posteriori estimators:

| Indicator | Formula | Classification | Assumptions & Limitations |
| :--- | :--- | :--- | :--- |
| **Wavefunction Curvature** | $\eta_e \propto h_e^2 \vert{}\psi''\vert{}$ | **Heuristic** | Fast proxy for piecewise-linear interpolation error; not a guaranteed eigenvalue error bound. |
| **Probability Variation** | $\eta_e = \left\vert{}\vert{}\psi_{e+1}\vert{}^2 - \vert{}\psi_e\vert{}^2\right\vert{}$ | **Heuristic** | Captures steep density fronts; insensitive to pure phase oscillations. |
| **Potential Variation** | $\eta_e \propto (\max_e V - \min_e V)\sqrt{h_e / L}$ | **Heuristic** | Detects potential steps/walls/barriers regardless of current state amplitude. |
| **FEM Residual + Flux Jump** | $\eta_e = \sqrt{h_e^2\Vert{}-\frac{\hbar^2}{2m}\psi_h'' + (V-E)\psi_h\Vert{}_{L^2(e)}^2 + \frac{h_e}{2}\sum_{\partial e}\vert{}[\frac{\hbar^2}{2m}\psi_h']\vert{}^2}$ | **A Posteriori Estimator** | Standard residual-type energy-norm indicator for 1D $C^0$ P1/P2 FEM; equivalence constants depend on mesh grading and potential smoothness. |

All indicators support **complex wavefunctions** and **multi-state RMS aggregation** so excited states are resolved alongside the ground state.

## 3. Marking, 2:1 Balancing & Anti-Oscillation Coarsening
* **Marking Strategies (`RefinementMarker`):** `THRESHOLD`, `MAX_ERROR`, `DORFLER_BULK` (minimal set capturing $\theta\sum \eta_e^2$), `REGION_BASED`, and `POTENTIAL_AWARE`.
* **2:1 Mesh Balance (`MeshRefinementManager`):** Adjacent cells never differ by more than 1 refinement level ($\vert{}\ell_i - \ell_{i+1}\vert{} \le 1$), protecting matrix conditioning.
* **Controlled Coarsening (`MeshCoarseningManager`):** Only merges same-level sibling pairs with low error that have survived at least `min_cell_age` iterations and never deletes boundary nodes or `protected_nodes` (such as potential discontinuities).

## 4. Fourier Spectral Incompatibility
Fourier spectral methods require strictly uniform periodic grids for discrete FFT orthogonality. `validate_spectral_grid_compatibility` explicitly rejects any non-uniform or non-periodic grid with `InvalidGridError` / `BoundaryConditionError` rather than silently resampling.

## 5. Convergence Status & Resource Limits
Stopping because a resource cap was reached is never labeled `CONVERGED`. Every `AdaptiveEigenvalueResult` reports one of 7 explicit `ConvergenceStatus` values (`CONVERGED`, `CONVERGED_WITH_WARNINGS`, `MAX_ITERATIONS_REACHED`, `MAX_ELEMENTS_REACHED`, `MAX_REFINEMENT_LEVEL_REACHED`, `NOT_CONVERGED`, `FAILED`) alongside full per-iteration history and `tracemalloc` peak memory.

## 6. Executable Examples

### Adaptive P2 FEM via `QuantumSimulation`
```python
from schrodinger_solver import QuantumSimulation

sim = QuantumSimulation(
    dimension=1,
    potential="finite_square_well",
    solver_method="adaptive_fem",
    fem_order=2,
    grid_points=12,
    adaptive_tolerance=1e-4
)
res = sim.solve(number_of_states=3)
print("Status:", res.solver_info["status"], "| Final cells:", res.solver_info["final_cells"])
print("Energies:", res.energies)
```

### Direct `AdaptiveMeshRefinementEngine` & Benchmarks 1–5
```python
from schrodinger.adaptive import AdaptiveMeshRefinementEngine, AMRBenchmarkSuite, RefinementStrategy
from schrodinger.potentials import DoubleWell

res = AdaptiveMeshRefinementEngine.solve_adaptive(
    x_min=-5.0, x_max=5.0,
    potential=DoubleWell(a=0.5, b=2.0),
    initial_cells=12,
    num_eigenvalues=4,
    backend="fem",
    fem_order=2,
    strategy=RefinementStrategy.DORFLER_BULK,
    energy_tolerance=1e-5
)
print(res.status.value, res.energies, "cells:", res.initial_grid.num_cells, "->", res.final_grid.num_cells)
```

## 7. Known Limitations (`v1.3.0`)
1. **2D Refinement Scope:** `refine_fem_mesh_2d_uniform` provides conforming 1-to-4 red refinement for `FEMMesh2D` (zero hanging nodes). Selective local 2D adaptive refinement (red-green closure / newest-vertex bisection) is not yet implemented.
2. **Adaptive TDSE (`dynamics.py`):** `AdaptiveCrankNicolsonPrototype` is an **experimental** 1D prototype; cubic interpolation across non-nested mesh changes introduces minor phase/energy transfer error at adaptation steps.
3. **Spectral AMR:** Standard FFT Fourier solvers remain restricted to uniform periodic grids.
