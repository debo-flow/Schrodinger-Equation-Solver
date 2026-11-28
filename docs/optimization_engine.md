# Advanced Numerical Solver Optimization & Adaptive Computation Engine

This document describes the computational optimizations, adaptive discretization strategy, solver selection architecture, caching model, numerical stability diagnostics, and benchmarking methodology introduced in `v0.11.0`.

## 1. Computational Complexity & Sparse Matrix Optimization
For a 1D spatial grid of $N$ points requesting the lowest $k$ eigenstates ($k \ll N$):

| Method | Matrix Storage | Memory Complexity | Time Complexity | Ideal Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Dense `eigh`** | Full $N \times N$ | $O(N^2)$ | $O(N^3)$ | Small or dense/complex Hermitian matrices ($N \le 600$) |
| **Tridiagonal `eigh_tridiagonal`** | 2 vectors ($d, e$) | $O(N)$ | $O(N k)$ to $O(N^2)$ | 2nd-order interior Dirichlet 1D Hamiltonians |
| **Banded `eig_banded`** | $(b+1) \times N$ | $O(b N)$ | $O(b N^2)$ | 4th-order ($b=2$) interior Dirichlet 1D Hamiltonians |
| **Sparse Direct `eigsh('SA')`** | CSR ($O(N)$ nnz) | $O(N)$ | $O(N \cdot \text{iter})$ | Large sparse grids with well-separated low spectrum |
| **Sparse Shift-Invert `eigsh(sigma)`** | CSR + Sparse LU | $O(N)$ | $O(N \cdot \text{iter}_{\text{fast}})$ | Large stiff sparse grids ($N > 1000$) |

### Single-Pass Sparse Construction
Instead of building intermediate `lil_matrix` structures, converting to CSR, scaling, constructing a separate diagonal potential matrix, and summing them, `OptimizationEngine` builds interior Dirichlet Hamiltonians directly in CSR format (or pure 1D diagonal arrays for tridiagonal/banded solvers) in a single pass. Symmetry is preserved by construction.

### Shift-Invert Lower Bound (Gershgorin)
To guarantee that shift-invert mode targets the lowest algebraic eigenvalues reliably without encountering singular shifts, the shift $\sigma$ is derived from the Gershgorin Circle Theorem:
$$ \sigma = \min_i \left( H_{ii} - \sum_{j \neq i} |H_{ij}| \right) - 1.0 $$
This guarantees $H - \sigma I$ is strictly positive definite, allowing `eigsh(..., sigma=sigma, which='LM')` to converge superlinearly to the lowest eigenstates.

## 2. Vectorized Wavefunction Reconstruction
Baseline reconstruction processes each eigenstate sequentially in Python loops. The optimized pipeline:
1. Pads Dirichlet boundaries across all $k$ columns simultaneously in a single NumPy slice.
2. Evaluates Simpson's rule integrals along `axis=0` across all states in one vectorized SciPy call.
3. Normalizes and rotates global complex phases for all $k$ eigenstates using vectorized column operations.

## 3. Adaptive Discretization Strategy
The `AdaptiveGridFramework` inspects both the physical potential and computed wavefunctions to detect under-resolution:
* **Potential Variation:** Flags sharp steps or high curvature in finite regions of $V(x)$.
* **Wavefunction Variation:** Tracks maximum point-to-point amplitude jumps $|\psi_{i+1} - \psi_i|$, estimated spatial points per oscillation cycle (from node counts), and domain boundary leakage $|\psi(x_{\min})|, |\psi(x_{\max})|$.
* **Controlled Refinement Bounds:** Refinement is strictly constrained by `max_points`, `max_refinement_steps`, and a deterministic `refinement_factor` to guarantee termination and prevent uncontrolled memory growth.

## 4. Automatic Solver Selection
`SolverSelector` inspects matrix dimensions, sparsity ratio, symmetry/bandwidth structure, dtype (real vs. complex), requested eigenstate count $k$, and available memory budget. It automatically selects the fastest mathematically equivalent method and supplies a deterministic fallback path if an iterative solver fails to converge.

## 5. Numerical Conditioning & Precision Sensitivity
For a 1D second-order finite difference Laplacian, the spectral condition number scales as:
$$ \kappa_2(H) \propto \frac{1}{\Delta x^2} \propto N^2 $$
As $N$ grows large, `float32` precision rapidly loses accuracy due to catastrophic cancellation in $1/\Delta x^2$. `NumericalStabilityAnalyzer` monitors Gershgorin spectral spread, matrix conditioning estimates, normalized eigenpair residuals $\|H\psi - E\psi\|_2 / (|E| + 1)$, and `float32` vs. `float64` sensitivity, emitting structured recovery guidance when tolerances are threatened.

## 6. Caching Architecture
`ComputationCache` implements a thread-safe, bounded LRU cache partitioned by namespace (`grid`, `potential`, `hamiltonian`). Cache keys are deterministic SHA-256 digests of all mathematical parameters (domain bounds, point count, precision, boundary condition, potential class and attributes, mass, $\hbar$, unit system, and accuracy order). Any parameter modification automatically generates a distinct key, preventing stale reads. Cached arrays/matrices are defensively copied on retrieval by default.

## 7. Optional Parallelism & Determinism
`ParallelExecutionEngine` uses `ThreadPoolExecutor` for independent batch tasks (such as parameter sweeps or multi-state observable evaluations). NumPy and SciPy release the GIL during C/Fortran kernels, enabling speedups without pickling overhead.
* **Overhead Guard:** Tasks below `min_tasks_for_parallel` run sequentially.
* **Determinism:** Outputs are always returned in strict input index order, and iterative eigensolvers use fixed-seed starting vectors (`v0`).

## 8. Benchmark Methodology & Performance Limitations
`BenchmarkEngine` evaluates baseline and optimized pipelines under identical physical setups, recording wall-clock times (`time.perf_counter`), peak allocations (`tracemalloc`), speedup factors, and maximum eigenvalue/wavefunction discrepancies to verify numerical equivalence.

**Known Limitations:**
* Direct tridiagonal/banded shortcuts apply only to real symmetric interior Dirichlet discretizations; general or complex Hermitian operators route to dense or sparse eigensolvers.
* Shift-invert sparse LU requires double precision (`float64`/`complex128`) internally for numerical stability.
* For very small grids ($N < 50$), Python dispatch overhead dominates over linear algebra runtime, limiting observable speedup.
