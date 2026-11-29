# Multi-Dimensional Quantum Systems & Schrödinger Solver

This document covers the mathematical conventions, Cartesian grid discretization, Kronecker-sum sparse Hamiltonians, eigenvalue solving, multidimensional normalization, analytical benchmarks, memory/performance guidelines, and runnable examples implemented in `schrodinger.multidim` (introduced in `v0.23.0`).

## 1. Mathematical Foundation
For a single non-relativistic particle of mass $m$ in $d \in \{1, 2, 3\}$ Cartesian dimensions:

$$ \hat{H}\psi(\mathbf{r}) = \left[-\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf{r})\right]\psi(\mathbf{r}) = E\psi(\mathbf{r}) $$

* **2D Laplacian:** $\nabla^2 \psi(x, y) = \dfrac{\partial^2 \psi}{\partial x^2} + \dfrac{\partial^2 \psi}{\partial y^2}$
* **3D Laplacian:** $\nabla^2 \psi(x, y, z) = \dfrac{\partial^2 \psi}{\partial x^2} + \dfrac{\partial^2 \psi}{\partial y^2} + \dfrac{\partial^2 \psi}{\partial z^2}$
* **Normalization:**
  $$ \int_{\Omega} |\psi(\mathbf{r})|^2 \, d^d r = 1 $$
  evaluated using separable multi-axis numerical quadrature (`simpson` or `trapezoid`) in `GridIntegrationEngine`.

## 2. Sparse Tensor-Product Hamiltonian Architecture
Let $D_\alpha$ denote the 1D sparse finite-difference second-derivative matrix along axis $\alpha \in \{x, y, z\}$ built via `FiniteDifferenceEngine` (2nd-order or 4th-order) with active dimension $M_\alpha$ ($M_\alpha = N_\alpha - 2$ for interior Dirichlet grids, or $N_\alpha$ for full/periodic grids).

Using `TensorProductOperatorEngine` in C-order (`ij` indexing):
* **2D Kinetic Operator ($M_x M_y \times M_x M_y$):**
  $$ T_{2D} = -\frac{\hbar^2}{2m}\big(D_x \otimes I_y + I_x \otimes D_y\big) $$
* **3D Kinetic Operator ($M_x M_y M_z \times M_x M_y M_z$):**
  $$ T_{3D} = -\frac{\hbar^2}{2m}\big(D_x \otimes I_y \otimes I_z + I_x \otimes D_y \otimes I_z + I_x \otimes I_y \otimes D_z\big) $$
* **Total Sparse Hamiltonian:** $H = T + \operatorname{diag}\big(\operatorname{vec}(V)\big)$, stored in CSR format with at most $5 M_x M_y$ non-zeros in 2D and $7 M_x M_y M_z$ non-zeros in 3D (for 2nd-order stencils).

## 3. Cartesian Observables & Angular Momentum Scope
* Position operators $\hat{x}, \hat{y}, \hat{z}$ are exact diagonal matrices on active nodes.
* Momentum components $\hat{p}_\alpha = -i\hbar D_{1,\alpha}$ use central finite differences via Kronecker products; on homogeneous Dirichlet interior grids, $D_{1,\alpha}$ is strictly skew-symmetric, making $\hat{p}_\alpha$ strictly Hermitian.
* **Orbital Angular Momentum:**
  * 2D & 3D Cartesian: $\hat{L}_z = \hat{x}\hat{p}_y - \hat{y}\hat{p}_x$
  * 3D Cartesian: $\hat{L}_x = \hat{y}\hat{p}_z - \hat{z}\hat{p}_y$, $\hat{L}_y = \hat{z}\hat{p}_x - \hat{x}\hat{p}_z$
  * *Boundary Limitation:* Accuracy of $\hat{p}_\alpha$ and $\hat{L}_\alpha$ assumes wavefunctions vanish smoothly before reaching domain boundaries. Curvilinear/spherical-harmonic differential operators are outside `v1.0.0` scope.

## 4. Analytical Benchmarks & Degeneracies
1. **2D Infinite Square Well ($L_x \times L_y$):**
   $$ E(n_x, n_y) = \frac{\hbar^2 \pi^2}{2m}\left(\frac{n_x^2}{L_x^2} + \frac{n_y^2}{L_y^2}\right), \qquad n_x, n_y \ge 1 $$
   For a square ($L_x = L_y$), level $(1, 1)$ is non-degenerate while $(1, 2)$ and $(2, 1)$ form a 2-fold degenerate manifold.
2. **3D Infinite Cubic Box ($L_x \times L_y \times L_z$):**
   $$ E(n_x, n_y, n_z) = \frac{\hbar^2 \pi^2}{2m}\left(\frac{n_x^2}{L_x^2} + \frac{n_y^2}{L_y^2} + \frac{n_z^2}{L_z^2}\right), \qquad n_x, n_y, n_z \ge 1 $$
   For a cube ($L_x = L_y = L_z$), the lowest degeneracies are $1, 3, 3, 1, 3, 6, \dots$.
3. **2D Isotropic Harmonic Oscillator:**
   $$ E(n_x, n_y) = \hbar\omega(n_x + n_y + 1), \qquad \text{degeneracy}(N) = N + 1 $$
4. **3D Isotropic Harmonic Oscillator:**
   $$ E(n_x, n_y, n_z) = \hbar\omega\left(n_x + n_y + n_z + \frac{3}{2}\right), \qquad \text{degeneracy}(N) = \frac{(N + 1)(N + 2)}{2} $$

## 5. Performance & Memory Considerations (CPU Baseline)
| Dimension | Typical Grid | Active Matrix Dim $N$ | Sparse CSR Memory (2nd-Order) | Dense Memory (Avoided) | Recommended Solver |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2D** | $41 \times 41$ | $1,521$ | $\sim 0.1$ MB | $\sim 18.5$ MB | Sparse Shift-Invert `eigsh` |
| **2D** | $101 \times 101$ | $9,801$ | $\sim 0.8$ MB | $\sim 768$ MB | Sparse Shift-Invert / Lanczos |
| **3D** | $15 \times 15 \times 15$ | $2,197$ | $\sim 0.25$ MB | $\sim 38.6$ MB | Sparse Shift-Invert `eigsh` |
| **3D** | $25 \times 25 \times 25$ | $12,167$ | $\sim 1.4$ MB | $\sim 1.18$ GB | Sparse Lanczos `eigsh('SA')` |
| **3D** | $40 \times 40 \times 40$ | $54,872$ | $\sim 6.5$ MB | $\sim 24.1$ GB | Sparse Lanczos `eigsh('SA')` |

`MultiDimensionalGrid` estimates memory before allocating coordinate arrays and enforces configurable `max_memory_mb` limits. `SparseHermitianSolver` never performs dense diagonalization on large systems by default.

## 6. Runnable Examples (Examples 1–5)
All 5 complete examples are implemented in `schrodinger/multidim/examples.py`:
1. **`example_1_infinite_square_well_2d()`** — 2D square box eigenstates, degeneracy verification, and 2D density heatmap.
2. **`example_2_harmonic_oscillator_2d()`** — 2D isotropic harmonic oscillator spectrum, observable audit, and contour plot.
3. **`example_3_infinite_cubic_box_3d()`** — 3D cubic box ground + 3-fold excited states, analytical verification, and 3D slice plot.
4. **`example_4_harmonic_oscillator_3d()`** — 3D isotropic harmonic oscillator ground + excited states and verification.
5. **`example_5_double_well_2d()`** — 2D bistable double-well tunneling doublet splitting and potential landscape visualization.
