# Finite Element Method (FEM) Quantum Solver

This document presents the weak formulation, Lagrange shape functions (P1/P2), Gauss–Legendre quadrature, sparse global assembly, boundary conditions, generalized eigenvalue problem, 2D triangular foundation, convergence behavior, and limitations of `schrodinger.fem` (introduced in `v1.2.0`).

## 1. Mathematical Foundation & Weak Formulation
Starting from the strong form of the time-independent Schrödinger equation on $\Omega$:

$$\left[-\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf{r})\right]\psi(\mathbf{r}) = E\psi(\mathbf{r})$$

Multiplying by a real-valued test function $\phi_i \in H^1(\Omega)$ and integrating by parts (Green's first identity) yields the weak formulation:

$$\frac{\hbar^2}{2m}\int_{\Omega} \nabla \phi_i \cdot \nabla \psi \, d\Omega - \frac{\hbar^2}{2m}\oint_{\partial\Omega} \phi_i \frac{\partial \psi}{\partial n} \, dS + \int_{\Omega} \phi_i V(\mathbf{r}) \psi \, d\Omega = E \int_{\Omega} \phi_i \psi \, d\Omega$$

Expanding $\psi_h(\mathbf{r}) = \sum_j c_j \phi_j(\mathbf{r})$ in a finite-dimensional conforming $C^0$ basis produces the **generalized Hermitian eigenvalue problem**:

$$H \mathbf{c} = E S \mathbf{c}, \qquad H = K + V$$

where:
* **Kinetic Stiffness Matrix:** $K_{ij} = \dfrac{\hbar^2}{2m}\int_{\Omega} \nabla\phi_i \cdot \nabla\phi_j \, d\Omega$ (symmetric positive semi-definite).
* **Potential Matrix:** $V_{ij} = \int_{\Omega} \phi_i V(\mathbf{r}) \phi_j \, d\Omega$ (Hermitian for real $V$).
* **Mass / Overlap Matrix:** $S_{ij} = \int_{\Omega} \phi_i \phi_j \, d\Omega$ (strictly symmetric positive definite, **never** replaced by the identity matrix).

Because conforming FEM restricts the Rayleigh quotient $R[\psi_h] = (\mathbf{c}^\dagger H \mathbf{c})/(\mathbf{c}^\dagger S \mathbf{c})$ to a subspace of $H^1(\Omega)$, exact quadrature produces variational upper bounds ($E_h \ge E_{\text{exact}}$) for exact boundary conditions.

## 2. Boundary Conditions in the Weak Form
* **Dirichlet (Essential, $\psi\vert{}_{\partial\Omega} = 0$):** Test functions vanish on $\partial\Omega$, eliminating the boundary flux term identically. `FEMBoundaryConditionManager` eliminates constrained DOFs via Galerkin restriction $H_{\text{free}} = P^T H P$ and $S_{\text{free}} = P^T S P$, avoiding spurious penalty eigenvalues.
* **Neumann (Natural, $\partial_n \psi\vert{}_{\partial\Omega} = 0$):** The boundary flux integral vanishes naturally without eliminating boundary DOFs ($P = I$).
* **Periodic (1D Essential Continuity, $\psi(a) = \psi(b)$):** Ties the rightmost boundary DOF to node 0 via $P$, enabling strictly consistent 3-way comparisons against periodic FDM and Fourier Spectral solvers.

## 3. Lagrange Basis Functions (P1 vs. P2)
Defined on the reference interval $\xi \in [-1, 1]$ with affine map $x(\xi) = \frac{h_e}{2}\xi + \frac{x_a + x_b}{2}$ and Jacobian $J_e = h_e / 2$:

| Element | Degree $p$ | Local DOFs | Shape Functions on $[-1, 1]$ | Smooth-Eigenfunction Energy Convergence | Smooth $L^2$ Wavefunction Convergence |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **P1 (Linear)** | 1 | 2 (`-1, +1`) | $N_0 = \frac{1-\xi}{2},\; N_1 = \frac{1+\xi}{2}$ | $O(h^2)$ | $O(h^2)$ |
| **P2 (Quadratic)** | 2 | 3 (`-1, 0, +1`) | $N_0 = \frac{\xi(\xi-1)}{2},\; N_1 = 1-\xi^2,\; N_2 = \frac{\xi(\xi+1)}{2}$ | $O(h^4)$ | $O(h^3)$ |

## 4. Gauss–Legendre Quadrature & Discontinuities
`FEMQuadratureEngine` uses $n$-point Gauss–Legendre rules (exact for polynomials of degree $\le 2n - 1$).
* **Discontinuous Potentials:** If a step or finite-well wall falls *inside* an element, Gauss–Legendre quadrature smears the jump and reduces convergence order. Use `FEMMeshManager.piecewise_1d(...)` or `clustered_1d(...)` to place mesh vertices exactly on potential discontinuities so each element integrates a smooth integrand.

## 5. Generalized Eigenvalue Solver & Reconstruction
* `FEMGeneralizedEigenvalueSolver` solves $H_{\text{free}}\mathbf{c} = E S_{\text{free}}\mathbf{c}$ using sparse shift-invert ARPACK (`eigsh(H, M=S, sigma=...)`) for large meshes and exact LAPACK `scipy.linalg.eigh(H, S)` for small meshes.
* `FEMWavefunction` normalizes via $\mathbf{c}^\dagger S \mathbf{c} = 1$, reconstructs $\psi_h(x)$ at arbitrary interior points via element binary search, and verifies generalized residuals $\Vert{}H\mathbf{c} - E S\mathbf{c}\Vert{}_2 / (\Vert{}S\mathbf{c}\Vert{}_2 \max(\vert{}E\vert{}, 1))$.

## 6. Two-Dimensional FEM Foundation (`mesh2d.py`)
`FEMMesh2D`, `P1TriangleBasis`, `FEM2DAssembler`, and `FEM2DSolver` provide a validated 2D P1 triangular foundation using exact local mass/stiffness formulas and 7-point degree-5 Dunavant/Radon triangle quadrature. Degenerate (zero-area/collinear) and clockwise-inverted triangles are rejected on mesh creation.

## 7. Executable API Examples

### 1D P2 FEM via `QuantumSimulation`
```python
from schrodinger_solver import QuantumSimulation

sim = QuantumSimulation(
    dimension=1,
    potential="infinite_square_well",
    solver_method="fem",
    fem_order=2,
    grid_points=30
)
result = sim.solve(number_of_states=5)
print("P2 FEM Energies:", result.energies)
print("Ground-state observables:", result.analyze(0))
```

### Non-Uniform Piecewise Mesh for Finite Square Well & 3-Way Comparison
```python
from schrodinger.fem import FEMEngine, FEMMeshManager
from schrodinger.potentials import FiniteSquareWell

mesh = FEMMeshManager.piecewise_1d([-6.0, -1.0, 1.0, 6.0], [16, 24, 16], order=2)
res = FEMEngine(mesh=mesh).solve_1d(FiniteSquareWell(depth=12.0, width=2.0), num_eigenvalues=3)
print("Aligned P2 FEM Finite Well Energies:", res.energies)

bm = FEMEngine.run_analytical_benchmarks()
print("FEM Benchmarks A-E:", bm["passed"], "/", bm["total"])
```

## 8. Known Limitations (`v1.2.0`)
1. **1D Element Orders:** P1 (linear) and P2 (quadratic) Lagrange elements are implemented; higher-order $P_k$ ($k \ge 3$) and spectral-element Lobatto bases are planned for future releases.
2. **2D Scope:** Limited to conforming P1 linear triangles with Dirichlet/Neumann BCs and structured rectangle meshing (no unstructured Delaunay generator, P2 2D triangles, or adaptive 2D refinement yet).
3. **No 3D FEM or Time-Dependent FEM:** 3D FEM and FEM-based TDSE propagation are out of scope for `v1.2.0`.
4. **CPU-Only Baseline:** All assembly and sparse solvers run strictly on CPU (NumPy/SciPy); no GPU dependencies are introduced.
