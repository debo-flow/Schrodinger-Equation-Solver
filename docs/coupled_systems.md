# Quantum State Interaction & Coupled Systems Engine

This document defines the mathematical formulation, block-matrix discretization, normalization conventions, population diagnostics, time-evolution algorithms, and usage examples for `schrodinger.coupled` (`v0.16.0`).

## 1. Coupled-Channel Quantum Formulation
An $N$-channel quantum system is described by an $N$-component column spinor/state vector in position space:

$$\Psi(x) = \begin{pmatrix} \psi_1(x) \\ \psi_2(x) \\ \vdots \\ \psi_N(x) \end{pmatrix}$$

Its stationary states and time dynamics are governed by the matrix-valued Hamiltonian:

$$\hat{H} = \hat{T} I_N + V(x) = \begin{pmatrix} -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V_{11}(x) & V_{12}(x) & \cdots & V_{1N}(x) \\ V_{21}(x) & -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V_{22}(x) & \cdots & V_{2N}(x) \\ \vdots & \vdots & \ddots & \vdots \\ V_{N1}(x) & V_{N2}(x) & \cdots & -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + V_{NN}(x) \end{pmatrix}$$

* **Diagonal Elements $V_{ii}(x)$:** Real-valued intra-channel potential energy surfaces.
* **Off-Diagonal Elements $V_{ij}(x)$ ($i \neq j$):** Real or complex-valued inter-channel coupling potentials (constant or position-dependent).
* **Hermiticity Condition:** Physical probability conservation requires $V(x) = V^\dagger(x)$ at every spatial point $x$, i.e., $V_{ii}(x) \in \mathbb{R}$ and $V_{ji}(x) = V_{ij}^*(x)$.

## 2. Complete-State Normalization & Channel Populations
Normalization applies to the **complete multi-component state**, not independently to individual channels:

$$ \int_{x_{\min}}^{x_{\max}} \Psi^\dagger(x) \Psi(x) \, dx = \sum_{c=1}^{N} \int_{x_{\min}}^{x_{\max}} |\psi_c(x)|^2 \, dx = 1 $$

The probability of occupying channel $c$ is:

$$ P_c = \int_{x_{\min}}^{x_{\max}} |\psi_c(x)|^2 \, dx \in [0, 1], \qquad \sum_{c=1}^{N} P_c = 1 $$

The inner product between two $N$-channel states $\Psi_A(x)$ and $\Psi_B(x)$ is:

$$ \langle \Psi_A | \Psi_B \rangle = \sum_{c=1}^{N} \int_{x_{\min}}^{x_{\max}} \psi_{A,c}^*(x) \psi_{B,c}(x) \, dx $$

## 3. Block-Matrix Discretization
On a spatial grid with $M_{\text{act}}$ active points ($M_{\text{act}} = M - 2$ for interior Dirichlet grids, or $M$ for full grids), the state vector is stacked in channel-major order $\vec{\Psi} \in \mathbb{C}^{N \cdot M_{\text{act}}}$:

$$ H_{\text{coupled}} = I_N \otimes T + \begin{pmatrix} \operatorname{diag}(V_{11}) & \cdots & \operatorname{diag}(V_{1N}) \\ \vdots & \ddots & \vdots \\ \operatorname{diag}(V_{N1}) & \cdots & \operatorname{diag}(V_{NN}) \end{pmatrix} $$

* $I_N \otimes T$ is assembled via `scipy.sparse.kron`.
* Each potential block $(i, j)$ is a sparse diagonal matrix of size $M_{\text{act}} \times M_{\text{act}}$, preserving $O(N^2 M_{\text{act}})$ memory scaling.

## 4. Analytical Two-Channel Benchmarks
1. **Uncoupled Limit ($V_{ij} = 0$ for $i \neq j$):** The spectrum equals the sorted union of individual channel spectra $\{E_n^{(1)}\} \cup \cdots \cup \{E_m^{(N)}\}$, with channel populations $P_c \in \{0, 1\}$ for non-degenerate states.
2. **Identical Channels with Constant Coupling $\Delta \in \mathbb{C}$:** For $V_{11}(x) = V_{22}(x) = V_0(x)$ and $V_{12} = \Delta$:
   * **Stationary Eigenvalues:** $E_{n,\pm} = E_n^{(0)} \pm \vert{}\Delta\vert{}$, with equal channel populations $P_1 = P_2 = 0.5$.
   * **Time-Dependent Rabi Oscillations:** Initializing $\Psi(x, 0) = [\psi_0^{(0)}(x), 0]^T$ yields exact channel populations:
     $$ P_1(t) = \cos^2\left(\frac{|\Delta| t}{\hbar}\right), \qquad P_2(t) = \sin^2\left(\frac{|\Delta| t}{\hbar}\right) $$

## 5. Practical Usage Example
```python
import numpy as np
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.potentials.models import InfiniteSquareWell
from schrodinger.coupled import (
    CoupledPotential,
    CoupledQuantumSystem,
    MultiComponentWavefunction
)

grid = SpatialGrid(x_min=0.0, x_max=np.pi, points=200)
well = InfiniteSquareWell(width=np.pi, center=0.5 * np.pi)

coupled_pot = CoupledPotential.from_channels(
    channel_potentials=[well, well],
    couplings={(0, 1): 0.25}
)

system = CoupledQuantumSystem(grid=grid, coupled_potential=coupled_pot, mass=1.0, hbar=1.0)
init_state = MultiComponentWavefunction.from_array(
    x=grid.grid,
    components=np.vstack([np.sin(grid.grid), np.zeros(grid.points)])
)
result = system.run_workflow(num_eigenvalues=4, initial_state=init_state, t_end=1.0, dt=5e-3)
print(result.validation_report.to_json())
```
