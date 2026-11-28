# Spatial Discretization & Grid Architecture

This document describes uniform 1D spatial discretization implemented in `schrodinger/numerical/grid.py`.

## 1. Uniform Spatial Grid (`SpatialGrid`)
A continuous spatial interval $[x_{\min}, x_{\max}]$ is discretized into $N$ uniformly spaced nodes:

$$ x_i = x_{\min} + i \Delta x, \qquad i = 0, 1, \dots, N - 1, \qquad \Delta x = \frac{x_{\max} - x_{\min}}{N - 1} $$

* **Interior Points (`grid.interior_points`):** The $N - 2$ nodes $\{x_1, \dots, x_{N-2}\}$ used when homogeneous Dirichlet boundary conditions $\psi(x_0) = \psi(x_{N-1}) = 0$ are enforced directly by eliminating boundary rows/columns.
* **Numerical Precision (`Precision`):** Configurable `Precision.FLOAT64` (default, recommended for high conditioning and fine grids) or `Precision.FLOAT32`.

## 2. Boundary Conditions (`BoundaryCondition`)
* **`DIRICHLET`:** $\psi(x_{\min}) = \psi(x_{\max}) = 0$ (hard-wall confinement or decayed bound-state tails).
* **`NEUMANN`:** $\psi'(x_{\min}) = \psi'(x_{\max}) = 0$ (zero-flux reflection boundaries).
* **`PERIODIC`:** $\psi(x_{\min}) = \psi(x_{\max})$ (periodic lattice / ring topology).

## 3. Resolution Guidelines
To resolve an eigenstate or wavepacket with characteristic wavenumber $k$, the grid spacing must satisfy the Nyquist criterion $\Delta x < \pi / |k|$, and practically $\Delta x \lesssim \lambda / 20$ (at least 20 points per oscillation cycle) for high finite-difference accuracy.
