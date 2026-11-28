# Finite Difference Differentiation Engine

This document specifies the sparse finite-difference derivative operators implemented in `schrodinger/numerical/finite_difference.py`.

## 1. Second-Order Central Difference ($O(\Delta x^2)$)
* **First Derivative:**
  $$\frac{d\psi}{dx}\bigg\vert{}_{x_i} \approx \frac{\psi_{i+1} - \psi_{i-1}}{2\Delta x}$$
* **Second Derivative (Laplacian):**
  $$\frac{d^2\psi}{dx^2}\bigg\vert{}_{x_i} \approx \frac{\psi_{i-1} - 2\psi_i + \psi_{i+1}}{\Delta x^2}$$
  Produces a real symmetric tridiagonal matrix with $O(N)$ non-zero entries.

## 2. Fourth-Order Central Difference ($O(\Delta x^4)$)
* **First Derivative:**
  $$\frac{d\psi}{dx}\bigg\vert{}_{x_i} \approx \frac{\psi_{i-2} - 8\psi_{i-1} + 8\psi_{i+1} - \psi_{i+2}}{12\Delta x}$$
* **Second Derivative (Laplacian):**
  $$\frac{d^2\psi}{dx^2}\bigg\vert{}_{x_i} \approx \frac{-\psi_{i-2} + 16\psi_{i-1} - 30\psi_i + 16\psi_{i+1} - \psi_{i+2}}{12\Delta x^2}$$
  Produces a pentadiagonal symmetric banded matrix with bandwidth $b = 2$ and dramatically reduced phase error on smooth potentials.

## 3. Sparse Representation
All derivative operators are assembled directly as `scipy.sparse.csr_matrix` objects to ensure $O(N)$ memory complexity and fast matrix-vector products.
