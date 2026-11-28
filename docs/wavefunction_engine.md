# Wavefunction Reconstruction & Analysis Engine

This document details continuous wavefunction reconstruction, normalization, phase standardization, and orthogonality verification in `schrodinger/wavefunctions/`.

## 1. Reconstruction (`WavefunctionReconstructor`)
Raw discrete eigenvectors $\mathbf{v}_n$ returned by linear algebra routines satisfy the Euclidean norm $\sum_i |v_{n,i}|^2 = 1$ and omit zero boundary nodes on interior Dirichlet grids. Reconstruction performs three steps:
1. **Boundary Padding:** Re-attaches $\psi_n(x_0) = \psi_n(x_{N-1}) = 0$ for interior Dirichlet solves.
2. **Continuous Normalization (`NormalizationEngine`):** Rescales $\psi_n(x)$ using Simpson's rule (`IntegrationMethod.SIMPSON`, default) or trapezoidal integration (`IntegrationMethod.TRAPEZOID`) so that:
   $$ \int_{x_{\min}}^{x_{\max}} |\psi_n(x)|^2 \, dx = 1 $$
3. **Global Phase Standardization (`PhaseManager`):** Rotates $\psi_n(x)$ by a constant global phase factor $e^{-i\theta}$ so that the peak-magnitude entry is real and strictly positive, ensuring reproducible sign conventions across solvers and platforms.

## 2. State Properties & Orthogonality
* **`Wavefunction`:** Stores spatial coordinates `x`, normalized complex/real `psi`, `energy`, `probability_density` ($|\psi(x)|^2$), `expectation_x`, `variance_x`, and interior zero-crossing `nodes`.
* **`OrthogonalityAnalyzer`:** Evaluates continuous inner products $\langle \psi_m | \psi_n \rangle = \int \psi_m^*(x)\psi_n(x)\,dx$ to verify orthonormality across reconstructed eigenstates.
