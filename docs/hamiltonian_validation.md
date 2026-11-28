# Hamiltonian Mathematical Validation

This document covers the operator verification checks implemented in `schrodinger/analysis/`.

## 1. Hermiticity Verification (`HermiticityAnalyzer`)
A physical Hamiltonian must satisfy $H = H^\dagger$. The analyzer evaluates the maximum entrywise Hermiticity deviation:

$$ \epsilon_{\text{herm}} = \max_{i,j} |H_{ij} - H_{ji}^*| $$

without converting sparse matrices to dense arrays, confirming $\epsilon_{\text{herm}} \le \text{tolerance}$ before eigenvalue or time-evolution computations proceed.

## 2. Structural & Numerical Health Checks
* **Finiteness:** Rejects matrices containing `NaN` or `Inf` entries (commonly triggered if `interior_only=False` is mistakenly used with `InfiniteSquareWell`).
* **Dimension & Shape:** Verifies square $(M \times M)$ alignment with the underlying `SpatialGrid`.
* **Spectral Bounds:** Gershgorin disk bounds provide $O(\mathrm{nnz})$ lower and upper limits on the eigenvalue spectrum to diagnose stiffness and guide shift-invert solvers.
