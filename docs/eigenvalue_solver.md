# Eigenvalue Solver Engine

This document specifies the Hermitian eigenvalue solver architecture in `schrodinger/solvers/`.

## 1. Solver Configuration & Automatic Dispatch (`SolverConfig`, `EigenvalueSolver`)
* **`SolverMethod.DENSE` (`DenseSolver`):** Uses `scipy.linalg.eigh` with `subset_by_index=(0, k-1)` for small matrices ($N \le \text{sparse\_threshold}$) or when requesting nearly the entire spectrum ($k \ge N - 1$).
* **`SolverMethod.SPARSE` (`SparseSolver`):** Uses ARPACK Lanczos iteration (`scipy.sparse.linalg.eigsh(..., which="SA")`) for large sparse Hamiltonians requesting the lowest $k \ll N$ bound states.
* **`SolverMethod.AUTO`:** Automatically selects `DENSE` or `SPARSE` based on matrix dimension and requested eigenvalue count.

## 2. Eigenpair Validation & Degeneracy Detection
* **`EigenpairValidator`:** Computes the residual norm for every returned eigenpair $(E_n, \mathbf{v}_n)$:
  $$r_n = \Vert{}H \mathbf{v}_n - E_n \mathbf{v}_n\Vert{}_2$$
  and raises an error if any residual exceeds the configured tolerance.
* **`DegeneracyAnalyzer`:** Sorts eigenvalues in ascending order and groups indices whose energies satisfy $\vert{}E_i - E_j\vert{} \le \epsilon_{\text{deg}}$, identifying degenerate manifolds for downstream analysis and perturbation theory.
