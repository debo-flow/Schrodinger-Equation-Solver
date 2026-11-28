# Hamiltonian Operator Construction

This document describes discrete quantum operator assembly in `schrodinger/operators/`.

## 1. Discrete Hamiltonian Decomposition
The discretized Hamiltonian is assembled as the sum of kinetic and potential operators:

$$ H = T + V $$

* **Kinetic Energy Operator (`KineticEnergyOperator`):**
  $$ T = -\frac{\hbar^2}{2m} D_2 $$
  where $D_2$ is the discrete second-derivative matrix from `FiniteDifferenceEngine` (2nd-order or 4th-order).
* **Potential Energy Operator (`PotentialEnergyOperator`):**
  $$ V = \operatorname{diag}\big(V(x_0), V(x_1), \dots, V(x_{M-1})\big) $$
  evaluated on interior nodes when `interior_only=True` (eliminating infinite boundary walls for `InfiniteSquareWell`) or on all grid points when `interior_only=False`.

## 2. Sparse & Dense Builders (`Hamiltonian`)
* `build_sparse(accuracy_order=2, interior_only=True)` returns a `scipy.sparse.csr_matrix`.
* `build_dense(accuracy_order=2, interior_only=True)` returns a dense NumPy `ndarray` suitable for small grids or full-spectrum inspection.
* `OperatorValidator` enforces strictly positive $m, \hbar$, matching grid dimensions, and consistent `unit_system` across kinetic and potential terms.
