# Tensor Product & Hilbert Space Engine (`schrodinger.hilbert`)

This guide documents the mathematical foundations, canonical basis ordering, tensor algebra, matrix-free operators, subsystem reduction, Schmidt decomposition, foundational tensor-train (MPS) representation, memory safeguards, feature maturity matrix, and 7 runnable examples introduced in `v2.2.0` (Milestone 37).

## 1. Finite-Dimensional Hilbert Spaces & Canonical Basis Ordering
Mathematically, continuous quantum spaces such as $L^2(\mathbb{R})$ are infinite-dimensional; numerically, every computation operates on a finite-dimensional complex inner-product space $\mathbb{C}^d$ with orthonormal basis $\{\vert{}0\rangle, \dots, \vert{}d-1\rangle\}$.

For composite (including nested) spaces $\mathcal{H}_{\text{total}} = \mathcal{H}_0 \otimes \mathcal{H}_1 \otimes \cdots \otimes \mathcal{H}_{N-1}$ of dimension $D = \prod_{k=0}^{N-1} d_k$, all modules enforce **canonical C-row-major Kronecker ordering** (`C_ROW_MAJOR_KRONECKER`):

$$\text{flat}(i_0, i_1, \dots, i_{N-1}) = \sum_{k=0}^{N-1} i_k \prod_{m=k+1}^{N-1} d_m$$

Subsystem `0` is the most significant index, matching `numpy.kron`, `scipy.sparse.kron`, `ndarray.reshape(dims, order="C")`, and Milestone 36's `MultiParticleHilbertSpace`.

## 2. Matrix-Free Operators, Partial Trace & Schmidt Decomposition
* **Matrix-Free Application:** A composite term $c \cdot (A_i \otimes B_j \otimes I_{\text{rest}})$ acts on reshaped $\vert{}\Psi\rangle$ via sequential axis `tensordot` contractions in $O(D \sum d_k)$ time and $O(D)$ memory without ever materializing a $D \times D$ matrix, exposing a `scipy.sparse.linalg.LinearOperator` for `eigsh`.
* **Subsystem Reduction:** Pure-state partial traces compute $\rho_A = M M^\dagger$ directly from reshaped $\vert{}\Psi\rangle$ in $O(D d_A)$ time without allocating $\rho_{AB}$. Mixed-state partial traces support arbitrary subsystem selection, removal, and reordering.
* **Entanglement Boundaries:** For pure bipartite states, SVD Schmidt decomposition $\vert{}\Psi\rangle = \sum_i \sqrt{\lambda_i} \vert{}a_i\rangle \otimes \vert{}b_i\rangle$ classifies separability exactly (rank $1 \iff$ product state). For mixed states, the Peres–Horodecki PPT test is necessary and sufficient only for $2\times 2$ and $2\times 3$ ($d_A d_B \le 6$); higher-dimensional PPT mixed states are explicitly marked `mixed_ppt_unclassified` rather than falsely claiming separability.

## 3. Foundational Tensor-Train / MPS Representation
`TensorTrain.from_state_vector()` performs sequential TT-SVD into rank-3 cores $G_k \in \mathbb{C}^{r_k \times d_k \times r_{k+1}}$ ($r_0 = r_N = 1$) with singular-value tolerance `tol` and optional `max_bond_dim`, guaranteeing $\Vert{}\Psi - \Psi_{\text{TT}}\Vert{}_2 \le \sqrt{\sum \sigma_{\text{discarded}}^2}$. Local expectations $\langle O_k \rangle$ and inner products execute in $O(N d r^3)$ without reconstructing the dense state vector.

## 4. Memory & Computational Complexity
| Operation | Dense Matrix | Sparse CSR | Matrix-Free | Tensor-Train (MPS) |
| :--- | :--- | :--- | :--- | :--- |
| State storage | $O(D)$ | $O(D)$ | $O(D)$ | $O(N d r^2)$ |
| Operator storage | $O(D^2)$ | $O(\text{nnz})$ | $O(\sum d_k^2)$ | — |
| Apply $O\Vert{}\psi\rangle$ | $O(D^2)$ | $O(\text{nnz})$ | $O(D \sum d_k)$ | $O(N d r^3)$ (1-site) |

`MemoryPolicy` checks `max_total_dim`, `max_state_bytes`, `max_dense_matrix_bytes`, and `max_sparse_bytes` prior to allocation and raises `ResourceLimitError` on unsafe requests.

## 5. Feature Capability Matrix (`v2.2.0`)
| Capability | Status | Notes |
| :--- | :--- | :--- |
| `HilbertSpace` (atomic, $N$-body, nested, Milestone 36 bridge) | **Fully implemented** | Canonical C-order indexing & metadata |
| Dense & Sparse Kronecker `TensorProductEngine` | **Fully implemented** | Pre-allocation `MemoryPolicy` guards |
| `TensorContractionEngine` & axis permutations | **Fully implemented** | Complex-safe `tensordot`/`einsum`/views |
| `MatrixFreeOperator` & `MatrixFreeHamiltonian` (`LinearOperator`) | **Fully implemented** | Local, product, joint terms + `eigsh` |
| `SubsystemReductionEngine` (pure & mixed partial trace) | **Fully implemented** | Direct $M M^\dagger$ pure reduction + reordering |
| Pure bipartite Schmidt decomposition & von Neumann entropy | **Fully implemented** | Exact reconstruction error check |
| Mixed-state entanglement classification | **Partially implemented** | Exact PPT for $2\times 2, 2\times 3$; NPT witness for $d_A d_B > 6$ |
| `TensorTrain` / MPS foundation (TT-SVD, norm, 1-site obs) | **Partially implemented** | Foundational MPS; no full DMRG/TEBD yet |
| `TensorHilbertBenchmarkSuite` | **Experimental** | Runnable local timing/memory benchmarks |
| Full variational many-body DMRG / PEPS / MPO time evolution | **Not implemented** | Planned for future many-body milestones |

## 6. Seven Runnable Examples

### Example 1: Two-Qubit Composite State
```python
from schrodinger_solver import HilbertSpace, TensorProductEngine
from schrodinger.hilbert import BasisIndexer

hs = HilbertSpace.qubit("A") @ HilbertSpace.qubit("B")
psi = TensorProductEngine.vector_kron([1, 0], [0, 1], normalize=True)
print("dims:", hs.dims, "label for index 1:", BasisIndexer(hs).ket_label(1), "psi:", psi)
```

### Example 2: Bell State Construction
```python
from schrodinger_solver import TensorHilbertEngine

bell, hs = TensorHilbertEngine.bell_state("phi_plus")
print("Bell state in", hs.name, ":", bell)
```

### Example 3: Composite Operator Application ($\sigma_z \otimes I$)
```python
import numpy as np
from schrodinger_solver import HilbertSpace, TensorProductEngine, MatrixFreeOperator

sz = np.array([[1.0, 0.0], [0.0, -1.0]])
hs = HilbertSpace.qubit("A") @ HilbertSpace.qubit("B")
psi = TensorProductEngine.vector_kron([1, 1], [1, 0], normalize=True)
op_mf = MatrixFreeOperator.from_local(hs, "A", sz)
op_dense = TensorProductEngine.dense_matrix_kron(sz, np.eye(2))
print("Max diff |MF - Dense|:", np.max(np.abs(op_mf.apply(psi) - op_dense @ psi)))
```

### Example 4: Reduced Density Matrix ($\rho_A = \operatorname{Tr}_B(\vert{}\Phi^+\rangle\langle\Phi^+\vert{})$)
```python
from schrodinger_solver import TensorHilbertEngine
from schrodinger.hilbert import SubsystemReductionEngine

bell, hs = TensorHilbertEngine.bell_state("phi_plus")
rdm_a = SubsystemReductionEngine.reduce_pure_state(bell, hs, keep=["A"])
print("rho_A:\n", rdm_a.density_matrix)
print(f"Tr={rdm_a.trace:.6f}, S(rho_A)={rdm_a.von_neumann_entropy_nats:.6f} nats")
```

### Example 5: Schmidt Decomposition
```python
from schrodinger_solver import TensorHilbertEngine
from schrodinger.hilbert import EntanglementAnalyzer

bell, hs = TensorHilbertEngine.bell_state("phi_plus")
sch = EntanglementAnalyzer.schmidt_decomposition(bell, hs, subsystem_a=["A"])
print("Schmidt coeffs:", sch.schmidt_coefficients, "Rank:", sch.schmidt_rank, "Rec err:", sch.reconstruction_error)
```

### Example 6: Matrix-Free Hamiltonian Application & `eigsh` Solve
```python
import numpy as np
from schrodinger_solver import HilbertSpace, MatrixFreeHamiltonian
from schrodinger.hilbert import LocalTensorTerm

sx = np.array([[0.0, 1.0], [1.0, 0.0]])
sz = np.array([[1.0, 0.0], [0.0, -1.0]])
hs = HilbertSpace.from_dims([2, 2, 2, 2], names=["q0", "q1", "q2", "q3"])
terms = [LocalTensorTerm.product_term([(f"q{i}", sz), (f"q{i+1}", sz)], coefficient=-1.0) for i in range(3)]
terms += [LocalTensorTerm.single_site(f"q{i}", sx, coefficient=-0.5) for i in range(4)]
ham = MatrixFreeHamiltonian(hs, terms=terms, name="TFIM_4")
evals, _, res = ham.solve_lowest(k=3)
print("Lowest 3 TFIM energies:", evals, "max residual:", res.max())
```

### Example 7: Basic Tensor-Train (MPS) Reconstruction
```python
import numpy as np
from schrodinger_solver import HilbertSpace, TensorTrain

hs = HilbertSpace.from_dims([2] * 6)
ghz = np.zeros(hs.total_dim, dtype=np.complex128)
ghz[0] = ghz[-1] = 1.0 / np.sqrt(2.0)
tt, rep = TensorTrain.from_state_vector(ghz, hs, tol=1e-12)
abs_err, rel_err = tt.reconstruction_error(ghz)
print(f"Bonds={rep.bond_dimensions}, compression={rep.compression_ratio:.2f}x, rel_err={rel_err:.2e}")
```
