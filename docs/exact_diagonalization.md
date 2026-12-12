# Exact Diagonalization & Many-Body Hamiltonian Solver (`schrodinger.ed`)

This guide documents the theoretical formulation, index conventions, sparse and matrix-free algorithms, symmetry decomposition, canonical thermal states, overlap-tracked parameter sweeps, finite-size quantum phase transition indicators, scaling boundaries, Feature Capability Matrix, and 8 runnable examples introduced in `v2.5.0` (Milestone 40).

## 1. Many-Body Hamiltonians: First & Second Quantization
A general non-relativistic many-body Hamiltonian with one-body kinetic/external terms and pairwise interactions takes the first-quantized form:

$$\hat{H} = \sum_{i=1}^{N} \left[ \hat{T}_i + V_{\text{ext}}(\mathbf{r}_i) \right] + \sum_{1 \le i < j \le N} V(\mathbf{r}_i, \mathbf{r}_j)$$

In an orthonormal single-particle basis $\{\vert{}\phi_p\rangle\}_{p=0}^{M-1}$, `schrodinger.ed` adopts **physicists' notation** (`PHYSICISTS_NOTATION_PAIR_HALF`):

$$\hat{H} = E_{\text{const}}\hat{I} + \sum_{p,q} h_{pq}\, \hat{a}_p^\dagger \hat{a}_q + \frac{1}{2} \sum_{p,q,r,s} V_{pqrs}\, \hat{a}_p^\dagger \hat{a}_q^\dagger \hat{a}_s \hat{a}_r$$

where $h_{pq} = \langle p \vert{} T + V_{\text{ext}} \vert{} q \rangle$ and $V_{pqrs} = \langle p, q \vert{} V \vert{} r, s \rangle$. The right-hand ordering $\hat{a}_s \hat{a}_r$ ensures exact pair energies without double counting: $\langle ab \vert{} H_2 \vert{} ab \rangle = V_{abab} - V_{abba}$ for fermions ($a < b$), $V_{abab} + V_{abba}$ for distinct bosons, and $V_{aaaa}$ for doubly occupied bosons.

## 2. One-Body & Two-Body Matrix Elements
* **`OneBodyMatrixElements`:** Builds Hermitian $h_{pq}$ analytically (diagonal energies, 1D harmonic oscillator, 1D tight-binding with complex Peierls phases) or via 1D quadrature (`from_spatial_orbitals_1d`, using integration by parts for exact discrete kinetic Hermiticity).
* **`TwoBodyInteractionElements` & `SparseTwoBodyTensor`:** Stores nonzero $V_{pqrs}$ sparsely and validates both Hermiticity ($V_{pqrs} = V_{rspq}^*$) and identical-particle symmetry ($V_{pqrs} = V_{qpsr}$). Supports density-density models, 1D contact interactions ($g\,\delta(x_1 - x_2)$, documented as 1D-specific), Gaussian, harmonic, and explicitly softened 1D Coulomb interactions ($g/\sqrt{(x_1-x_2)^2 + \epsilon^2}$, rejecting $\epsilon \le 0$ rather than silently regularizing singularities).

## 3. Fock-Basis Construction: Sparse CSR/CSC & Matrix-Free `LinearOperator`
* **`FockBasisHamiltonianBuilder`:** Assembles sparse COO/CSR/CSC matrices directly on Milestone 39's `FockSpace` (enforcing `max_nnz` and `MemoryPolicy.max_sparse_bytes` guards and eliminating numerical zeros).
* **`MatrixFreeFockHamiltonian`:** Subclasses `scipy.sparse.linalg.LinearOperator` to compute $\vert{}\psi'\rangle = \hat{H}\vert{}\psi\rangle$ directly from one-body/two-body transition rules without materializing any $D \times D$ matrix.

## 4. Exact Diagonalization, Ground/Excited States & Spectral Analysis
`ExactDiagonalizationSolver` validates Hermiticity **before** invoking `scipy.linalg.eigh` (`DENSE`) or `scipy.sparse.linalg.eigsh` (`SPARSE` / `MATRIX_FREE`), reconstructs orthonormal eigenstates directly into Milestone 39 `ManyBodyState` objects, checks eigenvalue residuals $\Vert{}H\psi_k - E_k\psi_k\Vert{}_2$ and orthonormality $\max\vert{}\langle\psi_i\vert{}\psi_j\rangle - \delta_{ij}\vert{}$, and reports `SpectralAnalysisReport`—explicitly distinguishing complete spectra from partial low-energy spectra and flagging numerical near-degeneracies conservatively.

## 5. Symmetry Sector Decomposition
`SymmetrySectorDecomposer` checks $\Vert{}[H, S]\Vert{}_{\max} \le \text{tol}$ **before** decomposing into conserved blocks:
* Fast $O(D)$ index slicing for diagonal Fock-basis symmetries (`ParticleNumber`, `TotalSz`).
* Exact cyclic group projectors $P_q = \frac{1}{L}\sum_r q^{-r} U^r$ for unitary spatial inversion parity and periodic lattice translations (including fermionic permutation signs).
* General Hermitian eigenspace projection for user-defined commuting symmetries.

## 6. Observables, Thermal Density Matrices, Sweeps & QPT Indicators
* **Observables (`EDObservableEngine`):** Computes Hermitian operator expectations/variances, particle-number statistics, mode occupations, 1-RDMs, pair correlations, and mode entanglement.
* **Canonical Thermal States (`ManyBodyThermalEngine`):** Computes $Z = \operatorname{Tr}(e^{-\beta H})$, $U$, $F$, $C_V$, $S$, and $\rho(\beta)$ via overflow-safe log-sum-exp arithmetic, refusing to treat truncated low-energy spectra as complete unless `allow_truncated=True` is passed explicitly.
* **Parameter Sweeps & QPT Foundations (`ParameterSweepEngine`):** Sweeps $H(\lambda) = H_0 + \lambda V$ using Hungarian-algorithm overlap matching (`linear_sum_assignment` on $\vert{}\langle\psi_a(\lambda_i)\vert{}\psi_b(\lambda_{i+1})\rangle\vert{}^2$) to track states cleanly through crossings, and computes $dE_0/d\lambda$, $d^2 E_0/d\lambda^2$, gap profiles, and finite-difference ground-state fidelity susceptibility $\chi_F(\lambda)$—explicitly labeled as **finite-size indicators** rather than thermodynamic phase transition proofs.

## 7. Computational Complexity & Scaling Limits
Exact diagonalization scales exponentially with system size ($D_F = \binom{M}{N}$, $D_B = \binom{M+N-1}{N}$). Dense `eigh` scales as $O(D^3)$ time and $O(D^2)$ memory (practical up to $D \lesssim 4\times 10^3$); sparse/matrix-free `eigsh` scales linearly per Lanczos matvec in $\text{nnz}$ (practical for low-lying states up to $D \sim 10^5\text{–}10^6$ on desktop RAM). Larger systems require approximate many-body solvers (Hartree–Fock SCF, CI, DMRG, QMC).

## 8. Feature Capability Matrix (`v2.5.0`)
| Capability | Status | Notes |
| :--- | :--- | :--- |
| `OneBodyMatrixElements` & `TwoBodyInteractionElements` | **Fully implemented** | Physicists' notation, sparse $V_{pqrs}$, Hermiticity checks |
| `ManyBodyHamiltonian` & `FockBasisHamiltonianBuilder` (COO/CSR/CSC) | **Fully implemented** | Memory & nnz guards, Hubbard constructors |
| `MatrixFreeFockHamiltonian` (`LinearOperator`) | **Fully implemented** | Zero $D\times D$ matrix allocation |
| `ExactDiagonalizationSolver` (dense, sparse, matrix-free) | **Fully implemented** | Mandatory Hermiticity check, residuals, `ManyBodyState` |
| `SpectralAnalysisReport` (gaps, clusters, partial vs. complete DOS) | **Fully implemented** | Conservative near-degeneracy reporting |
| `SymmetryOperator` & `SymmetrySectorDecomposer` | **Fully implemented** | $[H,S]=0$ check; $N$, $S_z$, parity, translation, custom |
| `EDObservableEngine` & `ManyBodyThermalEngine` | **Fully implemented** | Complete vs. truncated thermal audit |
| `ParameterizedHamiltonian`, overlap-tracked sweeps & QPT indicators | **Fully implemented** | Hungarian overlap matching, $\chi_F$, finite-size disclaimer |
| `EDBenchmarkSuite` | **Experimental** | Runnable local timing & memory measurements |
| Hartree–Fock SCF / Coupled Cluster / DMRG / GPU-accelerated ED | **Not implemented** | Planned for future approximate/scalable many-body milestones |

## 9. Eight Runnable Examples

### Example 1: Non-Interacting Bosonic System (Condensation)
```python
from schrodinger_solver import BosonicFockSpace, ManyBodyHamiltonian, ExactDiagonalizationSolver
from schrodinger.ed import OneBodyMatrixElements

b_sp = BosonicFockSpace(num_modes=4, num_particles=3)
h = ManyBodyHamiltonian(b_sp, one_body=OneBodyMatrixElements.harmonic_oscillator_eigenbasis(4, omega=1.0))
gs = ExactDiagonalizationSolver.solve_ground_state(h)
print(f"3-Boson HO E0 = {gs.energy:.6f} (exact = 1.500000), residual = {gs.residual:.2e}")
```

### Example 2: Non-Interacting Fermionic System (Fermi Sea)
```python
from schrodinger_solver import FermionicFockSpace, ManyBodyHamiltonian, ExactDiagonalizationSolver
from schrodinger.ed import OneBodyMatrixElements

f_sp = FermionicFockSpace(num_modes=5, num_particles=3)
h = ManyBodyHamiltonian(f_sp, one_body=OneBodyMatrixElements.harmonic_oscillator_eigenbasis(5, omega=1.0))
gs = ExactDiagonalizationSolver.solve_ground_state(h)
print(f"3-Fermion HO E0 = {gs.energy:.6f} (exact = 0.5+1.5+2.5 = 4.5)")
```

### Example 3: Two-Site Spinful Fermi-Hubbard Model
```python
from schrodinger_solver import ManyBodyHamiltonian, ExactDiagonalizationSolver

h_hub = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=2, num_particles=2, hopping_t=1.0, onsite_u=4.0)
ed = ExactDiagonalizationSolver.solve(h_hub, num_eigenstates=None)
print("2-site Hubbard exact spectrum:", ed.energies.round(6))
```

### Example 4: Ground-State Calculation with Residual Check
```python
from schrodinger_solver import ManyBodyHamiltonian, ExactDiagonalizationSolver

h = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=4, num_particles=3, hopping_t=1.0, onsite_u=2.5)
gs = ExactDiagonalizationSolver.solve_ground_state(h)
print(f"E0={gs.energy:.6f}, gap={gs.ground_gap:.6f}, residual={gs.residual:.2e}")
```

### Example 5: Excited-State Spectrum & Orthogonality Verification
```python
from schrodinger_solver import ManyBodyHamiltonian, ExactDiagonalizationSolver

h = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=4, num_particles=3, hopping_t=1.0, onsite_u=2.0)
ed = ExactDiagonalizationSolver.solve_excited_states(h, num_states=6)
print("Lowest 6 energies:", ed.energies.round(5), "orth_err:", f"{ed.orthogonality_error:.2e}")
```

### Example 6: Many-Body Expectation Values & Mode Entanglement
```python
from schrodinger_solver import ManyBodyHamiltonian, ExactDiagonalizationSolver
from schrodinger.ed import EDObservableEngine

h = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=2, num_particles=2, hopping_t=1.0, onsite_u=4.0)
ed = ExactDiagonalizationSolver.solve(h, num_eigenstates=2)
rep = EDObservableEngine.eigenstate_report(ed, state_index=0, modes_a=[0, 1])
print("Site-0 mode entropy (bits):", f"{rep['mode_entanglement'].von_neumann_entropy_bits:.4f}")
```

### Example 7: Parameter-Dependent Hamiltonian & QPT Indicators
```python
import numpy as np
from schrodinger_solver import ManyBodyHamiltonian, ParameterizedHamiltonian
from schrodinger.ed import ParameterSweepEngine

h0 = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=4, num_particles=2, hopping_t=1.0, onsite_u=0.0)
hv = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=4, num_particles=2, hopping_t=0.0, onsite_u=1.0)
sw = ParameterSweepEngine.sweep(ParameterizedHamiltonian(h0, hv, "U"), np.linspace(0.0, 6.0, 13), num_states=4)
qpt = ParameterSweepEngine.analyze_phase_indicators(sw)
print(f"Min gap={qpt.min_gap_value:.4f} at U={qpt.min_gap_lambda:.2f}, peak chi_F={qpt.peak_susceptibility_value:.4f}")
```

### Example 8: Sparse vs. Matrix-Free Solver Comparison
```python
from schrodinger_solver import ManyBodyHamiltonian, ExactDiagonalizationSolver, EDSolverStrategy

h = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=3, num_particles=3, hopping_t=1.0, onsite_u=3.0)
ed_sp = ExactDiagonalizationSolver.solve(h, num_eigenstates=4, strategy=EDSolverStrategy.SPARSE)
ed_mf = ExactDiagonalizationSolver.solve(h, num_eigenstates=4, strategy=EDSolverStrategy.MATRIX_FREE)
print("Max |E_sparse - E_matrix_free|:", f"{abs(ed_sp.energies - ed_mf.energies).max():.2e}")
```
