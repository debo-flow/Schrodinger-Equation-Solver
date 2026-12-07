# Identical Particles & Quantum Statistics (`schrodinger.statistics`)

This guide documents the theoretical framework, numerical algorithms, computational complexity, non-relativistic scope boundaries, Feature Capability Matrix, and 6 runnable examples introduced in `v2.3.0` (Milestone 38).

## 1. Identical Particles, Indistinguishability & Exchange Symmetry
Two quantum particles are **identical** if they share all intrinsic properties (mass, spin, charge, and internal Hilbert space). Because swapping two identical particles cannot change any physical measurement probability, physical states must transform under a 1D representation of the symmetric group $S_N$:

$$P_\pi \vert{}\Psi_B\rangle = +\vert{}\Psi_B\rangle \quad (\text{bosons}), \qquad P_\pi \vert{}\Psi_F\rangle = \operatorname{sign}(\pi)\,\vert{}\Psi_F\rangle \quad (\text{fermions})$$

`PermutationEngine` implements the left group action $P_\sigma (P_\pi \vert{}\Psi\rangle) = P_{\sigma \circ \pi} \vert{}\Psi\rangle$ consistent with Milestone 37's `C_ROW_MAJOR_KRONECKER` ordering and validates exchange symmetry in $O(N)$ using the $N-1$ adjacent transpositions $P_{k, k+1}$.

## 2. Symmetrization, Antisymmetrization & Pauli Exclusion
$$\hat{S} = \frac{1}{N!}\sum_{\pi \in S_N} P_\pi, \qquad \hat{A} = \frac{1}{N!}\sum_{\pi \in S_N} \operatorname{sign}(\pi)\,P_\pi$$

* **Bosonic Symmetrization:** `SymmetrizationEngine.symmetrize_orbitals` deduplicates repeated orbitals via multiset permutations so identical orbitals (e.g., $\vert{}a, a, \dots, a\rangle$) construct without redundant factorial work.
* **Fermionic Antisymmetrization & Pauli Exclusion:** `antisymmetrize_orbitals` inspects the orbital Gram matrix $G_{ij} = \langle \phi_i \vert{} \phi_j \rangle$ first; if two orbitals are identical or linearly dependent ($\det G = 0$), the antisymmetric state vanishes identically and raises `NormalizationError` (never normalizing a zero vector).

## 3. Slater Determinants & Bosonic Permanents
* **Slater Determinants (`SlaterDeterminant`):** Represents $\vert{}\Psi_F\rangle = (N! \det G)^{-1/2} \det[\phi_i(x_j)]$ compactly in $O(N d)$ memory, computing exact overlaps $\langle \Phi \vert{} \Psi \rangle = \det(\langle \phi_i \vert{} \psi_j \rangle) / \sqrt{\det G_\phi \det G_\psi}$ in $O(N^3)$ for both orthogonal and non-orthogonal linearly independent orbitals.
* **Bosonic Permanents (`BosonicPermanent`, `ryser_permanent`):** Evaluates $\operatorname{per}(M) = \sum_\pi \prod_i M_{i, \pi(i)}$ via Ryser's exact $O(n\,2^n)$ Gray-code algorithm (never substituting a determinant), guarded by `max_dim = 16` because exact permanent evaluation is `#P`-hard.

## 4. Occupation-Number Representation & Second Quantization
For $N$ particles across $M$ orthogonal modes, `OccupationBasis` works directly in the physical subspace of exact dimension:

$$D_B = \binom{M + N - 1}{N}, \qquad D_F = \binom{M}{N}$$

Using canonical mode order $0 < 1 < \dots < M-1$, `SecondQuantizationEngine` builds sparse CSR creation ($a_k^\dagger, c_k^\dagger$), annihilation ($a_k, c_k$), and number ($\hat{n}_k$) operators satisfying:
* Bosons: $[a_i, a_j^\dagger] = \delta_{ij}$, $[a_i, a_j] = [a_i^\dagger, a_j^\dagger] = 0$ (verified on the untruncated interior $N < N_{\max}$).
* Fermions: $\{c_i, c_j^\dagger\} = \delta_{ij}$, $\{c_i, c_j\} = \{c_i^\dagger, c_j^\dagger\} = 0$ with exact preceding-mode sign $(-1)^{\sum_{j < k} n_j}$ across the full $2^M$-dimensional Fock space.

## 5. Identical-Particle Hamiltonians, Observables & Density Matrices
* **Exchange-Invariant Hamiltonians:** `IdenticalParticleHamiltonian.check_permutation_invariance` verifies $[H, P_{k,k+1}] = 0$ and never silently projects symmetry-breaking interactions. `FockSpaceHamiltonian` assembles sparse $D_B \times D_B$ or $D_F \times D_F$ Hamiltonians from one-body $h_{pq}$ and two-body $V_{pqrs}$ tensors (plus 1D Bose-/Fermi-Hubbard models).
* **Observables & RDM Distinction:** `IdenticalParticleObservables` computes 1-RDMs $\gamma_{pq} = \langle a_p^\dagger a_q \rangle$ and pair correlations $G^{(2)}_{pq} = \langle a_p^\dagger a_q^\dagger a_q a_p \rangle$, while strictly separating **particle-label partial trace** (which carries baseline exchange entropy $\ln N$ even for single Slater determinants) from **physical mode-subspace partial trace** (pure with $S = 0$ for any single Fock state).

## 6. Non-Relativistic Limitations & Spin-Statistics Scope
The non-relativistic Schrödinger equation does **not** derive the spin-statistics theorem (which arises from Lorentz invariance and microcausality in 3+1D relativistic quantum field theory). `IdenticalParticleSystem` validates standard 3D spin-statistics pairings (integer spin $\to$ bosonic, half-integer spin $\to$ fermionic) as a postulate while allowing explicit `ABSTRACT_SYMMETRIC` / `ABSTRACT_ANTISYMMETRIC` models.

## 7. Feature Capability Matrix (`v2.3.0`)
| Capability | Status | Notes |
| :--- | :--- | :--- |
| `IdenticalParticleSystem` & spin-statistics metadata | **Fully implemented** | Bridges to Milestones 36 & 37 |
| $S_N$ `Permutation` & `PermutationEngine` | **Fully implemented** | Left group action, parity, factorial guard |
| Bosonic symmetrization & fermionic antisymmetrization | **Fully implemented** | Deduplicated bosons; strict Pauli checks |
| `SlaterDeterminant` (orthogonal & non-orthogonal) | **Fully implemented** | Exact $O(N^3)$ overlaps & tensor expansion |
| `BosonicPermanent` & Ryser permanent | **Partially implemented** | Exact up to `max_dim=16` (`#P`-hard bound) |
| `OccupationBasis` ($D_B, D_F$) & `FockState` | **Fully implemented** | Pre-allocation `MemoryPolicy` checks |
| `SecondQuantizationEngine` (CCR & CAR operators) | **Fully implemented** | Sparse CSR creation/annihilation/number |
| `IdenticalParticleHamiltonian` & `FockSpaceHamiltonian` | **Fully implemented** | $[H, P_{ij}]=0$ check + sparse Fock eigensolver |
| `IdenticalParticleObservables` (1-RDM, $G^{(2)}$, mode/particle RDM) | **Fully implemented** | Explicit particle-label vs. mode-cut separation |
| `StatisticsBenchmarkSuite` | **Experimental** | Runnable local timing & memory benchmarks |
| Mean-field Hartree–Fock SCF / DFT / coupled-cluster / relativistic QFT | **Not implemented** | Deferred to future many-body milestones |

## 8. Six Runnable Examples

### Example 1: Two-Boson Symmetric State
```python
import numpy as np
from schrodinger_solver import HilbertSpace, ParticleStatistics
from schrodinger.statistics import SymmetrizationEngine, PermutationEngine

hs = HilbertSpace.from_dims([2, 2])
res = SymmetrizationEngine.symmetrize_orbitals([np.array([1, 0]), np.array([0, 1])], hs)
print("Two-boson state:", res.state, "Valid:", PermutationEngine.validate_exchange_symmetry(res.state, hs, ParticleStatistics.BOSONIC).is_valid_for_expected)
```

### Example 2: Two-Fermion Antisymmetric State & Pauli Exclusion
```python
import numpy as np
from schrodinger_solver import HilbertSpace
from schrodinger.statistics import SymmetrizationEngine

hs = HilbertSpace.from_dims([2, 2])
res_f = SymmetrizationEngine.antisymmetrize_orbitals([np.array([1, 0]), np.array([0, 1])], hs)
res_pauli = SymmetrizationEngine.antisymmetrize_orbitals([np.array([1, 0]), np.array([1, 0])], hs, raise_on_pauli=False)
print("Two-fermion state:", res_f.state, "| Same orbital vanished:", res_pauli.vanished)
```

### Example 3: Slater Determinant with Non-Orthogonal Complex Orbitals
```python
import numpy as np
from schrodinger_solver import SlaterDeterminant

sd = SlaterDeterminant([np.array([1.0, 0.0, 0.0]), np.array([0.6, 0.8j, 0.0])])
print(f"det(Gram)={sd.gram_determinant:.4f}, self-overlap={sd.inner_product(sd):.4f}")
```

### Example 4: Bosonic & Fermionic Occupation-Number Basis Dimensions
```python
from schrodinger_solver import OccupationBasis, ParticleStatistics

b_bos = OccupationBasis(num_modes=5, num_particles=3, statistics=ParticleStatistics.BOSONIC)
b_fer = OccupationBasis(num_modes=5, num_particles=3, statistics=ParticleStatistics.FERMIONIC)
print(f"M=5, N=3 -> D_B={b_bos.dim} (C(7,3)=35), D_F={b_fer.dim} (C(5,3)=10)")
```

### Example 5: Creation & Annihilation Operators (CCR & CAR Verification)
```python
from schrodinger_solver import SecondQuantizationEngine, ParticleStatistics

sq_b = SecondQuantizationEngine(num_modes=3, statistics=ParticleStatistics.BOSONIC, max_particles=3)
sq_f = SecondQuantizationEngine(num_modes=4, statistics=ParticleStatistics.FERMIONIC)
print("Boson CCR passed:", sq_b.validate_canonical_algebra().passed)
print("Fermion CAR passed:", sq_f.validate_canonical_algebra().passed)
```

### Example 6: Bosonic vs. Fermionic 1D Hubbard Hamiltonians
```python
from schrodinger_solver import FockSpaceHamiltonian, ParticleStatistics
from schrodinger.statistics import IdenticalParticleObservables

h_b = FockSpaceHamiltonian.hubbard_1d(num_sites=4, num_particles=2, statistics=ParticleStatistics.BOSONIC, onsite_u=2.0)
h_f = FockSpaceHamiltonian.hubbard_1d(num_sites=4, num_particles=2, statistics=ParticleStatistics.FERMIONIC, onsite_u=2.0)
ev_b, vec_b, _ = h_b.solve_lowest(k=1)
ev_f, vec_f, _ = h_f.solve_lowest(k=1)
print(f"Bose-Hubbard E0={ev_b[0]:.5f} (diag G2={IdenticalParticleObservables.pair_correlation_matrix(vec_b[:,0], h_b.basis).diagonal().round(3)})")
print(f"Fermi-Hubbard E0={ev_f[0]:.5f} (diag G2={IdenticalParticleObservables.pair_correlation_matrix(vec_f[:,0], h_f.basis).diagonal().round(3)})")
```
