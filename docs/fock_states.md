# Bosonic & Fermionic State Representation Engine (`schrodinger.fock`)

This guide documents the unified Fock space architecture, bosonic and fermionic state representations, sparse and bitstring backends, particle-number sectors, second-quantization operators, state transformations, mode entanglement, safe JSON serialization, Feature Capability Matrix, and 8 runnable examples introduced in `v2.4.0` (Milestone 39).

## 1. Fock Space vs. Fixed-Particle-Number Hilbert Space
A fixed-$N$ many-body Hilbert space $\mathcal{F}_N$ contains only states with exactly $N$ identical particles. The full (variable-particle-number) Fock space is the orthogonal direct sum:

$$\mathcal{F} = \bigoplus_{N \ge 0} \mathcal{F}_N = \mathcal{F}_0 \oplus \mathcal{F}_1 \oplus \mathcal{F}_2 \oplus \cdots$$

`FockSpace` supports both fixed-$N$ spaces (`num_particles=N`, `is_fixed_particle_number == True`) and multi-sector spaces (`particle_sectors` or `(min_particles, max_particles)`).

## 2. Bosonic & Fermionic Fock Spaces & Canonical Ordering
For $M$ orthogonal single-particle modes (`ModeSpec` metadata, optional per-mode occupancy caps, and mode restrictions):

* **`BosonicFockSpace`:** Occupations $n_k \in \{0, 1, 2, \dots\}$ with unconstrained sector dimension $D_B = \binom{M + N - 1}{N}$. Variable-$N$ bosonic spaces require an explicit `max_particles` cutoff.
* **`FermionicFockSpace`:** Strict Pauli exclusion $n_k \in \{0, 1\}$ with sector dimension $D_F = \binom{M}{N}$ and full Fock space dimension $2^M$. Supports compact integer bitstring encoding ($n_k = (\text{bits} \gg k) \,\&\, 1$).
* **Canonical Ordering (`ASCENDING_SECTOR_REVLEX_OCCUPATION`):** Modes are ordered $0 < 1 < \dots < M - 1$; sectors are ordered by ascending $N$; within each sector, occupation tuples follow reverse-lexicographic order (matching Milestone 38 `OccupationBasis`).

## 3. Unified `ManyBodyState` & Sparse/Bitstring Storage
`ManyBodyState` unifies three backends under one API:
* `StorageBackend.DENSE`: Contiguous `complex128` array of length `total_dim` (guarded by `MemoryPolicy`).
* `StorageBackend.SPARSE`: Dictionary mapping occupation tuples $\to$ complex amplitudes ($O(\text{nnz})$ memory).
* `StorageBackend.BITSTRING`: Fermionic integer bitstring $\to$ complex amplitudes ($O(\text{nnz})$ memory, $O(1)$ bitwise Jordan–Wigner sign).

Sparse and bitstring states allow exact manipulation even in huge Fock spaces (e.g., $M = 30, N = 15$, $D_F = 155{,}117{,}520$) without ever materializing the full basis.

## 4. Second-Quantization Operators & Fermionic Sign Convention
`FockOperatorEngine` applies $a_k^\dagger, a_k, c_k^\dagger, c_k, \hat{n}_k$ and composite `OperatorSequence`s directly on `ManyBodyState`s in their native backend:
* **Bosons:** $a_k^\dagger \vert{}\dots, n_k, \dots\rangle = \sqrt{n_k + 1} \vert{}\dots, n_k + 1, \dots\rangle$, $a_k \vert{}\dots, n_k, \dots\rangle = \sqrt{n_k} \vert{}\dots, n_k - 1, \dots\rangle$.
* **Fermions:** $c_k^\dagger, c_k$ include the exact canonical sign $(-1)^{\sum_{j < k} n_j}$ computed in $O(1)$ via `popcount(bitstring & ((1 << k) - 1))`.

## 5. Particle-Number Sectors, Transformations & Density Matrices
* **Multi-Sector States:** Any Fock state decomposes orthogonally as $\vert{}\Psi\rangle = \sum_N \vert{}\Psi_N\rangle$ via `decompose_sectors()` and `project_sector(N)`, with `particle_number_distribution()` reporting $P(N), \langle N \rangle, \operatorname{Var}(N)$.
* **Coherence vs. Classical Mixtures:** `FockDensityMatrix` validates $\operatorname{Tr}(\rho) = 1$, $\rho^\dagger = \rho$, $\rho \ge 0$, and computes `sector_coherence_frobenius` to distinguish coherent superpositions across $N$ from classical mixtures—never silently dephasing off-diagonal blocks.
* **Transformations (`StateTransformationEngine`):** Supports lossless backend switches, Fock-space embedding/projection (explicitly reporting any `truncated_weight`), fixed-$N$ Fock $\leftrightarrow$ first-quantized tensor conversion, and direct `SlaterDeterminant` / `BosonicPermanent` $\to$ `ManyBodyState` expansion without forming $M^N$ tensors.

## 6. Mode Entanglement vs. Particle-Label Entanglement
For identical particles, particle labels are unphysical; `ModeEntanglementAnalyzer.analyze_mode_bipartition(state, modes_a)` computes physical mode-reduced density matrices $\rho_A = \operatorname{Tr}_B(\vert{}\Psi\rangle\langle\Psi\vert{})$ across any (contiguous or interleaved) mode partition, including exact fermionic mode-reordering parity signs. Single Fock basis states / Slater determinants have exact zero mode entanglement ($S = 0$).

## 7. Computational Complexity & Safe Serialization
* Basis dimension counting runs in $O(1)$ (unconstrained) or $O(M N)$ DP (per-mode caps) without enumerating basis states.
* `FockStateSerializer` saves and reloads states as strictly validated, versioned UTF-8 JSON (`format_version = "2.4.0"`), avoiding `pickle` completely.

## 8. Feature Capability Matrix (`v2.4.0`)
| Capability | Status | Notes |
| :--- | :--- | :--- |
| `FockSpace`, `BosonicFockSpace`, `FermionicFockSpace` | **Fully implemented** | Fixed-$N$, multi-$N$, per-mode caps, lazy iteration |
| Unified `ManyBodyState` (`dense`, `sparse`, `bitstring`) | **Fully implemented** | Cross-space validation, Gram-Schmidt, fidelity |
| Sparse-native `FockOperatorEngine` & `OperatorSequence` | **Fully implemented** | Auto sector shift, exact CCR/CAR verification |
| `StateTransformationEngine` (backend, Fock, 1st-quant, Slater/Perm) | **Fully implemented** | Explicit truncation auditing |
| `FockDensityMatrix` & `ManyBodyObservables` | **Fully implemented** | Pure/mixed, sector coherence, 1-RDM, $G^{(2)}$, 2-body |
| `ModeEntanglementAnalyzer` (mode bipartition & correlations) | **Fully implemented** | Exact fermionic parity signs for interleaved cuts |
| `FockStateSerializer` (safe versioned JSON save/load) | **Fully implemented** | Zero `pickle`; full schema & Pauli re-validation |
| `FockBenchmarkSuite` | **Experimental** | Runnable local timing & memory measurements |
| Full many-body ground-state SCF / CI / CCSD / DMRG solvers | **Not implemented** | Deferred to future many-body solver milestones |

## 9. Eight Runnable Examples

### Example 1: Construct a Bosonic Fock Space
```python
from schrodinger_solver import BosonicFockSpace, ManyBodyState

b_space = BosonicFockSpace(num_modes=4, num_particles=3)
st = ManyBodyState.from_occupation(b_space, (2, 1, 0, 0))
print(f"D_B = {b_space.total_dim} (C(6,3)=20), norm = {st.norm:.6f}")
```

### Example 2: Construct a Fermionic Fock Space (Bitstring Backend)
```python
from schrodinger_solver import FermionicFockSpace, ManyBodyState
from schrodinger.fock import StorageBackend

f_space = FermionicFockSpace(num_modes=5, num_particles=2)
st = ManyBodyState.from_occupation(f_space, (1, 0, 1, 0, 0), backend=StorageBackend.BITSTRING)
print(f"D_F = {f_space.total_dim} (C(5,2)=10), bitstring map = {st.to_bitstring_dict()}")
```

### Example 3: Lazy Occupation-Number Basis Enumeration
```python
from schrodinger_solver import BosonicFockSpace

space = BosonicFockSpace(num_modes=3, num_particles=3)
print("Canonical basis:", list(space.iter_occupations()))
```

### Example 4: Create and Annihilate Particles (Exact Bosonic $\sqrt{n}$ & Fermionic Signs)
```python
from schrodinger_solver import FermionicFockSpace, ManyBodyState
from schrodinger.fock import FockOperatorEngine

f_multi = FermionicFockSpace(num_modes=4)
st = ManyBodyState.from_occupation(f_multi, (1, 0, 1, 0))
st_c1 = FockOperatorEngine.create(st, mode=1)
print("c_1^dag |1,0,1,0> amplitude on |1,1,1,0>:", st_c1.amplitude((1, 1, 1, 0)))  # -1.0
```

### Example 5: Construct a Multi-Sector Superposition
```python
import math
from schrodinger_solver import BosonicFockSpace, ManyBodyState

b_multi = BosonicFockSpace(num_modes=3, min_particles=0, max_particles=2)
psi = ManyBodyState.from_amplitudes(b_multi, {(0, 0, 0): 0.5, (1, 0, 0): 0.5j, (1, 1, 0): math.sqrt(0.5)})
print("Sectors:", list(psi.decompose_sectors().keys()))
```

### Example 6: Particle-Number Distribution & Mode Occupations
```python
from schrodinger_solver import BosonicFockSpace, ManyBodyState
from schrodinger.fock import ManyBodyObservables

b_multi = BosonicFockSpace(num_modes=2, min_particles=0, max_particles=2)
psi = ManyBodyState.from_amplitudes(b_multi, {(0, 0): 1.0, (2, 0): 1.0}, normalize=True)
dist = ManyBodyObservables.particle_number_distribution(psi)
print(f"<N>={dist.mean:.3f}, Var(N)={dist.variance:.3f}, <n_k>={ManyBodyObservables.mode_occupations(psi)}")
```

### Example 7: Convert Between State Representations (Slater $\to$ Fock $\to$ Dense)
```python
import numpy as np
from schrodinger_solver import SlaterDeterminant
from schrodinger.fock import StateTransformationEngine, StorageBackend

sd = SlaterDeterminant([np.array([1.0, 0.0, 0.0]), np.array([0.6, 0.8j, 0.0])])
mb_bits, _ = StateTransformationEngine.slater_determinant_to_many_body(sd, backend=StorageBackend.BITSTRING)
mb_dense, rep = StateTransformationEngine.convert_backend(mb_bits, StorageBackend.DENSE)
print("Exact:", rep.is_exact, "Dense vector:", mb_dense.to_dense_vector())
```

### Example 8: Save and Reload a Many-Body State (Safe JSON)
```python
from schrodinger_solver import BosonicFockSpace, ManyBodyState
from schrodinger.fock import FockStateSerializer

space = BosonicFockSpace(num_modes=3, num_particles=2)
st = ManyBodyState.from_amplitudes(space, {(2, 0, 0): 0.6, (0, 1, 1): 0.8j})
json_text = FockStateSerializer.to_json(st)
reloaded = FockStateSerializer.from_json(json_text)
print("Identical reconstruction:", reloaded.is_close(st))
```
