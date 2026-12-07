# Multi-Particle Quantum System Framework

This guide documents the architecture, mathematical conventions, memory/complexity scaling, reduced density matrices, exchange symmetry foundation, and 10 runnable examples of `schrodinger.multiparticle` (introduced in `v2.1.0`).

## 1. Composite Hilbert Spaces & Tensor Ordering
For $N$ distinguishable particles $\{0, 1, \dots, N-1\}$ with individual Hilbert space dimensions $d_i$, the total Hilbert space is the Kronecker tensor product:

$$\mathcal{H}_{\text{total}} = \mathcal{H}_0 \otimes \mathcal{H}_1 \otimes \cdots \otimes \mathcal{H}_{N-1}, \qquad \dim(\mathcal{H}_{\text{total}}) = \prod_{i=0}^{N-1} d_i$$

* **Product vs. Entangled States:** A product state $\vert{}\Psi\rangle = \vert{}\psi_0\rangle \otimes \cdots \otimes \vert{}\psi_{N-1}\rangle$ has Schmidt rank 1 across every bipartition; general composite states can be non-separable (entangled) and are diagnosed via `schmidt_values()` and `MultiParticleDensityMatrix`.
* **Operator Embedding:** Any single-particle operator $A_i$ acts on $\mathcal{H}_{\text{total}}$ as $I_0 \otimes \cdots \otimes A_i \otimes \cdots \otimes I_{N-1}$ via sparse CSR `scipy.sparse.kron` or matrix-free axis contraction (`LinearOperator`).

## 2. Multi-Particle Hamiltonians, Interactions & COM Separation
$$H = \sum_{i=0}^{N-1} \left(-\frac{\hbar^2}{2 m_i}\nabla_i^2 + V_{\text{ext}, i}(r_i)\right) + \sum_{0 \le i < j < N} V_{ij}(\vert{}r_i - r_j\vert{})$$

* **Singular Pair Potentials:** `CoulombPairInteraction` ($g / \vert{}r_i - r_j\vert{}$) strictly raises `InvalidPotentialError` at coincident coordinates $r_i = r_j$ rather than silently introducing an unphysical cutoff. Use `SoftCoreInteraction` explicitly when transverse confinement justifies a soft core.
* **Two-Particle COM & Relative Coordinates:** $M = m_1 + m_2$, $\mu = \frac{m_1 m_2}{m_1 + m_2}$, $R = \frac{m_1 r_1 + m_2 r_2}{M}$, $r = r_1 - r_2$. `TwoParticleSystem.check_separability()` verifies when $H$ separates into $H_{\text{CM}}(R) + H_{\text{rel}}(r)$ (free particles or equal-frequency harmonic traps with translation-invariant $V_{12}$) and rejects separability for arbitrary external traps.

## 3. Computational Complexity & Memory Limits
Because $\dim(\mathcal{H}_{\text{total}}) = \prod_i d_i$ grows **exponentially** in particle count $N$, exact grid-based diagonalization is practical for small $N$ (e.g., 2 particles on $30\text{–}80$ grid points, or 3 particles on $8\text{–}16$ grid points, or $N \le 16$ spin-1/2 particles). `MultiParticleHilbertSpace` enforces `max_total_dim`, `max_dense_dim`, and `max_state_bytes` before allocation, raising `ResourceLimitError` instead of exhausting RAM.

## 4. Ten Runnable Examples

### Example 1: Two Distinguishable Non-Interacting Particles
```python
from schrodinger_solver import MultiParticleSystem, QuantumParticle
from schrodinger.multiparticle import SpatialGridSpec

grid = SpatialGridSpec(-5.0, 5.0, 30)
sys2 = MultiParticleSystem()
sys2.add_particle(QuantumParticle("p1", mass=1.0, grid=grid))
sys2.add_particle(QuantumParticle("p2", mass=1.0, grid=grid))
sys2.add_harmonic_trap("p1", omega=1.0)
sys2.add_harmonic_trap("p2", omega=1.0)
res = sys2.solve(num_eigenvalues=4)
print("Non-interacting 2-particle HO energies (exact: 1, 2, 2, 3):", res.eigenvalues())
```

### Example 2: Two Particles with Different Masses
```python
from schrodinger_solver import MultiParticleSystem, QuantumParticle
from schrodinger.multiparticle import SpatialGridSpec, TwoParticleCoordinates

coords = TwoParticleCoordinates.from_masses(1.0, 3.0)
print(f"Total mass M={coords.total_mass}, reduced mass mu={coords.reduced_mass}")

grid = SpatialGridSpec(-5.0, 5.0, 30)
sys_u = MultiParticleSystem()
sys_u.add_particle(QuantumParticle("light", mass=1.0, grid=grid))
sys_u.add_particle(QuantumParticle("heavy", mass=3.0, grid=grid))
sys_u.add_harmonic_trap("light", omega=1.0)
sys_u.add_harmonic_trap("heavy", omega=1.5)
print("Ground energy (exact: 0.5 + 0.75 = 1.25):", sys_u.solve(num_eigenvalues=1).ground_energy)
```

### Example 3: Two-Particle Harmonic Interaction (vs. Exact COM/Relative Analytical Energies)
```python
from schrodinger_solver import MultiParticleSystem, QuantumParticle
from schrodinger.multiparticle import SpatialGridSpec, HarmonicInteraction, TwoParticleSystem

grid = SpatialGridSpec(-5.5, 5.5, 34)
p1 = QuantumParticle("p1", mass=1.0, grid=grid)
p2 = QuantumParticle("p2", mass=2.0, grid=grid)
tp = TwoParticleSystem(p1, p2, interaction=HarmonicInteraction(spring_constant=1.0), omega_1=1.0, omega_2=1.0)
print("Separable:", tp.check_separability())
print("Analytical energies:", tp.analytical_harmonic_energies(4))

sys_h = MultiParticleSystem()
sys_h.add_particle(p1); sys_h.add_particle(p2)
sys_h.add_harmonic_trap("p1", 1.0); sys_h.add_harmonic_trap("p2", 1.0)
sys_h.add_interaction(HarmonicInteraction(spring_constant=1.0), "p1", "p2")
print("Numerical energies :", sys_h.solve(num_eigenvalues=4).eigenvalues())
```

### Example 4: Two-Particle Product vs. Entangled Composite States
```python
from schrodinger_solver import QuantumParticle
from schrodinger.multiparticle import MultiParticleHilbertSpace, MultiParticleState

hs = MultiParticleHilbertSpace([QuantumParticle("A", spin="1/2"), QuantumParticle("B", spin="1/2")])
prod = MultiParticleState.product_state(hs, [[1, 0], [0, 1]])
bell = MultiParticleState.superposition(
    [MultiParticleState.basis_state(hs, (0, 0)), MultiParticleState.basis_state(hs, (1, 1))],
    [1.0, 1.0]
)
print("Product separable:", prod.is_product_state(), "| Bell separable:", bell.is_product_state())
```

### Example 5: Three-Particle System Construction & Interaction Graph
```python
from schrodinger_solver import MultiParticleSystem, QuantumParticle
from schrodinger.multiparticle import SpatialGridSpec, GaussianInteraction

g = SpatialGridSpec(-3.5, 3.5, 9)
sys3 = MultiParticleSystem()
for name, m in (("A", 1.0), ("B", 1.5), ("C", 2.0)):
    sys3.add_particle(QuantumParticle(name, mass=m, grid=g))
    sys3.add_harmonic_trap(name, omega=1.0)
sys3.add_interaction(GaussianInteraction(strength=0.4, width=1.0), "A", "B")
sys3.add_interaction(GaussianInteraction(strength=0.4, width=1.0), "B", "C")
print("Interaction graph:", sys3.build_interaction_graph().adjacency_summary())
print("3-particle ground energy:", sys3.solve(num_eigenvalues=1).ground_energy)
```

### Example 6: Multi-Particle Hamiltonian Construction & Energy Breakdown
```python
from schrodinger_solver import MultiParticleSystem, QuantumParticle
from schrodinger.multiparticle import SpatialGridSpec, SoftCoreInteraction, MultiParticleObservables

g = SpatialGridSpec(-4.5, 4.5, 26)
sys2 = MultiParticleSystem()
sys2.add_particle(QuantumParticle("e1", mass=1.0, grid=g))
sys2.add_particle(QuantumParticle("e2", mass=1.0, grid=g))
sys2.add_harmonic_trap("e1", 1.0); sys2.add_harmonic_trap("e2", 1.0)
sys2.add_interaction(SoftCoreInteraction(coupling=1.0, softening=0.6), "e1", "e2")
res = sys2.solve(num_eigenvalues=1)
for k, v in MultiParticleObservables.energy_breakdown(res.hamiltonian, res.ground_state()).items():
    print(f"{k:20s}: {v.value:.6f} (std={v.std:.2e})")
```

### Example 7: Single-Particle Operator Embedding & Commutators
```python
import numpy as np
from schrodinger_solver import QuantumParticle
from schrodinger.multiparticle import MultiParticleHilbertSpace, MultiParticleOperator

hs = MultiParticleHilbertSpace([QuantumParticle("A", spin="1/2"), QuantumParticle("B", spin="1/2")])
sz = np.array([[0.5, 0.0], [0.0, -0.5]])
op_a = MultiParticleOperator.embed_single_particle(hs, "A", sz, name="Sz_A")
op_b = MultiParticleOperator.embed_single_particle(hs, "B", sz, name="Sz_B")
print("max |[Sz_A, Sz_B]|:", np.max(np.abs(op_a.commutator(op_b).to_dense())))
```

### Example 8: Reduced Density Matrix & Entanglement Entropy
```python
from schrodinger_solver import QuantumParticle
from schrodinger.multiparticle import MultiParticleHilbertSpace, MultiParticleState, MultiParticleDensityMatrix

hs = MultiParticleHilbertSpace([QuantumParticle("A", spin="1/2"), QuantumParticle("B", spin="1/2")])
bell = MultiParticleState.superposition(
    [MultiParticleState.basis_state(hs, (0, 0)), MultiParticleState.basis_state(hs, (1, 1))],
    [1.0, 1.0]
)
rdm_a = MultiParticleDensityMatrix.single_particle_rdm(bell, "A")
print(f"Tr={rdm_a.trace:.6f}, Purity={rdm_a.purity:.6f}, S={rdm_a.von_neumann_entropy_bits:.4f} bits")
```

### Example 9: Symmetric & Antisymmetric Two-Particle States
```python
import numpy as np
from schrodinger_solver import QuantumParticle
from schrodinger.multiparticle import MultiParticleHilbertSpace, ParticleExchangeEngine

hs = MultiParticleHilbertSpace([QuantumParticle("p1", spin="1/2"), QuantumParticle("p2", spin="1/2")])
a, b = np.array([1.0, 0.0]), np.array([0.6, 0.8])
psi_s = ParticleExchangeEngine.two_particle_symmetrized(hs, a, b, symmetric=True)
psi_a = ParticleExchangeEngine.two_particle_symmetrized(hs, a, b, symmetric=False)
print("Symmetric :", ParticleExchangeEngine.classify_exchange_symmetry(psi_s).symmetry_type.value)
print("Antisymm. :", ParticleExchangeEngine.classify_exchange_symmetry(psi_a).symmetry_type.value)
```

### Example 10: Sparse & Matrix-Free Multi-Particle Hamiltonian Solve
```python
from schrodinger_solver import MultiParticleSystem, QuantumParticle
from schrodinger.multiparticle import SpatialGridSpec, HarmonicInteraction, MultiParticleSolverConfig

g = SpatialGridSpec(-4.5, 4.5, 22)
sys2 = MultiParticleSystem()
sys2.add_particle(QuantumParticle("p1", mass=1.0, grid=g))
sys2.add_particle(QuantumParticle("p2", mass=1.0, grid=g))
sys2.add_harmonic_trap("p1", 1.0); sys2.add_harmonic_trap("p2", 1.0)
sys2.add_interaction(HarmonicInteraction(spring_constant=1.0), "p1", "p2")

res_sp = sys2.solve(config=MultiParticleSolverConfig(num_eigenvalues=3, solver_mode="sparse_eigsh"))
res_mf = sys2.solve(config=MultiParticleSolverConfig(num_eigenvalues=3, solver_mode="matrix_free_eigsh"))
print("Sparse eigsh     :", res_sp.eigenvalues(), "nnz:", res_sp.hamiltonian.to_sparse().nnz)
print("Matrix-free eigsh:", res_mf.eigenvalues())
```
