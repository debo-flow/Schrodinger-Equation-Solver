# Quantum Spin & Angular Momentum Engine

This guide documents the mathematical conventions, operator representations, ladder algebra, directional spin measurement theory, Clebsch–Gordan coupling, spin Hamiltonian framework, and runnable examples of `schrodinger.spin` (introduced in `v1.6.0`).

## 1. Quantum Spin & Mathematical Conventions
A spin-$s$ quantum system ($s \in \{0, \tfrac{1}{2}, 1, \tfrac{3}{2}, 2, \dots\}$) spans a finite-dimensional complex Hilbert space $\mathcal{H}_s$ of dimension $\dim(\mathcal{H}_s) = 2s + 1$.

* **Standard $J_z$-Eigenbasis Ordering:** Basis index $k \in \{0, 1, \dots, 2j\}$ corresponds to descending magnetic quantum number $m = j - k \in \{+j, j-1, \dots, -j\}$.
* **Spin-1/2 Basis & Pauli Matrices:**
  $$\vert{}\uparrow\rangle = \left\vert{}\tfrac{1}{2}, +\tfrac{1}{2}\right\rangle = \begin{pmatrix} 1 \\ 0 \end{pmatrix}, \qquad \vert{}\downarrow\rangle = \left\vert{}\tfrac{1}{2}, -\tfrac{1}{2}\right\rangle = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$$
  $$\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \quad \sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}, \quad \sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}, \qquad \mathbf{S} = \frac{\hbar}{2}\boldsymbol{\sigma}$$
* **Condon–Shortley Phase Convention:** Ladder operators $J_\pm = J_x \pm i J_y$ have real non-negative matrix elements:
  $$J_\pm \vert{}j, m\rangle = \hbar\sqrt{j(j+1) - m(m \pm 1)}\, \vert{}j, m \pm 1\rangle, \qquad J_x = \frac{J_+ + J_-}{2}, \quad J_y = \frac{J_+ - J_-}{2i}$$
  This matches the spherical harmonics $Y_l^m(\theta, \phi)$ implemented in `schrodinger.radial` (Milestone 30), which `OrbitalAngularMomentumOperators` reuses directly without duplication.

## 2. Fundamental Angular Momentum Algebra
All spin ($S$), orbital ($L$), and combined ($J = L + S$) operator suites satisfy and are validated against the $\mathfrak{su}(2)$ commutation relations:

$$[J_x, J_y] = i\hbar J_z, \qquad [J_y, J_z] = i\hbar J_x, \qquad [J_z, J_x] = i\hbar J_y, \qquad [J^2, J_\alpha] = 0$$
$$J^2 \vert{}j, m\rangle = \hbar^2 j(j+1)\vert{}j, m\rangle, \qquad J_z \vert{}j, m\rangle = \hbar m \vert{}j, m\rangle$$

## 3. Quantum State Analysis & Spin Measurement Theory
For any normalized state $\vert{}\psi\rangle$ and Hermitian observable $A$:
* **Expectation Value & Variance:** $\langle A\rangle = \langle\psi\vert{}A\vert{}\psi\rangle$, $\Delta A^2 = \Vert{}(A - \langle A\rangle I)\vert{}\psi\rangle\Vert{}^2 = \langle A^2\rangle - \langle A\rangle^2 \ge 0$.
* **Directional Spin Measurement:** Measuring spin along unit vector $\hat{\mathbf{n}} = (n_x, n_y, n_z)$ corresponds to the Hermitian operator $S_{\hat{\mathbf{n}}} = n_x S_x + n_y S_y + n_z S_z$. `SpinMeasurementSimulator.measure(...)` calculates exact Born probabilities $P(\lambda_k) = \Vert{} \Pi_k \vert{}\psi\rangle \Vert{}^2$ (summing properly over degenerate eigenspaces). Optional Monte Carlo shot sampling is kept strictly separate in `sample_measurements(..., seed=...)`.

## 4. Combined Angular Momentum & Clebsch–Gordan Coupling
In the tensor-product space $\mathcal{H}_{\text{total}} = \mathcal{H}_l \otimes \mathcal{H}_s$ of dimension $(2l+1)(2s+1)$, the total angular momentum operators are:

$$\mathbf{J} = \mathbf{L} \otimes I_s + I_l \otimes \mathbf{S}, \qquad J^2 = J_x^2 + J_y^2 + J_z^2$$

Uncoupled product states $\vert{}l, m\rangle \otimes \vert{}s, m_s\rangle$ and coupled eigenstates $\vert{}j, m_j\rangle$ are **distinct bases** connected by the orthogonal Clebsch–Gordan matrix $C$ (computed exactly via SymPy `CG` under Condon–Shortley phase):

$$\vert{}j, m_j\rangle = \sum_{m, m_s} \langle l, m; s, m_s \vert{} j, m_j \rangle\, \vert{}l, m\rangle \otimes \vert{}s, m_s\rangle$$

subject to the selection rules $m_j = m + m_s$ and $\vert{}l - s\vert{} \le j \le l + s$.

## 5. Runnable Examples

### Example 1: Spin-1/2 System & Pauli Algebra
```python
from schrodinger_solver import QuantumSpinEngine

ops = QuantumSpinEngine.spin_system("1/2")
up = QuantumSpinEngine.states.spin_up()
alg = QuantumSpinEngine.algebra.validate_algebra(ops.S_x, ops.S_y, ops.S_z, ops.S_squared)
print("Spin-1/2 SU(2) algebra valid:", alg.passed)
print("<S_z> in |up>:", QuantumSpinEngine.analyzer.expectation_value(up, ops.S_z))
```

### Example 2: Spin-1 System & Ladder Operators
```python
from schrodinger_solver import QuantumSpinEngine

s1 = QuantumSpinEngine.spin_system(1)
st_zero = s1.basis_state(0)
raised = s1.S_plus.apply(st_zero)
print("S_z eigenvalues:", s1.S_z.eigensystem()[0].real)
print("S_+ |1, 0> amplitudes:", raised.vector.real)
```

### Example 3: Orbital Angular Momentum ($l = 1$)
```python
from schrodinger_solver import QuantumSpinEngine

orb1 = QuantumSpinEngine.orbital_system(l=1)
st_m1 = orb1.basis_state(1)
is_eig, lam, res = QuantumSpinEngine.analyzer.verify_eigenstate(st_m1, orb1.L_squared)
print(f"L^2 eigenstate={is_eig}, eigenvalue={lam.real:.4f}, residual={res:.2e}")
```

### Example 4: Spin Measurement Along an Arbitrary Direction
```python
import math
from schrodinger_solver import QuantumSpinEngine

psi = QuantumSpinEngine.states.from_bloch_angles(theta=math.pi / 3, phi=math.pi / 4)
meas = QuantumSpinEngine.measure_spin(psi, direction=(1.0, 1.0, 1.0))
print("Direction:", meas.direction, "| Expected <S_n>:", round(meas.expected_value, 6))
for o in meas.outcomes:
    print(f"  Outcome {o.eigenvalue:+.3f}: P = {o.probability:.6f}")
```

### Example 5: Combined Orbital ($l=1$) and Spin ($s=1/2$) System
```python
from schrodinger_solver import QuantumSpinEngine

comb = QuantumSpinEngine.combined_system(l=1, s="1/2")
unc = comb.uncoupled_state(m1=0, m2="1/2")
cpl = comb.to_coupled_basis(unc)
print("Allowed total j:", [str(j) for j in comb.allowed_j])
print("Coupled probabilities of |1,0>(x)|1/2,+1/2>:", cpl.basis_probabilities())
```

## 6. Scope & Known Limitations (`v1.6.0`)
1. **General Hamiltonian Foundation:** `SpinHamiltonian` provides validated Hermitian matrix/operator construction and solving; dedicated Zeeman splitting sweeps and spin-orbit fine-structure solvers are deferred to subsequent milestones.
2. **Dense vs. Sparse Thresholds:** Exact Clebsch–Gordan transformation matrices $C$ are dense $(2j_1+1)(2j_2+1)$ arrays, intended for practical atomic/spin multiplets rather than astronomically large $j_1, j_2$.
3. **CPU-Only Execution:** All spin operators, SymPy CG evaluations, and sparse/dense solvers execute on CPU using NumPy, SciPy, and SymPy.
