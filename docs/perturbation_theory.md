# Quantum Perturbation Theory & Approximation Engine

This document defines the mathematical conventions, approximation methods, convergence limitations, coupled-system integration, and usage examples for `schrodinger.perturbation` (`v0.17.0`).

## 1. Perturbative Hamiltonian Framework
A quantum system with a weak interaction is decomposed as:

$$ \hat{H} = \hat{H}_0 + \lambda \hat{H}' $$

where $\hat{H}_0$ is the unperturbed Hermitian Hamiltonian with known eigenpairs $\{E_n^{(0)}, |n^{(0)}\rangle\}$, $\hat{H}'$ is a Hermitian perturbation operator, and $\lambda \in \mathbb{R}$ controls the perturbation strength. All outputs explicitly distinguish **perturbative/variational approximations** from **independent exact numerical eigenvalues** of $\hat{H}_0 + \lambda \hat{H}'$.

## 2. Non-Degenerate Perturbation Theory
Let $W_{mn} = \langle m^{(0)} | \hat{H}' | n^{(0)} \rangle$ be the perturbation matrix elements in the unperturbed eigenbasis.

* **First-Order Energy Correction:**
  $$ E_n^{(1)} = W_{nn} = \langle n^{(0)} | \hat{H}' | n^{(0)} \rangle $$
* **Second-Order Energy Correction:**
  $$ E_n^{(2)} = \sum_{m \neq n} \frac{|W_{mn}|^2}{E_n^{(0)} - E_m^{(0)}} $$
* **Total Approximate Energy:**
  $$ E_n \approx E_n^{(0)} + \lambda E_n^{(1)} + \lambda^2 E_n^{(2)} $$
* **First-Order Wavefunction Correction:**
  $$ |n^{(1)}\rangle = \sum_{m \neq n} \frac{W_{mn}}{E_n^{(0)} - E_m^{(0)}} |m^{(0)}\rangle, \qquad |\psi_n^{\text{corr}}\rangle = \frac{|n^{(0)}\rangle + \lambda |n^{(1)}\rangle}{\left\| |n^{(0)}\rangle + \lambda |n^{(1)}\rangle \right\|_{L^2}} $$
* **Validity & Small Denominators:** Non-degenerate perturbation theory requires $\vert{}\lambda W_{mn}\vert{} \ll \vert{}E_n^{(0)} - E_m^{(0)}\vert{}$ for all $m \neq n$. The engine flags small denominators ($\vert{}E_n^{(0)} - E_m^{(0)}\vert{} < \epsilon_{\text{den}}$) and large mixing ratios ($\max_{m \neq n} \vert{}\lambda W_{mn} / (E_n^{(0)} - E_m^{(0)})\vert{} \ge 0.25$).

## 3. Degenerate Perturbation Theory
When a set of $d$ unperturbed states $\{|a\rangle\}_{a=1}^d$ shares an energy level $E_D^{(0)}$ within tolerance $\epsilon_{\text{deg}}$, the perturbation is projected onto the $d$-dimensional subspace:

$$ W^{(D)}_{ab} = \langle a | \hat{H}' | b \rangle, \qquad W^{(D)} = \left(W^{(D)}\right)^\dagger $$

Diagonalizing $\lambda W^{(D)} U = U \operatorname{diag}(\Delta E_1, \dots, \Delta E_d)$ yields the first-order energy splittings $E_{D,k} \approx E_D^{(0)} + \Delta E_k$ and the lifted ("good") eigenstates $|\tilde{\psi}_k\rangle = \sum_{a=1}^d U_{ak} |a\rangle$. This seamlessly handles real symmetric and complex Hermitian perturbations as well as degenerate coupled quantum channels.

## 4. Variational & Rayleigh–Ritz Methods

### A. Parameterized Variational Method (`VariationalSolver`)
For any Hermitian Hamiltonian bounded below with ground-state energy $E_0$ and normalizable trial state $|\psi(\boldsymbol{\theta})\rangle$:

$$ E[\psi(\boldsymbol{\theta})] = \frac{\langle \psi(\boldsymbol{\theta}) | \hat{H} | \psi(\boldsymbol{\theta}) \rangle}{\langle \psi(\boldsymbol{\theta}) | \psi(\boldsymbol{\theta}) \rangle} \ge E_0 $$

Optimal parameters $\boldsymbol{\theta}^*$ are obtained using SciPy numerical optimizers (`Nelder-Mead`, `BFGS`, `L-BFGS-B`, `Powell`, etc.).

### B. Rayleigh–Ritz Basis Expansion (`RayleighRitzSolver`)
Expanding $|\psi\rangle = \sum_{i=1}^K c_i |\phi_i\rangle$ in an orthogonal or non-orthogonal linearly independent basis converts the Schrödinger equation into the generalized Hermitian eigenvalue problem:

$$ H \mathbf{c} = E S \mathbf{c}, \qquad H_{ij} = \langle \phi_i | \hat{H} | \phi_j \rangle, \qquad S_{ij} = \langle \phi_i | \phi_j \rangle $$

Linear independence is verified via the minimum eigenvalue of the overlap matrix $S$ ($\lambda_{\min}(S) > \epsilon_{\text{ind}}$). By the Hylleraas–Undheim–MacDonald theorem, increasing the basis size monotonically lowers (or preserves) approximate eigenvalues toward the exact spectrum from above.

## 5. Benchmark Models & Convergence Limitations
Let $\ell = \sqrt{\hbar / (m\omega)}$ for the 1D Harmonic Oscillator ($E_n^{(0)} = \hbar\omega(n + \frac{1}{2})$):
1. **Linear ($H' = \alpha x$):** $E_n^{(1)} = 0$, $E_n^{(2)} = -\frac{\alpha^2}{2m\omega^2}$ (exact to 2nd order).
2. **Quadratic ($H' = \gamma x^2$):** $E_n^{(1)} = \gamma \ell^2 (n + \frac{1}{2})$, $E_n^{(2)} = -\frac{\gamma^2 \ell^4}{2\hbar\omega}(n + \frac{1}{2})$ (converges for $|2\gamma| < m\omega^2$).
3. **Quartic Anharmonic ($H' = \beta x^4$):**
   $$ E_n^{(1)} = \frac{3\beta\ell^4}{4}(2n^2 + 2n + 1), \qquad E_n^{(2)} = -\frac{\beta^2 \ell^8}{8\hbar\omega}(34n^3 + 51n^2 + 59n + 21) $$
   *Convergence Warning:* The quartic perturbation series is **asymptotic (zero radius of convergence)** because $\beta < 0$ makes the potential unbounded below. For small $\beta > 0$ and low $n$, 1st/2nd order are highly accurate, but accuracy degrades rapidly for large $\beta$ or high $n$.
4. **Cubic ($H' = \kappa x^3$):** $E_n^{(1)} = 0$, $E_n^{(2)} = -\frac{\kappa^2 \ell^6}{8\hbar\omega}(30n^2 + 30n + 11)$. Because $V_0 + \kappa x^3 \to -\infty$ on one side, the global potential is unbounded below; states are strictly metastable resonances that only approximate bound levels inside a finite confining grid when $|\kappa|$ is small.

## 6. Practical Usage Example
```python
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.potentials.models import HarmonicOscillator
from schrodinger.perturbation import (
    MonomialPotential,
    PerturbationOperator,
    PerturbationSystem,
    ApproximationValidationEngine
)

grid = SpatialGrid(x_min=-8.0, x_max=8.0, points=300)
h0_pot = HarmonicOscillator(mass=1.0, omega=1.0)
h_prime = PerturbationOperator(MonomialPotential(power=4, coeff=1.0))

system = PerturbationSystem.from_single_channel(
    grid=grid,
    unperturbed_potential=h0_pot,
    perturbation=h_prime,
    lambda_strength=0.05,
    num_unperturbed_states=12
)

nd_results = system.solve_non_degenerate(target_states=[0, 1, 2], order=2)
validator = ApproximationValidationEngine()
report = validator.validate_perturbation_system(system, target_states=[0, 1, 2], order=2)
print(report.to_json())
```
