# Advanced Quantum Potential Systems & Analysis

This document specifies the mathematical definitions, physical interpretations, parameter constraints, analytical properties, and numerical limitations of the expanded potential library in `v0.12.0`.

## 1. Potential Models

### A. Morse Potential (`morse.py`)
Models anharmonic vibrational bond stretching in diatomic molecules and permits molecular dissociation at finite energy $D_e$.
* **Expression:**
  $$ V(x) = D_e \left(1 - e^{-a(x - x_e)}\right)^2 $$
* **Parameters:**
  * $D_e > 0$: Dissociation well depth (energy units).
  * $a > 0$: Inverse range parameter controlling well width (inverse length units).
  * $x_e \in \mathbb{R}$: Equilibrium bond distance (length units, default `0.0`).
* **Exact Analytical Bound States:**
  Let $\lambda = \frac{\sqrt{2 m D_e}}{a \hbar}$. A finite number of discrete bound states exist for integers $0 \le n < \lambda - \frac{1}{2}$:
  $$ E_n = D_e - \frac{\hbar^2 a^2}{2m} \left(\lambda - n - \frac{1}{2}\right)^2 $$
  with normalized eigenfunctions $\psi_n(x) = N_n z^{s/2} e^{-z/2} L_n^{(s)}(z)$, where $z = 2\lambda e^{-a(x - x_e)}$, $s = 2\lambda - 2n - 1$, and $L_n^{(s)}$ is the generalized Laguerre polynomial.
* **Numerical Limitations:** For $x \ll x_e$, $e^{-a(x - x_e)}$ grows exponentially. Exponents are safely capped prior to squaring to avoid IEEE-754 `float64` overflow, and Dirichlet box truncation on the right ($x_{\max} \gg x_e$) introduces continuum-like box states above $E = D_e$.

### B. Pöschl–Teller Potential (`poschl_teller.py`)
A smooth, symmetric, reflectionless potential well solvable in closed form via hypergeometric / Gegenbauer polynomials.
* **Expression:**
  $$ V(x) = -V_0 \operatorname{sech}^2\big(\alpha (x - x_c)\big) = -\frac{V_0}{\cosh^2(\alpha (x - x_c))} $$
* **Parameters:**
  * $V_0 > 0$: Well depth (energy units).
  * $\alpha > 0$: Inverse width parameter (inverse length units).
  * $x_c \in \mathbb{R}$: Well center (length units, default `0.0`).
* **Exact Analytical Bound States:**
  Define $\lambda = \frac{1}{2} + \sqrt{\frac{1}{4} + \frac{2 m V_0}{\hbar^2 \alpha^2}}$. Bound states exist for integers $0 \le n < \lambda - 1$:
  $$ E_n = -\frac{\hbar^2 \alpha^2}{2m} (\lambda - 1 - n)^2 $$
  with $\psi_n(x) = N_n \operatorname{sech}^\mu(\alpha(x - x_c)) C_n^{(\mu + 1/2)}(\tanh(\alpha(x - x_c)))$ where $\mu = \lambda - 1 - n$.
* **Numerical Limitations:** Shallow wells ($\lambda \le 2$) have only one bound state ($n = 0$); higher numerical eigenvalues represent artificial Dirichlet box states ($E > 0$).

### C. Quartic Anharmonic Oscillator (`anharmonic.py`)
Models nonlinear restoring forces in molecular vibrations and quantum field theory perturbation benchmarks.
* **Expression:**
  $$ V(x) = a (x - x_c)^2 + b (x - x_c)^4 $$
* **Parameters:**
  * $a \ge 0$: Quadratic stiffness coefficient (energy / length$^2$).
  * $b \ge 0$ (with $a + b > 0$): Quartic anharmonicity coefficient (energy / length$^4$).
  * $x_c \in \mathbb{R}$: Equilibrium center (length units, default `0.0`).
* **Analytical & Numerical Properties:** No closed-form elementary eigenvalues exist for $b > 0$; verification uses converged high-resolution numerical reference solutions. Rapid $x^4$ growth at large $|x|$ increases the spectral norm of $H$, requiring fine spatial resolution for high excited states.

### D. Periodic Potential (`periodic.py`)
Models crystalline solids and optical lattices leading to Bloch energy bands and band gaps.
* **Expression:**
  $$ V(x) = A \cos\left(\frac{2\pi (x - x_0)}{T}\right) + V_{\text{offset}} \quad \text{(or } \sin\text{)} $$
* **Parameters:**
  * $A \in \mathbb{R}$: Potential modulation amplitude (energy units).
  * $T > 0$: Spatial lattice period (length units).
  * $x_0 \in \mathbb{R}$: Spatial phase offset (length units, default `0.0`).
  * $V_{\text{offset}} \in \mathbb{R}$: Constant energy baseline (energy units, default `0.0`).
* **Numerical Limitations:** On a finite Dirichlet grid spanning $M$ periods, continuous Bloch bands discretize into $M$-state quasi-degenerate minibands separated by band gaps.

### E. Step Potential (`step.py`)
Models abrupt material interfaces, heterojunctions, and quantum scattering thresholds.
* **Expression:**
  $$ V(x) = \begin{cases} V_{\text{left}}, & x < x_0 \\ V_{\text{right}}, & x \ge x_0 \end{cases} $$
* **Parameters:** $x_0 \in \mathbb{R}$ (step position), $V_{\text{left}} \in \mathbb{R}$, $V_{\text{right}} \in \mathbb{R}$.
* **Numerical Limitations:** The jump discontinuity at $x = x_0$ reduces local finite-difference convergence order from $O(\Delta x^2)$ to $O(\Delta x)$ unless grid nodes align cleanly with the interface.

### F. Rectangular Barrier Potential (`barrier.py`)
Models quantum tunneling barriers and resonant transmission structures.
* **Expression:**
  $$ V(x) = \begin{cases} V_0, & x_c - \frac{L}{2} \le x \le x_c + \frac{L}{2} \\ V_{\text{outside}}, & \text{otherwise} \end{cases} $$
* **Parameters:** $V_0 > V_{\text{outside}}$ (barrier height), $L > 0$ (barrier width), $x_c \in \mathbb{R}$ (center), $V_{\text{outside}} \in \mathbb{R}$ (baseline, default `0.0`).
* **Numerical Limitations:** On a finite Dirichlet domain, states with $E < V_0$ exhibit exponential tunneling decay inside the barrier and split into symmetric/antisymmetric doublets when the barrier bisects a symmetric box.

### G. Regularized Coulomb-Like Potential (`coulomb_like.py`)
Models one-dimensional hydrogenic and quantum-wire electrostatic interactions without unphysical origin singularities.
* **Expression:**
  $$ V(x) = -\frac{k}{\sqrt{(x - x_c)^2 + a^2}} $$
* **Parameters:**
  * $k \neq 0$: Coupling strength ($k > 0$ attractive, $k < 0$ repulsive; energy $\times$ length units).
  * $a > 0$: Soft-core regularization length (length units).
  * $x_c \in \mathbb{R}$: Charge center (length units, default `0.0`).
* **Singularity Treatment & Physical Limitations:**
  In 1D, the unregularized $-k/|x - x_c|$ potential has a non-integrable singularity at $x = x_c$ that causes pathological ground-state collapse ($E_0 \to -\infty$). Soft-core regularization bounds $V(x_c) = -k/a$ while preserving the long-range $-k/|x - x_c|$ Coulomb tail for $|x - x_c| \gg a$. High Rydberg-like excited states have large spatial extent and require wide spatial domains $[x_{\min}, x_{\max}]$ to avoid artificial boundary confinement.

## 2. Potential Composition & Analysis
* **Composition (`potential_composition.py`):** Supports algebraic addition (`V1 + V2`), subtraction (`V1 - V2`), scalar multiplication (`c * V1`), unary negation (`-V1`), spatial piecewise assembly (`PiecewisePotential`), and weighted linear combinations (`ParameterizedPotentialCombination`), enforcing strict unit-system consistency across all operands.
* **Analysis (`potential_analysis.py`):** Evaluates global extrema, interior local extrema, parity symmetry (`even`, `odd`, `asymmetric`), finite value range, and numerical jump discontinuities.
