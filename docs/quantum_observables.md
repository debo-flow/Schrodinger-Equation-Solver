# Quantum Observables & Uncertainty Engine

This document specifies discrete quantum observable operators and uncertainty analysis in `schrodinger/observables/`.

## 1. Position & Momentum Operators
* **Position (`PositionOperator`):** Diagonal matrices $X = \operatorname{diag}(x_i)$ and $X^2 = \operatorname{diag}(x_i^2)$.
* **Momentum (`MomentumOperator`):** Constructed from `FiniteDifferenceEngine` first and second derivatives:
  $$ \hat{p} = -i\hbar \frac{d}{dx}, \qquad \hat{p}^2 = -\hbar^2 \frac{d^2}{dx^2} $$
  Supporting 2nd-order and 4th-order finite-difference stencils.

## 2. Expectation Values & Heisenberg Uncertainty
* **`ObservableEngine`:** Evaluates expectation values $\langle \hat{A} \rangle = \int \psi^*(x) (\hat{A}\psi)(x) \, dx$ using continuous quadrature and verifies that Hermitian observables produce real expectation values within numerical tolerance.
* **`UncertaintyAnalyzer`:** Computes standard deviations $\Delta A = \sqrt{\langle \hat{A}^2 \rangle - \langle \hat{A} \rangle^2}$ and verifies the Heisenberg uncertainty principle:
  $$ \Delta x \, \Delta p \ge \frac{\hbar}{2} $$
  with equality ($\Delta x \, \Delta p = \frac{\hbar}{2}$) attained by minimum-uncertainty Gaussian wavepackets and Harmonic Oscillator ground/coherent states.
