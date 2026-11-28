# Mathematical Foundation of the 1D Schrödinger Equation Solver

This document establishes the physical postulates, differential equations, unit conventions, and core architectural interfaces underlying the solver (`v0.1.0`–`v0.20.0`).

## 1. Time-Independent Schrödinger Equation (TISE)
For a single non-relativistic spinless particle of mass $m$ moving in a one-dimensional static potential $V(x)$, stationary quantum states $\psi(x)$ with definite energy $E$ satisfy the eigenvalue equation:

$$\hat{H}\psi(x) = E\psi(x)$$

where the Hamiltonian operator $\hat{H} = \hat{T} + \hat{V}$ is given in position representation by:

$$-\frac{\hbar^2}{2m}\frac{d^2\psi(x)}{dx^2} + V(x)\psi(x) = E\psi(x)$$

## 2. Hilbert Space & Physical Requirements
Physical bound states belong to the square-integrable Hilbert space $L^2(\mathbb{R})$ and must satisfy:
1. **Normalizability:** $\int_{-\infty}^{\infty} \vert{}\psi(x)\vert{}^2 \, dx = 1$.
2. **Continuity:** $\psi(x)$ is continuous everywhere, and $\psi'(x)$ is continuous wherever $V(x)$ is finite.
3. **Hermiticity:** For real potentials $V(x) \in \mathbb{R}$, $\hat{H} = \hat{H}^\dagger$, guaranteeing real energy eigenvalues $E_n \in \mathbb{R}$ and orthogonal eigenstates $\langle \psi_m \vert{} \psi_n \rangle = \delta_{mn}$ for $E_m \neq E_n$.

## 3. Unit Conventions
All core modules support an explicit `unit_system` parameter:
* **`dimensionless` (default):** Natural/atomic-style units with $\hbar = 1$, $m = 1$, $k_B = 1$.
* **`si`:** International System of Units ($\hbar = 1.054571817 \times 10^{-34}\,\mathrm{J\cdot s}$, $k_B = 1.380649 \times 10^{-23}\,\mathrm{J/K}$, position in meters, energy in Joules).

Mixing unit systems across potentials, operators, and Hamiltonians is rejected at construction time by `OperatorValidator`.
