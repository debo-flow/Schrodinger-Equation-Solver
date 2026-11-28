# Analytical Solutions & Numerical Verification Engine

To guarantee scientific reliability, numerical solutions produced by the discretized Schrödinger Equation Solver must be rigorously benchmarked against closed-form analytical solutions.

## 1. Exact Analytical Benchmark Systems

### A. Infinite Square Well (Particle in a Box)
For a particle of mass $m$ confined to $x \in [x_{\min}, x_{\min} + L]$ with Dirichlet boundaries $\psi(x_{\min}) = \psi(x_{\min} + L) = 0$:
* **Energy Eigenvalues ($n = 1, 2, 3, \dots$):**
  $$E_n = \frac{n^2 \pi^2 \hbar^2}{2 m L^2}$$
* **Normalized Eigenfunctions:**
  $$\psi_n(x) = \sqrt{\frac{2}{L}} \sin\left(\frac{n\pi (x - x_{\min})}{L}\right), \quad x \in [x_{\min}, x_{\min} + L]$$
  and $\psi_n(x) = 0$ outside the well.

### B. Quantum Harmonic Oscillator (QHO)
For $V(x) = \frac{1}{2} m \omega^2 (x - x_c)^2$:
* **Energy Eigenvalues ($n = 0, 1, 2, \dots$):**
  $$E_n = \hbar \omega \left(n + \frac{1}{2}\right)$$
* **Normalized Eigenfunctions:**
  Let $\alpha = \sqrt{\frac{m\omega}{\hbar}}$ and $\xi = \alpha (x - x_c)$. Then:
  $$\psi_n(x) = \left(\frac{m\omega}{\pi\hbar}\right)^{1/4} \frac{1}{\sqrt{2^n n!}} H_n(\xi) e^{-\xi^2 / 2}$$
  where $H_n(\xi)$ is the physicist's Hermite polynomial of degree $n$. Normalization constants are evaluated in log-space via $\ln \Gamma(n+1)$ to prevent factorial overflow for high excited states.

### C. Free Particle (Plane Waves)
For $V(x) = 0$ on $x \in (-\infty, \infty)$:
* **Continuous Energy Spectrum:**
  $$E(k) = \frac{\hbar^2 k^2}{2m}, \quad p = \hbar k, \quad k \in \mathbb{R}$$
* **Momentum Eigenstates:**
  $$\psi_k(x) = A e^{i k x}$$
  where $A = \frac{1}{\sqrt{2\pi}}$ for Dirac-delta normalization ($\langle k \vert{} k' \rangle = \delta(k - k')$) or $A = \frac{1}{\sqrt{L}}$ for periodic box normalization on a finite domain of length $L$.
* **Finite-Domain Limitations:** Plane waves are not square-integrable over $(-\infty, \infty)$. Any finite numerical grid imposes artificial boundary conditions (Dirichlet forces standing waves identical to an Infinite Square Well; Periodic quantizes $k_n = \frac{2\pi n}{L}$).

## 2. Phase-Independent Wavefunction Comparison
Because the time-independent Schrödinger equation is linear and homogeneous, if $\psi(x)$ is an eigenfunction, $e^{i\theta}\psi(x)$ is an equally valid physical eigenfunction for any real global phase $\theta$.

Before computing pointwise or $L^2$ errors, the numerical wavefunction $\psi_{\text{num}}$ is aligned to the analytical reference $\psi_{\text{ana}}$ using the optimal phase rotation:
$$e^{i\theta^*} = \frac{\langle \psi_{\text{num}} \vert{} \psi_{\text{ana}} \rangle}{\vert{}\langle \psi_{\text{num}} \vert{} \psi_{\text{ana}} \rangle\vert{}}, \quad \psi_{\text{aligned}}(x) = e^{i\theta^*} \psi_{\text{num}}(x)$$
This removes arbitrary sign flips ($\pm 1$) and complex global phases without altering physical observables or probability densities.

## 3. Numerical Error Metrics
* **Absolute Error:** $e_{\text{abs}} = \vert{}y_{\text{num}} - y_{\text{ana}}\vert{}$
* **Safe Relative Error:** Evaluated as $\vert{}y_{\text{num}} - y_{\text{ana}}\vert{} / \vert{}y_{\text{ana}}\vert{}$ only when $\vert{}y_{\text{ana}}\vert{} \ge \epsilon_{\text{zero}}$ (default $10^{-12}$), preventing unstable division near zero crossings or zero reference values.
* **RMSE:** $\sqrt{\frac{1}{N}\sum_{i=1}^N \vert{}y_{\text{num}, i} - y_{\text{ana}, i}\vert{}^2}$
* **$L^2$ Wavefunction Error:** $\Vert{}\psi_{\text{aligned}} - \psi_{\text{ana}}\Vert{}_{L^2} = \sqrt{\int \vert{}\psi_{\text{aligned}}(x) - \psi_{\text{ana}}(x)\vert{}^2 dx}$
* **State Fidelity:** $F = \vert{}\langle \psi_{\text{num}} \vert{} \psi_{\text{ana}} \rangle\vert{}^2 \in [0, 1]$

## 4. Grid Convergence Analysis
For a $p$-th order finite difference scheme, discretization error scales asymptotically as:
$$\mathcal{E}(\Delta x) \approx C (\Delta x)^p$$
Taking logarithms yields $\ln \mathcal{E}(\Delta x) \approx p \ln \Delta x + \ln C$. By solving the system across successively refined grids ($\Delta x_1 > \Delta x_2 > \dots > \Delta x_k$), the empirical convergence order $p$ is estimated via linear regression. For standard second-order central differences, $p \approx 2.0$.

## 5. Limitations of Analytical Comparisons
1. **Domain Truncation:** Unbounded potentials (e.g., Harmonic Oscillator) must be truncated to a finite computational box $[x_{\min}, x_{\max}]$. If the box is too narrow for high-$n$ states, boundary reflection errors dominate over discretization errors and degrade convergence order.
2. **Higher Excited States:** Higher quantum numbers oscillate faster (shorter de Broglie wavelength), requiring finer spatial resolution ($\Delta x \ll \lambda$) to preserve accuracy.
3. **Round-off Floor:** At extremely small $\Delta x$, floating-point cancellation in $1/\Delta x^2$ eventually limits further error reduction.
