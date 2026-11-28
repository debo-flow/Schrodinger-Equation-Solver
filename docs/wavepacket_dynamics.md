# Quantum Wavepacket Dynamics & Initial State Generation Engine

This document specifies the mathematical definitions, Fourier transform conventions, coherent state properties, wavepacket spreading formulas, and numerical limitations implemented in `schrodinger.wavepackets` (`v0.15.0`).

## 1. Initial Quantum State Models

### A. Gaussian Wavepacket (`gaussian_wavepacket.py`)
A minimum-uncertainty localized wavepacket centered at $x_0$ with spatial standard deviation $\sigma > 0$ and central wavenumber $k_0$:

$$ \psi(x, 0) = A \exp\left[-\frac{(x - x_0)^2}{4\sigma^2}\right] \exp(i k_0 x), \qquad A = \left(2\pi \sigma^2\right)^{-1/4} $$

* **Exact Moments at $t = 0$:**
  * $\langle x \rangle = x_0$, $\quad \Delta x = \sigma$
  * $\langle p \rangle = \hbar k_0$, $\quad \Delta p = \frac{\hbar}{2\sigma}$
  * Heisenberg product: $\Delta x \, \Delta p = \frac{\hbar}{2}$
  * Free-particle mean energy: $\langle E \rangle = \frac{\hbar^2}{2m}\left(k_0^2 + \frac{1}{4\sigma^2}\right)$

### B. Plane-Wave State (`plane_wave.py`)
A delocalized momentum eigenstate with wavevector $k$ and momentum $p = \hbar k$:

$$ \psi_k(x) = \frac{1}{\sqrt{L}} e^{i k x}, \qquad x \in [x_{\min}, x_{\max}], \quad L = x_{\max} - x_{\min} $$

* Box normalization guarantees $\int_{x_{\min}}^{x_{\max}} |\psi_k(x)|^2 \, dx = 1$.
* Periodic boundary continuity $\psi_k(x_{\min}) = \psi_k(x_{\max})$ holds when $k = k_n = \frac{2\pi n}{L}$ ($n \in \mathbb{Z}$).
* Optional cosine-tapered (Tukey) windowing smoothly suppresses boundary discontinuities on Dirichlet grids.

### C. Quantum Superposition (`superposition.py`)
A coherent linear combination of basis eigenstates $\{\psi_n(x)\}$ with complex probability amplitudes $\{c_n\}$:

$$ \psi(x) = \frac{\sum_n c_n \psi_n(x)}{\left\|\sum_n c_n \psi_n\right\|_{L^2}} $$

* Normalized state occupation probabilities: $P_n = \frac{|c_n|^2}{\sum_m |c_m|^2}$.
* Expected energy for orthonormal eigenstates: $\langle E \rangle = \sum_n P_n E_n$.

### D. Harmonic Oscillator Coherent State (`coherent_state.py`)
For a quantum harmonic oscillator of mass $m$, angular frequency $\omega$, and center $x_c$, define the oscillator length $\xi_0 = \sqrt{\frac{\hbar}{m\omega}}$. For any complex displacement $\alpha \in \mathbb{C}$, the coherent state $|\alpha\rangle$ is a displaced Gaussian ground state with:

$$ x_0 = x_c + \sqrt{2}\,\xi_0 \operatorname{Re}(\alpha), \qquad p_0 = \sqrt{2}\,\frac{\hbar}{\xi_0}\operatorname{Im}(\alpha) $$

* **Exact Analytical Properties:**
  * $\langle x \rangle = x_0$, $\quad \langle p \rangle = p_0$
  * $\Delta x = \frac{\xi_0}{\sqrt{2}} = \sqrt{\frac{\hbar}{2m\omega}}$, $\quad \Delta p = \frac{\hbar}{\sqrt{2}\xi_0} = \sqrt{\frac{m\hbar\omega}{2}}$, $\quad \Delta x \, \Delta p = \frac{\hbar}{2}$
  * Mean excitation number: $\langle n \rangle = |\alpha|^2$, $\quad \langle E \rangle = \hbar\omega\left(|\alpha|^2 + \frac{1}{2}\right)$
  * Fock-state Poisson distribution: $P(n) = e^{-|\alpha|^2}\frac{|\alpha|^{2n}}{n!}$

## 2. Fourier Transform & Momentum-Space Convention (`momentum_space.py`)
We use the symmetric unitary continuous Fourier convention in wavenumber $k$ and momentum $p = \hbar k$:

$$ \tilde{\psi}(k) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{\infty} \psi(x) e^{-i k x} \, dx, \qquad \tilde{\phi}(p) = \frac{1}{\sqrt{\hbar}} \tilde{\psi}(p/\hbar) = \frac{1}{\sqrt{2\pi\hbar}} \int_{-\infty}^{\infty} \psi(x) e^{-i p x / \hbar} \, dx $$

On a uniform grid $x_j = x_{\min} + j \Delta x$ ($j = 0, \dots, N-1$) with spacing $\Delta x$ and wavenumber step $\Delta k = \frac{2\pi}{N \Delta x}$ ($\Delta p = \hbar \Delta k$):

$$ \tilde{\psi}(k_m) = \frac{\Delta x}{\sqrt{2\pi}} e^{-i k_m x_{\min}} \sum_{j=0}^{N-1} \psi(x_j) e^{-2\pi i m j / N} $$

* **Parseval Normalization:** $\sum_m |\tilde{\psi}(k_m)|^2 \Delta k = \sum_m |\tilde{\phi}(p_m)|^2 \Delta p = \sum_j |\psi(x_j)|^2 \Delta x \approx 1$.
* **Momentum Moments:** $\langle p \rangle = \int p |\tilde{\phi}(p)|^2 \, dp$ and $\Delta p = \sqrt{\langle p^2 \rangle - \langle p \rangle^2}$.

## 3. Free-Particle Wavepacket Spreading
Under $V(x) = 0$, a Gaussian wavepacket moves at group velocity $v_g = \frac{\hbar k_0}{m}$ while dispersing in spatial width:

$$ \sigma_x(t) = \sigma_0 \sqrt{1 + \left(\frac{\hbar t}{2 m \sigma_0^2}\right)^2} $$

At large times ($t \gg 2m\sigma_0^2/\hbar$), the spreading rate approaches the asymptotic velocity $\frac{d\sigma_x}{dt} \to \frac{\hbar}{2m\sigma_0} = \frac{\Delta p}{m}$.

## 4. Numerical Limitations
1. **Domain Truncation:** If $x_0 \pm 4\sigma$ extends outside $[x_{\min}, x_{\max}]$, boundary clipping distorts the Gaussian tails and violates $\Delta x \, \Delta p = \hbar/2$.
2. **Nyquist Bandwidth:** Discrete grids represent wavenumbers in $[-\pi/\Delta x, \pi/\Delta x)$. Wavepackets with $|k_0| + 3/\sigma > \pi/\Delta x$ suffer Fourier aliasing.
3. **Finite-Box Reflections:** During long-time propagation, dispersing wavepackets eventually reach $[x_{\min}, x_{\max}]$ and reflect (Dirichlet) or wrap around (periodic FFT).
