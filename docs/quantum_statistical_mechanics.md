# Quantum Statistical Mechanics & Thermal State Engine

This document specifies the unit conventions, ensemble definitions, overflow-safe numerical algorithms, analytical benchmarks, and scope boundaries of `schrodinger.statistical` (`v0.19.0`).

## 1. Unit Conventions & Inverse Temperature
The inverse temperature is defined as:

$$ \beta = \frac{1}{k_B T} $$

| Unit System | Boltzmann Constant $k_B$ | Reduced Planck Constant $\hbar$ | Energy Units | Temperature Units | Entropy Units |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`dimensionless`** | $1.0$ | $1.0$ | Dimensionless | Dimensionless | Dimensionless ($k_B = 1$) |
| **`si`** | $1.380649 \times 10^{-23}$ | $1.054571817 \times 10^{-34}$ | Joules ($\text{J}$) | Kelvin ($\text{K}$) | $\text{J}/\text{K}$ |

## 2. Canonical Ensemble & Overflow-Safe Numerics
For a Hermitian Hamiltonian $H$ with spectrum $\{E_n\}$ ($E_0 \le E_1 \le \dots \le E_{M-1}$):

$$ \rho(\beta) = \frac{e^{-\beta H}}{Z}, \qquad Z = \operatorname{Tr}(e^{-\beta H}) = \sum_{n=0}^{M-1} e^{-\beta E_n} $$

### Shifted Log-Sum-Exp Formulation
Direct evaluation of $e^{-\beta E_n}$ overflows for large $-\beta E_n$ or underflows for large $+\beta E_n$. Factoring out the ground-state energy $E_0$:

$$ \ln Z_{\text{shifted}}(\beta) = \ln \sum_{n=0}^{M-1} \exp\big(-\beta(E_n - E_0)\big), \qquad \ln Z(\beta) = -\beta E_0 + \ln Z_{\text{shifted}}(\beta) $$

Every exponent satisfies $-\beta(E_n - E_0) \le 0$, preventing overflow at all temperatures. Normalized Boltzmann occupation probabilities are computed in log-space:

$$ p_n(\beta) = \exp\big(-\beta(E_n - E_0) - \ln Z_{\text{shifted}}(\beta)\big), \qquad \sum_n p_n = 1 $$

### Thermodynamic Potentials & Fluctuation Identities
* **Internal Energy:**
  $$ U = \operatorname{Tr}(\rho H) = \sum_n p_n E_n = -\frac{\partial \ln Z}{\partial \beta} $$
* **Helmholtz Free Energy:**
  $$ F = -k_B T \ln Z = E_0 - k_B T \ln Z_{\text{shifted}}(\beta) $$
* **Thermal vs. Quantum Information Entropy:**
  $$ S_{\text{thermal}} = -k_B \operatorname{Tr}(\rho \ln \rho) = k_B \big[\ln Z_{\text{shifted}}(\beta) + \beta (U - E_0)\big] $$
  Thermodynamic entropy carries units of $k_B$ (natural logarithm), whereas Milestone 18's dimensionless von Neumann quantum information entropy uses configurable logarithm base $b$: $S_{\text{QIP}}^{(b)} = S_{\text{thermal}} / (k_B \ln b)$.
* **Heat Capacity & Energy Variance:**
  $$ C_V = \frac{\partial U}{\partial T} = \frac{\langle H^2 \rangle - \langle H \rangle^2}{k_B T^2} = k_B \beta^2 \sum_n p_n (E_n - U)^2 $$
* **Zero-Temperature Limit ($T \to 0^+$):** $\rho \to \frac{1}{g_0} \sum_{j=1}^{g_0} |0_j\rangle\langle 0_j|$ (uniform over the $g_0$-fold ground-state manifold), $U \to E_0$, $F \to E_0$, $S \to k_B \ln g_0$, and $C_V \to 0$.
* **High-Temperature Limit ($T \to \infty$ for finite dimension $d$):** $\rho \to I / d$, $U \to \frac{1}{d}\operatorname{Tr}(H)$, $S \to k_B \ln d$, and $C_V \to 0$.

## 3. Analytical Benchmark Systems
1. **1D Quantum Harmonic Oscillator ($E_n = \hbar\omega(n + 1/2)$):**
   * $Z = \dfrac{e^{-\beta\hbar\omega/2}}{1 - e^{-\beta\hbar\omega}}$
   * $U = \dfrac{\hbar\omega}{2}\coth\left(\dfrac{\beta\hbar\omega}{2}\right)$
   * $F = \dfrac{\hbar\omega}{2} + k_B T \ln(1 - e^{-\beta\hbar\omega})$
   * $S = k_B\left[\dfrac{\beta\hbar\omega}{e^{\beta\hbar\omega} - 1} - \ln(1 - e^{-\beta\hbar\omega})\right]$
   * $C_V = k_B\left(\dfrac{\beta\hbar\omega / 2}{\sinh(\beta\hbar\omega / 2)}\right)^2$
2. **Two-Level Quantum System ($H = \operatorname{diag}(E_0, E_1)$, $\Delta = E_1 - E_0$):**
   * $Z = e^{-\beta E_0}(1 + e^{-\beta \Delta})$
   * $U = E_0 + \dfrac{\Delta}{1 + e^{\beta\Delta}}$
   * $C_V = k_B \left(\dfrac{\beta\Delta / 2}{\cosh(\beta\Delta / 2)}\right)^2$ (Schottky anomaly peak at $\beta\Delta \approx 2.39936$).

## 4. Microcanonical & Grand Canonical Ensembles
* **Microcanonical Ensemble:** Selects all eigenstates within $[E_{\text{target}} - \Delta E / 2, \, E_{\text{target}} + \Delta E / 2]$. If $\Omega \ge 1$ states fall inside the window, $\rho_{\text{mc}} = \frac{1}{\Omega}\sum_{E_n \in \mathcal{W}} |n\rangle\langle n|$ with Boltzmann entropy $S = k_B \ln \Omega$.
* **Grand Canonical Ensemble:** Requires an explicit Hermitian particle-number operator $N$ (with $[H, N] = 0$) or explicit particle-number labels $\{N_k\}$ paired with $\{E_k\}$:
  $$ \Xi = \operatorname{Tr}\!\left(e^{-\beta(H - \mu N)}\right), \qquad \Omega_G = -k_B T \ln \Xi, \qquad \langle N \rangle = \operatorname{Tr}(\rho_G N), \qquad \operatorname{Var}(N) = \langle N^2 \rangle - \langle N \rangle^2 $$

## 5. Bose–Einstein & Fermi–Dirac Distributions
* **Bose–Einstein ($E > \mu$):** $n_B(E) = \dfrac{1}{e^{\beta(E - \mu)} - 1}$ (singular as $E \to \mu^+$; requires $E > \mu$).
* **Fermi–Dirac ($E \in \mathbb{R}$):** $n_F(E) = \dfrac{1}{e^{\beta(E - \mu)} + 1} \in [0, 1]$ (approaches Heaviside step $\Theta(\mu - E)$ as $T \to 0^+$).
* **Classical Limit ($\beta(E - \mu) \gg 1$):** Both converge to the Maxwell–Boltzmann occupation $n_{\text{MB}}(E) = e^{-\beta(E - \mu)}$.

