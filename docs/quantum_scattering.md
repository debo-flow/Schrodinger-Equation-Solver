# Quantum Tunneling & One-Dimensional Scattering Analysis

This document describes the mathematical theory, numerical methods, and validation criteria implemented in `schrodinger.scattering` (`v0.13.0`).

## 1. Stationary Scattering States & Asymptotic Boundary Conditions
For a particle of mass $m$ with incident energy $E > V_L$ scattering off a localized potential $V(x)$ that settles to constant asymptotic values $V(x) = V_L$ for $x \le x_L$ and $V(x) = V_R$ for $x \ge x_R$, stationary states satisfy:

$$-\frac{\hbar^2}{2m}\frac{d^2\psi(x)}{dx^2} + V(x)\psi(x) = E\psi(x)$$

Subject to left-incident asymptotic boundary conditions:
* **Left Asymptotic Region ($x \le x_L$, $E > V_L$):**
  $$\psi(x) = \psi_{\text{inc}}(x) + \psi_{\text{ref}}(x) = e^{i k_L (x - x_L)} + r e^{-i k_L (x - x_L)}, \quad k_L = \frac{\sqrt{2m(E - V_L)}}{\hbar}$$
* **Right Asymptotic Region ($x \ge x_R$):**
  * **Propagating / Open Channel ($E > V_R$):**
    $$\psi(x) = \psi_{\text{trans}}(x) = t e^{i k_R (x - x_R)}, \quad k_R = \frac{\sqrt{2m(E - V_R)}}{\hbar}$$
  * **Evanescent / Classically Forbidden Channel ($E \le V_R$):**
    $$\psi(x) = t e^{-\kappa_R (x - x_R)}, \quad \kappa_R = \frac{\sqrt{2m(V_R - E)}}{\hbar}$$

## 2. Probability Current & Conservation ($R + T = 1$)
The stationary probability current density is:
$$j(x) = \frac{\hbar}{m} \operatorname{Im}\left(\psi^*(x)\frac{d\psi}{dx}\right)$$
In the left region, $j_L = \frac{\hbar k_L}{m}(1 - \vert{}r\vert{}^2)$. In the right region, $j_R = \frac{\hbar k_R}{m}\vert{}t\vert{}^2$ for $E > V_R$, and $j_R = 0$ for $E \le V_R$. Continuity of probability flux ($j_L = j_R$) defines the reflection and transmission probabilities:

$$R = \vert{}r\vert{}^2, \qquad T = \begin{cases} \dfrac{k_R}{k_L} \vert{}t\vert{}^2, & E > V_R \\ 0, & E \le V_R \end{cases}$$

satisfying exact probability conservation:
$$R + T = 1$$

## 3. Transfer Matrix Method (TMM)
For piecewise-constant potentials partitioned into slabs $j = 1, \dots, N$ on $[x_j, x_{j+1}]$ with width $d_j = x_{j+1} - x_j$ and wavevector $k_j = \sqrt{2m(E - V_j)}/\hbar$ (purely imaginary $i\kappa_j$ when $E < V_j$):
* **Interface Matching Matrix ($j \to j+1$):**
  $$I_{j \to j+1} = \frac{1}{2 k_j} \begin{pmatrix} k_j + k_{j+1} & k_j - k_{j+1} \\ k_j - k_{j+1} & k_j + k_{j+1} \end{pmatrix}$$
* **Slab Propagation Matrix:**
  $$P_j = \begin{pmatrix} e^{-i k_j d_j} & 0 \\ 0 & e^{i k_j d_j} \end{pmatrix}$$
The total transfer matrix $M = I_{0 \to 1} P_1 I_{1 \to 2} \cdots P_N I_{N \to R}$ maps right amplitudes to left amplitudes:
$$\begin{pmatrix} A_L \\ B_L \end{pmatrix} = M \begin{pmatrix} A_R \\ B_R \end{pmatrix}$$
Setting $B_R = 0$ yields $t = 1 / M_{11}$ and $r = M_{21} / M_{11}$, with exact determinant invariant $\det(M) = k_R / k_L$.

## 4. Analytical Scattering Benchmarks
* **Rectangular Barrier** ($V(x) = V_0$ on width $L$, $0$ outside):
  * $0 < E < V_0$ ($\kappa = \sqrt{2m(V_0 - E)}/\hbar$):
    $$T = \left[1 + \frac{V_0^2 \sinh^2(\kappa L)}{4 E (V_0 - E)}\right]^{-1}$$
  * $E = V_0$:
    $$T = \left[1 + \frac{m V_0 L^2}{2 \hbar^2}\right]^{-1}$$
  * $E > V_0$ ($q = \sqrt{2m(E - V_0)}/\hbar$):
    $$T = \left[1 + \frac{V_0^2 \sin^2(q L)}{4 E (E - V_0)}\right]^{-1}$$
* **Potential Step** ($V_L$ for $x < x_0$, $V_R$ for $x \ge x_0$, $E > V_L$):
  * $E \le V_R$: $R = 1, \; T = 0$.
  * $E > V_R$: $R = \left(\dfrac{k_L - k_R}{k_L + k_R}\right)^2, \; T = \dfrac{4 k_L k_R}{(k_L + k_R)^2}$.
* **Finite Square Well** ($V(x) = -V_0$ on width $L$, $0$ outside, $E > 0$):
  * $q = \sqrt{2m(E + V_0)}/\hbar$:
    $$T = \left[1 + \frac{V_0^2 \sin^2(q L)}{4 E (E + V_0)}\right]^{-1}$$
    exhibiting Ramsauer–Townsend perfect transmission ($T = 1$) whenever $q L = n \pi$.

## 5. Numerical Limitations & Stability
1. **Exponential Barrier Overflow in TMM:** For wide/tall classically forbidden barriers ($\kappa L \gg 1$), $\sinh(\kappa L)$ grows as $\frac{1}{2}e^{\kappa L}$ and can overflow IEEE-754 `float64` when $\kappa L > 350$. Backward ODE integration from $x_R$ to $x_L$ avoids this instability by scaling the decaying right amplitude before dividing by $A_L$.
2. **Smooth Potential Slab Discretization:** Approximating continuous potentials as $N$ piecewise-constant slabs introduces $O(\Delta x^2)$ phase error; adaptive or high-resolution slab counts (`num_slabs >= 200`) are recommended for smooth barriers.
3. **Threshold Singularity ($E \to V_L$ or $E \to V_R$):** At exact scattering thresholds ($k_L \to 0$ or $k_R \to 0$), wavevectors vanish and $T \to 0, R \to 1$. Energies strictly above $V_L$ are required for a propagating incident wave.
