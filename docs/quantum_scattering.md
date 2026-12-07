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
# Quantum Scattering & Partial Wave Analysis

This guide documents the theoretical framework, numerical radial matching methodology, S-matrix unitarity, scattering amplitude, differential and total cross-sections, optical theorem, partial-wave convergence, resonance detection, long-range Coulomb scattering, and 12 runnable examples of `schrodinger.scattering` (introduced in `v2.0.0`).

## 1. Non-Relativistic Scattering Theory & Partial Wave Decomposition
For relative continuum motion ($E = \frac{\hbar^2 k^2}{2\mu} > 0$) in a central potential $V(r)$, the stationary wavefunction expands into partial waves:

$$\Psi(r, \theta) = \sum_{l=0}^{\infty} (2l + 1)\,i^l\,e^{i\delta_l}\,R_l(r)\,P_l(\cos\theta), \qquad u_l(r) = r R_l(r)$$

Each reduced radial wavefunction satisfies:

$$\left[-\frac{\hbar^2}{2\mu}\frac{d^2}{dr^2} + \frac{\hbar^2 l(l+1)}{2\mu r^2} + V(r)\right] u_l(r) = E\,u_l(r), \qquad u_l(r) \xrightarrow{r \to 0} r^{l+1}$$

## 2. Zero-Safe Wronskian Phase-Shift Matching
Outside a short-range potential ($r \ge R_{\text{match}}$ where $V(r)$ decays faster than $1/r^2$), $u_l(r)$ matches free Riccati–Bessel functions $\hat{j}_l(x) = x j_l(x)$ and $\hat{n}_l(x) = x n_l(x)$:

$$u_l(r) \sim A_l\left[\cos\delta_l\,\hat{j}_l(kr) - \sin\delta_l\,\hat{n}_l(kr)\right], \qquad \tan\delta_l = \frac{k\,u_l(R)\,\hat{j}_l'(kR) - u_l'(R)\,\hat{j}_l(kR)}{k\,u_l(R)\,\hat{n}_l'(kR) - u_l'(R)\,\hat{n}_l(kR)}$$

Because $u_l(R)$ never stands alone in the denominator, this Wronskian formulation remains stable even near zeros of $u_l(R)$ and is cross-checked against quarter-wavelength two-point matching.

## 3. S-Matrix, Cross-Sections, Optical Theorem & Convergence
$$S_l = e^{2i\delta_l}\;(\vert{}S_l\vert{}=1\text{ elastic}), \qquad f(\theta) = \frac{1}{k}\sum_{l=0}^{l_{\max}}(2l+1)\,e^{i\delta_l}\sin\delta_l\,P_l(\cos\theta), \qquad \frac{d\sigma}{d\Omega} = \vert{}f(\theta)\vert{}^2$$
$$\sigma_{\text{tot}} = \frac{4\pi}{k^2}\sum_{l=0}^{l_{\max}}(2l+1)\sin^2\delta_l = \frac{4\pi}{k}\operatorname{Im}[f(0)]$$

* **Impact-Parameter Partial-Wave Guide:** Classical angular momentum $L \approx \hbar k R_{\text{eff}}$ implies partial waves with $l \gg k R_{\text{eff}}$ experience an overwhelming centrifugal barrier and contribute exponentially small phase shifts; `solve(auto_converge=True)` automatically sweeps $l_{\max}$ beyond $k R_{\text{eff}}$ until $\sigma_{\text{tot}}$, $\vert{}f(0)\vert{}$, and $\vert{}\delta_l\vert{}$ meet tolerance.
* **Cross-Section Units:** Supports native (`a0^2` or `m^2`), `m^2`, `cm^2` ($1\;\text{m}^2 = 10^4\;\text{cm}^2$), and `barn` ($1\;\text{barn} = 10^{-28}\;\text{m}^2$).

## 4. Resonances & Long-Range Coulomb Scattering
* **Elastic Resonances (`ResonanceAnalyzer`):** Unwraps $\delta_l(E)$, detects upward crossings through $\pi/2 \pmod \pi$ ($d\delta_l/dE > 0$ per Wigner causality), and fits $\delta_l(E) = \delta_{\text{bg}} + \arctan\!\left(\frac{\Gamma/2}{E_R - E}\right)$ to classify isolated Breit–Wigner candidates vs. broad/ambiguous bumps.
* **Unscreened Coulomb (`CoulombScatteringEngine`):** Unscreened $1/r$ potentials are strictly rejected by the short-range matcher and handled via exact Sommerfeld parameter $\eta$, Coulomb phase shifts $\sigma_l = \arg\Gamma(l+1+i\eta)$, regular Coulomb wavefunctions $F_l(\eta, \rho)$, and Rutherford differential cross-sections $d\sigma_R/d\Omega$.

## 5. Twelve Runnable Examples

### Example 1: Free-Particle Scattering Limit
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

res = QuantumScatteringSystem(QuantumScatteringEngine.free_potential(), energy=2.0).solve(l_max=4)
print("Free-particle phase shifts:", res.phase_shifts(), "sigma_tot:", res.total_cross_section())
```

### Example 2: Gaussian Potential Scattering
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

pot = QuantumScatteringEngine.gaussian_potential(depth=5.0, width=1.0)
res = QuantumScatteringSystem(pot, energy=2.5, reduced_mass=1.0).solve(auto_converge=True)
print(f"Converged at l_max={res.l_max}, sigma_tot={res.total_cross_section():.5f} a_0^2")
```

### Example 3: Attractive Spherical Well Scattering (vs. Analytical Benchmark)
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

pot = QuantumScatteringEngine.spherical_well(depth=6.0, radius=1.5)
sys_w = QuantumScatteringSystem(pot, energy=1.5)
res = sys_w.solve(l_max=3)
exact_d0 = QuantumScatteringEngine.radial_solver.analytical_spherical_well_phase_shift(0, 6.0, 1.5, sys_w.kinematics)
print(f"s-wave numerical={res.phase_shifts()[0]:.6f}, analytical={exact_d0:.6f}")
```

### Example 4: Repulsive Spherical Barrier Scattering
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

pot = QuantumScatteringEngine.spherical_barrier(height=5.0, radius=1.2)
res = QuantumScatteringSystem(pot, energy=2.0).solve(l_max=4)
print("Barrier total cross-section [a_0^2]:", res.total_cross_section())
```

### Example 5: Energy-Dependent Phase Shift $\delta_l(E)$
```python
from schrodinger_solver import QuantumScatteringEngine

pot = QuantumScatteringEngine.spherical_well(depth=6.0, radius=1.5)
scan = QuantumScatteringEngine.resonances.scan_potential(pot, l=0, e_min=0.1, e_max=5.0, num_points=40)
print("delta_0(E) min/max [rad]:", scan.phase_shifts_unwrapped.min(), scan.phase_shifts_unwrapped.max())
```

### Example 6: Differential Cross-Section Visualization (Cartesian & Polar)
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine
from schrodinger.scattering.visualization import ScatteringVisualizationEngine

res = QuantumScatteringSystem(QuantumScatteringEngine.gaussian_potential(depth=5.0, width=1.0), energy=3.0).solve(auto_converge=True)
viz = ScatteringVisualizationEngine()
f_cart, _ = viz.plot_differential_cross_section(res, polar=False, backend="matplotlib")
f_pol, _ = viz.plot_differential_cross_section(res, polar=True, backend="matplotlib")
viz.export_figure(f_cart, "dcs_cartesian.png")
viz.export_figure(f_pol, "dcs_polar.png")
```

### Example 7: Total Cross-Section in Atomic Units, $\text{m}^2$, $\text{cm}^2$, and Barns
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

res = QuantumScatteringSystem(QuantumScatteringEngine.gaussian_potential(depth=4.0, width=1.0), energy=2.0).solve(auto_converge=True)
for u in ("a0^2", "m^2", "cm^2", "barn"):
    print(f"sigma_tot [{u}] = {res.total_cross_section(unit=u):.6e}")
```

### Example 8: Optical Theorem Verification
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

res = QuantumScatteringSystem(QuantumScatteringEngine.yukawa_potential(coupling=-3.0, screening=0.8), energy=2.0).solve(auto_converge=True)
print(f"Partial-wave sum={res.total_cross_section():.8f}, Optical theorem={res.optical_theorem_value:.8f}, Rel err={res.optical_theorem_rel_error:.2e}")
```

### Example 9: Partial Wave Convergence Study
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

res = QuantumScatteringSystem(QuantumScatteringEngine.gaussian_potential(depth=6.0, width=1.2), energy=4.0).solve(auto_converge=True, tol=1e-5)
print("Status:", res.convergence.status.value, "l_max used:", res.l_max, "k*R_eff:", round(res.convergence.semiclassical_l_estimate, 2))
```

### Example 10: Resonance Candidate Analysis ($p$-Wave Shape Resonance)
```python
from schrodinger_solver import QuantumScatteringEngine

well = QuantumScatteringEngine.spherical_well(depth=6.5, radius=1.5)
scan = QuantumScatteringEngine.resonances.scan_potential(well, l=1, e_min=0.05, e_max=3.0, num_points=80)
for c in scan.candidates:
    print(f"l={c.l}: E_R={c.resonance_energy:.4f}, Gamma={c.width_gamma:.4f}, R^2={c.fit_r_squared:.4f}, class={c.classification.value}")
```

### Example 11: Screened vs. Unscreened Coulomb (Rutherford) Scattering
```python
import numpy as np
from schrodinger_solver import QuantumScatteringEngine

theta = np.linspace(0.3, np.pi, 30)
cmp = QuantumScatteringEngine.coulomb.compare_screened_vs_unscreened(z1=1.0, z2=1.0, energy=3.0, screening_length=4.0, theta=theta, l_max=12)
print(f"Screened total cross-section: {cmp.screened_total_cs:.4f} a_0^2; median |rel diff| vs Rutherford: {np.median(cmp.relative_diff):.3f}")
```

### Example 12: Comparison of Central Potentials
```python
from schrodinger_solver import QuantumScatteringSystem, QuantumScatteringEngine

pots = [
    QuantumScatteringEngine.spherical_well(depth=5.0, radius=1.2),
    QuantumScatteringEngine.spherical_barrier(height=5.0, radius=1.2),
    QuantumScatteringEngine.gaussian_potential(depth=5.0, width=1.2),
    QuantumScatteringEngine.yukawa_potential(coupling=-5.0, screening=1.0)
]
for p in pots:
    r = QuantumScatteringSystem(p, energy=2.5).solve(auto_converge=True)
    print(f"{p.name:34s} -> l_max={r.l_max:2d}, sigma_tot={r.total_cross_section():.5f} a_0^2")
```

## 6. Known Limitations (`v2.0.0`)
1. **Elastic Single-Channel Production Solver:** Production radial integration targets real, spin-independent central potentials (elastic single-channel scattering); `spin_channels.py` establishes the coupled-channel data model and S-matrix unitarity framework for future multi-channel ODE propagation.
2. **Coulomb Partial-Wave Expansion:** Unscreened Coulomb scattering is evaluated analytically via exact Rutherford amplitude $f_C(\theta)$, Coulomb phase shifts $\sigma_l$, and regular wavefunctions $F_l(\eta, \rho)$; combined Coulomb + short-range nuclear phase-shift matching ($\delta_l^{\text{nuc}}$ matched to $F_l, G_l$) is deferred to a future milestone.
3. **Resonance Classification:** Breit–Wigner fits analyze isolated elastic resonances on a finite energy grid; overlapping multi-channel resonances require coupled-channel $K$-matrix or $R$-matrix methods.
