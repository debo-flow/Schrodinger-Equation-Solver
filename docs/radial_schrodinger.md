# Radial Schrödinger Equation & Spherical Coordinate Solver

This document covers the spherical-coordinate separation of variables, reduced radial wavefunction formulation, angular momentum & centrifugal barriers, spherical harmonics, FDM/FEM/AMR radial solvers, analytical benchmarks, and limitations of `schrodinger.radial` (introduced in `v1.5.0`).

## 1. Separation of Variables & Reduced Radial Equation
For a spherically symmetric central potential $V(\mathbf{r}) = V(r)$, the 3D time-independent Schrödinger equation separates in physics-convention spherical coordinates $(r \ge 0,\; \theta \in [0, \pi],\; \phi \in [0, 2\pi))$ with volume element $dV = r^2 \sin\theta\, dr\, d\theta\, d\phi$:

$$\Psi_{n l m}(r, \theta, \phi) = R_{n l}(r)\, Y_l^m(\theta, \phi)$$

where $Y_l^m(\theta, \phi)$ are orthonormal spherical harmonics (Condon–Shortley phase convention) satisfying $L^2 Y_l^m = \hbar^2 l(l+1) Y_l^m$, $L_z Y_l^m = \hbar m Y_l^m$, and $\int \vert{}Y_l^m\vert{}^2 d\Omega = 1$.

Substituting the **reduced radial wavefunction** $u_{n l}(r) = r R_{n l}(r)$ eliminates the first-derivative radial term and converts the radial equation into a 1D Sturm–Liouville eigenvalue problem on $r \in [0, \infty)$:

$$\left[-\frac{\hbar^2}{2m}\frac{d^2}{dr^2} + \frac{\hbar^2 l(l+1)}{2mr^2} + V(r)\right] u_{n_r, l}(r) = E_{n_r, l}\, u_{n_r, l}(r)$$

Because $V(r)$ is rotationally invariant, $E_{n_r, l}$ depends on $n_r$ and $l$ only and is $(2l+1)$-fold degenerate across $m \in \{-l, \dots, +l\}$.

## 2. Distinction Between $R(r)$, $u(r)$, and $P(r)$
* **$R_{nl}(r)$ (Physical Radial Wavefunction):** Enters the 3D state $\Psi_{nlm} = R_{nl}(r) Y_l^m(\theta, \phi)$. Normalized with $r^2$: $\int_0^\infty \vert{}R_{nl}(r)\vert{}^2 r^2 dr = 1$. At $r = 0$, $R(0)$ is finite and non-zero for $s$-states ($l = 0$) and vanishes as $r^l$ for $l \ge 1$.
* **$u_{nl}(r) = r R_{nl}(r)$ (Reduced Radial Wavefunction):** Primary numerical unknown solved by `RadialFDMSolver`, `RadialFEMSolver`, and `RadialAdaptiveSolver`. Satisfies **essential origin regularity** $u(0) = 0$ ($u(r) \sim r^{l+1}$) and standard 1D normalization $\int_0^\infty \vert{}u(r)\vert{}^2 dr = 1$ (no extra $r^2$ factor in the FEM mass matrix $S$).
* **$P_{nl}(r) = r^2 \vert{}R_{nl}(r)\vert{}^2 = \vert{}u_{nl}(r)\vert{}^2$ (Radial Probability Distribution):** Probability per unit radius of finding the particle in a thin spherical shell $[r, r + dr]$. Distinct from the 3D probability density $\vert{}\Psi_{nlm}(r, \theta, \phi)\vert{}^2 = \vert{}R_{nl}(r)\vert{}^2 \vert{}Y_l^m(\theta, \phi)\vert{}^2$.

`RadialWavefunction.R` never divides by zero at $r = 0$: it uses exact L'Hôpital origin derivatives $R(0) = u'(0^+)$ for $l = 0$ and $R(0) = 0$ for $l \ge 1$.

## 3. Singular Potentials & Origin Handling
* `CoulombRadialPotential` ($V(r) = -Z/r$ in atomic units, $-Ze^2/(4\pi\varepsilon_0 r)$ in SI) and `YukawaRadialPotential` preserve the exact physical $1/r$ singularity without arbitrary softening cutoffs.
* In `RadialFEMSolver`, Gauss–Legendre quadrature nodes lie strictly inside each element $(r_e, r_{e+1})$ so $r_q > 0$ even on $[0, r_1]$; combined with $u(0) = 0$, the integrand $\phi_i(r) (-Z/r) \phi_j(r)$ is smooth and finite at every quadrature point.
* Use `RadialGridManager.power_graded(...)` or `exponential_graded(...)` to concentrate radial nodes near $r = 0$ for accurate Coulomb $1s$ cusps.

## 4. Analytical Benchmarks
1. **Hydrogen-Like Atom:** $E_n = -\frac{m Z^2 e^4}{2(4\pi\varepsilon_0)^2\hbar^2 n^2}$ ($-0.5 Z^2/n^2$ Ha; $-13.605693\text{ eV}/n^2$ for infinite nuclear mass; $-13.598287\text{ eV}/n^2$ with electron-proton reduced mass $\mu = m_e m_p / (m_e + m_p)$), with principal quantum number $n = n_r + l + 1$. Finite-domain truncation $[0, r_{\max}]$ accurately approximates bound states whose exponential tail vanishes before $r_{\max}$.
2. **3D Isotropic Harmonic Oscillator:** $E_{n_r, l} = \hbar\omega(2n_r + l + \frac{3}{2})$ with radial quantum number $n_r = 0, 1, 2, \dots$ and oscillator shell $N = 2n_r + l$ of degeneracy $\frac{1}{2}(N+1)(N+2)$.
3. **Spherical Infinite Potential Well ($r < a$):** $E_{n_r, l} = \frac{\hbar^2 z_{l, n_r+1}^2}{2m a^2}$ where $z_{l, k}$ is the $k$-th positive zero of the spherical Bessel function $j_l(z) = 0$ solved via `scipy.optimize.brentq`.

## 5. Executable Examples

### Hydrogen Atom ($l = 0, 1, 2$) & Full 3D State Reconstruction
```python
from schrodinger_solver import RadialQuantumEngine
from schrodinger.radial import CoulombRadialPotential

res_2p = RadialQuantumEngine.solve(
    CoulombRadialPotential(nuclear_charge=1.0),
    r_max=40.0,
    l=1,
    num_eigenvalues=2,
    num_points=100,
    discretization="fem",
    fem_order=2
)
print("Hydrogen p-channel (2p, 3p) Energies [Ha]:", res_2p.energies)

psi_2p1 = RadialQuantumEngine.reconstruct_3d_state(res_2p.wavefunctions[0], m=1)
norm_3d, err_3d = psi_2p1.verify_3d_normalization()
print(f"3D Normalization = {norm_3d:.10f} (error = {err_3d:.2e})")
```

### Run Analytical Benchmarks & Verification
```python
from schrodinger_solver import RadialQuantumEngine

bm = RadialQuantumEngine.run_benchmarks()
print("Radial Benchmarks Passed:", bm["passed"], "/", bm["total"])
```

## 6. Known Limitations (`v1.5.0`)
1. **Spherical Symmetry Assumption:** The solver addresses central potentials $V(r)$ via separation of variables; non-central 3D spherical potentials $V(r, \theta, \phi)$ coupling multiple $(l, m)$ channels are not solved as a full coupled 3D spherical-coordinate PDE in `v1.5.0`.
2. **Finite-Domain Truncation:** Bound states of long-range potentials (especially high-$n$ Rydberg states of Coulomb $-Z/r$) require $r_{\max} \gg 2 n^2 a_0 / Z$ to avoid artificial outer-wall energy shifts.
3. **Continuum / Scattering States:** Radial bound-state eigensolvers enforce discrete outer boundary conditions; radial phase-shift scattering solvers remain future work.
