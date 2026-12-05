# Magnetic Field & Zeeman Effect Simulator

This guide documents the physical constants, magnetic dipole moments, external magnetic field models, Zeeman interaction Hamiltonians, weak/strong/intermediate regimes, overlap-tracked field sweeps, electric-dipole transition spectra, and runnable examples of `schrodinger.magnetic` (introduced in `v1.7.0`).

## 1. Physical Constants & Unit Systems
`schrodinger.magnetic` uses **SI units by default**, sourced directly from CODATA values in `scipy.constants`:
* Elementary charge $e$, electron mass $m_e$, reduced Planck constant $\hbar$, Planck constant $h$, vacuum permeability $\mu_0$.
* **Bohr Magneton:** $\mu_B = \frac{e\hbar}{2m_e} \approx 9.2740100783 \times 10^{-24}\;\text{J/T}$.
* **Electron Spin $g$-Factor:** $g_s = \vert{}g_e^{\text{CODATA}}\vert{} \approx 2.00231930436$ (configurable; pass `g_s=2.0` for exact Dirac-electron textbook comparisons).
* Also supports `"atomic"` ($\hbar = e = m_e = 1, \mu_B = \tfrac{1}{2}$) and `"dimensionless"` ($\hbar = \mu_B = 1$) unit systems.

## 2. Magnetic Moments & Sign Convention
Because an electron has negative charge $-e < 0$, its magnetic dipole moments are **antiparallel** to angular momentum:

$$\boldsymbol{\mu}_L = -g_l \frac{\mu_B}{\hbar}\mathbf{L}, \qquad \boldsymbol{\mu}_S = -g_s \frac{\mu_B}{\hbar}\mathbf{S}, \qquad \boldsymbol{\mu} = \boldsymbol{\mu}_L \otimes I_S + I_L \otimes \boldsymbol{\mu}_S$$

The Zeeman interaction Hamiltonian in an external magnetic field $\mathbf{B} = (B_x, B_y, B_z)$ is:

$$H_Z = -\boldsymbol{\mu}\cdot\mathbf{B} = \frac{\mu_B}{\hbar}\left(g_l \mathbf{L} + g_s \mathbf{S}\right)\cdot\mathbf{B}$$

## 3. Zeeman Coupling Regimes
Within a fixed $(L, S)$ shell with spin-orbit interaction $H_{\text{SO}} = \frac{\xi}{\hbar^2}\mathbf{L}\cdot\mathbf{S}$, the total Hamiltonian is $H = H_0 + H_{\text{SO}} + H_Z$:

1. **Weak-Field Regime ($\mu_B B \ll \vert{}\xi\vert{}$):** $J$ and $m_J$ remain good quantum numbers. First-order energy shift is $\Delta E = \mu_B g_J m_J B$ with Landé $g$-factor:
   $$g_J = g_l\frac{J(J+1) + L(L+1) - S(S+1)}{2J(J+1)} + g_s\frac{J(J+1) + S(S+1) - L(L+1)}{2J(J+1)}$$
   ($g_J = 1 + \frac{J(J+1)+S(S+1)-L(L+1)}{2J(J+1)}$ for $g_l = 1, g_s = 2$; $J = 0$ is handled explicitly as $g_0 = 0$).
2. **Strong-Field / Paschen–Back Regime ($\mu_B B \gg \vert{}\xi\vert{}$):** Magnetic interaction dominates and decouples $\mathbf{L}$ and $\mathbf{S}$. In the uncoupled basis $\vert{}L, m_L\rangle \otimes \vert{}S, m_S\rangle$:
   $$\Delta E_Z = \mu_B B (g_l m_L + g_s m_S), \qquad \Delta E_{\text{SO}}^{(1)} = \xi m_L m_S$$
3. **Intermediate-Field Regime ($\mu_B B \sim \vert{}\xi\vert{}$):** `IntermediateFieldSolver` diagonalizes $H = H_0 + H_{\text{SO}} + H_Z$ numerically and decomposes every eigenstate in both coupled $\vert{}J, m_J\rangle$ and uncoupled $\vert{}L, m_L\rangle \otimes \vert{}S, m_S\rangle$ bases.

## 4. Spectral Transitions & Field Sweeps
* **Dipole Transitions (`DipoleTransitionAnalyzer`):** Evaluates $\Delta E = E_f - E_i$, $\nu = \vert{}\Delta E\vert{}/h$, polarization labels ($\pi: \Delta m = 0$, $\sigma^+: \Delta m = +1$, $\sigma^-: \Delta m = -1$), and exact Wigner–Eckart matrix-element intensities $\vert{}\langle \psi_f \vert{} D_q \vert{} \psi_i \rangle\vert{}^2$ using `ClebschGordanEngine`.
* **Overlap-Tracked Sweeps (`MagneticFieldSweepEngine`):** Tracks continuous eigenstates across level crossings by maximizing $\vert{}\langle \psi_i(B_{k-1}) \vert{} \psi_j(B_k) \rangle\vert{}^2$ via the Hungarian assignment algorithm instead of naive eigenvalue sorting.

## 5. Runnable Examples

### Example 1: Spin-1/2 Electron in a Uniform 1 T Magnetic Field (SI)
```python
from schrodinger_solver import MagneticZeemanEngine
from schrodinger.magnetic import joules_to_ev, energy_to_frequency_hz

res = MagneticZeemanEngine.solve_spin_zeeman(field=1.0, s="1/2", unit_system="si")
splitting_j = res.energies[1] - res.energies[0]
print(f"Spin-1/2 Zeeman splitting at 1 T: {joules_to_ev(splitting_j)*1e6:.3f} ueV ({energy_to_frequency_hz(splitting_j)*1e-9:.4f} GHz)")
```

### Example 2: Orbital Zeeman Splitting ($l = 1$)
```python
from schrodinger_solver import MagneticZeemanEngine

res = MagneticZeemanEngine.solve_orbital_zeeman(field=2.0, l=1, unit_system="si")
print("Orbital l=1 energies at 2 T [J]:", res.energies)
```

### Example 3: Spin Zeeman Splitting ($s = 1$) Along an Arbitrary Direction
```python
from schrodinger_solver import MagneticZeemanEngine

B = MagneticZeemanEngine.field.from_magnitude_and_direction(1.5, (1.0, 1.0, 1.0))
res = MagneticZeemanEngine.solve_spin_zeeman(field=B, s=1, unit_system="si")
print("Spin-1 energies along (1,1,1) at 1.5 T [J]:", res.energies)
```

### Example 4: Combined Orbital ($l = 1$) and Spin ($s = 1/2$) Zeeman Effect
```python
from schrodinger_solver import MagneticZeemanEngine

B = MagneticZeemanEngine.field.along_z(1.0)
ham = MagneticZeemanEngine.hamiltonian.combined_zeeman(l=1, s="1/2", field=B, unit_system="si")
res = ham.solve()
print("Combined l=1, s=1/2 Zeeman energies [J]:", res.energies)
```

### Example 5: Weak-Field Landé $g$-Factor & Sublevel Splitting ($^2P$)
```python
from schrodinger_solver import MagneticZeemanEngine

print("g_J(2P_3/2) =", MagneticZeemanEngine.lande_g(1, "1/2", "3/2", g_s=2.0))
print("g_J(2P_1/2) =", MagneticZeemanEngine.lande_g(1, "1/2", "1/2", g_s=2.0))
wf = MagneticZeemanEngine.weak_field.analyze(l=1, s="1/2", field=0.01, spin_orbit_coupling=1.0, unit_system="dimensionless", g_s=2.0)
for row in wf.to_table():
    print(row["label"], "g_J=", round(row["g_J"], 4), "E=", round(row["E_total"], 6))
```

### Example 6: Strong-Field (Paschen–Back) Energy Levels
```python
from schrodinger_solver import MagneticZeemanEngine

sf = MagneticZeemanEngine.strong_field.analyze(l=1, s="1/2", field=20.0, spin_orbit_coupling=1.0, unit_system="dimensionless", g_s=2.0)
for row in sf.to_table():
    print(row["label"], "Delta_E_Z=", row["Delta_E_Z"], "E_total=", row["E_total"])
```

### Example 7: Intermediate-Field Numerical Simulation ($H_0 + H_{\text{SO}} + H_Z$)
```python
from schrodinger_solver import MagneticZeemanEngine

mid = MagneticZeemanEngine.solve_intermediate(l=1, s="1/2", field=1.0, spin_orbit_coupling=1.0, unit_system="dimensionless", g_s=2.0)
for row in mid.to_table():
    print(f"State {row['index']}: E={row['energy']:+.5f}, <J_z>={row['<J_z>/hbar']:+.2f}, dominant={row['dominant_coupled']}")
```

### Example 8: Magnetic Field Sweep & Level-Splitting Visualization
```python
from schrodinger_solver import MagneticZeemanEngine
from schrodinger.magnetic.visualization import ZeemanVisualizationEngine

sweep = MagneticZeemanEngine.run_sweep(
    b_start=0.0, b_end=4.0, num_points=61,
    model="combined", l=1, s="1/2", spin_orbit_coupling=1.0,
    unit_system="dimensionless", g_s=2.0
)
viz = ZeemanVisualizationEngine()
fig, _ = viz.plot_field_sweep(sweep, backend="matplotlib")
viz.export_figure(fig, "zeeman_paschen_back_sweep.png")
```

## 6. Known Limitations (`v1.7.0`)
1. **Single-Shell Spin-Orbit Model:** $H_{\text{SO}} = \frac{\xi}{\hbar^2}\mathbf{L}\cdot\mathbf{S}$ models a constant radial coupling $\xi$ within a fixed $(n, L, S)$ term and does not include inter-shell $n$-mixing or diamagnetic quadratic ($B^2 r^2 \sin^2\theta$) terms.
2. **Uniform Time-Independent Fields:** `ExternalMagneticField` implements uniform static fields $\mathbf{B}$; spatially inhomogeneous ($\mathbf{B}(\mathbf{r})$, e.g., Stern–Gerlach gradients) and time-dependent ($\mathbf{B}(t)$, e.g., Rabi/Larmor dynamics) subclasses will extend `MagneticFieldModel` in later milestones.
3. **Dipole Approximation:** `DipoleTransitionAnalyzer` models electric-dipole ($E1$) transitions ($\Delta L = \pm 1, \Delta S = 0, \Delta m \in \{0, \pm 1\}$); magnetic-dipole ($M1$) and electric-quadrupole ($E2$) transitions are not yet included.
