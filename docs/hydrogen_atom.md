# Hydrogen Atom & Atomic Structure Solver

This guide documents the physical foundation, reduced-mass Coulomb model, analytical energy levels, quantum numbers, radial and 3D wavefunctions, complex and real atomic orbitals, probability densities, observables & virial theorem, Milestone 30 numerical validation, Milestone 32 Zeeman integration, and 10 runnable examples of `schrodinger.hydrogen` (introduced in `v1.8.0`).

## 1. Non-Relativistic Hydrogenic Model & Reduced Mass
For a single electron bound to a nucleus of charge $+Ze$ and mass $m_N$, separating center-of-mass motion yields the relative-coordinate Schrödinger equation with reduced mass $\mu$ and reduced Bohr radius $a_\mu$:

$$\mu = \frac{m_e m_N}{m_e + m_N}, \qquad a_\mu = \frac{4\pi\varepsilon_0 \hbar^2}{\mu e^2} = \frac{a_0}{\mu_r}, \qquad V(r) = -\frac{Ze^2}{4\pi\varepsilon_0 r}$$

The Coulomb potential preserves the exact physical $1/r$ singularity at $r = 0$ via Milestone 30's `CoulombRadialPotential`.

## 2. Analytical Energy Levels & Degeneracy
$$E_n = -\frac{\mu Z^2 e^4}{2(4\pi\varepsilon_0)^2\hbar^2 n^2} \quad [\text{SI}], \qquad E_n = -\frac{\mu_r Z^2}{2 n^2}\;\text{Ha} \quad [\text{Atomic Units}], \qquad n = 1, 2, 3, \dots$$

* **Infinite Nuclear Mass ($m_N \to \infty, Z=1$):** $E_1 = -0.5\;\text{Ha} \approx -13.605693\;\text{eV}$.
* **Proton Reduced Mass ($^1\text{H}, m_N = m_p$):** $E_1 \approx -13.598287\;\text{eV}$.
* **Ideal Coulomb Degeneracy:** $g_n^{\text{orb}} = n^2$, or $g_n^{\text{tot}} = 2n^2$ including electron spin $s = \tfrac{1}{2}$ (lifted in real atoms by relativistic fine structure, external fields, and the Lamb shift).

## 3. Radial Wavefunctions, Orbitals & Probability Densities
With scaled radius $\rho = \frac{2Zr}{n a_\mu}$, the analytical radial wavefunction uses generalized associated Laguerre polynomials $L_{n-l-1}^{2l+1}(\rho)$ and log-gamma (`scipy.special.gammaln`) normalization:

$$R_{nl}(r) = \sqrt{\left(\frac{2Z}{n a_\mu}\right)^3 \frac{(n-l-1)!}{2n(n+l)!}}\; e^{-\rho/2}\,\rho^l\, L_{n-l-1}^{2l+1}(\rho), \qquad \Psi_{n l m_l}(r, \theta, \phi) = R_{nl}(r)\, Y_l^{m_l}(\theta, \phi)$$

* **Distinction of Quantities:**
  * $\vert{}R_{nl}(r)\vert{}^2$: squared radial wavefunction (units: $\text{length}^{-3}$).
  * $P_{nl}(r) = r^2 \vert{}R_{nl}(r)\vert{}^2 = \vert{}u_{nl}(r)\vert{}^2$: radial probability density per unit radius ($\int_0^\infty P_{nl}(r)\,dr = 1$).
  * $\rho(r, \theta, \phi) = \vert{}\Psi_{n l m_l}(r, \theta, \phi)\vert{}^2$: full 3D spatial probability density ($\int \rho\, dV = 1$).
* **Real Orbitals:** Orthonormal real orbitals ($p_x, p_y, p_z, d_{xy}, d_{xz}, d_{yz}, d_{x^2-y^2}, d_{z^2}$) are unitary combinations of Condon–Shortley $Y_l^{\pm m}$ states ($Y_{l,m,c} = \frac{1}{\sqrt{2}}(Y_l^{-m} + (-1)^m Y_l^m)$, $Y_{l,m,s} = \frac{i}{\sqrt{2}}(Y_l^{-m} - (-1)^m Y_l^m)$).

## 4. Observables & Virial Theorem
`HydrogenObservablesEngine` evaluates exact $\langle r \rangle$, $\langle r^2 \rangle$, $\langle 1/r \rangle$, $\langle 1/r^2 \rangle$, and $\langle 1/r^3 \rangle$ (strictly raising `InvalidPhysicalParameterError` for divergent moments where $k \le -(2l + 3)$, such as $\langle 1/r^3 \rangle$ for $s$-states $l = 0$), and verifies the Coulomb virial theorem $\langle T \rangle = -E_n$, $\langle V \rangle = 2 E_n$.

## 5. Ten Runnable Examples

### Example 1: Hydrogen Ground-State Energy (Reduced vs. Infinite Nuclear Mass)
```python
from schrodinger_solver import HydrogenAtom

h = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=True)
print("1H Reduced-Mass E_1 [eV]:", round(h.energy(1, unit="ev"), 6))
print("Mass comparison:", h.energy_engine.compare_reduced_vs_infinite_mass(1))
```

### Example 2: Generate $n = 1, 2, 3$ Energy Levels & Degeneracies
```python
from schrodinger_solver import HydrogenAtom

atom = HydrogenAtom(Z=1, unit_system="atomic")
for row in atom.energy_table(n_max=3):
    print(f"n={row['n']}: E={row['E_eV']:.4f} eV, g_orb={row['g_orbital']}, g_tot={row['g_total']}")
```

### Example 3: Plot $1s$, $2s$, and $2p$ Radial Wavefunctions
```python
from schrodinger_solver import HydrogenAtom
from schrodinger.hydrogen.visualization import HydrogenVisualizationEngine

atom = HydrogenAtom(Z=1)
viz = HydrogenVisualizationEngine()
fig, _ = viz.plot_radial_wavefunctions([atom.state(1, 0).orbital, atom.state(2, 0).orbital, atom.state(2, 1).orbital], backend="matplotlib")
viz.export_figure(fig, "hydrogen_radial_wf.png")
```

### Example 4: Visualize Radial Probability Distributions $P(r) = r^2 \vert{}R(r)\vert{}^2$
```python
from schrodinger_solver import HydrogenAtom
from schrodinger.hydrogen.visualization import HydrogenVisualizationEngine

atom = HydrogenAtom(Z=1)
viz = HydrogenVisualizationEngine()
fig, _ = viz.plot_radial_probability([atom.state(1, 0).orbital, atom.state(2, 1).orbital, atom.state(3, 2).orbital], backend="matplotlib")
viz.export_figure(fig, "hydrogen_radial_prob.png")
```

### Example 5: Generate $2p$ and $3d$ Orbital Visualizations
```python
from schrodinger_solver import HydrogenAtom
from schrodinger.hydrogen.visualization import HydrogenVisualizationEngine

atom = HydrogenAtom(Z=1)
viz = HydrogenVisualizationEngine()
f_2px, _ = viz.plot_orbital_2d_slice(atom.real_orbital("2p_x"), plane="xz", backend="matplotlib")
f_3dz2, _ = viz.plot_orbital_2d_slice(atom.real_orbital("3d_z2"), plane="xz", backend="matplotlib")
viz.export_figure(f_2px, "orbital_2px.png")
viz.export_figure(f_3dz2, "orbital_3dz2.png")
```

### Example 6: Probability Inside a Specified Radius ($r \le a_0$)
```python
from schrodinger_solver import HydrogenAtom

atom = HydrogenAtom(Z=1, use_reduced_mass=False)
st_1s = atom.state(1, 0, 0)
print(f"P(r <= a_0) for 1s = {st_1s.probability_inside(1.0):.6f} (Exact: 1 - 5e^-2 = 0.323324)")
```

### Example 7: Compare Numerical Radial Solver vs. Analytical Hydrogen Levels
```python
from schrodinger_solver import HydrogenAtom

atom = HydrogenAtom(Z=1, unit_system="atomic")
cmp = atom.state(2, 1, 0).compare_numerical(r_max=45.0, num_points=90, discretization="fem", fem_order=2)
print(f"2p Analytical={cmp.analytical_energy:.8f} Ha, Numerical={cmp.numerical_energy:.8f} Ha, Overlap={cmp.wavefunction_overlap:.8f}")
```

### Example 8: Verify the Coulomb Virial Theorem
```python
from schrodinger_solver import HydrogenAtom

atom = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=False)
obs = atom.state(2, 1, 0).observables()
print(f"<T>={obs.expectation_kinetic:.6f}, <V>={obs.expectation_potential:.6f}, E_2={obs.total_energy:.6f}, virial_residual={obs.virial_residual:.2e}")
```

### Example 9: Hydrogen-Like Ion Energy Levels ($\text{He}^+$, $\text{Li}^{2+}$)
```python
from schrodinger_solver import HydrogenAtom

for z, ion in ((2, "He+"), (3, "Li2+")):
    ion_atom = HydrogenAtom(Z=z, use_reduced_mass=False)
    print(f"{ion} (Z={z}): E_1 = {ion_atom.energy(1, unit='ev'):.4f} eV, E_2 = {ion_atom.energy(2, unit='ev'):.4f} eV")
```

### Example 10: Analyze Zeeman Shifts of Selected Hydrogenic States (Milestone 32 Integration)
```python
from schrodinger_solver import HydrogenAtom

h_si = HydrogenAtom(Z=1, unit_system="si", use_reduced_mass=True)
st = h_si.state(n=2, l=1, m=1, m_s="1/2")
z_res = st.zeeman_analysis(field=1.0)
print(f"2p (m_l=+1, m_s=+1/2) Zeeman shift at 1 T: {z_res.zeeman_shift_uncoupled:.4e} J")
```

## 6. Known Limitations (`v1.8.0`)
1. **Non-Relativistic Single-Electron Scope:** Excludes relativistic fine structure (Dirac kinetic correction, spin-orbit $\xi(r)\mathbf{L}\cdot\mathbf{S}$, Darwin term), nuclear-spin hyperfine splitting, and QED Lamb shift.
2. **Multi-Electron Atoms:** Designed strictly for single-electron hydrogen-like ions ($Z \ge 1$); multi-electron Hartree–Fock / DFT electron-electron repulsion belongs to future milestones.
3. **Finite-Domain Numerical Truncation:** Numerical radial comparisons on $[0, r_{\max}]$ require $r_{\max} \gg 2 n^2 a_\mu / Z$ so the analytical tail probability $P(r > r_{\max})$ remains negligible.
