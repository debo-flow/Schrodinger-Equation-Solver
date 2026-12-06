# Spin-Orbit Coupling & Atomic Fine Structure Analysis

This guide documents the physical origin, mathematical formulas, perturbation theory framework, numerical radial validation, Zeeman integration, limitations, and 8 runnable examples of `schrodinger.fine_structure` (introduced in `v1.9.0`).

## 1. Leading-Order Fine Structure Contributions
Starting from the non-relativistic hydrogenic Coulomb Hamiltonian $H_0 = \frac{p^2}{2\mu} - \frac{Z e^2}{4\pi\varepsilon_0 r}$ with energies $E_n$, the non-relativistic expansion of the Dirac equation yields three $O((Z\alpha)^4)$ perturbations ($H_{\text{FS}} = H_{\text{rel}} + H_{\text{SO}} + H_{\text{D}}$):

1. **Relativistic Kinetic Energy Correction:** Expanding $E = \sqrt{p^2 c^2 + \mu^2 c^4} - \mu c^2 = \frac{p^2}{2\mu} - \frac{p^4}{8\mu^3 c^2} + \dots$:
   $$H_{\text{rel}} = -\frac{p^4}{8\mu^3 c^2}, \qquad \Delta E_{\text{rel}}(n, l) = \frac{\mu c^2 (Z\alpha)^4}{2 n^3}\left[\frac{3}{4n} - \frac{1}{l + \tfrac{1}{2}}\right]$$
   Numerically evaluated via $\langle H_{\text{rel}} \rangle = -\frac{1}{2\mu c^2}\langle (E_n - V)^2 \rangle$ to avoid unstable 4th-order spatial derivatives.
2. **Spin-Orbit Interaction (with Thomas Precession Factor $\tfrac{1}{2}$):** The electron moving through the nuclear electric field experiences an internal magnetic field; relativistic Thomas precession reduces the classical Larmor result by $1/2$:
   $$H_{\text{SO}} = \frac{1}{2\mu^2 c^2 r}\frac{dV}{dr}(\mathbf{L}\cdot\mathbf{S}) = \frac{Z e^2}{8\pi\varepsilon_0 \mu^2 c^2 r^3}(\mathbf{L}\cdot\mathbf{S}), \qquad \mathbf{L}\cdot\mathbf{S} = \frac{1}{2}(J^2 - L^2 - S^2)$$
   Vanishes identically for $l = 0$ (where $\langle 1/r^3 \rangle$ diverges at $r = 0$ and is never silently approximated).
3. **Darwin Term (Zitterbewegung):** Relativistic electron trembling smears the point Coulomb potential via $\nabla^2(1/r) = -4\pi\delta^3(\mathbf{r})$:
   $$H_{\text{D}} = \frac{\hbar^2}{8\mu^2 c^2}\nabla^2 V, \qquad \Delta E_{\text{D}}(n, l) = \delta_{l,0}\,\frac{\mu c^2 (Z\alpha)^4}{2 n^3}$$
   Contributes only to $s$-states ($l = 0$) where $\vert{}\Psi_{n00}(0)\vert{}^2 \neq 0$, and vanishes for all $l > 0$.

## 2. Combined Formula, Degeneracy & Relation to the Dirac Equation
Summing all three terms in the coupled basis $\vert{}n, l, s=\tfrac{1}{2}; j, m_j\rangle$ ($j = l \pm \tfrac{1}{2}$, or $j = \tfrac{1}{2}$ for $l = 0$) yields the exact leading-order Dirac expansion without double-counting:

$$\Delta E_{nj} = \Delta E_{\text{rel}} + \Delta E_{\text{SO}} + \Delta E_{\text{D}} = \frac{\mu c^2 (Z\alpha)^4}{2 n^3}\left[\frac{3}{4n} - \frac{1}{j + \tfrac{1}{2}}\right], \qquad E_{nj} = E_n + \Delta E_{nj}$$

Because $\Delta E_{nj}$ depends only on $(n, j)$, states with the same $n$ and $j$ but different $l$ (such as $2s_{1/2}$ and $2p_{1/2}$, or $3p_{3/2}$ and $3d_{3/2}$) remain degenerate at this order—a degeneracy lifted in real atoms by the QED Lamb shift.

## 3. Eight Runnable Examples

### Example 1: Hydrogen $1s_{1/2}$ Fine Structure
```python
from schrodinger_solver import FineStructureEngine

fs = FineStructureEngine(Z=1, unit_system="atomic", use_reduced_mass=True)
st = fs.state(1, 0, "1/2")
print(f"1s_1/2: E_nr={st.non_relativistic_energy_ev:.6f} eV, Delta E_FS={st.total_shift_ev*1e6:.3f} ueV")
```

### Example 2: Compare $2p_{1/2}$ and $2p_{3/2}$ ($n = 2$ Fine-Structure Splitting)
```python
from schrodinger_solver import FineStructureEngine

fs = FineStructureEngine(Z=1, unit_system="si", use_reduced_mass=True)
split = fs.splitting(2, 1, "1/2", 2, 1, "3/2")
print(f"2p_3/2 - 2p_1/2 splitting: {split['delta_E_eV']*1e6:.3f} ueV ({split['frequency_GHz']:.4f} GHz)")
```

### Example 3: Spin-Orbit Energy Corrections & $\mathbf{L}\cdot\mathbf{S}$ Coupling
```python
from schrodinger_solver import FineStructureEngine

fs = FineStructureEngine(Z=1, unit_system="atomic")
for l, j in ((0, "1/2"), (1, "1/2"), (1, "3/2"), (2, "3/2"), (2, "5/2")):
    st = fs.state(3, l, j)
    print(f"{st.qn.spectroscopic_label}: Delta E_SO = {fs.constants.energy_to_ev(st.spin_orbit_shift)*1e6:+.3f} ueV")
```

### Example 4: Darwin Corrections ($s$-States vs. $p$-States)
```python
from schrodinger_solver import FineStructureEngine

fs = FineStructureEngine(Z=1, unit_system="atomic")
for n, l in ((1, 0), (2, 0), (2, 1), (3, 0)):
    st = fs.state(n, l, "1/2")
    print(f"{st.qn.spectroscopic_label}: Delta E_Darwin = {fs.constants.energy_to_ev(st.darwin_shift)*1e6:+.3f} ueV")
```

### Example 5: Compare Analytical vs. Numerical Radial FEM Corrections
```python
from schrodinger_solver import FineStructureEngine

fs = FineStructureEngine(Z=1, unit_system="atomic")
cmp = fs.compare_numerical(n=2, l=1, j="3/2", r_max=45.0, num_points=100)
print(f"2p_3/2 analytical={cmp.analytical_total_shift:.6e} Ha, numerical={cmp.numerical_total_shift:.6e} Ha, rel_err={cmp.total_shift_rel_error:.2e}")
```

### Example 6: Generate Fine-Structure Energy-Level & Breakdown Diagrams
```python
from schrodinger_solver import FineStructureEngine
from schrodinger.fine_structure.visualization import FineStructureVisualizationEngine

fs = FineStructureEngine(Z=1, unit_system="atomic")
viz = FineStructureVisualizationEngine()
sh2 = fs.shell(2)
f1, _ = viz.plot_shell_splitting(sh2, backend="matplotlib")
f2, _ = viz.plot_correction_breakdown(sh2.states, backend="matplotlib")
viz.export_figure(f1, "hydrogen_n2_fine_structure.png")
viz.export_figure(f2, "hydrogen_n2_term_breakdown.png")
```

### Example 7: Hydrogen-Like Ions ($\text{He}^+, \text{Li}^{2+}$) and $Z^4$ Scaling
```python
from schrodinger_solver import FineStructureEngine

for z, name in ((1, "H"), (2, "He+"), (3, "Li2+")):
    sh2 = FineStructureEngine(Z=z, use_reduced_mass=False).shell(2)
    print(f"{name} (Z={z}): n=2 splitting = {sh2.max_shell_splitting_ev*1e6:.2f} ueV ({sh2.max_shell_splitting_ghz:.3f} GHz)")
```

### Example 8: Compare Fine Structure with Zeeman Splitting (Milestone 32 Integration)
```python
from schrodinger_solver import FineStructureEngine

fs_si = FineStructureEngine(Z=1, unit_system="si", use_reduced_mass=True)
for b_tesla in (0.0, 0.02, 0.4, 2.0):
    res = fs_si.zeeman_subshell(n=2, l=1, field=b_tesla)
    print(f"B={b_tesla:4.2f} T -> regime={res.coupling_regime}, ratio={res.zeeman_to_fine_structure_ratio}")
```

## 4. Assumptions & Limitations (`v1.9.0`)
1. **Perturbative $O((Z\alpha)^4)$ Approximation:** Accurate for light and moderately charged ions ($Z\alpha \ll 1$); `check_validity()` warns when $Z\alpha \ge 0.25$ where higher-order Dirac $O((Z\alpha)^6)$ terms become non-negligible.
2. **Excluded Higher-Order Physics:** Does not include full 4-component Dirac spinor solutions, QED Lamb shift (which lifts $2s_{1/2}$ above $2p_{1/2}$ by $\sim 1.057\;\text{GHz}$), nuclear-spin hyperfine splitting, or finite-nuclear-size corrections.
