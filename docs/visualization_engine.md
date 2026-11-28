# Quantum Visualization & Interactive Scientific Analysis Engine

This document outlines the architecture, separation of concerns, physical-vs-visual scaling conventions, export formats, dashboard integration, and practical examples for `schrodinger.visualization` (`v0.20.0`).

## 1. Architectural Separation of Concerns
* **Zero Core Physics in Rendering:** All visualizers accept precomputed numerical data objects (`Wavefunction`, `ScatteringState`, `TimeEvolutionResult`, `MultiComponentWavefunction`, `DensityMatrix`, `TemperatureSweepReport`, etc.) and return a `(figure, plot_data_dict)` tuple.
* **Testable Plot Data:** Returning the exact `plot_data_dict` alongside the Matplotlib or Plotly figure guarantees that automated tests can validate plotted values independently from pixel rendering.
* **Physical Values vs. Visualization Scaling:** When overlaying wavefunctions $\psi_n(x)$ or densities $\vert{}\psi_n(x)\vert{}^2$ on a potential diagram $V(x)$ at energy baseline $E_n$, the plotted curve is:
  $$ y_{\text{plot}}(x) = E_n + s_{\text{vis}} \cdot f_n(x) $$
  The visualization scale factor $s_{\text{vis}}$ is explicitly annotated in the figure legend/subtitle and recorded separately from the physical energies $E_n$ in `plot_data["visualization_scale"]`. Solver outputs are never mutated.
* **Physical Infinities vs. Plotting Limits:** For potentials with infinite walls (such as `InfiniteSquareWell`), infinite values are masked out of the plotted line (`np.nan`), wall locations are rendered with distinct vertical boundary indicators, and the finite plotting ceiling is explicitly labeled as a visual limit.
* **Discontinuity Handling:** Step and rectangular barrier potentials insert `np.nan` breaks across large discrete jumps when `break_discontinuities=True` to avoid misleading sloped artifacts.

## 2. Backends & Export Capabilities
| Backend | Target Use | Export Formats |
| :--- | :--- | :--- |
| **Matplotlib (`"matplotlib"`)** | Publication-quality static plots, vector figures, offline animations | `.png`, `.svg`, `.pdf`, `.gif`, `.mp4` |
| **Plotly (`"plotly"`)** | Interactive zoom/hover inspection, frame sliders, web dashboard | `.html`, interactive JSON specs |
| **Data Export** | Reproducible downstream analysis | `.csv`, `.json` |

## 3. Practical Examples

### Example 1: Infinite Square Well & Harmonic Oscillator Eigenstates
```python
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.potentials import InfiniteSquareWell
from schrodinger.optimization import OptimizationEngine
from schrodinger.visualization import VisualizationEngine

viz = VisualizationEngine()
grid = SpatialGrid(0.0, 1.0, 250)
isw = InfiniteSquareWell(width=1.0, center=0.5)
res = OptimizationEngine().solve_system(grid, isw, num_eigenvalues=3)

fig, data = viz.eigenstates.plot_eigenstates_on_potential(grid, isw, res.wavefunctions, amplitude_scale=1.5)
viz.exporter.export_figure(fig, "isw_eigenstates.pdf")
viz.figures.close(fig)
```

### Example 2: Quantum Tunneling & Resonant Transmission
```python
import numpy as np
from schrodinger.potentials import BarrierPotential
from schrodinger.scattering import ScatteringEngine, ResonanceAnalyzer
from schrodinger.visualization import VisualizationEngine

viz = VisualizationEngine()
barrier = BarrierPotential(height=5.0, width=1.2, center=0.0)
state = ScatteringEngine().solve_scattering(barrier, energy=3.0)
fig_wave, _ = viz.scattering.plot_scattering_state(state, potential=barrier)

res_report = ResonanceAnalyzer().analyze_spectrum(barrier, energies=np.linspace(0.2, 12.0, 200))
fig_rt, _ = viz.scattering.plot_transmission_reflection(res_report)
```

### Example 3: Gaussian Wavepacket Animation (Precomputed Trajectory)
```python
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.potentials import FreeParticle
from schrodinger.wavepackets import GaussianWavepacketGenerator, WavepacketDynamicsAnalyzer
from schrodinger.visualization import VisualizationEngine

grid = SpatialGrid(-12.0, 12.0, 256)
wf0 = GaussianWavepacketGenerator.generate(grid, x0=-3.0, sigma=0.7, k0=2.5)
dyn = WavepacketDynamicsAnalyzer().simulate(grid, FreeParticle(), wf0, t_end=1.0, dt=5e-3, save_every=10)

viz = VisualizationEngine()
fig_anim, anim_obj, frame_data = viz.animations.animate_evolution(
    dyn.solver_result.evolution, potential=FreeParticle(), fps=20, backend="matplotlib"
)
```

### Example 4: Density Matrix Heatmap & Thermodynamic Temperature Sweep
```python
from schrodinger.quantum_info import EntanglementAnalyzer
from schrodinger.statistical import TemperatureSweepEngine
from schrodinger.visualization import VisualizationEngine

viz = VisualizationEngine()
bell = EntanglementAnalyzer.bell_state("phi+")
fig_dm, _ = viz.quantum_info.plot_density_matrix_heatmap(bell.density_matrix)

sweep = TemperatureSweepEngine.run_sweep([0.0, 1.0, 2.0, 3.0], t_min=0.1, t_max=10.0, num_points=40, scale="log")
fig_th, _ = viz.statistical.plot_thermodynamic_overview(sweep, log_x=True)
```

### Example 5: Interactive Scientific Dashboard
```python
from schrodinger.visualization import InteractiveAnalysisEngine

analysis = InteractiveAnalysisEngine()
dashboard = analysis.build_default_dashboard(backend="plotly")
dashboard.export_html("schrodinger_dashboard.html")
```
