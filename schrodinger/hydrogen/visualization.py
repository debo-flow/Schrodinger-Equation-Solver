"""
Hydrogen Atom & Atomic Orbital Visualization Engine integrated directly with
Milestone 20's `PlotManager` (Matplotlib static & Plotly interactive + export).

All 2D/3D visualizations explicitly depict quantum probability density |Psi|^2,
radial probability density P(r) = r^2 |R(r)|^2, or signed wavefunction amplitude
(never classical electron trajectories).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .energies import EnergyUnit, HydrogenEnergyEngine
from .foundation import HydrogenPhysicsConstants
from .orbitals import AtomicOrbital, HydrogenProbabilityAnalyzer
from .quantum_numbers import HydrogenDegeneracyAnalyzer, HydrogenQuantumNumbers
from .wavefunctions import HydrogenRadialWavefunction


class HydrogenVisualizationEngine:
    """Visualizes hydrogen energy diagrams, radial functions, P(r), 2D orbital slices, and 3D densities."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_energy_levels(
        self,
        constants: HydrogenPhysicsConstants,
        n_max: int = 5,
        unit: EnergyUnit = "ev",
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots hydrogenic energy-level diagram with orbital (n^2) and spin-orbital (2n^2) degeneracy labels."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        eng = HydrogenEnergyEngine(constants)
        levels = [eng.level(n) for n in range(1, int(n_max) + 1)]
        energies = [eng.energy(lv.n, unit=unit) for lv in levels]
        u_lbl = "eV" if unit == "ev" else ("Ha" if unit == "hartree" else ("J" if unit == "joules" else constants.energy_unit_label))
        ttl = title or f"Hydrogen-Like Energy Levels (Z = {constants.Z}, n = 1..{n_max})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for lv, e_v in zip(levels, energies):
                ax.hlines(e_v, 0.2, 0.8, colors="#2563eb", linewidth=2.6)
                ax.text(0.84, e_v, f"n={lv.n}  (g={lv.orbital_degeneracy}, 2n²={lv.spin_orbital_degeneracy})", va="center", fontsize=9)
            ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.2, label="Ionization Continuum (E = 0)")
            ax.set_xlim(0.0, 1.45)
            ax.set_xticks([])
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="", ylabel=f"Energy E_n [{u_lbl}]")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for lv, e_v in zip(levels, energies):
                fig.add_trace(go.Scatter(
                    x=[0.2, 0.8], y=[e_v, e_v], mode="lines+text",
                    text=["", f"n={lv.n} (g={lv.orbital_degeneracy}, 2n²={lv.spin_orbital_degeneracy})"],
                    textposition="middle right", name=f"n={lv.n}"
                ))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="", ylabel=f"Energy [{u_lbl}]")

        return fig, {"n": [lv.n for lv in levels], "energies": energies, "unit": u_lbl}

    def plot_radial_wavefunctions(
        self,
        orbitals: Sequence[AtomicOrbital],
        r_max: Optional[float] = None,
        reduced: bool = False,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots physical radial wavefunctions R_{nl}(r) or reduced u_{nl}(r) = r R_{nl}(r)."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        max_n = max(o.qn.n for o in orbitals)
        c0 = orbitals[0].constants
        r_lim = float(r_max) if r_max is not None else (3.2 * (max_n ** 2) + 4.0) * c0.bohr_radius_mu / float(c0.Z)
        r_grid = np.linspace(0.0, r_lim, 400)
        y_lbl = "u_{nl}(r) = r R_{nl}(r)" if reduced else "R_{nl}(r)"
        ttl = title or ("Reduced Radial Wavefunctions u_{nl}(r)" if reduced else "Hydrogen Radial Wavefunctions R_{nl}(r)")

        curves: Dict[str, np.ndarray] = {}
        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for orb in orbitals:
                y = np.asarray(orb.radial.evaluate_u(r_grid) if reduced else orb.radial.evaluate_R(r_grid))
                curves[orb.qn.subshell_label] = y
                ax.plot(r_grid, y, linewidth=cfg.line_width, label=orb.qn.subshell_label)
            ax.axhline(0.0, color="#94a3b8", linewidth=0.9, linestyle="--")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"Radius r [{c0.length_unit_label}]", ylabel=y_lbl)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for orb in orbitals:
                y = np.asarray(orb.radial.evaluate_u(r_grid) if reduced else orb.radial.evaluate_R(r_grid))
                curves[orb.qn.subshell_label] = y
                fig.add_trace(go.Scatter(x=r_grid, y=y, mode="lines", name=orb.qn.subshell_label))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=f"Radius r [{c0.length_unit_label}]", ylabel=y_lbl)

        return fig, {"r": r_grid, "curves": curves}

    def plot_radial_probability(
        self,
        orbitals: Sequence[AtomicOrbital],
        r_max: Optional[float] = None,
        shade_interval: Optional[Tuple[float, float]] = None,
        title: str = "Radial Probability Distribution $P_{nl}(r) = r^2 |R_{nl}(r)|^2$",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots P_{nl}(r) = r^2 |R_{nl}(r)|^2 with optional shaded probability region [r1, r2]."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        max_n = max(o.qn.n for o in orbitals)
        c0 = orbitals[0].constants
        r_lim = float(r_max) if r_max is not None else (3.5 * (max_n ** 2) + 5.0) * c0.bohr_radius_mu / float(c0.Z)
        r_grid = np.linspace(0.0, r_lim, 450)

        curves: Dict[str, np.ndarray] = {}
        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, orb in enumerate(orbitals):
                p_vals = np.asarray(orb.radial_probability(r_grid), dtype=np.float64)
                r_mp, _ = HydrogenProbabilityAnalyzer.most_probable_radius(orb.radial)
                curves[orb.qn.subshell_label] = p_vals
                ax.plot(r_grid, p_vals, linewidth=cfg.line_width, label=f"{orb.qn.subshell_label} (r_mp={r_mp:.2f})")
                if idx == 0 and shade_interval is not None:
                    r1, r2 = shade_interval
                    mask = (r_grid >= r1) & (r_grid <= r2)
                    p_in = HydrogenProbabilityAnalyzer.probability_between(orb.radial, r1, r2)
                    ax.fill_between(r_grid[mask], 0.0, p_vals[mask], alpha=0.25, label=f"P([{r1:.1f}, {r2:.1f}]) = {p_in:.3f}")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=f"Radius r [{c0.length_unit_label}]", ylabel=r"$P_{nl}(r) = r^2 |R_{nl}(r)|^2$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for orb in orbitals:
                p_vals = np.asarray(orb.radial_probability(r_grid), dtype=np.float64)
                curves[orb.qn.subshell_label] = p_vals
                fig.add_trace(go.Scatter(x=r_grid, y=p_vals, mode="lines", name=orb.qn.subshell_label))
            self.pm.apply_plotly_layout(fig, title=title, xlabel=f"Radius r [{c0.length_unit_label}]", ylabel="P(r) = r^2 |R(r)|^2")

        return fig, {"r": r_grid, "curves": curves}

    def plot_orbital_2d_slice(
        self,
        orbital: AtomicOrbital,
        plane: str = "xz",
        extent: Optional[float] = None,
        grid_n: int = 100,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots a 2D planar cross-section of 3D probability density |Psi(x, y, z)|^2 (plane='xz' or 'xy')."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        c = orbital.constants
        lim = float(extent) if extent is not None else (3.0 * (orbital.qn.n ** 2) + 4.0) * c.bohr_radius_mu / float(c.Z)
        u = np.linspace(-lim, lim, int(grid_n))
        v = np.linspace(-lim, lim, int(grid_n))
        uu, vv = np.meshgrid(u, v, indexing="xy")
        zeros = np.zeros_like(uu)

        if plane.lower() == "xy":
            psi = orbital.evaluate_cartesian(uu, vv, zeros)
            x_lbl, y_lbl = f"x [{c.length_unit_label}]", f"y [{c.length_unit_label}]"
        else:
            psi = orbital.evaluate_cartesian(uu, zeros, vv)
            x_lbl, y_lbl = f"x [{c.length_unit_label}]", f"z [{c.length_unit_label}]"

        dens = np.abs(psi) ** 2
        ttl = title or f"Orbital Probability Density |Ψ|² ({orbital.name}, {plane.lower()}-plane)"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.pcolormesh(uu, vv, dens, shading="auto", cmap="inferno")
            fig.colorbar(im, ax=ax, label=r"$|\Psi|^2$")
            ax.set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=x_lbl, ylabel=y_lbl, legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Heatmap(x=u, y=v, z=dens, colorscale="Inferno"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=x_lbl, ylabel=y_lbl)

        return fig, {"u": u, "v": v, "density": dens}

    def plot_angular_distribution(
        self,
        orbital: AtomicOrbital,
        n_theta: int = 50,
        n_phi: int = 80,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots 3D angular probability density |Angular(theta, phi)|^2 (works for both complex & real orbitals)."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        th = np.linspace(0.0, np.pi, int(n_theta))
        ph = np.linspace(0.0, 2.0 * np.pi, int(n_phi))
        tt, pp = np.meshgrid(th, ph, indexing="ij")
        ang_dens = np.abs(np.asarray(orbital.evaluate_angular(tt, pp))) ** 2
        xx = ang_dens * np.sin(tt) * np.cos(pp)
        yy = ang_dens * np.sin(tt) * np.sin(pp)
        zz = ang_dens * np.cos(tt)
        ttl = title or f"Angular Probability Density ({orbital.name})"

        if chosen == "matplotlib":
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=cfg.figsize, dpi=cfg.dpi)
            ax = fig.add_subplot(111, projection="3d")
            ax.plot_surface(xx, yy, zz, cmap="viridis", linewidth=0, antialiased=True)
            ax.set_title(ttl)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Surface(x=xx, y=yy, z=zz, surfacecolor=ang_dens, colorscale="Viridis"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="y")

        return fig, {"max_angular_density": float(np.max(ang_dens))}

    def plot_orbital_3d_isosurface(
        self,
        orbital: AtomicOrbital,
        extent: Optional[float] = None,
        grid_n: int = 28,
        isovalue_fraction: float = 0.15,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        3D probability density |Psi(x, y, z)|^2 representation:
          - Plotly: smooth 3D volumetric isosurface of |Psi|^2
          - Matplotlib: 3D probability-density threshold cloud of |Psi|^2
        """
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        c = orbital.constants
        lim = float(extent) if extent is not None else (2.5 * (orbital.qn.n ** 2) + 3.0) * c.bohr_radius_mu / float(c.Z)
        pts = np.linspace(-lim, lim, int(grid_n))
        xx, yy, zz = np.meshgrid(pts, pts, pts, indexing="ij")
        dens = np.abs(orbital.evaluate_cartesian(xx, yy, zz)) ** 2
        d_max = float(np.max(dens))
        iso = float(isovalue_fraction) * d_max
        ttl = title or f"3D Probability Density |Ψ|² ({orbital.name}, iso={isovalue_fraction:.0%} max)"

        if chosen == "plotly":
            import plotly.graph_objects as go
            fig = go.Figure(go.Isosurface(
                x=xx.ravel(), y=yy.ravel(), z=zz.ravel(), value=dens.ravel(),
                isomin=iso, isomax=d_max, surface_count=2, opacity=0.45, colorscale="Inferno"
            ))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="y")
        else:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=cfg.figsize, dpi=cfg.dpi)
            ax = fig.add_subplot(111, projection="3d")
            mask = dens >= iso
            ax.scatter(xx[mask], yy[mask], zz[mask], c=dens[mask], cmap="inferno", s=8, alpha=0.55)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            ax.set_title(ttl)

        return fig, {"max_density_3d": d_max, "isovalue": iso}

    @staticmethod
    def export_figure(fig: Any, filepath: Union[str, Path], dpi: int = 150) -> Path:
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(fig, "savefig"):
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
        elif hasattr(fig, "write_html"):
            fig.write_html(str(out))
        else:
            raise TypeError(f"Unsupported figure type for export: {type(fig)}.")
        return out
