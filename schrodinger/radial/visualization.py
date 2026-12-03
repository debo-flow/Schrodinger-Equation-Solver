"""
Decoupled Radial & Spherical Harmonic Visualization Engine integrated directly
with Milestone 20's `PlotManager` (Matplotlib and Plotly).
"""

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .angular import AngularMomentumState, SphericalHarmonicEngine
from .grid import RadialGrid
from .hamiltonian import FullWavefunction3D, RadialPotentialLike
from .solvers import RadialEigenvalueResult
from .analysis import CentralPotentialAnalyzer


class RadialVisualizationEngine:
    """Visualizes central/effective potentials, u(r)/R(r)/P(r), Y_l^m(theta, phi), 3D slices, and l-spectra."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_effective_potentials(
        self,
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l_values: Sequence[int] = (0, 1, 2),
        y_limits: Optional[Tuple[float, float]] = None,
        title: str = "Effective Radial Potential $V_{\\mathrm{eff}}(r) = V(r) + \\hbar^2 l(l+1)/(2mr^2)$",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        profiles: Dict[int, Any] = {}

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for l_val in l_values:
                prof = CentralPotentialAnalyzer.effective_potential_profile(radial_grid, potential, l=l_val)
                profiles[l_val] = prof.v_effective
                ax.plot(prof.r, prof.v_effective, linewidth=cfg.line_width, label=f"$l = {l_val}$")
            if y_limits is not None:
                ax.set_ylim(*y_limits)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Radius $r$", ylabel="$V_{\\mathrm{eff}}(r)$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for l_val in l_values:
                prof = CentralPotentialAnalyzer.effective_potential_profile(radial_grid, potential, l=l_val)
                profiles[l_val] = prof.v_effective
                fig.add_trace(go.Scatter(x=prof.r, y=prof.v_effective, mode="lines", name=f"l = {l_val}"))
            if y_limits is not None:
                fig.update_yaxes(range=list(y_limits))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Radius r", ylabel="V_eff(r)")

        return fig, {"l_values": list(l_values), "profiles": profiles}

    def plot_radial_states(
        self,
        result: RadialEigenvalueResult,
        mode: str = "probability",
        max_states: int = 3,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Plots radial states in one of three modes:
          - 'probability': P(r) = |u(r)|^2 = r^2 |R(r)|^2
          - 'reduced':     u(r) = r R(r)
          - 'physical':    R(r) = u(r) / r
        """
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        wfs = result.wavefunctions[:max_states]
        y_lbl = {"$P(r) = r^2|R(r)|^2 = |u(r)|^2$" if mode == "probability" else ("$u(r) = rR(r)$" if mode == "reduced" else "$R(r)$")}
        y_label = next(iter(y_lbl))
        ttl = title or f"Radial States ($l={result.l}$, {result.discretization})"

        curves: Dict[int, np.ndarray] = {}
        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for wf in wfs:
                r = wf.r_coordinates
                y = wf.radial_probability_density if mode == "probability" else (np.real(wf.u) if mode == "reduced" else np.real(wf.R))
                curves[wf.n_r] = y
                ax.plot(r, y, linewidth=cfg.line_width, label=f"$n_r={wf.n_r}$ (E={wf.energy:.4f})")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Radius $r$", ylabel=y_label)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for wf in wfs:
                r = wf.r_coordinates
                y = wf.radial_probability_density if mode == "probability" else (np.real(wf.u) if mode == "reduced" else np.real(wf.R))
                curves[wf.n_r] = y
                fig.add_trace(go.Scatter(x=r, y=y, mode="lines", name=f"n_r={wf.n_r} (E={wf.energy:.4f})"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Radius r", ylabel=mode)

        return fig, {"curves": curves, "l": result.l}

    def plot_spherical_harmonic(
        self,
        l: int,
        m: int,
        n_theta: int = 50,
        n_phi: int = 80,
        projection: str = "3d",
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Visualizes angular probability density |Y_l^m(theta, phi)|^2 in 3D or 2D (theta, phi)."""
        st = AngularMomentumState(l=l, m=m)
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        th = np.linspace(0.0, np.pi, int(n_theta))
        ph = np.linspace(0.0, 2.0 * np.pi, int(n_phi))
        tt, pp = np.meshgrid(th, ph, indexing="ij")
        dens = SphericalHarmonicEngine.angular_probability_density(st.l, st.m, tt, pp)
        ttl = title or f"Angular Probability Density $|Y_{{{st.l}}}^{{{st.m}}}(\\theta, \\phi)|^2$"

        if chosen == "matplotlib":
            if projection == "3d":
                import matplotlib.pyplot as plt
                fig = plt.figure(figsize=cfg.figsize, dpi=cfg.dpi)
                ax = fig.add_subplot(111, projection="3d")
                xx = dens * np.sin(tt) * np.cos(pp)
                yy = dens * np.sin(tt) * np.sin(pp)
                zz = dens * np.cos(tt)
                ax.plot_surface(xx, yy, zz, cmap="viridis", linewidth=0, antialiased=True)
                ax.set_title(ttl)
            else:
                fig, ax = self.pm.figures.create_figure(cfg)
                im = ax.pcolormesh(pp, tt, dens, shading="auto", cmap="viridis")
                fig.colorbar(im, ax=ax, label=r"$|Y_l^m|^2$")
                self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=r"$\phi$", ylabel=r"$\theta$", legend=False)
        else:
            import plotly.graph_objects as go
            xx = dens * np.sin(tt) * np.cos(pp)
            yy = dens * np.sin(tt) * np.sin(pp)
            zz = dens * np.cos(tt)
            fig = go.Figure(go.Surface(x=xx, y=yy, z=zz, surfacecolor=dens, colorscale="Viridis"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="y")

        return fig, {"l": st.l, "m": st.m, "max_density": float(np.max(dens))}

    def plot_full_3d_slice(
        self,
        full_state: FullWavefunction3D,
        extent: Optional[float] = None,
        grid_n: int = 80,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots the xz-plane (y = 0) slice of full 3D density |Psi_{nlm}(x, 0, z)|^2."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        lim = float(extent) if extent is not None else min(full_state.radial.radial_grid.r_max, 15.0)
        xs = np.linspace(-lim, lim, int(grid_n))
        zs = np.linspace(-lim, lim, int(grid_n))
        xx, zz = np.meshgrid(xs, zs, indexing="xy")
        yy = np.zeros_like(xx)
        psi_slice = full_state.evaluate_cartesian(xx, yy, zz)
        dens = np.abs(psi_slice) ** 2
        ttl = title or f"3D Orbital Slice $|\\Psi(x, 0, z)|^2$ ($n_r={full_state.radial.n_r}, l={full_state.l}, m={full_state.m}$)"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.pcolormesh(xx, zz, dens, shading="auto", cmap="inferno")
            fig.colorbar(im, ax=ax, label=r"$|\Psi|^2$")
            ax.set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="$x$", ylabel="$z$", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Heatmap(x=xs, y=zs, z=dens, colorscale="Inferno"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="z")

        return fig, {"x": xs, "z": zs, "density": dens}

    def plot_angular_momentum_spectrum(
        self,
        channel_results: Dict[int, RadialEigenvalueResult],
        title: str = "Energy Levels Across Orbital Angular Momentum Channels $l$",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        l_sorted = sorted(channel_results.keys())
        labels = [AngularMomentumState(l=lv).spectroscopic_symbol + f" (l={lv})" for lv in l_sorted]

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, lv in enumerate(l_sorted):
                for e_val in channel_results[lv].energies:
                    ax.hlines(float(e_val), idx - 0.3, idx + 0.3, colors="#2563eb", linewidth=2.5)
            ax.set_xticks(range(len(l_sorted)))
            ax.set_xticklabels(labels)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Angular Momentum Channel", ylabel="Energy $E_{n_r, l}$", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for idx, lv in enumerate(l_sorted):
                fig.add_trace(go.Scatter(
                    x=[labels[idx]] * len(channel_results[lv].energies),
                    y=channel_results[lv].energies,
                    mode="markers",
                    name=labels[idx]
                ))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Channel", ylabel="Energy")

        return fig, {"channels": {lv: channel_results[lv].energies.tolist() for lv in l_sorted}}
