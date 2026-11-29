from typing import Any, Dict, Literal, Optional, Sequence, Tuple
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schrodinger.visualization.config import BackendType, ColorScaleManager, PlotManager
from .grid import Grid2D, Grid3D
from .potentials import MultiDimensionalPotential
from .wavefunction import Wavefunction2D, Wavefunction3D


class MultiDimensionalVisualizer:
    """
    Milestone 20-integrated visualizer for 2D and 3D quantum wavefunctions,
    probability densities, potential landscapes, orthogonal 3D slices, 3D surfaces,
    and Plotly 3D isosurfaces. Reuses `PlotManager` and `ScientificExportEngine`.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    # ------------------------------------------------------------------
    # 2D VISUALIZATIONS
    # ------------------------------------------------------------------
    def plot_2d_density_heatmap(
        self,
        wf: Wavefunction2D,
        component: Literal["density", "real", "imag", "abs"] = "density",
        show_contours: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x, y = wf.grid.axes[0].grid, wf.grid.axes[1].grid

        if component == "density":
            z = wf.probability_density
            cmap = ColorScaleManager.sequential_colormap(chosen)
            z_lim = (0.0, max(float(np.max(z)), 1e-12))
            cbar_lbl = r"$|\psi(x, y)|^2$"
        elif component == "real":
            z = np.real(wf.psi)
            cmap = ColorScaleManager.diverging_colormap(chosen)
            z_lim = ColorScaleManager.symmetric_limits(z)
            cbar_lbl = r"$\mathrm{Re}[\psi(x, y)]$"
        elif component == "imag":
            z = np.imag(wf.psi)
            cmap = ColorScaleManager.diverging_colormap(chosen)
            z_lim = ColorScaleManager.symmetric_limits(z)
            cbar_lbl = r"$\mathrm{Im}[\psi(x, y)]$"
        elif component == "abs":
            z = np.abs(wf.psi)
            cmap = ColorScaleManager.sequential_colormap(chosen)
            z_lim = (0.0, max(float(np.max(z)), 1e-12))
            cbar_lbl = r"$|\psi(x, y)|$"
        else:
            raise ValueError(f"Unsupported 2D component '{component}'.")

        plot_title = title if title is not None else f"2D Wavefunction ({component}) | E={wf.energy:.4f}"
        xlabel = cfg.axis_label("x", "position")
        ylabel = cfg.axis_label("y", "position")

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.imshow(
                z.T, origin="lower", aspect="auto",
                extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
                cmap=cmap, vmin=z_lim[0], vmax=z_lim[1]
            )
            fig.colorbar(im, ax=ax, label=cbar_lbl)
            if show_contours and float(np.ptp(z)) > 1e-12:
                ax.contour(x, y, z.T, levels=8, colors="white", alpha=0.45, linewidths=0.8)
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel, legend=False)
        else:
            trace = (
                go.Contour(x=x, y=y, z=z.T, colorscale=cmap, zmin=z_lim[0], zmax=z_lim[1], colorbar=dict(title=component))
                if show_contours
                else go.Heatmap(x=x, y=y, z=z.T, colorscale=cmap, zmin=z_lim[0], zmax=z_lim[1], colorbar=dict(title=component))
            )
            fig = go.Figure(data=[trace])
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "x": x,
            "y": y,
            "z": z,
            "component": component,
            "energy": wf.energy,
            "norm": wf.norm
        }

    def plot_2d_complex_components(
        self,
        wf: Wavefunction2D,
        title: str = "2D Complex Wavefunction Components",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Side-by-side panels of Re[psi], Im[psi], and |psi|^2."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x, y = wf.grid.axes[0].grid, wf.grid.axes[1].grid
        panels = [
            ("Re[ψ]", np.real(wf.psi), ColorScaleManager.diverging_colormap(chosen)),
            ("Im[ψ]", np.imag(wf.psi), ColorScaleManager.diverging_colormap(chosen)),
            ("|ψ|²", wf.probability_density, ColorScaleManager.sequential_colormap(chosen))
        ]

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_figure(cfg, nrows=1, ncols=3, figsize=(13.5, 4.2))
            for ax, (lbl, data, cmap) in zip(axes, panels):
                im = ax.imshow(
                    data.T, origin="lower", aspect="auto",
                    extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
                    cmap=cmap
                )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(lbl)
                ax.set_xlabel("x")
                ax.set_ylabel("y")
            fig.suptitle(title, fontsize=cfg.title_fontsize)
            fig.tight_layout()
        else:
            fig = make_subplots(rows=1, cols=3, subplot_titles=[p[0] for p in panels])
            for idx, (lbl, data, cmap) in enumerate(panels):
                fig.add_trace(go.Heatmap(x=x, y=y, z=data.T, colorscale=cmap, showscale=(idx == 2)), row=1, col=idx + 1)
            fig.update_layout(title=title, template="plotly_white")

        return fig, {"x": x, "y": y, "real": panels[0][1], "imag": panels[1][1], "density": panels[2][1]}

    def plot_2d_potential_landscape(
        self,
        grid: Grid2D,
        potential: MultiDimensionalPotential,
        surface_3d: bool = False,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x, y = grid.x, grid.y
        v_raw = potential.evaluate_on_grid(grid, interior_only=False)
        v_clean = np.where(np.isfinite(v_raw), v_raw, np.nan)
        plot_title = title if title is not None else f"2D Potential Landscape: {potential.__class__.__name__}"

        if chosen == "matplotlib":
            if surface_3d:
                import matplotlib.pyplot as plt
                fig = plt.figure(figsize=cfg.figure_size, dpi=cfg.dpi)
                self.pm.figures.register(fig)
                ax = fig.add_subplot(111, projection="3d")
                xm, ym = grid.coordinates(interior_only=False)
                ax.plot_surface(xm, ym, np.nan_to_num(v_clean, nan=0.0), cmap="viridis", edgecolor="none")
                ax.set_title(plot_title)
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_zlabel("V(x, y)")
            else:
                fig, ax = self.pm.figures.create_figure(cfg)
                im = ax.imshow(
                    v_clean.T, origin="lower", aspect="auto",
                    extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
                    cmap="viridis"
                )
                fig.colorbar(im, ax=ax, label="V(x, y)")
                self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel="x", ylabel="y", legend=False)
        else:
            if surface_3d:
                fig = go.Figure(data=[go.Surface(x=x, y=y, z=v_clean.T, colorscale="Viridis")])
                fig.update_layout(title=plot_title, template="plotly_white")
            else:
                fig = go.Figure(data=[go.Heatmap(x=x, y=y, z=v_clean.T, colorscale="Viridis")])
                self.pm.apply_plotly_layout(fig, title=plot_title, xlabel="x", ylabel="y")

        return fig, {"x": x, "y": y, "potential": v_clean, "has_infinities": bool(np.any(np.isinf(v_raw)))}

    def plot_2d_eigenstates_grid(
        self,
        wavefunctions: Sequence[Wavefunction2D],
        title: str = "2D Energy Eigenstates |ψ(x, y)|²",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not wavefunctions:
            raise ValueError("wavefunctions sequence cannot be empty.")
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        k = len(wavefunctions)
        ncols = min(3, k)
        nrows = int(np.ceil(k / ncols))

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_figure(cfg, nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.8 * nrows))
            ax_flat = np.atleast_1d(axes).ravel()
            for idx, wf in enumerate(wavefunctions):
                ax = ax_flat[idx]
                x, y = wf.grid.axes[0].grid, wf.grid.axes[1].grid
                ax.imshow(
                    wf.probability_density.T, origin="lower", aspect="auto",
                    extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
                    cmap="viridis"
                )
                ax.set_title(f"n={idx} (E={wf.energy:.4f})")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
            for idx in range(k, len(ax_flat)):
                ax_flat[idx].axis("off")
            fig.suptitle(title, fontsize=cfg.title_fontsize)
            fig.tight_layout()
        else:
            fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[f"n={i} (E={w.energy:.4f})" for i, w in enumerate(wavefunctions)])
            for idx, wf in enumerate(wavefunctions):
                r, c = divmod(idx, ncols)
                x, y = wf.grid.axes[0].grid, wf.grid.axes[1].grid
                fig.add_trace(go.Heatmap(x=x, y=y, z=wf.probability_density.T, colorscale="Viridis", showscale=False), row=r + 1, col=c + 1)
            fig.update_layout(title=title, template="plotly_white")

        return fig, {"energies": [wf.energy for wf in wavefunctions], "num_states": k}

    # ------------------------------------------------------------------
    # 3D VISUALIZATIONS
    # ------------------------------------------------------------------
    def plot_3d_slices(
        self,
        wf: Wavefunction3D,
        slice_indices: Optional[Tuple[int, int, int]] = None,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots orthogonal XY, XZ, and YZ probability-density slices through a 3D wavefunction."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        ix, iy, iz = slice_indices if slice_indices is not None else (wf.grid.shape[0] // 2, wf.grid.shape[1] // 2, wf.grid.shape[2] // 2)

        xy_a, xy_b, s_xy, z_val = wf.slice_2d("xy", index=iz, density=True)
        xz_a, xz_b, s_xz, y_val = wf.slice_2d("xz", index=iy, density=True)
        yz_a, yz_b, s_yz, x_val = wf.slice_2d("yz", index=ix, density=True)

        panels = [
            (f"XY Slice (z={z_val:.2f})", xy_a, xy_b, s_xy, "x", "y"),
            (f"XZ Slice (y={y_val:.2f})", xz_a, xz_b, s_xz, "x", "z"),
            (f"YZ Slice (x={x_val:.2f})", yz_a, yz_b, s_yz, "y", "z")
        ]
        plot_title = title if title is not None else f"3D Probability Density Orthogonal Slices | E={wf.energy:.4f}"

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_figure(cfg, nrows=1, ncols=3, figsize=(13.5, 4.2))
            for ax, (sub_t, a1, a2, sl, xl, yl) in zip(axes, panels):
                im = ax.imshow(
                    sl.T, origin="lower", aspect="auto",
                    extent=[float(a1[0]), float(a1[-1]), float(a2[0]), float(a2[-1])],
                    cmap="viridis"
                )
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(sub_t)
                ax.set_xlabel(xl)
                ax.set_ylabel(yl)
            fig.suptitle(plot_title, fontsize=cfg.title_fontsize)
            fig.tight_layout()
        else:
            fig = make_subplots(rows=1, cols=3, subplot_titles=[p[0] for p in panels])
            for idx, (sub_t, a1, a2, sl, xl, yl) in enumerate(panels):
                fig.add_trace(go.Heatmap(x=a1, y=a2, z=sl.T, colorscale="Viridis", showscale=(idx == 2)), row=1, col=idx + 1)
            fig.update_layout(title=plot_title, template="plotly_white")

        return fig, {
            "energy": wf.energy,
            "xy_slice": s_xy,
            "xz_slice": s_xz,
            "yz_slice": s_yz,
            "slice_coordinates": {"x": x_val, "y": y_val, "z": z_val}
        }

    def plot_3d_isosurface(
        self,
        wf: Wavefunction3D,
        isomin_fraction: float = 0.15,
        isomax_fraction: float = 0.85,
        surface_count: int = 4,
        title: Optional[str] = None
    ) -> Tuple[go.Figure, Dict[str, Any]]:
        """Builds an interactive Plotly 3D probability-density isosurface."""
        if not (0.0 < isomin_fraction < isomax_fraction <= 1.0):
            raise ValueError("Require 0 < isomin_fraction < isomax_fraction <= 1.")
        dens = wf.probability_density
        max_d = max(float(np.max(dens)), 1e-15)
        xm, ym, zm = wf.grid.coordinates(interior_only=False)

        plot_title = title if title is not None else f"3D Probability Density Isosurface | E={wf.energy:.4f}"
        fig = go.Figure(
            data=go.Isosurface(
                x=xm.ravel(),
                y=ym.ravel(),
                z=zm.ravel(),
                value=dens.ravel(),
                isomin=isomin_fraction * max_d,
                isomax=isomax_fraction * max_d,
                surface_count=int(surface_count),
                opacity=0.45,
                colorscale="Viridis",
                caps=dict(x_show=False, y_show=False, z_show=False)
            )
        )
        fig.update_layout(title=plot_title, template="plotly_white")

        return fig, {
            "max_density": max_d,
            "isomin": isomin_fraction * max_d,
            "isomax": isomax_fraction * max_d,
            "surface_count": int(surface_count)
        }
