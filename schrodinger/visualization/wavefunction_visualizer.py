from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy import integrate
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schrodinger.numerical.grid import SpatialGrid
from schrodinger.potentials.base import Potential
from schrodinger.wavefunctions.wavefunction import Wavefunction
from .config import BackendType, ColorScaleManager, PlotManager


WavefunctionComponent = Literal["real", "imag", "abs", "density", "complex"]


class WavefunctionVisualizer:
    """
    Visualizes real, imaginary, magnitude, complex-component, and probability
    density representations of normalized quantum wavefunctions.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    @staticmethod
    def extract_component(wf: Wavefunction, component: WavefunctionComponent) -> Dict[str, np.ndarray]:
        if component == "real":
            return {"real": np.real(wf.psi)}
        if component == "imag":
            return {"imag": np.imag(wf.psi)}
        if component == "abs":
            return {"abs": np.abs(wf.psi)}
        if component == "density":
            return {"density": wf.probability_density}
        if component == "complex":
            return {
                "real": np.real(wf.psi),
                "imag": np.imag(wf.psi),
                "abs": np.abs(wf.psi)
            }
        raise ValueError(
            f"Unsupported wavefunction component '{component}'. "
            "Expected 'real', 'imag', 'abs', 'density', or 'complex'."
        )

    def plot_wavefunction(
        self,
        wavefunctions: Sequence[Wavefunction],
        component: WavefunctionComponent = "real",
        labels: Optional[Sequence[str]] = None,
        x_range: Optional[Tuple[float, float]] = None,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots one or more Wavefunctions with energy and grid-resolution annotations."""
        if not wavefunctions:
            raise ValueError("wavefunctions sequence cannot be empty.")
        if x_range is not None and x_range[1] <= x_range[0]:
            raise ValueError(f"Invalid x_range {x_range}; x_max must exceed x_min.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config

        n_pts = len(wavefunctions[0].x)
        dx = float(wavefunctions[0].x[1] - wavefunctions[0].x[0]) if n_pts > 1 else 0.0
        state_labels = (
            list(labels)
            if labels is not None
            else [f"$\\psi_{i}(x)$ (E={wf.energy:.4f})" for i, wf in enumerate(wavefunctions)]
        )
        if len(state_labels) != len(wavefunctions):
            raise ValueError("labels length must match wavefunctions length.")

        series_data: List[Dict[str, Any]] = []
        for idx, (wf, lbl) in enumerate(zip(wavefunctions, state_labels)):
            comp_map = self.extract_component(wf, component)
            x_arr = wf.x
            if x_range is not None:
                mask = (x_arr >= x_range[0]) & (x_arr <= x_range[1])
                x_arr = x_arr[mask]
                comp_map = {k: v[mask] for k, v in comp_map.items()}
            series_data.append({
                "label": lbl,
                "energy": float(wf.energy),
                "x": x_arr,
                "components": comp_map
            })

        ylabel_map = {
            "real": cfg.axis_label(r"\mathrm{Re}[\psi(x)]", "position"),
            "imag": cfg.axis_label(r"\mathrm{Im}[\psi(x)]", "position"),
            "abs": cfg.axis_label(r"|\psi(x)|", "position"),
            "density": cfg.axis_label(r"|\psi(x)|^2", "density"),
            "complex": r"$\psi(x)$ components"
        }
        plot_title = title if title is not None else f"Quantum Wavefunction ({component}) | N={n_pts}, dx={dx:.4g}"
        xlabel = cfg.axis_label("x", "position")
        ylabel = ylabel_map[component]

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, item in enumerate(series_data):
                color = ColorScaleManager.color_for_index(idx, cfg.palette)
                x_raw = item["x"]
                if component == "complex":
                    x_p, re_p, im_p, abs_p = self.pm.decimate_arrays(
                        x_raw, item["components"]["real"], item["components"]["imag"], item["components"]["abs"]
                    )
                    ax.plot(x_p, re_p, color=color, linewidth=cfg.line_width, label=f"{item['label']} Re")
                    ax.plot(x_p, im_p, color=color, linewidth=cfg.line_width * 0.9, linestyle="--", label=f"{item['label']} Im")
                    ax.plot(x_p, abs_p, color=color, linewidth=cfg.line_width * 0.8, linestyle=":", label=f"{item['label']} |ψ|")
                else:
                    y_raw = item["components"][component]
                    x_p, y_p = self.pm.decimate_arrays(x_raw, y_raw)
                    ax.plot(x_p, y_p, color=color, linewidth=cfg.line_width, label=item["label"])
                    if component == "density":
                        ax.fill_between(x_p, 0.0, y_p, color=color, alpha=0.15)
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            for idx, item in enumerate(series_data):
                color = ColorScaleManager.color_for_index(idx, cfg.palette)
                x_raw = item["x"]
                if component == "complex":
                    x_p, re_p, im_p, abs_p = self.pm.decimate_arrays(
                        x_raw, item["components"]["real"], item["components"]["imag"], item["components"]["abs"]
                    )
                    fig.add_trace(go.Scatter(x=x_p, y=re_p, mode="lines", name=f"{item['label']} Re", line=dict(color=color)))
                    fig.add_trace(go.Scatter(x=x_p, y=im_p, mode="lines", name=f"{item['label']} Im", line=dict(color=color, dash="dash")))
                    fig.add_trace(go.Scatter(x=x_p, y=abs_p, mode="lines", name=f"{item['label']} |ψ|", line=dict(color=color, dash="dot")))
                else:
                    y_raw = item["components"][component]
                    x_p, y_p = self.pm.decimate_arrays(x_raw, y_raw)
                    fill = "tozeroy" if component == "density" else None
                    fig.add_trace(go.Scatter(x=x_p, y=y_p, mode="lines", fill=fill, name=item["label"], line=dict(color=color)))
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        plot_data = {
            "component": component,
            "grid_points": n_pts,
            "dx": dx,
            "series": series_data
        }
        return fig, plot_data


class ProbabilityDensityVisualizer:
    """
    Visualizes position probability densities |psi(x)|^2, cumulative distributions
    F(x) = integral_{x_min}^x |psi(x')|^2 dx', and highlighted spatial interval probabilities.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    @staticmethod
    def cumulative_distribution(x: np.ndarray, density: np.ndarray) -> np.ndarray:
        cdf = integrate.cumulative_trapezoid(density, x, initial=0.0)
        return np.asarray(cdf, dtype=np.float64)

    @staticmethod
    def interval_probability(x: np.ndarray, density: np.ndarray, interval: Tuple[float, float]) -> float:
        a, b = float(interval[0]), float(interval[1])
        if b <= a:
            raise ValueError(f"Interval upper bound ({b}) must exceed lower bound ({a}).")
        mask = (x >= a) & (x <= b)
        if np.sum(mask) < 2:
            return 0.0
        return float(integrate.simpson(y=density[mask], x=x[mask]))

    def plot_probability_analysis(
        self,
        wavefunctions: Sequence[Wavefunction],
        labels: Optional[Sequence[str]] = None,
        highlight_interval: Optional[Tuple[float, float]] = None,
        show_cumulative: bool = True,
        title: str = "Quantum Probability Density Analysis",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not wavefunctions:
            raise ValueError("wavefunctions sequence cannot be empty.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        state_labels = (
            list(labels)
            if labels is not None
            else [f"State {i} (E={wf.energy:.4f})" for i, wf in enumerate(wavefunctions)]
        )
        if len(state_labels) != len(wavefunctions):
            raise ValueError("labels length must match wavefunctions length.")

        entries: List[Dict[str, Any]] = []
        for wf, lbl in zip(wavefunctions, state_labels):
            dens = wf.probability_density
            norm_val = float(integrate.simpson(y=dens, x=wf.x))
            cdf = self.cumulative_distribution(wf.x, dens)
            int_prob = (
                self.interval_probability(wf.x, dens, highlight_interval)
                if highlight_interval is not None
                else None
            )
            entries.append({
                "label": lbl,
                "x": wf.x,
                "density": dens,
                "cumulative": cdf,
                "normalization_integral": norm_val,
                "interval_probability": int_prob
            })

        xlabel = cfg.axis_label("x", "position")
        ylabel_pdf = cfg.axis_label(r"|\psi(x)|^2", "density")
        ylabel_cdf = r"$F(x) = \int_{-\infty}^x |\psi(x')|^2 dx'$" if cfg.use_latex_labels else "CDF F(x)"

        if chosen_backend == "matplotlib":
            nrows = 2 if show_cumulative else 1
            fig, axes = self.pm.figures.create_figure(
                cfg, nrows=nrows, ncols=1, sharex=True,
                figsize=(cfg.figure_size[0], cfg.figure_size[1] * (1.35 if show_cumulative else 1.0))
            )
            ax_pdf = axes[0] if show_cumulative else axes
            ax_cdf = axes[1] if show_cumulative else None

            for idx, item in enumerate(entries):
                color = ColorScaleManager.color_for_index(idx, cfg.palette)
                x_p, d_p, c_p = self.pm.decimate_arrays(item["x"], item["density"], item["cumulative"])
                lbl_norm = f"{item['label']} (norm={item['normalization_integral']:.5f})"
                ax_pdf.plot(x_p, d_p, color=color, linewidth=cfg.line_width, label=lbl_norm)

                if highlight_interval is not None:
                    a, b = highlight_interval
                    mask = (item["x"] >= a) & (item["x"] <= b)
                    if np.any(mask):
                        ax_pdf.fill_between(
                            item["x"][mask], 0.0, item["density"][mask],
                            color=color, alpha=0.28,
                            label=f"P([{a:.2f}, {b:.2f}]) = {item['interval_probability']:.4f}"
                        )
                if ax_cdf is not None:
                    ax_cdf.plot(x_p, c_p, color=color, linewidth=cfg.line_width, label=item["label"])

            self.pm.style_matplotlib_axis(ax_pdf, title=title, xlabel="" if show_cumulative else xlabel, ylabel=ylabel_pdf)
            if ax_cdf is not None:
                ax_cdf.set_ylim(-0.02, 1.05)
                self.pm.style_matplotlib_axis(ax_cdf, title="Cumulative Probability Distribution", xlabel=xlabel, ylabel=ylabel_cdf)
            fig.tight_layout()
        else:
            rows = 2 if show_cumulative else 1
            fig = make_subplots(
                rows=rows, cols=1, shared_xaxes=True,
                subplot_titles=([title, "Cumulative Probability Distribution"] if show_cumulative else [title])
            )
            for idx, item in enumerate(entries):
                color = ColorScaleManager.color_for_index(idx, cfg.palette)
                x_p, d_p, c_p = self.pm.decimate_arrays(item["x"], item["density"], item["cumulative"])
                fig.add_trace(
                    go.Scatter(x=x_p, y=d_p, mode="lines", name=f"{item['label']} (norm={item['normalization_integral']:.5f})", line=dict(color=color)),
                    row=1, col=1
                )
                if highlight_interval is not None:
                    a, b = highlight_interval
                    mask = (item["x"] >= a) & (item["x"] <= b)
                    if np.any(mask):
                        fig.add_trace(
                            go.Scatter(
                                x=item["x"][mask], y=item["density"][mask], mode="lines", fill="tozeroy",
                                name=f"P([{a:.2f}, {b:.2f}])={item['interval_probability']:.4f}",
                                line=dict(color=color, width=0.5)
                            ),
                            row=1, col=1
                        )
                if show_cumulative:
                    fig.add_trace(
                        go.Scatter(x=x_p, y=c_p, mode="lines", name=f"{item['label']} CDF", line=dict(color=color, dash="dash")),
                        row=2, col=1
                    )
            fig.update_xaxes(title_text=xlabel, row=rows, col=1)
            fig.update_yaxes(title_text=ylabel_pdf, row=1, col=1)
            if show_cumulative:
                fig.update_yaxes(title_text=ylabel_cdf, row=2, col=1)
            fig.update_layout(template="plotly_white")

        return fig, {
            "highlight_interval": highlight_interval,
            "states": entries
        }


class EnergyEigenstateVisualizer:
    """
    Overlays energy levels E_n and scaled eigenfunctions/densities on potential curves V(x).
    Strictly separates physical eigenvalues E_n from the visualization-only `amplitude_scale`.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_eigenstates_on_potential(
        self,
        grid: SpatialGrid,
        potential: Potential,
        wavefunctions: Sequence[Wavefunction],
        state_indices: Optional[Sequence[int]] = None,
        amplitude_scale: Optional[float] = None,
        show_probability_density: bool = False,
        show_energy_differences: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not wavefunctions:
            raise ValueError("wavefunctions sequence cannot be empty.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config

        selected = list(range(len(wavefunctions))) if state_indices is None else [int(i) for i in state_indices]
        if any(i < 0 or i >= len(wavefunctions) for i in selected):
            raise IndexError("state_indices contains an out-of-range index.")

        selected_wfs = [wavefunctions[i] for i in selected]
        energies = np.array([wf.energy for wf in selected_wfs], dtype=np.float64)
        energy_diffs = np.diff(energies) if len(energies) > 1 else np.array([], dtype=np.float64)

        # Compute visualization-only scale factor (never alters physical energies)
        if amplitude_scale is not None:
            if amplitude_scale <= 0:
                raise ValueError("amplitude_scale must be strictly positive.")
            vis_scale = float(amplitude_scale)
        else:
            min_gap = float(np.min(energy_diffs[energy_diffs > 1e-9])) if np.any(energy_diffs > 1e-9) else max(1.0, abs(energies[0]))
            max_amp = max(
                float(np.max(wf.probability_density if show_probability_density else np.abs(wf.psi)))
                for wf in selected_wfs
            )
            vis_scale = float(0.4 * min_gap / max(max_amp, 1e-12))

        x = grid.grid
        v_raw = np.asarray(potential(x), dtype=np.float64)
        finite_v = v_raw[np.isfinite(v_raw)]
        v_min = float(np.min(finite_v)) if finite_v.size > 0 else float(np.min(energies))
        e_span = max(float(np.max(energies) - v_min), 1.0)
        y_top = float(np.max(energies) + 0.35 * e_span)
        y_bot = float(min(v_min, np.min(energies)) - 0.1 * e_span)

        v_display = np.where(np.isfinite(v_raw) & (v_raw <= y_top * 1.5), v_raw, np.nan)
        has_inf_walls = bool(np.any(np.isinf(v_raw)))

        overlays: List[Dict[str, Any]] = []
        for idx_pos, (orig_idx, wf) in enumerate(zip(selected, selected_wfs)):
            curve = wf.probability_density if show_probability_density else np.real(wf.psi)
            plotted_y = wf.energy + vis_scale * curve
            overlays.append({
                "state_index": orig_idx,
                "is_ground_state": (orig_idx == 0),
                "physical_energy": float(wf.energy),
                "visualization_scale": vis_scale,
                "plotted_y": plotted_y
            })

        plot_title = (
            title
            if title is not None
            else f"Energy Eigenstates on {potential.__class__.__name__} (visual scale={vis_scale:.3g})"
        )
        xlabel = cfg.axis_label("x", "position")
        ylabel = cfg.axis_label("E, V(x)", "energy")

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            x_p, v_p = self.pm.decimate_arrays(x, v_display)
            ax.plot(x_p, v_p, color="#222222", linewidth=cfg.line_width + 0.5, label="$V(x)$")

            if has_inf_walls:
                inf_indices = np.where(np.isinf(v_raw))[0]
                if inf_indices.size > 0:
                    ax.axvline(x[0], color="#444444", linestyle=":", linewidth=1.4, label=r"$V \to \infty$ wall")
                    ax.axvline(x[-1], color="#444444", linestyle=":", linewidth=1.4)

            for pos, ov in enumerate(overlays):
                color = "#d62728" if ov["is_ground_state"] else ColorScaleManager.color_for_index(pos + 1, cfg.palette)
                role = "Ground" if ov["is_ground_state"] else f"Excited n={ov['state_index']}"
                ax.axhline(ov["physical_energy"], color=color, linestyle="--", linewidth=0.9, alpha=0.65)
                x_s, y_s = self.pm.decimate_arrays(x, ov["plotted_y"])
                ax.plot(x_s, y_s, color=color, linewidth=cfg.line_width, label=f"{role}: E={ov['physical_energy']:.4f}")

            if show_energy_differences and len(energy_diffs) > 0:
                diff_txt = ", ".join(f"ΔE_{i+1},{i}={d:.4f}" for i, d in enumerate(energy_diffs[:4]))
                ax.text(
                    0.02, 0.97, diff_txt, transform=ax.transAxes,
                    va="top", ha="left", fontsize=cfg.legend_fontsize,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc")
                )

            ax.set_ylim(y_bot, y_top)
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            x_p, v_p = self.pm.decimate_arrays(x, v_display)
            fig.add_trace(go.Scatter(x=x_p, y=v_p, mode="lines", name="V(x)", line=dict(color="#222222", width=2.5)))

            for pos, ov in enumerate(overlays):
                color = "#d62728" if ov["is_ground_state"] else ColorScaleManager.color_for_index(pos + 1, cfg.palette)
                role = "Ground" if ov["is_ground_state"] else f"Excited n={ov['state_index']}"
                fig.add_hline(y=ov["physical_energy"], line_dash="dash", line_color=color, opacity=0.5)
                x_s, y_s = self.pm.decimate_arrays(x, ov["plotted_y"])
                fig.add_trace(
                    go.Scatter(x=x_s, y=y_s, mode="lines", name=f"{role} (E={ov['physical_energy']:.4f})", line=dict(color=color))
                )
            fig.update_yaxes(range=[y_bot, y_top])
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "potential_name": potential.__class__.__name__,
            "x": x,
            "potential_values": v_display,
            "has_infinite_walls": has_inf_walls,
            "physical_energies": energies,
            "energy_differences": energy_diffs,
            "visualization_scale": vis_scale,
            "show_probability_density": show_probability_density,
            "overlays": overlays
        }
