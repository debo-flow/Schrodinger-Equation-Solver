from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schrodinger.potentials.base import Potential
from schrodinger.scattering.scattering_states import ScatteringState
from schrodinger.scattering.tunneling_engine import TunnelingSweepResult
from schrodinger.scattering.resonance_analysis import ResonanceAnalysisReport
from .config import BackendType, ColorScaleManager, PlotManager


class ScatteringVisualizer:
    """
    Visualizes Milestone 13 stationary scattering states (incident, reflected,
    transmitted waves, total density, and barrier overlay), transmission/reflection
    spectra R(E), T(E), resonant transmission peaks, and parameter sweeps.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_scattering_state(
        self,
        state: ScatteringState,
        potential: Optional[Potential] = None,
        show_components: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = state.x
        cons_err = abs((state.reflection + state.transmission) - 1.0)

        plot_title = (
            title
            if title is not None
            else (
                f"Quantum Scattering (E={state.energy:.3f}) | "
                f"T={state.transmission:.4f}, R={state.reflection:.4f}, |R+T-1|={cons_err:.1e}"
            )
        )
        xlabel = cfg.axis_label("x", "position")
        ylabel = r"Wave Amplitude / $|\psi(x)|^2$" if cfg.use_latex_labels else "Amplitude / Density"

        v_vals = np.asarray(potential(x), dtype=np.float64) if potential is not None else None
        left_mask = x <= state.x_left
        right_mask = x >= state.x_right

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(x, state.probability_density, color="#1f77b4", linewidth=cfg.line_width, label=r"$|\psi(x)|^2$")
            ax.plot(x, np.real(state.psi), color="#2ca02c", linewidth=cfg.line_width * 0.85, alpha=0.8, label=r"$\mathrm{Re}[\psi(x)]$")

            if show_components:
                if np.any(left_mask):
                    ax.plot(x[left_mask], np.real(state.incident_wave[left_mask]), color="#ff7f0e", linestyle="--", linewidth=1.2, label=r"$\mathrm{Re}[\psi_{\mathrm{inc}}]$")
                    ax.plot(x[left_mask], np.real(state.reflected_wave[left_mask]), color="#d62728", linestyle=":", linewidth=1.2, label=r"$\mathrm{Re}[\psi_{\mathrm{ref}}]$")
                if np.any(right_mask):
                    ax.plot(x[right_mask], np.real(state.transmitted_wave[right_mask]), color="#9467bd", linestyle="-.", linewidth=1.2, label=r"$\mathrm{Re}[\psi_{\mathrm{trans}}]$")

            if v_vals is not None:
                ax2 = ax.twinx()
                ax2.fill_between(x, np.min(v_vals), v_vals, color="#888888", alpha=0.2, label="Potential V(x)")
                ax2.plot(x, v_vals, color="#444444", linewidth=1.2)
                ax2.axhline(state.energy, color="#000000", linestyle="--", linewidth=0.9, alpha=0.6)
                ax2.set_ylabel(cfg.axis_label("V(x), E", "energy"), fontsize=cfg.label_fontsize)

            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = make_subplots(specs=[[{"secondary_y": (v_vals is not None)}]])
            fig.add_trace(go.Scatter(x=x, y=state.probability_density, mode="lines", name="|ψ(x)|²", line=dict(color="#1f77b4")), secondary_y=False)
            fig.add_trace(go.Scatter(x=x, y=np.real(state.psi), mode="lines", name="Re[ψ(x)]", line=dict(color="#2ca02c")), secondary_y=False)
            if show_components:
                if np.any(left_mask):
                    fig.add_trace(go.Scatter(x=x[left_mask], y=np.real(state.incident_wave[left_mask]), mode="lines", name="Re[ψ_inc]", line=dict(dash="dash", color="#ff7f0e")), secondary_y=False)
                    fig.add_trace(go.Scatter(x=x[left_mask], y=np.real(state.reflected_wave[left_mask]), mode="lines", name="Re[ψ_ref]", line=dict(dash="dot", color="#d62728")), secondary_y=False)
                if np.any(right_mask):
                    fig.add_trace(go.Scatter(x=x[right_mask], y=np.real(state.transmitted_wave[right_mask]), mode="lines", name="Re[ψ_trans]", line=dict(dash="dashdot", color="#9467bd")), secondary_y=False)
            if v_vals is not None:
                fig.add_trace(go.Scatter(x=x, y=v_vals, mode="lines", fill="tozeroy", name="V(x)", line=dict(color="#555555"), opacity=0.35), secondary_y=True)
                fig.update_yaxes(title_text=cfg.axis_label("V(x)", "energy"), secondary_y=True)
            fig.update_xaxes(title_text=xlabel)
            fig.update_yaxes(title_text=ylabel, secondary_y=False)
            fig.update_layout(title=plot_title, template="plotly_white")

        return fig, {
            "energy": state.energy,
            "transmission": state.transmission,
            "reflection": state.reflection,
            "conservation_error": cons_err,
            "x": x,
            "probability_density": state.probability_density,
            "potential": v_vals
        }

    def plot_transmission_reflection(
        self,
        data_source: Union[TunnelingSweepResult, ResonanceAnalysisReport],
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots T and R curves across energy, barrier width, or barrier height with resonances."""
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config

        if isinstance(data_source, ResonanceAnalysisReport):
            param_name = "energy"
            param_vals = data_source.energies
            t_vals = data_source.transmissions
            r_vals = data_source.reflections
            resonances = data_source.resonances
            max_cons_err = data_source.max_conservation_error
        else:
            param_name = data_source.parameter_name
            param_vals = data_source.parameter_values
            t_vals = data_source.transmissions
            r_vals = data_source.reflections
            resonances = []
            max_cons_err = float(np.max(data_source.conservation_errors))

        prob_sum = t_vals + r_vals
        plot_title = (
            title
            if title is not None
            else f"Transmission & Reflection vs {param_name} (max |R+T-1|={max_cons_err:.1e})"
        )
        xlabel = param_name.replace("_", " ").title()
        ylabel = "Probability"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(param_vals, t_vals, color="#1f77b4", linewidth=cfg.line_width, label="Transmission $T$")
            ax.plot(param_vals, r_vals, color="#d62728", linewidth=cfg.line_width, label="Reflection $R$")
            ax.plot(param_vals, prob_sum, color="#2ca02c", linestyle="--", linewidth=1.2, label="$R + T$")

            if resonances:
                res_e = [r.energy for r in resonances]
                res_t = [r.transmission for r in resonances]
                ax.scatter(res_e, res_t, color="#ff7f0e", s=55, zorder=5, label=f"Resonances ({len(resonances)})")

            ax.set_ylim(-0.05, 1.08)
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=param_vals, y=t_vals, mode="lines", name="Transmission T", line=dict(color="#1f77b4")))
            fig.add_trace(go.Scatter(x=param_vals, y=r_vals, mode="lines", name="Reflection R", line=dict(color="#d62728")))
            fig.add_trace(go.Scatter(x=param_vals, y=prob_sum, mode="lines", name="R + T", line=dict(color="#2ca02c", dash="dash")))
            if resonances:
                fig.add_trace(
                    go.Scatter(
                        x=[r.energy for r in resonances],
                        y=[r.transmission for r in resonances],
                        mode="markers",
                        name="Resonances",
                        marker=dict(color="#ff7f0e", size=9)
                    )
                )
            fig.update_yaxes(range=[-0.05, 1.08])
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "parameter_name": param_name,
            "parameter_values": param_vals,
            "transmissions": t_vals,
            "reflections": r_vals,
            "probability_sum": prob_sum,
            "max_conservation_error": max_cons_err,
            "resonance_energies": [r.energy for r in resonances]
        }

    def compare_sweeps(
        self,
        sweeps: Sequence[TunnelingSweepResult],
        labels: Sequence[str],
        quantity: str = "transmission",
        title: str = "Tunneling Configuration Comparison",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not sweeps or len(sweeps) != len(labels):
            raise ValueError("sweeps and labels must be non-empty sequences of equal length.")
        if quantity not in ("transmission", "reflection"):
            raise ValueError("quantity must be 'transmission' or 'reflection'.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        xlabel = sweeps[0].parameter_name.replace("_", " ").title()
        ylabel = quantity.title() + " Probability"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, (sw, lbl) in enumerate(zip(sweeps, labels)):
                y = sw.transmissions if quantity == "transmission" else sw.reflections
                ax.plot(sw.parameter_values, y, color=ColorScaleManager.color_for_index(idx, cfg.palette), linewidth=cfg.line_width, label=lbl)
            ax.set_ylim(-0.05, 1.08)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            for idx, (sw, lbl) in enumerate(zip(sweeps, labels)):
                y = sw.transmissions if quantity == "transmission" else sw.reflections
                fig.add_trace(
                    go.Scatter(x=sw.parameter_values, y=y, mode="lines", name=lbl, line=dict(color=ColorScaleManager.color_for_index(idx, cfg.palette)))
                )
            fig.update_yaxes(range=[-0.05, 1.08])
            self.pm.apply_plotly_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "quantity": quantity,
            "labels": list(labels),
            "series": [
                {
                    "label": lbl,
                    "x": sw.parameter_values,
                    "y": sw.transmissions if quantity == "transmission" else sw.reflections
                }
                for sw, lbl in zip(sweeps, labels)
            ]
        }
