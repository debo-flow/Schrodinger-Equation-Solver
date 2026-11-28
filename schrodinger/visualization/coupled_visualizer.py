from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schrodinger.numerical.grid import SpatialGrid
from schrodinger.coupled.coupled_potential import CoupledPotential
from schrodinger.coupled.multi_wavefunction import MultiComponentWavefunction
from schrodinger.coupled.coupled_solver import CoupledSolverResult
from schrodinger.coupled.coupled_evolution import CoupledEvolutionResult
from .config import BackendType, ColorScaleManager, PlotManager


class CoupledSystemVisualizer:
    """
    Visualizes Milestone 16 coupled-channel systems: multi-component wavefunctions,
    individual & total channel densities, coupling potential matrices, coupled
    energy spectra, and time-dependent channel population transfers.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_multi_component_state(
        self,
        state: MultiComponentWavefunction,
        layout: Literal["overlay", "subplots"] = "overlay",
        show_total_density: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = state.x
        densities = state.channel_probability_densities
        total_dens = state.total_probability_density
        pops = state.channel_populations
        labels = state.channel_labels

        plot_title = title if title is not None else f"Multi-Component State ({state.num_channels} channels, E={state.energy:.4f})"
        xlabel = cfg.axis_label("x", "position")
        ylabel = cfg.axis_label(r"|\psi_c(x)|^2", "density")

        if chosen_backend == "matplotlib":
            if layout == "subplots":
                fig, axes = self.pm.figures.create_figure(
                    cfg, nrows=state.num_channels, ncols=1, sharex=True,
                    figsize=(cfg.figure_size[0], max(3.5, 2.2 * state.num_channels))
                )
                axes_list = [axes] if state.num_channels == 1 else list(axes)
                for c, ax in enumerate(axes_list):
                    col = ColorScaleManager.color_for_index(c, cfg.palette)
                    ax.plot(x, densities[c], color=col, linewidth=cfg.line_width, label=f"{labels[c]} (P={pops[c]:.4f})")
                    ax.fill_between(x, 0.0, densities[c], color=col, alpha=0.2)
                    self.pm.style_matplotlib_axis(ax, title=plot_title if c == 0 else "", xlabel=xlabel if c == state.num_channels - 1 else "", ylabel=ylabel)
                fig.tight_layout()
            else:
                fig, ax = self.pm.figures.create_figure(cfg)
                for c in range(state.num_channels):
                    col = ColorScaleManager.color_for_index(c, cfg.palette)
                    ax.plot(x, densities[c], color=col, linewidth=cfg.line_width, label=f"{labels[c]} (P={pops[c]:.4f})")
                if show_total_density:
                    ax.plot(x, total_dens, color="#111111", linestyle="--", linewidth=cfg.line_width, label=r"Total $\sum_c |\psi_c(x)|^2$")
                self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            if layout == "subplots":
                fig = make_subplots(rows=state.num_channels, cols=1, shared_xaxes=True, subplot_titles=[f"{labels[c]} (P={pops[c]:.4f})" for c in range(state.num_channels)])
                for c in range(state.num_channels):
                    col = ColorScaleManager.color_for_index(c, cfg.palette)
                    fig.add_trace(go.Scatter(x=x, y=densities[c], mode="lines", fill="tozeroy", name=labels[c], line=dict(color=col)), row=c + 1, col=1)
                fig.update_layout(title=plot_title, template="plotly_white")
            else:
                fig = go.Figure()
                for c in range(state.num_channels):
                    col = ColorScaleManager.color_for_index(c, cfg.palette)
                    fig.add_trace(go.Scatter(x=x, y=densities[c], mode="lines", name=f"{labels[c]} (P={pops[c]:.4f})", line=dict(color=col)))
                if show_total_density:
                    fig.add_trace(go.Scatter(x=x, y=total_dens, mode="lines", name="Total Density", line=dict(color="#111111", dash="dash")))
                self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "num_channels": state.num_channels,
            "channel_labels": labels,
            "channel_populations": pops,
            "x": x,
            "channel_densities": densities,
            "total_density": total_dens
        }

    def plot_coupling_potentials(
        self,
        grid: SpatialGrid,
        coupled_potential: CoupledPotential,
        title: str = "Coupled Potential Matrix Elements V_ij(x)",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = grid.interior_points
        v_mat = coupled_potential(x)  # (N, N, M)
        n = coupled_potential.num_channels
        summary = coupled_potential.coupling_summary(x)

        xlabel = cfg.axis_label("x", "position")
        ylabel = cfg.axis_label("V_{ij}(x)", "potential")

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            trace_idx = 0
            for i in range(n):
                col = ColorScaleManager.color_for_index(trace_idx, cfg.palette)
                ax.plot(x, np.real(v_mat[i, i, :]), color=col, linewidth=cfg.line_width, label=f"$V_{{{i},{i}}}(x)$")
                trace_idx += 1
            for i in range(n):
                for j in range(i + 1, n):
                    col = ColorScaleManager.color_for_index(trace_idx, cfg.palette)
                    ax.plot(x, np.abs(v_mat[i, j, :]), color=col, linestyle="--", linewidth=cfg.line_width, label=f"$|V_{{{i},{j}}}(x)|$")
                    trace_idx += 1
            self.pm.style_matplotlib_axis(ax, title=f"{title} (max |V_ij|={summary['max_off_diagonal_magnitude']:.3g})", xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            trace_idx = 0
            for i in range(n):
                fig.add_trace(go.Scatter(x=x, y=np.real(v_mat[i, i, :]), mode="lines", name=f"V_{i},{i}(x)", line=dict(color=ColorScaleManager.color_for_index(trace_idx, cfg.palette))))
                trace_idx += 1
            for i in range(n):
                for j in range(i + 1, n):
                    fig.add_trace(go.Scatter(x=x, y=np.abs(v_mat[i, j, :]), mode="lines", name=f"|V_{i},{j}(x)|", line=dict(color=ColorScaleManager.color_for_index(trace_idx, cfg.palette), dash="dash")))
                    trace_idx += 1
            self.pm.apply_plotly_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)

        return fig, {"x": x, "v_matrix": v_mat, "coupling_summary": summary}

    def plot_channel_populations(
        self,
        solver_result: CoupledSolverResult,
        title: str = "Coupled Eigenstate Channel Populations",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        n_states = len(solver_result.eigenstates)
        n_ch = solver_result.num_channels
        labels = solver_result.eigenstates[0].channel_labels

        pop_mat = np.vstack([st.channel_populations for st in solver_result.eigenstates])  # (n_states, n_ch)
        state_names = [f"n={i}\n(E={solver_result.energies[i]:.3f})" for i in range(n_states)]

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            x_idx = np.arange(n_states)
            bottom = np.zeros(n_states)
            for c in range(n_ch):
                col = ColorScaleManager.color_for_index(c, cfg.palette)
                ax.bar(x_idx, pop_mat[:, c], bottom=bottom, color=col, label=labels[c], alpha=0.88)
                bottom += pop_mat[:, c]
            ax.set_xticks(x_idx)
            ax.set_xticklabels(state_names)
            ax.set_ylim(0.0, 1.08)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Coupled Eigenstate", ylabel="Channel Population $P_c$")
        else:
            fig = go.Figure()
            for c in range(n_ch):
                fig.add_trace(
                    go.Bar(x=state_names, y=pop_mat[:, c], name=labels[c], marker_color=ColorScaleManager.color_for_index(c, cfg.palette))
                )
            fig.update_layout(barmode="stack", yaxis_range=[0.0, 1.08])
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Coupled Eigenstate", ylabel="Channel Population")

        return fig, {
            "energies": solver_result.energies,
            "channel_labels": labels,
            "population_matrix": pop_mat
        }

    def plot_population_dynamics(
        self,
        evolution_result: CoupledEvolutionResult,
        title: str = "Time-Dependent Channel Population Transfer",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        traj = evolution_result.channel_trajectory
        t = traj.times
        pops = traj.populations_over_time
        labels = traj.channel_labels
        xlabel = cfg.axis_label("t", "time")
        ylabel = "Population $P_c(t)$" if cfg.use_latex_labels else "Population P_c(t)"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for c, lbl in enumerate(labels):
                ax.plot(t, pops[:, c], color=ColorScaleManager.color_for_index(c, cfg.palette), linewidth=cfg.line_width, label=lbl)
            ax.plot(t, traj.total_population_over_time, color="#111111", linestyle="--", linewidth=1.2, label=r"$\sum_c P_c(t)$")
            ax.set_ylim(-0.05, 1.08)
            self.pm.style_matplotlib_axis(ax, title=f"{title} (max err={traj.max_conservation_error:.1e})", xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            for c, lbl in enumerate(labels):
                fig.add_trace(go.Scatter(x=t, y=pops[:, c], mode="lines", name=lbl, line=dict(color=ColorScaleManager.color_for_index(c, cfg.palette))))
            fig.add_trace(go.Scatter(x=t, y=traj.total_population_over_time, mode="lines", name="Total", line=dict(color="#111111", dash="dash")))
            fig.update_yaxes(range=[-0.05, 1.08])
            self.pm.apply_plotly_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "times": t,
            "channel_labels": labels,
            "populations_over_time": pops,
            "total_population_over_time": traj.total_population_over_time,
            "max_conservation_error": traj.max_conservation_error
        }
