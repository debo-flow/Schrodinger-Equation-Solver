from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schrodinger.statistical.temperature_sweep import TemperatureSweepReport
from schrodinger.statistical.thermal_populations import ThermalPopulationReport
from schrodinger.statistical.quantum_statistics import QuantumStatisticsResult
from .config import BackendType, ColorScaleManager, PlotManager


class StatisticalMechanicsVisualizer:
    """
    Visualizes Milestone 19 thermodynamic curves over temperature (Z, ln Z, U, F,
    S, C_V, energy fluctuations), thermal occupation distributions, analytical vs.
    numerical comparisons, and Bose-Einstein / Fermi-Dirac distributions.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_thermodynamic_overview(
        self,
        sweep: TemperatureSweepReport,
        log_x: bool = False,
        analytical_overlay: Optional[Dict[str, np.ndarray]] = None,
        title: str = "Quantum Thermodynamic Properties vs. Temperature",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots a 2x2 grid of (U & F), Thermal Entropy S, Heat Capacity C_V, and ln Z."""
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        t = sweep.temperatures
        use_log_x = log_x and bool(np.all(t > 0.0))

        xlabel = cfg.axis_label("T", "temperature")

        if chosen_backend == "matplotlib":
            fig, axes = self.pm.figures.create_figure(
                cfg, nrows=2, ncols=2, figsize=(11.5, 8.0)
            )
            ax_uf, ax_s, ax_cv, ax_z = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

            ax_uf.plot(t, sweep.internal_energies, color="#1f77b4", linewidth=cfg.line_width, label="Internal Energy $U$")
            ax_uf.plot(t, sweep.helmholtz_free_energies, color="#9467bd", linestyle="--", linewidth=cfg.line_width, label="Free Energy $F$")
            if analytical_overlay and "internal_energy" in analytical_overlay:
                ax_uf.plot(t, analytical_overlay["internal_energy"], color="#111111", linestyle=":", linewidth=1.5, label="Analytical $U$")

            ax_s.plot(t, sweep.thermal_entropies, color="#2ca02c", linewidth=cfg.line_width, label="Thermal Entropy $S$")
            if analytical_overlay and "thermal_entropy" in analytical_overlay:
                ax_s.plot(t, analytical_overlay["thermal_entropy"], color="#111111", linestyle=":", linewidth=1.5, label="Analytical $S$")

            ax_cv.plot(t, sweep.heat_capacities, color="#d62728", linewidth=cfg.line_width, label="Heat Capacity $C_V$")
            ax_cv.plot(t, np.sqrt(np.maximum(sweep.energy_variances, 0.0)), color="#ff7f0e", linestyle="--", linewidth=1.5, label=r"Fluctuation $\Delta E$")
            if analytical_overlay and "heat_capacity" in analytical_overlay:
                ax_cv.plot(t, analytical_overlay["heat_capacity"], color="#111111", linestyle=":", linewidth=1.5, label="Analytical $C_V$")

            ax_z.plot(t, sweep.log_partition_functions, color="#17becf", linewidth=cfg.line_width, label=r"$\ln Z(T)$")

            specs = [
                (ax_uf, "Internal & Free Energy", cfg.axis_label("U, F", "energy")),
                (ax_s, "Thermal Entropy", cfg.axis_label("S", "entropy")),
                (ax_cv, "Heat Capacity & Fluctuations", cfg.axis_label("C_V, \\Delta E", "heat_capacity")),
                (ax_z, "Log-Partition Function", r"$\ln Z$")
            ]
            for ax, sub_t, ylab in specs:
                if use_log_x:
                    ax.set_xscale("log")
                self.pm.style_matplotlib_axis(ax, title=sub_t, xlabel=xlabel, ylabel=ylab)

            fig.suptitle(title, fontsize=cfg.title_fontsize + 1)
            fig.tight_layout()
        else:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=["Internal & Free Energy", "Thermal Entropy", "Heat Capacity & ΔE", "Log-Partition Function ln Z"]
            )
            fig.add_trace(go.Scatter(x=t, y=sweep.internal_energies, mode="lines", name="U(T)", line=dict(color="#1f77b4")), row=1, col=1)
            fig.add_trace(go.Scatter(x=t, y=sweep.helmholtz_free_energies, mode="lines", name="F(T)", line=dict(color="#9467bd", dash="dash")), row=1, col=1)
            fig.add_trace(go.Scatter(x=t, y=sweep.thermal_entropies, mode="lines", name="S(T)", line=dict(color="#2ca02c")), row=1, col=2)
            fig.add_trace(go.Scatter(x=t, y=sweep.heat_capacities, mode="lines", name="C_V(T)", line=dict(color="#d62728")), row=2, col=1)
            fig.add_trace(go.Scatter(x=t, y=np.sqrt(np.maximum(sweep.energy_variances, 0.0)), mode="lines", name="ΔE(T)", line=dict(color="#ff7f0e", dash="dash")), row=2, col=1)
            fig.add_trace(go.Scatter(x=t, y=sweep.log_partition_functions, mode="lines", name="ln Z(T)", line=dict(color="#17becf")), row=2, col=2)
            if use_log_x:
                fig.update_xaxes(type="log")
            fig.update_layout(title=title, template="plotly_white")

        return fig, {
            "temperatures": t,
            "internal_energies": sweep.internal_energies,
            "helmholtz_free_energies": sweep.helmholtz_free_energies,
            "thermal_entropies": sweep.thermal_entropies,
            "heat_capacities": sweep.heat_capacities,
            "energy_fluctuations": np.sqrt(np.maximum(sweep.energy_variances, 0.0)),
            "log_partition_functions": sweep.log_partition_functions,
            "log_x": use_log_x
        }

    def plot_thermal_populations(
        self,
        report: ThermalPopulationReport,
        max_levels: int = 12,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        k = min(int(max_levels), len(report.probabilities))
        e_sub = report.energies[:k]
        p_sub = report.probabilities[:k]
        labels = [f"n={i}\n(E={e_sub[i]:.2f})" for i in range(k)]
        plot_title = title if title is not None else f"Thermal Boltzmann Occupations (T={report.temperature:.3g}, β={report.beta:.3g})"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.bar(np.arange(k), p_sub, color="#1f77b4", alpha=0.88, label=f"Ground pop = {report.ground_state_probability:.4f}")
            ax.set_xticks(np.arange(k))
            ax.set_xticklabels(labels, fontsize=max(7, cfg.tick_fontsize - 2))
            ax.set_ylim(0.0, 1.08)
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel="Energy Level", ylabel="Occupation Probability $p_n$")
        else:
            fig = go.Figure(go.Bar(x=labels, y=p_sub, name=f"T={report.temperature:.3g}", marker_color="#1f77b4"))
            fig.update_yaxes(range=[0.0, 1.08])
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel="Energy Level", ylabel="Occupation Probability p_n")

        return fig, {"energies": e_sub, "probabilities": p_sub, "temperature": report.temperature}

    def plot_quantum_statistics(
        self,
        results: Sequence[QuantumStatisticsResult],
        show_classical_limit: bool = True,
        y_max: Optional[float] = 5.0,
        title: str = "Bose-Einstein & Fermi-Dirac Occupation Distributions",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not results:
            raise ValueError("results sequence cannot be empty.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        xlabel = cfg.axis_label("E", "energy")
        ylabel = r"Mean Occupation $\langle n(E) \rangle$" if cfg.use_latex_labels else "Mean Occupation <n(E)>"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, r in enumerate(results):
                col = ColorScaleManager.color_for_index(idx, cfg.palette)
                lbl = f"{r.statistics_type.replace('_', ' ').title()} (T={r.temperature:.2g}, μ={r.chemical_potential:.2g})"
                ax.plot(r.energies, r.occupations, color=col, linewidth=cfg.line_width, label=lbl)
                if show_classical_limit:
                    ax.plot(r.energies, r.classical_maxwell_boltzmann, color=col, linestyle=":", linewidth=1.2, alpha=0.75, label=f"Maxwell-Boltzmann (T={r.temperature:.2g})")
            if y_max is not None:
                ax.set_ylim(-0.05, y_max)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            for idx, r in enumerate(results):
                col = ColorScaleManager.color_for_index(idx, cfg.palette)
                lbl = f"{r.statistics_type.replace('_', ' ').title()} (T={r.temperature:.2g}, μ={r.chemical_potential:.2g})"
                fig.add_trace(go.Scatter(x=r.energies, y=r.occupations, mode="lines", name=lbl, line=dict(color=col)))
                if show_classical_limit:
                    fig.add_trace(go.Scatter(x=r.energies, y=r.classical_maxwell_boltzmann, mode="lines", name=f"Classical MB (T={r.temperature:.2g})", line=dict(color=col, dash="dot")))
            if y_max is not None:
                fig.update_yaxes(range=[-0.05, y_max])
            self.pm.apply_plotly_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "distributions": [
                {
                    "type": r.statistics_type,
                    "temperature": r.temperature,
                    "chemical_potential": r.chemical_potential,
                    "energies": r.energies,
                    "occupations": r.occupations
                }
                for r in results
            ]
        }
