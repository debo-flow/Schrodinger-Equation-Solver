"""
Decoupled Boundary Condition & Absorbing Layer Visualization Engine integrated
directly with Milestone 20's `PlotManager` (Matplotlib and Plotly).
Clearly shades absorbing layers separately from the physical domain of interest.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .absorbing import AbsorberLike, ComplexAbsorbingPotential, PMLBoundary
from .dynamics import OpenBoundaryTDSEResult
from .analysis import BoundaryReflectionReport, CAPParameterSweepReport


class BoundaryVisualizer:
    """Plots absorbing profiles, open-domain wavepacket absorption, probability balance, and comparisons."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_absorber_profile(
        self,
        absorber: AbsorberLike,
        num_points: int = 300,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if absorber is None:
            raise ValueError("absorber must be a ComplexAbsorbingPotential or PMLBoundary.")
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        dom = absorber.domain
        x = np.linspace(dom.total_x_min, dom.total_x_max, int(num_points))

        if isinstance(absorber, ComplexAbsorbingPotential):
            y = absorber.evaluate_W(x)
            y_label = r"CAP Strength $W(x)$"
            ttl = title or f"Complex Absorbing Potential Profile ({absorber.profile.profile_type.value})"
        else:
            y = absorber.evaluate_sigma(x)
            y_label = r"PML Stretch Profile $\sigma(x)$"
            ttl = title or f"Schrödinger PML Stretching Profile (θ={absorber.config.stretching_angle:.2f} rad)"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            if dom.left_absorber_width > 0:
                ax.axvspan(dom.total_x_min, dom.physical_x_min, color="#f97316", alpha=0.16, label="Left Absorbing Layer")
            if dom.right_absorber_width > 0:
                ax.axvspan(dom.physical_x_max, dom.total_x_max, color="#f97316", alpha=0.16, label="Right Absorbing Layer")
            ax.plot(x, y, color="#dc2626", linewidth=cfg.line_width, label=y_label)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Position $x$", ylabel=y_label)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", name=y_label))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Position x", ylabel=y_label)

        return fig, {"x": x, "profile": y, "physical_domain": (dom.physical_x_min, dom.physical_x_max)}

    def plot_probability_accounting(
        self,
        result: OpenBoundaryTDSEResult,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots remaining, physical-domain, absorbed probability, and balance error vs. time."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        t = result.times
        ttl = title or f"Probability Accounting ({result.absorber_type})"

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(2, 1, cfg)
            axes[0].plot(t, result.remaining_probability, color="#2563eb", linewidth=2.0, label="Remaining $P_{\\mathrm{rem}}(t)$")
            axes[0].plot(t, result.physical_probability, "--", color="#16a34a", linewidth=1.8, label="Physical Domain $P_{\\mathrm{phys}}(t)$")
            axes[0].plot(t, result.absorbed_probability, color="#dc2626", linewidth=2.0, label="Absorbed $P_{\\mathrm{abs}}(t)$")
            axes[0].plot(t, result.remaining_probability + result.absorbed_probability, ":", color="#0f172a", label="$P_{\\mathrm{rem}} + P_{\\mathrm{abs}}$")
            self.pm.style_matplotlib_axis(axes[0], title=ttl, xlabel="Time $t$", ylabel="Probability")

            axes[1].semilogy(t, np.maximum(result.probability_balance_error, 1e-16), color="#9333ea", label="Balance Error")
            self.pm.style_matplotlib_axis(axes[1], title="Discrete Probability Balance Error", xlabel="Time $t$", ylabel="$|P_{\\mathrm{rem}}+P_{\\mathrm{abs}}-P_0|$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t, y=result.remaining_probability, name="Remaining P(t)"))
            fig.add_trace(go.Scatter(x=t, y=result.physical_probability, name="Physical P(t)"))
            fig.add_trace(go.Scatter(x=t, y=result.absorbed_probability, name="Absorbed P(t)"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Time t", ylabel="Probability")

        return fig, {"times": t, "remaining": result.remaining_probability, "absorbed": result.absorbed_probability}

    def plot_wavepacket_snapshots(
        self,
        result: OpenBoundaryTDSEResult,
        snapshot_indices: Optional[Sequence[int]] = None,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots wavepacket |psi(x, t)|^2 approaching and entering the shaded absorbing region."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = result.grid.x
        dom = result.domain
        n_t = result.times.size
        idxs = list(snapshot_indices) if snapshot_indices is not None else [0, n_t // 3, (2 * n_t) // 3, n_t - 1]
        ttl = title or f"Wavepacket Boundary Interaction ({result.absorber_type})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            if dom.left_absorber_width > 0:
                ax.axvspan(dom.total_x_min, dom.physical_x_min, color="#f97316", alpha=0.14, label="Absorbing Layer")
            if dom.right_absorber_width > 0:
                ax.axvspan(dom.physical_x_max, dom.total_x_max, color="#f97316", alpha=0.14)
            for idx in sorted(set(i for i in idxs if 0 <= i < n_t)):
                ax.plot(x, np.abs(result.states[idx]) ** 2, linewidth=1.8, label=f"t = {result.times[idx]:.2f}")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Position $x$", ylabel=r"$|\psi(x, t)|^2$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for idx in sorted(set(i for i in idxs if 0 <= i < n_t)):
                fig.add_trace(go.Scatter(x=x, y=np.abs(result.states[idx]) ** 2, name=f"t = {result.times[idx]:.2f}"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Position x", ylabel="|psi(x, t)|^2")

        return fig, {"x": x, "snapshot_indices": idxs}

    def plot_reflection_comparison(
        self,
        reports: Sequence[BoundaryReflectionReport],
        title: str = "Boundary Reflection Comparison",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        labels = [r.label for r in reports]
        refls = [max(r.free_reference_l2_reflection, 1e-16) for r in reports]

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.bar(labels, refls, color="#2563eb", alpha=0.85)
            ax.set_yscale("log")
            ax.tick_params(axis="x", rotation=18)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Boundary Treatment", ylabel="Artificial Reflection (log)", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(x=labels, y=refls, name="Artificial Reflection"))
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Boundary Treatment", ylabel="Artificial Reflection (log)")

        return fig, {"labels": labels, "reflections": refls}

    def plot_cap_parameter_sweep(
        self,
        sweep_report: CAPParameterSweepReport,
        title: str = "CAP Parameter Trade-Off: Reflection vs. Strength",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        groups: Dict[str, List[Tuple[float, float]]] = {}
        for p in sweep_report.points:
            key = f"{p.profile_type} (W={p.absorber_width})"
            groups.setdefault(key, []).append((p.strength, max(p.reflection_error, 1e-16)))

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for key, pairs in groups.items():
                pairs.sort(key=lambda t: t[0])
                ax.loglog([p[0] for p in pairs], [p[1] for p in pairs], marker="o", linewidth=cfg.line_width, label=key)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=r"CAP Strength $\eta$", ylabel="Artificial Reflection (log)")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for key, pairs in groups.items():
                pairs.sort(key=lambda t: t[0])
                fig.add_trace(go.Scatter(x=[p[0] for p in pairs], y=[p[1] for p in pairs], mode="lines+markers", name=key))
            fig.update_xaxes(type="log")
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="CAP Strength", ylabel="Artificial Reflection")

        return fig, {"groups": groups}
