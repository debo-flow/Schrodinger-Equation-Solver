"""
Quantum Scattering & Partial Wave Visualization Engine integrated directly with
Milestone 20's `PlotManager` (Matplotlib static/polar & Plotly interactive + export).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .analysis import ScatteringAnalysisResult
from .foundation import CrossSectionUnit
from .resonances import ResonanceScanResult


class ScatteringVisualizationEngine:
    """Visualizes partial waves, phase shifts, S-matrix, differential/total cross-sections, and resonances."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_partial_waves(
        self,
        result: ScatteringAnalysisResult,
        l_list: Optional[Sequence[int]] = None,
        reduced: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots partial-wave radial scattering functions u_l(r) or R_l(r) with matching radius marker."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        l_sel = list(l_list) if l_list is not None else list(range(min(4, result.l_max + 1)))
        l_unit = result.kinematics.constants.length_unit_label
        y_lbl = "Reduced Partial Wave u_l(r) = r R_l(r)" if reduced else "Radial Partial Wave R_l(r)"
        ttl = title or f"Partial Wave Radial Functions ({result.potential_name}, E={result.kinematics.energy:.3g})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for lv in l_sel:
                pw = result.partial_waves[lv]
                y = pw.u_l if reduced else pw.R_l
                ax.plot(pw.r_grid, y, linewidth=cfg.line_width, label=f"l={lv} (δ={pw.phase_shift:+.3f} rad)")
            ax.axvline(result.partial_waves[l_sel[0]].r_match, color="#64748b", linestyle="--", linewidth=1.2, label="R_match")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"Radius r [{l_unit}]", ylabel=y_lbl)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for lv in l_sel:
                pw = result.partial_waves[lv]
                y = pw.u_l if reduced else pw.R_l
                fig.add_trace(go.Scatter(x=pw.r_grid, y=y, mode="lines", name=f"l={lv} (δ={pw.phase_shift:+.3f})"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=f"Radius r [{l_unit}]", ylabel=y_lbl)

        return fig, {"l_plotted": l_sel}

    def plot_differential_cross_section(
        self,
        result: ScatteringAnalysisResult,
        num_angles: int = 181,
        unit: CrossSectionUnit = "native",
        polar: bool = False,
        log_scale: bool = False,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots differential cross-section d(sigma)/d(Omega) = |f(theta)|^2 (Cartesian or polar)."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        theta = np.linspace(0.0, np.pi, int(num_angles))
        ds = np.asarray(result.differential_cross_section(theta, unit=unit), dtype=np.float64)
        u_lbl = result.kinematics.constants.area_unit_label if unit == "native" else unit
        ttl = title or f"Differential Cross-Section dσ/dΩ ({result.potential_name}, E={result.kinematics.energy:.3g})"

        if chosen == "matplotlib":
            if polar:
                import matplotlib.pyplot as plt
                fig = plt.figure(figsize=cfg.figsize, dpi=cfg.dpi)
                ax = fig.add_subplot(111, projection="polar")
                ax.plot(theta, ds, color="#2563eb", linewidth=cfg.line_width)
                ax.plot(-theta, ds, color="#2563eb", linewidth=cfg.line_width)
                ax.set_title(ttl)
            else:
                fig, ax = self.pm.figures.create_figure(cfg)
                ax.plot(np.degrees(theta), ds, color="#2563eb", linewidth=cfg.line_width, label="dσ/dΩ")
                if log_scale:
                    ax.set_yscale("log")
                self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Scattering Angle θ [deg]", ylabel=f"dσ/dΩ [{u_lbl}/sr]")
        else:
            import plotly.graph_objects as go
            if polar:
                th_full = np.concatenate([np.degrees(theta), 360.0 - np.degrees(theta[::-1])])
                ds_full = np.concatenate([ds, ds[::-1]])
                fig = go.Figure(go.Scatterpolar(r=ds_full, theta=th_full, mode="lines", name="dσ/dΩ"))
                self.pm.apply_plotly_layout(fig, title=ttl, xlabel="", ylabel="")
            else:
                fig = go.Figure(go.Scatter(x=np.degrees(theta), y=ds, mode="lines", name="dσ/dΩ"))
                if log_scale:
                    fig.update_yaxes(type="log")
                self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Angle θ [deg]", ylabel=f"dσ/dΩ [{u_lbl}/sr]")

        return fig, {"theta": theta, "d_sigma_d_omega": ds, "unit": u_lbl}

    def plot_partial_wave_contributions(
        self,
        result: ScatteringAnalysisResult,
        unit: CrossSectionUnit = "native",
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Bar chart of partial-wave cross-sections sigma_l vs. angular momentum l."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        ls = [pw.l for pw in result.partial_waves]
        sigs = result.partial_wave_cross_sections(unit=unit)
        u_lbl = result.kinematics.constants.area_unit_label if unit == "native" else unit
        ttl = title or f"Partial Wave Cross-Section Breakdown (σ_tot = {result.total_cross_section(unit):.4g} {u_lbl})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.bar(ls, sigs, color="#2563eb", alpha=0.85)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Angular Momentum l", ylabel=f"Partial σ_l [{u_lbl}]", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(x=ls, y=sigs, name="σ_l"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="l", ylabel=f"σ_l [{u_lbl}]")

        return fig, {"l": ls, "sigma_l": sigs, "unit": u_lbl}

    def plot_s_matrix_argand(
        self,
        result: ScatteringAnalysisResult,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots S_l = exp(2i delta_l) on the complex unit circle (Argand diagram) for unitarity verification."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        phi = np.linspace(0.0, 2.0 * np.pi, 200)
        s_re = np.real(result.s_matrix.elements)
        s_im = np.imag(result.s_matrix.elements)
        ttl = title or f"Partial-Wave S-Matrix Unit Circle (max ||S_l|-1| = {result.s_matrix.max_unitarity_error:.1e})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(np.cos(phi), np.sin(phi), color="#94a3b8", linestyle="--", linewidth=1.2, label="|S| = 1 Unit Circle")
            ax.scatter(s_re, s_im, color="#dc2626", zorder=4, label="S_l")
            for lv, xr, yi in zip(result.s_matrix.l_values, s_re, s_im):
                if lv <= 5:
                    ax.annotate(f"l={lv}", (xr, yi), textcoords="offset points", xytext=(5, 4), fontsize=8)
            ax.set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Re(S_l)", ylabel="Im(S_l)")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=np.cos(phi), y=np.sin(phi), mode="lines", name="|S|=1"))
            fig.add_trace(go.Scatter(x=s_re, y=s_im, mode="markers+text", text=[f"l={lv}" for lv in result.s_matrix.l_values], name="S_l"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Re(S_l)", ylabel="Im(S_l)")

        return fig, {"S_re": s_re, "S_im": s_im}

    def plot_resonance_scan(
        self,
        scan_result: ResonanceScanResult,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots phase shift delta_l(E) and partial cross-section sigma_l(E) with detected resonance candidates."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        ttl = title or f"Phase Shift & Resonance Scan (l={scan_result.l}, {scan_result.potential_name})"

        if chosen == "matplotlib":
            fig, (ax1, ax2) = self.pm.figures.create_subplots(1, 2, cfg)
            ax1.plot(scan_result.energies, scan_result.phase_shifts_unwrapped, color="#2563eb", linewidth=cfg.line_width, label="δ_l(E)")
            ax2.plot(scan_result.energies, scan_result.partial_cross_sections, color="#dc2626", linewidth=cfg.line_width, label="σ_l(E)")
            for cand in scan_result.candidates:
                ax1.axvline(cand.resonance_energy, color="#16a34a", linestyle="--", linewidth=1.2)
                ax2.axvline(cand.resonance_energy, color="#16a34a", linestyle="--", linewidth=1.2,
                            label=f"E_R={cand.resonance_energy:.3f}, Γ={cand.width_gamma:.3f}")
            self.pm.style_matplotlib_axis(ax1, title=f"Unwrapped δ_{scan_result.l}(E)", xlabel="Energy E", ylabel="Phase Shift δ_l [rad]")
            self.pm.style_matplotlib_axis(ax2, title=f"Partial Cross-Section σ_{scan_result.l}(E)", xlabel="Energy E", ylabel="σ_l")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=scan_result.energies, y=scan_result.partial_cross_sections, mode="lines", name="σ_l(E)"))
            for cand in scan_result.candidates:
                fig.add_vline(x=cand.resonance_energy, line_dash="dash")
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Energy E", ylabel="σ_l(E)")

        return fig, {"num_candidates": len(scan_result.candidates)}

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
