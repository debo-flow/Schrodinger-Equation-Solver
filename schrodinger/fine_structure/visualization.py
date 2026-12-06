"""
Atomic Fine Structure Visualization Engine integrated directly with Milestone 20's
`PlotManager` (Matplotlib static & Plotly interactive + PNG/PDF/SVG/HTML export).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.magnetic.sweep import MagneticFieldSweepResult
from schrodinger.spin.states import format_half_integer
from schrodinger.visualization.config import BackendType, PlotManager
from .analytical import FineStructureShellReport, FineStructureStateResult


class FineStructureVisualizationEngine:
    """Visualizes fine-structure splittings, term breakdowns, and B-field fine-structure sweeps."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_shell_splitting(
        self,
        shell_report: FineStructureShellReport,
        use_micro_ev: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots uncorrected E_n vs. j-dependent fine-structure levels in shell n."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        scale = 1e6 if use_micro_ev else 1.0
        u_lbl = "μeV" if use_micro_ev else "eV"

        e_nr_ev = shell_report.states[0].non_relativistic_energy_ev
        shifts = [(st.corrected_energy_ev - e_nr_ev) * scale for st in shell_report.states]
        labels = [st.qn.spectroscopic_label for st in shell_report.states]
        ttl = title or f"Hydrogen-Like Shell n={shell_report.n} (Z={shell_report.Z}) Fine Structure Shifts"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.hlines(0.0, 0.05, 0.35, colors="#64748b", linewidth=2.6, label="Non-relativistic E_n")
            ax.text(0.20, 0.0, f"n={shell_report.n} (unperturbed)", ha="center", va="bottom", fontsize=9)
            for j_val, _, grp_labels, tot_deg in shell_report.j_level_groups:
                first_st = next(s for s in shell_report.states if s.qn.j == j_val)
                sh_val = (first_st.corrected_energy_ev - e_nr_ev) * scale
                ax.plot([0.35, 0.60], [0.0, sh_val], color="#94a3b8", linestyle="--", linewidth=1.1)
                ax.hlines(sh_val, 0.60, 0.95, colors="#2563eb", linewidth=2.8)
                ax.text(0.98, sh_val, f"{', '.join(grp_labels)} (j={format_half_integer(j_val)}, g={tot_deg})", va="center", fontsize=9)
            ax.set_xlim(0.0, 1.65)
            ax.set_xticks([])
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="", ylabel=f"Fine Structure Shift ΔE_nj [{u_lbl}]")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0.05, 0.35], y=[0.0, 0.0], mode="lines", name="Unperturbed E_n"))
            for j_val, _, grp_labels, tot_deg in shell_report.j_level_groups:
                first_st = next(s for s in shell_report.states if s.qn.j == j_val)
                sh_val = (first_st.corrected_energy_ev - e_nr_ev) * scale
                fig.add_trace(go.Scatter(
                    x=[0.60, 0.95], y=[sh_val, sh_val], mode="lines+text",
                    text=["", f"{', '.join(grp_labels)} (g={tot_deg})"],
                    textposition="middle right", name=f"j={format_half_integer(j_val)}"
                ))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="", ylabel=f"Shift ΔE_nj [{u_lbl}]")

        return fig, {"labels": labels, "shifts": shifts, "unit": u_lbl}

    def plot_correction_breakdown(
        self,
        states: Sequence[FineStructureStateResult],
        use_micro_ev: bool = True,
        title: str = "Fine Structure Term Decomposition (Relativistic, Spin-Orbit & Darwin)",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots grouped bar comparison of Delta E_rel, Delta E_SO, Delta E_Darwin, and Delta E_FS."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        scale = 1e6 if use_micro_ev else 1.0
        u_lbl = "μeV" if use_micro_ev else "eV"

        labels = [st.qn.spectroscopic_label for st in states]
        c_factor = [
            (st.total_shift_ev / st.combined_formula_shift) if abs(st.combined_formula_shift) > 0.0 else 0.0
            for st in states
        ]
        rel_vals = [st.relativistic_shift * cf * scale for st, cf in zip(states, c_factor)]
        so_vals = [st.spin_orbit_shift * cf * scale for st, cf in zip(states, c_factor)]
        dar_vals = [st.darwin_shift * cf * scale for st, cf in zip(states, c_factor)]
        tot_vals = [st.total_shift_ev * scale for st in states]

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            x = np.arange(len(labels))
            w = 0.20
            ax.bar(x - 1.5 * w, rel_vals, width=w, color="#2563eb", label=r"Relativistic $\Delta E_{\mathrm{rel}}$")
            ax.bar(x - 0.5 * w, so_vals, width=w, color="#dc2626", label=r"Spin-Orbit $\Delta E_{\mathrm{SO}}$")
            ax.bar(x + 0.5 * w, dar_vals, width=w, color="#16a34a", label=r"Darwin $\Delta E_{\mathrm{D}}$")
            ax.bar(x + 1.5 * w, tot_vals, width=w, color="#9333ea", label=r"Total $\Delta E_{\mathrm{FS}}$")
            ax.axhline(0.0, color="#64748b", linewidth=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Fine-Structure State", ylabel=f"Energy Shift [{u_lbl}]")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Bar(x=labels, y=rel_vals, name="Relativistic"))
            fig.add_trace(go.Bar(x=labels, y=so_vals, name="Spin-Orbit"))
            fig.add_trace(go.Bar(x=labels, y=dar_vals, name="Darwin"))
            fig.add_trace(go.Bar(x=labels, y=tot_vals, name="Total FS"))
            fig.update_layout(barmode="group")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="State", ylabel=f"Shift [{u_lbl}]")

        return fig, {
            "labels": labels,
            "relativistic": rel_vals,
            "spin_orbit": so_vals,
            "darwin": dar_vals,
            "total": tot_vals,
            "unit": u_lbl
        }

    def plot_fine_structure_zeeman_sweep(
        self,
        sweep_result: MagneticFieldSweepResult,
        use_micro_ev: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots magnetic-field-dependent fine-structure energy shifts relative to the unperturbed scalar energy."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        b_vals = sweep_result.field_magnitudes
        e0_ref = sweep_result.hamiltonian_config.unperturbed_energy
        raw_shifts = sweep_result.energies - e0_ref

        if sweep_result.constants.energy_unit_label == "J":
            from schrodinger.magnetic.constants import joules_to_ev
            ev_shifts = np.vectorize(joules_to_ev)(raw_shifts)
            y_vals = ev_shifts * (1e6 if use_micro_ev else 1.0)
            y_unit = "μeV" if use_micro_ev else "eV"
        elif sweep_result.constants.energy_unit_label == "Ha":
            from schrodinger.hydrogen.foundation import HARTREE_TO_EV
            y_vals = raw_shifts * HARTREE_TO_EV * (1e6 if use_micro_ev else 1.0)
            y_unit = "μeV" if use_micro_ev else "eV"
        else:
            y_vals = raw_shifts
            y_unit = sweep_result.constants.energy_unit_label

        b_unit = sweep_result.constants.field_unit_label
        ttl = title or f"Fine Structure + Zeeman Level Evolution (l={sweep_result.hamiltonian_config.l})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, lbl in enumerate(sweep_result.state_labels):
                ax.plot(b_vals, y_vals[:, idx], linewidth=cfg.line_width, label=lbl)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"Magnetic Field |B| [{b_unit}]", ylabel=f"Energy Shift [{y_unit}]")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for idx, lbl in enumerate(sweep_result.state_labels):
                fig.add_trace(go.Scatter(x=b_vals, y=y_vals[:, idx], mode="lines", name=lbl))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=f"|B| [{b_unit}]", ylabel=f"Shift [{y_unit}]")

        return fig, {"B": b_vals, "shifts": y_vals, "unit": y_unit}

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
