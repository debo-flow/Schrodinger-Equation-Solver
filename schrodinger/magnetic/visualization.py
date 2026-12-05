"""
Decoupled Zeeman & Magnetic Field Visualization Engine integrated directly
with Milestone 20's `PlotManager` (Matplotlib static & Plotly interactive + export).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .constants import joules_to_ev
from .regimes import (
    IntermediateFieldResult,
    StrongFieldZeemanResult,
    WeakFieldZeemanResult
)
from .sweep import MagneticFieldSweepResult
from .transitions import DipoleTransitionResult, Polarization


_POL_COLORS = {
    Polarization.PI: "#2563eb",
    Polarization.SIGMA_PLUS: "#dc2626",
    Polarization.SIGMA_MINUS: "#16a34a"
}


class ZeemanVisualizationEngine:
    """Visualizes Zeeman splittings, B-field sweeps, transition spectra, and state compositions."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    @staticmethod
    def _scale_energy(values: np.ndarray, unit_label: str, use_ev: bool) -> Tuple[np.ndarray, str]:
        if use_ev and unit_label == "J":
            return np.asarray([joules_to_ev(float(v)) for v in np.ravel(values)], dtype=np.float64).reshape(values.shape), "eV"
        return np.asarray(values, dtype=np.float64), unit_label

    def plot_field_sweep(
        self,
        sweep_result: MagneticFieldSweepResult,
        show_shifts_only: bool = False,
        use_ev: bool = False,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots tracked Zeeman energy levels (or energy shifts) versus magnetic field |B|."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        b_vals = sweep_result.field_magnitudes
        raw_y = sweep_result.energy_shifts if show_shifts_only else sweep_result.energies
        y_vals, e_unit = self._scale_energy(raw_y, sweep_result.constants.energy_unit_label, use_ev)
        b_unit = sweep_result.constants.field_unit_label
        y_lbl = f"Energy Shift ΔE [{e_unit}]" if show_shifts_only else f"Energy E [{e_unit}]"
        ttl = title or f"Zeeman Level Evolution ({sweep_result.hamiltonian_config.model} model)"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, lbl in enumerate(sweep_result.state_labels):
                ax.plot(b_vals, y_vals[:, idx], linewidth=cfg.line_width, label=lbl)
            if sweep_result.sweep_config.spacing == "log":
                ax.set_xscale("log")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"Magnetic Field |B| [{b_unit}]", ylabel=y_lbl)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for idx, lbl in enumerate(sweep_result.state_labels):
                fig.add_trace(go.Scatter(x=b_vals, y=y_vals[:, idx], mode="lines", name=lbl))
            if sweep_result.sweep_config.spacing == "log":
                fig.update_xaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=f"Magnetic Field |B| [{b_unit}]", ylabel=y_lbl)

        return fig, {"B": b_vals, "energies": y_vals, "energy_unit": e_unit}

    def plot_regime_splitting(
        self,
        result: Union[WeakFieldZeemanResult, StrongFieldZeemanResult, IntermediateFieldResult],
        use_ev: bool = False,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots discrete energy-level splitting diagram for weak, strong, or intermediate regime."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        y_vals, e_unit = self._scale_energy(result.energies, result.constants.energy_unit_label, use_ev)

        if isinstance(result, WeakFieldZeemanResult):
            labels = [lv.label for lv in result.levels]
            default_title = f"Weak-Field Zeeman Splitting (|B|={result.field.magnitude:.3g} {result.field.unit_label})"
        elif isinstance(result, StrongFieldZeemanResult):
            labels = [lv.label for lv in result.levels]
            default_title = f"Strong-Field Paschen–Back Splitting (|B|={result.field.magnitude:.3g} {result.field.unit_label})"
        else:
            labels = [st.dominant_coupled_label for st in result.states]
            default_title = f"Intermediate-Field Zeeman Spectrum (|B|={result.field.magnitude:.3g} {result.field.unit_label})"

        ttl = title or default_title
        xs = np.arange(len(y_vals))

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for i, (e_v, lbl) in enumerate(zip(y_vals, labels)):
                ax.hlines(float(e_v), i - 0.35, i + 0.35, colors="#2563eb", linewidth=2.6)
            ax.scatter(xs, y_vals, color="#dc2626", zorder=4)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=30, ha="right")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Magnetic Sublevel", ylabel=f"Energy [{e_unit}]", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=labels, y=y_vals, mode="markers+lines", name="E"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Magnetic Sublevel", ylabel=f"Energy [{e_unit}]")

        return fig, {"labels": labels, "energies": y_vals, "energy_unit": e_unit}

    def plot_transition_spectrum(
        self,
        transition_result: DipoleTransitionResult,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots stick spectrum of active dipole transition intensities vs. frequency, color-coded by polarization."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        active = transition_result.active_transitions
        f_unit = transition_result.constants.frequency_unit_label
        ttl = title or f"Zeeman Dipole Transition Spectrum (L={transition_result.l_initial} -> L={transition_result.l_final})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for pol in (Polarization.PI, Polarization.SIGMA_PLUS, Polarization.SIGMA_MINUS):
                subset = [t for t in active if t.polarization == pol]
                if not subset:
                    continue
                freqs = [t.frequency for t in subset]
                ints = [t.intensity for t in subset]
                ax.vlines(freqs, 0.0, ints, colors=_POL_COLORS[pol], linewidth=2.4, label=f"{pol.value} (Δm={subset[0].delta_m:+d})")
                ax.scatter(freqs, ints, color=_POL_COLORS[pol], s=32, zorder=4)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"Transition Frequency ν [{f_unit}]", ylabel="Relative Intensity |⟨f|D_q|i⟩|²")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for pol in (Polarization.PI, Polarization.SIGMA_PLUS, Polarization.SIGMA_MINUS):
                subset = [t for t in active if t.polarization == pol]
                if not subset:
                    continue
                fig.add_trace(go.Bar(
                    x=[t.frequency for t in subset],
                    y=[t.intensity for t in subset],
                    name=f"{pol.value} (Δm={subset[0].delta_m:+d})",
                    marker_color=_POL_COLORS[pol]
                ))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=f"Frequency [{f_unit}]", ylabel="Intensity")

        return fig, {
            "num_active": len(active),
            "frequencies": [t.frequency for t in active],
            "intensities": [t.intensity for t in active]
        }

    def plot_state_composition(
        self,
        sweep_result: MagneticFieldSweepResult,
        branch_index: int = 0,
        basis: str = "coupled",
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots basis-state probability composition of a tracked eigenstate across a magnetic field sweep."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        b_vals = sweep_result.field_magnitudes
        b_unit = sweep_result.constants.field_unit_label

        if basis == "coupled" and sweep_result.coupled_compositions is not None and sweep_result.basis_labels_coupled is not None:
            comp = sweep_result.coupled_compositions[:, branch_index, :]
            labels = sweep_result.basis_labels_coupled
            basis_title = "Coupled |J, m_J>"
        else:
            comp = sweep_result.uncoupled_compositions[:, branch_index, :]
            labels = sweep_result.basis_labels_uncoupled
            basis_title = "Uncoupled |L, m_L> (x) |S, m_S>"

        ttl = title or f"Eigenstate Composition vs. |B| (Branch {branch_index}, {basis_title})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for k_idx, lbl in enumerate(labels):
                if float(np.max(comp[:, k_idx])) > 1e-4:
                    ax.plot(b_vals, comp[:, k_idx], linewidth=cfg.line_width, label=lbl)
            ax.set_ylim(-0.04, 1.08)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"Magnetic Field |B| [{b_unit}]", ylabel="Basis Probability |c_k|²")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for k_idx, lbl in enumerate(labels):
                if float(np.max(comp[:, k_idx])) > 1e-4:
                    fig.add_trace(go.Scatter(x=b_vals, y=comp[:, k_idx], mode="lines", name=lbl))
            fig.update_yaxes(range=[-0.04, 1.08])
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel=f"|B| [{b_unit}]", ylabel="Probability |c_k|²")

        return fig, {"branch_index": branch_index, "basis": basis_title, "compositions": comp}

    @staticmethod
    def export_figure(fig: Any, filepath: Union[str, Path], dpi: int = 150) -> Path:
        """Exports a Matplotlib figure (png/pdf/svg) or Plotly figure (html)."""
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(fig, "savefig"):
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
        elif hasattr(fig, "write_html"):
            fig.write_html(str(out))
        else:
            raise TypeError(f"Unsupported figure type for export: {type(fig)}.")
        return out
