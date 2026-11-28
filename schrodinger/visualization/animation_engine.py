from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
import plotly.graph_objects as go

from schrodinger.potentials.base import Potential
from schrodinger.potentials.time_dependent import TimeDependentPotential
from schrodinger.dynamics.time_evolution import TimeEvolutionResult
from schrodinger.wavepackets.wavepacket_dynamics import WavepacketDynamicsReport
from .config import BackendType, PlotManager


@dataclass
class AnimationConfig:
    """Frame rate, sampling, and display parameters for time-dependent animations."""
    fps: int = 20
    frame_stride: int = 1
    max_frames: int = 120
    show_real_imag: bool = False
    show_potential: bool = True

    def __post_init__(self) -> None:
        if self.fps < 1:
            raise ValueError(f"fps must be >= 1. Received: {self.fps}")
        if self.frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1. Received: {self.frame_stride}")
        if self.max_frames < 2:
            raise ValueError(f"max_frames must be >= 2. Received: {self.max_frames}")


class AnimationEngine:
    """
    Efficiently generates Matplotlib `FuncAnimation` and interactive Plotly frame-slider
    animations directly from precomputed Milestone 14/15 time-evolution trajectories
    without re-running the TDSE solver.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    @staticmethod
    def _select_frame_indices(total_frames: int, anim_cfg: AnimationConfig) -> np.ndarray:
        indices = np.arange(0, total_frames, anim_cfg.frame_stride, dtype=int)
        if indices[-1] != total_frames - 1:
            indices = np.append(indices, total_frames - 1)
        if indices.size > anim_cfg.max_frames:
            sub = np.linspace(0, indices.size - 1, anim_cfg.max_frames, dtype=int)
            indices = np.unique(indices[sub])
        return indices

    def animate_evolution(
        self,
        evolution: Union[TimeEvolutionResult, WavepacketDynamicsReport],
        potential: Optional[Union[Potential, TimeDependentPotential]] = None,
        anim_config: AnimationConfig = AnimationConfig(),
        title: str = "Time-Dependent Wavepacket Evolution",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Optional[FuncAnimation], Dict[str, Any]]:
        """
        Builds a wavepacket evolution animation from precomputed states.
        Returns (figure, matplotlib_FuncAnimation_or_None, frame_metadata_dict).
        """
        evo = evolution.solver_result.evolution if isinstance(evolution, WavepacketDynamicsReport) else evolution
        if len(evo.states) < 2:
            raise ValueError("Animation requires at least 2 stored time snapshots.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = evo.grid.grid

        frame_indices = self._select_frame_indices(len(evo.states), anim_config)
        times_f = evo.times[frame_indices]
        norms_f = evo.norms[frame_indices]
        states_f = [evo.states[int(i)] for i in frame_indices]
        densities_f = [np.abs(st) ** 2 for st in states_f]

        # Fixed spatial and vertical axes across the entire animation
        y_max_dens = max(float(np.max(d)) for d in densities_f)
        if anim_config.show_real_imag:
            y_max_amp = max(float(np.max(np.abs(st))) for st in states_f)
            y_lim = (-1.15 * y_max_amp, 1.15 * max(y_max_dens, y_max_amp))
        else:
            y_lim = (-0.05 * y_max_dens, 1.15 * max(y_max_dens, 1e-6))

        # Pre-evaluate scaled potential overlay if supplied
        v_frames: Optional[List[np.ndarray]] = None
        if anim_config.show_potential and potential is not None:
            v_raw_list: List[np.ndarray] = []
            for t_val in times_f:
                v_arr = (
                    np.asarray(potential(x, float(t_val)), dtype=np.float64)
                    if isinstance(potential, TimeDependentPotential)
                    else np.asarray(potential(x), dtype=np.float64)
                )
                v_raw_list.append(np.where(np.isfinite(v_arr), v_arr, np.nan))
            finite_all = np.concatenate([v[np.isfinite(v)] for v in v_raw_list if np.any(np.isfinite(v))])
            if finite_all.size > 0:
                v_min = float(np.min(finite_all))
                v_span = float(np.max(finite_all) - v_min)
                scale = (0.8 * y_max_dens / v_span) if v_span > 1e-12 else 0.0
                v_frames = [(v - v_min) * scale for v in v_raw_list]

        xlabel = cfg.axis_label("x", "position")
        ylabel = cfg.axis_label(r"|\psi(x, t)|^2", "density")

        frame_data = {
            "num_frames": int(len(frame_indices)),
            "fps": anim_config.fps,
            "times": times_f,
            "norms": norms_f,
            "x": x,
            "y_limits": y_lim,
            "initial_density": densities_f[0],
            "final_density": densities_f[-1]
        }

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            (line_dens,) = ax.plot(x, densities_f[0], color="#1f77b4", linewidth=cfg.line_width, label=r"$|\psi(x, t)|^2$")
            line_re = line_im = line_pot = None

            if anim_config.show_real_imag:
                (line_re,) = ax.plot(x, np.real(states_f[0]), color="#2ca02c", linewidth=1.2, alpha=0.8, label=r"$\mathrm{Re}[\psi]$")
                (line_im,) = ax.plot(x, np.imag(states_f[0]), color="#d62728", linestyle="--", linewidth=1.2, alpha=0.8, label=r"$\mathrm{Im}[\psi]$")

            if v_frames is not None:
                (line_pot,) = ax.plot(x, v_frames[0], color="#444444", linestyle=":", linewidth=1.4, label="Scaled $V(x, t)$")

            status_text = ax.text(
                0.02, 0.96, f"t = {times_f[0]:.4f} | norm = {norms_f[0]:.6f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=cfg.legend_fontsize,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc")
            )

            ax.set_xlim(float(x[0]), float(x[-1]))
            ax.set_ylim(y_lim[0], y_lim[1])
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)

            def _update(frame_idx: int):
                artists = [line_dens, status_text]
                line_dens.set_ydata(densities_f[frame_idx])
                status_text.set_text(f"t = {times_f[frame_idx]:.4f} | norm = {norms_f[frame_idx]:.6f}")
                if line_re is not None and line_im is not None:
                    line_re.set_ydata(np.real(states_f[frame_idx]))
                    line_im.set_ydata(np.imag(states_f[frame_idx]))
                    artists.extend([line_re, line_im])
                if line_pot is not None and v_frames is not None:
                    line_pot.set_ydata(v_frames[frame_idx])
                    artists.append(line_pot)
                return artists

            interval_ms = max(10, int(round(1000.0 / anim_config.fps)))
            anim = FuncAnimation(fig, _update, frames=len(frame_indices), interval=interval_ms, blit=False)
            return fig, anim, frame_data

        # Plotly interactive frame-slider animation
        init_traces = [
            go.Scatter(x=x, y=densities_f[0], mode="lines", fill="tozeroy", name="|ψ(x,t)|²", line=dict(color="#1f77b4"))
        ]
        if anim_config.show_real_imag:
            init_traces.append(go.Scatter(x=x, y=np.real(states_f[0]), mode="lines", name="Re[ψ]", line=dict(color="#2ca02c")))
            init_traces.append(go.Scatter(x=x, y=np.imag(states_f[0]), mode="lines", name="Im[ψ]", line=dict(color="#d62728", dash="dash")))
        if v_frames is not None:
            init_traces.append(go.Scatter(x=x, y=v_frames[0], mode="lines", name="Scaled V(x,t)", line=dict(color="#444444", dash="dot")))

        plotly_frames = []
        slider_steps = []
        for k in range(len(frame_indices)):
            f_traces = [go.Scatter(x=x, y=densities_f[k])]
            if anim_config.show_real_imag:
                f_traces.append(go.Scatter(x=x, y=np.real(states_f[k])))
                f_traces.append(go.Scatter(x=x, y=np.imag(states_f[k])))
            if v_frames is not None:
                f_traces.append(go.Scatter(x=x, y=v_frames[k]))

            fname = f"t={times_f[k]:.3f}"
            plotly_frames.append(
                go.Frame(
                    data=f_traces,
                    name=fname,
                    layout=go.Layout(title_text=f"{title} | t={times_f[k]:.4f}, norm={norms_f[k]:.6f}")
                )
            )
            slider_steps.append(
                dict(
                    method="animate",
                    args=[[fname], dict(mode="immediate", frame=dict(duration=int(1000 / anim_config.fps), redraw=False), transition=dict(duration=0))],
                    label=f"{times_f[k]:.2f}"
                )
            )

        fig = go.Figure(data=init_traces, frames=plotly_frames)
        fig.update_xaxes(range=[float(x[0]), float(x[-1])], title_text=xlabel)
        fig.update_yaxes(range=[y_lim[0], y_lim[1]], title_text=ylabel)
        fig.update_layout(
            title=f"{title} | t={times_f[0]:.4f}, norm={norms_f[0]:.6f}",
            template="plotly_white",
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    buttons=[
                        dict(
                            label="Play",
                            method="animate",
                            args=[None, dict(frame=dict(duration=int(1000 / anim_config.fps), redraw=False), fromcurrent=True)]
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]
                        )
                    ]
                )
            ],
            sliders=[dict(active=0, steps=slider_steps, currentvalue=dict(prefix="Time t = "))]
        )
        return fig, None, frame_data

    @staticmethod
    def export_animation(
        figure_or_anim: Union[FuncAnimation, Any],
        filepath: Union[str, Path],
        fps: int = 20,
        dpi: int = 120
    ) -> Path:
        """Exports a Matplotlib FuncAnimation to GIF/MP4 or a Plotly animation figure to HTML."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower().lstrip(".")

        if isinstance(figure_or_anim, FuncAnimation):
            if ext == "gif":
                figure_or_anim.save(str(path), writer=PillowWriter(fps=fps), dpi=dpi)
                return path
            if ext == "mp4":
                figure_or_anim.save(str(path), writer="ffmpeg", fps=fps, dpi=dpi)
                return path
            raise ValueError(f"Unsupported Matplotlib animation format '.{ext}'. Use '.gif' or '.mp4'.")

        if hasattr(figure_or_anim, "write_html"):
            if ext != "html":
                raise ValueError(f"Plotly animations export to '.html'. Received '.{ext}'.")
            figure_or_anim.write_html(str(path), include_plotlyjs="cdn", full_html=True)
            return path

        raise TypeError(f"Unsupported animation object: {type(figure_or_anim)}")
