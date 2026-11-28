from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import plotly.graph_objects as go

from schrodinger.numerical.grid import SpatialGrid
from schrodinger.potentials.base import Potential
from .config import BackendType, ColorScaleManager, PlotManager


class PotentialVisualizer:
    """
    Visualizes all built-in and custom 1D quantum potentials with:
      - Clean discontinuity breaks (step / barrier / finite well edges)
      - Explicit separation of physical infinities (InfiniteSquareWell) from plot y-limits
      - Classical turning point detection for reference energy levels
      - Multi-potential comparison overlays and parameter annotations
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    @staticmethod
    def find_classical_turning_points(x: np.ndarray, v: np.ndarray, energy: float) -> List[float]:
        """Finds interpolated spatial coordinates where V(x) == energy."""
        turning_points: List[float] = []
        diff = v - float(energy)
        for i in range(len(x) - 1):
            if not (np.isfinite(diff[i]) and np.isfinite(diff[i + 1])):
                continue
            if diff[i] == 0.0:
                turning_points.append(float(x[i]))
            elif diff[i] * diff[i + 1] < 0.0:
                frac = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
                turning_points.append(float(x[i] + frac * (x[i + 1] - x[i])))
        return turning_points

    @staticmethod
    def _prepare_curve(
        x: np.ndarray,
        v_raw: np.ndarray,
        y_cap: Optional[float] = None,
        break_discontinuities: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[float], bool]:
        """
        Masks physical infinities to NaN and optionally inserts NaN breaks across
        abrupt jump discontinuities so step/barrier walls render crisply.
        """
        has_inf = bool(np.any(np.isinf(v_raw)))
        inf_wall_positions: List[float] = []
        if has_inf:
            transitions = np.where(np.isinf(v_raw[:-1]) != np.isinf(v_raw[1:]))[0]
            for idx in transitions:
                inf_wall_positions.append(float(0.5 * (x[idx] + x[idx + 1])))
            if np.isinf(v_raw[0]):
                inf_wall_positions.append(float(x[0]))
            if np.isinf(v_raw[-1]):
                inf_wall_positions.append(float(x[-1]))
            inf_wall_positions = sorted(set(inf_wall_positions))

        v_clean = np.where(np.isfinite(v_raw), v_raw, np.nan)
        if y_cap is not None:
            v_clean = np.where(np.abs(v_clean) <= y_cap, v_clean, np.nan)

        if not break_discontinuities:
            return x, v_clean, inf_wall_positions, has_inf

        finite_diffs = np.abs(np.diff(v_clean))
        finite_diffs = finite_diffs[np.isfinite(finite_diffs)]
        if finite_diffs.size == 0:
            return x, v_clean, inf_wall_positions, has_inf

        median_d = float(np.median(finite_diffs))
        jump_thresh = max(1e-2, 15.0 * median_d)

        x_out: List[float] = [float(x[0])]
        v_out: List[float] = [float(v_clean[0])]
        for i in range(1, len(x)):
            if np.isfinite(v_clean[i - 1]) and np.isfinite(v_clean[i]):
                if abs(v_clean[i] - v_clean[i - 1]) > jump_thresh:
                    x_out.append(float(0.5 * (x[i - 1] + x[i])))
                    v_out.append(float("nan"))
            x_out.append(float(x[i]))
            v_out.append(float(v_clean[i]))

        return np.asarray(x_out, dtype=np.float64), np.asarray(v_out, dtype=np.float64), inf_wall_positions, has_inf

    @staticmethod
    def _format_params(potential: Potential) -> str:
        attrs = {
            k: v for k, v in sorted(vars(potential).items())
            if not k.startswith("_") and k != "unit_system"
        }
        parts = []
        for k, v in list(attrs.items())[:4]:
            if isinstance(v, float):
                parts.append(f"{k}={v:.3g}")
            else:
                parts.append(f"{k}={v}")
        return ", ".join(parts)

    def plot_potential(
        self,
        grid: SpatialGrid,
        potentials: Sequence[Potential],
        labels: Optional[Sequence[str]] = None,
        energy_levels: Optional[Sequence[float]] = None,
        highlight_turning_points: bool = True,
        y_limits: Optional[Tuple[float, float]] = None,
        break_discontinuities: bool = True,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not potentials:
            raise ValueError("potentials sequence cannot be empty.")
        if y_limits is not None and y_limits[1] <= y_limits[0]:
            raise ValueError(f"Invalid y_limits {y_limits}; upper limit must exceed lower limit.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = grid.grid

        pot_labels = (
            list(labels)
            if labels is not None
            else [f"{p.__class__.__name__} ({self._format_params(p)})" for p in potentials]
        )
        if len(pot_labels) != len(potentials):
            raise ValueError("labels length must match potentials length.")

        y_cap = max(abs(y_limits[0]), abs(y_limits[1])) * 1.5 if y_limits is not None else None
        pot_records: List[Dict[str, Any]] = []
        turning_map: Dict[float, List[float]] = {}

        for pot, lbl in zip(potentials, pot_labels):
            v_raw = np.asarray(pot(x), dtype=np.float64)
            x_plot, v_plot, walls, has_inf = self._prepare_curve(
                x, v_raw, y_cap=y_cap, break_discontinuities=break_discontinuities
            )
            pot_records.append({
                "name": pot.__class__.__name__,
                "label": lbl,
                "x": x_plot,
                "v": v_plot,
                "v_raw": v_raw,
                "has_infinite_walls": has_inf,
                "infinite_wall_positions": walls
            })

        # Compute classical turning points on the primary potential
        if energy_levels is not None and highlight_turning_points:
            v_primary = pot_records[0]["v_raw"]
            for e_val in energy_levels:
                turning_map[float(e_val)] = self.find_classical_turning_points(x, v_primary, float(e_val))

        plot_title = title if title is not None else (
            f"Quantum Potential: {potentials[0].__class__.__name__}"
            if len(potentials) == 1
            else "Quantum Potential Comparison"
        )
        xlabel = cfg.axis_label("x", "position")
        ylabel = cfg.axis_label("V(x)", "potential")

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, rec in enumerate(pot_records):
                color = ColorScaleManager.color_for_index(idx, cfg.palette)
                ax.plot(rec["x"], rec["v"], color=color, linewidth=cfg.line_width, label=rec["label"])
                if rec["has_infinite_walls"]:
                    for w_idx, w_pos in enumerate(rec["infinite_wall_positions"]):
                        wall_lbl = r"$V \to \infty$ (physical infinity)" if w_idx == 0 else None
                        ax.axvline(w_pos, color=color, linestyle=":", linewidth=1.5, label=wall_lbl)

            if energy_levels is not None:
                for e_idx, e_val in enumerate(energy_levels):
                    ax.axhline(
                        float(e_val), color="#555555", linestyle="--", linewidth=1.0,
                        label=f"E_{e_idx} = {float(e_val):.4f}"
                    )
                    tps = turning_map.get(float(e_val), [])
                    if tps:
                        ax.scatter(
                            tps, [float(e_val)] * len(tps), color="#d62728", s=40, zorder=5,
                            label="Turning points" if e_idx == 0 else None
                        )

            if y_limits is not None:
                ax.set_ylim(y_limits[0], y_limits[1])
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            for idx, rec in enumerate(pot_records):
                color = ColorScaleManager.color_for_index(idx, cfg.palette)
                fig.add_trace(go.Scatter(x=rec["x"], y=rec["v"], mode="lines", name=rec["label"], line=dict(color=color)))
                if rec["has_infinite_walls"]:
                    for w_pos in rec["infinite_wall_positions"]:
                        fig.add_vline(x=w_pos, line_dash="dot", line_color=color, annotation_text="V→∞")

            if energy_levels is not None:
                for e_idx, e_val in enumerate(energy_levels):
                    fig.add_hline(y=float(e_val), line_dash="dash", line_color="#666666", annotation_text=f"E={float(e_val):.3f}")
                    tps = turning_map.get(float(e_val), [])
                    if tps:
                        fig.add_trace(
                            go.Scatter(
                                x=tps, y=[float(e_val)] * len(tps), mode="markers",
                                name=f"Turning points (E={float(e_val):.2f})",
                                marker=dict(color="#d62728", size=8)
                            )
                        )
            if y_limits is not None:
                fig.update_yaxes(range=[y_limits[0], y_limits[1]])
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "potentials": [
                {
                    "name": r["name"],
                    "label": r["label"],
                    "has_infinite_walls": r["has_infinite_walls"],
                    "infinite_wall_positions": r["infinite_wall_positions"],
                    "x": r["x"],
                    "v": r["v"]
                }
                for r in pot_records
            ],
            "energy_levels": [float(e) for e in energy_levels] if energy_levels is not None else [],
            "turning_points": turning_map
        }
