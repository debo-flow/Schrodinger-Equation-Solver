from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure as MplFigure


BackendType = Literal["matplotlib", "plotly"]


@dataclass
class PlotConfiguration:
    """Global styling, units, typography, and rendering resolution settings."""
    backend: BackendType = "matplotlib"
    figure_size: Tuple[float, float] = (9.0, 5.5)
    dpi: int = 150
    font_family: str = "DejaVu Sans"
    title_fontsize: int = 13
    label_fontsize: int = 11
    tick_fontsize: int = 10
    legend_fontsize: int = 9
    line_width: float = 2.0
    grid_visible: bool = True
    grid_alpha: float = 0.3
    use_latex_labels: bool = True
    unit_system: Literal["dimensionless", "si"] = "dimensionless"
    max_render_points: int = 4000
    transparent_background: bool = False
    palette: str = "scientific"

    def __post_init__(self) -> None:
        if self.backend not in ("matplotlib", "plotly"):
            raise ValueError(f"Unsupported visualization backend: '{self.backend}'. Use 'matplotlib' or 'plotly'.")
        if len(self.figure_size) != 2 or self.figure_size[0] <= 0 or self.figure_size[1] <= 0:
            raise ValueError(f"figure_size must be a tuple of two positive floats. Received: {self.figure_size}")
        if self.dpi < 36:
            raise ValueError(f"dpi must be >= 36. Received: {self.dpi}")
        if self.line_width <= 0:
            raise ValueError(f"line_width must be strictly positive. Received: {self.line_width}")
        if self.max_render_points < 20:
            raise ValueError(f"max_render_points must be >= 20. Received: {self.max_render_points}")
        if self.unit_system not in ("dimensionless", "si"):
            raise ValueError("unit_system must be 'dimensionless' or 'si'.")

    def unit_label(self, quantity: str) -> str:
        """Returns formatted physical unit suffix for the configured unit system."""
        si_map = {
            "position": "m",
            "energy": "J",
            "potential": "J",
            "momentum": r"\mathrm{kg\cdot m/s}",
            "time": "s",
            "temperature": "K",
            "entropy": r"\mathrm{J/K}",
            "heat_capacity": r"\mathrm{J/K}",
            "density": r"\mathrm{m}^{-1}",
            "probability": "1"
        }
        dimless_map = {
            "position": "a.u.",
            "energy": "a.u.",
            "potential": "a.u.",
            "momentum": "a.u.",
            "time": "a.u.",
            "temperature": "a.u.",
            "entropy": r"k_B",
            "heat_capacity": r"k_B",
            "density": "a.u.",
            "probability": "1"
        }
        table = si_map if self.unit_system == "si" else dimless_map
        return table.get(quantity, "a.u.")

    def axis_label(self, symbol: str, quantity: str) -> str:
        """Generates a clean mathematical axis label with units."""
        unit = self.unit_label(quantity)
        if self.use_latex_labels:
            if unit == "1":
                return f"${symbol}$"
            return f"${symbol}\\;[{unit}]$"
        clean_sym = symbol.replace("\\", "")
        return f"{clean_sym} [{unit}]" if unit != "1" else clean_sym


class ColorScaleManager:
    """Manages colorblind-safe palettes and diverging/sequential colormaps."""

    PALETTES: Dict[str, List[str]] = {
        "scientific": [
            "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
            "#ff7f0e", "#17becf", "#8c564b", "#e377c2"
        ],
        "okabe_ito": [
            "#0072B2", "#D55E00", "#009E73", "#CC79A7",
            "#E69F00", "#56B4E9", "#F0E442", "#000000"
        ],
        "high_contrast": [
            "#004488", "#BB5566", "#DDAA33", "#117733",
            "#332288", "#882255", "#44AA99", "#999933"
        ]
    }

    @classmethod
    def get_palette(cls, name: str = "scientific") -> List[str]:
        if name not in cls.PALETTES:
            available = ", ".join(sorted(cls.PALETTES.keys()))
            raise ValueError(f"Unknown color palette '{name}'. Available: {available}")
        return list(cls.PALETTES[name])

    @classmethod
    def color_for_index(cls, index: int, palette: str = "scientific") -> str:
        colors = cls.get_palette(palette)
        return colors[int(index) % len(colors)]

    @staticmethod
    def diverging_colormap(backend: BackendType = "matplotlib") -> str:
        return "RdBu_r" if backend == "matplotlib" else "RdBu_r"

    @staticmethod
    def sequential_colormap(backend: BackendType = "matplotlib") -> str:
        return "viridis" if backend == "matplotlib" else "Viridis"

    @staticmethod
    def symmetric_limits(array: np.ndarray, floor: float = 1e-12) -> Tuple[float, float]:
        finite = np.asarray(array)[np.isfinite(array)]
        if finite.size == 0:
            return (-1.0, 1.0)
        max_abs = float(np.max(np.abs(finite)))
        bound = max(max_abs, floor)
        return (-bound, bound)


class FigureManager:
    """
    Tracks active Matplotlib figures to guarantee explicit cleanup and prevent
    memory leaks during repeated plotting or batch figure generation.
    """

    def __init__(self, max_open_figures: int = 32):
        if max_open_figures < 1:
            raise ValueError("max_open_figures must be >= 1.")
        self._max_open = int(max_open_figures)
        self._figures: List[MplFigure] = []

    def register(self, fig: MplFigure) -> MplFigure:
        self._figures.append(fig)
        while len(self._figures) > self._max_open:
            oldest = self._figures.pop(0)
            plt.close(oldest)
        return fig

    def create_figure(
        self,
        config: PlotConfiguration,
        nrows: int = 1,
        ncols: int = 1,
        sharex: bool = False,
        sharey: bool = False,
        figsize: Optional[Tuple[float, float]] = None
    ) -> Tuple[MplFigure, Any]:
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=figsize if figsize is not None else config.figure_size,
            dpi=config.dpi,
            sharex=sharex,
            sharey=sharey
        )
        self.register(fig)
        return fig, axes

    def close(self, fig: Any) -> None:
        if isinstance(fig, MplFigure):
            if fig in self._figures:
                self._figures.remove(fig)
            plt.close(fig)

    def close_all(self) -> None:
        for fig in list(self._figures):
            plt.close(fig)
        self._figures.clear()

    @property
    def open_count(self) -> int:
        return len(self._figures)


class PlotManager:
    """
    Shared plotting utilities: consistent Matplotlib/Plotly styling, large-grid
    stride decimation, and backend validation.
    """

    def __init__(
        self,
        config: Optional[PlotConfiguration] = None,
        figure_manager: Optional[FigureManager] = None
    ):
        self.config = config if config is not None else PlotConfiguration()
        self.figures = figure_manager if figure_manager is not None else FigureManager()

    def resolve_backend(self, backend: Optional[BackendType] = None) -> BackendType:
        chosen = backend if backend is not None else self.config.backend
        if chosen not in ("matplotlib", "plotly"):
            raise ValueError(f"Unsupported backend: '{chosen}'. Expected 'matplotlib' or 'plotly'.")
        return chosen

    def decimate_arrays(self, x: np.ndarray, *arrays: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        Subsamples very large spatial arrays (> max_render_points) while preserving
        exact endpoints to keep rendering fast and responsive.
        """
        n = len(x)
        if n <= self.config.max_render_points:
            return (x,) + arrays
        indices = np.linspace(0, n - 1, self.config.max_render_points, dtype=int)
        indices = np.unique(indices)
        return (x[indices],) + tuple(arr[indices] for arr in arrays)

    def style_matplotlib_axis(
        self,
        ax: Any,
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        legend: bool = True
    ) -> None:
        if title:
            ax.set_title(title, fontsize=self.config.title_fontsize, fontweight="semibold")
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=self.config.label_fontsize)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=self.config.label_fontsize)
        ax.tick_params(labelsize=self.config.tick_fontsize)
        if self.config.grid_visible:
            ax.grid(True, alpha=self.config.grid_alpha, linestyle="--")
        if legend:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=self.config.legend_fontsize, framealpha=0.9)

    def apply_plotly_layout(
        self,
        fig: Any,
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        width: Optional[int] = None,
        height: Optional[int] = None
    ) -> Any:
        fig.update_layout(
            title=dict(text=title, font=dict(size=self.config.title_fontsize + 3)),
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            template="plotly_white",
            font=dict(family=self.config.font_family, size=self.config.tick_fontsize + 1),
            width=width,
            height=height,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
        )
        return fig
