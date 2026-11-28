import csv
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from matplotlib.figure import Figure as MplFigure


class ScientificExportEngine:
    """
    Exports publication-quality Matplotlib figures (PNG, SVG, PDF), interactive
    Plotly figures (HTML, JSON), and underlying numerical plotting datasets (CSV, JSON).
    """

    SUPPORTED_STATIC_FORMATS = {"png", "svg", "pdf"}

    @staticmethod
    def _to_json_safe(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            if np.iscomplexobj(obj):
                return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, (complex, np.complexfloating)):
            return {"real": float(np.real(obj)), "imag": float(np.imag(obj))}
        if isinstance(obj, dict):
            return {str(k): ScientificExportEngine._to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [ScientificExportEngine._to_json_safe(v) for v in obj]
        return obj

    @classmethod
    def export_figure(
        cls,
        figure: Any,
        filepath: Union[str, Path],
        dpi: int = 300,
        transparent: bool = False,
        figsize: Optional[Tuple[float, float]] = None,
        bbox_inches: str = "tight"
    ) -> Path:
        """
        Exports a Matplotlib figure to PNG, SVG, or PDF, or a Plotly figure to HTML/JSON.
        """
        if dpi < 36:
            raise ValueError(f"dpi must be >= 36. Received: {dpi}")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower().lstrip(".")

        if isinstance(figure, MplFigure):
            if ext not in cls.SUPPORTED_STATIC_FORMATS:
                raise ValueError(
                    f"Unsupported static figure format '.{ext}'. "
                    f"Supported: {sorted(cls.SUPPORTED_STATIC_FORMATS)}"
                )
            prev_size = figure.get_size_inches().copy()
            try:
                if figsize is not None:
                    if len(figsize) != 2 or figsize[0] <= 0 or figsize[1] <= 0:
                        raise ValueError("figsize must contain two positive dimensions.")
                    figure.set_size_inches(figsize[0], figsize[1])
                figure.savefig(
                    path,
                    format=ext,
                    dpi=dpi,
                    transparent=transparent,
                    bbox_inches=bbox_inches
                )
            finally:
                if figsize is not None:
                    figure.set_size_inches(prev_size[0], prev_size[1])
            return path

        # Plotly figure support
        if hasattr(figure, "write_html"):
            if ext == "html":
                figure.write_html(str(path), include_plotlyjs="cdn", full_html=True)
                return path
            if ext == "json":
                path.write_text(figure.to_json(), encoding="utf-8")
                return path
            raise ValueError(
                f"Plotly figures support '.html' and '.json' export without external kaleido. Received '.{ext}'."
            )

        raise TypeError(f"Unsupported figure object type for export: {type(figure)}")

    @classmethod
    def export_data_json(
        cls,
        data: Mapping[str, Any],
        filepath: Union[str, Path],
        indent: int = 4
    ) -> Path:
        """Exports numerical plot data dictionary to structured JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = cls._to_json_safe(dict(data))
        path.write_text(json.dumps(serializable, indent=indent), encoding="utf-8")
        return path

    @staticmethod
    def export_data_csv(
        columns: Mapping[str, Sequence[Any]],
        filepath: Union[str, Path]
    ) -> Path:
        """
        Exports aligned 1D numerical series (e.g., {'x': x, 'psi_real': ..., 'density': ...})
        to a standard CSV file with headers.
        """
        if not columns:
            raise ValueError("columns mapping cannot be empty for CSV export.")

        keys = list(columns.keys())
        arrays = [np.asarray(columns[k]).ravel() for k in keys]
        lengths = {arr.size for arr in arrays}
        if len(lengths) != 1:
            raise ValueError(f"All CSV columns must have identical lengths. Received lengths: {[a.size for a in arrays]}")

        n_rows = arrays[0].size
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            for i in range(n_rows):
                row = []
                for arr in arrays:
                    val = arr[i]
                    if np.iscomplexobj(arr):
                        row.append(f"{complex(val).real:.12g}{complex(val).imag:+.12g}j")
                    else:
                        row.append(float(val) if isinstance(val, (float, np.floating)) else val)
                writer.writerow(row)
        return path
