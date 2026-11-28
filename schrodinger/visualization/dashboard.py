import base64
import html
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from matplotlib.figure import Figure as MplFigure


@dataclass
class DashboardSection:
    """Reusable section descriptor for the Interactive Scientific Dashboard."""
    section_id: str
    title: str
    description: str = ""
    figure_html: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    is_loading: bool = False


class ScientificDashboard:
    """
    Zero-physics presentation layer assembling an accessible, responsive,
    11-section interactive HTML5 scientific dashboard with navigation sidebar,
    parameter displays, and error/loading states.
    """

    STANDARD_SECTIONS = [
        ("system_explorer", "1. Quantum System Explorer"),
        ("potential_visualizer", "2. Potential Visualizer"),
        ("wavefunction_lab", "3. Wavefunction Laboratory"),
        ("energy_spectrum", "4. Energy Spectrum Analyzer"),
        ("probability_analysis", "5. Probability Analysis"),
        ("tunneling_explorer", "6. Tunneling Explorer"),
        ("wavepacket_animation", "7. Wavepacket Animation Lab"),
        ("coupled_systems", "8. Coupled Systems Explorer"),
        ("perturbation_analysis", "9. Perturbation Analysis"),
        ("quantum_information", "10. Quantum Information Lab"),
        ("thermal_physics", "11. Thermal Physics Explorer")
    ]

    def __init__(self, title: str = "Schrödinger Equation Solver — Scientific Dashboard"):
        self.title = str(title)
        self.sections: Dict[str, DashboardSection] = {
            sid: DashboardSection(section_id=sid, title=stitle)
            for sid, stitle in self.STANDARD_SECTIONS
        }

    @staticmethod
    def _figure_to_html_fragment(figure: Any) -> str:
        """Converts either a Plotly figure or a Matplotlib figure to an embeddable HTML fragment."""
        if hasattr(figure, "to_html"):
            return str(figure.to_html(full_html=False, include_plotlyjs=False))
        if isinstance(figure, MplFigure):
            buf = io.BytesIO()
            figure.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f'<img src="data:image/png;base64,{encoded}" alt="Scientific Figure" class="static-figure" />'
        raise TypeError(f"Unsupported figure type for dashboard embedding: {type(figure)}")

    def register_figure(
        self,
        section_id: str,
        figure: Any,
        description: str = "",
        parameters: Optional[Dict[str, Any]] = None
    ) -> None:
        """Attaches a rendered figure to a dashboard section."""
        if section_id not in self.sections:
            raise KeyError(
                f"Unknown dashboard section '{section_id}'. Valid sections: {list(self.sections.keys())}"
            )
        sec = self.sections[section_id]
        sec.figure_html = self._figure_to_html_fragment(figure)
        sec.description = description
        sec.parameters = dict(parameters) if parameters is not None else {}
        sec.error_message = None
        sec.is_loading = False

    def set_section_error(self, section_id: str, message: str) -> None:
        if section_id not in self.sections:
            raise KeyError(f"Unknown dashboard section '{section_id}'.")
        self.sections[section_id].error_message = str(message)
        self.sections[section_id].is_loading = False

    def set_section_loading(self, section_id: str, loading: bool = True) -> None:
        if section_id not in self.sections:
            raise KeyError(f"Unknown dashboard section '{section_id}'.")
        self.sections[section_id].is_loading = bool(loading)

    def render_html(self) -> str:
        """Generates a self-contained, responsive, accessible HTML5 dashboard document."""
        nav_items: List[str] = []
        section_blocks: List[str] = []

        for idx, sec in enumerate(self.sections.values()):
            active_cls = " active" if idx == 0 else ""
            nav_items.append(
                f'<button class="nav-btn{active_cls}" role="tab" aria-controls="panel-{sec.section_id}" '
                f'onclick="showSection(\'{sec.section_id}\', this)">{html.escape(sec.title)}</button>'
            )

            param_html = ""
            if sec.parameters:
                badges = "".join(
                    f'<span class="param-badge"><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</span>'
                    for k, v in sec.parameters.items()
                )
                param_html = f'<div class="param-bar" aria-label="Current Parameters">{badges}</div>'

            if sec.error_message:
                body_html = f'<div class="status-error" role="alert">Error: {html.escape(sec.error_message)}</div>'
            elif sec.is_loading:
                body_html = '<div class="status-loading" role="status">Loading visualization data...</div>'
            elif sec.figure_html:
                body_html = f'<div class="figure-container">{sec.figure_html}</div>'
            else:
                body_html = '<div class="status-empty">No figure registered for this section yet.</div>'

            section_blocks.append(
                f'<section id="panel-{sec.section_id}" class="dash-section{active_cls}" role="tabpanel">'
                f'<h2>{html.escape(sec.title)}</h2>'
                f'<p class="section-desc">{html.escape(sec.description)}</p>'
                f'{param_html}{body_html}</section>'
            )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(self.title)}</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    :root {{ --bg: #f8fafc; --surface: #ffffff; --text: #0f172a; --accent: #1d4ed8; --border: #e2e8f0; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }}
    header {{ background: #0f172a; color: #ffffff; padding: 1rem 1.5rem; }}
    header h1 {{ margin: 0; font-size: 1.25rem; }}
    .layout {{ display: grid; grid-template-columns: 260px 1fr; min-height: calc(100vh - 60px); }}
    nav {{ background: var(--surface); border-right: 1px solid var(--border); padding: 1rem; display: flex; flex-direction: column; gap: 0.4rem; }}
    .nav-btn {{ text-align: left; padding: 0.6rem 0.8rem; border: 1px solid transparent; background: transparent; border-radius: 6px; cursor: pointer; font-size: 0.9rem; color: var(--text); }}
    .nav-btn:hover, .nav-btn:focus {{ background: #eff6ff; outline: 2px solid var(--accent); }}
    .nav-btn.active {{ background: var(--accent); color: #ffffff; font-weight: 600; }}
    main {{ padding: 1.5rem; overflow-x: auto; }}
    .dash-section {{ display: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1.25rem; }}
    .dash-section.active {{ display: block; }}
    .section-desc {{ color: #475569; margin-top: 0.25rem; }}
    .param-bar {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.75rem 0 1rem; }}
    .param-badge {{ background: #f1f5f9; border: 1px solid var(--border); border-radius: 4px; padding: 0.25rem 0.5rem; font-size: 0.82rem; }}
    .static-figure {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    .status-error {{ padding: 1rem; background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; }}
    .status-loading, .status-empty {{ padding: 1rem; background: #f8fafc; color: #475569; border: 1px dashed var(--border); border-radius: 6px; }}
    @media (max-width: 820px) {{ .layout {{ grid-template-columns: 1fr; }} nav {{ flex-direction: row; overflow-x: auto; border-right: none; border-bottom: 1px solid var(--border); }} }}
  </style>
</head>
<body>
  <header><h1>{html.escape(self.title)}</h1></header>
  <div class="layout">
    <nav role="tablist" aria-label="Dashboard Sections">
      {"".join(nav_items)}
    </nav>
    <main>
      {"".join(section_blocks)}
    </main>
  </div>
  <script>
    function showSection(sectionId, btn) {{
      document.querySelectorAll('.dash-section').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));
      const target = document.getElementById('panel-' + sectionId);
      if (target) {{
        target.classList.add('active');
        btn.classList.add('active');
        if (window.Plotly) {{
          target.querySelectorAll('.plotly-graph-div').forEach(div => window.Plotly.Plots.resize(div));
        }}
      }}
    }}
  </script>
</body>
</html>"""

    def export_html(self, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render_html(), encoding="utf-8")
        return path
