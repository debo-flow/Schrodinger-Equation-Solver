"""
Unified 22-Section Quantum Platform Interface (v1.0.0).

Pure presentation layer decoupled from core physics calculations. Safely embeds
Matplotlib/Plotly figures when optional visualization libraries are installed.
"""

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ._version import __version__


class UnifiedQuantumPlatformUI:
    """Responsive, accessible 22-section HTML5 interface integrating Milestones 1–25."""

    SECTIONS = [
        ("main_dashboard", "1. Main Dashboard"),
        ("system_configuration", "2. Quantum System Configuration"),
        ("potential_selection", "3. Potential Selection"),
        ("simulation_1d", "4. 1D Simulation"),
        ("simulation_2d", "5. 2D Simulation"),
        ("simulation_3d", "6. 3D Simulation"),
        ("eigenvalue_analysis", "7. Eigenvalue Analysis"),
        ("wavefunction_visualization", "8. Wavefunction Visualization"),
        ("time_evolution", "9. Time Evolution"),
        ("quantum_tunneling", "10. Quantum Tunneling"),
        ("coupled_systems", "11. Coupled Systems"),
        ("perturbation_analysis", "12. Perturbation Analysis"),
        ("quantum_information", "13. Quantum Information"),
        ("thermal_analysis", "14. Thermal Analysis"),
        ("experiment_laboratory", "15. Experiment Laboratory"),
        ("parameter_sweep", "16. Parameter Sweep"),
        ("optimization", "17. Optimization"),
        ("scientific_verification", "18. Scientific Verification"),
        ("research_workflow", "19. Research Workflow"),
        ("dataset_management", "20. Dataset Management"),
        ("performance_monitoring", "21. Performance Monitoring"),
        ("report_generation", "22. Report Generation")
    ]

    def __init__(self, title: str = f"Schrödinger Equation Solver v{__version__}"):
        self.title = str(title)
        self._sections: Dict[str, Dict[str, Any]] = {
            sid: {"title": stitle, "html": "", "status": "READY", "error": None}
            for sid, stitle in self.SECTIONS
        }

    @staticmethod
    def _embed_figure(figure: Any) -> str:
        if hasattr(figure, "to_html"):
            return str(figure.to_html(full_html=False, include_plotlyjs=False))
        if hasattr(figure, "savefig"):
            buf = io.BytesIO()
            figure.savefig(buf, format="png", dpi=140, bbox_inches="tight")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f'<img src="data:image/png;base64,{b64}" alt="Quantum Figure" class="fig-img" />'
        raise TypeError(f"Unsupported figure object: {type(figure)}")

    def attach_content(self, section_id: str, html_fragment: str, status: str = "COMPLETED") -> None:
        if section_id not in self._sections:
            raise KeyError(f"Unknown UI section '{section_id}'.")
        self._sections[section_id]["html"] = html_fragment
        self._sections[section_id]["status"] = status
        self._sections[section_id]["error"] = None

    def attach_figure(self, section_id: str, figure: Any, caption: str = "") -> None:
        if section_id not in self._sections:
            raise KeyError(f"Unknown UI section '{section_id}'.")
        frag = self._embed_figure(figure)
        self._sections[section_id]["html"] += f"<div class='fig-card'><p>{html.escape(caption)}</p>{frag}</div>"
        self._sections[section_id]["status"] = "COMPLETED"

    def attach_json_summary(self, section_id: str, data: Dict[str, Any], heading: str = "") -> None:
        if section_id not in self._sections:
            raise KeyError(f"Unknown UI section '{section_id}'.")
        title_html = f"<h3>{html.escape(heading)}</h3>" if heading else ""
        self._sections[section_id]["html"] += (
            f"{title_html}<pre>{html.escape(json.dumps(data, indent=2, default=str))}</pre>"
        )

    def set_error(self, section_id: str, message: str) -> None:
        if section_id not in self._sections:
            raise KeyError(f"Unknown UI section '{section_id}'.")
        self._sections[section_id]["error"] = str(message)
        self._sections[section_id]["status"] = "ERROR"

    def render_html(self) -> str:
        nav_items: List[str] = []
        panels: List[str] = []

        for idx, (sid, stitle) in enumerate(self.SECTIONS):
            info = self._sections[sid]
            active = " active" if idx == 0 else ""
            nav_items.append(
                f'<button class="nav-item{active}" role="tab" onclick="switchTab(\'{sid}\', this)">'
                f'{html.escape(stitle)}</button>'
            )
            if info["error"]:
                body = f'<div class="alert-err" role="alert">Error: {html.escape(info["error"])}</div>'
            elif info["html"]:
                body = info["html"]
            else:
                body = '<p class="muted">No simulation artifact attached to this module yet.</p>'

            panels.append(
                f'<section id="sec-{sid}" class="panel{active}" role="tabpanel">'
                f'<div class="panel-head"><h2>{html.escape(stitle)}</h2>'
                f'<span class="status-pill">{html.escape(info["status"])}</span></div>'
                f'{body}</section>'
            )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(self.title)}</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; }}
    header {{ background: #0f172a; color: #fff; padding: 0.9rem 1.5rem; display: flex; justify-content: space-between; align-items: center; }}
    header h1 {{ margin: 0; font-size: 1.2rem; }}
    .ver {{ background: #1d4ed8; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem; }}
    .shell {{ display: grid; grid-template-columns: 270px 1fr; min-height: calc(100vh - 56px); }}
    nav {{ background: #fff; border-right: 1px solid #e2e8f0; padding: 0.75rem; overflow-y: auto; max-height: calc(100vh - 56px); display: flex; flex-direction: column; gap: 0.25rem; }}
    .nav-item {{ text-align: left; padding: 0.5rem 0.7rem; border: none; background: transparent; border-radius: 6px; cursor: pointer; font-size: 0.86rem; color: #1e293b; }}
    .nav-item.active {{ background: #1d4ed8; color: #fff; font-weight: 600; }}
    main {{ padding: 1.5rem; overflow-x: auto; }}
    .panel {{ display: none; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; }}
    .panel.active {{ display: block; }}
    .panel-head {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e2e8f0; padding-bottom: 0.5rem; margin-bottom: 1rem; }}
    .status-pill {{ background: #e0f2fe; color: #075985; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
    .alert-err {{ padding: 0.9rem; background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 6px; }}
    .fig-img {{ max-width: 100%; height: auto; }}
    pre {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.8rem; overflow-x: auto; font-size: 0.84rem; }}
    .muted {{ color: #64748b; }}
    @media (max-width: 860px) {{ .shell {{ grid-template-columns: 1fr; }} nav {{ flex-direction: row; max-height: none; overflow-x: auto; }} }}
  </style>
</head>
<body>
  <header><h1>{html.escape(self.title)}</h1><span class="ver">v{html.escape(__version__)}</span></header>
  <div class="shell">
    <nav role="tablist" aria-label="Platform Modules">{"".join(nav_items)}</nav>
    <main>{"".join(panels)}</main>
  </div>
  <script>
    function switchTab(id, btn) {{
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
      document.getElementById('sec-' + id).classList.add('active');
      btn.classList.add('active');
    }}
  </script>
</body>
</html>"""

    def export_html(self, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render_html(), encoding="utf-8")
        return path
