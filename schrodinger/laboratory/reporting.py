from dataclasses import dataclass, asdict
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from schrodinger.visualization.dashboard import ScientificDashboard
from .models import QuantumExperiment, ExperimentResult
from .templates import ExperimentTemplateLibrary


@dataclass
class ExperimentReport:
    """Comprehensive machine-readable experiment report exportable to JSON, Markdown, and HTML."""
    experiment_title: str
    experiment_id: str
    objective: str
    mathematical_model: str
    physical_parameters: Dict[str, Any]
    numerical_configuration: Dict[str, Any]
    solver_information: Dict[str, Any]
    simulation_results: Dict[str, Any]
    energy_eigenvalues: Optional[List[float]]
    relevant_observables: Dict[str, Any]
    verification_status: str
    verification_justification: str
    numerical_error_estimates: Dict[str, Any]
    execution_time_seconds: float
    resource_usage: Optional[Dict[str, Any]]
    visualization_references: List[str]
    reproducibility_metadata: Optional[Dict[str, Any]]
    known_limitations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_markdown(self) -> str:
        lines: List[str] = [
            f"# {self.experiment_title}",
            "",
            f"- **Experiment ID:** `{self.experiment_id}`",
            f"- **Verification Status:** `{self.verification_status}`",
            f"- **Justification:** {self.verification_justification}",
            f"- **Execution Time:** `{self.execution_time_seconds:.4f} s`",
            "",
            "## Objective",
            self.objective,
            "",
            "## Mathematical Model",
            f"`{self.mathematical_model}`",
            "",
            "## Simulation Results",
            "```json",
            json.dumps(self.simulation_results, indent=2, default=str),
            "```",
            "",
            "## Numerical Error Estimates",
            "```json",
            json.dumps(self.numerical_error_estimates, indent=2, default=str),
            "```",
            "",
            "## Known Limitations",
        ]
        for lim in self.known_limitations:
            lines.append(f"- {lim}")
        return "\n".join(lines) + "\n"

    def to_html(self) -> str:
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(self.experiment_title)} — Scientific Report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; color: #0f172a; line-height: 1.5; }}
    .badge {{ display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px; font-weight: 600; font-size: 0.85rem; background: #e0f2fe; color: #075985; }}
    pre {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.85rem; overflow-x: auto; font-size: 0.85rem; }}
    h2 {{ border-bottom: 1px solid #e2e8f0; padding-bottom: 0.3rem; margin-top: 1.75rem; }}
  </style>
</head>
<body>
  <h1>{html.escape(self.experiment_title)}</h1>
  <p><strong>Experiment ID:</strong> <code>{html.escape(self.experiment_id)}</code> &nbsp; <span class="badge">{html.escape(self.verification_status)}</span></p>
  <p><strong>Objective:</strong> {html.escape(self.objective)}</p>
  <p><strong>Mathematical Model:</strong> <code>{html.escape(self.mathematical_model)}</code></p>
  <p><strong>Execution Time:</strong> {self.execution_time_seconds:.4f} s</p>
  <h2>Simulation Results</h2>
  <pre>{html.escape(json.dumps(self.simulation_results, indent=2, default=str))}</pre>
  <h2>Verification &amp; Error Estimates</h2>
  <p>{html.escape(self.verification_justification)}</p>
  <pre>{html.escape(json.dumps(self.numerical_error_estimates, indent=2, default=str))}</pre>
  <h2>Known Limitations</h2>
  <ul>{"".join(f"<li>{html.escape(lim)}</li>" for lim in self.known_limitations)}</ul>
</body>
</html>"""

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path

    def export_markdown(self, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(), encoding="utf-8")
        return path

    def export_html(self, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_html(), encoding="utf-8")
        return path


class ExperimentReportGenerator:
    """Builds comprehensive ExperimentReport artifacts from QuantumExperiment + ExperimentResult."""

    @staticmethod
    def build(
        experiment: QuantumExperiment,
        result: ExperimentResult,
        visualization_references: Optional[List[str]] = None
    ) -> ExperimentReport:
        cfg = experiment.configuration
        try:
            tmpl = ExperimentTemplateLibrary.get_template(cfg.model_name)
            math_model = tmpl.mathematical_model
        except KeyError:
            math_model = f"1D Schrödinger model: {cfg.model_name}"

        v_rep = result.verification_report
        justification = (
            v_rep.status_justification
            if v_rep is not None
            else (result.error_message or f"Verification status: {result.verification_status.value}.")
        )
        err_est: Dict[str, Any] = {}
        if v_rep is not None:
            err_est["absolute_errors"] = v_rep.absolute_errors
            err_est["relative_errors"] = v_rep.relative_errors
            err_est["residuals"] = v_rep.residuals

        energies = result.scalar_outputs.get("energies")
        exec_time = (
            result.resource_usage.execution_duration_seconds
            if result.resource_usage is not None
            else 0.0
        )

        limitations = [
            "Finite spatial domain truncation introduces boundary artifacts if wavefunction tails do not decay to zero.",
            "Discrete grid resolution caps representable momentum at the Nyquist limit k_max = pi / dx.",
            "Perturbative and variational models yield approximate solutions explicitly distinguished from exact benchmarks."
        ]

        return ExperimentReport(
            experiment_title=cfg.title,
            experiment_id=result.experiment_id,
            objective=cfg.objective,
            mathematical_model=math_model,
            physical_parameters=cfg.to_dict()["physical"],
            numerical_configuration=cfg.to_dict()["numerical"],
            solver_information=result.solver_info,
            simulation_results=result.scalar_outputs,
            energy_eigenvalues=[float(e) for e in energies] if isinstance(energies, list) else None,
            relevant_observables=result.analysis_summary,
            verification_status=result.verification_status.value,
            verification_justification=justification,
            numerical_error_estimates=err_est,
            execution_time_seconds=float(exec_time),
            resource_usage=result.resource_usage.to_dict() if result.resource_usage else None,
            visualization_references=list(visualization_references) if visualization_references else list(result.visualization_artifacts.keys()),
            reproducibility_metadata=result.reproducibility_metadata.to_dict() if result.reproducibility_metadata else None,
            known_limitations=limitations
        )


class InteractiveExperimentLaboratory:
    """
    Decoupled 9-section interactive HTML5 Quantum Simulation Laboratory interface
    integrating Milestone 20 visualization fragments without embedding core physics.

    Sections:
      1. Experiment Builder
      2. Experiment Template Library
      3. Parameter Configuration
      4. Simulation Control Panel
      5. Parameter Sweep Explorer
      6. Experiment Comparison
      7. Verification Results
      8. Experiment History
      9. Scientific Report Viewer
    """

    LAB_SECTIONS = [
        ("experiment_builder", "1. Experiment Builder"),
        ("template_library", "2. Experiment Template Library"),
        ("parameter_configuration", "3. Parameter Configuration"),
        ("simulation_control", "4. Simulation Control Panel"),
        ("parameter_sweep", "5. Parameter Sweep Explorer"),
        ("experiment_comparison", "6. Experiment Comparison"),
        ("verification_results", "7. Verification Results"),
        ("experiment_history", "8. Experiment History"),
        ("report_viewer", "9. Scientific Report Viewer")
    ]

    def __init__(self, title: str = "Schrödinger Equation Solver — Automated Simulation Laboratory"):
        self.title = str(title)
        self._section_html: Dict[str, str] = {sid: "" for sid, _ in self.LAB_SECTIONS}
        self._populate_default_templates()

    def _populate_default_templates(self) -> None:
        cards = []
        for item in ExperimentTemplateLibrary.catalog():
            cards.append(
                f'<div class="card"><h3>{html.escape(item["title"])}</h3>'
                f'<p>{html.escape(item["description"])}</p>'
                f'<p><code>{html.escape(item["mathematical_model"])}</code></p></div>'
            )
        self._section_html["template_library"] = f'<div class="card-grid">{"".join(cards)}</div>'

    def set_section_content(self, section_id: str, content_html: str) -> None:
        if section_id not in self._section_html:
            raise KeyError(f"Unknown laboratory section '{section_id}'.")
        self._section_html[section_id] = content_html

    def attach_experiment_result(
        self,
        experiment: QuantumExperiment,
        result: ExperimentResult,
        report: Optional[ExperimentReport] = None
    ) -> None:
        """Populates Configuration, Control, Verification, History, and Report Viewer sections."""
        rep = report if report is not None else ExperimentReportGenerator.build(experiment, result)

        self._section_html["parameter_configuration"] = (
            f"<pre>{html.escape(experiment.configuration.to_json())}</pre>"
        )
        stages_rows = "".join(
            f"<tr><td>{html.escape(s['stage'])}</td><td>{html.escape(s['status'])}</td>"
            f"<td>{s['duration_seconds']:.4f}s</td></tr>"
            for s in result.workflow_stages
        )
        self._section_html["simulation_control"] = (
            f"<p><strong>Status:</strong> {html.escape(result.execution_status.value)}</p>"
            f"<table><thead><tr><th>Stage</th><th>Status</th><th>Duration</th></tr></thead>"
            f"<tbody>{stages_rows}</tbody></table>"
        )
        fig_html = ""
        if "primary_figure" in result.visualization_artifacts:
            fig_html = ScientificDashboard._figure_to_html_fragment(result.visualization_artifacts["primary_figure"])

        self._section_html["verification_results"] = (
            f"<p><strong>Verification Status:</strong> <code>{html.escape(result.verification_status.value)}</code></p>"
            f"<p>{html.escape(rep.verification_justification)}</p>{fig_html}"
        )
        self._section_html["report_viewer"] = f"<pre>{html.escape(rep.to_markdown())}</pre>"

    def attach_history(self, history_rows: List[Dict[str, Any]]) -> None:
        rows = "".join(
            f"<tr><td><code>{html.escape(str(r.get('experiment_id')))}</code></td>"
            f"<td>{html.escape(str(r.get('title')))}</td>"
            f"<td>{html.escape(str(r.get('model_name')))}</td>"
            f"<td>{html.escape(str(r.get('status')))}</td>"
            f"<td>{html.escape(str(r.get('verification_status')))}</td></tr>"
            for r in history_rows
        )
        self._section_html["experiment_history"] = (
            "<table><thead><tr><th>ID</th><th>Title</th><th>Model</th><th>Execution</th><th>Verification</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    def render_html(self) -> str:
        nav_btns = []
        panels = []
        for idx, (sid, stitle) in enumerate(self.LAB_SECTIONS):
            active = " active" if idx == 0 else ""
            nav_btns.append(
                f'<button class="nav-btn{active}" role="tab" onclick="openLabTab(\'{sid}\', this)">'
                f'{html.escape(stitle)}</button>'
            )
            body = self._section_html[sid] or "<p class='muted'>Configure and run an experiment to populate this section.</p>"
            panels.append(
                f'<section id="lab-{sid}" class="lab-panel{active}" role="tabpanel">'
                f'<h2>{html.escape(stitle)}</h2>{body}</section>'
            )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(self.title)}</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }}
    header {{ background: #0f172a; color: #fff; padding: 1rem 1.5rem; }}
    .shell {{ display: grid; grid-template-columns: 260px 1fr; min-height: calc(100vh - 60px); }}
    nav {{ background: #fff; border-right: 1px solid #e2e8f0; padding: 1rem; display: flex; flex-direction: column; gap: 0.4rem; }}
    .nav-btn {{ text-align: left; padding: 0.6rem 0.75rem; border: none; background: transparent; border-radius: 6px; cursor: pointer; }}
    .nav-btn.active {{ background: #1d4ed8; color: #fff; font-weight: 600; }}
    main {{ padding: 1.5rem; overflow-x: auto; }}
    .lab-panel {{ display: none; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; }}
    .lab-panel.active {{ display: block; }}
    .card-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 1rem; }}
    .card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.9rem; background: #f8fafc; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 0.5rem 0.75rem; text-align: left; font-size: 0.9rem; }}
    th {{ background: #f1f5f9; }}
    pre {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 0.9rem; border-radius: 6px; overflow-x: auto; }}
    .muted {{ color: #64748b; }}
    @media (max-width: 820px) {{ .shell {{ grid-template-columns: 1fr; }} nav {{ flex-direction: row; overflow-x: auto; }} }}
  </style>
</head>
<body>
  <header><h1>{html.escape(self.title)}</h1></header>
  <div class="shell">
    <nav role="tablist">{"".join(nav_btns)}</nav>
    <main>{"".join(panels)}</main>
  </div>
  <script>
    function openLabTab(id, btn) {{
      document.querySelectorAll('.lab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('lab-' + id).classList.add('active');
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
