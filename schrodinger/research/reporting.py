from dataclasses import dataclass, field, asdict
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure as MplFigure
import plotly.graph_objects as go

from schrodinger.visualization.config import BackendType, ColorScaleManager, PlotManager
from schrodinger.visualization.dashboard import ScientificDashboard
from .optimization import ScientificOptimizationResult
from .sensitivity import LocalSensitivityResult
from .performance import ScalingBenchmarkReport, WorkloadProfile
from .reproducibility import SimulationManifest


@dataclass
class ScientificResearchReport:
    """Comprehensive 17-section computational quantum research report."""
    title: str
    research_objective: str
    physical_model: str
    mathematical_equations: str
    potential_definition: str
    physical_parameters: Dict[str, Any]
    numerical_method: str
    grid_configuration: Dict[str, Any]
    solver_configuration: Dict[str, Any]
    calculated_results: Dict[str, Any]
    analytical_reference_results: Optional[Dict[str, Any]]
    observable_analysis: Dict[str, Any]
    verification_results: Dict[str, Any]
    error_analysis: Dict[str, Any]
    convergence_analysis: Optional[Dict[str, Any]]
    visualizations: List[str]
    computational_performance: Optional[Dict[str, Any]]
    limitations: List[str]
    reproducibility_metadata: Optional[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class ResearchSummaryGenerator:
    """Produces concise, strictly factual research summaries without fabricating conclusions."""

    @staticmethod
    def summarize(report: ScientificResearchReport) -> str:
        ver_status = report.verification_results.get("status", "UNVERIFIED")
        parts = [
            f"Study '{report.title}' evaluated model '{report.physical_model}' using {report.numerical_method}.",
            f"Numerical verification status: {ver_status}."
        ]
        if report.analytical_reference_results is not None:
            parts.append("Numerical results are explicitly separated from analytical reference values.")
        else:
            parts.append("No closed-form analytical reference was attached; verification reflects internal numerical checks.")
        parts.append("Note: Numerical verification and analytical agreement do not constitute experimental validation.")
        return " ".join(parts)


class ResultComparisonEngine:
    """Compares numerical outputs across multiple orchestrated SimulationTask records."""

    @staticmethod
    def compare_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if len(records) < 2:
            raise ValueError("ResultComparisonEngine requires at least 2 simulation records.")
        units = {r.get("unit_system", "dimensionless") for r in records}
        if len(units) > 1:
            raise ValueError(f"Cannot compare records with incompatible unit systems: {units}")

        ids = [str(r["task_id"]) for r in records]
        ground_e = [
            float(r["scalar_outputs"]["ground_energy"])
            for r in records
            if "ground_energy" in r.get("scalar_outputs", {})
        ]
        times = [float(r.get("execution_time_seconds", 0.0)) for r in records]

        return {
            "task_ids": ids,
            "unit_system": next(iter(units)),
            "ground_energies": ground_e,
            "ground_energy_span": float(max(ground_e) - min(ground_e)) if len(ground_e) >= 2 else None,
            "verification_statuses": [r.get("verification_status") for r in records],
            "execution_times_seconds": times
        }


class ScientificFigureCollector:
    """Collects labeled Matplotlib/Plotly figures for attachment to research reports and PDFs."""

    def __init__(self) -> None:
        self._figures: Dict[str, Any] = {}

    def add(self, label: str, figure: Any) -> None:
        self._figures[str(label)] = figure

    @property
    def labels(self) -> List[str]:
        return list(self._figures.keys())

    def items(self):
        return self._figures.items()


class ResearchReportBuilder:
    """Fluent builder assembling a complete 17-section ScientificResearchReport."""

    def __init__(self, title: str, objective: str, physical_model: str):
        self._data: Dict[str, Any] = {
            "title": str(title),
            "research_objective": str(objective),
            "physical_model": str(physical_model),
            "mathematical_equations": "H psi(r) = [-(hbar^2 / 2m) nabla^2 + V(r)] psi(r) = E psi(r)",
            "potential_definition": "Configured quantum potential V(r)",
            "physical_parameters": {},
            "numerical_method": "Finite-Difference Sparse Hermitian Solver",
            "grid_configuration": {},
            "solver_configuration": {},
            "calculated_results": {},
            "analytical_reference_results": None,
            "observable_analysis": {},
            "verification_results": {},
            "error_analysis": {},
            "convergence_analysis": None,
            "visualizations": [],
            "computational_performance": None,
            "limitations": [
                "Numerical verification and analytical agreement do not constitute experimental laboratory validation.",
                "Finite spatial domain truncation and grid spacing dx impose discretization and boundary limits."
            ],
            "reproducibility_metadata": None
        }

    def set_model_details(self, equations: str, potential_definition: str, physical_parameters: Dict[str, Any]) -> "ResearchReportBuilder":
        self._data["mathematical_equations"] = equations
        self._data["potential_definition"] = potential_definition
        self._data["physical_parameters"] = dict(physical_parameters)
        return self

    def set_numerics(self, method: str, grid_cfg: Dict[str, Any], solver_cfg: Dict[str, Any]) -> "ResearchReportBuilder":
        self._data["numerical_method"] = method
        self._data["grid_configuration"] = dict(grid_cfg)
        self._data["solver_configuration"] = dict(solver_cfg)
        return self

    def set_results(
        self,
        calculated: Dict[str, Any],
        analytical_reference: Optional[Dict[str, Any]] = None,
        observables: Optional[Dict[str, Any]] = None
    ) -> "ResearchReportBuilder":
        self._data["calculated_results"] = dict(calculated)
        self._data["analytical_reference_results"] = dict(analytical_reference) if analytical_reference is not None else None
        if observables is not None:
            self._data["observable_analysis"] = dict(observables)
        return self

    def set_verification_and_errors(
        self,
        verification: Dict[str, Any],
        errors: Optional[Dict[str, Any]] = None,
        convergence: Optional[Dict[str, Any]] = None
    ) -> "ResearchReportBuilder":
        self._data["verification_results"] = dict(verification)
        if errors is not None:
            self._data["error_analysis"] = dict(errors)
        if convergence is not None:
            self._data["convergence_analysis"] = dict(convergence)
        return self

    def set_performance(self, performance: Dict[str, Any]) -> "ResearchReportBuilder":
        self._data["computational_performance"] = dict(performance)
        return self

    def set_visualizations(self, figure_labels: Sequence[str]) -> "ResearchReportBuilder":
        self._data["visualizations"] = [str(lbl) for lbl in figure_labels]
        return self

    def set_reproducibility(self, manifest: Union[SimulationManifest, Dict[str, Any]]) -> "ResearchReportBuilder":
        self._data["reproducibility_metadata"] = (
            manifest.to_dict() if isinstance(manifest, SimulationManifest) else dict(manifest)
        )
        return self

    def add_limitation(self, note: str) -> "ResearchReportBuilder":
        self._data["limitations"].append(str(note))
        return self

    def build(self) -> ScientificResearchReport:
        return ScientificResearchReport(**self._data)


class ReportExporter:
    """Exports ScientificResearchReports to JSON, Markdown, HTML, and multi-page PDF."""

    @staticmethod
    def to_markdown(report: ScientificResearchReport) -> str:
        summary = ResearchSummaryGenerator.summarize(report)
        lines = [
            f"# {report.title}",
            "",
            f"> {summary}",
            "",
            "## 1. Research Objective",
            report.research_objective,
            "",
            "## 2. Physical Model & Mathematical Equations",
            f"- **Model:** `{report.physical_model}`",
            f"- **Equations:** `{report.mathematical_equations}`",
            f"- **Potential:** {report.potential_definition}",
            "",
            "## 3. Numerical Method & Configurations",
            f"- **Method:** {report.numerical_method}",
            "```json",
            json.dumps({
                "physical_parameters": report.physical_parameters,
                "grid_configuration": report.grid_configuration,
                "solver_configuration": report.solver_configuration
            }, indent=2, default=str),
            "```",
            "",
            "## 4. Calculated Numerical Results (Separated from Analytical References)",
            "```json",
            json.dumps(report.calculated_results, indent=2, default=str),
            "```",
            "",
            "## 5. Analytical Reference Results",
            "```json",
            json.dumps(report.analytical_reference_results, indent=2, default=str),
            "```",
            "",
            "## 6. Verification, Error & Convergence Analysis",
            "```json",
            json.dumps({
                "verification": report.verification_results,
                "errors": report.error_analysis,
                "convergence": report.convergence_analysis
            }, indent=2, default=str),
            "```",
            "",
            "## 7. Computational Performance & Limitations",
            "```json",
            json.dumps(report.computational_performance, indent=2, default=str),
            "```",
            ""
        ]
        for lim in report.limitations:
            lines.append(f"- {lim}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def to_html(report: ScientificResearchReport) -> str:
        summary = ResearchSummaryGenerator.summarize(report)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(report.title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1.25rem; color: #0f172a; }}
    .summary {{ background: #eff6ff; border-left: 4px solid #1d4ed8; padding: 0.9rem 1rem; margin: 1rem 0; }}
    pre {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.85rem; overflow-x: auto; font-size: 0.85rem; }}
    h2 {{ border-bottom: 1px solid #e2e8f0; padding-bottom: 0.25rem; margin-top: 1.75rem; }}
  </style>
</head>
<body>
  <h1>{html.escape(report.title)}</h1>
  <div class="summary">{html.escape(summary)}</div>
  <h2>Research Objective &amp; Model</h2>
  <p>{html.escape(report.research_objective)}</p>
  <p><strong>Equations:</strong> <code>{html.escape(report.mathematical_equations)}</code></p>
  <h2>Calculated Numerical Results</h2>
  <pre>{html.escape(json.dumps(report.calculated_results, indent=2, default=str))}</pre>
  <h2>Analytical Reference Results</h2>
  <pre>{html.escape(json.dumps(report.analytical_reference_results, indent=2, default=str))}</pre>
  <h2>Verification &amp; Error Analysis</h2>
  <pre>{html.escape(json.dumps({"verification": report.verification_results, "errors": report.error_analysis}, indent=2, default=str))}</pre>
  <h2>Limitations</h2>
  <ul>{"".join(f"<li>{html.escape(l)}</li>" for l in report.limitations)}</ul>
</body>
</html>"""

    @staticmethod
    def export_json(report: ScientificResearchReport, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.to_json(indent=4), encoding="utf-8")
        return path

    @classmethod
    def export_markdown(cls, report: ScientificResearchReport, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(cls.to_markdown(report), encoding="utf-8")
        return path

    @classmethod
    def export_html(cls, report: ScientificResearchReport, filepath: Union[str, Path]) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(cls.to_html(report), encoding="utf-8")
        return path

    @staticmethod
    def export_pdf(
        report: ScientificResearchReport,
        filepath: Union[str, Path],
        figures: Optional[ScientificFigureCollector] = None
    ) -> Path:
        """Exports a clean PDF summary page plus any collected Matplotlib figures via PdfPages."""
        import matplotlib.pyplot as plt

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with PdfPages(path) as pdf:
            fig_cover = plt.figure(figsize=(8.5, 11.0))
            ax = fig_cover.add_axes([0.08, 0.08, 0.84, 0.84])
            ax.axis("off")
            body = (
                f"{report.title}\n"
                f"{'=' * min(len(report.title), 64)}\n\n"
                f"Model: {report.physical_model}\n"
                f"Equations: {report.mathematical_equations}\n"
                f"Method: {report.numerical_method}\n"
                f"Verification: {report.verification_results.get('status', 'N/A')}\n\n"
                f"Objective:\n{report.research_objective}\n\n"
                f"Summary:\n{ResearchSummaryGenerator.summarize(report)}\n\n"
                f"Calculated Results:\n{json.dumps(report.calculated_results, indent=2, default=str)[:1400]}"
            )
            ax.text(0.0, 1.0, body, va="top", ha="left", fontsize=9, family="monospace", wrap=True)
            pdf.savefig(fig_cover)
            plt.close(fig_cover)

            if figures is not None:
                for _, fig in figures.items():
                    if isinstance(fig, MplFigure):
                        pdf.savefig(fig)
        return path


class ResearchVisualizationEngine:
    """
    Milestone 20-integrated research visualizer for parameter-response curves,
    optimization convergence, sensitivity rankings, and performance scaling graphs.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_parameter_response(
        self,
        param_values: Sequence[float],
        observable_values: Sequence[float],
        param_label: str,
        observable_label: str,
        analytical_values: Optional[Sequence[float]] = None,
        title: str = "Parameter Response Curve",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = np.asarray(param_values, dtype=np.float64)
        y = np.asarray(observable_values, dtype=np.float64)
        y_ana = np.asarray(analytical_values, dtype=np.float64) if analytical_values is not None else None

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(x, y, marker="o", color="#1f77b4", linewidth=cfg.line_width, label=f"Numerical {observable_label}")
            if y_ana is not None:
                ax.plot(x, y_ana, linestyle="--", color="#111111", linewidth=1.6, label=f"Analytical {observable_label}")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=param_label, ylabel=observable_label)
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=f"Numerical {observable_label}", line=dict(color="#1f77b4")))
            if y_ana is not None:
                fig.add_trace(go.Scatter(x=x, y=y_ana, mode="lines", name=f"Analytical {observable_label}", line=dict(color="#111111", dash="dash")))
            self.pm.apply_plotly_layout(fig, title=title, xlabel=param_label, ylabel=observable_label)

        return fig, {"x": x, "y_numerical": y, "y_analytical": y_ana}

    def plot_optimization_convergence(
        self,
        opt_result: ScientificOptimizationResult,
        title: str = "Scientific Parameter Optimization Convergence",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        evals = np.array([h.evaluation for h in opt_result.history], dtype=int)
        vals = np.array([h.objective_value for h in opt_result.history], dtype=np.float64)
        best_so_far = np.minimum.accumulate(vals) if vals.size > 0 else vals

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(evals, vals, color="#aec7e8", alpha=0.8, linewidth=1.2, label="Evaluations")
            ax.plot(evals, best_so_far, color="#1f77b4", linewidth=cfg.line_width, label=f"Best ({opt_result.method})")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Objective Evaluation #", ylabel="Objective Value")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=evals, y=vals, mode="lines", name="Evaluations", line=dict(color="#aec7e8")))
            fig.add_trace(go.Scatter(x=evals, y=best_so_far, mode="lines", name="Best So Far", line=dict(color="#1f77b4")))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Evaluation #", ylabel="Objective Value")

        return fig, {"evaluations": evals, "objective_values": vals, "best_so_far": best_so_far}

    def plot_sensitivity_ranking(
        self,
        sens_result: LocalSensitivityResult,
        title: str = "Local Parameter Sensitivity Ranking",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        names = [e.parameter_name for e in sens_result.entries]
        values = [
            abs(e.relative_sensitivity) if e.relative_sensitivity is not None else abs(e.absolute_sensitivity_dO_dp)
            for e in sens_result.entries
        ]

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            y_pos = np.arange(len(names))
            ax.barh(y_pos, values, color="#2ca02c", alpha=0.85)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names)
            ax.invert_yaxis()
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Relative Sensitivity Magnitude", ylabel="Parameter", legend=False)
        else:
            fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color="#2ca02c"))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Relative Sensitivity Magnitude", ylabel="Parameter")

        return fig, {"parameters": names, "magnitudes": values}

    def plot_performance_scaling(
        self,
        scaling: ScalingBenchmarkReport,
        title: str = "Computational Scaling vs. Matrix Dimension",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        dims = np.asarray(scaling.matrix_dimensions, dtype=np.float64)
        times = np.asarray(scaling.elapsed_seconds, dtype=np.float64)
        exp_lbl = f"O(N^{scaling.estimated_time_complexity_exponent:.2f})" if scaling.estimated_time_complexity_exponent is not None else "Runtime"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.loglog(dims, times, marker="o", color="#d62728", linewidth=cfg.line_width, label=exp_lbl)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Active Matrix Dimension $N$", ylabel="Execution Time [s]")
        else:
            fig = go.Figure(go.Scatter(x=dims, y=times, mode="lines+markers", name=exp_lbl, line=dict(color="#d62728")))
            fig.update_xaxes(type="log")
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Matrix Dimension N", ylabel="Execution Time [s]")

        return fig, {"matrix_dimensions": dims, "elapsed_seconds": times}


class ResearchWorkbench:
    """
    Decoupled 10-section HTML5 Research Workbench integrating Milestone 20 figures,
    workflow status, sweeps, optimization, sensitivity, datasets, profiling,
    reports, and reproducibility manifests without mixing physics into UI code.
    """

    SECTIONS = [
        ("research_dashboard", "1. Research Dashboard"),
        ("simulation_manager", "2. Simulation Manager"),
        ("workflow_builder", "3. Workflow Builder"),
        ("parameter_sweep_lab", "4. Parameter Sweep Laboratory"),
        ("optimization_lab", "5. Optimization Laboratory"),
        ("sensitivity_analysis", "6. Sensitivity Analysis"),
        ("dataset_explorer", "7. Dataset Explorer"),
        ("performance_profiler", "8. Performance Profiler"),
        ("report_viewer", "9. Scientific Report Viewer"),
        ("reproducibility_center", "10. Reproducibility Center")
    ]

    def __init__(self, title: str = "Schrödinger Equation Solver — Quantum Research Workbench"):
        self.title = str(title)
        self._content: Dict[str, str] = {sid: "" for sid, _ in self.SECTIONS}

    def set_section_html(self, section_id: str, fragment_html: str) -> None:
        if section_id not in self._content:
            raise KeyError(f"Unknown workbench section '{section_id}'.")
        self._content[section_id] = fragment_html

    def attach_figure(self, section_id: str, figure: Any, caption: str = "") -> None:
        if section_id not in self._content:
            raise KeyError(f"Unknown workbench section '{section_id}'.")
        frag = ScientificDashboard._figure_to_html_fragment(figure)
        self._content[section_id] += f"<div class='fig-box'><p>{html.escape(caption)}</p>{frag}</div>"

    def attach_report(self, report: ScientificResearchReport) -> None:
        self.set_section_html("report_viewer", f"<pre>{html.escape(ReportExporter.to_markdown(report))}</pre>")
        if report.reproducibility_metadata is not None:
            self.set_section_html(
                "reproducibility_center",
                f"<pre>{html.escape(json.dumps(report.reproducibility_metadata, indent=2, default=str))}</pre>"
            )

    def render_html(self) -> str:
        nav = []
        panels = []
        for idx, (sid, stitle) in enumerate(self.SECTIONS):
            active = " active" if idx == 0 else ""
            nav.append(
                f'<button class="wb-nav{active}" role="tab" onclick="showWb(\'{sid}\', this)">'
                f'{html.escape(stitle)}</button>'
            )
            body = self._content[sid] or "<p class='empty'>No artifacts attached to this section yet.</p>"
            panels.append(
                f'<section id="wb-{sid}" class="wb-panel{active}" role="tabpanel">'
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
    .grid {{ display: grid; grid-template-columns: 270px 1fr; min-height: calc(100vh - 60px); }}
    nav {{ background: #fff; border-right: 1px solid #e2e8f0; padding: 1rem; display: flex; flex-direction: column; gap: 0.35rem; }}
    .wb-nav {{ text-align: left; padding: 0.55rem 0.75rem; border: none; background: transparent; border-radius: 6px; cursor: pointer; }}
    .wb-nav.active {{ background: #1d4ed8; color: #fff; font-weight: 600; }}
    main {{ padding: 1.5rem; overflow-x: auto; }}
    .wb-panel {{ display: none; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; }}
    .wb-panel.active {{ display: block; }}
    pre {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.85rem; overflow-x: auto; }}
    .static-figure {{ max-width: 100%; height: auto; }}
    .empty {{ color: #64748b; }}
    @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} nav {{ flex-direction: row; overflow-x: auto; }} }}
  </style>
</head>
<body>
  <header><h1>{html.escape(self.title)}</h1></header>
  <div class="grid">
    <nav role="tablist">{"".join(nav)}</nav>
    <main>{"".join(panels)}</main>
  </div>
  <script>
    function showWb(id, btn) {{
      document.querySelectorAll('.wb-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.wb-nav').forEach(b => b.classList.remove('active'));
      document.getElementById('wb-' + id).classList.add('active');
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
