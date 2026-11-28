from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import plotly.graph_objects as go

from schrodinger.perturbation.non_degenerate import NonDegenerateStateResult
from schrodinger.perturbation.wavefunction_correction import WavefunctionCorrectionResult
from schrodinger.perturbation.degenerate import DegenerateSubspaceResult
from schrodinger.perturbation.convergence_analysis import PerturbationConvergenceReport
from schrodinger.perturbation.rayleigh_ritz import RayleighRitzConvergenceResult
from schrodinger.perturbation.variational import VariationalResult
from .config import BackendType, ColorScaleManager, PlotManager


class PerturbationVisualizer:
    """
    Visualizes Milestone 17 perturbation theory and variational approximations:
      - Unperturbed vs. 1st-order vs. 2nd-order vs. exact numerical energy levels
      - Unperturbed vs. perturbed wavefunctions
      - Degenerate energy splitting diagrams
      - Lambda-strength perturbation convergence curves
      - Variational and Rayleigh-Ritz basis convergence
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_energy_corrections(
        self,
        results: Sequence[NonDegenerateStateResult],
        exact_numerical_energies: Optional[Sequence[float]] = None,
        title: str = "Perturbative vs. Numerical Energy Levels",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not results:
            raise ValueError("results sequence cannot be empty.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        indices = [r.state_index for r in results]
        e0 = np.array([r.unperturbed_energy for r in results], dtype=np.float64)
        e1_tot = np.array([r.unperturbed_energy + r.lambda_strength * r.first_order_correction for r in results], dtype=np.float64)
        e2_tot = np.array([r.total_approximate_energy for r in results], dtype=np.float64)
        e_num = np.asarray(exact_numerical_energies, dtype=np.float64) if exact_numerical_energies is not None else None

        xlabel = "State Index $n$" if cfg.use_latex_labels else "State Index n"
        ylabel = cfg.axis_label("E_n", "energy")

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(indices, e0, marker="o", linestyle=":", color="#7f7f7f", linewidth=1.6, label=r"Unperturbed $E_n^{(0)}$")
            ax.plot(indices, e1_tot, marker="s", linestyle="--", color="#ff7f0e", linewidth=1.8, label=r"1st-Order $E_n^{(0)}+\lambda E_n^{(1)}$")
            ax.plot(indices, e2_tot, marker="^", linestyle="-", color="#1f77b4", linewidth=2.0, label=r"2nd-Order Approx")
            if e_num is not None:
                ax.plot(indices, e_num[: len(indices)], marker="x", linestyle="-", color="#d62728", markersize=8, linewidth=1.6, label="Exact Numerical")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=indices, y=e0, mode="lines+markers", name="Unperturbed E^(0)", line=dict(dash="dot", color="#7f7f7f")))
            fig.add_trace(go.Scatter(x=indices, y=e1_tot, mode="lines+markers", name="1st-Order Approx", line=dict(dash="dash", color="#ff7f0e")))
            fig.add_trace(go.Scatter(x=indices, y=e2_tot, mode="lines+markers", name="2nd-Order Approx", line=dict(color="#1f77b4")))
            if e_num is not None:
                fig.add_trace(go.Scatter(x=indices, y=e_num[: len(indices)], mode="lines+markers", name="Exact Numerical", line=dict(color="#d62728")))
            self.pm.apply_plotly_layout(fig, title=title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "state_indices": indices,
            "unperturbed_energies": e0,
            "first_order_energies": e1_tot,
            "second_order_energies": e2_tot,
            "exact_numerical_energies": e_num
        }

    def plot_perturbed_wavefunction(
        self,
        correction: WavefunctionCorrectionResult,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = correction.unperturbed_state.x
        psi0 = np.real(correction.unperturbed_state.psi) if hasattr(correction.unperturbed_state, "psi") else np.real(correction.unperturbed_state.components[0])
        psi_c = np.real(correction.corrected_state.psi) if hasattr(correction.corrected_state, "psi") else np.real(correction.corrected_state.components[0])
        diff = psi_c - psi0

        plot_title = (
            title
            if title is not None
            else f"Perturbed Wavefunction (n={correction.state_index}, λ={correction.lambda_strength:.3g}, |⟨0|corr⟩|²={correction.overlap_probability:.4f})"
        )
        xlabel = cfg.axis_label("x", "position")
        ylabel = r"$\mathrm{Re}[\psi(x)]$" if cfg.use_latex_labels else "Re[ψ(x)]"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(x, psi0, color="#7f7f7f", linestyle="--", linewidth=cfg.line_width, label=r"Unperturbed $\psi_n^{(0)}$")
            ax.plot(x, psi_c, color="#1f77b4", linewidth=cfg.line_width, label=r"Corrected $\psi_n^{\mathrm{corr}}$")
            ax.plot(x, diff, color="#d62728", linestyle=":", linewidth=1.4, label=r"Difference $\Delta\psi$")
            self.pm.style_matplotlib_axis(ax, title=plot_title, xlabel=xlabel, ylabel=ylabel)
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=psi0, mode="lines", name="Unperturbed ψ^(0)", line=dict(color="#7f7f7f", dash="dash")))
            fig.add_trace(go.Scatter(x=x, y=psi_c, mode="lines", name="Corrected ψ", line=dict(color="#1f77b4")))
            fig.add_trace(go.Scatter(x=x, y=diff, mode="lines", name="Δψ", line=dict(color="#d62728", dash="dot")))
            self.pm.apply_plotly_layout(fig, title=plot_title, xlabel=xlabel, ylabel=ylabel)

        return fig, {
            "x": x,
            "unperturbed_real": psi0,
            "corrected_real": psi_c,
            "difference": diff,
            "overlap_probability": correction.overlap_probability
        }

    def plot_degeneracy_splitting(
        self,
        subspace_result: DegenerateSubspaceResult,
        title: str = "First-Order Degeneracy Splitting",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        e0 = subspace_result.unperturbed_energy
        splits = subspace_result.split_energies
        ylabel = cfg.axis_label("E", "energy")

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.hlines(e0, 0.0, 0.35, color="#333333", linewidth=3.0, label=f"Unperturbed E^(0)={e0:.4f}")
            for idx, e_s in enumerate(splits):
                col = ColorScaleManager.color_for_index(idx, cfg.palette)
                ax.plot([0.35, 0.65], [e0, e_s], color=col, linestyle="--", linewidth=1.2)
                ax.hlines(e_s, 0.65, 1.0, color=col, linewidth=2.5, label=f"Split {idx}: {e_s:.4f} (Δ={subspace_result.first_order_shifts[idx]:+.4f})")
            ax.set_xticks([0.175, 0.825])
            ax.set_xticklabels(["Unperturbed (λ=0)", f"Perturbed (λ={subspace_result.lambda_strength:.3g})"])
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Regime", ylabel=ylabel)
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0.0, 0.35], y=[e0, e0], mode="lines", name=f"Unperturbed E={e0:.4f}", line=dict(color="#333333", width=4)))
            for idx, e_s in enumerate(splits):
                col = ColorScaleManager.color_for_index(idx, cfg.palette)
                fig.add_trace(go.Scatter(x=[0.35, 0.65, 1.0], y=[e0, e_s, e_s], mode="lines", name=f"Split {idx}: {e_s:.4f}", line=dict(color=col, width=2.5)))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Perturbation Regime", ylabel=ylabel)

        return fig, {
            "unperturbed_energy": e0,
            "split_energies": splits,
            "first_order_shifts": subspace_result.first_order_shifts,
            "degeneracy_lifted": subspace_result.degeneracy_lifted
        }

    def plot_lambda_convergence(
        self,
        report: PerturbationConvergenceReport,
        log_scale: bool = True,
        title: str = "Perturbation Error vs. Coupling Strength λ",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        lams = np.array([abs(p.lambda_strength) for p in report.points], dtype=np.float64)
        err1 = np.array([p.first_order_abs_error for p in report.points], dtype=np.float64)
        err2 = np.array([p.second_order_abs_error for p in report.points], dtype=np.float64)

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(lams, err1, marker="s", color="#ff7f0e", linewidth=cfg.line_width, label="1st-Order |Error|")
            ax.plot(lams, err2, marker="o", color="#1f77b4", linewidth=cfg.line_width, label="2nd-Order |Error|")
            if log_scale and np.all(lams > 0) and np.all(err1 > 0) and np.all(err2 > 0):
                ax.set_xscale("log")
                ax.set_yscale("log")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=r"$|\lambda|$", ylabel=r"$|E_{\mathrm{approx}} - E_{\mathrm{num}}|$")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=lams, y=err1, mode="lines+markers", name="1st-Order |Error|", line=dict(color="#ff7f0e")))
            fig.add_trace(go.Scatter(x=lams, y=err2, mode="lines+markers", name="2nd-Order |Error|", line=dict(color="#1f77b4")))
            if log_scale and np.all(lams > 0):
                fig.update_xaxes(type="log")
                fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="|λ|", ylabel="|E_approx - E_num|")

        return fig, {
            "lambdas": lams,
            "first_order_errors": err1,
            "second_order_errors": err2,
            "estimated_scaling": report.estimated_second_order_scaling
        }

    def plot_rayleigh_ritz_convergence(
        self,
        convergence: RayleighRitzConvergenceResult,
        reference_ground_energy: Optional[float] = None,
        variational_result: Optional[VariationalResult] = None,
        title: str = "Rayleigh-Ritz & Variational Energy Convergence",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        sizes = np.array(convergence.basis_sizes, dtype=int)
        g_e = np.array(convergence.ground_energies, dtype=np.float64)

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(sizes, g_e, marker="o", color="#1f77b4", linewidth=cfg.line_width, label="Rayleigh-Ritz $E_0(K)$")
            if reference_ground_energy is not None:
                ax.axhline(reference_ground_energy, color="#d62728", linestyle="--", linewidth=1.4, label=f"Numerical Reference ({reference_ground_energy:.5f})")
            if variational_result is not None:
                ax.axhline(variational_result.optimal_energy, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Variational ({variational_result.optimal_energy:.5f})")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Basis Size $K$", ylabel=cfg.axis_label("E_0", "energy"))
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sizes, y=g_e, mode="lines+markers", name="Rayleigh-Ritz E_0(K)", line=dict(color="#1f77b4")))
            if reference_ground_energy is not None:
                fig.add_hline(y=reference_ground_energy, line_dash="dash", line_color="#d62728", annotation_text="Numerical Reference")
            if variational_result is not None:
                fig.add_hline(y=variational_result.optimal_energy, line_dash="dot", line_color="#2ca02c", annotation_text="Variational")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Basis Size K", ylabel="Ground Energy E_0")

        return fig, {
            "basis_sizes": sizes,
            "ground_energies": g_e,
            "reference_ground_energy": reference_ground_energy,
            "variational_energy": variational_result.optimal_energy if variational_result is not None else None
        }
