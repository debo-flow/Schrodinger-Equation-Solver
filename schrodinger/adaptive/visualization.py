"""
Decoupled Adaptive Mesh Refinement Visualization Engine integrated directly with
Milestone 20's `PlotManager` (Matplotlib and Plotly).
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from schrodinger.fem.assembly import FEMPotentialLike, evaluate_potential_1d
from schrodinger.fem.mesh2d import FEMMesh2D
from schrodinger.fem.solver import FEMEigenvalueResult
from schrodinger.visualization.config import BackendType, PlotManager
from .grid import AdaptiveGrid, NonUniformGrid
from .indicators import LocalErrorReport
from .solver import AdaptiveEigenvalueResult


class AdaptiveVisualizationEngine:
    """Visualizes adaptive meshes, refinement levels, error indicators, convergence history, and 2D refinement."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_mesh_comparison(
        self,
        initial_grid: NonUniformGrid,
        adapted_grid: AdaptiveGrid,
        title: str = "Mesh Comparison: Initial vs. Adapted Grid",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        c_init = initial_grid.cell_centers
        h_init = initial_grid.cell_lengths
        c_adp = adapted_grid.cell_centers
        h_adp = adapted_grid.cell_lengths
        lvls = adapted_grid.cell_levels

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(3, 1, cfg)
            axes[0].plot(initial_grid.x, np.zeros_like(initial_grid.x), "-|", color="#64748b", label=f"Initial ({initial_grid.num_cells} cells)")
            axes[0].plot(adapted_grid.x, np.ones_like(adapted_grid.x), "-|", color="#2563eb", label=f"Adapted ({adapted_grid.num_cells} cells)")
            axes[0].set_yticks([0, 1])
            axes[0].set_yticklabels(["Initial", "Adapted"])
            self.pm.style_matplotlib_axis(axes[0], title=title, xlabel="Position $x$", ylabel="Mesh")

            axes[1].plot(c_init, h_init, "--o", markersize=3, color="#64748b", label="Initial $h_e$")
            axes[1].plot(c_adp, h_adp, "-o", markersize=3, color="#2563eb", label="Adapted $h_e$")
            axes[1].set_yscale("log")
            self.pm.style_matplotlib_axis(axes[1], title="Local Cell Spacing $h_e$", xlabel="Position $x$", ylabel="$h_e$ (log)")

            axes[2].step(adapted_grid.x[:-1], lvls, where="post", color="#16a34a", linewidth=2.0, label="Refinement Level")
            self.pm.style_matplotlib_axis(axes[2], title="Per-Cell Refinement Level", xlabel="Position $x$", ylabel="Level")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=c_init, y=h_init, mode="lines+markers", name="Initial h_e"))
            fig.add_trace(go.Scatter(x=c_adp, y=h_adp, mode="lines+markers", name="Adapted h_e"))
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Position x", ylabel="Element Length h_e")

        return fig, {"initial_h": h_init, "adapted_h": h_adp, "levels": lvls}

    def plot_error_indicators(
        self,
        grid: AdaptiveGrid,
        error_report: LocalErrorReport,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        centers = grid.cell_centers
        eta = error_report.raw_indicators
        ttl = title or f"Local Error Indicators ({error_report.kind.value})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.bar(centers, eta, width=0.85 * grid.cell_lengths, color="#dc2626", alpha=0.85, label=r"$\eta_e$")
            if float(np.max(eta)) > 0.0:
                ax.set_yscale("log")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Position $x$", ylabel=r"Local Indicator $\eta_e$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(x=centers, y=eta, name="eta_e"))
            if float(np.max(eta)) > 0.0:
                fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Position x", ylabel="Local Indicator eta_e")

        return fig, {"centers": centers, "raw_indicators": eta, "global_estimate": error_report.global_estimate}

    def plot_adaptive_solution_overlay(
        self,
        result: AdaptiveEigenvalueResult,
        potential: FEMPotentialLike,
        state_index: int = 0,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        grid = result.final_grid
        x_dense = np.linspace(grid.x_min, grid.x_max, 400)
        v_dense = np.real(evaluate_potential_1d(potential, x_dense))

        if isinstance(result.raw_result, FEMEigenvalueResult):
            wf = result.raw_result.wavefunctions[state_index]
            psi_vals = wf.evaluate(x_dense)
            energy = wf.energy
        else:
            psi_vals = np.interp(x_dense, grid.x, result.raw_result.wavefunctions[state_index])
            energy = float(result.energies[state_index])
        dens = np.abs(psi_vals) ** 2
        ttl = title or f"Adaptive Solution State n={state_index} (E={energy:.5f}, {grid.num_cells} cells)"

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(2, 1, cfg)
            axes[0].plot(x_dense, dens, color="#2563eb", linewidth=cfg.line_width, label=r"$|\psi_n(x)|^2$")
            axes[0].scatter(grid.x, np.zeros_like(grid.x), marker="|", color="#0f172a", s=35, label="Adapted Nodes")
            self.pm.style_matplotlib_axis(axes[0], title=ttl, xlabel="Position $x$", ylabel=r"$|\psi_n(x)|^2$")
            axes[1].plot(x_dense, v_dense, color="#0f172a", linewidth=1.8, label="$V(x)$")
            axes[1].axhline(energy, linestyle="--", color="#2563eb", label=f"$E_{state_index}={energy:.4f}$")
            self.pm.style_matplotlib_axis(axes[1], title="Potential & Energy Level", xlabel="Position $x$", ylabel="$V(x), E$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x_dense, y=dens, name="|psi(x)|^2"))
            fig.add_trace(go.Scatter(x=grid.x, y=np.zeros_like(grid.x), mode="markers", name="Adapted Nodes"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Position x", ylabel="|psi(x)|^2")

        return fig, {"x": x_dense, "density": dens, "nodes": grid.x, "energy": energy}

    def plot_convergence_history(
        self,
        result: AdaptiveEigenvalueResult,
        title: str = "Adaptive Refinement Convergence & Element History",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        iters = [h.iteration for h in result.history]
        cells = [h.num_cells for h in result.history]
        glob_errs = [max(h.global_error_estimate, 1e-16) for h in result.history]
        de_vals = [max(h.max_energy_abs_change, 1e-16) for h in result.history if h.max_energy_abs_change is not None]
        de_iters = [h.iteration for h in result.history if h.max_energy_abs_change is not None]

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(2, 1, cfg)
            axes[0].semilogy(iters, glob_errs, "-o", color="#dc2626", label=r"Global Estimator $\eta$")
            if de_vals:
                axes[0].semilogy(de_iters, de_vals, "-s", color="#2563eb", label=r"Max $|\Delta E|$")
            self.pm.style_matplotlib_axis(axes[0], title=title, xlabel="Refinement Iteration", ylabel="Error / Delta (log)")
            axes[1].plot(iters, cells, "-o", color="#16a34a", label="Cell Count")
            self.pm.style_matplotlib_axis(axes[1], title="Mesh Growth History", xlabel="Refinement Iteration", ylabel="Number of Cells")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=iters, y=glob_errs, mode="lines+markers", name="Global Estimator"))
            if de_vals:
                fig.add_trace(go.Scatter(x=de_iters, y=de_vals, mode="lines+markers", name="Max |dE|"))
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Iteration", ylabel="Error (log)")

        return fig, {"iterations": iters, "cells": cells, "global_errors": glob_errs, "energy_deltas": de_vals}

    def plot_2d_refinement_comparison(
        self,
        coarse_mesh: FEMMesh2D,
        refined_mesh: FEMMesh2D,
        title: str = "2D Triangular Mesh Conforming 1-to-4 Refinement",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(1, 2, cfg)
            axes[0].triplot(coarse_mesh.nodes[:, 0], coarse_mesh.nodes[:, 1], coarse_mesh.triangles, color="#1f77b4", linewidth=0.8)
            axes[0].set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(axes[0], title=f"Coarse ({coarse_mesh.num_elements} tris)", xlabel="$x$", ylabel="$y$", legend=False)
            axes[1].triplot(refined_mesh.nodes[:, 0], refined_mesh.nodes[:, 1], refined_mesh.triangles, color="#16a34a", linewidth=0.6)
            axes[1].set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(axes[1], title=f"Refined ({refined_mesh.num_elements} tris)", xlabel="$x$", ylabel="$y$", legend=False)
            fig.suptitle(title)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=refined_mesh.nodes[:, 0], y=refined_mesh.nodes[:, 1], mode="markers", name="Refined Nodes"))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="x", ylabel="y")

        return fig, {"coarse_elements": coarse_mesh.num_elements, "refined_elements": refined_mesh.num_elements}
