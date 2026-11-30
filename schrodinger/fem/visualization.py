"""
Decoupled FEM Visualization Engine integrated directly with Milestone 20's `PlotManager`
(Matplotlib and Plotly), without creating duplicate plotting systems.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .mesh import FEMMesh1D
from .basis import get_lagrange_basis
from .assembly import FEMPotentialLike, evaluate_potential_1d
from .solver import FEMEigenvalueResult
from .mesh2d import FEM2DEigenvalueResult, FEMMesh2D
from .benchmarks import FEMConvergenceReport, ThreeWayComparisonReport


class FEMVisualizer:
    """Visualizes 1D/2D FEM meshes, basis functions, eigenstates, convergence, and method comparisons."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_mesh_1d(
        self,
        mesh: FEMMesh1D,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        verts = mesh.vertices
        dofs = mesh.node_coordinates
        mid_x = 0.5 * (verts[:-1] + verts[1:])
        h_vals = mesh.element_lengths
        ttl = title or f"1D FEM Mesh (P{mesh.order}, E={mesh.num_elements}, DOFs={mesh.num_nodes})"

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(2, 1, cfg)
            axes[0].plot(verts, np.zeros_like(verts), "-|", color="#0f172a", markersize=10, label="Vertices")
            if mesh.order == 2:
                axes[0].scatter(dofs[1::2], np.zeros(mesh.num_elements), color="#d62728", s=22, zorder=4, label="P2 Midpoints")
            axes[0].set_yticks([])
            self.pm.style_matplotlib_axis(axes[0], title=ttl, xlabel="Position $x$", ylabel="Nodes")
            axes[1].bar(mid_x, h_vals, width=0.8 * h_vals, color="#1f77b4", alpha=0.8, label="Element Length $h_e$")
            self.pm.style_matplotlib_axis(axes[1], title="Local Element Sizes", xlabel="Element Center $x$", ylabel="$h_e$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Bar(x=mid_x, y=h_vals, name="Element Length h_e"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Position x", ylabel="Element Length h_e")

        return fig, {"vertices": verts, "dofs": dofs, "element_lengths": h_vals}

    def plot_basis_functions(
        self,
        order: int = 2,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        basis = get_lagrange_basis(order)
        xi = np.linspace(-1.0, 1.0, 200)
        vals = basis.evaluate(xi)
        ttl = title or f"Reference Lagrange Shape Functions (P{order})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for i in range(basis.num_local_dofs):
                ax.plot(xi, vals[:, i], linewidth=cfg.line_width, label=rf"$N_{i}(\xi)$")
            ax.scatter(basis.reference_nodes, np.ones(basis.num_local_dofs), color="#0f172a", zorder=5, s=28)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=r"Reference Coordinate $\xi$", ylabel=r"$N_i(\xi)$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for i in range(basis.num_local_dofs):
                fig.add_trace(go.Scatter(x=xi, y=vals[:, i], mode="lines", name=f"N_{i}(xi)"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Reference Coordinate xi", ylabel="N_i(xi)")

        return fig, {"xi": xi, "shape_values": vals}

    def plot_eigenstates(
        self,
        result: FEMEigenvalueResult,
        potential: FEMPotentialLike,
        samples: int = 400,
        mode: str = "density",
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        mesh = result.wavefunctions[0].mesh
        x_dense = np.linspace(mesh.x_min, mesh.x_max, int(samples))
        v_dense = np.real(evaluate_potential_1d(potential, x_dense))
        ttl = title or f"FEM Eigenstates (P{result.basis_order}, E={result.num_elements})"

        gaps = np.diff(result.energies) if len(result.energies) > 1 else np.array([1.0])
        pos = gaps[gaps > 1e-4]
        scale = 0.45 * float(np.min(pos)) if pos.size > 0 else 0.5
        y_cap = float(np.max(result.energies)) + 1.5 * scale

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            v_plot = np.where(v_dense > y_cap * 1.4, np.nan, v_dense)
            ax.plot(x_dense, v_plot, color="#0f172a", linewidth=2.2, label="$V(x)$")
            for wf in result.wavefunctions:
                vals = wf.evaluate(x_dense)
                curve = np.abs(vals) ** 2 if mode == "density" else np.real(vals)
                peak = max(float(np.max(np.abs(curve))), 1e-12)
                ax.axhline(wf.energy, linestyle="--", alpha=0.35, linewidth=0.9)
                ax.plot(x_dense, wf.energy + scale * (curve / peak), linewidth=1.6, label=f"n={wf.state_index} (E={wf.energy:.4f})")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Position $x$", ylabel="Energy / Scaled State")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x_dense, y=np.where(v_dense > y_cap * 1.4, None, v_dense), name="V(x)"))
            for wf in result.wavefunctions:
                vals = wf.evaluate(x_dense)
                curve = np.abs(vals) ** 2 if mode == "density" else np.real(vals)
                peak = max(float(np.max(np.abs(curve))), 1e-12)
                fig.add_trace(go.Scatter(x=x_dense, y=wf.energy + scale * (curve / peak), name=f"n={wf.state_index} (E={wf.energy:.4f})"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="Energy / Scaled State")

        return fig, {"x": x_dense, "energies": result.energies}

    def plot_convergence(
        self,
        reports: Sequence[FEMConvergenceReport],
        title: str = "FEM Mesh Refinement Convergence (P1 vs. P2)",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        payload: Dict[str, Any] = {}

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for rep in reports:
                label = f"P{rep.basis_order} ({rep.mesh_type})"
                hs = [r.h_max for r in rep.records]
                errs = [max(r.max_abs_energy_error, 1e-16) for r in rep.records]
                payload[label] = {"h_max": hs, "errors": errs}
                ax.loglog(hs, errs, marker="o", linewidth=cfg.line_width, label=label)
            ax.invert_xaxis()
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=r"Max Element Size $h_{\max}$", ylabel="Max $|E_{\\mathrm{num}} - E_{\\mathrm{ref}}|$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for rep in reports:
                label = f"P{rep.basis_order} ({rep.mesh_type})"
                hs = [r.h_max for r in rep.records]
                errs = [max(r.max_abs_energy_error, 1e-16) for r in rep.records]
                payload[label] = {"h_max": hs, "errors": errs}
                fig.add_trace(go.Scatter(x=hs, y=errs, mode="lines+markers", name=label))
            fig.update_xaxes(type="log", autorange="reversed")
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Max Element Size h_max", ylabel="Max Energy Error")

        return fig, payload

    def plot_three_way_comparison(
        self,
        report: ThreeWayComparisonReport,
        title: str = "Eigenvalue Accuracy: FDM vs. Fourier Spectral vs. FEM",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        methods = [
            ("fdm_2nd_order", "FDM (2nd-Order)"),
            ("fem_p1", "FEM (P1 Linear)"),
            ("fem_p2", "FEM (P2 Quadratic)"),
            ("fourier_spectral", "Fourier Spectral")
        ]
        payload: Dict[str, Any] = {}

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for key, label in methods:
                recs = report.records_for(key)
                if not recs:
                    continue
                dofs = [r.dof_count for r in recs]
                errs = [max(r.max_abs_energy_error, 1e-16) for r in recs]
                payload[label] = {"dofs": dofs, "errors": errs}
                ax.semilogy(dofs, errs, marker="o", linewidth=cfg.line_width, label=label)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Degrees of Freedom (DOFs)", ylabel="Max $|E_{\\mathrm{num}} - E_{\\mathrm{ref}}|$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for key, label in methods:
                recs = report.records_for(key)
                if not recs:
                    continue
                dofs = [r.dof_count for r in recs]
                errs = [max(r.max_abs_energy_error, 1e-16) for r in recs]
                payload[label] = {"dofs": dofs, "errors": errs}
                fig.add_trace(go.Scatter(x=dofs, y=errs, mode="lines+markers", name=label))
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Degrees of Freedom", ylabel="Max Energy Error")

        return fig, payload

    def plot_mesh_2d(
        self,
        mesh: FEMMesh2D,
        result: Optional[FEM2DEigenvalueResult] = None,
        state_index: int = 0,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Visualizes a 2D triangular mesh and (optionally) nodal probability density |psi|^2."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
        tris = mesh.triangles
        ttl = title or (
            f"2D Triangular FEM State n={state_index} (E={result.energies[state_index]:.4f})"
            if result is not None else f"2D Triangular Mesh ({mesh.num_elements} elements, {mesh.num_nodes} nodes)"
        )

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            if result is not None:
                dens = np.abs(result.eigenvectors[state_index]) ** 2
                tpc = ax.tripcolor(x, y, tris, dens, shading="gouraud", cmap="viridis")
                fig.colorbar(tpc, ax=ax, label=r"$|\psi(x, y)|^2$")
                ax.triplot(x, y, tris, color="white", alpha=0.2, linewidth=0.5)
            else:
                ax.triplot(x, y, tris, color="#1f77b4", linewidth=0.8)
            ax.set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="$x$", ylabel="$y$", legend=False)
        else:
            import plotly.graph_objects as go
            if result is not None:
                dens = np.abs(result.eigenvectors[state_index]) ** 2
                fig = go.Figure(go.Mesh3d(
                    x=x, y=y, z=dens,
                    i=tris[:, 0], j=tris[:, 1], k=tris[:, 2],
                    intensity=dens, colorscale="Viridis", name="|psi|^2"
                ))
            else:
                fig = go.Figure(go.Scatter(x=x, y=y, mode="markers", name="Nodes"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="y")

        return fig, {"num_nodes": mesh.num_nodes, "num_elements": mesh.num_elements}
