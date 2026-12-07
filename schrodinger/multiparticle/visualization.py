"""
Multi-Particle Quantum Visualization Engine integrated directly with
Milestone 20's `PlotManager` (Matplotlib static & Plotly interactive + export).

Visualizes quantum probability distributions |Psi(x_1, x_2)|^2, single-particle
marginals P_i(x_i), pairwise interactions, energy spectra, reduced density
matrices, and inter-particle spatial correlations (never classical trajectories).
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .density_matrix import ReducedDensityMatrixReport
from .interactions import PairInteraction
from .observables import MultiParticleObservables
from .simulation import MultiParticleResult
from .states import MultiParticleState


class MultiParticleVisualizationEngine:
    """Static and interactive visualizations for multi-particle quantum states and observables."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_energy_spectrum(
        self,
        result: MultiParticleResult,
        reference_energies: Optional[Sequence[float]] = None,
        title: str = "Multi-Particle Energy Spectrum",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        idx = np.arange(result.energies.size)

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(idx, result.energies, "o-", color="#2563eb", linewidth=cfg.line_width, label="Numerical E_n")
            if reference_energies is not None:
                ref = np.asarray(reference_energies, dtype=np.float64)[:result.energies.size]
                ax.plot(idx[:ref.size], ref, "x--", color="#dc2626", linewidth=1.6, label="Analytical Reference")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Eigenstate Index n", ylabel="Energy E_n")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=idx, y=result.energies, mode="lines+markers", name="Numerical E_n"))
            if reference_energies is not None:
                ref = np.asarray(reference_energies, dtype=np.float64)[:result.energies.size]
                fig.add_trace(go.Scatter(x=idx[:ref.size], y=ref, mode="lines+markers", name="Analytical Ref"))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="State Index n", ylabel="Energy E_n")

        return fig, {"energies": result.energies}

    def plot_two_particle_density(
        self,
        state: MultiParticleState,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots 2D joint probability density |Psi(x_1, x_2)|^2 for a two-particle spatial state."""
        hs = state.hilbert_space
        if hs.num_particles != 2 or not hs.all_spatial_1d():
            raise ValueError("plot_two_particle_density requires a 2-particle 1D spatial Hilbert space.")
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x1 = hs.particles[0].grid.coordinates
        x2 = hs.particles[1].grid.coordinates
        dens = np.abs(state.as_tensor()) ** 2
        ttl = title or f"Two-Particle Joint Probability |Ψ(x₁, x₂)|² ({state.label})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.pcolormesh(x1, x2, dens.T, shading="auto", cmap="inferno")
            fig.colorbar(im, ax=ax, label=r"$|\Psi(x_1, x_2)|^2$")
            ax.set_aspect("equal", adjustable="box")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel=f"{hs.particles[0].particle_id} position x₁", ylabel=f"{hs.particles[1].particle_id} position x₂", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Heatmap(x=x1, y=x2, z=dens.T, colorscale="Inferno"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x₁", ylabel="x₂")

        return fig, {"x1": x1, "x2": x2, "density": dens}

    def plot_marginal_densities(
        self,
        state: MultiParticleState,
        particles: Optional[Sequence[Any]] = None,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots single-particle marginal spatial probability distributions P_i(x_i)."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        hs = state.hilbert_space
        sel = list(particles) if particles is not None else list(range(hs.num_particles))
        ttl = title or f"Single-Particle Marginal Probabilities ({state.label})"

        curves: Dict[str, np.ndarray] = {}
        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for p_sel in sel:
                idx = hs.particle_index(p_sel)
                x, prob = MultiParticleObservables.marginal_spatial_probability(state, idx)
                pid = hs.particles[idx].particle_id
                curves[pid] = prob
                ax.plot(x, prob, linewidth=cfg.line_width, label=f"P({pid})")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Position x", ylabel="Marginal Probability P_i(x)")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for p_sel in sel:
                idx = hs.particle_index(p_sel)
                x, prob = MultiParticleObservables.marginal_spatial_probability(state, idx)
                pid = hs.particles[idx].particle_id
                curves[pid] = prob
                fig.add_trace(go.Scatter(x=x, y=prob, mode="lines", name=f"P({pid})"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Position x", ylabel="P_i(x)")

        return fig, {"marginals": curves}

    def plot_interaction_potential(
        self,
        interaction: PairInteraction,
        r_min: float = 0.0,
        r_max: float = 5.0,
        num_points: int = 200,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        r_start = max(float(r_min), 1e-2) if interaction.is_singular_at_coincidence else float(r_min)
        r = np.linspace(r_start, float(r_max), int(num_points))
        v = interaction.evaluate_pair(r, np.zeros_like(r))
        ttl = title or f"Pairwise Interaction Potential: {interaction.name}"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(r, v, color="#dc2626", linewidth=cfg.line_width, label=interaction.name)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Separation |r_i - r_j|", ylabel="V_ij(|r_i - r_j|)")
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=r, y=v, mode="lines", name=interaction.name))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Separation |r_i - r_j|", ylabel="V_ij")

        return fig, {"r": r, "V": v}

    def plot_reduced_density_matrix(
        self,
        rdm_report: ReducedDensityMatrixReport,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots |rho_A| coherence magnitude heatmap for a reduced density matrix."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        mag = np.abs(rdm_report.matrix)
        ttl = title or (
            f"Reduced Density Matrix |ρ| ({', '.join(rdm_report.kept_particle_ids)}; "
            f"Purity={rdm_report.purity:.4f}, S={rdm_report.von_neumann_entropy_bits:.3f} bits)"
        )

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.imshow(mag, cmap="viridis", origin="lower", aspect="auto")
            fig.colorbar(im, ax=ax, label=r"$|\rho_{ij}|$")
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Basis Index j", ylabel="Basis Index i", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Heatmap(z=mag, colorscale="Viridis"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="j", ylabel="i")

        return fig, {"purity": rdm_report.purity, "entropy_bits": rdm_report.von_neumann_entropy_bits}

    def plot_correlation_matrix(
        self,
        state: MultiParticleState,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots N x N spatial position covariance matrix Cov(x_i, x_j)."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        hs = state.hilbert_space
        n = hs.num_particles
        cov = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i, n):
                c = MultiParticleObservables.particle_position_covariance(state, i, j)
                cov[i, j] = cov[j, i] = c
        ids = [p.particle_id for p in hs.particles]
        ttl = title or f"Multi-Particle Spatial Covariance Cov(x_i, x_j) ({state.label})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.imshow(cov, cmap="coolwarm", aspect="equal")
            fig.colorbar(im, ax=ax, label="Cov(x_i, x_j)")
            ax.set_xticks(range(n)); ax.set_xticklabels(ids)
            ax.set_yticks(range(n)); ax.set_yticklabels(ids)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Particle", ylabel="Particle", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Heatmap(x=ids, y=ids, z=cov, colorscale="RdBu"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Particle", ylabel="Particle")

        return fig, {"covariance": cov, "particle_ids": ids}

    @staticmethod
    def export_figure(fig: Any, filepath: Union[str, Path], dpi: int = 150) -> Path:
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(fig, "savefig"):
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
        elif hasattr(fig, "write_html"):
            fig.write_html(str(out))
        else:
            raise TypeError(f"Unsupported figure type for export: {type(fig)}.")
        return out
