"""
Decoupled Quantum Spin & Angular Momentum Visualization Engine integrated
directly with Milestone 20's `PlotManager` (Matplotlib and Plotly).
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .states import QuantumSpinState
from .operators import SpinOperators
from .measurement import SpinMeasurementResult, StochasticMeasurementSample
from .coupling import CombinedAngularMomentumSystem
from .hamiltonian import SpinEigenResult


class SpinVisualizationEngine:
    """Visualizes spin expectation/Bloch vectors, measurement probabilities, state distributions, and spectra."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_spin_expectation_vector(
        self,
        state: QuantumSpinState,
        spin_ops: Optional[SpinOperators] = None,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Plots the 3D spin expectation vector <S> = (<S_x>, <S_y>, <S_z>).
        For spin-1/2 (dim=2), draws the unit Bloch sphere with Bloch vector r = 2<S>/hbar.
        """
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config

        if spin_ops is None:
            s_val = 0.5 * (state.dimension - 1)
            spin_ops = SpinOperators(s=s_val)

        exp_vec = spin_ops.expectation_vector(state)
        is_bloch = (state.dimension == 2)
        vec_plot = state.bloch_vector() if is_bloch else exp_vec
        radius = 1.0 if is_bloch else max(float(spin_ops.s) * spin_ops.hbar, float(np.linalg.norm(exp_vec)), 1.0)
        ttl = title or ("Spin-1/2 Bloch Vector" if is_bloch else f"Spin-{spin_ops.s} Expectation Vector <S>")

        u = np.linspace(0.0, 2.0 * np.pi, 32)
        v = np.linspace(0.0, np.pi, 18)
        sx = radius * np.outer(np.cos(u), np.sin(v))
        sy = radius * np.outer(np.sin(u), np.sin(v))
        sz = radius * np.outer(np.ones_like(u), np.cos(v))

        if chosen == "matplotlib":
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=cfg.figsize, dpi=cfg.dpi)
            ax = fig.add_subplot(111, projection="3d")
            ax.plot_wireframe(sx, sy, sz, color="#94a3b8", alpha=0.22, linewidth=0.6)
            ax.quiver(0, 0, 0, vec_plot[0], vec_plot[1], vec_plot[2], color="#2563eb", linewidth=2.5)
            ax.scatter([vec_plot[0]], [vec_plot[1]], [vec_plot[2]], color="#dc2626", s=50)
            lim = 1.15 * radius
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
            ax.set_xlabel(r"$\langle\sigma_x\rangle$" if is_bloch else r"$\langle S_x\rangle$")
            ax.set_ylabel(r"$\langle\sigma_y\rangle$" if is_bloch else r"$\langle S_y\rangle$")
            ax.set_zlabel(r"$\langle\sigma_z\rangle$" if is_bloch else r"$\langle S_z\rangle$")
            ax.set_title(ttl)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Surface(x=sx, y=sy, z=sz, opacity=0.15, showscale=False, name="Sphere"))
            fig.add_trace(go.Scatter3d(
                x=[0.0, float(vec_plot[0])],
                y=[0.0, float(vec_plot[1])],
                z=[0.0, float(vec_plot[2])],
                mode="lines+markers",
                line={"width": 6},
                name="Expectation Vector"
            ))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel="y")

        return fig, {"expectation_vector": exp_vec, "plotted_vector": vec_plot, "is_bloch": is_bloch}

    def plot_measurement_probabilities(
        self,
        measurement: SpinMeasurementResult,
        sample: Optional[StochasticMeasurementSample] = None,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots exact Born measurement probabilities (with optional empirical shot-sample comparison)."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        evals = measurement.eigenvalues_array()
        probs = measurement.probabilities_array()
        labels = [f"{v:+.3g}" for v in evals]
        d = measurement.direction
        ttl = title or f"Spin Measurement Probabilities along n=({d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            x = np.arange(len(labels))
            width = 0.36 if sample is not None else 0.55
            ax.bar(x - (0.5 * width if sample is not None else 0.0), probs, width=width, color="#2563eb", label="Exact Born $P(\\lambda)$")
            if sample is not None:
                ax.bar(x + 0.5 * width, sample.empirical_probabilities, width=width, color="#16a34a", alpha=0.85, label=f"Sampled ({sample.num_shots} shots)")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0.0, 1.08)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Measurement Outcome $\\lambda$", ylabel="Probability")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Bar(x=labels, y=probs, name="Exact Born Probability"))
            if sample is not None:
                fig.add_trace(go.Bar(x=labels, y=list(sample.empirical_probabilities), name=f"Sampled ({sample.num_shots} shots)"))
            fig.update_yaxes(range=[0.0, 1.08])
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Outcome", ylabel="Probability")

        return fig, {"eigenvalues": evals, "probabilities": probs}

    def plot_state_distribution(
        self,
        state: QuantumSpinState,
        title: str = "Angular Momentum Basis State Distribution",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots computational basis probabilities |c_k|^2 for any spin, orbital, or combined state."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        dist = state.basis_probabilities()
        labels = list(dist.keys())
        probs = list(dist.values())

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.bar(labels, probs, color="#2563eb", alpha=0.88)
            ax.set_ylim(0.0, 1.08)
            if len(labels) > 4:
                ax.tick_params(axis="x", rotation=30)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Basis State", ylabel="Probability $|c_k|^2$", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(x=labels, y=probs, name="|c_k|^2"))
            fig.update_yaxes(range=[0.0, 1.08])
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Basis State", ylabel="Probability")

        return fig, {"distribution": dist}

    def plot_combined_basis_comparison(
        self,
        combined_system: CombinedAngularMomentumSystem,
        state_uncoupled: QuantumSpinState,
        title: str = "Combined Angular Momentum: Uncoupled vs. Coupled Basis Probabilities",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Visualizes a single quantum state in both |l,m>(x)|s,m_s> and |j,m_j> bases."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        state_coupled = combined_system.to_coupled_basis(state_uncoupled)
        d_unc = state_uncoupled.basis_probabilities()
        d_cpl = state_coupled.basis_probabilities()

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(1, 2, cfg)
            axes[0].bar(list(d_unc.keys()), list(d_unc.values()), color="#2563eb")
            axes[0].set_ylim(0.0, 1.08)
            axes[0].tick_params(axis="x", rotation=35)
            self.pm.style_matplotlib_axis(axes[0], title="Uncoupled Basis $|l,m\\rangle\\otimes|s,m_s\\rangle$", xlabel="Basis", ylabel="Probability", legend=False)

            axes[1].bar(list(d_cpl.keys()), list(d_cpl.values()), color="#16a34a")
            axes[1].set_ylim(0.0, 1.08)
            axes[1].tick_params(axis="x", rotation=35)
            self.pm.style_matplotlib_axis(axes[1], title="Coupled Basis $|j,m_j\\rangle$", xlabel="Basis", ylabel="Probability", legend=False)
            fig.suptitle(title)
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Bar(x=list(d_unc.keys()), y=list(d_unc.values()), name="Uncoupled"))
            fig.add_trace(go.Bar(x=list(d_cpl.keys()), y=list(d_cpl.values()), name="Coupled"))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Basis State", ylabel="Probability")

        return fig, {"uncoupled": d_unc, "coupled": d_cpl}

    def plot_eigenvalue_spectrum(
        self,
        eigen_result: SpinEigenResult,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Plots discrete energy eigenvalues of a `SpinHamiltonian`."""
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        energies = eigen_result.energies
        idxs = list(range(len(energies)))
        ttl = title or f"Spin Hamiltonian Spectrum ({eigen_result.hamiltonian_name})"

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for idx, e_val in enumerate(energies):
                ax.hlines(float(e_val), idx - 0.35, idx + 0.35, colors="#2563eb", linewidth=2.8)
            ax.scatter(idxs, energies, color="#dc2626", zorder=4)
            self.pm.style_matplotlib_axis(ax, title=ttl, xlabel="Eigenstate Index $n$", ylabel="Energy $E_n$", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=idxs, y=energies, mode="markers+lines", name="E_n"))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="Eigenstate Index", ylabel="Energy")

        return fig, {"indices": idxs, "energies": energies}
