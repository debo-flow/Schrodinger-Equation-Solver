"""
Decoupled visualization integration for Spectral Methods (Milestone 26).
Reuses Milestone 20's `PlotManager` (Matplotlib and Plotly) without creating
any duplicate plotting infrastructure.
"""

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from schrodinger.visualization.config import BackendType, PlotManager
from .grid import FourierGrid
from .fft_engine import FourierTransformEngine
from .solver import SpectralEigenvalueResult, SpectralWavefunction
from .dynamics import SpectralEvolutionResult
from .benchmarks import ConvergenceStudyReport


class SpectralVisualizer:
    """Visualizes Fourier coefficients, momentum/real wavefunctions, convergence, and TDSE evolution."""

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_fourier_coefficients(
        self,
        psi: np.ndarray,
        grid: FourierGrid,
        title: str = "Fourier Series Coefficient Spectrum |c_k|",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        k_shift = grid.frequency_grid.shifted_wavenumbers()
        coeffs = np.fft.fftshift(FourierTransformEngine.fourier_coefficients(psi, grid))
        mags = np.abs(coeffs)

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.semilogy(k_shift, np.maximum(mags, 1e-16), marker="o", markersize=3.5, color="#1f77b4", linewidth=1.4, label="$|c_k|$")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Wavenumber $k$", ylabel="$|c_k|$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Scatter(x=k_shift, y=np.maximum(mags, 1e-16), mode="lines+markers", name="|c_k|"))
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Wavenumber k", ylabel="|c_k|")

        return fig, {"k": k_shift, "magnitudes": mags}

    def plot_real_and_momentum_wavefunction(
        self,
        wavefunction: SpectralWavefunction,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = wavefunction.x
        dens_x = wavefunction.probability_density
        p, psi_p = wavefunction.momentum_representation(shifted=True)
        dens_p = np.abs(psi_p) ** 2
        ttl = title or f"State n={wavefunction.state_index} (E={wavefunction.energy:.5f}): Real vs. Momentum Space"

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(1, 2, cfg)
            axes[0].plot(x, dens_x, color="#1f77b4", linewidth=cfg.line_width, label=r"$|\psi(x)|^2$")
            self.pm.style_matplotlib_axis(axes[0], title="Real Space", xlabel="Position $x$", ylabel=r"$|\psi(x)|^2$")
            axes[1].plot(p, dens_p, color="#d62728", linewidth=cfg.line_width, label=r"$|\tilde{\psi}(p)|^2$")
            self.pm.style_matplotlib_axis(axes[1], title="Momentum Space", xlabel="Momentum $p$", ylabel=r"$|\tilde{\psi}(p)|^2$")
            fig.suptitle(ttl)
        else:
            from plotly.subplots import make_subplots
            import plotly.graph_objects as go
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Real Space", "Momentum Space"))
            fig.add_trace(go.Scatter(x=x, y=dens_x, name="|psi(x)|^2"), row=1, col=1)
            fig.add_trace(go.Scatter(x=p, y=dens_p, name="|psi(p)|^2"), row=1, col=2)
            fig.update_layout(title=ttl, template="plotly_white")

        return fig, {"x": x, "density_x": dens_x, "p": p, "density_p": dens_p}

    def plot_derivative_comparison(
        self,
        grid: FourierGrid,
        numerical_derivative: np.ndarray,
        analytical_derivative: np.ndarray,
        order: int = 1,
        title: Optional[str] = None,
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = grid.x
        err = np.abs(numerical_derivative - analytical_derivative)
        ttl = title or f"Spectral Derivative Comparison (Order {order})"

        if chosen == "matplotlib":
            fig, axes = self.pm.figures.create_subplots(2, 1, cfg)
            axes[0].plot(x, np.real(numerical_derivative), color="#1f77b4", label="Spectral")
            axes[0].plot(x, np.real(analytical_derivative), "--", color="#111111", label="Analytical")
            self.pm.style_matplotlib_axis(axes[0], title=ttl, xlabel="Position $x$", ylabel=f"$d^{order}\\psi/dx^{order}$")
            axes[1].semilogy(x, np.maximum(err, 1e-16), color="#d62728", label="Pointwise |Error|")
            self.pm.style_matplotlib_axis(axes[1], title="Absolute Error", xlabel="Position $x$", ylabel="|Error|")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=np.real(numerical_derivative), name="Spectral"))
            fig.add_trace(go.Scatter(x=x, y=np.real(analytical_derivative), name="Analytical", line=dict(dash="dash")))
            self.pm.apply_plotly_layout(fig, title=ttl, xlabel="x", ylabel=f"d^{order}psi/dx^{order}")

        return fig, {"x": x, "abs_error": err}

    def plot_eigenstates(
        self,
        result: SpectralEigenvalueResult,
        potential_values: np.ndarray,
        title: str = "Periodic Spectral Energy Eigenstates",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = result.wavefunctions[0].x
        v = np.real(potential_values)

        if len(result.energies) > 1:
            gaps = np.diff(result.energies)
            pos_gaps = gaps[gaps > 1e-4]
            scale = 0.45 * float(np.min(pos_gaps)) if pos_gaps.size > 0 else 0.5
        else:
            scale = 0.5

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(x, v, color="#0f172a", linewidth=2.2, label="$V(x)$")
            for wf in result.wavefunctions:
                d = wf.probability_density
                peak = max(float(np.max(d)), 1e-12)
                ax.axhline(wf.energy, linestyle="--", alpha=0.35, linewidth=0.9)
                ax.plot(x, wf.energy + scale * (d / peak), linewidth=1.6, label=f"n={wf.state_index} (E={wf.energy:.4f})")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Position $x$", ylabel="Energy / Scaled $|\\psi_n|^2$")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=v, name="V(x)", line=dict(color="#0f172a", width=2.5)))
            for wf in result.wavefunctions:
                d = wf.probability_density
                peak = max(float(np.max(d)), 1e-12)
                fig.add_trace(go.Scatter(x=x, y=wf.energy + scale * (d / peak), name=f"n={wf.state_index} (E={wf.energy:.4f})"))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="x", ylabel="Energy / Scaled |psi|^2")

        return fig, {"x": x, "energies": result.energies}

    def plot_fdm_vs_spectral_convergence(
        self,
        report: ConvergenceStudyReport,
        title: str = "Eigenvalue Convergence: FDM vs. Fourier Spectral Methods",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        series = {
            "FDM (2nd-Order)": report.records_for("fdm_2nd_order"),
            "Fourier Spectral (Galerkin)": report.records_for("fourier_spectral_galerkin"),
            "Fourier Pseudospectral": report.records_for("fourier_pseudospectral")
        }
        payload: Dict[str, Any] = {}

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            for label, recs in series.items():
                if not recs:
                    continue
                ns = [r.grid_points for r in recs]
                errs = [max(r.max_abs_energy_error, 1e-16) for r in recs]
                payload[label] = {"N": ns, "max_abs_energy_error": errs}
                ax.semilogy(ns, errs, marker="o", linewidth=cfg.line_width, label=label)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Grid Points $N$", ylabel="Max Absolute Energy Error")
        else:
            import plotly.graph_objects as go
            fig = go.Figure()
            for label, recs in series.items():
                if not recs:
                    continue
                ns = [r.grid_points for r in recs]
                errs = [max(r.max_abs_energy_error, 1e-16) for r in recs]
                payload[label] = {"N": ns, "max_abs_energy_error": errs}
                fig.add_trace(go.Scatter(x=ns, y=errs, mode="lines+markers", name=label))
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Grid Points N", ylabel="Max Absolute Energy Error")

        return fig, payload

    def plot_wavepacket_evolution(
        self,
        evolution: SpectralEvolutionResult,
        title: str = "Periodic Wavepacket Probability Density Evolution |ψ(x, t)|²",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        x = evolution.grid.x
        t = evolution.times
        dens = evolution.probability_densities

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            im = ax.pcolormesh(x, t, dens, shading="auto", cmap="viridis")
            fig.colorbar(im, ax=ax, label=r"$|\psi(x, t)|^2$")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Position $x$", ylabel="Time $t$", legend=False)
        else:
            import plotly.graph_objects as go
            fig = go.Figure(go.Heatmap(x=x, y=t, z=dens, colorscale="Viridis", colorbar=dict(title="|psi|^2")))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Position x", ylabel="Time t")

        return fig, {"x": x, "times": t, "probability_densities": dens}
