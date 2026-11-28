from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schrodinger.quantum_info.density_matrix import DensityMatrix
from schrodinger.quantum_info.purity_entropy import QuantumPurityAnalyzer, QuantumEntropyAnalyzer
from schrodinger.quantum_info.coherence import QuantumCoherenceAnalyzer
from schrodinger.quantum_info.entanglement import EntanglementReport, SchmidtDecompositionResult
from schrodinger.quantum_info.fidelity import QuantumFidelityReport
from .config import BackendType, ColorScaleManager, PlotManager


class QuantumInformationVisualizer:
    """
    Visualizes Milestone 18 density matrices and quantum information metrics:
      - Density matrix heatmaps (real, imaginary, and magnitude components)
      - Eigenvalue spectra
      - Pure vs. mixed state comparisons (purity, entropy, l1 coherence)
      - Reduced density matrices and Schmidt coefficient distributions
      - Quantum state fidelity and trace distance comparisons
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_density_matrix_heatmap(
        self,
        rho: DensityMatrix,
        mode: Literal["real_imag", "magnitude", "all"] = "real_imag",
        basis_labels: Optional[Sequence[str]] = None,
        title: str = "Density Matrix Representation",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        dim = rho.dimension
        mat = rho.matrix
        re_m = np.real(mat)
        im_m = np.imag(mat)
        abs_m = np.abs(mat)

        if basis_labels is not None:
            if len(basis_labels) != dim:
                raise ValueError(f"basis_labels length ({len(basis_labels)}) != dimension ({dim}).")
            ticks = list(basis_labels)
        else:
            ticks = [f"|{i}⟩" for i in range(dim)] if dim <= 16 else [str(i) for i in range(dim)]

        panels: List[Tuple[str, np.ndarray, str, Tuple[float, float]]] = []
        if mode in ("real_imag", "all"):
            panels.append(("Re(ρ)", re_m, ColorScaleManager.diverging_colormap(chosen_backend), ColorScaleManager.symmetric_limits(re_m, floor=1e-6)))
            panels.append(("Im(ρ)", im_m, ColorScaleManager.diverging_colormap(chosen_backend), ColorScaleManager.symmetric_limits(im_m, floor=1e-6)))
        if mode in ("magnitude", "all"):
            panels.append(("|ρ|", abs_m, ColorScaleManager.sequential_colormap(chosen_backend), (0.0, max(float(np.max(abs_m)), 1e-6))))
        if not panels:
            raise ValueError(f"Unsupported heatmap mode '{mode}'. Use 'real_imag', 'magnitude', or 'all'.")

        if chosen_backend == "matplotlib":
            ncols = len(panels)
            fig, axes = self.pm.figures.create_figure(
                cfg, nrows=1, ncols=ncols, figsize=(4.8 * ncols, 4.5)
            )
            ax_list = [axes] if ncols == 1 else list(axes)
            for ax, (sub_title, data_m, cmap, (vmin, vmax)) in zip(ax_list, panels):
                im = ax.imshow(data_m, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", aspect="equal")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(sub_title, fontsize=cfg.label_fontsize)
                if dim <= 16:
                    ax.set_xticks(range(dim))
                    ax.set_yticks(range(dim))
                    ax.set_xticklabels(ticks, rotation=45, ha="right", fontsize=cfg.tick_fontsize - 1)
                    ax.set_yticklabels(ticks, fontsize=cfg.tick_fontsize - 1)
                ax.set_xlabel("Column Index")
                ax.set_ylabel("Row Index")
            fig.suptitle(title, fontsize=cfg.title_fontsize)
            fig.tight_layout()
        else:
            ncols = len(panels)
            fig = make_subplots(rows=1, cols=ncols, subplot_titles=[p[0] for p in panels])
            for idx, (sub_title, data_m, cmap, (vmin, vmax)) in enumerate(panels):
                fig.add_trace(
                    go.Heatmap(
                        z=data_m,
                        x=ticks if dim <= 32 else None,
                        y=ticks if dim <= 32 else None,
                        colorscale=cmap,
                        zmin=vmin,
                        zmax=vmax,
                        colorbar=dict(x=1.0 + 0.02 * idx) if ncols == 1 else None
                    ),
                    row=1, col=idx + 1
                )
            fig.update_layout(title=title, template="plotly_white")

        return fig, {
            "dimension": dim,
            "real": re_m,
            "imag": im_m,
            "magnitude": abs_m,
            "trace": float(np.real(rho.trace))
        }

    def plot_eigenvalue_spectrum(
        self,
        rho: DensityMatrix,
        title: str = "Density Matrix Eigenvalue Distribution",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        vals, _ = rho.eigendecomposition()
        pur = QuantumPurityAnalyzer.purity(rho)
        indices = np.arange(len(vals))

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.bar(indices, vals, color="#1f77b4", alpha=0.85, label=f"Purity Tr(ρ²)={pur:.4f}")
            ax.set_ylim(0.0, 1.08)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Eigenstate Index", ylabel="Probability Eigenvalue $\\lambda_i$")
        else:
            fig = go.Figure(go.Bar(x=indices, y=vals, name=f"Purity={pur:.4f}", marker_color="#1f77b4"))
            fig.update_yaxes(range=[0.0, 1.08])
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Eigenstate Index", ylabel="Eigenvalue λ_i")

        return fig, {"eigenvalues": vals, "purity": pur}

    def plot_state_metrics_comparison(
        self,
        states: Sequence[DensityMatrix],
        labels: Sequence[str],
        log_base: float = 2.0,
        title: str = "Quantum State Purity, Entropy & Coherence Comparison",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not states or len(states) != len(labels):
            raise ValueError("states and labels must be non-empty sequences of equal length.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        purities = [QuantumPurityAnalyzer.purity(s) for s in states]
        entropies = [QuantumEntropyAnalyzer.von_neumann_entropy(s, base=log_base) for s in states]
        coherences = [QuantumCoherenceAnalyzer.l1_norm_coherence(s) for s in states]

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            x = np.arange(len(labels))
            w = 0.25
            ax.bar(x - w, purities, width=w, color="#1f77b4", label="Purity Tr(ρ²)")
            ax.bar(x, entropies, width=w, color="#d62728", label=f"Von Neumann S (base {log_base:g})")
            ax.bar(x + w, coherences, width=w, color="#2ca02c", label=r"$l_1$-Coherence $C_{l_1}$")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="Quantum State", ylabel="Metric Value")
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=list(labels), y=purities, name="Purity Tr(ρ²)", marker_color="#1f77b4"))
            fig.add_trace(go.Bar(x=list(labels), y=entropies, name=f"Von Neumann S (base {log_base:g})", marker_color="#d62728"))
            fig.add_trace(go.Bar(x=list(labels), y=coherences, name="l1-Coherence", marker_color="#2ca02c"))
            fig.update_layout(barmode="group")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="Quantum State", ylabel="Metric Value")

        return fig, {
            "labels": list(labels),
            "purities": purities,
            "von_neumann_entropies": entropies,
            "l1_coherences": coherences
        }

    def plot_schmidt_and_entanglement(
        self,
        report: EntanglementReport,
        title: str = "Bipartite Schmidt Spectrum & Reduced Entropy",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config

        if report.schmidt is not None:
            coeffs = report.schmidt.schmidt_coefficients
            probs = report.schmidt.schmidt_probabilities
            x_idx = np.arange(len(coeffs))
            subtitle = (
                f"Pure State | Schmidt Rank={report.schmidt.schmidt_rank}, "
                f"S_E={report.entanglement_entropy:.4f} (base {report.log_base:g})"
            )
        else:
            vals_a, _ = report.reduced_rho_a.eigendecomposition()
            coeffs = np.sqrt(np.maximum(vals_a, 0.0))
            probs = vals_a
            x_idx = np.arange(len(probs))
            subtitle = f"Mixed State | S(ρ_A)={report.subsystem_a_entropy:.4f}, S(ρ_B)={report.subsystem_b_entropy:.4f}"

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            w = 0.35
            ax.bar(x_idx - w / 2, coeffs, width=w, color="#1f77b4", label="Schmidt Coeff $s_k$")
            ax.bar(x_idx + w / 2, probs, width=w, color="#ff7f0e", label="Probability $s_k^2$")
            ax.set_xticks(x_idx)
            self.pm.style_matplotlib_axis(ax, title=f"{title}\n{subtitle}", xlabel="Schmidt Mode $k$", ylabel="Value")
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=x_idx, y=coeffs, name="Schmidt Coeff s_k", marker_color="#1f77b4"))
            fig.add_trace(go.Bar(x=x_idx, y=probs, name="Probability s_k²", marker_color="#ff7f0e"))
            fig.update_layout(barmode="group")
            self.pm.apply_plotly_layout(fig, title=f"{title} — {subtitle}", xlabel="Mode k", ylabel="Value")

        return fig, {
            "is_global_state_pure": report.is_global_state_pure,
            "schmidt_coefficients": coeffs,
            "schmidt_probabilities": probs,
            "subsystem_a_entropy": report.subsystem_a_entropy,
            "subsystem_b_entropy": report.subsystem_b_entropy,
            "entanglement_entropy": report.entanglement_entropy
        }

    def plot_fidelity_comparison(
        self,
        reports: Sequence[QuantumFidelityReport],
        labels: Sequence[str],
        title: str = "Quantum State Fidelity & Trace Distance",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        if not reports or len(reports) != len(labels):
            raise ValueError("reports and labels must be non-empty sequences of equal length.")

        chosen_backend = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        fids = [r.fidelity for r in reports]
        dists = [r.trace_distance for r in reports]

        if chosen_backend == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            x = np.arange(len(labels))
            w = 0.35
            ax.bar(x - w / 2, fids, width=w, color="#2ca02c", label="Fidelity $F(\\rho, \\sigma)$")
            ax.bar(x + w / 2, dists, width=w, color="#d62728", label="Trace Distance $D(\\rho, \\sigma)$")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0.0, 1.08)
            self.pm.style_matplotlib_axis(ax, title=title, xlabel="State Pair", ylabel="Metric Value")
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=list(labels), y=fids, name="Fidelity F", marker_color="#2ca02c"))
            fig.add_trace(go.Bar(x=list(labels), y=dists, name="Trace Distance D", marker_color="#d62728"))
            fig.update_layout(barmode="group", yaxis_range=[0.0, 1.08])
            self.pm.apply_plotly_layout(fig, title=title, xlabel="State Pair", ylabel="Value")

        return fig, {"labels": list(labels), "fidelities": fids, "trace_distances": dists}
