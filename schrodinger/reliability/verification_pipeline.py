from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
import plotly.graph_objects as go

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from schrodinger.potentials.base import Potential
from schrodinger.operators.kinetic_operator import KineticEnergyOperator
from schrodinger.operators.potential_operator import PotentialEnergyOperator
from schrodinger.operators.hamiltonian import Hamiltonian
from schrodinger.wavefunctions.wavefunction import Wavefunction
from schrodinger.dynamics.time_dependent_engine import TimeDependentSolveResult
from schrodinger.coupled.coupled_hamiltonian import CoupledHamiltonian
from schrodinger.coupled.coupled_solver import CoupledSolverResult
from schrodinger.coupled.coupled_evolution import CoupledEvolutionResult
from schrodinger.perturbation.non_degenerate import NonDegenerateStateResult
from schrodinger.perturbation.variational import VariationalResult
from schrodinger.perturbation.rayleigh_ritz import RayleighRitzConvergenceResult
from schrodinger.quantum_info.density_matrix import DensityMatrix
from schrodinger.quantum_info.quantum_channels import QuantumChannel
from schrodinger.quantum_info.density_evolution import DensityEvolutionResult
from schrodinger.statistical.thermal_density import ThermalDensityMatrix
from schrodinger.visualization.config import BackendType, ColorScaleManager, PlotManager

from .status import (
    VerificationStatus,
    CheckResult,
    VerificationTolerances,
    VerificationStatusClassifier
)
from .error_estimation import ErrorEstimationEngine
from .reference_library import ReferenceSolutionManager, ReferenceBenchmarkRecord
from .convergence import GridConvergenceReport, ConvergenceAnalyzer
from .stability import StabilityDiagnosticsReport, StabilityAnalyzer
from .domain_validators import DomainValidationResult, PhysicalConsistencyValidator
from .reproducibility import ReproducibilityMetadata, ReproducibilityEngine


@dataclass
class ScientificReport:
    """Comprehensive, JSON-compatible scientific verification report."""
    experiment_id: str
    model_name: str
    model_info: Dict[str, Any]
    solver_configuration: Dict[str, Any]
    reference_solution_info: Optional[Dict[str, Any]]
    numerical_results: Dict[str, Any]
    absolute_errors: Dict[str, Any]
    relative_errors: Dict[str, Any]
    residuals: Dict[str, Any]
    convergence_rates: Optional[Dict[str, Any]]
    stability_diagnostics: Optional[Dict[str, Any]]
    physical_consistency_checks: List[Dict[str, Any]]
    status: VerificationStatus
    status_justification: str
    warnings: List[str]
    failed_checks: List[str]
    reproducibility_metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path


class ScientificReportGenerator:
    """Compiles structured ScientificReport objects from pipeline stages."""

    @staticmethod
    def build(
        model_name: str,
        model_info: Dict[str, Any],
        solver_config: Dict[str, Any],
        numerical_results: Dict[str, Any],
        checks: Sequence[CheckResult],
        reproducibility: ReproducibilityMetadata,
        reference_record: Optional[ReferenceBenchmarkRecord] = None,
        absolute_errors: Optional[Dict[str, Any]] = None,
        relative_errors: Optional[Dict[str, Any]] = None,
        residuals: Optional[Dict[str, Any]] = None,
        convergence_report: Optional[GridConvergenceReport] = None,
        stability_report: Optional[StabilityDiagnosticsReport] = None,
        is_approximate_method: bool = False
    ) -> ScientificReport:
        has_ref = reference_record is not None
        status, justification = VerificationStatusClassifier.classify(
            checks, has_reference_data=has_ref, is_approximate_method=is_approximate_method
        )

        failed = [c.name for c in checks if (not c.passed) and (not c.is_warning_only)]
        warnings = [
            c.justification for c in checks
            if c.is_warning_only and (not c.passed or c.status == VerificationStatus.VERIFIED_WITH_WARNINGS)
        ]
        if stability_report is not None:
            warnings.extend(stability_report.warnings)

        ref_info = (
            {
                "model_name": reference_record.model_name,
                "parameters": reference_record.parameters,
                "assumptions": reference_record.assumptions,
                "boundary_conditions": reference_record.boundary_conditions
            }
            if reference_record is not None
            else None
        )

        return ScientificReport(
            experiment_id=reproducibility.experiment_id,
            model_name=model_name,
            model_info=model_info,
            solver_configuration=solver_config,
            reference_solution_info=ref_info,
            numerical_results=numerical_results,
            absolute_errors=absolute_errors if absolute_errors is not None else {},
            relative_errors=relative_errors if relative_errors is not None else {},
            residuals=residuals if residuals is not None else {},
            convergence_rates=convergence_report.to_dict() if convergence_report is not None else None,
            stability_diagnostics=stability_report.to_dict() if stability_report is not None else None,
            physical_consistency_checks=[c.to_dict() for c in checks],
            status=status,
            status_justification=justification,
            warnings=warnings,
            failed_checks=failed,
            reproducibility_metadata=reproducibility.to_dict()
        )


class VerificationPipeline:
    """
    Executes the standardized 12-step automated verification workflow:
      1. Receive numerical outputs (read-only)
      2. Identify physical model
      3. Load independent reference solutions (if available)
      4. Validate input dimensions & finiteness
      5. Check mathematical operator properties
      6. Calculate numerical residuals
      7. Estimate absolute/relative/norm errors
      8. Optionally run convergence analysis
      9. Run numerical stability & conditioning analysis
      10. Evaluate physical consistency
      11. Assign justified VerificationStatus
      12. Compile reproducible ScientificReport
    """

    def __init__(
        self,
        tolerances: Optional[VerificationTolerances] = None,
        reference_manager: Optional[ReferenceSolutionManager] = None
    ):
        self.tolerances = tolerances if tolerances is not None else VerificationTolerances()
        self.references = reference_manager if reference_manager is not None else ReferenceSolutionManager()
        self.validator = PhysicalConsistencyValidator(self.tolerances)

    def _lookup_bound_state_reference(
        self,
        model_name: str,
        model_params: Dict[str, Any],
        num_states: int,
        x: np.ndarray
    ) -> Optional[ReferenceBenchmarkRecord]:
        key = model_name.lower()
        if key == "infinite_square_well":
            return self.references.infinite_square_well(
                width=float(model_params.get("width", 1.0)),
                center=float(model_params.get("center", 0.5)),
                mass=float(model_params.get("mass", 1.0)),
                hbar=float(model_params.get("hbar", 1.0)),
                num_states=num_states,
                x=x
            )
        if key == "harmonic_oscillator":
            return self.references.harmonic_oscillator(
                mass=float(model_params.get("mass", 1.0)),
                omega=float(model_params.get("omega", 1.0)),
                hbar=float(model_params.get("hbar", 1.0)),
                center=float(model_params.get("center", 0.0)),
                num_states=num_states,
                x=x
            )
        if key == "finite_square_well":
            return self.references.finite_square_well(
                depth=float(model_params.get("depth", 10.0)),
                width=float(model_params.get("width", 2.0)),
                mass=float(model_params.get("mass", 1.0)),
                hbar=float(model_params.get("hbar", 1.0))
            )
        return None

    def run_bound_state_pipeline(
        self,
        model_name: str,
        grid: SpatialGrid,
        potential: Potential,
        energies: Sequence[float],
        wavefunctions: Sequence[Wavefunction],
        model_params: Optional[Dict[str, Any]] = None,
        solver_config: Optional[Dict[str, Any]] = None,
        accuracy_order: int = 2,
        compare_dense_sparse: bool = False,
        convergence_point_counts: Optional[Sequence[int]] = None
    ) -> ScientificReport:
        params = dict(model_params) if model_params is not None else {}
        mass = float(params.get("mass", 1.0))
        hbar = float(params.get("hbar", 1.0))
        interior_only = (grid.boundary_condition == BoundaryCondition.DIRICHLET)

        # Build independent Hamiltonian for residual & stability verification
        fd = FiniteDifferenceEngine(grid)
        kin = KineticEnergyOperator(fd, mass=mass, hbar=hbar, unit_system=potential.unit_system)
        pot = PotentialEnergyOperator(grid, potential)
        h_sparse = Hamiltonian(kin, pot).build_sparse(accuracy_order=accuracy_order, interior_only=interior_only)

        ref_rec = self._lookup_bound_state_reference(model_name, params, len(energies), grid.grid)
        ref_e = ref_rec.reference_data.get("energies") if ref_rec is not None else None
        ref_wfs = ref_rec.reference_data.get("wavefunctions") if ref_rec is not None else None

        op_res = self.validator.validate_operator(h_sparse, expected_dimension=h_sparse.shape[0], expect_hermitian=True)
        eig_res = self.validator.validate_eigenpairs(
            h_sparse, energies, wavefunctions, grid,
            reference_energies=ref_e, interior_only=interior_only,
            compare_dense_sparse=compare_dense_sparse
        )

        checks: List[CheckResult] = list(op_res.checks) + list(eig_res.checks)
        if ref_wfs is not None:
            wf_ref_res = self.validator.validate_wavefunctions(wavefunctions, grid, reference_wavefunctions=ref_wfs)
            # Append reference L2 check without duplicating base norm checks
            checks.extend([c for c in wf_ref_res.checks if c.name == "wavefunction_reference_l2"])

        stab_rep = StabilityAnalyzer.analyze_operator(
            h_sparse, eigenvalues=energies,
            condition_warn=self.tolerances.condition_number_warn,
            near_degeneracy_tol=self.tolerances.near_degeneracy_tol
        )
        if stab_rep.is_ill_conditioned:
            checks.append(CheckResult(
                name="matrix_conditioning",
                category="stability",
                passed=False,
                status=VerificationStatus.VERIFIED_WITH_WARNINGS if stab_rep.condition_number_estimate < self.tolerances.condition_number_fail else VerificationStatus.FAILED,
                measured_value=stab_rep.condition_number_estimate,
                tolerance=self.tolerances.condition_number_warn,
                justification=f"Condition number estimate {stab_rep.condition_number_estimate:.2e} exceeded warning threshold.",
                is_warning_only=(stab_rep.condition_number_estimate < self.tolerances.condition_number_fail)
            ))

        conv_rep: Optional[GridConvergenceReport] = None
        if convergence_point_counts is not None:
            exact_e0 = float(ref_e[0]) if ref_e is not None and len(ref_e) > 0 else None
            conv_rep = ConvergenceAnalyzer.analyze_grid_convergence(
                potential, grid.x_min, grid.x_max, convergence_point_counts,
                state_index=0, mass=mass, hbar=hbar, accuracy_order=accuracy_order,
                exact_energy=exact_e0
            )

        abs_errs: Dict[str, Any] = {}
        rel_errs: Dict[str, Any] = {}
        if ref_e is not None and len(ref_e) >= len(energies):
            em = ErrorEstimationEngine.compute_discrete_metrics(energies, ref_e[: len(energies)])
            abs_errs["energies"] = em.local_absolute_errors.tolist()
            abs_errs["max_energy_error"] = em.max_absolute_error
            rel_errs["max_energy_relative_error"] = em.max_relative_error

        meta = ReproducibilityEngine.capture_metadata(
            model_name=model_name,
            solver_config=solver_config or {"accuracy_order": accuracy_order},
            model_parameters=params,
            physical_constants={"mass": mass, "hbar": hbar, "unit_system": potential.unit_system},
            grid_params={"x_min": grid.x_min, "x_max": grid.x_max, "points": grid.points, "dx": grid.dx, "boundary": grid.boundary_condition.name},
            numerical_precision=str(grid.grid.dtype),
            solver_tolerances={"profile": self.tolerances.profile, "energy_abs_tol": self.tolerances.energy_abs_tol, "residual_tol": self.tolerances.residual_tol}
        )

        return ScientificReportGenerator.build(
            model_name=model_name,
            model_info={"potential_class": potential.__class__.__name__, "parameters": params},
            solver_config=solver_config or {"accuracy_order": accuracy_order},
            numerical_results={"energies": [float(e) for e in energies]},
            checks=checks,
            reproducibility=meta,
            reference_record=ref_rec,
            absolute_errors=abs_errs,
            relative_errors=rel_errs,
            residuals={"eigenpair_residuals": eig_res.metrics.get("residuals", [])},
            convergence_report=conv_rep,
            stability_report=stab_rep
        )


class NumericalReliabilityManager:
    """Manages verification profiles, reference caching, and historical verification audit logs."""

    def __init__(self, profile: Literal["strict", "standard", "approximate"] = "standard"):
        self.tolerances = VerificationTolerances.from_profile(profile)
        self.references = ReferenceSolutionManager()
        self.pipeline = VerificationPipeline(self.tolerances, self.references)
        self._audit_log: List[ScientificReport] = []

    def set_profile(self, profile: Literal["strict", "standard", "approximate"]) -> None:
        self.tolerances = VerificationTolerances.from_profile(profile)
        self.pipeline = VerificationPipeline(self.tolerances, self.references)

    def record(self, report: ScientificReport) -> ScientificReport:
        self._audit_log.append(report)
        return report

    @property
    def audit_log(self) -> List[ScientificReport]:
        return list(self._audit_log)

    def summary(self) -> Dict[str, int]:
        counts = {st.value: 0 for st in VerificationStatus}
        for rep in self._audit_log:
            counts[rep.status.value] += 1
        return counts


class ScientificVerificationEngine:
    """
    Unified high-level facade for Milestone 21 Verification & Reliability across
    all computational domains.
    """

    def __init__(self, profile: Literal["strict", "standard", "approximate"] = "standard"):
        self.manager = NumericalReliabilityManager(profile=profile)
        self.tolerances = self.manager.tolerances
        self.references = self.manager.references
        self.pipeline = self.manager.pipeline
        self.validator = self.pipeline.validator
        self.errors = ErrorEstimationEngine()
        self.convergence = ConvergenceAnalyzer()
        self.stability = StabilityAnalyzer()
        self.reproducibility = ReproducibilityEngine()

    def verify_bound_states(
        self,
        model_name: str,
        grid: SpatialGrid,
        potential: Potential,
        energies: Sequence[float],
        wavefunctions: Sequence[Wavefunction],
        model_params: Optional[Dict[str, Any]] = None,
        solver_config: Optional[Dict[str, Any]] = None,
        accuracy_order: int = 2,
        compare_dense_sparse: bool = False,
        convergence_point_counts: Optional[Sequence[int]] = None
    ) -> ScientificReport:
        rep = self.pipeline.run_bound_state_pipeline(
            model_name=model_name,
            grid=grid,
            potential=potential,
            energies=energies,
            wavefunctions=wavefunctions,
            model_params=model_params,
            solver_config=solver_config,
            accuracy_order=accuracy_order,
            compare_dense_sparse=compare_dense_sparse,
            convergence_point_counts=convergence_point_counts
        )
        return self.manager.record(rep)

    def verify_time_evolution(
        self,
        model_name: str,
        solve_result: TimeDependentSolveResult,
        is_time_dependent_hamiltonian: bool = False,
        reference_final_psi: Optional[np.ndarray] = None,
        comparison_results: Optional[Dict[str, TimeDependentSolveResult]] = None
    ) -> ScientificReport:
        dom = self.validator.validate_time_evolution(
            solve_result,
            is_time_dependent_hamiltonian=is_time_dependent_hamiltonian,
            reference_final_psi=reference_final_psi,
            comparison_results=comparison_results
        )
        evo = solve_result.evolution
        meta = ReproducibilityEngine.capture_metadata(
            model_name=model_name,
            solver_config={"integrator": evo.integrator_name, "num_steps": evo.num_steps},
            grid_params={"x_min": evo.grid.x_min, "x_max": evo.grid.x_max, "points": evo.grid.points},
            time_step_params={"t_start": float(evo.times[0]), "t_end": float(evo.times[-1]), "num_steps": evo.num_steps}
        )
        ref_rec = (
            ReferenceBenchmarkRecord(model_name, {}, ["External reference wavefunction provided"], "N/A", {})
            if (reference_final_psi is not None or comparison_results)
            else None
        )
        rep = ScientificReportGenerator.build(
            model_name=model_name,
            model_info={"is_time_dependent_hamiltonian": is_time_dependent_hamiltonian},
            solver_config={"integrator": evo.integrator_name, "num_steps": evo.num_steps},
            numerical_results={"final_norm": float(evo.norms[-1]), "max_norm_deviation": dom.metrics.get("max_norm_deviation")},
            checks=dom.checks,
            reproducibility=meta,
            reference_record=ref_rec,
            absolute_errors={k: v for k, v in dom.metrics.items() if "error" in k or "drift" in k}
        )
        return self.manager.record(rep)

    def verify_coupled_system(
        self,
        coupled_hamiltonian: CoupledHamiltonian,
        solver_result: CoupledSolverResult,
        evolution_result: Optional[CoupledEvolutionResult] = None
    ) -> ScientificReport:
        dom = self.validator.validate_coupled_system(coupled_hamiltonian, solver_result, evolution_result)
        meta = ReproducibilityEngine.capture_metadata(
            model_name="coupled_quantum_system",
            model_parameters={"num_channels": coupled_hamiltonian.num_channels},
            solver_config={"method": solver_result.method_used, "dimension": solver_result.hamiltonian_dimension}
        )
        ref_rec = ReferenceBenchmarkRecord("coupled_uncoupled_limit", {"num_channels": coupled_hamiltonian.num_channels}, ["Hermitian coupled channel invariants"], "Dirichlet", {})
        rep = ScientificReportGenerator.build(
            model_name="coupled_quantum_system",
            model_info={"num_channels": coupled_hamiltonian.num_channels},
            solver_config={"method": solver_result.method_used},
            numerical_results={"energies": [float(e) for e in solver_result.energies]},
            checks=dom.checks,
            reproducibility=meta,
            reference_record=ref_rec,
            residuals={"max_residual": solver_result.max_residual}
        )
        return self.manager.record(rep)

    def verify_perturbation(
        self,
        model_name: str,
        nd_results: Sequence[NonDegenerateStateResult],
        exact_numerical_energies: Optional[Sequence[float]] = None,
        variational_result: Optional[VariationalResult] = None,
        rayleigh_ritz_convergence: Optional[RayleighRitzConvergenceResult] = None
    ) -> ScientificReport:
        dom = self.validator.validate_perturbation(
            nd_results, exact_numerical_energies, variational_result, rayleigh_ritz_convergence
        )
        meta = ReproducibilityEngine.capture_metadata(model_name=model_name, algorithm_selection="perturbation_theory")
        ref_rec = (
            ReferenceBenchmarkRecord(f"{model_name}_numerical_ref", {}, ["Independent exact numerical eigensolver reference"], "Grid", {})
            if (exact_numerical_energies is not None or variational_result is not None)
            else None
        )
        rep = ScientificReportGenerator.build(
            model_name=model_name,
            model_info={"num_states": len(nd_results)},
            solver_config={"method": "perturbation_and_variational"},
            numerical_results={"approximate_energies": [r.total_approximate_energy for r in nd_results]},
            checks=dom.checks,
            reproducibility=meta,
            reference_record=ref_rec,
            absolute_errors=dom.metrics.get("perturbation_error_metrics", {}),
            is_approximate_method=True
        )
        return self.manager.record(rep)

    def verify_quantum_info(
        self,
        rho: DensityMatrix,
        bipartite_dims: Optional[Tuple[int, int]] = None,
        channel: Optional[QuantumChannel] = None,
        compare_state: Optional[DensityMatrix] = None,
        evolution: Optional[DensityEvolutionResult] = None
    ) -> ScientificReport:
        dom = self.validator.validate_quantum_info(rho, bipartite_dims, channel, compare_state, evolution)
        meta = ReproducibilityEngine.capture_metadata(model_name="quantum_information_state", model_parameters={"dimension": rho.dimension})
        ref_rec = ReferenceBenchmarkRecord("quantum_information_postulates", {"dimension": rho.dimension}, ["Density operator positivity, Hermiticity, trace & CPTP laws"], "Finite-dim", {})
        rep = ScientificReportGenerator.build(
            model_name="quantum_information_state",
            model_info={"dimension": rho.dimension},
            solver_config={"domain": "quantum_info"},
            numerical_results=dom.metrics,
            checks=dom.checks,
            reproducibility=meta,
            reference_record=ref_rec
        )
        return self.manager.record(rep)

    def verify_thermodynamics(
        self,
        model_name: str,
        energies: Sequence[float],
        temperature: float,
        thermal_density: Optional[ThermalDensityMatrix] = None,
        reference_properties: Optional[Dict[str, float]] = None,
        unit_system: str = "dimensionless"
    ) -> ScientificReport:
        dom = self.validator.validate_thermodynamics(
            energies, temperature, thermal_density, reference_properties, unit_system=unit_system
        )
        meta = ReproducibilityEngine.capture_metadata(
            model_name=model_name,
            model_parameters={"temperature": temperature, "num_levels": len(energies), "unit_system": unit_system}
        )
        ref_rec = (
            ReferenceBenchmarkRecord(f"{model_name}_thermal_ref", {"temperature": temperature}, ["Analytical canonical thermodynamics"], "Canonical", reference_properties)
            if reference_properties is not None
            else ReferenceBenchmarkRecord("thermodynamic_identities", {"temperature": temperature}, ["Canonical thermodynamic identities"], "Canonical", {})
        )
        rep = ScientificReportGenerator.build(
            model_name=model_name,
            model_info={"temperature": temperature, "unit_system": unit_system},
            solver_config={"ensemble": "canonical"},
            numerical_results=dom.metrics,
            checks=dom.checks,
            reproducibility=meta,
            reference_record=ref_rec
        )
        return self.manager.record(rep)


class VerificationVisualizer:
    """
    Lightweight Milestone 20 integration rendering numerical-vs-analytical overlays,
    error distributions, grid convergence curves, and time-evolution conservation errors
    directly via Milestone 20's PlotManager without duplicating visualization infrastructure.
    """

    def __init__(self, plot_manager: Optional[PlotManager] = None):
        self.pm = plot_manager if plot_manager is not None else PlotManager()

    def plot_numerical_vs_analytical(
        self,
        x: np.ndarray,
        y_num: np.ndarray,
        y_ref: np.ndarray,
        title: str = "Numerical vs. Analytical Reference & Pointwise Error",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        err = np.abs(np.asarray(y_num) - np.asarray(y_ref))

        if chosen == "matplotlib":
            fig, (ax1, ax2) = self.pm.figures.create_figure(cfg, nrows=2, ncols=1, sharex=True, figsize=(9.0, 6.5))
            ax1.plot(x, np.real(y_ref), color="#111111", linewidth=2.2, label="Analytical Reference")
            ax1.plot(x, np.real(y_num), color="#1f77b4", linestyle="--", linewidth=1.8, label="Numerical Solution")
            self.pm.style_matplotlib_axis(ax1, title=title, ylabel="Value")
            ax2.plot(x, err, color="#d62728", linewidth=1.6, label=r"$|y_{\mathrm{num}} - y_{\mathrm{ref}}|$")
            self.pm.style_matplotlib_axis(ax2, title="Pointwise Absolute Error", xlabel=cfg.axis_label("x", "position"), ylabel="Absolute Error")
            fig.tight_layout()
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=np.real(y_ref), mode="lines", name="Analytical Reference", line=dict(color="#111111")))
            fig.add_trace(go.Scatter(x=x, y=np.real(y_num), mode="lines", name="Numerical", line=dict(color="#1f77b4", dash="dash")))
            fig.add_trace(go.Scatter(x=x, y=err, mode="lines", name="|Error|", line=dict(color="#d62728")))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="x", ylabel="Value / Error")

        return fig, {"x": x, "pointwise_error": err, "max_error": float(np.max(err))}

    def plot_grid_convergence(
        self,
        report: GridConvergenceReport,
        title: str = "Grid Discretization Error Convergence",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        dxs = np.array([p.dx for p in report.points], dtype=np.float64)
        errs = np.array([
            p.energy_error_vs_exact if p.energy_error_vs_exact is not None else abs(p.energy - report.points[-1].energy)
            for p in report.points
        ], dtype=np.float64)

        order_lbl = f"p={report.log_log_regression_order:.2f}" if report.log_log_regression_order is not None else (
            f"p={report.observed_order:.2f}" if report.observed_order is not None else "p=N/A"
        )

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.loglog(dxs, np.maximum(errs, 1e-16), marker="o", color="#1f77b4", linewidth=2.0, label=f"Energy Error ({order_lbl})")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=r"Grid Spacing $\Delta x$", ylabel="Energy Error")
        else:
            fig = go.Figure(go.Scatter(x=dxs, y=np.maximum(errs, 1e-16), mode="lines+markers", name=f"Error ({order_lbl})"))
            fig.update_xaxes(type="log")
            fig.update_yaxes(type="log")
            self.pm.apply_plotly_layout(fig, title=title, xlabel="dx", ylabel="Error")

        return fig, {"dx": dxs, "errors": errs, "observed_order": report.observed_order}

    def plot_time_conservation_errors(
        self,
        solve_result: TimeDependentSolveResult,
        title: str = "Time-Evolution Norm & Energy Conservation Errors",
        backend: Optional[BackendType] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        chosen = self.pm.resolve_backend(backend)
        cfg = self.pm.config
        evo = solve_result.evolution
        t = evo.times
        norm_err = np.abs(evo.norms - 1.0)
        e_err = (
            np.abs(solve_result.observables.total_energy - solve_result.observables.total_energy[0])
            if solve_result.observables is not None
            else None
        )

        if chosen == "matplotlib":
            fig, ax = self.pm.figures.create_figure(cfg)
            ax.plot(t, norm_err, color="#1f77b4", linewidth=2.0, label=r"$|\|\psi(t)\|^2 - 1|$")
            if e_err is not None:
                ax.plot(t, e_err, color="#d62728", linestyle="--", linewidth=1.8, label=r"$|E(t) - E(0)|$")
            self.pm.style_matplotlib_axis(ax, title=title, xlabel=cfg.axis_label("t", "time"), ylabel="Conservation Error")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t, y=norm_err, mode="lines", name="|Norm - 1|", line=dict(color="#1f77b4")))
            if e_err is not None:
                fig.add_trace(go.Scatter(x=t, y=e_err, mode="lines", name="|E(t) - E(0)|", line=dict(color="#d62728", dash="dash")))
            self.pm.apply_plotly_layout(fig, title=title, xlabel="t", ylabel="Conservation Error")

        return fig, {"times": t, "norm_errors": norm_err, "energy_errors": e_err}
