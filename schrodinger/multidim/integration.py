from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import time
import tracemalloc
from typing import Any, Dict, List, Literal, Optional
import numpy as np

from schrodinger.reliability.status import (
    VerificationStatus,
    CheckResult,
    VerificationTolerances,
    VerificationStatusClassifier
)
from schrodinger.reliability.reproducibility import ReproducibilityEngine
from schrodinger.reliability.verification_pipeline import (
    ScientificReport,
    ScientificReportGenerator
)
from schrodinger.reliability.reference_library import ReferenceBenchmarkRecord
from schrodinger.laboratory.configuration import (
    ExperimentConfiguration,
    PhysicalParameters,
    NumericalParameters
)
from schrodinger.laboratory.models import ExecutionStatus, ExperimentResult
from schrodinger.laboratory.resources import ResourceUsage

from .grid import Grid2D, Grid3D
from .potentials import (
    MultiDimensionalPotential,
    InfiniteSquareWell2D,
    IsotropicHarmonicOscillator2D,
    InfiniteCubicBox3D,
    IsotropicHarmonicOscillator3D,
    DoubleWell2D
)
from .solver import (
    MultiDimensionalSolverConfig,
    MultiDimensionalSolverResult,
    EigenvalueSolver2D,
    EigenvalueSolver3D
)
from .benchmarks import MultiDimensionalAnalyticalBenchmarks
from .observables import MultiDimensionalObservableEngine


@dataclass
class PerformanceBenchmarkReport:
    """CPU execution time and memory footprint profile for a 2D/3D solve."""
    dimensions: int
    grid_shape: List[int]
    matrix_dimension: int
    sparse_nnz: int
    method_used: str
    solve_time_seconds: float
    peak_memory_mb: float
    estimated_memory_mb: float
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MultiDimensionalVerificationAdapter:
    """
    Integrates 2D/3D numerical solutions with Milestone 21's verification status
    system, reproducibility metadata, and JSON-exportable `ScientificReport`.
    """

    def __init__(self, profile: Literal["strict", "standard", "approximate"] = "standard"):
        self.tolerances = VerificationTolerances.from_profile(profile)

    def verify_result(
        self,
        model_name: str,
        result: MultiDimensionalSolverResult,
        model_params: Optional[Dict[str, Any]] = None,
        energy_tolerance: Optional[float] = None
    ) -> ScientificReport:
        params = dict(model_params) if model_params is not None else {}
        mass = float(params.get("mass", 1.0))
        hbar = float(params.get("hbar", 1.0))
        e_tol = energy_tolerance if energy_tolerance is not None else max(self.tolerances.energy_abs_tol, 5e-2 if result.dimensions == 3 else 1e-2)

        checks: List[CheckResult] = []
        abs_errors: Dict[str, Any] = {}
        rel_errors: Dict[str, Any] = {}
        ref_record: Optional[ReferenceBenchmarkRecord] = None

        # 1. Eigenpair residual check
        checks.append(CheckResult(
            name="multidim_eigenpair_residuals",
            category="eigenvalues",
            passed=(result.max_residual <= self.tolerances.residual_tol),
            status=VerificationStatus.VERIFIED if result.max_residual <= self.tolerances.residual_tol else VerificationStatus.FAILED,
            measured_value=result.max_residual,
            tolerance=self.tolerances.residual_tol,
            justification=f"Max normalized residual = {result.max_residual:.2e}."
        ))

        # 2. Multidimensional wavefunction normalization check
        max_norm_err = max(abs(wf.norm - 1.0) for wf in result.wavefunctions)
        checks.append(CheckResult(
            name="multidim_wavefunction_normalization",
            category="wavefunction",
            passed=(max_norm_err <= self.tolerances.norm_tol),
            status=VerificationStatus.VERIFIED if max_norm_err <= self.tolerances.norm_tol else VerificationStatus.FAILED,
            measured_value=max_norm_err,
            tolerance=self.tolerances.norm_tol,
            justification=f"Max |integral |psi|^2 d^{result.dimensions}r - 1| = {max_norm_err:.2e}."
        ))

        # 3. Pairwise orthogonality check
        if len(result.wavefunctions) >= 2:
            max_ov = 0.0
            for i in range(len(result.wavefunctions)):
                for j in range(i + 1, len(result.wavefunctions)):
                    max_ov = max(max_ov, abs(result.wavefunctions[i].inner_product(result.wavefunctions[j])))
            checks.append(CheckResult(
                name="multidim_wavefunction_orthogonality",
                category="wavefunction",
                passed=(max_ov <= self.tolerances.orthogonality_tol),
                status=VerificationStatus.VERIFIED if max_ov <= self.tolerances.orthogonality_tol else VerificationStatus.FAILED,
                measured_value=max_ov,
                tolerance=self.tolerances.orthogonality_tol,
                justification=f"Max off-diagonal overlap = {max_ov:.2e}."
            ))

        # 4. Analytical benchmark comparison when available
        benchmarkable = {"infinite_square_well_2d", "harmonic_oscillator_2d", "infinite_cubic_box_3d", "harmonic_oscillator_3d"}
        if model_name in benchmarkable:
            cmp_rep = MultiDimensionalAnalyticalBenchmarks.compare_result(
                model_name=model_name, result=result, mass=mass, hbar=hbar
            )
            abs_errors["energies"] = cmp_rep.absolute_errors.tolist()
            abs_errors["max_energy_error"] = cmp_rep.max_absolute_error
            rel_errors["max_energy_relative_error"] = cmp_rep.max_relative_error
            if cmp_rep.ground_wavefunction_l2_error is not None:
                abs_errors["ground_wavefunction_l2_error"] = cmp_rep.ground_wavefunction_l2_error

            checks.append(CheckResult(
                name="multidim_analytical_energy_accuracy",
                category="benchmark",
                passed=(cmp_rep.max_absolute_error <= e_tol),
                status=VerificationStatus.VERIFIED if cmp_rep.max_absolute_error <= e_tol else VerificationStatus.FAILED,
                measured_value=cmp_rep.max_absolute_error,
                tolerance=e_tol,
                justification=f"Max |E_num - E_ana| = {cmp_rep.max_absolute_error:.2e} vs tol {e_tol:.2e}."
            ))
            checks.append(CheckResult(
                name="multidim_degeneracy_structure",
                category="benchmark",
                passed=cmp_rep.degeneracy_match,
                status=VerificationStatus.VERIFIED if cmp_rep.degeneracy_match else VerificationStatus.VERIFIED_WITH_WARNINGS,
                measured_value=float(len(cmp_rep.detected_degeneracies)),
                tolerance=float(len(cmp_rep.expected_degeneracies)),
                justification=f"Expected degeneracies {cmp_rep.expected_degeneracies}, detected {cmp_rep.detected_degeneracies}.",
                is_warning_only=True
            ))
            ref_record = ReferenceBenchmarkRecord(
                model_name=model_name,
                parameters=params,
                assumptions=[cmp_rep.boundary_assumptions],
                boundary_conditions="Homogeneous Dirichlet",
                reference_data={"energies": cmp_rep.analytical_energies}
            )

        meta = ReproducibilityEngine.capture_metadata(
            model_name=model_name,
            solver_config={"method": result.method_used, "matrix_dimension": result.matrix_dimension},
            model_parameters=params,
            physical_constants={"mass": mass, "hbar": hbar, "unit_system": result.potential.unit_system},
            grid_params={"dimensions": result.dimensions, "shape": list(result.grid.shape), "spacings": list(result.grid.spacings)},
            algorithm_selection=result.method_used
        )

        return ScientificReportGenerator.build(
            model_name=model_name,
            model_info={"dimensions": result.dimensions, "potential": result.potential.__class__.__name__},
            solver_config={"method": result.method_used, "matrix_dimension": result.matrix_dimension},
            numerical_results={"energies": [float(e) for e in result.energies], "degeneracies": result.degeneracies},
            checks=checks,
            reproducibility=meta,
            reference_record=ref_record,
            absolute_errors=abs_errors,
            relative_errors=rel_errors,
            residuals={"max_normalized_residual": result.max_residual}
        )


class MultiDimensionalExperimentRunner:
    """
    Integrates 2D/3D simulations with Milestone 22's `ExperimentResult`,
    reproducibility metadata, and resource-usage tracking without altering any
    existing 1D laboratory templates.
    """

    @staticmethod
    def run_experiment(
        title: str,
        model_name: str,
        grid: Any,
        potential: MultiDimensionalPotential,
        num_eigenvalues: int = 4,
        mass: float = 1.0,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        verification_profile: Literal["strict", "standard", "approximate"] = "standard"
    ) -> ExperimentResult:
        started = datetime.now(timezone.utc).isoformat()
        tracemalloc.start()
        t0 = time.perf_counter()

        cfg_solver = MultiDimensionalSolverConfig(
            num_eigenvalues=num_eigenvalues, accuracy_order=accuracy_order
        )
        if grid.dimensions == 2:
            res = EigenvalueSolver2D(cfg_solver).solve(grid, potential, mass=mass, hbar=hbar)
        elif grid.dimensions == 3:
            res = EigenvalueSolver3D(cfg_solver).solve(grid, potential, mass=mass, hbar=hbar)
        else:
            raise ValueError("MultiDimensionalExperimentRunner targets 2D and 3D systems.")

        obs = MultiDimensionalObservableEngine.analyze(
            res.wavefunctions[0], potential, mass=mass, hbar=hbar, accuracy_order=accuracy_order
        )
        ver_report = MultiDimensionalVerificationAdapter(profile=verification_profile).verify_result(
            model_name=model_name,
            result=res,
            model_params={"mass": mass, "hbar": hbar}
        )

        elapsed = time.perf_counter() - t0
        curr_b, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        finished = datetime.now(timezone.utc).isoformat()

        # Construct a Milestone-22-compatible configuration container
        # (stores 2D/3D shape cleanly in potential_params while keeping 1D schema intact)
        lab_cfg = ExperimentConfiguration(
            title=title,
            model_name="harmonic_oscillator" if "harmonic" in model_name else "infinite_square_well",
            objective=f"Automated {grid.dimensions}D quantum simulation for {model_name}.",
            physical=PhysicalParameters(
                mass=mass, hbar=hbar, unit_system=potential.unit_system,
                x_min=grid.bounds[0][0], x_max=grid.bounds[0][1],
                potential_params={"multidim_model": model_name, "grid_shape": list(grid.shape)}
            ),
            numerical=NumericalParameters(
                grid_points=grid.shape[0], num_eigenvalues=num_eigenvalues,
                accuracy_order=accuracy_order, verification_profile=verification_profile
            )
        )

        usage = ResourceUsage(
            execution_duration_seconds=float(elapsed),
            peak_memory_mb=float(peak_b / (1024.0 ** 2)),
            current_memory_mb=float(curr_b / (1024.0 ** 2)),
            matrix_dimension=res.matrix_dimension,
            grid_points=grid.total_points,
            num_eigenvalues=num_eigenvalues,
            estimated_output_bytes=sum(int(wf.psi.nbytes) for wf in res.wavefunctions),
            warnings=[]
        )

        return ExperimentResult(
            experiment_id=ver_report.experiment_id,
            configuration=lab_cfg,
            execution_status=ExecutionStatus.COMPLETED,
            started_at_utc=started,
            finished_at_utc=finished,
            scalar_outputs={
                "dimensions": grid.dimensions,
                "energies": [float(e) for e in res.energies],
                "ground_energy": float(res.energies[0]),
                "ground_kinetic_energy": obs.kinetic_energy,
                "ground_potential_energy": obs.potential_energy,
                "degeneracies": res.degeneracies
            },
            array_outputs={
                "energies": res.energies.copy(),
                "ground_density": res.wavefunctions[0].probability_density.copy()
            },
            analysis_summary={
                "dimensions": grid.dimensions,
                "expectation_position": obs.expectation_position,
                "expectation_momentum": obs.expectation_momentum,
                "angular_momentum": obs.expectation_angular_momentum
            },
            verification_status=ver_report.status,
            verification_report=ver_report,
            resource_usage=usage,
            solver_info={"method": res.method_used, "matrix_dimension": res.matrix_dimension},
            raw_objects={"solver_result": res, "observables": obs}
        )


class MultiDimensionalBenchmarkRunner:
    """Profiles CPU runtime and peak memory for 2D/3D sparse solves."""

    @staticmethod
    def profile_solve(
        grid: Any,
        potential: MultiDimensionalPotential,
        num_eigenvalues: int = 4
    ) -> PerformanceBenchmarkReport:
        tracemalloc.start()
        t0 = time.perf_counter()
        if grid.dimensions == 2:
            res = EigenvalueSolver2D().solve(grid, potential, num_eigenvalues=num_eigenvalues)
        elif grid.dimensions == 3:
            res = EigenvalueSolver3D().solve(grid, potential, num_eigenvalues=num_eigenvalues)
        else:
            raise ValueError("profile_solve expects a 2D or 3D grid.")
        elapsed = time.perf_counter() - t0
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return PerformanceBenchmarkReport(
            dimensions=grid.dimensions,
            grid_shape=list(grid.shape),
            matrix_dimension=res.matrix_dimension,
            sparse_nnz=int(res.hamiltonian_sparse.nnz),
            method_used=res.method_used,
            solve_time_seconds=float(elapsed),
            peak_memory_mb=float(peak_b / (1024.0 ** 2)),
            estimated_memory_mb=grid.memory_estimate.estimated_total_mb,
            recommendation=grid.memory_estimate.recommendation
        )
