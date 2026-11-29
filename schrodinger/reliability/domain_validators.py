from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import integrate, linalg, sparse

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials.base import Potential
from schrodinger.potentials.time_dependent import TimeDependentPotential
from schrodinger.wavefunctions.wavefunction import Wavefunction
from schrodinger.wavefunctions.normalization import NormalizationEngine
from schrodinger.wavefunctions.orthogonality import OrthogonalityAnalyzer
from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from schrodinger.dynamics.time_dependent_engine import TimeDependentSolveResult
from schrodinger.coupled.coupled_hamiltonian import CoupledHamiltonian
from schrodinger.coupled.coupled_solver import CoupledSolverResult, CoupledEigenvalueSolver
from schrodinger.coupled.coupled_evolution import CoupledEvolutionResult
from schrodinger.solvers.solver_configuration import SolverConfig
from schrodinger.perturbation.non_degenerate import NonDegenerateStateResult
from schrodinger.perturbation.variational import VariationalResult
from schrodinger.perturbation.rayleigh_ritz import RayleighRitzConvergenceResult
from schrodinger.quantum_info.density_matrix import DensityMatrix, QuantumStateValidator
from schrodinger.quantum_info.purity_entropy import QuantumPurityAnalyzer, QuantumEntropyAnalyzer
from schrodinger.quantum_info.partial_trace import PartialTraceEngine
from schrodinger.quantum_info.entanglement import SchmidtDecompositionEngine
from schrodinger.quantum_info.fidelity import QuantumFidelityAnalyzer
from schrodinger.quantum_info.quantum_channels import QuantumChannel
from schrodinger.quantum_info.density_evolution import DensityEvolutionResult
from schrodinger.statistical.thermal_density import ThermalDensityMatrix
from schrodinger.statistical.thermodynamics import (
    InternalEnergyAnalyzer,
    FreeEnergyAnalyzer,
    ThermalEntropyAnalyzer,
    HeatCapacityAnalyzer
)
from schrodinger.statistical.thermal_populations import ThermalPopulationAnalyzer

from .status import (
    VerificationStatus,
    CheckResult,
    VerificationTolerances,
    VerificationStatusClassifier
)
from .error_estimation import ErrorEstimationEngine


@dataclass
class DomainValidationResult:
    """Aggregated read-only physical and mathematical checks for a single domain."""
    domain: str
    status: VerificationStatus
    justification: str
    checks: List[CheckResult]
    metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class PhysicalConsistencyValidator:
    """
    Independent, strictly read-only physical and mathematical validator spanning
    all computational milestones (Hamiltonians, eigenvalues, wavefunctions,
    time evolution, coupled systems, perturbation theory, quantum information,
    and quantum statistical mechanics).
    """

    def __init__(self, tolerances: Optional[VerificationTolerances] = None):
        self.tol = tolerances if tolerances is not None else VerificationTolerances()

    @staticmethod
    def _make_check(
        name: str,
        category: str,
        passed: bool,
        measured: Optional[float],
        tolerance: Optional[float],
        justification: str,
        is_warning_only: bool = False,
        approx_ok: bool = False
    ) -> CheckResult:
        if passed:
            st = VerificationStatus.APPROXIMATELY_VERIFIED if approx_ok else VerificationStatus.VERIFIED
        elif is_warning_only:
            st = VerificationStatus.VERIFIED_WITH_WARNINGS
        else:
            st = VerificationStatus.FAILED
        return CheckResult(
            name=name,
            category=category,
            passed=passed,
            status=st,
            measured_value=measured,
            tolerance=tolerance,
            justification=justification,
            is_warning_only=is_warning_only
        )

    # ------------------------------------------------------------------
    # 1. HAMILTONIAN & OPERATOR VALIDATION
    # ------------------------------------------------------------------
    def validate_operator(
        self,
        operator: Union[np.ndarray, sparse.spmatrix],
        expected_dimension: Optional[int] = None,
        expect_hermitian: bool = True,
        commuting_operator: Optional[Union[np.ndarray, sparse.spmatrix]] = None,
        test_state: Optional[np.ndarray] = None
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        is_square = (operator.ndim == 2 and operator.shape[0] == operator.shape[1])
        dim_ok = is_square and (expected_dimension is None or operator.shape[0] == expected_dimension)
        checks.append(self._make_check(
            "operator_dimensions", "operator", dim_ok, float(operator.shape[0]),
            float(expected_dimension) if expected_dimension is not None else None,
            f"Operator shape {operator.shape} matches expected square dimension."
        ))

        raw_data = operator.data if sparse.issparse(operator) else np.asarray(operator)
        finite_ok = bool(np.all(np.isfinite(raw_data)))
        checks.append(self._make_check(
            "operator_finiteness", "operator", finite_ok, 0.0 if finite_ok else 1.0, 0.0,
            "All operator entries are finite." if finite_ok else "Operator contains NaN/Inf."
        ))

        is_herm, herm_dev = HermiticityAnalyzer(tolerance=self.tol.hermiticity_tol).is_hermitian(operator)
        metrics["hermiticity_deviation"] = float(herm_dev)
        if expect_hermitian:
            checks.append(self._make_check(
                "operator_hermiticity", "operator", is_herm, float(herm_dev), self.tol.hermiticity_tol,
                f"max |H - H^dagger| = {herm_dev:.2e} vs tol {self.tol.hermiticity_tol:.2e}."
            ))
        else:
            checks.append(self._make_check(
                "operator_non_hermitian_acknowledged", "operator", True, float(herm_dev), None,
                f"Explicitly non-Hermitian operator model (|H - H^dagger| = {herm_dev:.2e})."
            ))

        # Sparse vs dense consistency & operator norm estimation
        if sparse.issparse(operator):
            op_norm = float(sparse.linalg.norm(operator, ord="fro"))
        else:
            op_norm = float(np.linalg.norm(operator, ord="fro"))
        metrics["frobenius_norm"] = op_norm

        if expect_hermitian and finite_ok and is_square and operator.shape[0] <= 250:
            dense = operator.toarray() if sparse.issparse(operator) else np.asarray(operator)
            raw_eigs = linalg.eigvals(dense)
            max_imag = float(np.max(np.abs(np.imag(raw_eigs))))
            metrics["max_eigenvalue_imag_part"] = max_imag
            checks.append(self._make_check(
                "eigenvalue_reality", "operator", max_imag <= self.tol.hermiticity_tol * max(1.0, op_norm),
                max_imag, self.tol.hermiticity_tol * max(1.0, op_norm),
                f"Max imaginary eigenvalue component = {max_imag:.2e}."
            ))

        if test_state is not None and finite_ok and is_square:
            vec = np.asarray(test_state, dtype=np.complex128).ravel()
            vec = vec / np.linalg.norm(vec)
            exp_val = complex(np.vdot(vec, operator.dot(vec) if sparse.issparse(operator) else operator @ vec))
            imag_exp = abs(exp_val.imag)
            metrics["test_expectation_imag"] = imag_exp
            if expect_hermitian:
                checks.append(self._make_check(
                    "expectation_reality", "operator", imag_exp <= self.tol.hermiticity_tol * max(1.0, abs(exp_val)),
                    imag_exp, self.tol.hermiticity_tol * max(1.0, abs(exp_val)),
                    f"Expectation imaginary component = {imag_exp:.2e}."
                ))

        if commuting_operator is not None and finite_ok:
            a = operator.tocsr() if sparse.issparse(operator) else np.asarray(operator)
            b = commuting_operator.tocsr() if sparse.issparse(commuting_operator) else np.asarray(commuting_operator)
            comm = a @ b - b @ a
            comm_err = float(np.max(np.abs(comm.data))) if sparse.issparse(comm) and comm.nnz > 0 else (
                0.0 if sparse.issparse(comm) else float(np.max(np.abs(comm)))
            )
            metrics["commutator_error"] = comm_err
            checks.append(self._make_check(
                "commutator_consistency", "operator", comm_err <= self.tol.hermiticity_tol * 100.0,
                comm_err, self.tol.hermiticity_tol * 100.0,
                f"max |[A, B]| = {comm_err:.2e}."
            ))

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=True)
        return DomainValidationResult("operator", status, just, checks, metrics, [c.justification for c in checks if c.is_warning_only and not c.passed])

    # ------------------------------------------------------------------
    # 2. WAVEFUNCTION NUMERICAL VALIDATION
    # ------------------------------------------------------------------
    def validate_wavefunctions(
        self,
        wavefunctions: Sequence[Wavefunction],
        grid: SpatialGrid,
        reference_wavefunctions: Optional[Sequence[np.ndarray]] = None
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        if not wavefunctions:
            checks.append(self._make_check("non_empty_wavefunctions", "wavefunction", False, 0.0, 1.0, "Empty wavefunction list."))
            status, just = VerificationStatusClassifier.classify(checks, has_reference_data=False)
            return DomainValidationResult("wavefunction", status, just, checks, metrics)

        max_norm_err = 0.0
        min_dens = float("inf")
        max_bc_err = 0.0
        grid_ok = True

        for wf in wavefunctions:
            if wf.x.shape != grid.grid.shape or not np.allclose(wf.x, grid.grid):
                grid_ok = False
                continue
            dens = np.abs(wf.psi) ** 2
            min_dens = min(min_dens, float(np.min(dens)))
            norm_val = NormalizationEngine.calculate_norm(wf.psi, wf.x)
            max_norm_err = max(max_norm_err, abs(norm_val - 1.0))
            if grid.boundary_condition == BoundaryCondition.DIRICHLET:
                max_bc_err = max(max_bc_err, float(max(abs(wf.psi[0]), abs(wf.psi[-1]))))

        metrics["max_norm_error"] = max_norm_err
        metrics["min_probability_density"] = min_dens
        metrics["max_boundary_error"] = max_bc_err

        checks.append(self._make_check("grid_compatibility", "wavefunction", grid_ok, 0.0 if grid_ok else 1.0, 0.0, "Wavefunctions align with SpatialGrid."))
        checks.append(self._make_check("wavefunction_normalization", "wavefunction", max_norm_err <= self.tol.norm_tol, max_norm_err, self.tol.norm_tol, f"Max |norm - 1| = {max_norm_err:.2e}."))
        checks.append(self._make_check("probability_density_non_negative", "wavefunction", min_dens >= -1e-15, min_dens, 0.0, f"Min |psi(x)|^2 = {min_dens:.2e}."))

        if grid.boundary_condition == BoundaryCondition.DIRICHLET:
            checks.append(self._make_check(
                "dirichlet_boundary_consistency", "wavefunction", max_bc_err <= self.tol.norm_tol,
                max_bc_err, self.tol.norm_tol, f"Max |psi(boundary)| = {max_bc_err:.2e}."
            ))

        # Pairwise orthogonality
        if len(wavefunctions) >= 2:
            max_ov = 0.0
            for i in range(len(wavefunctions)):
                for j in range(i + 1, len(wavefunctions)):
                    ov = abs(OrthogonalityAnalyzer.calculate_overlap(wavefunctions[i].psi, wavefunctions[j].psi, grid.grid))
                    max_ov = max(max_ov, float(ov))
            metrics["max_off_diagonal_overlap"] = max_ov
            checks.append(self._make_check(
                "wavefunction_orthogonality", "wavefunction", max_ov <= self.tol.orthogonality_tol,
                max_ov, self.tol.orthogonality_tol, f"Max |<psi_i|psi_j>| = {max_ov:.2e}."
            ))

        # Phase-independent comparison against reference wavefunctions
        has_ref = reference_wavefunctions is not None and len(reference_wavefunctions) > 0
        if has_ref:
            k_cmp = min(len(wavefunctions), len(reference_wavefunctions))  # type: ignore[arg-type]
            l2_errors: List[float] = []
            fidelities: List[float] = []
            for idx in range(k_cmp):
                fm = ErrorEstimationEngine.compute_function_metrics(
                    grid.grid, wavefunctions[idx].psi, reference_wavefunctions[idx], align_phase=True  # type: ignore[index]
                )
                l2_errors.append(fm.continuous_l2_error)
                if fm.complex_overlap_fidelity is not None:
                    fidelities.append(fm.complex_overlap_fidelity)
            max_l2 = float(max(l2_errors))
            metrics["wavefunction_l2_errors"] = l2_errors
            metrics["wavefunction_fidelities"] = fidelities
            checks.append(self._make_check(
                "wavefunction_reference_l2", "wavefunction", max_l2 <= self.tol.wavefunction_l2_tol,
                max_l2, self.tol.wavefunction_l2_tol,
                f"Max phase-aligned continuous L2 error = {max_l2:.2e}."
            ))

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=has_ref)
        return DomainValidationResult("wavefunction", status, just, checks, metrics)

    # ------------------------------------------------------------------
    # 3. EIGENVALUE & EIGENFUNCTION VERIFICATION
    # ------------------------------------------------------------------
    def validate_eigenpairs(
        self,
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        energies: Sequence[float],
        wavefunctions: Sequence[Wavefunction],
        grid: SpatialGrid,
        reference_energies: Optional[Sequence[float]] = None,
        interior_only: bool = True,
        compare_dense_sparse: bool = False
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}
        e_arr = np.asarray(energies, dtype=np.float64)

        # Eigenvalue ordering
        ordered = bool(np.all(np.diff(e_arr) >= -1e-12)) if e_arr.size > 1 else True
        checks.append(self._make_check("eigenvalue_ordering", "eigenvalues", ordered, 0.0 if ordered else 1.0, 0.0, "Eigenvalues sorted in ascending order."))

        # Eigenpair residuals
        residuals: List[float] = []
        norm_residuals: List[float] = []
        for e_val, wf in zip(e_arr, wavefunctions):
            vec = wf.psi[1:-1] if interior_only else wf.psi
            r, r_norm = ErrorEstimationEngine.eigenpair_residual(hamiltonian, float(e_val), vec)
            residuals.append(r)
            norm_residuals.append(r_norm)

        max_res = float(max(residuals)) if residuals else 0.0
        max_norm_res = float(max(norm_residuals)) if norm_residuals else 0.0
        metrics["residuals"] = residuals
        metrics["normalized_residuals"] = norm_residuals
        checks.append(self._make_check(
            "eigenpair_residuals", "eigenvalues", max_norm_res <= self.tol.residual_tol,
            max_norm_res, self.tol.residual_tol, f"Max normalized residual = {max_norm_res:.2e} (abs = {max_res:.2e})."
        ))

        # Optional independent dense vs sparse cross-check
        if compare_dense_sparse and hamiltonian.shape[0] <= 400:
            h_dense = hamiltonian.toarray() if sparse.issparse(hamiltonian) else np.asarray(hamiltonian)
            e_dense = linalg.eigvalsh(0.5 * (h_dense + np.conj(h_dense.T)))[: len(e_arr)]
            ds_diff = float(np.max(np.abs(e_arr - e_dense)))
            metrics["dense_sparse_max_diff"] = ds_diff
            checks.append(self._make_check(
                "dense_vs_sparse_consistency", "eigenvalues", ds_diff <= self.tol.residual_tol,
                ds_diff, self.tol.residual_tol, f"Max |E_solver - E_dense| = {ds_diff:.2e}."
            ))

        # Reference energy accuracy
        has_ref = reference_energies is not None and len(reference_energies) >= len(e_arr)
        if has_ref:
            ref_slice = np.asarray(reference_energies[: len(e_arr)], dtype=np.float64)  # type: ignore[index]
            err_m = ErrorEstimationEngine.compute_discrete_metrics(e_arr, ref_slice, zero_threshold=self.tol.zero_reference_tol)
            metrics["energy_error_metrics"] = err_m.to_summary_dict()
            checks.append(self._make_check(
                "energy_reference_accuracy", "eigenvalues",
                err_m.max_absolute_error <= self.tol.energy_abs_tol,
                err_m.max_absolute_error, self.tol.energy_abs_tol,
                f"Max |E_num - E_ref| = {err_m.max_absolute_error:.2e}."
            ))

        # Include wavefunction norm & orthogonality checks
        wf_val = self.validate_wavefunctions(wavefunctions, grid)
        checks.extend(wf_val.checks)
        metrics["wavefunction_metrics"] = wf_val.metrics

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=has_ref)
        return DomainValidationResult("eigenpairs", status, just, checks, metrics)

    # ------------------------------------------------------------------
    # 4. TIME-EVOLUTION STABILITY VERIFICATION (Milestones 14 & 15)
    # ------------------------------------------------------------------
    def validate_time_evolution(
        self,
        solve_result: TimeDependentSolveResult,
        is_time_dependent_hamiltonian: bool = False,
        reference_final_psi: Optional[np.ndarray] = None,
        comparison_results: Optional[Dict[str, TimeDependentSolveResult]] = None
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}
        evo = solve_result.evolution

        max_norm_dev = float(np.max(np.abs(evo.norms - 1.0)))
        metrics["max_norm_deviation"] = max_norm_dev
        checks.append(self._make_check(
            "time_evolution_norm_conservation", "dynamics",
            max_norm_dev <= self.tol.norm_tol, max_norm_dev, self.tol.norm_tol,
            f"Max |norm(t) - 1| = {max_norm_dev:.2e}."
        ))

        # Energy conservation applies ONLY to time-independent Hamiltonians
        if solve_result.observables is not None:
            e_traj = solve_result.observables.total_energy
            e_drift = float(np.max(np.abs(e_traj - e_traj[0])))
            metrics["max_energy_drift"] = e_drift
            if not is_time_dependent_hamiltonian:
                checks.append(self._make_check(
                    "static_hamiltonian_energy_conservation", "dynamics",
                    e_drift <= self.tol.energy_abs_tol, e_drift, self.tol.energy_abs_tol,
                    f"Time-independent H energy drift = {e_drift:.2e}."
                ))
            else:
                checks.append(self._make_check(
                    "time_dependent_energy_behavior", "dynamics",
                    bool(np.all(np.isfinite(e_traj))), e_drift, None,
                    f"Time-dependent H(t) energy varies physically (drift={e_drift:.2e}); conservation not assumed."
                ))

        has_ref = reference_final_psi is not None
        if reference_final_psi is not None:
            # Strict complex phase comparison (align_phase=False tests exact global phase accuracy!)
            fm_exact = ErrorEstimationEngine.compute_function_metrics(
                evo.grid.grid, evo.final_state.psi, reference_final_psi, align_phase=False
            )
            metrics["final_state_l2_error"] = fm_exact.continuous_l2_error
            checks.append(self._make_check(
                "time_evolution_reference_accuracy", "dynamics",
                fm_exact.continuous_l2_error <= self.tol.wavefunction_l2_tol,
                fm_exact.continuous_l2_error, self.tol.wavefunction_l2_tol,
                f"Final complex wavefunction L2 error vs reference = {fm_exact.continuous_l2_error:.2e}."
            ))

        if comparison_results:
            cross_diffs: Dict[str, float] = {}
            for name, other_res in comparison_results.items():
                fm = ErrorEstimationEngine.compute_function_metrics(
                    evo.grid.grid, evo.final_state.psi, other_res.evolution.final_state.psi, align_phase=False
                )
                cross_diffs[name] = fm.continuous_l2_error
            max_cross = max(cross_diffs.values()) if cross_diffs else 0.0
            metrics["integrator_cross_l2_errors"] = cross_diffs
            checks.append(self._make_check(
                "integrator_consistency", "dynamics",
                max_cross <= self.tol.wavefunction_l2_tol, max_cross, self.tol.wavefunction_l2_tol,
                f"Max L2 difference across integrators = {max_cross:.2e}."
            ))

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=has_ref or bool(comparison_results))
        return DomainValidationResult("time_evolution", status, just, checks, metrics)

    # ------------------------------------------------------------------
    # 5. COUPLED SYSTEM VERIFICATION (Milestone 16)
    # ------------------------------------------------------------------
    def validate_coupled_system(
        self,
        coupled_hamiltonian: CoupledHamiltonian,
        solver_result: CoupledSolverResult,
        evolution_result: Optional[CoupledEvolutionResult] = None,
        verify_uncoupled_limit: bool = True
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        h_sparse = coupled_hamiltonian.build_sparse()
        is_herm, herm_dev = HermiticityAnalyzer(tolerance=self.tol.hermiticity_tol).is_hermitian(h_sparse)
        metrics["hermiticity_deviation"] = herm_dev
        checks.append(self._make_check(
            "coupled_hamiltonian_hermiticity", "coupled", is_herm, herm_dev, self.tol.hermiticity_tol,
            f"Coupled Hamiltonian Hermiticity deviation = {herm_dev:.2e}."
        ))

        checks.append(self._make_check(
            "coupled_eigenpair_residuals", "coupled",
            solver_result.max_residual <= self.tol.residual_tol,
            solver_result.max_residual, self.tol.residual_tol,
            f"Max coupled eigenpair residual = {solver_result.max_residual:.2e}."
        ))

        max_norm_err = max(abs(st.total_norm - 1.0) for st in solver_result.eigenstates)
        max_pop_err = max(abs(float(np.sum(st.channel_populations)) - 1.0) for st in solver_result.eigenstates)
        metrics["max_complete_norm_error"] = max_norm_err
        metrics["max_channel_population_error"] = max_pop_err
        checks.append(self._make_check(
            "multi_component_normalization", "coupled",
            max_norm_err <= self.tol.norm_tol, max_norm_err, self.tol.norm_tol,
            f"Max complete-state norm error = {max_norm_err:.2e}."
        ))
        checks.append(self._make_check(
            "channel_population_conservation", "coupled",
            max_pop_err <= self.tol.probability_conservation_tol, max_pop_err, self.tol.probability_conservation_tol,
            f"Max |sum(P_c) - 1| = {max_pop_err:.2e}."
        ))

        # Uncoupled-limit verification
        if verify_uncoupled_limit:
            unc_ham = coupled_hamiltonian.uncoupled_hamiltonian()
            unc_solver = CoupledEigenvalueSolver(SolverConfig(num_eigenvalues=len(solver_result.energies)))
            unc_res = unc_solver.solve(unc_ham, include_uncoupled_comparison=False)
            is_zero_coupling = not coupled_hamiltonian.coupled_potential.has_nonzero_coupling(
                coupled_hamiltonian.grid.interior_points
            )
            diff_unc = float(np.max(np.abs(solver_result.energies - unc_res.energies)))
            metrics["uncoupled_limit_energy_diff"] = diff_unc
            if is_zero_coupling:
                checks.append(self._make_check(
                    "zero_coupling_reproduces_uncoupled_limit", "coupled",
                    diff_unc <= self.tol.residual_tol, diff_unc, self.tol.residual_tol,
                    f"Zero-coupling spectrum matches uncoupled limit within {diff_unc:.2e}."
                ))

        if evolution_result is not None:
            checks.append(self._make_check(
                "coupled_time_evolution_conservation", "coupled",
                evolution_result.max_norm_deviation <= self.tol.norm_tol,
                evolution_result.max_norm_deviation, self.tol.norm_tol,
                f"Coupled time evolution max norm drift = {evolution_result.max_norm_deviation:.2e}."
            ))

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=True)
        return DomainValidationResult("coupled_systems", status, just, checks, metrics)

    # ------------------------------------------------------------------
    # 6. PERTURBATION THEORY VALIDATION (Milestone 17)
    # ------------------------------------------------------------------
    def validate_perturbation(
        self,
        nd_results: Sequence[NonDegenerateStateResult],
        exact_numerical_energies: Optional[Sequence[float]] = None,
        variational_result: Optional[VariationalResult] = None,
        rayleigh_ritz_convergence: Optional[RayleighRitzConvergenceResult] = None
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}
        warnings: List[str] = []

        if nd_results:
            max_mix = max(r.max_mixing_ratio for r in nd_results)
            any_small_denom = any(r.small_denominator_detected for r in nd_results)
            metrics["max_mixing_ratio"] = max_mix
            metrics["small_denominator_detected"] = any_small_denom
            checks.append(self._make_check(
                "perturbative_validity_indicator", "perturbation",
                (not any_small_denom) and (max_mix < 0.25), max_mix, 0.25,
                f"Max mixing ratio |lambda W_mn / dE| = {max_mix:.3f}; small_denom={any_small_denom}. "
                "Note: Passing low-order checks does NOT prove global series convergence.",
                is_warning_only=(not any_small_denom)
            ))

        has_ref = exact_numerical_energies is not None and len(exact_numerical_energies) >= len(nd_results)
        if has_ref and nd_results:
            approx_e = np.array([r.total_approximate_energy for r in nd_results], dtype=np.float64)
            ref_e = np.asarray(exact_numerical_energies[: len(nd_results)], dtype=np.float64)  # type: ignore[index]
            err_m = ErrorEstimationEngine.compute_discrete_metrics(approx_e, ref_e)
            metrics["perturbation_error_metrics"] = err_m.to_summary_dict()
            checks.append(self._make_check(
                "perturbation_vs_numerical_accuracy", "perturbation",
                err_m.max_absolute_error <= self.tol.approx_energy_tol,
                err_m.max_absolute_error, self.tol.approx_energy_tol,
                f"Max |E_pert - E_num| = {err_m.max_absolute_error:.2e} vs approx tol {self.tol.approx_energy_tol:.2e}.",
                approx_ok=True
            ))

        if variational_result is not None and variational_result.upper_bound_verified is not None:
            checks.append(self._make_check(
                "variational_upper_bound", "perturbation",
                bool(variational_result.upper_bound_verified),
                variational_result.energy_error_vs_reference, 0.0,
                f"Variational E[psi] - E_0 = {variational_result.energy_error_vs_reference:.2e} >= 0."
            ))

        if rayleigh_ritz_convergence is not None:
            checks.append(self._make_check(
                "rayleigh_ritz_monotonic_convergence", "perturbation",
                rayleigh_ritz_convergence.is_monotonically_nonincreasing,
                0.0 if rayleigh_ritz_convergence.is_monotonically_nonincreasing else 1.0, 0.0,
                "Rayleigh-Ritz ground-state energy is monotonically non-increasing with basis size."
            ))

        status, just = VerificationStatusClassifier.classify(
            checks, has_reference_data=has_ref or (variational_result is not None), is_approximate_method=True
        )
        return DomainValidationResult("perturbation", status, just, checks, metrics, warnings)

    # ------------------------------------------------------------------
    # 7. QUANTUM INFORMATION VALIDATION (Milestone 18)
    # ------------------------------------------------------------------
    def validate_quantum_info(
        self,
        rho: DensityMatrix,
        bipartite_dims: Optional[Tuple[int, int]] = None,
        channel: Optional[QuantumChannel] = None,
        compare_state: Optional[DensityMatrix] = None,
        evolution: Optional[DensityEvolutionResult] = None
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        val = QuantumStateValidator.validate(
            rho,
            hermitian_tolerance=self.tol.hermiticity_tol,
            psd_tolerance=self.tol.psd_tol,
            trace_tolerance=self.tol.trace_tol
        )
        metrics["hermiticity_error"] = val.hermiticity_error
        metrics["trace_error"] = val.trace_error
        metrics["min_eigenvalue"] = val.min_eigenvalue

        checks.append(self._make_check("density_matrix_hermiticity", "quantum_info", val.is_hermitian, val.hermiticity_error, self.tol.hermiticity_tol, f"max |rho - rho^dagger| = {val.hermiticity_error:.2e}."))
        checks.append(self._make_check("density_matrix_trace", "quantum_info", val.has_unit_trace, val.trace_error, self.tol.trace_tol, f"|Tr(rho) - 1| = {val.trace_error:.2e}."))
        checks.append(self._make_check("density_matrix_psd", "quantum_info", val.is_positive_semidefinite, val.min_eigenvalue, -self.tol.psd_tol, f"min eig(rho) = {val.min_eigenvalue:.2e}."))

        if val.is_valid:
            pur = QuantumPurityAnalyzer.purity(rho)
            pur_ok = (1.0 / rho.dimension - 1e-7 <= pur <= 1.0 + 1e-7)
            metrics["purity"] = pur
            checks.append(self._make_check("purity_bounds", "quantum_info", pur_ok, pur, 1.0, f"Tr(rho^2) = {pur:.6f} in [1/d, 1]."))

            ent = QuantumEntropyAnalyzer.analyze(rho, base=2.0)
            metrics["von_neumann_entropy_bits"] = ent.von_neumann_entropy
            checks.append(self._make_check("entropy_bounds", "quantum_info", ent.bounds_valid, ent.von_neumann_entropy, ent.max_possible_entropy, f"S(rho) = {ent.von_neumann_entropy:.6f} in [0, log2(d)]."))

            if bipartite_dims is not None:
                rho_a = PartialTraceEngine.partial_trace(rho, trace_out=[1], subsystem_dims=bipartite_dims)
                val_a = rho_a.validate()
                checks.append(self._make_check("partial_trace_validity", "quantum_info", val_a.is_valid, val_a.trace_error, self.tol.trace_tol, "Reduced density matrix preserves trace, Hermiticity, and positivity."))
                if abs(pur - 1.0) <= 1e-7:
                    sch = SchmidtDecompositionEngine.decompose(rho, bipartite_dims[0], bipartite_dims[1])
                    metrics["schmidt_reconstruction_error"] = sch.reconstruction_error
                    checks.append(self._make_check("schmidt_reconstruction", "quantum_info", sch.reconstruction_error <= 1e-10, sch.reconstruction_error, 1e-10, f"Schmidt SVD reconstruction error = {sch.reconstruction_error:.2e}."))

            if compare_state is not None:
                fid_rep = QuantumFidelityAnalyzer.compare(rho, compare_state)
                metrics["fidelity"] = fid_rep.fidelity
                metrics["trace_distance"] = fid_rep.trace_distance
                checks.append(self._make_check("fidelity_and_trace_distance_bounds", "quantum_info", fid_rep.fuchs_van_de_graaf_satisfied, fid_rep.trace_distance, 1.0, "Fidelity, trace distance, and Fuchs-van de Graaf bounds satisfied."))

            if channel is not None:
                comp = channel.completeness_report
                app = channel.apply_with_report(rho)
                checks.append(self._make_check("kraus_completeness", "quantum_info", comp.is_trace_preserving, comp.completeness_error, 1e-10, f"Kraus completeness error = {comp.completeness_error:.2e}."))
                checks.append(self._make_check("channel_cptp_preservation", "quantum_info", app.trace_preserved and app.positivity_preserved, app.trace_change, self.tol.trace_tol, "Channel preserves trace and positive semidefiniteness."))

        if evolution is not None:
            checks.append(self._make_check("unitary_density_evolution_conservation", "quantum_info", evolution.conservation_verified, evolution.max_trace_error, self.tol.trace_tol, f"Unitary density evolution max trace error = {evolution.max_trace_error:.2e}."))

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=True)
        return DomainValidationResult("quantum_info", status, just, checks, metrics)

    # ------------------------------------------------------------------
    # 8. THERMODYNAMIC VALIDATION (Milestone 19)
    # ------------------------------------------------------------------
    def validate_thermodynamics(
        self,
        energies: Sequence[float],
        temperature: float,
        thermal_density: Optional[ThermalDensityMatrix] = None,
        reference_properties: Optional[Dict[str, float]] = None,
        unit_system: str = "dimensionless",
        k_b: Optional[float] = None
    ) -> DomainValidationResult:
        checks: List[CheckResult] = []
        metrics: Dict[str, Any] = {}

        u_res = InternalEnergyAnalyzer.analyze(energies, temperature, unit_system=unit_system, k_b=k_b, compare_derivative=True)  # type: ignore[arg-type]
        f_res = FreeEnergyAnalyzer.analyze(energies, temperature, unit_system=unit_system, k_b=k_b)  # type: ignore[arg-type]
        s_res = ThermalEntropyAnalyzer.analyze(energies, temperature, unit_system=unit_system, k_b=k_b)  # type: ignore[arg-type]
        cv_res = HeatCapacityAnalyzer.analyze(energies, temperature, unit_system=unit_system, k_b=k_b, compare_numerical_derivative=True)  # type: ignore[arg-type]
        pop_res = ThermalPopulationAnalyzer.analyze(energies, temperature, unit_system=unit_system, k_b=k_b)  # type: ignore[arg-type]

        metrics.update({
            "internal_energy": u_res.internal_energy,
            "helmholtz_free_energy": f_res.helmholtz_free_energy,
            "thermal_entropy": s_res.thermal_entropy_direct,
            "heat_capacity": cv_res.heat_capacity_fluctuation,
            "population_norm_error": pop_res.normalization_error
        })

        checks.append(self._make_check("thermal_population_normalization", "thermodynamics", pop_res.is_normalized, pop_res.normalization_error, 1e-8, f"|sum(p_n) - 1| = {pop_res.normalization_error:.2e}."))

        helm_err = abs(f_res.helmholtz_free_energy - (u_res.internal_energy - temperature * s_res.thermal_entropy_direct))
        metrics["helmholtz_identity_error"] = helm_err
        checks.append(self._make_check("helmholtz_free_energy_identity", "thermodynamics", helm_err <= self.tol.thermodynamic_identity_tol * max(1.0, abs(u_res.internal_energy)), helm_err, self.tol.thermodynamic_identity_tol, f"|F - (U - TS)| = {helm_err:.2e}."))

        checks.append(self._make_check("entropy_formulation_consistency", "thermodynamics", s_res.formulation_discrepancy <= self.tol.thermodynamic_identity_tol * max(1.0, s_res.thermal_entropy_direct), s_res.formulation_discrepancy, self.tol.thermodynamic_identity_tol, f"|-k_B Tr(rho ln rho) - k_B(ln Z + beta U)| = {s_res.formulation_discrepancy:.2e}."))

        if u_res.method_discrepancy is not None:
            checks.append(self._make_check("internal_energy_derivative_agreement", "thermodynamics", u_res.method_discrepancy <= self.tol.thermodynamic_identity_tol * max(1.0, abs(u_res.internal_energy)), u_res.method_discrepancy, self.tol.thermodynamic_identity_tol, f"|<H> - (-d ln Z / d beta)| = {u_res.method_discrepancy:.2e}."))

        if cv_res.method_discrepancy is not None:
            checks.append(self._make_check("heat_capacity_fluctuation_vs_derivative", "thermodynamics", cv_res.method_discrepancy <= self.tol.thermodynamic_identity_tol * max(1.0, cv_res.heat_capacity_fluctuation), cv_res.method_discrepancy, self.tol.thermodynamic_identity_tol, f"|C_V(fluct) - dU/dT| = {cv_res.method_discrepancy:.2e}."))

        if thermal_density is not None:
            tdm_val = thermal_density.validate()
            checks.append(self._make_check("thermal_density_matrix_validity", "thermodynamics", tdm_val.is_valid, tdm_val.trace_error, self.tol.trace_tol, "Thermal density matrix satisfies Hermiticity, PSD, and unit trace."))

        has_ref = reference_properties is not None
        if reference_properties is not None:
            if "internal_energy" in reference_properties:
                u_err = abs(u_res.internal_energy - reference_properties["internal_energy"])
                metrics["internal_energy_ref_error"] = u_err
                checks.append(self._make_check("internal_energy_vs_analytical", "thermodynamics", u_err <= self.tol.energy_abs_tol * max(1.0, abs(reference_properties["internal_energy"])), u_err, self.tol.energy_abs_tol, f"|U_num - U_ref| = {u_err:.2e}."))
            if "heat_capacity" in reference_properties:
                c_err = abs(cv_res.heat_capacity_fluctuation - reference_properties["heat_capacity"])
                metrics["heat_capacity_ref_error"] = c_err
                checks.append(self._make_check("heat_capacity_vs_analytical", "thermodynamics", c_err <= self.tol.energy_abs_tol * max(1.0, abs(reference_properties["heat_capacity"])), c_err, self.tol.energy_abs_tol, f"|C_V_num - C_V_ref| = {c_err:.2e}."))

        status, just = VerificationStatusClassifier.classify(checks, has_reference_data=has_ref or True)
        return DomainValidationResult("thermodynamics", status, just, checks, metrics)
