import math
from dataclasses import dataclass
from typing import Callable, List, Literal, Optional, Union
import numpy as np
from scipy import linalg, sparse

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from schrodinger.potentials.base import Potential
from schrodinger.potentials.time_dependent import TimeDependentPotential
from schrodinger.operators.kinetic_operator import KineticEnergyOperator
from schrodinger.operators.potential_operator import PotentialEnergyOperator
from schrodinger.operators.hamiltonian import Hamiltonian
from schrodinger.wavefunctions.wavefunction import Wavefunction
from schrodinger.dynamics.time_integrators import IntegratorType
from schrodinger.dynamics.time_dependent_engine import TimeDependentSchrodingerEngine
from .density_matrix import DensityMatrix, QuantumStateValidator
from .purity_entropy import QuantumPurityAnalyzer
from .coherence import QuantumCoherenceAnalyzer
from .fidelity import QuantumFidelityAnalyzer


HamiltonianInput = Union[
    np.ndarray,
    sparse.spmatrix,
    Callable[[float], Union[np.ndarray, sparse.spmatrix]]
]


@dataclass
class DensityEvolutionConfig:
    """Configuration for closed-system Liouville-von Neumann evolution d(rho)/dt = -(i/hbar)[H, rho]."""
    t_start: float = 0.0
    t_end: float = 1.0
    dt: float = 1e-2
    hbar: float = 1.0
    method: Literal["unitary_propagator", "rk4_commutator"] = "unitary_propagator"
    save_every: int = 1
    trace_tolerance: float = 1e-6
    hermitian_tolerance: float = 1e-8
    psd_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.t_start) and math.isfinite(self.t_end)):
            raise ValueError("t_start and t_end must be finite.")
        if self.t_end <= self.t_start:
            raise ValueError(f"t_end ({self.t_end}) must exceed t_start ({self.t_start}).")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"dt must be strictly positive. Received: {self.dt}")
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            raise ValueError(f"hbar must be strictly positive. Received: {self.hbar}")
        if self.method not in ("unitary_propagator", "rk4_commutator"):
            raise ValueError(f"Unsupported method: {self.method}")
        if self.save_every < 1:
            raise ValueError("save_every must be >= 1.")


@dataclass
class DensityEvolutionResult:
    """Trajectory and conservation diagnostics for closed-system density matrix evolution."""
    times: np.ndarray
    initial_state: DensityMatrix
    final_state: DensityMatrix
    states: List[DensityMatrix]
    traces: np.ndarray
    max_trace_error: float
    max_hermiticity_error: float
    min_eigenvalue_over_time: float
    purities: np.ndarray
    max_purity_drift: float
    l1_coherence_over_time: np.ndarray
    method_used: str
    num_steps: int
    conservation_verified: bool
    warnings: List[str]


@dataclass
class WavefunctionEvolutionComparison:
    """Verification comparing pure-state von Neumann evolution against TDSE wavefunction evolution."""
    final_fidelity: float
    final_trace_distance: float
    max_density_matrix_error: float
    density_evolution: DensityEvolutionResult
    is_equivalent: bool


class DensityMatrixEvolution:
    """
    Solves the closed-system Liouville-von Neumann equation:
        d(rho)/dt = -(i / hbar) * [H(t), rho]
    supporting static and time-dependent Hermitian Hamiltonians while monitoring
    trace preservation, Hermiticity, positive semidefiniteness, and purity conservation.
    """

    @staticmethod
    def _to_hermitian_dense(h_raw: Union[np.ndarray, sparse.spmatrix], dim: int, tol: float = 1e-8) -> np.ndarray:
        h_mat = h_raw.toarray().astype(np.complex128) if sparse.issparse(h_raw) else np.asarray(h_raw, dtype=np.complex128)
        if h_mat.shape != (dim, dim):
            raise ValueError(f"Hamiltonian shape {h_mat.shape} does not match density matrix shape {(dim, dim)}.")
        if not np.all(np.isfinite(h_mat)):
            raise ValueError("Hamiltonian contains non-finite entries.")
        err = float(np.max(np.abs(h_mat - np.conj(h_mat.T))))
        if err > tol:
            raise ValueError(f"Hamiltonian must be Hermitian for closed-system evolution (err={err:.2e}).")
        return 0.5 * (h_mat + np.conj(h_mat.T))

    @staticmethod
    def _unitary_from_hermitian(h_sym: np.ndarray, dt: float, hbar: float) -> np.ndarray:
        """Computes exact unitary propagator U = exp(-i * H * dt / hbar) via Hermitian eigh."""
        vals, vecs = linalg.eigh(h_sym)
        phases = np.exp(-1j * vals * dt / hbar)
        return (vecs * phases[np.newaxis, :]) @ np.conj(vecs.T)

    @staticmethod
    def _commutator_rhs(h_mat: Union[np.ndarray, sparse.spmatrix], rho_arr: np.ndarray, hbar: float) -> np.ndarray:
        if sparse.issparse(h_mat):
            h_rho = h_mat.dot(rho_arr)
            rho_h = np.conj(h_mat.dot(np.conj(rho_arr.T)).T)
        else:
            h_rho = h_mat @ rho_arr
            rho_h = rho_arr @ h_mat
        return (-1j / hbar) * (h_rho - rho_h)

    @classmethod
    def propagate(
        cls,
        initial_rho: DensityMatrix,
        hamiltonian: HamiltonianInput,
        config: DensityEvolutionConfig = DensityEvolutionConfig()
    ) -> DensityEvolutionResult:
        """Propagates `initial_rho` from t_start to t_end under H or H(t)."""
        QuantumStateValidator.assert_valid(initial_rho)
        dim = initial_rho.dimension
        is_td = callable(hamiltonian)

        total_duration = config.t_end - config.t_start
        num_steps = max(1, int(math.ceil(total_duration / config.dt - 1e-12)))
        dt_actual = total_duration / num_steps

        static_u: Optional[np.ndarray] = None
        static_h: Optional[Union[np.ndarray, sparse.spmatrix]] = None

        if not is_td:
            if config.method == "unitary_propagator":
                h_sym = cls._to_hermitian_dense(hamiltonian, dim)
                static_u = cls._unitary_from_hermitian(h_sym, dt_actual, config.hbar)
            else:
                if sparse.issparse(hamiltonian):
                    if hamiltonian.shape != (dim, dim):
                        raise ValueError("Sparse Hamiltonian shape mismatch.")
                    static_h = hamiltonian
                else:
                    static_h = cls._to_hermitian_dense(hamiltonian, dim)

        rho_curr = initial_rho.matrix.copy()
        saved_times: List[float] = [float(config.t_start)]
        saved_states: List[DensityMatrix] = [initial_rho.copy()]
        saved_traces: List[float] = [float(np.real(initial_rho.trace))]
        saved_purities: List[float] = [QuantumPurityAnalyzer.purity(initial_rho)]
        saved_coherences: List[float] = [QuantumCoherenceAnalyzer.l1_norm_coherence(initial_rho)]

        max_trace_err = abs(saved_traces[0] - 1.0)
        init_val = initial_rho.validate()
        max_herm_err = init_val.hermiticity_error
        min_eig_seen = init_val.min_eigenvalue
        warnings: List[str] = []

        t_curr = float(config.t_start)
        for step_idx in range(1, num_steps + 1):
            if config.method == "unitary_propagator":
                if static_u is not None:
                    u_step = static_u
                else:
                    h_mid = cls._to_hermitian_dense(hamiltonian(t_curr + 0.5 * dt_actual), dim)  # type: ignore[operator]
                    u_step = cls._unitary_from_hermitian(h_mid, dt_actual, config.hbar)
                rho_curr = u_step @ rho_curr @ np.conj(u_step.T)
            else:
                if static_h is not None:
                    h0 = h_mid = h1 = static_h
                else:
                    h0 = cls._to_hermitian_dense(hamiltonian(t_curr), dim)  # type: ignore[operator]
                    h_mid = cls._to_hermitian_dense(hamiltonian(t_curr + 0.5 * dt_actual), dim)  # type: ignore[operator]
                    h1 = cls._to_hermitian_dense(hamiltonian(t_curr + dt_actual), dim)  # type: ignore[operator]

                k1 = cls._commutator_rhs(h0, rho_curr, config.hbar)
                k2 = cls._commutator_rhs(h_mid, rho_curr + 0.5 * dt_actual * k1, config.hbar)
                k3 = cls._commutator_rhs(h_mid, rho_curr + 0.5 * dt_actual * k2, config.hbar)
                k4 = cls._commutator_rhs(h1, rho_curr + dt_actual * k3, config.hbar)
                rho_curr = rho_curr + (dt_actual / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            t_curr = config.t_start + step_idx * dt_actual
            if not np.all(np.isfinite(rho_curr)):
                raise RuntimeError(f"Non-finite density matrix encountered at step {step_idx} (t={t_curr:.6f}).")

            is_final = (step_idx == num_steps)
            if (step_idx % config.save_every == 0) or is_final:
                val_res = QuantumStateValidator.validate_array(
                    rho_curr,
                    hermitian_tolerance=config.hermitian_tolerance,
                    psd_tolerance=config.psd_tolerance,
                    trace_tolerance=config.trace_tolerance
                )
                max_trace_err = max(max_trace_err, val_res.trace_error)
                max_herm_err = max(max_herm_err, val_res.hermiticity_error)
                min_eig_seen = min(min_eig_seen, val_res.min_eigenvalue)

                if not val_res.is_valid:
                    warnings.append(f"t={t_curr:.4f}: " + "; ".join(val_res.violations))

                dm_snap = DensityMatrix(
                    rho_curr,
                    subsystem_dims=initial_rho.subsystem_dims,
                    grid=initial_rho.grid,
                    validate=False,
                    hermitian_tolerance=config.hermitian_tolerance,
                    psd_tolerance=config.psd_tolerance,
                    trace_tolerance=config.trace_tolerance
                )
                saved_times.append(float(t_curr))
                saved_states.append(dm_snap)
                saved_traces.append(val_res.trace_real)

                if val_res.is_valid:
                    saved_purities.append(QuantumPurityAnalyzer.purity(dm_snap))
                    saved_coherences.append(QuantumCoherenceAnalyzer.l1_norm_coherence(dm_snap))
                else:
                    saved_purities.append(float(np.real(np.trace(rho_curr @ rho_curr))))
                    abs_m = np.abs(rho_curr)
                    saved_coherences.append(float(np.sum(abs_m) - np.sum(np.diag(abs_m))))

        pur_arr = np.asarray(saved_purities, dtype=np.float64)
        max_pur_drift = float(np.max(np.abs(pur_arr - pur_arr[0])))
        conserved = (
            max_trace_err <= config.trace_tolerance
            and max_herm_err <= config.hermitian_tolerance
            and min_eig_seen >= -config.psd_tolerance
        )

        return DensityEvolutionResult(
            times=np.asarray(saved_times, dtype=np.float64),
            initial_state=initial_rho,
            final_state=saved_states[-1],
            states=saved_states,
            traces=np.asarray(saved_traces, dtype=np.float64),
            max_trace_error=float(max_trace_err),
            max_hermiticity_error=float(max_herm_err),
            min_eigenvalue_over_time=float(min_eig_seen),
            purities=pur_arr,
            max_purity_drift=max_pur_drift,
            l1_coherence_over_time=np.asarray(saved_coherences, dtype=np.float64),
            method_used=config.method,
            num_steps=num_steps,
            conservation_verified=conserved,
            warnings=warnings
        )

    @classmethod
    def compare_with_wavefunction_evolution(
        cls,
        initial_wf: Wavefunction,
        grid: SpatialGrid,
        potential: Union[Potential, TimeDependentPotential],
        t_end: float = 0.5,
        dt: float = 5e-3,
        mass: float = 1.0,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        equivalence_tolerance: float = 1e-3
    ) -> WavefunctionEvolutionComparison:
        """
        Propagates a pure spatial state via both:
          1. Milestone 14 TimeDependentSchrodingerEngine (Crank-Nicolson)
          2. Milestone 18 DensityMatrixEvolution (von Neumann equation)
        and verifies fidelity and trace distance agreement.
        """
        interior_only = (grid.boundary_condition == BoundaryCondition.DIRICHLET)
        rho_0 = DensityMatrix.from_wavefunction(initial_wf, grid=grid, interior_only=interior_only)

        fd = FiniteDifferenceEngine(grid)
        kin = KineticEnergyOperator(fd, mass=mass, hbar=hbar)

        if isinstance(potential, TimeDependentPotential):
            def h_of_t(t_val: float) -> sparse.csr_matrix:
                pot_t = PotentialEnergyOperator(grid, potential.at_time(t_val))
                return Hamiltonian(kin, pot_t).build_sparse(
                    accuracy_order=accuracy_order, interior_only=interior_only
                )
            h_input: HamiltonianInput = h_of_t
        else:
            pot_op = PotentialEnergyOperator(grid, potential)
            h_input = Hamiltonian(kin, pot_op).build_sparse(
                accuracy_order=accuracy_order, interior_only=interior_only
            )

        evo_cfg = DensityEvolutionConfig(
            t_start=0.0, t_end=t_end, dt=dt, hbar=hbar, method="unitary_propagator"
        )
        dm_evo = cls.propagate(rho_0, h_input, config=evo_cfg)

        tdse = TimeDependentSchrodingerEngine(mass=mass, hbar=hbar, accuracy_order=accuracy_order)
        wf_res = tdse.propagate(
            grid=grid,
            potential=potential,
            initial_state=initial_wf,
            t_end=t_end,
            dt=dt,
            method=IntegratorType.CRANK_NICOLSON,
            store_intermediate_states=False,
            compute_observables=False
        )
        rho_from_wf = DensityMatrix.from_wavefunction(
            wf_res.evolution.final_state, grid=grid, interior_only=interior_only
        )

        fid = QuantumFidelityAnalyzer.mixed_state_fidelity(dm_evo.final_state, rho_from_wf)
        tr_dist = QuantumFidelityAnalyzer.trace_distance(dm_evo.final_state, rho_from_wf)
        max_mat_err = float(np.max(np.abs(dm_evo.final_state.matrix - rho_from_wf.matrix)))

        return WavefunctionEvolutionComparison(
            final_fidelity=fid,
            final_trace_distance=tr_dist,
            max_density_matrix_error=max_mat_err,
            density_evolution=dm_evo,
            is_equivalent=(tr_dist <= equivalence_tolerance and fid >= 1.0 - equivalence_tolerance)
        )
