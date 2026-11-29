from dataclasses import dataclass, asdict
import math
import time
import tracemalloc
from typing import Any, Dict, List, Optional
from .configuration import ExperimentConfiguration


@dataclass
class ResourceLimits:
    """Configurable CPU resource guardrails preventing uncontrolled memory or runtime growth."""
    max_grid_points: int = 20000
    max_matrix_dimension: int = 25000
    max_eigenvalues: int = 200
    max_sweep_runs: int = 500
    max_estimated_memory_mb: float = 1024.0
    warn_memory_mb: float = 128.0
    max_duration_seconds: float = 300.0

    def __post_init__(self) -> None:
        if self.max_grid_points < 10 or self.max_matrix_dimension < 10:
            raise ValueError("Grid and matrix dimension limits must be >= 10.")
        if self.max_estimated_memory_mb <= 0.0 or self.max_duration_seconds <= 0.0:
            raise ValueError("Memory and duration limits must be strictly positive.")


@dataclass
class ResourceEstimate:
    """Pre-execution computational cost estimate and safety warnings."""
    grid_points: int
    matrix_dimension: int
    num_eigenvalues: int
    num_time_steps: int
    sweep_size: int
    estimated_memory_mb: float
    estimated_output_mb: float
    is_expensive: bool
    within_limits: bool
    warnings: List[str]
    limit_violations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceUsage:
    """Observed CPU execution duration, peak memory, and output size summary."""
    execution_duration_seconds: float
    peak_memory_mb: float
    current_memory_mb: float
    matrix_dimension: int
    grid_points: int
    num_eigenvalues: int
    estimated_output_bytes: int
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ComputationalResourceManager:
    """
    Monitors CPU execution time, peak memory (`tracemalloc`), matrix dimensions,
    grid resolution, sweep sizes, and enforces configurable safety limits.
    """

    def __init__(self, limits: Optional[ResourceLimits] = None):
        self.limits = limits if limits is not None else ResourceLimits()
        self._start_time: Optional[float] = None
        self._tracing_started_here: bool = False

    def estimate_experiment(
        self,
        config: ExperimentConfiguration,
        sweep_size: int = 1
    ) -> ResourceEstimate:
        n_pts = config.numerical.grid_points
        channels = config.physical.num_channels if config.model_name == "coupled_quantum_channel" else 1
        mat_dim = n_pts * channels
        n_eigs = config.numerical.num_eigenvalues

        is_td = config.model_name in {
            "gaussian_wavepacket_propagation", "wavepacket_scattering",
            "quantum_state_evolution", "coupled_quantum_channel"
        }
        n_steps = (
            max(1, int(math.ceil((config.numerical.t_end - config.numerical.t_start) / config.numerical.dt)))
            if is_td
            else 0
        )

        # Conservative memory estimate (sparse matrix + eigenvectors / stored snapshots)
        bytes_per_val = 16.0  # complex128
        sparse_bytes = mat_dim * 5.0 * bytes_per_val * (channels ** 2)
        dense_est_bytes = (mat_dim ** 2) * bytes_per_val if mat_dim <= 600 else sparse_bytes * 4.0
        snapshots = (n_steps // max(config.numerical.save_every, 1) + 2) if is_td else n_eigs
        output_bytes = snapshots * mat_dim * bytes_per_val
        est_mem_mb = (dense_est_bytes + output_bytes) / (1024.0 ** 2)
        est_out_mb = (output_bytes * max(1, sweep_size)) / (1024.0 ** 2)

        warnings: List[str] = []
        violations: List[str] = []

        if n_pts > self.limits.max_grid_points:
            violations.append(f"grid_points ({n_pts}) exceeds limit ({self.limits.max_grid_points}).")
        if mat_dim > self.limits.max_matrix_dimension:
            violations.append(f"matrix_dimension ({mat_dim}) exceeds limit ({self.limits.max_matrix_dimension}).")
        if n_eigs > self.limits.max_eigenvalues:
            violations.append(f"num_eigenvalues ({n_eigs}) exceeds limit ({self.limits.max_eigenvalues}).")
        if sweep_size > self.limits.max_sweep_runs:
            violations.append(f"sweep_size ({sweep_size}) exceeds limit ({self.limits.max_sweep_runs}).")
        if est_mem_mb > self.limits.max_estimated_memory_mb:
            violations.append(
                f"Estimated memory ({est_mem_mb:.1f} MB) exceeds limit ({self.limits.max_estimated_memory_mb:.1f} MB)."
            )

        is_expensive = (
            est_mem_mb >= self.limits.warn_memory_mb
            or n_steps > 5000
            or sweep_size > 50
            or mat_dim > 2000
        )
        if is_expensive:
            warnings.append(
                f"Potentially expensive simulation: mat_dim={mat_dim}, steps={n_steps}, "
                f"sweep_size={sweep_size}, est_mem={est_mem_mb:.2f} MB."
            )

        return ResourceEstimate(
            grid_points=n_pts,
            matrix_dimension=mat_dim,
            num_eigenvalues=n_eigs,
            num_time_steps=n_steps,
            sweep_size=int(sweep_size),
            estimated_memory_mb=float(est_mem_mb),
            estimated_output_mb=float(est_out_mb),
            is_expensive=is_expensive,
            within_limits=(len(violations) == 0),
            warnings=warnings,
            limit_violations=violations
        )

    def start_monitoring(self) -> None:
        self._start_time = time.perf_counter()
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._tracing_started_here = True
        else:
            self._tracing_started_here = False
            tracemalloc.reset_peak()

    def stop_monitoring(
        self,
        config: ExperimentConfiguration,
        output_bytes: int = 0
    ) -> ResourceUsage:
        elapsed = (time.perf_counter() - self._start_time) if self._start_time is not None else 0.0
        curr_b, peak_b = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
        if self._tracing_started_here:
            tracemalloc.stop()
            self._tracing_started_here = False

        peak_mb = peak_b / (1024.0 ** 2)
        curr_mb = curr_b / (1024.0 ** 2)
        warnings: List[str] = []
        if peak_mb > self.limits.warn_memory_mb:
            warnings.append(f"Peak memory usage ({peak_mb:.2f} MB) exceeded warning threshold ({self.limits.warn_memory_mb:.1f} MB).")
        if elapsed > self.limits.max_duration_seconds:
            warnings.append(f"Execution duration ({elapsed:.2f}s) exceeded configured budget ({self.limits.max_duration_seconds:.1f}s).")

        channels = config.physical.num_channels if config.model_name == "coupled_quantum_channel" else 1
        return ResourceUsage(
            execution_duration_seconds=float(elapsed),
            peak_memory_mb=float(peak_mb),
            current_memory_mb=float(curr_mb),
            matrix_dimension=config.numerical.grid_points * channels,
            grid_points=config.numerical.grid_points,
            num_eigenvalues=config.numerical.num_eigenvalues,
            estimated_output_bytes=int(output_bytes),
            warnings=warnings
        )
