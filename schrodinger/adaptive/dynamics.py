"""
Extensible Adaptive Time-Dependent Schrödinger Equation (TDSE) Interface and
Unitary Non-Uniform Crank-Nicolson Prototype (Milestone 28, Experimental).

Mathematical property:
  Using the M-symmetrized non-uniform FDM Hamiltonian H_sym = M^{1/2} H_raw M^{-1/2},
  the Crank-Nicolson step on y = M^{1/2} psi:
      (I + i dt / (2 hbar) H_sym) y^{n+1} = (I - i dt / (2 hbar) H_sym) y^n
  is strictly unitary in the dual-cell L2 norm (||psi^{n+1}||_M == ||psi^n||_M)
  between mesh adaptation events.

Adaptation & Honest Limitation Disclosure:
  - Every `adapt_every` steps, spatial probability gradients and wavefunction
    curvature are monitored. If refinement/coarsening changes the mesh, the
    complex wavefunction is explicitly transferred via `WavefunctionTransferEngine`
    (never silently discarded or left on mismatched nodes) and renormalized with
    transfer drift logged.
  - Because non-linear interpolation between non-nested meshes introduces small
    O(h^3) phase/energy perturbations at adaptation events, this module is classified
    as an **Experimental** 1D prototype; conservative space-time FEM TDSE remains
    future work.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import List, Literal, Optional
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.fem.assembly import FEMPotentialLike
from schrodinger.spectral.grid import resolve_hbar
from .grid import AdaptiveGrid
from .fdm import NonUniformFDMOperators
from .indicators import LocalErrorEstimator
from .refinement import (
    CoarseningConfig,
    MarkingConfig,
    MeshCoarseningManager,
    MeshRefinementManager,
    RefinementMarker,
    RefinementStrategy
)
from .transfer import WavefunctionTransferEngine


@dataclass
class AdaptiveTDSEConfig:
    """Configuration for adaptive-mesh wavepacket time evolution."""
    dt: float = 5e-3
    t_end: float = 0.5
    save_every: int = 10
    adapt_every: int = 20
    marking: MarkingConfig = field(
        default_factory=lambda: MarkingConfig(
            strategy=RefinementStrategy.DORFLER_BULK,
            dorfler_theta=0.5,
            max_refine_fraction=0.25,
            max_refinement_level=4,
            max_cells=300
        )
    )
    coarsening: CoarseningConfig = field(
        default_factory=lambda: CoarseningConfig(enabled=True, coarsen_threshold_ratio=0.02, min_cell_age=1)
    )

    def __post_init__(self) -> None:
        if self.dt <= 0.0 or self.t_end <= 0.0:
            raise InvalidPhysicalParameterError("dt and t_end must be > 0.")
        if self.save_every < 1 or self.adapt_every < 1:
            raise InvalidPhysicalParameterError("save_every and adapt_every must be >= 1.")


@dataclass
class AdaptiveTDSEResult:
    """Time-evolution snapshots on potentially changing spatial meshes."""
    times: np.ndarray
    grids: List[AdaptiveGrid]
    states: List[np.ndarray]
    norms: np.ndarray
    expectation_x: np.ndarray
    adaptation_events: int
    max_norm_error: float
    max_transfer_drift: float


class AdaptiveTimeEvolutionInterface(ABC):
    """Abstract base interface for future adaptive space-time TDSE propagators."""

    @abstractmethod
    def propagate(
        self,
        initial_grid: AdaptiveGrid,
        psi0: np.ndarray,
        potential: FEMPotentialLike,
        config: AdaptiveTDSEConfig
    ) -> AdaptiveTDSEResult:
        """Evolves `psi0` while adapting the spatial mesh and monitoring norm conservation."""


class AdaptiveCrankNicolsonPrototype(AdaptiveTimeEvolutionInterface):
    """
    Experimental 1D adaptive-mesh Crank-Nicolson propagator on `AdaptiveGrid`.
    Strictly preserves complex amplitudes, monitors wavepacket localization/gradients,
    transfers states explicitly upon mesh adaptation, and verifies probability norm.
    """

    def __init__(
        self,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ):
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError("mass must be finite and > 0.")
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)

    def _build_cn_factors(self, grid: AdaptiveGrid, potential: FEMPotentialLike, dt: float) -> tuple:
        _, h_sym, w_act, active = NonUniformFDMOperators.build_symmetrized_hamiltonian(
            grid, potential, mass=self.mass, unit_system=self.unit_system, hbar=self.hbar
        )
        m = h_sym.shape[0]
        ident = sparse.identity(m, format="csc", dtype=np.complex128)
        factor = 1j * dt / (2.0 * self.hbar)
        a_lhs = (ident + factor * h_sym.astype(np.complex128)).tocsc()
        b_rhs = (ident - factor * h_sym.astype(np.complex128)).tocsr()
        lu = splu(a_lhs)
        return lu, b_rhs, np.sqrt(w_act), active

    def propagate(
        self,
        initial_grid: AdaptiveGrid,
        psi0: np.ndarray,
        potential: FEMPotentialLike,
        config: Optional[AdaptiveTDSEConfig] = None
    ) -> AdaptiveTDSEResult:
        cfg = config if config is not None else AdaptiveTDSEConfig()
        grid = initial_grid
        psi = np.asarray(psi0, dtype=np.complex128).copy()
        nrm0 = grid.norm(psi)
        if nrm0 <= 1e-15:
            raise InvalidPhysicalParameterError("Initial wavepacket has zero norm.")
        psi /= nrm0

        n_steps = max(1, int(round(cfg.t_end / cfg.dt)))
        dt = float(cfg.t_end) / n_steps
        lu, b_rhs, sqrt_w, active = self._build_cn_factors(grid, potential, dt)

        times = [0.0]
        grids = [grid]
        states = [psi.copy()]
        norms = [grid.norm(psi)]
        exs = [float(np.real(grid.integrate(grid.x.astype(np.float64) * (np.abs(psi) ** 2))))]
        adapt_events = 0
        max_transfer_drift = 0.0

        for step in range(1, n_steps + 1):
            y = sqrt_w * psi[active]
            y_next = lu.solve(b_rhs @ y)
            psi_next = np.zeros(grid.num_nodes, dtype=np.complex128)
            psi_next[active] = y_next / sqrt_w
            psi = psi_next

            if (step % cfg.adapt_every == 0) and (step < n_steps):
                # Monitor probability-density gradient + curvature localization
                err_rep = LocalErrorEstimator.probability_density_variation(grid, [psi])
                dec = RefinementMarker.mark(grid, err_rep, cfg.marking, potential=potential)
                cand_grid = grid
                if dec.cells_to_refine.size > 0:
                    cand_grid = MeshRefinementManager.refine(
                        grid, dec.cells_to_refine, enforce_balance=True, max_cells=cfg.marking.max_cells
                    )
                if cfg.coarsening.enabled and cand_grid.num_cells == grid.num_cells:
                    cand_grid, _ = MeshCoarseningManager.coarsen(grid, err_rep, cfg.coarsening)

                if cand_grid.num_cells != grid.num_cells:
                    psi, t_rep = WavefunctionTransferEngine.transfer_grid_wavefunction(
                        grid, psi, cand_grid, method="cubic", renormalize=True
                    )
                    max_transfer_drift = max(max_transfer_drift, t_rep.norm_drift_before_correction)
                    grid = cand_grid
                    lu, b_rhs, sqrt_w, active = self._build_cn_factors(grid, potential, dt)
                    adapt_events += 1

            if (step % cfg.save_every == 0) or (step == n_steps):
                t_now = step * dt
                times.append(t_now)
                grids.append(grid)
                states.append(psi.copy())
                norms.append(grid.norm(psi))
                exs.append(float(np.real(grid.integrate(grid.x.astype(np.float64) * (np.abs(psi) ** 2)))))

        norms_arr = np.asarray(norms, dtype=np.float64)
        return AdaptiveTDSEResult(
            times=np.asarray(times, dtype=np.float64),
            grids=grids,
            states=states,
            norms=norms_arr,
            expectation_x=np.asarray(exs, dtype=np.float64),
            adaptation_events=adapt_events,
            max_norm_error=float(np.max(np.abs(norms_arr - 1.0))),
            max_transfer_drift=float(max_transfer_drift)
        )
