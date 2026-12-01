"""
Open-Boundary Time-Dependent Schrödinger Equation (TDSE) Propagator (Milestone 29).

Solves:
    i * hbar * d(psi)/dt = H_eff psi
via sparse complex Crank-Nicolson on uniform or non-uniform 1D grids supporting
Dirichlet, Neumann, Robin, Periodic, Mixed, CAP, and Schrödinger PML boundaries.

Probability accounting (does NOT misclassify intentional absorption as norm failure):
  - For CAP (V_eff = V - i W, W >= 0), the discrete Crank-Nicolson probability balance
    with midpoint state psi_mid = 0.5 * (psi^{n+1} + psi^n) satisfies:
        ||psi^{n+1}||_M^2 - ||psi^n||_M^2 = -(2 * dt / hbar) * sum_i w_i W(x_i) |psi_mid_i|^2
    to machine precision (when boundary fluxes vanish).
  - For PML (complex coordinate stretching), absorbed probability is tracked via both
    domain probability loss (P_0 - P_remaining) and outward probability current J(x)
    integrated across the physical-to-absorbing interfaces.
"""

from dataclasses import dataclass
import math
import time
from typing import List, Literal, Optional, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from schrodinger.adaptive.fdm import NonUniformFDMOperators
from schrodinger.adaptive.grid import NonUniformGrid
from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError, NumericalInstabilityError
from schrodinger.fem.assembly import FEMPotentialLike
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.spectral.grid import resolve_hbar
from .types import BoundaryConditionManager, MixedBoundary, OpenQuantumDomain
from .absorbing import AbsorberLike, ComplexAbsorbingPotential, PMLBoundary
from .solvers import FDMBoundaryIntegrator


@dataclass
class OpenBoundaryTDSEConfig:
    """Configuration for open-boundary Crank-Nicolson propagation."""
    dt: float = 5e-3
    t_end: float = 4.0
    save_every: int = 10
    normalize_initial: bool = True
    max_norm_growth_tolerance: float = 1e-6  # Detects unphysical instability (norm > P0 + tol)

    def __post_init__(self) -> None:
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise InvalidPhysicalParameterError(f"dt must be finite and > 0. Received: {self.dt}.")
        if not math.isfinite(self.t_end) or self.t_end <= 0.0:
            raise InvalidPhysicalParameterError(f"t_end must be finite and > 0. Received: {self.t_end}.")
        if not isinstance(self.save_every, (int, np.integer)) or int(self.save_every) < 1:
            raise InvalidPhysicalParameterError("save_every must be an integer >= 1.")


@dataclass
class OpenBoundaryTDSEResult:
    """Complete open-boundary TDSE trajectory and probability balance telemetry."""
    grid: NonUniformGrid
    domain: OpenQuantumDomain
    boundary: MixedBoundary
    absorber_type: str                     # "NONE" | "CAP" | "PML"
    times: np.ndarray                      # Shape (T,)
    states: np.ndarray                     # Shape (T, N), complex128
    remaining_probability: np.ndarray      # Total ||psi(t)||_M^2 on full computational domain
    physical_probability: np.ndarray       # Probability strictly inside [phys_min, phys_max]
    absorbing_layer_probability: np.ndarray
    absorbed_probability: np.ndarray       # Cumulative absorbed probability P_abs(t)
    probability_balance_error: np.ndarray  # |P_remaining(t) + P_absorbed(t) - P_0|
    net_outward_flux_left: float           # Time-integrated outward current at physical_x_min
    net_outward_flux_right: float          # Time-integrated outward current at physical_x_max
    max_balance_error: float
    final_remaining_probability: float
    final_physical_probability: float
    final_absorbed_probability: float
    is_numerically_stable: bool
    elapsed_seconds: float


class OpenBoundaryTDSESolver:
    """
    Unconditionally stable sparse Crank-Nicolson TDSE solver supporting arbitrary
    non-uniform grids, mixed BCs, Complex Absorbing Potentials (CAP), and PML.
    """

    def __init__(
        self,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ):
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)

    @staticmethod
    def gaussian_wavepacket(
        grid: Union[SpatialGrid, NonUniformGrid],
        x0: float,
        k0: float,
        sigma0: float
    ) -> np.ndarray:
        """Constructs a normalized 1D complex Gaussian wavepacket on uniform or non-uniform grids."""
        if sigma0 <= 0.0 or not math.isfinite(sigma0):
            raise InvalidPhysicalParameterError(f"sigma0 must be > 0. Received: {sigma0}.")
        nu = grid if isinstance(grid, NonUniformGrid) else NonUniformGrid.from_spatial_grid(grid)
        x = nu.x.astype(np.float64)
        psi = np.exp(-((x - float(x0)) ** 2) / (4.0 * float(sigma0) ** 2)) * np.exp(1j * float(k0) * x)
        nrm = nu.norm(psi)
        if nrm <= 1e-15:
            raise InvalidPhysicalParameterError("Initial Gaussian wavepacket has negligible support on grid.")
        return (psi / nrm).astype(np.complex128)

    def propagate(
        self,
        grid: Union[SpatialGrid, NonUniformGrid],
        psi0: np.ndarray,
        potential: FEMPotentialLike,
        config: Optional[OpenBoundaryTDSEConfig] = None,
        boundary: Optional[MixedBoundary] = None,
        absorber: AbsorberLike = None,
        domain: Optional[OpenQuantumDomain] = None
    ) -> OpenBoundaryTDSEResult:
        cfg = config if config is not None else OpenBoundaryTDSEConfig()
        nu = grid if isinstance(grid, NonUniformGrid) else NonUniformGrid.from_spatial_grid(grid)
        bc = boundary if boundary is not None else BoundaryConditionManager.dirichlet(0.0, 0.0)

        if absorber is not None:
            dom = absorber.domain
            if domain is not None and (
                not math.isclose(domain.physical_x_min, dom.physical_x_min, abs_tol=1e-9)
                or not math.isclose(domain.physical_x_max, dom.physical_x_max, abs_tol=1e-9)
            ):
                raise InvalidGridError("Provided OpenQuantumDomain does not match absorber.domain.")
        elif domain is not None:
            dom = domain
        else:
            dom = OpenQuantumDomain(nu.x_min, nu.x_max, 0.0, 0.0)

        psi = np.asarray(psi0, dtype=np.complex128).copy()
        if psi.shape != (nu.num_nodes,):
            raise InvalidGridError(f"psi0 shape {psi.shape} != grid.num_nodes ({nu.num_nodes}).")
        nrm0 = nu.norm(psi)
        if nrm0 <= 1e-15:
            raise InvalidPhysicalParameterError("Initial wavefunction psi0 has zero norm.")
        if cfg.normalize_initial:
            psi /= nrm0

        t0 = time.perf_counter()
        sys_fdm = FDMBoundaryIntegrator.assemble(
            nu, potential, boundary=bc, mass=self.mass,
            unit_system=self.unit_system, hbar=self.hbar, absorber=absorber
        )

        # Enforce initial Dirichlet boundary values if prescribed
        if not bc.is_periodic:
            mask_inactive = np.ones(nu.num_nodes, dtype=bool)
            mask_inactive[sys_fdm.active_indices] = False
            psi[mask_inactive] = sys_fdm.dirichlet_lift_full[mask_inactive]

        n_steps = max(1, int(round(cfg.t_end / cfg.dt)))
        dt = float(cfg.t_end) / n_steps
        h_act = sys_fdm.H_active.astype(np.complex128)
        m = h_act.shape[0]
        ident = sparse.identity(m, format="csc", dtype=np.complex128)
        half_fac = 1j * dt / (2.0 * self.hbar)
        a_lhs = (ident + half_fac * h_act).tocsc()
        b_rhs = (ident - half_fac * h_act).tocsr()
        rhs_step = (1j * dt / self.hbar) * sys_fdm.boundary_rhs_active.astype(np.complex128)
        lu = splu(a_lhs)

        x = nu.x.astype(np.float64)
        w_full = nu.dual_weights.astype(np.float64)
        w_act = sys_fdm.weights_active.astype(np.float64)
        phys_mask = dom.physical_mask(x)
        abs_mask = ~phys_mask

        # Precompute CAP W(x) on active nodes for exact discrete dissipation balance
        is_cap = isinstance(absorber, ComplexAbsorbingPotential)
        is_pml = isinstance(absorber, PMLBoundary)
        w_cap_act = absorber.evaluate_W(x[sys_fdm.active_indices]) if is_cap else np.zeros(m, dtype=np.float64)

        # Interface indices for outward probability current monitoring
        d1_mat = NonUniformFDMOperators.first_derivative_matrix(nu)
        idx_l = int(np.argmin(np.abs(x - dom.physical_x_min)))
        idx_r = int(np.argmin(np.abs(x - dom.physical_x_max)))
        j_pref = self.hbar / self.mass

        def _prob_parts(state: np.ndarray) -> Tuple[float, float, float]:
            dens = np.abs(state) ** 2
            p_tot = float(np.sum(w_full * dens))
            p_phys = float(np.sum(w_full[phys_mask] * dens[phys_mask]))
            p_lay = float(np.sum(w_full[abs_mask] * dens[abs_mask]))
            return p_tot, p_phys, p_lay

        p0, p0_phys, p0_lay = _prob_parts(psi)
        cum_absorbed = 0.0
        flux_l = 0.0
        flux_r = 0.0
        stable = True

        times = [0.0]
        states = [psi.copy()]
        rem_probs = [p0]
        phys_probs = [p0_phys]
        lay_probs = [p0_lay]
        abs_probs = [0.0]
        bal_errs = [0.0]

        for step in range(1, n_steps + 1):
            psi_act_old = psi[sys_fdm.active_indices]
            psi_act_new = lu.solve(b_rhs @ psi_act_old + rhs_step)

            if not np.all(np.isfinite(psi_act_new)):
                raise NumericalInstabilityError(f"Non-finite wavefunction encountered at TDSE step {step}.")

            psi_next = sys_fdm.dirichlet_lift_full.astype(np.complex128).copy()
            psi_next[sys_fdm.active_indices] = psi_act_new
            if bc.is_periodic:
                phase = complex(np.exp(1j * bc.left.bloch_phase))  # type: ignore[attr-defined]
                psi_next[-1] = phase * psi_next[0]

            # Probability absorption tracking
            psi_mid_full = 0.5 * (psi + psi_next)
            if is_cap:
                psi_mid_act = 0.5 * (psi_act_old + psi_act_new)
                d_abs = (2.0 * dt / self.hbar) * float(np.sum(w_act * w_cap_act * (np.abs(psi_mid_act) ** 2)))
                cum_absorbed += d_abs
            elif is_pml:
                p_old = float(np.sum(w_full * (np.abs(psi) ** 2)))
                p_new = float(np.sum(w_full * (np.abs(psi_next) ** 2)))
                cum_absorbed += (p_old - p_new)

            # Outward probability current across physical boundaries
            dpsi_mid = d1_mat @ psi_mid_full
            j_l = j_pref * float(np.imag(np.conj(psi_mid_full[idx_l]) * dpsi_mid[idx_l]))
            j_r = j_pref * float(np.imag(np.conj(psi_mid_full[idx_r]) * dpsi_mid[idx_r]))
            flux_l += (-j_l) * dt  # Outward at left boundary points in -x direction
            flux_r += (+j_r) * dt  # Outward at right boundary points in +x direction

            psi = psi_next
            p_tot, p_phys, p_lay = _prob_parts(psi)
            if bc.is_homogeneous and p_tot > p0 + cfg.max_norm_growth_tolerance:
                stable = False

            if (step % cfg.save_every == 0) or (step == n_steps):
                times.append(step * dt)
                states.append(psi.copy())
                rem_probs.append(p_tot)
                phys_probs.append(p_phys)
                lay_probs.append(p_lay)
                abs_probs.append(cum_absorbed)
                bal_errs.append(abs(p_tot + cum_absorbed - p0))

        bal_arr = np.asarray(bal_errs, dtype=np.float64)
        return OpenBoundaryTDSEResult(
            grid=nu,
            domain=dom,
            boundary=bc,
            absorber_type=sys_fdm.absorber_type or "NONE",
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.complex128),
            remaining_probability=np.asarray(rem_probs, dtype=np.float64),
            physical_probability=np.asarray(phys_probs, dtype=np.float64),
            absorbing_layer_probability=np.asarray(lay_probs, dtype=np.float64),
            absorbed_probability=np.asarray(abs_probs, dtype=np.float64),
            probability_balance_error=bal_arr,
            net_outward_flux_left=float(flux_l),
            net_outward_flux_right=float(flux_r),
            max_balance_error=float(np.max(bal_arr)),
            final_remaining_probability=float(rem_probs[-1]),
            final_physical_probability=float(phys_probs[-1]),
            final_absorbed_probability=float(abs_probs[-1]),
            is_numerically_stable=stable,
            elapsed_seconds=float(time.perf_counter() - t0)
        )
