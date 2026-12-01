"""
Reduced Radial Hamiltonian H_l, Radial Wavefunction Reconstruction (u(r), R(r), P(r)),
and Full 3D Separated Wavefunction Reconstruction Psi_{nlm}(r, theta, phi) = R_{nl}(r) Y_l^m(theta, phi).

Mathematical identities:
  - Reduced radial wavefunction:   u(r) = r * R(r)
  - Regular origin condition:      u(0) = 0  (asymptotically u(r) ~ C * r^{l+1})
  - Physical radial wavefunction:
      R(r) = u(r) / r    for r > 0
      R(0) = u'(0)       for l == 0  (L'Hopital limit — never divides by zero!)
      R(0) = 0           for l >= 1  (since u(r) ~ r^{l+1} => u(r)/r ~ r^l -> 0)
  - Radial probability distribution:
      P(r) = r^2 |R(r)|^2 = |u(r)|^2,   integral_0^inf P(r) dr = 1
  - Full 3D probability density:
      |Psi_{nlm}(r, theta, phi)|^2 = |R_{nl}(r)|^2 * |Y_l^m(theta, phi)|^2,
      integral |Psi_{nlm}|^2 r^2 sin(theta) dr dtheta dphi = 1.
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.boundaries.types import (
    BoundaryConditionManager,
    BoundaryConditionSpec,
    DirichletBoundary,
    MixedBoundary,
    PeriodicBoundary
)
from schrodinger.boundaries.solvers import FDMBoundaryIntegrator, FEMBoundaryIntegrator
from schrodinger.exceptions import (
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError
)
from schrodinger.fem.basis import LagrangeBasis, get_lagrange_basis
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.fem.quadrature import FEMQuadratureEngine
from schrodinger.spectral.grid import resolve_hbar
from .coordinates import SphericalCoordinateSystem, SphericalGrid, SphericalIntegrationEngine
from .grid import RadialGrid
from .angular import AngularMomentumState, CentrifugalPotential, SphericalHarmonicEngine
from .potentials import RadialPotential


RadialPotentialLike = Union[RadialPotential, Callable[[np.ndarray], np.ndarray]]


def evaluate_radial_potential(potential: RadialPotentialLike, r: np.ndarray) -> np.ndarray:
    """Evaluates a RadialPotential or callable strictly at r (vectorized)."""
    r_arr = np.asarray(r, dtype=np.float64)
    if isinstance(potential, RadialPotential):
        return np.asarray(potential.evaluate(r_arr), dtype=np.float64)
    if callable(potential):
        vals = np.asarray(potential(r_arr), dtype=np.float64)
        return np.broadcast_to(vals, r_arr.shape).copy()
    raise InvalidPhysicalParameterError(f"Unsupported radial potential type: {type(potential)}.")


@dataclass(frozen=True)
class RadialBoundaryConfig:
    """
    Radial boundary configuration enforcing physical regularity u(0) = 0 at the origin
    and allowing configurable outer boundary conditions at r = r_max (default u(r_max) = 0).
    Integrates directly with Milestone 29 `MixedBoundary`.
    """
    outer: BoundaryConditionSpec = DirichletBoundary(0.0)

    def __post_init__(self) -> None:
        if isinstance(self.outer, PeriodicBoundary):
            raise BoundaryConditionError(
                "PeriodicBoundary is invalid at the outer radial boundary r = r_max."
            )

    def to_mixed_boundary(self) -> MixedBoundary:
        """Always enforces essential regularity u(r_min) = 0 at origin + configured outer BC."""
        return BoundaryConditionManager.mixed(DirichletBoundary(0.0), self.outer)


class RadialHamiltonian:
    """
    Reduced radial Hamiltonian operator:
        H_l = -(hbar^2 / 2m) d^2/dr^2 + hbar^2 l(l+1)/(2m r^2) + V(r)
    supporting both Non-Uniform FDM and P1/P2 FEM sparse discretizations,
    explicit Hermiticity validation, and matrix-free `apply(u)` evaluation.

    Critical: For the reduced radial formulation u(r) = r R(r), NO extra r^2 factor
    appears in the FEM mass/stiffness integrals (integral |u|^2 dr = 1).
    """

    def __init__(
        self,
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l: int = 0,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None,
        discretization: Literal["fdm", "fem"] = "fem",
        fem_order: Literal[1, 2] = 2,
        boundary_config: Optional[RadialBoundaryConfig] = None,
        quadrature_order: Optional[int] = None
    ):
        if discretization not in ("fdm", "fem"):
            raise InvalidPhysicalParameterError(f"discretization must be 'fdm' or 'fem'. Received: '{discretization}'.")
        if fem_order not in (1, 2):
            raise InvalidPhysicalParameterError(f"fem_order must be 1 or 2. Received: {fem_order}.")
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be finite and > 0. Received: {mass}.")

        self.radial_grid = radial_grid
        self.potential = potential
        self.mass = float(mass)
        self.unit_system = unit_system
        self.hbar = resolve_hbar(unit_system=unit_system, hbar=hbar)
        self.angular_state = AngularMomentumState(l=l, m=0, hbar=self.hbar)
        self.l = self.angular_state.l
        self.centrifugal = CentrifugalPotential(l=self.l, mass=self.mass, unit_system=unit_system, hbar=self.hbar)
        self.discretization = discretization
        self.fem_order = fem_order
        self.boundary_config = boundary_config if boundary_config is not None else RadialBoundaryConfig()
        self.mixed_boundary = self.boundary_config.to_mixed_boundary()

        def _v_eff(r_pts: np.ndarray) -> np.ndarray:
            r_arr = np.asarray(r_pts, dtype=np.float64)
            # Only interior points r > 0 contribute to active DOFs and Gauss-Legendre quadrature.
            # Guard node 0 (r = 0) if queried for inactive Dirichlet DOF row assembly.
            out = np.zeros_like(r_arr, dtype=np.float64)
            pos = r_arr > 0.0
            if np.any(pos):
                out[pos] = evaluate_radial_potential(self.potential, r_arr[pos]) + self.centrifugal.evaluate(r_arr[pos])
            return out

        self.effective_potential_fn = _v_eff

        if discretization == "fem":
            self.fem_mesh: Optional[FEMMesh1D] = radial_grid.to_fem_mesh(order=fem_order)
            q_ord = quadrature_order if quadrature_order is not None else max(2 * fem_order + 2, 5)
            self.fem_system = FEMBoundaryIntegrator.assemble(
                mesh=self.fem_mesh,
                potential=_v_eff,
                boundary=self.mixed_boundary,
                mass=self.mass,
                unit_system=self.unit_system,
                hbar=self.hbar,
                quadrature_order=q_ord
            )
            self.fdm_system = None
            self.H_active = self.fem_system.H_free
            self.S_active = self.fem_system.S_free
        else:
            self.fem_mesh = None
            self.fem_system = None
            self.fdm_system = FDMBoundaryIntegrator.assemble(
                grid=radial_grid.to_nonuniform_grid(),
                potential=_v_eff,
                boundary=self.mixed_boundary,
                mass=self.mass,
                unit_system=self.unit_system,
                hbar=self.hbar
            )
            # Symmetrized M^{1/2} H M^{-1/2} representation for Hermiticity check and sparse eigensolver
            w = self.fdm_system.weights_active
            sw = np.sqrt(w)
            isw = 1.0 / sw
            self.H_active = (sparse.diags(sw, 0) @ self.fdm_system.H_active @ sparse.diags(isw, 0)).tocsr()
            self.S_active = sparse.identity(self.H_active.shape[0], format="csr", dtype=np.float64)

    @property
    def num_free_dofs(self) -> int:
        return int(self.H_active.shape[0])

    def hermiticity_error(self) -> float:
        diff = self.H_active - self.H_active.getH()
        max_d = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
        scale = float(np.max(np.abs(self.H_active.data))) if self.H_active.nnz > 0 else 1.0
        return max_d / max(scale, 1.0)

    @property
    def is_hermitian(self) -> bool:
        return self.hermiticity_error() < 1e-11

    def apply(self, u_active: np.ndarray) -> np.ndarray:
        """Matrix-free style sparse action H_active @ u_active without dense allocation."""
        return np.asarray(self.H_active @ u_active)

    def effective_potential_min_estimate(self) -> float:
        """Estimates lower bound on V_eff(r) on strictly positive radial nodes (never evaluates at r=0)."""
        r_pos = self.radial_grid.r[self.radial_grid.positive_r_indices].astype(np.float64)
        vals = self.effective_potential_fn(r_pos)
        return float(np.min(vals))


@dataclass
class RadialWavefunction:
    """
    Reconstructed radial eigenstate storing reduced wavefunction u(r) = r R(r),
    safe origin-aware physical wavefunction R(r), radial probability P(r) = |u(r)|^2,
    node counts, and radial expectation values <r>, <r^2>, <1/r>.
    """
    radial_grid: RadialGrid
    u_values: np.ndarray               # Reduced radial wavefunction u(r) at mesh DOFs (or grid nodes)
    r_coordinates: np.ndarray          # Coordinates matching `u_values`
    l: int
    n_r: int                           # Radial node quantum number (0, 1, 2, ...)
    energy: float
    mass: float = 1.0
    hbar: float = 1.0
    residual: float = 0.0
    discretization: Literal["fdm", "fem"] = "fem"
    fem_mesh: Optional[FEMMesh1D] = None
    mass_matrix_full: Optional[sparse.csr_matrix] = None

    @property
    def principal_quantum_number_hydrogenic(self) -> int:
        """Hydrogen-like principal quantum number n = n_r + l + 1 (applicable to Coulomb systems)."""
        return self.n_r + self.l + 1

    @property
    def u(self) -> np.ndarray:
        """Reduced radial wavefunction u(r) = r R(r)."""
        return self.u_values

    @property
    def radial_probability_density(self) -> np.ndarray:
        """Radial probability distribution P(r) = r^2 |R(r)|^2 = |u(r)|^2."""
        return np.abs(self.u_values) ** 2

    def _estimate_u_prime_at_origin(self) -> complex:
        """
        Computes du/dr|_{r=0^+} accurately without dividing by zero:
          - FEM: exact first-element basis derivative evaluated at xi = -1.
          - FDM: exact 3-point unequal-spacing Lagrange derivative through (0,0), (r_1, u_1), (r_2, u_2).
        """
        if self.fem_mesh is not None:
            basis: LagrangeBasis = get_lagrange_basis(self.fem_mesh.order)
            r0, r1 = self.fem_mesh.element_bounds(0)
            dphi = basis.evaluate_global_derivative(np.array([-1.0]), r0, r1)[0]
            local_c = self.u_values[self.fem_mesh.connectivity.table[0]]
            return complex(np.dot(dphi, local_c))

        r1, r2 = float(self.r_coordinates[1]), float(self.r_coordinates[2])
        u1, u2 = self.u_values[1], self.u_values[2]
        # Exact derivative at r=0 of quadratic passing through (0, 0), (r1, u1), (r2, u2)
        val = (r2 * u1) / (r1 * (r2 - r1)) - (r1 * u2) / (r2 * (r2 - r1))
        return complex(val)

    @property
    def R(self) -> np.ndarray:
        """
        Physical radial wavefunction R(r) = u(r) / r with exact analytical limit at r = 0:
          - l == 0: R(0) = u'(0^+)
          - l >= 1: R(0) = 0
        Never divides by zero.
        """
        r = self.r_coordinates.astype(np.float64)
        is_cplx = np.iscomplexobj(self.u_values)
        out = np.zeros_like(self.u_values, dtype=np.complex128 if is_cplx else np.float64)
        pos = r > 1e-14
        out[pos] = self.u_values[pos] / r[pos]
        if np.any(~pos):
            if self.l == 0:
                r0_val = self._estimate_u_prime_at_origin()
                out[~pos] = r0_val if is_cplx else float(r0_val.real)
            else:
                out[~pos] = 0.0
        return out

    @property
    def norm(self) -> float:
        """Radial L2 norm sqrt(integral |u(r)|^2 dr) == sqrt(integral |R(r)|^2 r^2 dr)."""
        if self.mass_matrix_full is not None:
            c = self.u_values
            return float(math.sqrt(max(0.0, float(np.real(np.vdot(c, self.mass_matrix_full @ c))))))
        return self.radial_grid.norm_u(self.u_values)

    def evaluate_u(self, r_points: np.ndarray) -> np.ndarray:
        """Evaluates continuous u(r) at arbitrary r in [r_min, r_max]."""
        pts = np.asarray(r_points, dtype=np.float64)
        if np.any(pts < self.radial_grid.r_min - 1e-12) or np.any(pts > self.radial_grid.r_max + 1e-12):
            raise InvalidGridError("Evaluation points lie outside radial domain.")
        if self.fem_mesh is not None:
            basis = get_lagrange_basis(self.fem_mesh.order)
            flat = pts.ravel()
            e_idx = self.fem_mesh.locate_elements(flat)
            verts = self.fem_mesh.vertices.astype(np.float64)
            xi = basis.map_to_reference(flat, verts[e_idx], verts[e_idx + 1])
            phi = basis.evaluate(xi)
            local_c = self.u_values[self.fem_mesh.connectivity.table[e_idx]]
            return np.sum(phi * local_c, axis=1).reshape(pts.shape)

        r_c = self.r_coordinates.astype(np.float64)
        if np.iscomplexobj(self.u_values):
            return (np.interp(pts, r_c, self.u_values.real) + 1j * np.interp(pts, r_c, self.u_values.imag)).reshape(pts.shape)
        return np.interp(pts, r_c, self.u_values.astype(np.float64)).reshape(pts.shape)

    def evaluate_R(self, r_points: np.ndarray) -> np.ndarray:
        """Evaluates physical radial wavefunction R(r) = u(r) / r safely including at r = 0."""
        pts = np.asarray(r_points, dtype=np.float64)
        u_vals = self.evaluate_u(pts)
        is_cplx = np.iscomplexobj(u_vals)
        out = np.zeros_like(u_vals, dtype=np.complex128 if is_cplx else np.float64)
        pos = pts > 1e-12
        out[pos] = u_vals[pos] / pts[pos]
        if np.any(~pos):
            if self.l == 0:
                val0 = self._estimate_u_prime_at_origin()
                out[~pos] = val0 if is_cplx else float(val0.real)
            else:
                out[~pos] = 0.0
        return out

    def expectation_r_power(self, power: float) -> float:
        """Computes radial expectation value <r^power> = integral r^power |u(r)|^2 dr."""
        if self.fem_mesh is not None:
            val = FEMQuadratureEngine.integrate_mesh(
                lambda r_q: (r_q ** power) * (np.abs(self.evaluate_u(r_q)) ** 2),
                self.fem_mesh,
                order=6
            )
            return float(np.real(val))

        r = self.r_coordinates.astype(np.float64)
        w = self.radial_grid.dual_weights.astype(np.float64)
        dens = np.abs(self.u_values) ** 2
        if power < 0.0:
            pos = r > 0.0
            return float(np.sum(w[pos] * (r[pos] ** power) * dens[pos]))
        return float(np.sum(w * (r ** power) * dens))

    def expectation_r(self) -> float:
        return self.expectation_r_power(1.0)

    def expectation_r2(self) -> float:
        return self.expectation_r_power(2.0)

    def expectation_inv_r(self) -> float:
        return self.expectation_r_power(-1.0)

    def count_radial_nodes(self) -> int:
        """Counts interior radial sign-change nodes of real u(r) strictly inside (r_min, r_max)."""
        if np.iscomplexobj(self.u_values) and float(np.max(np.abs(self.u_values.imag))) > 1e-8:
            return 0
        vals = np.real(self.u_values)[1:-1]
        peak = float(np.max(np.abs(vals)))
        if peak <= 1e-12:
            return 0
        sig = vals[np.abs(vals) > 1e-5 * peak]
        if sig.size < 2:
            return 0
        return int(np.sum(np.sign(sig[:-1]) * np.sign(sig[1:]) < 0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_r": self.n_r,
            "l": self.l,
            "energy": self.energy,
            "norm": self.norm,
            "residual": self.residual,
            "radial_nodes_counted": self.count_radial_nodes(),
            "expectation_r": self.expectation_r(),
            "expectation_inv_r": self.expectation_inv_r()
        }


@dataclass
class FullWavefunction3D:
    """
    Full 3D separated quantum state Psi_{nlm}(r, theta, phi) = R_{nl}(r) Y_l^m(theta, phi).
    Explicitly separates radial probability P(r) = r^2 |R(r)|^2 from 3D density |Psi(r, theta, phi)|^2.
    """
    radial: RadialWavefunction
    m: int

    def __post_init__(self) -> None:
        AngularMomentumState(l=self.radial.l, m=self.m, hbar=self.radial.hbar)

    @property
    def l(self) -> int:
        return self.radial.l

    @property
    def energy(self) -> float:
        return self.radial.energy

    def evaluate_spherical(
        self,
        r: Union[float, np.ndarray],
        theta: Union[float, np.ndarray],
        phi: Union[float, np.ndarray]
    ) -> np.ndarray:
        """Evaluates complex Psi_{nlm}(r, theta, phi) = R_{nl}(r) * Y_l^m(theta, phi)."""
        rb, tb, pb = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64),
            np.asarray(theta, dtype=np.float64),
            np.asarray(phi, dtype=np.float64)
        )
        r_part = self.radial.evaluate_R(rb)
        y_part = SphericalHarmonicEngine.evaluate(self.l, self.m, tb, pb)
        return np.asarray(r_part * y_part, dtype=np.complex128)

    def evaluate_cartesian(
        self,
        x: Union[float, np.ndarray],
        y: Union[float, np.ndarray],
        z: Union[float, np.ndarray],
        outside_fill: complex = 0.0 + 0.0j
    ) -> np.ndarray:
        """Evaluates Psi_{nlm}(x, y, z) by converting Cartesian coordinates to spherical (r, theta, phi)."""
        sc = SphericalCoordinateSystem.cartesian_to_spherical(x, y, z)
        out = np.full(sc.r.shape, outside_fill, dtype=np.complex128)
        inside = (sc.r >= self.radial.radial_grid.r_min) & (sc.r <= self.radial.radial_grid.r_max)
        if np.any(inside):
            out[inside] = self.evaluate_spherical(sc.r[inside], sc.theta[inside], sc.phi[inside])
        return out

    def probability_density_3d(
        self,
        r: Union[float, np.ndarray],
        theta: Union[float, np.ndarray],
        phi: Union[float, np.ndarray]
    ) -> np.ndarray:
        """Returns 3D probability density |Psi_{nlm}(r, theta, phi)|^2 (NOT radial P(r))."""
        return np.abs(self.evaluate_spherical(r, theta, phi)) ** 2

    def verify_3d_normalization(self, n_theta: int = 24, n_phi: int = 48) -> Tuple[float, float]:
        """
        Verifies integral |Psi_{nlm}|^2 r^2 sin(theta) dr dtheta dphi == 1
        using separable quadrature (avoids unnecessary 3D array allocation).
        Returns (norm_3d, abs_error).
        """
        r_nodes = self.radial.r_coordinates.astype(np.float64)
        sgrid = SphericalGrid(r_nodes, n_theta=max(n_theta, 2 * self.l + 4), n_phi=max(n_phi, 2 * abs(self.m) + 8))
        tt, pp = sgrid.angular_meshgrid()
        y_sq = SphericalHarmonicEngine.angular_probability_density(self.l, self.m, tt, pp)
        ang_int = float(np.real(SphericalIntegrationEngine.integrate_solid_angle(y_sq, sgrid)))
        rad_int = float(self.radial.norm ** 2)
        total = rad_int * ang_int
        return float(math.sqrt(max(0.0, total))), float(abs(total - 1.0))


class FullWavefunctionReconstructor:
    """Combines a `RadialWavefunction` with a valid magnetic quantum number m into `FullWavefunction3D`."""

    @staticmethod
    def reconstruct(radial_wf: RadialWavefunction, m: int = 0) -> FullWavefunction3D:
        return FullWavefunction3D(radial=radial_wf, m=m)
