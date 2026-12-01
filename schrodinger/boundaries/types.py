"""
Unified Boundary Condition Architecture & Validation Engine (Milestone 29).

Outward normal derivative sign conventions on a 1D interval [x_min, x_max]:
  - Left boundary (x = x_min):   outward normal n = -1  ==>  d(psi)/dn = -d(psi)/dx
  - Right boundary (x = x_max):  outward normal n = +1  ==>  d(psi)/dn = +d(psi)/dx

Unified Robin form:
    alpha * psi + beta * (d(psi)/dn) = g
  - Dirichlet limit: beta = 0, alpha != 0  ==>  psi = g / alpha
  - Neumann limit:   alpha = 0, beta != 0  ==>  d(psi)/dn = g / beta
  - At left boundary:   alpha_L * psi(x_min) - beta_L * psi'(x_min) = g_L
  - At right boundary:  alpha_R * psi(x_max) + beta_R * psi'(x_max) = g_R
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, Literal, Optional, Tuple, Union
import numpy as np

from schrodinger.adaptive.grid import NonUniformGrid
from schrodinger.exceptions import (
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError
)
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.numerical.grid import BoundaryCondition as LegacyBoundaryCondition, SpatialGrid
from schrodinger.spectral.grid import FourierGrid


ScalarBoundaryValue = Union[float, complex]


class BoundarySide(Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


class BoundaryKind(Enum):
    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    ROBIN = "robin"
    PERIODIC = "periodic"
    MIXED = "mixed"


def _validate_complex_finite(val: ScalarBoundaryValue, name: str) -> complex:
    c = complex(val)
    if not (math.isfinite(c.real) and math.isfinite(c.imag)):
        raise InvalidPhysicalParameterError(f"Boundary parameter '{name}' must be finite. Received: {val}.")
    return c


class BoundaryConditionSpec(ABC):
    """Abstract base specification for a 1D endpoint boundary condition."""

    @property
    @abstractmethod
    def kind(self) -> BoundaryKind:
        """Boundary condition classification."""

    @property
    @abstractmethod
    def is_homogeneous(self) -> bool:
        """True if boundary RHS g == 0 (required for linear homogeneous eigenvalue problems)."""

    @property
    @abstractmethod
    def is_complex(self) -> bool:
        """True if any coefficient or prescribed boundary value has non-zero imaginary part."""

    @abstractmethod
    def to_metadata(self) -> Dict[str, Any]:
        """Serializable metadata describing parameters and mathematical assumptions."""


@dataclass(frozen=True)
class DirichletBoundary(BoundaryConditionSpec):
    """Essential fixed-value boundary condition: psi(x_b) = value."""
    value: ScalarBoundaryValue = 0.0
    label: str = "dirichlet"

    def __post_init__(self) -> None:
        _validate_complex_finite(self.value, "DirichletBoundary.value")

    @property
    def kind(self) -> BoundaryKind:
        return BoundaryKind.DIRICHLET

    @property
    def is_homogeneous(self) -> bool:
        return abs(complex(self.value)) <= 1e-15

    @property
    def is_complex(self) -> bool:
        return abs(complex(self.value).imag) > 1e-15

    def to_metadata(self) -> Dict[str, Any]:
        c = complex(self.value)
        return {
            "kind": self.kind.value,
            "value": str(c) if self.is_complex else float(c.real),
            "homogeneous": self.is_homogeneous,
            "label": self.label
        }


@dataclass(frozen=True)
class NeumannBoundary(BoundaryConditionSpec):
    """
    Natural outward-normal flux boundary condition: d(psi)/dn = flux.
      - Left boundary:  -psi'(x_min) = flux
      - Right boundary: +psi'(x_max) = flux
    """
    flux: ScalarBoundaryValue = 0.0
    label: str = "neumann"

    def __post_init__(self) -> None:
        _validate_complex_finite(self.flux, "NeumannBoundary.flux")

    @property
    def kind(self) -> BoundaryKind:
        return BoundaryKind.NEUMANN

    @property
    def is_homogeneous(self) -> bool:
        return abs(complex(self.flux)) <= 1e-15

    @property
    def is_complex(self) -> bool:
        return abs(complex(self.flux).imag) > 1e-15

    def to_metadata(self) -> Dict[str, Any]:
        c = complex(self.flux)
        return {
            "kind": self.kind.value,
            "outward_normal_derivative": str(c) if self.is_complex else float(c.real),
            "homogeneous": self.is_homogeneous,
            "label": self.label
        }


@dataclass(frozen=True)
class RobinBoundary(BoundaryConditionSpec):
    """
    Mixed Robin boundary condition:
        alpha * psi + beta * (d(psi)/dn) = g
    where d(psi)/dn = -psi'(x_min) at the left boundary and +psi'(x_max) at the right boundary.

    Limiting cases:
      - beta == 0, alpha != 0 reduces identically to Dirichlet psi = g / alpha.
      - alpha == 0, beta != 0 reduces identically to Neumann d(psi)/dn = g / beta.
    """
    alpha: ScalarBoundaryValue = 1.0
    beta: ScalarBoundaryValue = 1.0
    g: ScalarBoundaryValue = 0.0
    label: str = "robin"

    def __post_init__(self) -> None:
        a = _validate_complex_finite(self.alpha, "RobinBoundary.alpha")
        b = _validate_complex_finite(self.beta, "RobinBoundary.beta")
        _validate_complex_finite(self.g, "RobinBoundary.g")
        if abs(a) <= 1e-15 and abs(b) <= 1e-15:
            raise BoundaryConditionError(
                "Invalid RobinBoundary: alpha and beta cannot both be zero."
            )

    @property
    def kind(self) -> BoundaryKind:
        return BoundaryKind.ROBIN

    @property
    def is_dirichlet_limit(self) -> bool:
        return abs(complex(self.beta)) <= 1e-15

    @property
    def is_neumann_limit(self) -> bool:
        return abs(complex(self.alpha)) <= 1e-15

    @property
    def is_homogeneous(self) -> bool:
        return abs(complex(self.g)) <= 1e-15

    @property
    def is_complex(self) -> bool:
        return any(abs(complex(v).imag) > 1e-15 for v in (self.alpha, self.beta, self.g))

    @property
    def ratio_alpha_over_beta(self) -> complex:
        if self.is_dirichlet_limit:
            raise BoundaryConditionError("alpha / beta is undefined in the Dirichlet limit (beta == 0).")
        return complex(self.alpha) / complex(self.beta)

    @property
    def ratio_g_over_beta(self) -> complex:
        if self.is_dirichlet_limit:
            raise BoundaryConditionError("g / beta is undefined in the Dirichlet limit (beta == 0).")
        return complex(self.g) / complex(self.beta)

    def as_equivalent_dirichlet(self) -> DirichletBoundary:
        if not self.is_dirichlet_limit:
            raise BoundaryConditionError("RobinBoundary is not in the Dirichlet limit (beta != 0).")
        val = complex(self.g) / complex(self.alpha)
        return DirichletBoundary(value=val.real if abs(val.imag) <= 1e-15 else val, label=f"{self.label}_dirichlet_limit")

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "alpha": str(complex(self.alpha)) if self.is_complex else float(complex(self.alpha).real),
            "beta": str(complex(self.beta)) if self.is_complex else float(complex(self.beta).real),
            "g": str(complex(self.g)) if self.is_complex else float(complex(self.g).real),
            "homogeneous": self.is_homogeneous,
            "dirichlet_limit": self.is_dirichlet_limit,
            "neumann_limit": self.is_neumann_limit,
            "label": self.label
        }


@dataclass(frozen=True)
class PeriodicBoundary(BoundaryConditionSpec):
    """
    Periodic boundary condition coupling both endpoints:
        psi(x_min) = exp(-i * bloch_phase) * psi(x_max),   psi'(x_min) = exp(-i * bloch_phase) * psi'(x_max)
    Default bloch_phase = 0 enforces standard periodicity psi(a) = psi(b), psi'(a) = psi'(b).

    Physical note: A periodic finite domain models a ring/crystal unit cell (Bloch state),
    NOT an infinite open domain; wavepackets leaving x_max wrap around into x_min.
    """
    bloch_phase: float = 0.0
    label: str = "periodic"

    def __post_init__(self) -> None:
        if not math.isfinite(self.bloch_phase):
            raise InvalidPhysicalParameterError("PeriodicBoundary.bloch_phase must be finite.")

    @property
    def kind(self) -> BoundaryKind:
        return BoundaryKind.PERIODIC

    @property
    def is_homogeneous(self) -> bool:
        return True

    @property
    def is_complex(self) -> bool:
        return abs(math.sin(self.bloch_phase)) > 1e-15

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "bloch_phase": float(self.bloch_phase),
            "homogeneous": True,
            "label": self.label,
            "note": "Couples endpoints on a periodic ring; does not model an open infinite domain."
        }


@dataclass(frozen=True)
class MixedBoundary:
    """
    Complete left/right 1D boundary specification pairing arbitrary compatible
    endpoint conditions (e.g., Dirichlet on left + Robin on right, or Periodic across both).
    """
    left: BoundaryConditionSpec
    right: BoundaryConditionSpec
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        left_per = isinstance(self.left, PeriodicBoundary)
        right_per = isinstance(self.right, PeriodicBoundary)
        if left_per != right_per:
            raise BoundaryConditionError(
                "PeriodicBoundary must be assigned to both left and right boundaries simultaneously; "
                "cannot mix Periodic with Dirichlet, Neumann, or Robin on the opposite endpoint."
            )
        if left_per and right_per:
            if not math.isclose(self.left.bloch_phase, self.right.bloch_phase, abs_tol=1e-14):  # type: ignore[attr-defined]
                raise BoundaryConditionError("Left and right PeriodicBoundary bloch_phase values must match.")

    @property
    def is_periodic(self) -> bool:
        return isinstance(self.left, PeriodicBoundary) and isinstance(self.right, PeriodicBoundary)

    @property
    def is_homogeneous(self) -> bool:
        return self.left.is_homogeneous and self.right.is_homogeneous

    @property
    def is_complex(self) -> bool:
        return self.left.is_complex or self.right.is_complex

    @property
    def is_hermitian_compatible(self) -> bool:
        """True if homogeneous real Dirichlet/Neumann/Robin or standard periodic (bloch_phase=0)."""
        if not self.is_homogeneous:
            return False
        if self.is_periodic:
            return not self.is_complex
        return not self.is_complex

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "left": self.left.to_metadata(),
            "right": self.right.to_metadata(),
            "is_periodic": self.is_periodic,
            "is_homogeneous": self.is_homogeneous,
            "is_complex": self.is_complex,
            "extra": dict(self.metadata)
        }


@dataclass(frozen=True)
class OpenQuantumDomain:
    """
    Explicit separation between the physical region of interest [phys_min, phys_max]
    and optional left/right absorbing layers [x_min, phys_min] and [phys_max, x_max].
    Prevents absorbers from silently contaminating the physical interior.
    """
    physical_x_min: float
    physical_x_max: float
    left_absorber_width: float = 0.0
    right_absorber_width: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.physical_x_min) and math.isfinite(self.physical_x_max)):
            raise InvalidGridError("Physical domain bounds must be finite.")
        if self.physical_x_max <= self.physical_x_min:
            raise InvalidGridError(
                f"physical_x_max ({self.physical_x_max}) must exceed physical_x_min ({self.physical_x_min})."
            )
        if not math.isfinite(self.left_absorber_width) or self.left_absorber_width < 0.0:
            raise InvalidGridError(f"left_absorber_width must be >= 0. Received: {self.left_absorber_width}.")
        if not math.isfinite(self.right_absorber_width) or self.right_absorber_width < 0.0:
            raise InvalidGridError(f"right_absorber_width must be >= 0. Received: {self.right_absorber_width}.")

    @property
    def total_x_min(self) -> float:
        return float(self.physical_x_min - self.left_absorber_width)

    @property
    def total_x_max(self) -> float:
        return float(self.physical_x_max + self.right_absorber_width)

    @property
    def physical_length(self) -> float:
        return float(self.physical_x_max - self.physical_x_min)

    @property
    def total_length(self) -> float:
        return float(self.total_x_max - self.total_x_min)

    def physical_mask(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return (arr >= self.physical_x_min - 1e-12) & (arr <= self.physical_x_max + 1e-12)

    def absorbing_mask(self, x: np.ndarray) -> np.ndarray:
        return ~self.physical_mask(x)

    def left_absorbing_mask(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return arr < self.physical_x_min - 1e-12

    def right_absorbing_mask(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return arr > self.physical_x_max + 1e-12


@dataclass(frozen=True)
class BoundaryValidationReport:
    """Validation audit for boundary-solver-grid compatibility."""
    valid: bool
    solver_type: str
    reason: str
    warnings: Tuple[str, ...] = ()


class BoundaryValidationEngine:
    """Validates boundary condition compatibility across FDM, FEM, Spectral, and TDSE solvers."""

    @staticmethod
    def validate(
        boundary: MixedBoundary,
        solver_type: Literal["fdm", "fem", "spectral", "tdse"],
        grid: Union[SpatialGrid, NonUniformGrid, FEMMesh1D, FourierGrid],
        is_eigenvalue_problem: bool = True
    ) -> BoundaryValidationReport:
        warns = []

        if solver_type == "spectral":
            if not boundary.is_periodic:
                return BoundaryValidationReport(
                    valid=False,
                    solver_type="spectral",
                    reason=(
                        f"Fourier spectral methods strictly require PeriodicBoundary on both endpoints "
                        f"(received left={boundary.left.kind.value}, right={boundary.right.kind.value}). "
                        "Do not silently apply Dirichlet, Neumann, or Robin conditions to a periodic Fourier grid."
                    )
                )
            if isinstance(grid, NonUniformGrid) and not grid.is_uniform:
                return BoundaryValidationReport(
                    valid=False,
                    solver_type="spectral",
                    reason="Fourier spectral solver requires a uniform periodic grid."
                )
            if boundary.left.is_complex:
                return BoundaryValidationReport(
                    valid=False,
                    solver_type="spectral",
                    reason="Non-zero Bloch phase is not supported by standard periodic FourierGrid FFTs."
                )
            return BoundaryValidationReport(valid=True, solver_type="spectral", reason="Periodic spectral configuration valid.")

        if is_eigenvalue_problem and not boundary.is_homogeneous:
            return BoundaryValidationReport(
                valid=False,
                solver_type=solver_type,
                reason=(
                    "Non-homogeneous boundary conditions (g != 0 or Dirichlet value != 0) define an affine "
                    "boundary-value problem (H c - E S c = f), not a linear eigenvalue problem (H c = E S c). "
                    "Use solve_boundary_value_problem(...) or homogeneous BCs for eigenproblems."
                )
            )

        if boundary.is_periodic and boundary.left.is_complex:
            warns.append("Non-zero Bloch phase introduces complex Hermitian off-diagonal endpoint coupling.")

        if isinstance(grid, FourierGrid) and not boundary.is_periodic:
            return BoundaryValidationReport(
                valid=False,
                solver_type=solver_type,
                reason="FourierGrid is strictly periodic and incompatible with non-periodic boundary conditions."
            )

        return BoundaryValidationReport(
            valid=True,
            solver_type=solver_type,
            reason="Boundary configuration compatible.",
            warnings=tuple(warns)
        )


class BoundaryConditionManager:
    """Convenience factory bridging legacy `BoundaryCondition` enums and Milestone 29 `MixedBoundary` specs."""

    @staticmethod
    def dirichlet(left_value: ScalarBoundaryValue = 0.0, right_value: ScalarBoundaryValue = 0.0) -> MixedBoundary:
        return MixedBoundary(DirichletBoundary(left_value), DirichletBoundary(right_value))

    @staticmethod
    def neumann(left_flux: ScalarBoundaryValue = 0.0, right_flux: ScalarBoundaryValue = 0.0) -> MixedBoundary:
        return MixedBoundary(NeumannBoundary(left_flux), NeumannBoundary(right_flux))

    @staticmethod
    def robin(
        alpha_left: ScalarBoundaryValue = 1.0,
        beta_left: ScalarBoundaryValue = 1.0,
        g_left: ScalarBoundaryValue = 0.0,
        alpha_right: Optional[ScalarBoundaryValue] = None,
        beta_right: Optional[ScalarBoundaryValue] = None,
        g_right: Optional[ScalarBoundaryValue] = None
    ) -> MixedBoundary:
        a_r = alpha_left if alpha_right is None else alpha_right
        b_r = beta_left if beta_right is None else beta_right
        g_r = g_left if g_right is None else g_right
        return MixedBoundary(
            RobinBoundary(alpha=alpha_left, beta=beta_left, g=g_left),
            RobinBoundary(alpha=a_r, beta=b_r, g=g_r)
        )

    @staticmethod
    def periodic(bloch_phase: float = 0.0) -> MixedBoundary:
        p = PeriodicBoundary(bloch_phase=bloch_phase)
        return MixedBoundary(p, p)

    @staticmethod
    def mixed(left: BoundaryConditionSpec, right: BoundaryConditionSpec) -> MixedBoundary:
        return MixedBoundary(left=left, right=right)

    @staticmethod
    def from_legacy(bc: LegacyBoundaryCondition) -> MixedBoundary:
        if bc == LegacyBoundaryCondition.DIRICHLET:
            return BoundaryConditionManager.dirichlet(0.0, 0.0)
        if bc == LegacyBoundaryCondition.NEUMANN:
            return BoundaryConditionManager.neumann(0.0, 0.0)
        if bc == LegacyBoundaryCondition.PERIODIC:
            return BoundaryConditionManager.periodic(0.0)
        raise BoundaryConditionError(f"Unsupported legacy BoundaryCondition: {bc}.")
