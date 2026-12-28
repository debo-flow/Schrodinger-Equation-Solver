"""
Radial Central-Potential Library with Singularity & Asymptotic Metadata (Milestone 30).

Supports:
  A. FreeRadialPotential            : V(r) = 0
  B. SphericalInfiniteWell          : V(r) = 0 for r < a, infinity for r >= a (outer Dirichlet at r = a)
  C. SphericalFiniteWell            : V(r) = -V0 for r <= a, 0 for r > a
  D. HarmonicOscillator3DRadial     : V(r) = 0.5 * m * omega^2 * r^2
  E. CoulombRadialPotential         : V(r) = -Z * k_e / r  (exact physical 1/r singularity, no silent cutoff!)
  F. YukawaRadialPotential          : V(r) = -g * exp(-mu * r) / r
  G. SphericalBarrierPotential      : V(r) = V0 for r_inner <= r <= r_outer, 0 elsewhere
  H. RadialDoubleWellPotential      : V(r) = a * (r - r0)^4 - b * (r - r0)^2 + shift
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError, InvalidPotentialError


# CODATA 2018 exact/recommended SI physical constants
E_CHARGE_SI: float = 1.602176634e-19         # C
EPSILON_0_SI: float = 8.8541878128e-12       # F / m
COULOMB_KE_E2_SI: float = (E_CHARGE_SI ** 2) / (4.0 * math.pi * EPSILON_0_SI)  # J * m
ELECTRON_MASS_SI: float = 9.1093837015e-31   # kg
PROTON_MASS_SI: float = 1.67262192369e-27    # kg
HARTREE_TO_EV: float = 27.211386245988       # eV / Ha
JOULE_TO_EV: float = 1.0 / E_CHARGE_SI


@dataclass(frozen=True)
class RadialPotentialMetadata:
    """Physical and mathematical metadata describing a central potential V(r)."""
    name: str
    has_origin_singularity: bool
    singularity_order: float             # e.g., 1.0 for 1/r Coulomb, 0.0 for regular potentials
    discontinuity_radii: Tuple[float, ...]
    asymptotic_behavior: str
    unit_system: Literal["dimensionless", "si"]
    supports_bound_states: bool


class RadialPotential(ABC):
    """Abstract base class for spherically symmetric central potentials V(r), r >= 0."""

    def __init__(self, unit_system: Literal["dimensionless", "si"] = "dimensionless"):
        if unit_system not in ("dimensionless", "si"):
            raise InvalidPhysicalParameterError("unit_system must be 'dimensionless' or 'si'.")
        self.unit_system = unit_system

    @property
    @abstractmethod
    def metadata(self) -> RadialPotentialMetadata:
        """Singularity, discontinuity, unit, and asymptotic metadata."""

    @abstractmethod
    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        """Internal vectorized evaluation on validated 1D/ND float64 array r >= 0."""

    def evaluate(self, r: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Scalar or vectorized evaluation with strict r >= 0 and singularity validation."""
        is_scalar = np.ndim(r) == 0
        r_arr = np.atleast_1d(np.asarray(r, dtype=np.float64))
        if not np.all(np.isfinite(r_arr)):
            raise InvalidGridError("Radial evaluation coordinates contain NaN or Inf.")
        if np.any(r_arr < 0.0):
            raise InvalidGridError(f"RadialPotential requires r >= 0 (min r = {float(np.min(r_arr)):.3e}).")
        if self.metadata.has_origin_singularity and np.any(r_arr <= 0.0):
            raise InvalidPotentialError(
                f"Potential '{self.metadata.name}' has a physical singularity at r = 0. "
                "Evaluate strictly at interior points r > 0 (never silently replaced with an arbitrary constant)."
            )
        vals = np.asarray(self._evaluate_array(r_arr), dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise InvalidPotentialError(f"Potential '{self.metadata.name}' produced non-finite values.")
        return float(vals[0]) if is_scalar else vals.reshape(np.asarray(r).shape)

    def __call__(self, r: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.evaluate(r)


class FreeRadialPotential(RadialPotential):
    """Free radial particle: V(r) = 0."""

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="FreeRadialPotential",
            has_origin_singularity=False,
            singularity_order=0.0,
            discontinuity_radii=(),
            asymptotic_behavior="V(r) = 0 everywhere",
            unit_system=self.unit_system,
            supports_bound_states=False
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        return np.zeros_like(r, dtype=np.float64)


class SphericalInfiniteWell(RadialPotential):
    """
    Spherical infinite potential well of radius a:
        V(r) = 0 for 0 <= r < a,  V(r) = infinity for r >= a (enforced via u(a) = 0).
    """

    def __init__(self, radius: float = 1.0, unit_system: Literal["dimensionless", "si"] = "dimensionless"):
        super().__init__(unit_system=unit_system)
        if not math.isfinite(radius) or radius <= 0.0:
            raise InvalidPhysicalParameterError(f"SphericalInfiniteWell radius must be > 0. Received: {radius}.")
        self.radius = float(radius)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="SphericalInfiniteWell",
            has_origin_singularity=False,
            singularity_order=0.0,
            discontinuity_radii=(self.radius,),
            asymptotic_behavior=f"Hard wall V = +inf at r = {self.radius} (enforced via Dirichlet u(a)=0)",
            unit_system=self.unit_system,
            supports_bound_states=True
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        if np.any(r > self.radius + 1e-12):
            raise InvalidGridError(
                f"SphericalInfiniteWell domain must lie within [0, {self.radius}] (max r = {float(np.max(r)):.4f})."
            )
        return np.zeros_like(r, dtype=np.float64)


class SphericalFiniteWell(RadialPotential):
    """Spherical finite potential well: V(r) = -depth for r <= radius, 0 for r > radius."""

    def __init__(
        self,
        depth: float = 12.0,
        radius: float = 2.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        if not math.isfinite(depth) or depth <= 0.0:
            raise InvalidPhysicalParameterError(f"depth must be > 0. Received: {depth}.")
        if not math.isfinite(radius) or radius <= 0.0:
            raise InvalidPhysicalParameterError(f"radius must be > 0. Received: {radius}.")
        self.depth = float(depth)
        self.radius = float(radius)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="SphericalFiniteWell",
            has_origin_singularity=False,
            singularity_order=0.0,
            discontinuity_radii=(self.radius,),
            asymptotic_behavior="V(r) -> 0 as r -> inf",
            unit_system=self.unit_system,
            supports_bound_states=True
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        return np.where(r <= self.radius, -self.depth, 0.0)


class HarmonicOscillator3DRadial(RadialPotential):
    """Isotropic 3D harmonic oscillator central potential: V(r) = 0.5 * m * omega^2 * r^2."""

    def __init__(
        self,
        mass: float = 1.0,
        omega: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"mass must be > 0. Received: {mass}.")
        if not math.isfinite(omega) or omega <= 0.0:
            raise InvalidPhysicalParameterError(f"omega must be > 0. Received: {omega}.")
        self.mass = float(mass)
        self.omega = float(omega)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="HarmonicOscillator3DRadial",
            has_origin_singularity=False,
            singularity_order=0.0,
            discontinuity_radii=(),
            asymptotic_behavior="V(r) ~ +r^2 -> +inf (confining)",
            unit_system=self.unit_system,
            supports_bound_states=True
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        return 0.5 * self.mass * (self.omega ** 2) * (r ** 2)


class CoulombRadialPotential(RadialPotential):
    """
    Attractive central Coulomb potential for hydrogen-like atoms:
        - Dimensionless (atomic units, e = 4*pi*eps0 = 1):  V(r) = -Z / r
        - SI units:                                          V(r) = -Z * e^2 / (4 * pi * eps0 * r)

    Preserves the exact physical 1/r singularity (never silently softened).
    """

    def __init__(
        self,
        nuclear_charge: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        coupling_override: Optional[float] = None
    ):
        super().__init__(unit_system=unit_system)
        if not math.isfinite(nuclear_charge) or nuclear_charge <= 0.0:
            raise InvalidPhysicalParameterError(f"nuclear_charge Z must be > 0. Received: {nuclear_charge}.")
        self.nuclear_charge = float(nuclear_charge)
        if coupling_override is not None:
            if not math.isfinite(coupling_override) or coupling_override <= 0.0:
                raise InvalidPhysicalParameterError("coupling_override must be > 0.")
            self.coupling = float(coupling_override)
        else:
            self.coupling = self.nuclear_charge * (COULOMB_KE_E2_SI if unit_system == "si" else 1.0)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="CoulombRadialPotential",
            has_origin_singularity=True,
            singularity_order=1.0,
            discontinuity_radii=(),
            asymptotic_behavior="V(r) ~ -Z / r -> 0^- as r -> inf (long-range Coulomb tail)",
            unit_system=self.unit_system,
            supports_bound_states=True
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        return -self.coupling / r


class YukawaRadialPotential(RadialPotential):
    """Screened Yukawa central potential: V(r) = -strength * exp(-screening * r) / r."""

    def __init__(
        self,
        strength: float = 2.0,
        screening: float = 0.5,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        if not math.isfinite(strength) or strength <= 0.0:
            raise InvalidPhysicalParameterError(f"Yukawa strength must be > 0. Received: {strength}.")
        if not math.isfinite(screening) or screening < 0.0:
            raise InvalidPhysicalParameterError(f"Yukawa screening parameter must be >= 0. Received: {screening}.")
        self.strength = float(strength)
        self.screening = float(screening)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="YukawaRadialPotential",
            has_origin_singularity=True,
            singularity_order=1.0,
            discontinuity_radii=(),
            asymptotic_behavior="V(r) ~ -g exp(-mu r) / r -> 0 exponentially as r -> inf",
            unit_system=self.unit_system,
            supports_bound_states=True
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        return -self.strength * np.exp(-self.screening * r) / r


class SphericalBarrierPotential(RadialPotential):
    """Spherical shell barrier: V(r) = height for r_inner <= r <= r_outer, 0 elsewhere."""

    def __init__(
        self,
        height: float = 5.0,
        r_inner: float = 1.5,
        r_outer: float = 2.5,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        if not math.isfinite(height):
            raise InvalidPhysicalParameterError("height must be finite.")
        if r_inner < 0.0 or r_outer <= r_inner:
            raise InvalidPhysicalParameterError(f"Invalid spherical shell bounds [{r_inner}, {r_outer}].")
        self.height = float(height)
        self.r_inner = float(r_inner)
        self.r_outer = float(r_outer)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="SphericalBarrierPotential",
            has_origin_singularity=False,
            singularity_order=0.0,
            discontinuity_radii=(self.r_inner, self.r_outer),
            asymptotic_behavior="V(r) = 0 for r > r_outer",
            unit_system=self.unit_system,
            supports_bound_states=False
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        return np.where((r >= self.r_inner) & (r <= self.r_outer), self.height, 0.0)


class RadialDoubleWellPotential(RadialPotential):
    """
    Smooth confining radial double-well potential centered at r_center > 0:
        V(r) = a * (r - r_center)^4 - b * (r - r_center)^2 + offset.
    Well-defined and finite at r = 0.
    """

    def __init__(
        self,
        a: float = 0.5,
        b: float = 2.0,
        r_center: float = 2.5,
        offset: float = 0.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        super().__init__(unit_system=unit_system)
        if a <= 0.0 or b <= 0.0 or r_center <= 0.0:
            raise InvalidPhysicalParameterError("a, b, and r_center must be > 0 for RadialDoubleWellPotential.")
        self.a = float(a)
        self.b = float(b)
        self.r_center = float(r_center)
        self.offset = float(offset)

    @property
    def metadata(self) -> RadialPotentialMetadata:
        return RadialPotentialMetadata(
            name="RadialDoubleWellPotential",
            has_origin_singularity=False,
            singularity_order=0.0,
            discontinuity_radii=(),
            asymptotic_behavior="V(r) ~ a r^4 -> +inf (confining)",
            unit_system=self.unit_system,
            supports_bound_states=True
        )

    def _evaluate_array(self, r: np.ndarray) -> np.ndarray:
        dr = r - self.r_center
        return self.a * (dr ** 4) - self.b * (dr ** 2) + self.offset


class RadialPotentialLibrary:
    """Registry factory for standard central potentials."""

    @staticmethod
    def create(name: str, **kwargs) -> RadialPotential:
        key = name.strip().lower()
        mapping = {
            "free": FreeRadialPotential,
            "spherical_infinite_well": SphericalInfiniteWell,
            "spherical_finite_well": SphericalFiniteWell,
            "harmonic_oscillator_3d": HarmonicOscillator3DRadial,
            "coulomb": CoulombRadialPotential,
            "hydrogen": CoulombRadialPotential,
            "yukawa": YukawaRadialPotential,
            "spherical_barrier": SphericalBarrierPotential,
            "radial_double_well": RadialDoubleWellPotential
        }
        if key not in mapping:
            raise InvalidPotentialError(f"Unknown radial potential '{name}'. Available: {sorted(mapping.keys())}.")
        return mapping[key](**kwargs)


SphericalFiniteWellPotential = SphericalFiniteWell
SphericalInfiniteWellPotential = SphericalInfiniteWell
