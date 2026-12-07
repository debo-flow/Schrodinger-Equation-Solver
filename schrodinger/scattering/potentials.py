"""
Central Scattering Potential Engine extending Milestone 30's `RadialPotential` (Milestone 35).

Short-Range vs. Long-Range Classification:
  - Short-range (faster than 1/r^2 as r -> inf; valid for free-wave asymptotic matching):
      * FreeScatteringPotential               : V(r) = 0
      * SphericalWellScatteringPotential      : V(r) = -V_0 for r < R, 0 for r >= R (compact support)
      * SphericalBarrierPotential             : V(r) = +V_0 for r < R, 0 for r >= R (compact support)
      * GaussianScatteringPotential           : V(r) = V_0 * exp(-(r / a)^2)
      * YukawaScatteringPotential             : V(r) = g * exp(-mu * r) / r
      * ScreenedCoulombScatteringPotential    : V(r) = (Z_1 Z_2 * k_e) * exp(-r / lambda_D) / r
      * RegularizedCoulombPotential           : Screened & softly regularized near r = 0 (explicitly labeled)
      * CallableScatteringPotential           : User-defined central V(r) with explicit range metadata
  - Long-range (1/r asymptotic tail; INVALID for ordinary short-range free-wave matching):
      * Milestone 30's `CoulombRadialPotential` — must use `CoulombScatteringEngine` in `coulomb.py`.
"""

import math
from typing import Callable, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, InvalidPotentialError
from schrodinger.radial.potentials import (
    CoulombRadialPotential,
    RadialPotential,
    SphericalFiniteWellPotential,
    YukawaRadialPotential
)


ArrayOrScalar = Union[float, np.ndarray]


class ScatteringPotential(RadialPotential):
    """
    Extension of Milestone 30's `RadialPotential` carrying explicit scattering-range
    classification, discontinuity radii (for accurate radial integration), and
    recommended asymptotic matching radius.
    """

    @property
    def is_short_range(self) -> bool:
        """True iff V(r) decays faster than 1/r^2 as r -> inf so free Bessel matching is valid."""
        return True

    @property
    def interaction_range(self) -> float:
        """Characteristic interaction radius R_eff (length units)."""
        return 1.0

    @property
    def recommended_matching_radius(self) -> float:
        """Default radius R_match where |V(R_match)| is negligible compared to scattering energy."""
        return max(5.0 * self.interaction_range, 1.0)

    @property
    def discontinuity_radii(self) -> Tuple[float, ...]:
        """Radii r > 0 where V(r) has step discontinuities (empty for smooth potentials)."""
        return ()

    @property
    def is_absorptive(self) -> bool:
        """False for real Hermitian elastic scattering potentials; True for complex optical potentials."""
        return False

    def validate_asymptotic_decay(self, r_match: float, scattering_energy: float, tol: float = 1e-4) -> Tuple[bool, float]:
        """Checks whether |V(r_match)| / E <= tol at the matching boundary."""
        v_end = abs(float(np.real(self.evaluate(float(r_match)))))
        ratio = v_end / max(abs(float(scattering_energy)), 1e-30)
        return ratio <= tol, ratio


class FreeScatteringPotential(ScatteringPotential):
    """Zero potential V(r) = 0 (exact analytical benchmark: delta_l = 0, f = 0, sigma = 0)."""

    @property
    def name(self) -> str:
        return "FreeParticleScattering"

    @property
    def interaction_range(self) -> float:
        return 1.0

    @property
    def recommended_matching_radius(self) -> float:
        return 5.0

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        r_arr, is_scalar = self._validate_r(r)
        out = np.zeros_like(r_arr, dtype=np.float64)
        return float(out[0]) if is_scalar else out


class SphericalWellScatteringPotential(ScatteringPotential):
    """
    Attractive finite spherical square well (exact analytical phase-shift benchmark):
        V(r) = -depth   for r < radius,
        V(r) =  0       for r >= radius.
    Delegates evaluation to Milestone 30's `SphericalFiniteWellPotential`.
    """

    def __init__(self, depth: float = 4.0, radius: float = 1.5):
        if not math.isfinite(depth) or depth < 0.0:
            raise InvalidPotentialError(f"Spherical well depth must be finite and >= 0. Got: {depth}.")
        if not math.isfinite(radius) or radius <= 0.0:
            raise InvalidPotentialError(f"Spherical well radius must be finite and > 0. Got: {radius}.")
        self.depth = float(depth)
        self.radius = float(radius)
        self._inner = SphericalFiniteWellPotential(depth=self.depth, radius=self.radius)

    @property
    def name(self) -> str:
        return f"SphericalWell(V0={self.depth:g}, R={self.radius:g})"

    @property
    def interaction_range(self) -> float:
        return self.radius

    @property
    def recommended_matching_radius(self) -> float:
        return self.radius

    @property
    def discontinuity_radii(self) -> Tuple[float, ...]:
        return (self.radius,)

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        return self._inner.evaluate(r)


class SphericalBarrierPotential(ScatteringPotential):
    """
    Repulsive finite spherical potential barrier (exact analytical phase-shift benchmark):
        V(r) = +height  for r < radius,
        V(r) =  0       for r >= radius.
    """

    def __init__(self, height: float = 4.0, radius: float = 1.5):
        if not math.isfinite(height) or height < 0.0:
            raise InvalidPotentialError(f"Spherical barrier height must be finite and >= 0. Got: {height}.")
        if not math.isfinite(radius) or radius <= 0.0:
            raise InvalidPotentialError(f"Spherical barrier radius must be finite and > 0. Got: {radius}.")
        self.height = float(height)
        self.radius = float(radius)

    @property
    def name(self) -> str:
        return f"SphericalBarrier(V0={self.height:g}, R={self.radius:g})"

    @property
    def interaction_range(self) -> float:
        return self.radius

    @property
    def recommended_matching_radius(self) -> float:
        return self.radius

    @property
    def discontinuity_radii(self) -> Tuple[float, ...]:
        return (self.radius,)

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        r_arr, is_scalar = self._validate_r(r)
        out = np.where(r_arr < self.radius, self.height, 0.0)
        return float(out[0]) if is_scalar else out


class GaussianScatteringPotential(ScatteringPotential):
    """
    Smooth short-range Gaussian central potential:
        V(r) = strength * exp(-(r / width)^2)
    (strength < 0 attractive, strength > 0 repulsive; convenience `depth` parameter sets strength = -depth).
    """

    def __init__(
        self,
        strength: Optional[float] = None,
        width: float = 1.0,
        depth: Optional[float] = None
    ):
        if strength is not None and depth is not None:
            raise InvalidPotentialError("Specify either 'strength' or 'depth', not both.")
        if depth is not None:
            s_val = -abs(float(depth))
        elif strength is not None:
            s_val = float(strength)
        else:
            s_val = -5.0
        if not math.isfinite(s_val):
            raise InvalidPotentialError(f"Gaussian potential strength must be finite. Got: {s_val}.")
        if not math.isfinite(width) or width <= 0.0:
            raise InvalidPotentialError(f"Gaussian potential width must be finite and > 0. Got: {width}.")
        self.strength = s_val
        self.width = float(width)

    @property
    def name(self) -> str:
        return f"GaussianPotential(V0={self.strength:g}, a={self.width:g})"

    @property
    def interaction_range(self) -> float:
        return self.width

    @property
    def recommended_matching_radius(self) -> float:
        return 5.5 * self.width

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        r_arr, is_scalar = self._validate_r(r)
        out = self.strength * np.exp(-((r_arr / self.width) ** 2))
        return float(out[0]) if is_scalar else out


class YukawaScatteringPotential(ScatteringPotential):
    """
    Short-range Yukawa potential V(r) = coupling * exp(-screening * r) / r
    (coupling < 0 attractive, coupling > 0 repulsive).
    Preserves the physical r = 0 singularity (requires r > 0).
    """

    def __init__(self, coupling: float = -2.0, screening: float = 0.5):
        if not math.isfinite(coupling):
            raise InvalidPotentialError(f"Yukawa coupling must be finite. Got: {coupling}.")
        if not math.isfinite(screening) or screening <= 0.0:
            raise InvalidPotentialError(
                f"Short-range Yukawa screening parameter must be strictly > 0 "
                f"(for screening == 0, use CoulombScatteringEngine). Got: {screening}."
            )
        self.coupling = float(coupling)
        self.screening = float(screening)
        self._inner = YukawaRadialPotential(strength=-self.coupling, screening=self.screening)

    @property
    def name(self) -> str:
        return f"YukawaPotential(g={self.coupling:g}, mu={self.screening:g})"

    @property
    def is_singular_at_origin(self) -> bool:
        return True

    @property
    def interaction_range(self) -> float:
        return 1.0 / self.screening

    @property
    def recommended_matching_radius(self) -> float:
        return 14.0 / self.screening

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        return self._inner.evaluate(r)


class ScreenedCoulombScatteringPotential(YukawaScatteringPotential):
    """
    Debye-Hückel / Thomas-Fermi screened Coulomb potential:
        V(r) = Z_1 * Z_2 * k_e * exp(-r / screening_length) / r.
    Short-range for any finite screening_length > 0; converges toward Rutherford
    scattering at nonzero angles as screening_length -> inf.
    """

    def __init__(
        self,
        z1: float = 1.0,
        z2: float = 1.0,
        screening_length: float = 5.0,
        unit_system: str = "atomic"
    ):
        if not math.isfinite(screening_length) or screening_length <= 0.0:
            raise InvalidPotentialError(
                f"screening_length must be finite and > 0 for ScreenedCoulombScatteringPotential. Got: {screening_length}."
            )
        if unit_system == "si":
            from schrodinger.hydrogen.foundation import COULOMB_KE_E2_SI
            k_e = COULOMB_KE_E2_SI
        elif unit_system == "atomic":
            k_e = 1.0
        else:
            raise InvalidPhysicalParameterError(f"unit_system must be 'atomic' or 'si'. Got: '{unit_system}'.")
        self.z1 = float(z1)
        self.z2 = float(z2)
        self.screening_length = float(screening_length)
        self.unit_system = unit_system
        super().__init__(coupling=self.z1 * self.z2 * k_e, screening=1.0 / self.screening_length)

    @property
    def name(self) -> str:
        return f"ScreenedCoulomb(Z1Z2={self.z1 * self.z2:g}, lambda={self.screening_length:g})"


class RegularizedCoulombPotential(ScatteringPotential):
    """
    Explicitly regularized & exponentially screened Coulomb-like potential:
        V(r) = coupling * exp(-r / screening_length) / sqrt(r^2 + core_radius^2).

    Physical justification: models finite nuclear charge distribution of radius
    `core_radius` combined with plasma/electronic screening `screening_length`.
    Never presented as an exact unscreened point-Coulomb potential.
    """

    def __init__(self, coupling: float = 1.0, core_radius: float = 0.05, screening_length: float = 5.0):
        if not math.isfinite(coupling):
            raise InvalidPotentialError("coupling must be finite.")
        if not math.isfinite(core_radius) or core_radius <= 0.0:
            raise InvalidPotentialError("core_radius must be finite and > 0.")
        if not math.isfinite(screening_length) or screening_length <= 0.0:
            raise InvalidPotentialError("screening_length must be finite and > 0.")
        self.coupling = float(coupling)
        self.core_radius = float(core_radius)
        self.screening_length = float(screening_length)

    @property
    def name(self) -> str:
        return f"RegularizedCoulomb(g={self.coupling:g}, r0={self.core_radius:g}, lam={self.screening_length:g})"

    @property
    def interaction_range(self) -> float:
        return self.screening_length

    @property
    def recommended_matching_radius(self) -> float:
        return 14.0 * self.screening_length

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        r_arr, is_scalar = self._validate_r(r)
        out = self.coupling * np.exp(-r_arr / self.screening_length) / np.sqrt(r_arr * r_arr + self.core_radius ** 2)
        return float(out[0]) if is_scalar else out


class CallableScatteringPotential(ScatteringPotential):
    """User-defined central scattering potential V(r) with explicit range and continuity metadata."""

    def __init__(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        interaction_range: float,
        matching_radius: Optional[float] = None,
        is_short_range: bool = True,
        singular_at_origin: bool = False,
        discontinuity_radii: Tuple[float, ...] = (),
        label: str = "UserCentralPotential"
    ):
        if not callable(func):
            raise InvalidPotentialError("func must be callable V(r).")
        if not math.isfinite(interaction_range) or interaction_range <= 0.0:
            raise InvalidPotentialError("interaction_range must be finite and > 0.")
        self._func = func
        self._range = float(interaction_range)
        self._r_match = float(matching_radius) if matching_radius is not None else (6.0 * self._range)
        self._short_range = bool(is_short_range)
        self._singular = bool(singular_at_origin)
        self._discs = tuple(sorted(float(x) for x in discontinuity_radii if float(x) > 0.0))
        self._label = str(label)

    @property
    def name(self) -> str:
        return self._label

    @property
    def is_short_range(self) -> bool:
        return self._short_range

    @property
    def is_singular_at_origin(self) -> bool:
        return self._singular

    @property
    def interaction_range(self) -> float:
        return self._range

    @property
    def recommended_matching_radius(self) -> float:
        return self._r_match

    @property
    def discontinuity_radii(self) -> Tuple[float, ...]:
        return self._discs

    def evaluate(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        r_arr, is_scalar = self._validate_r(r, allow_zero=not self._singular)
        vals = np.asarray(self._func(r_arr), dtype=np.float64)
        if vals.shape != r_arr.shape or not np.all(np.isfinite(vals)):
            raise InvalidPotentialError(f"User potential '{self._label}' returned non-finite values or wrong shape.")
        return float(vals[0]) if is_scalar else vals


def wrap_radial_potential_for_scattering(potential: RadialPotential) -> ScatteringPotential:
    """
    Adapts an existing Milestone 30 `RadialPotential` into a `ScatteringPotential`.
    Explicitly rejects unscreened `CoulombRadialPotential` so short-range matching
    is never blindly applied to a long-range 1/r tail.
    """
    if isinstance(potential, ScatteringPotential):
        return potential
    if isinstance(potential, CoulombRadialPotential):
        raise InvalidPotentialError(
            "Unscreened CoulombRadialPotential is long-range (1/r) and cannot be solved with "
            "short-range free-wave phase-shift matching. Use `CoulombScatteringEngine` or "
            "`ScreenedCoulombScatteringPotential` instead."
        )
    if isinstance(potential, SphericalFiniteWellPotential):
        return SphericalWellScatteringPotential(depth=potential.depth, radius=potential.radius)
    if isinstance(potential, YukawaRadialPotential):
        return YukawaScatteringPotential(coupling=-potential.strength, screening=potential.screening)
    raise InvalidPotentialError(
        f"Cannot infer scattering range automatically for RadialPotential '{potential.name}'. "
        "Wrap it explicitly with `CallableScatteringPotential(potential.evaluate, interaction_range=...)`."
    )
