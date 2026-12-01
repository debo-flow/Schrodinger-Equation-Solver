"""
Absorbing Boundary Engine: Complex Absorbing Potentials (CAP) and Schrödinger-Specific
Perfectly Matched Layer (PML) Foundation.

Mathematical distinction (NEVER interchangeable):
  1. COMPLEX ABSORBING POTENTIAL (CAP):
     Adds a purely imaginary dissipative potential inside the absorbing layer:
         V_eff(x) = V(x) - i * W(x),    W(x) >= 0.
     Under i*hbar * d(psi)/dt = (T + V - i*W) psi:
         d/dt ||psi||^2 = -(2 / hbar) * integral W(x) |psi(x, t)|^2 dx <= 0.
     CAP is strictly zero in the physical region [phys_min, phys_max]. Trade-off:
     too weak -> wavepacket passes through and reflects off outer wall; too steep/strong
     -> wavepacket reflects directly off the CAP turn-on edge.

  2. SCHRÖDINGER PERFECTLY MATCHED LAYER (PML — Complex Coordinate Stretching):
     Modifies the kinetic differential operator itself via complex coordinate stretching
     inside the PML layer (Zheng 2007; Nissen & Kreiss 2011):
         d/dx  -->  (1 / s(x)) * d/dx,     s(x) = 1 + exp(i * theta) * sigma(x),
         T_PML = -(hbar^2 / 2m) * (1 / s(x)) * d/dx ( (1 / s(x)) * d/dx )
     with sigma(x) >= 0 (sigma = 0 in physical interior) and stretching angle
     theta in (0, pi/2) (default theta = pi/4).
     For an outgoing plane wave exp(i k x), complex stretching yields exp(i k z(x))
     with Im(z(x)) = sin(theta) * integral sigma dx > 0, damping ALL positive k > 0
     exponentially without a sharp impedance jump at the continuous PDE level.
     In discrete form, PML is classified as a validated 1D foundation (experimental
     for extreme non-uniform or ultra-low-energy regimes where discrete dispersion
     introduces residual reflections).
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Dict, Literal, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import (
    BoundaryConditionError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.logging_config import emit_numerical_warning
from .types import BoundarySide, OpenQuantumDomain


class CAPProfileType(Enum):
    POLYNOMIAL = "polynomial"
    EXPONENTIAL = "exponential"
    SMOOTH_RAMP = "smooth_ramp"
    CUSTOM = "custom"


@dataclass(frozen=True)
class CAPProfile:
    """
    Normalized dimensionless absorber shape f(s) in [0, 1] for s in [0, 1],
    where s = 0 at the physical-to-absorbing interface and s = 1 at the outer boundary.
    Guarantees f(0) = 0 and smooth entry (f'(0) = 0 for power >= 2, exponential, smooth_ramp).
    """
    profile_type: CAPProfileType = CAPProfileType.POLYNOMIAL
    power: float = 2.0
    steepness: float = 3.0
    custom_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None

    def __post_init__(self) -> None:
        if self.profile_type == CAPProfileType.POLYNOMIAL:
            if not math.isfinite(self.power) or self.power < 1.0:
                raise InvalidPhysicalParameterError(f"CAP polynomial power must be >= 1.0. Received: {self.power}.")
        elif self.profile_type == CAPProfileType.EXPONENTIAL:
            if not math.isfinite(self.steepness) or self.steepness <= 0.0:
                raise InvalidPhysicalParameterError(f"CAP exponential steepness must be > 0. Received: {self.steepness}.")
        elif self.profile_type == CAPProfileType.CUSTOM:
            if not callable(self.custom_fn):
                raise InvalidPhysicalParameterError("CAPProfileType.CUSTOM requires a callable `custom_fn(s)`.")

    def evaluate_normalized(self, s: np.ndarray) -> np.ndarray:
        """Evaluates f(s) >= 0 on normalized absorber depth s in [0, 1] (0 outside absorber)."""
        s_arr = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
        if self.profile_type == CAPProfileType.POLYNOMIAL:
            out = np.power(s_arr, self.power)
        elif self.profile_type == CAPProfileType.EXPONENTIAL:
            # Smooth C^1 entry at s=0: (exp(gamma * s^2) - 1) / (exp(gamma) - 1)
            denom = math.expm1(self.steepness)
            out = np.expm1(self.steepness * (s_arr ** 2)) / denom
        elif self.profile_type == CAPProfileType.SMOOTH_RAMP:
            # C^2 quintic smoothstep: 10 s^3 - 15 s^4 + 6 s^5 (f(0)=f'(0)=f''(0)=0)
            s3 = s_arr ** 3
            out = s3 * (10.0 - 15.0 * s_arr + 6.0 * (s_arr ** 2))
        else:
            out = np.asarray(self.custom_fn(s_arr), dtype=np.float64)  # type: ignore[misc]
            if out.shape != s_arr.shape or not np.all(np.isfinite(out)):
                raise InvalidPotentialError("Custom CAP profile returned invalid shape or non-finite values.")
            if np.any(out < -1e-14):
                raise InvalidPotentialError("Custom CAP profile must be non-negative (W(x) >= 0).")
            out = np.maximum(out, 0.0)
        return np.where(s_arr <= 0.0, 0.0, out)


class ComplexAbsorbingPotential:
    """
    Complex Absorbing Potential: V_eff(x) = V(x) - i * W(x) with W(x) >= 0.

    Strictly zero inside the physical region [domain.physical_x_min, domain.physical_x_max]
    so the interior physics is never silently modified.
    """

    def __init__(
        self,
        domain: OpenQuantumDomain,
        strength: float = 2.0,
        profile: Optional[CAPProfile] = None,
        sides: BoundarySide = BoundarySide.BOTH,
        right_strength: Optional[float] = None
    ):
        if not math.isfinite(strength) or strength < 0.0:
            raise InvalidPhysicalParameterError(f"CAP strength must be finite and >= 0. Received: {strength}.")
        r_str = strength if right_strength is None else float(right_strength)
        if not math.isfinite(r_str) or r_str < 0.0:
            raise InvalidPhysicalParameterError(f"CAP right_strength must be finite and >= 0. Received: {r_str}.")

        if sides in (BoundarySide.LEFT, BoundarySide.BOTH) and domain.left_absorber_width <= 0.0:
            raise BoundaryConditionError(
                "CAP enabled on LEFT boundary, but OpenQuantumDomain.left_absorber_width == 0."
            )
        if sides in (BoundarySide.RIGHT, BoundarySide.BOTH) and domain.right_absorber_width <= 0.0:
            raise BoundaryConditionError(
                "CAP enabled on RIGHT boundary, but OpenQuantumDomain.right_absorber_width == 0."
            )

        self.domain = domain
        self.left_strength = float(strength) if sides in (BoundarySide.LEFT, BoundarySide.BOTH) else 0.0
        self.right_strength = float(r_str) if sides in (BoundarySide.RIGHT, BoundarySide.BOTH) else 0.0
        self.sides = sides
        self.profile = profile if profile is not None else CAPProfile()

        if max(self.left_strength, self.right_strength) > 1e4:
            emit_numerical_warning(
                "Very large CAP strength (> 1e4) can cause abrupt impedance reflection at the absorber entrance."
            )

    def evaluate_W(self, x: np.ndarray) -> np.ndarray:
        """Evaluates the real non-negative absorption profile W(x) >= 0."""
        x_arr = np.asarray(x, dtype=np.float64)
        w_vals = np.zeros_like(x_arr, dtype=np.float64)

        if self.left_strength > 0.0 and self.domain.left_absorber_width > 0.0:
            mask_l = x_arr < self.domain.physical_x_min
            if np.any(mask_l):
                s_l = (self.domain.physical_x_min - x_arr[mask_l]) / self.domain.left_absorber_width
                w_vals[mask_l] = self.left_strength * self.profile.evaluate_normalized(s_l)

        if self.right_strength > 0.0 and self.domain.right_absorber_width > 0.0:
            mask_r = x_arr > self.domain.physical_x_max
            if np.any(mask_r):
                s_r = (x_arr[mask_r] - self.domain.physical_x_max) / self.domain.right_absorber_width
                w_vals[mask_r] = self.right_strength * self.profile.evaluate_normalized(s_r)

        return w_vals

    def evaluate_complex_shift(self, x: np.ndarray) -> np.ndarray:
        """Returns -i * W(x) matching standard Schrödinger damping under exp(-i H t / hbar)."""
        return -1j * self.evaluate_W(x)

    def apply_to_potential(self, v_physical: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Returns V_eff(x) = V(x) - i * W(x)."""
        return np.asarray(v_physical, dtype=np.complex128) + self.evaluate_complex_shift(x)

    def to_metadata(self) -> Dict[str, object]:
        return {
            "absorber_type": "CAP",
            "sign_convention": "V_eff(x) = V(x) - i * W(x), W(x) >= 0 (damping under exp(-i H t / hbar))",
            "profile": self.profile.profile_type.value,
            "left_strength": self.left_strength,
            "right_strength": self.right_strength,
            "left_width": self.domain.left_absorber_width,
            "right_width": self.domain.right_absorber_width,
            "physical_domain": (self.domain.physical_x_min, self.domain.physical_x_max)
        }


@dataclass(frozen=True)
class PMLConfig:
    """
    Configuration for 1D Schrödinger Perfectly Matched Layer via complex coordinate stretching:
        s(x) = 1 + exp(i * angle) * sigma(x),    sigma(x) = sigma_max * f_profile(depth / width).
    Default angle = pi / 4 provides strong damping for all outgoing k > 0 with unconditional
    Crank-Nicolson stability.
    """
    sigma_max: float = 3.0
    stretching_angle: float = math.pi / 4.0
    profile: CAPProfile = CAPProfile(profile_type=CAPProfileType.POLYNOMIAL, power=2.0)
    sides: BoundarySide = BoundarySide.BOTH

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma_max) or self.sigma_max < 0.0:
            raise InvalidPhysicalParameterError(f"PML sigma_max must be >= 0. Received: {self.sigma_max}.")
        if not (0.0 < self.stretching_angle < 0.5 * math.pi):
            raise InvalidPhysicalParameterError(
                f"PML stretching_angle must lie strictly in (0, pi/2) for Schrödinger damping stability. "
                f"Received: {self.stretching_angle}."
            )


class PMLBoundary:
    """
    Schrödinger-specific 1D Perfectly Matched Layer foundation using complex coordinate stretching:
        T_PML = -(hbar^2 / 2m) * (1 / s(x)) * d/dx ( (1 / s(x)) * d/dx ),
        s(x) = 1 + exp(i * theta) * sigma(x).

    Strictly distinct from a CAP: leaves V(x) unmodified and stretches the spatial derivative
    metric inside the PML layer (s(x) == 1 identically in the physical interior).
    """

    def __init__(self, domain: OpenQuantumDomain, config: Optional[PMLConfig] = None):
        self.domain = domain
        self.config = config if config is not None else PMLConfig()
        if self.config.sides in (BoundarySide.LEFT, BoundarySide.BOTH) and domain.left_absorber_width <= 0.0:
            raise BoundaryConditionError("PML enabled on LEFT boundary, but left_absorber_width == 0.")
        if self.config.sides in (BoundarySide.RIGHT, BoundarySide.BOTH) and domain.right_absorber_width <= 0.0:
            raise BoundaryConditionError("PML enabled on RIGHT boundary, but right_absorber_width == 0.")

    def evaluate_sigma(self, x: np.ndarray) -> np.ndarray:
        """Evaluates the real non-negative stretching profile sigma(x) >= 0 (0 in physical interior)."""
        x_arr = np.asarray(x, dtype=np.float64)
        sig = np.zeros_like(x_arr, dtype=np.float64)
        sides = self.config.sides

        if sides in (BoundarySide.LEFT, BoundarySide.BOTH) and self.domain.left_absorber_width > 0.0:
            mask_l = x_arr < self.domain.physical_x_min
            if np.any(mask_l):
                s_l = (self.domain.physical_x_min - x_arr[mask_l]) / self.domain.left_absorber_width
                sig[mask_l] = self.config.sigma_max * self.config.profile.evaluate_normalized(s_l)

        if sides in (BoundarySide.RIGHT, BoundarySide.BOTH) and self.domain.right_absorber_width > 0.0:
            mask_r = x_arr > self.domain.physical_x_max
            if np.any(mask_r):
                s_r = (x_arr[mask_r] - self.domain.physical_x_max) / self.domain.right_absorber_width
                sig[mask_r] = self.config.sigma_max * self.config.profile.evaluate_normalized(s_r)

        return sig

    def evaluate_stretch(self, x: np.ndarray) -> np.ndarray:
        """Evaluates complex coordinate stretch factor s(x) = 1 + exp(i * theta) * sigma(x)."""
        sig = self.evaluate_sigma(x)
        rot = complex(math.cos(self.config.stretching_angle), math.sin(self.config.stretching_angle))
        return 1.0 + rot * sig

    def to_metadata(self) -> Dict[str, object]:
        return {
            "absorber_type": "PML_COMPLEX_COORDINATE_STRETCHING",
            "status": "validated_1d_foundation",
            "formulation": "T_PML = -(hbar^2 / 2m) * (1/s) d/dx((1/s) d/dx), s(x) = 1 + exp(i*theta)*sigma(x)",
            "sigma_max": self.config.sigma_max,
            "stretching_angle_rad": self.config.stretching_angle,
            "profile": self.config.profile.profile_type.value,
            "physical_domain": (self.domain.physical_x_min, self.domain.physical_x_max)
        }


AbsorberLike = Optional[Union[ComplexAbsorbingPotential, PMLBoundary]]


class AbsorbingBoundaryEngine:
    """Factory utilities for creating validated OpenQuantumDomains, CAPs, and PML boundaries."""

    @staticmethod
    def create_cap(
        physical_x_min: float,
        physical_x_max: float,
        absorber_width: float,
        strength: float = 2.5,
        profile_type: CAPProfileType = CAPProfileType.POLYNOMIAL,
        power: float = 2.0,
        steepness: float = 3.0,
        sides: BoundarySide = BoundarySide.BOTH,
        custom_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    ) -> ComplexAbsorbingPotential:
        w_l = absorber_width if sides in (BoundarySide.LEFT, BoundarySide.BOTH) else 0.0
        w_r = absorber_width if sides in (BoundarySide.RIGHT, BoundarySide.BOTH) else 0.0
        dom = OpenQuantumDomain(physical_x_min, physical_x_max, left_absorber_width=w_l, right_absorber_width=w_r)
        prof = CAPProfile(profile_type=profile_type, power=power, steepness=steepness, custom_fn=custom_fn)
        return ComplexAbsorbingPotential(dom, strength=strength, profile=prof, sides=sides)

    @staticmethod
    def create_pml(
        physical_x_min: float,
        physical_x_max: float,
        absorber_width: float,
        sigma_max: float = 3.0,
        stretching_angle: float = math.pi / 4.0,
        power: float = 2.0,
        sides: BoundarySide = BoundarySide.BOTH
    ) -> PMLBoundary:
        w_l = absorber_width if sides in (BoundarySide.LEFT, BoundarySide.BOTH) else 0.0
        w_r = absorber_width if sides in (BoundarySide.RIGHT, BoundarySide.BOTH) else 0.0
        dom = OpenQuantumDomain(physical_x_min, physical_x_max, left_absorber_width=w_l, right_absorber_width=w_r)
        cfg = PMLConfig(
            sigma_max=sigma_max,
            stretching_angle=stretching_angle,
            profile=CAPProfile(CAPProfileType.POLYNOMIAL, power=power),
            sides=sides
        )
        return PMLBoundary(dom, config=cfg)
