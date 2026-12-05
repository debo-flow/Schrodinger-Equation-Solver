"""
Extensible External Magnetic Field Framework (Milestone 32).

Represents time-independent uniform magnetic fields B = (B_x, B_y, B_z) with
strict input validation, magnitude/direction/orientation utilities, and an
abstract `MagneticFieldModel` interface ready for future spatially varying
B(r) and time-dependent B(r, t) extensions.
"""

from abc import ABC, abstractmethod
import math
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError


class MagneticFieldModel(ABC):
    """Extensible base class for magnetic field configurations B(r, t)."""

    @property
    @abstractmethod
    def is_uniform(self) -> bool:
        """True if B is independent of spatial position r."""

    @property
    @abstractmethod
    def is_time_independent(self) -> bool:
        """True if B is independent of time t."""

    @abstractmethod
    def evaluate(
        self,
        position: Optional[Sequence[float]] = None,
        time: float = 0.0
    ) -> np.ndarray:
        """Returns 3-component real magnetic field vector (B_x, B_y, B_z)."""


class ExternalMagneticField(MagneticFieldModel):
    """
    Validated uniform, time-independent 3D external magnetic field B = (B_x, B_y, B_z).
    Default unit is Tesla [T] in SI mode.
    """

    def __init__(
        self,
        vector: Sequence[float] = (0.0, 0.0, 0.0),
        unit_label: str = "T"
    ):
        arr = np.asarray(vector, dtype=np.float64)
        if arr.ndim != 1 or arr.shape != (3,):
            raise InvalidPhysicalParameterError(
                f"External magnetic field B must be a 3-element vector (B_x, B_y, B_z). Got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise InvalidPhysicalParameterError(
                f"External magnetic field components must be finite real numbers. Received: {vector}."
            )
        vec = arr.copy()
        vec.setflags(write=False)
        self._vector = vec
        self._unit_label = str(unit_label)

    @property
    def vector(self) -> np.ndarray:
        """Read-only 3-element float64 array (B_x, B_y, B_z)."""
        return self._vector

    @property
    def bx(self) -> float:
        return float(self._vector[0])

    @property
    def by(self) -> float:
        return float(self._vector[1])

    @property
    def bz(self) -> float:
        return float(self._vector[2])

    @property
    def components(self) -> Tuple[float, float, float]:
        return (self.bx, self.by, self.bz)

    @property
    def magnitude(self) -> float:
        """Field strength |B| = sqrt(B_x^2 + B_y^2 + B_z^2)."""
        return float(np.linalg.norm(self._vector))

    @property
    def is_zero(self) -> bool:
        return self.magnitude <= 1e-30

    @property
    def unit_label(self) -> str:
        return self._unit_label

    @property
    def is_uniform(self) -> bool:
        return True

    @property
    def is_time_independent(self) -> bool:
        return True

    @property
    def direction(self) -> np.ndarray:
        """Unit vector n_B = B / |B|. Raises InvalidPhysicalParameterError when |B| == 0."""
        mag = self.magnitude
        if mag <= 1e-30:
            raise InvalidPhysicalParameterError("Zero magnetic field B = (0, 0, 0) has no well-defined unit direction.")
        return self._vector / mag

    @property
    def spherical_orientation(self) -> Tuple[float, float]:
        """Returns (theta, phi) in radians where theta in [0, pi], phi in [0, 2*pi)."""
        n = self.direction
        theta = math.acos(max(-1.0, min(1.0, float(n[2]))))
        phi = math.atan2(float(n[1]), float(n[0])) % (2.0 * math.pi)
        return (theta, phi)

    def is_along_z(self, tol: float = 1e-12) -> bool:
        """Returns True if B_x == 0 and B_y == 0 (within tolerance relative to |B|)."""
        scale = max(self.magnitude, 1.0)
        return (abs(self.bx) <= tol * scale) and (abs(self.by) <= tol * scale)

    def evaluate(
        self,
        position: Optional[Sequence[float]] = None,
        time: float = 0.0
    ) -> np.ndarray:
        """Evaluates uniform field B (validates optional position/time arguments for future extensibility)."""
        if position is not None:
            pos = np.asarray(position, dtype=np.float64)
            if pos.shape != (3,) or not np.all(np.isfinite(pos)):
                raise InvalidPhysicalParameterError("position must be a finite 3-element vector (x, y, z).")
        if not math.isfinite(float(time)):
            raise InvalidPhysicalParameterError("time must be finite.")
        return self._vector.copy()

    def scaled(self, factor: float) -> "ExternalMagneticField":
        """Returns a new field scaled by a finite real factor."""
        f = float(factor)
        if not math.isfinite(f):
            raise InvalidPhysicalParameterError(f"Field scale factor must be finite. Got: {factor}.")
        return ExternalMagneticField(f * self._vector, unit_label=self._unit_label)

    def with_magnitude(self, new_magnitude: float) -> "ExternalMagneticField":
        """Returns a new field along the same direction with magnitude `new_magnitude`."""
        m = float(new_magnitude)
        if not math.isfinite(m):
            raise InvalidPhysicalParameterError("new_magnitude must be finite.")
        if abs(m) <= 1e-30:
            return ExternalMagneticField((0.0, 0.0, 0.0), unit_label=self._unit_label)
        return ExternalMagneticField(m * self.direction, unit_label=self._unit_label)

    @classmethod
    def zero(cls, unit_label: str = "T") -> "ExternalMagneticField":
        return cls((0.0, 0.0, 0.0), unit_label=unit_label)

    @classmethod
    def along_z(cls, bz: float, unit_label: str = "T") -> "ExternalMagneticField":
        return cls((0.0, 0.0, float(bz)), unit_label=unit_label)

    @classmethod
    def from_magnitude_and_direction(
        cls,
        magnitude: float,
        direction: Sequence[float],
        unit_label: str = "T"
    ) -> "ExternalMagneticField":
        mag = float(magnitude)
        if not math.isfinite(mag):
            raise InvalidPhysicalParameterError(f"Field magnitude must be finite. Got: {magnitude}.")
        d_arr = np.asarray(direction, dtype=np.float64)
        if d_arr.shape != (3,) or not np.all(np.isfinite(d_arr)):
            raise InvalidPhysicalParameterError("direction must be a finite 3-element vector.")
        nrm = float(np.linalg.norm(d_arr))
        if nrm <= 1e-30:
            if abs(mag) <= 1e-30:
                return cls.zero(unit_label=unit_label)
            raise InvalidPhysicalParameterError("Non-zero magnetic field requires a non-zero direction vector.")
        return cls(mag * (d_arr / nrm), unit_label=unit_label)

    @classmethod
    def from_spherical(
        cls,
        magnitude: float,
        theta: float,
        phi: float = 0.0,
        unit_label: str = "T"
    ) -> "ExternalMagneticField":
        """Constructs B = B * (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))."""
        if not (math.isfinite(magnitude) and math.isfinite(theta) and math.isfinite(phi)):
            raise InvalidPhysicalParameterError("magnitude, theta, and phi must be finite.")
        if theta < -1e-12 or theta > math.pi + 1e-12:
            raise InvalidPhysicalParameterError(f"Polar angle theta must lie in [0, pi]. Got: {theta}.")
        t_c = max(0.0, min(math.pi, float(theta)))
        return cls(
            (
                float(magnitude) * math.sin(t_c) * math.cos(phi),
                float(magnitude) * math.sin(t_c) * math.sin(phi),
                float(magnitude) * math.cos(t_c)
            ),
            unit_label=unit_label
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "B_x": self.bx,
            "B_y": self.by,
            "B_z": self.bz,
            "magnitude": self.magnitude,
            "unit": self._unit_label,
            "is_uniform": self.is_uniform,
            "is_time_independent": self.is_time_independent
        }


# Explicit semantic alias matching milestone requirements
UniformMagneticField = ExternalMagneticField
