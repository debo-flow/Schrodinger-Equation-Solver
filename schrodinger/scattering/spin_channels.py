"""
Extensible Foundation for Spin-Dependent & Coupled-Channel Scattering (Milestone 35).

Reuses Milestone 31's `CombinedAngularMomentumSystem` and Milestone 34's
`TotalAngularMomentumCoupling` / `FineStructureQuantumNumbers` to define:
  - Coupled partial-wave channel descriptors |l, s; j, m_j>
  - Matrix-valued radial coupling potentials V_{c, c'}(r)
  - Multi-channel unitary S-matrix container S_{c, c'} (checking S^dagger S = I)

Scope Notice:
  This module provides the validated data structures, angular channel algebra,
  and uncoupled-channel diagonal S-matrix assembly for future spin-orbit and
  tensor-force coupled-channel scattering. Full multi-channel coupled radial
  ODE integration (e.g., Johnson log-derivative matrix propagator) is deferred
  to a subsequent milestone.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.fine_structure.angular import TotalAngularMomentumCoupling
from schrodinger.spin.coupling import ClebschGordanEngine
from schrodinger.spin.states import QuantumNumberLike, format_half_integer, validate_angular_momentum_number


@dataclass(frozen=True)
class SpinChannelSpec:
    """Single angular-momentum scattering channel |l, s; j>."""
    l: int
    s: Fraction
    j: Fraction
    label: str

    @classmethod
    def create(cls, l: int, s: QuantumNumberLike, j: QuantumNumberLike) -> "SpinChannelSpec":
        fl = validate_angular_momentum_number(l, name="l", require_integer=True)
        fs = validate_angular_momentum_number(s, name="s")
        fj = validate_angular_momentum_number(j, name="j")
        if fj not in ClebschGordanEngine.allowed_total_j(fl, fs):
            raise InvalidPhysicalParameterError(
                f"Channel j={format_half_integer(fj)} violates triangle rule for l={fl}, s={fs}."
            )
        lbl = f"|l={int(fl)}, s={format_half_integer(fs)}; j={format_half_integer(fj)}>"
        return cls(l=int(fl), s=fs, j=fj, label=lbl)


@dataclass(frozen=True)
class CoupledChannelPotential:
    """Matrix-valued radial potential V_{c, c'}(r) across a set of coupled spin channels."""
    channels: Tuple[SpinChannelSpec, ...]
    matrix_evaluator: Callable[[float], np.ndarray]
    name: str = "CoupledChannelPotential"

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    def evaluate_matrix(self, r: float) -> np.ndarray:
        mat = np.asarray(self.matrix_evaluator(float(r)), dtype=np.complex128)
        n = self.num_channels
        if mat.shape != (n, n) or not np.all(np.isfinite(mat)):
            raise InvalidPhysicalParameterError(
                f"CoupledChannelPotential '{self.name}' must return finite ({n}, {n}) matrix."
            )
        return mat

    def is_hermitian_at(self, r: float, tol: float = 1e-12) -> bool:
        mat = self.evaluate_matrix(r)
        return bool(np.max(np.abs(mat - mat.conj().T)) <= tol)


@dataclass(frozen=True)
class ChannelSMatrix:
    """Channel-dependent scattering matrix S_{c, c'} with full matrix unitarity check S^dagger S = I."""
    channels: Tuple[SpinChannelSpec, ...]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.channels)
        if self.matrix.shape != (n, n):
            raise InvalidPhysicalParameterError(f"ChannelSMatrix shape {self.matrix.shape} != ({n}, {n}).")

    @property
    def unitarity_error(self) -> float:
        """Frobenius/max deviation ||S^dagger S - I||_max."""
        n = self.matrix.shape[0]
        prod = self.matrix.conj().T @ self.matrix
        return float(np.max(np.abs(prod - np.eye(n, dtype=np.complex128))))

    @property
    def is_unitary(self) -> bool:
        return self.unitarity_error < 1e-11


class SpinDependentScatteringFoundation:
    """Helper constructing spin-1/2 coupled channels and diagonal channel S-matrices."""

    @staticmethod
    def spin_half_channels_for_l(l: int) -> Tuple[SpinChannelSpec, ...]:
        """Returns valid spin-1/2 coupled channels for orbital l: (j=l-1/2, j=l+1/2) or (j=1/2,) for l=0."""
        cpl = TotalAngularMomentumCoupling(l=l)
        return tuple(SpinChannelSpec.create(l=l, s=Fraction(1, 2), j=jv) for jv in sorted(cpl.allowed_j))

    @staticmethod
    def diagonal_s_matrix_from_phase_shifts(
        channels: Tuple[SpinChannelSpec, ...],
        phase_shifts: Tuple[float, ...]
    ) -> ChannelSMatrix:
        """Constructs diagonal unitary S-matrix S_{c, c'} = delta_{c,c'} exp(2i * delta_c)."""
        if len(channels) != len(phase_shifts):
            raise InvalidPhysicalParameterError("channels and phase_shifts must have equal length.")
        diag = np.exp(2.0j * np.asarray(phase_shifts, dtype=np.float64))
        return ChannelSMatrix(channels=channels, matrix=np.diag(diag))
