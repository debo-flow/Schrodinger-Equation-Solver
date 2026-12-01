"""
Angular Momentum Engine, Centrifugal Potential, and Complex Spherical Harmonics Y_l^m(theta, phi).

Phase & Normalization Convention:
  - Uses standard physics Condon-Shortley phase convention:
        Y_l^m(theta, phi) = (-1)^m * sqrt((2l+1)/(4*pi) * (l-m)!/(l+m)!) * P_l^m(cos theta) * exp(i*m*phi)
    for m >= 0, and Y_l^{-m}(theta, phi) = (-1)^m * conj(Y_l^m(theta, phi)).
  - Orthonormality on S^2:
        integral Y_l^m(theta, phi)* Y_{l'}^{m'}(theta, phi) sin(theta) dtheta dphi = delta_{l,l'} delta_{m,m'}.
  - Rotational degeneracy: For any spherically symmetric central potential V(r),
    radial eigenvalues E_{n_r, l} depend on n_r and l only and are (2l + 1)-fold
    degenerate across m in {-l, ..., +l}.
"""

from dataclasses import dataclass
import math
from typing import Dict, Literal, Optional, Tuple, Union
import numpy as np
from scipy import special

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from schrodinger.spectral.grid import resolve_hbar
from .coordinates import SphericalGrid, SphericalIntegrationEngine


def _eval_scipy_sph_harm(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """
    Cross-version SciPy wrapper supporting both SciPy >= 1.15 (`sph_harm_y(l, m, theta, phi)`)
    and SciPy 1.10-1.14 (`sph_harm(m, l, phi, theta)`), always returning complex128 with
    physics Condon-Shortley phase convention.
    """
    if hasattr(special, "sph_harm_y"):
        return np.asarray(special.sph_harm_y(l, m, theta, phi), dtype=np.complex128)
    return np.asarray(special.sph_harm(m, l, phi, theta), dtype=np.complex128)  # pragma: no cover


@dataclass(frozen=True)
class AngularMomentumState:
    """Validated orbital angular momentum quantum numbers (l, m) and eigenvalue metadata."""
    l: int
    m: int = 0
    hbar: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.l, (int, np.integer)) or isinstance(self.l, bool) or int(self.l) < 0:
            raise InvalidPhysicalParameterError(
                f"Orbital angular momentum quantum number l must be a non-negative integer. Received: {self.l}."
            )
        if not isinstance(self.m, (int, np.integer)) or isinstance(self.m, bool):
            raise InvalidPhysicalParameterError(
                f"Magnetic quantum number m must be an integer. Received: {self.m}."
            )
        l_int, m_int = int(self.l), int(self.m)
        if abs(m_int) > l_int:
            raise InvalidPhysicalParameterError(
                f"Magnetic quantum number m={m_int} violates physical constraint -l <= m <= l for l={l_int}."
            )
        if not math.isfinite(self.hbar) or self.hbar <= 0.0:
            raise InvalidPhysicalParameterError(f"hbar must be finite and > 0. Received: {self.hbar}.")
        object.__setattr__(self, "l", l_int)
        object.__setattr__(self, "m", m_int)

    @property
    def l_squared_eigenvalue(self) -> float:
        """L^2 eigenvalue: hbar^2 * l * (l + 1)."""
        return (self.hbar ** 2) * self.l * (self.l + 1)

    @property
    def lz_eigenvalue(self) -> float:
        """L_z eigenvalue: hbar * m."""
        return self.hbar * self.m

    @property
    def m_degeneracy(self) -> int:
        """Rotational m-sublevel degeneracy (2l + 1) for central potentials."""
        return 2 * self.l + 1

    @property
    def spectroscopic_symbol(self) -> str:
        letters = "spdfghiklmnoqrtuv"
        return letters[self.l] if self.l < len(letters) else f"l={self.l}"

    def to_metadata(self) -> Dict[str, object]:
        return {
            "l": self.l,
            "m": self.m,
            "spectroscopic_channel": self.spectroscopic_symbol,
            "L2_eigenvalue": self.l_squared_eigenvalue,
            "Lz_eigenvalue": self.lz_eigenvalue,
            "m_degeneracy": self.m_degeneracy,
            "note": "Radial energies E_{n_r, l} are independent of m under spherical symmetry."
        }


class AngularMomentumEngine:
    """Validates (l, m) quantum numbers and constructs angular momentum metadata."""

    @staticmethod
    def validate(l: int, m: int = 0, hbar: float = 1.0) -> AngularMomentumState:
        return AngularMomentumState(l=l, m=m, hbar=hbar)

    @staticmethod
    def allowed_m_values(l: int) -> Tuple[int, ...]:
        st = AngularMomentumState(l=l, m=0)
        return tuple(range(-st.l, st.l + 1))


class CentrifugalPotential:
    """
    Centrifugal barrier term in the reduced radial Schrödinger equation:
        V_cent(r) = hbar^2 * l * (l + 1) / (2 * m * r^2).

    For l = 0, V_cent(r) == 0 identically (including at r = 0).
    For l >= 1, V_cent(r) is singular at r = 0; evaluation strictly requires r > 0
    (satisfied naturally on interior FDM nodes and interior FEM Gauss-Legendre points).
    """

    def __init__(
        self,
        l: int,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ):
        self.state = AngularMomentumState(l=l, m=0, hbar=resolve_hbar(unit_system=unit_system, hbar=hbar))
        if not math.isfinite(mass) or mass <= 0.0:
            raise InvalidPhysicalParameterError(f"Particle mass must be finite and > 0. Received: {mass}.")
        self.l = self.state.l
        self.mass = float(mass)
        self.hbar = self.state.hbar
        self.prefactor = (self.hbar ** 2) * self.l * (self.l + 1) / (2.0 * self.mass)

    def evaluate(self, r: Union[float, np.ndarray], allow_origin_inf: bool = False) -> np.ndarray:
        """Evaluates V_cent(r) safely; rejects negative r and guards r = 0 for l >= 1."""
        r_arr = np.asarray(r, dtype=np.float64)
        if np.any(r_arr < 0.0):
            raise InvalidGridError("CentrifugalPotential cannot be evaluated at negative radial coordinates.")
        if self.l == 0:
            return np.zeros_like(r_arr, dtype=np.float64)
        if np.any(r_arr <= 0.0):
            if allow_origin_inf:
                with np.errstate(divide="ignore"):
                    return np.where(r_arr > 0.0, self.prefactor / (r_arr ** 2), np.inf)
            raise InvalidGridError(
                f"CentrifugalPotential for l={self.l} is singular at r = 0. "
                "Evaluate strictly on interior nodes r > 0 or quadrature points."
            )
        return self.prefactor / (r_arr ** 2)

    def __call__(self, r: Union[float, np.ndarray]) -> np.ndarray:
        return self.evaluate(r)


class SphericalHarmonicEngine:
    """
    Evaluates complex spherical harmonics Y_l^m(theta, phi), associated Legendre
    polynomials, conjugation checks, and numerical S^2 orthonormality validation.
    """

    @staticmethod
    def evaluate(
        l: int,
        m: int,
        theta: Union[float, np.ndarray],
        phi: Union[float, np.ndarray]
    ) -> np.ndarray:
        """Evaluates complex spherical harmonic Y_l^m(theta, phi) with Condon-Shortley phase."""
        st = AngularMomentumState(l=l, m=m)
        t_arr = np.asarray(theta, dtype=np.float64)
        p_arr = np.asarray(phi, dtype=np.float64)
        tb, pb = np.broadcast_arrays(t_arr, p_arr)
        if np.any(tb < -1e-12) or np.any(tb > math.pi + 1e-12):
            raise InvalidGridError("Polar angle theta must lie in [0, pi].")
        return _eval_scipy_sph_harm(st.l, st.m, np.clip(tb, 0.0, math.pi), np.mod(pb, 2.0 * math.pi))

    @staticmethod
    def angular_probability_density(
        l: int,
        m: int,
        theta: Union[float, np.ndarray],
        phi: Union[float, np.ndarray]
    ) -> np.ndarray:
        """Returns |Y_l^m(theta, phi)|^2 (independent of phi for a single (l, m) eigenstate)."""
        y = SphericalHarmonicEngine.evaluate(l, m, theta, phi)
        return np.abs(y) ** 2

    @staticmethod
    def verify_conjugation_symmetry(
        l: int,
        m: int,
        n_theta: int = 16,
        n_phi: int = 32
    ) -> float:
        """Verifies Y_l^{-m}(theta, phi) == (-1)^m * conj(Y_l^m(theta, phi)); returns max abs error."""
        st = AngularMomentumState(l=l, m=m)
        th = np.linspace(0.05, math.pi - 0.05, n_theta)
        ph = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
        tt, pp = np.meshgrid(th, ph, indexing="ij")
        y_pos = SphericalHarmonicEngine.evaluate(st.l, st.m, tt, pp)
        y_neg = SphericalHarmonicEngine.evaluate(st.l, -st.m, tt, pp)
        expected = ((-1) ** st.m) * np.conj(y_pos)
        return float(np.max(np.abs(y_neg - expected)))

    @staticmethod
    def inner_product(
        l1: int,
        m1: int,
        l2: int,
        m2: int,
        n_theta: Optional[int] = None,
        n_phi: Optional[int] = None
    ) -> complex:
        """Computes integral conj(Y_{l1}^{m1}) * Y_{l2}^{m2} dOmega via Gauss-Legendre/Fourier quadrature."""
        s1 = AngularMomentumState(l=l1, m=m1)
        s2 = AngularMomentumState(l=l2, m=m2)
        nt = n_theta if n_theta is not None else max(16, s1.l + s2.l + 4)
        np_pts = n_phi if n_phi is not None else max(24, 2 * (abs(s1.m) + abs(s2.m)) + 8)
        sgrid = SphericalGrid(np.array([0.0, 1.0]), n_theta=nt, n_phi=np_pts)
        tt, pp = sgrid.angular_meshgrid()
        y1 = SphericalHarmonicEngine.evaluate(s1.l, s1.m, tt, pp)
        y2 = SphericalHarmonicEngine.evaluate(s2.l, s2.m, tt, pp)
        return complex(SphericalIntegrationEngine.integrate_solid_angle(np.conj(y1) * y2, sgrid))
