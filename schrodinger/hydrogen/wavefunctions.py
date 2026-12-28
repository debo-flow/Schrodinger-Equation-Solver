"""
Analytical Hydrogenic Radial & Full 3D Wavefunctions (Milestone 33).

Mathematical Expressions:
  - Dimensionless scaled radius:  rho = 2 * Z * r / (n * a_mu)
  - Radial wavefunction:
        R_{nl}(r) = N_{nl} * exp(-rho / 2) * rho^l * L_{n-l-1}^{2l+1}(rho)
    where N_{nl} = sqrt( (2Z / (n a_mu))^3 * (n - l - 1)! / [2 n (n + l)!] ).
  - Normalization constant is computed strictly in log-space via `scipy.special.gammaln`
    (never via raw integer factorials) to prevent overflow at large quantum numbers.
  - Complete separated 3D wavefunction:
        Psi_{n l m_l}(r, theta, phi) = R_{nl}(r) * Y_l^{m_l}(theta, phi),
    directly reusing Milestone 30's `SphericalHarmonicEngine` (Condon-Shortley phase).
"""

import math
from typing import Tuple, Union, Optional
import numpy as np
from scipy import special
from scipy.integrate import quad
from scipy.optimize import brentq

from schrodinger.exceptions import InvalidGridError
from schrodinger.radial.angular import SphericalHarmonicEngine
from schrodinger.radial.coordinates import SphericalCoordinateSystem, SphericalGrid, SphericalIntegrationEngine
from .foundation import HydrogenPhysicsConstants
from .quantum_numbers import HydrogenQuantumNumbers


ArrayOrScalar = Union[float, np.ndarray]


class HydrogenRadialWavefunction:
    """Overflow-safe analytical hydrogenic radial wavefunction R_{nl}(r) and u_{nl}(r) = r R_{nl}(r)."""

    def __init__(self, quantum_numbers: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants):
        self.qn = quantum_numbers
        self.constants = constants
        self.n = quantum_numbers.n
        self.l = quantum_numbers.l
        self.k_lag = self.n - self.l - 1         # Laguerre polynomial degree (= radial node count)
        self.alpha_lag = 2 * self.l + 1          # Generalized Laguerre parameter
        self.rho_scale = (2.0 * float(constants.Z)) / (float(self.n) * constants.bohr_radius_mu)

        # Log-space normalization via gammaln: avoids factorial overflow for large n, l
        self._log_norm = (
            1.5 * math.log(self.rho_scale)
            + 0.5 * (
                float(special.gammaln(self.n - self.l))
                - math.log(2.0 * self.n)
                - float(special.gammaln(self.n + self.l + 1))
            )
        )
        self.normalization_constant = math.exp(self._log_norm)

    def evaluate_R(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Evaluates physical radial wavefunction R_{nl}(r) for scalar or array r >= 0."""
        is_scalar = np.ndim(r) == 0
        r_arr = np.atleast_1d(np.asarray(r, dtype=np.float64))
        if not np.all(np.isfinite(r_arr)):
            raise InvalidGridError("Radial evaluation coordinates contain NaN or Inf.")
        if np.any(r_arr < 0.0):
            raise InvalidGridError(f"Radial coordinate r must be >= 0 (min r = {float(np.min(r_arr)):.3e}).")

        rho = self.rho_scale * r_arr
        lag = special.eval_genlaguerre(self.k_lag, self.alpha_lag, rho)
        out = np.zeros_like(rho, dtype=np.float64)

        pos = rho > 0.0
        if np.any(pos):
            # Evaluate log(N * rho^l * exp(-rho/2)) in log-space for numerical stability at high n, l
            log_pref = self._log_norm + float(self.l) * np.log(rho[pos]) - 0.5 * rho[pos]
            # Underflow safely to 0 for very large rho
            pref = np.where(log_pref > -700.0, np.exp(np.maximum(log_pref, -700.0)), 0.0)
            out[pos] = pref * lag[pos]

        if np.any(~pos):
            if self.l == 0:
                out[~pos] = self.normalization_constant * lag[~pos]
            else:
                out[~pos] = 0.0

        return float(out[0]) if is_scalar else out.reshape(np.asarray(r).shape)

    def evaluate_u(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Evaluates reduced radial wavefunction u_{nl}(r) = r * R_{nl}(r)."""
        r_arr = np.asarray(r, dtype=np.float64)
        vals = r_arr * np.asarray(self.evaluate_R(r_arr), dtype=np.float64)
        return float(vals) if np.ndim(r) == 0 else vals

    def radial_probability_density(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Radial probability distribution P_{nl}(r) = r^2 |R_{nl}(r)|^2 = |u_{nl}(r)|^2."""
        u_vals = np.asarray(self.evaluate_u(r), dtype=np.float64)
        p_vals = u_vals * u_vals
        return float(p_vals) if np.ndim(r) == 0 else p_vals

    def radial_nodes(self) -> np.ndarray:
        """
        Computes the exact n - l - 1 strictly positive radial nodes of R_{nl}(r)
        from the roots of the generalized Laguerre polynomial L_{n-l-1}^{2l+1}(rho) = 0
        via the symmetric tridiagonal Golub-Welsch Jacobi matrix (exact, machine precision).
        """
        k = self.k_lag
        if k == 0:
            return np.array([], dtype=np.float64)
        alpha = float(self.alpha_lag)
        idx = np.arange(k, dtype=np.float64)
        diag = 2.0 * idx + alpha + 1.0
        off = np.sqrt(idx[1:] * (idx[1:] + alpha))
        jacobi = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1)
        rho_roots = np.sort(np.linalg.eigvalsh(jacobi))
        return rho_roots / self.rho_scale

    def verify_normalization(self, r_upper: Optional[float] = None) -> Tuple[float, float]:
        """
        Verifies integral_0^inf P_{nl}(r) dr = integral_0^inf r^2 |R_{nl}(r)|^2 dr == 1
        via adaptive Gauss-Kronrod quadrature (`scipy.integrate.quad`).
        """
        # Integration scale in dimensionless rho -> exact on [0, inf)
        a_scale = 1.0 / self.rho_scale

        def _integrand_rho(rho: float) -> float:
            r_val = rho * a_scale
            u_val = float(self.evaluate_u(r_val))
            return (u_val * u_val) * a_scale

        upper_rho = np.inf if r_upper is None else float(r_upper) * self.rho_scale
        val, _ = quad(_integrand_rho, 0.0, upper_rho, limit=200, epsabs=1e-11, epsrel=1e-11)
        return float(val), float(abs(val - 1.0))


class HydrogenWavefunction:
    """
    Complete analytical 3D hydrogenic wavefunction:
        Psi_{n, l, m_l}(r, theta, phi) = R_{nl}(r) * Y_l^{m_l}(theta, phi),
    reusing Milestone 30's `SphericalHarmonicEngine` (Condon-Shortley phase).
    """

    def __init__(self, quantum_numbers: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants):
        self.qn = quantum_numbers
        self.constants = constants
        self.radial = HydrogenRadialWavefunction(quantum_numbers, constants)

    def evaluate_spherical(
        self,
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[complex, np.ndarray]:
        """Evaluates complex Psi_{n, l, m_l}(r, theta, phi) = R_{nl}(r) * Y_l^{m_l}(theta, phi)."""
        is_scalar = (np.ndim(r) == 0 and np.ndim(theta) == 0 and np.ndim(phi) == 0)
        rb, tb, pb = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64),
            np.asarray(theta, dtype=np.float64),
            np.asarray(phi, dtype=np.float64)
        )
        r_part = np.asarray(self.radial.evaluate_R(rb), dtype=np.float64)
        y_part = SphericalHarmonicEngine.evaluate(self.qn.l, self.qn.m_l, tb, pb)
        out = np.asarray(r_part * y_part, dtype=np.complex128)
        return complex(out.item()) if is_scalar else out

    def evaluate_cartesian(
        self,
        x: ArrayOrScalar,
        y: ArrayOrScalar,
        z: ArrayOrScalar
    ) -> Union[complex, np.ndarray]:
        """Evaluates complex Psi_{n, l, m_l}(x, y, z) via Milestone 30 Cartesian->Spherical conversion."""
        is_scalar = (np.ndim(x) == 0 and np.ndim(y) == 0 and np.ndim(z) == 0)
        sc = SphericalCoordinateSystem.cartesian_to_spherical(x, y, z)
        out = self.evaluate_spherical(sc.r, sc.theta, sc.phi)
        return complex(np.asarray(out).item()) if is_scalar else out

    def angular_probability_density(
        self,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> np.ndarray:
        """Angular probability density |Y_l^{m_l}(theta, phi)|^2."""
        return SphericalHarmonicEngine.angular_probability_density(self.qn.l, self.qn.m_l, theta, phi)

    def probability_density_3d(
        self,
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[float, np.ndarray]:
        """Full 3D spatial probability density rho(r, theta, phi) = |Psi_{n, l, m_l}(r, theta, phi)|^2."""
        psi = self.evaluate_spherical(r, theta, phi)
        if np.ndim(psi) == 0:
            return float(abs(psi) ** 2)
        return np.abs(psi) ** 2

    def verify_full_normalization(self) -> Tuple[float, float]:
        """
        Verifies integral |Psi_{n, l, m_l}|^2 dV == 1 using separable radial (quad)
        and exact Gauss-Legendre/Fourier angular quadrature (Milestone 30).
        """
        rad_int, _ = self.radial.verify_normalization()
        ang_int = float(np.real(SphericalHarmonicEngine.inner_product(
            self.qn.l, self.qn.m_l, self.qn.l, self.qn.m_l
        )))
        total = rad_int * ang_int
        return float(total), float(abs(total - 1.0))
