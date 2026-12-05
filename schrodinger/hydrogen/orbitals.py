"""
Atomic Orbital Representation (Complex & Real Orbitals) and Radial / 3D
Probability Analysis (Milestone 33).

Real-Orbital Relation to Condon-Shortley Spherical Harmonics Y_l^m:
  Because Y_l^{-m} = (-1)^m conj(Y_l^m), orthonormal real angular functions are
  unitary linear combinations of degenerate m and -m eigenstates:
    - m = 0 (real):      Y_{l,0}          = Y_l^0                   (s, p_z, d_z2)
    - m > 0 (cosine):    Y_{l,m,c}        = (Y_l^{-m} + (-1)^m Y_l^m) / sqrt(2)   (p_x, d_xz, d_{x2-y2})
    - m > 0 (sine):      Y_{l,m,s}        = i*(Y_l^{-m} - (-1)^m Y_l^m) / sqrt(2) (p_y, d_yz, d_xy)

Probability Distinctions:
  - |R_{nl}(r)|^2              : squared radial wavefunction (units: length^-3)
  - P_{nl}(r) = r^2 |R_{nl}|^2 : radial probability density per unit radius (integral_0^inf P(r) dr = 1)
  - rho(r, theta, phi) = |Psi|^2: full 3D probability density per unit volume (integral rho dV = 1)
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from schrodinger.radial.angular import SphericalHarmonicEngine
from schrodinger.radial.coordinates import SphericalCoordinateSystem
from .energies import EnergyUnit, HydrogenEnergyEngine
from .foundation import HydrogenPhysicsConstants
from .quantum_numbers import HydrogenQuantumNumbers, orbital_letter
from .wavefunctions import ArrayOrScalar, HydrogenRadialWavefunction, HydrogenWavefunction


@dataclass(frozen=True)
class RealOrbitalSpec:
    """Exact unitary linear combination of Condon-Shortley Y_l^m forming a real atomic orbital."""
    name: str
    l: int
    components: Tuple[Tuple[int, complex], ...]   # ((m_l, complex_coeff), ...)
    cartesian_form: str
    angular_node_description: str


_INV_SQRT2 = 1.0 / math.sqrt(2.0)

REAL_ORBITAL_REGISTRY: Dict[str, RealOrbitalSpec] = {
    "s": RealOrbitalSpec("s", 0, ((0, 1.0 + 0.0j),), "1", "0 nodal planes"),
    "p_z": RealOrbitalSpec("p_z", 1, ((0, 1.0 + 0.0j),), "z / r", "1 nodal plane: z = 0"),
    "p_x": RealOrbitalSpec("p_x", 1, ((-1, _INV_SQRT2 + 0.0j), (1, -_INV_SQRT2 + 0.0j)), "x / r", "1 nodal plane: x = 0"),
    "p_y": RealOrbitalSpec("p_y", 1, ((-1, 1j * _INV_SQRT2), (1, 1j * _INV_SQRT2)), "y / r", "1 nodal plane: y = 0"),
    "d_z2": RealOrbitalSpec("d_z2", 2, ((0, 1.0 + 0.0j),), "(3z^2 - r^2) / r^2", "2 nodal cones: 3cos^2(theta) = 1"),
    "d_xz": RealOrbitalSpec("d_xz", 2, ((-1, _INV_SQRT2 + 0.0j), (1, -_INV_SQRT2 + 0.0j)), "xz / r^2", "2 nodal planes: x = 0, z = 0"),
    "d_yz": RealOrbitalSpec("d_yz", 2, ((-1, 1j * _INV_SQRT2), (1, 1j * _INV_SQRT2)), "yz / r^2", "2 nodal planes: y = 0, z = 0"),
    "d_x2-y2": RealOrbitalSpec("d_x2-y2", 2, ((-2, _INV_SQRT2 + 0.0j), (2, _INV_SQRT2 + 0.0j)), "(x^2 - y^2) / r^2", "2 nodal planes: x = +-y"),
    "d_xy": RealOrbitalSpec("d_xy", 2, ((-2, 1j * _INV_SQRT2), (2, -1j * _INV_SQRT2)), "xy / r^2", "2 nodal planes: x = 0, y = 0")
}


class AtomicOrbital:
    """
    Represents either a complex hydrogenic orbital Psi_{n, l, m_l}(r, theta, phi) = R_{nl}(r) Y_l^{m_l}
    or a real linear combination (e.g., 2p_x, 3d_xy, 3d_z2) sharing the same (n, l) radial part.
    """

    def __init__(
        self,
        quantum_numbers: HydrogenQuantumNumbers,
        constants: HydrogenPhysicsConstants,
        real_spec: Optional[RealOrbitalSpec] = None
    ):
        if real_spec is not None and real_spec.l != quantum_numbers.l:
            raise InvalidPhysicalParameterError(
                f"RealOrbitalSpec '{real_spec.name}' requires l={real_spec.l}, got l={quantum_numbers.l}."
            )
        self.qn = quantum_numbers
        self.constants = constants
        self.real_spec = real_spec
        self.energy_engine = HydrogenEnergyEngine(constants)
        self.radial = HydrogenRadialWavefunction(quantum_numbers, constants)
        self._complex_wf = HydrogenWavefunction(quantum_numbers, constants)

    @property
    def is_real_orbital(self) -> bool:
        return self.real_spec is not None

    @property
    def name(self) -> str:
        if self.real_spec is not None:
            return f"{self.qn.n}{self.real_spec.name}"
        return f"{self.qn.subshell_label}(m_l={self.qn.m_l:+d})"

    @property
    def num_radial_nodes(self) -> int:
        return self.qn.num_radial_nodes

    @property
    def num_angular_nodes(self) -> int:
        return self.qn.num_angular_nodes

    def energy(self, unit: EnergyUnit = "native") -> float:
        return self.energy_engine.energy(self.qn.n, unit=unit)

    def evaluate_radial(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Physical radial wavefunction R_{nl}(r)."""
        return self.radial.evaluate_R(r)

    def evaluate_angular(
        self,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[float, complex, np.ndarray]:
        """Evaluates angular factor Y_l^m (complex) or unitary real combination Y_{real}(theta, phi)."""
        is_scalar = (np.ndim(theta) == 0 and np.ndim(phi) == 0)
        tb, pb = np.broadcast_arrays(np.asarray(theta, dtype=np.float64), np.asarray(phi, dtype=np.float64))
        if self.real_spec is None:
            y = SphericalHarmonicEngine.evaluate(self.qn.l, self.qn.m_l, tb, pb)
            return complex(y.item()) if is_scalar else y

        acc = np.zeros(tb.shape, dtype=np.complex128)
        for m_val, coeff in self.real_spec.components:
            acc += coeff * SphericalHarmonicEngine.evaluate(self.qn.l, m_val, tb, pb)
        real_vals = np.real(acc)
        return float(real_vals.item()) if is_scalar else real_vals

    def evaluate_spherical(
        self,
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[float, complex, np.ndarray]:
        """Evaluates full 3D orbital Psi(r, theta, phi) = R_{nl}(r) * Angular(theta, phi)."""
        is_scalar = (np.ndim(r) == 0 and np.ndim(theta) == 0 and np.ndim(phi) == 0)
        rb, tb, pb = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64),
            np.asarray(theta, dtype=np.float64),
            np.asarray(phi, dtype=np.float64)
        )
        r_part = np.asarray(self.radial.evaluate_R(rb), dtype=np.float64)
        a_part = np.asarray(self.evaluate_angular(tb, pb))
        out = r_part * a_part
        if is_scalar:
            return float(out.item()) if self.is_real_orbital else complex(out.item())
        return out

    def evaluate_cartesian(
        self,
        x: ArrayOrScalar,
        y: ArrayOrScalar,
        z: ArrayOrScalar
    ) -> Union[float, complex, np.ndarray]:
        sc = SphericalCoordinateSystem.cartesian_to_spherical(x, y, z)
        return self.evaluate_spherical(sc.r, sc.theta, sc.phi)

    def probability_density_3d(
        self,
        r: ArrayOrScalar,
        theta: ArrayOrScalar,
        phi: ArrayOrScalar
    ) -> Union[float, np.ndarray]:
        """3D spatial probability density rho(r, theta, phi) = |Psi(r, theta, phi)|^2."""
        psi = self.evaluate_spherical(r, theta, phi)
        if np.ndim(psi) == 0:
            return float(abs(psi) ** 2)
        return np.abs(psi) ** 2

    def radial_probability(self, r: ArrayOrScalar) -> Union[float, np.ndarray]:
        """Radial probability density P(r) = r^2 |R_{nl}(r)|^2 (same for all m_l / real combinations of (n, l))."""
        return self.radial.radial_probability_density(r)

    def verify_normalization(self) -> Tuple[float, float]:
        """Verifies integral |Psi|^2 dV == 1 for both complex and real orbitals."""
        rad_int, _ = self.radial.verify_normalization()
        if self.real_spec is None:
            ang_int = float(np.real(SphericalHarmonicEngine.inner_product(
                self.qn.l, self.qn.m_l, self.qn.l, self.qn.m_l
            )))
        else:
            # Unitary linear combination of orthonormal Y_l^m: sum |c_m|^2 * <Y|Y>
            ang_int = 0.0
            for m1, c1 in self.real_spec.components:
                for m2, c2 in self.real_spec.components:
                    ip = SphericalHarmonicEngine.inner_product(self.qn.l, m1, self.qn.l, m2)
                    ang_int += float(np.real(np.conj(c1) * c2 * ip))
        total = rad_int * ang_int
        return float(total), float(abs(total - 1.0))

    @classmethod
    def from_real_label(cls, label: str, constants: HydrogenPhysicsConstants) -> "AtomicOrbital":
        """Creates a named real orbital such as '1s', '2s', '2p_x', '2p_y', '2p_z', '3d_xy', '3d_z2', '3d_x2-y2'."""
        cleaned = label.strip().replace(" ", "")
        i = 0
        while i < len(cleaned) and cleaned[i].isdigit():
            i += 1
        if i == 0 or i == len(cleaned):
            raise InvalidPhysicalParameterError(
                f"Invalid real orbital label '{label}'. Expected format like '1s', '2p_x', '3d_z2'."
            )
        n_val = int(cleaned[:i])
        ang_key = cleaned[i:].lower()
        if ang_key not in REAL_ORBITAL_REGISTRY:
            raise InvalidPhysicalParameterError(
                f"Unknown real orbital suffix '{ang_key}'. Supported: {sorted(REAL_ORBITAL_REGISTRY.keys())}."
            )
        spec = REAL_ORBITAL_REGISTRY[ang_key]
        qn = HydrogenQuantumNumbers(n=n_val, l=spec.l, m_l=0)
        return cls(quantum_numbers=qn, constants=constants, real_spec=spec)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_real_orbital": self.is_real_orbital,
            "quantum_numbers": self.qn.to_dict(),
            "energy_native": self.energy("native"),
            "energy_eV": self.energy("ev"),
            "radial_nodes": self.radial.radial_nodes().tolist(),
            "num_angular_nodes": self.num_angular_nodes,
            "angular_node_description": (
                self.real_spec.angular_node_description
                if self.real_spec is not None
                else f"l = {self.qn.l} angular nodal surfaces (|m_l| = {abs(self.qn.m_l)} azimuthal, l - |m_l| = {self.qn.l - abs(self.qn.m_l)} polar)"
            )
        }


@dataclass(frozen=True)
class RadialProbabilityReport:
    """Summary of radial probability distribution P(r) = r^2 |R_{nl}(r)|^2."""
    n: int
    l: int
    most_probable_radius: float
    max_radial_probability_density: float
    radial_nodes: Tuple[float, ...]
    total_norm: float
    norm_error: float
    length_unit: str


class HydrogenProbabilityAnalyzer:
    """High-precision radial probability and enclosed-radius probability analyzer."""

    @staticmethod
    def probability_between(
        radial_wf: HydrogenRadialWavefunction,
        r_min: float,
        r_max: float
    ) -> float:
        """Computes exact P(r_min <= r <= r_max) = integral_{r_min}^{r_max} r^2 |R_{nl}(r)|^2 dr."""
        r1, r2 = float(r_min), float(r_max)
        if r1 < 0.0 or r2 < r1 or not (math.isfinite(r1) and (math.isfinite(r2) or math.isinf(r2))):
            raise InvalidGridError(f"Invalid radial probability interval [{r_min}, {r_max}].")
        if r2 == r1:
            return 0.0

        a_scale = 1.0 / radial_wf.rho_scale

        def _integrand_rho(rho: float) -> float:
            u_val = float(radial_wf.evaluate_u(rho * a_scale))
            return (u_val * u_val) * a_scale

        rho1 = r1 * radial_wf.rho_scale
        rho2 = np.inf if math.isinf(r2) else r2 * radial_wf.rho_scale
        val, _ = quad(_integrand_rho, rho1, rho2, limit=200, epsabs=1e-11, epsrel=1e-11)
        return float(max(0.0, min(1.0, val)))

    @classmethod
    def probability_inside(cls, radial_wf: HydrogenRadialWavefunction, radius: float) -> float:
        """Computes probability P(r <= radius) of finding the electron inside a sphere of radius R."""
        return cls.probability_between(radial_wf, 0.0, radius)

    @staticmethod
    def most_probable_radius(radial_wf: HydrogenRadialWavefunction) -> Tuple[float, float]:
        """
        Finds the global maximum r_mp of P(r) = r^2 |R_{nl}(r)|^2 and its peak value P(r_mp).
        For circular states (l = n - 1), equals exactly r_mp = n^2 * a_mu / Z.
        """
        if radial_wf.l == radial_wf.n - 1:
            r_exact = (float(radial_wf.n) ** 2) * radial_wf.constants.bohr_radius_mu / float(radial_wf.constants.Z)
            return r_exact, float(radial_wf.radial_probability_density(r_exact))

        # Bracket between radial nodes and search every lobe to guarantee global maximum
        nodes = list(radial_wf.radial_nodes())
        r_outer = (2.0 * (radial_wf.n ** 2) + 12.0 * radial_wf.n) * radial_wf.constants.bohr_radius_mu / float(radial_wf.constants.Z)
        edges = [0.0] + nodes + [r_outer]

        best_r = 0.0
        best_p = -1.0
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            res = minimize_scalar(
                lambda rv: -float(radial_wf.radial_probability_density(rv)),
                bounds=(a, b),
                method="bounded",
                options={"xatol": 1e-11}
            )
            r_cand = float(res.x)
            p_cand = float(radial_wf.radial_probability_density(r_cand))
            if p_cand > best_p:
                best_p = p_cand
                best_r = r_cand
        return best_r, best_p

    @classmethod
    def analyze(cls, radial_wf: HydrogenRadialWavefunction) -> RadialProbabilityReport:
        r_mp, p_max = cls.most_probable_radius(radial_wf)
        norm_val, norm_err = radial_wf.verify_normalization()
        return RadialProbabilityReport(
            n=radial_wf.n,
            l=radial_wf.l,
            most_probable_radius=r_mp,
            max_radial_probability_density=p_max,
            radial_nodes=tuple(float(x) for x in radial_wf.radial_nodes()),
            total_norm=norm_val,
            norm_error=norm_err,
            length_unit=radial_wf.constants.length_unit_label
        )
