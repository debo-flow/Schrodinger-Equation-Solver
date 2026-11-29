from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy import linalg, optimize
from scipy.special import eval_hermite

from schrodinger.statistical.benchmarks import QuantumOscillatorThermalModel


@dataclass
class ReferenceBenchmarkRecord:
    """Metadata and analytical/exact reference data for a canonical quantum system."""
    model_name: str
    parameters: Dict[str, Any]
    assumptions: List[str]
    boundary_conditions: str
    reference_data: Dict[str, Any]


class ReferenceSolutionManager:
    """
    Independent analytical benchmark library supporting 10 canonical quantum models:
      1. Infinite square well
      2. Quantum harmonic oscillator
      3. Free particle
      4. Two-level quantum system
      5. Finite square well (exact transcendental root solving)
      6. Free Gaussian wavepacket time evolution
      7. Simple quantum tunneling (rectangular barrier & potential step)
      8. Perturbative harmonic oscillator (linear, quadratic, quartic)
      9. Bell states
      10. Thermal quantum harmonic oscillator

    Caches computed reference evaluations by parameter fingerprint and never
    embeds hardcoded numerical solver outputs.
    """

    def __init__(self, cache_size: int = 128):
        self._cache: "OrderedDict[str, ReferenceBenchmarkRecord]" = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def _get_or_store(self, key_payload: Dict[str, Any], builder_fn) -> ReferenceBenchmarkRecord:
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        if digest in self._cache:
            self._cache.move_to_end(digest)
            self.cache_hits += 1
            return self._cache[digest]
        self.cache_misses += 1
        rec = builder_fn()
        self._cache[digest] = rec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return rec

    def infinite_square_well(
        self,
        width: float = 1.0,
        center: float = 0.5,
        mass: float = 1.0,
        hbar: float = 1.0,
        num_states: int = 5,
        x: Optional[np.ndarray] = None
    ) -> ReferenceBenchmarkRecord:
        if width <= 0 or mass <= 0 or hbar <= 0 or num_states < 1:
            raise ValueError("width, mass, hbar must be > 0 and num_states >= 1.")

        x_key = (float(x[0]), float(x[-1]), int(len(x))) if x is not None else None
        payload = {"model": "infinite_square_well", "L": width, "c": center, "m": mass, "h": hbar, "k": num_states, "x": x_key}

        def _build() -> ReferenceBenchmarkRecord:
            x_left = center - 0.5 * width
            ns = np.arange(1, num_states + 1, dtype=np.float64)
            energies = (ns ** 2) * (math.pi ** 2) * (hbar ** 2) / (2.0 * mass * (width ** 2))
            wfs: Optional[List[np.ndarray]] = None
            if x is not None:
                x_arr = np.asarray(x, dtype=np.float64)
                inside = (x_arr >= x_left) & (x_arr <= x_left + width)
                wfs = []
                for n in range(1, num_states + 1):
                    psi = np.zeros_like(x_arr, dtype=np.float64)
                    psi[inside] = math.sqrt(2.0 / width) * np.sin(n * math.pi * (x_arr[inside] - x_left) / width)
                    wfs.append(psi)
            return ReferenceBenchmarkRecord(
                model_name="infinite_square_well",
                parameters={"width": width, "center": center, "mass": mass, "hbar": hbar, "num_states": num_states},
                assumptions=["V(x) = 0 inside well, +inf outside", "Non-relativistic 1D spinless particle"],
                boundary_conditions="Homogeneous Dirichlet psi(x_left) = psi(x_right) = 0",
                reference_data={"energies": energies, "wavefunctions": wfs}
            )

        return self._get_or_store(payload, _build)

    def harmonic_oscillator(
        self,
        mass: float = 1.0,
        omega: float = 1.0,
        hbar: float = 1.0,
        center: float = 0.0,
        num_states: int = 5,
        x: Optional[np.ndarray] = None
    ) -> ReferenceBenchmarkRecord:
        if mass <= 0 or omega <= 0 or hbar <= 0 or num_states < 1:
            raise ValueError("mass, omega, hbar must be > 0 and num_states >= 1.")

        x_key = (float(x[0]), float(x[-1]), int(len(x))) if x is not None else None
        payload = {"model": "harmonic_oscillator", "m": mass, "w": omega, "h": hbar, "c": center, "k": num_states, "x": x_key}

        def _build() -> ReferenceBenchmarkRecord:
            ns = np.arange(num_states, dtype=np.float64)
            energies = hbar * omega * (ns + 0.5)
            wfs: Optional[List[np.ndarray]] = None
            if x is not None:
                x_arr = np.asarray(x, dtype=np.float64)
                alpha = math.sqrt(mass * omega / hbar)
                xi = alpha * (x_arr - center)
                pref0 = (mass * omega / (math.pi * hbar)) ** 0.25
                wfs = []
                for n in range(num_states):
                    log_norm = -0.5 * (n * math.log(2.0) + math.lgamma(n + 1))
                    psi = pref0 * math.exp(log_norm) * eval_hermite(n, xi) * np.exp(-0.5 * (xi ** 2))
                    wfs.append(np.asarray(psi, dtype=np.float64))
            return ReferenceBenchmarkRecord(
                model_name="harmonic_oscillator",
                parameters={"mass": mass, "omega": omega, "hbar": hbar, "center": center, "num_states": num_states},
                assumptions=["Unbounded parabolic potential V(x) = 1/2 m omega^2 (x-c)^2"],
                boundary_conditions="psi(x) -> 0 as |x| -> inf (finite box must capture exponential tails)",
                reference_data={"energies": energies, "wavefunctions": wfs}
            )

        return self._get_or_store(payload, _build)

    def free_particle(
        self,
        k: float,
        mass: float = 1.0,
        hbar: float = 1.0,
        x: Optional[np.ndarray] = None
    ) -> ReferenceBenchmarkRecord:
        if mass <= 0 or hbar <= 0 or not math.isfinite(k):
            raise ValueError("mass, hbar must be > 0 and k must be finite.")
        energy = ((hbar ** 2) * (k ** 2)) / (2.0 * mass)
        momentum = hbar * k
        psi = None
        if x is not None:
            x_arr = np.asarray(x, dtype=np.float64)
            length = float(x_arr[-1] - x_arr[0])
            psi = (1.0 / math.sqrt(length)) * np.exp(1j * k * x_arr)
        return ReferenceBenchmarkRecord(
            model_name="free_particle",
            parameters={"k": k, "mass": mass, "hbar": hbar},
            assumptions=["V(x) = 0 everywhere", "Box-normalized plane wave on finite domain"],
            boundary_conditions="Periodic for k = 2*pi*n/L",
            reference_data={"energy": energy, "momentum": momentum, "wavefunction": psi}
        )

    def two_level_system(
        self,
        e0: float = 0.0,
        e1: float = 1.0,
        coupling: complex = 0.0,
        hbar: float = 1.0,
        t: Optional[float] = None
    ) -> ReferenceBenchmarkRecord:
        """Exact diagonalization of 2x2 Hermitian Hamiltonian [[e0, V], [V*, e1]]."""
        h_mat = np.array([[e0, coupling], [np.conj(coupling), e1]], dtype=np.complex128)
        avg = 0.5 * (e0 + e1)
        half_det = 0.5 * (e1 - e0)
        omega_rabi = math.sqrt(half_det ** 2 + abs(coupling) ** 2)
        energies = np.array([avg - omega_rabi, avg + omega_rabi], dtype=np.float64)
        _, vecs = linalg.eigh(h_mat)

        rabi_p1: Optional[float] = None
        if t is not None and omega_rabi > 0.0:
            # Transition probability P_{0 -> 1}(t) starting in |0>
            rabi_p1 = float(((abs(coupling) ** 2) / (omega_rabi ** 2)) * (math.sin(omega_rabi * t / hbar) ** 2))
        elif t is not None:
            rabi_p1 = 0.0

        return ReferenceBenchmarkRecord(
            model_name="two_level_system",
            parameters={"e0": e0, "e1": e1, "coupling": complex(coupling), "hbar": hbar, "t": t},
            assumptions=["Exact 2-dimensional Hermitian Hilbert space"],
            boundary_conditions="Finite-dimensional discrete spin/qubit basis",
            reference_data={
                "hamiltonian": h_mat,
                "energies": energies,
                "eigenvectors": vecs,
                "rabi_frequency": 2.0 * omega_rabi / hbar,
                "rabi_transition_probability": rabi_p1
            }
        )

    def finite_square_well(
        self,
        depth: float = 10.0,
        width: float = 2.0,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> ReferenceBenchmarkRecord:
        """
        Solves exact even & odd transcendental bound-state equations for a symmetric
        finite square well of depth V_0 > 0 (V = -V_0 inside [-L/2, L/2], 0 outside):
            Even: z * tan(z) = sqrt(z_0^2 - z^2)
            Odd: -z * cot(z) = sqrt(z_0^2 - z^2)
        where z_0 = (L / 2) * sqrt(2 * m * V_0) / hbar and E = -V_0 + 2*hbar^2*z^2/(m*L^2).
        """
        if depth <= 0 or width <= 0 or mass <= 0 or hbar <= 0:
            raise ValueError("depth, width, mass, hbar must be strictly positive.")

        payload = {"model": "finite_square_well", "V0": depth, "L": width, "m": mass, "h": hbar}

        def _build() -> ReferenceBenchmarkRecord:
            half_l = 0.5 * width
            z0 = half_l * math.sqrt(2.0 * mass * depth) / hbar
            roots: List[Tuple[float, str]] = []
            eps = 1e-11

            # Even parity roots live in (n*pi, min((n+0.5)*pi, z0))
            n = 0
            while n * math.pi < z0:
                left = max(eps, n * math.pi + eps)
                right = min((n + 0.5) * math.pi - eps, z0 - eps)
                if right > left:
                    f_even = lambda z: z * math.tan(z) - math.sqrt(max(0.0, z0 ** 2 - z ** 2))
                    if f_even(left) * f_even(right) <= 0.0:
                        roots.append((float(optimize.brentq(f_even, left, right, xtol=1e-13)), "even"))
                n += 1

            # Odd parity roots live in ((n+0.5)*pi, min((n+1)*pi, z0))
            n = 0
            while (n + 0.5) * math.pi < z0:
                left = (n + 0.5) * math.pi + eps
                right = min((n + 1.0) * math.pi - eps, z0 - eps)
                if right > left:
                    f_odd = lambda z: -z / math.tan(z) - math.sqrt(max(0.0, z0 ** 2 - z ** 2))
                    if f_odd(left) * f_odd(right) <= 0.0:
                        roots.append((float(optimize.brentq(f_odd, left, right, xtol=1e-13)), "odd"))
                n += 1

            roots.sort(key=lambda item: item[0])
            energies = np.array(
                [-depth + (hbar ** 2) * (z ** 2) / (2.0 * mass * (half_l ** 2)) for z, _ in roots],
                dtype=np.float64
            )
            parities = [p for _, p in roots]

            return ReferenceBenchmarkRecord(
                model_name="finite_square_well",
                parameters={"depth": depth, "width": width, "mass": mass, "hbar": hbar},
                assumptions=[
                    "V(x) = -V_0 inside [-L/2, L/2] and 0 outside",
                    "Exact bound-state roots obtained by bracketed Brent root-finding"
                ],
                boundary_conditions="Exponential decay psi(x) -> 0 as |x| -> inf",
                reference_data={"energies": energies, "parities": parities, "z0": z0}
            )

        return self._get_or_store(payload, _build)

    def gaussian_wavepacket(
        self,
        x: np.ndarray,
        t: float,
        x0: float = 0.0,
        sigma: float = 0.5,
        k0: float = 0.0,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> ReferenceBenchmarkRecord:
        """Exact free-particle time evolution of psi(x, 0) = A exp(-(x-x0)^2/(4*sigma^2) + i*k0*(x-x0))."""
        x_arr = np.asarray(x, dtype=np.float64)
        gamma = 1.0 + (1j * hbar * t) / (2.0 * mass * (sigma ** 2))
        v_g = (hbar * k0) / mass
        disp = x_arr - x0 - v_g * t
        pref = ((2.0 * math.pi * (sigma ** 2)) ** (-0.25)) / np.sqrt(gamma)
        psi_t = pref * np.exp(
            -(disp ** 2) / (4.0 * (sigma ** 2) * gamma)
            + 1j * k0 * (x_arr - x0)
            - 1j * ((hbar * (k0 ** 2)) / (2.0 * mass)) * t
        )
        width_t = sigma * math.sqrt(1.0 + (hbar * t / (2.0 * mass * (sigma ** 2))) ** 2)
        return ReferenceBenchmarkRecord(
            model_name="gaussian_wavepacket",
            parameters={"t": t, "x0": x0, "sigma": sigma, "k0": k0, "mass": mass, "hbar": hbar},
            assumptions=["Free particle V(x) = 0 on (-inf, +inf)"],
            boundary_conditions="Unbounded continuum; numerical box must avoid reflections",
            reference_data={
                "psi": psi_t,
                "expectation_x": x0 + v_g * t,
                "expectation_p": hbar * k0,
                "spatial_width": width_t
            }
        )

    def tunneling_barrier(
        self,
        energy: float,
        barrier_height: float,
        barrier_width: float,
        mass: float = 1.0,
        hbar: float = 1.0
    ) -> ReferenceBenchmarkRecord:
        """Exact analytical transmission T and reflection R for a rectangular potential barrier."""
        if energy <= 0 or barrier_height <= 0 or barrier_width <= 0 or mass <= 0 or hbar <= 0:
            raise ValueError("All barrier and particle parameters must be strictly positive.")

        if abs(energy - barrier_height) < 1e-12:
            t_prob = 1.0 / (1.0 + (mass * barrier_height * (barrier_width ** 2)) / (2.0 * (hbar ** 2)))
        elif energy < barrier_height:
            kappa = math.sqrt(2.0 * mass * (barrier_height - energy)) / hbar
            kl = kappa * barrier_width
            if kl > 350.0:
                t_prob = 0.0
            else:
                denom = 1.0 + ((barrier_height ** 2) * (math.sinh(kl) ** 2)) / (4.0 * energy * (barrier_height - energy))
                t_prob = 1.0 / denom
        else:
            q = math.sqrt(2.0 * mass * (energy - barrier_height)) / hbar
            denom = 1.0 + ((barrier_height ** 2) * (math.sin(q * barrier_width) ** 2)) / (4.0 * energy * (energy - barrier_height))
            t_prob = 1.0 / denom

        r_prob = 1.0 - t_prob
        return ReferenceBenchmarkRecord(
            model_name="rectangular_barrier_tunneling",
            parameters={"energy": energy, "barrier_height": barrier_height, "barrier_width": barrier_width, "mass": mass, "hbar": hbar},
            assumptions=["Piecewise constant barrier V_0 on [-L/2, L/2], V = 0 outside"],
            boundary_conditions="Left-incident plane wave scattering asymptotics",
            reference_data={"transmission": float(t_prob), "reflection": float(r_prob)}
        )

    def perturbative_harmonic_oscillator(
        self,
        n: int,
        kind: Literal["linear", "quadratic", "quartic"],
        strength: float,
        mass: float = 1.0,
        omega: float = 1.0,
        hbar: float = 1.0
    ) -> ReferenceBenchmarkRecord:
        """Analytical 1st- and 2nd-order Rayleigh-Schrödinger shifts for QHO perturbations."""
        e0 = hbar * omega * (n + 0.5)
        ell = math.sqrt(hbar / (mass * omega))
        if kind == "linear":
            e1 = 0.0
            e2 = -(strength ** 2) / (2.0 * mass * (omega ** 2))
            notes = ["H' = lambda * x; 2nd-order perturbation theory is exact."]
        elif kind == "quadratic":
            e1 = strength * (ell ** 2) * (n + 0.5)
            e2 = -((strength ** 2) * (ell ** 4) / (2.0 * hbar * omega)) * (n + 0.5)
            notes = ["H' = lambda * x^2; converges for |2*lambda| < m*omega^2."]
        elif kind == "quartic":
            e1 = 0.75 * strength * (ell ** 4) * (2 * n * n + 2 * n + 1)
            e2 = -((strength ** 2) * (ell ** 8) / (8.0 * hbar * omega)) * (34 * n ** 3 + 51 * n ** 2 + 59 * n + 21)
            notes = ["H' = lambda * x^4; asymptotic series with zero radius of convergence."]
        else:
            raise ValueError(f"Unsupported perturbative QHO kind: '{kind}'.")

        return ReferenceBenchmarkRecord(
            model_name=f"perturbative_harmonic_oscillator_{kind}",
            parameters={"n": n, "kind": kind, "strength": strength, "mass": mass, "omega": omega, "hbar": hbar},
            assumptions=notes,
            boundary_conditions="Unbounded 1D harmonic oscillator eigenbasis",
            reference_data={"E0": e0, "E1": e1, "E2": e2, "E_approx_2nd": e0 + e1 + e2}
        )

    def bell_state(self, label: Literal["phi+", "phi-", "psi+", "psi-"] = "phi+") -> ReferenceBenchmarkRecord:
        """Exact analytical Bell-state ket, density matrix, Schmidt spectrum, and entropy."""
        inv_s2 = 1.0 / math.sqrt(2.0)
        kets = {
            "phi+": np.array([inv_s2, 0.0, 0.0, inv_s2], dtype=np.complex128),
            "phi-": np.array([inv_s2, 0.0, 0.0, -inv_s2], dtype=np.complex128),
            "psi+": np.array([0.0, inv_s2, inv_s2, 0.0], dtype=np.complex128),
            "psi-": np.array([0.0, inv_s2, -inv_s2, 0.0], dtype=np.complex128)
        }
        if label not in kets:
            raise ValueError(f"Unknown Bell state '{label}'.")
        ket = kets[label]
        rho = np.outer(ket, np.conj(ket))
        return ReferenceBenchmarkRecord(
            model_name=f"bell_state_{label}",
            parameters={"label": label},
            assumptions=["Two-qubit composite Hilbert space C^2 (x) C^2"],
            boundary_conditions="Finite-dimensional computational basis",
            reference_data={
                "ket": ket,
                "density_matrix": rho,
                "reduced_density_matrix": 0.5 * np.eye(2, dtype=np.complex128),
                "schmidt_coefficients": np.array([inv_s2, inv_s2]),
                "entanglement_entropy_bits": 1.0,
                "purity": 1.0
            }
        )

    def thermal_harmonic_oscillator(
        self,
        temperature: float,
        omega: float = 1.0,
        hbar: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ) -> ReferenceBenchmarkRecord:
        """Exact analytical canonical thermodynamics of the 1D Quantum Harmonic Oscillator."""
        model = QuantumOscillatorThermalModel(omega=omega, hbar=hbar, unit_system=unit_system)
        props = model.analytical_properties(temperature)
        return ReferenceBenchmarkRecord(
            model_name="thermal_harmonic_oscillator",
            parameters={"temperature": temperature, "omega": omega, "hbar": hbar, "unit_system": unit_system},
            assumptions=["Exact infinite-spectrum canonical sum E_n = hbar*omega*(n + 1/2)"],
            boundary_conditions="Canonical thermal equilibrium at temperature T",
            reference_data=props
        )
