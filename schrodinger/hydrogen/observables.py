"""
Hydrogen Atom Quantum Observables & Virial Theorem Verification (Milestone 33).

Exact Analytical Coulomb Radial Expectation Values (a_mu = Bohr radius with reduced mass):
  - <r>      = (a_mu / (2 Z)) * [3 n^2 - l(l + 1)]
  - <r^2>    = (a_mu^2 * n^2 / (2 Z^2)) * [5 n^2 + 1 - 3 l(l + 1)]
  - <1/r>    = Z / (a_mu * n^2)
  - <1/r^2>  = Z^2 / [a_mu^2 * n^3 * (l + 1/2)]                 (finite for all l >= 0)
  - <1/r^3>  = Z^3 / [a_mu^3 * n^3 * l * (l + 1/2) * (l + 1)]   (converges ONLY for l >= 1; DIVERGES for l = 0!)
  - General <r^k> converges at r = 0 iff k > -(2*l + 3).

Coulomb Virial Theorem for bound states:
  - <V> = -Z * k_e * <1/r> = 2 * E_n
  - <T> = -E_n
  - <E> = <T> + <V> = E_n
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional
import numpy as np
from scipy.integrate import quad

from schrodinger.exceptions import InvalidPhysicalParameterError
from .energies import HydrogenEnergyEngine
from .foundation import HydrogenPhysicsConstants
from .quantum_numbers import HydrogenQuantumNumbers
from .wavefunctions import HydrogenRadialWavefunction


@dataclass(frozen=True)
class HydrogenObservablesReport:
    """Analytical & numerically cross-checked observables for a hydrogenic eigenstate."""
    qn: HydrogenQuantumNumbers
    Z: int
    expectation_r: float
    expectation_r2: float
    radial_std: float
    expectation_inv_r: float
    expectation_inv_r2: float
    expectation_inv_r3: Optional[float]          # None when l == 0 (integral diverges at r = 0)
    inv_r3_divergent: bool
    expectation_potential: float
    expectation_kinetic: float
    total_energy: float
    virial_residual: float                       # |<T> + E_n| + |<V> - 2 E_n| relative to |E_n|
    expectation_L_squared: float
    expectation_Lz: float
    numerical_r_error: float
    numerical_inv_r_error: float
    length_unit: str
    energy_unit: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.qn.state_label,
            "Z": self.Z,
            "<r>": self.expectation_r,
            "<r^2>": self.expectation_r2,
            "sigma_r": self.radial_std,
            "<1/r>": self.expectation_inv_r,
            "<1/r^2>": self.expectation_inv_r2,
            "<1/r^3>": "DIVERGENT (l=0)" if self.inv_r3_divergent else self.expectation_inv_r3,
            "<T>": self.expectation_kinetic,
            "<V>": self.expectation_potential,
            "E_n": self.total_energy,
            "virial_residual": self.virial_residual,
            "<L^2>": self.expectation_L_squared,
            "<L_z>": self.expectation_Lz,
            "length_unit": self.length_unit,
            "energy_unit": self.energy_unit
        }


class HydrogenObservablesEngine:
    """Computes analytical and quadrature-verified hydrogenic observables with strict divergence guards."""

    @staticmethod
    def _check_moment_convergence(l: int, power: float) -> None:
        """
        Since P_{nl}(r) = r^2 |R_{nl}(r)|^2 ~ r^{2l + 2} as r -> 0,
        integral_0^inf r^power * P_{nl}(r) dr converges iff 2*l + 2 + power > -1  <=>  power > -(2*l + 3).
        """
        min_convergent_power = -(2 * int(l) + 3)
        if not math.isfinite(float(power)):
            raise InvalidPhysicalParameterError(f"Radial moment power must be finite. Got: {power}.")
        if float(power) <= float(min_convergent_power):
            raise InvalidPhysicalParameterError(
                f"Radial expectation value <r^({power})> DIVERGES at r = 0 for l = {l} "
                f"(convergence requires power > -{2 * l + 3} since r^2|R_{{nl}}(r)|^2 ~ r^{2 * l + 2})."
            )

    @classmethod
    def radial_moment_numerical(
        cls,
        radial_wf: HydrogenRadialWavefunction,
        power: float
    ) -> float:
        """Computes <r^power> via adaptive quadrature after strictly verifying convergence at r = 0."""
        cls._check_moment_convergence(radial_wf.l, power)
        p = float(power)
        a_scale = 1.0 / radial_wf.rho_scale

        def _integrand_rho(rho: float) -> float:
            r_val = rho * a_scale
            u_val = float(radial_wf.evaluate_u(r_val))
            return (r_val ** p) * (u_val * u_val) * a_scale

        val, _ = quad(_integrand_rho, 0.0, np.inf, limit=250, epsabs=1e-11, epsrel=1e-10)
        return float(val)

    @staticmethod
    def expectation_r(qn: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants) -> float:
        n, l, z, a = float(qn.n), float(qn.l), float(constants.Z), constants.bohr_radius_mu
        return (a / (2.0 * z)) * (3.0 * n * n - l * (l + 1.0))

    @staticmethod
    def expectation_r2(qn: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants) -> float:
        n, l, z, a = float(qn.n), float(qn.l), float(constants.Z), constants.bohr_radius_mu
        return ((a * a) * (n * n) / (2.0 * z * z)) * (5.0 * n * n + 1.0 - 3.0 * l * (l + 1.0))

    @staticmethod
    def expectation_inv_r(qn: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants) -> float:
        return float(constants.Z) / (constants.bohr_radius_mu * (float(qn.n) ** 2))

    @staticmethod
    def expectation_inv_r2(qn: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants) -> float:
        n, l, z, a = float(qn.n), float(qn.l), float(constants.Z), constants.bohr_radius_mu
        return (z * z) / ((a * a) * (n ** 3) * (l + 0.5))

    @classmethod
    def expectation_inv_r3(cls, qn: HydrogenQuantumNumbers, constants: HydrogenPhysicsConstants) -> float:
        """Exact <1/r^3>; strictly raises InvalidPhysicalParameterError for s-states (l = 0) where it diverges."""
        cls._check_moment_convergence(qn.l, -3.0)
        n, l, z, a = float(qn.n), float(qn.l), float(constants.Z), constants.bohr_radius_mu
        return (z ** 3) / ((a ** 3) * (n ** 3) * l * (l + 0.5) * (l + 1.0))

    @classmethod
    def compute_all(
        cls,
        qn: HydrogenQuantumNumbers,
        constants: HydrogenPhysicsConstants,
        verify_with_quadrature: bool = True
    ) -> HydrogenObservablesReport:
        e_eng = HydrogenEnergyEngine(constants)
        e_n = e_eng.energy(qn.n, unit="native")

        r1 = cls.expectation_r(qn, constants)
        r2 = cls.expectation_r2(qn, constants)
        inv_r = cls.expectation_inv_r(qn, constants)
        inv_r2 = cls.expectation_inv_r2(qn, constants)

        inv_r3_div = (qn.l == 0)
        inv_r3 = None if inv_r3_div else cls.expectation_inv_r3(qn, constants)

        # Potential expectation <V> = -Z * coupling_unit * <1/r>, kinetic <T> = E_n - <V>
        exp_v = -constants.coulomb_coupling * inv_r
        exp_t = e_n - exp_v
        virial_res = (abs(exp_t + e_n) + abs(exp_v - 2.0 * e_n)) / max(abs(e_n), 1e-30)

        num_r_err = 0.0
        num_inv_r_err = 0.0
        if verify_with_quadrature:
            rwf = HydrogenRadialWavefunction(qn, constants)
            r1_num = cls.radial_moment_numerical(rwf, 1.0)
            inv_r_num = cls.radial_moment_numerical(rwf, -1.0)
            num_r_err = abs(r1_num - r1) / max(abs(r1), 1e-30)
            num_inv_r_err = abs(inv_r_num - inv_r) / max(abs(inv_r), 1e-30)

        return HydrogenObservablesReport(
            qn=qn,
            Z=constants.Z,
            expectation_r=r1,
            expectation_r2=r2,
            radial_std=math.sqrt(max(0.0, r2 - r1 * r1)),
            expectation_inv_r=inv_r,
            expectation_inv_r2=inv_r2,
            expectation_inv_r3=inv_r3,
            inv_r3_divergent=inv_r3_div,
            expectation_potential=exp_v,
            expectation_kinetic=exp_t,
            total_energy=e_n,
            virial_residual=virial_res,
            expectation_L_squared=(constants.hbar ** 2) * qn.l * (qn.l + 1),
            expectation_Lz=constants.hbar * qn.m_l,
            numerical_r_error=num_r_err,
            numerical_inv_r_error=num_inv_r_err,
            length_unit=constants.length_unit_label,
            energy_unit=constants.energy_unit_label
        )
