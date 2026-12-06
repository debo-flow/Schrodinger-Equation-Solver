"""
Individual Leading-Order Fine Structure Interaction Terms (Milestone 34).

1. Spin-Orbit Interaction (with Thomas precession factor 1/2):
       H_SO = (1 / (2 * mu^2 * c^2 * r)) * (dV/dr) * (L . S)
            = (Z * e^2 / (8 * pi * eps_0 * mu^2 * c^2 * r^3)) * (L . S)
   - Vanishes identically for l = 0 (since L|l=0> = 0), while <1/r^3> itself
     strictly raises InvalidPhysicalParameterError for l = 0 via Milestone 33.

2. Relativistic Kinetic Energy Correction:
       H_rel = -p^4 / (8 * mu^3 * c^2)
   - Avoids unstable 4th-order spatial derivatives by using the exact operator
     identity p^2 |Psi_n> = 2 * mu * (E_n - V) |Psi_n>:
       <H_rel> = -(1 / (2 * mu * c^2)) * <(E_n - V(r))^2>.

3. Darwin Term (Zitterbewegung smearing of the Coulomb potential):
       H_D = (hbar^2 / (8 * mu^2 * c^2)) * Laplacian(V)
   - Uses the exact distributional identity Laplacian(1/r) = -4 * pi * delta^3(r):
       <H_D> = (pi * hbar^2 * Z * k_e / (2 * mu^2 * c^2)) * |Psi_{n,0,0}(0)|^2
   - Nonzero ONLY for s-states (l = 0); vanishes identically for all l > 0.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np
from scipy.integrate import quad

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.hydrogen.energies import HydrogenEnergyEngine
from schrodinger.hydrogen.observables import HydrogenObservablesEngine
from schrodinger.hydrogen.quantum_numbers import HydrogenQuantumNumbers
from schrodinger.hydrogen.wavefunctions import HydrogenRadialWavefunction
from schrodinger.spin.hamiltonian import SpinHamiltonian
from schrodinger.spin.operators import AngularMomentumOperator
from .angular import FineStructureQuantumNumbers, TotalAngularMomentumCoupling
from .constants import FineStructureConstants


@dataclass(frozen=True)
class SpinOrbitTermResult:
    """First-order spin-orbit energy shift and radial coupling strength xi_{nl}."""
    qn: FineStructureQuantumNumbers
    xi_nl: float                             # Radial coupling constant xi_{nl} (0.0 for l = 0)
    expectation_inv_r3: Optional[float]      # None when l = 0 (divergent radial integral)
    l_dot_s_over_hbar2: float
    energy_shift: float
    energy_shift_ev: float
    vanishes_for_l0: bool


class SpinOrbitInteraction:
    """Spin-orbit interaction operator H_SO and first-order hydrogenic matrix elements."""

    @staticmethod
    def radial_coupling_xi(n: int, l: int, constants: FineStructureConstants) -> Tuple[float, Optional[float]]:
        """
        Computes radial spin-orbit coupling constant:
            xi_{nl} = (Z * k_e * hbar^2 / (2 * mu^2 * c^2)) * <1 / r^3>_{nl}
                    = (mu * c^2 * (Z * alpha)^4) / [2 * n^3 * l * (l + 1/2) * (l + 1)]   for l >= 1.
        For l = 0, returns (0.0, None) because L . S annihilates s-states identically
        while <1/r^3> itself is mathematically divergent at r = 0.
        """
        HydrogenQuantumNumbers(n=n, l=l, m_l=0)
        if int(l) == 0:
            return 0.0, None
        if constants.alpha == 0.0:
            inv_r3 = HydrogenObservablesEngine.expectation_inv_r3(
                HydrogenQuantumNumbers(n=n, l=l, m_l=0), constants.hydrogen
            )
            return 0.0, inv_r3

        hqn = HydrogenQuantumNumbers(n=n, l=l, m_l=0)
        inv_r3 = HydrogenObservablesEngine.expectation_inv_r3(hqn, constants.hydrogen)
        # Exact identity: (Z * coupling * hbar^2) / (2 * mu^2 * c^2) * <1/r^3>
        # = fine_structure_scale(n) / (l * (l + 0.5) * (l + 1))
        lf = float(l)
        xi = constants.fine_structure_scale(n) / (lf * (lf + 0.5) * (lf + 1.0))
        return float(xi), float(inv_r3)

    @classmethod
    def build_operator(
        cls,
        n: int,
        l: int,
        constants: FineStructureConstants,
        coupling: Optional[TotalAngularMomentumCoupling] = None
    ) -> Tuple[SpinHamiltonian, float]:
        """
        Constructs the Hermitian spin-orbit Hamiltonian H_SO = (xi_{nl} / hbar^2) * (L . S)
        within the (n, l) subshell space H_l (x) H_{1/2}.
        For l = 0, returns the exact 2x2 zero operator.
        """
        cpl = coupling if coupling is not None else TotalAngularMomentumCoupling(l=l, hbar=constants.hbar)
        xi_nl, _ = cls.radial_coupling_xi(n=n, l=l, constants=constants)
        op: AngularMomentumOperator = (xi_nl / (constants.hbar ** 2)) * cpl.L_dot_S
        op.name = f"H_SO(n={n},l={l})"
        labels = tuple(lbl.format_ket() for lbl in cpl.system.uncoupled_labels)
        return SpinHamiltonian(op, name=op.name, basis_labels=labels, hbar=constants.hbar), xi_nl

    @classmethod
    def first_order_shift(
        cls,
        qn: FineStructureQuantumNumbers,
        constants: FineStructureConstants
    ) -> SpinOrbitTermResult:
        """Exact first-order spin-orbit correction <n, l, j, m_j | H_SO | n, l, j, m_j>."""
        xi_nl, inv_r3 = cls.radial_coupling_xi(qn.n, qn.l, constants)
        lds = qn.l_dot_s_eigenvalue_hbar2
        shift = 0.0 if qn.l == 0 else (xi_nl * lds)
        return SpinOrbitTermResult(
            qn=qn,
            xi_nl=xi_nl,
            expectation_inv_r3=inv_r3,
            l_dot_s_over_hbar2=lds,
            energy_shift=float(shift),
            energy_shift_ev=constants.energy_to_ev(shift),
            vanishes_for_l0=(qn.l == 0)
        )


@dataclass(frozen=True)
class RelativisticTermResult:
    """First-order relativistic kinetic energy correction <H_rel> = -<p^4> / (8 mu^3 c^2)."""
    qn: FineStructureQuantumNumbers
    energy_shift: float
    energy_shift_ev: float
    numerical_quadrature_shift: Optional[float]
    relative_quadrature_error: Optional[float]


class RelativisticKineticCorrection:
    """
    Leading relativistic kinetic perturbation H_rel = -p^4 / (8 * mu^3 * c^2)
    from E = sqrt(p^2 c^2 + mu^2 c^4) - mu c^2 = p^2/(2 mu) - p^4/(8 mu^3 c^2) + ...
    """

    @staticmethod
    def first_order_shift_analytical(
        qn: FineStructureQuantumNumbers,
        constants: FineStructureConstants
    ) -> float:
        """
        Exact analytical first-order correction:
            Delta E_rel(n, l) = (mu * c^2 * (Z * alpha)^4 / (2 * n^3)) * [3 / (4 * n) - 1 / (l + 1/2)].
        """
        if constants.alpha == 0.0:
            return 0.0
        scale = constants.fine_structure_scale(qn.n)
        return float(scale * (3.0 / (4.0 * float(qn.n)) - 1.0 / (float(qn.l) + 0.5)))

    @staticmethod
    def first_order_shift_quadrature(
        qn: FineStructureQuantumNumbers,
        constants: FineStructureConstants
    ) -> float:
        """
        Numerically evaluates <H_rel> = -(1 / (2 * mu * c^2)) * <(E_n - V(r))^2>
        using adaptive Gauss-Kronrod quadrature on the analytical radial wavefunction,
        completely avoiding unstable 4th-order spatial derivatives.
        """
        if constants.alpha == 0.0:
            return 0.0
        e_n = HydrogenEnergyEngine(constants.hydrogen).energy(qn.n, unit="native")
        rwf = HydrogenRadialWavefunction(qn.to_hydrogen_qn(), constants.hydrogen)
        k_coul = constants.hydrogen.coulomb_coupling
        a_scale = 1.0 / rwf.rho_scale

        def _integrand_rho(rho: float) -> float:
            if rho <= 1e-15:
                return 0.0
            r_val = rho * a_scale
            u_val = float(rwf.evaluate_u(r_val))
            t_local = e_n + (k_coul / r_val)  # E_n - V(r) = E_n + Z*k_e/r
            return (t_local * t_local) * (u_val * u_val) * a_scale

        val_t2, _ = quad(_integrand_rho, 0.0, np.inf, limit=250, epsabs=1e-11, epsrel=1e-10)
        return float(-val_t2 / (2.0 * constants.rest_energy_mu))

    @classmethod
    def evaluate(
        cls,
        qn: FineStructureQuantumNumbers,
        constants: FineStructureConstants,
        verify_with_quadrature: bool = True
    ) -> RelativisticTermResult:
        e_an = cls.first_order_shift_analytical(qn, constants)
        e_num: Optional[float] = None
        rel_err: Optional[float] = None
        if verify_with_quadrature:
            e_num = cls.first_order_shift_quadrature(qn, constants)
            rel_err = abs(e_num - e_an) / max(abs(e_an), 1e-30) if abs(e_an) > 0.0 else abs(e_num)
        return RelativisticTermResult(
            qn=qn,
            energy_shift=e_an,
            energy_shift_ev=constants.energy_to_ev(e_an),
            numerical_quadrature_shift=e_num,
            relative_quadrature_error=rel_err
        )


@dataclass(frozen=True)
class DarwinTermResult:
    """First-order Coulomb Darwin energy shift."""
    qn: FineStructureQuantumNumbers
    psi_origin_squared: float               # |Psi_{n,l,0}(0)|^2 = |R_{n,0}(0)|^2 / (4*pi) (0 for l > 0)
    energy_shift: float
    energy_shift_ev: float
    vanishes_for_l_gt_0: bool


class DarwinCorrection:
    """
    Coulomb Darwin term H_D = (hbar^2 / (8 * mu^2 * c^2)) * Laplacian(V)
    using the exact distributional identity Laplacian(1/r) = -4 * pi * delta^3(r).
    """

    @staticmethod
    def psi_at_origin_squared(
        qn: FineStructureQuantumNumbers,
        constants: FineStructureConstants
    ) -> float:
        """Exact |Psi_{n,l,m}(0)|^2 = (1 / pi) * (Z / (n * a_mu))^3 for l = 0, and 0.0 for l > 0."""
        if qn.l > 0:
            return 0.0
        rwf = HydrogenRadialWavefunction(qn.to_hydrogen_qn(), constants.hydrogen)
        r0 = float(rwf.evaluate_R(0.0))
        return float((r0 * r0) / (4.0 * math.pi))

    @classmethod
    def evaluate(
        cls,
        qn: FineStructureQuantumNumbers,
        constants: FineStructureConstants
    ) -> DarwinTermResult:
        psi0_sq = cls.psi_at_origin_squared(qn, constants)
        if qn.l > 0 or constants.alpha == 0.0:
            shift = 0.0
        else:
            # Exact: Delta E_D(n, l=0) = mu * c^2 * (Z * alpha)^4 / (2 * n^3)
            # Cross-checked identically via (pi * hbar^2 * Z * k_e / (2 * mu^2 * c^2)) * |Psi(0)|^2
            shift = constants.fine_structure_scale(qn.n)
        return DarwinTermResult(
            qn=qn,
            psi_origin_squared=psi0_sq,
            energy_shift=float(shift),
            energy_shift_ev=constants.energy_to_ev(shift),
            vanishes_for_l_gt_0=(qn.l > 0)
        )
