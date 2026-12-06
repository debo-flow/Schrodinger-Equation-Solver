"""
Degenerate Perturbation Theory & Numerical Radial Fine-Structure Framework (Milestone 34).

Provides:
  1. Perturbative validity diagnostics (Z * alpha << 1, |Delta E_FS / E_n| << 1).
  2. Degenerate perturbation matrix construction and Hermitian diagonalization
     in both:
       - Fixed (n, l) subshell space H_l (x) H_{1/2} (dimension 2*(2l + 1))
       - Full principal shell n degenerate subspace (dimension 2*n^2)
     reusing Milestone 31's `SpinHamiltonian` and `SpinHamiltonianSolver`.
  3. Numerical radial fine-structure evaluation using Milestone 30's radial FEM
     solver (`RadialGridManager`, `RadialEigenvalueSolver`, `CoulombRadialPotential`):
       - Relativistic kinetic term via stable <(E_num - V)^2> quadrature
         (no unstable 4th-order spatial derivatives)
       - Spin-orbit coupling via numerical <1/r^3> for l >= 1 (exact 0 for l = 0,
         never hiding the divergent l = 0 integral)
       - Darwin term for l = 0 via the convergent L'Hôpital boundary limit
         R_{n0}(0) = u'_{n0}(0^+) from the FEM eigenfunction (never an arbitrary
         single-grid-point delta spike)
  4. Multi-resolution radial convergence study against analytical benchmarks.

Scope & Limitations:
  - Evaluates first-order degenerate perturbation theory O((Z*alpha)^4) only.
  - Second-order fine-structure perturbation, full 4-component Dirac spinors,
    QED Lamb shift, and hyperfine structure are outside this milestone's scope.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.hydrogen.energies import HydrogenEnergyEngine
from schrodinger.hydrogen.foundation import create_hydrogen_coulomb_potential
from schrodinger.hydrogen.numerical import HydrogenNumericalValidator
from schrodinger.hydrogen.quantum_numbers import HydrogenQuantumNumbers, orbital_letter
from schrodinger.logging_config import emit_numerical_warning, get_logger
from schrodinger.radial.grid import RadialGridManager
from schrodinger.radial.solvers import (
    RadialDiscretization,
    RadialEigenvalueSolver,
    RadialSolverConfig
)
from schrodinger.spin.hamiltonian import SpinEigenResult, SpinHamiltonian, SpinHamiltonianSolver
from .analytical import AnalyticalFineStructureEngine
from .angular import FineStructureQuantumNumbers, TotalAngularMomentumCoupling
from .constants import FineStructureConstants
from .terms import (
    DarwinCorrection,
    RelativisticKineticCorrection,
    SpinOrbitInteraction
)


_logger = get_logger("fine_structure.perturbation")


@dataclass(frozen=True)
class PerturbationValidityReport:
    """Assesses whether leading-order O((Z*alpha)^4) perturbation theory is reliable."""
    Z: int
    n: int
    z_alpha: float
    estimated_relative_shift: float      # ~ (Z * alpha)^2 / n^2
    estimated_next_order_ratio: float    # ~ (Z * alpha)^2 (O((Z*alpha)^6) / O((Z*alpha)^4))
    is_perturbative_valid: bool
    warning_message: Optional[str] = None


@dataclass(frozen=True)
class DegenerateSubspacePerturbationResult:
    """Diagonalization of W = H_rel + H_SO + H_D inside a degenerate hydrogenic subspace."""
    n: int
    l_filter: Optional[int]              # None for full 2*n^2 shell, integer l for (n, l) subshell
    dimension: int
    unperturbed_energy: float
    perturbation_shifts: np.ndarray
    corrected_energies: np.ndarray
    eigen_result: SpinEigenResult
    basis_labels: Tuple[str, ...]
    hermiticity_error: float
    max_residual: float
    max_analytical_discrepancy: float
    validity: PerturbationValidityReport


@dataclass(frozen=True)
class NumericalFineStructureComparison:
    """Comparison of numerical (Milestone 30 FEM radial) vs. analytical fine-structure shifts."""
    qn: FineStructureQuantumNumbers
    Z: int
    r_max: float
    num_points: int
    discretization: str
    analytical_nonrel_energy: float
    numerical_nonrel_energy: float
    analytical_rel_shift: float
    numerical_rel_shift: float
    analytical_so_shift: float
    numerical_so_shift: float
    analytical_darwin_shift: float
    numerical_darwin_shift: float
    analytical_total_shift: float
    numerical_total_shift: float
    rel_shift_error: float
    so_shift_error: float
    darwin_shift_error: float
    total_shift_rel_error: float
    numerical_inv_r3: Optional[float]    # None for l = 0 (divergent)
    numerical_R0: Optional[float]        # u'(0+) for l = 0; 0.0 for l > 0
    energy_unit: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.qn.spectroscopic_label,
            "num_points": self.num_points,
            "E_nr_analytical": self.analytical_nonrel_energy,
            "E_nr_numerical": self.numerical_nonrel_energy,
            "dE_rel_an": self.analytical_rel_shift,
            "dE_rel_num": self.numerical_rel_shift,
            "dE_SO_an": self.analytical_so_shift,
            "dE_SO_num": self.numerical_so_shift,
            "dE_D_an": self.analytical_darwin_shift,
            "dE_D_num": self.numerical_darwin_shift,
            "dE_tot_an": self.analytical_total_shift,
            "dE_tot_num": self.numerical_total_shift,
            "total_rel_err": self.total_shift_rel_error
        }


class FineStructurePerturbationEngine:
    """Constructs degenerate perturbation matrices and validates numerical radial corrections."""

    @staticmethod
    def check_validity(n: int, constants: FineStructureConstants) -> PerturbationValidityReport:
        HydrogenQuantumNumbers(n=n)
        za = constants.z_alpha
        rel_shift = (za * za) / (float(n) ** 2)
        next_ratio = za * za
        valid = (za < 0.25)
        warn_msg: Optional[str] = None
        if not valid:
            warn_msg = (
                f"Perturbative fine-structure parameter Z*alpha = {za:.3f} >= 0.25 (Z={constants.Z}): "
                "higher-order O((Z*alpha)^6) Dirac corrections exceed ~6% of the leading shift."
            )
            emit_numerical_warning(_logger, warn_msg)
        return PerturbationValidityReport(
            Z=constants.Z,
            n=int(n),
            z_alpha=za,
            estimated_relative_shift=rel_shift,
            estimated_next_order_ratio=next_ratio,
            is_perturbative_valid=valid,
            warning_message=warn_msg
        )

    @classmethod
    def solve_subshell_perturbation(
        cls,
        n: int,
        l: int,
        constants: FineStructureConstants
    ) -> DegenerateSubspacePerturbationResult:
        """
        Builds and diagonalizes W = H_rel + H_SO + H_D inside the 2*(2l+1)-dimensional
        degenerate (n, l) uncoupled basis |l, m_l> (x) |1/2, m_s>.
        """
        HydrogenQuantumNumbers(n=n, l=l, m_l=0)
        validity = cls.check_validity(n, constants)
        e_nr = HydrogenEnergyEngine(constants.hydrogen).energy(n, unit="native")

        cpl = TotalAngularMomentumCoupling(l=l, hbar=constants.hbar)
        dim = cpl.dimension
        h_so, _ = SpinOrbitInteraction.build_operator(n=n, l=l, constants=constants, coupling=cpl)

        qn_ref = FineStructureQuantumNumbers(n=n, l=l, j=Fraction(2 * l + 1, 2))
        d_rel = RelativisticKineticCorrection.first_order_shift_analytical(qn_ref, constants)
        d_dar = DarwinCorrection.evaluate(qn_ref, constants).energy_shift

        w_mat = h_so.to_dense() + (d_rel + d_dar) * np.eye(dim, dtype=np.complex128)
        w_ham = SpinHamiltonian(
            w_mat,
            name=f"W_FS(n={n},l={l})",
            basis_labels=h_so.basis_labels,
            hbar=constants.hbar
        )
        eig = SpinHamiltonianSolver.solve(w_ham)

        # Analytical reference spectrum sorted by energy
        an_eng = AnalyticalFineStructureEngine(constants)
        expected_shifts: List[float] = []
        for j_val in cpl.allowed_j:
            sh = an_eng.combined_shift(n, j_val)
            expected_shifts.extend([sh] * int(2 * j_val + 1))
        expected_arr = np.sort(np.asarray(expected_shifts, dtype=np.float64))
        scale = max(float(np.max(np.abs(expected_arr))), 1e-30)
        disc = float(np.max(np.abs(eig.energies - expected_arr)) / scale) if np.max(np.abs(expected_arr)) > 0.0 else float(np.max(np.abs(eig.energies)))

        return DegenerateSubspacePerturbationResult(
            n=int(n),
            l_filter=int(l),
            dimension=dim,
            unperturbed_energy=e_nr,
            perturbation_shifts=eig.energies,
            corrected_energies=e_nr + eig.energies,
            eigen_result=eig,
            basis_labels=w_ham.basis_labels,
            hermiticity_error=w_ham.hermiticity_error,
            max_residual=eig.max_residual,
            max_analytical_discrepancy=disc,
            validity=validity
        )

    @classmethod
    def solve_shell_perturbation(
        cls,
        n: int,
        constants: FineStructureConstants
    ) -> DegenerateSubspacePerturbationResult:
        """
        Builds and diagonalizes the full 2*n^2 x 2*n^2 degenerate perturbation matrix
        W = H_rel + H_SO + H_D across ALL orbital channels l = 0, ..., n - 1 of principal shell n.
        Because H_rel, H_SO, and H_D all commute with L^2, W is strictly block-diagonal in l
        and yields exact (2j + 1)-fold degenerate (n, l, j) levels with identical E_{n, j}
        for states sharing the same (n, j) (e.g., 2s_{1/2} and 2p_{1/2}).
        """
        HydrogenQuantumNumbers(n=n)
        validity = cls.check_validity(n, constants)
        e_nr = HydrogenEnergyEngine(constants.hydrogen).energy(n, unit="native")
        dim_total = 2 * int(n) * int(n)

        w_full = np.zeros((dim_total, dim_total), dtype=np.complex128)
        all_labels: List[str] = []
        offset = 0
        for lv in range(int(n)):
            sub = cls.solve_subshell_perturbation(n=n, l=lv, constants=constants)
            d_sub = sub.dimension
            sub_mat = sub.eigen_result.energies  # rebuild block directly from subshell W
            cpl = TotalAngularMomentumCoupling(l=lv, hbar=constants.hbar)
            h_so, _ = SpinOrbitInteraction.build_operator(n=n, l=lv, constants=constants, coupling=cpl)
            qn_ref = FineStructureQuantumNumbers(n=n, l=lv, j=Fraction(2 * lv + 1, 2))
            scalar_shift = (
                RelativisticKineticCorrection.first_order_shift_analytical(qn_ref, constants)
                + DarwinCorrection.evaluate(qn_ref, constants).energy_shift
            )
            block = h_so.to_dense() + scalar_shift * np.eye(d_sub, dtype=np.complex128)
            w_full[offset:offset + d_sub, offset:offset + d_sub] = block
            all_labels.extend(f"n={n},l={lv} {lbl}" for lbl in h_so.basis_labels)
            offset += d_sub

        w_ham = SpinHamiltonian(
            w_full,
            name=f"W_FS_shell(n={n})",
            basis_labels=tuple(all_labels),
            hbar=constants.hbar
        )
        eig = SpinHamiltonianSolver.solve(w_ham)

        an_eng = AnalyticalFineStructureEngine(constants)
        shell_rep = an_eng.analyze_shell(n)
        expected_shifts: List[float] = []
        for st in shell_rep.states:
            expected_shifts.extend([st.combined_formula_shift] * st.qn.j_degeneracy)
        expected_arr = np.sort(np.asarray(expected_shifts, dtype=np.float64))
        scale = max(float(np.max(np.abs(expected_arr))), 1e-30)
        disc = float(np.max(np.abs(eig.energies - expected_arr)) / scale) if np.max(np.abs(expected_arr)) > 0.0 else float(np.max(np.abs(eig.energies)))

        return DegenerateSubspacePerturbationResult(
            n=int(n),
            l_filter=None,
            dimension=dim_total,
            unperturbed_energy=e_nr,
            perturbation_shifts=eig.energies,
            corrected_energies=e_nr + eig.energies,
            eigen_result=eig,
            basis_labels=w_ham.basis_labels,
            hermiticity_error=w_ham.hermiticity_error,
            max_residual=eig.max_residual,
            max_analytical_discrepancy=disc,
            validity=validity
        )

    @classmethod
    def compare_numerical_radial(
        cls,
        n: int,
        l: int,
        j: Any,
        constants: FineStructureConstants,
        r_max: Optional[float] = None,
        num_points: int = 100,
        grid_power: float = 2.6,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> NumericalFineStructureComparison:
        """
        Solves the non-relativistic radial Schrödinger equation via Milestone 30's
        radial FEM solver and evaluates numerical first-order relativistic, spin-orbit,
        and Darwin expectation values directly from the numerical radial eigenfunction u_num(r).
        """
        qn = FineStructureQuantumNumbers(n=n, l=l, j=j)
        an_res = AnalyticalFineStructureEngine(constants).evaluate_state(qn.n, qn.l, qn.j)
        r_lim = float(r_max) if r_max is not None else HydrogenNumericalValidator.recommended_r_max(qn.n, constants.hydrogen)

        pot = create_hydrogen_coulomb_potential(constants.hydrogen)
        grid = RadialGridManager.power_graded(r_max=r_lim, num_points=num_points, power=grid_power)
        n_r = qn.n - qn.l - 1
        radial_unit: Literal["dimensionless", "si"] = "si" if constants.unit_system == "si" else "dimensionless"
        solver_mode: Literal["auto", "dense", "sparse_shift_invert"] = "dense" if num_points <= 160 else "auto"
        shift_val = (1.5 * an_res.non_relativistic_energy) if constants.unit_system == "si" else None

        cfg = RadialSolverConfig(
            num_eigenvalues=n_r + 1,
            discretization=discretization,
            fem_order=fem_order,
            solver_mode=solver_mode,
            shift=shift_val
        )
        rad_res = RadialEigenvalueSolver(cfg).solve(
            radial_grid=grid,
            potential=pot,
            l=qn.l,
            mass=constants.effective_mass,
            unit_system=radial_unit,
            hbar=constants.hbar
        )
        wf_num = rad_res.wavefunctions[n_r]
        e_num = float(wf_num.energy)

        # Evaluate radial expectation integrals on Gauss-Legendre points per radial interval
        # (strictly r_q > 0 so singular 1/r, 1/r^2, and 1/r^3 terms are integrated accurately)
        gl_x, gl_w = np.polynomial.legendre.leggauss(5)
        r_verts = grid.r
        k_coul = constants.hydrogen.coulomb_coupling

        int_t2 = 0.0
        int_inv_r3 = 0.0
        for e_idx in range(r_verts.size - 1):
            ra, rb = float(r_verts[e_idx]), float(r_verts[e_idx + 1])
            jac = 0.5 * (rb - ra)
            mid = 0.5 * (ra + rb)
            rq = mid + jac * gl_x
            uq = np.real(wf_num.evaluate_u(rq))
            uq2 = uq * uq
            t_loc = e_num + (k_coul / rq)
            int_t2 += float(np.sum(gl_w * jac * (t_loc * t_loc) * uq2))
            if qn.l >= 1:
                int_inv_r3 += float(np.sum(gl_w * jac * uq2 / (rq ** 3)))

        if constants.alpha == 0.0:
            num_rel = 0.0
            num_so = 0.0
            num_dar = 0.0
            num_inv_r3: Optional[float] = None if qn.l == 0 else float(int_inv_r3)
            num_r0: Optional[float] = float(np.real(wf_num.evaluate_R(0.0))) if qn.l == 0 else 0.0
        else:
            # 1. Relativistic kinetic: <H_rel> = -<(E - V)^2> / (2 * mu * c^2)
            num_rel = float(-int_t2 / (2.0 * constants.rest_energy_mu))

            # 2. Spin-orbit: xi_num = (hbar^2 * Z * k_e / (2 * mu * (mu * c^2))) * <1/r^3>_num for l >= 1
            if qn.l == 0:
                num_inv_r3 = None
                num_so = 0.0
            else:
                num_inv_r3 = float(int_inv_r3)
                xi_num = (constants.hbar ** 2) * k_coul / (2.0 * constants.effective_mass * constants.rest_energy_mu) * num_inv_r3
                num_so = float(xi_num * qn.l_dot_s_eigenvalue_hbar2)

            # 3. Darwin: Delta E_D = (hbar^2 * Z * k_e / (8 * mu * (mu * c^2))) * |R_{n0}(0)|^2 for l = 0
            # Uses the convergent L'Hôpital origin derivative u'(0+) exposed by Milestone 30's RadialWavefunction.evaluate_R(0.0)
            if qn.l == 0:
                num_r0 = float(np.real(wf_num.evaluate_R(0.0)))
                num_dar = float(
                    ((constants.hbar ** 2) * k_coul / (8.0 * constants.effective_mass * constants.rest_energy_mu))
                    * (num_r0 * num_r0)
                )
            else:
                num_r0 = 0.0
                num_dar = 0.0

        num_tot = num_rel + num_so + num_dar
        an_tot = an_res.combined_formula_shift
        tot_rel_err = abs(num_tot - an_tot) / max(abs(an_tot), 1e-30) if abs(an_tot) > 0.0 else abs(num_tot)

        return NumericalFineStructureComparison(
            qn=qn,
            Z=constants.Z,
            r_max=r_lim,
            num_points=num_points,
            discretization=rad_res.discretization,
            analytical_nonrel_energy=an_res.non_relativistic_energy,
            numerical_nonrel_energy=e_num,
            analytical_rel_shift=an_res.relativistic_shift,
            numerical_rel_shift=num_rel,
            analytical_so_shift=an_res.spin_orbit_shift,
            numerical_so_shift=num_so,
            analytical_darwin_shift=an_res.darwin_shift,
            numerical_darwin_shift=num_dar,
            analytical_total_shift=an_tot,
            numerical_total_shift=num_tot,
            rel_shift_error=abs(num_rel - an_res.relativistic_shift),
            so_shift_error=abs(num_so - an_res.spin_orbit_shift),
            darwin_shift_error=abs(num_dar - an_res.darwin_shift),
            total_shift_rel_error=tot_rel_err,
            numerical_inv_r3=num_inv_r3,
            numerical_R0=num_r0,
            energy_unit=constants.energy_unit_label
        )

    @classmethod
    def convergence_study(
        cls,
        n: int,
        l: int,
        j: Any,
        constants: FineStructureConstants,
        point_counts: Sequence[int] = (40, 70, 110),
        r_max: Optional[float] = None,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> Tuple[NumericalFineStructureComparison, ...]:
        """Runs multi-resolution radial refinement to verify convergence of numerical fine-structure shifts."""
        return tuple(
            cls.compare_numerical_radial(
                n=n, l=l, j=j, constants=constants, r_max=r_max,
                num_points=int(np_cnt), discretization=discretization, fem_order=fem_order
            )
            for np_cnt in point_counts
        )
