"""
Numerical Radial Solver Integration & Analytical-vs-Numerical Validation (Milestone 33).

Directly reuses Milestone 30 (`RadialGridManager`, `RadialEigenvalueSolver`,
`RadialSolverConfig`, `CoulombRadialPotential`) with reduced radial formulation
u(r) = r R(r), integral |u(r)|^2 dr = 1 (no extra r^2 factor), origin regularity
u(0) = 0, and explicit finite-domain truncation tail diagnostics P(r > r_max).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from schrodinger.radial.grid import RadialGrid, RadialGridManager
from schrodinger.radial.solvers import (
    RadialDiscretization,
    RadialEigenvalueSolver,
    RadialSolverConfig
)
from .energies import HydrogenEnergyEngine
from .foundation import HydrogenPhysicsConstants, create_hydrogen_coulomb_potential
from .orbitals import HydrogenProbabilityAnalyzer
from .quantum_numbers import HydrogenQuantumNumbers
from .wavefunctions import HydrogenRadialWavefunction


@dataclass(frozen=True)
class NumericalHydrogenComparison:
    """Comparison between Milestone 30 numerical radial solution and exact analytical hydrogen state."""
    qn: HydrogenQuantumNumbers
    Z: int
    r_max: float
    num_points: int
    discretization: str
    analytical_energy: float
    numerical_energy: float
    abs_energy_error: float
    rel_energy_error: float
    wavefunction_overlap: float          # |<u_num | u_exact>| on [0, r_max]
    wavefunction_l2_error: float         # sqrt(integral_0^{r_max} |u_num - u_exact|^2 dr)
    numerical_norm: float
    numerical_residual: float
    finite_domain_tail_probability: float  # Analytical P(r > r_max) measuring truncation error
    energy_unit: str
    length_unit: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.qn.subshell_label,
            "r_max": self.r_max,
            "num_points": self.num_points,
            "discretization": self.discretization,
            "E_analytical": self.analytical_energy,
            "E_numerical": self.numerical_energy,
            "abs_error": self.abs_energy_error,
            "rel_error": self.rel_energy_error,
            "overlap": self.wavefunction_overlap,
            "l2_error": self.wavefunction_l2_error,
            "tail_P_gt_rmax": self.finite_domain_tail_probability
        }


@dataclass(frozen=True)
class HydrogenConvergencePoint:
    """Single grid resolution sample in a radial mesh refinement study."""
    num_points: int
    num_free_dofs: int
    abs_energy_error: float
    rel_energy_error: float
    wavefunction_overlap: float
    residual: float


@dataclass(frozen=True)
class HydrogenConvergenceStudy:
    """Multi-resolution convergence study verifying monotone improvement under radial refinement."""
    qn: HydrogenQuantumNumbers
    r_max: float
    discretization: str
    points: Tuple[HydrogenConvergencePoint, ...]
    monotone_energy_improvement: bool
    final_rel_energy_error: float


class HydrogenNumericalValidator:
    """Integrates Milestone 30 radial solvers with analytical hydrogen states."""

    @staticmethod
    def recommended_r_max(n: int, constants: HydrogenPhysicsConstants) -> float:
        """Heuristic outer radius r_max ensuring negligible finite-domain truncation for shell n."""
        # Tail decays as exp(-Z r / (n a_mu)); r_max ~ (12 n^2 + 30 n) * a_mu / Z gives tail < 1e-10
        return (12.0 * (n ** 2) + 30.0 * n) * constants.bohr_radius_mu / float(constants.Z)

    @classmethod
    def compare_state(
        cls,
        qn: HydrogenQuantumNumbers,
        constants: HydrogenPhysicsConstants,
        r_max: Optional[float] = None,
        num_points: int = 90,
        grid_power: float = 2.4,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> NumericalHydrogenComparison:
        r_lim = float(r_max) if r_max is not None else cls.recommended_r_max(qn.n, constants)
        pot = create_hydrogen_coulomb_potential(constants)
        grid: RadialGrid = RadialGridManager.power_graded(r_max=r_lim, num_points=num_points, power=grid_power)

        n_r = qn.n_r
        e_exact = HydrogenEnergyEngine(constants).energy(qn.n, unit="native")
        radial_unit: Literal["dimensionless", "si"] = "si" if constants.unit_system == "si" else "dimensionless"
        # Use scale-invariant dense solver for moderate DOF counts (critical for SI energies ~ 1e-18 J)
        solver_mode: Literal["auto", "dense", "sparse_shift_invert"] = "dense" if num_points <= 150 else "auto"
        shift_val = (1.5 * e_exact) if constants.unit_system == "si" else None

        cfg = RadialSolverConfig(
            num_eigenvalues=n_r + 1,
            discretization=discretization,
            fem_order=fem_order,
            solver_mode=solver_mode,
            shift=shift_val
        )
        res = RadialEigenvalueSolver(cfg).solve(
            radial_grid=grid,
            potential=pot,
            l=qn.l,
            mass=constants.effective_mass,
            unit_system=radial_unit,
            hbar=constants.hbar
        )

        wf_num = res.wavefunctions[n_r]
        e_num = float(wf_num.energy)
        wf_exact = HydrogenRadialWavefunction(qn, constants)

        # Evaluate both u_num(r) and u_exact(r) on a fine probe grid on [0, r_lim]
        r_probe = np.linspace(0.0, r_lim, 1200)
        u_num = np.real(wf_num.evaluate_u(r_probe))
        u_ex = np.asarray(wf_exact.evaluate_u(r_probe), dtype=np.float64)

        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        overlap_signed = float(trapz_fn(u_num * u_ex, r_probe))
        if overlap_signed < 0.0:
            u_num = -u_num
            overlap_signed = -overlap_signed
        l2_err = math.sqrt(max(0.0, float(trapz_fn((u_num - u_ex) ** 2, r_probe))))
        tail_prob = HydrogenProbabilityAnalyzer.probability_between(wf_exact, r_lim, math.inf)

        abs_e = abs(e_num - e_exact)
        rel_e = abs_e / abs(e_exact)

        return NumericalHydrogenComparison(
            qn=qn,
            Z=constants.Z,
            r_max=r_lim,
            num_points=num_points,
            discretization=res.discretization,
            analytical_energy=e_exact,
            numerical_energy=e_num,
            abs_energy_error=abs_e,
            rel_energy_error=rel_e,
            wavefunction_overlap=min(1.0, overlap_signed),
            wavefunction_l2_error=l2_err,
            numerical_norm=wf_num.norm,
            numerical_residual=wf_num.residual,
            finite_domain_tail_probability=tail_prob,
            energy_unit=constants.energy_unit_label,
            length_unit=constants.length_unit_label
        )

    @classmethod
    def convergence_study(
        cls,
        qn: HydrogenQuantumNumbers,
        constants: HydrogenPhysicsConstants,
        point_counts: Sequence[int] = (30, 50, 80, 110),
        r_max: Optional[float] = None,
        discretization: RadialDiscretization = "fem",
        fem_order: Literal[1, 2] = 2
    ) -> HydrogenConvergenceStudy:
        r_lim = float(r_max) if r_max is not None else cls.recommended_r_max(qn.n, constants)
        pts: List[HydrogenConvergencePoint] = []
        for n_p in point_counts:
            cmp = cls.compare_state(
                qn=qn, constants=constants, r_max=r_lim,
                num_points=int(n_p), discretization=discretization, fem_order=fem_order
            )
            n_dofs = (fem_order * (int(n_p) - 1) - 1) if discretization == "fem" else (int(n_p) - 2)
            pts.append(HydrogenConvergencePoint(
                num_points=int(n_p),
                num_free_dofs=n_dofs,
                abs_energy_error=cmp.abs_energy_error,
                rel_energy_error=cmp.rel_energy_error,
                wavefunction_overlap=cmp.wavefunction_overlap,
                residual=cmp.numerical_residual
            ))

        errs = [p.abs_energy_error for p in pts]
        monotone = all(errs[i + 1] <= errs[i] + 1e-12 for i in range(len(errs) - 1))
        return HydrogenConvergenceStudy(
            qn=qn,
            r_max=r_lim,
            discretization=f"{discretization}_p{fem_order}" if discretization == "fem" else discretization,
            points=tuple(pts),
            monotone_energy_improvement=monotone,
            final_rel_energy_error=pts[-1].rel_energy_error
        )
