"""
Analytical Reference Formulas, Central-Potential Analyzer, Benchmarks (Hydrogen-Like Atom,
3D Harmonic Oscillator, Spherical Infinite Well, Free Radial Box), and `RadialVerificationEngine`.

Physical & Numerical Conventions:
  - Hydrogen-like atom:
      Atomic units (m = hbar = e = 4*pi*eps0 = 1):  E_n = -Z^2 / (2 n^2) Hartree.
      SI units: E_n = -m_eff * Z^2 * (e^2 / (4*pi*eps0))^2 / (2 * hbar^2 * n^2) [J]
      (E_1 = -13.60569312... eV for infinite nuclear mass; -13.598287... eV with proton reduced mass).
      Principal quantum number n = n_r + l + 1 (n >= l + 1).
  - 3D Isotropic Harmonic Oscillator:
      E_{n_r, l} = hbar * omega * (2 * n_r + l + 3/2),  shell N = 2*n_r + l, degeneracy (N+1)(N+2)/2.
  - Spherical Infinite Potential Well (radius a):
      j_l(k * a) = 0,  E_{n_r, l} = hbar^2 * z_{l, n_r+1}^2 / (2 * m * a^2).
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy import special
from scipy.optimize import brentq

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.spectral.grid import resolve_hbar
from .angular import AngularMomentumState, CentrifugalPotential, SphericalHarmonicEngine
from .grid import RadialGrid, RadialGridManager
from .potentials import (
    COULOMB_KE_E2_SI,
    ELECTRON_MASS_SI,
    JOULE_TO_EV,
    PROTON_MASS_SI,
    CoulombRadialPotential,
    FreeRadialPotential,
    HarmonicOscillator3DRadial,
    RadialPotential,
    SphericalInfiniteWell
)
from .hamiltonian import (
    FullWavefunctionReconstructor,
    RadialPotentialLike,
    RadialWavefunction,
    evaluate_radial_potential
)
from .solvers import (
    RadialEigenvalueResult,
    RadialEigenvalueSolver,
    RadialFEMSolver,
    RadialFDMSolver,
    RadialSolverConfig
)


def hydrogen_reduced_mass_si(nuclear_mass_si: float = PROTON_MASS_SI) -> float:
    """Computes electron-nucleus reduced mass mu = m_e * M / (m_e + M) in kg."""
    return (ELECTRON_MASS_SI * nuclear_mass_si) / (ELECTRON_MASS_SI + nuclear_mass_si)


def exact_hydrogen_energy(
    n: int,
    nuclear_charge: float = 1.0,
    mass: float = 1.0,
    unit_system: Literal["dimensionless", "si"] = "dimensionless",
    hbar: Optional[float] = None,
    return_ev: bool = False
) -> float:
    """
    Exact infinite-domain hydrogen-like energy E_n (n >= 1):
        E_n = -m * (Z * k_e e^2)^2 / (2 * hbar^2 * n^2).
    """
    if not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise InvalidPhysicalParameterError(f"Principal quantum number n must be an integer >= 1. Received: {n}.")
    hb = resolve_hbar(unit_system=unit_system, hbar=hbar)
    coupling = float(nuclear_charge) * (COULOMB_KE_E2_SI if unit_system == "si" else 1.0)
    energy = -(float(mass) * (coupling ** 2)) / (2.0 * (hb ** 2) * (int(n) ** 2))
    if return_ev:
        if unit_system != "si":
            raise InvalidPhysicalParameterError("return_ev=True requires unit_system='si'.")
        return float(energy * JOULE_TO_EV)
    return float(energy)


def exact_hydrogen_radial_wavefunction(
    r: np.ndarray,
    n: int,
    l: int,
    nuclear_charge: float = 1.0,
    bohr_radius: float = 1.0
) -> np.ndarray:
    """
    Exact analytical hydrogen-like radial wavefunction R_{nl}(r) satisfying
    integral_0^inf |R_{nl}(r)|^2 r^2 dr = 1.
    """
    st = AngularMomentumState(l=l)
    if not isinstance(n, (int, np.integer)) or int(n) < st.l + 1:
        raise InvalidPhysicalParameterError(f"Hydrogenic state requires n >= l + 1 (n={n}, l={st.l}).")
    n_int, l_int = int(n), st.l
    r_arr = np.asarray(r, dtype=np.float64)
    rho = (2.0 * float(nuclear_charge) * r_arr) / (n_int * float(bohr_radius))
    pref = math.sqrt(
        ((2.0 * float(nuclear_charge) / (n_int * float(bohr_radius))) ** 3)
        * math.factorial(n_int - l_int - 1)
        / (2.0 * n_int * math.factorial(n_int + l_int))
    )
    lag = special.eval_genlaguerre(n_int - l_int - 1, 2 * l_int + 1, rho)
    return np.asarray(pref * np.exp(-0.5 * rho) * (rho ** l_int) * lag, dtype=np.float64)


def exact_3d_harmonic_oscillator_energy(
    n_r: int,
    l: int,
    omega: float = 1.0,
    hbar: float = 1.0
) -> float:
    """Exact 3D isotropic harmonic oscillator eigenvalue: E_{n_r, l} = hbar * omega * (2*n_r + l + 3/2)."""
    if n_r < 0 or l < 0:
        raise InvalidPhysicalParameterError("n_r and l must be non-negative integers.")
    return float(hbar * omega * (2 * int(n_r) + int(l) + 1.5))


def spherical_bessel_zeros(l: int, num_roots: int) -> np.ndarray:
    """
    Computes the first `num_roots` positive zeros z_{l, 1} < z_{l, 2} < ... of the
    spherical Bessel function j_l(x) via bracket scanning and Brent root-finding (xtol=1e-13).
    """
    st = AngularMomentumState(l=l)
    k = int(num_roots)
    if k < 1:
        raise InvalidPhysicalParameterError("num_roots must be >= 1.")
    if st.l == 0:
        return np.array([(i + 1) * math.pi for i in range(k)], dtype=np.float64)

    roots: List[float] = []
    step = 0.2
    x_left = 1e-3
    f_left = float(special.spherical_jn(st.l, x_left))
    while len(roots) < k:
        x_right = x_left + step
        f_right = float(special.spherical_jn(st.l, x_right))
        if f_left == 0.0:
            roots.append(x_left)
        elif f_left * f_right < 0.0:
            root = float(brentq(lambda z: float(special.spherical_jn(st.l, z)), x_left, x_right, xtol=1e-13, rtol=1e-13))
            roots.append(root)
        x_left, f_left = x_right, f_right
    return np.asarray(roots, dtype=np.float64)


def exact_spherical_infinite_well_energies(
    radius: float,
    l: int,
    num_states: int,
    mass: float = 1.0,
    hbar: float = 1.0
) -> np.ndarray:
    """Exact spherical infinite well eigenvalues E_{n_r, l} = hbar^2 * z_{l, n_r+1}^2 / (2 * m * a^2)."""
    zeros = spherical_bessel_zeros(l=l, num_roots=num_states)
    return ((hbar ** 2) * (zeros ** 2)) / (2.0 * float(mass) * (float(radius) ** 2))


@dataclass
class EffectivePotentialProfile:
    """Evaluated central potential, centrifugal barrier, and effective radial potential."""
    r: np.ndarray
    l: int
    v_central: np.ndarray
    v_centrifugal: np.ndarray
    v_effective: np.ndarray
    minimum_v_eff: float
    minimum_r: float


class CentralPotentialAnalyzer:
    """Analyzes central potentials, centrifugal barriers, classical turning points, and bound states."""

    @staticmethod
    def effective_potential_profile(
        radial_grid: RadialGrid,
        potential: RadialPotentialLike,
        l: int = 0,
        mass: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        hbar: Optional[float] = None
    ) -> EffectivePotentialProfile:
        r_pos = radial_grid.r[radial_grid.positive_r_indices].astype(np.float64)
        v_c = evaluate_radial_potential(potential, r_pos)
        v_cent = CentrifugalPotential(l=l, mass=mass, unit_system=unit_system, hbar=hbar).evaluate(r_pos)
        v_eff = v_c + v_cent
        min_idx = int(np.argmin(v_eff))
        return EffectivePotentialProfile(
            r=r_pos,
            l=int(l),
            v_central=v_c,
            v_centrifugal=v_cent,
            v_effective=v_eff,
            minimum_v_eff=float(v_eff[min_idx]),
            minimum_r=float(r_pos[min_idx])
        )

    @staticmethod
    def estimate_classical_turning_points(
        profile: EffectivePotentialProfile,
        energy: float
    ) -> List[float]:
        """
        Estimates radii where V_eff(r) == energy via linear interpolation between sign changes.
        Note: Classical turning points mark where local kinetic energy vanishes; quantum
        wavefunctions tunnel exponentially beyond them into classically forbidden regions.
        """
        diff = profile.v_effective - float(energy)
        turns: List[float] = []
        for i in range(diff.size - 1):
            if diff[i] == 0.0:
                turns.append(float(profile.r[i]))
            elif diff[i] * diff[i + 1] < 0.0:
                frac = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
                turns.append(float(profile.r[i] + frac * (profile.r[i + 1] - profile.r[i])))
        return turns

    @staticmethod
    def identify_bound_states(
        result: RadialEigenvalueResult,
        asymptotic_threshold: float = 0.0
    ) -> List[RadialWavefunction]:
        """Returns eigenstates with energy strictly below the dissociation threshold V(infinity)."""
        return [wf for wf in result.wavefunctions if wf.energy < float(asymptotic_threshold)]


@dataclass
class RadialBenchmarkRecord:
    """Structured result for one Milestone 30 analytical benchmark."""
    name: str
    l_channels: List[int]
    max_abs_energy_error: float
    max_rel_energy_error: float
    max_residual: float
    max_normalization_error: float
    nodes_verified: bool
    passed: bool
    details: Dict[str, Any]


class RadialBenchmarkSuite:
    """Independent analytical benchmarks for Hydrogen, 3D Harmonic Oscillator, and Spherical Infinite Well."""

    @staticmethod
    def benchmark_hydrogen_atom(r_max: float = 45.0, num_points: int = 120) -> RadialBenchmarkRecord:
        """
        Hydrogen atom (Z=1, atomic units) on origin-clustered power-graded grid [0, 45] a_0
        using P2 FEM across l = 0 (1s, 2s, 3s), l = 1 (2p, 3p), and l = 2 (3d).
        Distinguishes finite-domain numerical approximation from infinite-domain analytical E_n = -1/(2n^2).
        """
        pot = CoulombRadialPotential(nuclear_charge=1.0, unit_system="dimensionless")
        grid = RadialGridManager.power_graded(r_max=r_max, num_points=num_points, power=2.5)
        solver = RadialEigenvalueSolver(RadialSolverConfig(num_eigenvalues=3, discretization="fem", fem_order=2))

        max_abs, max_rel, max_res, max_norm = 0.0, 0.0, 0.0, 0.0
        nodes_ok = True
        channel_summary: Dict[str, Any] = {}

        for l_val, n_check in ((0, 3), (1, 2), (2, 1)):
            res = solver.solve(grid, pot, l=l_val)
            exact = np.array([exact_hydrogen_energy(n_r + l_val + 1, nuclear_charge=1.0) for n_r in range(n_check)])
            num = res.energies[:n_check]
            abs_e = np.abs(num - exact)
            rel_e = abs_e / np.abs(exact)
            max_abs = max(max_abs, float(np.max(abs_e)))
            max_rel = max(max_rel, float(np.max(rel_e)))
            max_res = max(max_res, res.max_residual)
            max_norm = max(max_norm, res.max_normalization_error)
            for n_r in range(n_check):
                if res.wavefunctions[n_r].count_radial_nodes() != n_r:
                    nodes_ok = False
            channel_summary[f"l={l_val}"] = {"numerical": num.tolist(), "analytical": exact.tolist()}

        # Verify 1s physical radial wavefunction R_10(r) against exact 2 * exp(-r)
        wf_1s = solver.solve(grid, pot, l=0).wavefunctions[0]
        r_probe = np.linspace(0.0, 12.0, 200)
        r_exact = exact_hydrogen_radial_wavefunction(r_probe, n=1, l=0)
        wf_err_1s = float(np.max(np.abs(wf_1s.evaluate_R(r_probe) - r_exact)))

        # SI reduced-mass reference note (analytical comparison)
        e1_inf_ev = exact_hydrogen_energy(1, 1.0, ELECTRON_MASS_SI, unit_system="si", return_ev=True)
        e1_red_ev = exact_hydrogen_energy(1, 1.0, hydrogen_reduced_mass_si(), unit_system="si", return_ev=True)

        passed = bool(max_rel < 1e-4 and wf_err_1s < 5e-3 and nodes_ok and max_norm < 1e-10)
        return RadialBenchmarkRecord(
            name="Hydrogen-Like Atom (Z=1, Atomic Units, Finite Domain r_max=45 a_0)",
            l_channels=[0, 1, 2],
            max_abs_energy_error=max_abs,
            max_rel_energy_error=max_rel,
            max_residual=max_res,
            max_normalization_error=max_norm,
            nodes_verified=nodes_ok,
            passed=passed,
            details={
                "channels": channel_summary,
                "max_R10_error": wf_err_1s,
                "E1_SI_inf_nuclear_mass_eV": e1_inf_ev,
                "E1_SI_reduced_mass_eV": e1_red_ev,
                "domain_note": f"Finite domain [0, {r_max}] a_0 approximates infinite-domain bound states up to n=3."
            }
        )

    @staticmethod
    def benchmark_3d_harmonic_oscillator(r_max: float = 9.0, num_points: int = 80) -> RadialBenchmarkRecord:
        """3D Isotropic Harmonic Oscillator V(r) = 0.5 r^2 vs E_{n_r, l} = 2 n_r + l + 3/2."""
        pot = HarmonicOscillator3DRadial(mass=1.0, omega=1.0)
        grid = RadialGridManager.uniform(r_max=r_max, num_points=num_points)
        solver = RadialEigenvalueSolver(RadialSolverConfig(num_eigenvalues=3, discretization="fem", fem_order=2))

        max_abs, max_rel, max_res, max_norm = 0.0, 0.0, 0.0, 0.0
        nodes_ok = True
        shells: Dict[str, Any] = {}
        for l_val in (0, 1, 2):
            res = solver.solve(grid, pot, l=l_val)
            exact = np.array([exact_3d_harmonic_oscillator_energy(nr, l_val) for nr in range(3)])
            abs_e = np.abs(res.energies - exact)
            rel_e = abs_e / exact
            max_abs = max(max_abs, float(np.max(abs_e)))
            max_rel = max(max_rel, float(np.max(rel_e)))
            max_res = max(max_res, res.max_residual)
            max_norm = max(max_norm, res.max_normalization_error)
            for nr in range(3):
                if res.wavefunctions[nr].count_radial_nodes() != nr:
                    nodes_ok = False
            shells[f"l={l_val}"] = {"numerical": res.energies.tolist(), "analytical": exact.tolist()}

        passed = bool(max_abs < 1e-4 and nodes_ok and max_norm < 1e-10)
        return RadialBenchmarkRecord(
            name="3D Isotropic Harmonic Oscillator (P2 FEM, l=0,1,2)",
            l_channels=[0, 1, 2],
            max_abs_energy_error=max_abs,
            max_rel_energy_error=max_rel,
            max_residual=max_res,
            max_normalization_error=max_norm,
            nodes_verified=nodes_ok,
            passed=passed,
            details={"channels": shells}
        )

    @staticmethod
    def benchmark_spherical_infinite_well(radius: float = 1.0, num_points: int = 60) -> RadialBenchmarkRecord:
        """Spherical Infinite Well [0, a] vs exact spherical Bessel roots j_l(k a) = 0 (FEM & FDM)."""
        pot = SphericalInfiniteWell(radius=radius)
        grid = RadialGridManager.uniform(r_max=radius, num_points=num_points)
        fem_solver = RadialEigenvalueSolver(RadialSolverConfig(num_eigenvalues=3, discretization="fem", fem_order=2))
        fdm_solver = RadialEigenvalueSolver(RadialSolverConfig(num_eigenvalues=3, discretization="fdm"))

        max_abs, max_rel, max_res, max_norm = 0.0, 0.0, 0.0, 0.0
        nodes_ok = True
        comparison: Dict[str, Any] = {}

        for l_val in (0, 1, 2):
            exact = exact_spherical_infinite_well_energies(radius, l_val, num_states=3)
            r_fem = fem_solver.solve(grid, pot, l=l_val)
            r_fdm = fdm_solver.solve(grid, pot, l=l_val)
            abs_e = np.abs(r_fem.energies - exact)
            rel_e = abs_e / exact
            max_abs = max(max_abs, float(np.max(abs_e)))
            max_rel = max(max_rel, float(np.max(rel_e)))
            max_res = max(max_res, r_fem.max_residual)
            max_norm = max(max_norm, r_fem.max_normalization_error)
            for nr in range(3):
                if r_fem.wavefunctions[nr].count_radial_nodes() != nr:
                    nodes_ok = False
            comparison[f"l={l_val}"] = {
                "bessel_exact": exact.tolist(),
                "fem_p2": r_fem.energies.tolist(),
                "fdm_2nd": r_fdm.energies.tolist()
            }

        passed = bool(max_rel < 1e-4 and nodes_ok and max_norm < 1e-10)
        return RadialBenchmarkRecord(
            name="Spherical Infinite Well (Exact Spherical Bessel Roots, l=0,1,2)",
            l_channels=[0, 1, 2],
            max_abs_energy_error=max_abs,
            max_rel_energy_error=max_rel,
            max_residual=max_res,
            max_normalization_error=max_norm,
            nodes_verified=nodes_ok,
            passed=passed,
            details={"channels": comparison}
        )

    @classmethod
    def run_all(cls) -> Dict[str, Any]:
        recs = [
            cls.benchmark_hydrogen_atom(),
            cls.benchmark_3d_harmonic_oscillator(),
            cls.benchmark_spherical_infinite_well()
        ]
        passed = sum(1 for r in recs if r.passed)
        return {
            "total": len(recs),
            "passed": passed,
            "all_passed": (passed == len(recs)),
            "benchmarks": [asdict(r) for r in recs]
        }


@dataclass
class RadialVerificationReport:
    """Complete numerical verification record for a radial quantum solution."""
    passed: bool
    l: int
    hermiticity_error: float
    max_residual: float
    max_radial_norm_error: float
    max_full_3d_norm_error: float
    spherical_harmonic_norm_error: float
    spherical_harmonic_ortho_error: float
    origin_regularity_ok: bool
    radial_nodes_ok: bool
    checks: Dict[str, bool]


class RadialVerificationEngine:
    """Validates Hermiticity, residuals, radial & 3D normalization, Y_l^m orthonormality, and regularity."""

    @staticmethod
    def verify(
        result: RadialEigenvalueResult,
        m_test: int = 0,
        residual_tolerance: float = 1e-6,
        norm_tolerance: float = 1e-8
    ) -> RadialVerificationReport:
        st = AngularMomentumState(l=result.l, m=m_test)

        # Origin regularity: u(0) == 0, R(0) finite for l=0 and R(0) == 0 for l >= 1
        origin_ok = True
        nodes_ok = True
        max_3d_err = 0.0

        for idx, wf in enumerate(result.wavefunctions):
            if abs(wf.u_values[0]) > 1e-12:
                origin_ok = False
            r0 = wf.R[0]
            if not np.isfinite(r0) or (result.l >= 1 and abs(r0) > 1e-12):
                origin_ok = False
            if wf.count_radial_nodes() != idx:
                nodes_ok = False
            full3d = FullWavefunctionReconstructor.reconstruct(wf, m=st.m)
            _, err3d = full3d.verify_3d_normalization()
            max_3d_err = max(max_3d_err, err3d)

        # Spherical harmonic norm and orthogonality against a distinct harmonic
        y_self = SphericalHarmonicEngine.inner_product(st.l, st.m, st.l, st.m)
        y_norm_err = abs(y_self - 1.0)
        y_other = SphericalHarmonicEngine.inner_product(st.l, st.m, st.l + 1, st.m)
        y_ortho_err = abs(y_other)

        checks = {
            "hermiticity": result.hermiticity_error < 1e-10,
            "residuals": result.max_residual < residual_tolerance,
            "radial_normalization": result.max_normalization_error < norm_tolerance,
            "full_3d_normalization": max_3d_err < 1e-6,
            "spherical_harmonic_norm": y_norm_err < 1e-10,
            "spherical_harmonic_orthogonality": y_ortho_err < 1e-10,
            "origin_regularity": origin_ok,
            "radial_node_count": nodes_ok
        }
        return RadialVerificationReport(
            passed=all(checks.values()),
            l=result.l,
            hermiticity_error=result.hermiticity_error,
            max_residual=result.max_residual,
            max_radial_norm_error=result.max_normalization_error,
            max_full_3d_norm_error=float(max_3d_err),
            spherical_harmonic_norm_error=float(y_norm_err),
            spherical_harmonic_ortho_error=float(y_ortho_err),
            origin_regularity_ok=origin_ok,
            radial_nodes_ok=nodes_ok,
            checks=checks
        )
