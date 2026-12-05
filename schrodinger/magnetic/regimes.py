"""
Weak-Field (Landé g_J), Strong-Field (Paschen-Back), and Intermediate-Field
(H_0 + H_SO + H_Z) Zeeman Analysis Engines (Milestone 32).

Validity Regimes:
  - Weak-Field Regime (mu_B * B << |xi|):
      Spin-orbit coupling dominates; J and m_J remain approximate good quantum numbers.
      First-order Zeeman shift:
          Delta E_weak(J, m_J) = mu_B * g_J * m_J * B,
      with general Landé g-factor:
          g_J = g_l * [J(J+1) + L(L+1) - S(S+1)] / [2 J(J+1)]
              + g_s * [J(J+1) + S(S+1) - L(L+1)] / [2 J(J+1)]
      (reduces identically to 1 + [J(J+1) + S(S+1) - L(L+1)] / [2 J(J+1)] when g_l=1, g_s=2).
      J = 0 is handled explicitly (m_J = 0, g_J = 0, Delta E = 0).

  - Strong-Field / Paschen-Back Regime (mu_B * B >> |xi|):
      External magnetic interaction dominates spin-orbit coupling; L and S decouple
      so |L, m_L> (x) |S, m_S> is the appropriate basis:
          Delta E_Z = mu_B * B * (g_l * m_L + g_s * m_S),
          Delta E_SO^(1) = xi * m_L * m_S.

  - Intermediate-Field Regime (mu_B * B ~ |xi|):
      Neither basis is diagonal; exact numerical diagonalization of
      H = H_0 + H_SO + H_Z via Milestone 31's `SpinHamiltonianSolver` is required.
"""

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.logging_config import emit_numerical_warning, get_logger
from schrodinger.spin.coupling import ClebschGordanEngine, CombinedAngularMomentumSystem
from schrodinger.spin.hamiltonian import SpinEigenResult, SpinHamiltonianSolver
from schrodinger.spin.states import (
    QuantumNumberLike,
    QuantumSpinState,
    StateAnalyzer,
    allowed_magnetic_numbers,
    format_half_integer,
    validate_angular_momentum_number
)
from .constants import MagneticConstants, MagneticUnitSystem, get_magnetic_constants
from .field import ExternalMagneticField
from .hamiltonian import ZeemanHamiltonianBuilder
from .moments import TotalMagneticMoment


_logger = get_logger("magnetic.regimes")
FieldOrScalar = Union[ExternalMagneticField, float]


def _resolve_field_strength_and_obj(
    field_input: FieldOrScalar,
    constants: MagneticConstants
) -> Tuple[ExternalMagneticField, float]:
    """Extracts a validated ExternalMagneticField and signed/unsigned scalar B for analytical formulas."""
    if isinstance(field_input, ExternalMagneticField):
        b_eff = field_input.bz if field_input.is_along_z() else field_input.magnitude
        return field_input, float(b_eff)
    b_val = float(field_input)
    if not math.isfinite(b_val):
        raise InvalidPhysicalParameterError(f"Magnetic field strength must be finite. Got: {field_input}.")
    return ExternalMagneticField.along_z(b_val, unit_label=constants.field_unit_label), b_val


def detect_degeneracy_groups(
    energies: np.ndarray,
    rel_tol: float = 1e-7,
    abs_tol: float = 0.0
) -> List[Tuple[float, List[int]]]:
    """Groups level indices whose energies coincide within tolerance; returns (mean_energy, indices)."""
    arr = np.asarray(energies, dtype=np.float64)
    if arr.size == 0:
        return []
    order = np.argsort(arr)
    scale = max(float(np.max(np.abs(arr))), float(np.ptp(arr)), 1e-30)
    tol = max(abs_tol, rel_tol * scale)

    groups: List[Tuple[float, List[int]]] = []
    cur = [int(order[0])]
    for idx in order[1:]:
        idx_i = int(idx)
        if abs(float(arr[idx_i]) - float(arr[cur[0]])) <= tol:
            cur.append(idx_i)
        else:
            groups.append((float(np.mean(arr[cur])), cur))
            cur = [idx_i]
    groups.append((float(np.mean(arr[cur])), cur))
    return groups


def lande_g_factor(
    l: int,
    s: QuantumNumberLike,
    j: QuantumNumberLike,
    g_l: float = 1.0,
    g_s: float = 2.0
) -> float:
    """
    Computes the Landé g-factor g_J for an LS-coupled multiplet (L, S, J):
        g_J = g_l * [J(J+1) + L(L+1) - S(S+1)] / [2 J(J+1)]
            + g_s * [J(J+1) + S(S+1) - L(L+1)] / [2 J(J+1)].

    When g_l = 1 and g_s = 2 (Dirac electron), this equals:
        g_J = 1 + [J(J+1) + S(S+1) - L(L+1)] / [2 J(J+1)].

    For J = 0 (only possible when L == S), returns 0.0 safely without division by zero
    (since m_J = 0 exclusively and the first-order Zeeman shift vanishes identically).
    """
    fl = validate_angular_momentum_number(l, name="l", require_integer=True)
    fs = validate_angular_momentum_number(s, name="s")
    fj = validate_angular_momentum_number(j, name="j")

    allowed_j = ClebschGordanEngine.allowed_total_j(fl, fs)
    if fj not in allowed_j:
        raise InvalidPhysicalParameterError(
            f"J={format_half_integer(fj)} violates triangle selection rule |L-S| <= J <= L+S "
            f"for L={format_half_integer(fl)}, S={format_half_integer(fs)}."
        )
    if fj == 0:
        return 0.0

    lf, sf, jf = float(fl), float(fs), float(fj)
    jj = jf * (jf + 1.0)
    ll = lf * (lf + 1.0)
    ss = sf * (sf + 1.0)
    return float(
        float(g_l) * (jj + ll - ss) / (2.0 * jj)
        + float(g_s) * (jj + ss - ll) / (2.0 * jj)
    )


@dataclass(frozen=True)
class WeakFieldLevel:
    """Single weak-field LS-coupled magnetic sublevel |L, S; J, m_J>."""
    l: int
    s: Fraction
    j: Fraction
    m_j: Fraction
    lande_g: float
    spin_orbit_energy: float
    zeeman_shift: float
    total_energy: float
    label: str


@dataclass(frozen=True)
class WeakFieldZeemanResult:
    """Complete weak-field Zeeman analysis for an (L, S) term."""
    l: int
    s: Fraction
    field: ExternalMagneticField
    constants: MagneticConstants
    unperturbed_energy: float
    spin_orbit_coupling: float
    levels: Tuple[WeakFieldLevel, ...]
    degeneracy_groups: Tuple[Tuple[float, Tuple[int, ...]], ...]
    regime_ratio: Optional[float]      # mu_B * |B| / |xi| when xi != 0
    is_within_weak_regime: bool
    warnings: Tuple[str, ...] = ()

    @property
    def energies(self) -> np.ndarray:
        return np.array([lv.total_energy for lv in self.levels], dtype=np.float64)

    def to_table(self) -> List[Dict[str, Any]]:
        return [
            {
                "label": lv.label,
                "J": format_half_integer(lv.j),
                "m_J": format_half_integer(lv.m_j),
                "g_J": lv.lande_g,
                "E_SO": lv.spin_orbit_energy,
                "Delta_E_Z": lv.zeeman_shift,
                "E_total": lv.total_energy
            }
            for lv in self.levels
        ]


class WeakFieldZeemanAnalyzer:
    """First-order weak-field Zeeman analyzer using Landé g_J and LS coupling."""

    @staticmethod
    def analyze(
        l: int,
        s: QuantumNumberLike,
        field: FieldOrScalar,
        spin_orbit_coupling: float = 0.0,
        unperturbed_energy: float = 0.0,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        j_filter: Optional[QuantumNumberLike] = None
    ) -> WeakFieldZeemanResult:
        c = constants if constants is not None else get_magnetic_constants(
            unit_system=unit_system, g_s=g_s, g_l=g_l
        )
        fl = validate_angular_momentum_number(l, name="l", require_integer=True)
        fs = validate_angular_momentum_number(s, name="s")
        b_obj, b_eff = _resolve_field_strength_and_obj(field, c)
        xi = float(spin_orbit_coupling)
        e0 = float(unperturbed_energy)

        warns: List[str] = []
        ratio: Optional[float] = None
        within_weak = True
        mag_scale = c.bohr_magneton * b_obj.magnitude

        if abs(xi) <= 1e-30:
            if mag_scale > 0.0 and fl > 0 and fs > 0:
                within_weak = False
                msg = (
                    "Weak-field Landé g_J formula applied with spin_orbit_coupling xi = 0: "
                    "without spin-orbit coupling to lock L and S into J, L and S decouple immediately "
                    "for any non-zero magnetic field."
                )
                warns.append(msg)
                emit_numerical_warning(_logger, msg)
        else:
            ratio = mag_scale / abs(xi)
            if ratio > 0.1:
                within_weak = False
                msg = (
                    f"Weak-field approximation may break down: mu_B*|B|/|xi| = {ratio:.3g} > 0.1. "
                    "Use IntermediateFieldSolver for accurate level mixing."
                )
                warns.append(msg)
                emit_numerical_warning(_logger, msg)

        if not b_obj.is_along_z() and not b_obj.is_zero:
            warns.append(
                "Magnetic field is not along z; m_J values represent projections along the field axis n_B = B/|B|."
            )

        allowed_j = ClebschGordanEngine.allowed_total_j(fl, fs)
        if j_filter is not None:
            fj_sel = validate_angular_momentum_number(j_filter, name="j")
            if fj_sel not in allowed_j:
                raise InvalidPhysicalParameterError(
                    f"j_filter={format_half_integer(fj_sel)} is not allowed for L={fl}, S={fs}."
                )
            j_values = (fj_sel,)
        else:
            j_values = allowed_j

        lf, sf = float(fl), float(fs)
        levels: List[WeakFieldLevel] = []
        for fj in j_values:
            jf = float(fj)
            g_j = lande_g_factor(int(fl), fs, fj, g_l=c.g_l, g_s=c.g_s)
            e_so = 0.5 * xi * (jf * (jf + 1.0) - lf * (lf + 1.0) - sf * (sf + 1.0))
            for mj in allowed_magnetic_numbers(fj):
                de_z = c.bohr_magneton * g_j * float(mj) * b_eff
                lbl = f"|J={format_half_integer(fj)}, m_J={format_half_integer(mj)}>"
                levels.append(WeakFieldLevel(
                    l=int(fl),
                    s=fs,
                    j=fj,
                    m_j=mj,
                    lande_g=g_j,
                    spin_orbit_energy=e_so,
                    zeeman_shift=de_z,
                    total_energy=e0 + e_so + de_z,
                    label=lbl
                ))

        levels.sort(key=lambda lv: lv.total_energy)
        groups = tuple(
            (mean_e, tuple(idxs))
            for mean_e, idxs in detect_degeneracy_groups(np.array([lv.total_energy for lv in levels]))
        )
        return WeakFieldZeemanResult(
            l=int(fl),
            s=fs,
            field=b_obj,
            constants=c,
            unperturbed_energy=e0,
            spin_orbit_coupling=xi,
            levels=tuple(levels),
            degeneracy_groups=groups,
            regime_ratio=ratio,
            is_within_weak_regime=within_weak,
            warnings=tuple(warns)
        )


@dataclass(frozen=True)
class StrongFieldLevel:
    """Single strong-field (Paschen-Back) uncoupled sublevel |L, m_L> (x) |S, m_S>."""
    l: int
    m_l: int
    s: Fraction
    m_s: Fraction
    zeeman_shift: float
    first_order_so_shift: float
    total_energy: float
    label: str


@dataclass(frozen=True)
class StrongFieldZeemanResult:
    """Complete strong-field (Paschen-Back) Zeeman analysis in the uncoupled basis."""
    l: int
    s: Fraction
    field: ExternalMagneticField
    constants: MagneticConstants
    unperturbed_energy: float
    spin_orbit_coupling: float
    levels: Tuple[StrongFieldLevel, ...]
    degeneracy_groups: Tuple[Tuple[float, Tuple[int, ...]], ...]
    regime_ratio: Optional[float]      # mu_B * |B| / |xi| when xi != 0
    is_within_strong_regime: bool
    warnings: Tuple[str, ...] = ()

    @property
    def energies(self) -> np.ndarray:
        return np.array([lv.total_energy for lv in self.levels], dtype=np.float64)

    def to_table(self) -> List[Dict[str, Any]]:
        return [
            {
                "label": lv.label,
                "m_L": lv.m_l,
                "m_S": format_half_integer(lv.m_s),
                "Delta_E_Z": lv.zeeman_shift,
                "Delta_E_SO_1st": lv.first_order_so_shift,
                "E_total": lv.total_energy
            }
            for lv in self.levels
        ]


class StrongFieldZeemanAnalyzer:
    """
    Strong-field (Paschen-Back) analyzer in the uncoupled basis |L, m_L> (x) |S, m_S>:
        Delta E_Z      = mu_B * B * (g_l * m_L + g_s * m_S)
        Delta E_SO^(1) = xi * m_L * m_S   (optional first-order perturbation when xi != 0).
    """

    @staticmethod
    def analyze(
        l: int,
        s: QuantumNumberLike,
        field: FieldOrScalar,
        spin_orbit_coupling: float = 0.0,
        unperturbed_energy: float = 0.0,
        include_first_order_so: bool = True,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0
    ) -> StrongFieldZeemanResult:
        c = constants if constants is not None else get_magnetic_constants(
            unit_system=unit_system, g_s=g_s, g_l=g_l
        )
        fl = validate_angular_momentum_number(l, name="l", require_integer=True)
        fs = validate_angular_momentum_number(s, name="s")
        b_obj, b_eff = _resolve_field_strength_and_obj(field, c)
        xi = float(spin_orbit_coupling)
        e0 = float(unperturbed_energy)

        warns: List[str] = []
        ratio: Optional[float] = None
        within_strong = True
        mag_scale = c.bohr_magneton * b_obj.magnitude

        if abs(xi) > 1e-30:
            ratio = mag_scale / abs(xi)
            if ratio < 5.0:
                within_strong = False
                msg = (
                    f"Strong-field (Paschen-Back) approximation may break down: mu_B*|B|/|xi| = {ratio:.3g} < 5.0. "
                    "Use IntermediateFieldSolver for accurate energies."
                )
                warns.append(msg)
                emit_numerical_warning(_logger, msg)

        if not b_obj.is_along_z() and not b_obj.is_zero:
            warns.append(
                "Magnetic field is not along z; m_L and m_S represent projections along the field axis n_B = B/|B|."
            )

        levels: List[StrongFieldLevel] = []
        for ml_frac in allowed_magnetic_numbers(fl):
            ml = int(ml_frac)
            for ms in allowed_magnetic_numbers(fs):
                de_z = c.bohr_magneton * b_eff * (c.g_l * float(ml) + c.g_s * float(ms))
                de_so = (xi * float(ml) * float(ms)) if include_first_order_so else 0.0
                lbl = f"|{int(fl)}, {ml}> (x) |{format_half_integer(fs)}, {format_half_integer(ms)}>"
                levels.append(StrongFieldLevel(
                    l=int(fl),
                    m_l=ml,
                    s=fs,
                    m_s=ms,
                    zeeman_shift=de_z,
                    first_order_so_shift=de_so,
                    total_energy=e0 + de_z + de_so,
                    label=lbl
                ))

        levels.sort(key=lambda lv: lv.total_energy)
        groups = tuple(
            (mean_e, tuple(idxs))
            for mean_e, idxs in detect_degeneracy_groups(np.array([lv.total_energy for lv in levels]))
        )
        return StrongFieldZeemanResult(
            l=int(fl),
            s=fs,
            field=b_obj,
            constants=c,
            unperturbed_energy=e0,
            spin_orbit_coupling=xi,
            levels=tuple(levels),
            degeneracy_groups=groups,
            regime_ratio=ratio,
            is_within_strong_regime=within_strong,
            warnings=tuple(warns)
        )


@dataclass(frozen=True)
class IntermediateFieldStateInfo:
    """Detailed eigenstate breakdown in both uncoupled and coupled angular momentum bases."""
    index: int
    energy: float
    energy_shift_from_e0: float
    residual: float
    state_uncoupled: QuantumSpinState
    state_coupled: QuantumSpinState
    uncoupled_composition: Dict[str, float]
    coupled_composition: Dict[str, float]
    dominant_uncoupled_label: str
    dominant_coupled_label: str
    expectation_lz: float
    expectation_sz: float
    expectation_jz: float
    expectation_j_squared: float
    expectation_magnetic_moment: np.ndarray


@dataclass(frozen=True)
class IntermediateFieldResult:
    """Exact numerical diagonalization result for H = H_0 + H_SO + H_Z."""
    l: int
    s: Fraction
    field: ExternalMagneticField
    constants: MagneticConstants
    unperturbed_energy: float
    spin_orbit_coupling: float
    combined_system: CombinedAngularMomentumSystem
    eigen_result: SpinEigenResult
    states: Tuple[IntermediateFieldStateInfo, ...]
    degeneracy_groups: Tuple[Tuple[float, Tuple[int, ...]], ...]
    weak_field_reference: Optional[WeakFieldZeemanResult] = None
    strong_field_reference: Optional[StrongFieldZeemanResult] = None

    @property
    def energies(self) -> np.ndarray:
        return self.eigen_result.energies

    @property
    def max_residual(self) -> float:
        return self.eigen_result.max_residual

    @property
    def hermiticity_error(self) -> float:
        return self.eigen_result.hermiticity_error

    def to_table(self) -> List[Dict[str, Any]]:
        return [
            {
                "index": st.index,
                "energy": st.energy,
                "shift_from_E0": st.energy_shift_from_e0,
                "residual": st.residual,
                "<L_z>/hbar": st.expectation_lz / self.constants.hbar,
                "<S_z>/hbar": st.expectation_sz / self.constants.hbar,
                "<J_z>/hbar": st.expectation_jz / self.constants.hbar,
                "dominant_coupled": st.dominant_coupled_label,
                "dominant_uncoupled": st.dominant_uncoupled_label
            }
            for st in self.states
        ]


class IntermediateFieldSolver:
    """
    Exact numerical solver for H = H_0 + H_SO + H_Z across all field strengths
    (weak, intermediate, and strong Paschen-Back regimes).
    """

    @staticmethod
    def solve(
        l: int,
        s: QuantumNumberLike,
        field: FieldOrScalar,
        spin_orbit_coupling: float,
        unperturbed_energy: float = 0.0,
        constants: Optional[MagneticConstants] = None,
        unit_system: MagneticUnitSystem = "si",
        g_s: Optional[float] = None,
        g_l: float = 1.0,
        include_analytical_references: bool = False
    ) -> IntermediateFieldResult:
        c = constants if constants is not None else get_magnetic_constants(
            unit_system=unit_system, g_s=g_s, g_l=g_l
        )
        b_obj, _ = _resolve_field_strength_and_obj(field, c)
        xi = float(spin_orbit_coupling)
        e0 = float(unperturbed_energy)

        tot_mom = TotalMagneticMoment(l=l, s=s, constants=c)
        comb = tot_mom.combined
        ham = ZeemanHamiltonianBuilder.total_intermediate_hamiltonian(
            l=l,
            s=s,
            field=b_obj,
            spin_orbit_coupling=xi,
            unperturbed_energy=e0,
            constants=c
        )
        eig_res = SpinHamiltonianSolver.solve(ham)

        state_infos: List[IntermediateFieldStateInfo] = []
        for idx, (energy, st_unc, res) in enumerate(
            zip(eig_res.energies, eig_res.eigenstates, eig_res.residuals)
        ):
            st_cpl = comb.to_coupled_basis(st_unc)
            unc_comp = st_unc.basis_probabilities()
            cpl_comp = st_cpl.basis_probabilities()
            dom_unc = max(unc_comp.items(), key=lambda kv: kv[1])[0]
            dom_cpl = max(cpl_comp.items(), key=lambda kv: kv[1])[0]

            exp_lz = float(np.real(StateAnalyzer.expectation_value(st_unc, comb.L_z)))
            exp_sz = float(np.real(StateAnalyzer.expectation_value(st_unc, comb.S_z)))
            exp_jz = float(np.real(StateAnalyzer.expectation_value(st_unc, comb.J_z)))
            exp_j2 = float(np.real(StateAnalyzer.expectation_value(st_unc, comb.J_squared)))
            exp_mu = tot_mom.expectation_vector(st_unc)

            state_infos.append(IntermediateFieldStateInfo(
                index=idx,
                energy=float(energy),
                energy_shift_from_e0=float(energy - e0),
                residual=float(res),
                state_uncoupled=st_unc,
                state_coupled=st_cpl,
                uncoupled_composition=unc_comp,
                coupled_composition=cpl_comp,
                dominant_uncoupled_label=dom_unc,
                dominant_coupled_label=dom_cpl,
                expectation_lz=exp_lz,
                expectation_sz=exp_sz,
                expectation_jz=exp_jz,
                expectation_j_squared=exp_j2,
                expectation_magnetic_moment=exp_mu
            ))

        groups = tuple(
            (mean_e, tuple(idxs))
            for mean_e, idxs in detect_degeneracy_groups(eig_res.energies)
        )

        weak_ref = None
        strong_ref = None
        if include_analytical_references:
            weak_ref = WeakFieldZeemanAnalyzer.analyze(
                l=l, s=s, field=b_obj, spin_orbit_coupling=xi, unperturbed_energy=e0, constants=c
            )
            strong_ref = StrongFieldZeemanAnalyzer.analyze(
                l=l, s=s, field=b_obj, spin_orbit_coupling=xi, unperturbed_energy=e0, constants=c
            )

        return IntermediateFieldResult(
            l=int(comb.j1),
            s=comb.j2,
            field=b_obj,
            constants=c,
            unperturbed_energy=e0,
            spin_orbit_coupling=xi,
            combined_system=comb,
            eigen_result=eig_res,
            states=tuple(state_infos),
            degeneracy_groups=groups,
            weak_field_reference=weak_ref,
            strong_field_reference=strong_ref
        )
