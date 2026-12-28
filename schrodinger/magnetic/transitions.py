"""
Magnetic Spectral Electric-Dipole (E1) Transition Analysis Engine (Milestone 32).

Computes transition energies Delta E = E_final - E_initial, frequencies nu = |Delta E| / h,
polarization classification (pi: Delta m = 0, sigma+: Delta m = +1, sigma-: Delta m = -1),
and exact quantum matrix-element intensities |<psi_f | d_q | psi_i>|^2 using the
Wigner-Eckart spherical tensor dipole operator built from Milestone 31's `ClebschGordanEngine`:

    <L_f, m_f | C^(1)_q | L_i, m_i> =
        sqrt((2*L_i + 1) / (2*L_f + 1)) * <L_i, 0; 1, 0 | L_f, 0> * <L_i, m_i; 1, q | L_f, m_f>

In combined orbital (x) spin space:
    D_q = d_rad * (C^(1)_q (x) I_S),   q in {-1, 0, +1},
where d_rad = -e * <R_f | r | R_i> (optional radial overlap integral, or relative unit 1.0).

Explicitly distinguishes selection-rule-allowed transitions from transitions with
strictly nonzero calculated matrix-element intensity.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.spin.coupling import ClebschGordanEngine
from schrodinger.spin.hamiltonian import SpinEigenResult
from schrodinger.spin.states import (
    QuantumNumberLike,
    QuantumSpinState,
    allowed_magnetic_numbers,
    validate_angular_momentum_number
)
from .constants import (
    MagneticConstants,
    energy_to_frequency_hz,
    get_magnetic_constants
)
from .regimes import IntermediateFieldResult


class Polarization(str, Enum):
    """Dipole transition polarization labels corresponding to spherical tensor component q = Delta m."""
    PI = "pi"                  # q =  0 (Delta m = 0, linearly polarized along B)
    SIGMA_PLUS = "sigma+"      # q = +1 (Delta m = +1, circularly polarized perpendicular to B)
    SIGMA_MINUS = "sigma-"     # q = -1 (Delta m = -1, circularly polarized perpendicular to B)


_Q_TO_POL: Dict[int, Polarization] = {
    0: Polarization.PI,
    1: Polarization.SIGMA_PLUS,
    -1: Polarization.SIGMA_MINUS
}


@dataclass(frozen=True)
class SpectralTransition:
    """Single calculated electric-dipole transition between an initial and final eigenstate."""
    initial_index: int
    final_index: int
    initial_label: str
    final_label: str
    initial_energy: float
    final_energy: float
    delta_energy: float               # E_final - E_initial
    frequency: float                  # |Delta E| / h
    polarization: Polarization
    delta_m: int                      # q in {-1, 0, +1}
    matrix_element: complex           # <psi_f | D_q | psi_i>
    intensity: float                  # |<psi_f | D_q | psi_i>|^2
    selection_rule_allowed: bool      # Satisfies Delta L = +-1 and Delta m = q
    has_nonzero_intensity: bool       # True iff intensity > intensity_tol


@dataclass(frozen=True)
class DipoleTransitionResult:
    """Collection of evaluated electric-dipole transitions between two angular momentum manifolds."""
    l_initial: int
    l_final: int
    s: Optional[float]
    radial_dipole_factor: float
    constants: MagneticConstants
    transitions: Tuple[SpectralTransition, ...]

    @property
    def active_transitions(self) -> Tuple[SpectralTransition, ...]:
        """Transitions with strictly nonzero calculated matrix-element intensity."""
        return tuple(t for t in self.transitions if t.has_nonzero_intensity)

    def by_polarization(self, polarization: Polarization) -> Tuple[SpectralTransition, ...]:
        return tuple(t for t in self.transitions if t.polarization == polarization and t.has_nonzero_intensity)

    def to_table(self, active_only: bool = True) -> List[Dict[str, Any]]:
        rows = self.active_transitions if active_only else self.transitions
        return [
            {
                "initial": t.initial_label,
                "final": t.final_label,
                "polarization": t.polarization.value,
                "delta_m": t.delta_m,
                "delta_E": t.delta_energy,
                "frequency": t.frequency,
                "intensity": t.intensity,
                "allowed": t.selection_rule_allowed,
                "nonzero_intensity": t.has_nonzero_intensity
            }
            for t in rows
        ]


class DipoleTransitionAnalyzer:
    """
    Constructs exact Wigner-Eckart electric-dipole transition operators D_q (q = -1, 0, +1)
    and evaluates transition frequencies, polarizations, and matrix-element line strengths.
    """

    @staticmethod
    def orbital_dipole_matrix(l_initial: int, l_final: int, q: int) -> np.ndarray:
        """
        Exact angular electric-dipole matrix <L_f, m_f | C^(1)_q | L_i, m_i> of shape
        (2*L_f + 1, 2*L_i + 1) using Milestone 31's SymPy-backed `ClebschGordanEngine`.
        Enforces parity automatically (<L_i, 0; 1, 0 | L_f, 0> == 0 unless |L_f - L_i| == 1).
        """
        fl_i = validate_angular_momentum_number(l_initial, name="l_initial", require_integer=True)
        fl_f = validate_angular_momentum_number(l_final, name="l_final", require_integer=True)
        if q not in (-1, 0, 1):
            raise InvalidPhysicalParameterError(f"Dipole spherical component q must be -1, 0, or +1. Got: {q}.")

        li, lf = int(fl_i), int(fl_f)
        m_i_vals = allowed_magnetic_numbers(fl_i)
        m_f_vals = allowed_magnetic_numbers(fl_f)
        mat = np.zeros((2 * lf + 1, 2 * li + 1), dtype=np.complex128)

        if abs(lf - li) != 1:
            return mat

        cg_zero = ClebschGordanEngine.coefficient(li, 0, 1, 0, lf, 0)
        if abs(cg_zero) <= 1e-15:
            return mat
        pref = math.sqrt((2 * li + 1) / (2 * lf + 1)) * cg_zero

        for r_idx, mf in enumerate(m_f_vals):
            for c_idx, mi in enumerate(m_i_vals):
                if int(mf) - int(mi) == q:
                    mat[r_idx, c_idx] = pref * ClebschGordanEngine.coefficient(li, mi, 1, q, lf, mf)
        return mat

    @classmethod
    def full_dipole_matrix(
        cls,
        l_initial: int,
        l_final: int,
        q: int,
        s: Optional[QuantumNumberLike] = None,
        radial_dipole_factor: float = 1.0
    ) -> np.ndarray:
        """
        Builds D_q = d_rad * C^(1)_q (orbital-only if s is None) or
        D_q = d_rad * (C^(1)_q (x) I_{2s+1}) (combined orbital-spin space).
        """
        if not math.isfinite(float(radial_dipole_factor)):
            raise InvalidPhysicalParameterError("radial_dipole_factor must be finite.")
        orb_mat = cls.orbital_dipole_matrix(l_initial, l_final, q)
        if s is None:
            return float(radial_dipole_factor) * orb_mat
        fs = validate_angular_momentum_number(s, name="s")
        dim_s = int(2 * fs + 1)
        return float(radial_dipole_factor) * np.kron(orb_mat, np.eye(dim_s, dtype=np.complex128))

    @staticmethod
    def radial_dipole_overlap(wf_initial: Any, wf_final: Any, include_electron_charge: bool = False) -> float:
        """
        Computes <R_f | r | R_i> = integral u_f*(r) * r * u_i(r) dr from two Milestone 30
        `RadialWavefunction` objects on compatible radial grids.
        """
        r_pts = np.asarray(wf_initial.r_coordinates, dtype=np.float64)
        u_i = np.asarray(wf_initial.u_values)
        u_f = np.asarray(wf_final.evaluate_u(r_pts))
        val = float(np.real(np.trapezoid(np.conj(u_f) * r_pts * u_i, r_pts) if hasattr(np, "trapezoid") else np.trapz(np.conj(u_f) * r_pts * u_i, r_pts)))
        if include_electron_charge:
            from .constants import ELEMENTARY_CHARGE_SI
            return -ELEMENTARY_CHARGE_SI * val
        return val

    @classmethod
    def analyze_between_results(
        cls,
        initial_result: Union[IntermediateFieldResult, SpinEigenResult],
        final_result: Union[IntermediateFieldResult, SpinEigenResult],
        l_initial: Optional[int] = None,
        l_final: Optional[int] = None,
        s: Optional[QuantumNumberLike] = None,
        radial_dipole_factor: float = 1.0,
        constants: Optional[MagneticConstants] = None,
        intensity_tol: float = 1e-12,
        include_zero_intensity: bool = False
    ) -> DipoleTransitionResult:
        """
        Evaluates all electric-dipole transitions between calculated initial and final eigenstates.
        Works seamlessly with `IntermediateFieldResult` (L + S) or `SpinEigenResult` (orbital-only).
        """
        if isinstance(initial_result, IntermediateFieldResult):
            li = initial_result.l
            s_i = initial_result.s
            init_states = tuple(st.state_uncoupled for st in initial_result.states)
            init_energies = initial_result.energies
            init_labels = tuple(st.dominant_coupled_label for st in initial_result.states)
            c_default = initial_result.constants
        else:
            if l_initial is None:
                raise InvalidPhysicalParameterError("l_initial is required when passing a SpinEigenResult.")
            li = int(l_initial)
            s_i = None if s is None else validate_angular_momentum_number(s, name="s")
            init_states = initial_result.eigenstates
            init_energies = initial_result.energies
            init_labels = tuple(f"init_{i}" for i in range(len(init_states)))
            c_default = get_magnetic_constants("si")

        if isinstance(final_result, IntermediateFieldResult):
            lf = final_result.l
            s_f = final_result.s
            fin_states = tuple(st.state_uncoupled for st in final_result.states)
            fin_energies = final_result.energies
            fin_labels = tuple(st.dominant_coupled_label for st in final_result.states)
        else:
            if l_final is None:
                raise InvalidPhysicalParameterError("l_final is required when passing a SpinEigenResult.")
            lf = int(l_final)
            s_f = None if s is None else validate_angular_momentum_number(s, name="s")
            fin_states = final_result.eigenstates
            fin_energies = final_result.energies
            fin_labels = tuple(f"final_{i}" for i in range(len(fin_states)))

        if s_i != s_f:
            raise InvalidPhysicalParameterError(
                f"Electric-dipole transitions conserve spin S (initial S={s_i}, final S={s_f})."
            )

        c = constants if constants is not None else c_default
        dipole_ops = {
            q: cls.full_dipole_matrix(li, lf, q, s=s_i, radial_dipole_factor=radial_dipole_factor)
            for q in (-1, 0, 1)
        }
        delta_l_allowed = (abs(lf - li) == 1)

        transitions: List[SpectralTransition] = []
        for i_idx, (e_i, st_i, lbl_i) in enumerate(zip(init_energies, init_states, init_labels)):
            for f_idx, (e_f, st_f, lbl_f) in enumerate(zip(fin_energies, fin_states, fin_labels)):
                d_e = float(e_f - e_i)
                freq = energy_to_frequency_hz(d_e, constants=c)
                for q in (-1, 0, 1):
                    d_mat = dipole_ops[q]
                    if d_mat.shape != (st_f.dimension, st_i.dimension):
                        raise InvalidPhysicalParameterError(
                            f"Dipole matrix shape {d_mat.shape} incompatible with states "
                            f"({st_f.dimension}, {st_i.dimension})."
                        )
                    me = complex(np.vdot(st_f.vector, d_mat @ st_i.vector))
                    intensity = float(abs(me) ** 2)
                    nonzero = intensity > intensity_tol
                    if nonzero or include_zero_intensity:
                        transitions.append(SpectralTransition(
                            initial_index=i_idx,
                            final_index=f_idx,
                            initial_label=lbl_i,
                            final_label=lbl_f,
                            initial_energy=float(e_i),
                            final_energy=float(e_f),
                            delta_energy=d_e,
                            frequency=freq,
                            polarization=_Q_TO_POL[q],
                            delta_m=q,
                            matrix_element=me,
                            intensity=intensity,
                            selection_rule_allowed=delta_l_allowed,
                            has_nonzero_intensity=nonzero
                        ))

        transitions.sort(key=lambda t: (t.frequency, -t.intensity))
        return DipoleTransitionResult(
            l_initial=li,
            l_final=lf,
            s=None if s_i is None else float(s_i),
            radial_dipole_factor=float(radial_dipole_factor),
            constants=c,
            transitions=tuple(transitions)
        )
