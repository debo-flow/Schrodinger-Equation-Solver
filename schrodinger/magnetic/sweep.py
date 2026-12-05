"""
Automated Magnetic Field Sweep Engine with Eigenvector-Overlap Level Tracking (Milestone 32).

Features:
  - Linear and logarithmic field sweeps along arbitrary normalized directions
  - Reproducible computational limits (`max_points`)
  - Continuous eigenstate tracking across level crossings via maximum-overlap
    assignment (`scipy.optimize.linear_sum_assignment` on |<psi_i(B_{k-1}) | psi_j(B_k)>|^2)
  - Phase gauge alignment across sweep steps
  - Per-point degeneracy, residual, and basis composition diagnostics
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from schrodinger.exceptions import InvalidPhysicalParameterError, ResourceLimitError
from schrodinger.spin.coupling import CombinedAngularMomentumSystem
from schrodinger.spin.hamiltonian import SpinHamiltonianSolver
from schrodinger.spin.states import QuantumSpinState
from .constants import MagneticConstants, get_magnetic_constants
from .field import ExternalMagneticField
from .hamiltonian import ZeemanHamiltonianBuilder, ZeemanHamiltonianConfig
from .regimes import detect_degeneracy_groups


SweepSpacing = Literal["linear", "log"]


@dataclass(frozen=True)
class MagneticFieldSweepConfig:
    """Validated specification for a 1D magnetic field magnitude sweep."""
    b_start: float = 0.0
    b_end: float = 1.0
    num_points: int = 51
    direction: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    spacing: SweepSpacing = "linear"
    track_states_by_overlap: bool = True
    selected_states: Optional[Tuple[int, ...]] = None
    max_points: int = 2000

    def __post_init__(self) -> None:
        if not (math.isfinite(self.b_start) and math.isfinite(self.b_end)):
            raise InvalidPhysicalParameterError("b_start and b_end must be finite.")
        if not isinstance(self.num_points, (int, np.integer)) or int(self.num_points) < 2:
            raise InvalidPhysicalParameterError(f"num_points must be an integer >= 2. Got: {self.num_points}.")
        if int(self.num_points) > int(self.max_points):
            raise ResourceLimitError(
                f"Requested sweep num_points={self.num_points} exceeds configured max_points={self.max_points}."
            )
        if self.spacing not in ("linear", "log"):
            raise InvalidPhysicalParameterError(f"spacing must be 'linear' or 'log'. Got: '{self.spacing}'.")
        if self.spacing == "log" and (self.b_start <= 0.0 or self.b_end <= 0.0):
            raise InvalidPhysicalParameterError(
                f"Logarithmic magnetic field sweep requires b_start > 0 and b_end > 0. "
                f"Got [{self.b_start}, {self.b_end}]."
            )
        d_arr = np.asarray(self.direction, dtype=np.float64)
        if d_arr.shape != (3,) or not np.all(np.isfinite(d_arr)) or float(np.linalg.norm(d_arr)) <= 1e-15:
            raise InvalidPhysicalParameterError("Sweep direction must be a finite non-zero 3-vector.")
        if self.selected_states is not None:
            for idx in self.selected_states:
                if not isinstance(idx, (int, np.integer)) or int(idx) < 0:
                    raise InvalidPhysicalParameterError(f"Invalid selected state index: {idx}.")

    def field_magnitudes(self) -> np.ndarray:
        if self.spacing == "log":
            return np.geomspace(float(self.b_start), float(self.b_end), int(self.num_points))
        return np.linspace(float(self.b_start), float(self.b_end), int(self.num_points))


@dataclass(frozen=True)
class FieldPointAnalysis:
    """Diagnostics at a single magnetic field point B_k in a sweep."""
    field: ExternalMagneticField
    energies: np.ndarray
    energy_shifts: np.ndarray
    eigenstates: Tuple[QuantumSpinState, ...]
    degeneracy_groups: Tuple[Tuple[float, Tuple[int, ...]], ...]
    max_residual: float
    hermiticity_error: float
    min_tracking_overlap: float


@dataclass(frozen=True)
class MagneticFieldSweepResult:
    """Complete tracked magnetic field sweep output."""
    hamiltonian_config: ZeemanHamiltonianConfig
    sweep_config: MagneticFieldSweepConfig
    constants: MagneticConstants
    field_magnitudes: np.ndarray
    zero_field_energies: np.ndarray
    energies: np.ndarray                # shape (num_points, n_selected)
    energy_shifts: np.ndarray           # energies - zero_field_energies (matched branch)
    state_labels: Tuple[str, ...]
    points: Tuple[FieldPointAnalysis, ...]
    uncoupled_compositions: np.ndarray  # shape (num_points, n_selected, dim)
    coupled_compositions: Optional[np.ndarray]  # shape (num_points, n_selected, dim) for combined systems
    basis_labels_uncoupled: Tuple[str, ...]
    basis_labels_coupled: Optional[Tuple[str, ...]]
    max_residual: float
    max_hermiticity_error: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "model": self.hamiltonian_config.model,
            "num_points": int(self.field_magnitudes.size),
            "b_min": float(np.min(self.field_magnitudes)),
            "b_max": float(np.max(self.field_magnitudes)),
            "num_tracked_states": int(self.energies.shape[1]),
            "unit_energy": self.constants.energy_unit_label,
            "unit_field": self.constants.field_unit_label,
            "max_residual": self.max_residual,
            "max_hermiticity_error": self.max_hermiticity_error
        }


class MagneticFieldSweepEngine:
    """Executes deterministic magnetic field sweeps with overlap-based eigenstate branch tracking."""

    @staticmethod
    def _match_step_by_overlap(
        prev_vecs: np.ndarray,
        curr_vecs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Matches columns of `curr_vecs` to `prev_vecs` by maximizing sum |<prev_i | curr_{pi(i)}>|^2
        via the Hungarian algorithm, then fixes global phase so Re(<prev_i | curr_{pi(i)}>) >= 0.
        Returns (perm_indices, phase_aligned_curr_vecs, min_branch_overlap).
        """
        overlap_mat = np.abs(prev_vecs.conj().T @ curr_vecs) ** 2
        row_ind, col_ind = linear_sum_assignment(-overlap_mat)
        # Ensure permutation is ordered by row_ind = 0, 1, ..., d-1
        order = np.argsort(row_ind)
        perm = col_ind[order]

        matched = curr_vecs[:, perm].copy()
        min_ov = 1.0
        for i in range(matched.shape[1]):
            ov = complex(np.vdot(prev_vecs[:, i], matched[:, i]))
            min_ov = min(min_ov, abs(ov))
            if abs(ov) > 1e-14:
                matched[:, i] *= np.exp(-1j * np.angle(ov))
        return perm, matched, float(min_ov)

    @classmethod
    def run(
        cls,
        hamiltonian_config: ZeemanHamiltonianConfig,
        sweep_config: MagneticFieldSweepConfig,
        constants: Optional[MagneticConstants] = None
    ) -> MagneticFieldSweepResult:
        c = constants if constants is not None else get_magnetic_constants(
            unit_system=hamiltonian_config.unit_system,
            g_s=hamiltonian_config.g_s,
            g_l=hamiltonian_config.g_l
        )

        # Compute exact zero-field reference first
        h_zero = ZeemanHamiltonianBuilder.from_config(
            hamiltonian_config,
            ExternalMagneticField.zero(unit_label=c.field_unit_label),
            constants=c
        )
        zero_res = SpinHamiltonianSolver.solve(h_zero)
        dim = h_zero.dimension
        basis_unc = h_zero.basis_labels

        comb: Optional[CombinedAngularMomentumSystem] = None
        basis_cpl: Optional[Tuple[str, ...]] = None
        if hamiltonian_config.model == "combined":
            comb = CombinedAngularMomentumSystem(
                l_or_j1=hamiltonian_config.l,
                s_or_j2=hamiltonian_config.s,
                hbar=c.hbar,
                orbital_first=True
            )
            basis_cpl = tuple(lbl.format_ket() for lbl in comb.coupled_labels)

        if sweep_config.selected_states is not None:
            sel_indices = tuple(int(i) for i in sweep_config.selected_states)
            if any(i >= dim for i in sel_indices):
                raise InvalidPhysicalParameterError(
                    f"selected_states {sel_indices} contains index >= Hilbert space dimension {dim}."
                )
        else:
            sel_indices = tuple(range(dim))

        b_mags = sweep_config.field_magnitudes()
        n_pts = int(b_mags.size)
        n_sel = len(sel_indices)

        energies_all = np.zeros((n_pts, dim), dtype=np.float64)
        shifts_all = np.zeros((n_pts, dim), dtype=np.float64)
        unc_comp_all = np.zeros((n_pts, dim, dim), dtype=np.float64)
        cpl_comp_all = np.zeros((n_pts, dim, dim), dtype=np.float64) if comb is not None else None

        points: List[FieldPointAnalysis] = []
        prev_vecs: Optional[np.ndarray] = None
        zero_e_aligned = zero_res.energies.copy()
        max_res = 0.0
        max_herm = 0.0

        # If starting at B = 0 with degeneracy, establish initial basis alignment using a tiny probe along direction
        # so the tracked branches connect smoothly from B = 0 into B > 0 without arbitrary degenerate mixing.
        init_ref_vecs: Optional[np.ndarray] = None
        if sweep_config.track_states_by_overlap and abs(float(b_mags[0])) <= 1e-30:
            probe_b = max(abs(float(b_mags[1])) * 1e-3, 1e-12)
            h_probe = ZeemanHamiltonianBuilder.from_config(
                hamiltonian_config,
                ExternalMagneticField.from_magnitude_and_direction(probe_b, sweep_config.direction, c.field_unit_label),
                constants=c
            )
            probe_res = SpinHamiltonianSolver.solve(h_probe)
            init_ref_vecs = np.column_stack([st.vector for st in probe_res.eigenstates])

        for k_idx, b_mag in enumerate(b_mags):
            b_field = ExternalMagneticField.from_magnitude_and_direction(
                float(b_mag), sweep_config.direction, unit_label=c.field_unit_label
            )
            ham = ZeemanHamiltonianBuilder.from_config(hamiltonian_config, b_field, constants=c)
            eig = SpinHamiltonianSolver.solve(ham)
            max_res = max(max_res, eig.max_residual)
            max_herm = max(max_herm, eig.hermiticity_error)

            curr_vecs = np.column_stack([st.vector for st in eig.eigenstates])
            curr_evals = eig.energies.copy()
            min_ov = 1.0

            if sweep_config.track_states_by_overlap:
                if prev_vecs is not None:
                    perm, curr_vecs, min_ov = cls._match_step_by_overlap(prev_vecs, curr_vecs)
                    curr_evals = curr_evals[perm]
                elif init_ref_vecs is not None:
                    perm, curr_vecs, min_ov = cls._match_step_by_overlap(init_ref_vecs, curr_vecs)
                    curr_evals = curr_evals[perm]
                    zero_e_aligned = curr_evals.copy()
                else:
                    # Match initial nonzero point to zero-field eigenvalues
                    z_vecs = np.column_stack([st.vector for st in zero_res.eigenstates])
                    z_perm, _, _ = cls._match_step_by_overlap(curr_vecs, z_vecs)
                    zero_e_aligned = zero_res.energies[z_perm]
                prev_vecs = curr_vecs

            tracked_states: List[QuantumSpinState] = []
            for j_idx in range(dim):
                st = QuantumSpinState(curr_vecs[:, j_idx], basis_labels=basis_unc, normalize=True)
                tracked_states.append(st)
                unc_comp_all[k_idx, j_idx, :] = np.abs(st.vector) ** 2
                if comb is not None and cpl_comp_all is not None:
                    st_c = comb.to_coupled_basis(st)
                    cpl_comp_all[k_idx, j_idx, :] = np.abs(st_c.vector) ** 2

            energies_all[k_idx, :] = curr_evals
            shifts_all[k_idx, :] = curr_evals - zero_e_aligned
            groups = tuple(
                (mean_e, tuple(idxs))
                for mean_e, idxs in detect_degeneracy_groups(curr_evals)
            )
            points.append(FieldPointAnalysis(
                field=b_field,
                energies=curr_evals,
                energy_shifts=curr_evals - zero_e_aligned,
                eigenstates=tuple(tracked_states),
                degeneracy_groups=groups,
                max_residual=eig.max_residual,
                hermiticity_error=eig.hermiticity_error,
                min_tracking_overlap=min_ov
            ))

        # Construct readable labels from initial (or first nonzero) dominant basis states
        ref_pt_idx = 1 if (abs(float(b_mags[0])) <= 1e-30 and n_pts > 1) else 0
        labels: List[str] = []
        for idx in sel_indices:
            if comb is not None and cpl_comp_all is not None and basis_cpl is not None:
                dom_idx = int(np.argmax(cpl_comp_all[ref_pt_idx, idx, :]))
                labels.append(f"Branch {idx}: {basis_cpl[dom_idx]}")
            else:
                dom_idx = int(np.argmax(unc_comp_all[ref_pt_idx, idx, :]))
                labels.append(f"Branch {idx}: {basis_unc[dom_idx]}")

        sel_arr = list(sel_indices)
        return MagneticFieldSweepResult(
            hamiltonian_config=hamiltonian_config,
            sweep_config=sweep_config,
            constants=c,
            field_magnitudes=b_mags,
            zero_field_energies=zero_e_aligned[sel_arr],
            energies=energies_all[:, sel_arr],
            energy_shifts=shifts_all[:, sel_arr],
            state_labels=tuple(labels),
            points=tuple(points),
            uncoupled_compositions=unc_comp_all[:, sel_arr, :],
            coupled_compositions=cpl_comp_all[:, sel_arr, :] if cpl_comp_all is not None else None,
            basis_labels_uncoupled=basis_unc,
            basis_labels_coupled=basis_cpl,
            max_residual=float(max_res),
            max_hermiticity_error=float(max_herm)
        )
