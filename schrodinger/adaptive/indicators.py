"""
Local Error Indicator Engine for Adaptive Mesh Refinement (Milestone 28).

Explicit distinction between indicator classes:
  1. HEURISTIC INDICATORS (`LocalErrorEstimator`):
       - Wavefunction curvature:          eta_e = h_e^2 * max_e |d^2 psi / dx^2|
       - Probability density variation:   eta_e = h_e * max_e |d(|psi|^2) / dx|
       - Potential variation / jump:      eta_e = h_e * (max_e V - min_e V) / scale
     These are fast, scale-invariant refinement heuristics; they do NOT constitute
     a rigorous upper bound on the true eigenvalue error.
  2. RESIDUAL & JUMP A POSTERIORI ESTIMATORS (`FEMErrorEstimator`):
       - Element interior strong residual:  r_e = h_e * || -(hbar^2/2m) psi_h'' + (V - E) psi_h ||_{L2(e)}
       - Inter-element derivative jump:     j_e = sqrt(h_e) * |[ (hbar^2/2m) psi_h' ]|_{partial e}
       - Combined Kelly/Babuska-Rheinboldt style local FEM indicator:
           eta_e = sqrt( r_e^2 + 0.5 * (j_left^2 + j_right^2) )
     This is a standard residual-type a posteriori error indicator for 1D C^0 FEM
     under smooth element-wise potentials; the equivalence constant depends on mesh
     grading and potential oscillation, so we report it as an estimated indicator
     rather than a guaranteed strict upper bound.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidGridError, InvalidPhysicalParameterError
from schrodinger.fem.assembly import FEMPotentialLike, evaluate_potential_1d
from schrodinger.fem.mesh import FEMMesh1D
from schrodinger.fem.quadrature import FEMQuadratureEngine
from schrodinger.fem.solver import FEMWavefunction
from .grid import NonUniformGrid
from .fdm import NonUniformFDMOperators


class ErrorIndicatorKind(Enum):
    CURVATURE_HEURISTIC = "curvature_heuristic"
    DENSITY_GRADIENT_HEURISTIC = "density_gradient_heuristic"
    POTENTIAL_VARIATION_HEURISTIC = "potential_variation_heuristic"
    FEM_ELEMENT_RESIDUAL = "fem_element_residual"
    FEM_GRADIENT_JUMP = "fem_gradient_jump"
    FEM_RESIDUAL_AND_JUMP = "fem_residual_and_jump"


@dataclass
class LocalErrorReport:
    """Normalized and raw per-cell/per-element local error indicators."""
    kind: ErrorIndicatorKind
    is_heuristic: bool
    raw_indicators: np.ndarray        # Shape (num_cells,), non-negative
    normalized_indicators: np.ndarray # Shape (num_cells,), scaled to [0, 1] by max
    global_estimate: float            # l2 norm sqrt(sum_e eta_e^2)
    max_indicator: float
    states_included: Tuple[int, ...]
    assumptions: str


class LocalErrorEstimator:
    """
    Heuristic local error indicators supporting real and complex wavefunctions,
    multi-state aggregation, noise floors, and potential-variation detection.
    """

    @staticmethod
    def _normalize_and_filter(raw: np.ndarray, noise_floor: float = 1e-14) -> Tuple[np.ndarray, np.ndarray, float, float]:
        clean = np.where(np.isfinite(raw) & (raw > noise_floor), raw, 0.0).astype(np.float64)
        max_val = float(np.max(clean)) if clean.size > 0 else 0.0
        normed = clean / max(max_val, 1e-15) if max_val > 0.0 else np.zeros_like(clean)
        glob = float(np.linalg.norm(clean))
        return clean, normed, glob, max_val

    @classmethod
    def wavefunction_curvature(
        cls,
        grid: NonUniformGrid,
        wavefunctions: Sequence[np.ndarray],
        state_indices: Optional[Sequence[int]] = None,
        noise_floor: float = 1e-14
    ) -> LocalErrorReport:
        """
        Heuristic indicator eta_e = h_e^2 * (0.5 * (|psi''_left| + |psi''_right|))
        aggregated via RMS across all selected states (supports complex wavefunctions).
        """
        if len(wavefunctions) == 0:
            raise InvalidPhysicalParameterError("At least one wavefunction is required for curvature estimation.")
        d1 = NonUniformFDMOperators.first_derivative_matrix(grid)
        h = grid.cell_lengths.astype(np.float64)
        accum_sq = np.zeros(grid.num_cells, dtype=np.float64)

        for psi in wavefunctions:
            arr = np.asarray(psi)
            if arr.shape != (grid.num_nodes,):
                raise InvalidGridError(f"Wavefunction length {arr.shape} != grid.num_nodes ({grid.num_nodes}).")
            # Apply 2nd-order D1 twice (works uniformly on real and complex arrays without boundary clipping)
            d2_psi = d1 @ (d1 @ arr)
            cell_d2 = 0.5 * (np.abs(d2_psi[:-1]) + np.abs(d2_psi[1:]))
            eta = (h ** 2) * cell_d2
            accum_sq += eta ** 2

        raw = np.sqrt(accum_sq / len(wavefunctions))
        clean, normed, glob, mx = cls._normalize_and_filter(raw, noise_floor=noise_floor)
        indices = tuple(state_indices) if state_indices is not None else tuple(range(len(wavefunctions)))
        return LocalErrorReport(
            kind=ErrorIndicatorKind.CURVATURE_HEURISTIC,
            is_heuristic=True,
            raw_indicators=clean,
            normalized_indicators=normed,
            global_estimate=glob,
            max_indicator=mx,
            states_included=indices,
            assumptions="Heuristic interpolation-error proxy eta_e ~ h_e^2 |psi''|; not a rigorous eigenvalue error bound."
        )

    @classmethod
    def probability_density_variation(
        cls,
        grid: NonUniformGrid,
        wavefunctions: Sequence[np.ndarray],
        state_indices: Optional[Sequence[int]] = None,
        noise_floor: float = 1e-14
    ) -> LocalErrorReport:
        """
        Heuristic indicator eta_e = h_e * |d(|psi|^2)/dx| = | |psi_{e+1}|^2 - |psi_e|^2 |
        aggregated across multiple states (supports complex wavefunctions via |psi|^2).
        """
        if len(wavefunctions) == 0:
            raise InvalidPhysicalParameterError("At least one wavefunction is required.")
        accum_sq = np.zeros(grid.num_cells, dtype=np.float64)
        for psi in wavefunctions:
            arr = np.asarray(psi)
            if arr.shape != (grid.num_nodes,):
                raise InvalidGridError(f"Wavefunction length {arr.shape} != grid.num_nodes ({grid.num_nodes}).")
            dens = np.abs(arr) ** 2
            eta = np.abs(np.diff(dens))
            accum_sq += eta ** 2

        raw = np.sqrt(accum_sq / len(wavefunctions))
        clean, normed, glob, mx = cls._normalize_and_filter(raw, noise_floor=noise_floor)
        indices = tuple(state_indices) if state_indices is not None else tuple(range(len(wavefunctions)))
        return LocalErrorReport(
            kind=ErrorIndicatorKind.DENSITY_GRADIENT_HEURISTIC,
            is_heuristic=True,
            raw_indicators=clean,
            normalized_indicators=normed,
            global_estimate=glob,
            max_indicator=mx,
            states_included=indices,
            assumptions="Heuristic probability-density variation indicator eta_e ~ h_e |d|psi|^2/dx|."
        )

    @classmethod
    def potential_variation(
        cls,
        grid: NonUniformGrid,
        potential: FEMPotentialLike,
        samples_per_cell: int = 5,
        noise_floor: float = 1e-14
    ) -> LocalErrorReport:
        """
        Potential-aware heuristic indicator detecting steep potential gradients and
        discontinuities inside cells by sampling V(x) across each interval.
        """
        x = grid.x.astype(np.float64)
        h = grid.cell_lengths.astype(np.float64)
        s = np.linspace(0.0, 1.0, max(3, int(samples_per_cell)))
        x_sample = x[:-1, None] + h[:, None] * s[None, :]
        v_sample = np.real(evaluate_potential_1d(potential, x_sample))
        v_jump = np.max(v_sample, axis=1) - np.min(v_sample, axis=1)
        v_scale = max(float(np.max(np.abs(v_sample))), 1.0)
        # Weight discontinuities strongly while remaining scale-free
        raw = (v_jump / v_scale) * np.sqrt(h / max(grid.domain_length, 1e-15))
        clean, normed, glob, mx = cls._normalize_and_filter(raw, noise_floor=noise_floor)
        return LocalErrorReport(
            kind=ErrorIndicatorKind.POTENTIAL_VARIATION_HEURISTIC,
            is_heuristic=True,
            raw_indicators=clean,
            normalized_indicators=normed,
            global_estimate=glob,
            max_indicator=mx,
            states_included=(),
            assumptions="Potential-variation heuristic identifying steep potential walls and discontinuities."
        )


class FEMErrorEstimator:
    """
    Residual and inter-element flux-jump a posteriori error estimators for 1D C^0 FEM
    wavefunctions (P1 and P2 Lagrange elements), supporting real and complex states
    and multi-state aggregation.
    """

    @staticmethod
    def _element_second_derivative_at_xi(wf: FEMWavefunction, element_indices: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """
        Exact element-wise second derivative d^2 psi_h / dx^2:
          - For P1 linear elements: identically 0 inside each element.
          - For P2 quadratic elements: constant per element, d^2 N / dxi^2 = [1, -2, 1] / J^2.
        Returns shape (E, len(xi)).
        """
        e_count = element_indices.size
        q_count = xi.size
        if wf.basis.order == 1:
            return np.zeros((e_count, q_count), dtype=wf.coefficients.dtype)
        # P2: N_0'' = 1, N_1'' = -2, N_2'' = 1
        verts = wf.mesh.vertices.astype(np.float64)
        jac = 0.5 * (verts[element_indices + 1] - verts[element_indices])
        dofs = wf.mesh.connectivity.table[element_indices]
        c = wf.coefficients[dofs]
        d2_val = (c[:, 0] - 2.0 * c[:, 1] + c[:, 2]) / (jac ** 2)
        return np.repeat(d2_val[:, None], q_count, axis=1)

    @classmethod
    def estimate_fem_error(
        cls,
        wavefunctions: Sequence[FEMWavefunction],
        potential: FEMPotentialLike,
        mode: ErrorIndicatorKind = ErrorIndicatorKind.FEM_RESIDUAL_AND_JUMP,
        quadrature_order: int = 5,
        noise_floor: float = 1e-14
    ) -> LocalErrorReport:
        """
        Computes per-element residual and/or inter-element derivative jump indicators
        for one or more `FEMWavefunction` eigenstates on the same `FEMMesh1D`.

        For each element e of length h_e:
          r_e = h_e * || -(hbar^2/2m) psi_h'' + (V(x) - E) psi_h ||_{L2(e)}
          j_node = |(hbar^2/2m) * (psi_h'(x_node^+) - psi_h'(x_node^-))|
          j_e = sqrt( 0.5 * h_e * (j_left^2 + j_right^2) )
          eta_e = sqrt( r_e^2 + j_e^2 )
        """
        if len(wavefunctions) == 0:
            raise InvalidPhysicalParameterError("At least one FEMWavefunction is required.")
        mesh: FEMMesh1D = wavefunctions[0].mesh
        e_count = mesh.num_elements
        verts = mesh.vertices.astype(np.float64)
        h = mesh.element_lengths.astype(np.float64)
        rule = FEMQuadratureEngine.get_rule(quadrature_order)
        phi_q = wavefunctions[0].basis.evaluate(rule.points)  # (Q, n_loc)
        jac = 0.5 * h
        x_q = jac[:, None] * rule.points[None, :] + 0.5 * (verts[:-1] + verts[1:])[:, None]  # (E, Q)
        v_q = evaluate_potential_1d(potential, x_q)
        conn = mesh.connectivity.table
        all_e = np.arange(e_count, dtype=np.int64)

        # Reference derivatives at element endpoints xi = -1 (left) and xi = +1 (right)
        dphi_ends = wavefunctions[0].basis.evaluate_derivative(np.array([-1.0, 1.0]))  # (2, n_loc)

        accum_sq = np.zeros(e_count, dtype=np.float64)
        state_ids: List[int] = []

        for wf in wavefunctions:
            if wf.mesh.num_elements != e_count or wf.mesh.num_nodes != mesh.num_nodes:
                raise InvalidGridError("All wavefunctions passed to FEMErrorEstimator must share the same mesh.")
            state_ids.append(wf.state_index)
            kin_pre = (wf.hbar ** 2) / (2.0 * wf.mass)
            c_loc = wf.coefficients[conn]  # (E, n_loc)

            # 1. Element interior strong residual r_e^2 = h_e^2 * integral_e | -kin_pre * psi'' + (V - E) psi |^2 dx
            psi_q = c_loc @ phi_q.T  # (E, Q)
            d2_q = cls._element_second_derivative_at_xi(wf, all_e, rule.points)
            res_q = -kin_pre * d2_q + (v_q - wf.energy) * psi_q
            r_sq = (h ** 2) * (jac * (np.abs(res_q) ** 2 @ rule.weights))

            # 2. Inter-element gradient jump at interior vertices
            dpsi_left = (c_loc @ dphi_ends[0]) / jac   # psi'(x_e^+)
            dpsi_right = (c_loc @ dphi_ends[1]) / jac  # psi'(x_{e+1}^-)
            node_jumps_sq = np.zeros(e_count + 1, dtype=np.float64)
            if e_count > 1:
                jumps = kin_pre * (dpsi_left[1:] - dpsi_right[:-1])
                node_jumps_sq[1:-1] = np.abs(jumps) ** 2
            j_sq = 0.5 * h * (node_jumps_sq[:-1] + node_jumps_sq[1:])

            if mode == ErrorIndicatorKind.FEM_ELEMENT_RESIDUAL:
                eta_sq = r_sq
            elif mode == ErrorIndicatorKind.FEM_GRADIENT_JUMP:
                eta_sq = j_sq
            else:
                eta_sq = r_sq + j_sq

            accum_sq += eta_sq

        raw = np.sqrt(accum_sq / len(wavefunctions))
        clean = np.where(np.isfinite(raw) & (raw > noise_floor), raw, 0.0)
        max_val = float(np.max(clean)) if clean.size > 0 else 0.0
        normed = clean / max(max_val, 1e-15) if max_val > 0.0 else np.zeros_like(clean)
        glob = float(np.linalg.norm(clean))

        return LocalErrorReport(
            kind=mode,
            is_heuristic=False,
            raw_indicators=clean,
            normalized_indicators=normed,
            global_estimate=glob,
            max_indicator=max_val,
            states_included=tuple(state_ids),
            assumptions=(
                "Residual + inter-element flux-jump a posteriori indicator for 1D C^0 FEM. "
                "Reflects local energy-norm discretization error up to mesh-dependent equivalence constants; "
                "not a strict guaranteed upper bound when potential discontinuities split an element."
            )
        )
