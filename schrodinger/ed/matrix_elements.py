"""
One-Body & Two-Body Second-Quantized Matrix Elements (Milestone 40).

INDEX & NORMALIZATION CONVENTION (`PHYSICISTS_NOTATION_PAIR_HALF`):
  All second-quantized Hamiltonians in `schrodinger.ed` use physicists' notation:

      H = sum_{p, q} h_{pq} a_p^dag a_q
        + (1/2) sum_{p, q, r, s} V_{pqrs} a_p^dag a_q^dag a_s a_r

  where:
      h_{pq}   = <p | T + V_ext | q>
      V_{pqrs} = <p, q | V | r, s>
               = int dx1 dx2 phi_p*(x1) phi_q*(x2) V(x1, x2) phi_r(x1) phi_s(x2).

  Notice the operator ordering `a_p^dag a_q^dag a_s a_r` (with `s` acting before `r`
  on the right, matching `q` pairing with `s` and `p` pairing with `r`):
    - On two fermions |a, b> (a < b):  <ab | H_2 | ab> = V_{abab} - V_{abba} (exact direct - exchange).
    - On two bosons |a, b> (a != b):   <ab | H_2 | ab> = V_{abab} + V_{abba} (exact direct + exchange).
    - On two bosons |a, a>:            <aa | H_2 | aa> = V_{aaaa} (exact single pair energy, no double counting).
    - Hermiticity condition:           h_{pq} == conj(h_{qp}) and V_{pqrs} == conj(V_{rspq}).

Contact Interaction Scope Note:
  A zero-range contact interaction V(x1, x2) = g * delta(x1 - x2) is mathematically
  well-defined as a quadratic form in 1D (giving V_{pqrs} = g * int phi_p* phi_q* phi_r phi_s dx).
  In 2D/3D, bare delta potentials require ultraviolet renormalization / pseudopotentials
  and are NOT silently substituted by a naive point integral here.

Singular Interaction Policy:
  Unregularized 1/|x1 - x2| Coulomb potentials diverge on the coincidence line x1 == x2
  on a 1D spatial grid. This module NEVER silently inserts an arbitrary softening parameter;
  callers must either pass an explicit finite softening parameter `softening > 0`
  (V(r) = g / sqrt(r^2 + softening^2)) or provide pre-computed analytic integrals.
"""

from dataclasses import dataclass
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import HamiltonianConstructionError, InvalidPhysicalParameterError
from schrodinger.multiparticle.interactions import PairInteraction


INTERACTION_INDEX_CONVENTION: str = "PHYSICISTS_NOTATION_PAIR_HALF"


class OneBodyMatrixElements:
    """Computes, validates, and stores Hermitian single-particle matrix elements h_{pq} = <p|h|q>."""

    def __init__(
        self,
        matrix: np.ndarray,
        tol: float = 1e-10,
        validate_hermitian: bool = True,
        label: str = "h1"
    ):
        arr = np.asarray(matrix, dtype=np.complex128)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
            raise InvalidPhysicalParameterError(f"One-body matrix must be non-empty square 2D; got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise InvalidPhysicalParameterError("One-body matrix elements contain NaN or Inf.")
        herm_err = float(np.max(np.abs(arr - arr.conj().T)))
        if validate_hermitian and herm_err > tol:
            raise HamiltonianConstructionError(
                f"One-body matrix '{label}' is not Hermitian (max |h - h†| = {herm_err:.3e} > {tol:.1e})."
            )
        self.matrix: np.ndarray = arr.copy()
        self.num_modes: int = arr.shape[0]
        self.hermiticity_error: float = herm_err
        self.label: str = str(label)

    def nonzero_terms(self, zero_tol: float = 1e-15) -> List[Tuple[int, int, complex]]:
        """Returns sparse list of (p, q, h_pq) with |h_pq| > zero_tol."""
        nz_p, nz_q = np.nonzero(np.abs(self.matrix) > zero_tol)
        return [(int(p), int(q), complex(self.matrix[p, q])) for p, q in zip(nz_p, nz_q)]

    @classmethod
    def diagonal(cls, energies: Sequence[float], label: str = "h1_diag") -> "OneBodyMatrixElements":
        vals = np.asarray(energies, dtype=np.complex128).ravel()
        if np.max(np.abs(np.imag(vals))) > 1e-12:
            raise HamiltonianConstructionError("Diagonal one-body energies must be real for Hermiticity.")
        return cls(np.diag(np.real(vals)), label=label)

    @classmethod
    def harmonic_oscillator_eigenbasis(
        cls,
        num_modes: int,
        omega: float = 1.0,
        hbar: float = 1.0
    ) -> "OneBodyMatrixElements":
        """Analytic diagonal 1D harmonic oscillator energies E_n = hbar * omega * (n + 1/2)."""
        if num_modes < 1 or omega <= 0.0 or hbar <= 0.0:
            raise InvalidPhysicalParameterError("Require num_modes >= 1, omega > 0, hbar > 0.")
        energies = [hbar * omega * (n + 0.5) for n in range(int(num_modes))]
        return cls.diagonal(energies, label=f"HO_1D(w={omega})")

    @classmethod
    def tight_binding_1d(
        cls,
        num_sites: int,
        hopping_t: complex = 1.0,
        onsite_energies: Optional[Sequence[float]] = None,
        periodic: bool = False
    ) -> "OneBodyMatrixElements":
        """1D chain one-body matrix h_{i,i+1} = -t, h_{i+1,i} = -t* (supports complex Peierls phases)."""
        m = int(num_sites)
        if m < 1:
            raise InvalidPhysicalParameterError("num_sites must be >= 1.")
        mat = np.zeros((m, m), dtype=np.complex128)
        if onsite_energies is not None:
            if len(onsite_energies) != m:
                raise InvalidPhysicalParameterError("onsite_energies length must equal num_sites.")
            for i, e_i in enumerate(onsite_energies):
                mat[i, i] = float(e_i)
        t_c = complex(hopping_t)
        bonds = m if (periodic and m > 2) else max(0, m - 1)
        for i in range(bonds):
            j = (i + 1) % m
            mat[i, j] -= t_c
            mat[j, i] -= np.conj(t_c)
        return cls(mat, label=f"TightBinding1D(M={m})")

    @classmethod
    def from_spatial_orbitals_1d(
        cls,
        x_grid: np.ndarray,
        orbitals: np.ndarray,
        v_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        mass: float = 1.0,
        hbar: float = 1.0,
        include_kinetic: bool = True,
        ortho_tol: float = 1e-4,
        label: str = "h1_spatial_1d"
    ) -> "OneBodyMatrixElements":
        """
        Computes h_{pq} = int phi_p*(x) [ -(hbar^2/2m) d^2/dx^2 + V_ext(x) ] phi_q(x) dx
        on a uniform 1D grid via integration by parts for kinetic energy:
            T_{pq} = (hbar^2 / 2m) int (d phi_p* / dx)(d phi_q / dx) dx
        which guarantees exact discrete Hermiticity T_{pq} == conj(T_{qp})!
        Validates approximate orthonormality of supplied orbitals on the grid.
        """
        x = np.asarray(x_grid, dtype=np.float64).ravel()
        orbs = np.asarray(orbitals, dtype=np.complex128)
        if x.size < 4:
            raise InvalidPhysicalParameterError("x_grid must contain at least 4 points.")
        if orbs.ndim != 2 or orbs.shape[1] != x.size:
            raise InvalidPhysicalParameterError(f"orbitals must have shape (M, len(x_grid)); got {orbs.shape}.")
        if mass <= 0.0 or hbar <= 0.0:
            raise InvalidPhysicalParameterError("mass and hbar must be > 0.")

        m = orbs.shape[0]
        # Verify orbital orthonormality on grid
        ov = np.zeros((m, m), dtype=np.complex128)
        for p in range(m):
            for q in range(m):
                ov[p, q] = np.trapezoid(np.conj(orbs[p]) * orbs[q], x) if hasattr(np, "trapezoid") else np.trapz(np.conj(orbs[p]) * orbs[q], x)
        ov_err = float(np.max(np.abs(ov - np.eye(m))))
        if ov_err > ortho_tol:
            raise InvalidPhysicalParameterError(
                f"Supplied spatial orbitals are not orthonormal on x_grid (max |<p|q> - delta_pq| = {ov_err:.3e} > {ortho_tol:.1e})."
            )

        mat = np.zeros((m, m), dtype=np.complex128)
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        if include_kinetic:
            dorbs = np.gradient(orbs, x, axis=1, edge_order=2)
            kin_pref = (hbar * hbar) / (2.0 * mass)
            for p in range(m):
                for q in range(p, m):
                    val = kin_pref * complex(trap(np.conj(dorbs[p]) * dorbs[q], x))
                    mat[p, q] += val
                    if p != q:
                        mat[q, p] += np.conj(val)

        if v_ext is not None:
            v_arr = np.asarray(v_ext(x), dtype=np.complex128).ravel()
            if v_arr.size != x.size or not np.all(np.isfinite(v_arr)):
                raise InvalidPhysicalParameterError("v_ext(x_grid) must return finite array matching x_grid.")
            for p in range(m):
                for q in range(p, m):
                    val = complex(trap(np.conj(orbs[p]) * v_arr * orbs[q], x))
                    mat[p, q] += val
                    if p != q:
                        mat[q, p] += np.conj(val)

        return cls(mat, label=label)


@dataclass
class SparseTwoBodyTensor:
    """
    Sparse storage for nonzero two-body interaction integrals V_{pqrs} = <p,q|V|r,s>
    in physicists' notation: H_2 = (1/2) sum V_{pqrs} a_p^dag a_q^dag a_s a_r.
    Avoids O(M^4) dense allocations for local or sparse interactions.
    """
    num_modes: int
    entries: Dict[Tuple[int, int, int, int], complex]
    label: str = "V2"
    convention: str = INTERACTION_INDEX_CONVENTION
    note: str = ""

    def __post_init__(self) -> None:
        m = int(self.num_modes)
        if m < 1:
            raise InvalidPhysicalParameterError("num_modes must be >= 1.")
        cleaned: Dict[Tuple[int, int, int, int], complex] = {}
        for idx, val in self.entries.items():
            if len(idx) != 4:
                raise InvalidPhysicalParameterError(f"Two-body index must be a 4-tuple (p,q,r,s); got {idx!r}.")
            p, q, r, s = (int(idx[0]), int(idx[1]), int(idx[2]), int(idx[3]))
            if any(k < 0 or k >= m for k in (p, q, r, s)):
                raise InvalidPhysicalParameterError(f"Index {(p, q, r, s)} out of range for M={m} modes.")
            c = complex(val)
            if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                raise InvalidPhysicalParameterError(f"Non-finite interaction integral at {(p, q, r, s)}.")
            if abs(c) > 1e-15:
                cleaned[(p, q, r, s)] = cleaned.get((p, q, r, s), 0.0j) + c
                if abs(cleaned[(p, q, r, s)]) <= 1e-15:
                    del cleaned[(p, q, r, s)]
        self.entries = cleaned

    @property
    def nnz(self) -> int:
        return len(self.entries)

    def hermiticity_error(self) -> float:
        """Checks V_{pqrs} == conj(V_{rspq}) across stored entries."""
        err = 0.0
        for (p, q, r, s), val in self.entries.items():
            conj_partner = self.entries.get((r, s, p, q), 0.0j)
            err = max(err, abs(val - np.conj(conj_partner)))
        return float(err)

    def particle_exchange_symmetry_error(self) -> float:
        """Checks identical-particle pair symmetry V_{pqrs} == V_{qpsr} (V(r1, r2) == V(r2, r1))."""
        err = 0.0
        for (p, q, r, s), val in self.entries.items():
            swap_partner = self.entries.get((q, p, s, r), 0.0j)
            err = max(err, abs(val - swap_partner))
        return float(err)

    def validate(self, tol: float = 1e-10, require_exchange_symmetry: bool = True) -> None:
        h_err = self.hermiticity_error()
        if h_err > tol:
            raise HamiltonianConstructionError(
                f"Two-body tensor '{self.label}' violates Hermiticity V_pqrs == conj(V_rspq) "
                f"(max error = {h_err:.3e} > {tol:.1e})."
            )
        if require_exchange_symmetry:
            ex_err = self.particle_exchange_symmetry_error()
            if ex_err > tol:
                raise HamiltonianConstructionError(
                    f"Two-body tensor '{self.label}' violates pair-exchange symmetry V_pqrs == V_qpsr "
                    f"(max error = {ex_err:.3e} > {tol:.1e})."
                )

    def to_dense(self, max_elements: int = 2_000_000) -> np.ndarray:
        m = self.num_modes
        if m ** 4 > max_elements:
            raise InvalidPhysicalParameterError(
                f"Refusing to densify ({m}^4 = {m ** 4:,}) two-body tensor (exceeds max_elements={max_elements:,})."
            )
        arr = np.zeros((m, m, m, m), dtype=np.complex128)
        for (p, q, r, s), val in self.entries.items():
            arr[p, q, r, s] = val
        return arr

    @classmethod
    def from_dense(cls, tensor: np.ndarray, label: str = "V2_dense", zero_tol: float = 1e-15) -> "SparseTwoBodyTensor":
        arr = np.asarray(tensor, dtype=np.complex128)
        if arr.ndim != 4 or len(set(arr.shape)) != 1:
            raise InvalidPhysicalParameterError(f"Dense two-body tensor must be (M, M, M, M); got {arr.shape}.")
        nz = np.argwhere(np.abs(arr) > zero_tol)
        entries = {(int(p), int(q), int(r), int(s)): complex(arr[p, q, r, s]) for p, q, r, s in nz}
        return cls(num_modes=arr.shape[0], entries=entries, label=label)

    def scaled(self, factor: complex) -> "SparseTwoBodyTensor":
        c = complex(factor)
        return SparseTwoBodyTensor(
            num_modes=self.num_modes,
            entries={k: c * v for k, v in self.entries.items()},
            label=f"({factor})*{self.label}",
            convention=self.convention,
            note=self.note
        )


class TwoBodyInteractionElements:
    """Factory for physically validated sparse two-body interaction tensors V_{pqrs}."""

    @staticmethod
    def density_density(
        num_modes: int,
        pair_couplings: Dict[Tuple[int, int], float],
        onsite_u: Optional[Sequence[float]] = None,
        label: str = "V_density_density"
    ) -> SparseTwoBodyTensor:
        """
        Builds exact density-density two-body tensor:
            H_2 = (1/2) sum_p U_p n_p(n_p - 1) + sum_{p < q} V_{pq} n_p n_q.
        Avoids double counting by placing V_{pq} on both (p,q,p,q) and (q,p,q,p)
        so the global (1/2) prefactor yields exact +V_{pq} n_p n_q!
        """
        entries: Dict[Tuple[int, int, int, int], complex] = {}
        if onsite_u is not None:
            if len(onsite_u) != num_modes:
                raise InvalidPhysicalParameterError("onsite_u length must match num_modes.")
            for p, u_p in enumerate(onsite_u):
                if abs(u_p) > 1e-15:
                    entries[(p, p, p, p)] = complex(float(u_p))
        for (p, q), v_pq in pair_couplings.items():
            pi, qi = int(p), int(q)
            if pi == qi:
                entries[(pi, pi, pi, pi)] = entries.get((pi, pi, pi, pi), 0.0j) + complex(float(v_pq))
            else:
                entries[(pi, qi, pi, qi)] = entries.get((pi, qi, pi, qi), 0.0j) + complex(float(v_pq))
                entries[(qi, pi, qi, pi)] = entries.get((qi, pi, qi, pi), 0.0j) + complex(float(v_pq))
        ten = SparseTwoBodyTensor(num_modes=num_modes, entries=entries, label=label)
        ten.validate()
        return ten

    @staticmethod
    def contact_1d(
        x_grid: np.ndarray,
        orbitals: np.ndarray,
        coupling_g: float,
        zero_tol: float = 1e-13
    ) -> SparseTwoBodyTensor:
        """
        Exact 1D zero-range contact interaction V(x1, x2) = g * delta(x1 - x2):
            V_{pqrs} = g * int phi_p*(x) phi_q*(x) phi_r(x) phi_s(x) dx.
        Valid strictly in 1D (where delta(x1 - x2) is a well-defined quadratic form).
        """
        x = np.asarray(x_grid, dtype=np.float64).ravel()
        orbs = np.asarray(orbitals, dtype=np.complex128)
        if orbs.ndim != 2 or orbs.shape[1] != x.size:
            raise InvalidPhysicalParameterError("orbitals must have shape (M, len(x_grid)).")
        m = orbs.shape[0]
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        g = float(coupling_g)
        entries: Dict[Tuple[int, int, int, int], complex] = {}
        for p in range(m):
            cp = np.conj(orbs[p])
            for q in range(m):
                cpq = cp * np.conj(orbs[q])
                for r in range(m):
                    cpqr = cpq * orbs[r]
                    for s in range(m):
                        val = g * complex(trap(cpqr * orbs[s], x))
                        if abs(val) > zero_tol:
                            entries[(p, q, r, s)] = val
        ten = SparseTwoBodyTensor(
            num_modes=m,
            entries=entries,
            label=f"Contact1D(g={g})",
            note="1D contact interaction V(x1, x2) = g * delta(x1 - x2); 2D/3D bare contact not supported without renormalization."
        )
        ten.validate()
        return ten

    @staticmethod
    def from_spatial_pair_potential_1d(
        x_grid: np.ndarray,
        orbitals: np.ndarray,
        potential_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        label: str = "V_pair_1d",
        zero_tol: float = 1e-13
    ) -> SparseTwoBodyTensor:
        """
        Computes V_{pqrs} = int dx1 dx2 phi_p*(x1) phi_q*(x2) V(x1, x2) phi_r(x1) phi_s(x2)
        in O(M^2 N_x^2 + M^4 N_x) via two-step index contraction.
        Explicitly rejects non-finite (singular at x1 == x2) or asymmetric potentials
        rather than silently regularizing them.
        """
        x = np.asarray(x_grid, dtype=np.float64).ravel()
        orbs = np.asarray(orbitals, dtype=np.complex128)
        if orbs.ndim != 2 or orbs.shape[1] != x.size:
            raise InvalidPhysicalParameterError("orbitals must have shape (M, len(x_grid)).")
        m, nx = orbs.shape

        v_mat = np.asarray(potential_fn(x[:, None], x[None, :]), dtype=np.complex128)
        if v_mat.shape != (nx, nx):
            raise InvalidPhysicalParameterError(f"potential_fn must return ({nx}, {nx}); got {v_mat.shape}.")
        if not np.all(np.isfinite(v_mat)):
            raise HamiltonianConstructionError(
                f"Pair potential '{label}' produced NaN/Inf on grid (e.g., unregularized 1/|x1-x2| singularity). "
                "Supply an explicit finite softening parameter or analytic integrals instead."
            )
        if float(np.max(np.abs(v_mat - v_mat.T))) > 1e-10:
            raise HamiltonianConstructionError(f"Pair potential '{label}' is not symmetric: V(x1,x2) != V(x2,x1).")

        # Trapezoidal integration weights on x_grid
        w = np.zeros(nx, dtype=np.float64)
        dx = np.diff(x)
        w[0] = 0.5 * dx[0]
        w[-1] = 0.5 * dx[-1]
        w[1:-1] = 0.5 * (dx[:-1] + dx[1:])

        # Step 1: T[p, r, j] = sum_i w[i] phi_p*(x_i) phi_r(x_i) V(x_i, x_j)
        pair_pr = np.conj(orbs)[:, None, :] * orbs[None, :, :]  # (M, M, nx)
        weighted_v = w[:, None] * v_mat                         # (nx, nx)
        t_prj = np.einsum("pri,ij->prj", pair_pr, weighted_v, optimize=True)

        # Step 2: V[p, q, r, s] = sum_j w[j] T[p, r, j] phi_q*(x_j) phi_s(x_j)
        pair_qs_w = pair_pr * w[None, None, :]                  # (M, M, nx)
        v_full = np.einsum("prj,qsj->pqrs", t_prj, pair_qs_w, optimize=True)

        ten = SparseTwoBodyTensor.from_dense(v_full, label=label, zero_tol=zero_tol)
        ten.validate()
        return ten

    @classmethod
    def gaussian_1d(cls, x_grid: np.ndarray, orbitals: np.ndarray, strength: float, width: float) -> SparseTwoBodyTensor:
        if width <= 0.0:
            raise InvalidPhysicalParameterError("Gaussian width must be > 0.")
        g, a = float(strength), float(width)
        return cls.from_spatial_pair_potential_1d(
            x_grid, orbitals, lambda x1, x2: g * np.exp(-((x1 - x2) ** 2) / (2.0 * a * a)),
            label=f"Gaussian1D(g={g},a={a})"
        )

    @classmethod
    def harmonic_1d(cls, x_grid: np.ndarray, orbitals: np.ndarray, spring_k: float) -> SparseTwoBodyTensor:
        k = float(spring_k)
        return cls.from_spatial_pair_potential_1d(
            x_grid, orbitals, lambda x1, x2: 0.5 * k * ((x1 - x2) ** 2),
            label=f"HarmonicPair1D(k={k})"
        )

    @classmethod
    def softened_coulomb_1d(
        cls,
        x_grid: np.ndarray,
        orbitals: np.ndarray,
        coupling_g: float = 1.0,
        softening: float = 0.5
    ) -> SparseTwoBodyTensor:
        """Explicitly softened 1D Coulomb interaction g / sqrt((x1 - x2)^2 + softening^2)."""
        if softening <= 0.0:
            raise InvalidPhysicalParameterError(
                "1D Coulomb interaction requires explicit softening > 0 to remain finite at x1 == x2."
            )
        g, eps = float(coupling_g), float(softening)
        return cls.from_spatial_pair_potential_1d(
            x_grid, orbitals, lambda x1, x2: g / np.sqrt((x1 - x2) ** 2 + eps * eps),
            label=f"SoftCoulomb1D(g={g},eps={eps})"
        )
