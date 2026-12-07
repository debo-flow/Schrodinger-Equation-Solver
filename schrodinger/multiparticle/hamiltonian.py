"""
Multi-Particle Hamiltonian Builder (Sparse CSR & Matrix-Free) (Milestone 36).

Constructs the general N-particle time-independent Hamiltonian:
    H = sum_i T_i + sum_i V_ext(r_i) + sum_(i < j) V_ij(r_i, r_j)
        [+ optional local single-particle spin/level Hamiltonians H_loc,i]

where each 1D spatial particle i has kinetic operator:
    T_i = -hbar^2 / (2 * m_i) * d^2/dx_i^2
discretized with 2nd-order central finite differences (symmetric tridiagonal,
Dirichlet boundaries) and embedded via sparse Kronecker products or matrix-free
tensor-axis contractions (`LinearOperator`).
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import (
    HamiltonianConstructionError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from .interactions import InteractionGraph, PairInteraction
from .operators import MatrixLike, MultiParticleOperator
from .particles import MultiParticleHilbertSpace, QuantumParticle


@dataclass(frozen=True)
class ExternalPotentialTerm:
    """External single-particle spatial potential V_ext(x_i) acting on particle i."""
    particle_index: int
    evaluator: Callable[[np.ndarray], np.ndarray]
    label: str = "V_ext"

    def evaluate_on_grid(self, coords: np.ndarray) -> np.ndarray:
        vals = np.asarray(self.evaluator(coords), dtype=np.float64).ravel()
        if vals.size != coords.size or not np.all(np.isfinite(vals)):
            raise InvalidPotentialError(
                f"External potential '{self.label}' returned non-finite values or mismatched shape."
            )
        return vals


def build_1d_kinetic_csr(num_points: int, dx: float, mass: float, hbar: float = 1.0) -> sparse.csr_matrix:
    """2nd-order Dirichlet finite-difference kinetic operator T = -hbar^2/(2m) d^2/dx^2."""
    kin = (hbar * hbar) / (2.0 * mass * dx * dx)
    main = np.full(num_points, 2.0 * kin, dtype=np.complex128)
    off = np.full(num_points - 1, -kin, dtype=np.complex128)
    return sparse.diags([off, main, off], offsets=[-1, 0, 1], format="csr")


class MultiParticleHamiltonian:
    """
    Composable N-particle Hamiltonian supporting heterogeneous masses, spins,
    external potentials, arbitrary pairwise interaction graphs, and both sparse
    CSR and matrix-free LinearOperator execution.
    """

    def __init__(
        self,
        hilbert_space: MultiParticleHilbertSpace,
        hbar: float = 1.0,
        external_potentials: Optional[Sequence[ExternalPotentialTerm]] = None,
        interaction_graph: Optional[InteractionGraph] = None,
        local_hamiltonians: Optional[Dict[int, MatrixLike]] = None,
        matrix_free: bool = False
    ):
        if not np.isfinite(hbar) or hbar <= 0.0:
            raise InvalidPhysicalParameterError(f"hbar must be finite and > 0. Got: {hbar}.")
        self.hilbert_space = hilbert_space
        self.hbar = float(hbar)
        self.external_potentials: Tuple[ExternalPotentialTerm, ...] = (
            tuple(external_potentials) if external_potentials is not None else ()
        )
        self.interaction_graph: InteractionGraph = (
            interaction_graph if interaction_graph is not None else InteractionGraph(hilbert_space)
        )
        self.local_hamiltonians: Dict[int, MatrixLike] = (
            dict(local_hamiltonians) if local_hamiltonians is not None else {}
        )
        self.matrix_free = bool(matrix_free)

        self.kinetic_operator: MultiParticleOperator = self._build_kinetic()
        self.external_potential_operator: MultiParticleOperator = self._build_external_potential()
        self.interaction_operator: MultiParticleOperator = self._build_interactions()
        self.local_terms_operator: Optional[MultiParticleOperator] = self._build_local_terms()

        total = self.kinetic_operator + self.external_potential_operator + self.interaction_operator
        if self.local_terms_operator is not None:
            total = total + self.local_terms_operator
        total.name = "H_total"
        self.total_operator: MultiParticleOperator = total

        if not self.total_operator.is_hermitian(tol=1e-10):
            raise HamiltonianConstructionError(
                f"Constructed multi-particle Hamiltonian is not Hermitian "
                f"(error={self.total_operator.hermiticity_error():.3e})."
            )

    @property
    def dim(self) -> int:
        return self.hilbert_space.total_dim

    def _single_particle_spatial_to_local(self, p: QuantumParticle, op_space: sparse.csr_matrix) -> sparse.csr_matrix:
        if p.include_spin_in_hilbert and p.spin_dim > 1:
            return sparse.kron(op_space, sparse.eye(p.spin_dim, dtype=np.complex128, format="csr"), format="csr")
        return op_space

    def _build_kinetic(self) -> MultiParticleOperator:
        hs = self.hilbert_space
        acc: Optional[MultiParticleOperator] = None
        for idx, p in enumerate(hs.particles):
            if p.grid is None:
                continue
            if p.spatial_dim != 1:
                raise HamiltonianConstructionError(
                    f"Automatic spatial kinetic assembly supports 1D grids per particle in v2.1.0; "
                    f"particle '{p.particle_id}' has spatial_dim={p.spatial_dim}."
                )
            t_1d = build_1d_kinetic_csr(p.grid.num_points, p.grid.dx, p.mass, hbar=self.hbar)
            t_loc = self._single_particle_spatial_to_local(p, t_1d)
            emb = MultiParticleOperator.embed_single_particle(
                hs, idx, t_loc, name=f"T_{idx}", matrix_free=self.matrix_free
            )
            acc = emb if acc is None else (acc + emb)

        if acc is None:
            zeros = np.zeros(hs.total_dim, dtype=np.complex128)
            return MultiParticleOperator.from_diagonal(hs, zeros, name="T_zero", matrix_free=self.matrix_free)
        acc.name = "T_total"
        return acc

    def _build_external_potential(self) -> MultiParticleOperator:
        hs = self.hilbert_space
        diag_total = np.zeros(hs.dims, dtype=np.float64)
        for term in self.external_potentials:
            idx = hs.particle_index(term.particle_index)
            p = hs.particles[idx]
            if p.grid is None or p.spatial_dim != 1:
                raise HamiltonianConstructionError(
                    f"ExternalPotentialTerm '{term.label}' requires particle '{p.particle_id}' to have a 1D SpatialGridSpec."
                )
            v_1d = term.evaluate_on_grid(p.grid.coordinates)
            if p.include_spin_in_hilbert and p.spin_dim > 1:
                v_loc = np.repeat(v_1d, p.spin_dim)
            else:
                v_loc = v_1d
            shape = [1] * hs.num_particles
            shape[idx] = hs.dims[idx]
            diag_total += v_loc.reshape(shape)
        return MultiParticleOperator.from_diagonal(
            hs, diag_total.ravel(), name="V_ext_total", matrix_free=self.matrix_free
        )

    def _build_interactions(self) -> MultiParticleOperator:
        hs = self.hilbert_space
        diag_total = np.zeros(hs.dims, dtype=np.float64)
        for edge in self.interaction_graph.edges:
            pi = hs.particles[edge.particle_i]
            pj = hs.particles[edge.particle_j]
            if pi.grid is None or pj.grid is None or pi.spatial_dim != 1 or pj.spatial_dim != 1:
                raise HamiltonianConstructionError(
                    f"Pair interaction '{edge.interaction.name}' requires 1D SpatialGridSpec on both "
                    f"'{pi.particle_id}' and '{pj.particle_id}'."
                )
            xi = pi.grid.coordinates
            xj = pj.grid.coordinates
            # Broadcast (n_i, 1) against (1, n_j)
            v_pair_space = edge.interaction.evaluate_pair(xi[:, None], xj[None, :])
            if pi.include_spin_in_hilbert and pi.spin_dim > 1:
                v_pair_space = np.repeat(v_pair_space, pi.spin_dim, axis=0)
            if pj.include_spin_in_hilbert and pj.spin_dim > 1:
                v_pair_space = np.repeat(v_pair_space, pj.spin_dim, axis=1)

            shape = [1] * hs.num_particles
            shape[edge.particle_i] = hs.dims[edge.particle_i]
            shape[edge.particle_j] = hs.dims[edge.particle_j]
            diag_total += v_pair_space.reshape(shape)

        return MultiParticleOperator.from_diagonal(
            hs, diag_total.ravel(), name="V_int_total", matrix_free=self.matrix_free
        )

    def _build_local_terms(self) -> Optional[MultiParticleOperator]:
        if not self.local_hamiltonians:
            return None
        hs = self.hilbert_space
        acc: Optional[MultiParticleOperator] = None
        for p_sel, mat in self.local_hamiltonians.items():
            idx = hs.particle_index(p_sel)
            emb = MultiParticleOperator.embed_single_particle(
                hs, idx, mat, name=f"H_loc_{idx}", matrix_free=self.matrix_free
            )
            acc = emb if acc is None else (acc + emb)
        if acc is not None:
            acc.name = "H_local_total"
        return acc

    def hermiticity_error(self) -> float:
        return self.total_operator.hermiticity_error()

    def is_hermitian(self, tol: float = 1e-11) -> bool:
        return self.total_operator.is_hermitian(tol=tol)

    def to_sparse(self) -> sparse.csr_matrix:
        return self.total_operator.sparse_matrix

    def to_dense(self) -> np.ndarray:
        return self.total_operator.to_dense()

    def apply(self, state_or_vec: Any) -> np.ndarray:
        return self.total_operator.apply(state_or_vec)
