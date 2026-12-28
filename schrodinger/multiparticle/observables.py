"""
Many-Particle Quantum Observables, Expectations & Variances (Milestone 36).

Computes particle-specific and system-wide observables:
  - Position <x_i>, Var(x_i)
  - Hermitian finite-difference momentum <p_i>, Var(p_i)
  - Kinetic energy <T_i>, total <T>
  - External potential <V_ext>, pairwise interaction energy <V_int>, total energy <H>
  - Spin observables <S_{i,x}>, <S_{i,y}>, <S_{i,z}>, <S_i^2> (reusing Milestone 31 `SpinOperators`)
  - Two-particle spatial correlation Cov(x_i, x_j) = <x_i x_j> - <x_i><x_j>

All calculations strictly validate state normalization prior to computing expectations.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Literal, Tuple
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.spin.operators import SpinOperators
from .hamiltonian import MultiParticleHamiltonian, build_1d_kinetic_csr
from .operators import MultiParticleOperator
from .particles import MultiParticleHilbertSpace
from .states import MultiParticleState


@dataclass(frozen=True)
class ObservableExpectation:
    """Expectation value, variance, and standard deviation of a Hermitian observable."""
    name: str
    value: float
    variance: float
    std: float


class MultiParticleObservables:
    """Factory and evaluator for single-particle and system-wide multi-particle observables."""

    @staticmethod
    def _require_normalized(state: MultiParticleState) -> None:
        if not state.is_normalized(tol=1e-8):
            raise NormalizationError(
                f"State '{state.label}' must be normalized before evaluating observables (norm={state.norm:.6g})."
            )

    @staticmethod
    def position_operator(
        hilbert_space: MultiParticleHilbertSpace,
        particle: Any,
        matrix_free: bool = False
    ) -> MultiParticleOperator:
        idx = hilbert_space.particle_index(particle)
        p = hilbert_space.particles[idx]
        if p.grid is None or p.spatial_dim != 1:
            raise InvalidPhysicalParameterError(
                f"Position operator requires 1D SpatialGridSpec on particle '{p.particle_id}'."
            )
        coords = p.grid.coordinates
        if p.include_spin_in_hilbert and p.spin_dim > 1:
            coords = np.repeat(coords, p.spin_dim)
        x_loc = sparse.diags(coords.astype(np.complex128), format="csr")
        return MultiParticleOperator.embed_single_particle(
            hilbert_space, idx, x_loc, name="x", matrix_free=matrix_free
        )

    @staticmethod
    def momentum_operator(
        hilbert_space: MultiParticleHilbertSpace,
        particle: Any,
        hbar: float = 1.0,
        matrix_free: bool = False
    ) -> MultiParticleOperator:
        """Hermitian centered finite-difference momentum operator p_i = -i * hbar * d/dx_i."""
        idx = hilbert_space.particle_index(particle)
        p = hilbert_space.particles[idx]
        if p.grid is None or p.spatial_dim != 1:
            raise InvalidPhysicalParameterError(
                f"Momentum operator requires 1D SpatialGridSpec on particle '{p.particle_id}'."
            )
        n = p.grid.num_points
        c = -1j * float(hbar) / (2.0 * p.grid.dx)
        upper = np.full(n - 1, c, dtype=np.complex128)
        lower = np.full(n - 1, -c, dtype=np.complex128)
        p_space = sparse.diags([lower, upper], offsets=[-1, 1], format="csr")
        if p.include_spin_in_hilbert and p.spin_dim > 1:
            p_loc = sparse.kron(p_space, sparse.eye(p.spin_dim, dtype=np.complex128, format="csr"), format="csr")
        else:
            p_loc = p_space
        return MultiParticleOperator.embed_single_particle(
            hilbert_space, idx, p_loc, name="p", matrix_free=matrix_free
        )

    @staticmethod
    def spin_operator(
        hilbert_space: MultiParticleHilbertSpace,
        particle: Any,
        component: Literal["x", "y", "z", "squared"],
        hbar: float = 1.0,
        matrix_free: bool = False
    ) -> MultiParticleOperator:
        """Embeds Milestone 31 `SpinOperators` (S_x, S_y, S_z, S^2) for particle i into H_total."""
        idx = hilbert_space.particle_index(particle)
        p = hilbert_space.particles[idx]
        if p.grid is not None and not p.include_spin_in_hilbert:
            raise InvalidPhysicalParameterError(
                f"Particle '{p.particle_id}' does not include spin in its Hilbert space "
                "(set include_spin_in_hilbert=True or use a pure spin particle)."
            )
        ops = SpinOperators(s=p.spin, hbar=hbar)
        comp_map = {"x": ops.S_x, "y": ops.S_y, "z": ops.S_z, "squared": ops.S_squared}
        if component not in comp_map:
            raise InvalidPhysicalParameterError(f"Invalid spin component '{component}'. Use x, y, z, or squared.")
        s_mat = sparse.csr_matrix(comp_map[component].to_dense())
        if p.grid is not None:
            s_loc = sparse.kron(sparse.eye(p.grid.spatial_hilbert_dim, dtype=np.complex128, format="csr"), s_mat, format="csr")
        else:
            s_loc = s_mat
        return MultiParticleOperator.embed_single_particle(
            hilbert_space, idx, s_loc, name=f"S_{component}", matrix_free=matrix_free
        )

    @classmethod
    def evaluate(cls, operator: MultiParticleOperator, state: MultiParticleState) -> ObservableExpectation:
        cls._require_normalized(state)
        val = float(np.real(operator.expectation(state, require_normalized=True)))
        var = float(operator.variance(state, require_normalized=True))
        return ObservableExpectation(name=operator.name, value=val, variance=var, std=math.sqrt(max(0.0, var)))

    @classmethod
    def energy_breakdown(
        cls,
        hamiltonian: MultiParticleHamiltonian,
        state: MultiParticleState
    ) -> Dict[str, ObservableExpectation]:
        """Computes <T>, <V_ext>, <V_int>, and <H_total> with exact variances."""
        cls._require_normalized(state)
        return {
            "kinetic": cls.evaluate(hamiltonian.kinetic_operator, state),
            "external_potential": cls.evaluate(hamiltonian.external_potential_operator, state),
            "interaction": cls.evaluate(hamiltonian.interaction_operator, state),
            "total_energy": cls.evaluate(hamiltonian.total_operator, state)
        }

    @classmethod
    def particle_position_covariance(
        cls,
        state: MultiParticleState,
        particle_a: Any,
        particle_b: Any
    ) -> float:
        """Computes spatial position covariance Cov(x_a, x_b) = <x_a x_b> - <x_a><x_b>."""
        cls._require_normalized(state)
        hs = state.hilbert_space
        xa = cls.position_operator(hs, particle_a, matrix_free=True)
        xb = cls.position_operator(hs, particle_b, matrix_free=True)
        mean_a = float(np.real(xa.expectation(state)))
        mean_b = float(np.real(xb.expectation(state)))
        ab_val = float(np.real(np.vdot(state.amplitudes, xa.apply(xb.apply(state)))))
        return float(ab_val - mean_a * mean_b)

    @classmethod
    def marginal_spatial_probability(cls, state: MultiParticleState, particle: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Computes single-particle spatial probability distribution P_i(x_i) by summing over all other particles."""
        cls._require_normalized(state)
        hs = state.hilbert_space
        idx = hs.particle_index(particle)
        p = hs.particles[idx]
        if p.grid is None or p.spatial_dim != 1:
            raise InvalidPhysicalParameterError(f"Particle '{p.particle_id}' has no 1D SpatialGridSpec.")
        prob_tensor = np.abs(state.as_tensor()) ** 2
        sum_axes = tuple(ax for ax in range(hs.num_particles) if ax != idx)
        marg = np.sum(prob_tensor, axis=sum_axes) if sum_axes else prob_tensor
        if p.include_spin_in_hilbert and p.spin_dim > 1:
            marg = np.sum(marg.reshape(p.grid.num_points, p.spin_dim), axis=1)
        return p.grid.coordinates, np.asarray(marg, dtype=np.float64)
