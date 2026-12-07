"""
Multi-Particle Simulation Engine & High-Level `MultiParticleSystem` API (Milestone 36).

Supports:
  - Dynamic registration of N heterogeneous `QuantumParticle` instances
  - External potential and pairwise interaction registration
  - Sparse CSR and matrix-free Hamiltonian construction
  - Dense (`eigh`) and sparse/matrix-free iterative (`scipy.sparse.linalg.eigsh`)
    eigenvalue/eigenstate solvers with residual verification
  - Optional unitary time-dependent propagation via Krylov `scipy.sparse.linalg.expm_multiply`
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy.sparse.linalg import eigsh, expm_multiply

from schrodinger.exceptions import (
    EigenvalueSolverError,
    InvalidPhysicalParameterError,
    ResourceLimitError
)
from .density_matrix import MultiParticleDensityMatrix
from .exchange import ParticleExchangeEngine
from .hamiltonian import ExternalPotentialTerm, MultiParticleHamiltonian
from .interactions import InteractionGraph, PairInteraction
from .observables import MultiParticleObservables
from .operators import MatrixLike, MultiParticleOperator
from .particles import MultiParticleHilbertSpace, QuantumParticle, SpatialGridSpec
from .states import MultiParticleState
from .two_particle import TwoParticleSystem


SolverMode = Literal["auto", "dense", "sparse_eigsh", "matrix_free_eigsh"]


@dataclass(frozen=True)
class MultiParticleSolverConfig:
    """Configuration for multi-particle time-independent eigenvalue computation."""
    num_eigenvalues: int = 4
    solver_mode: SolverMode = "auto"
    which: str = "SA"
    tol: float = 1e-9
    maxiter: Optional[int] = None
    sigma: Optional[float] = None

    def __post_init__(self) -> None:
        if isinstance(self.num_eigenvalues, bool) or not isinstance(self.num_eigenvalues, int) or self.num_eigenvalues < 1:
            raise InvalidPhysicalParameterError("num_eigenvalues must be an integer >= 1.")
        if self.solver_mode not in ("auto", "dense", "sparse_eigsh", "matrix_free_eigsh"):
            raise InvalidPhysicalParameterError(f"Unsupported solver_mode '{self.solver_mode}'.")


@dataclass(frozen=True)
class MultiParticleResult:
    """Validated eigenstates, eigenvalues, and residuals from a multi-particle solve."""
    hilbert_space: MultiParticleHilbertSpace
    hamiltonian: MultiParticleHamiltonian
    energies: np.ndarray
    states: Tuple[MultiParticleState, ...]
    residuals: np.ndarray
    solver_used: str

    def eigenvalues(self) -> np.ndarray:
        return self.energies.copy()

    def ground_state(self) -> MultiParticleState:
        return self.states[0]

    @property
    def ground_energy(self) -> float:
        return float(self.energies[0])

    @property
    def max_residual(self) -> float:
        return float(np.max(self.residuals)) if self.residuals.size > 0 else 0.0


class MultiParticleSystem:
    """
    High-level builder and solver for N-particle quantum systems.

    Conceptual usage:
        system = MultiParticleSystem()
        system.add_particle(QuantumParticle("p1", mass=1.0, grid=SpatialGridSpec(-4, 4, 24)))
        system.add_particle(QuantumParticle("p2", mass=1.0, grid=SpatialGridSpec(-4, 4, 24)))
        system.add_interaction(HarmonicInteraction(spring_constant=1.0))
        H = system.build_hamiltonian()
        res = system.solve(num_eigenvalues=4)
    """

    def __init__(
        self,
        hbar: float = 1.0,
        max_total_dim: int = MultiParticleHilbertSpace.DEFAULT_MAX_TOTAL_DIM,
        max_dense_dim: int = MultiParticleHilbertSpace.DEFAULT_MAX_DENSE_DIM
    ):
        self.hbar = float(hbar)
        self.max_total_dim = int(max_total_dim)
        self.max_dense_dim = int(max_dense_dim)
        self._particles: List[QuantumParticle] = []
        self._external_specs: List[Tuple[Any, Callable[[np.ndarray], np.ndarray], str]] = []
        self._interaction_specs: List[Tuple[Optional[Any], Optional[Any], PairInteraction]] = []
        self._local_hamiltonian_specs: Dict[Any, MatrixLike] = {}

    def add_particle(self, particle: QuantumParticle) -> int:
        if not isinstance(particle, QuantumParticle):
            raise InvalidPhysicalParameterError("Expected a QuantumParticle instance.")
        if any(p.particle_id == particle.particle_id for p in self._particles):
            raise InvalidPhysicalParameterError(f"Duplicate particle_id '{particle.particle_id}'.")
        self._particles.append(particle)
        return len(self._particles) - 1

    def add_external_potential(
        self,
        particle: Any,
        func: Callable[[np.ndarray], np.ndarray],
        label: str = "V_ext"
    ) -> None:
        self._external_specs.append((particle, func, str(label)))

    def add_harmonic_trap(self, particle: Any, omega: float, center: float = 0.0) -> None:
        """Convenience helper adding 0.5 * m_i * omega^2 * (x - center)^2 for particle i."""
        hs = self.build_hilbert_space()
        idx = hs.particle_index(particle)
        m_i = hs.particles[idx].mass
        w = float(omega)
        c = float(center)
        self.add_external_potential(
            idx,
            lambda x, _m=m_i, _w=w, _c=c: 0.5 * _m * (_w ** 2) * ((x - _c) ** 2),
            label=f"HO(w={w:g})"
        )

    def add_interaction(
        self,
        interaction: PairInteraction,
        particle_a: Optional[Any] = None,
        particle_b: Optional[Any] = None
    ) -> None:
        """
        Adds a pairwise interaction. If `particle_a` and `particle_b` are omitted
        and the system has exactly 2 particles, defaults to pair (0, 1); for N > 2
        particles without explicit indices, applies the interaction to all pairs i < j.
        """
        if not isinstance(interaction, PairInteraction):
            raise InvalidPhysicalParameterError("interaction must inherit from PairInteraction.")
        self._interaction_specs.append((particle_a, particle_b, interaction))

    def add_local_hamiltonian(self, particle: Any, matrix: MatrixLike) -> None:
        """Registers a local single-particle Hamiltonian (e.g., spin Zeeman or level matrix)."""
        self._local_hamiltonian_specs[particle] = matrix

    def build_hilbert_space(self) -> MultiParticleHilbertSpace:
        return MultiParticleHilbertSpace(
            self._particles,
            max_total_dim=self.max_total_dim,
            max_dense_dim=self.max_dense_dim
        )

    def build_interaction_graph(self, hs: Optional[MultiParticleHilbertSpace] = None) -> InteractionGraph:
        space = hs if hs is not None else self.build_hilbert_space()
        graph = InteractionGraph(space)
        for pa, pb, inter in self._interaction_specs:
            if pa is None and pb is None:
                if space.num_particles < 2:
                    raise InvalidPhysicalParameterError("Pairwise interaction requires at least 2 particles.")
                for i in range(space.num_particles):
                    for j in range(i + 1, space.num_particles):
                        graph.add_interaction(i, j, inter)
            elif pa is not None and pb is not None:
                graph.add_interaction(pa, pb, inter)
            else:
                raise InvalidPhysicalParameterError("Specify both particle_a and particle_b, or neither.")
        return graph

    def build_hamiltonian(self, matrix_free: bool = False) -> MultiParticleHamiltonian:
        hs = self.build_hilbert_space()
        ext_terms = [
            ExternalPotentialTerm(hs.particle_index(p_sel), fn, label=lbl)
            for p_sel, fn, lbl in self._external_specs
        ]
        graph = self.build_interaction_graph(hs)
        loc_hams = {hs.particle_index(p_sel): mat for p_sel, mat in self._local_hamiltonian_specs.items()}
        return MultiParticleHamiltonian(
            hilbert_space=hs,
            hbar=self.hbar,
            external_potentials=ext_terms,
            interaction_graph=graph,
            local_hamiltonians=loc_hams,
            matrix_free=matrix_free
        )

    def solve(
        self,
        num_eigenvalues: int = 4,
        config: Optional[MultiParticleSolverConfig] = None
    ) -> MultiParticleResult:
        cfg = config if config is not None else MultiParticleSolverConfig(num_eigenvalues=num_eigenvalues)
        hs = self.build_hilbert_space()
        d = hs.total_dim
        k = min(cfg.num_eigenvalues, d)

        mode = cfg.solver_mode
        if mode == "auto":
            if d <= 256:
                mode = "dense"
            else:
                mode = "sparse_eigsh"

        use_matrix_free = (mode == "matrix_free_eigsh")
        ham = self.build_hamiltonian(matrix_free=use_matrix_free)

        if mode == "dense":
            h_dense = ham.to_dense()
            evals_all, evecs_all = np.linalg.eigh(h_dense)
            evals = np.real(evals_all[:k])
            evecs = evecs_all[:, :k]
            solver_label = "dense_eigh"
        else:
            if k >= d - 1:
                # eigsh requires k < d - 1; fall back to dense if allowed
                hs.require_dense_allowed(context="fallback dense solve for k >= d - 1")
                h_dense = ham.to_dense()
                evals_all, evecs_all = np.linalg.eigh(h_dense)
                evals = np.real(evals_all[:k])
                evecs = evecs_all[:, :k]
                solver_label = "dense_eigh_fallback"
            else:
                op_input = ham.total_operator.linear_operator if use_matrix_free else ham.to_sparse()
                try:
                    evals_raw, evecs_raw = eigsh(
                        op_input,
                        k=k,
                        which=cfg.which,
                        sigma=cfg.sigma if not use_matrix_free else None,
                        tol=cfg.tol,
                        maxiter=cfg.maxiter
                    )
                except Exception as exc:
                    raise EigenvalueSolverError(f"Iterative multi-particle eigsh failed: {exc}") from exc
                order = np.argsort(np.real(evals_raw))
                evals = np.real(evals_raw[order])
                evecs = evecs_raw[:, order]
                solver_label = mode

        states: List[MultiParticleState] = []
        residuals = np.zeros(k, dtype=np.float64)
        for idx in range(k):
            vec = evecs[:, idx].astype(np.complex128)
            vec /= np.linalg.norm(vec)
            # Fix canonical sign using largest-magnitude entry
            pivot = int(np.argmax(np.abs(vec)))
            if np.real(vec[pivot]) < 0.0:
                vec = -vec
            st = MultiParticleState(hs, vec, normalize=False, label=f"|Psi_{idx}>")
            states.append(st)
            h_psi = ham.apply(st)
            res = float(np.linalg.norm(h_psi - evals[idx] * st.amplitudes)) / max(abs(float(evals[idx])), 1.0)
            residuals[idx] = res

        return MultiParticleResult(
            hilbert_space=hs,
            hamiltonian=ham,
            energies=evals,
            states=tuple(states),
            residuals=residuals,
            solver_used=solver_label
        )

    def evolve_state(
        self,
        initial_state: MultiParticleState,
        t_final: float,
        num_steps: int = 20,
        hamiltonian: Optional[MultiParticleHamiltonian] = None
    ) -> Tuple[np.ndarray, Tuple[MultiParticleState, ...]]:
        """
        Optional unitary time evolution |Psi(t)> = exp(-i H t / hbar) |Psi(0)>
        using SciPy's matrix-free Krylov `expm_multiply` (never densifies H).
        """
        if num_steps < 1 or not np.isfinite(t_final):
            raise InvalidPhysicalParameterError("Require finite t_final and num_steps >= 1.")
        ham = hamiltonian if hamiltonian is not None else self.build_hamiltonian(matrix_free=False)
        gen = (-1j / self.hbar) * ham.to_sparse()
        times = np.linspace(0.0, float(t_final), int(num_steps) + 1)
        traj_vecs = expm_multiply(gen, initial_state.amplitudes, start=0.0, stop=float(t_final), num=int(num_steps) + 1)
        states = tuple(
            MultiParticleState(initial_state.hilbert_space, traj_vecs[i], normalize=False, label=f"|Psi(t={times[i]:.3g})>")
            for i in range(times.size)
        )
        return times, states


class MultiParticleEngine:
    """Top-level facade unifying Milestone 36 multi-particle capabilities."""

    system = MultiParticleSystem
    particle = QuantumParticle
    grid = SpatialGridSpec
    hilbert_space = MultiParticleHilbertSpace
    state = MultiParticleState
    operator = MultiParticleOperator
    hamiltonian = MultiParticleHamiltonian
    two_particle = TwoParticleSystem
    observables = MultiParticleObservables
    density_matrix = MultiParticleDensityMatrix
    exchange = ParticleExchangeEngine
