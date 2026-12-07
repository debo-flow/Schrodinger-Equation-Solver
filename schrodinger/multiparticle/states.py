"""
Multi-Particle Quantum State Representation (Milestone 36).

Supports:
  - Separable product states: |Psi> = |psi_0> (x) |psi_1> (x) ... (x) |psi_{N-1}>
  - Arbitrary superpositions & entangled composite states (never assuming separability)
  - Normalization, inner products, overlaps, orthogonality, basis decomposition
  - Bipartite Schmidt decomposition / separability diagnostics
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from .particles import MultiParticleHilbertSpace


class MultiParticleState:
    """Complex state vector |Psi> residing in a `MultiParticleHilbertSpace`."""

    def __init__(
        self,
        hilbert_space: MultiParticleHilbertSpace,
        amplitudes: np.ndarray,
        normalize: bool = True,
        label: str = "|Psi>",
        known_product: Optional[bool] = None
    ):
        self.hilbert_space = hilbert_space
        vec = np.asarray(amplitudes, dtype=np.complex128).ravel()
        if vec.size != hilbert_space.total_dim:
            raise InvalidPhysicalParameterError(
                f"State vector length {vec.size} != Hilbert space total_dim {hilbert_space.total_dim}."
            )
        if not np.all(np.isfinite(vec)):
            raise InvalidPhysicalParameterError("State amplitudes contain NaN or Inf.")
        nrm = float(np.linalg.norm(vec))
        if nrm <= 1e-15:
            raise NormalizationError("Cannot construct a zero-norm multi-particle quantum state.")
        if normalize:
            vec = vec / nrm
        self.amplitudes: np.ndarray = vec.copy()
        self.label: str = str(label)
        self._known_product: Optional[bool] = known_product

    @property
    def dim(self) -> int:
        return self.hilbert_space.total_dim

    @property
    def num_particles(self) -> int:
        return self.hilbert_space.num_particles

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.amplitudes))

    def is_normalized(self, tol: float = 1e-10) -> bool:
        return abs(self.norm - 1.0) <= tol

    def normalized(self) -> "MultiParticleState":
        return MultiParticleState(
            self.hilbert_space, self.amplitudes, normalize=True, label=self.label, known_product=self._known_product
        )

    def as_tensor(self) -> np.ndarray:
        """Reshapes amplitudes into rank-N tensor with shape (d_0, d_1, ..., d_{N-1})."""
        return self.amplitudes.reshape(self.hilbert_space.dims)

    def probabilities(self) -> np.ndarray:
        """Basis measurement probabilities |c_I|^2 in the composite computational basis."""
        return np.abs(self.amplitudes) ** 2

    def inner_product(self, other: "MultiParticleState") -> complex:
        """Dirac inner product <self | other> = sum_I conj(self_I) * other_I."""
        self._check_compatible(other)
        return complex(np.vdot(self.amplitudes, other.amplitudes))

    def overlap(self, other: "MultiParticleState") -> float:
        """Fidelity overlap |<self | other>|^2 in [0, 1] for normalized states."""
        ip = self.inner_product(other)
        return float(abs(ip) ** 2)

    def is_orthogonal(self, other: "MultiParticleState", tol: float = 1e-10) -> bool:
        return abs(self.inner_product(other)) <= tol

    def basis_decomposition(self, threshold: float = 1e-12) -> Dict[str, complex]:
        """Returns non-negligible amplitudes keyed by multi-index ket label |i_0,...,i_{N-1}>."""
        out: Dict[str, complex] = {}
        for idx, amp in enumerate(self.amplitudes):
            if abs(amp) >= threshold:
                out[self.hilbert_space.basis_label(idx)] = complex(amp)
        return out

    def schmidt_values(self, subsystem_a: Sequence[int]) -> np.ndarray:
        """
        Computes Schmidt singular values across bipartition (subsystem_a | complement)
        for a pure state. A state is separable across this cut iff exactly 1 Schmidt
        value is nonzero (within numerical tolerance).
        """
        if not self.is_normalized(tol=1e-8):
            raise NormalizationError("Schmidt decomposition requires a normalized state.")
        n = self.num_particles
        axes_a = [self.hilbert_space.particle_index(a) for a in subsystem_a]
        if len(axes_a) == 0 or len(axes_a) == n or len(set(axes_a)) != len(axes_a):
            raise InvalidPhysicalParameterError("subsystem_a must be a non-empty proper subset of particles.")
        axes_b = [i for i in range(n) if i not in axes_a]
        tensor = np.transpose(self.as_tensor(), axes_a + axes_b)
        dim_a = int(np.prod([self.hilbert_space.dims[i] for i in axes_a]))
        dim_b = int(np.prod([self.hilbert_space.dims[i] for i in axes_b]))
        mat = tensor.reshape(dim_a, dim_b)
        return np.linalg.svd(mat, compute_uv=False)

    def is_separable_bipartition(self, subsystem_a: Sequence[int], tol: float = 1e-8) -> bool:
        """True iff the pure state factorizes across (subsystem_a | complement)."""
        sv = self.schmidt_values(subsystem_a)
        return int(np.sum(sv > tol)) == 1

    def is_product_state(self, tol: float = 1e-8) -> bool:
        """
        Checks full N-partite separability by testing every single-particle cut
        ({i} | rest). A pure N-particle state is a full product state iff every
        single-particle reduced state has Schmidt rank 1.
        """
        if self.num_particles == 1:
            return True
        return all(self.is_separable_bipartition([i], tol=tol) for i in range(self.num_particles))

    @classmethod
    def product_state(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        single_particle_states: Sequence[np.ndarray],
        normalize: bool = True,
        label: str = "|psi_0>(x)...(x)|psi_{N-1}>"
    ) -> "MultiParticleState":
        """Constructs tensor-product state |psi_0> (x) |psi_1> (x) ... (x) |psi_{N-1}>."""
        if len(single_particle_states) != hilbert_space.num_particles:
            raise InvalidPhysicalParameterError(
                f"Expected {hilbert_space.num_particles} single-particle vectors, got {len(single_particle_states)}."
            )
        acc: Optional[np.ndarray] = None
        for idx, (st, expected_dim) in enumerate(zip(single_particle_states, hilbert_space.dims)):
            vec = np.asarray(st, dtype=np.complex128).ravel()
            if vec.size != expected_dim:
                raise InvalidPhysicalParameterError(
                    f"Single-particle state {idx} has length {vec.size}, expected {expected_dim}."
                )
            acc = vec if acc is None else np.kron(acc, vec)
        return cls(hilbert_space, acc, normalize=normalize, label=label, known_product=True)

    @classmethod
    def basis_state(
        cls,
        hilbert_space: MultiParticleHilbertSpace,
        indices: Sequence[int]
    ) -> "MultiParticleState":
        """Constructs computational basis product state |i_0, i_1, ..., i_{N-1}>."""
        vec = hilbert_space.basis_vector(indices)
        lbl = "|" + ",".join(str(int(i)) for i in indices) + ">"
        return cls(hilbert_space, vec, normalize=False, label=lbl, known_product=True)

    @classmethod
    def superposition(
        cls,
        states: Sequence["MultiParticleState"],
        coefficients: Sequence[complex],
        normalize: bool = True,
        label: str = "|Psi_superposition>"
    ) -> "MultiParticleState":
        """Forms normalized linear combination sum_k c_k |Psi_k> (can be entangled)."""
        if len(states) == 0 or len(states) != len(coefficients):
            raise InvalidPhysicalParameterError("states and coefficients must be non-empty and equal length.")
        hs = states[0].hilbert_space
        acc = np.zeros(hs.total_dim, dtype=np.complex128)
        for st, c in zip(states, coefficients):
            if st.hilbert_space.dims != hs.dims:
                raise InvalidPhysicalParameterError("All states in a superposition must share the same Hilbert space.")
            acc += complex(c) * st.amplitudes
        return cls(hs, acc, normalize=normalize, label=label, known_product=None)

    def _check_compatible(self, other: "MultiParticleState") -> None:
        if self.hilbert_space.dims != other.hilbert_space.dims:
            raise InvalidPhysicalParameterError(
                f"Incompatible Hilbert spaces: {self.hilbert_space.dims} vs. {other.hilbert_space.dims}."
            )
