from typing import Optional, Sequence, Tuple, Union
import numpy as np
from schrodinger.numerical.grid import SpatialGrid
from schrodinger.wavefunctions.wavefunction import Wavefunction
from schrodinger.coupled.multi_wavefunction import MultiComponentWavefunction
from .density_matrix import DensityMatrix, DensityMatrixBuilder, QuantumStateValidator


class QuantumState:
    """
    Unified quantum state representation bridging pure state vectors,
    mixed ensembles, spatial Wavefunctions, MultiComponentWavefunctions,
    and DensityMatrix operators.
    """

    def __init__(
        self,
        density_matrix: DensityMatrix,
        state_vector: Optional[np.ndarray] = None,
        label: str = "QuantumState"
    ):
        QuantumStateValidator.assert_valid(density_matrix)
        self._density_matrix = density_matrix
        self._label = str(label)

        if state_vector is not None:
            ket = np.asarray(state_vector, dtype=np.complex128).ravel()
            if ket.size != density_matrix.dimension:
                raise ValueError("state_vector length must match density_matrix dimension.")
            norm = float(np.linalg.norm(ket))
            if norm <= 1e-15:
                raise ValueError("state_vector cannot have zero norm.")
            self._state_vector: Optional[np.ndarray] = ket / norm
        else:
            self._state_vector = None

    @property
    def label(self) -> str:
        return self._label

    @property
    def dimension(self) -> int:
        return self._density_matrix.dimension

    @property
    def subsystem_dims(self) -> Optional[Tuple[int, ...]]:
        return self._density_matrix.subsystem_dims

    @property
    def grid(self) -> Optional[SpatialGrid]:
        return self._density_matrix.grid

    @property
    def density_matrix(self) -> DensityMatrix:
        return self._density_matrix

    @property
    def state_vector(self) -> Optional[np.ndarray]:
        """Returns normalized ket vector if this is a pure state, otherwise None."""
        if self._state_vector is not None:
            return self._state_vector
        if self.is_pure:
            vals, vecs = self._density_matrix.eigendecomposition()
            return vecs[:, 0]
        return None

    @property
    def is_pure(self) -> bool:
        """Returns True if Tr(rho^2) == 1 within numerical tolerance."""
        purity = float(np.real(np.trace(self._density_matrix.matrix @ self._density_matrix.matrix)))
        return abs(purity - 1.0) <= 1e-7

    def to_density_matrix(self) -> DensityMatrix:
        return self._density_matrix.copy()

    def tensor_product(self, other: "QuantumState") -> "QuantumState":
        if not isinstance(other, QuantumState):
            raise TypeError(f"Expected QuantumState. Received: {type(other)}")
        dm = self._density_matrix.tensor_product(other._density_matrix)
        ket = (
            np.kron(self.state_vector, other.state_vector)
            if (self.is_pure and other.is_pure and self.state_vector is not None and other.state_vector is not None)
            else None
        )
        return QuantumState(density_matrix=dm, state_vector=ket, label=f"{self._label} (x) {other._label}")

    @classmethod
    def from_ket(
        cls,
        ket: Sequence[complex],
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None,
        label: str = "PureState"
    ) -> "QuantumState":
        vec = np.asarray(ket, dtype=np.complex128).ravel()
        dm = DensityMatrix.from_state_vector(vec, normalize=True, subsystem_dims=subsystem_dims, grid=grid)
        return cls(density_matrix=dm, state_vector=vec / np.linalg.norm(vec), label=label)

    @classmethod
    def from_density_matrix(cls, dm: DensityMatrix, label: str = "DensityMatrixState") -> "QuantumState":
        return cls(density_matrix=dm, state_vector=None, label=label)

    @classmethod
    def from_ensemble(
        cls,
        states: Sequence[Union[Sequence[complex], Wavefunction, MultiComponentWavefunction]],
        probabilities: Sequence[float],
        subsystem_dims: Optional[Sequence[int]] = None,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False,
        label: str = "MixedEnsemble"
    ) -> "QuantumState":
        dm = DensityMatrixBuilder.mixed_ensemble(
            states, probabilities, subsystem_dims=subsystem_dims, grid=grid, interior_only=interior_only
        )
        return cls(density_matrix=dm, state_vector=None, label=label)

    @classmethod
    def from_wavefunction(
        cls,
        wf: Wavefunction,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False,
        label: str = "WavefunctionState"
    ) -> "QuantumState":
        dm = DensityMatrix.from_wavefunction(wf, grid=grid, interior_only=interior_only)
        psi_slice = wf.psi[1:-1] if interior_only else wf.psi
        ket = psi_slice / np.linalg.norm(psi_slice)
        return cls(density_matrix=dm, state_vector=ket, label=label)

    @classmethod
    def from_multi_component(
        cls,
        state: MultiComponentWavefunction,
        grid: Optional[SpatialGrid] = None,
        interior_only: bool = False,
        label: str = "MultiComponentState"
    ) -> "QuantumState":
        dm = DensityMatrix.from_multi_component(state, grid=grid, interior_only=interior_only)
        comp_slice = state.components[:, 1:-1] if interior_only else state.components
        ket = comp_slice.reshape(-1)
        ket = ket / np.linalg.norm(ket)
        return cls(density_matrix=dm, state_vector=ket, label=label)
