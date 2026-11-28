from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
from .density_matrix import DensityMatrix, QuantumStateValidator


@dataclass
class CompositeHilbertSpace:
    """Describes a tensor-product Hilbert space H_0 (x) H_1 (x) ... (x) H_{m-1}."""
    subsystem_dims: Tuple[int, ...]
    subsystem_labels: Tuple[str, ...]

    def __init__(
        self,
        subsystem_dims: Sequence[int],
        subsystem_labels: Optional[Sequence[str]] = None
    ):
        dims = tuple(int(d) for d in subsystem_dims)
        if len(dims) < 1 or any(d < 1 for d in dims):
            raise ValueError(f"subsystem_dims must contain positive integers. Received: {dims}")
        if subsystem_labels is not None:
            if len(subsystem_labels) != len(dims):
                raise ValueError("subsystem_labels length must match subsystem_dims length.")
            labels = tuple(str(lbl) for lbl in subsystem_labels)
        else:
            labels = tuple(f"subsystem_{i}" for i in range(len(dims)))

        self.subsystem_dims = dims
        self.subsystem_labels = labels

    @property
    def num_subsystems(self) -> int:
        return len(self.subsystem_dims)

    @property
    def total_dimension(self) -> int:
        return int(np.prod(self.subsystem_dims))


class PartialTraceEngine:
    """
    Computes partial traces over arbitrary subsets of subsystems in composite
    tensor-product Hilbert spaces:
        rho_A = Tr_B(rho_AB)
    Preserves Hermiticity, positive semidefiniteness, and unit trace.
    """

    @staticmethod
    def validate_subsystem_dims(total_dim: int, subsystem_dims: Sequence[int]) -> Tuple[int, ...]:
        dims = tuple(int(d) for d in subsystem_dims)
        if len(dims) < 2:
            raise ValueError("Partial trace requires a composite space with at least 2 subsystems.")
        if any(d < 1 for d in dims):
            raise ValueError(f"All subsystem dimensions must be >= 1. Received: {dims}")
        if int(np.prod(dims)) != total_dim:
            raise ValueError(
                f"Product of subsystem_dims {dims} ({int(np.prod(dims))}) "
                f"does not match density matrix dimension {total_dim}."
            )
        return dims

    @classmethod
    def partial_trace(
        cls,
        rho: DensityMatrix,
        trace_out: Sequence[int],
        subsystem_dims: Optional[Sequence[int]] = None
    ) -> DensityMatrix:
        """
        Traces out the subsystem indices listed in `trace_out` and returns the
        validated reduced DensityMatrix on the remaining subsystems.
        """
        QuantumStateValidator.assert_valid(rho)
        raw_dims = subsystem_dims if subsystem_dims is not None else rho.subsystem_dims
        if raw_dims is None:
            raise ValueError("subsystem_dims must be provided or attached to the DensityMatrix.")

        dims = cls.validate_subsystem_dims(rho.dimension, raw_dims)
        num_sys = len(dims)

        trace_set = set(int(i) for i in trace_out)
        if not trace_set:
            raise ValueError("trace_out must specify at least one subsystem index.")
        for idx in trace_set:
            if idx < 0 or idx >= num_sys:
                raise IndexError(f"Subsystem index {idx} out of bounds for {num_sys} subsystems.")
        if len(trace_set) == num_sys:
            raise ValueError("Cannot trace out all subsystems; at least one subsystem must remain.")

        keep_indices: List[int] = [i for i in range(num_sys) if i not in trace_set]
        keep_dims: Tuple[int, ...] = tuple(dims[i] for i in keep_indices)
        d_keep = int(np.prod(keep_dims))

        # Reshape rho into (d_0, ..., d_{m-1}, d_0, ..., d_{m-1})
        tensor = rho.matrix.reshape(dims + dims)

        # Build integer einsum index lists (supports arbitrary number of subsystems)
        row_indices = list(range(num_sys))
        col_indices = [
            i if i in trace_set else (num_sys + i)
            for i in range(num_sys)
        ]
        in_subscripts = row_indices + col_indices
        out_subscripts = keep_indices + [num_sys + i for i in keep_indices]

        reduced_tensor = np.einsum(tensor, in_subscripts, out_subscripts, optimize=True)
        reduced_mat = reduced_tensor.reshape((d_keep, d_keep))
        # Clean machine-epsilon asymmetry
        reduced_mat = 0.5 * (reduced_mat + np.conj(reduced_mat.T))

        return DensityMatrix(
            reduced_mat,
            subsystem_dims=(keep_dims if len(keep_dims) > 1 else None),
            validate=True
        )

    @classmethod
    def reduced_state(
        cls,
        rho: DensityMatrix,
        keep_subsystems: Sequence[int],
        subsystem_dims: Optional[Sequence[int]] = None
    ) -> DensityMatrix:
        """Convenience wrapper specifying which subsystems to KEEP rather than trace out."""
        raw_dims = subsystem_dims if subsystem_dims is not None else rho.subsystem_dims
        if raw_dims is None:
            raise ValueError("subsystem_dims must be provided or attached to the DensityMatrix.")
        dims = cls.validate_subsystem_dims(rho.dimension, raw_dims)
        keep_set = set(int(i) for i in keep_subsystems)
        if not keep_set:
            raise ValueError("keep_subsystems must specify at least one subsystem.")
        for idx in keep_set:
            if idx < 0 or idx >= len(dims):
                raise IndexError(f"Subsystem index {idx} out of bounds for {len(dims)} subsystems.")

        trace_out = [i for i in range(len(dims)) if i not in keep_set]
        return cls.partial_trace(rho, trace_out=trace_out, subsystem_dims=dims)
