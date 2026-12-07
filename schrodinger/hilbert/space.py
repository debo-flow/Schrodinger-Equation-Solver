"""
General-Purpose Finite-Dimensional & Composite Hilbert Space Abstraction (Milestone 37).

Mathematical vs. Numerical Distinction:
  - Mathematically, an infinite-dimensional quantum Hilbert space (such as L^2(R))
    is separable and infinite-dimensional.
  - Numerically, every concrete computation operates on a finite-dimensional
    complex inner-product space C^d (truncation / discretization) equipped with
    an orthonormal computational basis {|0>, |1>, ..., |d-1>}.
  - `HilbertSpace` explicitly tracks:
      * Atomic (leaf) subsystem descriptors `SubsystemSpec` (dimension, name,
        basis labels, optional truncation/physical metadata)
      * Composite structure H_total = H_0 (x) H_1 (x) ... (x) H_{N-1}
      * Nested composition tree `(H_A (x) H_B) (x) H_C` via `children` while
        maintaining canonical flat leaf ordering for consistent tensor algebra
      * Integration bridge with Milestone 36's `MultiParticleHilbertSpace`.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError
from schrodinger.multiparticle.particles import MultiParticleHilbertSpace
from .memory import MemoryEstimate, MemoryEstimator, MemoryPolicy


@dataclass(frozen=True)
class SubsystemSpec:
    """Descriptor for an atomic (leaf) finite-dimensional complex Hilbert space C^d."""
    dim: int
    name: str = "S0"
    basis_labels: Optional[Tuple[str, ...]] = None
    space_kind: str = "finite_discrete"   # e.g., 'qubit', 'spin', 'truncated_fock', 'grid_1d'
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.dim, bool) or not isinstance(self.dim, int) or self.dim < 1:
            raise InvalidPhysicalParameterError(f"Subsystem dimension must be an integer >= 1. Got: {self.dim!r}.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidPhysicalParameterError("Subsystem name must be a non-empty string.")
        if self.basis_labels is not None:
            if len(self.basis_labels) != self.dim:
                raise InvalidPhysicalParameterError(
                    f"basis_labels length {len(self.basis_labels)} != dim {self.dim} for '{self.name}'."
                )

    def label_for(self, index: int) -> str:
        iv = int(index)
        if iv < 0 or iv >= self.dim:
            raise InvalidPhysicalParameterError(f"Local basis index {iv} out of range [0, {self.dim - 1}].")
        if self.basis_labels is not None:
            return self.basis_labels[iv]
        return str(iv)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dim": self.dim,
            "space_kind": self.space_kind,
            "basis_labels": self.basis_labels,
            "metadata": dict(self.metadata)
        }


class HilbertSpace:
    """
    Finite-dimensional complex Hilbert space supporting atomic spaces, flat
    N-subsystem composites, and arbitrarily nested tensor-product spaces:
        H_total = H_0 (x) H_1 (x) ... (x) H_{N-1},   D_total = prod(d_i).
    """

    def __init__(
        self,
        subsystems: Sequence[SubsystemSpec],
        name: Optional[str] = None,
        children: Optional[Tuple["HilbertSpace", ...]] = None,
        policy: Optional[MemoryPolicy] = None
    ):
        if len(subsystems) == 0:
            raise InvalidPhysicalParameterError("HilbertSpace requires at least one SubsystemSpec.")

        # Validate unique subsystem names across leaves
        seen = set()
        specs: List[SubsystemSpec] = []
        for idx, s in enumerate(subsystems):
            if not isinstance(s, SubsystemSpec):
                raise InvalidPhysicalParameterError(f"Subsystem {idx} must be a SubsystemSpec.")
            if s.name in seen:
                raise InvalidPhysicalParameterError(
                    f"Duplicate subsystem name '{s.name}' in composite HilbertSpace. "
                    "Assign unique subsystem names when combining spaces."
                )
            seen.add(s.name)
            specs.append(s)

        self.policy: MemoryPolicy = policy if policy is not None else MemoryPolicy()
        self.subsystems: Tuple[SubsystemSpec, ...] = tuple(specs)
        self.dims: Tuple[int, ...] = tuple(s.dim for s in self.subsystems)
        self.num_subsystems: int = len(self.subsystems)
        self.total_dim: int = MemoryEstimator.safe_product(self.dims)
        self.children: Tuple["HilbertSpace", ...] = tuple(children) if children is not None else ()
        self.name: str = name if name is not None else " (x) ".join(s.name for s in self.subsystems)

    # ------------------------------------------------------------------
    # Constructors & Composition Factories
    # ------------------------------------------------------------------
    @classmethod
    def atomic(
        cls,
        dim: int,
        name: str = "H",
        basis_labels: Optional[Sequence[str]] = None,
        space_kind: str = "finite_discrete",
        metadata: Optional[Dict[str, Any]] = None,
        policy: Optional[MemoryPolicy] = None
    ) -> "HilbertSpace":
        lbls = tuple(str(x) for x in basis_labels) if basis_labels is not None else None
        spec = SubsystemSpec(
            dim=int(dim),
            name=name,
            basis_labels=lbls,
            space_kind=space_kind,
            metadata=dict(metadata) if metadata is not None else {}
        )
        return cls([spec], name=name, children=(), policy=policy)

    @classmethod
    def qubit(cls, name: str = "Q", policy: Optional[MemoryPolicy] = None) -> "HilbertSpace":
        return cls.atomic(2, name=name, basis_labels=("0", "1"), space_kind="qubit", policy=policy)

    @classmethod
    def from_dims(
        cls,
        dims: Sequence[int],
        names: Optional[Sequence[str]] = None,
        policy: Optional[MemoryPolicy] = None
    ) -> "HilbertSpace":
        if len(dims) == 0:
            raise InvalidPhysicalParameterError("dims must be non-empty.")
        if names is not None and len(names) != len(dims):
            raise InvalidPhysicalParameterError("names length must match dims length.")
        specs = [
            SubsystemSpec(dim=int(d), name=(names[i] if names is not None else f"S{i}"))
            for i, d in enumerate(dims)
        ]
        return cls(specs, policy=policy)

    @classmethod
    def tensor_product(
        cls,
        *spaces: "HilbertSpace",
        name: Optional[str] = None,
        policy: Optional[MemoryPolicy] = None
    ) -> "HilbertSpace":
        """
        Forms a composite (possibly nested) tensor-product Hilbert space:
            H = H_0 (x) H_1 (x) ... (x) H_{k-1}.
        Preserves child groupings in `self.children` while flattening leaf
        subsystems in canonical left-to-right Kronecker order.
        """
        if len(spaces) == 0:
            raise InvalidPhysicalParameterError("tensor_product requires at least one HilbertSpace.")
        leaf_specs: List[SubsystemSpec] = []
        used_names = set()
        for sp_idx, sp in enumerate(spaces):
            if not isinstance(sp, HilbertSpace):
                raise InvalidPhysicalParameterError(f"Argument {sp_idx} is not a HilbertSpace.")
            for leaf in sp.subsystems:
                resolved_name = leaf.name
                if resolved_name in used_names:
                    # Auto-disambiguate nested spaces with identical default names (e.g., Q (x) Q -> Q_0, Q_1)
                    suffix = 0
                    while f"{leaf.name}_{suffix}" in used_names:
                        suffix += 1
                    resolved_name = f"{leaf.name}_{suffix}"
                used_names.add(resolved_name)
                leaf_specs.append(SubsystemSpec(
                    dim=leaf.dim,
                    name=resolved_name,
                    basis_labels=leaf.basis_labels,
                    space_kind=leaf.space_kind,
                    metadata=dict(leaf.metadata)
                ))
        eff_policy = policy if policy is not None else spaces[0].policy
        return cls(leaf_specs, name=name, children=tuple(spaces), policy=eff_policy)

    def __matmul__(self, other: "HilbertSpace") -> "HilbertSpace":
        """Convenience tensor product operator: H_AB = H_A @ H_B."""
        return HilbertSpace.tensor_product(self, other)

    @classmethod
    def from_multiparticle(
        cls,
        mp_space: MultiParticleHilbertSpace,
        policy: Optional[MemoryPolicy] = None
    ) -> "HilbertSpace":
        """Bridges Milestone 36's `MultiParticleHilbertSpace` into a `HilbertSpace`."""
        specs = [
            SubsystemSpec(
                dim=int(p.hilbert_dim),
                name=p.particle_id,
                space_kind="grid_1d" if p.has_spatial_grid else "spin_or_discrete",
                metadata=p.to_dict()
            )
            for p in mp_space.particles
        ]
        eff_policy = policy if policy is not None else MemoryPolicy(
            max_total_dim=mp_space.max_total_dim,
            max_state_bytes=mp_space.max_state_bytes,
            max_dense_matrix_bytes=mp_space.max_dense_dim * mp_space.max_dense_dim * 16
        )
        return cls(specs, name=f"MultiParticle({','.join(p.particle_id for p in mp_space.particles)})", policy=eff_policy)

    # ------------------------------------------------------------------
    # Subsystem Resolution, Validation & Memory Queries
    # ------------------------------------------------------------------
    @property
    def is_composite(self) -> bool:
        return self.num_subsystems > 1

    @property
    def is_nested(self) -> bool:
        return any(child.is_composite for child in self.children)

    def subsystem_index(self, selector: Union[int, str]) -> int:
        if isinstance(selector, str):
            for idx, spec in enumerate(self.subsystems):
                if spec.name == selector:
                    return idx
            raise InvalidPhysicalParameterError(f"Unknown subsystem name '{selector}' in '{self.name}'.")
        if isinstance(selector, bool) or not isinstance(selector, (int, np.integer)):
            raise InvalidPhysicalParameterError(f"Invalid subsystem selector: {selector!r}.")
        idx = int(selector)
        if idx < 0 or idx >= self.num_subsystems:
            raise InvalidPhysicalParameterError(
                f"Subsystem index {idx} out of range [0, {self.num_subsystems - 1}]."
            )
        return idx

    def subsystem_indices(self, selectors: Sequence[Union[int, str]]) -> Tuple[int, ...]:
        indices = tuple(self.subsystem_index(s) for s in selectors)
        if len(set(indices)) != len(indices):
            raise InvalidPhysicalParameterError(f"Duplicate subsystem selectors: {selectors}.")
        return indices

    def subspace(self, selectors: Sequence[Union[int, str]], name: Optional[str] = None) -> "HilbertSpace":
        """Extracts a composite HilbertSpace spanning only the selected subsystems."""
        idxs = self.subsystem_indices(selectors)
        if len(idxs) == 0:
            raise InvalidPhysicalParameterError("subspace() requires at least one subsystem.")
        return HilbertSpace([self.subsystems[i] for i in idxs], name=name, policy=self.policy)

    def validate_state_vector(self, vec: np.ndarray, label: str = "state") -> np.ndarray:
        arr = np.asarray(vec, dtype=np.complex128)
        if arr.ndim == 1:
            if arr.size != self.total_dim:
                raise InvalidPhysicalParameterError(
                    f"{label} length {arr.size} != HilbertSpace total_dim {self.total_dim}."
                )
        elif arr.shape == self.dims:
            arr = arr.reshape(self.total_dim)
        else:
            raise InvalidPhysicalParameterError(
                f"{label} shape {arr.shape} incompatible with dims={self.dims} (total_dim={self.total_dim})."
            )
        if not np.all(np.isfinite(arr)):
            raise InvalidPhysicalParameterError(f"{label} contains NaN or Inf values.")
        return arr

    def validate_operator_shape(
        self,
        op: Union[np.ndarray, sparse.spmatrix],
        label: str = "operator"
    ) -> Tuple[int, int]:
        shp = getattr(op, "shape", None)
        if shp != (self.total_dim, self.total_dim):
            raise InvalidPhysicalParameterError(
                f"{label} shape {shp} != ({self.total_dim}, {self.total_dim})."
            )
        return shp

    def estimate_memory(self, dtype: Any = np.complex128, avg_nnz_per_row: int = 8) -> MemoryEstimate:
        return MemoryEstimator.estimate(
            self.dims, dtype=dtype, avg_nnz_per_row=avg_nnz_per_row, policy=self.policy
        )

    def check_state_memory(self, context: str = "state allocation") -> MemoryEstimate:
        return MemoryEstimator.check_state_allocation(self.dims, policy=self.policy, context=context)

    def check_dense_operator_memory(self, context: str = "dense operator allocation") -> int:
        return MemoryEstimator.check_dense_matrix_allocation(
            self.total_dim, self.total_dim, policy=self.policy, context=context
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "num_subsystems": self.num_subsystems,
            "dims": self.dims,
            "total_dim": self.total_dim,
            "is_composite": self.is_composite,
            "is_nested": self.is_nested,
            "subsystems": [s.to_dict() for s in self.subsystems],
            "memory_estimate": self.estimate_memory().to_dict()
        }
