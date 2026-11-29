from typing import Literal, Optional, Sequence
import numpy as np
from scipy import sparse

from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from schrodinger.operators.operator_validation import OperatorValidator
from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from .grid import MultiDimensionalGrid, Grid2D, Grid3D
from .potentials import MultiDimensionalPotential


class TensorProductOperatorEngine:
    """
    Constructs sparse multi-dimensional operators from 1D axis operators using
    Kronecker sums and products in 'ij' (C-order) flattened grid ordering.
    """

    @staticmethod
    def kronecker_sum(operators: Sequence[sparse.spmatrix]) -> sparse.csr_matrix:
        """
        Builds A_0 (+) A_1 (+) ... (+) A_{d-1}:
          - 1D: A_0
          - 2D: A_0 (x) I_1 + I_0 (x) A_1
          - 3D: A_0 (x) I_1 (x) I_2 + I_0 (x) A_1 (x) I_2 + I_0 (x) I_1 (x) A_2
        """
        if not operators:
            raise ValueError("kronecker_sum requires at least one sparse operator.")

        d = len(operators)
        if d == 1:
            return operators[0].tocsr()

        identities = [
            sparse.eye(op.shape[0], format="csr", dtype=op.dtype)
            for op in operators
        ]
        total: Optional[sparse.csr_matrix] = None

        for axis in range(d):
            term = operators[0] if axis == 0 else identities[0]
            for j in range(1, d):
                factor = operators[j] if axis == j else identities[j]
                term = sparse.kron(term, factor, format="csr")
            total = term if total is None else (total + term).tocsr()

        assert total is not None
        return total

    @staticmethod
    def kronecker_product(operators: Sequence[sparse.spmatrix]) -> sparse.csr_matrix:
        """Builds A_0 (x) A_1 (x) ... (x) A_{d-1} as a sparse CSR matrix."""
        if not operators:
            raise ValueError("kronecker_product requires at least one sparse operator.")
        out = operators[0].tocsr()
        for op in operators[1:]:
            out = sparse.kron(out, op, format="csr")
        return out


class MultiDimensionalKineticOperator:
    """
    Builds the sparse multidimensional kinetic energy operator:
        T = -(hbar^2 / (2 * m)) * nabla^2
    reusing Milestone 4's `FiniteDifferenceEngine` on each coordinate axis.
    """

    def __init__(
        self,
        grid: MultiDimensionalGrid,
        mass: float = 1.0,
        hbar: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless"
    ):
        OperatorValidator.validate_physical_constants(mass, hbar)
        if unit_system not in ("dimensionless", "si"):
            raise ValueError("unit_system must be 'dimensionless' or 'si'.")
        self.grid = grid
        self.mass = float(mass)
        self.hbar = float(hbar)
        self.unit_system = unit_system

    def build_sparse(
        self,
        accuracy_order: int = 2,
        interior_only: bool = True
    ) -> sparse.csr_matrix:
        if accuracy_order not in (2, 4):
            raise ValueError(f"accuracy_order must be 2 or 4. Received: {accuracy_order}")

        prefactor = -(self.hbar ** 2) / (2.0 * self.mass)
        axis_ops = []
        for ax in self.grid.axes:
            fd = FiniteDifferenceEngine(ax)
            use_int = interior_only and (ax.boundary_condition == BoundaryCondition.DIRICHLET)
            d2 = fd.second_derivative_matrix(accuracy_order=accuracy_order, interior_only=use_int)
            axis_ops.append((prefactor * d2).tocsr())

        return TensorProductOperatorEngine.kronecker_sum(axis_ops)


class MultiDimensionalPotentialOperator:
    """Builds the sparse diagonal potential operator V = diag(vec(V(r))) on active grid nodes."""

    def __init__(
        self,
        grid: MultiDimensionalGrid,
        potential: MultiDimensionalPotential
    ):
        if grid.dimensions != potential.dimensions:
            raise ValueError(
                f"Dimension mismatch: grid is {grid.dimensions}D while "
                f"{potential.__class__.__name__} is {potential.dimensions}D."
            )
        self.grid = grid
        self.potential = potential

    def build_sparse(self, interior_only: bool = True) -> sparse.csr_matrix:
        v_grid = self.potential.evaluate_on_grid(self.grid, interior_only=interior_only)
        v_flat = v_grid.ravel()
        if not np.all(np.isfinite(v_flat)):
            raise ValueError(
                f"Potential '{self.potential.__class__.__name__}' produced non-finite (Inf/NaN) "
                "values on active grid points. Ensure interior_only=True for infinite walls."
            )
        n = v_flat.size
        return sparse.diags(v_flat.astype(self.grid.axes[0].grid.dtype), offsets=0, shape=(n, n), format="csr")


class SparseHamiltonianBuilder:
    """Assembles and validates sparse CSR multi-dimensional Hamiltonians H = T + V."""

    @staticmethod
    def build(
        kinetic_op: MultiDimensionalKineticOperator,
        potential_op: MultiDimensionalPotentialOperator,
        accuracy_order: int = 2,
        interior_only: bool = True,
        hermitian_tolerance: float = 1e-10
    ) -> sparse.csr_matrix:
        OperatorValidator.validate_unit_consistency(
            kinetic_op.unit_system, potential_op.potential.unit_system
        )
        t_mat = kinetic_op.build_sparse(accuracy_order=accuracy_order, interior_only=interior_only)
        v_mat = potential_op.build_sparse(interior_only=interior_only)

        if t_mat.shape != v_mat.shape:
            raise ValueError(f"Operator dimension mismatch: T {t_mat.shape} != V {v_mat.shape}.")

        h_mat = (t_mat + v_mat).tocsr()
        if not np.all(np.isfinite(h_mat.data)):
            raise ValueError("Assembled multidimensional Hamiltonian contains non-finite entries.")

        is_herm, dev = HermiticityAnalyzer(tolerance=hermitian_tolerance).is_hermitian(h_mat)
        if not is_herm:
            raise ValueError(
                f"Multidimensional Hamiltonian failed Hermiticity check: max |H - H^dagger| = {dev:.2e}."
            )
        return h_mat


class MultiDimensionalHamiltonian:
    """
    Dimension-aware Hamiltonian H = T + V for 1D, 2D, and 3D quantum systems.
    Uses sparse CSR matrices by default and guards dense conversion by a strict dimension limit.
    """

    def __init__(
        self,
        grid: MultiDimensionalGrid,
        potential: MultiDimensionalPotential,
        mass: float = 1.0,
        hbar: float = 1.0,
        unit_system: Optional[Literal["dimensionless", "si"]] = None,
        hermitian_tolerance: float = 1e-10
    ):
        resolved_unit: Literal["dimensionless", "si"] = unit_system or potential.unit_system
        OperatorValidator.validate_unit_consistency(resolved_unit, potential.unit_system)
        self.grid = grid
        self.potential = potential
        self.mass = float(mass)
        self.hbar = float(hbar)
        self.unit_system = resolved_unit
        self.hermitian_tolerance = float(hermitian_tolerance)

        self.kinetic_operator = MultiDimensionalKineticOperator(
            grid=grid, mass=self.mass, hbar=self.hbar, unit_system=self.unit_system
        )
        self.potential_operator = MultiDimensionalPotentialOperator(grid=grid, potential=potential)

    @property
    def dimensions(self) -> int:
        return self.grid.dimensions

    def build_sparse(
        self,
        accuracy_order: int = 2,
        interior_only: bool = True
    ) -> sparse.csr_matrix:
        return SparseHamiltonianBuilder.build(
            kinetic_op=self.kinetic_operator,
            potential_op=self.potential_operator,
            accuracy_order=accuracy_order,
            interior_only=interior_only,
            hermitian_tolerance=self.hermitian_tolerance
        )

    def build_dense(
        self,
        accuracy_order: int = 2,
        interior_only: bool = True,
        max_dense_dim: int = 2000
    ) -> np.ndarray:
        """Builds dense Hamiltonian only if active dimension <= `max_dense_dim`."""
        active_dim = self.grid.active_points(interior_only=interior_only)
        if active_dim > max_dense_dim:
            raise MemoryError(
                f"Refusing to allocate dense {active_dim}x{active_dim} Hamiltonian "
                f"(exceeds max_dense_dim={max_dense_dim}). Use build_sparse() instead."
            )
        return self.build_sparse(accuracy_order=accuracy_order, interior_only=interior_only).toarray()


class Hamiltonian2D(MultiDimensionalHamiltonian):
    """2D specialization enforcing Grid2D and 2D MultiDimensionalPotential compatibility."""

    def __init__(
        self,
        grid: Grid2D,
        potential: MultiDimensionalPotential,
        mass: float = 1.0,
        hbar: float = 1.0,
        unit_system: Optional[Literal["dimensionless", "si"]] = None,
        hermitian_tolerance: float = 1e-10
    ):
        if grid.dimensions != 2 or potential.dimensions != 2:
            raise ValueError("Hamiltonian2D requires a 2D grid and 2D potential.")
        super().__init__(
            grid=grid, potential=potential, mass=mass, hbar=hbar,
            unit_system=unit_system, hermitian_tolerance=hermitian_tolerance
        )


class Hamiltonian3D(MultiDimensionalHamiltonian):
    """3D specialization enforcing Grid3D and 3D MultiDimensionalPotential compatibility."""

    def __init__(
        self,
        grid: Grid3D,
        potential: MultiDimensionalPotential,
        mass: float = 1.0,
        hbar: float = 1.0,
        unit_system: Optional[Literal["dimensionless", "si"]] = None,
        hermitian_tolerance: float = 1e-10
    ):
        if grid.dimensions != 3 or potential.dimensions != 3:
            raise ValueError("Hamiltonian3D requires a 3D grid and 3D potential.")
        super().__init__(
            grid=grid, potential=potential, mass=mass, hbar=hbar,
            unit_system=unit_system, hermitian_tolerance=hermitian_tolerance
        )
