from typing import Literal, Optional, Union
import numpy as np
from scipy import sparse
from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from schrodinger.potentials.base import Potential
from schrodinger.operators.kinetic_operator import KineticEnergyOperator
from schrodinger.operators.potential_operator import PotentialEnergyOperator
from schrodinger.operators.hamiltonian import Hamiltonian
from schrodinger.observables.position_operator import PositionOperator
from schrodinger.observables.momentum_operator import MomentumOperator
from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from .density_matrix import DensityMatrix, QuantumStateValidator


OperatorLike = Union[np.ndarray, sparse.spmatrix]


class DensityMatrixObservables:
    """
    Computes quantum observable expectation values <A> = Tr(rho A) and variances
    Var(A) = Tr(rho A^2) - (Tr(rho A))^2 for arbitrary density matrices, integrating
    directly with spatial Position, Momentum, Kinetic, Potential, and Hamiltonian operators.
    """

    @staticmethod
    def _validate_operator(
        rho: DensityMatrix,
        operator: OperatorLike,
        require_hermitian: bool = True,
        hermitian_tolerance: float = 1e-8
    ) -> None:
        if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
            raise ValueError(f"Observable operator must be square 2D. Received shape: {operator.shape}")
        if operator.shape[0] != rho.dimension:
            raise ValueError(
                f"Operator dimension ({operator.shape[0]}) does not match density matrix dimension ({rho.dimension})."
            )
        if require_hermitian:
            is_herm, dev = HermiticityAnalyzer(tolerance=hermitian_tolerance).is_hermitian(operator)
            if not is_herm:
                raise ValueError(
                    f"Observable operator is not Hermitian: max |A - A^dagger| = {dev:.2e} > {hermitian_tolerance:.2e}."
                )

    @classmethod
    def expectation(
        cls,
        rho: DensityMatrix,
        operator: OperatorLike,
        require_hermitian: bool = True,
        hermitian_tolerance: float = 1e-8,
        imag_tolerance: float = 1e-8
    ) -> Union[float, complex]:
        """
        Calculates <A> = Tr(rho A) efficiently without forming full dense products for sparse A.
        Validates that Hermitian observables produce real expectation values within tolerance.
        """
        QuantumStateValidator.assert_valid(rho)
        cls._validate_operator(
            rho, operator, require_hermitian=require_hermitian, hermitian_tolerance=hermitian_tolerance
        )

        # Tr(rho A) = sum_{i, j} rho_{ij} A_{ji} = sum(rho * A.T)
        if sparse.issparse(operator):
            coo = operator.tocoo()
            val = complex(np.sum(rho.matrix[coo.col, coo.row] * coo.data))
        else:
            op_arr = np.asarray(operator, dtype=np.complex128)
            val = complex(np.einsum("ij,ji->", rho.matrix, op_arr))

        if require_hermitian:
            if abs(val.imag) > imag_tolerance:
                raise ArithmeticError(
                    f"Hermitian observable yielded non-real expectation value: {val.real:.6f}{val.imag:+.2e}j."
                )
            return float(val.real)
        return val

    @classmethod
    def variance(
        cls,
        rho: DensityMatrix,
        operator: OperatorLike,
        operator_squared: Optional[OperatorLike] = None,
        hermitian_tolerance: float = 1e-8
    ) -> float:
        """Computes Var(A) = <A^2> - <A>^2 >= 0 for a Hermitian observable A."""
        exp_a = float(cls.expectation(rho, operator, require_hermitian=True, hermitian_tolerance=hermitian_tolerance))
        if operator_squared is None:
            op_sq = operator @ operator
        else:
            op_sq = operator_squared

        exp_a2 = float(cls.expectation(rho, op_sq, require_hermitian=True, hermitian_tolerance=hermitian_tolerance))
        var = exp_a2 - (exp_a ** 2)
        if var < -1e-6:
            raise ArithmeticError(f"Negative variance ({var:.2e}) indicates operator or state inconsistency.")
        return float(max(0.0, var))

    @staticmethod
    def _is_interior_grid(rho: DensityMatrix, grid: SpatialGrid) -> bool:
        if rho.dimension == grid.points:
            return False
        if rho.dimension == grid.points - 2:
            return True
        raise ValueError(
            f"Density matrix dimension ({rho.dimension}) does not match SpatialGrid "
            f"full ({grid.points}) or interior ({grid.points - 2}) points."
        )

    @classmethod
    def position_expectation(cls, rho: DensityMatrix, grid: SpatialGrid) -> float:
        """Calculates <x> = Tr(rho X)."""
        interior = cls._is_interior_grid(rho, grid)
        x_op = PositionOperator.build_x(grid)
        if interior:
            x_op = x_op.tocsr()[1:-1, 1:-1]
        return float(cls.expectation(rho, x_op, require_hermitian=True))

    @classmethod
    def position_variance(cls, rho: DensityMatrix, grid: SpatialGrid) -> float:
        """Calculates Var(x) = <x^2> - <x>^2."""
        interior = cls._is_interior_grid(rho, grid)
        x_op = PositionOperator.build_x(grid)
        x2_op = PositionOperator.build_x_squared(grid)
        if interior:
            x_op = x_op.tocsr()[1:-1, 1:-1]
            x2_op = x2_op.tocsr()[1:-1, 1:-1]
        return cls.variance(rho, x_op, operator_squared=x2_op)

    @classmethod
    def momentum_expectation(
        cls,
        rho: DensityMatrix,
        grid: SpatialGrid,
        hbar: float = 1.0,
        accuracy_order: int = 2
    ) -> float:
        """Calculates <p> = Tr(rho P)."""
        interior = cls._is_interior_grid(rho, grid)
        fd = FiniteDifferenceEngine(grid)
        p_op = MomentumOperator.build_p(fd, hbar=hbar, accuracy_order=accuracy_order)
        if interior:
            p_op = p_op.tocsr()[1:-1, 1:-1]
        # Finite-difference boundary rows can break exact Hermiticity on non-periodic full grids;
        # interior slice for Dirichlet is strictly skew-Hermitian * (-i*hbar) -> Hermitian.
        return float(cls.expectation(rho, p_op, require_hermitian=interior, imag_tolerance=1e-6).real)

    @classmethod
    def momentum_variance(
        cls,
        rho: DensityMatrix,
        grid: SpatialGrid,
        hbar: float = 1.0,
        accuracy_order: int = 2
    ) -> float:
        """Calculates Var(p) = <p^2> - <p>^2."""
        interior = cls._is_interior_grid(rho, grid)
        fd = FiniteDifferenceEngine(grid)
        p_op = MomentumOperator.build_p(fd, hbar=hbar, accuracy_order=accuracy_order)
        p2_op = MomentumOperator.build_p_squared(fd, hbar=hbar, accuracy_order=accuracy_order)
        if interior:
            p_op = p_op.tocsr()[1:-1, 1:-1]
            p2_op = p2_op.tocsr()[1:-1, 1:-1]

        exp_p = float(cls.expectation(rho, p_op, require_hermitian=interior, imag_tolerance=1e-6).real)
        exp_p2 = float(cls.expectation(rho, p2_op, require_hermitian=interior, imag_tolerance=1e-6).real)
        return float(max(0.0, exp_p2 - exp_p ** 2))

    @classmethod
    def kinetic_energy(
        cls,
        rho: DensityMatrix,
        grid: SpatialGrid,
        mass: float = 1.0,
        hbar: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        accuracy_order: int = 2
    ) -> float:
        """Calculates <T> = Tr(rho T)."""
        interior = cls._is_interior_grid(rho, grid)
        fd = FiniteDifferenceEngine(grid)
        t_op = KineticEnergyOperator(fd, mass=mass, hbar=hbar, unit_system=unit_system).build_matrix(
            accuracy_order=accuracy_order, interior_only=interior
        )
        return float(cls.expectation(rho, t_op, require_hermitian=True))

    @classmethod
    def potential_energy(
        cls,
        rho: DensityMatrix,
        grid: SpatialGrid,
        potential: Potential
    ) -> float:
        """Calculates <V> = Tr(rho V)."""
        interior = cls._is_interior_grid(rho, grid)
        v_op = PotentialEnergyOperator(grid, potential).build_matrix(interior_only=interior)
        return float(cls.expectation(rho, v_op, require_hermitian=True))

    @classmethod
    def energy_expectation(
        cls,
        rho: DensityMatrix,
        grid: SpatialGrid,
        potential: Potential,
        mass: float = 1.0,
        hbar: float = 1.0,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        accuracy_order: int = 2
    ) -> float:
        """Calculates <E> = Tr(rho H)."""
        interior = cls._is_interior_grid(rho, grid)
        fd = FiniteDifferenceEngine(grid)
        kin = KineticEnergyOperator(fd, mass=mass, hbar=hbar, unit_system=unit_system)
        pot = PotentialEnergyOperator(grid, potential)
        h_mat = Hamiltonian(kin, pot).build_sparse(accuracy_order=accuracy_order, interior_only=interior)
        return float(cls.expectation(rho, h_mat, require_hermitian=True))
