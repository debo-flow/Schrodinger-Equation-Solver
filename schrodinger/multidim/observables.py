from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy import sparse

from schrodinger.numerical.grid import BoundaryCondition
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from .grid import MultiDimensionalGrid, GridBoundaryManager
from .potentials import MultiDimensionalPotential
from .hamiltonian import (
    TensorProductOperatorEngine,
    MultiDimensionalKineticOperator,
    MultiDimensionalPotentialOperator
)
from .wavefunction import MultiDimensionalWavefunction


@dataclass
class MultiDimensionalObservableReport:
    """Cartesian expectations, variances, energies, and supported angular momentum moments."""
    dimensions: int
    expectation_position: Dict[str, float]
    variance_position: Dict[str, float]
    expectation_momentum: Dict[str, float]
    variance_momentum: Dict[str, float]
    kinetic_energy: float
    potential_energy: float
    total_energy: float
    expectation_angular_momentum: Dict[str, float]
    boundary_limitation_note: str


class MultiDimensionalObservableEngine:
    """
    Computes Cartesian position, momentum, kinetic/potential/total energy,
    region probability, and orbital angular momentum expectations on 1D/2D/3D grids.

    NOTE:
      - Momentum operators p_alpha = -i * hbar * d/d(alpha) are constructed via central
        finite differences on interior Dirichlet nodes (strictly Hermitian).
      - Cartesian orbital angular momentum L_z = x*p_y - y*p_x is supported in 2D & 3D,
        and L_x, L_y, L_z are supported in 3D. Accuracy assumes smooth boundary decay.
    """

    @staticmethod
    def _active_unit_vector(wf: MultiDimensionalWavefunction, interior_only: bool = True) -> np.ndarray:
        slices = GridBoundaryManager.interior_slices(wf.grid.axes, interior_only=interior_only)
        vec = wf.psi[slices].astype(np.complex128).ravel()
        nrm = float(np.linalg.norm(vec))
        if nrm <= 1e-15:
            raise ValueError("Wavefunction has zero norm on active grid nodes.")
        return vec / nrm

    @staticmethod
    def build_position_operator(
        grid: MultiDimensionalGrid,
        axis: int,
        power: int = 1,
        interior_only: bool = True
    ) -> sparse.csr_matrix:
        if axis < 0 or axis >= grid.dimensions:
            raise IndexError(f"axis {axis} out of bounds for {grid.dimensions}D grid.")
        ops = []
        for idx, ax in enumerate(grid.axes):
            use_int = interior_only and (ax.boundary_condition == BoundaryCondition.DIRICHLET)
            pts = ax.interior_points if use_int else ax.grid
            if idx == axis:
                ops.append(sparse.diags(pts ** power, offsets=0, format="csr"))
            else:
                ops.append(sparse.eye(len(pts), format="csr"))
        return TensorProductOperatorEngine.kronecker_product(ops)

    @staticmethod
    def build_momentum_operator(
        grid: MultiDimensionalGrid,
        axis: int,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        interior_only: bool = True
    ) -> sparse.csr_matrix:
        if axis < 0 or axis >= grid.dimensions:
            raise IndexError(f"axis {axis} out of bounds for {grid.dimensions}D grid.")
        ops = []
        for idx, ax in enumerate(grid.axes):
            use_int = interior_only and (ax.boundary_condition == BoundaryCondition.DIRICHLET)
            n_act = ax.points - 2 if use_int else ax.points
            if idx == axis:
                d1 = FiniteDifferenceEngine(ax).first_derivative_matrix(
                    accuracy_order=accuracy_order, interior_only=use_int
                )
                ops.append((-1j * hbar * d1).tocsr())
            else:
                ops.append(sparse.eye(n_act, format="csr", dtype=np.complex128))
        return TensorProductOperatorEngine.kronecker_product(ops)

    @staticmethod
    def build_momentum_squared_operator(
        grid: MultiDimensionalGrid,
        axis: int,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        interior_only: bool = True
    ) -> sparse.csr_matrix:
        if axis < 0 or axis >= grid.dimensions:
            raise IndexError(f"axis {axis} out of bounds for {grid.dimensions}D grid.")
        ops = []
        for idx, ax in enumerate(grid.axes):
            use_int = interior_only and (ax.boundary_condition == BoundaryCondition.DIRICHLET)
            n_act = ax.points - 2 if use_int else ax.points
            if idx == axis:
                d2 = FiniteDifferenceEngine(ax).second_derivative_matrix(
                    accuracy_order=accuracy_order, interior_only=use_int
                )
                ops.append((-(hbar ** 2) * d2).tocsr())
            else:
                ops.append(sparse.eye(n_act, format="csr", dtype=np.float64))
        return TensorProductOperatorEngine.kronecker_product(ops)

    @classmethod
    def build_angular_momentum_operator(
        cls,
        grid: MultiDimensionalGrid,
        component: str = "z",
        hbar: float = 1.0,
        accuracy_order: int = 2,
        interior_only: bool = True
    ) -> sparse.csr_matrix:
        """
        Builds Cartesian orbital angular momentum operator:
          - L_z = x * p_y - y * p_x  (supported in 2D and 3D)
          - L_x = y * p_z - z * p_y  (supported in 3D only)
          - L_y = z * p_x - x * p_z  (supported in 3D only)
        """
        comp = component.lower()
        if grid.dimensions < 2:
            raise ValueError("Orbital angular momentum is not defined in 1D.")
        if comp in ("x", "y") and grid.dimensions < 3:
            raise ValueError(f"Angular momentum component L_{comp} requires a 3D grid (received 2D).")
        if comp not in ("x", "y", "z"):
            raise ValueError(f"Unsupported angular momentum component '{component}'. Use 'x', 'y', or 'z'.")

        pair_map = {"z": (0, 1), "x": (1, 2), "y": (2, 0)}
        a, b = pair_map[comp]

        r_a = cls.build_position_operator(grid, a, power=1, interior_only=interior_only)
        p_b = cls.build_momentum_operator(grid, b, hbar=hbar, accuracy_order=accuracy_order, interior_only=interior_only)
        r_b = cls.build_position_operator(grid, b, power=1, interior_only=interior_only)
        p_a = cls.build_momentum_operator(grid, a, hbar=hbar, accuracy_order=accuracy_order, interior_only=interior_only)
        return (r_a @ p_b - r_b @ p_a).tocsr()

    @classmethod
    def expectation_operator(
        cls,
        operator: sparse.spmatrix,
        wf: MultiDimensionalWavefunction,
        interior_only: bool = True,
        imag_tolerance: float = 1e-6
    ) -> float:
        vec = cls._active_unit_vector(wf, interior_only=interior_only)
        val = complex(np.vdot(vec, operator.dot(vec)))
        if abs(val.imag) > imag_tolerance:
            raise ArithmeticError(
                f"Hermitian observable produced non-real expectation {val.real:.6f}{val.imag:+.2e}j."
            )
        return float(val.real)

    @classmethod
    def analyze(
        cls,
        wf: MultiDimensionalWavefunction,
        potential: MultiDimensionalPotential,
        mass: float = 1.0,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        interior_only: bool = True
    ) -> MultiDimensionalObservableReport:
        """Evaluates full Cartesian position, momentum, energy, and angular momentum report."""
        grid = wf.grid
        exp_r: Dict[str, float] = {}
        var_r: Dict[str, float] = {}
        exp_p: Dict[str, float] = {}
        var_p: Dict[str, float] = {}

        for idx, name in enumerate(grid.axis_names):
            r_op = cls.build_position_operator(grid, idx, power=1, interior_only=interior_only)
            r2_op = cls.build_position_operator(grid, idx, power=2, interior_only=interior_only)
            er = cls.expectation_operator(r_op, wf, interior_only=interior_only)
            er2 = cls.expectation_operator(r2_op, wf, interior_only=interior_only)
            exp_r[name] = er
            var_r[name] = float(max(0.0, er2 - er ** 2))

            p_op = cls.build_momentum_operator(grid, idx, hbar=hbar, accuracy_order=accuracy_order, interior_only=interior_only)
            p2_op = cls.build_momentum_squared_operator(grid, idx, hbar=hbar, accuracy_order=accuracy_order, interior_only=interior_only)
            ep = cls.expectation_operator(p_op, wf, interior_only=interior_only)
            ep2 = cls.expectation_operator(p2_op, wf, interior_only=interior_only)
            exp_p[f"p_{name}"] = ep
            var_p[f"p_{name}"] = float(max(0.0, ep2 - ep ** 2))

        t_op = MultiDimensionalKineticOperator(grid, mass=mass, hbar=hbar, unit_system=potential.unit_system).build_sparse(
            accuracy_order=accuracy_order, interior_only=interior_only
        )
        v_op = MultiDimensionalPotentialOperator(grid, potential).build_sparse(interior_only=interior_only)
        kin_e = cls.expectation_operator(t_op, wf, interior_only=interior_only)
        pot_e = cls.expectation_operator(v_op, wf, interior_only=interior_only)

        ang_mom: Dict[str, float] = {}
        if grid.dimensions == 2:
            lz_op = cls.build_angular_momentum_operator(grid, "z", hbar=hbar, accuracy_order=accuracy_order, interior_only=interior_only)
            ang_mom["L_z"] = cls.expectation_operator(lz_op, wf, interior_only=interior_only)
        elif grid.dimensions == 3:
            for comp in ("x", "y", "z"):
                l_op = cls.build_angular_momentum_operator(grid, comp, hbar=hbar, accuracy_order=accuracy_order, interior_only=interior_only)
                ang_mom[f"L_{comp}"] = cls.expectation_operator(l_op, wf, interior_only=interior_only)

        return MultiDimensionalObservableReport(
            dimensions=grid.dimensions,
            expectation_position=exp_r,
            variance_position=var_r,
            expectation_momentum=exp_p,
            variance_momentum=var_p,
            kinetic_energy=kin_e,
            potential_energy=pot_e,
            total_energy=float(kin_e + pot_e),
            expectation_angular_momentum=ang_mom,
            boundary_limitation_note=(
                "Finite-difference momentum and Cartesian angular momentum operators assume "
                "homogeneous Dirichlet boundary decay; curvilinear coordinate operators are not implied."
            )
        )
