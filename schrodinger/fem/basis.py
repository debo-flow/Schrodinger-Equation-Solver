"""
1D Finite Element Lagrange Basis Functions (P1 Linear and P2 Quadratic) defined
on the reference interval xi in [-1, 1].

Mathematical comparison:
  - P1 (Linear Lagrange, order=1, 2 DOFs/element):
      N_0(xi) = (1 - xi) / 2,   N_1(xi) = (1 + xi) / 2
      C^0 continuous, piecewise-linear approximation; constant derivative per element.
      Asymptotic energy convergence for smooth eigenfunctions: O(h^2), L2 wavefunction: O(h^2).
  - P2 (Quadratic Lagrange, order=2, 3 DOFs/element at xi = -1, 0, +1):
      N_0(xi) = 0.5 * xi * (xi - 1),   N_1(xi) = 1 - xi^2,   N_2(xi) = 0.5 * xi * (xi + 1)
      C^0 continuous, piecewise-quadratic approximation; linear derivative per element.
      Asymptotic energy convergence for smooth eigenfunctions: O(h^4), L2 wavefunction: O(h^3).

Extensible design: higher-order P_k (k >= 3) bases can subclass `LagrangeBasis`
using Gauss-Lobatto or equispaced reference nodes without changing assembly or solvers.
"""

from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError


class FEMBasisFunction(ABC):
    """Abstract interface for reference-element finite element shape functions."""

    @property
    @abstractmethod
    def order(self) -> int:
        """Polynomial degree p of the basis."""

    @property
    @abstractmethod
    def num_local_dofs(self) -> int:
        """Number of local shape functions per element."""

    @property
    @abstractmethod
    def reference_nodes(self) -> np.ndarray:
        """Local node positions xi_i in [-1, 1] satisfying N_i(xi_j) = delta_{ij}."""

    @abstractmethod
    def evaluate(self, xi: np.ndarray) -> np.ndarray:
        """Evaluates all local shape functions at `xi`; returns shape (len(xi), num_local_dofs)."""

    @abstractmethod
    def evaluate_derivative(self, xi: np.ndarray) -> np.ndarray:
        """Evaluates dN_i/dxi at `xi`; returns shape (len(xi), num_local_dofs)."""


class LagrangeBasis(FEMBasisFunction):
    """Base class for 1D C^0 Lagrange basis functions on reference element xi in [-1, 1]."""

    @staticmethod
    def map_to_global(xi: np.ndarray, x_a: float, x_b: float) -> np.ndarray:
        """Affine map x(xi) = 0.5 * (1 - xi) * x_a + 0.5 * (1 + xi) * x_b."""
        xi_arr = np.asarray(xi, dtype=np.float64)
        return 0.5 * (x_b - x_a) * xi_arr + 0.5 * (x_a + x_b)

    @staticmethod
    def map_to_reference(x: np.ndarray, x_a: float, x_b: float) -> np.ndarray:
        """Inverse affine map xi(x) = 2 * (x - x_a) / (x_b - x_a) - 1."""
        x_arr = np.asarray(x, dtype=np.float64)
        return 2.0 * (x_arr - x_a) / (x_b - x_a) - 1.0

    @staticmethod
    def jacobian(x_a: float, x_b: float) -> float:
        """Constant affine element Jacobian J = dx / dxi = (x_b - x_a) / 2."""
        h = float(x_b - x_a)
        if h <= 0.0:
            raise InvalidPhysicalParameterError(f"Element length must be > 0 (x_a={x_a}, x_b={x_b}).")
        return 0.5 * h

    def evaluate_global_derivative(self, xi: np.ndarray, x_a: float, x_b: float) -> np.ndarray:
        """Physical derivative dN_i/dx = (1 / J) * dN_i/dxi."""
        inv_j = 1.0 / self.jacobian(x_a, x_b)
        return inv_j * self.evaluate_derivative(xi)

    def interpolate_element(self, local_coeffs: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """Evaluates u_h(xi) = sum_i c_i N_i(xi) supporting real and complex coefficients."""
        coeffs = np.asarray(local_coeffs)
        if coeffs.shape != (self.num_local_dofs,):
            raise InvalidPhysicalParameterError(
                f"Expected {self.num_local_dofs} local coefficients, received shape {coeffs.shape}."
            )
        phi = self.evaluate(xi)
        return phi @ coeffs

    def verify_properties(self, tolerance: float = 1e-13) -> Tuple[bool, float, float]:
        """
        Verifies Kronecker-delta interpolation N_i(xi_j) = delta_{ij} and
        partition of unity sum_i N_i(xi) = 1, sum_i dN_i/dxi = 0.
        """
        kron = self.evaluate(self.reference_nodes)
        kron_err = float(np.max(np.abs(kron - np.eye(self.num_local_dofs))))

        probe = np.linspace(-1.0, 1.0, 25)
        pu_err = float(np.max(np.abs(np.sum(self.evaluate(probe), axis=1) - 1.0)))
        dpu_err = float(np.max(np.abs(np.sum(self.evaluate_derivative(probe), axis=1))))
        max_pu = max(pu_err, dpu_err)
        return (kron_err <= tolerance and max_pu <= tolerance), kron_err, max_pu


class P1LagrangeBasis(LagrangeBasis):
    """Linear (P1) 2-node Lagrange element on [-1, 1] with nodes at {-1, +1}."""

    _REF_NODES = np.array([-1.0, 1.0], dtype=np.float64)

    @property
    def order(self) -> int:
        return 1

    @property
    def num_local_dofs(self) -> int:
        return 2

    @property
    def reference_nodes(self) -> np.ndarray:
        return self._REF_NODES

    def evaluate(self, xi: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(np.asarray(xi, dtype=np.float64))
        return np.column_stack([0.5 * (1.0 - z), 0.5 * (1.0 + z)])

    def evaluate_derivative(self, xi: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(np.asarray(xi, dtype=np.float64))
        return np.column_stack([-0.5 * np.ones_like(z), 0.5 * np.ones_like(z)])


class P2LagrangeBasis(LagrangeBasis):
    """Quadratic (P2) 3-node Lagrange element on [-1, 1] with nodes at {-1, 0, +1}."""

    _REF_NODES = np.array([-1.0, 0.0, 1.0], dtype=np.float64)

    @property
    def order(self) -> int:
        return 2

    @property
    def num_local_dofs(self) -> int:
        return 3

    @property
    def reference_nodes(self) -> np.ndarray:
        return self._REF_NODES

    def evaluate(self, xi: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(np.asarray(xi, dtype=np.float64))
        return np.column_stack([
            0.5 * z * (z - 1.0),
            1.0 - z * z,
            0.5 * z * (z + 1.0)
        ])

    def evaluate_derivative(self, xi: np.ndarray) -> np.ndarray:
        z = np.atleast_1d(np.asarray(xi, dtype=np.float64))
        return np.column_stack([
            z - 0.5,
            -2.0 * z,
            z + 0.5
        ])


def get_lagrange_basis(order: int) -> LagrangeBasis:
    """Factory returning the requested Lagrange basis instance (order 1 or 2)."""
    if order == 1:
        return P1LagrangeBasis()
    if order == 2:
        return P2LagrangeBasis()
    raise InvalidPhysicalParameterError(f"Unsupported Lagrange basis order: {order}. Supported: 1 (P1), 2 (P2).")
