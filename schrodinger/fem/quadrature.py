"""
Gauss-Legendre numerical quadrature engine for finite elements on [-1, 1] and
mapped non-uniform physical elements [x_a, x_b].

Exactness theorem:
  An n-point Gauss-Legendre rule integrates all polynomials of degree <= 2n - 1
  exactly (up to floating-point roundoff).
  Minimum recommended orders:
    - P1 basis (p=1): degree 2 for mass -> n >= 2 exact for constant V; default n = 4 for smooth V(x).
    - P2 basis (p=2): degree 4 for mass -> n >= 3 exact for constant V; default n = 5 for smooth V(x).
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError
from .mesh import FEMMesh1D


@dataclass(frozen=True)
class GaussLegendreRule:
    """Cached Gauss-Legendre quadrature points and weights on reference interval [-1, 1]."""
    order: int
    points: np.ndarray
    weights: np.ndarray

    @property
    def exact_polynomial_degree(self) -> int:
        return 2 * self.order - 1


@dataclass
class QuadratureValidationResult:
    """Analytical validation record for polynomial integration exactness."""
    degree: int
    quadrature_order: int
    numerical_value: float
    analytical_value: float
    absolute_error: float
    passed: bool


class FEMQuadratureEngine:
    """Element-wise and mesh-wide Gauss-Legendre integration engine."""

    _rule_cache: Dict[int, GaussLegendreRule] = {}

    @classmethod
    def get_rule(cls, order: int) -> GaussLegendreRule:
        if not isinstance(order, (int, np.integer)) or int(order) < 1:
            raise InvalidPhysicalParameterError(f"Quadrature order must be an integer >= 1. Received: {order}.")
        n = int(order)
        if n not in cls._rule_cache:
            pts, wts = np.polynomial.legendre.leggauss(n)
            pts.setflags(write=False)
            wts.setflags(write=False)
            cls._rule_cache[n] = GaussLegendreRule(order=n, points=pts, weights=wts)
        return cls._rule_cache[n]

    @staticmethod
    def recommended_order(basis_order: int, potential_polynomial_degree: int = 4) -> int:
        """
        Computes a Gauss-Legendre order n satisfying 2n - 1 >= 2 * basis_order + potential_polynomial_degree,
        guaranteeing exactness for mass, stiffness, and polynomial potentials up to `potential_polynomial_degree`.
        """
        if basis_order < 1 or potential_polynomial_degree < 0:
            raise InvalidPhysicalParameterError("basis_order must be >= 1 and potential_polynomial_degree >= 0.")
        required_deg = 2 * int(basis_order) + int(potential_polynomial_degree)
        return int((required_deg + 2) // 2)

    @classmethod
    def integrate_element(
        cls,
        func: Callable[[np.ndarray], np.ndarray],
        x_a: float,
        x_b: float,
        order: int = 4
    ) -> Union[float, complex]:
        """Integrates `func(x)` over [x_a, x_b] using n-point Gauss-Legendre quadrature."""
        h = float(x_b - x_a)
        if h <= 0.0:
            raise InvalidPhysicalParameterError(f"Element bounds must satisfy x_b > x_a ({x_a}, {x_b}).")
        rule = cls.get_rule(order)
        x_q = 0.5 * h * rule.points + 0.5 * (x_a + x_b)
        vals = np.asarray(func(x_q))
        integral = 0.5 * h * np.sum(rule.weights * vals)
        return complex(integral) if np.iscomplexobj(vals) else float(integral)

    @classmethod
    def integrate_mesh(
        cls,
        func: Callable[[np.ndarray], np.ndarray],
        mesh: FEMMesh1D,
        order: int = 4
    ) -> Union[float, complex]:
        """Vectorized element-wise integration over a uniform or non-uniform FEMMesh1D."""
        rule = cls.get_rule(order)
        verts = mesh.vertices.astype(np.float64)
        x_a = verts[:-1, None]
        x_b = verts[1:, None]
        jac = 0.5 * (x_b - x_a)  # shape (E, 1)
        x_q = jac * rule.points[None, :] + 0.5 * (x_a + x_b)  # shape (E, Q)
        vals = np.asarray(func(x_q))
        total = np.sum(jac * (vals @ rule.weights))
        return complex(total) if np.iscomplexobj(vals) else float(total)

    @classmethod
    def validate_polynomial_exactness(
        cls,
        quadrature_order: int = 4,
        x_a: float = -1.5,
        x_b: float = 2.5,
        tolerance: float = 1e-12
    ) -> List[QuadratureValidationResult]:
        """Validates exactness for all monomials x^d with d = 0 .. 2*order - 1."""
        max_deg = 2 * int(quadrature_order) - 1
        results: List[QuadratureValidationResult] = []
        for deg in range(max_deg + 1):
            exact = (x_b ** (deg + 1) - x_a ** (deg + 1)) / (deg + 1)
            num = float(cls.integrate_element(lambda x, _d=deg: x ** _d, x_a, x_b, order=quadrature_order))
            err = abs(num - exact)
            results.append(
                QuadratureValidationResult(
                    degree=deg,
                    quadrature_order=quadrature_order,
                    numerical_value=num,
                    analytical_value=exact,
                    absolute_error=err,
                    passed=(err <= tolerance * max(1.0, abs(exact)))
                )
            )
        return results
