"""
General Complex-Valued Tensor Contraction & Axis Manipulation Engine (Milestone 37).

Provides clean, validated wrappers around NumPy `tensordot`, `einsum`, `transpose`,
and `reshape` while avoiding unnecessary copies when contiguous views suffice.
"""

from typing import Sequence, Tuple, Union
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError


class TensorContractionEngine:
    """Validated complex-valued tensor contractions, reshapes, transpositions, and operator actions."""

    @staticmethod
    def _as_complex(tensor: np.ndarray, copy: bool = False) -> np.ndarray:
        arr = np.asarray(tensor)
        if np.iscomplexobj(arr) and arr.dtype == np.complex128:
            return arr.copy() if copy else arr
        return arr.astype(np.complex128, copy=copy)

    @classmethod
    def contract(
        cls,
        tensor_a: np.ndarray,
        tensor_b: np.ndarray,
        axes_a: Union[int, Sequence[int]],
        axes_b: Union[int, Sequence[int]]
    ) -> np.ndarray:
        """
        General single- or multi-axis contraction between complex tensors A and B
        along `(axes_a, axes_b)` using `numpy.tensordot`.
        """
        a = cls._as_complex(tensor_a)
        b = cls._as_complex(tensor_b)
        ax_a = (int(axes_a),) if isinstance(axes_a, (int, np.integer)) else tuple(int(x) for x in axes_a)
        ax_b = (int(axes_b),) if isinstance(axes_b, (int, np.integer)) else tuple(int(x) for x in axes_b)

        if len(ax_a) != len(ax_b):
            raise InvalidPhysicalParameterError(
                f"Number of contracted axes must match: len(axes_a)={len(ax_a)} vs len(axes_b)={len(ax_b)}."
            )
        for ia, ib in zip(ax_a, ax_b):
            if ia < -a.ndim or ia >= a.ndim or ib < -b.ndim or ib >= b.ndim:
                raise InvalidPhysicalParameterError(f"Contraction axis out of bounds: ({ia}, {ib}).")
            if a.shape[ia] != b.shape[ib]:
                raise InvalidPhysicalParameterError(
                    f"Mismatched contracted axis dimensions: A.shape[{ia}]={a.shape[ia]} != B.shape[{ib}]={b.shape[ib]}."
                )
        return np.tensordot(a, b, axes=(ax_a, ax_b))

    @classmethod
    def einsum_contract(cls, subscripts: str, *tensors: np.ndarray, optimize: Union[bool, str] = "optimal") -> np.ndarray:
        """Complex-safe Einstein summation contraction with automatic path optimization."""
        if not isinstance(subscripts, str) or not subscripts.strip():
            raise InvalidPhysicalParameterError("subscripts must be a non-empty einsum string.")
        c_tensors = [cls._as_complex(t) for t in tensors]
        return np.einsum(subscripts, *c_tensors, optimize=optimize)

    @staticmethod
    def permute_axes(tensor: np.ndarray, axes: Sequence[int], copy: bool = False) -> np.ndarray:
        """Zero-copy axis permutation view (unless copy=True)."""
        arr = np.asarray(tensor)
        perm = tuple(int(a) for a in axes)
        if len(perm) != arr.ndim or sorted(perm) != list(range(arr.ndim)):
            raise InvalidPhysicalParameterError(f"Invalid axis permutation {axes} for rank-{arr.ndim} tensor.")
        out = np.transpose(arr, perm)
        return out.copy() if copy else out

    @staticmethod
    def safe_reshape(tensor: np.ndarray, new_shape: Sequence[int]) -> np.ndarray:
        """Reshapes tensor returning a zero-copy view whenever memory layout allows."""
        arr = np.asarray(tensor)
        try:
            return arr.reshape(tuple(int(s) for s in new_shape))
        except ValueError as exc:
            raise InvalidPhysicalParameterError(
                f"Cannot reshape tensor of shape {arr.shape} into {tuple(new_shape)}."
            ) from exc

    @classmethod
    def apply_local_operator_to_state_tensor(
        cls,
        state_tensor: np.ndarray,
        local_op: np.ndarray,
        axis: int
    ) -> np.ndarray:
        """
        Applies a 2D local operator O (shape d_k x d_k) to axis `axis` of a rank-N
        state tensor |Psi> (shape d_0 x ... x d_{N-1}) without constructing any
        global composite matrix.
        """
        psi = cls._as_complex(state_tensor)
        op = cls._as_complex(local_op)
        if op.ndim != 2 or op.shape[0] != op.shape[1]:
            raise InvalidPhysicalParameterError(f"local_op must be square 2D; got {op.shape}.")
        ax = int(axis)
        if ax < 0:
            ax += psi.ndim
        if ax < 0 or ax >= psi.ndim:
            raise InvalidPhysicalParameterError(f"axis {axis} out of range for rank-{psi.ndim} state tensor.")
        if psi.shape[ax] != op.shape[1]:
            raise InvalidPhysicalParameterError(
                f"local_op dim {op.shape[1]} != state axis {ax} dim {psi.shape[ax]}."
            )

        # tensordot puts the contracted output axis at position 0; move it back to `ax`
        res = np.tensordot(op, psi, axes=([1], [ax]))
        return np.moveaxis(res, 0, ax)

    @classmethod
    def apply_multi_axis_operator_to_state_tensor(
        cls,
        state_tensor: np.ndarray,
        op_matrix: np.ndarray,
        axes: Sequence[int]
    ) -> np.ndarray:
        """
        Applies a multi-subsystem operator O (shape D_sub x D_sub) acting jointly on
        ordered `axes` of a rank-N state tensor |Psi> without forming the global matrix.
        """
        psi = cls._as_complex(state_tensor)
        op = cls._as_complex(op_matrix)
        n = psi.ndim
        ax_list = [int(a) + n if int(a) < 0 else int(a) for a in axes]
        if len(ax_list) == 0 or len(set(ax_list)) != len(ax_list) or any(a < 0 or a >= n for a in ax_list):
            raise InvalidPhysicalParameterError(f"Invalid target axes {axes} for rank-{n} tensor.")

        sub_dims = tuple(psi.shape[a] for a in ax_list)
        d_sub = int(np.prod(sub_dims))
        if op.shape != (d_sub, d_sub):
            raise InvalidPhysicalParameterError(
                f"Multi-axis operator shape {op.shape} != expected ({d_sub}, {d_sub}) for axes {ax_list}."
            )

        k = len(ax_list)
        op_t = op.reshape(sub_dims + sub_dims)
        # Contract ket indices (last k axes of op_t) with target axes of psi
        res = np.tensordot(op_t, psi, axes=(list(range(k, 2 * k)), ax_list))
        # Output has the k new subsystem axes at positions 0..k-1; move them back to ax_list
        return np.moveaxis(res, list(range(k)), ax_list)
