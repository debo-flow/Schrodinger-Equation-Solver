"""
Sparse-Native Second-Quantization Operators & Operator Sequences (Milestone 39).

Applies bosonic and fermionic creation, annihilation, and number operators
directly on `ManyBodyState` instances (preserving DENSE, SPARSE, and BITSTRING
storage backends without unnecessary dense matrix allocations):

  - Bosons:
      a_k^dag |..., n_k, ...> = sqrt(n_k + 1) |..., n_k + 1, ...>
      a_k     |..., n_k, ...> = sqrt(n_k)     |..., n_k - 1, ...>
      [a_i, a_j^dag] = delta_{ij},  [a_i, a_j] = 0,  [a_i^dag, a_j^dag] = 0

  - Fermions (canonical mode ordering 0 < 1 < ... < M - 1):
      sgn_k(n) = (-1)^{sum_{j < k} n_j}
      c_k^dag |..., n_k=0, ...> = sgn_k(n) |..., n_k=1, ...>
      c_k     |..., n_k=1, ...> = sgn_k(n) |..., n_k=0, ...>
      {c_i, c_j^dag} = delta_{ij},  {c_i, c_j} = 0,  {c_i^dag, c_j^dag} = 0

Sector Transition Semantics:
  - On multi-sector `FockSpace`s, operators remain inside the same `FockSpace`
    (dropping transitions that step outside configured particle/mode cutoffs).
  - On fixed-N `FockSpace`s, `create()` / `annihilate()` automatically transition
    to the shifted fixed-(N +/- 1) `FockSpace` when `auto_shift_sector=True`
    (unless `target_space` is provided explicitly or N +/- 1 is empty/invalid,
    in which case a zero state is returned cleanly).
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.hilbert.memory import MemoryEstimator
from schrodinger.statistics.particles import ParticleStatistics
from schrodinger.statistics.second_quantization import AlgebraValidationReport
from .modes import (
    bitstring_to_occupation,
    fermionic_bitstring_sign,
    fermionic_occupation_sign,
    occupation_to_bitstring,
    popcount
)
from .space import BosonicFockSpace, FermionicFockSpace, FockSpace
from .state import ManyBodyState, StorageBackend


class OperatorKind(str, Enum):
    CREATE = "create"
    ANNIHILATE = "annihilate"
    NUMBER = "number"


@dataclass(frozen=True)
class ElementaryOp:
    """Single mode-indexed second-quantized operator (a_m^dag, a_m, or n_m)."""
    kind: OperatorKind
    mode: Union[int, str]

    @classmethod
    def create(cls, mode: Union[int, str]) -> "ElementaryOp":
        return cls(OperatorKind.CREATE, mode)

    @classmethod
    def annihilate(cls, mode: Union[int, str]) -> "ElementaryOp":
        return cls(OperatorKind.ANNIHILATE, mode)

    @classmethod
    def number(cls, mode: Union[int, str]) -> "ElementaryOp":
        return cls(OperatorKind.NUMBER, mode)

    def dagger(self) -> "ElementaryOp":
        if self.kind == OperatorKind.CREATE:
            return ElementaryOp(OperatorKind.ANNIHILATE, self.mode)
        if self.kind == OperatorKind.ANNIHILATE:
            return ElementaryOp(OperatorKind.CREATE, self.mode)
        return self


@dataclass(frozen=True)
class OperatorSequence:
    """
    Weighted product of elementary second-quantized operators applied in standard
    quantum right-to-left order:
        (coeff * op_0 * op_1 * ... * op_{k-1}) |Psi> = coeff * op_0(...(op_{k-1}|Psi>)).
    """
    operators: Tuple[ElementaryOp, ...]
    coefficient: complex = 1.0 + 0.0j
    label: str = "OpSeq"

    def dagger(self) -> "OperatorSequence":
        return OperatorSequence(
            operators=tuple(op.dagger() for op in reversed(self.operators)),
            coefficient=np.conj(complex(self.coefficient)),
            label=f"({self.label})†"
        )

    def __mul__(self, other: "OperatorSequence") -> "OperatorSequence":
        if not isinstance(other, OperatorSequence):
            raise InvalidPhysicalParameterError("Can only compose OperatorSequence with OperatorSequence.")
        return OperatorSequence(
            operators=self.operators + other.operators,
            coefficient=complex(self.coefficient) * complex(other.coefficient),
            label=f"{self.label}*{other.label}"
        )

    def __rmul__(self, scalar: complex) -> "OperatorSequence":
        return OperatorSequence(
            operators=self.operators,
            coefficient=complex(scalar) * complex(self.coefficient),
            label=self.label
        )


class FockOperatorEngine:
    """Sparse-native operator application, sequence evaluation, CSR matrices, and CCR/CAR validation."""

    @staticmethod
    def _resolve_target_space(
        src: FockSpace,
        delta_n: int,
        target_space: Optional[FockSpace],
        auto_shift_sector: bool
    ) -> Optional[FockSpace]:
        if target_space is not None:
            if target_space.num_modes != src.num_modes or target_space.statistics != src.statistics:
                raise InvalidPhysicalParameterError(
                    f"target_space '{target_space.name}' has incompatible modes or statistics with '{src.name}'."
                )
            return target_space

        if delta_n == 0 or not src.is_fixed_particle_number or not auto_shift_sector:
            return src

        new_n = src.particle_sectors[0] + delta_n
        if new_n < 0:
            return None
        if src.is_fermionic:
            active = sum(1 for c in src.mode_caps if c >= 1)
            if new_n > active:
                return None
            return FermionicFockSpace(
                num_modes=src.num_modes,
                num_particles=new_n,
                modes=src.modes,
                allowed_modes=[k for k in range(src.num_modes) if src.mode_caps[k] > 0],
                policy=src.policy
            )
        # Bosonic fixed-N shift: allow unconstrained cap >= new_n unless explicit ModeSpec cap exists
        cls_b = BosonicFockSpace
        new_max_occ = max(src.max_occ_per_mode, new_n) if all(m.max_occupation is None for m in src.modes) else src.max_occ_per_mode
        if sum(min(new_max_occ, m.max_occupation) if m.max_occupation is not None else new_max_occ for m in src.modes) < new_n:
            return None
        return cls_b(
            num_modes=src.num_modes,
            num_particles=new_n,
            max_occ_per_mode=new_max_occ,
            modes=src.modes,
            allowed_modes=[k for k in range(src.num_modes) if src.mode_caps[k] > 0],
            policy=src.policy
        )

    @classmethod
    def apply_elementary(
        cls,
        state: ManyBodyState,
        op: ElementaryOp,
        target_space: Optional[FockSpace] = None,
        auto_shift_sector: bool = True
    ) -> ManyBodyState:
        """Applies a single creation, annihilation, or number operator directly in the state's native backend."""
        src_space = state.fock_space
        m = src_space.mode_index(op.mode)
        delta_n = 1 if op.kind == OperatorKind.CREATE else (-1 if op.kind == OperatorKind.ANNIHILATE else 0)
        dst_space = cls._resolve_target_space(src_space, delta_n, target_space, auto_shift_sector)
        if dst_space is None or state.is_zero():
            return ManyBodyState.zero(src_space if dst_space is None else dst_space, backend=state.backend)

        is_f = src_space.is_fermionic
        bit_mask = 1 << m

        # Fast path for fermionic bitstring backend (zero tuple allocation!)
        if state.backend == StorageBackend.BITSTRING and is_f:
            out_b: Dict[int, complex] = {}
            for b, amp in state.to_bitstring_dict().items():
                occ_m = 1 if (b & bit_mask) else 0
                if op.kind == OperatorKind.NUMBER:
                    if occ_m == 1:
                        out_b[b] = amp
                elif op.kind == OperatorKind.CREATE:
                    if occ_m == 0 and dst_space.mode_caps[m] >= 1:
                        nb = b | bit_mask
                        if popcount(nb) in dst_space.sector_dimensions:
                            sgn = fermionic_bitstring_sign(b, m)
                            out_b[nb] = out_b.get(nb, 0.0j) + sgn * amp
                else:  # ANNIHILATE
                    if occ_m == 1:
                        nb = b ^ bit_mask
                        if popcount(nb) in dst_space.sector_dimensions:
                            sgn = fermionic_bitstring_sign(b, m)
                            out_b[nb] = out_b.get(nb, 0.0j) + sgn * amp
            return ManyBodyState(
                dst_space,
                backend=StorageBackend.BITSTRING,
                bitstring_amplitudes=out_b,
                normalize=False,
                allow_zero=True,
                label=f"{op.kind.value}_{m}({state.label})"
            )

        # General sparse / dense occupation transition
        out_s: Dict[Tuple[int, ...], complex] = {}
        for occ, amp in state.iter_items():
            n_m = occ[m]
            if op.kind == OperatorKind.NUMBER:
                if n_m > 0:
                    out_s[occ] = float(n_m) * amp
            elif op.kind == OperatorKind.CREATE:
                if is_f:
                    if n_m >= 1 or dst_space.mode_caps[m] < 1:
                        continue
                    nxt_list = list(occ)
                    nxt_list[m] = 1
                    nxt = tuple(nxt_list)
                    if sum(nxt) in dst_space.sector_dimensions:
                        sgn = fermionic_occupation_sign(occ, m)
                        out_s[nxt] = out_s.get(nxt, 0.0j) + sgn * amp
                else:
                    if n_m + 1 > dst_space.mode_caps[m]:
                        continue
                    nxt_list = list(occ)
                    nxt_list[m] = n_m + 1
                    nxt = tuple(nxt_list)
                    if sum(nxt) in dst_space.sector_dimensions:
                        coeff = math.sqrt(float(n_m + 1))
                        out_s[nxt] = out_s.get(nxt, 0.0j) + coeff * amp
            else:  # ANNIHILATE
                if n_m == 0:
                    continue
                if is_f:
                    nxt_list = list(occ)
                    nxt_list[m] = 0
                    nxt = tuple(nxt_list)
                    if sum(nxt) in dst_space.sector_dimensions:
                        sgn = fermionic_occupation_sign(occ, m)
                        out_s[nxt] = out_s.get(nxt, 0.0j) + sgn * amp
                else:
                    nxt_list = list(occ)
                    nxt_list[m] = n_m - 1
                    nxt = tuple(nxt_list)
                    if sum(nxt) in dst_space.sector_dimensions:
                        coeff = math.sqrt(float(n_m))
                        out_s[nxt] = out_s.get(nxt, 0.0j) + coeff * amp

        res_sparse = ManyBodyState(
            dst_space,
            backend=StorageBackend.SPARSE,
            sparse_amplitudes=out_s,
            normalize=False,
            allow_zero=True,
            label=f"{op.kind.value}_{m}({state.label})"
        )
        return res_sparse.to_backend(StorageBackend.DENSE) if state.backend == StorageBackend.DENSE else res_sparse

    @classmethod
    def create(
        cls,
        state: ManyBodyState,
        mode: Union[int, str],
        target_space: Optional[FockSpace] = None,
        auto_shift_sector: bool = True
    ) -> ManyBodyState:
        return cls.apply_elementary(state, ElementaryOp.create(mode), target_space=target_space, auto_shift_sector=auto_shift_sector)

    @classmethod
    def annihilate(
        cls,
        state: ManyBodyState,
        mode: Union[int, str],
        target_space: Optional[FockSpace] = None,
        auto_shift_sector: bool = True
    ) -> ManyBodyState:
        return cls.apply_elementary(state, ElementaryOp.annihilate(mode), target_space=target_space, auto_shift_sector=auto_shift_sector)

    @classmethod
    def number(cls, state: ManyBodyState, mode: Union[int, str]) -> ManyBodyState:
        return cls.apply_elementary(state, ElementaryOp.number(mode), auto_shift_sector=False)

    @classmethod
    def apply_sequence(
        cls,
        state: ManyBodyState,
        sequence: OperatorSequence,
        auto_shift_sector: bool = True
    ) -> ManyBodyState:
        """Applies `sequence` right-to-left to `state`."""
        cur = state.copy()
        for op in reversed(sequence.operators):
            if cur.is_zero():
                break
            cur = cls.apply_elementary(cur, op, auto_shift_sector=auto_shift_sector)
        if abs(sequence.coefficient - 1.0) > 1e-15:
            cur = complex(sequence.coefficient) * cur
        return cur

    @classmethod
    def sequence_expectation(
        cls,
        state: ManyBodyState,
        sequence: OperatorSequence,
        require_normalized: bool = True
    ) -> complex:
        """Evaluates <state | sequence | state> without building any global matrix."""
        if require_normalized and not state.is_normalized(tol=1e-8):
            raise NormalizationError(f"State '{state.label}' must be normalized (norm={state.norm:.6g}).")
        acted = cls.apply_sequence(state, sequence, auto_shift_sector=True)
        if acted.is_zero():
            return 0.0 + 0.0j
        if not acted.fock_space.is_compatible_with(state.fock_space):
            # Different particle-number sector => strictly orthogonal => expectation == 0
            return 0.0 + 0.0j
        return state.inner_product(acted)

    # ------------------------------------------------------------------
    # Sparse CSR Matrix Assembly (Memory-Guarded) & Algebra Validation
    # ------------------------------------------------------------------
    @classmethod
    def elementary_sparse_matrix(
        cls,
        space: FockSpace,
        op: ElementaryOp
    ) -> sparse.csr_matrix:
        """Builds sparse CSR operator matrix acting strictly within `space`."""
        space.require_dense_allowed(context=f"building CSR matrix for {op.kind.value}_{op.mode}")
        d = space.total_dim
        MemoryEstimator.check_sparse_allocation(d, d, policy=space.policy, context=f"CSR {op.kind.value}_{op.mode}")
        m = space.mode_index(op.mode)
        is_f = space.is_fermionic
        occs = space.basis_occupations()

        rows: List[int] = []
        cols: List[int] = []
        data: List[complex] = []

        for col_idx, occ in enumerate(occs):
            n_m = occ[m]
            if op.kind == OperatorKind.NUMBER:
                if n_m > 0:
                    rows.append(col_idx)
                    cols.append(col_idx)
                    data.append(complex(float(n_m)))
            elif op.kind == OperatorKind.CREATE:
                if is_f:
                    if n_m >= 1 or space.mode_caps[m] < 1:
                        continue
                    nxt = list(occ)
                    nxt[m] = 1
                    nxt_t = tuple(nxt)
                    if sum(nxt_t) in space.sector_dimensions:
                        rows.append(space.index_of(nxt_t))
                        cols.append(col_idx)
                        data.append(complex(fermionic_occupation_sign(occ, m)))
                else:
                    if n_m + 1 > space.mode_caps[m]:
                        continue
                    nxt = list(occ)
                    nxt[m] = n_m + 1
                    nxt_t = tuple(nxt)
                    if sum(nxt_t) in space.sector_dimensions:
                        rows.append(space.index_of(nxt_t))
                        cols.append(col_idx)
                        data.append(complex(math.sqrt(float(n_m + 1))))
            else:
                if n_m == 0:
                    continue
                if is_f:
                    nxt = list(occ)
                    nxt[m] = 0
                    nxt_t = tuple(nxt)
                    if sum(nxt_t) in space.sector_dimensions:
                        rows.append(space.index_of(nxt_t))
                        cols.append(col_idx)
                        data.append(complex(fermionic_occupation_sign(occ, m)))
                else:
                    nxt = list(occ)
                    nxt[m] = n_m - 1
                    nxt_t = tuple(nxt)
                    if sum(nxt_t) in space.sector_dimensions:
                        rows.append(space.index_of(nxt_t))
                        cols.append(col_idx)
                        data.append(complex(math.sqrt(float(n_m))))

        return sparse.csr_matrix((data, (rows, cols)), shape=(d, d), dtype=np.complex128)

    @classmethod
    def total_number_sparse_matrix(cls, space: FockSpace) -> sparse.csr_matrix:
        space.require_dense_allowed("total_number_sparse_matrix")
        diag = np.array([float(sum(occ)) for occ in space.basis_occupations()], dtype=np.complex128)
        return sparse.diags(diag, format="csr")

    @classmethod
    def validate_canonical_algebra(cls, space: FockSpace, tol: float = 1e-12) -> AlgebraValidationReport:
        """
        Verifies canonical bosonic CCR ([a_i, a_j^dag] = delta_ij on interior states)
        or fermionic CAR ({c_i, c_j^dag} = delta_ij across full Fock space) on `space`.
        """
        occs = space.basis_occupations()
        m = space.num_modes
        d = space.total_dim
        a_ops = [cls.elementary_sparse_matrix(space, ElementaryOp.annihilate(k)) for k in range(m)]
        ad_ops = [cls.elementary_sparse_matrix(space, ElementaryOp.create(k)) for k in range(m)]

        if space.is_fermionic:
            # Interior requires both N-1 and N+1 (when reachable) to be inside `space`
            interior = [
                idx for idx, occ in enumerate(occs)
                if (sum(occ) == 0 or (sum(occ) - 1) in space.sector_dimensions)
                and (sum(occ) == m or (sum(occ) + 1) in space.sector_dimensions)
            ]
            sign_op = +1.0
        else:
            interior = [
                idx for idx, occ in enumerate(occs)
                if (sum(occ) + 1) in space.sector_dimensions
                and all(occ[k] + 1 <= space.mode_caps[k] for k in range(m))
            ]
            sign_op = -1.0

        if len(interior) == 0:
            raise InvalidPhysicalParameterError(
                f"FockSpace '{space.name}' has no interior states for CCR/CAR verification "
                "(need multi-sector space including N and N+1)."
            )

        idx_arr = np.array(interior, dtype=np.int64)
        proj = sparse.csr_matrix(
            (np.ones(idx_arr.size, dtype=np.complex128), (idx_arr, np.arange(idx_arr.size))),
            shape=(d, idx_arr.size),
            dtype=np.complex128
        )

        def _max_abs(mat: sparse.spmatrix) -> float:
            c = mat.tocsr()
            return float(np.max(np.abs(c.data))) if c.nnz > 0 else 0.0

        max_mixed = 0.0
        max_aa = 0.0
        max_adad = 0.0
        for i in range(m):
            for j in range(m):
                mixed = (a_ops[i] @ ad_ops[j] + sign_op * (ad_ops[j] @ a_ops[i])) @ proj
                if i == j:
                    mixed = mixed - proj
                max_mixed = max(max_mixed, _max_abs(mixed))
                aa = (a_ops[i] @ a_ops[j] + sign_op * (a_ops[j] @ a_ops[i])) @ proj
                max_aa = max(max_aa, _max_abs(aa))
                adad = (ad_ops[i] @ ad_ops[j] + sign_op * (ad_ops[j] @ ad_ops[i])) @ proj
                max_adad = max(max_adad, _max_abs(adad))

        passed = (max_mixed <= tol) and (max_aa <= tol) and (max_adad <= tol)
        note = (
            f"Verified {'fermionic CAR' if space.is_fermionic else 'bosonic CCR'} "
            f"on {idx_arr.size}/{d} interior states of {space.name}."
        )
        return AlgebraValidationReport(
            statistics=space.statistics,
            num_modes=m,
            fock_dim=d,
            checked_interior_dim=int(idx_arr.size),
            max_mixed_error=max_mixed,
            max_ann_ann_error=max_aa,
            max_cre_cre_error=max_adad,
            passed=passed,
            note=note
        )
