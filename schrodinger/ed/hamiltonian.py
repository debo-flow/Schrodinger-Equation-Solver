"""
Many-Body Hamiltonian, Sparse Fock-Basis Builder & Matrix-Free LinearOperator (Milestone 40).

Constructs and validates second-quantized Hamiltonians on Milestone 39 `FockSpace`s:
    H = E_const * I
      + sum_{p, q} h_{pq} a_p^dag a_q
      + (1/2) sum_{p, q, r, s} V_{pqrs} a_p^dag a_q^dag a_s a_r
      + sum_m custom_term_m (via `OperatorSequence`s)

Supports:
  1. Sparse COO -> CSR / CSC assembly (`FockBasisHamiltonianBuilder`) with strict
     pre-allocation dimension, nnz, and memory safeguards (`MemoryPolicy`).
  2. True Matrix-Free Hamiltonian-vector application (`MatrixFreeFockHamiltonian`)
     subclassed from `scipy.sparse.linalg.LinearOperator` (applies H|psi> directly
     from one-body/two-body rules without materializing any D x D matrix).
  3. Direct validation of Hermiticity, particle-number conservation, and basis
     compatibility, plus standard spinful Fermi-Hubbard & Bose-Hubbard constructors.
"""

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from schrodinger.exceptions import (
    HamiltonianConstructionError,
    InvalidPhysicalParameterError,
    ResourceLimitError
)
from schrodinger.fock.modes import (
    bitstring_to_occupation,
    fermionic_bitstring_sign,
    fermionic_occupation_sign,
    occupation_to_bitstring
)
from schrodinger.fock.operators import ElementaryOp, FockOperatorEngine, OperatorSequence
from schrodinger.fock.space import BosonicFockSpace, FermionicFockSpace, FockSpace
from schrodinger.fock.state import ManyBodyState, StorageBackend
from schrodinger.hilbert.memory import MemoryEstimator
from .matrix_elements import (
    INTERACTION_INDEX_CONVENTION,
    OneBodyMatrixElements,
    SparseTwoBodyTensor,
    TwoBodyInteractionElements
)


@dataclass(frozen=True)
class HamiltonianBuildStats:
    dim: int
    nnz: int
    density: float
    format: str
    estimated_bytes: int
    build_time_ms: float


@dataclass(frozen=True)
class HamiltonianValidationReport:
    dim: int
    is_hermitian: bool
    hermiticity_error: float
    conserves_particle_number: bool
    is_real_valued: bool
    note: str


def _apply_one_body_occ(
    occ: Tuple[int, ...],
    p: int,
    q: int,
    is_fermion: bool,
    mode_caps: Tuple[int, ...]
) -> Tuple[complex, Optional[Tuple[int, ...]]]:
    """Applies a_p^dag a_q |occ> directly (identical convention to Milestone 39 `FockOperatorEngine`)."""
    if occ[q] == 0:
        return 0.0j, None
    if p == q:
        return complex(float(occ[q])), occ
    if is_fermion:
        if occ[p] >= 1 or mode_caps[p] < 1:
            return 0.0j, None
        sgn_q = fermionic_occupation_sign(occ, q)
        mid = list(occ)
        mid[q] = 0
        sgn_p = fermionic_occupation_sign(mid, p)
        mid[p] = 1
        return complex(sgn_q * sgn_p), tuple(mid)
    if occ[p] + 1 > mode_caps[p]:
        return 0.0j, None
    coeff = math.sqrt(float(occ[q]) * float(occ[p] + 1))
    nxt = list(occ)
    nxt[q] -= 1
    nxt[p] += 1
    return complex(coeff), tuple(nxt)


def _apply_two_body_occ(
    occ: Tuple[int, ...],
    p: int,
    q: int,
    r: int,
    s: int,
    is_fermion: bool,
    mode_caps: Tuple[int, ...]
) -> Tuple[complex, Optional[Tuple[int, ...]]]:
    """Applies a_p^dag a_q^dag a_s a_r |occ> right-to-left (r -> s -> q -> p)."""
    if is_fermion and (r == s or p == q):
        return 0.0j, None
    cur = list(occ)
    amp = 1.0

    # 1. Annihilate r
    if cur[r] == 0:
        return 0.0j, None
    if is_fermion:
        amp *= fermionic_occupation_sign(cur, r)
        cur[r] = 0
    else:
        amp *= math.sqrt(float(cur[r]))
        cur[r] -= 1

    # 2. Annihilate s
    if cur[s] == 0:
        return 0.0j, None
    if is_fermion:
        amp *= fermionic_occupation_sign(cur, s)
        cur[s] = 0
    else:
        amp *= math.sqrt(float(cur[s]))
        cur[s] -= 1

    # 3. Create q
    if is_fermion:
        if cur[q] >= 1 or mode_caps[q] < 1:
            return 0.0j, None
        amp *= fermionic_occupation_sign(cur, q)
        cur[q] = 1
    else:
        if cur[q] + 1 > mode_caps[q]:
            return 0.0j, None
        cur[q] += 1
        amp *= math.sqrt(float(cur[q]))

    # 4. Create p
    if is_fermion:
        if cur[p] >= 1 or mode_caps[p] < 1:
            return 0.0j, None
        amp *= fermionic_occupation_sign(cur, p)
        cur[p] = 1
    else:
        if cur[p] + 1 > mode_caps[p]:
            return 0.0j, None
        cur[p] += 1
        amp *= math.sqrt(float(cur[p]))

    return complex(amp), tuple(cur)


class MatrixFreeFockHamiltonian(LinearOperator):
    """
    True matrix-free `scipy.sparse.linalg.LinearOperator` applying H|psi> in
    canonical Fock basis ordering without constructing any D x D matrix.
    """

    def __init__(self, hamiltonian: "ManyBodyHamiltonian"):
        self.hamiltonian = hamiltonian
        self.fock_space = hamiltonian.fock_space
        self.fock_space.require_dense_allowed("MatrixFreeFockHamiltonian state vector")
        d = self.fock_space.total_dim
        super().__init__(dtype=np.complex128, shape=(d, d))
        self._occs = self.fock_space.basis_occupations()
        self._lookup: Dict[Tuple[int, ...], int] = {occ: idx for idx, occ in enumerate(self._occs)}
        self._h1_terms = hamiltonian.one_body.nonzero_terms() if hamiltonian.one_body is not None else []
        self._v2_terms = (
            [(p, q, r, s, 0.5 * val) for (p, q, r, s), val in hamiltonian.two_body.entries.items()]
            if hamiltonian.two_body is not None
            else []
        )

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        vec = np.asarray(x, dtype=np.complex128).ravel()
        d = self.shape[0]
        if vec.size != d:
            raise InvalidPhysicalParameterError(f"Vector length {vec.size} != Hamiltonian dim {d}.")

        out = np.zeros(d, dtype=np.complex128)
        if abs(self.hamiltonian.constant_shift) > 1e-15:
            out += self.hamiltonian.constant_shift * vec

        is_f = self.fock_space.is_fermionic
        caps = self.fock_space.mode_caps
        lookup = self._lookup

        for col_idx, occ in enumerate(self._occs):
            c_in = vec[col_idx]
            if abs(c_in) <= 1e-16:
                continue

            for p, q, h_val in self._h1_terms:
                coeff, nxt = _apply_one_body_occ(occ, p, q, is_f, caps)
                if nxt is not None:
                    row_idx = lookup.get(nxt)
                    if row_idx is not None:
                        out[row_idx] += (h_val * coeff) * c_in

            for p, q, r, s, v_half in self._v2_terms:
                coeff, nxt = _apply_two_body_occ(occ, p, q, r, s, is_f, caps)
                if nxt is not None:
                    row_idx = lookup.get(nxt)
                    if row_idx is not None:
                        out[row_idx] += (v_half * coeff) * c_in

        if self.hamiltonian.custom_terms:
            mb = ManyBodyState.from_dense_vector(self.fock_space, vec, normalize=False, allow_zero=True)
            for seq in self.hamiltonian.custom_terms:
                acted = FockOperatorEngine.apply_sequence(mb, seq, auto_shift_sector=False)
                if not acted.is_zero():
                    out += acted.to_dense_vector()

        return out

    def _rmatvec(self, x: np.ndarray) -> np.ndarray:
        # Hermitian operator: H^dagger == H
        return self._matvec(x)


class FockBasisHamiltonianBuilder:
    """Assembles sparse COO/CSR/CSC matrices for a `ManyBodyHamiltonian` with memory/nnz guards."""

    DEFAULT_MAX_NNZ: int = 20_000_000

    @classmethod
    def build_sparse(
        cls,
        hamiltonian: "ManyBodyHamiltonian",
        fmt: str = "csr",
        max_nnz: int = DEFAULT_MAX_NNZ,
        zero_tol: float = 1e-15
    ) -> Tuple[sparse.spmatrix, HamiltonianBuildStats]:
        if fmt not in ("csr", "csc", "coo"):
            raise InvalidPhysicalParameterError(f"Unsupported sparse format '{fmt}'; expected 'csr', 'csc', or 'coo'.")

        space = hamiltonian.fock_space
        space.require_dense_allowed("FockBasisHamiltonianBuilder basis indexing")
        d = space.total_dim
        occs = space.basis_occupations()
        lookup: Dict[Tuple[int, ...], int] = {occ: idx for idx, occ in enumerate(occs)}
        is_f = space.is_fermionic
        caps = space.mode_caps

        h1_terms = hamiltonian.one_body.nonzero_terms() if hamiltonian.one_body is not None else []
        v2_terms = (
            [(p, q, r, s, 0.5 * val) for (p, q, r, s), val in hamiltonian.two_body.entries.items()]
            if hamiltonian.two_body is not None
            else []
        )

        # Conservative pre-assembly check
        MemoryEstimator.check_sparse_allocation(d, min(max_nnz, max(d, d * max(1, len(h1_terms)))), policy=space.policy, context="FockBasisHamiltonianBuilder")

        t0 = time.perf_counter()
        rows: List[int] = []
        cols: List[int] = []
        data: List[complex] = []

        if abs(hamiltonian.constant_shift) > zero_tol:
            c0 = complex(hamiltonian.constant_shift)
            for idx in range(d):
                rows.append(idx)
                cols.append(idx)
                data.append(c0)

        for col_idx, occ in enumerate(occs):
            for p, q, h_val in h1_terms:
                coeff, nxt = _apply_one_body_occ(occ, p, q, is_f, caps)
                if nxt is not None:
                    row_idx = lookup.get(nxt)
                    if row_idx is not None:
                        val = h_val * coeff
                        if abs(val) > zero_tol:
                            rows.append(row_idx)
                            cols.append(col_idx)
                            data.append(val)

            for p, q, r, s, v_half in v2_terms:
                coeff, nxt = _apply_two_body_occ(occ, p, q, r, s, is_f, caps)
                if nxt is not None:
                    row_idx = lookup.get(nxt)
                    if row_idx is not None:
                        val = v_half * coeff
                        if abs(val) > zero_tol:
                            rows.append(row_idx)
                            cols.append(col_idx)
                            data.append(val)

            if len(data) > max_nnz:
                raise ResourceLimitError(
                    f"Sparse Hamiltonian assembly exceeded max_nnz={max_nnz:,} at column {col_idx}/{d}. "
                    "Use MatrixFreeFockHamiltonian or symmetry-sector restriction."
                )

        mat_coo = sparse.coo_matrix((data, (rows, cols)), shape=(d, d), dtype=np.complex128)
        mat_csr = mat_coo.tocsr()
        mat_csr.sum_duplicates()

        # Add custom OperatorSequence terms if any
        if hamiltonian.custom_terms:
            for seq in hamiltonian.custom_terms:
                seq_mat = sparse.eye(d, dtype=np.complex128, format="csr")
                for op in reversed(seq.operators):
                    seq_mat = FockOperatorEngine.elementary_sparse_matrix(space, op) @ seq_mat
                mat_csr = (mat_csr + complex(seq.coefficient) * seq_mat).tocsr()

        # Eliminate numerical zeros cleanly
        if mat_csr.nnz > 0:
            mat_csr.data[np.abs(mat_csr.data) <= zero_tol] = 0.0
            mat_csr.eliminate_zeros()

        if mat_csr.nnz > max_nnz:
            raise ResourceLimitError(f"Assembled nnz={mat_csr.nnz:,} exceeds max_nnz={max_nnz:,}.")

        est_bytes = int(mat_csr.data.nbytes + mat_csr.indices.nbytes + mat_csr.indptr.nbytes)
        if est_bytes > space.policy.max_sparse_bytes:
            raise ResourceLimitError(
                f"Assembled sparse Hamiltonian uses {est_bytes / (1024**2):.2f} MiB, "
                f"exceeding policy.max_sparse_bytes ({space.policy.max_sparse_bytes / (1024**2):.2f} MiB)."
            )

        out_mat: sparse.spmatrix
        if fmt == "csr":
            out_mat = mat_csr
        elif fmt == "csc":
            out_mat = mat_csr.tocsc()
        else:
            out_mat = mat_csr.tocoo()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats = HamiltonianBuildStats(
            dim=d,
            nnz=int(out_mat.nnz),
            density=float(out_mat.nnz) / max(1, d * d),
            format=fmt,
            estimated_bytes=est_bytes,
            build_time_ms=dt_ms
        )
        return out_mat, stats


class ManyBodyHamiltonian:
    """
    Unified second-quantized many-body Hamiltonian over a Milestone 39 `FockSpace`.
    Supports lazy sparse CSR/CSC/COO construction, matrix-free `LinearOperator`
    application, direct `ManyBodyState` action, Hermiticity validation, and
    standard Hubbard / non-interacting model constructors.
    """

    def __init__(
        self,
        fock_space: FockSpace,
        one_body: Optional[Union[OneBodyMatrixElements, np.ndarray]] = None,
        two_body: Optional[Union[SparseTwoBodyTensor, np.ndarray]] = None,
        custom_terms: Optional[Sequence[OperatorSequence]] = None,
        constant_shift: float = 0.0,
        name: str = "H_many_body",
        hermiticity_tol: float = 1e-10
    ):
        if not isinstance(fock_space, FockSpace):
            raise InvalidPhysicalParameterError("fock_space must be a FockSpace instance.")
        self.fock_space: FockSpace = fock_space
        self.name: str = str(name)
        self.constant_shift: float = float(constant_shift)
        self.hermiticity_tol: float = float(hermiticity_tol)
        self.convention: str = INTERACTION_INDEX_CONVENTION

        if one_body is None:
            self.one_body: Optional[OneBodyMatrixElements] = None
        elif isinstance(one_body, OneBodyMatrixElements):
            if one_body.num_modes != fock_space.num_modes:
                raise InvalidPhysicalParameterError("one_body.num_modes != fock_space.num_modes.")
            self.one_body = one_body
        else:
            self.one_body = OneBodyMatrixElements(one_body, tol=hermiticity_tol, validate_hermitian=True)
            if self.one_body.num_modes != fock_space.num_modes:
                raise InvalidPhysicalParameterError("one_body matrix shape != fock_space.num_modes.")

        if two_body is None:
            self.two_body: Optional[SparseTwoBodyTensor] = None
        elif isinstance(two_body, SparseTwoBodyTensor):
            if two_body.num_modes != fock_space.num_modes:
                raise InvalidPhysicalParameterError("two_body.num_modes != fock_space.num_modes.")
            two_body.validate(tol=hermiticity_tol)
            self.two_body = two_body
        else:
            self.two_body = SparseTwoBodyTensor.from_dense(two_body)
            if self.two_body.num_modes != fock_space.num_modes:
                raise InvalidPhysicalParameterError("two_body tensor shape != fock_space.num_modes.")
            self.two_body.validate(tol=hermiticity_tol)

        self.custom_terms: Tuple[OperatorSequence, ...] = tuple(custom_terms) if custom_terms is not None else ()
        self._cached_csr: Optional[sparse.csr_matrix] = None
        self._cached_stats: Optional[HamiltonianBuildStats] = None

    @property
    def dim(self) -> int:
        return self.fock_space.total_dim

    @property
    def conserves_particle_number(self) -> bool:
        """True unless a custom OperatorSequence changes total particle number (sum(create) != sum(annihilate))."""
        for seq in self.custom_terms:
            dn = sum(1 if op.kind.value == "create" else (-1 if op.kind.value == "annihilate" else 0) for op in seq.operators)
            if dn != 0:
                return False
        return True

    def to_sparse(self, fmt: str = "csr", max_nnz: int = FockBasisHamiltonianBuilder.DEFAULT_MAX_NNZ) -> sparse.spmatrix:
        if self._cached_csr is None:
            mat, stats = FockBasisHamiltonianBuilder.build_sparse(self, fmt="csr", max_nnz=max_nnz)
            self._cached_csr = mat.tocsr()
            self._cached_stats = stats
        if fmt == "csr":
            return self._cached_csr.copy()
        if fmt == "csc":
            return self._cached_csr.tocsc()
        if fmt == "coo":
            return self._cached_csr.tocoo()
        raise InvalidPhysicalParameterError(f"Unsupported sparse format '{fmt}'.")

    def build_stats(self) -> HamiltonianBuildStats:
        if self._cached_stats is None:
            self.to_sparse("csr")
        return self._cached_stats  # type: ignore[return-value]

    def to_dense(self) -> np.ndarray:
        MemoryEstimator.check_dense_matrix_allocation(self.dim, self.dim, policy=self.fock_space.policy, context="ManyBodyHamiltonian.to_dense()")
        return self.to_sparse("csr").toarray()

    def as_linear_operator(self) -> MatrixFreeFockHamiltonian:
        """Returns true matrix-free `LinearOperator` (never builds D x D sparse/dense matrix)."""
        return MatrixFreeFockHamiltonian(self)

    def apply_to_state(self, state: ManyBodyState) -> ManyBodyState:
        """Applies H |state> natively in sparse/bitstring/dense storage without materializing D x D."""
        if not self.fock_space.is_compatible_with(state.fock_space):
            raise InvalidPhysicalParameterError("State FockSpace incompatible with ManyBodyHamiltonian.")
        if state.backend == StorageBackend.DENSE:
            vec = self.as_linear_operator().matvec(state.to_dense_vector())
            return ManyBodyState.from_dense_vector(self.fock_space, vec, normalize=False, allow_zero=True, label=f"H({state.label})")

        out_s: Dict[Tuple[int, ...], complex] = {}
        is_f = self.fock_space.is_fermionic
        caps = self.fock_space.mode_caps
        h1_terms = self.one_body.nonzero_terms() if self.one_body is not None else []
        v2_terms = (
            [(p, q, r, s, 0.5 * val) for (p, q, r, s), val in self.two_body.entries.items()]
            if self.two_body is not None
            else []
        )

        for occ, amp in state.iter_items():
            if abs(self.constant_shift) > 1e-15:
                out_s[occ] = out_s.get(occ, 0.0j) + self.constant_shift * amp
            for p, q, h_val in h1_terms:
                coeff, nxt = _apply_one_body_occ(occ, p, q, is_f, caps)
                if nxt is not None and sum(nxt) in self.fock_space.sector_dimensions:
                    out_s[nxt] = out_s.get(nxt, 0.0j) + (h_val * coeff) * amp
            for p, q, r, s, v_half in v2_terms:
                coeff, nxt = _apply_two_body_occ(occ, p, q, r, s, is_f, caps)
                if nxt is not None and sum(nxt) in self.fock_space.sector_dimensions:
                    out_s[nxt] = out_s.get(nxt, 0.0j) + (v_half * coeff) * amp

        res = ManyBodyState(self.fock_space, backend=StorageBackend.SPARSE, sparse_amplitudes=out_s, normalize=False, allow_zero=True, label=f"H({state.label})")
        for seq in self.custom_terms:
            res = res + FockOperatorEngine.apply_sequence(state, seq, auto_shift_sector=False)
        return res.to_backend(state.backend)

    def validate(self, tol: Optional[float] = None, matrix_free_checks: int = 3) -> HamiltonianValidationReport:
        """Validates Hermiticity (exact on sparse matrix or randomized Hermitian inner-product checks if matrix-free)."""
        check_tol = self.hermiticity_tol if tol is None else float(tol)
        if self._cached_csr is not None or self.dim <= 8192:
            mat = self.to_sparse("csr")
            diff = mat - mat.conj().T
            herm_err = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
            is_real = (float(np.max(np.abs(np.imag(mat.data)))) <= check_tol) if mat.nnz > 0 else True
            note = "Validated exact Hermiticity ||H - H†||_max on assembled CSR matrix."
        else:
            # Matrix-free randomized <u|Hv> == <Hu|v> Hermiticity check for huge spaces
            linop = self.as_linear_operator()
            rng = np.random.default_rng(40)
            herm_err = 0.0
            is_real = True
            for _ in range(matrix_free_checks):
                u = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
                v = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
                u /= np.linalg.norm(u)
                v /= np.linalg.norm(v)
                hu = linop.matvec(u)
                hv = linop.matvec(v)
                herm_err = max(herm_err, abs(np.vdot(u, hv) - np.vdot(hu, v)))
                if np.max(np.abs(np.imag(linop.matvec(np.real(u))))) > check_tol:
                    is_real = False
            note = f"Validated Hermiticity via {matrix_free_checks} randomized matrix-free <u|Hv>==<Hu|v> checks."

        return HamiltonianValidationReport(
            dim=self.dim,
            is_hermitian=(herm_err <= check_tol),
            hermiticity_error=herm_err,
            conserves_particle_number=self.conserves_particle_number,
            is_real_valued=is_real,
            note=note
        )

    def __add__(self, other: "ManyBodyHamiltonian") -> "ManyBodyHamiltonian":
        if not self.fock_space.is_compatible_with(other.fock_space):
            raise InvalidPhysicalParameterError("Cannot add ManyBodyHamiltonians on incompatible FockSpaces.")
        m = self.fock_space.num_modes
        h1_sum: Optional[OneBodyMatrixElements] = None
        if self.one_body is not None or other.one_body is not None:
            m1 = self.one_body.matrix if self.one_body is not None else np.zeros((m, m), dtype=np.complex128)
            m2 = other.one_body.matrix if other.one_body is not None else np.zeros((m, m), dtype=np.complex128)
            h1_sum = OneBodyMatrixElements(m1 + m2, validate_hermitian=False)

        v2_sum: Optional[SparseTwoBodyTensor] = None
        if self.two_body is not None or other.two_body is not None:
            merged = dict(self.two_body.entries) if self.two_body is not None else {}
            if other.two_body is not None:
                for k, v in other.two_body.entries.items():
                    merged[k] = merged.get(k, 0.0j) + v
            v2_sum = SparseTwoBodyTensor(num_modes=m, entries=merged)

        return ManyBodyHamiltonian(
            fock_space=self.fock_space,
            one_body=h1_sum,
            two_body=v2_sum,
            custom_terms=self.custom_terms + other.custom_terms,
            constant_shift=self.constant_shift + other.constant_shift,
            name=f"({self.name}+{other.name})",
            hermiticity_tol=max(self.hermiticity_tol, other.hermiticity_tol)
        )

    def scaled(self, scalar: float) -> "ManyBodyHamiltonian":
        s = float(scalar)
        h1_s = OneBodyMatrixElements(s * self.one_body.matrix, validate_hermitian=False) if self.one_body is not None else None
        v2_s = self.two_body.scaled(s) if self.two_body is not None else None
        c_terms = tuple(s * seq for seq in self.custom_terms)
        return ManyBodyHamiltonian(
            fock_space=self.fock_space,
            one_body=h1_s,
            two_body=v2_s,
            custom_terms=c_terms,
            constant_shift=s * self.constant_shift,
            name=f"{s}*{self.name}",
            hermiticity_tol=self.hermiticity_tol
        )

    # ------------------------------------------------------------------
    # Standard Many-Body Model Constructors
    # ------------------------------------------------------------------
    @classmethod
    def non_interacting(
        cls,
        fock_space: FockSpace,
        single_particle_energies: Sequence[float],
        name: str = "H_non_interacting"
    ) -> "ManyBodyHamiltonian":
        return cls(
            fock_space=fock_space,
            one_body=OneBodyMatrixElements.diagonal(single_particle_energies),
            name=name
        )

    @classmethod
    def spinful_fermi_hubbard_1d(
        cls,
        num_sites: int,
        num_particles: Optional[int] = None,
        hopping_t: float = 1.0,
        onsite_u: float = 4.0,
        chemical_potential: float = 0.0,
        periodic: bool = False,
        fock_space: Optional[FermionicFockSpace] = None
    ) -> "ManyBodyHamiltonian":
        """
        Spin-1/2 1D Fermi-Hubbard model on `num_sites` spatial sites (2 * num_sites
        spin-orbital modes ordered as [site 0 up, site 0 down, site 1 up, site 1 down, ...]):
            H = -t sum_{<i,j>, sigma} (c_{i,sigma}^dag c_{j,sigma} + h.c.)
              + U sum_i n_{i,up} n_{i,down} - mu sum_{i, sigma} n_{i,sigma}.
        """
        l_sites = int(num_sites)
        if l_sites < 2:
            raise InvalidPhysicalParameterError("Spinful Hubbard model requires num_sites >= 2.")
        m = 2 * l_sites
        from schrodinger.fock.modes import ModeSpec
        modes = [
            ModeSpec(mode_id=f"s{site}_{'up' if spin == 0 else 'dn'}", spin_label="up" if spin == 0 else "down")
            for site in range(l_sites)
            for spin in (0, 1)
        ]
        space = fock_space if fock_space is not None else FermionicFockSpace(
            num_modes=m,
            num_particles=num_particles,
            modes=modes
        )
        h1 = np.zeros((m, m), dtype=np.complex128)
        for idx in range(m):
            h1[idx, idx] = -float(chemical_potential)
        bonds = l_sites if (periodic and l_sites > 2) else (l_sites - 1)
        for i in range(bonds):
            j = (i + 1) % l_sites
            for spin in (0, 1):
                p, q = 2 * i + spin, 2 * j + spin
                h1[p, q] -= hopping_t
                h1[q, p] -= hopping_t

        pairs = {(2 * i, 2 * i + 1): float(onsite_u) for i in range(l_sites)} if abs(onsite_u) > 1e-15 else {}
        v2 = TwoBodyInteractionElements.density_density(m, pairs, label=f"Hubbard_U({onsite_u})") if pairs else None
        return cls(
            fock_space=space,
            one_body=OneBodyMatrixElements(h1, label="Hubbard_t"),
            two_body=v2,
            name=f"SpinfulFermiHubbard1D(L={l_sites},t={hopping_t},U={onsite_u})"
        )

    @classmethod
    def bose_hubbard_1d(
        cls,
        num_sites: int,
        num_particles: Optional[int] = None,
        max_particles: Optional[int] = None,
        hopping_t: float = 1.0,
        onsite_u: float = 2.0,
        nearest_neighbor_v: float = 0.0,
        periodic: bool = False,
        fock_space: Optional[BosonicFockSpace] = None
    ) -> "ManyBodyHamiltonian":
        """1D Bose-Hubbard Hamiltonian on `num_sites` modes."""
        m = int(num_sites)
        space = fock_space if fock_space is not None else BosonicFockSpace(
            num_modes=m, num_particles=num_particles, max_particles=max_particles
        )
        h1 = OneBodyMatrixElements.tight_binding_1d(m, hopping_t=hopping_t, periodic=periodic)
        pairs: Dict[Tuple[int, int], float] = {}
        if abs(nearest_neighbor_v) > 1e-15:
            bonds = m if (periodic and m > 2) else max(0, m - 1)
            for i in range(bonds):
                pairs[(i, (i + 1) % m)] = float(nearest_neighbor_v)
        onsite = [float(onsite_u)] * m if abs(onsite_u) > 1e-15 else None
        v2 = TwoBodyInteractionElements.density_density(m, pairs, onsite_u=onsite, label="BoseHubbard_UV") if (pairs or onsite) else None
        return cls(
            fock_space=space,
            one_body=h1,
            two_body=v2,
            name=f"BoseHubbard1D(M={m},t={hopping_t},U={onsite_u},V={nearest_neighbor_v})"
        )
