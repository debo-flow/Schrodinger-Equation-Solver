"""
State Representation Transformation Engine (Milestone 39).

Supports lossless and explicitly audited conversions across representations:
  - Sparse <-> Dense <-> Fermionic Bitstring `ManyBodyState`
  - Fock space embedding / projection (fixed-N <-> multi-sector, reporting any
    truncated weight explicitly—never claiming exactness if amplitude is dropped)
  - Fixed-N `ManyBodyState` <-> First-Quantized symmetric/antisymmetric tensor
    (H_1^{(x)N}) for small systems (memory-guarded)
  - `SlaterDeterminant` (Milestone 38) -> Fermionic `ManyBodyState`
  - `BosonicPermanent` (Milestone 38) -> Bosonic `ManyBodyState`
  - Mode permutation on `ManyBodyState` with exact bosonic/fermionic parity signs.
"""

from dataclasses import dataclass
import itertools
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from schrodinger.exceptions import InvalidPhysicalParameterError, NormalizationError
from schrodinger.hilbert.space import HilbertSpace
from schrodinger.statistics.determinant_permanent import BosonicPermanent, SlaterDeterminant
from schrodinger.statistics.occupation import FockState
from schrodinger.statistics.particles import ParticleStatistics
from schrodinger.statistics.permutation import PermutationEngine
from .modes import permute_occupation
from .space import BosonicFockSpace, FermionicFockSpace, FockSpace
from .state import ManyBodyState, StorageBackend


@dataclass(frozen=True)
class TransformationReport:
    """Audits norm preservation, truncation loss, and symmetry consistency of a state transformation."""
    source_representation: str
    target_representation: str
    is_exact: bool
    norm_before: float
    norm_after: float
    truncated_weight: float      # 1 - ||after||^2 / ||before||^2 when projecting/truncating
    symmetry_residual: float
    note: str


class StateTransformationEngine:
    """Validated conversions between Fock, vector, bitstring, Slater/permanent, and first-quantized states."""

    @staticmethod
    def convert_backend(
        state: ManyBodyState,
        target_backend: StorageBackend
    ) -> Tuple[ManyBodyState, TransformationReport]:
        converted = state.to_backend(target_backend)
        rep = TransformationReport(
            source_representation=f"ManyBodyState({state.backend.value})",
            target_representation=f"ManyBodyState({converted.backend.value})",
            is_exact=True,
            norm_before=state.norm,
            norm_after=converted.norm,
            truncated_weight=0.0,
            symmetry_residual=0.0,
            note="Exact lossless backend conversion."
        )
        return converted, rep

    @staticmethod
    def convert_fock_space(
        state: ManyBodyState,
        target_space: FockSpace,
        allow_truncation: bool = False,
        renormalize: bool = False
    ) -> Tuple[ManyBodyState, TransformationReport]:
        """
        Embeds or projects `state` into `target_space` (same mode count & statistics).
        If any nonzero basis amplitudes fall outside `target_space` (due to sector
        exclusion or tighter occupancy caps), raises unless `allow_truncation=True`
        and explicitly reports `truncated_weight` and `is_exact=False`.
        """
        if state.num_modes != target_space.num_modes or state.statistics != target_space.statistics:
            raise InvalidPhysicalParameterError("target_space must match num_modes and statistics.")

        kept: Dict[Tuple[int, ...], complex] = {}
        dropped_sq = 0.0
        for occ, amp in state.iter_items():
            n_tot = sum(occ)
            valid_cap = all(occ[k] <= target_space.mode_caps[k] for k in range(target_space.num_modes))
            if valid_cap and (n_tot in target_space.sector_dimensions):
                kept[occ] = amp
            else:
                dropped_sq += abs(amp) ** 2

        if dropped_sq > 1e-14 and not allow_truncation:
            raise InvalidPhysicalParameterError(
                f"Cannot embed state losslessly into '{target_space.name}': "
                f"weight {dropped_sq:.3e} lies outside target sectors/caps. Pass allow_truncation=True to project."
            )

        out = ManyBodyState(
            target_space,
            backend=StorageBackend.SPARSE,
            sparse_amplitudes=kept,
            normalize=renormalize and (len(kept) > 0),
            allow_zero=True,
            label=state.label
        )
        if state.backend != StorageBackend.SPARSE:
            if state.backend == StorageBackend.BITSTRING and target_space.is_fermionic:
                out = out.to_backend(StorageBackend.BITSTRING)
            elif state.backend == StorageBackend.DENSE and target_space.estimate_memory().dense_allowed:
                out = out.to_backend(StorageBackend.DENSE)

        nrm_before = state.norm
        rel_loss = dropped_sq / max(nrm_before ** 2, 1e-30)
        rep = TransformationReport(
            source_representation=state.fock_space.name,
            target_representation=target_space.name,
            is_exact=(dropped_sq <= 1e-14),
            norm_before=nrm_before,
            norm_after=out.norm,
            truncated_weight=float(rel_loss),
            symmetry_residual=0.0,
            note="Exact lossless Fock space embedding." if dropped_sq <= 1e-14 else f"Projected with relative truncated weight {rel_loss:.3e}."
        )
        return out, rep

    @staticmethod
    def permute_modes(
        state: ManyBodyState,
        mode_permutation: Sequence[int]
    ) -> ManyBodyState:
        """Applies a mode permutation (old mode k -> new mode perm[k]) with exact fermionic exchange signs."""
        space = state.fock_space
        perm = tuple(int(p) for p in mode_permutation)
        if len(perm) != space.num_modes or sorted(perm) != list(range(space.num_modes)):
            raise InvalidPhysicalParameterError(f"Invalid mode permutation {mode_permutation}.")

        # Build permuted ModeSpecs and caps
        inv_perm = [0] * space.num_modes
        for old_k, new_k in enumerate(perm):
            inv_perm[new_k] = old_k
        new_modes = [space.modes[inv_perm[new_k]] for new_k in range(space.num_modes)]
        cls_sp = BosonicFockSpace if space.is_bosonic else FermionicFockSpace
        new_space = cls_sp(
            num_modes=space.num_modes,
            particle_sectors=space.particle_sectors,
            max_occ_per_mode=space.max_occ_per_mode,
            modes=new_modes,
            allowed_modes=[new_k for new_k in range(space.num_modes) if space.mode_caps[inv_perm[new_k]] > 0],
            policy=space.policy
        )
        new_amps: Dict[Tuple[int, ...], complex] = {}
        for occ, amp in state.iter_items():
            sgn, new_occ = permute_occupation(occ, perm, space.statistics)
            new_amps[new_occ] = sgn * amp

        out = ManyBodyState(new_space, backend=StorageBackend.SPARSE, sparse_amplitudes=new_amps, normalize=False, allow_zero=True, label=f"Perm({state.label})")
        if state.backend == StorageBackend.BITSTRING and new_space.is_fermionic:
            return out.to_backend(StorageBackend.BITSTRING)
        if state.backend == StorageBackend.DENSE and new_space.estimate_memory().dense_allowed:
            return out.to_backend(StorageBackend.DENSE)
        return out

    @staticmethod
    def fock_to_first_quantized(
        state: ManyBodyState,
        target_hilbert_space: Optional[HilbertSpace] = None
    ) -> Tuple[np.ndarray, HilbertSpace, TransformationReport]:
        """
        Converts a fixed-N `ManyBodyState` into its exact first-quantized symmetric
        (bosonic) or antisymmetric (fermionic) state vector in H_1^{(x)N} (memory-guarded).
        """
        dist = state.particle_number_distribution()
        if not dist.is_definite_particle_number or dist.definite_n is None:
            raise InvalidPhysicalParameterError(
                "First-quantized tensor representation H_1^{(x)N} requires a state with definite particle number N."
            )
        n = dist.definite_n
        m = state.num_modes
        if n == 0:
            hs0 = HilbertSpace.atomic(1, name="Vacuum")
            amp0 = state.amplitude(tuple(0 for _ in range(m)))
            vec0 = np.array([amp0], dtype=np.complex128)
            return vec0, hs0, TransformationReport("ManyBodyState", "FirstQuantized(N=0)", True, state.norm, float(abs(amp0)), 0.0, 0.0, "Vacuum state.")

        hs = target_hilbert_space if target_hilbert_space is not None else HilbertSpace.from_dims([m] * n, names=[f"p{i}" for i in range(n)], policy=state.fock_space.policy)
        hs.check_state_memory("fock_to_first_quantized()")
        if hs.num_subsystems != n or any(dim != m for dim in hs.dims):
            raise InvalidPhysicalParameterError(f"target_hilbert_space dims {hs.dims} incompatible with (M={m}, N={n}).")

        acc = np.zeros(hs.total_dim, dtype=np.complex128)
        for occ, amp in state.iter_items():
            fk = FockState(occ, state.statistics)
            acc += amp * fk.to_first_quantized_tensor(hs)

        sym_rep = PermutationEngine.validate_exchange_symmetry(acc, hs, expected=state.statistics)
        sym_res = sym_rep.fermionic_max_residual if state.fock_space.is_fermionic else sym_rep.bosonic_max_residual
        rep = TransformationReport(
            source_representation=state.fock_space.name,
            target_representation=f"FirstQuantized(M={m}, N={n})",
            is_exact=True,
            norm_before=state.norm,
            norm_after=float(np.linalg.norm(acc)),
            truncated_weight=0.0,
            symmetry_residual=sym_res,
            note="Exact fixed-N Fock -> first-quantized tensor expansion."
        )
        return acc, hs, rep

    @staticmethod
    def first_quantized_to_fock(
        tensor_state: np.ndarray,
        hilbert_space: HilbertSpace,
        statistics: ParticleStatistics,
        tol: float = 1e-8,
        backend: StorageBackend = StorageBackend.SPARSE
    ) -> Tuple[ManyBodyState, TransformationReport]:
        """
        Converts a symmetric (bosonic) or antisymmetric (fermionic) first-quantized
        state vector in H_1^{(x)N} into an exact fixed-N `ManyBodyState`.
        Rejects states that violate the requested exchange symmetry (no silent projection).
        """
        n = hilbert_space.num_subsystems
        m = hilbert_space.dims[0]
        if any(d != m for d in hilbert_space.dims):
            raise InvalidPhysicalParameterError("All particle subsystems must share equal single-particle dimension M.")
        psi = hilbert_space.validate_state_vector(tensor_state, label="tensor_state")
        sym_rep = PermutationEngine.validate_exchange_symmetry(psi, hilbert_space, expected=statistics, tol=tol)
        if not sym_rep.is_valid_for_expected:
            raise InvalidPhysicalParameterError(
                f"Input first-quantized state violates {statistics.value} exchange symmetry "
                f"(bos_res={sym_rep.bosonic_max_residual:.3e}, ferm_res={sym_rep.fermionic_max_residual:.3e})."
            )

        cls_sp = BosonicFockSpace if statistics.is_symmetric else FermionicFockSpace
        f_space = cls_sp(num_modes=m, num_particles=n, policy=hilbert_space.policy)
        psi_t = psi.reshape(hilbert_space.dims)

        amps: Dict[Tuple[int, ...], complex] = {}
        if statistics.is_antisymmetric:
            sqrt_nfact = math.sqrt(float(math.factorial(n)))
            for comb in itertools.combinations(range(m), n):
                val = complex(psi_t[comb]) * sqrt_nfact
                if abs(val) > 1e-15:
                    occ = [0] * m
                    for mode in comb:
                        occ[mode] = 1
                    amps[tuple(occ)] = val
        else:
            n_fact = math.factorial(n)
            for comb in itertools.combinations_with_replacement(range(m), n):
                occ = [0] * m
                for mode in comb:
                    occ[mode] += 1
                num_distinct = n_fact
                for c_k in occ:
                    num_distinct //= math.factorial(c_k)
                val = complex(psi_t[comb]) * math.sqrt(float(num_distinct))
                if abs(val) > 1e-15:
                    amps[tuple(occ)] = val

        mb = ManyBodyState(f_space, backend=StorageBackend.SPARSE, sparse_amplitudes=amps, normalize=False, allow_zero=True)
        if backend != StorageBackend.SPARSE:
            mb = mb.to_backend(backend)
        sym_res = sym_rep.fermionic_max_residual if statistics.is_antisymmetric else sym_rep.bosonic_max_residual
        rep = TransformationReport(
            source_representation=f"FirstQuantized(M={m}, N={n})",
            target_representation=f_space.name,
            is_exact=True,
            norm_before=float(np.linalg.norm(psi)),
            norm_after=mb.norm,
            truncated_weight=0.0,
            symmetry_residual=sym_res,
            note="Exact first-quantized -> occupation-number conversion."
        )
        return mb, rep

    @staticmethod
    def slater_determinant_to_many_body(
        slater: SlaterDeterminant,
        target_space: Optional[FermionicFockSpace] = None,
        backend: StorageBackend = StorageBackend.BITSTRING
    ) -> Tuple[ManyBodyState, TransformationReport]:
        """
        Expands a Milestone 38 `SlaterDeterminant` directly into occupation-number
        `ManyBodyState` in O(C(M, N) * N^3) without ever constructing the M^N tensor space!
        Exact amplitude on sorted mode combination `comb`:
            c_comb = sqrt(N!) * slater.amplitude_at(comb) = det[phi_a(comb_b)] / sqrt(det(G)).
        """
        n = slater.num_particles
        m = slater.single_particle_dim
        f_space = target_space if target_space is not None else FermionicFockSpace(num_modes=m, num_particles=n)
        if f_space.num_modes != m or n not in f_space.sector_dimensions:
            raise InvalidPhysicalParameterError("target_space incompatible with SlaterDeterminant (M, N).")

        sqrt_nfact = math.sqrt(float(math.factorial(n)))
        amps: Dict[Tuple[int, ...], complex] = {}
        for occ in f_space.iter_sector_occupations(n):
            comb = tuple(k for k, v in enumerate(occ) if v == 1)
            c_val = sqrt_nfact * slater.amplitude_at(comb)
            if abs(c_val) > 1e-15:
                amps[occ] = c_val

        mb = ManyBodyState(f_space, backend=StorageBackend.SPARSE, sparse_amplitudes=amps, normalize=False, allow_zero=False, label="|Slater>")
        if backend != StorageBackend.SPARSE:
            mb = mb.to_backend(backend)
        rep = TransformationReport(
            source_representation=f"SlaterDeterminant(N={n}, M={m})",
            target_representation=f_space.name,
            is_exact=True,
            norm_before=1.0,
            norm_after=mb.norm,
            truncated_weight=0.0,
            symmetry_residual=0.0,
            note="Direct determinant expansion into fermionic occupation basis (bypassed M^N tensor)."
        )
        return mb, rep

    @staticmethod
    def bosonic_permanent_to_many_body(
        permanent_state: BosonicPermanent,
        target_space: Optional[BosonicFockSpace] = None,
        backend: StorageBackend = StorageBackend.SPARSE
    ) -> Tuple[ManyBodyState, TransformationReport]:
        """
        Expands a Milestone 38 `BosonicPermanent` directly into bosonic occupation-number
        `ManyBodyState`:
            c_occ = sqrt(N! / prod(n_k!)) * permanent_state.amplitude_at(sorted_modes).
        """
        n = permanent_state.num_particles
        m = permanent_state.single_particle_dim
        f_space = target_space if target_space is not None else BosonicFockSpace(num_modes=m, num_particles=n)
        if f_space.num_modes != m or n not in f_space.sector_dimensions:
            raise InvalidPhysicalParameterError("target_space incompatible with BosonicPermanent (M, N).")

        n_fact = math.factorial(n)
        amps: Dict[Tuple[int, ...], complex] = {}
        for occ in f_space.iter_sector_occupations(n):
            modes: list = []
            num_distinct = n_fact
            for k, count in enumerate(occ):
                modes.extend([k] * count)
                num_distinct //= math.factorial(count)
            c_val = math.sqrt(float(num_distinct)) * permanent_state.amplitude_at(modes)
            if abs(c_val) > 1e-15:
                amps[occ] = c_val

        mb = ManyBodyState(f_space, backend=StorageBackend.SPARSE, sparse_amplitudes=amps, normalize=False, allow_zero=False, label="|Permanent>")
        if backend != StorageBackend.SPARSE:
            mb = mb.to_backend(backend)
        rep = TransformationReport(
            source_representation=f"BosonicPermanent(N={n}, M={m})",
            target_representation=f_space.name,
            is_exact=True,
            norm_before=1.0,
            norm_after=mb.norm,
            truncated_weight=0.0,
            symmetry_residual=0.0,
            note="Direct Ryser permanent expansion into bosonic occupation basis."
        )
        return mb, rep
