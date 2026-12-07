"""
Runnable Performance Benchmark Suite for Identical Particles & Quantum Statistics (Milestone 38).

Measures real wall-clock execution time (`time.perf_counter`), peak allocated
memory (`tracemalloc`), basis dimensions, and numerical errors across:
  1. Explicit permutation symmetrization vs. occupation-number basis construction
  2. Slater determinant evaluation & overlap
  3. Ryser permanent scaling
  4. Sparse Fock-space operator application & symmetry-adapted Hubbard Hamiltonian build.

No benchmark figures are hardcoded or fabricated; run locally on target hardware.
"""

from dataclasses import dataclass
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Sequence, Tuple
import numpy as np

from schrodinger.hilbert.space import HilbertSpace
from .determinant_permanent import BosonicPermanent, SlaterDeterminant, ryser_permanent
from .hamiltonians import FockSpaceHamiltonian
from .occupation import OccupationBasis
from .particles import ParticleStatistics
from .symmetrization import SymmetrizationEngine


@dataclass(frozen=True)
class StatisticsBenchmarkRecord:
    category: str
    method: str
    num_particles: int
    num_modes: int
    basis_dim: int
    elapsed_ms: float
    peak_memory_kib: float
    numerical_error: float
    extra: Dict[str, Any]


def _measure(fn: Callable[[], Any]) -> Tuple[Any, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, dt_ms, peak_b / 1024.0


class StatisticsBenchmarkSuite:
    """Executable comparative benchmarks for Milestone 38."""

    @staticmethod
    def benchmark_symmetrization_vs_fock(
        configs: Sequence[Tuple[int, int]] = ((2, 6), (3, 6), (4, 6))
    ) -> List[StatisticsBenchmarkRecord]:
        """Compares explicit first-quantized antisymmetrization vs. Slater determinant & Fock basis."""
        records: List[StatisticsBenchmarkRecord] = []
        for n, m in configs:
            eye = np.eye(m, dtype=np.complex128)
            orbs = [eye[k] for k in range(n)]
            hs = HilbertSpace.from_dims([m] * n)

            # Explicit permutation antisymmetrization
            sym_res, t_sym, m_sym = _measure(
                lambda: SymmetrizationEngine.antisymmetrize_orbitals(orbs, hs)
            )
            # Compact Slater determinant
            sd, t_sd, m_sd = _measure(lambda: SlaterDeterminant(orbs))
            # Occupation-number Fock basis
            fb, t_fb, m_fb = _measure(lambda: OccupationBasis(m, n, ParticleStatistics.FERMIONIC))

            records.append(StatisticsBenchmarkRecord(
                "symmetrization", "explicit_antisymmetrization", n, m, hs.total_dim, t_sym, m_sym,
                sym_res.exchange_residual, {}
            ))
            records.append(StatisticsBenchmarkRecord(
                "symmetrization", "slater_determinant_compact", n, m, n * m, t_sd, m_sd,
                sd.orthogonality_error, {}
            ))
            records.append(StatisticsBenchmarkRecord(
                "occupation_basis", "fermionic_fock_basis", n, m, fb.dim, t_fb, m_fb, 0.0,
                {"compression_vs_tensor": hs.total_dim / max(1, fb.dim)}
            ))
        return records

    @staticmethod
    def benchmark_ryser_permanent(dims: Sequence[int] = (4, 6, 8, 10)) -> List[StatisticsBenchmarkRecord]:
        rng = np.random.default_rng(38)
        records: List[StatisticsBenchmarkRecord] = []
        for n in dims:
            mat = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            val, t_ms, mem_k = _measure(lambda: ryser_permanent(mat))
            records.append(StatisticsBenchmarkRecord(
                "permanent", "ryser_gray_code", n, n, n, t_ms, mem_k, 0.0, {"abs_perm": float(abs(val))}
            ))
        return records

    @staticmethod
    def benchmark_fock_hamiltonian(
        configs: Sequence[Tuple[int, int]] = ((4, 6), (4, 8), (5, 10))
    ) -> List[StatisticsBenchmarkRecord]:
        records: List[StatisticsBenchmarkRecord] = []
        for n, m in configs:
            for stats in (ParticleStatistics.FERMIONIC, ParticleStatistics.BOSONIC):
                if stats == ParticleStatistics.BOSONIC and n + m > 12:
                    continue
                ham, t_build, m_build = _measure(
                    lambda: FockSpaceHamiltonian.hubbard_1d(m, n, stats, hopping_t=1.0, onsite_u=2.0)
                )
                psi = np.ones(ham.dim, dtype=np.complex128) / np.sqrt(ham.dim)
                _, t_app, m_app = _measure(lambda: ham.sparse_matrix @ psi)
                records.append(StatisticsBenchmarkRecord(
                    "fock_hamiltonian",
                    f"hubbard_sparse_{stats.value}",
                    n, m, ham.dim, t_build + t_app, max(m_build, m_app), ham.hermiticity_error,
                    {"nnz": int(ham.sparse_matrix.nnz), "apply_only_ms": t_app}
                ))
        return records

    @classmethod
    def run_all(cls) -> List[StatisticsBenchmarkRecord]:
        return (
            cls.benchmark_symmetrization_vs_fock()
            + cls.benchmark_ryser_permanent()
            + cls.benchmark_fock_hamiltonian()
        )
