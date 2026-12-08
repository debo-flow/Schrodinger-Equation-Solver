"""
Runnable Performance Benchmark Suite for Bosonic & Fermionic State Representations (Milestone 39).

Measures actual execution time (`time.perf_counter`), peak traced memory
(`tracemalloc`), basis dimensions, and numerical agreement across:
  1. Bosonic & fermionic basis generation
  2. Dense vs. Sparse vs. Bitstring state storage & inner products
  3. Creation/annihilation operator application
  4. Representation conversions, sector projection, and JSON serialization.

No performance claims or timings are fabricated; run locally to measure on target hardware.
"""

from dataclasses import dataclass
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Sequence, Tuple
import numpy as np

from .operators import FockOperatorEngine
from .serialization import FockStateSerializer
from .space import BosonicFockSpace, FermionicFockSpace
from .state import ManyBodyState, StorageBackend


@dataclass(frozen=True)
class FockBenchmarkRecord:
    category: str
    method: str
    num_modes: int
    num_particles: int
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


class FockBenchmarkSuite:
    """Executable benchmarks for Milestone 39 Fock spaces and state backends."""

    @staticmethod
    def benchmark_basis_generation(
        configs: Sequence[Tuple[int, int]] = ((8, 3), (10, 4), (12, 4))
    ) -> List[FockBenchmarkRecord]:
        records: List[FockBenchmarkRecord] = []
        for m, n in configs:
            fb, t_b, mem_b = _measure(lambda: BosonicFockSpace(m, num_particles=n).basis_occupations())
            ff, t_f, mem_f = _measure(lambda: FermionicFockSpace(m, num_particles=n).basis_occupations())
            records.append(FockBenchmarkRecord("basis_gen", "bosonic_basis", m, n, len(fb), t_b, mem_b, 0.0, {}))
            records.append(FockBenchmarkRecord("basis_gen", "fermionic_basis", m, n, len(ff), t_f, mem_f, 0.0, {}))
        return records

    @staticmethod
    def benchmark_backends_and_ops(num_modes: int = 10) -> List[FockBenchmarkRecord]:
        space = FermionicFockSpace(num_modes=num_modes)  # Full 2^10 = 1024 Fock space
        occs = list(space.iter_sector_occupations(4))[:16]
        amps = {occ: complex(np.cos(i + 1), np.sin(i + 1)) for i, occ in enumerate(occs)}

        st_dense = ManyBodyState.from_amplitudes(space, amps, backend=StorageBackend.DENSE, normalize=True)
        st_sparse = ManyBodyState.from_amplitudes(space, amps, backend=StorageBackend.SPARSE, normalize=True)
        st_bits = ManyBodyState.from_amplitudes(space, amps, backend=StorageBackend.BITSTRING, normalize=True)

        records: List[FockBenchmarkRecord] = []
        ref_ip = st_dense.inner_product(st_dense)
        ref_cr = FockOperatorEngine.create(st_dense, 0)

        for label, st in (("dense", st_dense), ("sparse", st_sparse), ("bitstring", st_bits)):
            ip, t_ip, m_ip = _measure(lambda: st.inner_product(st))
            cr, t_cr, m_cr = _measure(lambda: FockOperatorEngine.create(st, 0))
            proj, t_pr, m_pr = _measure(lambda: st.project_sector(4))
            js, t_js, m_js = _measure(lambda: FockStateSerializer.from_json(FockStateSerializer.to_json(st)))

            records.append(FockBenchmarkRecord(
                "inner_product", label, num_modes, 4, space.total_dim, t_ip, m_ip, float(abs(ip - ref_ip)), {"nnz": st.nnz}
            ))
            records.append(FockBenchmarkRecord(
                "creation_op", label, num_modes, 4, space.total_dim, t_cr, m_cr, (cr.to_backend(StorageBackend.DENSE) - ref_cr).norm, {}
            ))
            records.append(FockBenchmarkRecord(
                "sector_projection", label, num_modes, 4, space.total_dim, t_pr, m_pr, abs(proj.norm - st.norm), {}
            ))
            records.append(FockBenchmarkRecord(
                "serialization_roundtrip", label, num_modes, 4, space.total_dim, t_js, m_js, (js - st).norm, {}
            ))
        return records

    @classmethod
    def run_all(cls) -> List[FockBenchmarkRecord]:
        return cls.benchmark_basis_generation() + cls.benchmark_backends_and_ops()
