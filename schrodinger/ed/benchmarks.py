"""
Runnable Performance Benchmark Suite for Exact Diagonalization (Milestone 40).

Measures real wall-clock execution time (`time.perf_counter`), peak traced memory
(`tracemalloc`), matrix dimensions, nnz counts, and eigenvalue residuals across:
  1. Sparse Hamiltonian assembly & Fock basis generation
  2. Dense vs. Sparse vs. Matrix-Free exact diagonalization
  3. Symmetry-sector decomposition vs. full-space diagonalization
  4. Overlap-tracked parameter sweeps.

No benchmark figures are fabricated; run locally on target hardware.
"""

from dataclasses import dataclass
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Sequence, Tuple
import numpy as np

from .hamiltonian import ManyBodyHamiltonian
from .solver import EDSolverStrategy, ExactDiagonalizationSolver
from .sweeps import ParameterSweepEngine, ParameterizedHamiltonian
from .symmetry import SymmetryOperator, SymmetrySectorDecomposer


@dataclass(frozen=True)
class EDBenchmarkRecord:
    category: str
    method: str
    hilbert_dim: int
    nnz: int
    elapsed_ms: float
    peak_memory_kib: float
    max_residual: float
    extra: Dict[str, Any]


def _measure(fn: Callable[[], Any]) -> Tuple[Any, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, dt_ms, peak_b / 1024.0


class EDBenchmarkSuite:
    """Executable local benchmarks for Milestone 40 exact diagonalization."""

    @staticmethod
    def benchmark_solver_strategies(num_sites: int = 4, num_particles: int = 4, k: int = 4) -> List[EDBenchmarkRecord]:
        """Compares dense, sparse, and matrix-free ED on a 4-site spinful Fermi-Hubbard model (dim=70)."""
        ham = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=num_sites, num_particles=num_particles, hopping_t=1.0, onsite_u=4.0)
        sp_mat, t_asm, mem_asm = _measure(lambda: ham.to_sparse("csr"))
        records: List[EDBenchmarkRecord] = [
            EDBenchmarkRecord("assembly", "sparse_csr_assembly", ham.dim, int(sp_mat.nnz), t_asm, mem_asm, 0.0, {})
        ]

        ref_e = None
        for strat in (EDSolverStrategy.DENSE, EDSolverStrategy.SPARSE, EDSolverStrategy.MATRIX_FREE):
            ed, dt, mem = _measure(lambda s=strat: ExactDiagonalizationSolver.solve(ham, num_eigenstates=k, strategy=s))
            if ref_e is None:
                ref_e = ed.energies
            diff = float(np.max(np.abs(ed.energies - ref_e)))
            records.append(EDBenchmarkRecord(
                "diagonalization", strat.value, ham.dim, int(sp_mat.nnz), dt, mem, ed.max_residual,
                {"max_diff_vs_dense": diff, "orth_err": ed.orthogonality_error}
            ))
        return records

    @staticmethod
    def benchmark_symmetry_sectors(num_sites: int = 4, num_particles: int = 4) -> List[EDBenchmarkRecord]:
        ham = ManyBodyHamiltonian.spinful_fermi_hubbard_1d(num_sites=num_sites, num_particles=num_particles, hopping_t=1.0, onsite_u=4.0)
        sz = SymmetryOperator.total_sz(ham.fock_space)
        ed_full, t_full, m_full = _measure(lambda: ExactDiagonalizationSolver.solve(ham, num_eigenstates=None, strategy=EDSolverStrategy.DENSE))
        (_, sec_map), t_sec, m_sec = _measure(lambda: SymmetrySectorDecomposer.solve_by_sectors(ham, sz))
        max_sec_res = max(r.max_residual for r in sec_map.values())
        return [
            EDBenchmarkRecord("symmetry", "full_dense_all_sectors", ham.dim, ham.build_stats().nnz, t_full, m_full, ed_full.max_residual, {"num_sectors": 1}),
            EDBenchmarkRecord("symmetry", "sz_sector_decomposed", ham.dim, ham.build_stats().nnz, t_sec, m_sec, max_sec_res, {"num_sectors": len(sec_map)})
        ]

    @staticmethod
    def benchmark_parameter_sweep(num_points: int = 11) -> List[EDBenchmarkRecord]:
        h0 = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=4, num_particles=3, hopping_t=1.0, onsite_u=0.0)
        hv = ManyBodyHamiltonian.bose_hubbard_1d(num_sites=4, num_particles=3, hopping_t=0.0, onsite_u=1.0)
        pham = ParameterizedHamiltonian(h0, hv, parameter_name="U")
        lams = np.linspace(0.0, 6.0, int(num_points))
        sw, dt, mem = _measure(lambda: ParameterSweepEngine.sweep(pham, lams, num_states=4))
        return [
            EDBenchmarkRecord(
                "sweep", "bose_hubbard_U_sweep", h0.dim, h0.build_stats().nnz, dt, mem, 0.0,
                {"num_points": int(num_points), "min_track_overlap": sw.tracking_min_overlap}
            )
        ]

    @classmethod
    def run_all(cls) -> List[EDBenchmarkRecord]:
        return (
            cls.benchmark_solver_strategies()
            + cls.benchmark_symmetry_sectors()
            + cls.benchmark_parameter_sweep()
        )
