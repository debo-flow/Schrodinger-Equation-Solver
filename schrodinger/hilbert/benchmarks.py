"""
Runnable Performance Benchmark Suite for the Tensor Product & Hilbert Space Engine (Milestone 37).

Measures real wall-clock execution time (`time.perf_counter`), peak allocated
memory (`tracemalloc`), and numerical agreement across:
  1. Dense vs. Sparse Kronecker operator construction
  2. Explicit Dense vs. Sparse vs. Matrix-Free operator application
  3. Direct Density Matrix vs. Pure Tensor-Contraction Partial Trace
  4. Standard State Vector vs. Tensor-Train (MPS) representation & compression.

No benchmark figures are ever hardcoded or fabricated; run this suite locally to
obtain hardware-specific measurements.
"""

from dataclasses import dataclass
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Sequence, Tuple
import numpy as np

from .matrix_free import LocalTensorTerm, MatrixFreeOperator
from .memory import MemoryPolicy
from .products import TensorProductEngine
from .reduction import SubsystemReductionEngine
from .space import HilbertSpace
from .tensor_networks import TensorTrain


@dataclass(frozen=True)
class BenchmarkRecord:
    """Measured runtime, peak memory, and numerical accuracy of a single benchmark case."""
    category: str
    method: str
    num_subsystems: int
    total_dim: int
    elapsed_ms: float
    peak_memory_kib: float
    numerical_error: float
    extra: Dict[str, Any]


def _measure(fn: Callable[[], Any]) -> Tuple[Any, float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, dt_ms, peak_bytes / 1024.0


class TensorHilbertBenchmarkSuite:
    """Executable comparative benchmarks across subsystem counts."""

    @staticmethod
    def benchmark_kronecker_and_application(
        qubit_counts: Sequence[int] = (4, 6, 8, 10)
    ) -> List[BenchmarkRecord]:
        """Compares dense kron, sparse kron, and matrix-free application for sigma_z (x) I ... (x) sigma_x."""
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        eye2 = np.eye(2, dtype=np.complex128)
        rng = np.random.default_rng(7)
        records: List[BenchmarkRecord] = []

        for n_q in qubit_counts:
            space = HilbertSpace.from_dims([2] * n_q, names=[f"q{i}" for i in range(n_q)])
            d = space.total_dim
            psi = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            psi /= np.linalg.norm(psi)

            factors_list = [sz] + [eye2] * (n_q - 2) + [sx]

            # Matrix-free reference (always feasible)
            mf_op = MatrixFreeOperator.from_product(space, [(0, sz), (n_q - 1, sx)], name="Sz_Sx")
            y_mf, t_mf, m_mf = _measure(lambda: mf_op.apply(psi))

            # Sparse CSR Kronecker
            sp_op, t_sp_build, m_sp_build = _measure(lambda: TensorProductEngine.sparse_matrix_kron(*factors_list))
            y_sp, t_sp_app, m_sp_app = _measure(lambda: sp_op @ psi)
            err_sp = float(np.linalg.norm(y_sp - y_mf))

            records.append(BenchmarkRecord(
                category="operator_application",
                method="matrix_free",
                num_subsystems=n_q,
                total_dim=d,
                elapsed_ms=t_mf,
                peak_memory_kib=m_mf,
                numerical_error=0.0,
                extra={"nnz": 0}
            ))
            records.append(BenchmarkRecord(
                category="operator_application",
                method="sparse_csr_kron_build_and_apply",
                num_subsystems=n_q,
                total_dim=d,
                elapsed_ms=t_sp_build + t_sp_app,
                peak_memory_kib=max(m_sp_build, m_sp_app),
                numerical_error=err_sp,
                extra={"nnz": int(sp_op.nnz), "apply_only_ms": t_sp_app}
            ))

            # Dense Kronecker (only when within default dense memory guard)
            if space.estimate_memory().dense_operator_allowed:
                dn_op, t_dn_build, m_dn_build = _measure(lambda: TensorProductEngine.dense_matrix_kron(*factors_list))
                y_dn, t_dn_app, m_dn_app = _measure(lambda: dn_op @ psi)
                err_dn = float(np.linalg.norm(y_dn - y_mf))
                records.append(BenchmarkRecord(
                    category="operator_application",
                    method="dense_kron_build_and_apply",
                    num_subsystems=n_q,
                    total_dim=d,
                    elapsed_ms=t_dn_build + t_dn_app,
                    peak_memory_kib=max(m_dn_build, m_dn_app),
                    numerical_error=err_dn,
                    extra={"apply_only_ms": t_dn_app}
                ))
        return records

    @staticmethod
    def benchmark_partial_trace(qubit_counts: Sequence[int] = (4, 6, 8)) -> List[BenchmarkRecord]:
        """Compares direct D x D density-matrix trace vs. pure tensor-contraction partial trace."""
        rng = np.random.default_rng(13)
        records: List[BenchmarkRecord] = []
        for n_q in qubit_counts:
            space = HilbertSpace.from_dims([2] * n_q)
            d = space.total_dim
            psi = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            psi /= np.linalg.norm(psi)

            res_tensor, t_ten, m_ten = _measure(lambda: SubsystemReductionEngine.reduce_pure_state(psi, space, keep=[0, 1]))
            records.append(BenchmarkRecord(
                category="partial_trace",
                method="pure_tensor_contraction",
                num_subsystems=n_q,
                total_dim=d,
                elapsed_ms=t_ten,
                peak_memory_kib=m_ten,
                numerical_error=0.0,
                extra={"reduced_dim": res_tensor.reduced_space.total_dim}
            ))

            if space.estimate_memory().dense_operator_allowed:
                def _direct():
                    rho = np.outer(psi, np.conj(psi))
                    return SubsystemReductionEngine.reduce_density_matrix(rho, space, keep=[0, 1])
                res_dir, t_dir, m_dir = _measure(_direct)
                err = float(np.linalg.norm(res_dir.density_matrix - res_tensor.density_matrix))
                records.append(BenchmarkRecord(
                    category="partial_trace",
                    method="direct_full_density_matrix",
                    num_subsystems=n_q,
                    total_dim=d,
                    elapsed_ms=t_dir,
                    peak_memory_kib=m_dir,
                    numerical_error=err,
                    extra={"reduced_dim": res_dir.reduced_space.total_dim}
                ))
        return records

    @staticmethod
    def benchmark_tensor_train_ghz(qubit_counts: Sequence[int] = (6, 8, 10, 12)) -> List[BenchmarkRecord]:
        """Benchmarks standard state vector vs. Tensor-Train (MPS) compression on N-qubit GHZ states (exact bond dim 2)."""
        records: List[BenchmarkRecord] = []
        for n_q in qubit_counts:
            space = HilbertSpace.from_dims([2] * n_q)
            d = space.total_dim
            ghz = np.zeros(d, dtype=np.complex128)
            ghz[0] = ghz[-1] = 1.0 / np.sqrt(2.0)

            (tt, rep), t_tt, m_tt = _measure(lambda: TensorTrain.from_state_vector(ghz, space, tol=1e-12))
            abs_err, rel_err = tt.reconstruction_error(ghz)
            records.append(BenchmarkRecord(
                category="tensor_train",
                method="tt_svd_ghz",
                num_subsystems=n_q,
                total_dim=d,
                elapsed_ms=t_tt,
                peak_memory_kib=m_tt,
                numerical_error=rel_err,
                extra={
                    "max_bond_dim": rep.max_bond_dim_used,
                    "tt_params": rep.tt_parameters,
                    "compression_ratio": rep.compression_ratio
                }
            ))
        return records

    @classmethod
    def run_all(cls) -> List[BenchmarkRecord]:
        return (
            cls.benchmark_kronecker_and_application()
            + cls.benchmark_partial_trace()
            + cls.benchmark_tensor_train_ghz()
        )
