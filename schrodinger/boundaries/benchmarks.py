"""
Scientific Benchmarks 1-5 for Milestone 29 (Advanced Boundaries & Absorbing Engine).

Benchmarks:
  1. Free Gaussian wavepacket approaching a boundary (No Absorber vs CAP vs PML).
  2. Wavepacket scattering from a finite potential barrier vs momentum-averaged analytical R, T.
  3. Wavepacket interacting with a potential step vs momentum-averaged analytical R, T.
  4. CAP width & strength parameter sweep.
  5. Four-way boundary reflection comparison (No Absorber, Polynomial CAP, Smooth CAP, PML).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List
from .types import BoundarySide
from .absorbing import AbsorbingBoundaryEngine, CAPProfileType
from .analysis import (
    BoundaryReflectionAnalyzer,
    CAPParameterAnalyzer,
    OpenBoundaryScatteringEngine
)


@dataclass
class BoundaryBenchmarkRecord:
    """Single method entry within a boundary benchmark."""
    method: str
    artificial_reflection: float
    absorbed_probability: float
    remaining_probability: float
    max_balance_error: float
    is_stable: bool
    elapsed_seconds: float
    extra: Dict[str, Any]


@dataclass
class BoundaryBenchmarkResult:
    """Structured result for one Milestone 29 benchmark."""
    benchmark_id: int
    name: str
    passed: bool
    records: List[BoundaryBenchmarkRecord]
    notes: str


class BoundaryBenchmarkSuite:
    """Reproducible scientific benchmarks comparing absorbing and non-absorbing boundaries."""

    @staticmethod
    def benchmark_1_free_wavepacket_boundary() -> BoundaryBenchmarkResult:
        """Benchmark 1: Free Gaussian wavepacket exiting [-6, 6] with and without CAP."""
        r_none, _ = BoundaryReflectionAnalyzer.measure_reflection(
            "No Absorber (Dirichlet)", -6.0, 6.0, absorber=None, x0=0.0, k0=3.5, sigma0=0.8, dx_target=0.1, dt=6e-3
        )
        cap = AbsorbingBoundaryEngine.create_cap(-6.0, 6.0, absorber_width=4.0, strength=3.0, profile_type=CAPProfileType.POLYNOMIAL, power=2.0)
        r_cap, _ = BoundaryReflectionAnalyzer.measure_reflection(
            "Polynomial CAP", -6.0, 6.0, absorber=cap, x0=0.0, k0=3.5, sigma0=0.8, dx_target=0.1, dt=6e-3
        )
        passed = bool(
            r_cap.free_reference_l2_reflection < 0.05 * r_none.free_reference_l2_reflection
            and r_cap.max_probability_balance_error < 1e-10
            and r_cap.is_numerically_stable
        )
        return BoundaryBenchmarkResult(
            1, "Free Gaussian Wavepacket Approaching a Boundary", passed,
            [
                BoundaryBenchmarkRecord(
                    r.label, r.free_reference_l2_reflection, r.absorbed_probability,
                    r.remaining_probability, r.max_probability_balance_error,
                    r.is_numerically_stable, r.elapsed_seconds, {}
                ) for r in (r_none, r_cap)
            ],
            "Verifies CAP reduces artificial reflection by > 95% vs hard Dirichlet wall while preserving exact CN probability balance."
        )

    @staticmethod
    def benchmark_2_barrier_scattering() -> BoundaryBenchmarkResult:
        """Benchmark 2: Wavepacket scattering from a finite barrier with open CAP boundaries."""
        rep, _ = OpenBoundaryScatteringEngine.run_barrier_scattering(
            barrier_height=5.0, barrier_width=1.0, k0=3.2, sigma0=0.9, dx_target=0.1, dt=6e-3, t_end=5.2
        )
        passed = bool(
            rep.transmission_error is not None and rep.transmission_error < 0.04
            and rep.reflection_error is not None and rep.reflection_error < 0.04
            and rep.max_balance_error < 1e-10
        )
        return BoundaryBenchmarkResult(
            2, "Open-Boundary Finite Barrier Wavepacket Scattering", passed,
            [BoundaryBenchmarkRecord(
                rep.potential_name, rep.remaining_in_physical, rep.total_absorbed,
                1.0 - rep.total_absorbed, rep.max_balance_error, True, rep.elapsed_seconds,
                {
                    "measured_T": rep.measured_transmission, "analytical_T": rep.analytical_transmission_ref,
                    "measured_R": rep.measured_reflection, "analytical_R": rep.analytical_reflection_ref
                }
            )],
            "Compares time-integrated outward flux R and T against momentum-averaged exact rectangular barrier formulas."
        )

    @staticmethod
    def benchmark_3_step_scattering() -> BoundaryBenchmarkResult:
        """Benchmark 3: Wavepacket scattering from a potential step with open CAP boundaries."""
        rep, _ = OpenBoundaryScatteringEngine.run_step_scattering(
            step_height=3.0, k0=3.2, sigma0=0.9, dx_target=0.1, dt=6e-3, t_end=5.2
        )
        passed = bool(
            rep.transmission_error is not None and rep.transmission_error < 0.04
            and rep.reflection_error is not None and rep.reflection_error < 0.04
            and rep.max_balance_error < 1e-10
        )
        return BoundaryBenchmarkResult(
            3, "Open-Boundary Potential Step Wavepacket Scattering", passed,
            [BoundaryBenchmarkRecord(
                rep.potential_name, rep.remaining_in_physical, rep.total_absorbed,
                1.0 - rep.total_absorbed, rep.max_balance_error, True, rep.elapsed_seconds,
                {
                    "measured_T": rep.measured_transmission, "analytical_T": rep.analytical_transmission_ref,
                    "measured_R": rep.measured_reflection, "analytical_R": rep.analytical_reflection_ref
                }
            )],
            "Separates true physical step reflection from artificial domain boundary reflection."
        )

    @staticmethod
    def benchmark_4_cap_parameter_sweep() -> BoundaryBenchmarkResult:
        """Benchmark 4: CAP width & strength sweep demonstrating absorber trade-off."""
        sweep = CAPParameterAnalyzer.sweep(
            widths=(2.0, 4.0),
            strengths=(0.4, 2.5, 10.0),
            profile_types=(CAPProfileType.POLYNOMIAL, CAPProfileType.SMOOTH_RAMP),
            dx_target=0.12, dt=8e-3
        )
        recs = [
            BoundaryBenchmarkRecord(
                f"{p.profile_type}(W={p.absorber_width},eta={p.strength})",
                p.reflection_error, p.absorbed_probability, p.remaining_probability,
                p.max_balance_error, p.is_stable, p.elapsed_seconds,
                {"width": p.absorber_width, "strength": p.strength}
            ) for p in sweep.points
        ]
        passed = bool(sweep.best_point.reflection_error < 0.03 and all(p.is_stable for p in sweep.points))
        return BoundaryBenchmarkResult(
            4, "CAP Width and Strength Parameter Sweep", passed, recs,
            f"Best tested configuration: {sweep.best_point.profile_type} W={sweep.best_point.absorber_width}, eta={sweep.best_point.strength}."
        )

    @staticmethod
    def benchmark_5_four_way_reflection_comparison() -> BoundaryBenchmarkResult:
        """Benchmark 5: No Absorber vs Polynomial CAP vs Smooth CAP vs Schrödinger PML."""
        configs = [
            ("No Absorber (Dirichlet)", None),
            ("Polynomial CAP (p=2)", AbsorbingBoundaryEngine.create_cap(-6.0, 6.0, 4.0, strength=3.0, profile_type=CAPProfileType.POLYNOMIAL, power=2.0)),
            ("Smooth Ramp CAP (C2)", AbsorbingBoundaryEngine.create_cap(-6.0, 6.0, 4.0, strength=4.0, profile_type=CAPProfileType.SMOOTH_RAMP)),
            ("Schrödinger PML (theta=pi/4)", AbsorbingBoundaryEngine.create_pml(-6.0, 6.0, 4.0, sigma_max=3.0))
        ]
        recs: List[BoundaryBenchmarkRecord] = []
        for label, abs_obj in configs:
            rep, _ = BoundaryReflectionAnalyzer.measure_reflection(
                label, -6.0, 6.0, absorber=abs_obj, x0=0.0, k0=3.5, sigma0=0.8, dx_target=0.1, dt=6e-3
            )
            recs.append(BoundaryBenchmarkRecord(
                label, rep.free_reference_l2_reflection, rep.absorbed_probability,
                rep.remaining_probability, rep.max_probability_balance_error,
                rep.is_numerically_stable, rep.elapsed_seconds,
                {"efficiency": rep.absorption_efficiency}
            ))
        base_refl = recs[0].artificial_reflection
        passed = bool(all(r.artificial_reflection < 0.05 * base_refl and r.is_stable for r in recs[1:]))
        return BoundaryBenchmarkResult(
            5, "Boundary Reflection Comparison (None vs Poly CAP vs Smooth CAP vs PML)", passed, recs,
            "All three absorbing layers suppress artificial reflections relative to hard Dirichlet walls without instability."
        )

    @classmethod
    def run_all(cls) -> Dict[str, Any]:
        results = [
            cls.benchmark_1_free_wavepacket_boundary(),
            cls.benchmark_2_barrier_scattering(),
            cls.benchmark_3_step_scattering(),
            cls.benchmark_4_cap_parameter_sweep(),
            cls.benchmark_5_four_way_reflection_comparison()
        ]
        passed = sum(1 for r in results if r.passed)
        return {
            "total": len(results),
            "passed": passed,
            "all_passed": (passed == len(results)),
            "benchmarks": [asdict(r) for r in results]
        }
