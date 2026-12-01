"""High-level `BoundaryConditionEngine` facade for Milestone 29."""

from typing import Any, Dict, Optional, Tuple
from .types import BoundaryConditionManager, BoundaryValidationEngine, MixedBoundary, OpenQuantumDomain
from .absorbing import AbsorbingBoundaryEngine, AbsorberLike, CAPProfileType, BoundarySide
from .solvers import FDMBoundaryIntegrator, FEMBoundaryIntegrator, SpectralBoundaryValidator
from .dynamics import OpenBoundaryTDSEConfig, OpenBoundaryTDSEResult, OpenBoundaryTDSESolver
from .analysis import (
    BoundaryReflectionAnalyzer,
    CAPParameterAnalyzer,
    OpenBoundaryScatteringEngine
)
from .benchmarks import BoundaryBenchmarkSuite


class BoundaryConditionEngine:
    """Unified public facade for boundary specifications, CAP/PML, open TDSE, and benchmarks."""

    manager = BoundaryConditionManager
    validator = BoundaryValidationEngine
    absorbing = AbsorbingBoundaryEngine
    fem = FEMBoundaryIntegrator
    fdm = FDMBoundaryIntegrator
    spectral = SpectralBoundaryValidator
    reflection = BoundaryReflectionAnalyzer
    cap_analyzer = CAPParameterAnalyzer
    scattering = OpenBoundaryScatteringEngine

    @staticmethod
    def run_open_wavepacket(
        physical_x_min: float = -6.0,
        physical_x_max: float = 6.0,
        absorber_mode: str = "cap",
        absorber_width: float = 4.0,
        strength: float = 3.0,
        x0: float = 0.0,
        k0: float = 3.5,
        sigma0: float = 0.8,
        dt: float = 5e-3,
        t_end: Optional[float] = None
    ) -> Tuple[Any, OpenBoundaryTDSEResult]:
        mode = absorber_mode.strip().lower()
        if mode == "none":
            abs_obj: AbsorberLike = None
        elif mode == "cap":
            abs_obj = AbsorbingBoundaryEngine.create_cap(
                physical_x_min, physical_x_max, absorber_width=absorber_width,
                strength=strength, profile_type=CAPProfileType.SMOOTH_RAMP, sides=BoundarySide.BOTH
            )
        elif mode == "pml":
            abs_obj = AbsorbingBoundaryEngine.create_pml(
                physical_x_min, physical_x_max, absorber_width=absorber_width,
                sigma_max=strength, sides=BoundarySide.BOTH
            )
        else:
            raise ValueError(f"Unsupported absorber_mode '{absorber_mode}'. Use 'none', 'cap', or 'pml'.")

        return BoundaryReflectionAnalyzer.measure_reflection(
            label=f"OpenWavepacket({mode})",
            physical_x_min=physical_x_min,
            physical_x_max=physical_x_max,
            absorber=abs_obj,
            x0=x0, k0=k0, sigma0=sigma0, dt=dt, t_end=t_end
        )

    @staticmethod
    def run_benchmarks() -> Dict[str, Any]:
        return BoundaryBenchmarkSuite.run_all()
