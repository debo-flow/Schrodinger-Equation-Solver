import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Union
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials.base import Potential
from schrodinger.operators.kinetic_operator import KineticEnergyOperator
from schrodinger.operators.potential_operator import PotentialEnergyOperator
from schrodinger.operators.hamiltonian import Hamiltonian
from schrodinger.numerical.finite_difference import FiniteDifferenceEngine
from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from schrodinger.coupled.coupled_system import CoupledQuantumSystem
from schrodinger.quantum_info.purity_entropy import QuantumPurityAnalyzer, QuantumEntropyAnalyzer
from schrodinger.quantum_info.coherence import QuantumCoherenceAnalyzer
from schrodinger.quantum_info.fidelity import QuantumFidelityAnalyzer

from .thermal_density import ThermalConstants, ThermalDensityMatrix
from .partition_function import PartitionFunctionEngine, PartitionFunctionResult
from .thermodynamics import (
    InternalEnergyAnalyzer,
    FreeEnergyAnalyzer,
    ThermalEntropyAnalyzer,
    HeatCapacityAnalyzer
)
from .thermal_populations import ThermalPopulationAnalyzer
from .temperature_sweep import TemperatureSweepEngine, TemperatureSweepReport


@dataclass
class ThermalQuantumInfoReport:
    """Milestone 18 quantum information metrics evaluated on a thermal state rho(T)."""
    temperature: float
    purity: float
    classification: str
    rank: int
    von_neumann_entropy_bits: float
    von_neumann_entropy_nats: float
    thermal_entropy: float
    entropy_consistency_error: float
    l1_coherence: float
    is_coherent_in_standard_basis: bool


@dataclass
class ThermalValidationReport:
    """JSON-compatible scientific validation report for a thermal quantum system."""
    ensemble_type: str
    hamiltonian_info: Dict[str, Any]
    temperature: float
    beta: float
    unit_system: str
    k_b: float
    partition_function: float
    log_partition_function: float
    internal_energy: float
    helmholtz_free_energy: float
    thermal_entropy: float
    dimensionless_entropy_bits: float
    heat_capacity: float
    energy_variance: float
    thermal_populations: List[float]
    ground_state_population: float
    truncation_info: Dict[str, Any]
    quantum_info_metrics: Dict[str, Any]
    numerical_validation_errors: Dict[str, Optional[float]]
    warnings: List[str]
    validation_passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 4) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def export_json(self, filepath: Union[str, Path], indent: int = 4) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path


class ThermalQuantumSystem:
    """
    Unified high-level orchestrator for finite-temperature quantum statistical mechanics.
    Supports construction from:
      - Dense or sparse Hermitian Hamiltonians
      - Explicit energy spectra
      - Single-channel spatial Potentials on a SpatialGrid
      - Milestone 16 CoupledQuantumSystems
    """

    def __init__(
        self,
        energies: Sequence[float],
        eigenvectors: Optional[np.ndarray] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        is_truncated: bool = False,
        full_dimension: Optional[int] = None,
        name: str = "ThermalQuantumSystem"
    ):
        e_arr = np.asarray(energies, dtype=np.float64).ravel()
        if e_arr.size == 0 or not np.all(np.isfinite(e_arr)):
            raise ValueError("energies must be non-empty and strictly finite.")
        order = np.argsort(e_arr)
        self.energies = e_arr[order]
        self.eigenvectors = (
            np.asarray(eigenvectors, dtype=np.complex128)[:, order]
            if eigenvectors is not None
            else None
        )
        self.unit_system = unit_system
        self.k_b = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        self.is_truncated = bool(is_truncated)
        self.full_dimension = (
            int(full_dimension)
            if full_dimension is not None
            else (self.eigenvectors.shape[0] if self.eigenvectors is not None else int(self.energies.size))
        )
        self.name = name

    @classmethod
    def from_hamiltonian(
        cls,
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        num_eigenvalues: Optional[int] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        name: str = "HamiltonianThermalSystem",
        hermitian_tolerance: float = 1e-8
    ) -> "ThermalQuantumSystem":
        dim = int(hamiltonian.shape[0])
        is_herm, dev = HermiticityAnalyzer(tolerance=hermitian_tolerance).is_hermitian(hamiltonian)
        if not is_herm:
            raise ValueError(f"Hamiltonian is not Hermitian (max dev={dev:.2e}).")

        if sparse.issparse(hamiltonian) and num_eigenvalues is not None and num_eigenvalues < dim - 1:
            vals, vecs = eigsh(hamiltonian, k=int(num_eigenvalues), which="SA")
            is_trunc = True
        else:
            h_dense = (
                hamiltonian.toarray().astype(np.complex128)
                if sparse.issparse(hamiltonian)
                else np.asarray(hamiltonian, dtype=np.complex128)
            )
            h_sym = 0.5 * (h_dense + np.conj(h_dense.T))
            vals, vecs = linalg.eigh(h_sym)
            if num_eigenvalues is not None and num_eigenvalues < dim:
                vals = vals[: int(num_eigenvalues)]
                vecs = vecs[:, : int(num_eigenvalues)]
                is_trunc = True
            else:
                is_trunc = False

        return cls(
            energies=vals,
            eigenvectors=vecs,
            unit_system=unit_system,
            k_b=k_b,
            is_truncated=is_trunc,
            full_dimension=dim,
            name=name
        )

    @classmethod
    def from_single_channel(
        cls,
        grid: SpatialGrid,
        potential: Potential,
        num_eigenvalues: int = 20,
        mass: float = 1.0,
        hbar: float = 1.0,
        accuracy_order: int = 2,
        k_b: Optional[float] = None
    ) -> "ThermalQuantumSystem":
        """Builds a ThermalQuantumSystem from a 1D spatial Potential and SpatialGrid."""
        interior_only = (grid.boundary_condition == BoundaryCondition.DIRICHLET)
        fd = FiniteDifferenceEngine(grid)
        kin = KineticEnergyOperator(fd, mass=mass, hbar=hbar, unit_system=potential.unit_system)
        pot = PotentialEnergyOperator(grid, potential)
        h_sparse = Hamiltonian(kin, pot).build_sparse(
            accuracy_order=accuracy_order, interior_only=interior_only
        )
        return cls.from_hamiltonian(
            hamiltonian=h_sparse,
            num_eigenvalues=min(int(num_eigenvalues), h_sparse.shape[0] - 2 if h_sparse.shape[0] > 3 else h_sparse.shape[0]),
            unit_system=potential.unit_system,
            k_b=k_b,
            name=f"Thermal({potential.__class__.__name__})"
        )

    @classmethod
    def from_coupled_system(
        cls,
        coupled_system: CoupledQuantumSystem,
        num_eigenvalues: int = 12,
        accuracy_order: int = 2,
        k_b: Optional[float] = None
    ) -> "ThermalQuantumSystem":
        """Integrates Milestone 16 CoupledQuantumSystem with canonical thermal analysis."""
        interior_only = (coupled_system.grid.boundary_condition == BoundaryCondition.DIRICHLET)
        h_sparse = coupled_system.hamiltonian.build_sparse(
            accuracy_order=accuracy_order, interior_only=interior_only
        )
        return cls.from_hamiltonian(
            hamiltonian=h_sparse,
            num_eigenvalues=min(int(num_eigenvalues), h_sparse.shape[0] - 2 if h_sparse.shape[0] > 3 else h_sparse.shape[0]),
            unit_system=coupled_system.unit_system,
            k_b=k_b,
            name=f"ThermalCoupled({coupled_system.num_channels}ch)"
        )

    def thermal_density_matrix(self, temperature: float) -> ThermalDensityMatrix:
        return ThermalDensityMatrix.from_eigenbasis(
            energies=self.energies,
            eigenvectors=self.eigenvectors,
            temperature=temperature,
            unit_system=self.unit_system,
            k_b=self.k_b,
            is_truncated=self.is_truncated,
            full_dimension=self.full_dimension
        )

    def partition_function(self, temperature: float) -> PartitionFunctionResult:
        return PartitionFunctionEngine.calculate(
            self.energies,
            temperature=temperature,
            unit_system=self.unit_system,
            k_b=self.k_b,
            is_truncated=self.is_truncated
        )

    def quantum_info_analysis(
        self,
        temperature: float,
        basis_unitary: Optional[np.ndarray] = None
    ) -> ThermalQuantumInfoReport:
        """Evaluates Milestone 18 purity, von Neumann entropy, and coherence on rho(T)."""
        tdm = self.thermal_density_matrix(temperature)
        dm = tdm.density_matrix
        pur = QuantumPurityAnalyzer.analyze(dm)
        s_bits = QuantumEntropyAnalyzer.von_neumann_entropy(dm, base=2.0)
        s_nats = QuantumEntropyAnalyzer.von_neumann_entropy(dm, base=math.e)
        coh = QuantumCoherenceAnalyzer.analyze(dm, basis_unitary=basis_unitary)
        s_th = ThermalEntropyAnalyzer.analyze(
            self.energies, temperature, unit_system=self.unit_system, k_b=self.k_b
        )
        # Verify S_thermal == k_B * S_von_Neumann(nats)
        cons_err = abs(s_th.thermal_entropy_direct - self.k_b * s_nats)

        return ThermalQuantumInfoReport(
            temperature=float(temperature),
            purity=pur.purity,
            classification=pur.classification,
            rank=pur.rank,
            von_neumann_entropy_bits=s_bits,
            von_neumann_entropy_nats=s_nats,
            thermal_entropy=s_th.thermal_entropy_direct,
            entropy_consistency_error=float(cons_err),
            l1_coherence=coh.l1_norm_coherence,
            is_coherent_in_standard_basis=coh.is_coherent
        )

    def compare_temperatures(self, t1: float, t2: float) -> Dict[str, float]:
        """Compares thermal density matrices rho(T1) and rho(T2) via fidelity and trace distance."""
        rho1 = self.thermal_density_matrix(t1).density_matrix
        rho2 = self.thermal_density_matrix(t2).density_matrix
        comp = QuantumFidelityAnalyzer.compare(rho1, rho2)
        return {
            "t1": float(t1),
            "t2": float(t2),
            "fidelity": comp.fidelity,
            "trace_distance": comp.trace_distance,
            "hilbert_schmidt_distance": comp.hilbert_schmidt_distance
        }

    def temperature_sweep(
        self,
        t_min: float,
        t_max: float,
        num_points: int = 25,
        scale: Literal["linear", "log"] = "linear"
    ) -> TemperatureSweepReport:
        return TemperatureSweepEngine.run_sweep(
            energies=self.energies,
            t_min=t_min,
            t_max=t_max,
            num_points=num_points,
            scale=scale,
            unit_system=self.unit_system,
            k_b=self.k_b,
            is_truncated=self.is_truncated
        )


class ThermalValidationEngine:
    """
    Validates canonical thermal density matrices, thermodynamic identity agreement,
    population normalization, Milestone 18 QIP consistency, and truncation bounds,
    compiling a JSON-exportable ThermalValidationReport.
    """

    def __init__(
        self,
        identity_tolerance: float = 1e-4,
        hermitian_tolerance: float = 1e-9,
        psd_tolerance: float = 1e-9,
        trace_tolerance: float = 1e-8
    ):
        self.identity_tolerance = float(identity_tolerance)
        self.hermitian_tolerance = float(hermitian_tolerance)
        self.psd_tolerance = float(psd_tolerance)
        self.trace_tolerance = float(trace_tolerance)

    def validate_system(
        self,
        system: ThermalQuantumSystem,
        temperature: float
    ) -> ThermalValidationReport:
        warnings: List[str] = []

        tdm = system.thermal_density_matrix(temperature)
        dm_val = tdm.validate(
            hermitian_tolerance=self.hermitian_tolerance,
            psd_tolerance=self.psd_tolerance,
            trace_tolerance=self.trace_tolerance
        )
        warnings.extend(dm_val.violations)

        pf = system.partition_function(temperature)
        warnings.extend(pf.warnings)

        u_res = InternalEnergyAnalyzer.analyze(
            system.energies, temperature, unit_system=system.unit_system, k_b=system.k_b, compare_derivative=True
        )
        f_res = FreeEnergyAnalyzer.analyze(
            system.energies, temperature, unit_system=system.unit_system, k_b=system.k_b
        )
        s_res = ThermalEntropyAnalyzer.analyze(
            system.energies, temperature, unit_system=system.unit_system, k_b=system.k_b
        )
        cv_res = HeatCapacityAnalyzer.analyze(
            system.energies, temperature, unit_system=system.unit_system, k_b=system.k_b, compare_numerical_derivative=True
        )
        warnings.extend(cv_res.warnings)

        pop_res = ThermalPopulationAnalyzer.analyze(
            system.energies, temperature, unit_system=system.unit_system, k_b=system.k_b
        )
        if not pop_res.is_normalized:
            warnings.append(f"Thermal populations failed normalization (err={pop_res.normalization_error:.2e}).")

        qi_rep = system.quantum_info_analysis(temperature)

        # Verify Helmholtz relation F == U - T * S
        helmholtz_err = abs(f_res.helmholtz_free_energy - (u_res.internal_energy - temperature * s_res.thermal_entropy_direct))
        if helmholtz_err > self.identity_tolerance * max(1.0, abs(u_res.internal_energy)):
            warnings.append(f"Helmholtz identity |F - (U - T*S)| = {helmholtz_err:.2e} exceeded tolerance.")

        if s_res.formulation_discrepancy > self.identity_tolerance * max(1.0, s_res.thermal_entropy_direct):
            warnings.append(
                f"Entropy formulation discrepancy ({s_res.formulation_discrepancy:.2e}) exceeded tolerance."
            )

        if qi_rep.entropy_consistency_error > self.identity_tolerance * max(1.0, qi_rep.thermal_entropy):
            warnings.append(
                f"Thermal vs QIP von Neumann entropy mismatch ({qi_rep.entropy_consistency_error:.2e})."
            )

        validation_errors: Dict[str, Optional[float]] = {
            "hermiticity_error": dm_val.hermiticity_error,
            "trace_error": dm_val.trace_error,
            "min_eigenvalue": dm_val.min_eigenvalue,
            "population_normalization_error": pop_res.normalization_error,
            "internal_energy_derivative_discrepancy": u_res.method_discrepancy,
            "entropy_formulation_discrepancy": s_res.formulation_discrepancy,
            "heat_capacity_derivative_discrepancy": cv_res.method_discrepancy,
            "helmholtz_identity_error": float(helmholtz_err),
            "qip_entropy_consistency_error": qi_rep.entropy_consistency_error
        }

        passed = dm_val.is_valid and pop_res.is_normalized and (len(warnings) == 0)

        return ThermalValidationReport(
            ensemble_type="canonical",
            hamiltonian_info={
                "name": system.name,
                "full_dimension": system.full_dimension,
                "num_eigenvalues_used": int(system.energies.size),
                "ground_energy": float(system.energies[0]),
                "highest_energy_used": float(system.energies[-1])
            },
            temperature=float(temperature),
            beta=pf.beta,
            unit_system=system.unit_system,
            k_b=system.k_b,
            partition_function=pf.partition_function,
            log_partition_function=pf.log_partition_function,
            internal_energy=u_res.internal_energy,
            helmholtz_free_energy=f_res.helmholtz_free_energy,
            thermal_entropy=s_res.thermal_entropy_direct,
            dimensionless_entropy_bits=s_res.dimensionless_entropy_bits,
            heat_capacity=cv_res.heat_capacity_fluctuation,
            energy_variance=u_res.energy_variance,
            thermal_populations=[float(p) for p in pop_res.probabilities],
            ground_state_population=pop_res.ground_state_probability,
            truncation_info={
                "is_truncated": system.is_truncated,
                "last_level_weight": pf.last_level_weight,
                "estimated_relative_truncation_error": pf.estimated_relative_truncation_error
            },
            quantum_info_metrics=asdict(qi_rep),
            numerical_validation_errors=validation_errors,
            warnings=warnings,
            validation_passed=passed
        )
