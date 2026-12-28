"""
Schrödinger Equation Solver (v8.3.0)
Modular computational quantum mechanics platform for 1D, 2D, 3D, radial, spin,
Zeeman, hydrogen, fine-structure, scattering, many-body, Fock, ED, and frontier systems.
"""

from ._version import __version__, __release_status__
from .exceptions import (
    SchrodingerSolverError,
    InvalidPhysicalParameterError,
    InvalidPotentialError,
    InvalidGridError,
    BoundaryConditionError,
    HamiltonianConstructionError,
    EigenvalueSolverError,
    NumericalInstabilityError,
    NormalizationError,
    ResourceLimitError,
    DatasetError,
    WorkflowExecutionError,
    ExportError,
)
from .logging_config import configure_logging, get_logger, emit_numerical_warning
from .api import (
    QuantumConfiguration,
    QuantumSystem,
    QuantumSolver,
    QuantumResult,
    QuantumSimulation,
    QuantumAnalysis,
    QuantumExperiment,
    QuantumResearchWorkflow,
)
from .spectral import SpectralMethodEngine
from .fem import FEMEngine
from .adaptive import AdaptiveMeshRefinementEngine
from .boundaries import BoundaryConditionEngine
from .radial import RadialQuantumEngine
from .spin import QuantumSpinEngine
from .magnetic import MagneticZeemanEngine
from .hydrogen import HydrogenAtom, HydrogenAtomEngine
from .fine_structure import FineStructureEngine
from .scattering import QuantumScatteringSystem, QuantumScatteringEngine
from .multiparticle import QuantumParticle, MultiParticleSystem, MultiParticleEngine
from .hilbert import (
    HilbertSpace,
    TensorProductEngine,
    MatrixFreeOperator,
    MatrixFreeHamiltonian,
    TensorTrain,
    TensorHilbertEngine,
)
from .statistics import (
    ParticleStatistics,
    IdenticalParticleSystem,
    SlaterDeterminant,
    OccupationBasis,
    SecondQuantizationEngine,
    FockSpaceHamiltonian,
    QuantumStatisticsEngine,
)
from .fock import (
    FockSpace,
    BosonicFockSpace,
    FermionicFockSpace,
    ManyBodyState,
    FockDensityMatrix,
    FockStateEngine,
)
from .ed import (
    ManyBodyHamiltonian,
    EDSolverStrategy,
    ExactDiagonalizationSolver,
    SymmetryOperator,
    ParameterizedHamiltonian,
    ExactDiagonalizationEngine,
)
from .frontier import (
    compute_wigner_1d,
    evolve_lindblad,
    solve_qubit_lindblad,
    evolve_dirac_1d,
    solve_ssh_chain,
    solve_landau_zener,
    solve_haldane_chern,
    solve_floquet_cdt,
    evolve_gpe_1d,
    solve_dft_1d_helium,
    solve_jaynes_cummings,
    solve_h2_vqe_2qubit,
    simulate_quantum_circuit,
)
