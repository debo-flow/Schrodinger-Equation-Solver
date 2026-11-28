import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Union
import numpy as np
from scipy import linalg
from .density_matrix import DensityMatrix, QuantumStateValidator
from .quantum_state import QuantumState
from .purity_entropy import QuantumPurityAnalyzer, QuantumEntropyAnalyzer
from .partial_trace import PartialTraceEngine


@dataclass
class SchmidtDecompositionResult:
    """Schmidt decomposition |psi_AB> = sum_k s_k |u_k>_A (x) |v_k>_B for a pure bipartite state."""
    dim_a: int
    dim_b: int
    schmidt_coefficients: np.ndarray
    schmidt_probabilities: np.ndarray
    schmidt_rank: int
    left_basis: np.ndarray
    right_basis: np.ndarray
    entanglement_entropy: float
    log_base: float
    is_entangled: bool
    reconstruction_error: float


@dataclass
class EntanglementReport:
    """Bipartite entanglement diagnostics explicitly distinguishing pure vs. mixed regimes."""
    dim_a: int
    dim_b: int
    is_global_state_pure: bool
    global_purity: float
    reduced_rho_a: DensityMatrix
    reduced_rho_b: DensityMatrix
    subsystem_a_entropy: float
    subsystem_b_entropy: float
    log_base: float
    schmidt: Optional[SchmidtDecompositionResult]
    entanglement_entropy: Optional[float]
    is_entangled: Optional[bool]
    classification_note: str


class SchmidtDecompositionEngine:
    """Computes the exact Schmidt decomposition of a pure bipartite state via SVD."""

    @staticmethod
    def decompose(
        state: Union[Sequence[complex], QuantumState, DensityMatrix],
        dim_a: int,
        dim_b: int,
        rank_tolerance: float = 1e-10,
        entropy_base: float = 2.0
    ) -> SchmidtDecompositionResult:
        if dim_a < 1 or dim_b < 1:
            raise ValueError("Subsystem dimensions dim_a and dim_b must be >= 1.")
        if rank_tolerance <= 0:
            raise ValueError("rank_tolerance must be strictly positive.")

        if isinstance(state, QuantumState):
            if not state.is_pure or state.state_vector is None:
                raise ValueError("Schmidt decomposition is defined strictly for pure bipartite states.")
            ket = state.state_vector
        elif isinstance(state, DensityMatrix):
            pur_rep = QuantumPurityAnalyzer.analyze(state)
            if not pur_rep.is_pure:
                raise ValueError(
                    f"Schmidt decomposition requires a pure state (received purity={pur_rep.purity:.6f})."
                )
            ket = pur_rep.eigenvectors[:, 0]
        else:
            ket = np.asarray(state, dtype=np.complex128).ravel()

        if ket.size != dim_a * dim_b:
            raise ValueError(
                f"State vector length ({ket.size}) does not match dim_a * dim_b ({dim_a * dim_b})."
            )
        if not np.all(np.isfinite(ket)):
            raise ValueError("State vector contains non-finite values.")

        norm = float(np.linalg.norm(ket))
        if norm <= 1e-15:
            raise ValueError("State vector cannot have zero norm.")
        ket = ket / norm

        coeff_matrix = ket.reshape((dim_a, dim_b))
        u_mat, s_vals, vh_mat = linalg.svd(coeff_matrix, full_matrices=False)

        # Verify reconstruction ||C - U diag(s) Vh||_F
        reconstructed = (u_mat * s_vals[np.newaxis, :]) @ vh_mat
        recon_err = float(np.linalg.norm(coeff_matrix - reconstructed))

        active = s_vals > rank_tolerance
        schmidt_coeffs = s_vals[active]
        schmidt_probs = schmidt_coeffs ** 2
        schmidt_rank = int(schmidt_coeffs.size)

        # Entanglement entropy S = -sum_k s_k^2 * log_b(s_k^2)
        b = QuantumEntropyAnalyzer._validate_base(entropy_base)
        ent_nats = -float(np.sum(schmidt_probs * np.log(schmidt_probs)))
        ent_entropy = float(max(0.0, ent_nats / math.log(b)))

        # Left basis columns: u_mat[:, k]; Right basis columns: vh_mat[k, :]
        left_basis = u_mat[:, active]
        right_basis = vh_mat[active, :].T

        return SchmidtDecompositionResult(
            dim_a=int(dim_a),
            dim_b=int(dim_b),
            schmidt_coefficients=schmidt_coeffs,
            schmidt_probabilities=schmidt_probs,
            schmidt_rank=schmidt_rank,
            left_basis=left_basis,
            right_basis=right_basis,
            entanglement_entropy=ent_entropy,
            log_base=b,
            is_entangled=(schmidt_rank > 1),
            reconstruction_error=recon_err
        )


class EntanglementAnalyzer:
    """
    Analyzes bipartite entanglement via reduced density matrices, subsystem
    von Neumann entropy, and Schmidt decomposition (for pure states), alongside
    standard analytical benchmark states.
    """

    @staticmethod
    def product_state(ket_a: Sequence[complex], ket_b: Sequence[complex]) -> QuantumState:
        """Constructs a normalized bipartite product state |psi_A> (x) |psi_B>."""
        va = np.asarray(ket_a, dtype=np.complex128).ravel()
        vb = np.asarray(ket_b, dtype=np.complex128).ravel()
        if va.size == 0 or vb.size == 0:
            raise ValueError("Subsystem state vectors must be non-empty.")
        va = va / np.linalg.norm(va)
        vb = vb / np.linalg.norm(vb)
        return QuantumState.from_ket(
            np.kron(va, vb),
            subsystem_dims=(va.size, vb.size),
            label="ProductState"
        )

    @staticmethod
    def bell_state(label: Literal["phi+", "phi-", "psi+", "psi-"] = "phi+") -> QuantumState:
        """
        Constructs one of the four maximally entangled two-qubit Bell states:
          - 'phi+': (|00> + |11>) / sqrt(2)
          - 'phi-': (|00> - |11>) / sqrt(2)
          - 'psi+': (|01> + |10>) / sqrt(2)
          - 'psi-': (|01> - |10>) / sqrt(2)
        """
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        mapping = {
            "phi+": np.array([inv_sqrt2, 0.0, 0.0, inv_sqrt2], dtype=np.complex128),
            "phi-": np.array([inv_sqrt2, 0.0, 0.0, -inv_sqrt2], dtype=np.complex128),
            "psi+": np.array([0.0, inv_sqrt2, inv_sqrt2, 0.0], dtype=np.complex128),
            "psi-": np.array([0.0, inv_sqrt2, -inv_sqrt2, 0.0], dtype=np.complex128)
        }
        key = label.lower()
        if key not in mapping:
            raise ValueError(f"Unknown Bell state '{label}'. Expected one of {list(mapping.keys())}.")
        return QuantumState.from_ket(mapping[key], subsystem_dims=(2, 2), label=f"Bell({key})")

    @staticmethod
    def maximally_entangled_state(local_dim: int = 2) -> QuantumState:
        """
        Constructs the canonical maximally entangled state on C^d (x) C^d:
            |Phi_d> = (1 / sqrt(d)) * sum_{i=0}^{d-1} |i> (x) |i>
        """
        if not isinstance(local_dim, (int, np.integer)) or local_dim < 2:
            raise ValueError(f"local_dim must be an integer >= 2. Received: {local_dim}")
        d = int(local_dim)
        ket = np.zeros(d * d, dtype=np.complex128)
        amp = 1.0 / math.sqrt(d)
        for i in range(d):
            ket[i * d + i] = amp
        return QuantumState.from_ket(ket, subsystem_dims=(d, d), label=f"MaximallyEntangled(d={d})")

    @classmethod
    def analyze_bipartite(
        cls,
        state: Union[QuantumState, DensityMatrix],
        dim_a: Optional[int] = None,
        dim_b: Optional[int] = None,
        base: float = 2.0,
        pure_tolerance: float = 1e-7,
        rank_tolerance: float = 1e-10
    ) -> EntanglementReport:
        """
        Computes reduced density matrices rho_A, rho_B and subsystem entropies.
        For pure bipartite states, performs Schmidt decomposition and definitively
        classifies entanglement via Schmidt rank and entanglement entropy.
        For mixed bipartite states, explicitly flags that subsystem entropy alone
        cannot certify entanglement.
        """
        rho = state.density_matrix if isinstance(state, QuantumState) else state
        QuantumStateValidator.assert_valid(rho)

        if dim_a is None or dim_b is None:
            if rho.subsystem_dims is not None and len(rho.subsystem_dims) == 2:
                dim_a, dim_b = rho.subsystem_dims
            else:
                raise ValueError("Explicit dim_a and dim_b are required for bipartite entanglement analysis.")

        if dim_a * dim_b != rho.dimension:
            raise ValueError(f"dim_a * dim_b ({dim_a * dim_b}) != density matrix dimension ({rho.dimension}).")

        pur_report = QuantumPurityAnalyzer.analyze(rho, pure_tolerance=pure_tolerance)
        rho_a = PartialTraceEngine.partial_trace(rho, trace_out=[1], subsystem_dims=(dim_a, dim_b))
        rho_b = PartialTraceEngine.partial_trace(rho, trace_out=[0], subsystem_dims=(dim_a, dim_b))

        s_a = QuantumEntropyAnalyzer.von_neumann_entropy(rho_a, base=base)
        s_b = QuantumEntropyAnalyzer.von_neumann_entropy(rho_b, base=base)

        if pur_report.is_pure:
            schmidt = SchmidtDecompositionEngine.decompose(
                rho, dim_a=dim_a, dim_b=dim_b, rank_tolerance=rank_tolerance, entropy_base=base
            )
            note = (
                f"Pure bipartite state (purity={pur_report.purity:.8f}): "
                f"{'entangled' if schmidt.is_entangled else 'separable (product)'} "
                f"with Schmidt rank {schmidt.schmidt_rank} and entanglement entropy "
                f"{schmidt.entanglement_entropy:.6f} (base {base})."
            )
            return EntanglementReport(
                dim_a=dim_a,
                dim_b=dim_b,
                is_global_state_pure=True,
                global_purity=pur_report.purity,
                reduced_rho_a=rho_a,
                reduced_rho_b=rho_b,
                subsystem_a_entropy=s_a,
                subsystem_b_entropy=s_b,
                log_base=float(base),
                schmidt=schmidt,
                entanglement_entropy=schmidt.entanglement_entropy,
                is_entangled=schmidt.is_entangled,
                classification_note=note
            )

        note = (
            f"Mixed global bipartite state (purity={pur_report.purity:.6f} < 1): "
            "subsystem von Neumann entropy alone CANNOT distinguish quantum entanglement "
            "from classical correlations; Schmidt decomposition applies only to pure states. "
            "Use additional mixed-state criteria (e.g., PPT/negativity or entanglement witnesses)."
        )
        return EntanglementReport(
            dim_a=dim_a,
            dim_b=dim_b,
            is_global_state_pure=False,
            global_purity=pur_report.purity,
            reduced_rho_a=rho_a,
            reduced_rho_b=rho_b,
            subsystem_a_entropy=s_a,
            subsystem_b_entropy=s_b,
            log_base=float(base),
            schmidt=None,
            entanglement_entropy=None,
            is_entangled=None,
            classification_note=note
        )
