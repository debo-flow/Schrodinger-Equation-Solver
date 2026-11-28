import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from scipy import linalg, sparse

from schrodinger.analysis.hermiticity import HermiticityAnalyzer
from schrodinger.quantum_info.density_matrix import DensityMatrix
from schrodinger.quantum_info.observables import DensityMatrixObservables, OperatorLike
from .thermal_density import ThermalConstants, stable_boltzmann_weights
from .thermodynamics import InternalEnergyAnalyzer, ThermalEntropyAnalyzer


@dataclass
class MicrocanonicalResult:
    """
    Microcanonical ensemble over energy window [E_min, E_max]:
        rho_mc = (1 / Omega) * sum_{E_n in window} |n><n|,   S = k_B ln(Omega)
    """
    energy_window: Tuple[float, float]
    selected_indices: List[int]
    selected_energies: np.ndarray
    multiplicity: int
    density_matrix: DensityMatrix
    mean_energy: float
    boltzmann_entropy: float
    dimensionless_entropy_nats: float
    unit_system: str
    window_convention_note: str


class MicrocanonicalEnsemble:
    """
    Foundational microcanonical ensemble engine for finite-dimensional or
    discretized quantum spectra.

    Window Convention:
        Selects all eigenstates with E_min <= E_n <= E_max (closed interval).
        Note: For finite-dimensional systems, thermodynamic properties depend on
        the discrete choice of window width Delta E; strict canonical equivalence
        holds only in the macroscopic thermodynamic limit.
    """

    @staticmethod
    def build(
        energies: Sequence[float],
        energy_center: float,
        window_width: float,
        eigenvectors: Optional[np.ndarray] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> MicrocanonicalResult:
        if not math.isfinite(energy_center):
            raise ValueError("energy_center must be finite.")
        if not math.isfinite(window_width) or window_width < 0.0:
            raise ValueError(f"window_width must be finite and >= 0. Received: {window_width}")

        e_min = float(energy_center - 0.5 * window_width)
        e_max = float(energy_center + 0.5 * window_width)
        return MicrocanonicalEnsemble.build_from_bounds(
            energies=energies,
            e_min=e_min,
            e_max=e_max,
            eigenvectors=eigenvectors,
            unit_system=unit_system,
            k_b=k_b
        )

    @staticmethod
    def build_from_bounds(
        energies: Sequence[float],
        e_min: float,
        e_max: float,
        eigenvectors: Optional[np.ndarray] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> MicrocanonicalResult:
        if e_max < e_min:
            raise ValueError(f"Invalid energy window [{e_min}, {e_max}].")
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)

        e_arr = np.asarray(energies, dtype=np.float64).ravel()
        if e_arr.size == 0 or not np.all(np.isfinite(e_arr)):
            raise ValueError("energies must be a non-empty sequence of finite floats.")

        mask = (e_arr >= e_min) & (e_arr <= e_max)
        selected_indices = [int(i) for i in np.where(mask)[0]]
        omega = len(selected_indices)
        if omega == 0:
            raise ValueError(
                f"No energy eigenstates found within microcanonical window [{e_min}, {e_max}]."
            )

        selected_e = e_arr[selected_indices]
        weight = 1.0 / float(omega)

        if eigenvectors is None:
            probs = np.zeros(e_arr.size, dtype=np.complex128)
            probs[selected_indices] = weight
            rho_mat = np.diag(probs)
        else:
            vecs = np.asarray(eigenvectors, dtype=np.complex128)
            if vecs.ndim != 2 or vecs.shape[1] != e_arr.size:
                raise ValueError("eigenvectors shape incompatible with energies.")
            sub_vecs = vecs[:, selected_indices]
            rho_mat = weight * (sub_vecs @ np.conj(sub_vecs.T))
            rho_mat = 0.5 * (rho_mat + np.conj(rho_mat.T))

        dm = DensityMatrix(rho_mat, validate=True)
        s_nats = math.log(float(omega))
        s_boltz = kb_val * s_nats

        return MicrocanonicalResult(
            energy_window=(float(e_min), float(e_max)),
            selected_indices=selected_indices,
            selected_energies=selected_e,
            multiplicity=omega,
            density_matrix=dm,
            mean_energy=float(np.mean(selected_e)),
            boltzmann_entropy=float(s_boltz),
            dimensionless_entropy_nats=float(s_nats),
            unit_system=unit_system,
            window_convention_note=(
                f"Closed energy window [{e_min:.6g}, {e_max:.6g}] containing Omega={omega} states. "
                "Finite-dimensional microcanonical quantities depend on discrete window width."
            )
        )

    @staticmethod
    def ensemble_average(result: MicrocanonicalResult, operator: OperatorLike) -> float:
        """Evaluates microcanonical expectation Tr(rho_mc * A) for a Hermitian observable A."""
        return float(DensityMatrixObservables.expectation(result.density_matrix, operator, require_hermitian=True))

    @staticmethod
    def compare_with_canonical(
        energies: Sequence[float],
        microcanonical_result: MicrocanonicalResult,
        canonical_temperature: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> dict:
        """Compares microcanonical mean energy and entropy against a canonical ensemble at T."""
        u_can = InternalEnergyAnalyzer.analyze(
            energies, canonical_temperature, unit_system=unit_system, k_b=k_b, compare_derivative=False
        ).internal_energy
        s_can = ThermalEntropyAnalyzer.analyze(
            energies, canonical_temperature, unit_system=unit_system, k_b=k_b
        ).thermal_entropy_direct
        return {
            "microcanonical_energy": microcanonical_result.mean_energy,
            "canonical_energy": u_can,
            "energy_difference": abs(microcanonical_result.mean_energy - u_can),
            "microcanonical_entropy": microcanonical_result.boltzmann_entropy,
            "canonical_entropy": s_can,
            "entropy_difference": abs(microcanonical_result.boltzmann_entropy - s_can)
        }


@dataclass
class GrandCanonicalResult:
    """
    Finite-dimensional Grand Canonical Ensemble summary:
        Xi = Tr(exp(-beta * (H - mu * N)))
        Omega = -k_B * T * ln(Xi)
    """
    temperature: float
    beta: float
    chemical_potential: float
    log_grand_partition: float
    grand_partition_function: float
    grand_potential: float
    mean_energy: float
    mean_particle_number: float
    particle_number_variance: float
    particle_number_fluctuation: float
    thermal_entropy: float
    sector_probabilities: np.ndarray
    density_matrix: DensityMatrix
    unit_system: str
    model_limitations_note: str


class GrandCanonicalEnsemble:
    """
    Foundational Grand Canonical Ensemble engine for finite-dimensional quantum
    systems with explicitly defined particle-number operators or Fock sectors.

    IMPORTANT: Never infers or fabricates a particle-number operator N from H alone;
    the caller must explicitly supply either `particle_numbers` per eigenstate or
    a Hermitian `number_operator` matrix commuting with `hamiltonian`.
    """

    @staticmethod
    def from_sectors(
        energies: Sequence[float],
        particle_numbers: Sequence[float],
        temperature: float,
        chemical_potential: float,
        eigenvectors: Optional[np.ndarray] = None,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None
    ) -> GrandCanonicalResult:
        """
        Constructs the grand canonical state from explicit (E_k, N_k) sector states.
        """
        if not math.isfinite(chemical_potential):
            raise ValueError("chemical_potential mu must be finite.")
        kb_val = ThermalConstants.boltzmann_constant(unit_system=unit_system, k_b=k_b)
        beta = ThermalConstants.inverse_temperature(temperature, unit_system=unit_system, k_b=kb_val)

        e_arr = np.asarray(energies, dtype=np.float64).ravel()
        n_arr = np.asarray(particle_numbers, dtype=np.float64).ravel()
        if e_arr.size == 0 or e_arr.shape != n_arr.shape:
            raise ValueError(
                f"energies ({e_arr.shape}) and particle_numbers ({n_arr.shape}) must be non-empty and match."
            )
        if not (np.all(np.isfinite(e_arr)) and np.all(np.isfinite(n_arr))):
            raise ValueError("energies and particle_numbers must be finite.")
        if np.any(n_arr < -1e-12):
            raise ValueError("Particle numbers N_k must be non-negative.")

        effective_e = e_arr - chemical_potential * n_arr
        probs, log_xi, log_xi_shifted = stable_boltzmann_weights(effective_e, beta)
        k_min = float(np.min(effective_e))

        if math.isinf(log_xi) or log_xi > 709.0:
            xi_val = float("inf") if log_xi > 0 else 0.0
        elif log_xi < -745.0:
            xi_val = 0.0
        else:
            xi_val = float(math.exp(log_xi))

        if temperature == 0.0:
            grand_pot = k_min
            s_val = float(kb_val * max(0.0, log_xi_shifted))
        else:
            grand_pot = float(k_min - kb_val * temperature * log_xi_shifted)
            pos = probs[probs > 1e-300]
            s_val = float(kb_val * max(0.0, -np.sum(pos * np.log(pos))))

        mean_e = float(np.sum(probs * e_arr))
        mean_n = float(np.sum(probs * n_arr))
        var_n = float(max(0.0, np.sum(probs * ((n_arr - mean_n) ** 2))))

        if eigenvectors is None:
            rho_mat = np.diag(probs.astype(np.complex128))
        else:
            vecs = np.asarray(eigenvectors, dtype=np.complex128)
            if vecs.ndim != 2 or vecs.shape[1] != e_arr.size:
                raise ValueError("eigenvectors shape incompatible with sector count.")
            rho_mat = (vecs * probs[np.newaxis, :]) @ np.conj(vecs.T)
            rho_mat = 0.5 * (rho_mat + np.conj(rho_mat.T))

        dm = DensityMatrix(rho_mat, validate=True)
        return GrandCanonicalResult(
            temperature=float(temperature),
            beta=beta,
            chemical_potential=float(chemical_potential),
            log_grand_partition=float(log_xi),
            grand_partition_function=float(xi_val),
            grand_potential=float(grand_pot),
            mean_energy=mean_e,
            mean_particle_number=mean_n,
            particle_number_variance=var_n,
            particle_number_fluctuation=math.sqrt(var_n),
            thermal_entropy=s_val,
            sector_probabilities=probs,
            density_matrix=dm,
            unit_system=unit_system,
            model_limitations_note=(
                "Finite-dimensional Fock-sector grand canonical model; does not represent "
                "unbounded infinite-particle many-body Fock spaces unless truncated sectors are supplied."
            )
        )

    @classmethod
    def from_operators(
        cls,
        hamiltonian: Union[np.ndarray, sparse.spmatrix],
        number_operator: Union[np.ndarray, sparse.spmatrix],
        temperature: float,
        chemical_potential: float,
        unit_system: Literal["dimensionless", "si"] = "dimensionless",
        k_b: Optional[float] = None,
        hermitian_tolerance: float = 1e-8,
        commutator_tolerance: float = 1e-7
    ) -> GrandCanonicalResult:
        """
        Builds the grand canonical density matrix from explicit Hermitian matrices H and N,
        verifying matching dimensions and [H, N] == 0.
        """
        h_mat = hamiltonian.toarray().astype(np.complex128) if sparse.issparse(hamiltonian) else np.asarray(hamiltonian, dtype=np.complex128)
        n_mat = number_operator.toarray().astype(np.complex128) if sparse.issparse(number_operator) else np.asarray(number_operator, dtype=np.complex128)

        if h_mat.ndim != 2 or h_mat.shape[0] != h_mat.shape[1]:
            raise ValueError("hamiltonian must be a square 2D matrix.")
        if n_mat.shape != h_mat.shape:
            raise ValueError(
                f"number_operator shape {n_mat.shape} does not match hamiltonian shape {h_mat.shape}."
            )

        herm = HermiticityAnalyzer(tolerance=hermitian_tolerance)
        if not herm.is_hermitian(h_mat)[0]:
            raise ValueError("hamiltonian must be Hermitian.")
        if not herm.is_hermitian(n_mat)[0]:
            raise ValueError("number_operator must be Hermitian.")

        comm_err = float(np.max(np.abs(h_mat @ n_mat - n_mat @ h_mat)))
        if comm_err > commutator_tolerance:
            raise ValueError(
                f"Hamiltonian and particle-number operator must commute ([H, N]=0); "
                f"max |[H, N]| = {comm_err:.2e} > {commutator_tolerance:.2e}."
            )

        k_mat = 0.5 * ((h_mat - chemical_potential * n_mat) + np.conj((h_mat - chemical_potential * n_mat).T))
        k_vals, vecs = linalg.eigh(k_mat)

        # Evaluate E_i and N_i in the eigenbasis of H - mu N
        e_vals = np.real(np.einsum("ji,jk,ki->i", np.conj(vecs), h_mat, vecs))
        n_vals = np.real(np.einsum("ji,jk,ki->i", np.conj(vecs), n_mat, vecs))
        # Clamp numerical roundoff near 0 for N_i
        n_vals = np.where(np.abs(n_vals) < 1e-12, 0.0, n_vals)

        return cls.from_sectors(
            energies=e_vals,
            particle_numbers=n_vals,
            temperature=temperature,
            chemical_potential=chemical_potential,
            eigenvectors=vecs,
            unit_system=unit_system,
            k_b=k_b
        )
