import json
import math
import pytest
import numpy as np

from schrodinger.numerical.grid import SpatialGrid, BoundaryCondition
from schrodinger.potentials.models import HarmonicOscillator, InfiniteSquareWell
from schrodinger.coupled import CoupledQuantumSystem
from schrodinger.quantum_info import (
    QuantumPurityAnalyzer,
    QuantumEntropyAnalyzer,
    QuantumFidelityAnalyzer
)

from schrodinger.statistical import (
    KB_SI,
    ThermalConstants,
    ThermalDensityMatrix,
    PartitionFunctionEngine,
    InternalEnergyAnalyzer,
    FreeEnergyAnalyzer,
    ThermalEntropyAnalyzer,
    HeatCapacityAnalyzer,
    ThermalPopulationAnalyzer,
    QuantumOscillatorThermalModel,
    TwoLevelThermalSystem,
    MicrocanonicalEnsemble,
    GrandCanonicalEnsemble,
    QuantumStatisticsEngine,
    TemperatureSweepEngine,
    ThermalQuantumSystem,
    ThermalValidationEngine
)


def test_zero_and_high_temperature_limits_and_density_validation():
    """Tests 1, 2, 3, 4, 5: Zero-T & high-T limits, Hermiticity, positivity, unit trace."""
    # Complex Hermitian 3-level Hamiltonian
    h_mat = np.array(
        [
            [1.0, 0.2j, 0.0],
            [-0.2j, 2.5, 0.3],
            [0.0, 0.3, 4.0]
        ],
        dtype=np.complex128
    )

    # Zero-temperature limit: pure ground state (purity = 1, S = 0, C_V = 0)
    tdm_zero = ThermalDensityMatrix.from_hamiltonian(h_mat, temperature=0.0)
    val_zero = tdm_zero.validate()
    assert val_zero.is_valid is True
    assert val_zero.is_hermitian is True
    assert val_zero.is_positive_semidefinite is True
    assert val_zero.has_unit_trace is True
    assert np.isclose(QuantumPurityAnalyzer.purity(tdm_zero.density_matrix), 1.0, atol=1e-12)
    assert np.isclose(tdm_zero.probabilities[0], 1.0, atol=1e-12)

    # High-temperature limit: maximally mixed I / 3
    tdm_high = ThermalDensityMatrix.from_hamiltonian(h_mat, temperature=1e7)
    assert tdm_high.validate().is_valid is True
    np.testing.assert_allclose(tdm_high.matrix, np.eye(3) / 3.0, atol=1e-5)
    assert np.isclose(QuantumPurityAnalyzer.purity(tdm_high.density_matrix), 1.0 / 3.0, atol=1e-5)

    # Non-Hermitian Hamiltonian rejected
    with pytest.raises(ValueError, match="not Hermitian"):
        ThermalDensityMatrix.from_hamiltonian(np.array([[1.0, 2.0], [0.0, 1.0]]), temperature=1.0)


def test_partition_function_and_log_sum_exp_stability():
    """Tests 6 & 7: Exact partition function and extreme-energy overflow/underflow safety."""
    # Large negative energies where direct exp(-beta * E) would overflow float64 (> e^709)
    huge_neg_energies = np.array([-2000.0, -1999.0, -1998.0])
    pf = PartitionFunctionEngine.calculate(huge_neg_energies, temperature=1.0)
    expected_log_z = 2000.0 + math.log(1.0 + math.exp(-1.0) + math.exp(-2.0))
    assert np.isclose(pf.log_partition_function, expected_log_z, rtol=1e-12)
    assert pf.overflow_detected is True
    assert math.isinf(pf.partition_function)

    # Shifted thermodynamics remain completely finite and exact even when Z overflows
    u_res = InternalEnergyAnalyzer.analyze(huge_neg_energies, temperature=1.0)
    s_res = ThermalEntropyAnalyzer.analyze(huge_neg_energies, temperature=1.0)
    cv_res = HeatCapacityAnalyzer.analyze(huge_neg_energies, temperature=1.0)
    assert np.isfinite(u_res.internal_energy)
    assert np.isfinite(s_res.thermal_entropy_direct)
    assert np.isfinite(cv_res.heat_capacity_fluctuation)


def test_thermodynamic_identities_and_fluctuation_relations():
    """Tests 8, 9, 10, 11, 12, 15: U, F, S, C_V, derivative agreement, and population normalization."""
    energies = [0.0, 1.0, 1.0, 2.5, 4.0]  # Includes degenerate level at E = 1.0
    t_val = 1.2

    u_res = InternalEnergyAnalyzer.analyze(energies, t_val, compare_derivative=True)
    f_res = FreeEnergyAnalyzer.analyze(energies, t_val)
    s_res = ThermalEntropyAnalyzer.analyze(energies, t_val)
    cv_res = HeatCapacityAnalyzer.analyze(energies, t_val, compare_numerical_derivative=True)
    pop_res = ThermalPopulationAnalyzer.analyze(energies, t_val)

    # U = <H> == -d(ln Z)/d(beta)
    assert u_res.method_discrepancy is not None and u_res.method_discrepancy < 1e-6

    # Helmholtz identity: F = U - T * S
    assert np.isclose(
        f_res.helmholtz_free_energy,
        u_res.internal_energy - t_val * s_res.thermal_entropy_direct,
        atol=1e-12
    )

    # Equivalent entropy formulations agree: -k_B Tr(rho ln rho) == k_B (ln Z + beta U)
    assert s_res.formulation_discrepancy < 1e-12

    # Heat capacity fluctuation relation == numerical dU/dT
    assert cv_res.method_discrepancy is not None and cv_res.method_discrepancy < 1e-5
    assert np.isclose(
        cv_res.heat_capacity_fluctuation,
        u_res.energy_variance / (t_val ** 2),
        rtol=1e-12
    )

    # Population normalization and degenerate level grouping
    assert pop_res.is_normalized is True
    assert len(pop_res.degenerate_levels) == 4
    assert pop_res.degenerate_levels[1].degeneracy == 2
    assert np.isclose(
        pop_res.degenerate_levels[1].total_level_probability,
        2.0 * pop_res.probabilities[1],
        atol=1e-12
    )


def test_harmonic_oscillator_analytical_and_truncation_convergence():
    """Test 13: Compare exact QHO thermodynamics against truncated eigenstate spectrum and SI units."""
    qho_model = QuantumOscillatorThermalModel(omega=1.0, hbar=1.0, unit_system="dimensionless")

    # Convergence as truncation size N increases at T = 2.0
    comp_small = qho_model.compare_with_truncated_numerical(temperature=2.0, num_states=6)
    comp_large = qho_model.compare_with_truncated_numerical(temperature=2.0, num_states=40)

    assert comp_large.internal_energy_error < comp_small.internal_energy_error
    assert comp_large.internal_energy_error < 1e-7
    assert comp_large.free_energy_error < 1e-7
    assert comp_large.entropy_error < 1e-7
    assert comp_large.heat_capacity_error < 1e-6

    # High-T equipartition limit: U -> k_B T and C_V -> k_B (= 1.0)
    high_t = qho_model.analytical_properties(temperature=1000.0)
    assert np.isclose(high_t["heat_capacity"], 1.0, rtol=1e-5)
    assert np.isclose(high_t["internal_energy"], 1000.0, rtol=1e-3)

    # Low-T zero-point limit: U -> hbar * omega / 2 = 0.5, C_V -> 0
    low_t = qho_model.analytical_properties(temperature=0.01)
    assert np.isclose(low_t["internal_energy"], 0.5, atol=1e-10)
    assert low_t["heat_capacity"] < 1e-10

    # SI units sanity check: C_V -> k_B_SI at high T
    qho_si = QuantumOscillatorThermalModel(omega=1e12, unit_system="si")
    si_high = qho_si.analytical_properties(temperature=1e5)
    assert np.isclose(si_high["heat_capacity"], KB_SI, rtol=1e-4)


def test_two_level_system_analytical_and_schottky_peak():
    """Test 14: Exact two-level thermodynamics and Schottky heat-capacity maximum."""
    tls = TwoLevelThermalSystem(e0=0.0, e1=2.0)
    t_peak = tls.schottky_peak_temperature

    rep_low = tls.solve(0.2 * t_peak)
    rep_peak = tls.solve(t_peak)
    rep_high = tls.solve(5.0 * t_peak)

    # Schottky peak is strictly larger than both lower-T and higher-T C_V
    assert rep_peak.heat_capacity > rep_low.heat_capacity
    assert rep_peak.heat_capacity > rep_high.heat_capacity
    # Universal two-level Schottky peak value: C_V_max ≈ 0.4392288 * k_B
    assert np.isclose(rep_peak.heat_capacity, 0.4392288, atol=1e-5)
    assert np.isclose(rep_peak.p0 + rep_peak.p1, 1.0, atol=1e-12)


def test_microcanonical_ensemble_validation():
    """Test 16: Energy-window selection, microcanonical density matrix, and Boltzmann entropy."""
    energies = [0.5, 1.0, 1.2, 1.4, 3.0]
    mc = MicrocanonicalEnsemble.build(energies, energy_center=1.2, window_width=0.5)

    assert mc.multiplicity == 3
    assert mc.selected_indices == [1, 2, 3]
    assert mc.density_matrix.is_valid is True
    assert np.isclose(mc.boltzmann_entropy, math.log(3.0), atol=1e-12)
    assert np.isclose(mc.mean_energy, 1.2, atol=1e-12)

    # Ensemble average of H equals mean_energy
    h_op = np.diag(energies).astype(np.complex128)
    assert np.isclose(MicrocanonicalEnsemble.ensemble_average(mc, h_op), mc.mean_energy, atol=1e-12)

    # Empty window must raise ValueError
    with pytest.raises(ValueError, match="No energy eigenstates"):
        MicrocanonicalEnsemble.build(energies, energy_center=10.0, window_width=0.5)


def test_grand_canonical_ensemble_validation():
    """Test 17: Single fermionic mode (N in {0, 1}) reproduces exact Fermi-Dirac <N> and Omega."""
    eps = 2.0
    mu = 1.2
    t_val = 0.8
    beta = 1.0 / t_val

    h_fock = np.diag([0.0, eps]).astype(np.complex128)
    n_fock = np.diag([0.0, 1.0]).astype(np.complex128)

    gc = GrandCanonicalEnsemble.from_operators(h_fock, n_fock, temperature=t_val, chemical_potential=mu)
    expected_n = QuantumStatisticsEngine.fermi_dirac(eps, temperature=t_val, chemical_potential=mu)
    expected_xi = 1.0 + math.exp(-beta * (eps - mu))
    expected_omega = -t_val * math.log(expected_xi)
    expected_var_n = expected_n * (1.0 - expected_n)

    assert gc.density_matrix.is_valid is True
    assert np.isclose(gc.grand_partition_function, expected_xi, rtol=1e-12)
    assert np.isclose(gc.grand_potential, expected_omega, rtol=1e-12)
    assert np.isclose(gc.mean_particle_number, expected_n, rtol=1e-12)
    assert np.isclose(gc.particle_number_variance, expected_var_n, rtol=1e-12)

    # Non-commuting H and N must be rejected
    h_noncomm = np.array([[0.0, 0.5], [0.5, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="must commute"):
        GrandCanonicalEnsemble.from_operators(h_noncomm, n_fock, temperature=1.0, chemical_potential=0.0)


def test_bose_einstein_and_fermi_dirac_distributions():
    """Tests 18 & 19: Bosonic and fermionic distributions, limits, and invalid parameter checks."""
    # Fermi-Dirac at E == mu is strictly 0.5 for any T > 0
    assert np.isclose(QuantumStatisticsEngine.fermi_dirac(2.0, temperature=1.5, chemical_potential=2.0), 0.5)
    # Fermi-Dirac at T = 0 is a step function
    fd_zero = QuantumStatisticsEngine.fermi_dirac(np.array([1.0, 2.0, 3.0]), temperature=0.0, chemical_potential=2.0)
    np.testing.assert_array_equal(fd_zero, [1.0, 0.5, 0.0])

    # Bose-Einstein rejects E <= mu
    with pytest.raises(ValueError, match="requires all energies E > chemical_potential"):
        QuantumStatisticsEngine.bose_einstein(1.0, temperature=1.0, chemical_potential=1.0)

    # Classical limit (beta * (E - mu) >> 1): n_B ≈ n_F ≈ n_MB
    e_high = 20.0
    n_b = QuantumStatisticsEngine.bose_einstein(e_high, temperature=1.0, chemical_potential=0.0)
    n_f = QuantumStatisticsEngine.fermi_dirac(e_high, temperature=1.0, chemical_potential=0.0)
    n_mb = QuantumStatisticsEngine.maxwell_boltzmann(e_high, temperature=1.0, chemical_potential=0.0)
    assert np.isclose(n_b, n_mb, rtol=1e-7)
    assert np.isclose(n_f, n_mb, rtol=1e-7)


def test_milestone_18_integration_coupled_system_and_json_report(tmp_path):
    """Test 20: Full integration with Milestone 16 CoupledSystem, Milestone 18 QIP, sweep & JSON report."""
    grid = SpatialGrid(x_min=-7.0, x_max=7.0, points=120, boundary_condition=BoundaryCondition.DIRICHLET)
    ho = HarmonicOscillator(mass=1.0, omega=1.0)
    t_sys = ThermalQuantumSystem.from_single_channel(grid, ho, num_eigenvalues=25, mass=1.0, hbar=1.0)

    # Compare numerical spatial QHO thermal energy against exact analytical QHO formula at T = 1.0
    qho_ref = QuantumOscillatorThermalModel(omega=1.0).analytical_properties(temperature=1.0)
    validator = ThermalValidationEngine()
    report = validator.validate_system(t_sys, temperature=1.0)

    assert report.validation_passed is True
    assert np.isclose(report.internal_energy, qho_ref["internal_energy"], rtol=2e-3)
    assert np.isclose(report.heat_capacity, qho_ref["heat_capacity"], rtol=5e-3)

    # Milestone 18 thermal state fidelity between T=1.0 and T=2.0 lies strictly in (0, 1)
    temp_comp = t_sys.compare_temperatures(1.0, 2.0)
    assert 0.0 < temp_comp["fidelity"] < 1.0
    assert temp_comp["trace_distance"] > 0.0

    # Temperature sweep monotonicity & consistency
    sweep = t_sys.temperature_sweep(t_min=0.2, t_max=3.0, num_points=10, scale="log")
    assert sweep.is_thermodynamically_consistent is True
    assert sweep.high_temperature_summary["purity"] < sweep.low_temperature_summary["purity"]

    # Milestone 16 CoupledQuantumSystem integration
    c_grid = SpatialGrid(x_min=0.0, x_max=math.pi, points=40, boundary_condition=BoundaryCondition.DIRICHLET)
    well = InfiniteSquareWell(width=math.pi, center=0.5 * math.pi)
    c_sys = CoupledQuantumSystem.from_channels(c_grid, [well, well], couplings={(0, 1): 0.25})
    t_coupled = ThermalQuantumSystem.from_coupled_system(c_sys, num_eigenvalues=8)
    coupled_qi = t_coupled.quantum_info_analysis(temperature=1.0)
    assert coupled_qi.entropy_consistency_error < 1e-10
    assert coupled_qi.purity < 1.0

    # JSON export verification
    out_file = tmp_path / "thermal_validation.json"
    saved = report.export_json(out_file)
    assert saved.exists()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed["validation_passed"] is True
    assert parsed["ensemble_type"] == "canonical"
    assert "quantum_info_metrics" in parsed
