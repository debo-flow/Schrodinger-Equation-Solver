import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    RadialQuantumEngine,
    QuantumSpinEngine,
    MagneticZeemanEngine,
    InvalidPhysicalParameterError,
    ResourceLimitError
)
from schrodinger.radial import HarmonicOscillator3DRadial
from schrodinger.spin import QuantumSpinState
from schrodinger.magnetic import (
    get_magnetic_constants,
    joules_to_ev,
    ev_to_joules,
    energy_to_frequency_hz,
    ExternalMagneticField,
    OrbitalMagneticMoment,
    SpinMagneticMoment,
    TotalMagneticMoment,
    ZeemanHamiltonianConfig,
    ZeemanHamiltonianBuilder,
    lande_g_factor,
    WeakFieldZeemanAnalyzer,
    StrongFieldZeemanAnalyzer,
    IntermediateFieldSolver,
    MagneticFieldSweepConfig,
    MagneticFieldSweepEngine,
    Polarization,
    DipoleTransitionAnalyzer
)
from schrodinger.magnetic.visualization import ZeemanVisualizationEngine


def test_a_physical_constants_and_units():
    """Category A: CODATA SI Bohr magneton, electron g-factor, and unit consistency."""
    c_si = get_magnetic_constants("si")
    mu_b_derived = (c_si.elementary_charge * c_si.hbar) / (2.0 * c_si.electron_mass)
    assert math.isclose(c_si.bohr_magneton, mu_b_derived, rel_tol=1e-10)
    assert math.isclose(c_si.bohr_magneton, 9.2740100783e-24, rel_tol=1e-6)
    assert math.isclose(c_si.g_s, 2.00231930436, rel_tol=1e-8)
    assert math.isclose(joules_to_ev(ev_to_joules(1.5)), 1.5, rel_tol=1e-14)

    c_at = get_magnetic_constants("atomic")
    assert c_at.hbar == 1.0 and c_at.bohr_magneton == 0.5
    c_dim = get_magnetic_constants("dimensionless")
    assert c_dim.hbar == 1.0 and c_dim.bohr_magneton == 1.0


def test_b_magnetic_moments_and_electron_sign_convention():
    """Category B: Orbital and spin magnetic moments with negative electron charge sign."""
    c = get_magnetic_constants("si", g_s=2.0)

    # Orbital l = 1: mu_Lz |1, +1> = -mu_B |1, +1> (antiparallel to L_z)
    orb = OrbitalMagneticMoment(l=1, constants=c)
    assert math.isclose(orb.z_eigenvalue(1), -c.bohr_magneton, rel_tol=1e-14)
    assert math.isclose(orb.z_eigenvalue(-1), +c.bohr_magneton, rel_tol=1e-14)
    assert math.isclose(orb.magnitude, c.bohr_magneton * math.sqrt(2.0), rel_tol=1e-14)
    st_1p = orb.orbital_ops.basis_state(1)
    np.testing.assert_allclose(orb.expectation_vector(st_1p), [0.0, 0.0, -c.bohr_magneton], atol=1e-35)

    # Spin s = 1/2: mu_Sz |up> = -0.5 * g_s * mu_B < 0, mu_Sz |down> = +0.5 * g_s * mu_B > 0
    sp = SpinMagneticMoment(s="1/2", constants=c)
    assert sp.spin_up_z_moment() < 0.0 and sp.spin_down_z_moment() > 0.0
    assert math.isclose(sp.spin_up_z_moment(), -c.bohr_magneton, rel_tol=1e-14)
    assert math.isclose(sp.spin_down_z_moment(), +c.bohr_magneton, rel_tol=1e-14)
    assert math.isclose(sp.magnitude, 2.0 * c.bohr_magneton * math.sqrt(0.75), rel_tol=1e-14)

    # Total magnetic moment L=1, S=1/2 in uncoupled state |1, +1>(x)|up> -> -2*mu_B
    tot = TotalMagneticMoment(l=1, s="1/2", constants=c)
    st_max = tot.combined.uncoupled_state(1, "1/2")
    np.testing.assert_allclose(tot.expectation_vector(st_max), [0.0, 0.0, -2.0 * c.bohr_magneton], atol=1e-35)


def test_c_external_magnetic_field_validation_and_geometry():
    """Category C: Magnitude, direction, spherical angles, and invalid input rejection."""
    b = ExternalMagneticField((3.0, 4.0, 0.0))
    assert math.isclose(b.magnitude, 5.0, abs_tol=1e-14)
    np.testing.assert_allclose(b.direction, [0.6, 0.8, 0.0], atol=1e-14)
    assert not b.is_along_z()

    b_sph = ExternalMagneticField.from_spherical(2.0, theta=math.pi / 3.0, phi=math.pi / 4.0)
    assert math.isclose(b_sph.magnitude, 2.0, abs_tol=1e-14)
    th, ph = b_sph.spherical_orientation
    assert math.isclose(th, math.pi / 3.0, abs_tol=1e-13)
    assert math.isclose(ph, math.pi / 4.0, abs_tol=1e-13)

    with pytest.raises(InvalidPhysicalParameterError):
        ExternalMagneticField((1.0, 2.0))  # Wrong dimension
    with pytest.raises(InvalidPhysicalParameterError):
        ExternalMagneticField((1.0, float("nan"), 0.0))
    with pytest.raises(InvalidPhysicalParameterError):
        _ = ExternalMagneticField.zero().direction


def test_d_zeeman_hamiltonians_hermiticity_and_zero_field():
    """Category D: Orbital, spin, combined Zeeman Hamiltonians, Hermiticity, rotation invariance, B=0 limit."""
    c = get_magnetic_constants("si")
    b_zero = ExternalMagneticField.zero()
    b_tilt = ExternalMagneticField.from_magnitude_and_direction(2.5, (1.0, -2.0, 2.0))
    b_z = ExternalMagneticField.along_z(2.5)

    # Zero-field limit -> identically zero Hamiltonian
    hz_0 = ZeemanHamiltonianBuilder.combined_zeeman(l=1, s="1/2", field=b_zero, constants=c)
    assert np.max(np.abs(hz_0.to_dense())) == 0.0

    # Spin-1/2 Zeeman along tilted direction has identical eigenvalues +-0.5 * g_s * mu_B * |B|
    hs_tilt = ZeemanHamiltonianBuilder.spin_zeeman(s="1/2", field=b_tilt, constants=c)
    assert hs_tilt.hermiticity_error < 1e-14
    res_s = hs_tilt.solve()
    expected_s = np.array([-0.5 * c.g_s * c.bohr_magneton * 2.5, +0.5 * c.g_s * c.bohr_magneton * 2.5])
    np.testing.assert_allclose(res_s.energies, expected_s, rtol=1e-12)

    # Orbital-only l=1 eigenvalues = {-mu_B |B|, 0, +mu_B |B|} regardless of B orientation
    ho_tilt = ZeemanHamiltonianBuilder.orbital_zeeman(l=1, field=b_tilt, constants=c)
    res_o = ho_tilt.solve()
    np.testing.assert_allclose(res_o.energies, [-c.bohr_magneton * 2.5, 0.0, c.bohr_magneton * 2.5], rtol=1e-12)

    # Combined Zeeman spectrum is rotationally invariant between b_tilt and b_z of same |B|
    hc_tilt = ZeemanHamiltonianBuilder.combined_zeeman(l=1, s="1/2", field=b_tilt, constants=c).solve()
    hc_z = ZeemanHamiltonianBuilder.combined_zeeman(l=1, s="1/2", field=b_z, constants=c).solve()
    np.testing.assert_allclose(hc_tilt.energies, hc_z.energies, rtol=1e-12)


def test_e_f_g_weak_strong_and_intermediate_regimes():
    """Categories E, F, G: Landé g_J, weak/strong analytical agreement, exact intermediate-field formula."""
    # Exact textbook Landé g-factors (g_l = 1, g_s = 2)
    assert math.isclose(lande_g_factor(0, "1/2", "1/2", g_s=2.0), 2.0, abs_tol=1e-14)        # 2S_{1/2}
    assert math.isclose(lande_g_factor(1, "1/2", "1/2", g_s=2.0), 2.0 / 3.0, abs_tol=1e-14)  # 2P_{1/2}
    assert math.isclose(lande_g_factor(1, "1/2", "3/2", g_s=2.0), 4.0 / 3.0, abs_tol=1e-14)  # 2P_{3/2}
    assert math.isclose(lande_g_factor(2, "1/2", "3/2", g_s=2.0), 4.0 / 5.0, abs_tol=1e-14)  # 2D_{3/2}
    assert lande_g_factor(1, 1, 0, g_s=2.0) == 0.0                                            # J = 0 special case

    c = get_magnetic_constants("dimensionless", g_s=2.0, g_l=1.0)
    xi = 1.0

    # Weak-field regime: B = 0.005 << xi = 1.0 -> analytical weak-field matches exact numerical to O((B/xi)^2)
    res_weak_an = WeakFieldZeemanAnalyzer.analyze(l=1, s="1/2", field=0.005, spin_orbit_coupling=xi, constants=c)
    res_weak_num = IntermediateFieldSolver.solve(l=1, s="1/2", field=0.005, spin_orbit_coupling=xi, constants=c)
    assert res_weak_an.is_within_weak_regime is True
    np.testing.assert_allclose(res_weak_num.energies, res_weak_an.energies, atol=1e-4)

    # Strong-field regime: B = 50.0 >> xi = 1.0 -> analytical strong-field (with 1st-order SO) matches numerical
    res_str_an = StrongFieldZeemanAnalyzer.analyze(l=1, s="1/2", field=50.0, spin_orbit_coupling=xi, constants=c)
    res_str_num = IntermediateFieldSolver.solve(l=1, s="1/2", field=50.0, spin_orbit_coupling=xi, constants=c)
    assert res_str_an.is_within_strong_regime is True
    np.testing.assert_allclose(res_str_num.energies, res_str_an.energies, atol=2e-2)

    # Exact intermediate-field analytical benchmark for L=1, S=1/2 at B = 1.0, xi = 1.0 (g_s = 2):
    # Six exact eigenvalues:
    #   m_j = +3/2:  xi/2 + 2*B       =  2.5
    #   m_j = -3/2:  xi/2 - 2*B       = -1.5
    #   m_j = +1/2:  0.5*(B - xi/2) +- 0.5*sqrt((B + xi/2)^2 + 2*xi^2)
    #   m_j = -1/2:  0.5*(-B - xi/2) +- 0.5*sqrt((-B + xi/2)^2 + 2*xi^2)
    b_mid = 1.0
    disc_p = math.sqrt((b_mid + 0.5 * xi) ** 2 + 2.0 * xi * xi)
    disc_m = math.sqrt((-b_mid + 0.5 * xi) ** 2 + 2.0 * xi * xi)
    exact_mid = np.sort([
        0.5 * xi + 2.0 * b_mid,
        0.5 * xi - 2.0 * b_mid,
        0.5 * (b_mid - 0.5 * xi) + 0.5 * disc_p,
        0.5 * (b_mid - 0.5 * xi) - 0.5 * disc_p,
        0.5 * (-b_mid - 0.5 * xi) + 0.5 * disc_m,
        0.5 * (-b_mid - 0.5 * xi) - 0.5 * disc_m
    ])
    res_mid = IntermediateFieldSolver.solve(l=1, s="1/2", field=b_mid, spin_orbit_coupling=xi, constants=c)
    np.testing.assert_allclose(res_mid.energies, exact_mid, atol=1e-12)
    assert res_mid.max_residual < 1e-12
    assert res_mid.hermiticity_error < 1e-13

    # Weak-field analyzer flags warning when invoked far outside weak regime
    res_bad_weak = WeakFieldZeemanAnalyzer.analyze(l=1, s="1/2", field=5.0, spin_orbit_coupling=xi, constants=c)
    assert res_bad_weak.is_within_weak_regime is False and len(res_bad_weak.warnings) > 0


def test_h_spectral_transitions_and_selection_rules():
    """Category H: Dipole transitions 2P -> 2S (anomalous 10-line pattern & normal Zeeman triplet)."""
    c = get_magnetic_constants("dimensionless", g_s=2.0, g_l=1.0)
    b = ExternalMagneticField.along_z(0.02, unit_label=c.field_unit_label)

    # 2P (L=1, S=1/2, E_0 = 10, xi = 1.0) -> 2S (L=0, S=1/2, E_0 = 0, xi = 0)
    p_res = IntermediateFieldSolver.solve(l=1, s="1/2", field=b, spin_orbit_coupling=1.0, unperturbed_energy=10.0, constants=c)
    s_res = IntermediateFieldSolver.solve(l=0, s="1/2", field=b, spin_orbit_coupling=0.0, unperturbed_energy=0.0, constants=c)
    spec = DipoleTransitionAnalyzer.analyze_between_results(p_res, s_res, constants=c)

    # Sodium D-line structure in weak magnetic field:
    # D1 (2P_{1/2} -> 2S_{1/2}): 4 active lines; D2 (2P_{3/2} -> 2S_{1/2}): 6 active lines -> 10 total active lines!
    assert len(spec.active_transitions) == 10
    assert len(spec.by_polarization(Polarization.PI)) == 4
    assert len(spec.by_polarization(Polarization.SIGMA_PLUS)) == 3
    assert len(spec.by_polarization(Polarization.SIGMA_MINUS)) == 3

    # Exact frequency consistency nu = |Delta E| / h
    for tr in spec.active_transitions:
        assert math.isclose(tr.frequency, energy_to_frequency_hz(tr.delta_energy, c), rel_tol=1e-14)
        assert tr.selection_rule_allowed and tr.has_nonzero_intensity

    # Parity-forbidden L=1 -> L=1 transition yields zero active electric-dipole lines
    forb = DipoleTransitionAnalyzer.analyze_between_results(p_res, p_res, constants=c)
    assert len(forb.active_transitions) == 0


def test_i_field_sweeps_tracking_visualization_and_backward_compatibility(tmp_path):
    """Category I + Visualization + Export + Backward compatibility + v1.7.0 version check."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Linear sweep across weak -> intermediate -> strong transition (L=1, S=1/2)
    sw1 = MagneticZeemanEngine.run_sweep(
        b_start=0.0, b_end=4.0, num_points=41,
        model="combined", l=1, s="1/2", spin_orbit_coupling=1.0,
        unit_system="dimensionless", g_s=2.0
    )
    sw2 = MagneticZeemanEngine.run_sweep(
        b_start=0.0, b_end=4.0, num_points=41,
        model="combined", l=1, s="1/2", spin_orbit_coupling=1.0,
        unit_system="dimensionless", g_s=2.0
    )
    np.testing.assert_array_equal(sw1.energies, sw2.energies)  # Strictly reproducible
    assert sw1.energies.shape == (41, 6)
    assert sw1.max_residual < 1e-11
    assert sw1.coupled_compositions is not None

    # Logarithmic sweep validation
    sw_log = MagneticZeemanEngine.run_sweep(
        b_start=1e-3, b_end=10.0, num_points=25,
        model="spin", s="1/2", spacing="log", unit_system="si"
    )
    assert sw_log.energies.shape == (25, 2)
    with pytest.raises(InvalidPhysicalParameterError):
        MagneticFieldSweepConfig(b_start=0.0, b_end=1.0, num_points=10, spacing="log")
    with pytest.raises(ResourceLimitError):
        MagneticFieldSweepConfig(b_start=0.0, b_end=1.0, num_points=5000, max_points=500)

    # Visualization + Export
    viz = ZeemanVisualizationEngine()
    mid_res = MagneticZeemanEngine.solve_intermediate(1, "1/2", 1.0, 1.0, unit_system="dimensionless", g_s=2.0)
    s_res = MagneticZeemanEngine.solve_intermediate(0, "1/2", 1.0, 0.0, unit_system="dimensionless", g_s=2.0)
    trans = DipoleTransitionAnalyzer.analyze_between_results(mid_res, s_res)
    try:
        f1, _ = viz.plot_field_sweep(sw1, backend="matplotlib")
        f2, _ = viz.plot_regime_splitting(mid_res, backend="matplotlib")
        f3, _ = viz.plot_transition_spectrum(trans, backend="matplotlib")
        f4, _ = viz.plot_state_composition(sw1, branch_index=0, basis="coupled", backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4))
        out_png = viz.export_figure(f1, tmp_path / "zeeman_sweep.png")
        assert out_png.exists() and out_png.stat().st_size > 0
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility: v1.0-v1.6 APIs remain intact
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45).energies[0] - 1.5) < 1e-3
    sp_ops = QuantumSpinEngine.spin_system("1/2")
    assert QuantumSpinEngine.algebra.validate_algebra(sp_ops.S_x, sp_ops.S_y, sp_ops.S_z, sp_ops.S_squared).passed
