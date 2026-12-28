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
    HydrogenAtom,
    HydrogenAtomEngine,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.radial import HarmonicOscillator3DRadial
from schrodinger.magnetic import ExternalMagneticField
from schrodinger.hydrogen import (
    HydrogenQuantumNumbers,
    HydrogenDegeneracyAnalyzer,
    HydrogenObservablesEngine,
    HydrogenProbabilityAnalyzer,
    orbital_letter
)
from schrodinger.hydrogen.visualization import HydrogenVisualizationEngine


def test_a_physical_foundation_reduced_mass_and_coulomb_singularity():
    """Category A: Reduced mass vs infinite mass, Bohr radius, Coulomb r=0 rejection, unit conversions."""
    h_red = HydrogenAtom(Z=1, unit_system="si", use_reduced_mass=True)
    h_inf = HydrogenAtom(Z=1, unit_system="si", use_reduced_mass=False)

    assert h_red.constants.reduced_mass_ratio < 1.0
    assert math.isclose(h_red.constants.reduced_mass_ratio, 0.9994556794, rel_tol=1e-7)
    assert h_inf.constants.reduced_mass_ratio == 1.0
    assert h_red.constants.bohr_radius_mu > h_inf.constants.bohr_radius_mu

    # Coulomb potential strictly rejects r = 0 (never silently replaced with a finite constant)
    with pytest.raises(InvalidPotentialError):
        h_red.potential.evaluate(0.0)
    assert h_red.potential.evaluate(h_inf.constants.bohr_radius_inf_si) < 0.0

    # Atomic vs SI ground-state consistency in eV
    h_au = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=True)
    assert math.isclose(h_au.energy(1, unit="ev"), h_red.energy(1, unit="ev"), rel_tol=1e-12)


def test_b_c_analytical_energies_ions_quantum_numbers_and_degeneracy():
    """Categories B & C: n=1,2,3 energies, Z=1,2,3 ions, degeneracy, valid/invalid quantum numbers."""
    h_inf = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=False)
    assert math.isclose(h_inf.energy(1, unit="hartree"), -0.5, rel_tol=1e-14)
    assert math.isclose(h_inf.energy(1, unit="ev"), -13.605693122994, rel_tol=1e-7)
    assert math.isclose(h_inf.energy(2, unit="hartree"), -0.125, rel_tol=1e-14)
    assert math.isclose(h_inf.energy(3, unit="hartree"), -0.5 / 9.0, rel_tol=1e-14)

    # Reduced-mass 1H differs cleanly from infinite-mass value (~ -13.5983 eV vs -13.6057 eV)
    h_red = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=True)
    cmp_mass = h_red.energy_engine.compare_reduced_vs_infinite_mass(n=1)
    assert math.isclose(cmp_mass["current_model_eV"], -13.598287, abs_tol=1e-4)
    assert cmp_mass["mass_shift_eV"] > 0.0

    # Hydrogen-like ions He+ (Z=2) and Li2+ (Z=3) scale as Z^2
    he_plus = HydrogenAtom(Z=2, unit_system="atomic", use_reduced_mass=False)
    li_2plus = HydrogenAtom(Z=3, unit_system="atomic", use_reduced_mass=False)
    assert math.isclose(he_plus.energy(1, unit="hartree"), -2.0, rel_tol=1e-14)
    assert math.isclose(li_2plus.energy(1, unit="hartree"), -4.5, rel_tol=1e-14)

    # Degeneracy g_n = n^2 (orbital) and 2*n^2 (with spin)
    for n_val in (1, 2, 3, 4):
        deg = HydrogenDegeneracyAnalyzer.shell_summary(n_val)
        assert deg.orbital_degeneracy == n_val ** 2
        assert deg.spin_orbital_degeneracy == 2 * (n_val ** 2)
        assert len(HydrogenDegeneracyAnalyzer.enumerate_states(n_val, include_spin=True)) == 2 * (n_val ** 2)

    # Spectroscopic notation & invalid quantum numbers
    assert [orbital_letter(l) for l in range(6)] == ["s", "p", "d", "f", "g", "h"]
    assert HydrogenQuantumNumbers(3, 2, -1).subshell_label == "3d"
    with pytest.raises(InvalidPhysicalParameterError):
        HydrogenQuantumNumbers(n=0, l=0, m_l=0)
    with pytest.raises(InvalidPhysicalParameterError):
        HydrogenQuantumNumbers(n=2, l=2, m_l=0)
    with pytest.raises(InvalidPhysicalParameterError):
        HydrogenQuantumNumbers(n=2, l=1, m_l=2)
    with pytest.raises(InvalidPhysicalParameterError):
        HydrogenQuantumNumbers(n=1, l=0, m_l=0, m_s=0)


def test_d_e_f_radial_wavefunctions_normalization_real_orbitals_and_probability():
    """Categories D, E, F: 1s, 2s, 2p, 3s, 3p, 3d exact formulas, norms, real orbitals, enclosed probabilities."""
    atom = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=False)
    r_test = np.array([0.0, 0.5, 1.0, 2.0, 5.0])

    # Exact textbook 1s, 2s, 2p closed forms (a_0 = 1, Z = 1)
    st_1s = atom.state(1, 0, 0)
    st_2s = atom.state(2, 0, 0)
    st_2p = atom.state(2, 1, 0)
    np.testing.assert_allclose(st_1s.radial_wavefunction(r_test), 2.0 * np.exp(-r_test), atol=1e-13)
    np.testing.assert_allclose(
        st_2s.radial_wavefunction(r_test),
        (1.0 / math.sqrt(2.0)) * (1.0 - 0.5 * r_test) * np.exp(-0.5 * r_test),
        atol=1e-13
    )
    np.testing.assert_allclose(
        st_2p.radial_wavefunction(r_test),
        (1.0 / (2.0 * math.sqrt(6.0))) * r_test * np.exp(-0.5 * r_test),
        atol=1e-13
    )

    # Full 3D normalization & radial node counts for 1s, 2s, 2p, 3s, 3p, 3d + high-n overflow stability (n=15)
    for n, l, m in ((1, 0, 0), (2, 0, 0), (2, 1, 1), (3, 0, 0), (3, 1, -1), (3, 2, 2), (15, 7, 3)):
        st = atom.state(n, l, m)
        norm_val, norm_err = st.verify_normalization()
        assert math.isclose(norm_val, 1.0, abs_tol=1e-8) and norm_err < 1e-8
        assert len(st.radial_wavefunction_obj.radial_nodes()) == (n - l - 1)

    # Real orbitals (2p_x, 2p_y, 2p_z, 3d_xy, 3d_z2, 3d_x2-y2) are real, normalized, and have expected nodal planes
    for lbl in ("1s", "2p_x", "2p_y", "2p_z", "3d_xy", "3d_xz", "3d_yz", "3d_x2-y2", "3d_z2"):
        orb = atom.real_orbital(lbl)
        nrm, err = orb.verify_normalization()
        assert math.isclose(nrm, 1.0, abs_tol=1e-8) and err < 1e-8
    assert abs(atom.real_orbital("2p_x").evaluate_cartesian(0.0, 1.5, 1.5)) < 1e-14
    assert abs(atom.real_orbital("3d_xy").evaluate_cartesian(0.0, 2.0, 1.0)) < 1e-14

    # Exact analytical 1s enclosed probability inside r = a_0: P(r <= 1) = 1 - 5*exp(-2)
    p_1s_a0 = st_1s.probability_inside(1.0)
    assert math.isclose(p_1s_a0, 1.0 - 5.0 * math.exp(-2.0), abs_tol=1e-10)
    # Most probable radius for 1s = 1.0 a_0, for 2p = 4.0 a_0
    assert math.isclose(st_1s.radial_probability_report().most_probable_radius, 1.0, abs_tol=1e-10)
    assert math.isclose(st_2p.radial_probability_report().most_probable_radius, 4.0, abs_tol=1e-10)


def test_g_numerical_verification_convergence_and_finite_domain():
    """Category G: Numerical vs analytical energies, wavefunction overlap, grid refinement, finite-domain check."""
    atom = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=True)

    # 1s and 2p comparison against Milestone 30 P2 FEM radial solver
    cmp_1s = atom.state(1, 0, 0).compare_numerical(r_max=30.0, num_points=80, discretization="fem", fem_order=2)
    cmp_2p = atom.state(2, 1, 0).compare_numerical(r_max=45.0, num_points=90, discretization="fem", fem_order=2)
    assert cmp_1s.rel_energy_error < 1e-4 and cmp_1s.wavefunction_overlap > 0.9999
    assert cmp_2p.rel_energy_error < 1e-4 and cmp_2p.wavefunction_overlap > 0.9999
    assert math.isclose(cmp_1s.numerical_norm, 1.0, abs_tol=1e-10)

    # Multi-resolution convergence study improves monotonically as N increases
    conv = atom.convergence_study(n=2, l=0, point_counts=(25, 45, 75), r_max=45.0, discretization="fem", fem_order=2)
    assert conv.monotone_energy_improvement is True
    assert conv.final_rel_energy_error < 1e-4

    # Finite-domain truncation effect: very small r_max = 3.0 compresses 1s energy above exact E_1
    cmp_small = atom.state(1, 0, 0).compare_numerical(r_max=3.0, num_points=50)
    assert cmp_small.numerical_energy > cmp_small.analytical_energy
    assert cmp_small.finite_domain_tail_probability > 0.05


def test_h_observables_virial_theorem_and_divergent_guards():
    """Category H: <r>, <r^2>, <1/r>, <1/r^2>, <1/r^3>, Virial theorem, strict divergence guard for l=0."""
    atom = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=False)

    # 1s: <r> = 1.5, <r^2> = 3.0, <1/r> = 1.0, <1/r^2> = 2.0, <1/r^3> DIVERGES
    obs_1s = atom.state(1, 0, 0).observables(verify_with_quadrature=True)
    assert math.isclose(obs_1s.expectation_r, 1.5, rel_tol=1e-12)
    assert math.isclose(obs_1s.expectation_r2, 3.0, rel_tol=1e-12)
    assert math.isclose(obs_1s.expectation_inv_r, 1.0, rel_tol=1e-12)
    assert math.isclose(obs_1s.expectation_inv_r2, 2.0, rel_tol=1e-12)
    assert obs_1s.inv_r3_divergent is True and obs_1s.expectation_inv_r3 is None
    assert obs_1s.virial_residual < 1e-13
    assert obs_1s.numerical_r_error < 1e-8 and obs_1s.numerical_inv_r_error < 1e-8

    # Direct divergent moment calls must raise explicitly (never silently return finite values)
    with pytest.raises(InvalidPhysicalParameterError):
        HydrogenObservablesEngine.expectation_inv_r3(HydrogenQuantumNumbers(1, 0, 0), atom.constants)
    with pytest.raises(InvalidPhysicalParameterError):
        HydrogenObservablesEngine.radial_moment_numerical(atom.state(1, 0, 0).radial_wavefunction_obj, -3.0)

    # 2p: <r> = 5.0, <1/r^3> = 1/24 (finite since l = 1)
    obs_2p = atom.state(2, 1, 1).observables(verify_with_quadrature=True)
    assert math.isclose(obs_2p.expectation_r, 5.0, rel_tol=1e-12)
    assert obs_2p.inv_r3_divergent is False
    assert math.isclose(obs_2p.expectation_inv_r3, 1.0 / 24.0, rel_tol=1e-12)
    assert obs_2p.virial_residual < 1e-13


def test_i_magnetic_integration_visualization_and_backward_compatibility(tmp_path):
    """Category I + Visualization + Export + Backward compatibility + v1.8.0 version check."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    atom_si = HydrogenAtom(Z=1, unit_system="si", use_reduced_mass=True)
    st_2p = atom_si.state(2, 1, 1, m_s="1/2")

    # Zero-field limit -> zero Zeeman shift
    z0 = st_2p.zeeman_analysis(ExternalMagneticField.zero())
    assert abs(z0.zeeman_shift_uncoupled) == 0.0
    assert math.isclose(z0.shifted_energy, st_2p.energy("native"), rel_tol=1e-14)

    # 1 T field along +z: |2p, m_l=+1, m_s=+1/2> shifts up by mu_B * (1 + g_s/2) * 1 T
    z1 = st_2p.zeeman_analysis(1.0)
    expected_shift = z1.magnetic_constants.bohr_magneton * (1.0 + 0.5 * z1.magnetic_constants.g_s) * 1.0
    assert math.isclose(z1.zeeman_shift_uncoupled, expected_shift, rel_tol=1e-12)

    # Visualization + Export
    atom_au = HydrogenAtomEngine.create(Z=1, unit_system="atomic")
    viz = HydrogenVisualizationEngine()
    try:
        f1, _ = viz.plot_energy_levels(atom_au.constants, n_max=4, backend="matplotlib")
        f2, _ = viz.plot_radial_wavefunctions([atom_au.state(1, 0, 0).orbital, atom_au.state(2, 1, 0).orbital], backend="matplotlib")
        f3, _ = viz.plot_radial_probability([atom_au.state(1, 0, 0).orbital], shade_interval=(0.0, 1.0), backend="matplotlib")
        f4, _ = viz.plot_orbital_2d_slice(atom_au.real_orbital("2p_x"), plane="xz", grid_n=35, backend="matplotlib")
        f5, _ = viz.plot_angular_distribution(atom_au.real_orbital("3d_z2"), n_theta=20, n_phi=30, backend="matplotlib")
        f6, _ = viz.plot_orbital_3d_isosurface(atom_au.state(2, 1, 0).orbital, grid_n=14, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4, f5, f6))
        out_png = viz.export_figure(f3, tmp_path / "hydrogen_1s_prob.png")
        assert out_png.exists() and out_png.stat().st_size > 0
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility across Milestones 1-32
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45).energies[0] - 1.5) < 1e-3
    sp_ops = QuantumSpinEngine.spin_system("1/2")
    assert QuantumSpinEngine.algebra.validate_algebra(sp_ops.S_x, sp_ops.S_y, sp_ops.S_z, sp_ops.S_squared).passed
    assert len(MagneticZeemanEngine.solve_spin_zeeman(1.0).energies) == 2
