from fractions import Fraction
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
    FineStructureEngine,
    InvalidPhysicalParameterError
)
from schrodinger.radial import HarmonicOscillator3DRadial
from schrodinger.spin import StateAnalyzer
from schrodinger.fine_structure import (
    FINE_STRUCTURE_ALPHA,
    FineStructureQuantumNumbers,
    TotalAngularMomentumCoupling,
    SpinOrbitInteraction,
    RelativisticKineticCorrection,
    DarwinCorrection
)
from schrodinger.fine_structure.visualization import FineStructureVisualizationEngine


def test_a_total_angular_momentum_and_clebsch_gordan():
    """Category A: j validation (l=0 -> j=1/2 only), coupled basis, CG consistency, J^2 eigenvalues."""
    qn_1s = FineStructureQuantumNumbers(1, 0, "1/2", "1/2")
    assert qn_1s.spectroscopic_label == "1s_1/2"
    assert qn_1s.l_dot_s_eigenvalue_hbar2 == 0.0

    # l = 0 rejects j = 3/2
    with pytest.raises(InvalidPhysicalParameterError):
        FineStructureQuantumNumbers(1, 0, "3/2")
    # l = 1 rejects j = 5/2 and |m_j| > j
    with pytest.raises(InvalidPhysicalParameterError):
        FineStructureQuantumNumbers(2, 1, "5/2")
    with pytest.raises(InvalidPhysicalParameterError):
        FineStructureQuantumNumbers(2, 1, "1/2", "3/2")

    cpl = TotalAngularMomentumCoupling(l=1, hbar=1.0)
    assert cpl.allowed_j == (Fraction(3, 2), Fraction(1, 2))
    ok_id, err_id = cpl.verify_l_dot_s_identity()
    assert ok_id and err_id < 1e-13

    st_32 = cpl.coupled_state("3/2", "1/2", representation="uncoupled")
    st_12 = cpl.coupled_state("1/2", "1/2", representation="uncoupled")
    assert StateAnalyzer.verify_eigenstate(st_32, cpl.J_squared, expected_eigenvalue=3.75)[0]
    assert StateAnalyzer.verify_eigenstate(st_12, cpl.J_squared, expected_eigenvalue=0.75)[0]
    assert StateAnalyzer.verify_eigenstate(st_32, cpl.L_dot_S, expected_eigenvalue=0.5)[0]
    assert StateAnalyzer.verify_eigenstate(st_12, cpl.L_dot_S, expected_eigenvalue=-1.0)[0]


def test_b_c_d_individual_terms_spin_orbit_relativistic_darwin():
    """Categories B, C, D: Spin-orbit (l=0 vanishes), Relativistic quadrature check, Darwin (s-states only)."""
    eng = FineStructureEngine(Z=1, unit_system="atomic", use_reduced_mass=False)

    # 1. Spin-orbit vanishes identically for l = 0 and keeps expectation_inv_r3 = None (never hides divergence)
    so_1s = SpinOrbitInteraction.first_order_shift(FineStructureQuantumNumbers(1, 0, "1/2"), eng.constants)
    assert so_1s.vanishes_for_l0 is True and so_1s.energy_shift == 0.0 and so_1s.expectation_inv_r3 is None

    # 2p_3/2 vs 2p_1/2 spin-orbit ratio is exactly +1 : -2 (sum of (2j+1)*Delta E_SO == 0, center of gravity preserved)
    so_2p32 = SpinOrbitInteraction.first_order_shift(FineStructureQuantumNumbers(2, 1, "3/2"), eng.constants)
    so_2p12 = SpinOrbitInteraction.first_order_shift(FineStructureQuantumNumbers(2, 1, "1/2"), eng.constants)
    assert math.isclose(4.0 * so_2p32.energy_shift + 2.0 * so_2p12.energy_shift, 0.0, abs_tol=1e-18)
    assert math.isclose(so_2p32.energy_shift / so_2p12.energy_shift, -0.5, rel_tol=1e-13)

    # 2. Relativistic kinetic term matches adaptive quadrature of -<(E_n - V)^2> / (2 mu c^2)
    for n, l, j in ((1, 0, "1/2"), (2, 0, "1/2"), (2, 1, "3/2"), (3, 2, "5/2")):
        rel = RelativisticKineticCorrection.evaluate(
            FineStructureQuantumNumbers(n, l, j), eng.constants, verify_with_quadrature=True
        )
        assert rel.energy_shift < 0.0
        assert rel.relative_quadrature_error is not None and rel.relative_quadrature_error < 1e-8

    # 3. Darwin term is positive for l = 0 and vanishes identically for l > 0
    dar_1s = DarwinCorrection.evaluate(FineStructureQuantumNumbers(1, 0, "1/2"), eng.constants)
    dar_2s = DarwinCorrection.evaluate(FineStructureQuantumNumbers(2, 0, "1/2"), eng.constants)
    dar_2p = DarwinCorrection.evaluate(FineStructureQuantumNumbers(2, 1, "1/2"), eng.constants)
    assert dar_1s.energy_shift > 0.0 and not dar_1s.vanishes_for_l_gt_0
    assert math.isclose(dar_1s.energy_shift / dar_2s.energy_shift, 8.0, rel_tol=1e-13)
    assert dar_2p.vanishes_for_l_gt_0 is True and dar_2p.energy_shift == 0.0


def test_e_fine_structure_benchmarks_degeneracy_ions_and_alpha_zero_limit():
    """Category E: 1s, n=2 (2p_3/2 - 2p_1/2 ~ 10.97 GHz, 2s_1/2 == 2p_1/2), n=3, He+/Li2+, alpha -> 0 limit."""
    eng_h = FineStructureEngine(Z=1, unit_system="atomic", use_reduced_mass=True)

    # 1s ground state: Delta E_1,1/2 = -(1/8) * mu_r * alpha^2 Ha (~ -1.81e-4 eV)
    st_1s = eng_h.state(1, 0, "1/2")
    assert st_1s.decomposition_consistency_error < 1e-13
    expected_1s_ha = -0.125 * eng_h.constants.hydrogen.reduced_mass_ratio * (FINE_STRUCTURE_ALPHA ** 2)
    assert math.isclose(st_1s.combined_formula_shift, expected_1s_ha, rel_tol=1e-13)

    # n = 2 shell: 2s_1/2 and 2p_1/2 are strictly degenerate in ideal Dirac fine structure
    # and 2p_3/2 - 2p_1/2 splitting is ~ 45.3 ueV (~ 10.963 GHz for reduced-mass H)
    sh2 = eng_h.shell(2)
    assert len(sh2.j_level_groups) == 2
    st_2s12 = eng_h.state(2, 0, "1/2")
    st_2p12 = eng_h.state(2, 1, "1/2")
    st_2p32 = eng_h.state(2, 1, "3/2")
    assert math.isclose(st_2s12.corrected_energy, st_2p12.corrected_energy, rel_tol=1e-15)
    assert st_2p32.corrected_energy > st_2p12.corrected_energy
    split_2p = eng_h.splitting(2, 1, "1/2", 2, 1, "3/2")
    assert math.isclose(split_2p["frequency_GHz"], 10.963, rel_tol=2e-3)
    assert math.isclose(split_2p["delta_E_eV"] * 1e6, 45.34, rel_tol=2e-3)

    # n = 3 shell: 3 distinct j-levels (j = 1/2, 3/2, 5/2) with total degeneracy 2*3^2 = 18
    sh3 = eng_h.shell(3)
    assert len(sh3.j_level_groups) == 3
    assert sum(g[3] for g in sh3.j_level_groups) == 18

    # Z^4 scaling for He+ (Z=2) and Li2+ (Z=3) under infinite nuclear mass
    eng_z1 = FineStructureEngine(Z=1, use_reduced_mass=False)
    eng_z2 = FineStructureEngine(Z=2, use_reduced_mass=False)
    eng_z3 = FineStructureEngine(Z=3, use_reduced_mass=False)
    assert math.isclose(eng_z2.shell(2).max_shell_splitting / eng_z1.shell(2).max_shell_splitting, 16.0, rel_tol=1e-12)
    assert math.isclose(eng_z3.shell(2).max_shell_splitting / eng_z1.shell(2).max_shell_splitting, 81.0, rel_tol=1e-12)

    # SI vs atomic unit consistency
    eng_si = FineStructureEngine(Z=1, unit_system="si", use_reduced_mass=True)
    assert math.isclose(eng_si.state(2, 1, "3/2").total_shift_ev, st_2p32.total_shift_ev, rel_tol=1e-10)

    # Non-relativistic limit: alpha -> 0 recovers exact E_n
    eng_nr = FineStructureEngine(Z=1, unit_system="atomic", alpha_override=0.0)
    st_nr = eng_nr.state(2, 1, "3/2")
    assert st_nr.total_fine_structure_shift == 0.0
    assert st_nr.corrected_energy == st_nr.non_relativistic_energy


def test_f_g_perturbation_numerical_convergence_zeeman_viz_and_compat(tmp_path):
    """Categories F & G: Degenerate perturbation, numerical FEM convergence, Zeeman bridge, viz, backward compat."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    atom = HydrogenAtom(Z=1, unit_system="atomic", use_reduced_mass=True)
    eng = FineStructureEngine.from_hydrogen_atom(atom)

    # Full 2*n^2 = 8 degenerate perturbation matrix for n = 2 matches analytical E_{2, j}
    deg_n2 = eng.solve_degenerate_shell(2)
    assert deg_n2.dimension == 8
    assert deg_n2.hermiticity_error < 1e-13
    assert deg_n2.max_residual < 1e-12
    assert deg_n2.max_analytical_discrepancy < 1e-12

    # Numerical radial FEM comparison & multi-resolution convergence for 2p_3/2 and 1s_1/2
    conv_2p = eng.convergence_study(n=2, l=1, j="3/2", point_counts=(35, 70), r_max=45.0)
    assert conv_2p[1].total_shift_rel_error <= conv_2p[0].total_shift_rel_error
    assert conv_2p[1].total_shift_rel_error < 1e-2

    cmp_1s = eng.compare_numerical(n=1, l=0, j="1/2", r_max=30.0, num_points=90)
    assert cmp_1s.numerical_so_shift == 0.0 and cmp_1s.numerical_inv_r3 is None
    assert cmp_1s.total_shift_rel_error < 2e-2

    # Zeeman integration: at B = 0, eigenvalues equal exact fine-structure energies E_{2, 1/2} and E_{2, 3/2}
    eng_si = FineStructureEngine(Z=1, unit_system="si", use_reduced_mass=True)
    z_zero = eng_si.zeeman_subshell(n=2, l=1, field=0.0)
    assert z_zero.coupling_regime == "zero_field_fine_structure"
    e_2p12_si = eng_si.state(2, 1, "1/2").corrected_energy
    e_2p32_si = eng_si.state(2, 1, "3/2").corrected_energy
    expected_b0 = np.array([e_2p12_si, e_2p12_si, e_2p32_si, e_2p32_si, e_2p32_si, e_2p32_si])
    np.testing.assert_allclose(z_zero.intermediate_result.energies, expected_b0, rtol=1e-12)

    # Weak field (0.01 T << ~0.39 T crossover for H 2p) matches weak-field Landé shifts
    z_weak = eng_si.zeeman_subshell(n=2, l=1, field=0.01)
    assert z_weak.coupling_regime == "weak_field_zeeman"
    np.testing.assert_allclose(
        z_weak.intermediate_result.energies - e_2p12_si,
        z_weak.weak_field_result.energies - e_2p12_si,
        rtol=5e-2
    )

    # Field sweep + Visualization + Export
    sw = eng_si.zeeman_sweep(n=2, l=1, b_start=0.0, b_end=1.5, num_points=25)
    assert sw.energies.shape == (25, 6)
    viz = FineStructureVisualizationEngine()
    try:
        sh2 = eng.shell(2)
        f1, _ = viz.plot_shell_splitting(sh2, backend="matplotlib")
        f2, _ = viz.plot_correction_breakdown(sh2.states, backend="matplotlib")
        f3, _ = viz.plot_fine_structure_zeeman_sweep(sw, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3))
        out_png = viz.export_figure(f1, tmp_path / "fine_structure_n2.png")
        assert out_png.exists() and out_png.stat().st_size > 0
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility across Milestones 1-33
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45).energies[0] - 1.5) < 1e-3
    sp_ops = QuantumSpinEngine.spin_system("1/2")
    assert QuantumSpinEngine.algebra.validate_algebra(sp_ops.S_x, sp_ops.S_y, sp_ops.S_z, sp_ops.S_squared).passed
    assert len(MagneticZeemanEngine.solve_spin_zeeman(1.0).energies) == 2
    assert math.isclose(atom.energy(1, unit="hartree"), -0.5 * atom.constants.reduced_mass_ratio, rel_tol=1e-14)
