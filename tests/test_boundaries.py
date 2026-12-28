import math
import matplotlib
matplotlib.use("Agg")

import pytest
import numpy as np
from matplotlib.figure import Figure as MplFigure

from schrodinger_solver import (
    __version__,
    QuantumSimulation,
    BoundaryConditionEngine,
    BoundaryConditionError,
    InvalidGridError,
    InvalidPhysicalParameterError,
    InvalidPotentialError
)
from schrodinger.adaptive.grid import GridManager
from schrodinger.fem.mesh import FEMMeshManager
from schrodinger.numerical.grid import BoundaryCondition, SpatialGrid
from schrodinger.potentials import FreeParticle, HarmonicOscillator, InfiniteSquareWell
from schrodinger.spectral.grid import FourierGrid
from schrodinger.boundaries import (
    BoundarySide,
    DirichletBoundary,
    NeumannBoundary,
    RobinBoundary,
    PeriodicBoundary,
    MixedBoundary,
    OpenQuantumDomain,
    BoundaryValidationEngine,
    BoundaryConditionManager,
    CAPProfileType,
    CAPProfile,
    ComplexAbsorbingPotential,
    PMLConfig,
    PMLBoundary,
    AbsorbingBoundaryEngine,
    FEMBoundaryIntegrator,
    FDMBoundaryIntegrator,
    SpectralBoundaryValidator,
    OpenBoundaryTDSEConfig,
    OpenBoundaryTDSESolver,
    BoundaryReflectionAnalyzer,
    CAPParameterAnalyzer,
    OpenBoundaryScatteringEngine,
    BoundaryBenchmarkSuite
)
from schrodinger.boundaries.visualization import BoundaryVisualizer


def test_a_b_c_d_e_f_boundary_types_validation_and_limits():
    """Categories A-F: Dirichlet, Neumann, Robin, Periodic, Mixed, limits, and invalid parameter errors."""
    # Invalid Robin (alpha=0, beta=0)
    with pytest.raises(BoundaryConditionError):
        RobinBoundary(alpha=0.0, beta=0.0, g=0.0)

    # Invalid Mixed (Periodic paired with Dirichlet)
    with pytest.raises(BoundaryConditionError):
        MixedBoundary(PeriodicBoundary(), DirichletBoundary(0.0))

    # Invalid OpenQuantumDomain (negative absorber width / inverted domain)
    with pytest.raises(InvalidGridError):
        OpenQuantumDomain(2.0, -2.0)
    with pytest.raises(InvalidGridError):
        OpenQuantumDomain(-2.0, 2.0, left_absorber_width=-1.0)

    # Robin Dirichlet & Neumann limiting cases
    r_dir = RobinBoundary(alpha=2.0, beta=0.0, g=6.0)
    assert r_dir.is_dirichlet_limit and math.isclose(complex(r_dir.as_equivalent_dirichlet().value).real, 3.0)
    r_neu = RobinBoundary(alpha=0.0, beta=2.0, g=4.0)
    assert r_neu.is_neumann_limit and math.isclose(r_neu.ratio_g_over_beta.real, 2.0)

    # Non-homogeneous BCs rejected for homogeneous eigenvalue problems
    mesh = FEMMeshManager.uniform_1d(0.0, 1.0, 10, order=1)
    rep = BoundaryValidationEngine.validate(
        BoundaryConditionManager.dirichlet(1.0, 0.0), "fem", mesh, is_eigenvalue_problem=True
    )
    assert rep.valid is False


def test_p_q_s_fem_and_fdm_dirichlet_neumann_robin_mixed_and_nonhomogeneous():
    """Categories A-E, P, Q, S: Analytical verification of FEM & FDM (uniform + non-uniform) under all BCs."""
    mesh = FEMMeshManager.uniform_1d(0.0, 1.0, num_elements=25, order=2)
    grid_nu = GridManager.create_density_controlled(0.0, 1.0, num_cells=40, density_fn=lambda x: 1.0 + 0.5 * x)

    # 1. Mixed Dirichlet (left, psi(0)=0) + Neumann (right, psi'(1)=0) on free particle [0, 1]:
    # Exact eigenfunctions: sin((n + 0.5) * pi * x), exact E_n = 0.5 * ((n + 0.5) * pi)^2
    bc_mix = BoundaryConditionManager.mixed(DirichletBoundary(0.0), NeumannBoundary(0.0))
    exact_mix = np.array([0.5 * ((n + 0.5) * math.pi) ** 2 for n in range(3)])

    sys_fem = FEMBoundaryIntegrator.assemble(mesh, FreeParticle(), bc_mix)
    e_fem, v_fem = FEMBoundaryIntegrator.solve_eigenproblem(sys_fem, num_eigenvalues=3)
    np.testing.assert_allclose(e_fem, exact_mix, atol=1e-5)
    assert abs(v_fem[0, 0]) == 0.0 and abs(v_fem[0, -1]) > 0.5

    sys_fdm = FDMBoundaryIntegrator.assemble(grid_nu, FreeParticle(), bc_mix)
    e_fdm, _ = FDMBoundaryIntegrator.solve_eigenproblem(sys_fdm, num_eigenvalues=3)
    np.testing.assert_allclose(e_fdm, exact_mix, rtol=1e-2)

    # 2. Robin eigenvalue problem on [0, 1]: psi(0)=0, alpha*psi(1) + psi'(1) = 0 (alpha=1)
    # Exact wavevector k satisfies tan(k) = -k -> lowest root k_0 ≈ 2.028757838110434, E_0 = 0.5 * k_0^2
    k0_exact = 2.028757838110434
    bc_rob = BoundaryConditionManager.mixed(DirichletBoundary(0.0), RobinBoundary(alpha=1.0, beta=1.0, g=0.0))
    e_rob_fem, _ = FEMBoundaryIntegrator.solve_eigenproblem(
        FEMBoundaryIntegrator.assemble(mesh, FreeParticle(), bc_rob), num_eigenvalues=1
    )
    e_rob_fdm, _ = FDMBoundaryIntegrator.solve_eigenproblem(
        FDMBoundaryIntegrator.assemble(grid_nu, FreeParticle(), bc_rob), num_eigenvalues=1
    )
    assert abs(e_rob_fem[0] - 0.5 * k0_exact ** 2) < 1e-5
    assert abs(e_rob_fdm[0] - 0.5 * k0_exact ** 2) < 1e-2

    # 3. Non-homogeneous complex Dirichlet + Robin BVP: -0.5 * psi'' = 0 on [0, 1]
    # Exact solution: psi(x) = (1 + 2j) + (3 - 1j) * x
    # Left Dirichlet: psi(0) = 1 + 2j; Right Neumann flux: +psi'(1) = 3 - 1j
    bc_nh = BoundaryConditionManager.mixed(DirichletBoundary(1.0 + 2j), NeumannBoundary(3.0 - 1j))
    c_fem = FEMBoundaryIntegrator.solve_boundary_value_problem(
        FEMBoundaryIntegrator.assemble(mesh, FreeParticle(), bc_nh), energy_shift=0.0
    )
    exact_nh = (1.0 + 2j) + (3.0 - 1j) * mesh.node_coordinates
    np.testing.assert_allclose(c_fem, exact_nh, atol=1e-11)

    c_fdm = FDMBoundaryIntegrator.solve_boundary_value_problem(
        FDMBoundaryIntegrator.assemble(grid_nu, FreeParticle(), bc_nh), energy_shift=0.0
    )
    np.testing.assert_allclose(c_fdm, (1.0 + 2j) + (3.0 - 1j) * grid_nu.x, atol=1e-10)

    # 4. Periodic Bloch phase (complex Hermitian FEM): E_0(phi=pi) = 0.5 * (pi / L)^2 = pi^2 / 2 on [0, 1]
    bc_bloch = BoundaryConditionManager.periodic(bloch_phase=math.pi)
    e_bloch, v_bloch = FEMBoundaryIntegrator.solve_eigenproblem(
        FEMBoundaryIntegrator.assemble(mesh, FreeParticle(), bc_bloch), num_eigenvalues=1
    )
    assert abs(np.real(e_bloch[0]) - 0.5 * math.pi ** 2) < 1e-4
    np.testing.assert_allclose(v_bloch[0, -1], -v_bloch[0, 0], atol=1e-12)


def test_g_h_i_j_k_cap_profiles_sign_convention_pml_and_edge_cases():
    """Categories G, H, I, J, K + Edge Cases: CAP profiles, sign convention, zero/narrow/strong CAP, PML."""
    dom = OpenQuantumDomain(-4.0, 4.0, left_absorber_width=2.0, right_absorber_width=2.0)
    x = np.linspace(-6.0, 6.0, 121)

    for ptype in (CAPProfileType.POLYNOMIAL, CAPProfileType.EXPONENTIAL, CAPProfileType.SMOOTH_RAMP):
        cap = ComplexAbsorbingPotential(dom, strength=2.5, profile=CAPProfile(ptype))
        w = cap.evaluate_W(x)
        # Strictly zero in physical interior, non-negative everywhere
        assert np.all(w[dom.physical_mask(x)] == 0.0)
        assert np.all(w >= 0.0) and float(np.max(w)) == pytest.approx(2.5)
        # Sign convention: V_eff - V = -i * W(x) => imaginary part <= 0
        shift = cap.evaluate_complex_shift(x)
        assert np.all(shift.imag <= 0.0) and np.allclose(shift.real, 0.0)

    # Custom profile validation (rejects negative values)
    bad_cap = ComplexAbsorbingPotential(dom, strength=1.0, profile=CAPProfile(CAPProfileType.CUSTOM, custom_fn=lambda s: -s))
    with pytest.raises(InvalidPotentialError):
        bad_cap.evaluate_W(x)

    # Edge case: Zero absorber strength behaves identically to unitary no-absorber propagation
    cap_zero = AbsorbingBoundaryEngine.create_cap(-4.0, 4.0, absorber_width=1.5, strength=0.0)
    g = GridManager.create_uniform(cap_zero.domain.total_x_min, cap_zero.domain.total_x_max, 80)
    solver = OpenBoundaryTDSESolver()
    psi0 = solver.gaussian_wavepacket(g, x0=0.0, k0=2.0, sigma0=0.7)
    res_zero = solver.propagate(g, psi0, FreeParticle(), OpenBoundaryTDSEConfig(dt=1e-2, t_end=0.3), absorber=cap_zero)
    assert abs(res_zero.final_absorbed_probability) < 1e-14
    assert abs(res_zero.final_remaining_probability - 1.0) < 1e-12

    # Edge case: Very narrow absorber & excessively strong absorber remain numerically stable
    for w_abs, eta in ((0.25, 2.0), (2.0, 200.0)):
        c_edge = AbsorbingBoundaryEngine.create_cap(-3.0, 3.0, absorber_width=w_abs, strength=eta)
        g_e = GridManager.create_uniform(c_edge.domain.total_x_min, c_edge.domain.total_x_max, 60)
        p0 = solver.gaussian_wavepacket(g_e, 0.0, 2.5, 0.6)
        r_e = solver.propagate(g_e, p0, FreeParticle(), OpenBoundaryTDSEConfig(dt=1e-2, t_end=0.8), absorber=c_edge)
        assert r_e.is_numerically_stable and r_e.max_balance_error < 1e-10

    # PML validation: strictly 1.0 in physical interior, Im(s) > 0 in absorbing layer, invalid angle rejected
    with pytest.raises(InvalidPhysicalParameterError):
        PMLConfig(stretching_angle=math.pi)
    pml = AbsorbingBoundaryEngine.create_pml(-4.0, 4.0, absorber_width=2.0, sigma_max=3.0)
    s_vals = pml.evaluate_stretch(x)
    np.testing.assert_allclose(s_vals[dom.physical_mask(x)], 1.0 + 0j, atol=1e-15)
    assert np.all(s_vals[dom.absorbing_mask(x)].imag > 0.0)

    # Complex CAP & PML FEM assembly produces complex non-Hermitian operators with Im(E) <= 0
    mesh_open = FEMMeshManager.uniform_1d(-6.0, 6.0, num_elements=30, order=1)
    e_cap_fem, _ = FEMBoundaryIntegrator.solve_eigenproblem(
        FEMBoundaryIntegrator.assemble(mesh_open, FreeParticle(), BoundaryConditionManager.dirichlet(), absorber=cap),
        num_eigenvalues=2
    )
    assert np.all(np.imag(e_cap_fem) < 0.0)


def test_l_m_n_o_reflection_tdse_absorption_balance_and_scattering():
    """Categories L, M, N, O: Reflection suppression (CAP & PML), exact CN probability balance, scattering."""
    r_none, _ = BoundaryReflectionAnalyzer.measure_reflection("None", -5.0, 5.0, None, x0=0.0, k0=3.5, sigma0=0.75, dx_target=0.12, dt=8e-3)
    cap = AbsorbingBoundaryEngine.create_cap(-5.0, 5.0, 3.5, strength=3.5, profile_type=CAPProfileType.SMOOTH_RAMP)
    r_cap, res_cap = BoundaryReflectionAnalyzer.measure_reflection("CAP", -5.0, 5.0, cap, x0=0.0, k0=3.5, sigma0=0.75, dx_target=0.12, dt=8e-3)
    pml = AbsorbingBoundaryEngine.create_pml(-5.0, 5.0, 3.5, sigma_max=3.0)
    r_pml, _ = BoundaryReflectionAnalyzer.measure_reflection("PML", -5.0, 5.0, pml, x0=0.0, k0=3.5, sigma0=0.75, dx_target=0.12, dt=8e-3)

    # Both CAP and PML dramatically suppress reflection compared to no absorber
    assert r_cap.free_reference_l2_reflection < 0.05 * r_none.free_reference_l2_reflection
    assert r_pml.free_reference_l2_reflection < 0.05 * r_none.free_reference_l2_reflection
    assert r_cap.absorbed_probability > 0.90 and r_pml.absorbed_probability > 0.90
    assert r_cap.max_probability_balance_error < 1e-11
    assert r_cap.is_numerically_stable and r_pml.is_numerically_stable

    # Open-boundary barrier scattering matches analytical momentum-averaged T and R
    scat_rep, _ = OpenBoundaryScatteringEngine.run_barrier_scattering(
        barrier_height=5.0, barrier_width=1.0, k0=3.2, sigma0=0.9, dx_target=0.12, dt=8e-3, t_end=5.0
    )
    assert scat_rep.transmission_error is not None and scat_rep.transmission_error < 0.05
    assert scat_rep.max_balance_error < 1e-10

    # CAP parameter sweep runs cleanly
    sw = CAPParameterAnalyzer.sweep(widths=(2.0,), strengths=(0.5, 3.0), profile_types=(CAPProfileType.POLYNOMIAL,), dx_target=0.15, dt=1e-2)
    assert len(sw.points) == 2 and sw.best_point.is_stable

    # Visualization integration
    viz = BoundaryVisualizer()
    try:
        f1, _ = viz.plot_absorber_profile(cap, backend="matplotlib")
        f2, _ = viz.plot_probability_accounting(res_cap, backend="matplotlib")
        f3, _ = viz.plot_wavepacket_snapshots(res_cap, backend="matplotlib")
        f4, _ = viz.plot_reflection_comparison([r_none, r_cap, r_pml], backend="matplotlib")
        f5, _ = viz.plot_cap_parameter_sweep(sw, backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4, f5))
    finally:
        viz.pm.figures.close_all()


def test_r_t_spectral_compatibility_and_backward_compatibility():
    """Categories R & T: Spectral boundary guard, backward compatibility across v1.0-v1.4, version check."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    fg = FourierGrid(0.0, 2.0 * math.pi, points=16)
    # Periodic OK
    SpectralBoundaryValidator.validate_for_fourier(fg, BoundaryConditionManager.periodic())
    # Dirichlet, Neumann, Robin, and PML explicitly rejected on FourierGrid
    for bad_bc in (
        BoundaryConditionManager.dirichlet(),
        BoundaryConditionManager.neumann(),
        BoundaryConditionManager.robin(1.0, 1.0, 0.0)
    ):
        with pytest.raises(BoundaryConditionError):
            SpectralBoundaryValidator.validate_for_fourier(fg, bad_bc)

    pml = AbsorbingBoundaryEngine.create_pml(0.5, 5.5, 0.5)
    with pytest.raises(BoundaryConditionError):
        SpectralBoundaryValidator.validate_for_fourier(fg, BoundaryConditionManager.periodic(), absorber=pml)

    # Backward compatibility check for v1.0 FDM, v1.1 Spectral, v1.2 FEM, v1.3 AMR
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(QuantumSimulation(1, "free_particle", boundary_condition="periodic", solver_method="spectral", grid_points=16).solve(1).ground_energy) < 1e-12
    assert abs(QuantumSimulation(1, "infinite_square_well", solver_method="fem", grid_points=20).solve(1).ground_energy - 0.5 * math.pi ** 2) < 1e-4
    assert abs(QuantumSimulation(1, "infinite_square_well", solver_method="adaptive_fem", grid_points=8, adaptive_tolerance=1e-3).solve(1).ground_energy - 0.5 * math.pi ** 2) < 1e-2

    # High-level facade smoke check
    rep, _ = BoundaryConditionEngine.run_open_wavepacket(absorber_mode="cap", t_end=1.5, dt=1e-2)
    assert rep.is_numerically_stable
