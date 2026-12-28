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
    QuantumScatteringSystem,
    QuantumScatteringEngine,
    QuantumParticle,
    MultiParticleSystem,
    MultiParticleEngine,
    InvalidPhysicalParameterError,
    InvalidPotentialError,
    NormalizationError,
    ResourceLimitError
)
from schrodinger.radial import HarmonicOscillator3DRadial
from schrodinger.multiparticle import (
    SpatialGridSpec,
    MultiParticleHilbertSpace,
    MultiParticleState,
    MultiParticleOperator,
    HarmonicInteraction,
    GaussianInteraction,
    FiniteRangeInteraction,
    SoftCoreInteraction,
    CoulombPairInteraction,
    TwoParticleCoordinates,
    TwoParticleSystem,
    MultiParticleObservables,
    MultiParticleDensityMatrix,
    ExchangeSymmetryType,
    ParticleExchangeEngine,
    MultiParticleSolverConfig
)
from schrodinger.multiparticle.visualization import MultiParticleVisualizationEngine


def test_a_b_c_particles_hilbert_space_and_composite_states():
    """Categories A, B, C: Heterogeneous particles, tensor dimensions, memory guards, product vs entangled states."""
    p1 = QuantumParticle("e1", particle_type="electron", mass=1.0, spin="1/2")
    p2 = QuantumParticle("q2", particle_type="qutrit", mass=2.5, spin=1)
    assert p1.hilbert_dim == 2 and p1.is_fermion
    assert p2.hilbert_dim == 3 and p2.is_boson

    with pytest.raises(InvalidPhysicalParameterError):
        QuantumParticle("bad", mass=-1.0)
    with pytest.raises(InvalidPhysicalParameterError):
        MultiParticleHilbertSpace([p1, QuantumParticle("e1", mass=1.0)])  # duplicate ID

    hs = MultiParticleHilbertSpace([p1, p2])
    assert hs.total_dim == 6
    assert hs.multi_index_to_flat((1, 2)) == 5
    assert hs.flat_to_multi_index(5) == (1, 2)

    # Product state vs entangled Bell state
    hs_2q = MultiParticleHilbertSpace([
        QuantumParticle("A", spin="1/2"),
        QuantumParticle("B", spin="1/2")
    ])
    prod = MultiParticleState.product_state(hs_2q, [[1.0, 0.0], [0.0, 1.0]])
    assert prod.is_normalized() and prod.is_product_state()

    bell = MultiParticleState.superposition(
        [MultiParticleState.basis_state(hs_2q, (0, 0)), MultiParticleState.basis_state(hs_2q, (1, 1))],
        [1.0, 1.0],
        label="|Phi+>"
    )
    assert bell.is_normalized()
    assert not bell.is_product_state()
    assert bell.is_orthogonal(prod)


def test_d_e_operators_embedding_interactions_and_hamiltonian():
    """Categories D & E: Operator embedding, tensor ordering, Hermiticity, singular Coulomb guard."""
    hs = MultiParticleHilbertSpace([
        QuantumParticle("A", spin="1/2"),
        QuantumParticle("B", spin="1/2")
    ])
    sz = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    sx = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.complex128)
    sz_a = MultiParticleOperator.embed_single_particle(hs, "A", sz, name="Sz_A")
    sz_b = MultiParticleOperator.embed_single_particle(hs, "B", sz, name="Sz_B")
    sx_a = MultiParticleOperator.embed_single_particle(hs, "A", sx, name="Sx_A")

    # Different-particle operators commute: [Sz_A, Sz_B] == 0
    comm_ab = sz_a.commutator(sz_b)
    assert np.max(np.abs(comm_ab.to_dense())) < 1e-14
    # Same-particle operators do not commute
    assert np.max(np.abs(sz_a.commutator(sx_a).to_dense())) > 0.4

    st_01 = MultiParticleState.basis_state(hs, (0, 1))
    assert math.isclose(np.real(sz_a.expectation(st_01)), +0.5, abs_tol=1e-14)
    assert math.isclose(np.real(sz_b.expectation(st_01)), -0.5, abs_tol=1e-14)

    # Unnormalized state rejected cleanly by observable evaluator
    unnorm = MultiParticleState(hs, np.array([2.0, 0.0, 0.0, 0.0]), normalize=False)
    with pytest.raises(NormalizationError):
        sz_a.expectation(unnorm)

    # Exact Coulomb pair interaction strictly rejects coincident coordinates r_i == r_j
    coul = CoulombPairInteraction(coupling=1.0)
    with pytest.raises(InvalidPotentialError):
        coul.evaluate_pair(np.array([0.0, 1.0]), np.array([0.0, 2.0]))
    assert np.all(np.isfinite(SoftCoreInteraction(coupling=1.0, softening=0.5).evaluate_pair(np.array([0.0]), np.array([0.0]))))


def test_f_two_particle_equal_unequal_mass_and_com_separation_benchmark():
    """Category F: COM/relative transform, separability checks, analytical coupled harmonic oscillator benchmark."""
    coords = TwoParticleCoordinates.from_masses(1.0, 3.0)
    assert math.isclose(coords.total_mass, 4.0) and math.isclose(coords.reduced_mass, 0.75)
    r_cm, r_rel = coords.to_com_relative(np.array([2.0]), np.array([-2.0]))
    r1_b, r2_b = coords.to_lab(r_cm, r_rel)
    assert math.isclose(float(r1_b[0]), 2.0, abs_tol=1e-14) and math.isclose(float(r2_b[0]), -2.0, abs_tol=1e-14)

    # 1. Unequal-mass harmonic traps (omega_1 = omega_2 = 1.0) + HarmonicInteraction(k=1.5)
    # Separates identically into w_CM = 1.0 and w_rel = sqrt(1 + 1.5 / mu) = sqrt(3.0)
    grid = SpatialGridSpec(-5.5, 5.5, 34)
    p1 = QuantumParticle("p1", mass=1.0, grid=grid)
    p2 = QuantumParticle("p2", mass=3.0, grid=grid)
    tp = TwoParticleSystem(p1, p2, interaction=HarmonicInteraction(spring_constant=1.5), omega_1=1.0, omega_2=1.0)
    sep = tp.check_separability()
    assert sep.is_separable and math.isclose(sep.rel_frequency, math.sqrt(3.0), rel_tol=1e-13)

    ref_e = tp.analytical_harmonic_energies(num_levels=4)
    sys2 = MultiParticleSystem()
    sys2.add_particle(p1)
    sys2.add_particle(p2)
    sys2.add_harmonic_trap("p1", omega=1.0)
    sys2.add_harmonic_trap("p2", omega=1.0)
    sys2.add_interaction(HarmonicInteraction(spring_constant=1.5), "p1", "p2")
    res = sys2.solve(num_eigenvalues=4)
    assert res.max_residual < 1e-8
    np.testing.assert_allclose(res.eigenvalues(), ref_e, rtol=1.5e-2)

    # 2. Unequal trap frequencies break COM/relative separability
    tp_nonsep = TwoParticleSystem(p1, p2, interaction=GaussianInteraction(1.0, 1.0), omega_1=1.0, omega_2=2.0)
    assert not tp_nonsep.check_separability().is_separable


def test_g_three_particle_interaction_graph_and_observables():
    """Category G: 3-particle heterogeneous system, interaction graph, energies & observables."""
    g = SpatialGridSpec(-3.5, 3.5, 9)
    sys3 = MultiParticleSystem()
    sys3.add_particle(QuantumParticle("A", mass=1.0, grid=g))
    sys3.add_particle(QuantumParticle("B", mass=1.5, grid=g))
    sys3.add_particle(QuantumParticle("C", mass=2.0, grid=g))
    for pid in ("A", "B", "C"):
        sys3.add_harmonic_trap(pid, omega=1.0)
    sys3.add_interaction(GaussianInteraction(strength=0.5, width=1.2), "A", "B")
    sys3.add_interaction(FiniteRangeInteraction(strength=0.3, range_radius=1.0), "B", "C")

    hs3 = sys3.build_hilbert_space()
    assert hs3.total_dim == 9 ** 3
    graph = sys3.build_interaction_graph(hs3)
    assert len(graph.edges) == 2

    res = sys3.solve(num_eigenvalues=2)
    assert res.hamiltonian.is_hermitian()
    assert res.max_residual < 1e-8

    # Verify energy breakdown sums identically to <H_total>
    eb = MultiParticleObservables.energy_breakdown(res.hamiltonian, res.ground_state())
    sum_parts = eb["kinetic"].value + eb["external_potential"].value + eb["interaction"].value
    assert math.isclose(sum_parts, eb["total_energy"].value, rel_tol=1e-10)
    assert math.isclose(eb["total_energy"].value, res.ground_energy, rel_tol=1e-10)


def test_h_i_reduced_density_matrix_and_exchange_symmetry():
    """Categories H & I: Partial trace purity/entropy (product vs Bell & GHZ), permutations, symmetrization."""
    hs3 = MultiParticleHilbertSpace([
        QuantumParticle("Q0", spin="1/2"),
        QuantumParticle("Q1", spin="1/2"),
        QuantumParticle("Q2", spin="1/2")
    ])
    ghz = MultiParticleState.superposition(
        [MultiParticleState.basis_state(hs3, (0, 0, 0)), MultiParticleState.basis_state(hs3, (1, 1, 1))],
        [1.0, 1.0],
        label="|GHZ>"
    )
    rdm_0 = MultiParticleDensityMatrix.single_particle_rdm(ghz, "Q0")
    assert rdm_0.is_valid_density_matrix
    assert math.isclose(rdm_0.trace, 1.0, abs_tol=1e-12)
    assert math.isclose(rdm_0.purity, 0.5, abs_tol=1e-12)
    assert math.isclose(rdm_0.von_neumann_entropy_bits, 1.0, abs_tol=1e-12)

    # Pure vs mixed partial trace consistency for 2-particle RDM of 3-qubit GHZ
    rho_full = MultiParticleDensityMatrix.from_pure_state(ghz)
    rdm_01_pure = MultiParticleDensityMatrix.two_particle_rdm(ghz, "Q0", "Q1")
    rdm_01_mixed = MultiParticleDensityMatrix.two_particle_rdm(rho_full, "Q0", "Q1", hilbert_space=hs3)
    np.testing.assert_allclose(rdm_01_pure.matrix, rdm_01_mixed.matrix, atol=1e-13)

    # Exchange foundation: symmetric & antisymmetric two-particle states (including non-orthogonal & identical)
    hs2 = MultiParticleHilbertSpace([QuantumParticle("p1", spin="1/2"), QuantumParticle("p2", spin="1/2")])
    a = np.array([1.0, 0.0])
    b = np.array([0.6, 0.8])  # non-orthogonal to a (<a|b> = 0.6)
    psi_sym = ParticleExchangeEngine.two_particle_symmetrized(hs2, a, b, symmetric=True)
    psi_anti = ParticleExchangeEngine.two_particle_symmetrized(hs2, a, b, symmetric=False)
    assert psi_sym.is_normalized() and psi_anti.is_normalized()
    assert ParticleExchangeEngine.classify_exchange_symmetry(psi_sym).symmetry_type == ExchangeSymmetryType.SYMMETRIC
    assert ParticleExchangeEngine.classify_exchange_symmetry(psi_anti).symmetry_type == ExchangeSymmetryType.ANTISYMMETRIC

    # Pauli exclusion: identical single-particle states cannot form an antisymmetric state
    with pytest.raises(InvalidPhysicalParameterError):
        ParticleExchangeEngine.two_particle_symmetrized(hs2, a, a, symmetric=False)
    # Identical symmetric state reduces to |a>|a> with unit norm
    psi_aa = ParticleExchangeEngine.two_particle_symmetrized(hs2, a, a, symmetric=True)
    assert psi_aa.is_normalized() and psi_aa.is_product_state()

    # Sparse permutation operator agrees identically with tensor swap
    p01 = ParticleExchangeEngine.exchange_operator(hs2, 0, 1)
    assert p01.is_hermitian()
    np.testing.assert_allclose(p01.apply(psi_anti), -psi_anti.amplitudes, atol=1e-13)


def test_j_sparse_matrix_free_memory_guards_viz_and_backward_compatibility(tmp_path):
    """Category J: Sparse vs dense vs matrix-free consistency, memory guard, viz export, Milestones 1-35 compat."""
    assert isinstance(__version__, str) and len(__version__.split(".")) == 3

    # Memory safeguard refuses excessive total_dim before allocating
    with pytest.raises(ResourceLimitError):
        MultiParticleHilbertSpace(
            [QuantumParticle(f"p{i}", hilbert_dim=100) for i in range(4)],
            max_total_dim=50_000
        )

    # Sparse vs dense vs matrix-free eigenvalue consistency
    g = SpatialGridSpec(-4.0, 4.0, 14)
    sys2 = MultiParticleSystem()
    sys2.add_particle(QuantumParticle("p1", mass=1.0, grid=g))
    sys2.add_particle(QuantumParticle("p2", mass=1.2, grid=g))
    sys2.add_harmonic_trap("p1", omega=1.0)
    sys2.add_harmonic_trap("p2", omega=1.0)
    sys2.add_interaction(HarmonicInteraction(spring_constant=0.8), "p1", "p2")

    res_dense = sys2.solve(config=MultiParticleSolverConfig(num_eigenvalues=3, solver_mode="dense"))
    res_sparse = sys2.solve(config=MultiParticleSolverConfig(num_eigenvalues=3, solver_mode="sparse_eigsh"))
    res_mfree = sys2.solve(config=MultiParticleSolverConfig(num_eigenvalues=3, solver_mode="matrix_free_eigsh"))
    np.testing.assert_allclose(res_sparse.eigenvalues(), res_dense.eigenvalues(), rtol=1e-7)
    np.testing.assert_allclose(res_mfree.eigenvalues(), res_dense.eigenvalues(), rtol=1e-7)

    # Unitary time evolution preserves norm
    times, traj = sys2.evolve_state(res_dense.ground_state(), t_final=1.0, num_steps=5)
    assert times.size == 6 and all(st.is_normalized(tol=1e-7) for st in traj)

    # Visualization + export
    viz = MultiParticleVisualizationEngine()
    try:
        rdm = MultiParticleDensityMatrix.single_particle_rdm(res_dense.ground_state(), "p1")
        f1, _ = viz.plot_energy_spectrum(res_dense, backend="matplotlib")
        f2, _ = viz.plot_two_particle_density(res_dense.ground_state(), backend="matplotlib")
        f3, _ = viz.plot_marginal_densities(res_dense.ground_state(), backend="matplotlib")
        f4, _ = viz.plot_interaction_potential(HarmonicInteraction(0.8), backend="matplotlib")
        f5, _ = viz.plot_reduced_density_matrix(rdm, backend="matplotlib")
        f6, _ = viz.plot_correlation_matrix(res_dense.ground_state(), backend="matplotlib")
        assert all(isinstance(f, MplFigure) for f in (f1, f2, f3, f4, f5, f6))
        out_png = viz.export_figure(f2, tmp_path / "two_particle_density.png")
        assert out_png.exists() and out_png.stat().st_size > 0
    finally:
        viz.pm.figures.close_all()

    # Backward compatibility across Milestones 1-35
    assert abs(QuantumSimulation(1, "harmonic_oscillator", grid_points=120).solve(1).ground_energy - 0.5) < 5e-3
    assert abs(RadialQuantumEngine.solve(HarmonicOscillator3DRadial(), r_max=8.0, l=0, num_eigenvalues=1, num_points=45).energies[0] - 1.5) < 1e-3
    sp_ops = QuantumSpinEngine.spin_system("1/2")
    assert QuantumSpinEngine.algebra.validate_algebra(sp_ops.S_x, sp_ops.S_y, sp_ops.S_z, sp_ops.S_squared).passed
    assert len(MagneticZeemanEngine.solve_spin_zeeman(1.0).energies) == 2
    assert math.isclose(HydrogenAtom(Z=1, use_reduced_mass=False).energy(1, unit="hartree"), -0.5, rel_tol=1e-14)
    assert FineStructureEngine(Z=1).state(2, 1, "3/2").corrected_energy > FineStructureEngine(Z=1).state(2, 1, "1/2").corrected_energy
    assert QuantumScatteringSystem(QuantumScatteringEngine.free_potential(), energy=2.0).solve(l_max=2).total_cross_section() < 1e-10
