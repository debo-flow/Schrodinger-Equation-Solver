# Schrödinger Equation Solver v8.3.0

**100 Interactive Quantum Physics Labs across 22 Tracks · Full Python & Web Parity · 36 WebGL2/WebXR 3D Engines · Native Companion Bridge & Rust WASM-SIMD128**

[![CI](https://github.com/debo-flow/Schrodinger-Equation-Solver/actions/workflows/ci.yml/badge.svg)](https://github.com/debo-flow/Schrodinger-Equation-Solver/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-8.3.0-38bdf8.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.9%20%E2%80%93%203.14-blue.svg)](pyproject.toml)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B%20%7C%202.x-4ade80.svg)](requirements.txt)
[![Web Golden Suite](https://img.shields.io/badge/web%20verify-237%2F237%20PASSED-22c55e.svg)](index.html)


**Live Interactive Workbench (GitHub Pages):**
`https://debo-flow.github.io/Schrodinger-Equation-Solver/`

---

## Highlights in v8.3.0

* **100 / 100 Quantum Labs in Both Browser (`index.html`) and Python (`schrodinger` / `schrodinger_solver`):**
  * **Tracks I–V (Labs 01–20):** 1D TISE (4th-order Matrix Numerov & FDM), N-Barrier Quantum Tunneling, Unitary TDSE (Crank–Nicolson & SSFM), 2D Double-Slit, Canonical Thermal Physics, Fourier Spectral, P1/P2 FEM, Adaptive Mesh Refinement (AMR), Absorbing Boundaries (CAP/PML), Radial/Spherical, Spin & Clebsch–Gordan, Zeeman/Paschen–Back, Hydrogen Orbitals, Fine Structure, Partial-Wave Scattering, Multi-Particle Entanglement, Tensor/MPS, Identical Particles/Hubbard, Multi-Sector Fock Space, and Exact Diagonalization.
  * **Tracks VI–IX (Labs 21–49):** Wigner Phase Space, Lindblad Open Systems, 1+1D Relativistic Dirac (Klein Tunneling & Zitterbewegung), Bloch/SSH/Landau–Zener, STO-3G RHF/UHF/MP2/FCI Chemistry, Matrix-Free Lanczos & DQPT, Perturbation vs. Variational, Gross–Pitaevskii BEC & 3D Vortex Rings, Hofstadter Butterfly & Peierls LLL, Floquet CDT, 1D Kohn–Sham DFT, 2-Qubit H2 VQE, Cavity QED (Jaynes–Cummings), Haldane Chern & Anderson Localization, CHSH / RρR MLE Tomography / `[[9,1,3]]` Surface Code, Quantum Circuit Composer, GRAPE & DRAG Optimal Control, Transmon CPB & Kitaev Majorana Chain, 2D Quantum Chaos Billiards & OTOC, Feynman Path Integrals & PIMC, Quantum Metrology, 2-Site DMRG & Spin-1 AKLT SPT, 64-Qubit Clifford MIPT, IBM `[[72,12,6]]` Bivariate Bicycle qLDPC + Min-Sum BP, Spin-Boson HEOM / Hatano–Nelson Skin Effect / EP2 Encircling, 2D BHZ QSH & Rydberg PXP Scars, Tully Model I & Hellmann–Feynman Inverse Potential Design, CCSD/CIS/RT-TDDFT & 2-Spin LISA.
  * **Tracks X–XVI (Labs 50–76):** 1+1D U(1) Schwinger LGT, BCS Gap / BTK Andreev / BdG Kink, MBL vs. ETH & Kondo Screening, FQHE Laughlin nu=1/3, Magic-Angle Twisted Bilayer Graphene, SYK4 Holography, Discrete Time Crystals & Quantum Otto Engine, GKP & Kerr-Cat Bosonic QEC, Kitaev 2D Honeycomb Spin Liquid, Mesoscopic NEGF Transport, Veselago Lensing & 3D Weyl Semimetals, HOM Dip & Ryser Boson Sampling, BBH Quadrupole HOTI, Optical Lattice Mott Lobes, Nuclear Shells & 3-Flavor PMNS Neutrinos, QAOA Max-Cut & QPE, ZNE & PEC Error Mitigation, Molmer-Sorensen & Rydberg CZ Gates, QML Barren Plateaus, phi^4 & Sine-Gordon Solitons, Analog Hawking BEC Horizon, Magnetic Skyrmions, Fluxonium & dc-SQUID, BB84/E91 QKD, Dicke Quantum Batteries, 1D Quantum Walks, and QSP/QSVT.
  * **Tracks XVII–XXII (Labs 77–100):** Strong-Field Attosecond HHG, BCS–BEC Crossover & Feshbach Resonances, NV- Diamond ODMR, Optomechanics (OMIT) & Magnonics, MBQC Cluster States & ZX-Calculus, Quantum Biology (FMO ENAQT & Avian Compass), 2+1D Z2 LGT & Wilson Loops, HaPPY `[[5,1,3]]` Holographic QEC & Ryu–Takayanagi Area Law, Unruh & Casimir Vacuum, SU(2)/QCD Running alpha_s, Spin-Glass Quantum Annealing, CV Gaussian Optics & GBS, Lattice Surgery & 15-to-1 Magic-State Distillation, Quantum Darwinism, d-Wave Altermagnets & Berry Curvature Dipole, Polariton BEC & Dicke Superradiance, Black Hole Page Curve & Islands, Higgs Electroweak SSB, Axion Haloscopes, Primordial Inflation & CMB, Quantum Shannon Capacities, Magic Polytope & Qutrit Mana, Optical Lattice Clock Spin Squeezing, and FTQC Resource Estimator.
* **Hardened Native Companion Bridge Daemon (`schrodinger_bridge_daemon.py`):** Loopback-only JSON-RPC 2.0 WebSocket bridge (`ws://127.0.0.1:8765`) with per-session bearer token auth, DNS-rebinding guards, SciPy sparse solver offloading, and optional QPU/PyVISA hooks.
* **Rust WASM-SIMD128 Crate (`rust-wasm-simd/`):** Deterministic `f64x2` SIMD kernels (`cmul_phase_f64x2`, `prob_norm_f64x2`).
* **Zero-Config GitHub Codespaces (`.devcontainer/devcontainer.json`) & Docker (`Dockerfile`).**

---

## Quick Start

### 1. Install in Python (3.9 – 3.14, NumPy 1.24+ & 2.x)

```bash
pip install -e ".[dev,bridge]"
```

### 2. Run the Full 100-Lab v8.3.0 Parity & Frontier Test Suite

```bash
MPLBACKEND=Agg pytest \
  tests/test_v8_parity_and_frontier.py \
  tests/test_tracks_6_to_9.py \
  tests/test_tracks_10_to_16.py \
  tests/test_tracks_17_to_22.py -v
```

### 3. Launch the Interactive Web Workbench + Companion Bridge

```bash
# Terminal 1: Serve the 100-lab v8.3.0 workbench (open http://127.0.0.1:8000)
python -m http.server 8000

# Terminal 2 (Optional): Start the hardened loopback Companion Bridge Daemon
python schrodinger_bridge_daemon.py --host 127.0.0.1 --port 8765
```

---

## Python API Quick Examples

```python
import numpy as np
import schrodinger_solver as ss

# 1D Bound States via 4th-Order Matrix Numerov (Lab 1)
x = np.linspace(-6.0, 6.0, 200)
energies, states = ss.solve_tise_1d(x, 0.5 * x**2, num_states=4, method="numerov")
print("HO Energies:", np.round(energies, 6))  # [0.5, 1.5, 2.5, 3.5]

# STO-3G H2 Quantum Chemistry: RHF vs MP2 vs Exact FCI (Lab 25)
h2 = ss.solve_diatomic_sto3g("h2", R=1.40)
print(f"H2 RHF={h2['E_rhf']:.5f} Ha, FCI={h2['E_fci']:.5f} Ha")

# 2-Site Variational DMRG vs Exact Jordan-Wigner (Lab 42)
dmrg = ss.solve_tfim_dmrg(L=12, h=1.0, chi_max=8)
print(f"DMRG E0={dmrg['E_dmrg']:.6f} (err={dmrg['energy_error']:.2e})")

# IBM [[72, 12, 6]] Bivariate Bicycle qLDPC Code (Lab 44)
bb = ss.build_bb_qldpc_72_12_6()
print(f"[[{bb['n']}, {bb['k']}, {bb['d_nominal']}]] CSS violations={bb['css_commutation_violations']}")

# FTQC Surface-Code + 15-to-1 T-Factory Resource Estimator (Lab 100)
ftqc = ss.estimate_ftqc_resources(logical_qubits=100, t_count=10**7, p_phys=1e-3)
print(f"d={ftqc['code_distance_d']}, physical qubits={ftqc['total_physical_qubits']:,}")
```

---

## Repository Layout

```text
├── index.html                          # v8.3.0 100-lab Web Workbench (237/237 golden tests)
├── schrodinger_bridge_daemon.py        # Hardened loopback JSON-RPC 2.0 WebSocket daemon
├── rust-wasm-simd/                     # Deterministic Rust WASM-SIMD128 f64x2 kernels
├── .devcontainer/devcontainer.json     # Zero-config GitHub Codespaces environment
├── Dockerfile                          # Non-root container for Companion Bridge Daemon
├── schrodinger/                        # Core modular physics engines (Tracks I–V)
│   └── frontier/                       # Full v8.3.0 frontier physics engines (Tracks VI–XXII)
├── schrodinger_solver/                 # Unified public API + 21 HTML "Copy Python Code" wrappers
├── tests/                              # Unit & golden-reference pytest suites
└── docs/                               # Architecture and mathematical foundation guides
```

## License

BSD 3-Clause License — see [LICENSE](LICENSE).

