# Spectral Methods & Fourier-Based Quantum Solver

This guide documents the mathematical foundation, Fourier transform conventions, periodic boundary requirements, matrix-free operators, eigenvalue solvers, split-operator time evolution, FDM comparisons, and limitations of `schrodinger.spectral` (introduced in `v1.1.0`).

## 1. Mathematical Theory & Fourier Conventions

### Periodic Spatial Grid (`FourierGrid`)
For a periodic domain $[x_{\min}, x_{\max})$ of period $L = x_{\max} - x_{\min}$ discretized into $N$ equispaced samples:

$$x_j = x_{\min} + j \Delta x, \qquad \Delta x = \frac{L}{N}, \qquad j = 0, 1, \dots, N-1$$

The right endpoint $x_{\max}$ is excluded because periodicity identifies $x_N \equiv x_0$. Including both endpoints breaks discrete Fourier orthogonality and destroys spectral convergence.

### Discrete Fourier Series & NumPy Frequency Ordering
Any periodic wavefunction $\psi(x)$ is expanded in plane waves:

$$\psi(x) = \sum_{m} c_m e^{i k_m x}, \qquad k_m = 2\pi \cdot \operatorname{fftfreq}(N, d=\Delta x), \qquad \Delta k = \frac{2\pi}{L}$$

To remain exact for arbitrary shifted domains ($x_{\min} \neq 0$), `FourierTransformEngine.fourier_coefficients` applies the exact origin-shift phase factor:

$$c_m = \frac{1}{N} e^{-i k_m x_{\min}} \operatorname{FFT}(\psi)_m$$

Continuous-normalized momentum-space wavefunctions $\tilde{\psi}(p)$ ($p = \hbar k$) are computed via:

$$\tilde{\psi}(p_m) = \frac{\Delta x}{\sqrt{2\pi \hbar}} e^{-i k_m x_{\min}} \operatorname{FFT}(\psi)_m, \qquad \sum_m \vert{}\tilde{\psi}(p_m)\vert{}^2 \Delta p = \sum_j \vert{}\psi(x_j)\vert{}^2 \Delta x = 1$$

### Periodic Quadrature
The periodic composite trapezoidal rule assigns uniform weight $\Delta x$ to every node:

$$\int_{x_{\min}}^{x_{\max}} f(x)\,dx \approx \Delta x \sum_{j=0}^{N-1} f(x_j)$$

For smooth analytic periodic functions, this rule achieves exponential (spectral) convergence.

## 2. Spectral Differentiation (`SpectralDifferentiationEngine`)
Differentiation of order $n$ is evaluated by multiplying in Fourier space by $(i k)^n$:

$$\frac{d^n \psi}{dx^n} = \mathcal{F}^{-1}\!\left[(i k)^n \mathcal{F}(\psi)\right]$$

* **Even-$N$ Nyquist Handling:** For odd derivative orders ($n = 1, 3, \dots$) on an even grid size $N$, the unpaired Nyquist mode $k_{N/2} = -\pi/\Delta x$ is set to zero so that real periodic functions differentiate to strictly real functions and $\hat{p} = -i\hbar \frac{d}{dx}$ remains Hermitian. For even orders ($n = 2, 4, \dots$), $(-k^2)^{n/2}$ is strictly real and retains the Nyquist mode so the kinetic operator stays positive semi-definite.

## 3. Fourier Kinetic Operator & Matrix-Free Hamiltonian
In Fourier space, the 1D kinetic operator is strictly diagonal:

$$\hat{T} = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} \quad \Longleftrightarrow \quad T(k) = \frac{\hbar^2 k^2}{2m}$$

`SpectralHamiltonian` applies $\hat{H} = \hat{T} + V(x)$ in $O(N \log N)$ time and $O(N)$ memory without assembling dense $N \times N$ matrices:

$$\hat{H}\psi(x) = \mathcal{F}^{-1}\!\left[T(k)\mathcal{F}(\psi)\right] + V(x)\psi(x)$$

Both dimensionless ($\hbar = 1$) and SI ($\hbar = 1.054571817 \times 10^{-34}\text{ J}\cdot\text{s}$) unit systems are supported.

## 4. Spectral Eigenvalue Solvers (`SpectralEigenvalueSolver`)
Three solver modes are implemented:
1. **Fourier Pseudospectral — Kinetic-Preconditioned LOBPCG (`method="lobpcg"`):** Matrix-free iterative eigensolver using the exact diagonal Fourier preconditioner $M^{-1}(k) = (T(k) + \sigma)^{-1}$, keeping iteration counts nearly independent of $N$.
2. **Fourier Pseudospectral — Matrix-Free ARPACK (`method="matrix_free_eigsh"`):** Matrix-free Lanczos solver via `scipy.sparse.linalg.eigsh(which="SA")`.
3. **Fourier Spectral — Galerkin Projection (`method="galerkin"`):** Assembles the exact plane-wave matrix $H_{ab} = T(k_a)\delta_{ab} + \hat{V}_{(a-b)\bmod N}$ (supporting optional mode truncation `galerkin_modes < N`).

## 5. Time-Dependent Split-Operator Fourier Propagation (`FourierTimeEvolutionSolver`)
Uses 2nd-order Strang splitting ($O(\Delta t^2)$ global error, strictly unitary):

$$\hat{U}(\Delta t) \approx \exp\!\left(-\frac{i V \Delta t}{2\hbar}\right) \mathcal{F}^{-1}\!\left[\exp\!\left(-\frac{i \hbar k^2 \Delta t}{2m}\right) \mathcal{F}\!\left(\exp\!\left(-\frac{i V \Delta t}{2\hbar}\right)\psi\right)\right]$$

For time-dependent potentials $V(x, t)$, `V(x, t_n + dt / 2)` is evaluated at the exact step midpoint to preserve time-reversibility and $O(\Delta t^2)$ accuracy. Norm error, static energy drift, potential phase step, and high-frequency Nyquist aliasing fractions are monitored automatically.

## 6. Periodic Boundary Conditions & Limitations
* **Strict Periodicity Enforcement:** `FourierGrid` rejects `DIRICHLET` and `NEUMANN` grids with `BoundaryConditionError`. `PeriodicCompatibilityValidator` rejects `InfiniteSquareWell`, `StepPotential`, and potentials with a boundary jump $\vert{}V(x_{\max}) - V(x_{\min})\vert{} > \text{tol}$ unless the user explicitly opts into `allow_nonperiodic_with_warning=True` (e.g., localized states whose tails decay exponentially before the boundary).
* **Gibbs Phenomenon:** Discontinuous or non-periodic functions lose exponential convergence and exhibit oscillatory artifacts near boundaries/jumps.
* **Domain Scope (`v1.1.0`):** Spectral Fourier solvers are currently implemented for **1D periodic systems** on CPU (NumPy/SciPy). Non-periodic Chebyshev/Legendre spectral methods and 2D/3D spectral solvers are not yet implemented.
* **No GPU Requirement:** CPU-only execution via NumPy and SciPy is the sole required backend.

## 7. API Examples

### Quick Spectral Solve via `QuantumSimulation`
```python
import math
from schrodinger_solver import QuantumSimulation

sim = QuantumSimulation(
    dimension=1,
    potential="periodic_cosine",
    boundary_condition="periodic",
    solver_method="spectral",
    grid_points=48,
    amplitude=2.0,
    period=2.0 * math.pi
)
result = sim.solve(number_of_states=5)
print("Spectral Mathieu Energies:", result.energies)
```

### FDM vs. Spectral Convergence Comparison & Analytical Benchmarks
```python
import math
from schrodinger.spectral import (
    SpectralMethodEngine,
    PeriodicCosinePotential,
    exact_mathieu_periodic_energies
)

bm = SpectralMethodEngine.run_analytical_benchmarks()
print("Benchmarks A-E passed:", bm["passed"], "/", bm["total"])

pot = PeriodicCosinePotential(amplitude=2.0, period=2.0 * math.pi)
ref = exact_mathieu_periodic_energies(2.0, 2.0 * math.pi, num_states=4)
study = SpectralMethodEngine.compare_against_fdm(
    pot, 0.0, 2.0 * math.pi, reference_energies=ref, point_counts=[16, 24, 32, 48], num_states=4
)
for r in study.records:
    print(f"{r.method_name:28s} N={r.grid_points:3d} err={r.max_abs_energy_error:.2e} t={r.elapsed_seconds:.4f}s")
```
