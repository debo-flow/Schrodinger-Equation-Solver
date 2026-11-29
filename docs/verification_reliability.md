# Quantum Numerical Verification, Error Estimation & Scientific Reliability Engine

This document describes the verification architecture, error estimation formulas, Richardson extrapolation assumptions, analytical reference benchmarks, numerical stability criteria, reproducibility specification, and known limitations of `schrodinger.reliability` (introduced in `v0.21.0`, audited for `v1.0.0`).

## 1. Verification Status Classification
Every verification run evaluates a structured list of `CheckResult` records and assigns an explicit `VerificationStatus`:

| Status | Mathematical / Numerical Meaning |
| :--- | :--- |
| **`VERIFIED`** | Independent reference data was available and every mathematical, physical, stability, and error check passed within strict tolerances without warnings. |
| **`VERIFIED_WITH_WARNINGS`** | All required error and physical consistency checks passed, but non-fatal numerical diagnostics (e.g., elevated condition number, near-degeneracy, or moderate truncation) were recorded. |
| **`APPROXIMATELY_VERIFIED`** | Appropriate for perturbative, variational, or coarse-grid approximations that satisfy relaxed approximation tolerances while failing strict exactness bounds. |
| **`FAILED`** | One or more fundamental mathematical/physical invariants (e.g., Hermiticity, norm conservation, PSD positivity, eigenpair residual) or accuracy tolerances failed. |
| **`INSUFFICIENT_REFERENCE_DATA`** | Internal invariants (residuals, Hermiticity, conservation) passed, but no independent analytical or converged numerical reference was available to certify absolute accuracy. |

No solver output is ever marked `VERIFIED` merely because code executed without throwing an exception.

## 2. Numerical Error Estimation (`error_estimation.py`)
For numerical values $y_{\text{num}}$ and reference values $y_{\text{ref}}$:
* **Local Pointwise Errors:** $e_i^{\text{abs}} = |y_{\text{num}, i} - y_{\text{ref}, i}|$ and safe relative error $e_i^{\text{rel}} = |y_{\text{num}, i} - y_{\text{ref}, i}| / |y_{\text{ref}, i}|$ (defined as `None` when $|y_{\text{ref}, i}| < \epsilon_{\text{zero}}$ and $e_i^{\text{abs}} \ge \epsilon_{\text{zero}}$, or `0.0` when both vanish).
* **Global Discrete Norms:**
  * $\mathrm{MAE} = \frac{1}{N}\sum_i |e_i|$, $\quad \mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_i |e_i|^2}$, $\quad L_\infty = \max_i |e_i|$
  * Discrete $L_1 = \sum_i |e_i|$, $\quad L_2 = \sqrt{\sum_i |e_i|^2}$, $\quad$ Relative $L_2 = \|e\|_2 / \|y_{\text{ref}}\|_2$
* **Continuous Function Norms (on spatial grid $x$):**
  * $L_1^{\text{cont}} = \int |f_{\text{num}}(x) - f_{\text{ref}}(x)| \, dx$
  * $L_2^{\text{cont}} = \sqrt{\int |f_{\text{num}}(x) - f_{\text{ref}}(x)|^2 \, dx}$
* **Phase-Independent Complex Wavefunction Comparison:** Aligns global phase $\psi_{\text{aligned}} = e^{i\theta^*} \psi_{\text{num}}$ where $e^{i\theta^*} = \langle\psi_{\text{num}}|\psi_{\text{ref}}\rangle / |\langle\psi_{\text{num}}|\psi_{\text{ref}}\rangle|$ before computing pointwise and $L_2$ errors so physically identical states differing only by a global phase are never falsely flagged as errors.

## 3. Grid Convergence & Richardson Extrapolation (`convergence.py`)
For a sequence of three nested uniform grids with spacings $h_0 > h_1 > h_2$ (constant refinement ratio $r = h_0/h_1 = h_1/h_2$, typically $r = 2$) yielding scalar quantities $f_{2h}, f_h, f_{h/2}$:
* **Observed Convergence Order (without exact reference):**
  $$ p = \frac{\log\left|\dfrac{f_h - f_{2h}}{f_{h/2} - f_h}\right|}{\log r} $$
* **Richardson Extrapolation:**
  $$ f_{\text{Rich}} = \frac{r^p f_{h/2} - f_h}{r^p - 1}, \qquad \hat{E}_{\text{disc}} = |f_{\text{Rich}} - f_{h/2}| $$
* **Validity Assumptions:** Requires smooth solutions, uniform refinement ratio $r > 1$, strictly monotonic convergence ($|f_{h/2} - f_h| < |f_h - f_{2h}|$), and observed order $p > 0$ within the asymptotic regime. When assumptions fail (e.g., non-monotonicity or discontinuity-induced order drop), `richardson_assumptions_satisfied` is set to `False` with an explicit diagnostic reason.

## 4. Analytical Benchmark Library (`reference_library.py`)
`ReferenceSolutionManager` provides independent analytical or root-found mathematical reference solutions (never hardcoded numerical solver outputs) for 10 benchmark systems:
1. Infinite Square Well ($E_n, \psi_n$)
2. Quantum Harmonic Oscillator ($E_n, \psi_n$)
3. Free Particle ($E(k), \psi_k$)
4. Two-Level Quantum System (exact $2\times 2$ Hermitian eigenpairs & Rabi oscillations)
5. Finite Square Well (exact even/odd parity transcendental equations solved via `scipy.optimize.brentq`)
6. Free-Particle Gaussian Wavepacket (exact complex dispersion $\psi(x, t)$ & spreading $\sigma(t)$)
7. Rectangular Barrier & Potential Step Tunneling (exact $T(E), R(E)$)
8. Perturbative Harmonic Oscillator (linear, quadratic, quartic analytical shifts)
9. Bell States (exact density matrix, Schmidt coefficients, entanglement entropy)
10. Thermal Quantum Harmonic Oscillator (exact $Z, U, F, S, C_V$)

## 5. System-Wide Audit Tools & Reproducibility (`global_audit.py`, `reproducibility.py`)
* **Global Audit Components:** `GlobalErrorAnalyzer`, `NumericalStabilityValidator`, `PrecisionManager`, `RegressionTestManager`, and `ScientificConsistencyChecker` provide repository-wide precision, conditioning, conservation, and regression checks without mutating numerical outputs.
* **Reproducibility Specification:** Every `ScientificReport` embeds a `ReproducibilityMetadata` record containing the deterministic experiment ID, UTC timestamp, software and dependency versions (`python`, `numpy`, `scipy`, `sympy`, `matplotlib`, `plotly`), model/grid/time-step parameters, solver tolerances, and random seeds.

## 6. Known Limitations
* **Condition Number Estimation on Large Sparse Matrices:** Computing exact singular values of huge sparse Hamiltonians is prohibitive; sparse conditioning uses Gershgorin/Lanczos extreme-eigenvalue bounds and explicitly reports the estimation method used.
* **Asymptotic Perturbation Series:** Checking that 2nd-order perturbation theory improves over 1st-order at small $\lambda$ validates local accuracy only, never global series convergence.
* **Time-Dependent Energy Non-Conservation:** For explicitly time-dependent Hamiltonians $H(t)$, total energy $\langle H(t) \rangle$ is physically *not* conserved; the time-evolution validator enforces energy conservation strictly for static Hamiltonians and monitors norm/unitarity for both static and driven systems.
