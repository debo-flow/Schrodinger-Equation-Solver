# Core Quantum Potential Models

This document describes the base `Potential` interface and foundational potential energy models (`schrodinger/potentials/base.py` and `schrodinger/potentials/models.py`).

## 1. Base Potential Interface (`Potential`)
Every potential inherits from the abstract base class `Potential`:
* Tracks `unit_system` (`"dimensionless"` or `"si"`).
* Supports both scalar floats and vectorized 1D NumPy arrays via `__call__(x)`.
* Rejects non-finite spatial inputs (`NaN` or `Inf`) and raises `ArithmeticError` if evaluation produces `NaN`.
* Supports composable algebra (`+`, `-`, scalar `*`, unary `-`) via `PotentialSum` and `ScaledPotential`.

## 2. Foundational Potential Models

| Model | Mathematical Expression | Parameters | Physical Interpretation |
| :--- | :--- | :--- | :--- |
| **`FreeParticle`** | $V(x) = 0$ | None | Unbound particle with continuous dispersion $E(k) = \frac{\hbar^2 k^2}{2m}$ |
| **`InfiniteSquareWell`** | $V(x) = 0$ on $[x_c - \frac{L}{2}, x_c + \frac{L}{2}]$, $+\infty$ outside | `width` ($L > 0$), `center` ($x_c$) | Ideal rigid box confinement with exact spectrum $E_n = \frac{n^2\pi^2\hbar^2}{2mL^2}$ |
| **`FiniteSquareWell`** | $V(x) = -V_0$ on $[x_c - \frac{L}{2}, x_c + \frac{L}{2}]$, $0$ outside | `depth` ($V_0 > 0$), `width` ($L > 0$), `center` ($x_c$) | Realistic potential well with evanescent barrier penetration and finite bound states |
| **`HarmonicOscillator`** | $V(x) = \frac{1}{2}m\omega^2(x - x_c)^2$ | `mass` ($m > 0$), `omega` ($\omega > 0$), `center` ($x_c$) | Parabolic restoring potential with uniform level spacing $E_n = \hbar\omega(n + \frac{1}{2})$ |
| **`DoubleWell`** | $V(x) = a(x - x_c)^4 - b(x - x_c)^2 + c$ | `a`, `b`, `c`, `center` | Symmetric bistable potential exhibiting quantum tunneling doublet splitting |
