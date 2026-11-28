# Quantum Information & Density Matrix Analysis Engine

This document specifies the mathematical definitions, numerical algorithms, physical constraints, and usage conventions of `schrodinger.quantum_info` (`v0.18.0`).

## 1. Density Operator Formalism
A quantum state on a $d$-dimensional Hilbert space $\mathcal{H}$ is represented by a density matrix $\rho \in \mathbb{C}^{d \times d}$:
* **Pure State:** $\rho = |\psi\rangle\langle\psi|$ with $\langle\psi|\psi\rangle = 1$.
* **Mixed State (Statistical Ensemble):** $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$ with $p_i \ge 0$ and $\sum_i p_i = 1$.

A matrix $\rho$ represents a valid physical quantum state if and only if:
1. **Hermiticity:** $\rho = \rho^\dagger$.
2. **Positive Semidefiniteness:** $\langle v | \rho | v \rangle \ge 0 \;\forall |v\rangle \iff \lambda_{\min}(\rho) \ge 0$.
3. **Unit Trace:** $\operatorname{Tr}(\rho) = 1$.

Invalid density matrices are never silently coerced into valid states; `QuantumStateValidator` rejects them with explicit diagnostic metrics.

### Interfacing Continuous-Grid Wavefunctions
For a spatial `Wavefunction` $\psi(x)$ discretized on a uniform `SpatialGrid` (or a `MultiComponentWavefunction` with $N$ channels), the discrete state vector $|v\rangle = \psi / \|\psi\|_2$ produces a density matrix $\rho = |v\rangle\langle v|$ with exact $\operatorname{Tr}(\rho) = 1$ whose matrix expectation values $\operatorname{Tr}(\rho A)$ match the discretized operator expectations of Milestones 5–16.

## 2. Purity & Quantum Entropies
Let $\{\lambda_i\}_{i=1}^d$ denote the eigenvalues of $\rho$ computed via a Hermitian eigensolver (`scipy.linalg.eigvalsh`).
* **Purity:** $P(\rho) = \operatorname{Tr}(\rho^2) = \sum_i \lambda_i^2 \in \left[\frac{1}{d}, 1\right]$. Pure states satisfy $P = 1$; mixed states satisfy $P < 1$.
* **Von Neumann Entropy (base $b$):**
  $$ S_b(\rho) = -\operatorname{Tr}(\rho \log_b \rho) = -\sum_{\lambda_i > \epsilon} \lambda_i \log_b(\lambda_i) \in [0, \log_b d] $$
  using the convention $0 \log 0 = 0$. Tiny negative floating-point eigenvalues within tolerance ($-\epsilon_{\text{psd}} \le \lambda_i < 0$) are excluded from the logarithm after validating positivity.
* **Linear Entropy:** $S_L(\rho) = 1 - \operatorname{Tr}(\rho^2) \in \left[0, 1 - \frac{1}{d}\right]$.
* **Rényi Entropy ($\alpha > 0, \alpha \neq 1$):**
  $$ S_\alpha(\rho) = \frac{1}{1 - \alpha} \log_b \left(\sum_{\lambda_i > \epsilon} \lambda_i^\alpha\right) $$
  In the limit $\alpha \to 1$, $S_\alpha(\rho) \to S_b(\rho)$.

## 3. Basis-Dependent Quantum Coherence
Given an orthonormal reference basis $\{|i\rangle\}$ (or basis-change unitary $U$ mapping $\rho \mapsto \rho_U = U^\dagger \rho U$):
* **$l_1$-Norm Coherence:**
  $$ C_{l_1}(\rho) = \sum_{i \neq j} |\rho_{ij}| $$
* **Relative Entropy of Coherence:**
  $$ C_{\text{rel}}(\rho) = S(\rho_{\text{diag}}) - S(\rho) $$
Coherence is strictly **basis-dependent**: an incoherent diagonal state in one basis generally possesses non-zero coherence in a rotated basis.

## 4. Partial Trace, Schmidt Decomposition & Entanglement
For a composite Hilbert space $\mathcal{H} = \mathcal{H}_0 \otimes \mathcal{H}_1 \otimes \dots \otimes \mathcal{H}_{m-1}$ with dimension $D = \prod_k d_k$, tracing out subsystem $B$ yields the reduced density matrix:
$$ \rho_A = \operatorname{Tr}_B(\rho_{AB}) $$
preserving Hermiticity, positive semidefiniteness, and $\operatorname{Tr}(\rho_A) = 1$.

### Schmidt Decomposition (Pure Bipartite States)
Any pure state $|\psi_{AB}\rangle \in \mathcal{H}_A \otimes \mathcal{H}_B$ can be reshaped into $C \in \mathbb{C}^{d_A \times d_B}$ and factored via singular value decomposition $C = U \Sigma V^\dagger$:
$$ |\psi_{AB}\rangle = \sum_{k=1}^{r} s_k |u_k\rangle_A \otimes |v_k\rangle_B, \qquad s_k > 0, \quad \sum_{k=1}^{r} s_k^2 = 1 $$
* **Schmidt Rank ($r$):** $|\psi_{AB}\rangle$ is separable (product state) if and only if $r = 1$, and entangled if and only if $r > 1$.
* **Entanglement Entropy:** $E(|\psi_{AB}\rangle) = S(\rho_A) = S(\rho_B) = -\sum_{k=1}^r s_k^2 \log_b(s_k^2)$.
* **Mixed-State Caveat:** For mixed bipartite states ($\operatorname{Tr}(\rho_{AB}^2) < 1$), $S(\rho_A) > 0$ does **not** prove entanglement because classical mixtures (such as $\frac{1}{2}|00\rangle\langle 00| + \frac{1}{2}|11\rangle\langle 11|$) also have mixed marginals. `EntanglementAnalyzer` explicitly distinguishes pure-state conclusions from mixed-state limitations.

## 5. Quantum State Fidelity & Distance Measures
* **Uhlmann–Jozsa Fidelity:**
  $$ F(\rho, \sigma) = \left[\operatorname{Tr}\left(\sqrt{\sqrt{\rho}\,\sigma\,\sqrt{\rho}}\right)\right]^2 \in [0, 1] $$
  Reduces to $|\langle\psi|\phi\rangle|^2$ for pure states and $\langle\psi|\sigma|\psi\rangle$ when $\rho = |\psi\rangle\langle\psi|$.
* **Trace Distance:**
  $$ D(\rho, \sigma) = \frac{1}{2}\operatorname{Tr}|\rho - \sigma| = \frac{1}{2}\sum_i |\nu_i(\rho - \sigma)| \in [0, 1] $$
  Satisfies the Fuchs–van de Graaf bounds: $1 - \sqrt{F(\rho, \sigma)} \le D(\rho, \sigma) \le \sqrt{1 - F(\rho, \sigma)}$.
* **Hilbert–Schmidt Distance:**
  $$ D_{\text{HS}}(\rho, \sigma) = \sqrt{\operatorname{Tr}\left[(\rho - \sigma)^2\right]} $$

## 6. Quantum Channels & Closed-System Evolution
* **Unitary Transformation:** $\rho' = U \rho U^\dagger$ for $U^\dagger U = I$.
* **CPTP Kraus Channels:** $\rho' = \sum_k K_k \rho K_k^\dagger$ subject to completeness $\sum_k K_k^\dagger K_k = I$, guaranteeing trace preservation and complete positivity.
  * **Bit-Flip ($p$):** $K_0 = \sqrt{1-p}\,I$, $K_1 = \sqrt{p}\,X$.
  * **Phase-Flip ($p$):** $K_0 = \sqrt{1-p}\,I$, $K_1 = \sqrt{p}\,Z$.
  * **Depolarizing ($p$):** $\mathcal{E}(\rho) = (1-p)\rho + p\frac{I}{2}$ via $K_0 = \sqrt{1 - 3p/4}\,I$, $K_{1,2,3} = \sqrt{p/4}\,\{X, Y, Z\}$.
  * **Amplitude Damping ($\gamma$):** $K_0 = \operatorname{diag}(1, \sqrt{1-\gamma})$, $K_1 = \sqrt{\gamma}|0\rangle\langle 1|$.
* **Closed-System Liouville–von Neumann Evolution:**
  $$ \frac{d\rho}{dt} = -\frac{i}{\hbar}[H(t), \rho] = -\frac{i}{\hbar}(H(t)\rho - \rho H(t)) $$
  Implemented via exact/midpoint unitary propagators $U = \exp(-i H \Delta t / \hbar)$ (strictly conserving trace, Hermiticity, purity, and positivity) and explicit 4th-order Runge–Kutta commutator integration.
