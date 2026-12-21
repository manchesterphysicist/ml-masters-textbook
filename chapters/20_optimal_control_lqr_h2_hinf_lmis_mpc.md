# Chapter 20 — Optimal Control, LQR/$\mathcal{H}_2$/$\mathcal{H}_\infty$, LMIs & Model Predictive Control

> **Module:** `M20` (Part V — Sequential Decision Making, RL & Causal Inference) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 0 h | **Companion Lab:** *None — theory and worked Q&A only* (optional Python `scipy.linalg` verification snippet embedded in **§20.Q**)

### Prerequisites
- **Chapter 01 (`M01`):** matrix algebra, eigenvalues/eigenvectors, similarity transformations, Hermitian/symmetric positive (semi-)definite matrices ($\mathbf{M} \succ \mathbf{0}$, $\mathbf{M} \succeq \mathbf{0}$), operator/Frobenius norms, singular values, and fundamental subspaces ($\operatorname{Im}, \operatorname{Ker}$).
- **Chapter 04 (`M04`):** continuous- and discrete-time signals, linear time-invariant (LTI) impulse responses, Fourier/Laplace transforms, frequency response, and Parseval's theorem.
- **Chapter 05 (`M05`):** multivariable Taylor expansions, convexity, quadratic programs (QPs), Lagrange multipliers, and KKT optimality conditions.
- Everything additional — the Cayley–Hamilton theorem, Hardy $\mathcal{H}_2$/$\mathcal{H}_\infty$ norms and transpose duality, Schur complement congruence, state-space controllability/observability Gramians, Routh–Hurwitz and Root-Locus rules, zero-order hold (ZOH) discretisation, dynamic programming and the Hamilton–Jacobi–Bellman (HJB) PDE, CARE/DARE/FARE, Linear Fractional Transformations (LFTs), the Bounded Real Lemma, synthesis LMIs, and constrained MPC invariant-set Lyapunov stability — is developed self-contained in **§20.0–§20.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Apply the Cayley–Hamilton theorem, Laplace resolvents, Parseval's theorem, congruence transformations, and the Schur Complement Lemma; compute and relate Hardy $\mathcal{H}_2$ and $\mathcal{H}_\infty$ norms and prove their transpose duality ($\|\mathbf{G}\|_2 = \|\mathbf{G}^\top\|_2$, $\|\mathbf{G}\|_\infty = \|\mathbf{G}^\top\|_\infty$).
2. Linearise explicit and implicit nonlinear dynamics around equilibria, compute $e^{\mathbf{A}t}$ and zero-order hold (ZOH) discretisations, test controllability/observability via rank and Gramian criteria (deriving the minimum-energy control law), construct Luenberger observers and prove the Separation Principle, apply Kalman's 4-subspace decomposition, and use Root-Locus and Routh–Hurwitz stability criteria.
3. Derive discrete-time Dynamic Programming (DP), the finite-horizon backwards Riccati difference equation (with its Schur-congruence PSD proof) and DARE, the continuous-time **HJB PDE** via Taylor expansion, the Differential Riccati Equation (DRE), and the infinite-horizon **CARE** via completion of squares.
4. Compute $\|\mathbf{G}\|_{\mathcal{H}_2}$ via Lyapunov Gramians, manipulate lower LFTs $\mathcal{F}_l(\mathbf{P}, \mathbf{K})$, derive optimal state- and output-feedback $\mathcal{H}_2$ (CARE/FARE) and $\mathcal{H}_\infty$ (Bounded Real Lemma, shifted worst-case dynamics, coupled dual Riccati) controllers, and reduce non-convex bilinear matrix inequalities to convex **synthesis LMIs** (including the $3 \times 3$ $\mathcal{H}_\infty$ state-feedback LMI).
5. Formulate unconstrained and constrained **dense** and **sparse simultaneous MPC** QPs, construct maximal positively invariant constraint-admissible terminal sets $S_n$ by fixed-point iteration, and prove recursive feasibility and discrete-time Lyapunov asymptotic stability.

---

## `20.0` Prerequisite Bridge: Cayley–Hamilton, Laplace/Parseval & Hardy $\mathcal{H}_2/\mathcal{H}_\infty$ Norms

### Unified Notation Bridge

`M20` synthesizes Cambridge `Part-IIA-Notes/3F2-System and Control` and `IIB-Notes/4F3-notes/detailed.tex` (with `main.tex` deduplicated). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.2 and §1.6, this chapter enforces canonical vector/matrix styling and flags two important local conventions:

| Concept | Canonical Symbol (Ch. 20) | Source Variants Replaced | Scope / Notes |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, s, t, k, \gamma$; bold lowercase $\mathbf{x}, \mathbf{u}, \mathbf{y}, \mathbf{w}, \mathbf{z}$; bold uppercase $\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D}, \mathbf{X}, \mathbf{Y}, \mathbf{L}, \mathbf{K}, \mathbf{F}, \mathbf{H}$ | `3F2`: $\underline{x}$ underlines, plain $A$; `4F3`: plain $x, A$, `A^T` | Transpose $\top$; complex Hermitian $H$; strict/weak definiteness $\succ, \succeq, \prec, \preceq$ |
| State, input, output (Control local scope) | State $\mathbf{x}(t) \in \mathbb{R}^n$, input $\mathbf{u}(t) \in \mathbb{R}^m$, measured output $\mathbf{y}(t) \in \mathbb{R}^p$ | Matches `3F2`/`4F3` classic control roles | **Local scope:** distinct from Ch. 10/13 LGSSM latent $\mathbf{z}_t$ and observation $\mathbf{x}_t$ |
| LQR cost weights & Riccati solutions | $\mathbf{Q} \succeq \mathbf{0}, \mathbf{R} \succ \mathbf{0}$; Riccati matrices $\mathbf{X}, \mathbf{Y}$ (or $\mathbf{P}$ in `3F2`/MPC terminal cost) | `3F2` overloads $P, Q$ for controllability/observability *and* LQR/ARE | **Local scope:** distinct from LGSSM noise covariances $\mathbf{Q}, \mathbf{R}$ in Ch. 10/13 |
| Controllability & observability matrices | $\mathcal{C} \in \mathbb{R}^{n \times nm}$, $\mathcal{O} \in \mathbb{R}^{np \times n}$ | `3F2`: $P$ and $Q$ (clashed with LQR weights!) | Completely eliminates the $P/Q$ collision |
| Gramians | Controllability $\mathbf{W}_c(t_1)$, Observability $\mathbf{W}_o(T)$ (and $\mathbf{W}_\infty$) | `3F2`: $W_c, W_T, W_\infty$ | $\mathbf{L}$ also denotes observability Gramian in §20.3 (and observer gain in §20.1; always disambiguated by context) |
| Discrete-time horizon & index | Horizon $h$ (or $N$ in MPC), step $k = 0, \dots, h-1$ | `4F3`: mixes $h$ and $N$ inside single equations | Keep $h$ for DP/LQR (§20.2) and $N$ for MPC prediction horizon (§20.4) |
| $\mathcal{H}_2$ norm normalization | **Standard:** $\|\mathbf{G}\|_{\mathcal{H}_2}^2 = \frac{1}{2\pi}\int_{-\infty}^\infty \mathrm{tr}\!\left(\mathbf{G}(j\omega)^H\mathbf{G}(j\omega)\right)d\omega$ | **`4F3`:** $\|\mathbf{G}\|_{2,\mathrm{4F3}}^2 = \int_{-\infty}^\infty \mathrm{tr}\!\left(\mathbf{G}(j\omega)^H\mathbf{G}(j\omega)\right)d\omega$ | Exact ratio: $\|\mathbf{G}\|_{2,\mathrm{4F3}} = \sqrt{2\pi}\,\|\mathbf{G}\|_{\mathcal{H}_2}$. Both forms are shown explicitly in §20.3 so cross-referencing `4F3` stays lossless. |
| Stacked MPC trajectories | $\bar{\mathbf{x}} \in \mathbb{R}^{Nn}, \bar{\mathbf{u}} \in \mathbb{R}^{Nm}$ | `4F3`: `\vect{x}`, `\vect{u}` | Overbar distinguishes stacked horizon vectors from single-step $\mathbf{x}_k, \mathbf{u}_k$ |

### 1. Cayley–Hamilton Theorem & Matrix Powers

Let $\mathbf{A} \in \mathbb{R}^{n \times n}$ have characteristic polynomial
$$p_{\mathbf{A}}(s) = \det(s\mathbf{I}_n - \mathbf{A}) = s^n + \alpha_1 s^{n-1} + \cdots + \alpha_{n-1} s + \alpha_n.$$

**Theorem 20.1 (Cayley–Hamilton).** Every square matrix satisfies its own characteristic equation:
$$p_{\mathbf{A}}(\mathbf{A}) = \mathbf{A}^n + \alpha_1 \mathbf{A}^{n-1} + \cdots + \alpha_{n-1}\mathbf{A} + \alpha_n \mathbf{I}_n = \mathbf{0}.$$

*Consequence for powers and matrix exponentials:* Rearranging gives $\mathbf{A}^n = -\sum_{k=0}^{n-1} \alpha_{n-k} \mathbf{A}^k$. By induction, every power $\mathbf{A}^r$ ($r \ge n$) is a linear combination of $\{\mathbf{I}_n, \mathbf{A}, \dots, \mathbf{A}^{n-1}\}$. Therefore the convergent matrix exponential series reduces to a finite polynomial of degree at most $n - 1$:
$$e^{\mathbf{A}t} = \sum_{r=0}^{\infty} \frac{t^r}{r!} \mathbf{A}^r = \sum_{k=0}^{n-1} \beta_k(t)\,\mathbf{A}^k,$$
for scalar functions $\beta_0(t), \dots, \beta_{n-1}(t)$. When $\mathbf{A}$ has $n$ distinct eigenvalues $\lambda_1, \dots, \lambda_n$, the scalar functions $\beta_k(t)$ are uniquely determined by the $n \times n$ Vandermonde system
$$e^{\lambda_i t} = \sum_{k=0}^{n-1} \beta_k(t)\,\lambda_i^k, \qquad i = 1, \dots, n.$$
(For a repeated eigenvalue $\lambda_i$ of multiplicity $m_i$, also match the first $m_i - 1$ derivatives with respect to $\lambda$.) This finite expansion is the exact algebraic engine behind the finite rank of the controllability and observability matrices in §20.1.

### 2. Laplace Transforms, Signal Norms & Parseval's Theorem

For a causal signal $\mathbf{f}: [0, \infty) \to \mathbb{R}^q$ of exponential order, its **unilateral Laplace transform** is
$$\mathbf{F}(s) = \mathcal{L}\{\mathbf{f}(t)\} = \int_0^{\infty} \mathbf{f}(t) e^{-st}\,dt, \qquad s = \sigma + j\omega \in \mathbb{C},$$
valid for $\operatorname{Re}(s)$ exceeding the abscissa of convergence. Its differentiation property is
$$\mathcal{L}\{\dot{\mathbf{f}}(t)\} = s\mathbf{F}(s) - \mathbf{f}(0^-).$$
A real rational transfer matrix $\mathbf{G}(s) \in \mathbb{C}^{p \times m}$ is **proper** if $\lim_{|s|\to\infty} \mathbf{G}(s)$ is finite, **strictly proper** if $\lim_{|s|\to\infty} \mathbf{G}(s) = \mathbf{0}$, and **stable** (in the Hardy sense, $\mathbf{G} \in \mathcal{RH}_\infty$) if it is proper and analytic in the closed right half-plane $\operatorname{Re}(s) \ge 0$ (all poles satisfy $\operatorname{Re}(p_i) < 0$).

For continuous-time vector signals $\mathbf{y}: (-\infty, \infty) \to \mathbb{R}^p$ (or causal signals on $[0, \infty)$ extended by zero for $t < 0$), define the two core signal norms:
$$\|\mathbf{y}\|_2 \triangleq \left(\int_{-\infty}^{\infty} \mathbf{y}(t)^\top \mathbf{y}(t)\,dt\right)^{1/2}, \qquad \|\mathbf{y}\|_\infty \triangleq \sup_{t \in \mathbb{R}} \|\mathbf{y}(t)\|_2 = \sup_{t \in \mathbb{R}} \sqrt{\mathbf{y}(t)^\top \mathbf{y}(t)}.$$

**Theorem 20.2 (Parseval–Plancherel Identity).** If $\mathbf{y} \in L_2$ has Fourier transform $\hat{\mathbf{y}}(j\omega) = \int_{-\infty}^{\infty} \mathbf{y}(t) e^{-j\omega t}\,dt$, then
$$\|\mathbf{y}\|_2^2 = \int_{-\infty}^{\infty} \mathbf{y}(t)^\top \mathbf{y}(t)\,dt = \frac{1}{2\pi}\int_{-\infty}^{\infty} \hat{\mathbf{y}}(j\omega)^H \hat{\mathbf{y}}(j\omega)\,d\omega = \frac{1}{2\pi}\|\hat{\mathbf{y}}\|_2^2.$$
For a strictly proper, stable LTI system with transfer matrix $\mathbf{G}(s)$ and causal impulse response matrix $\mathbf{g}(t) = \mathcal{L}^{-1}\{\mathbf{G}(s)\}$ ($\mathbf{g}(t) = \mathbf{0}$ for $t < 0$), applying Parseval column-by-column to $\mathbf{g}_i(t)$ (the response to unit impulse $\mathbf{e}_i \delta(t)$ on input $i$) gives
$$\sum_{i=1}^m \|\mathbf{g}_i\|_2^2 = \int_0^{\infty} \mathrm{tr}\!\left(\mathbf{g}(t)^\top \mathbf{g}(t)\right)dt = \frac{1}{2\pi}\int_{-\infty}^{\infty} \mathrm{tr}\!\left(\mathbf{G}(j\omega)^H \mathbf{G}(j\omega)\right)d\omega.$$

### 3. Hardy $\mathcal{H}_2$ and $\mathcal{H}_\infty$ Norms & Transpose Duality

Let $\mathbf{G}(s) \in \mathbb{C}^{p \times m}$ be a real rational, stable transfer matrix.

1. **The $\mathcal{H}_2$ norm** (finite **if and only if** $\mathbf{G}(s)$ is strictly proper, i.e., $\mathbf{D} = \mathbf{0}$, and has all poles in the open left half-plane $\operatorname{Re}(s) < 0$):
   $$\|\mathbf{G}\|_{\mathcal{H}_2} \triangleq \left(\frac{1}{2\pi}\int_{-\infty}^{\infty} \mathrm{tr}\!\left(\mathbf{G}(j\omega)^H \mathbf{G}(j\omega)\right)d\omega\right)^{1/2} = \left(\int_0^{\infty} \|\mathbf{g}(t)\|_F^2\,dt\right)^{1/2} = \sqrt{\sum_{i=1}^m \|\mathbf{g}_i\|_2^2}.$$
   *Physical & stochastic interpretations:* (i) the root-sum-of-squares impulse-response energy; (ii) the steady-state RMS output energy when each input channel is driven by independent unit-intensity white noise ($\mathbb{E}[\mathbf{w}(t)\mathbf{w}(\tau)^\top] = \mathbf{I}_m \delta(t - \tau)$).
   *Cross-reference to `4F3`:* Cambridge `4F3` omits the $\frac{1}{2\pi}$ factor in the definition, writing $\|\mathbf{G}\|_{2,\mathrm{4F3}} = \sqrt{2\pi}\,\|\mathbf{G}\|_{\mathcal{H}_2}$. Every factor of $\sqrt{2\pi}$ in §20.3 is reconciled explicitly.

   *Peak-to-energy bound:* For any input $\mathbf{u} \in L_2$ driving $\mathbf{y} = \mathbf{g} * \mathbf{u}$, the Cauchy–Schwarz inequality on each output channel $i$ gives
   $$|y_i(t)| = \left|\int_0^\infty \sum_{j=1}^m g_{ij}(\tau) u_j(t-\tau)\,d\tau\right| \le \left(\int_0^\infty \sum_{j=1}^m g_{ij}(\tau)^2\,d\tau\right)^{1/2} \|\mathbf{u}\|_2.$$
   Summing the squares over $i = 1, \dots, p$ and taking the supremum over $t$ yields the induced $L_2$-to-$L_\infty$ bound:
   $$\|\mathbf{y}\|_\infty \le \|\mathbf{G}\|_{\mathcal{H}_2}\,\|\mathbf{u}\|_2 = \frac{1}{\sqrt{2\pi}}\,\|\mathbf{G}\|_{2,\mathrm{4F3}}\,\|\mathbf{u}\|_2.$$

2. **The $\mathcal{H}_\infty$ norm** (defined for any proper, stable $\mathbf{G} \in \mathcal{RH}_\infty$):
   $$\|\mathbf{G}\|_\infty \triangleq \sup_{\omega \in \mathbb{R}} \bar{\sigma}(\mathbf{G}(j\omega)) = \sup_{\substack{\mathbf{u} \in L_2 \\ \mathbf{u} \neq \mathbf{0}}} \frac{\|\mathbf{y}\|_2}{\|\mathbf{u}\|_2},$$
   where $\bar{\sigma}(\mathbf{M}) = \sqrt{\lambda_{\max}(\mathbf{M}^H \mathbf{M})}$ is the largest singular value (matrix 2-norm, Ch. 01).
   *Equivalence of the two definitions (proof):* For any $\mathbf{u} \in L_2$, Parseval's theorem gives
   $$\|\mathbf{y}\|_2^2 = \frac{1}{2\pi}\int_{-\infty}^\infty \|\mathbf{G}(j\omega)\hat{\mathbf{u}}(j\omega)\|_2^2\,d\omega \le \frac{1}{2\pi}\int_{-\infty}^\infty \bar{\sigma}(\mathbf{G}(j\omega))^2 \|\hat{\mathbf{u}}(j\omega)\|_2^2\,d\omega \le \left(\sup_\omega \bar{\sigma}(\mathbf{G}(j\omega))\right)^2 \|\mathbf{u}\|_2^2,$$
   establishing the upper bound $\|\mathbf{y}\|_2 / \|\mathbf{u}\|_2 \le \sup_\omega \bar{\sigma}(\mathbf{G}(j\omega))$. Conversely, for any $\omega_0$ and unit right singular vector $\mathbf{v}$ attaining $\bar{\sigma}(\mathbf{G}(j\omega_0)) = \|\mathbf{G}(j\omega_0)\mathbf{v}\|_2$, concentrating the energy of $\hat{\mathbf{u}}(j\omega)$ into an arbitrarily narrow frequency band around $\pm\omega_0$ aligned with $\mathbf{v}$ drives $\|\mathbf{y}\|_2 / \|\mathbf{u}\|_2$ arbitrarily close to $\bar{\sigma}(\mathbf{G}(j\omega_0))$.

**Lemma 20.1 (Transpose Duality of $\mathcal{H}_2$ and $\mathcal{H}_\infty$ Norms).** *(Inline proof resolving `E-P0-15`, which cited an unincluded appendix proof in `4F3`.)* For any real rational stable transfer matrix $\mathbf{G}(s) \in \mathbb{C}^{p \times m}$:
1. If $\mathbf{G}$ is strictly proper, then $\|\mathbf{G}\|_{\mathcal{H}_2} = \|\mathbf{G}^\top\|_{\mathcal{H}_2}$ (and hence $\|\mathbf{G}\|_{2,\mathrm{4F3}} = \|\mathbf{G}^\top\|_{2,\mathrm{4F3}}$).
2. For any proper stable $\mathbf{G}$, $\|\mathbf{G}\|_\infty = \|\mathbf{G}^\top\|_\infty$.

*Proof.*
1. For any real rational $\mathbf{G}(s)$, evaluating at $s = j\omega$ yields the complex matrix $\mathbf{M} = \mathbf{G}(j\omega)$. Note that $\mathbf{G}(j\omega)^\top$ is the ordinary transpose (no conjugation), while $\mathbf{G}(j\omega)^H = \overline{\mathbf{G}(j\omega)}^\top$. Using $\mathrm{tr}(\mathbf{A}^\top) = \mathrm{tr}(\mathbf{A})$ and $\mathrm{tr}(\mathbf{A}\mathbf{B}) = \mathrm{tr}(\mathbf{B}\mathbf{A})$:
   $$\mathrm{tr}\!\left((\mathbf{M}^\top)^H \mathbf{M}^\top\right) = \mathrm{tr}\!\left(\overline{\mathbf{M}}\,\mathbf{M}^\top\right) = \mathrm{tr}\!\left((\overline{\mathbf{M}}\,\mathbf{M}^\top)^\top\right) = \mathrm{tr}\!\left(\mathbf{M}\,\mathbf{M}^H\right) = \mathrm{tr}\!\left(\mathbf{M}^H \mathbf{M}\right).$$
   (Equivalently, both sides equal the squared Frobenius norm $\sum_{i,j} |M_{ij}|^2$, which is manifestly invariant under transposition.) Integrating over $\omega \in (-\infty, \infty)$ and taking the square root yields $\|\mathbf{G}^\top\|_{\mathcal{H}_2} = \|\mathbf{G}\|_{\mathcal{H}_2}$.
2. For any matrix $\mathbf{M} \in \mathbb{C}^{p \times m}$ with singular value decomposition $\mathbf{M} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^H$, the transpose satisfies $\mathbf{M}^\top = \overline{\mathbf{V}}\,\boldsymbol{\Sigma}^\top \mathbf{U}^\top = \overline{\mathbf{V}}\,\boldsymbol{\Sigma}^\top (\overline{\mathbf{U}})^H$. Because $\overline{\mathbf{V}}$ and $\overline{\mathbf{U}}$ are unitary, the nonzero singular values of $\mathbf{M}^\top$ coincide identically with those of $\mathbf{M}$, so $\bar{\sigma}(\mathbf{G}(j\omega)^\top) = \bar{\sigma}(\mathbf{G}(j\omega))$ for every $\omega \in \mathbb{R}$. Taking $\sup_{\omega \in \mathbb{R}}$ completes the proof. $\square$

*State-space transpose realization:* If $\mathbf{G}(s) = \mathbf{D} + \mathbf{C}(s\mathbf{I} - \mathbf{A})^{-1}\mathbf{B}$, then
$$\mathbf{G}(s)^\top = \mathbf{D}^\top + \mathbf{B}^\top (s\mathbf{I} - \mathbf{A}^\top)^{-1}\mathbf{C}^\top,$$
so transposing a transfer matrix swaps $(\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D}) \mapsto (\mathbf{A}^\top, \mathbf{C}^\top, \mathbf{B}^\top, \mathbf{D}^\top)$, turning controllability into observability and state-feedback problems into estimation problems.

### 4. Congruence Transformations & the Schur Complement Lemma

For any symmetric matrix $\mathbf{M} = \mathbf{M}^\top \in \mathbb{R}^{d \times d}$ and any invertible matrix $\mathbf{T} \in \mathbb{R}^{d \times d}$:
$$\mathbf{M} \succeq \mathbf{0} \iff \mathbf{T}^\top \mathbf{M} \mathbf{T} \succeq \mathbf{0}, \qquad \mathbf{M} \succ \mathbf{0} \iff \mathbf{T}^\top \mathbf{M} \mathbf{T} \succ \mathbf{0},$$
because for every $\mathbf{v} \neq \mathbf{0}$, setting $\mathbf{w} = \mathbf{T}\mathbf{v} \neq \mathbf{0}$ gives $\mathbf{v}^\top (\mathbf{T}^\top \mathbf{M} \mathbf{T}) \mathbf{v} = \mathbf{w}^\top \mathbf{M} \mathbf{w}$. (Equivalently, Sylvester's law of inertia preserves the counts of positive, zero, and negative eigenvalues.)

**Lemma 20.2 (Schur Complement).** Let $\mathbf{Q} = \mathbf{Q}^\top \in \mathbb{R}^{n \times n}$, $\mathbf{R} = \mathbf{R}^\top \in \mathbb{R}^{m \times m}$, and $\mathbf{S} \in \mathbb{R}^{n \times m}$, and suppose $\mathbf{R}$ is invertible. Define the **Schur complement** of $\mathbf{R}$ as $\mathbf{Q} - \mathbf{S}\mathbf{R}^{-1}\mathbf{S}^\top$. Then:
1. $\begin{bmatrix}\mathbf{Q} & \mathbf{S} \\ \mathbf{S}^\top & \mathbf{R}\end{bmatrix} \succeq \mathbf{0} \iff \mathbf{R} \succ \mathbf{0} \text{ and } \mathbf{Q} - \mathbf{S}\mathbf{R}^{-1}\mathbf{S}^\top \succeq \mathbf{0}$ (and analogously with strict $\succ$);
2. $\begin{bmatrix}\mathbf{Q} & \mathbf{S} \\ \mathbf{S}^\top & \mathbf{R}\end{bmatrix} \preceq \mathbf{0} \iff \mathbf{R} \prec \mathbf{0} \text{ and } \mathbf{Q} - \mathbf{S}\mathbf{R}^{-1}\mathbf{S}^\top \preceq \mathbf{0}$ (and analogously with strict $\prec$).

*Proof.* Define the invertible block-unitriangular matrix $\mathbf{T} = \begin{bmatrix}\mathbf{I}_n & \mathbf{0} \\ -\mathbf{R}^{-1}\mathbf{S}^\top & \mathbf{I}_m\end{bmatrix}$. Direct block multiplication gives the congruence diagonalization:
$$\mathbf{T}^\top \begin{bmatrix}\mathbf{Q} & \mathbf{S} \\ \mathbf{S}^\top & \mathbf{R}\end{bmatrix} \mathbf{T} = \begin{bmatrix}\mathbf{I}_n & -\mathbf{S}\mathbf{R}^{-1} \\ \mathbf{0} & \mathbf{I}_m\end{bmatrix} \begin{bmatrix}\mathbf{Q} - \mathbf{S}\mathbf{R}^{-1}\mathbf{S}^\top & \mathbf{S} \\ \mathbf{0} & \mathbf{R}\end{bmatrix} = \begin{bmatrix}\mathbf{Q} - \mathbf{S}\mathbf{R}^{-1}\mathbf{S}^\top & \mathbf{0} \\ \mathbf{0} & \mathbf{R}\end{bmatrix}.$$
A block-diagonal symmetric matrix is PSD (resp. PD, NSD, ND) if and only if each diagonal block is PSD (resp. PD, NSD, ND). Since $\mathbf{R}$ is assumed invertible, $\mathbf{R} \succeq \mathbf{0} \iff \mathbf{R} \succ \mathbf{0}$ and $\mathbf{R} \preceq \mathbf{0} \iff \mathbf{R} \prec \mathbf{0}$. $\square$

*(Remark: Symmetrically, if $\mathbf{Q}$ is invertible, congruence with $\begin{bmatrix}\mathbf{I}_n & -\mathbf{Q}^{-1}\mathbf{S} \\ \mathbf{0} & \mathbf{I}_m\end{bmatrix}$ gives the complementary equivalence in terms of $\mathbf{Q}$ and $\mathbf{R} - \mathbf{S}^\top \mathbf{Q}^{-1}\mathbf{S}$.)*

---

### Worked Example 20.1 — Hardy $\mathcal{H}_2/\mathcal{H}_\infty$ Norms, Bounded Real Threshold & $2 \times 2$ Duality

**(a) First-order system $G(s) = \frac{b}{s + a}$ with $a = 2, b = 3$** (realized by $A = -2, B = 3, C = 1, D = 0$):
- *Time-domain $\mathcal{H}_2$ norm:* Impulse response $g(t) = 3e^{-2t}$ ($t \ge 0$), so
  $$\|G\|_{\mathcal{H}_2}^2 = \int_0^\infty 9e^{-4t}\,dt = \frac{9}{4} \implies \|G\|_{\mathcal{H}_2} = \frac{|b|}{\sqrt{2a}} = \frac{3}{2} = 1.500000.$$
- *Frequency-domain check:* $|G(j\omega)|^2 = \frac{9}{4 + \omega^2}$, giving $\int_{-\infty}^\infty \frac{9}{4+\omega^2}\,d\omega = \frac{9}{2}\pi$, so $\|\mathbf{G}\|_{2,\mathrm{4F3}} = \sqrt{\frac{9\pi}{2}} = 1.5\sqrt{2\pi} \approx 3.759942$, and dividing by $\sqrt{2\pi}$ recovers $1.5$.
- *Lyapunov check:* $A^\top L + LA + C^\top C = 0 \implies -4L + 1 = 0 \implies L = \frac{1}{4}$, so $\sqrt{B^\top L B} = \sqrt{9 \cdot \frac{1}{4}} = 1.5$.
- *$\mathcal{H}_\infty$ norm & Bounded Real threshold:* $|G(j\omega)| = \frac{3}{\sqrt{4 + \omega^2}}$ attains its maximum at $\omega = 0$: $\|G\|_\infty = \frac{3}{2} = 1.5$. The Bounded Real Riccati equation $(-2a)X + C^2 + \gamma^{-2}B^2 X^2 = 0$, i.e., $\frac{9}{\gamma^2}X^2 - 4X + 1 = 0$, has discriminant $\Delta = 16 - \frac{36}{\gamma^2}$:
  - $\gamma = 1.4$: $\Delta = -2.367347 < 0$ (no real solution $X$ — infeasible);
  - $\gamma = 1.5$: $\Delta = 0.000000$ (double root $X = \frac{1}{2}$, exact boundary $\|G\|_\infty = 1.5$);
  - $\gamma = 2.0$: $\Delta = 7.000000 > 0$ (two positive roots; stabilising solution exists).

**(b) Coupled $2 \times 2$ MIMO duality check:** Let
$$\mathbf{A} = \begin{bmatrix}-1 & 0.5 \\ 0 & -3\end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix}1 & 0 \\ 1 & 2\end{bmatrix}, \quad \mathbf{C} = \begin{bmatrix}1 & -1 \\ 0.5 & 1\end{bmatrix}, \quad \mathbf{D} = \mathbf{0}.$$
Solving the observability Lyapunov equation $\mathbf{A}^\top \mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0}$ (where $\mathbf{C}^\top\mathbf{C} = \begin{bmatrix}1.25 & -0.5 \\ -0.5 & 2\end{bmatrix}$) gives
$$\mathbf{L} = \begin{bmatrix}0.625000 & -0.046875 \\ -0.046875 & 0.325521\end{bmatrix}, \qquad \mathrm{tr}(\mathbf{B}^\top \mathbf{L} \mathbf{B}) = 2.1588541667.$$
Solving the dual controllability Lyapunov equation $\mathbf{A}\mathbf{P} + \mathbf{P}\mathbf{A}^\top + \mathbf{B}\mathbf{B}^\top = \mathbf{0}$ (where $\mathbf{B}\mathbf{B}^\top = \begin{bmatrix}1 & 1 \\ 1 & 5\end{bmatrix}$) gives
$$\mathbf{P} = \begin{bmatrix}0.677083 & 0.354167 \\ 0.354167 & 0.833333\end{bmatrix}, \qquad \mathrm{tr}(\mathbf{C}\mathbf{P}\mathbf{C}^\top) = 2.1588541667.$$
Thus $\|\mathbf{G}\|_{\mathcal{H}_2} = \|\mathbf{G}^\top\|_{\mathcal{H}_2} = \sqrt{2.1588541667} = 1.469304$ (or $\|\mathbf{G}\|_{2,\mathrm{4F3}} = 3.682999$). At $\omega = 1.7\,\mathrm{rad/s}$, direct evaluation confirms $\bar{\sigma}(\mathbf{G}(1.7j)) = \bar{\sigma}(\mathbf{G}(1.7j)^\top) = 0.934308$.

---

## `20.1` Linearisation, $e^{\mathbf{A}t}$, Controllability/Observability Gramians, Luenberger & Separation Principle

### 1. State-Space Models & Jacobian Linearisation

A continuous-time nonlinear dynamical system in standard state-space form satisfies
$$\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t), t), \qquad \mathbf{y}(t) = \mathbf{g}(\mathbf{x}(t), \mathbf{u}(t), t),$$
where $\mathbf{x}(t) \in \mathbb{R}^n$ is the state (capturing all memory needed to determine future states given future inputs), $\mathbf{u}(t) \in \mathbb{R}^m$ is the control input, and $\mathbf{y}(t) \in \mathbb{R}^p$ is a memoryless output.

**Explicit Jacobian linearisation:** For a time-invariant system, let $(\mathbf{x}_e, \mathbf{u}_e)$ be an equilibrium point satisfying $\mathbf{f}(\mathbf{x}_e, \mathbf{u}_e) = \mathbf{0}$, with $\mathbf{y}_e = \mathbf{g}(\mathbf{x}_e, \mathbf{u}_e)$. Define small perturbations $\delta\mathbf{x} = \mathbf{x} - \mathbf{x}_e$, $\delta\mathbf{u} = \mathbf{u} - \mathbf{u}_e$, and $\delta\mathbf{y} = \mathbf{y} - \mathbf{y}_e$. Taking a first-order multivariable Taylor expansion yields the linear time-invariant (LTI) approximation:
$$\delta\dot{\mathbf{x}} \approx \mathbf{A}\,\delta\mathbf{x} + \mathbf{B}\,\delta\mathbf{u}, \qquad \delta\mathbf{y} \approx \mathbf{C}\,\delta\mathbf{x} + \mathbf{D}\,\delta\mathbf{u},$$
where the four Jacobian matrices are evaluated at $(\mathbf{x}_e, \mathbf{u}_e)$:
$$\mathbf{A} = \left.\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right|_e \in \mathbb{R}^{n\times n}, \quad \mathbf{B} = \left.\frac{\partial \mathbf{f}}{\partial \mathbf{u}}\right|_e \in \mathbb{R}^{n\times m}, \quad \mathbf{C} = \left.\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\right|_e \in \mathbb{R}^{p\times n}, \quad \mathbf{D} = \left.\frac{\partial \mathbf{g}}{\partial \mathbf{u}}\right|_e \in \mathbb{R}^{p\times m},$$
with entries $A_{ij} = \partial f_i / \partial x_j$ and $B_{ij} = \partial f_i / \partial u_j$ (fixing `3F2/State-Space Models.md` L15, which wrote $u_2$ for $u_m$ and omitted the derivative dot on $\delta\dot{\mathbf{x}}$).

**Implicit state equations:** When mechanics or circuits yield an implicit differential equation $\mathbf{F}(\dot{\mathbf{x}}, \mathbf{x}, \mathbf{u}) = \mathbf{0}$ around equilibrium $(\mathbf{0}, \mathbf{x}_e, \mathbf{u}_e)$ satisfying $\mathbf{F}(\mathbf{0}, \mathbf{x}_e, \mathbf{u}_e) = \mathbf{0}$, linearisation gives
$$\mathbf{E}_0\,\delta\dot{\mathbf{x}} + \mathbf{M}_0\,\delta\mathbf{x} + \mathbf{N}_0\,\delta\mathbf{u} \approx \mathbf{0},$$
where $\mathbf{E}_0 = \partial\mathbf{F}/\partial\dot{\mathbf{x}}|_e$, $\mathbf{M}_0 = \partial\mathbf{F}/\partial\mathbf{x}|_e$, and $\mathbf{N}_0 = \partial\mathbf{F}/\partial\mathbf{u}|_e$. Whenever $\mathbf{E}_0$ is invertible,
$$\delta\dot{\mathbf{x}} \approx -\mathbf{E}_0^{-1}\mathbf{M}_0\,\delta\mathbf{x} - \mathbf{E}_0^{-1}\mathbf{N}_0\,\delta\mathbf{u}.$$
*(We use $\mathbf{E}_0, \mathbf{M}_0, \mathbf{N}_0$ here to avoid colliding with observer gain $\mathbf{L}$ and MPC matrices $\mathbf{M}, \mathbf{N}$.)*

### 2. Transfer Matrix, State Transition Matrix $e^{\mathbf{A}t}$ & System Properties

Taking the unilateral Laplace transform of the LTI system $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, $\mathbf{y} = \mathbf{C}\mathbf{x} + \mathbf{D}\mathbf{u}$ with initial condition $\mathbf{x}(0) = \mathbf{x}_0$ yields
$$(s\mathbf{I}_n - \mathbf{A})\mathbf{X}(s) = \mathbf{x}_0 + \mathbf{B}\mathbf{U}(s) \implies \mathbf{Y}(s) = \underbrace{\mathbf{C}(s\mathbf{I}_n - \mathbf{A})^{-1}\mathbf{x}_0}_{\text{initial-condition response}} + \underbrace{\bigl(\mathbf{D} + \mathbf{C}(s\mathbf{I}_n - \mathbf{A})^{-1}\mathbf{B}\bigr)\mathbf{U}(s)}_{\text{forced input response}}.$$
The **transfer function matrix** (for $\mathbf{x}_0 = \mathbf{0}$) is
$$\mathbf{G}(s) = \mathbf{D} + \mathbf{C}(s\mathbf{I}_n - \mathbf{A})^{-1}\mathbf{B} = \mathbf{D} + \frac{\mathbf{C}\,\operatorname{adj}(s\mathbf{I}_n - \mathbf{A})\,\mathbf{B}}{\det(s\mathbf{I}_n - \mathbf{A})}.$$
Because poles occur only where $(s\mathbf{I}_n - \mathbf{A})$ is singular (and pole–zero cancellations may occur if the realisation is non-minimal),
$$\{\text{poles of } \mathbf{G}(s)\} \subseteq \sigma(\mathbf{A}) = \{\lambda : \det(\lambda\mathbf{I}_n - \mathbf{A}) = 0\}.$$

**State transition matrix:** For $\mathbf{u}(t) = \mathbf{0}$, expanding $(s\mathbf{I}_n - \mathbf{A})^{-1} = s^{-1}(\mathbf{I}_n - s^{-1}\mathbf{A})^{-1} = \sum_{k=0}^\infty \mathbf{A}^k s^{-(k+1)}$ (valid for $|s| > \|\mathbf{A}\|_2$) and inverting term-by-term yields
$$\boldsymbol{\Phi}(t) \triangleq \mathcal{L}^{-1}\{(s\mathbf{I}_n - \mathbf{A})^{-1}\} = \sum_{k=0}^{\infty} \frac{\mathbf{A}^k t^k}{k!} = e^{\mathbf{A}t}, \qquad \mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0.$$

Key properties of $e^{\mathbf{A}t}$:
1. **Change of coordinates:** If $\mathbf{z} = \mathbf{T}\mathbf{x}$ ($\mathbf{T}$ invertible), then $\dot{\mathbf{z}} = \bar{\mathbf{A}}\mathbf{z}$ with $\bar{\mathbf{A}} = \mathbf{T}\mathbf{A}\mathbf{T}^{-1}$, and since $\mathbf{A}^k = \mathbf{T}^{-1}\bar{\mathbf{A}}^k\mathbf{T}$, we have $e^{\mathbf{A}t} = \mathbf{T}^{-1}e^{\bar{\mathbf{A}}t}\mathbf{T}$. In particular, if $\mathbf{A}$ is diagonalizable with $\mathbf{A} = \mathbf{W}\boldsymbol{\Lambda}\mathbf{W}^{-1}$ ($\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$), then $e^{\mathbf{A}t} = \mathbf{W}\operatorname{diag}(e^{\lambda_1 t}, \dots, e^{\lambda_n t})\mathbf{W}^{-1}$.
2. **Semigroup property:** $e^{\mathbf{A}(t_1 + t_2)} = e^{\mathbf{A}t_1}e^{\mathbf{A}t_2} = e^{\mathbf{A}t_2}e^{\mathbf{A}t_1}$.
3. **Inverse:** $(e^{\mathbf{A}t})^{-1} = e^{-\mathbf{A}t}$ (always invertible for every finite $t \in \mathbb{R}$).
4. **Derivative:** $\frac{d}{dt}e^{\mathbf{A}t} = \mathbf{A}e^{\mathbf{A}t} = e^{\mathbf{A}t}\mathbf{A}$.
5. **Integral:** $\int_0^t e^{\mathbf{A}\tau}\,d\tau = \sum_{k=0}^\infty \frac{\mathbf{A}^k t^{k+1}}{(k+1)!}$. If $\det(\mathbf{A}) \neq 0$, this equals $\mathbf{A}^{-1}(e^{\mathbf{A}t} - \mathbf{I}_n) = (e^{\mathbf{A}t} - \mathbf{I}_n)\mathbf{A}^{-1}$.

**Convolution integral & impulse response:** Integrating $\frac{d}{d\tau}\bigl(e^{-\mathbf{A}\tau}\mathbf{x}(\tau)\bigr) = e^{-\mathbf{A}\tau}\mathbf{B}\mathbf{u}(\tau)$ from $0$ to $t$ and multiplying by $e^{\mathbf{A}t}$ gives
$$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t - \tau)}\mathbf{B}\mathbf{u}(\tau)\,d\tau, \qquad \mathbf{y}(t) = \mathbf{C}e^{\mathbf{A}t}\mathbf{x}_0 + \mathbf{D}\mathbf{u}(t) + \int_0^t \mathbf{C}e^{\mathbf{A}(t - \tau)}\mathbf{B}\mathbf{u}(\tau)\,d\tau.$$
Thus the impulse response matrix is $\mathbf{g}(t) = \mathbf{D}\delta(t) + \mathbf{C}e^{\mathbf{A}t}\mathbf{B}$ for $t \ge 0$ ($\mathbf{0}$ for $t < 0$), and $\mathbf{G}(s) = \mathcal{L}\{\mathbf{g}(t)\}$.

**Internal stability & phase portraits:** Let $\lambda_i = \sigma_i + j\omega_i$ be the eigenvalues of $\mathbf{A}$. Since $|e^{\lambda_i t}| = e^{\sigma_i t}$:
- **Asymptotically stable (Hurwitz):** $\mathbf{x}(t) \to \mathbf{0}$ as $t \to \infty$ for all $\mathbf{x}_0$ **if and only if** $\operatorname{Re}(\lambda_i) < 0$ for all $i = 1, \dots, n$.
- **Marginally stable:** $\mathbf{x}(t)$ remains bounded as $t \to \infty$ for all $\mathbf{x}_0$ **if and only if** $\operatorname{Re}(\lambda_i) \le 0$ for all $i$ and every eigenvalue with $\operatorname{Re}(\lambda_i) = 0$ is **semi-simple** (geometric multiplicity equals algebraic multiplicity, i.e., no nontrivial Jordan blocks on the imaginary axis — correcting `3F2/State-Space Models.md` L154, which stated "no repeated eigenvalues", ruling out diagonalizable cases like $\operatorname{diag}(j, -j, j, -j)$).
- **Nonlinear caveat:** Far from equilibria, linearisation breaks down; nonlinear systems may exhibit **limit cycles** (isolated closed periodic trajectories to which nearby trajectories converge or from which they repel).

**Sinusoidal steady state:** For an asymptotically stable LTI system driven by $u_k(t) = A_k \cos(\omega_0 t + \theta_k)$ ($k = 1, \dots, m$), the steady-state output is $y_i(t) \to B_i \cos(\omega_0 t + \phi_i)$ with phasor $B_i e^{j\phi_i} = \sum_{k=1}^m G_{ik}(j\omega_0) A_k e^{j\theta_k}$.

**Composite state-space interconnections:** Given $\mathbf{G}_1 = (\mathbf{A}_1, \mathbf{B}_1, \mathbf{C}_1, \mathbf{D}_1)$ and $\mathbf{G}_2 = (\mathbf{A}_2, \mathbf{B}_2, \mathbf{C}_2, \mathbf{D}_2)$ with stacked state $\mathbf{x} = [\mathbf{x}_1^\top, \mathbf{x}_2^\top]^\top$:
- **Cascade** ($\mathbf{Y} = \mathbf{G}_2\mathbf{G}_1\mathbf{U}$):
  $$\mathbf{A} = \begin{bmatrix}\mathbf{A}_1 & \mathbf{0} \\ \mathbf{B}_2\mathbf{C}_1 & \mathbf{A}_2\end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix}\mathbf{B}_1 \\ \mathbf{B}_2\mathbf{D}_1\end{bmatrix}, \quad \mathbf{C} = \begin{bmatrix}\mathbf{D}_2\mathbf{C}_1 & \mathbf{C}_2\end{bmatrix}, \quad \mathbf{D} = \mathbf{D}_2\mathbf{D}_1.$$
- **Parallel** ($\mathbf{Y} = (\mathbf{G}_1 + \mathbf{G}_2)\mathbf{U}$):
  $$\mathbf{A} = \begin{bmatrix}\mathbf{A}_1 & \mathbf{0} \\ \mathbf{0} & \mathbf{A}_2\end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix}\mathbf{B}_1 \\ \mathbf{B}_2\end{bmatrix}, \quad \mathbf{C} = \begin{bmatrix}\mathbf{C}_1 & \mathbf{C}_2\end{bmatrix}, \quad \mathbf{D} = \mathbf{D}_1 + \mathbf{D}_2.$$
- **Negative feedback** ($\mathbf{u}_1 = \mathbf{r} - \mathbf{y}_2$, $\mathbf{u}_2 = \mathbf{y}_1$, with $\mathbf{D}_2 = \mathbf{0}$ for well-posedness): the closed-loop transfer function from $\mathbf{r}$ to $\mathbf{y}_1$ is $\mathbf{G}_1(\mathbf{I} + \mathbf{G}_2\mathbf{G}_1)^{-1}$ *(fixing `3F2/State-Space Models.md` L220, which wrote a minus sign $1 - G_2 G_1$ for a negative-feedback loop!)*, realized by
  $$\mathbf{A} = \begin{bmatrix}\mathbf{A}_1 & -\mathbf{B}_1\mathbf{C}_2 \\ \mathbf{B}_2\mathbf{C}_1 & \mathbf{A}_2 - \mathbf{B}_2\mathbf{D}_1\mathbf{C}_2\end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix}\mathbf{B}_1 \\ \mathbf{B}_2\mathbf{D}_1\end{bmatrix}, \quad \mathbf{C} = \begin{bmatrix}\mathbf{C}_1 & -\mathbf{D}_1\mathbf{C}_2\end{bmatrix}, \quad \mathbf{D} = \mathbf{D}_1.$$

### 3. Controllability, Observability & Gramians

#### Controllability Matrix & Reachable Subspace *(Resolves `E-P0-12`)*

A state-space pair $(\mathbf{A}, \mathbf{B})$ is **controllable** if for any initial state $\mathbf{x}_0 \in \mathbb{R}^n$ and target state $\mathbf{x}_1 \in \mathbb{R}^n$, there exists a finite time $t_1 > 0$ and input $\mathbf{u}: [0, t_1] \to \mathbb{R}^m$ steering $\mathbf{x}(0) = \mathbf{x}_0$ to $\mathbf{x}(t_1) = \mathbf{x}_1$.

Using the Cayley–Hamilton expansion $e^{\mathbf{A}(t_1 - \tau)} = \sum_{k=0}^{n-1} \beta_k(t_1 - \tau)\mathbf{A}^k$ inside the convolution integral (correcting `3F2/Controllability and State Feedback.md` L15, which wrote $u(t-\tau)$ inside $e^{A(t-\tau)}Bu(t-\tau)$):
$$\mathbf{x}_1 - e^{\mathbf{A}t_1}\mathbf{x}_0 = \int_0^{t_1} e^{\mathbf{A}(t_1 - \tau)}\mathbf{B}\mathbf{u}(\tau)\,d\tau = \underbrace{\begin{bmatrix}\mathbf{B} & \mathbf{A}\mathbf{B} & \cdots & \mathbf{A}^{n-1}\mathbf{B}\end{bmatrix}}_{\mathcal{C}\,\in\,\mathbb{R}^{n \times nm}} \begin{bmatrix}\int_0^{t_1}\beta_0(t_1-\tau)\mathbf{u}(\tau)\,d\tau \\ \vdots \\ \int_0^{t_1}\beta_{n-1}(t_1-\tau)\mathbf{u}(\tau)\,d\tau\end{bmatrix}.$$

- **Controllability (Kalman) rank test:** $(\mathbf{A}, \mathbf{B})$ is controllable **if and only if** $\operatorname{rank}(\mathcal{C}) = n$.
- **Reachable subspace (`E-P0-12` fix):** From $\mathbf{x}_0 = \mathbf{0}$, every reachable state lies in the **column space (image)** $\operatorname{Im}(\mathcal{C})$ — *not* the left-null space $(\operatorname{Im}\mathcal{C})^\perp = \operatorname{Ker}(\mathcal{C}^\top)$, which is precisely the **uncontrollable** subspace! (Source `3F2/Controllability and State Feedback.md` L12 erroneously stated "Any state in the left-null space of $P$ is reachable", contradicting L101–102 of the same file.)

#### Controllability Gramian & Minimum-Energy Control Law

Define the finite-horizon **controllability Gramian**
$$\mathbf{W}_c(t_1) \triangleq \int_0^{t_1} e^{\mathbf{A}\tau}\mathbf{B}\mathbf{B}^\top e^{\mathbf{A}^\top\tau}\,d\tau \in \mathbb{R}^{n \times n},$$
which is symmetric PSD ($\mathbf{W}_c(t_1) \succeq \mathbf{0}$). It is strictly positive definite ($\mathbf{W}_c(t_1) \succ \mathbf{0}$) for all $t_1 > 0$ **if and only if** $(\mathbf{A}, \mathbf{B})$ is controllable.

**Theorem 20.3 (Minimum-Energy Transfer).** Suppose $\mathbf{W}_c(t_1) \succ \mathbf{0}$. Among all inputs $\mathbf{u} \in L_2([0, t_1], \mathbb{R}^m)$ transferring $\mathbf{x}(0) = \mathbf{0}$ to $\mathbf{x}(t_1) = \mathbf{x}_1$, the unique minimiser of the input energy $\int_0^{t_1} \mathbf{u}(t)^\top \mathbf{u}(t)\,dt$ is
$$\mathbf{u}_o(t) = \mathbf{B}^\top e^{\mathbf{A}^\top(t_1 - t)}\mathbf{W}_c(t_1)^{-1}\mathbf{x}_1,$$
achieving minimum energy
$$\int_0^{t_1} \mathbf{u}_o(t)^\top \mathbf{u}_o(t)\,dt = \mathbf{x}_1^\top \mathbf{W}_c(t_1)^{-1}\mathbf{x}_1.$$

*Proof.* First verify feasibility by substitution ($\tau = t_1 - t$):
$$\mathbf{x}(t_1) = \int_0^{t_1} e^{\mathbf{A}(t_1 - t)}\mathbf{B}\mathbf{B}^\top e^{\mathbf{A}^\top(t_1 - t)}\,dt\;\mathbf{W}_c(t_1)^{-1}\mathbf{x}_1 = \mathbf{W}_c(t_1)\mathbf{W}_c(t_1)^{-1}\mathbf{x}_1 = \mathbf{x}_1.$$
Second, let $\mathbf{u}(t) = \mathbf{u}_o(t) + \delta\mathbf{u}(t)$ be any other feasible input transferring $\mathbf{0}$ to $\mathbf{x}_1$. Then $\int_0^{t_1} e^{\mathbf{A}(t_1 - t)}\mathbf{B}\,\delta\mathbf{u}(t)\,dt = \mathbf{0}$. Taking the inner product with $\mathbf{W}_c(t_1)^{-1}\mathbf{x}_1$ gives orthogonality:
$$\int_0^{t_1} \mathbf{u}_o(t)^\top \delta\mathbf{u}(t)\,dt = \mathbf{x}_1^\top \mathbf{W}_c(t_1)^{-1} \int_0^{t_1} e^{\mathbf{A}(t_1 - t)}\mathbf{B}\,\delta\mathbf{u}(t)\,dt = 0.$$
Hence
$$\int_0^{t_1} \|\mathbf{u}(t)\|_2^2\,dt = \int_0^{t_1} \|\mathbf{u}_o(t)\|_2^2\,dt + \int_0^{t_1} \|\delta\mathbf{u}(t)\|_2^2\,dt \ge \int_0^{t_1} \|\mathbf{u}_o(t)\|_2^2\,dt,$$
with equality iff $\delta\mathbf{u} = \mathbf{0}$ a.e. Finally, substituting $\mathbf{u}_o$ into the energy integral yields $\mathbf{x}_1^\top \mathbf{W}_c(t_1)^{-1}\mathbf{W}_c(t_1)\mathbf{W}_c(t_1)^{-1}\mathbf{x}_1 = \mathbf{x}_1^\top \mathbf{W}_c(t_1)^{-1}\mathbf{x}_1$. $\square$

*(Interpretation: directions along eigenvectors of $\mathbf{W}_c(t_1)$ with tiny eigenvalues require enormous energy $\mathbf{x}_1^\top \mathbf{W}_c^{-1}\mathbf{x}_1$ to reach.)* If $\mathbf{A}$ is Hurwitz, $\mathbf{W}_{c,\infty} = \lim_{t_1\to\infty}\mathbf{W}_c(t_1)$ exists and uniquely solves the Lyapunov equation $\mathbf{A}\mathbf{W}_{c,\infty} + \mathbf{W}_{c,\infty}\mathbf{A}^\top + \mathbf{B}\mathbf{B}^\top = \mathbf{0}$.

#### Observability Matrix & Observability Gramian

A pair $(\mathbf{A}, \mathbf{C})$ is **observable** if the initial state $\mathbf{x}_0$ can be uniquely determined from $\mathbf{u}(\tau)$ and $\mathbf{y}(\tau)$ over a finite interval $[0, T]$. If two initial states $\mathbf{x}_0 \neq \mathbf{x}_1$ produce identical outputs, then $\mathbf{C}e^{\mathbf{A}t}(\mathbf{x}_1 - \mathbf{x}_0) = \mathbf{0}$ for all $t \in [0, T]$. Differentiating $\mathbf{y}(t)$ repeatedly at $t = 0$ yields
$$\begin{bmatrix}\mathbf{y}(t) \\ \dot{\mathbf{y}}(t) \\ \vdots \\ \mathbf{y}^{(n-1)}(t)\end{bmatrix} = \underbrace{\begin{bmatrix}\mathbf{C} \\ \mathbf{C}\mathbf{A} \\ \vdots \\ \mathbf{C}\mathbf{A}^{n-1}\end{bmatrix}}_{\mathcal{O}\,\in\,\mathbb{R}^{np \times n}} \mathbf{x}(t) + \begin{bmatrix}\mathbf{0} \\ \mathbf{C}\mathbf{B}\mathbf{u}(t) \\ \vdots \\ \sum_{k=0}^{n-2}\mathbf{C}\mathbf{A}^{n-2-k}\mathbf{B}\mathbf{u}^{(k)}(t)\end{bmatrix}.$$
By Cayley–Hamilton, higher rows $\mathbf{C}\mathbf{A}^r$ ($r \ge n$) add no rank beyond $\mathcal{O}$. Thus:
- $(\mathbf{A}, \mathbf{C})$ is observable **if and only if** $\operatorname{rank}(\mathcal{O}) = n$.
- The **unobservable subspace** is $\operatorname{Ker}(\mathcal{O})$; the **observable subspace** is $(\operatorname{Ker}\mathcal{O})^\perp = \operatorname{Im}(\mathcal{O}^\top)$.

For $\mathbf{u} = \mathbf{0}$, the output energy over $[0, T]$ is $\int_0^T \|\mathbf{y}(t)\|_2^2\,dt = \mathbf{x}_0^\top \mathbf{W}_o(T)\mathbf{x}_0$, defining the **observability Gramian**
$$\mathbf{W}_o(T) \triangleq \int_0^T e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t}\,dt \succeq \mathbf{0}.$$
$\mathbf{W}_o(T) \succ \mathbf{0}$ for all $T > 0$ **if and only if** $(\mathbf{A}, \mathbf{C})$ is observable. If $\mathbf{A}$ is Hurwitz, $\mathbf{W}_\infty = \int_0^\infty e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t}\,dt$ exists and satisfies the **continuous-time Lyapunov equation**:
$$\mathbf{A}^\top\mathbf{W}_\infty + \mathbf{W}_\infty\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0}.$$
*Proof:* Differentiate under the integral sign using $\frac{d}{dt}(e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t}) = \mathbf{A}^\top e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t} + e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t}\mathbf{A}$:
$$\mathbf{A}^\top\mathbf{W}_\infty + \mathbf{W}_\infty\mathbf{A} = \int_0^\infty \frac{d}{dt}\!\left(e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t}\right)dt = \left[e^{\mathbf{A}^\top t}\mathbf{C}^\top\mathbf{C}e^{\mathbf{A}t}\right]_0^\infty = \mathbf{0} - \mathbf{C}^\top\mathbf{C},$$
where the upper limit vanishes because all eigenvalues of $\mathbf{A}$ have strictly negative real parts. $\square$

### 4. State Feedback, Luenberger Observers, Separation Principle & Kalman Decomposition

- **State-feedback regulation:** With $\mathbf{u} = -\mathbf{K}\mathbf{x} + \mathbf{M}\mathbf{r}$, the closed-loop dynamics are $\dot{\mathbf{x}} = (\mathbf{A} - \mathbf{B}\mathbf{K})\mathbf{x} + \mathbf{B}\mathbf{M}\mathbf{r}$. The eigenvalues of $\mathbf{A} - \mathbf{B}\mathbf{K}$ can be placed arbitrarily (subject to complex-conjugate symmetry for real $\mathbf{K}$) **if and only if** $(\mathbf{A}, \mathbf{B})$ is controllable. At steady state ($\dot{\mathbf{x}} = \mathbf{0}$), $\mathbf{y}_{\mathrm{ss}} = \mathbf{C}(-\mathbf{A} + \mathbf{B}\mathbf{K})^{-1}\mathbf{B}\mathbf{M}\mathbf{r}$, so choosing feedforward $\mathbf{M}$ such that $\mathbf{C}(-\mathbf{A} + \mathbf{B}\mathbf{K})^{-1}\mathbf{B}\mathbf{M} = \mathbf{I}$ achieves zero steady-state tracking error to step references.
- **Luenberger observer:** When $\mathbf{x}$ is unmeasured, estimate it via
  $$\dot{\hat{\mathbf{x}}} = \mathbf{A}\hat{\mathbf{x}} + \mathbf{B}\mathbf{u} + \mathbf{L}(\mathbf{y} - \mathbf{C}\hat{\mathbf{x}}).$$
  The estimation error $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ satisfies $\dot{\mathbf{e}} = (\mathbf{A} - \mathbf{L}\mathbf{C})\mathbf{e}$, independent of $\mathbf{u}$. By duality with $(\mathbf{A}^\top, \mathbf{C}^\top)$, the eigenvalues of $\mathbf{A} - \mathbf{L}\mathbf{C}$ can be placed arbitrarily iff $(\mathbf{A}, \mathbf{C})$ is observable.
  *Noise–bandwidth trade-off:* Under process disturbance $\mathbf{d}(t)$ and sensor noise $\mathbf{n}(t)$, large $\mathbf{L}$ reacts rapidly to model mismatch but injects high measurement noise; small $\mathbf{L}$ smooths noise but relies heavily on the model.

**Theorem 20.4 (Separation Principle).** Combining the Luenberger observer with estimated-state feedback $\mathbf{u} = -\mathbf{K}\hat{\mathbf{x}} + \mathbf{M}\mathbf{r} = -\mathbf{K}(\mathbf{x} - \mathbf{e}) + \mathbf{M}\mathbf{r}$ yields the $2n$-dimensional closed-loop system
$$\begin{bmatrix}\dot{\mathbf{x}} \\ \dot{\mathbf{e}}\end{bmatrix} = \begin{bmatrix}\mathbf{A} - \mathbf{B}\mathbf{K} & \mathbf{B}\mathbf{K} \\ \mathbf{0} & \mathbf{A} - \mathbf{L}\mathbf{C}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{e}\end{bmatrix} + \begin{bmatrix}\mathbf{B}\mathbf{M} \\ \mathbf{0}\end{bmatrix}\mathbf{r}, \qquad \mathbf{y} = \begin{bmatrix}\mathbf{C} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{e}\end{bmatrix}.$$
Because the state matrix is block upper-triangular, its characteristic polynomial factorizes exactly:
$$\det\!\begin{bmatrix}s\mathbf{I} - (\mathbf{A} - \mathbf{B}\mathbf{K}) & -\mathbf{B}\mathbf{K} \\ \mathbf{0} & s\mathbf{I} - (\mathbf{A} - \mathbf{L}\mathbf{C})\end{bmatrix} = \det\bigl(s\mathbf{I} - (\mathbf{A} - \mathbf{B}\mathbf{K})\bigr)\det\bigl(s\mathbf{I} - (\mathbf{A} - \mathbf{L}\mathbf{C})\bigr).$$
Therefore the closed-loop poles are the **union** $\sigma(\mathbf{A} - \mathbf{B}\mathbf{K}) \cup \sigma(\mathbf{A} - \mathbf{L}\mathbf{C})$, and the feedback gain $\mathbf{K}$ and observer gain $\mathbf{L}$ can be designed completely independently.

**Kalman 4-subspace decomposition & minimal realisations:** The state space decomposes into four canonical subspaces:
1. $\operatorname{Im}(\mathcal{C}) \cap (\operatorname{Ker}\mathcal{O})^\perp$: controllable **and** observable;
2. $\operatorname{Im}(\mathcal{C}) \cap \operatorname{Ker}(\mathcal{O})$: controllable, unobservable;
3. $(\operatorname{Im}\mathcal{C})^\perp \cap (\operatorname{Ker}\mathcal{O})^\perp$: uncontrollable, observable;
4. $(\operatorname{Im}\mathcal{C})^\perp \cap \operatorname{Ker}(\mathcal{O})$: uncontrollable **and** unobservable.

A realisation $(\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D})$ of $\mathbf{G}(s)$ is **minimal** (lowest possible state dimension $n$) **if and only if** it is both controllable and observable. (Only the controllable-and-observable part contributes to the input–output transfer matrix $\mathbf{G}(s)$.)

**Stabilizability & detectability (relaxations used in §20.2–§20.4):** $(\mathbf{A}, \mathbf{B})$ is **stabilizable** if every uncontrollable eigenvalue has $\operatorname{Re}(\lambda) < 0$ (continuous time) or $|\lambda| < 1$ (discrete time). $(\mathbf{A}, \mathbf{C})$ is **detectable** if every unobservable eigenvalue is similarly stable.

### 5. Infinite-Horizon LQR, Deterministic LQE & LQG Duality (`3F2` Summary)

- **LQR:** Minimizing $\int_0^\infty (\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u})\,dt$ ($\mathbf{Q} = \mathbf{Q}^\top \succeq \mathbf{0}$, $\mathbf{R} = \mathbf{R}^\top \succ \mathbf{0}$) for stabilizable $(\mathbf{A}, \mathbf{B})$ and detectable $(\mathbf{A}, \mathbf{Q}^{1/2})$ yields $\mathbf{u} = -\mathbf{R}^{-1}\mathbf{B}^\top\mathbf{P}\mathbf{x}$, where $\mathbf{P} = \mathbf{P}^\top \succeq \mathbf{0}$ (strictly $\succ \mathbf{0}$ when $(\mathbf{A}, \mathbf{Q}^{1/2})$ is observable) uniquely solves the **CARE**:
  $$\mathbf{P}\mathbf{A} + \mathbf{A}^\top\mathbf{P} - \mathbf{P}\mathbf{B}\mathbf{R}^{-1}\mathbf{B}^\top\mathbf{P} + \mathbf{Q} = \mathbf{0}.$$
  *(Derived in full in §20.2.)*
- **Deterministic LQE (dual Kalman filter):** For $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}(\mathbf{u} + \mathbf{d})$, $\mathbf{y} = \mathbf{C}\mathbf{x} + \mathbf{n}$, minimizing the past mismatch-plus-noise energy $\int_{-\infty}^t (\mathbf{d}(\tau)^\top\mathbf{d}(\tau) + \mu\,\mathbf{n}(\tau)^\top\mathbf{n}(\tau))\,d\tau$ ($\mu > 0$) *(correcting `3F2/Controllability` L135, which included an extraneous $\mathbf{B}^\top\mathbf{B}$ inside the integrand while using $\mathbf{B}\mathbf{B}^\top$ in the ARE)* yields the optimal filter
  $$\dot{\hat{\mathbf{x}}} = \mathbf{A}\hat{\mathbf{x}} + \mathbf{B}\mathbf{u} + \frac{1}{\mu}\mathbf{S}\mathbf{C}^\top(\mathbf{y} - \mathbf{C}\hat{\mathbf{x}}),$$
  *(fixing `3F2` L142, which wrote a minus sign and omitted $\frac{1}{\mu}$!)* where $\mathbf{S} = \mathbf{S}^\top \succeq \mathbf{0}$ solves the **Filter ARE (FARE)**:
  $$\mathbf{A}\mathbf{S} + \mathbf{S}\mathbf{A}^\top + \mathbf{B}\mathbf{B}^\top - \frac{1}{\mu}\mathbf{S}\mathbf{C}^\top\mathbf{C}\mathbf{S} = \mathbf{0}.$$
  Notice the exact duality $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R}) \leftrightarrow (\mathbf{A}^\top, \mathbf{C}^\top, \mathbf{B}\mathbf{B}^\top, \mu\mathbf{I})$. Combining LQR and LQE produces **Linear-Quadratic-Gaussian (LQG)** control *(correcting `3F2` L149, which typoed "combins LQE and LQG")*.

### 6. Frequency-Domain Sensitivity, Root-Locus & Routh–Hurwitz

For a standard feedback loop with open-loop return ratio $\mathbf{L}(s) = \mathbf{H}(s)\mathbf{G}(s)\mathbf{K}(s)$ (careful with loop-break order in MIMO systems):
$$\mathbf{S}(s) = [\mathbf{I} + \mathbf{L}(s)]^{-1} \quad (\text{Sensitivity}), \qquad \mathbf{T}(s) = [\mathbf{I} + \mathbf{L}(s)]^{-1}\mathbf{L}(s) \quad (\text{Complementary Sensitivity}),$$
obeying the fundamental identity $\mathbf{S}(s) + \mathbf{T}(s) = \mathbf{I}$. In SISO systems, $e = Sr$, $y = G S d_i + S d_o - T n$, and $S = \frac{dT/T}{dG/G}$, enforcing the classic waterbed trade-off: keep $|S(j\omega)|$ small at low frequencies (tracking and disturbance rejection) and $|T(j\omega)|$ small at high frequencies (sensor-noise attenuation and robustness to unmodelled dynamics).

- **Nyquist stability criterion:** Plot $L(j\omega)$ for $\omega \in (-\infty, \infty)$ (indenting around any imaginary-axis poles). The closed loop is stable iff the Nyquist plot encircles $(-1 + j0)$ exactly $p_u$ times counterclockwise, where $p_u$ is the number of open-loop unstable poles of $L(s)$ ($\operatorname{Re}(p) > 0$).
- **Root-Locus method ($1 + kG(s) = 0$, $G(s) = \frac{n(s)}{d(s)} = \frac{c\prod_{i=1}^m(s - z_i)}{\prod_{i=1}^n(s - p_i)}$, $c > 0, k > 0$):**
  - *Angle condition:* $\angle G(s_0) = (2\ell + 1)\pi$, i.e., $\sum_{i=1}^m \angle(s_0 - z_i) - \sum_{i=1}^n \angle(s_0 - p_i) = (2\ell + 1)\pi$.
  - *Magnitude (gain) condition:* $k = 1/|G(s_0)| = \frac{1}{|c|}\frac{\prod_{i=1}^n |s_0 - p_i|}{\prod_{i=1}^m |s_0 - z_i|}$.
  - *5 Construction Rules (with proofs):*
    1. **Symmetry & count:** $d(s) + k n(s) = 0$ *(fixing `3F2/Root-Locus` L63, which swapped $n(s) + kd(s)$)* is a real degree-$n$ polynomial (for proper $G$, $n \ge m$), so there are $n$ branches symmetric about the real axis.
    2. **Endpoints:** As $k \to 0^+$, $d(s) = 0$ (branches start at the $n$ poles $p_i$). As $k \to \infty$, $\frac{1}{k}d(s) + n(s) = 0$, so $m$ branches terminate at the finite zeros $z_i$ and $n - m$ go to $\infty$.
    3. **Real-axis segments:** For real $s_0$, $\angle(s_0 - p_i) = 0$ if $s_0 > p_i$ and $\pi$ if $s_0 < p_i$ (same for zeros); complex-conjugate pairs contribute net angle $0$ (mod $2\pi$). Thus $s_0$ lies on the locus iff it is left of an **odd** total count of real poles and zeros.
    4. **Breakaway/break-in points:** At a repeated root $s_0$, $1 + kG(s) = (s - s_0)^2 q(s)$; differentiating gives $k G'(s_0) = 0 \implies \frac{dG}{ds}\big|_{s=s_0} = 0$.
    5. **Asymptotes:** For large $|s|$, $-kc = \frac{s^n - (\sum p_i)s^{n-1} + \cdots}{s^m - (\sum z_i)s^{m-1} + \cdots} \approx s^{n-m}\!\left(1 - \frac{\sum p_i - \sum z_i}{s}\right) \approx \bigl(s - \sigma_a\bigr)^{n-m}$, so the $n-m$ infinite branches approach straight lines at angles $\frac{(2\ell+1)\pi}{n-m}$ ($\ell = 0, \dots, n-m-1$) emanating from centroid $\sigma_a = \frac{\sum_{i=1}^n p_i - \sum_{i=1}^m z_i}{n - m}$.
  - *Negative gain ($k < 0$ or $c < 0$):* Angle condition becomes $2\ell\pi$; Rules 1, 2, 4 and centroid $\sigma_a$ are unchanged; Rule 3 uses **even** count; Rule 5 uses angles $2\ell\pi/(n - m)$.
  - *Parameter variation:* Rewrite any CLCE as $1 + \lambda L_{\mathrm{eq}}(s) = 0$ and apply the same rules to $\lambda$.
- **Routh–Hurwitz stability criterion:** For $a_0 s^n + a_1 s^{n-1} + \cdots + a_n = 0$ with $a_0 > 0$, all roots lie strictly in the open left half-plane ($\operatorname{Re}(s) < 0$) **if and only if**:
  - $n = 2$: $a_1, a_2 > 0$;
  - $n = 3$: $a_1, a_2, a_3 > 0$ and $a_1 a_2 > a_0 a_3$;
  - $n = 4$: $a_1, a_2, a_3, a_4 > 0$ and $a_1 a_2 a_3 > a_0 a_3^2 + a_4 a_1^2$.

### 7. Discrete-Time State-Space Models & Zero-Order Hold (ZOH)

A discrete-time LTI system satisfies $\mathbf{x}[k+1] = \mathbf{A}_d\mathbf{x}[k] + \mathbf{B}_d\mathbf{u}[k]$, $\mathbf{y}[k] = \mathbf{C}\mathbf{x}[k] + \mathbf{D}\mathbf{u}[k]$, with autonomous state transition $\boldsymbol{\Phi}_d(k, 0) = \mathbf{A}_d^k$ so $\mathbf{x}[k] = \mathbf{A}_d^k \mathbf{x}_0$ *(fixing `3F2/Discrete-time Model.md` L5, which wrote $x[k+1] = A^k x_0$ instead of $x[k] = A^k x_0$)*.

**Zero-Order Hold (ZOH) sampling:** Holding $\mathbf{u}(t) = \mathbf{u}(kT)$ constant over each sampling interval $[kT, (k+1)T)$ inside the continuous-time convolution integral yields (substituting $\tau' = (k+1)T - \tau$):
$$\mathbf{x}((k+1)T) = \boldsymbol{\Phi}\,\mathbf{x}(kT) + \boldsymbol{\Gamma}\,\mathbf{u}(kT), \qquad \mathbf{y}(kT) = \mathbf{C}\,\mathbf{x}(kT) + \mathbf{D}\,\mathbf{u}(kT),$$
where
$$\boldsymbol{\Phi} = e^{\mathbf{A}T}, \qquad \boldsymbol{\Gamma} = \left(\int_0^T e^{\mathbf{A}\tau'}\,d\tau'\right)\mathbf{B} = \mathbf{A}^{-1}(e^{\mathbf{A}T} - \mathbf{I}_n)\mathbf{B} \quad (\text{if } \det\mathbf{A} \neq 0).$$
Every continuous-time LTI system yields a sampled discrete-time model, but the converse is false: a discrete-time matrix $\mathbf{A}_d$ admits a real continuous-time generator $\mathbf{A} = \frac{1}{T}\ln(\mathbf{A}_d)$ only if it satisfies stringent spectral conditions (in particular, $\mathbf{A}_d$ must be nonsingular, and every negative real eigenvalue must occur with even algebraic multiplicity and matching Jordan structure — correcting `3F2/Discrete-time Model.md` L9, which stated merely "only if the matrix $A$ is real-valued").

**Discrete controllability & observability tests:** Unrolling $n$ steps gives
$$\mathbf{x}_f - \mathbf{A}_d^n \mathbf{x}_0 = \begin{bmatrix}\mathbf{B}_d & \mathbf{A}_d\mathbf{B}_d & \cdots & \mathbf{A}_d^{n-1}\mathbf{B}_d\end{bmatrix}\begin{bmatrix}\mathbf{u}[n-1] \\ \vdots \\ \mathbf{u}[0]\end{bmatrix}, \qquad \begin{bmatrix}\mathbf{y}[0] \\ \mathbf{y}[1] \\ \vdots \\ \mathbf{y}[n-1]\end{bmatrix} = \begin{bmatrix}\mathbf{C} \\ \mathbf{C}\mathbf{A}_d \\ \vdots \\ \mathbf{C}\mathbf{A}_d^{n-1}\end{bmatrix}\mathbf{x}[0]$$
(with $\mathbf{u} = \mathbf{0}$ for the observability equation). The discrete pair is controllable (resp. observable) iff the corresponding block matrix has rank $n$.

---

### Worked Example 20.2 — $e^{\mathbf{A}t}$, ZOH, Minimum-Energy Gramian & Separation Principle

Consider the damped velocity-integrator plant $\dot{x}_1 = x_2$, $\dot{x}_2 = -x_2 + u$, $y = x_1$:
$$\mathbf{A} = \begin{bmatrix}0 & 1 \\ 0 & -1\end{bmatrix}, \qquad \mathbf{B} = \begin{bmatrix}0 \\ 1\end{bmatrix}, \qquad \mathbf{C} = \begin{bmatrix}1 & 0\end{bmatrix}.$$
1. **Matrix exponential & ZOH ($T = 0.5\,\mathrm{s}$):** Since $\mathbf{A}^k = (-1)^{k-1}\mathbf{A}$ for $k \ge 1$, the power series sums cleanly to
   $$e^{\mathbf{A}t} = \mathbf{I}_2 + (1 - e^{-t})\mathbf{A} = \begin{bmatrix}1 & 1 - e^{-t} \\ 0 & e^{-t}\end{bmatrix}.$$
   Note $\det\mathbf{A} = 0$, so we **must** integrate term-by-term (cannot use $\mathbf{A}^{-1}$):
   $$\boldsymbol{\Phi} = e^{0.5\mathbf{A}} = \begin{bmatrix}1 & 0.393469 \\ 0 & 0.606531\end{bmatrix}, \qquad \boldsymbol{\Gamma} = \begin{bmatrix}\int_0^{0.5}(1-e^{-\tau})\,d\tau \\ \int_0^{0.5}e^{-\tau}\,d\tau\end{bmatrix} = \begin{bmatrix}T - (1 - e^{-T}) \\ 1 - e^{-T}\end{bmatrix} = \begin{bmatrix}0.106531 \\ 0.393469\end{bmatrix}.$$
2. **Controllability & observability:**
   $$\mathcal{C} = \begin{bmatrix}0 & 1 \\ 1 & -1\end{bmatrix}\;(\det\mathcal{C} = -1 \neq 0), \qquad \mathcal{O} = \begin{bmatrix}1 & 0 \\ 0 & 1\end{bmatrix}\;(\det\mathcal{O} = 1 \neq 0),$$
   so the realisation is minimal. In discrete time at $T = 0.5$, $\det(\mathcal{C}_d) = -0.077409 \neq 0$ (still controllable).
3. **Minimum-energy transfer from $\mathbf{0}$ to $\mathbf{x}_1 = (1, 0)^\top$ at $t_1 = 1\,\mathrm{s}$:**
   Integrating $e^{\mathbf{A}\tau}\mathbf{B}\mathbf{B}^\top e^{\mathbf{A}^\top\tau} = \begin{bmatrix}(1-e^{-\tau})^2 & (1-e^{-\tau})e^{-\tau} \\ (1-e^{-\tau})e^{-\tau} & e^{-2\tau}\end{bmatrix}$ from $0$ to $1$ yields
   $$\mathbf{W}_c(1) = \begin{bmatrix}0.168091 & 0.199788 \\ 0.199788 & 0.432332\end{bmatrix}, \quad \det\mathbf{W}_c(1) = 0.032756, \quad \mathbf{W}_c(1)^{-1} = \begin{bmatrix}13.198587 & -6.099294 \\ -6.099294 & 5.131623\end{bmatrix}.$$
   The minimum energy is $\mathbf{x}_1^\top \mathbf{W}_c(1)^{-1}\mathbf{x}_1 = \mathbf{13.198587}$, confirmed by Simpson quadrature of $\int_0^1 u_o(t)^2\,dt = 13.198587$, and applying $\mathbf{u}_o(t)$ steers the state exactly to $\mathbf{x}(1) = (1.000000, 0.000000)^\top$.
4. **Pole placement & Separation Principle:**
   - For state feedback $\mathbf{K} = [k_1, k_2]$, $\det(s\mathbf{I} - (\mathbf{A} - \mathbf{B}\mathbf{K})) = s^2 + (1 + k_2)s + k_1$. Placing poles at $\{-2, -3\}$ gives $s^2 + 5s + 6 \implies \mathbf{K} = [6, 4]$. The DC-gain feedforward for unit step tracking is $M = \bigl[\mathbf{C}(-\mathbf{A} + \mathbf{B}\mathbf{K})^{-1}\mathbf{B}\bigr]^{-1} = 6$.
   - For observer gain $\mathbf{L} = [l_1, l_2]^\top$, $\det(s\mathbf{I} - (\mathbf{A} - \mathbf{L}\mathbf{C})) = s^2 + (1 + l_1)s + (l_1 + l_2)$. Placing faster poles at $\{-5, -6\}$ gives $s^2 + 11s + 30 \implies \mathbf{L} = [10, 20]^\top$.
   - By Theorem 20.4, the $4 \times 4$ closed-loop poles are exactly $\{-2, -3, -5, -6\}$.

---

## `20.2` Discrete DP, Continuous HJB PDE, Differential Riccati, CARE/DARE & Block Quadratic Lemma

### 1. Discrete-Time Dynamic Programming (DP)

Consider deterministic discrete-time dynamics $\mathbf{x}_{k+1} = \mathbf{f}(\mathbf{x}_k, \mathbf{u}_k)$ with finite horizon $h$ and additive cost
$$J(\mathbf{x}_0, \mathbf{u}_0, \dots, \mathbf{u}_{h-1}) = \sum_{k=0}^{h-1} c(\mathbf{x}_k, \mathbf{u}_k) + J_h(\mathbf{x}_h),$$
where $c$ is the stage cost and $J_h$ is the terminal cost.

**Bellman's Principle of Optimality:** If $(\mathbf{u}_0^*, \dots, \mathbf{u}_{h-1}^*)$ minimizes $J$ starting from $\mathbf{x}_0$ and visits $\mathbf{x}_k^*$ at step $k$, then the tail $(\mathbf{u}_k^*, \dots, \mathbf{u}_{h-1}^*)$ minimizes the truncated cost $\sum_{i=k}^{h-1} c(\mathbf{x}_i, \mathbf{u}_i) + J_h(\mathbf{x}_h)$ starting from $\mathbf{x}_k^*$ *(fixing `4F3/detailed.tex` L128, L132, L140, which printed $i=1$ instead of $i=k$ and $i=k+1$)*.

Define the **value (cost-to-go) function**
$$V(\mathbf{x}, k) \triangleq \min_{\mathbf{u}_k, \dots, \mathbf{u}_{h-1}} \left\{ \sum_{i=k}^{h-1} c(\mathbf{x}_i, \mathbf{u}_i) + J_h(\mathbf{x}_h) \;\middle|\; \mathbf{x}_k = \mathbf{x} \right\}.$$
Splitting the first stage from the tail gives the **Discrete-Time Dynamic Programming (Bellman) Recursion**:
$$V(\mathbf{x}, k) = \min_{\mathbf{u}_k \in \mathcal{U}} \left\{ c(\mathbf{x}, \mathbf{u}_k) + \min_{\mathbf{u}_{k+1}, \dots, \mathbf{u}_{h-1}} \left( \sum_{i=k+1}^{h-1} c(\mathbf{x}_i, \mathbf{u}_i) + J_h(\mathbf{x}_h) \right) \right\} = \min_{\mathbf{u} \in \mathcal{U}} \bigl\{ c(\mathbf{x}, \mathbf{u}) + V(\mathbf{f}(\mathbf{x}, \mathbf{u}), k+1) \bigr\},$$
solved backwards from the terminal boundary condition $V(\mathbf{x}, h) = J_h(\mathbf{x})$. Dynamic programming converts a single $h$-variable joint optimization into $h$ sequential single-stage minimisations, and yields the optimal feedback policy for *every* initial state $\mathbf{x}_0$ simultaneously.

### 2. Block Quadratic Form Minimisation Lemma

**Lemma 20.3 (Minimisation of Block Quadratic Forms — `4F3` Appendix Lemma 1).** Given symmetric matrices $\mathbf{Q} \in \mathbb{R}^{n \times n}$, $\mathbf{R} \in \mathbb{R}^{m \times m}$ with $\mathbf{R} \succ \mathbf{0}$, and any matrix $\mathbf{S} \in \mathbb{R}^{m \times n}$,
$$\min_{\mathbf{u} \in \mathbb{R}^m} \begin{bmatrix}\mathbf{x}^\top & \mathbf{u}^\top\end{bmatrix} \begin{bmatrix}\mathbf{Q} & \mathbf{S}^\top \\ \mathbf{S} & \mathbf{R}\end{bmatrix} \begin{bmatrix}\mathbf{x} \\ \mathbf{u}\end{bmatrix} = \mathbf{x}^\top (\mathbf{Q} - \mathbf{S}^\top \mathbf{R}^{-1}\mathbf{S})\mathbf{x},$$
with the unique global minimiser $\mathbf{u}^* = -\mathbf{R}^{-1}\mathbf{S}\mathbf{x}$.

*Proof.* Expand the quadratic form as $q(\mathbf{u}) = \mathbf{x}^\top\mathbf{Q}\mathbf{x} + 2\mathbf{u}^\top\mathbf{S}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$. Complete the square using $\mathbf{R} = \mathbf{R}^\top \succ \mathbf{0}$:
$$q(\mathbf{u}) = (\mathbf{u} + \mathbf{R}^{-1}\mathbf{S}\mathbf{x})^\top \mathbf{R} (\mathbf{u} + \mathbf{R}^{-1}\mathbf{S}\mathbf{x}) + \mathbf{x}^\top (\mathbf{Q} - \mathbf{S}^\top\mathbf{R}^{-1}\mathbf{S})\mathbf{x}.$$
Because $\mathbf{R} \succ \mathbf{0}$, the first term is strictly positive unless $\mathbf{u} = -\mathbf{R}^{-1}\mathbf{S}\mathbf{x}$, where it vanishes. $\square$

### 3. Discrete-Time LQR, PSD Preservation & DARE

For linear dynamics $\mathbf{x}_{k+1} = \mathbf{A}\mathbf{x}_k + \mathbf{B}\mathbf{u}_k$ and quadratic cost
$$J(\mathbf{x}_0, \mathbf{u}_0, \dots, \mathbf{u}_{h-1}) = \sum_{k=0}^{h-1} \bigl(\mathbf{x}_k^\top\mathbf{Q}\mathbf{x}_k + \mathbf{u}_k^\top\mathbf{R}\mathbf{u}_k\bigr) + \mathbf{x}_h^\top\mathbf{X}_h\mathbf{x}_h$$
*(fixing `4F3/detailed.tex` L154, which started the sum at $k=1$)* with symmetric $\mathbf{Q} \succeq \mathbf{0}$, $\mathbf{R} \succ \mathbf{0}$, and $\mathbf{X}_h \succeq \mathbf{0}$, suppose inductively that $V(\mathbf{x}, k+1) = \mathbf{x}^\top\mathbf{X}_{k+1}\mathbf{x}$ with $\mathbf{X}_{k+1} = \mathbf{X}_{k+1}^\top \succeq \mathbf{0}$. The DP recursion gives
$$V(\mathbf{x}, k) = \min_{\mathbf{u}} \left\{ \mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u} + (\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u})^\top \mathbf{X}_{k+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) \right\} = \min_{\mathbf{u}} \begin{bmatrix}\mathbf{x}^\top & \mathbf{u}^\top\end{bmatrix} \begin{bmatrix}\mathbf{Q} + \mathbf{A}^\top\mathbf{X}_{k+1}\mathbf{A} & \mathbf{A}^\top\mathbf{X}_{k+1}\mathbf{B} \\ \mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{A} & \mathbf{R} + \mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{B}\end{bmatrix} \begin{bmatrix}\mathbf{x} \\ \mathbf{u}\end{bmatrix}.$$
Since $\mathbf{R} \succ \mathbf{0}$ and $\mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{B} \succeq \mathbf{0}$, the lower-right block $\mathbf{M}_{k+1} \triangleq \mathbf{R} + \mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{B} \succ \mathbf{0}$ is invertible. Applying Lemma 20.3 yields $V(\mathbf{x}, k) = \mathbf{x}^\top\mathbf{X}_k\mathbf{x}$, where $\mathbf{X}_k$ obeys the **backwards discrete Riccati difference equation**:
$$\mathbf{X}_k = \mathbf{Q} + \mathbf{A}^\top\mathbf{X}_{k+1}\mathbf{A} - \mathbf{A}^\top\mathbf{X}_{k+1}\mathbf{B}\bigl(\mathbf{R} + \mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{B}\bigr)^{-1}\mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{A},$$
and the optimal linear time-varying state-feedback control is
$$\mathbf{u}_k^* = -\mathbf{K}_k \mathbf{x}_k, \qquad \mathbf{K}_k = \bigl(\mathbf{R} + \mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{B}\bigr)^{-1}\mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{A}.$$

**Lemma 20.4 (PSD Preservation — `4F3` Appendix Lemma 2).** If $\mathbf{Q} \succeq \mathbf{0}$, $\mathbf{R} \succ \mathbf{0}$, and $\mathbf{X}_h \succeq \mathbf{0}$, then $\mathbf{X}_k \succeq \mathbf{0}$ for all $k = h, h-1, \dots, 0$.

*Proof.* Proceed by backward induction: assume $\mathbf{X}_{k+1} \succeq \mathbf{0}$ and let $\mathbf{M} = \mathbf{R} + \mathbf{B}^\top\mathbf{X}_{k+1}\mathbf{B} \succ \mathbf{0}$ *(fixing `4F3/detailed.tex` L1284–1311, which wrote $X_k$ inside $M$ and $X_h$ in the congruence)*. Form the sum of two PSD matrices:
$$\begin{bmatrix}\mathbf{I} \\ \mathbf{B}^\top\end{bmatrix}\mathbf{X}_{k+1}\begin{bmatrix}\mathbf{I} & \mathbf{B}\end{bmatrix} + \begin{bmatrix}\mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{R}\end{bmatrix} = \begin{bmatrix}\mathbf{X}_{k+1} & \mathbf{X}_{k+1}\mathbf{B} \\ \mathbf{B}^\top\mathbf{X}_{k+1} & \mathbf{M}\end{bmatrix} \succeq \mathbf{0}.$$
By the Schur Complement Lemma (Lemma 20.2), $\mathbf{X}_{k+1} - \mathbf{X}_{k+1}\mathbf{B}\mathbf{M}^{-1}\mathbf{B}^\top\mathbf{X}_{k+1} \succeq \mathbf{0}$. Conjugating by $\mathbf{A}$ preserves PSD-ness, and adding $\mathbf{Q} \succeq \mathbf{0}$ yields
$$\mathbf{X}_k = \mathbf{Q} + \mathbf{A}^\top\!\left(\mathbf{X}_{k+1} - \mathbf{X}_{k+1}\mathbf{B}\mathbf{M}^{-1}\mathbf{B}^\top\mathbf{X}_{k+1}\right)\mathbf{A} \succeq \mathbf{0}. \qquad \square$$

**Infinite-horizon DARE:** Under $(\mathbf{A}, \mathbf{B})$ stabilizable and $(\mathbf{A}, \mathbf{Q}^{1/2})$ detectable, as $h - k \to \infty$, $\mathbf{X}_k$ converges for any $\mathbf{X}_h \succeq \mathbf{0}$ to the unique stabilising PSD solution $\mathbf{X} \succeq \mathbf{0}$ of the **Discrete Algebraic Riccati Equation (DARE)**:
$$\mathbf{X} = \mathbf{Q} + \mathbf{A}^\top\mathbf{X}\mathbf{A} - \mathbf{A}^\top\mathbf{X}\mathbf{B}\bigl(\mathbf{R} + \mathbf{B}^\top\mathbf{X}\mathbf{B}\bigr)^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{A},$$
giving the stationary optimal law $\mathbf{u}_k^* = -\mathbf{K}_\infty\mathbf{x}_k$, $\mathbf{K}_\infty = (\mathbf{R} + \mathbf{B}^\top\mathbf{X}\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{A}$, with spectral radius $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$.

### 4. Continuous-Time Dynamic Programming & the HJB PDE

Consider $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \mathbf{u})$ on $[0, T]$ with cost $J(\mathbf{x}_0, \mathbf{u}(\cdot)) = \int_0^T c(\mathbf{x}(\tau), \mathbf{u}(\tau))\,d\tau + J_T(\mathbf{x}(T))$ and value function
$$V(\mathbf{x}, t) \triangleq \min_{\mathbf{u}(\cdot)} \left\{ \int_t^T c(\mathbf{x}(\tau), \mathbf{u}(\tau))\,d\tau + J_T(\mathbf{x}(T)) \;\middle|\; \mathbf{x}(t) = \mathbf{x} \right\}.$$
Assume $V \in C^1(\mathbb{R}^n \times [0, T])$. Splitting off an infinitesimal step $[t, t + h]$ ($h > 0$) by Bellman's Principle gives
$$V(\mathbf{x}, t) = \min_{\mathbf{u}(\cdot)} \left\{ \int_t^{t+h} c(\mathbf{x}(\tau), \mathbf{u}(\tau))\,d\tau + V(\mathbf{x}(t+h), t+h) \right\}.$$
Using $\mathbf{x}(t+h) = \mathbf{x} + \mathbf{f}(\mathbf{x}, \mathbf{u}(t))h + \mathcal{O}(h^2)$, $\int_t^{t+h} c\,d\tau = c(\mathbf{x}, \mathbf{u}(t))h + \mathcal{O}(h^2)$, and a first-order multivariable Taylor expansion of $V$ (writing $\frac{\partial V}{\partial \mathbf{x}} = (\nabla_{\mathbf{x}} V)^\top \in \mathbb{R}^{1 \times n}$ as a row vector):
$$V(\mathbf{x}, t) = \min_{\mathbf{u} \in \mathcal{U}} \left\{ c(\mathbf{x}, \mathbf{u})h + V(\mathbf{x}, t) + \frac{\partial V(\mathbf{x}, t)}{\partial \mathbf{x}}\mathbf{f}(\mathbf{x}, \mathbf{u})h + \frac{\partial V(\mathbf{x}, t)}{\partial t}h + \mathcal{O}(h^2) \right\}.$$
Subtracting $V(\mathbf{x}, t)$, dividing by $h$, and taking $h \to 0^+$ yields the **Hamilton–Jacobi–Bellman (HJB) PDE**:
$$-\frac{\partial V(\mathbf{x}, t)}{\partial t} = \min_{\mathbf{u} \in \mathcal{U}} \left\{ c(\mathbf{x}, \mathbf{u}) + \frac{\partial V(\mathbf{x}, t)}{\partial \mathbf{x}}\mathbf{f}(\mathbf{x}, \mathbf{u}) \right\}, \qquad V(\mathbf{x}, T) = J_T(\mathbf{x}),$$
with optimal pointwise control $\mathbf{u}^*(\mathbf{x}, t) = \arg\min_{\mathbf{u} \in \mathcal{U}} \bigl\{ c(\mathbf{x}, \mathbf{u}) + \frac{\partial V(\mathbf{x}, t)}{\partial \mathbf{x}}\mathbf{f}(\mathbf{x}, \mathbf{u}) \bigr\}$. Notice how the functional optimization over $\mathbf{u}(\cdot)$ reduces to a pointwise minimization at each $(\mathbf{x}, t)$ — at the cost of solving a generally nonlinear PDE.

### 5. Finite-Horizon Continuous-Time LQR & Differential Riccati Equation (DRE)

For $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ and $J(\mathbf{x}_0, \mathbf{u}(\cdot)) = \int_0^{t_1} (\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u})\,dt + \mathbf{x}(t_1)^\top\mathbf{X}_{t_1}\mathbf{x}(t_1)$ ($\mathbf{Q} \succeq \mathbf{0}$, $\mathbf{R} \succ \mathbf{0}$, $\mathbf{X}_{t_1} \succeq \mathbf{0}$; fixing `4F3/detailed.tex` L230 $x(T) \to x(t_1)$), try the symmetric quadratic ansatz $V(\mathbf{x}, t) = \mathbf{x}^\top\mathbf{X}(t)\mathbf{x}$ with $\frac{\partial V}{\partial \mathbf{x}} = 2\mathbf{x}^\top\mathbf{X}(t)$ and $\frac{\partial V}{\partial t} = \mathbf{x}^\top\dot{\mathbf{X}}(t)\mathbf{x}$. Substituting into the HJB PDE:
$$-\mathbf{x}^\top\dot{\mathbf{X}}(t)\mathbf{x} = \min_{\mathbf{u}} \left\{ \mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u} + 2\mathbf{x}^\top\mathbf{X}(t)(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) \right\}.$$
Using $2\mathbf{x}^\top\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}^\top(\mathbf{X}\mathbf{A} + \mathbf{A}^\top\mathbf{X})\mathbf{x}$ and completing the square in $\mathbf{u}$:
$$\mathbf{u}^\top\mathbf{R}\mathbf{u} + 2\mathbf{u}^\top\mathbf{B}^\top\mathbf{X}\mathbf{x} = (\mathbf{u} + \mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{x})^\top\mathbf{R}(\mathbf{u} + \mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{x}) - \mathbf{x}^\top\mathbf{X}\mathbf{B}\mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{x}.$$
Because $\mathbf{R} \succ \mathbf{0}$, the unique minimiser is $\mathbf{u}^*(t) = -\mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}(t)\mathbf{x}(t)$, and matching quadratic forms for all $\mathbf{x}$ produces the backwards **Differential Riccati Equation (DRE)**:
$$-\dot{\mathbf{X}}(t) = \mathbf{Q} + \mathbf{X}(t)\mathbf{A} + \mathbf{A}^\top\mathbf{X}(t) - \mathbf{X}(t)\mathbf{B}\mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}(t), \qquad \mathbf{X}(t_1) = \mathbf{X}_{t_1}$$
*(fixing `4F3/detailed.tex` L242, which misstated the terminal condition as $x_0^\top X(0)x_0$ instead of $\mathbf{X}(t_1) = \mathbf{X}_{t_1}$)*. The optimal cost from $\mathbf{x}_0$ at $t = 0$ is $V(\mathbf{x}_0, 0) = \mathbf{x}_0^\top\mathbf{X}(0)\mathbf{x}_0$.

### 6. Infinite-Horizon Continuous-Time LQR & CARE (Completion-of-Squares Proof)

Set $t_1 \to \infty$ with performance output $\mathbf{z} = \begin{bmatrix}\mathbf{C}\mathbf{x} \\ \mathbf{u}\end{bmatrix}$ (so $\mathbf{Q} = \mathbf{C}^\top\mathbf{C}$, $\mathbf{R} = \mathbf{I}_m$; general $\mathbf{R} \succ \mathbf{0}$ replaces $\mathbf{B}$ by $\mathbf{B}\mathbf{R}^{-1/2}$):
$$J(\mathbf{x}_0, \mathbf{u}(\cdot)) = \int_0^\infty \mathbf{z}(t)^\top\mathbf{z}(t)\,dt = \int_0^\infty \bigl(\mathbf{x}^\top\mathbf{C}^\top\mathbf{C}\mathbf{x} + \mathbf{u}^\top\mathbf{u}\bigr)\,dt.$$
Assume $(\mathbf{A}, \mathbf{B})$ is stabilizable and $(\mathbf{A}, \mathbf{C})$ is detectable (or, as in `4F3`, controllable and observable, which strengthens $\mathbf{X} \succeq \mathbf{0}$ to $\mathbf{X} \succ \mathbf{0}$). The **Control Algebraic Riccati Equation (CARE)** is
$$\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C} - \mathbf{X}\mathbf{B}\mathbf{B}^\top\mathbf{X} = \mathbf{0}$$
*(or for general $\mathbf{Q}, \mathbf{R}$: $\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{Q} - \mathbf{X}\mathbf{B}\mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X} = \mathbf{0}$, fixing `4F3/detailed.tex` L259, L268, L279 which retained $R^{-1}$ despite setting $R = I$)*.

**Theorem 20.5 (Optimality & Stability via Completion of Squares).** Let $\mathbf{X} = \mathbf{X}^\top \succeq \mathbf{0}$ be the unique stabilising solution to the CARE (so $\mathbf{A}_{\mathrm{cl}} = \mathbf{A} - \mathbf{B}\mathbf{B}^\top\mathbf{X}$ is Hurwitz — fixing `4F3/detailed.tex` L270, which dropped the factor $X$ and wrote $A - BB^T$). Then among all stabilising controls $\mathbf{u} \in L_2([0, \infty))$ driving $\mathbf{x}(t) \to \mathbf{0}$, the unique minimiser is $\mathbf{u}^*(t) = -\mathbf{B}^\top\mathbf{X}\mathbf{x}(t)$, with optimal cost $J^*(\mathbf{x}_0) = \mathbf{x}_0^\top\mathbf{X}\mathbf{x}_0$.

*Proof.* Define $V(t) = \mathbf{x}(t)^\top\mathbf{X}\mathbf{x}(t)$. Along any trajectory $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$:
$$\begin{aligned}
\frac{dV}{dt} + \mathbf{z}^\top\mathbf{z} &= (\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u})^\top\mathbf{X}\mathbf{x} + \mathbf{x}^\top\mathbf{X}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) + \mathbf{x}^\top\mathbf{C}^\top\mathbf{C}\mathbf{x} + \mathbf{u}^\top\mathbf{u} \\
&= \|\mathbf{u} + \mathbf{B}^\top\mathbf{X}\mathbf{x}\|_2^2 + \mathbf{x}^\top\underbrace{\bigl(\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C} - \mathbf{X}\mathbf{B}\mathbf{B}^\top\mathbf{X}\bigr)}_{=\,\mathbf{0}\text{ by CARE}}\mathbf{x} = \|\mathbf{u} + \mathbf{B}^\top\mathbf{X}\mathbf{x}\|_2^2.
\end{aligned}$$
Integrating from $t = 0$ to $\infty$ with $\mathbf{x}(t) \to \mathbf{0}$ (so $V(\infty) = 0$) gives
$$\|\mathbf{z}\|_2^2 = \mathbf{x}_0^\top\mathbf{X}\mathbf{x}_0 + \|\mathbf{u} + \mathbf{B}^\top\mathbf{X}\mathbf{x}\|_2^2.$$
The feedback law $\mathbf{u}^* = -\mathbf{B}^\top\mathbf{X}\mathbf{x}$ is stabilising (since $\mathbf{A} - \mathbf{B}\mathbf{B}^\top\mathbf{X}$ is Hurwitz) and zeroes the non-negative second term, attaining the global minimum $\mathbf{x}_0^\top\mathbf{X}\mathbf{x}_0$. *(For general $\mathbf{R} \succ \mathbf{0}$ and $\mathbf{Q}$, the residual is $(\mathbf{u} + \mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{x})^\top\mathbf{R}(\mathbf{u} + \mathbf{R}^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{x})$.)* $\square$

*Proof that $\mathbf{A}_{\mathrm{cl}} = \mathbf{A} - \mathbf{B}\mathbf{B}^\top\mathbf{X}$ is Hurwitz when $(\mathbf{A}, \mathbf{C})$ is observable:* Rewriting the CARE yields the Lyapunov identity
$$\mathbf{A}_{\mathrm{cl}}^\top\mathbf{X} + \mathbf{X}\mathbf{A}_{\mathrm{cl}} = -\bigl(\mathbf{C}^\top\mathbf{C} + \mathbf{X}\mathbf{B}\mathbf{B}^\top\mathbf{X}\bigr) \preceq \mathbf{0}.$$
If $\mathbf{A}_{\mathrm{cl}}\mathbf{v} = \lambda\mathbf{v}$ with $\operatorname{Re}(\lambda) \ge 0$ and $\mathbf{v} \neq \mathbf{0}$, pre-multiplying by $\mathbf{v}^H$ and post-multiplying by $\mathbf{v}$ gives $2\operatorname{Re}(\lambda)\mathbf{v}^H\mathbf{X}\mathbf{v} = -\|\mathbf{C}\mathbf{v}\|_2^2 - \|\mathbf{B}^\top\mathbf{X}\mathbf{v}\|_2^2 \le 0$. Since $\mathbf{X} \succeq \mathbf{0}$ and $\operatorname{Re}(\lambda) \ge 0$, both terms vanish: $\mathbf{C}\mathbf{v} = \mathbf{0}$ and $\mathbf{B}^\top\mathbf{X}\mathbf{v} = \mathbf{0}$. Hence $\mathbf{A}\mathbf{v} = \mathbf{A}_{\mathrm{cl}}\mathbf{v} = \lambda\mathbf{v}$ with $\mathbf{C}\mathbf{v} = \mathbf{0}$, contradicting observability of $(\mathbf{A}, \mathbf{C})$ (by the Popov–Belevitch–Hautus test; detectability gives the same contradiction since $\operatorname{Re}(\lambda) \ge 0$).

---

### Worked Example 20.3 — Discrete Backwards Riccati/DARE & Continuous Double-Integrator CARE

**(a) Scalar discrete-time LQR & DARE:** Let $a = 1.2$ (open-loop unstable!), $b = 1$, $q = 1$, $r = 1$, $X_3 = 2$, horizon $h = 3$.
- Backwards recursion $K_k = \frac{b X_{k+1} a}{r + b^2 X_{k+1}}$, $X_k = q + a^2 X_{k+1} - \frac{(a X_{k+1} b)^2}{r + b^2 X_{k+1}}$:

| Step $k$ | $X_{k+1}$ | Feedback Gain $K_k$ | Cost-to-go Matrix $X_k$ | Closed-loop Factor $a - bK_k$ |
|---:|---:|---:|---:|---:|
| $2$ | $2.000000$ | $0.800000$ | $1.960000$ | $0.400000$ |
| $1$ | $1.960000$ | $0.794595$ | $1.953514$ | $0.405405$ |
| $0$ | $1.953514$ | $0.793704$ | $1.952445$ | $0.406296$ |

- Forward rollout check from $x_0 = 1$: total cost $\sum_{k=0}^2 (x_k^2 + u_k^2) + 2x_3^2 = 1.9524450952 = X_0 x_0^2$ (exact).
- Infinite-horizon DARE: $X = 1 + 1.44X - \frac{1.44X^2}{1+X} \implies X^2 - 1.44X - 1 = 0$. The unique positive root is
  $$X_\infty = \frac{1.44 + \sqrt{1.44^2 + 4}}{2} = 1.952234, \qquad K_\infty = \frac{1.2 X_\infty}{1 + X_\infty} = 0.793528, \qquad a - bK_\infty = 0.406472 \in (-1, 1).$$
  Notice how rapidly $X_k$ approaches $X_\infty$ in just 3 backward steps!

**(b) $2 \times 2$ continuous-time double integrator CARE:** $\dot{x}_1 = x_2$, $\dot{x}_2 = u$, $\mathbf{Q} = \mathbf{I}_2$, $\mathbf{R} = [1]$:
$$\mathbf{A} = \begin{bmatrix}0 & 1 \\ 0 & 0\end{bmatrix}, \quad \mathbf{B} = \begin{bmatrix}0 \\ 1\end{bmatrix}, \quad \mathbf{X} = \begin{bmatrix}x_{11} & x_{12} \\ x_{12} & x_{22}\end{bmatrix}.$$
Expanding $\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} - \mathbf{X}\mathbf{B}\mathbf{B}^\top\mathbf{X} + \mathbf{I}_2 = \mathbf{0}$ entrywise:
- $(1,1)$: $1 - x_{12}^2 = 0 \implies x_{12} = 1$ (positive root);
- $(2,2)$: $2x_{12} + 1 - x_{22}^2 = 0 \implies x_{22}^2 = 3 \implies x_{22} = \sqrt{3}$;
- $(1,2)$: $x_{11} - x_{12}x_{22} = 0 \implies x_{11} = \sqrt{3}$.

Thus $\mathbf{X} = \begin{bmatrix}\sqrt{3} & 1 \\ 1 & \sqrt{3}\end{bmatrix} \succ \mathbf{0}$ ($\det\mathbf{X} = 2$), optimal gain $\mathbf{K} = \mathbf{B}^\top\mathbf{X} = [1, \sqrt{3}]$, and closed-loop characteristic polynomial $s^2 + \sqrt{3}\,s + 1 = 0$, giving Butterworth-like poles at $s = -\frac{\sqrt{3}}{2} \pm \frac{1}{2}j = -0.866025 \pm 0.500000j$ (damping ratio $\zeta = \sqrt{3}/2 = 0.866$).

---

## `20.3` $\mathcal{H}_2$ & $\mathcal{H}_\infty$ Control: LFTs, Dual Plants, Bounded Real Lemma & $3\times 3$ Synthesis LMIs

### 1. Computing $\|\mathbf{G}\|_{\mathcal{H}_2}$ via Lyapunov Gramians *(Resolves `E-P0-15`)*

Let $\mathbf{G}(s) = \mathbf{C}(s\mathbf{I}_n - \mathbf{A})^{-1}\mathbf{B}$ be strictly proper with Hurwitz $\mathbf{A}$. Its impulse response is $\mathbf{g}(t) = \mathbf{C}e^{\mathbf{A}t}\mathbf{B}$ ($t \ge 0$), so the $i$-th column $\mathbf{g}_i(t)$ is the zero-input response starting from $\mathbf{x}(0^+) = \mathbf{B}\mathbf{e}_i$ (the $i$-th column of $\mathbf{B}$).

Consider $V(t) = \mathbf{x}(t)^\top\mathbf{L}\mathbf{x}(t)$ along the autonomous dynamics $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$:
$$\dot{V}(t) + \mathbf{y}(t)^\top\mathbf{y}(t) = \mathbf{x}(t)^\top\!\left(\mathbf{A}^\top\mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C}\right)\mathbf{x}(t).$$
**(`E-P0-15` fix):** Source `IIB-Notes/4F3-notes/detailed.tex` L320, L322, L329 erroneously wrote $AL + LA + C^T C = 0$ (missing the transpose on $\mathbf{A}$). Setting $\mathbf{L} = \mathbf{L}^\top \succeq \mathbf{0}$ to solve the correct **observability Lyapunov equation**
$$\mathbf{A}^\top\mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0},$$
integrating from $0$ to $\infty$ (using $\mathbf{x}(\infty) = \mathbf{0}$) yields $\|\mathbf{y}\|_2^2 = \mathbf{x}_0^\top\mathbf{L}\mathbf{x}_0$. Setting $\mathbf{x}_0 = \mathbf{B}\mathbf{e}_i$ and summing over $i = 1, \dots, m$:
$$\|\mathbf{G}\|_{\mathcal{H}_2} = \frac{1}{\sqrt{2\pi}}\|\mathbf{G}\|_{2,\mathrm{4F3}} = \sqrt{\sum_{i=1}^m \mathbf{e}_i^\top \mathbf{B}^\top\mathbf{L}\mathbf{B}\mathbf{e}_i} = \sqrt{\mathrm{tr}(\mathbf{B}^\top\mathbf{L}\mathbf{B})}.$$
By duality (Lemma 20.1), equivalently $\|\mathbf{G}\|_{\mathcal{H}_2} = \sqrt{\mathrm{tr}(\mathbf{C}\mathbf{P}\mathbf{C}^\top)}$, where $\mathbf{P} = \mathbf{P}^\top \succeq \mathbf{0}$ solves the controllability Lyapunov equation $\mathbf{A}\mathbf{P} + \mathbf{P}\mathbf{A}^\top + \mathbf{B}\mathbf{B}^\top = \mathbf{0}$.

### 2. Generalised Plants & Lower Linear Fractional Transformations (LFTs)

To unify disturbance rejection, tracking, and control-effort penalties, partition the **generalised plant** $\mathbf{P}(s)$ with exogenous disturbance input $\bar{\mathbf{w}}(s)$, control input $\bar{\mathbf{u}}(s)$, performance output $\bar{\mathbf{z}}(s)$, and measured output $\bar{\mathbf{y}}(s)$ *(fixing `4F3/detailed.tex` L349, which reversed $[\bar{\mathbf{u}}; \bar{\mathbf{w}}]$)*:
$$\begin{bmatrix}\bar{\mathbf{z}}(s) \\ \bar{\mathbf{y}}(s)\end{bmatrix} = \begin{bmatrix}\mathbf{P}_{11}(s) & \mathbf{P}_{12}(s) \\ \mathbf{P}_{21}(s) & \mathbf{P}_{22}(s)\end{bmatrix}\begin{bmatrix}\bar{\mathbf{w}}(s) \\ \bar{\mathbf{u}}(s)\end{bmatrix}.$$
Closing the feedback loop with $\bar{\mathbf{u}}(s) = \mathbf{K}(s)\bar{\mathbf{y}}(s)$ gives $\bar{\mathbf{y}} = \mathbf{P}_{21}\bar{\mathbf{w}} + \mathbf{P}_{22}\mathbf{K}\bar{\mathbf{y}} \implies \bar{\mathbf{y}} = (\mathbf{I} - \mathbf{P}_{22}\mathbf{K})^{-1}\mathbf{P}_{21}\bar{\mathbf{w}}$ (assuming well-posedness, i.e., $\det(\mathbf{I} - \mathbf{P}_{22}(\infty)\mathbf{K}(\infty)) \neq 0$). Substituting into $\bar{\mathbf{z}} = \mathbf{P}_{11}\bar{\mathbf{w}} + \mathbf{P}_{12}\mathbf{K}\bar{\mathbf{y}}$ defines the **lower LFT**:
$$\mathcal{F}_l(\mathbf{P}(s), \mathbf{K}(s)) \triangleq \mathbf{T}_{\bar{\mathbf{w}} \to \bar{\mathbf{z}}}(s) = \mathbf{P}_{11}(s) + \mathbf{P}_{12}(s)\mathbf{K}(s)\bigl(\mathbf{I} - \mathbf{P}_{22}(s)\mathbf{K}(s)\bigr)^{-1}\mathbf{P}_{21}(s).$$
Moreover, taking the matrix transpose yields the exact LFT duality identity:
$$\mathcal{F}_l(\mathbf{P}, \mathbf{K})^\top = \mathbf{P}_{11}^\top + \mathbf{P}_{21}^\top \mathbf{K}^\top (\mathbf{I} - \mathbf{P}_{22}^\top \mathbf{K}^\top)^{-1}\mathbf{P}_{12}^\top = \mathcal{F}_l(\mathbf{P}^\top, \mathbf{K}^\top),$$
where $\mathbf{P}^\top = \begin{bmatrix}\mathbf{P}_{11}^\top & \mathbf{P}_{21}^\top \\ \mathbf{P}_{12}^\top & \mathbf{P}_{22}^\top\end{bmatrix}$ has state-space realisation $(\mathbf{A}^\top, [\mathbf{C}_1^\top, \mathbf{C}_2^\top], [\mathbf{B}_1^\top; \mathbf{B}_2^\top], \mathbf{D}^\top)$.

### 3. $\mathcal{H}_2$ Optimal Control (State Feedback & Output Feedback)

#### (a) State Feedback ($\mathbf{y} = \mathbf{x}$)
Consider the standard generalised plant (with $\mathbf{D}_{12}^\top\mathbf{D}_{12} = \mathbf{I}$ and $\mathbf{D}_{12}^\top\mathbf{C}_1 = \mathbf{0}$):
$$\begin{bmatrix}\dot{\mathbf{x}} \\ \mathbf{z} \\ \mathbf{y}\end{bmatrix} = \begin{bmatrix}\mathbf{A} & \mathbf{B}_1 & \mathbf{B}_2 \\ \begin{bmatrix}\mathbf{C}_1 \\ \mathbf{0}\end{bmatrix} & \mathbf{0} & \begin{bmatrix}\mathbf{0} \\ \mathbf{I}\end{bmatrix} \\ \mathbf{I} & \mathbf{0} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{w} \\ \mathbf{u}\end{bmatrix},$$
assuming $(\mathbf{A}, \mathbf{B}_2)$ stabilizable and $(\mathbf{A}, \mathbf{C}_1)$ detectable. Let $\mathbf{X} = \mathbf{X}^\top \succeq \mathbf{0}$ be the unique stabilising solution to the CARE $\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}_1^\top\mathbf{C}_1 - \mathbf{X}\mathbf{B}_2\mathbf{B}_2^\top\mathbf{X} = \mathbf{0}$, and define $\mathbf{F} \triangleq \mathbf{B}_2^\top\mathbf{X}$ and the auxiliary signal $\mathbf{v}(t) \triangleq \mathbf{u}(t) + \mathbf{F}\mathbf{x}(t)$.

Applying unit impulse $\mathbf{w}(t) = \mathbf{e}_i\delta(t)$ sets $\mathbf{x}(0^+) = \mathbf{B}_1\mathbf{e}_i$ with $\mathbf{w}(t) = \mathbf{0}$ for $t > 0$. By Theorem 20.5, for any stabilising controller $\mathbf{K}(s)$,
$$\bigl\|\mathbf{z}\big|_{\mathbf{w}=\mathbf{e}_i\delta}\bigr\|_2^2 = \mathbf{e}_i^\top\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1\mathbf{e}_i + \bigl\|\mathbf{v}\big|_{\mathbf{x}(0^+)=\mathbf{B}_1\mathbf{e}_i}\bigr\|_2^2.$$
Summing over all input channels $i = 1, \dots, m_1$ gives the exact **cost decomposition**:
$$\|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_{\mathcal{H}_2}^2 = \frac{1}{2\pi}\|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_{2,\mathrm{4F3}}^2 = \mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1) + \|\mathbf{T}_{\mathbf{w} \to \mathbf{v}}\|_{\mathcal{H}_2}^2.$$
The constant state-feedback law $\mathbf{u} = -\mathbf{F}\mathbf{x} = -\mathbf{B}_2^\top\mathbf{X}\mathbf{x}$ enforces $\mathbf{v} \equiv \mathbf{0}$ and stabilises $\mathbf{A} - \mathbf{B}_2\mathbf{F}$ (by CARE), achieving the global minimum:
$$\min_{\mathbf{K}\text{ stabilising}} \|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_{\mathcal{H}_2} = \sqrt{\mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1)} \qquad \left(\text{in `4F3` units: } \sqrt{2\pi}\,\sqrt{\mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1)}\right).$$

#### (b) Output Feedback via Dual Plant & FARE
Now let $\mathbf{w} = [\mathbf{w}_1^\top, \mathbf{w}_2^\top]^\top$ contain driving noise $\mathbf{w}_1$ and sensor noise $\mathbf{w}_2$:
$$\begin{bmatrix}\dot{\mathbf{x}} \\ \mathbf{z} \\ \mathbf{y}\end{bmatrix} = \begin{bmatrix}\mathbf{A} & [\mathbf{B}_1 \;\; \mathbf{0}] & \mathbf{B}_2 \\ \begin{bmatrix}\mathbf{C}_1 \\ \mathbf{0}\end{bmatrix} & \mathbf{0} & \begin{bmatrix}\mathbf{0} \\ \mathbf{I}\end{bmatrix} \\ \mathbf{C}_2 & [\mathbf{0} \;\; \mathbf{I}] & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{w} \\ \mathbf{u}\end{bmatrix},$$
assuming additionally that $(\mathbf{A}, \mathbf{B}_1)$ is stabilizable and $(\mathbf{A}, \mathbf{C}_2)$ is detectable. The exact same completion of squares holds (with $\mathbf{w}_2$ not entering $\dot{\mathbf{x}}$):
$$\|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_{\mathcal{H}_2}^2 = \mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1) + \|\mathcal{F}_l(\tilde{\mathbf{P}}, \mathbf{K})\|_{\mathcal{H}_2}^2,$$
where $\tilde{\mathbf{P}}$ is the plant from $(\mathbf{w}, \mathbf{u})$ to $(\mathbf{v}, \mathbf{y})$:
$$\tilde{\mathbf{P}}: \begin{bmatrix}\dot{\mathbf{x}} \\ \mathbf{v} \\ \mathbf{y}\end{bmatrix} = \begin{bmatrix}\mathbf{A} & [\mathbf{B}_1 \;\; \mathbf{0}] & \mathbf{B}_2 \\ \mathbf{F} & \mathbf{0} & \mathbf{I} \\ \mathbf{C}_2 & [\mathbf{0} \;\; \mathbf{I}] & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{w} \\ \mathbf{u}\end{bmatrix}.$$
*Note on the $\mathbf{B}_1$ impulse:* Setting $\mathbf{x}(0^+) = \mathbf{B}_1\mathbf{e}_i$ handles $\mathbf{w}_1$ identically to (a), and for $\mathbf{w}_2$ we have $\mathbf{x}(0^+) = \mathbf{0}$ so its contribution to the constant term is $0$. Invoking transpose duality (Lemma 20.1), $\|\mathcal{F}_l(\tilde{\mathbf{P}}, \mathbf{K})\|_{\mathcal{H}_2} = \|\mathcal{F}_l(\tilde{\mathbf{P}}^\top, \mathbf{K}^\top)\|_{\mathcal{H}_2}$, where $\tilde{\mathbf{P}}^\top$ has realisation:
$$\tilde{\mathbf{P}}^\top: \begin{bmatrix}\dot{\tilde{\mathbf{x}}} \\ \tilde{\mathbf{v}} \\ \tilde{\mathbf{y}}\end{bmatrix} = \begin{bmatrix}\mathbf{A}^\top & \mathbf{F}^\top & \mathbf{C}_2^\top \\ \begin{bmatrix}\mathbf{B}_1^\top \\ \mathbf{0}\end{bmatrix} & \mathbf{0} & \begin{bmatrix}\mathbf{0} \\ \mathbf{I}\end{bmatrix} \\ \mathbf{B}_2^\top & \mathbf{I} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\tilde{\mathbf{x}} \\ \tilde{\mathbf{w}} \\ \tilde{\mathbf{u}}\end{bmatrix}.$$
This is **identically** a state-feedback-like $\mathcal{H}_2$ problem with $(\mathbf{A}, \mathbf{B}_1, \mathbf{B}_2, \mathbf{C}_1, \mathbf{C}_2) \mapsto (\mathbf{A}^\top, \mathbf{F}^\top, \mathbf{C}_2^\top, \mathbf{B}_1^\top, \mathbf{B}_2^\top)$! Let $\mathbf{Y} = \mathbf{Y}^\top \succeq \mathbf{0}$ be the unique stabilising solution to the **Filter Algebraic Riccati Equation (FARE)** (so $\mathbf{A} - \mathbf{Y}\mathbf{C}_2^\top\mathbf{C}_2$ is Hurwitz):
$$\mathbf{A}\mathbf{Y} + \mathbf{Y}\mathbf{A}^\top + \mathbf{B}_1\mathbf{B}_1^\top - \mathbf{Y}\mathbf{C}_2^\top\mathbf{C}_2\mathbf{Y} = \mathbf{0}, \qquad \mathbf{H} \triangleq \mathbf{Y}\mathbf{C}_2^\top.$$
By Theorem 20.5 on $\tilde{\mathbf{P}}^\top$,
$$\|\mathcal{F}_l(\tilde{\mathbf{P}}^\top, \mathbf{K}^\top)\|_{\mathcal{H}_2}^2 = \mathrm{tr}(\mathbf{F}\mathbf{Y}\mathbf{F}^\top) + \|\mathbf{T}_{\tilde{\mathbf{w}} \to \tilde{\mathbf{u}} + \mathbf{H}^\top\tilde{\mathbf{x}}}\|_{\mathcal{H}_2}^2.$$
Because $\tilde{\mathbf{w}} = \tilde{\mathbf{y}} - \mathbf{B}_2^\top\tilde{\mathbf{x}}$ is reconstructible, the optimal observer
$$\dot{\tilde{\mathbf{x}}}_k = \mathbf{A}^\top\tilde{\mathbf{x}}_k + \mathbf{F}^\top(\tilde{\mathbf{y}} - \mathbf{B}_2^\top\tilde{\mathbf{x}}_k) + \mathbf{C}_2^\top\tilde{\mathbf{u}}, \qquad \tilde{\mathbf{u}} = -\mathbf{H}^\top\tilde{\mathbf{x}}_k$$
drives the error $\tilde{\mathbf{x}} - \tilde{\mathbf{x}}_k$ to zero (with Hurwitz error dynamics $\mathbf{A}^\top - \mathbf{F}^\top\mathbf{B}_2^\top$), zeroing the residual norm! In state-space form, $\mathbf{K}^\top$ is *(fixing `4F3/detailed.tex` L508, which wrote $F$ instead of $\mathbf{F}^\top$)*:
$$\mathbf{K}^\top: \begin{bmatrix}\dot{\tilde{\mathbf{x}}}_k \\ \tilde{\mathbf{u}}\end{bmatrix} = \begin{bmatrix}\mathbf{A}^\top - \mathbf{F}^\top\mathbf{B}_2^\top - \mathbf{C}_2^\top\mathbf{H}^\top & \mathbf{F}^\top \\ -\mathbf{H}^\top & \mathbf{0}\end{bmatrix}\begin{bmatrix}\tilde{\mathbf{x}}_k \\ \tilde{\mathbf{y}}\end{bmatrix}.$$
Taking the state-space transpose gives the optimal dynamic output-feedback controller $\mathbf{K}(s)$:
$$\mathbf{K}: \begin{bmatrix}\dot{\mathbf{x}}_k \\ \mathbf{u}\end{bmatrix} = \begin{bmatrix}\mathbf{A} - \mathbf{B}_2\mathbf{F} - \mathbf{H}\mathbf{C}_2 & -\mathbf{H} \\ \mathbf{F} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x}_k \\ \mathbf{y}\end{bmatrix}.$$
*(Equivalently, setting $\hat{\mathbf{x}} = -\mathbf{x}_k$ gives the familiar Kalman-observer form $\dot{\hat{\mathbf{x}}} = \mathbf{A}\hat{\mathbf{x}} + \mathbf{B}_2\mathbf{u} + \mathbf{H}(\mathbf{y} - \mathbf{C}_2\hat{\mathbf{x}})$ with $\mathbf{u} = -\mathbf{F}\hat{\mathbf{x}}$!)*

The **exact minimum $\mathcal{H}_2$ norm** is
$$\min_{\mathbf{K}\text{ stabilising}} \|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_{\mathcal{H}_2} = \sqrt{\mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1) + \mathrm{tr}(\mathbf{F}\mathbf{Y}\mathbf{F}^\top)} \qquad \left(\text{in `4F3` units: } \sqrt{2\pi}\,\sqrt{\mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1) + \mathrm{tr}(\mathbf{F}\mathbf{Y}\mathbf{F}^\top)}\right),$$
*(fixing `4F3/detailed.tex` L533, which erroneously split the square root into $\sqrt{\mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1)} + \sqrt{\mathrm{tr}(\mathbf{F}\mathbf{Y}\mathbf{F}^\top)}$, overstating the norm because $\sqrt{a+b} < \sqrt{a} + \sqrt{b}$ for $a,b > 0$!)* and by the Separation Principle the closed-loop poles are $\sigma(\mathbf{A} - \mathbf{B}_2\mathbf{F}) \cup \sigma(\mathbf{A} - \mathbf{H}\mathbf{C}_2)$.

### 4. $\mathcal{H}_\infty$ Optimal Control (Bounded Real Lemma & Dual Riccati Synthesis)

Unlike $\mathcal{H}_2$ (average/RMS energy), $\mathcal{H}_\infty$ guarantees a **worst-case** $L_2$-gain bound $\|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_\infty \le \gamma$ (suboptimal synthesis for a prescribed $\gamma > 0$; optimal $\gamma^*$ is found by bisection).

#### (a) Bounded Real Lemma (Analysis Test)
Consider a stable system $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$, $\mathbf{y} = \mathbf{C}\mathbf{x}$, $\mathbf{x}(0) = \mathbf{0}$. For a storage function $V = \mathbf{x}^\top\mathbf{X}\mathbf{x}$ with $\mathbf{X} = \mathbf{X}^\top \succeq \mathbf{0}$, differentiate and add the supply rate $\mathbf{y}^\top\mathbf{y} - \gamma^2\mathbf{u}^\top\mathbf{u}$:
$$\dot{V} + \mathbf{y}^\top\mathbf{y} - \gamma^2\mathbf{u}^\top\mathbf{u} = \mathbf{x}^\top(\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C})\mathbf{x} + 2\mathbf{u}^\top\mathbf{B}^\top\mathbf{X}\mathbf{x} - \gamma^2\mathbf{u}^\top\mathbf{u}.$$
Completing the square in $\mathbf{u}$ (maximising over the worst-case disturbance $\mathbf{u}^* = \gamma^{-2}\mathbf{B}^\top\mathbf{X}\mathbf{x}$):
$$\dot{V} + \mathbf{y}^\top\mathbf{y} - \gamma^2\mathbf{u}^\top\mathbf{u} = \mathbf{x}^\top\!\left(\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C} + \gamma^{-2}\mathbf{X}\mathbf{B}\mathbf{B}^\top\mathbf{X}\right)\mathbf{x} - \gamma^2\bigl\|\mathbf{u} - \gamma^{-2}\mathbf{B}^\top\mathbf{X}\mathbf{x}\bigr\|_2^2.$$
Thus if $\mathbf{X} = \mathbf{X}^\top \succeq \mathbf{0}$ satisfies the **Bounded Real Riccati equation**
$$\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C} + \gamma^{-2}\mathbf{X}\mathbf{B}\mathbf{B}^\top\mathbf{X} = \mathbf{0},$$
integrating from $0$ to $\infty$ yields $\|\mathbf{y}\|_2^2 - \gamma^2\|\mathbf{u}\|_2^2 \le 0 \implies \|\mathbf{G}\|_\infty \le \gamma$. (For the strict bound $\|\mathbf{G}\|_\infty < \gamma$, the Bounded Real Lemma states equivalence to existence of a stabilising $\mathbf{X} \succeq \mathbf{0}$ with $\mathbf{A} + \gamma^{-2}\mathbf{B}\mathbf{B}^\top\mathbf{X}$ Hurwitz, which can be tested by bisection over $\gamma$.)

#### (b) $\mathcal{H}_\infty$ State Feedback
Using the same generalised plant as in §20.3.3(b) (with $\mathbf{x}(0) = \mathbf{0}$ and stabilizable/detectable assumptions — noting `4F3/detailed.tex` L596 wrote $(A, C_2)$ twice instead of $(A, C_1)$ and $(A, C_2)$), consider $V = \mathbf{x}^\top\mathbf{X}\mathbf{x}$:
$$\begin{aligned}
\dot{V} + \mathbf{z}^\top\mathbf{z} - \gamma^2\mathbf{w}^\top\mathbf{w} &= \mathbf{x}^\top\!\left(\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}_1^\top\mathbf{C}_1 + \mathbf{X}(\gamma^{-2}\mathbf{B}_1\mathbf{B}_1^\top - \mathbf{B}_2\mathbf{B}_2^\top)\mathbf{X}\right)\mathbf{x} \\
&\quad + \|\mathbf{u} + \mathbf{B}_2^\top\mathbf{X}\mathbf{x}\|_2^2 - \gamma^2\left\|\mathbf{w} - \gamma^{-2}\begin{bmatrix}\mathbf{B}_1^\top \\ \mathbf{0}\end{bmatrix}\mathbf{X}\mathbf{x}\right\|_2^2.
\end{aligned}$$
*(Fixing `4F3/detailed.tex` L604, L614, which omitted $-\mathbf{X}\mathbf{B}_2\mathbf{B}_2^\top\mathbf{X}$ and wrote $C^TC, BB^T$ without subscripts!)*

Choose $\mathbf{X} = \mathbf{X}^\top \succeq \mathbf{0}$ satisfying:
1. **$\mathcal{H}_\infty$ control Riccati equation:** $\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}_1^\top\mathbf{C}_1 + \mathbf{X}(\gamma^{-2}\mathbf{B}_1\mathbf{B}_1^\top - \mathbf{B}_2\mathbf{B}_2^\top)\mathbf{X} = \mathbf{0}$;
2. **Nominal closed-loop stability** (under $\mathbf{u} = -\mathbf{B}_2^\top\mathbf{X}\mathbf{x}$, $\mathbf{w} = \mathbf{0}$; fixing `4F3` L615 typo "with $u=0$"): $\mathbf{A} - \mathbf{B}_2\mathbf{B}_2^\top\mathbf{X}$ is Hurwitz;
3. **Worst-case disturbance stability** (under $\mathbf{u} = -\mathbf{B}_2^\top\mathbf{X}\mathbf{x}$, $\mathbf{w}_1 = \gamma^{-2}\mathbf{B}_1^\top\mathbf{X}\mathbf{x}$): $\mathbf{A} + (\gamma^{-2}\mathbf{B}_1\mathbf{B}_1^\top - \mathbf{B}_2\mathbf{B}_2^\top)\mathbf{X}$ is Hurwitz.

*(Notice that as $\gamma \to \infty$, $\gamma^{-2}\mathbf{B}_1\mathbf{B}_1^\top \to \mathbf{0}$ and this reduces cleanly to the $\mathcal{H}_2$/LQR CARE!)* Integrating from $0$ to $\infty$ yields the fundamental **minimax identity**:
$$\|\mathbf{z}\|_2^2 - \gamma^2\|\mathbf{w}\|_2^2 = \bigl\|\underbrace{\mathbf{u} + \mathbf{B}_2^\top\mathbf{X}\mathbf{x}}_{\mathbf{v}}\bigr\|_2^2 - \gamma^2\bigl\|\underbrace{\mathbf{w} - \gamma^{-2}\begin{bmatrix}\mathbf{B}_1^\top \\ \mathbf{0}\end{bmatrix}\mathbf{X}\mathbf{x}}_{\mathbf{r}}\bigr\|_2^2.$$
For **state feedback**, setting $\mathbf{u} = -\mathbf{B}_2^\top\mathbf{X}\mathbf{x}$ forces $\mathbf{v} \equiv \mathbf{0}$, immediately guaranteeing $\|\mathbf{z}\|_2^2 \le \gamma^2\|\mathbf{w}\|_2^2$, i.e., $\|\mathbf{T}_{\mathbf{w}\to\mathbf{z}}\|_\infty \le \gamma$.

#### (c) $\mathcal{H}_\infty$ Output Feedback & Dual Riccati *(Resolves `E-P0-15`)*
For output feedback, the identity above shows $\|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_\infty \le \gamma \iff \|\mathbf{T}_{\mathbf{r} \to \mathbf{v}}\|_\infty \le \gamma$ (for internally stabilising $\mathbf{K}$). Substituting $\mathbf{w}_1 = \mathbf{r}_1 + \gamma^{-2}\mathbf{B}_1^\top\mathbf{X}\mathbf{x}$ shifts the dynamics matrix to the **worst-case $\hat{\mathbf{A}} \triangleq \mathbf{A} + \gamma^{-2}\mathbf{B}_1\mathbf{B}_1^\top\mathbf{X}$**. Setting $\mathbf{F} = \mathbf{B}_2^\top\mathbf{X}$, the reduced plant $\tilde{\mathbf{P}}$ and its transpose dual $\tilde{\mathbf{P}}^\top$ are
$$\tilde{\mathbf{P}}: \begin{bmatrix}\dot{\mathbf{x}} \\ \mathbf{v} \\ \mathbf{y}\end{bmatrix} = \begin{bmatrix}\hat{\mathbf{A}} & [\mathbf{B}_1 \;\; \mathbf{0}] & \mathbf{B}_2 \\ \mathbf{F} & \mathbf{0} & \mathbf{I} \\ \mathbf{C}_2 & [\mathbf{0} \;\; \mathbf{I}] & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{r} \\ \mathbf{u}\end{bmatrix}, \qquad \tilde{\mathbf{P}}^\top: \begin{bmatrix}\dot{\tilde{\mathbf{x}}} \\ \tilde{\mathbf{v}} \\ \tilde{\mathbf{y}}\end{bmatrix} = \begin{bmatrix}\hat{\mathbf{A}}^\top & \mathbf{F}^\top & \mathbf{C}_2^\top \\ \begin{bmatrix}\mathbf{B}_1^\top \\ \mathbf{0}\end{bmatrix} & \mathbf{0} & \begin{bmatrix}\mathbf{0} \\ \mathbf{I}\end{bmatrix} \\ \mathbf{B}_2^\top & \mathbf{I} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\tilde{\mathbf{x}} \\ \tilde{\mathbf{r}} \\ \tilde{\mathbf{u}}\end{bmatrix}.$$
By Lemma 20.1, $\|\mathcal{F}_l(\tilde{\mathbf{P}}, \mathbf{K})\|_\infty \le \gamma \iff \|\mathcal{F}_l(\tilde{\mathbf{P}}^\top, \mathbf{K}^\top)\|_\infty \le \gamma$. Applying the state-feedback completion of squares to $\tilde{\mathbf{P}}^\top$ with $\tilde{V} = \tilde{\mathbf{x}}^\top\mathbf{Y}\tilde{\mathbf{x}}$ ($\mathbf{Y} = \mathbf{Y}^\top \succeq \mathbf{0}$) gives:
$$\frac{d\tilde{V}}{dt} + \tilde{\mathbf{v}}^\top\tilde{\mathbf{v}} - \gamma^2\tilde{\mathbf{r}}^\top\tilde{\mathbf{r}} = \tilde{\mathbf{x}}^\top\!\left[\mathbf{Y}\hat{\mathbf{A}}^\top + \hat{\mathbf{A}}\mathbf{Y} + \mathbf{B}_1\mathbf{B}_1^\top - \mathbf{Y}\bigl(\mathbf{C}_2^\top\mathbf{C}_2 - \gamma^{-2}\mathbf{F}^\top\mathbf{F}\bigr)\mathbf{Y}\right]\tilde{\mathbf{x}} + \|\tilde{\mathbf{u}} + \mathbf{C}_2\mathbf{Y}\tilde{\mathbf{x}}\|_2^2 - \gamma^2\|\tilde{\mathbf{r}} - \gamma^{-2}\mathbf{F}\mathbf{Y}\tilde{\mathbf{x}}\|_2^2.$$
**(`E-P0-15` fix):** Source `IIB-Notes/4F3-notes/detailed.tex` L683 and L689 printed `F^F` instead of $\mathbf{F}^\top\mathbf{F}$. Setting the bracket to zero yields the **coupled dual $\mathcal{H}_\infty$ Riccati equation**:
$$\mathbf{Y}\hat{\mathbf{A}}^\top + \hat{\mathbf{A}}\mathbf{Y} + \mathbf{B}_1\mathbf{B}_1^\top - \mathbf{Y}\bigl(\mathbf{C}_2^\top\mathbf{C}_2 - \gamma^{-2}\mathbf{F}^\top\mathbf{F}\bigr)\mathbf{Y} = \mathbf{0}.$$
*Equivalence to the classic DGKF spectral-radius test:* Writing $\mathbf{Y}_\infty$ for the decoupled $\mathcal{H}_\infty$ filter Riccati solution of $\mathbf{A}\mathbf{Y}_\infty + \mathbf{Y}_\infty\mathbf{A}^\top + \mathbf{B}_1\mathbf{B}_1^\top + \mathbf{Y}_\infty(\gamma^{-2}\mathbf{C}_1^\top\mathbf{C}_1 - \mathbf{C}_2^\top\mathbf{C}_2)\mathbf{Y}_\infty = \mathbf{0}$, a stabilising solution $\mathbf{Y} \succeq \mathbf{0}$ exists if and only if $\mathbf{X} \succeq \mathbf{0}$, $\mathbf{Y}_\infty \succeq \mathbf{0}$, and the coupling condition $\rho(\mathbf{X}\mathbf{Y}_\infty) < \gamma^2$ holds, in which case $\mathbf{Y} = \mathbf{Y}_\infty(\mathbf{I} - \gamma^{-2}\mathbf{X}\mathbf{Y}_\infty)^{-1}$.

Setting $\mathbf{H} = \mathbf{Y}\mathbf{C}_2^\top$, the dual observer *(fixing `4F3` L694 missing transpose on $\mathbf{B}_2^\top$ and $\mathbf{F}^\top\tilde{\mathbf{r}}_{\mathrm{est}}$, and L703 missing transpose on $\mathbf{F}^\top$)* is
$$\dot{\tilde{\mathbf{x}}}_k = \hat{\mathbf{A}}^\top\tilde{\mathbf{x}}_k + \mathbf{F}^\top(\tilde{\mathbf{y}} - \mathbf{B}_2^\top\tilde{\mathbf{x}}_k) - \mathbf{C}_2^\top\mathbf{H}^\top\tilde{\mathbf{x}}_k, \qquad \tilde{\mathbf{u}} = -\mathbf{H}^\top\tilde{\mathbf{x}}_k.$$
Transposing yields the **central suboptimal $\mathcal{H}_\infty$ output-feedback controller**:
$$\mathbf{K}: \begin{bmatrix}\dot{\mathbf{x}}_k \\ \mathbf{u}\end{bmatrix} = \begin{bmatrix}\hat{\mathbf{A}} - \mathbf{B}_2\mathbf{F} - \mathbf{H}\mathbf{C}_2 & -\mathbf{H} \\ \mathbf{F} & \mathbf{0}\end{bmatrix}\begin{bmatrix}\mathbf{x}_k \\ \mathbf{y}\end{bmatrix}.$$

### 5. Convex Optimisation & Synthesis LMIs (Schur Complement & Congruence)

A **Linear Matrix Inequality (LMI)** in decision variables $\mathbf{p} \in \mathbb{R}^q$ has the form
$$\mathbf{M}(\mathbf{p}) = \mathbf{M}_0 + \sum_{i=1}^q p_i \mathbf{M}_i \prec \mathbf{0}$$
(or $\preceq \mathbf{0}$), where $\mathbf{M}_i = \mathbf{M}_i^\top$. Its feasible set is **convex** (for any $\theta \in [0,1]$, $\mathbf{v}^\top \mathbf{M}(\theta\mathbf{p}_1 + (1-\theta)\mathbf{p}_2)\mathbf{v} = \theta\mathbf{v}^\top\mathbf{M}(\mathbf{p}_1)\mathbf{v} + (1-\theta)\mathbf{v}^\top\mathbf{M}(\mathbf{p}_2)\mathbf{v} < 0$) and can be solved globally in polynomial time via interior-point semidefinite programming (SDP).

1. **Lyapunov stability LMI:** An autonomous LTI system $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ is Hurwitz **if and only if** there exists $\mathbf{X} = \mathbf{X}^\top$ satisfying the strict LMIs
   $$\mathbf{X} \succ \mathbf{0}, \qquad \mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} \prec \mathbf{0}$$
   (guaranteeing $V = \mathbf{x}^\top\mathbf{X}\mathbf{x} > 0$ and $\dot{V} < 0$ for all $\mathbf{x} \neq \mathbf{0}$).

2. **Stabilising state-feedback LMI:** For $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ with $\mathbf{u} = \mathbf{K}\mathbf{x}$, stability requires $\mathbf{X} \succ \mathbf{0}$ and
   $$(\mathbf{A} + \mathbf{B}\mathbf{K})^\top\mathbf{X} + \mathbf{X}(\mathbf{A} + \mathbf{B}\mathbf{K}) \prec \mathbf{0}$$
   *(fixing `4F3/detailed.tex` L768/772, which used weak $\le 0$, allowing unstable poles on the imaginary axis!)*. This is a **bilinear** matrix inequality (BMI) because $\mathbf{X}$ and $\mathbf{K}$ multiply. Apply the congruence transformation $\mathbf{Y} = \mathbf{X}^{-1} \succ \mathbf{0}$ (pre- and post-multiplying by $\mathbf{Y}$) and substitute $\mathbf{Z} \triangleq \mathbf{K}\mathbf{Y}$:
   $$\mathbf{Y} \succ \mathbf{0}, \qquad \mathbf{Y}\mathbf{A}^\top + \mathbf{Z}^\top\mathbf{B}^\top + \mathbf{A}\mathbf{Y} + \mathbf{B}\mathbf{Z} \prec \mathbf{0}.$$
   This is strictly **linear** (convex) in $(\mathbf{Y}, \mathbf{Z})$. Once solved, recover $\mathbf{X} = \mathbf{Y}^{-1}$ and $\mathbf{K} = \mathbf{Z}\mathbf{Y}^{-1} = \mathbf{Z}\mathbf{X}$.

3. **Bounded Real Lemma $2 \times 2$ LMI (Analysis):** For $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}_w\mathbf{w}$, $\mathbf{z} = \mathbf{C}\mathbf{x}$, the dissipation inequality $\dot{V} + \mathbf{z}^\top\mathbf{z} - \gamma^2\mathbf{w}^\top\mathbf{w} \le 0$ for all $(\mathbf{x}, \mathbf{w})$ writes directly as the $2 \times 2$ block LMI:
   $$\begin{bmatrix}\mathbf{x} \\ \mathbf{w}\end{bmatrix}^\top \begin{bmatrix}\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C} & \mathbf{X}\mathbf{B}_w \\ \mathbf{B}_w^\top\mathbf{X} & -\gamma^2\mathbf{I}\end{bmatrix}\begin{bmatrix}\mathbf{x} \\ \mathbf{w}\end{bmatrix} \le 0 \iff \begin{bmatrix}\mathbf{A}^\top\mathbf{X} + \mathbf{X}\mathbf{A} + \mathbf{C}^\top\mathbf{C} & \mathbf{X}\mathbf{B}_w \\ \mathbf{B}_w^\top\mathbf{X} & -\gamma^2\mathbf{I}\end{bmatrix} \preceq \mathbf{0}.$$
   Note that this is even linear in $\mu = \gamma^2$, so minimizing $\mu$ subject to $\mathbf{X} \succ \mathbf{0}$ and the LMI directly computes $\|\mathbf{G}\|_\infty = \sqrt{\mu^*}$ in a single SDP!

4. **Complete 4-Step Derivation of the $3 \times 3$ $\mathcal{H}_\infty$ State-Feedback Synthesis LMI:**
   For $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{B}_w\mathbf{w}$, $\mathbf{z} = \mathbf{C}\mathbf{x} + \mathbf{D}\mathbf{u}$, we seek $\mathbf{u} = \mathbf{K}\mathbf{x}$ and $\mathbf{X} = \mathbf{X}^\top \succ \mathbf{0}$ minimizing $\gamma$ such that $\|\mathbf{T}_{\mathbf{w}\to\mathbf{z}}\|_\infty \le \gamma$.
   - *Step 1 (Closed-loop Bounded Real BMI):* Substitute $\mathbf{A}_{\mathrm{cl}} = \mathbf{A} + \mathbf{B}\mathbf{K}$ and $\mathbf{C}_{\mathrm{cl}} = \mathbf{C} + \mathbf{D}\mathbf{K}$:
     $$\begin{bmatrix}(\mathbf{A}+\mathbf{B}\mathbf{K})^\top\mathbf{X} + \mathbf{X}(\mathbf{A}+\mathbf{B}\mathbf{K}) + (\mathbf{C}+\mathbf{D}\mathbf{K})^\top(\mathbf{C}+\mathbf{D}\mathbf{K}) & \mathbf{X}\mathbf{B}_w \\ \mathbf{B}_w^\top\mathbf{X} & -\gamma^2\mathbf{I}\end{bmatrix} \preceq \mathbf{0}.$$
   - *Step 2 (Congruence with $\mathrm{diag}(\mathbf{Y}, \mathbf{I})$, $\mathbf{Y} = \mathbf{X}^{-1} \succ \mathbf{0}$):*
     $$\begin{bmatrix}\mathbf{Y}(\mathbf{A}+\mathbf{B}\mathbf{K})^\top + (\mathbf{A}+\mathbf{B}\mathbf{K})\mathbf{Y} + \mathbf{Y}(\mathbf{C}+\mathbf{D}\mathbf{K})^\top(\mathbf{C}+\mathbf{D}\mathbf{K})\mathbf{Y} & \mathbf{B}_w \\ \mathbf{B}_w^\top & -\gamma^2\mathbf{I}\end{bmatrix} \preceq \mathbf{0}.$$
   - *Step 3 (Block augmentation & Schur complement to linearize the quadratic term):* By Lemma 20.2(2) applied to the middle block $-\mathbf{I} \prec \mathbf{0}$ (whose Schur complement onto block $(1,1)$ adds $-\mathbf{Y}(\mathbf{C}+\mathbf{D}\mathbf{K})^\top(-\mathbf{I})^{-1}(\mathbf{C}+\mathbf{D}\mathbf{K})\mathbf{Y} = +\mathbf{Y}(\mathbf{C}+\mathbf{D}\mathbf{K})^\top(\mathbf{C}+\mathbf{D}\mathbf{K})\mathbf{Y}$ while leaving $\mathbf{B}_w$ and $-\gamma^2\mathbf{I}$ unchanged):
     $$\begin{bmatrix}\mathbf{Y}(\mathbf{A}+\mathbf{B}\mathbf{K})^\top + (\mathbf{A}+\mathbf{B}\mathbf{K})\mathbf{Y} & \mathbf{Y}(\mathbf{C}+\mathbf{D}\mathbf{K})^\top & \mathbf{B}_w \\ (\mathbf{C}+\mathbf{D}\mathbf{K})\mathbf{Y} & -\mathbf{I} & \mathbf{0} \\ \mathbf{B}_w^\top & \mathbf{0} & -\gamma^2\mathbf{I}\end{bmatrix} \preceq \mathbf{0}.$$
   - *Step 4 (Linearising change of variables $\mathbf{Z} = \mathbf{K}\mathbf{Y}$):*
     $$\begin{bmatrix}\mathbf{Y}\mathbf{A}^\top + \mathbf{Z}^\top\mathbf{B}^\top + \mathbf{A}\mathbf{Y} + \mathbf{B}\mathbf{Z} & \mathbf{Y}\mathbf{C}^\top + \mathbf{Z}^\top\mathbf{D}^\top & \mathbf{B}_w \\ \mathbf{C}\mathbf{Y} + \mathbf{D}\mathbf{Z} & -\mathbf{I} & \mathbf{0} \\ \mathbf{B}_w^\top & \mathbf{0} & -\gamma^2\mathbf{I}\end{bmatrix} \preceq \mathbf{0}, \qquad \mathbf{Y} \succ \mathbf{0}.$$
     *(Fixing `4F3/detailed.tex` L846, which typoed `BKZ` instead of $\mathbf{B}\mathbf{Z}$!)* Notice this is an exact convex LMI in $(\mathbf{Y}, \mathbf{Z}, \mu)$ with $\mu = \gamma^2$. Once solved, recover $\mathbf{X} = \mathbf{Y}^{-1}$ and **$\mathbf{K} = \mathbf{Z}\mathbf{Y}^{-1} = \mathbf{Z}\mathbf{X}$** (with strict $\prec \mathbf{0}$ guaranteeing internal asymptotic stability).

---

### Worked Example 20.4 — $\mathcal{H}_2$ Output Feedback, $\mathcal{H}_\infty$ CARE/Dual & $3 \times 3$ LMI Verification

Take the unstable scalar generalised plant $a = 1$, $b_1 = 1$, $b_2 = 1$, $c_1 = 1$, $c_2 = 1$.

**(a) Optimal $\mathcal{H}_2$ output feedback:**
- CARE: $2X + 1 - X^2 = 0 \implies X = 1 + \sqrt{2} = 2.414214$, $F = b_2 X = 1 + \sqrt{2}$.
- FARE: $2Y + 1 - Y^2 = 0 \implies Y = 1 + \sqrt{2} = 2.414214$, $H = Y c_2 = 1 + \sqrt{2}$.
- Closed-loop poles: both at $a - F = a - H = -\sqrt{2} = -1.414214$ (stable).
- Cost components: $b_1^\top X b_1 = 2.414214$, $F Y F^\top = (1 + \sqrt{2})^3 = 7 + 5\sqrt{2} = 14.071068$, total squared norm $= 16.485281$.
- Exact minimum norm: $\|\mathcal{F}_l(\mathbf{P}, \mathbf{K})\|_{\mathcal{H}_2} = \sqrt{16.485281} = \mathbf{4.060207}$ (in `4F3` units: $\sqrt{2\pi}\cdot 4.060207 = \mathbf{10.177430}$, verified independently via the $2 \times 2$ closed-loop Lyapunov equation $\mathrm{tr}(\mathbf{B}_{\mathrm{cl}}^\top\mathbf{L}_{\mathrm{cl}}\mathbf{B}_{\mathrm{cl}}) = 16.4852813742$!). *(By contrast, `4F3` L533's buggy sum of square roots gives $\sqrt{2\pi}(\sqrt{2.414214}+\sqrt{14.071068}) = 13.297453$, an error of $+30.7\%$!)*

**(b) $\mathcal{H}_\infty$ state feedback at $\gamma = 2$:**
- Riccati equation: $2X + 1 + (\frac{1}{4} - 1)X^2 = 0 \implies \frac{3}{4}X^2 - 2X - 1 = 0 \implies X = \frac{4 + 2\sqrt{7}}{3} = \mathbf{3.097168}$, $F = X$.
- Stability checks: nominal $a - b_2^2 X = -2.097168 < 0$; worst-case $a + (\gamma^{-2}b_1^2 - b_2^2)X = -\frac{\sqrt{7}}{2} = -1.322876 < 0$. Both are strictly stable! (For state feedback here, $1 - \gamma^{-2} > 0$ requires $\gamma > \gamma_{\mathrm{SF}}^* = 1$.)

**(c) Explicit LMI check via Sylvester's criterion:** With $\mathbf{C} = [1, 0]^\top$, $\mathbf{D} = [0, 1]^\top$, $Y = X^{-1} = 0.322876$, and $Z = -FY = -1.0$, the LMI matrix $\mathbf{M}(Y, Z, \gamma)$ is
$$\mathbf{M}(Y, Z, \gamma) = \begin{bmatrix}2Y + 2Z & Y & Z & 1 \\ Y & -1 & 0 & 0 \\ Z & 0 & -1 & 0 \\ 1 & 0 & 0 & -\gamma^2\end{bmatrix}.$$
Evaluating the four leading principal minors of $-\mathbf{M}$ (which must all be $> 0$ for $\mathbf{M} \prec \mathbf{0}$, or $\ge 0$ at the boundary):
- At $\gamma = 2.0$ (exact boundary): minors $= (1.354249,\; 1.250000,\; 0.250000,\; 0.000000)$ — exact negative semi-definiteness!
- At $\gamma = 2.1$ (strictly feasible): minors $= (1.354249,\; 1.250000,\; 0.250000,\; 0.102500) > 0$ — strictly negative definite!

**(d) $\mathcal{H}_\infty$ output feedback at $\gamma = 5$ (and DGKF threshold):** By symmetry of this plant, $Y_\infty = X$. The coupling test $\rho(XY_\infty) = X^2 < \gamma^2$ requires $X < \gamma$. Setting $X = \gamma$ in $\frac{\gamma^2 - 1}{\gamma^2}X^2 - 2X - 1 = 0$ gives $\gamma^2 - 2\gamma - 2 = 0 \implies \gamma_{\mathrm{OF}}^* = 1 + \sqrt{3} = \mathbf{2.732051}$ (note how $\gamma = 2$ is feasible for state feedback but infeasible for output feedback, where $c_2^2 - \gamma^{-2}F^2 = -1.398112 < 0$!). At $\gamma = 5$:
- $X = 2.500000$, $F = 2.500000$, $\hat{a} = a + \frac{1}{25}X = 1.100000$, $c_2^2 - \gamma^{-2}F^2 = 0.750000 > 0$;
- Dual Riccati: $2.2Y + 1 - 0.75Y^2 = 0 \implies Y = \frac{10}{3} = 3.333333 = H$, matching the DGKF identity $Y_\infty(1 - \gamma^{-2}XY_\infty)^{-1} = \frac{2.5}{1 - 6.25/25} = \frac{10}{3}$ identically!

---

## `20.4` Dense & Sparse Constrained MPC, Invariant Admissible Sets & Discrete Lyapunov Stability

### 1. The Receding Horizon Principle

**Model Predictive Control (MPC)** (also called Receding Horizon Control, RHC) handles hard physical, safety, and actuator-saturation constraints systematically by solving a finite-horizon optimal control problem online at each discrete step $k$:
1. Measure (or estimate via an observer) the current state $\mathbf{x}(k)$.
2. Solve a constrained finite-horizon optimization over future inputs $(\mathbf{u}_0, \dots, \mathbf{u}_{N-1})$ using the internal model $\mathbf{x}_{i+1} = \mathbf{A}\mathbf{x}_i + \mathbf{B}\mathbf{u}_i$.
3. Apply **only the first input** $\mathbf{u}(k) = \mathbf{u}_0^*$, discard the rest, and repeat at step $k + 1$ with the horizon shifted forward by one step.

Because each new measurement updates the optimization, MPC is a closed-loop feedback law — though *without* suitable terminal costs and constraints, finite-horizon truncation offers no automatic guarantee of stability or recursive feasibility.

### 2. Unconstrained Dense Stacked QP & Terminal DARE Stability

Consider the finite-horizon quadratic cost from current state $\mathbf{x}_0 = \mathbf{x}(k)$ *(fixing `4F3/detailed.tex` L888, which wrote $h-1$ instead of $N-1$)*:
$$V(\mathbf{x}_0, \mathbf{u}_0, \dots, \mathbf{u}_{N-1}) = \sum_{i=0}^{N-1} \bigl(\mathbf{x}_i^\top\mathbf{Q}\mathbf{x}_i + \mathbf{u}_i^\top\mathbf{R}\mathbf{u}_i\bigr) + \mathbf{x}_N^\top\mathbf{P}\mathbf{x}_N,$$
with $\mathbf{Q} \succeq \mathbf{0}$, $\mathbf{R} \succ \mathbf{0}$, $\mathbf{P} \succeq \mathbf{0}$. Unrolling $\mathbf{x}_i = \mathbf{A}^i\mathbf{x}_0 + \sum_{j=0}^{i-1}\mathbf{A}^{i-1-j}\mathbf{B}\mathbf{u}_j$ and stacking $\bar{\mathbf{x}} = [\mathbf{x}_1^\top, \dots, \mathbf{x}_N^\top]^\top \in \mathbb{R}^{Nn}$ and $\bar{\mathbf{u}} = [\mathbf{u}_0^\top, \dots, \mathbf{u}_{N-1}^\top]^\top \in \mathbb{R}^{Nm}$ gives the **prediction equation**:
$$\underbrace{\begin{bmatrix}\mathbf{x}_1 \\ \mathbf{x}_2 \\ \vdots \\ \mathbf{x}_N\end{bmatrix}}_{\bar{\mathbf{x}}} = \underbrace{\begin{bmatrix}\mathbf{A} \\ \mathbf{A}^2 \\ \vdots \\ \mathbf{A}^N\end{bmatrix}}_{\boldsymbol{\Phi}}\mathbf{x}_0 + \underbrace{\begin{bmatrix}\mathbf{B} & \mathbf{0} & \cdots & \mathbf{0} \\ \mathbf{A}\mathbf{B} & \mathbf{B} & \cdots & \mathbf{0} \\ \vdots & \vdots & \ddots & \vdots \\ \mathbf{A}^{N-1}\mathbf{B} & \mathbf{A}^{N-2}\mathbf{B} & \cdots & \mathbf{B}\end{bmatrix}}_{\boldsymbol{\Gamma}}\underbrace{\begin{bmatrix}\mathbf{u}_0 \\ \mathbf{u}_1 \\ \vdots \\ \mathbf{u}_{N-1}\end{bmatrix}}_{\bar{\mathbf{u}}} \iff \bar{\mathbf{x}} = \boldsymbol{\Phi}\mathbf{x}_0 + \boldsymbol{\Gamma}\bar{\mathbf{u}}.$$
With block-diagonal weights $\boldsymbol{\Omega} = \operatorname{blkdiag}(\mathbf{Q}, \dots, \mathbf{Q}, \mathbf{P}) \succeq \mathbf{0}$ and $\boldsymbol{\Psi} = \operatorname{blkdiag}(\mathbf{R}, \dots, \mathbf{R}) \succ \mathbf{0}$, substituting $\bar{\mathbf{x}}$ into $V = \mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0 + \bar{\mathbf{x}}^\top\boldsymbol{\Omega}\bar{\mathbf{x}} + \bar{\mathbf{u}}^\top\boldsymbol{\Psi}\bar{\mathbf{u}}$ produces the **dense quadratic objective**:
$$V(\mathbf{x}_0, \bar{\mathbf{u}}) = \frac{1}{2}\bar{\mathbf{u}}^\top \underbrace{2\bigl(\boldsymbol{\Psi} + \boldsymbol{\Gamma}^\top\boldsymbol{\Omega}\boldsymbol{\Gamma}\bigr)}_{\mathbf{G}\,\succ\,\mathbf{0}} \bar{\mathbf{u}} + \bar{\mathbf{u}}^\top \underbrace{2\boldsymbol{\Gamma}^\top\boldsymbol{\Omega}\boldsymbol{\Phi}}_{\mathbf{F}} \mathbf{x}_0 + \mathbf{x}_0^\top\bigl(\mathbf{Q} + \boldsymbol{\Phi}^\top\boldsymbol{\Omega}\boldsymbol{\Phi}\bigr)\mathbf{x}_0$$
*(fixing `4F3` L942 $\phi \to \boldsymbol{\Phi}$ and L986 $X \to \mathbf{x}_0$)*. Because $\mathbf{G} \succ \mathbf{0}$, the unique unconstrained minimiser is $\bar{\mathbf{u}}^*(\mathbf{x}_0) = -\mathbf{G}^{-1}\mathbf{F}\mathbf{x}_0$, giving the linear time-invariant receding-horizon control law:
$$\mathbf{u}_0^* = \underbrace{-\begin{bmatrix}\mathbf{I}_m & \mathbf{0} & \cdots & \mathbf{0}\end{bmatrix}\mathbf{G}^{-1}\mathbf{F}}_{-\mathbf{K}_{\mathrm{RHC}}}\mathbf{x}_0.$$
*(Note: `4F3` L892 wrote $x_1$ and $X_{k+1}$ instead of $\mathbf{x}_0$ and $\mathbf{X}_1$ in the Riccati form: $\mathbf{u}_0^* = -(\mathbf{R} + \mathbf{B}^\top\mathbf{X}_1\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{X}_1\mathbf{A}\mathbf{x}_0$.)*

**Theorem 20.6 (Unconstrained MPC Stability via DARE Terminal Cost).** Assume $(\mathbf{A}, \mathbf{B})$ is stabilizable and $\mathbf{Q} = \mathbf{C}^\top\mathbf{C}$ with $(\mathbf{A}, \mathbf{C})$ detectable. If the terminal weight $\mathbf{P}$ is set to the unique stabilising PSD solution $\mathbf{X}$ of the DARE *(fixing `4F3` L960 $X_k \to \mathbf{X}$)*, then by backward induction $V^*(\mathbf{x}_0) = \mathbf{x}_0^\top\mathbf{X}\mathbf{x}_0$ for **every** horizon $N \ge 1$ *(fixing `4F3` L964 lower index $i=1 \to i=0$)*, and the RHC law equals the infinite-horizon LQR controller $\mathbf{u}_0^* = -(\mathbf{R} + \mathbf{B}^\top\mathbf{X}\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{A}\mathbf{x}_0$, which is guaranteed to be asymptotically stabilising.

### 3. Constrained MPC: Dense QP vs. Sparse Simultaneous QP

Now add polytopic linear inequality constraints on states and inputs (which capture actuator saturation, rate limits, and safety bounds):
$$\mathbf{M}_i \mathbf{x}_i + \mathbf{E}_i \mathbf{u}_i \le \mathbf{b}_i \quad (i = 0, \dots, N-1), \qquad \mathbf{M}_N \mathbf{x}_N \le \mathbf{b}_N.$$
Stacking these gives $\mathcal{D}\mathbf{x}_0 + \mathcal{M}\bar{\mathbf{x}} + \mathcal{E}\bar{\mathbf{u}} \le \mathbf{c}$, where
$$\mathcal{D} = \begin{bmatrix}\mathbf{M}_0 \\ \mathbf{0} \\ \vdots \\ \mathbf{0}\end{bmatrix}, \quad \mathcal{M} = \begin{bmatrix}\mathbf{0} & \cdots & \mathbf{0} \\ \mathbf{M}_1 & \cdots & \mathbf{0} \\ \vdots & \ddots & \vdots \\ \mathbf{0} & \cdots & \mathbf{M}_N\end{bmatrix}, \quad \mathcal{E} = \begin{bmatrix}\mathbf{E}_0 & \cdots & \mathbf{0} \\ \vdots & \ddots & \vdots \\ \mathbf{0} & \cdots & \mathbf{E}_{N-1} \\ \mathbf{0} & \cdots & \mathbf{0}\end{bmatrix}, \quad \mathbf{c} = \begin{bmatrix}\mathbf{b}_0 \\ \mathbf{b}_1 \\ \vdots \\ \mathbf{b}_N\end{bmatrix}.$$

- **Dense (Condensed) QP Formulation:** Eliminate $\bar{\mathbf{x}} = \boldsymbol{\Phi}\mathbf{x}_0 + \boldsymbol{\Gamma}\bar{\mathbf{u}}$ to obtain a strictly convex QP purely in $\bar{\mathbf{u}} \in \mathbb{R}^{Nm}$:
  $$\min_{\bar{\mathbf{u}} \in \mathbb{R}^{Nm}} \; \frac{1}{2}\bar{\mathbf{u}}^\top\mathbf{G}\bar{\mathbf{u}} + \bar{\mathbf{u}}^\top\mathbf{F}\mathbf{x}_0 \qquad \text{s.t.} \qquad \mathbf{J}\bar{\mathbf{u}} \le \mathbf{c} + \mathbf{W}\mathbf{x}_0,$$
  where explicitly *(answering `4F3` L1011 `\qx{Define J and W}`)*:
  $$\mathbf{J} \triangleq \mathcal{M}\boldsymbol{\Gamma} + \mathcal{E}, \qquad \mathbf{W} \triangleq -(\mathcal{D} + \mathcal{M}\boldsymbol{\Phi}).$$
  Because $\mathbf{G} \succ \mathbf{0}$ and the feasible set is a convex polyhedron, any feasible instance has a **unique global minimiser**. The resulting feedback law $\mathbf{u}_0^*(\mathbf{x}_0)$ is continuous and **piecewise affine (nonlinear)** across polyhedral critical regions determined by the active constraint set. Solving the dense QP scales as $\mathcal{O}(N^3 m^3)$ per interior-point iteration (favored when $N$ and $m$ are small).

- **Sparse (Simultaneous) QP Formulation:** Keep both states and inputs in $\boldsymbol{\theta} = [\mathbf{u}_0^\top, \mathbf{x}_1^\top, \mathbf{u}_1^\top, \mathbf{x}_2^\top, \dots, \mathbf{u}_{N-1}^\top, \mathbf{x}_N^\top]^\top \in \mathbb{R}^{N(n+m)}$ and retain the dynamics explicitly as banded equality constraints:
  $$\min_{\boldsymbol{\theta}} \; \boldsymbol{\theta}^\top\operatorname{blkdiag}(\mathbf{R}, \mathbf{Q}, \mathbf{R}, \mathbf{Q}, \dots, \mathbf{R}, \mathbf{P})\boldsymbol{\theta} + \mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0$$
  subject to
  $$\begin{bmatrix}\mathbf{B} & -\mathbf{I} & & & & \\ & \mathbf{A} & \mathbf{B} & -\mathbf{I} & & \\ & & \ddots & \ddots & \ddots & \\ & & & \mathbf{A} & \mathbf{B} & -\mathbf{I}\end{bmatrix}\boldsymbol{\theta} = \begin{bmatrix}-\mathbf{A}\mathbf{x}_0 \\ \mathbf{0} \\ \vdots \\ \mathbf{0}\end{bmatrix}, \qquad \begin{bmatrix}\mathbf{E}_0 & & & & & \\ & \mathbf{M}_1 & \mathbf{E}_1 & & & \\ & & & \ddots & & \\ & & & \mathbf{M}_{N-1} & \mathbf{E}_{N-1} & \\ & & & & & \mathbf{M}_N\end{bmatrix}\boldsymbol{\theta} \le \begin{bmatrix}\mathbf{b}_0 - \mathbf{M}_0\mathbf{x}_0 \\ \mathbf{b}_1 \\ \vdots \\ \mathbf{b}_{N-1} \\ \mathbf{b}_N\end{bmatrix}.$$
  *(Note: `4F3` L1055 dropped the subscripts on $b_i$ and omitted the stage-0 state cost $\mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0$.)* Exploiting the block-tridiagonal structure via Riccati factorization lets interior-point solvers run in **$\mathcal{O}(N(n + m)^3)$** — linear in the horizon $N$!

### 4. Positively Invariant & Constraint-Admissible Terminal Sets

To guarantee that constrained MPC stays **recursively feasible** (if feasible at $k=0$, it stays feasible for all $k \ge 0$) and **asymptotically stable**, we assume an unconstrained tail policy $\mathbf{u}_k = \mathbf{K}\mathbf{x}_k$ is applied from $k = N$ onward (typically the DARE gain $\mathbf{K} = -(\mathbf{R} + \mathbf{B}^\top\mathbf{P}\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{P}\mathbf{A}$, so $\mathbf{A}_K \triangleq \mathbf{A} + \mathbf{B}\mathbf{K}$ satisfies $\rho(\mathbf{A}_K) < 1$) and restrict the terminal state to a safe set $\mathbf{x}_N \in S = \{\mathbf{x} : \mathbf{M}_N\mathbf{x} \le \mathbf{b}_N\}$.

- **Positively Invariant Set:** $S \subset \mathbb{R}^n$ is positively invariant for $\mathbf{x}(k+1) = \mathbf{f}(\mathbf{x}(k))$ iff $\mathbf{x}(0) \in S \implies \mathbf{x}(k) \in S$ for all $k \ge 0$ (equivalently, $\mathbf{f}(S) \subseteq S$).
- **Constraint-Admissible Set:** Given feedback $\mathbf{u} = \kappa(\mathbf{x})$ and stage constraints $\mathcal{Z} = \{(\mathbf{x}, \mathbf{u}) : \mathbf{M}\mathbf{x} + \mathbf{E}\mathbf{u} \le \mathbf{b}\}$, $S$ is constraint admissible iff $(\mathbf{x}, \kappa(\mathbf{x})) \in \mathcal{Z}$ for all $\mathbf{x} \in S$.

**Maximal positively invariant constraint-admissible set ($O_\infty$ algorithm):** For linear feedback $\mathbf{u} = \mathbf{K}\mathbf{x}$ with closed-loop matrix $\mathbf{A}_K = \mathbf{A} + \mathbf{B}\mathbf{K}$, define $\mathbf{H}_0 \triangleq \mathbf{M} + \mathbf{E}\mathbf{K}$ and the nested sequence of polyhedra:
$$S_0 = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{H}_0 \mathbf{x} \le \mathbf{b}\}, \qquad S_r = \bigl\{\mathbf{x} \in \mathbb{R}^n : \mathbf{H}_0 \mathbf{A}_K^j \mathbf{x} \le \mathbf{b} \;\; \text{for all } j = 0, 1, \dots, r\bigr\}.$$
By construction $S_0 \supseteq S_1 \supseteq \cdots$. If $\rho(\mathbf{A}_K) < 1$, $(\mathbf{A}_K, \mathbf{H}_0)$ is observable, and $S_0$ is bounded and contains $\mathbf{0}$ in its interior, the sequence is **finitely determined**: there exists a finite $n^*$ such that $S_{n^*+1} = S_{n^*}$ (tested by checking whether $\max_{\mathbf{x} \in S_{n^*}} (\mathbf{H}_0\mathbf{A}_K^{n^*+1}\mathbf{x})_i \le b_i$ for every row $i$ via small LPs). Then $S = S_{n^*}$ is the **maximal** positively invariant constraint-admissible set, represented by **stacking all $j = 0, \dots, n^*$ blocks**:
$$\mathbf{M}_N = \begin{bmatrix}\mathbf{H}_0 \\ \mathbf{H}_0\mathbf{A}_K \\ \vdots \\ \mathbf{H}_0\mathbf{A}_K^{n^*}\end{bmatrix}, \qquad \mathbf{b}_N = \begin{bmatrix}\mathbf{b} \\ \mathbf{b} \\ \vdots \\ \mathbf{b}\end{bmatrix}.$$
*(**Important fix:** `4F3/detailed.tex` L1100 wrote $M_N = (M + EK)(A + BK)^n$ and $b_N = b$, followed by a literal `(?)` — that only enforces the constraint at the single future step $k = n$ and omits steps $0, \dots, n-1$!)*

### 5. Discrete-Time Lyapunov Stability & Complete Constrained MPC Proof

For an autonomous discrete-time system $\mathbf{x}(k+1) = \mathbf{f}(\mathbf{x}(k))$ with continuous $\mathbf{f}$ and equilibrium $\mathbf{f}(\mathbf{0}) = \mathbf{0}$:
- The origin is **stable** (in the sense of Lyapunov) if for every $\epsilon > 0$, there exists $\delta > 0$ such that $\|\mathbf{x}(0)\| < \delta \implies \|\mathbf{x}(k)\| < \epsilon$ for all $k \ge 0$.
- The origin is **asymptotically stable** on region $S$ if it is stable and $\|\mathbf{x}(k)\| \to 0$ as $k \to \infty$ for all $\mathbf{x}(0) \in S$. *(Note: `4F3` L1113 omitted the stability clause!)*
- A continuous function $V: S \to \mathbb{R}$ on a positively invariant set $S$ containing $\mathbf{0}$ in its interior is a **discrete-time Lyapunov function** if:
  1. $V(\mathbf{0}) = 0$;
  2. $V(\mathbf{x}) > 0$ for all $\mathbf{x} \in S \setminus \{\mathbf{0}\}$;
  3. $V(\mathbf{f}(\mathbf{x})) - V(\mathbf{x}) \le 0$ for all $\mathbf{x} \in S$ *(fixing `4F3` L1121/1124 typo $V(f(x) - V(x))$!)*.
  If strict inequality $V(\mathbf{f}(\mathbf{x})) - V(\mathbf{x}) < 0$ holds for all $\mathbf{x} \in S \setminus \{\mathbf{0}\}$, the origin is asymptotically stable with region of attraction $S$ (and globally asymptotically stable if $S = \mathbb{R}^n$ and $V$ is radially unbounded).

**Theorem 20.7 (Recursive Feasibility & Asymptotic Stability of Constrained MPC).** *(Complete proof resolving `4F3/detailed.tex` L1132 `\question{Apparently: ?!}`.)* Suppose $\mathbf{Q} \succ \mathbf{0}$ (or $(\mathbf{A}, \mathbf{Q}^{1/2})$ detectable), $\mathbf{R} \succ \mathbf{0}$, and the terminal set $S = \{\mathbf{x} : \mathbf{M}_N\mathbf{x} \le \mathbf{b}_N\}$ is positively invariant and constraint-admissible under a linear feedback $\mathbf{u} = \mathbf{K}\mathbf{x}$ whose terminal matrix $\mathbf{P} \succ \mathbf{0}$ satisfies the **discrete terminal Lyapunov inequality**:
$$(\mathbf{A} + \mathbf{B}\mathbf{K})^\top\mathbf{P}(\mathbf{A} + \mathbf{B}\mathbf{K}) - \mathbf{P} \preceq -\bigl(\mathbf{Q} + \mathbf{K}^\top\mathbf{R}\mathbf{K}\bigr).$$
(Note that the DARE solution $\mathbf{P} = \mathbf{X}$ with $\mathbf{K} = -(\mathbf{R} + \mathbf{B}^\top\mathbf{X}\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{X}\mathbf{A}$ satisfies this with **equality**!) Let $\mathcal{X}_N$ be the set of initial states $\mathbf{x}_0$ for which the $N$-step constrained MPC QP is feasible. Then:
1. **Recursive feasibility:** $\mathbf{x}_0 \in \mathcal{X}_N \implies \mathbf{x}_1 = \mathbf{A}\mathbf{x}_0 + \mathbf{B}\mathbf{u}_0^* \in \mathcal{X}_N$ for all subsequent steps.
2. **Asymptotic stability:** The optimal MPC value function $V_N^*(\mathbf{x})$ is a Lyapunov function on $\mathcal{X}_N$, guaranteeing $\mathbf{x}(k) \to \mathbf{0}$ as $k \to \infty$ for all $\mathbf{x}(0) \in \mathcal{X}_N$.

*Proof.* Let $(\mathbf{u}_0^*, \mathbf{u}_1^*, \dots, \mathbf{u}_{N-1}^*)$ be the optimal sequence at $\mathbf{x}_0$ with predicted trajectory $(\mathbf{x}_0, \mathbf{x}_1^*, \dots, \mathbf{x}_N^*)$, where $\mathbf{x}_N^* \in S$. Consider the **shifted candidate sequence** at the next state $\mathbf{x}_1 = \mathbf{x}_1^*$:
$$\tilde{\mathbf{u}} = \bigl(\mathbf{u}_1^*, \mathbf{u}_2^*, \dots, \mathbf{u}_{N-1}^*,\; \mathbf{K}\mathbf{x}_N^*\bigr).$$
1. *Feasibility:* Its first $N - 1$ state–input pairs $(\mathbf{x}_i^*, \mathbf{u}_i^*)$ ($i = 1, \dots, N-1$) are inherited unchanged from the feasible plan at $k = 0$. At step $N$, $\mathbf{x}_N^* \in S$ and $S$ is constraint-admissible under $\mathbf{K}$, so $(\mathbf{x}_N^*, \mathbf{K}\mathbf{x}_N^*) \in \mathcal{Z}$. By positive invariance of $S$, the new terminal state $\mathbf{x}_{N+1} = (\mathbf{A} + \mathbf{B}\mathbf{K})\mathbf{x}_N^* \in S$. Thus $\tilde{\mathbf{u}}$ is feasible at $\mathbf{x}_1$, proving $\mathbf{x}_1 \in \mathcal{X}_N$.
2. *Lyapunov decrease:* Since $V_N^*(\mathbf{x}_1)$ minimizes over all feasible sequences, it is bounded above by the cost of the candidate $\tilde{\mathbf{u}}$:
   $$\begin{aligned}
   V_N^*(\mathbf{x}_1) &\le \sum_{i=1}^{N-1} \bigl(\mathbf{x}_i^{*\top}\mathbf{Q}\mathbf{x}_i^* + \mathbf{u}_i^{*\top}\mathbf{R}\mathbf{u}_i^*\bigr) + \mathbf{x}_N^{*\top}\bigl(\mathbf{Q} + \mathbf{K}^\top\mathbf{R}\mathbf{K}\bigr)\mathbf{x}_N^* + \mathbf{x}_N^{*\top}(\mathbf{A} + \mathbf{B}\mathbf{K})^\top\mathbf{P}(\mathbf{A} + \mathbf{B}\mathbf{K})\mathbf{x}_N^* \\
   &= V_N^*(\mathbf{x}_0) - \bigl(\mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0 + \mathbf{u}_0^{*\top}\mathbf{R}\mathbf{u}_0^*\bigr) + \mathbf{x}_N^{*\top}\underbrace{\left[(\mathbf{A} + \mathbf{B}\mathbf{K})^\top\mathbf{P}(\mathbf{A} + \mathbf{B}\mathbf{K}) - \mathbf{P} + \mathbf{Q} + \mathbf{K}^\top\mathbf{R}\mathbf{K}\right]}_{\preceq\,\mathbf{0}}\mathbf{x}_N^* \\
   &\le V_N^*(\mathbf{x}_0) - \bigl(\mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0 + \mathbf{u}_0^{*\top}\mathbf{R}\mathbf{u}_0^*\bigr).
   \end{aligned}$$
   For $\mathbf{Q} \succ \mathbf{0}$, $V_N^*(\mathbf{x}_1) - V_N^*(\mathbf{x}_0) \le -\mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0 < 0$ for all $\mathbf{x}_0 \neq \mathbf{0}$, and $V_N^*(\mathbf{0}) = 0$, $V_N^*(\mathbf{x}) > 0$ ($\mathbf{x} \neq \mathbf{0}$). Hence $\mathbf{x}(k) \to \mathbf{0}$ for every $\mathbf{x}(0) \in \mathcal{X}_N$. $\square$

---

### Worked Example 20.5 — Dense Constrained MPC QP & Maximal Invariant Terminal Set

Consider the unstable scalar plant $x_{k+1} = 1.5 x_k + u_k$ with $Q = 1, R = 1$, horizon $N = 2$, input constraint $|u_k| \le 1$, and state constraint $|x_k| \le 2$.

1. **DARE terminal weight & gain:** $P = 1 + 2.25P - \frac{2.25P^2}{1+P} \implies P^2 - 2.25P - 1 = 0$, so
   $$P = 2.630199, \qquad K_\infty = \frac{1.5P}{1 + P} = 1.086800, \qquad a - bK_\infty = 0.413200 \in (-1, 1).$$
2. **Dense QP matrices ($N = 2$):**
   $$\boldsymbol{\Phi} = \begin{bmatrix}1.5 \\ 2.25\end{bmatrix}, \quad \boldsymbol{\Gamma} = \begin{bmatrix}1 & 0 \\ 1.5 & 1\end{bmatrix}, \quad \boldsymbol{\Omega} = \begin{bmatrix}1 & 0 \\ 0 & 2.630199\end{bmatrix}, \quad \boldsymbol{\Psi} = \mathbf{I}_2,$$
   giving
   $$\mathbf{G} = 2(\boldsymbol{\Psi} + \boldsymbol{\Gamma}^\top\boldsymbol{\Omega}\boldsymbol{\Gamma}) = \begin{bmatrix}15.835897 & 7.890598 \\ 7.890598 & 7.260399\end{bmatrix}, \qquad \mathbf{F} = 2\boldsymbol{\Gamma}^\top\boldsymbol{\Omega}\boldsymbol{\Phi} = \begin{bmatrix}20.753845 \\ 11.835897\end{bmatrix}.$$
   The unconstrained solution is $-\mathbf{G}^{-1}\mathbf{F} = [-1.086800,\; -0.449066]^\top$, so $K_{\mathrm{RHC}} = 1.086800 = K_\infty$ **identically** (confirming Theorem 20.6!).
3. **Maximal invariant constraint-admissible set $S$:** Under $u = -K_\infty x$,
   $$S_0 = \{x : |x| \le 2 \text{ and } |K_\infty x| \le 1\} = [-0.920133,\; 0.920133].$$
   Since $|a - bK_\infty| = 0.413200 < 1$, any $x \in S_0$ maps to $|x^+| \le 0.413200 \times 0.920133 = 0.380199 \le 0.920133$. Thus $S_1 = S_0$ terminates in **one step**: $S = [-0.920133, 0.920133]$.
4. **Constrained QP solution at $x_0 = 1.2$ (note $x_0 \notin S$!):**
   - *Unconstrained:* $\bar{\mathbf{u}}_{\mathrm{unc}}^* = [-1.304159,\; -0.538879]^\top$ — **violates** $|u_0| \le 1$.
   - *Constrained:* Clamping $u_0^* = -1.000000$ and optimizing $u_1$ analytically via $G_{21}u_0^* + G_{22}u_1^* + F_2 x_0 = 0$ yields
     $$u_1^* = -0.869440 \in [-1, 1], \qquad x_1 = 1.5(1.2) - 1 = 0.800000 \in [-2, 2], \qquad x_2 = 1.5(0.8) - 0.869440 = 0.330560 \in S!$$
   - *KKT optimality check:* $\nabla_{\bar{\mathbf{u}}} V = \mathbf{G}\bar{\mathbf{u}}^* + \mathbf{F}x_0 = [+2.208319,\; 0.000000]^\top$. The lower bound $-u_0 \le 1$ has strictly positive Lagrange multiplier $\mu = +2.208319 > 0$, confirming global optimality.
5. **Lyapunov decrease check:** At $x_0 = 1.2$, $V_2^*(x_0) = 4.123328$. At $x_1 = 0.8 \in S$, the unconstrained LQR sequence is feasible, giving $V_2^*(x_1) = P x_1^2 = 1.683328$. Hence
   $$V_2^*(x_1) - V_2^*(x_0) = -2.440000 = -(1.2^2 + (-1)^2) = -(Qx_0^2 + Ru_0^{*2}) < 0.$$
   (Exact equality holds because $x_2 \in S$ and the terminal weight is the DARE matrix $P$!)

---

## `20.Q` Worked Q&A, "Watch Out!" Pitfall Box & Optional Numerical Verification

> ### Watch Out! Common Control, Riccati & LMI Pitfalls
> 1. **LMI variable recovery order:** After solving the stabilising LMI with $\mathbf{Y} = \mathbf{X}^{-1}$ and $\mathbf{Z} = \mathbf{K}\mathbf{Y}$, the feedback gain is $\mathbf{K} = \mathbf{Z}\mathbf{Y}^{-1} = \mathbf{Z}\mathbf{X}$ — *never* $\mathbf{Z}\mathbf{Y}$! Multiplying by $\mathbf{Y}$ instead of $\mathbf{Y}^{-1}$ can even destabilize the plant.
> 2. **Lyapunov vs. CARE transpose:** For the observability Gramian in $\|\mathbf{G}\|_{\mathcal{H}_2} = \sqrt{\mathrm{tr}(\mathbf{B}^\top\mathbf{L}\mathbf{B})}$, the equation is $\mathbf{A}^\top\mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0}$ (not $\mathbf{A}\mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0}$). Remember: $\mathbf{C}^\top\mathbf{C}$ pairs with $\mathbf{A}^\top\mathbf{L} + \mathbf{L}\mathbf{A}$; $\mathbf{B}\mathbf{B}^\top$ pairs with $\mathbf{A}\mathbf{P} + \mathbf{P}\mathbf{A}^\top$.
> 3. **$\mathcal{H}_2$ factors of $\sqrt{2\pi}$ and square roots:** Standard $\|\mathbf{G}\|_{\mathcal{H}_2}$ divides the frequency integral by $2\pi$; Cambridge `4F3` omits it ($\|\mathbf{G}\|_{2,\mathrm{4F3}} = \sqrt{2\pi}\|\mathbf{G}\|_{\mathcal{H}_2}$). Also, the optimal output-feedback norm is $\sqrt{\mathrm{tr}(\mathbf{B}_1^\top\mathbf{X}\mathbf{B}_1) + \mathrm{tr}(\mathbf{F}\mathbf{Y}\mathbf{F}^\top)}$, *not* the sum of two separate square roots.
> 4. **$\mathcal{H}_\infty$ Riccati indefinite term:** Unlike LQR (where $-\mathbf{X}\mathbf{B}_2\mathbf{B}_2^\top\mathbf{X} \preceq \mathbf{0}$ always guarantees a stabilising $\mathbf{X} \succeq \mathbf{0}$ under stabilizability/detectability), the $\mathcal{H}_\infty$ quadratic term $\mathbf{X}(\gamma^{-2}\mathbf{B}_1\mathbf{B}_1^\top - \mathbf{B}_2\mathbf{B}_2^\top)\mathbf{X}$ is **indefinite**. Existence of a stabilising $\mathbf{X} \succeq \mathbf{0}$ fails below $\gamma^*$, and the output-feedback case additionally requires $\rho(\mathbf{X}\mathbf{Y}_\infty) < \gamma^2$.
> 5. **Reachable vs. uncontrollable subspace (`E-P0-12`):** Reachable states from $\mathbf{0}$ lie in the **column space** $\operatorname{Im}(\mathcal{C})$, while the **left-null space** $(\operatorname{Im}\mathcal{C})^\perp = \operatorname{Ker}(\mathcal{C}^\top)$ is the *uncontrollable* subspace.
> 6. **MPC invariant-set stacking:** To certify invariance of $S_n$ under $\mathbf{u} = \mathbf{K}\mathbf{x}$, $\mathbf{M}_N$ must stack **all** matrices $\mathbf{H}_0, \mathbf{H}_0\mathbf{A}_K, \dots, \mathbf{H}_0\mathbf{A}_K^{n^*}$ (with $\mathbf{b}_N$ repeating $\mathbf{b}$), not just the single matrix $\mathbf{H}_0\mathbf{A}_K^{n^*}$.

---

### Q1 *(Schur Complement Test)*
Use Lemma 20.2 to test whether $\mathbf{M} = \begin{bmatrix}4 & 2 \\ 2 & 2\end{bmatrix}$ is strictly positive definite.

**Worked Answer:** Here $Q = 4$, $S = 2$, $R = 2$. Since $R = 2 > 0$ and the Schur complement is $Q - S R^{-1} S^\top = 4 - 2(1/2)(2) = \mathbf{2.000000} > 0$, $\mathbf{M} \succ \mathbf{0}$ strictly.

### Q2 *(Routh–Hurwitz Stability Range)*
Find the range of real gain $k$ for which $s^3 + 3s^2 + 2s + k = 0$ is asymptotically stable.

**Worked Answer:** For $n = 3$ with $a_0 = 1, a_1 = 3, a_2 = 2, a_3 = k$: we require $a_i > 0 \implies k > 0$ and $a_1 a_2 > a_0 a_3 \implies 6 > k$. Hence stability holds iff **$\mathbf{0 < k < 6}$**. At the boundary $k = 6$, $s^3 + 3s^2 + 2s + 6 = (s + 3)(s^2 + 2)$, giving roots at $-3$ and $\pm j\sqrt{2} = \pm 1.414214j$.

### Q3 *(Root-Locus Centroid & Breakaway Point)*
For $G(s) = \frac{1}{s(s + 2)(s + 4)}$ ($k > 0$), find the asymptote angles, centroid, breakaway point, and breakaway gain.

**Worked Answer:** Poles are $0, -2, -4$ ($n = 3, m = 0$).
- Asymptote angles: $(2\ell + 1)\pi / 3 \in \{60^\circ, 180^\circ, 300^\circ\}$.
- Centroid: $\sigma_a = (0 - 2 - 4)/3 = \mathbf{-2}$.
- Breakaway: $G'(s) = 0 \iff \frac{d}{ds}(s^3 + 6s^2 + 8s) = 3s^2 + 12s + 8 = 0 \implies s = -2 \pm \frac{2}{\sqrt{3}}$. By Rule 3, only $(-2, 0)$ and $(-\infty, -4)$ lie on the real-axis locus, so the valid breakaway point is $s_{\mathrm{ba}} = -2 + \frac{2}{\sqrt{3}} = \mathbf{-0.845299}$, at gain $k_{\mathrm{ba}} = -(s_{\mathrm{ba}}^3 + 6s_{\mathrm{ba}}^2 + 8s_{\mathrm{ba}}) = \mathbf{3.079201}$.

### Q4 *(Cayley–Hamilton Matrix Exponential)*
Compute $e^{\mathbf{A}t}$ for $\mathbf{A} = \begin{bmatrix}0 & 1 \\ -2 & -3\end{bmatrix}$ using Cayley–Hamilton and evaluate at $t = 1$.

**Worked Answer:** The characteristic polynomial is $\lambda^2 + 3\lambda + 2 = (\lambda + 1)(\lambda + 2)$, giving eigenvalues $\lambda_1 = -1, \lambda_2 = -2$. Write $e^{\mathbf{A}t} = \beta_0(t)\mathbf{I}_2 + \beta_1(t)\mathbf{A}$:
$$e^{-t} = \beta_0 - \beta_1, \quad e^{-2t} = \beta_0 - 2\beta_1 \implies \beta_1(t) = e^{-t} - e^{-2t}, \quad \beta_0(t) = 2e^{-t} - e^{-2t}.$$
Hence $e^{\mathbf{A}t} = \begin{bmatrix}2e^{-t} - e^{-2t} & e^{-t} - e^{-2t} \\ -2e^{-t} + 2e^{-2t} & 2e^{-2t} - e^{-t}\end{bmatrix}$. At $t = 1$:
$$e^{\mathbf{A}} = \begin{bmatrix}0.600424 & 0.232544 \\ -0.465088 & -0.097209\end{bmatrix}.$$

### Q5 *(Zero-Order Hold Discretisation)*
Discretise $\dot{x} = -2x + 4u$ under ZOH with sampling period $T = 0.25\,\mathrm{s}$.

**Worked Answer:** $\Phi = e^{aT} = e^{-0.5} = \mathbf{0.606531}$, and since $a = -2 \neq 0$,
$$\Gamma = a^{-1}(e^{aT} - 1)b = \frac{e^{-0.5} - 1}{-2}(4) = 2(1 - e^{-0.5}) = \mathbf{0.786939}.$$

### Q6 *(Scalar CARE)*
Solve the infinite-horizon LQR problem for $\dot{x} = -x + u$ with cost $\int_0^\infty (3x^2 + u^2)\,dt$.

**Worked Answer:** Here $a = -1, b = 1, q = 3, r = 1$. The CARE is $-2X + 3 - X^2 = 0 \implies X^2 + 2X - 3 = (X + 3)(X - 1) = 0$. The unique non-negative solution is $X = \mathbf{1}$, giving $u^* = -Kx = \mathbf{-x}$ ($K = 1$) and closed-loop pole $a - bK = \mathbf{-2}$.

### Q7 *(Discrete 1-Step Riccati Update)*
For $x_{k+1} = 2x_k + u_k$, $q = 1, r = 1, X_1 = 3$, compute $X_0$, $K_0$, and the closed-loop factor $a - bK_0$.

**Worked Answer:**
$$M = r + b^2 X_1 = 1 + 3 = 4, \quad K_0 = \frac{b X_1 a}{M} = \frac{6}{4} = \mathbf{1.500000}, \quad X_0 = 1 + 4(3) - \frac{36}{4} = \mathbf{4.000000},$$
with closed-loop factor $a - bK_0 = 2 - 1.5 = \mathbf{0.500000}$.

### Q8 *(Second-Order $\mathcal{H}_2$ Norm via Lyapunov)*
Compute $\|\mathbf{G}\|_{\mathcal{H}_2}$ for $G(s) = \frac{4}{s^2 + 2s + 4}$.

**Worked Answer:** Realize in controllable canonical form: $\mathbf{A} = \begin{bmatrix}0 & 1 \\ -4 & -2\end{bmatrix}$, $\mathbf{B} = \begin{bmatrix}0 \\ 1\end{bmatrix}$, $\mathbf{C} = \begin{bmatrix}4 & 0\end{bmatrix}$. Solving $\mathbf{A}^\top\mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0}$ entrywise ($\mathbf{C}^\top\mathbf{C} = \begin{bmatrix}16 & 0 \\ 0 & 0\end{bmatrix}$):
- $(1,1)$: $-8\ell_{12} + 16 = 0 \implies \ell_{12} = 2$;
- $(2,2)$: $2\ell_{12} - 4\ell_{22} = 0 \implies \ell_{22} = 1$;
- $(1,2)$: $\ell_{11} - 4\ell_{22} - 2\ell_{12} = 0 \implies \ell_{11} = 8$.

Thus $\mathbf{L} = \begin{bmatrix}8 & 2 \\ 2 & 1\end{bmatrix}$, and $\|\mathbf{G}\|_{\mathcal{H}_2} = \sqrt{\mathbf{B}^\top\mathbf{L}\mathbf{B}} = \sqrt{\ell_{22}} = \mathbf{1.000000}$ (in `4F3` units: $\sqrt{2\pi} = \mathbf{2.506628}$).

### Q9 *(LMI Gain Recovery)*
An LMI solver returns $\mathbf{Y} = \begin{bmatrix}2 & 1 \\ 1 & 1\end{bmatrix} \succ \mathbf{0}$ and $\mathbf{Z} = [-3, -2]$. Recover $\mathbf{X}$ and $\mathbf{K}$, and contrast with the erroneous formula $\mathbf{Z}\mathbf{Y}$.

**Worked Answer:** Since $\det\mathbf{Y} = 1$, $\mathbf{X} = \mathbf{Y}^{-1} = \begin{bmatrix}1 & -1 \\ -1 & 2\end{bmatrix}$. Thus
$$\mathbf{K} = \mathbf{Z}\mathbf{Y}^{-1} = [-3, -2]\begin{bmatrix}1 & -1 \\ -1 & 2\end{bmatrix} = \mathbf{[-1.0,\; -1.0]}.$$
(The wrong product $\mathbf{Z}\mathbf{Y} = [-8.0, -5.0]$ is off by a factor of 5–8!)

### Q10 *(MPC Maximal Invariant Set Termination)*
For $x_{k+1} = 0.8x_k + u_k$ with $|x_k| \le 3$, $|u_k| \le 1$, and terminal feedback $u = -0.5x$ ($K = 0.5$), find the maximal positively invariant constraint-admissible set $S$.

**Worked Answer:** Here $A_K = 0.8 - 0.5 = 0.3$. The one-step admissible set is $S_0 = \{x : |x| \le 3 \text{ and } |0.5x| \le 1\} = [-2, 2]$. For every $x \in S_0$, $|A_K x| = 0.3|x| \le 0.6 \le 2$, so $A_K S_0 \subseteq S_0$. Hence $S_1 = S_0$, terminating immediately at $S = \mathbf{[-2,\; 2]}$.

---

### Optional Python Verification Snippet (`scipy.linalg`)

> **Runtime Note:** Chapter 20 has **no companion lab** (neither `3F2` nor `4F3` contains executable code). The snippet below provides an optional numerical cross-check for Worked Examples `20.1`, `20.3`, and `20.4`; it was syntax-verified via `ast.parse` and `py_compile`, with runtime tagged **`[RUNTIME UNVERIFIED — offline VM]`** (numerical outputs above were independently verified in pure Python 3 stdlib).

```python
# Optional Ch. 20 verification using numpy + scipy.linalg
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np
from scipy.linalg import (
    solve_continuous_are,
    solve_continuous_lyapunov,
    solve_discrete_are,
)

# 1) Worked Example 20.1(b): H2 norm duality
A2 = np.array([[-1.0, 0.5], [0.0, -3.0]])
B2 = np.array([[1.0, 0.0], [1.0, 2.0]])
C2 = np.array([[1.0, -1.0], [0.5, 1.0]])
L2 = solve_continuous_lyapunov(A2.T, -C2.T @ C2)
P2 = solve_continuous_lyapunov(A2, -B2 @ B2.T)
h2_obs = np.sqrt(np.trace(B2.T @ L2 @ B2))
h2_con = np.sqrt(np.trace(C2 @ P2 @ C2.T))
assert np.isclose(h2_obs, h2_con, atol=1e-12)

# 2) Worked Example 20.3(b): Double-integrator CARE
Adi = np.array([[0.0, 1.0], [0.0, 0.0]])
Bdi = np.array([[0.0], [1.0]])
Xdi = solve_continuous_are(Adi, Bdi, np.eye(2), np.array([[1.0]]))
Kdi = Bdi.T @ Xdi  # [[1.0, sqrt(3)]]
assert np.allclose(Xdi, np.array([[np.sqrt(3), 1.0], [1.0, np.sqrt(3)]]), atol=1e-12)

# 3) Worked Example 20.3(a): Scalar discrete DARE
ad, bd, qd, rd = np.array([[1.2]]), np.array([[1.0]]), np.array([[1.0]]), np.array([[1.0]])
Xd = solve_discrete_are(ad, bd, qd, rd)
Kd = np.linalg.solve(rd + bd.T @ Xd @ bd, bd.T @ Xd @ ad)
assert np.isclose(Xd[0, 0], 0.5 * (1.44 + np.sqrt(1.44**2 + 4.0)), atol=1e-12)
assert abs((ad - bd @ Kd)[0, 0]) < 1.0
```

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `Part-IIA-Notes/3F2-System and Control/` | **5 `.md` files:** `State-Space Models.md` (242 L), `Controllability and State Feedback.md` (148 L), `Observers.md` (88 L), `Root-Locus Analysis.md` (163 L), `Discrete-time Model.md` (17 L) | **10 PNGs** inside `assets/` (`observer-based-feedback.png`, `regulation-state-feedback.png`, `sample-data-control-systems.png`, `standard-feedback-loop.png`, `steady-state-error.png`, `cascade.png`, `feedback-combination.png`, `limit-cycle.png`, `parallel-combination.png`, `state-space-trajectory.png`) |
| `IIB-Notes/4F3-notes/` (+ `pdf/4F3.pdf`) | **1 primary `.tex` read** (`detailed.tex`, 1,315 L: Ch. 1–2 control + Appendices; Ch. 3 RL L1142–1257 deferred to Ch. 21 per `00_SYLLABUS.md`) + `main.tex` (1,050 L, verified as deduplicated summary) | **3 PDFs** (`4F3-notes/detailed.pdf`, `4F3-notes/main.pdf`, `pdf/4F3.pdf`), **3 PNGs** (`4F3-notes/figs/{lft,pol_iteration,red_horizon}.png`), 1 zero-byte macOS artifact (`4F3-notes/figs/Icon\r`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 20 |
|---|---|---|
| `E-P0-12` | `Part-IIA-Notes/3F2-System and Control/Controllability and State Feedback.md` L12 | Corrected reachable subspace from "left-null space of $P$" to **column space $\operatorname{Im}(\mathcal{C})$**; noted $(\operatorname{Im}\mathcal{C})^\perp = \operatorname{Ker}(\mathcal{C}^\top)$ is the uncontrollable subspace (`§20.1.3`, Watch Out! #5). Eliminated `3F2`'s $P/Q$ symbol overload using $\mathcal{C}, \mathcal{O}$ (`§20.0`). |
| `E-P0-15` | `IIB-Notes/4F3-notes/detailed.tex` L320, L322, L329, L452, L683, L689 | Fixed observability Lyapunov equation from $AL + LA + C^TC = 0$ to **$\mathbf{A}^\top\mathbf{L} + \mathbf{L}\mathbf{A} + \mathbf{C}^\top\mathbf{C} = \mathbf{0}$** (`§20.3.1`); fixed dual $\mathcal{H}_\infty$ Riccati term from `F^F` to **$\mathbf{F}^\top\mathbf{F}$** (`§20.3.4`); added the missing inline proof of **transpose duality** $\|\mathbf{G}\|_2 = \|\mathbf{G}^\top\|_2$ and $\|\mathbf{G}\|_\infty = \|\mathbf{G}^\top\|_\infty$ (Lemma 20.1, `§20.0.3`). |

### C. Additional Inline Mathematical & Notation Typos Corrected Directly from Source
- **`3F2/State-Space Models.md`:** L15 (`u_2` → $u_m$, missing dot on $\delta\dot{\mathbf{x}}$); L17/L20 (`x_=`/`x_x` typos); L26 (missing dot on LHS $\delta\dot{\mathbf{x}}$); L154 ("no repeated eigenvalues" → semi-simple imaginary-axis eigenvalues); L220 ($1 - G_2 G_1$ → $\mathbf{I} + \mathbf{G}_2\mathbf{G}_1$ for negative feedback).
- **`3F2/Controllability and State Feedback.md`:** L15 (integrand $u(t-\tau)$ vs $u(\tau)$); L135 (removed extraneous $\mathbf{B}^\top\mathbf{B}$ from $\mathbf{d}^\top\mathbf{d}$ energy weight); L142 ($-SC^\top$ → $+\frac{1}{\mu}\mathbf{S}\mathbf{C}^\top$); L149 ("LQE and LQG" → "LQE and LQR").
- **`3F2/Root-Locus Analysis.md`:** L63 (swapped $n(s) + kd(s)$ → $d(s) + kn(s)$).
- **`3F2/Discrete-time Model.md`:** L5 ($x[k+1] = A^k x_0$ → $\mathbf{x}[k] = \mathbf{A}_d^k \mathbf{x}_0$); L9 ("only if $A$ is real-valued" → nonsingular + spectral/Jordan condition).
- **`4F3/detailed.tex`:** L128/132/140 (DP lower index $i=1 \to k$ / $k+1$); L154 ($k=1 \to 0$); L230/242 ($x(T) \to \mathbf{x}(t_1)$, terminal condition $\mathbf{X}(t_1) = \mathbf{X}_{t_1}$); L259/268/279 (removed stray $R^{-1}$ when $R = I$); L270 ($A - BB^T \to \mathbf{A} - \mathbf{B}\mathbf{B}^\top\mathbf{X}$); L348–350 (reversed $[\bar{\mathbf{u}}; \bar{\mathbf{w}}] \to [\bar{\mathbf{w}}; \bar{\mathbf{u}}]$); L508 (`F` → $\mathbf{F}^\top$); L533 ($\sqrt{a} + \sqrt{b} \to \sqrt{a+b}$); L596 (duplicate $(A, C_2)$ → $(A, C_1)$); L604/614 (missing $-\mathbf{X}\mathbf{B}_2\mathbf{B}_2^\top\mathbf{X}$ & missing subscripts); L615 ("with $u=0$" → "with $w=0$"); L694/703 (missing transposes on $\mathbf{B}_2^\top, \mathbf{F}^\top$); L768/772 (weak $\le 0 \to$ strict $\prec \mathbf{0}$); L846 (`BKZ` → $\mathbf{B}\mathbf{Z}$); L888 ($h-1 \to N-1$); L892 ($x_1, X_{k+1} \to \mathbf{x}_0, \mathbf{X}_1$); L942/986 ($\phi \to \boldsymbol{\Phi}$, $X \to \mathbf{x}_0$); L960/964 ($X_k \to \mathbf{X}$, $i=1 \to 0$); L1011 (explicitly defined $\mathbf{J}, \mathbf{W}$); L1055 (restored subscripts $\mathbf{b}_i$ and $\mathbf{x}_0^\top\mathbf{Q}\mathbf{x}_0$); L1100 (stacked all $j=0,\dots,n^*$ rows into $\mathbf{M}_N, \mathbf{b}_N$); L1113/1121/1124 (added stability clause; fixed $V(f(x)-V(x)) \to V(f(x))-V(x)$); L1132 (supplied full shifted-sequence proof); L1284–1311 (fixed induction indices $X_k, X_h \to \mathbf{X}_{k+1}$).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy` nor `scipy` is installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples `20.1`–`20.5` and `Q1`–`Q10` was verified independently with pure Python 3.12 stdlib (`/tmp/m20_verify/verify_m20.py`, tolerance `< 1e-10` — all assertions passed). The optional `scipy.linalg` snippet in **§20.Q** was syntax-checked via `ast.parse` and `py_compile`; its third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
