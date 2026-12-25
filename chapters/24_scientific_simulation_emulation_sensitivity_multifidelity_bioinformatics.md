# Chapter 24 — Scientific Simulation, Emulation, Sensitivity Analysis, Multi-Fidelity GPs & Bioinformatics

> **Module:** `M24` (Part VI — Physical & Scientific ML) | **Difficulty:** Advanced → Research | **Estimated Reading Time:** 5.0 h | **Lab Time:** 4.0 h | **Companion Lab:** `L30` (*SEIR Emulation, Sobol Sensitivity & Multi-Fidelity `BoTorch` / `gymnasium`*)

### Prerequisites
- **Chapter 02 (`M02`):** probability spaces, expectations, conditional variance, Markov chains, and rejection sampling.
- **Chapter 10 (`M10`):** hidden Markov models (HMMs), Viterbi decoding, Forward–Backward message passing, and Baum–Welch EM.
- **Chapter 11 (`M11`):** Gaussian process priors, SE/Matérn kernels, Cholesky-based log marginal likelihood, triangular solves, jitter, and inducing-point sparse GPs (`GPyTorch`).
- **Chapter 18 (`M18`):** Transformers, scaled dot-product self-attention, and masked language modelling (BERT MLM objective).
- **Chapter 23 (`M23`):** Bayesian optimization (EI, UCB, simple regret), space-filling Latin Hypercube / Sobol designs, and active experimental design (Uncertainty Sampling, IVR).
- Everything additional — coupled ODEs, explicit RK4 and embedded **Dormand–Prince (`RK45`)** integration, Erlang-$k$ compartmental sojourn times, the Law of Total Variance and $L^2$ orthogonality proofs, **Hoeffding–Sobol ANOVA** decomposition ($S_i, S_{T_i}$), **Kennedy–O'Hagan** and **Perdikaris** multi-fidelity GPs, continuous multi-fidelity experimental design, **Deep GPs**, dynamics-emulated control, **Needleman–Wunsch / Smith–Waterman / Gotoh** dynamic programming, **Profile HMMs / HMMER Plan 7**, **SICE / PSICOV** graphical lasso contact prediction, and **AlphaFold2 Evoformer** — is developed self-contained in **§24.0–§24.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate multi-scale scientific simulators (cellular automata, Approximate Bayesian Computation, spherical Gaussian processes for the Cosmic Microwave Background, and Thomas House's 6-compartment SEIR ODE system), prove Erlang-$k$ sojourn-time statistics and mass conservation, and construct GP emulators over quantities of interest using Dormand–Prince (`RK45`) trajectories.
2. Prove the existence, uniqueness, and pairwise $L^2$ orthogonality of the **Hoeffding–Sobol (ANOVA) decomposition**, derive first-order ($S_i$) and total-effect ($S_{T_i}$) Sobol indices via the Law of Total Variance, compute exact closed-form indices for the Ishigami benchmark, and implement Saltelli Monte Carlo and GP-emulated sensitivity estimators.
3. Derive **Kennedy & O'Hagan (2000)** linear multi-fidelity block GPs (2-level and $T$-level), **Perdikaris et al. (2017)** nonlinear autoregressive GPs (NARGP), continuous-resolution multi-fidelity experimental design for ice-sheet PDEs, and **Deep GPs** (Damianou & Lawrence, 2013), and eliminate simulator bottlenecks via dynamics-emulated Bayesian optimization.
4. Apply scientific ML and classical statistical algorithms across flagship case studies — DELVE **TTI Explorer**, **ML Multiverse** Bayesian experimental design, **Secondmind** electric motor calibration, and computational **bioinformatics** (PAM250/BLOSUM62, Needleman–Wunsch, Gotoh, Smith–Waterman, BLAST/EVD, Profile HMMs / Plan 7, protein language models, SICE/PSICOV, and AlphaFold2 Evoformer).
5. Complete **Companion Lab `L30`** using modernized `torch`, `gpytorch`, `botorch`, `scipy.integrate`, `scipy.stats.qmc`, and `gymnasium` (`terminated, truncated`), passing all verification checks including the fresh emulator model-binding guard (`E-P0-20`).

---

## `24.0` Prerequisite Bridge: Coupled ODEs/RK45, Law of Total Variance & $L^2$ Orthogonality

### Unified Notation Bridge

`M24` synthesizes Cambridge `mlphysical` (L48: `03-01-simulation`, `03-02-emulation`, `06-01-sensitivity-analysis`, `06-02-multifidelity`, and guest case-study decks) with UCL `comp0082-bioinformatics` (11 official lecture PDFs). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.6, the table below resolves every cross-module symbol collision:

| Concept | Canonical Symbol (Ch. 24) | Source Variants Replaced | Scope / Disambiguation |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, x, t, \tau$; bold lowercase $\mathbf{x}, \boldsymbol{\theta}, \mathbf{y}$; bold uppercase $\mathbf{K}, \mathbf{S}, \boldsymbol{\Sigma}, \boldsymbol{\Theta}$ | Mixed bold/plain; `A^T` | Transpose $\top$; fixed uppercase $N, D, M, T, K, L$ for counts/dimensions |
| Expectation, variance, covariance | $\mathbb{E}[\cdot], \mathrm{Var}[\cdot], \mathrm{Cov}[\cdot]$ | `mlphysical`: $\langle\cdot\rangle_{p(\mathbf{x})}$, `var(...)` | Subscript density whenever ambiguous ($\mathbb{E}_{p(\mathbf{x})}[\cdot]$) |
| GP kernel & noisy Gram matrix | $k(\mathbf{x}, \mathbf{x}')$, $\mathbf{K}_y = \mathbf{K} + \sigma_n^2 \mathbf{I}$ | `mlphysical`: drops factor $2$ in RBF | $k_{\mathrm{SE}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\big(-\|\mathbf{x}-\mathbf{x}'\|_2^2 / (2\ell^2)\big)$ |
| GP lengthscale vs. CMB multipole degree | $\ell$ (GP lengthscale); $\ell_{\mathrm{sh}} \in \mathbb{N}_0$ (CMB spherical harmonic degree) | `03-01-simulation`: $\ell$ (`ells`) | Prevents clash between kernel lengthscale and harmonic degree |
| Noise variance vs. precision vs. SEIR rate | $\sigma_n^2$ (noise var), $\beta_{\mathrm{SEIR}}(t)$ (SEIR transmission rate) | `03-02-emulation`: $\beta$ | Reserves plain $\beta = \sigma_n^{-2}$ for noise precision (`02_NOTATION` §1.4) |
| SEIR recovery rate vs. RL discount | $\gamma_{\mathrm{rec}}$ (SEIR compartment exit rate) | `03-02-emulation`: $\gamma$ | Reserves plain $\gamma \in [0, 1)$ for RL discount factor |
| Sobol indices vs. SEIR $S(t)$ vs. covariance $\hat{\mathbf{S}}$ | $S_i, S_{T_i}$ (Sobol); $S(t)$ (susceptible fraction); $\hat{\mathbf{S}}$ (sample cov matrix) | `06-01`: $S_{Ti}$; `protein-struct`: $S$ | Distinct italic/bold/subscript forms prevent overload |
| General model params vs. precision matrix | $\boldsymbol{\theta}$ (parameters); $\boldsymbol{\Theta} = \boldsymbol{\Sigma}^{-1}$ (SICE precision matrix) | `protein-struct`: $\Theta$ | Bold uppercase reserved strictly for matrices |
| Continuous fidelity vs. ODE time | $\tau \in \mathbb{R}_{\ge 0}$ (grid/solver resolution, $\tau=0$ exact); $t$ (time) | `ice-sheet.pptx`: $\tau$, $T$ (budget) | Uses $C_{\mathrm{bud}}$ for computational budget to avoid clash with $T$ fidelities |
| Gap penalties & sequence alignment | $d$ (gap open), $e$ (gap extend), $s(a,b)$ (substitution score) | `lec7`: $g$ for extend on p. 23 vs $e$ on p. 19 | Standardizes affine penalty $-(d + (g-1)e)$ for gap length $g \ge 1$ |
| Information & log-odds units | Natural log $\ln$ (**nats**); $\log_2$ (**bits**) | Unspecified `log` in `lec7` / `SICE` | States base explicitly (BLOSUM: half-bits $2\log_2$; SICE: nats $\ln$) |
| Multi-fidelity discrepancy | $f_t(\mathbf{x}) = \rho_{t-1} f_{t-1}(\mathbf{x}) + \delta_t(\mathbf{x})$ | `06-02`: $f_t = f_t + \rho_{t-1} f_{t-1}$ | Fixes typo; $\delta_t(\mathbf{x})$ is an independent GP discrepancy |

---

### 1. Coupled ODE Initial-Value Problems, Explicit RK4 & Embedded Dormand–Prince (`RK45`)

A deterministic continuous-time dynamical simulator specifies a coupled first-order **ordinary differential equation (ODE) initial-value problem (IVP)**:
$$\frac{\mathrm{d}\mathbf{y}}{\mathrm{d}t} = \mathbf{f}\!\big(t, \mathbf{y}(t); \boldsymbol{\theta}\big), \qquad \mathbf{y}(t_0) = \mathbf{y}_0 \in \mathbb{R}^D.$$
Closed-form solutions rarely exist for nonlinear $\mathbf{f}$. Given step size $h = t_{k+1} - t_k$, the classical **4th-order Runge–Kutta (RK4)** method evaluates four slope stages per step:
$$\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(t_k, \mathbf{y}_k), \\
\mathbf{k}_2 &= \mathbf{f}\!\left(t_k + \tfrac{h}{2},\, \mathbf{y}_k + \tfrac{h}{2}\mathbf{k}_1\right), \\
\mathbf{k}_3 &= \mathbf{f}\!\left(t_k + \tfrac{h}{2},\, \mathbf{y}_k + \tfrac{h}{2}\mathbf{k}_2\right), \\
\mathbf{k}_4 &= \mathbf{f}\!\left(t_k + h,\, \mathbf{y}_k + h\mathbf{k}_3\right), \\
\mathbf{y}_{k+1} &= \mathbf{y}_k + \frac{h}{6}\big(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\big).
\end{aligned}$$
By matching the Taylor series of $\mathbf{y}(t_k + h)$ through $h^4$, RK4 achieves local truncation error $\mathcal{O}(h^5)$ and global accumulated error $\mathcal{O}(h^4)$.

**Adaptive step-size control — Dormand–Prince RK5(4):** Fixed-step RK4 wastes evaluations in smooth regions and loses accuracy across sharp transients (e.g., an epidemic peak). Modern solvers use an **embedded Runge–Kutta pair** that reuses the same stage evaluations $\mathbf{k}_1, \dots, \mathbf{k}_7$ to produce both a 5th-order candidate solution $\mathbf{y}_{k+1}$ and a 4th-order estimate $\tilde{\mathbf{y}}_{k+1}$:
$$\mathbf{e}_{k+1} = \mathbf{y}_{k+1} - \tilde{\mathbf{y}}_{k+1}, \qquad \mathrm{tol}_j = \mathrm{atol} + \mathrm{rtol}\cdot\max(|y_{k,j}|, |y_{k+1,j}|).$$
The scaled error norm $\|\mathbf{e}_{k+1} / \mathbf{tol}\|_{\mathrm{RMS}} \le 1$ accepts the step (otherwise shrinks $h$ and retries). In **SciPy**, `scipy.integrate.solve_ivp(..., method='RK45')` implements the **Dormand–Prince 5(4) (DOPRI5)** method — it uses the First-Same-As-Last (FSAL) property (so 7 stages cost only 6 new evaluations per accepted step) and advances using the **5th-order** solution (local extrapolation). *(Note: `mlphysical/03-02-emulation.ipynb` Cell 43 loosely calls `'RK45'` "Runge–Kutta–Fehlberg"; RKF45 is Fehlberg's distinct Butcher tableau, whereas SciPy's `'RK45'` is Dormand–Prince.)*

---

### 2. Linear-Chain Trick & Erlang-$k$ Sojourn Times

Consider a single compartment $X$ exiting linearly at rate $\lambda_e > 0$: $\dot{X} = -\lambda_e X$. In the corresponding continuous-time Markov jump process, the waiting (sojourn) time $T$ in $X$ satisfies $P(T > t) = e^{-\lambda_e t}$, i.e., $T \sim \mathrm{Exp}(\lambda_e)$ with mean $1/\lambda_e$, variance $1/\lambda_e^2$, and **memoryless** hazard rate. This is unrealistic for disease latent/infectious periods, whose mode is strictly positive rather than zero.

Splitting $X$ into $k$ identical serial sub-compartments $X_1, \dots, X_k$, each with exit rate $r_k = k / \mu_T$ (so total mean sojourn time remains $\mu_T$):
$$\dot{X}_1 = -r_k X_1, \qquad \dot{X}_j = r_k(X_{j-1} - X_j) \quad (j=2,\dots,k),$$
yields a total sojourn time $T = \sum_{j=1}^k T_j$ where $T_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(r_k)$. Thus $T \sim \mathrm{Erlang}(k, r_k) \equiv \mathrm{Gamma}(\text{shape}=k, \text{rate}=r_k)$ with PDF, mean, and variance:
$$p_T(t) = \frac{r_k^k\, t^{k-1} e^{-r_k t}}{(k-1)!} \;\; (t \ge 0), \qquad \mathbb{E}[T] = \frac{k}{r_k} = \mu_T, \qquad \mathrm{Var}[T] = \frac{k}{r_k^2} = \frac{\mu_T^2}{k}.$$
Hence doubling compartments ($k=2$) **halves** the sojourn-time variance without changing the mean (and as $k \to \infty$, $\mathrm{Var}[T] \to 0$, recovering a deterministic delay $\mu_T$).

---

### 3. Law of Total Expectation & Law of Total Variance

Let $Y \in L^2$ ($\mathbb{E}[Y^2] < \infty$) and let $\mathbf{Z}$ be any random vector on the same probability space.

**Law of Total Expectation (Tower Property):**
$$\mathbb{E}[Y] = \mathbb{E}_{\mathbf{Z}}\!\big[\mathbb{E}[Y \mid \mathbf{Z}]\big].$$

**Law of Total Variance (Proof):** Write $Y - \mathbb{E}[Y] = \big(Y - \mathbb{E}[Y \mid \mathbf{Z}]\big) + \big(\mathbb{E}[Y \mid \mathbf{Z}] - \mathbb{E}[Y]\big)$. Squaring and taking expectation:
$$\mathrm{Var}[Y] = \mathbb{E}\!\Big[\big(Y - \mathbb{E}[Y \mid \mathbf{Z}]\big)^2\Big] + \mathbb{E}\!\Big[\big(\mathbb{E}[Y \mid \mathbf{Z}] - \mathbb{E}[Y]\big)^2\Big] + 2\,\mathbb{E}\!\Big[\big(Y - \mathbb{E}[Y \mid \mathbf{Z}]\big)\big(\mathbb{E}[Y \mid \mathbf{Z}] - \mathbb{E}[Y]\big)\Big].$$
Condition the cross-term on $\mathbf{Z}$ via the Tower Property. Because $\mathbb{E}[Y \mid \mathbf{Z}] - \mathbb{E}[Y]$ is $\mathbf{Z}$-measurable, it pulls outside $\mathbb{E}[\cdot \mid \mathbf{Z}]$:
$$\mathbb{E}\!\Big[\big(\mathbb{E}[Y \mid \mathbf{Z}] - \mathbb{E}[Y]\big)\,\underbrace{\mathbb{E}\!\big[Y - \mathbb{E}[Y \mid \mathbf{Z}] \mid \mathbf{Z}\big]}_{=\,0}\Big] = 0.$$
Applying the Tower Property to the first term gives the exact variance decomposition:
$$\boxed{\mathrm{Var}[Y] = \mathbb{E}_{\mathbf{Z}}\!\big[\mathrm{Var}(Y \mid \mathbf{Z})\big] + \mathrm{Var}_{\mathbf{Z}}\!\big(\mathbb{E}[Y \mid \mathbf{Z}]\big).}$$
In sensitivity analysis (§24.2), setting $\mathbf{Z} = x_i$ splits total variance into the *expected residual variance* if $x_i$ were fixed plus the *variance explained by $x_i$ alone*.

---

### 4. $L^2$ Inner Product, Orthogonal Projections & Product Measures

Let $\mathbf{x} = (x_1, \dots, x_D)^\top$ have **mutually independent** components with product probability density $p(\mathbf{x}) = \prod_{i=1}^D p_i(x_i)$ on $\mathcal{X} = \prod_{i=1}^D \mathcal{X}_i$. The Hilbert space $L^2(\mathcal{X}, p)$ carries inner product and norm:
$$\langle f, g \rangle_{L^2} = \int_{\mathcal{X}} f(\mathbf{x})\,g(\mathbf{x})\,p(\mathbf{x})\,\mathrm{d}\mathbf{x} = \mathbb{E}_{p(\mathbf{x})}\big[f(\mathbf{x})g(\mathbf{x})\big], \qquad \|f\|_{L^2}^2 = \langle f, f \rangle_{L^2} < \infty.$$
Two functions are **orthogonal** ($f \perp g$) iff $\langle f, g \rangle_{L^2} = 0$. Conditional expectation $P_u g(\mathbf{x}_u) := \mathbb{E}[g(\mathbf{x}) \mid \mathbf{x}_u]$ (for index subset $u \subseteq \{1,\dots,D\}$) is the unique **orthogonal projection** of $g$ onto the closed subspace of $L^2$ functions depending only on $\mathbf{x}_u$: for any square-integrable $h(\mathbf{x}_u)$,
$$\mathbb{E}\!\big[\big(g(\mathbf{x}) - \mathbb{E}[g(\mathbf{x}) \mid \mathbf{x}_u]\big)\,h(\mathbf{x}_u)\big] = 0.$$
When $g_u(\mathbf{x}_u)$ is centered so that $\int g_u(\mathbf{x}_u)\,p_k(x_k)\,\mathrm{d}x_k = 0$ for every $k \in u$, any two distinct subsets $u \neq v$ satisfy $g_u \perp g_v$ (proved in full in §24.2), yielding a Pythagorean variance sum.

---

### 5. Block-Matrix Gaussian Conditioning, Dynamic Programming & Graphical Lasso Bridge

- **Schur-complement Gaussian conditioning (recap from Ch. 09 / Ch. 11):** For $\begin{bmatrix}\mathbf{a}\\\mathbf{b}\end{bmatrix} \sim \mathcal{N}\!\left(\begin{bmatrix}\boldsymbol{\mu}_a\\\boldsymbol{\mu}_b\end{bmatrix}, \begin{bmatrix}\boldsymbol{\Sigma}_{aa} & \boldsymbol{\Sigma}_{ab}\\\boldsymbol{\Sigma}_{ba} & \boldsymbol{\Sigma}_{bb}\end{bmatrix}\right)$,
  $$\mathbf{a} \mid \mathbf{b} \sim \mathcal{N}\!\Big(\boldsymbol{\mu}_a + \boldsymbol{\Sigma}_{ab}\boldsymbol{\Sigma}_{bb}^{-1}(\mathbf{b}-\boldsymbol{\mu}_b),\; \boldsymbol{\Sigma}_{aa} - \boldsymbol{\Sigma}_{ab}\boldsymbol{\Sigma}_{bb}^{-1}\boldsymbol{\Sigma}_{ba}\Big).$$
  This identity underpins Kennedy–O'Hagan multi-fidelity GPs (§24.3) and Markov chain compositions in Deep GPs.
- **Dynamic programming (optimal substructure):** Whenever an optimal sequence/alignment score of prefix $(i, j)$ depends only on optimal scores of strictly smaller prefixes, bottom-up tabulation reduces exponential search ($\mathcal{O}(2^{n+m})$) to polynomial time ($\mathcal{O}(nm)$).
- **Gaussian graphical model precision sparsity:** If $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with precision matrix $\boldsymbol{\Theta} = \boldsymbol{\Sigma}^{-1} \succ 0$, the Gaussian log-likelihood (ignoring constants) over $N$ samples with empirical covariance $\hat{\mathbf{S}} = \frac{1}{N}\sum_{k=1}^N (\mathbf{x}_k - \bar{\mathbf{x}})(\mathbf{x}_k - \bar{\mathbf{x}})^\top$ is $\frac{N}{2}\big(\ln\det\boldsymbol{\Theta} - \mathrm{tr}(\hat{\mathbf{S}}\boldsymbol{\Theta})\big)$ (**nats**). Moreover, $\Theta_{ij} = 0 \iff x_i \perp\!\!\!\perp x_j \mid \mathbf{x}_{\setminus\{i,j\}}$ (zero partial correlation $\rho_{ij} = -\Theta_{ij}/\sqrt{\Theta_{ii}\Theta_{jj}}$). Adding an $\ell_1$ penalty yields the convex **Graphical Lasso** problem used in SICE/PSICOV protein contact prediction (§24.4.3).

---

### Worked Example `24.0` — Erlang-2 Sojourn, Single RK4 Step & Law of Total Variance

1. **Erlang-2 vs. Exponential latent period:** With mean latent period $\mu_T = 5.0\text{ d}$ and $k = 2$ compartments, $\sigma = 2/5.0 = 0.4\text{ d}^{-1}$. Thus:
   $$\mathbb{E}[T] = \frac{2}{0.4} = 5.0\text{ d}, \qquad \mathrm{Var}[T] = \frac{2}{0.4^2} = 12.5\text{ d}^2, \qquad \mathrm{Std}[T] = \sqrt{12.5} \approx 3.535534\text{ d}.$$
   By contrast, a single exponential compartment ($\mathrm{Exp}(0.2)$) has the same mean $5.0\text{ d}$ but double the variance ($25.0\text{ d}^2$, $\mathrm{Std} = 5.0\text{ d}$).

2. **One RK4 step on the 2-compartment decay ODE:** Solve $\dot{E}_1 = -0.4 E_1$, $\dot{E}_2 = 0.4 E_1 - 0.4 E_2$ from $\mathbf{y}(0) = (1, 0)^\top$ with $h = 1.0\text{ d}$:
   $$\begin{aligned}
   \mathbf{k}_1 &= (-0.4000,\, 0.4000)^\top, \\
   \mathbf{k}_2 &= \mathbf{f}(0.5, (0.8, 0.2)^\top) = (-0.3200,\, 0.2400)^\top, \\
   \mathbf{k}_3 &= \mathbf{f}(0.5, (0.84, 0.12)^\top) = (-0.3360,\, 0.2880)^\top, \\
   \mathbf{k}_4 &= \mathbf{f}(1.0, (0.664, 0.288)^\top) = (-0.2656,\, 0.1504)^\top, \\
   \mathbf{y}_1^{\mathrm{RK4}} &= \begin{bmatrix}1\\0\end{bmatrix} + \frac{1}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4) = \begin{bmatrix}0.67040000\\0.26773333\end{bmatrix}.
   \end{aligned}$$
   Compare with the exact analytical solution $E_1(1) = e^{-0.4} = 0.67032005$, $E_2(1) = 0.4 e^{-0.4} = 0.26812802$: absolute errors are only $7.995\times 10^{-5}$ and $3.947\times 10^{-4}$ from a single step of width $h = 1$.

3. **Law of Total Variance:** Let $Z \in \{0, 1\}$ with $P(Z=0) = 0.6$, $P(Z=1) = 0.4$; $Y\mid(Z=0) \sim \mathcal{N}(10, 4)$ and $Y\mid(Z=1) \sim \mathcal{N}(20, 9)$. Then:
   - $\mathbb{E}[Y] = 0.6(10) + 0.4(20) = \mathbf{14.0}$.
   - $\mathbb{E}[\mathrm{Var}(Y \mid Z)] = 0.6(4) + 0.4(9) = 2.4 + 3.6 = \mathbf{6.0}$.
   - $\mathrm{Var}(\mathbb{E}[Y \mid Z]) = 0.6(10-14)^2 + 0.4(20-14)^2 = 9.6 + 14.4 = \mathbf{24.0}$.
   - Total variance: $\mathrm{Var}[Y] = 6.0 + 24.0 = \mathbf{30.0}$ (matching direct second-moment check $0.6(104) + 0.4(409) - 196 = 226 - 196 = 30.0$).

---

## `24.1` Multi-Scale Simulation, ABC, Spherical GP (CMB $C_\ell$) & 6-Compartment SEIR ODE Emulation (`Dormand–Prince`)

### 24.1.1 Multi-Scale Simulation Taxonomy & Computational Irreducibility

Physical simulators span more than 40 orders of magnitude in lengthscale ($\sim 10^{-11}\text{ m}$ quantum chemistry to $\sim 10^{26}\text{ m}$ cosmology). Across `mlphysical` (`03-01-simulation`, `03-02-emulation`), simulators fall into three structural classes:
1. **Differential-equation (continuum) models:** Deterministic PDE/ODE systems expressing conservation and force laws — e.g., Navier–Stokes weather/climate forecasting (UK Met Office), **6-compartment SEIR ODEs** (epidemiology), **Stokes viscous flow** (ice sheets), and many-electron Schrödinger equations (accelerated by deep neural wavefunctions in **FermiNet**, Pfau et al., 2020).
2. **Discrete-event / rule-based simulations:** State updates at discrete ticks (cellular automata, Formula 1 lap-by-lap strategy) or irregular event times (Gillespie stochastic simulation for chemical kinetics).
3. **Software-system simulations:** Production codebases rerun counterfactually for "what-if" testing (e.g., ride-hailing microservices).

**1D Elementary Cellular Automata (Wolfram, 1983):** Each binary cell $c_i^{(t)} \in \{0, 1\}$ updates synchronously from its 3-cell neighborhood $(c_{i-1}^{(t)}, c_i^{(t)}, c_{i+1}^{(t)})$ (with periodic wrap-around). Because there are $2^3 = 8$ input patterns and $2$ output bits, there are $2^8 = 256$ possible rules, indexed by the 8-bit integer formed from outputs ordered `111` (MSB, bit 7) down to `000` (LSB, bit 0):
- **Rule 1 (`00000001`$_2$):** Outputs `1` solely for `000` and `0` otherwise (trivial uniform alternation).
- **Rule 30 (`00011110`$_2$):** Outputs `1` for `100`, `011`, `010`, `001`. From a single live seed, it exhibits chaotic, **computationally irreducible** evolution whose center column behaves pseudorandomly despite strictly deterministic local laws.

**2D Conway's Game of Life:** On a 2D rectangular grid, each cell checks its 8 Moore neighbors ($n_{\mathrm{nbr}} \in \{0,\dots,8\}$):
- **Underpopulation (loneliness):** A live cell with **fewer than two** live neighbors ($n_{\mathrm{nbr}} < 2$) dies. *(Erratum fixed from `03-01-simulation.ipynb` Cell 48, which mistakenly writes "two or fewer" / "less than three" in prose while its own Python code correctly executes `1 if neighbors in [2, 3] else 0`!)*
- **Survival:** A live cell with $n_{\mathrm{nbr}} \in \{2, 3\}$ stays alive.
- **Overpopulation:** A live cell with $n_{\mathrm{nbr}} \ge 4$ dies.
- **Birth:** A dead cell with exactly $n_{\mathrm{nbr}} = 3$ becomes alive.

Simple local rules produce emergent static patterns, oscillators (e.g., period-2 *blinker*), spaceships (*glider*, period 4, translation $(1,1)$; *loafer*, period 7, translation $(1,0)$), and *Gosper Glider Guns* — mirroring **geometric packing problems** (Erich Friedman, e.g., optimal side length $s = 3 + 1/\sqrt{2}$ for 10 unit squares, Stromquist 1984; $s \ge 4.675$ for 17 squares, Bidwell 1997) and **molecular dynamics** (V-ATPase rotary proton pump at $\sim 10^{-8}\text{ m}$, Roh et al., 2020): knowing the governing laws does not eliminate the compute required to discover emergent behavior.

**Mixing granularities & Intellectual Debt:** In `03-02-emulation.ipynb`, the F1 overtaking simulator illustrates *mis-specified granularity*: injecting ad-hoc driver-politics rules into a clean phenomenological lap-speed equation degrades calibration and breaks modularity. Similarly, wrapping complex software stacks with poorly understood surrogate models creates **intellectual debt** — requiring disciplined verification and uncertainty quantification at every abstraction boundary.

---

### 24.1.2 Approximate Bayesian Computation (ABC) & Likelihood-Free Inference

Suppose we possess a stochastic forward simulator $\mathbf{y} \sim p(\mathbf{y} \mid \boldsymbol{\theta})$ whose likelihood density $p(\mathbf{y} \mid \boldsymbol{\theta})$ is **intractable** (e.g., due to latent histories, stochastic discrete events, or black-box code), yet we can draw samples cheaply given $\boldsymbol{\theta}$. **ABC rejection sampling** approximates the posterior $p(\boldsymbol{\theta} \mid \mathbf{y}_{\mathrm{obs}})$ by:
1. Sampling $\boldsymbol{\theta}^{(s)} \sim p(\boldsymbol{\theta})$ from the prior.
2. Simulating $\mathbf{y}^{(s)} \sim p(\mathbf{y} \mid \boldsymbol{\theta}^{(s)})$.
3. Accepting $\boldsymbol{\theta}^{(s)}$ iff $\Delta\!\big(\mathbf{s}(\mathbf{y}^{(s)}),\, \mathbf{s}(\mathbf{y}_{\mathrm{obs}})\big) \le \varepsilon$, where $\mathbf{s}(\cdot)$ is a low-dimensional summary statistic, $\Delta$ is a distance metric, and $\varepsilon > 0$ is a tolerance.

The accepted draws follow the exact conditional density:
$$p_\varepsilon(\boldsymbol{\theta} \mid \mathbf{y}_{\mathrm{obs}}) \propto p(\boldsymbol{\theta}) \int \mathbb{I}\!\Big[\Delta\big(\mathbf{s}(\mathbf{y}), \mathbf{s}(\mathbf{y}_{\mathrm{obs}})\big) \le \varepsilon\Big]\,p(\mathbf{y} \mid \boldsymbol{\theta})\,\mathrm{d}\mathbf{y}.$$
If $\mathbf{s}(\cdot)$ is **sufficient** for $\boldsymbol{\theta}$, then as $\varepsilon \to 0^+$, $p_\varepsilon(\boldsymbol{\theta} \mid \mathbf{y}_{\mathrm{obs}}) \to p(\boldsymbol{\theta} \mid \mathbf{y}_{\mathrm{obs}})$ exactly. However, the acceptance rate shrinks exponentially with $\dim(\mathbf{s})$ (curse of dimensionality) and polynomially with $\varepsilon^{-1}$. When each simulator call takes seconds to hours, rejection-based ABC becomes intractable — directly motivating **GP statistical emulation**, where a tractable surrogate replaces the simulator (or computes the posterior analytically when the prior and likelihood are jointly Gaussian, as with GPs).

---

### 24.1.3 The Cosmic Microwave Background (CMB) as a Spherical Gaussian Process

At **recombination** ($\approx 380{,}000\text{–}400{,}000$ years after the Big Bang), the primordial hydrogen plasma cooled to **$T_{\mathrm{rec}} \approx 3{,}000\text{ K}$** (redshift $z \approx 1{,}100$, when the Universe was $\sim 10^3$ times smaller in linear scale than today), allowing protons and electrons to form neutral hydrogen so photons decoupled and streamed freely. *(Erratum fixed from `03-01-simulation.ipynb` Cell 100, which mistakenly prints $3\times 10^8\text{ K}$ and "$10^8$ times smaller" — off by five orders of magnitude!)* Today, redshifted to $T_0 \approx 2.725\text{ K}$, relative temperature anisotropies $\delta T(\hat{\mathbf{n}})/T_0 \sim 10^{-5}\text{–}10^{-6}$ over unit directions $\hat{\mathbf{n}} \in \mathbb{S}^2$ behave, to Planck-satellite precision, as a zero-mean **isotropic Gaussian process on the sphere**.

Expand the temperature fluctuation field in orthonormal **spherical harmonics** $Y_{\ell_{\mathrm{sh}} m}(\hat{\mathbf{n}})$ ($\ell_{\mathrm{sh}} \in \mathbb{N}_0$, $m \in \{-\ell_{\mathrm{sh}}, \dots, +\ell_{\mathrm{sh}}\}$):
$$\Delta T(\hat{\mathbf{n}}) = \sum_{\ell_{\mathrm{sh}}=0}^{\infty} \sum_{m=-\ell_{\mathrm{sh}}}^{\ell_{\mathrm{sh}}} a_{\ell_{\mathrm{sh}} m}\, Y_{\ell_{\mathrm{sh}} m}(\hat{\mathbf{n}}).$$
Under Gaussianity and statistical isotropy (rotational invariance on $\mathbb{S}^2$), the spectral coefficients are independent zero-mean complex Gaussians (with reality constraint $a_{\ell_{\mathrm{sh}}, -m} = (-1)^m a_{\ell_{\mathrm{sh}} m}^*$) satisfying:
$$\mathbb{E}\!\big[a_{\ell_{\mathrm{sh}} m}\, a_{\ell'_{\mathrm{sh}} m'}^*\big] = C_{\ell_{\mathrm{sh}}}\, \delta_{\ell_{\mathrm{sh}} \ell'_{\mathrm{sh}}}\, \delta_{m m'}.$$
Applying the **spherical harmonic addition theorem**, $\sum_{m=-\ell_{\mathrm{sh}}}^{\ell_{\mathrm{sh}}} Y_{\ell_{\mathrm{sh}} m}(\hat{\mathbf{n}}) Y_{\ell_{\mathrm{sh}} m}^*(\hat{\mathbf{n}}') = \frac{2\ell_{\mathrm{sh}}+1}{4\pi} P_{\ell_{\mathrm{sh}}}(\hat{\mathbf{n}} \cdot \hat{\mathbf{n}}')$ (where $P_{\ell_{\mathrm{sh}}}$ is the Legendre polynomial of degree $\ell_{\mathrm{sh}}$), gives the exact isotropic spherical GP covariance kernel:
$$k(\hat{\mathbf{n}}, \hat{\mathbf{n}}') = \mathbb{E}\!\big[\Delta T(\hat{\mathbf{n}})\,\Delta T(\hat{\mathbf{n}}')\big] = \sum_{\ell_{\mathrm{sh}}=2}^{\ell_{\max}} \frac{2\ell_{\mathrm{sh}} + 1}{4\pi}\, C_{\ell_{\mathrm{sh}}}\, P_{\ell_{\mathrm{sh}}}(\hat{\mathbf{n}} \cdot \hat{\mathbf{n}}').$$
The angular power spectrum $\{C_{\ell_{\mathrm{sh}}}\}$ is computed deterministically from the 6-parameter $\Lambda$CDM cosmological model (`H0=67.74`, `ombh2=0.0223`, `omch2=0.1188`, `mnu=0.06`, `omk=0`, `tau=0.066`, `ns=0.96`, `r=0`) using `camb`. Because `camb` returns the rescaled spectrum $D_{\ell_{\mathrm{sh}}} = \frac{\ell_{\mathrm{sh}}(\ell_{\mathrm{sh}}+1)}{2\pi} C_{\ell_{\mathrm{sh}}}$ (typically in $\mu\mathrm{K}^2$), recovering $C_{\ell_{\mathrm{sh}}}$ requires guarding against the **$\ell_{\mathrm{sh}} = 0$ monopole division by zero**:
$$C_{\ell_{\mathrm{sh}}} = \begin{cases} 0, & \ell_{\mathrm{sh}} \in \{0, 1\} \text{ (monopole/dipole)}, \\[4pt] \dfrac{2\pi\, D_{\ell_{\mathrm{sh}}}}{\ell_{\mathrm{sh}}(\ell_{\mathrm{sh}} + 1)}, & \ell_{\mathrm{sh}} \ge 2. \end{cases}$$
*(Code bug fixed from `03-01-simulation.ipynb` Cell 113, which divides by `ells` before zeroing `Cells[0:2]`!)* Setting HEALPix resolution `nside = 512` gives $12 \cdot \mathrm{nside}^2 = 3{,}145{,}728$ equal-area pixels on $\mathbb{S}^2$ with band-limit `lmax = 3 * nside = 1536`, sampled via `healpy.synfast`.

---

### 24.1.4 Thomas House's 6-Compartment SEIR ODE & GP Emulation

To model early COVID-19 non-pharmaceutical interventions (NPIs), Thomas House's compartmental model partitions a homogeneous population of size $N_{\mathrm{pop}}$ into six **fractional** compartments summing to $1$: susceptible $S(t)$, two exposed compartments $E_1(t), E_2(t)$ (non-infectious), two infectious compartments $I_1(t), I_2(t)$, and recovered/removed $R(t)$ (including mortality):
$$\begin{aligned}
\frac{\mathrm{d}S}{\mathrm{d}t} &= -\beta_{\mathrm{SEIR}}(t)\,S\,(I_1 + I_2), \\
\frac{\mathrm{d}E_1}{\mathrm{d}t} &= \beta_{\mathrm{SEIR}}(t)\,S\,(I_1 + I_2) - \sigma E_1, \\
\frac{\mathrm{d}E_2}{\mathrm{d}t} &= \sigma E_1 - \sigma E_2, \\
\frac{\mathrm{d}I_1}{\mathrm{d}t} &= \sigma E_2 - \gamma_{\mathrm{rec}} I_1, \\
\frac{\mathrm{d}I_2}{\mathrm{d}t} &= \gamma_{\mathrm{rec}} I_1 - \gamma_{\mathrm{rec}} I_2, \\
\frac{\mathrm{d}R}{\mathrm{d}t} &= \gamma_{\mathrm{rec}} I_2.
\end{aligned}$$

**Mass conservation (proof):** Summing all six right-hand sides telescopes pairwise to zero:
$$\frac{\mathrm{d}}{\mathrm{d}t}(S + E_1 + E_2 + I_1 + I_2 + R) = 0 \implies S(t) + E_1(t) + E_2(t) + I_1(t) + I_2(t) + R(t) = 1 \quad \forall t \ge 0.$$

**Continuous-rate calibration & basic reproduction number $R_0$:** Because both $E$ and $I$ use $k = 2$ serial sub-compartments (§24.0.2), given mean latent period $T_{\mathrm{lat}} = 5.0\text{ d}$ and mean infectious period $T_{\mathrm{inf}} = 7.0\text{ d}$, the continuous transition rates are:
$$\sigma = \frac{2}{T_{\mathrm{lat}}} = 0.4\text{ d}^{-1}, \qquad \gamma_{\mathrm{rec}} = \frac{2}{T_{\mathrm{inf}}} = \frac{2}{7}\text{ d}^{-1} \approx 0.2857\text{ d}^{-1}.$$
A single infectious individual spends mean time $\mathbb{E}[T_{\mathrm{inf}}] = 2/\gamma_{\mathrm{rec}} = T_{\mathrm{inf}}$ across $I_1 \cup I_2$, infecting susceptibles at rate $\beta_{\mathrm{SEIR}} S$ throughout. In a fully susceptible population ($S \approx 1$), the expected secondary cases per primary case is therefore:
$$R_0 = \beta_{\mathrm{SEIR}} \cdot \frac{2}{\gamma_{\mathrm{rec}}} = \beta_{\mathrm{SEIR}}\, T_{\mathrm{inf}} \implies \beta_0 = \frac{R_0}{T_{\mathrm{inf}}}, \qquad \beta_{\mathrm{int}} = \frac{R_t}{T_{\mathrm{inf}}}.$$
In `03-02-emulation.ipynb`, $N_{\mathrm{pop}} = 6.7\times 10^7$, $i_0 = 10^{-4}$ with initial state $\mathbf{y}(0) = (1 - 2i_0, 0, 0, i_0, i_0, 0)^\top$, $R_0 = 2.5$ ($\beta_0 = 2.5/7 \approx 0.357143\text{ d}^{-1}$), intervention $R_t = 0.75$ ($\beta_{\mathrm{int}} = 0.75/7 \approx 0.107143\text{ d}^{-1}$) applied on $t \in [t_0, t_0 + t_{\mathrm{end}}]$ with $t_{\mathrm{end}} = 21.0\text{ d}$ and horizon $t_{\mathrm{last}} = 365.0\text{ d}$.

**Analytic final epidemic size (unmitigated baseline):** Dividing $\mathrm{d}S/\mathrm{d}R = -\frac{\beta_0 S(I_1+I_2)}{\gamma_{\mathrm{rec}} I_2}$ and integrating over the full outbreak ($I_1, I_2, E_1, E_2 \to 0$ as $t \to \infty$) gives the exact invariant $S(\infty) = S(0)\exp\!\big(-R_0 (1 - S(\infty))\big)$ (for $R(0)=0, i_0 \to 0^+$), so the final cumulative infected fraction satisfies the transcendental equation:
$$R_\infty = 1 - e^{-R_0 R_\infty}.$$
(Because the Erlang-2 serial structure preserves mean infectious duration and homogeneous mixing, the final size depends only on $R_0$, not on $k$!)

**GP Emulation of ODE Quantities of Interest (QoIs):** Suppose we vary intervention parameters $\boldsymbol{\theta} = (t_0, t_{\mathrm{end}}, R_t)^\top$ and extract scalar QoIs such as peak infectious count $q_1(\boldsymbol{\theta}) = N_{\mathrm{pop}}\max_{t \in [0, t_{\mathrm{last}}]} (I_1(t) + I_2(t))$ or peak day $q_2(\boldsymbol{\theta}) = \arg\max_t (I_1(t) + I_2(t))$. Fitting a GP surrogate $q(\boldsymbol{\theta}) \sim \mathcal{GP}(m(\boldsymbol{\theta}), k(\boldsymbol{\theta}, \boldsymbol{\theta}'))$ on $N$ Dormand–Prince (`RK45`) evaluations replaces repeated ODE solves during uncertainty propagation, inverse calibration, or policy optimization.

---

### Worked Example `24.1` — SEIR Intervention Trajectories & CMB $D_{\ell_{\mathrm{sh}}} \to C_{\ell_{\mathrm{sh}}}$

Using pure-Python RK4 ($\Delta t = 0.1\text{ d}$, matching adaptive Dormand–Prince `'RK45'` with `rtol=1e-9, atol=1e-8`) on Thomas House's 6-compartment SEIR ODE with exact `03-02-emulation.ipynb` parameters ($N_{\mathrm{pop}} = 6.7\times 10^7$, $R_0 = 2.5$, $R_t = 0.75$, $t_{\mathrm{end}} = 21\text{ d}$, $T_{\mathrm{lat}} = 5\text{ d}$, $T_{\mathrm{inf}} = 7\text{ d}$, $i_0 = 10^{-4}$):

| Scenario | Intervention Window (days) | Peak Infectious Fraction | Peak Count ($\times 10^6$) | Peak Day | Final Recovered $R(365)$ | Final Count ($\times 10^6$) | $\max_t \|\sum y_j - 1\|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`t0=-100`) | none | `0.157930` | `10.581` | `85.6` | `0.892656` | `59.808` | `2.89e-15` |
| Start at day `40.0` | $[40.0, 61.0]$ | `0.148798` | `9.969` | `112.4` | `0.887496` | `59.462` | `1.89e-15` |
| Start at day `52.5` | $[52.5, 73.5]$ | `0.127518` | `8.544` | `114.7` | `0.874062` | `58.562` | `2.89e-15` |
| Start at day `65.0` | $[65.0, 86.0]$ | `0.076470` | `5.123` | `119.1` | `0.830183` | `55.622` | `1.78e-15` |

*Key physical insight:* A 21-day lockdown placed too early (`t0 = 40.0 d`) barely lowers the eventual peak (`9.969M` vs `10.581M`) because susceptibility remains near 100%, so the second wave rebounds strongly after release. Timing the *exact same* 21-day intervention near the unmitigated peak (`t0 = 65.0 d`) **halves** peak infectious load (`5.123M`) because higher accumulated immunity dampens post-lockdown rebound. Solving $R_\infty = 1 - e^{-2.5 R_\infty}$ by fixed-point iteration yields **`0.892645`**, matching the baseline numerical solution (`0.892656`) to $1.1\times 10^{-5}$.

**CMB power-spectrum conversion:**
- Quadrupole $\ell_{\mathrm{sh}} = 2$, $D_2 = 1000.0\,\mu\mathrm{K}^2$: $C_2 = \dfrac{2\pi \cdot 1000}{2 \cdot 3} = \mathbf{1047.197551\,\mu\mathrm{K}^2}$.
- First acoustic peak $\ell_{\mathrm{sh}} = 220$, $D_{220} = 5700.0\,\mu\mathrm{K}^2$: $C_{220} = \dfrac{2\pi \cdot 5700}{220 \cdot 221} = \mathbf{0.736614\,\mu\mathrm{K}^2}$.

---

## `24.2` Global Variance-Based Sensitivity Analysis: Hoeffding–Sobol ANOVA ($S_i, S_{T_i}$), Ishigami & TTI Explorer

### 24.2.1 Local vs. Global Sensitivity Analysis

Given a deterministic model $g: \mathcal{X} \subset \mathbb{R}^D \to \mathbb{R}$, **local sensitivity analysis** evaluates partial derivatives $\partial g / \partial x_i \big|_{\mathbf{x}_0}$ (the Jacobian) around a single nominal point $\mathbf{x}_0$. Local derivatives ignore input uncertainty ranges, nonlinearities across the domain, and parameter interactions.

**Global variance-based sensitivity analysis** equips the inputs with a joint distribution $p(\mathbf{x})$ — assumed to factorize as $p(\mathbf{x}) = \prod_{i=1}^D p_i(x_i)$ (mutually independent inputs) — and assumes $g \in L^2(\mathcal{X}, p)$. The goal is to apportion the total output variance $V := \mathrm{Var}_{p(\mathbf{x})}\big[g(\mathbf{x})\big]$ across individual inputs and their subsets.

---

### 24.2.2 Hoeffding–Sobol (ANOVA) Decomposition & Orthogonality Proof

**Theorem (Hoeffding–Sobol Decomposition, Sobol 1990/2001).** Let $g \in L^2(\mathcal{X}, p)$ with independent marginals $p(\mathbf{x}) = \prod_{i=1}^D p_i(x_i)$. There exists a **unique** expansion into $2^D$ terms indexed by subsets $u \subseteq \mathcal{I} := \{1,\dots,D\}$:
$$g(\mathbf{x}) = g_0 + \sum_{i=1}^D g_i(x_i) + \sum_{1 \le i < j \le D} g_{ij}(x_i, x_j) + \cdots + g_{1,\dots,D}(x_1,\dots,x_D) = \sum_{u \subseteq \mathcal{I}} g_u(\mathbf{x}_u),$$
satisfying the **zero-marginal-mean (centering) condition**:
$$\int_{\mathcal{X}_k} g_u(\mathbf{x}_u)\,p_k(x_k)\,\mathrm{d}x_k = 0 \qquad \forall\, u \neq \emptyset,\;\; \forall\, k \in u.$$

**Proof (Construction, Orthogonality, Variance Decomposition & Uniqueness):**
1. *Constructive recursion:* Define $g_\emptyset := g_0 = \mathbb{E}_{p(\mathbf{x})}[g(\mathbf{x})]$. For any non-empty $u \subseteq \mathcal{I}$, let $\mathbf{x}_{\sim u}$ denote all variables outside $u$, and define inductively:
   $$g_u(\mathbf{x}_u) := \mathbb{E}_{p(\mathbf{x}_{\sim u})}\!\big[g(\mathbf{x}) \mid \mathbf{x}_u\big] - \sum_{v \subsetneq u} g_v(\mathbf{x}_v).$$
   In particular:
   $$g_i(x_i) = \mathbb{E}_{p(\mathbf{x}_{\sim i})}[g(\mathbf{x}) \mid x_i] - g_0, \qquad g_{ij}(x_i, x_j) = \mathbb{E}_{p(\mathbf{x}_{\sim ij})}[g(\mathbf{x}) \mid x_i, x_j] - g_i(x_i) - g_j(x_j) - g_0.$$
   For $u = \mathcal{I}$, $\mathbb{E}[g \mid \mathbf{x}] = g(\mathbf{x})$, so $\sum_{u \subseteq \mathcal{I}} g_u(\mathbf{x}_u) = g(\mathbf{x})$ holds identically.
2. *Zero-marginal-mean condition (by induction on $|u|$):* For $|u|=1$, $\mathbb{E}_{p_i}[g_i(x_i)] = \mathbb{E}[g] - g_0 = 0$. Assuming the property holds for all proper subsets of $u$, pick any $k \in u$ and integrate $g_u$ over $x_k$:
   $$\int g_u(\mathbf{x}_u)\,p_k(x_k)\,\mathrm{d}x_k = \mathbb{E}\!\big[g \mid \mathbf{x}_{u\setminus\{k\}}\big] - \sum_{\substack{v \subsetneq u \\ k \notin v}} g_v(\mathbf{x}_v) - \sum_{\substack{v \subsetneq u \\ k \in v}} \underbrace{\int g_v(\mathbf{x}_v)\,p_k(x_k)\,\mathrm{d}x_k}_{=\,0}.$$
   The remaining subsets $\{v \subsetneq u : k \notin v\}$ are precisely *all* subsets of $u \setminus \{k\}$, whose sum equals $\mathbb{E}[g \mid \mathbf{x}_{u\setminus\{k\}}]$ by construction. Hence the difference is identically $0$.
3. *Pairwise $L^2$ orthogonality:* Take any two distinct subsets $u \neq v$. Without loss of generality there exists $k \in u \setminus v$. Since $g_v(\mathbf{x}_v)$ does not depend on $x_k$ and $p(\mathbf{x})$ factorizes:
   $$\langle g_u, g_v \rangle_{L^2} = \int g_v(\mathbf{x}_v)\,\left(\underbrace{\int g_u(\mathbf{x}_u)\,p_k(x_k)\,\mathrm{d}x_k}_{=\,0}\right) p(\mathbf{x}_{\sim k})\,\mathrm{d}\mathbf{x}_{\sim k} = 0.$$
4. *Variance decomposition:* Note that $\mathbb{E}[g_u(\mathbf{x}_u)] = 0$ for all $u \neq \emptyset$, so $V_u := \mathrm{Var}[g_u(\mathbf{x}_u)] = \mathbb{E}[g_u^2]$. Squaring $g(\mathbf{x}) - g_0 = \sum_{u \neq \emptyset} g_u(\mathbf{x}_u)$ and dropping all orthogonal cross-terms gives:
   $$V = \mathrm{Var}[g(\mathbf{x})] = \mathbb{E}\!\big[(g(\mathbf{x}) - g_0)^2\big] = \sum_{\emptyset \neq u \subseteq \mathcal{I}} V_u = \sum_{i=1}^D V_i + \sum_{1 \le i < j \le D} V_{ij} + \cdots + V_{1,\dots,D}.$$
5. *Uniqueness:* If $\sum_u g_u = \sum_u \tilde{g}_u$ both satisfy zero marginal means, set $h_u = g_u - \tilde{g}_u$; then $0 = \|\sum_u h_u\|_{L^2}^2 = \sum_u \|h_u\|_{L^2}^2$, forcing $h_u = 0$ $p$-a.e. for every $u$. $\blacksquare$

---

### 24.2.3 First-Order ($S_i$), Higher-Order ($S_u$) & Total-Effect ($S_{T_i}$) Sobol Indices

Dividing the ANOVA variance decomposition by total variance $V > 0$ defines the **Sobol indices**:
$$S_u := \frac{V_u}{V} = \frac{\mathrm{Var}\big(g_u(\mathbf{x}_u)\big)}{\mathrm{Var}\big(g(\mathbf{x})\big)}, \qquad \sum_{\emptyset \neq u \subseteq \mathcal{I}} S_u = 1.$$
By the Law of Total Variance (§24.0.3), the **first-order (main-effect) index** and **total-effect index** for input $x_i$ are:
$$\begin{aligned}
S_i &= \frac{V_i}{V} = \frac{\mathrm{Var}_{x_i}\!\big(\mathbb{E}_{\mathbf{x}_{\sim i}}[g(\mathbf{x}) \mid x_i]\big)}{\mathrm{Var}\big(g(\mathbf{x})\big)}, \\[6pt]
S_{T_i} &= \sum_{u \ni i} S_u = 1 - \frac{\mathrm{Var}_{\mathbf{x}_{\sim i}}\!\big(\mathbb{E}_{x_i}[g(\mathbf{x}) \mid \mathbf{x}_{\sim i}]\big)}{\mathrm{Var}\big(g(\mathbf{x})\big)} = \frac{\mathbb{E}_{\mathbf{x}_{\sim i}}\!\big[\mathrm{Var}_{x_i}(g(\mathbf{x}) \mid \mathbf{x}_{\sim i})\big]}{\mathrm{Var}\big(g(\mathbf{x})\big)}.
\end{aligned}$$
*(Erratum fixed from `06-01-sensitivity-analysis.ipynb` Cell 68: the inner conditional expectation in $S_{T_i}$ integrates over **$p(x_i)$**, NOT $p(\mathbf{x}_{\sim i})$, i.e., $\mathbb{E}_{x_i}[g(\mathbf{x}) \mid \mathbf{x}_{\sim i}]$, since $\mathbf{x}_{\sim i}$ is conditioned on and $x_i$ is marginalized out!)*

**Fundamental bounds (immediate from non-negativity of $S_u$ and $\sum_{u \neq \emptyset} S_u = 1$):**
- $0 \le S_i \le S_{T_i} \le 1$ for every $i$.
- $\sum_{i=1}^D S_i \le 1$ (with equality iff $g$ is purely additive — zero interaction terms).
- $\sum_{i=1}^D S_{T_i} \ge 1$ (every $k$-way interaction $S_u$ is counted $|u|$ times; equality iff purely additive).
- $S_{T_i} - S_i = \sum_{u \ni i,\, |u| \ge 2} S_u$ directly measures the fraction of variance involving $x_i$ through **interactions**.
- **Factor prioritization:** fix/measure variables with largest $S_i$ first. **Factor fixing:** variables with $S_{T_i} \approx 0$ can be frozen anywhere in their domain without changing output variance.

---

### 24.2.4 Exact Analytical Derivation: The Ishigami Function

Consider the classic 3D non-monotonic benchmark (Ishigami & Homma, 1989) with $x_1, x_2, x_3 \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(-\pi, \pi)$:
$$g(\mathbf{x}) = \sin(x_1) + a\sin^2(x_2) + b\,x_3^4 \sin(x_1).$$
Compute the elementary uniform moments on $[-\pi, \pi]$:
$$\mathbb{E}[\sin(x_1)] = 0, \quad \mathbb{E}[\sin^2(x_i)] = \frac{1}{2}, \quad \mathbb{E}[\sin^4(x_2)] = \frac{3}{8}, \quad \mathbb{E}[x_3^4] = \frac{\pi^4}{5}, \quad \mathbb{E}[x_3^8] = \frac{\pi^8}{9}.$$

Now apply the recursive Hoeffding–Sobol definition step-by-step (**including proper mean-centering**, fixing `06-01-sensitivity-analysis.ipynb` Cell 50 which omits $-a/2$ in $g_2$ and $-b(\pi^4/5)\sin(x_1)$ in $g_{13}$!):
- **Constant mean:** $g_0 = \mathbb{E}[g] = 0 + a\cdot\frac{1}{2} + 0 = \dfrac{a}{2}$.
- **Main effects:**
  $$\begin{aligned}
  g_1(x_1) &= \mathbb{E}_{x_2,x_3}[g \mid x_1] - g_0 = \sin(x_1) + \frac{a}{2} + b\frac{\pi^4}{5}\sin(x_1) - \frac{a}{2} = \left(1 + \frac{b\pi^4}{5}\right)\sin(x_1), \\
  g_2(x_2) &= \mathbb{E}_{x_1,x_3}[g \mid x_2] - g_0 = a\sin^2(x_2) - \frac{a}{2} = -\frac{a}{2}\cos(2x_2), \\
  g_3(x_3) &= \mathbb{E}_{x_1,x_2}[g \mid x_3] - g_0 = \frac{a}{2} - \frac{a}{2} = 0.
  \end{aligned}$$
- **Interaction terms:** $g_{12} = g_{23} = g_{123} = 0$, and:
  $$g_{13}(x_1, x_3) = \big(1 + bx_3^4\big)\sin(x_1) - \left(1 + \frac{b\pi^4}{5}\right)\sin(x_1) = b\!\left(x_3^4 - \frac{\pi^4}{5}\right)\sin(x_1).$$
  Check centering: $\mathbb{E}_{x_1}[g_{13}] = 0$ and $\mathbb{E}_{x_3}[g_{13}] = b(\frac{\pi^4}{5} - \frac{\pi^4}{5})\sin(x_1) = 0$. $\checkmark$
- **Partial and total variances:**
  $$\begin{aligned}
  V_1 &= \frac{1}{2}\left(1 + \frac{b\pi^4}{5}\right)^2, &
  V_2 &= a^2\!\left(\frac{3}{8} - \frac{1}{4}\right) = \frac{a^2}{8}, &
  V_3 &= 0, \\
  V_{13} &= \frac{b^2}{2}\!\left(\frac{\pi^8}{9} - \frac{\pi^8}{25}\right) = \frac{8\,b^2\pi^8}{225}, &
  V &= V_1 + V_2 + V_{13} = \frac{1}{2} + \frac{a^2}{8} + \frac{b\pi^4}{5} + \frac{b^2\pi^8}{18}.
  \end{aligned}$$
Notice the famous quirk of Ishigami: $S_3 = 0$ (zero main effect), yet $S_{T_3} = V_{13}/V > 0$ purely through the interaction $g_{13}(x_1, x_3)$!

---

### 24.2.5 Saltelli Monte Carlo Estimators, GP-Emulated SA & 4D Catapult

For black-box simulators lacking closed-form integrals, draw two independent $M_{\mathrm{MC}} \times D$ matrices $\mathbf{A}, \mathbf{B}$ from $p(\mathbf{x})$ (via QMC Sobol sequences). Form the hybrid matrix $\mathbf{A}_{\mathbf{B}}^{(i)}$ identical to $\mathbf{A}$ except column $i$ is replaced by column $i$ of $\mathbf{B}$ (and symmetrically $\mathbf{B}_{\mathbf{A}}^{(i)}$). Letting $\hat{V}$ denote the sample variance of $g(\mathbf{A})$, the **Saltelli (2010) / Jansen (1999)** estimators are:
$$\hat{S}_i = \frac{\frac{1}{M_{\mathrm{MC}}}\sum_{k=1}^{M_{\mathrm{MC}}} g(\mathbf{A}_k)\Big(g\big((\mathbf{B}_{\mathbf{A}}^{(i)})_k\big) - g(\mathbf{B}_k)\Big)}{\hat{V}}, \qquad \hat{S}_{T_i} = \frac{\frac{1}{2M_{\mathrm{MC}}}\sum_{k=1}^{M_{\mathrm{MC}}} \Big(g(\mathbf{A}_k) - g\big((\mathbf{A}_{\mathbf{B}}^{(i)})_k\big)\Big)^2}{\hat{V}}.$$
Evaluating these directly requires $M_{\mathrm{MC}}(D + 2)$ simulator calls (e.g., $10{,}000 \times 5 = 50{,}000$ runs for $D=3$). When the simulator is expensive, we follow **Marrel et al. (2009)**: fit a GP emulator on $N \ll M_{\mathrm{MC}}$ space-filling or IVR-acquired evaluations (e.g., $N=500$ in `06-01-sensitivity-analysis.ipynb` Cell 75 — *note: prose in Cells 73/79 erroneously says "100 samples" while code uses `500`!*), then run Saltelli MC on the cheap GP posterior mean $\mu_*(\mathbf{x})$ (or draw posterior sample paths to propagate epistemic uncertainty over $\hat{S}_i, \hat{S}_{T_i}$).

In the **4D Catapult** example (Durrande, `06-01-sensitivity-analysis.ipynb`), inputs $\mathbf{x} = (\text{rotation\_axis}, \text{arm\_stop}, \text{spring\_binding}_1, \text{spring\_binding}_2)^\top \in [0,1]^4$ map to throwing distance ($\text{range} \approx 150$, justifying RBF prior variance $150^2$ and small noise $10^{-5}$). Starting from 5 random points, **10 active IVR acquisitions** build a GP emulator accurate enough to estimate Sobol indices with only 15 physical firings.

---

### 24.2.6 Case Study: DELVE TTI Explorer (`06-01-tti-explorer.pdf` / `2020-11-12-tti-explorer.pptx`)

Convened by the Royal Society in March 2020 to feed into SAGE, the **DELVE Test, Trace, Isolate (TTI) Explorer** (`rs-delve/tti_explorer`, Paleyes & Elesedy) simulates real-world contact-tracing logistics building on Kucharski et al. (2020) and the **BBC Pandemic** contact survey (40,162 participants; household, work/school, and other contacts):
- **Design space:** 5 levels of governmental NPI stringency (`S5` strict lockdown down to `S1` no control) × 4 TTI policies (baseline no-TTI, trace on symptoms, trace on positive test, trace + test contacts), accounting for app vs. manual tracing, delays, quarantine, and compliance.
- **Policy findings:** TTI alone cannot suppress transmission without complementary NPIs; prompt self-isolation, fast test-and-trace turnaround, and public compliance dominate effectiveness; manual tracing compensates for low app uptake; testing contacts has modest impact on $R$ but substantially reduces person-days wasted in quarantine.
- **Sensitivity analysis & limitations:** TTI Explorer ran **axis variation** (one-at-a-time perturbation) and **grid variation** to test robustness (e.g., asymptomatic fraction) and pinpoint bottlenecks (compliance). Crucially, the authors explicitly noted two gaps that directly motivate this chapter's methods: (i) **parameter interactions** were omitted (requiring global Sobol $S_{ij}, S_{T_i}$ analysis!), and (ii) **inverse inference** (recovering compliance from observed $R$) requires emulation/ABC or constrained Bayesian optimization.

---

### Worked Example `24.2` — Exact vs. Saltelli MC Sobol Indices on Ishigami ($a = 5, b = 0.1$)

Using `06-01-sensitivity-analysis.ipynb`'s exact parameters $a = 5.0$, $b = 0.1$ ($\pi^4 \approx 97.409091$, $\pi^8 \approx 9488.531016$):
- **Mean:** $g_0 = 5.0/2 = \mathbf{2.500000}$.
- **Partial variances:**
  $$V_1 = \frac{1}{2}\left(1 + \frac{0.1\pi^4}{5}\right)^2 = \mathbf{4.345888}, \qquad V_2 = \frac{25}{8} = \mathbf{3.125000}, \qquad V_3 = \mathbf{0},$$
  $$V_{13} = \frac{8(0.01)\pi^8}{225} = \mathbf{3.373700}, \qquad V = V_1 + V_2 + V_{13} = \mathbf{10.844588}.$$
- **Exact vs. Saltelli MC ($M_{\mathrm{MC}} = 20{,}000$, pure Python seed `42`):**

| Input | Exact $S_i$ | Saltelli MC $\hat{S}_i$ | Exact $S_{T_i}$ | Saltelli MC $\hat{S}_{T_i}$ | Interaction $S_{T_i} - S_i$ |
|---|---:|---:|---:|---:|---:|
| $x_1$ | `0.400743` | `0.4031` | `0.711838` | `0.6969` | `0.311095` |
| $x_2$ | `0.288162` | `0.2848` | `0.288162` | `0.2829` | `0.000000` |
| $x_3$ | `0.000000` | `0.0150` | `0.311095` | `0.3111` | `0.311095` |

Sum checks: $\sum_{i=1}^3 S_i = 0.688905 < 1$, $\sum_{i=1}^3 S_i + S_{13} = 1.000000$, and $\sum_{i=1}^3 S_{T_i} = 1.311095 > 1$ (double-counting $S_{13} = 0.311095$). *(For reference, with the alternative literature setting $a=7, b=0.1$: $g_0=3.5$, $V_2=6.125$, $V=13.844588$, $S=(0.313905, 0.442411, 0)$, $S_T=(0.557589, 0.442411, 0.243684)$.)*

---

## `24.3` Multi-Fidelity GPs (Kennedy–O'Hagan Linear, Perdikaris Nonlinear, Ice-Sheet Continuous ED) & Deep GPs

In computational science and engineering, high-fidelity simulators (fine-mesh CFD, physical experiments) are accurate but expensive, while low-fidelity approximations (coarse meshes, simplified physics) are cheap but biased. Naively pooling both datasets biases the surrogate; **multi-fidelity GPs** learn the cross-fidelity correlation structure explicitly.

### 24.3.1 Kennedy & O'Hagan (2000) Linear Autoregressive Multi-Fidelity GP

For $T$ ordered fidelity levels $t = 1, \dots, T$ (lowest $t=1$, highest $t=T$), the **Kennedy–O'Hagan (KO)** autoregressive model writes:
$$f_1(\mathbf{x}) \sim \mathcal{GP}\big(0, k_1(\mathbf{x}, \mathbf{x}')\big), \qquad f_t(\mathbf{x}) = \rho_{t-1}\, f_{t-1}(\mathbf{x}) + \delta_t(\mathbf{x}) \quad (t = 2, \dots, T),$$
where $\rho_{t-1} \in \mathbb{R}$ is a constant scaling factor and each discrepancy $\delta_t \sim \mathcal{GP}(0, k_{\delta_t}(\mathbf{x}, \mathbf{x}'))$ is **independent** of $f_1, \dots, f_{t-1}$ and $\delta_{s}$ ($s \neq t$). *(Erratum fixed from `06-02-multifidelity.ipynb` Cell 30, which erroneously writes $f_t(x) = f_t(x) + \rho_{t-1} f_{t-1}(x)$ instead of $\delta_t(x)$!)*

**Markov conditional independence property:** Given $f_{t-1}(\mathbf{x})$, $f_t(\mathbf{x})$ is conditionally independent of all lower fidelities $\{f_s(\mathbf{x}') : s < t-1,\; \mathbf{x}' \neq \mathbf{x}\}$: $\mathrm{Cov}\big(f_t(\mathbf{x}), f_{t-1}(\mathbf{x}') \mid f_{t-1}(\mathbf{x})\big) = 0$ (assuming noiseless co-located observation at $\mathbf{x}$).

**Two-fidelity block covariance (derivation):** With $f_L = f_1$, $f_H = f_2 = \rho f_L + \delta$, and $f_L \perp\!\!\!\perp \delta$:
$$\begin{aligned}
\mathrm{Cov}(f_L(\mathbf{x}), f_L(\mathbf{x}')) &= k_L(\mathbf{x}, \mathbf{x}'), \\
\mathrm{Cov}(f_L(\mathbf{x}), f_H(\mathbf{x}')) &= \mathrm{Cov}(f_L(\mathbf{x}), \rho f_L(\mathbf{x}') + \delta(\mathbf{x}')) = \rho\,k_L(\mathbf{x}, \mathbf{x}'), \\
\mathrm{Cov}(f_H(\mathbf{x}), f_H(\mathbf{x}')) &= \mathrm{Cov}(\rho f_L(\mathbf{x}) + \delta(\mathbf{x}), \rho f_L(\mathbf{x}') + \delta(\mathbf{x}')) = \rho^2 k_L(\mathbf{x}, \mathbf{x}') + k_\delta(\mathbf{x}, \mathbf{x}').
\end{aligned}$$
Sorting training inputs as $\mathbf{X} = \begin{bmatrix}\mathbf{X}_L & 0\\ \mathbf{X}_H & 1\end{bmatrix}$ and outputs $\mathbf{y} = \begin{bmatrix}\mathbf{y}_L\\ \mathbf{y}_H\end{bmatrix} \in \mathbb{R}^{N_L + N_H}$, the joint Gaussian prior is:
$$\begin{bmatrix} f_L(\mathbf{X}_L) \\ f_H(\mathbf{X}_H) \end{bmatrix} \sim \mathcal{N}\!\left(\mathbf{0},\; \mathbf{K}_{\mathrm{KO}}\right), \qquad \mathbf{K}_{\mathrm{KO}} = \begin{bmatrix} \mathbf{K}_L(\mathbf{X}_L, \mathbf{X}_L) + \sigma_L^2\mathbf{I} & \rho\,\mathbf{K}_L(\mathbf{X}_L, \mathbf{X}_H) \\ \rho\,\mathbf{K}_L(\mathbf{X}_H, \mathbf{X}_L) & \rho^2\mathbf{K}_L(\mathbf{X}_H, \mathbf{X}_H) + \mathbf{K}_\delta(\mathbf{X}_H, \mathbf{X}_H) + \sigma_H^2\mathbf{I} \end{bmatrix}.$$
Notice this is a special case of the **Intrinsic Coregionalization Model (ICM)** / Linear Model of Coregionalization (LMC) (Álvarez et al., 2012):
$$\mathbf{K}_{\mathrm{KO}} = \underbrace{\begin{bmatrix} 1 & \rho \\ \rho & \rho^2 \end{bmatrix}}_{\mathbf{B}_1} \otimes k_L + \underbrace{\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}}_{\mathbf{B}_2} \otimes k_\delta.$$
By Schur-complement conditioning (§24.0.5), predicting the high-fidelity value at $\mathbf{x}_*$ uses the cross-covariance vector $\mathbf{k}_*^\top = \big[\rho\,\mathbf{k}_L(\mathbf{x}_*, \mathbf{X}_L)^\top,\;\; \rho^2\mathbf{k}_L(\mathbf{x}_*, \mathbf{X}_H)^\top + \mathbf{k}_\delta(\mathbf{x}_*, \mathbf{X}_H)^\top\big]$:
$$\mu_H(\mathbf{x}_*) = \mathbf{k}_*^\top \mathbf{K}_{\mathrm{KO}}^{-1}\mathbf{y}, \qquad \sigma_H^2(\mathbf{x}_*) = \rho^2 k_L(\mathbf{x}_*, \mathbf{x}_*) + k_\delta(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top \mathbf{K}_{\mathrm{KO}}^{-1}\mathbf{k}_*.$$
Hyperparameters $(\rho, \sigma_{f,L}^2, \ell_L, \sigma_{f,\delta}^2, \ell_\delta, \sigma_L^2, \sigma_H^2)$ are learned jointly by maximizing the Cholesky-factored log marginal likelihood (Ch. 11).

**Two-fidelity Forrester benchmark:**
$$f_H(x) = (6x - 2)^2 \sin(12x - 4), \qquad f_L(x) = 0.5\,f_H(x) + 10(x - 0.5) - 5, \qquad x \in [0, 1].$$
Rearranging gives $f_H(x) = 2 f_L(x) + (-20x + 20)$ — exact KO form with $\rho = 2.0$ and a smooth linear discrepancy $\delta(x) = -20x + 20$!

---

### 24.3.2 Perdikaris et al. (2017) Nonlinear Autoregressive GP (NARGP)

When the relationship between fidelities is **nonlinear** — e.g., the `06-02-multifidelity.ipynb` test pair
$$f_L(x) = \sin(8\pi x), \qquad f_H(x) = (x - \sqrt{2})\,f_L(x)^2, \qquad x \in [0, 1],$$
where $f_H$ oscillates at *twice* the frequency with a spatially varying sign/amplitude — a constant linear scalar $\rho$ fails catastrophically. **Perdikaris et al. (2017)** replace the linear scaling by a GP mapping over both $\mathbf{x}$ and the previous fidelity's output:
$$f_t(\mathbf{x}) = g_t\!\big(\mathbf{x},\, f_{t-1}(\mathbf{x})\big), \qquad g_t \sim \mathcal{GP}\!\big(0,\, k_t((\mathbf{x}, f_*), (\mathbf{x}', f_*'))\big),$$
using the structured **product-plus-additive kernel**:
$$k_t\big((\mathbf{x}, f_*), (\mathbf{x}', f_*')\big) = k_{\rho_t}(\mathbf{x}, \mathbf{x}'; \boldsymbol{\theta}_{\rho_t})\cdot k_{f_t}(f_*, f_*'; \boldsymbol{\theta}_{f_t}) + k_{\delta_t}(\mathbf{x}, \mathbf{x}'; \boldsymbol{\theta}_{\delta_t}).$$

**Linear KO as a special case (proof):** Fix $k_{\rho_t}(\mathbf{x}, \mathbf{x}') \equiv 1$ (constant) and choose the linear kernel $k_{f_t}(f_*, f_*') = \sigma_\rho^2 f_* f_*'$. Then $k_t = \sigma_\rho^2 f_* f_*' + k_{\delta_t}(\mathbf{x}, \mathbf{x}')$, which corresponds precisely to $f_t(\mathbf{x}) = \rho f_{t-1}(\mathbf{x}) + \delta_t(\mathbf{x})$ with prior $\rho \sim \mathcal{N}(0, \sigma_\rho^2)$!

**Sequential training & uncertainty propagation:** When training designs are **nested** ($\mathbf{X}_T \subseteq \mathbf{X}_{T-1} \subseteq \cdots \subseteq \mathbf{X}_1$), exact observations $y_{t-1}(\mathbf{X}_t)$ plug directly into the GP at level $t$, decoupling inference into $T$ independent standard GP fits. At an unobserved test point $\mathbf{x}_*$, $f_{t-1}(\mathbf{x}_*) \sim \mathcal{N}(\mu_{t-1}(\mathbf{x}_*), \sigma_{t-1}^2(\mathbf{x}_*))$ is uncertain, so the predictive density for $f_t(\mathbf{x}_*)$ is non-Gaussian and obtained by marginalizing:
$$p\big(f_t(\mathbf{x}_*) \mid \mathbf{x}_*, \mathcal{D}\big) = \int p\big(f_t(\mathbf{x}_*) \mid \mathbf{x}_*, f_{t-1}, \mathcal{D}_t\big)\, p\big(f_{t-1} \mid \mathbf{x}_*, \mathcal{D}_{1:t-1}\big)\,\mathrm{d}f_{t-1},$$
approximated in practice via Monte Carlo sampling (or moment matching).

---

### 24.3.3 Continuous Multi-Fidelity Experimental Design: Ice-Sheet PDEs (`2022-11-17_ice-sheet.pptx`)

Unlike discrete two-level benchmarks, numerical PDE solvers expose a **continuous fidelity knob** $\tau \in \mathbb{R}_{\ge 0}$ (spatial grid size in km or timestep size, with $\tau = 0$ representing the exact continuum limit). In Pierre Thodoroff's Cambridge/British Antarctic Survey deck (`2022-11-17_ice-sheet.pptx`, 28 OMML equations), the goal is to predict 100-year Antarctic/Greenland **sea-level contribution (SLC)** $y = f(\boldsymbol{\theta}, \tau)$ driven by Stokes viscous ice flow (gravity, basal drag, mass balance of snowfall minus melting; complete melt $\approx 60\text{ m}$ sea-level rise, deepest ice $\approx 15$ Eiffel Towers).

- **Augmented continuous-fidelity GP:** Model $f(\boldsymbol{\theta}, \tau) \sim \mathcal{GP}\big(0, k((\boldsymbol{\theta}, \tau), (\boldsymbol{\theta}', \tau'))\big)$ jointly with an RBF kernel over parameters $\boldsymbol{\theta}$ and resolution $\tau$. The resolution lengthscale $\ell_\tau$ governs cross-fidelity transfer: large $\ell_\tau$ means coarse, cheap meshes strongly inform the exact $\tau = 0$ solution.
- **Budget-constrained set optimization:** Given query cost $c(\tau)$ (rising steeply as $\tau \to 0$) and total compute budget $C_{\mathrm{bud}}$, select design set $\mathbf{X} = \{(\boldsymbol{\theta}_i, \tau_i)\}_{i=1}^n$ maximizing a utility set-function $F(\mathbf{X})$ (conditional **Integrated Variance Reduction** evaluated specifically at the highest resolution $\tau = 0$):
  $$\max_{\mathbf{X}} \; F(\mathbf{X}) \qquad \text{subject to} \quad \sum_{(\boldsymbol{\theta}_i, \tau_i) \in \mathbf{X}} c(\tau_i) \le C_{\mathrm{bud}}.$$
- **Greedy cost-weighted acquisition & submodularity:** Solving the combinatorial budgeted problem directly is NP-hard (and $\ell_\tau$ is initially unknown, creating identification regret). The greedy heuristic picks the next query maximizing marginal utility per unit compute cost:
  $$(\boldsymbol{\theta}_{i+1}, \tau_{i+1}) = \arg\max_{\boldsymbol{\theta}, \tau} \; \frac{U(\boldsymbol{\theta}, \tau)}{c(\tau)},$$
  where $U(\boldsymbol{\theta}, \tau) = F(\mathbf{X} \cup \{(\boldsymbol{\theta}, \tau)\}) - F(\mathbf{X})$. Because conditional variance reduction exhibits **submodularity** (diminishing returns), in the discrete budgeted-knapsack setting the greedy policy carries a classical worst-case $(1 - e^{-1}) \approx 63.2\%$ approximation guarantee (up to kernel-estimation error).

---

### 24.3.4 Deep Gaussian Processes (Damianou & Lawrence, 2013)

Composing stochastic processes forms a **Deep GP** (a nonlinear multi-fidelity hierarchy generalizes to arbitrary latent layers):
$$\mathbf{y} = \mathbf{f}_L\big(\cdots \mathbf{f}_2(\mathbf{f}_1(\mathbf{x})) \cdots\big) + \boldsymbol{\varepsilon}, \qquad \mathbf{f}_\ell \sim \mathcal{GP}(\mathbf{0}, k_\ell).$$
Probabilistically, this specifies a **Markov chain factorization**:
$$p(\mathbf{y} \mid \mathbf{x}) = \int p(\mathbf{y} \mid \mathbf{f}_L)\,\prod_{\ell=2}^{L} p(\mathbf{f}_\ell \mid \mathbf{f}_{\ell-1})\, p(\mathbf{f}_1 \mid \mathbf{x})\,\mathrm{d}\mathbf{f}_1 \cdots \mathrm{d}\mathbf{f}_L.$$
Because $\mathbf{f}_{\ell-1}$ enters nonlinearly inside the kernel of $\mathbf{f}_\ell$, the composition is **non-Gaussian** — enabling non-stationary, jump-like, or heteroscedastic marginal derivative distributions that single-layer stationary GPs cannot represent without manually engineering breakpoints (e.g., modeling historical Olympic marathon winning times with varying slope/noise regimes). Because exact marginalization is intractable, inference introduces inducing variables $\mathbf{u}_\ell = \mathbf{f}_\ell(\mathbf{Z}_\ell)$ at each layer and maximizes a variational ELBO via factorized variational posteriors $q(\mathbf{u}_\ell)$ (Ch. 11–12; modern implementation in `GPyTorch`'s `DeepGP` module replacing deprecated `PyDeepGP`/`deepgp`).

---

### 24.3.5 Dynamics-Emulated Control: Mountain Car (`E-P0-20` & `E-P1-02`)

In `MountainCarContinuous-v0` (state $\mathbf{s}_t = (p_t, v_t)^\top$, action $u_t \in [-1, 1]$), `06-02-multifidelity.ipynb` optimizes a 3-parameter linear controller $u_t = \mathrm{clip}(w_p p_t + w_v v_t + b, -1, 1)$ over 500-step episodes:
- **Direct reward BO:** 25 initial random controllers + 50 BO iterations = $75 \times 500 = \mathbf{37{,}500}$ dynamics simulator calls.
- **Dynamics-emulated BO:** Fit two independent `Matern-5/2` GPs on **single-step transitions** $(\Delta p_{t+1}, \Delta v_{t+1}) = (p_{t+1} - p_t, v_{t+1} - v_t)$ from just **500 random state-action calls** (with prior means $p_t, v_t$), then run the 75-episode controller BO entirely inside the cheap emulator — a **$75\times$ reduction** (`98.67%` savings) in simulator calls!
- **Upstream bug fixed (`E-P0-20`):** In `06-02-multifidelity.ipynb` **Cells 255 and 258**, the author initializes a fresh surrogate `model_dynamics_emulated_emukit` for the emulated BO loop, *but passes the stale direct-BO surrogate `model_emukit` into `ExpectedImprovement(model_emukit)`!* Companion Lab `L30` enforces an explicit object-identity assertion (`assert model_dyn_bo is not model_direct_bo`) and modernizes `gym` to `gymnasium` (`E-P1-02`: `reset() -> (obs, info)` and `step() -> (obs, reward, terminated, truncated, info)`). *(Note: `_lamd/multifidelity.md:145` also retains a 40-mark multi-fidelity Mountain Car assignment dropped from the compiled HTML/notebook — included as a bonus extension in `L30`.)*

---

### Worked Example `24.3` — Single-Fidelity vs. Kennedy–O'Hagan 2-Fidelity GP on Forrester

Evaluate the exact 2-fidelity Forrester functions on $N_L = 11$ low-fidelity points $\mathbf{x}_L = \{0.0, 0.1, \dots, 1.0\}$ and only $N_H = 4$ high-fidelity points $\mathbf{x}_H = \{0.0, 0.4, 0.8, 1.0\}$ (exact jitter $10^{-6}$). Compare a high-only SE GP ($\sigma_f^2 = 40, \ell = 0.25$) against the KO block GP ($\rho = 2.0$, $\sigma_{f,L}^2 = 30, \ell_L = 0.25$, $\sigma_{f,\delta}^2 = 100, \ell_\delta = 1.0$):

| Test Point $x_*$ | True $f_H(x_*)$ | Single-Fidelity $\mu_H$ | Single-Fidelity $\sigma_H$ | Multi-Fidelity KO $\mu_H$ | Multi-Fidelity KO $\sigma_H$ |
|---:|---:|---:|---:|---:|---:|
| `0.25` | `-0.210` | `4.472` | `2.267` | `-0.193` | `0.031` |
| `0.50` | `0.909` | `-5.323` | `1.562` | `0.894` | `0.015` |
| `0.65` | `-2.209` | `-11.118` | `1.784` | `-2.217` | `0.018` |
| `0.75` | `-5.993` | `-8.593` | `0.626` | `-6.000` | `0.007` |

Across a 41-point uniform grid on $[0, 1]$, the high-only GP suffers RMSE = **`4.8555`**, whereas the Kennedy–O'Hagan multi-fidelity GP achieves RMSE = **`0.0195`** — a **249× error reduction** with predictive standard deviations shrunk by ~100×, because the 11 cheap low-fidelity points resolve the high-frequency oscillation while just 4 high-fidelity points pin down $\rho$ and the smooth discrepancy $\delta(x)$.

---

## `24.4` Case Studies: ML Multiverse BED, Secondmind Motor Calibration & Bioinformatics

### 24.4.1 ML Multiverse Bayesian Experimental Design (`2022-11-22_machine-learning-multiverse.pdf`)

Empirical ML claims ("Optimizer X beats Y") often fail to replicate across arbitrary researcher choices (hyperparameters, benchmarks, architectures, stopping criteria) — analogous to *Durante's degrees of freedom* in social psychology (Steegen et al., 2016: $2^{10}$ analytical combinations). **Modeling the Machine Learning Multiverse** (Bell, Kampman, Dodge & Lawrence, 2022, `arXiv:2206.05985`) reframes multiverse analysis over a hybrid discrete–continuous choice space $\mathcal{X}$ as **Bayesian experimental design (BED)**:
1. Draw an initial low-discrepancy **Sobol sequence** design $\mathbf{X}_0 \subset \mathcal{X}$ and evaluate performance metric $y_i = \ell(\mathbf{x}_i)$.
2. Fit a GP surrogate $f \sim \mathcal{GP}(0, k)$ — handling categorical pairs (e.g., `dataset × model`) via an **Intrinsic Coregionalization Model (ICM)**: $\mathbf{K} = \mathbf{B}_1 \otimes \mathbf{B}_2 \otimes k(\mathbf{X}, \mathbf{X})$ with low-rank-plus-diagonal $\mathbf{B}_c = \mathbf{w}_c\mathbf{w}_c^\top + \mathrm{diag}(\boldsymbol{\kappa}_c)$.
3. Acquire new configurations using **Integrated Variance Reduction (IVR)** rather than optimization-focused UCB (because the goal is *global scientific mapping*, not cherry-picking one optimum!), then run **Sobol sensitivity analysis** (§24.2) on the fitted GP.

**Two headline case studies:**
- **Adam vs. SGD ($\mathcal{X} = \mathrm{LR} \times \varepsilon$, target $\mathrm{acc}_{\mathrm{Adam}} - \mathrm{acc}_{\mathrm{SGD}}$):** Sobol main/total indices show no universally "best" optimizer — conclusions reverse across learning rates, while Adam's stability constant $\varepsilon$ has negligible effect.
- **Large-batch generalization gap ($\mathcal{X} = \mathrm{LR} \times \text{batch size} \times \text{dataset} \times \text{model}$ across CIFAR-10/100 and AlexNet/ResNet-18/VGG):** Strong `batch size × LR` interaction dominates; the apparent generalization gap vanishes when batch size and learning rate are scaled together consistently across architectures and datasets.

---

### 24.4.2 Industrial Active Learning: Secondmind Electric Motor Calibration (`2022-11-24_active-learning-in-the-real-world.pdf`)

Henry Moss (Secondmind, maintainers of `GPflow`/`Trieste`) describes real-world **ECU lookup-table calibration** for electric vehicle motors: torque depends on controllable magnet current $I_a$ and phase angle $\beta_{\mathrm{phase}}$, plus environmental contexts (rotation speed, battery voltage, temperature). The real problem involves **6–10 inputs, 2 objectives, 1–3 constraints, heteroscedastic noise, and millions of observations**. Deploying textbook BO required four concrete algorithmic innovations:
1. **Profile Bayesian Optimization (lookup tables):** Rather than finding one global optimum $\arg\min_{\mathbf{x}} f(\mathbf{x})$, reconstruct the **profile optimum** $\mathbf{x}^*(\mathbf{c}) = \arg\min_{\mathbf{x}} f(\mathbf{x}, \mathbf{c})$ for every operating context $\mathbf{c}$ (Ginsbourger et al., 2013).
2. **Scalable heteroscedastic GPs:** Chained GPs (Saul et al., 2016) model input-dependent mean and log-variance jointly with inducing points, adding stability tweaks to prevent variance collapse or overfitting in BO loops.
3. **Smooth (movement-cost-aware) BO:** Large jumps between dynamometer settings incur mechanical wear/settling time; a non-myopic LSTM policy trained on GP prior samples minimizes cumulative movement plus regret.
4. **BO-specific inducing-point allocation (IPA) & risk-averse BO:** Standard ELBO-maximizing inducing points spread uniformly rather than concentrating near optima; risk-averse BO optimizes **conditional quantiles** rather than conditional expectations to guard against extreme failures.

---

### 24.4.3 Computational Bioinformatics & Structural Biology (`comp0082-bioinformatics`)

#### A. Biological Foundations, Databases, Omics & Function Prediction (`lec1`–`lec6`, `lec8`–`lec9`)
- **Central dogma & genomes (`lec2`–`lec3`):** DNA (double helix) $\to$ transcription to mRNA (splicing removes introns, joins exons in eukaryotes) $\to$ translation into 20-letter amino acid sequences. Genomes vary across C-value/ploidy and are read via Sanger sequencing and contig assembly.
- **Primary & secondary databases (`lec4`–`lec5`):** GenBank, DDBJ, Ensembl (genomics), **UniProtKB/Swiss-Prot** (curated protein sequences), **PDB** (3D atomic coordinates, e.g., human deoxyhemoglobin `4HHB`), BioMart (querying); secondary resources include InterPro, CATH, and **Pfam**. *(Note: `lec6` pp. 1–45 overlap `lec4`.)*
- **Protein function prediction & `ProtFun` (`lec6` pp. 40–70):** Homology transfer (e.g., EC enzyme hierarchy `EC 1.1.1.1`) fails when sequence similarity is absent. **ProtFun** (Jensen et al., 2002) uses sequence-derived biophysical/contextual features (Kyte–Doolittle hydrophobicity, charge, SignalP cleavage, TargetP localization, NetPhos phosphorylation) fed to ensembles of neural networks trained with zero-homology train/test splits; modern benchmarks use the DAG-structured **Gene Ontology (GO)** (Molecular Function, Biological Process, Cellular Component; CAFA evaluations, Radivojac et al., 2013) combining distant homology, protein LM embeddings, and GO-aware neural nets.
- **Omics & systems biology (`lec8`–`lec9`):** Signalling, regulatory, metabolic, and protein–protein interaction networks; whole-cell simulation; high-throughput experimental pipelines including two-channel/Affymetrix **microarrays**, **RNA-seq** (`Bowtie`/`TopHat`/`Cufflinks`/`Cuffdiff`), mass-spectrometry proteomics, and metabolomics.

#### B. Substitution Matrices, Pairwise DP Alignment & Database Search (`lec7`)
Two sequences are **homologous** (a binary evolutionary property: *yes/no*) if they share a common ancestor — **orthologs** diverge via speciation (usually conserving function), whereas **paralogs** diverge via gene duplication (free to neofunctionalize).

- **Log-odds substitution matrices:** Given target joint frequency $q_{ab}$ of aligning amino acids $(a, b)$ in homologous blocks and background frequencies $p_a, p_b$, **BLOSUM62** (Henikoff & Henikoff, 1992, ungapped blocks clustered at 62% identity) scores residue pairs in **half-bits**:
  $$s(a, b) = \mathrm{round}\!\left(2\log_2\!\frac{q_{ab}}{p_a p_b}\right) \qquad \text{(half-bits)}.$$
  By contrast, **PAM250** (Dayhoff, 1978) derives a continuous-time Markov transition matrix $\mathbf{M}_1$ at 1% divergence (1 PAM) and computes $\mathbf{M}_{250} = \mathbf{M}_1^{250}$, taking scaled $\log_{10}$ odds ratios.
- **Needleman–Wunsch (NW) global alignment ($\mathcal{O}(nm)$):** Aligns entire sequences $\mathbf{x} = x_1\cdots x_n$ and $\mathbf{y} = y_1\cdots y_m$ with linear gap penalty $-d$ per residue ($d > 0$). Initialize $M(0,0)=0$, $M(i,0)=-id$, $M(0,j)=-jd$; recurse for $i=1..n$, $j=1..m$:
  $$M(i, j) = \max\!\begin{cases} M(i-1, j-1) + s(x_i, y_j), & \text{(match/mismatch)} \\ M(i-1, j) - d, & \text{(gap in }\mathbf{y}\text{)} \\ M(i, j-1) - d. & \text{(gap in }\mathbf{x}\text{)} \end{cases}$$
  Optimal global score is $M(n, m)$; traceback recovers the alignment from $(n, m) \to (0, 0)$.
- **Gotoh (1982) affine-gap global alignment ($\mathcal{O}(nm)$):** Biological indels occur in bursts, so a gap of length $g \ge 1$ is penalized $f(g) = -(d + (g-1)e)$ with open cost $d$ and smaller extend cost $e$. Maintain three tables — $M(i,j)$ ($x_i$ aligned to $y_j$), $N(i,j)$ ($x_i$ aligned to gap), and $O(i,j)$ ($y_j$ aligned to gap):
  $$\begin{aligned}
  M(i, j) &= \max\!\big\{M(i-1, j-1),\, N(i-1, j-1),\, O(i-1, j-1)\big\} + s(x_i, y_j), \\
  N(i, j) &= \max\!\big\{M(i-1, j) - d,\;\; N(i-1, j) - e\big\}, \\
  O(i, j) &= \max\!\big\{M(i, j-1) - d,\;\; O(i, j-1) - e\big\}.
  \end{aligned}$$
  *(Erratum fixed from `lec7-protein-homology-detection.pdf` p. 23: the source slide misprints `M(i-1, j-1) - d` inside both $N(i,j)$ and $O(i,j)$, and `N(i-1, j), O(i, j-1)` inside $M(i,j)$ — the corrected indices above preserve exact prefix length $(i, j)$! Also standardizes extension symbol $e$ vs. p. 23's $g$.)*
- **Smith–Waterman (SW) local alignment ($\mathcal{O}(nm)$):** Finds the highest-scoring *subsequence* alignment by clamping negative scores to zero. Initialize row 0 and column 0 to $0$:
  $$M(i, j) = \max\!\big\{0,\; M(i-1, j-1) + s(x_i, y_j),\; M(i-1, j) - d,\; M(i, j-1) - d\big\}.$$
  Traceback starts at $\arg\max_{i,j} M(i,j)$ and stops at the first `0`. *(Rule of thumb: expected random pair score must be negative to prevent local alignments collapsing to global.)*
- **Hit-and-extend heuristics (FASTA & BLAST) & Karlin–Altschul EVD:** Full SW against UniRef50 ($\approx 1.2\times 10^7$ sequences, 153-residue query) takes `2760 s` (SIMD SSSE3: `55 s`), vs. `FASTA (ktup=2): 132 s` and **`BLAST: 32 s`**. Random ungapped maximum alignment scores follow a **Gumbel Extreme Value Distribution (EVD)**, not a Gaussian:
  $$E(S \ge x) = K\, m\, n\, e^{-\lambda_{\mathrm{KA}} x}, \qquad P(S \ge x) = 1 - \exp\!\big(-K\, m\, n\, e^{-\lambda_{\mathrm{KA}} x}\big),$$
  where $K, \lambda_{\mathrm{KA}} > 0$ depend on the scoring matrix and background amino acid composition.

#### C. Multiple Sequence Alignments, Profile HMMs & Protein Language Models (`multisequence.pdf`)
- **Heuristic progressive MSA:** Exact DP over $n$ sequences is exponential. Progressive alignment computes all $\binom{n}{2} = \frac{n(n-1)}{2}$ pairwise scores, builds a **UPGMA guide tree**, and merges closest clusters first to minimize gap propagation.
- **Profiles / PSSMs & Pfam:** Each MSA column defines empirical amino acid frequencies $p_j(a)$ converted into Position-Specific Scoring Matrix log-odds ratios $\log(p_j(a)/p_{\mathrm{bg}}(a))$.
- **Profile HMMs & HMMER Plan 7:** Models a family of length $L$ with three state types per column: **Match** ($M_1,\dots,M_L$, emitting residues), **Insert** ($I_0,\dots,I_L$, emitting extra residues), and **Delete** ($D_1,\dots,D_L$, silent gap skips). **Viterbi** recovers the highest-scoring alignment (log-odds DP generalized from NW!), **Forward** computes exact total match likelihood $P(\mathbf{x} \mid \text{HMM})$, and **Baum–Welch EM** (or fast Viterbi training) estimates parameters — regularized with **pseudocounts**, **Dirichlet mixtures**, and **sequence weighting** (e.g., mean pairwise dissimilarity normalized to sum to $1$). **HMMER Plan 7** removes $I\to D$ and $D\to I$ transitions and adds flanking $N, C, J$ looping states to support global/local/multi-domain hits inside one model.
- **Protein Language Models (pLMs / ESM-style BERT):** Treating residues as tokens, Transformer encoders train with **masked language modelling (MLM)** (mask 12%, mutate randomly 1.5%, keep unchanged 1.5% — total 15% corrupted positions) under cross-entropy loss. Post-training self-attention maps capture co-evolutionary contacts without explicit MSAs, supporting frozen-embedding or fine-tuned downstream prediction.

#### D. Protein Structure Prediction, SICE/PSICOV & AlphaFold2 Evoformer (`protein-structure-prediction.pdf`)
- **CASP & secondary structure ($Q_3$: H/E/C):** Biennial blind benchmark since 1994. Progressed from Gen 1 single-residue statistics (Chou–Fasman, GOR I), to Gen 2 residue-window NNs (Qian & Sejnowski), to Gen 3 evolutionary **profile-based NNs** (PHD, **PSIPRED** — two-stage FFNN over 15-residue PSI-BLAST PSSM windows; PSIPRED4/DeepCNF/SPIDER3 reach $\approx 82\text{–}84\%$ $Q_3$).
- **Coevolution & parameter explosion:** Profiles assume site independence ($100 \times 21 = 2{,}100$ parameters for $L=100$). A pairwise **epistatic** model over 20 amino acids + gap ($q=21$) has $\binom{100}{2}\cdot 21^2 = \mathbf{2{,}182{,}950}$ parameters!
- **Direct coupling vs. transitive correlations — SICE / PSICOV:** Raw covariance $\hat{S}_{ij}^{ab} = \frac{1}{N}\sum_{k=1}^N (x_{i,k}^a - \bar{x}_i^a)(x_{j,k}^b - \bar{x}_j^b)$ confounds direct 3D contacts ($A\text{--}B$, $A\text{--}D$, $C\text{--}D$) with indirect transitive chains ($B\text{--}C$, $A\text{--}C$, $B\text{--}D$). Direct couplings correspond to non-zero entries in the **precision matrix** $\boldsymbol{\Theta} = \boldsymbol{\Sigma}^{-1}$ (partial correlation $\rho_{ij} = -\Theta_{ij}/\sqrt{\Theta_{ii}\Theta_{jj}}$). Because $\hat{\mathbf{S}}$ ($21L \times 21L$) is always singular for finite MSAs, **PSICOV** solves **Sparse Inverse Covariance Estimation (SICE / Graphical Lasso)** (Banerjee et al., 2008; Friedman et al., 2008) — justified because only $\sim 3\%$ of residue pairs are in direct contact:
  $$\hat{\boldsymbol{\Theta}} = \arg\min_{\boldsymbol{\Theta} \succ 0} \;\left\{\mathrm{tr}(\hat{\mathbf{S}}\boldsymbol{\Theta}) - \ln\det\boldsymbol{\Theta} + \lambda \sum_{i,j=1}^{21L} |\Theta_{ij}|\right\} \qquad (\text{nats}).$$
- **AlphaFold1 $\to$ AlphaFold2 Evoformer:** AlphaFold1 (and open-source DMPfold) fed coevolution statistics into ResNets predicting inter-residue *distance distributions* (distograms), followed by separate gradient folding. **AlphaFold2** (Jumper et al., 2021) is **end-to-end** from raw MSA to 3D backbone coordinates ($\sim 170{,}000$ PDB training chains, HHblits MSAs):
  1. **Evoformer block:** Replaces ResNets with coupled **axial MSA attention** (row-wise across residues + column-wise across homologous sequences) exchanging information with a **pair representation** track updated via **triangular self-attention / multiplicative updates** that enforce geometric triangle inequalities ($a+b>c$, $a+c>b$, $b+c>a$).
  2. **Structure Module:** An $\mathrm{SE}(3)$-equivariant Transformer (Invariant Point Attention) mapping representations directly to rigid backbone residue frames ($\mathrm{N}\text{--}\mathrm{C}_\alpha\text{--}\mathrm{C}$ translation + $SO(3)$ rotation) plus side-chain torsion ($\chi$) angles.
  3. **Key limitations:** Still relies on MSA depth (weak on orphan/viral proteins), poorly captures point-mutation effects or antibody–antigen docking, and outputs a single dominant conformation rather than conformational ensembles.

---

### Worked Example `24.4` — NW/SW DP Tables & SICE Precision Matrix vs. Covariance

#### Part A: Needleman–Wunsch (`AWGHE` vs. `AWHE`; match $= +2$, mismatch $= -1$, linear gap $d = 2$)

| | `-` | `A` | `W` | `H` | `E` |
|---|---:|---:|---:|---:|---:|
| **`-`** | **0** | -2 | -4 | -6 | -8 |
| **`A`** | -2 | **2** | 0 | -2 | -4 |
| **`W`** | -4 | 0 | **4** | 2 | 0 |
| **`G`** | -6 | -2 | **2** | 3 | 1 |
| **`H`** | -8 | -4 | 0 | **4** | 2 |
| **`E`** | -10 | -6 | -2 | 2 | **6** |

Traceback along bolded cells recovers the optimal global alignment: **`AWGHE` / `AW-HE`** (score $= 2 + 2 - 2 + 2 + 2 = \mathbf{6}$). Running Smith–Waterman (`PAWHEAE` vs. `HEAGAWGHEE`, same scoring) likewise finds local maximum **`6`** with alignment **`AW-HE` / `AWGHE`** (matching `lec7` p. 26). On DNA `GATTACA` vs. `GCATGCA` (match $=+1$, mismatch $=-1$, $d=1$), NW yields **`G-ATTACA` / `GCA-TGCA`** (score $= \mathbf{2}$).

#### Part B: Why SICE Eliminates Transitive Couplings ($3\times 3$ Chain $X_1\text{--}X_2\text{--}X_3$)

Suppose $X_1 \text{--} X_2 \text{--} X_3$ is a linear Gaussian contact chain (no direct $1\text{--}3$ contact) with correlation $r = 0.8$:
$$\boldsymbol{\Sigma} = \begin{bmatrix} 1.00 & 0.80 & 0.64 \\ 0.80 & 1.00 & 0.80 \\ 0.64 & 0.80 & 1.00 \end{bmatrix}, \qquad \boldsymbol{\Theta} = \boldsymbol{\Sigma}^{-1} = \begin{bmatrix} 2.7778 & -2.2222 & \mathbf{0.0000} \\ -2.2222 & 4.5556 & -2.2222 \\ \mathbf{0.0000} & -2.2222 & 2.7778 \end{bmatrix}.$$
Raw covariance shows a strong *spurious* correlation $\Sigma_{13} = r^2 = 0.64$ between non-contacting residues $(1, 3)$. Computing partial correlations from $\boldsymbol{\Theta}$ yields:
$$\rho_{12} = \rho_{23} = \frac{2.2222}{\sqrt{2.7778 \times 4.5556}} = \mathbf{0.624695}, \qquad \rho_{13} = \frac{0}{\sqrt{2.7778 \times 2.7778}} = \mathbf{0.000000}.$$
Inversion recovers the exact true contact graph ($1\text{--}2$ and $2\text{--}3$ only).

---

## `24.Q` Watch Out! Boxes & End-of-Chapter Worked Q&A

### Watch Out! (Top 6 Exam & Implementation Pitfalls)

> **1. Ishigami ANOVA Centering (`06-01-sensitivity-analysis.ipynb` Cell 50):**
> In the Hoeffding–Sobol expansion, every non-constant term $g_u$ MUST have zero marginal mean over every variable in $u$. Writing $g_2(x_2) = a\sin^2(x_2)$ or $g_{13}(x_1, x_3) = b x_3^4 \sin(x_1)$ leaves nonzero means $a/2$ and $b(\pi^4/5)\sin(x_1)$ unsubtracted, breaking orthogonality! Always write $g_2 = a\sin^2(x_2) - a/2$ and $g_{13} = b(x_3^4 - \pi^4/5)\sin(x_1)$.

> **2. Total-Effect Sobol $S_{T_i}$ Subscript (`06-01-sensitivity-analysis.ipynb` Cell 68):**
> The numerator of $S_{T_i} = 1 - \mathrm{Var}_{\mathbf{x}_{\sim i}}(\mathbb{E}_{x_i}[g \mid \mathbf{x}_{\sim i}]) / V$ integrates over **$p(x_i)$** inside the expectation (holding $\mathbf{x}_{\sim i}$ fixed), NOT $p(\mathbf{x}_{\sim i})$. And remember: $\sum S_i \le 1$ while $\sum S_{T_i} \ge 1$ whenever interactions exist.

> **3. CMB Recombination Temperature & $\ell_{\mathrm{sh}} = 0$ Guard (`03-01-simulation.ipynb` Cells 100 & 113):**
> Recombination occurred at **$T_{\mathrm{rec}} \approx 3{,}000\text{ K}$** (redshift $z \approx 1{,}100$), NOT $3\times 10^8\text{ K}$. In code, always compute $C_{\ell_{\mathrm{sh}}} = 2\pi D_{\ell_{\mathrm{sh}}} / (\ell_{\mathrm{sh}}(\ell_{\mathrm{sh}}+1))$ only on slice `[2:]` so `ells=0` never produces `NaN`/`inf`.

> **4. SciPy `'RK45'` Is Dormand–Prince, Not Fehlberg (`03-02-emulation.ipynb` Cell 43):**
> `scipy.integrate.solve_ivp(..., method='RK45')` uses the **Dormand–Prince 5(4)** pair (propagating the 5th-order solution via FSAL), not the older Runge–Kutta–Fehlberg (RKF45) tableau.

> **5. Stale Surrogate Model in Emulated BO (`E-P0-20`, `06-02-multifidelity.ipynb` Cells 255 & 258):**
> Reusing an earlier BO loop's `model_emukit` inside `ExpectedImprovement(...)` silently evaluates acquisition scores against the **direct simulator GP** rather than the dynamics-emulator GP! Always instantiate a fresh acquisition bound to the new surrogate and assert `acq.model is not old_model`.

> **6. Raw Covariance / MI vs. Precision Matrix in Coevolution (`SICE/PSICOV`):**
> High marginal covariance $\Sigma_{13}$ or mutual information does *not* imply physical contact — transitive chains ($1\text{--}2\text{--}3$) create large indirect correlations. Use the sparse inverse covariance (precision) matrix $\boldsymbol{\Theta} = \boldsymbol{\Sigma}^{-1}$ to isolate direct couplings.

---

### End-of-Chapter Worked Q&A

### Q1 *(Erlang-$k$ Sojourn Time)*
An infectious compartment is split into $k = 3$ serial sub-compartments with total mean duration $6.0\text{ d}$. Find the per-compartment exit rate $r_3$, sojourn variance, and standard deviation.

**Worked Answer:**
$$r_3 = \frac{k}{\mu_T} = \frac{3}{6.0} = \mathbf{0.50\text{ d}^{-1}}, \qquad \mathrm{Var}[T] = \frac{k}{r_3^2} = \frac{3}{0.25} = \mathbf{12.00\text{ d}^2}, \qquad \mathrm{Std}[T] = \sqrt{12} = \mathbf{3.4641\text{ d}}.$$

### Q2 *(Basic Reproduction Number for Multi-Compartment SEIR)*
In a 6-compartment SEIR model, $\beta_0 = 0.40\text{ d}^{-1}$ and $\gamma_{\mathrm{rec}} = 0.25\text{ d}^{-1}$ (exit rate out of each of $I_1$ and $I_2$). Compute $R_0$.

**Worked Answer:** The mean infectious duration across both sub-compartments is $T_{\mathrm{inf}} = 2 / \gamma_{\mathrm{rec}} = 2 / 0.25 = 8.0\text{ d}$. Thus:
$$R_0 = \beta_0 T_{\mathrm{inf}} = 0.40 \times 8.0 = \mathbf{3.2000}.$$

### Q3 *(CMB Spectral Conversion)*
Given $D_{50} = 1200\,\mu\mathrm{K}^2$ at multipole $\ell_{\mathrm{sh}} = 50$, compute the isotropic spherical GP spectral coefficient $C_{50}$.

**Worked Answer:**
$$C_{50} = \frac{2\pi\, D_{50}}{50 \times 51} = \frac{2400\pi}{2550} = \mathbf{2.956793\,\mu\mathrm{K}^2}.$$

### Q4 *(Purely Additive Sobol Indices)*
Suppose $g(\mathbf{x}) = g_0 + g_1(x_1) + g_2(x_2) + g_3(x_3)$ with independent inputs and $\mathrm{Var}[g_1] = 4$, $\mathrm{Var}[g_2] = 9$, $\mathrm{Var}[g_3] = 3$. Compute all $S_i$ and $S_{T_i}$.

**Worked Answer:** Total variance is $V = 4 + 9 + 3 = 16$. Because all interaction terms vanish:
$$S_1 = S_{T_1} = \frac{4}{16} = \mathbf{0.2500}, \qquad S_2 = S_{T_2} = \frac{9}{16} = \mathbf{0.5625}, \qquad S_3 = S_{T_3} = \frac{3}{16} = \mathbf{0.1875}.$$
Check: $\sum S_i = \sum S_{T_i} = 1.0000$.

### Q5 *(Ishigami Paradox)*
Explain why $S_3 = 0$ yet $S_{T_3} = 0.311095$ for the Ishigami function ($a=5, b=0.1$).

**Worked Answer:** In $g(\mathbf{x}) = \sin(x_1) + a\sin^2(x_2) + bx_3^4\sin(x_1)$, variable $x_3$ enters *only* multiplied by $\sin(x_1)$, whose mean over $[-\pi, \pi]$ is $\mathbb{E}[\sin(x_1)] = 0$. Therefore $\mathbb{E}_{x_1, x_2}[g(\mathbf{x}) \mid x_3] = a/2 = g_0$, giving $g_3(x_3) \equiv 0$ and $S_3 = 0$. However, when $x_1$ is not averaged out, $x_3^4$ strongly modulates the amplitude of $\sin(x_1)$ through $g_{13}(x_1, x_3) = b(x_3^4 - \pi^4/5)\sin(x_1)$, contributing $V_{13} = 3.373700$ so $S_{T_3} = V_{13}/V = \mathbf{0.311095}$.

### Q6 *(Kennedy–O'Hagan Cross-Fidelity Correlation)*
For a 2-level KO GP with $\rho = 1.5$, $k_L(x, x) = 4.0$, and $k_\delta(x, x) = 3.0$, compute the high-fidelity prior variance $k_{HH}(x,x)$, cross-covariance $k_{LH}(x,x)$, and Pearson correlation $\mathrm{Corr}(f_L(x), f_H(x))$.

**Worked Answer:**
$$k_{HH} = \rho^2 k_L + k_\delta = 2.25(4.0) + 3.0 = \mathbf{12.0000}, \qquad k_{LH} = \rho k_L = \mathbf{6.0000},$$
$$\mathrm{Corr}(f_L(x), f_H(x)) = \frac{6.0}{\sqrt{4.0 \times 12.0}} = \frac{6.0}{\sqrt{48}} = \frac{\sqrt{3}}{2} = \mathbf{0.866025}.$$

### Q7 *(Dynamics-Emulated BO Call Savings)*
In `MountainCarContinuous-v0`, direct BO runs 25 initial + 50 sequential 500-step episodes, whereas dynamics-emulated BO fits GPs on 500 random single-step transitions. Calculate the exact simulator-call speedup factor and percentage reduction.

**Worked Answer:** Direct calls $= (25 + 50) \times 500 = 37{,}500$. Speedup $= 37{,}500 / 500 = \mathbf{75.0\times}$, representing a reduction of $1 - 500/37{,}500 = \mathbf{98.6667\%}$.

### Q8 *(BLOSUM Log-Odds Score in Half-Bits)*
Two amino acids occur in a conserved block with joint alignment frequency $q_{ab} = 0.04$ and background frequencies $p_a = 0.05$, $p_b = 0.10$. Compute the BLOSUM log-odds score in half-bits.

**Worked Answer:**
$$s(a, b) = 2\log_2\!\left(\frac{q_{ab}}{p_a p_b}\right) = 2\log_2\!\left(\frac{0.04}{0.005}\right) = 2\log_2(8) = 2 \times 3 = \mathbf{6.00\text{ half-bits}}.$$

### Q9 *(MSA Pairwise Cost & Epistatic Parameter Count)*
Compute: (a) the number of unique pairwise alignments required for a progressive MSA of $n = 50$ sequences, and (b) the parameter ratio of a pairwise epistatic contact model vs. a position-independent profile over an MSA of length $L = 100$ with alphabet size $q = 21$.

**Worked Answer:** (a) $\binom{50}{2} = \frac{50 \times 49}{2} = \mathbf{1{,}225}$ pairs. (b) Profile parameters $= 100 \times 21 = \mathbf{2{,}100}$; pairwise epistatic parameters $= \binom{100}{2} \times 21^2 = 4{,}950 \times 441 = \mathbf{2{,}182{,}950}$ — a ratio of **1,039.5×**!

### Q10 *(Affine Gap Penalty & Karlin–Altschul $E$-Value)*
Compute: (a) the penalty for a contiguous gap of length $g = 5$ with open cost $d = 10$ and extend cost $e = 1$; (b) the expected number of random ungapped hits $E(S \ge 80)$ for query length $m = 200$, database length $n = 10^6$, $K = 0.1$, and $\lambda_{\mathrm{KA}} = 0.3$.

**Worked Answer:**
- (a) $f(5) = -(10 + (5 - 1)\cdot 1) = \mathbf{-14}$.
- (b) $E(S \ge 80) = 0.1 \times 200 \times 10^6 \times e^{-0.3 \times 80} = 2\times 10^7 \times e^{-24} = \mathbf{7.550269 \times 10^{-4}}$.

---

## Companion Lab `L30` — SEIR Emulation, Sobol Sensitivity & Multi-Fidelity `BoTorch` / `gymnasium`

> **Modernized Stack:** Python 3.12 · `torch`, `gpytorch`, `botorch`, `scipy.integrate`, `scipy.stats.qmc`, `gymnasium`, `camb`, `healpy`, `matplotlib` (replaces deprecated `GPy`, `emukit`, `deepgp`, `pyDOE`, `pods`, `gym`, `IPython.html.widgets`).
> **Execution Note:** Third-party scientific package execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**; all pure-Python mathematical kernels and reference outputs were verified offline, and all Python code fences passed `ast.parse` and `py_compile`.

### Guided Milestones

#### Milestone 1 — 6-Compartment SEIR ODE (`RK45`) & `GPyTorch` Emulator (+ Safe CMB Helper)
- Implement `seir_rhs(t, y, beta0, betat, t0, t1, sigma, gamma_rec)` returning shape `(6,)` for `(S, E1, E2, I1, I2, R)`.
- Integrate with `scipy.integrate.solve_ivp(..., method='RK45', rtol=1e-9, atol=1e-8)` over `t in [0, 365]`.
- Generate $N = 30$ Sobol samples (`scipy.stats.qmc.Sobol`) of `(t0, Rt)` $\in [20, 80] \times [0.5, 1.5]$, extract peak infectious fraction `(30, 1)`, and fit a `gpytorch.models.ExactGP` (`ScaleKernel(MaternKernel(nu=2.5))`).
- *Bonus helper:* Write `safe_dell_to_cell(d_ells)` slicing `ells[2:]` before dividing so `ells=0` never warns or produces `NaN`.
- **Hint:** Verify `abs(sol.y.sum(axis=0) - 1.0).max() < 1e-8` before building the training set.

#### Milestone 2 — Analytic vs. Saltelli MC vs. GP-Emulated Ishigami Sobol Indices
- Draw two independent Sobol/uniform matrices `A, B` of shape `(M_mc, 3)` on $[-\pi, \pi]^3$ (`M_mc = 10000`).
- Construct `A_B(i)` (replace col `i` of `A` with `B[:, i]`) and `B_A(i)` (replace col `i` of `B` with `A[:, i]`).
- Compute first-order `S_i` and total-effect `ST_i` (Jansen estimator) on: (a) exact Ishigami `(a=5, b=0.1)`, (b) a `GPyTorch` `ExactGP` trained on `N = 250` points, and (c) synthetic 4D Catapult distance proxy on $[0, 1]^4$.
- **Expected output:** Exact `S = [0.4007, 0.2882, 0.0000]`, `ST = [0.7118, 0.2882, 0.3111]`.

#### Milestone 3 — Linear Kennedy–O'Hagan Multi-Fidelity GP on Forrester
- Sample `xl` (`(12, 1)`) and nested subset `xh` (`(6, 1)`) on `[0, 1]`.
- Augment with fidelity indicator column `0` (low) and `1` (high) to form `X_train` shape `(18, 2)`.
- Implement the exact KO covariance matrix via `gpytorch` (two kernels + learnable scalar `rho`) or `botorch.models.gp_regression_fidelity.SingleTaskMultiFidelityGP`.
- Compare test RMSE over a 100-point grid against a high-fidelity-only `ExactGP`.
- **Expected output:** Multi-fidelity RMSE dramatically lower than high-only RMSE (order `10x–200x` improvement on Forrester).

#### Milestone 4 — Dynamics-Emulated `MountainCarContinuous-v0` BO (`gymnasium`, Fresh Surrogate Guard)
- Use `gymnasium.make('MountainCarContinuous-v0')` with the modern `obs, info = env.reset()` and `obs, reward, terminated, truncated, info = env.step(action)` API (**fixing `E-P1-02`**).
- Sample `500` random single-step transitions `(p_t, v_t, u_t) -> (delta_p, delta_v)` and fit two `Matern-5/2` `GPyTorch` dynamics emulators.
- Run a `BoTorch` (`qLogExpectedImprovement` / `ExpectedImprovement`) controller optimization loop **strictly inside the emulator**, passing a **fresh** controller GP surrogate `model_dyn_bo` (never reusing any earlier `model_direct_bo`, **fixing `E-P0-20`**!).
- *Optional extension (restored from `_lamd/multifidelity.md:145`):* Build a 2-fidelity dynamics emulator combining an Euler-stepped simplified car model (`low`) with exact `gymnasium` physics (`high`).

### Verification Checks (Run Separately After Attempting Milestones)
1. **SEIR Conservation:** `max_t |sum(y) - 1| < 1e-8` and baseline final size `|R(365) - 0.89265| < 5e-4`.
2. **Ishigami Sanity:** `all(0 <= s <= st + 0.05 for s, st in zip(S, ST))`, `sum(S) <= 1.05`, `sum(ST) >= 0.95`, and `max_err < 0.05` vs. exact analytical values.
3. **CMB Division Safety:** `np.all(np.isfinite(safe_dell_to_cell(d_ells)))` and `cells[:2] == 0`.
4. **Fresh Surrogate Binding (`E-P0-20`):** `verify_surrogate_binding(acq_model, direct_model, dyn_model)` asserts `acq_model is dyn_model and acq_model is not direct_model`.

### Reference Solutions (`L30_solutions.py`)

```python
# L30_solutions.py — Modernized reference solutions for Lab L30
# [RUNTIME UNVERIFIED — offline VM] for torch/gpytorch/botorch/scipy/gymnasium.
# Syntax-verified with ast.parse and py_compile (Python 3.12).

from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Milestone 1: 6-Compartment SEIR ODE (Dormand-Prince RK45) + Safe CMB helper
# ---------------------------------------------------------------------------
def seir_rhs(
    t: float,
    y: np.ndarray,
    beta0: float,
    betat: float,
    t0: float,
    t1: float,
    sigma: float,
    gamma_rec: float,
) -> np.ndarray:
    """Right-hand side for Thomas House's 6-compartment SEIR ODE."""
    beta_t = betat if (t0 <= t <= t1) else beta0
    s, e1, e2, i1, i2, _r = y
    inf_force = beta_t * s * (i1 + i2)
    return np.array([
        -inf_force,
        inf_force - sigma * e1,
        sigma * e1 - sigma * e2,
        sigma * e2 - gamma_rec * i1,
        gamma_rec * i1 - gamma_rec * i2,
        gamma_rec * i2,
    ], dtype=np.float64)


def solve_seir(
    t0_intervention: float = 65.0,
    t_end_duration: float = 21.0,
    r0: float = 2.5,
    rt: float = 0.75,
    latent_period: float = 5.0,
    infectious_period: float = 7.0,
    i0: float = 1e-4,
    t_last: float = 365.0,
):
    """Integrate SEIR using SciPy's Dormand-Prince RK45 solver."""
    from scipy.integrate import solve_ivp

    beta0 = r0 / infectious_period
    betat = rt / infectious_period
    sigma = 2.0 / latent_period
    gamma_rec = 2.0 / infectious_period
    y0 = np.array([1.0 - 2.0 * i0, 0.0, 0.0, i0, i0, 0.0], dtype=np.float64)

    sol = solve_ivp(
        fun=lambda t, y: seir_rhs(
            t, y, beta0, betat, t0_intervention, t0_intervention + t_end_duration,
            sigma, gamma_rec,
        ),
        t_span=(0.0, t_last),
        y0=y0,
        method="RK45",
        atol=1e-8,
        rtol=1e-9,
    )
    cons_err = float(np.max(np.abs(sol.y.sum(axis=0) - 1.0)))
    assert cons_err < 1e-8, f"SEIR mass conservation violated: {cons_err}"
    return sol


def safe_dell_to_cell(d_ells: np.ndarray) -> np.ndarray:
    """Convert CMB D_ell to C_ell safely (fixes ell=0 division by zero)."""
    d_ells = np.asarray(d_ells, dtype=np.float64)
    c_ells = np.zeros_like(d_ells)
    ells = np.arange(2, d_ells.shape[0], dtype=np.float64)
    c_ells[2:] = d_ells[2:] * (2.0 * np.pi) / (ells * (ells + 1.0))
    return c_ells


# ---------------------------------------------------------------------------
# Milestone 2: Exact & Saltelli MC Sobol Indices on Ishigami
# ---------------------------------------------------------------------------
def ishigami(x: np.ndarray, a: float = 5.0, b: float = 0.1) -> np.ndarray:
    """Vectorized Ishigami function; x has shape (N, 3) on [-pi, pi]^3."""
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * (x[:, 2] ** 4) * np.sin(x[:, 0])


def ishigami_exact_sobol(a: float = 5.0, b: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact (S, ST) arrays of shape (3,) for Ishigami."""
    v1 = 0.5 * (1.0 + b * (math.pi ** 4) / 5.0) ** 2
    v2 = (a ** 2) / 8.0
    v13 = (8.0 * (b ** 2) * (math.pi ** 8)) / 225.0
    v_tot = v1 + v2 + v13
    s = np.array([v1 / v_tot, v2 / v_tot, 0.0], dtype=np.float64)
    st = np.array([(v1 + v13) / v_tot, v2 / v_tot, v13 / v_tot], dtype=np.float64)
    return s, st


def saltelli_sobol(
    fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    n_mc: int = 10000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute first-order S_i and total-effect S_Ti via Saltelli/Jansen MC."""
    from scipy.stats import qmc

    d = bounds.shape[0]
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    m_pow2 = int(2 ** math.ceil(math.log2(n_mc)))
    u = sampler.random(m_pow2)
    low, high = bounds[:, 0], bounds[:, 1]
    a_mat = low + (high - low) * u[:, :d]
    b_mat = low + (high - low) * u[:, d:]

    y_a = np.asarray(fn(a_mat), dtype=np.float64).reshape(-1)
    y_b = np.asarray(fn(b_mat), dtype=np.float64).reshape(-1)
    var_y = float(np.var(y_a))
    assert var_y > 0.0, "Zero output variance in Sobol estimation."

    s_idx = np.zeros(d, dtype=np.float64)
    st_idx = np.zeros(d, dtype=np.float64)
    for i in range(d):
        ab_i = a_mat.copy()
        ab_i[:, i] = b_mat[:, i]
        ba_i = b_mat.copy()
        ba_i[:, i] = a_mat[:, i]
        y_ab = np.asarray(fn(ab_i), dtype=np.float64).reshape(-1)
        y_ba = np.asarray(fn(ba_i), dtype=np.float64).reshape(-1)
        s_idx[i] = float(np.mean(y_a * (y_ba - y_b)) / var_y)
        st_idx[i] = float(0.5 * np.mean((y_a - y_ab) ** 2) / var_y)
    return s_idx, st_idx


# ---------------------------------------------------------------------------
# Milestone 3: Linear Kennedy-O'Hagan Multi-Fidelity GP (PyTorch/GPyTorch)
# ---------------------------------------------------------------------------
def forrester_high(x: np.ndarray) -> np.ndarray:
    return ((6.0 * x - 2.0) ** 2) * np.sin(12.0 * x - 4.0)


def forrester_low(x: np.ndarray) -> np.ndarray:
    return 0.5 * forrester_high(x) + 10.0 * (x - 0.5) - 5.0


def fit_ko_multifidelity_botorch(
    x_low: np.ndarray,
    y_low: np.ndarray,
    x_high: np.ndarray,
    y_high: np.ndarray,
    x_test: np.ndarray,
):
    """Fit a 2-fidelity GP using BoTorch SingleTaskMultiFidelityGP."""
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models.gp_regression_fidelity import SingleTaskMultiFidelityGP
    from gpytorch.mlls import ExactMarginalLogLikelihood

    xl_aug = np.hstack([x_low, np.zeros((x_low.shape[0], 1))])
    xh_aug = np.hstack([x_high, np.ones((x_high.shape[0], 1))])
    x_tr = torch.tensor(np.vstack([xl_aug, xh_aug]), dtype=torch.float64)
    y_tr = torch.tensor(np.vstack([y_low, y_high]), dtype=torch.float64)

    model = SingleTaskMultiFidelityGP(
        train_X=x_tr,
        train_Y=y_tr,
        data_fidelities=[x_low.shape[1]],
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)

    xt_aug = torch.tensor(
        np.hstack([x_test, np.ones((x_test.shape[0], 1))]), dtype=torch.float64
    )
    model.eval()
    with torch.no_grad():
        post = model.posterior(xt_aug)
        mean = post.mean.cpu().numpy().reshape(-1)
        std = np.sqrt(np.clip(post.variance.cpu().numpy().reshape(-1), 0.0, None))
    return mean, std, model


# ---------------------------------------------------------------------------
# Milestone 4: Gymnasium MountainCarContinuous-v0 + Fresh Surrogate Guard
# ---------------------------------------------------------------------------
def verify_surrogate_binding(acq_model: object, direct_model: object, dyn_model: object) -> None:
    """Regression guard fixing E-P0-20 (stale model_emukit in emulated BO)."""
    assert acq_model is dyn_model, "Acquisition must bind to the dynamics-emulated surrogate!"
    assert acq_model is not direct_model, "Stale direct-BO surrogate detected (E-P0-20)!"


def collect_mountain_car_transitions(n_samples: int = 500, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Sample single-step (p, v, u) -> (delta_p, delta_v) via gymnasium (E-P1-02)."""
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make("MountainCarContinuous-v0")
    x_dyn = np.zeros((n_samples, 3), dtype=np.float64)
    y_dyn = np.zeros((n_samples, 2), dtype=np.float64)
    try:
        for i in range(n_samples):
            env.reset(seed=int(seed + i))
            p = rng.uniform(-1.2, 0.6)
            v = rng.uniform(-0.07, 0.07)
            u = rng.uniform(-1.0, 1.0)
            env.unwrapped.state = np.array([p, v], dtype=np.float64)
            next_obs, _reward, terminated, truncated, _info = env.step(np.array([u], dtype=np.float32))
            _ = terminated or truncated
            x_dyn[i] = [p, v, u]
            y_dyn[i] = [float(next_obs[0]) - p, float(next_obs[1]) - v]
    finally:
        env.close()
    return x_dyn, y_dyn


def run_l30_checks() -> None:
    """Self-contained pure-NumPy/SciPy verification suite for L30."""
    # Check 1: CMB safety
    d_ells = np.array([0.0, 0.0, 1000.0, 1100.0])
    c_ells = safe_dell_to_cell(d_ells)
    assert np.all(np.isfinite(c_ells)) and c_ells[0] == 0.0 and c_ells[1] == 0.0
    assert abs(c_ells[2] - 1047.197551) < 1e-4

    # Check 2: Ishigami exact vs Saltelli MC
    s_true, st_true = ishigami_exact_sobol(5.0, 0.1)
    bounds = np.tile(np.array([[-math.pi, math.pi]]), (3, 1))
    s_mc, st_mc = saltelli_sobol(ishigami, bounds, n_mc=16384, seed=42)
    assert float(np.sum(s_true)) <= 1.0 + 1e-12
    assert float(np.sum(st_true)) >= 1.0 - 1e-12
    assert float(np.max(np.abs(s_mc - s_true))) < 0.05
    assert float(np.max(np.abs(st_mc - st_true))) < 0.05

    # Check 3: Fresh surrogate binding guard (E-P0-20)
    direct_obj, dyn_obj = object(), object()
    verify_surrogate_binding(dyn_obj, direct_obj, dyn_obj)
    print("L30 verification checks passed.")
```

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `mlphysical/` | **4 `.ipynb`** (`03-01-simulation.ipynb` [126 cells], `03-02-emulation.ipynb` [82 cells], `06-01-sensitivity-analysis.ipynb` [117 cells], `06-02-multifidelity.ipynb` [280 cells]) + **1 `.md`** (`_lamd/multifidelity.md`, 155 L) + **2 `.pptx`** (`2020-11-12-tti-explorer.pptx` [35 slides, 0 OMML], `2022-11-17_ice-sheet.pptx` [40 slides, **28 OMML eqs parsed**]) + **3 `.pdf`** (`06-01-tti-explorer.pdf` [35 pp], `2022-11-22_machine-learning-multiverse.pdf` [93 pp], `2022-11-24_active-learning-in-the-real-world.pdf` [92 pp]) | Pruned mirrors (`02-practical-two.ipynb`, `04-01-emulation.ipynb`), 10 `_casestudies/*.html` metadata stubs, visual raster images/SVGs/GIFs inside notebooks/PDFs/PPTXs (294 media assets repo-wide per `00_SYLLABUS.md`) |
| `ucl-machine-learning-msc/comp0082-bioinformatics/` | **1 `.md`** (`README.md`, 24 L) + **11 official lecture `.pdf`s** (`lec1` [13 pp], `lec2` [44 pp], `lec3` [55 pp], `lec4` [45 pp], `lec5` [12 pp], `lec6` [70 pp; pp. 1–45 overlap `lec4`], `lec7` [51 pp], `lec8` [36 pp], `lec9` [60 pp], `multisequence.pdf` [52 pp], `protein-structure-prediction.pdf` [54 pp]) | **16 non-lecture `.pdf`s skipped:** 12 in `lecture-notes-official/support-paper/`, 3 in `past-paper/` (2022–2024), 1 in `coursework/` (`comp0082-coursework-question.pdf`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 24 |
|---|---|---|
| `E-P0-20` | `mlphysical/_notebooks/06-02-multifidelity.ipynb` Cells 255 & 258 | Flagged stale `model_emukit` passed to `ExpectedImprovement(...)` in dynamics-emulated BO (**§24.3.5**, **Watch Out! #5**); added `verify_surrogate_binding` guard in **Lab `L30`**. |
| `E-P1-01` | `mlphysical/_notebooks/{06-01,06-02}*.ipynb` | Replaced deprecated `GPy`, `emukit`, `deepgp`/`PyDeepGP`, `pyDOE`, and `pods` with modernized `torch`, `gpytorch`, `botorch`, and `scipy.stats.qmc` in **Lab `L30`**. |
| `E-P1-02` | `mlphysical/_notebooks/06-02-multifidelity.ipynb` Cells 215–216, 265–266 | Modernized `gym` $\to$ **`gymnasium`** (`reset() -> (obs, info)` and `step() -> (obs, reward, terminated, truncated, info)`) in **§24.3.5** and **Lab `L30`**. |
| `E-P1-15` | `comp0082-bioinformatics` 16 non-lecture PDFs | Kept explicitly excluded and logged as `[UNVERIFIED / SKIPPED]` in §A above (zero content fabricated). |

### C. Additional Inline Mathematical, Code & Source Typos Verified Directly

- **`mlphysical/_notebooks/03-01-simulation.ipynb`:**
  - Cell 48 (Conway's Game of Life): prose states *"two or fewer neighbors"* and caption says *"less than three cells"* (correct rule is **fewer than two**, matching Cell 56's `neighbors in [2, 3]`).
  - Cell 100 (CMB): states recombination temperature $3\times 10^8\text{ K}$ and "$10^8$ times smaller" (actually **$\sim 3{,}000\text{ K}$**, $z \approx 1{,}100$, $\sim 10^3$ linear scale factor).
  - Cell 113 (CMB): divides `Dells * 2*np.pi / ells / (ells + 1)` before zeroing `Cells[0:2]` (causes division by zero at `ells=0`; fixed via `safe_dell_to_cell`).
- **`mlphysical/_notebooks/03-02-emulation.ipynb`:**
  - Cell 43: labels SciPy `'RK45'` as "Runge–Kutta–Fehlberg" (actually **Dormand–Prince 5(4)**).
  - Cell 38/42: uses bare $\beta$ and $\gamma$ (disambiguated to $\beta_{\mathrm{SEIR}}$ and $\gamma_{\mathrm{rec}}$).
- **`mlphysical/_notebooks/06-01-sensitivity-analysis.ipynb`:**
  - Cell 50 (Ishigami): omits mean-centering constants ($-a/2$ in $g_2$ and $-b(\pi^4/5)\sin(x_1)$ in $g_{13}$); corrected in **§24.2.4** and **Watch Out! #1**.
  - Cell 68 ($S_{T_i}$): writes inner expectation subscript $p(\mathbf{x}_{\sim i})$ instead of $p(x_i)$; corrected in **§24.2.3** and **Watch Out! #2**.
  - Cells 73/79 vs. Cell 75: prose claims "100 samples" while code calls `design.get_samples(500)`.
- **`mlphysical/_notebooks/06-02-multifidelity.ipynb`:**
  - Cell 30 ($T$-level KO): writes $f_t(x) = f_t(x) + \rho_{t-1} f_{t-1}(x)$ instead of $\delta_t(x)$; corrected in **§24.3.1**.
  - Cell 234: imports removed `IPython.html.widgets`; removed in **Lab `L30`**.
  - `_lamd/multifidelity.md:145`: retains dropped 40-mark multi-fidelity Mountain Car assignment; restored as optional extension in **Lab `L30`**.
- **`ucl-machine-learning-msc/comp0082-bioinformatics/`:**
  - `README.md` L18: filename typo `lec4-genomes-and-biological-data.pdf` vs. actual `lec4-genomes-and-biological-database.pdf`; omits `lec7`–`lec9`, `multisequence.pdf`, `protein-structure-prediction.pdf`, 12 support papers, and 3 past papers.
  - **`lecture-notes-official/lec7-protein-homology-detection.pdf` p. 23 (Gotoh recurrence — newly caught!):** Source writes `M(i-1, j-1) - d` inside both $N(i,j)$ and $O(i,j)$ and `N(i-1, j), O(i, j-1)` inside $M(i,j)$; corrected to exact Gotoh (1982) indices in **§24.4.3.B** and standardized gap-extension symbol $e$ (vs. p. 23's $g$).
  - `lecture-notes-official/lec6-prediction-of-gene-function.pdf`: pp. 1–45 overlap `lec4`.

### D. Verification Environment Note
- **Offline VM constraint:** Third-party packages (`numpy`, `scipy`, `torch`, `gpytorch`, `botorch`, `gymnasium`, `camb`, `healpy`) are not installed on this VM (no `pip`/`apt`). Pure-Python `pypdf` was cloned read-only into `/tmp/m24_sources/pypdf` solely for PDF extraction. Every numerical result in Worked Examples `24.0`–`24.4` (Erlang-2, RK4 step, Law of Total Variance, 6-compartment SEIR trajectories + conservation + analytic final size, CMB $D_{\ell_{\mathrm{sh}}} \to C_{\ell_{\mathrm{sh}}}$, exact vs. Saltelli MC Ishigami, 2-fidelity KO block GP on Forrester, NW/SW DP tables, $3\times 3$ SICE precision matrix) and `Q1`–`Q10` was independently verified in pure Python 3.12 stdlib (`/tmp/m24_verify/verify_m24.py`). `L30_solutions.py` was syntax-verified via `ast.parse` and `py_compile`; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
