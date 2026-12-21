# Chapter 13 — Monte Carlo, MCMC, Infinite-Dimensional Samplers & Sequential Filtering

> **Module:** `M13` (Part III — Bayesian Inference & Probabilistic Models) | **Difficulty:** Advanced → Research | **Estimated Reading Time:** 4.5 h | **Lab Time:** 3.5 h | **Companion Labs:** `L15` (*MCMC, pCN, MALA, Parallel Tempering & Hierarchical MH*) & `L16` (*Collapsed Gibbs LDA Topic Model — Full Rewrite*)

### Prerequisites
- **Chapter 02 (`M02`):** probability spaces, change-of-variables Jacobians, conditional expectation/Tower rule, Lebesgue integration, Radon–Nikodym derivative, separable Hilbert spaces ($\ell^2 \cong L^2$), discrete Markov chains, and elementary Monte Carlo / rejection / MH detailed balance.
- **Chapter 09 (`M09`):** Bayes' rule, marginal likelihood / model evidence, Beta–Binomial and Dirichlet–Multinomial conjugacy, Gamma/Beta normalizers, and multivariate Gaussian marginal/conditional identities.
- **Chapter 10 (`M10`):** hidden Markov models (HMMs), linear-Gaussian state-space models (LGSSMs), and the exact discrete Kalman filter recursions.
- Everything additional — measure-theoretic Markov kernels, trace-class covariance operators, Kakutani/Feldman–Hájek Gaussian measure dichotomy, Cameron–Martin space, Fokker–Planck PDEs, 2-Wasserstein distance, Laplace-domain continuous SDE discretization, and Fisher's Identity — is bridged self-contained in **§13.0** and derived step by step in **§13.1–§13.5**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Prove the **Monte Carlo Central Limit Theorem (CLT)**, derive the **optimal Importance Sampling proposal** $q^* \propto |f|p$, prove the **SNIS asymptotic variance** and efficiency loss $N_{\mathrm{IS}}/N$, diagnose heavy-tail variance blow-up, and derive single/multivariate **Control Variates**.
2. Prove invariance of **Metropolis–Hastings (MH)** and **Gibbs sampling** via measure-theoretic transition kernels, handle **asymmetric Hastings ratios** (LogNormal proposals), implement **Albert–Chib Bayesian Probit** data augmentation, derive **Collapsed Gibbs LDA** (exact `gammaln` log-joint and conditional), and diagnose mixing pathologies in hierarchical **Seven Scientists** MCMC.
3. Prove the **non-existence of infinite-dimensional Lebesgue measure**, state and apply **Kakutani's Theorem** and the **Feldman–Hájek dichotomy**, identify the **Cameron–Martin space** with the prior RKHS, formulate **Bayes' rule in Hilbert space**, and prove dimension-independent detailed balance for **preconditioned Crank–Nicolson (pCN)** versus **Gaussian Random Walk (GRW)** collapse.
4. Derive the **Fokker–Planck PDE** for overdamped **Langevin dynamics**, state exponential **$W_2$ contraction** under strong log-concavity, derive the exact **ULA Gaussian stationary covariance bias**, formulate **MALA** and **SGLD**, and prove detailed balance for **Parallel Tempering (Replica Exchange)** swaps.
5. Discretize **continuous-time linear SDEs** exactly via Laplace transforms (contrasting exact **Ornstein–Uhlenbeck** transitions with Euler–Maruyama), derive the scalar **Innovations Kalman filter**, fix **Prediction Error Decomposition (PED)**, formulate the **Extended Kalman Filter (EKF)**, prove **resampling unbiasedness** and the **$\mathcal{O}(T)$ SISR relative-variance bound**, and prove **Fisher's Identity** for particle/EM HMM calibration.
6. Complete **Companion Labs `L15` and `L16`**, resolving all upstream bugs and errata flagged in `02_NOTATION_AND_ANNOTATIONS.md`.

---

## `13.0` Prerequisite Bridge: Detailed Balance, Hilbert Trace-Class Operators, SDEs & Fokker–Planck

### Unified Notation Bridge

`M13` pulls from five primary sources that clash on latent vs. observed variables, step-size letters, and target densities. This chapter enforces `02_NOTATION_AND_ANNOTATIONS.md` strictly:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Vectors & matrices | Column vectors $\mathbf{x}, \mathbf{z}, \mathbf{w}, \boldsymbol{\theta}$; matrices $\mathbf{A}, \mathbf{C}, \mathbf{Q}, \mathbf{R}, \boldsymbol{\Sigma}$; transpose $\top$ | `4M24`, `IIB-Notes`: `^T`, unbolded vectors |
| Logarithm & units | Natural log $\ln$ (**nats** explicitly stated) | Sources mix $\log$ and $\ln$ |
| Probabilities & MCMC target | $P(\cdot)$ (events/discrete), $p(\cdot)$ (PDFs), $\pi(\mathbf{x})$ (normalized target), $\tilde{\pi}(\mathbf{x}) = Z\pi(\mathbf{x})$ (unnormalized) | `IIB-Notes/4F7`: $\pi^*$ (normalized) vs. $\pi$ (unnormalized) |
| **Probit regression** (§13.2) | Weights $\mathbf{w}\in\mathbb{R}^D$, binary label $y_n\in\{0,1\}$, augmented latent $z_n\in\mathbb{R}$ | `4M24/L06_probit`: $\boldsymbol{\beta}, t_i, y_i$ |
| **LDA** (§13.2, `L16`) | $D_{\mathrm{doc}}$ docs, $W$ vocab, $K$ topics; $\boldsymbol{\theta}_d\sim\mathrm{Dir}(\alpha\mathbf{1}_K)$, $\boldsymbol{\phi}_k\sim\mathrm{Dir}(\beta\mathbf{1}_W)$; topic $z_{dn}$, word $w_{dn}$; counts $A_{dk}, B_{kw}$ | `MLMI/4F13/04`: $\boldsymbol{\beta}_k\sim\mathrm{Dir}(\gamma)$, $M$ vocab, $c^k_{-nd}, \tilde{c}^k_{-m}$ |
| **Seven Scientists** (§13.2, `L15`) | $x_i\sim\mathcal{N}(\mu,\sigma_i^2)$ ($i=1,\dots,7$); $\mu\sim\mathcal{N}(0,\alpha_\mu^2)$, $\sigma_i\sim\mathrm{Exp}(\beta_\sigma)$ | `comp0171`: $\alpha, \beta$ (disambiguated from LDA $\alpha,\beta$) |
| **Infinite-dim MCMC** (§13.3) | Hilbert space $\mathcal{H}$, trace-class operator $\mathcal{C}$, prior $\mu_0=\mathcal{N}(0,\mathcal{C})$, posterior $\mu^y$, potential $\Phi(u)$, pCN step $\beta_{\mathrm{pCN}}\in(0,1]$ | `4M24.tex`/`L11`: $C, \beta, I(u)$ |
| **Langevin & PT** (§13.4) | Langevin step **$\epsilon$** (or $\epsilon_k$ in SGLD); potential $U(\mathbf{x})=-\ln\tilde{\pi}(\mathbf{x})$; PT inverse temp $\beta_r\in(0,1]$ (locally scoped) | `4M24.tex`/`L12`: $\gamma$ (reserved globally for RL discount!) |
| **SSM, SDE, EKF, PF** (§13.5) | Latent state **$\mathbf{z}_t$**, observation **$\mathbf{x}_t$**; linear SDE $\dot{\mathbf{z}}=\mathbf{F}\mathbf{z}+\mathbf{L}\mathbf{W}$; discrete $\mathbf{z}_t=\mathbf{A}_t\mathbf{z}_{t-1}+\mathbf{v}_t$ ($\mathbf{Q}_t$), $\mathbf{x}_t=\mathbf{C}_t\mathbf{z}_t+\mathbf{e}_t$ ($\mathbf{R}_t$); transition $f(\mathbf{z}_t\mid\mathbf{z}_{t-1})$, emission $g(\mathbf{x}_t\mid\mathbf{z}_t)$ | `4F7_inference`, `IIB-Notes/4F7`: $x_t$/$X_n$ latent, $y_t$/$Y_n$ obs; $A,B,\Sigma_v,\Sigma_w$ / $F_n,G_n,Q_n,R_n$ |
| **Particle filter** (§13.5) | Particles $\mathbf{z}_t^{(i)}$, unnormalized weights $\tilde{w}_t^{(i)}$, normalized $w_t^{(i)}$, incremental $u_t^{(i)}$, sum $W_t=\sum_{i=1}^N \tilde{w}_t^{(i)}$ | `4F7_inference`: $w_t$ both norm & unnorm; `IIB-Notes`: $w_n^{(i)}$ unnorm |

*(Note: $\alpha$ and $\beta$ carry local domain meanings — Dirichlet hyperparameters in LDA, inverse temperature $\beta_r$ in Parallel Tempering, and acceptance probability $\alpha(\mathbf{x},\mathbf{y})$ in MH — each explicitly flagged where introduced.)*

### 1. Measure-Theoretic Markov Kernels & Reversibility

On a measurable state space $(\mathcal{X}, \mathcal{B}(\mathcal{X}))$, a **Markov transition kernel** is a map $P : \mathcal{X} \times \mathcal{B}(\mathcal{X}) \to [0,1]$ such that:
1. For every fixed $x \in \mathcal{X}$, $A \mapsto P(x, A)$ is a probability measure ($P(x, \mathcal{X}) = 1$).
2. For every fixed $A \in \mathcal{B}(\mathcal{X})$, $x \mapsto P(x, A)$ is $\mathcal{B}(\mathcal{X})$-measurable.

In continuous spaces, an MH kernel mixes a continuous move density $p(x, y)$ with a point mass (Dirac measure $\delta_x$) for rejected moves:
$$P(x, dy) = p(x, y)\,dy + r(x)\,\delta_x(dy), \qquad r(x) = 1 - \int_{\mathcal{X}} p(x, y)\,dy.$$

Let $\pi$ be a probability measure on $(\mathcal{X}, \mathcal{B}(\mathcal{X}))$ (with density $\pi(x)$ when dominated by Lebesgue measure):
- **Invariant (stationary) measure:** $\int_{\mathcal{X}} P(x, A)\,\pi(dx) = \pi(A)$ for all $A \in \mathcal{B}(\mathcal{X})$.
- **Detailed balance (reversibility):** $\pi(dx)\,P(x, dy) = \pi(dy)\,P(y, dx)$ as measures on $\mathcal{X} \times \mathcal{X}$ (for densities, $\pi(x)p(x,y) = \pi(y)p(y,x)$). Detailed balance is **sufficient** (not necessary) for $\pi$-invariance.
- **Irreducibility ($\pi$-irreducibility):** For every $x \in \mathcal{X}$ and every $A$ with $\pi(A) > 0$, there exists $n \ge 1$ such that $P^n(x, A) > 0$.
- **Aperiodicity:** The chain does not cycle deterministically through disjoint periodic subsets of $\mathcal{X}$.

Together, $\pi$-invariance, $\pi$-irreducibility, aperiodicity, and Harris recurrence guarantee the **ergodic theorem**: for any $\pi$-integrable $h$, $\frac{1}{N}\sum_{t=1}^N h(X_t) \to \mathbb{E}_\pi[h(X)]$ almost surely as $N \to \infty$, independent of initialization.

### 2. Radon–Nikodym Theorem, Equivalence & Mutual Singularity

Let $\mu$ and $\nu$ be two $\sigma$-finite measures on $(X, \Sigma)$:
- **Absolute continuity ($\mu \ll \nu$):** $\nu(A) = 0 \implies \mu(A) = 0$ for every $A \in \Sigma$.
- **Equivalence ($\mu \sim \nu$):** $\mu \ll \nu$ and $\nu \ll \mu$ (they share identical null sets).
- **Mutual singularity ($\mu \perp \nu$):** There exist disjoint measurable sets $A, B \in \Sigma$ with $A \cup B = X$ such that $\mu(A) = 0$ and $\nu(B) = 0$ (they live on completely disjoint supports).

**Radon–Nikodym Theorem:** If $\mu \ll \nu$ (with $\mu, \nu$ $\sigma$-finite), there exists a $\nu$-almost-everywhere unique measurable function $L = \frac{d\mu}{d\nu} : X \to [0, \infty)$ such that
$$\mu(A) = \int_A L(x)\,\nu(dx) \quad \forall A \in \Sigma, \qquad \mathbb{E}_\mu[F] = \int_X F(x)\,L(x)\,\nu(dx).$$
For probability measures, $L \ge 0$ and $\int_X L\,d\nu = 1$. Every ordinary PDF on $\mathbb{R}^d$ is simply the Radon–Nikodym derivative $p(x) = \frac{dP}{d\lambda_d}(x)$ with respect to Lebesgue measure $\lambda_d$.

### 3. Separable Hilbert Spaces & Trace-Class Operators

A **Hilbert space** $(\mathcal{H}, \langle \cdot, \cdot \rangle_{\mathcal{H}})$ is a complete inner-product space (recall `M02`). If $\mathcal{H}$ has a countable complete orthonormal basis $\{e_k\}_{k=1}^\infty$, every $u \in \mathcal{H}$ admits the expansion $u = \sum_{k=1}^\infty \langle u, e_k \rangle_{\mathcal{H}}\,e_k$ and satisfies **Parseval's identity** $\|u\|_{\mathcal{H}}^2 = \sum_{k=1}^\infty |\langle u, e_k \rangle_{\mathcal{H}}|^2$. This establishes the isometric isomorphism $\ell^2 \cong L^2(\Omega)$: a square-integrable function $u$ is uniquely represented by its $\ell^2$ Fourier/eigenbasis coordinates $c_k = \langle u, e_k \rangle_{\mathcal{H}}$.

A bounded, self-adjoint, positive semi-definite linear operator $\mathcal{C} : \mathcal{H} \to \mathcal{H}$ is **trace class** if
$$\mathrm{Tr}(\mathcal{C}) \equiv \sum_{k=1}^\infty \langle e_k, \mathcal{C} e_k \rangle_{\mathcal{H}} < \infty.$$
For a centered random element $u \in \mathcal{H}$ with covariance function $c(s, s') = \mathbb{E}[u(s)u(s')]$ and integral covariance operator $(\mathcal{C}e_k)(s) = \int_\Omega c(s, s') e_k(s')\,ds'$, Fubini's theorem gives
$$\langle e_k, \mathcal{C} e_k \rangle_{\mathcal{H}} = \mathbb{E}\!\left[\langle e_k, u \rangle_{\mathcal{H}}^2\right] = \lambda_k,$$
so $\mathrm{Tr}(\mathcal{C}) = \sum_{k=1}^\infty \lambda_k = \mathbb{E}[\|u\|_{\mathcal{H}}^2] < \infty$ guarantees that draws from $\mathcal{N}(0, \mathcal{C})$ lie in $\mathcal{H}$ almost surely.

### 4. Brownian Motion, Itô SDEs, Fokker–Planck PDE & 2-Wasserstein Distance

- **Continuous-time white noise & Brownian motion:** White noise $W(t)$ is a generalized zero-mean process with formal autocorrelation $R_{WW}(\tau) = \mathbb{E}[W(t)W(t+\tau)] = \sigma_W^2\delta(\tau)$ (infinite instantaneous variance). Its integral $B(t) = \int_0^t W(\tau)\,d\tau$ is scaled **Brownian motion** with independent Gaussian increments $B(t+\Delta t) - B(t) \sim \mathcal{N}(0, \sigma_W^2\Delta t)$ (standard Brownian motion has $\sigma_W^2 = 1$).
- **Itô SDE & Fokker–Planck PDE:** A $d$-dimensional Itô SDE with drift $\mathbf{b}(\mathbf{x})$ and isotropic diffusion coefficient $\sigma > 0$,
  $$d\mathbf{X}_t = \mathbf{b}(\mathbf{X}_t)\,dt + \sigma\,d\mathbf{B}_t,$$
  evolves its marginal density $\rho_t(\mathbf{x})$ according to the **Fokker–Planck (Kolmogorov forward) PDE**:
  $$\frac{\partial \rho_t}{\partial t} = -\nabla \cdot \big(\rho_t \mathbf{b}\big) + \frac{\sigma^2}{2}\Delta \rho_t,$$
  where $\nabla\cdot\mathbf{v} = \sum_{j=1}^d \partial_{x_j} v_j$ is the divergence and $\Delta \rho = \sum_{j=1}^d \partial_{x_j}^2 \rho$ is the Laplacian. *(Note the minus sign on the drift divergence — checked in §13.4 to resolve `E-P0-14`!)*
- **Matrix exponential & Laplace transform:** For $\mathbf{F} \in \mathbb{R}^{K\times K}$, $e^{\mathbf{F}t} = \sum_{m=0}^\infty \frac{(\mathbf{F}t)^m}{m!}$ has unilateral Laplace transform $\mathcal{L}\{e^{\mathbf{F}t}\}(s) = (s\mathbf{I} - \mathbf{F})^{-1}$ for $\operatorname{Re}(s)$ exceeding all eigenvalues of $\mathbf{F}$.
- **2-Wasserstein distance ($W_2$):** For two probability measures $\rho, \pi$ on $\mathbb{R}^d$ with finite second moments,
  $$W_2(\rho, \pi) = \left(\inf_{\Gamma \in \Pi(\rho, \pi)} \int_{\mathbb{R}^d \times \mathbb{R}^d} \|\mathbf{x} - \mathbf{y}\|_2^2\,d\Gamma(\mathbf{x}, \mathbf{y})\right)^{1/2},$$
  where $\Pi(\rho, \pi)$ is the set of all couplings (joint measures) with marginals $\rho$ and $\pi$. Convergence in $W_2$ implies convergence in both distribution and second moments.

---

## `13.1` MC CLT Proof, Optimal IS, SNIS Asymptotic Variance & Control Variates

### 13.1.1 Standard Monte Carlo Integration & MGF Proof of the CLT

Suppose we wish to evaluate the expectation
$$I = \mathbb{E}_p[f(\mathbf{X})] = \int_{\mathcal{X}} f(\mathbf{x})\,p(\mathbf{x})\,d\mathbf{x}.$$
Drawing i.i.d. samples $\mathbf{X}^{(1)}, \dots, \mathbf{X}^{(N)} \stackrel{\text{i.i.d.}}{\sim} p$, the **ordinary Monte Carlo (MC) estimator** is
$$\hat{I}_N = \frac{1}{N}\sum_{n=1}^N f(\mathbf{X}^{(n)}).$$
It is **unbiased** ($\mathbb{E}[\hat{I}_N] = I$) and has exact variance $\mathrm{Var}[\hat{I}_N] = \frac{\sigma_f^2}{N}$, where $\sigma_f^2 = \mathrm{Var}_p[f(\mathbf{X})] < \infty$. Crucially, the root-mean-square error $\sigma_f / \sqrt{N}$ is **independent of the ambient dimension $d$** — unlike tensor-product quadrature grids, whose cost scales exponentially as $\mathcal{O}(m^d)$.

**Theorem 13.1 (Monte Carlo Central Limit Theorem).** *Assume $\mathbf{X}^{(n)} \stackrel{\text{i.i.d.}}{\sim} p$ with finite variance $0 < \sigma_f^2 < \infty$ (and, for the MGF proof below, a finite MGF in a neighborhood of $0$). Then as $N \to \infty$,*
$$\sqrt{N}\,(\hat{I}_N - I) \xrightarrow{\;d\;} \mathcal{N}(0, \sigma_f^2), \qquad \text{i.e.,} \qquad \hat{I}_N \;\stackrel{\text{approx.}}{\sim}\; \mathcal{N}\!\left(I,\; \frac{\sigma_f^2}{N}\right).$$

*Proof (MGF method; general finite-variance case uses characteristic functions).*
Standardize each summand via $\tilde{f}(\mathbf{x}) = \frac{f(\mathbf{x}) - I}{\sigma_f}$, so $\mathbb{E}[\tilde{f}(\mathbf{X})] = 0$ and $\mathbb{E}[\tilde{f}(\mathbf{X})^2] = 1$. Let $S_N = \sum_{n=1}^N \tilde{f}(\mathbf{X}^{(n)})$ and $Z_N = S_N / \sqrt{N} = \sqrt{N}(\hat{I}_N - I)/\sigma_f$. By independence and identical distribution, the moment generating function (MGF) of $Z_N$ is
$$M_{Z_N}(t) = \mathbb{E}\!\left[\exp\!\left(\frac{t}{\sqrt{N}}\sum_{n=1}^N \tilde{f}(\mathbf{X}^{(n)})\right)\right] = \prod_{n=1}^N \mathbb{E}\!\left[\exp\!\left(\frac{t}{\sqrt{N}}\tilde{f}(\mathbf{X}^{(n)})\right)\right] = \left(\mathbb{E}\!\left[\exp\!\left(\frac{t}{\sqrt{N}}\tilde{f}(\mathbf{X})\right)\right]\right)^N.$$
Expanding the exponential in a Taylor series around $0$ yields
$$\exp\!\left(\frac{t}{\sqrt{N}}\tilde{f}(\mathbf{X})\right) = 1 + \frac{t}{\sqrt{N}}\tilde{f}(\mathbf{X}) + \frac{t^2}{2N}\tilde{f}(\mathbf{X})^2 + \mathcal{O}(N^{-3/2}).$$
*(Note: `4M24.tex` L49 writes $\mathcal{O}(N^{-2})$ instead of $\mathcal{O}(N^{-3/2})$ for the cubic term; taking the expectation makes the $N^{-3/2}$ term $\frac{t^3}{6N^{3/2}}\mathbb{E}[\tilde{f}^3] = o(N^{-1})$, which still vanishes upon raising to the $N$-th power!)* Taking expectations and using $\mathbb{E}[\tilde{f}]=0$, $\mathbb{E}[\tilde{f}^2]=1$:
$$M_{Z_N}(t) = \left(1 + \frac{t^2}{2N} + o(N^{-1})\right)^N.$$
Taking logs and using $\ln(1+u) = u + o(u)$ as $u \to 0$:
$$\ln M_{Z_N}(t) = N\left(\frac{t^2}{2N} + o(N^{-1})\right) = \frac{t^2}{2} + o(1) \xrightarrow{N\to\infty} \frac{t^2}{2}.$$
Hence $M_{Z_N}(t) \to \exp(t^2/2)$, the MGF of $\mathcal{N}(0,1)$. By Lévy's continuity theorem (or uniqueness of MGFs), $Z_N \xrightarrow{d} \mathcal{N}(0,1)$, so $\sqrt{N}(\hat{I}_N - I) \xrightarrow{d} \mathcal{N}(0, \sigma_f^2)$. $\square$

#### Worked Example 13.1 — Exact MC CLT Benchmarks (`4M24/L01`)
Integrate $f(x) = e^{-x}$ against $p(x) = \mathrm{Uniform}(0,1)$:
- Exact integral: $A = \int_0^1 e^{-x}\,dx = 1 - e^{-1} = \mathbf{0.632121}$.
- Exact second moment: $\mathbb{E}[f^2] = \int_0^1 e^{-2x}\,dx = \frac{1}{2}(1 - e^{-2}) = 0.432332$.
- Exact variance:
  $$\sigma_f^2 = \frac{1 - e^{-2}}{2} - (1 - e^{-1})^2 = -\frac{1}{2} + \frac{2}{e} - \frac{3}{2e^2} = \mathbf{0.032756}, \qquad \sigma_f = \mathbf{0.180986}.$$
- Standard error decay $\sigma_f/\sqrt{N}$:
  - $N = 10$: $\mathrm{Var} = 0.003276$, $\mathrm{SE} = 0.057233$
  - $N = 50$: $\mathrm{Var} = 0.000655$, $\mathrm{SE} = 0.025595$
  - $N = 100$: $\mathrm{Var} = 0.000328$, $\mathrm{SE} = 0.018099$
  - $N = 1000$: $\mathrm{Var} = 0.000033$, $\mathrm{SE} = 0.005723$

*(To cut the standard error by $10\times$, you need $100\times$ as many samples.)*

---

### 13.1.2 Importance Sampling (IS) & Optimal Proposal Derivation

When direct sampling from $p$ is impossible or places negligible mass where $|f(\mathbf{x})|$ is large (e.g., rare events), introduce a **proposal density** $q(\mathbf{x})$ satisfying the support condition $\operatorname{supp}(f\cdot p) \subseteq \operatorname{supp}(q)$ (i.e., $q(\mathbf{x}) > 0$ whenever $f(\mathbf{x})p(\mathbf{x}) \neq 0$). Then:
$$I = \int_{\mathcal{X}} f(\mathbf{x})\,p(\mathbf{x})\,d\mathbf{x} = \int_{\mathcal{X}} f(\mathbf{x})\,\frac{p(\mathbf{x})}{q(\mathbf{x})}\,q(\mathbf{x})\,d\mathbf{x} = \mathbb{E}_q\!\big[f(\mathbf{X})\,w(\mathbf{X})\big],$$
where $w(\mathbf{x}) = \frac{p(\mathbf{x})}{q(\mathbf{x})}$ is the **importance weight**. Given $\mathbf{X}^{(1)}, \dots, \mathbf{X}^{(N)} \stackrel{\text{i.i.d.}}{\sim} q$, the **unnormalized IS estimator** is
$$\hat{I}_N^{\mathrm{IS}} = \frac{1}{N}\sum_{n=1}^N f(\mathbf{X}^{(n)})\,\frac{p(\mathbf{X}^{(n)})}{q(\mathbf{X}^{(n)})}.$$
It is strictly **unbiased** ($\mathbb{E}_q[\hat{I}_N^{\mathrm{IS}}] = I$), with per-sample variance
$$\sigma_{\mathrm{IS}}^2 = \mathbb{E}_q\!\left[f(\mathbf{X})^2 \frac{p(\mathbf{X})^2}{q(\mathbf{X})^2}\right] - I^2 = \int_{\mathcal{X}} \frac{f(\mathbf{x})^2 p(\mathbf{x})^2}{q(\mathbf{x})}\,d\mathbf{x} - I^2.$$
Comparing against crude MC gives the variance reduction $\sigma_f^2 - \sigma_{\mathrm{IS}}^2 = \int f^2 p\,dx - \int f^2 p^2/q\,dx$.

**Theorem 13.2 (Optimal IS Proposal).** *Among all densities $q$ covering $\operatorname{supp}(f\cdot p)$, the variance $\sigma_{\mathrm{IS}}^2$ is uniquely minimized by*
$$q^*(\mathbf{x}) = \frac{|f(\mathbf{x})|\,p(\mathbf{x})}{Z_*}, \qquad Z_* = \int_{\mathcal{X}} |f(\mathbf{x})|\,p(\mathbf{x})\,d\mathbf{x},$$
*achieving $\sigma_{\mathrm{IS}}^2 = Z_*^2 - I^2$. When $f(\mathbf{x}) \ge 0$ everywhere (e.g., indicator functions or probabilities), $Z_* = I$ and $\sigma_{\mathrm{IS}}^2 = 0$ identically.*

*Proof.* By the Cauchy–Schwarz inequality (equivalently Jensen's inequality on $\phi(t) = t^2$),
$$\int \frac{f(\mathbf{x})^2 p(\mathbf{x})^2}{q(\mathbf{x})}\,d\mathbf{x} = \left(\int q(\mathbf{x})\,d\mathbf{x}\right)\!\left(\int \frac{f(\mathbf{x})^2 p(\mathbf{x})^2}{q(\mathbf{x})}\,d\mathbf{x}\right) \ge \left(\int \sqrt{q(\mathbf{x})}\,\frac{|f(\mathbf{x})|\,p(\mathbf{x})}{\sqrt{q(\mathbf{x})}}\,d\mathbf{x}\right)^2 = \left(\int |f(\mathbf{x})|\,p(\mathbf{x})\,d\mathbf{x}\right)^2 = Z_*^2.$$
Equality holds if and only if $\frac{|f(\mathbf{x})|p(\mathbf{x})}{\sqrt{q(\mathbf{x})}} \propto \sqrt{q(\mathbf{x})}$, i.e., $q(\mathbf{x}) \propto |f(\mathbf{x})|p(\mathbf{x})$. Normalizing yields $q^*$. $\square$

*(Note: $q^*$ requires knowing the integral $Z_*$ we sought to compute, so it is an ideal design target — make $q(\mathbf{x})$ roughly proportional to $|f(\mathbf{x})|p(\mathbf{x})$ with **heavier tails** than $|f|p$ so the ratio $p(\mathbf{x})/q(\mathbf{x})$ remains bounded!)*

#### Worked Example 13.2 — Rare-Event IS & The Heavy-Tail Trap (`4M24/L02`)
Estimate $I = P(T \ge 25) = \mathbb{E}_p[\mathbb{I}_{\{T \ge 25\}}]$ for $T \sim \mathrm{Exp}(1)$ ($p(x) = e^{-x}\mathbb{I}_{\{x \ge 0\}}$). Exact answer: $I = e^{-25} = \mathbf{1.388794 \times 10^{-11}}$.
1. **Crude MC:** Bernoulli variance is $I(1-I) \approx 1.388794 \times 10^{-11}$, giving relative standard error $\frac{\sqrt{\mathrm{Var}[\hat{I}_N]}}{I} = \frac{\sqrt{(1-I)/I}}{\sqrt{N}} \approx \frac{268{,}337}{\sqrt{N}}$. Collecting even *one* hit takes $1/I = e^{25} \approx 7.2 \times 10^{10}$ draws!
2. **Shifted Gaussian proposal $q_{\mathcal{N}}(x) = \mathcal{N}(25, 1)$ (used in `4M24/L02`):** Although unbiased, let $u = x - 25 \ge 0$. The second-moment integrand is
   $$\frac{p(x)^2}{q_{\mathcal{N}}(x)} = \sqrt{2\pi}\,\exp\!\left(-2(25+u) + \frac{u^2}{2}\right) = \sqrt{2\pi}\,\exp\!\left(\frac{u^2}{2} - 2u - 50\right).$$
   Its log value equals $-49.08$ at $u=0$, dips to $-51.08$ at $u=2$, then **explodes** to $-19.08$ at $u=10$ and $+110.92$ at $u=20$! Hence **$\mathbb{E}_{q_{\mathcal{N}}}[(fw)^2] = +\infty$** — the Gaussian proposal has lighter tails than $\mathrm{Exp}(1)$, violating CLT finite-variance guarantees (even though $N=2000$ typical draws stay near $u \in [0, 3.5]$ and happened to give $1.3510 \times 10^{-11}$ in one seeded run, $-2.72\%$ error).
3. **Shifted Exponential proposal $q_\lambda(x) = \lambda e^{-\lambda(x-25)}\mathbb{I}_{\{x \ge 25\}}$:**
   $$\mathbb{E}_{q_\lambda}\!\left[(fw)^2\right] = \int_{25}^\infty \frac{e^{-2x}}{\lambda e^{-\lambda(x-25)}}\,dx = \frac{e^{-50}}{\lambda}\int_0^\infty e^{-(2-\lambda)u}\,du = \frac{e^{-50}}{\lambda(2-\lambda)} \quad (0 < \lambda < 2).$$
   - At $\lambda = 0.5$ (heavier tail than target): $\mathrm{Var} = \frac{e^{-50}}{3} = \mathbf{6.429 \times 10^{-23}}$, relative SE $= \frac{1}{\sqrt{3N}} = \frac{0.577350}{\sqrt{N}}$ (strictly finite variance; $N=2000$ seeded run gave $1.3728 \times 10^{-11}$, $-1.15\%$ error).
   - At $\lambda = 1.0$: $q_1(x) = e^{-(x-25)}\mathbb{I}_{\{x\ge 25\}} = q^*(x)$ achieves **exact zero variance** ($\mathrm{Var} = 0$, every sample returns $e^{-25}$).

---

### 13.1.3 Self-Normalized Importance Sampling (SNIS) & Asymptotic Variance Proof

In Bayesian inference, we only know the **unnormalized** target $\tilde{\pi}(\mathbf{x}) = Z\,\pi(\mathbf{x})$ (where $Z = \int \tilde{\pi}(\mathbf{x})\,d\mathbf{x}$ is the intractable marginal likelihood). Define unnormalized weights $\tilde{w}(\mathbf{x}) = \tilde{\pi}(\mathbf{x}) / q(\mathbf{x}) = Z\,w^*(\mathbf{x})$, where $w^*(\mathbf{x}) = \pi(\mathbf{x})/q(\mathbf{x})$ satisfies $\mathbb{E}_q[w^*(\mathbf{X})] = 1$.

The **marginal likelihood estimator** is $\hat{Z}_N = \frac{1}{N}\sum_{n=1}^N \tilde{w}(\mathbf{X}^{(n)})$ (unbiased for $Z$). The **SNIS estimator** replaces the unknown $Z$ with $\hat{Z}_N$:
$$\hat{I}_N^{\mathrm{SNIS}} = \frac{\sum_{n=1}^N h(\mathbf{X}^{(n)})\,\tilde{w}(\mathbf{X}^{(n)})}{\sum_{n=1}^N \tilde{w}(\mathbf{X}^{(n)})} = \sum_{n=1}^N w^{(n)}\,h(\mathbf{X}^{(n)}), \qquad w^{(n)} = \frac{\tilde{w}(\mathbf{X}^{(n)})}{\sum_{j=1}^N \tilde{w}(\mathbf{X}^{(j)})}.$$
Because it is a ratio of correlated random sums, $\hat{I}_N^{\mathrm{SNIS}}$ is **biased for finite $N$** (with $\mathcal{O}(1/N)$ bias), yet **consistent** and **asymptotically unbiased**.

**Theorem 13.3 (SNIS Central Limit Theorem & Efficiency Loss).** *Let $I = \mathbb{E}_\pi[h(\mathbf{X})]$ and assume $\sigma_{\mathrm{SNIS}}^2 \equiv \mathbb{E}_q\!\big[(h(\mathbf{X}) - I)^2 w^*(\mathbf{X})^2\big] < \infty$. Then as $N \to \infty$,*
$$\sqrt{N}\big(\hat{I}_N^{\mathrm{SNIS}} - I\big) \xrightarrow{\;d\;} \mathcal{N}\big(0,\; \sigma_{\mathrm{SNIS}}^2\big), \qquad \sigma_{\mathrm{SNIS}}^2 = \mathbb{E}_\pi\!\big[(h(\mathbf{X}) - I)^2 w^*(\mathbf{X})\big].$$

*Proof (`IIB-Notes/4F7-notes`).* Cancel $Z$ between numerator and denominator and write $\hat{I}_N^{\mathrm{SNIS}} = S_1 / S_2$, where
$$S_1 = \frac{1}{N}\sum_{n=1}^N h(\mathbf{X}^{(n)})\,w^*(\mathbf{X}^{(n)}), \qquad S_2 = \frac{1}{N}\sum_{n=1}^N w^*(\mathbf{X}^{(n)}).$$
Their expectations under $q$ are $s_1 = \mathbb{E}_q[S_1] = \mathbb{E}_\pi[h] = I$ and $s_2 = \mathbb{E}_q[S_2] = 1$. Rearranging the error:
$$\sqrt{N}\!\left(\frac{S_1}{S_2} - s_1\right) = \frac{1}{S_2}\cdot\frac{1}{\sqrt{N}}\sum_{n=1}^N \big(h(\mathbf{X}^{(n)}) - s_1\big)\,w^*(\mathbf{X}^{(n)}).$$
Each summand $Y_n = (h(\mathbf{X}^{(n)}) - s_1)w^*(\mathbf{X}^{(n)})$ is i.i.d. with zero mean ($\mathbb{E}_q[Y_n] = \mathbb{E}_\pi[h(\mathbf{X}) - s_1] = 0$) and variance
$$\mathrm{Var}_q[Y_n] = \mathbb{E}_q\!\big[(h(\mathbf{X}) - s_1)^2 w^*(\mathbf{X})^2\big] = \int_{\mathcal{X}} (h(\mathbf{x}) - s_1)^2 \frac{\pi(\mathbf{x})}{q(\mathbf{x})}\,\pi(\mathbf{x})\,d\mathbf{x} = \mathbb{E}_\pi\!\big[(h(\mathbf{X}) - s_1)^2 w^*(\mathbf{X})\big] = \sigma_{\mathrm{SNIS}}^2.$$
By the CLT, $\frac{1}{\sqrt{N}}\sum_{n=1}^N Y_n \xrightarrow{d} \mathcal{N}(0, \sigma_{\mathrm{SNIS}}^2)$. By the weak LLN, $S_2 \xrightarrow{P} 1$. Slutsky's theorem yields $\sqrt{N}(S_1/S_2 - s_1) \xrightarrow{d} \mathcal{N}(0, \sigma_{\mathrm{SNIS}}^2)$. $\square$

Equating SNIS variance $\sigma_{\mathrm{SNIS}}^2 / N_{\mathrm{IS}}$ to exact MC variance $\sigma_0^2 / N$ (where $\sigma_0^2 = \mathrm{Var}_\pi[h]$) gives the **sample-size inflation factor**:
$$\frac{N_{\mathrm{IS}}}{N} = \frac{\sigma_{\mathrm{SNIS}}^2}{\sigma_0^2}.$$
In practice, one monitors weight collapse using the **Effective Sample Size (ESS)**:
$$\mathrm{ESS} = \frac{1}{\sum_{n=1}^N (w^{(n)})^2} \in [1, N],$$
and computes normalized weights stably in natural-log space via **log-sum-exp** (recall Ch. 10 §10.0):
$$\ln w^{(n)} = \ln \tilde{w}^{(n)} - \operatorname{lse}\!\left(\ln \tilde{w}^{(1)}, \dots, \ln \tilde{w}^{(N)}\right), \qquad \ln \hat{Z}_N = \operatorname{lse}\!\left(\ln \tilde{w}^{(1)}, \dots, \ln \tilde{w}^{(N)}\right) - \ln N.$$

#### Worked Example 13.3 — Bent-Coins SNIS & Exact Beta Check (`comp0171`)
Given $n = 21$ coin flips (`[1,0,0,1,1,0,1,0,0,1,1,1,0,1,1,1,0,0,1,1,1]`: $k=13$ heads, $n-k=8$ tails) and prior $\mu \sim \mathrm{Uniform}(0,1) = \mathrm{Beta}(1,1)$:
- **Exact posterior:** $\mu \mid \mathbf{x} \sim \mathrm{Beta}(14, 9)$, giving $\mathbb{E}[\mu \mid \mathbf{x}] = \frac{14}{23} = \mathbf{0.608696}$, $\sigma_0^2 = \mathrm{Var}[\mu \mid \mathbf{x}] = \frac{14 \cdot 9}{23^2 \cdot 24} = \mathbf{0.009924}$, and exact marginal likelihood
  $$Z = B(14, 9) = \frac{13!\,8!}{22!} = \frac{1}{22\binom{21}{13}} = \mathbf{2.233748 \times 10^{-7}} \quad (\ln Z = \mathbf{-15.314415}\text{ nats}).$$
- Exact tail/interval probabilities (via fine Simpson quadrature): $P(\mu < 0.4) = \mathbf{0.021466}$, $P(\mu > 0.6) = \mathbf{0.545954}$, $P(0.25 < \mu < 0.75) = \mathbf{0.925268}$.
- **SNIS with $q = \mathrm{Uniform}(0,1)$, $N = 5000$ (seeded):** $\hat{\mathbb{E}}[\mu] = \mathbf{0.608479}$, $\hat{Z}_{5000} = \mathbf{2.274369 \times 10^{-7}}$, $\mathrm{ESS} = \mathbf{1813.6}$ ($36.3\%$ efficiency).
- **Exact asymptotic efficiency loss:** $\sigma_{\mathrm{SNIS}}^2 = \int_0^1 (\mu - \frac{14}{23})^2\,\pi(\mu)^2\,d\mu = \mathbf{0.014816}$, so $\frac{N_{\mathrm{IS}}}{N} = \frac{0.014816}{0.009924} = \mathbf{1.4929}$ (SNIS needs $\approx 1.49\times$ as many draws as exact i.i.d. sampling from $\mathrm{Beta}(14,9)$).

---

### 13.1.4 Control Variates (Single & Multivariate)

Let $g(\mathbf{x})$ be an auxiliary function correlated with $f(\mathbf{x})$ whose exact expectation $\mu_g = \mathbb{E}_p[g(\mathbf{X})]$ is **known analytically**. For any scalar $c \in \mathbb{R}$, the **control-variate estimator**
$$\hat{E}_f^c = \hat{E}_f + c\big(\hat{E}_g - \mu_g\big) = \frac{1}{N}\sum_{n=1}^N \Big(f(\mathbf{X}^{(n)}) + c\big(g(\mathbf{X}^{(n)}) - \mu_g\big)\Big)$$
remains strictly **unbiased** ($\mathbb{E}[\hat{E}_f^c] = \mathbb{E}[f]$). Its variance is a quadratic in $c$:
$$\mathrm{Var}[\hat{E}_f^c] = \mathrm{Var}[\hat{E}_f] + 2c\,\mathrm{Cov}(\hat{E}_f, \hat{E}_g) + c^2\,\mathrm{Var}[\hat{E}_g].$$
Setting $\frac{\partial}{\partial c}\mathrm{Var}[\hat{E}_f^c] = 0$ yields the unique variance-minimizing coefficient:
$$c^* = -\frac{\mathrm{Cov}(f, g)}{\mathrm{Var}[g]}, \qquad \mathrm{Var}[\hat{E}_f^{c^*}] = \mathrm{Var}[\hat{E}_f]\big(1 - \rho_{fg}^2\big),$$
where $\rho_{fg} = \frac{\mathrm{Cov}(f,g)}{\sigma_f\sigma_g}$ is the Pearson correlation.

For $m$ control variates $\mathbf{g}(\mathbf{x}) = (g_1(\mathbf{x}), \dots, g_m(\mathbf{x}))^\top$ with known mean $\boldsymbol{\mu}_g$, covariance matrix $\mathbf{C}_{gg} = \mathrm{Cov}[\mathbf{g}(\mathbf{X})] \succ 0$, and cross-covariance vector $\mathbf{b} = \mathrm{Cov}[f(\mathbf{X}), \mathbf{g}(\mathbf{X})]$, setting $\nabla_{\mathbf{c}}\mathrm{Var}[\hat{E}_f + \mathbf{c}^\top(\hat{\mathbf{E}}_g - \boldsymbol{\mu}_g)] = 2\mathbf{b} + 2\mathbf{C}_{gg}\mathbf{c} = \mathbf{0}$ yields:
$$\mathbf{c}^* = -\mathbf{C}_{gg}^{-1}\mathbf{b}, \qquad \mathrm{Var}[\hat{E}_f^{\mathbf{c}^*}] = \mathrm{Var}[\hat{E}_f] - \frac{\mathbf{b}^\top \mathbf{C}_{gg}^{-1}\mathbf{b}}{N}.$$

#### Worked Example 13.4 — Control Variate Speedup on $\int_0^1 e^{-x}\,dx$
Take $g(x) = x$ on $\mathrm{Uniform}(0,1)$: $\mu_g = \frac{1}{2}$, $\mathrm{Var}[g] = \frac{1}{12}$.
- $\mathbb{E}[fg] = \int_0^1 x e^{-x}\,dx = 1 - 2e^{-1} = 0.264241$.
- $\mathrm{Cov}(f, g) = (1 - 2e^{-1}) - \frac{1}{2}(1 - e^{-1}) = \frac{1}{2} - \frac{3}{2}e^{-1} = \mathbf{-0.051819}$.
- Optimal coefficient: $c^* = -12\,\mathrm{Cov}(f, g) = 18e^{-1} - 6 = \mathbf{0.621830}$.
- Correlation: $\rho_{fg} = \mathbf{-0.991827}$, giving $\mathrm{Var}[\hat{E}_f^{c^*}] / N = \mathbf{0.000533}/N$ — a **$98.37\%$ variance reduction** (**$61.43\times$ fewer samples** for identical standard error!).

---

## `13.2` Finite/Continuous MH, Gibbs (Bivariate & Albert–Chib Probit), Collapsed Gibbs (LDA) & Seven Scientists

### 13.2.1 Measure-Theoretic Metropolis–Hastings (MH)

Given an unnormalized target density $\tilde{\pi}(\mathbf{x}) = Z\pi(\mathbf{x})$ and a proposal transition density $q(\mathbf{y} \mid \mathbf{x})$ (note `4M24.tex` writes $q(x, y) \equiv q(y \mid x)$), the **Metropolis–Hastings acceptance probability** is
$$\alpha(\mathbf{x}, \mathbf{y}) = \min\!\left(1,\; \frac{\tilde{\pi}(\mathbf{y})\,q(\mathbf{x} \mid \mathbf{y})}{\tilde{\pi}(\mathbf{x})\,q(\mathbf{y} \mid \mathbf{x})}\right) = \min\!\left(1,\; \exp\!\big(\ln\tilde{\pi}(\mathbf{y}) - \ln\tilde{\pi}(\mathbf{x}) + \ln q(\mathbf{x} \mid \mathbf{y}) - \ln q(\mathbf{y} \mid \mathbf{x})\big)\right).$$
*(Note: the normalization constant $Z$ cancels! Always compute $\alpha$ in natural-log space to avoid overflow/underflow. Fix for `4M24/L05` Cell 3: do not omit $\min(1, \cdot)$.)*

The resulting MH transition kernel is
$$P_{\mathrm{MH}}(\mathbf{x}, d\mathbf{y}) = \underbrace{q(\mathbf{y} \mid \mathbf{x})\,\alpha(\mathbf{x}, \mathbf{y})}_{p_{\mathrm{MH}}(\mathbf{x}, \mathbf{y})}\,d\mathbf{y} + r(\mathbf{x})\,\delta_{\mathbf{x}}(d\mathbf{y}), \qquad r(\mathbf{x}) = 1 - \int_{\mathcal{X}} q(\mathbf{y} \mid \mathbf{x})\,\alpha(\mathbf{x}, \mathbf{y})\,d\mathbf{y}.$$

**Theorem 13.4 (Detailed Balance & $\pi$-Invariance of MH).** *For any proposal $q$ with positive support matching $\pi$, $P_{\mathrm{MH}}$ satisfies detailed balance with respect to $\pi$, and therefore leaves $\pi$ invariant.*

*Proof.* First check pointwise detailed balance for the off-diagonal density $p_{\mathrm{MH}}(\mathbf{x}, \mathbf{y}) = q(\mathbf{y}\mid\mathbf{x})\alpha(\mathbf{x},\mathbf{y})$:
$$\pi(\mathbf{x})\,q(\mathbf{y}\mid\mathbf{x})\,\alpha(\mathbf{x},\mathbf{y}) = \min\!\Big(\pi(\mathbf{x})\,q(\mathbf{y}\mid\mathbf{x}),\; \pi(\mathbf{y})\,q(\mathbf{x}\mid\mathbf{y})\Big),$$
which is manifestly symmetric in $(\mathbf{x}, \mathbf{y})$, so $\pi(\mathbf{x})p_{\mathrm{MH}}(\mathbf{x},\mathbf{y}) = \pi(\mathbf{y})p_{\mathrm{MH}}(\mathbf{y},\mathbf{x})$. Now integrate $P_{\mathrm{MH}}(\mathbf{x}, A)\pi(\mathbf{x})$ for any measurable set $A \in \mathcal{B}(\mathcal{X})$:
$$\begin{aligned}
\int_{\mathcal{X}} P_{\mathrm{MH}}(\mathbf{x}, A)\,\pi(\mathbf{x})\,d\mathbf{x}
&= \int_{\mathcal{X}} \left[\int_A p_{\mathrm{MH}}(\mathbf{x}, \mathbf{y})\,d\mathbf{y}\right]\pi(\mathbf{x})\,d\mathbf{x} + \int_{\mathcal{X}} r(\mathbf{x})\,\delta_{\mathbf{x}}(A)\,\pi(\mathbf{x})\,d\mathbf{x} \\
&= \int_A \left[\int_{\mathcal{X}} \pi(\mathbf{y})\,p_{\mathrm{MH}}(\mathbf{y}, \mathbf{x})\,d\mathbf{x}\right] d\mathbf{y} + \int_A r(\mathbf{y})\,\pi(\mathbf{y})\,d\mathbf{y} \\
&= \int_A \big(1 - r(\mathbf{y})\big)\,\pi(\mathbf{y})\,d\mathbf{y} + \int_A r(\mathbf{y})\,\pi(\mathbf{y})\,d\mathbf{y} = \int_A \pi(\mathbf{y})\,d\mathbf{y} = \pi(A).
\end{aligned}$$
Thus $\pi P_{\mathrm{MH}} = \pi$. $\square$

- **Symmetric Metropolis special case:** When $q(\mathbf{x} \mid \mathbf{y}) = q(\mathbf{y} \mid \mathbf{x})$ (e.g., Gaussian random walk $\mathbf{y} \sim \mathcal{N}(\mathbf{x}, \sigma^2\mathbf{I})$), the proposal ratio cancels and $\alpha(\mathbf{x}, \mathbf{y}) = \min(1, \tilde{\pi}(\mathbf{y})/\tilde{\pi}(\mathbf{x}))$.
- **Asymmetric LogNormal Hastings ratio:** For a positive parameter $\sigma > 0$, proposing $\ln \sigma' \sim \mathcal{N}(\ln \sigma, s^2)$ gives density $q(\sigma' \mid \sigma) = \frac{1}{\sigma' s\sqrt{2\pi}}\exp\!\big(-\frac{(\ln\sigma' - \ln\sigma)^2}{2s^2}\big)$. The Gaussian exponential is symmetric in $(\ln\sigma, \ln\sigma')$, leaving the **non-unit Hastings factor**:
  $$\frac{q(\sigma \mid \sigma')}{q(\sigma' \mid \sigma)} = \frac{\sigma'}{\sigma}, \qquad \ln\frac{q(\sigma \mid \sigma')}{q(\sigma' \mid \sigma)} = \ln\sigma' - \ln\sigma.$$
  Omitting this Jacobian factor silently multiplies the invariant density by $1/\sigma$!
- **Mixture kernels:** If $P_1, \dots, P_M$ each leave $\pi$ invariant, then any convex mixture $P(\mathbf{x}, d\mathbf{y}) = \sum_{m=1}^M w_m P_m(\mathbf{x}, d\mathbf{y})$ ($\sum_m w_m = 1, w_m \ge 0$) leaves $\pi$ invariant, allowing combinations of local and global moves.
- **Burn-in & mixing:** Starting far from the typical set (e.g., $x_0 = 15$ for $\mathcal{N}(0,1)$) requires discarding an initial **burn-in** prefix. Too-small proposal variance gives high acceptance rate but strong autocorrelation (slow diffusion); too-large variance causes frequent rejections and sticky trace plots.

---

### 13.2.2 Gibbs Sampling, Product-Kernel Invariance & Bivariate Gaussian Mixing

Consider a target $\pi(x_1, \dots, x_d)$ whose **full conditional distributions** $\pi(x_j \mid \mathbf{x}_{-j})$ can be sampled directly. For two blocks $(x_1, x_2)$, define the deterministic-scan **product kernel**:
$$P\big((x_1, x_2), (dy_1, dy_2)\big) = P_1(x_1, dy_1 \mid x_2)\,P_2(x_2, dy_2 \mid y_1),$$
where $P_1$ leaves $\pi_{1\mid 2}(\cdot \mid x_2)$ invariant and $P_2$ leaves $\pi_{2\mid 1}(\cdot \mid y_1)$ invariant.

**Theorem 13.5 (Product-Kernel Invariance of Gibbs Sampling).** *The product kernel $P = P_1 P_2$ leaves $\pi(x_1, x_2)$ invariant.*

*Proof.* Factor $\pi(x_1, x_2) = \pi_{1\mid 2}(x_1 \mid x_2)\,\pi_2(x_2)$:
$$\begin{aligned}
\iint P_1(x_1, dy_1 \mid x_2)\,P_2(x_2, dy_2 \mid y_1)\,\pi(x_1, x_2)\,dx_1\,dx_2
&= \int P_2(x_2, dy_2 \mid y_1)\left[\int P_1(x_1, dy_1 \mid x_2)\,\pi_{1\mid 2}(x_1 \mid x_2)\,dx_1\right]\pi_2(x_2)\,dx_2 \\
&= \int P_2(x_2, dy_2 \mid y_1)\,\pi_{1\mid 2}(dy_1 \mid x_2)\,\pi_2(x_2)\,dx_2 \\
&= \int P_2(x_2, dy_2 \mid y_1)\,\pi_{2\mid 1}(x_2 \mid y_1)\,\pi_1(dy_1)\,dx_2 \\
&= \pi_1(dy_1)\int P_2(x_2, dy_2 \mid y_1)\,\pi_{2\mid 1}(x_2 \mid y_1)\,dx_2 \\
&= \pi_1(dy_1)\,\pi_{2\mid 1}(dy_2 \mid y_1) = \pi(dy_1, dy_2). \quad \square
\end{aligned}$$
Moreover, each exact conditional step $q((x_1, x_2), (y_1, x_2)) = \pi(y_1 \mid x_2)$ is a Metropolis–Hastings move with acceptance ratio
$$\frac{\pi(y_1, x_2)\,\pi(x_1 \mid x_2)}{\pi(x_1, x_2)\,\pi(y_1 \mid x_2)} = \frac{\pi(x_2)}{\pi(x_2)} = 1,$$
so **every proposal is accepted** ($\alpha \equiv 1$). *(Note: a deterministic scan of $d$ coordinates preserves $\pi$, though it is generally not reversible individually; random-scan Gibbs is reversible.)*

#### Bivariate Gaussian Mixing Collapse (`4M24/L06_gibbs`)
For $\pi(x_1, x_2) = \mathcal{N}\!\left(\mathbf{0}, \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix}\right)$ with $|\rho| < 1$, completing the square yields
$$x_1 \mid x_2 \sim \mathcal{N}(\rho x_2,\; 1 - \rho^2), \qquad x_2 \mid x_1 \sim \mathcal{N}(\rho x_1,\; 1 - \rho^2).$$
Each full sweep satisfies $x_1^{(t+1)} = \rho^2 x_1^{(t)} + \text{independent noise}$, an AR(1) chain with lag-1 autocorrelation $\rho^2$ and **integrated autocorrelation time** $\tau_{\mathrm{int}} = 1 + 2\sum_{k=1}^\infty \rho^{2k} = \frac{1 + \rho^2}{1 - \rho^2}$:
- At $\rho = 0.5$: conditional variance $1 - \rho^2 = \mathbf{0.7500}$ (std $0.8660$), lag-1 autocorrelation $\mathbf{0.2500}$, $\tau_{\mathrm{int}} = \mathbf{1.667}$ (fast mixing).
- At $\rho = 0.995$: conditional variance $1 - \rho^2 = \mathbf{0.009975}$ (std $0.09988$), lag-1 autocorrelation $\mathbf{0.990025}$, $\tau_{\mathrm{int}} = \mathbf{199.501}$ (axis-aligned zigzag traps the chain; effective sample size drops by $\sim 120\times$).

---

### 13.2.3 Data Augmentation & Albert–Chib Bayesian Probit Regression

**Data augmentation** introduces auxiliary latent variables $\mathbf{z}$ such that $\int \pi(\mathbf{w}, \mathbf{z})\,d\mathbf{z} = \pi(\mathbf{w})$, turning an intractable posterior $\pi(\mathbf{w})$ into easy conjugate full conditionals $\pi(\mathbf{w}\mid\mathbf{z})$ and $\pi(\mathbf{z}\mid\mathbf{w})$.

In **Bayesian probit regression** (`4M24/L06_probit`), we have design matrix $\mathbf{X} \in \mathbb{R}^{N\times D}$ (column of 1s prepended for intercept) and binary labels $y_n \in \{0,1\}$ modeled by
$$P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}) = \Phi(\mathbf{w}^\top \mathbf{x}_n),$$
where $\Phi$ and $\phi = \Phi'$ are the standard normal CDF and PDF.

1. **MLE baseline (gradient ascent):** The log-likelihood is $\mathcal{L}(\mathbf{w}) = \sum_{n=1}^N \big[y_n\ln\Phi(\mathbf{w}^\top\mathbf{x}_n) + (1-y_n)\ln(1 - \Phi(\mathbf{w}^\top\mathbf{x}_n))\big]$, with gradient
   $$\nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w}) = \sum_{n=1}^N \frac{y_n - \Phi(\mathbf{w}^\top\mathbf{x}_n)}{\Phi(\mathbf{w}^\top\mathbf{x}_n)\big(1 - \Phi(\mathbf{w}^\top\mathbf{x}_n)\big)}\,\phi(\mathbf{w}^\top\mathbf{x}_n)\,\mathbf{x}_n.$$
   For linearly separable data, $\|\mathbf{w}_{\mathrm{MLE}}\|_2 \to \infty$ (the likelihood has no finite maximizer!).
2. **Albert–Chib augmentation:** Introduce latent Gaussian variables $z_n \mid \mathbf{x}_n, \mathbf{w} \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x}_n, 1)$ and set $y_n = \mathbb{I}_{\{z_n > 0\}}$. Verify that the marginal likelihood recovers probit exactly:
   $$P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}) = P(z_n > 0 \mid \mathbf{x}_n, \mathbf{w}) = P(\varepsilon_n > -\mathbf{w}^\top\mathbf{x}_n) = \Phi(\mathbf{w}^\top\mathbf{x}_n).$$
3. **Exact Gibbs conditionals** (under Gaussian prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_0)$; uninformative flat prior sets $\boldsymbol{\Sigma}_0^{-1} = \mathbf{0}$):
   - **Latent variables** (mutually independent given $\mathbf{w}$):
     $$z_n \mid \mathbf{w}, y_n, \mathbf{x}_n \sim \begin{cases} \mathrm{TN}_{(0, \infty)}(\mathbf{w}^\top\mathbf{x}_n,\; 1), & y_n = 1, \\ \mathrm{TN}_{(-\infty, 0]}(\mathbf{w}^\top\mathbf{x}_n,\; 1), & y_n = 0. \end{cases}$$
     *(Resolves `E-P0-18`: `4M24/L06_probit` Cell 20 omitted the minus sign and wrote $\mathrm{TN}_{(\infty, 0)}$!)* Draw stably via inverse-CDF (not naive rejection looping, which hangs when $|\mathbf{w}^\top\mathbf{x}_n|$ is large): for $z \sim \mathrm{TN}_{(a,b)}(\mu, 1)$ with $u \sim \mathrm{Uniform}(0,1)$,
     $$z = \mu + \Phi^{-1}\!\Big(\Phi(a - \mu) + u\big(\Phi(b - \mu) - \Phi(a - \mu)\big)\Big),$$
     or in SciPy, `scipy.stats.truncnorm.rvs(a - mu, b - mu, loc=mu, scale=1.0)`.
   - **Weight vector** (exact conjugate linear-Gaussian regression on $\mathbf{z}$):
     $$\mathbf{w} \mid \mathbf{z}, \mathbf{X}, \mathbf{y} \sim \mathcal{N}\!\left(\mathbf{V}_N \mathbf{X}^\top \mathbf{z},\; \mathbf{V}_N\right), \qquad \mathbf{V}_N = \left(\mathbf{X}^\top\mathbf{X} + \boldsymbol{\Sigma}_0^{-1}\right)^{-1}.$$
     (With $\boldsymbol{\Sigma}_0^{-1} = \mathbf{0}$ and full column-rank $\mathbf{X}$, this reduces to $\mathcal{N}((\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{z},\, (\mathbf{X}^\top\mathbf{X})^{-1})$.)
4. **Posterior predictive:** Given post-burn-in draws $\{\mathbf{w}^{(s)}\}_{s=1}^S$, estimate $P(y_* = 1 \mid \mathbf{x}_*, \mathcal{D}) \approx \frac{1}{S}\sum_{s=1}^S \Phi(\mathbf{w}^{(s)\top}\mathbf{x}_*)$, which softens decision-boundary confidence far from the data compared with the plug-in MLE.

---

### 13.2.4 Latent Dirichlet Allocation (LDA): Blocked & Collapsed Gibbs

Consider a corpus of $D_{\mathrm{doc}}$ documents over vocabulary $\{1, \dots, W\}$ with $K$ latent topics (`MLMI/4F13/04`, `comp0086/summative/gibbs_sampler.py`). Document $d$ has length $N_d$ tokens $w_{d1}, \dots, w_{dN_d}$. The **LDA generative model** is:
1. For each topic $k = 1, \dots, K$: draw word distribution $\boldsymbol{\phi}_k \sim \mathrm{Dir}(\beta\mathbf{1}_W)$.
2. For each document $d = 1, \dots, D_{\mathrm{doc}}$: draw topic mixture $\boldsymbol{\theta}_d \sim \mathrm{Dir}(\alpha\mathbf{1}_K)$.
3. For each token position $n = 1, \dots, N_d$ in document $d$:
   - Draw topic assignment $z_{dn} \mid \boldsymbol{\theta}_d \sim \mathrm{Cat}(\boldsymbol{\theta}_d)$.
   - Draw word $w_{dn} \mid z_{dn}, \boldsymbol{\phi}_{1:K} \sim \mathrm{Cat}(\boldsymbol{\phi}_{z_{dn}})$.

Define the sufficient-statistic count matrices:
- $A_{dk} = \sum_{n=1}^{N_d} \mathbb{I}(z_{dn} = k)$ (tokens in doc $d$ assigned to topic $k$; $\sum_{k=1}^K A_{dk} = N_d$),
- $B_{kw} = \sum_{d=1}^{D_{\mathrm{doc}}}\sum_{n=1}^{N_d} \mathbb{I}(z_{dn} = k, w_{dn} = w)$ (occurrences of word $w$ assigned to topic $k$; $B_{k\cdot} = \sum_{w=1}^W B_{kw}$).

#### Blocked Gibbs Sampler (Explicit $\boldsymbol{\theta}, \boldsymbol{\phi}$)
By Dirichlet–Categorical conjugacy, alternating these exact full conditionals samples from $p(\boldsymbol{\theta}, \boldsymbol{\phi}, \mathbf{z} \mid \mathbf{w}, \alpha, \beta)$:
$$\boldsymbol{\theta}_d \mid \mathbf{z}, \alpha \sim \mathrm{Dir}(\alpha + A_{d1}, \dots, \alpha + A_{dK}), \qquad \boldsymbol{\phi}_k \mid \mathbf{z}, \mathbf{w}, \beta \sim \mathrm{Dir}(\beta + B_{k1}, \dots, \beta + B_{kW}),$$
$$P(z_{dn} = k \mid w_{dn} = w, \boldsymbol{\theta}_d, \boldsymbol{\phi}_{1:K}) = \frac{\theta_{dk}\,\phi_{kw}}{\sum_{j=1}^K \theta_{dj}\,\phi_{jw}}.$$

#### Collapsed Gibbs Sampler (Integrating Out $\boldsymbol{\theta}$ and $\boldsymbol{\phi}$)
Because $\boldsymbol{\theta}$ and $\boldsymbol{\phi}$ are conditionally independent given $\mathbf{z}$, both integrate out analytically via the multivariate Beta function $B(\boldsymbol{\alpha}) = \frac{\prod_j \Gamma(\alpha_j)}{\Gamma(\sum_j \alpha_j)}$:
$$\begin{aligned}
p(\mathbf{w}, \mathbf{z} \mid \alpha, \beta)
&= p(\mathbf{z} \mid \alpha)\,p(\mathbf{w} \mid \mathbf{z}, \beta) \\
&= \prod_{d=1}^{D_{\mathrm{doc}}} \frac{\Gamma(K\alpha)}{\Gamma(N_d + K\alpha)} \prod_{k=1}^K \frac{\Gamma(A_{dk} + \alpha)}{\Gamma(\alpha)}
   \;\times\;
   \prod_{k=1}^K \frac{\Gamma(W\beta)}{\Gamma(B_{k\cdot} + W\beta)} \prod_{w=1}^W \frac{\Gamma(B_{kw} + \beta)}{\Gamma(\beta)}.
\end{aligned}$$
Taking natural logs gives the **exact collapsed log-joint** (in **nats**):
$$\begin{aligned}
\ln p(\mathbf{w}, \mathbf{z} \mid \alpha, \beta)
&= \sum_{d=1}^{D_{\mathrm{doc}}} \left[\ln\Gamma(K\alpha) - \ln\Gamma(N_d + K\alpha) + \sum_{k=1}^K \big(\ln\Gamma(A_{dk} + \alpha) - \ln\Gamma(\alpha)\big)\right] \\
&\quad + \sum_{k=1}^K \left[\ln\Gamma(W\beta) - \ln\Gamma(B_{k\cdot} + W\beta) + \sum_{w=1}^W \big(\ln\Gamma(B_{kw} + \beta) - \ln\Gamma(\beta)\big)\right].
\end{aligned}$$
*(Resolves `E-P0-25` bug #6: upstream `comp0086/summative/gibbs_sampler.py` L195–208 uses `+gammaln(alpha + sum(A_dk[d]))` — wrong sign AND missing $K$ — and `+gammaln(beta + sum(B_kw[k]))` — wrong sign AND missing $W$!)*

Now compute the **collapsed Gibbs full conditional** for token $(d, n)$ holding all other assignments $\mathbf{z}_{-dn}$ fixed. Let $A_{dk}^{-dn}$, $B_{kw}^{-dn}$, and $B_{k\cdot}^{-dn}$ be counts *excluding* token $(d, n)$. Using $\Gamma(x + 1) = x\,\Gamma(x)$, every Gamma ratio cancels except the factors involving topic $k$:
$$P(z_{dn} = k \mid \mathbf{z}_{-dn}, \mathbf{w}, \alpha, \beta) \propto \frac{A_{dk}^{-dn} + \alpha}{N_d - 1 + K\alpha} \cdot \frac{B_{k, w_{dn}}^{-dn} + \beta}{B_{k\cdot}^{-dn} + W\beta}.$$
*(Notice the "rich-get-richer" clustering property: integrating out $\boldsymbol{\theta}_d$ makes assignments within a document dependent, favouring topics already abundant in document $d$ and words already abundant in topic $k$. Also note: $N_d - 1 + K\alpha$ is constant across $k$ and can be dropped during normalization.)*

From a single collapsed sample, point estimates of the integrated-out parameters are their posterior expectations:
$$\hat{\theta}_{dk} = \frac{A_{dk} + \alpha}{N_d + K\alpha}, \qquad \hat{\phi}_{kw} = \frac{B_{kw} + \beta}{B_{k\cdot} + W\beta},$$
and held-out **per-word perplexity** is $\mathrm{PPL} = \exp\!\left(-\frac{1}{N_{\mathrm{test}}}\sum_{d, w} C_{dw}^{\mathrm{test}} \ln\!\big(\sum_{k=1}^K \hat{\theta}_{dk}^{\mathrm{test}}\hat{\phi}_{kw}\big)\right)$ (`MLMI/4F13/04`).

#### Worked Example 13.5 — Exact Brute-Force Verification of Collapsed LDA (`E-P0-25`)
Tiny corpus: $D_{\mathrm{doc}} = 2$, $W = 3$, $K = 2$, $\alpha = 0.5$, $\beta = 0.5$. Document 0 has words $[0, 1]$; document 1 has words $[1, 2]$ ($4$ tokens, $2^4 = 16$ possible topic assignments $\mathbf{z}$).
- Exact marginal log-evidence across all 16 assignments: $\ln p(\mathbf{w} \mid \alpha, \beta) = \mathbf{-5.282569}$ nats ($p(\mathbf{w}) = \mathbf{0.00507937}$).
- For $\mathbf{z} = (0, 0, 1, 1)$: exact $\ln p(\mathbf{w}, \mathbf{z}) = \mathbf{-7.377759}$ nats (whereas upstream buggy `gibbs_sampler.py` reports $\mathbf{-2.209221}$, off by $+5.169$ nats!).
- For $\mathbf{z} = (0, 1, 0, 1)$: exact $\ln p(\mathbf{w}, \mathbf{z}) = \mathbf{-9.574983}$ nats (buggy reports $\mathbf{-4.406446}$).
- Updating token $0$ ($d=0, w=0$) given $\mathbf{z}_{-0} = (z_1=0, z_2=1, z_3=1)$:
  - $A_{0,\cdot}^{-0} = [1, 0]$ ($N_0-1 = 1$), $B_{0,\cdot}^{-0} = [0, 1, 0]$ ($B_{0\cdot}^{-0} = 1$), $B_{1,\cdot}^{-0} = [0, 1, 1]$ ($B_{1\cdot}^{-0} = 2$).
  - Unnormalized score for $k=0$: $\frac{1 + 0.5}{1 + 1}\cdot\frac{0 + 0.5}{1 + 1.5} = \frac{1.5}{2}\cdot\frac{0.5}{2.5} = 0.15$.
  - Unnormalized score for $k=1$: $\frac{0 + 0.5}{1 + 1}\cdot\frac{0 + 0.5}{2 + 1.5} = \frac{0.5}{2}\cdot\frac{0.5}{3.5} = \frac{1}{28} \approx 0.035714$.
  - Normalized: $P(z_0 = 0 \mid \mathbf{z}_{-0}, \mathbf{w}) = \frac{0.15}{0.15 + 1/28} = \mathbf{0.807692}$, $P(z_0 = 1 \mid \mathbf{z}_{-0}, \mathbf{w}) = \mathbf{0.192308}$.
  - Across all $16 \times 4 = 64$ single-token checks, the collapsed conditional formula matches exact joint ratios to **$6.66 \times 10^{-16}$**.

---

### 13.2.5 Hierarchical Bayes: The Seven Scientists Model (`comp0171`)

Seven scientists measure the same physical constant $\mu$ with unknown individual noise standard deviations $\sigma_i > 0$, recording $\mathbf{x} = (-27.020,\; 3.570,\; 8.191,\; 9.898,\; 9.603,\; 9.945,\; 10.056)^\top$:
$$\mu \sim \mathcal{N}(0, \alpha_\mu^2), \qquad \sigma_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(\beta_\sigma), \qquad x_i \mid \mu, \sigma_i \sim \mathcal{N}(\mu, \sigma_i^2),$$
with default hyperparameters $\alpha_\mu = 50$, $\beta_\sigma = 0.5$ (and optional Gamma hyperpriors $\alpha_\mu \sim \mathrm{Gamma}(1,1)$, $\beta_\sigma \sim \mathrm{Gamma}(2,1)$). Scientist 1's outlier ($-27.020$) is automatically downweighted because the posterior assigns large $\sigma_1$, anchoring $\mu$ near $9.9$!

**Two critical detailed-balance bugs resolved (`E-P0-29`):**
1. **`mcmc_step` proposal scale mismatch:** Upstream `comp0171` CW1 Part 1 Cell 16 samples forward with `scale=0.1` (`get_mcmc_proposal`) but evaluates the *reverse* density with hard-coded `scale=0.15`! For a move $\mu = 9.0 \to \mu' = 9.2$, the buggy reverse-to-forward ratio is $\exp(\ln q_{0.15}(9.0\mid 9.2) - \ln q_{0.1}(9.2\mid 9.0)) = \mathbf{2.025155}$ instead of the true **$1.0$** — silently distorting the stationary distribution! **Fix:** always call `rev_q_mu, rev_q_sigma = get_mcmc_proposal(mu_prime, sigma_prime)`.
2. **`mcmc_step_hyperparams` missing Hastings ratio:** Cell 39 proposes $\alpha' \sim \mathrm{LogNormal}(\ln\alpha, 0.1)$ and $\beta' \sim \mathrm{LogNormal}(\ln\beta, 0.1)$ but sets `log_acceptance_ratio = log_p_proposed - log_p_current`, omitting $\ln q(\alpha\mid\alpha') - \ln q(\alpha'\mid\alpha) + \ln q(\beta\mid\beta') - \ln q(\beta'\mid\beta) = \ln(\alpha'/\alpha) + \ln(\beta'/\beta)$.

---

## `13.3` Infinite-Dimensional Measures: Kakutani Dichotomy, Cameron–Martin Space, Hilbert Bayes & pCN vs GRW

When performing Bayesian inference over **functions** $u \in \mathcal{H}$ (such as nonparametric log-densities or PDE fields), finite-dimensional Lebesgue densities $p(u) \propto e^{-U(u)}\,du$ break down completely.

### 13.3.1 Non-Existence of Infinite-Dimensional Lebesgue Measure

**Theorem 13.6 (`4M24.tex`).** *There is no non-trivial $\sigma$-finite, translation-invariant Borel measure (Lebesgue measure) on an infinite-dimensional separable Hilbert space $\mathcal{H}$.*

*Proof (by contradiction).* Let $\{e_i\}_{i=1}^\infty$ be a complete orthonormal basis of $\mathcal{H}$, and let $B(x, r) = \{y \in \mathcal{H} : \|y - x\|_{\mathcal{H}} < r\}$. Suppose $\mu$ is a translation-invariant Borel measure on $\mathcal{H}$ with $\mu(B(0, 2)) < \infty$ and $\mu(B(0, \frac{1}{2})) = c > 0$.
1. For any $i \neq j$, $\|e_i - e_j\|_{\mathcal{H}} = \sqrt{2} > 1$, so the open balls $B(e_i, \frac{1}{2})$ are **pairwise disjoint**: $B(e_i, \frac{1}{2}) \cap B(e_j, \frac{1}{2}) = \emptyset$.
2. For any $y \in B(e_i, \frac{1}{2})$, $\|y\|_{\mathcal{H}} \le \|e_i\|_{\mathcal{H}} + \|y - e_i\|_{\mathcal{H}} < 1 + \frac{1}{2} = \frac{3}{2} < 2$, so $\bigcup_{i=1}^\infty B(e_i, \frac{1}{2}) \subset B(0, 2)$.
3. By translation invariance, $\mu(B(e_i, \frac{1}{2})) = c > 0$ for every $i$. By monotonicity and countable additivity:
   $$\infty = \sum_{i=1}^\infty c = \sum_{i=1}^\infty \mu\!\left(B\!\left(e_i, \tfrac{1}{2}\right)\right) = \mu\!\left(\bigcup_{i=1}^\infty B\!\left(e_i, \tfrac{1}{2}\right)\right) \le \mu(B(0, 2)) < \infty,$$
   a contradiction. (Setting $c = 0$ instead forces $\mu(\mathcal{H}) = 0$ by separability, the trivial zero measure.) $\square$

### 13.3.2 Infinite-Dimensional Gaussian Measures & Trace-Class Operators

Instead of Lebesgue measure, we place a **Gaussian reference measure** $\mu_0 = \mathcal{N}(m, \mathcal{C})$ on $\mathcal{H}$ via the **Karhunen–Loève (KL) expansion**:
$$u = m + \sum_{k=1}^\infty \sqrt{\lambda_k}\,\xi_k\,e_k, \qquad \xi_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1),$$
where $(\lambda_k, e_k)$ are eigenpairs of the covariance operator $\mathcal{C}$. By Parseval's identity,
$$\mathbb{E}\big[\|u - m\|_{\mathcal{H}}^2\big] = \sum_{k=1}^\infty \lambda_k\,\mathbb{E}[\xi_k^2] = \sum_{k=1}^\infty \lambda_k = \mathrm{Tr}(\mathcal{C}).$$
Thus $u \in \mathcal{H}$ almost surely **if and only if $\mathcal{C}$ is trace class** ($\sum_{k=1}^\infty \lambda_k < \infty$).
*(Resolves `E-P0-17`: `4M24/L11` Cells 2 & 17 use diagonal variances $C_{ii} = \frac{1}{i+1}$, which diverges harmonically $\sum \frac{1}{i+1} = \infty$ and is NOT trace class! Using $\lambda_k = (k+1)^{-2}$ gives $\mathrm{Tr}(\mathcal{C}) = \frac{\pi^2}{6} < \infty$.)*

### 13.3.3 Kakutani's Theorem, Feldman–Hájek Dichotomy & Radon–Nikodym Derivatives

In finite dimensions, any two non-degenerate Gaussians are equivalent ($\nu \sim \mu$). In infinite dimensions, almost all pairs of Gaussian measures are **mutually singular** ($\nu \perp \mu$)!

**Theorem 13.7 (Kakutani's Dichotomy Theorem, 1948 — resolves `E-P0-16`).** *Let $\nu = \bigotimes_{k=1}^\infty \nu_k$ and $\mu = \bigotimes_{k=1}^\infty \mu_k$ be infinite product probability measures with equivalent marginals ($\nu_k \sim \mu_k$ for all $k$). Define the **Hellinger affinity product***
$$H(\nu, \mu) \equiv \prod_{k=1}^\infty H(\nu_k, \mu_k), \qquad H(\nu_k, \mu_k) = \int \sqrt{\frac{d\nu_k}{d\mu_k}}\,d\mu_k = \int \sqrt{d\nu_k\,d\mu_k} \in (0, 1].$$
*Then a sharp dichotomy holds:*
$$\begin{cases} H(\nu, \mu) > 0 & \Longleftrightarrow \quad \nu \sim \mu \quad (\text{mutually absolutely continuous / equivalent}), \\ H(\nu, \mu) = 0 & \Longleftrightarrow \quad \nu \perp \mu \quad (\text{mutually singular}). \end{cases}$$

*(Critical erratum `E-P0-16`: `4M24/L10` Cell 5 erroneously writes "$H(\nu,\mu) < \infty \implies \nu \ll \mu$"! Because every factor satisfies $H(\nu_k,\mu_k) \le 1$ by Cauchy–Schwarz, $H(\nu,\mu) \le 1 < \infty$ ALWAYS holds! The true threshold is strictly $H > 0$ vs. $H = 0$.)*

For 1D Gaussian marginals $\nu_k = \mathcal{N}(m_k^\nu, v_k^\nu)$ and $\mu_k = \mathcal{N}(m_k^\mu, v_k^\mu)$ (where $v_k = \sigma_k^2$ denotes **variance**), completing the square gives the exact Hellinger affinity (fixing `E-P0-16`'s missing square on $(m_k^\nu - m_k^\mu)^2$):
$$H(\nu_k, \mu_k) = \left(\frac{4 v_k^\nu v_k^\mu}{(v_k^\nu + v_k^\mu)^2}\right)^{1/4} \exp\!\left(-\frac{(m_k^\nu - m_k^\mu)^2}{4(v_k^\nu + v_k^\mu)}\right).$$
When $m_k^\nu = m_k^\mu = 0$, the product $H(\nu, \mu) = \prod_{k=1}^\infty H(\nu_k, \mu_k)$ is strictly positive if and only if
$$\sum_{k=1}^\infty \left(\frac{v_k^\nu - v_k^\mu}{v_k^\mu}\right)^2 < \infty.$$
Consequently, for $\nu = \bigotimes_{k=1}^\infty \mathcal{N}(0, v)$ and $\mu = \bigotimes_{k=1}^\infty \mathcal{N}(0, \alpha v)$ with any $\alpha > 0, \alpha \neq 1$, the series $\sum_{k=1}^\infty \big(\frac{1-\alpha}{\alpha}\big)^2 = \infty$, so **$\nu \perp \mu$ no matter how close $\alpha$ is to $1$!** (This is a special case of the **Feldman–Hájek dichotomy**: any two Gaussian measures on a Hilbert space are either equivalent or mutually singular.)

#### Exact Radon–Nikodym Derivative for $\nu_k = \mathcal{N}(0, 1)$, $\mu_k = \mathcal{N}(0, 1 + \beta_k)$ (`E-P0-16`)
Taking the ratio of Gaussian PDFs yields **$\frac{d\mu}{d\nu}$** (NOT $\frac{d\nu}{d\mu}$ — fixing the sign/ratio flip and missing square root in `4M24/L10` Cell 6!):
$$\frac{d\mu}{d\nu}(x) = \prod_{k=1}^\infty \frac{1}{\sqrt{1 + \beta_k}}\,\exp\!\left(\frac{\beta_k x_k^2}{2(1 + \beta_k)}\right), \qquad \frac{d\nu}{d\mu}(x) = \prod_{k=1}^\infty \sqrt{1 + \beta_k}\,\exp\!\left(-\frac{\beta_k x_k^2}{2(1 + \beta_k)}\right).$$

#### Worked Example 13.6 — Kakutani & Radon–Nikodym Variance (`4M24/L10`)
Let $\beta_k = 2^{-k}$ for $k = 1, 2, \dots$ ($\sum_{k=1}^\infty \beta_k = 1 < \infty$).
1. Check 1D Hellinger: for $\nu_k = \mathcal{N}(0,1)$, $\mu_k = \mathcal{N}(1,2)$, exact $H = (8/9)^{1/4} e^{-1/12} = \mathbf{0.893348}$ (matches Simpson quadrature to $<10^{-12}$).
2. Infinite product Hellinger for $\beta_k = 2^{-k}$ ($k \ge 1$): $H(\nu, \mu) = \mathbf{0.985618 > 0}$, so $\nu \sim \mu$.
3. Exact second moment of $\frac{d\mu}{d\nu}$ under $X_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0,1)$:
   $$\mathbb{E}_{\nu_k}\!\left[\left(\frac{d\mu_k}{d\nu_k}\right)^2\right] = \frac{1}{1+\beta_k}\,\mathbb{E}\!\left[\exp\!\left(\frac{\beta_k X_k^2}{1+\beta_k}\right)\right] = \frac{1}{1+\beta_k}\left(1 - \frac{2\beta_k}{1+\beta_k}\right)^{-1/2} = \frac{1}{\sqrt{1 - \beta_k^2}}.$$
   - For $k \ge 1$ ($\beta_k = 2^{-k} \le \frac{1}{2}$): $\mathbb{E}_\nu\!\big[(d\mu/d\nu)^2\big] = \prod_{k=1}^\infty (1 - 4^{-k})^{-1/2} = \mathbf{1.205136}$, so $\mathrm{Var}_\nu[d\mu/d\nu] = \mathbf{0.205136}$ (finite!).
   - If you mistakenly start at $k = 0$ ($\beta_0 = 1$, as in `4M24/L10` Cell 9 `for i in range(d): s2[i] += beta(i)`!), then $1 - \beta_0^2 = 0$, so **$\mathbb{E}_\nu[(d\mu/d\nu)^2] = +\infty$** even though $\sum \beta_k < \infty$!
   - For $\nu_k = \mathcal{N}(0,1)$, $\mu_k = \mathcal{N}(0,1.1)$ ($\alpha = 1.1$): $H^d$ drops $0.999433$ ($d=1$) $\to 0.994341$ ($d=10$) $\to 0.944827$ ($d=100$) $\to 0.566920$ ($d=1000$) $\to 0$ as $d \to \infty$.

### 13.3.4 Cameron–Martin Space & Bayes' Rule in Hilbert Space

For two shifted Gaussian measures $\mu_0 = \mathcal{N}(0, \mathcal{C})$ and $\mu_v = \mathcal{N}(v, \mathcal{C})$ on $\mathcal{H}$:
$$\mu_v \sim \mu_0 \iff v \in \mathcal{H}_{\mathrm{CM}} \equiv \operatorname{Im}(\mathcal{C}^{1/2}) = \left\{v \in \mathcal{H} : \|v\|_{\mathcal{C}}^2 \equiv \|\mathcal{C}^{-1/2}v\|_{\mathcal{H}}^2 = \sum_{k=1}^\infty \frac{\langle v, e_k \rangle_{\mathcal{H}}^2}{\lambda_k} < \infty\right\}.$$
This subspace $\mathcal{H}_{\mathrm{CM}}$ is the **Cameron–Martin space**, which is mathematically identical to the **Reproducing Kernel Hilbert Space (RKHS)** associated with covariance kernel $c(s, s')$ (Ch. 11). Crucially, a *typical draw* $u \sim \mathcal{N}(0, \mathcal{C})$ has $\mathbb{E}[\|u\|_{\mathcal{C}}^2] = \sum_{k=1}^\infty \mathbb{E}[\xi_k^2] = \sum_{k=1}^\infty 1 = +\infty$, so **$\mu_0(\mathcal{H}_{\mathrm{CM}}) = 0$**: draws from a GP prior are strictly rougher than the Cameron–Martin space!

**Bayes' Rule in Hilbert Space (Stuart, 2010):** With Gaussian prior measure $\mu_0 = \mathcal{N}(0, \mathcal{C})$ and data likelihood $p(y \mid u) \propto \exp(-\Phi(u))$ (negative log-likelihood potential $\Phi(u)$), the posterior measure $\mu^y$ is defined via its **Radon–Nikodym derivative** with respect to the prior:
$$\frac{d\mu^y}{d\mu_0}(u) = \frac{1}{Z}\,\exp\!\big(-\Phi(u)\big), \qquad Z = \int_{\mathcal{H}} \exp\!\big(-\Phi(u)\big)\,\mu_0(du).$$

### 13.3.5 Preconditioned Crank–Nicolson (pCN) vs. Gaussian Random Walk (GRW)

Standard MH proposals fail under mesh refinement ($d \to \infty$) because they target a measure that is mutually singular with respect to the proposal's pushforward!

1. **Gaussian Random Walk (GRW):** Propose $v = u + \beta_{\mathrm{pCN}}\,\eta$, $\eta \sim \mathcal{N}(0, \mathcal{C})$. Its acceptance probability is
   $$\alpha_{\mathrm{GRW}}(u, v) = \min\!\big(1,\; \exp(J(v) - J(u))\big), \qquad J(u) = -\Phi(u) - \tfrac{1}{2}\|\mathcal{C}^{-1/2}u\|_{\mathcal{H}}^2.$$
   *(Or equivalently $\min(1, \exp(I(u) - I(v)))$ with $I(u) = -J(u) = \Phi(u) + \frac{1}{2}\|\mathcal{C}^{-1/2}u\|_{\mathcal{H}}^2$ — **fixing `E-P0-17` missing `exp(...)`** in `4M24/L11` Cells 9 & 12!)* Because $\mathbb{E}_{\mu_0}[\|\mathcal{C}^{-1/2}u\|_{\mathcal{H}}^2] = \infty$, the prior penalty difference diverges as $d \to \infty$, forcing $\beta_{\mathrm{pCN}} = \mathcal{O}(d^{-1/2})$ and driving acceptance to $0$ at fixed step size.

2. **Preconditioned Crank–Nicolson (pCN):** Propose
   $$v = \sqrt{1 - \beta_{\mathrm{pCN}}^2}\,u + \beta_{\mathrm{pCN}}\,\eta, \qquad \eta \sim \mathcal{N}(0, \mathcal{C}), \quad \beta_{\mathrm{pCN}} \in (0, 1].$$
   Notice this is an exact autoregressive step whose marginal preserves $\mu_0$: if $u \sim \mathcal{N}(0, \mathcal{C})$ and $\eta \perp u$, then $\mathrm{Cov}(v) = (1-\beta_{\mathrm{pCN}}^2)\mathcal{C} + \beta_{\mathrm{pCN}}^2\mathcal{C} = \mathcal{C}$.

**Theorem 13.8 (pCN Detailed Balance & Dimension Independence).** *With respect to $\mu^y(du) = Z^{-1}e^{-\Phi(u)}\mu_0(du)$, the pCN proposal is $\mu_0$-reversible, so the MH acceptance probability reduces to the pure likelihood ratio:*
$$\alpha_{\mathrm{pCN}}(u, v) = \min\!\Big(1,\; \exp\!\big(\Phi(u) - \Phi(v)\big)\Big).$$

*Proof.* Under the joint measure $\eta(du, dv) = \mu_0(du)\,q_{\mathrm{pCN}}(u, dv)$ on $\mathcal{H} \times \mathcal{H}$, the pair $(u, v)$ is jointly centered Gaussian with block covariance
$$\mathrm{Cov}\!\begin{pmatrix} u \\ v \end{pmatrix} = \begin{pmatrix} \mathcal{C} & \sqrt{1 - \beta_{\mathrm{pCN}}^2}\,\mathcal{C} \\ \sqrt{1 - \beta_{\mathrm{pCN}}^2}\,\mathcal{C} & \mathcal{C} \end{pmatrix},$$
which is invariant under swapping $(u, v) \leftrightarrow (v, u)$! Hence $\eta^\top(du, dv) \equiv \eta(dv, du) = \eta(du, dv)$, i.e., **the prior cancels identically**:
$$\frac{\mu^y(dv)\,q_{\mathrm{pCN}}(v, du)}{\mu^y(du)\,q_{\mathrm{pCN}}(u, dv)} = \frac{e^{-\Phi(v)}}{e^{-\Phi(u)}}\cdot\underbrace{\frac{\mu_0(dv)\,q_{\mathrm{pCN}}(v, du)}{\mu_0(du)\,q_{\mathrm{pCN}}(u, dv)}}_{=\,1} = \exp\!\big(\Phi(u) - \Phi(v)\big).$$
Since $\Phi(u)$ is well-defined and finite in the infinite-dimensional limit, the acceptance rate remains **$\mathcal{O}(1)$ under arbitrary mesh refinement** $d = 10, 40, 160, \dots \to \infty$. $\square$

*(Additional `E-P0-17` fixes for `4M24/L11`: in the Fourier log-density parameterization $u(x) = \frac{a_0}{2} + \sum_{k=1}^M [a_k\cos(\frac{\pi k(x-10)}{10}) + b_k\sin(\frac{\pi k(x-10)}{10})]$, odd index $i = 2k-1$ must use frequency `(i+1)/2`, NOT `i+1/2`, and DC term uses `a_0/2`; for the bimodal test target $\pi(\mathbf{x}) \propto \exp(-4(x_0^2-1)^2 - \frac{1}{2}\sum_{k=0}^{d-1}(k+1)^2 x_k^2)$, the exact 1D marginal normalizing constant for $x_0$ is $Z_{\mathrm{bimodal}} = \mathbf{0.609481}$ — replacing hardcoded `0.609` — and predictive densities should be averaged *after* normalizing $\exp(u^{(s)})/Z^{(s)}$ to avoid Jensen bias.)*

---

## `13.4` Langevin MCMC (`ULA` Bias vs `MALA`, $W_2$ Convergence) & Parallel Tempering

### 13.4.1 Overdamped Langevin SDE & Fokker–Planck PDE (`E-P0-14`)

Given a smooth target density $\pi(\mathbf{x}) \propto \exp(-U(\mathbf{x}))$ with potential $U(\mathbf{x}) = -\ln\tilde{\pi}(\mathbf{x})$ and score $\nabla\ln\pi(\mathbf{x}) = -\nabla U(\mathbf{x})$, the **overdamped Langevin SDE** is
$$d\mathbf{X}_t = -\nabla U(\mathbf{X}_t)\,dt + \sqrt{2}\,d\mathbf{B}_t = \nabla\ln\pi(\mathbf{X}_t)\,dt + \sqrt{2}\,d\mathbf{B}_t.$$
Here $\mathbf{b} = \nabla\ln\pi$ and $\sigma = \sqrt{2}$ (so $\frac{\sigma^2}{2} = 1$). Substituting into the Fokker–Planck PDE of §13.0 gives:
$$\frac{\partial \rho_t}{\partial t} = -\nabla \cdot \big(\rho_t \nabla\ln\pi\big) + \Delta \rho_t = \nabla \cdot \big(\rho_t \nabla U + \nabla\rho_t\big) = \nabla \cdot \!\left(\rho_t \nabla\ln\frac{\rho_t}{\pi}\right).$$
*(Resolves `E-P0-14`: `Part-IIB-Notes/4M24.tex` L487 writes $+\nabla\cdot(\rho_t\nabla\ln\pi) + \Delta\rho_t$ with the wrong `+` sign! Check stationarity at $\rho_t = \pi$: $-\nabla\cdot(\pi \frac{\nabla\pi}{\pi}) + \Delta\pi = -\nabla\cdot(\nabla\pi) + \Delta\pi = -\Delta\pi + \Delta\pi = 0$! With the wrong `+` sign it would give $2\Delta\pi \neq 0$.)*

### 13.4.2 Log-Concavity & Exponential $W_2$ Convergence

A density $\pi$ is **$m$-strongly log-concave** ($m > 0$, equivalently $U$ is $m$-strongly convex) if for all $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ and $\tau \in (0, 1)$,
$$\pi(\tau\mathbf{x} + (1-\tau)\mathbf{y}) \ge \pi(\mathbf{x})^\tau \pi(\mathbf{y})^{1-\tau} \exp\!\left(\frac{m}{2}\tau(1-\tau)\|\mathbf{x} - \mathbf{y}\|_2^2\right),$$
or, for $C^2$ potentials, $\nabla^2 U(\mathbf{x}) \succeq m\mathbf{I}$ (equivalently $\nabla^2 \ln\pi(\mathbf{x}) \preceq -m\mathbf{I}$) everywhere. Under $m$-strong log-concavity, the law $\rho_t$ of overdamped Langevin initialized at $\rho_0 = \delta_{\mathbf{x}}$ converges exponentially fast to $\pi$ in $W_2$ distance:
$$W_2(\rho_t, \pi) \le e^{-mt}\left\{\|\mathbf{x} - \mathbf{x}^*\|_2 + \sqrt{\frac{d}{m}}\right\}, \qquad \mathbf{x}^* = \arg\max_{\mathbf{x}}\pi(\mathbf{x}).$$

### 13.4.3 Unadjusted Langevin Algorithm (ULA) & Exact Gaussian Bias

Discretizing the Langevin SDE via Euler–Maruyama with step size **$\epsilon > 0$** (locally overriding `4M24`'s $\gamma$) yields the **Unadjusted Langevin Algorithm (ULA)**:
$$\mathbf{X}_{k+1} = \mathbf{X}_k + \epsilon\,\nabla\ln\pi(\mathbf{X}_k) + \sqrt{2\epsilon}\,\mathbf{W}_{k+1}, \qquad \mathbf{W}_{k+1} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mathbf{0}, \mathbf{I}_d).$$
Because Euler discretization is inexact, ULA targets a biased stationary law $\pi_\epsilon$ whose $W_2$ bias scales as $\mathcal{O}(\epsilon^{1/2})$ (for general smooth strongly log-concave targets).

**Theorem 13.9 (Exact ULA Stationary Covariance for Gaussian Targets).** *For $\pi(\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, the ULA recursion is stable if and only if $0 < \epsilon < 2\lambda_{\min}(\boldsymbol{\Sigma})$, in which case its exact stationary distribution is*
$$\pi_\epsilon = \mathcal{N}\!\left(\boldsymbol{\mu},\; \boldsymbol{\Sigma}_\epsilon\right), \qquad \boldsymbol{\Sigma}_\epsilon = \boldsymbol{\Sigma}\!\left(\mathbf{I} - \frac{\epsilon}{2}\boldsymbol{\Sigma}^{-1}\right)^{-1}.$$

*Proof.* Let $\mathbf{Y}_k = \mathbf{X}_k - \boldsymbol{\mu}$ and $\mathbf{M} = \mathbf{I} - \epsilon\boldsymbol{\Sigma}^{-1}$. Then $\mathbf{Y}_{k+1} = \mathbf{M}\mathbf{Y}_k + \sqrt{2\epsilon}\,\mathbf{W}_{k+1}$. Stability requires spectral radius $\rho(\mathbf{M}) < 1$, i.e., $|1 - \epsilon/\lambda_i| < 1 \iff 0 < \epsilon < 2\lambda_{\min}(\boldsymbol{\Sigma})$. At stationarity, $\boldsymbol{\Sigma}_\epsilon = \mathbf{M}\boldsymbol{\Sigma}_\epsilon\mathbf{M}^\top + 2\epsilon\mathbf{I}$:
$$\boldsymbol{\Sigma}_\epsilon - \big(\boldsymbol{\Sigma}_\epsilon - \epsilon\boldsymbol{\Sigma}^{-1}\boldsymbol{\Sigma}_\epsilon - \epsilon\boldsymbol{\Sigma}_\epsilon\boldsymbol{\Sigma}^{-1} + \epsilon^2\boldsymbol{\Sigma}^{-1}\boldsymbol{\Sigma}_\epsilon\boldsymbol{\Sigma}^{-1}\big) = 2\epsilon\mathbf{I}.$$
Since $\boldsymbol{\Sigma}_\epsilon$ commutes with $\boldsymbol{\Sigma}$, this simplifies to $\epsilon\big(2\boldsymbol{\Sigma}^{-1} - \epsilon\boldsymbol{\Sigma}^{-2}\big)\boldsymbol{\Sigma}_\epsilon = 2\epsilon\mathbf{I}$, hence
$$\boldsymbol{\Sigma}^{-1}\!\left(\mathbf{I} - \frac{\epsilon}{2}\boldsymbol{\Sigma}^{-1}\right)\boldsymbol{\Sigma}_\epsilon = \mathbf{I} \implies \boldsymbol{\Sigma}_\epsilon = \boldsymbol{\Sigma}\!\left(\mathbf{I} - \frac{\epsilon}{2}\boldsymbol{\Sigma}^{-1}\right)^{-1}. \quad \square$$
In the eigenbasis of $\boldsymbol{\Sigma}$, each eigenvalue is inflated strictly upward: $\lambda_{i,\epsilon} = \frac{\lambda_i}{1 - \epsilon/(2\lambda_i)} > \lambda_i$, with the **smallest** eigenvalue inflating fastest (destroying correlation along narrow ridges!).

#### Worked Example 13.7 — ULA Bias & MALA Step (`4M24/L12`)
Target $\pi(\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with $\boldsymbol{\mu} = (0.2, 0.2)^\top$, $\boldsymbol{\Sigma} = \begin{pmatrix} 1 & 0.8 \\ 0.8 & 1 \end{pmatrix}$. Eigenvalues: $\lambda_{\min} = 0.20$, $\lambda_{\max} = 1.80$, so the **hard stability ceiling is $\epsilon < 2(0.20) = \mathbf{0.40}$**.
- At $\epsilon = 0.05$: $\lambda_{1,\epsilon} = \mathbf{0.228571}$ ($1.14\times$), $\lambda_{2,\epsilon} = \mathbf{1.825352}$ ($1.01\times$), marginal variance $= 1.026962$, covariance $= 0.798390$, correlation drops slightly from $0.8000$ to $\mathbf{0.777429}$.
- At $\epsilon = 0.30$: $\lambda_{1,\epsilon} = \mathbf{0.800000}$ (**$4.00\times$ inflation!**), $\lambda_{2,\epsilon} = \mathbf{1.963636}$ ($1.09\times$), marginal variance $= 1.381818$, covariance $= 0.581818$, correlation collapses from $0.8000$ to **$\mathbf{0.421053}$** ($= 8/19$).

### 13.4.4 Metropolis-Adjusted Langevin Algorithm (MALA) & SGLD

To **eliminate** ULA discretization bias completely, apply an MH accept–reject step to the ULA proposal
$$q(\mathbf{y} \mid \mathbf{x}) = \mathcal{N}\!\big(\mathbf{y} \;\big|\; \mathbf{x} + \epsilon\nabla\ln\pi(\mathbf{x}),\; 2\epsilon\mathbf{I}_d\big) = (4\pi\epsilon)^{-d/2}\exp\!\left(-\frac{1}{4\epsilon}\big\|\mathbf{y} - \mathbf{x} - \epsilon\nabla\ln\pi(\mathbf{x})\big\|_2^2\right).$$
*(Resolves `E-P0-18`: `4M24/L12` Cell 17 omits the dimension $d$ in $(4\pi\epsilon)^{-d/2}$!)* Note that the normalizing constant $(4\pi\epsilon)^{-d/2}$ cancels inside the acceptance ratio $\alpha(\mathbf{x}, \mathbf{y}) = \min\!\left(1, \frac{\tilde{\pi}(\mathbf{y})q(\mathbf{x}\mid\mathbf{y})}{\tilde{\pi}(\mathbf{x})q(\mathbf{y}\mid\mathbf{x})}\right)$, yielding an **exact** $\pi$-invariant chain.

*Worked numeric MALA step* ($\epsilon = 0.3$, $\mathbf{x} = (0,0)^\top \to \mathbf{y} = (0.3, 0.1)^\top$ on Worked Example 13.7):
- $\ln\tilde{\pi}(\mathbf{x}) = -0.022222$, $\nabla\ln\pi(\mathbf{x}) = (0.111111, 0.111111)^\top$.
- $\ln\tilde{\pi}(\mathbf{y}) = -0.050000$, $\nabla\ln\pi(\mathbf{y}) = (-0.500000, 0.500000)^\top$.
- Forward/reverse log proposal densities: $\ln q(\mathbf{y}\mid\mathbf{x}) = -1.390014$, $\ln q(\mathbf{x}\mid\mathbf{y}) = -1.397885$.
- Log acceptance ratio: $(-0.050000 - 1.397885) - (-0.022222 - 1.390014) = -0.035648 \implies \alpha = \mathbf{0.964980}$.

| Method | Bias | Cost / Step | Optimal High-$d$ Step Scale | Optimal Accept Rate |
|---|---|---|---|---|
| Random-Walk MH | $0$ (exact) | $\mathcal{O}(n)$ | $\epsilon \propto d^{-1}$ | $23.4\%$ |
| **MALA** | $0$ (exact) | $\mathcal{O}(n)$ (grad + accept) | $\epsilon \propto d^{-1/3}$ | $57.4\%$ |
| **ULA** | $\mathcal{O}(\epsilon^{1/2})$ | $\mathcal{O}(n)$ (grad only) | Fixed / decaying $\epsilon_k$ | $100\%$ (no reject) |
| **SGLD** | Discretization + noise | $\mathcal{O}(B)$ minibatch | Decaying $\epsilon_k$, $\sum\epsilon_k=\infty, \sum\epsilon_k^2<\infty$ | $100\%$ (no reject) |

**Stochastic Gradient Langevin Dynamics (SGLD, Welling & Teh 2011):** For Bayesian posteriors $\pi(\mathbf{x}) \propto p(\mathbf{x})\prod_{i=1}^N p(\mathbf{y}_i \mid \mathbf{x})$, draw a minibatch $\mathcal{I}_k \subset \{1,\dots,N\}$ of size $B = |\mathcal{I}_k|$ and replace the full gradient with the unbiased estimator
$$\widehat{\nabla\ln\pi(\mathbf{X}_k)} = \nabla\ln p(\mathbf{X}_k) + \frac{N}{B}\sum_{i\in\mathcal{I}_k} \nabla\ln p(\mathbf{y}_i \mid \mathbf{X}_k),$$
updating $\mathbf{X}_{k+1} = \mathbf{X}_k + \epsilon_k\,\widehat{\nabla\ln\pi(\mathbf{X}_k)} + \sqrt{2\epsilon_k}\,\mathbf{W}_{k+1}$ without an MH test.

### 13.4.5 Parallel Tempering (Replica Exchange)

Local samplers (RWM, Gibbs, MALA, ULA) become trapped inside isolated modes separated by deep low-density valleys. **Parallel Tempering (PT)** constructs $R$ tempered distributions with inverse temperatures $1 = \beta_1 > \beta_2 > \dots > \beta_R > 0$ (locally scoped $\beta_r$, unrelated to LDA):
$$\pi_{\beta_r}(\mathbf{x}) \propto \tilde{\pi}(\mathbf{x})^{\beta_r} = \exp\!\big(-\beta_r U(\mathbf{x})\big).$$
Higher-temperature chains (smaller $\beta_r$) flatten barriers and traverse modes freely; the cold chain ($\beta_1 = 1$) targets the exact $\pi$. All $R$ chains evolve on the **augmented product target**
$$\Pi(\mathbf{x}_1, \dots, \mathbf{x}_R) = \prod_{r=1}^R \pi_{\beta_r}(\mathbf{x}_r).$$
Between local within-chain MCMC updates, propose swapping states $\mathbf{x}_i \leftrightarrow \mathbf{x}_j$ of adjacent chains $(i, j)$. Because the swap proposal is deterministic and self-inverse (symmetric), the MH swap acceptance probability is
$$\alpha_{\mathrm{swap}} = \min\!\left(1,\; \frac{\pi_{\beta_i}(\mathbf{x}_j)\,\pi_{\beta_j}(\mathbf{x}_i)}{\pi_{\beta_i}(\mathbf{x}_i)\,\pi_{\beta_j}(\mathbf{x}_j)}\right) = \min\!\Big(1,\; \exp\!\big((\beta_i - \beta_j)(U(\mathbf{x}_i) - U(\mathbf{x}_j))\big)\Big).$$
*(The intractable normalizing constants $Z_{\beta_i}, Z_{\beta_j}$ cancel identically! Proof of invariance: the product target ratio equals the expression above, and swapping satisfies detailed balance on $\Pi$, leaving every marginal $\pi_{\beta_r}$ — in particular $\pi_{\beta_1} = \pi$ — exact.)* Using the **deterministic even–odd schedule** (swap pairs $(0,1),(2,3),\dots$ on even steps and $(1,2),(3,4),\dots$ on odd steps) allows parallel execution of all swap evaluations at each iteration while diffusing states across the entire temperature ladder.

---

## `13.5` Continuous-Time Linear SDE Discretisation, OU Process, EKF, PED & Particle Filter ($O(T)$ Variance Bound, Fisher's Identity)

### 13.5.1 Continuous-Time Linear SDEs & Exact Ornstein–Uhlenbeck Discretization

Consider a continuous-time linear time-invariant SDE for latent state $\mathbf{z}(t) \in \mathbb{R}^K$ (`4F7_inference.tex`, converted to canonical $\mathbf{z}_t$/$\mathbf{x}_t$):
$$\dot{\mathbf{z}}(t) = \mathbf{F}\mathbf{z}(t) + \mathbf{L}\mathbf{W}(t),$$
where $\mathbf{W}(t)$ is white noise with $R_{\mathbf{W}\mathbf{W}}(\tau) = \sigma_W^2\delta(\tau)\mathbf{I}$. Taking the unilateral Laplace transform yields $s\bar{\mathbf{Z}}(s) - \mathbf{z}(0) = \mathbf{F}\bar{\mathbf{Z}}(s) + \mathbf{L}\bar{\mathbf{W}}(s)$, hence
$$\bar{\mathbf{Z}}(s) = (s\mathbf{I} - \mathbf{F})^{-1}\mathbf{z}(0) + (s\mathbf{I} - \mathbf{F})^{-1}\mathbf{L}\bar{\mathbf{W}}(s).$$
Inverting the Laplace transform using $\mathcal{L}^{-1}\{(s\mathbf{I} - \mathbf{F})^{-1}\} = e^{\mathbf{F}t}$ gives the exact solution over step $\Delta t$:
$$\mathbf{z}(t + \Delta t) = \underbrace{e^{\mathbf{F}\Delta t}}_{\mathbf{A}(\Delta t)}\mathbf{z}(t) + \underbrace{\int_0^{\Delta t} e^{\mathbf{F}(\Delta t - \tau)}\mathbf{L}\mathbf{W}(t+\tau)\,d\tau}_{\mathbf{v}_t \sim \mathcal{N}(\mathbf{0},\, \mathbf{Q}(\Delta t))}.$$
Using $\mathbb{E}[\mathbf{W}(\tau)\mathbf{W}(\tau')^\top] = \sigma_W^2\delta(\tau - \tau')\mathbf{I}$, the double integral collapses to the **exact discrete process-noise covariance**:
$$\mathbf{Q}(\Delta t) = \mathbb{E}[\mathbf{v}_t\mathbf{v}_t^\top] = \sigma_W^2 \int_0^{\Delta t} e^{\mathbf{F}(\Delta t - \tau)}\mathbf{L}\mathbf{L}^\top e^{\mathbf{F}^\top(\Delta t - \tau)}\,d\tau.$$

#### Worked Example 13.8 — Exact OU Process vs. Euler–Maruyama
For the scalar **Ornstein–Uhlenbeck (OU)** process ($\mathbf{F} = \rho < 0$, $\mathbf{L} = b$):
- **Exact transition:** $a_{\mathrm{exact}} = e^{\rho\Delta t}$, $q_{\mathrm{exact}} = -\frac{\sigma_W^2 b^2}{2\rho}(1 - e^{2\rho\Delta t})$.
- **Euler–Maruyama (1st-order Taylor):** $a_{\mathrm{Euler}} = 1 + \rho\Delta t$, $q_{\mathrm{Euler}} = \sigma_W^2 b^2 \Delta t$.
For $\rho = -1.0$, $b = 1.0$, $\sigma_W^2 = 1.0$, $\Delta t = 0.5$:
- Exact: $a_{\mathrm{exact}} = e^{-0.5} = \mathbf{0.606531}$, $q_{\mathrm{exact}} = \frac{1 - e^{-1}}{2} = \mathbf{0.316060}$.
- Euler–Maruyama: $a_{\mathrm{Euler}} = \mathbf{0.500000}$ (**$-17.56\%$ error**), $q_{\mathrm{Euler}} = \mathbf{0.500000}$ (**$+58.20\%$ error!**).

---

### 13.5.2 Innovations Derivation of the Scalar Kalman Filter & Stochastic Volatility HMM

For the scalar LGSSM $z_{t+1} = a_t z_t + v_t$, $x_t = c_t z_t + e_t$, where $v_t \sim \mathrm{WN}(0, q_t)$ and $e_t \sim \mathrm{WN}(0, r_t)$ are **zero-mean and uncorrelated** (not necessarily Gaussian or independent), let $K[U \mid \mathbf{x}_{1:t}]$ denote the **best linear predictor (BLP)** minimizing $\mathbb{E}[(U - h_0 - \sum_{i=1}^t h_i x_i)^2]$. The normal equations yield zero-mean error, orthogonality $\mathbb{E}[(U - K[U\mid\mathbf{x}_{1:t}])x_i] = 0$, linearity, invariance under invertible affine transforms of $\mathbf{x}_{1:t}$, and additivity over uncorrelated blocks.

Define the **innovation** $I_{t+1} = x_{t+1} - K[x_{t+1} \mid \mathbf{x}_{1:t}] = c_{t+1}(z_{t+1} - \hat{z}_{t+1\mid t}) + e_{t+1}$, which is uncorrelated with $\mathbf{x}_{1:t}$ and spans the same affine subspace together with $\mathbf{x}_{1:t}$ as $\mathbf{x}_{1:t+1}$:
1. **Prediction:** $\hat{z}_{t+1\mid t} = a_t \hat{z}_{t\mid t}$, with MSE $V_{t+1\mid t} = a_t^2 V_{t\mid t} + q_t$ (cross-term vanishes since $z_t - \hat{z}_{t\mid t} \perp v_t$).
2. **Innovation variance & covariance:** $S_{t+1} = \mathbb{E}[I_{t+1}^2] = c_{t+1}^2 V_{t+1\mid t} + r_{t+1}$, and $\mathbb{E}[z_{t+1}I_{t+1}] = c_{t+1}V_{t+1\mid t}$.
3. **Update:** Using additivity $K[z_{t+1}\mid \mathbf{x}_{1:t+1}] = K[z_{t+1}\mid \mathbf{x}_{1:t}] + K[z_{t+1}\mid I_{t+1}] - \mathbb{E}[z_{t+1}]$:
   $$\hat{z}_{t+1\mid t+1} = \hat{z}_{t+1\mid t} + \frac{c_{t+1}V_{t+1\mid t}}{S_{t+1}}I_{t+1}, \qquad V_{t+1\mid t+1} = V_{t+1\mid t} - \frac{c_{t+1}^2 V_{t+1\mid t}^2}{S_{t+1}} = \frac{V_{t+1\mid t}r_{t+1}}{c_{t+1}^2 V_{t+1\mid t} + r_{t+1}}.$$
Thus the Kalman filter is the **BLUE (minimum-MSE linear unbiased estimator)** for arbitrary uncorrelated white-noise processes, and the **exact Bayesian posterior** when noises and $z_1$ are Gaussian. *(Fixes `IIB-Notes/4F7` L362–363 typos where $\bar{\mu}_{k+1}$ replaced $\bar{\sigma}_{k+1}$ and $\bar{\sigma}_{k+1}^2$ replaced $\bar{\sigma}_{k+1}$ in the denominator.)*

**Non-Gaussian HMM Example — Stochastic Volatility (`IIB-Notes/4F7`):**
$$z_{t+1} = a z_t + b v_t, \qquad x_t = c \exp\!\left(\tfrac{z_t}{2}\right) e_t, \qquad v_t, e_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$
*(Fixes `IIB-Notes` L304 typo $aX_{k-1} \to aX_k$.)* Because the emission variance depends nonlinearly on $e^{z_t}$, exact filtering is intractable — motivating EKF and Particle Filters below.

---

### 13.5.3 Prediction Error Decomposition (PED) & Extended Kalman Filter (EKF)

**Prediction Error Decomposition (`E-P0-14`):** By the chain rule of probability, the exact marginal likelihood of observations $\mathbf{x}_{1:T}$ given parameters $\boldsymbol{\theta}$ factors directly from Kalman one-step predictive densities:
$$p(\mathbf{x}_{1:T} \mid \boldsymbol{\theta}) = p(\mathbf{x}_1 \mid \boldsymbol{\theta})\prod_{t=1}^{T-1} p(\mathbf{x}_{t+1} \mid \mathbf{x}_{1:t}, \boldsymbol{\theta}),$$
where $p(\mathbf{x}_{t} \mid \mathbf{x}_{1:t-1}, \boldsymbol{\theta}) = \mathcal{N}\!\big(\mathbf{x}_t \;\big|\; \mathbf{C}_t\hat{\mathbf{z}}_{t\mid t-1},\; \mathbf{S}_t\big)$ with $\mathbf{S}_t = \mathbf{C}_t\mathbf{V}_{t\mid t-1}\mathbf{C}_t^\top + \mathbf{R}_t$. *(Resolves `E-P0-14`: `Part-IIB-Notes/4F7_inference.tex` L159 omits the $t=1$ factor $p(\mathbf{x}_1 \mid \boldsymbol{\theta})$!)*

**Extended Kalman Filter (EKF):** For a nonlinear state-space model
$$\mathbf{z}_t = \mathbf{a}(\mathbf{z}_{t-1}, \mathbf{v}_t), \quad \mathbf{v}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_t), \qquad \mathbf{x}_t = \mathbf{c}(\mathbf{z}_t, \mathbf{e}_t), \quad \mathbf{e}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_t),$$
apply first-order multivariate Taylor expansions around $(\mathbf{z}^*, \mathbf{0}) = (\hat{\mathbf{z}}_{t-1\mid t-1}, \mathbf{0})$ and $(\mathbf{z}^+, \mathbf{0}) = (\hat{\mathbf{z}}_{t\mid t-1}, \mathbf{0})$:
$$\mathbf{A}_t = \left.\frac{\partial\mathbf{a}}{\partial\mathbf{z}}\right|_{(\mathbf{z}^*,\mathbf{0})}, \quad \mathbf{G}_t = \left.\frac{\partial\mathbf{a}}{\partial\mathbf{v}}\right|_{(\mathbf{z}^*,\mathbf{0})}, \qquad \mathbf{C}_t = \left.\frac{\partial\mathbf{c}}{\partial\mathbf{z}}\right|_{(\mathbf{z}^+,\mathbf{0})}, \quad \mathbf{H}_t = \left.\frac{\partial\mathbf{c}}{\partial\mathbf{e}}\right|_{(\mathbf{z}^+,\mathbf{0})}.$$
Substituting into the linear Kalman recursions gives the **EKF**:
- **Predict:** $\hat{\mathbf{z}}_{t\mid t-1} = \mathbf{a}(\hat{\mathbf{z}}_{t-1\mid t-1}, \mathbf{0})$, $\quad \mathbf{V}_{t\mid t-1} = \mathbf{A}_t\mathbf{V}_{t-1\mid t-1}\mathbf{A}_t^\top + \mathbf{G}_t\mathbf{Q}_t\mathbf{G}_t^\top$.
- **Update:** $\mathbf{S}_t = \mathbf{C}_t\mathbf{V}_{t\mid t-1}\mathbf{C}_t^\top + \mathbf{H}_t\mathbf{R}_t\mathbf{H}_t^\top$, $\quad \mathbf{K}_t = \mathbf{V}_{t\mid t-1}\mathbf{C}_t^\top\mathbf{S}_t^{-1}$,
  $$\hat{\mathbf{z}}_{t\mid t} = \hat{\mathbf{z}}_{t\mid t-1} + \mathbf{K}_t\big(\mathbf{x}_t - \mathbf{c}(\hat{\mathbf{z}}_{t\mid t-1}, \mathbf{0})\big), \qquad \mathbf{V}_{t\mid t} = (\mathbf{I} - \mathbf{K}_t\mathbf{C}_t)\mathbf{V}_{t\mid t-1}.$$

#### Worked Example 13.9 — 2-Step Nonlinear EKF & PED Erratum (`E-P0-14`)
Model: $z_t = \sin(z_{t-1}) + v_t$ ($Q = 0.1$), $x_t = z_t^2 + e_t$ ($R = 0.25$), $z_0 \sim \mathcal{N}(1.0, 0.2)$, observations $x_1 = 0.8$, $x_2 = 0.5$.
- **$t = 1$:** $\hat{z}_{1\mid 0} = \sin(1.0) = 0.841471$, $A_1 = \cos(1.0) = 0.540302$, $V_{1\mid 0} = (0.540302)^2(0.2) + 0.1 = 0.158385$; $\hat{x}_{1\mid 0} = 0.708073$, $C_1 = 2(0.841471) = 1.682942$, $S_1 = 0.698594$, $K_1 = 0.381557 \implies \hat{z}_{1\mid 1} = \mathbf{0.876546}$, $V_{1\mid 1} = \mathbf{0.056680}$, $\ln p(x_1) = \mathbf{-0.745644}$ nats.
- **$t = 2$:** $\hat{z}_{2\mid 1} = 0.768534$, $A_2 = 0.639809$, $V_{2\mid 1} = 0.123202$; $\hat{x}_{2\mid 1} = 0.590644$, $C_2 = 1.537067$, $S_2 = 0.541075$, $K_2 = 0.349989 \implies \hat{z}_{2\mid 2} = \mathbf{0.736809}$, $V_{2\mid 2} = \mathbf{0.056925}$, $\ln p(x_2 \mid x_1) = \mathbf{-0.619432}$ nats.
- **Full log-PED:** $-0.745644 + (-0.619432) = \mathbf{-1.365076}$ nats. Dropping $p(x_1)$ (`4F7_inference` L159) yields $-0.619432$, an error of **$+0.745644$ nats** (factor $2.11\times$ in likelihood)!

---

### 13.5.4 Particle Filters: SIS, Multinomial Resampling Unbiasedness & SISR

For general nonlinear/non-Gaussian HMMs with transition $f(\mathbf{z}_t \mid \mathbf{z}_{t-1})$ and emission $g(\mathbf{x}_t \mid \mathbf{z}_t)$, the target path posterior is
$$\pi_t(\mathbf{z}_{0:t}) = p(\mathbf{z}_{0:t} \mid \mathbf{x}_{0:t}) \propto p(\mathbf{z}_0)g(\mathbf{x}_0 \mid \mathbf{z}_0)\prod_{s=1}^t f(\mathbf{z}_s \mid \mathbf{z}_{s-1})g(\mathbf{x}_s \mid \mathbf{z}_s).$$
Using a Markov proposal $q_t(\mathbf{z}_{0:t}) = q_0(\mathbf{z}_0)\prod_{s=1}^t q_s(\mathbf{z}_s \mid \mathbf{z}_{s-1}, \mathbf{x}_s)$, the unnormalized **Sequential Importance Sampling (SIS)** weights satisfy the exact recursion:
$$\tilde{w}_t^{(i)} = \tilde{w}_{t-1}^{(i)}\,u_t^{(i)}, \qquad u_t^{(i)} = \frac{f(\mathbf{z}_t^{(i)} \mid \mathbf{z}_{t-1}^{(i)})\,g(\mathbf{x}_t \mid \mathbf{z}_t^{(i)})}{q_t(\mathbf{z}_t^{(i)} \mid \mathbf{z}_{t-1}^{(i)}, \mathbf{x}_t)}, \qquad \mathbf{z}_t^{(i)} \sim q_t(\cdot \mid \mathbf{z}_{t-1}^{(i)}, \mathbf{x}_t).$$
*(Fixes `IIB-Notes/4F7` L453 typo $w_{n+1}^{(i)} = w_{n+1}^{(i)} u_{n+1}^{(i)}$ and $y_n \to y_{n+1}$.)*
- **Bootstrap filter:** $q_t(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_t) = f(\mathbf{z}_t \mid \mathbf{z}_{t-1}) \implies u_t^{(i)} = g(\mathbf{x}_t \mid \mathbf{z}_t^{(i)})$.
- **Locally optimal proposal:** $q_t(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_t) = p(\mathbf{z}_t \mid \mathbf{z}_{t-1}, \mathbf{x}_t) \implies u_t^{(i)} = p(\mathbf{x}_t \mid \mathbf{z}_{t-1}^{(i)})$.

Without resampling, **weight degeneracy** concentrates all normalized weight onto a single particle exponentially fast. **Multinomial resampling** corrects this: let $W_t = \sum_{j=1}^N \tilde{w}_t^{(j)}$ and normalized weights $w_t^{(j)} = \tilde{w}_t^{(j)} / W_t$. Draw ancestor indices $J_1, \dots, J_N \stackrel{\text{i.i.d.}}{\sim} \mathrm{Cat}(w_t^{(1)}, \dots, w_t^{(N)})$, set $\bar{\mathbf{z}}_{0:t}^{(i)} = \mathbf{z}_{0:t}^{(J_i)}$, and reset all unnormalized weights to $\bar{w}_t^{(i)} = W_t / N$ (normalized: $1/N$).

**Proof of Resampling Unbiasedness (`IIB-Notes/4F7`).** Assume $\mathbb{E}\!\big[\frac{1}{N}\sum_{j=1}^N \tilde{w}_t^{(j)} h(\mathbf{z}_{0:t}^{(j)})\big] = \int h\,\tilde{\pi}_t\,d\mathbf{z}_{0:t}$. Conditioning on the pre-resampling particles and weights $\mathcal{F}_t$, each resampled particle satisfies
$$\mathbb{E}\!\left[\bar{w}_t^{(i)}\,h(\bar{\mathbf{z}}_{0:t}^{(i)}) \;\middle|\; \mathcal{F}_t\right] = \frac{W_t}{N}\sum_{j=1}^N \frac{\tilde{w}_t^{(j)}}{W_t}\,h(\mathbf{z}_{0:t}^{(j)}) = \frac{1}{N}\sum_{j=1}^N \tilde{w}_t^{(j)}\,h(\mathbf{z}_{0:t}^{(j)}).$$
By the Tower rule, taking the outer expectation preserves unbiasedness exactly (and by extension, **SISR** yields an unbiased marginal likelihood estimator $\hat{p}(\mathbf{x}_{0:T}) = \frac{W_T}{N}$: $\mathbb{E}[\hat{p}(\mathbf{x}_{0:T})] = p(\mathbf{x}_{0:T})$!). $\square$

*(Practical tip: trigger resampling adaptively only when $\mathrm{ESS}_t = 1/\sum_{i=1}^N (w_t^{(i)})^2 < N/2$ to reduce Monte Carlo resampling variance.)*

#### Worked Example 13.10 — 2-Step Bootstrap Particle Filter ($N = 3$)
Model: $z_t = 0.8 z_{t-1} + v_t$ ($Q = 0.5$), $x_t = z_t + e_t$ ($R = 0.5$), observations $x_0 = 0.4, x_1 = 0.6$.
- **$t = 0$:** Particles $z_0^{(1:3)} = [-0.5, 0.2, 1.0]$. Likelihoods $\tilde{w}_0 = g(0.4 \mid z_0^{(i)}) = [0.250984, 0.542067, 0.393622]$, $W_0 = \mathbf{1.186673}$, normalized $w_0 = [0.211502, 0.456796, 0.331702]$, $\mathrm{ESS}_0 = \mathbf{2.7516}$, $\hat{\mathbb{E}}[z_0 \mid x_0] = \mathbf{0.317310}$.
- **Resample & propagate ($t = 1$):** Reset unnormalized weights to $W_0/3 = 0.395558$; suppose propagated particles are $z_1^{(1:3)} = [-0.1, 0.5, 0.9]$. Incremental weights $u_1 = g(0.6 \mid z_1^{(i)}) = [0.345637, 0.558576, 0.515630]$, updated $\tilde{w}_1 = (W_0/3)\,u_1$, $W_1 = \mathbf{0.561630}$, normalized $w_1 = [0.243433, 0.393407, 0.363160]$, $\mathrm{ESS}_1 = \mathbf{2.8909}$, $\hat{\mathbb{E}}[z_1 \mid x_{0:1}] = \mathbf{0.499204}$.
- **Marginal likelihood estimate:** $\hat{p}(x_{0:1}) = W_1 / 3 = (W_0/3)(\bar{u}_1) = \mathbf{0.187210}$.

---

### 13.5.5 SISR Relative Variance $\mathcal{O}(T)$ Bound Proof (`IIB-Notes/4F7`)

Using $\bar{w}_{t-1}^{(i)} = W_{t-1}/N$, the SISR marginal likelihood estimator factors as a product of step averages:
$$\hat{p}(\mathbf{x}_{0:T}) = \frac{W_T}{N} = \left(\frac{1}{N}\sum_{i=1}^N \frac{p(\mathbf{z}_0^{(i)})g(\mathbf{x}_0\mid\mathbf{z}_0^{(i)})}{q_0(\mathbf{z}_0^{(i)})}\right)\prod_{t=1}^T \left(\frac{1}{N}\sum_{i=1}^N u_t^{(i)}\right).$$
**Theorem 13.10 (SISR Variance Scaling, i.i.d. Benchmark).** *Suppose latent states are i.i.d. $p(\mathbf{z}_t)$ and $q_t = p(\mathbf{z}_t)$, so $u_t^{(i)} = g(\mathbf{x}_t \mid \mathbf{z}_t^{(i)})$ and $p(\mathbf{x}_{0:T}) = \prod_{t=0}^T p(\mathbf{x}_t)$. Let $U_t = \sum_{i=1}^N g(\mathbf{x}_t \mid \mathbf{z}_t^{(i)})$ and $c_t = \mathrm{Var}\!\left[\frac{g(\mathbf{x}_t\mid\mathbf{z}_t)}{p(\mathbf{x}_t)}\right]$. Then*
$$\frac{\mathrm{Var}\!\big[W_T / N\big]}{p(\mathbf{x}_{0:T})^2} < \exp\!\left(\frac{1}{N}\sum_{t=0}^T c_t\right) - 1.$$

*Proof.* Since $W_T/N = \prod_{t=0}^T (U_t/N)$ is unbiased and the factors are independent across $t$:
$$\frac{\mathrm{Var}[W_T/N]}{p(\mathbf{x}_{0:T})^2} = \frac{\mathbb{E}[(W_T/N)^2]}{p(\mathbf{x}_{0:T})^2} - 1 = \prod_{t=0}^T \mathbb{E}\!\left[\left(\frac{U_t}{N p(\mathbf{x}_t)}\right)^2\right] - 1.$$
Because $\mathbb{E}\!\left[\frac{U_t}{Np(\mathbf{x}_t)}\right] = 1$ and $U_t$ is a sum of $N$ i.i.d. variables,
$$\mathbb{E}\!\left[\left(\frac{U_t}{Np(\mathbf{x}_t)}\right)^2\right] = 1 + \mathrm{Var}\!\left[\frac{U_t}{Np(\mathbf{x}_t)}\right] = 1 + \frac{c_t}{N} < \exp\!\left(\frac{c_t}{N}\right).$$
*(Fixes `IIB-Notes/4F7` L525 typo writing $c_0/N$ instead of $c_n/N$!)* Multiplying over $t = 0, \dots, T$ yields $\prod_{t=0}^T e^{c_t/N} - 1 = \exp\!\big(\frac{1}{N}\sum_{t=0}^T c_t\big) - 1$. $\square$

**Key takeaway:** To maintain bounded relative variance as time-series length $T$ grows, **you must scale $N = \mathcal{O}(T)$** (linearly in $T$, vs. exponentially in $T$ for unresampled SIS!). For example, with $c_t = 0.5$ across $100$ steps ($\sum_{t=0}^{99} c_t = 50$): $N=100$ gives bound $0.648721$; $N=1000$ gives $0.051271$; $N=5000$ gives $0.010050$.

---

### 13.5.6 HMM Parameter Calibration: Fisher's Identity & Exponential-Family EM

Let $\mathcal{L}(\boldsymbol{\theta}) = \ln p_{\boldsymbol{\theta}}(\mathbf{x}_{0:T})$. In **stochastic approximation** (Robbins–Monro), update $\boldsymbol{\theta}^{(i+1)} = \boldsymbol{\theta}^{(i)} + \eta_i \widehat{\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}^{(i)})}$ with positive step sizes satisfying $\sum_i \eta_i = \infty$ and $\sum_i \eta_i^2 < \infty$ (e.g., $\eta_i = i^{-\kappa}$, $\kappa \in (0.5, 1]$).

**Theorem 13.11 (Fisher's Identity).** *Under standard regularity allowing interchange of differentiation and integration,*
$$\nabla_{\boldsymbol{\theta}} \ln p_{\boldsymbol{\theta}}(\mathbf{x}_{0:T}) = \mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}\mid\mathbf{x}_{0:T})}\!\Big[\nabla_{\boldsymbol{\theta}} \ln p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})\Big].$$

*Proof.* Differentiate the marginal likelihood directly:
$$\begin{aligned}
\nabla_{\boldsymbol{\theta}} \ln p_{\boldsymbol{\theta}}(\mathbf{x}_{0:T})
&= \frac{1}{p_{\boldsymbol{\theta}}(\mathbf{x}_{0:T})}\int \nabla_{\boldsymbol{\theta}} p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})\,d\mathbf{z}_{0:T} \\
&= \int \frac{\nabla_{\boldsymbol{\theta}} p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})}{p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})}\cdot\frac{p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})}{p_{\boldsymbol{\theta}}(\mathbf{x}_{0:T})}\,d\mathbf{z}_{0:T} \\
&= \int \Big(\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})\Big)\,p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T} \mid \mathbf{x}_{0:T})\,d\mathbf{z}_{0:T}. \quad \square
\end{aligned}$$
For a parameterized HMM, the complete-data score decomposes additively across time:
$$\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T}) = \nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(\mathbf{z}_0) + \nabla_{\boldsymbol{\theta}}\ln g_{\boldsymbol{\theta}}(\mathbf{x}_0\mid\mathbf{z}_0) + \sum_{t=1}^T \Big(\nabla_{\boldsymbol{\theta}}\ln f_{\boldsymbol{\theta}}(\mathbf{z}_t\mid\mathbf{z}_{t-1}) + \nabla_{\boldsymbol{\theta}}\ln g_{\boldsymbol{\theta}}(\mathbf{x}_t\mid\mathbf{z}_t)\Big),$$
allowing particle-filter estimation of the score directly from weighted trajectories! *(Note: `IIB-Notes/4F7` L559 omits the $t=0$ term.)*

**EM & Exponential-Family HMMs:** Defining $\mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}') = \mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}\mid\mathbf{x}_{0:T})}[\ln p_{\boldsymbol{\theta}'}(\mathbf{z}_{0:T}, \mathbf{x}_{0:T})]$, Jensen's inequality (non-negativity of KL) gives
$$\ln p_{\boldsymbol{\theta}'}(\mathbf{x}_{0:T}) - \ln p_{\boldsymbol{\theta}}(\mathbf{x}_{0:T}) = \mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}') - \mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}) + D_{\mathrm{KL}}\!\big(p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x}) \,\|\, p_{\boldsymbol{\theta}'}(\mathbf{z}\mid\mathbf{x})\big) \ge \mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}') - \mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}).$$
If the transition-emission pair lies in an exponential family $f_{\boldsymbol{\theta}}(\mathbf{z}_t\mid\mathbf{z}_{t-1})g_{\boldsymbol{\theta}}(\mathbf{x}_t\mid\mathbf{z}_t) = h(\mathbf{z}_{t-1}, \mathbf{z}_t, \mathbf{x}_t)\exp\!\big(\boldsymbol{\psi}(\boldsymbol{\theta})^\top \mathbf{S}(\mathbf{z}_{t-1}, \mathbf{z}_t, \mathbf{x}_t) - m(\boldsymbol{\theta})\big)$ (using $\boldsymbol{\psi}$ for natural parameters to avoid clash with $\boldsymbol{\phi}_k$), the M-step reduces to maximizing
$$\boldsymbol{\psi}(\boldsymbol{\theta}')^\top \bar{\mathbf{S}} - T\,m(\boldsymbol{\theta}'), \qquad \bar{\mathbf{S}} = \mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{z}_{0:T}\mid\mathbf{x}_{0:T})}\!\left[\sum_{t=1}^T \mathbf{S}(\mathbf{z}_{t-1}, \mathbf{z}_t, \mathbf{x}_t)\right].$$
*(Resolves `IIB-Notes/4F7` L595 sign typo writing $+ (k+1)m(\theta')$ instead of $- (k+1)m(\theta')$.)* Finally, Fisher's Identity links gradient ascent and EM directly:
$$\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}) = \left.\nabla_{\boldsymbol{\theta}'}\mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}')\right|_{\boldsymbol{\theta}' = \boldsymbol{\theta}},$$
so gradient ascent replaces the full M-step maximization with one local ascent step on $\mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}')$.

---
## Companion Lab `L15` — MCMC, pCN, MALA, Parallel Tempering & Hierarchical MH

> **Sources:** `4M24/Lecture_{01,02,05,06_gibbs,06_probit,10,11,12,14}.ipynb`, `comp0171/weekly-exercises-w-sols/2. Bent-Coins-Demo.ipynb`, `comp0171/coursework-1/(Part 1) Seven scientists.ipynb`
> **Stack:** Python 3.12 (`numpy`, `scipy.stats`, `scipy.integrate`, `torch`, `matplotlib`) — **`[RUNTIME UNVERIFIED — offline VM]`**
> **Errata Fixed in This Lab:** `E-P0-16` (Kakutani/RND), `E-P0-17` (missing `exp`, Fourier `(i+1)/2` & `a_0/2`, trace-class prior, Jensen-free average, exact `0.609481`), `E-P0-18` (`list += ndarray`, `TN_{(-inf,0)}`, histogram tie crash, `1001` hardcode, MALA `d`), `E-P0-29` (`0.15` vs `0.1`, missing LogNormal Hastings ratio, stale `mu_chain` plot), `E-P1-04` (`np.int`/`np.float`), `E-P2-14` (`density=True`, `eigh` + `np.sqrt(w)`).

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — Rare-Event IS & SNIS Bent-Coins:**
   - Implement `rare_event_is(n_samples, mode)` comparing shifted `Exp(rate=0.5)` (finite variance) vs. `Normal(25, 1)` (infinite theoretical variance) for $P(T \ge 25) = e^{-25}$.
   - Implement SNIS with `torch.logsumexp` on the 21 coin flips (`shape (21,)`) using `N=5000` uniform proposals (`shape (5000,)`).
   - *Expected outputs:* `weights.sum() ≈ 1.0`, `E[mu] ≈ 0.6087 ± 0.01`, `Z_hat ≈ 2.23e-7`, `ESS ≈ 1800`.
   - *Hint:* Compute `log_w = log_joint(proposals, x[:, None]) - proposal.log_prob(proposals)` on `(5000,)` and subtract `torch.logsumexp(log_w, dim=-1)`.

2. **Milestone 2 — Fixed Seven Scientists Hierarchical MH:**
   - Fix `mcmc_step` so the reverse proposal reuses `get_mcmc_proposal(mu_prime, sigma_prime)` instead of hard-coding `scale=0.15` (`E-P0-29`).
   - Fix `mcmc_step_hyperparams` to include the LogNormal Hastings ratio `rev_q_a.log_prob(alpha) - q_a.log_prob(alpha_prime)` (and same for `beta`).
   - *Expected shapes:* `mu_chain: (N_iters+1,)`, `sigma_chain: (N_iters+1, 7)`, `alpha_chain, beta_chain: (N_iters+1,)`.
   - *Hint:* Plot `new_mu_chain` (not stale `mu_chain`!) in the hyperparameter diagnostic.

3. **Milestone 3 — Fixed Albert–Chib Bayesian Probit Gibbs:**
   - Cast `initial = np.array([1.0, 1.0, 1.0], dtype=float)` before `beta += nu * g` (`E-P0-18`).
   - Replace the hanging rejection `while` loop with `scipy.stats.truncnorm.rvs` using standardized bounds `(a - mu, b - mu)` (`shape (N,)`).
   - Support an optional Gaussian prior precision `prior_prec` (default `1.0 * I_3`) so separable data never diverges.
   - *Expected shapes:* `w_samples: (n_samples, 3)`, `z_samples: (n_samples, N)`. Use `b0[np.argmax(n0)]` (tie-safe) instead of `b0[np.where(n0 == n0.max())]`.

4. **Milestone 4 — Fixed Kakutani RND & pCN vs. GRW Mesh-Refinement Sweep:**
   - Compute `dmu/dnu` (not `dnu/dmu`) over `k = 1, ..., d` with `beta_k = 2**(-k)` vs. `beta_k = 1.0` in log space before exponentiating (`E-P0-16`).
   - Fix the Fourier log-density helper `u_fourier(x, xi)` to use `xi[0] / 2.0` for DC and frequency `(i + 1) // 2` for odd indices `i` (`E-P0-17`).
   - Run the bimodal pCN vs. GRW sweep across `dims = [10, 40, 160]` and `bs = np.logspace(-3, 0, 10)` using trace-class prior `std_k = 1.0 / (k + 1)`.
   - *Expected output:* GRW acceptance collapses sharply with increasing `d` at fixed `beta_pcn`, while **pCN acceptance curves overlap across `d = 10, 40, 160`**.

5. **Milestone 5 — ULA Bias, Exact MALA & Parallel Tempering:**
   - Verify empirical ULA covariance on the $\rho = 0.8$ 2D Gaussian matches `ULA_cov(Sigma, eps)` for `eps in [0.05, 0.30]`, using `np.linalg.eigh` and `np.sqrt(w)` covariance arrows.
   - Implement exact $d$-dimensional MALA (log-scale acceptance, zero bias at `eps = 0.30`).
   - Implement Parallel Tempering with deterministic even–odd swaps (`dtype=float`, log-space swap ratio, `density=True` histograms — `E-P1-04`, `E-P2-14`).

---

### Verification & Reference `SOLUTIONS` — Lab `L15`

*(Runtime execution of third-party libraries tagged `[RUNTIME UNVERIFIED — offline VM]`; syntax verified via `ast.parse` and `py_compile`.)*

```python
# L15_solutions.py — Reference solutions (numpy, scipy, torch)
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm, truncnorm
import torch
import torch.distributions as dist


# --- Milestone 1: Rare-Event IS & SNIS Bent-Coins ---
def rare_event_is(n_samples: int = 2000, mode: str = "shifted_exp", seed: int = 0) -> float:
    """Estimate P(T >= 25) = exp(-25) for T ~ Exp(1)."""
    rng = np.random.default_rng(seed)
    threshold = 25.0
    if mode == "shifted_exp":
        lam = 0.5  # heavier tail than target -> strictly finite variance
        u = rng.exponential(scale=1.0 / lam, size=n_samples)
        x = threshold + u
        log_w = -x - (np.log(lam) - lam * u)
    elif mode == "normal":
        # Unbiased, but E_q[w^2] = +inf (lighter tail than Exp(1))
        x = rng.normal(loc=threshold, scale=1.0, size=n_samples)
        mask = x >= threshold
        log_w = np.full(n_samples, -np.inf)
        log_w[mask] = -x[mask] - norm.logpdf(x[mask], loc=threshold, scale=1.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return float(np.exp(logsumexp(log_w) - np.log(n_samples)))


def bent_coins_snis(n_proposals: int = 5000, seed: int = 0) -> dict:
    """SNIS for 21 coin flips with Uniform(0,1) prior (comp0171)."""
    torch.manual_seed(seed)
    x = torch.tensor(
        [1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1],
        dtype=torch.float32,
    )  # shape (21,)
    q = dist.Uniform(0.0, 1.0)
    mu = q.sample((n_proposals,))  # shape (5000,)
    log_prior = dist.Uniform(0.0, 1.0, validate_args=False).log_prob(mu)
    log_lik = dist.Bernoulli(probs=mu).log_prob(x[:, None]).sum(dim=0)
    log_u_w = log_prior + log_lik - q.log_prob(mu)
    lse = torch.logsumexp(log_u_w, dim=-1)
    weights = torch.exp(log_u_w - lse)  # shape (5000,)
    ess = float(1.0 / (weights @ weights).item())
    return {
        "E_mu": float((weights @ mu).item()),
        "log_Z_hat": float((lse - np.log(n_proposals)).item()),
        "ESS": ess,
        "weights_sum": float(weights.sum().item()),
    }


# --- Milestone 2: Fixed Seven Scientists Hierarchical MH (E-P0-29) ---
MEASUREMENTS = torch.tensor(
    [-27.020, 3.570, 8.191, 9.898, 9.603, 9.945, 10.056], dtype=torch.float32
)


def log_joint_7sci(mu: torch.Tensor, sigma: torch.Tensor, alpha: float = 50.0, beta: float = 0.5) -> torch.Tensor:
    if torch.any(sigma <= 0) or alpha <= 0 or beta <= 0:
        return torch.tensor(-torch.inf)
    lp_mu = dist.Normal(0.0, alpha).log_prob(mu)
    lp_sig = dist.Exponential(rate=beta).log_prob(sigma).sum()
    ll = dist.Normal(mu, sigma).log_prob(MEASUREMENTS).sum()
    return lp_mu + lp_sig + ll


def get_mcmc_proposal(mu: torch.Tensor, sigma: torch.Tensor, scale: float = 0.1):
    q_mu = dist.Normal(loc=mu, scale=scale)
    q_sigma = dist.LogNormal(loc=torch.log(sigma), scale=scale)
    return q_mu, q_sigma


def mcmc_step_7sci(mu: torch.Tensor, sigma: torch.Tensor, alpha: float = 50.0, beta: float = 0.5, scale: float = 0.1):
    q_mu, q_sigma = get_mcmc_proposal(mu, sigma, scale=scale)
    mu_p = q_mu.sample()
    sigma_p = q_sigma.sample()

    # FIX E-P0-29: reuse get_mcmc_proposal (same scale, NOT hardcoded 0.15!)
    rev_q_mu, rev_q_sigma = get_mcmc_proposal(mu_p, sigma_p, scale=scale)

    log_q_fwd = q_mu.log_prob(mu_p) + q_sigma.log_prob(sigma_p).sum()
    log_q_rev = rev_q_mu.log_prob(mu) + rev_q_sigma.log_prob(sigma).sum()
    log_ratio = (
        log_joint_7sci(mu_p, sigma_p, alpha, beta) + log_q_rev
        - log_joint_7sci(mu, sigma, alpha, beta) - log_q_fwd
    )
    if torch.log(torch.rand(())).item() < float(log_ratio.item()):
        return mu_p, sigma_p, True
    return mu, sigma, False


def mcmc_step_hyperparams_7sci(
    mu: torch.Tensor, sigma: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, scale: float = 0.1
):
    q_a = dist.LogNormal(torch.log(alpha), scale)
    q_b = dist.LogNormal(torch.log(beta), scale)
    alpha_p = q_a.sample()
    beta_p = q_b.sample()

    # FIX E-P0-29: include asymmetric LogNormal Hastings ratio!
    rev_q_a = dist.LogNormal(torch.log(alpha_p), scale)
    rev_q_b = dist.LogNormal(torch.log(beta_p), scale)
    log_hastings = (
        rev_q_a.log_prob(alpha) - q_a.log_prob(alpha_p)
        + rev_q_b.log_prob(beta) - q_b.log_prob(beta_p)
    )
    lp_cur = log_joint_7sci(mu, sigma, alpha, beta) + dist.Gamma(1.0, 1.0).log_prob(alpha) + dist.Gamma(2.0, 1.0).log_prob(beta)
    lp_new = log_joint_7sci(mu, sigma, alpha_p, beta_p) + dist.Gamma(1.0, 1.0).log_prob(alpha_p) + dist.Gamma(2.0, 1.0).log_prob(beta_p)

    if torch.log(torch.rand(())).item() < float((lp_new - lp_cur + log_hastings).item()):
        return alpha_p, beta_p, True
    return alpha, beta, False


# --- Milestone 3: Fixed Albert-Chib Bayesian Probit Gibbs (E-P0-18) ---
def sample_probit_gibbs(
    X: np.ndarray, y: np.ndarray, n_iters: int = 1000, prior_prec: float = 1.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """X: (N, D) with intercept col; y: (N,) in {0, 1}."""
    rng = np.random.default_rng(seed)
    n_obs, dim = X.shape
    cov = np.linalg.inv(X.T @ X + prior_prec * np.eye(dim))
    w = rng.normal(size=dim).astype(float)  # FIX: ndarray, not Python list
    w_chain = np.zeros((n_iters, dim), dtype=float)
    z_chain = np.zeros((n_iters, n_obs), dtype=float)

    for s in range(n_iters):
        lin = X @ w
        a = np.where(y == 1, -lin, -np.inf)
        b = np.where(y == 1, np.inf, -lin)
        # Inverse-CDF truncated normal draw (never hangs on extreme tails)
        z = truncnorm.rvs(a, b, loc=lin, scale=1.0, random_state=rng)
        mean = cov @ (X.T @ z)
        w = rng.multivariate_normal(mean=mean, cov=cov)
        w_chain[s] = w
        z_chain[s] = z
    return w_chain, z_chain


# --- Milestone 4: Fixed Kakutani RND & pCN vs GRW (E-P0-16, E-P0-17) ---
def eval_rnd_mu_over_nu(dims: list[int], n_samples: int = 3000, bounded: bool = True, seed: int = 0) -> list[float]:
    """Compute E_nu[dmu/dnu] for nu_k=N(0,1), mu_k=N(0, 1+beta_k), k=1..d."""
    rng = np.random.default_rng(seed)
    out = []
    for d in dims:
        ks = np.arange(1, d + 1, dtype=float)  # FIX: k>=1 avoids beta_0=1 inf variance
        betas = 2.0 ** (-ks) if bounded else np.ones(d, dtype=float)
        x = rng.standard_normal((n_samples, d))
        # Exact log(dmu/dnu) with sqrt(1 + beta_k)
        log_rnd = np.sum(
            -0.5 * np.log1p(betas) + 0.5 * (betas / (1.0 + betas)) * (x ** 2), axis=1
        )
        out.append(float(np.exp(logsumexp(log_rnd) - np.log(n_samples))))
    return out


def u_fourier(x: float, xi: np.ndarray, half_len: float = 10.0) -> float:
    """FIX E-P0-17: DC term a_0/2 and odd-index frequency (i+1)//2."""
    out = 0.5 * float(xi[0])
    for i in range(1, len(xi)):
        freq = (i + 1) // 2
        angle = np.pi * freq * (x + half_len) / half_len
        out += float(xi[i]) * (np.cos(angle) if i % 2 == 1 else np.sin(angle))
    return out


def pcn_bimodal(d: int, beta_pcn: float, n_iter: int = 5000, seed: int = 0) -> tuple[np.ndarray, float]:
    """pCN on pi(x) propto exp(-4*(x0^2-1)^2 - 0.5*sum((k+1)^2 x_k^2))."""
    rng = np.random.default_rng(seed)
    std_k = 1.0 / np.arange(1, d + 1, dtype=float)  # trace-class prior: sum std_k^2 = pi^2/6
    x = std_k * rng.standard_normal(d)
    ll_x = -4.0 * (x[0] ** 2 - 1.0) ** 2
    chain = np.empty((n_iter, d), dtype=float)
    acc = 0
    c = np.sqrt(1.0 - beta_pcn ** 2)
    for t in range(n_iter):
        y = c * x + beta_pcn * (std_k * rng.standard_normal(d))
        ll_y = -4.0 * (y[0] ** 2 - 1.0) ** 2
        if np.log(rng.random()) < min(0.0, ll_y - ll_x):
            x, ll_x = y, ll_y
            acc += 1
        chain[t] = x
    return chain, acc / n_iter


def bimodal_normalizer_exact() -> float:
    val, _ = quad(lambda x: np.exp(-4.0 * (x * x - 1.0) ** 2 - 0.5 * x * x), -4.0, 4.0)
    return float(val)  # ~0.609481 (replaces hardcoded 0.609)


# --- Milestone 5: ULA, Exact MALA & Parallel Tempering (E-P0-18, E-P1-04) ---
def ula_exact_cov(sigma: np.ndarray, eps: float) -> np.ndarray:
    d = sigma.shape[0]
    return sigma @ np.linalg.inv(np.eye(d) - 0.5 * eps * np.linalg.inv(sigma))


def mala_step_log(
    x: np.ndarray, log_pi_fn, grad_log_pi_fn, eps: float, rng: np.random.Generator
) -> tuple[np.ndarray, bool]:
    d = x.shape[0]
    g_x = grad_log_pi_fn(x)
    y = x + eps * g_x + np.sqrt(2.0 * eps) * rng.standard_normal(d)
    g_y = grad_log_pi_fn(y)
    # Exact d-dim Gaussian log proposal densities
    norm_c = -0.5 * d * np.log(4.0 * np.pi * eps)
    log_q_fwd = norm_c - np.sum((y - x - eps * g_x) ** 2) / (4.0 * eps)
    log_q_rev = norm_c - np.sum((x - y - eps * g_y) ** 2) / (4.0 * eps)
    log_alpha = (log_pi_fn(y) + log_q_rev) - (log_pi_fn(x) + log_q_fwd)
    if np.log(rng.random()) < min(0.0, float(log_alpha)):
        return y, True
    return x, False


def parallel_tempering_1d(
    init: float, betas: list[float], log_pi_fn, step_size: float = 0.3, n_iter: int = 20000, seed: int = 0
) -> np.ndarray:
    """Even-odd replica exchange PT in log space (uses built-in float dtype)."""
    rng = np.random.default_rng(seed)
    n_chains = len(betas)
    betas_arr = np.asarray(betas, dtype=float)
    samples = np.empty((n_iter + 1, n_chains), dtype=float)
    samples[0] = init
    evens = np.arange(0, n_chains, 2)
    odds = np.arange(1, n_chains, 2)

    for i in range(n_iter):
        cur = samples[i].copy()
        for j in range(n_chains):
            prop = cur[j] + rng.uniform(-0.5 * step_size, 0.5 * step_size)
            log_r = betas_arr[j] * (log_pi_fn(prop) - log_pi_fn(cur[j]))
            if np.log(rng.random()) < min(0.0, float(log_r)):
                cur[j] = prop
        swaps = list(zip(evens, odds)) if (i % 2 == 0) else list(zip(evens[1:], odds))
        for a, b in swaps:
            lp_a, lp_b = log_pi_fn(cur[a]), log_pi_fn(cur[b])
            log_swap = (betas_arr[a] - betas_arr[b]) * (lp_b - lp_a)
            if np.log(rng.random()) < min(0.0, float(log_swap)):
                cur[a], cur[b] = cur[b], cur[a]
        samples[i + 1] = cur
    return samples
```

**Self-Verification Checklist for Lab `L15`:**
- `assert abs(snis["weights_sum"] - 1.0) < 1e-6` and `abs(snis["E_mu"] - 14.0/23.0) < 0.02`.
- `assert abs(bimodal_normalizer_exact() - 0.609481) < 1e-4`.
- `assert all(0.2 < acc < 0.8 for acc in [pcn_bimodal(d, 0.2, 2000)[1] for d in (10, 40, 160)])` (constant acceptance with $d$!).
- For covariance ellipses in Matplotlib, use `vals, vecs = np.linalg.eigh(C)` and scale arrow lengths by `np.sqrt(vals[k]) * vecs[:, k]` (not `vals[k]`), and pass `density=True` (never `density="probability"`).

---

## Companion Lab `L16` — Collapsed Gibbs LDA Topic Model (Full Rewrite)

> **Sources:** `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/summative/gibbs_sampler.py`, `MLMI/4F13_Probabilistic_Machine_Learning/04_Modelling_Document_Collections.ipynb` (optional cipher bonus data: `war_and_peace.txt`, `message.txt`, `symbols.txt`)
> **Stack:** Python 3.12 (`numpy`, `scipy.special`, `matplotlib`) — **`[RUNTIME UNVERIFIED — offline VM]`**
> **Errata Fixed (`E-P0-25` — all 9 bugs in upstream `gibbs_sampler.py`):**
> 1. Missing `self.doc_topic_counts` / `self.topic_word_counts` (now `self.A_dk` / `self.B_kw`).
> 2. Missing `self.doc_lengths` / `self.documents` / `self.z` (replaced with explicit token arrays).
> 3. Train→test leakage (`A_dk_test`/`B_kw_test` incremented inside train loop).
> 4. `def get_loglike` nested *inside* `update_loglike` (now a proper class method).
> 5. Undefined `self.loglike_history` (now `self.loglike_train` and `self.loglike_test`).
> 6. Wrong `gammaln` signs & missing `K*alpha`, `W*beta` multipliers (replaced with exact collapsed log-joint).
> 7. Ignores `self.rand_gen` (all draws use `np.random.default_rng(seed)`).
> 8. `GibbsSamplerCollapsed.update_params` / `update_loglike` left as `pass` (fully implemented).
> 9. Missing `./toyexample.data` & broken `phi * [phi > 1e-2]` mask (replaced with synthetic generator + `phi * (phi > 1e-2)`).

### Guided Milestones

1. **Milestone 1 — Deterministic Synthetic Corpus Generator:**
   - Generate `D_doc = 60` documents over `W = 6` words with `K = 3` ground-truth topics (e.g., `[0.45, 0.45, 0.025, ...]`, block-structured), splitting each document into `(docs_train, docs_test)` count matrices of shape `(D_doc, W)`.
2. **Milestone 2 — Fixed Blocked Gibbs LDA (`BlockedGibbsLDA`):**
   - Represent each corpus as flat token lists `(doc_ids, word_ids, topic_ids)` of length $N_{\mathrm{tokens}}$.
   - Alternate exact Dirichlet draws for `theta[d]` (`(K,)`) and `phi[k]` (`(W,)`) and Categorical draws for every token $z_{dn}$.
   - Never touch `docs_test` counts during parameter updates! Record exact held-out predictive log-likelihood $\sum_{d,w} C_{dw}^{\mathrm{test}}\ln(\boldsymbol{\theta}_d^\top\boldsymbol{\phi}_{\cdot w})$.
3. **Milestone 3 — Full Collapsed Gibbs LDA (`CollapsedGibbsLDA`):**
   - Maintain integer count matrices `A_dk` `(D_doc, K)`, `B_kw` `(K, W)`, and row sums `B_k` `(K,)`.
   - For each token $(d, w)$ currently assigned to `k_old`: **decrement** counts, compute unnormalized probabilities `(A_dk[d] + alpha) * (B_kw[:, w] + beta) / (B_k + W * beta)`, sample `k_new`, **increment** counts.
   - Implement exact `collapsed_log_joint()` using `scipy.special.gammaln` (exact match to Worked Example 13.5!).
4. **Milestone 4 *(Optional Bonus)* — MCMC Substitution-Cipher Decryption:**
   - Using `war_and_peace.txt` (`66,032` lines) and `symbols.txt` (`53` symbols), estimate a smoothed symbol bigram transition matrix $\mathbf{T} \in \mathbb{R}^{53\times 53}$ (add-1 Laplace smoothing), then run MH random-transposition swaps over bijections $\sigma$ to maximize $\ln p_{\mathrm{bigram}}(\sigma^{-1}(\text{message.txt}))$ (Diaconis 2009).

---

### Verification & Reference `SOLUTIONS` — Lab `L16`

```python
# L16_solutions.py — Clean full rewrite of comp0086 gibbs_sampler.py (E-P0-25)
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np
from scipy.special import gammaln


def make_synthetic_lda_corpus(
    n_docs: int = 60, n_words: int = 6, n_topics: int = 3,
    tokens_per_doc: int = 40, test_frac: float = 0.25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (train_counts, test_counts, true_phi) replacing missing ./toyexample.data."""
    rng = np.random.default_rng(seed)
    true_phi = np.full((n_topics, n_words), 0.02, dtype=float)
    per_topic = n_words // n_topics
    for k in range(n_topics):
        true_phi[k, k * per_topic : (k + 1) * per_topic] = 0.46
    true_phi /= true_phi.sum(axis=1, keepdims=True)

    train_c = np.zeros((n_docs, n_words), dtype=int)
    test_c = np.zeros((n_docs, n_words), dtype=int)
    n_test = int(tokens_per_doc * test_frac)
    n_train = tokens_per_doc - n_test
    for d in range(n_docs):
        theta_d = rng.dirichlet(np.full(n_topics, 0.5))
        topics = rng.choice(n_topics, size=tokens_per_doc, p=theta_d)
        words = np.array([rng.choice(n_words, p=true_phi[k]) for k in topics], dtype=int)
        for w in words[:n_train]:
            train_c[d, w] += 1
        for w in words[n_train:]:
            test_c[d, w] += 1
    return train_c, test_c, true_phi


def _counts_to_tokens(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    docs, words = [], []
    n_docs, n_words = counts.shape
    for d in range(n_docs):
        for w in range(n_words):
            c = int(counts[d, w])
            if c > 0:
                docs.extend([d] * c)
                words.extend([w] * c)
    return np.asarray(docs, dtype=int), np.asarray(words, dtype=int)


class BlockedGibbsLDA:
    """Blocked Gibbs sampler for LDA with explicit theta, phi and seeded RNG."""

    def __init__(self, n_docs: int, n_topics: int, n_words: int, alpha: float, beta: float, seed: int = 0):
        self.D, self.K, self.W = n_docs, n_topics, n_words
        self.alpha, self.beta = float(alpha), float(beta)
        self.rng = np.random.default_rng(seed)
        self.A_dk = np.zeros((self.D, self.K), dtype=int)
        self.B_kw = np.zeros((self.K, self.W), dtype=int)
        self.theta = np.full((self.D, self.K), 1.0 / self.K, dtype=float)
        self.phi = np.full((self.K, self.W), 1.0 / self.W, dtype=float)
        self.loglike_train: list[float] = []
        self.loglike_test: list[float] = []

    def run(self, docs_train: np.ndarray, docs_test: np.ndarray | None = None, n_iter: int = 200):
        doc_ids, word_ids = _counts_to_tokens(docs_train)
        z = self.rng.integers(0, self.K, size=len(doc_ids))
        self.A_dk.fill(0)
        self.B_kw.fill(0)
        np.add.at(self.A_dk, (doc_ids, z), 1)
        np.add.at(self.B_kw, (z, word_ids), 1)
        self.loglike_train, self.loglike_test = [], []

        for _ in range(n_iter):
            for d in range(self.D):
                self.theta[d] = self.rng.dirichlet(self.alpha + self.A_dk[d])
            for k in range(self.K):
                self.phi[k] = self.rng.dirichlet(self.beta + self.B_kw[k])

            # Vectorized token probabilities (no train->test leakage)
            probs = self.theta[doc_ids] * self.phi[:, word_ids].T  # (N_tok, K)
            probs /= probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = self.rng.random((len(doc_ids), 1))
            z = np.clip((u > cdf).sum(axis=1), 0, self.K - 1)

            self.A_dk.fill(0)
            self.B_kw.fill(0)
            np.add.at(self.A_dk, (doc_ids, z), 1)
            np.add.at(self.B_kw, (z, word_ids), 1)

            pred = np.clip(self.theta @ self.phi, 1e-15, 1.0)
            self.loglike_train.append(float(np.sum(docs_train * np.log(pred))))
            if docs_test is not None:
                self.loglike_test.append(float(np.sum(docs_test * np.log(pred))))
        return self.theta.copy(), self.phi.copy()

    def get_loglike(self) -> tuple[np.ndarray, np.ndarray | None]:
        te = np.asarray(self.loglike_test) if self.loglike_test else None
        return np.asarray(self.loglike_train), te


class CollapsedGibbsLDA:
    """Exact Collapsed Gibbs sampler for LDA with verified gammaln log-joint."""

    def __init__(self, n_docs: int, n_topics: int, n_words: int, alpha: float, beta: float, seed: int = 0):
        self.D, self.K, self.W = n_docs, n_topics, n_words
        self.alpha, self.beta = float(alpha), float(beta)
        self.rng = np.random.default_rng(seed)
        self.A_dk = np.zeros((self.D, self.K), dtype=int)
        self.B_kw = np.zeros((self.K, self.W), dtype=int)
        self.B_k = np.zeros(self.K, dtype=int)
        self.log_joint_history: list[float] = []
        self.test_perplexity_history: list[float] = []

    def collapsed_log_joint(self) -> float:
        """Exact ln p(w, z | alpha, beta) in nats (fixes E-P0-25 bug #6)."""
        K, W, a, b = self.K, self.W, self.alpha, self.beta
        N_d = self.A_dk.sum(axis=1)
        ll = float(np.sum(gammaln(K * a) - gammaln(N_d + K * a)))
        ll += float(np.sum(gammaln(self.A_dk + a) - gammaln(a)))
        ll += float(np.sum(gammaln(W * b) - gammaln(self.B_k + W * b)))
        ll += float(np.sum(gammaln(self.B_kw + b) - gammaln(b)))
        return ll

    def estimate_params(self) -> tuple[np.ndarray, np.ndarray]:
        theta_hat = (self.A_dk + self.alpha) / (self.A_dk.sum(axis=1, keepdims=True) + self.K * self.alpha)
        phi_hat = (self.B_kw + self.beta) / (self.B_k[:, None] + self.W * self.beta)
        return theta_hat, phi_hat

    def run(self, docs_train: np.ndarray, docs_test: np.ndarray | None = None, n_iter: int = 200):
        doc_ids, word_ids = _counts_to_tokens(docs_train)
        z = self.rng.integers(0, self.K, size=len(doc_ids))
        self.A_dk.fill(0)
        self.B_kw.fill(0)
        self.B_k.fill(0)
        np.add.at(self.A_dk, (doc_ids, z), 1)
        np.add.at(self.B_kw, (z, word_ids), 1)
        self.B_k = self.B_kw.sum(axis=1)
        self.log_joint_history, self.test_perplexity_history = [], []

        for _ in range(n_iter):
            for idx in range(len(doc_ids)):
                d, w, k_old = int(doc_ids[idx]), int(word_ids[idx]), int(z[idx])
                self.A_dk[d, k_old] -= 1
                self.B_kw[k_old, w] -= 1
                self.B_k[k_old] -= 1

                p = (self.A_dk[d] + self.alpha) * (self.B_kw[:, w] + self.beta) / (self.B_k + self.W * self.beta)
                p /= p.sum()
                k_new = int(self.rng.choice(self.K, p=p))

                z[idx] = k_new
                self.A_dk[d, k_new] += 1
                self.B_kw[k_new, w] += 1
                self.B_k[k_new] += 1

            self.log_joint_history.append(self.collapsed_log_joint())
            if docs_test is not None and docs_test.sum() > 0:
                th, ph = self.estimate_params()
                pred = np.clip(th @ ph, 1e-15, 1.0)
                nll = -float(np.sum(docs_test * np.log(pred))) / float(docs_test.sum())
                self.test_perplexity_history.append(float(np.exp(nll)))
        return z, self.estimate_params()
```

**Self-Verification Check for Lab `L16`:**
- Set `docs_train = np.array([[1, 1, 0], [0, 1, 1]])`, `K=2, alpha=0.5, beta=0.5`, manually set `A_dk = [[2,0],[0,2]]`, `B_kw = [[1,1,0],[0,1,1]]`: assert `abs(sampler.collapsed_log_joint() - (-7.377759)) < 1e-5` (matches Worked Example 13.5 exactly!).
- Verify `test_perplexity_history[-1] < test_perplexity_history[0]` and note the fixed display mask `phi * (phi > 1e-2)` (parentheses, not Python list `[phi > 1e-2]`).

---

## `13.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! — Top Exam & Implementation Pitfalls (`M13`)**
> 1. **Proposal scale mismatch (`E-P0-29`):** Never hard-code a different `scale` in the reverse proposal density — reuse `get_mcmc_proposal(x_prime)`. A `0.15` vs `0.1` mismatch breaks detailed balance by $>2\times$ on a $0.2$ step!
> 2. **Missing asymmetric Hastings ratio (`E-P0-29`):** Whenever proposing on $(0,\infty)$ via $\mathrm{LogNormal}(\ln\sigma, s)$, you *must* include $\ln q(\sigma\mid\sigma') - \ln q(\sigma'\mid\sigma) = \ln\sigma' - \ln\sigma$ in the log acceptance ratio.
> 3. **Missing `exp(...)` in pCN / GRW (`E-P0-17`):** Acceptance probabilities are $\min(1, \exp(\Phi(u) - \Phi(v)))$, NOT $\min(1, \Phi(u) - \Phi(v))$.
> 4. **Kakutani criterion (`E-P0-16`):** $H(\nu,\mu) \le 1 < \infty$ *always*! Equivalence holds iff **$H(\nu,\mu) > 0$**, singularity iff **$H(\nu,\mu) = 0$**. Also check the direction of $\frac{d\mu}{d\nu}$ vs. $\frac{d\nu}{d\mu}$ and the factor $\frac{1}{\sqrt{1+\beta_k}}$.
> 5. **Non-trace-class prior (`E-P0-17`):** $C_{kk} = (k+1)^{-1}$ diverges harmonically; use $\sum_k \lambda_k < \infty$ (e.g., $(k+1)^{-2}$).
> 6. **Fokker–Planck drift sign (`E-P0-14`):** $\partial_t \rho_t = -\nabla\cdot(\rho_t \nabla\ln\pi) + \Delta\rho_t$ (minus sign, so $\partial_t \pi = -\Delta\pi + \Delta\pi = 0$).
> 7. **ULA instability:** For Gaussian targets, ULA diverges if $\epsilon \ge 2\lambda_{\min}(\boldsymbol{\Sigma})$ — even along a single tight eigenvalue!
> 8. **PED drops $p(\mathbf{x}_1)$ (`E-P0-14`):** Always start the product at $t=1$ with $p(\mathbf{x}_1\mid\boldsymbol{\theta})$, not $t=2$.
> 9. **Collapsed LDA `gammaln` signs (`E-P0-25`):** Denominator terms $\ln\Gamma(N_d + K\alpha)$ and $\ln\Gamma(B_{k\cdot} + W\beta)$ carry **minus** signs and multiply $\alpha, \beta$ by $K, W$.
> 10. **Light-tailed IS proposals:** An unbiased IS estimator can still have **infinite variance** if $q(\mathbf{x})$ decays faster than $|f(\mathbf{x})|p(\mathbf{x})$ in the tails (e.g., $\mathcal{N}(25,1)$ for $\mathrm{Exp}(1)$).

### Q1 *(MC CLT & Control Variates)*
For $I = \int_0^1 e^{-x}\,dx$, find (a) the sample size $N$ required for ordinary MC standard error $\le 0.005$, and (b) the sample size $N_{\mathrm{CV}}$ required using control variate $g(x) = x$.

**Worked Answer:**
From Worked Examples 13.1 & 13.4, $\sigma_f^2 = -\frac{1}{2} + \frac{2}{e} - \frac{3}{2e^2} = 0.032756$, and $\sigma_{\mathrm{CV}}^2 = \sigma_f^2(1 - \rho_{fg}^2) = 0.000533$.
- (a) $\sigma_f/\sqrt{N} \le 0.005 \implies N \ge \frac{0.032756}{0.000025} = 1310.24 \implies N = \mathbf{1311}$.
- (b) $N_{\mathrm{CV}} \ge \frac{0.000533}{0.000025} = 21.32 \implies N_{\mathrm{CV}} = \mathbf{22}$ (a $61.43\times$ variance reduction).

### Q2 *(Optimal IS & Tail Condition)*
Why does $q(x) = \mathcal{N}(25, 1)$ have infinite variance when estimating $P(T \ge 25)$ for $T \sim \mathrm{Exp}(1)$, whereas $q_\lambda(x) = \lambda e^{-\lambda(x-25)}\mathbb{I}_{\{x\ge 25\}}$ has finite variance for all $\lambda \in (0, 2)$?

**Worked Answer:**
The second moment is $\int_{25}^\infty \frac{e^{-2x}}{q(x)}\,dx$. For $q = \mathcal{N}(25,1)$, substituting $u = x - 25$ gives integrand $\sqrt{2\pi}\exp(\frac{1}{2}u^2 - 2u - 50) \to +\infty$ as $u \to \infty$, so the integral diverges. For $q_\lambda$, the integrand is $\frac{e^{-50}}{\lambda}e^{-(2-\lambda)u}$, which integrates cleanly to $\frac{e^{-50}}{\lambda(2-\lambda)} < \infty$ whenever $2 - \lambda > 0$, reaching exact minimum (zero variance) at $\lambda = 1$.

### Q3 *(SNIS Asymptotic Variance)*
For a Beta–Binomial target $\pi(\mu) = \mathrm{Beta}(\mu\mid 14, 9)$ with uniform proposal $q(\mu) = 1$, explain why $\mathrm{ESS} = 1813.6$ at $N = 5000$ ($\approx 36.3\%$) differs from the asymptotic variance ratio $N / N_{\mathrm{IS}} = 1/1.4929 \approx 67.0\%$.

**Worked Answer:**
$\mathrm{ESS}/N \approx 1/\mathbb{E}_\pi[w^*(\mu)]$ measures the quality of the importance weights *globally* (independent of $h$). By contrast, $N_{\mathrm{IS}}/N = \mathbb{E}_\pi[(h(\mu) - I)^2 w^*(\mu)] / \mathrm{Var}_\pi[h(\mu)]$ weights $w^*(\mu)$ by the *specific* squared residual $(h(\mu)-I)^2$ — for $h(\mu)=\mu$, the residual is small near the peak where $w^*$ is largest, so efficiency is much higher ($67\%$) than the global weight-ESS bound ($36\%$).

### Q4 *(LogNormal Hastings Ratio)*
Prove $\ln\frac{q(\sigma\mid\sigma')}{q(\sigma'\mid\sigma)} = \ln\sigma' - \ln\sigma$ for $\sigma' \sim \mathrm{LogNormal}(\ln\sigma, s^2)$, and compute the exact bias introduced in the Seven Scientists buggy code when proposing $\mu = 9.0 \to \mu' = 9.2$ with forward scale $0.1$ and reverse scale $0.15$.

**Worked Answer:**
$q(\sigma'\mid\sigma) = \frac{1}{\sigma' s\sqrt{2\pi}}\exp\!\big(-\frac{(\ln\sigma'-\ln\sigma)^2}{2s^2}\big)$. Swapping $\sigma \leftrightarrow \sigma'$ leaves the exponential and $s\sqrt{2\pi}$ unchanged, leaving $\frac{q(\sigma\mid\sigma')}{q(\sigma'\mid\sigma)} = \frac{1/\sigma}{1/\sigma'} = \frac{\sigma'}{\sigma}$, whose log is $\ln\sigma' - \ln\sigma$. For the scale bug ($\Delta = 0.2$):
$$\ln\frac{q_{0.15}(9.0\mid 9.2)}{q_{0.1}(9.2\mid 9.0)} = \ln\frac{0.1}{0.15} - \frac{0.04}{2(0.0225)} + \frac{0.04}{2(0.01)} = -0.405465 - 0.888889 + 2.000000 = 0.705646,$$
so $\exp(0.705646) = \mathbf{2.025155}$ instead of $1.0$.

### Q5 *(Gibbs Autocorrelation & Albert–Chib)*
Compute the integrated autocorrelation time $\tau_{\mathrm{int}}$ of the bivariate Gaussian Gibbs sampler at $\rho = 0.5$ and $\rho = 0.995$, and verify the marginal probit likelihood $P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}) = \Phi(\mathbf{w}^\top \mathbf{x}_n)$ under Albert–Chib augmentation.

**Worked Answer:**
Since $\mathrm{Corr}(x_1^{(t)}, x_1^{(t+k)}) = \rho^{2k}$, $\tau_{\mathrm{int}} = 1 + 2\sum_{k=1}^\infty \rho^{2k} = \frac{1+\rho^2}{1-\rho^2}$, giving $\frac{1.25}{0.75} = \mathbf{1.667}$ ($\rho=0.5$) and $\frac{1.990025}{0.009975} = \mathbf{199.501}$ ($\rho=0.995$). Under $z_n = \mathbf{w}^\top\mathbf{x}_n + \varepsilon_n$ with $\varepsilon_n \sim \mathcal{N}(0,1)$, $P(y_n=1\mid\mathbf{x}_n,\mathbf{w}) = P(z_n > 0) = P(\varepsilon_n > -\mathbf{w}^\top\mathbf{x}_n) = P(\varepsilon_n < \mathbf{w}^\top\mathbf{x}_n) = \Phi(\mathbf{w}^\top\mathbf{x}_n)$ by symmetry of $\mathcal{N}(0,1)$.

### Q6 *(Collapsed Gibbs LDA Exact Check)*
In Worked Example 13.5 ($D_{\mathrm{doc}}=2, W=3, K=2, \alpha=\beta=0.5$, doc 0: $[0,1]$, doc 1: $[1,2]$), verify why the collapsed conditional $P(z_0=0\mid\mathbf{z}_{-0}, \mathbf{w}) = 0.807692$ exceeds $0.5$ even though word $0$ never appears in $\mathbf{z}_{-0}$.

**Worked Answer:**
Because $B_{0,0}^{-0} = B_{1,0}^{-0} = 0$, the numerator word factor $(0+\beta)$ ties. Topic $0$ wins strongly on two counts: (1) document 0 already has its other token in topic $0$ ($A_{0,0}^{-0}=1$ vs. $A_{0,1}^{-0}=0$, giving ratio $1.5/0.5 = 3\times$), and (2) topic $0$ is smaller globally ($B_{0\cdot}^{-0}=1$ vs. $B_{1\cdot}^{-0}=2$, giving denominator ratio $3.5/2.5 = 1.4\times$). Multiplying gives odds $3 \times 1.4 = 4.2 : 1$, so $P(z_0=0) = \frac{4.2}{5.2} = \mathbf{0.807692}$.

### Q7 *(Kakutani & Cameron–Martin Membership)*
Let $\mu_0 = \mathcal{N}(0, \mathcal{C})$ on $\ell^2$ with diagonal eigenvalues $\lambda_k = k^{-2}$ ($k \ge 1$). Is the shift vector $v_k = k^{-1}$ in the Cameron–Martin space $\mathcal{H}_{\mathrm{CM}}$? What about $v_k = k^{-2}$?

**Worked Answer:**
First verify $\mu_0$ is well-defined: $\mathrm{Tr}(\mathcal{C}) = \sum_{k=1}^\infty k^{-2} = \frac{\pi^2}{6} < \infty$. Membership in $\mathcal{H}_{\mathrm{CM}} = \mathrm{Im}(\mathcal{C}^{1/2})$ requires $\sum_{k=1}^\infty v_k^2 / \lambda_k < \infty$:
- For $v_k = k^{-1}$: $\sum_{k=1}^\infty \frac{k^{-2}}{k^{-2}} = \sum_{k=1}^\infty 1 = \infty \implies v \notin \mathcal{H}_{\mathrm{CM}}$ ($\mathcal{N}(v, \mathcal{C}) \perp \mu_0$).
- For $v_k = k^{-2}$: $\sum_{k=1}^\infty \frac{k^{-4}}{k^{-2}} = \sum_{k=1}^\infty k^{-2} = \frac{\pi^2}{6} < \infty \implies v \in \mathcal{H}_{\mathrm{CM}}$ ($\mathcal{N}(v, \mathcal{C}) \sim \mu_0$).

### Q8 *(pCN Prior Reversibility)*
Show algebraically for a 1D prior $\mu_0(u) = \mathcal{N}(u\mid 0, \sigma^2)$ that the pCN transition $q(v\mid u) = \mathcal{N}(v\mid \sqrt{1-\beta^2}\,u, \beta^2\sigma^2)$ satisfies $\mu_0(u)q(v\mid u) = \mu_0(v)q(u\mid v)$.

**Worked Answer:**
Combine the exponents (ignoring the common normalizing factor $(2\pi\sigma^2\beta)^{-1}$):
$$-\frac{u^2}{2\sigma^2} - \frac{(v - \sqrt{1-\beta^2}\,u)^2}{2\beta^2\sigma^2} = -\frac{\beta^2 u^2 + v^2 - 2\sqrt{1-\beta^2}\,uv + (1-\beta^2)u^2}{2\beta^2\sigma^2} = -\frac{u^2 + v^2 - 2\sqrt{1-\beta^2}\,uv}{2\beta^2\sigma^2}.$$
The result is identically symmetric in $u$ and $v$, so $\mu_0(u)q(v\mid u) = \mu_0(v)q(u\mid v)$ identically!

### Q9 *(ULA Exact Stationary Variance & Stability)*
For a 2D Gaussian target with $\boldsymbol{\Sigma} = \begin{pmatrix} 1 & 0.8 \\ 0.8 & 1 \end{pmatrix}$, find (a) the maximum stable ULA step size $\epsilon_{\max}$, and (b) the exact ULA stationary correlation at $\epsilon = 0.30$.

**Worked Answer:**
Eigenvalues of $\boldsymbol{\Sigma}$ are $\lambda_1 = 1 - 0.8 = 0.2$ and $\lambda_2 = 1 + 0.8 = 1.8$.
- (a) $\epsilon_{\max} = 2\lambda_{\min} = \mathbf{0.40}$.
- (b) $\lambda_{1,0.3} = \frac{0.2}{1 - 0.15/0.2} = \frac{0.2}{0.25} = 0.8$; $\lambda_{2,0.3} = \frac{1.8}{1 - 0.15/1.8} = \frac{1.8}{11/12} = \frac{21.6}{11} \approx 1.963636$. Hence $\mathrm{Var} = \frac{\lambda_{1,0.3}+\lambda_{2,0.3}}{2} = 1.381818$, $\mathrm{Cov} = \frac{\lambda_{2,0.3}-\lambda_{1,0.3}}{2} = 0.581818$, and $\rho_{\mathrm{ULA}} = \frac{0.581818}{1.381818} = \frac{8}{19} \approx \mathbf{0.421053}$.

### Q10 *(OU Discretization & SISR Particle Scaling)*
For an OU process with $\rho = -1, b = 1, \sigma_W^2 = 1$ at step $\Delta t = 0.5$, compute the percentage error of Euler–Maruyama's transition variance relative to exact. Then, for a particle filter over $T = 99$ ($100$ steps) with per-step variance constant $c_t = 0.5$, find the minimum number of particles $N$ keeping the SISR relative-variance bound $\le 0.05$.

**Worked Answer:**
- Exact $q_{\mathrm{exact}} = \frac{1 - e^{-1}}{2} = 0.316060$; Euler $q_{\mathrm{Euler}} = 0.500000$. Relative error $= \frac{0.5 - 0.316060}{0.316060} = \mathbf{+58.20\%}$.
- $\sum_{t=0}^{99} c_t = 50$. Require $\exp(50/N) - 1 \le 0.05 \iff N \ge \frac{50}{\ln(1.05)} = \frac{50}{0.048790} = 1024.8 \implies N = \mathbf{1025}$ particles.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `Part-IIB-Notes/` | `4M24.tex` (601 lines), `4F7_inference.tex` (300 lines) | `4M24.pdf` (289 KB), `4F7_Inference.pdf` (194 KB); out-of-scope `.tex`/`.pdf`/PNG files |
| `IIB-Notes/4F7-notes/` | `main.tex` (607 lines) | `main.pdf` (173 KB), `figs/hmm_evol.png` (1 PNG) |
| `4M24/` | 9 notebooks fully read: `Lecture_{01,02,05,06_gibbs,06_probit,10,11,12,14}.ipynb` | 24 `.ipynb_checkpoints/`, `img/sm.png` (1 PNG Venn diagram); `Lecture_{03,07,08}` covered in Ch. 02/07; **Lectures 4, 9, 13 confirmed absent** upstream (`E-P1-12`) |
| `MLMI/4F13_Probabilistic_Machine_Learning/` | `04_Modelling_Document_Collections.ipynb` (7 cells) | `images/image4_01.png`–`image4_05.png` (5 PNGs referenced in `04`; 24 other PNGs belong to `01–03`) |
| `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/summative/` | `gibbs_sampler.py` (371 lines); headers/line counts verified for `binarydigits.txt` (100 lines), `geyser.txt` (295), `message.txt` (1 line, 0 newlines), `symbols.txt` (53), `war_and_peace.txt` (66,032) | `comp0086-summative-{questions,report}.pdf` (2 PDFs **`[UNVERIFIED / SKIPPED]`**, `E-P1-15`); `ssm_kalman.{py,m}` & `ssm_spins*.txt` covered in Ch. 10 |
| `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/` | `weekly-exercises-w-sols/2. Bent-Coins-Demo.ipynb` (34 cells), `coursework-1/(Part 1) Seven scientists.ipynb` (48 cells) | `coursework-1/data.pt` (binary), `coursework-1/(Part 2)` (Ch. 12), `weekly-exercises-w-sols/{1,6,7}` (outside `M13`), 25 PDFs (covered by `E-P1-15` / `comp0171` intuition recaps pruned behind `4M24`) |

*(Note: Upstream `comp0171` folder name is `weekly-exercises-w-sols/`, not `weekly-exercises/` as abbreviated in `00_SYLLABUS.md`.)*

### B. Errata Resolution Register

| Erratum ID | Source & Location | Resolution in Chapter 13 |
|---|---|---|
| `E-P0-14` | `Part-IIB-Notes/4F7_inference.tex` L159; `4M24.tex` L487 | Restored missing $p(\mathbf{x}_1\mid\boldsymbol{\theta})$ in PED (§13.5.3, Worked Ex. 13.9: $+0.745644$ nats diff). Fixed Fokker–Planck drift sign to $-\nabla\cdot(\rho_t\nabla\ln\pi)+\Delta\rho_t$ and proved $\partial_t\pi = 0$ (§13.4.1). *(EBM double-negation in `4M24.tex` L550/560 belongs to Ch. 15.)* |
| `E-P0-16` | `4M24/Lecture_10.ipynb` C5, C6, C9 | Fixed Kakutani criterion ($H>0\iff\nu\sim\mu$, $H=0\iff\nu\perp\mu$); restored square on $(m_k^\nu-m_k^\mu)^2$; corrected $\frac{d\mu}{d\nu}$ vs. $\frac{d\nu}{d\mu}$ with $\sqrt{1+\beta_k}$; started `k=1` to avoid $\beta_0=1$ infinite variance (Worked Ex. 13.6 & Lab `L15` M4). |
| `E-P0-17` | `4M24/Lecture_11.ipynb` C2, C7, C9, C12, C17, C21–22, C31 | Restored `exp(...)` in GRW/pCN acceptance (§13.3.5); fixed `u_fourier` DC `a_0/2` and odd-index `(i+1)//2`; replaced non-trace-class $1/(i+1)$ prior with $(k+1)^{-2}$; noted post-normalization averaging; replaced hardcoded `0.609` with exact `0.609481`. |
| `E-P0-18` | `4M24/Lecture_{01,06_probit,12}.ipynb` | Fixed `L01` C23 `np.arange(1, n+1)` note; fixed `L06_probit` `list += ndarray` crash (`np.array`), $\mathrm{TN}_{(-\infty,0]}$ minus sign, hanging rejection loop (`truncnorm.rvs`), and tie-safe `np.argmax`; fixed `L12` C17 MALA $(4\pi\epsilon)^{-d/2}$ and C10 `np.sqrt(vals)` covariance arrows. *(`L07`/`L08` belong to Ch. 02/07.)* |
| `E-P0-25` | `comp0086/summative/gibbs_sampler.py` (9 bugs) | Complete clean rewrite (`BlockedGibbsLDA`, `CollapsedGibbsLDA`, `make_synthetic_lda_corpus`) in Lab `L16`; exact `gammaln` log-joint verified against brute-force enumeration to $6.66\times 10^{-16}$ (Worked Ex. 13.5). |
| `E-P0-29` | `comp0171/CW1 Part 1 (Seven scientists.ipynb)` C16, C39, C43 | Reused `get_mcmc_proposal` (eliminating `0.15` vs. `0.1` bias of $2.025\times$); added LogNormal Hastings ratio in `mcmc_step_hyperparams`; plotted `new_mu_chain` instead of stale `mu_chain`. *(CW1 P2, CW2 P1–P2, `7. GPs and NNs` belong to Ch. 11/12/15.)* |
| `E-P1-04` | `4M24/Lecture_14.ipynb` C18 | Replaced removed `np.float` with `dtype=float` in Parallel Tempering (`L15` M5). |
| `E-P1-12` | `4M24/` Lectures 4, 9, 13 | Confirmed absent in repo and all 24 `.ipynb_checkpoints`. |
| `E-P1-15` | `comp0086` non-lecture PDFs | Kept `comp0086-summative-{questions,report}.pdf` tagged `[UNVERIFIED / SKIPPED]`. |
| `E-P2-14` | `4M24/Lecture_{05,06_probit,11,14}.ipynb` | Replaced `density="probability"` with `density=True` across all histograms in `L15`. |

### C. Additional Inline Mathematical & Code Typos Corrected Directly From Source Files
- **`Part-IIB-Notes/4M24.tex`:** L49 (`O(N^{-2})` → `O(N^{-3/2})` for cubic Taylor term); L479 ($J(v) = -\Phi(v)-\frac{1}{2}\|\mathcal{C}^{-1/2}v\|^2$ vs. `L11` $I(u) = -J(u)$, signs unified).
- **`4M24/Lecture_02.ipynb`:** Added analytical proof that $\mathcal{N}(25,1)$ gives infinite theoretical IS variance for $\mathrm{Exp}(1)$ tails, paired with exact zero-variance shifted exponential proposal.
- **`4M24/Lecture_05.ipynb`:** C3 acceptance probability missing $\min(1,\cdot)$.
- **`4M24/Lecture_10.ipynb`:** C5 uses $\sigma_k$ to denote *variance* in Hellinger formula (clarified with $v_k = \sigma_k^2$); C12 y-label `d\mu/d\nu` matches `f2/f1` code but contradicts C6 prose `d\nu/d\mu`.
- **`IIB-Notes/4F7-notes/main.tex`:** L304 (`aX_{k-1}` → `aX_k`); L362–363 (scalar KF $\bar{\mu}_{k+1}$ → $\bar{\sigma}_{k+1}$ and $\bar{\sigma}_{k+1}^2$ → $\bar{\sigma}_{k+1}$ in denominator); L453 (`w_{n+1} = w_{n+1} u_{n+1}` → `w_{n+1} = w_n u_{n+1}`, `y_n` → `y_{n+1}`); L525 (`c_0/N` → `c_n/N`); L559 (omits $t=0$ prior/emission score terms); L595 (`+(k+1)m(\theta')` → `-(k+1)m(\theta')`).
- **`MLMI/4F13/04_Modelling_Document_Collections.ipynb`:** C6 L188 (`\beta_{1:D}` → `\theta_{1:D}`); C6 L201 (`\tilde{c}^k_{-w_{nd}}` / `\tilde{c}^k_{-m}` notation cleaned to $B_{k,w_{dn}}^{-dn}$ / $B_{k\cdot}^{-dn}$).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, `torch`, nor `matplotlib` are installed on this VM (no `pip`/`apt`). Every numerical calculation in Worked Examples 13.1–13.10 and Q1–Q10 was verified with pure Python 3.12 stdlib (`/tmp/m13_verify/verify_m13_math.py`, exact agreement `< 1e-12`, brute-force LDA conditional check `6.661e-16`). All Python code blocks in Labs `L15` and `L16` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated NumPy/SciPy/Matplotlib APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
