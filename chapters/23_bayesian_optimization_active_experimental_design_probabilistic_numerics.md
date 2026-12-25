# Chapter 23 — Bayesian Optimization, Active Experimental Design & Probabilistic Numerics

> **Module:** `M23` (Part VI — Physical & Scientific ML) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 4.0 h | **Companion Lab:** `L29` (*Modernized `BoTorch`/`GPyTorch` BayesOpt, Active ED & Bayesian Quadrature*)

### Prerequisites
- **Chapter 11 (`M11`):** Gaussian Process (GP) prior/posterior conditioning, Cholesky factorization and triangular solves, jitter, kernel zoo (SE/RBF, ARD, Periodic, Linear, White Noise), sum/product closure, and Type-II ML log marginal likelihood (LML).
- **Chapter 12 (`M12`):** Bayesian uncertainty quantification, epistemic vs. aleatoric decomposition (Law of Total Variance), and approximate Bayesian deep learning posteriors (MC-Dropout, Deep Ensembles).
- **Chapter 21 (`M21`):** Sequential decision making under uncertainty and the exploration–exploitation trade-off.
- Everything additional — truncated normal expectations ($\Phi, \phi$), the Matérn covariance family and mean-square differentiability, Schur-complement rank-1 variance reduction, linear functionals of GPs, Latin Hypercube Sampling (LHS), pool-based BALD active learning, and Bayesian / Bayes–Hermite Quadrature — is developed self-contained in **§23.0–§23.3**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Derive closed-form **Bayesian Optimization (BO)** acquisition functions under the global minimization convention — **Thompson Sampling (TS)**, **Lower/Upper Confidence Bound (LCB/UCB)**, **Probability of Improvement (PI)**, and **Expected Improvement (EI)** — including partial derivatives, the $\sigma_N(\mathbf{x}) \to 0^+$ limit, simple/cumulative regret metrics, and the intractability of $p(\mathbf{x}^* \mid \mathcal{D})$.
2. Construct domain-structured **compound-kernel BO** surrogates, generate space-filling **Latin Hypercube Sampling (LHS)** designs, propagate GP epistemic uncertainty through black-box simulators (2D **Branin**), and derive and compare **Uncertainty Sampling (US)** vs. **Integrated Variance Reduction (IVR)** for active experimental design.
3. Formulate pool-based **Bayesian Active Learning by Disagreement (BALD)** via mutual information $I(y; \boldsymbol{\theta} \mid \mathbf{x}_*, \mathcal{D})$, prove its equivalence to expected entropy reduction and Jensen–Shannon divergence, and distinguish epistemic disagreement from the aleatoric entropy trap.
4. Formalize **Probabilistic Numerics** across aleatoric, epistemic, and computational uncertainty (Cockayne et al., 2017), derive **Bayesian Quadrature** and **Bayes–Hermite Quadrature** (O'Hagan, 1991) with closed-form SE kernel mean embeddings, prove that the composite **Trapezoidal Rule** equals Brownian-motion GP quadrature, and derive **BQ-IVR** active integration rules.
5. Complete **Companion Lab `L29`** in modernized `PyTorch`/`GPyTorch`/`BoTorch`/`scipy.stats.qmc` (replacing deprecated `GPy`, `GPyOpt`, `emukit`, and `pyDOE`, `E-P1-01`).

---

## `23.0` Prerequisite Bridge: Truncated Normal Expectations, Matérn Kernels & Linear Functionals of GPs

### Unified Notation Bridge

Upstream `M23` sources (`mlphysical` notes/slides/notebooks, `comp0168`, `comp0171`) use inconsistent optimization directions (naming a minimization incumbent `f_max`), variance-vs-std arguments, and mislabeled acquisition symbols. This chapter enforces `02_NOTATION_AND_ANNOTATIONS.md` strictly:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Dataset & observations | $\mathcal{D}_N = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, $\mathbf{X} \in \mathbb{R}^{N \times D}$, $\mathbf{y} \in \mathbb{R}^N$, $y_i = f(\mathbf{x}_i) + \varepsilon_i$ | `03_sdm`: $\mathcal{D} = \{\mathbf{x}, \mathbf{f}\}$; `05-02`: $\mathbf{X}, \mathbf{Y}$ |
| Noise variance vs. precision | Observation variance **$\sigma_n^2$**; precision **$\beta = \sigma_n^{-2}$** | `03_sdm`: prose `"variance 0.1"` vs. $0.1^2$; `comp0168`: $\sigma^2$ |
| Signal variance & lengthscale | $\sigma_f^2$, $\ell$ (ARD: $\ell_1, \dots, \ell_D$), period $p$ | `05-02`: $\alpha$ for signal variance; `03_sdm`: `varSigma` |
| Gram & GP posterior | $\mathbf{K} = k(\mathbf{X}, \mathbf{X})$, $\mathbf{K}_y = \mathbf{K} + \sigma_n^2\mathbf{I}_N$; latent mean $\mu_N(\mathbf{x})$, cov $k_N(\mathbf{x}, \mathbf{x}')$, var $\sigma_N^2(\mathbf{x}) = k_N(\mathbf{x}, \mathbf{x})$ | `03_sdm`: $\mu_{\mathbf{x}_*\mid\mathbf{x}}, K_{\mathbf{x}_*\mid\mathbf{x}}$; `05-02`: $\sigma^2(\mathbf{x}'; \mathbf{x})$ |
| Global optimization convention | **Minimization:** $\mathbf{x}^* = \arg\min_{\mathbf{x}\in\mathcal{X}} f(\mathbf{x})$, incumbent $f_{\mathrm{best}} = \min_{1 \le i \le N} y_i$ | `03_sdm`: `f_max` while minimizing; `comp0168`: $y_{\mathrm{best}}, x_M$ |
| Standardized improvement | $\gamma(\mathbf{x}) = \dfrac{f_{\mathrm{best}} - \mu_N(\mathbf{x}) - \xi}{\sigma_N(\mathbf{x})}$ (slack $\xi \ge 0$) | Distinct from RL discount $\gamma$ and max info gain $\gamma_T$ via argument $(\mathbf{x})$ |
| Acquisition functions | $\alpha_{\mathrm{TS}}, \alpha_{\mathrm{LCB}}, \alpha_{\mathrm{UCB}}, \alpha_{\mathrm{PI}}, \alpha_{\mathrm{EI}}, \alpha_{\mathrm{US}}, \alpha_{\mathrm{IVR}}, \alpha_{\mathrm{BALD}}$ | `05-02` Cell 237: $a_{\mathrm{LCB}}$ erroneously used for IVR |
| Entropy & mutual information | Natural log $\ln$ (**nats** throughout): $H[X]$, $I(X; Y)$ | `comp0171` handwritten `log` without explicit base |
| Integral & BQ moments | $F = \int_{\mathcal{X}} f(\mathbf{x})\,d\nu(\mathbf{x})$, posterior $p(F \mid \mathbf{y}) = \mathcal{N}(\mu_F, \sigma_F^2)$, kernel mean $z(\mathbf{x})$, $k_{FF}$ | `05-01` / `l48-mlpw-07`: $k_F$ for variance, $k_F(X, X) - k_F(X, x)$ |

---

### `23.0.1` Truncated Normal Expectations & Gaussian Integral Identities

Let $\phi(z)$ and $\Phi(z)$ denote the **standard normal PDF and CDF**:
$$\phi(z) = \frac{1}{\sqrt{2\pi}}\exp\!\left(-\frac{z^2}{2}\right), \qquad \Phi(z) = \int_{-\infty}^{z} \phi(u)\,du = \frac{1}{2}\!\left(1 + \operatorname{erf}\!\left(\frac{z}{\sqrt{2}}\right)\right).$$
Observe the fundamental derivative identity:
$$\frac{d\phi(z)}{dz} = -z\,\phi(z) \implies \int_{-\infty}^{a} (-z)\,\phi(z)\,dz = \big[\phi(z)\big]_{-\infty}^{a} = \phi(a).$$

**Lemma 23.1 (Truncated Lower-Tail Linear Expectation).** Let $f \sim \mathcal{N}(\mu, \sigma^2)$ with $\sigma > 0$, let $c \in \mathbb{R}$ be any threshold, and define $z_c = (c - \mu)/\sigma$. Then:
$$\mathbb{E}\!\left[\max(0, c - f)\right] = \int_{-\infty}^{c} (c - f)\,\mathcal{N}(f \mid \mu, \sigma^2)\,df = (c - \mu)\Phi(z_c) + \sigma\,\phi(z_c) = (c - \mu)\Phi(z_c) + \sigma^2\,\mathcal{N}(c \mid \mu, \sigma^2).$$

*Proof.* Substitute $z = (f - \mu)/\sigma$, so $f = \mu + \sigma z$, $df = \sigma\,dz$, $c - f = (c - \mu) - \sigma z = \sigma(z_c - z)$, and $\mathcal{N}(f \mid \mu, \sigma^2)\,df = \phi(z)\,dz$. The upper limit $f = c$ maps to $z = z_c$:
$$\begin{aligned}
\int_{-\infty}^{c} (c - f)\,\mathcal{N}(f \mid \mu, \sigma^2)\,df
&= \sigma \int_{-\infty}^{z_c} (z_c - z)\,\phi(z)\,dz \\
&= \sigma z_c \int_{-\infty}^{z_c} \phi(z)\,dz + \sigma \int_{-\infty}^{z_c} (-z)\,\phi(z)\,dz \\
&= \sigma\!\left[z_c\,\Phi(z_c) + \phi(z_c)\right] = (c - \mu)\Phi(z_c) + \sigma\,\phi(z_c).
\end{aligned}$$
Finally, because $\mathcal{N}(c \mid \mu, \sigma^2) = \frac{1}{\sigma}\phi\!\left(\frac{c - \mu}{\sigma}\right) = \frac{1}{\sigma}\phi(z_c)$, we have $\sigma\,\phi(z_c) = \sigma^2\,\mathcal{N}(c \mid \mu, \sigma^2)$, confirming the exact algebraic equivalence of both forms. $\square$

**Limiting behaviour as $\sigma \to 0^+$:**
- If $c > \mu$, then $z_c \to +\infty$, $\Phi(z_c) \to 1$, $\sigma\,\phi(z_c) \to 0$, so the expectation converges to $c - \mu > 0$.
- If $c < \mu$, then $z_c \to -\infty$, $\Phi(z_c) \to 0$, $\sigma\,\phi(z_c) \to 0$, so it converges to $0$.
- If $c = \mu$, then $z_c = 0$, $\sigma\,\phi(0) = \sigma/\sqrt{2\pi} \to 0$.
Hence $\lim_{\sigma \to 0^+} \mathbb{E}[\max(0, c - f)] = \max(0, c - \mu)$ (and equals $0$ at any noiselessly observed point where $\mu = f(\mathbf{x}_i) \ge f_{\mathrm{best}}$).

> **Note on `E-P0-19`:** Carl Henrik Ek's `03_sequentialdecisionmaking.pdf` p. 3 Eq. (7) writes $(f(x_*) - \mu(x))\Psi(f(x_*)\mid\mu(x), k(x,x)) + k(x,x)\mathcal{N}(f(x_*)\mid\mu(x), k(x,x))$, which **is dimensionally and algebraically exact** because $k(x,x) = \sigma^2$ multiplies $\frac{1}{\sigma}\phi(z_c)$. The pitfall arises in code: `scipy.stats.norm.cdf(x, loc, scale)` and `norm.pdf(x, loc, scale)` expect the **standard deviation** `scale = sqrt(var)`, *not* the variance `var` (`varSigma`).

---

### `23.0.2` The Matérn Covariance Family & Sample-Path Differentiability

Let $r = \|\mathbf{x} - \mathbf{x}'\|_2 \ge 0$ be the Euclidean distance between two inputs (or $r = \sqrt{\sum_{d=1}^D (x_d - x_d')^2 / \ell_d^2}$ in ARD form with $\ell = 1$). The stationary, isotropic **Matérn covariance family** with signal variance $\sigma_f^2 > 0$, lengthscale $\ell > 0$, and smoothness parameter $\nu > 0$ is (`Ch. 11`):
$$k_{\mathrm{Mat},\nu}(r) = \sigma_f^2 \frac{2^{1-\nu}}{\Gamma(\nu)}\left(\frac{\sqrt{2\nu}\,r}{\ell}\right)^{\!\nu} K_\nu\!\left(\frac{\sqrt{2\nu}\,r}{\ell}\right),$$
where $\Gamma(\cdot)$ is the Gamma function and $K_\nu(\cdot)$ is the modified Bessel function of the second kind.

When $\nu = p + \frac{1}{2}$ for integer $p \ge 0$, $K_{p+1/2}$ reduces to a product of an exponential and a polynomial of degree $p$:
$$\begin{aligned}
k_{\mathrm{Mat},1/2}(r) &= \sigma_f^2 \exp\!\left(-\frac{r}{\ell}\right) && \text{(Ornstein–Uhlenbeck / exponential)}, \\
k_{\mathrm{Mat},3/2}(r) &= \sigma_f^2 \left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right), \\
k_{\mathrm{Mat},5/2}(r) &= \sigma_f^2 \left(1 + \frac{\sqrt{5}\,r}{\ell} + \frac{5r^2}{3\ell^2}\right)\exp\!\left(-\frac{\sqrt{5}\,r}{\ell}\right), \\
\lim_{\nu \to \infty} k_{\mathrm{Mat},\nu}(r) &= k_{\mathrm{SE}}(r) = \sigma_f^2 \exp\!\left(-\frac{r^2}{2\ell^2}\right) && \text{(Squared Exponential / RBF)}.
\end{aligned}$$

**Mean-square differentiability theorem:** A zero-mean stationary GP $f \sim \mathcal{GP}(0, k_{\mathrm{Mat},\nu})$ is **$q$-times mean-square differentiable** iff $\nu > q$ (equivalently, the spectral density $S(\omega) \propto (\frac{2\nu}{\ell^2} + 4\pi^2\|\omega\|_2^2)^{-(\nu + D/2)}$ has finite $2q$-th moment). Thus:
- $\nu = 1/2$: continuous but nowhere MS-differentiable ($C^0$ rough paths).
- $\nu = 3/2$: once MS-differentiable ($C^1$-like; default in rough physical optimization).
- $\nu = 5/2$: twice MS-differentiable ($C^2$-like; standard BO default in `BoTorch`/Snoek et al., 2012, allowing realistic finite smoothness without pathological analyticity).
- $\nu \to \infty$ (SE/RBF): infinitely MS-differentiable ($C^\infty$ analytic paths) — often unrealistically smooth for physical experiments and hyperparameter landscapes, because observing a tiny interval theoretically fixes all derivatives globally.

*(Fixes `E-P0-19` & `05-02` Cell 227: the SE denominator is always $2\ell^2$, never $\ell^2$ or $2\ell$.)*

---

### `23.0.3` Schur-Complement Rank-1 GP Variance Reduction Identity

Suppose a GP with observation noise variance $\sigma_n^2 \ge 0$ has been conditioned on $\mathcal{D}_N = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, yielding posterior mean $\mu_N(\cdot)$ and posterior latent covariance $k_N(\mathbf{x}, \mathbf{x}') = k(\mathbf{x}, \mathbf{x}') - \mathbf{k}(\mathbf{x})^\top\mathbf{K}_y^{-1}\mathbf{k}(\mathbf{x}')$, with latent variance $\sigma_N^2(\mathbf{x}) = k_N(\mathbf{x}, \mathbf{x})$.

**Proposition 23.1 (Rank-1 Sequential Conditioning).** Suppose we add a single new observation $y = f(\mathbf{x}) + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, \sigma_n^2)$ independent of $\mathcal{D}_N$) at input $\mathbf{x}$. Then for any test location $\mathbf{x}' \in \mathcal{X}$, the updated posterior latent variance $\sigma_{N+1}^2(\mathbf{x}'; \mathbf{x}) \triangleq \mathrm{Var}[f(\mathbf{x}') \mid \mathcal{D}_N, (\mathbf{x}, y)]$ satisfies
$$\sigma_{N+1}^2(\mathbf{x}'; \mathbf{x}) = \sigma_N^2(\mathbf{x}') - \frac{k_N(\mathbf{x}', \mathbf{x})^2}{\sigma_N^2(\mathbf{x}) + \sigma_n^2}, \qquad \Delta\sigma_N^2(\mathbf{x}'; \mathbf{x}) \triangleq \sigma_N^2(\mathbf{x}') - \sigma_{N+1}^2(\mathbf{x}'; \mathbf{x}) = \frac{k_N(\mathbf{x}', \mathbf{x})^2}{\sigma_N^2(\mathbf{x}) + \sigma_n^2}.$$

*Proof.* By sequential Bayesian updating, the posterior $\mathcal{GP}(\mu_N, k_N)$ serves as the prior before seeing $(\mathbf{x}, y)$. Under this prior, the pair $(f(\mathbf{x}'), y)$ is bivariate Gaussian:
$$\begin{bmatrix} f(\mathbf{x}') \\ y \end{bmatrix} \,\Bigg|\, \mathcal{D}_N \;\sim\; \mathcal{N}\!\left(\begin{bmatrix} \mu_N(\mathbf{x}') \\ \mu_N(\mathbf{x}) \end{bmatrix},\; \begin{bmatrix} \sigma_N^2(\mathbf{x}') & k_N(\mathbf{x}', \mathbf{x}) \\ k_N(\mathbf{x}', \mathbf{x}) & \sigma_N^2(\mathbf{x}) + \sigma_n^2 \end{bmatrix}\right).$$
Applying the conditional Gaussian Schur complement (`Ch. 09`, `Ch. 11`) directly yields $\mathrm{Var}[f(\mathbf{x}') \mid \mathcal{D}_N, y] = \sigma_N^2(\mathbf{x}') - k_N(\mathbf{x}', \mathbf{x})^2 / (\sigma_N^2(\mathbf{x}) + \sigma_n^2)$. $\square$

**Key consequence:** Notice that $y$ **does not appear** in $\Delta\sigma_N^2(\mathbf{x}'; \mathbf{x})$! For fixed kernel hyperparameters, the entire information gain in GP posterior variance from querying $\mathbf{x}$ is known *before* evaluating the expensive simulator. This enables **model-based optimal experimental design** (both **IVR** in §23.2.3 and **BQ-IVR** in §23.3.3).

---

### `23.0.4` Linear Functionals of Gaussian Processes

Let $f \sim \mathcal{GP}(m, k)$ on $\mathcal{X} \subseteq \mathbb{R}^D$, and let $\nu$ be a finite Borel measure on $\mathcal{X}$ (e.g., Lebesgue measure restricted to a compact box $[a, b]^D$, or a Gaussian probability measure $\mathcal{N}(\mathbf{x} \mid \mathbf{m}, \mathbf{V})$). Define the **linear integral functional**
$$F \triangleq \mathcal{L}[f] = \int_{\mathcal{X}} f(\mathbf{x})\,d\nu(\mathbf{x}).$$
Assume $\int_{\mathcal{X}} |m(\mathbf{x})|\,d\nu(\mathbf{x}) < \infty$ and $\iint_{\mathcal{X}\times\mathcal{X}} |k(\mathbf{x}, \mathbf{x}')|\,d\nu(\mathbf{x})\,d\nu(\mathbf{x}') < \infty$. Because $F$ is the $L^2$-limit of finite Riemann sums $\sum_j w_j f(\mathbf{x}_j)$, and finite linear combinations of jointly Gaussian random variables remain jointly Gaussian, $(f(\mathbf{X}), F)$ is **jointly Gaussian** with moments obtained by interchanging expectation and integration (Fubini's theorem):
$$\begin{aligned}
\mu_{F,0} &\triangleq \mathbb{E}[F] = \int_{\mathcal{X}} m(\mathbf{x})\,d\nu(\mathbf{x}), \\
z(\mathbf{x}_i) &\triangleq \mathrm{Cov}(f(\mathbf{x}_i), F) = \int_{\mathcal{X}} k(\mathbf{x}_i, \mathbf{x})\,d\nu(\mathbf{x}) && (\text{the \textbf{kernel mean embedding}}), \\
k_{FF} &\triangleq \mathrm{Var}[F] = \iint_{\mathcal{X}\times\mathcal{X}} k(\mathbf{x}, \mathbf{x}')\,d\nu(\mathbf{x})\,d\nu(\mathbf{x}').
\end{aligned}$$
This immediately unlocks closed-form **Bayesian Quadrature** (§23.3.2).

---

### Worked Numerical Example `23.0` *(Bridge Verification)*

1. **Truncated Normal Expectation (`EI` equivalence):** Take incumbent $c = -1.0$, posterior mean $\mu = -0.6$, std $\sigma = 0.5$ (so variance $\sigma^2 = 0.25$). Then:
   $$z_c = \frac{-1.0 - (-0.6)}{0.5} = -0.8, \qquad \Phi(-0.8) = 0.211855, \qquad \phi(-0.8) = 0.289692.$$
   - Standard form: $\sigma[z_c\Phi(z_c) + \phi(z_c)] = 0.5[-0.8(0.211855) + 0.289692] = \mathbf{0.060104}$.
   - Ek Eq. (7) form: $(c - \mu)\Phi(z_c) + \sigma^2 \mathcal{N}(c \mid \mu, \sigma^2) = (-0.4)(0.211855) + 0.25(0.289692/0.5) = \mathbf{0.060104}$ (identical; Simpson quadrature on $[-10, -1]$ confirms $0.0601036169$).
   - **Pitfall demonstration:** Erroneously passing variance `0.25` as `scale` to `norm.cdf`/`norm.pdf` yields $0.089001$ (+48.1% error!).

2. **Matérn vs. SE Decay ($\sigma_f^2 = 1.0, \ell = 1.0$):**

| Distance $r$ | Matérn-1/2 | Matérn-3/2 | Matérn-5/2 | SE (RBF) |
|---:|---:|---:|---:|---:|
| $0.5$ | $0.606531$ | $0.784888$ | $0.828649$ | $0.882497$ |
| $1.0$ | $0.367879$ | $0.483358$ | $0.523994$ | $0.606531$ |
| $2.0$ | $0.135335$ | $0.139731$ | $0.138660$ | $0.135335$ |

Notice that at small distances ($r = 0.5$) SE maintains higher correlation (flatter quadratic crest at $r = 0$), whereas Matérn-1/2 drops linearly with slope $-1/\ell$ (rough sample paths).

3. **Schur-Complement Rank-1 Variance Reduction:** For Forrester observations $\mathbf{X} = [0.1, 0.5, 0.9]$, Matérn-5/2 ($\sigma_f^2 = 20.0, \ell = 0.25$), and noise variance $\sigma_n^2 = 0.04$: at $x' = 0.4$ and candidate $x = 0.3$, we obtain $\sigma_N^2(0.4) = 3.480361$, $\sigma_N^2(0.3) = 6.615412$, and $k_N(0.4, 0.3) = 4.169418$. Proposition 23.1 predicts:
   $$\Delta\sigma_N^2(0.4; 0.3) = \frac{4.169418^2}{6.615412 + 0.04} = \mathbf{2.612017} \implies \sigma_{N+1}^2(0.4; 0.3) = 3.480361 - 2.612017 = \mathbf{0.868343}.$$
   Refitting the full 4-point GP for $y_{\text{new}} \in \{-100, 0, +100\}$ yields the exact same $\sigma_{N+1}^2(0.4) = 0.8683433927$ (max difference $< 10^{-12}$).

---

## `23.1` Sequential Black-Box BO: Thompson Sampling, UCB, PI, Expected Improvement & Simple Regret

### `23.1.1` Problem Formulation & Corrected Sequential BO Loop

Consider an expensive, gradient-free black-box function $f : \mathcal{X} \to \mathbb{R}$ over a compact domain $\mathcal{X} \subset \mathbb{R}^D$. We seek the **global minimizer**:
$$\mathbf{x}^* = \arg\min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x}), \qquad f^* = \min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x}),$$
from noisy evaluations $y_i = f(\mathbf{x}_i) + \varepsilon_i$, $\varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_n^2)$ (maximization is recovered by minimizing $-f$).

Because each evaluation of $f$ is costly (e.g., training a deep neural network, running a CFD/climate simulator, or performing a wet-lab assay), **Bayesian Optimization (BO)** (Močkus, 1975; Jones et al., 1998; Snoek et al., 2012) replaces direct search on $f$ with two coupled components:
1. A **probabilistic surrogate model** $p(f \mid \mathcal{D}_t)$ — canonically a Gaussian Process $f \sim \mathcal{GP}(m, k_{\boldsymbol{\theta}})$ — capturing both predicted value $\mu_t(\mathbf{x})$ and epistemic uncertainty $\sigma_t(\mathbf{x})$.
2. A cheap-to-evaluate **acquisition function** $\alpha(\mathbf{x}; \mathcal{D}_t, p(f \mid \mathcal{D}_t))$ encoding the **exploration–exploitation trade-off** (query uncertain regions vs. query promising low-mean regions).

```
Algorithm 23.1: Sequential Bayesian Optimization (Minimization Convention)
---------------------------------------------------------------------------
Input : Objective oracle f, compact domain X (or finite pool X_cand),
        GP prior (m, k_theta), noise variance sigma_n^2, acquisition alpha,
        initial design size n_0, BO budget T.
1. Choose initial space-filling design X_0 = {x_1, ..., x_{n_0}} (e.g. LHS).
2. Evaluate y_i = f(x_i) + eps_i for i = 1, ..., n_0; set D_{n_0} = {(x_i, y_i)}.
   If using finite pool X_cand: remove X_0 from X_cand.
3. Set current incumbent f_best = min_{1 <= i <= n_0} y_i.
   (Noisy-case variant: fit GP first and set f_best = min_{x in D_{n_0}} mu(x).)
4. For t = n_0, n_0 + 1, ..., n_0 + T - 1:
   a. [Optional] Update hyperparameters theta (Type-II ML / MAP / MCMC).
   b. Compute GP posterior predictive (mu_t(x), sigma_t^2(x)) over X (or X_cand).
   c. Select next query point: x_{t+1} = argmax_{x in X (or X_cand)} alpha(x; D_t).
      (In continuous X: multi-start L-BFGS-B on alpha.)
   d. Observe y_{t+1} = f(x_{t+1}) + eps_{t+1}.
   e. Update D_{t+1} = D_t U {(x_{t+1}, y_{t+1})}; if finite pool, remove x_{t+1} from X_cand.
   f. If y_{t+1} < f_best: set f_best = y_{t+1}, x_best = x_{t+1}.
5. Return (x_best, f_best) [or argmin_{x in D} mu_{n_0+T}(x) under heavy noise].
```

*(Fixes `E-P0-19` in `03_sequentialdecisionmaking.pdf` Alg. 1: replaces `argmin` with `min` on line 3 for scalar incumbent $f_{\mathrm{best}}$, explicitly removes selected $x'$ from the finite candidate pool $\mathcal{X}_{\mathrm{cand}}$, and fixes `comp0168` Cell 27's `"largest f(x)"` typo under minimization.)*

---

### `23.1.2` Intractability of $p(\mathbf{x}^* \mid \mathcal{D})$ & Thompson Sampling (Thompson, 1933)

Given a GP posterior $p(f \mid \mathcal{D}_t)$, the true posterior distribution over the global minimizer $\mathbf{x}^*$ is
$$p(\mathbf{x}^* \mid \mathcal{D}_t) = \int \delta\!\left(\mathbf{x}^* - \arg\min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})\right) p(f \mid \mathcal{D}_t)\,df.$$
Even though $p(f \mid \mathcal{D}_t)$ is Gaussian, $p(\mathbf{x}^* \mid \mathcal{D}_t)$ is **analytically intractable** because $\arg\min_{\mathbf{x} \in \mathcal{X}}$ is a nonlinear, global functional that couples the values of $f$ at *all* uncountably many points in $\mathcal{X}$ simultaneously (for a finite grid of $M$ points, $P(f_i < f_j\;\forall j \ne i)$ requires an $(M-1)$-dimensional correlated multivariate Gaussian orthant integral with no closed form for $M > 3$).

**Thompson Sampling (TS)** (Thompson, 1933) bypasses computing $p(\mathbf{x}^* \mid \mathcal{D}_t)$ explicitly by **probability matching**: draw a single sample function $\tilde{f}_t \sim p(f \mid \mathcal{D}_t)$ and query its minimizer:
$$\mathbf{x}_{t+1} = \arg\min_{\mathbf{x} \in \mathcal{X}} \tilde{f}_t(\mathbf{x}).$$
Equivalently, $\alpha_{\mathrm{TS}}(\mathbf{x}) = \delta(\mathbf{x} - \arg\min_{\mathbf{x}'}\tilde{f}_t(\mathbf{x}'))$, so $\mathbb{P}(\mathbf{x}_{t+1} = \mathbf{x}) = p(\mathbf{x}^* = \mathbf{x} \mid \mathcal{D}_t)$ — querying any point with probability equal to the posterior belief that it is optimal.

- **Exact discrete draw (grid size $M$):** Compute $\boldsymbol{\mu}_t \in \mathbb{R}^M$ and $\mathbf{K}_t \in \mathbb{R}^{M \times M}$, Cholesky-factor $\mathbf{K}_t + \epsilon_{\mathrm{jit}}\mathbf{I}_M = \mathbf{L}_t\mathbf{L}_t^\top$ ($\mathcal{O}(M^3)$), sample $\tilde{\mathbf{f}}_t = \boldsymbol{\mu}_t + \mathbf{L}_t\mathbf{z}$ ($\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_M)$), and take $\arg\min_m \tilde{f}_{t,m}$.
- **Scalable continuous draw:** Approximate the prior via **Random Fourier Features** (`Ch. 07`, Rahimi & Recht) or **Matheron's pathwise conditioning rule** (Wilson et al., 2020), then minimize the resulting differentiable sample path $\tilde{f}_t$ continuously via L-BFGS-B.
- **Strengths vs. limitations:** Parameter-free exploration, naturally randomized, trivially parallelizes to batch BO (draw $B$ independent samples $\tilde{f}_t^{(1)}, \dots, \tilde{f}_t^{(B)}$). Conversely, exact grid Cholesky scales as $\mathcal{O}(M^3)$ and suffers grid discretization in high $D$, and single-sample randomness yields higher variance across small budgets than deterministic EI/UCB.

---

### `23.1.3` Lower / Upper Confidence Bound (`LCB` / `UCB`, Cox & John, 1997; Srinivas et al., 2010)

The optimism-in-the-face-of-uncertainty principle selects points with the most optimistic plausible function value at confidence width $\kappa_t > 0$:
$$\alpha_{\mathrm{LCB}}(\mathbf{x}) = -\!\left(\mu_t(\mathbf{x}) - \kappa_t\,\sigma_t(\mathbf{x})\right) = \kappa_t\,\sigma_t(\mathbf{x}) - \mu_t(\mathbf{x}) \quad (\text{minimization, maximize } \alpha_{\mathrm{LCB}}).$$
For maximization, the symmetric form is $\alpha_{\mathrm{UCB}}(\mathbf{x}) = \mu_t(\mathbf{x}) + \kappa_t\,\sigma_t(\mathbf{x})$.

- **Role of $\kappa_t$:** Small $\kappa_t$ focuses on low-mean exploitation; large $\kappa_t$ drives high-variance exploration.
- **Sublinear regret theorem (Srinivas et al., 2010):** Let $\beta_t = \kappa_t^2 = 2\ln(|\mathcal{X}| t^2 \pi^2 / (6\delta))$ for a finite domain $\mathcal{X}$ (with analogous $\ln t$ schedules for compact continuous domains with Lipschitz kernels) and failure probability $\delta \in (0, 1)$. With probability at least $1 - \delta$, the cumulative regret $R_T = \sum_{t=1}^T [f(\mathbf{x}_t) - f(\mathbf{x}^*)]$ satisfies
  $$R_T = \mathcal{O}\!\left(\sqrt{T\,\beta_T\,\gamma_T}\right),$$
  where $\gamma_T \triangleq \max_{|A| = T} I(\mathbf{y}_A; \mathbf{f}_A) = \max_{|A|=T} \frac{1}{2}\ln|\mathbf{I}_T + \sigma_n^{-2}\mathbf{K}_A|$ (**nats**) is the **maximum information gain** (which grows as $\mathcal{O}((\ln T)^{D+1})$ for SE and $\mathcal{O}(T^{D/(2\nu+D)}\ln T)$ for Matérn-$\nu$). Thus $R_T / T \to 0$ (no-regret convergence) for SE and sufficiently smooth Matérn kernels.

---

### `23.1.4` Probability of Improvement (`PI`, Kushner, 1963)

Define the binary improvement utility with target slack (exploration margin) $\xi \ge 0$:
$$u_{\mathrm{PI}}(\mathbf{x}) = \mathbb{I}\!\left[f(\mathbf{x}) \le f_{\mathrm{best}} - \xi\right].$$
Taking the expectation over $f(\mathbf{x}) \mid \mathcal{D}_t \sim \mathcal{N}(\mu_t(\mathbf{x}), \sigma_t^2(\mathbf{x}))$ yields
$$\alpha_{\mathrm{PI}}(\mathbf{x}) = \mathbb{E}[u_{\mathrm{PI}}(\mathbf{x}) \mid \mathcal{D}_t] = \int_{-\infty}^{f_{\mathrm{best}} - \xi} \mathcal{N}(f \mid \mu_t(\mathbf{x}), \sigma_t^2(\mathbf{x}))\,df = \Phi(\gamma(\mathbf{x})), \qquad \gamma(\mathbf{x}) \triangleq \frac{f_{\mathrm{best}} - \mu_t(\mathbf{x}) - \xi}{\sigma_t(\mathbf{x})}.$$
- **Boundary behaviour ($\sigma_t(\mathbf{x}) = 0$):** $\alpha_{\mathrm{PI}}(\mathbf{x}) = 1$ if $\mu_t(\mathbf{x}) < f_{\mathrm{best}} - \xi$, else $0$.
- **Why PI with $\xi = 0$ over-exploits:** PI rewards the *probability* of beating $f_{\mathrm{best}}$ regardless of the *magnitude* of improvement. A point right next to $\mathbf{x}_{\mathrm{best}}$ with tiny $\sigma_t = 0.01$ and mean $f_{\mathrm{best}} - 0.005$ has $\gamma = +0.5$ ($\Phi = 0.69$), beating an unexplored basin with $\mu_t = f_{\mathrm{best}} + 0.5$ and $\sigma_t = 2.0$ ($\gamma = -0.25$, $\Phi = 0.40$) even though the basin offers massive potential gain. Raising $\xi > 0$ forces PI to ignore tiny improvements and seek larger $\sigma_t$. *(Fixes `comp0168` Cell 24 typo $\Phi(x)$ $\to$ $\Phi(\gamma(x))$.)*

---

### `23.1.5` Expected Improvement (`EI`, Močkus, 1975; Jones et al., 1998)

Expected Improvement fixes PI's magnitude blindness by weighting each improvement by its exact size. Define the hinge utility (with optional slack $\xi \ge 0$):
$$u_{\mathrm{EI}}(\mathbf{x}) = \max\!\left(0,\; f_{\mathrm{best}} - \xi - f(\mathbf{x})\right).$$
Applying **Lemma 23.1** with threshold $c = f_{\mathrm{best}} - \xi$ yields:
$$\begin{aligned}
\alpha_{\mathrm{EI}}(\mathbf{x}) &= \mathbb{E}\!\left[u_{\mathrm{EI}}(\mathbf{x}) \mid \mathcal{D}_t\right] = \int_{-\infty}^{f_{\mathrm{best}} - \xi} (f_{\mathrm{best}} - \xi - f)\,\mathcal{N}(f \mid \mu_t(\mathbf{x}), \sigma_t^2(\mathbf{x}))\,df \\
&= \underbrace{\left(f_{\mathrm{best}} - \xi - \mu_t(\mathbf{x})\right)\Phi(\gamma(\mathbf{x}))}_{\text{exploitation}} + \underbrace{\sigma_t(\mathbf{x})\,\phi(\gamma(\mathbf{x}))}_{\text{exploration}} \\
&= \sigma_t(\mathbf{x})\!\left[\gamma(\mathbf{x})\,\Phi(\gamma(\mathbf{x})) + \phi(\gamma(\mathbf{x}))\right] \qquad (\sigma_t(\mathbf{x}) > 0),
\end{aligned}$$
and $\alpha_{\mathrm{EI}}(\mathbf{x}) = 0$ when $\sigma_t(\mathbf{x}) = 0$ (assuming $\xi \ge 0$ and noiseless observations). For **maximization**, the integral limits flip to $\int_{f_{\mathrm{best}} + \xi}^{+\infty} (f - f_{\mathrm{best}} - \xi)\,\mathcal{N}(f \mid \mu_t, \sigma_t^2)\,df$ and the standardized score flips sign to $\gamma_{\max}(\mathbf{x}) = (\mu_t(\mathbf{x}) - f_{\mathrm{best}} - \xi)/\sigma_t(\mathbf{x})$.

**Exact Gradient & Monotonicity Proof:** Using $\Phi'(\gamma) = \phi(\gamma)$, $\phi'(\gamma) = -\gamma\phi(\gamma)$, $\partial\gamma/\partial\mu = -1/\sigma$, and $\partial\gamma/\partial\sigma = -\gamma/\sigma$:
$$\begin{aligned}
\frac{\partial \alpha_{\mathrm{EI}}}{\partial \mu_t} &= \sigma_t\!\left[\Phi(\gamma) + \gamma\phi(\gamma) - \gamma\phi(\gamma)\right]\!\left(-\frac{1}{\sigma_t}\right) = -\Phi(\gamma(\mathbf{x})) \le 0, \\
\frac{\partial \alpha_{\mathrm{EI}}}{\partial \sigma_t} &= \big[\gamma\Phi(\gamma) + \phi(\gamma)\big] + \sigma_t\,\Phi(\gamma)\!\left(-\frac{\gamma}{\sigma_t}\right) = \phi(\gamma(\mathbf{x})) > 0.
\end{aligned}$$
Thus EI is strictly **decreasing in $\mu_t$** (exploitation) and strictly **increasing in $\sigma_t$** (exploration) everywhere $\sigma_t > 0$, explaining why it naturally balances both forces and admits exact analytical gradients for `L-BFGS-B` acquisition optimization. (In `PyTorch`/`BoTorch`, **LogEI** [Ament et al., 2023] optimizes $\ln\alpha_{\mathrm{EI}}$ to prevent numerical vanishing in the deep Gaussian tail $\gamma \ll -5$.)

**Comparison of Core BO Acquisition Functions:**

| Acquisition | Formula (Minimization, Maximize $\alpha$) | Hyperparam | Exploration–Exploitation Character | Analytic Gradient? |
|---|---|---|---|---|
| **TS** | $\delta(\mathbf{x} - \arg\min \tilde{f}_t(\mathbf{x}))$, $\tilde{f}_t \sim p(f\mid\mathcal{D}_t)$ | None | Randomized probability matching | On sample path $\tilde{f}_t$ |
| **LCB** | $\kappa_t\sigma_t(\mathbf{x}) - \mu_t(\mathbf{x})$ | $\kappa_t > 0$ | Tunable additive optimism; regret guarantee | Trivial |
| **PI** | $\Phi(\gamma(\mathbf{x}))$ | $\xi \ge 0$ | Ignores improvement size; myopic at $\xi = 0$ | Yes ($\phi(\gamma)\nabla\gamma$) |
| **EI** | $\sigma_t(\mathbf{x})[\gamma(\mathbf{x})\Phi(\gamma(\mathbf{x})) + \phi(\gamma(\mathbf{x}))]$ | $\xi \ge 0$ | Weights improvement size; balanced default | Yes (exact $\partial_\mu, \partial_\sigma$) |

---

### `23.1.6` Regret Metrics, Benchmark Functions & Practical BO Challenges

Because each run of BO depends on random initial points, observation noise, and (for TS) random function draws, performance is summarized across multiple independent restarts using:
- **Simple Regret** (best-found error; primary metric for optimization):
  $$r_T \triangleq \min_{1 \le t \le T} f(\mathbf{x}_t) - f(\mathbf{x}^*) \ge 0.$$
  Plot mean $\pm 2\,\text{std}$ alongside best/worst curves vs. total evaluation count $T$ (including $n_0$).
- **Cumulative Regret** (online cost; primary metric in bandits/GP-UCB theory):
  $$R_T \triangleq \sum_{t=1}^T \big[f(\mathbf{x}_t) - f(\mathbf{x}^*)\big].$$

**Standard Benchmarks in `M23` (with exact ground-truth optima verified):**
1. **Classic Forrester (2008)** on $[0, 1]$: $f_{\mathrm{Forrester}}(x) = (6x - 2)^2\sin(12x - 4)$. Global minimum $x^* = 0.757249$, $f(x^*) = -6.020740$ (note: `comp0168` cites the approximate value $0.78$).
2. **Ek (2024) 1D Test Function** on $[-1, 2]$: $f_{\mathrm{Ek}}(x) = \sin(3x) + x^2 - 0.7x$ (written double-negated as `-(-sin(3x) - x^2 + 0.7x)` in `03_sequentialdecisionmaking.pdf` p. 4 and `01-practical-one.ipynb`). Global minimum $x^* = -0.359394$, $f(x^*) = -0.500360$; secondary local minimum $x = 1.332682$, $f(x) = +0.087640$.
3. **1D Humps (`comp0168`)** on $[-2, 10]$: $f_{\mathrm{humps}}(x) = -\big(e^{-(x-2)^2} + e^{-(x-6)^2/10} + (x^2 + 1)^{-1}\big)$. Multi-modal testbed for tuning slack $\xi$ and LCB $\kappa$.
4. **1D Rastrigin** (correcting `comp0168` `E-P0-28`, which misspelled `rastrigrin`/`rastgrin` and copied the Forrester body!): $f_{\mathrm{Rastrigin}}(x) = 10 + x^2 - 10\cos(2\pi x)$ on $[-5.12, 5.12]$ ($x^* = 0, f^* = 0$).
5. **2D Rosenbrock** (correcting `assessment/bayesopt-notebook` `E-P0-20` `meshgrid` broadcast bug): $f_{\mathrm{Rosen}}(x_1, x_2) = 100(x_2 - x_1^2)^2 + (1 - x_1)^2$ evaluated row-wise `(N, 2) -> (N,)` ($x^* = (1, 1), f^* = 0$).

**Practical Challenges in Real-World BO (`l48-mlpw-06.pdf`):**
- **Initial design & prior mismatch (Bodin et al., 2020):** Fitting hyperparameters to $n_0 = 2$–$3$ points causes severe local overfitting or model collapse, trapping EI in a false mode.
- **Inner-loop hyperparameter instability:** Type-II ML can collapse $\ell \to 0$ or $\ell \to \infty$ early in BO; prefer **MAP priors** (e.g., Gamma/LogNormal priors on $\ell, \sigma_f^2, \sigma_n^2$), **multi-start L-BFGS-B**, or **fully Bayesian MCMC marginalization** of the acquisition function: $\bar{\alpha}(\mathbf{x}) = \int \alpha(\mathbf{x}; \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D}_t)\,d\boldsymbol{\theta}$.
- **Objective is a proxy:** Optimizing validation loss or a cheap simulator only improves the real-world KPI if the proxy faithfully tracks it.
- **High-dimensional scaling ($D \gtrsim 20$):** Stationary isotropic kernels suffer distance concentration, while acquisition optimization volume grows exponentially; remedies include ARD, additive kernels, linear/random embeddings (REMBO/HESBO), or trust-region BO (TuRBO).
- **Greedy myopia:** One-step EI ignores the downstream value of information across remaining steps $T - t$; non-myopic lookahead (e.g., Knowledge Gradient, Entropy Search / PES / MES) reduces myopia at higher compute cost.

---

### Worked Numerical Example `23.1` *(Acquisitions on Forrester & 2D Rosenbrock)*

Condition a zero-mean GP with Matérn-5/2 kernel ($\sigma_f^2 = 20.0, \ell = 0.25, \sigma_n^2 = 10^{-8}$) on 3 noiseless Forrester observations: $(0.1, -0.656577)$, $(0.5, 0.909297)$, $(0.9, 5.711950)$. Thus $f_{\mathrm{best}} = -0.656577$.

| $x_*$ | $\mu_3(x_*)$ | $\sigma_3(x_*)$ | $\gamma(x_*)\;(\xi=0)$ | $\alpha_{\mathrm{PI}}\;(\xi=0)$ | $\alpha_{\mathrm{EI}}\;(\xi=0)$ | $\alpha_{\mathrm{EI}}\;(\xi=0.1)$ | $\alpha_{\mathrm{LCB}}\;(\kappa=2)$ | $\alpha_{\mathrm{EI}}$ (100k MC) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $0.30$ | $-0.237457$ | $2.567741$ | $-0.163225$ | $0.435171$ | $\mathbf{0.828436}$ | $0.785684$ | $\mathbf{5.372939}$ | $0.828652$ |
| $0.50$ | $0.909297$ | $0.000100$ | $-15658.74$ | $0.000000$ | $0.000000$ | $0.000000$ | $-0.909097$ | $0.000000$ |
| $0.70$ | $3.464797$ | $2.567741$ | $-1.605058$ | $0.054241$ | $0.058971$ | $0.053757$ | $1.670685$ | $0.058860$ |
| $0.75$ | $4.246119$ | $2.397798$ | $-2.044666$ | $0.020444$ | $0.018048$ | $0.016103$ | $0.549478$ | $0.018469$ |
| $0.80$ | $4.961333$ | $1.881071$ | $-2.986549$ | $0.001411$ | $0.000754$ | $0.000624$ | $-1.199192$ | $0.000732$ |

- **Exact derivative check at $x_* = 0.75$:** Finite-difference $\partial\alpha_{\mathrm{EI}}/\partial\mu = -0.020444 = -\Phi(-2.044666)$ and $\partial\alpha_{\mathrm{EI}}/\partial\sigma = +0.049328 = \phi(-2.044666)$ (error $< 10^{-7}$).
- **2D Rosenbrock row-wise check:** Evaluating `[(0, 0), (-1, 1), (1, 1)]` returns shape `(3,)` with exact values `[1.0, 4.0, 0.0]` (never a `(9, 9)` outer `meshgrid` broadcast!).
- **Regret takeaway:** On 10 seeds of Forrester ($n_0 = 3$, 12 BO iterations, $n_{\mathrm{grid}} = 100$), exact EI reaches **mean regret $0.0000$** (std $0.0000$) vs. LCB($\kappa=2$) $0.4893$, PI($\xi=0.01$) $0.9833$, Random Search $1.2304$, and TS $1.7599$.

---

## `23.2` Compound-Kernel BO, Active Experimental Design (LHS, Uncertainty Sampling, IVR) & BALD Active Learning

### `23.2.1` Domain-Structured Priors via Compound Kernels

Generic stationary kernels (SE, Matérn) treat every domain equally and therefore require many samples to rediscover known physical symmetries. Because the sum of PSD kernels is PSD (`Ch. 11`), domain structure is encoded directly through **additive compound kernels**.

Consider Ek's planetary temperature model (`03_sequentialdecisionmaking.pdf` §4.1.1, domain $x \in [0, 10]$ days):
$$f_{\mathrm{temp}}(x) = \alpha\sin\!\left(\frac{2\pi x}{10}\right) + \beta\sin\!\left(\frac{2\pi x}{0.5}\right) + \gamma x, \qquad y_i = f_{\mathrm{temp}}(x_i) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, 0.1^2),$$
with $\{\alpha, \beta, \gamma\} = \{1.0, 0.5, 0.2\}$. Encoding the yearly ($p = 10$), daily ($p = 0.5$), linear warming trend, smooth residual, and observation noise gives a **5-term compound kernel**:
$$k_{\mathrm{cmpnd}}(x, x') = k_{\mathrm{SE}}(x, x'; \ell=4.0) + k_{\mathrm{Per}}(x, x'; p=10.0) + k_{\mathrm{Per}}(x, x'; p=0.5) + k_{\mathrm{Lin}}(x, x') + \sigma_n^2\delta_{xx'}.$$
Adding $k_{\mathrm{SE}}$ retains universal smooth support (so unmodeled residuals remain representable), while the periodic and linear components concentrate prior probability mass onto functions matching the physics. As a result, BO identifies the oscillation envelope and global minimum far faster than a single isotropic SE kernel.

*(Errata resolved — `E-P0-19`: `03_sequentialdecisionmaking.pdf` p. 7 prose says `"variance 0.1"` while Eq. (12) correctly writes $\mathcal{N}(0, 0.1^2)$, i.e. variance $\sigma_n^2 = 0.01$ and std $0.1$; prose also says `"four terms"` while p. 9 code sums **five** kernels above. Furthermore, with $\gamma = 0.2$, the true global minimum is on **Day 0** at $x^* = 0.364688, f(x^*) = -0.195730$, while Day 6–8 contains only a local minimum $x = 6.875510, f = -0.048890$ — Ek's prose `"sometime during day 7"` corresponds to a much smaller warming trend, e.g. $\gamma = 0.02 \implies x^* = 7.375369, f = -1.349423$.)*

---

### `23.2.2` Space-Filling Designs (LHS) & GP Emulation for Uncertainty Propagation (2D Branin)

Before starting an active loop, we need a **model-free initial design** $\mathbf{X}_0 \in \mathbb{R}^{N \times D}$:
- **Full factorial grid:** $m^D$ points — suffers the curse of dimensionality and projects poorly onto lower-dimensional subspaces (many points share identical $x_d$ coordinates).
- **Uniform random MC:** $\mathbf{x}_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}([0,1]^D)$ — leaves accidental clusters and empty gaps at small $N$.
- **Latin Hypercube Sampling (LHS)** (McKay et al., 1979): Divide each coordinate axis $d \in \{1, \dots, D\}$ into $N$ equal strata $\big[\frac{j-1}{N}, \frac{j}{N}\big)$, draw independent uniform random permutations $\pi_d \in S_N$, and sample one point uniformly within each stratum:
  $$x_{i,d} = \frac{\pi_d(i) - 1 + U_{i,d}}{N}, \qquad U_{i,d} \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, 1), \quad i = 1,\dots,N,\; d = 1,\dots,D.$$
  Every 1D marginal projection contains **exactly one point per stratum**, guaranteeing uniform coverage of every variable regardless of $D$. For any additive decomposition $f(\mathbf{x}) = \sum_d f_d(x_d) + r(\mathbf{x})$, LHS strictly eliminates the variance of all main effects at rate $\mathcal{O}(N^{-2})$ rather than $\mathcal{O}(N^{-1})$ (Stein, 1987). *(Modernized API: `scipy.stats.qmc.LatinHypercube(d=D, seed=...)`, replacing deprecated `pyDOE`, `E-P1-01`.)*

**Uncertainty Propagation via GP Emulation (2D Branin):**
Consider the 2D **Branin-Hoo** function on $\mathcal{X} = [-5, 10] \times [0, 15]$:
$$f_{\mathrm{Branin}}(x_1, x_2) = a\!\left(x_2 - b x_1^2 + c x_1 - r\right)^2 + s(1 - t)\cos(x_1) + s,$$
with $a = 1$, $b = \frac{5.1}{4\pi^2}$, $c = \frac{5}{\pi}$, $r = 6$, $s = 10$, $t = \frac{1}{8\pi}$. *(Fixes `05-02` Cell 111 typo `s(1 - t cos(x_1))`; Cell 113 code is correct!)* Branin has three global minima all equal to $f^* = 0.397887$ at $(-\pi, 12.275)$, $(\pi, 2.275)$, and $(9.42478, 2.475)$.

For $\mathbf{U} \sim \mathcal{U}([-5, 10] \times [0, 15])$, we estimate two uncertainty-propagation quantities from a small GP emulator trained on $N = 25$ points (with SE-ARD + Constant/Bias kernel and tiny fixed jitter noise $\sigma_n^2 = 10^{-5}$):
1. **Expected value $\mathcal{M} = \mathbb{E}_{\mathbf{U}}[f(\mathbf{U})]$** and **its epistemic error bar** (answering `05-02` Exercise 1):
   Draw $S$ MC inputs $\mathbf{u}_1, \dots, \mathbf{u}_S \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(\mathcal{X})$. Under the GP posterior $f \sim \mathcal{GP}(\mu_N, k_N)$, the linear average $\hat{\mathcal{M}} = \frac{1}{S}\sum_{s=1}^S f(\mathbf{u}_s)$ is Gaussian with mean and **full epistemic variance**:
   $$\mathbb{E}[\hat{\mathcal{M}} \mid \mathcal{D}_N] = \frac{1}{S}\sum_{s=1}^S \mu_N(\mathbf{u}_s), \qquad \mathrm{Var}[\hat{\mathcal{M}} \mid \mathcal{D}_N] = \frac{1}{S^2}\sum_{s=1}^S\sum_{r=1}^S k_N(\mathbf{u}_s, \mathbf{u}_r).$$
   *(Important: the cross-terms $k_N(\mathbf{u}_s, \mathbf{u}_r)$ do **not** vanish as $S \to \infty$! Treating $\mu_N(\mathbf{u}_s)$ as independent would falsely shrink the epistemic error bar to zero by $1/\sqrt{S}$. In practice, estimate $\mathrm{Var}[\hat{\mathcal{M}}]$ by averaging $K$ joint posterior function draws $\tilde{f}^{(k)}$ over the same $\{\mathbf{u}_s\}$, giving both GP epistemic variance and finite-MC variance cleanly.)*
2. **Exceedance probability $P_\tau = \mathbb{P}(f(\mathbf{U}) > \tau)$** for $\tau = 200$ (answering `05-02` Exercise 2):
   By iterated expectation over $f(\mathbf{u}_s) \mid \mathcal{D}_N \sim \mathcal{N}(\mu_N(\mathbf{u}_s), \sigma_N^2(\mathbf{u}_s))$:
   $$\mathbb{E}\!\left[P_\tau \mid \mathcal{D}_N\right] = \mathbb{E}_{\mathbf{U}}\!\left[\Phi\!\left(\frac{\mu_N(\mathbf{U}) - \tau}{\sigma_N(\mathbf{U})}\right)\right] \approx \frac{1}{S}\sum_{s=1}^S \Phi\!\left(\frac{\mu_N(\mathbf{u}_s) - \tau}{\sigma_N(\mathbf{u}_s)}\right),$$
   and its epistemic uncertainty band is obtained by computing $\hat{P}_\tau^{(k)} = \frac{1}{S}\sum_{s=1}^S \mathbb{I}[\tilde{f}^{(k)}(\mathbf{u}_s) > \tau]$ across $K$ joint GP posterior sample paths $\tilde{f}^{(k)}$ and reporting the sample quantiles / standard deviation across $k = 1, \dots, K$.

---

### `23.2.3` Active Experimental Design: Uncertainty Sampling (`US`) vs. Integrated Variance Reduction (`IVR`)

Unlike BO (which targets $\min f$), **Active Experimental Design** (active emulation) chooses the next query $\mathbf{x}_{N+1} \in \mathcal{X}$ to make the GP surrogate globally accurate across the *entire* input space $\mathcal{X}$.

1. **Uncertainty Sampling (`US` / `ModelVariance`):**
   $$\alpha_{\mathrm{US}}(\mathbf{x}) = \sigma_N^2(\mathbf{x}) = k_N(\mathbf{x}, \mathbf{x}).$$
   Fast ($\mathcal{O}(1)$ posterior variance evaluation per candidate) and trivially differentiable, but **myopic**: it ignores how much observing $\mathbf{x}$ shrinks variance at *neighboring* points $\mathbf{x}'$. On stationary kernels over bounded boxes, US frequently places evaluations right on the **domain boundaries/corners**, wasting half of each kernel's spatial reach outside $\mathcal{X}$.

2. **Integrated Variance Reduction (`IVR`, Sacks et al., 1989):**
   Choose $\mathbf{x}$ to maximize the total reduction in posterior latent variance integrated over $\mathcal{X}$ (with respect to an input weight measure $p(\mathbf{x}')$):
   $$\alpha_{\mathrm{IVR}}(\mathbf{x}) \triangleq \int_{\mathcal{X}} \left[\sigma_N^2(\mathbf{x}') - \sigma_{N+1}^2(\mathbf{x}'; \mathbf{x})\right] p(\mathbf{x}')\,d\mathbf{x}'.$$
   Substituting **Proposition 23.1** (rank-1 Schur complement) yields the exact, $y$-independent formula:
   $$\alpha_{\mathrm{IVR}}(\mathbf{x}) = \frac{1}{\sigma_N^2(\mathbf{x}) + \sigma_n^2}\int_{\mathcal{X}} k_N(\mathbf{x}', \mathbf{x})^2\,p(\mathbf{x}')\,d\mathbf{x}' \;\approx\; \frac{1}{S}\sum_{s=1}^S \frac{k_N(\mathbf{x}_s', \mathbf{x})^2}{\sigma_N^2(\mathbf{x}) + \sigma_n^2},$$
   where $\mathbf{x}_1', \dots, \mathbf{x}_S' \stackrel{\text{i.i.d.}}{\sim} p(\mathbf{x}')$ (for uniform measure on $\mathcal{X}$, multiply by $\mathrm{Vol}(\mathcal{X})$ if comparing absolute integrated variance, which does not change $\arg\max$).

   *(Fixes `05-02` Cell 237 — three errors in one block: (i) mislabeled as $a_{\mathrm{LCB}}$ instead of $\alpha_{\mathrm{IVR}}$; (ii) wrote prior kernel $k(\mathbf{x}_i, \mathbf{x})$ instead of **posterior** covariance $k_N(\mathbf{x}_i, \mathbf{x})$; (iii) omitted the observation noise variance $+\sigma_n^2$ in the denominator.)*

**Why IVR beats US geometrically:** For a point strictly inside $\mathcal{X}$, the posterior correlation lobe $k_N(\mathbf{x}', \mathbf{x})^2$ lies wholly *inside* the domain, maximizing spatial leverage across neighbors. On Forrester with $\mathbf{X}_0 = [0.2, 0.6, 0.9]$, US peaks at the left boundary $x = 0.00$, whereas IVR peaks in the **interior gap** at $x = 0.40$ (verified in Worked Example 23.2).

---

### `23.2.4` Pool-Based Bayesian Active Learning & `BALD` (Houlsby et al., 2011; Gal et al., 2017)

*(Grounded in visually verified `comp0171/week-9-active-learning.pdf` [8/8 pp, `E-P1-16`], where all handwritten equations were manually inspected.)*

In **pool-based active learning** for $K$-class classification ($y \in \{1, \dots, K\}$), we hold a small labelled training set $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ and a large unlabelled pool $\mathcal{U} = \{\mathbf{x}_j^*\}_{j=1}^M$ ($M \gg N$). Given a Bayesian model with parameter posterior $p(\boldsymbol{\theta} \mid \mathcal{D})$, the posterior predictive distribution at candidate $\mathbf{x}_* \in \mathcal{U}$ is
$$p(y \mid \mathbf{x}_*, \mathcal{D}) = \int p(y \mid \mathbf{x}_*, \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}.$$

**Two classical (non-disentangled) acquisition functions:**
- **Variation Ratios** (least confidence): $\alpha_{\mathrm{VR}}(\mathbf{x}_*) = 1 - \max_{k \in \{1,\dots,K\}} p(y = k \mid \mathbf{x}_*, \mathcal{D})$.
- **Max Predictive Entropy** (**nats**): $\alpha_{\mathrm{Ent}}(\mathbf{x}_*) = H[y \mid \mathbf{x}_*, \mathcal{D}] = -\sum_{k=1}^K p(y = k \mid \mathbf{x}_*, \mathcal{D})\ln p(y = k \mid \mathbf{x}_*, \mathcal{D})$.

**The Aleatoric Trap:** A point in an inherently ambiguous/noisy overlap region between two classes (where *every* plausible model $\boldsymbol{\theta} \sim p(\boldsymbol{\theta} \mid \mathcal{D})$ agrees that $p(y = 1 \mid \mathbf{x}_*, \boldsymbol{\theta}) = 0.5$) achieves maximal predictive entropy $\ln 2\text{ nats}$, even though labelling it provides **zero information about $\boldsymbol{\theta}$**.

**Bayesian Active Learning by Disagreement (`BALD`):** To isolate **epistemic** information gain about the model parameters $\boldsymbol{\theta}$, choose $\mathbf{x}_* \in \mathcal{U}$ that maximizes the **mutual information** $I(y; \boldsymbol{\theta} \mid \mathbf{x}_*, \mathcal{D})$ (**nats**):
$$\begin{aligned}
\alpha_{\mathrm{BALD}}(\mathbf{x}_*) &= I(y; \boldsymbol{\theta} \mid \mathbf{x}_*, \mathcal{D}) = \mathbb{E}_{p(y, \boldsymbol{\theta} \mid \mathbf{x}_*, \mathcal{D})}\!\left[\ln\frac{p(\boldsymbol{\theta} \mid y, \mathbf{x}_*, \mathcal{D})}{p(\boldsymbol{\theta} \mid \mathcal{D})}\right] \\
&= H[\boldsymbol{\theta} \mid \mathcal{D}] - \mathbb{E}_{p(y \mid \mathbf{x}_*, \mathcal{D})}\!\left[H[\boldsymbol{\theta} \mid y, \mathbf{x}_*, \mathcal{D}]\right] && \text{(parameter-space view — intractable in } \mathbb{R}^P\text{)} \\
&= \underbrace{H[y \mid \mathbf{x}_*, \mathcal{D}]}_{\text{total predictive entropy}} - \underbrace{\mathbb{E}_{p(\boldsymbol{\theta} \mid \mathcal{D})}\!\left[H[y \mid \mathbf{x}_*, \boldsymbol{\theta}]\right]}_{\text{expected aleatoric entropy}} && \text{(label-space view — } K\text{-sum, tractable!)}.
\end{aligned}$$
By symmetry of mutual information $I(y; \boldsymbol{\theta}) = H[\boldsymbol{\theta}] - H[\boldsymbol{\theta} \mid y] = H[y] - H[y \mid \boldsymbol{\theta}]$, the intractable high-dimensional parameter entropy vanishes!

**Properties & Practical Estimator:**
1. **Non-negativity & Jensen–Shannon equivalence:** Because Shannon entropy $H[\mathbf{p}]$ is strictly concave, Jensen's inequality guarantees $\alpha_{\mathrm{BALD}}(\mathbf{x}_*) = H\!\big[\mathbb{E}_{\boldsymbol{\theta}}[p(y\mid\mathbf{x}_*,\boldsymbol{\theta})]\big] - \mathbb{E}_{\boldsymbol{\theta}}\!\big[H[p(y\mid\mathbf{x}_*,\boldsymbol{\theta})]\big] \ge 0$, with equality iff all posterior models output the exact same distribution $p(y\mid\mathbf{x}_*,\boldsymbol{\theta})$. This is precisely the **Jensen–Shannon divergence** across posterior predictive vectors.
2. **MC-Dropout / Deep Ensemble Estimator ($T$ stochastic forward passes $\boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_T \sim q(\boldsymbol{\theta})$):**
   $$\hat{p}_k = \frac{1}{T}\sum_{t=1}^T p(y = k \mid \mathbf{x}_*, \boldsymbol{\theta}_t), \qquad \hat{\alpha}_{\mathrm{BALD}}(\mathbf{x}_*) = -\sum_{k=1}^K \hat{p}_k \ln \hat{p}_k + \frac{1}{T}\sum_{t=1}^T\sum_{k=1}^K p(y = k \mid \mathbf{x}_*, \boldsymbol{\theta}_t)\ln p(y = k \mid \mathbf{x}_*, \boldsymbol{\theta}_t).$$
3. **Empirical benchmark (`comp0171` p. 8, Gal et al., 2017):** On MNIST with up to 1,000 acquired images (validation size 100, averaged over 3 repetitions), epistemic/uncertainty acquisitions (**BALD**, **Variation Ratios**, **Max Entropy**) all reach $\approx 97\text{–}98\%$ test accuracy vs. $\approx 95\%$ for **Random** and **Mean STD** acquisitions.

---

### Worked Numerical Example `23.2` *(Branin UQ, Forrester US vs. IVR, and BALD)*

1. **2D Branin Uncertainty Propagation ($[-5, 10] \times [0, 15]$):**
   - Exact analytic-in-$x_2$ / Simpson-in-$x_1$ mean: $\mathbb{E}[f(\mathbf{U})] = \mathbf{54.307198}$ (matches `05-02`'s cited $54.31$).
   - Fine $400 \times 400$ grid exceedance probability: $P(f(\mathbf{U}) > 200) = \mathbf{0.012250}$.
   - Naive $5 \times 5$ grid Riemann estimate (`05-02` Cell 115): mean $= 73.512874$ (+35.4% upward bias from placing 16 of 25 points on the high-valued boundary!), $P(> 200) = 0.080000$ ($6.5\times$ overestimate!).
   - **MC vs. LHS variance reduction (200 trials, $N = 25$ samples):** Uniform MC std $= \mathbf{10.6238}$ (mean $53.67$) vs. **LHS std $= \mathbf{7.6730}$** (mean $54.56$) — a **27.8% reduction in standard error** (47.8% variance reduction) at zero extra function evaluations.

2. **Forrester Active ED (`US` vs. `IVR`):** Following `05-02` Cells 224 & 229 ($\mathbf{X}_0 = [0.2, 0.6, 0.9]$, SE kernel $\sigma_f^2 = 20.0, \ell = 0.08, \sigma_n^2 = 10^{-6}$):

| $x$ | $\alpha_{\mathrm{US}}(x)$ | $\alpha_{\mathrm{US}}$ (norm) | $\alpha_{\mathrm{IVR}}(x)$ | $\alpha_{\mathrm{IVR}}$ (norm) |
|---:|---:|---:|---:|---:|
| $0.00$ | $\mathbf{19.9614}$ | $\mathbf{1.000}$ | $1.3759$ | $0.500$ |
| $0.05$ | $19.4054$ | $0.972$ | $2.0471$ | $0.744$ |
| $0.35$ | $19.4043$ | $0.972$ | $2.5877$ | $0.940$ |
| $0.40$ | $19.9228$ | $0.998$ | $\mathbf{2.7531}$ | $\mathbf{1.000}$ |
| $0.45$ | $19.4043$ | $0.972$ | $2.5877$ | $0.940$ |
| $0.75$ | $18.8119$ | $0.942$ | $2.3336$ | $0.848$ |

   US peaks at the boundary **$x = 0.00$** (where its kernel lobe spills half its mass outside $[0, 1]$, yielding only 50% of maximum IVR!), whereas **IVR peaks in the interior at $x = 0.40$** (twice the integrated variance reduction of $x = 0.00$).

3. **BALD vs. Max Predictive Entropy ($T = 4$ posterior draws, units: nats):**
   - **Candidate A (pure aleatoric):** $p(y = 1 \mid \mathbf{x}_A, \boldsymbol{\theta}_t) = [0.50, 0.50, 0.50, 0.50] \implies \bar{p} = 0.50$, $H_{\mathrm{pred}} = \ln 2 = 0.693147\text{ nats}$, $\mathbb{E}[H] = 0.693147\text{ nats}$, **$\alpha_{\mathrm{BALD}} = 0.000000\text{ nats}$**, $\alpha_{\mathrm{VR}} = 0.50$.
   - **Candidate B (high epistemic disagreement):** $p(y = 1 \mid \mathbf{x}_B, \boldsymbol{\theta}_t) = [0.95, 0.95, 0.05, 0.05] \implies \bar{p} = 0.50$, $H_{\mathrm{pred}} = 0.693147\text{ nats}$, $\mathbb{E}[H] = 0.198515\text{ nats}$, **$\alpha_{\mathrm{BALD}} = 0.494632\text{ nats}$**, $\alpha_{\mathrm{VR}} = 0.50$.
   - **Candidate C (3-class disagreement):** $[[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] \implies \bar{\mathbf{p}} = [\frac{1}{3}, \frac{1}{3}, \frac{1}{3}]$, $H_{\mathrm{pred}} = \ln 3 = 1.098612\text{ nats}$, $\mathbb{E}[H] = 0.639032\text{ nats}$, **$\alpha_{\mathrm{BALD}} = 0.459580\text{ nats}$**, $\alpha_{\mathrm{VR}} = 0.6667$.
   Both Max Entropy and Variation Ratios tie Candidates A and B, whereas BALD strictly picks B!

---

## `23.3` Probabilistic Numerics: Aleatoric/Epistemic/Computational Uncertainty & Bayesian Quadrature (Bayes–Hermite)

### `23.3.1` Three Types of Uncertainty & Probabilistic Numerics Formalism

*(Extracted from the hidden HTML comment in `mlphysical/_lectures/05-01-probabilistic-numerics.html` L37–414 [`E-P2-12`] and `slides/l48-mlpw-{07,09}.pdf`.)*

When building scientific ML pipelines ($\text{data} + \text{model} \xrightarrow{\text{compute}} \text{prediction}$), uncertainty separates into three distinct sources:

| Type | Origin | Reducible? | Canonical Remedy |
|---|---|---|---|
| **Aleatoric** (stochastic) | Intrinsic randomness or irreducible measurement noise | No (for fixed sensor) | Model noise distribution explicitly ($\sigma_n^2$) |
| **Epistemic** (structural) | Finite data / ignorance about true latent function or parameters | Yes (gather more data) | Bayesian posteriors, GPs, active learning |
| **Computational** | Finite compute: truncation error, quadrature discretization, ODE step size, floating-point round-off | Yes (spend more compute) | **Probabilistic Numerics** |

As John von Neumann (1947) observed: *"[round-off errors] are strictly very complicated but uniquely defined number theoretical functions [of the inputs], yet our ignorance of their true nature is such that we best treat them as random variables."* This perspective traces back to **Suldin (1924–1996)** (error-minimizing numerical estimators) and **Larkin (1936–1982)** (prior knowledge in numerical algorithms), paralleling the statistical reinterpretations of least squares (Legendre 1805 → Gauss 1809) and factor analysis (Spearman 1904 → Hotelling 1933/1936).

**Formalization (Cockayne et al., 2017; Hennig et al., 2015):** A **Probabilistic Numerical Method (PNM)** treats deterministic numerical computation as Bayesian inference over a latent mathematical object $f$ (e.g., an integrand, ODE solution, or linear-system solution):
1. **Quantity of Interest (QoI) operator** $\mathcal{Q} : f \mapsto Q$ (e.g., $F = \int f\,d\nu$).
2. **Information operator** $S : f \mapsto \mathbf{y}$ producing finite evaluations (e.g., $\mathbf{y} = (f(\mathbf{x}_1), \dots, f(\mathbf{x}_N))^\top$, or matrix–vector products $\mathbf{A}\mathbf{s}_i$).
3. **Prior belief** $p(f)$ encoding regularity (smoothness, periodicity, positivity).
4. **Posterior belief** $A \circ S(p(f)) = p(Q \mid \mathbf{y}) \approx \mathcal{Q}_\# p(f \mid \mathbf{y})$, returning both a point estimate and a **calibrated uncertainty distribution** over $Q$ that propagates into downstream decisions.

The four canonical pillars of Probabilistic Numerics are: **(1) Linear Algebra** (infer $\mathbf{x}$ with $\mathbf{A}\mathbf{x} = \mathbf{b}$ from $\mathbf{A}\mathbf{s}_i$), **(2) Optimization** (BO from $f(\mathbf{x}_i)$ or probabilistic line search from $\nabla f(\mathbf{x}_i)$), **(3) Differential Equations / Analysis** (infer $x(t)$ satisfying $\dot{x} = f(x, t)$), and **(4) Quadrature** (infer $\int_a^b f(x)\,dx$ from $f(x_i)$).

---

### `23.3.2` Bayesian Quadrature & Bayes–Hermite Quadrature (O'Hagan, 1991)

Consider computing the deterministic integral $F \triangleq \int_{\mathcal{X}} f(\mathbf{x})\,d\nu(\mathbf{x})$ from $N$ evaluations $\mathbf{y} = f(\mathbf{X}) + \boldsymbol{\varepsilon}$ ($\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2\mathbf{I}_N)$; set $\sigma_n^2 = 0$ for noiseless deterministic code). Formally:
$$p(F, \mathbf{y}) = \int p(F \mid f)\,p(\mathbf{y} \mid f)\,p(f)\,df = \int \delta\!\left(F - \int_{\mathcal{X}} f(\mathbf{x})\,d\nu(\mathbf{x})\right)\left[\prod_{i=1}^N \mathcal{N}(y_i \mid f(\mathbf{x}_i), \sigma_n^2)\right] p(f)\,df.$$
Assuming a GP prior $f \sim \mathcal{GP}(0, k)$, **§23.0.4** implies $(\mathbf{y}, F)$ is jointly Gaussian:
$$\begin{bmatrix} \mathbf{y} \\ F \end{bmatrix} \sim \mathcal{N}\!\left(\begin{bmatrix} \mathbf{0} \\ 0 \end{bmatrix},\; \begin{bmatrix} \mathbf{K}_y & \mathbf{z} \\ \mathbf{z}^\top & k_{FF} \end{bmatrix}\right), \qquad z_i = \int_{\mathcal{X}} k(\mathbf{x}_i, \mathbf{x})\,d\nu(\mathbf{x}), \qquad k_{FF} = \iint_{\mathcal{X}\times\mathcal{X}} k(\mathbf{x}, \mathbf{x}')\,d\nu(\mathbf{x})\,d\nu(\mathbf{x}').$$
Conditioning via the Gaussian Schur complement gives the exact **Bayesian Quadrature (BQ) posterior** $p(F \mid \mathbf{y}) = \mathcal{N}(\mu_F, \sigma_F^2)$:
$$\mu_F = \mathbf{z}^\top \mathbf{K}_y^{-1} \mathbf{y} = \mathbf{w}^\top \mathbf{y}, \qquad \sigma_F^2 = k_{FF} - \mathbf{z}^\top \mathbf{K}_y^{-1} \mathbf{z}, \qquad \text{weights } \mathbf{w} = \mathbf{K}_y^{-1}\mathbf{z}.$$
*(Note: for a non-zero prior mean $m(\mathbf{x})$, add $\mu_{F,0} = \int m\,d\nu$ to $\mu_F$ and replace $\mathbf{y}$ by $\mathbf{y} - m(\mathbf{X})$. Because $k_{FF} - \mathbf{z}^\top\mathbf{K}_y^{-1}\mathbf{z}$ is independent of $\mathbf{y}$, BQ weights $\mathbf{w}$ are linear in $\mathbf{y}$, just like classical quadrature rules — except they adapt automatically to node geometry and prior smoothness!)*

**Closed-Form Kernel Mean Embeddings for the SE Kernel:**
1. **1D Lebesgue measure on $[a, b]$ ($d\nu(x) = dx$):** For $k_{\mathrm{SE}}(x, x') = \sigma_f^2 \exp\!\big(-\frac{(x - x')^2}{2\ell^2}\big)$:
   $$z(x_i) = \int_a^b k_{\mathrm{SE}}(x_i, x)\,dx = \sigma_f^2 \sqrt{\frac{\pi}{2}}\,\ell \left[\operatorname{erf}\!\left(\frac{b - x_i}{\sqrt{2}\,\ell}\right) - \operatorname{erf}\!\left(\frac{a - x_i}{\sqrt{2}\,\ell}\right)\right],$$
   $$k_{FF} = \int_a^b z(x')\,dx' = \sigma_f^2\!\left[\sqrt{2\pi}\,\ell\,(b - a)\,\operatorname{erf}\!\left(\frac{b - a}{\sqrt{2}\,\ell}\right) + 2\ell^2\!\left(e^{-\frac{(b-a)^2}{2\ell^2}} - 1\right)\right].$$
2. **$D$-dimensional Gaussian measure (`Bayes–Hermite Quadrature`, O'Hagan 1991):** For $d\nu(\mathbf{x}) = \mathcal{N}(\mathbf{x} \mid \mathbf{m}, \mathbf{V})\,d\mathbf{x}$ and SE-ARD kernel $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2\exp\!\big(-\frac{1}{2}(\mathbf{x} - \mathbf{x}')^\top\mathbf{L}^{-1}(\mathbf{x} - \mathbf{x}')\big)$ with $\mathbf{L} = \operatorname{diag}(\ell_1^2, \dots, \ell_D^2)$, completing the square via the Gaussian product identity gives:
   $$z(\mathbf{x}_i) = \sigma_f^2\,|\mathbf{L}^{-1}\mathbf{V} + \mathbf{I}_D|^{-1/2} \exp\!\left(-\frac{1}{2}(\mathbf{x}_i - \mathbf{m})^\top(\mathbf{L} + \mathbf{V})^{-1}(\mathbf{x}_i - \mathbf{m})\right), \qquad k_{FF} = \sigma_f^2\,|2\mathbf{L}^{-1}\mathbf{V} + \mathbf{I}_D|^{-1/2}.$$
   In 1D with $\mathbf{V} = v, \mathbf{L} = \ell^2$: $z(x_i) = \sigma_f^2 \frac{\ell}{\sqrt{\ell^2 + v}}\exp\!\big(-\frac{(x_i - m)^2}{2(\ell^2 + v)}\big)$ and $k_{FF} = \sigma_f^2 \frac{\ell}{\sqrt{\ell^2 + 2v}}$.

**Theorem 23.1 (Composite Trapezoidal Rule as Exact GP Bayesian Quadrature).** Let $a = x_1 < x_2 < \dots < x_N = b$ be any sorted grid on $[a, b]$, and place the shifted Brownian-motion kernel $k(x, x') = c + \min(x - a, x' - a)$ ($c > 0$) with $\sigma_n^2 = 0$ on $f$. Then the BQ posterior mean and variance are **identically**:
$$\mu_F = \sum_{i=1}^{N-1} \frac{x_{i+1} - x_i}{2}\!\left(f(x_i) + f(x_{i+1})\right) \quad (\text{Composite Trapezoidal Rule}), \qquad \sigma_F^2 = \sum_{i=1}^{N-1} \frac{(x_{i+1} - x_i)^3}{12}.$$

*Proof.* First, the GP posterior mean $\mu_N(x) = \mathbf{k}(x)^\top \mathbf{K}^{-1}\mathbf{y}$ lies in the span of the basis functions $\{k(\cdot, x_i)\}_{i=1}^N$. Each function $x \mapsto c + \min(x - a, x_i - a)$ is **continuous and piecewise linear** with slope $1$ on $[a, x_i]$ and slope $0$ on $[x_i, b]$ — hence $\mu_N(x)$ is continuous, piecewise linear on every subinterval $[x_i, x_{i+1}]$, and satisfies the exact interpolation condition $\mu_N(x_i) = f(x_i)$. The unique piecewise-linear interpolant connects $(x_i, f(x_i))$ to $(x_{i+1}, f(x_{i+1}))$ by a straight segment on each interval $[x_i, x_{i+1}]$. By linearity of integration,
$$\mu_F = \mathbb{E}[F \mid \mathbf{y}] = \int_a^b \mu_N(x)\,dx = \sum_{i=1}^{N-1} \int_{x_i}^{x_{i+1}} \mu_N(x)\,dx = \sum_{i=1}^{N-1} \frac{x_{i+1} - x_i}{2}\!\left(f(x_i) + f(x_{i+1})\right).$$
For the variance, conditional on $\mathbf{y}$ the residuals $r_i(x) = f(x) - \mu_N(x)$ on disjoint subintervals $[x_i, x_{i+1}]$ are **independent standard Brownian bridges** of length $h_i = x_{i+1} - x_i$, whose integral variance is $\mathrm{Var}\!\left[\int_0^{h_i} B_0(t)\,dt\right] = \int_0^{h_i}\!\int_0^{h_i} \big(\min(s, t) - \frac{st}{h_i}\big)\,ds\,dt = \frac{h_i^3}{3} - \frac{h_i^3}{4} = \frac{h_i^3}{12}$. Summing over $i = 1, \dots, N-1$ gives $\sigma_F^2 = \sum_{i=1}^{N-1} h_i^3/12$. $\square$

*Takeaway:* Classical quadrature rules are secretly Bayesian Quadrature under implicit GP priors! Making the prior explicit reveals why the Trapezoidal Rule assumes only continuous Brownian roughness — switching to a smooth SE/Matérn prior yields dramatically faster convergence on smooth integrands, *provided* hyperparameters are well calibrated.

---

### `23.3.3` Active Bayesian Quadrature (Information Operators / Design Rules)

In `05-01-probabilistic-numerics.html` and `l48-mlpw-07.pdf`, two design rules select the next integrand evaluation node $x_{N+1}$:
1. **Integrand Variance (US):** $\alpha_{\mathrm{US}}(x) = \sigma_N^2(x)$ (ignores the integration measure $d\nu(x)$, wasting evaluations in low-weight tails of $\mathcal{N}(x \mid m, v)$).
2. **Integral Variance Reduction (`BQ-IVR`):** Apply the Schur complement directly to the bivariate Gaussian $(F, y(x))$ given $\mathcal{D}_N$:
   $$\mathrm{Cov}(F, f(x) \mid \mathcal{D}_N) = z(x) - \mathbf{k}(x)^\top \mathbf{K}_y^{-1}\mathbf{z} = z(x) - \mathbf{k}(x)^\top \mathbf{w},$$
   $$\alpha_{\mathrm{BQ\text{-}IVR}}(x) \triangleq \sigma_{F,N}^2 - \sigma_{F,N+1}^2(x) = \frac{\big(z(x) - \mathbf{k}(x)^\top\mathbf{w}\big)^2}{\sigma_N^2(x) + \sigma_n^2}.$$
   *(Clarifies `05-01`'s shorthand $k_F(X, X) - k_F(X, x)$.)* Because $\alpha_{\mathrm{BQ\text{-}IVR}}$ is independent of $y(x)$, the entire sequence of optimal quadrature nodes can be precomputed offline whenever kernel hyperparameters are fixed.

---

### `23.3.4` Worked Numerical Example `23.3` *(Benchmark Integral & Brownian-GP Equivalence)*

Evaluate the benchmark integral from `05-01-probabilistic-numerics.html` L345:
$$F \triangleq \int_{-3}^{3} \exp\!\left(-\sin^2(3x) - x^2\right) dx.$$
- **A priori bounds:** Since $f(x) > 0$ and $\sin^2(3x) \ge 0 \implies f(x) \le e^{-x^2}$, we know $0 < F < \int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi} \approx 1.772454$ (tightened on $[-3, 3]$ to $\sqrt{\pi}\operatorname{erf}(3) \approx 1.772415$).
- **Ground truth (Simpson $M = 10{,}000$ vs. $20{,}000$):** $F = \mathbf{1.143328777718}$ ($|F_{10k} - F_{20k}| = 7.99 \times 10^{-15}$).
- **Closed-form embedding check ($\sigma_f^2 = 0.5, \ell = 0.4$):**
  - Lebesgue $[-3, 3]$: $z(0.5) = 0.5013256548$, $k_{FF} = 2.8479539296$ (match 2D Simpson $< 10^{-10}$).
  - Bayes–Hermite $\mathcal{N}(0.5, 1.2)$: $z(0.2) = 0.1659168537$, $k_{FF} = 0.1250000000$ (match 2D Simpson $< 10^{-10}$).

| Method & Grid ($\sigma_f^2 = 0.5, \sigma_n^2 = 10^{-10}$) | $N$ | Estimate $\mu_F$ | Post. std $\sigma_F$ | Abs. Error $|F - \mu_F|$ | $z$-score $|F - \mu_F|/\sigma_F$ |
|---|---:|---:|---:|---:|---:|
| Composite Trapezoid (uniform) | $9$ | $1.285166$ | — | $0.141837$ | — |
| SE-BQ ($\ell = 0.25$, uniform) | $9$ | $1.050496$ | $0.613026$ | $0.092833$ | $0.15$ |
| SE-BQ ($\ell = 0.40$, uniform) | $9$ | $1.276056$ | $0.210077$ | $0.132727$ | $0.63$ |
| Composite Trapezoid (uniform) | $15$ | $1.155367$ | — | $0.012039$ | — |
| SE-BQ ($\ell = 0.25$, uniform) | $15$ | $1.152518$ | $0.099761$ | $0.009190$ | $0.09$ |
| **SE-BQ ($\ell = 0.25$, active BQ-IVR from $N=5$)** | **$15$** | **$1.145058$** | **$0.317746$** | **$0.001730$** | **$0.01$** |
| SE-BQ ($\ell = 0.40$, uniform) | $15$ | $1.157683$ | $0.024784$ | $0.014354$ | $0.58$ |
| Composite Trapezoid (uniform) | $25$ | $1.143582$ | — | $0.000253$ | — |
| **SE-BQ ($\ell = 0.25$, uniform)** | **$25$** | **$1.143453$** | **$0.011820$** | **$0.000124$** | **$0.01$** |
| SE-BQ ($\ell = 0.40$, uniform — **over-smooth!**) | $25$ | $1.136553$ | $0.001602$ | $0.006775$ | **$4.23$** |

- **Miscalibration lesson:** The integrand oscillates via $\sin^2(3x)$ (period $\pi/3 \approx 1.047$). With well-matched $\ell = 0.25$, SE-BQ beats the Trapezoidal Rule at every budget (by **7×** under active BQ-IVR at $N = 15$) with well-calibrated uncertainties ($z \le 0.15$). With over-smooth $\ell = 0.40$, SE-BQ becomes **overconfident** at $N = 25$ ($z = 4.23$), proving that computational uncertainty is calibrated *only* relative to an appropriate prior!
- **Theorem 23.1 numerical verification:** On the non-uniform grid $X = [0.0, 0.2, 0.7, 1.0]$ for $f(x) = e^{-x^2}$ with $k(x, x') = 1 + \min(x, x')$: BQ weights $\mathbf{w} = [0.10, 0.35, 0.40, 0.15]$ match the Trapezoidal weights identically, $\mu_F = 0.736508777553$ matches Trapezoid to $2.22 \times 10^{-16}$, and $\sigma_F^2 = 0.013333333333 = (0.2^3 + 0.5^3 + 0.3^3)/12$.

---

## Companion Lab `L29`: Modernized `BoTorch`/`GPyTorch` BayesOpt, Active ED & Bayesian Quadrature

> **Modernized Stack (`E-P1-01`):** `torch`, `gpytorch`, `botorch`, `numpy`, `scipy` (`scipy.stats.qmc`, `scipy.stats.norm`), `matplotlib`. All deprecated upstream libraries (`GPy`, `GPyOpt`, `emukit`, `pyDOE`) have been completely removed.
> **Runtime Status:** Third-party library execution in `L29_solutions.py` is tagged **`[RUNTIME UNVERIFIED — offline VM]`** (syntax verified via `ast.parse` and `py_compile`). All numerical benchmarks in Part C were verified in pure Python 3.12 stdlib.

### Part A — Step-by-Step Guided Milestones

#### Milestone 1: Exact Closed-Form EI, TS & Fixed 2D Rosenbrock
- **Goal:** Implement `expected_improvement_min(f_best, mu, var_f, xi=0.0)`, `thompson_sample_grid(mu, cov, rng)`, and row-wise `rosenbrock_2d(X)`.
- **Expected shapes:** Inputs `mu: (M,)`, `var_f: (M,)`, `cov: (M, M)` $\to$ `alpha: (M,)`; `X: (N, 2)` $\to$ `rosenbrock_2d(X): (N,)`.
- **Hints & Fixes (`E-P0-19`, `E-P0-20`, `E-P0-28`):** Always pass `sigma = np.sqrt(var_f)` (not `var_f`) as the scale parameter to `norm.cdf`/`norm.pdf`; guard `var_f <= 0` so observed points return `0.0` instead of `NaN`; evaluate Rosenbrock directly on `X[:, 0], X[:, 1]` without `np.meshgrid`.

#### Milestone 2: Regret Sweeps & `BoTorch` Compound-Kernel BO
- **Goal:** (a) Run multi-seed simple-regret sweeps on Forrester and Ek's 1D function varying initial size $n_0 \in \{1..6\}$, noise level $\sigma_n$, and lengthscale $\ell$ (recovering the dropped lengthscale-sweep experiment from `_notebooks/bayesopt-notebook.ipynb`). (b) Build a modernized `BoTorch` `SingleTaskGP` + `ExpectedImprovement` + `optimize_acqf` loop (remember `BoTorch` **maximizes**, so pass `-y` and negate back when reporting!). (c) Add a `GPyTorch` **5-term compound kernel** (`RBF + Periodic(10) + Periodic(0.5) + Linear + White`) for Ek's planetary temperature function (`noise_var = 0.01`, NOT `0.1`, `E-P0-19`).
- **Expected shapes:** `BoTorch` `train_X: (N, D)` (`float64`), `train_Y: (N, 1)` (`float64`), `bounds: (2, D)`.

#### Milestone 3: `scipy.stats.qmc.LatinHypercube` & Branin GP Emulator UQ
- **Goal:** Sample $N = 25$ space-filling points in $[-5, 10] \times [0, 15]$ via `qmc.LatinHypercube(d=2, seed=...)` and `qmc.scale`. Fit an SE-ARD + Constant mean `ExactGP` (fixed tiny noise `1e-5`). Estimate $\mathbb{E}[f(\mathbf{U})]$ and $P(f(\mathbf{U}) > 200)$ on $S = 10^5$ MC points, **plus epistemic error bars** from $K$ posterior function draws (on a manageable sub-grid of $S_{\mathrm{cov}} = 500$ points for exact Cholesky covariance draws).
- **Check:** Verify each LHS coordinate has **exactly one sample per stratum** `[j/N, (j+1)/N)` and that `mean(f(U))` is near `54.31` while `P(>200)` is near `0.01225`.

#### Milestone 4: Active Experimental Design (`US` vs. `IVR`) on Forrester
- **Goal:** Starting from `X_init = [0.2, 0.6, 0.9]` with SE kernel ($\sigma_f^2 = 20.0, \ell = 0.08, \sigma_n^2 = 10^{-6}$), implement both `uncertainty_sampling(var_x)` and `integrated_variance_reduction(k_post_mat, var_x, noise_var)` using the **posterior** covariance $k_N(\mathbf{x}_s', \mathbf{x})$ (`05-02` Cell 237 fix).
- **Expected shapes:** `k_post_mat: (S_quad, M_cand)`, `var_x: (M_cand,)` $\to$ `ivr: (M_cand,)`. Verify US peaks at `x = 0.0` and IVR peaks near `x = 0.40`.

#### Milestone 5: 1D Bayesian Quadrature & Active `BQ-IVR`
- **Goal:** Implement closed-form 1D Lebesgue SE embeddings `se_z_lebesgue` and `se_kff_lebesgue`, compute `p(F | y) = N(mu_F, var_F)` via Cholesky triangular solves on $F = \int_{-3}^{3} e^{-\sin^2(3x)-x^2}\,dx$, run active `BQ-IVR` from $N = 5 \to 15$, and verify exact Theorem 23.1 equivalence to the composite Trapezoidal Rule on a non-uniform grid with $k(x, x') = 1 + \min(x, x')$.
- **Separate check:** Confirm analytical `expected_improvement_min` agrees with $10^5$-sample MC $\mathbb{E}[\max(0, f_{\mathrm{best}} - f)]$ within $3\sigma_{\mathrm{MC}}$.

---

### Part B — Reference Solutions & Verification Suite (`L29_solutions.py`)

> **Tag:** `[RUNTIME UNVERIFIED — offline VM]` (syntax checked with `ast.parse` and `py_compile`).

```python
"""Companion Lab L29 Reference Solutions:
Modernized BoTorch / GPyTorch BayesOpt, Active ED & Bayesian Quadrature.
Replaces deprecated GPy, GPyOpt, emukit, and pyDOE (E-P1-01).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf
from scipy.stats import norm, qmc

import torch
import gpytorch
from botorch.acquisition import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood


# ---------------------------------------------------------------------------
# Benchmark Objectives (row-wise, E-P0-20 & E-P0-28 fixed)
# ---------------------------------------------------------------------------
def forrester_1d(x: np.ndarray) -> np.ndarray:
    """Classic Forrester (2008) on [0, 1]; min at x* = 0.757249, f* = -6.020740."""
    return (6.0 * x - 2.0) ** 2 * np.sin(12.0 * x - 4.0)


def ek_test_1d(x: np.ndarray) -> np.ndarray:
    """Ek (2024) 1D function on [-1, 2]; min at x* = -0.359394, f* = -0.500360."""
    return np.sin(3.0 * x) + x ** 2 - 0.7 * x


def rastrigin_1d(x: np.ndarray) -> np.ndarray:
    """Corrected 1D Rastrigin on [-5.12, 5.12] (fixes comp0168 E-P0-28)."""
    return 10.0 + x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)


def rosenbrock_2d(X: np.ndarray) -> np.ndarray:
    """Row-wise 2D Rosenbrock: shape (N, 2) -> (N,). Fixes meshgrid bug (E-P0-20)."""
    X = np.atleast_2d(X)
    assert X.shape[1] == 2, f"Expected shape (N, 2), got {X.shape}"
    return 100.0 * (X[:, 1] - X[:, 0] ** 2) ** 2 + (1.0 - X[:, 0]) ** 2


def branin_2d(X: np.ndarray) -> np.ndarray:
    """2D Branin-Hoo on [-5, 10] x [0, 15]; exact E[f(U)] = 54.307198."""
    X = np.atleast_2d(X)
    a, b = 1.0, 5.1 / (4.0 * np.pi ** 2)
    c, r = 5.0 / np.pi, 6.0
    s, t = 10.0, 1.0 / (8.0 * np.pi)
    x1, x2 = X[:, 0], X[:, 1]
    return a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1.0 - t) * np.cos(x1) + s


def temp_planet_1d(x: np.ndarray, alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.2) -> np.ndarray:
    """Ek planetary temperature model on [0, 10] (E-P0-19: noise std=0.1 => var=0.01)."""
    return alpha * np.sin(2.0 * np.pi * x / 10.0) + beta * np.sin(2.0 * np.pi * x / 0.5) + gamma * x


def bq_integrand_1d(x: np.ndarray) -> np.ndarray:
    """Probabilistic Numerics benchmark integrand on [-3, 3]; F = 1.143328777718."""
    return np.exp(-(np.sin(3.0 * x) ** 2) - x ** 2)


# ---------------------------------------------------------------------------
# Milestone 1: Exact EI (sigma==0 safe), PI, LCB & Grid Thompson Sampling
# ---------------------------------------------------------------------------
def expected_improvement_min(
    f_best: float, mu: np.ndarray, var_f: np.ndarray, xi: float = 0.0
) -> np.ndarray:
    """Closed-form EI for minimization; safe when var_f == 0 (E-P0-19/20/28 fixed)."""
    mu = np.asarray(mu, dtype=np.float64)
    var_f = np.asarray(var_f, dtype=np.float64)
    ei = np.zeros_like(mu, dtype=np.float64)
    pos = var_f > 0.0
    sigma = np.sqrt(var_f[pos])
    gamma = (f_best - mu[pos] - xi) / sigma
    ei[pos] = sigma * (gamma * norm.cdf(gamma) + norm.pdf(gamma))
    return ei


def probability_improvement_min(
    f_best: float, mu: np.ndarray, var_f: np.ndarray, xi: float = 0.0
) -> np.ndarray:
    """Closed-form PI for minimization."""
    mu = np.asarray(mu, dtype=np.float64)
    var_f = np.asarray(var_f, dtype=np.float64)
    pi = np.zeros_like(mu, dtype=np.float64)
    pos = var_f > 0.0
    sigma = np.sqrt(var_f[pos])
    pi[pos] = norm.cdf((f_best - mu[pos] - xi) / sigma)
    pi[~pos] = (mu[~pos] < f_best - xi).astype(np.float64)
    return pi


def lcb_acquisition_min(mu: np.ndarray, var_f: np.ndarray, kappa: float = 2.0) -> np.ndarray:
    """LCB acquisition to MAXIMIZE for minimization: kappa*sigma - mu."""
    return kappa * np.sqrt(np.maximum(0.0, var_f)) - mu


def thompson_sample_grid(
    mu: np.ndarray, cov: np.ndarray, rng: np.random.Generator, jitter: float = 1e-8
) -> int:
    """Draw one GP posterior sample path on a finite grid and return its argmin index."""
    M = mu.shape[0]
    L = np.linalg.cholesky(cov + jitter * np.eye(M))
    sample = mu + L @ rng.standard_normal(M)
    return int(np.argmin(sample))


# ---------------------------------------------------------------------------
# Milestone 2: Modernized BoTorch BO Loop & Compound-Kernel GPyTorch Model
# ---------------------------------------------------------------------------
def botorch_bo_loop(
    objective_fn,
    bounds_np: np.ndarray,
    n_init: int = 4,
    n_iter: int = 12,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Modernized BoTorch minimization loop (negates y since BoTorch maximizes)."""
    torch.manual_seed(seed)
    D = bounds_np.shape[1]
    bounds = torch.tensor(bounds_np, dtype=torch.float64)
    sampler = qmc.LatinHypercube(d=D, seed=seed)
    X_init = qmc.scale(sampler.random(n=n_init), bounds_np[0], bounds_np[1])
    train_X = torch.tensor(X_init, dtype=torch.float64)
    train_Y = torch.tensor(objective_fn(X_init), dtype=torch.float64).unsqueeze(-1)

    for _ in range(n_iter):
        # Negate targets because SingleTaskGP + LogExpectedImprovement maximize
        gp = SingleTaskGP(train_X, -train_Y)
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        acq = LogExpectedImprovement(model=gp, best_f=(-train_Y).max().item())
        candidate, _ = optimize_acqf(
            acq_function=acq,
            bounds=bounds,
            q=1,
            num_restarts=10,
            raw_samples=64,
        )
        new_y = torch.tensor(
            objective_fn(candidate.detach().cpu().numpy()), dtype=torch.float64
        ).unsqueeze(-1)
        train_X = torch.cat([train_X, candidate], dim=0)
        train_Y = torch.cat([train_Y, new_y], dim=0)
    return train_X, train_Y


class CompoundTempGP(gpytorch.models.ExactGP):
    """5-term compound kernel for Ek's planetary temperature problem (E-P0-19 fixed)."""

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        k_se = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        k_p10 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.PeriodicKernel())
        k_p05 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.PeriodicKernel())
        k_lin = gpytorch.kernels.LinearKernel()
        k_p10.base_kernel.period_length = 10.0
        k_p05.base_kernel.period_length = 0.5
        self.covar_module = k_se + k_p10 + k_p05 + k_lin  # White noise lives in likelihood

    def forward(self, x: torch.Tensor):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


# ---------------------------------------------------------------------------
# Milestone 3: LHS Design & Branin UQ Helper
# ---------------------------------------------------------------------------
def lhs_branin_sample(n: int = 25, seed: int = 0) -> np.ndarray:
    """Space-filling LHS in [-5, 10] x [0, 15] via scipy.stats.qmc (replaces pyDOE)."""
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    return qmc.scale(sampler.random(n=n), [-5.0, 0.0], [10.0, 15.0])


# ---------------------------------------------------------------------------
# Milestone 4: Active ED (US vs. Posterior-Schur IVR — 05-02 Cell 237 Fixed)
# ---------------------------------------------------------------------------
def gp_se_posterior_and_cov(
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    X_a: np.ndarray,
    X_b: np.ndarray,
    sigma_f2: float = 20.0,
    ell: float = 0.08,
    noise_var: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return posterior mean at X_a and posterior covariance k_N(X_a, X_b)."""
    def k_se(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return sigma_f2 * np.exp(-0.5 * sq / (ell ** 2))

    K_y = k_se(X_obs, X_obs) + noise_var * np.eye(len(X_obs))
    L = np.linalg.cholesky(K_y)
    k_a = k_se(X_a, X_obs)
    k_b = k_se(X_b, X_obs)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_obs))
    mu_a = k_a @ alpha
    v_a = np.linalg.solve(L, k_a.T)
    v_b = np.linalg.solve(L, k_b.T)
    cov_ab = k_se(X_a, X_b) - v_a.T @ v_b
    return mu_a, cov_ab


def active_ed_ivr(
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    X_cand: np.ndarray,
    X_quad: np.ndarray,
    sigma_f2: float = 20.0,
    ell: float = 0.08,
    noise_var: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (US, IVR) over X_cand using posterior covariance k_N(X_quad, X_cand)."""
    _, cov_cc = gp_se_posterior_and_cov(X_obs, y_obs, X_cand, X_cand, sigma_f2, ell, noise_var)
    var_c = np.maximum(0.0, np.diag(cov_cc))
    _, cov_qc = gp_se_posterior_and_cov(X_obs, y_obs, X_quad, X_cand, sigma_f2, ell, noise_var)
    ivr = np.mean(cov_qc ** 2, axis=0) / (var_c + noise_var)
    return var_c, ivr


# ---------------------------------------------------------------------------
# Milestone 5: Closed-Form 1D SE Bayesian Quadrature & Active BQ-IVR
# ---------------------------------------------------------------------------
def se_kernel_mean_lebesgue(
    x: np.ndarray, a: float, b: float, sigma_f2: float, ell: float
) -> np.ndarray:
    rt2 = np.sqrt(2.0)
    return sigma_f2 * np.sqrt(np.pi / 2.0) * ell * (
        erf((b - x) / (rt2 * ell)) - erf((a - x) / (rt2 * ell))
    )


def se_initial_var_lebesgue(a: float, b: float, sigma_f2: float, ell: float) -> float:
    d = b - a
    return float(
        sigma_f2 * (
            np.sqrt(2.0 * np.pi) * ell * d * erf(d / (np.sqrt(2.0) * ell))
            + 2.0 * ell ** 2 * (np.exp(-0.5 * (d / ell) ** 2) - 1.0)
        )
    )


def bayesian_quadrature_1d(
    X_nodes: np.ndarray,
    y_nodes: np.ndarray,
    a: float = -3.0,
    b: float = 3.0,
    sigma_f2: float = 0.5,
    ell: float = 0.25,
    noise_var: float = 1e-10,
) -> tuple[float, float, np.ndarray]:
    """Return posterior (mu_F, sigma_F, weights w) for int_a^b f(x) dx under SE GP."""
    sq = (X_nodes[:, None] - X_nodes[None, :]) ** 2
    K_y = sigma_f2 * np.exp(-0.5 * sq / (ell ** 2)) + noise_var * np.eye(len(X_nodes))
    L = np.linalg.cholesky(K_y)
    z = se_kernel_mean_lebesgue(X_nodes, a, b, sigma_f2, ell)
    w = np.linalg.solve(L.T, np.linalg.solve(L, z))
    v = np.linalg.solve(L, z)
    mu_F = float(w @ y_nodes)
    var_F = max(0.0, se_initial_var_lebesgue(a, b, sigma_f2, ell) - float(v @ v))
    return mu_F, float(np.sqrt(var_F)), w


def run_verification_checks() -> None:
    """Offline-compatible NumPy/SciPy verification assertions (no third-party GP needed)."""
    rng = np.random.default_rng(0)
    # 1. EI vs MC check + sigma == 0 safety
    mu = np.array([-0.6, 0.0])
    var = np.array([0.25, 0.0])
    ei = expected_improvement_min(-1.0, mu, var, xi=0.0)
    assert np.isclose(ei[0], 0.0601036169, atol=1e-8)
    assert ei[1] == 0.0 and np.all(np.isfinite(ei))
    mc = np.mean(np.maximum(0.0, -1.0 - rng.normal(mu[0], np.sqrt(var[0]), size=200_000)))
    assert abs(ei[0] - mc) < 0.005

    # 2. Rosenbrock shape & exact minimum
    vals = rosenbrock_2d(np.array([[0.0, 0.0], [-1.0, 1.0], [1.0, 1.0]]))
    assert vals.shape == (3,) and np.allclose(vals, [1.0, 4.0, 0.0])

    # 3. LHS marginal stratification (exact 1 sample per stratum)
    X_lhs = lhs_branin_sample(n=25, seed=7)
    u0 = (X_lhs[:, 0] + 5.0) / 15.0
    u1 = X_lhs[:, 1] / 15.0
    assert sorted(np.floor(u0 * 25).astype(int).tolist()) == list(range(25))
    assert sorted(np.floor(u1 * 25).astype(int).tolist()) == list(range(25))

    # 4. US vs IVR peak separation on Forrester
    X0 = np.array([[0.2], [0.6], [0.9]])
    y0 = forrester_1d(X0[:, 0])
    Xg = np.linspace(0.0, 1.0, 201)[:, None]
    Xq = ((np.arange(100) + 0.5) / 100.0)[:, None]
    us, ivr = active_ed_ivr(X0, y0, Xg, Xq)
    assert np.isclose(Xg[np.argmax(us), 0], 0.0, atol=0.01)
    assert np.isclose(Xg[np.argmax(ivr), 0], 0.40, atol=0.02)

    # 5. Bayesian Quadrature calibration on benchmark integral
    X_bq = np.linspace(-3.0, 3.0, 15)
    mu_F, sig_F, _ = bayesian_quadrature_1d(X_bq, bq_integrand_1d(X_bq), ell=0.25)
    assert abs(mu_F - 1.143328777718) < 0.015 and abs(mu_F - 1.143328777718) / sig_F < 1.0
    print("Lab L29 verification checks passed!")
```

### Part C — Verified Pure-Python Offline Benchmark Outputs

All benchmarks below were executed directly in pure Python 3.12 stdlib (`/tmp/m23_verify/verify_m23.py`, zero third-party packages):

- **Forrester 1D BO Regret Sweep (`n_grid = 100`, $f_{\mathrm{grid}}^* = -6.020683$, 10 seeds):**
  - *Strategy comparison ($n_0 = 3$, 12 BO iters, Matérn-5/2 $\sigma_f^2 = 20, \ell = 0.25$):* `ei` `0.0000` (std `0.0000`) < `lcb(2)` `0.4893` (std `1.5474`) < `pi(0.01)` `0.9833` (std `1.6299`) < `random` `1.2304` (std `2.0814`) < `ts` `1.7599` (std `2.3873`).
  - *Lengthscale sweep (EI, $n_0 = 3$, 12 iters):* $\ell = 0.05 \to 0.0099$ (std `0.0209`), $\ell = 0.25 \to 0.0000$ (std `0.0000`), $\ell = 1.50 \to 1.5104$ (std `2.4319` — over-smooth surrogate gets stuck!).
  - *Initial size sweep (EI, total budget $= 12$ evals):* $n_0 = 1 \to 0.0396$ (std `0.0609`), $n_0 = 3 \to 0.0396$ (std `0.0835`), $n_0 = 6 \to 0.0000$ (std `0.0000`).
  - *Noise sweep (EI, matched $\sigma_n^2$, $n_0 = 3$, 12 iters):* $\sigma_n = 0.0 \to 0.0000$, $\sigma_n = 0.5 \to 0.0880$ (std `0.1462`), $\sigma_n = 2.0 \to 1.1126$ (std `1.7812`).
- **2D Branin (200 trials, $N = 25$):** MC mean std $= 10.6238$ vs. LHS mean std $= 7.6730$ (**27.8% lower SE**); exact mean $= 54.307198$; $P(>200) = 0.012250$.
- **Forrester Active ED:** US peaks at $x = 0.0000$ (`19.9614`), IVR peaks at $x = 0.4000$ (`2.7531`).
- **Bayesian Quadrature ($F = 1.143328777718$):** `N=15` active BQ-IVR ($\ell = 0.25$) achieves error `0.001730` ($z = 0.01$) vs. uniform Trapezoid `0.012039`.

---

## `23.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! Six Critical BO, Active Learning & Probabilistic Numerics Pitfalls**
> 1. **Variance vs. std in `norm.cdf` / `norm.pdf` and `sigma == 0` NaN (`E-P0-19`, `E-P0-28`):** `scipy.stats.norm` takes `scale = sqrt(var)`, never `var` (`varSigma`). Always mask `var_f > 0` before dividing by `sigma` so already-observed points return `EI = 0.0`, never `NaN`.
> 2. **`argmin` vs. `min` & failing to remove evaluated $x'$ (`E-P0-19`):** Scalar incumbent is $f_{\mathrm{best}} = \min_i y_i$ (not $\arg\min$), and discrete BO loops must delete the chosen candidate from $\mathcal{X}_{\mathrm{cand}}$ so noiseless BO does not re-pick the same point infinitely.
> 3. **2D Rosenbrock `meshgrid` broadcast (`E-P0-20`):** Calling `np.meshgrid(X[:,0], X[:,1])` turns an `(N, 2)` batch into an `(N^2, N^2)` grid! Always evaluate row-wise directly on `X[:, 0]` and `X[:, 1]`.
> 4. **IVR posterior covariance & `a_{LCB}` typo (`05-02` Cell 237):** IVR integrates the **posterior** covariance $k_N(\mathbf{x}', \mathbf{x})^2 / (\sigma_N^2(\mathbf{x}) + \sigma_n^2)$ — *not* the prior kernel $k$ and *not* without $\sigma_n^2$ in the denominator.
> 5. **Max Entropy aleatoric trap vs. BALD:** High predictive entropy $H[y\mid\mathbf{x}_*,\mathcal{D}]$ cannot separate irreducible noise (all models agree on $0.5$) from genuine epistemic disagreement (models split $0.95$ vs. $0.05$). Subtract $\mathbb{E}_{\boldsymbol{\theta}}[H[y\mid\mathbf{x}_*,\boldsymbol{\theta}]]$ to obtain BALD!
> 6. **Prose-vs-code parameter traps (`E-P0-19`, `E-P0-28`):** `"variance 0.1"` in `03_sdm` prose vs. $\mathcal{N}(0, 0.1^2)$ (`var = 0.01`); `comp0168` `init_points` subtracts `- a` instead of `+ a` (broken when $a \ne 0$) and `rastrigrin` copies the Forrester formula.

---

### Q1–Q9: Nine Conceptual BO Questions (`mlphysical/assessment/bayesopt-notebook.ipynb`)

#### Q1 — Why Is the Matérn Covariance Often Preferred Over SE (RBF) in General BO?
**Worked Answer:** The SE kernel $k_{\mathrm{SE}}(r) = \sigma_f^2 e^{-r^2/(2\ell^2)}$ imposes **infinite mean-square differentiability** ($C^\infty$ analyticity), assuming the unknown physical objective or ML hyperparameter landscape is infinitely smooth everywhere. In practice, physical simulators, non-convex validation losses, and noisy experiments exhibit finite smoothness (kinks, slope changes, multi-scale roughness). Fitting an SE surrogate to a rough function forces tiny $\ell$ (destroying global correlation) or causes ringing/overconfidence. Matérn-$\nu$ decouples **amplitude** ($\sigma_f^2$), **range** ($\ell$), and **smoothness** ($\nu$): $\nu = 3/2$ yields $C^1$-like paths and $\nu = 5/2$ yields $C^2$-like paths (matching Newton-type curvature assumptions without global analyticity), while recovering SE as $\nu \to \infty$.

#### Q2 — Why Is the Posterior Distribution Over the Minimizer $p(\mathbf{x}^* \mid \mathcal{D})$ Intractable in Closed Form?
**Worked Answer:** Even though the GP posterior $p(f \mid \mathcal{D})$ is jointly Gaussian at every finite slice, finding $\mathbf{x}^* = \arg\min_{\mathbf{x}\in\mathcal{X}} f(\mathbf{x})$ applies a **global, nonlinear operator** comparing $f(\mathbf{x}^*)$ simultaneously against $f(\mathbf{x})$ for *all* other $\mathbf{x} \in \mathcal{X}$. Computing $\mathbb{P}(\mathbf{x}_i \text{ is minimal}) = \mathbb{P}(f(\mathbf{x}_i) \le f(\mathbf{x}_j)\;\forall j \ne i)$ on a grid of size $M$ requires integrating a correlated $(M-1)$-dimensional Gaussian over an orthant cone — which has no closed-form expression for $M > 3$ (and becomes an infinite-dimensional integral on continuous $\mathcal{X}$). Therefore we approximate it via posterior sampling (TS / empirical histograms) or replace it with tractable pointwise utilities (EI, PI, LCB).

#### Q3 — Give One Positive and One Negative Argument for Thompson Sampling.
**Worked Answer:**
- **Positive:** TS is **parameter-free**, automatically balances exploration and exploitation via exact probability matching ($\mathbb{P}(\mathbf{x}_{t+1} = \mathbf{x}) = p(\mathbf{x}^* = \mathbf{x} \mid \mathcal{D}_t)$), escapes deterministic local stalls through randomization, and **parallelizes trivially** to batch BO by drawing $B$ independent posterior sample paths simultaneously.
- **Negative:** Exact Cholesky posterior sampling over an $M$-point grid costs $\mathcal{O}(M^3)$ and suffers the curse of dimensionality (requiring approximations such as Random Fourier Features or Matheron's rule in continuous/high-$D$ spaces). Furthermore, its single-draw stochasticity produces **higher variance in simple regret** at small evaluation budgets than deterministic EI (as verified in Worked Example 23.1: TS mean regret `1.7599` vs. EI `0.0000`).

#### Q4 — Explain the EI Integral Limits $(-\infty, f(x_*)]$ and What Changes for Maximization.
**Worked Answer:** For **minimization**, the utility $u(\mathbf{x}) = \max(0, f_{\mathrm{best}} - f(\mathbf{x}))$ is strictly positive **only** when $f(\mathbf{x}) < f_{\mathrm{best}}$ and equals zero for $f(\mathbf{x}) \ge f_{\mathrm{best}}$; integrating over the non-zero region truncates the upper limit to $f_{\mathrm{best}}$: $\int_{-\infty}^{f_{\mathrm{best}}} (f_{\mathrm{best}} - f)\,\mathcal{N}(f \mid \mu_t, \sigma_t^2)\,df$. For **maximization**, utility is $u_{\max}(\mathbf{x}) = \max(0, f(\mathbf{x}) - f_{\mathrm{best}})$, which is non-zero only for $f(\mathbf{x}) > f_{\mathrm{best}}$, so the integral limits become **$[f_{\mathrm{best}}, +\infty)$**:
$$\alpha_{\mathrm{EI}}^{\max}(\mathbf{x}) = \int_{f_{\mathrm{best}}}^{+\infty} (f - f_{\mathrm{best}})\,\mathcal{N}(f \mid \mu_t, \sigma_t^2)\,df = (\mu_t - f_{\mathrm{best}})\Phi\!\left(\frac{\mu_t - f_{\mathrm{best}}}{\sigma_t}\right) + \sigma_t\,\phi\!\left(\frac{\mu_t - f_{\mathrm{best}}}{\sigma_t}\right).$$

#### Q5 — Contrast How Expected Improvement and Thompson Sampling Explore the Domain.
**Worked Answer:** **EI** is **deterministic** given $\mathcal{D}_t$ and scores every point locally via its *marginal* distribution $\mathcal{N}(\mu_t(\mathbf{x}), \sigma_t^2(\mathbf{x}))$, ignoring cross-correlations $k_N(\mathbf{x}, \mathbf{x}')$ between candidates; it deterministically picks the single point maximizing the expected margin below $f_{\mathrm{best}}$, smoothly shifting from exploration (when $\sigma_t$ dominates) to exploitation (once a deep minimum is found). **TS** is **stochastic** and draws a *globally correlated* sample path $\tilde{f}_t(\cdot)$ using the full covariance matrix $k_N(\mathbf{x}, \mathbf{x}')$; it can jump to a distant region even when EI assigns it small marginal score, because a whole correlated basin can dip simultaneously below $f_{\mathrm{best}}$ in one draw.

#### Q6 — Why Does Regret Depend Strongly on $\ell$, and Is the True GP Lengthscale Always Optimal for BO?
**Worked Answer:** If $\ell$ is **too large** (over-smooth), the surrogate underestimates local variation, averages over narrow minima, and becomes overconfident with premature stagnation (Forrester sweep: $\ell = 1.50 \implies$ mean regret `1.5104`!). If $\ell$ is **too small** (over-rough), $\mu_t(\mathbf{x})$ snaps rapidly back to the prior mean between observations and $\sigma_t(\mathbf{x}) \approx \sigma_f$ everywhere, forcing EI to behave like a **space-filling grid / uniform search** (finding the optimum eventually in 1D — $\ell = 0.05 \implies$ regret `0.0099` — but failing completely in higher $D$!). Crucially, **the true data-generating lengthscale $\ell_{\mathrm{true}}$ is NOT strictly guaranteed to be optimal for finite-budget BO**: a *slightly smaller* $\ell$ can occasionally accelerate exploration by preventing premature exploitation, whereas a well-calibrated $\ell_{\mathrm{true}}$ is optimal for *posterior calibration* and generally achieves the best balance across domains (especially in $D \ge 2$).

#### Q7 — Explain the Effect of Initial Design Size $n_0 \in \{1, \dots, 6\}$ and Multi-Run Regret Variance.
**Worked Answer:** Under a **fixed total budget** $B_{\mathrm{tot}} = n_0 + T$, initial points are chosen blindly (random/LHS), whereas subsequent $T$ points are chosen adaptively by EI. Too few initial points ($n_0 = 1$) leaves the surrogate poorly informed and produces **high sensitivity to the lucky/unlucky first draw** (wide variance early on, though it leaves maximum adaptive budget $T = B_{\mathrm{tot}} - 1$). Too many initial points ($n_0$ close to $B_{\mathrm{tot}}$) degrades BO toward pure random search because adaptive budget is wasted. On smooth 1D Forrester with $B_{\mathrm{tot}} = 12$ and fixed good $\ell = 0.25$, $n_0 = 3$–$6$ achieves near-zero regret because the initial space-filling sweep covers every basin; variance shrinks monotonically as $T$ grows because EI systematically collapses the remaining low-mean uncertainty regions.

#### Q8 — Contrast Noisy vs. Noise-Free Regret and the Effect of a Matched-Noise Surrogate.
**Worked Answer:** In the noise-free case, each observation pins down $f(\mathbf{x}_i)$ exactly ($\sigma_t(\mathbf{x}_i) = 0$) and the incumbent $f_{\mathrm{best}} = \min_i y_i$ is exact, yielding monotonic convergence to zero regret (`0.0000` on Forrester). Adding observation noise $\sigma_n > 0$ creates two penalties: (1) **corrupted incumbents** (a lucky negative noise spike $\varepsilon_i \ll 0$ makes $y_i$ artificially low, misleading EI into over-exploiting a fake minimum or stalling elsewhere), and (2) **irreducible epistemic uncertainty** ($\sigma_{t,f}^2(\mathbf{x}_i) > 0$ even after querying $\mathbf{x}_i$). Matching the surrogate's noise variance $\sigma_n^2$ to the true noise prevents interpolating spurious spikes ("explaining away", `Ch. 11`), drastically outperforming a misspecified noiseless surrogate; the best run still lags noise-free BO unless noisy incumbents are replaced by $\min_i \mu_t(\mathbf{x}_i)$ or repeated evaluations are allowed (`sigma_n = 2.0` $\implies$ mean regret `1.1126`).

#### Q9 — What Is a Good Strategy for Handling Unknown Kernel Hyperparameters in BO?
**Worked Answer:** Point-estimating $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$ via Type-II ML inside the inner loop works poorly at small $N$ because the marginal likelihood is multimodal and flat/degenerate (collapsing $\ell \to 0$ or $\ell \to \infty$ or $\sigma_n^2 \to 0$). Better strategies, in increasing statistical rigor, are:
1. **MAP estimation with informative hyperpriors** (e.g., LogNormal/Gamma priors on $\ell, \sigma_f^2, \sigma_n^2$ in `BoTorch`'s `SingleTaskGP`) plus **multi-start `L-BFGS-B`**, preventing degenerate collapse while staying fast.
2. **Fully Bayesian hyperparameter marginalization** via MCMC / slice sampling (`Snoek et al., 2012`; `SaasFullyBayesianSingleTaskGP`): average the acquisition across $S$ posterior hyperparameter samples, $\bar{\alpha}(\mathbf{x}) = \frac{1}{S}\sum_{s=1}^S \alpha(\mathbf{x}; \boldsymbol{\theta}^{(s)})$, propagating hyperparameter uncertainty directly into exploration.
3. **Hierarchical / warped or modulating surrogates** (`Bodin et al., 2020`) that decouple initial exploratory modeling from rigid early-data hyperparameter commitment.

---

### Q10 & Q11: Quantitative Synthesis Problems

#### Q10 — BALD Disentanglement & Branin Epistemic Error Bar
*(a)* Given $T = 4$ binary ensemble predictions $p(y = 1 \mid \mathbf{x}_*, \boldsymbol{\theta}_t) = [0.9, 0.9, 0.1, 0.1]$, compute $H[y \mid \mathbf{x}_*, \mathcal{D}]$, $\mathbb{E}_{\boldsymbol{\theta}}[H[y \mid \mathbf{x}_*, \boldsymbol{\theta}]]$, and $\alpha_{\mathrm{BALD}}(\mathbf{x}_*)$ in **nats**. *(b)* Explain why computing $\mathrm{Var}[\hat{\mathcal{M}}] = \frac{1}{S^2}\sum_{s=1}^S \sigma_N^2(\mathbf{u}_s)$ on $S = 10^5$ MC samples fails to quantify GP epistemic error in $\mathbb{E}_{\mathbf{U}}[f_{\mathrm{Branin}}(\mathbf{U})]$.

**Worked Answer:**
- *(a)* Average predictive probability is $\bar{p} = (0.9 + 0.9 + 0.1 + 0.1)/4 = 0.50$, so total predictive entropy is $H[y \mid \mathbf{x}_*, \mathcal{D}] = \ln 2 = \mathbf{0.693147\text{ nats}}$. Each member has entropy $-(0.9\ln 0.9 + 0.1\ln 0.1) = \mathbf{0.325083\text{ nats}}$. Hence:
  $$\alpha_{\mathrm{BALD}}(\mathbf{x}_*) = 0.693147 - 0.325083 = \mathbf{0.368064\text{ nats}}.$$
- *(b)* The formula omits the non-zero posterior **cross-covariances** $k_N(\mathbf{u}_s, \mathbf{u}_r)$ ($s \ne r$). Because a GP couples nearby inputs smoothly, $\frac{1}{S^2}\sum_{s,r} k_N(\mathbf{u}_s, \mathbf{u}_r)$ converges to the non-zero constant $\iint k_N(\mathbf{u}, \mathbf{u}')\,p(\mathbf{u})p(\mathbf{u}')\,d\mathbf{u}\,d\mathbf{u}' > 0$, whereas dropping cross-terms divides by an extra factor of $S$ and falsely shrinks the error bar to $0$ as $S \to \infty$!

#### Q11 — Exact 2-Point Bayesian Quadrature & Active `BQ-IVR`
Consider $F = \int_0^1 e^{-x}\,dx$ with shifted Brownian-motion kernel $k(x, x') = 1 + \min(x, x')$ ($\sigma_n^2 = 0$) evaluated at $X = [0, 1]$ ($y = [1, e^{-1}]$). Compute $\mathbf{z}$, $\mathbf{w}$, $\mu_F$, $\sigma_F^2$, and the exact `BQ-IVR` variance reduction $\alpha_{\mathrm{BQ\text{-}IVR}}(0.5)$ from adding $x = 0.5$.

**Worked Answer:**
- Kernel matrix $\mathbf{K} = \begin{bmatrix} 1 & 1 \\ 1 & 2 \end{bmatrix}$ ($\mathbf{K}^{-1} = \begin{bmatrix} 2 & -1 \\ -1 & 1 \end{bmatrix}$).
- Mean embeddings $z(x_i) = \int_0^1 (1 + \min(x, x_i))\,dx = 1 + x_i - \frac{1}{2}x_i^2$: $\mathbf{z} = [1.0,\; 1.5]^\top$.
- Initial integral variance: $k_{FF} = 1 + \frac{1}{3} = \frac{4}{3}$.
- Weights: $\mathbf{w} = \mathbf{K}^{-1}\mathbf{z} = [2(1) - 1.5,\; -1 + 1.5]^\top = [\mathbf{0.5},\; \mathbf{0.5}]^\top$ (exact Trapezoidal weights!).
- Posterior mean & variance:
  $$\mu_F = 0.5(1 + e^{-1}) = \mathbf{0.683940} \quad (\text{exact } 1 - e^{-1} = 0.632121), \qquad \sigma_F^2 = \frac{4}{3} - \mathbf{z}^\top\mathbf{w} = \frac{4}{3} - \frac{5}{4} = \frac{1}{12} \approx \mathbf{0.083333}.$$
- Active `BQ-IVR` at $x = 0.5$: $z(0.5) = 1 + 0.5 - 0.125 = 1.375$, $\mathbf{k}(0.5) = [1.0,\; 1.5]^\top$, $k(0.5, 0.5) = 1.5$.
  $$\mathrm{Cov}(F, f(0.5) \mid \mathcal{D}) = 1.375 - (1.0\cdot 0.5 + 1.5\cdot 0.5) = 0.125, \qquad \sigma_2^2(0.5) = 1.5 - \mathbf{k}(0.5)^\top\mathbf{K}^{-1}\mathbf{k}(0.5) = 1.5 - 1.25 = 0.25.$$
  $$\alpha_{\mathrm{BQ\text{-}IVR}}(0.5) = \frac{0.125^2}{0.25} = \mathbf{0.062500} \implies \sigma_{F,3}^2 = \frac{1}{12} - \frac{1}{16} = \frac{1}{48} \approx \mathbf{0.020833} = 2 \cdot \frac{0.5^3}{12}!$$

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `mlphysical/` | **`notes/03_sequentialdecisionmaking.pdf`** (11/11 pp, visually verified); **`_lectures/05-01-probabilistic-numerics.html`** (417 L, hidden comment L37–414 extracted); **`assessment/bayesopt-notebook.ipynb`** (31 cells); **`_notebooks/01-practical-one.ipynb`** (23 cells); **`_notebooks/bayesopt-notebook.ipynb`** (19 cells, retained dropped lengthscale sweep); **`_notebooks/05-02-emukit-and-experimental-design.ipynb`** (270 cells); **`slides/l48-mlpw-{06,07,09}.pdf`** (zlib text streams extracted across 127 + 131 + 105 pp) | Visual figures inside `l48-mlpw-{06,07,09}.pdf` slide decks (sparse Beamer overlays); all other `mlphysical` files outside `M23` (sparse-checkout omitted) |
| `ucl-machine-learning-msc/` | **`comp0171-bayesian-deep-learning/lectures-notes-official/week-9-active-learning.pdf`** (8/8 pp handwritten, visually verified); **`comp0168-machine-learning-seminar/tutorial-notebooks/bayesian-optimization-tutorial.ipynb`** (65 cells) | Pruned `comp0171/week-10-bayesian-optimization.pdf` (sparse cartoon deck per `00_SYLLABUS.md`); all other files in `ucl-machine-learning-msc` outside `M23` (sparse-checkout omitted) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 23 |
|---|---|---|
| `E-P0-19` | `mlphysical/notes/03_sequentialdecisionmaking.pdf` pp. 3–4, 7, 9 | Disambiguated `f_max` $\to$ $f_{\mathrm{best}}$ (minimization); verified Eq. (7) algebraically while guarding `scale = sqrt(var)` (`norm.cdf`/`pdf`); fixed Alg. 1 L4 `argmin` $\to$ `min` & pool removal; fixed `"variance 0.1"` $\to$ `0.01` ($\mathcal{N}(0, 0.1^2)$) & `"four terms"` $\to$ 5-term compound kernel; corrected Day 7 claim ($x^* = 0.364688$ on Day 0 for $\gamma = 0.2$). |
| `E-P0-20` | `mlphysical/assessment/bayesopt-notebook.ipynb` C3, C19, C23; `_notebooks/01-practical-one.ipynb` C21 | Fixed `Rosenbrock2D` `(N, 2) -> (N,)` row-wise evaluation (removing `meshgrid` outer broadcast); added `var_f > 0` safe guard & removed global `X` loop in EI; documented C23 `np.linspace(, 10)` `SyntaxError`; flagged `01-practical-one` C21 `theta` swap, `cdist`-in-`jax.grad`, and descent-vs-ascent. |
| `E-P0-28` | `ucl-machine-learning-msc/comp0168/.../bayesian-optimization-tutorial.ipynb` C7, C13, C24, C27, C39 | Replaced misspelled/wrong-body `rastrigrin`/`rastgrin` with true 1D Rastrigin; fixed C13 `init_points` `- a` $\to$ `+ a`; fixed C24 $\Phi(x)$ $\to$ $\Phi(\gamma(x))$; fixed C27 `"largest f(x)"` $\to$ minimum; ported complete BO lab to `BoTorch`/`GPyTorch` (`L29`). |
| `E-P1-01` | `mlphysical`, `comp0168` (`GPy`, `GPyOpt`, `emukit`, `pyDOE`) | Fully modernized Companion Lab `L29` to `torch`, `gpytorch`, `botorch`, `scipy.stats.qmc` (zero legacy imports). |
| `E-P1-16` | `comp0171/lectures-notes-official/week-9-active-learning.pdf` | Tagged `[PARTIAL OCR]`; visually verified all 8 handwritten pages and derived BALD, non-negativity, and Gal et al. (2017) benchmark cleanly in §23.2.4. |
| `E-P2-12` | `mlphysical/_lectures/05-01-probabilistic-numerics.html` L37–414 | Extracted full Probabilistic Numerics / Bayesian Quadrature lecture from HTML comment block and integrated cleanly into §23.3 (expanding all macros). |

### C. Additional Inline Mathematical & Code Typos Corrected Directly From Source
- **`mlphysical/_notebooks/05-02-emukit-and-experimental-design.ipynb`:** Cell 111 writes `s(1 - t cos(x_1))` (fixed to `s(1 - t)cos(x_1)`); Cell 197 swaps `'true function'`/`'estimated function'` legend labels; Cell 227 writes RBF denominator `2*ell` (fixed to `2*ell^2`); Cell 237 mislabels IVR as `a_{LCB}`, writes prior `k` instead of posterior `k_N`, and omits `+\sigma_n^2` in the denominator.
- **`mlphysical/notes/03_sequentialdecisionmaking.pdf`:** p. 4 writes `f(X) = -(-sin(3X) - X^2 + 0.7X)` (simplified to `sin(3X) + X^2 - 0.7X` and explicitly distinguished from Forrester 2008).
- **`mlphysical/_lectures/05-01-probabilistic-numerics.html`:** L321 writes shorthand `k_F(X, X) - k_F(X, x)` (expanded to exact Schur-complement `BQ-IVR` formula in §23.3.3).
- **`comp0168/.../bayesian-optimization-tutorial.ipynb`:** C8 states Forrester minimum `0.78` (exact: `0.757249`); C39 writes $\Phi(x)$ instead of $\Phi(\gamma(x))$; C42 mixes `kappa` sign prose vs. code.

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, `torch`, `gpytorch`, `botorch`, nor `matplotlib` is installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples `23.0`–`23.3`, Lab `L29` Part C benchmarks, and Exercises `Q10`–`Q11` was computed and asserted in pure Python 3.12 stdlib (`/tmp/m23_verify/verify_m23.py` — all assertions passed, quadrature/Schur/Trapezoid identities verified `< 1e-10`–`< 1e-15`). `L29_solutions.py` was syntax-checked via `ast.parse` and `py_compile`; its third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
