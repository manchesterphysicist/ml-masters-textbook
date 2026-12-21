# Chapter 12 — Approximate Inference: Laplace, Variational Bayes & Expectation Propagation

> **Module:** `M12` (Part III — Bayesian Inference & Probabilistic Models) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 3.0 h | **Companion Lab:** `L14` (*Laplace Bayesian Classifier & BNN Uncertainty Decomposition*)

### Prerequisites
- **Chapter 05 (`M05`):** multivariable gradients, Hessians, second-order Taylor expansions, convexity/concavity criteria, Newton–Raphson updates, and stochastic gradient descent.
- **Chapter 09 (`M09`):** Bayes' rule, multivariate Gaussian identities (marginalization, Schur-complement conditioning, Gaussian product/quotient, normalization constant), Bayesian linear regression, model evidence (marginal likelihood), and Bayesian Occam's Razor.
- **Chapter 10 (`M10`):** bipartite factor graphs, Sum–Product belief propagation, and Mean-Field Variational Bayes (MF-VB) preview on the Ising model.
- **Chapter 11 (`M11`):** Jensen's inequality, ELBO structure, positive semi-definite (PSD) matrices, and Cholesky factorization.
- Everything additional — Hessian/Gauss–Newton approximations, forward vs. reverse KL divergence, truncated Gaussian inverse Mills ratio moments, score-function vs. reparameterization gradient estimators, and an overdamped Langevin SDE preview — is introduced self-contained in **§12.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Derive and apply the **Laplace approximation** in 1D and $D$ dimensions (including Bayesian logistic regression, Newton–IRLS mode finding, Laplace **model evidence / Occam factor**, and the **scaled-probit** / MacKay predictive integral).
2. Formulate **Variational Inference (VI)** via the ELBO, compare **forward** ($D_{\mathrm{KL}}(p\|q)$) vs. **reverse** ($D_{\mathrm{KL}}(q\|p)$) KL divergences, derive mean-field **Coordinate Ascent VI (CAVI)** updates, and implement unbiased **score-function (REINFORCE)** and **reparameterization (pathwise)** gradient estimators (plus discrete latent handling).
3. Derive **Expectation Propagation (EP)** via local exponential-family moment matching and execute the complete 6-step **TrueSkill** probit message-passing algorithm in canonical natural parameters $(\tau, r)$ using inverse Mills ratios.
4. Scale approximate inference to **Bayesian Deep Learning** — linearized (GLM) Laplace, **Bayes by Backprop** with the local reparameterization trick, **SGLD / cyclical SGLD**, **deep ensembles** & distillation — and evaluate uncertainty using **reliability diagrams**, **ECE**, **temperature scaling**, and the **Law of Total Variance / Mutual Information** decomposition.
5. Complete **Companion Lab `L14`**, resolving all flagged upstream bugs in `classification_bayesian.ipynb` (`E-P0-05`) and `comp0171` CW1 Part 2 / CW2 Part 1 (`E-P0-29`).

---

## `12.0` Prerequisite Bridge: Hessian Approximations, Forward vs. Reverse KL & Truncated Normal Moments

### Unified Notation Bridge

The `M12` primary sources (`MLMI/4F10/03`, `MLMI/4F13/03`, `MLMI1/03`, `mphil-intro-module`, and `comp0171`) overload $\lambda$, $\phi$, and $\tau$ heavily across subtopics. This chapter strictly enforces `02_NOTATION_AND_ANNOTATIONS.md`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Column vectors, matrices, transpose | $\mathbf{x}, \mathbf{w}, \boldsymbol{\theta}, \mathbf{z}$; $\mathbf{A}, \mathbf{H}, \boldsymbol{\Phi}, \boldsymbol{\Sigma}, \boldsymbol{\Lambda}$; $\top$ | `MLMI` mixed `A^T`, plain $w, x$ |
| Dataset & minibatch size | $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$; minibatch size $B$ | `comp0171` writes $M$ for minibatch size (we reserve $M$ for bins/ensembles/factors) |
| Binary labels | $y_n \in \{0, 1\}$ (logistic regression); $y_g \in \{-1, +1\}$ (TrueSkill probit, explicitly flagged) | Consistent with `02_NOTATION_AND_ANNOTATIONS.md` §1.2 |
| Basis / feature map | $\boldsymbol{\phi}(\mathbf{x}) \in \mathbb{R}^P$, design matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ | `MLMI1/03` uses $\boldsymbol{\Phi}(\mathbf{x}_n)$ for a single vector |
| Variational parameters | $\boldsymbol{\psi}$ in $q_{\boldsymbol{\psi}}(\mathbf{w})$ or $q_{\boldsymbol{\psi}}(\mathbf{z})$ | `comp0171` uses $\lambda$; `MLMI/4F10/03` uses $\tilde{\boldsymbol{\lambda}}$ (we reserve $\lambda$ for regularization weight and $\boldsymbol{\phi}$ for VAE encoder weights in Ch. 15) |
| Prior / noise variance vs. precision | $\sigma_0^2, \sigma_n^2$ (variance); $\alpha_0 = \sigma_0^{-2}, \beta = \sigma_n^{-2}$ (precision) | `comp0171` W4 uses $\mathbf{S}_0 = \alpha^{-1}\mathbf{I}$, `past-paper-2024` Q3 uses variance $\beta\mathbf{I}$ — always labeled explicitly here |
| Regularization weight | $\lambda$ (penalty $\lambda \|\mathbf{w}\|_2^2$) | Never reused for probit slope, precision, or variational parameters |
| Probit-matching slope | $c_\Phi = \sqrt{\pi/8}$ (and MacKay $\kappa(\sigma_a) = (1 + \pi\sigma_a^2/8)^{-1/2}$) | `MLMI1/03` & `classification_bayesian.ipynb` write $\lambda$ for $c_\Phi$ |
| TrueSkill 1D Gaussian natural params | $(\tau, r) = (v^{-1}, v^{-1}\mu)$ (precision $\tau$, precision-weighted mean $r$) | `MLMI/4F13/03` writes $(r, \lambda)$ |
| Softmax temperature | $T > 0$ in $\mathrm{softmax}(\mathbf{z}/T)$ (inverse temp $\tau_{\mathrm{inv}} = 1/T$) | `comp0171` W7 uses $\tau$ for inverse temperature |
| Langevin / SGLD noise scale | $\epsilon_t$ with drift step $\eta_t = \frac{1}{2}\epsilon_t^2$ | Matches `02_NOTATION_AND_ANNOTATIONS.md` §1.6 |
| Entropy & KL divergence | $H(\cdot)$ in **nats** ($\ln$); $D_{\mathrm{KL}}(p\|q)$ forward, $D_{\mathrm{KL}}(q\|p)$ reverse | `4F10/03` writes $\mathcal{KL}$ |
| ELBO | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\ln p(\mathcal{D}, \mathbf{z}\mid\boldsymbol{\theta})] - \mathbb{E}_q[\ln q(\mathbf{z})]$ | `4F10/03` writes $\mathcal{F}$ (and $\mathcal{L}$ for log-likelihood) |
| Inverse Mills ratio helpers | $\Psi(x) = \phi(x)/\Phi(x)$ and $\Lambda_{\mathrm{IMR}}(x) = \Psi(x)(\Psi(x)+x)$ | Subscript distinguishes scalar $\Lambda_{\mathrm{IMR}}(x)$ from precision matrix $\boldsymbol{\Lambda}$ |

---

### 12.0.1 Second-Order Taylor Expansion, Hessians & Gaussian Integrals

Let $f: \mathbb{R}^D \to \mathbb{R}$ be twice continuously differentiable near a point $\mathbf{z}_0 \in \mathbb{R}^D$. Writing $\boldsymbol{\delta} = \mathbf{z} - \mathbf{z}_0$, the second-order multivariable Taylor expansion is
$$f(\mathbf{z}_0 + \boldsymbol{\delta}) = f(\mathbf{z}_0) + \boldsymbol{\delta}^\top \mathbf{g} + \frac{1}{2}\boldsymbol{\delta}^\top \mathbf{H}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|_2^2),$$
where $\mathbf{g} = \nabla_{\mathbf{z}} f(\mathbf{z})\big|_{\mathbf{z}=\mathbf{z}_0} \in \mathbb{R}^D$ is the gradient vector and $\mathbf{H} = \nabla_{\mathbf{z}}\nabla_{\mathbf{z}}^\top f(\mathbf{z})\big|_{\mathbf{z}=\mathbf{z}_0} \in \mathbb{R}^{D\times D}$ is the symmetric Hessian matrix with entries $H_{ij} = \frac{\partial^2 f}{\partial z_i \partial z_j}\big|_{\mathbf{z}=\mathbf{z}_0}$.

At a strict local maximum $\mathbf{z}_0$ of a log-density $f(\mathbf{z}) = \ln \tilde{p}(\mathbf{z})$, the first-order term vanishes ($\mathbf{g} = \mathbf{0}$) and $\mathbf{H}$ is negative definite ($\mathbf{H} \prec \mathbf{0}$), so the **negative Hessian** $\boldsymbol{\Lambda} = -\mathbf{H}$ is symmetric positive definite ($\boldsymbol{\Lambda} \succ \mathbf{0}$). The fundamental multivariate Gaussian integral reads:
$$\int_{\mathbb{R}^D} \exp\!\left(-\frac{1}{2}(\mathbf{z} - \mathbf{z}_0)^\top \boldsymbol{\Lambda} (\mathbf{z} - \mathbf{z}_0)\right) d\mathbf{z} = \frac{(2\pi)^{D/2}}{|\boldsymbol{\Lambda}|^{1/2}} = (2\pi)^{D/2}|\boldsymbol{\Sigma}|^{1/2}, \qquad \boldsymbol{\Sigma} = \boldsymbol{\Lambda}^{-1}.$$

When $f(\boldsymbol{\theta}) = -\frac{\beta}{2}\sum_{n=1}^N (g_{\boldsymbol{\theta}}(\mathbf{x}_n) - y_n)^2$ is a nonlinear least-squares log-likelihood, differentiating twice yields
$$-\nabla_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}^\top f(\boldsymbol{\theta}) = \beta\sum_{n=1}^N \nabla_{\boldsymbol{\theta}} g_{\boldsymbol{\theta}}(\mathbf{x}_n)\big(\nabla_{\boldsymbol{\theta}} g_{\boldsymbol{\theta}}(\mathbf{x}_n)\big)^\top + \beta\sum_{n=1}^N \big(g_{\boldsymbol{\theta}}(\mathbf{x}_n) - y_n\big)\nabla_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}^\top g_{\boldsymbol{\theta}}(\mathbf{x}_n).$$
Dropping the second term (which contains expensive second derivatives $\nabla^2 g_{\boldsymbol{\theta}}$ and need not be PSD away from zero residual) leaves the **Gauss–Newton approximation** $\mathbf{G} = \beta\sum_{n=1}^N \mathbf{g}_n \mathbf{g}_n^\top$, which is guaranteed PSD ($\mathbf{v}^\top \mathbf{G}\mathbf{v} = \beta\sum_n (\mathbf{g}_n^\top\mathbf{v})^2 \ge 0$) and requires only first-order Jacobians.

---

### 12.0.2 KL Divergence, Non-Negativity & Closed-Form Multivariate Gaussian KL

For two densities $p(\mathbf{x})$ and $q(\mathbf{x})$ with $\mathrm{supp}(p) \subseteq \mathrm{supp}(q)$, the **Kullback–Leibler (KL) divergence** (in **nats**, using natural logarithm $\ln$) is
$$D_{\mathrm{KL}}(p\|q) = \int p(\mathbf{x}) \ln\frac{p(\mathbf{x})}{q(\mathbf{x})}\,d\mathbf{x} = \mathbb{E}_p\!\left[\ln p(\mathbf{x}) - \ln q(\mathbf{x})\right].$$
*(For discrete distributions, replace the integral with a sum over all outcomes.)*

**Theorem (Gibbs' Inequality).** $D_{\mathrm{KL}}(p\|q) \ge 0$, with equality if and only if $p(\mathbf{x}) = q(\mathbf{x})$ almost everywhere.

*Proof.* Using the elementary inequality $\ln u \le u - 1$ for all $u > 0$ (equality iff $u = 1$):
$$-D_{\mathrm{KL}}(p\|q) = \int p(\mathbf{x})\ln\!\left(\frac{q(\mathbf{x})}{p(\mathbf{x})}\right) d\mathbf{x} \le \int p(\mathbf{x})\!\left(\frac{q(\mathbf{x})}{p(\mathbf{x})} - 1\right) d\mathbf{x} = \int q(\mathbf{x})\,d\mathbf{x} - \int p(\mathbf{x})\,d\mathbf{x} = 1 - 1 = 0.$$
Multiplying by $-1$ gives $D_{\mathrm{KL}}(p\|q) \ge 0$. Equality holds iff $q(\mathbf{x})/p(\mathbf{x}) = 1$ almost everywhere under $p$, i.e. $p = q$ a.e. $\square$

*(Erratum note: `MLMI/4F10/03` Cell 2 drops $\ln$ on the left-hand side of its proof line and writes the opposite inequality; restored cleanly above.)*

**Asymmetry.** In general $D_{\mathrm{KL}}(p\|q) \ne D_{\mathrm{KL}}(q\|p)$. Given a fixed target posterior $p$ and a tractable approximating family $\mathcal{Q}$:
- **Forward KL** $D_{\mathrm{KL}}(p\|q) = \mathbb{E}_p[\ln p - \ln q]$ is **mass-covering (mean-seeking)**: wherever $p(\mathbf{x}) > 0$, forcing $q(\mathbf{x}) \to 0$ drives the penalty to $+\infty$.
- **Reverse KL** $D_{\mathrm{KL}}(q\|p) = \mathbb{E}_q[\ln q - \ln p]$ is **zero-forcing (mode-seeking)**: wherever $p(\mathbf{x}) \approx 0$, placing $q(\mathbf{x}) > 0$ drives the penalty to $+\infty$.

**Closed-Form KL Between Two Multivariate Gaussians.** Let $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ and $q(\mathbf{x}) = \mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ on $\mathbb{R}^D$. Writing $\Delta\boldsymbol{\mu} = \boldsymbol{\mu}_1 - \boldsymbol{\mu}_2$:
$$\begin{aligned}
\ln\frac{p(\mathbf{x})}{q(\mathbf{x})} &= \frac{1}{2}\ln\frac{|\boldsymbol{\Sigma}_2|}{|\boldsymbol{\Sigma}_1|} - \frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_1)^\top\boldsymbol{\Sigma}_1^{-1}(\mathbf{x}-\boldsymbol{\mu}_1) + \frac{1}{2}(\mathbf{x}-\boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_2^{-1}(\mathbf{x}-\boldsymbol{\mu}_2).
\end{aligned}$$
Taking $\mathbb{E}_p[\cdot]$ and applying $\mathbb{E}_p[(\mathbf{x}-\boldsymbol{\mu}_1)^\top\boldsymbol{\Sigma}_1^{-1}(\mathbf{x}-\boldsymbol{\mu}_1)] = \mathrm{tr}(\boldsymbol{\Sigma}_1^{-1}\boldsymbol{\Sigma}_1) = D$ and
$$\mathbb{E}_p[(\mathbf{x}-\boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_2^{-1}(\mathbf{x}-\boldsymbol{\mu}_2)] = \mathrm{tr}(\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Sigma}_1) + \Delta\boldsymbol{\mu}^\top\boldsymbol{\Sigma}_2^{-1}\Delta\boldsymbol{\mu},$$
we obtain (in **nats**):
$$D_{\mathrm{KL}}\!\left(\mathcal{N}(\boldsymbol{\mu}_1,\boldsymbol{\Sigma}_1)\,\|\,\mathcal{N}(\boldsymbol{\mu}_2,\boldsymbol{\Sigma}_2)\right) = \frac{1}{2}\!\left[\mathrm{tr}(\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Sigma}_1) - D + (\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_2^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2) + \ln\frac{|\boldsymbol{\Sigma}_2|}{|\boldsymbol{\Sigma}_1|}\right].$$

---

### 12.0.3 Truncated Standard Normal Moments & Inverse Mills Ratio

Let $\phi(z) = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$ and $\Phi(z) = \int_{-\infty}^z \phi(u)\,du$ denote the standard normal PDF and CDF, respectively. Notice that $\phi'(z) = -z\phi(z)$ and $\Phi(-z) = 1 - \Phi(z)$.

Define the **inverse Mills ratio** $\Psi(x)$ and its negative derivative $\Lambda_{\mathrm{IMR}}(x)$:
$$\Psi(x) = \frac{\phi(x)}{\Phi(x)}, \qquad \Lambda_{\mathrm{IMR}}(x) = -\frac{\mathrm{d}\Psi(x)}{\mathrm{d}x} = -\frac{\phi'(x)\Phi(x) - \phi(x)^2}{\Phi(x)^2} = \frac{x\phi(x)\Phi(x) + \phi(x)^2}{\Phi(x)^2} = \Psi(x)\big(\Psi(x) + x\big).$$

**Moments of a Half-Line Truncated Gaussian.** Suppose $t$ has unnormalized density $\mathcal{N}(t\mid\mu, v)\,\mathbb{I}[yt > 0]$ where $y \in \{-1, +1\}$ and $\sigma = \sqrt{v} > 0$. Setting $u = y(t - \mu)/\sigma$ and $x = y\mu/\sigma$, the condition $yt > 0$ becomes $u > -x$. The normalizing constant is
$$Z = \int_{-x}^\infty \phi(u)\,du = 1 - \Phi(-x) = \Phi(x).$$
Integrating by parts (using $u\phi(u) = -\phi'(u)$ and $u^2\phi(u) = -u\phi'(u)$):
$$\begin{aligned}
\mathbb{E}[u] &= \frac{1}{\Phi(x)}\int_{-x}^\infty u\phi(u)\,du = \frac{\big[-\phi(u)\big]_{-x}^\infty}{\Phi(x)} = \frac{\phi(-x)}{\Phi(x)} = \frac{\phi(x)}{\Phi(x)} = \Psi(x), \\
\mathbb{E}[u^2] &= \frac{1}{\Phi(x)}\int_{-x}^\infty (-u)\phi'(u)\,du = \frac{\big[-u\phi(u)\big]_{-x}^\infty + \int_{-x}^\infty \phi(u)\,du}{\Phi(x)} = 1 - x\Psi(x).
\end{aligned}$$
Hence $\mathrm{Var}[u] = \mathbb{E}[u^2] - (\mathbb{E}[u])^2 = 1 - x\Psi(x) - \Psi(x)^2 = 1 - \Lambda_{\mathrm{IMR}}(x)$. Note that $0 < \Lambda_{\mathrm{IMR}}(x) < 1$ strictly for all $x \in \mathbb{R}$, guaranteeing $\mathrm{Var}[u] \in (0, 1)$. Transforming back via $t = \mu + y\sigma u$ (with $y^2 = 1$):
$$\tilde{\mu} = \mathbb{E}[t] = \mu + y\sigma\,\Psi\!\left(\frac{y\mu}{\sigma}\right), \qquad \tilde{v} = \mathrm{Var}[t] = v\!\left(1 - \Lambda_{\mathrm{IMR}}\!\left(\frac{y\mu}{\sigma}\right)\right).$$

**Numerical Stability for $x \ll 0$.** Directly evaluating $\phi(x)/\Phi(x)$ underflows to `0.0/0.0 = NaN` in IEEE-754 float64 for $x \lesssim -38$. Using the Mills-ratio asymptotic expansion $\Phi(x) = \phi(x)\big(-\frac{1}{x} + \frac{1}{x^3} - \frac{3}{x^5} + \cdots\big)$ as $x \to -\infty$, compute instead:
$$\Psi(x) \approx -x - \frac{1}{x} + \frac{2}{x^3} \quad (x < -25),$$
or evaluate $\ln\Phi(x)$ via `scipy.special.log_ndtr(x)` and take $\exp(-\frac{1}{2}\ln(2\pi) - \frac{1}{2}x^2 - \ln\Phi(x))$.

---

### 12.0.4 Univariate Gaussian Natural Parameters

A 1D Gaussian $\mathcal{N}(x\mid\mu, v)$ with mean $\mu$ and variance $v > 0$ can be written in **canonical (natural) exponential-family form**:
$$\mathcal{N}(x\mid\mu, v) \propto \exp\!\left(-\frac{1}{2}\tau x^2 + r x\right), \qquad \tau = \frac{1}{v} \;\text{(precision)}, \quad r = \frac{\mu}{v} = \tau\mu \;\text{(precision-weighted mean)}.$$
Inverse conversion: $v = 1/\tau$ and $\mu = r/\tau$. In natural parameters, **multiplication** and **division** of unnormalized Gaussian factors reduce to linear addition and subtraction:
$$\mathcal{N}(x\mid\tau_1, r_1)\,\mathcal{N}(x\mid\tau_2, r_2) \propto \mathcal{N}(x\mid\tau_1 + \tau_2,\; r_1 + r_2), \qquad \frac{\mathcal{N}(x\mid\tau_1, r_1)}{\mathcal{N}(x\mid\tau_2, r_2)} \propto \mathcal{N}(x\mid\tau_1 - \tau_2,\; r_1 - r_2),$$
where the quotient is a proper normalizable Gaussian iff $\tau_1 - \tau_2 > 0$.

---

### 12.0.5 Overdamped Langevin SDE Preview

Chapter 13 develops measure-theoretic Langevin MCMC in full. For **§12.4** (SGLD), we only need the Euler–Maruyama discretization of the overdamped Langevin SDE targeting a posterior density $p(\boldsymbol{\theta}\mid\mathcal{D}) \propto \exp(\ln p(\boldsymbol{\theta}, \mathcal{D}))$:
$$d\boldsymbol{\theta}_t = \frac{1}{2}\nabla_{\boldsymbol{\theta}}\ln p(\boldsymbol{\theta}_t\mid\mathcal{D})\,dt + d\mathbf{W}_t \quad\xrightarrow{\;\Delta t = \epsilon_t^2\;}\quad \boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \frac{\epsilon_t^2}{2}\nabla_{\boldsymbol{\theta}}\ln p(\boldsymbol{\theta}^{(t)}\mid\mathcal{D}) + \epsilon_t \mathbf{z}_t,$$
where $\mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $\epsilon_t > 0$ is the noise scale (corresponding to gradient-ascent drift step $\eta_t = \epsilon_t^2/2$). Notice the exact balance between the drift variance factor $\epsilon_t^2/2$ and the noise variance $\epsilon_t^2$: as $\epsilon_t \to 0$, the stationary distribution of this diffusion converges to the exact posterior $p(\boldsymbol{\theta}\mid\mathcal{D})$.

---

## `12.1` Laplace Approximation

The **Laplace approximation** replaces an intractable continuous posterior $p(\mathbf{z}\mid\mathcal{D}) = \tilde{p}(\mathbf{z})/Z$ (where $\tilde{p}(\mathbf{z}) = p(\mathcal{D},\mathbf{z})$ can be evaluated pointwise and $Z = p(\mathcal{D}) = \int \tilde{p}(\mathbf{z})\,d\mathbf{z}$ is intractable) with a multivariate Gaussian centered at a mode $\hat{\mathbf{z}}_{\mathrm{MAP}}$ whose precision matches the local negative curvature of $\ln \tilde{p}(\mathbf{z})$.

### 12.1.1 1D and Multivariate Derivation

Let $\hat{\mathbf{z}}_{\mathrm{MAP}} = \arg\max_{\mathbf{z}} \ln\tilde{p}(\mathbf{z})$ be an interior mode, so $\nabla_{\mathbf{z}}\ln\tilde{p}(\mathbf{z})\big|_{\hat{\mathbf{z}}_{\mathrm{MAP}}} = \mathbf{0}$. Expanding $\ln\tilde{p}(\mathbf{z})$ to second order around $\hat{\mathbf{z}}_{\mathrm{MAP}}$:
$$\ln\tilde{p}(\mathbf{z}) \approx \ln\tilde{p}(\hat{\mathbf{z}}_{\mathrm{MAP}}) - \frac{1}{2}(\mathbf{z} - \hat{\mathbf{z}}_{\mathrm{MAP}})^\top \boldsymbol{\Lambda} (\mathbf{z} - \hat{\mathbf{z}}_{\mathrm{MAP}}), \qquad \boldsymbol{\Lambda} = -\nabla_{\mathbf{z}}\nabla_{\mathbf{z}}^\top \ln\tilde{p}(\mathbf{z})\Big|_{\mathbf{z}=\hat{\mathbf{z}}_{\mathrm{MAP}}}.$$
Exponentiating both sides yields the unnormalized Gaussian approximation:
$$\tilde{p}(\mathbf{z}) \approx \tilde{p}(\hat{\mathbf{z}}_{\mathrm{MAP}})\exp\!\left(-\frac{1}{2}(\mathbf{z} - \hat{\mathbf{z}}_{\mathrm{MAP}})^\top \boldsymbol{\Lambda} (\mathbf{z} - \hat{\mathbf{z}}_{\mathrm{MAP}})\right).$$
Integrating over $\mathbb{R}^D$ (assuming $\boldsymbol{\Lambda} \succ \mathbf{0}$) immediately supplies both the approximate **normalizing constant** (evidence) and the normalized **Gaussian posterior approximation**:
$$Z \approx \tilde{p}(\hat{\mathbf{z}}_{\mathrm{MAP}})\frac{(2\pi)^{D/2}}{|\boldsymbol{\Lambda}|^{1/2}}, \qquad q_{\mathrm{Lap}}(\mathbf{z}) = \mathcal{N}\!\left(\mathbf{z}\,\middle|\,\hat{\mathbf{z}}_{\mathrm{MAP}},\, \boldsymbol{\Lambda}^{-1}\right).$$

In 1D ($D = 1$), $\boldsymbol{\Lambda}$ reduces to the scalar precision $\sigma_{\mathrm{Lap}}^{-2} = -\frac{\mathrm{d}^2}{\mathrm{d}z^2}\ln\tilde{p}(z)\big|_{z=z_0}$, giving $q_{\mathrm{Lap}}(z) = \mathcal{N}(z\mid z_0, \sigma_{\mathrm{Lap}}^2)$.

*(Errata note: `MLMI1/03` Cell 6 and `classification_bayesian.ipynb` Cells 3 & 6 write $\frac{\mathrm{d}^2 p(z)}{\mathrm{d}z^2}$ instead of $\frac{\mathrm{d}^2 \ln p(z)}{\mathrm{d}z^2}$, and $(z_j - z_{0i})^2$ instead of $(z_i - z_{0i})(z_j - z_{0j})$. Both are corrected above.)*

---

### Worked Example 12.1 — 1D Laplace Approximation to a Cauchy Distribution

Consider the normalized Cauchy density with scale parameter $a > 0$:
$$p(z) = \frac{a}{\pi(a^2 + z^2)}, \qquad \ln p(z) = \ln\!\left(\frac{a}{\pi}\right) - \ln(a^2 + z^2).$$

1. **Mode:**
   $$\frac{\mathrm{d}}{\mathrm{d}z}\ln p(z) = -\frac{2z}{a^2 + z^2} = 0 \implies z_0 = 0.$$
2. **Negative second derivative of $\ln p(z)$:**
   $$\frac{\mathrm{d}^2}{\mathrm{d}z^2}\ln p(z) = -\frac{2(a^2 + z^2) - 2z(2z)}{(a^2 + z^2)^2} = \frac{2z^2 - 2a^2}{(a^2 + z^2)^2}.$$
   Evaluating at $z_0 = 0$:
   $$\sigma_{\mathrm{Lap}}^{-2} = -\frac{\mathrm{d}^2}{\mathrm{d}z^2}\ln p(z)\Big|_{z=0} = \frac{2}{a^2} \implies \sigma_{\mathrm{Lap}}^2 = \frac{a^2}{2}.$$
   Thus the Laplace approximation is $q_{\mathrm{Lap}}(z) = \mathcal{N}(z\mid 0, a^2/2)$.
3. **Numerical comparison at $a = 1$** ($q_{\mathrm{Lap}}(z) = \mathcal{N}(0, 0.5) = \frac{1}{\sqrt{\pi}}e^{-z^2}$; verified via pure-Python quadrature):
   - **Peak density:** $p(0) = 1/\pi \approx 0.318310$, whereas $q_{\mathrm{Lap}}(0) = 1/\sqrt{\pi} \approx 0.564190$ (ratio $\sqrt{\pi} \approx 1.772454$). Because Gaussian tails decay as $e^{-z^2}$ while Cauchy tails decay algebraically as $z^{-2}$, normalization forces the Laplace peak much higher.
   - **Tail probability $P(|Z| > 2)$:**
     - Cauchy: $1 - \frac{2}{\pi}\arctan(2) \approx 0.295167$.
     - Laplace: $2(1 - \Phi(2/\sqrt{0.5})) = \mathrm{erfc}(2) \approx 0.004678$.
     Laplace underestimates the tail mass by a factor of **$63.10\times$**.
   - **KL divergences (nats):**
     - $D_{\mathrm{KL}}(q_{\mathrm{Lap}}\|p) = \frac{1}{2}\ln\pi - \frac{1}{2} + \mathbb{E}_{q_{\mathrm{Lap}}}[\ln(1+z^2)] \approx 0.403329\text{ nats}$ (finite).
     - $D_{\mathrm{KL}}(p\|q_{\mathrm{Lap}}) = +\infty$ (the integrand behaves like $\frac{1}{\pi z^2}(z^2 - \ln z^2) \sim 1/\pi$ as $|z|\to\infty$, which diverges).

---

### 12.1.2 Bayesian Logistic Regression: Gradient, Hessian & Minibatch MAP

Consider binary classification $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$ with $y_n \in \{0, 1\}$, fixed basis map $\boldsymbol{\phi}: \mathbb{R}^D \to \mathbb{R}^P$ (design matrix $\boldsymbol{\Phi}\in\mathbb{R}^{N\times P}$ whose $n$-th row is $\boldsymbol{\phi}_n^\top = \boldsymbol{\phi}(\mathbf{x}_n)^\top$), and weight prior $\mathbf{w} \sim \mathcal{N}(\mathbf{m}_0, \boldsymbol{\Sigma}_0)$ (commonly $\mathbf{m}_0 = \mathbf{0}$, $\boldsymbol{\Sigma}_0 = \sigma_0^2\mathbf{I}_P = \alpha_0^{-1}\mathbf{I}_P$, where $\sigma_0^2$ is variance and $\alpha_0$ is precision).

Defining the activation $a_n = \mathbf{w}^\top\boldsymbol{\phi}_n$ and probability $\hat{y}_n = \sigma(a_n) = (1 + e^{-a_n})^{-1}$ (so $\sigma'(a) = \sigma(a)(1-\sigma(a))$), the log-joint density is
$$\ln p(\mathcal{D}, \mathbf{w}) = -\frac{1}{2}(\mathbf{w}-\mathbf{m}_0)^\top\boldsymbol{\Sigma}_0^{-1}(\mathbf{w}-\mathbf{m}_0) + \sum_{n=1}^N \big[y_n\ln\hat{y}_n + (1-y_n)\ln(1-\hat{y}_n)\big] + \text{const.},$$
where the constant $-\frac{P}{2}\ln(2\pi) - \frac{1}{2}\ln|\boldsymbol{\Sigma}_0|$ must be **kept** when computing the model evidence!

**Gradient.** Using $\frac{\partial}{\partial a_n}[y_n\ln\sigma(a_n)+(1-y_n)\ln(1-\sigma(a_n))] = y_n(1-\hat{y}_n) - (1-y_n)\hat{y}_n = y_n - \hat{y}_n$:
$$\mathbf{g}(\mathbf{w}) = \nabla_{\mathbf{w}}\ln p(\mathcal{D},\mathbf{w}) = -\boldsymbol{\Sigma}_0^{-1}(\mathbf{w}-\mathbf{m}_0) + \sum_{n=1}^N (y_n - \hat{y}_n)\boldsymbol{\phi}_n = -\boldsymbol{\Sigma}_0^{-1}(\mathbf{w}-\mathbf{m}_0) + \boldsymbol{\Phi}^\top(\mathbf{y} - \hat{\mathbf{y}}).$$

**Negative Hessian (Posterior Precision).** Differentiating again using $\frac{\partial\hat{y}_n}{\partial\mathbf{w}} = \hat{y}_n(1-\hat{y}_n)\boldsymbol{\phi}_n$:
$$\boldsymbol{\Lambda}(\mathbf{w}) = -\nabla_{\mathbf{w}}\nabla_{\mathbf{w}}^\top \ln p(\mathcal{D},\mathbf{w}) = \boldsymbol{\Sigma}_0^{-1} + \sum_{n=1}^N \hat{y}_n(1-\hat{y}_n)\boldsymbol{\phi}_n\boldsymbol{\phi}_n^\top = \boldsymbol{\Sigma}_0^{-1} + \boldsymbol{\Phi}^\top\mathbf{W}\boldsymbol{\Phi},$$
where $\mathbf{W} = \mathrm{diag}\big(\hat{y}_1(1-\hat{y}_1), \dots, \hat{y}_N(1-\hat{y}_N)\big)$.

**Strict Concavity & Uniqueness.** Because $\hat{y}_n(1-\hat{y}_n) > 0$ for all finite $a_n$, $\boldsymbol{\Phi}^\top\mathbf{W}\boldsymbol{\Phi} \succeq \mathbf{0}$. Added to the positive-definite prior precision $\boldsymbol{\Sigma}_0^{-1} \succ \mathbf{0}$, we have $\boldsymbol{\Lambda}(\mathbf{w}) \succ \mathbf{0}$ everywhere. Therefore $\ln p(\mathcal{D},\mathbf{w})$ is **strictly concave** and has a **unique global maximum** $\hat{\mathbf{w}}_{\mathrm{MAP}}$! (Unlike unregularized MLE on linearly separable data, the Gaussian prior prevents $\|\mathbf{w}\|_2 \to \infty$.)

**Newton–Raphson / IRLS Update.** Setting $\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} + \boldsymbol{\Lambda}(\mathbf{w}^{(t)})^{-1}\mathbf{g}(\mathbf{w}^{(t)})$ typically converges to machine precision in 5–8 iterations on small-to-medium $P$. The Laplace posterior is then
$$q_{\mathrm{Lap}}(\mathbf{w}) = \mathcal{N}(\mathbf{w}\mid\hat{\mathbf{w}}_{\mathrm{MAP}}, \boldsymbol{\Sigma}_N), \qquad \boldsymbol{\Sigma}_N = \boldsymbol{\Lambda}_N^{-1} = \big(\boldsymbol{\Sigma}_0^{-1} + \boldsymbol{\Phi}^\top\mathbf{W}_{\mathrm{MAP}}\boldsymbol{\Phi}\big)^{-1}.$$

**Minibatch Prior Scaling Warning (`comp0171` Week 4).** For large $N$, when approximating the full log-posterior objective $\mathcal{L}_{\mathrm{MAP}}(\mathbf{w}) = \ln p(\mathbf{w}) + \sum_{n=1}^N \ln p(y_n\mid\mathbf{x}_n, \mathbf{w})$ using a uniformly sampled minibatch $\mathcal{B}$ of size $B \ll N$, **only the likelihood sum is rescaled**, never the prior:
$$\hat{\mathcal{L}}_B(\mathbf{w}) = \ln p(\mathbf{w}) + \frac{N}{B}\sum_{j\in\mathcal{B}} \ln p(y_j\mid\mathbf{x}_j, \mathbf{w}).$$
Since $\mathbb{E}_{\mathcal{B}}\!\left[\frac{N}{B}\sum_{j\in\mathcal{B}} \ell_j\right] = \frac{N}{B}\cdot B\cdot \frac{1}{N}\sum_{n=1}^N \ell_n = \sum_{n=1}^N \ell_n$, $\hat{\mathcal{L}}_B(\mathbf{w})$ and its gradient are exact **unbiased** estimators of the full objective and gradient. In practice one often optimizes $\frac{1}{N}\hat{\mathcal{L}}_B(\mathbf{w}) = \frac{1}{N}\ln p(\mathbf{w}) + \frac{1}{B}\sum_{j\in\mathcal{B}}\ln p(y_j\mid\mathbf{x}_j,\mathbf{w})$ for step-size invariance w.r.t. $N$. (Dividing the likelihood by $B$ while keeping an unscaled $\ln p(\mathbf{w})$ silently inflates the prior strength by a factor of $N$!)

---

### 12.1.3 Laplace Approximation to Model Evidence & Occam Factor

Taking logarithms of the normalizing-constant approximation in §12.1.1 for a model $\mathcal{M}$ with $D$-dimensional parameter $\boldsymbol{\theta}$ gives the **Laplace log-evidence**:
$$\ln p(\mathcal{D}\mid\mathcal{M}) \approx \underbrace{\ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}, \mathcal{M})}_{\text{data fit (MAP log-likelihood)}} + \underbrace{\ln p(\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}\mid\mathcal{M}) + \frac{D}{2}\ln(2\pi) - \frac{1}{2}\ln|\boldsymbol{\Lambda}_N|}_{\text{Occam factor (complexity penalty)}}.$$
For an isotropic Gaussian prior $\mathcal{N}(\boldsymbol{\theta}\mid\mathbf{0}, \sigma_0^2\mathbf{I}_D)$, substituting $\ln p(\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}) = -\frac{D}{2}\ln(2\pi) - \frac{D}{2}\ln\sigma_0^2 - \frac{1}{2\sigma_0^2}\|\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}\|_2^2$ cancels $\frac{D}{2}\ln(2\pi)$ and reveals a direct geometric interpretation:
$$\ln p(\mathcal{D}\mid\mathcal{M}) \approx \ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}) - \frac{1}{2\sigma_0^2}\|\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}\|_2^2 - \frac{1}{2}\ln\frac{|\boldsymbol{\Lambda}_N|}{|\boldsymbol{\Sigma}_0^{-1}|} = \ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}) - \frac{1}{2\sigma_0^2}\|\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}\|_2^2 + \frac{1}{2}\ln\frac{|\boldsymbol{\Sigma}_N|}{|\boldsymbol{\Sigma}_0|}.$$
The term $\frac{1}{2}\ln(|\boldsymbol{\Sigma}_N|/|\boldsymbol{\Sigma}_0|) < 0$ is the log-ratio of posterior volume to prior volume: models whose data force parameters into a tiny, sharply curved region of prior space (large $|\boldsymbol{\Lambda}_N|$) pay a heavy Occam penalty.

**Asymptotic Limit (BIC).** As $N \to \infty$ with fixed $D$, the data Hessian scales as $\boldsymbol{\Lambda}_N = O(N)\mathbf{I}_D$, so $|\boldsymbol{\Lambda}_N| \sim N^D$ and $-\frac{1}{2}\ln|\boldsymbol{\Lambda}_N| = -\frac{D}{2}\ln N + O(1)$. Dropping $O(1)$ prior terms recovers the **Bayesian Information Criterion**: $\ln p(\mathcal{D}\mid\mathcal{M}) \approx \ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}) - \frac{D}{2}\ln N$.

*(Implementation note: always compute $\ln|\boldsymbol{\Lambda}_N|$ via Cholesky `2 * sum(log(diag(L)))` or `torch.linalg.slogdet` on a tensor — never `torch.logdet(np.linalg.inv(Cov))`, which fails with `TypeError`, see `E-P0-29`.)*

---

### 12.1.4 Posterior Predictive Integral & Scaled-Probit Approximation

For a new input $\mathbf{x}_*$ with features $\boldsymbol{\phi}_* = \boldsymbol{\phi}(\mathbf{x}_*)$, marginalizing over $q_{\mathrm{Lap}}(\mathbf{w}) = \mathcal{N}(\hat{\mathbf{w}}_{\mathrm{MAP}}, \boldsymbol{\Sigma}_N)$ reduces a $P$-dimensional integral to a 1D integral via the Dirac delta:
$$\begin{aligned}
p(y_* = 1\mid\mathbf{x}_*, \mathcal{D}) &\approx \int_{\mathbb{R}^P} \sigma(\mathbf{w}^\top\boldsymbol{\phi}_*)\,q_{\mathrm{Lap}}(\mathbf{w})\,d\mathbf{w} \\
&= \int_{-\infty}^\infty \sigma(a)\left[\int_{\mathbb{R}^P} \delta(a - \mathbf{w}^\top\boldsymbol{\phi}_*)\,q_{\mathrm{Lap}}(\mathbf{w})\,d\mathbf{w}\right] da = \int_{-\infty}^\infty \sigma(a)\,p(a)\,da.
\end{aligned}$$
Because $a = \mathbf{w}^\top\boldsymbol{\phi}_*$ is a linear projection of a Gaussian, $p(a) = \mathcal{N}(a\mid\mu_a, \sigma_a^2)$ with exact moments:
$$\mu_a = \mathbb{E}_{q}[\mathbf{w}^\top\boldsymbol{\phi}_*] = \hat{\mathbf{w}}_{\mathrm{MAP}}^\top\boldsymbol{\phi}_*, \qquad \sigma_a^2 = \boldsymbol{\phi}_*^\top\mathbb{E}_q[\mathbf{w}\mathbf{w}^\top]\boldsymbol{\phi}_* - \mu_a^2 = \boldsymbol{\phi}_*^\top\boldsymbol{\Sigma}_N\boldsymbol{\phi}_*.$$
*(Erratum note: `MLMI1/03` Cell 7 and `classification_bayesian.ipynb` Cell 6 write $\mathcal{N}(a; \mathbf{w}_{\mathrm{MAP}}, \mathbf{x}^\top\boldsymbol{\Sigma}\mathbf{x})$, dropping `^\top\mathbf{x}` on the mean.)*

**Exact Gaussian–Probit Convolution.** The logistic–Gaussian convolution $\int\sigma(a)\mathcal{N}(a\mid\mu_a,\sigma_a^2)\,da$ has no closed form. Approximate $\sigma(a) \approx \Phi(c_\Phi a)$, matching slopes at $a = 0$:
$$\sigma'(0) = \frac{1}{4}, \qquad \frac{\mathrm{d}}{\mathrm{d}a}\Phi(c_\Phi a)\Big|_{a=0} = c_\Phi\phi(0) = \frac{c_\Phi}{\sqrt{2\pi}} \implies c_\Phi = \sqrt{\frac{\pi}{8}} \approx 0.626657.$$
Now evaluate the convolution exactly by recognizing it as $P(Z \le c_\Phi A)$ where $Z \sim \mathcal{N}(0, 1)$ and $A \sim \mathcal{N}(\mu_a, \sigma_a^2)$ are independent:
$$\begin{aligned}
\int_{-\infty}^\infty \Phi(c_\Phi a)\,\mathcal{N}(a\mid\mu_a,\sigma_a^2)\,da &= P(Z - c_\Phi A \le 0).
\end{aligned}$$
Since $U = Z - c_\Phi A \sim \mathcal{N}(-c_\Phi\mu_a,\; 1 + c_\Phi^2\sigma_a^2)$:
$$P(U \le 0) = \Phi\!\left(\frac{c_\Phi\mu_a}{\sqrt{1 + c_\Phi^2\sigma_a^2}}\right) = \Phi\!\left(\frac{\mu_a}{\sqrt{c_\Phi^{-2} + \sigma_a^2}}\right) = \Phi\!\left(\frac{\mu_a}{\sqrt{8/\pi + \sigma_a^2}}\right).$$
Transforming the outer $\Phi$ back to the logistic sigmoid $\sigma(\cdot)$ via $\Phi(c_\Phi u) \approx \sigma(u)$ yields **MacKay's (1992) closed-form approximation**:
$$p(y_* = 1\mid\mathbf{x}_*, \mathcal{D}) \approx \sigma\!\left(\kappa(\sigma_a)\,\mu_a\right), \qquad \kappa(\sigma_a) = \left(1 + \frac{\pi}{8}\sigma_a^2\right)^{-1/2}.$$
Note that when $\sigma_a^2 = 0$, MacKay's formula reduces identically to the plug-in MAP prediction $\sigma(\mu_a)$ (whereas $\Phi(\mu_a/\sqrt{8/\pi})$ carries the tiny sigmoid-vs-probit approximation residual).

**Decision Boundary Geometry (MacKay Ch. 41).** Because $\kappa(\sigma_a) > 0$ strictly for all finite $\sigma_a^2$, the $p(y_*=1\mid\mathbf{x}_*,\mathcal{D}) = 0.5$ contour occurs iff $\mu_a = 0$ — **identical** to the MAP decision boundary! However, away from $\mu_a = 0$, uncertainty $\sigma_a^2 = \boldsymbol{\phi}_*^\top\boldsymbol{\Sigma}_N\boldsymbol{\phi}_*$ grows quadratically with distance from the data, pulling all $p \ne 0.5$ probability contours **toward $0.5$**. Thus Bayesian marginalization dramatically alters **calibration** and any **asymmetric-loss** decision boundary (where the threshold is $p^* \ne 0.5$).

---

### Worked Example 12.2 — 2D Bayesian Logistic Regression, Evidence & OOD Shrinkage

Consider $N = 6$ points in $\mathbb{R}^2$ with bias-augmented features $\boldsymbol{\phi}(\mathbf{x}) = [1, x_1, x_2]^\top \in \mathbb{R}^3$ and isotropic prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma_0^2\mathbf{I}_3)$ with variance $\sigma_0^2 = 4$ (precision $\alpha_0 = 0.25$):
- Class $y = 0$: $(-1.5, -1.0),\; (-0.8, -1.2),\; (-0.3, 0.2)$
- Class $y = 1$: $(0.3, -0.2),\; (1.0, 0.8),\; (1.5, 1.2)$

*(All numbers verified by pure-Python Newton–Raphson and 1D Simpson quadrature.)*

1. **MAP & Laplace Covariance:** Newton–Raphson converges in 6 iterations ($\|\mathbf{g}\|_2 = 2.82\times 10^{-16}$) to:
   $$\hat{\mathbf{w}}_{\mathrm{MAP}} = \begin{bmatrix}-0.022281 \\ 1.969469 \\ 0.455991\end{bmatrix}, \qquad \boldsymbol{\Lambda}_N = \begin{bmatrix} 0.955159 & 0.005781 & -0.042975 \\ 0.005781 & 0.567853 & 0.225176 \\ -0.042975 & 0.225176 & 0.528480 \end{bmatrix},$$
   $$\boldsymbol{\Sigma}_N = \boldsymbol{\Lambda}_N^{-1} = \begin{bmatrix} 1.052150 & -0.053715 & 0.108445 \\ -0.053715 & 2.121791 & -0.908425 \\ 0.108445 & -0.908425 & 2.288102 \end{bmatrix}.$$
   Notice the negative off-diagonal covariance $\Sigma_{12} = -0.908425$: the data separate along $x_1 + x_2$, so increasing $w_1$ while decreasing $w_2$ fits nearly as well.
2. **Model Evidence (in nats):** With $|\boldsymbol{\Lambda}_N| = 0.237033$ ($\ln|\boldsymbol{\Lambda}_N| = -1.439554$):
   - $\ln p(\mathcal{D}\mid\hat{\mathbf{w}}_{\mathrm{MAP}}) = -1.215868$, $\ln p(\hat{\mathbf{w}}_{\mathrm{MAP}}) = -5.347161$, $\ln p(\mathcal{D}, \hat{\mathbf{w}}_{\mathrm{MAP}}) = -6.563029$.
   - Occam factor: $-5.347161 + \frac{3}{2}\ln(2\pi) - \frac{1}{2}(-1.439554) = -1.870569$.
   - Laplace log-evidence: $\ln \hat{p}_{\mathrm{Lap}}(\mathcal{D}) = -1.215868 + (-1.870569) = -3.086436\text{ nats}$.
3. **In-Distribution vs. OOD Predictive Comparison:**

| Test Point $\mathbf{x}_*$ | $\mu_a$ | $\sigma_a^2$ | Plug-in MAP $\sigma(\mu_a)$ | Scaled Probit $\Phi$ | MacKay $\sigma(\kappa\mu_a)$ | Exact 1D Quadrature |
|---|---:|---:|---:|---:|---:|---:|
| ID $(1.0, 1.0)^\top$ | $2.403179$ | $3.754653$ | $0.917069$ | $0.830808$ | $0.821674$ | $0.822118$ |
| OOD $(3.0, 3.0)^\top$ | $7.254100$ | $24.717916$ | $0.999293$ | $0.917624$ | $0.901761$ | $0.914930$ |
| OOD $(5.0, -4.0)^\top$ | $8.001102$ | $125.638869$ | **$0.999665$** | **$0.760121$** | **$0.755418$** | **$0.759504$** |

Far from the training data at $(5.0, -4.0)^\top$, the MAP model is $99.97\%$ confident, whereas Laplace marginalization pulls the probability down to $75.95\%$ (and both analytic approximations match quadrature to within $0.005$!).

### Strengths & Limitations of Laplace
- **Strengths:** Requires only a single MAP solution plus local curvature; yields a closed-form approximate log-evidence for model comparison; gives calibrated uncertainty shrinkage for linear/GLM models.
- **Limitations:** Strictly **local & unimodal** (ignores other modes and global skewness); exact Hessian storage is $O(D^2)$ and inversion is $O(D^3)$; **not invariant under smooth reparameterizations** (the mode of $p_u(u) = p_z(g^{-1}(u))|dg^{-1}/du|$ does not satisfy $u^* = g(z^*)$ due to the Jacobian factor!).

---

## `12.2` Variational Inference (VI)

Rather than reading off a Gaussian purely from local curvature at a mode, **Variational Inference** turns posterior approximation into a global **optimization problem**: choose $q(\mathbf{z}) \in \mathcal{Q}$ from a tractable family to minimize $D_{\mathrm{KL}}(q(\mathbf{z})\|p(\mathbf{z}\mid\mathcal{D},\boldsymbol{\theta}))$.

### 12.2.1 The Evidence Lower Bound (ELBO) & Variational EM

For any model with observed data $\mathcal{D}$, latent variables (or Bayesian parameters) $\mathbf{z}$, and deterministic parameters $\boldsymbol{\theta}$, expand the reverse KL divergence using Bayes' rule $p(\mathbf{z}\mid\mathcal{D},\boldsymbol{\theta}) = p(\mathcal{D},\mathbf{z}\mid\boldsymbol{\theta})/p(\mathcal{D}\mid\boldsymbol{\theta})$:
$$\begin{aligned}
D_{\mathrm{KL}}\!\big(q(\mathbf{z})\,\|\,p(\mathbf{z}\mid\mathcal{D},\boldsymbol{\theta})\big) &= \mathbb{E}_{q}\!\left[\ln\frac{q(\mathbf{z})\,p(\mathcal{D}\mid\boldsymbol{\theta})}{p(\mathcal{D},\mathbf{z}\mid\boldsymbol{\theta})}\right] \\
&= \ln p(\mathcal{D}\mid\boldsymbol{\theta}) - \underbrace{\mathbb{E}_{q}\!\left[\ln\frac{p(\mathcal{D},\mathbf{z}\mid\boldsymbol{\theta})}{q(\mathbf{z})}\right]}_{\mathcal{L}(q,\,\boldsymbol{\theta})\;\text{(ELBO)}}.
\end{aligned}$$
Rearranging gives the master identity of Variational Inference:
$$\ln p(\mathcal{D}\mid\boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\!\big(q(\mathbf{z})\,\|\,p(\mathbf{z}\mid\mathcal{D},\boldsymbol{\theta})\big).$$
Since $D_{\mathrm{KL}} \ge 0$ (Gibbs' inequality, §12.0.2), we have $\mathcal{L}(q,\boldsymbol{\theta}) \le \ln p(\mathcal{D}\mid\boldsymbol{\theta})$ for every valid $q$. Because $\ln p(\mathcal{D}\mid\boldsymbol{\theta})$ is independent of $q$, **maximizing the ELBO w.r.t. $q$ is strictly equivalent to minimizing the reverse KL divergence** — without ever computing the intractable normalizing constant $p(\mathcal{D}\mid\boldsymbol{\theta})$!

Two equivalent decompositions of the ELBO are used throughout ML:
1. **Expected energy + entropy:** $\mathcal{L}(q,\boldsymbol{\theta}) = \mathbb{E}_q[\ln p(\mathcal{D},\mathbf{z}\mid\boldsymbol{\theta})] + H(q)$, where $H(q) = -\mathbb{E}_q[\ln q(\mathbf{z})]$ (in nats).
2. **Expected log-likelihood − prior KL:** When $p(\mathcal{D},\mathbf{z}\mid\boldsymbol{\theta}) = p(\mathcal{D}\mid\mathbf{z},\boldsymbol{\theta})p(\mathbf{z}\mid\boldsymbol{\theta})$,
   $$\mathcal{L}(q,\boldsymbol{\theta}) = \mathbb{E}_q[\ln p(\mathcal{D}\mid\mathbf{z},\boldsymbol{\theta})] - D_{\mathrm{KL}}\!\big(q(\mathbf{z})\,\|\,p(\mathbf{z}\mid\boldsymbol{\theta})\big).$$
   For i.i.d. data $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$ and minibatch $\mathcal{B}$ of size $B \ll N$:
   $$\mathcal{L}(q,\boldsymbol{\theta}) \approx \frac{N}{B}\sum_{j\in\mathcal{B}} \mathbb{E}_q[\ln p(y_j\mid\mathbf{x}_j, \mathbf{z}, \boldsymbol{\theta})] - D_{\mathrm{KL}}(q(\mathbf{z})\|p(\mathbf{z}\mid\boldsymbol{\theta})).$$

**Exact EM vs. Variational EM vs. Joint Optimization.**
- **Exact EM:** If $q^{(k)}(\mathbf{z}) = p(\mathbf{z}\mid\mathcal{D},\boldsymbol{\theta}^{(k)})$ is tractable, the KL gap vanishes ($\mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k)}) = \ln p(\mathcal{D}\mid\boldsymbol{\theta}^{(k)})$), guaranteeing monotonic ascent on the true marginal log-likelihood:
  $$\ln p(\mathcal{D}\mid\boldsymbol{\theta}^{(k)}) = \mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k)}) \le \mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k+1)}) \le \ln p(\mathcal{D}\mid\boldsymbol{\theta}^{(k+1)}).$$
- **Variational EM:** When $q$ is restricted to a tractable family $\mathcal{Q}$, the bound $\mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k)}) \le \ln p(\mathcal{D}\mid\boldsymbol{\theta}^{(k)})$ is generally strict. Alternating E-step ($q^{(k+1)} = \arg\max_{q\in\mathcal{Q}}\mathcal{L}(q,\boldsymbol{\theta}^{(k)})$) and M-step ($\boldsymbol{\theta}^{(k+1)} = \arg\max_{\boldsymbol{\theta}}\mathcal{L}(q^{(k+1)},\boldsymbol{\theta})$) guarantees monotonic ascent on the **ELBO**, *not* necessarily on the true log-likelihood $\ln p(\mathcal{D}\mid\boldsymbol{\theta})$.
- **Joint gradient ascent (`comp0171` Week 5):** Optimizing $\nabla_{\boldsymbol{\psi},\boldsymbol{\theta}}\mathcal{L}(q_{\boldsymbol{\psi}},\boldsymbol{\theta})$ simultaneously performs approximate posterior inference ($\boldsymbol{\psi}$) and approximate Type-II MLE ($\boldsymbol{\theta}$). Notice $\nabla_{\boldsymbol{\theta}}\mathcal{L} = \mathbb{E}_{q_{\boldsymbol{\psi}}}[\nabla_{\boldsymbol{\theta}}\ln p(\mathcal{D},\mathbf{z}\mid\boldsymbol{\theta})]$ is trivial because $q_{\boldsymbol{\psi}}$ does not depend on $\boldsymbol{\theta}$.

*(Also note: the ELBO serves as a proxy for model comparison, $\ln p(\mathcal{D}\mid\mathcal{M}) \ge \mathcal{L}(q^*,\mathcal{M})$, but model rankings can be distorted if the KL gap differs significantly between models.)*

---

### 12.2.2 Mean-Field VI & Coordinate Ascent (CAVI)

The **mean-field** assumption restricts $q$ to factorize completely across disjoint blocks $\mathbf{z} = (\mathbf{z}_1, \dots, \mathbf{z}_J)$:
$$q(\mathbf{z}) = \prod_{j=1}^J q_j(\mathbf{z}_j).$$
Holding all factors $q_i$ ($i \ne j$) fixed, isolate the dependence of $\mathcal{L}(q)$ on $q_j$:
$$\begin{aligned}
\mathcal{L}(q) &= \int q_j(\mathbf{z}_j)\left[\int \ln p(\mathcal{D},\mathbf{z})\prod_{i\ne j} q_i(\mathbf{z}_i)\,d\mathbf{z}_{\setminus j}\right] d\mathbf{z}_j - \int q_j(\mathbf{z}_j)\ln q_j(\mathbf{z}_j)\,d\mathbf{z}_j + \text{const.} \\
&= \int q_j(\mathbf{z}_j)\ln\frac{\tilde{p}_j(\mathbf{z}_j)}{q_j(\mathbf{z}_j)}\,d\mathbf{z}_j + \text{const.} = -D_{\mathrm{KL}}\!\big(q_j\,\|\,\tilde{p}_j\big) + \text{const.},
\end{aligned}$$
where we defined the normalized density $\tilde{p}_j(\mathbf{z}_j) \propto \exp\big(\mathbb{E}_{q_{\setminus j}}[\ln p(\mathcal{D},\mathbf{z})]\big)$. By Gibbs' inequality, the unique maximizer over $q_j$ is:
$$\ln q_j^*(\mathbf{z}_j) = \mathbb{E}_{i\ne j}\!\big[\ln p(\mathcal{D},\mathbf{z})\big] + \text{const.}$$
Cycling through $j = 1,\dots,J$ yields **Coordinate Ascent Variational Inference (CAVI)**, guaranteed to increase the ELBO at every step (and reaching a local optimum). *(See Ch. 10 §10.2 for CAVI applied to the discrete 2D Ising model.)*

---

### 12.2.3 Forward vs. Reverse KL Asymmetry

Using the exact same factorized family $q(\mathbf{z}) = \prod_{j=1}^J q_j(\mathbf{z}_j)$, compare minimizing reverse KL vs. forward KL:

1. **Correlated 2D Gaussian Target.** Let $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ with precision $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$.
   - **Reverse KL ($D_{\mathrm{KL}}(q\|p)$, MF-VB):** By CAVI, $\ln q_1^*(z_1) = -\frac{1}{2}\Lambda_{11}z_1^2 + \text{const.}$, so $q_1^*(z_1) = \mathcal{N}(0, \Lambda_{11}^{-1})$. For $\Sigma_{11}=\Sigma_{22}=1$ and correlation $\rho$, $\Lambda_{11} = (1-\rho^2)^{-1}$, giving marginal variance **$1 - \rho^2 < 1$** — **MF-VB locks onto the narrow conditional width and systematically underestimates marginal variance!**
   - **Forward KL ($D_{\mathrm{KL}}(p\|q)$, moment matching):** Minimizing $-\sum_j \mathbb{E}_p[\ln q_j(z_j)]$ sets each factor to the exact marginal: $q_j^*(z_j) = p(z_j) = \mathcal{N}(0, \Sigma_{jj}) = \mathcal{N}(0, 1)$, which **covers all of $p$'s mass** but spills density into empty diagonal corners.

2. **Multimodal Target (`comp0171` Week 5).**
   - **Reverse KL** is **mode-seeking**: a unimodal Gaussian $q$ collapses onto a *single* mode to avoid the huge penalty where $q(\mathbf{z})>0$ and $p(\mathbf{z})\approx 0$.
   - **Forward KL** is **mean-seeking / mass-covering**: a unimodal $q$ stretches across *all* modes, potentially placing its peak in a zero-density valley between them.

3. **Posterior Approximation vs. Importance-Sampling Proposal.**
   - As an **approximate posterior** for making point decisions on a single mode (or when averaging modes produces invalid parameters, e.g. mixture centroids), reverse KL is often preferred because it avoids nonsense regions.
   - As an **importance-sampling proposal** $q(\mathbf{z})$ for weights $w = p(\mathbf{z})/q(\mathbf{z})$, **forward KL** is vastly superior: a mode-seeking proposal misses modes and puts near-zero density in $p$'s tails, causing catastrophic infinite-variance importance weights!

---

### Worked Example 12.3 — Correlated Gaussian KL Asymmetry & 1D Normal–Gamma CAVI

#### Part A: Bivariate Gaussian ($\Sigma_{11}=\Sigma_{22}=1$, $\rho = 0.9$)
Exact precision diagonal: $\Lambda_{11} = \Lambda_{22} = \frac{1}{1-\rho^2} = \frac{1}{0.19} \approx 5.263158$.
- **Reverse KL MF optimum:** $q_{\mathrm{rev}}(\mathbf{z}) = \mathcal{N}(\mathbf{0}, 0.19\,\mathbf{I}_2)$, variance $0.19$ (**$5.26\times$ too narrow**; std $0.435890$ vs. true $1.0$).
- **Forward KL MF optimum:** $q_{\mathrm{fwd}}(\mathbf{z}) = \mathcal{N}(\mathbf{0}, 1.0\,\mathbf{I}_2)$, exact marginal variance $1.0$.
- **Exact divergences (verified in pure Python):**
  - $D_{\mathrm{KL}}(q_{\mathrm{rev}}\|p) = D_{\mathrm{KL}}(p\|q_{\mathrm{fwd}}) = -\frac{1}{2}\ln(1-\rho^2) = -\frac{1}{2}\ln(0.19) \approx 0.830366\text{ nats}$.
  - Cross-divergences: $D_{\mathrm{KL}}(q_{\mathrm{fwd}}\|p) = D_{\mathrm{KL}}(p\|q_{\mathrm{rev}}) = \frac{\rho^2}{1-\rho^2} + \frac{1}{2}\ln(1-\rho^2) \approx 3.432792\text{ nats}$.

#### Part B: 1D Normal–Gamma CAVI (`comp0171` Week 5)
Model: $\mu \sim \mathcal{N}(0, 1)$ (precision $\lambda_0 = 1$), $\tau \sim \mathrm{Gamma}(a_0=2, b_0=2)$ (shape–rate), and $x_n\mid\mu,\tau \sim \mathcal{N}(\mu, \tau^{-1})$. Mean-field ansatz: $q(\mu,\tau) = q(\mu)q(\tau)$.

1. **Optimal $q^*(\mu)$:** Collecting quadratic terms in $\mu$:
   $$\ln q^*(\mu) = -\frac{1}{2}\big(\lambda_0 + N\mathbb{E}_q[\tau]\big)\mu^2 + \Big(\lambda_0\mu_0 + \mathbb{E}_q[\tau]\sum_{n=1}^N x_n\Big)\mu + \text{const.}$$
   Hence $q^*(\mu) = \mathcal{N}(m, s^2)$ with $s^2 = (\lambda_0 + N\mathbb{E}_q[\tau])^{-1}$ and $m = s^2(\lambda_0\mu_0 + \mathbb{E}_q[\tau]\sum_n x_n)$.
2. **Optimal $q^*(\tau)$:** Collecting terms in $\tau$:
   $$\ln q^*(\tau) = \left(a_0 + \frac{N}{2} - 1\right)\ln\tau - \left(b_0 + \frac{1}{2}\sum_{n=1}^N \mathbb{E}_q[(x_n-\mu)^2]\right)\tau + \text{const.}$$
   Hence $q^*(\tau) = \mathrm{Gamma}(a, b)$ with **fixed** shape $a = a_0 + N/2$ and updated rate $b = b_0 + \frac{1}{2}\big(\sum_n x_n^2 - 2m\sum_n x_n + N(m^2+s^2)\big)$, giving $\mathbb{E}_q[\tau] = a/b$.
3. **Numerical trace on $\mathcal{D} = \{1.2, 0.8, 1.5, 1.1, 0.9\}$** ($N=5$, $\sum x_n = 5.50$, $\sum x_n^2 = 6.35$, fixed $a = 4.50$, initial $b^{(0)} = 2.0$):

| Iteration | $m$ | $s^2$ | $b$ | $\mathbb{E}_q[\tau] = a/b$ | ELBO (nats) |
|---:|---:|---:|---:|---:|---:|
| 1 | $1.010204$ | $0.081633$ | $2.374240$ | $1.895343$ | $-5.949545$ |
| 2 | $0.995005$ | $0.095450$ | $2.416184$ | $1.862441$ | $-5.941835$ |
| 3 | $0.993330$ | $0.096972$ | $2.420877$ | $1.858830$ | $-5.941749$ |
| 4 | $0.993143$ | $0.097143$ | $2.421402$ | $1.858427$ | $-5.941748$ |
| 14 (conv.) | $0.993120$ | $0.097164$ | $2.421468$ | $1.858377$ | $-5.941748$ |

The ELBO rises monotonically at every step and converges to $<10^{-12}$ in 14 iterations.

---

### 12.2.4 Black-Box VI Gradient Estimators: Score-Function vs. Reparameterization

For general non-conjugate models, CAVI integrals are intractable. Instead, parameterize $q_{\boldsymbol{\psi}}(\mathbf{z})$ and optimize the ELBO $\mathcal{L}(\boldsymbol{\psi}) = \mathbb{E}_{q_{\boldsymbol{\psi}}(\mathbf{z})}[f(\mathbf{z}, \boldsymbol{\psi})]$ via stochastic gradient ascent, where $f(\mathbf{z},\boldsymbol{\psi}) = \ln p(\mathcal{D},\mathbf{z}) - \ln q_{\boldsymbol{\psi}}(\mathbf{z})$.

#### Estimator 1: Score-Function / REINFORCE Estimator (Ranganath et al., 2014)
First prove the **zero-mean score identity** (assuming regularity to exchange $\nabla$ and $\int$):
$$\mathbb{E}_{q_{\boldsymbol{\psi}}}[\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}(\mathbf{z})] = \int q_{\boldsymbol{\psi}}(\mathbf{z})\frac{\nabla_{\boldsymbol{\psi}} q_{\boldsymbol{\psi}}(\mathbf{z})}{q_{\boldsymbol{\psi}}(\mathbf{z})}\,d\mathbf{z} = \nabla_{\boldsymbol{\psi}}\int q_{\boldsymbol{\psi}}(\mathbf{z})\,d\mathbf{z} = \nabla_{\boldsymbol{\psi}}(1) = \mathbf{0}.$$
Differentiating the expectation using the product rule and the log-derivative trick $\nabla_{\boldsymbol{\psi}} q_{\boldsymbol{\psi}} = q_{\boldsymbol{\psi}}\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}$:
$$\begin{aligned}
\nabla_{\boldsymbol{\psi}}\mathbb{E}_{q_{\boldsymbol{\psi}}}[f(\mathbf{z},\boldsymbol{\psi})] &= \int \big[f(\mathbf{z},\boldsymbol{\psi})\nabla_{\boldsymbol{\psi}} q_{\boldsymbol{\psi}}(\mathbf{z}) + q_{\boldsymbol{\psi}}(\mathbf{z})\nabla_{\boldsymbol{\psi}} f(\mathbf{z},\boldsymbol{\psi})\big]\,d\mathbf{z} \\
&= \mathbb{E}_{q_{\boldsymbol{\psi}}}\!\big[f(\mathbf{z},\boldsymbol{\psi})\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}(\mathbf{z}) + \nabla_{\boldsymbol{\psi}} f(\mathbf{z},\boldsymbol{\psi})\big].
\end{aligned}$$
For the ELBO specifically, $\nabla_{\boldsymbol{\psi}} f(\mathbf{z},\boldsymbol{\psi}) = -\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}(\mathbf{z})$, whose expectation vanishes identically by the zero-mean score identity! Hence:
$$\nabla_{\boldsymbol{\psi}}\mathcal{L}(\boldsymbol{\psi}) = \mathbb{E}_{q_{\boldsymbol{\psi}}}\!\left[\big(\ln p(\mathcal{D},\mathbf{z}) - \ln q_{\boldsymbol{\psi}}(\mathbf{z})\big)\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}(\mathbf{z})\right] \approx \frac{1}{L}\sum_{\ell=1}^L \big(\ln p(\mathcal{D},\mathbf{z}^{(\ell)}) - \ln q_{\boldsymbol{\psi}}(\mathbf{z}^{(\ell)})\big)\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}(\mathbf{z}^{(\ell)}).$$

- **Pros:** Works for **any** distribution $q_{\boldsymbol{\psi}}$ (continuous or **discrete**!) and never requires $\nabla_{\mathbf{z}}\ln p(\mathcal{D},\mathbf{z})$.
- **Cons:** Ignores all gradient geometry of the target $\nabla_{\mathbf{z}} f$, typically producing **very high variance**.
- **Variance Reduction via Control-Variate Baseline:** For any constant $b$ independent of $\mathbf{z}$, subtracting $b$ leaves the expectation unchanged because $\mathbb{E}_{q_{\boldsymbol{\psi}}}[b\,\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}(\mathbf{z})] = \mathbf{0}$. Minimizing $\mathrm{Var}[(f(\mathbf{z})-b)s(\mathbf{z})]$ w.r.t. $b$ (for scalar score $s(\mathbf{z}) = \partial_\psi\ln q_\psi(\mathbf{z})$) gives the optimal baseline:
  $$b^* = \frac{\mathbb{E}_q[f(\mathbf{z})\,s(\mathbf{z})^2]}{\mathbb{E}_q[s(\mathbf{z})^2]}.$$

*(Erratum note: `comp0171` Week 5 p. 40 mistakenly writes $\frac{1}{L}\sum \frac{\partial}{\partial\theta}(f(z^{(\ell)},\theta)\ln p(z^{(\ell)}\mid\theta))$, which pulls $\frac{\partial}{\partial\theta}$ outside the product and breaks the estimator; the exact unbiased form is $\frac{1}{L}\sum\big[\frac{\partial f}{\partial\theta}(z^{(\ell)},\theta) + f(z^{(\ell)},\theta)\frac{\partial}{\partial\theta}\ln p(z^{(\ell)}\mid\theta)\big]$.)*

#### Estimator 2: Pathwise / Reparameterization Trick
Suppose sampling $\mathbf{z} \sim q_{\boldsymbol{\psi}}(\mathbf{z})$ can be expressed as a **deterministic, differentiable** transformation $\mathbf{z} = r(\boldsymbol{\psi}, \boldsymbol{\epsilon})$ of parameter-free base noise $\boldsymbol{\epsilon} \sim p(\boldsymbol{\epsilon})$. For a multivariate Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$:
$$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D), \qquad \mathbf{z} = r(\boldsymbol{\mu}, \boldsymbol{\Sigma}, \boldsymbol{\epsilon}) = \boldsymbol{\mu} + \boldsymbol{\Sigma}^{1/2}\boldsymbol{\epsilon},$$
where $\boldsymbol{\Sigma}^{1/2}$ is a Cholesky factor (or $\boldsymbol{\sigma}\odot\boldsymbol{\epsilon}$ for diagonal $\boldsymbol{\Sigma} = \mathrm{diag}(\boldsymbol{\sigma}^2)$). Because the sampling distribution $p(\boldsymbol{\epsilon})$ no longer depends on $\boldsymbol{\psi}$, the gradient passes straight inside the expectation (using `.rsample()` in PyTorch, never `.sample()`):
$$\nabla_{\boldsymbol{\psi}}\mathbb{E}_{q_{\boldsymbol{\psi}}}[f(\mathbf{z},\boldsymbol{\psi})] = \nabla_{\boldsymbol{\psi}}\mathbb{E}_{p(\boldsymbol{\epsilon})}\!\big[f(r(\boldsymbol{\psi},\boldsymbol{\epsilon}), \boldsymbol{\psi})\big] = \mathbb{E}_{p(\boldsymbol{\epsilon})}\!\left[\nabla_{\boldsymbol{\psi}} f\big(r(\boldsymbol{\psi},\boldsymbol{\epsilon}), \boldsymbol{\psi}\big)\right].$$
By chaining directly through $\nabla_{\mathbf{z}} \ln p(\mathcal{D},\mathbf{z})$, pathwise gradients exploit target curvature and achieve **orders-of-magnitude lower variance** (often stable with $L = 1$ sample per minibatch!). When optimizing the ELBO, **Sticking-the-Landing** (Roeder et al., 2017) further stops gradients through the outer $\boldsymbol{\psi}$ inside $\ln q_{\boldsymbol{\psi}}(r(\boldsymbol{\psi},\boldsymbol{\epsilon}))$ (valid since $\mathbb{E}_q[\nabla_{\boldsymbol{\psi}}\ln q_{\boldsymbol{\psi}}] = \mathbf{0}$), driving estimator variance to zero when $q_{\boldsymbol{\psi}} = p$.

**Unconstrained Covariance Parameterizations.** To run unconstrained SGD/Adam on Gaussian variational parameters:
- **Diagonal:** $\sigma_d^2 = \exp(s_d)$ or $\sigma_d^2 = \mathrm{softplus}(s_d) = \ln(1 + e^{s_d})$ for unconstrained $s_d \in \mathbb{R}$.
- **Full covariance:** $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ (lower-triangular Cholesky with positive diagonal) or $\boldsymbol{\Sigma} = \mathbf{A}\mathbf{A}^\top + \mathrm{diag}(\boldsymbol{\sigma}^2)$ for unconstrained $\mathbf{A}\in\mathbb{R}^{D\times D}$.
- **Low-rank + diagonal:** rectangular $\mathbf{A}\in\mathbb{R}^{D\times K}$ ($K \ll D$) captures top posterior correlations in $O(DK)$ parameters instead of $O(D^2)$.

---

### Worked Example 12.4 — Analytic & MC Variance of Gradient Estimators

Let $J(\mu) = \mathbb{E}_{z\sim\mathcal{N}(\mu,\sigma^2)}[z^2] = \mu^2 + \sigma^2$, so the exact derivative is $J'(\mu) = 2\mu$. Writing $z = \mu + \sigma\epsilon$ with $\epsilon\sim\mathcal{N}(0,1)$ (using $\mathbb{E}[\epsilon^2]=1, \mathbb{E}[\epsilon^4]=3, \mathbb{E}[\epsilon^6]=15$) and score $s(z) = \epsilon/\sigma$:

1. **Raw REINFORCE** $g_{\mathrm{SF}} = z^2 \frac{\epsilon}{\sigma} = \frac{\mu^2}{\sigma}\epsilon + 2\mu\epsilon^2 + \sigma\epsilon^3$:
   $$\mathbb{E}[g_{\mathrm{SF}}^2] = \frac{\mu^4}{\sigma^2} + 18\mu^2 + 15\sigma^2 \implies \mathrm{Var}[g_{\mathrm{SF}}] = \frac{\mu^4}{\sigma^2} + 14\mu^2 + 15\sigma^2.$$
2. **Optimal-baseline REINFORCE:** $b^* = \frac{\mathbb{E}[(\mu+\sigma\epsilon)^2\epsilon^2/\sigma^2]}{1/\sigma^2} = \mu^2 + 3\sigma^2$, yielding $g_{\mathrm{SF},b} = -3\sigma\epsilon + 2\mu\epsilon^2 + \sigma\epsilon^3$ and
   $$\mathrm{Var}[g_{\mathrm{SF},b}] = 8\mu^2 + 6\sigma^2.$$
3. **Reparameterization** $g_{\mathrm{RP}} = 2(\mu + \sigma\epsilon)$:
   $$\mathrm{Var}[g_{\mathrm{RP}}] = 4\sigma^2 \quad\text{(independent of $\mu$!)}.$$

Evaluating at $\mu = 3, \sigma = 1$ (exact $J'(\mu) = 6.0$, $b^* = 12.0$; $10^5$ pure-Python MC draws):

| Estimator | Analytic Mean | MC Mean | Analytic Variance | MC Variance | Reduction vs. Raw SF |
|---|---:|---:|---:|---:|---:|
| Raw REINFORCE | $6.0$ | $6.0616$ | $222.00$ | $225.65$ | $1.0\times$ |
| REINFORCE + $b^*=12$ | $6.0$ | $6.0345$ | $78.00$ | $79.54$ | $2.85\times$ |
| Reparameterization | $6.0$ | $6.0045$ | **$4.00$** | **$4.02$** | **$55.5\times$** |

---

### 12.2.5 Handling Discrete Latent Variables

For discrete latents (e.g., $z \sim \mathrm{Bernoulli}(\theta)$), inverse-CDF reparameterization exists — $\epsilon \sim \mathcal{U}(0,1)$, $r(\theta,\epsilon) = \mathbb{I}[\epsilon \le \theta]$ — but fails for gradient descent because $\frac{\partial r}{\partial\theta} = 0$ almost everywhere and is undefined at $\epsilon = \theta$. Three practical remedies exist:

1. **Score-Function / REINFORCE:** Remains unbiased for arbitrary finite or countably infinite discrete support ($z \in \mathbb{Z}, \mathbb{N}$), provided $f(z,\theta)$ is differentiable w.r.t. $\theta$ (use baselines/control variates to manage variance).
2. **Explicit Marginalization (Rao–Blackwellization / Stan style):** If $\mathbf{z}_d$ has small finite support while $\mathbf{z}_c$ is continuous, sum out $\mathbf{z}_d$ analytically first:
   $$\ln p(\mathcal{D}, \mathbf{z}_c) = \ln\sum_{\mathbf{z}_d} p(\mathcal{D}, \mathbf{z}_c, \mathbf{z}_d).$$
   Then optimize a reparameterized ELBO solely over $q_{\boldsymbol{\psi}}(\mathbf{z}_c)$. Afterward, discrete posteriors are recovered via
   $$p(\mathbf{z}_d = k\mid\mathcal{D}) = \int p(\mathbf{z}_d = k\mid\mathbf{z}_c,\mathcal{D})\,p(\mathbf{z}_c\mid\mathcal{D})\,d\mathbf{z}_c \approx \int p(\mathbf{z}_d = k\mid\mathbf{z}_c,\mathcal{D})\,q_{\boldsymbol{\psi}}(\mathbf{z}_c)\,d\mathbf{z}_c.$$
   *(Erratum note: `comp0171` Week 5 p. 44 writes $\frac{1}{C}\int p(\mathbf{z}_d=k,\mathbf{z}_c,\mathcal{D})q_{\boldsymbol{\psi}}(\mathbf{z}_c)\,d\mathbf{z}_c$, which improperly multiplies the joint by $q_{\boldsymbol{\psi}}$ — double-counting the prior/likelihood on $\mathbf{z}_c$; the exact normalized conditional $p(\mathbf{z}_d=k\mid\mathbf{z}_c,\mathcal{D}) = p(\mathbf{z}_d=k,\mathbf{z}_c,\mathcal{D})/\sum_{k'} p(\mathbf{z}_d=k',\mathbf{z}_c,\mathcal{D})$ must appear inside the expectation under $q_{\boldsymbol{\psi}}$!)*
3. **Continuous Relaxations** *(pointer)*: Replace discrete one-hot draws with low-temperature Gumbel–Softmax / Concrete relaxations during training when exact summation is exponentially expensive.

---

## `12.3` Expectation Propagation (EP)

Mean-field VI minimizes the **global reverse KL** $D_{\mathrm{KL}}(q\|p)$, which underestimates variance and cannot evaluate expectations under an intractable $p$. **Expectation Propagation (EP; Minka, 2001)** flips the divergence to **local forward KL** $D_{\mathrm{KL}}(\hat{p}_i\|q)$ — one factor at a time!

### 12.3.1 General Exponential-Family EP Framework

Suppose the target posterior factorizes into $M$ terms:
$$p(\mathbf{w}\mid\mathcal{D}) = \frac{1}{Z}\prod_{i=1}^M f_i(\mathbf{w}).$$
EP approximates each intractable factor $f_i(\mathbf{w})$ by a tractable **site approximation** $\tilde{f}_i(\mathbf{w})$ inside a minimal exponential family $\mathcal{Q}$ (e.g., Gaussians with sufficient statistics $\mathbf{T}(\mathbf{w}) = (\mathbf{w}, \mathbf{w}\mathbf{w}^\top)$):
$$q(\mathbf{w}) = \frac{1}{Z_q}\prod_{i=1}^M \tilde{f}_i(\mathbf{w}) \in \mathcal{Q}.$$

**Why Forward KL Equals Moment Matching.** For any density $\hat{p}(\mathbf{w})$ and exponential family $q(\mathbf{w}) = h(\mathbf{w})\exp(\boldsymbol{\eta}^\top\mathbf{T}(\mathbf{w}) - A(\boldsymbol{\eta}))$:
$$\nabla_{\boldsymbol{\eta}} D_{\mathrm{KL}}(\hat{p}\|q) = \nabla_{\boldsymbol{\eta}}\big(A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\mathbb{E}_{\hat{p}}[\mathbf{T}(\mathbf{w})]\big) = \mathbb{E}_q[\mathbf{T}(\mathbf{w})] - \mathbb{E}_{\hat{p}}[\mathbf{T}(\mathbf{w})] = \mathbf{0}.$$
Thus the unique minimizer satisfies **$\mathbb{E}_{q^{\mathrm{new}}}[\mathbf{T}(\mathbf{w})] = \mathbb{E}_{\hat{p}}[\mathbf{T}(\mathbf{w})]$** — matching expected sufficient statistics (mean and variance for Gaussians).

**The 4-Step EP Refinement Loop** (iterated over factors $i = 1, \dots, M$ until convergence):
1. **Cavity distribution** (remove current site $i$ from global $q$):
   $$q^{\setminus i}(\mathbf{w}) \propto \frac{q(\mathbf{w})}{\tilde{f}_i(\mathbf{w})}.$$
2. **Tilted distribution** (re-insert the *exact* factor $f_i$):
   $$\hat{p}_i(\mathbf{w}) = \frac{1}{Z_i}\,f_i(\mathbf{w})\,q^{\setminus i}(\mathbf{w}), \qquad Z_i = \int f_i(\mathbf{w})\,q^{\setminus i}(\mathbf{w})\,d\mathbf{w}.$$
3. **Moment matching (projection):** Find $q^{\mathrm{new}} = \arg\min_{q\in\mathcal{Q}} D_{\mathrm{KL}}(\hat{p}_i\|q)$ by matching $\mathbb{E}_{q^{\mathrm{new}}}[\mathbf{T}(\mathbf{w})] = \mathbb{E}_{\hat{p}_i}[\mathbf{T}(\mathbf{w})]$.
4. **Site update** (divide out cavity, optionally damped in natural parameters with $\gamma_{\mathrm{damp}}\in(0,1]$):
   $$\tilde{f}_i^{\mathrm{new}}(\mathbf{w}) \propto \frac{q^{\mathrm{new}}(\mathbf{w})}{q^{\setminus i}(\mathbf{w})}.$$

**Approximate Marginal Likelihood.** Tracking the local normalizers $Z_i$ yields a direct EP log-evidence estimate:
$$\ln\hat{Z}_{\mathrm{EP}} = \ln Z_q + \sum_{i=1}^M \ln\frac{Z_i}{\tilde{Z}_i}.$$

**Caveats.** Unlike VI, EP has **no guaranteed monotone objective** — iterations may oscillate or fail to converge, and dividing out $q^{\setminus i}$ can produce **negative site precisions** ($\Delta\tau_i < 0$). In practice, damping $\boldsymbol{\eta}_i \leftarrow (1-\gamma_{\mathrm{damp}})\boldsymbol{\eta}_i^{\mathrm{old}} + \gamma_{\mathrm{damp}}\boldsymbol{\eta}_i^{\mathrm{new}}$ and skipping/rejecting invalid updates stabilize convergence.

---

### 12.3.2 TrueSkill Probit Model & Exact 6-Step EP Algorithm

Recall the TrueSkill rating factor graph from Ch. 10 (`MLMI/4F13/03`): each player $i\in\{1,\dots,P\}$ has skill $w_i \sim \mathcal{N}(\mu_0, \sigma_0^2)$ (natural params $\tau_0 = \sigma_0^{-2}, r_0 = \tau_0\mu_0$). In game $g\in\{1,\dots,G\}$ between player $I_g$ (winner, $y_g=+1$) and player $J_g$ (loser, $y_g=-1$):
$$s_g = w_{I_g} - w_{J_g}, \qquad t_g = s_g + n_g,\quad n_g \sim \mathcal{N}(0, 1), \qquad y_g = \mathrm{sign}(t_g).$$
*(Here the performance variance is set to $1$; generalize by replacing $1$ with $\beta_{\mathrm{perf}}^2$ throughout. Note `MLMI/4F13/03` Cell 1 has a typo writing "Player 1 wins" for both $y=+1$ and $y=-1$.)*

**Exact Single-Game Likelihood & Evidence.** Integrating out $t_g$ gives the probit likelihood $p(y_g\mid w_{I_g}, w_{J_g}) = \Phi(y_g(w_{I_g}-w_{J_g}))$. Under independent priors $w_i\sim\mathcal{N}(\mu_i,\sigma_i^2)$, $t_g \sim \mathcal{N}(\mu_{I_g}-\mu_{J_g},\; 1+\sigma_{I_g}^2+\sigma_{J_g}^2)$, so the exact normalizing constant (win probability) is:
$$p(y_g) = \Phi\!\left(\frac{y_g(\mu_{I_g}-\mu_{J_g})}{\sqrt{1+\sigma_{I_g}^2+\sigma_{J_g}^2}}\right).$$

*(Note on Gibbs sampling in `MLMI/4F13/03` Cell 4: full Gibbs sampling is covered in Ch. 13; when referencing its conditional precision/mean formulas, note that the source omits the minus sign before the off-diagonal sum and uses `+` instead of `-` for the loser's term in $\tilde{\mu}_i$, which must be $\tilde{\mu}_i = \sum_{g=1}^G t_g\big(\delta(i-I_g) - \delta(i-J_g)\big)$.)*

**6-Step TrueSkill EP Algorithm** (oriented so $I_g$ is the **winner** and $J_g$ is the **loser**, i.e. $y_g = +1$; simply swap indices if $y_g = -1$). Define the game factor $h_g(w_{I_g}, w_{J_g}, t_g) = \mathcal{N}(t_g\mid w_{I_g}-w_{J_g}, 1)$ and indicator factor $\mathbb{I}[t_g > 0]$. Maintain incoming game-to-skill messages $m_{h_g\to w_i}(w_i) = \mathcal{N}(w_i\mid \tau_{h_g\to w_i}, r_{h_g\to w_i})$ in canonical natural parameters $(\tau, r) = (v^{-1}, v^{-1}\mu)$.

- **Step 0 — Initialize** all incoming game-to-skill messages to flat (uninformative) Gaussians:
  $$r^{(0)}_{h_g\to w_i} = 0, \qquad \tau^{(0)}_{h_g\to w_i} = 0 \qquad \forall\, g, i.$$
  *(Erratum note: `MLMI/4F13/03` Cell 6 writes $\mu^{\tau=0}_{h_g\to w_i}=0$ instead of precision $\lambda^{\tau=0}=0$ [our $\tau^{(0)}=0$], which would erroneously set variance to $0$ instead of $\infty$!)*

Repeat for each game $g = 1,\dots,G$ until convergence:

- **Step 1 — Update skill marginals** $q(w_i)$ (natural params, add all incoming site messages):
  $$\tau_i = \tau_0 + \sum_{g':\,i\in\{I_{g'},J_{g'}\}} \tau_{h_{g'}\to w_i}, \qquad r_i = r_0 + \sum_{g':\,i\in\{I_{g'},J_{g'}\}} r_{h_{g'}\to w_i}.$$
- **Step 2 — Skill-to-game (cavity) messages** $m_{w_i\to h_g}(w_i)$ for $i \in \{I_g, J_g\}$:
  $$\tau_{w_i\to h_g} = \tau_i - \tau_{h_g\to w_i}, \qquad r_{w_i\to h_g} = r_i - r_{h_g\to w_i}.$$
  Convert to moment params: $v_{w_i\to h_g} = \tau_{w_i\to h_g}^{-1}$, $\mu_{w_i\to h_g} = r_{w_i\to h_g}/\tau_{w_i\to h_g}$.
- **Step 3 — Game-to-performance message** $m_{h_g\to t_g}(t_g)$ (from $t_g = w_{I_g} - w_{J_g} + n_g$):
  $$v_{h_g\to t_g} = 1 + v_{w_{I_g}\to h_g} + v_{w_{J_g}\to h_g}, \qquad \mu_{h_g\to t_g} = \mu_{w_{I_g}\to h_g} - \mu_{w_{J_g}\to h_g}.$$
  Set $\sigma_{h_g\to t_g} = \sqrt{v_{h_g\to t_g}}$, $\tau_{h_g\to t_g} = 1/v_{h_g\to t_g}$, and $r_{h_g\to t_g} = \mu_{h_g\to t_g}/v_{h_g\to t_g}$.
- **Step 4 — Moment-match truncated performance marginal** $q(t_g) \approx \mathcal{N}(\tilde{\mu}_g, \tilde{v}_g)$ matching $\mathcal{N}(t_g\mid\mu_{h_g\to t_g}, v_{h_g\to t_g})\,\mathbb{I}[t_g > 0]$ (from §12.0.3):
  $$z_g = \frac{\mu_{h_g\to t_g}}{\sigma_{h_g\to t_g}}, \qquad \tilde{\mu}_g = \mu_{h_g\to t_g} + \sigma_{h_g\to t_g}\,\Psi(z_g), \qquad \tilde{v}_g = v_{h_g\to t_g}\big(1 - \Lambda_{\mathrm{IMR}}(z_g)\big).$$
  Convert to natural params: $\tilde{\tau}_g = 1/\tilde{v}_g$, $\tilde{r}_g = \tilde{\mu}_g/\tilde{v}_g$.
- **Step 5 — Performance-to-game message** $m_{t_g\to h_g}(t_g)$ (divide out incoming message):
  $$\tau_{t_g\to h_g} = \tilde{\tau}_g - \tau_{h_g\to t_g}, \qquad r_{t_g\to h_g} = \tilde{r}_g - r_{h_g\to t_g}.$$
  Convert to moment params: $v_{t_g\to h_g} = 1/\tau_{t_g\to h_g}$, $\mu_{t_g\to h_g} = r_{t_g\to h_g}/\tau_{t_g\to h_g}$.
  *(Note: because $0 < \Lambda_{\mathrm{IMR}}(z_g) < 1$, we have $\tilde{v}_g < v_{h_g\to t_g}$, so $\tau_{t_g\to h_g} > 0$ strictly!)*
- **Step 6 — Game-to-skill messages** (rearranging $t_g = w_{I_g} - w_{J_g} + n_g$ gives $w_{I_g} = w_{J_g} + t_g - n_g$ and $w_{J_g} = w_{I_g} - t_g + n_g$):
  - **Winner ($I_g$):**
    $$v^{\mathrm{new}}_{h_g\to w_{I_g}} = 1 + v_{t_g\to h_g} + v_{w_{J_g}\to h_g}, \qquad \mu^{\mathrm{new}}_{h_g\to w_{I_g}} = \mu_{w_{J_g}\to h_g} + \mu_{t_g\to h_g}.$$
  - **Loser ($J_g$):**
    $$v^{\mathrm{new}}_{h_g\to w_{J_g}} = 1 + v_{t_g\to h_g} + v_{w_{I_g}\to h_g}, \qquad \mu^{\mathrm{new}}_{h_g\to w_{J_g}} = \mu_{w_{I_g}\to h_g} - \mu_{t_g\to h_g}.$$
  Store $\tau^{\mathrm{new}}_{h_g\to w_i} = 1/v^{\mathrm{new}}_{h_g\to w_i}$ and $r^{\mathrm{new}}_{h_g\to w_i} = \mu^{\mathrm{new}}_{h_g\to w_i}/v^{\mathrm{new}}_{h_g\to w_i}$.

> **Critical Erratum Caught (`MLMI/4F13/03` Cell 6, Step 6):** The upstream notebook writes $\mu^{\tau+1}_{h_g\to w_{J_g}} = \mu^\tau_{w_{I_g}\to h_g} \mathbf{+} \mu^{\tau+1}_{t_g\to h_g}$ — a fatal sign error! Because $t_g = w_{I_g} - w_{J_g} + n_g$, solving for the loser gives $w_{J_g} = w_{I_g} - t_g + n_g$, which **must** have a **minus** sign. Leaving `+` pushes the losing player's rating *upward*!

---

### Worked Example 12.5 — 1-Game Exactness Check, Sign-Bug Demo & 3-Player Tournament

#### Part A: Single Game ($w_1, w_2 \sim \mathcal{N}(0, 1)$, Player 1 beats Player 2)
Priors: $\tau_0 = 1, r_0 = 0$.
- **Steps 1–2:** $v_{w_1\to h} = v_{w_2\to h} = 1$, $\mu_{w_1\to h} = \mu_{w_2\to h} = 0$.
- **Step 3:** $v_{h\to t} = 1 + 1 + 1 = 3$, $\sigma_{h\to t} = \sqrt{3}$, $\mu_{h\to t} = 0$, $z = 0$.
- **Step 4:** $\Psi(0) = \sqrt{2/\pi} \approx 0.797885$, $\Lambda_{\mathrm{IMR}}(0) = 2/\pi \approx 0.636620$. Thus:
  $$\tilde{\mu} = \sqrt{\frac{6}{\pi}} \approx 1.381977, \qquad \tilde{v} = 3\!\left(1 - \frac{2}{\pi}\right) \approx 1.090141.$$
- **Step 5:** $\tau_{t\to h} = \frac{1}{3(1-2/\pi)} - \frac{1}{3} = \frac{2}{3(\pi-2)} \approx 0.583979$, $v_{t\to h} = \frac{3(\pi-2)}{2} \approx 1.712389$, and $\mu_{t\to h} = \frac{\tilde{\mu}/\tilde{v}}{\tau_{t\to h}} = \frac{\sqrt{6/\pi}}{2/\pi} = \sqrt{\frac{3\pi}{2}} \approx 2.170804$.
- **Step 6:**
  $$v_{h\to w_1} = v_{h\to w_2} = 1 + \frac{3(\pi-2)}{2} + 1 = \frac{3\pi - 2}{2} \approx 3.712389, \qquad \mu_{h\to w_1} = +\sqrt{\frac{3\pi}{2}}, \quad \mu_{h\to w_2} = -\sqrt{\frac{3\pi}{2}}.$$
- **Final Marginals** (exact after 1 sweep; verified against 2D Simpson quadrature of $\mathcal{N}(w_1)\mathcal{N}(w_2)\Phi(w_1-w_2)/0.5$ to `< 1e-9`):
  - **Mean:** $\mu_1 = +\sqrt{\frac{2}{3\pi}} \approx +0.460659$, $\mu_2 = -\sqrt{\frac{2}{3\pi}} \approx -0.460659$. *(2D quadrature: $\pm 0.460659$, $Z = 0.500000000$.)*
  - **Variance:** $v_1 = v_2 = 1 - \frac{2}{3\pi} \approx 0.787793$. *(2D quadrature: $0.787793$.)*
  - **Upstream `+` sign bug:** Falsely yields $\mu_1 = \mu_2 = +0.460659$ — pushing the loser *up* identically to the winner!

*(Why is 1-game EP exact on marginal means and variances? Because $w_1+w_2$ and $w_1-w_2$ are independent Gaussian linear combinations, and the observation only truncates $t = w_1 - w_2 + n$, so matching the exact 1st and 2nd moments of $t$ recovers the exact 1st and 2nd marginal moments of both $w_1$ and $w_2$.)*

#### Part B: 3-Player Tournament ($1 > 2,\; 2 > 3,\; 1 > 3$; Priors $\mathcal{N}(0, 1)$)
Running 6-step EP converges in 15 sweeps ($\max\Delta < 2.84\times 10^{-14}$):

| Player | Posterior Mean $\mu_i$ | Posterior Var $v_i$ | Std $\sqrt{v_i}$ |
|---|---:|---:|---:|
| Player 1 (2 wins, 0 losses) | $+0.761868$ | $0.657819$ | $0.811060$ |
| Player 2 (1 win, 1 loss) | $0.000000$ | $0.620430$ | $0.787674$ |
| Player 3 (0 wins, 2 losses) | $-0.761868$ | $0.657819$ | $0.811060$ |

Predictive win probabilities via $P(w_i > w_j\mid\mathcal{D}) = \Phi\big((\mu_i-\mu_j)/\sqrt{1+v_i+v_j}\big)$:
$P(1>2) = P(2>3) = 0.693134$, and $P(1>3) = 0.841665$. Player 2 achieves the **smallest posterior variance** ($0.620430$) because beating Player 3 while losing to Player 1 brackets its skill tightly between the two extremes.

---

### 12.3.3 Unified Comparison: Laplace vs. VI vs. EP vs. MCMC

| Method | Criterion / Target | KL Direction | Variance Behavior | Multimodality | Evidence Estimate | Typical Bottleneck |
|---|---|---|---|---|---|---|
| **Laplace** | Local 2nd-order Taylor at MAP | Local curvature (neither global KL) | Exact at Gaussian; poor on skewed/heavy tails | Single mode | Closed-form $\ln\hat{p}_{\mathrm{Lap}}$ | $O(D^3)$ Hessian inverse |
| **MF-VB / BBVI** | Global ELBO maximization | Reverse $D_{\mathrm{KL}}(q\|p)$ | Systematically **underestimates** variance | Mode-seeking (1 mode) | Lower bound $\mathcal{L}\le\ln p(\mathcal{D})$ | Non-convex opt / grad variance |
| **EP** | Local factor moment matching | Local Forward $D_{\mathrm{KL}}(\hat{p}_i\|q)$ | Mass-covering / preserves marginal variance | Mean-seeking (broad) | $\ln\hat{Z}_{\mathrm{EP}}$ (often accurate) | Convergence / negative precision |
| **MCMC (Ch. 13)** | Exact target transition kernel | Asymptotically exact | Unbiased (modulo MC error) | Slow mixing across modes | Hard (needs IS/TI/bridge) | Autocorrelation / full-data cost |

---

## `12.4` Bayesian Deep Learning & Uncertainty Quantification

Standard deep neural networks trained by SGD maximize $\ln p(\mathcal{D}\mid\boldsymbol{\theta})$ (or a regularized MAP objective), producing a **single point estimate** $\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}$. Modern deep ReLU networks are notoriously **overconfident** both in-distribution (Guo et al., 2017) and arbitrarily far out-of-distribution (Kristiadi et al., 2020: because ReLU networks are piecewise affine, logits scale linearly as $\|a\mathbf{x}\|_2 \to \infty$, pushing softmax/sigmoid probabilities toward $1$ everywhere far from the data). They are also fragile to tiny **adversarial perturbations** (e.g., $\mathbf{x}' = \mathbf{x} + \epsilon\,\mathrm{sign}(\nabla_{\mathbf{x}} J(\boldsymbol{\theta}, \mathbf{x}, y))$).

Bayesian Deep Learning replaces the point estimate with a posterior predictive integral:
$$p(y\mid\mathbf{x}, \mathcal{D}) = \int p(y\mid\mathbf{x}, \boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid\mathcal{D})\,d\boldsymbol{\theta}.$$

### 12.4.1 Laplace Approximation for Deep Networks & Linearized Predictives

For a regression network $y_n \sim \mathcal{N}(f_{\boldsymbol{\theta}}(\mathbf{x}_n), \beta^{-1})$ with prior $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \alpha_0^{-1}\mathbf{I}_D)$, the MAP objective is standard L2-regularized MSE:
$$\ln p(\boldsymbol{\theta}\mid\mathcal{D}, \alpha_0, \beta) = -\frac{\alpha_0}{2}\|\boldsymbol{\theta}\|_2^2 - \frac{\beta}{2}\sum_{n=1}^N \big(f_{\boldsymbol{\theta}}(\mathbf{x}_n) - y_n\big)^2 + \text{const.}$$
Its exact negative Hessian is $\boldsymbol{\Lambda} = \alpha_0\mathbf{I}_D + \beta\mathbf{H}$ where $\mathbf{H} = \frac{1}{2}\nabla^2\sum_n (f_{\boldsymbol{\theta}}(\mathbf{x}_n)-y_n)^2 \approx \sum_{n=1}^N \mathbf{g}_n\mathbf{g}_n^\top$ (the Gauss–Newton outer product from §12.0.1, where $\mathbf{g}_n = \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}_n)\big|_{\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}}$). *(Note: `comp0171` Week 7 p. 29 drops the factor $\frac{1}{2}$ from $\mathbf{H}$, doubling the data term.)*

**Scaling the Hessian:**
- **Diagonal Laplace:** keep only $\mathrm{diag}(\boldsymbol{\Lambda})$ — $O(D)$ storage.
- **Block-diagonal / K-FAC:** Kronecker-factored layerwise curvature blocks.
- **Bayesian Last Layer (BLL):** keep hidden layers deterministic ($\hat{\mathbf{A}}, \hat{\mathbf{b}}$) and apply exact Bayesian linear regression (or Laplace/VI for classification) only to the final linear head $\mathbf{w}$. (Two-stage MLE+posterior vs. unified joint ELBO is analyzed in **Q8**.)

**Linearized (GLM) Laplace Predictive (Immer et al., 2020).** Surprisingly, sampling $\boldsymbol{\theta}^{(k)}\sim\mathcal{N}(\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}, \boldsymbol{\Lambda}^{-1})$ and plugging directly into the *nonlinear* network $f_{\boldsymbol{\theta}^{(k)}}(\mathbf{x})$ often causes **severe underfitting** (because GGN curvature is computed for a locally linear model!). Instead, linearize $f_{\boldsymbol{\theta}}(\mathbf{x}) \approx f_{\hat{\boldsymbol{\theta}}}(\mathbf{x}) + \mathbf{g}(\mathbf{x})^\top(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})$:
- **Regression:** Integrating exactly over $\boldsymbol{\theta}\sim\mathcal{N}(\hat{\boldsymbol{\theta}}, \boldsymbol{\Lambda}^{-1})$ gives the closed-form Gaussian predictive:
  $$p(y\mid\mathbf{x}, \mathcal{D}) \approx \mathcal{N}\!\Big(y\,\Big|\,f_{\hat{\boldsymbol{\theta}}}(\mathbf{x}),\; \underbrace{\beta^{-1}}_{\text{aleatoric}} + \underbrace{\mathbf{g}(\mathbf{x})^\top\boldsymbol{\Lambda}^{-1}\mathbf{g}(\mathbf{x})}_{\text{epistemic}}\Big).$$
- **Binary Classification:** Reducing to the 1D logit integral gives
  $$p(y=1\mid\mathbf{x},\mathcal{D}) \approx \int \sigma(a)\,\mathcal{N}\!\big(a\,\big|\,f_{\hat{\boldsymbol{\theta}}}(\mathbf{x}),\; \mathbf{g}(\mathbf{x})^\top\boldsymbol{\Lambda}^{-1}\mathbf{g}(\mathbf{x})\big)\,da \approx \sigma\!\left(\frac{f_{\hat{\boldsymbol{\theta}}}(\mathbf{x})}{\sqrt{1 + \frac{\pi}{8}\mathbf{g}(\mathbf{x})^\top\boldsymbol{\Lambda}^{-1}\mathbf{g}(\mathbf{x})}}\right).$$

---

### 12.4.2 Bayes by Backprop & Local Reparameterization Trick

**Bayes by Backprop (Blundell et al., 2015)** applies diagonal-Gaussian BBVI ($q_{\boldsymbol{\psi}}(\boldsymbol{\theta}) = \prod_d \mathcal{N}(\theta_d\mid\mu_d, \sigma_d^2)$, costing $2\times$ parameters) directly to all weights of a neural network, optimizing the minibatch ELBO with reparameterization ($\theta_d = \mu_d + \mathrm{softplus}(\rho_d)\epsilon_d$) and automatic differentiation. Practical tip (`comp0171` Week 7): initializing $\boldsymbol{\mu}$ from a pre-trained MAP network with small initial $\boldsymbol{\sigma}$ stabilizes optimization dramatically.

**Local Reparameterization Trick (Kingma et al., 2015).** Sampling every weight independently across a linear layer $\mathbf{h} = \mathbf{A}\mathbf{x} + \mathbf{b}$ ($\mathbf{A}\in\mathbb{R}^{H\times D}, \mathbf{b}\in\mathbb{R}^H$) with independent Gaussian entries $A_{ij}\sim\mathcal{N}(\mu_{A,ij}, \sigma_{A,ij}^2)$ and $b_i\sim\mathcal{N}(\mu_{b,i}, \sigma_{b,i}^2)$ requires **$H(D+1)$** random draws per example and gives correlated minibatch noise. *(Note: `comp0171` Week 7 p. 88 writes $(H+1)D$, a typo for $H(D+1)$.)*

Instead, notice that conditioned on input $\mathbf{x}\in\mathbb{R}^D$, each pre-activation $h_i$ is **exactly Gaussian** with independent mean and variance:
$$\mathbb{E}[h_i] = \sum_{j=1}^D \mu_{A,ij}x_j + \mu_{b,i}, \qquad \mathrm{Var}[h_i] = \sum_{j=1}^D \sigma_{A,ij}^2 x_j^2 + \sigma_{b,i}^2.$$
Sampling $h_i = \mathbb{E}[h_i] + \sqrt{\mathrm{Var}[h_i]}\,\epsilon_i$ ($\epsilon_i\sim\mathcal{N}(0,1)$) directly in activation space needs only **$H$** random draws per example (dramatically reducing gradient variance for minibatch size $B > 1$, since independent noise across examples averages down as $1/\sqrt{B}$!).

---

### 12.4.3 Stochastic Gradient Langevin Dynamics (SGLD) & Cyclical SGLD

Standard Metropolis-adjusted Langevin dynamics (MALA) proposes $\boldsymbol{\theta}' \sim q(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = \mathcal{N}\big(\boldsymbol{\theta} + \frac{\epsilon^2}{2}\nabla\ln\pi(\boldsymbol{\theta}),\; \epsilon^2\mathbf{I}\big)$ and applies the Metropolis–Hastings acceptance ratio $\alpha = \min\!\big(1, \frac{\pi(\boldsymbol{\theta}')q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')}{\pi(\boldsymbol{\theta})q(\boldsymbol{\theta}'\mid\boldsymbol{\theta})}\big)$. Both evaluating $\nabla\ln\pi$ and checking $\alpha$ require the full dataset of size $N$.

**SGLD (Welling & Teh, 2011)** makes two modifications:
1. Replace the exact log-joint gradient with the unbiased minibatch estimator $\hat{\mathbf{g}}_t = \nabla_{\boldsymbol{\theta}}\ln\hat{\pi}_B(\boldsymbol{\theta}^{(t)})$, where
   $$\ln\hat{\pi}_B(\boldsymbol{\theta}) = \ln p(\boldsymbol{\theta}) + \frac{N}{B}\sum_{j\in\mathcal{B}}\ln p(y_j\mid\mathbf{x}_j, \boldsymbol{\theta}).$$
   *(Erratum note: `comp0171` Week 7 p. 67 states $\hat{\pi}_B$ is unbiased for $\pi$; strictly, $\ln\hat{\pi}_B$ is unbiased for $\ln\pi$ — exponentiating introduces Jensen bias!)*
2. **Drop the MH accept/reject step entirely**, updating
   $$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \frac{\epsilon_t^2}{2}\hat{\mathbf{g}}_t + \epsilon_t\mathbf{z}_t, \qquad \mathbf{z}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).$$

**Validity Conditions.** With Robbins–Monro decaying step sizes satisfying $\sum_{t=1}^\infty \eta_t = \infty$ and $\sum_{t=1}^\infty \eta_t^2 < \infty$ (where $\eta_t = \epsilon_t^2/2$), the discretization error and minibatch gradient noise variance vanish relative to the injected Gaussian noise as $t \to \infty$, so the MH acceptance probability approaches $1$ and the chain targets the exact posterior asymptotically. At *fixed* $\epsilon > 0$, SGLD is biased (an approximate sampler).

**Cyclical SGLD (cSGLD; Zhang et al., 2019).** Because deep-net posteriors are highly multimodal, single-trajectory SGLD stays trapped in one basin. A **cyclic cosine schedule** with period $S$ steps per cycle alternates large-step *exploration* (jumping between modes) and small-step *sampling* (collecting posterior samples at the end of each cycle):
$$\epsilon_t = \frac{\epsilon_{\mathrm{base}}}{2}\!\left[\cos\!\left(\frac{\pi (t \bmod S)}{S}\right) + 1\right] \quad\text{(or scaled by } \epsilon_{\mathrm{base}}\text{, as in Lab L14)}.$$

---

### 12.4.4 Deep Ensembles, MC Dropout & Ensemble Distillation

1. **Deep Ensembles (Lakshminarayanan et al., 2017; Wilson & Izmailov, 2020):** Independently train $M$ networks $\hat{\boldsymbol{\theta}}^{(1)},\dots,\hat{\boldsymbol{\theta}}^{(M)}$ from distinct random initializations (and optionally random data shuffles/bagging) and average their predictive distributions:
   $$p(y\mid\mathbf{x},\mathcal{D}) \approx \frac{1}{M}\sum_{m=1}^M p(y\mid\mathbf{x}, \hat{\boldsymbol{\theta}}^{(m)}).$$
   Because each run lands in a *different mode* of the loss landscape, a deep ensemble approximates a **mixture-of-point-masses (or mixture-of-Gaussians, if paired with Laplace/SWAG)** Bayesian model average over multiple basins — often outperforming unimodal VI/Laplace on OOD calibration.
   - **Majority-Voting Error (`MLMI/4F10/03` §2.1):** For $M$ (odd) independent binary classifiers each with error probability $p_e < 0.5$, the ensemble errs iff at least $\lceil M/2\rceil = (M+1)/2$ members err:
     $$P(\text{error}) = \sum_{i=\lceil M/2\rceil}^{M} \binom{M}{i} p_e^i (1 - p_e)^{M - i}.$$
     *(Erratum note: `MLMI/4F10/03` Cell 6 writes lower limit $i = N/2$, undefined/ambiguous for odd $N$; corrected to $\lceil M/2\rceil$.)* For $p_e = 0.3$: $M = 3 \implies P(\text{error}) = 0.216$; $M = 5 \implies P(\text{error}) = 0.16308$.
2. **Monte Carlo Dropout (Gal & Ghahramani, 2016):** Keep dropout masks active at *test time* across $M$ stochastic forward passes and average predictions as a cheap implicit posterior approximation.
3. **Model Compression / Teacher–Student Distillation (`MLMI/4F10/03` §2.3):** To deploy an expensive $M$-model ensemble at $1\times$ inference cost, train a single student model $\mathcal{M}_S$ to minimize cross-entropy against the ensemble's soft predictive probabilities:
   $$\mathcal{F}_{\mathrm{ts}} = -\sum_{n=1}^N \sum_{\omega=1}^K \left[\frac{1}{M}\sum_{m=1}^M P(\omega\mid\mathbf{x}_n;\mathcal{M}^{(m)})\right] \ln P(\omega\mid\mathbf{x}_n;\mathcal{M}_S).$$

---

### 12.4.5 Calibration, Reliability Diagrams, ECE & Temperature Scaling

A classifier outputting predicted class $\hat{y}_i$ and confidence $\hat{p}_i = \max_k P(y=k\mid\mathbf{x}_i)$ is **perfectly calibrated** if
$$P(\hat{y} = y \mid \hat{p} = p) = p \qquad \forall\, p \in [0, 1].$$

**Reliability Diagrams & Expected Calibration Error (ECE).** Partition $[0, 1]$ into $M$ equal-width bins $I_m = \big(\frac{m-1}{M}, \frac{m}{M}\big]$ (including $0$ in $I_1$), with $B_m = \{i : \hat{p}_i \in I_m\}$. Compute per-bin accuracy and average confidence:
$$\mathrm{acc}(B_m) = \frac{1}{|B_m|}\sum_{i\in B_m} \mathbb{I}[\hat{y}_i = y_i], \qquad \mathrm{conf}(B_m) = \frac{1}{|B_m|}\sum_{i\in B_m} \hat{p}_i.$$
A **reliability diagram** plots $\mathrm{acc}(B_m)$ vs. $\mathrm{conf}(B_m)$ (perfect calibration lies on the diagonal $y = x$; bars *below* the diagonal indicate overconfidence). The **ECE** is the sample-weighted average gap:
$$\mathrm{ECE} = \sum_{m=1}^M \frac{|B_m|}{N}\,\big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\big|.$$
*(Note: `comp0171` CW2 Part 1 implements binary **positive-class** ECE using raw $\hat{y}_i = p(y=1\mid\mathbf{x}_i)$ and empirical positive frequency $y_i$; multi-class literature [Guo et al., 2017] uses **top-label** ECE with $\max_k p_k$. Always state which convention is reported.)*

**Temperature Scaling.** Given unnormalized logits $\mathbf{z}\in\mathbb{R}^K$, rescale by a single scalar temperature $T > 0$ (tuned to minimize **NLL** on a held-out *validation* set):
$$\hat{\mathbf{p}}_T = \mathrm{softmax}(\mathbf{z}/T) \qquad \big(\text{for binary: } \sigma(z/T)\big).$$
- $T > 1$ softens overconfident logits toward uniform; $T < 1$ sharpens underconfident logits.
- **Accuracy invariance:** Because $z \mapsto z/T$ is strictly increasing for $T > 0$, $\arg\max_k (z_k/T) = \arg\max_k z_k$ — top-1 accuracy is **unchanged**.
- **Limitation:** Temperature scaling is a global post-hoc fix for *in-distribution* miscalibration; it cannot distinguish ID from OOD inputs (if a ReLU logit grows arbitrarily large far from data, $z/T$ still grows arbitrarily large, so OOD confidence still approaches $1$!).

---

### 12.4.6 Epistemic vs. Aleatoric Uncertainty (Total Variance & Mutual Information)

- **Aleatoric uncertainty** (irreducible): inherent noise, label overlap, sensor limits, or missing features in $p(y\mid\mathbf{x},\boldsymbol{\theta})$. Collecting more data *from the same sensors/features* does not reduce it.
- **Epistemic uncertainty** (reducible): uncertainty over the true parameters/model $p(\boldsymbol{\theta}\mid\mathcal{D})$ due to finite data or out-of-distribution queries. Collecting more relevant data shrinks $p(\boldsymbol{\theta}\mid\mathcal{D})$ and reduces it.

**Law of Total Variance Decomposition.** For any latent parameter $\boldsymbol{\theta} \sim p(\boldsymbol{\theta}\mid\mathcal{D})$:
$$\mathrm{Var}[y\mid\mathbf{x},\mathcal{D}] = \underbrace{\mathrm{Var}_{\boldsymbol{\theta}}\!\big[\mathbb{E}[y\mid\mathbf{x},\boldsymbol{\theta}]\big]}_{\text{epistemic}} + \underbrace{\mathbb{E}_{\boldsymbol{\theta}}\!\big[\mathrm{Var}[y\mid\mathbf{x},\boldsymbol{\theta}]\big]}_{\text{aleatoric}}.$$
- **Heteroscedastic regression** ($y\mid\mathbf{x},\boldsymbol{\theta} \sim \mathcal{N}(\mu_{\boldsymbol{\theta}}(\mathbf{x}), \sigma_{\boldsymbol{\theta}}^2(\mathbf{x}))$):
  $$\mathrm{Var}[y\mid\mathbf{x},\mathcal{D}] = \mathrm{Var}_{\boldsymbol{\theta}}[\mu_{\boldsymbol{\theta}}(\mathbf{x})] + \mathbb{E}_{\boldsymbol{\theta}}[\sigma_{\boldsymbol{\theta}}^2(\mathbf{x})].$$
- **Binary classification** ($y\mid\mathbf{x},\boldsymbol{\theta} \sim \mathrm{Bernoulli}(p_{\boldsymbol{\theta}}(\mathbf{x}))$, predictive mean $\bar{p} = \mathbb{E}_{\boldsymbol{\theta}}[p_{\boldsymbol{\theta}}]$):
  $$\underbrace{\bar{p}(1 - \bar{p})}_{\text{total}} = \underbrace{\mathbb{E}_{\boldsymbol{\theta}}\!\big[(p_{\boldsymbol{\theta}} - \bar{p})^2\big]}_{\text{epistemic}} + \underbrace{\mathbb{E}_{\boldsymbol{\theta}}\!\big[p_{\boldsymbol{\theta}}(1 - p_{\boldsymbol{\theta}})\big]}_{\text{aleatoric}}.$$
  *(Exactness check: in PyTorch, use **`out.var(0, unbiased=False)`** when verifying this exact sample identity — `unbiased=True` divides by $S-1$ and breaks exact equality with $\bar{p}(1-\bar{p}) - \mathrm{mean}(p(1-p))$!)*

**Information-Theoretic Decomposition (nats).** For classification, entropy decomposes total predictive uncertainty via **Mutual Information** (the BALD objective used in Ch. 23 active learning):
$$\underbrace{H(y\mid\mathbf{x},\mathcal{D})}_{\text{total (predictive entropy)}} = \underbrace{I(y;\boldsymbol{\theta}\mid\mathbf{x},\mathcal{D})}_{\text{epistemic (BALD)}} + \underbrace{\mathbb{E}_{\boldsymbol{\theta}\mid\mathcal{D}}\!\big[H(y\mid\mathbf{x},\boldsymbol{\theta})\big]}_{\text{aleatoric (expected entropy)}}.$$

---

### Worked Example 12.6 — Temperature Scaling, ECE & Total-Variance / MI Decomposition

#### Part A: Temperature Scaling on a 10-Point Binary Validation Set
Logits $\mathbf{z} = [3.2, -2.5, 1.8, -0.8, 2.6, -3.5, 0.9, 2.9, -1.9, 4.0]$ with labels $\mathbf{y} = [1, 0, 0, 1, 1, 0, 1, 0, 1, 1]$. Using 5 equal bins on $(0, 1]$ for top-label ECE and golden-section search for validation NLL minimum $T^*$:

| Temperature $T$ | Accuracy | NLL (nats) | 5-bin Top-Label ECE | Populated Bins `(n, acc, conf)` |
|---:|---:|---:|---:|---|
| $1.0000$ (raw) | $0.60$ | $0.869657$ | $0.284535$ | `(0.6,0.8]: (2, 0.50, 0.7005)`, `(0.8,1.0]: (8, 0.625, 0.9306)` |
| $2.0000$ | $0.60$ | $0.654909$ | $0.157929$ | `(0.4,0.6]: (1, 0.00, 0.5987)`, `(0.6,0.8]: (5, 0.60, 0.7212)`, `(0.8,1.0]: (4, 0.75, 0.8437)` |
| $3.4278$ ($T^*$) | $0.60$ | **$0.627612$** | **$0.065783$** | `(0.4,0.6]: (2, 0.50, 0.5617)`, `(0.6,0.8]: (8, 0.625, 0.6918)` |

Accuracy stays fixed at $60\%$, while temperature scaling cuts NLL by $27.8\%$ and slashes ECE by **$4.3\times$**.

#### Part B: Distinguishing Aleatoric vs. Epistemic Uncertainty (4 Posterior Samples)
Compare two binary test points that share the **exact same** mean prediction $\bar{p} = 0.50$, total variance $0.25$, and total entropy $\ln 2 \approx 0.693147\text{ nats}$:

| Scenario | Sampled $p_{\boldsymbol{\theta}}(\mathbf{x})$ | Total Var | Epistemic Var | Aleatoric Var | $H_{\mathrm{tot}}$ (nats) | $\mathbb{E}[H]$ (nats) | $I(y;\boldsymbol{\theta})$ (nats) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Case 1 (pure aleatoric)** | $[0.50, 0.50, 0.50, 0.50]$ | $0.250000$ | $0.000000$ | $0.250000$ | $0.693147$ | $0.693147$ | $0.000000$ |
| **Case 2 (mostly epistemic)** | $[0.95, 0.95, 0.05, 0.05]$ | $0.250000$ | $0.202500$ | $0.047500$ | $0.693147$ | $0.198515$ | $0.494632$ |

A single point estimate ($\bar{p} = 0.50$) cannot tell these cases apart — only the posterior samples reveal that Case 1 is irreducible coin-flip noise while Case 2 is strong model disagreement resolvable with more data.

---

## Companion Lab `L14` — Laplace Bayesian Classifier & BNN Uncertainty Decomposition

> **Source Basis:** `mphil-intro-module/classification/classification_bayesian.ipynb` + `class_1d_datagen.py`, `comp0171/coursework-1/(Part 2) Bayesian classifiers.ipynb`, and `comp0171/coursework-2/(Part 1) Uncertainty quantification.ipynb`.  
> **Stack:** Python 3, `torch`, `numpy`, `scipy.stats`, `matplotlib`.  
> **Execution Notice:** **`[RUNTIME UNVERIFIED — offline VM]`** — third-party packages (`torch`, `numpy`, `scipy`, `matplotlib`) are not installed on this offline VM. All code below has been verified for Python syntax via `ast.parse` and `py_compile` and audited for deprecated APIs and upstream bugs.  
> **Upstream Binary Fallbacks:** Because `coursework-1/data.pt` and `coursework-2/two_moons.pt` are skipped binary artifacts, Milestone 0 provides deterministic synthetic fallback generators (matching `class_1d_datagen.py` and the documented 2D/two-moons tasks).

### Milestone 0 — Deterministic Synthetic Data Fallbacks

```python
import numpy as np
import torch
from torch.utils.data import TensorDataset


def make_1d_data(n_total: int = 40, seed: int = 42):
    """Fallback matching mphil-intro-module/classification/class_1d_datagen.py."""
    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1], size=n_total).astype(np.float64)
    n1 = int(y.sum())
    n0 = n_total - n1
    x = np.zeros((n_total, 1), dtype=np.float64)
    x[y == 0, 0] = rng.normal(2.0, 1.0, size=n0)
    x[y == 1, 0] = rng.normal(0.0, 1.0, size=n1)
    return x[:20], y[:20], x[20:], y[20:]


def make_nonlinear_2d_data(n_train: int = 120, n_test: int = 80, seed: int = 7):
    """Synthetic fallback for comp0171 CW1 Part 2 (missing data.pt)."""
    g = torch.Generator().manual_seed(seed)
    n = n_train + n_test
    X = torch.randn(n, 2, generator=g) * 1.2
    logits = 2.0 * (X[:, 0] ** 2 - 0.8 * X[:, 1] ** 2 - 0.4 + 0.5 * X[:, 0] * X[:, 1])
    y = torch.bernoulli(torch.sigmoid(logits), generator=g)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def make_two_moons_data(n_train: int = 100, n_val: int = 100, noise: float = 0.15, seed: int = 123):
    """Pure-PyTorch fallback for comp0171 CW2 Part 1 (missing two_moons.pt)."""
    g = torch.Generator().manual_seed(seed)

    def _sample(n):
        half = n // 2
        t0 = torch.linspace(0.0, torch.pi, half)
        t1 = torch.linspace(0.0, torch.pi, n - half)
        x0 = torch.stack([torch.cos(t0), torch.sin(t0)], dim=1)
        x1 = torch.stack([1.0 - torch.cos(t1), 0.5 - torch.sin(t1)], dim=1)
        X = torch.cat([x0, x1], dim=0) + noise * torch.randn(n, 2, generator=g)
        y = torch.cat([torch.zeros(half), torch.ones(n - half)], dim=0)
        perm = torch.randperm(n, generator=g)
        return X[perm], y[perm]

    return TensorDataset(*_sample(n_train)), TensorDataset(*_sample(n_val))
```

### Guided Milestones (Attempt Before Checking Solutions)

#### Milestone 1 — Fixed 1D Bayesian Logistic Laplace (`E-P0-05`)
- **Task:** Fix the three bugs in `mphil-intro-module/classification/classification_bayesian.ipynb` Cell 8: (i) include the Gaussian prior $\mathbf{w}\sim\mathcal{N}(\mathbf{0}, \sigma_0^2\mathbf{I}_2)$ in the gradient ascent / Newton objective so it finds **MAP**, not MLE; (ii) compute the Hessian strictly on the **20 training points**, never all 40; (iii) **invert** the precision matrix $\boldsymbol{\Lambda}_N$ to obtain covariance $\boldsymbol{\Sigma}_N = \boldsymbol{\Lambda}_N^{-1}$. Compute both the scaled-probit curve $\Phi(\mu_a/\sqrt{8/\pi + \sigma_a^2})$ and MacKay curve $\sigma(\mu_a/\sqrt{1+\pi\sigma_a^2/8})$ on a grid `xs` of shape `(2000, 2)`.
- **Hint:** Use `np.linalg.solve` or `np.linalg.inv` after building `Lam = np.eye(D) / sigma0_sq + (Phi_tr.T * (p * (1 - p))) @ Phi_tr`.
- **Expected Shapes:** `Phi_tr: (20, 2)`, `w_map: (2,)`, `Sigma_N: (2, 2)`, `mu_a: (2000,)`, `var_a: (2000,)`.

#### Milestone 2 — Linear/Quadratic/Cubic Laplace Evidence & Vectorized Predict (`E-P0-29`)
- **Task:** Implement `features_simple` (`D=3`), `features_quadratic` (`D=6`), and `features_cubic` (`D=10`, adding $x_1^3, x_1^2 x_2, x_1 x_2^2, x_2^3$ — note the upstream student solution missed $x_1 x_2^2$). Implement `log_joint`, `find_MAP` (using `BCEWithLogitsLoss` or stable log-sigmoid — avoid `Bernoulli(probs=sigmoid)` underflow), `compute_laplace_cov`, **vectorized** `predict_bayes_mc` + `predict_bayes_probit`, and **`compute_laplace_log_evidence`** using **pure PyTorch** `torch.linalg.slogdet(Cov)` (fixing `torch.logdet(np.linalg.inv(Cov))` `TypeError`!).
- **Hint:** Since $|\boldsymbol{\Lambda}| = |\boldsymbol{\Sigma}^{-1}| = |\boldsymbol{\Sigma}|^{-1}$, $-\frac{1}{2}\ln|\boldsymbol{\Lambda}| = +\frac{1}{2}\ln|\boldsymbol{\Sigma}|$.
- **Expected Shapes:** `Phi: (N, D)`, `w_MAP: (D,)`, `Cov: (D, D)`, `log_evidence: scalar Tensor`.

#### Milestone 3 — Fixed Cyclic SGLD on `TwoMoonsNetwork` (`E-P0-29`)
- **Task:** Implement `log_likelihood` (via `Bernoulli(logits=...)` for numerical stability), `log_prior`, and unbiased `log_joint_minibatch`. Fix **both** critical bugs in `comp0171` CW2 Part 1:
  1. In `SGLD_step`, iterate over **`network.parameters()`** (NOT `layer.weight` only!), so **all weights AND biases** receive both drift and Gaussian noise updates.
  2. In `predict_from_samples`, use **`nn.utils.vector_to_parameters`** (instead of manually omitting `net[4].bias`!) and **restore** the original network parameters afterward so the function has zero side effects.
- **Expected Shapes:** `X: (B, 2)`, `samples: (N_samples, P_total)` where `P_total = 2*100+100 + 100*10+10 + 10*1+1 = 1321`, `out: (N_samples, B)`.

#### Milestone 4 — Calibration, Temperature Scaling & Exact LTV Uncertainty Split
- **Task:** Implement `expected_calibration_error` (supporting both `mode="binary"` and `mode="top_label"`), `fit_temperature` (minimizing validation NLL via `torch.optim.LBFGS` or grid search), and the exact Law-of-Total-Variance decomposition using `out.var(dim=0, unbiased=False)`. Verify that epistemic variance grows on OOD inputs `[[6.0, 6.0], [-6.0, -6.0]]` relative to training cluster centers.

---

### Separate `L14` Reference Solutions & Verification Suite

> **Spoiler Guard:** Read this section only after completing your own implementation of Milestones 1–4.

```python
import numpy as np
from scipy.stats import norm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist


# ---------------------------------------------------------------------------
# Milestone 1 Solution: Fixed 1D Bayesian Logistic Regression (Laplace)
# ---------------------------------------------------------------------------
def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def fit_laplace_1d_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sigma0_sq: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-10,
):
    """MAP via Newton-Raphson + inverted Hessian covariance (fixes E-P0-05)."""
    Phi = np.concatenate([np.ones((x_train.shape[0], 1)), x_train], axis=1)  # (N_tr, 2)
    D = Phi.shape[1]
    prior_prec = np.eye(D) / sigma0_sq
    w = np.zeros(D, dtype=np.float64)

    for _ in range(max_iter):
        p = sigmoid_np(Phi @ w)
        grad = -prior_prec @ w + Phi.T @ (y_train - p)
        Lam = prior_prec + (Phi.T * (p * (1.0 - p))) @ Phi
        step = np.linalg.solve(Lam, grad)
        w = w + step
        if np.linalg.norm(grad) < tol:
            break

    p = sigmoid_np(Phi @ w)
    Lam_N = prior_prec + (Phi.T * (p * (1.0 - p))) @ Phi
    Sigma_N = np.linalg.inv(Lam_N)  # MUST invert precision to get covariance!
    return w, Sigma_N, Lam_N


def predict_laplace_1d(x_grid: np.ndarray, w_map: np.ndarray, Sigma_N: np.ndarray):
    Phi_s = np.concatenate([np.ones((x_grid.shape[0], 1)), x_grid], axis=1)  # (G, 2)
    mu_a = Phi_s @ w_map
    var_a = np.einsum("ij,jk,ik->i", Phi_s, Sigma_N, Phi_s)
    p_probit = norm.cdf(mu_a / np.sqrt(8.0 / np.pi + var_a))
    p_mackay = sigmoid_np(mu_a / np.sqrt(1.0 + (np.pi / 8.0) * var_a))
    return p_probit, p_mackay, mu_a, var_a


# ---------------------------------------------------------------------------
# Milestone 2 Solution: PyTorch Feature Maps, Laplace Evidence & Predict
# ---------------------------------------------------------------------------
def features_simple(X: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.ones_like(X[:, :1]), X], dim=-1)  # (N, 3)


def features_quadratic(X: torch.Tensor) -> torch.Tensor:
    x1, x2 = X[:, :1], X[:, 1:2]
    return torch.cat([torch.ones_like(x1), x1, x2, x1**2, x1 * x2, x2**2], dim=-1)  # (N, 6)


def features_cubic(X: torch.Tensor) -> torch.Tensor:
    x1, x2 = X[:, :1], X[:, 1:2]
    return torch.cat([
        torch.ones_like(x1), x1, x2,
        x1**2, x1 * x2, x2**2,
        x1**3, (x1**2) * x2, x1 * (x2**2), x2**3,
    ], dim=-1)  # (N, 10)


def log_joint_logistic(Phi: torch.Tensor, y: torch.Tensor, w: torch.Tensor, sigma0: float = 10.0) -> torch.Tensor:
    D = w.shape[0]
    logits = Phi @ w
    ll = -F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
    lp = -0.5 * D * torch.log(torch.tensor(2.0 * torch.pi * sigma0**2, dtype=w.dtype, device=w.device))
    lp = lp - 0.5 * (w @ w) / (sigma0**2)
    return lp + ll


def find_MAP_logistic(Phi: torch.Tensor, y: torch.Tensor, sigma0: float = 10.0, max_iter: int = 50, tol: float = 1e-7):
    """Damped Newton/IRLS using exact PyTorch ops for rapid convergence."""
    D = Phi.shape[1]
    w = torch.zeros(D, dtype=Phi.dtype, device=Phi.device)
    prior_prec = torch.eye(D, dtype=Phi.dtype, device=Phi.device) / (sigma0**2)
    losses = []
    for _ in range(max_iter):
        with torch.no_grad():
            p = torch.sigmoid(Phi @ w)
            grad = -prior_prec @ w + Phi.T @ (y - p)
            Lam = prior_prec + (Phi.T * (p * (1.0 - p))) @ Phi
            step = torch.linalg.solve(Lam, grad)
            w = w + step
            losses.append((-log_joint_logistic(Phi, y, w, sigma0)).item())
            if grad.norm().item() < tol:
                break
    return w.detach(), losses


def compute_laplace_cov(Phi: torch.Tensor, w_map: torch.Tensor, sigma0: float = 10.0) -> torch.Tensor:
    D = Phi.shape[1]
    p = torch.sigmoid(Phi @ w_map)
    Lam = torch.eye(D, dtype=Phi.dtype, device=Phi.device) / (sigma0**2)
    Lam = Lam + (Phi.T * (p * (1.0 - p))) @ Phi
    return torch.linalg.inv(Lam)


def predict_bayes_mc(Phi: torch.Tensor, w_map: torch.Tensor, Cov: torch.Tensor, n_samples: int = 4000) -> torch.Tensor:
    q = dist.MultivariateNormal(loc=w_map, covariance_matrix=Cov)
    W_s = q.sample((n_samples,))  # (S, D)
    return torch.sigmoid(W_s @ Phi.T).mean(dim=0)  # (N,)


def predict_bayes_probit(Phi: torch.Tensor, w_map: torch.Tensor, Cov: torch.Tensor) -> torch.Tensor:
    mu_a = Phi @ w_map
    var_a = (Phi @ Cov * Phi).sum(dim=-1).clamp_min(0.0)
    return torch.sigmoid(mu_a / torch.sqrt(1.0 + (torch.pi / 8.0) * var_a))


def compute_laplace_log_evidence(Phi: torch.Tensor, y: torch.Tensor, w_map: torch.Tensor, Cov: torch.Tensor, sigma0: float = 10.0) -> torch.Tensor:
    """Pure-PyTorch slogdet (fixes E-P0-29 torch.logdet(np.ndarray) TypeError)."""
    D = Phi.shape[1]
    lj = log_joint_logistic(Phi, y, w_map, sigma0=sigma0)
    sign, logdet_cov = torch.linalg.slogdet(Cov)
    assert sign.item() > 0, "Covariance matrix must be positive definite"
    return lj + 0.5 * logdet_cov + 0.5 * D * torch.log(torch.tensor(2.0 * torch.pi, dtype=Cov.dtype, device=Cov.device))


# ---------------------------------------------------------------------------
# Milestone 3 Solution: Fixed Cyclic SGLD on TwoMoonsNetwork (fixes E-P0-29)
# ---------------------------------------------------------------------------
class TwoMoonsNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 100),
            nn.ReLU(),
            nn.Linear(100, 10),
            nn.ReLU(),
            nn.Linear(10, 1),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


def log_likelihood_bnn(network: TwoMoonsNetwork, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = network.forward_logits(X)
    return dist.Bernoulli(logits=logits).log_prob(y).sum()


def log_prior_bnn(network: nn.Module, prior_std: float = 1.0) -> torch.Tensor:
    params = nn.utils.parameters_to_vector(network.parameters())
    return dist.Normal(0.0, prior_std).log_prob(params).sum()


def log_joint_minibatch(network: TwoMoonsNetwork, X_b: torch.Tensor, y_b: torch.Tensor, n_train: int, prior_std: float = 1.0) -> torch.Tensor:
    return log_prior_bnn(network, prior_std) + (n_train / X_b.shape[0]) * log_likelihood_bnn(network, X_b, y_b)


def sgld_step(network: TwoMoonsNetwork, X_b: torch.Tensor, y_b: torch.Tensor, n_train: int, epsilon: float, prior_std: float = 1.0) -> None:
    """Updates ALL parameters (weights AND biases!) in-place."""
    network.zero_grad(set_to_none=True)
    lj = log_joint_minibatch(network, X_b, y_b, n_train, prior_std=prior_std)
    lj.backward()
    with torch.no_grad():
        for p in network.parameters():
            if p.grad is not None:
                p.add_(0.5 * (epsilon**2) * p.grad + epsilon * torch.randn_like(p))


def cyclic_cosine_schedule(n_steps_per_sample: int, n_samples: int, base_epsilon: float) -> np.ndarray:
    t = np.arange(n_steps_per_sample * n_samples)
    return 0.5 * base_epsilon * (np.cos(np.pi * (t % n_steps_per_sample) / n_steps_per_sample) + 1.0)


def predict_from_samples(X: torch.Tensor, network: nn.Module, samples: torch.Tensor) -> torch.Tensor:
    """Loads ALL params (incl. net[4].bias) and restores original state."""
    orig = nn.utils.parameters_to_vector(network.parameters()).detach().clone()
    preds = []
    try:
        with torch.no_grad():
            for theta in samples:
                nn.utils.vector_to_parameters(theta, network.parameters())
                preds.append(network(X).detach().clone())
    finally:
        with torch.no_grad():
            nn.utils.vector_to_parameters(orig, network.parameters())
    return torch.stack(preds, dim=0)  # (S, B)


# ---------------------------------------------------------------------------
# Milestone 4 Solution: ECE, Temperature Scaling & Exact LTV Split
# ---------------------------------------------------------------------------
def expected_calibration_error(y: torch.Tensor, p_pos: torch.Tensor, n_bins: int = 10, mode: str = "top_label") -> float:
    if mode == "top_label":
        pred = (p_pos >= 0.5).float()
        conf = torch.where(p_pos >= 0.5, p_pos, 1.0 - p_pos)
        acc = (pred == y).float()
    elif mode == "binary":
        conf = p_pos
        acc = y.float()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=conf.device)
    ece = 0.0
    n = y.shape[0]
    for m in range(n_bins):
        lo, hi = bins[m], bins[m + 1]
        mask = (conf >= lo) & (conf <= hi) if m == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum().item())
        if cnt > 0:
            ece += (cnt / n) * abs(acc[mask].mean().item() - conf[mask].mean().item())
    return ece


def fit_temperature(val_logits: torch.Tensor, val_y: torch.Tensor) -> float:
    log_T = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.2, max_iter=50)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_T)
        loss = F.binary_cross_entropy_with_logits(val_logits / T, val_y)
        loss.backward()
        return loss

    opt.step(closure)
    return torch.exp(log_T).item()


def decompose_bernoulli_uncertainty(p_samples: torch.Tensor):
    """Exact Law of Total Variance split: p_samples has shape (S, N)."""
    p_bar = p_samples.mean(dim=0)
    total_var = p_bar * (1.0 - p_bar)
    epistemic_var = p_samples.var(dim=0, unbiased=False)  # exact identity!
    aleatoric_var = (p_samples * (1.0 - p_samples)).mean(dim=0)
    assert torch.allclose(total_var, epistemic_var + aleatoric_var, atol=1e-6)
    return total_var, epistemic_var, aleatoric_var


def verify_l14() -> None:
    """Quick shape & mathematical invariant verification suite."""
    x_tr, y_tr, _, _ = make_1d_data()
    w_map, Sigma_N, Lam_N = fit_laplace_1d_logistic(x_tr, y_tr)
    assert w_map.shape == (2,) and Sigma_N.shape == (2, 2)
    assert np.allclose(Lam_N @ Sigma_N, np.eye(2), atol=1e-10)

    X_tr2, y_tr2, _, _ = make_nonlinear_2d_data()
    for feat_fn, d_exp in [(features_simple, 3), (features_quadratic, 6), (features_cubic, 10)]:
        Phi = feat_fn(X_tr2)
        assert Phi.shape[1] == d_exp
        w_m, _ = find_MAP_logistic(Phi, y_tr2)
        Cov = compute_laplace_cov(Phi, w_m)
        ev = compute_laplace_log_evidence(Phi, y_tr2, w_m, Cov)
        assert torch.isfinite(ev)

    ds_tr, ds_val = make_two_moons_data()
    net = TwoMoonsNetwork()
    before = nn.utils.parameters_to_vector(net.parameters()).detach().clone()
    sgld_step(net, ds_tr.tensors[0][:10], ds_tr.tensors[1][:10], len(ds_tr), epsilon=0.01)
    after = nn.utils.parameters_to_vector(net.parameters()).detach().clone()
    assert not torch.equal(before[-1:], after[-1:]), "Final bias net[4].bias must update!"

    samples = torch.stack([before, after], dim=0)
    out = predict_from_samples(ds_val.tensors[0], net, samples)
    assert out.shape == (2, len(ds_val))
    restored = nn.utils.parameters_to_vector(net.parameters()).detach().clone()
    assert torch.allclose(restored, after), "predict_from_samples must restore network state!"
    decompose_bernoulli_uncertainty(out)
    print("L14 verification passed!")
```

---

## `12.Q` End-of-Chapter Exercises, Past-Paper Problems & "Watch Out!" Box

### Watch Out! (High-Yield Exam & Implementation Pitfalls)
1. **Never pass a precision matrix as a covariance matrix (`E-P0-05`):** In Laplace logistic regression, $-\nabla^2\ln p(\mathbf{w}\mid\mathcal{D}) = \boldsymbol{\Lambda}_N = \boldsymbol{\Sigma}_N^{-1}$. You **must** invert $\boldsymbol{\Lambda}_N$ before computing $\sigma_a^2 = \boldsymbol{\phi}_*^\top\boldsymbol{\Sigma}_N\boldsymbol{\phi}_*$.
2. **Pure-PyTorch `slogdet` and full parameter updates (`E-P0-29`):** Never pass a NumPy array to `torch.logdet`; in SGLD iterate over `network.parameters()` (not just `layer.weight`), and in `predict_from_samples` use `nn.utils.vector_to_parameters` so `net[4].bias` is never silently dropped.
3. **TrueSkill EP loser sign (`MLMI/4F13/03`):** Solving $t_g = w_{I_g} - w_{J_g} + n_g$ for the loser gives $\mu_{h_g\to w_{J_g}} = \mu_{w_{I_g}\to h_g} - \mu_{t_g\to h_g}$, **not** `+`. Always initialize natural precision $\tau^{(0)} = 0$, not mean $\mu^{(0)} = 0$.
4. **Minibatch prior scaling:** In MAP, BBVI, and SGLD, multiply **only** the minibatch likelihood sum by $N/B$ — never multiply the prior or KL penalty by $N/B$!
5. **Mean-field VI variance underestimation:** Reverse KL $D_{\mathrm{KL}}(q\|p)$ locks onto narrow conditional variances ($1-\rho^2$) instead of marginal variances ($1$) and seeks a single mode. Use forward KL (or EP/IS) when tail coverage is critical.
6. **REINFORCE product-rule bug (`comp0171` W5 p. 40):** $\nabla_\theta\mathbb{E}_{p_\theta}[f] = \mathbb{E}_{p_\theta}[\nabla_\theta f + f\nabla_\theta\ln p_\theta]$, **not** $\mathbb{E}_{p_\theta}[\nabla_\theta(f\ln p_\theta)]$.
7. **Exact variance split:** Use `unbiased=False` in `out.var(0, unbiased=False)` when checking $\bar{p}(1-\bar{p}) = \mathrm{Var}_{\boldsymbol{\theta}}[p_{\boldsymbol{\theta}}] + \mathbb{E}_{\boldsymbol{\theta}}[p_{\boldsymbol{\theta}}(1-p_{\boldsymbol{\theta}})]$.
8. **Temperature scaling cannot fix OOD overconfidence:** Dividing a piecewise-linear ReLU logit by $T > 1$ improves ID calibration without changing top-1 accuracy, but $z(\alpha\mathbf{x})/T \to \pm\infty$ as $\alpha\to\infty$.

---

### Exercises & Fully Worked Answers

#### Q1 — Base-Rate Fallacy in Medical Screening *(Adapted from `comp0171` `past-paper-2022` Q1)*
A cough-audio COVID-19 app has sensitivity $P(+\mid I) = 0.985$ and specificity $P(-\mid \neg I) = 0.942$. At population prevalence $P(I) = 0.003$ ($3$ in $1000$): (a) compute $P(I\mid +)$, (b) compute $P(\neg I\mid -)$, and (c) evaluate whether it should be deployed as a standalone diagnostic vs. as part of a public-health workflow.

**Worked Answer:**
- **(a)** False-positive rate: $P(+\mid\neg I) = 1 - 0.942 = 0.058$, and $P(\neg I) = 0.997$.
  $$P(+) = (0.985)(0.003) + (0.058)(0.997) = 0.002955 + 0.057826 = 0.060781.$$
  $$P(I\mid +) = \frac{0.002955}{0.060781} \approx \mathbf{0.048617 \; (4.86\%)}.$$
- **(b)** False-negative rate: $P(-\mid I) = 0.015$.
  $$P(-) = (0.015)(0.003) + (0.942)(0.997) = 0.000045 + 0.939174 = 0.939219.$$
  $$P(\neg I\mid -) = \frac{0.939174}{0.939219} \approx \mathbf{0.999952 \; (99.9952\%)}.$$
- **(c)** Do **not** deploy as a standalone diagnostic: over $95\%$ of positive alerts are false positives (classic base-rate fallacy). However, its high NPV makes it useful as a cheap **first-stage triage / rule-out filter** to direct confirmatory PCR/rapid-antigen testing (raising the effective pre-test prevalence from $0.3\%$ to $4.86\%$, a $16.2\times$ enrichment).

---

#### Q2 — Laplace Approximation & Reparameterization Non-Invariance on $\mathrm{Gamma}(\alpha, \beta)$
Consider $p(z) = \mathrm{Gamma}(z\mid\alpha, \beta) \propto z^{\alpha-1}e^{-\beta z}$ for $z > 0$, with $\alpha = 4, \beta = 2$ (shape–rate; exact mean $\alpha/\beta = 2.0$, variance $\alpha/\beta^2 = 1.0$). (a) Compute the Laplace approximation directly in $z$-space. (b) Transform to $u = \ln z \in \mathbb{R}$, compute the Laplace approximation in $u$-space, and show that $e^{u^*} \ne z^*$.

**Worked Answer:**
- **(a) $z$-space:** $\ln p(z) = (\alpha-1)\ln z - \beta z + \text{const.}$ Setting $\frac{\mathrm{d}}{\mathrm{d}z}\ln p(z) = \frac{\alpha-1}{z} - \beta = 0$ gives mode $z^* = \frac{\alpha-1}{\beta} = \frac{3}{2} = 1.5$. The negative second derivative is $-\frac{\mathrm{d}^2}{\mathrm{d}z^2}\ln p(z) = \frac{\alpha-1}{z^2}$, so at $z^*$:
  $$\sigma_{\mathrm{Lap},z}^2 = \frac{(z^*)^2}{\alpha-1} = \frac{\alpha-1}{\beta^2} = \frac{3}{4} = 0.75 \implies q_z(z) = \mathcal{N}(z\mid 1.5,\; 0.75).$$
  Notice $q_z$ assigns nonzero probability to invalid negative values $z < 0$!
- **(b) $u = \ln z$-space:** Including the Jacobian $|dz/du| = e^u$:
  $$p_u(u) = p_z(e^u)e^u \propto e^{\alpha u - \beta e^u} \implies \ln p_u(u) = \alpha u - \beta e^u + \text{const.}$$
  Setting $\alpha - \beta e^u = 0$ yields $u^* = \ln(\alpha/\beta) = \ln 2 \approx 0.693147$, with $-\frac{\mathrm{d}^2}{\mathrm{d}u^2}\ln p_u(u)\big|_{u^*} = \beta e^{u^*} = \alpha = 4$, giving $q_u(u) = \mathcal{N}(u\mid \ln 2,\; 0.25)$. Mapping back gives $e^{u^*} = 2.0 \ne 1.5 = z^*$ — proving Laplace is **not invariant under nonlinear reparameterization** (though transforming to $\mathbb{R}$ eliminates negative support leakage!).

---

#### Q3 — Bayesian Logistic Laplace Decision Boundary *(T/F; Adapted from `comp0171` `past-paper-2024` Q1(f))*
**True or False (justify):** *"Given a binary classifier with MLE/MAP estimate $\boldsymbol{\theta}^*$ and predictive likelihood $p(y=1\mid\mathbf{x},\boldsymbol{\theta}) = \sigma(f_{\boldsymbol{\theta}}(\mathbf{x}))$, applying the linearized Laplace approximation $p(\boldsymbol{\theta}\mid\mathcal{D})\approx\mathcal{N}(\boldsymbol{\theta}^*, \boldsymbol{\Sigma})$ changes predictive uncertainty but leaves the $p = 0.5$ decision boundary unchanged."*

**Worked Answer:**
**True** (for symmetric $0$–$1$ loss, i.e., the $p = 0.5$ contour under the linearized/MacKay predictive). The linearized predictive is
$$p(y=1\mid\mathbf{x},\mathcal{D}) \approx \sigma\!\left(\frac{f_{\boldsymbol{\theta}^*}(\mathbf{x})}{\sqrt{1 + \frac{\pi}{8}\mathbf{g}(\mathbf{x})^\top\boldsymbol{\Sigma}\mathbf{g}(\mathbf{x})}}\right).$$
Since $\kappa(\mathbf{x}) = (1 + \frac{\pi}{8}\mathbf{g}^\top\boldsymbol{\Sigma}\mathbf{g})^{-1/2} > 0$ strictly, $p(y=1\mid\mathbf{x},\mathcal{D}) = 0.5 \iff \kappa(\mathbf{x})f_{\boldsymbol{\theta}^*}(\mathbf{x}) = 0 \iff f_{\boldsymbol{\theta}^*}(\mathbf{x}) = 0$, which is identical to the point-estimate boundary. (Caveat: under *asymmetric* loss thresholds $p^* \ne 0.5$, or for **multi-class** softmax / **non-linearized** MC sampling, the boundary *can* shift.)

---

#### Q4 — Laplace Log-Evidence & Occam Factor Model Comparison
Two competing models are fitted on the same dataset:
- **Model A (Simple, $D=3$):** $\ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_A) = -4.20$, $\ln p(\hat{\boldsymbol{\theta}}_A) = -5.00$, $\ln|\boldsymbol{\Lambda}_A| = 2.40$.
- **Model B (Complex, $D=9$):** $\ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_B) = -2.80$, $\ln p(\hat{\boldsymbol{\theta}}_B) = -14.00$, $\ln|\boldsymbol{\Lambda}_B| = 10.80$.

Compute each Occam factor, approximate log-evidence, and state which model Bayesian model selection prefers (and by what approximate Bayes factor).

**Worked Answer:**
Using $\ln\hat{p}_{\mathrm{Lap}}(\mathcal{D}\mid\mathcal{M}) = \ln p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}) + \ln p(\hat{\boldsymbol{\theta}}) + \frac{D}{2}\ln(2\pi) - \frac{1}{2}\ln|\boldsymbol{\Lambda}|$ (with $\ln(2\pi) \approx 1.837877$):
- **Model A:** Occam $= -5.00 + 1.5(1.837877) - 1.20 = -3.4432$. Log-evidence $= -4.20 - 3.4432 = \mathbf{-7.6432\text{ nats}}$.
- **Model B:** Occam $= -14.00 + 4.5(1.837877) - 5.40 = -11.1296$. Log-evidence $= -2.80 - 11.1296 = \mathbf{-13.9296\text{ nats}}$.

Model B gains only $+1.40\text{ nats}$ in data fit but pays an extra $-7.6864\text{ nats}$ in Occam penalty. Hence **Model A** is strongly preferred with log Bayes factor $\ln B_{AB} \approx 6.2864\text{ nats}$ ($B_{AB} \approx e^{6.2864} \approx 537$).

---

#### Q5 — Forward vs. Reverse KL on Bimodal Mixtures & IS Proposals *(`comp0171` Week 5 p. 21)*
Suppose $p(z)$ is an equal-weight bimodal mixture of two well-separated Gaussians $\frac{1}{2}\mathcal{N}(-5, 0.5^2) + \frac{1}{2}\mathcal{N}(+5, 0.5^2)$, and we fit a unimodal Gaussian $q(z) = \mathcal{N}(\mu, \sigma^2)$. Describe the optimal $q$ under reverse vs. forward KL, and state which is preferable for (a) parameterizing a unimodal posterior approximation, and (b) serving as an importance-sampling proposal.

**Worked Answer:**
- **Reverse KL $D_{\mathrm{KL}}(q\|p)$:** Zero-forcing $\implies$ collapses onto *one* mode, e.g. $q \approx \mathcal{N}(+5, 0.5^2)$ (or $-5$), ignoring the other mode entirely.
- **Forward KL $D_{\mathrm{KL}}(p\|q)$:** Mass-covering $\implies$ matches global moments $\mu = 0$, $\sigma^2 = 5^2 + 0.5^2 = 25.25$, placing maximum density right in the empty gap $z = 0$!
- **(a) Approximate posterior:** Reverse KL is usually safer when the average of two modes ($\mu = 0$) is a terrible/invalid parameter value (e.g., neural-net symmetry modes), though it underestimates epistemic uncertainty.
- **(b) Importance-sampling proposal:** **Forward KL is strictly required**! If $q$ collapses onto $+5$, samples near $-5$ have importance weight $w = p(-5)/q(-5) \approx e^{200}$, causing infinite variance and completely missing half the target mass.

---

#### Q6 — Gradient Estimators for Expectations *(Adapted from `comp0171` `past-paper-2024` Q4)*
Estimate $\frac{\mathrm{d}}{\mathrm{d}\theta}\mathbb{E}_{p(x\mid\theta)}[f(x,\theta)]$ with $f(x,\theta) = x\theta^2$ using the *best* unbiased estimator (and justify) for:
- **(a)** $p(x\mid\theta) = \mathcal{N}(x\mid\theta, 1)$;
- **(b)** $p(x=k\mid\theta) = \theta(1-\theta)^{k-1}$, $k\in\{1,2,\dots\}$ (Geometric);
- **(c)** Discrete $x\in\{1,2,3\}$ with probabilities $P(x=k) = \theta_k$ (compute $\nabla_{\boldsymbol{\theta}}$).

**Worked Answer:**
- **(a) Normal (Reparameterization):** Write $x = \theta + \epsilon$ with $\epsilon\sim\mathcal{N}(0,1)$. Then $f(\theta+\epsilon, \theta) = (\theta+\epsilon)\theta^2 = \theta^3 + \epsilon\theta^2$. Differentiating directly:
  $$\hat{g}_{\mathrm{RP}} = \frac{1}{S}\sum_{s=1}^S \big(3\theta^2 + 2\theta\epsilon_s\big), \qquad \epsilon_s \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$
  Exact check: $\mathbb{E}[\hat{g}_{\mathrm{RP}}] = 3\theta^2 = \frac{\mathrm{d}}{\mathrm{d}\theta}(\theta^3)$. Preferred over REINFORCE for much lower variance.
- **(b) Geometric (Score-Function / REINFORCE):** Support is discrete and countably infinite ($k\in\mathbb{N}$), so reparameterization fails and explicit summation is infinite. Since $\ln p(k\mid\theta) = \ln\theta + (k-1)\ln(1-\theta)$, $\frac{\partial}{\partial\theta}\ln p(k\mid\theta) = \frac{1}{\theta} - \frac{k-1}{1-\theta}$, and $\frac{\partial f}{\partial\theta} = 2k\theta$:
  $$\hat{g}_{\mathrm{SF}} = \frac{1}{S}\sum_{s=1}^S \left[2x_s\theta + x_s\theta^2\!\left(\frac{1}{\theta} - \frac{x_s - 1}{1 - \theta}\right)\right] = \frac{1}{S}\sum_{s=1}^S \left[3x_s\theta - \frac{x_s(x_s-1)\theta^2}{1-\theta}\right], \qquad x_s \sim \mathrm{Geom}(\theta).$$
  Exact check: $\mathbb{E}[x\theta^2] = \frac{1}{\theta}\cdot\theta^2 = \theta \implies$ true derivative is $1$ (numerically verified at $\theta = 0.3$!).
- **(c) Finite 3-state Discrete (Explicit Marginalization):** Do **not** use Monte Carlo! With only 3 states, compute the exact expectation analytically with **zero variance**:
  $$\mathbb{E}[f(x,\boldsymbol{\theta})] = \sum_{k=1}^3 \theta_k f(k,\boldsymbol{\theta}) \implies \frac{\partial}{\partial\theta_j}\mathbb{E}[f(x,\boldsymbol{\theta})] = f(j,\boldsymbol{\theta}) + \sum_{k=1}^3 \theta_k\frac{\partial f(k,\boldsymbol{\theta})}{\partial\theta_j}.$$
  *(If $\boldsymbol{\theta}$ lies on the probability simplex $\sum_k \theta_k = 1$, parameterize via softmax $\theta_k = \mathrm{softmax}(\boldsymbol{\alpha})_k$ and differentiate w.r.t. unconstrained $\boldsymbol{\alpha}$.)*

---

#### Q7 — TrueSkill EP: Why the Loser's Update Must Have a Minus Sign
In TrueSkill ($t_g = w_{I_g} - w_{J_g} + n_g$, $n_g\sim\mathcal{N}(0,1)$, $I_g$ wins so $t_g > 0$), prove the mean and variance of the Step 6 game-to-skill messages $m_{h_g\to w_{I_g}}$ and $m_{h_g\to w_{J_g}}$ from the Sum–Product integral.

**Worked Answer:**
For the **loser** $J_g$, Sum–Product integrates out $w_{I_g}$ and $t_g$:
$$m_{h_g\to w_{J_g}}(w_{J_g}) = \iint \mathcal{N}(t_g\mid w_{I_g} - w_{J_g}, 1)\,\mathcal{N}(w_{I_g}\mid \mu_{I}, v_{I})\,\mathcal{N}(t_g\mid \mu_{t}, v_{t})\,dw_{I_g}\,dt_g.$$
Rewrite $\mathcal{N}(t_g\mid w_{I_g}-w_{J_g}, 1) = \mathcal{N}(w_{J_g}\mid w_{I_g}-t_g, 1)$. Thus $w_{J_g}$ is the exact marginal of the linear Gaussian equation $w_{J_g} = w_{I_g} - t_g - n_g$ with independent Gaussian variables $w_{I_g}, t_g, n_g$. Taking mean and variance immediately gives:
$$\mu_{h_g\to w_{J_g}} = \mu_{I} - \mu_{t}, \qquad v_{h_g\to w_{J_g}} = 1 + v_{I} + v_{t}.$$
By symmetry, solving for $w_{I_g} = w_{J_g} + t_g - n_g$ gives $\mu_{h_g\to w_{I_g}} = \mu_{J} + \mu_{t}$ and $v_{h_g\to w_{I_g}} = 1 + v_{J} + v_{t}$.

---

#### Q8 — Bayesian Last Layer: Two-Stage vs. Joint ELBO *(Adapted from `comp0171` `past-paper-2022` Q2)*
Consider $\mathbf{h}_n = g(\mathbf{A}\mathbf{x}_n + \mathbf{b}) \in \mathbb{R}^H$, $\hat{y}_n = \mathbf{w}^\top\mathbf{h}_n$, prior $\mathbf{w}\sim\mathcal{N}(\mathbf{0}, \mathbf{I}_H)$, and likelihood $y_n\sim\mathcal{N}(\hat{y}_n, \sigma^2)$ with known $\sigma^2 = 1$.
- **(a)** In Person A's two-stage scheme, first optimize $\hat{\mathbf{A}}, \hat{\mathbf{b}}, \hat{\mathbf{w}}$ by MAP, then fix $\hat{\mathbf{A}}, \hat{\mathbf{b}}$ to compute $p(\mathbf{w}\mid\mathcal{D}, \hat{\mathbf{A}}, \hat{\mathbf{b}})$. Write the objective, exact posterior, and one pro/con.
- **(b)** In Person B's joint scheme, write a unified objective to learn $q_{\boldsymbol{\psi}}(\mathbf{w})$, $\hat{\mathbf{A}}$, and $\hat{\mathbf{b}}$ simultaneously (or exact marginal likelihood!). Explain how to optimize it and one pro/con.
- **(c)** What changes for binary classification $y_n \sim \mathrm{Bernoulli}(\sigma(\mathbf{w}^\top\mathbf{h}_n))$?

**Worked Answer:**
- **(a) Two-stage:** Stage 1 maximizes $\ln p(\mathbf{w}) + \sum_{n=1}^N \ln\mathcal{N}(y_n\mid\mathbf{w}^\top g(\mathbf{A}\mathbf{x}_n+\mathbf{b}), 1) = -\frac{1}{2}\|\mathbf{w}\|_2^2 - \frac{1}{2}\sum_n (y_n - \mathbf{w}^\top\mathbf{h}_n)^2 + \text{const.}$ via SGD/Adam. Stage 2 fixes $\mathbf{H} \in \mathbb{R}^{N\times H}$ (rows $\mathbf{h}_n^\top$) and computes the exact conjugate Gaussian posterior:
  $$p(\mathbf{w}\mid\mathcal{D},\hat{\mathbf{A}},\hat{\mathbf{b}}) = \mathcal{N}(\mathbf{w}\mid\mathbf{m}_N, \mathbf{S}_N), \qquad \mathbf{S}_N^{-1} = \mathbf{I}_H + \mathbf{H}^\top\mathbf{H}, \quad \mathbf{m}_N = \mathbf{S}_N\mathbf{H}^\top\mathbf{y}.$$
  *Pro:* Plugs directly into any pre-trained network; closed-form Stage 2. *Con:* Hidden features $\mathbf{h}_n$ were trained assuming deterministic $\mathbf{w}$, ignoring uncertainty (potential feature collapse / overconfidence).
- **(b) Joint scheme:** Because $\mathbf{w}$ is conjugate Gaussian, we can maximize the **exact log marginal likelihood** $\ln p(\mathbf{y}\mid\mathbf{X}, \mathbf{A}, \mathbf{b}) = \ln\mathcal{N}(\mathbf{y}\mid\mathbf{0}, \mathbf{I}_N + \mathbf{H}\mathbf{H}^\top)$ directly via backprop, *or* in general maximize the joint **ELBO**:
  $$\mathcal{L}(\boldsymbol{\psi}, \mathbf{A}, \mathbf{b}) = \sum_{n=1}^N \mathbb{E}_{q_{\boldsymbol{\psi}}(\mathbf{w})}[\ln p(y_n\mid\mathbf{x}_n, \mathbf{w}, \mathbf{A}, \mathbf{b})] - D_{\mathrm{KL}}(q_{\boldsymbol{\psi}}(\mathbf{w})\|p(\mathbf{w})),$$
  using reparameterization gradients w.r.t. $\boldsymbol{\psi}$ and standard autodiff w.r.t. $\mathbf{A}, \mathbf{b}$. *Pro:* Features co-adapt to weight uncertainty; marginal likelihood automatically regularizes overfitting. *Con:* Harder/slower optimization; $\mathbf{I}_N + \mathbf{H}\mathbf{H}^\top$ is $O(N^3)$ (or $O(H^3)$ via Woodbury) and lacks simple unbiased minibatching.
- **(c) Binary classification:** The Bernoulli–sigmoid likelihood is **non-conjugate** to the Gaussian prior, so neither the Stage 2 posterior nor the marginal likelihood is closed form. Use **Laplace approximation** (with scaled-probit predictive) or **BBVI/ELBO** with reparameterization for $q_{\boldsymbol{\psi}}(\mathbf{w})$ (and note that joint MAP+ELBO optimization avoids exact $O(N^3)$ determinants while scaling cleanly to minibatches).

---

#### Q9 — Langevin MH Ratio & SGLD Validity *(Adapted from `comp0171` `past-paper-2024` Q2(d))*
Given target $p(\mathbf{x})$ and gradient $\nabla_{\mathbf{x}}\ln p(\mathbf{x})$: (a) write the MALA proposal $q(\mathbf{x}'\mid\mathbf{x})$ and exact MH acceptance ratio; (b) explain why SGLD drops the MH step and under what conditions it remains asymptotically valid.

**Worked Answer:**
- **(a) MALA:** With noise scale $\epsilon > 0$ (drift step $\eta = \epsilon^2/2$):
  $$q(\mathbf{x}'\mid\mathbf{x}) = \mathcal{N}\!\left(\mathbf{x}'\,\Big|\,\mathbf{x} + \frac{\epsilon^2}{2}\nabla_{\mathbf{x}}\ln p(\mathbf{x}),\; \epsilon^2\mathbf{I}\right).$$
  Because $\nabla_{\mathbf{x}}\ln p(\mathbf{x}) \ne \nabla_{\mathbf{x}'}\ln p(\mathbf{x}')$, the proposal is **asymmetric** and requires the full Hastings correction:
  $$\alpha(\mathbf{x}', \mathbf{x}) = \min\!\left\{1,\; \frac{p(\mathbf{x}')\,\mathcal{N}\big(\mathbf{x}\mid\mathbf{x}' + \frac{\epsilon^2}{2}\nabla\ln p(\mathbf{x}'),\, \epsilon^2\mathbf{I}\big)}{p(\mathbf{x})\,\mathcal{N}\big(\mathbf{x}'\mid\mathbf{x} + \frac{\epsilon^2}{2}\nabla\ln p(\mathbf{x}),\, \epsilon^2\mathbf{I}\big)}\right\}.$$
- **(b) SGLD:** Evaluating $p(\mathbf{x}')/p(\mathbf{x})$ requires summing log-likelihoods over all $N$ training points, defeating minibatching. SGLD skips MH entirely and uses unbiased minibatch gradients $\hat{\mathbf{g}}_t = \nabla\ln\hat{\pi}_B(\mathbf{x}^{(t)})$. It is asymptotically valid (targeting exact $p(\mathbf{x})$) when $\epsilon_t \to 0$ with Robbins–Monro conditions $\sum_t \epsilon_t^2 = \infty$ and $\sum_t \epsilon_t^4 < \infty$ (i.e., $\sum_t \eta_t = \infty, \sum_t \eta_t^2 < \infty$), so the discretization bias and gradient noise become negligible relative to the injected $\epsilon_t\mathbf{z}_t$ noise.

---

#### Q10 — Aleatoric vs. Epistemic Uncertainty in Satellite Segmentation *(Adapted from `comp0171` `past-paper-2022` Q4)*
A U-Net segments $1\text{ m}\times 1\text{ m}$ satellite pixels (color + IR) into sheep ($y_{i,j}=1$) vs. non-sheep ($0$), trained on GPS-collared sheep in grassy UK fields. Classify each error source as **aleatoric** or **epistemic** (with justification), and propose a numerical epistemic uncertainty estimator given approximate weight posterior $q(\boldsymbol{\theta})$:
- **A.** Three sheep stand inside one $1\text{ m}^2$ pixel.
- **B.** Training photos show grassy fields; test predictions fail on rocky terrain.
- **C.** Fields also contain cows and goats that look subtly different from sheep from orbit.
- **D.** Sheep sleeping beneath a tree are occluded by leaves.

**Worked Answer:**
- **A (Aleatoric — spatial resolution limit):** Even an infinite dataset cannot resolve multiple objects collapsed into a single $1\text{ m}^2$ pixel sensor reading (note: it blurs counts, though $y_{i,j}=1$ for "contains ≥1 sheep" is still well-defined!).
- **B (Epistemic — domain shift / data scarcity):** The model has rarely seen rocky-terrain backgrounds, so many parameter settings agree on grass yet disagree on rock; collecting labeled rocky-terrain images reduces this uncertainty.
- **C (Both — primarily Aleatoric if indistinguishable at 1 m resolution, with an Epistemic component if subtle IR/shape cues exist):** If visual+IR spectra truly overlap between species, the ambiguity is irreducible (aleatoric); if distinguishable cues exist but are under-represented in training data, more labeled examples help (epistemic).
- **D (Aleatoric — occlusion / missing observation):** Leaves completely block the signal; adding more training photos of tree canopies cannot reveal an invisible sheep beneath them.
- **Numerical epistemic estimator for pixel $(i,j)$:** Draw $S$ parameter samples $\boldsymbol{\theta}^{(1)},\dots,\boldsymbol{\theta}^{(S)} \sim q(\boldsymbol{\theta})$ and compute the pixelwise probability maps $z_{i,j}^{(s)} = f_{\boldsymbol{\theta}^{(s)}}(\mathbf{X})_{i,j}$. Estimate epistemic uncertainty via either the **sample variance across posterior draws**
  $$\widehat{\mathrm{Var}}_{\mathrm{epi}}[y_{i,j}] = \frac{1}{S}\sum_{s=1}^S \big(z_{i,j}^{(s)} - \bar{z}_{i,j}\big)^2, \qquad \bar{z}_{i,j} = \frac{1}{S}\sum_{s=1}^S z_{i,j}^{(s)},$$
  or the **mutual information (BALD)** in nats: $\hat{I}(y_{i,j};\boldsymbol{\theta}) = H_b(\bar{z}_{i,j}) - \frac{1}{S}\sum_{s=1}^S H_b(z_{i,j}^{(s)})$, where $H_b(p) = -p\ln p - (1-p)\ln(1-p)$. Both vanish when all posterior models agree ($z_{i,j}^{(s)}$ constant) and peak when models strongly disagree.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | `03_VAE_and_Ensemble_Methods.ipynb` (9 cells) | `images/` (20 PNGs, unembedded/outside `03` scope) |
| `MLMI/4F13_Probabilistic_Machine_Learning/` | `03_Probabilistic_Ranking.ipynb` (8 cells; TrueSkill EP & factor-graph recap) | `images/image3_01.png`–`image3_02.png` + 27 PNGs outside `03` |
| `MLMI/MLMI1_Introduction_to_Machine_Learning/` | `03_Classification.ipynb` (8 cells; §§3.6–3.7 Laplace & Bayesian logistic) | `images/` (16 unembedded PNGs) |
| `mphil-intro-module/classification/` | `classification_bayesian.ipynb` (10 cells), `class_1d_datagen.py` (20 lines) | Binary `.npy` datasets (`class_1d_{inputs,labels}.npy`), SVGs/GIFs/PNGs (`logit_probit_scaled.svg`, etc.), and absent linked notebook `../dimensionality_reduction/dimension_intro` |
| `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/` | **2 CW notebooks:** `(Part 2) Bayesian classifiers.ipynb` (51 cells), `(Part 1) Uncertainty quantification.ipynb` (55 cells); **5 official lecture PDFs** (visually verified page-by-page): `week-4-laplace-and-vb.pdf` (72 pp), `week-5-more-variational-inference.pdf` (45 pp), `week-5-model-comparison.pdf` (27 pp), `week-7-deep-learning-inference.pdf` (99 pp), `week-7-uncertainty-quantification.pdf` (35 pp); **2 past-paper PDFs** (visually verified): `past-paper-2022.pdf` (9 pp), `past-paper-2024.pdf` (10 pp) | **2 binary `.pt` files** (`coursework-1/data.pt`, `coursework-2/two_moons.pt` — synthetic fallbacks authored in Lab `L14`); **16 non-M12 official lecture PDFs**; `past-paper-2023.pdf`; `comp0171-lec-notes-melodie-v1.pdf` (161 pp, optional cross-check not needed once official decks were visually verified); 6 unrelated `.ipynb`/`README.md` files; **absent upstream** Weeks 3–5 & 8–10 exercise notebooks (`E-P1-12`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Fix Applied in Chapter 12 |
|---|---|---|
| `E-P0-05` | `mphil-intro-module/classification/classification_bayesian.ipynb` Cell 8 | Fixed in Lab `L14` Milestone 1 (`fit_laplace_1d_logistic`): optimizes **MAP** (includes Gaussian prior precision `np.eye(D)/sigma0_sq`), computes Hessian on the **20 training points** only (not all 40), and **inverts** `Lam_N` to obtain `Sigma_N`. Removed unused broken `probit = norm.cdf(xs)`. |
| `E-P0-29` | `comp0171` CW1 Part 2 (Cell 35) & CW2 Part 1 (Cells 29, 38) | **CW1 Part 2:** replaced `torch.logdet(np.linalg.inv(Cov))` `TypeError` with pure-PyTorch `torch.linalg.slogdet(Cov)` (`+0.5 * logdet_cov`). **CW2 Part 1:** fixed `sgld_step` to update **all** `network.parameters()` (weights and biases); fixed `predict_from_samples` via `nn.utils.vector_to_parameters` (includes `net[4].bias` and restores original network state). Also caught missing $x_1 x_2^2$ term in student's `features_student` cubic expansion (`features_cubic` includes all 10 terms). |
| `E-P1-12` | `comp0171` absent Weeks 3–5 & 8–10 exercise notebooks | Flagged explicitly; Lab `L14` + `WE 12.1–12.6` + `12.Q` cover the full required derivations and implementations self-contained. |
| `E-P1-15` | `comp0171` skipped out-of-scope PDFs (16 decks + `past-paper-2023.pdf` + `melodie-v1.pdf`) | Left tagged **`[UNVERIFIED / SKIPPED]`** without fabricated claims. |

### C. Additional Inline Mathematical & Source Typos Fixed Directly
- **`MLMI/4F10/03_VAE_and_Ensemble_Methods.ipynb`:** Cell 1 omits tilde on second $\boldsymbol{\lambda}$ and drops $p(\mathbf{z})$ in FA auxiliary function; Cell 2 drops `\log` in Gibbs proof and flips inequality direction; Cell 3 chains $\mathcal{L}^{(k)} \ge \mathcal{F}^{(k)} \le \mathcal{F}^{(k+1)} \le \mathcal{L}^{(k+1)}$ (clarified that Variational EM guarantees monotonic ELBO, not log-likelihood); Cell 6 writes majority-vote lower limit $i = N/2$ (corrected to $\lceil M/2\rceil$).
- **`MLMI/4F13/03_Probabilistic_Ranking.ipynb`:** Cell 1 writes `-1 -> Player 1 wins` (fixed to Player 2 wins); Cell 4 omits minus sign / outer parens in $[\tilde{\boldsymbol{\Sigma}}^{-1}]_{i\neq j}$ and writes $+\delta(i-J_g)$ instead of $-\delta(i-J_g)$ in $\tilde{\mu}_i$; Cell 6 Step 0 initializes $\mu^{\tau=0}=0$ instead of precision $\tau^{(0)}=0$; **Cell 6 Step 6 loser mean uses `+` instead of `-`** (demonstrated numerically in Worked Example 12.5A).
- **`MLMI/MLMI1/03_Classification.ipynb`:** Cell 1 writes $-\mathbf{w}_n^\top\mathbf{x}$ instead of $-\mathbf{w}^\top\mathbf{x}_n$; Cell 6 writes $d^2p(z)/dz^2$ instead of $d^2\ln p(z)/dz^2$ and $(z_j-z_{0i})^2$ instead of $(z_i-z_{0i})(z_j-z_{0j})$; Cell 7 drops `^\top\mathbf{x}` on the mean of $p(a)$.
- **`mphil-intro-module/classification/classification_bayesian.ipynb`:** shares Cell 3/6 typos above; Cell 8 uses `cov_0 = np.eye(2)*1` without clarifying variance vs. precision.
- **`comp0171/lectures-notes-official/week-4-laplace-and-vb.pdf`:** p. 2 writes $\sigma(z) = 1/(1+\exp(z))$ (missing minus sign); p. 59 writes $\boldsymbol{\Sigma}=\mathrm{diag}(\boldsymbol{\sigma})$ vs. p. 68 `diag(sigma^2)`.
- **`comp0171/lectures-notes-official/week-5-more-variational-inference.pdf`:** p. 40 pulls $\partial/\partial\theta$ outside $f\ln p$ (breaks REINFORCE product rule); p. 44 writes $\frac{1}{C}\int p(z_d=k,\mathbf{z}_c,\mathcal{D})q_\lambda(\mathbf{z}_c)\,d\mathbf{z}_c$ instead of $\int p(z_d=k\mid\mathbf{z}_c,\mathcal{D})q_\lambda(\mathbf{z}_c)\,d\mathbf{z}_c$.
- **`comp0171/lectures-notes-official/week-7-deep-learning-inference.pdf`:** p. 29 drops factor $\frac{1}{2}$ from $\mathbf{H} = \nabla\nabla\sum(f-y)^2$; p. 67 claims $\hat{\pi}_M$ is unbiased for $\pi$ (strictly, $\ln\hat{\pi}_M$ is unbiased for $\ln\pi$); p. 88 writes $(H+1)D$ instead of $H(D+1)$ parameters for $\mathbf{A}\in\mathbb{R}^{H\times D}, \mathbf{b}\in\mathbb{R}^H$.
- **`comp0171/lectures-notes-official/week-7-uncertainty-quantification.pdf`:** p. 17 writes $\arg\min_{\boldsymbol{\theta}}$ instead of $\arg\max_{\boldsymbol{\theta}}$ for MAP objective.

### D. Verification Environment Note
- **Offline VM constraint:** Neither `torch`, `numpy`, `scipy`, nor `matplotlib` are installed on this VM (no `pip`/`apt`). Every numerical result in Worked Examples 12.1–12.6 and Exercises Q1–Q6 was verified using pure Python 3.12 stdlib (`/tmp/m12_verify/verify_m12_math.py`, exact quadrature agreement `< 1e-9`, algebraic identities `< 1e-13`, MC estimator variances within `< 3%` over $10^5$ draws). All Python code blocks in Lab `L14` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
