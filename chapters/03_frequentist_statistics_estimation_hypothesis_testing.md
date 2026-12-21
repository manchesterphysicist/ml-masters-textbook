# Chapter 03 — Frequentist Statistics, Estimation & Hypothesis Testing

> **Module:** `M03` (Part I — Maths & Stats Foundations) | **Difficulty:** Foundation → Intermediate | **Estimated Reading Time:** 3.5 h | **Lab Time:** 3.0 h | **Companion Lab:** `L02` (*Estimation, K–S & Bootstrap Lab*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, matrix transpose $\mathbf{A}^\top$, positive (semi-)definite matrices, matrix inverses, and quadratic-form gradients.
- **Chapter 02 (`M02`):** probability spaces, canonical distributions (Bernoulli, Binomial, Poisson, Uniform, Gaussian, $\chi^2$, Gamma, Beta), expectation/variance/covariance, change of variables, Tower Rule, and KL divergence.
- Everything additional — convergence modes, LLN, CLT, order statistics, and empirical CDFs — is introduced self-contained in **§03.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Apply convergence in probability/distribution, Markov/Chebyshev bounds, the **Weak Law of Large Numbers (WLLN)**, the **Central Limit Theorem (CLT)**, **order statistics**, and **empirical CDFs (ECDFs)**.
2. Formalize parametric families, test **sufficiency** directly and via the **Fisher–Neyman Factorization Theorem**, prove **Bessel's correction**, and decompose MSE risk into **bias² + variance**.
3. Derive the **OLS** estimator, prove the **Gauss–Markov Theorem (BLUE)**, and connect OLS/MLE to **Bayesian linear Gaussian MAP/MMSE** estimation.
4. Derive **MLEs** (Bernoulli, multivariate Gaussian, Uniform boundary $\mathcal{U}(0,\theta)$, regression/classification vignettes), compute **Fisher information** from the 2nd-order KL Taylor expansion, prove the **Cramér–Rao Lower Bound (CRLB)**, and prove **MLE asymptotic normality**.
5. Construct and evaluate hypothesis tests: **Neyman–Pearson Lemma** (and its KL form), **Chernoff–Stein Lemma**, **Wald**, **Welch $t$**, **one-way ANOVA**, **$\chi^2$**, exact **Binomial**, **two-sample K–S** (asymptotic & permutation), **statistical power**, and sample-size formulas.
6. Compute **Normal, Pivotal, Percentile, and nested Studentized bootstrap CIs**, preserve dependence via **paired resampling**, diagnose the **$\mathcal{U}(0,\theta)$ boundary failure** ($1 - e^{-1}$ point mass), and complete Lab **`L02`**.

---

## `03.0` Prerequisite Bridge: LLN, CLT, Order Statistics & ECDFs

### Unified Notation Bridge

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Dataset & counts | $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ (general $N$ train, $M$ test) | `3F3`: $\mathbf{x}$ obs; `STAT0032`: $n, m$ two-sample sizes |
| Linear model | $\mathbf{y} = \mathbf{X}\boldsymbol{\theta} + \boldsymbol{\varepsilon}$, $\mathbf{X} \in \mathbb{R}^{N \times P}$, $\mathrm{Cov}[\boldsymbol{\varepsilon}] = \sigma_n^2 \mathbf{I}_N$ | `3F3`: $\mathbf{x} = \mathbf{G}\boldsymbol{\theta} + \mathbf{e}$, $\sigma_e^2$ |
| Parameter space | $\Theta \subseteq \mathbb{R}^d$ | `Maths-for-ML`: $\Omega$ (reserved here for sample space) |
| Estimators | $\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}, \hat{\boldsymbol{\theta}}_{\mathrm{MLE}}, \hat{\boldsymbol{\theta}}_{\mathrm{MAP}}, \hat{\boldsymbol{\theta}}_{\mathrm{MMSE}}$ | `3F3`: $\boldsymbol{\theta}^{OLS}, \boldsymbol{\theta}^{ML}$; `Maths-for-ML`: $\hat{\theta}_{\mathrm{MV}}$ |
| Sample variance | $S_n^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X}_n)^2$ (biased); $S_{n-1}^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X}_n)^2$ (unbiased) | `Maths-for-ML`: $S_2, S_2'$ |
| Fisher information | $I(\theta)$ (scalar), $\mathbf{I}(\boldsymbol{\theta})$ (matrix), $I_n(\theta) = n I(\theta)$ | `4F5`: $J(\theta)$ (disambiguated from Mutual Info $I(X;Y)$ by args) |
| Log units & KL | $\ln$ = **nats**, $\log_2$ = **bits**; $D_{\mathrm{KL}}(P \| Q)$ (state units explicitly) | `4F5`: $D_e, D$; `Maths-for-ML`: $\log$ |
| Power vs Type-II error | Power $\beta(\theta) = P_\theta(\text{reject } H_0)$; Type-II error $\beta_{\mathrm{II}} = 1 - \beta(\theta_1)$ | `STAT0032`: $\beta$ = Type-II error |
| Transpose & Euclidean norm | $\mathbf{A}^\top$, $\|\mathbf{x}\|_2$ | `A^T`, bare `|x|` |

### 1. Modes of Convergence, Slutsky's Theorem & WLLN

Let $X_1, X_2, \ldots$ be random variables (or vectors) and let $X$ be a random variable (possibly a constant $c$).

1. **Convergence in probability** ($X_n \xrightarrow{p} X$): for every $\varepsilon > 0$,
   $$\lim_{n \to \infty} P\bigl(\|X_n - X\|_2 > \varepsilon\bigr) = 0.$$
2. **Convergence in distribution** ($X_n \xrightarrow{d} X$): $\lim_{n\to\infty} F_{X_n}(x) = F_X(x)$ at every continuity point $x$ of the limiting CDF $F_X$.
   - $X_n \xrightarrow{p} X \implies X_n \xrightarrow{d} X$. The converse holds when $X = c$ is a constant: $X_n \xrightarrow{d} c \implies X_n \xrightarrow{p} c$.
3. **Continuous Mapping Theorem (CMT):** If $g$ is continuous (or its discontinuity set has probability $0$ under $X$), then $X_n \xrightarrow{p} X \implies g(X_n) \xrightarrow{p} g(X)$ and $X_n \xrightarrow{d} X \implies g(X_n) \xrightarrow{d} g(X)$.
4. **Slutsky's Theorem:** If $X_n \xrightarrow{d} X$ and $Y_n \xrightarrow{p} c$ (a constant), then
   $$X_n + Y_n \xrightarrow{d} X + c, \qquad X_n Y_n \xrightarrow{d} c X, \qquad \frac{X_n}{Y_n} \xrightarrow{d} \frac{X}{c} \quad (c \neq 0).$$

**Markov's Inequality:** For any non-negative random variable $Z \ge 0$ and $a > 0$,
$$P(Z \ge a) \le \frac{\mathbb{E}[Z]}{a}.$$
*Proof:* $Z \ge a\,\mathbf{1}_{\{Z \ge a\}}$. Taking expectations gives $\mathbb{E}[Z] \ge a\,\mathbb{E}[\mathbf{1}_{\{Z \ge a\}}] = a\,P(Z \ge a)$. $\square$

**Chebyshev's Inequality:** If $\mathbb{E}[X] = \mu$ and $\mathrm{Var}[X] = \sigma^2 < \infty$, then for any $\varepsilon > 0$, applying Markov's inequality to $Z = (X - \mu)^2 \ge 0$ with $a = \varepsilon^2$ gives
$$P(|X - \mu| \ge \varepsilon) = P\bigl((X - \mu)^2 \ge \varepsilon^2\bigr) \le \frac{\mathbb{E}[(X - \mu)^2]}{\varepsilon^2} = \frac{\sigma^2}{\varepsilon^2}.$$

**Theorem 3.0.1 (Weak Law of Large Numbers — WLLN):** Let $X_1, X_2, \ldots$ be i.i.d. with mean $\mu$ and finite variance $\sigma^2 < \infty$, and let $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$. Then $\bar{X}_n \xrightarrow{p} \mu$.

*Proof:* By linearity, $\mathbb{E}[\bar{X}_n] = \frac{1}{n}\sum_{i=1}^n \mu = \mu$. By independence, $\mathrm{Var}[\bar{X}_n] = \frac{1}{n^2}\sum_{i=1}^n \mathrm{Var}[X_i] = \frac{\sigma^2}{n}$. Applying Chebyshev's inequality to $\bar{X}_n$ gives, for every $\varepsilon > 0$,
$$P(|\bar{X}_n - \mu| \ge \varepsilon) \le \frac{\mathrm{Var}[\bar{X}_n]}{\varepsilon^2} = \frac{\sigma^2}{n\varepsilon^2} \xrightarrow{n \to \infty} 0. \qquad \square$$
*(Remark: Khinchin's WLLN drops the finite-variance assumption, requiring only $\mathbb{E}[|X_1|] < \infty$, proved via characteristic functions.)*

### 2. Central Limit Theorem (CLT) & Standard Error

**Theorem 3.0.2 (Lindeberg–Lévy CLT):** Let $X_1, X_2, \ldots$ be i.i.d. with mean $\mu$ and finite variance $0 < \sigma^2 < \infty$. Then
$$\frac{\sqrt{n}(\bar{X}_n - \mu)}{\sigma} = \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1).$$
For any statistic $\hat{\theta}_n$, its **standard error** is $\mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}[\hat{\theta}_n]}$. For the sample mean, $\mathrm{se}(\bar{X}_n) = \sigma / \sqrt{n}$, typically estimated by $\widehat{\mathrm{se}}(\bar{X}_n) = S_{n-1} / \sqrt{n}$. Since $S_{n-1} \xrightarrow{p} \sigma$, Slutsky's theorem guarantees $\sqrt{n}(\bar{X}_n - \mu)/S_{n-1} \xrightarrow{d} \mathcal{N}(0, 1)$.

### 3. Order Statistics

Given i.i.d. continuous random variables $X_1, \ldots, X_n$ with CDF $F$ and PDF $f$, the **order statistics** are the sorted values
$$X_{(1)} \le X_{(2)} \le \cdots \le X_{(n)}.$$

- **Sample maximum** $X_{(n)} = \max_i X_i$: since $\{X_{(n)} \le x\} = \bigcap_{i=1}^n \{X_i \le x\}$, independence gives
  $$F_{X_{(n)}}(x) = \bigl[F(x)\bigr]^n, \qquad f_{X_{(n)}}(x) = n\,\bigl[F(x)\bigr]^{n-1} f(x).$$
- **Sample minimum** $X_{(1)} = \min_i X_i$: since $\{X_{(1)} > x\} = \bigcap_{i=1}^n \{X_i > x\}$,
  $$F_{X_{(1)}}(x) = 1 - \bigl[1 - F(x)\bigr]^n, \qquad f_{X_{(1)}}(x) = n\,\bigl[1 - F(x)\bigr]^{n-1} f(x).$$
- **Special case — Uniform $\mathcal{U}(0, \theta)$:** Here $F(x) = x/\theta$ and $f(x) = 1/\theta$ on $[0, \theta]$. Thus $f_{X_{(n)}}(x) = \frac{n x^{n-1}}{\theta^n}\,\mathbf{1}_{[0,\theta]}(x)$, so $X_{(n)} / \theta \sim \mathrm{Beta}(n, 1)$. Direct integration yields:
  $$\mathbb{E}[X_{(n)}] = \int_0^\theta x \cdot \frac{n x^{n-1}}{\theta^n}\,\mathrm{d}x = \frac{n}{n+1}\theta, \qquad \mathbb{E}[X_{(n)}^2] = \int_0^\theta x^2 \cdot \frac{n x^{n-1}}{\theta^n}\,\mathrm{d}x = \frac{n}{n+2}\theta^2,$$
  $$\mathrm{Var}[X_{(n)}] = \left[\frac{n}{n+2} - \left(\frac{n}{n+1}\right)^2\right]\theta^2 = \frac{n\theta^2}{(n+1)^2(n+2)}.$$
  Notice that $\mathrm{Var}[X_{(n)}] = \Theta(n^{-2})$ — an order of magnitude faster than the typical $\Theta(n^{-1})$ rate of regular sample averages.

### 4. Empirical Cumulative Distribution Function (ECDF)

Given $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} F$, the **ECDF** is the step function
$$\hat{F}_n(x) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}_{\{X_i \le x\}}.$$
At any fixed $x \in \mathbb{R}$, $n \hat{F}_n(x) \sim \mathrm{Bin}(n, F(x))$, giving:
$$\mathbb{E}[\hat{F}_n(x)] = F(x), \qquad \mathrm{Var}[\hat{F}_n(x)] = \frac{F(x)\bigl(1 - F(x)\bigr)}{n}, \qquad \hat{F}_n(x) \xrightarrow{p} F(x).$$
Two fundamental uniform convergence guarantees govern the worst-case gap $\sup_{x \in \mathbb{R}} |\hat{F}_n(x) - F(x)|$:
- **Glivenko–Cantelli Theorem:** $\sup_{x \in \mathbb{R}} |\hat{F}_n(x) - F(x)| \xrightarrow{\text{a.s.}} 0$ as $n \to \infty$.
- **Dvoretzky–Kiefer–Wolfowitz (DKW) Inequality (Massart constant):** For all $n \ge 1$ and $\varepsilon > 0$,
  $$P\!\left(\sup_{x \in \mathbb{R}} |\hat{F}_n(x) - F(x)| > \varepsilon\right) \le 2 e^{-2n\varepsilon^2}.$$
  Setting $2e^{-2n\varepsilon^2} = \alpha$ gives the distribution-free simultaneous $(1-\alpha)$ confidence band $\hat{F}_n(x) \pm \varepsilon_n$ with $\varepsilon_n = \sqrt{\frac{1}{2n}\ln(2/\alpha)}$.

### Worked Example 3.0 — Order Statistics, ECDF, Chebyshev vs CLT & DKW
1. **Sample:** $\{0.12, 0.45, 0.67, 0.81, 0.90\}$ drawn i.i.d. from $\mathcal{U}(0, 1)$ ($n = 5$).
   - Order statistics: $X_{(1)} = 0.12, \ldots, X_{(5)} = 0.90$.
   - Exact moments of $X_{(5)}$: $\mathbb{E}[X_{(5)}] = \frac{5}{6} \approx 0.833333$, $\mathrm{Var}[X_{(5)}] = \frac{5}{6^2 \cdot 7} = \frac{5}{252} \approx 0.019841$, $\mathrm{SD}[X_{(5)}] \approx 0.140859$.
   - ECDF evaluations: $\hat{F}_5(0.00) = 0.00$, $\hat{F}_5(0.12) = 0.20$, $\hat{F}_5(0.50) = 0.40$, $\hat{F}_5(0.81) = 0.80$, $\hat{F}_5(0.90) = 1.00$, $\hat{F}_5(1.00) = 1.00$ (right-continuous).
2. **Chebyshev vs CLT:** Let $n = 100$, $\sigma = 1$, $\varepsilon = 0.2$.
   - Chebyshev bound: $P(|\bar{X}_{100} - \mu| \ge 0.2) \le \frac{1}{100 \cdot 0.04} = 0.250000$.
   - CLT approximation: $z = \frac{0.2}{1/\sqrt{100}} = 2.00$, giving $2\bigl(1 - \Phi(2.00)\bigr) \approx 0.045500$ (over $5\times$ tighter than Chebyshev).
3. **DKW 95% simultaneous band ($n = 100, \alpha = 0.05$):**
   $$\varepsilon_{100} = \sqrt{\frac{\ln(2 / 0.05)}{2 \cdot 100}} = \sqrt{\frac{\ln 40}{200}} \approx 0.135810.$$

---

## `03.1` Parametric Families, Sufficiency, Bessel Correction Proof & Bias–Variance Decomposition

### 1. Parametric Statistical Models & Statistics

A **statistical model** is a set $\mathcal{P}$ of candidate probability distributions on a sample space $\mathfrak{X}$. It is **parametric** when indexed by a finite-dimensional parameter vector $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^d$:
$$\mathcal{P} = \{P_{\boldsymbol{\theta}} : \boldsymbol{\theta} \in \Theta\}.$$
The model is **identifiable** if $\boldsymbol{\theta}_1 \neq \boldsymbol{\theta}_2 \implies P_{\boldsymbol{\theta}_1} \neq P_{\boldsymbol{\theta}_2}$. Without identifiability, distinct parameter vectors induce the exact same data distribution and cannot be uniquely recovered even with infinite data.

**Definition 3.1.1 (Statistic):** A **statistic** is a measurable function $T : \mathfrak{X} \to \mathcal{T}$ of the data that does *not* depend on the unknown parameter $\boldsymbol{\theta}$ (or on $P_{\boldsymbol{\theta}}$). Because $X \sim P_{\boldsymbol{\theta}}$ is random, $T(X)$ is itself a random variable with its own sampling distribution, distinct from an observed realization $T(x)$.

Examples: $T_1(x) = \frac{1}{n}\sum_{i=1}^n x_i$, $T_2(x) = x$, $T_3(x) = \min_i x_i$, $T_4(x) = c$ (constant).

### 2. Sufficient Statistics & Fisher–Neyman Factorization

**Definition 3.1.2 (Sufficient Statistic):** A statistic $T(X)$ is **sufficient** for $\boldsymbol{\theta}$ if the conditional distribution of $X$ given $T(X) = t$ does not depend on $\boldsymbol{\theta}$ (for all measurable $A$, $P_{\boldsymbol{\theta}}(X \in A \mid T(X) = t)$ is independent of $\boldsymbol{\theta}$).

Intuitively, once $T(X)$ is known, the remaining detail in the raw sample $X$ behaves like parameter-free noise and carries no additional information about $\boldsymbol{\theta}$.

**Example 3.1.1 (Bernoulli Sufficiency from First Principles):** Let $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(\theta)$, $\theta \in (0, 1)$, and set $T(x) = \sum_{i=1}^n x_i$. Then $T(X) \sim \mathrm{Bin}(n, \theta)$, and for any $x \in \{0, 1\}^n$ and $t \in \{0, \ldots, n\}$:
$$P_\theta\bigl(X = x \mid T(X) = t\bigr) = \frac{\mathbf{1}_{\{T(x)=t\}}\,P_\theta(X = x)}{P_\theta(T(X) = t)} = \frac{\mathbf{1}_{\{T(x)=t\}}\,\theta^t(1-\theta)^{n-t}}{\binom{n}{t}\theta^t(1-\theta)^{n-t}} = \binom{n}{t}^{-1}\mathbf{1}_{\{T(x)=t\}}.$$
All factors of $\theta$ cancel identically, so $T(X) = \sum_{i=1}^n X_i$ is sufficient for $\theta$.

**Theorem 3.1.1 (Fisher–Neyman Factorization Theorem):** Suppose the family $\{P_{\boldsymbol{\theta}} : \boldsymbol{\theta} \in \Theta\}$ admits PMFs or PDFs $p_{\boldsymbol{\theta}}(x)$ (with respect to a common dominating measure). Then $T(X)$ is sufficient for $\boldsymbol{\theta}$ if and only if there exist non-negative measurable functions $g(t; \boldsymbol{\theta})$ and $h(x)$ such that
$$p_{\boldsymbol{\theta}}(x) = h(x)\,g\bigl(T(x); \boldsymbol{\theta}\bigr) \qquad \forall x \in \mathfrak{X},\; \forall \boldsymbol{\theta} \in \Theta.$$

*Proof (discrete case):*
- ($\Leftarrow$) Suppose $p_{\boldsymbol{\theta}}(x) = h(x) g(T(x); \boldsymbol{\theta})$. For any $x$ with $T(x) = t$ and $P_{\boldsymbol{\theta}}(T(X) = t) > 0$,
  $$P_{\boldsymbol{\theta}}(X = x \mid T(X) = t) = \frac{h(x)\,g(t; \boldsymbol{\theta})}{\sum_{x' : T(x')=t} h(x')\,g(t; \boldsymbol{\theta})} = \frac{h(x)}{\sum_{x' : T(x')=t} h(x')},$$
  which does not depend on $\boldsymbol{\theta}$. Hence $T$ is sufficient.
- ($\Rightarrow$) Suppose $T$ is sufficient, so $h(x) := P_{\boldsymbol{\theta}}(X = x \mid T(X) = T(x))$ is free of $\boldsymbol{\theta}$. Define $g(t; \boldsymbol{\theta}) := P_{\boldsymbol{\theta}}(T(X) = t)$. By the product rule, since $\{X = x\} \subseteq \{T(X) = T(x)\}$,
  $$p_{\boldsymbol{\theta}}(x) = P_{\boldsymbol{\theta}}\bigl(X = x \mid T(X) = T(x)\bigr)\,P_{\boldsymbol{\theta}}\bigl(T(X) = T(x)\bigr) = h(x)\,g\bigl(T(x); \boldsymbol{\theta}\bigr). \qquad \square$$

**Two immediate applications:**
- **Gaussian $\mathcal{N}(\mu, \sigma^2)$:** Writing $\sum_{i=1}^n (x_i - \mu)^2 = \sum_{i=1}^n x_i^2 - 2\mu \sum_{i=1}^n x_i + n\mu^2$, the joint density depends on $x$ only through $T(x) = \bigl(\sum_{i=1}^n x_i,\; \sum_{i=1}^n x_i^2\bigr)$ (equivalently $(\bar{x}_n, S_n^2)$), with $h(x) = (2\pi)^{-n/2}$. If $\sigma^2$ is known, $\bar{x}_n$ alone is sufficient for $\mu$.
- **Uniform $\mathcal{U}(0, \theta)$:** $p_\theta(x) = \theta^{-n}\prod_{i=1}^n \mathbf{1}_{\{0 \le x_i \le \theta\}} = \underbrace{\mathbf{1}_{\{x_{(1)} \ge 0\}}}_{h(x)} \cdot \underbrace{\theta^{-n}\,\mathbf{1}_{\{x_{(n)} \le \theta\}}}_{g(x_{(n)}; \theta)}$. Thus $T(X) = X_{(n)} = \max_i X_i$ is sufficient for $\theta$.

### 3. Estimators, Bias, Consistency & Bessel's Correction Proof

Given a target functional $g : \Theta \to \mathbb{R}^k$, an **estimator** is a statistic $\hat{g}(X)$ taking values in (or near) $g(\Theta)$.
- **Bias:** $b_{\hat{g}}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}[\hat{g}(X)] - g(\boldsymbol{\theta})$.
- **Unbiased:** $b_{\hat{g}}(\boldsymbol{\theta}) = \mathbf{0}$ for all $\boldsymbol{\theta} \in \Theta$.
- **Asymptotically unbiased:** $\lim_{n \to \infty} \mathbb{E}_{\boldsymbol{\theta}}[\hat{g}_n(X_1, \ldots, X_n)] = g(\boldsymbol{\theta})$ for all $\boldsymbol{\theta} \in \Theta$.
- **Consistent:** $\hat{g}_n \xrightarrow{p} g(\boldsymbol{\theta})$ as $n \to \infty$ (for every $\varepsilon > 0$, $\lim_{n\to\infty} P_{\boldsymbol{\theta}}(\|\hat{g}_n - g(\boldsymbol{\theta})\|_2 > \varepsilon) = 0$). A sufficient condition is asymptotic unbiasedness plus $\mathrm{Var}[\hat{g}_n] \to 0$ (by Chebyshev's inequality).

For the sample mean $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$ of i.i.d. observations with mean $\mu$ and variance $\sigma^2$:
$$\mathbb{E}[\bar{X}_n] = \mu \quad (\text{unbiased}), \qquad \mathrm{Var}[\bar{X}_n] = \frac{\sigma^2}{n} \xrightarrow{n \to \infty} 0 \quad (\text{consistent}).$$

**Theorem 3.1.2 (Bessel's Correction):** Let $X_1, \ldots, X_n$ ($n \ge 2$) be i.i.d. with mean $\mu$ and finite variance $\sigma^2$. Define
$$S_n^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X}_n)^2, \qquad S_{n-1}^2 = \frac{n}{n-1} S_n^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X}_n)^2.$$
Then $\mathbb{E}[S_n^2] = \frac{n-1}{n}\sigma^2$ (downward bias $-\sigma^2/n$; asymptotically unbiased) and $\mathbb{E}[S_{n-1}^2] = \sigma^2$ (unbiased).

*Proof:* Add and subtract the true mean $\mu$ inside each squared deviation:
$$\begin{aligned}
\sum_{i=1}^n (X_i - \bar{X}_n)^2
&= \sum_{i=1}^n \bigl[(X_i - \mu) - (\bar{X}_n - \mu)\bigr]^2 \\
&= \sum_{i=1}^n (X_i - \mu)^2 - 2(\bar{X}_n - \mu)\underbrace{\sum_{i=1}^n (X_i - \mu)}_{=\,n(\bar{X}_n - \mu)} + n(\bar{X}_n - \mu)^2 \\
&= \sum_{i=1}^n (X_i - \mu)^2 - n(\bar{X}_n - \mu)^2.
\end{aligned}$$
Dividing by $n$ and taking expectations gives:
$$\mathbb{E}[S_n^2] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}\bigl[(X_i - \mu)^2\bigr] - \mathbb{E}\bigl[(\bar{X}_n - \mu)^2\bigr] = \mathrm{Var}[X_1] - \mathrm{Var}[\bar{X}_n] = \sigma^2 - \frac{\sigma^2}{n} = \frac{n-1}{n}\sigma^2.$$
Multiplying both sides by $\frac{n}{n-1}$ gives $\mathbb{E}[S_{n-1}^2] = \frac{n}{n-1}\cdot\frac{n-1}{n}\sigma^2 = \sigma^2$. $\square$

> **Jensen's Inequality Remark ($S_{n-1}$ is *still* biased for $\sigma$!):** Because $g(u) = \sqrt{u}$ is strictly concave on $(0, \infty)$, Jensen's inequality guarantees that for any non-degenerate $S_{n-1}^2$,
> $$\mathbb{E}[S_{n-1}] = \mathbb{E}\!\left[\sqrt{S_{n-1}^2}\right] < \sqrt{\mathbb{E}[S_{n-1}^2]} = \sigma.$$
> For $X_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$, $(n-1)S_{n-1}^2/\sigma^2 \sim \chi^2_{n-1}$, yielding the exact correction factor
> $$\frac{\mathbb{E}[S_{n-1}]}{\sigma} = c_4(n) = \sqrt{\frac{2}{n-1}}\,\frac{\Gamma(n/2)}{\Gamma\bigl((n-1)/2\bigr)} < 1.$$
> Unbiasedness of $S_{n-1}^2$ for $\sigma^2$ does *not* imply unbiasedness of $S_{n-1}$ for $\sigma$.

### 4. Loss Functions, Risk & Bias–Variance Decomposition

A **loss function** $L : \Theta \times \Theta \to \mathbb{R}$ quantifies the cost of estimating $\theta$ by $\hat{\theta}$:
- Quadratic ($L_2$) loss: $L_2(\theta, \hat{\theta}) = \|\theta - \hat{\theta}\|_2^2$.
- Absolute ($L_1$) loss: $L_1(\theta, \hat{\theta}) = \|\theta - \hat{\theta}\|_1$.
- Zero–one ($L_{0\text{-}1}$) loss: $L_{0\text{-}1}(\theta, \hat{\theta}) = \mathbf{1}_{\{\theta \neq \hat{\theta}\}}$.

The **frequentist risk** is the expected loss over repeated draws $X \sim P_\theta$: $R(\theta, \hat{\theta}) = \mathbb{E}_\theta[L(\theta, \hat{\theta}(X))]$.

**Theorem 3.1.3 (Bias–Variance Decomposition of MSE):** For any scalar estimator $\hat{\theta}$ with finite second moment and mean $\bar{\hat{\theta}} = \mathbb{E}_\theta[\hat{\theta}]$,
$$\mathrm{MSE}(\hat{\theta}; \theta) = \mathbb{E}_\theta\bigl[(\hat{\theta} - \theta)^2\bigr] = \mathrm{Var}_\theta[\hat{\theta}] + \bigl(b_{\hat{\theta}}(\theta)\bigr)^2.$$

*Proof:* Insert $\bar{\hat{\theta}}$ and expand:
$$\begin{aligned}
\mathbb{E}_\theta\bigl[(\hat{\theta} - \theta)^2\bigr]
&= \mathbb{E}_\theta\bigl[(\hat{\theta} - \bar{\hat{\theta}} + \bar{\hat{\theta}} - \theta)^2\bigr] \\
&= \mathbb{E}_\theta\bigl[(\hat{\theta} - \bar{\hat{\theta}})^2\bigr] + 2(\bar{\hat{\theta}} - \theta)\underbrace{\mathbb{E}_\theta[\hat{\theta} - \bar{\hat{\theta}}]}_{=\,0} + (\bar{\hat{\theta}} - \theta)^2 \\
&= \mathrm{Var}_\theta[\hat{\theta}] + \bigl(b_{\hat{\theta}}(\theta)\bigr)^2. \qquad \square
\end{aligned}$$
In the vector case $\hat{\boldsymbol{\theta}} \in \mathbb{R}^d$, $\mathbb{E}[\|\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}\|_2^2] = \mathrm{tr}\bigl(\mathrm{Cov}[\hat{\boldsymbol{\theta}}]\bigr) + \|\mathbb{E}[\hat{\boldsymbol{\theta}}] - \boldsymbol{\theta}\|_2^2$. Consequently, an unbiased estimator does *not* automatically minimize MSE; a small deliberate bias can reduce variance by more than $\mathrm{bias}^2$.

### Worked Example 3.1 — Unbiased vs Biased Variance Estimators ($n = 5, \sigma^2 = 4$)
Let $X_1, \ldots, X_5 \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ with $\sigma^2 = 4$. Since $\sum_{i=1}^n (X_i - \bar{X}_n)^2 \sim \sigma^2 \chi^2_{n-1}$, for any estimator $\hat{\sigma}_k^2 = \frac{1}{k}\sum_{i=1}^n (X_i - \bar{X}_n)^2$ we have $\mathbb{E}[\hat{\sigma}_k^2] = \frac{n-1}{k}\sigma^2$ and $\mathrm{Var}[\hat{\sigma}_k^2] = \frac{2(n-1)}{k^2}\sigma^4$ (using $\mathrm{Var}[\chi^2_\nu] = 2\nu$). Differentiating $\mathrm{MSE}(\hat{\sigma}_k^2) = \left[\left(\frac{n-1}{k}-1\right)^2 + \frac{2(n-1)}{k^2}\right]\sigma^4$ with respect to $k$ yields the unique minimum-MSE denominator $k^* = n + 1$.

| Estimator | $k$ | $\mathbb{E}[\hat{\sigma}_k^2]$ | $\mathrm{Bias}$ | $\mathrm{Bias}^2$ | $\mathrm{Var}$ | Exact MSE | MC Mean ($10^5$ trials) | MC MSE ($10^5$ trials) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $S_{n-1}^2$ (`ddof=1`, unbiased) | $4$ | $4.0000$ | $0.0000$ | $0.0000$ | $8.0000$ | **$8.0000$** | $4.0039$ | $8.0231$ |
| $S_n^2$ (`ddof=0`, MLE) | $5$ | $3.2000$ | $-0.8000$ | $0.6400$ | $5.1200$ | **$5.7600$** | $3.2031$ | $5.7699$ |
| $S_{n+1}^2$ (minimum MSE) | $6$ | $2.6667$ | $-1.3333$ | $1.7778$ | $3.5556$ | **$5.3333$** | $2.6692$ | $5.3368$ |

For Jensen's bias at $n = 5$: $c_4(5) = \sqrt{\frac{2}{4}}\frac{\Gamma(5/2)}{\Gamma(2)} = \frac{3\sqrt{2\pi}}{8} \approx 0.939986$, so $\mathbb{E}[S_{n-1}] \approx 1.879971 < \sigma = 2.00$ (MC average over $10^5$ trials: $1.880789$).

---

## `03.2` OLS, Gauss–Markov BLUE Proof & Bayesian Linear MMSE

### 1. The General Linear Model & OLS Derivation

Consider the linear observation model
$$\mathbf{y} = \mathbf{X}\boldsymbol{\theta} + \boldsymbol{\varepsilon}, \qquad \mathbf{y} \in \mathbb{R}^N,\; \mathbf{X} \in \mathbb{R}^{N \times P},\; \boldsymbol{\theta} \in \mathbb{R}^P,\; \boldsymbol{\varepsilon} \in \mathbb{R}^N,$$
where $N \ge P$, the **design matrix** $\mathbf{X}$ is deterministic with full column rank ($\mathrm{rank}(\mathbf{X}) = P$, so $\mathbf{X}^\top\mathbf{X} \succ 0$ is invertible), and the noise satisfies the **Gauss–Markov assumptions** (note: *no* Gaussianity required):
$$\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}, \qquad \mathrm{Cov}[\boldsymbol{\varepsilon}] = \mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top] = \sigma_n^2 \mathbf{I}_N \quad (\text{homoscedastic, uncorrelated}).$$

**Ordinary Least Squares (OLS)** minimizes the sum of squared residuals:
$$J(\boldsymbol{\theta}) = \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|_2^2 = (\mathbf{y} - \mathbf{X}\boldsymbol{\theta})^\top(\mathbf{y} - \mathbf{X}\boldsymbol{\theta}) = \mathbf{y}^\top\mathbf{y} - 2\boldsymbol{\theta}^\top\mathbf{X}^\top\mathbf{y} + \boldsymbol{\theta}^\top\mathbf{X}^\top\mathbf{X}\boldsymbol{\theta}.$$
Taking the gradient and Hessian with respect to $\boldsymbol{\theta}$:
$$\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = 2\mathbf{X}^\top\mathbf{X}\boldsymbol{\theta} - 2\mathbf{X}^\top\mathbf{y}, \qquad \nabla_{\boldsymbol{\theta}}^2 J(\boldsymbol{\theta}) = 2\mathbf{X}^\top\mathbf{X} \succ 0.$$
Since the Hessian is strictly positive definite, setting $\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \mathbf{0}$ yields the **normal equations** $\mathbf{X}^\top\mathbf{X}\boldsymbol{\theta} = \mathbf{X}^\top\mathbf{y}$ and the unique global minimizer:
$$\hat{\boldsymbol{\theta}}_{\mathrm{OLS}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y} = \mathbf{C}\mathbf{y}, \qquad \mathbf{C} := (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top.$$
*(Numerical note from Ch. 01: never invert $\mathbf{X}^\top\mathbf{X}$ explicitly in code; use QR/SVD via `np.linalg.lstsq` to avoid squaring the condition number $\kappa(\mathbf{X})$.)*

**Unbiasedness & Covariance of OLS:**
$$\mathbb{E}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}] = \mathbf{C}\,\mathbb{E}[\mathbf{y}] = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top(\mathbf{X}\boldsymbol{\theta}) = \boldsymbol{\theta},$$
$$\mathrm{Cov}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}] = \mathbf{C}\,\mathrm{Cov}[\boldsymbol{\varepsilon}]\,\mathbf{C}^\top = \sigma_n^2\,\mathbf{C}\mathbf{C}^\top = \sigma_n^2(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1} = \sigma_n^2(\mathbf{X}^\top\mathbf{X})^{-1}.$$

### 2. Gauss–Markov Theorem (OLS is BLUE)

**Theorem 3.2.1 (Gauss–Markov):** Under the linear model $\mathbf{y} = \mathbf{X}\boldsymbol{\theta} + \boldsymbol{\varepsilon}$ with $\mathrm{rank}(\mathbf{X}) = P$, $\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$, and $\mathrm{Cov}[\boldsymbol{\varepsilon}] = \sigma_n^2 \mathbf{I}_N$, the OLS estimator $\hat{\boldsymbol{\theta}}_{\mathrm{OLS}} = \mathbf{C}\mathbf{y}$ is the **Best Linear Unbiased Estimator (BLUE)** — for every other linear unbiased estimator $\hat{\boldsymbol{\theta}} = \mathbf{D}\mathbf{y}$,
$$\mathrm{Cov}[\hat{\boldsymbol{\theta}}] \succeq \mathrm{Cov}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}]$$
in the Loewner (PSD) ordering; equivalently, $\mathrm{Var}[\mathbf{a}^\top \hat{\boldsymbol{\theta}}] \ge \mathrm{Var}[\mathbf{a}^\top \hat{\boldsymbol{\theta}}_{\mathrm{OLS}}]$ for all $\mathbf{a} \in \mathbb{R}^P$.

*Proof:* Write $\mathbf{D} = \mathbf{C} + \boldsymbol{\Delta}$ for some matrix $\boldsymbol{\Delta} \in \mathbb{R}^{P \times N}$.
1. **Unbiasedness constraint:** We require $\mathbb{E}[\mathbf{D}\mathbf{y}] = \boldsymbol{\theta}$ for all $\boldsymbol{\theta} \in \mathbb{R}^P$:
   $$\mathbb{E}[\mathbf{D}\mathbf{y}] = (\mathbf{C} + \boldsymbol{\Delta})\mathbf{X}\boldsymbol{\theta} = \underbrace{\mathbf{C}\mathbf{X}}_{=\,\mathbf{I}_P}\boldsymbol{\theta} + \boldsymbol{\Delta}\mathbf{X}\boldsymbol{\theta} = \boldsymbol{\theta} + \boldsymbol{\Delta}\mathbf{X}\boldsymbol{\theta} = \boldsymbol{\theta} \;\; \forall\boldsymbol{\theta} \iff \boldsymbol{\Delta}\mathbf{X} = \mathbf{0}.$$
2. **Vanishing cross-term:** Using $\boldsymbol{\Delta}\mathbf{X} = \mathbf{0}$ and symmetry of $(\mathbf{X}^\top\mathbf{X})^{-1}$,
   $$\boldsymbol{\Delta}\mathbf{C}^\top = \boldsymbol{\Delta}\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1} = \mathbf{0}, \qquad \mathbf{C}\boldsymbol{\Delta}^\top = (\boldsymbol{\Delta}\mathbf{C}^\top)^\top = \mathbf{0}.$$
3. **Covariance decomposition:** Since $\mathbb{E}[\mathbf{y}\mathbf{y}^\top] = \mathbf{X}\boldsymbol{\theta}\boldsymbol{\theta}^\top\mathbf{X}^\top + \sigma_n^2 \mathbf{I}_N$ and $\mathbf{D}\mathbf{X} = \mathbf{I}_P$,
   $$\begin{aligned}
   \mathrm{Cov}[\hat{\boldsymbol{\theta}}]
   &= \mathbf{D}\,\mathbb{E}[\mathbf{y}\mathbf{y}^\top]\,\mathbf{D}^\top - \boldsymbol{\theta}\boldsymbol{\theta}^\top
    = \sigma_n^2\,\mathbf{D}\mathbf{D}^\top \\
   &= \sigma_n^2(\mathbf{C} + \boldsymbol{\Delta})(\mathbf{C} + \boldsymbol{\Delta})^\top \\
   &= \sigma_n^2\bigl(\mathbf{C}\mathbf{C}^\top + \underbrace{\boldsymbol{\Delta}\mathbf{C}^\top}_{=\,\mathbf{0}} + \underbrace{\mathbf{C}\boldsymbol{\Delta}^\top}_{=\,\mathbf{0}} + \boldsymbol{\Delta}\boldsymbol{\Delta}^\top\bigr) \\
   &= \mathrm{Cov}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}] + \sigma_n^2\,\boldsymbol{\Delta}\boldsymbol{\Delta}^\top.
   \end{aligned}$$
4. **PSD conclusion:** For any $\mathbf{a} \in \mathbb{R}^P$, $\mathbf{a}^\top(\sigma_n^2\boldsymbol{\Delta}\boldsymbol{\Delta}^\top)\mathbf{a} = \sigma_n^2 \|\boldsymbol{\Delta}^\top\mathbf{a}\|_2^2 \ge 0$, with equality for all $\mathbf{a}$ iff $\boldsymbol{\Delta} = \mathbf{0}$ (i.e., $\hat{\boldsymbol{\theta}} = \hat{\boldsymbol{\theta}}_{\mathrm{OLS}}$). $\square$

*(Important scope note: Gauss–Markov restricts to **linear** and **unbiased** estimators. Nonlinear or biased estimators—such as Ridge regression or James–Stein shrinkage—can achieve strictly lower MSE.)*

### 3. Gaussian Linear Model: MLE = OLS & Noise-Variance MLE

If we additionally assume $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I}_N)$, then $\mathbf{y} \mid \boldsymbol{\theta}, \sigma_n^2 \sim \mathcal{N}(\mathbf{X}\boldsymbol{\theta}, \sigma_n^2 \mathbf{I}_N)$ (unit Jacobian from $\boldsymbol{\varepsilon}$ to $\mathbf{y}$). The log-likelihood (in nats) is:
$$\ell(\boldsymbol{\theta}, \sigma_n^2) = -\frac{N}{2}\ln(2\pi\sigma_n^2) - \frac{1}{2\sigma_n^2}(\mathbf{y} - \mathbf{X}\boldsymbol{\theta})^\top(\mathbf{y} - \mathbf{X}\boldsymbol{\theta}).$$
- **Maximizing over $\boldsymbol{\theta}$:** For every $\sigma_n^2 > 0$, maximizing $\ell$ is identical to minimizing $\|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|_2^2$, hence
  $$\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \hat{\boldsymbol{\theta}}_{\mathrm{OLS}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}.$$
- **Maximizing over $\sigma_n^2$:** Substitute $\mathrm{SSE}_{\mathrm{MLE}} := \|\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}\|_2^2$ and differentiate with respect to $v = \sigma_n^2$:
  $$\frac{\partial \ell}{\partial v} = -\frac{N}{2v} + \frac{\mathrm{SSE}_{\mathrm{MLE}}}{2v^2} = 0 \implies \hat{\sigma}_{n,\mathrm{MLE}}^2 = \frac{\mathrm{SSE}_{\mathrm{MLE}}}{N}.$$
  Because fitting $P$ linear parameters absorbs $P$ degrees of freedom ($\mathrm{SSE}_{\mathrm{MLE}}/\sigma_n^2 \sim \chi^2_{N-P}$), $\mathbb{E}[\hat{\sigma}_{n,\mathrm{MLE}}^2] = \frac{N-P}{N}\sigma_n^2$. The unbiased residual variance estimator is $s^2 = \frac{\mathrm{SSE}_{\mathrm{MLE}}}{N - P}$.

### 4. Bayesian Linear Gaussian MAP & General MMSE Theorem

*(Full Bayesian conjugacy and model evidence appear in Ch. 09 [`M09`]; here we bridge directly from `3F3` Estimation Theory.)*

Place a multivariate Gaussian prior $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{m}_0, \mathbf{C}_0)$ ($\mathbf{C}_0 \succ 0$) on the parameter vector, with known noise variance $\sigma_n^2$. By Bayes' rule, $p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\mathbf{y} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})$. Multiplying the log-posterior by $-2$:
$$\begin{aligned}
-2\ln p(\boldsymbol{\theta} \mid \mathbf{y})
&= \frac{1}{\sigma_n^2}(\mathbf{y} - \mathbf{X}\boldsymbol{\theta})^\top(\mathbf{y} - \mathbf{X}\boldsymbol{\theta}) + (\boldsymbol{\theta} - \mathbf{m}_0)^\top\mathbf{C}_0^{-1}(\boldsymbol{\theta} - \mathbf{m}_0) + \mathrm{const.} \\
&= \frac{1}{\sigma_n^2}\left[\boldsymbol{\theta}^\top\underbrace{\bigl(\mathbf{X}^\top\mathbf{X} + \sigma_n^2\mathbf{C}_0^{-1}\bigr)}_{=:\,\boldsymbol{\Phi}}\boldsymbol{\theta} - 2\boldsymbol{\theta}^\top\underbrace{\bigl(\mathbf{X}^\top\mathbf{y} + \sigma_n^2\mathbf{C}_0^{-1}\mathbf{m}_0\bigr)}_{=:\,\boldsymbol{\xi}}\right] + \mathrm{const.}
\end{aligned}$$
Differentiating $\ln p(\boldsymbol{\theta} \mid \mathbf{y})$ (careful with sign!) yields
$$\nabla_{\boldsymbol{\theta}} \ln p(\boldsymbol{\theta} \mid \mathbf{y}) = -\frac{1}{\sigma_n^2}\bigl(\boldsymbol{\Phi}\boldsymbol{\theta} - \boldsymbol{\xi}\bigr) = \mathbf{0} \implies \hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \boldsymbol{\Phi}^{-1}\boldsymbol{\xi} = \bigl(\mathbf{X}^\top\mathbf{X} + \sigma_n^2\mathbf{C}_0^{-1}\bigr)^{-1}\bigl(\mathbf{X}^\top\mathbf{y} + \sigma_n^2\mathbf{C}_0^{-1}\mathbf{m}_0\bigr).$$
Completing the square yields the exact Gaussian posterior:
$$p(\boldsymbol{\theta} \mid \mathbf{y}) = \mathcal{N}\bigl(\hat{\boldsymbol{\theta}}_{\mathrm{MAP}},\; \boldsymbol{\Sigma}_{\mathrm{post}}\bigr), \qquad \boldsymbol{\Sigma}_{\mathrm{post}} = \sigma_n^2\boldsymbol{\Phi}^{-1} = \left(\mathbf{C}_0^{-1} + \frac{1}{\sigma_n^2}\mathbf{X}^\top\mathbf{X}\right)^{-1}.$$

**Theorem 3.2.2 (General MMSE Estimator):** Given a joint model $p(\boldsymbol{\theta}, \mathbf{y})$ with $\mathbb{E}[\|\boldsymbol{\theta}\|_2^2] < \infty$, the estimator minimizing the conditional expected squared error $\mathbb{E}[\|\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}\|_2^2 \mid \mathbf{y}]$ is the **posterior mean**:
$$\hat{\boldsymbol{\theta}}_{\mathrm{MMSE}}(\mathbf{y}) = \mathbb{E}[\boldsymbol{\theta} \mid \mathbf{y}] = \int_{\Theta} \boldsymbol{\theta}\,p(\boldsymbol{\theta} \mid \mathbf{y})\,\mathrm{d}\boldsymbol{\theta}.$$

*Proof:* Let $J(\hat{\boldsymbol{\theta}}) = \int_\Theta \|\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}\|_2^2\,p(\boldsymbol{\theta} \mid \mathbf{y})\,\mathrm{d}\boldsymbol{\theta}$. Differentiating under the integral sign with respect to $\hat{\boldsymbol{\theta}}$ gives
$$\nabla_{\hat{\boldsymbol{\theta}}} J(\hat{\boldsymbol{\theta}}) = \int_\Theta 2(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathbf{y})\,\mathrm{d}\boldsymbol{\theta} = 2\hat{\boldsymbol{\theta}}\underbrace{\int_\Theta p(\boldsymbol{\theta} \mid \mathbf{y})\,\mathrm{d}\boldsymbol{\theta}}_{=\,1} - 2\int_\Theta \boldsymbol{\theta}\,p(\boldsymbol{\theta} \mid \mathbf{y})\,\mathrm{d}\boldsymbol{\theta}.$$
Setting this to $\mathbf{0}$ (with Hessian $\nabla_{\hat{\boldsymbol{\theta}}}^2 J = 2\mathbf{I}_P \succ 0$) gives $\hat{\boldsymbol{\theta}}_{\mathrm{MMSE}} = \mathbb{E}[\boldsymbol{\theta} \mid \mathbf{y}]$. $\square$

*(In fact, since $J(\hat{\boldsymbol{\theta}}) = \mathbb{E}[\|\boldsymbol{\theta} - \mathbb{E}[\boldsymbol{\theta}\mid\mathbf{y}]\|_2^2 \mid \mathbf{y}] + \|\hat{\boldsymbol{\theta}} - \mathbb{E}[\boldsymbol{\theta}\mid\mathbf{y}]\|_2^2$, this requires no differentiability assumptions at all.)*

- **Linear Gaussian equivalence:** Because a multivariate Gaussian's mode equals its mean, $\hat{\boldsymbol{\theta}}_{\mathrm{MMSE}} = \hat{\boldsymbol{\theta}}_{\mathrm{MAP}}$.
- **Limiting regimes:** As the prior becomes diffuse ($\mathbf{C}_0^{-1} \to \mathbf{0}$) or $N \to \infty$ (so $\frac{1}{N}\mathbf{X}^\top\mathbf{X}$ dominates $\frac{\sigma_n^2}{N}\mathbf{C}_0^{-1}$), $\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} \to \hat{\boldsymbol{\theta}}_{\mathrm{OLS}} = \hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$. Setting $\mathbf{m}_0 = \mathbf{0}$ and $\mathbf{C}_0 = \tau^2 \mathbf{I}_P$ gives **Ridge regression** with penalty $\lambda = \sigma_n^2 / \tau^2$.

### Estimator Comparison Table

| Estimator | Noise Distribution Needed? | Prior Used? | Optimality Guarantee | Complexity |
|---|---|---|---|---|
| **OLS** | No (only $\mathbb{E}[\boldsymbol{\varepsilon}]=\mathbf{0}$, $\mathrm{Cov}[\boldsymbol{\varepsilon}]=\sigma_n^2\mathbf{I}_N$) | No | **BLUE** (minimum variance among linear unbiased estimators) | Closed-form QR/SVD |
| **MLE** | Yes ($p(\mathbf{y}\mid\boldsymbol{\theta})$) | No | Asymptotically unbiased, normal, **CRLB-efficient** (regular models) | Closed-form (linear/exp. family) or numerical |
| **Bayesian MAP / MMSE** | Yes ($p(\mathbf{y}\mid\boldsymbol{\theta})$) | Yes ($p(\boldsymbol{\theta})$) | Finite-sample optimal under $0\text{-}1$ (MAP) / $L_2$ (MMSE) Bayes risk | Closed-form if conjugate; else approx./MCMC |

*(Cross-reference: the Einstein–Wiener–Khinchin theorem appearing in `Part-IIA/3F3/Estimation Theory and Inference.md` §I.3 is derived in full alongside DTFTs and Power Spectral Density in **Ch. 04 [`M04`]**.)*

### Worked Example 3.2 — OLS, Perturbation Check & Bayesian Linear MMSE
Let $\mathbf{X} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}$, $\mathbf{y} = \begin{bmatrix} 2 \\ 3 \\ 5 \end{bmatrix}$ ($N = 3, P = 2$), $\sigma_n^2 = 1$, and prior $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$.
1. **OLS:**
   $$\mathbf{X}^\top\mathbf{X} = \begin{bmatrix} 3 & 3 \\ 3 & 5 \end{bmatrix}, \quad (\mathbf{X}^\top\mathbf{X})^{-1} = \frac{1}{6}\begin{bmatrix} 5 & -3 \\ -3 & 3 \end{bmatrix}, \quad \mathbf{X}^\top\mathbf{y} = \begin{bmatrix} 10 \\ 13 \end{bmatrix}.$$
   $$\hat{\boldsymbol{\theta}}_{\mathrm{OLS}} = \frac{1}{6}\begin{bmatrix} 50 - 39 \\ -30 + 39 \end{bmatrix} = \begin{bmatrix} 11/6 \\ 3/2 \end{bmatrix} \approx \begin{bmatrix} 1.833333 \\ 1.500000 \end{bmatrix}, \quad \mathrm{Cov}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}] = \begin{bmatrix} 5/6 & -1/2 \\ -1/2 & 1/2 \end{bmatrix}.$$
   Residuals $\mathbf{r} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\theta}}_{\mathrm{OLS}} = [1/6, -1/3, 1/6]^\top$, $\mathrm{SSE} = 1/6 \approx 0.166667$, giving $\hat{\sigma}_{n,\mathrm{MLE}}^2 = \frac{1/6}{3} = \frac{1}{18} \approx 0.055556$ and unbiased $s^2 = \frac{1/6}{3 - 2} = \frac{1}{6} \approx 0.166667$.
2. **Gauss–Markov check:** Take $\boldsymbol{\Delta} = \begin{bmatrix} 1 & -2 & 1 \\ 0 & 0 & 0 \end{bmatrix}$. Clearly $\boldsymbol{\Delta}\mathbf{X} = \mathbf{0}$, so $\mathbf{D} = \mathbf{C} + \boldsymbol{\Delta}$ is unbiased, and $\mathrm{Cov}[\mathbf{D}\mathbf{y}] - \mathrm{Cov}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}] = \sigma_n^2\boldsymbol{\Delta}\boldsymbol{\Delta}^\top = \begin{bmatrix} 6 & 0 \\ 0 & 0 \end{bmatrix} \succeq 0$ — the intercept variance jumps from $5/6$ to $41/6$!
3. **Bayesian linear MAP / MMSE:** $\boldsymbol{\Phi} = \mathbf{X}^\top\mathbf{X} + \mathbf{I}_2 = \begin{bmatrix} 4 & 3 \\ 3 & 6 \end{bmatrix}$ ($\det \boldsymbol{\Phi} = 15$), so
   $$\boldsymbol{\Sigma}_{\mathrm{post}} = \frac{1}{15}\begin{bmatrix} 6 & -3 \\ -3 & 4 \end{bmatrix} = \begin{bmatrix} 0.400000 & -0.200000 \\ -0.200000 & 0.266667 \end{bmatrix}, \quad \hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \hat{\boldsymbol{\theta}}_{\mathrm{MMSE}} = \boldsymbol{\Sigma}_{\mathrm{post}}\begin{bmatrix} 10 \\ 13 \end{bmatrix} = \begin{bmatrix} 7/5 \\ 22/15 \end{bmatrix} \approx \begin{bmatrix} 1.400000 \\ 1.466667 \end{bmatrix}.$$
   Notice the shrinkage toward $\mathbf{0}$ and the smaller posterior covariance ($\boldsymbol{\Sigma}_{\mathrm{post}} \prec \mathrm{Cov}[\hat{\boldsymbol{\theta}}_{\mathrm{OLS}}]$) reflecting prior precision $\mathbf{I}_2$.

---

## `03.3` MLE Derivations, Asymptotics, Fisher Information & Cramér–Rao Bound

### 1. Likelihood, Log-Likelihood & KL-Divergence Interpretation

Given observed data $\mathcal{D} = \{x_1, \ldots, x_n\}$ modeled as i.i.d. draws from $p_{\boldsymbol{\theta}}(x)$, the **likelihood function** is $\mathcal{L}(\boldsymbol{\theta}) = p_{\boldsymbol{\theta}}(\mathcal{D}) = \prod_{i=1}^n p_{\boldsymbol{\theta}}(x_i)$ viewed as a function of $\boldsymbol{\theta}$ (it is *not* a probability density over $\boldsymbol{\theta}$). The **log-likelihood** (in nats) is $\ell(\boldsymbol{\theta}) = \ln \mathcal{L}(\boldsymbol{\theta}) = \sum_{i=1}^n \ln p_{\boldsymbol{\theta}}(x_i)$. The **Maximum Likelihood Estimator (MLE)** is
$$\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \underset{\boldsymbol{\theta} \in \Theta}{\arg\max}\;\mathcal{L}(\boldsymbol{\theta}) = \underset{\boldsymbol{\theta} \in \Theta}{\arg\max}\;\ell(\boldsymbol{\theta}).$$

**Proposition 3.3.1 (MLE Minimizes Empirical KL Divergence):** On a finite alphabet $\mathcal{A}$ with empirical distribution $\hat{P}_n(a) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}_{\{x_i = a\}}$,
$$\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \underset{\boldsymbol{\theta} \in \Theta}{\arg\min}\;D_{\mathrm{KL}}(\hat{P}_n \| P_{\boldsymbol{\theta}}).$$
*Proof:* Using $\ln \mathcal{L}(\boldsymbol{\theta}) = \sum_{i=1}^n \ln P_{\boldsymbol{\theta}}(x_i) = n \sum_{a \in \mathcal{A}} \hat{P}_n(a)\ln P_{\boldsymbol{\theta}}(a)$,
$$D_{\mathrm{KL}}(\hat{P}_n \| P_{\boldsymbol{\theta}}) = \sum_{a \in \mathcal{A}} \hat{P}_n(a)\ln\frac{\hat{P}_n(a)}{P_{\boldsymbol{\theta}}(a)} = \underbrace{-H(\hat{P}_n)}_{\text{indep. of }\boldsymbol{\theta}} - \frac{1}{n}\ell(\boldsymbol{\theta}).$$
Minimizing $D_{\mathrm{KL}}(\hat{P}_n \| P_{\boldsymbol{\theta}})$ over $\boldsymbol{\theta}$ is therefore identical to maximizing $\ell(\boldsymbol{\theta})$. $\square$

### 2. Core MLE Derivations

#### (a) Bernoulli($p$)
For $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(p)$ with $s = \sum_{i=1}^n x_i$:
$$\mathcal{L}(p) = \prod_{i=1}^n p^{x_i}(1-p)^{1-x_i} = p^s(1-p)^{n-s}, \qquad \ell(p) = s\ln p + (n-s)\ln(1-p).$$
For $0 < s < n$, $\ell'(p) = \frac{s}{p} - \frac{n-s}{1-p} = 0 \implies \hat{p}_{\mathrm{MLE}} = \frac{s}{n} = \bar{x}_n$, and $\ell''(p) = -\frac{s}{p^2} - \frac{n-s}{(1-p)^2} < 0$ confirms a unique global maximum (with boundary maxima $\hat{p} = 0$ if $s = 0$ and $\hat{p} = 1$ if $s = n$).

#### (b) Multivariate Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$
Let $\mathbf{x}_1, \ldots, \mathbf{x}_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ in $\mathbb{R}^d$ with $\boldsymbol{\Sigma} \succ 0$ (assuming $n > d$ so the sample covariance is full rank a.s.). Writing $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$ (precision matrix), the log-likelihood is:
$$\ell(\boldsymbol{\mu}, \boldsymbol{\Lambda}) = -\frac{nd}{2}\ln(2\pi) + \frac{n}{2}\ln|\boldsymbol{\Lambda}| - \frac{1}{2}\sum_{i=1}^n (\mathbf{x}_i - \boldsymbol{\mu})^\top\boldsymbol{\Lambda}(\mathbf{x}_i - \boldsymbol{\mu}).$$
1. **Mean $\boldsymbol{\mu}$:** Differentiating with respect to $\boldsymbol{\mu}$ gives $\nabla_{\boldsymbol{\mu}}\ell = \boldsymbol{\Lambda}\sum_{i=1}^n (\mathbf{x}_i - \boldsymbol{\mu}) = \mathbf{0}$. Since $\boldsymbol{\Lambda} \succ 0$, $\hat{\boldsymbol{\mu}}_{\mathrm{MLE}} = \bar{\mathbf{x}}_n = \frac{1}{n}\sum_{i=1}^n \mathbf{x}_i$ (independent of $\boldsymbol{\Sigma}$!).
2. **Covariance $\boldsymbol{\Sigma}$:** Define the empirical scatter $\mathbf{S}_n = \frac{1}{n}\sum_{i=1}^n (\mathbf{x}_i - \bar{\mathbf{x}}_n)(\mathbf{x}_i - \bar{\mathbf{x}}_n)^\top$. Using the cyclic trace trick $\sum_i (\mathbf{x}_i-\bar{\mathbf{x}}_n)^\top\boldsymbol{\Lambda}(\mathbf{x}_i-\bar{\mathbf{x}}_n) = n\,\mathrm{tr}(\boldsymbol{\Lambda}\mathbf{S}_n)$ and the matrix calculus identities $\nabla_{\boldsymbol{\Lambda}}\ln|\boldsymbol{\Lambda}| = \boldsymbol{\Lambda}^{-1}$ and $\nabla_{\boldsymbol{\Lambda}}\mathrm{tr}(\boldsymbol{\Lambda}\mathbf{S}_n) = \mathbf{S}_n$ (symmetric):
   $$\nabla_{\boldsymbol{\Lambda}}\ell(\bar{\mathbf{x}}_n, \boldsymbol{\Lambda}) = \frac{n}{2}\bigl(\boldsymbol{\Lambda}^{-1} - \mathbf{S}_n\bigr) = \mathbf{0} \implies \hat{\boldsymbol{\Sigma}}_{\mathrm{MLE}} = \hat{\boldsymbol{\Lambda}}_{\mathrm{MLE}}^{-1} = \frac{1}{n}\sum_{i=1}^n (\mathbf{x}_i - \bar{\mathbf{x}}_n)(\mathbf{x}_i - \bar{\mathbf{x}}_n)^\top.$$
   *(For $d = 1$, this reduces to $\hat{\mu}_{\mathrm{MLE}} = \bar{x}_n$ and $\hat{\sigma}^2_{\mathrm{MLE}} = S_n^2$. Global optimality follows because $\ln|\boldsymbol{\Lambda}| - \mathrm{tr}(\boldsymbol{\Lambda}\mathbf{S}_n)$ is strictly concave on $\mathbb{S}_{++}^d$.)*

#### (c) Uniform Boundary Model $\mathcal{U}(0, \theta)$ (Non-Regular!)
Let $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, \theta)$ with $\theta > 0$, and let $X_{(n)} = \max_i X_i$.
$$\mathcal{L}(\theta) = \prod_{i=1}^n \theta^{-1}\mathbf{1}_{\{0 \le x_i \le \theta\}} = \theta^{-n}\,\mathbf{1}_{\{\theta \ge X_{(n)}\}}.$$
Because $\theta^{-n}$ is strictly decreasing on $(0, \infty)$ and $\mathcal{L}(\theta) = 0$ for $\theta < X_{(n)}$, the derivative is *never* zero at the optimum; the maximizer sits on the data-dependent boundary:
$$\hat{\theta}_{\mathrm{MLE}} = X_{(n)}.$$
- **Consistency:** For any $0 < \varepsilon < \theta$, $P(|X_{(n)} - \theta| > \varepsilon) = P(X_{(n)} < \theta - \varepsilon) = \left(\frac{\theta - \varepsilon}{\theta}\right)^n \to 0$.
- **Finite-sample bias:** $\mathbb{E}[X_{(n)}] = \frac{n}{n+1}\theta$, so $b(\theta) = -\frac{\theta}{n+1}$ (the unbiased version is $\frac{n+1}{n}X_{(n)}$).
- **Non-regular asymptotics:** Because the support depends on $\theta$, CLT/CRLB regularity fails. Instead, $n(\theta - X_{(n)}) \xrightarrow{d} \mathrm{Exp}(1/\theta)$ (since $P(n(\theta - X_{(n)}) > t) = (1 - t/(n\theta))^n \to e^{-t/\theta}$).

#### (d) Applied ML Vignettes (`Maths-for-ML` §3.5)
- **Seasonal Gaussian regression:** $Y_i \mid t_i \sim \mathcal{N}\bigl(\theta_0 + \theta_1 t_i^2 + \theta_2\cos(2\pi t_i/12),\; \sigma_n^2\bigr)$ has log-likelihood
  $$\ell(\boldsymbol{\theta}, \sigma_n^2) = -\frac{n}{2}\ln(2\pi\sigma_n^2) - \frac{1}{2\sigma_n^2}\sum_{i=1}^n \bigl(y_i - \theta_0 - \theta_1 t_i^2 - \theta_2\cos(2\pi t_i/12)\bigr)^2,$$
  which is solved in closed form by OLS using basis vector $\boldsymbol{\phi}(t) = [1,\, t^2,\, \cos(2\pi t/12)]^\top$.
- **Logistic regression:** $Y_i \mid \mathbf{x}_i \sim \mathrm{Bern}(\sigma(\theta_0 + \boldsymbol{\theta}_1^\top \mathbf{x}_i))$, with $\sigma(z) = (1+e^{-z})^{-1}$, yields the strictly concave (with non-degenerate $\mathbf{X}$) log-likelihood
  $$\ell(\boldsymbol{\theta}) = \sum_{i=1}^n \Bigl[y_i \ln\sigma(\theta_0 + \boldsymbol{\theta}_1^\top\mathbf{x}_i) + (1 - y_i)\ln\bigl(1 - \sigma(\theta_0 + \boldsymbol{\theta}_1^\top\mathbf{x}_i)\bigr)\Bigr],$$
  which has no closed-form maximizer and is optimized numerically (Ch. 05–06).
- **Latent-variable motivation (2-component GMM):** Observed $x_i \sim p\,\mathcal{N}(x_i \mid \mu_1, \sigma_1^2) + (1-p)\,\mathcal{N}(x_i \mid \mu_2, \sigma_2^2)$ places a *sum inside the log*, breaking closed-form MLE. Introducing binary latents $z_i \in \{0, 1\}$ yields the tractable complete-data log-likelihood
  $$\ell_c(\boldsymbol{\theta}) = \sum_{i=1}^n \Bigl[z_i\bigl(\ln p + \ln\mathcal{N}(x_i \mid \mu_1, \sigma_1^2)\bigr) + (1 - z_i)\bigl(\ln(1-p) + \ln\mathcal{N}(x_i \mid \mu_2, \sigma_2^2)\bigr)\Bigr],$$
  whose conditional expectation drives the EM algorithm (Ch. 08).

### 3. Fisher Information via 2nd-Order KL Taylor Expansion

Let $\mathcal{P} = \{p_\theta : \theta \in \Theta \subseteq \mathbb{R}\}$ be a **regular** parametric family (common support independent of $\theta$; twice continuously differentiable in $\theta$; differentiation and expectation/integration may be interchanged).

Define the **score function** $s(\theta; X) := \frac{\partial}{\partial\theta}\ln p_\theta(X) = \frac{p'_\theta(X)}{p_\theta(X)}$. First, its mean is identically zero:
$$\mathbb{E}_\theta[s(\theta; X)] = \int p'_\theta(x)\,\mathrm{d}x = \frac{\mathrm{d}}{\mathrm{d}\theta}\int p_\theta(x)\,\mathrm{d}x = \frac{\mathrm{d}}{\mathrm{d}\theta}(1) = 0.$$

**Derivation via KL Divergence (in nats):** Fix $\theta'$ close to $\theta$ and write $\Delta(x) := p_\theta(x) - p_{\theta'}(x)$, noting $\int \Delta(x)\,\mathrm{d}x = 0$. Expanding $\ln(1 + u) = u - \frac{1}{2}u^2 + O(u^3)$:
$$\begin{aligned}
D_{\mathrm{KL}}(p_\theta \| p_{\theta'})
&= \int \bigl(p_{\theta'}(x) + \Delta(x)\bigr)\ln\!\left(1 + \frac{\Delta(x)}{p_{\theta'}(x)}\right)\mathrm{d}x \\
&\approx \int \bigl(p_{\theta'}(x) + \Delta(x)\bigr)\left[\frac{\Delta(x)}{p_{\theta'}(x)} - \frac{1}{2}\frac{\Delta(x)^2}{p_{\theta'}(x)^2}\right]\mathrm{d}x \\
&= \underbrace{\int \Delta(x)\,\mathrm{d}x}_{=\,0} + \int \frac{\Delta(x)^2}{p_{\theta'}(x)}\,\mathrm{d}x - \frac{1}{2}\int \frac{\Delta(x)^2}{p_{\theta'}(x)}\,\mathrm{d}x + O(\Delta^3) \\
&= \frac{1}{2}\int p_{\theta'}(x)\left(\frac{p_\theta(x) - p_{\theta'}(x)}{p_{\theta'}(x)}\right)^2 \mathrm{d}x + O(\Delta^3).
\end{aligned}$$
Substituting $p_\theta(x) - p_{\theta'}(x) = (\theta - \theta')p'_{\theta'}(x) + O((\theta - \theta')^2)$ yields the local quadratic geometry of KL divergence:
$$D_{\mathrm{KL}}(p_\theta \| p_{\theta'}) = \frac{1}{2}(\theta - \theta')^2\,I(\theta') + o\!\bigl((\theta - \theta')^2\bigr).$$

**Definition 3.3.1 (Fisher Information):**
$$I(\theta) := \mathbb{E}_\theta\!\left[\left(\frac{p'_\theta(X)}{p_\theta(X)}\right)^2\right] = \mathbb{E}_\theta\!\left[\left(\frac{\partial}{\partial\theta}\ln p_\theta(X)\right)^2\right] = \mathrm{Var}_\theta\bigl[s(\theta; X)\bigr] \ge 0.$$

**Bartlett's Second Identity (curvature form):** Differentiating $\int \frac{\partial}{\partial\theta}\ln p_\theta(x)\,p_\theta(x)\,\mathrm{d}x = 0$ with respect to $\theta$ gives
$$\int \left(\frac{\partial^2}{\partial\theta^2}\ln p_\theta(x)\right)p_\theta(x)\,\mathrm{d}x + \int \left(\frac{\partial}{\partial\theta}\ln p_\theta(x)\right)^2 p_\theta(x)\,\mathrm{d}x = 0 \implies I(\theta) = -\mathbb{E}_\theta\!\left[\frac{\partial^2}{\partial\theta^2}\ln p_\theta(X)\right].$$

**Additivity for i.i.d. samples:** For $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} p_\theta$, the total score is $s_n(\theta; X_{1:n}) = \sum_{i=1}^n s(\theta; X_i)$, a sum of i.i.d. zero-mean random variables. Hence
$$I_n(\theta) = \mathrm{Var}_\theta\!\left[\sum_{i=1}^n s(\theta; X_i)\right] = \sum_{i=1}^n \mathrm{Var}_\theta\bigl[s(\theta; X_i)\bigr] = n\,I(\theta).$$

**Multivariate Fisher Information Matrix ($\boldsymbol{\theta} \in \mathbb{R}^d$):**
$$\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}\!\left[\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(X)\,\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(X)^\top\right] = -\mathbb{E}_{\boldsymbol{\theta}}\!\left[\nabla_{\boldsymbol{\theta}}^2 \ln p_{\boldsymbol{\theta}}(X)\right] \succeq 0, \qquad \mathbf{I}_n(\boldsymbol{\theta}) = n\,\mathbf{I}(\boldsymbol{\theta}).$$

### 4. Cramér–Rao Lower Bound (CRLB)

**Theorem 3.3.1 (Cramér–Rao Lower Bound):** Let $X = (X_1, \ldots, X_n)$ follow a regular family with Fisher information $0 < I_n(\theta) < \infty$, and let $\hat{\theta}(X)$ be *any* estimator with finite variance, mean $m(\theta) := \mathbb{E}_\theta[\hat{\theta}(X)] = \theta + b(\theta)$, and differentiable bias $b'(\theta)$. Then:
$$\mathrm{Var}_\theta[\hat{\theta}] \ge \frac{\bigl[1 + b'(\theta)\bigr]^2}{I_n(\theta)}.$$
For any **unbiased** estimator ($b(\theta) \equiv 0 \implies b'(\theta) = 0$):
$$\mathrm{Var}_\theta[\hat{\theta}] \ge \frac{1}{I_n(\theta)} = \frac{1}{n\,I(\theta)}.$$

*Proof:* Differentiate $m(\theta) = \int \hat{\theta}(x)\,p_\theta(x)\,\mathrm{d}x$ under the integral sign:
$$1 + b'(\theta) = m'(\theta) = \int \hat{\theta}(x)\,\frac{p'_\theta(x)}{p_\theta(x)}\,p_\theta(x)\,\mathrm{d}x = \mathbb{E}_\theta\bigl[\hat{\theta}(X)\,s_n(\theta; X)\bigr].$$
Because $\mathbb{E}_\theta[s_n(\theta; X)] = 0$, we have $\mathrm{Cov}_\theta\bigl[\hat{\theta}(X),\, s_n(\theta; X)\bigr] = \mathbb{E}_\theta\bigl[(\hat{\theta}(X) - m(\theta))\,s_n(\theta; X)\bigr] = 1 + b'(\theta)$. Applying the Cauchy–Schwarz inequality $|\mathrm{Cov}[U, V]|^2 \le \mathrm{Var}[U]\,\mathrm{Var}[V]$:
$$\bigl[1 + b'(\theta)\bigr]^2 \le \mathrm{Var}_\theta[\hat{\theta}]\,\underbrace{\mathrm{Var}_\theta[s_n(\theta; X)]}_{=\,I_n(\theta)} \implies \mathrm{Var}_\theta[\hat{\theta}] \ge \frac{\bigl[1 + b'(\theta)\bigr]^2}{I_n(\theta)}. \qquad \square$$

- **Equality (efficiency):** Achieved iff $\hat{\theta}(X) - m(\theta) = c(\theta)\,s_n(\theta; X)$ almost surely for a deterministic $c(\theta)$ (characteristic of canonical exponential-family parameters). An unbiased estimator achieving the CRLB is called **efficient** (and is automatically UMVUE).
- **Multivariate CRLB:** For an unbiased estimator $\hat{\boldsymbol{\theta}}$ with invertible $\mathbf{I}_n(\boldsymbol{\theta})$, $\mathrm{Cov}_{\boldsymbol{\theta}}[\hat{\boldsymbol{\theta}}] \succeq \mathbf{I}_n(\boldsymbol{\theta})^{-1}$.

### 5. Asymptotic Properties of the MLE

Under standard regularity conditions (identifiability, interior true parameter $\theta_0 \in \mathrm{int}(\Theta)$, smooth 3rd derivatives, $0 < I(\theta_0) < \infty$):

1. **Consistency:** $\hat{\theta}_{\mathrm{MLE}} \xrightarrow{p} \theta_0$ as $n \to \infty$ (intuitively, $\frac{1}{n}\ell_n(\theta) \xrightarrow{p} \mathbb{E}_{\theta_0}[\ln p_\theta(X)] = -H(p_{\theta_0}) - D_{\mathrm{KL}}(p_{\theta_0}\|p_\theta)$, uniquely maximized at $\theta = \theta_0$).
2. **Functional equivariance:** For any transformation $g : \Theta \to \Lambda$ (even non-invertible, defining the induced profile likelihood $\tilde{\mathcal{L}}(\lambda) = \sup_{\theta : g(\theta) = \lambda} \mathcal{L}(\theta)$), the MLE of $g(\theta)$ is $g(\hat{\theta}_{\mathrm{MLE}})$.
3. **Asymptotic normality:**
   $$\sqrt{n}\bigl(\hat{\theta}_{\mathrm{MLE}} - \theta_0\bigr) \xrightarrow{d} \mathcal{N}\bigl(0,\; I(\theta_0)^{-1}\bigr), \qquad \text{multivariate: } \sqrt{n}\bigl(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} - \boldsymbol{\theta}_0\bigr) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0},\; \mathbf{I}(\boldsymbol{\theta}_0)^{-1}\bigr).$$
   *Proof sketch (1D):* Since $\ell'_n(\hat{\theta}_{\mathrm{MLE}}) = 0$, expand $\ell'_n$ around $\theta_0$ via the Mean Value Theorem for some $\tilde{\theta}_n$ between $\theta_0$ and $\hat{\theta}_{\mathrm{MLE}}$:
   $$0 = \ell'_n(\hat{\theta}_{\mathrm{MLE}}) = \ell'_n(\theta_0) + \ell''_n(\tilde{\theta}_n)(\hat{\theta}_{\mathrm{MLE}} - \theta_0) \implies \sqrt{n}(\hat{\theta}_{\mathrm{MLE}} - \theta_0) = \frac{\frac{1}{\sqrt{n}}\ell'_n(\theta_0)}{-\frac{1}{n}\ell''_n(\tilde{\theta}_n)}.$$
   - Numerator: $\frac{1}{\sqrt{n}}\sum_{i=1}^n s(\theta_0; X_i) \xrightarrow{d} \mathcal{N}(0, I(\theta_0))$ by the CLT (mean $0$, variance $I(\theta_0)$).
   - Denominator: Since $\hat{\theta}_{\mathrm{MLE}} \xrightarrow{p} \theta_0 \implies \tilde{\theta}_n \xrightarrow{p} \theta_0$, the WLLN + Bartlett's identity give $-\frac{1}{n}\ell''_n(\tilde{\theta}_n) \xrightarrow{p} -\mathbb{E}_{\theta_0}[\partial_\theta^2 \ln p_{\theta_0}(X)] = I(\theta_0)$.
   - By Slutsky's theorem, the ratio converges in distribution to $\frac{1}{I(\theta_0)}\mathcal{N}(0, I(\theta_0)) = \mathcal{N}\bigl(0, I(\theta_0)^{-1}\bigr)$. $\square$
4. **Asymptotic efficiency:** The asymptotic variance $I(\theta_0)^{-1}/n$ exactly equals the Cramér–Rao lower bound.

### Worked Example 3.3 — Fisher Information & CRLB Comparison

| Distribution | $\ln p_\theta(x)$ (up to const.) | $s(\theta; x)$ | $I(\theta)$ (1 obs.) | CRLB ($n$ obs.) | Evaluated Example |
|---|---|---|---|---|---|
| $\mathrm{Bern}(p)$ | $x\ln p + (1-x)\ln(1-p)$ | $\frac{x - p}{p(1-p)}$ | $\frac{1}{p(1-p)}$ | $\frac{p(1-p)}{n}$ | $p=0.3,\,n=20$: $I \approx 4.7619$, $\mathrm{CRLB} = 0.010500$ (achieved by $\bar{X}_n$) |
| $\mathrm{Poisson}(\lambda)$ | $x\ln\lambda - \lambda$ | $\frac{x}{\lambda} - 1$ | $\frac{1}{\lambda}$ | $\frac{\lambda}{n}$ | $\lambda=4,\,n=20$: $I = 0.2500$, $\mathrm{CRLB} = 0.200000$ (achieved by $\bar{X}_n$) |
| $\mathcal{N}(\mu, \sigma^2)$ ($\sigma^2$ known) | $-\frac{(x-\mu)^2}{2\sigma^2}$ | $\frac{x - \mu}{\sigma^2}$ | $\frac{1}{\sigma^2}$ | $\frac{\sigma^2}{n}$ | $\sigma^2=9,\,n=10$: $I = 0.1111$, $\mathrm{CRLB} = 0.900000$ (achieved by $\bar{X}_n$) |
| $\mathcal{N}(\mu, v)$ ($v=\sigma^2$ unknown, $\mu$ known) | $-\frac{1}{2}\ln v - \frac{(x-\mu)^2}{2v}$ | $\frac{(x-\mu)^2 - v}{2v^2}$ | $\frac{1}{2v^2}$ | $\frac{2v^2}{n}$ | $v=9,\,n=10$: $I \approx 0.006173$, $\mathrm{CRLB} = 16.200000$ |

---

## `03.4` Hypothesis Testing: Neyman–Pearson, Stein's Lemma, Welch $t$, ANOVA, $\chi^2$, Two-Sample K–S & Power

### 1. Formal Framework & Test-Selection Reference

Partition the parameter space as $\Theta = \Theta_0 \sqcup \Theta_1$ to test the **null hypothesis** $H_0 : \theta \in \Theta_0$ against the **alternative hypothesis** $H_1 : \theta \in \Theta_1$. A test specifies a **rejection (critical) region** $R \subseteq \mathfrak{X}^n$ (equivalently a test statistic $T(X)$ and threshold $c$).
- **Type-I error (false positive):** rejecting $H_0$ when true; a test has **size (level) $\alpha$** if $\sup_{\theta \in \Theta_0} P_\theta(X \in R) \le \alpha$.
- **Power function:** $\beta(\theta) := P_\theta(X \in R)$. For $\theta_1 \in \Theta_1$, **Type-II error (false negative)** is $\beta_{\mathrm{II}}(\theta_1) = 1 - \beta(\theta_1)$.
- **$p$-value:** the smallest significance level $\alpha$ at which the observed data would lead to rejecting $H_0$: $p = \sup_{\theta \in \Theta_0} P_\theta\bigl(T(X) \ge T(x_{\mathrm{obs}})\bigr)$ (for upper-tailed $T$).

**Test-Selection Quick-Reference Table** *(transcribed from `STAT0032` `Basics Statistical Tools.ipynb`, Cell 29 inline PNG — `E-P1-17`):*

| Variable Type | Comparing sample statistic to hypothesized population value | Association with a **binary** categorical variable (2 groups) | Association with a categorical variable (**$\ge 3$ groups**) |
|---|---|---|---|
| **Quantitative** | One-sample $t$-test | Two-sample (Welch) $t$-test | One-way ANOVA (+ Tukey's Range Test) |
| **Categorical** | Exact Binomial test | Pearson $\chi^2$ test (independence / goodness-of-fit) | Pearson $\chi^2$ test (independence) |

### 2. Neyman–Pearson Lemma & Relative-Entropy Formulation

Consider a simple hypothesis test between two discrete distributions $P$ and $Q$ on a finite alphabet $\mathcal{A}$ from i.i.d. data $X_1^n = (X_1, \ldots, X_n)$. Let $B_n \subseteq \mathcal{A}^n$ be the region where we declare $P$, with error probabilities
$$e_1^{(n)} = P(\text{declare } P \mid X_1^n \sim Q^n) = Q^n(B_n), \qquad e_2^{(n)} = P(\text{declare } Q \mid X_1^n \sim P^n) = P^n(B_n^c).$$

**Theorem 3.4.1 (Neyman–Pearson Lemma):** For any threshold $T > 0$, define the likelihood-ratio region
$$B_{\mathrm{NP}} = \left\{x_1^n \in \mathcal{A}^n : \frac{P^n(x_1^n)}{Q^n(x_1^n)} \ge T\right\}$$
with errors $e_{1,\mathrm{NP}}^{(n)} = Q^n(B_{\mathrm{NP}})$ and $e_{2,\mathrm{NP}}^{(n)} = P^n(B_{\mathrm{NP}}^c)$. For *any* competing region $B_n \subseteq \mathcal{A}^n$,
$$e_2^{(n)} \le e_{2,\mathrm{NP}}^{(n)} \implies e_1^{(n)} \ge e_{1,\mathrm{NP}}^{(n)}.$$
*(Analogously, for continuous densities $p, q$, replace PMFs by PDFs and sums by integrals.)*

*Proof:* For every $x_1^n \in \mathcal{A}^n$, verify the pointwise inequality
$$\bigl[\mathbf{1}_{B_{\mathrm{NP}}}(x_1^n) - \mathbf{1}_{B_n}(x_1^n)\bigr]\bigl[P^n(x_1^n) - T\,Q^n(x_1^n)\bigr] \ge 0:$$
- If $x_1^n \in B_{\mathrm{NP}} \setminus B_n$: first factor is $+1$, second is $\ge 0$ by definition of $B_{\mathrm{NP}}$.
- If $x_1^n \in B_n \setminus B_{\mathrm{NP}}$: first factor is $-1$, second is $< 0$.
- Otherwise the first factor is $0$.

Summing over all $x_1^n \in \mathcal{A}^n$ yields:
$$\bigl[P^n(B_{\mathrm{NP}}) - P^n(B_n)\bigr] - T\bigl[Q^n(B_{\mathrm{NP}}) - Q^n(B_n)\bigr] \ge 0.$$
Since $P^n(B_{\mathrm{NP}}) - P^n(B_n) = (1 - e_{2,\mathrm{NP}}^{(n)}) - (1 - e_2^{(n)}) = e_2^{(n)} - e_{2,\mathrm{NP}}^{(n)}$, rearranging gives
$$T\bigl(e_1^{(n)} - e_{1,\mathrm{NP}}^{(n)}\bigr) \ge e_{2,\mathrm{NP}}^{(n)} - e_2^{(n)}.$$
Whenever $e_2^{(n)} \le e_{2,\mathrm{NP}}^{(n)}$, the right-hand side is $\ge 0$, and since $T > 0$, we conclude $e_1^{(n)} \ge e_{1,\mathrm{NP}}^{(n)}$. $\square$

**KL-Divergence Reformulation:** Expanding the log-likelihood ratio using the empirical distribution $\hat{P}_n$:
$$\ln\frac{P^n(x_1^n)}{Q^n(x_1^n)} = \sum_{i=1}^n \ln\frac{P(x_i)}{Q(x_i)} = n\sum_{a \in \mathcal{A}} \hat{P}_n(a)\ln\frac{P(a)}{Q(a)} = n\sum_{a \in \mathcal{A}} \hat{P}_n(a)\left[\ln\frac{\hat{P}_n(a)}{Q(a)} - \ln\frac{\hat{P}_n(a)}{P(a)}\right] = n\bigl[D_{\mathrm{KL}}(\hat{P}_n \| Q) - D_{\mathrm{KL}}(\hat{P}_n \| P)\bigr].$$
Hence $B_{\mathrm{NP}} = \bigl\{x_1^n \in \mathcal{A}^n : D_{\mathrm{KL}}(\hat{P}_n \| Q) \ge D_{\mathrm{KL}}(\hat{P}_n \| P) + T'\bigr\}$ with $T' = \frac{1}{n}\ln T$: declare $P$ when the empirical distribution is closer (in KL divergence, with margin $T'$) to $P$ than to $Q$.

### 3. Chernoff–Stein Lemma

What is the fastest possible exponential decay of $e_1^{(n)}$ when $e_2^{(n)}$ is merely required to vanish?

**Theorem 3.4.2 (Chernoff–Stein Lemma):** Let $P \neq Q$ be distributions on finite alphabet $\mathcal{A}$ with $0 < D := D_{\mathrm{KL}}(P \| Q) < \infty$ (in **nats**; equivalently $D_2$ in **bits** gives base $2$).
- **(a) Achievability:** For every $\varepsilon > 0$, there exists a sequence of tests $\{B_n^*\}$ with $e_2^{(n)} \to 0$ as $n \to \infty$ and
  $$e_1^{(n)} \le e^{-n(D - \varepsilon)} \quad \bigl(= 2^{-n(D_2 - \varepsilon_2)}\bigr) \qquad \forall n \ge 1.$$
- **(b) Converse:** For *any* sequence of tests $\{B_n\}$ with $e_2^{(n)} \to 0$ as $n \to \infty$ and every $\varepsilon > 0$,
  $$e_1^{(n)} \ge e^{-n(D + \varepsilon + 1/n)} \quad \bigl(\text{or } 2^{-n(D_2 + \varepsilon_2 + 1/n)} \text{ in bits}\bigr) \qquad \text{for all sufficiently large } n.$$

*Proof (nats):* Define the likelihood-ratio typical set
$$B_n^* = \left\{x_1^n \in \mathcal{A}^n : e^{n(D - \varepsilon)} \le \frac{P^n(x_1^n)}{Q^n(x_1^n)} \le e^{n(D + \varepsilon)}\right\}.$$
- **(a)** Under $X_i \stackrel{\text{i.i.d.}}{\sim} P$, the summands $Z_i = \ln\frac{P(X_i)}{Q(X_i)}$ are i.i.d. with mean $D = D_{\mathrm{KL}}(P\|Q)$. By the WLLN, $\frac{1}{n}\sum_{i=1}^n Z_i \xrightarrow{p} D$, so $e_2^{(n)} = P^n((B_n^*)^c) \to 0$. Moreover, on $B_n^*$ we have $Q^n(x_1^n) \le e^{-n(D - \varepsilon)} P^n(x_1^n)$, so
  $$e_1^{(n)} = Q^n(B_n^*) = \sum_{x_1^n \in B_n^*} Q^n(x_1^n) \le e^{-n(D - \varepsilon)} \underbrace{P^n(B_n^*)}_{\le\,1} \le e^{-n(D - \varepsilon)}.$$
- **(b)** Let $\{B_n\}$ satisfy $e_2^{(n)} = P^n(B_n^c) \to 0$, and let $e_*^{(n)} = P^n((B_n^*)^c) \to 0$. By inclusion–exclusion,
  $$P^n(B_n \cap B_n^*) = P^n(B_n) + P^n(B_n^*) - \underbrace{P^n(B_n \cup B_n^*)}_{\le\,1} \ge 1 - e_2^{(n)} - e_*^{(n)} \xrightarrow{n\to\infty} 1.$$
  Thus, for all sufficiently large $n$, $P^n(B_n \cap B_n^*) \ge e^{-1}$ (in bits, $\ge 1/2 = 2^{-1}$). Since $Q^n(x_1^n) \ge e^{-n(D + \varepsilon)} P^n(x_1^n)$ on $B_n^*$,
  $$e_1^{(n)} = Q^n(B_n) \ge Q^n(B_n \cap B_n^*) \ge e^{-n(D + \varepsilon)} P^n(B_n \cap B_n^*) \ge e^{-n(D + \varepsilon + 1/n)}. \qquad \square$$

### 4. Parametric & Nonparametric Classical Tests

#### (a) Wald Test & Poisson Finite-Sample Audit
To test $H_0 : \theta = \theta_0$ vs $H_1 : \theta \neq \theta_0$ with an asymptotically normal estimator $\hat{\theta}_n$ and consistent standard error $\widehat{\mathrm{se}}_n$, the **Wald statistic** is
$$W = \frac{\hat{\theta}_n - \theta_0}{\widehat{\mathrm{se}}_n} \xrightarrow{d}_{H_0} \mathcal{N}(0, 1).$$
Reject $H_0$ at approximate level $\alpha$ when $|W| > z_{1-\alpha/2} = \Phi^{-1}(1 - \alpha/2)$ ($1.9600$ for $\alpha = 0.05$).

> **Transcribed Exercise Prompt** *(`STAT0032` `Hypothesis Testing.ipynb`, Cell 3 inline PNG, adapted from Wasserman Ch. 10 — `E-P1-17`):*
> Let $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathrm{Poisson}(\lambda)$. Find a size-$\alpha$ Wald test for $H_0 : \lambda = \lambda_0$ versus $H_1 : \lambda \neq \lambda_0$. Now set $\lambda_0 = 1$, $n = 20$, and $\alpha = 0.05$. Simulate $X_1, \ldots, X_n \sim \mathrm{Poisson}(\lambda_0)$, run the Wald test many times, and compare the empirical rejection rate to $0.05$.

For $\mathrm{Poisson}(\lambda)$, $\hat{\lambda}_{\mathrm{MLE}} = \bar{X}_n$ and $I_n(\lambda) = n/\lambda$, so the **parametric Wald SE** is $\widehat{\mathrm{se}}_{\mathrm{param}} = \sqrt{\bar{X}_n / n}$ (reject if $|\bar{X}_n - \lambda_0|/\sqrt{\bar{X}_n/n} > z_{1-\alpha/2}$; handle $\bar{X}_n = 0$ by rejecting since $0$ is infinitely far in Wald units). Using the nonparametric sample SD $S_n/\sqrt{n}$ (`ddof=0`) inflates finite-sample Type-I error markedly because $\bar{X}_n$ and $S_n$ are positively correlated for skewed Poisson data! Across $10{,}000$ simulated draws at $\lambda_0 = 1, n = 20, \alpha = 0.05$:
- Parametric SE $\sqrt{\bar{X}_n/n}$: empirical Type-I error $= 0.0529$
- Nonparametric SE $S_{n-1}/\sqrt{n}$ (`ddof=1`): empirical Type-I error $= 0.0715$
- Nonparametric SE $S_n/\sqrt{n}$ (`ddof=0`): empirical Type-I error $= 0.0805$

#### (b) One-Sample $t$-Test & Welch's Two-Sample $t$-Test
- **One-sample $t$-test** ($H_0: \mu = \mu_0$): $t = \frac{\bar{X}_n - \mu_0}{S_{n-1}/\sqrt{n}} \sim t_{n-1}$ under Gaussian $X_i$.
- **Welch's two-sample $t$-test** ($H_0: \mu_1 = \mu_2$, *unequal variances allowed*):
  $$t_{\mathrm{Welch}} = \frac{\bar{X}_1 - \bar{X}_2}{\sqrt{\frac{S_1^2}{n_1} + \frac{S_2^2}{n_2}}}, \qquad \nu_{\mathrm{Welch}} = \frac{\left(\frac{S_1^2}{n_1} + \frac{S_2^2}{n_2}\right)^2}{\frac{(S_1^2/n_1)^2}{n_1 - 1} + \frac{(S_2^2/n_2)^2}{n_2 - 1}},$$
  where $S_1^2, S_2^2$ are unbiased sample variances (`ddof=1`) and $\nu_{\mathrm{Welch}}$ is the Welch–Satterthwaite degrees of freedom. *(Direction caveat: dividing a two-sided $p$-value by $2$ is only valid when the observed sign of $t_{\mathrm{Welch}}$ matches the one-sided $H_1$; otherwise the one-sided $p$-value is $1 - p_{\text{2-sided}}/2$! Use `alternative='greater'` / `'less'` in SciPy.)*

#### (c) One-Way ANOVA, Pearson's $\chi^2$ & Exact Binomial Test
- **One-way ANOVA** ($k$ groups, $N = \sum_{j=1}^k n_j$ total observations, $H_0: \mu_1 = \cdots = \mu_k$): decomposes total variation $\mathrm{SST} = \mathrm{SSB} + \mathrm{SSW}$, where $\mathrm{SSB} = \sum_{j=1}^k n_j(\bar{X}_j - \bar{X})^2$ ($\mathrm{df}_1 = k - 1$) and $\mathrm{SSW} = \sum_{j=1}^k \sum_{i=1}^{n_j} (X_{ij} - \bar{X}_j)^2$ ($\mathrm{df}_2 = N - k$). Under $H_0$ with i.i.d. homoscedastic Gaussian errors,
  $$F = \frac{\mathrm{SSB}/(k - 1)}{\mathrm{SSW}/(N - k)} \sim F_{k-1,\,N-k}.$$
  A significant omnibus $F$ indicates *at least one* mean differs; follow up with **Tukey's HSD (Range Test)** to control family-wise error across pairwise contrasts.
- **Pearson's $\chi^2$ test of independence** ($r \times c$ contingency table, observed counts $O_{ij}$, expected $E_{ij} = R_i C_j / N$):
  $$X^2 = \sum_{i=1}^r \sum_{j=1}^c \frac{(O_{ij} - E_{ij})^2}{E_{ij}} \xrightarrow{d}_{H_0} \chi^2_{(r-1)(c-1)}.$$
- **Exact Binomial test** ($K \sim \mathrm{Bin}(n, p)$, $H_0: p = p_0$): computes exact discrete tail probabilities via `scipy.stats.binomtest(k, n, p0, alternative=...)` (replacing removed `binom_test`, `E-P1-06`). For $k = 43, n = 500, p_0 = 0.10$: one-sided $P(K \le 43) = 0.166461$; two-sided $p = 0.332314$.

#### (d) Two-Sample Kolmogorov–Smirnov (K–S) Test: Asymptotic & Permutation
Given independent samples $A = \{a_1, \ldots, a_n\} \sim F_A$ and $B = \{b_1, \ldots, b_m\} \sim F_B$, test $H_0: F_A = F_B$ vs $H_1: F_A \neq F_B$ using the supremum ECDF gap:
$$D_{n,m} = \sup_{x \in \mathbb{R}} \bigl|\hat{F}_A(x) - \hat{F}_B(x)\bigr| \ge 0.$$

1. **Asymptotic critical value (continuous $F_A, F_B$):** Under $H_0$, $\sqrt{\frac{nm}{n+m}}\,D_{n,m} \xrightarrow{d} K$ (the Kolmogorov distribution), whose survival function is
   $$Q_{\mathrm{KS}}(z) = P(K > z) = 2\sum_{k=1}^{\infty} (-1)^{k-1} e^{-2k^2 z^2} \approx 2 e^{-2z^2} \quad (\text{leading term}).$$
   Setting $2 e^{-2z_\alpha^2} = \alpha$ gives $z_\alpha = \sqrt{-\frac{1}{2}\ln(\alpha/2)}$, hence the **two-sided critical value**:
   $$D_{\mathrm{crit}}(\alpha) = \sqrt{-\frac{1}{2}\ln\!\left(\frac{\alpha}{2}\right)\cdot\frac{n + m}{nm}}.$$
   *(Critical fix — `E-P0-34`: using $\ln(\alpha)$ instead of $\ln(\alpha/2)$ drops the factor of $2$ in the two-sided tail, effectively doubling the Type-I error rate from $0.05$ to $\approx 0.091$!)*

2. **Permutation K–S test (handles discrete data & ties exactly):** Under $H_0$, all $\binom{n+m}{n}$ partitions of the pooled sample $A \cup B$ into sizes $(n, m)$ are equally likely. Generate $B_{\mathrm{perm}}$ random permutations yielding $\{D^{(b)}\}_{b=1}^{B_{\mathrm{perm}}}$. Because $D_{n,m} \ge 0$ is **already two-sided** (reject only for *large* $D_{n,m}$ — upper tail only!):
   - Critical value at level $\alpha$: the **$(1 - \alpha)$ quantile** (95th percentile for $\alpha = 0.05$), *not* the $(1 - \alpha/2)$ quantile (`E-P0-34`).
   - Exact-calibrated Phipson–Smyth permutation $p$-value (never outputs $0$):
     $$p_{\mathrm{perm}} = \frac{1 + \sum_{b=1}^{B_{\mathrm{perm}}} \mathbf{1}_{\{D^{(b)} \ge D_{\mathrm{obs}}\}}}{B_{\mathrm{perm}} + 1}.$$

### 5. Statistical Power & Sample-Size Planning

For a two-sided $z$-test of $H_0: \mu = \mu_0$ with known $\sigma$, sample size $n$, and critical value $z_{1-\alpha/2}$, the **power function** is:
$$\beta(\mu) = P_\mu\!\left(\left|\frac{\bar{X}_n - \mu_0}{\sigma/\sqrt{n}}\right| > z_{1-\alpha/2}\right) = \left[1 - \Phi\!\left(z_{1-\alpha/2} - \frac{\mu - \mu_0}{\sigma/\sqrt{n}}\right)\right] + \Phi\!\left(-z_{1-\alpha/2} - \frac{\mu - \mu_0}{\sigma/\sqrt{n}}\right).$$
Neglecting the tiny opposite-tail term for a desired minimum detectable effect $\delta = |\mu_1 - \mu_0|$ and Type-II error $\beta_{\mathrm{II}}$ (power $1 - \beta_{\mathrm{II}}$), set $z_{1-\alpha/2} - \frac{\delta}{\mathrm{se}} \approx -z_{1-\beta_{\mathrm{II}}}$:
- **One-sample mean** ($\mathrm{se} = \sigma/\sqrt{n}$):
  $$n_{\text{1-sample}} = \left\lceil \frac{\sigma^2\,(z_{1-\alpha/2} + z_{1-\beta_{\mathrm{II}}})^2}{\delta^2} \right\rceil.$$
- **Two-sample equal-size mean** ($\mathrm{se} = \sigma\sqrt{2/n}$ per group — **factor of 2 larger per group!**):
  $$n_{\text{2-sample/group}} = \left\lceil \frac{2\sigma^2\,(z_{1-\alpha/2} + z_{1-\beta_{\mathrm{II}}})^2}{\delta^2} \right\rceil.$$
  *(Note: `STAT0032` `Basics Statistical Tools.ipynb` Cell 36 omits this factor of $2$, computing the 1-sample formula.)*
- **Two-sample equal-size proportions** ($p_1$ vs $p_2$, $\bar{p} = \frac{p_1+p_2}{2}$):
  $$n_{\text{prop/group}} = \left\lceil \frac{\left[z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta_{\mathrm{II}}}\sqrt{p_1(1-p_1) + p_2(1-p_2)}\right]^2}{(p_1 - p_2)^2} \right\rceil.$$

### Worked Example 3.4 — Stein Rate, Bike-Share K–S (`day.csv`), Power & Welch $t$ (`lead.dat`)
1. **Stein's Lemma (`Bern(0.6)` vs `Bern(0.4)`):**
   $$D_{\mathrm{KL}}(P \| Q) = 0.6\ln\frac{0.6}{0.4} + 0.4\ln\frac{0.4}{0.6} = 0.2\ln(1.5) \approx 0.081093\text{ nats} = 0.116993\text{ bits}.$$
   Leading exponential error bound $e^{-nD}$: $n = 50 \to 1.734 \times 10^{-2}$; $n = 100 \to 3.007 \times 10^{-4}$; $n = 200 \to 9.044 \times 10^{-8}$.
2. **Two-sample K–S on `STAT0032/Group Project/day.csv`** (Spring `season==2`: $n = 184$, $182$ unique / $2$ duplicates, mean $4992.33$, SD $1695.98$; Summer `season==3`: $m = 188$, $188$ unique / $0$ duplicates, mean $5644.30$, SD $1459.80$; $\alpha = 0.05$):
   - Observed statistic: $D_{n,m} = 0.182239$ ($z_{\mathrm{KS}} = 1.757344$, asymptotic $p = 0.004155$).
   - Fixed asymptotic $D_{\mathrm{crit}}(\ln(\alpha/2)) = 0.140837$ *(vs buggy $\ln(\alpha)$: $0.126917$)*.
   - Permutation K–S ($B_{\mathrm{perm}} = 500$, seed `0`): fixed $95\%$ quantile $= 0.142235$ *(vs buggy $97.5\%$ quantile: $0.153408$)*, Phipson–Smyth $p_{\mathrm{perm}} = 0.003992$ *(raw $p = 0.002000$)*. Both reject $H_0$.
   - **Null Type-I calibration check** ($n = m = 100$, $2{,}000$ Gaussian null pairs, $\alpha = 0.05$): fixed $\ln(\alpha/2)$ rejects $4.75\%$ ($\approx 5\%$) vs buggy $\ln(\alpha)$ rejecting $9.10\%$!
3. **Power & sample size** ($\mu_0 = 0, \sigma = 10, n = 100, \alpha = 0.05$): $\beta(0.0) = 0.050000$, $\beta(1.0) = 0.170075$, $\beta(2.0) = 0.516005$, $\beta(3.0) = 0.850839$. For $\sigma = 3, \delta = 0.25, \alpha = 0.05, \text{power} = 0.80$: $n_{\text{1-sample}} = 1131$ vs $n_{\text{2-sample/group}} = 2261$. For proportions $p_1 = 0.20, p_2 = 0.25$: unpooled formula gives $1094$/group (Cohen's $h$ arcsine formula in `statsmodels`: $1092$/group).
4. **Welch $t$-test on `lead.dat`** ($n_1 = n_2 = 33$; Treatment mean $31.8485$, SD $14.4073$; Control mean $15.8788$, SD $4.5398$): $t_{\mathrm{Welch}} = 6.073163$, $\nu_{\mathrm{Welch}} = 38.2926$, two-sided $p = 4.39 \times 10^{-7}$, one-sided ($H_1: \mu_T > \mu_C$) $p = 2.19 \times 10^{-7}$.

---

## `03.5` Bootstrap Confidence Intervals & Boundary Failure on $\mathcal{U}(0, \theta)$

### 1. Frequentist Confidence Intervals & Two Classic Traps

A $(1-\alpha)$ **confidence interval** is a random interval $C_n(X) = [L_n(X), U_n(X)]$ satisfying $P_\theta\bigl(\theta \in C_n(X)\bigr) \ge 1 - \alpha$ for all $\theta \in \Theta$. (The interval is random; $\theta$ is fixed.)

- **Wald CI:** $[\hat{\theta}_n - z_{1-\alpha/2}\widehat{\mathrm{se}}_n,\; \hat{\theta}_n + z_{1-\alpha/2}\widehat{\mathrm{se}}_n]$. On `newcomb.dat` ($n = 66$ speed-of-light measurements): $\bar{x} = 299833.5525$, $s^2 = 16906.6915$, $\widehat{\mathrm{se}} = 16.0051$, giving $95\%$ CI $[299802.18,\; 299864.92]$.
- **Boundary-parameter trap:** If $\theta \ge 0$ is constrained and $\hat{\mu} = \max(0, \bar{X}_n)$, the sampling distribution is a censored mixture with a point mass at $0$, invalidating symmetric Wald intervals.
- **Post-selection ("test, then infer") trap:** Computing a CI *only* after passing a hypothesis test (e.g., conditioning on $|\sqrt{n}\bar{X}_n| < z_{1-\alpha/2}$) alters the sampling distribution and destroys nominal $(1-\alpha)$ coverage.

### 2. The Bootstrap Principle & Four Bootstrap CIs

Let $T_n = \hat{\theta}(X_1, \ldots, X_n)$ estimate $\theta = T(F)$. The **bootstrap** approximates the unknown distribution $F$ by a plug-in estimate $\hat{F}$:
- **Nonparametric bootstrap:** $\hat{F} = \hat{F}_n$ (draw $X_1^*, \ldots, X_n^* \stackrel{\text{i.i.d.}}{\sim} \hat{F}_n$, i.e., sample $n$ rows *with replacement* from the observed dataset).
- **Parametric bootstrap:** $\hat{F} = P_{\hat{\theta}_{\mathrm{MLE}}}$ (draw $X_1^*, \ldots, X_n^* \stackrel{\text{i.i.d.}}{\sim} P_{\hat{\theta}_{\mathrm{MLE}}}$).

Repeat $B$ times ($b = 1, \ldots, B$, typically $B \ge 1{,}000$) to obtain replicates $\hat{\theta}^{*(1)}, \ldots, \hat{\theta}^{*(B)}$ with mean $\bar{\theta}^* = \frac{1}{B}\sum_{b=1}^B \hat{\theta}^{*(b)}$.

**Bootstrap Standard Error (`E-P0-34`):**
$$\widehat{\mathrm{se}}_{\mathrm{boot}} = \sqrt{\frac{1}{B - 1}\sum_{b=1}^B \bigl(\hat{\theta}^{*(b)} - \bar{\theta}^*\bigr)^2} \qquad \bigl(\texttt{np.std(theta\_star, ddof=1)}\bigr).$$
*Never* use `scipy.stats.sem(theta_star)`: that divides by an extra $\sqrt{B}$ (measuring Monte Carlo noise in $\bar{\theta}^*$ rather than the sampling SD of $\hat{\theta}_n$), shrinking CIs by $\sqrt{1000} \approx 31.62\times$!

**Paired / multivariate resampling (`E-P0-34`):** When each subject $i$ provides a tuple $\mathbf{w}_i = (P_i, O_i, N_i)$, resample **subject indices** $i_1^*, \ldots, i_n^* \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}\{1,\ldots,n\}$ and keep tuples intact. Resampling columns independently destroys within-subject correlation.

Let $\hat{q}_\gamma$ denote the $\gamma$-quantile of $\{\hat{\theta}^{*(b)}\}_{b=1}^B$. The four standard $(1 - \alpha)$ bootstrap CIs are:

1. **Normal interval** (assumes $\hat{\theta}_n - \theta \approx \mathcal{N}(0, \mathrm{se}^2)$):
   $$C_{\mathrm{norm}} = \bigl[\hat{\theta}_n - z_{1-\alpha/2}\,\widehat{\mathrm{se}}_{\mathrm{boot}},\;\; \hat{\theta}_n + z_{1-\alpha/2}\,\widehat{\mathrm{se}}_{\mathrm{boot}}\bigr].$$
2. **Pivotal (basic) interval:** Approximates the law of the pivot $R_n = \hat{\theta}_n - \theta$ by $R_n^* = \hat{\theta}^* - \hat{\theta}_n$, whose $\gamma$-quantile is $r_\gamma^* = \hat{q}_\gamma - \hat{\theta}_n$. Inverting $P(r_{\alpha/2}^* \le \hat{\theta}_n - \theta \le r_{1-\alpha/2}^*) \approx 1 - \alpha$ **reflects** the quantiles:
   $$C_{\mathrm{piv}} = \bigl[\hat{\theta}_n - r_{1-\alpha/2}^*,\;\; \hat{\theta}_n - r_{\alpha/2}^*\bigr] = \bigl[2\hat{\theta}_n - \hat{q}_{1-\alpha/2},\;\; 2\hat{\theta}_n - \hat{q}_{\alpha/2}\bigr].$$
3. **Percentile interval:** Directly takes the bootstrap quantiles (transformation-equivariant under monotone maps):
   $$C_{\mathrm{pct}} = \bigl[\hat{q}_{\alpha/2},\;\; \hat{q}_{1-\alpha/2}\bigr].$$
   *(Matches $C_{\mathrm{piv}}$ only when the bootstrap distribution is symmetric around $\hat{\theta}_n$.)*
4. **Studentized pivotal (bootstrap-$t$) interval:** Uses the asymptotically pivotal statistic $t^* = (\hat{\theta}^* - \hat{\theta}_n)/\widehat{\mathrm{se}}^*$, where each $\widehat{\mathrm{se}}^{*(b)}$ is computed by an *inner* bootstrap of size $B_{\mathrm{in}}$ on resample $b$ (`np.std(..., ddof=1)`). Letting $\hat{t}_\gamma$ be the $\gamma$-quantile of $\{t^{*(b)}\}_{b=1}^B$:
   $$C_{\mathrm{stud}} = \bigl[\hat{\theta}_n - \hat{t}_{1-\alpha/2}\,\widehat{\mathrm{se}}_{\mathrm{boot}},\;\; \hat{\theta}_n - \hat{t}_{\alpha/2}\,\widehat{\mathrm{se}}_{\mathrm{boot}}\bigr].$$
   Achieves second-order accuracy $O(n^{-1})$ coverage error (vs $O(n^{-1/2})$ for Normal/Percentile), at the cost of $B \cdot B_{\mathrm{in}}$ evaluations and sensitivity to near-zero $\widehat{\mathrm{se}}^*$.

### 3. Proof: Nonparametric Bootstrap Failure on $\mathcal{U}(0, \theta)$

Let $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, \theta)$ with $\hat{\theta}_n = X_{(n)} = \max_i X_i$. Consider drawing a nonparametric bootstrap sample $X_1^*, \ldots, X_n^*$ with replacement from $\{X_1, \ldots, X_n\}$, and let $\hat{\theta}_n^* = \max_i X_i^*$.

Since the continuous sample has distinct values almost surely, $\hat{\theta}_n^* = \hat{\theta}_n$ iff the unique maximum $X_{(n)}$ is drawn **at least once**:
$$P^*\bigl(\hat{\theta}_n^* = \hat{\theta}_n\bigr) = 1 - P^*\bigl(\text{never pick } X_{(n)}\bigr) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - e^{-1} \approx 0.632121.$$
Therefore, the rescaled bootstrap pivot $W_n^* = n(\hat{\theta}_n - \hat{\theta}_n^*)/\hat{\theta}_n$ puts a discrete spike of mass $1 - e^{-1} \approx 0.6321$ at $0$ in the limit—whereas the true pivot $W_n = n(\theta - \hat{\theta}_n)/\theta \xrightarrow{d} \mathrm{Exp}(1)$ is strictly continuous with $P(W_n = 0) = 0$! Hence the **nonparametric bootstrap is inconsistent** for boundary extrema.

By contrast, the **parametric bootstrap** draws $X_i^* \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, \hat{\theta}_n)$, so $P^*(\hat{\theta}_n^* = \hat{\theta}_n) = 0$ and $n(\hat{\theta}_n - \hat{\theta}_n^*)/\hat{\theta}_n \xrightarrow{d} \mathrm{Exp}(1)$, recovering exact consistency.

### Worked Example 3.5 — Paired Bioequivalence Bootstrap (`placebo.dat`) & $\mathcal{U}(0, \theta)$
The `placebo.dat` crossover trial records $n = 8$ subjects across `(placebo, old, new)`. Define paired differences $Y_i = \text{new}_i - \text{old}_i$ and $Z_i = \text{old}_i - \text{placebo}_i$, and the bioequivalence ratio $\theta = \mathbb{E}[Y]/\mathbb{E}[Z]$ (FDA benchmark $|\theta| \le 0.20$).
- Observed means: $\bar{Y} = -463.2500$, $\bar{Z} = 6342.3750 \implies \hat{\theta} = -463.25 / 6342.375 = -0.073040$.
- Paired bootstrap ($B = 1{,}000$, inner $B_{\mathrm{in}} = 200$, seed `42`):

| Method | SE Used | 95% CI | Diagnostic |
|---|---:|---|---|
| **Normal (fixed, paired)** | $0.102831$ | $[-0.2746,\; 0.1285]$ | Uses `np.std(..., ddof=1)` on paired rows |
| Normal (**buggy `stats.sem`**) | $0.003252$ | $[-0.0794,\; -0.0667]$ | **$31.62\times$ too narrow** ($\sqrt{1000}$ error!) |
| **Pivotal (fixed, paired)** | — | $[-0.3083,\; 0.0974]$ | Reflects quantiles around $\hat{\theta}$ |
| **Percentile (fixed, paired)** | — | $[-0.2435,\; 0.1623]$ | Direct bootstrap quantiles |
| **Studentized (fixed, $B_{\mathrm{in}}=200$)** | $0.102831$ | $[-0.2651,\; 0.5336]$ | Wide right tail from small $n=8$ inner denominators |
| Unpaired columns (**buggy**) | $3.718539$ | — | **$36.16\times$ inflated SE** (destroys pairing, near-zero $\bar{Z}^*$) |

- **$\mathcal{U}(0, \theta)$ boundary check ($n = 50$):** Exact $P^*(\hat{\theta}^* = \hat{\theta}) = 1 - (49/50)^{50} = 0.635830$ (limit $1 - e^{-1} = 0.632121$; MC over $5{,}000$ draws: $0.6334$).

---

## Companion Lab (`L02`) — *Estimation, K–S & Bootstrap Lab*

### Environment & Data Setup
- **Stack:** Python 3.10+, `numpy`, `pandas`, `scipy` ($\ge 1.11$), `statsmodels`, `matplotlib`, `seaborn` (plus optional `wquantiles`; a pure-NumPy `weighted_median` helper is included so zero extra packages are required).
- **Paths (`E-P2-07`):** Never hardcode Windows paths like `C:\Users\...`. Read datasets via `DATA_DIR = Path(os.environ.get("STAT0032_DATA_DIR", "data"))`. The `placebo.dat` table ($n = 8$) is embedded inline in the lab so Milestone 3 runs standalone anywhere; Milestones 2 and 4 include clean synthetic fallbacks when `day.csv` or `lead.dat` are absent.
- **API Modernization (`E-P1-06`):** Replace removed `scipy.stats.binom_test` with `scipy.stats.binomtest`; replace `Series.append` with `pd.concat`; pass `scale=0.2` (not positional `loc=0.2`) to `scipy.stats.expon.rvs`; replace `seaborn.distplot` with `seaborn.histplot(..., kde=True)`.

### Milestone 1 — MLE, Bessel Bias/MSE Sweep & Modernized Stats APIs
- **Task:**
  1. Write `variance_estimator_mc(n=5, sigma2=4.0, n_trials=50_000, seed=42)` returning empirical mean, bias, variance, and MSE for $S_{n-1}^2$ (`ddof=1`), $S_n^2$ (`ddof=0`), and $S_{n+1}^2$ (`k = n + 1`), and verify against analytical formulas from Example 3.1.
  2. Plot the Bernoulli likelihood $\mathcal{L}(p) = p^k(1-p)^{N-k}$ ($k=7, N=10$) marking $\hat{p}_{\mathrm{MLE}} = 0.70$.
  3. Implement a pure-NumPy `weighted_median(values, weights)` and run modernized `scipy.stats.expon.rvs(scale=0.2, size=1000)`, `scipy.stats.binomtest(43, 500, 0.10)`, and `pd.concat` demos.
- **Hints:** Vectorize `(n_trials, n)` draws and sum squared deviations along `axis=1`. For `weighted_median`, sort by `values`, compute normalized cumulative weights, and return the first value reaching `>= 0.5`.
- **Expected Shapes & Outputs:** `draws.shape == (50000, 5)`; MSE ordering `S_{n+1}^2 (~5.33) < S_n^2 (~5.76) < S_{n-1}^2 (~8.00)`; `expon` sample mean $\approx 0.20$; `binomtest` two-sided $p \approx 0.3323$, one-sided (`'less'`) $p \approx 0.1665$.

### Milestone 2 — Two-Sample K–S Test (Asymptotic vs Permutation)
- **Task:**
  1. Implement `ks_statistic(a, b)` using `np.sort` and `np.searchsorted(..., side="right")` (exact step-function evaluation, $O((n+m)\log(n+m))$ instead of nested loops).
  2. Implement `continuous_ks(a, b, alpha=0.05)` returning `(d_obs, d_crit, p_val)` using **`np.log(alpha / 2.0)`** (`E-P0-34`).
  3. Implement `permutation_ks(a, b, alpha=0.05, n_perm=500, seed=0)` returning `(d_obs, d_crit, p_perm, d_null)` using the **`1.0 - alpha`** quantile and Phipson–Smyth $p$-value `(1 + np.sum(d_null >= d_obs)) / (n_perm + 1)` (`E-P0-34`).
  4. Run on `day.csv` (`season==2` vs `season==3`, or synthetic fallback), and verify null Type-I error $\approx 0.05$ on $500$ null Gaussian pairs ($n = m = 100$).
- **Hints:** Pool via `np.concatenate([a, b])`; evaluate `fa` and `fb` at every point in the sorted pooled array; remember `np.quantile(d_null, 1.0 - alpha)`.
- **Expected Shapes & Outputs:** `d_null.shape == (500,)`; on `day.csv`: `d_obs ≈ 0.1822`, `d_crit_asym ≈ 0.1408`, `p_asym ≈ 0.0042`, `d_crit_perm ≈ 0.1422`, `p_perm ≈ 0.0040`; null rejection rate in $[0.03, 0.07]$.

### Milestone 3 — Paired Bioequivalence Bootstrap (`placebo.dat`)
- **Task:**
  1. Load `placebo.dat` ($8 \times 4$: `subject, placebo, old, new`) and compute paired vectors `y = new - old` and `z = old - placebo`, plus `theta_hat = y.mean() / z.mean()`.
  2. Implement `paired_bootstrap_cis(y, z, alpha=0.05, B=1000, B_inner=200, seed=42)` that resamples **subject indices jointly** (`E-P0-34`), uses **`np.std(..., ddof=1)`** (`E-P0-34`) for both outer and inner SEs, guards against `z_bar == 0`, and returns a dict with `theta_hat`, `se_boot`, `normal`, `pivotal`, `percentile`, and `studentized` CIs.
- **Hints:** Vectorize the inner loop by sampling `inner_idx` with shape `(B_inner, n)` and computing `y_b[inner_idx].mean(axis=1) / z_b[inner_idx].mean(axis=1)`.
- **Expected Shapes & Outputs:** `y.shape == (8,)`, `theta_star.shape == (1000,)`, `theta_hat ≈ -0.0730`, `se_boot ≈ 0.103` (NOT `0.0033`!), `pivotal` reflects `percentile` around `theta_hat`.

### Milestone 4 — Power Curve, Poisson Wald Audit, Sample Size & $\mathcal{U}(0, \theta)$ Boundary Check
- **Task:**
  1. Implement `two_sided_z_power(mu_vals, mu0=0.0, sigma=10.0, n=100, alpha=0.05)` (analytical) and verify against $2{,}000$ MC draws at $\mu \in \{0, 1, 2, 3\}$.
  2. Run the Poisson($\lambda_0=1, n=20$) Wald Type-I error simulation comparing parametric SE $\sqrt{\bar{X}/n}$ vs nonparametric `ddof=1` SE.
  3. Implement `sample_size_mean(alpha, beta_ii, sigma, delta, two_sample=True)` (explicitly separating 1-sample vs 2-sample factor of 2) and `sample_size_proportions(alpha, beta_ii, p1, p2)`.
  4. Compare nonparametric vs parametric bootstrap distributions of $\hat{\theta} = \max_i X_i$ on $X \sim \mathcal{U}(0, 1)$ ($n = 50, B = 2{,}000$), asserting the nonparametric point-mass frequency at $\hat{\theta}$ is close to $1 - (1 - 1/n)^n \approx 0.6358$ while the parametric frequency is `0.0`.
- **Hints:** Use `stats.norm.sf` for upper tails to avoid catastrophic cancellation.
- **Expected Shapes & Outputs:** `beta(0.0) == 0.05`, `beta(1.0) ≈ 0.1701`, `beta(3.0) ≈ 0.8508`; `sample_size_mean(0.05, 0.20, 3.0, 0.25, two_sample=False) == 1131`, `two_sample=True` gives `2261`; `nonparam_mass ≈ 0.636`, `param_mass == 0.0`.

---

### Standalone Verification Script (`verify_lab_02.py`)

```python
"""verify_lab_02.py — Standalone verification checks for Lab L02."""
import math
import numpy as np
from scipy import stats


def verify_all(solutions_mod):
    # M1: Variance estimator bias/MSE ordering
    res_m1 = solutions_mod.variance_estimator_mc(n=5, sigma2=4.0, n_trials=40_000, seed=42)
    assert abs(res_m1["unbiased"]["mean"] - 4.0) < 0.08
    assert abs(res_m1["mle"]["mean"] - 3.2) < 0.08
    assert res_m1["min_mse"]["mse"] < res_m1["mle"]["mse"] < res_m1["unbiased"]["mse"]
    wm = solutions_mod.weighted_median(np.array([1.0, 2.0, 10.0]), np.array([1.0, 1.0, 8.0]))
    assert math.isclose(wm, 10.0)

    # M2: K-S critical value & null Type-I error (~0.05, NOT ~0.09)
    d_obs, d_crit, p_val = solutions_mod.continuous_ks(np.arange(100.0), np.arange(100.0), alpha=0.05)
    expected_crit = math.sqrt(-0.5 * math.log(0.025) * 200.0 / 10000.0)
    assert d_obs == 0.0 and math.isclose(d_crit, expected_crit, rel_tol=1e-12) and p_val == 1.0
    rng = np.random.default_rng(7)
    rej = 0
    for _ in range(500):
        a = rng.standard_normal(100)
        b = rng.standard_normal(100)
        d, dc, _ = solutions_mod.continuous_ks(a, b, alpha=0.05)
        rej += int(d > dc)
    type1 = rej / 500.0
    assert 0.025 <= type1 <= 0.080, f"Unexpected K-S null Type-I error: {type1:.3f}"

    # M3: Paired bioequivalence bootstrap SE & quantile reflection
    df_p = solutions_mod.load_placebo_data()
    y = (df_p["new"] - df_p["old"]).to_numpy(dtype=float)
    z = (df_p["old"] - df_p["placebo"]).to_numpy(dtype=float)
    out = solutions_mod.paired_bootstrap_cis(y, z, alpha=0.05, B=1000, B_inner=200, seed=42)
    assert math.isclose(out["theta_hat"], -463.25 / 6342.375, rel_tol=1e-9)
    assert 0.05 <= out["se_boot"] <= 0.25, f"SE looks wrong (stats.sem bug?): {out['se_boot']}"
    # Verify pivotal reflection identity: L_piv + U_pct == 2 * theta_hat
    assert math.isclose(out["pivotal"][0] + out["percentile"][1], 2.0 * out["theta_hat"], abs_tol=1e-9)
    assert math.isclose(out["pivotal"][1] + out["percentile"][0], 2.0 * out["theta_hat"], abs_tol=1e-9)

    # M4: Power, sample size & U(0, theta) boundary failure
    pw = solutions_mod.two_sided_z_power(np.array([0.0, 1.0, 3.0]), mu0=0.0, sigma=10.0, n=100, alpha=0.05)
    assert math.isclose(pw[0], 0.05, abs_tol=1e-9)
    assert abs(pw[1] - 0.170075) < 1e-4
    assert abs(pw[2] - 0.850839) < 1e-4
    assert solutions_mod.sample_size_mean(0.05, 0.20, 3.0, 0.25, two_sample=False) == 1131
    assert solutions_mod.sample_size_mean(0.05, 0.20, 3.0, 0.25, two_sample=True) == 2261
    ub = solutions_mod.uniform_bootstrap_boundary(n=50, B=2000, seed=99)
    assert ub["param_mass"] == 0.0
    assert 0.58 <= ub["nonparam_mass"] <= 0.69, f"Unexpected point mass: {ub['nonparam_mass']}"
    print("verify_lab_02: ALL CHECKS PASSED!")
```

---

### Collapsed Reference Solutions (`L02`)

<details>
<summary><strong>Click to expand complete modernized reference solutions for Lab L02</strong></summary>

```python
"""l02_solutions.py — Modernized reference solutions for Lab L02."""
import io
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EMBEDDED_PLACEBO_DAT = """subject\tplacebo\told\tnew
1\t9243\t17649\t16449
2\t9671\t12013\t14616
3\t11792\t19979\t17274
4\t13357\t21816\t23798
5\t9055\t13850\t12560
6\t6290\t9806\t10157
7\t12412\t17208\t16570
8\t18806\t29044\t26235
"""


def load_placebo_data(data_dir=None):
    base = Path(data_dir or os.environ.get("STAT0032_DATA_DIR", "data"))
    path = base / "placebo.dat"
    if path.exists():
        return pd.read_csv(path, sep=r"\s+")
    return pd.read_csv(io.StringIO(EMBEDDED_PLACEBO_DAT), sep=r"\s+")


def weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    v_sorted = values[order]
    w_cum = np.cumsum(weights[order]) / np.sum(weights)
    return float(v_sorted[np.searchsorted(w_cum, 0.5)])


def variance_estimator_mc(n=5, sigma2=4.0, n_trials=50_000, seed=42):
    rng = np.random.default_rng(seed)
    draws = rng.normal(0.0, math.sqrt(sigma2), size=(n_trials, n))
    ss = np.sum((draws - draws.mean(axis=1, keepdims=True)) ** 2, axis=1)
    out = {}
    for label, k in [("unbiased", n - 1), ("mle", n), ("min_mse", n + 1)]:
        est = ss / k
        out[label] = {
            "mean": float(est.mean()),
            "bias": float(est.mean() - sigma2),
            "var": float(est.var(ddof=1)),
            "mse": float(np.mean((est - sigma2) ** 2)),
        }
    return out


def modernized_api_demos(seed=42):
    rng = np.random.default_rng(seed)
    exp_samples = stats.expon.rvs(scale=0.2, size=1000, random_state=rng)
    b2 = stats.binomtest(43, 500, 0.10, alternative="two-sided")
    b1 = stats.binomtest(43, 500, 0.10, alternative="less")
    s1 = pd.Series([1.0, 2.0])
    s2 = pd.Series([3.0, 4.0])
    combined = pd.concat([s1, s2], ignore_index=True)
    return {
        "expon_mean": float(exp_samples.mean()),
        "binom_p_2sided": float(b2.pvalue),
        "binom_p_less": float(b1.pvalue),
        "concat_len": int(len(combined)),
    }


def ks_statistic(a, b):
    a_sorted = np.sort(np.asarray(a, dtype=float))
    b_sorted = np.sort(np.asarray(b, dtype=float))
    grid = np.sort(np.concatenate([a_sorted, b_sorted]))
    fa = np.searchsorted(a_sorted, grid, side="right") / len(a_sorted)
    fb = np.searchsorted(b_sorted, grid, side="right") / len(b_sorted)
    return float(np.max(np.abs(fa - fb)))


def continuous_ks(a, b, alpha=0.05):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    res = stats.ks_2samp(a, b)
    n, m = len(a), len(b)
    d_crit = math.sqrt(-0.5 * math.log(alpha / 2.0) * (n + m) / (n * m))
    return float(res.statistic), float(d_crit), float(res.pvalue)


def permutation_ks(a, b, alpha=0.05, n_perm=500, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    d_obs = ks_statistic(a, b)
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    d_null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        d_null[i] = ks_statistic(perm[:n], perm[n:])
    d_crit = float(np.quantile(d_null, 1.0 - alpha))
    p_perm = float((1 + np.sum(d_null >= d_obs)) / (n_perm + 1))
    return float(d_obs), d_crit, p_perm, d_null


def paired_bootstrap_cis(y, z, alpha=0.05, B=1000, B_inner=200, seed=42):
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(y)
    theta_hat = float(y.mean() / z.mean())
    rng = np.random.default_rng(seed)

    theta_star = np.empty(B, dtype=float)
    se_inner = np.empty(B, dtype=float)
    valid = np.ones(B, dtype=bool)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        zb = z[idx]
        z_mean = zb.mean()
        if z_mean == 0.0:
            valid[b] = False
            continue
        theta_star[b] = yb.mean() / z_mean
        inner_idx = rng.integers(0, n, size=(B_inner, n))
        z_bb = zb[inner_idx].mean(axis=1)
        y_bb = yb[inner_idx].mean(axis=1)
        mask = z_bb != 0.0
        if np.sum(mask) < 2:
            valid[b] = False
            continue
        se_b = float(np.std(y_bb[mask] / z_bb[mask], ddof=1))
        if se_b <= 0.0:
            valid[b] = False
            continue
        se_inner[b] = se_b

    theta_star = theta_star[valid]
    se_inner = se_inner[valid]
    se_boot = float(np.std(theta_star, ddof=1))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    q_lo, q_hi = np.quantile(theta_star, [alpha / 2.0, 1.0 - alpha / 2.0])
    t_star = (theta_star - theta_hat) / se_inner
    tq_lo, tq_hi = np.quantile(t_star, [alpha / 2.0, 1.0 - alpha / 2.0])

    return {
        "theta_hat": theta_hat,
        "se_boot": se_boot,
        "normal": (theta_hat - z_crit * se_boot, theta_hat + z_crit * se_boot),
        "pivotal": (2.0 * theta_hat - float(q_hi), 2.0 * theta_hat - float(q_lo)),
        "percentile": (float(q_lo), float(q_hi)),
        "studentized": (theta_hat - float(tq_hi) * se_boot, theta_hat - float(tq_lo) * se_boot),
    }


def two_sided_z_power(mu_vals, mu0=0.0, sigma=10.0, n=100, alpha=0.05):
    mu_vals = np.asarray(mu_vals, dtype=float)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se = sigma / math.sqrt(n)
    shift = (mu_vals - mu0) / se
    return stats.norm.sf(z_crit - shift) + stats.norm.cdf(-z_crit - shift)


def poisson_wald_audit(lam0=1.0, n=20, alpha=0.05, n_sim=10_000, seed=123):
    rng = np.random.default_rng(seed)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    xs = rng.poisson(lam0, size=(n_sim, n))
    xb = xs.mean(axis=1)
    s1 = xs.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_param = np.where(xb > 0, np.abs(xb - lam0) / np.sqrt(xb / n), np.inf)
        w_nonparam = np.where(s1 > 0, np.abs(xb - lam0) / (s1 / math.sqrt(n)), 0.0)
    return {
        "type1_param_se": float(np.mean(w_param > z_crit)),
        "type1_nonparam_ddof1": float(np.mean(w_nonparam > z_crit)),
    }


def sample_size_mean(alpha, beta_ii, sigma, delta, two_sample=True):
    z_a2 = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(stats.norm.ppf(1.0 - beta_ii))
    factor = 2.0 if two_sample else 1.0
    return int(math.ceil(factor * (sigma ** 2) * ((z_a2 + z_b) ** 2) / (delta ** 2)))


def sample_size_proportions(alpha, beta_ii, p1, p2):
    z_a2 = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(stats.norm.ppf(1.0 - beta_ii))
    p_bar = 0.5 * (p1 + p2)
    num = z_a2 * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_b * math.sqrt(
        p1 * (1.0 - p1) + p2 * (1.0 - p2)
    )
    return int(math.ceil((num ** 2) / ((p1 - p2) ** 2)))


def uniform_bootstrap_boundary(n=50, B=2000, theta=1.0, seed=99):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, theta, size=n)
    theta_hat = float(x.max())
    nonparam_max = rng.choice(x, size=(B, n), replace=True).max(axis=1)
    param_max = rng.uniform(0.0, theta_hat, size=(B, n)).max(axis=1)
    return {
        "theta_hat": theta_hat,
        "exact_mass": 1.0 - (1.0 - 1.0 / n) ** n,
        "nonparam_mass": float(np.mean(nonparam_max == theta_hat)),
        "param_mass": float(np.mean(param_max == theta_hat)),
    }
```

</details>

---

## `03.Q` Worked Exercises & "Watch Out!" Technical Pitfall Box

> **Watch Out! Frequentist Pitfalls & Common Bugs**
> 1. **K–S two-sided tail errors:** Because $D_{n,m} \ge 0$ is already two-sided, use $\ln(\alpha/2)$ in the asymptotic formula and the **$(1 - \alpha)$** quantile (NOT $1 - \alpha/2$) in the permutation null distribution.
> 2. **Bootstrap SE shrinkage (`stats.sem` vs `np.std`):** Always compute bootstrap SE via `np.std(theta_star, ddof=1)`. Calling `scipy.stats.sem(theta_star)` divides by an extra $\sqrt{B}$, shrinking CIs by $\approx 31.6\times$ at $B = 1{,}000$.
> 3. **Destroying pairing in bootstrap:** Resampling columns independently in paired trials (e.g., `placebo.dat`) breaks subject correlation and can blow up ratio SEs by $>30\times$. Always resample subject row indices jointly.
> 4. **Wald test on skewed small samples:** For $X_i \sim \mathrm{Poisson}(1)$ at $n = 20$, using sample SD $S_n/\sqrt{n}$ instead of the parametric Fisher-information SE $\sqrt{\bar{X}_n/n}$ raises Type-I error from $\approx 0.053$ to $\approx 0.081$.
> 5. **Unbiasedness ≠ optimality:** $S_{n-1}^2$ is unbiased for $\sigma^2$, yet $S_n^2$ (MLE) and $S_{n+1}^2$ achieve strictly lower MSE for Gaussian data—and $S_{n-1}$ is still *downward biased* for $\sigma$ by Jensen's inequality.
> 6. **One-sided $p$-value trap:** Dividing a two-sided $p$-value by $2$ is wrong if the test statistic points opposite to $H_1$.
> 7. **Nonparametric bootstrap at boundaries:** For $X_{(n)}$ on $\mathcal{U}(0, \theta)$, $P^*(\hat{\theta}^* = \hat{\theta}) \to 1 - e^{-1} \approx 0.6321$, invalidating nonparametric bootstrap inference.

---

### Q1 *(Bernoulli MLE & Equivariance — `Maths-for-ML` §3.9)*
In $n = 5$ independent Bernoulli trials, $s = 3$ succeeded. Write the log-likelihood for $p$, find $\hat{p}_{\mathrm{MLE}}$ (confirming concavity), and use equivariance to estimate the probability $q = p^2$ of two successes in two new independent trials.

**Worked Answer:**
$\ell(p) = 3\ln p + 2\ln(1 - p)$. Setting $\ell'(p) = \frac{3}{p} - \frac{2}{1-p} = 0$ gives $3(1 - p) = 2p \implies \hat{p}_{\mathrm{MLE}} = \frac{3}{5} = 0.6000$. Since $\ell''(p) = -\frac{3}{p^2} - \frac{2}{(1-p)^2} < 0$ on $(0, 1)$ and $\ell(p) \to -\infty$ as $p \to 0^+, 1^-$, this is the unique global maximizer. By functional equivariance,
$$\hat{q}_{\mathrm{MLE}} = g(\hat{p}_{\mathrm{MLE}}) = \left(\frac{3}{5}\right)^2 = \frac{9}{25} = 0.3600.$$

### Q2 *(Boundary MLE & Consistency — `Maths-for-ML` §3.9)*
Let $X_1, \ldots, X_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, \theta)$ with $\theta > 0$. Find $\hat{\theta}_{\mathrm{MLE}}$ and prove it is consistent.

**Worked Answer:**
Let $M_n = \max_{1 \le i \le n} X_i$. The likelihood is $\mathcal{L}(\theta) = \theta^{-n}\,\mathbf{1}_{\{\theta \ge M_n\}}$. Since $\theta^{-n}$ is strictly decreasing on $(0, \infty)$, the maximum occurs at the left boundary of the feasible region: $\hat{\theta}_{\mathrm{MLE}} = M_n$. For any $0 < \varepsilon < \theta$, because $M_n \le \theta$ almost surely,
$$P\bigl(|M_n - \theta| > \varepsilon\bigr) = P(M_n < \theta - \varepsilon) = \prod_{i=1}^n P(X_i < \theta - \varepsilon) = \left(\frac{\theta - \varepsilon}{\theta}\right)^n \xrightarrow{n \to \infty} 0.$$
For $\varepsilon \ge \theta$ the probability is $0$. Thus $M_n \xrightarrow{p} \theta$: the MLE is consistent.

### Q3 *(Consistency of Biased Sample Variance — `Maths-for-ML` §3.9)*
Let $X_1, \ldots, X_n$ be i.i.d. with mean $\mu$ and finite variance $\sigma^2$. Use the WLLN to prove that $S_n^2 = \frac{1}{n}\sum_{i=1}^n (X_i - \bar{X}_n)^2$ is consistent for $\sigma^2$.

**Worked Answer:**
Expand the square:
$$S_n^2 = \frac{1}{n}\sum_{i=1}^n (X_i^2 - 2\bar{X}_n X_i + \bar{X}_n^2) = \frac{1}{n}\sum_{i=1}^n X_i^2 - \bar{X}_n^2.$$
Because $\mathbb{E}[X_i^2] = \sigma^2 + \mu^2 < \infty$, the WLLN yields $\frac{1}{n}\sum_{i=1}^n X_i^2 \xrightarrow{p} \sigma^2 + \mu^2$ and $\bar{X}_n \xrightarrow{p} \mu$. By the Continuous Mapping Theorem (with $g(a, b) = a - b^2$),
$$S_n^2 \xrightarrow{p} (\sigma^2 + \mu^2) - \mu^2 = \sigma^2.$$
Hence $S_n^2$ is consistent despite its finite-sample bias $-\sigma^2/n$.

### Q4 *(3-Point Gaussian MLE — `Maths-for-ML` §3.9)*
Observations $\{1, 2, 3\}$ are drawn i.i.d. from $\mathcal{N}(\mu, \sigma^2)$ with both parameters unknown. Find $\hat{\mu}_{\mathrm{MLE}}$ and $\hat{\sigma}^2_{\mathrm{MLE}}$ (and compare with $S_{n-1}^2$).

**Worked Answer:**
Up to an additive constant $-\frac{3}{2}\ln(2\pi)$, with $v = \sigma^2 > 0$:
$$\ell(\mu, v) = -\frac{3}{2}\ln v - \frac{(1-\mu)^2 + (2-\mu)^2 + (3-\mu)^2}{2v}.$$
For any $v > 0$, the numerator is minimized at the sample mean $\hat{\mu}_{\mathrm{MLE}} = \frac{1+2+3}{3} = 2.0000$, giving sum of squares $1 + 0 + 1 = 2$. Substituting into $\ell(2, v)$ gives $-\frac{3}{2}\ln v - \frac{1}{v}$. Differentiating:
$$\frac{\partial \ell(2, v)}{\partial v} = -\frac{3}{2v} + \frac{1}{v^2} = 0 \implies \hat{\sigma}^2_{\mathrm{MLE}} = \frac{2}{3} \approx 0.666667.$$
By comparison, the unbiased estimator is $S_{n-1}^2 = \frac{2}{3-1} = 1.000000$.

### Q5 *(Gaussian Regression Through the Origin — `Maths-for-ML` §3.9)*
For fixed inputs $x_i$, suppose $Y_i = \theta x_i + \varepsilon_i$ with $\varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$. Find $\hat{\theta}_{\mathrm{MLE}}$ given $(x_i, y_i) \in \{(1, 2), (2, 1)\}$ and give the fitted mean at $x = 3$.

**Worked Answer:**
Maximizing the Gaussian log-likelihood minimizes $J(\theta) = (2 - \theta)^2 + (1 - 2\theta)^2 = 5\theta^2 - 8\theta + 5$. Setting $J'(\theta) = 10\theta - 8 = 0$ (with $J''(\theta) = 10 > 0$) yields
$$\hat{\theta}_{\mathrm{MLE}} = \frac{4}{5} = 0.8000, \qquad \hat{y}(3) = 3\hat{\theta}_{\mathrm{MLE}} = \frac{12}{5} = 2.4000.$$

### Q6 *(Beta–Bernoulli MAP vs MLE Bridge — `Maths-for-ML` §3.9)*
In $n = 4$ independent Bernoulli trials, $s = 3$ succeeded. With a $\mathrm{Beta}(2, 2)$ prior $p(\theta) \propto \theta(1 - \theta)$, find $\hat{\theta}_{\mathrm{MAP}}$ and compare it with $\hat{\theta}_{\mathrm{MLE}}$ (and the posterior mean; full conjugacy covered in Ch. 09).

**Worked Answer:**
The unnormalized posterior is $p(\theta \mid \mathcal{D}) \propto \theta^3(1-\theta)\cdot\theta(1-\theta) = \theta^4(1-\theta)^2$, i.e., $\mathrm{Beta}(5, 3)$. The log-posterior derivative is $\frac{4}{\theta} - \frac{2}{1-\theta} = 0$ (strictly concave on $(0, 1)$), yielding
$$\hat{\theta}_{\mathrm{MAP}} = \frac{4}{6} = \frac{2}{3} \approx 0.666667, \qquad \hat{\theta}_{\mathrm{MLE}} = \frac{3}{4} = 0.750000, \qquad \mathbb{E}[\theta \mid \mathcal{D}] = \frac{5}{8} = 0.625000.$$
The symmetric $\mathrm{Beta}(2, 2)$ prior pulls both Bayesian estimates inward toward $1/2$.

### Q7 *(Gauss–Markov Perturbation & Bayesian Linear MMSE — `3F3`)*
Let $y_i = \theta x_i + \varepsilon_i$ with $\mathbf{x} = [1, 2]^\top$, $\mathbf{y} = [2, 5]^\top$, and $\sigma_n^2 = 1$.
(a) Compute $\hat{\theta}_{\mathrm{OLS}}$ and $\mathrm{Var}[\hat{\theta}_{\mathrm{OLS}}]$, and show that $\mathbf{d}^\top = [1/5, 2/5] + [2, -1]$ is unbiased but strictly worse.
(b) Add prior $\theta \sim \mathcal{N}(0, 1)$ and find $\hat{\theta}_{\mathrm{MAP}} = \hat{\theta}_{\mathrm{MMSE}}$ and $\mathrm{Var}[\theta \mid \mathbf{y}]$.

**Worked Answer:**
(a) $\mathbf{x}^\top\mathbf{x} = 1^2 + 2^2 = 5$, $\mathbf{x}^\top\mathbf{y} = 2 + 10 = 12$. Hence $\hat{\theta}_{\mathrm{OLS}} = \frac{12}{5} = 2.4000$ and $\mathrm{Var}[\hat{\theta}_{\mathrm{OLS}}] = \frac{1}{5} = 0.2000$. Let $\boldsymbol{\Delta}^\top = [2, -1]$. Since $\boldsymbol{\Delta}^\top\mathbf{x} = 2(1) - 1(2) = 0$, $\mathbf{d}^\top\mathbf{y}$ is unbiased, and $\mathrm{Var}[\mathbf{d}^\top\mathbf{y}] = \mathrm{Var}[\hat{\theta}_{\mathrm{OLS}}] + \sigma_n^2\|\boldsymbol{\Delta}\|_2^2 = 0.2 + 5 = 5.2$ ($26\times$ larger!).
(b) Precision $\Phi = 5 + 1 = 6$, so $\mathrm{Var}[\theta \mid \mathbf{y}] = \frac{1}{6} \approx 0.166667$ and $\hat{\theta}_{\mathrm{MAP}} = \hat{\theta}_{\mathrm{MMSE}} = \frac{12}{6} = 2.0000$.

### Q8 *(CRLB Efficiency & Stein's Lemma — `4F5`)*
(a) For $X_1, \ldots, X_{25} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Poisson}(\lambda)$ at $\lambda = 2$, find the CRLB for unbiased estimators of $\lambda$ and verify whether $\bar{X}_{25}$ is efficient.
(b) Compute the optimal Chernoff–Stein exponent for testing $P = \mathrm{Bern}(0.7)$ vs $Q = \mathrm{Bern}(0.3)$ (in both nats and bits) and evaluate $e^{-n D}$ at $n = 50$.

**Worked Answer:**
(a) $I(\lambda) = 1/\lambda$, so $I_{25}(2) = 25/2 = 12.5$, giving $\mathrm{CRLB} = 1/12.5 = 0.0800$. Since $\mathbb{E}[\bar{X}_{25}] = \lambda$ and $\mathrm{Var}[\bar{X}_{25}] = \lambda/25 = 0.0800$, $\bar{X}_{25}$ attains the CRLB exactly and is efficient.
(b) $D_{\mathrm{KL}}(P \| Q) = 0.7\ln(7/3) + 0.3\ln(3/7) = 0.4\ln(7/3) \approx 0.338919\text{ nats} = 0.488957\text{ bits}$. At $n = 50$, $e^{-50 D} \approx 4.3698 \times 10^{-8}$.

### Q9 *(K–S Critical Value, Welch df & Boundary Bootstrap — `STAT0032`)*
(a) Compute the fixed vs buggy asymptotic K–S critical values for $n = 50, m = 80, \alpha = 0.05$.
(b) Compute Welch–Satterthwaite degrees of freedom for two groups with $(n_1 = 10, s_1^2 = 4)$ and $(n_2 = 20, s_2^2 = 16)$.
(c) For $n = 20$ i.i.d. draws from $\mathcal{U}(0, \theta)$, what is the exact nonparametric bootstrap probability $P^*(\hat{\theta}^* = \hat{\theta})$?

**Worked Answer:**
(a) $\sqrt{\frac{n+m}{nm}} = \sqrt{\frac{130}{4000}} = \sqrt{0.0325}$.
Fixed: $D_{\mathrm{crit}} = \sqrt{-0.5\ln(0.025)\cdot 0.0325} \approx 0.244835$. Buggy ($\ln 0.05$): $\approx 0.220637$ (too small, inflating Type-I error).
(b) $s_1^2/n_1 = 0.4$, $s_2^2/n_2 = 0.8$:
$$\nu_{\mathrm{Welch}} = \frac{(0.4 + 0.8)^2}{0.4^2/9 + 0.8^2/19} = \frac{1.44}{0.017778 + 0.033684} \approx 27.9818.$$
(c) $P^*(\hat{\theta}^* = \hat{\theta}) = 1 - (1 - 1/20)^{20} = 1 - 0.95^{20} \approx 0.641514$.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `Maths-for-ML` | `chapters/statistics.tex` (923 lines); `tutorials/statistics.ipynb` (22 cells) | `lecture_notes.pdf`; `img/stats_*.pdf` plots; other chapters/tutorials outside `M03` |
| `Part-IIA-Notes/3F3-Statistical Signal Processing/` | `Estimation Theory and Inference.md` (460 lines) | `Probability.md`, `Random Processes.md` (covered in Ch. 02); `Statistical Signal Processing.md` (covered in Ch. 04); 3 PNGs in `assets/` |
| `IIB-Notes/4F5-notes/` | `main.tex` Ch. 1 (`L97–435`, lines 1–450 inspected) | `main.pdf` / `pdf/4F5.pdf`; 3 PNGs (`RSA`, `diffie-hellman`, `reed-solomon`); Ch. 2–4 (covered in Ch. 04) |
| `UCL-MSc-DSML/STAT0032` | 4 `.ipynb` (`Two-Sample K-S Test` 27 cells, `Basics Statistical Tools` 39 cells, `Confidence Intervals and Bootstrap` 15 cells, `Hypothesis Testing` 14 cells); 4 `.md` READMEs; 4 data files read (`day.csv` 732 lines, `lead.dat` 34 lines, `newcomb.dat` 67 lines, `placebo.dat` 9 lines) | **11 PDFs** (`Warsseman Book.pdf` [typo], `Week 1..8 Notes.pdf`, `Group Project Brief.pdf`, `Group 19 Solution.pdf`); `hour.csv` (1.15 MB) |
| Pruned duplicates (per `00_SYLLABUS.md`) | — | `ucl-machine-learning-msc/comp0171/lectures-notes-official/week-2-parameter-estimation.pdf` (not cloned) |

- **Inline PNGs transcribed cleanly (`E-P1-17` — 2/2 visually verified):**
  1. `STAT0032/Statistical Modelling in Python/Basics Statistical Tools.ipynb`, Cell 29: test-selection decision matrix → transcribed in §03.4.1.
  2. `STAT0032/Statistical Modelling in Python/Hypothesis Testing.ipynb`, Cell 3: Wasserman Ch. 10 Poisson Wald test prompt → transcribed in §03.4.4(a).

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 03 |
|---|---|---|
| `E-P0-34` | `STAT0032` `Two-Sample K-S Test.ipynb` C18, C20 | Replaced `np.log(alpha)` with `np.log(alpha/2.0)` (verified null Type-I error $0.0475$ vs buggy $0.0910$); replaced `1 - alpha/2` permutation quantile with `1 - alpha`; added Phipson–Smyth $p$-value. |
| `E-P0-34` | `STAT0032` `Confidence Intervals and Bootstrap.ipynb` C10, C14 | Replaced `stats.sem(theta)` ($31.62\times$ shrinkage!) with `np.std(..., ddof=1)` for both outer and inner SEs; replaced independent column resampling with **paired subject-row resampling**; added zero-denominator guard. |
| `E-P1-06` | `STAT0032` `Basics Statistical Tools.ipynb` C2, C25, C34 | Replaced `Series.append` → `pd.concat`; passed `scale=0.2` (not positional `loc=0.2`) to `expon.rvs`; replaced removed `stats.binom_test` → `stats.binomtest`; updated `sns.distplot` → `sns.histplot`. |
| `E-P1-15` | `STAT0032` 11 PDFs | Kept tagged `[UNVERIFIED / SKIPPED]` (not read). |
| `E-P1-17` | `STAT0032` 2 inline PNGs | Extracted, inspected, and transcribed cleanly (§03.4.1, §03.4.4(a)). |
| `E-P1-18` | `STAT0032` external `.dat` datasets | Embedded `placebo.dat` ($n=8$) directly in `L02`; verified `lead.dat` & `newcomb.dat` numbers with synthetic fallbacks documented. |
| `E-P2-07` | `STAT0032` `Basics` C2, `CI` C3/C10/C14, `HT` C11 | Removed hardcoded Windows `C:\Users\ryanl\...` paths and non-existent `data/` prefixes; standardized on `STAT0032_DATA_DIR`. |
| `E-P2-09` | `STAT0032` `Warsseman Book.pdf` | Preserved literal upstream filename when citing. |
| `E-P2-14` | `STAT0032` `Basics` C36 | Explicitly distinguished 1-sample vs 2-sample mean sample-size formulas (missing factor of $2$). |

### C. Additional Inline Mathematical Errata Fixed Directly From Source Files
- **`Maths-for-ML/chapters/statistics.tex`:** L213 ("bias ... is asymptotically unbiased" → estimator $S_n^2$ has bias $-\sigma^2/n$); L220 (`n+-` → `n-1`); L357 (`\theta^x_i` → `\theta^{x_i}`); L445–446 (dropped minus sign on `-\frac{n}{2}\ln(2\pi\theta_3^2)` and missing index $i$); L468/475–478 (missing index $i$, vector dot product, "global minima" → "closed-form maximizer"); L486/496–497 (variance vs inverse variance $\Sigma_H^{-1}$ → $\sigma_H^2$, missing parentheses around mixture sum, omitted mixing-weight terms in complete-data log-likelihood); L536 (`p(\mathcal{D})|\theta)` typo); L596 (`p(\theta|x_i)` → `p(x_i|\theta)`); L682 (`\alpha'_i = \alpha'_i + x_i` → `\alpha_i + x_i`); L726/730 (univariate normalizer exponent `1/2`, not `n/2`/`N/2`); L735 (`\sigma_n` → `\sigma_n^2`); L818 (missing exponent $N$).
- **`Part-IIA-Notes/3F3-Statistical Signal Processing/Estimation Theory and Inference.md`:** L270 (dropped square on $\sigma_e^2$); L365 (sign error on $\nabla_{\boldsymbol{\theta}} \ln p(\boldsymbol{\theta}\mid\mathbf{y})$); L380 (stray trailing `\theta`).
- **`IIB-Notes/4F5-notes/main.tex`:** L115 (missing `P` operator); L119 (misplaced `x_1^n` in set-builder); L205–208 (`e_2^{(2)}`, `^{(b)}` → `^{(n)}`); L242 (domain/codomain swap `R \to \mathbb{E}` → `E \to \mathbb{R}`); L334 (`iid` on non-identical `Bern(p_i)`); L394 (`P_\theta'` → `P_{\theta'}`); **L416 (missing square on CRLB numerator `[1 + b'(\theta)]^2`)**; **L424 (reversed inequality, missing square, and `\theta(X)` typo in CRLB proof)**.
- **`STAT0032` `Hypothesis Testing.ipynb` C4:** Documented `np.std` (`ddof=0`) vs `ddof=1` vs parametric Fisher SE $\sqrt{\bar{X}_n/n}$ on Poisson($\lambda_0 = 1, n = 20$).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, `pandas`, `statsmodels`, `matplotlib`, nor `seaborn` were installed on the sandbox VM, and outbound apt/PyPI access was unavailable. All exact calculations, dataset statistics (`day.csv`, `lead.dat`, `newcomb.dat`, `placebo.dat`), Monte Carlo simulations, and exercise solutions were verified with a pure Python 3.12 standard-library script (`math`, `statistics.NormalDist`, `random`, `csv`, `bisect`, composite Simpson integration for $t_\nu$). All Python code blocks in Lab `L02` and `verify_lab_02.py` were syntax-checked via `ast.parse` / `py_compile`; third-party package runtime execution is tagged `[RUNTIME UNVERIFIED — offline VM]`.
