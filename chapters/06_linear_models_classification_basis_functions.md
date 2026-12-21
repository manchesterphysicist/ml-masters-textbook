# Chapter 06 — Linear Models, Classification & Basis Functions

> **Module:** `M06` (Part II — Classical ML & Optimization) | **Difficulty:** Foundation → Intermediate | **Estimated Reading Time:** 3.5 h | **Lab Time:** 3.5 h | **Companion Labs:** `L06` (*Interactive Regression, Classification & Basis Sweep*) & `L07` (*Supervised Scaling, $k$-NN & Winnow Sample Complexity*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, matrix transpose $\mathbf{A}^\top$, symmetric positive (semi-)definite matrices, operator/Euclidean norms $\|\mathbf{x}\|_2$, matrix condition number $\kappa(\mathbf{A})$, QR/SVD factorizations, and the Moore–Penrose pseudoinverse $\mathbf{A}^+$.
- **Chapter 02 (`M02`):** probability rules (sum, product, Bayes), Bernoulli/Categorical/Gaussian/Laplace/Student-$t$ distributions, expectations and variances of linear combinations, and conditional independence.
- **Chapter 03 (`M03`):** maximum likelihood estimation (MLE), bias–variance decomposition of MSE risk, ordinary least squares (OLS), and Bessel's degrees-of-freedom correction.
- **Chapter 05 (`M05`):** multivariable gradients, Hessians, convexity/concavity second-order conditions, batch gradient ascent/descent, and step-size selection $\eta$.
- Everything additional — Kronecker-delta differentiation, nested $k$-fold cross-validation, Student-$t$ heavy-tailed robustness, Stone's $k$-NN consistency, Hoeffding's inequality, Winnow multiplicative weights, and asymmetric decision-theoretic thresholds — is introduced self-contained in **§06.0–§06.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Differentiate matrix quadratic forms via Kronecker deltas, diagnose Vandermonde ill-conditioning ($\kappa(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}) = \kappa(\boldsymbol{\Phi})^2$), and design leak-free **nested $k$-fold cross-validation** splits.
2. Derive the **OLS normal equations**, prove **OLS = Gaussian MLE** (including the monotonic-transformation lemma), derive the closed-form **noise-variance MLE** $\hat{\sigma}_{n,\mathrm{MLE}}^2$, and compare polynomial, Fourier-sine, and Gaussian RBF basis expansions.
3. Connect bias–variance trade-offs and weight explosion to **Ridge regression = isotropic Gaussian MAP** ($\lambda = \sigma_n^2 / \sigma_{\mathbf{w}}^2$), analyze SVD shrinkage factors and prior function variance $\mathrm{Var}[f(\mathbf{x})]$, and derive why Laplace ($L_1$) and Student-$t_\nu$ likelihoods resist outliers.
4. Derive the **Bayes optimal risk** under symmetric label noise, state Stone's $k$-NN consistency conditions and the Cover–Hart 1-NN bound, analyze **sparse concept sample complexity** (LS, Perceptron, **Winnow**, 1-NN), and compute **Hoeffding** test-error thresholds.
5. Derive binary **logistic** and multiclass **softmax** regression gradients, prove **log-likelihood concavity** via the Hessian $-\mathbf{X}^\top\mathbf{R}\mathbf{X}$, link shared-covariance **Gaussian LDA** to logistic classification, derive the **probit** model and **asymmetric-loss** threshold $\rho^*$, and complete Labs **`L06`** and **`L07`**.

---

## `06.0` Prerequisite Bridge: Matrix Normal Equations, Nested $k$-Fold CV & Overfitting

### Unified Notation Bridge

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Training dataset & counts | $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$; test count $M$ (or $M_{\text{test}}$) | `comp0078`: $m, \ell$; `mphil`: $N, N', N_{\text{test}}$ |
| Raw design matrix & basis matrix | $\mathbf{X} \in \mathbb{R}^{N \times D}$; $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ | `3F8`: $\widetilde{\mathbf{X}}$; `mphil`: $X$ or $\boldsymbol{\Phi}$ ($D+1$ cols) |
| Weight vector & Euclidean norm | $\mathbf{w} \in \mathbb{R}^P$ (column vector); $\|\mathbf{w}\|_2$ | `mphil`: bare $\|w\|$; `comp0078`: $W$ |
| Transpose & pseudoinverse | $\mathbf{A}^\top$, $\mathbf{A}^+$ | `A^T` in code/notes |
| Noise variance & precision | $\sigma_n^2$ (variance), $\beta = \sigma_n^{-2}$ (precision) | `MLMI1/mphil`: $\sigma_y^2, \sigma^2$; `comp0078`: $\sigma^2$ |
| Prior weight variance & Ridge penalty | $\sigma_{\mathbf{w}}^2$; $\lambda = \sigma_n^2 / \sigma_{\mathbf{w}}^2$ | `MLMI1/mphil`: $\alpha$; `comp0078`: $\gamma$; `3F8`: $\lambda = \sigma_{\mathbf{w}}^{-2}$ |
| RBF lengthscale | $\ell$ (with $\phi_j(\mathbf{x}) = \exp(-\|\mathbf{x}-\boldsymbol{\mu}_j\|_2^2 / (2\ell^2))$) | `mphil`: $l$ or $\sigma_\phi$ ($\sigma_\phi^2 = \ell^2$) |
| Target / class label | $y_n \in \mathbb{R}$ (reg.), $y_n \in \{0,1\}$ (binary), $\mathbf{y}_n \in \{0,1\}^K$ (one-hot); $y_n \in \{-1,+1\}$ explicitly noted | `MLMI/4F10`: $t_n$; `mphil` multiclass: $y_n$ |
| Learning rate & log units | $\eta > 0$; $\ln$ = **nats**, $\log_2$ = **bits** | `mphil`: `stepsize`, `\log` |

*Batch-first code convention:* In Python/NumPy labs (`L06`–`L07`), matrices store one example per row: `X` has shape `(N, D)`, `Phi` has shape `(N, P)`, `y` is 1D `(N,)` (or one-hot `(N, K)`), and `w` is 1D `(P,)` (or `(P, K)` for multiclass). Note also the **terminology** from `mphil-intro-module`: *regression* predicts a continuous target $y^\star \in \mathbb{R}$ while *classification* predicts a discrete class $y^\star \in \{0,\dots,K-1\}$; "logistic regression" is historically named for its log-odds regression form, even though it is a **classification** model.

### 1. Kronecker-Delta Differentiation & Matrix Normal Equations

For any vector $\mathbf{w} = [w_0, w_1, \dots, w_{P-1}]^\top \in \mathbb{R}^P$, define the gradient operator componentwise by $(\nabla_{\mathbf{w}} f)_i = \frac{\partial f}{\partial w_i}$, and recall the **Kronecker delta**:
$$\delta_{ij} = \begin{cases} 1 & \text{if } i = j, \\ 0 & \text{if } i \neq j. \end{cases}$$
Because the entries of $\mathbf{w}$ are independent coordinates, $\frac{\partial w_j}{\partial w_i} = \delta_{ij}$, which acts as a **sifting operator** inside sums: $\sum_{j} a_j \delta_{ij} = a_i$.

Given a design matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ and targets $\mathbf{y} \in \mathbb{R}^N$, the residual vector is $\mathbf{r} = \mathbf{y} - \boldsymbol{\Phi}\mathbf{w} \in \mathbb{R}^N$, and the sum-of-squares cost is
$$C_2(\mathbf{w}) = \|\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}\|_2^2 = (\mathbf{y} - \boldsymbol{\Phi}\mathbf{w})^\top(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}) = \sum_{n=1}^N \left(y_n - \sum_{j=0}^{P-1} \Phi_{nj} w_j\right)^2.$$
Differentiating with respect to component $w_i$ via the chain rule and $\delta_{ij}$ gives:
$$\begin{aligned}
\frac{\partial C_2}{\partial w_i}
&= 2 \sum_{n=1}^N \left(y_n - \sum_{j=0}^{P-1} \Phi_{nj} w_j\right)\left(-\sum_{j=0}^{P-1} \Phi_{nj} \frac{\partial w_j}{\partial w_i}\right) \\
&= -2 \sum_{n=1}^N \left(y_n - \sum_{j=0}^{P-1} \Phi_{nj} w_j\right)\left(\sum_{j=0}^{P-1} \Phi_{nj} \delta_{ij}\right) \\
&= -2 \sum_{n=1}^N \Phi_{ni}\bigl(y_n - (\boldsymbol{\Phi}\mathbf{w})_n\bigr)
= -2 \sum_{n=1}^N (\boldsymbol{\Phi}^\top)_{in}\bigl(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}\bigr)_n
= -2\bigl[\boldsymbol{\Phi}^\top(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w})\bigr]_i.
\end{aligned}$$
Setting $\nabla_{\mathbf{w}} C_2(\mathbf{w}) = \mathbf{0}$ yields the **normal equations**:
$$\boldsymbol{\Phi}^\top\boldsymbol{\Phi}\,\mathbf{w} = \boldsymbol{\Phi}^\top\mathbf{y}.$$

**Second-order optimality (global minimum):** The Hessian is $\mathbf{H} = \nabla_{\mathbf{w}}^2 C_2(\mathbf{w}) = 2\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$. For every $\mathbf{v} \in \mathbb{R}^P$,
$$\mathbf{v}^\top \mathbf{H} \mathbf{v} = 2\mathbf{v}^\top \boldsymbol{\Phi}^\top \boldsymbol{\Phi} \mathbf{v} = 2\|\boldsymbol{\Phi}\mathbf{v}\|_2^2 \ge 0,$$
so $\mathbf{H}$ is always **positive semi-definite (PSD)** and $C_2(\mathbf{w})$ is globally convex. If $\operatorname{rank}(\boldsymbol{\Phi}) = P$ (which requires at least $N' \ge P$ linearly independent rows), then $\boldsymbol{\Phi}\mathbf{v} = \mathbf{0} \implies \mathbf{v} = \mathbf{0}$, so $\mathbf{H} \succ 0$ (strictly positive definite), $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$ is invertible, and the **unique** global minimizer is
$$\hat{\mathbf{w}}_{\mathrm{OLS}} = (\boldsymbol{\Phi}^\top\boldsymbol{\Phi})^{-1}\boldsymbol{\Phi}^\top\mathbf{y} = \boldsymbol{\Phi}^+\mathbf{y}.$$
Here $\boldsymbol{\Phi}^+ = (\boldsymbol{\Phi}^\top\boldsymbol{\Phi})^{-1}\boldsymbol{\Phi}^\top$ is the **left inverse** (special case of the Moore–Penrose pseudoinverse), satisfying $\boldsymbol{\Phi}^+\boldsymbol{\Phi} = \mathbf{I}_P$. When $\boldsymbol{\Phi}$ is **rank-deficient** (e.g. $N' < P$, such as fitting a line to a single point), $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$ is singular and infinitely many $\mathbf{w}$ attain the minimum cost; the general SVD-based **Moore–Penrose pseudoinverse** $\boldsymbol{\Phi}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$ uniquely selects the **minimum-$\ell_2$-norm** solution $\hat{\mathbf{w}} = \boldsymbol{\Phi}^+\mathbf{y}$ (Ch. 01).

### 2. Numerical Conditioning: Why QR/SVD Beats Forming $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$

Let $\boldsymbol{\Phi} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ be the reduced SVD with nonzero singular values $s_1 \ge s_2 \ge \dots \ge s_r > 0$. Its spectral condition number is $\kappa_2(\boldsymbol{\Phi}) = s_1 / s_r$. Forming the normal-equations Gram matrix yields
$$\boldsymbol{\Phi}^\top\boldsymbol{\Phi} = \mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top \implies \kappa_2(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}) = \frac{s_1^2}{s_r^2} = \bigl[\kappa_2(\boldsymbol{\Phi})\bigr]^2.$$
In IEEE-754 `float64` (machine epsilon $\varepsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$):
- Solving via **QR** (`np.linalg.qr`) or **SVD** (`np.linalg.lstsq(Phi, y, rcond=None)`) loses roughly $\log_{10}\kappa_2(\boldsymbol{\Phi})$ digits of precision.
- Forming `Phi.T @ Phi` (whether passed to `np.linalg.inv`, `np.linalg.solve`, or `np.linalg.pinv(Phi.T @ Phi)`) **squares** the condition number and loses $2\log_{10}\kappa_2(\boldsymbol{\Phi})$ digits—completely destroying precision once $\kappa_2(\boldsymbol{\Phi}) \gtrsim 10^8$.
- For ill-conditioned Vandermonde matrices ($\Phi_{nj} = x_n^j$), the singular values decay exponentially, so `pinv(X.T @ X)` breaks down well before `lstsq(X, y)`.

*(Note: when explicit Ridge regularization $\lambda > 0$ is added, solving $(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P)\mathbf{w} = \boldsymbol{\Phi}^\top\mathbf{y}$ via `np.linalg.solve` or Cholesky is much better conditioned, or equivalently via SVD/augmented QR stacking $\begin{bmatrix}\boldsymbol{\Phi} \\ \sqrt{\lambda}\mathbf{I}_P\end{bmatrix}\mathbf{w} \approx \begin{bmatrix}\mathbf{y} \\ \mathbf{0}\end{bmatrix}$.)*

### 3. Generalization, Overfitting & Nested $k$-Fold Cross-Validation

A model exhibits **underfitting** when it lacks capacity to represent the underlying signal (high training error *and* high validation error), and **overfitting** when excessive capacity fits the training noise (low training error, high validation/test error).

To select hyperparameters $\boldsymbol{\psi}$ (e.g. polynomial degree $P$, RBF lengthscale $\ell$, Ridge weight $\lambda$, neighbor count $k$, or distance exponent $p$) without leaking test information:

1. **Hold-out split:** Partition data into disjoint **train** (fit weights $\mathbf{w}$), **validation** (select hyperparameters $\boldsymbol{\psi}$), and **test** (report final unbiased generalization error **once**).
2. **$K_{\mathrm{cv}}$-fold cross-validation:** Partition the training set $\mathcal{D}_{\mathrm{train}}$ into $K_{\mathrm{cv}}$ equal (or `np.array_split`) disjoint folds $\mathcal{F}_1, \dots, \mathcal{F}_{K_{\mathrm{cv}}}$. For each candidate $\boldsymbol{\psi}$:
   $$\widehat{R}_{\mathrm{CV}}(\boldsymbol{\psi}) = \frac{1}{K_{\mathrm{cv}}} \sum_{v=1}^{K_{\mathrm{cv}}} \widehat{R}\!\left(\hat{\mathbf{w}}^{(-v)}(\boldsymbol{\psi});\,\mathcal{F}_v\right),$$
   where $\hat{\mathbf{w}}^{(-v)}(\boldsymbol{\psi})$ is fitted on $\mathcal{D}_{\mathrm{train}} \setminus \mathcal{F}_v$. **Pairing rule:** evaluate all candidate hyperparameters $\boldsymbol{\psi}$ on the **exact same** fold partition so model-comparison variance cancels.
3. **Validation-set meta-overfitting & Nested $k$-fold CV:** Repeatedly selecting the best model among many candidates (basis families, orders, hyperparameters) using a *single* validation score creates optimistic selection bias—the chosen validation score systematically underestimates true test error. **Nested CV** wraps an **inner** $K_{\mathrm{in}}$-fold CV loop (for selecting $\hat{\boldsymbol{\psi}}^{(u)} = \arg\min_{\boldsymbol{\psi}} \widehat{R}_{\mathrm{CV,in}}^{(u)}(\boldsymbol{\psi})$ strictly inside outer training fold $\mathcal{D} \setminus \mathcal{F}_u$) inside an **outer** $K_{\mathrm{out}}$-fold CV loop (which evaluates the entire selection procedure on held-out outer fold $\mathcal{F}_u$). Total model fits scale as $K_{\mathrm{out}} \cdot (K_{\mathrm{in}} \cdot |\mathcal{G}| + 1)$ for a hyperparameter grid $\mathcal{G}$.

### Worked Example 6.0 — Vandermonde Conditioning & Nested CV Budget

1. **Normal-equations squaring on $x = (1, 2, 3, 4)^\top$ (`comp0078` 1.1 Q1):**
   For the monomial design matrix $\Phi_{nj} = x_n^j$ ($j = 0, \dots, P-1$), exact eigenvalue computation of $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$ gives:

   | Basis dimension $P$ | $\kappa_2(\boldsymbol{\Phi})$ | $\kappa_2(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}) = \kappa_2(\boldsymbol{\Phi})^2$ | Digits lost (QR/SVD vs Normal Eqs) |
   |---:|---:|---:|---:|
   | $1$ (constant) | $1.000$ | $1.000$ | $0.0$ vs $0.0$ |
   | $2$ (linear) | $7.469$ | $55.782$ | $0.9$ vs $1.7$ |
   | $3$ (quadratic) | $73.694$ | $5{,}430.874$ | $1.9$ vs $3.7$ |
   | $4$ (cubic, exact interp.) | $1{,}171.013$ | $1{,}371{,}270.711$ | $3.1$ vs $6.1$ |

   Even with just 4 points on $[1,4]$, normal equations already sacrifice 6.1 out of ~15.9 decimal digits of `float64` precision. On $N=30$ points in $[0,1]$ at $P=10$, $\kappa_2(\boldsymbol{\Phi}) = 4.88 \times 10^6$, so $\kappa_2(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}) \approx 2.38 \times 10^{13}$ — leaving fewer than 3 reliable digits!
2. **Nested CV budget:** Suppose we tune $k \in \{1, \dots, 20\}$ ($|\mathcal{G}| = 20$) for $k$-NN with $K_{\mathrm{out}} = 5$ outer folds and $K_{\mathrm{in}} = 4$ inner folds. Each outer fold performs $4 \times 20 = 80$ inner fits plus $1$ refit on the full outer-training fold, totaling $5 \times 81 = 405$ fits.

---

## `06.1` OLS = Gaussian MLE, Noise Variance MLE & Basis Expansion (Poly, Fourier-Sine, RBF)

### 1. Equivalence of Ordinary Least Squares and Gaussian MLE

Consider the **probabilistic linear regression model** with additive i.i.d. Gaussian observation noise:
$$y_n = \mathbf{w}^\top \boldsymbol{\phi}(\mathbf{x}_n) + \varepsilon_n, \qquad \varepsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_n^2), \qquad n = 1, \dots, N.$$
Equivalently, $\mathbf{y} \mid \boldsymbol{\Phi}, \mathbf{w}, \sigma_n^2 \sim \mathcal{N}(\boldsymbol{\Phi}\mathbf{w}, \sigma_n^2 \mathbf{I}_N)$, giving the likelihood:
$$p(\mathbf{y} \mid \boldsymbol{\Phi}, \mathbf{w}, \sigma_n^2) = \prod_{n=1}^N \mathcal{N}\bigl(y_n \mid \mathbf{w}^\top\boldsymbol{\phi}(\mathbf{x}_n), \sigma_n^2\bigr) = \frac{1}{(2\pi\sigma_n^2)^{N/2}} \exp\!\left(-\frac{1}{2\sigma_n^2}(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w})^\top(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w})\right).$$

**Lemma 6.1 (Extrema Under Strictly Increasing Transformations):** Let $Q : \Theta \to \mathbb{R}$ have a (local or global) maximum at $\boldsymbol{\theta}^*$, and let $f : \mathrm{im}(Q) \to \mathbb{R}$ be **strictly increasing** ($u > v \implies f(u) > f(v)$). Then $\boldsymbol{\theta}^*$ is also a (local or global) maximum of $f \circ Q$.

*Proof ($\varepsilon$–$\delta$ form):* For a local maximum, there exists $\epsilon > 0$ such that for all $\boldsymbol{\theta} \neq \boldsymbol{\theta}^*$ with $\|\boldsymbol{\theta} - \boldsymbol{\theta}^*\|_2 < \epsilon$, $Q(\boldsymbol{\theta}^*) \ge Q(\boldsymbol{\theta})$ (strict for a strict maximum). Applying strictly increasing $f$ preserves the inequality: $f(Q(\boldsymbol{\theta}^*)) \ge f(Q(\boldsymbol{\theta}))$. (For a global maximum, the inequality holds for all $\boldsymbol{\theta} \in \Theta$.) *(Calculus check for differentiable $Q, f$ with $f' > 0$: $\nabla(f \circ Q) = f'(Q)\nabla Q = \mathbf{0} \iff \nabla Q = \mathbf{0}$, and at any critical point $\nabla^2(f \circ Q) = f'(Q)\nabla^2 Q + f''(Q)\nabla Q(\nabla Q)^\top = f'(Q)\nabla^2 Q$, which has the same definiteness sign as $\nabla^2 Q$.)* $\square$

*(Side note on `mphil-intro-module` legacy `regression.ipynb`: its prose parenthetical mistakenly wrote "monotonic increasing means $f$ decreases with $x$" — of course strictly increasing means $f$ increases with $x$, and $f'(Q) > 0$.)*

Because $\ln(\cdot)$ is strictly increasing on $(0, \infty)$, maximizing the likelihood is equivalent to maximizing the **log-likelihood** (in **nats**):
$$\mathcal{L}(\mathbf{w}, \sigma_n^2) = \ln p(\mathbf{y} \mid \boldsymbol{\Phi}, \mathbf{w}, \sigma_n^2) = -\frac{N}{2}\ln(2\pi\sigma_n^2) - \frac{1}{2\sigma_n^2}\|\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}\|_2^2.$$
For any fixed $\sigma_n^2 > 0$, the first term is constant in $\mathbf{w}$ and $\frac{1}{2\sigma_n^2} > 0$, so
$$\hat{\mathbf{w}}_{\mathrm{MLE}} = \arg\max_{\mathbf{w}} \mathcal{L}(\mathbf{w}, \sigma_n^2) = \arg\min_{\mathbf{w}} \bigl(-\mathcal{L}(\mathbf{w}, \sigma_n^2)\bigr) = \arg\min_{\mathbf{w}} \|\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}\|_2^2 = \hat{\mathbf{w}}_{\mathrm{OLS}}.$$
**Key insight:** Minimizing $C_2$ is not arbitrary; it is the exact maximum likelihood estimator under homoscedastic, independent Gaussian noise. Conversely, using $C_2$ implicitly assumes constant noise variance $\sigma_n^2$ and light Gaussian tails. More generally, minimizing $C_p = \sum_{n=1}^N |y_n - f(\mathbf{x}_n)|^p$ corresponds to a generalized Gaussian noise model (with $p = 1$ matching Laplace noise).

### 2. Closed-Form Noise Variance MLE

Treating $\sigma_n^2 > 0$ as a parameter alongside $\mathbf{w}$, substitute $\mathbf{w} = \hat{\mathbf{w}}_{\mathrm{MLE}}$ (which does not depend on $\sigma_n^2$) into $\mathcal{L}(\mathbf{w}, \sigma_n^2)$ and differentiate with respect to $\sigma_n^2$:
$$\frac{\partial \mathcal{L}}{\partial (\sigma_n^2)} = -\frac{N}{2\sigma_n^2} + \frac{1}{2(\sigma_n^2)^2}\|\mathbf{y} - \boldsymbol{\Phi}\hat{\mathbf{w}}_{\mathrm{MLE}}\|_2^2 = 0.$$
Multiplying by $2(\sigma_n^2)^2 > 0$ gives the unique stationary point (verified to be a global maximum because $\frac{\partial \mathcal{L}}{\partial (\sigma_n^2)} > 0$ for $\sigma_n^2 < \hat{\sigma}_{n,\mathrm{MLE}}^2$ and $< 0$ for $\sigma_n^2 > \hat{\sigma}_{n,\mathrm{MLE}}^2$):
$$\hat{\sigma}_{n,\mathrm{MLE}}^2 = \frac{1}{N}\|\mathbf{y} - \boldsymbol{\Phi}\hat{\mathbf{w}}_{\mathrm{MLE}}\|_2^2 = \frac{\mathrm{RSS}}{N}.$$

**Bias remark (Ch. 03 Bessel generalization):** Because $\hat{\mathbf{w}}_{\mathrm{MLE}}$ uses $P$ degrees of freedom to fit the training targets (for full-rank $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$), the residual vector $\mathbf{r} = (\mathbf{I}_N - \mathbf{H}_{\mathrm{hat}})\mathbf{y}$ lies in an $(N - P)$-dimensional subspace, where the projection matrix $\mathbf{H}_{\mathrm{hat}} = \boldsymbol{\Phi}(\boldsymbol{\Phi}^\top\boldsymbol{\Phi})^{-1}\boldsymbol{\Phi}^\top$ has $\operatorname{tr}(\mathbf{I}_N - \mathbf{H}_{\mathrm{hat}}) = N - P$. Thus $\mathbb{E}[\mathrm{RSS}] = (N - P)\sigma_n^2$, so $\hat{\sigma}_{n,\mathrm{MLE}}^2$ is biased downward by $\frac{N-P}{N}$ (severely so when $P$ approaches $N$; at exact interpolation $P = N$, $\hat{\sigma}_{n,\mathrm{MLE}}^2 = 0$!). The unbiased estimator is $s^2 = \frac{\mathrm{RSS}}{N - P}$.

### 3. Linear-in-Parameters Basis Expansions

A regression model is **linear in the parameters** $\mathbf{w}$ even when nonlinear in the input $\mathbf{x}$:
$$f_{\mathbf{w}}(\mathbf{x}) = w_0 + \sum_{j=1}^{P-1} w_j \phi_j(\mathbf{x}) = \boldsymbol{\phi}(\mathbf{x})^\top \mathbf{w}, \qquad \boldsymbol{\phi}(\mathbf{x}) = \bigl[1, \phi_1(\mathbf{x}), \dots, \phi_{P-1}(\mathbf{x})\bigr]^\top \in \mathbb{R}^P.$$
Stacking row vectors $\boldsymbol{\phi}(\mathbf{x}_n)^\top$ forms the **design matrix** $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ with entry **$\Phi_{nj} = \phi_j(\mathbf{x}_n)$** (row $n$ = datapoint, column $j$ = basis function; note `regression_non_linear.ipynb` accidentally swaps row/column wording in prose). Because $f_{\mathbf{w}}$ remains linear in $\mathbf{w}$, OLS, Gaussian MLE, and Ridge MAP keep identical closed-form equations with $\mathbf{X}$ replaced by $\boldsymbol{\Phi}$.

| Basis Family | Definition $\phi_j(\mathbf{x})$ | Conditioning & Domain | Extrapolation Far From Data |
|---|---|---|---|
| **Monomial / Polynomial** (1D) | $\phi_j(x) = x^j$, $j = 0, \dots, P-1$ | Vandermonde matrix; exponentially ill-conditioned as $P$ grows | Explodes as $w_{P-1} x^{P-1} \to \pm\infty$ |
| **Fourier / Sinusoidal** (1D) | $\phi_j(x) = \sin(j\pi x)$ ($j=1,\dots,P$) or paired $\sin(\omega_k x), \cos(\omega_k x)$ | Nearly orthogonal on uniform $[0,1]$; $\kappa_2(\boldsymbol{\Phi})$ stays small | Repeats periodically (ideal for oscillatory signals) |
| **Gaussian RBF** ($D$D) | $\phi_j(\mathbf{x}) = \exp\!\left(-\frac{\|\mathbf{x}-\boldsymbol{\mu}_j\|_2^2}{2\ell^2}\right)$ | Well-conditioned when spacing $\approx \ell$; requires $\mathcal{O}((L/\ell)^D)$ grid centers | Decays exponentially to $w_0$ (or $0$ without bias) |

*Completeness remark (legacy `regression.ipynb`):* A basis is **complete** in a function space (e.g. $L^2([a,b])$) if any function in the space can be approximated arbitrarily closely by a finite linear combination of basis elements — such as the complex Fourier basis $\{e^{i 2\pi k x / L}\}_{k\in\mathbb{Z}}$ or paired real $\{\cos(2\pi k x / L), \sin(2\pi k x / L)\}$. In practice we truncate to a finite $P$ basis functions; for sinusoidal regression without prior phase knowledge, pairing $\sin(\omega x)$ and $\cos(\omega x)$ at each frequency is essential because $a\cos(\omega x) + b\sin(\omega x) = A\sin(\omega x + \psi)$ spans **arbitrary phase shifts** $\psi$ linearly!

*Curse of dimensionality & adaptive centers:* Tiling a $D$-dimensional hypercube $[-L/2, L/2]^D$ with isotropic RBFs of lengthscale $\ell$ requires roughly $(L/\ell)^D$ basis functions—exponentially many in $D$. Practical mitigations include: (1) placing centers $\boldsymbol{\mu}_j$ on a random subset of training inputs or via $K$-means clustering (Ch. 08), (2) choosing $\ell$ via the **median heuristic** (median pairwise distance between inputs/centers), or (3) passing to implicit infinite-dimensional feature spaces via **kernels** and **Gaussian Processes** (Ch. 07, Ch. 11).

### Worked Example 6.1 — Exact OLS, Noise Variance MLE, Basis Comparison & Boston Housing

1. **Small-sample polynomial OLS (`comp0078` 1.1 Q1):** Dataset $\mathcal{D} = \{(1, 3), (2, 2), (3, 0), (4, 5)\}$ ($N = 4$). Using QR least squares for $\phi_j(x) = x^j$ ($j = 0, \dots, P-1$):

   | $P$ | Weights $\hat{\mathbf{w}}_{\mathrm{OLS}} = [w_0, \dots, w_{P-1}]^\top$ | RSS | $\mathrm{MSE} = \hat{\sigma}_{n,\mathrm{MLE}}^2$ |
   |---:|---|---:|---:|
   | $1$ | $[2.500000]$ | $13.000000$ | $3.250000$ |
   | $2$ | $[1.500000,\ 0.400000]$ | $12.200000$ | $3.050000$ |
   | $3$ | $[9.000000,\ -7.100000,\ 1.500000]$ | $3.200000$ | $0.800000$ |
   | $4$ | $[-5.000000,\ 15.166667,\ -8.500000,\ 1.333333]$ | $0.000000$ | $0.000000$ |

   At $P = 4 = N$, the cubic passes through all 4 points ($\mathrm{RSS} = 0$, so $\hat{\sigma}_{n,\mathrm{MLE}}^2 = 0$ even though $s^2 = 0/0$ is undefined!).

2. **Noise-variance MLE on `reg_lin` ($N = 10$):** Generated from $y = 1.2x + 0.3 + 0.1\varepsilon$ ($\sigma_n^2 = 0.01$). QR least squares recovers $\hat{\mathbf{w}}_{\mathrm{OLS}} = [0.308080,\ 1.167412]^\top$, $\mathrm{RSS} = 0.128664$, giving
   $$\hat{\sigma}_{n,\mathrm{MLE}}^2 = \frac{0.128664}{10} = 0.012866 \quad (\hat{\sigma}_{n,\mathrm{MLE}} = 0.113430), \qquad s^2 = \frac{0.128664}{8} = 0.016083 \quad (s = 0.126819).$$

3. **Monomial vs Fourier-sine on $g_\sigma(x) = \sin^2(2\pi x) + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, 0.07^2)$, irreducible noise MSE $= 0.00490$):**
   On $N = 30$ uniform points in $[0,1]$ (seed 42):

   | $P$ | $\kappa_2(\boldsymbol{\Phi}_{\mathrm{poly}})$ | $\kappa_2(\boldsymbol{\Phi}_{\mathrm{sin}})$ | 20-run Poly Test MSE | 20-run Sine Test MSE |
   |---:|---:|---:|---:|---:|
   | $2$ | $4.01$ | $1.10$ | $0.13424$ | $0.16185$ |
   | $4$ | — | — | $0.17051$ | $0.03572$ |
   | $5$ | $6.72 \times 10^2$ | $1.49$ | $0.10998$ | $0.00692$ |
   | $8$ | — | — | $0.37063$ | $0.00690$ |
   | $10$ | $4.88 \times 10^6$ | $2.00$ | $20.79757$ | $0.00792$ |
   | $14$ | singular in $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$ | $2.93$ | — | — |
   | $18$ | singular in $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}$ | $9.08$ | — | — |

   Notice the dramatic advantage of matching basis geometry to the target: the sine basis stays exquisitely conditioned ($\kappa_2 \le 9.08$ even at $P = 18$) and nears the Bayes noise floor ($0.00690$ vs $0.00490$), while monomial OLS explodes to test MSE $20.80$ by $P = 10$.

4. **Polynomial vs RBF on `reg_nonlin` ($N = 10$ train, $M = 40$ val; true generator adds $0.1\varepsilon_1 + 0.1\varepsilon_2 \implies \sigma_n^2 = 0.02, \sigma_n = 0.1414$):**
   At $P = 6$ ($D = 5$), polynomial OLS achieves $\mathrm{RSS} = 0.09077$ (val RMS $0.17914$), whereas 6 Gaussian RBFs ($\mu_j = j/5, \ell^2 = 0.05$) achieve $\mathrm{RSS} = 0.10622$ (val RMS $0.16231$).

5. **Boston Housing baseline (`Boston-filtered.csv`, $N = 506$, $D = 12$ predictors, target `MEDV`: mean $22.5328$, pop. variance $84.4196$, range $[5.0, 50.0]$):**
   Across **20 paired** 2/3–1/3 random splits ($N = 338$ train, $M = 168$ test; `seed = 42 + run`), using fixed `lstsq` with 1D `(N,)` targets:
   - Naive mean baseline: train MSE $83.90 \pm 5.32$, test MSE $85.68 \pm 10.86$
   - Best single predictors (test MSE): `RM` $46.44 \pm 9.00$; `LSTAT` $39.22 \pm 4.90$
   - All 12 attributes + intercept: train MSE $21.37 \pm 2.07$, test MSE $26.19 \pm 4.77$

---

## `06.2` Bias–Variance, Regularization (Ridge = Gaussian MAP) & Student-$t$ Outlier Robustness

### 1. Weight Explosion & Bias–Variance Trade-Off

Recall from Ch. 03 that for a target $y = f(\mathbf{x}) + \varepsilon$ with $\mathbb{E}[\varepsilon] = 0$, $\mathrm{Var}[\varepsilon] = \sigma_n^2$, the expected squared prediction error of an estimator $\hat{f}_{\mathcal{D}}(\mathbf{x})$ decomposes as:
$$\mathbb{E}_{\mathcal{D}, y}\!\left[(y - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2\right] = \underbrace{\bigl(\mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x})] - f(\mathbf{x})\bigr)^2}_{\text{Bias}^2} + \underbrace{\mathrm{Var}_{\mathcal{D}}\bigl[\hat{f}_{\mathcal{D}}(\mathbf{x})\bigr]}_{\text{Variance}} + \underbrace{\sigma_n^2}_{\text{Irreducible noise}}.$$
As polynomial degree $D$ increases (or RBF lengthscale $\ell$ decreases), training RMS decreases monotonically toward zero, but **unregularized MLE weights explode in magnitude with alternating signs**—producing steep oscillations that thread through every noisy sample. That lowers bias while inflating variance massively (on `reg_nonlin` at $D = 9$: $\|\hat{\mathbf{w}}\|_2 = 3.66 \times 10^7$, train RMS $= 0.00000$, val RMS $= 315.60$!).

### 2. Ridge Regression = Isotropic Gaussian MAP

To discourage extreme weights, place an independent zero-mean isotropic Gaussian prior over $\mathbf{w} \in \mathbb{R}^P$:
$$p(\mathbf{w} \mid \sigma_{\mathbf{w}}^2) = \mathcal{N}(\mathbf{w} \mid \mathbf{0}, \sigma_{\mathbf{w}}^2 \mathbf{I}_P) = \frac{1}{(2\pi\sigma_{\mathbf{w}}^2)^{P/2}} \exp\!\left(-\frac{1}{2\sigma_{\mathbf{w}}^2}\mathbf{w}^\top\mathbf{w}\right).$$
*(Note: `MLMI1/02_Regression.ipynb` and `regression_regularisation.ipynb` drop the exponent $P/2$ on $(2\pi\sigma_{\mathbf{w}}^2)$ — fixed here.)*

By Bayes' rule, the posterior satisfies
$$p(\mathbf{w} \mid \mathbf{y}, \boldsymbol{\Phi}, \sigma_n^2, \sigma_{\mathbf{w}}^2) = \frac{p(\mathbf{y} \mid \boldsymbol{\Phi}, \mathbf{w}, \sigma_n^2)\,p(\mathbf{w} \mid \sigma_{\mathbf{w}}^2)}{p(\mathbf{y} \mid \boldsymbol{\Phi}, \sigma_n^2, \sigma_{\mathbf{w}}^2)} \propto p(\mathbf{y} \mid \boldsymbol{\Phi}, \mathbf{w}, \sigma_n^2)\,p(\mathbf{w} \mid \sigma_{\mathbf{w}}^2).$$
Taking logarithms and dropping terms independent of $\mathbf{w}$:
$$\ln p(\mathbf{w} \mid \mathbf{y}, \boldsymbol{\Phi}, \sigma_n^2, \sigma_{\mathbf{w}}^2) = -\frac{1}{2\sigma_n^2}(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w})^\top(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}) - \frac{1}{2\sigma_{\mathbf{w}}^2}\mathbf{w}^\top\mathbf{w} + \text{const.}$$
Multiplying by $-2\sigma_n^2 < 0$ converts maximization to minimization and defines the canonical **Ridge regularization weight** $\lambda = \frac{\sigma_n^2}{\sigma_{\mathbf{w}}^2} > 0$:
$$\hat{\mathbf{w}}_{\mathrm{MAP}} = \arg\min_{\mathbf{w}} \Bigl\{\underbrace{\|\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}\|_2^2 + \lambda\,\|\mathbf{w}\|_2^2}_{C_2^{(\mathrm{reg})}(\mathbf{w})}\Bigr\}, \qquad \lambda = \frac{\sigma_n^2}{\sigma_{\mathbf{w}}^2}.$$

> **Errata Resolution (`E-P0-13` & `E-P0-12`):**
> - Both `MLMI1/02_Regression.ipynb` (Cell 1, L70) and `mphil-intro-module/regression/regression_regularisation.ipynb` (Cell 7, L165) erroneously write **`- \alpha \mathbf{w}^\top\mathbf{w}`** inside $\arg\min$! The negative sign came from forgetting to negate the prior term when flipping $\arg\max \to \arg\min$. The true penalized objective **adds** $+\lambda\mathbf{w}^\top\mathbf{w}$ (otherwise large weights would be *rewarded* and the minimum would be $-\infty$). Also note the factor-of-2 convention: $\arg\min_{\mathbf{w}} \{\|\mathbf{y}-\boldsymbol{\Phi}\mathbf{w}\|_2^2 + \lambda\|\mathbf{w}\|_2^2\}$ has gradient $-2\boldsymbol{\Phi}^\top(\mathbf{y}-\boldsymbol{\Phi}\mathbf{w}) + 2\lambda\mathbf{w} = \mathbf{0}$, yielding the exact equation below.
> - `Part-IIA-Notes/3F8-Inference/Supervised Learning.md` (L194) writes $(\widetilde{\mathbf{X}}^\top\widetilde{\mathbf{X}}^{-2} + \lambda\mathbf{I})^{-1}\sigma^{-2}\widetilde{\mathbf{X}}^\top\mathbf{y}$, dropping $\sigma$ before $^{-2}$. Using `3F8`'s local prior precision $\lambda_{\mathrm{3F8}} = \sigma_{\mathbf{w}}^{-2}$, the corrected formula is $(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}\,\sigma_n^{-2} + \sigma_{\mathbf{w}}^{-2}\mathbf{I}_P)^{-1}\sigma_n^{-2}\boldsymbol{\Phi}^\top\mathbf{y} = (\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P)^{-1}\boldsymbol{\Phi}^\top\mathbf{y}$ with $\lambda = \sigma_n^2/\sigma_{\mathbf{w}}^2$.

Setting $\nabla_{\mathbf{w}} C_2^{(\mathrm{reg})}(\mathbf{w}) = -2\boldsymbol{\Phi}^\top(\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}) + 2\lambda\mathbf{w} = \mathbf{0}$ yields:
$$(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P)\hat{\mathbf{w}}_{\mathrm{MAP}} = \boldsymbol{\Phi}^\top\mathbf{y} \implies \boxed{\hat{\mathbf{w}}_{\mathrm{MAP}} = (\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P)^{-1}\boldsymbol{\Phi}^\top\mathbf{y}}.$$
Because $\boldsymbol{\Phi}^\top\boldsymbol{\Phi} \succeq 0$ and $\lambda > 0$, the matrix $\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P$ is **always strictly positive definite** and invertible—even when $N < P$ or columns are collinear! *(Note: in practice, one often leaves the intercept $w_0$ unpenalized by setting penalty entry $0$ on row/col $0$ so predictions remain shift-equivariant.)*

*Connection to Ch. 09:* Because both prior and likelihood are Gaussian, the **entire posterior** over weights is Gaussian, $p(\mathbf{w}\mid\mathbf{y}, \boldsymbol{\Phi}) = \mathcal{N}(\mathbf{w}\mid\boldsymbol{\mu}_{\mathbf{w}}, \boldsymbol{\Sigma}_{\mathbf{w}})$, so $\hat{\mathbf{w}}_{\mathrm{MAP}} = \boldsymbol{\mu}_{\mathbf{w}}$. Full Bayesian linear regression, posterior predictive uncertainty bands, and streaming updates are derived in **Chapter 09 (`M09`)**.

### 3. Spectral (SVD) Interpretation of Shrinkage & Prior Function Variance

Substitute the SVD $\boldsymbol{\Phi} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (singular values $s_j \ge 0$, columns $\mathbf{v}_j$ of $\mathbf{V}$, $\mathbf{u}_j$ of $\mathbf{U}$):
$$\hat{\mathbf{w}}_{\mathrm{OLS}} = \sum_{j=1}^{r} \frac{1}{s_j} (\mathbf{u}_j^\top\mathbf{y})\,\mathbf{v}_j, \qquad \hat{\mathbf{w}}_{\mathrm{MAP}} = \sum_{j=1}^{P} \underbrace{\frac{s_j^2}{s_j^2 + \lambda}}_{f_j \in [0, 1)} \cdot \frac{1}{s_j} (\mathbf{u}_j^\top\mathbf{y})\,\mathbf{v}_j = \sum_{j=1}^{P} \frac{s_j}{s_j^2 + \lambda} (\mathbf{u}_j^\top\mathbf{y})\,\mathbf{v}_j.$$
- High-signal directions ($s_j^2 \gg \lambda$) pass nearly unchanged: $f_j \approx 1$.
- Weak/collinear directions ($s_j^2 \ll \lambda$) are heavily damped: $f_j \approx s_j^2 / \lambda \to 0$, preventing $1/s_j$ noise amplification.
- **Effective degrees of freedom:** $\mathrm{df}(\lambda) = \operatorname{tr}\!\bigl(\boldsymbol{\Phi}(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P)^{-1}\boldsymbol{\Phi}^\top\bigr) = \sum_{j=1}^P \frac{s_j^2}{s_j^2 + \lambda} \in (0, r]$.
- **Limiting case:** As $\lambda \to \infty$, $\hat{\mathbf{w}}_{\mathrm{MAP}} \approx \lambda^{-1}\boldsymbol{\Phi}^\top\mathbf{y} \to \mathbf{0}$ (high bias, zero variance).

**Prior distribution over functions (`mphil` `regression_regularisation` Q1b):** If $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma_{\mathbf{w}}^2\mathbf{I}_P)$ and $f_{\mathbf{w}}(\mathbf{x}) = \sum_{j=0}^{P-1} w_j \phi_j(\mathbf{x})$, then:
$$\mathbb{E}_{\mathbf{w}}[f_{\mathbf{w}}(\mathbf{x})] = \sum_{j=0}^{P-1} \mathbb{E}[w_j]\,\phi_j(\mathbf{x}) = 0,$$
$$\mathrm{Var}_{\mathbf{w}}[f_{\mathbf{w}}(\mathbf{x})] = \mathbb{E}_{\mathbf{w}}[f_{\mathbf{w}}(\mathbf{x})^2] = \sum_{j=0}^{P-1}\sum_{k=0}^{P-1} \underbrace{\mathbb{E}[w_j w_k]}_{\sigma_{\mathbf{w}}^2 \delta_{jk}} \phi_j(\mathbf{x})\phi_k(\mathbf{x}) = \sigma_{\mathbf{w}}^2 \sum_{j=0}^{P-1} \phi_j(\mathbf{x})^2.$$
- For **polynomials**, $\mathrm{Var}[f(x)] = \sigma_{\mathbf{w}}^2 \sum_{j=0}^{D} x^{2j}$ explodes as $|x|^{2D}$ away from the origin.
- For **Gaussian RBFs** (without constant bias), $\mathrm{Var}[f(\mathbf{x})] = \sigma_{\mathbf{w}}^2 \sum_{j=1}^{P-1} \exp(-\|\mathbf{x}-\boldsymbol{\mu}_j\|_2^2 / \ell^2) \to 0$ rapidly outside the data region.

### 4. Heavy-Tailed Outlier Robustness: Gaussian vs Laplace ($L_1$) vs Student-$t_\nu$

Let $r_n = y_n - f_{\mathbf{w}}(\mathbf{x}_n)$ denote the $n$-th residual. Under a generic i.i.d. noise likelihood $p(r_n)$, the negative log-likelihood is $\mathcal{J}(\mathbf{w}) = \sum_{n=1}^N \rho(r_n)$ where $\rho(r) = -\ln p(r)$, and its **influence function** (gradient magnitude per sample) is $\psi(r) = \rho'(r)$.

| Noise Likelihood | Density $p(r)$ (zero mean) | Per-Sample NLL $\rho(r)$ (up to const.) | Influence $\psi(r) = \rho'(r)$ | Tail Behavior ($\|r\| \to \infty$) |
|---|---|---|---|---|
| **Gaussian** | $\frac{1}{\sqrt{2\pi}\sigma_n}\exp\!\left(-\frac{r^2}{2\sigma_n^2}\right)$ | $\frac{r^2}{2\sigma_n^2}$ | $\frac{r}{\sigma_n^2}$ | **Unbounded linear pull** — one outlier destroys fit |
| **Laplace** ($L_1$) | $\frac{1}{2b}\exp\!\left(-\frac{\|r\|}{b}\right)$ | $\frac{\|r\|}{b}$ | $\frac{\operatorname{sgn}(r)}{b}$ | **Constant bounded pull** (median regression) |
| **Student-$t_\nu$** (scale $s$) | $\propto \left(1 + \frac{r^2}{\nu s^2}\right)^{-(\nu+1)/2}$ | $\frac{\nu+1}{2}\ln\!\left(1 + \frac{r^2}{\nu s^2}\right)$ | $\frac{(\nu+1)r}{\nu s^2 + r^2}$ | **Redescending to $0$** — extreme outliers ignored! |

*Variance parameterization note (fixing `regression_regularisation.ipynb` Cell 17):* For a Student-$t_\nu$ with $\nu > 2$, $\mathrm{Var}[r] = \frac{\nu}{\nu-2}s^2$. Solving for the scale gives $s^2 = \frac{\nu-2}{\nu}\mathrm{Var}[r]$, so substituting into $1 + \frac{r^2}{\nu s^2}$ yields $1 + \frac{r^2}{(\nu-2)\mathrm{Var}[r]}$ — **not** $1 + \frac{\nu}{\nu-2}\frac{r^2}{\mathrm{Var}[r]}$. Neither Laplace nor Student-$t$ admits a closed-form MLE, but both can be optimized via gradient methods / iteratively reweighted least squares (IRLS), and Student-$t$ is non-convex (multiple local optima possible for small $\nu$).

### Worked Example 6.2 — Ridge Rescue at $D = 9$, SVD Filter Factors & Outlier Influence

1. **Ridge sweep on `reg_nonlin` ($N = 10$ train, $M = 40$ val, polynomial degree $D = 9$, $P = 10$):**

   | $\lambda$ | $\|\hat{\mathbf{w}}_{\mathrm{MAP}}\|_2$ | Train RMS | Validation RMS | Regime |
   |---:|---:|---:|---:|---|
   | $0$ (OLS) | $36{,}635{,}637.455$ | $0.00000$ | $315.59804$ | Catastrophic interpolation overfitting |
   | $10^{-6}$ | $39.496$ | $0.09089$ | $0.15613$ | Strongly stabilized |
   | $10^{-5}$ | $25.022$ | $0.09203$ | $0.16034$ | Low bias, low variance |
   | $10^{-4}$ | $21.383$ | $0.09570$ | **$0.14892$** | Best validation RMS (**$2{,}119\times$ better** than OLS!) |
   | $10^{-2}$ | $4.601$ | $0.24260$ | $0.28146$ | Slight underfitting |
   | $1.0$ | $0.453$ | $0.37336$ | $0.64312$ | Severe underfitting |

2. **SVD filter factors at $\lambda = 1$:**
   - $s = 10.0$: $f = \frac{100}{101} = 0.990099$; coeff. factor $\frac{s}{s^2+1} = 0.099010$ vs OLS $1/s = 0.1000$.
   - $s = 1.0$: $f = \frac{1}{2} = 0.500000$; coeff. factor $0.500000$ vs OLS $1.0000$.
   - $s = 0.1$: $f = \frac{0.01}{1.01} = 0.009901$; coeff. factor $0.099010$ vs OLS $10.0000$ (**$101\times$ noise damping**).

3. **Outlier influence $\psi(r)$ (unit scale $\sigma_n = b = s = 1$):**

   | Residual $r$ | Gaussian $\psi(r)$ | Laplace $\psi(r)$ | Student-$t_{\nu=1}$ (Cauchy) | Student-$t_{\nu=3}$ |
   |---:|---:|---:|---:|---:|
   | $0.5$ | $0.50$ | $1.00$ | $0.80000$ | $0.61538$ |
   | $2.0$ | $2.00$ | $1.00$ | $0.80000$ | $1.14286$ |
   | $10.0$ | $10.00$ | $1.00$ | $0.19802$ | $0.38835$ |
   | $50.0$ | **$50.00$** | $1.00$ | **$0.03998$** | **$0.07990$** |

---

## `06.3` $k$-NN Consistency, Bayes Risk under Label Noise & Sparse Concept Sample Complexity

### 1. $k$-Nearest Neighbors & $L_p$ Geometry

Given training data $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$ and a query $\mathbf{x}^\star \in \mathbb{R}^D$, the $L_p$ (Minkowski) distance ($p \ge 1$) is
$$d_p(\mathbf{x}^\star, \mathbf{x}_n) = \|\mathbf{x}^\star - \mathbf{x}_n\|_p = \left(\sum_{d=1}^D |x^\star_d - x_{n,d}|^p\right)^{1/p}.$$
Let $\mathcal{N}_k(\mathbf{x}^\star)$ be the index set of the $k$ smallest distances $d_p(\mathbf{x}^\star, \mathbf{x}_n)$. The **$k$-NN classifier** outputs the majority label:
$$\hat{y}(\mathbf{x}^\star) = \arg\max_{c \in \{0,\dots,K-1\}} \sum_{n \in \mathcal{N}_k(\mathbf{x}^\star)} \mathbb{I}(y_n = c),$$
breaking ties uniformly at random (or reducing $k$ by 1 for binary odd-$k$ preference).
- For $k = 1$, $L_2$ induces a **Voronoi tessellation** of $\mathbb{R}^D$ — zero training cost, $\mathcal{O}(ND)$ naive query cost, high variance (noisy "islands").
- Increasing $k$ smooths boundaries (lower variance, higher bias). Standardizing features is essential whenever input dimensions have different physical units.
- Limitations: expensive memory/query time for large $N$, hard discrete predictions (unless reporting empirical vote fractions), and severe degradation in high dimensions (curse of dimensionality).

### 2. Bayes Optimal Risk, Label Noise & Consistency

For binary classification $y \in \{0,1\}$, define the posterior regression function $\eta_1(\mathbf{x}) = P(y = 1 \mid \mathbf{x})$. Under 0–1 loss, the **Bayes optimal classifier** is $h^*(\mathbf{x}) = \mathbb{I}(\eta_1(\mathbf{x}) \ge 1/2)$, and its irreducible error rate is the **Bayes risk**:
$$R^* = \mathbb{E}_{\mathbf{x}}\!\bigl[\min\bigl(\eta_1(\mathbf{x}),\,1 - \eta_1(\mathbf{x})\bigr)\bigr].$$

**Label-noise derivation (`comp0078` 2.1):** Suppose a deterministic concept $h_{S,3}(\mathbf{x}) \in \{0,1\}$ (majority vote of 3 nearest centers among 100 uniform points in $[0,1]^2$) is corrupted as follows: with probability $0.8$ we keep $h_{S,3}(\mathbf{x})$, and with probability $0.2$ we replace it with an independent fair coin flip $\mathrm{Bern}(0.5)$. Then:
$$P(y = h_{S,3}(\mathbf{x}) \mid \mathbf{x}) = 0.8 \cdot 1 + 0.2 \cdot 0.5 = 0.90, \qquad P(y \neq h_{S,3}(\mathbf{x}) \mid \mathbf{x}) = 0.2 \cdot 0.5 = 0.10.$$
Therefore $\min(\eta_1(\mathbf{x}), 1-\eta_1(\mathbf{x})) = 0.10$ everywhere, giving exact Bayes risk **$R^* = 0.10$**.

**Theorem 6.1 (Cover–Hart 1-NN Bound, 1967):** Under mild continuity assumptions on the feature density and $\eta_1(\mathbf{x})$, the asymptotic expected error $R_{\mathrm{1NN}} = \lim_{N\to\infty} \mathbb{E}[P(\hat{y}_{\mathrm{1NN}}(\mathbf{x}) \neq y)]$ satisfies
$$R^* \le R_{\mathrm{1NN}} \le 2R^*(1 - R^*) \le 2R^*.$$
*Intuition:* As $N \to \infty$, the nearest neighbor $\mathbf{x}_{(1)}$ converges to $\mathbf{x}$, so the probability of mismatch between two independent draws $y, y_{(1)}$ with Bernoulli parameter $\eta_1(\mathbf{x})$ is $2\eta_1(\mathbf{x})(1 - \eta_1(\mathbf{x}))$.

**Theorem 6.2 (Stone's Consistency Theorem, 1977):** For $k$-NN to be **universally Bayes-consistent** ($\lim_{N\to\infty} \mathbb{E}[R_{k\mathrm{NN}}] = R^*$), it suffices that as $N \to \infty$:
$$k(N) \to \infty \qquad \text{AND} \qquad \frac{k(N)}{N} \to 0.$$
Intuitively, $k(N) \to \infty$ kills vote variance (averaging out label noise), while $k(N)/N \to 0$ keeps the neighborhood radius shrinking to zero (killing bias). In `comp0078` 2.1 Protocol B, this manifests as a sublinearly growing optimal neighbor count $k^*(N)$ (e.g. $k^*(N) \propto N^{\alpha_k}$ with $0 < \alpha_k < 1$).

### 3. Sparse Concept Sample Complexity: LS vs Perceptron vs Winnow vs 1-NN

Consider the sparse target problem (`UCL-MSc-DSML/COMP0078` CW2 Part 3) in $D$ dimensions (denoted $n$ in the upstream notebook):
- True concept depends on **only one coordinate**: $y = x_1$, while $x_2, \dots, x_D$ are pure i.i.d. Rademacher/Bernoulli distractors.
- Sample encoding: $\mathbf{x} \in \{-1, +1\}^D$ ($y \in \{-1, +1\}$) for **Least Squares**, **Perceptron**, and **1-NN**; $\mathbf{x} \in \{0, 1\}^D$ ($y \in \{0, 1\}$) for **Winnow**.
- **Sample complexity** $m(D)$ is the smallest training size $N$ such that generalization error is $\le \varepsilon$ (e.g. $\varepsilon = 0.10$) with confidence $1 - \delta$ (e.g. $\delta = 0.05$).

| Algorithm | Update / Prediction Rule | Theoretical Mistake / Sample Complexity | Scaling in $D$ |
|---|---|---|---|
| **Min-norm Least Squares** | $\mathbf{w} = \mathbf{X}^+\mathbf{y}$, $\hat{y} = \operatorname{sgn}_+(\mathbf{w}^\top\mathbf{x})$ | Rotation-invariant; spreads energy across all $D$ dims | $\Theta(D)$ (linear) |
| **Perceptron** | Init $\mathbf{w}=\mathbf{0}$; if $\hat{y}_i \neq y_i$: $\mathbf{w} \leftarrow \mathbf{w} + y_i\mathbf{x}_i$ | Novikoff bound: $\le R^2 / \gamma^2 = D$ ($R = \sqrt{D}, \gamma = 1$) | $\Theta(D)$ (linear) |
| **Winnow** (Littlestone, 1988) | Init $\mathbf{w}=\mathbf{1}$; $\hat{y}_i = \mathbb{I}(\mathbf{w}^\top\mathbf{x}_i \ge D)$; if $\hat{y}_i \neq y_i$: $w_j \leftarrow w_j \cdot 2^{(y_i - \hat{y}_i)x_{ij}}$ | For $k$-sparse disjunction ($k=1$): $O(k \ln D)$ mistakes | $\Theta(\ln D)$ (**logarithmic!**) |
| **1-NN** | Predict label of closest $\mathbf{x}_i \in \mathbf{X}_{\text{train}}$ in $L_2$ | Must cover hypercube neighborhoods; volume grows with $D$ | $\Theta(c^D)$ (**exponential!**) |

**Why Winnow crushes Perceptron & LS on sparse targets:** Additive updates (Perceptron) increase/decrease weights by $\pm 1$, so clearing $D-1$ irrelevant features requires $\Omega(D)$ examples. Multiplicative updates (**Winnow**) **double** active weights on false negatives ($y_i=1, \hat{y}_i=0$) and **halve** active weights on false positives ($y_i=0, \hat{y}_i=1$):
- Every false positive cuts the total weight sum $\sum_{j=1}^D w_j$ by a large fraction, while $w_1$ is **never** demoted (whenever $x_1 = 0$, $w_1 \cdot 2^0 = w_1$!).
- Thus irrelevant weights collapse exponentially fast in just $\mathcal{O}(\ln D)$ examples.
- *(Note on `least_square` tie handling: map score `0` to `+1` via `np.where(s >= 0, 1, -1)` rather than `np.sign(s)`, which outputs `0` on ties.)*

### 4. One-Sided Hoeffding Bound for Empirical Test-Error Certification

Let $Z_1, \dots, Z_{M_{\text{test}}} \in \{0, 1\}$ be i.i.d. test-error indicators $Z_i = \mathbb{I}(\hat{y}_i \neq y_i)$ with true generalization error $\varepsilon_{\text{true}} = \mathbb{E}[Z_i]$ and empirical test error $\hat{\varepsilon}_{\text{test}} = \frac{1}{M_{\text{test}}}\sum_{i=1}^{M_{\text{test}}} Z_i$. By **Hoeffding's inequality** for bounded $[0, 1]$ variables, for any $t > 0$:
$$P\bigl(\varepsilon_{\text{true}} - \hat{\varepsilon}_{\text{test}} \ge t\bigr) \le \exp\!\bigl(-2 M_{\text{test}} t^2\bigr).$$
Setting the right-hand side equal to failure probability $\delta \in (0, 1)$ and solving for $t$ gives $t = \sqrt{\frac{\ln(1/\delta)}{2 M_{\text{test}}}}$. Thus, with probability at least $1 - \delta$, $\varepsilon_{\text{true}} < \hat{\varepsilon}_{\text{test}} + \sqrt{\frac{\ln(1/\delta)}{2 M_{\text{test}}}}$. To certify $\varepsilon_{\text{true}} \le \varepsilon$, require the **safe empirical test-error threshold**:
$$\hat{\varepsilon}_{\max} = \varepsilon - \sqrt{\frac{\ln(1/\delta)}{2 M_{\text{test}}}}.$$

### Worked Example 6.3 — Bayes Risk, Hoeffding Threshold & Winnow Promotion/Demotion Trace

1. **Bayes risk & Cover–Hart (`comp0078` 2.1):** With 20% random uniform relabeling, $R^* = 0.20 \times 0.50 = 0.1000$, and Cover–Hart bounds asymptotic 1-NN error by $0.1000 \le R_{\mathrm{1NN}} \le 2(0.10)(0.90) = 0.1800$. *(The upstream notebook recorded `k=1` finite-sample mean error $0.2052$, dropping to $0.1441$ by `k=7` at $N=4000$.)*
2. **Hoeffding threshold (`COMP0078` CW2 Part 3):** For target error $\varepsilon = 0.10$, failure probability $\delta = 0.05$, and test size $M_{\text{test}} = 2000$:
   $$t = \sqrt{\frac{\ln(20)}{4000}} = 0.0273666415 \implies \hat{\varepsilon}_{\max} = 0.10 - 0.0273666415 = 0.0726333585.$$
   To tighten the margin to $t = 0.01$ at $\delta = 0.05$ requires $M_{\text{test}} \ge \left\lceil\frac{\ln(20)}{2 \times 0.01^2}\right\rceil = \mathbf{14{,}979}$ test points.
3. **Hand-traced Winnow ($D = 4$, threshold $\theta = 4$, target $y = x_1$, $\mathbf{w}^{(0)} = [1, 1, 1, 1]^\top$):**
   - Step 1: $\mathbf{x}_1 = [1, 0, 0, 0]^\top$, $y_1 = 1$. Score $\mathbf{w}^\top\mathbf{x}_1 = 1 < 4 \implies \hat{y}_1 = 0$ (false negative, err $= +1$). Multiply active $x_{1j}=1$ weights by $2^{+1}$: $\mathbf{w}^{(1)} = [2, 1, 1, 1]^\top$.
   - Step 2: $\mathbf{x}_2 = [1, 1, 0, 0]^\top$, $y_2 = 1$. Score $= 2 + 1 = 3 < 4 \implies \hat{y}_2 = 0$ (err $= +1$). Update: $\mathbf{w}^{(2)} = [4, 2, 1, 1]^\top$.
   - Step 3: $\mathbf{x}_3 = [0, 1, 1, 1]^\top$, $y_3 = 0$. Score $= 2 + 1 + 1 = 4 \ge 4 \implies \hat{y}_3 = 1$ (false positive, err $= -1$). Multiply active $x_{3j}=1$ weights by $2^{-1}$: $\mathbf{w}^{(3)} = [4, 1, 0.5, 0.5]^\top$.
   *(In just 3 steps, the relevant weight $w_1 = 4$ dominates the distractors $[1, 0.5, 0.5]$!)*

---

## `06.4` Logistic & Softmax Regression (Gradient Ascent, Concavity Hessian, Probit & Asymmetric Loss)

### 1. Binary Logistic Model, Geometry & Generative LDA Link

Augment inputs with a constant bias feature $\mathbf{x}_n = [1, x_{n,1}, \dots, x_{n,D}]^\top \in \mathbb{R}^{D+1}$ and weights $\mathbf{w} = [w_0, w_1, \dots, w_D]^\top$. Binary logistic regression computes the linear **logit** (activation) $a_n = \mathbf{w}^\top\mathbf{x}_n$ and squashes it through the **logistic sigmoid**:
$$p(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}) = \sigma(a_n) = \frac{1}{1 + e^{-a_n}}, \qquad p(y_n = 0 \mid \mathbf{x}_n, \mathbf{w}) = 1 - \sigma(a_n) = \sigma(-a_n).$$
- **Hyperplane geometry:** Decomposing $\mathbf{x} = \mathbf{x}_\parallel + \mathbf{x}_\perp$ relative to $\mathbf{w}_{1:D}$ shows the model depends only on the signed projection along unit direction $\hat{\mathbf{w}} = \mathbf{w}_{1:D}/\|\mathbf{w}_{1:D}\|_2$ (which sets boundary **orientation**), while $\|\mathbf{w}_{1:D}\|_2$ controls transition **steepness**. The $p = 0.5$ decision boundary is the hyperplane $\mathbf{w}^\top\mathbf{x} = 0$.
- **Why OLS fails on classification:** Fitting linear regression to $y_n \in \{0, 1\}$ produces unbounded outputs outside $[0,1]$ and breaks down under **class imbalance** (with many more class-0 than class-1 points, the line pulls flat toward $y = 0$, misclassifying class-1 points even when cleanly separable!).

**Proposition 6.1 (Shared-Covariance Gaussian LDA $\implies$ Logistic Form):** Suppose $y \sim \mathrm{Bern}(\pi)$ and $\mathbf{x} \mid y = k \sim \mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma})$ for $k \in \{0, 1\}$ with **shared** positive-definite covariance $\boldsymbol{\Sigma}$. By Bayes' rule:
$$p(y = 1 \mid \mathbf{x}) = \frac{p(\mathbf{x} \mid y = 1)p(y = 1)}{p(\mathbf{x} \mid y = 1)p(y = 1) + p(\mathbf{x} \mid y = 0)p(y = 0)} = \frac{1}{1 + e^{-a(\mathbf{x})}} = \sigma(a(\mathbf{x})),$$
where the **log-odds ratio** is (**fixing `E-P0-09`** — `logistic_regression_ML_fitting.ipynb` Q2 inverted the fraction!):
$$a(\mathbf{x}) = \ln\!\left(\frac{p(\mathbf{x} \mid y = 1)\,p(y = 1)}{p(\mathbf{x} \mid y = 0)\,p(y = 0)}\right).$$
Substituting the Gaussian densities, the normalizing constants $(2\pi)^{-D/2}|\boldsymbol{\Sigma}|^{-1/2}$ and quadratic terms $-\frac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x}$ cancel exactly:
$$\begin{aligned}
a(\mathbf{x}) &= -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_1)^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu}_1) + \frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_0)^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu}_0) + \ln\!\frac{\pi}{1 - \pi} \\
&= \underbrace{(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)^\top\boldsymbol{\Sigma}^{-1}}_{\mathbf{w}^\top}\mathbf{x} + \underbrace{\left(-\frac{1}{2}\boldsymbol{\mu}_1^\top\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}_1 + \frac{1}{2}\boldsymbol{\mu}_0^\top\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}_0 + \ln\!\frac{\pi}{1 - \pi}\right)}_{w_0}.
\end{aligned}$$
Thus generative shared-covariance Gaussian **LDA** yields the exact same functional form as discriminative **logistic regression** (though MLE estimates differ: LDA fits the joint $p(\mathbf{x}, y)$ whereas logistic fits the conditional $p(y \mid \mathbf{x})$). If $\boldsymbol{\Sigma}_1 \neq \boldsymbol{\Sigma}_0$, the quadratic terms do not cancel and the boundary becomes hyper-quadratic (QDA, Ch. 09/10).

### 2. Bernoulli Cross-Entropy, Exact Gradient & Concavity Proof

Writing $\sigma_n = \sigma(\mathbf{w}^\top\mathbf{x}_n)$, the i.i.d. Bernoulli likelihood and log-likelihood (in **nats**) are:
$$p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = \prod_{n=1}^N \sigma_n^{y_n}(1 - \sigma_n)^{1 - y_n}, \qquad \mathcal{L}(\mathbf{w}) = \sum_{n=1}^N \bigl[y_n \ln \sigma_n + (1 - y_n)\ln(1 - \sigma_n)\bigr].$$
First establish the sigmoid derivative identity:
$$\sigma'(a) = \frac{e^{-a}}{(1 + e^{-a})^2} = \frac{1}{1 + e^{-a}}\cdot\frac{e^{-a}}{1 + e^{-a}} = \sigma(a)\bigl(1 - \sigma(a)\bigr).$$
Using $\nabla_{\mathbf{w}}\sigma_n = \sigma_n(1 - \sigma_n)\mathbf{x}_n$:
$$\nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}) = \sum_{n=1}^N \left[\frac{y_n}{\sigma_n} - \frac{1 - y_n}{1 - \sigma_n}\right]\sigma_n(1 - \sigma_n)\mathbf{x}_n = \sum_{n=1}^N (y_n - \sigma_n)\mathbf{x}_n = \mathbf{X}^\top(\mathbf{y} - \boldsymbol{\sigma}).$$
*(Equivalently, in the $y_n \in \{-1, +1\}$ convention of `3F8`, $p(y_n\mid\mathbf{x}_n,\mathbf{w}) = \sigma(y_n\mathbf{w}^\top\mathbf{x}_n)$ and $\nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w}) = \sum_{n=1}^N y_n\bigl(1 - \sigma(y_n\mathbf{w}^\top\mathbf{x}_n)\bigr)\mathbf{x}_n$.)*

Because $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{0}$ has no closed-form solution, we maximize $\mathcal{L}(\mathbf{w})$ iteratively via **batch gradient ascent** with learning rate $\eta > 0$:
$$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} + \eta\,\mathbf{X}^\top\bigl(\mathbf{y} - \boldsymbol{\sigma}^{(t)}\bigr)$$
*(dividing the gradient by $N$ corresponds to maximizing the mean log-likelihood $\frac{1}{N}\mathcal{L}(\mathbf{w})$, keeping step sizes independent of dataset size $N$)*.

**Theorem 6.3 (Concavity of the Logistic Log-Likelihood):** Differentiating $\nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w})$ again gives the Hessian:
$$\mathbf{H}(\mathbf{w}) = \nabla_{\mathbf{w}}^2 \mathcal{L}(\mathbf{w}) = -\sum_{n=1}^N \sigma_n(1 - \sigma_n)\,\mathbf{x}_n\mathbf{x}_n^\top = -\mathbf{X}^\top\mathbf{R}\mathbf{X},$$
where $\mathbf{R} = \operatorname{diag}\bigl(\sigma_1(1-\sigma_1), \dots, \sigma_N(1-\sigma_N)\bigr)$. Because $0 < \sigma_n < 1$ for every finite $\mathbf{w}^\top\mathbf{x}_n$, every diagonal entry satisfies $R_{nn} = \sigma_n(1-\sigma_n) > 0$, so $\mathbf{R}^{1/2}$ is real and positive definite. For **every** nonzero vector $\mathbf{v} \in \mathbb{R}^{D+1}$, the **scalar** quadratic form satisfies:
$$\mathbf{v}^\top\mathbf{H}(\mathbf{w})\mathbf{v} = -\mathbf{v}^\top\mathbf{X}^\top\mathbf{R}^{1/2}\mathbf{R}^{1/2}\mathbf{X}\mathbf{v} = -\bigl\|\mathbf{R}^{1/2}\mathbf{X}\mathbf{v}\bigr\|_2^2 = -\sum_{n=1}^N \sigma_n(1 - \sigma_n)(\mathbf{v}^\top\mathbf{x}_n)^2 \le 0.$$
Therefore $\mathbf{H}(\mathbf{w}) \preceq 0$ everywhere ($\mathcal{L}$ is **globally concave**; no spurious local maxima exist). If $\mathbf{X}$ has full column rank $D + 1$, then $\mathbf{v}^\top\mathbf{H}(\mathbf{w})\mathbf{v} < 0$ for all $\mathbf{v} \neq \mathbf{0}$, so $\mathcal{L}$ is **strictly concave** and any finite stationary point is the **unique** global maximizer.

> **Errata Resolution (`E-P0-09`, Cell 8):** `logistic_regression_ML_fitting.ipynb` Cell 8 misstates negative definiteness as a matrix-element inequality $(\mathbf{v}^\top\mathbf{M}\mathbf{v})_{ij} < 0$ (and typo `"postivie"`). Note that $\mathbf{v}^\top\mathbf{M}\mathbf{v}$ is a **scalar**, not a matrix! It also writes `1 - \nabla\sigma(\cdot)` in the denominator of the first derivative (should be $1 - \sigma(\cdot)$).

**Linear separability pathology (overfitting in MLE):** Concavity guarantees no spurious local maxima, *not* that a finite maximizer exists! If the training data are **linearly separable** (there exists $\mathbf{u}$ with $(2y_n - 1)\mathbf{u}^\top\mathbf{x}_n > 0$ for all $n$), scaling $\mathbf{w} = c\mathbf{u}$ as $c \to +\infty$ drives $\mathcal{L}(c\mathbf{u}) \to 0^-$ monotonically—so **no finite MLE exists**, weights diverge $\|\mathbf{w}\|_2 \to \infty$, and predicted probabilities collapse to hard $\{0, 1\}$ steps. Any misclassified test point receives $p \to 0$, driving test log-likelihood toward $-\infty$! This motivates $L_2$ regularization (MAP with Gaussian prior) and **Bayesian logistic regression** (Laplace approximation, Ch. 12). *(Note: `classification_overfitting.ipynb` links to `classification_regularisation.ipynb`, which is absent upstream — `E-P1-12`.)*

### 3. Multiclass Softmax Regression

For $K \ge 2$ classes, use one-hot labels $\mathbf{y}_n \in \{0,1\}^K$ ($\sum_{k=1}^K y_{n,k} = 1$) and weight matrix $\mathbf{W} = [\mathbf{w}_1, \dots, \mathbf{w}_K] \in \mathbb{R}^{(D+1) \times K}$. With activations $a_{n,k} = \mathbf{w}_k^\top\mathbf{x}_n$, the **softmax** parameterizes a categorical distribution:
$$s_{n,k} = P(y_n = k \mid \mathbf{x}_n, \mathbf{W}) = \frac{\exp(a_{n,k})}{\sum_{k'=1}^K \exp(a_{n,k'})}, \qquad \sum_{k=1}^K s_{n,k} = 1.$$
**Numerical stability (log-sum-exp shift):** Since $\frac{\exp(a_{n,k} - c)}{\sum_{k'}\exp(a_{n,k'} - c)} = s_{n,k}$ for any scalar $c$, always subtract $c_n = \max_{k'} a_{n,k'}$ before calling `np.exp` to prevent overflow!

**Derivative of softmax & cross-entropy log-likelihood:** Using the quotient rule on $s_{n,k}$:
$$\frac{\partial s_{n,k}}{\partial a_{n,j}} = \frac{\delta_{kj} e^{a_{n,k}} \sum_{k'} e^{a_{n,k'}} - e^{a_{n,k}} e^{a_{n,j}}}{\bigl(\sum_{k'} e^{a_{n,k'}}\bigr)^2} = s_{n,k}(\delta_{kj} - s_{n,j}).$$
For $\mathcal{L}(\mathbf{W}) = \sum_{n=1}^N \sum_{k=1}^K y_{n,k} \ln s_{n,k}$, differentiating with respect to $\mathbf{w}_j$:
$$\begin{aligned}
\nabla_{\mathbf{w}_j} \mathcal{L}(\mathbf{W})
&= \sum_{n=1}^N \sum_{k=1}^K y_{n,k} \frac{1}{s_{n,k}} \frac{\partial s_{n,k}}{\partial a_{n,j}} \frac{\partial a_{n,j}}{\partial \mathbf{w}_j}
= \sum_{n=1}^N \sum_{k=1}^K y_{n,k} (\delta_{kj} - s_{n,j})\mathbf{x}_n \\
&= \sum_{n=1}^N \Bigl(\underbrace{\sum_{k=1}^K y_{n,k}\delta_{kj}}_{=\,y_{n,j}} - s_{n,j}\underbrace{\sum_{k=1}^K y_{n,k}}_{=\,1}\Bigr)\mathbf{x}_n
= \sum_{n=1}^N (y_{n,j} - s_{n,j})\mathbf{x}_n.
\end{aligned}$$
In compact matrix form: $\nabla_{\mathbf{W}} \mathcal{L}(\mathbf{W}) = \mathbf{X}^\top(\mathbf{Y} - \mathbf{S}) \in \mathbb{R}^{(D+1) \times K}$. *(Source fix: `classification_multiclass.ipynb` line 165 retains a spurious outer $\sum_{k=1}^K$ after already evaluating the sum over $k$!)*

**Key properties:**
- **Linear decision boundaries:** Classes $j$ and $k$ tie where $s_{n,j} = s_{n,k} \iff (\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x}_n = 0$ — pairwise hyperplanes, even though probability contours are nonlinear.
- **Hard-max limit:** Setting $\mathbf{w}_k = \beta \hat{\mathbf{w}}_k$ and letting $\beta \to +\infty$ yields $s_{n,k} \to \mathbb{I}(k = \arg\max_{k'} \hat{\mathbf{w}}_{k'}^\top\mathbf{x}_n)$ (assuming a unique maximizer) — hence the name *softmax* (a smooth approximation to $\arg\max$).
- **Non-identifiability:** Shifting **all** class weights by the same vector $\mathbf{w}_k \mapsto \mathbf{w}_k + \mathbf{b}$ cancels identically between numerator and denominator. For $K = 2$, softmax reduces to binary logistic regression with effective weight $\mathbf{u} = \mathbf{w}_1 - \mathbf{w}_2$, carrying twice as many parameters as necessary. (Alternative reductions from $K$-class to binary include **One-vs-Rest (OvR)**, **One-vs-One (OvO)** with $\binom{K}{2} = K(K-1)/2$ pairs, and **hierarchical binary trees**.)

### 4. Nonlinear Classification, Probit Link & Asymmetric Loss

- **Basis-function logistic/softmax regression:** Replace $\mathbf{x}_n$ with $\boldsymbol{\phi}(\mathbf{x}_n) \in \mathbb{R}^P$ (e.g. a $7\times 7$ grid of isotropic Gaussian RBFs with $\ell = 0.3$ on interlocking 2D crescents). Optimization remains globally concave in $\mathbf{w}$, using the exact same code! However, short $\ell$ + large $P$ causes severe overfitting (on 1D Iris, $P=100, \ell=0.1$ gives train $\mathcal{L} = -0.44$ nats vs test $\mathcal{L} = -37.61$ nats!), and far from the training data ($5\ell$ away, $\exp(-5^2/2) = 3.726653 \times 10^{-6}$), predictions collapse back to $p = 1/2$ (for zero bias/init).
- **Probit classification (latent Gaussian threshold):** Let $b_n = \mathbf{w}^\top\mathbf{x}_n + \varepsilon_n$ with $\varepsilon_n \sim \mathcal{N}(0, \sigma^2)$ and $y_n = H(b_n) = \mathbb{I}(b_n > 0)$. Then:
  $$P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}, \sigma^2) = P(b_n > 0) = P\!\left(\frac{\varepsilon_n}{\sigma} > -\frac{\mathbf{w}^\top\mathbf{x}_n}{\sigma}\right) = \Phi\!\left(\frac{\mathbf{w}^\top\mathbf{x}_n}{\sigma}\right),$$
  where $\Phi(z) = \int_{-\infty}^z \mathcal{N}(u \mid 0, 1)\,\mathrm{d}u$ is the standard normal CDF. *(Source fix: `probit-solution.png` divides by $\sigma^2$ instead of $\sigma$!)* As $\sigma^2 \to \infty$, $\mathbf{w}^\top\mathbf{x}_n / \sigma \to 0 \implies P(y_n = 1) \to \Phi(0) = 1/2$. Because $\mathbf{w}$ and $\sigma$ only enter via $\mathbf{w}/\sigma$, we fix $\sigma = 1$ WLOG. Matching slopes at $a = 0$ ($\sigma'(0) = 1/4$ vs $\frac{\mathrm{d}}{\mathrm{d}a}\Phi(\kappa a)|_0 = \kappa/\sqrt{2\pi}$) gives the classic approximation $\sigma(a) \approx \Phi(\sqrt{\pi/8}\,a)$ with $\sqrt{\pi/8} \approx 0.626657$.
- **Asymmetric decision-theoretic loss:** Let $L(y, \hat{y})$ be the cost of predicting $\hat{y} \in \{0,1\}$ under true class $y \in \{0,1\}$, and let $\rho = P(y = 1 \mid \mathbf{x})$. Predicting $\hat{y} = 1$ beats $\hat{y} = 0$ iff $\mathbb{E}[L(y, 1)] \le \mathbb{E}[L(y, 0)]$, yielding the optimal probability threshold:
  $$\rho^* = \frac{L(0, 1) - L(0, 0)}{\bigl[L(0, 1) - L(0, 0)\bigr] + \bigl[L(1, 0) - L(1, 1)\bigr]} \qquad \text{(when } L(0,1) > L(0,0),\ L(1,0) > L(1,1)\text{)}.$$
  *(Note: if $L$ represents **costs** where negative numbers are rewards/severe penalties — as in `logistic_regression_ML_fitting.ipynb` Q1 where $L(y=0,\hat{y}=0)=1, L(0,1)=-10, L(1,0)=-1000, L(1,1)=100$ — equate expected utilities directly to get $\rho^*$!)*

### Worked Example 6.4 — Logistic Ascent, Hessian Eigenvalues, Softmax Step & Probit Check

1. **Two steps of binary logistic gradient ascent** on $\{(x, y)\} = \{(-2,0), (-1,0), (1,1), (2,1)\}$ with bias $\mathbf{x}_n = [1, x_n]^\top$, $\mathbf{w}^{(0)} = [0, 0]^\top$, $\eta = 0.5$ (sum log-likelihood gradient):
   - **Iter 0:** $\mathbf{w} = [0, 0]^\top$, $\mathcal{L} = -4\ln 2 = -2.772589$ nats, $\nabla\mathcal{L} = [0, 3.0]^\top$, $\mathbf{H} = \operatorname{diag}(-1.0, -2.5)$ (eigenvalues $-1.0, -2.5 < 0$, strictly concave!).
   - **Iter 1:** $\mathbf{w} = [0, 1.5]^\top$, $\mathcal{L} = -0.500001$ nats, $\nabla\mathcal{L} = [0, 0.554555]^\top$, $\mathbf{H} = \operatorname{diag}(-0.388646, -0.659706)$.
   - **Iter 2:** $\mathbf{w} = [0, 1.777277]^\top$, $\mathcal{L} = -0.368851$ nats, $\nabla\mathcal{L} = [0, 0.400476]^\top$, $\mathbf{H} = \operatorname{diag}(-0.301491, -0.463649)$.
2. **One 3-class softmax gradient step** on $\mathbf{x}_1 = [1, 1]^\top, \mathbf{y}_1 = [1,0,0]^\top$ and $\mathbf{x}_2 = [1, -1]^\top, \mathbf{y}_2 = [0,1,0]^\top$ at $\mathbf{W}^{(0)} = \mathbf{0}_{2\times 3}$:
   - Uniform probabilities $s_{n,k} = 1/3$, $\mathcal{L} = -2\ln 3 = -2.197225$ nats.
   - Gradient matrix $\mathbf{X}^\top(\mathbf{Y} - \mathbf{S}) = \begin{bmatrix} 0.333333 & 0.333333 & -0.666667 \\ 1.000000 & -1.000000 & 0.000000 \end{bmatrix}$.
   - Translation invariance check: shifting logits $[0.5, -0.2, 0.9]$ by $b_0 - b_1 = 2.2$ changes softmax outputs by at most $1.11 \times 10^{-16}$.
3. **Logistic vs scaled probit $\Phi(\sqrt{\pi/8}\,a)$:**
   At $a = 0.5$: $\sigma = 0.622459$ vs $\Phi = 0.622984$; at $a = 1.0$: $0.731059$ vs $0.734558$; at $a = 2.0$: $0.880797$ vs $0.894954$; at $a = 4.0$: $0.982014$ vs $0.993906$ (max error $< 0.015$ near $a = \pm 2$).
4. **Airport-security asymmetric threshold (`mphil` Q1):**
   Expected utility of predicting $\hat{y} = 1$: $-10(1-\rho) + 100\rho = 110\rho - 10$; of predicting $\hat{y} = 0$: $1(1-\rho) - 1000\rho = 1 - 1001\rho$. Equating gives $1111\rho = 11 \implies \rho^* = 11/1111 = \mathbf{1/101 \approx 0.009901}$ (flag luggage whenever $P(\text{illegal} \mid \mathbf{x}) > 0.99\%$).

---
## Companion Lab (`L06`) — *Interactive Regression, Classification & Basis Sweep*

> **Sources:** `mphil-intro-module/regression/*`, `mphil-intro-module/classification/*`, `helper_functions.py`.  
> **Stack:** Python 3.12 (`numpy`, `scipy.stats`, `pandas`, `matplotlib`; optional `scikit-learn` parity check).  
> **Runtime Status:** Third-party library execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**; all Python blocks are syntax-verified via `ast.parse` and `py_compile`.  
> **Errata Fixed in `L06`:** **`E-P0-09`** (removed global `y_train`/`y_test` leaks inside `kNN` and `softmax_test_accuracy`; added numerically stable `sigmoid` and max-shifted `softmax`; fixed gradient scaling consistency; eliminated `is not` integer comparison `D % 3 != 1`).

### Environment & Data Setup
Set `MPHIL_DATA_DIR` to a local clone of `mphil-intro-module` (or use the built-in synthetic fallback generators matching `reg_lin_datagen.py`, `reg_nonlin_datagen.py`, `class_1d_datagen.py`, and `class_crescent_datagen.py`). Keep **all arrays batch-first**: inputs `X` of shape `(N, D)`, design matrices `Phi` of shape `(N, P)`, regression/binary targets `y` of shape `(N,)`, one-hot targets `Y` of shape `(N, K)`, and weights `w` of shape `(P,)` (or `(P, K)` for softmax).

### Milestone 1 — Normal Equations & Ridge via `np.linalg.solve` `(N, P)`
1. Implement `build_poly_basis(x, degree)` mapping 1D `x` `(N,)` → `Phi` `(N, degree + 1)` with column `j` equal to `x**j`.
2. Fit OLS via `np.linalg.solve(Phi.T @ Phi, Phi.T @ y)` when well-conditioned (`degree <= 5`) and compare against QR/SVD `np.linalg.lstsq(Phi, y, rcond=None)` at `degree = 9`.
3. Add Ridge regularization `lam * np.eye(P)` (with optional `penalize_bias=False` masking entry `[0, 0]`) and sweep `lam` in `[0, 1e-6, 1e-5, 1e-4, 1e-2, 1.0]`.
- **Hint:** Never call `np.linalg.inv(Phi.T @ Phi) @ Phi.T @ y` when you only need `w`. On `reg_nonlin` (`N=10` train, `M=40` val), expect `D=9, lam=0` val RMS `> 300`, collapsing to `~0.149` at `lam=1e-4`.

### Milestone 2 — Polynomial / RBF / Fourier-Sine Basis Sweep on Train & Val
1. Implement `build_rbf_basis(X, centers, lengthscale, add_bias=True)` accepting `X` `(N, D)` and `centers` `(C, D)` → `Phi` `(N, C + int(add_bias))` using vectorized squared distances `||x - mu||_2^2`.
2. Implement `build_fourier_basis(x, num_freqs, period=1.0, add_bias=True)` returning paired `[1, sin(2*pi*k*x/L), cos(2*pi*k*x/L)]` columns `(N, 2*num_freqs + int(add_bias))`.
3. Sweep RBF lengthscale `ell` across 20 log-spaced values in `[0.05, 1.0]` with `C = 10` uniform centers on `reg_nonlin` (`N=10` train, `M=40` val) and plot train vs validation RMS on a log axis.
- **Expected output:** Polynomial extrapolates explosively for `x > 1.2`; RBF reverts toward the bias/zero outside `[-0.2, 1.2]`; validation curve exhibits a classic U-shape across `ell`.

### Milestone 3 — Leak-Free $L_p$ `kNN` & 15-Fold CV on Iris `(150, 4)`
1. Implement `knn_predict(X_train, y_train, X_test, k, p=2.0, rng=None)` — **strictly referencing parameter `y_train`** (never a module global!). Use `rng = np.random.default_rng(0)` for deterministic random tie-breaking.
2. Run **15-fold CV** over `k = 1..49` on the training split `(112, 4)` of Iris `(150, 4)` (`no_train = (150 * 3) // 4 = 112`, `no_test = 38`), using `np.array_split` so all `k` share identical fold boundaries.
3. Evaluate the CV-selected `k*` **once** on the held-out `(38, 4)` test split.
- **Hint:** Compute pairwise $L_p$ distances using broadcasting `(M, 1, D) - (1, N, D)` (or chunked loop for large `M`) to avoid allocating `(M, N, D)` blindly when plotting dense grids.

### Milestone 4 — Binary Logistic, 3-Class Softmax & $7\times 7$ RBF Crescent Classifier
1. Implement numerically stable `sigmoid(a)` (branching on `a >= 0` to avoid `exp` overflow) and max-shifted `softmax(A)` for logits `A` `(N, K)`.
2. Implement `logistic_gradient_ascent(X, y, w_init, steps, lr, normalize_by_n=True)` and `softmax_gradient_ascent(X, Y_onehot, W_init, steps, lr, normalize_by_n=True)` — returning `(w_hist, log_lik_hist)` where `log_lik_hist` matches the **exact objective being differentiated** (mean log-likelihood if `normalize_by_n=True`, sum otherwise).
3. Fix `softmax_test_accuracy(X_test, Y_test, W)` to use its parameter **`Y_test`** (never global `y_test`).
4. Train: (a) binary logistic on Iris classes `0 vs 1`, `0 vs 2` (separable), and `1 vs 2` (overlapping); (b) 3-class softmax on 4D Iris `(112, 4)` → expect ~`94.7%` test accuracy on the original `mphil` split; (c) $7\times 7$ isotropic RBF (`ell = 0.3`, `P = 50` incl. bias) logistic classifier on interlocking crescents `(150, 2)` train / `(50, 2)` test.

### Standalone Verification Script (`verify_lab_06.py`)
```python
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np


def verify_l06(
    ridge_fit,
    knn_predict,
    sigmoid,
    softmax,
    softmax_test_accuracy,
    logistic_grad_ascent,
    softmax_grad_ascent,
):
    rng = np.random.default_rng(0)

    # 1. Closed-form Ridge vs normal equations (small well-conditioned system)
    Phi = rng.normal(size=(20, 4))
    y = Phi @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.05 * rng.normal(size=20)
    w_r = ridge_fit(Phi, y, lam=0.25, penalize_bias=True)
    w_ref = np.linalg.solve(Phi.T @ Phi + 0.25 * np.eye(4), Phi.T @ y)
    np.testing.assert_allclose(w_r, w_ref, atol=1e-10, rtol=1e-10)

    # 2. Leak-free kNN check (must NOT rely on global y_train / y_test)
    Xtr = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    ytr = np.array([0, 0, 1, 1])
    Xte = np.array([[0.05, 0.0], [5.05, 5.0]])
    preds = knn_predict(Xtr, ytr, Xte, k=3, p=2.0, rng=np.random.default_rng(1))
    assert np.array_equal(preds, np.array([0, 1])), f"Unexpected kNN preds: {preds}"

    # 3. Optional scikit-learn parity check (matches iris_test_knn.txt intent)
    try:
        from sklearn.neighbors import KNeighborsClassifier
        clf = KNeighborsClassifier(n_neighbors=3).fit(Xtr, ytr)
        np.testing.assert_array_equal(preds, clf.predict(Xte))
    except ImportError:
        pass

    # 4. Numerical stability of sigmoid / softmax on extreme logits
    assert np.isfinite(sigmoid(np.array([-1000.0, 0.0, 1000.0]))).all()
    A = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]])
    S = softmax(A)
    assert np.isfinite(S).all()
    np.testing.assert_allclose(S.sum(axis=1), np.ones(2), atol=1e-12)
    np.testing.assert_allclose(S[0], S[1], atol=1e-12)

    # 5. Monotonic log-likelihood ascent for binary logistic & softmax
    Xb = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    yb = np.array([0.0, 0.0, 1.0, 1.0])
    _, ll_b = logistic_grad_ascent(Xb, yb, np.zeros(2), steps=25, lr=0.5, normalize_by_n=False)
    assert np.all(np.diff(ll_b) >= -1e-12), "Logistic log-likelihood decreased!"

    Xsm = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    Ysm = np.eye(3)
    W_hist, ll_s = softmax_grad_ascent(Xsm, Ysm, np.zeros((3, 3)), steps=25, lr=0.5, normalize_by_n=True)
    assert np.all(np.diff(ll_s) >= -1e-12), "Softmax log-likelihood decreased!"
    acc = softmax_test_accuracy(Xsm, Ysm, W_hist[-1])
    assert np.isclose(acc, 1.0), f"Expected 1.0 accuracy on separable 3-class toy, got {acc}"
    print("verify_l06: ALL CHECKS PASSED")
```

<details>
<summary>Collapsed Reference Solutions — Lab <code>L06</code> (<code>[RUNTIME UNVERIFIED — offline VM]</code>)</summary>

```python
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np


def build_poly_basis(x: np.ndarray, degree: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.column_stack([x ** d for d in range(degree + 1)])  # (N, degree+1)


def build_rbf_basis(
    X: np.ndarray, centers: np.ndarray, lengthscale: float, add_bias: bool = True
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]        # (N, 1)
    if centers.ndim == 1:
        centers = centers[:, None]  # (C, 1)
    sq_dist = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=-1)  # (N, C)
    Phi = np.exp(-sq_dist / (2.0 * lengthscale ** 2))
    if add_bias:
        Phi = np.column_stack([np.ones(Phi.shape[0]), Phi])  # (N, C+1)
    return Phi


def build_fourier_basis(
    x: np.ndarray, num_freqs: int, period: float = 1.0, add_bias: bool = True
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    cols = [np.ones_like(x)] if add_bias else []
    for k in range(1, num_freqs + 1):
        omega = 2.0 * np.pi * k / period
        cols.append(np.sin(omega * x))
        cols.append(np.cos(omega * x))
    return np.column_stack(cols)


def ridge_fit(
    Phi: np.ndarray, y: np.ndarray, lam: float = 0.0, penalize_bias: bool = False
) -> np.ndarray:
    Phi = np.asarray(Phi, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if lam == 0.0:
        w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
        return w
    P = Phi.shape[1]
    reg = lam * np.eye(P, dtype=np.float64)
    if not penalize_bias:
        reg[0, 0] = 0.0
    return np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)


def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int,
    p: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=np.float64)
    dists = np.sum(np.abs(X_test[:, None, :] - X_train[None, :, :]) ** p, axis=-1)  # (M, N)
    idx = np.argsort(dists, axis=-1)[:, :k]  # (M, k)
    nbr_labels = y_train[idx]
    preds = []
    for row in nbr_labels:
        uniques, counts = np.unique(row, return_counts=True)
        tied = uniques[counts == counts.max()]
        preds.append(tied[0] if len(tied) == 1 else rng.choice(tied))
    return np.asarray(preds)


def sigmoid(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    pos = a >= 0
    out = np.empty_like(a)
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    ea = np.exp(a[~pos])
    out[~pos] = ea / (1.0 + ea)
    return out


def softmax(logits: np.ndarray) -> np.ndarray:
    A = np.asarray(logits, dtype=np.float64)
    shifted = A - np.max(A, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _log_sigmoid(a: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -a)


def logistic_gradient_ascent(
    X: np.ndarray,
    y: np.ndarray,
    w_init: np.ndarray,
    steps: int,
    lr: float,
    normalize_by_n: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    Xb = np.column_stack([np.ones(X.shape[0]), X])  # (N, D+1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    w = np.asarray(w_init, dtype=np.float64).copy()
    scale = float(Xb.shape[0]) if normalize_by_n else 1.0
    w_hist, ll_hist = [], []
    for _ in range(steps):
        a = Xb @ w
        ll = float(np.sum(y * _log_sigmoid(a) + (1.0 - y) * _log_sigmoid(-a)) / scale)
        ll_hist.append(ll)
        w_hist.append(w.copy())
        grad = (Xb.T @ (y - sigmoid(a))) / scale
        w += lr * grad
    return np.asarray(w_hist), np.asarray(ll_hist)


def softmax_gradient_ascent(
    X: np.ndarray,
    Y_onehot: np.ndarray,
    W_init: np.ndarray,
    steps: int,
    lr: float,
    normalize_by_n: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    Xb = np.column_stack([np.ones(X.shape[0]), X])  # (N, D+1)
    Y = np.asarray(Y_onehot, dtype=np.float64)       # (N, K)
    W = np.asarray(W_init, dtype=np.float64).copy()  # (D+1, K)
    scale = float(Xb.shape[0]) if normalize_by_n else 1.0
    w_hist, ll_hist = [], []
    for _ in range(steps):
        A = Xb @ W
        shifted = A - np.max(A, axis=1, keepdims=True)
        log_S = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        ll = float(np.sum(Y * log_S) / scale)
        ll_hist.append(ll)
        w_hist.append(W.copy())
        S = np.exp(log_S)
        grad = (Xb.T @ (Y - S)) / scale
        W += lr * grad
    return np.asarray(w_hist), np.asarray(ll_hist)


def softmax_test_accuracy(X_test: np.ndarray, Y_test: np.ndarray, W: np.ndarray) -> float:
    Xb = np.column_stack([np.ones(X_test.shape[0]), X_test])
    S = softmax(Xb @ W)
    return float(np.mean(np.argmax(S, axis=1) == np.argmax(Y_test, axis=1)))
```

</details>

---

## Companion Lab (`L07`) — *Supervised Scaling, $k$-NN & Winnow Sample Complexity*

> **Sources:** `ucl-machine-learning-msc/comp0078-supervised-learning/coursework-1/{1.1-linear-regression,1.2-filtered-boston-housing-and-kernels,2.1-k-nearest-neighbors}.ipynb`, `UCL-MSc-Data-Science-and-Machine-Learning/COMP0078 Supervised Learning/Coursework 2/Part 3 - Sparse Learning.ipynb`.  
> **Stack:** Python 3.12 (`numpy`, `pandas`, `scipy.optimize`, `matplotlib`).  
> **Runtime Status:** Third-party library execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**; all Python blocks are syntax-verified via `ast.parse` and `py_compile`.  
> **Errata Fixed in `L07`:** **`E-P0-24`** (replaced `np.linalg.pinv(X.T @ X)` with QR/SVD `np.linalg.lstsq(Phi, y, rcond=None)`; fixed `(N, 1)` vs `(N,)` broadcasting bug in `naive_regression`; paired splits across naive/single/all Boston baselines; fixed `y == 1` legend typo `'label 0 (Blue)'` → `'label 1 (Blue)'`; removed unused `prob_heads` parameter) & **`E-P0-31`** (fixed `exponential_F(x, a0, a1)` to actually use `a1` via `a0 * np.exp(a1 * x)`, eliminating the singular Jacobian warning in `curve_fit`; added `seed is not None` check and safe index mapping inside `compute_sample_complexity`).

### Milestone 1 — Monomial vs Fourier-Sine OLS Scaling (`k = 1..18`, 100 Runs)
1. Replicate `g_sigma(x) = sin^2(2*pi*x) + eps`, `eps ~ N(0, 0.07^2)` with `N = 30` train and `M = 1000` test points uniformly on `[0, 1]`.
2. Build `monomial_basis(x, k)` returning `[x^0, ..., x^(k-1)]` `(N, k)` and `sine_basis(x, k)` returning `[sin(1*pi*x), ..., sin(k*pi*x)]` `(N, k)`.
3. Fit weights using **`np.linalg.lstsq(Phi, y, rcond=None)`** (NOT `pinv(Phi.T @ Phi) @ Phi.T @ y`) over `k = 1..18`, averaging train/test MSE over `100` runs with seeded `np.random.default_rng(seed)`. Plot `ln(avg MSE)` vs `k`.
- **Expected output:** Sine basis stays well-conditioned and approaches the irreducible noise floor `0.07^2 = 0.0049`; monomial basis diverges severely once `k >= 10`.

### Milestone 2 — Boston Housing 20 Paired-Split Linear Baseline
1. Load `Boston-filtered.csv` (`(506, 13)`, stripping column whitespace `' ZN '`, `'INDUS '`). Target is `'MEDV'`.
2. Pre-generate **20 paired** 2/3–1/3 splits (`338` train, `168` test) so naive, single-attribute (`12` models), and all-attribute (`12 + intercept`) regressions are evaluated on the **exact same** splits.
3. Ensure `y_pred` is **1D `(N,)`** via `.reshape(-1)` or `X @ w` before computing MSE!
- **Expected output:** Naive test MSE `~85–87`, best single feature `LSTAT` `~38–39`, all 12 features `~26` (mean across 20 splits).

### Milestone 3 — 3-NN Concept, $k^*(m)$ Scaling & Bayes Risk $= 0.10$
1. Sample a static 3-NN concept `h_{S,3}` from `100` uniform centers in `[0, 1]^2` with uniform `{0, 1}` labels. Fix the scatter plot legend so `y == 0` is `'label 0 (Green)'` and `y == 1` is `'label 1 (Blue)'`.
2. Corrupt labels with probability `0.20` using uniform coin flips (`Bern(0.5)`), giving exact Bayes risk `R* = 0.10`.
3. **Protocol A:** Fix `N = 4000`, `M = 1000`; sweep `k = 1..49` over `100` runs (expect `k=1` error `~0.20`, dipping toward `~0.14` and flattening as `k` rises).
4. **Protocol B:** Sweep `m` in `[100, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]`, recording the empirical optimal `k*(m)` (expect sublinear growth consistent with Stone's theorem `k(m) -> inf, k(m)/m -> 0`).

### Milestone 4 — Sparse Concept $m(n)$ Curves, Hoeffding Bound & Fixed `curve_fit`
1. Implement `compute_hoeffding_threshold(eps=0.10, delta=0.05, m_test=2000)` → `0.0726333585`.
2. Implement `least_square`, `perceptron`, `winnow`, and `one_nearest_neighbour` for sparse target `y = x_1` (`x in {-1,+1}^D` for LS/Perceptron/1-NN; `x in {0,1}^D` for Winnow).
3. Compute `m(D)` for `D = 1..100` (LS, Perceptron, Winnow) and `D = 1..16` (1-NN). Store results via `enumerate(n_list)` rather than `C_list[n - 1]`.
4. Fit scaling curves using `scipy.optimize.curve_fit` with the **fixed** `exponential_F(x, a0, a1) = a0 * np.exp(a1 * x)` (providing sensible `p0=(1.0, 0.4)`!).
- **Expected output:** Winnow stays near `~15–23` samples at `D = 100` ($\Theta(\ln D)$); LS reaches `~67` and Perceptron `~130–140` ($\Theta(D)$); 1-NN explodes past `4000` by `D = 16` ($\Theta(c^D)$) with a finite covariance matrix from `curve_fit`.

### Standalone Verification Script (`verify_lab_07.py`)
```python
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np
from scipy.optimize import curve_fit


def verify_l07(
    ols_qr,
    safe_mse,
    hoeffding_threshold,
    winnow_predict,
    exponential_F,
):
    # 1. Shape-strict MSE rejects silent (N,) - (N,1) outer broadcasting
    y = np.array([1.0, 2.0, 3.0])
    yh_bad = np.array([[1.0], [2.0], [3.0]])
    try:
        safe_mse(y, yh_bad)
        raise AssertionError("safe_mse should have rejected (N,1) vs (N,)!")
    except ValueError:
        pass

    # 2. QR/SVD OLS recovers exact cubic on [(1,3),(2,2),(3,0),(4,5)]
    x = np.array([1.0, 2.0, 3.0, 4.0])
    yt = np.array([3.0, 2.0, 0.0, 5.0])
    Phi = np.column_stack([x ** d for d in range(4)])
    w = ols_qr(Phi, yt)
    np.testing.assert_allclose(w, [-5.0, 91.0 / 6.0, -8.5, 4.0 / 3.0], atol=1e-9)

    # 3. Exact Hoeffding threshold
    thr = hoeffding_threshold(target_error=0.10, delta=0.05, m_test=2000)
    np.testing.assert_allclose(thr, 0.07263335847444014, atol=1e-12)

    # 4. Winnow learns y = x_1 in D = 20 with small sample budget
    rng = np.random.default_rng(7)
    Xtr = rng.integers(0, 2, size=(60, 20))
    Xte = rng.integers(0, 2, size=(500, 20))
    yhat = winnow_predict(Xtr, Xtr[:, 0], Xte, epochs=5)
    err = np.mean(yhat != Xte[:, 0])
    assert err < 0.05, f"Expected Winnow error < 0.05, got {err}"

    # 5. Fixed exponential_F yields finite covariance in curve_fit
    xd = np.arange(1.0, 17.0)
    yd = 2.0 * np.exp(0.45 * xd)
    coef, cov = curve_fit(exponential_F, xd, yd, p0=(1.0, 0.4))
    assert np.all(np.isfinite(cov)), "curve_fit covariance contains inf/nan!"
    np.testing.assert_allclose(coef, [2.0, 0.45], atol=1e-6)
    print("verify_l07: ALL CHECKS PASSED")
```

<details>
<summary>Collapsed Reference Solutions — Lab <code>L07</code> (<code>[RUNTIME UNVERIFIED — offline VM]</code>)</summary>

```python
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np


def ols_qr(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    Phi = np.asarray(Phi, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    return w


def safe_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
        raise ValueError(f"Expected matching 1D arrays, got {yt.shape} and {yp.shape}")
    return float(np.mean((yt - yp) ** 2))


def monomial_basis(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.column_stack([x ** d for d in range(k)])  # (N, k)


def sine_basis(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.column_stack([np.sin(j * np.pi * x) for j in range(1, k + 1)])  # (N, k)


def hoeffding_threshold(target_error: float = 0.10, delta: float = 0.05, m_test: int = 2000) -> float:
    return float(target_error - np.sqrt(np.log(1.0 / delta) / (2.0 * m_test)))


def least_square_sparse(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    w = ols_qr(X_train, y_train)
    scores = X_test @ w
    return np.where(scores >= 0.0, 1, -1)


def perceptron_predict(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, epochs: int = 5
) -> np.ndarray:
    m, n = X_train.shape
    w = np.zeros(n, dtype=np.float64)
    for _ in range(epochs):
        for i in range(m):
            xi, yi = X_train[i], y_train[i]
            y_hat = 1 if float(w @ xi) >= 0.0 else -1
            if y_hat != yi:
                w += yi * xi
    return np.where(X_test @ w >= 0.0, 1, -1)


def winnow_predict(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, epochs: int = 5
) -> np.ndarray:
    m, n = X_train.shape
    w = np.ones(n, dtype=np.float64)
    for _ in range(epochs):
        for i in range(m):
            xi, yi = X_train[i], int(y_train[i])
            y_hat = 1 if float(w @ xi) >= n else 0
            if y_hat != yi:
                w *= 2.0 ** ((yi - y_hat) * xi)
    return np.where(X_test @ w >= n, 1, 0)


def one_nn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    sq_tr = np.sum(X_train ** 2, axis=1, keepdims=True)         # (N, 1)
    sq_te = np.sum(X_test ** 2, axis=1, keepdims=True).T        # (1, M)
    d2 = np.maximum(sq_tr + sq_te - 2.0 * (X_train @ X_test.T), 0.0)
    return y_train[np.argmin(d2, axis=0)]


def exponential_F(x: np.ndarray, a0: float, a1: float) -> np.ndarray:
    return a0 * np.exp(a1 * x)


def compute_sample_complexity(
    error_bound: float,
    runs: int,
    n_list,
    algorithm,
    is_winnow: bool = False,
    n_train: int = 10000,
    n_test: int = 2000,
    seed: int | None = 0,
) -> list[int]:
    rng = np.random.default_rng(seed)
    c_list = [0] * len(n_list)
    for idx, n in enumerate(n_list):
        for m in range(1, n_train + 1):
            errs = []
            for _ in range(runs):
                if is_winnow:
                    Xtr = rng.integers(0, 2, size=(m, n))
                    Xte = rng.integers(0, 2, size=(n_test, n))
                else:
                    Xtr = rng.choice([-1, 1], size=(m, n))
                    Xte = rng.choice([-1, 1], size=(n_test, n))
                y_pred = algorithm(Xtr, Xtr[:, 0], Xte)
                errs.append(float(np.mean(y_pred != Xte[:, 0])))
            if float(np.mean(errs)) <= error_bound:
                c_list[idx] = m
                break
    return c_list
```

</details>

---

## `06.Q` Worked Exercises & "Watch Out!" Technical Pitfall Box

> **Watch Out! — Classic Technical & Coding Pitfalls in `M06`**
> 1. **Normal equations square the condition number:** `np.linalg.pinv(X.T @ X)` turns $\kappa_2(\boldsymbol{\Phi}) = 10^6$ into $10^{12}$ (`E-P0-24`). Always default to `np.linalg.lstsq(Phi, y, rcond=None)` (QR/SVD) for unregularized OLS.
> 2. **Ridge sign flip inside $\arg\min$:** Writing $\arg\min_{\mathbf{w}} \{\|\mathbf{y}-\boldsymbol{\Phi}\mathbf{w}\|_2^2 - \lambda\|\mathbf{w}\|_2^2\}$ rewards exploding weights (`E-P0-13`). Always **add** $+\lambda\|\mathbf{w}\|_2^2$.
> 3. **Silent `(N,) - (N, 1)` broadcasting:** Computing `y_true - y_pred` when `y_true` is `(N,)` and `y_pred` is `(N, 1)` yields an `(N, N)` matrix (`E-P0-24`). For a constant predictor the mean happens to match, masking a fatal bug! Enforce matching 1D shapes.
> 4. **Global variable leaks in CV / test functions:** Never reference module-level `y_train` or `y_test` inside `kNN` or `softmax_test_accuracy` (`E-P0-09`).
> 5. **Linearly separable logistic MLE diverges:** Strict concavity ($\mathbf{H} \prec 0$) guarantees uniqueness *if* a finite maximizer exists—not existence itself! On separable data, $\|\mathbf{w}\|_2 \to \infty$ and test log-likelihood plunges to $-\infty$.
> 6. **Softmax shift non-identifiability & overflow:** Always subtract row-wise `max(logits)` before `np.exp`; never interpret raw class weights $\mathbf{w}_k$ individually since $\mathbf{w}_k + \mathbf{b}$ gives identical probabilities.
> 7. **20% random relabeling $\neq$ 20% Bayes risk:** Replacing a label with a fair coin flip `20%` of the time flips the true label only $0.20 \times 0.50 = \mathbf{10\%}$ of the time ($R^* = 0.10$).
> 8. **Unused curve-fit parameters:** Defining `exponential_F(x, a0, a1): return a0 * np.exp(x)` creates a zero column in the Jacobian, causing singular covariance warnings (`E-P0-31`).

### Regression Exercises (`mphil-intro-module/regression/` — all 11 problems)

#### Q1 *(Probabilistic Models for Regression — `regression_linear` Q1)*
Propose suitable probabilistic regression models $p(y_n \mid x_n)$ for:
- **(a) Dataset A:** Linear trend through $(0,0)$ with slope $\approx 5$ and Gaussian noise whose spread grows linearly with $|x|$.
- **(b) Dataset B:** Oscillatory trend with mean $\approx 2$, amplitude $\approx 1$, period $\approx 25$, and occasional extreme outliers.

**Worked Answer:**
- **(a)** **Heteroscedastic linear Gaussian model:** $y_n = 5x_n + \sigma(x_n)\varepsilon_n$, $\varepsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ with $\sigma(x_n) = |x_n|$ (i.e. $p(y_n \mid x_n) = \mathcal{N}(y_n \mid 5x_n, x_n^2)$). Ordinary homoscedastic OLS would overweight noisy large-$|x|$ points.
- **(b)** **Heavy-tailed sinusoidal model:** $y_n = 2 + \sin\!\left(\frac{2\pi}{25}x_n\right) + \varepsilon_n$ with $\varepsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathrm{Student}\text{-}t_\nu(0, s^2)$ (e.g. small $\nu \approx 2.1$–$3$ so the tails accommodate outliers while finite variance still exists for $\nu > 2$).

#### Q2 *(Simple Scalar MLE — `regression_linear` Q2)*
Given $\mathcal{D} = \{(x_n, y_n)\}_{n=1}^N$ generated by $y_n = a x_n + \varepsilon_n$, $\varepsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, derive $\mathcal{L}(a)$ and $\hat{a}_{\mathrm{MLE}}$.

**Worked Answer:**
$$\mathcal{L}(a) = \sum_{n=1}^N \ln \mathcal{N}(y_n \mid a x_n, 1) = -\frac{N}{2}\ln(2\pi) - \frac{1}{2}\sum_{n=1}^N (y_n - a x_n)^2.$$
Setting $\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}a} = \sum_{n=1}^N x_n(y_n - a x_n) = 0$ gives $\hat{a}_{\mathrm{MLE}} = \frac{\sum_{n=1}^N x_n y_n}{\sum_{n=1}^N x_n^2}$ (assuming $\sum_n x_n^2 > 0$; $\frac{\mathrm{d}^2\mathcal{L}}{\mathrm{d}a^2} = -\sum_n x_n^2 < 0$ confirms a unique global maximum).

#### Q3 *(Multi-Output Correlated-Noise MLE — `regression_linear` Q3)*
Now observe both $y_n = a x_n + \varepsilon_n$ and $z_n = x_n + \varepsilon'_n$, where $\begin{bmatrix}\varepsilon_n \\ \varepsilon'_n\end{bmatrix} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ with $\boldsymbol{\Sigma}^{-1} = \begin{bmatrix}1 & 0.5 \\ 0.5 & 1\end{bmatrix}$.
(a) Write $\mathcal{L}(a)$. (b) Derive $\hat{a}_{\mathrm{MLE}}$. (c) Do $\{z_n\}$ help estimate $a$?

**Worked Answer:**
- **(a)** Note $\det(\boldsymbol{\Sigma}^{-1}) = 1 - 0.25 = 0.75$, so $\det(\boldsymbol{\Sigma}) = 4/3$ and $\boldsymbol{\Sigma} = \begin{bmatrix}4/3 & -2/3 \\ -2/3 & 4/3\end{bmatrix}$. Expanding the quadratic form:
  $$\begin{aligned}
  \mathcal{L}(a) &= -\frac{N}{2}\ln\det(2\pi\boldsymbol{\Sigma}) - \frac{1}{2}\sum_{n=1}^N \begin{bmatrix}y_n - a x_n \\ z_n - x_n\end{bmatrix}^\top \begin{bmatrix}1 & 0.5 \\ 0.5 & 1\end{bmatrix} \begin{bmatrix}y_n - a x_n \\ z_n - x_n\end{bmatrix} \\
  &= -\frac{N}{2}\ln\det(2\pi\boldsymbol{\Sigma}) - \frac{1}{2}\sum_{n=1}^N (y_n - a x_n)^2 - \frac{1}{2}\sum_{n=1}^N (y_n - a x_n)(z_n - x_n) - \frac{1}{2}\sum_{n=1}^N (z_n - x_n)^2.
  \end{aligned}$$
- **(b)** Differentiating with respect to $a$ and setting to zero:
  $$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}a} = \sum_{n=1}^N x_n(y_n - a x_n) + \frac{1}{2}\sum_{n=1}^N x_n(z_n - x_n) = 0 \implies \hat{a}_{\mathrm{MLE}} = \frac{\sum_{n=1}^N x_n y_n + \frac{1}{2}\sum_{n=1}^N x_n(z_n - x_n)}{\sum_{n=1}^N x_n^2}.$$
  *(Numerical check: for $x = [1, 2], y = [2.1, 3.8], z = [1.2, 1.7]$, ignoring $z$ gives $\hat{a} = 1.940000$, while using $z$ updates it to $\hat{a} = 1.900000$.)*
- **(c)** **Yes.** Although $z_n = x_n + \varepsilon'_n$ does not depend directly on $a$, its noise $\varepsilon'_n = z_n - x_n$ is correlated with $\varepsilon_n$. Observing $z_n$ exposes $\varepsilon'_n$, reducing the conditional variance of $\varepsilon_n$ from $\Sigma_{11} = 4/3$ down to $(\boldsymbol{\Sigma}^{-1})_{11}^{-1} = 1$ — a **25% noise-variance reduction** that lowers the variance of $\hat{a}_{\mathrm{MLE}}$!

#### Q4 *(Far-Field Extrapolation — `regression_non_linear` Q1)*
How do polynomial and Gaussian RBF models behave far outside the training domain?

**Worked Answer:** Polynomial predictions explode according to the leading term $w_{P-1} x^{P-1} \to \pm\infty$. Gaussian RBF predictions decay exponentially to the constant intercept $w_0$ (or $0$ if no intercept is included) over a scale of a few lengthscales $\ell$. Neither extrapolates reliably for structured distant trends unless the basis matches the underlying physics/periodicity.

#### Q5 *(Curse of Dimensionality — `regression_non_linear` Q2)*
Inputs lie in $[-L/2, L/2]^D$, and the target varies on lengthscale $\ell$. Estimate how many isotropic Gaussian RBFs are needed to tile the domain.

**Worked Answer:** Covering each axis requires $\sim L/\ell$ centers, so tiling the full $D$-dimensional volume requires $\mathcal{O}\bigl((L/\ell)^D\bigr)$ basis functions—exponential in $D$ (**curse of dimensionality**).

#### Q6 *(Adaptive RBF Centers & Widths — `regression_non_linear` Q3)*
Give data-dependent strategies to select RBF centers $\boldsymbol{\mu}_j$ and widths $\ell$ without grid tiling.

**Worked Answer:** Place centers $\boldsymbol{\mu}_j$ on a random subset of training inputs or cluster centroids from $K$-means (Ch. 08). Choose $\ell$ via the **median heuristic** (median pairwise distance among inputs or between centers and data points), or transition to kernel/GP methods (Ch. 07, Ch. 11) with effectively infinite basis expansions.

#### Q7 *(Sinusoidal Basis & Fourier Link — `regression_non_linear` Q4)*
When fitting $\phi_j(x) = \sin(\omega_j x + \psi_j)$, why pair $\psi = 0$ ($\sin$) and $\psi = \pi/2$ ($\cos$) at each frequency $\omega_k$?

**Worked Answer:** By the angle-addition identity, $a_k\cos(\omega_k x) + b_k\sin(\omega_k x) = A_k\sin(\omega_k x + \psi_k)$ with $A_k = \sqrt{a_k^2 + b_k^2}$ and $\psi_k = \operatorname{atan2}(a_k, b_k)$. Thus pairing $\sin$ and $\cos$ makes **arbitrary phase shifts linear in the parameters**, forming a truncated real Fourier series.

#### Q8 *(RBF Lengthscale Complexity Sweep — `regression_overfitting` Q1)*
With $P = 10$ fixed Gaussian RBFs, how does varying the width $\ell$ affect training and validation error?

**Worked Answer:** $\ell$ controls function smoothness (effective capacity). Very small $\ell$ creates sharp isolated bumps that overfit individual training points (low train error, high validation error, poor coverage in gaps). Very large $\ell$ makes all basis functions nearly flat/collinear, underfitting rapid variations (high train and validation error). An intermediate $\ell$ minimizes validation RMS.

#### Q9 *(Validation-Set Meta-Overfitting — `regression_overfitting` Q2)*
An experimenter selects basis family, degree $P$, and prior variance $\sigma_{\mathbf{w}}^2$ using a *single* validation set and gets poor test error. Why, and how do you fix it?

**Worked Answer:** Repeated model selection on one validation set **overfits the validation set** (selection bias / meta-overfitting). Mitigations: (i) **$k$-fold / nested cross-validation** (increasing effective validation sample size and separating selection from evaluation), (ii) **ensembling** / model averaging instead of winner-take-all selection, or (iii) **hierarchical Bayesian model comparison** (marginal likelihood / Occam's razor, Ch. 09).

#### Q10 *(Prior Function Mean & Variance — `regression_regularisation` Q1a–c)*
Given $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma_{\mathbf{w}}^2\mathbf{I}_P)$ and $f_{\mathbf{w}}(x) = \sum_{j=0}^{P-1} w_j \phi_j(x)$: derive $\mathbb{E}_{\mathbf{w}}[f_{\mathbf{w}}(x)]$ and $\mathrm{Var}_{\mathbf{w}}[f_{\mathbf{w}}(x)]$, and compare polynomials vs RBFs far from the origin.

**Worked Answer:** As derived in §06.2.3, $\mathbb{E}_{\mathbf{w}}[f_{\mathbf{w}}(x)] = 0$ everywhere and $\mathrm{Var}_{\mathbf{w}}[f_{\mathbf{w}}(x)] = \sigma_{\mathbf{w}}^2 \sum_{j=0}^{P-1} \phi_j(x)^2$.
- **Polynomials ($D = 3, 5, 9$):** at $x = 0$, variance $= \sigma_{\mathbf{w}}^2 \cdot 1$; at $x = 10$, variance explodes to $1.01 \times 10^{6}\sigma_{\mathbf{w}}^2$ ($D=3$), $1.01 \times 10^{10}\sigma_{\mathbf{w}}^2$ ($D=5$), and $1.01 \times 10^{18}\sigma_{\mathbf{w}}^2$ ($D=9$)!
- **Gaussian RBFs (no constant bias, $\ell^2 = 0.05$, centers in $[0,1]$):** at $x = 10$, $\mathrm{Var}[f(10)] \approx 0$ (underflows float64). Both priors impose strong, often unrealistic extrapolation assumptions outside the training region.

#### Q11 *(Student-$t$ Outlier Fit — `regression_regularisation` Q2)*
A linear MAP model with Gaussian noise is fitted to data corrupted by `standard_t(df=0.5)` noise. Why is the fit poor, and how should the model be modified?

**Worked Answer:** Gaussian NLL grows quadratically ($r_n^2 / (2\sigma_n^2)$), so its unbounded linear influence $\psi(r_n) = r_n/\sigma_n^2$ lets a single extreme outlier drag the slope and intercept away from the bulk of the data. Replace the Gaussian likelihood with a **Laplace ($L_1$)** likelihood ($\psi$ bounded at $\pm 1/b$) or a **Student-$t_\nu$** likelihood ($\psi \to 0$ as $|r_n| \to \infty$), optimizing numerically (no closed form).

---

### Classification Exercises (`mphil-intro-module/classification/` — all 11 analytical problems)

*(The 2 coding prompts in `classification_kNN.ipynb` and `classification_gradient_case_study.ipynb` are implemented end-to-end in Lab **`L06`** Milestones 3–4.)*

#### Q12 *(Noisy Labeller Marginalization — `logistic_regression_model` Q1)*
Labellers pick a uniformly random label $1\%$ of the time ($P(c_n = 1) = 0.01$). Modify binary logistic regression appropriately.

**Worked Answer:** Introduce latent concentration indicator $c_n \sim \mathrm{Bern}(0.01)$, with $P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}, c_n = 0) = \sigma(\mathbf{w}^\top\mathbf{x}_n)$ and $P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}, c_n = 1) = 1/2$. Marginalizing out $c_n$ via the sum rule (**fixing copy-paste `c_n=0` typos in the source answer**):
$$P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}) = 0.99\,\sigma(\mathbf{w}^\top\mathbf{x}_n) + 0.01 \cdot \tfrac{1}{2} = 0.99\,\sigma(\mathbf{w}^\top\mathbf{x}_n) + 0.005.$$
Predictions now asymptote to $[0.005, 0.995]$ instead of $\{0, 1\}$, preventing a single mislabelled outlier from dominating the cross-entropy loss.

#### Q13 *(Non-Monotonic 1D Data — `logistic_regression_model` Q2)*
As $x$ increases, labels alternate `1 → 0 → 1 → 0`. Can linear logistic regression fit these data?

**Worked Answer:** **No.** For any $(w_0, w_1)$, $\sigma(w_1 x + w_0)$ is strictly monotonic (or constant), so it can cross $p = 0.5$ at most once. Fix by introducing nonlinear basis functions (e.g. Gaussian RBFs or polynomials).

#### Q14 *(OLS on Imbalanced Binary Labels — `logistic_regression_model` Q3)*
A classifier fits OLS to $y \in \{0, 1\}$ with far more class-0 than class-1 examples and thresholds at $0.5$. What happens?

**Worked Answer:** OLS minimizes squared error over all points, so the majority class `0` pulls the regression line downward toward $y = 0$, shifting the $0.5$ crossing well into the class-1 region and misclassifying many (or all) class-1 points. Logistic regression models log-odds via cross-entropy and avoids this distortion.

#### Q15 *(Airport Security Asymmetric Cost — `logistic_regression_ML_fitting` Q1)*
Using cost matrix $L = \begin{bmatrix}1 & -10 \\ -1000 & 100\end{bmatrix}$ (rows true $y \in \{0,1\}$, cols predicted $\hat{y} \in \{0,1\}$), find the probability threshold $\rho^*$ for switching from $\hat{y} = 0$ to $\hat{y} = 1$.

**Worked Answer:** Letting $\rho = P(y = 1 \mid \mathbf{x})$, $\mathbb{E}[L(\hat{y}=1)] = -10(1-\rho) + 100\rho = 110\rho - 10$ and $\mathbb{E}[L(\hat{y}=0)] = 1(1-\rho) - 1000\rho = 1 - 1001\rho$. Setting equal gives $1111\rho^* = 11 \implies \rho^* = \mathbf{1/101 \approx 0.009901}$ (verified in §06.4 Worked Example 6.4).

#### Q16 *(Shared-Covariance Gaussian LDA $\to$ Logistic — `logistic_regression_ML_fitting` Q2)*
For $y \sim \mathrm{Bern}(\pi)$ and $\mathbf{x} \mid y = k \sim \mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma})$ ($k \in \{0,1\}$), derive $P(y = 1 \mid \mathbf{x})$.

**Worked Answer:** Proven in Proposition 6.1 (§06.4.1): $P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top\mathbf{x} + w_0)$ with $\mathbf{w} = \boldsymbol{\Sigma}^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)$ and $w_0 = -\frac{1}{2}\boldsymbol{\mu}_1^\top\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}_1 + \frac{1}{2}\boldsymbol{\mu}_0^\top\boldsymbol{\Sigma}^{-1}\boldsymbol{\mu}_0 + \ln\!\frac{\pi}{1 - \pi}$ (**resolving `E-P0-09` sign inversion**).

#### Q17 *(Probit Model & Infinite-Noise Limit — `logistic_regression_ML_fitting` Q3)*
Let $y_n = H(\mathbf{w}^\top\mathbf{x}_n + \varepsilon_n)$ with $\varepsilon_n \sim \mathcal{N}(0, \sigma^2)$. (a) Find $P(y_n = 1 \mid \mathbf{x}_n, \mathbf{w}, \sigma^2)$. (b) Evaluate $\sigma^2 \to \infty$.

**Worked Answer:** (a) $\Phi(\mathbf{w}^\top\mathbf{x}_n / \sigma)$ (**fixing `probit-solution.png` $\sigma^2$ typo**). (b) As $\sigma^2 \to \infty$, $\mathbf{w}^\top\mathbf{x}_n/\sigma \to 0$, so $P(y_n = 1) \to \Phi(0) = 1/2$ (uninformative coin toss).

#### Q18 *(Softmax Hard-Max Limit & Identifiability — `classification_multiclass` Q1)*
(a) What happens to softmax as $\mathbf{w}_k = \beta \hat{\mathbf{w}}_k$, $\beta \to \infty$? (b) Compare $K = 2$ softmax to binary logistic regression and comment on identifiability.

**Worked Answer:** (a) Subtract $\beta \hat{\mathbf{w}}_{\max}^\top\mathbf{x}$ from all exponents where $\hat{\mathbf{w}}_{\max} = \arg\max_k \hat{\mathbf{w}}_k^\top\mathbf{x}$: the numerator/denominator term for $k_{\max}$ equals $e^0 = \mathbf{1}$ (**fixing `softmax-solution-1.png` typo writing $\infty$**), while all strictly smaller terms decay as $e^{\beta(\hat{\mathbf{w}}_k - \hat{\mathbf{w}}_{\max})^\top\mathbf{x}} \to 0$. Thus $s_k \to \mathbb{I}(k = k_{\max})$ (hard argmax). (b) For $K = 2$, $s_1 = \frac{1}{1 + \exp(-(\mathbf{w}_1 - \mathbf{w}_2)^\top\mathbf{x})} = \sigma(\mathbf{u}^\top\mathbf{x})$ with $\mathbf{u} = \mathbf{w}_1 - \mathbf{w}_2$. Softmax is **non-identifiable**: shifting every $\mathbf{w}_k \mapsto \mathbf{w}_k + \mathbf{b}$ leaves all probabilities unchanged.

#### Q19 *(Multiclass From Binary Classifiers — `classification_multiclass` Q2)*
How can binary classifiers solve a $K$-class problem?

**Worked Answer:** (i) **One-vs-Rest (OvR):** train $K$ classifiers ($k$ vs rest), pick largest score (uncalibrated scores across classifiers can clash); (ii) **One-vs-One (OvO):** train $\binom{K}{2} = K(K-1)/2$ pairwise classifiers, aggregate by majority vote (ties possible; covered in Ch. 07 `L08`); (iii) **Hierarchical binary tree:** partition classes recursively at internal nodes. Softmax jointly learns calibrated probabilities summing to 1 in a single concave objective.

#### Q20 *(RBF Lengthscale & Number Effects — `classification_non-linear` Q1)*
How do RBF count $P$ and lengthscale $\ell$ affect logistic probability contours and log-likelihood?

**Worked Answer:** Small $\ell$ + large $P$ produces jagged, localized contours and higher training log-likelihood (risking overfitting). Large $\ell$ + small $P$ yields smoother, lower-capacity boundaries (risking underfitting). The **median heuristic** (median pairwise input distance) gives a practical starting $\ell$.

#### Q21 *(Inducing Overfitting in Crescent RBF Logistic — `classification_non-linear` Q2)*
How does the $7 \times 7, \ell = 0.3$ crescent classifier overfit when pushed further?

**Worked Answer:** Increasing to a dense narrow grid (e.g. $40 \times 40, \ell = 0.02$) and running tens of thousands of gradient-ascent iterations drives training log-likelihood near $0$ while test accuracy drops (from `100%` to `~90%` in `mphil` upstream). Prevent via $L_2$ regularization (MAP) or early stopping.

#### Q22 *(RBF Extrapolation $5\ell$ Away — `classification_overfitting` Q1)*
A test point lies $5\ell$ from the nearest training point. (a) Estimate $P(y^* = 1 \mid \mathbf{x}^*)$. (b) What if RBF centers are placed near $\mathbf{x}^*$? (c) Implications for generalization?

**Worked Answer:**
- **(a)** The nearest RBF evaluates to $\exp(-5^2 / 2) = \exp(-12.5) \approx \mathbf{3.73 \times 10^{-6}}$ *(refining `mphil`'s rounded `5 × 10^{-6}`)*. With zero bias/init, $P(y^* = 1 \mid \mathbf{x}^*) \approx \sigma(0) = \mathbf{1/2}$.
- **(b)** Little changes: training points receive $\approx 0$ activation from those distant RBFs, so their gradients vanish and their weights stay at their initial values.
- **(c)** Fixed-center RBF classifiers only generalize within ~1–2 lengthscales of the training data (local smoothers). Learning adaptive representations motivates neural networks (Ch. 14).

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Folder | Files Read (Exact Counts) | Skipped / Excluded (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/MLMI1_Introduction_to_Machine_Learning/` | **2** `.ipynb` (`02_Regression.ipynb` 4 cells; `03_Classification.ipynb` 8 cells) | **30** files: 4 other `.ipynb` (`01,04,05,06` in Ch. 08–10), 10 `.ipynb_checkpoints/`, 16 unembedded `.png`s |
| `mphil-intro-module/` root | **1** `.py` (`helper_functions.py` 295 lines) | Rest of repo outside `M06` (`intro_to_inference/`, `clustering_and_em/`, `figure_code/`, etc.) |
| `mphil-intro-module/regression/` | **18** files: 6 `.ipynb` (`regression`, `_intro`, `_linear`, `_non_linear`, `_overfitting`, `_regularisation`), 2 `.py` (`reg_*_datagen.py`), 6 `.npy` (schemas verified via stdlib), 4 solution `.png`s visually inspected (`solution-prob_mod`, `solution-ml`, `solution-multi-output-1/2`) | **34** files: 2 Bayesian `.ipynb` (Ch. 09), 8 `.ipynb_checkpoints/`, 1 `.pyc`, 1 `.DS_Store`, 14 `.svg`, 2 `.eps`, 2 `.tex`, 2 `.pdf` (`old-stuff/`), 1 `.png` (`old-stuff/reg_dists.png`), 1 `.gif` (12.3 MB) |
| `mphil-intro-module/classification/` | **29** files: 9 `.ipynb` (`_intro`, `_datasets`, `_kNN`, `_logistic_regression_model`, `_logistic_regression_ML_fitting`, `_gradient_case_study`, `_multiclass`, `_non-linear`, `_overfitting`), 3 `.py` (`class_1d_datagen`, `class_crescent_datagen`, `iris_data`), 3 `.txt` (`iris_data`, `iris_test_knn`, `why_linear_class`), 11 `.npy` (`class_*`, `iris_*`), 3 solution `.png`s visually inspected (`probit-solution`, `softmax-solution-1/2`) | **41** files: 1 Bayesian `.ipynb` (Ch. 12), 1 legacy `.ipynb` (`old-stuff/`), 11 `.ipynb_checkpoints/`, 3 `.pyc`, 13 `.svg`, 7 `.gif`, 1 `.eps`, 1 `.tex`, 1 `.py` (`mnist_download.py`), 2 `.npy` (`mnist_images/labels`) |
| `ucl-machine-learning-msc/comp0078-supervised-learning/` | **5** files: 1 `.md` (`README.md`), 3 `.ipynb` (`1.1`, `1.2`, `2.1`), 1 `.csv` (`Boston-filtered.csv`, 506 rows × 13 cols) | **34** files: **27 `.pdf`s** (`E-P1-15`), 4 `.ipynb` (`1.3`, `OvA-*`, `OvO-*` in Ch. 07), 3 `.dat` (`zipcombo`, `dtrain123`, `dtest123`) |
| `UCL-MSc-DSML/COMP0078 Supervised Learning/` | **3** files: 1 `.ipynb` (`Coursework 2/Part 3 - Sparse Learning.ipynb` 25 cells), 2 `.md` (`README.md`, empty CW2 `README.md`) | **23** files: **14 `.pdf`s** (`E-P1-15`, incl. `' Online learning II.pdf'`), 7 `.ipynb` (CW1 dupes + CW2 P1/P2), 2 `.md` |
| `Part-IIA-Notes/3F8-Inference/` *(not cloned; pruned)* | `Supervised Learning.md` L170–220 checked via `gh api` solely to confirm `E-P0-12` | Remainder of `3F8-Inference/` pruned per `00_SYLLABUS.md` |

- **Pruned duplicates per `00_SYLLABUS.md`:** `UCL-MSc-DSML/COMP0078` CW1 (`1.1`, `1.2 & 1.3`, `2.1-Neareast`), `MPHY0043/tutorials/regression/`, and `comp0137/cs-labs/{03_PracticalRegress_Pose, 04_Classification}`.
- **Total primary `M06` files checked out & audited:** `2 + 1 + 18 + 29 + 5 + 3 = 58` files (plus 1 `gh api` excerpt for `E-P0-12`); **41 PDFs** remain `[UNVERIFIED / SKIPPED]` (`E-P1-15`).

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 06 |
|---|---|---|
| `E-P0-09` | `mphil-intro-module/classification/` (`logistic_regression_ML_fitting` Q2 & C8, `kNN` C9, `multiclass` C12) | Fixed Q2 log-odds sign to match `why_linear_class.txt` (Prop. 6.1, Q16); fixed C8 negative-definiteness scalar inequality $\mathbf{v}^\top\mathbf{H}\mathbf{v} \le 0$ and denominator $1 - \sigma(\cdot)$ (Thm. 6.3); eliminated global `y_train`/`y_test` references in `L06`. |
| `E-P0-12` | `Part-IIA-Notes/3F8-Inference/Supervised Learning.md` L194 | Restored missing $\sigma$ in $(\boldsymbol{\Phi}^\top\boldsymbol{\Phi}\,\sigma_n^{-2} + \sigma_{\mathbf{w}}^{-2}\mathbf{I}_P)^{-1}\sigma_n^{-2}\boldsymbol{\Phi}^\top\mathbf{y}$ (§06.2.2). |
| `E-P0-13` | `MLMI/MLMI1/02_Regression.ipynb` C1 L70 | Fixed $-\alpha\mathbf{w}^\top\mathbf{w}$ → $+\lambda\|\mathbf{w}\|_2^2$ inside $\arg\min$ and restored $P/2$ exponent on $(2\pi\sigma_{\mathbf{w}}^2)^{P/2}$ (§06.2.2). |
| `E-P0-24` | `comp0078/coursework-1/` (`1.1`, `1.2`, `2.1`) | Replaced `pinv(X.T @ X)` with QR/SVD `lstsq`; fixed `(N,1)` vs `(N,)` broadcast bug via `safe_mse`; paired Boston 20 splits; noted `1.2` filename misnomer `and-kernels`; fixed `y==1` legend label and removed unused `prob_heads` in `L07`. |
| `E-P0-31` | `UCL-MSc-DSML/COMP0078/CW2/Part 3 - Sparse Learning.ipynb` | Fixed `exponential_F(x, a0, a1)` → `a0 * np.exp(a1 * x)` (eliminating singular Jacobian warning); added `seed is not None` and `enumerate(n_list)` guards in `L07`. |
| `E-P1-12` | `mphil-intro-module/classification/classification_overfitting.ipynb` | Noted broken link to absent upstream `classification_regularisation.ipynb` (§06.4.2). |
| `E-P1-15` | `comp0078` (27 PDFs) + `UCL-MSc-DSML/COMP0078` (14 PDFs) | Left unread & tagged `[UNVERIFIED / SKIPPED]` (41 PDFs total). |
| `E-P2-09` | Literal upstream filename typos | Preserved literal strings when citing: `2.1 k-Neareast Neighbours.ipynb`, `' Online learning II.pdf'`. |

### C. Additional Inline Mathematical & Code Errata Fixed Directly From Source Files
- `regression_regularisation.ipynb` C7 L165 & L181: same $-\alpha\mathbf{w}^\top\mathbf{w}$ sign error inside $\arg\min$ and missing $P/2$ exponent as `MLMI1/02`; C17 L443: Student-$t$ variance scaling factor inverted (`\frac{\nu}{\nu-2}` → `\frac{\nu-2}{\nu}` for $s^2$, i.e. $r^2/((\nu-2)\mathrm{Var}[r])$).
- `regression_non_linear.ipynb` C3 L71: prose swaps row/column indexing of $\boldsymbol{\Phi}$ (corrected to row $n$, column $j$).
- `regression.ipynb` (legacy) C6 L181: parenthetical defines monotonic increasing as "decreases with $x$" (corrected in Lemma 6.1).
- `reg_nonlin_datagen.py` L12–13: adds `0.1 * normal(0,1)` **twice**, giving true noise variance $\sigma_n^2 = 0.02$ (not $0.01$).
- `classification_logistic_regression_model.ipynb` Q1 L144/148/151: copy-paste `c_n=0` in the random-guess branch (corrected to `c_n=1` in Q12).
- `classification_logistic_regression_ML_fitting.ipynb` C5 L152–156: dead unused Iris load before fitting `class_1d`; C3 L132 & `helper_functions.py` L213: divides gradient by $N$ while logging unnormalized sum log-likelihood (unified in `L06`).
- `classification_multiclass.ipynb` C4 L165: spurious outer $\sum_{k=1}^K$ after already summing out $k$ (removed in §06.4.3).
- `classification_overfitting.ipynb` Q1 L438: rounds $\exp(-25/2)$ to `5e-6` (exact: `3.726653e-06` in Q22).
- `classification_datasets.ipynb` C0: misspells *Iris versicolor* as *"iris viridia"*.
- Handwritten PNGs inspected directly: `probit-solution.png` divides by $\sigma^2$ instead of $\sigma$ (fixed in §06.4.4 & Q17); `softmax-solution-1.png` writes $e^0 \to \infty$ instead of $1$ (fixed in Q18).
- Repo README mismatches: `comp0078/README.md` names `1.2-filtered-boston-housing-analysis.ipynb` (on disk: `...-and-kernels.ipynb`); `DSML/COMP0078/README.md` lists `Lecture Notes` (on disk: `Notes/`); `DSML/COMP0078/Coursework 2/README.md` is 0 bytes.
- `Part 3 - Sparse Learning.ipynb` C6: `np.sign(0)` returns `0` (mapped to `+1` in `L07` `least_square_sparse`).

### D. Verification Environment Note
- **Offline VM constraint:** Third-party packages (`numpy`, `scipy`, `pandas`, `matplotlib`, `sklearn`) were not installed on the sandbox VM, and no `pip`/`apt` installs were attempted. All numerical worked examples (`6.0`–`6.4`), dataset checks (`Boston-filtered.csv`, `iris_data.txt`, `.npy` shapes/values), QR/eigenvalue condition numbers, Ridge sweeps, Student-$t$ influence values, Winnow traces, and `06.Q` answers were verified using pure Python 3.12 stdlib (`struct`, `ast`, `csv`, `math`, `statistics`, `random`, Householder QR, Jacobi symmetric eigensolver). All Python code blocks in `L06` and `L07` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated APIs; third-party runtime execution is tagged `[RUNTIME UNVERIFIED — offline VM]`.
