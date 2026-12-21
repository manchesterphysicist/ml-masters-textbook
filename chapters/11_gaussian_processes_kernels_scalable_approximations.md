# Chapter 11 — Gaussian Processes: Theory, Kernels & Scalable Approximations

> **Module:** `M11` (Part III — Bayesian Inference & Probabilistic Models) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 3.5 h | **Companion Lab:** `L13` (*Modernized `GPyTorch` GP Regression, Cholesky LML & NTK*)

### Prerequisites
- **Chapter 01 (`M01`):** symmetric positive definite (SPD) matrices, spectral theorem, condition number $\kappa(\mathbf{A})$, and linear system solving.
- **Chapter 07 (`M07`):** positive semi-definite (PSD) Gram matrices, Mercer's theorem, reproducing kernel Hilbert spaces (RKHS), dual kernel ridge regression (KRR), and the Representer Theorem.
- **Chapter 09 (`M09`):** multivariate Gaussian identities (marginalization, Schur-complement conditioning, completing the square), conjugate Bayesian linear regression, marginal likelihood (evidence), and Bayesian Occam's Razor.
- Everything additional — Cholesky factorization and triangular solves, matrix determinant and Woodbury identities, modified Bessel functions $K_\nu$, Jensen's inequality / ELBO in function space, and the infinite-width neural-network tangent limit — is developed self-contained in **§11.0**–**§11.5**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Define a **Gaussian Process (GP)** rigorously via finite-dimensional marginal consistency, prove equivalence between weight-space Bayesian linear regression and function-space GPs (including the infinite-Gaussian-basis SE limit), and derive both **noise-free** and **noisy** posterior predictive distributions without double-counting observation variance $\sigma_n^2$ (`E-P0-10`).
2. Construct and prove validity of the **GP Kernel Zoo** (SE/RBF, SE-ARD, Matérn $\nu \in \{1/2, 3/2, 5/2, \infty\}$, Rational Quadratic as a Gamma scale mixture, Periodic via 2D circle embedding, Linear/Polynomial, White Noise) and compose them via PSD closure rules (`Periodic × SE`, `SE-ARD + SE-ARD`).
3. Derive the **Type-II Maximum Likelihood (ML) log marginal likelihood (LML)** 3-term decomposition (data fit, complexity penalty, constant), its analytical hyperparameter gradient, and numerically stable **Cholesky** algorithms using triangular solves, log-diagonal sums, and diagonal jitter (`E-P0-19`).
4. Derive **Titsias's (2009) collapsed variational free energy (VFE) ELBO** for **Sparse Approximate GPs** with $M$ inducing points $\mathbf{Z} \in \mathbb{R}^{M \times D}$, implement the whitened $\mathcal{O}(NM^2 + M^3)$ Cholesky formulation (`E-P0-20`), verify exact recovery at $\mathbf{Z} = \mathbf{X}$, and bridge to stochastic VI (Hensman et al., 2013).
5. Derive the **infinite-width Neural Network GP (NN-GP)** kernel (Neal, 1996; Lee et al., 2018; Cho & Saul ReLU arc-cosine kernel) and the **Neural Tangent Kernel (NTK)** (Jacot et al., 2018), diagnose the $1/\sqrt{H}$ scaling and average-before-outer-product Monte Carlo bugs (`E-P0-29`), and complete **Companion Lab `L13`** in modernized `GPyTorch`/`JAX`/`PyTorch` (`E-P1-01`).

---

## `11.0` Prerequisite Bridge: PSD Matrices, Spectral Theorem, Cholesky Factorisation & Bessel $K_\nu$

### Unified Notation Bridge

Upstream `M11` sources (`MLMI/4F13`, `4f13-courseworks`, `mlphysical`, `comp0171`) mix variance vs. precision, lengthscale parameterizations, and kernel symbols. This chapter strictly enforces `02_NOTATION_AND_ANNOTATIONS.md`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Inputs & targets | Training matrix $\mathbf{X} \in \mathbb{R}^{N \times D}$ (rows $\mathbf{x}_n^\top$); targets $\mathbf{y} \in \mathbb{R}^N$; latent $\mathbf{f} \in \mathbb{R}^N$; test inputs $\mathbf{X}_* \in \mathbb{R}^{N_* \times D}$ | `MLMI/4F13`: bold lowercase $\mathbf{x}$ for dataset; `mlphysical`: $x_1, y_1, x_{\mathrm{star}}$; `comp0171`: `domain`, `a, b` |
| Kernel & Gram matrices | $k(\mathbf{x}, \mathbf{x}')$; $\mathbf{K} = \mathbf{K}_{ff} = k(\mathbf{X}, \mathbf{X}) \in \mathbb{R}^{N \times N}$; noisy $\mathbf{K}_y = \mathbf{K} + \sigma_n^2 \mathbf{I}_N$; cross $\mathbf{K}_{*f} = k(\mathbf{X}_*, \mathbf{X}) \in \mathbb{R}^{N_* \times N}$ | `mlphysical`: $k(\mathbf{x},\mathbf{x})$ for matrix, $\mathbf{K}$ for noisy matrix; `comp0171`: $K_{xx}$, $K_x$ |
| Noise variance vs. precision | Observation variance **$\sigma_n^2$**; precision **$\beta = \sigma_n^{-2}$** (always stated explicitly) | `mlphysical`: $\beta$ (and bug `theta[2]` commented as variance while inverted as `1/theta[2]`); `4f13`: $\sigma_{\text{noise}}^2$ |
| Kernel hyperparameters | Signal variance $\sigma_f^2$ (std $\sigma_f$), lengthscale $\ell$ (ARD: $\ell_1,\dots,\ell_D$), period $p$, RQ shape $\alpha_{\mathrm{RQ}}$, full vector $\boldsymbol{\theta}$ | `MLMI/4F13` `image2_14`: $v_0, v_1, \dots, v_d$; `mlphysical`: `varSigma`, `lengthScale`, `lenthScale` |
| GP prior & predictive | $f \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$; latent posterior $\mu_*(\mathbf{x}_*), \sigma_{*,f}^2(\mathbf{x}_*)$; noisy predictive $\sigma_{*,y}^2(\mathbf{x}_*) = \sigma_{*,f}^2(\mathbf{x}_*) + \sigma_n^2$ | `MLMI/4F13`: $V(x_*)$; `mlphysical`: $\mu_{\mathbf{x}_*\mid\mathbf{x}}, K_{\mathbf{x}_*\mid\mathbf{x}}$; `4f13/gp.py`: `var_f`, `var_y` |
| Inducing points & sparse GP | $\mathbf{Z} \in \mathbb{R}^{M \times D}$, $\mathbf{u} = f(\mathbf{Z}) \in \mathbb{R}^M$, $\mathbf{K}_{uu} = k(\mathbf{Z},\mathbf{Z})$, $\mathbf{K}_{uf} = k(\mathbf{Z},\mathbf{X})$, Nyström $\mathbf{Q}_{ff} = \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{K}_{uf}$, residual $\widetilde{\mathbf{K}} = \mathbf{K}_{ff} - \mathbf{Q}_{ff}$ | `mlphysical`: mixes unwhitened $K_{uu}$ with whitened $AA^\top$ |
| Information & objectives | Natural log $\ln$ (**nats** throughout); KL divergence $D_{\mathrm{KL}}(q\|p)$; ELBO $\mathcal{L}(q, \boldsymbol{\theta}) \le \ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$ | `mlphysical`: $\log$, $\text{KL}$, $\mathcal{L}(\boldsymbol{\theta}) = -\ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$ (we write **NLL** for $-\ln p$) |
| Transpose & norms | $\mathbf{A}^\top$, $\|\mathbf{x}\|_2$ | `MLMI`: `^T`, `|x - x'|` |

### 1. Symmetric Positive (Semi-)Definite Matrices & Spectral Theorem
A real symmetric matrix $\mathbf{K} = \mathbf{K}^\top \in \mathbb{R}^{N \times N}$ is:
- **Positive semi-definite (PSD)**, written $\mathbf{K} \succeq \mathbf{0}$, iff $\mathbf{c}^\top \mathbf{K} \mathbf{c} \ge 0$ for all $\mathbf{c} \in \mathbb{R}^N$.
- **Positive definite (PD)**, written $\mathbf{K} \succ \mathbf{0}$, iff $\mathbf{c}^\top \mathbf{K} \mathbf{c} > 0$ for all $\mathbf{c} \in \mathbb{R}^N \setminus \{\mathbf{0}\}$.

By the **Spectral Theorem** (`Ch. 01`), every real symmetric $\mathbf{K}$ admits an orthonormal eigendecomposition $\mathbf{K} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$ with $\mathbf{U}^\top\mathbf{U} = \mathbf{I}_N$ and real eigenvalues $\lambda_1 \ge \dots \ge \lambda_N$. Hence:
$$\mathbf{K} \succeq \mathbf{0} \iff \lambda_i \ge 0 \;\forall i, \qquad \mathbf{K} \succ \mathbf{0} \iff \lambda_i > 0 \;\forall i.$$
A symmetric bivariate function $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a valid **covariance (kernel) function** iff for every finite set of inputs $\{\mathbf{x}_1,\dots,\mathbf{x}_N\} \subset \mathcal{X}$, the Gram matrix $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$ is PSD.

*Why it matters for GPs:* Adding white observation noise $\sigma_n^2 > 0$ shifts every eigenvalue up by $\sigma_n^2$, so $\mathbf{K}_y = \mathbf{K} + \sigma_n^2 \mathbf{I}_N$ is strictly PD even when $\mathbf{K}$ is singular (e.g., duplicate inputs or finite-rank linear kernels). Its condition number is $\kappa(\mathbf{K}_y) = (\lambda_{\max} + \sigma_n^2)/(\lambda_{\min} + \sigma_n^2)$.

### 2. Cholesky Factorization & Triangular Solves
Every real SPD matrix $\mathbf{A} \in \mathbb{R}^{N \times N}$ has a **unique** factorization
$$\mathbf{A} = \mathbf{L}\mathbf{L}^\top,$$
where $\mathbf{L} \in \mathbb{R}^{N \times N}$ is lower triangular with strictly positive diagonal entries $L_{ii} > 0$. Entrywise (computing row by row for $i = 1, \dots, N$ and $j = 1, \dots, i$):
$$L_{ii} = \sqrt{A_{ii} - \sum_{k=1}^{i-1} L_{ik}^2}, \qquad L_{ij} = \frac{1}{L_{jj}}\!\left(A_{ij} - \sum_{k=1}^{j-1} L_{ik}L_{jk}\right) \quad (j < i).$$
- **Cost:** $\frac{1}{3}N^3 + \mathcal{O}(N^2)$ floating-point operations (half the cost of LU decomposition, and guaranteed pivot-free stability for SPD matrices). Note that MATLAB's `chol(K)` returns the **upper**-triangular factor $\mathbf{R} = \mathbf{L}^\top$ satisfying $\mathbf{R}^\top\mathbf{R} = \mathbf{K}$, whereas `numpy.linalg.cholesky` and `torch.linalg.cholesky` return lower-triangular $\mathbf{L}$.
- **Log-determinant:** Since $\det(\mathbf{A}) = \det(\mathbf{L})\det(\mathbf{L}^\top) = (\det\mathbf{L})^2 = \big(\prod_{i=1}^N L_{ii}\big)^2$, taking natural logs yields
  $$\ln|\mathbf{A}| = \ln\!\left(\prod_{i=1}^N L_{ii}\right)^{\!2} = 2\sum_{i=1}^N \ln L_{ii}.$$
  Summing $\ln L_{ii}$ avoids IEEE 754 overflow/underflow of $\prod_i L_{ii}$. *(Fixes `E-P0-19`: `practical-gaussian-processes.pdf` p. 2 omits the $\ln$ inside the sum!)*
- **Solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ in $\mathcal{O}(N^2)$:** Rewrite $\mathbf{L}\mathbf{L}^\top\mathbf{x} = \mathbf{b}$ as two triangular systems:
  1. **Forward substitution ($\mathbf{L}\mathbf{v} = \mathbf{b}$):** $v_i = \frac{1}{L_{ii}}\big(b_i - \sum_{k=1}^{i-1} L_{ik}v_k\big)$ for $i = 1, 2, \dots, N$.
  2. **Backward substitution ($\mathbf{L}^\top\mathbf{x} = \mathbf{v}$):** Since $(\mathbf{L}^\top)_{ik} = L_{ki}$,
     $$x_i = \frac{1}{L_{ii}}\!\left(v_i - \sum_{k=i+1}^{N} L_{ki}x_k\right) \quad \text{for } i = N, N-1, \dots, 1.$$
  *(Fixes `E-P0-19`: `practical-gaussian-processes.pdf` p. 3 Eq. (7) scrambles the row indices and mixes $x$/$y$.)*
- **Quadratic form:** $\mathbf{y}^\top \mathbf{A}^{-1} \mathbf{y} = \mathbf{y}^\top (\mathbf{L}\mathbf{L}^\top)^{-1}\mathbf{y} = \mathbf{y}^\top \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{y} = \|\mathbf{L}^{-1}\mathbf{y}\|_2^2 = \mathbf{v}^\top\mathbf{v}$, requiring only a single forward solve.

### 3. Schur Complement, Woodbury Identity & Matrix Determinant Lemma
For a partitioned SPD matrix $\mathbf{M} = \begin{pmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{B}^\top & \mathbf{C} \end{pmatrix}$ with $\mathbf{A} \in \mathbb{R}^{N\times N}$, $\mathbf{C} \in \mathbb{R}^{M\times M}$, the **Schur complement** of $\mathbf{A}$ is $\mathbf{S}_{\mathbf{A}} = \mathbf{C} - \mathbf{B}^\top\mathbf{A}^{-1}\mathbf{B} \succ \mathbf{0}$ (and similarly $\mathbf{S}_{\mathbf{C}} = \mathbf{A} - \mathbf{B}\mathbf{C}^{-1}\mathbf{B}^\top \succ \mathbf{0}$). If $\begin{pmatrix}\mathbf{f}_1 \\ \mathbf{f}_2\end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix}\mathbf{m}_1 \\ \mathbf{m}_2\end{pmatrix}, \begin{pmatrix}\mathbf{A} & \mathbf{B} \\ \mathbf{B}^\top & \mathbf{C}\end{pmatrix}\right)$, then (`Ch. 09`):
$$\mathbf{f}_1 \sim \mathcal{N}(\mathbf{m}_1, \mathbf{A}), \qquad \mathbf{f}_2 \mid \mathbf{f}_1 \sim \mathcal{N}\!\left(\mathbf{m}_2 + \mathbf{B}^\top\mathbf{A}^{-1}(\mathbf{f}_1 - \mathbf{m}_1),\; \mathbf{C} - \mathbf{B}^\top\mathbf{A}^{-1}\mathbf{B}\right).$$

For invertible $\mathbf{D} \in \mathbb{R}^{N\times N}$, $\mathbf{C} \in \mathbb{R}^{M\times M}$, and $\mathbf{U} \in \mathbb{R}^{N\times M}$, $\mathbf{V} \in \mathbb{R}^{M\times N}$:
- **Woodbury matrix identity:**
  $$(\mathbf{D} + \mathbf{U}\mathbf{C}\mathbf{V})^{-1} = \mathbf{D}^{-1} - \mathbf{D}^{-1}\mathbf{U}\!\left(\mathbf{C}^{-1} + \mathbf{V}\mathbf{D}^{-1}\mathbf{U}\right)^{-1}\!\mathbf{V}\mathbf{D}^{-1}.$$
- **Matrix determinant lemma:**
  $$|\mathbf{D} + \mathbf{U}\mathbf{C}\mathbf{V}| = |\mathbf{D}|\,|\mathbf{C}|\,\left|\mathbf{C}^{-1} + \mathbf{V}\mathbf{D}^{-1}\mathbf{U}\right|.$$
Both identities turn $N \times N$ inversions/determinants involving a rank-$M$ update ($M \ll N$) into $M \times M$ operations — the algebraic engine behind weight-space/function-space equivalence (§11.1) and $\mathcal{O}(NM^2)$ Sparse GPs (§11.4).

### 4. Modified Bessel Function of the Second Kind $K_\nu$
The function $K_\nu(z)$ ($z > 0$, $\nu > 0$) solves the modified Bessel differential equation $z^2 y'' + z y' - (z^2 + \nu^2)y = 0$ and decays exponentially as $z \to \infty$. Whenever $\nu = q + \frac{1}{2}$ is a **half-integer** ($q \in \mathbb{Z}_{\ge 0}$), $K_\nu(z)$ simplifies to a finite polynomial times an exponential:
$$K_{1/2}(z) = \sqrt{\frac{\pi}{2z}}\,e^{-z}, \qquad K_{3/2}(z) = \sqrt{\frac{\pi}{2z}}\,e^{-z}\!\left(1 + \frac{1}{z}\right), \qquad K_{5/2}(z) = \sqrt{\frac{\pi}{2z}}\,e^{-z}\!\left(1 + \frac{3}{z} + \frac{3}{z^2}\right),$$
along with $\Gamma\!\left(\frac{1}{2}\right) = \sqrt{\pi}$, $\Gamma\!\left(\frac{3}{2}\right) = \frac{\sqrt{\pi}}{2}$, $\Gamma\!\left(\frac{5}{2}\right) = \frac{3\sqrt{\pi}}{4}$. These produce the closed-form Matérn kernels in §11.2.

### 5. Jensen's Inequality & ELBO (Recap of `M08`/`M10`)
If $\varphi$ is **concave** (e.g., $\varphi(t) = \ln t$ on $t > 0$) and $q(\mathbf{z})$ is a valid probability density ($\int q(\mathbf{z})\,d\mathbf{z} = 1$, $q \ge 0$), then **Jensen's inequality** states:
$$\ln \mathbb{E}_{q(\mathbf{z})}[g(\mathbf{z})] = \ln \int q(\mathbf{z})\,g(\mathbf{z})\,d\mathbf{z} \;\ge\; \int q(\mathbf{z})\,\ln g(\mathbf{z})\,d\mathbf{z} = \mathbb{E}_{q(\mathbf{z})}[\ln g(\mathbf{z})].$$
*(Fixes `E-P0-19`: `practical-gaussian-processes.pdf` p. 5 omits the density $p(x)$ / $q(\mathbf{z})$ inside the integral and writes an erroneous outer $f$ in the convex illustration, which should be $f(\lambda x_0 + (1-\lambda)x_1) \le \lambda f(x_0) + (1-\lambda)f(x_1)$ for convex $f$.)* Setting $g(\mathbf{z}) = p(\mathbf{y}, \mathbf{z})/q(\mathbf{z})$ yields the exact decomposition
$$\ln p(\mathbf{y}) = \underbrace{\mathbb{E}_{q(\mathbf{z})}\!\left[\ln \frac{p(\mathbf{y}, \mathbf{z})}{q(\mathbf{z})}\right]}_{\mathcal{L}(q)\text{ (ELBO)}} + \underbrace{D_{\mathrm{KL}}\!\left(q(\mathbf{z}) \,\|\, p(\mathbf{z}\mid\mathbf{y})\right)}_{\ge 0},$$
so maximizing $\mathcal{L}(q)$ simultaneously tightens the lower bound and minimizes the reverse KL divergence to the true posterior.

---

## `11.1` Function-Space GPs, Marginal Consistency, Weight-Space Equivalence & Noise-Free/Noisy Predictive

### 11.1.1 Formal Definition & Marginal Consistency

Rather than committing to a fixed finite vector of parameters $\mathbf{w}$, a **Gaussian Process** places a prior distribution directly over an infinite-dimensional collection of function values $\{f(\mathbf{x}) : \mathbf{x} \in \mathcal{X}\}$:

> **Definition 11.1 (Gaussian Process).** A stochastic process $f : \mathcal{X} \to \mathbb{R}$ is a **Gaussian Process**, written
> $$f(\mathbf{x}) \sim \mathcal{GP}\!\left(m(\mathbf{x}),\, k(\mathbf{x}, \mathbf{x}')\right),$$
> if and only if for every finite index set $\mathbf{X} = [\mathbf{x}_1, \dots, \mathbf{x}_N]^\top$ ($\mathbf{x}_n \in \mathcal{X}$, $N \ge 1$), the random vector $\mathbf{f} = [f(\mathbf{x}_1), \dots, f(\mathbf{x}_N)]^\top \in \mathbb{R}^N$ follows a joint multivariate Gaussian distribution:
> $$\mathbf{f} \mid \mathbf{X} \sim \mathcal{N}\!\left(\mathbf{m}(\mathbf{X}),\, \mathbf{K}(\mathbf{X}, \mathbf{X})\right),$$
> where $m(\mathbf{x}) = \mathbb{E}[f(\mathbf{x})]$ is the **mean function** and $k(\mathbf{x}, \mathbf{x}') = \mathrm{Cov}[f(\mathbf{x}), f(\mathbf{x}')] = \mathbb{E}\big[(f(\mathbf{x}) - m(\mathbf{x}))(f(\mathbf{x}') - m(\mathbf{x}'))\big]$ is a symmetric PSD **covariance (kernel) function**.

**Marginal consistency (Kolmogorov extension property):** Suppose we augment the index set with unseen test locations $\mathbf{X}_*$ to form $(\mathbf{X}, \mathbf{X}_*)$:
$$\begin{pmatrix} \mathbf{f} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix} \mathbf{m}_f \\ \mathbf{m}_* \end{pmatrix},\; \begin{pmatrix} \mathbf{K}_{ff} & \mathbf{K}_{f*} \\ \mathbf{K}_{*f} & \mathbf{K}_{**} \end{pmatrix}\right).$$
By the Gaussian marginalization identity (§11.0.3), integrating out $\mathbf{f}_*$ recovers $\mathbf{f} \sim \mathcal{N}(\mathbf{m}_f, \mathbf{K}_{ff})$ **identically**, independent of how many (or which) points $\mathbf{X}_*$ were included. Thus, querying the infinite-dimensional GP on a finite dataset produces the exact same predictions and marginal likelihood as querying it on any larger superset containing that dataset.

**Prior sampling (Cholesky vs. Eigendecomposition):** To draw $S$ independent sample paths $\mathbf{F} \in \mathbb{R}^{N \times S}$ on a grid $\mathbf{X} \in \mathbb{R}^{N \times D}$ with mean $\mathbf{m} = m(\mathbf{X})$ and Gram matrix $\mathbf{K} = k(\mathbf{X}, \mathbf{X})$:
1. Draw $\mathbf{Z}_0 \in \mathbb{R}^{N \times S}$ with i.i.d. $\mathcal{N}(0, 1)$ entries.
2. **Cholesky method** (`MLMI/4F13/02`): Factor $\mathbf{K} + \epsilon_J \mathbf{I}_N = \mathbf{L}\mathbf{L}^\top$ (jitter $\epsilon_J \approx 10^{-8}$–$10^{-6}$ if $\mathbf{K}$ is nearly singular) and set $\mathbf{F} = \mathbf{m}\mathbf{1}_S^\top + \mathbf{L}\mathbf{Z}_0$. Check: $\mathrm{Cov}[\mathbf{f}^{(s)}] = \mathbb{E}[\mathbf{L}\mathbf{z}\mathbf{z}^\top\mathbf{L}^\top] = \mathbf{L}\mathbf{I}_N\mathbf{L}^\top = \mathbf{K} + \epsilon_J\mathbf{I}_N$.
3. **Spectral (eigendecomposition) method** (`comp0171/7. GPs and NNs.ipynb`): Factor $\mathbf{K} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$, clamp tiny negative floating-point eigenvalues $\tilde{\lambda}_i = \max(\lambda_i, 0)$, set $\mathbf{L}_{\mathrm{eig}} = \mathbf{U}\operatorname{diag}(\sqrt{\tilde{\lambda}_i})$, and compute $\mathbf{F} = \mathbf{m}\mathbf{1}_S^\top + \mathbf{L}_{\mathrm{eig}}\mathbf{Z}_0$. This handles exact rank-deficient kernels (e.g., linear/quadratic kernels on $N > P$ points) without jitter.

### 11.1.2 Weight-Space View vs. Function-Space View

Every Bayesian linear-in-the-parameters model defines a GP prior! Consider $f(\mathbf{x}) = \sum_{m=1}^P w_m \phi_m(\mathbf{x}) = \mathbf{w}^\top \boldsymbol{\phi}(\mathbf{x})$ with basis map $\boldsymbol{\phi} : \mathbb{R}^D \to \mathbb{R}^P$ and Gaussian weight prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_w)$ (`MLMI/4F13/02` `image2_08`–`2_10`):
$$m(\mathbf{x}) = \mathbb{E}_{\mathbf{w}}[\mathbf{w}^\top\boldsymbol{\phi}(\mathbf{x})] = \mathbb{E}_{\mathbf{w}}[\mathbf{w}]^\top\boldsymbol{\phi}(\mathbf{x}) = 0,$$
$$k(\mathbf{x}, \mathbf{x}') = \mathrm{Cov}_{\mathbf{w}}[f(\mathbf{x}), f(\mathbf{x}')] = \sum_{i=1}^P \sum_{j=1}^P \phi_i(\mathbf{x})\phi_j(\mathbf{x}')\,\underbrace{\mathbb{E}_{\mathbf{w}}[w_i w_j]}_{(\boldsymbol{\Sigma}_w)_{ij}} = \boldsymbol{\phi}(\mathbf{x})^\top \boldsymbol{\Sigma}_w \boldsymbol{\phi}(\mathbf{x}').$$
- **Special case 1 (Bayesian linear line, `image2_05`–`2_07`):** $f(x) = a x + b$ with independent $a \sim \mathcal{N}(0, \sigma_a^2)$, $b \sim \mathcal{N}(0, \sigma_b^2)$ yields $m(x) = 0$ and $k(x, x') = \sigma_a^2 x x' + \sigma_b^2$. (Using $\sigma_a^2, \sigma_b^2$ instead of `image2_05`'s $\alpha, \beta$ avoids colliding with precision $\beta = \sigma_n^{-2}$.)
- **Special case 2 (Isotropic weight prior):** $\boldsymbol{\Sigma}_w = \sigma_w^2 \mathbf{I}_P \implies k(\mathbf{x}, \mathbf{x}') = \sigma_w^2 \boldsymbol{\phi}(\mathbf{x})^\top\boldsymbol{\phi}(\mathbf{x}')$, and the Gram matrix is $\mathbf{K} = \sigma_w^2 \boldsymbol{\Phi}\boldsymbol{\Phi}^\top$ where $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ stacks $\boldsymbol{\phi}(\mathbf{x}_n)^\top$ as rows.

**Equivalence of Bayesian Linear Regression and GP Prediction:** Under noisy likelihood $\mathbf{y} \mid \mathbf{w}, \mathbf{X} \sim \mathcal{N}(\boldsymbol{\Phi}\mathbf{w}, \sigma_n^2\mathbf{I}_N)$, Ch. 09 gives the posterior predictive mean for $f_* = f(\mathbf{x}_*)$:
$$\mu_*(\mathbf{x}_*) = \sigma_n^{-2}\boldsymbol{\phi}_*^\top\mathbf{A}^{-1}\boldsymbol{\Phi}^\top\mathbf{y}, \qquad \mathbf{A} = \sigma_n^{-2}\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \boldsymbol{\Sigma}_w^{-1}.$$
Using the push-through identity $\mathbf{A}^{-1}\boldsymbol{\Phi}^\top = \boldsymbol{\Sigma}_w\boldsymbol{\Phi}^\top(\boldsymbol{\Phi}\boldsymbol{\Sigma}_w\boldsymbol{\Phi}^\top + \sigma_n^2\mathbf{I}_N)^{-1}\sigma_n^2$ (provable by multiplying on the left by $\mathbf{A}$ and on the right by $\mathbf{K} + \sigma_n^2\mathbf{I}_N$):
$$\mu_*(\mathbf{x}_*) = \underbrace{\boldsymbol{\phi}_*^\top \boldsymbol{\Sigma}_w \boldsymbol{\Phi}^\top}_{\mathbf{k}_{*f}}\big(\underbrace{\boldsymbol{\Phi}\boldsymbol{\Sigma}_w\boldsymbol{\Phi}^\top}_{\mathbf{K}} + \sigma_n^2\mathbf{I}_N\big)^{-1}\mathbf{y}.$$
Applying the Woodbury identity to $\boldsymbol{\phi}_*^\top\mathbf{A}^{-1}\boldsymbol{\phi}_*$ gives the exact same latent variance $\sigma_{*,f}^2(\mathbf{x}_*) = k_{**} - \mathbf{k}_{*f}(\mathbf{K}+\sigma_n^2\mathbf{I}_N)^{-1}\mathbf{k}_{f*}$.

**Computational trade-off:** Weight-space inference scales as $\mathcal{O}(NP^2 + P^3)$ (fast when $P \ll N$), whereas function-space GP inference scales as $\mathcal{O}(N^3)$ (exact even when $P = \infty$!).

### 11.1.3 Derivation: Infinite Gaussian Basis Functions $\to$ SE Kernel

Following `MLMI/4F13/02` (`image2_11`–`2_13`, corrected for proper variance scaling), consider $P$ Gaussian radial basis functions centered uniformly on a 1D lattice $c_m = m\,\Delta c$ covering $[-C, C]$ with spacing $\Delta c$:
$$f(x) = \sum_{m=-P/2}^{P/2} w_m \phi_m(x), \qquad \phi_m(x) = \exp\!\left(-\frac{(x - c_m)^2}{2\ell_b^2}\right), \qquad w_m \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}\!\left(0,\; \tau^2 \Delta c\right).$$
*(Note: Scaling the weight **variance** as $\tau^2 \Delta c$ — rather than $1/N$ amplitude scaling in the heuristic `image2_11.png` shorthand — keeps the Riemann sum for $\mathrm{Cov}[f(x), f(x')]$ finite and non-zero as $\Delta c \to 0$.)*

1. **Mean function:** $\mathbb{E}[f(x)] = \sum_m \mathbb{E}[w_m]\phi_m(x) = 0$.
2. **Covariance function:** Using independence $\mathbb{E}[w_m w_{m'}] = \tau^2 \Delta c\,\delta_{mm'}$:
   $$\mathrm{Cov}[f(x), f(x')] = \tau^2 \sum_{m=-P/2}^{P/2} \exp\!\left(-\frac{(x - c_m)^2 + (x' - c_m)^2}{2\ell_b^2}\right)\Delta c.$$
3. **Continuum limit ($P \to \infty$, $\Delta c \to 0$, $C \to \infty$):** The Riemann sum converges to the integral
   $$k(x, x') = \tau^2 \int_{-\infty}^{\infty} \exp\!\left(-\frac{(x - u)^2 + (x' - u)^2}{2\ell_b^2}\right) du.$$
4. **Complete the square in $u$:** Set $\bar{x} = \frac{x + x'}{2}$:
   $$(x - u)^2 + (x' - u)^2 = 2u^2 - 2u(x+x') + x^2 + x'^2 = 2(u - \bar{x})^2 + \frac{(x - x')^2}{2}.$$
   Pull the $u$-independent factor outside and evaluate the Gaussian integral $\int_{-\infty}^\infty e^{-(u-\bar{x})^2/\ell_b^2}\,du = \sqrt{\pi}\,\ell_b$:
   $$k(x, x') = \underbrace{\tau^2 \sqrt{\pi}\,\ell_b}_{\sigma_f^2} \exp\!\left(-\frac{(x - x')^2}{4\ell_b^2}\right) = \sigma_f^2 \exp\!\left(-\frac{(x - x')^2}{2\ell^2}\right),$$
   identifying the effective SE lengthscale $\ell = \sqrt{2}\,\ell_b$ and signal variance $\sigma_f^2 = \tau^2\sqrt{\pi}\ell_b$! (Setting $\ell_b = 1/\sqrt{2}$ recovers $\exp(-(x-x')^2/2)$ from `image2_13.png`.)

### 11.1.4 Noise-Free & Noisy Posterior Predictive Distributions

#### Case A: Noise-Free Observations ($y_n = f(\mathbf{x}_n)$)
Assume zero prior mean $m \equiv 0$ (for a nonzero mean $m(\mathbf{x})$, simply replace $\mathbf{y}$ by $\mathbf{y} - \mathbf{m}_f$ and add $\mathbf{m}_*$ to the predictive mean). From the joint Gaussian prior
$$\begin{pmatrix} \mathbf{f} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix} \mathbf{0} \\ \mathbf{0} \end{pmatrix},\; \begin{pmatrix} \mathbf{K}_{ff} & \mathbf{K}_{f*} \\ \mathbf{K}_{*f} & \mathbf{K}_{**} \end{pmatrix}\right),$$
conditioning on $\mathbf{f}$ via §11.0.3 yields:
$$p(\mathbf{f}_* \mid \mathbf{X}_*, \mathbf{X}, \mathbf{f}) = \mathcal{N}\!\left(\mathbf{K}_{*f}\mathbf{K}_{ff}^{-1}\mathbf{f},\;\; \mathbf{K}_{**} - \mathbf{K}_{*f}\mathbf{K}_{ff}^{-1}\mathbf{K}_{f*}\right).$$
At any training location $\mathbf{x}_* = \mathbf{x}_n$, $\mathbf{k}_{*f}$ is the $n$-th row of $\mathbf{K}_{ff}$, so $\mathbf{k}_{*f}\mathbf{K}_{ff}^{-1} = \mathbf{e}_n^\top$, giving $\mu_*(\mathbf{x}_n) = f_n$ and $\sigma_{*,f}^2(\mathbf{x}_n) = k(\mathbf{x}_n, \mathbf{x}_n) - k(\mathbf{x}_n, \mathbf{x}_n) = 0$: every posterior sample interpolates the data exactly.

#### Case B: Noisy Observations ($y_n = f(\mathbf{x}_n) + \varepsilon_n$, $\varepsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_n^2)$)
Because the observation noise $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2\mathbf{I}_N)$ is independent of the latent function $f$ (and independent across observations $p(\mathbf{y}\mid\mathbf{f}) = \prod_{n=1}^N \mathcal{N}(y_n\mid f_n, \sigma_n^2)$):
$$\mathrm{Cov}[y_i, y_j] = \mathrm{Cov}[f_i, f_j] + \sigma_n^2 \delta_{ij} = (\mathbf{K}_{ff} + \sigma_n^2 \mathbf{I}_N)_{ij}, \qquad \mathrm{Cov}[y_i, f_{*j}] = \mathrm{Cov}[f_i, f_{*j}] = (\mathbf{K}_{f*})_{ij}.$$
Thus the joint distribution of observed $\mathbf{y}$ and **latent** test values $\mathbf{f}_*$ is:
$$\begin{pmatrix} \mathbf{y} \\ \mathbf{f}_* \end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix} \mathbf{0} \\ \mathbf{0} \end{pmatrix},\; \begin{pmatrix} \mathbf{K}_y & \mathbf{K}_{f*} \\ \mathbf{K}_{*f} & \mathbf{K}_{**} \end{pmatrix}\right), \qquad \mathbf{K}_y \equiv \mathbf{K}_{ff} + \sigma_n^2 \mathbf{I}_N.$$
Conditioning on $\mathbf{y}$ gives the **posterior distribution over latent function values $\mathbf{f}_*$**:
$$\begin{aligned}
p(\mathbf{f}_* \mid \mathbf{X}_*, \mathcal{D}) &= \mathcal{N}\!\left(\boldsymbol{\mu}_{*,f},\; \boldsymbol{\Sigma}_{*,f}\right), \\
\boldsymbol{\mu}_{*,f} &= \mathbf{K}_{*f}\mathbf{K}_y^{-1}\mathbf{y} = \mathbf{K}_{*f}\boldsymbol{\alpha}, \qquad \boldsymbol{\alpha} \equiv \mathbf{K}_y^{-1}\mathbf{y}, \\
\boldsymbol{\Sigma}_{*,f} &= \mathbf{K}_{**} - \mathbf{K}_{*f}\mathbf{K}_y^{-1}\mathbf{K}_{f*}.
\end{aligned}$$
For a single test point $\mathbf{x}_*$ with $\mathbf{k}_* = k(\mathbf{X}, \mathbf{x}_*) \in \mathbb{R}^N$:
- **Dual linear representations of the mean** (`MLMI/4F13/02` `image2_02`):
  $$\mu_*(\mathbf{x}_*) = \underbrace{\sum_{n=1}^N \beta_n(\mathbf{x}_*)\, y_n}_{\text{linear smoother in }\mathbf{y}} = \underbrace{\sum_{n=1}^N \alpha_n\, k(\mathbf{x}_*, \mathbf{x}_n)}_{\text{Representer expansion in }k},$$
  where $\boldsymbol{\beta}_*(\mathbf{x}_*) = \mathbf{K}_y^{-1}\mathbf{k}_*$ are input-dependent weights (an equivalent kernel) and $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{y}$ matches **Kernel Ridge Regression (KRR)** (`Ch. 07`) identically with ridge penalty $\lambda = \sigma_n^2 / N$!
- **Variance decomposition** (`image2_03`):
  $$\sigma_{*,f}^2(\mathbf{x}_*) = \underbrace{k(\mathbf{x}_*, \mathbf{x}_*)}_{\text{prior variance}} - \underbrace{\mathbf{k}_*^\top \mathbf{K}_y^{-1}\mathbf{k}_*}_{\text{variance explained by }\mathbf{X}}.$$
  Because $\mathbf{K}_y^{-1} \succ \mathbf{0}$, the subtracted quadratic form is non-negative, so observing data *always* reduces (or leaves unchanged) latent uncertainty. Crucially, **$\sigma_{*,f}^2(\mathbf{x}_*)$ depends only on input locations $\mathbf{X}, \mathbf{x}_*$ and hyperparameters $\boldsymbol{\theta}$, never on observed targets $\mathbf{y}$** (a hallmark of homoscedastic Gaussian likelihoods).

#### Latent vs. Noisy Predictive Distribution (Resolving `E-P0-10`)
To predict a **noisy future observation** $y_* = f_* + \varepsilon_*$ with $\varepsilon_* \sim \mathcal{N}(0, \sigma_n^2)$ independent of $\mathcal{D}$:
$$p(\mathbf{y}_* \mid \mathbf{X}_*, \mathcal{D}) = \mathcal{N}\!\left(\boldsymbol{\mu}_{*,f},\; \boldsymbol{\Sigma}_{*,f} + \sigma_n^2 \mathbf{I}_{N_*}\right), \qquad \sigma_{*,y}^2(\mathbf{x}_*) = \sigma_{*,f}^2(\mathbf{x}_*) + \sigma_n^2.$$
> **Watch out (`E-P0-10` — `4f13-courseworks/gp.py:87-88`):**
> Software APIs differ on whether `predict()` returns latent $\sigma_{*,f}^2$ or noisy $\sigma_{*,y}^2$:
> - `GPy`: `m.predict(Xs)` returns **$\sigma_{*,y}^2$** (noise already included!); `m.predict_noiseless(Xs)` returns **$\sigma_{*,f}^2$**. Upstream `gp.py` calls `m.predict()` and then adds `m.likelihood.variance` a second time, giving $\sigma_{*,f}^2 + 2\sigma_n^2$!
> - `GPyTorch`: `model(Xs)` returns latent **$f_*$** ($\sigma_{*,f}^2$); `likelihood(model(Xs))` returns noisy **$y_*$** ($\sigma_{*,f}^2 + \sigma_n^2$).

---

### Worked Example 11.1 — Exact Noisy & Noise-Free GP Predictive (and the `E-P0-10` Bug)

Let $\mathbf{x} = (-1, 0, 1)^\top$, $\mathbf{y} = (0.5, 1.0, -0.2)^\top$, zero prior mean, SE kernel $k_{\mathrm{SE}}(x, x') = \sigma_f^2 \exp\!\big(-\frac{(x-x')^2}{2\ell^2}\big)$ with $\sigma_f^2 = 1.0$, $\ell = 1.0$, noise variance $\sigma_n^2 = 0.1$ ($\beta = 10$), and test point $x_* = 0.5$.

1. **Gram matrices** ($e^{-0.5} = 0.606531$, $e^{-2} = 0.135335$):
   $$\mathbf{K} = \begin{pmatrix} 1.000000 & 0.606531 & 0.135335 \\ 0.606531 & 1.000000 & 0.606531 \\ 0.135335 & 0.606531 & 1.000000 \end{pmatrix}, \qquad \mathbf{K}_y = \mathbf{K} + 0.1\mathbf{I}_3 = \begin{pmatrix} 1.100000 & 0.606531 & 0.135335 \\ 0.606531 & 1.100000 & 0.606531 \\ 0.135335 & 0.606531 & 1.100000 \end{pmatrix}.$$
2. **Cholesky factor $\mathbf{L}$ ($\mathbf{K}_y = \mathbf{L}\mathbf{L}^\top$):**
   $$\mathbf{L} = \begin{pmatrix} 1.048809 & 0 & 0 \\ 0.578304 & 0.874965 & 0 \\ 0.129037 & 0.607919 & 0.844857 \end{pmatrix}.$$
   Quick check: $L_{11} = \sqrt{1.1} = 1.048809$, $L_{21} = 0.606531/1.048809 = 0.578304$, $L_{22} = \sqrt{1.1 - 0.578304^2} = 0.874965$.
3. **Triangular solves:**
   $$\mathbf{v} = \mathbf{L}^{-1}\mathbf{y} = \begin{pmatrix} 0.476731 \\ 0.827809 \\ -0.905191 \end{pmatrix}, \qquad \boldsymbol{\alpha} = \mathbf{L}^{-\top}\mathbf{v} = \begin{pmatrix} -0.345772 \\ 1.690514 \\ -1.071412 \end{pmatrix}.$$
4. **Cross-covariance and forward solve at $x_* = 0.5$** ($|x_* - x| = [1.5, 0.5, 0.5]$, $e^{-1.125} = 0.324652$, $e^{-0.125} = 0.882497$):
   $$\mathbf{k}_* = \begin{pmatrix} 0.324652 \\ 0.882497 \\ 0.882497 \end{pmatrix}, \qquad \mathbf{w} = \mathbf{L}^{-1}\mathbf{k}_* = \begin{pmatrix} 0.309544 \\ 0.804016 \\ 0.418742 \end{pmatrix}, \qquad \boldsymbol{\beta}_* = \mathbf{K}_y^{-1}\mathbf{k}_* = \begin{pmatrix} -0.082641 \\ 0.574548 \\ 0.495637 \end{pmatrix}.$$
5. **Noisy GP posterior predictive at $x_* = 0.5$:**
   $$\mu_*(0.5) = \mathbf{k}_*^\top\boldsymbol{\alpha} = \boldsymbol{\beta}_*^\top\mathbf{y} = \mathbf{0.434100},$$
   $$\sigma_{*,f}^2(0.5) = 1.0 - \|\mathbf{w}\|_2^2 = 1.0 - (0.309544^2 + 0.804016^2 + 0.418742^2) = \mathbf{0.082395} \quad (\sigma_{*,f} = 0.287046),$$
   $$\sigma_{*,y}^2(0.5) = 0.082395 + 0.1 = \mathbf{0.182395} \quad (\sigma_{*,y} = 0.427078,\; 95\%\text{ PI half-width} = 1.96\sigma_{*,y} = \mathbf{0.837072}).$$
   - **Impact of `E-P0-10` double-counting bug:** Adding $\sigma_n^2 = 0.1$ a second time produces $\sigma_{y,\mathrm{bug}}^2 = 0.282395$ ($\sigma_{y,\mathrm{bug}} = 0.531409$, 95% half-width $1.041561$) — inflating the plotted error bar by a factor of $\sqrt{0.282395/0.182395} = \mathbf{1.244}$ (**+24.4%** too wide!).
   - **Comparison at observed point $x_* = 0.0$:** Noisy GP yields $\mu_*(0) = 0.830949$ (shrunk toward neighboring targets $0.5, -0.2$ instead of interpolating $1.0$), $\sigma_{*,f}^2(0) = 0.080175 < \sigma_n^2$, and $\sigma_{*,y}^2(0) = 0.180175$. By contrast, a **noise-free GP** ($\sigma_n^2 = 0$) has $\boldsymbol{\alpha}_{\mathrm{nf}} = (-0.737755, 2.385967, -1.547318)^\top$, gives $\mu_*(0) = 1.000000$ and $\sigma_{*,f}^2(0) = 0.000000$, and at $x_* = 0.5$ gives $\mu_*(0.5) = 0.500591$ with much tighter $\sigma_{*,f}^2(0.5) = 0.017892$.

---

## `11.2` Kernel Zoo (SE/RBF, ARD, Matérn 3/2 & 5/2, RQ, Periodic, Linear, White) & Sum/Product Closure

### 11.2.1 Structural Properties: Stationarity, Isotropy & Mean-Square Smoothness

- **Stationary:** $k(\mathbf{x}, \mathbf{x}') = k(\mathbf{x} - \mathbf{x}')$ (translation-invariant).
- **Isotropic:** $k(\mathbf{x}, \mathbf{x}') = k(r)$ where $r = \|\mathbf{x} - \mathbf{x}'\|_2$ (translation- and rotation-invariant).
- **Non-stationary:** depends on absolute input locations $\mathbf{x}, \mathbf{x}'$ (e.g., linear, polynomial, NN-GP).
- **Mean-square (MS) differentiability:** A stationary GP with kernel $k(\mathbf{h})$ is $q$-times MS differentiable iff the partial derivative $\partial^{2q} k(\mathbf{h}) / (\partial h_i^q \partial h_j^q)$ exists and is finite at $\mathbf{h} = \mathbf{0}$. Equivalently, by **Bochner's theorem**, a continuous stationary kernel is PSD iff it is the Fourier transform of a non-negative finite spectral measure $S(\boldsymbol{\omega}) \ge 0$:
  $$k(\mathbf{h}) = \int_{\mathbb{R}^D} S(\boldsymbol{\omega})\, e^{i\boldsymbol{\omega}^\top \mathbf{h}}\, d\boldsymbol{\omega}.$$
  Faster high-frequency decay of $S(\boldsymbol{\omega})$ yields smoother GP sample paths.

### 11.2.2 Canonical Kernels

Let $r = \|\mathbf{x} - \mathbf{x}'\|_2 \ge 0$, signal variance $\sigma_f^2 > 0$, lengthscale $\ell > 0$:

| Kernel | Formula $k(\mathbf{x}, \mathbf{x}')$ | Stationarity | Sample-Path Smoothness | Key Hyperparameters |
|---|---|---|---|---|
| **SE / RBF** | $\sigma_f^2 \exp\!\left(-\dfrac{r^2}{2\ell^2}\right)$ | Isotropic | $C^\infty$ (analytic) | $\sigma_f^2, \ell$ |
| **SE-ARD** | $\sigma_f^2 \exp\!\left(-\dfrac{1}{2}\displaystyle\sum_{d=1}^D \dfrac{(x_d - x'_d)^2}{\ell_d^2}\right)$ | Stationary (anisotropic) | $C^\infty$ | $\sigma_f^2, \ell_1,\dots,\ell_D$ |
| **Matérn-$\nu$** | $\sigma_f^2 \dfrac{2^{1-\nu}}{\Gamma(\nu)}\!\left(\dfrac{\sqrt{2\nu}\,r}{\ell}\right)^{\!\nu} K_\nu\!\left(\dfrac{\sqrt{2\nu}\,r}{\ell}\right)$ | Isotropic | $\lceil \nu \rceil - 1$ times MS diff. | $\sigma_f^2, \ell, \nu > 0$ |
| **Matérn-$1/2$ (OU)** | $\sigma_f^2 \exp\!\left(-\dfrac{r}{\ell}\right)$ | Isotropic | Continuous, 0× diff. (Markovian) | $\sigma_f^2, \ell$ |
| **Matérn-$3/2$** | $\sigma_f^2 \left(1 + \dfrac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\dfrac{\sqrt{3}\,r}{\ell}\right)$ | Isotropic | 1× MS differentiable | $\sigma_f^2, \ell$ |
| **Matérn-$5/2$** | $\sigma_f^2 \left(1 + \dfrac{\sqrt{5}\,r}{\ell} + \dfrac{5r^2}{3\ell^2}\right)\exp\!\left(-\dfrac{\sqrt{5}\,r}{\ell}\right)$ | Isotropic | 2× MS differentiable | $\sigma_f^2, \ell$ |
| **Rational Quadratic** | $\sigma_f^2 \left(1 + \dfrac{r^2}{2\alpha_{\mathrm{RQ}}\ell^2}\right)^{\!-\alpha_{\mathrm{RQ}}}$ | Isotropic | $C^\infty$ (multi-scale SE) | $\sigma_f^2, \ell, \alpha_{\mathrm{RQ}} > 0$ |
| **Periodic** (1D) | $\sigma_f^2 \exp\!\left(-\dfrac{2\sin^2\!\big(\pi|x - x'|/p\big)}{\ell^2}\right)$ | Stationary | $C^\infty$, period $p$ | $\sigma_f^2, \ell, p > 0$ |
| **Linear** | $\sigma_b^2 + \sigma_v^2 (\mathbf{x} - \mathbf{c})^\top(\mathbf{x}' - \mathbf{c})$ | Non-stationary | Linear functions | $\sigma_b^2, \sigma_v^2, \mathbf{c}$ |
| **White Noise** | $\sigma_n^2\, \delta_{\mathbf{x}, \mathbf{x}'}$ | Isotropic | Discontinuous i.i.d. | $\sigma_n^2 > 0$ |

> **Watch out (`E-P0-19` — `02_gaussianprocesses.pdf` Eq. (7) & p. 3):**
> `02_gaussianprocesses.pdf` Eq. (7) drops the factor of $2$ (writing $\exp(-r^2/\ell^2)$, which rescales $\ell \mapsto \ell/\sqrt{2}$ relative to `MLMI`/`GPyTorch`/`GPy`), and the accompanying code divides by `lengthscale` instead of `2 * lengthscale**2`. Always use $\exp\!\big(-\frac{r^2}{2\ell^2}\big)$ canonically (`02_NOTATION_AND_ANNOTATIONS.md`). Also note that for `MLMI/4F13/02` `image2_16`–`2_17`, the notebook prose writes `⌊ν - 1⌋` differentiable — for **half-integer** $\nu \in \{1/2, 3/2, 5/2\}$, $\lceil\nu\rceil - 1$ gives $\{0, 1, 2\}$ (matching `image2_17` itself: "once differentiable" for $\nu=3/2$, "twice differentiable" for $\nu=5/2$), whereas $\lfloor \nu - 1 \rfloor$ gives $\{-1, 0, 1\}$ (off by 1 for half-integers!). More generally, a Matérn-$\nu$ GP is $q$-times MS differentiable iff $\nu > q$.

#### Key Kernel Derivations

1. **SE-ARD (Automatic Relevance Determination):** Replacing the scalar $\ell$ with per-dimension lengthscales $\ell_d$ gives $k_{\mathrm{SE\text{-}ARD}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\big(-\frac{1}{2}(\mathbf{x}-\mathbf{x}')^\top \mathbf{M} (\mathbf{x}-\mathbf{x}')\big)$ with $\mathbf{M} = \operatorname{diag}(\ell_1^{-2}, \dots, \ell_D^{-2})$. As $\ell_d \to \infty$, feature $x_d$ contributes zero distance and is effectively pruned by Type-II ML.
2. **Matérn-$\nu$ half-integer simplification:** Setting $z = \sqrt{2\nu}\,r/\ell$ and substituting the $K_\nu$ formulas from §11.0.4:
   - $\nu = \frac{1}{2}$: $\frac{2^{1/2}}{\sqrt{\pi}} z^{1/2} \sqrt{\frac{\pi}{2z}} e^{-z} = e^{-r/\ell}$.
   - $\nu = \frac{3}{2}$: $\frac{2^{-1/2}}{\sqrt{\pi}/2} z^{3/2} \sqrt{\frac{\pi}{2z}} e^{-z}(1 + z^{-1}) = (1 + z)e^{-z}$ with $z = \sqrt{3}r/\ell$.
   - $\nu = \frac{5}{2}$: $\frac{2^{-3/2}}{3\sqrt{\pi}/4} z^{5/2} \sqrt{\frac{\pi}{2z}} e^{-z}(1 + 3z^{-1} + 3z^{-2}) = (1 + z + \frac{z^2}{3})e^{-z}$ with $z = \sqrt{5}r/\ell$.
   - $\nu \to \infty$: The spectral density approaches a Gaussian, recovering $k_{\mathrm{SE}}(r) = \sigma_f^2 \exp(-r^2/(2\ell^2))$. (In physical systems, Matérn-$3/2$ and Matérn-$5/2$ are often preferred over SE because SE's $C^\infty$ assumption is unrealistically smooth.)
3. **Rational Quadratic as a Gamma Scale Mixture of SE Kernels:** Place a Gamma distribution over the inverse squared lengthscale $\tau = \ell^{-2} \sim \mathrm{Gamma}(\alpha_{\mathrm{RQ}}, \beta_{\mathrm{RQ}})$ with shape $\alpha_{\mathrm{RQ}} > 0$ and rate $\beta_{\mathrm{RQ}} = \alpha_{\mathrm{RQ}} \ell_0^2$:
   $$p(\tau) = \frac{\beta_{\mathrm{RQ}}^{\alpha_{\mathrm{RQ}}}}{\Gamma(\alpha_{\mathrm{RQ}})}\tau^{\alpha_{\mathrm{RQ}}-1} e^{-\beta_{\mathrm{RQ}}\tau}.$$
   Integrating $k_{\mathrm{SE}}(r; \tau) = \sigma_f^2 e^{-\tau r^2/2}$ against $p(\tau)$:
   $$k_{\mathrm{RQ}}(r) = \sigma_f^2 \frac{\beta_{\mathrm{RQ}}^{\alpha_{\mathrm{RQ}}}}{\Gamma(\alpha_{\mathrm{RQ}})} \int_0^\infty \tau^{\alpha_{\mathrm{RQ}}-1} \exp\!\left(-\tau\!\left(\beta_{\mathrm{RQ}} + \frac{r^2}{2}\right)\right) d\tau = \sigma_f^2 \left(\frac{\beta_{\mathrm{RQ}}}{\beta_{\mathrm{RQ}} + r^2/2}\right)^{\!\alpha_{\mathrm{RQ}}} = \sigma_f^2 \left(1 + \frac{r^2}{2\alpha_{\mathrm{RQ}}\ell_0^2}\right)^{\!-\alpha_{\mathrm{RQ}}}.$$
   As $\alpha_{\mathrm{RQ}} \to \infty$, $\big(1 + \frac{r^2}{2\alpha_{\mathrm{RQ}}\ell_0^2}\big)^{-\alpha_{\mathrm{RQ}}} \to \exp\!\big(-\frac{r^2}{2\ell_0^2}\big) = k_{\mathrm{SE}}(r)$ since $(1 + u/\alpha)^{-\alpha} \to e^{-u}$.
4. **Periodic Kernel via 2D Circle Embedding (MacKay, 1998):** Map 1D input $x$ onto a circle of radius $1$ with period $p$: $\mathbf{u}(x) = \big(\cos\frac{2\pi x}{p},\; \sin\frac{2\pi x}{p}\big)^\top$. Applying the SE kernel in $\mathbf{u}$-space:
   $$\|\mathbf{u}(x) - \mathbf{u}(x')\|_2^2 = \left(\cos\theta - \cos\theta'\right)^2 + \left(\sin\theta - \sin\theta'\right)^2 = 2 - 2\cos(\theta - \theta') = 4\sin^2\!\left(\frac{\theta - \theta'}{2}\right),$$
   where $\theta = 2\pi x / p$. Substituting into $\sigma_f^2 \exp\!\big(-\|\mathbf{u}(x)-\mathbf{u}(x')\|_2^2 / (2\ell^2)\big)$ yields
   $$k_{\mathrm{Per}}(x, x') = \sigma_f^2 \exp\!\left(-\frac{2\sin^2\!\big(\pi|x - x'|/p\big)}{\ell^2}\right).$$
   *(Fixes `MLMI/4F13/02` `image2_18.png`: restores period $p$ and balances parentheses.)* Note that `scipy.spatial.distance.cdist` already returns Euclidean distance $d = |x - x'|$, so passing $\sqrt{d}$ is a bug (corrected between the 2020 and 2024 editions of `mlphysical/notes/02_gaussianprocesses.pdf`).

### 11.2.3 Kernel Closure Rules & Composite Design

If $k_1, k_2$ are valid PSD kernels on $\mathcal{X}$, $c > 0$, $g : \mathcal{X} \to \mathbb{R}$ is any scalar function, and $\boldsymbol{\psi} : \mathcal{X} \to \mathcal{X}'$ is any warping map, then each of the following is also a valid PSD kernel:

1. **Positive scaling:** $k = c\,k_1$ ($\mathbf{c}^\top(c\mathbf{K}_1)\mathbf{c} = c\,\mathbf{c}^\top\mathbf{K}_1\mathbf{c} \ge 0$).
2. **Sum (additive structure):** $k = k_1 + k_2$. Probabilistically, if $f_1 \sim \mathcal{GP}(0, k_1)$ and $f_2 \sim \mathcal{GP}(0, k_2)$ are independent, then $f = f_1 + f_2 \sim \mathcal{GP}(0, k_1 + k_2)$. Adding kernels acts like a **logical OR** — points are correlated if *either* component matches (e.g., `SE-ARD + SE-ARD` in `4f13` CW1 captures a slow global trend plus a fast local residual).
3. **Product (interaction / modulation):** $k = k_1 \cdot k_2$. The Gram matrix is the **Hadamard (Schur) product** $\mathbf{K} = \mathbf{K}_1 \odot \mathbf{K}_2$. *Proof (Schur Product Theorem):* Factor $\mathbf{K}_1 = \sum_{r=1}^N \lambda_r \mathbf{u}_r \mathbf{u}_r^\top$ with $\lambda_r \ge 0$. For any $\mathbf{c} \in \mathbb{R}^N$,
   $$\mathbf{c}^\top(\mathbf{K}_1 \odot \mathbf{K}_2)\mathbf{c} = \sum_{r=1}^N \lambda_r \underbrace{(\mathbf{c} \odot \mathbf{u}_r)^\top \mathbf{K}_2 (\mathbf{c} \odot \mathbf{u}_r)}_{\ge 0} \ge 0.$$
   Multiplying kernels acts like a **logical AND** — e.g., the **Locally Periodic** kernel $k_{\mathrm{Per}} \times k_{\mathrm{SE}}$ (`4f13` CW1) models oscillations whose amplitude/phase drift smoothly over the SE lengthscale.
4. **Input warping:** $k(\mathbf{x}, \mathbf{x}') = k_1(\boldsymbol{\psi}(\mathbf{x}), \boldsymbol{\psi}(\mathbf{x}'))$ (used above to derive $k_{\mathrm{Per}}$).
5. **Output rescaling:** $k(\mathbf{x}, \mathbf{x}') = g(\mathbf{x})\,k_1(\mathbf{x}, \mathbf{x}')\,g(\mathbf{x}')$, because $\mathbf{c}^\top(\mathbf{D}_g\mathbf{K}_1\mathbf{D}_g)\mathbf{c} = (\mathbf{D}_g\mathbf{c})^\top\mathbf{K}_1(\mathbf{D}_g\mathbf{c}) \ge 0$ (e.g., polynomial growth of variance).
6. **Linear operators:** If $\mathcal{L}_{\mathbf{x}}$ is a linear operator (e.g., derivative $\partial/\partial x_d$ or definite integral $\int \cdot\,dx$), then $\mathrm{Cov}[\mathcal{L}f(\mathbf{x}), f(\mathbf{x}')] = \mathcal{L}_{\mathbf{x}} k(\mathbf{x}, \mathbf{x}')$ and $\mathrm{Cov}[\mathcal{L}f(\mathbf{x}), \mathcal{L}f(\mathbf{x}')] = \mathcal{L}_{\mathbf{x}}\mathcal{L}_{\mathbf{x}'} k(\mathbf{x}, \mathbf{x}')$ (basis for derivative-informed GPs and Bayesian Quadrature in `Ch. 23`).

---

### Worked Example 11.2 — Kernel Zoo Values, RQ $\to$ SE Limit & Schur Product PSD Check

Fix $\sigma_f^2 = 1.0$, $\ell = 1.0$, and period $p = 2.0$. Evaluating each kernel across distances $r \in \{0.0, 0.5, 1.0, 2.0\}$:

| $r$ | SE | Matérn-$1/2$ | Matérn-$3/2$ | Matérn-$5/2$ | RQ ($\alpha_{\mathrm{RQ}}=1$) | RQ ($\alpha_{\mathrm{RQ}}=10$) | Per ($p=2$) | Per $\times$ SE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.0` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `0.5` | `0.882497` | `0.606531` | `0.784888` | `0.828649` | `0.888889` | `0.883181` | `0.367879` | `0.324652` |
| `1.0` | `0.606531` | `0.367879` | `0.483358` | `0.523994` | `0.666667` | `0.613913` | `0.135335` | `0.082085` |
| `2.0` | `0.135335` | `0.135335` | `0.139731` | `0.138660` | `0.333333` | `0.161506` | `1.000000` | `0.135335` |

Observe three structural signatures:
1. **Smoothness ordering near $r=0$:** At $r=0.5$, Matérn-$1/2$ drops sharply (`0.606531`, cusp at $r=0$) $\to$ Matérn-$3/2$ (`0.784888`) $\to$ Matérn-$5/2$ (`0.828649`) $\to$ SE (`0.882497`, flat quadratic top).
2. **RQ heavy tail & SE limit:** At $r=2.0$, RQ($\alpha_{\mathrm{RQ}}=1$) retains correlation `0.333333` vs. SE's `0.135335`. At $r=1.0$: RQ($\alpha_{\mathrm{RQ}}=100$) $= 0.60728678$, RQ($\alpha_{\mathrm{RQ}}=1000$) $= 0.60660646$, converging monotonically to SE $= 0.60653066$.
3. **Locally periodic decay & PSD check:** On $X = [0.0, 0.5, 1.5]$, Cholesky factorization succeeds with strictly positive diagonals for every base and composite matrix:
   - $\mathbf{K}_{\mathrm{Per}}$: $\min_i L_{ii} = 0.929873$, $\ln|\mathbf{K}_{\mathrm{Per}}| = -0.290827$
   - $\mathbf{K}_{\mathrm{SE}}$: $\min_i L_{ii} = 0.470318$, $\ln|\mathbf{K}_{\mathrm{SE}}| = -2.348960$
   - $\mathbf{K}_{\mathrm{Per}} + \mathbf{K}_{\mathrm{SE}}$: $\min_i L_{ii} = 1.103757$, $\ln|\mathbf{K}_{\mathrm{Per}} + \mathbf{K}_{\mathrm{SE}}| = 1.410496$
   - $\mathbf{K}_{\mathrm{Per}} \odot \mathbf{K}_{\mathrm{SE}}$: $\min_i L_{ii} = 0.945833$, $\ln|\mathbf{K}_{\mathrm{Per}} \odot \mathbf{K}_{\mathrm{SE}}| = -0.127874$.

---

## `11.3` Type-II ML Log Marginal Likelihood (3-Term Cholesky Decomposition, Jitter & Triangular Solves)

### 11.3.1 Marginal Likelihood & the 3-Term Occam's Razor Decomposition

Let $\boldsymbol{\theta}$ collect all kernel hyperparameters (e.g., $\sigma_f^2, \ell, p$) plus the likelihood noise variance $\sigma_n^2$. Rather than optimizing the infinitely many latent values $\mathbf{f}$ directly, **Type-II Maximum Likelihood** (empirical Bayes) marginalizes out $\mathbf{f}$ analytically and maximizes the **marginal likelihood** (evidence):
$$p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = \int p(\mathbf{y} \mid \mathbf{f}, \sigma_n^2)\, p(\mathbf{f} \mid \mathbf{X}, \boldsymbol{\theta})\, d\mathbf{f}.$$
*(Fixes `E-P0-19`: `practical-gaussian-processes.pdf` p. 1 Eq. (1) and `gaussianprocess-notebook.ipynb` Cell 21 erroneously write $d\boldsymbol{\theta}$ instead of $d\mathbf{f}$, omit $\ln$ before the integral, and misplace the parenthesis inside $k(\mathbf{X}, \mathbf{X} + \beta^{-1}\mathbf{I})$.)*

Because $\mathbf{f} \mid \mathbf{X}, \boldsymbol{\theta} \sim \mathcal{N}(\mathbf{m}, \mathbf{K}_{ff})$ and $\mathbf{y} \mid \mathbf{f} \sim \mathcal{N}(\mathbf{f}, \sigma_n^2\mathbf{I}_N)$, the sum $\mathbf{y} = \mathbf{f} + \boldsymbol{\varepsilon}$ is a linear combination of independent Gaussians, so $\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta} \sim \mathcal{N}(\mathbf{m}, \mathbf{K}_y)$ with $\mathbf{K}_y = \mathbf{K}_{ff} + \sigma_n^2\mathbf{I}_N$. Taking the natural logarithm (with residual $\mathbf{r} = \mathbf{y} - \mathbf{m}$; for zero mean, $\mathbf{r} = \mathbf{y}$) yields the **3-term GP Log Marginal Likelihood (LML)** (`MLMI/4F13/02` `image2_04`, `4f13/gp.py:298-301`):
$$\ln p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = \underbrace{-\frac{1}{2}\mathbf{r}^\top \mathbf{K}_y^{-1} \mathbf{r}}_{\text{Data fit}} \;-\; \underbrace{\frac{1}{2}\ln|\mathbf{K}_y|}_{\text{Complexity penalty}} \;-\; \underbrace{\frac{N}{2}\ln(2\pi)}_{\text{Constant}}.$$
Because $\ln(\cdot)$ is strictly increasing, maximizing $\ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$ is equivalent to maximizing $p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$, or minimizing the **negative log marginal likelihood (NLL)** $\mathrm{NLL}(\boldsymbol{\theta}) = -\ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$:
- **Data fit ($-\frac{1}{2}\mathbf{r}^\top\mathbf{K}_y^{-1}\mathbf{r} \le 0$):** rewards models that explain the observations. As $\ell \to 0$, $\mathbf{K}_y \to (\sigma_f^2 + \sigma_n^2)\mathbf{I}_N$ fits any data arbitrarily closely (small Mahalanobis distance), pushing data fit up toward its noise-floor ceiling.
- **Complexity penalty ($-\frac{1}{2}\ln|\mathbf{K}_y|$):** measures the log-volume of plausible datasets generated by the prior (since $\mathbf{K}_y$ is the prior covariance of $\mathbf{y}$). Small $\ell$ makes $\mathbf{K}_y$ nearly diagonal with all eigenvalues near $\sigma_f^2 + \sigma_n^2$, maximizing $|\mathbf{K}_y|$ and heavily penalizing complexity. Large $\ell$ makes $\mathbf{K}_y$ nearly rank-1, shrinking $|\mathbf{K}_y|$ (so $-\frac{1}{2}\ln|\mathbf{K}_y|$ becomes positive and large), enforcing **automatic Bayesian Occam's Razor** (`Ch. 09`).
- **Constant ($-\frac{N}{2}\ln 2\pi$):** independent of $\boldsymbol{\theta}$, required when comparing LML values across datasets of different sizes.

> **Multimodality & multi-start optimization:** Unlike KRR at fixed $\ell$, the GP LML is generally **non-convex** in $\boldsymbol{\theta}$. Distinct local optima correspond to genuinely different physical interpretations — e.g., (i) short $\ell$ + tiny $\sigma_n^2$ (complex signal, low noise) vs. (ii) long $\ell$ + large $\sigma_n^2$ (simple trend, high noise). Practical workflows (`4f13` CW1) always perform **multi-start `L-BFGS-B` or `Adam`** from randomized log-normal initializations $\ell_d = \exp(z_d)$, $\sigma_f = \exp(z')$ ($z \sim \mathcal{N}(0, 1)$).

### 11.3.2 Analytical Hyperparameter Gradients

Using the standard matrix calculus identities $\frac{\partial \mathbf{K}_y^{-1}}{\partial \theta_j} = -\mathbf{K}_y^{-1}\frac{\partial \mathbf{K}_y}{\partial \theta_j}\mathbf{K}_y^{-1}$ and $\frac{\partial \ln|\mathbf{K}_y|}{\partial \theta_j} = \mathrm{tr}\!\left(\mathbf{K}_y^{-1}\frac{\partial \mathbf{K}_y}{\partial \theta_j}\right)$:
$$\begin{aligned}
\frac{\partial}{\partial \theta_j}\ln p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) &= \frac{1}{2}\mathbf{r}^\top \mathbf{K}_y^{-1}\frac{\partial \mathbf{K}_y}{\partial \theta_j}\mathbf{K}_y^{-1}\mathbf{r} - \frac{1}{2}\mathrm{tr}\!\left(\mathbf{K}_y^{-1}\frac{\partial \mathbf{K}_y}{\partial \theta_j}\right) \\
&= \frac{1}{2}\mathrm{tr}\!\left(\!\left(\boldsymbol{\alpha}\boldsymbol{\alpha}^\top - \mathbf{K}_y^{-1}\right)\frac{\partial \mathbf{K}_y}{\partial \theta_j}\right), \qquad \boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{r}.
\end{aligned}$$
Once $\mathbf{L}$ is factored ($\mathcal{O}(N^3)$), each extra partial derivative costs only $\mathcal{O}(N^2)$ (given $\mathbf{K}_y^{-1}$ computed once via triangular solves). For the SE kernel:
$$\frac{\partial K_{ij}}{\partial \ell} = K_{ij}\frac{\|\mathbf{x}_i - \mathbf{x}_j\|_2^2}{\ell^3}, \qquad \frac{\partial K_{ij}}{\partial \sigma_f^2} = \frac{K_{ij}}{\sigma_f^2}, \qquad \frac{\partial (\mathbf{K}_y)_{ij}}{\partial \sigma_n^2} = \delta_{ij}.$$
To enforce positivity ($\sigma_f, \ell_d, \sigma_n > 0$) during unconstrained gradient optimization, parameterize $\tilde{\theta}_j = \ln \theta_j$ so $\frac{\partial \mathrm{LML}}{\partial \ln \theta_j} = \theta_j \frac{\partial \mathrm{LML}}{\partial \theta_j}$ (or use `softplus` in `GPyTorch`).

### 11.3.3 Algorithm 11.1 — Numerically Stable Cholesky GP Inference & LML

```text
Inputs:  X (N x D), y (N), X_* (N_* x D), kernel k(.,.; theta), noise variance sigma_n^2, base jitter eps_0 = 1e-6
1. Build K = k(X, X) and K_y = K + sigma_n^2 * I_N.
2. Cholesky with adaptive jitter:
     for eps in [0, eps_0, 10*eps_0, 100*eps_0, ...]:
         try: L = cholesky(K_y + eps * I_N); break
3. Triangular solves (NO explicit matrix inversion!):
     v     = solve_triangular(L,   r, lower=True)        # L v = r = y - m(X)
     alpha = solve_triangular(L.T, v, lower=False)       # L^T alpha = v
4. 3-term LML:
     data_fit   = -0.5 * (v @ v)                         # equals -0.5 * (r @ alpha)
     complexity =  sum(log(diag(L)))                     # = 0.5 * log|K_y|  [fixes E-P0-19]
     constant   = -0.5 * N * log(2 * pi)
     LML        = data_fit - complexity + constant
5. Predictive distribution at X_* (K_*f = k(X_*, X), k_** = diag(k(X_*, X_*))):
     mu_f   = m(X_*) + K_*f @ alpha
     W      = solve_triangular(L, K_*f.T, lower=True)    # shape (N, N_*)
     var_f  = maximum(k_** - sum(W**2, axis=0), 0.0)     # latent variance sigma_{*,f}^2
     var_y  = var_f + sigma_n^2                          # noisy variance  sigma_{*,y}^2  [fixes E-P0-10]
```

**Why jitter works:** When $N$ is large and $\ell$ is long relative to point spacing, $K$ has eigenvalues below machine epsilon ($\sim 10^{-16}\lambda_{\max}$), causing `cholesky` to fail with a `LinAlgError` even though the exact matrix is PSD. Adding a tiny diagonal jitter $\epsilon_J \mathbf{I}_N$ lifts all eigenvalues by $\epsilon_J$ without noticeably altering the posterior; moreover, the $-\frac{1}{2}\ln|\mathbf{K}_y|$ term penalizes unnecessarily large diagonal variance.

---

### Worked Example 11.3 — 3-Term LML Occam's Razor, Gradient Check & `E-P0-19` `logdet` Bug

Let $\mathbf{x} = (-2.0, -0.5, 0.5, 2.0)^\top$, $\mathbf{y} = (-0.9, -0.45, 0.45, 0.9)^\top$ (nearly linear data!), zero mean, SE kernel with $\sigma_f^2 = 1.0$, $\sigma_n^2 = 0.05$, and constant term $-\frac{4}{2}\ln(2\pi) = -3.675754$.

| Lengthscale $\ell$ | Data Fit ($-\frac{1}{2}\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y}$) | $-\text{Complexity}$ ($-\frac{1}{2}\ln|\mathbf{K}_y|$) | Total LML (nats) | True $\ln|\mathbf{K}_y| = 2\sum\ln L_{ii}$ | Buggy `2*sum(L_ii)` (`E-P0-19`) |
|---:|---:|---:|---:|---:|---:|
| `0.2` (over-complex) | `-0.964286` | `-0.097580` | `-4.737621` | `+0.195161` | `+8.197561` |
| `0.5` | `-0.983581` | `-0.089090` | `-4.748426` | — | — |
| `1.0` | `-0.890597` | `+0.238795` | `-4.327557` | `-0.477590` | `+7.560937` |
| `1.5` | `-0.940169` | `+0.914685` | `-3.701237` | — | — |
| `2.0` | `-1.235791` | `+1.465887` | `-3.445658` | `-2.931774` | `+5.740979` |
| `2.5` (best here) | `-1.617860` | `+1.850251` | **`-3.443363`** | — | — |
| `5.0` (under-fit) | `-3.637960` | `+2.775228` | `-4.538485` | `-5.550457` | `+4.413281` |

*Key insight:* Moving from $\ell = 1.0$ to $\ell = 2.5$ makes the data fit *worse* (from `-0.890597` to `-1.617860`), yet the Occam's Razor complexity bonus jumps from `+0.238795` to `+1.850251`, increasing total LML by **+0.884 nats** (a Bayes factor of $e^{0.884} \approx 2.42$). At $\ell = 5.0$, the kernel is too rigid and the data-fit penalty dominates (`-3.637960`). Meanwhile, omitting `\ln` (`2 * sum(L_ii)`) produces completely wrong values and even flips the sign from negative to positive!

**Analytical gradient verification at $(\sigma_f^2 = 1.0, \ell = 1.0, \sigma_n^2 = 0.05)$** ($\boldsymbol{\alpha} = (-0.705471, -0.568164, 0.568164, 0.705471)^\top$, $\operatorname{diag}(\mathbf{K}_y^{-1}) = (1.089770, 1.684633, 1.684633, 1.089770)^\top$):

| Parameter $\theta_j$ | Analytical $\partial\mathrm{LML}/\partial\theta_j$ | Central FD ($h = 10^{-6}$) | Abs. Error | Log-Space $\partial\mathrm{LML}/\partial\ln\theta_j$ |
|---|---:|---:|---:|---:|
| $\ell$ | `+1.35378616` | `+1.35378616` | `1.03e-10` | `+1.35378616` |
| $\sigma_f^2$ | `-1.01170734` | `-1.01170734` | `4.94e-10` | `-1.01170734` |
| $\sigma_n^2$ | `-1.95390391` | `-1.95390391` | `1.19e-10` | `-0.09769520` |

As expected from the table above, $\partial\mathrm{LML}/\partial\ell > 0$ at $\ell = 1.0$, pushing $\ell$ upward toward the optimum near $\ell \approx 2.3$–$2.5$.

---

## `11.4` Sparse Approximate GPs: Inducing Points $\mathbf{Z} \in \mathbb{R}^{M \times D}$, Nyström & Titsias (2009) ELBO ($\mathcal{O}(NM^2)$)

### 11.4.1 The $\mathcal{O}(N^3)$ Bottleneck & Inducing Variables

Exact GP training requires $\mathcal{O}(N^3)$ time and $\mathcal{O}(N^2)$ memory (e.g., $N = 10^5$ requires $80$ GB just to store $\mathbf{K}$ in `float64`). **Inducing-point approximations** (Quiñonero-Candela & Rasmussen, 2005; Snelson & Ghahramani, 2006) introduce $M \ll N$ pseudo-inputs $\mathbf{Z} \in \mathbb{R}^{M \times D}$ with corresponding latent function values $\mathbf{u} = f(\mathbf{Z}) \in \mathbb{R}^M$ that act as an approximate sufficient statistic for $\mathbf{f} = f(\mathbf{X}) \in \mathbb{R}^N$.

By GP marginal consistency, the augmented zero-mean joint prior is:
$$p(\mathbf{f}, \mathbf{u}) = \mathcal{N}\!\left(\begin{pmatrix} \mathbf{0} \\ \mathbf{0} \end{pmatrix},\; \begin{pmatrix} \mathbf{K}_{ff} & \mathbf{K}_{fu} \\ \mathbf{K}_{uf} & \mathbf{K}_{uu} \end{pmatrix}\right),$$
*(Fixes `E-P0-19`: `practical-gaussian-processes.pdf` p. 4 writes $[f, \mu_u]^\top$ instead of $[\mathbf{m}_f, \mathbf{m}_u]^\top$ or $[\mathbf{0}, \mathbf{0}]^\top$.)* Factoring $p(\mathbf{f}, \mathbf{u}) = p(\mathbf{f} \mid \mathbf{u})\,p(\mathbf{u})$ gives:
$$p(\mathbf{u}) = \mathcal{N}(\mathbf{0}, \mathbf{K}_{uu}), \qquad p(\mathbf{f} \mid \mathbf{u}) = \mathcal{N}\!\left(\mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{u},\;\; \widetilde{\mathbf{K}}\right),$$
where we define the **Nyström low-rank approximation** and its PSD residual:
$$\mathbf{Q}_{ff} \equiv \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{K}_{uf} \quad (\operatorname{rank} \le M), \qquad \widetilde{\mathbf{K}} \equiv \mathbf{K}_{ff} - \mathbf{Q}_{ff} \succeq \mathbf{0}.$$
*Quick comparison of classic sparse GP families:*
- **SoR / DTC (Deterministic Training Conditional):** ignores $\widetilde{\mathbf{K}}$ completely, replacing $\mathbf{K}_{ff}$ with $\mathbf{Q}_{ff}$; yields $\ln\mathcal{N}(\mathbf{y}\mid\mathbf{0}, \mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N)$, which is **not** a lower bound and can overfit $\mathbf{Z}$ and underestimate predictive variance.
- **FITC (Fully Independent Training Conditional):** keeps only the diagonal $\operatorname{diag}(\widetilde{\mathbf{K}})$, giving $\mathbf{K}_{ff}^{\mathrm{FITC}} = \mathbf{Q}_{ff} + \operatorname{diag}(\widetilde{\mathbf{K}})$; exact marginal variances but can still overfit $\mathbf{Z}$ severely (collapsing noise $\sigma_n^2 \to 0$).
- **VFE (Titsias, 2009):** optimizes a **true variational lower bound** on the exact GP LML — optimizing $\mathbf{Z}$ strictly improves the approximation to the exact GP posterior without overfitting!

### 11.4.2 Rigorous Derivation of Titsias (2009) Collapsed Variational ELBO

Because $\mathbf{y}$ depends only on $\mathbf{f}$, we have $p(\mathbf{y}, \mathbf{f}, \mathbf{u}) = p(\mathbf{y}\mid\mathbf{f})\,p(\mathbf{f}\mid\mathbf{u})\,p(\mathbf{u})$. Introducing a structured variational posterior $q(\mathbf{f}, \mathbf{u}) = p(\mathbf{f}\mid\mathbf{u})\,q(\mathbf{u})$ — which mirrors the exact factorization $p(\mathbf{f}, \mathbf{u}\mid\mathbf{y}) = p(\mathbf{f}\mid\mathbf{u}, \mathbf{y})\,p(\mathbf{u}\mid\mathbf{y})$ under the sufficient-statistic approximation $p(\mathbf{f}\mid\mathbf{u},\mathbf{y}) \approx p(\mathbf{f}\mid\mathbf{u})$ — and applying **Jensen's inequality** (§11.0.5):
$$\begin{aligned}
\ln p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) &= \ln \iint p(\mathbf{y}\mid\mathbf{f})\,p(\mathbf{f}\mid\mathbf{u})\,p(\mathbf{u})\,d\mathbf{f}\,d\mathbf{u} \\
&= \ln \iint q(\mathbf{f}, \mathbf{u})\,\frac{p(\mathbf{y}\mid\mathbf{f})\,p(\mathbf{f}\mid\mathbf{u})\,p(\mathbf{u})}{p(\mathbf{f}\mid\mathbf{u})\,q(\mathbf{u})}\,d\mathbf{f}\,d\mathbf{u} \\
&\ge \iint p(\mathbf{f}\mid\mathbf{u})\,q(\mathbf{u})\,\ln \frac{p(\mathbf{y}\mid\mathbf{f})\,p(\mathbf{u})}{q(\mathbf{u})}\,d\mathbf{f}\,d\mathbf{u} \\
&= \int q(\mathbf{u})\!\left[\int p(\mathbf{f}\mid\mathbf{u})\,\ln p(\mathbf{y}\mid\mathbf{f})\,d\mathbf{f}\right]\!d\mathbf{u} - D_{\mathrm{KL}}\!\left(q(\mathbf{u}) \,\|\, p(\mathbf{u})\right).
\end{aligned}$$
*(Fixes all `E-P0-19` p. 5 errors: removes duplicated $p(\mathbf{y}\mid\mathbf{f})$, cancels $p(\mathbf{f}\mid\mathbf{u})$ properly, and retains the outer $\int q(\mathbf{u})\,d\mathbf{u}$ integral!)*

**Step 1 — Evaluate the inner expectation over $p(\mathbf{f}\mid\mathbf{u})$:** For Gaussian likelihood $p(\mathbf{y}\mid\mathbf{f}) = \mathcal{N}(\mathbf{y}\mid\mathbf{f}, \sigma_n^2\mathbf{I}_N)$, let $\boldsymbol{\mu}_{f\mid u} = \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{u}$. Using $\mathbb{E}[(\mathbf{y}-\mathbf{f})^\top(\mathbf{y}-\mathbf{f})] = \|\mathbf{y} - \boldsymbol{\mu}_{f\mid u}\|_2^2 + \mathrm{tr}(\mathrm{Cov}[\mathbf{f}\mid\mathbf{u}])$:
$$\int p(\mathbf{f}\mid\mathbf{u})\,\ln p(\mathbf{y}\mid\mathbf{f})\,d\mathbf{f} = \ln \mathcal{N}\!\left(\mathbf{y} \mid \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{u},\; \sigma_n^2\mathbf{I}_N\right) - \frac{1}{2\sigma_n^2}\mathrm{tr}\!\left(\widetilde{\mathbf{K}}\right).$$
Notice that the trace term $-\frac{1}{2\sigma_n^2}\mathrm{tr}(\widetilde{\mathbf{K}}) \le 0$ is **independent of $\mathbf{u}$**!

**Step 2 — Analytically maximize over $q(\mathbf{u})$ (collapsing $q(\mathbf{u})$):** Substitute Step 1 into the ELBO:
$$\mathcal{L}_{\mathrm{VFE}}(q, \mathbf{Z}, \boldsymbol{\theta}) = \int q(\mathbf{u})\,\ln \frac{\mathcal{N}(\mathbf{y} \mid \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{u},\, \sigma_n^2\mathbf{I}_N)\, p(\mathbf{u})}{q(\mathbf{u})}\,d\mathbf{u} - \frac{1}{2\sigma_n^2}\mathrm{tr}(\widetilde{\mathbf{K}}).$$
By Gibbs' inequality ($D_{\mathrm{KL}}(q \| q^*) \ge 0$), the unique maximizer $q^*(\mathbf{u})$ is proportional to the numerator:
$$q^*(\mathbf{u}) \propto \mathcal{N}\!\left(\mathbf{y} \mid \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{u},\, \sigma_n^2\mathbf{I}_N\right) \mathcal{N}(\mathbf{u} \mid \mathbf{0}, \mathbf{K}_{uu}) = \mathcal{N}\!\left(\mathbf{u} \mid \mathbf{m}_u^*, \mathbf{S}_u^*\right),$$
whose natural parameters combine immediately to give (with $\boldsymbol{\Sigma} \equiv \mathbf{K}_{uu} + \sigma_n^{-2}\mathbf{K}_{uf}\mathbf{K}_{fu} \in \mathbb{R}^{M\times M}$):
$$\mathbf{m}_u^* = \sigma_n^{-2}\mathbf{K}_{uu}\boldsymbol{\Sigma}^{-1}\mathbf{K}_{uf}\mathbf{y}, \qquad \mathbf{S}_u^* = \mathbf{K}_{uu}\boldsymbol{\Sigma}^{-1}\mathbf{K}_{uu}.$$
The normalizing constant of the numerator is simply the marginal $\int \mathcal{N}(\mathbf{y} \mid \mathbf{K}_{fu}\mathbf{K}_{uu}^{-1}\mathbf{u}, \sigma_n^2\mathbf{I}_N)\,\mathcal{N}(\mathbf{u}\mid\mathbf{0}, \mathbf{K}_{uu})\,d\mathbf{u} = \mathcal{N}(\mathbf{y}\mid\mathbf{0}, \mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N)$! Substituting $q^*(\mathbf{u})$ therefore yields **Titsias's collapsed VFE bound**:
$$\boxed{\mathcal{L}_{\mathrm{VFE}}(\mathbf{Z}, \boldsymbol{\theta}) = \ln \mathcal{N}\!\left(\mathbf{y} \mid \mathbf{0},\; \mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N\right) - \frac{1}{2\sigma_n^2}\mathrm{tr}\!\left(\mathbf{K}_{ff} - \mathbf{Q}_{ff}\right) \;\le\; \ln p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}).}$$

**Three crucial properties:**
1. **Exactness at $\mathbf{Z} = \mathbf{X}$:** When $M = N$ and $\mathbf{Z} = \mathbf{X}$, $\mathbf{Q}_{ff} = \mathbf{K}_{ff}$, so $\widetilde{\mathbf{K}} = \mathbf{0}$, the trace penalty vanishes, and $\mathcal{L}_{\mathrm{VFE}}(\mathbf{X}, \boldsymbol{\theta}) = \ln p(\mathbf{y}\mid\mathbf{X}, \boldsymbol{\theta})$ **identically**.
2. **Non-overfitting regularization on $\mathbf{Z}$:** Unlike DTC (which can *exceed* the exact LML!), the trace penalty $-\frac{1}{2\sigma_n^2}\mathrm{tr}(\widetilde{\mathbf{K}})$ measures the average unexplained prior variance across training inputs, pushing $\mathbf{Z}$ to cover the data support and driving $\mathcal{L}_{\mathrm{VFE}}$ monotonically toward the exact LML as inducing points are added.
3. **True gap:** $\ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta}) - \mathcal{L}_{\mathrm{VFE}}(\mathbf{Z},\boldsymbol{\theta}) = D_{\mathrm{KL}}\big(p(\mathbf{f}\mid\mathbf{u},\boldsymbol{\theta})q^*(\mathbf{u}) \,\|\, p(\mathbf{f},\mathbf{u}\mid\mathbf{y},\boldsymbol{\theta})\big) \ge 0$.

### 11.4.3 Whitened $\mathcal{O}(NM^2 + M^3)$ Cholesky Formulation (Fixing `E-P0-20`)

Never form the $N \times N$ matrix $\mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N$! Factor $\mathbf{K}_{uu} + \epsilon_J\mathbf{I}_M = \mathbf{L}_u\mathbf{L}_u^\top$ ($\mathcal{O}(M^3)$), and define the **whitened cross-feature matrix** and $M \times M$ SPD matrix $\mathbf{B}$:
$$\mathbf{A} \equiv \mathbf{L}_u^{-1}\mathbf{K}_{uf} \in \mathbb{R}^{M \times N} \quad (\text{so } \mathbf{Q}_{ff} = \mathbf{A}^\top\mathbf{A}), \qquad \mathbf{B} \equiv \mathbf{I}_M + \frac{1}{\sigma_n^2}\mathbf{A}\mathbf{A}^\top = \mathbf{L}_B\mathbf{L}_B^\top \in \mathbb{R}^{M \times M}.$$
Note that forming $\mathbf{A}\mathbf{A}^\top$ costs **$\mathcal{O}(NM^2)$** and factoring $\mathbf{B}$ costs $\mathcal{O}(M^3)$. Applying the Matrix Determinant Lemma and Woodbury identity (§11.0.3) with $\mathbf{D} = \sigma_n^2\mathbf{I}_N$, $\mathbf{U} = \mathbf{A}^\top$, $\mathbf{C} = \mathbf{I}_M$, $\mathbf{V} = \mathbf{A}$:
- $\ln|\mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N| = N\ln\sigma_n^2 + \ln|\mathbf{B}| = N\ln\sigma_n^2 + 2\sum_{m=1}^M \ln (\mathbf{L}_B)_{mm}$.
- Letting $\mathbf{c} \equiv \mathbf{L}_B^{-1}\!\left(\sigma_n^{-1}\mathbf{A}\mathbf{y}\right) \in \mathbb{R}^M$:
  $$\mathbf{y}^\top(\mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N)^{-1}\mathbf{y} = \frac{1}{\sigma_n^2}\!\left(\mathbf{y}^\top\mathbf{y} - \|\mathbf{c}\|_2^2\right).$$
- $\mathrm{tr}(\widetilde{\mathbf{K}}) = \sum_{n=1}^N k(\mathbf{x}_n, \mathbf{x}_n) - \|\mathbf{A}\|_F^2$ (computed in $\mathcal{O}(NM)$ without forming $\mathbf{K}_{ff}$ or $\mathbf{Q}_{ff}$!).
- **Latent predictive distribution at $\mathbf{x}_*$** (integrating $p(f_*\mid\mathbf{u})q^*(\mathbf{u})$): Let $\mathbf{a}_* = \mathbf{L}_u^{-1}\mathbf{k}_{u*} \in \mathbb{R}^M$ and $\mathbf{b}_* = \mathbf{L}_B^{-1}\mathbf{a}_* \in \mathbb{R}^M$. Then:
  $$\mu_*^{\mathrm{VFE}}(\mathbf{x}_*) = \frac{1}{\sigma_n}\,\mathbf{b}_*^\top\mathbf{c}, \qquad \sigma_{*,f}^{2,\mathrm{VFE}}(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \|\mathbf{a}_*\|_2^2 + \|\mathbf{b}_*\|_2^2.$$
  *(For noisy targets $y_*$, add $\sigma_n^2$.)* Check equivalence with the unwhitened formula:
  $$\mu_*^{\mathrm{VFE}} = \frac{1}{\sigma_n^2}\mathbf{k}_{*u}\boldsymbol{\Sigma}^{-1}\mathbf{K}_{uf}\mathbf{y}, \qquad \sigma_{*,f}^{2,\mathrm{VFE}} = k_{**} - \mathbf{k}_{*u}\mathbf{K}_{uu}^{-1}\mathbf{k}_{u*} + \mathbf{k}_{*u}\boldsymbol{\Sigma}^{-1}\mathbf{k}_{u*}.$$

> **Watch out (`E-P0-20` — `02-02-practical-gaussian-processes.ipynb` Cell 30):**
> Upstream `sparse_gp()` commits **four** simultaneous bugs: (1) mixes unwhitened $\mathbf{K}_{uu}$ with whitened $\mathbf{A}\mathbf{A}^\top$ inside `Kuu + AAT/noise_var` (dimensionally inconsistent; must be `I + AAT/noise_var` in whitened form or `Kuu + Kuf@Kfu/noise_var` in unwhitened form); (2) double-inverts $\mathbf{K}_{uu}$ via nested `solve(Kuu + ..., solve(Kuu, ...))`; (3) omits the `1/noise_var` factor on the predictive mean; and (4) returns the $N \times N$ covariance matrix while its docstring claims `"variance"`.

**Bridge to Stochastic VI (SVGP — Hensman et al., 2013):** Because Titsias's optimal $q^*(\mathbf{u})$ depends on the full vector $\mathbf{y}$, evaluating $\mathcal{L}_{\mathrm{VFE}}$ still visits all $N$ points per step ($\mathcal{O}(NM^2)$). Keeping $q(\mathbf{u}) = \mathcal{N}(\mathbf{m}_u, \mathbf{S}_u)$ as **explicit variational parameters** (parameterizing $\mathbf{S}_u = \mathbf{L}_S\mathbf{L}_S^\top$) breaks the coupling across data points:
$$\mathcal{L}_{\mathrm{SVGP}} = \sum_{n=1}^N \mathbb{E}_{q(f_n)}\!\left[\ln p(y_n \mid f_n)\right] - D_{\mathrm{KL}}\!\left(q(\mathbf{u}) \,\|\, p(\mathbf{u})\right),$$
allowing unbiased **minibatch SGD** in $\mathcal{O}(BM^2 + M^3)$ per step (with batch size $B \ll N$) and seamless support for **non-Gaussian likelihoods** (classification, Poisson, heteroscedastic noise) — directly powering `GPyTorch`'s `VariationalStrategy` + `VariationalELBO`.

---

### Worked Example 11.4 — Exact vs. DTC vs. Titsias Collapsed VFE

Reusing the $N = 4$ dataset from Worked Example 11.3 ($\mathbf{x} = (-2, -0.5, 0.5, 2)^\top$, $\mathbf{y} = (-0.9, -0.45, 0.45, 0.9)^\top$, $\sigma_f^2 = 1.0, \ell = 1.0, \sigma_n^2 = 0.05$), where the exact GP gives $\ln p(\mathbf{y}\mid\mathbf{X}) = -4.327557$ and at $x_* = 0.0$: $\mu_* = 0.000000$, $\sigma_{*,f}^2 = 0.052029$.

| Approximation | Inducing Points $\mathbf{Z}$ | $\mathrm{tr}(\widetilde{\mathbf{K}})$ | $\ln\mathcal{N}(\mathbf{y}\mid\mathbf{0}, \mathbf{Q}_{ff}+\sigma_n^2\mathbf{I})$ (DTC) | Trace Penalty ($-\frac{\mathrm{tr}(\widetilde{\mathbf{K}})}{2\sigma_n^2}$) | Titsias $\mathcal{L}_{\mathrm{VFE}}$ | Gap ($\text{Exact} - \mathcal{L}_{\mathrm{VFE}}$) | $\sigma_{*,f}^2(0.0)$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Exact GP | — | `0` | — | `0` | **`-4.327557`** | `0` | `0.052029` |
| Sparse ($M=2$, well-placed) | `[-1.0, 1.0]` | `1.610575` | **`-3.618189`** | `-16.105748` | **`-19.723937`** | `+15.396380` | `0.371354` |
| Sparse ($M=2$, poorly placed) | `[3.0, 4.0]` | `3.543688` | `-11.284016` | `-35.436879` | **`-46.720895`** | `+42.393338` | — |
| Sparse ($M=4$, full) | `X` | `4.00e-10` | `-4.327557` | `-4.00e-09` | **`-4.327557`** | `3.80e-09` | `0.052029` |

*Key observations:*
1. At $\mathbf{Z} = [-1.0, 1.0]$, **DTC** (`-3.618189`) **overestimates** the exact LML (`-4.327557`) by `+0.709368` nats! Titsias's trace penalty (`-16.105748`) enforces a valid lower bound (`-19.723937 <= -4.327557`).
2. Moving $\mathbf{Z}$ away from the data to `[3.0, 4.0]` blows up $\mathrm{tr}(\widetilde{\mathbf{K}})$ from `1.610575` to `3.543688` and drops $\mathcal{L}_{\mathrm{VFE}}$ to `-46.720895`, showing why gradient ascent on $\mathcal{L}_{\mathrm{VFE}}$ pulls inducing points onto the data.
3. Setting $\mathbf{Z} = \mathbf{X}$ drives $\mathrm{tr}(\widetilde{\mathbf{K}}) = 4\times 10^{-10}$ (equal to $N \cdot \epsilon_J$ with $\epsilon_J = 10^{-10}$ jitter) and recovers both the exact LML and exact predictive variance to `< 4e-9`.

*FLOPs & memory scaling ($N = 10{,}000$, $M = 100$):* Exact Cholesky requires $N^3/3 \approx 3.333\times 10^{11}$ FLOPs and `800.0 MB` for $\mathbf{K}_{ff}$ (`float64`), whereas sparse VFE requires $NM^2 + M^3/3 \approx 1.003\times 10^8$ FLOPs and `8.0 MB` for $\mathbf{K}_{uf}$ — a **$3{,}322\times$ FLOPs speedup** and **$100\times$ memory reduction**.

---

## `11.5` Infinite-Width Neural Networks: NN-GP Kernel & Empirical NTK Bridge

### 11.5.1 Neal (1996) & the Infinite-Width NN-GP Limit

Consider a single-hidden-layer fully connected neural network with width $H$, input $\mathbf{x} \in \mathbb{R}^D$, nonlinearity $g(\cdot)$ (e.g., $\tanh$, $\mathrm{erf}$, or $\mathrm{ReLU}$), and **NTK / Neal width-scaled parameterization**:
$$f_{\boldsymbol{\theta}}(\mathbf{x}) = \sigma_b c + \frac{\sigma_w}{\sqrt{H}}\sum_{h=1}^H v_h\, g\!\left(\mathbf{u}_h^\top \mathbf{x} + b_h\right),$$
where $c, v_h, b_h, (\mathbf{u}_h)_d \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ (equivalently, output weights $\tilde{v}_h = \frac{\sigma_w}{\sqrt{H}} v_h \sim \mathcal{N}(0, \sigma_w^2 / H)$).

*Why $1/\sqrt{H}$ scaling is mandatory (`E-P0-29`):* Without $1/\sqrt{H}$, the output variance grows linearly with width as $\mathcal{O}(H) \to \infty$ (`comp0171` `7. GPs and NNs.ipynb` Cell 15 omits this factor!). With $1/\sqrt{H}$:
1. **Mean:** $\mathbb{E}[f(\mathbf{x})] = \sigma_b\mathbb{E}[c] + \frac{\sigma_w}{\sqrt{H}}\sum_{h=1}^H \mathbb{E}[v_h]\,\mathbb{E}[g(\mathbf{u}_h^\top\mathbf{x} + b_h)] = 0$.
2. **Covariance:** Define $T_h(\mathbf{x}, \mathbf{x}') \equiv v_h^2\, g(\mathbf{u}_h^\top\mathbf{x}+b_h)\,g(\mathbf{u}_h^\top\mathbf{x}'+b_h)$. Since the $H$ hidden units are **i.i.d.** and cross-terms $h \ne h'$ have $\mathbb{E}[v_h v_{h'}] = 0$:
   $$k_{\mathrm{NNGP}}(\mathbf{x}, \mathbf{x}') = \mathrm{Cov}[f(\mathbf{x}), f(\mathbf{x}')] = \sigma_b^2 + \frac{\sigma_w^2}{H}\sum_{h=1}^H \mathbb{E}[T_h(\mathbf{x}, \mathbf{x}')] = \sigma_b^2 + \sigma_w^2\,\mathbb{E}_{\mathbf{u}, b}\!\left[g(\mathbf{u}^\top\mathbf{x} + b)\,g(\mathbf{u}^\top\mathbf{x}' + b)\right].$$
3. **Multivariate CLT as $H \to \infty$:** For any finite input set $\mathbf{X} = [\mathbf{x}_1,\dots,\mathbf{x}_N]^\top$, the vector $\mathbf{f}(\mathbf{X}) = \sigma_b c\mathbf{1}_N + \frac{\sigma_w}{\sqrt{H}}\sum_{h=1}^H v_h \mathbf{g}_h$ is a scaled sum of $H$ i.i.d. zero-mean random vectors with finite covariance. By the **Multivariate Central Limit Theorem**, as $H \to \infty$, $\mathbf{f}(\mathbf{X})$ converges in distribution to $\mathcal{N}(\mathbf{0}, \mathbf{K}_{\mathrm{NNGP}})$ — i.e., $f \to \mathcal{GP}(0, k_{\mathrm{NNGP}})$! (For finite $H$, the output has heavier-than-Gaussian tails, but as $H \to \infty$ the prior is **exact GP**.)

**Deep recursive propagation (Lee et al., 2018; `comp0171` `week-9-gp` p. 8):** In an $L$-layer MLP with pre-activations $z_i^{(l)}(\mathbf{x}) = \sigma_b b_i^{(l)} + \frac{\sigma_w}{\sqrt{H_l}}\sum_{j=1}^{H_l} W_{ij}^{(l)}\, g(z_j^{(l-1)}(\mathbf{x}))$, taking widths $H_1, \dots, H_{L-1} \to \infty$ sequentially gives a GP at every layer with recursive kernel:
$$K^{(0)}(\mathbf{x}, \mathbf{x}') = \sigma_b^2 + \frac{\sigma_w^2}{D}\mathbf{x}^\top\mathbf{x}', \qquad K^{(l)}(\mathbf{x}, \mathbf{x}') = \sigma_b^2 + \sigma_w^2\,\mathbb{E}_{(z, z') \sim \mathcal{N}(\mathbf{0}, \mathbf{K}^{(l-1)}_{\mathbf{x},\mathbf{x}'})}\!\left[g(z)\,g(z')\right].$$

**Closed-form Cho & Saul (2009) ReLU Arc-Cosine Kernels:** When $g(z) = \max(0, z)$ (ReLU) and zero bias in the hidden layer ($b_h = 0$, or absorb a constant `1` into augmented $\tilde{\mathbf{x}} = [\mathbf{x}; 1]$), let $\rho = \cos\theta = \frac{\mathbf{x}^\top\mathbf{x}'}{\|\mathbf{x}\|_2\|\mathbf{x}'\|_2}$ with $\theta \in [0, \pi]$. Then:
$$J_0(\theta) \equiv \mathbb{E}_{\mathbf{u}}\!\left[\mathbf{1}_{\mathbf{u}^\top\mathbf{x}>0}\,\mathbf{1}_{\mathbf{u}^\top\mathbf{x}'>0}\right] = \frac{\pi - \theta}{2\pi},$$
$$J_1(\theta) \equiv \frac{\mathbb{E}_{\mathbf{u}}\!\left[\mathrm{ReLU}(\mathbf{u}^\top\mathbf{x})\,\mathrm{ReLU}(\mathbf{u}^\top\mathbf{x}')\right]}{\|\mathbf{x}\|_2\|\mathbf{x}'\|_2} = \frac{\sin\theta + (\pi - \theta)\cos\theta}{2\pi},$$
so the 1-hidden-layer ReLU NN-GP kernel is exact:
$$k_{\mathrm{NNGP}}^{\mathrm{ReLU}}(\mathbf{x}, \mathbf{x}') = \sigma_b^2 + \sigma_w^2\,\|\mathbf{x}\|_2\|\mathbf{x}'\|_2\,\frac{\sin\theta + (\pi - \theta)\cos\theta}{2\pi}.$$
*(Remark: `comp0171` `week-9-gp` p. 10 raises the crucial conceptual caveat: the NN-GP limit corresponds to **Bayesian inference keeping hidden features random and fixed** — it misses representation learning of hierarchical features in finite-width deep networks trained with SGD.)*

### 11.5.2 Neural Tangent Kernel (NTK) & Gradient-Flow Dynamics

The NN-GP describes random initialization (equivalently, training only the **last layer** while keeping hidden layers frozen). What happens when we train **all parameters** $\boldsymbol{\theta} \in \mathbb{R}^P$ by continuous-time gradient descent (gradient flow) on squared loss $\mathcal{L}_{\mathrm{MSE}}(\boldsymbol{\theta}) = \frac{1}{2}\sum_{n=1}^N (f_{\boldsymbol{\theta}}(\mathbf{x}_n) - y_n)^2$?

1. **ODE of network outputs:** By the chain rule, $\dot{\boldsymbol{\theta}}_t = -\eta\,\nabla_{\boldsymbol{\theta}}\mathbf{f}_t^\top (\mathbf{f}_t - \mathbf{y})$, so:
   $$\frac{d\mathbf{f}_t}{dt} = \nabla_{\boldsymbol{\theta}}\mathbf{f}_t\,\dot{\boldsymbol{\theta}}_t = -\eta\,\widehat{\boldsymbol{\Theta}}_t\,(\mathbf{f}_t - \mathbf{y}),$$
   where the **empirical Neural Tangent Kernel (NTK)** at parameter state $\boldsymbol{\theta}$ is the inner product of parameter gradients (a $P$-dimensional feature map $\boldsymbol{\phi}_{\mathrm{NTK}}(\mathbf{x}) = \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})$):
   $$\widehat{\Theta}(\mathbf{x}, \mathbf{x}'; \boldsymbol{\theta}) \equiv \left\langle \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}),\; \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}') \right\rangle = \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})^\top \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}').$$
2. **Lazy training / infinite-width limit (Jacot et al., 2018):** Under NTK parameterization ($1/\sqrt{H}$ scaling), as $H \to \infty$:
   - At initialization, $\widehat{\Theta}(\mathbf{x}, \mathbf{x}'; \boldsymbol{\theta}_0) \xrightarrow{P} \Theta_\infty(\mathbf{x}, \mathbf{x}')$ (**deterministic**, independent of the random draw $\boldsymbol{\theta}_0$).
   - During training, the kernel stays **frozen**: $\sup_t \|\widehat{\boldsymbol{\Theta}}_t - \boldsymbol{\Theta}_\infty\|_F \to 0$.
   - The ODE becomes **linear** with exact closed-form test trajectory as $t \to \infty$:
     $$\mathbf{f}_\infty(\mathbf{X}_*) = \mathbf{f}_0(\mathbf{X}_*) + \boldsymbol{\Theta}_{*f}\boldsymbol{\Theta}_{ff}^{-1}\left(\mathbf{y} - \mathbf{f}_0(\mathbf{X})\right).$$
   Because $\mathbf{f}_0 \sim \mathcal{GP}(0, k_{\mathrm{NNGP}})$, an ensemble of infinitely wide gradient-flow-trained networks converges to a GP whose **mean** matches kernel regression with $\Theta_\infty$ (and whose **covariance** combines $\Theta_\infty$ and $k_{\mathrm{NNGP}}$, collapsing to the standard GP posterior only with zero-mean linearized training or $\sigma_n^2$-regularized ridge).
3. **Analytical 1-hidden-layer ReLU NTK** (bias-free hidden layer $b_h = 0$): Summing the expected squared-norm contributions of output bias $c$, output weights $v_h$, and input weights $\mathbf{u}_h$:
   $$\begin{aligned}
   \Theta_\infty^{\mathrm{ReLU}}(\mathbf{x}, \mathbf{x}') &= \underbrace{\sigma_b^2}_{\nabla_c} + \underbrace{\sigma_w^2\,\|\mathbf{x}\|_2\|\mathbf{x}'\|_2 J_1(\theta)}_{\nabla_{\mathbf{v}}} + \underbrace{\sigma_w^2\,(\mathbf{x}^\top\mathbf{x}')\,J_0(\theta)}_{\nabla_{\mathbf{U}}} \\
   &= k_{\mathrm{NNGP}}^{\mathrm{ReLU}}(\mathbf{x}, \mathbf{x}') + \sigma_w^2\,(\mathbf{x}^\top\mathbf{x}')\,\frac{\pi - \theta}{2\pi}.
   \end{aligned}$$
   *(Notice the strict decomposition $\Theta_\infty = k_{\mathrm{NNGP}} + \text{hidden-layer tangent term}$.)*

| Property | NN-GP (Bayesian / last-layer) | NTK (full-network gradient flow) |
|---|---|---|
| Parameters trained | Last layer $v_h, c$ only (or exact Bayes posterior) | All layers $\boldsymbol{\theta} = (c, \mathbf{v}, \mathbf{U})$ |
| Kernel definition | $\mathbb{E}_{\boldsymbol{\theta}_0}[f_{\boldsymbol{\theta}_0}(\mathbf{x}) f_{\boldsymbol{\theta}_0}(\mathbf{x}')]$ | $\mathbb{E}_{\boldsymbol{\theta}_0}[\nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}_0}(\mathbf{x})^\top \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}_0}(\mathbf{x}')]$ |
| Infinite-width limit | Exact GP prior over functions | Deterministic frozen kernel $\Theta_\infty$; linear ODE |
| Practical caveat | Misses feature learning | Misses finite-width feature learning ("lazy regime") |

> **Watch out (`E-P0-29` — `comp0171/7. GPs and NNs.ipynb` Cell 27):**
> Upstream `make_ntk_features` computes the Monte Carlo NTK by **averaging parameter gradients across $S$ random networks *before* taking the dot product**:
> $$\widehat{\Theta}_{\mathrm{bug}}(\mathbf{x}, \mathbf{x}') = \left(\frac{1}{S}\sum_{s=1}^S \nabla_{\boldsymbol{\theta}} f_s(\mathbf{x})\right)^{\!\top}\!\left(\frac{1}{S}\sum_{s=1}^S \nabla_{\boldsymbol{\theta}} f_s(\mathbf{x}')\right) \xrightarrow{S\to\infty} \mathbb{E}[\nabla f(\mathbf{x})]^\top \mathbb{E}[\nabla f(\mathbf{x}')].$$
> By contrast, the **true** Monte Carlo NTK **averages the inner products**:
> $$\widehat{\Theta}_{\mathrm{true}}(\mathbf{x}, \mathbf{x}') = \frac{1}{S}\sum_{s=1}^S \left(\nabla_{\boldsymbol{\theta}} f_s(\mathbf{x})^\top \nabla_{\boldsymbol{\theta}} f_s(\mathbf{x}')\right).$$
> For zero-mean gradients (e.g., $\tanh$ or weights $\mathbf{u}_h$), $\mathbb{E}[\nabla f] = \mathbf{0}$, so the buggy estimator collapses toward $\sigma_b^2$! Even worse, for ReLU, $\mathbb{E}[\nabla_{v_h} f] = \frac{\sigma_w}{\sqrt{H}}\mathbb{E}[\mathrm{ReLU}(\mathbf{u}_h^\top\mathbf{x})] = \frac{\sigma_w\|\mathbf{x}\|_2}{\sqrt{2\pi H}}$ is non-zero yet **completely independent of the angle $\theta$**, so $\widehat{\Theta}_{\mathrm{bug}} \to \sigma_b^2 + \frac{\sigma_w^2}{2\pi}\|\mathbf{x}\|_2\|\mathbf{x}'\|_2$ — losing all directional similarity!

---

### Worked Example 11.5 — ReLU NN-GP, Analytical NTK & the `E-P0-29` Bug

Take two unit-norm 2D inputs separated by angle $\theta = \pi/3$ ($60^\circ$): $\mathbf{x}_a = (1, 0)^\top$ and $\mathbf{x}_b = (1/2, \sqrt{3}/2)^\top$, with $\sigma_w = 1.0$, $\sigma_b = 0.5$ ($\sigma_b^2 = 0.25$), and bias-free hidden ReLU layer.

1. **Angular functions:**
   - At $\theta = 0$: $J_0(0) = \frac{1}{2}$, $J_1(0) = \frac{1}{2}$.
   - At $\theta = \pi/3$: $J_0(\pi/3) = \frac{2\pi/3}{2\pi} = \frac{1}{3}$, $J_1(\pi/3) = \frac{\sqrt{3}/2 + (2\pi/3)(1/2)}{2\pi} = \frac{\sqrt{3}}{4\pi} + \frac{1}{6} = 0.304499$.
2. **Exact analytical kernels:**
   - $k_{\mathrm{NNGP}}(\mathbf{x}_a, \mathbf{x}_a) = 0.25 + 0.5 = \mathbf{0.750000}$
   - $k_{\mathrm{NNGP}}(\mathbf{x}_a, \mathbf{x}_b) = 0.25 + \frac{\sqrt{3}}{4\pi} + \frac{1}{6} = \mathbf{0.554499}$
   - $\Theta_\infty(\mathbf{x}_a, \mathbf{x}_a) = 0.750000 + 1.0 \cdot \frac{1}{2} = \mathbf{1.250000}$
   - $\Theta_\infty(\mathbf{x}_a, \mathbf{x}_b) = 0.554499 + 0.5 \cdot \frac{1}{3} = \mathbf{0.721166}$
3. **Monte Carlo verification ($H = 200$, $S = 400$ random networks, `random.Random(42)`):**

| Estimator | $(\mathbf{x}_a, \mathbf{x}_a)$ | $(\mathbf{x}_a, \mathbf{x}_b)$ | Agreement with Exact |
|---|---:|---:|---|
| Exact NN-GP $k_{\mathrm{NNGP}}$ | `0.750000` | `0.554499` | Exact reference |
| MC NN-GP ($H=200, S=400$) | `0.833302` | `0.615139` | Within MC SE ($\propto 1/\sqrt{S}$) |
| Exact NTK $\Theta_\infty$ | `1.250000` | `0.721166` | Exact reference |
| **Fixed MC NTK** (avg inner products) | **`1.248259`** | **`0.720829`** | Error `< 0.002`! |
| **Buggy MC NTK (`E-P0-29`)** (avg grads first) | **`0.412231`** | **`0.410717`** | Collapses to $\sigma_b^2 + \frac{\sigma_w^2}{2\pi} \approx \mathbf{0.409155}$! |

Notice how cleanly the fixed NTK matches exact theory even at moderate $H = 200, S = 400$, while the buggy estimator produces virtually identical values for $\theta = 0$ and $\theta = 60^\circ$, destroying the kernel geometry!

---

## Companion Lab `L13` — Modernized `GPyTorch` GP Regression, Cholesky LML & NTK

> **Modernized Stack (`E-P1-01`):** Python 3.12 with `numpy`, `scipy`, `torch`, `gpytorch`, `jax`, and `matplotlib` — **zero legacy `GPy`**. External datasets `cw1a.mat` and `cw1e.mat` (from `4f13-courseworks`) are replaced by deterministic synthetic fallback generators when absent.
>
> **Environment Tag:** All third-party runtime blocks below are **`[RUNTIME UNVERIFIED — offline VM]`** (syntax/AST-checked via `ast.parse` and `py_compile`, and core mathematics independently verified in pure Python 3.12 stdlib in §11.1–§11.5).

### Lab Overview & Guided Milestones
Complete **Milestones 1–4** in order before consulting the separate **Verification Checks & Reference SOLUTIONS** subsection below.

#### Milestone 1 — Exact Cholesky GP & Pure-`jnp` `jax.grad` LML (Fixes `E-P0-19`, `E-P0-20`)
- **Objective:** Implement stable NumPy/SciPy kernels (`rbf_kernel`, `white_kernel`, `periodic_kernel`, `linear_kernel`) and Cholesky GP prediction (`solve_triangular` + adaptive jitter), plus a pure-`jax.numpy` `log_marginal_likelihood(x, y, raw_theta)` differentiated with `jax.grad(..., argnums=2)` (NO `scipy.spatial.distance.cdist` inside `jax.grad`!).
- **Expected Shapes:** `X: (N, D)`, `y: (N,)`, `X_star: (N_*, D)`, `K: (N, N)`, `K_star: (N_*, N)`, `mu_f: (N_*,)`, `var_f: (N_*,)`, `raw_theta: (3,)` storing `[log_sf2, log_ell, log_sn2]`.
- **Hints:** Use `jnp.sum((x1[:, None, :] - x2[None, :, :])**2, axis=-1)` for differentiable squared distances. Use `x2 is None`, never `x2 == None`. Include the canonical factor `2.0 * ell**2`.

```python
# [RUNTIME UNVERIFIED — offline VM]  — Milestone 1 Starter
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
import jax
import jax.numpy as jnp

def rbf_kernel(x1: np.ndarray, x2: np.ndarray | None,
               var_f: float, lengthscale: float) -> np.ndarray:
    """Canonical SE kernel: var_f * exp(-||x - x'||^2 / (2 * ell^2))."""
    d2 = cdist(x1, x1 if x2 is None else x2, metric="sqeuclidean")
    # TODO: return var_f * exp(-d2 / (2 * lengthscale**2)) (unindented!)
    raise NotImplementedError("Complete rbf_kernel")

def white_kernel(x1: np.ndarray, x2: np.ndarray | None,
                 var_n: float) -> np.ndarray:
    """White noise kernel with tuple shape in np.zeros((N1, N2))."""
    # TODO: handle x2 is None vs x2 is not None
    raise NotImplementedError("Complete white_kernel")

def cholesky_gp_predict(X: np.ndarray, y: np.ndarray, X_star: np.ndarray,
                        kernel_fn, noise_var: float, jitter: float = 1e-6):
    """Return (mu_f, var_f, var_y, lml_terms) without explicit inverse."""
    # TODO: build K_y, factor L, solve v and alpha, compute 3-term LML and predictive
    raise NotImplementedError("Complete cholesky_gp_predict")

def jax_sq_dists(x1: jnp.ndarray, x2: jnp.ndarray) -> jnp.ndarray:
    """Pure-JAX squared Euclidean distance matrix, shape (N1, N2)."""
    diff = x1[:, None, :] - x2[None, :, :]
    return jnp.sum(diff * diff, axis=-1)

def jax_nll(X: jnp.ndarray, y: jnp.ndarray, raw_theta: jnp.ndarray) -> jnp.ndarray:
    """Negative LML parameterized in log-space [log_sf2, log_ell, log_sn2]."""
    # TODO: compute K_y with jnp.exp(raw_theta), cholesky, slogdet/2*sum(log(diag)), return NLL
    raise NotImplementedError("Complete jax_nll")
```

#### Milestone 2 — `GPyTorch` `ExactGP` Composite Kernels, 3-Term LML & Fixed Error Bars (Fixes `E-P0-10`, `E-P1-01`)
- **Objective:** Replace `4f13-courseworks`'s `GPy` models with `gpytorch.models.ExactGP` on synthetic `cw1a`-like 1D data (modulated periodicity) and `cw1e`-like 2D data (sum of two anisotropic lengthscales). Implement:
  1. Composite `ScaleKernel(PeriodicKernel() * RBFKernel())` (1D) and multi-start `ScaleKernel(RBFKernel(ard_num_dims=2)) + ScaleKernel(RBFKernel(ard_num_dims=2))` (2D) with log-normal restarts.
  2. Explicit 3-term Cholesky LML bar-chart decomposition (`data_fit`, `-complexity`, `constant`).
  3. **Fixed predictive interval helper** clearly distinguishing latent `f_* = model(Xs)` ($\sigma_{*,f}^2$) from noisy `y_* = likelihood(model(Xs))` ($\sigma_{*,f}^2 + \sigma_n^2$) — zero double-counting!
- **Expected Shapes:** 1D `train_x: (N, 1)`, `train_y: (N,)`, `test_x: (400, 1)`; 2D `train_x: (N, 2)`, `grid_x: (101*101, 2)`.
- **Hints:** In `GPyTorch`, remember `ExactMarginalLogLikelihood` returns the LML **divided by $N$**! Multiply `mll(output, train_y).item() * N` when comparing against your unnormalized 3-term Cholesky LML!

```python
# [RUNTIME UNVERIFIED — offline VM]  — Milestone 2 Starter
import torch
import gpytorch

def make_synthetic_cw1(seed: int = 0):
    """Fallback synthetic datasets mimicking 1D cw1a and 2D cw1e."""
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-4.0, 4.0, 60, dtype=torch.float64).unsqueeze(-1)
    y1 = (torch.sin(2.0 * torch.pi * x1[:, 0] / 1.5) * torch.exp(-0.08 * x1[:, 0]**2)
          + 0.1 * torch.randn(60, generator=g, dtype=torch.float64))
    gx = torch.linspace(-2.0, 2.0, 9, dtype=torch.float64)
    g1, g2 = torch.meshgrid(gx, gx, indexing="ij")
    x2 = torch.stack([g1.ravel(), g2.ravel()], dim=-1)  # (81, 2)
    y2 = (torch.sin(2.0 * x2[:, 0]) + 0.5 * torch.cos(0.7 * x2[:, 1])
          + 0.08 * torch.randn(x2.shape[0], generator=g, dtype=torch.float64))
    return (x1, y1), (x2, y2)

class CompositeExactGP(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, covar_module):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = covar_module

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )

def predict_latent_and_noisy(model, likelihood, Xs):
    """Return (mu, var_f, var_y) without double-counting noise variance."""
    # TODO: use model.eval(), likelihood.eval(), torch.no_grad(), gpytorch.settings.fast_pred_var(False)
    raise NotImplementedError("Complete predict_latent_and_noisy")
```

#### Milestone 3 — Fixed Whitened Titsias Collapsed Sparse GP & `GPyTorch` `VariationalGP` (Fixes `E-P0-20`)
- **Objective:** Implement the exact whitened Cholesky Titsias (2009) collapsed VFE ELBO and predictive distribution (`O(NM^2 + M^3)`), verifying `L_VFE <= L_exact` and exact equality at `Z = X`. Also wrap a scalable minibatch `gpytorch.models.ApproximateGP` using `VariationalStrategy(..., learn_inducing_locations=True)` and `VariationalELBO`.
- **Expected Shapes:** `X: (N, D)`, `Z: (M, D)`, `A: (M, N)`, `B: (M, M)`, `c: (M,)`, `mu_vfe: (N_*,)`, `var_f_vfe: (N_*,)`.
- **Hints:** Compute `tr_k_tilde = np.sum(diag_kff) - np.sum(A * A)` without allocating an `(N, N)` matrix. In `GPyTorch`, set `num_data=train_y.numel()` in `VariationalELBO`.

```python
# [RUNTIME UNVERIFIED — offline VM]  — Milestone 3 Starter
def titsias_sparse_gp(X: np.ndarray, y: np.ndarray, Z: np.ndarray,
                      X_star: np.ndarray, kernel_fn, noise_var: float,
                      jitter: float = 1e-8):
    """Return (mu_f, var_f, elbo, trace_penalty) via whitened Cholesky."""
    # TODO: factor Kuu -> L_u; A = L_u^-1 Kuf; B = I_M + A A^T / noise_var -> L_B
    raise NotImplementedError("Complete titsias_sparse_gp")
```

#### Milestone 4 — Width-Scaled (`1/sqrt(H)`) Empirical NN-GP & Fixed Monte Carlo NTK (Fixes `E-P0-29`)
- **Objective:** Build a width-scaled `WidthScaledMLP(D, H, sigma_w, sigma_b, act)` with explicit `1 / math.sqrt(H)` output scaling, compute the empirical NN-GP kernel, compute the **fixed** empirical NTK averaging inner products across `S` random draws, and verify against the exact Cho & Saul ReLU arc-cosine kernels (`§11.5`).
- **Expected Shapes:** `X: (N, D)`, `K_nngp: (N, N)`, `Theta_ntk: (N, N)`.
- **Hints:** For each sample network `s`, build its Jacobian matrix `J_s` of shape `(N, P)` where row `i` is `parameters_to_vector(autograd.grad(f_s(x_i), params))`; then `Theta_s = J_s @ J_s.T` has shape `(N, N)`, and you average `Theta_s` over `s = 1..S`!

```python
# [RUNTIME UNVERIFIED — offline VM]  — Milestone 4 Starter
def empirical_ntk_mc(X: torch.Tensor, H: int, S: int,
                     sigma_w: float = 1.0, sigma_b: float = 0.5) -> torch.Tensor:
    """Fixed MC NTK: average J_s @ J_s.T across S networks (shape N x N)."""
    # TODO: NEVER average J_s before multiplying J_s @ J_s.T!
    raise NotImplementedError("Complete empirical_ntk_mc")
```

---

### Verification Checks & Reference SOLUTIONS (Lab `L13`)

> Try completing Milestones 1–4 yourself first before inspecting the reference implementations below.

```python
# [RUNTIME UNVERIFIED — offline VM]  — Complete Reference Solutions & Verification Suite (L13)
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
import jax
import jax.numpy as jnp
import torch
import torch.nn as nn
import gpytorch


# ---- M1 Reference: Safe NumPy/SciPy kernels & Cholesky GP ----
def rbf_kernel_sol(x1: np.ndarray, x2: np.ndarray | None,
                   var_f: float = 1.0, lengthscale: float = 1.0) -> np.ndarray:
    d2 = cdist(x1, x1 if x2 is None else x2, metric="sqeuclidean")
    return var_f * np.exp(-d2 / (2.0 * lengthscale ** 2))


def white_kernel_sol(x1: np.ndarray, x2: np.ndarray | None,
                     var_n: float = 0.1) -> np.ndarray:
    if x2 is None:
        return var_n * np.eye(x1.shape[0])
    return np.zeros((x1.shape[0], x2.shape[0]))


def periodic_kernel_sol(x1: np.ndarray, x2: np.ndarray | None,
                        var_f: float = 1.0, period: float = 1.0,
                        lengthscale: float = 1.0) -> np.ndarray:
    d = cdist(x1, x1 if x2 is None else x2, metric="euclidean")
    return var_f * np.exp(-2.0 * (np.sin(np.pi * d / period) ** 2) / (lengthscale ** 2))


def cholesky_with_jitter(K: np.ndarray, base_jitter: float = 1e-6) -> np.ndarray:
    n = K.shape[0]
    for scale in (0.0, 1.0, 10.0, 100.0, 1e3, 1e4):
        try:
            return np.linalg.cholesky(K + (base_jitter * scale) * np.eye(n))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("Matrix not PD even after adaptive jitter.")


def cholesky_gp_predict_sol(X: np.ndarray, y: np.ndarray, X_star: np.ndarray,
                            kernel_fn, noise_var: float, jitter: float = 1e-6):
    N = X.shape[0]
    K_y = kernel_fn(X, None) + noise_var * np.eye(N)
    L = cholesky_with_jitter(K_y, base_jitter=jitter)
    v = solve_triangular(L, y, lower=True)
    alpha = solve_triangular(L.T, v, lower=False)

    data_fit = -0.5 * float(v @ v)
    complexity = float(np.sum(np.log(np.diag(L))))  # 0.5 * log|K_y|
    constant = -0.5 * N * math.log(2.0 * math.pi)
    lml = data_fit - complexity + constant

    K_sf = kernel_fn(X_star, X)
    k_ss = np.diag(kernel_fn(X_star, None))
    mu_f = K_sf @ alpha
    W = solve_triangular(L, K_sf.T, lower=True)
    var_f = np.maximum(k_ss - np.sum(W * W, axis=0), 0.0)
    var_y = var_f + noise_var
    return mu_f, var_f, var_y, {"lml": lml, "data_fit": data_fit,
                                "complexity": complexity, "constant": constant}


def kl_mvn_stable(q_mean: np.ndarray, q_cov: np.ndarray,
                  p_mean: np.ndarray, p_cov: np.ndarray) -> float:
    """Stable Cholesky MVN KL(q || p) replacing np.linalg.det (E-P0-20)."""
    k = q_mean.shape[0]
    L_p = cholesky_with_jitter(p_cov)
    L_q = cholesky_with_jitter(q_cov)
    inv_Lp_Lq = solve_triangular(L_p, L_q, lower=True)
    trace_term = float(np.sum(inv_Lp_Lq * inv_Lp_Lq))
    diff = solve_triangular(L_p, p_mean - q_mean, lower=True)
    mu_term = float(diff @ diff)
    logdet_term = 2.0 * float(np.sum(np.log(np.diag(L_p))) - np.sum(np.log(np.diag(L_q))))
    return 0.5 * (trace_term + mu_term - k + logdet_term)


# ---- M1 Reference: Pure-JAX LML & Autodiff ----
def jax_se_kernel(x1: jnp.ndarray, x2: jnp.ndarray,
                  var_f: jnp.ndarray, ell: jnp.ndarray) -> jnp.ndarray:
    diff = x1[:, None, :] - x2[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    return var_f * jnp.exp(-d2 / (2.0 * ell ** 2))


def jax_nll_sol(X: jnp.ndarray, y: jnp.ndarray, raw_theta: jnp.ndarray) -> jnp.ndarray:
    var_f, ell, var_n = jnp.exp(raw_theta[0]), jnp.exp(raw_theta[1]), jnp.exp(raw_theta[2])
    N = X.shape[0]
    K_y = jax_se_kernel(X, X, var_f, ell) + (var_n + 1e-6) * jnp.eye(N)
    L = jnp.linalg.cholesky(K_y)
    v = jax.scipy.linalg.solve_triangular(L, y, lower=True)
    data_fit = -0.5 * jnp.dot(v, v)
    complexity = jnp.sum(jnp.log(jnp.diag(L)))
    constant = -0.5 * N * jnp.log(2.0 * jnp.pi)
    return -(data_fit - complexity + constant)


jax_nll_grad = jax.grad(jax_nll_sol, argnums=2)


# ---- M2 Reference: GPyTorch ExactGP Composite Models ----
def fit_gpytorch_multistart(train_x: torch.Tensor, train_y: torch.Tensor,
                            make_covar_fn, n_restarts: int = 5,
                            n_iters: int = 120, lr: float = 0.08):
    """Multi-start Adam optimization of GPyTorch ExactGP returning best model."""
    best_loss, best_pair = float("inf"), None
    for seed in range(n_restarts):
        torch.manual_seed(seed)
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        covar = make_covar_fn()
        model = CompositeExactGP(train_x, train_y, likelihood, covar).double()
        likelihood = likelihood.double()
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        for _ in range(n_iters):
            optimizer.zero_grad()
            out = model(train_x)
            loss = -mll(out, train_y)
            loss.backward()
            optimizer.step()
        final_loss = float(loss.item())
        if final_loss < best_loss:
            best_loss = final_loss
            best_pair = (model, likelihood, -final_loss * train_y.numel())
    return best_pair


def predict_latent_and_noisy_sol(model, likelihood, Xs: torch.Tensor):
    """Return (mu, var_f, var_y) strictly without double-counting noise."""
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False):
        f_dist = model(Xs)
        y_dist = likelihood(f_dist)
        mu = f_dist.mean
        var_f = f_dist.variance
        var_y = y_dist.variance
    return mu, var_f, var_y


def make_locally_periodic_covar():
    return gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.PeriodicKernel() * gpytorch.kernels.RBFKernel()
    )


def make_sum_ard_covar(ard_dims: int = 2):
    k1 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=ard_dims))
    k2 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=ard_dims))
    # Random log-normal initialization mimicking 4f13 CW1 restarts
    for k in (k1, k2):
        k.base_kernel.lengthscale = torch.exp(torch.randn(1, ard_dims, dtype=torch.float64))
        k.outputscale = torch.exp(torch.randn((), dtype=torch.float64))
    return k1 + k2


# ---- M3 Reference: Fixed Whitened Titsias & GPyTorch VariationalGP ----
def titsias_sparse_gp_sol(X: np.ndarray, y: np.ndarray, Z: np.ndarray,
                          X_star: np.ndarray, kernel_fn, noise_var: float,
                          jitter: float = 1e-8):
    N, M = X.shape[0], Z.shape[0]
    K_uu = kernel_fn(Z, None)
    K_uf = kernel_fn(Z, X)
    diag_kff = np.diag(kernel_fn(X, None))

    L_u = cholesky_with_jitter(K_uu, base_jitter=jitter)
    A = solve_triangular(L_u, K_uf, lower=True)                # (M, N)
    AAT = A @ A.T                                                # (M, M)
    B = np.eye(M) + AAT / noise_var
    L_B = cholesky_with_jitter(B, base_jitter=1e-12)

    Ay = A @ y
    c = solve_triangular(L_B, Ay / math.sqrt(noise_var), lower=True)
    logdet_Qy = N * math.log(noise_var) + 2.0 * float(np.sum(np.log(np.diag(L_B))))
    quad_Qy = (float(y @ y) - float(c @ c)) / noise_var
    lml_q = -0.5 * quad_Qy - 0.5 * logdet_Qy - 0.5 * N * math.log(2.0 * math.pi)
    tr_k_tilde = float(np.sum(diag_kff) - np.sum(A * A))
    trace_penalty = -0.5 * tr_k_tilde / noise_var
    elbo = lml_q + trace_penalty

    k_us = kernel_fn(Z, X_star)                                  # (M, N_*)
    a_s = solve_triangular(L_u, k_us, lower=True)                # (M, N_*)
    b_s = solve_triangular(L_B, a_s, lower=True)                 # (M, N_*)
    mu_f = (b_s.T @ c) / math.sqrt(noise_var)
    k_ss = np.diag(kernel_fn(X_star, None))
    var_f = np.maximum(k_ss - np.sum(a_s * a_s, axis=0) + np.sum(b_s * b_s, axis=0), 0.0)
    return mu_f, var_f, elbo, trace_penalty


class ScalableSVGPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor):
        vdist = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        vstrat = gpytorch.variational.VariationalStrategy(
            self, inducing_points, vdist, learn_inducing_locations=True
        )
        super().__init__(vstrat)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


# ---- M4 Reference: Width-Scaled NN-GP & Fixed Empirical NTK ----
class WidthScaledMLP(nn.Module):
    def __init__(self, in_dim: int, H: int, sigma_w: float = 1.0,
                 sigma_b: float = 0.5, activation: str = "relu"):
        super().__init__()
        self.H = H
        self.sigma_w = sigma_w
        self.sigma_b = sigma_b
        self.fc1 = nn.Linear(in_dim, H, bias=False)
        self.fc2 = nn.Linear(H, 1, bias=True)
        self.act = nn.ReLU() if activation == "relu" else nn.Tanh()
        nn.init.normal_(self.fc1.weight, 0.0, 1.0)
        nn.init.normal_(self.fc2.weight, 0.0, 1.0)
        nn.init.normal_(self.fc2.bias, 0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        return (self.sigma_w / math.sqrt(self.H)) * (h @ self.fc2.weight.T) + self.sigma_b * self.fc2.bias


def empirical_ntk_mc_sol(X: torch.Tensor, H: int = 200, S: int = 100,
                         sigma_w: float = 1.0, sigma_b: float = 0.5,
                         activation: str = "relu") -> torch.Tensor:
    """Fixed MC NTK: average inner products J_s @ J_s.T across S networks."""
    N = X.shape[0]
    Theta = torch.zeros((N, N), dtype=X.dtype)
    for s in range(S):
        torch.manual_seed(1000 + s)
        net = WidthScaledMLP(X.shape[1], H, sigma_w, sigma_b, activation).to(X.dtype)
        rows = []
        for i in range(N):
            net.zero_grad()
            fi = net(X[i:i + 1]).squeeze()
            grads = torch.autograd.grad(fi, list(net.parameters()))
            rows.append(nn.utils.parameters_to_vector(grads).detach())
        J = torch.stack(rows, dim=0)  # (N, P)
        Theta = Theta + (J @ J.T)
    return Theta / S


def verify_l13():
    """Automated assertions confirming every fix in Lab L13."""
    # 1. Example 11.1 & E-P0-10 check
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([0.5, 1.0, -0.2])
    Xs = np.array([[0.5]])
    kfn = lambda a, b: rbf_kernel_sol(a, b, var_f=1.0, lengthscale=1.0)
    mu, vf, vy, info = cholesky_gp_predict_sol(X, y, Xs, kfn, noise_var=0.1, jitter=0.0)
    assert abs(mu[0] - 0.434100) < 1e-5
    assert abs(vf[0] - 0.082395) < 1e-5
    assert abs(vy[0] - (vf[0] + 0.1)) < 1e-12  # No double counting!

    # 2. JAX grad matches finite differences
    raw = jnp.array([0.0, 0.0, math.log(0.1)])
    g_jax = np.asarray(jax_nll_grad(jnp.array(X), jnp.array(y), raw))
    eps = 1e-5
    for idx in range(3):
        e = np.zeros(3)
        e[idx] = eps
        fd = float(jax_nll_sol(jnp.array(X), jnp.array(y), raw + e)
                   - jax_nll_sol(jnp.array(X), jnp.array(y), raw - e)) / (2.0 * eps)
        assert abs(g_jax[idx] - fd) < 1e-5

    # 3. GPyTorch noise separation check
    (x1, y1), _ = make_synthetic_cw1(seed=0)
    model, lik, lml_gt = fit_gpytorch_multistart(
        x1, y1, make_locally_periodic_covar, n_restarts=2, n_iters=30
    )
    _, vf_g, vy_g = predict_latent_and_noisy_sol(model, lik, x1)
    noise_val = lik.noise.item()
    assert torch.allclose(vy_g, vf_g + noise_val, atol=1e-6)

    # 4. Sparse GP VFE <= exact LML and exact at Z = X
    _, _, elbo_sub, tr_sub = titsias_sparse_gp_sol(
        X, y, np.array([[-0.5], [0.5]]), Xs, kfn, noise_var=0.1
    )
    mu_full, vf_full, elbo_full, _ = titsias_sparse_gp_sol(
        X, y, X, Xs, kfn, noise_var=0.1, jitter=1e-10
    )
    assert tr_sub < 0.0 and elbo_sub <= info["lml"] + 1e-10
    assert abs(elbo_full - info["lml"]) < 1e-6
    assert abs(mu_full[0] - mu[0]) < 1e-6 and abs(vf_full[0] - vf[0]) < 1e-6

    # 5. Fixed NTK matches analytical ReLU NTK (diag = 1.25, off-diag = 0.721166)
    X2 = torch.tensor([[1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]], dtype=torch.float64)
    Theta = empirical_ntk_mc_sol(X2, H=200, S=200, sigma_w=1.0, sigma_b=0.5)
    assert abs(Theta[0, 0].item() - 1.25) < 0.15
    assert abs(Theta[0, 1].item() - 0.721166) < 0.15
    print("All L13 verification assertions passed!")
```

---

## `11.Q` Worked Q&A & "Watch Out!" Exam Pitfalls

> **"Watch Out!" — Top `M11` Pitfalls**
> 1. **Double-counting noise (`E-P0-10`):** Never add $\sigma_n^2$ to `GPy`'s `m.predict()`; use `m.predict_noiseless()` (or in `GPyTorch`, keep `model(Xs)` for latent $\mathbf{f}_*$ vs. `likelihood(model(Xs))` for noisy $\mathbf{y}_*$).
> 2. **Factor of $2$ and squared $\ell$ (`E-P0-19`):** `02_gaussianprocesses.pdf` Eq. (7) omits the `2` in $2\ell^2$, and its code divides by `lengthscale` instead of `lengthscale**2`.
> 3. **Missing `\ln` in Cholesky log-det (`E-P0-19`):** $\ln|\mathbf{K}_y| = 2\sum_i \ln L_{ii}$, **never** $2\sum_i L_{ii}$.
> 4. **`cdist` inside `jax.grad` (`E-P0-20`):** SciPy's `cdist` breaks JAX autodiff tracing; write pure `jnp` pairwise squared distances and pass `argnums=2` for `(X, y, raw_theta)`.
> 5. **Mixing whitened & unwhitened sparse GP terms (`E-P0-20`):** Use $\mathbf{B} = \mathbf{I}_M + \sigma_n^{-2}\mathbf{A}\mathbf{A}^\top$ (whitened) OR $\boldsymbol{\Sigma} = \mathbf{K}_{uu} + \sigma_n^{-2}\mathbf{K}_{uf}\mathbf{K}_{fu}$ (unwhitened) — never $\mathbf{K}_{uu} + \sigma_n^{-2}\mathbf{A}\mathbf{A}^\top$.
> 6. **Averaging NTK Jacobians before the outer product (`E-P0-29`):** Always average $\mathbf{J}_s\mathbf{J}_s^\top$ across random networks $s$, and scale hidden-layer outputs by $1/\sqrt{H}$.
> 7. **`GPyTorch` `ExactMarginalLogLikelihood` normalization:** `mll(out, y)` returns $\frac{1}{N}\ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$, not the raw sum.

### Ten Conceptual & Quantitative Exercises (`mlphysical` Q1–Q10 + `4f13`/`comp0171` Bridges)

#### Q1 — Conditional Independence of the GP Likelihood (`mlphysical` Q1)
*Question:* What does $p(\mathbf{y} \mid \mathbf{f}) = \prod_{n=1}^N p(y_n \mid f(\mathbf{x}_n))$ assume? How does the joint covariance $\mathbf{K}_y$ change if observation errors are correlated (e.g., AR(1) sensor drift)?

**Worked Answer:**
Factorization assumes **conditional independence of observation noise given the latent function**: $y_n = f(\mathbf{x}_n) + \varepsilon_n$ with mutually independent $\varepsilon_n$. This makes the noise covariance diagonal ($\sigma_n^2\mathbf{I}_N$) so $\mathbf{K}_y = \mathbf{K}_{ff} + \sigma_n^2\mathbf{I}_N$. If errors are correlated with covariance $\boldsymbol{\Sigma}_\varepsilon$ (e.g., $(\Sigma_\varepsilon)_{ij} = \sigma_n^2 \rho^{|i-j|}$), the likelihood becomes a single multivariate Gaussian $p(\mathbf{y}\mid\mathbf{f}) = \mathcal{N}(\mathbf{f}, \boldsymbol{\Sigma}_\varepsilon)$ and the marginal covariance becomes $\mathbf{K}_y = \mathbf{K}_{ff} + \boldsymbol{\Sigma}_\varepsilon$. (Equivalently, $\boldsymbol{\Sigma}_\varepsilon$ can be absorbed into the GP prior as an additive kernel term!)

#### Q2 — Interpreting Base Kernel Gram Matrices (`mlphysical` Q2)
*Question:* Describe the visual structure of $\mathbf{K} = k(\mathbf{X}, \mathbf{X})$ on a sorted 1D grid $\mathbf{x} \in [-6, 6]$ for SE, linear, white-noise, and periodic kernels, and what each implies for prior samples.

**Worked Answer:**
- **SE:** bright constant diagonal ($\sigma_f^2$) tapering smoothly into a uniform band of half-width $\sim \ell$ $\implies$ smooth stationary functions with characteristic variation scale $\ell$.
- **Linear:** bright corners at $(-6, -6)$ and $(6, 6)$, negative off-corners at $(-6, 6)$ and $(6, -6)$, and zero cross at $x = 0$ $\implies$ straight lines passing through the origin (variance grows as $x^2$).
- **White noise:** purely diagonal ($\sigma_n^2\mathbf{I}_N$), zero everywhere else $\implies$ uncorrelated erratic values at every point.
- **Periodic:** repeating bright stripes parallel to the main diagonal separated by period $p$ $\implies$ functions repeating identically every $p$ units.

#### Q3 — Effect of a Non-Zero Mean Function (`mlphysical` Q3)
*Question:* What changes in prior samples and posterior extrapolation when replacing $m(x) = 0$ with $m(x) = ax + b$ or $m(x) = \sin(x)$?

**Worked Answer:**
Because $f \sim \mathcal{GP}(m, k) \iff f = m + g$ with $g \sim \mathcal{GP}(0, k)$, prior samples simply fluctuate around the deterministic curve $m(x)$ with covariance $k$. In posterior prediction with a stationary kernel (e.g., SE), far from the data $\mathbf{k}_* \to \mathbf{0}$, so $\mu_*(\mathbf{x}_*) = m(\mathbf{x}_*) + \mathbf{k}_*^\top\mathbf{K}_y^{-1}(\mathbf{y} - \mathbf{m}_f) \to m(\mathbf{x}_*)$: the GP reverts to the chosen trend/oscillation instead of zero. (Note: any *parametric* mean uncertainty can alternatively be placed into the kernel, e.g., $k_{\mathrm{lin}} + k_{\mathrm{SE}}$.)

#### Q4 — Parametric vs. Non-Parametric Bayesian Updating (`mlphysical` Q4)
*Question:* How does updating belief about $f$ differ in a GP compared to a general parametric Bayesian model $p(\mathbf{y}\mid\mathbf{X},\mathbf{w})p(\mathbf{w})$?

**Worked Answer:**
In a general parametric model, Bayes' rule updates a finite weight vector $p(\mathbf{w}\mid\mathcal{D}) \propto p(\mathbf{y}\mid\mathbf{X},\mathbf{w})p(\mathbf{w})$, and predictions require marginalizing $\mathbf{w}$. A GP places a joint Gaussian prior directly on the finite vector $(\mathbf{f}, \mathbf{f}_*)$ spanning training and test points; because Gaussianity is closed under conditioning, the exact posterior predictive $p(\mathbf{f}_*\mid\mathcal{D})$ is obtained in **one closed-form algebraic conditioning step** via the Schur complement — without explicitly computing a posterior over infinite-dimensional weights.

#### Q5 — Two-Term Posterior Variance & Independence from $\mathbf{y}$ (`mlphysical` Q5)
*Question:* Interpret the two terms in $\sigma_{*,f}^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top\mathbf{K}_y^{-1}\mathbf{k}_*$. Why does $\sigma_{*,f}^2$ not depend on $\mathbf{y}$?

**Worked Answer:**
The first term $k(\mathbf{x}_*, \mathbf{x}_*)$ is the **prior variance** (maximum uncertainty far from all training inputs). The second term $\mathbf{k}_*^\top\mathbf{K}_y^{-1}\mathbf{k}_* \ge 0$ is the **variance reduction** explained by the training locations $\mathbf{X}$ through their kernel correlations with $\mathbf{x}_*$. Because $\mathbf{K}_y$ and $\mathbf{k}_*$ depend only on input coordinates and hyperparameters, **a homoscedastic Gaussian GP's uncertainty is completely independent of $\mathbf{y}$** — a direct property of multivariate Gaussian conditioning where the conditional covariance $\mathbf{C} - \mathbf{B}^\top\mathbf{A}^{-1}\mathbf{B}$ never contains $\mathbf{y}$. (If you observe wildly inconsistent $\mathbf{y}$ values, uncertainty only grows indirectly if Type-II ML increases $\sigma_n^2$ or $\sigma_f^2$.)

#### Q6 — Why a 95% Predictive Interval Is Often Computed Wrongly (`mlphysical` Q6 + `E-P0-10`)
*Question:* Suppose a GP reports latent posterior $\mu_*(x_*) = 0.434$, $\sigma_{*,f}^2(x_*) = 0.0824$, with $\sigma_n^2 = 0.10$. Compute the exact 95% credible interval for (a) the true latent function $f(x_*)$, (b) a new noisy measurement $y_*$, and (c) the erroneous interval produced by `4f13-courseworks/gp.py`'s bug.

**Worked Answer:**
- (a) Latent $f(x_*)$: $\sigma_{*,f} = \sqrt{0.0824} = 0.287$, so $0.434 \pm 1.96(0.287) = [-0.129,\; 0.997]$.
- (b) Noisy $y_*$: $\sigma_{*,y} = \sqrt{0.0824 + 0.10} = \sqrt{0.1824} = 0.427$, so $0.434 \pm 1.96(0.427) = [-0.403,\; 1.271]$.
- (c) Double-counted bug (`gp.py:88`): $\sigma_{\mathrm{bug}} = \sqrt{0.1824 + 0.10} = 0.531$, giving $0.434 \pm 1.96(0.531) = [-0.607,\; 1.475]$ (+24.4% wider).

#### Q7 — "Explaining Away" with Observation Noise (`mlphysical` Q7)
*Question:* When moving from $\sigma_n^2 = 0$ to $\sigma_n^2 > 0$, how do posterior samples change, and how does this illustrate "explaining away"?

**Worked Answer:**
At $\sigma_n^2 = 0$, every sample passes exactly through $(\mathbf{x}_n, y_n)$, forcing the latent GP to bend sharply to accommodate measurement jitter. When $\sigma_n^2 > 0$, each observation is the sum of two latent causes $y_n = f_n + \varepsilon_n$. Smoothness in the prior favors attributing high-frequency local discrepancies to the independent noise $\varepsilon_n$ ("explaining away" the wiggle), allowing smoother samples that pass *near* rather than *through* the data points, while keeping posterior latent variance strictly positive even at $\mathbf{x}_n$ (e.g., $\sigma_{*,f}^2(0) = 0.080175$ in Worked Example 11.1).

#### Q8 — Equivalence of Maximizing $p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$ and Minimizing $-\ln p$ (`mlphysical` Q8)
*Question:* Why do $\arg\max_{\boldsymbol{\theta}} p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$ and $\arg\min_{\boldsymbol{\theta}} [-\ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})]$ share the exact same maximizers/minimizers?

**Worked Answer:**
The natural logarithm $\ln : (0, \infty) \to \mathbb{R}$ is strictly monotonically increasing, so $p(\boldsymbol{\theta}_1) > p(\boldsymbol{\theta}_2) \iff \ln p(\boldsymbol{\theta}_1) > \ln p(\boldsymbol{\theta}_2) \iff -\ln p(\boldsymbol{\theta}_1) < -\ln p(\boldsymbol{\theta}_2)$. Practically, taking logs turns tiny products (which underflow IEEE 754 `float64`) into well-conditioned sums with clean closed-form gradients.

#### Q9 — Signal-to-Noise Ratio & Over-/Under-Fitting (`mlphysical` Q9–Q10)
*Question:* In a GP with SE kernel $\sigma_f^2$ and noise variance $\sigma_n^2 = \beta^{-1}$, what happens to the posterior mean and variance if we fix $\ell$ and (a) send $\sigma_n^2 / \sigma_f^2 \to 0$, or (b) send $\sigma_n^2 / \sigma_f^2 \to \infty$?

**Worked Answer:**
Factor $\sigma_f^2$ out of $\mathbf{K}_y = \sigma_f^2(\mathbf{R} + \rho\mathbf{I}_N)$, where $\mathbf{R}$ is the unit-variance correlation matrix and $\rho = \sigma_n^2 / \sigma_f^2$ is the **noise-to-signal ratio**:
$$\mu_* = \mathbf{r}_*^\top(\mathbf{R} + \rho\mathbf{I}_N)^{-1}\mathbf{y}, \qquad \sigma_{*,f}^2 = \sigma_f^2\!\left(1 - \mathbf{r}_*^\top(\mathbf{R} + \rho\mathbf{I}_N)^{-1}\mathbf{r}_*\right).$$
- (a) $\rho \to 0$: reduces to noise-free GP interpolation ($\mu_*$ ignores noise and can wildly overfit noisy data).
- (b) $\rho \to \infty$: $(\mathbf{R} + \rho\mathbf{I}_N)^{-1} \to \mathbf{0}$, so $\mu_* \to 0$ (prior mean) and $\sigma_{*,f}^2 \to \sigma_f^2$ (prior variance) — all data is explained away as pure noise (underfitting). Note that the posterior mean depends *only* on the ratio $\rho$, while the absolute scale $\sigma_f^2$ sets the predictive variance magnitude and LML scale.

#### Q10 — Why Titsias VFE Beats DTC & Analytical NTK Decomposition
*Question:* (a) Why can DTC's objective exceed the exact GP LML while Titsias's $\mathcal{L}_{\mathrm{VFE}}$ cannot? (b) For a 1-hidden-layer bias-free ReLU MLP with $\sigma_w = 1, \sigma_b = 0.5$ and orthogonal unit inputs $\mathbf{x}_a \perp \mathbf{x}_b$ ($\theta = \pi/2$), compute the exact NN-GP kernel $k_{\mathrm{NNGP}}(\mathbf{x}_a, \mathbf{x}_b)$ and NTK $\Theta_\infty(\mathbf{x}_a, \mathbf{x}_b)$.

**Worked Answer:**
- (a) DTC drops the non-negative residual covariance $\widetilde{\mathbf{K}} = \mathbf{K}_{ff} - \mathbf{Q}_{ff} \succeq \mathbf{0}$, replacing $\mathbf{K}_y$ by a lower-variance matrix $\mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N$, which shrinks $|\mathbf{Q}_{ff} + \sigma_n^2\mathbf{I}_N|$ and artificially inflates the complexity bonus $-\frac{1}{2}\ln|\cdot|$ (as observed numerically in Worked Example 11.4: DTC `-3.618189 >` Exact `-4.327557`). Titsias's bound subtracts $\frac{1}{2\sigma_n^2}\mathrm{tr}(\widetilde{\mathbf{K}}) \ge 0$, proving mathematically via Jensen's inequality that $\mathcal{L}_{\mathrm{VFE}} \le \ln p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$ always.
- (b) At $\theta = \pi/2$: $\sin(\pi/2) = 1$, $\cos(\pi/2) = 0$, $\mathbf{x}_a^\top\mathbf{x}_b = 0$. Therefore:
  $$J_0(\pi/2) = \frac{\pi/2}{2\pi} = \frac{1}{4}, \qquad J_1(\pi/2) = \frac{1 + 0}{2\pi} = \frac{1}{2\pi}.$$
  $$k_{\mathrm{NNGP}}(\mathbf{x}_a, \mathbf{x}_b) = 0.25 + 1.0^2 \cdot 1 \cdot 1 \cdot \frac{1}{2\pi} = 0.25 + \frac{1}{2\pi} \approx \mathbf{0.409155},$$
  $$\Theta_\infty(\mathbf{x}_a, \mathbf{x}_b) = k_{\mathrm{NNGP}}(\mathbf{x}_a, \mathbf{x}_b) + 1.0^2 \cdot \underbrace{(\mathbf{x}_a^\top\mathbf{x}_b)}_{0} \cdot \frac{1}{4} = \mathbf{0.409155}.$$
  (Because the inputs are orthogonal, the hidden-layer tangent contribution vanishes identically, leaving $\Theta_\infty = k_{\mathrm{NNGP}}$!)

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F13_Probabilistic_Machine_Learning/` | `02_Gaussian_Process.ipynb` (8 cells); visually inspected **`image2_01.png`–`image2_19.png` (19 PNGs)** — 18 referenced in `02` transcribed cleanly into LaTeX (`E-P1-17`); confirmed `image2_19.png` belongs to TrueSkill (`03_Probabilistic_Ranking`, Ch. 12) | 10 unrelated PNGs in `images/` (`image1_01`–`03`, `image3_01`–`02`, `image4_01`–`05`) |
| `4f13-courseworks/` | `2627/cw1/coursework1.ipynb` (24 cells), `2627/cw1/gp.py` (452 lines); diffed `2526/cw1/` confirming `gp.py` byte-identical and `coursework1.ipynb` differs only in Cell 0 | External runtime `.mat` datasets (`cw1a.mat`, `cw1e.mat`, fetched via `wget`, not in repo) replaced with deterministic synthetic fallbacks in `L13` |
| `mlphysical/` | `_notebooks/02-02-practical-gaussian-processes.ipynb` (38 cells), `assessment/gaussianprocess-notebook.ipynb` (26 cells); visually inspected `notes/02_gaussianprocesses.pdf` (8/8 pp) & `notes/practical-gaussian-processes.pdf` (7/7 pp) | All other `mlphysical` notebooks, PDFs, HTMLs, PPTXs outside `M11` (sparse-checkout omitted) |
| `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/` | `weekly-exercises-w-sols/7. GPs and NNs.ipynb` (33 cells); visually inspected `lectures-notes-official/week-9-gaussian-process-notes.pdf` (10/10 pp handwritten; **`[PARTIAL OCR]`**, verified visually) | Remaining 24 PDFs, 2 `.pt` binaries, 3 other exercise NBs, 4 CW NBs, README in `comp0171` (sparse-checkout omitted) |

*(Pruned duplicates per `00_SYLLABUS.md` — `comp0168/tutorial-notebooks/gaussian-process-tutorial.ipynb` and `comp0137/cs-labs/03_PracticalRegress_Pose/practicalRegress4.ipynb` — were not cloned or read.)*

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 11 |
|---|---|---|
| `E-P0-10` | `4f13-courseworks/{2526,2627}/cw1/gp.py` L87–88 | Separated latent `f_*` from noisy `y_*` in §11.1.4, Worked Example 11.1 (+24.4% inflation demonstrated), Q6, and `L13` `predict_latent_and_noisy_sol()` (`model(Xs)` vs. `likelihood(model(Xs))`, zero double-counting). |
| `E-P0-19` | `mlphysical/notes/{02_gaussianprocesses,practical-gaussian-processes}.pdf` | Restored factor of `2` and squared $\ell$ in SE kernel; fixed `white_kernel` tuple & `lenthScale` typo; fixed `gp_prediction` 5-arg swap & `fstar`/`f_star`; fixed LML Eq. (1) (`d\mathbf{f}`, `\ln\int`, paren); restored `\ln` in `2\sum\ln L_{ii}` (verified numerically in Worked Example 11.3); fixed Eq. (7) back-substitution & Eq. (8) parens; fixed `[0, 0]` joint mean; fixed p. 5 Jensen (`p(x)`, convex form) and ELBO (removed dup `p(y|f)`, kept outer `q(u)` integral). |
| `E-P0-20` | `mlphysical/{assessment/gaussianprocess-notebook,_notebooks/02-02-practical-gaussian-processes}.ipynb` | Fixed `rbf_kernel` indent & `lengthscale**2`, `white_kernel` tuple, `gp_prediction` args, pure-`jnp` pairwise distances inside `jax.grad` (`x2 is None`, `argnums=2`, full 3-arg call, log-space positivity), `kl_mvn_stable` using Cholesky log-diag instead of `np.linalg.det`, and `titsias_sparse_gp_sol` fixing `Kuu + AAT/noise_var` mismatch, double inversion, and missing `1/noise_var`. |
| `E-P0-29` | `comp0171/weekly-exercises-w-sols/7. GPs and NNs.ipynb` Cells 15, 22, 27 | Added `1 / math.sqrt(H)` output scaling to `WidthScaledMLP` and fixed `empirical_ntk_mc_sol` to average `J_s @ J_s.T` *after* outer product (verified numerically against exact ReLU NTK in Worked Example 11.5 and Q10). |
| `E-P1-01` | `4f13-courseworks`, `mlphysical` | Modernized Companion Lab `L13` completely to `GPyTorch`/`PyTorch`/`JAX`/`NumPy`/`SciPy` (zero `GPy` imports). |
| `E-P1-16` | `comp0171/lectures-notes-official/week-9-gaussian-process-notes.pdf` | Tagged `[PARTIAL OCR]`; visually verified all 10 handwritten pages and cross-verified Neal (1996) & Cho & Saul (2009) arc-cosine formulas analytically and via Monte Carlo. |
| `E-P1-17` | `MLMI/4F13/02` `image2_01.png`–`image2_18.png` | Visually inspected all 18 referenced PNGs (plus stray `image2_19.png`) and transcribed cleanly into LaTeX. |

### C. Additional Inline Source Typos Corrected Directly From Source Files
- **`MLMI/4F13/02`:** `image2_07.png` (missing `b` and factor `2` in cross-term $\int a b p(a)p(b)\,da\,db$); `image2_09.png` (`w_k\phi_m(x)` → `w_m\phi_m(x)`); `image2_11.png` ($\frac{1}{N}$ amplitude scaling sends variance $\to 0$; corrected to weight variance $\tau^2\Delta c$); `image2_14.png` (`v_d` → `v_D` in $\boldsymbol{\theta}$); `image2_17.png` prose (`⌊ν - 1⌋` → `q < ν` / `⌈ν⌉ - 1` for half-integers); `image2_18.png` (restored period $p$ & balanced parens).
- **`4f13-courseworks/2627/cw1/gp.py`:** L124 labels *every* non-`RBF` kernel (including `Add`/`Prod`) as `"Periodic"` in the plot title.
- **`mlphysical/assessment/gaussianprocess-notebook.ipynb`:** Cell 5 missing closing paren on `k(\mathbf{x}, \mathbf{x})`; Cell 14 `data_2d(N, noise)` ignores `noise`; Cell 21 writes `k(\mathbf{x}, \mathbf{x} - \beta^{-1}\mathbf{I})` (minus sign + misplaced paren); Cell 22 comment says `theta[2] - noise variance` while code computes `1/theta[2]`.
- **`mlphysical/notes/practical-gaussian-processes.pdf`:** p. 3 Eq. (8) writes `\mathbf{y}^\top\mathbf{L}\mathbf{L}^{\top-1}\mathbf{y}` missing outer parentheses `(\mathbf{L}\mathbf{L}^\top)^{-1}`; p. 7 leaves literal placeholder `"URL"`.
- **`comp0171/7. GPs and NNs.ipynb`:** Cell 12 uses `Kxx.inverse()` instead of Cholesky solves; Cell 22 `make_nn_kernel(H, prior_std=1.0)` ignores passed `prior_std` when instantiating `SimpleNetwork(H)`.

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, `torch`, `gpytorch`, `jax`, nor `matplotlib` are installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples 11.1–11.5 and Exercises Q6, Q10 was verified with pure Python 3.12 stdlib (`/tmp/m11_verify/verify_m11_math.py`, exact Cholesky/Woodbury/FD gradient agreement `< 5e-10`). All Python code blocks in Lab `L13` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
