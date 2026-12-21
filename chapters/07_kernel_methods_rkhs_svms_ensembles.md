# Chapter 07 — Kernel Methods, RKHS, SVMs & Ensembles

> **Module:** `M07` (Part II — Classical ML & Optimization) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 4.0 h | **Companion Labs:** `L08` (*Dual KRR, RKHS & Multiclass Kernel Perceptron*) & `L09` (*CART, Bagging, AdaBoost & Random Kitchen Sinks*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, transpose $\mathbf{A}^\top$, positive (semi-)definite matrices, eigenvalues/spectral theorem, matrix inversion, and conditioning.
- **Chapter 02 (`M02`):** expectations, variance, covariance, correlation, probability densities, and Fourier/spectral representations.
- **Chapter 05 (`M05`):** convex functions, Lagrange multipliers, weak/strong duality, and Karush–Kuhn–Tucker (KKT) optimality conditions.
- **Chapter 06 (`M06`):** linear regression, Ridge regularization, basis-function expansion $\boldsymbol{\phi}(\mathbf{x})$, cross-validation, and linear classification.
- Everything additional — PSD Gram matrices, the Schur product theorem, Kronecker products, Neumann series, and Bochner's theorem — is introduced self-contained in **§07.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate and solve **Hard-Margin** and **Soft-Margin SVM** primal and dual quadratic programs, verify all four **KKT conditions**, distinguish **support vectors** $\mathcal{S}$ from **free margin vectors** $\mathcal{M}$, and encode multiclass margins via **Crammer–Singer** and **Kesler's construct**.
2. State and apply **Mercer's condition**, verify positive semi-definiteness and closure rules, prove the **Representer Theorem** in a **Reproducing Kernel Hilbert Space (RKHS)**, derive **dual Kernel Ridge Regression (KRR)** (reconciling sum-loss vs. mean-loss $\lambda$ scaling), and prove the **Sobolev $n^{-2s/d}$ Fourier approximation bound**.
3. Derive and implement mistake-driven **binary** and **multiclass Kernel Perceptrons** (**OvA** and **OvO**), prove **Novikoff's mistake bound**, and construct **Random Fourier Features (RFF)** from **Bochner's theorem** with $\mathcal{O}(K^{-1/2})$ convergence.
4. Compute **structured-data kernels** — **$k$-spectrum & gap-weighted string kernels**, the **Collins–Duffy subset tree kernel** (DP), **random-walk** (Kronecker/Neumann) and **Weisfeiler–Lehman graph kernels**, and the **Fisher kernel** (with worked GMM score derivation).
5. Derive the **$\mathcal{O}(DN\log N)$ CART weighted squared-error splitting algorithm** (handling tied feature values correctly), prove **bagging/Random Forest variance reduction**, and prove the **AdaBoost exponential training-error bound**.
6. Complete Labs **`L08`** and **`L09`**, fixing all flagged upstream bugs, syntax errors, and API deprecations.

---

## `07.0` Prerequisite Bridge: Convex Duality, PSD Gram Matrices & Kronecker Products

### Unified Notation Bridge

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Dataset & counts | $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$; test count $M$; minibatch $B$ | `comp0078`: $m, \ell$; `COMP0081`: $m$ |
| Binary class labels | $y_n \in \{-1, +1\}$ (explicit for margins, Perceptron, AdaBoost) | `MLMI/4F10/04`, `Part-IIB/4F10.tex`: $t_n$ |
| Dual / Perceptron coeffs | $\boldsymbol{\alpha} = (\alpha_1, \ldots, \alpha_N)^\top$ | `MLMI/4F10/04`, `Part-IIB/4F10.tex`: $\mathbf{a}, a_n$ |
| Feature map & design matrix | $\boldsymbol{\phi}(\mathbf{x}) \in \mathbb{R}^P$; $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ | `4F10/04`: row-packed $\boldsymbol{\Phi}$; `COMP0081`: $\Phi(\mathbf{x})$ |
| Kernel & Gram matrix | $k(\mathbf{x}, \mathbf{x}')$, $\mathbf{K} \in \mathbb{R}^{N \times N}$, $K_{nm} = k(\mathbf{x}_n, \mathbf{x}_m)$ | `4M24.tex`: $K_x$; `comp0078`: $K(x,y)$ |
| SE / RBF kernel | $k_{\mathrm{SE}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|_2^2}{2\ell^2}\right)$ | `4F10/04`: $s = \ell^2$; `comp0078`: $c = \frac{1}{2\ell^2}$, $\sigma = \ell$ |
| Regularization weight | $\lambda > 0$ (mean-loss penalty $\lambda\|f\|_{\mathcal{H}}^2 \Rightarrow (\mathbf{K}+N\lambda\mathbf{I}_N)\boldsymbol{\alpha}=\mathbf{y}$) | `comp0078`: $\gamma$ (reserved here for RL discount); `4F10/04`: sum-loss $\lambda_{\mathrm{sum}} = N\lambda$ |
| Transpose & Euclidean norm | $\mathbf{A}^\top$, $\|\mathbf{x}\|_2$, $\langle f, g\rangle_{\mathcal{H}}$ | `A^T`, bare `||w||`, `|x|` |
| Logarithms | $\ln(\cdot)$ (**nats**; stated explicitly) | `COMP0081`: $\log$ |
| Graph/string decay | $\lambda_{\mathrm{rw}}, \lambda_{\mathrm{gap}}, \lambda_{\mathrm{tree}} \in (0, 1)$ | `4F10/04`: overloaded $\lambda$ |

### 1. Convex Quadratic Programs & KKT Duality (Recap of `M05`)

Consider a primal minimization problem with differentiable objective $f : \mathbb{R}^d \to \mathbb{R}$, inequality constraints $g_i(\mathbf{w}) \le 0$ ($i = 1, \ldots, m$), and equality constraints $h_j(\mathbf{w}) = 0$ ($j = 1, \ldots, p$):
$$\min_{\mathbf{w} \in \mathbb{R}^d} f(\mathbf{w}) \quad \text{s.t.} \quad g_i(\mathbf{w}) \le 0 \;\; (\forall i), \qquad h_j(\mathbf{w}) = 0 \;\; (\forall j).$$
Define the **Lagrangian**
$$\mathcal{L}(\mathbf{w}, \boldsymbol{\alpha}, \boldsymbol{\nu}) = f(\mathbf{w}) + \sum_{i=1}^m \alpha_i g_i(\mathbf{w}) + \sum_{j=1}^p \nu_j h_j(\mathbf{w}), \qquad \alpha_i \ge 0,$$
and the **Lagrange dual function** $d(\boldsymbol{\alpha}, \boldsymbol{\nu}) = \inf_{\mathbf{w}} \mathcal{L}(\mathbf{w}, \boldsymbol{\alpha}, \boldsymbol{\nu})$. Weak duality always holds: $\sup_{\boldsymbol{\alpha}\ge 0, \boldsymbol{\nu}} d(\boldsymbol{\alpha}, \boldsymbol{\nu}) \le p^\star$.

If $f$ and all $g_i$ are **convex**, all $h_j$ are **affine**, and **Slater's condition** holds (strict feasibility $g_i(\tilde{\mathbf{w}}) < 0$ for all non-affine constraints; for purely affine constraints, mere feasibility suffices — the *refined Slater condition*), then **strong duality** holds ($d^\star = p^\star$) and $(\mathbf{w}^\star, \boldsymbol{\alpha}^\star, \boldsymbol{\nu}^\star)$ is primal–dual optimal if and only if the four **KKT conditions** hold:
1. **Primal feasibility:** $g_i(\mathbf{w}^\star) \le 0$ for all $i$, and $h_j(\mathbf{w}^\star) = 0$ for all $j$.
2. **Dual feasibility:** $\alpha_i^\star \ge 0$ for all $i$.
3. **Complementary slackness:** $\alpha_i^\star g_i(\mathbf{w}^\star) = 0$ for all $i$.
4. **Stationarity:** $\nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}^\star, \boldsymbol{\alpha}^\star, \boldsymbol{\nu}^\star) = \mathbf{0}$.

> **Sign convention:** When an inequality is written $c_i(\mathbf{w}) \ge 0$ (as in SVM margins $y_n(\mathbf{w}^\top\mathbf{x}_n + b) - 1 \ge 0$), setting $g_i(\mathbf{w}) = -c_i(\mathbf{w}) \le 0$ yields the equivalent term $-\sum_i \alpha_i c_i(\mathbf{w})$ with $\alpha_i \ge 0$, matching `MLMI/4F10/04`.

### 2. Positive Semi-Definite (PSD) Gram Matrices & Schur Product Theorem

A real symmetric matrix $\mathbf{K} = \mathbf{K}^\top \in \mathbb{R}^{N \times N}$ is **positive semi-definite** ($\mathbf{K} \succeq \mathbf{0}$) if
$$\mathbf{g}^\top \mathbf{K} \mathbf{g} = \sum_{n=1}^N \sum_{m=1}^N g_n K_{nm} g_m \ge 0 \qquad \forall \mathbf{g} \in \mathbb{R}^N.$$
Equivalently, every eigenvalue of $\mathbf{K}$ is real and non-negative ($\lambda_i(\mathbf{K}) \ge 0$). If $\mathbf{K} = \boldsymbol{\Phi}\boldsymbol{\Phi}^\top$ for some matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$, then $\mathbf{g}^\top \mathbf{K} \mathbf{g} = \|\boldsymbol{\Phi}^\top \mathbf{g}\|_2^2 \ge 0$, so every Gram matrix is automatically symmetric PSD. Conversely, by the spectral theorem $\mathbf{K} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$, setting $\boldsymbol{\Phi} = \mathbf{U}\boldsymbol{\Lambda}^{1/2}$ recovers an explicit finite-dimensional embedding.

**Theorem 7.0.1 (Schur Product Theorem):** If $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{N \times N}$ are symmetric PSD, then their Hadamard (entrywise) product $\mathbf{A} \odot \mathbf{B}$ is also symmetric PSD.

*Proof:* Symmetry is immediate. By the Kronecker product spectral property below, $\mathbf{A} \otimes \mathbf{B} \in \mathbb{R}^{N^2 \times N^2}$ is symmetric with eigenvalues $\{\lambda_i(\mathbf{A})\lambda_j(\mathbf{B})\}_{i,j=1}^N$, all non-negative, hence $\mathbf{A} \otimes \mathbf{B} \succeq \mathbf{0}$. The matrix $\mathbf{A} \odot \mathbf{B}$ is the principal $N \times N$ submatrix of $\mathbf{A} \otimes \mathbf{B}$ indexed by diagonal pairs $\{(n, n)\}_{n=1}^N$. For any $\mathbf{g} \in \mathbb{R}^N$, embed $\tilde{\mathbf{g}} \in \mathbb{R}^{N^2}$ with $\tilde{g}_{(n,n)} = g_n$ and $0$ elsewhere; then $\mathbf{g}^\top (\mathbf{A}\odot\mathbf{B}) \mathbf{g} = \tilde{\mathbf{g}}^\top (\mathbf{A}\otimes\mathbf{B}) \tilde{\mathbf{g}} \ge 0$. $\square$

### 3. Kronecker Products & Neumann Matrix Series

For $\mathbf{A} \in \mathbb{R}^{p \times q}$ and $\mathbf{B} \in \mathbb{R}^{r \times s}$, the **Kronecker product** $\mathbf{A} \otimes \mathbf{B} \in \mathbb{R}^{pr \times qs}$ is the block matrix with $(i,j)$-th block $A_{ij}\mathbf{B}$. Key identities used in §07.4:
1. **Transpose:** $(\mathbf{A} \otimes \mathbf{B})^\top = \mathbf{A}^\top \otimes \mathbf{B}^\top$.
2. **Mixed-product rule** (for conformable sizes): $(\mathbf{A}\otimes\mathbf{B})(\mathbf{C}\otimes\mathbf{D}) = (\mathbf{A}\mathbf{C}) \otimes (\mathbf{B}\mathbf{D})$.
3. **Spectrum:** If $\mathbf{A}\mathbf{u} = \lambda \mathbf{u}$ and $\mathbf{B}\mathbf{v} = \mu \mathbf{v}$, then $(\mathbf{A}\otimes\mathbf{B})(\mathbf{u}\otimes\mathbf{v}) = (\lambda\mu)(\mathbf{u}\otimes\mathbf{v})$. Thus the eigenvalues of $\mathbf{A}\otimes\mathbf{B}$ are all pairwise products $\{\lambda_i(\mathbf{A})\mu_j(\mathbf{B})\}$, and its spectral radius satisfies $\rho(\mathbf{A}\otimes\mathbf{B}) = \rho(\mathbf{A})\rho(\mathbf{B})$.
4. **Vectorization (`vec`) identity:** $\mathrm{vec}(\mathbf{B}\mathbf{X}\mathbf{A}^\top) = (\mathbf{A} \otimes \mathbf{B})\,\mathrm{vec}(\mathbf{X})$ (stacking columns).

**Theorem 7.0.2 (Neumann Series):** Let $\mathbf{M} \in \mathbb{R}^{d \times d}$ have spectral radius $\rho(\mathbf{M}) = \max_i |\lambda_i(\mathbf{M})|$. For any scalar $\lambda$ with $|\lambda|\,\rho(\mathbf{M}) < 1$, the matrix $\mathbf{I}_d - \lambda\mathbf{M}$ is invertible and
$$(\mathbf{I}_d - \lambda\mathbf{M})^{-1} = \sum_{n=0}^{\infty} \lambda^n \mathbf{M}^n.$$

*Proof:* Let $\mathbf{S}_T = \sum_{n=0}^{T} \lambda^n \mathbf{M}^n$. Multiplying gives $(\mathbf{I}_d - \lambda\mathbf{M})\mathbf{S}_T = \mathbf{I}_d - (\lambda\mathbf{M})^{T+1}$. Since $\rho(\lambda\mathbf{M}) = |\lambda|\rho(\mathbf{M}) < 1$, Gelfand's formula $\lim_{T\to\infty} \|(\lambda\mathbf{M})^{T+1}\|^{1/(T+1)} = \rho(\lambda\mathbf{M}) < 1$ implies $(\lambda\mathbf{M})^{T+1} \to \mathbf{0}$. Hence $\mathbf{S}_T \to (\mathbf{I}_d - \lambda\mathbf{M})^{-1}$. $\square$

### 4. Bochner's Theorem (Bridge to §07.3)

**Theorem 7.0.3 (Bochner, 1933):** A continuous, real-valued, shift-invariant kernel $k(\mathbf{x}, \mathbf{x}') = \kappa(\mathbf{x} - \mathbf{x}')$ on $\mathbb{R}^D$ with $\kappa(\mathbf{0}) = 1$ is positive definite if and only if it is the Fourier transform of a unique non-negative probability measure $p(\boldsymbol{\omega})$ on $\mathbb{R}^D$:
$$k(\mathbf{x}, \mathbf{x}') = \kappa(\mathbf{x} - \mathbf{x}') = \int_{\mathbb{R}^D} p(\boldsymbol{\omega})\, e^{i\boldsymbol{\omega}^\top(\mathbf{x} - \mathbf{x}')}\,\mathrm{d}\boldsymbol{\omega} = \mathbb{E}_{\boldsymbol{\omega} \sim p}\!\left[e^{i\boldsymbol{\omega}^\top(\mathbf{x} - \mathbf{x}')}\right].$$
For a symmetric real kernel, the imaginary sine part integrates to zero, leaving $\kappa(\mathbf{x} - \mathbf{x}') = \mathbb{E}_{\boldsymbol{\omega} \sim p}\bigl[\cos(\boldsymbol{\omega}^\top(\mathbf{x} - \mathbf{x}'))\bigr]$. This directly underpins Random Fourier Features in §07.3.

### Worked Example 7.0 — PSD Gram, Kronecker Spectrum & Neumann Series
1. **RBF Gram matrix** on $x_1 = 0, x_2 = 1$ with $\sigma_f = 1, \ell = 1$:
   $k_{12} = e^{-1/2} \approx 0.606531$, so $\mathbf{K} = \begin{bmatrix}1 & e^{-1/2}\\ e^{-1/2} & 1\end{bmatrix}$.
   Eigenvalues are $1 - e^{-1/2} \approx 0.393469 > 0$ and $1 + e^{-1/2} \approx 1.606531 > 0$, confirming $\mathbf{K} \succ \mathbf{0}$. For $\mathbf{g} = [1, -2]^\top$, $\mathbf{g}^\top \mathbf{K} \mathbf{g} = 1 - 4e^{-1/2} + 4 = 5 - 4e^{-1/2} \approx 2.573877 > 0$.
2. **Kronecker eigenvalues:** Let $\mathbf{A} = \begin{bmatrix}2 & 1\\ 1 & 2\end{bmatrix}$ ($\lambda \in \{1, 3\}$) and $\mathbf{B} = \begin{bmatrix}0 & 1\\ 1 & 0\end{bmatrix}$ ($\mu \in \{-1, 1\}$). The eigenvalues of $\mathbf{A}\otimes\mathbf{B} \in \mathbb{R}^{4\times 4}$ are $\{-3, -1, 1, 3\}$. Check invariants: $\mathrm{tr}(\mathbf{A}\otimes\mathbf{B}) = 0$ and $\|\mathbf{A}\otimes\mathbf{B}\|_F^2 = (-3)^2 + (-1)^2 + 1^2 + 3^2 = 20$.
3. **Neumann series:** Let $\mathbf{M} = \begin{bmatrix}0 & 1\\ 1 & 0\end{bmatrix}$ ($\rho(\mathbf{M}) = 1$) and $\lambda = 0.4 < 1$.
   Exact inverse: $(\mathbf{I}_2 - 0.4\mathbf{M})^{-1} = \frac{1}{1 - 0.16}\begin{bmatrix}1 & 0.4\\ 0.4 & 1\end{bmatrix} \approx \begin{bmatrix}1.190476 & 0.476190\\ 0.476190 & 1.190476\end{bmatrix}$, and $\mathbf{1}^\top(\mathbf{I}_2 - 0.4\mathbf{M})^{-1}\mathbf{1} = \frac{2.8}{0.84} = \frac{10}{3} \approx 3.333333$.
   The partial sum $\sum_{n=0}^{5} (0.4)^n \mathbf{M}^n$ achieves max entrywise error $0.004876$ (tail bounded by $\frac{0.4^6}{1-0.4} \approx 0.006827$).

---

## `07.1` Hard/Soft-Margin SVM Primal & Dual QPs, Support/Margin Vectors & Kesler Multiclass SVM

### 1. Separating Hyperplanes & Canonical Margin

Given linearly separable data $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$ with $\mathbf{x}_n \in \mathbb{R}^D$ and binary labels $y_n \in \{-1, +1\}$, consider the affine decision function
$$f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b, \qquad \hat{y}(\mathbf{x}) = \mathrm{sign}\bigl(f(\mathbf{x})\bigr),$$
with decision boundary $\{\mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0\}$. The perpendicular (signed) Euclidean distance from any point $\mathbf{x}_n$ to the hyperplane is $\frac{f(\mathbf{x}_n)}{\|\mathbf{w}\|_2}$, so the **geometric margin** of a correctly classified point is $\frac{y_n(\mathbf{w}^\top \mathbf{x}_n + b)}{\|\mathbf{w}\|_2}$.

Because rescaling $(\mathbf{w}, b) \mapsto (\kappa\mathbf{w}, \kappa b)$ for any $\kappa > 0$ leaves the decision boundary unchanged, we fix the **canonical scale** so that the closest point(s) to the hyperplane satisfy
$$\min_{n \in \{1,\ldots,N\}} y_n(\mathbf{w}^\top \mathbf{x}_n + b) = 1.$$
Positive and negative closest points $\mathbf{x}_+, \mathbf{x}_-$ lie on the margin hyperplanes $\mathbf{w}^\top \mathbf{x}_+ + b = +1$ and $\mathbf{w}^\top \mathbf{x}_- + b = -1$. Subtracting gives $\mathbf{w}^\top(\mathbf{x}_+ - \mathbf{x}_-) = 2$, so:
- **Half-margin** (distance from boundary to either margin plane): $\gamma_{\mathrm{m}} = \frac{\mathbf{w}^\top(\mathbf{x}_+ - \mathbf{x}_-)}{2\|\mathbf{w}\|_2} = \frac{1}{\|\mathbf{w}\|_2}$.
- **Total margin slab width:** $\frac{2}{\|\mathbf{w}\|_2}$.

Maximizing the margin $\frac{1}{\|\mathbf{w}\|_2}$ is therefore equivalent to minimizing $\frac{1}{2}\|\mathbf{w}\|_2^2$ (strictly convex in $\mathbf{w}$).

### 2. Hard-Margin SVM: Primal QP, Lagrangian, KKT & Dual QP

**Primal QP:**
$$\min_{\mathbf{w} \in \mathbb{R}^D,\, b \in \mathbb{R}} \frac{1}{2}\|\mathbf{w}\|_2^2 \qquad \text{s.t.} \qquad y_n(\mathbf{w}^\top \mathbf{x}_n + b) \ge 1, \quad n = 1, \ldots, N.$$
All constraints are affine and the objective is convex quadratic. Assuming linear separability, refined Slater's condition holds, so strong duality holds and the KKT conditions are necessary and sufficient.

**Lagrangian:** Introduce dual multipliers $\alpha_n \ge 0$ ($n = 1, \ldots, N$):
$$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \frac{1}{2}\|\mathbf{w}\|_2^2 - \sum_{n=1}^N \alpha_n \bigl[y_n(\mathbf{w}^\top \mathbf{x}_n + b) - 1\bigr].$$

**Stationarity:** Setting gradients with respect to $\mathbf{w}$ and $b$ to zero:
$$\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_{n=1}^N \alpha_n y_n \mathbf{x}_n = \mathbf{0} \implies \mathbf{w} = \sum_{n=1}^N \alpha_n y_n \mathbf{x}_n,$$
$$\frac{\partial \mathcal{L}}{\partial b} = -\sum_{n=1}^N \alpha_n y_n = 0 \implies \sum_{n=1}^N \alpha_n y_n = 0.$$

**Substitution into $\mathcal{L}$ (Dual QP):**
$$\begin{aligned}
\mathcal{L} &= \frac{1}{2}\mathbf{w}^\top\mathbf{w} - \mathbf{w}^\top \underbrace{\left(\sum_{n=1}^N \alpha_n y_n \mathbf{x}_n\right)}_{=\,\mathbf{w}} - b \underbrace{\left(\sum_{n=1}^N \alpha_n y_n\right)}_{=\,0} + \sum_{n=1}^N \alpha_n \\
&= \sum_{n=1}^N \alpha_n - \frac{1}{2}\sum_{n=1}^N \sum_{m=1}^N \alpha_n \alpha_m y_n y_m \mathbf{x}_n^\top \mathbf{x}_m.
\end{aligned}$$
Thus the **Hard-Margin Dual QP** is:
$$\max_{\boldsymbol{\alpha} \in \mathbb{R}^N} \left[\sum_{n=1}^N \alpha_n - \frac{1}{2}\sum_{n=1}^N \sum_{m=1}^N \alpha_n \alpha_m y_n y_m \mathbf{x}_n^\top \mathbf{x}_m\right] \qquad \text{s.t.} \qquad \sum_{n=1}^N \alpha_n y_n = 0, \quad \alpha_n \ge 0 \;\; \forall n.$$
In matrix form, with $Q_{nm} = y_n y_m \mathbf{x}_n^\top \mathbf{x}_m$, note $\mathbf{Q} = \mathrm{diag}(\mathbf{y})\mathbf{K}\mathrm{diag}(\mathbf{y}) \succeq \mathbf{0}$, so the dual objective $\mathbf{1}^\top\boldsymbol{\alpha} - \frac{1}{2}\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}$ is **concave**.

**All Four KKT Conditions (Hard-Margin):**
1. *Primal feasibility:* $y_n(\mathbf{w}^\top\mathbf{x}_n + b) - 1 \ge 0$ for all $n$.
2. *Dual feasibility:* $\alpha_n \ge 0$ for all $n$.
3. *Complementary slackness:* $\alpha_n\bigl[y_n(\mathbf{w}^\top\mathbf{x}_n + b) - 1\bigr] = 0$ for all $n$.
4. *Stationarity:* $\mathbf{w} = \sum_{n=1}^N \alpha_n y_n \mathbf{x}_n$ and $\sum_{n=1}^N \alpha_n y_n = 0$.

**Sparsity, Prediction & Bias:** Define the **support vector index set** $\mathcal{S} = \{n : \alpha_n > 0\}$. By complementary slackness, every $n \in \mathcal{S}$ satisfies $y_n f(\mathbf{x}_n) = 1$, while every point strictly outside the margin ($y_n f(\mathbf{x}_n) > 1$) has $\alpha_n = 0$ and can be discarded without changing the solution. Predictions and the numerically averaged bias (multiplying $y_n f(\mathbf{x}_n) = 1$ by $y_n$ since $y_n^2 = 1$) are:
$$f(\mathbf{x}) = \sum_{n \in \mathcal{S}} \alpha_n y_n \mathbf{x}_n^\top \mathbf{x} + b, \qquad b = \frac{1}{|\mathcal{S}|} \sum_{n \in \mathcal{S}} \left(y_n - \sum_{m \in \mathcal{S}} \alpha_m y_m \mathbf{x}_m^\top \mathbf{x}_n\right).$$

### 3. Soft-Margin SVM: Slack Variables, Hinge Equivalence & Support vs. Margin Vectors

Real datasets are rarely linearly separable and often contain label noise or outliers. Introduce non-negative **slack variables** $\xi_n \ge 0$ relaxing the margin constraints:
$$y_n(\mathbf{w}^\top\mathbf{x}_n + b) \ge 1 - \xi_n, \qquad \xi_n \ge 0, \qquad n = 1, \ldots, N.$$
At the optimum, $\xi_n = \max\!\bigl(0, 1 - y_n f(\mathbf{x}_n)\bigr)$, defining three geometric regimes:
- $\xi_n = 0$: correctly classified, on or outside the margin ($y_n f(\mathbf{x}_n) \ge 1$).
- $0 < \xi_n \le 1$: inside the margin slab, still correctly classified for $\xi_n < 1$ (on the boundary at $\xi_n = 1$).
- $\xi_n > 1$: **misclassified** ($y_n f(\mathbf{x}_n) < 0$).

**Primal QP & Hinge-Loss Equivalence:** With trade-off hyperparameter $C > 0$ (small $C$ = wide/soft margin tolerating violations; large $C$ = narrow/hard margin):
$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{n=1}^N \xi_n \qquad \text{s.t.} \qquad y_n(\mathbf{w}^\top\mathbf{x}_n + b) \ge 1 - \xi_n, \quad \xi_n \ge 0.$$
Eliminating $\xi_n^\star = \max(0, 1 - y_n f(\mathbf{x}_n))$ shows this QP is **exact-equivalent** to unconstrained $\ell_2$-regularized **hinge-loss** minimization:
$$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{n=1}^N \max\!\bigl(0,\, 1 - y_n(\mathbf{w}^\top\mathbf{x}_n + b)\bigr).$$
(Note that $\max(0, 1 - y_n f(\mathbf{x}_n)) \ge \mathbf{1}[y_n f(\mathbf{x}_n) \le 0]$, so $\sum_n \xi_n$ upper-bounds the training misclassification count.)

**Lagrangian & Dual QP:** Introduce Lagrange multipliers $\alpha_n \ge 0$ (margin constraints) and $\mu_n \ge 0$ (slack non-negativity):
$$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\xi}, \boldsymbol{\alpha}, \boldsymbol{\mu}) = \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{n=1}^N \xi_n - \sum_{n=1}^N \alpha_n \bigl[y_n(\mathbf{w}^\top\mathbf{x}_n + b) - 1 + \xi_n\bigr] - \sum_{n=1}^N \mu_n \xi_n.$$
Stationarity yields:
$$\mathbf{w} = \sum_{n=1}^N \alpha_n y_n \mathbf{x}_n, \qquad \sum_{n=1}^N \alpha_n y_n = 0, \qquad \frac{\partial \mathcal{L}}{\partial \xi_n} = C - \alpha_n - \mu_n = 0 \implies \alpha_n = C - \mu_n.$$
Since $\mu_n \ge 0$ and $\alpha_n \ge 0$, the multiplier $\mu_n$ is eliminated into the **box constraint** $0 \le \alpha_n \le C$, and the $\xi_n$ terms cancel identically: $(C - \alpha_n - \mu_n)\xi_n = 0$. The **Soft-Margin Dual QP** is:
$$\max_{\boldsymbol{\alpha} \in \mathbb{R}^N} \left[\sum_{n=1}^N \alpha_n - \frac{1}{2}\sum_{n=1}^N \sum_{m=1}^N \alpha_n \alpha_m y_n y_m \mathbf{x}_n^\top \mathbf{x}_m\right] \qquad \text{s.t.} \qquad \sum_{n=1}^N \alpha_n y_n = 0, \quad 0 \le \alpha_n \le C \;\; \forall n.$$

**All Four KKT Conditions (Soft-Margin):**
1. *Primal feasibility:* $y_n f(\mathbf{x}_n) \ge 1 - \xi_n$ and $\xi_n \ge 0$.
2. *Dual feasibility:* $\alpha_n \ge 0$ and $\mu_n = C - \alpha_n \ge 0$ (i.e., $0 \le \alpha_n \le C$).
3. *Complementary slackness:* $\alpha_n\bigl[y_n f(\mathbf{x}_n) - 1 + \xi_n\bigr] = 0$ and $\mu_n \xi_n = (C - \alpha_n)\xi_n = 0$.
4. *Stationarity:* $\mathbf{w} = \sum_{n=1}^N \alpha_n y_n \mathbf{x}_n$, $\sum_{n=1}^N \alpha_n y_n = 0$, and $\alpha_n + \mu_n = C$.

**Support Vectors ($\mathcal{S}$) vs. Free Margin Vectors ($\mathcal{M}$):**
The KKT conditions partition the training set into three mutually exclusive groups:
- **Non-support vectors** ($\alpha_n = 0$): $\mu_n = C > 0 \implies \xi_n = 0$ and $y_n f(\mathbf{x}_n) \ge 1$ (strictly outside or non-binding on margin).
- **Free margin vectors** $\mathcal{M} = \{n : 0 < \alpha_n < C\}$: both $\alpha_n > 0$ AND $\mu_n = C - \alpha_n > 0$, forcing **$\xi_n = 0$** AND **$y_n f(\mathbf{x}_n) = 1$** (lie *exactly* on the margin hyperplanes).
- **Bounded support vectors** $\mathcal{B} = \{n : \alpha_n = C\}$: $\mu_n = 0$, allowing $\xi_n \ge 0$, so $y_n f(\mathbf{x}_n) = 1 - \xi_n \le 1$ (lie inside the margin slab or are misclassified).

Thus $\mathcal{S} = \{n : \alpha_n > 0\} = \mathcal{M} \cup \mathcal{B}$. Predictions sum over all of $\mathcal{S}$, whereas **the bias $b$ MUST be averaged strictly over $\mathcal{M}$** (not $\mathcal{S}$!):
$$f(\mathbf{x}) = \sum_{n \in \mathcal{S}} \alpha_n y_n \mathbf{x}_n^\top \mathbf{x} + b, \qquad b = \frac{1}{|\mathcal{M}|} \sum_{n \in \mathcal{M}} \left(y_n - \sum_{m \in \mathcal{S}} \alpha_m y_m \mathbf{x}_m^\top \mathbf{x}_n\right).$$
Averaging over $\mathcal{S}$ injects unknown slack errors $\pm \xi_n$ from bounded vectors $n \in \mathcal{B}$ directly into $b$. *(If $\mathcal{M} = \emptyset$, $b$ is not uniquely pinned by equality constraints and must be solved from the 1D primal hinge objective with $\mathbf{w}$ fixed.)*

### 4. Nonlinear Kernelized SVM & RBF Bandwidth Rank Regimes

Because the dual QP and decision rule depend on inputs **solely through inner products** $\mathbf{x}_n^\top \mathbf{x}_m$, replacing $\mathbf{x}_n \mapsto \boldsymbol{\phi}(\mathbf{x}_n)$ replaces $\mathbf{x}_n^\top \mathbf{x}_m$ with $k(\mathbf{x}_n, \mathbf{x}_m) = \boldsymbol{\phi}(\mathbf{x}_n)^\top \boldsymbol{\phi}(\mathbf{x}_m)$:
$$\max_{\boldsymbol{\alpha}} \left[\sum_{n=1}^N \alpha_n - \frac{1}{2}\sum_{n=1}^N \sum_{m=1}^N \alpha_n \alpha_m y_n y_m k(\mathbf{x}_n, \mathbf{x}_m)\right], \qquad f(\mathbf{x}) = \sum_{n \in \mathcal{S}} \alpha_n y_n k(\mathbf{x}_n, \mathbf{x}) + b.$$
For the Gaussian/SE kernel $k_{\mathrm{SE}}(\mathbf{x}_n, \mathbf{x}_m) = \exp\!\left(-\frac{\|\mathbf{x}_n - \mathbf{x}_m\|_2^2}{2\ell^2}\right)$ (with distinct points and hard margin $C = \infty$):
- **$\ell \to 0^+$:** off-diagonal entries vanish, so $\mathbf{K} \to \mathbf{I}_N$ ($\mathrm{rank}(\mathbf{K}) = N$). The effective dimension equals $N$; every training point is isolated as a narrow spike (severe overfitting / wiggly boundary).
- **$\ell \to \infty$:** all entries approach $1$, so $\mathbf{K} \to \mathbf{1}_N\mathbf{1}_N^\top$ ($\mathrm{rank}(\mathbf{K}) = 1$). Every input maps to the same scalar, losing discriminative capacity (severe underfitting / overly smooth boundary).

*(Computational note from `MLMI/4F10/04`: generic dense QP solvers become expensive for $N \gtrsim 50{,}000$ due to $\mathcal{O}(N^2)$ Gram memory and $\mathcal{O}(N^3)$ scaling; large-scale practice uses Sequential Minimal Optimization [SMO] or Random Fourier Features [§07.3].)*

### 5. Multiclass SVMs: OvA, Crammer–Singer / Weston–Watkins & Kesler's Construct

With $K$ classes $\{1, \ldots, K\}$ and class-specific parameters $(\mathbf{w}_k, b_k)$, predict $\hat{y}(\mathbf{x}_*) = \arg\max_{k \in \{1, \ldots, K\}} (\mathbf{w}_k^\top \boldsymbol{\phi}(\mathbf{x}_*) + b_k)$:
1. **One-vs-All (OvA):** Train $K$ independent binary SVMs (class $k$ vs. all others). *Drawbacks:* (a) uncalibrated score scales across classifiers, and (b) severe class imbalance ($1$ vs. $K-1$).
2. **Simultaneous Multiclass SVM (Weston–Watkins formulation, `MLMI/4F10/04` C9 corrected):** Enforce the true class score $y_n$ to exceed every competing class $j \neq y_n$ by margin $1 - \xi_{n,j}$:
   $$\min_{\{\mathbf{w}_k, b_k\}, \boldsymbol{\xi}} \frac{1}{2}\sum_{k=1}^K \|\mathbf{w}_k\|_2^2 + C \sum_{n=1}^N \sum_{j \neq y_n} \xi_{n,j} \quad \text{s.t.} \quad (\mathbf{w}_{y_n}^\top \mathbf{x}_n + b_{y_n}) - (\mathbf{w}_j^\top \mathbf{x}_n + b_j) \ge 1 - \xi_{n,j}, \quad \xi_{n,j} \ge 0.$$
   *(Crammer–Singer uses a single slack $\xi_n = \max_{j \neq y_n}[1 - (\mathbf{w}_{y_n} - \mathbf{w}_j)^\top \mathbf{x}_n]_+$ per example instead of $(K-1)$ slacks $\xi_{n,j}$ per example, giving $N$ rather than $N(K-1)$ slack variables.)*
3. **Kesler's Construct (`Part-IIB/4F10.tex` L550–558, dimension corrected):** Stack all $K$ weight–bias pairs into one vector
   $$\bar{\mathbf{w}} = \begin{bmatrix}\mathbf{w}_1\\ b_1\\ \vdots\\ \mathbf{w}_K\\ b_K\end{bmatrix} \in \mathbb{R}^{K(P+1)}.$$
   For each sample $n$ and competing class $j \neq y_n$, define the sparse difference feature vector $\bar{\boldsymbol{\phi}}_n^{(y_n, j)} \in \mathbb{R}^{K(P+1)}$ containing $+\boldsymbol{\phi}(\mathbf{x}_n)$ and $+1$ in block $y_n$, $-\boldsymbol{\phi}(\mathbf{x}_n)$ and $-1$ in block $j$, and zeros elsewhere. Every multiclass constraint reduces to a single **binary** margin constraint through the origin:
   $$\bar{\mathbf{w}}^\top \bar{\boldsymbol{\phi}}_n^{(y_n, j)} \ge 1 - \xi_{n,j} \qquad \forall n \in \{1,\ldots,N\},\;\forall j \neq y_n.$$
   This yields **$K(P+1)$ parameters** (or $KP$ without biases — correcting `4F10.tex` L558, which omits the $K$ bias terms) and **$(K-1)N$ constraints**, reducing multiclass training to one large homogeneous binary SVM problem.

### Worked Example 7.1 — Hard-Margin & Soft-Margin SVM ($\mathcal{M} \subsetneq \mathcal{S}$)
1. **3-Point Hard-Margin SVM:** $\mathbf{x}_1 = (0,0)^\top, y_1 = -1$; $\mathbf{x}_2 = (2,0)^\top, y_2 = +1$; $\mathbf{x}_3 = (0,2)^\top, y_3 = +1$.
   - Primal ansatz by symmetry: $w_1 = w_2 = w$. Active constraints: $-b = 1 \implies b = -1$, and $2w + b = 1 \implies w = 1$, so $\mathbf{w}^\star = (1, 1)^\top$, $b^\star = -1$.
   - Half-margin: $1/\|\mathbf{w}^\star\|_2 = 1/\sqrt{2} \approx 0.707107$; total slab width: $\sqrt{2} \approx 1.414214$.
   - Dual verification: $\mathbf{w} = -0\cdot\alpha_1 + (2\alpha_2, 2\alpha_3)^\top = (1,1)^\top \implies \alpha_2 = \alpha_3 = 0.5$; balance $\alpha_1 = \alpha_2 + \alpha_3 = 1.0$.
   - Strong duality check: primal $= \frac{1}{2}(1^2 + 1^2) = 1.000000$; dual $= (1 + 0.5 + 0.5) - \frac{1}{2}[0.5^2\cdot 4 + 0.5^2\cdot 4] = 2 - 1 = 1.000000$. All three points satisfy $y_n f(\mathbf{x}_n) = 1$ ($\mathcal{S} = \{1,2,3\}$).
2. **4-Point 1D Soft-Margin SVM ($C = 2$):** $(x_1, y_1) = (0, -1)$, $(x_2, y_2) = (2, +1)$, $(x_3, y_3) = (1, -1)$, $(x_4, y_4) = (0.5, +1)$.
   - Try $w^\star = 1, b^\star = -1$ ($f(x) = x - 1$), $\boldsymbol{\alpha}^\star = (1, 1, 2, 2)^\top$, $\boldsymbol{\xi}^\star = (0, 0, 1.0, 1.5)^\top$:
     - $n=1$: $y_1 f(0) = +1$, $\xi_1 = 0$, $\alpha_1 = 1 \in (0, 2)$, $\mu_1 = 1 > 0$ ($\in \mathcal{M}$).
     - $n=2$: $y_2 f(2) = +1$, $\xi_2 = 0$, $\alpha_2 = 1 \in (0, 2)$, $\mu_2 = 1 > 0$ ($\in \mathcal{M}$).
     - $n=3$: $y_3 f(1) = 0$, $\xi_3 = 1.0$, $\alpha_3 = 2 = C$, $\mu_3 = 0$ ($\in \mathcal{B}$).
     - $n=4$: $y_4 f(0.5) = -0.5$, $\xi_4 = 1.5$, $\alpha_4 = 2 = C$, $\mu_4 = 0$ ($\in \mathcal{B}$).
   - Stationarity: $\sum_n \alpha_n y_n = -1 + 1 - 2 + 2 = 0$; $\sum_n \alpha_n y_n x_n = 0 + 2 - 2 + 1 = 1 = w^\star$.
   - Strong duality: primal $= \frac{1}{2}(1^2) + 2(0 + 0 + 1 + 1.5) = 5.500000$; dual $= 6 - \frac{1}{2}(1^2) = 5.500000$; hinge objective $= 5.500000$.
   - **Bias pitfall quantified:** Averaging over $\mathcal{M} = \{1, 2\}$ gives $b_{\mathcal{M}} = \frac{(-1 - 0) + (1 - 2)}{2} = -1.000000$ (exact). Wrongly averaging over $\mathcal{S} = \{1, 2, 3, 4\}$ gives $b_{\mathcal{S}} = \frac{-1 - 1 - 2 + 0.5}{4} = -0.875000$ (error $+0.125000$!).

---

## `07.2` Mercer's Condition, RKHS, Representer Theorem, Dual KRR & Sobolev Error Rate ($n^{-2s/d}$)

### 1. Mercer's Condition & Kernel Closure Rules

A function $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a valid (positive semi-definite) kernel if there exists a Hilbert space $\mathcal{H}$ and feature map $\boldsymbol{\phi} : \mathcal{X} \to \mathcal{H}$ such that $k(\mathbf{x}, \mathbf{x}') = \langle \boldsymbol{\phi}(\mathbf{x}), \boldsymbol{\phi}(\mathbf{x}')\rangle_{\mathcal{H}}$.

**Explicit quadratic feature map (`MLMI/4F10/04` C7 — fixing `E-P0-13`):** For $\mathbf{x} = [x_1, x_2]^\top \in \mathbb{R}^2$, let
$$\boldsymbol{\phi}(\mathbf{x}) = \bigl[1,\; \sqrt{2}x_1,\; \sqrt{2}x_2,\; \sqrt{2}x_1 x_2,\; x_1^2,\; x_2^2\bigr]^\top \in \mathbb{R}^6.$$
Taking the inner product gives:
$$\boldsymbol{\phi}(\mathbf{x})^\top \boldsymbol{\phi}(\mathbf{x}') = 1 + 2x_1 x_1' + 2x_2 x_2' + 2x_1 x_2 x_1' x_2' + x_1^2 x_1'^2 + x_2^2 x_2'^2 = \bigl(1 + \mathbf{x}^\top \mathbf{x}'\bigr)^2.$$
*(The missing outer exponent `2` in `MLMI/4F10/04` C7 is restored here.)*

**Theorem 7.2.1 (Mercer's Condition / Theorem):** A continuous symmetric function $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ (on a compact domain $\mathcal{X}$ with finite measure $\mu$) admits an eigenfunction expansion $k(\mathbf{x}, \mathbf{x}') = \sum_{j=1}^\infty \lambda_j \psi_j(\mathbf{x})\psi_j(\mathbf{x}')$ with $\lambda_j \ge 0$ (converging absolutely and uniformly) — and hence defines a valid inner product $\boldsymbol{\phi}(\mathbf{x}) = (\sqrt{\lambda_j}\psi_j(\mathbf{x}))_{j=1}^\infty \in \ell^2$ — if and only if for every finite set $\{\mathbf{x}_1, \ldots, \mathbf{x}_N\} \subset \mathcal{X}$, the Gram matrix $\mathbf{K}$ with $K_{nm} = k(\mathbf{x}_n, \mathbf{x}_m)$ is symmetric PSD:
$$\mathbf{g}^\top \mathbf{K} \mathbf{g} = \sum_{n=1}^N \sum_{m=1}^N g_n k(\mathbf{x}_n, \mathbf{x}_m) g_m \ge 0 \qquad \forall \mathbf{g} \in \mathbb{R}^N.$$

**Common Valid Kernels:**
- Linear: $k(\mathbf{x}, \mathbf{x}') = \mathbf{x}^\top \mathbf{x}'$.
- Homogeneous polynomial (degree $d \in \mathbb{N}$): $k(\mathbf{x}, \mathbf{x}') = (\mathbf{x}^\top \mathbf{x}')^d$.
- Inhomogeneous polynomial (degree $d \in \mathbb{N}, c_0 \ge 0$): $k(\mathbf{x}, \mathbf{x}') = (c_0 + \mathbf{x}^\top \mathbf{x}')^d$.
- Squared-Exponential / RBF: $k_{\mathrm{SE}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|_2^2}{2\ell^2}\right)$ (infinite-dimensional feature space via the Taylor series of $\exp(\mathbf{x}^\top\mathbf{x}'/\ell^2)$).

**Kernel Closure Rules** (if $k_1, k_2$ are valid kernels and $c > 0$, $f : \mathcal{X} \to \mathbb{R}$):
1. Conic sum: $c\,k_1(\mathbf{x}, \mathbf{x}')$ and $k_1(\mathbf{x}, \mathbf{x}') + k_2(\mathbf{x}, \mathbf{x}')$.
2. Product (by Schur Product Theorem 7.0.1): $k_1(\mathbf{x}, \mathbf{x}')\,k_2(\mathbf{x}, \mathbf{x}')$.
3. Diagonal scaling: $f(\mathbf{x})\,k_1(\mathbf{x}, \mathbf{x}')\,f(\mathbf{x}')$.
4. Polynomial / exponential composition: $p(k_1(\mathbf{x}, \mathbf{x}'))$ (non-negative coefficients) and $\exp(k_1(\mathbf{x}, \mathbf{x}'))$.
   *(Proof that RBF is valid: $\exp(-\frac{\|\mathbf{x}-\mathbf{x}'\|_2^2}{2\ell^2}) = e^{-\|\mathbf{x}\|_2^2/(2\ell^2)} \cdot \exp(\frac{\mathbf{x}^\top\mathbf{x}'}{\ell^2}) \cdot e^{-\|\mathbf{x}'\|_2^2/(2\ell^2)}$, combining rules 3 and 4!)*

### 2. Banach Spaces, Hilbert Spaces & Reproducing Kernel Hilbert Spaces (RKHS)

Recall from `M02` (§02.5) and `Part-IIB/4M24.tex`:
- **Banach space:** a *complete* normed vector space (every Cauchy sequence converges inside the space). Canonical examples are $\ell_p$ ($\|x\|_p = (\sum_{i=1}^\infty |x_i|^p)^{1/p} < \infty$, fixing `4M24.tex` L331 which writes finite $n$) and $L_p(\Omega)$ ($\|f\|_p = (\int_\Omega |f(x)|^p\,\mathrm{d}x)^{1/p} < \infty$) for $p \ge 1$.
- **Hilbert space:** a *complete* inner product space with induced norm $\|f\| = \sqrt{\langle f, f\rangle}$. Any complete orthonormal basis $\{e_i\}_{i=1}^\infty$ gives $f = \sum_{i=1}^\infty \langle f, e_i\rangle e_i$ and **Parseval's identity** $\|f\|^2 = \sum_{i=1}^\infty |\langle f, e_i\rangle|^2$. In particular, $\ell^2$ and $L^2$ are isometrically isomorphic ($\ell^2 \cong L^2$ via Fourier coefficients). Crucially, $L^2$ elements are **equivalence classes modulo measure-zero sets** — point evaluation $f \mapsto f(x)$ is *not* even well-defined or continuous in $L^2$!

**Definition 7.2.1 (Reproducing Kernel Hilbert Space — RKHS):** Let $\mathcal{H}$ be a Hilbert space of real-valued functions $f : \mathcal{X} \to \mathbb{R}$. $\mathcal{H}$ is an **RKHS** if for every $\mathbf{x} \in \mathcal{X}$, the **point-evaluation functional** $\delta_{\mathbf{x}}(f) := f(\mathbf{x})$ is continuous (equivalently, bounded: $|f(\mathbf{x})| \le M_{\mathbf{x}}\|f\|_{\mathcal{H}}$). Hence convergence in RKHS norm implies *pointwise* convergence: $\|f_n - f\|_{\mathcal{H}} \to 0 \implies f_n(\mathbf{x}) \to f(\mathbf{x})$ for every $\mathbf{x} \in \mathcal{X}$.

By the **Riesz Representation Theorem**, boundedness of $\delta_{\mathbf{x}}$ guarantees a unique representer $k_{\mathbf{x}} \in \mathcal{H}$ such that
$$f(\mathbf{x}) = \langle f, k_{\mathbf{x}} \rangle_{\mathcal{H}} \qquad \forall f \in \mathcal{H},\; \forall \mathbf{x} \in \mathcal{X} \qquad \text{(Reproducing Property)}.$$
Defining the two-argument **reproducing kernel** $k(\mathbf{x}, \mathbf{x}') := k_{\mathbf{x}}(\mathbf{x}') = \langle k_{\mathbf{x}}, k_{\mathbf{x}'} \rangle_{\mathcal{H}}$ immediately implies:
1. **Symmetry:** $k(\mathbf{x}, \mathbf{x}') = \langle k_{\mathbf{x}}, k_{\mathbf{x}'} \rangle_{\mathcal{H}} = \langle k_{\mathbf{x}'}, k_{\mathbf{x}} \rangle_{\mathcal{H}} = k(\mathbf{x}', \mathbf{x})$.
2. **PSD:** $\sum_{n,m} g_n k(\mathbf{x}_n, \mathbf{x}_m) g_m = \left\|\sum_{n=1}^N g_n k_{\mathbf{x}_n}\right\|_{\mathcal{H}}^2 \ge 0$.
3. **Cauchy–Schwarz bound:** $|f(\mathbf{x})| = |\langle f, k_{\mathbf{x}}\rangle_{\mathcal{H}}| \le \|f\|_{\mathcal{H}}\sqrt{k(\mathbf{x}, \mathbf{x})}$.

Conversely, the **Moore–Aronszajn Theorem** states that every symmetric PSD kernel $k$ on $\mathcal{X} \times \mathcal{X}$ generates a **unique** RKHS $\mathcal{H}_k$ (obtained by completing $\mathrm{span}\{k(\mathbf{x}, \cdot) : \mathbf{x} \in \mathcal{X}\}$ under the inner product $\langle \sum_i \alpha_i k_{\mathbf{x}_i}, \sum_j \beta_j k_{\mathbf{x}_j'}\rangle_{\mathcal{H}} = \sum_{i,j} \alpha_i \beta_j k(\mathbf{x}_i, \mathbf{x}_j')$).

> **Erratum note (`E-P0-18`, `4M24/Lecture_08` C2):** For $\hat{f}(\cdot) = \sum_{n=1}^N \alpha_n k(\mathbf{x}_n, \cdot)$, the quadratic penalty $\boldsymbol{\alpha}^\top \mathbf{K} \boldsymbol{\alpha}$ equals the squared **RKHS norm** $\|\hat{f}\|_{\mathcal{H}}^2 = \langle \hat{f}, \hat{f}\rangle_{\mathcal{H}}$ — **NOT** the $L^2$ norm $\|\hat{f}\|_{L^2}^2$! Moreover, the reproducing property reads $f(\mathbf{x}) = \langle f, k(\mathbf{x}, \cdot)\rangle_{\mathcal{H}}$, not "$f = \langle f, k\rangle$".

### 3. The Representer Theorem (Complete Proof)

**Theorem 7.2.2 (Representer Theorem — Kimeldorf & Wahba, 1971; Schölkopf et al., 2001):** Let $\mathcal{H}$ be an RKHS with kernel $k$, let $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$, let $L : (\mathcal{X} \times \mathbb{R} \times \mathbb{R})^N \to \mathbb{R} \cup \{\infty\}$ be an arbitrary empirical loss depending on $f$ only through its evaluations $(f(\mathbf{x}_1), \ldots, f(\mathbf{x}_N))$, and let $\Omega : [0, \infty) \to \mathbb{R}$ be a **strictly increasing** function. Then every minimizer of
$$J(f) = L\bigl((\mathbf{x}_1, y_1, f(\mathbf{x}_1)), \ldots, (\mathbf{x}_N, y_N, f(\mathbf{x}_N))\bigr) + \Omega\bigl(\|f\|_{\mathcal{H}}\bigr)$$
lies in the finite-dimensional subspace $\mathcal{V} = \mathrm{span}\{k(\mathbf{x}_1, \cdot), \ldots, k(\mathbf{x}_N, \cdot)\} \subset \mathcal{H}$, i.e.,
$$\hat{f}(\cdot) = \sum_{n=1}^N \alpha_n k(\mathbf{x}_n, \cdot) \qquad \text{for some } \boldsymbol{\alpha} \in \mathbb{R}^N.$$

*Proof:* Because $\mathcal{V}$ is finite-dimensional, it is closed in $\mathcal{H}$. By the Hilbert projection theorem, any $f \in \mathcal{H}$ decomposes uniquely as $f = f_\parallel + f_\perp$, where $f_\parallel \in \mathcal{V}$ and $f_\perp \in \mathcal{V}^\perp$ (so $\langle f_\perp, k(\mathbf{x}_n, \cdot)\rangle_{\mathcal{H}} = 0$ for all $n = 1, \ldots, N$).
1. **Data-fit invariance:** By the reproducing property,
   $$f(\mathbf{x}_n) = \langle f_\parallel + f_\perp, k(\mathbf{x}_n, \cdot)\rangle_{\mathcal{H}} = \langle f_\parallel, k(\mathbf{x}_n, \cdot)\rangle_{\mathcal{H}} + 0 = f_\parallel(\mathbf{x}_n) \qquad \forall n.$$
   Hence $L$ takes the exact same value on $f$ and $f_\parallel$.
2. **Regularizer reduction:** By orthogonality (Pythagoras in $\mathcal{H}$),
   $$\|f\|_{\mathcal{H}}^2 = \|f_\parallel\|_{\mathcal{H}}^2 + \|f_\perp\|_{\mathcal{H}}^2 \ge \|f_\parallel\|_{\mathcal{H}}^2,$$
   with strict inequality whenever $f_\perp \neq 0$. Because $\Omega$ is strictly increasing, $\Omega(\|f\|_{\mathcal{H}}) > \Omega(\|f_\parallel\|_{\mathcal{H}})$ unless $f_\perp = 0$. Therefore any minimizer must satisfy $f_\perp = 0$, i.e., $f = f_\parallel \in \mathcal{V}$. $\square$

### 4. Dual Kernel Ridge Regression (KRR) & Reconciliation of $\lambda$ Conventions

Applying Theorem 7.2.2 to the **mean-loss** RKHS regularized empirical risk (`Part-IIB/4M24.tex`, `4M24/Lecture_08.ipynb`):
$$J_{\mathrm{mean}}(f) = \frac{1}{N}\sum_{n=1}^N \bigl(f(\mathbf{x}_n) - y_n\bigr)^2 + \lambda\|f\|_{\mathcal{H}}^2, \qquad \lambda > 0.$$
Substituting $\hat{f}(\cdot) = \sum_{n=1}^N \alpha_n k(\mathbf{x}_n, \cdot)$ gives $\hat{\mathbf{y}} = \mathbf{K}\boldsymbol{\alpha}$ and $\|\hat{f}\|_{\mathcal{H}}^2 = \boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha}$, so
$$J_{\mathrm{mean}}(\boldsymbol{\alpha}) = \frac{1}{N}(\mathbf{K}\boldsymbol{\alpha} - \mathbf{y})^\top(\mathbf{K}\boldsymbol{\alpha} - \mathbf{y}) + \lambda \boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha}.$$
Differentiating with respect to $\boldsymbol{\alpha}$ (preserving the factor of `2` dropped in `4M24/Lecture_08` C2):
$$\nabla_{\boldsymbol{\alpha}} J_{\mathrm{mean}} = \frac{2}{N}\mathbf{K}(\mathbf{K}\boldsymbol{\alpha} - \mathbf{y}) + 2\lambda \mathbf{K}\boldsymbol{\alpha} = \frac{2}{N}\mathbf{K}\bigl[(\mathbf{K} + N\lambda\mathbf{I}_N)\boldsymbol{\alpha} - \mathbf{y}\bigr] = \mathbf{0}.$$
Since $\mathbf{K} \succeq \mathbf{0}$ and $N\lambda > 0$, $\mathbf{K} + N\lambda\mathbf{I}_N \succ \mathbf{0}$ is strictly invertible even when $\mathbf{K}$ is singular, giving the unique solution (which also automatically satisfies $\mathbf{K}[(\mathbf{K}+N\lambda\mathbf{I}_N)\boldsymbol{\alpha} - \mathbf{y}] = \mathbf{0}$):
$$\boldsymbol{\alpha}^\star = (\mathbf{K} + N\lambda\mathbf{I}_N)^{-1}\mathbf{y}, \qquad \hat{f}(\mathbf{x}_*) = \mathbf{k}_*^\top \boldsymbol{\alpha}^\star = \sum_{n=1}^N \alpha_n^\star k(\mathbf{x}_n, \mathbf{x}_*),$$
where $(\mathbf{k}_*)_n = k(\mathbf{x}_n, \mathbf{x}_*)$.

**Convention reconciliation (`E-P0-24`):** Multiplying $J_{\mathrm{mean}}$ by $N$ yields the **sum-loss** objective (`MLMI/4F10/04` C8, fixing stray `A` typo in $\frac{\lambda}{2}\mathbf{a}^\top\boldsymbol{\Phi}\boldsymbol{\Phi}^\top A\mathbf{a}$):
$$J_{\mathrm{sum}}(\mathbf{w}) = \frac{1}{2}\|\boldsymbol{\Phi}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\lambda_{\mathrm{sum}}}{2}\|\mathbf{w}\|_2^2 \implies \boldsymbol{\alpha}^\star = (\mathbf{K} + \lambda_{\mathrm{sum}}\mathbf{I}_N)^{-1}\mathbf{y}, \quad \lambda_{\mathrm{sum}} = N\lambda.$$
In `comp0078/1.3`, the solver writes $(\mathbf{K} + \gamma\mathbf{I}_N)\boldsymbol{\alpha} = \mathbf{y}$ instead of $(\mathbf{K} + N\gamma\mathbf{I}_N)\boldsymbol{\alpha} = \mathbf{y}$; comparing CV regularization weights across different fold sizes $N_{\mathrm{fold}}$ vs. full $N_{\mathrm{train}}$ requires rescaling by $N$!

**Primal–Dual (Woodbury / Push-Through) Identity:** For a finite feature matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N \times P}$ with $\mathbf{K} = \boldsymbol{\Phi}\boldsymbol{\Phi}^\top$:
$$(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda_{\mathrm{sum}}\mathbf{I}_P)\boldsymbol{\Phi}^\top = \boldsymbol{\Phi}^\top(\boldsymbol{\Phi}\boldsymbol{\Phi}^\top + \lambda_{\mathrm{sum}}\mathbf{I}_N) \implies \underbrace{(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda_{\mathrm{sum}}\mathbf{I}_P)^{-1}\boldsymbol{\Phi}^\top\mathbf{y}}_{\mathbf{w}^\star_{\mathrm{primal}}} = \boldsymbol{\Phi}^\top \underbrace{(\mathbf{K} + \lambda_{\mathrm{sum}}\mathbf{I}_N)^{-1}\mathbf{y}}_{\boldsymbol{\alpha}^\star_{\mathrm{dual}}}.$$
Use the primal ($\mathcal{O}(NP^2 + P^3)$) when $P \ll N$, and the dual ($\mathcal{O}(N^2 P + N^3)$) when $N \ll P$ (or $P = \infty$).

### 5. Sobolev Spaces & The $n^{-2s/d}$ Approximation Error Bound

Let $\Omega \subset \mathbb{R}^d$ be an open domain. For $f \in L^1_{\mathrm{loc}}(\Omega)$, a function $h$ is the **$s$-th weak derivative** $D^s f$ (in 1D) if for every smooth test function $g \in C_c^\infty(\Omega)$ vanishing on $\partial\Omega$,
$$\int_\Omega f(x)\, g^{(s)}(x)\,\mathrm{d}x = (-1)^s \int_\Omega h(x)\, g(x)\,\mathrm{d}x.$$
The **Sobolev space** $W_p^k(\Omega)$ ($k \in \mathbb{N}_0, p \ge 1$) is the Banach space of $L^p(\Omega)$ functions whose weak derivatives up to order $k$ lie in $L^p(\Omega)$, with norm
$$\|f\|_{W_p^k(\Omega)} = \left(\sum_{|\boldsymbol{\alpha}| \le k} \int_\Omega |D^{\boldsymbol{\alpha}} f(\mathbf{x})|^p\,\mathrm{d}\mathbf{x}\right)^{1/p}.$$
For $p = 2$, $W_2^s(\Omega) = H^s(\Omega)$ is a **Hilbert space** with inner product $\langle f, g\rangle_{W_2^s} = \sum_{|\boldsymbol{\alpha}| \le s} \langle D^{\boldsymbol{\alpha}} f, D^{\boldsymbol{\alpha}} g\rangle_{L^2}$. Note that the $s$-th order **homogeneous seminorm** $|f|_{H^s} := \left(\sum_{|\boldsymbol{\alpha}| = s} \|D^{\boldsymbol{\alpha}} f\|_{L^2}^2\right)^{1/2}$ satisfies $|f|_{H^s} \le \|f\|_{W_2^s}$.

**Theorem 7.2.3 (1D & $d$-D Periodic Sobolev Fourier Truncation Bounds — `4M24.tex` L403–416 corrected):**
1. **1D Case ($[-\pi, \pi]$):** Expand a periodic $f \in H^s_{\mathrm{per}}([-\pi, \pi])$ in the orthonormal Fourier basis $\left\{\frac{1}{\sqrt{2\pi}}e^{ikx}\right\}_{k \in \mathbb{Z}}$: $f(x) = \sum_{k \in \mathbb{Z}} c_k e^{ikx}$ (fixing `4M24.tex` L403 which restricts to $k \ge 0$ and drops $|c_k|^2$). With inner product normalized by $\frac{1}{2\pi}\int_{-\pi}^\pi$, Parseval gives $\|f\|_{L^2}^2 = \sum_{k \in \mathbb{Z}} |c_k|^2$, and since $D^s e^{ikx} = (ik)^s e^{ikx}$, the seminorm squared is $|f|_{H^s}^2 = \|D^s f\|_{L^2}^2 = \sum_{k \in \mathbb{Z}} |k|^{2s} |c_k|^2 \le \|f\|_{W_2^s}^2$. For the truncated approximation $f_n(x) = \sum_{|k| \le n} c_k e^{ikx}$:
   $$\|f - f_n\|_{L^2}^2 = \sum_{|k| > n} |c_k|^2 = \sum_{|k| > n} \frac{1}{|k|^{2s}} |k|^{2s} |c_k|^2 < \frac{1}{n^{2s}} \sum_{|k| > n} |k|^{2s} |c_k|^2 \le n^{-2s} |f|_{H^s}^2 \le n^{-2s} \|f\|_{W_2^s}^2.$$
   *(Greater smoothness $s$ yields algebraically faster decay $n^{-2s}$.)*
2. **$d$-D Case ($[-\pi, \pi]^d$ — Curse of Dimensionality):** Suppose we keep a total budget of $n = (2M + 1)^d$ Fourier modes on the integer frequency cube $\|\mathbf{k}\|_\infty \le M$, so $M \approx \frac{1}{2} n^{1/d}$ (meaning any omitted frequency $\mathbf{k}$ has $\|\mathbf{k}\|_2 \ge \|\mathbf{k}\|_\infty > M$). Using $|f|_{H^s}^2 = \sum_{\mathbf{k} \in \mathbb{Z}^d} \|\mathbf{k}\|_2^{2s} |c_{\mathbf{k}}|^2$ (or $\sum_{\mathbf{k}} \|\mathbf{k}\|_\infty^{2s} |c_{\mathbf{k}}|^2$):
   $$\|f - f_n\|_{L^2}^2 = \sum_{\|\mathbf{k}\|_\infty > M} \frac{1}{\|\mathbf{k}\|_2^{2s}} \|\mathbf{k}\|_2^{2s} |c_{\mathbf{k}}|^2 \le M^{-2s} |f|_{H^s}^2 = \mathcal{O}\!\left(n^{-2s/d}\right) \|f\|_{W_2^s}^2.$$
   *(Correction to `4M24.tex` L416: the dimensional factor is $2^{2s}$ from $M \approx n^{1/d}/2$ rather than $1/d$, and the exponent $-2s/d$ captures the exact curse of dimensionality: maintaining accuracy requires $n$ to grow exponentially with $d$.)*

### Worked Example 7.2 — Dual KRR, Woodbury Check & Sobolev Mode Scaling
1. **3-Point 1D RBF KRR:** $\mathbf{x} = [0.0, 0.5, 1.0]^\top$, $\mathbf{y} = [0.0, 1.0, 0.5]^\top$, $N = 3$, $\ell = 1.0$, $\lambda = 0.1$ ($N\lambda = 0.3$).
   - Gram matrix: $K_{01} = K_{12} = e^{-0.125} \approx 0.882497$, $K_{02} = e^{-0.5} \approx 0.606531$, diagonal $1.0$.
   - **Mean-loss KRR** $(\mathbf{K} + 0.3\mathbf{I}_3)\boldsymbol{\alpha} = \mathbf{y}$:
     $\boldsymbol{\alpha}^\star \approx [-0.965897,\; 1.591162,\; -0.244884]^\top$, $\|\hat{f}\|_{\mathcal{H}}^2 = \boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha} \approx 0.411304$,
     $\hat{\mathbf{y}} = \mathbf{K}\boldsymbol{\alpha}^\star \approx [0.289769,\; 0.522651,\; 0.573465]^\top$, $J_{\mathrm{mean}} \approx 0.146872$, $\hat{f}(0.25) \approx 0.421180$.
   - **Unscaled** $(\mathbf{K} + 0.1\mathbf{I}_3)\boldsymbol{\alpha} = \mathbf{y}$ (effectively $3\times$ weaker regularization):
     $\boldsymbol{\alpha} \approx [-2.407527,\; 3.959177,\; -1.394293]^\top$, $\|\hat{f}\|_{\mathcal{H}}^2 \approx 0.920498$ (more than $2.2\times$ larger RKHS norm!), $\hat{f}(0.25) \approx 0.451443$.
   - **Woodbury check** with $\boldsymbol{\phi}(x) = [1, \sqrt{2}x, x^2]^\top$ ($k(x,x') = (1+xx')^2$):
     $\mathbf{w}_{\mathrm{primal}} = (\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + 0.3\mathbf{I}_3)^{-1}\boldsymbol{\Phi}^\top\mathbf{y} \approx [0.256906,\; 0.391047,\; -0.141860]^\top = \boldsymbol{\Phi}^\top \boldsymbol{\alpha}_{\mathrm{dual}}$ to machine precision ($<10^{-12}$).
2. **Sobolev Mode Count Scaling ($s = 2$, target factor $n^{-2s/d} \le 10^{-4}$, i.e., $L^2$ error $\le 10^{-2}|f|_{H^2}$):**

   | Dimension $d$ | Convergence exponent $-2s/d$ | Required modes $n \ge (10^4)^{d/(2s)}$ |
   |---:|---:|---:|
   | $1$ | $-4.0$ | $10$ |
   | $2$ | $-2.0$ | $100$ |
   | $4$ | $-1.0$ | $10{,}000$ |
   | $10$ | $-0.4$ | $10^{10}$ |

   Concrete 1D sanity check: for $f(x) = \sum_{k=1}^{500} k^{-3}\sin(kx)$ with $s = 2, n = 10$, the ratio $\|f - f_{10}\|_{L^2}^2 / |f|_{H^2}^2 \approx 9.4315 \times 10^{-7} < 10^{-4} = n^{-2s}$.

---

## `07.3` Multiclass Kernel Perceptron (OvA, OvO) & Random Fourier Features (Rahimi & Recht)

### 1. Primal & Kernelized Binary Perceptron + Novikoff's Mistake Bound

For binary labels $y_n \in \{-1, +1\}$, initialize $\mathbf{w} = \mathbf{0}, b = 0$ (or equivalently $\alpha_n = 0$ for all $n$):
- **Primal update** (when $y_n(\mathbf{w}^\top\mathbf{x}_n + b) \le 0$): $\mathbf{w} \leftarrow \mathbf{w} + y_n\mathbf{x}_n$, $b \leftarrow b + y_n$.
- **Dual / kernelized representation:** Since $\mathbf{w} = \sum_{n=1}^N \alpha_n y_n \mathbf{x}_n$ where $\alpha_n \in \mathbb{N}_0$ counts the mistakes made on sample $n$, replacing $\mathbf{x}_n^\top\mathbf{x}_m$ by $k(\mathbf{x}_n, \mathbf{x}_m)$ gives:
  $$\text{if } y_n\!\left(\sum_{m=1}^N \alpha_m y_m k(\mathbf{x}_m, \mathbf{x}_n) + b\right) \le 0: \qquad \alpha_n \leftarrow \alpha_n + 1, \quad b \leftarrow b + y_n.$$
  At test time: $\hat{y}(\mathbf{x}_*) = \mathrm{sign}\!\left(\sum_{n=1}^N \alpha_n y_n k(\mathbf{x}_n, \mathbf{x}_*) + b\right)$.

**Theorem 7.3.1 (Novikoff's Mistake Bound, 1962):** For the homogeneous Perceptron ($b = 0$, or folding $1$ into $\boldsymbol{\phi}(\mathbf{x})$), suppose $\|\boldsymbol{\phi}(\mathbf{x}_n)\|_2 \le R$ for all $n$ and there exists a unit vector $\mathbf{w}^\star$ ($\|\mathbf{w}^\star\|_2 = 1$) separating the data with margin $y_n (\mathbf{w}^\star)^\top \boldsymbol{\phi}(\mathbf{x}_n) \ge \gamma_{\mathrm{m}} > 0$ for all $n$. Then the Perceptron makes at most
$$M_{\mathrm{mistakes}} \le \left(\frac{R}{\gamma_{\mathrm{m}}}\right)^2$$
mistakes before converging to zero training error.

*Proof:* Start at $\mathbf{w}^{(0)} = \mathbf{0}$. On the $t$-th mistake on sample $(\mathbf{x}_{n_t}, y_{n_t})$, $\mathbf{w}^{(t)} = \mathbf{w}^{(t-1)} + y_{n_t}\boldsymbol{\phi}(\mathbf{x}_{n_t})$:
1. **Lower bound on alignment:** $(\mathbf{w}^\star)^\top \mathbf{w}^{(t)} = (\mathbf{w}^\star)^\top \mathbf{w}^{(t-1)} + y_{n_t}(\mathbf{w}^\star)^\top\boldsymbol{\phi}(\mathbf{x}_{n_t}) \ge (\mathbf{w}^\star)^\top\mathbf{w}^{(t-1)} + \gamma_{\mathrm{m}} \implies (\mathbf{w}^\star)^\top\mathbf{w}^{(t)} \ge t\gamma_{\mathrm{m}}$.
2. **Upper bound on norm²:** Because $y_{n_t}(\mathbf{w}^{(t-1)})^\top\boldsymbol{\phi}(\mathbf{x}_{n_t}) \le 0$,
   $$\|\mathbf{w}^{(t)}\|_2^2 = \|\mathbf{w}^{(t-1)}\|_2^2 + 2 y_{n_t}(\mathbf{w}^{(t-1)})^\top\boldsymbol{\phi}(\mathbf{x}_{n_t}) + \|\boldsymbol{\phi}(\mathbf{x}_{n_t})\|_2^2 \le \|\mathbf{w}^{(t-1)}\|_2^2 + R^2 \implies \|\mathbf{w}^{(t)}\|_2^2 \le t R^2.$$
3. **Cauchy–Schwarz:** $t\gamma_{\mathrm{m}} \le (\mathbf{w}^\star)^\top \mathbf{w}^{(t)} \le \|\mathbf{w}^\star\|_2 \|\mathbf{w}^{(t)}\|_2 \le \sqrt{t}\,R \implies t \le (R / \gamma_{\mathrm{m}})^2$. $\square$

### 2. Multiclass Kernel Perceptron: OvA & OvO (Transcribed & Fixed from `E-P1-17` PNGs)

For $K$ classes with arbitrary labels $\mathcal{C} = \{c_0, \ldots, c_{K-1}\}$ (mapped via `class_to_idx` so non-contiguous labels like $\{1, 2, 3\}$ do not crash — fixing `E-P0-24`), we store signed dual coefficients $\boldsymbol{\alpha} \in \mathbb{R}^{C_{\mathrm{clf}} \times N}$ (absorbing the binary label sign into $\alpha$).

#### (a) Multiclass OvA / Kesler–Crammer–Singer Kernel Perceptron
*Clean transcription of `DSML/COMP0078` `1. One-vs-All Kernel Perceptron.ipynb` C11 PNG (`E-P1-17`), fixing label-set typo (`{-1, +1}` → `{c_0,...,c_{K-1}}`), off-by-one loop (`0..K` → `0..K-1`), and matrix indexing (`α^(j)_t`):*

1. **Input:** $\{(\mathbf{x}_1, y_1), \ldots, (\mathbf{x}_N, y_N)\}$, kernel $k$, epochs $E$, classes $\{0, \ldots, K-1\}$.
2. **Initialize:** $\boldsymbol{\alpha} = \mathbf{0} \in \mathbb{R}^{K \times N}$.
3. For $\text{epoch} = 1, \ldots, E$ and $t = 1, \ldots, N$:
   - Compute confidence for each class $j \in \{0, \ldots, K-1\}$: $s_j = \sum_{m=1}^N \alpha_{j,m}\,k(\mathbf{x}_m, \mathbf{x}_t)$.
   - Predict $\hat{y}_t = \arg\max_{j \in \{0,\ldots,K-1\}} s_j$.
   - If $\hat{y}_t \neq y_t$ (**Crammer–Singer / Kesler multiclass update**):
     $$\alpha_{y_t,\,t} \leftarrow \alpha_{y_t,\,t} + 1, \qquad \alpha_{\hat{y}_t,\,t} \leftarrow \alpha_{\hat{y}_t,\,t} - 1.$$

*(Contrast with **independent binary OvA**, which updates every classifier $j$ independently whenever $y_{t,j} s_j \le 0$ with $y_{t,j} = +1$ if $y_t = j$ else $-1$. Note that the C11 PNG actually specifies the multiclass Crammer–Singer update!)*

#### (b) One-vs-One (OvO) Kernel Perceptron
*Clean transcription of `DSML/COMP0078` `2. One-vs-One Kernel Perceptron.ipynb` C13 PNG (`E-P1-17`), correcting the off-by-one loop, class labels, and critically contrasting the **buggy majority-vote update** with the **true per-pair mistake-driven update** (`E-P0-24`):*

There are $P = \binom{K}{2} = \frac{K(K-1)}{2}$ ordered class pairs $\{(c_p^+, c_p^-)\}_{p=0}^{P-1}$ (with $c_p^+ < c_p^-$), and $\boldsymbol{\alpha} \in \mathbb{R}^{P \times N}$. At test time, each pair $p$ casts a vote for $c_p^+$ if $s_p(\mathbf{x}_*) = \sum_{m=1}^N \alpha_{p,m} k(\mathbf{x}_m, \mathbf{x}_*) \ge 0$ else $c_p^-$, and $\hat{y}(\mathbf{x}_*)$ is the class with the most votes (tie-breaking deterministically).

- **True Per-Pair Mistake-Driven Update (correct):** For each training sample $(\mathbf{x}_t, y_t)$ and each pair $p = (c_p^+, c_p^-)$ containing $y_t$, let $y_{t,p} = +1$ if $y_t = c_p^+$ else $-1$. Compute $s_p(\mathbf{x}_t) = \sum_{m=1}^N \alpha_{p,m} k(\mathbf{x}_m, \mathbf{x}_t)$. Update **that pair only** iff that pair made a mistake:
  $$\text{if } y_{t,p}\, s_p(\mathbf{x}_t) \le 0: \qquad \alpha_{p,t} \leftarrow \alpha_{p,t} + y_{t,p}.$$
- **Upstream Buggy Majority-Vote Update (`comp0078/OvO-poly` C2 & C13 PNG):** Updates *all* $K-1$ pairs involving $y_t$ whenever the global majority vote $\hat{y}_t \neq y_t$ — corrupting pairs that were already right, and failing to tighten margins of wrong pairs whenever the majority vote happens to be right!

> **Polynomial kernel mismatch (`E-P0-31`):** `sklearn.metrics.pairwise.polynomial_kernel(X, Y, degree=d)` defaults to `gamma=1/D, coef0=1`, computing $(\frac{1}{D}\mathbf{x}^\top\mathbf{y} + 1)^d$ (**inhomogeneous**). To match the **homogeneous** polynomial kernel $(\mathbf{x}^\top\mathbf{y})^d$, you must explicitly pass `gamma=1.0, coef0=0.0` (or compute `(X @ Y.T) ** d`).

### 3. Random Fourier Features (Rahimi & Recht, 2007/2008)

Exact kernel methods require $\mathcal{O}(N^2)$ memory and $\mathcal{O}(N^3)$ solve time. **Random Fourier Features (RFF)** (also called *Random Kitchen Sinks*) invert Bochner's theorem (Theorem 7.0.3) by Monte Carlo sampling an explicit low-dimensional map $\mathbf{z} : \mathbb{R}^D \to \mathbb{R}^K$ ($K \ll N$) such that $k(\mathbf{x}, \mathbf{x}') \approx \mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')$.

**Exact Unbiasedness Proof:** Draw $\boldsymbol{\omega}_r \stackrel{\text{i.i.d.}}{\sim} p(\boldsymbol{\omega})$ (the spectral density of $k$) and $b_r \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}[0, 2\pi]$ for $r = 1, \ldots, K$, and define
$$z_r(\mathbf{x}) = \sqrt{\frac{2}{K}}\,\cos\!\bigl(\boldsymbol{\omega}_r^\top \mathbf{x} + b_r\bigr).$$
By the product-to-sum identity $2\cos(A)\cos(B) = \cos(A - B) + \cos(A + B)$:
$$\begin{aligned}
\mathbb{E}_{\boldsymbol{\omega}, b}\!\bigl[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')\bigr]
&= \frac{1}{K}\sum_{r=1}^K \mathbb{E}_{\boldsymbol{\omega}_r, b_r}\!\Bigl[\cos\!\bigl(\boldsymbol{\omega}_r^\top(\mathbf{x} - \mathbf{x}')\bigr) + \cos\!\bigl(\boldsymbol{\omega}_r^\top(\mathbf{x} + \mathbf{x}') + 2b_r\bigr)\Bigr].
\end{aligned}$$
Because $2b_r \sim \mathcal{U}[0, 4\pi]$ covers two full periods of cosine, $\mathbb{E}_{b_r}[\cos(\theta + 2b_r)] = 0$ identically for every $\theta \in \mathbb{R}$. By Bochner's theorem,
$$\mathbb{E}_{\boldsymbol{\omega}, b}\!\bigl[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')\bigr] = \mathbb{E}_{\boldsymbol{\omega}}\!\bigl[\cos(\boldsymbol{\omega}^\top(\mathbf{x} - \mathbf{x}'))\bigr] = k(\mathbf{x}, \mathbf{x}').$$

**Gaussian / SE Kernel Spectral Density:** For $k_{\mathrm{SE}}(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\frac{\|\mathbf{x}-\mathbf{x}'\|_2^2}{2\ell^2}\right)$, recall the characteristic function of a multivariate Gaussian: if $\boldsymbol{\omega} \sim \mathcal{N}(\mathbf{0}, \ell^{-2}\mathbf{I}_D)$, then $\mathbb{E}[e^{i\boldsymbol{\omega}^\top\boldsymbol{\delta}}] = \exp\!\left(-\frac{1}{2}\ell^{-2}\|\boldsymbol{\delta}\|_2^2\right) = k_{\mathrm{SE}}(\mathbf{x}, \mathbf{x}')$. Thus $A_{rj} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \ell^{-2})$ and $b_r \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}[0, 2\pi]$ (`COMP0081` uses $\ell = 1$, i.e., $A_{rj} \sim \mathcal{N}(0,1)$, and omits the $\sqrt{2/K}$ scale factor since linear logistic regression absorbs scalar scaling into $\mathbf{w}$ and regularization).

**Variance, Rate & Complexity:** Since each term $\zeta_r = 2\cos(\boldsymbol{\omega}_r^\top\mathbf{x}+b_r)\cos(\boldsymbol{\omega}_r^\top\mathbf{x}'+b_r) \in [-2, 2]$ is bounded and i.i.d., $\mathrm{Var}[\mathbf{z}(\mathbf{x})^\top\mathbf{z}(\mathbf{x}')] = \mathrm{Var}[\zeta_1]/K = \mathcal{O}(K^{-1})$, giving pointwise RMSE $\mathcal{O}(K^{-1/2})$ (and uniform convergence over compact sets via covering numbers). Solving primal linear Ridge/logistic regression on $\mathbf{Z} \in \mathbb{R}^{N \times K}$ reduces training cost from $\mathcal{O}(N^3)$ time / $\mathcal{O}(N^2)$ memory to **$\mathcal{O}(NK^2 + K^3)$ time / $\mathcal{O}(NK)$ memory** (with $\mathcal{O}(DK)$ inference per test point).

### Worked Example 7.3 — 3-Class OvO Update Trace & RFF Approximation Table
1. **OvO Trace (Linear Kernel, 1 Epoch):** $\mathbf{x}_0 = (1, 0)^\top, y_0 = 0$; $\mathbf{x}_1 = (0.8, 0.6)^\top, y_1 = 1$; $\mathbf{x}_2 = (-1, 0)^\top, y_2 = 2$. Pairs: $p_0=(0,1), p_1=(0,2), p_2=(1,2)$.
   - **True per-pair update:**
     - $t=0$ ($y=0$): pairs $(0,1)$ and $(0,2)$ have $s=0 \implies$ update $\alpha_{0,0}=+1, \alpha_{1,0}=+1$.
     - $t=1$ ($y=1$): pair $(0,1)$ has $s_0 = 0.8 \implies y_{1,0} s_0 = -0.8 \le 0 \implies \alpha_{0,1}=-1$; pair $(1,2)$ has $s_2=0 \implies \alpha_{2,1}=+1$.
     - $t=2$ ($y=2$): pair $(0,2)$ has $s_1 = -1.0 \implies y_{2,1} s_1 = (-1)(-1)=+1 > 0$ (**no update!**); pair $(1,2)$ has $s_2 = -0.8 \implies y_{2,2} s_2 = +0.8 > 0$ (**no update!**).
     - Final $\boldsymbol{\alpha}_{\mathrm{true}} = \begin{bmatrix}1 & -1 & 0\\ 1 & 0 & 0\\ 0 & 1 & 0\end{bmatrix}$.
   - **Buggy majority-vote update** (ties broken toward smallest class index):
     - $t=0$ ($y=0$): all scores $0$, votes `{0:2, 1:1, 2:0}`, predicts `0 == y` (**skips updating pairs $(0,1), (0,2)$!**).
     - $t=1$ ($y=1$): predicts `0 != 1`, updates $\alpha_{0,1}=-1, \alpha_{2,1}=+1$.
     - $t=2$ ($y=2$): scores $[0.8, 0, -0.8]$, votes `{0:2, 1:0, 2:1}`, predicts `0 != 2`, updates $\alpha_{1,2}=-1, \alpha_{2,2}=-1$.
     - Final $\boldsymbol{\alpha}_{\mathrm{bug}} = \begin{bmatrix}0 & -1 & 0\\ 0 & 0 & -1\\ 0 & 1 & -1\end{bmatrix} \neq \boldsymbol{\alpha}_{\mathrm{true}}$.
2. **RFF Convergence** for $k_{\mathrm{SE}}([1,0]^\top, [0,1]^\top; \ell=1) = e^{-1} \approx 0.367879$ (20 independent trials, Python `random.Random(42)`):

   | Feature count $K$ | Trial-0 estimate $\mathbf{z}(\mathbf{x})^\top\mathbf{z}(\mathbf{x}')$ | 20-trial RMSE |
   |---:|---:|---:|
   | $20$ | $0.605992$ | $0.151314$ |
   | $80$ | $0.370635$ | $0.104367$ |
   | $500$ | $0.358660$ | $0.034157$ |
   | $2000$ | $0.357850$ | $0.026221$ |

   RMSE shrinks by $\approx 5.8\times$ when $K$ increases $100\times$ (consistent with $\mathcal{O}(K^{-1/2}) = 0.1\times$ up to finite-trial sampling variance).

---

## `07.4` Structured Data Kernels: String, Collins–Duffy Tree, Random-Walk/WL Graph & Fisher Kernels

### 1. String Kernels ($k$-Spectrum & Gap-Weighted Subsequence)

Let $\mathcal{A}$ be a finite alphabet and $\mathcal{A}^\star$ the set of all finite strings. Map each string $x$ to a feature vector $\boldsymbol{\phi}(x) = (\phi_s(x))_{s \in \mathcal{A}^\star}$, yielding $k(x, x') = \sum_{s \in \mathcal{A}^\star} \phi_s(x)\phi_s(x')$:
- **$k$-spectrum kernel:** $\phi_s(x)$ counts the exact contiguous occurrences of every length-$k$ substring $s \in \mathcal{A}^k$ in $x$. When $k = 1$, this is the **bag-of-characters / bag-of-words** kernel. Larger $k$ yields sparser, more discriminative matches.
- **Gap-weighted subsequence kernel:** $\phi_s(x)$ sums over all strictly increasing index tuples $\mathbf{i} = (i_1 < \cdots < i_k)$ with $x_{\mathbf{i}} = s$, weighted by decay $\lambda_{\mathrm{gap}} \in (0, 1)$. Two standard conventions exist in the literature:
  1. **Gap-count convention (`MLMI/4F10/04`):** weight $= \lambda_{\mathrm{gap}}^{\,g(\mathbf{i})}$ where $g(\mathbf{i}) = (i_k - i_1 + 1) - k$ is the number of internal gaps.
  2. **Span-length convention (Lodhi et al., 2002):** weight $= \lambda_{\mathrm{gap}}^{\,l(\mathbf{i})}$ where $l(\mathbf{i}) = i_k - i_1 + 1 = g(\mathbf{i}) + k$.
  These differ only by a global constant factor: $k_{\mathrm{span}}(x, x') = \lambda_{\mathrm{gap}}^{2k}\,k_{\mathrm{gap}}(x, x')$.

### 2. Collins–Duffy Subset Tree Kernel (Dynamic Programming)

Given two rooted ordered labeled trees $\mathcal{T}_a, \mathcal{T}_b$ with node sets $\mathcal{V}_a, \mathcal{V}_b$:
- A **subtree** selects a node and *all* its descendants down to the leaves.
- A **subset tree** selects a node and a connected fragment of descendants obeying the *all-or-none rule*: for every included internal node, either *all* of its children are included or *none* are.

Let $I_t(n) = 1$ if subset tree $t$ occurs rooted at node $n$ (else $0$), and $\phi_t(\mathcal{T}) = \sum_{n \in \mathcal{V}(\mathcal{T})} I_t(n)$. Then
$$k_{\mathrm{ST}}(\mathcal{T}_a, \mathcal{T}_b) = \sum_{n_a \in \mathcal{V}_a}\sum_{n_b \in \mathcal{V}_b} f(n_a, n_b), \qquad f(n_a, n_b) := \sum_{t} I_t(n_a) I_t(n_b).$$
Define the **production rule** at node $n$ as $\mathrm{prod}(n) = (\mathrm{label}(n) \to \mathrm{label}(\mathrm{ch}(n)_1)\cdots\mathrm{label}(\mathrm{ch}(n)_r))$. The Collins–Duffy DP recurrence is:
1. If $\mathrm{prod}(n_a) \neq \mathrm{prod}(n_b)$ (different node label, child count, or ordered child labels): $f(n_a, n_b) = 0$.
2. Else if $n_a, n_b$ are **leaves** ($\mathrm{ch}(n_a) = \emptyset$):
   - Standard Collins–Duffy (non-terminal productions only): $f(n_a, n_b) = 0$.
   - `MLMI/4F10/04` variant (counting matching leaves as length-1 fragments): $f(n_a, n_b) = 1$.
3. Else (matching internal production with $r = |\mathrm{ch}(n_a)|$ children):
   $$f(n_a, n_b) = \lambda_{\mathrm{tree}} \prod_{i=1}^{r} g\bigl(\mathrm{ch}(n_a)_i,\, \mathrm{ch}(n_b)_i\bigr), \qquad g(n_1, n_2) = \begin{cases} 1, & \text{if } n_1 \text{ or } n_2 \text{ is a leaf,} \\ 1 + f(n_1, n_2), & \text{otherwise.} \end{cases}$$
*(Setting $\lambda_{\mathrm{tree}} = 1$ counts every matching subset tree equally; $0 < \lambda_{\mathrm{tree}} < 1$ down-weights large trees.)* Evaluated bottom-up with memoization, total complexity is **$\mathcal{O}(|\mathcal{V}_a|\,|\mathcal{V}_b|)$** despite exponentially many subset trees.

### 3. Graph Kernels: Random-Walk & Weisfeiler–Lehman (WL)

#### (a) Random-Walk Graph Kernel (`MLMI/4F10/04`, `Part-IIB/4F10.tex` L593 fixed)
For an unlabeled graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ with adjacency matrix $\mathbf{A}$, the $(i,j)$-th entry $[\mathbf{A}^n]_{i,j}$ counts length-$n$ walks from $i$ to $j$. Given two graphs $\mathcal{G}, \mathcal{G}'$ with adjacencies $\mathbf{A} \in \mathbb{R}^{n \times n}, \mathbf{A}' \in \mathbb{R}^{n' \times n'}$, form the **direct product graph** $\mathcal{G}_\times = (\mathcal{V}_\times, \mathcal{E}_\times)$ with:
$$\mathcal{V}_\times = \{(a, a') : a \in \mathcal{V},\; a' \in \mathcal{V}'\}, \qquad \mathcal{E}_\times = \{((a,a'), (b,b')) : (a,b) \in \mathcal{E} \text{ and } (a',b') \in \mathcal{E}'\}.$$
Its adjacency matrix is the Kronecker product $\mathbf{A}_\times = \mathbf{A} \otimes \mathbf{A}' \in \mathbb{R}^{nn' \times nn'}$ (for labeled graphs, restrict $\mathcal{V}_\times$ to label-matched vertex pairs). Common length-$n$ walks correspond bijectively to length-$n$ walks in $\mathcal{G}_\times$. Summing over all lengths $n \ge 0$ with decay $0 < \lambda_{\mathrm{rw}} < \frac{1}{\rho(\mathbf{A})\rho(\mathbf{A}')}$ and applying the Neumann series (Theorem 7.0.2):
$$k_{\mathrm{RW}}(\mathcal{G}, \mathcal{G}') = \sum_{i,j=1}^{nn'} \left[\sum_{n=0}^\infty \lambda_{\mathrm{rw}}^n \mathbf{A}_\times^n\right]_{i,j} = \mathbf{1}_{nn'}^\top \bigl(\mathbf{I}_{nn'} - \lambda_{\mathrm{rw}}\,\mathbf{A} \otimes \mathbf{A}'\bigr)^{-1} \mathbf{1}_{nn'}.$$
> **Erratum note (`E-P0-14`, `4F10.tex` L593):** `4F10.tex` drops the outer $\mathbf{1}^\top[\cdot]\mathbf{1}$ summation, returning a matrix instead of a scalar kernel value!

Equivalently, solving the linear system $(\mathbf{I}_{nn'} - \lambda_{\mathrm{rw}}\mathbf{A}\otimes\mathbf{A}')\mathbf{x} = \mathbf{1}_{nn'}$ gives $k_{\mathrm{RW}} = \mathbf{1}^\top \mathbf{x}$. Using the `vec` identity from §07.0, this reshapes into the **Sylvester matrix equation** $\mathbf{X} - \lambda_{\mathrm{rw}}\mathbf{A}'\mathbf{X}\mathbf{A}^\top = \mathbf{1}_{n'}\mathbf{1}_n^\top$, reducing naive inversion cost from **$\mathcal{O}(n^6)$** (for $n = n'$) down to **$\mathcal{O}(n^3)$** (correcting `MLMI/4F10/04` C13, which states $\mathcal{O}(n^3)$ without noting the Sylvester transformation). *Major limitation — **tottering**:* random walks can bounce back and forth across the same edge/cycle infinitely, causing small local motifs to dominate the kernel value.

#### (b) Weisfeiler–Lehman (WL) Subtree Graph Kernel
Avoids tottering and runs in **$\mathcal{O}(h|\mathcal{E}|)$** time for $h$ iterations over a pair of labeled graphs:
1. Initialize vertex labels $l^{(0)}(v)$ (all identical if graphs are unlabeled).
2. For iteration $i = 1, \ldots, h$, for every vertex $v \in \mathcal{V}$:
   - Gather and **sort** the multiset of neighbor labels $\{l^{(i-1)}(u) : u \in \mathcal{N}(v)\}$.
   - Prepend the vertex's own label $l^{(i-1)}(v)$ to form a string signature.
   - Hash/compress all distinct signatures across the dataset into unique integer IDs to assign $l^{(i)}(v)$.
3. Compute the kernel as the **sum of bag-of-labels inner products** across all iterations $i = 0, \ldots, h$:
   $$k_{\mathrm{WL}}^{(h)}(\mathcal{G}, \mathcal{G}') = \sum_{i=0}^{h} \bigl\langle \mathbf{c}^{(i)}(\mathcal{G}),\, \mathbf{c}^{(i)}(\mathcal{G}') \bigr\rangle,$$
   where $c_\sigma^{(i)}(\mathcal{G})$ counts how many vertices in $\mathcal{G}$ carry label $\sigma$ at iteration $i$. Because each iteration is a valid linear inner product, $k_{\mathrm{WL}}^{(h)}$ is automatically PSD.

### 4. Fisher Kernel (Generative → Discriminative Bridge)

To compare variable-length or complex objects using a fixed-length vector:
1. Fit a parametric generative model $p(\mathbf{x} \mid \boldsymbol{\theta})$ on training data (e.g., via MLE) to obtain $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$.
2. Define the **Fisher score vector** (gradient of the log-likelihood in nats):
   $$\mathbf{u}_{\mathbf{x}} := \nabla_{\boldsymbol{\theta}} \ln p(\mathbf{x} \mid \boldsymbol{\theta})\Big|_{\boldsymbol{\theta} = \hat{\boldsymbol{\theta}}_{\mathrm{MLE}}}.$$
3. Define the **Fisher kernel** using the Fisher information matrix $\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}_{\mathbf{x} \sim p(\cdot\mid\boldsymbol{\theta})}[\mathbf{u}_{\mathbf{x}}\mathbf{u}_{\mathbf{x}}^\top]$ (`M03`):
   $$k_{\mathrm{Fisher}}(\mathbf{x}, \mathbf{x}') = \mathbf{u}_{\mathbf{x}}^\top \mathbf{I}(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}})^{-1} \mathbf{u}_{\mathbf{x}'} \qquad \text{(information-geometric, invariant to smooth reparameterizations)}.$$
   Replacing $\mathbf{I}^{-1}$ with $\mathbf{I}_P$ yields the **naive (practical) Fisher kernel** $k_{\mathrm{naive}}(\mathbf{x}, \mathbf{x}') = \mathbf{u}_{\mathbf{x}}^\top \mathbf{u}_{\mathbf{x}'}$.

**Worked GMM Mixing-Weight Score Derivation (`MLMI/4F10/04` C14, fixing `pi_k` typo):** For $p(\mathbf{x} \mid \boldsymbol{\theta}) = \sum_{j=1}^K \pi_j p(\mathbf{x} \mid \boldsymbol{\theta}_j)$, differentiating $\ln p(\mathbf{x}\mid\boldsymbol{\theta})$ w.r.t. $\pi_k$ (unconstrained partial derivative) gives:
$$[\mathbf{u}_{\mathbf{x}}]_{\pi_k} = \frac{\partial \ln p(\mathbf{x} \mid \boldsymbol{\theta})}{\partial \pi_k}\Bigg|_{\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}} = \frac{p(\mathbf{x} \mid \hat{\boldsymbol{\theta}}_k)}{\sum_{j=1}^K \hat{\pi}_j p(\mathbf{x} \mid \hat{\boldsymbol{\theta}}_j)} = \frac{r_k(\mathbf{x})}{\hat{\pi}_k},$$
where $r_k(\mathbf{x}) = P(z = k \mid \mathbf{x}, \hat{\boldsymbol{\theta}}_{\mathrm{MLE}})$ is the posterior responsibility of component $k$ for $\mathbf{x}$. *(Note: strictly respecting the simplex constraint $\sum_{j=1}^K \pi_j = 1$ requires eliminating $\pi_K = 1 - \sum_{j=1}^{K-1}\pi_j$, yielding $\frac{\partial \ln p}{\partial \pi_k} = \frac{r_k(\mathbf{x})}{\hat{\pi}_k} - \frac{r_K(\mathbf{x})}{\hat{\pi}_K}$ for $k = 1, \ldots, K-1$.)*

### Worked Example 7.4 — Evaluating All Four Structured Kernels
1. **String Kernels** on $x = \text{"cat"}$, $x' = \text{"cart"}$:
   - *2-spectrum:* $\boldsymbol{\phi}(\text{"cat"}) = \{\text{ca}:1, \text{at}:1\}$, $\boldsymbol{\phi}(\text{"cart"}) = \{\text{ca}:1, \text{ar}:1, \text{rt}:1\} \implies k_{\mathrm{spec},2} = 1\cdot 1 = 1$.
   - *Gap-weighted ($k=2, \lambda_{\mathrm{gap}}=0.5$, gap-count):* $\text{"cat"}: \{\text{ca}:1, \text{ct}:0.5, \text{at}:1\}$; $\text{"cart"}: \{\text{ca}:1, \text{cr}:0.5, \text{ct}:0.25, \text{ar}:1, \text{at}:0.5, \text{rt}:1\}$. Dot product: $1(1) + 0.5(0.25) + 1(0.5) = 1.625000$.
   - *Lodhi span-length check:* $\lambda_{\mathrm{gap}}^{2k} \cdot 1.625 = 0.5^4 \cdot 1.625 = 0.1015625$.
2. **Collins–Duffy Subset Tree Kernel** on $\mathcal{T}_a = \text{S(NP(D,N), VP(V))}$ and $\mathcal{T}_b = \text{S(NP(D,N), VP(V,N))}$:
   - Matching internal productions: $\text{NP}\to\text{D N}$ matches at both roots ($f=1$); $\text{S}\to\text{NP VP}$ matches with $g(\text{NP},\text{NP}) = 1+1 = 2$ and $g(\text{VP},\text{VP}) = 1+0 = 1$ (since $\text{VP}\to\text{V} \neq \text{VP}\to\text{V N}$), giving $f(\text{S},\text{S}) = 2\cdot 1 = 2$.
   - Total **standard Collins–Duffy** $k_{\mathrm{ST}}(\mathcal{T}_a, \mathcal{T}_b) = 1 + 2 = 3$ (matching brute-force enumeration of the 3 common subset trees: `NP(D,N)`, `S(NP,VP)`, `S(NP(D,N),VP)`).
   - With `MLMI` leaf counting enabled, add 4 leaf matches (`D`×1, `N`×2, `V`×1) $\implies 7$.
3. **Graph Kernels:**
   - *Random-Walk* on two 2-node paths $P_2$ ($\mathbf{A} = \mathbf{A}' = \begin{bmatrix}0 & 1\\ 1 & 0\end{bmatrix}$, $\rho = 1$, $\lambda_{\mathrm{rw}} = 0.25 < 1$): every row of $\mathbf{A}_\times = \mathbf{A}\otimes\mathbf{A}' \in \mathbb{R}^{4\times 4}$ sums to $1$, so $\mathbf{A}_\times \mathbf{1}_4 = \mathbf{1}_4$ and
     $$k_{\mathrm{RW}}(P_2, P_2) = \mathbf{1}_4^\top(\mathbf{I}_4 - 0.25\mathbf{A}_\times)^{-1}\mathbf{1}_4 = \frac{4}{1 - 0.25} = \frac{16}{3} \approx 5.333333.$$
     Partial sum through walk length $n=10$ gives $5.333332$ (error $1.27 \times 10^{-6}$).
   - *1-Iteration WL* on 3-node path $P_3$ vs. triangle $K_3$ (initial label `'a'`):
     - $i=0$: $P_3 \mapsto \{\text{a}:3\}$, $K_3 \mapsto \{\text{a}:3\} \implies \text{dot} = 9$.
     - $i=1$: $P_3 \mapsto \{\text{a|a}:2,\; \text{a|a,a}:1\}$, $K_3 \mapsto \{\text{a|a,a}:3\} \implies \text{dot} = 1\cdot 3 = 3$.
     - Total $k_{\mathrm{WL}}^{(1)}(P_3, K_3) = 9 + 3 = 12$.
4. **2-Component 1D GMM Fisher Kernel:** $\hat{\pi}_1 = 0.4, \hat{\pi}_2 = 0.6$, $\mathcal{N}(0, 1)$ and $\mathcal{N}(2, 1)$, evaluated at $x_1 = 0, x_2 = 1$:
   - At $x_1 = 0$: $\mathbf{u}_1 = [p_1(0)/p(0),\, p_2(0)/p(0)]^\top \approx [2.078133,\; 0.281245]^\top$.
   - At $x_2 = 1$ (equidistant from both means, so $p_1(1) = p_2(1)$): $\mathbf{u}_2 = [1.0,\; 1.0]^\top$.
   - Check identity $\sum_k \hat{\pi}_k [\mathbf{u}_x]_{\pi_k} = 1$: $0.4(2.078133) + 0.6(0.281245) = 1.000000$.
   - Naive Fisher kernel: $k_{\mathrm{naive}}(0, 1) = \mathbf{u}_1^\top \mathbf{u}_2 \approx 2.359378$.

---

## `07.5` Decision Trees ($\mathcal{O}(n\log n)$ CART), Bagging/Random Forests & AdaBoost Exponential Bound

### 1. $\mathcal{O}(DN\log N)$ Weighted CART Regression Tree

Given weighted training data $\{(\mathbf{x}_i, y_i, w_i)\}_{i=1}^N$ normalized so $\sum_{i=1}^N w_i = 1$ ($w_i \ge 0$), a split on feature $j \in \{1, \ldots, D\}$ at threshold $c$ partitions indices into $L = \{i : x_{ij} \le c\}$ and $R = \{i : x_{ij} > c\}$. The optimal constant leaf predictions minimizing weighted squared error are the weighted means
$$T_L = \frac{\sum_{i \in L} w_i y_i}{\sum_{i \in L} w_i} = \frac{P_L}{W_L}, \qquad T_R = \frac{\sum_{i \in R} w_i y_i}{\sum_{i \in R} w_i} = \frac{P_R}{W_R},$$
where we define the three **additive sufficient statistics** on any subset $S$:
$$W_S = \sum_{i \in S} w_i, \qquad P_S = \sum_{i \in S} w_i y_i, \qquad Q_S = \sum_{i \in S} w_i y_i^2.$$
Expanding the left-side loss gives:
$$\sum_{i \in L} w_i (y_i - T_L)^2 = \sum_{i \in L} w_i y_i^2 - 2 T_L \sum_{i \in L} w_i y_i + T_L^2 \sum_{i \in L} w_i = Q_L - 2\frac{P_L^2}{W_L} + \frac{P_L^2}{W_L} = Q_L - \frac{P_L^2}{W_L}.$$
Applying the same identity to $R$ gives the total split loss:
$$\mathcal{L}(S) = \left(Q_L - \frac{P_L^2}{W_L}\right) + \left(Q_R - \frac{P_R^2}{W_R}\right).$$

**$\mathcal{O}(DN\log N)$ Algorithm & Tie-Accumulation Invariant (`E-P0-32`):**
Evaluating every candidate cut from scratch costs $\mathcal{O}(N^2)$ per feature. Instead, for each feature $j$:
1. Sort points by $x_{ij}$ in $\mathcal{O}(N\log N)$ time and precompute totals $W_{\mathrm{tot}}, P_{\mathrm{tot}}, Q_{\mathrm{tot}}$; initialize $W_L = P_L = Q_L = 0$.
2. Sweep $i = 0, \ldots, N - 2$:
   - **ALWAYS accumulate point $i$ into $(W_L, P_L, Q_L)$ FIRST**, *before* checking for ties!
   - If $x_{(i),j} = x_{(i+1),j}$, `continue` (no valid cut separates equal feature values).
   - Otherwise, compute $W_R = W_{\mathrm{tot}} - W_L$, $P_R = P_{\mathrm{tot}} - P_L$, $Q_R = Q_{\mathrm{tot}} - Q_L$ (guarding $W_L > 0, W_R > 0$), evaluate $\mathcal{L}(S)$, and update the best `(feature, cut, bestloss)` with $c = \frac{1}{2}(x_{(i),j} + x_{(i+1),j})$.

> **Critical bug fix (`E-P0-32`, `COMP0081` CW1 C10):** The upstream `sqsplit` executes `if X[i][j] == X[i+1][j]: continue` *before* accumulating point $i$ into `W_L, P_L, Q_L`! On any dataset with tied feature values, tied points are permanently lost from the left running sums, corrupting every subsequent split loss. Also, `cart()` must return a leaf when `bestloss == np.inf` (i.e., when all feature rows at a node are identical, preventing an empty split crash). *(For pure classification trees, squared loss is replaced by weighted Gini impurity $1 - \sum_k p_k^2$ or entropy $-\sum_k p_k \ln p_k$ in nats.)*

### 2. Bagging & Random Forests (Variance Reduction Proof)

Full-depth CART trees have low bias and **high variance**. **Bagging** (*bootstrap aggregating*) draws $B$ bootstrap datasets $\mathcal{D}^{(b)}$ of size $N$ with replacement from $\mathcal{D}$ and trains one tree $\hat{f}_b$ per draw. For large $N$, the probability a given training point is excluded from one bootstrap draw (*out-of-bag*, OOB) is
$$\left(1 - \frac{1}{N}\right)^N \xrightarrow{N \to \infty} e^{-1} \approx 0.3679.$$
Predict by averaging $\bar{f}_B(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^B \hat{f}_b(\mathbf{x})$.

**Variance Reduction Lemma:** Suppose the $B$ trees are identically distributed (at a fixed test point $\mathbf{x}$) with marginal variance $\sigma^2 = \mathrm{Var}[\hat{f}_b(\mathbf{x})]$ and pairwise correlation $\rho = \mathrm{Corr}(\hat{f}_b(\mathbf{x}), \hat{f}_{b'}(\mathbf{x}))$ ($b \neq b'$). Then:
$$\begin{aligned}
\mathrm{Var}[\bar{f}_B(\mathbf{x})] &= \frac{1}{B^2}\left[\sum_{b=1}^B \mathrm{Var}[\hat{f}_b(\mathbf{x})] + \sum_{b \neq b'} \mathrm{Cov}[\hat{f}_b(\mathbf{x}), \hat{f}_{b'}(\mathbf{x})]\right] \\
&= \frac{1}{B^2}\bigl[B\sigma^2 + B(B - 1)\rho\sigma^2\bigr] = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2.
\end{aligned}$$
As $B \to \infty$, the second term vanishes, leaving the irreducible correlation floor $\rho\sigma^2$. **Random Forests** extend pure bagging (note: `COMP0081`'s `forest()` performs bagging *without* feature subsampling) by sampling a random subset of $m_{\mathrm{try}} < D$ features at each split (commonly $\sqrt{D}$ for classification, $D/3$ for regression), **reducing $\rho$** and lowering variance below pure bagging.

### 3. AdaBoost & Proof of the Exponential Training-Error Bound

In contrast to bagging (averaging low-bias, high-variance deep trees), **AdaBoost** sequentially combines *high-bias, low-variance weak learners* (e.g., depth-2 or depth-3 stumps $h_t : \mathbb{R}^D \to \{-1, +1\}$) by up-weighting previously misclassified points.

**Corrected AdaBoost Algorithm (`E-P0-32`, fixing `COMP0081` MD C35 & C36):**
1. **Input:** $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$ with $y_i \in \{-1, +1\}$; max rounds $T$.
2. **Initialize** $N$ uniform weights: $w_i^{(1)} = \frac{1}{N}$ for $i = 1, \ldots, N$ *(not $w_0, \ldots, w_m$)*.
3. For $t = 1, \ldots, T$:
   - Fit weak learner $h_t(\mathbf{x}) = \mathrm{sign}(f_t(\mathbf{x}))$ on $\mathcal{D}$ with weights $\mathbf{w}^{(t)}$.
   - Compute weighted training error: $\epsilon_t = \sum_{i=1}^N w_i^{(t)}\,\mathbf{1}\bigl[h_t(\mathbf{x}_i) \neq y_i\bigr]$.
   - **Stopping condition:** If $\epsilon_t \ge \frac{1}{2}$, **break** *(upstream MD C35 reverses this to `< 1/2`!)*.
   - **Perfect-stump guard:** If $\epsilon_t = 0$, append $h_t$ with a large finite weight (e.g., $\alpha_t = 0.5\ln\frac{1 - \varepsilon}{\varepsilon}$ with $\varepsilon = 10^{-12}$, or return the single perfect learner immediately) and **break** *(prevents division by zero in C36!)*.
   - Compute learner weight: $\alpha_t = \frac{1}{2}\ln\!\left(\frac{1 - \epsilon_t}{\epsilon_t}\right) > 0$.
   - Update and normalize weights (**minus sign mandatory!**):
     $$w_i^{(t+1)} = \frac{w_i^{(t)}\exp\!\bigl(-\alpha_t y_i h_t(\mathbf{x}_i)\bigr)}{Z_t}, \qquad Z_t = \sum_{i=1}^N w_i^{(t)}\exp\!\bigl(-\alpha_t y_i h_t(\mathbf{x}_i)\bigr) = 2\sqrt{\epsilon_t(1 - \epsilon_t)}.$$
4. **Output:** $F_T(\mathbf{x}) = \sum_{t=1}^T \alpha_t h_t(\mathbf{x})$ and classifier $H(\mathbf{x}) = \mathrm{sign}(F_T(\mathbf{x}))$.

**Theorem 7.5.1 (AdaBoost Optimality & Exponential Training-Error Bound):**
Let $\gamma_t := \frac{1}{2} - \epsilon_t > 0$ be the weak learner's *edge* over random guessing. Then:
1. Unrolling the weights gives $w_i^{(T+1)} = \frac{1}{N}\,\frac{\exp(-y_i F_T(\mathbf{x}_i))}{\prod_{t=1}^T Z_t}$, and since $\sum_{i=1}^N w_i^{(T+1)} = 1$,
   $$\frac{1}{N}\sum_{i=1}^N \mathbf{1}\bigl[H(\mathbf{x}_i) \neq y_i\bigr] \le \frac{1}{N}\sum_{i=1}^N \exp\!\bigl(-y_i F_T(\mathbf{x}_i)\bigr) = \prod_{t=1}^T Z_t.$$
2. $Z_t(\alpha) = (1 - \epsilon_t)e^{-\alpha} + \epsilon_t e^{\alpha}$ is uniquely minimized by $\alpha_t = \frac{1}{2}\ln\frac{1 - \epsilon_t}{\epsilon_t}$, achieving $Z_t = 2\sqrt{\epsilon_t(1 - \epsilon_t)} = \sqrt{1 - 4\gamma_t^2}$.
3. Consequently, the training error decays exponentially in $\sum_{t=1}^T \gamma_t^2$:
   $$\frac{1}{N}\sum_{i=1}^N \mathbf{1}\bigl[H(\mathbf{x}_i) \neq y_i\bigr] \le \prod_{t=1}^T \sqrt{1 - 4\gamma_t^2} \le \exp\!\left(-2\sum_{t=1}^T \gamma_t^2\right).$$

*Proof:*
- **Part 1:** Induction on $t$ shows $w_i^{(t+1)} = \frac{w_i^{(1)} \prod_{s=1}^t e^{-\alpha_s y_i h_s(\mathbf{x}_i)}}{\prod_{s=1}^t Z_s} = \frac{e^{-y_i F_t(\mathbf{x}_i)}}{N \prod_{s=1}^t Z_s}$. Summing over $i$ gives $\frac{1}{N}\sum_i e^{-y_i F_T(\mathbf{x}_i)} = \prod_{t=1}^T Z_t$. For any misclassified point, $y_i F_T(\mathbf{x}_i) \le 0 \implies e^{-y_i F_T(\mathbf{x}_i)} \ge 1$, so $\mathbf{1}[H(\mathbf{x}_i) \neq y_i] \le e^{-y_i F_T(\mathbf{x}_i)}$ pointwise.
- **Part 2:** Split $Z_t(\alpha)$ into correct ($y_i h_t(\mathbf{x}_i) = +1$, total weight $1 - \epsilon_t$) and incorrect ($y_i h_t(\mathbf{x}_i) = -1$, total weight $\epsilon_t$) points: $Z_t(\alpha) = (1 - \epsilon_t)e^{-\alpha} + \epsilon_t e^{\alpha}$. Differentiating: $Z_t'(\alpha) = -(1 - \epsilon_t)e^{-\alpha} + \epsilon_t e^{\alpha} = 0 \iff e^{2\alpha} = \frac{1-\epsilon_t}{\epsilon_t} \iff \alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$. Since $Z_t''(\alpha) = Z_t(\alpha) > 0$, this is the unique global minimum. Substituting gives:
  $$Z_t = (1 - \epsilon_t)\sqrt{\frac{\epsilon_t}{1 - \epsilon_t}} + \epsilon_t\sqrt{\frac{1 - \epsilon_t}{\epsilon_t}} = 2\sqrt{\epsilon_t(1 - \epsilon_t)} = \sqrt{4\left(\tfrac{1}{2}-\gamma_t\right)\left(\tfrac{1}{2}+\gamma_t\right)} = \sqrt{1 - 4\gamma_t^2}.$$
- **Part 3:** Using the elementary inequality $1 + u \le e^u$ with $u = -4\gamma_t^2$ gives $\sqrt{1 - 4\gamma_t^2} \le (e^{-4\gamma_t^2})^{1/2} = e^{-2\gamma_t^2}$. Multiplying across $t = 1, \ldots, T$ finishes the proof. $\square$

### Worked Example 7.5 — CART Tied-Split Bug & 2-Round AdaBoost by Hand
1. **Tied-Feature CART Split:** $x = [1, 2, 2, 2, 4]$, $y = [1, 2, 3, 4, 10]$, uniform $w_i = 0.2$. Only two distinct cut locations exist: $c = 1.5$ (between $1$ and $2$) and $c = 3.0$ (between $2$ and $4$).
   - At $c = 1.5$: $L = \{0\}$ (loss $0$), $R = \{1,2,3,4\}$ (weighted mean $4.75$, loss $0.2[(2-4.75)^2+(3-4.75)^2+(4-4.75)^2+(10-4.75)^2] = 7.75$).
   - At $c = 3.0$: $L = \{0,1,2,3\}$ (mean $2.5$, loss $0.2[1.5^2+0.5^2+0.5^2+1.5^2] = 1.00$), $R = \{4\}$ (loss $0$).
   - **Fixed `sqsplit`** accumulates indices $1, 2$ before skipping ties $\implies$ reports `(1.5: 7.75, 3.0: 1.00)`, selecting optimal cut **$c = 3.0$**.
   - **Buggy `COMP0081` C10 `sqsplit`** skips updating sums on indices $1, 2$ $\implies$ computes **`8.50`** at $c = 3.0$ and **wrongly picks $c = 1.5$**!
2. **2-Round AdaBoost** on 4 points with $\mathbf{y} = [+1, +1, -1, -1]$, $\mathbf{w}^{(1)} = [0.25, 0.25, 0.25, 0.25]$:
   - **Round 1:** stump $\mathbf{h}_1 = [+1, +1, +1, -1]$ (misses index 2 only):
     $\epsilon_1 = 0.25$, $\alpha_1 = \frac{1}{2}\ln 3 \approx 0.549306$, $Z_1 = 2\sqrt{0.25\cdot 0.75} = \frac{\sqrt{3}}{2} \approx 0.866025$.
     Updated weights: $w_i^{(2)} = \frac{0.25\cdot 3^{\pm 1/2}}{\sqrt{3}/2} \implies \mathbf{w}^{(2)} = \left[\frac{1}{6},\; \frac{1}{6},\; \frac{1}{2},\; \frac{1}{6}\right]$ (sum $= 1$).
     Check: $\frac{1}{4}\sum_i e^{-y_i F_1(x_i)} = \frac{3/\sqrt{3} + \sqrt{3}}{4} = \frac{\sqrt{3}}{2} = Z_1$ (exact!).
   - **Round 2:** stump $\mathbf{h}_2 = [+1, -1, -1, -1]$ (misses index 1 only):
     $\epsilon_2 = w_1^{(2)} = \frac{1}{6} \approx 0.166667$, $\alpha_2 = \frac{1}{2}\ln 5 \approx 0.804719$, $Z_2 = 2\sqrt{\frac{1}{6}\cdot\frac{5}{6}} = \frac{\sqrt{5}}{3} \approx 0.745356$.
     Updated weights: $\mathbf{w}^{(3)} = [0.1,\; 0.5,\; 0.3,\; 0.1]$ (sum $= 1$).
     Exact exponential loss identity: $\frac{1}{4}\sum_i e^{-y_i F_2(x_i)} = Z_1 Z_2 = \frac{\sqrt{15}}{6} \approx 0.645497$.

---

## Companion Lab (`L08`) — *Dual KRR, RKHS & Multiclass Kernel Perceptron*

> **Runtime Note:** Third-party package execution (`numpy`, `scipy`, `matplotlib`, `tabulate`) is tagged **`[RUNTIME UNVERIFIED — offline VM]`**; all Python blocks were syntax-verified with `ast.parse` and `py_compile`, and core numerical logic was verified in pure Python 3.12 stdlib.

### Environment & Data Setup
- **Stack:** Python 3.10+, `numpy`, `scipy` (`scipy.spatial.distance.cdist` / `distance_matrix`), `matplotlib`, optional `tabulate`.
- **Datasets & Paths:** Set `DATA_DIR = Path(os.environ.get("COMP0078_DATA_DIR", "data"))`. Place `Boston-filtered.csv` (506 rows, 12 features + `MEDV`) and `zipcombo.dat` (9,298 rows, 1 integer label + 256 pixel features) in `DATA_DIR`. Synthetic fallback generators are included so every milestone runs standalone if datasets are absent.
- **Fixes Applied:** `E-P0-18` (RKHS norm vs. $L_2$), `E-P0-24` (`OvA-poly` `SyntaxError`/`TypeError`, `OvO` wrong pair update & arbitrary-label indexing, unpaired KRR CV, missing $N$ factor in KRR, `std * 100`, tail-dropping k-fold splits), `E-P0-31` (explicit homogeneous vs. inhomogeneous polynomial kernel), `E-P1-17` (Algorithm 1 & 2 PNGs fixed).

### Milestone 1 — 1D RKHS Kernel Ridge Regression (`4M24/Lecture_08.ipynb`)
- **Task:**
  1. Generate $N = 10$ noisy samples on $[0, 1]$ from $g(x) = 2x + \sin(10x) + 2 + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, 0.1^2)$) and a dense grid $\mathbf{d} \in \mathbb{R}^{100}$.
  2. Implement `rbf_kernel(X1, X2, ell)` using $k_{\mathrm{SE}}(\mathbf{x}, \mathbf{x}') = \exp(-\|\mathbf{x}-\mathbf{x}'\|_2^2/(2\ell^2))$ (clamping squared distances at `>= 0.0` against float round-off).
  3. Solve $(\mathbf{K} + N\lambda\mathbf{I}_N)\boldsymbol{\alpha} = \mathbf{y}$ using `np.linalg.solve` (with `rcond=None` `lstsq` fallback if singular) and compute the squared RKHS norm $\|\hat{f}\|_{\mathcal{H}}^2 = \boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha}$ (not $\|\hat{f}\|_{L^2}^2$!).
  4. Sweep $\ell \in \{0.02, 0.1, 1.0\}$ and $\lambda \in \{10^{-3}, 10^{-2}, 10\}$ on both $g(x)$ and the linear ramp $g(x) = x$.
- **Expected Shapes & Outputs:** `K.shape == (10, 10)`, `alpha.shape == (10,)`, `y_hat.shape == (100,)`; optimality residual $\|\mathbf{K}[(\mathbf{K} + N\lambda\mathbf{I}_N)\boldsymbol{\alpha} - \mathbf{y}]\|_2 < 10^{-10}$.

### Milestone 2 — Paired 5-Fold CV Dual KRR Grid (`ucl-ml-msc/comp0078/1.3`)
- **Task:**
  1. Implement `kfold_indices(n_samples, n_splits=5, shuffle=True, seed=0)` preserving **all** `n_samples % n_splits` tail samples (use `np.array_split`).
  2. Pre-generate the 5 validation fold splits **once** per outer split (`E-P0-24`: identical paired folds across every $(\lambda, \ell)$ pair!).
  3. Run grid search over $\lambda \in \{2^{-40}, \ldots, 2^{-26}\}$ and $\ell \in \{2^{7.0}, 2^{7.5}, \ldots, 2^{13.0}\}$ solving $(\mathbf{K}_{\mathrm{train}} + N_{\mathrm{fold}}\lambda\mathbf{I})\boldsymbol{\alpha} = \mathbf{y}_{\mathrm{train}}$ (reporting both mean-loss $\lambda$ and sum-loss $\lambda_{\mathrm{sum}} = N_{\mathrm{fold}}\lambda$ clearly).
- **Expected Shapes & Outputs:** `X_train.shape == (338, 12)` (2/3 of 506), `mse_grid.shape == (15, 13)`, all fold indices disjoint whose union has exact size `len(X_train)`.

### Milestone 3 — Multiclass Kernel Perceptron: OvA & Fixed OvO (`comp0078/CW2`)
- **Task:**
  1. Implement `poly_kernel(X1, X2, degree, homogeneous=True, coef0=1.0, gamma=1.0)` explicitly separating homogeneous $(\mathbf{x}^\top\mathbf{x}')^d$ from inhomogeneous $(\gamma\mathbf{x}^\top\mathbf{x}' + c_0)^d$ (`E-P0-31`).
  2. Implement `MultiKernelPerceptronOVA` (clean `kernel_type='g'`/`'p'`, `kernel_param=...`, Crammer–Singer update) and `MultiKernelPerceptronOVO` (mapping arbitrary class labels via `class_to_idx`, storing $P = \binom{K}{2}$ pairs, updating **only** pairs where $y_{t,p} s_p(\mathbf{x}_t) \le 0$ — fixing `E-P0-24`).
  3. Evaluate 5-epoch CV over degrees $d \in \{1,\ldots,7\}$ and Gaussian widths $c = 1/(2\ell^2) \in \{0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5\}$, reporting **both** mean and std multiplied by `100` (`%`), plus a row-normalized $K \times K$ confusion matrix.
- **Expected Shapes & Outputs:** On USPS `zipcombo.dat`: `X.shape == (9298, 256)`, OvA `alpha.shape == (10, N_tr)`, OvO `alpha.shape == (45, N_tr)`, confusion matrix rows sum to `100.0%` (for non-empty classes).

---

### Standalone Verification Script (`verify_lab_08.py`)

```python
"""verify_lab_08.py — Standalone verification checks for Lab L08 [RUNTIME UNVERIFIED — offline VM]."""
import math
import numpy as np


def verify_all(sol):
    # M1: RKHS KRR optimality & norm identity
    x = np.linspace(0.0, 1.0, 10)[:, None]
    y = 2.0 * x[:, 0] + np.sin(10.0 * x[:, 0]) + 2.0
    K = sol.rbf_kernel(x, x, ell=0.1)
    lam = 0.01
    alpha, rkhs_norm2 = sol.fit_krr(K, y, lam=lam, mean_loss=True)
    res = K @ ((K + len(y) * lam * np.eye(len(y))) @ alpha - y)
    assert alpha.shape == (10,) and np.linalg.norm(res) < 1e-10
    assert math.isclose(rkhs_norm2, float(alpha @ K @ alpha), rel_tol=1e-12)

    # M2: Tail-preserving k-fold splits & paired CV consistency
    folds = list(sol.kfold_indices(n_samples=103, n_splits=5, shuffle=True, seed=7))
    val_union = np.concatenate([va for _, va in folds])
    assert len(val_union) == 103 and len(np.unique(val_union)) == 103
    sizes = sorted(len(va) for _, va in folds)
    assert sizes == [20, 20, 21, 21, 21]

    # M2b: Paired CV grid executes cleanly with exact shape
    rng = np.random.default_rng(0)
    X_syn = rng.normal(size=(60, 4))
    y_syn = np.sin(X_syn[:, 0]) + 0.1 * rng.normal(size=60)
    best_lam, best_ell, grid = sol.cv_krr_paired(
        X_syn, y_syn, lam_grid=[1e-3, 1e-1], ell_grid=[0.5, 2.0], n_splits=5, seed=3
    )
    assert grid.shape == (2, 2) and best_lam in (1e-3, 1e-1) and best_ell in (0.5, 2.0)

    # M3: Homogeneous vs inhomogeneous polynomial kernel
    A = np.array([[1.0, 2.0], [3.0, 0.0]])
    Kh = sol.poly_kernel(A, A, degree=2, homogeneous=True)
    Ki = sol.poly_kernel(A, A, degree=2, homogeneous=False, coef0=1.0, gamma=0.5)
    assert np.allclose(Kh, (A @ A.T) ** 2)
    assert np.allclose(Ki, (0.5 * (A @ A.T) + 1.0) ** 2)
    assert not np.allclose(Kh, Ki)

    # M3b: Arbitrary non-contiguous class labels {1, 2, 5} & true OvO pair update
    X_3 = np.array([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0]])
    y_3 = np.array([1, 2, 5])
    ovo = sol.MultiKernelPerceptronOVO(
        X_3, y_3, kernel_type="p", kernel_param=1, epochs=1, homogeneous=True
    )
    tr_err = ovo.train()
    assert ovo.alpha.shape == (3, 3)
    expected_alpha = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert np.allclose(ovo.alpha, expected_alpha), f"Got:\n{ovo.alpha}"
    assert 0.0 <= tr_err <= 100.0

    # M3c: OvA percentage std formatting sanity check
    ova = sol.MultiKernelPerceptronOVA(
        X_3, y_3, kernel_type="g", kernel_param=0.5, epochs=5
    )
    ova.train()
    assert np.array_equal(ova.predict(X_3), y_3)
    mean_pct, std_pct = sol.error_stats_pct(np.array([0.02, 0.04, 0.06]))
    assert math.isclose(mean_pct, 4.0) and math.isclose(std_pct, math.sqrt(8.0 / 3.0))
    print("verify_lab_08: ALL CHECKS PASSED!")
```

---

### Collapsed Reference Solutions (`L08`)

<details>
<summary><strong>Click to expand complete modernized reference solutions for Lab L08</strong></summary>

```python
"""l08_solutions.py — Modernized reference solutions for Lab L08 [RUNTIME UNVERIFIED — offline VM]."""
import os
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, ell: float) -> np.ndarray:
    """SE/RBF kernel k(x, x') = exp(-||x - x'||^2 / (2 * ell^2))."""
    X1 = np.atleast_2d(np.asarray(X1, dtype=float))
    X2 = np.atleast_2d(np.asarray(X2, dtype=float))
    sq_dist = np.maximum(0.0, cdist(X1, X2, metric="sqeuclidean"))
    return np.exp(-sq_dist / (2.0 * ell * ell))


def poly_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    degree: int,
    homogeneous: bool = True,
    coef0: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Explicitly distinguish homogeneous (x^T x')^d from inhomogeneous (gamma x^T x' + coef0)^d."""
    X1 = np.atleast_2d(np.asarray(X1, dtype=float))
    X2 = np.atleast_2d(np.asarray(X2, dtype=float))
    gram = X1 @ X2.T
    if homogeneous:
        return gram ** degree
    return (gamma * gram + coef0) ** degree


def build_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel_type: str,
    kernel_param: float,
    homogeneous: bool = True,
) -> np.ndarray:
    if kernel_type == "g":
        # comp0078 parameterization: exp(-c * ||x - x'||^2), c = 1 / (2 * ell^2)
        c = float(kernel_param)
        ell = 1.0 / np.sqrt(2.0 * c)
        return rbf_kernel(X1, X2, ell=ell)
    if kernel_type == "p":
        return poly_kernel(X1, X2, degree=int(kernel_param), homogeneous=homogeneous)
    raise ValueError(f"Unknown kernel_type={kernel_type!r}; expected 'g' or 'p'.")


def fit_krr(
    K_train: np.ndarray, y_train: np.ndarray, lam: float, mean_loss: bool = True
) -> tuple[np.ndarray, float]:
    """Solve (K + N*lam*I) alpha = y (mean_loss=True) or (K + lam*I) alpha = y."""
    n = K_train.shape[0]
    reg = (n * lam) if mean_loss else lam
    A = K_train + reg * np.eye(n, dtype=float)
    try:
        alpha = np.linalg.solve(A, y_train)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(A, y_train, rcond=None)[0]
    rkhs_norm2 = float(alpha @ K_train @ alpha)
    return alpha, rkhs_norm2


def kfold_indices(
    n_samples: int, n_splits: int = 5, shuffle: bool = True, seed: int = 0
):
    """Tail-preserving k-fold CV splitter."""
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    if shuffle:
        rng.shuffle(indices)
    folds = np.array_split(indices, n_splits)
    for k in range(n_splits):
        val_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(n_splits) if j != k])
        yield train_idx, val_idx


def cv_krr_paired(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lam_grid,
    ell_grid,
    n_splits: int = 5,
    seed: int = 0,
):
    """Paired k-fold CV over (lambda, ell) using identical fold splits across all candidates."""
    folds = list(kfold_indices(len(X_train), n_splits=n_splits, shuffle=True, seed=seed))
    grid = np.zeros((len(lam_grid), len(ell_grid)), dtype=float)
    best_mse = float("inf")
    best_lam, best_ell = None, None

    for j, ell in enumerate(ell_grid):
        K_full = rbf_kernel(X_train, X_train, ell=ell)
        for i, lam in enumerate(lam_grid):
            fold_mses = []
            for tr_idx, va_idx in folds:
                K_tr = K_full[np.ix_(tr_idx, tr_idx)]
                K_va = K_full[np.ix_(va_idx, tr_idx)]
                alpha, _ = fit_krr(K_tr, y_train[tr_idx], lam=lam, mean_loss=True)
                preds = K_va @ alpha
                fold_mses.append(float(np.mean((y_train[va_idx] - preds) ** 2)))
            avg_mse = float(np.mean(fold_mses))
            grid[i, j] = avg_mse
            if avg_mse < best_mse:
                best_mse = avg_mse
                best_lam, best_ell = lam, ell

    return best_lam, best_ell, grid


def error_stats_pct(error_rates: np.ndarray) -> tuple[float, float]:
    """Convert fractional error rates [0, 1] to (mean_pct, std_pct) — both scaled by 100."""
    arr = np.asarray(error_rates, dtype=float) * 100.0
    return float(np.mean(arr)), float(np.std(arr))


class MultiKernelPerceptronOVA:
    """Multiclass Crammer-Singer/Kesler Kernel Perceptron with arbitrary class labels."""

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        kernel_type: str = "p",
        kernel_param: float = 3.0,
        epochs: int = 5,
        homogeneous: bool = True,
    ):
        self.X_train = np.asarray(X_train, dtype=float)
        self.y_train = np.asarray(y_train)
        self.classes = np.unique(self.y_train)
        self.class_to_idx = {c: idx for idx, c in enumerate(self.classes)}
        self.y_idx = np.array([self.class_to_idx[c] for c in self.y_train], dtype=int)
        self.kernel_type = kernel_type
        self.kernel_param = kernel_param
        self.homogeneous = homogeneous
        self.epochs = epochs
        self.K_train = build_kernel(
            self.X_train, self.X_train, kernel_type, kernel_param, homogeneous
        )
        self.alpha = np.zeros((len(self.classes), len(self.y_train)), dtype=float)

    def train(self) -> float:
        n = len(self.y_idx)
        last_err = 0.0
        for _ in range(self.epochs):
            mistakes = 0
            for t in range(n):
                scores = self.alpha @ self.K_train[:, t]
                pred_idx = int(np.argmax(scores))
                true_idx = int(self.y_idx[t])
                if pred_idx != true_idx:
                    mistakes += 1
                    self.alpha[true_idx, t] += 1.0
                    self.alpha[pred_idx, t] -= 1.0
            last_err = 100.0 * mistakes / n
        return last_err

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_eval = build_kernel(
            self.X_train, X, self.kernel_type, self.kernel_param, self.homogeneous
        )
        scores = self.alpha @ K_eval  # (K, M)
        return self.classes[np.argmax(scores, axis=0)]


class MultiKernelPerceptronOVO:
    """One-vs-One Kernel Perceptron with true per-pair mistake-driven updates."""

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        kernel_type: str = "p",
        kernel_param: float = 3.0,
        epochs: int = 5,
        homogeneous: bool = True,
    ):
        self.X_train = np.asarray(X_train, dtype=float)
        self.y_train = np.asarray(y_train)
        self.classes = np.unique(self.y_train)
        self.class_to_idx = {c: idx for idx, c in enumerate(self.classes)}
        self.y_idx = np.array([self.class_to_idx[c] for c in self.y_train], dtype=int)
        self.pairs = list(combinations(range(len(self.classes)), 2))
        self.kernel_type = kernel_type
        self.kernel_param = kernel_param
        self.homogeneous = homogeneous
        self.epochs = epochs
        self.K_train = build_kernel(
            self.X_train, self.X_train, kernel_type, kernel_param, homogeneous
        )
        self.alpha = np.zeros((len(self.pairs), len(self.y_train)), dtype=float)

    def train(self) -> float:
        n = len(self.y_idx)
        last_err = 0.0
        for _ in range(self.epochs):
            mistakes = 0
            for t in range(n):
                yi = int(self.y_idx[t])
                k_col = self.K_train[:, t]
                sample_missed = False
                for p_idx, (c_pos, c_neg) in enumerate(self.pairs):
                    if yi == c_pos or yi == c_neg:
                        t_bin = 1.0 if yi == c_pos else -1.0
                        score = float(self.alpha[p_idx] @ k_col)
                        if t_bin * score <= 0.0:
                            self.alpha[p_idx, t] += t_bin
                            sample_missed = True
                if sample_missed:
                    mistakes += 1
            last_err = 100.0 * mistakes / n
        return last_err

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_eval = build_kernel(
            self.X_train, X, self.kernel_type, self.kernel_param, self.homogeneous
        )
        scores = self.alpha @ K_eval  # (P, M)
        m = K_eval.shape[1]
        votes = np.zeros((len(self.classes), m), dtype=int)
        for p_idx, (c_pos, c_neg) in enumerate(self.pairs):
            pos_mask = scores[p_idx] >= 0.0
            votes[c_pos, pos_mask] += 1
            votes[c_neg, ~pos_mask] += 1
        return self.classes[np.argmax(votes, axis=0)]


def load_comp0078_datasets():
    """Load Boston-filtered.csv and zipcombo.dat via COMP0078_DATA_DIR with synthetic fallback."""
    data_dir = Path(os.environ.get("COMP0078_DATA_DIR", "data"))
    boston_path = data_dir / "Boston-filtered.csv"
    zip_path = data_dir / "zipcombo.dat"
    rng = np.random.default_rng(42)
    if boston_path.exists():
        raw = np.loadtxt(boston_path, delimiter=",", skiprows=1)
        X_b, y_b = raw[:, :-1], raw[:, -1]
    else:
        X_b = rng.normal(size=(506, 12))
        y_b = X_b @ rng.normal(size=12) + 0.5 * np.sin(X_b[:, 0]) + rng.normal(scale=0.3, size=506)
    if zip_path.exists():
        z = np.loadtxt(zip_path)
        X_z, y_z = z[:, 1:], z[:, 0].astype(int)
    else:
        X_z = rng.normal(size=(300, 16))
        y_z = rng.integers(0, 10, size=300)
    return (X_b, y_b), (X_z, y_z)
```

</details>

---

## Companion Lab (`L09`) — *CART, Bagging, AdaBoost & Random Kitchen Sinks*

> **Upstream Stub Notice (`E-P1-11`):** `UCL-MSc-DSML/COMP0081/Coursework 2/` contains **only a 1-line `README.md`** referencing PyTorch SVMs (**zero source code — `[STUB ONLY]`**). Per `AGENTS.md`, no missing CW2 tasks are fabricated here.
> **Runtime Note:** Third-party package execution (`numpy`, `scikit-learn`, `matplotlib`) is tagged **`[RUNTIME UNVERIFIED — offline VM]`**; all Python blocks passed `ast.parse` and `py_compile`.

### Environment & Data Setup
- **Stack:** Python 3.10+, `numpy`, `scikit-learn` (`LogisticRegressionCV`), `matplotlib`.
- **Fixes Applied:** `E-P0-32` (`sqsplit` tie-accumulation bug, mutable `weights=[]` default, `cart` zero-variance leaf guard, `evalforest` vs `evaltree` printout in C31, AdaBoost reversed stop `< 0.5` & missing minus sign in MD C35, `error == 0` guard in C36, `range(len(alltrees))` in C37, `onclick_cart` list comparison & shift-click sign in C23–24), `E-P1-04` (removed `numpy.matlib.repmat`, replaced `w != []` with `w.size > 0`).

### Milestone 1 — $\mathcal{O}(DN\log N)$ `sqsplit` (With Ties), `cart` & Vectorized `evaltree`
- **Task:**
  1. Implement `TreeNode` and `sqsplit(xTr, yTr, weights=None)` accumulating `(W_L, P_L, Q_L)` **before** skipping tied feature values (`E-P0-32`).
  2. Implement recursive `cart(xTr, yTr, depth=np.inf, weights=None)` with leaf guards for `depth <= 1`, `N < 2`, constant `yTr`, **and `bestloss == np.inf`** (identical feature vectors).
  3. Implement vectorized `evaltree(root, xTe)` routing index slices without mutable default `idx=[]`.
- **Expected Shapes & Outputs:** On 2D spirals (`spiraldata(150)`), `xTrSpiral.shape == (150, 2)`, `yTrSpiral.shape == (150,)`; full-depth single tree achieves `0.0000` training error; `sqsplit` agrees with brute-force $\mathcal{O}(N^2)$ to `< 1e-12` on tied inputs.

### Milestone 2 — Bagging / Random Forest Variance Reduction
- **Task:**
  1. Implement `forest(xTr, yTr, m, maxdepth=np.inf, max_features=None, seed=0)` (with optional `max_features` subsampling for true Random Forests).
  2. Implement `evalforest(trees, X, alphas=None)` and evaluate **`evalforest`** (not `evaltree`! fixing `COMP0081` C31) across $m = 1, \ldots, 30$ trees.
  3. Confirm across 15 random train splits that ensemble prediction variance at fixed test points is strictly lower than single-tree prediction variance.
- **Expected Shapes & Outputs:** `len(trees) == 30`, `preds.shape == (150,)`; forest test error beats single full-depth CART on noisy 2D spirals.

### Milestone 3 — Fixed AdaBoost on 2D Spirals
- **Task:**
  1. Implement `boosttree(x, y, maxiter=100, maxdepth=3)` enforcing `y in {-1, +1}`, stopping when `error >= 0.5`, guarding `error == 0.0`, and updating weights with **`np.exp(-alpha * y * h) / Z`**.
  2. Loop `for i in range(len(alltrees)):` (not hardcoded `range(M)` — preventing `IndexError` on early stop!).
  3. Verify the exact identity $\frac{1}{N}\sum_{i=1}^N e^{-y_i F_t(\mathbf{x}_i)} = \prod_{s=1}^t Z_s$ at every boosting round $t$.
- **Expected Shapes & Outputs:** `len(alltrees) == len(allalphas) <= maxiter`; exponential loss decreases monotonically and upper-bounds training error at every round.

### Milestone 4 — Random Fourier Features (`K = 80`) vs. Linear & Degree-3 Polynomial
- **Task:**
  1. Generate non-separable 2D spirals (`N = 300`, `y in {0, 1}`).
  2. Build `RandomFourierFeatures(in_dim=2, n_features=80, ell=1.0, seed=0)` with $\mathbf{A} \sim \mathcal{N}(0, \ell^{-2})$, $\mathbf{b} \sim \mathcal{U}[0, 2\pi]$, $\mathbf{Z} = \sqrt{2/K}\cos(\mathbf{X}\mathbf{A}^\top + \mathbf{b})$.
  3. Fit `LogisticRegressionCV(max_iter=500)` on raw $\mathbf{X}$, degree-3 polynomial features, and $\mathbf{Z}$, and evaluate decision grids using `np.meshgrid` (no `np.matlib.repmat`).
- **Expected Shapes & Outputs:** `Z.shape == (600, 80)`; linear accuracy $\approx 50\%$ (chance on spirals), while $K = 80$ RFF recovers a nonlinear spiral boundary with high accuracy.

---

### Standalone Verification Script (`verify_lab_09.py`)

```python
"""verify_lab_09.py — Standalone verification checks for Lab L09 [RUNTIME UNVERIFIED — offline VM]."""
import math
import numpy as np


def _brute_force_split(x, y, w):
    w = w / np.sum(w)
    best_loss, best_feat, best_cut = np.inf, None, None
    n, d = x.shape
    for j in range(d):
        vals = np.unique(x[:, j])
        for k in range(len(vals) - 1):
            cut = 0.5 * (vals[k] + vals[k + 1])
            mask_l = x[:, j] <= cut
            mask_r = ~mask_l
            wl, wr = np.sum(w[mask_l]), np.sum(w[mask_r])
            ml = np.sum(w[mask_l] * y[mask_l]) / wl
            mr = np.sum(w[mask_r] * y[mask_r]) / wr
            loss = float(np.sum(w[mask_l] * (y[mask_l] - ml) ** 2) + np.sum(w[mask_r] * (y[mask_r] - mr) ** 2))
            if loss < best_loss:
                best_loss, best_feat, best_cut = loss, j, float(cut)
    return best_feat, best_cut, best_loss


def verify_all(sol):
    # M1: sqsplit exact match vs brute-force on heavily tied data (catches C10 bug!)
    x_tie = np.array([[1.0], [2.0], [2.0], [2.0], [4.0]])
    y_tie = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    w_tie = np.full(5, 0.2)
    f_fix, c_fix, l_fix = sol.sqsplit(x_tie, y_tie, w_tie)
    f_bf, c_bf, l_bf = _brute_force_split(x_tie, y_tie, w_tie)
    assert f_fix == f_bf and math.isclose(c_fix, c_bf) and math.isclose(l_fix, l_bf, abs_tol=1e-12)
    assert math.isclose(c_fix, 3.0) and math.isclose(l_fix, 1.0, abs_tol=1e-12)

    # M1b: Zero-variance feature node must not crash cart()
    x_dup = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    y_dup = np.array([1.0, -1.0, 1.0])
    leaf = sol.cart(x_dup, y_dup, depth=5)
    assert np.allclose(sol.evaltree(leaf, x_dup), np.full(3, 1.0 / 3.0))

    # M2: Bagging forest variance strictly < single tree variance on noisy data
    rng = np.random.default_rng(12)
    x_te = np.array([[0.2, -0.3], [1.0, 0.5], [-0.8, 0.7]])
    single_preds, forest_preds = [], []
    for s in range(15):
        r = np.random.default_rng(100 + s)
        x_tr = r.normal(size=(80, 2))
        y_tr = np.sign(x_tr[:, 0] * x_tr[:, 1]) * r.choice([-1.0, 1.0], size=80, p=[0.2, 0.8])
        t_single = sol.cart(x_tr, y_tr, depth=np.inf)
        f_bag = sol.forest(x_tr, y_tr, m=20, maxdepth=np.inf, seed=s)
        single_preds.append(sol.evaltree(t_single, x_te))
        forest_preds.append(sol.evalforest(f_bag, x_te))
    assert np.mean(np.var(forest_preds, axis=0)) < np.mean(np.var(single_preds, axis=0))

    # M3: AdaBoost exact exponential-loss identity & zero-error guard
    x_sp, y_sp, _, _ = sol.spiraldata(60, seed=42)
    trees, alphas, Zs = sol.boosttree(x_sp, y_sp, maxiter=15, maxdepth=3)
    assert len(trees) == len(alphas) == len(Zs) >= 1
    F = sol.evalforest(trees, x_sp, alphas)
    exp_loss = float(np.mean(np.exp(-y_sp * F)))
    assert math.isclose(exp_loss, float(np.prod(Zs)), rel_tol=1e-9)

    # Zero-error separable guard (must not divide by zero!)
    x_sep = np.array([[-1.0], [1.0]])
    y_sep = np.array([-1.0, 1.0])
    ts, als, _ = sol.boosttree(x_sep, y_sep, maxiter=5, maxdepth=2)
    assert len(ts) == 1 and np.isfinite(als[0])

    # M4: RFF unbiasedness check (large K matches k_SE closely)
    rff = sol.RandomFourierFeatures(in_dim=2, n_features=2000, ell=1.0, seed=42)
    pts = np.array([[1.0, 0.0], [0.0, 1.0]])
    Z = rff.transform(pts)
    assert Z.shape == (2, 2000)
    assert abs(float(Z[0] @ Z[1]) - math.exp(-1.0)) < 0.06
    print("verify_lab_09: ALL CHECKS PASSED!")
```

---

### Collapsed Reference Solutions (`L09`)

<details>
<summary><strong>Click to expand complete modernized reference solutions for Lab L09</strong></summary>

```python
"""l09_solutions.py — Modernized reference solutions for Lab L09 [RUNTIME UNVERIFIED — offline VM]."""
import numpy as np


def spiraldata(N: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    r = np.linspace(1.0, 2.0 * np.pi, N)
    x1 = np.stack([np.sin(2.0 * r) * r, np.cos(2.0 * r) * r], axis=1)
    x2 = np.stack([np.sin(2.0 * r + np.pi) * r, np.cos(2.0 * r + np.pi) * r], axis=1)
    X = np.concatenate([x1, x2], axis=0)
    y = np.concatenate([np.ones(N), -np.ones(N)])
    X = X + rng.normal(scale=0.2, size=X.shape)
    return X[1::2], y[1::2], X[::2], y[::2]


class TreeNode:
    def __init__(self, left, right, parent, cutoff_id, cutoff_val, prediction):
        self.left = left
        self.right = right
        self.parent = parent
        self.cutoff_id = cutoff_id
        self.cutoff_val = cutoff_val
        self.prediction = float(prediction)


def sqsplit(xTr: np.ndarray, yTr: np.ndarray, weights=None):
    """O(D N log N) weighted squared-error split with correct tie-accumulation invariant."""
    n, d = xTr.shape
    if weights is None:
        w_in = np.ones(n, dtype=float) / n
    else:
        w_in = np.asarray(weights, dtype=float)
        w_in = w_in / np.sum(w_in)

    best_loss = np.inf
    best_feat = None
    best_cut = None

    for j in range(d):
        idx = np.argsort(xTr[:, j], kind="mergesort")
        xj = xTr[idx, j]
        y = yTr[idx]
        w = w_in[idx]

        W_tot = float(np.sum(w))
        P_tot = float(np.dot(w, y))
        Q_tot = float(np.dot(w, y * y))
        W_L = P_L = Q_L = 0.0

        for i in range(n - 1):
            # ALWAYS accumulate point i BEFORE checking for ties!
            wi = float(w[i])
            yi = float(y[i])
            W_L += wi
            P_L += wi * yi
            Q_L += wi * yi * yi
            if xj[i] == xj[i + 1]:
                continue
            W_R = W_tot - W_L
            if W_L <= 0.0 or W_R <= 0.0:
                continue
            P_R = P_tot - P_L
            Q_R = Q_tot - Q_L
            loss = (Q_L - (P_L * P_L) / W_L) + (Q_R - (P_R * P_R) / W_R)
            if loss < best_loss:
                best_loss = loss
                best_feat = j
                best_cut = 0.5 * float(xj[i] + xj[i + 1])

    return best_feat, best_cut, best_loss


def cart(
    xTr: np.ndarray,
    yTr: np.ndarray,
    depth: float = np.inf,
    weights=None,
    max_features=None,
    rng=None,
) -> TreeNode:
    n, d = xTr.shape
    w = np.ones(n, dtype=float) / n if weights is None else np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    pred = float(np.dot(w, yTr))

    if depth <= 1 or n < 2 or np.all(yTr == yTr[0]):
        return TreeNode(None, None, None, None, None, pred)

    if max_features is not None and 0 < max_features < d:
        local_rng = np.random.default_rng() if rng is None else rng
        feat_subset = local_rng.choice(d, size=int(max_features), replace=False)
        local_feat, cut, best_loss = sqsplit(xTr[:, feat_subset], yTr, w)
        feature = int(feat_subset[local_feat]) if local_feat is not None else None
    else:
        feature, cut, best_loss = sqsplit(xTr, yTr, w)

    # Guard against identical feature rows (no valid split exists)
    if feature is None or not np.isfinite(best_loss):
        return TreeNode(None, None, None, None, None, pred)

    left_mask = xTr[:, feature] <= cut
    right_mask = ~left_mask
    if not np.any(left_mask) or not np.any(right_mask):
        return TreeNode(None, None, None, None, None, pred)

    node = TreeNode(None, None, None, feature, cut, pred)
    node.left = cart(xTr[left_mask], yTr[left_mask], depth - 1, w[left_mask], max_features, rng)
    node.right = cart(xTr[right_mask], yTr[right_mask], depth - 1, w[right_mask], max_features, rng)
    node.left.parent = node
    node.right.parent = node
    return node


def evaltree(root: TreeNode, xTe: np.ndarray) -> np.ndarray:
    """Vectorized top-down tree evaluation (no mutable default arguments)."""
    assert root is not None
    xTe = np.atleast_2d(np.asarray(xTe, dtype=float))
    preds = np.zeros(xTe.shape[0], dtype=float)

    def _traverse(node: TreeNode, X: np.ndarray, idx: np.ndarray) -> None:
        if idx.size == 0:
            return
        if node.left is None or node.right is None:
            preds[idx] = node.prediction
            return
        mask_l = X[:, node.cutoff_id] <= node.cutoff_val
        mask_r = ~mask_l
        _traverse(node.left, X[mask_l], idx[mask_l])
        _traverse(node.right, X[mask_r], idx[mask_r])

    _traverse(root, xTe, np.arange(xTe.shape[0]))
    return preds


def forest(
    xTr: np.ndarray,
    yTr: np.ndarray,
    m: int,
    maxdepth: float = np.inf,
    max_features=None,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    n = xTr.shape[0]
    trees = []
    for _ in range(m):
        idx = rng.choice(n, size=n, replace=True)
        trees.append(cart(xTr[idx], yTr[idx], depth=maxdepth, max_features=max_features, rng=rng))
    return trees


def evalforest(trees, X: np.ndarray, alphas=None) -> np.ndarray:
    m = len(trees)
    assert m > 0
    weights = np.ones(m, dtype=float) / m if alphas is None else np.asarray(alphas, dtype=float)
    pred = np.zeros(X.shape[0], dtype=float)
    for tree, a in zip(trees, weights):
        pred += float(a) * evaltree(tree, X)
    return pred


def boosttree(x: np.ndarray, y: np.ndarray, maxiter: int = 100, maxdepth: int = 3):
    """Fixed AdaBoost with error >= 0.5 stop, error == 0 guard, and minus sign in exp(-alpha*y*h)."""
    assert np.allclose(np.unique(y), np.array([-1.0, 1.0]))
    n = x.shape[0]
    weights = np.ones(n, dtype=float) / n
    trees, alphas, Zs = [], [], []

    for _ in range(maxiter):
        tree = cart(x, y, depth=maxdepth, weights=weights)
        h = np.sign(evaltree(tree, x))
        h[h == 0.0] = 1.0  # break zero sign deterministically into {-1, +1}
        error = float(np.sum(weights[h != y]))

        if error >= 0.5:
            break
        if error <= 1e-12:
            eps_safe = 1e-12
            alpha = 0.5 * float(np.log((1.0 - eps_safe) / eps_safe))
            trees.append(tree)
            alphas.append(alpha)
            Zs.append(2.0 * float(np.sqrt(eps_safe * (1.0 - eps_safe))))
            break

        alpha = 0.5 * float(np.log((1.0 - error) / error))
        Z = 2.0 * float(np.sqrt(error * (1.0 - error)))
        weights = weights * np.exp(-alpha * y * h) / Z
        trees.append(tree)
        alphas.append(alpha)
        Zs.append(Z)

    return trees, alphas, Zs


class RandomFourierFeatures:
    """Rahimi & Recht (2007) RFF map approximating k_SE(x, x') = exp(-||x-x'||^2 / (2*ell^2))."""

    def __init__(self, in_dim: int, n_features: int = 80, ell: float = 1.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(loc=0.0, scale=1.0 / ell, size=(n_features, in_dim))
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=(n_features,))
        self.scale = float(np.sqrt(2.0 / n_features))

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.scale * np.cos(X @ self.W.T + self.b)


def make_grid(xTr: np.ndarray, res: int = 200):
    """Build a 2D decision-boundary evaluation grid using np.meshgrid."""
    xs = np.linspace(xTr[:, 0].min(), xTr[:, 0].max(), res)
    ys = np.linspace(xTr[:, 1].min(), xTr[:, 1].max(), res)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    return xx, yy, grid_pts
```

</details>

---

## `07.Q` Worked Exercises & "Watch Out!" Technical Pitfall Box

> **Watch Out! — Six High-Frequency Technical Pitfalls (`M07`)**
> 1. **Support vectors $\mathcal{S}$ vs. margin vectors $\mathcal{M}$:** In a Soft-Margin SVM, compute the bias $b$ *only* over free margin vectors $\mathcal{M} = \{n : 0 < \alpha_n < C\}$ where $\xi_n = 0$ is guaranteed by complementary slackness — averaging over $\mathcal{S}$ corrupts $b$ with bounded vectors ($\alpha_n = C, \xi_n > 0$).
> 2. **KRR mean-loss vs. sum-loss $\lambda$ scaling:** Minimizing $\frac{1}{N}\sum(f(\mathbf{x}_n)-y_n)^2 + \lambda\|f\|_{\mathcal{H}}^2$ yields $(\mathbf{K} + N\lambda\mathbf{I}_N)\boldsymbol{\alpha} = \mathbf{y}$ (not $\mathbf{K} + \lambda\mathbf{I}_N$); omitting $N$ silently weakens regularization by a factor of $N$.
> 3. **RKHS norm $\neq L^2$ norm:** $\boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha} = \|\hat{f}\|_{\mathcal{H}}^2$, which penalizes high-frequency smoothness — it is *not* $\int \hat{f}^2\,\mathrm{d}x$.
> 4. **Polynomial kernel defaults:** `sklearn`'s `polynomial_kernel` defaults to `gamma=1/D, coef0=1` (inhomogeneous), not the homogeneous $(\mathbf{x}^\top\mathbf{x}')^d$.
> 5. **Tied features in $\mathcal{O}(N\log N)$ `sqsplit`:** Always update running sums $(W_L, P_L, Q_L)$ *before* skipping equal consecutive feature values; skipping first permanently drops tied samples.
> 6. **AdaBoost sign, stop & zero-error guard:** Stop when $\epsilon_t \ge 1/2$ (not $< 1/2$), guard $\epsilon_t = 0$, and use **minus** in $w_i^{(t+1)} \propto w_i^{(t)}\exp(-\alpha_t y_i h_t(\mathbf{x}_i))$.

### Q1 *(1D Hard-Margin SVM — `4F10/04`)*
For $x_1 = -1, y_1 = -1$ and $x_2 = +3, y_2 = +1$, derive $w^\star, b^\star, \alpha_1^\star, \alpha_2^\star$, the half-margin, total slab width, and verify strong duality.

**Worked Answer:**
Active constraints: $-(-w + b) = 1 \implies w - b = 1$ and $+(3w + b) = 1 \implies 3w + b = 1$. Adding gives $4w = 2 \implies w^\star = 0.5$, $b^\star = -0.5$.
Half-margin $= 1/|w^\star| = 2.0$; total slab width $= 4.0$.
Dual stationarity: $-\alpha_1 + \alpha_2 = 0 \implies \alpha_1 = \alpha_2 = \alpha$; $w = \alpha(-1)(-1) + \alpha(1)(3) = 4\alpha = 0.5 \implies \alpha_1^\star = \alpha_2^\star = 0.125$.
Primal $= \frac{1}{2}(0.5)^2 = 0.125$; dual $= (0.125 + 0.125) - \frac{1}{2}[0.125^2 \cdot (1 + 6 + 9)] = 0.25 - 0.125 = 0.125$. Exact match.

### Q2 *(Soft-Margin KKT Regimes — `4F10/04`)*
In a Soft-Margin SVM with $C = 2$, classify each point into non-SV, free margin vector $\mathcal{M}$, or bounded SV $\mathcal{B}$, and give the exact range of $y_n f(\mathbf{x}_n)$ and $\xi_n$: (a) $\alpha_n = 0$, (b) $\alpha_n = 0.7$, (c) $\alpha_n = 2.0$ with $\xi_n = 0.4$, (d) $\alpha_n = 2.0$ with $\xi_n = 1.6$.

**Worked Answer:**
(a) Non-SV: $\mu_n = 2 > 0 \implies \xi_n = 0$, $y_n f(\mathbf{x}_n) \ge 1$ (outside/non-binding).
(b) Free margin vector ($\in \mathcal{M}$): $\alpha_n > 0$ and $\mu_n = 1.3 > 0 \implies \xi_n = 0$, $y_n f(\mathbf{x}_n) = 1$ (usable for bias $b$).
(c) Bounded SV ($\in \mathcal{B}$): $y_n f(\mathbf{x}_n) = 1 - 0.4 = 0.6 \in (0, 1)$ (inside margin, correctly classified; do *not* use for $b$).
(d) Bounded SV ($\in \mathcal{B}$): $y_n f(\mathbf{x}_n) = 1 - 1.6 = -0.6 < 0$ (misclassified; do *not* use for $b$).

### Q3 *(RBF Gram Matrix Effective Rank — `4F10/04`)*
For $x = [0, 1, 2]$, evaluate the off-diagonal entry $K_{01}$ of the RBF kernel at $\ell = 0.1$ and $\ell = 10.0$, and explain the resulting SVM behavior as $C \to \infty$.

**Worked Answer:**
$K_{01} = \exp\!\left(-\frac{(0-1)^2}{2\ell^2}\right)$:
- At $\ell = 0.1$: $K_{01} = e^{-50} \approx 1.929 \times 10^{-22}$ ($\mathbf{K} \approx \mathbf{I}_3$, effective rank $3$; memorizes training points with sharp spikes / high variance).
- At $\ell = 10.0$: $K_{01} = e^{-0.005} \approx 0.995012$ ($\mathbf{K} \approx \mathbf{1}_3\mathbf{1}_3^\top$, effective rank $\approx 1$; overly smooth / high bias).

### Q4 *(2-Point Mean-Loss KRR — `4M24.tex`)*
Solve mean-loss KRR on $x = [0, 1], y = [1, 0]$ ($N = 2$) with $k_{\mathrm{SE}}(\cdot,\cdot)$ ($\ell = 1$) and $\lambda = 0.5$. Compute $\boldsymbol{\alpha}^\star$ and $\|\hat{f}\|_{\mathcal{H}}^2$.

**Worked Answer:**
Here $N\lambda = 2(0.5) = 1.0$, $K_{01} = e^{-0.5} \approx 0.606531$. We solve $\begin{bmatrix}2 & e^{-0.5}\\ e^{-0.5} & 2\end{bmatrix}\boldsymbol{\alpha} = \begin{bmatrix}1\\ 0\end{bmatrix}$.
Determinant: $4 - e^{-1} \approx 3.632121$. Thus:
$$\alpha_0^\star = \frac{2}{4 - e^{-1}} \approx 0.550643, \qquad \alpha_1^\star = \frac{-e^{-0.5}}{4 - e^{-1}} \approx -0.166991.$$
Squared RKHS norm: $\|\hat{f}\|_{\mathcal{H}}^2 = (\boldsymbol{\alpha}^\star)^\top \mathbf{K}\boldsymbol{\alpha}^\star \approx 0.219549$.

### Q5 *(Sobolev Smoothness & Curse of Dimensionality — `4M24.tex`)*
Compare the theoretical Fourier truncation factor $n^{-2s/d}$ at $n = 8, d = 2$ for $s = 1$ vs. $s = 3$.

**Worked Answer:**
- $s = 1$: $n^{-2s/d} = 8^{-1} = 0.125000$.
- $s = 3$: $n^{-2s/d} = 8^{-3} = \frac{1}{512} \approx 1.953125 \times 10^{-3}$ ($64\times$ smaller squared $L^2$ error bound for the smoother function).

### Q6 *(Novikoff Mistake Bound & Kesler Dimensions — `4F10.tex`)*
(a) If $\|\boldsymbol{\phi}(\mathbf{x}_n)\|_2 \le 5$ and the data are separable with margin $\gamma_{\mathrm{m}} = 0.5$, what is Novikoff's upper bound on Perceptron mistakes?
(b) How many scalar parameters and inequality constraints does Kesler's construct generate for $K = 10$ classes, $P = 256$ features (with biases), and $N = 7{,}291$ training points?

**Worked Answer:**
(a) $M_{\mathrm{mistakes}} \le (R / \gamma_{\mathrm{m}})^2 = (5 / 0.5)^2 = 100$.
(b) Parameters $= K(P + 1) = 10 \times 257 = 2{,}570$ (not $2{,}560$!). Constraints $= (K - 1)N = 9 \times 7{,}291 = 65{,}619$.

### Q7 *(String Subsequence Kernel — `4F10/04`)*
Compute both the 2-spectrum kernel and the gap-weighted subsequence kernel ($k = 2, \lambda_{\mathrm{gap}} = 0.5$, gap-count convention) between `"ab"` and `"axb"`.

**Worked Answer:**
- 2-spectrum: $\{\text{ab}:1\} \cdot \{\text{ax}:1, \text{xb}:1\} = 0$.
- Gap-weighted: `"ab"` has $\{\text{ab}:1\}$ (0 gaps); `"axb"` has $\{\text{ax}:1, \text{xb}:1, \text{ab}:0.5\}$ (1 gap in `"ab"`). Dot product $= 1 \times 0.5 = 0.500000$.

### Q8 *(Random-Walk Graph Kernel — `4F10.tex`)*
Evaluate $k_{\mathrm{RW}}(P_2, P_2)$ for $\lambda_{\mathrm{rw}} = 0.1$ using the corrected scalar formula $\mathbf{1}^\top(\mathbf{I} - \lambda_{\mathrm{rw}}\mathbf{A}\otimes\mathbf{A}')^{-1}\mathbf{1}$.

**Worked Answer:**
Since every row of $\mathbf{A}\otimes\mathbf{A}' \in \mathbb{R}^{4\times 4}$ sums to $1$, $\mathbf{1}_4$ is an eigenvector with eigenvalue $1$. Hence $(\mathbf{I}_4 - 0.1\mathbf{A}_\times)^{-1}\mathbf{1}_4 = \frac{1}{0.9}\mathbf{1}_4$, so $k_{\mathrm{RW}} = \frac{4}{0.9} = \frac{40}{9} \approx 4.444444$.

### Q9 *(Bagging Variance Floor — `COMP0081`)*
For $B$ identically distributed trees with $\sigma^2 = 1.0$ and pairwise correlation $\rho = 0.3$, compute $\mathrm{Var}[\bar{f}_B(\mathbf{x})]$ at $B = 1, 10, 50$, and $B \to \infty$. Explain why Random Forests beat pure bagging.

**Worked Answer:**
$\mathrm{Var}[\bar{f}_B] = 0.3 + \frac{0.7}{B}$:
- $B = 1$: $1.000000$; $B = 10$: $0.370000$; $B = 50$: $0.314000$; $B \to \infty$: $0.300000$ (correlation floor).
Adding feature subsampling ($m_{\mathrm{try}} < D$) decorrelates the trees, directly lowering $\rho$ and hence the asymptotic floor $\rho\sigma^2$.

### Q10 *(AdaBoost Weight & Exponential Bound — `COMP0081`)*
A sequence of $T = 10$ weak learners each achieves weighted error $\epsilon_t = 0.4$. Compute $\alpha_t$, $Z_t$, the exact product $\prod_{t=1}^{10} Z_t$, and the exponential upper bound $\exp(-2\sum_{t=1}^{10} \gamma_t^2)$.

**Worked Answer:**
Edge $\gamma_t = 0.5 - 0.4 = 0.1$.
- $\alpha_t = \frac{1}{2}\ln\frac{0.6}{0.4} = \frac{1}{2}\ln(1.5) \approx 0.202733$.
- $Z_t = 2\sqrt{0.4 \cdot 0.6} = 2\sqrt{0.24} \approx 0.979796$.
- Exact bound: $Z_t^{10} = (0.96)^5 \approx 0.815373$.
- Exponential bound: $\exp(-2 \cdot 10 \cdot 0.1^2) = e^{-0.2} \approx 0.818731$ (indeed $0.815373 \le 0.818731$).

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | `04_SVM_and_Kernels.ipynb` (15 cells; 0 embedded image refs) | `images/image01.png`–`image20.png` (20 PNGs, belonging to `01–02`); notebooks `01–03` (covered in Ch. 10/12/14/15) |
| `Part-IIB-Notes/` | `4F10.tex` (lines 486–599 of 599); `4M24.tex` (lines 315–430 of 601) | Compiled PDFs & `figures/4F10/SVM.png`; other chapters outside `M07` |
| `4M24/` | `Lecture_08.ipynb` (18 cells) | Other lecture notebooks outside `M07` |
| `ucl-machine-learning-msc/comp0078-supervised-learning/` | 4 `.ipynb`: `coursework-1/1.3-kernelised-ridge-regression.ipynb` (16 cells), `coursework-2/OvA-gaussian-kernel.ipynb` (15 cells), `OvA-polynomial-kernel.ipynb` (16 cells), `OvO-polynomial-kernel.ipynb` (10 cells); dataset headers verified (`Boston-filtered.csv` 506 rows, `zipcombo.dat` 9,298×257) | **27 PDFs** (lecture notes, past papers, CW briefs/reports, weekly exercises); `dtrain123.dat`/`dtest123.dat` |
| `UCL-MSc-DSML/COMP0078 Supervised Learning/` | Cross-check only: `Coursework 2/1. One-vs-All` (33 cells, `fast_polynomial` + C11 PNG) & `2. One-vs-One` (22 cells, `fast_polynomial` + C13 PNG) | **14 PDFs**; deduplicated CW1/CW2 Part 1 in favor of `ucl-ml-msc/comp0078` |
| `UCL-MSc-DSML/COMP0081 Applied Machine Learning/` | `Coursework 1/Decision Trees & Ensemble Methods.ipynb` (38 cells); `Lecture Notes/Linear-Model-Nonlinear-Features.ipynb` (19 cells); `Coursework 2/README.md` (1 line — **`[STUB ONLY]`**, 0 code) | **21 PDFs** (`Lecture Notes/*.pdf`) |
| Pruned duplicates (per `00_SYLLABUS.md`) | — | `IIB-Notes/4F10-notes/main.tex` SVM/kernel body (KKT standalone kept in Ch. 05; not cloned) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 07 |
|---|---|---|
| `E-P0-13` | `MLMI/4F10/04_SVM_and_Kernels.ipynb` C7 | Restored missing outer square in quadratic kernel expansion: $(1 + \mathbf{x}_n^\top \mathbf{x}_m)^2$. |
| `E-P0-14` | `Part-IIB-Notes/4F10.tex` L593 | Restored outer summation vectors in random-walk graph kernel: $\mathbf{1}^\top(\mathbf{I} - \lambda_{\mathrm{rw}}\mathbf{A}\otimes\mathbf{A}')^{-1}\mathbf{1}$. |
| `E-P0-18` | `4M24/Lecture_08.ipynb` C2 | Corrected `"L_2 norm"` label to **RKHS norm** $\|\hat{f}\|_{\mathcal{H}}^2 = \boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha}$; fixed reproducing property `$f = \langle f, k\rangle$` → `$f(\mathbf{x}) = \langle f, k(\mathbf{x},\cdot)\rangle_{\mathcal{H}}$`. |
| `E-P0-24` | `ucl-ml-msc/comp0078/` (`OvA-poly`, `OvO-poly`, `OvA-gauss`, `1.3`) | Fixed `SyntaxError` (`kernel_param` repeated) & `TypeError` (`training_ratio`/`ratio`/`random_ratio`/`seed`); replaced majority-vote-triggered OvO update with true per-pair mistake-driven update; mapped arbitrary class labels via `class_to_idx`; scaled std by `100` (`%`); preserved tail samples via `np.array_split`; paired KRR CV folds & restored $N\lambda$ factor. |
| `E-P0-31` | `UCL-MSc-DSML/COMP0078/` CW2 P1 `fast_polynomial` | Explicitly distinguished homogeneous $(\mathbf{x}^\top\mathbf{x}')^d$ from inhomogeneous `sklearn` default $(\frac{1}{D}\mathbf{x}^\top\mathbf{x}' + 1)^d$ in `poly_kernel()`. |
| `E-P0-32` | `UCL-MSc-DSML/COMP0081/CW1` C10, C23–24, C31, MD C35, C36, C37 | Fixed `sqsplit` tie-accumulation bug (accumulate before skipping ties); fixed AdaBoost indexing ($1\dots N$), reversed stop (`>= 0.5`), missing minus sign (`exp(-alpha*y*h)`), `error == 0` guard, and `range(len(alltrees))`; replaced `evaltree` printout in C31 with `evalforest`; removed `onclick_cart` list-comparison note. |
| `E-P1-04` | `COMP0081/CW1` C1, C20 | Removed deprecated `numpy.matlib.repmat` (using `np.meshgrid`) and `w != []` / mutable `weights=[]` defaults. |
| `E-P1-11` | `UCL-MSc-DSML/COMP0081/Coursework 2/` | Verified 1-line `README.md` only (zero code); marked **`[STUB ONLY]`**, zero tasks fabricated. |
| `E-P1-15` | `comp0078` (27 PDFs), `DSML/COMP0078` (14 PDFs), `COMP0081` (21 PDFs) | All **62 PDFs** kept tagged `[UNVERIFIED / SKIPPED]`. |
| `E-P1-17` | `DSML/COMP0078` OvA C11 & OvO C13 inline PNGs | Extracted, visually inspected, and transcribed cleanly into §07.3.2 with label-set, off-by-one, and update typos fixed. |

### C. Additional Inline Mathematical & Code Errata Fixed Directly From Source Files
- **`MLMI/4F10/04_SVM_and_Kernels.ipynb`:** C8 stray matrix `A` in `a^T Phi Phi^T A a`; C9 `k_1,...,k_N` → `1,...,K` and typo `\xi_{n.j}` → `\xi_{n,j}`; C13 random-walk graph kernel complexity $\mathcal{O}(n^3)$ requires Sylvester transformation (naive Kronecker inverse is $\mathcal{O}(n^6)$); C14 subscript `pi_k` → `\pi_k` and simplex-constraint remark for GMM Fisher score.
- **`Part-IIB-Notes/4F10.tex`:** L558 Kesler parameter count $Kd$ → $K(P+1)$ when biases are included.
- **`Part-IIB-Notes/4M24.tex`:** L331 $\ell_p$ norm upper index $n$ → $\infty$; L403/406 Fourier index $k \in \mathbb{Z}$ (not $k \ge 0$), $|c_k|^2$ modulus, and homogeneous seminorm $|f|_{H^s}$ vs full Sobolev norm $\|f\|_{W_2^s}$; L416 $d$-D constant $2^{2s}$ (not $1/d$).
- **`4M24/Lecture_08.ipynb`:** C2 dropped factor of `2` in intermediate gradient line (restored).
- **`COMP0081/CW1`:** C9 lowercase `w_{L^{(k)}}` → `W_{L^{(k)}}`; C13 `cart()` missing zero-variance/identical-feature leaf guard (fixed).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, `matplotlib`, `scikit-learn`, nor `pandas` are installed on this VM (no `pip`/`apt`). All numerical results in Worked Examples 7.0–7.5 and Exercises Q1–Q10 were verified with pure Python 3.12 stdlib scripts (`/tmp/m07_verify/verify_m07_math.py`). All Python code blocks in Labs `L08` and `L09` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
