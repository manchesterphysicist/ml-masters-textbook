# Chapter 05 — Continuous, Constrained & Convex Optimization

> **Module:** `M05` (Part I — Maths & Stats Foundations) | **Difficulty:** Foundation → Intermediate | **Estimated Reading Time:** 3.5 h | **Lab Time:** 3.0 h | **Companion Labs:** `L04` (*Optimization Dynamics & Mini-Batch SGD Lab*), `L05` (*Numerical Differentiation & Newton Logistic Classifier*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, matrix transpose $\mathbf{A}^\top$, symmetric positive (semi-)definite matrices, eigenvalues, spectral condition number $\kappa(\mathbf{A}) = \lambda_{\max}/\lambda_{\min}$, Moore–Penrose pseudoinverse $\mathbf{A}^+$, $\mathbf{A}$-conjugacy, and Euclidean/Frobenius norms $\|\mathbf{x}\|_2, \|\mathbf{A}\|_F$.
- **Chapter 02 (`M02`):** expectations $\mathbb{E}[\cdot]$, variance $\mathrm{Var}[\cdot]$, independence, random vectors, and the Weak Law of Large Numbers (also reviewed in Chapter 03 §03.0).
- Everything additional — multivariable gradients, Jacobians, Hessians, directional derivatives, Taylor expansions, Cauchy–Schwarz, and constraint tangent geometry — is introduced self-contained in **§05.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Compute gradients, Jacobians, Hessians, directional derivatives, and 1st/2nd-order Taylor expansions with $o(\cdot)$ remainders, and test definiteness of $2\times 2$ and general symmetric matrices.
2. State and apply 1st- and 2nd-order necessary and sufficient optimality conditions, classify stationary points (including singular/degenerate cases), prove **steepest ascent** via Cauchy–Schwarz, and prove the **Hessian characterization of convexity** in both 1D and $\mathbb{R}^d$.
3. Derive and compare 1D and multivariate iterative methods: **Golden Section**, **Ternary Search**, 1D **Newton/Secant**, **Steepest Descent** (orthogonality and $\left(\frac{\kappa-1}{\kappa+1}\right)^2$ energy rate), **Momentum**, **Newton–Raphson** (quadratic convergence, saddle attraction, damping), **Barzilai–Borwein**, **Conjugate Gradient**, and **Gauss–Newton**.
4. Prove consistency of empirical risk on 1D linear regression via completing the square and WLLN, analyze **mini-batch variance without replacement**, state the **Robbins–Monro** SGD convergence conditions, and derive **Adagrad**, **RMSProp**, and **bias-corrected Adam** in the unified preconditioned framework.
5. Formulate and solve constrained problems via **Linear Programming / Simplex** (Phase I/II), **Lagrange multipliers** (equality constraints & projected Hessian), **KKT conditions** (inequality constraints, complementary slackness, sensitivity), **Lagrange duality** (weak duality lower-bound proof & strong duality), **quadratic penalty**, and **interior-point log/inverse barrier** methods (central path & $p/t$ duality gap).
6. Complete Labs **`L04`** (stationary-point dynamics, CW2 mini-batch SGD, and bias-corrected Adam) and **`L05`** (ternary search, `float64` finite differences, Rosenbrock Newton, and numerically stable logistic regression Newton).

---

## `05.0` Prerequisite Bridge: Gradients, Hessians, Directional Derivatives & Taylor Expansions

### Unified Notation Bridge

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Vectors, matrices & transpose | Column vectors $\mathbf{x}, \boldsymbol{\theta}, \mathbf{d}_k, \mathbf{g}_t$; matrices $\mathbf{A}, \mathbf{H}, \mathbf{J}, \boldsymbol{\Phi}$; $\mathbf{A}^\top$ | `Maths-for-ML`: row vectors in §1.6, plain $x, H$; `3M1`: $d_k, H$, `A^T` |
| Norms & Hadamard product | $\|\mathbf{x}\|_2$, $\|\mathbf{A}\|_F$, $\odot$ | `3M1`: bare `\|x\|`, `(\mid \cdot \mid)^2`; `Maths-for-ML`: `\|\cdot\|` |
| Step size / learning rate | $\eta_t$ (GD/Momentum/SGD/Adam); $\alpha_k$ (line search, CG, BB) | `3M1`: $\alpha_k$; `comp0086`: $\alpha(n)$; `Maths-for-ML` §1.6: $\lambda$ |
| Condition number | $\kappa = \lambda_{\max}(\mathbf{A}) / \lambda_{\min}(\mathbf{A}) \ge 1$ | `3M1`: $k$ (collides with iteration index $k$) |
| Adam moments & decay rates | $\mathbf{m}_t, \mathbf{v}_t, \hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$ with $\beta_1, \beta_2$ (Kingma & Ba) | `Maths-for-ML`: $\mathbf{m}_t, \mathbf{s}_t, \hat{\mathbf{m}}_t, \hat{\mathbf{s}}_t, \beta_m, \beta_s$ |
| Constrained multipliers *(local scope)* | $\boldsymbol{\lambda}\in\mathbb{R}^m$ for equalities $h_i(\mathbf{x})=0$; $\boldsymbol{\mu}\in\mathbb{R}_{\ge 0}^p$ for inequalities $g_j(\mathbf{x})\le 0$ | `MLMI/4F10/04`: $\max$ w/ $g\ge 0$, $\lambda$; `comp0086`: $\lambda$ for ineq. *(disambiguated from L2 weight $\lambda$ and mean $\mu$)* |
| Penalty & barrier weights | $\rho > 0$ (quadratic penalty), $t > 0$ (log/inverse barrier, $-\frac{1}{t}\ln(-g_j)$) | `3M1`: $\kappa$ (reserved for condition number) |
| Logistic data & params (`L05`) | Input $\mathbf{x}_n\in\mathbb{R}^D$, label $y_n\in\{0,1\}$, parameters $\boldsymbol{\theta}\in\mathbb{R}^D$ | `comp0137` (Prince): $\mathbf{x}, w, \boldsymbol{\phi}$ |
| Logarithms & expectations | $\ln$ (natural log, nats), $\mathbb{E}[\cdot], \mathrm{Var}[\cdot]$ | `Maths-for-ML`: `\log`, `\E`, `\V` |

### 1. Gradient, Jacobian & Hessian

Let $f : \mathcal{X} \to \mathbb{R}$ be defined on an open set $\mathcal{X} \subseteq \mathbb{R}^d$.

- **Gradient** (for $f \in C^1(\mathcal{X})$): the column vector of first partial derivatives,
  $$\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1}(\mathbf{x}) \\ \vdots \\ \frac{\partial f}{\partial x_d}(\mathbf{x}) \end{bmatrix} \in \mathbb{R}^d.$$
- **Jacobian** (for a vector-valued map $\mathbf{r} : \mathcal{X} \to \mathbb{R}^m$): the $m \times d$ matrix whose rows are transposed gradients of the components $r_j$,
  $$\mathbf{J}_{\mathbf{r}}(\mathbf{x}) = \begin{bmatrix} \frac{\partial r_1}{\partial x_1} & \cdots & \frac{\partial r_1}{\partial x_d} \\ \vdots & \ddots & \vdots \\ \frac{\partial r_m}{\partial x_1} & \cdots & \frac{\partial r_m}{\partial x_d} \end{bmatrix} \in \mathbb{R}^{m \times d}.$$
  For a scalar function $f$ ($m=1$), $\mathbf{J}_f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \in \mathbb{R}^{1 \times d}$. *(Note: some libraries such as `comp0137/04_Classification` name the column gradient `.jacobian()`.)*
- **Hessian** (for $f \in C^2(\mathcal{X})$): the $d \times d$ matrix of second partial derivatives,
  $$\mathbf{H}(\mathbf{x}) = \nabla^2 f(\mathbf{x}) = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1^2} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_d} \\ \vdots & \ddots & \vdots \\ \frac{\partial^2 f}{\partial x_d \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_d^2} \end{bmatrix} \in \mathbb{R}^{d \times d}.$$
  By **Schwarz's (Clairaut's) Theorem**, continuity of the second partials implies $\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$, so $\mathbf{H}(\mathbf{x}) = \mathbf{H}(\mathbf{x})^\top$ is **symmetric** and has all real eigenvalues with an orthonormal eigenbasis.

**Linear-algebraic gradient identities** (for constant symmetric $\mathbf{A} = \mathbf{A}^\top \in \mathbb{R}^{d\times d}$ and $\mathbf{b}\in\mathbb{R}^d$):
$$\nabla_{\mathbf{x}}(\mathbf{b}^\top \mathbf{x}) = \mathbf{b}, \qquad \nabla_{\mathbf{x}}\!\left(\tfrac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x}\right) = \mathbf{A}\mathbf{x}, \qquad \nabla_{\mathbf{x}}^2\!\left(\tfrac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x}\right) = \mathbf{A}.$$
For residual least squares $f(\mathbf{x}) = \|\mathbf{r}(\mathbf{x})\|_2^2 = \mathbf{r}(\mathbf{x})^\top \mathbf{r}(\mathbf{x})$:
$$\nabla f(\mathbf{x}) = 2\,\mathbf{J}_{\mathbf{r}}(\mathbf{x})^\top \mathbf{r}(\mathbf{x}), \qquad \nabla^2 f(\mathbf{x}) = 2\,\mathbf{J}_{\mathbf{r}}(\mathbf{x})^\top \mathbf{J}_{\mathbf{r}}(\mathbf{x}) + 2\sum_{j=1}^m r_j(\mathbf{x})\,\nabla^2 r_j(\mathbf{x}).$$

### 2. Directional Derivatives, Cauchy–Schwarz & Taylor Expansions

For a direction $\mathbf{v}\in\mathbb{R}^d$, define the 1D slice $\phi(s) = f(\mathbf{x}_0 + s\mathbf{v})$. By the multivariable chain rule:
1. **Directional derivative:**
   $$D_{\mathbf{v}} f(\mathbf{x}_0) := \phi'(0) = \lim_{s\to 0} \frac{f(\mathbf{x}_0 + s\mathbf{v}) - f(\mathbf{x}_0)}{s} = \nabla f(\mathbf{x}_0)^\top \mathbf{v}.$$
2. **Second directional derivative (directional curvature):**
   $$\phi''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x}_0)\mathbf{v}.$$
3. **Cauchy–Schwarz Inequality:** For all $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$,
   $$|\mathbf{a}^\top \mathbf{b}| \le \|\mathbf{a}\|_2 \|\mathbf{b}\|_2,$$
   with equality $\mathbf{a}^\top \mathbf{b} = \|\mathbf{a}\|_2\|\mathbf{b}\|_2$ iff one vector is a non-negative scalar multiple of the other.
4. **First- and second-order Taylor expansions:** Writing $\mathbf{s} = \mathbf{x} - \mathbf{x}_0$:
   - If $f \in C^1(\mathcal{X})$:
     $$f(\mathbf{x}_0 + \mathbf{s}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top \mathbf{s} + o(\|\mathbf{s}\|_2), \qquad \|\mathbf{s}\|_2 \to 0.$$
   - If $f \in C^2(\mathcal{X})$:
     $$f(\mathbf{x}_0 + \mathbf{s}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top \mathbf{s} + \tfrac{1}{2}\mathbf{s}^\top \mathbf{H}(\mathbf{x}_0)\mathbf{s} + o(\|\mathbf{s}\|_2^2), \qquad \|\mathbf{s}\|_2 \to 0.$$
   Here $r(\mathbf{s}) = o(\|\mathbf{s}\|_2^k)$ means $\lim_{\|\mathbf{s}\|_2 \to 0} r(\mathbf{s}) / \|\mathbf{s}\|_2^k = 0$.

### 3. Definiteness & $2 \times 2$ Eigenvalue Classification

For a real symmetric matrix $\mathbf{H} \in \mathbb{R}^{d\times d}$ with eigenvalues $\lambda_1 \le \cdots \le \lambda_d$:
- **Positive definite (PD, $\mathbf{H} \succ 0$):** $\mathbf{v}^\top \mathbf{H}\mathbf{v} > 0\;\forall\mathbf{v}\neq \mathbf{0} \iff \lambda_1 > 0$.
- **Positive semidefinite (PSD, $\mathbf{H} \succeq 0$):** $\mathbf{v}^\top \mathbf{H}\mathbf{v} \ge 0\;\forall\mathbf{v} \iff \lambda_1 \ge 0$.
- **Negative definite (ND, $\mathbf{H} \prec 0$):** $\mathbf{v}^\top \mathbf{H}\mathbf{v} < 0\;\forall\mathbf{v}\neq \mathbf{0} \iff \lambda_d < 0$.
- **Indefinite:** $\lambda_1 < 0 < \lambda_d$ (positive curvature in some directions, negative in others).

In $d = 2$, since $\mathrm{tr}(\mathbf{H}) = \lambda_1 + \lambda_2$ and $\det(\mathbf{H}) = \lambda_1 \lambda_2$, the eigenvalues are $\frac{1}{2}\bigl(\mathrm{tr}(\mathbf{H}) \pm \sqrt{\mathrm{tr}(\mathbf{H})^2 - 4\det(\mathbf{H})}\bigr)$, yielding the rapid classification:
- $\det(\mathbf{H}) > 0$ and $\mathrm{tr}(\mathbf{H}) > 0$ (equivalently $H_{11} > 0$) $\iff \mathbf{H} \succ 0$.
- $\det(\mathbf{H}) > 0$ and $\mathrm{tr}(\mathbf{H}) < 0$ (equivalently $H_{11} < 0$) $\iff \mathbf{H} \prec 0$.
- $\det(\mathbf{H}) < 0 \iff \mathbf{H}$ is indefinite (saddle).
- $\det(\mathbf{H}) = 0 \implies$ degenerate (at least one zero eigenvalue; higher-order terms required).

### 4. Constraint Tangent Space & Level-Set Geometry

For any smooth constraint surface $\mathcal{M} = \{\mathbf{x}\in\mathbb{R}^d : h(\mathbf{x}) = 0\}$ with $\nabla h(\mathbf{x}_0) \neq \mathbf{0}$, consider any smooth curve $\boldsymbol{\gamma}(s) \in \mathcal{M}$ with $\boldsymbol{\gamma}(0) = \mathbf{x}_0$ and velocity (tangent vector) $\mathbf{v} = \boldsymbol{\gamma}'(0)$. Differentiating $h(\boldsymbol{\gamma}(s)) \equiv 0$ at $s = 0$ yields
$$\nabla h(\mathbf{x}_0)^\top \mathbf{v} = 0.$$
Thus $\nabla h(\mathbf{x}_0)$ is **orthogonal to every tangent direction** of the level set $h(\mathbf{x}) = 0$. For $m$ equality constraints $\mathbf{h}(\mathbf{x}) = \mathbf{0}$ with linearly independent gradients $\nabla h_1(\mathbf{x}_0), \ldots, \nabla h_m(\mathbf{x}_0)$, the **tangent space** is $\mathcal{T}(\mathbf{x}_0) = \ker(\mathbf{J}_{\mathbf{h}}(\mathbf{x}_0)) = \{\mathbf{v}\in\mathbb{R}^d : \nabla h_i(\mathbf{x}_0)^\top \mathbf{v} = 0\;\forall i\}$.

### Worked Example 5.0 — Gradient, Hessian, Directional Derivative & Taylor Approximation
Let $f(x, y) = \sin x \cos y + 0.1(x^2 + y^2)$ at $\mathbf{x}_0 = (1.0, 0.5)^\top$, with unit direction $\mathbf{u} = (0.6, 0.8)^\top$ and step $\rho = 0.1$.
1. Derivatives:
   $$\nabla f(x, y) = \begin{bmatrix} \cos x \cos y + 0.2x \\ -\sin x \sin y + 0.2y \end{bmatrix}, \qquad \mathbf{H}(x, y) = \begin{bmatrix} 0.2 - \sin x \cos y & -\cos x \sin y \\ -\cos x \sin y & 0.2 - \sin x \cos y \end{bmatrix}.$$
2. Evaluate at $(1.0, 0.5)$:
   - $f(\mathbf{x}_0) \approx 0.863460$.
   - $\nabla f(\mathbf{x}_0) \approx (0.674160, -0.303423)^\top$, $\|\nabla f(\mathbf{x}_0)\|_2 \approx 0.739295$.
   - $\mathbf{H}(\mathbf{x}_0) \approx \begin{bmatrix} -0.538460 & -0.259035 \\ -0.259035 & -0.538460 \end{bmatrix}$, $\mathrm{tr}(\mathbf{H}) \approx -1.076921$, $\det(\mathbf{H}) \approx 0.222840 > 0$.
   - Eigenvalues: $\lambda_1 \approx -0.797495$, $\lambda_2 \approx -0.279426 \implies \mathbf{H}(\mathbf{x}_0) \prec 0$ (locally concave region).
3. Directional derivative & Taylor approximations at $\mathbf{x}_0 + 0.1\mathbf{u} = (1.06, 0.58)^\top$:
   - $D_{\mathbf{u}} f(\mathbf{x}_0) = \nabla f(\mathbf{x}_0)^\top \mathbf{u} \approx 0.161758$.
   - True value: $f(1.06, 0.58) \approx 0.87569278$.
   - 1st-order Taylor $T_1 = f(\mathbf{x}_0) + \rho D_{\mathbf{u}} f(\mathbf{x}_0) \approx 0.87963604$ (error $3.94 \times 10^{-3}$).
   - 2nd-order Taylor $T_2 = T_1 + \frac{1}{2}\rho^2 \mathbf{u}^\top \mathbf{H}(\mathbf{x}_0)\mathbf{u} \approx 0.87570037$ (error $7.59 \times 10^{-6}$, over $500\times$ more accurate).

---

## `05.1` Optimality Conditions, Convex Sets/Epigraphs & Hessian Convexity Proof (1D & $d$D)

### 1. Problem Formulation & Canonical ML Objectives

A general continuous optimization problem takes the form
$$\min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x}) \quad \text{subject to} \quad h_i(\mathbf{x}) = 0 \;\; (i = 1, \ldots, m), \qquad g_j(\mathbf{x}) \le 0 \;\; (j = 1, \ldots, p).$$
The **feasible region** is $C = \{\mathbf{x} \in \mathcal{X} : h_i(\mathbf{x}) = 0\;\forall i,\; g_j(\mathbf{x}) \le 0\;\forall j\}$. Note that maximizing $f$ is equivalent to minimizing $-f$.

- **Global minimizer:** $\mathbf{x}^\star \in C$ such that $f(\mathbf{x}^\star) \le f(\mathbf{x})\;\forall \mathbf{x} \in C$. We write $\mathbf{x}^\star \in \arg\min_{\mathbf{x}\in C} f(\mathbf{x})$ (set-valued: a minimizer need not exist or be unique). It is **strict** (strong) if $f(\mathbf{x}^\star) < f(\mathbf{x})\;\forall \mathbf{x}\in C\setminus\{\mathbf{x}^\star\}$.
- **Local minimizer:** $\mathbf{x}^\star \in C$ such that $\exists\,\delta > 0$ with $f(\mathbf{x}^\star) \le f(\mathbf{x})$ for all $\mathbf{x}\in C$ satisfying $\|\mathbf{x} - \mathbf{x}^\star\|_2 < \delta$. It is **strict** if the inequality is strict for $\mathbf{x}\neq \mathbf{x}^\star$.

Three canonical ML objectives illustrate the framework:
1. **Linear regression (least squares):** $f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$, minimizing $J(\mathbf{w}, b) = \sum_{n=1}^N (y_n - \mathbf{w}^\top \mathbf{x}_n - b)^2$. (On `crickets.csv`, $N = 15$: $\hat{w} \approx 3.291095$, $\hat{b} \approx 25.232305$, $\mathrm{SSE} \approx 190.547389$, $\mathrm{MSE} \approx 12.703159$.)
2. **Binary logistic regression (cross-entropy):** With $y_n \in \{0, 1\}$, logit $a_n = \boldsymbol{\theta}^\top \mathbf{x}_n + b$, and $p_n = \sigma(a_n) = (1 + e^{-a_n})^{-1}$:
   $$J(\boldsymbol{\theta}, b) = -\frac{1}{N}\sum_{n=1}^N \bigl[y_n \ln p_n + (1 - y_n)\ln(1 - p_n)\bigr] = \frac{1}{N}\sum_{n=1}^N \bigl[\ln(1 + e^{a_n}) - y_n a_n\bigr].$$
   *(Sign convention note: `Maths-for-ML/optimisation.tex` writes $a_n = \boldsymbol{\theta}^\top \mathbf{x}_n - b$, yielding $e^{-\boldsymbol{\theta}^\top\mathbf{x}_n + b}$ and an equivalent rewritten loss; here we standardize on $+b$ in the logit.)*
3. **$K$-means clustering (non-convex, mixed discrete/continuous):** Given $\{\mathbf{x}_n\}_{n=1}^N \subset \mathbb{R}^D$, minimize distortion $J(\{\boldsymbol{\mu}_k\}, \{r_{nk}\}) = \sum_{n=1}^N \sum_{k=1}^K r_{nk} \|\mathbf{x}_n - \boldsymbol{\mu}_k\|_2^2$ with one-hot assignments $r_{nk} \in \{0, 1\}$, $\sum_k r_{nk} = 1$.

### 2. Unconstrained & Interior Optimality Conditions

Let $f : \Theta \to \mathbb{R}$ be defined on an open set $\Theta \subseteq \mathbb{R}^d$. For a general feasible set $C$, a **feasible direction** $\mathbf{d} \neq \mathbf{0}$ satisfies $\boldsymbol{\theta}^\star + s\mathbf{d} \in C$ for all sufficiently small $s > 0$; a first-order necessary condition for a local minimum is $\nabla f(\boldsymbol{\theta}^\star)^\top \mathbf{d} \ge 0$ for all feasible $\mathbf{d}$.

When $\boldsymbol{\theta}^\star$ is an **interior** point (unconstrained problem) and $f \in C^2(\Theta)$, write $\mathbf{g}(\boldsymbol{\theta}) = \nabla f(\boldsymbol{\theta})$ and $\mathbf{H}(\boldsymbol{\theta}) = \nabla^2 f(\boldsymbol{\theta})$. A point with $\mathbf{g}(\boldsymbol{\theta}) = \mathbf{0}$ is a **stationary (critical) point**.

- **First-order necessary condition (FONC):** If $\boldsymbol{\theta}^\star$ is a local minimizer, then $\mathbf{g}(\boldsymbol{\theta}^\star) = \mathbf{0}$.
  *(Proof: both $\mathbf{d}$ and $-\mathbf{d}$ are feasible, so $\mathbf{g}^\top \mathbf{d} \ge 0$ and $-\mathbf{g}^\top \mathbf{d} \ge 0$ for every $\mathbf{d}\in\mathbb{R}^d$, forcing $\mathbf{g} = \mathbf{0}$.)*
- **Second-order necessary condition (SONC):** If $\boldsymbol{\theta}^\star$ is a local minimizer, then $\mathbf{g}(\boldsymbol{\theta}^\star) = \mathbf{0}$ and $\mathbf{H}(\boldsymbol{\theta}^\star) \succeq 0$.
  *(Proof: by 2nd-order Taylor, $0 \le f(\boldsymbol{\theta}^\star + s\mathbf{d}) - f(\boldsymbol{\theta}^\star) = \frac{1}{2}s^2 \mathbf{d}^\top \mathbf{H}(\boldsymbol{\theta}^\star)\mathbf{d} + o(s^2)$; divide by $s^2 > 0$ and let $s\to 0$.)*
- **Second-order sufficient condition (SOSC):** If $\mathbf{g}(\boldsymbol{\theta}^\star) = \mathbf{0}$ and $\mathbf{H}(\boldsymbol{\theta}^\star) \succ 0$, then $\boldsymbol{\theta}^\star$ is a **strict** local minimizer.
  *(Proof: let $\lambda_{\min} > 0$ be the smallest eigenvalue of $\mathbf{H}(\boldsymbol{\theta}^\star)$. For $\|\mathbf{s}\|_2$ small enough that $|o(\|\mathbf{s}\|_2^2)| \le \frac{1}{4}\lambda_{\min}\|\mathbf{s}\|_2^2$, we get $f(\boldsymbol{\theta}^\star+\mathbf{s}) - f(\boldsymbol{\theta}^\star) \ge \frac{1}{4}\lambda_{\min}\|\mathbf{s}\|_2^2 > 0$ for all $\mathbf{s}\neq\mathbf{0}$.)*

**Counterexamples showing why the conditions are not equivalences:**
- $f(\theta) = \theta^4$ has a strict global minimum at $\theta^\star = 0$, yet $f''(0) = 0$ ($\mathbf{H} \succ 0$ is sufficient, **not** necessary).
- $f(\theta) = \theta^3$ satisfies $f'(0) = 0$ and $f''(0) = 0$ ($\mathbf{H} \succeq 0$), yet $\theta = 0$ is an inflection/saddle point, not a local minimum ($\mathbf{H} \succeq 0$ is necessary, **not** sufficient).

### 3. Worked Classification Examples

#### Example 5.1a — Five-Case Parametric Quadratic (`Maths-for-ML` §1.2)
For fixed $p \in \mathbb{R}$, let $f(x, y) = (p - 1)x^2 + (p + 1)y^2$. Then
$$\nabla f(x, y) = \begin{bmatrix} 2(p - 1)x \\ 2(p + 1)y \end{bmatrix}, \qquad \nabla^2 f(x, y) = \begin{bmatrix} 2(p - 1) & 0 \\ 0 & 2(p + 1) \end{bmatrix},$$
with constant eigenvalues $\lambda_1 = 2(p - 1)$ and $\lambda_2 = 2(p + 1)$:
1. $p > 1$: $\lambda_1, \lambda_2 > 0 \implies \mathbf{H} \succ 0$; $(0, 0)$ is the unique strict global minimizer.
2. $-1 < p < 1$: $\lambda_1 < 0 < \lambda_2 \implies \mathbf{H}$ indefinite; $(0, 0)$ is a saddle point.
3. $p < -1$: $\lambda_1, \lambda_2 < 0 \implies \mathbf{H} \prec 0$; $(0, 0)$ is the unique strict global maximizer.
4. $p = 1$: $f(x, y) = 2y^2$; every point $(x, 0)$ on the $x$-axis is a non-strict global minimizer ($f = 0$).
5. $p = -1$: $f(x, y) = -2x^2$; every point $(0, y)$ on the $y$-axis is a non-strict global maximizer ($f = 0$).

#### Example 5.1b — Four Stationary Points of $f(x, y) = \frac{x^3}{3} + xy^2 - x$ (`CW2` Ex. 1)
$$\nabla f(x, y) = \begin{bmatrix} x^2 + y^2 - 1 \\ 2xy \end{bmatrix} = \mathbf{0}, \qquad \mathbf{H}(x, y) = \begin{bmatrix} 2x & 2y \\ 2y & 2x \end{bmatrix}.$$
From $2xy = 0$, either $y = 0$ (forcing $x^2 = 1 \implies x = \pm 1$) or $x = 0$ (forcing $y^2 = 1 \implies y = \pm 1$). Hence there are **exactly four** stationary points (all on the unit circle):
- $(1, 0)$: $\mathbf{H} = \mathrm{diag}(2, 2) \succ 0 \implies$ strict **local minimum**, $f(1, 0) = -\frac{2}{3}$. *(Not global: $f(x, 0) \to -\infty$ as $x\to -\infty$.)*
- $(-1, 0)$: $\mathbf{H} = \mathrm{diag}(-2, -2) \prec 0 \implies$ strict **local maximum**, $f(-1, 0) = +\frac{2}{3}$.
- $(0, +1)$ and $(0, -1)$: $\mathbf{H} = \begin{bmatrix} 0 & \pm 2 \\ \pm 2 & 0 \end{bmatrix}$, eigenvalues $+2, -2$ ($\det \mathbf{H} = -4 < 0$) $\implies$ **saddle points**, $f = 0$.

Notice also that $\det \mathbf{H}(x, y) = 4(x^2 - y^2) = 0$ along the diagonals $y = \pm x$, where Newton's step becomes singular.

### 4. Convex Sets, Epigraphs & Convex Functions

- **Convex set:** $\mathcal{S} \subseteq \mathbb{R}^d$ is convex if for all $\mathbf{x}, \mathbf{x}' \in \mathcal{S}$ and all $\alpha \in [0, 1]$, $\alpha \mathbf{x} + (1 - \alpha)\mathbf{x}' \in \mathcal{S}$. (Intersections of convex sets, half-spaces, balls, polyhedra, and affine images of convex sets are convex.)
- **Epigraph:** $\operatorname{epi}(f) = \{(\mathbf{x}, r) \in \mathcal{X} \times \mathbb{R} : f(\mathbf{x}) \le r\}$.
- **Convex function:** $f : \mathcal{X} \to \mathbb{R}$ on a convex domain $\mathcal{X} \subseteq \mathbb{R}^d$ is **convex** if
  $$f\bigl(\alpha \mathbf{x} + (1 - \alpha)\mathbf{x}'\bigr) \le \alpha f(\mathbf{x}) + (1 - \alpha)f(\mathbf{x}') \qquad \forall \mathbf{x}, \mathbf{x}' \in \mathcal{X},\;\forall \alpha \in [0, 1].$$
  Equivalently, $\operatorname{epi}(f)$ is a convex set. It is **strictly convex** if the inequality is strict whenever $\mathbf{x} \neq \mathbf{x}'$ and $0 < \alpha < 1$. It is **concave** if $-f$ is convex.
  *(If $g$ is convex, every sublevel set $\{\mathbf{x} : g(\mathbf{x}) \le c\}$ is convex — essential for convex feasible regions in §05.4.)*
- **Canonical 1D convex functions:** $x^2$ ($\mathbb{R}$); $e^{ax}$ ($\mathbb{R}$, any $a\in\mathbb{R}$); $-\ln x$ ($(0,\infty)$); $x^a$ ($(0,\infty)$, $a \ge 1$ or $a \le 0$); $|x|^a$ ($\mathbb{R}$, $a \ge 1$); $x\ln x$ ($(0,\infty)$, negative entropy).

### 5. Fundamental First- and Second-Order Proofs

**Proposition 5.1.1 (Monotonicity via MVT):** Let $f : I \to \mathbb{R}$ be differentiable on an open interval $I \subseteq \mathbb{R}$. If $f'(x) \ge 0$ for all $x \in I$, then $f$ is non-decreasing on $I$.
*Proof:* For any $a < b$ in $I$, the Mean Value Theorem gives $c \in (a, b)$ with $f(b) - f(a) = f'(c)(b - a) \ge 0$, so $f(b) \ge f(a)$. $\square$

**Proposition 5.1.2 (Direction of Steepest Ascent):** Let $f : \mathcal{X} \to \mathbb{R}$ be differentiable on open $\mathcal{X} \subseteq \mathbb{R}^d$. If $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$, the unique unit direction maximizing the first-order local increase of $f$ is $\mathbf{u}^\star = \nabla f(\mathbf{x}_0) / \|\nabla f(\mathbf{x}_0)\|_2$.
*Proof:* For any unit vector $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$) and $\rho > 0$,
$$f(\mathbf{x}_0 + \rho\mathbf{u}) = f(\mathbf{x}_0) + \rho\,\nabla f(\mathbf{x}_0)^\top \mathbf{u} + o(\rho), \qquad \rho \to 0.$$
By Cauchy–Schwarz, $\nabla f(\mathbf{x}_0)^\top \mathbf{u} \le \|\nabla f(\mathbf{x}_0)\|_2 \|\mathbf{u}\|_2 = \|\nabla f(\mathbf{x}_0)\|_2$, with equality if and only if $\mathbf{u} = \mathbf{u}^\star$. Applying the result to $-f$ shows $-\mathbf{u}^\star$ is the steepest-descent direction. $\square$

**Theorem 5.1.3 (Hessian Characterization of Convexity):** Let $f : \mathcal{X} \to \mathbb{R}$ be $C^2$ on an open convex set $\mathcal{X} \subseteq \mathbb{R}^d$. Then $f$ is convex **if and only if** $\nabla^2 f(\mathbf{x}) \succeq 0$ for every $\mathbf{x} \in \mathcal{X}$.

*Proof:*
- **Part 1 — One dimension ($d = 1$).**
  - *($\Leftarrow$)* Assume $f''(x) \ge 0$ on an open interval $I$. By Proposition 5.1.1 applied to $f'$, $f'$ is non-decreasing on $I$. For any $z, w \in I$, the Fundamental Theorem of Calculus gives the **supporting-tangent inequality**
    $$f(w) - f(z) = \int_z^w f'(s)\,\mathrm{d}s \ge f'(z)(w - z), \qquad \text{i.e., } f(w) \ge f(z) + f'(z)(w - z).$$
    *(Check: if $w > z$, $f'(s) \ge f'(z)$ on $[z, w]$; if $w < z$, $\int_w^z f'(s)\,\mathrm{d}s \le f'(z)(z - w)$, and negating both sides gives the same inequality.)*
    Now fix $a, b \in I$, $\alpha \in [0, 1]$, and set $z = \alpha a + (1 - \alpha)b \in I$. Apply the tangent inequality at $z$ to both $w = a$ and $w = b$:
    $$f(a) \ge f(z) + f'(z)(a - z), \qquad f(b) \ge f(z) + f'(z)(b - z).$$
    Multiply the first by $\alpha$, the second by $1 - \alpha$, and add. Since $\alpha(a - z) + (1 - \alpha)(b - z) = 0$, the derivative terms cancel, leaving
    $$f\bigl(\alpha a + (1 - \alpha)b\bigr) \le \alpha f(a) + (1 - \alpha)f(b).$$
  - *($\Rightarrow$)* Assume $f$ is convex on $I$. For any $x \in I$ and small $h \neq 0$ with $x \pm h \in I$, convexity at the midpoint $x = \frac{1}{2}(x + h) + \frac{1}{2}(x - h)$ gives $f(x) \le \frac{1}{2}[f(x+h) + f(x-h)]$, so
    $$\frac{f(x + h) - 2f(x) + f(x - h)}{h^2} \ge 0.$$
    By 2nd-order Taylor expansion, $f(x \pm h) = f(x) \pm h f'(x) + \frac{1}{2}h^2 f''(x) + o(h^2)$, so the quotient converges to $f''(x)$ as $h \to 0$. Thus $f''(x) \ge 0$.
- **Part 2 — Higher dimensions ($d \ge 2$).**
  For any $\mathbf{x} \in \mathcal{X}$ and direction $\mathbf{v} \in \mathbb{R}^d$, restrict $f$ to the 1D open-interval slice $\phi(s) = f(\mathbf{x} + s\mathbf{v})$. By the chain rule, $\phi''(s) = \mathbf{v}^\top \nabla^2 f(\mathbf{x} + s\mathbf{v})\mathbf{v}$.
  - *($\Leftarrow$)* If $\nabla^2 f(\mathbf{z}) \succeq 0$ for all $\mathbf{z}\in\mathcal{X}$, then $\phi''(s) \ge 0$ everywhere on the domain of $\phi$, so every line restriction is convex by Part 1. Given $\mathbf{x}, \mathbf{x}' \in \mathcal{X}$, taking $\mathbf{v} = \mathbf{x}' - \mathbf{x}$ yields $f(\alpha\mathbf{x} + (1-\alpha)\mathbf{x}') \le \alpha f(\mathbf{x}) + (1-\alpha)f(\mathbf{x}')$.
  - *($\Rightarrow$)* If $f$ is convex, every slice $\phi$ is convex (since $\alpha(\mathbf{x}+s_1\mathbf{v}) + (1-\alpha)(\mathbf{x}+s_2\mathbf{v}) = \mathbf{x} + (\alpha s_1 + (1-\alpha)s_2)\mathbf{v}$). By Part 1, $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} = \phi''(0) \ge 0$ for every $\mathbf{v}\in\mathbb{R}^d$, i.e., $\nabla^2 f(\mathbf{x}) \succeq 0$. $\square$

*(Remark: $\nabla^2 f(\mathbf{x}) \succ 0$ everywhere is **sufficient** for strict convexity, though not necessary — e.g., $f(x, y) = x^4 + y^4$ is strictly convex with $\mathbf{H}(\mathbf{0}) = \mathbf{0}$.)*

**Theorem 5.1.4 (Local $\implies$ Global Minimizer for Convex Programs):** Let $f$ be convex on a convex feasible set $C$ (differentiability is **not** required). Then every local minimizer $\mathbf{x}^\star \in C$ is a global minimizer. Moreover, if $f$ is strictly convex, the global minimizer (if it exists) is unique; if $f \in C^1$ and $C = \mathbb{R}^d$, $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ is both necessary and sufficient for global minimality.
*Proof:* Suppose for contradiction that $\mathbf{x}^\star$ is a local minimizer yet there exists $\mathbf{y} \in C$ with $f(\mathbf{y}) < f(\mathbf{x}^\star)$. For any $\alpha \in (0, 1)$, convexity of $C$ guarantees $\mathbf{x}_\alpha = (1 - \alpha)\mathbf{x}^\star + \alpha \mathbf{y} \in C$, and convexity of $f$ gives
$$f(\mathbf{x}_\alpha) \le (1 - \alpha)f(\mathbf{x}^\star) + \alpha f(\mathbf{y}) < f(\mathbf{x}^\star).$$
Since $\|\mathbf{x}_\alpha - \mathbf{x}^\star\|_2 = \alpha \|\mathbf{y} - \mathbf{x}^\star\|_2$ can be made arbitrarily small, this contradicts local minimality. For uniqueness under strict convexity, if $\mathbf{x}_1 \neq \mathbf{x}_2$ both attain $f^\star$, then $f(\frac{1}{2}\mathbf{x}_1 + \frac{1}{2}\mathbf{x}_2) < f^\star$, contradiction. Finally, if $f \in C^1$ and $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, the multivariate tangent inequality $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \nabla f(\mathbf{x}^\star)^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$ proves global minimality directly. $\square$

*(Practical geometric insight from `comp0086` p. 278: for a convex function, knowing $f(\mathbf{x})$ and $\nabla f(\mathbf{x})$ at a single point eliminates an entire half-space — the global minimum must lie in $\{\mathbf{y} : \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) \le 0\}$.)*

### Worked Example 5.1c — Convexity Check on Three Quadratics/Quartics & Non-Convex Surface
1. $f_1(x, y) = x^2 + xy + y^2$: $\mathbf{H} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$, eigenvalues $1, 3 > 0 \implies$ strictly convex; unique global min $(0, 0)$, $f_1 = 0$.
2. $f_2(x, y) = x^4 + y^4$: $\mathbf{H} = \mathrm{diag}(12x^2, 12y^2) \succeq 0$ everywhere $\implies$ convex (indeed strictly convex); unique global min $(0, 0)$ despite $\mathbf{H}(0, 0) = \mathbf{0}$.
3. $f_3(x, y) = x^2 - y^2$: $\mathbf{H} = \mathrm{diag}(2, -2)$ indefinite $\implies$ non-convex; $(0, 0)$ is a saddle point and $f_3$ is unbounded below.
4. Non-convex $f(x, y) = \sin x \cos y + 0.1(x^2 + y^2)$ (unified objective replacing `optimisation.ipynb` mismatch, see `E-P0-11`): global unconstrained minimum at $\mathbf{x}^\star \approx (-1.306440, 0.000000)$ with $f(\mathbf{x}^\star) \approx -0.794582$. *(Compare the related function $f_{ss}(x, y) = \sin x \sin y + 0.1(x^2 + y^2)$ used in `optimisation.ipynb` Cell 26: from $(1.0, -1.0)$, Newton converges in 5 steps to $(1.297870, -1.297870)$ with $f_{ss} \approx -0.590449$, $\|\nabla f_{ss}\|_2 \approx 7.85 \times 10^{-17}$.)*

---

## `05.2` Line Search (Golden Section), Steepest Descent, Momentum, Newton, Barzilai–Borwein, CG & Gauss–Newton

### 1. General Descent Template, Stopping Criteria & Convergence Rate

Every iterative continuous optimizer follows the loop:
$$\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{d}_k,$$
where $\mathbf{d}_k$ is a **descent direction** satisfying $\mathbf{d}_k^\top \nabla f(\mathbf{x}_k) < 0$ (guaranteeing $f(\mathbf{x}_k + \alpha \mathbf{d}_k) < f(\mathbf{x}_k)$ for sufficiently small $\alpha > 0$) and $\alpha_k > 0$ is a step size (fixed, scheduled, or found by 1D line search).

- **Standard stopping criteria:** $|f(\mathbf{x}_{k+1}) - f(\mathbf{x}_k)| < \varepsilon_f$, $\|\mathbf{x}_{k+1} - \mathbf{x}_k\|_2 < \varepsilon_x$, or $\|\nabla f(\mathbf{x}_k)\|_2 < \varepsilon_g$ (plus a maximum-iteration safeguard). Near flat plateaus, small step changes do **not** guarantee optimality; prefer checking $\|\nabla f(\mathbf{x}_k)\|_2$.
- **Order and ratio of convergence:** If $\mathbf{x}_k \to \mathbf{x}^\star$ and
  $$\lim_{k\to\infty} \frac{\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|_2}{\|\mathbf{x}_k - \mathbf{x}^\star\|_2^p} = \beta \in (0, \infty),$$
  then $p$ is the **order of convergence** and $\beta$ is the **convergence ratio**:
  - $p = 1, \beta \in (0, 1)$: **linear** (e.g., steepest descent).
  - $1 < p < 2$ (or $p = 1$ with $\beta_k \to 0$): **superlinear** (e.g., 1D secant, $p = \varphi \approx 1.618$).
  - $p = 2$: **quadratic** (e.g., Newton–Raphson near a non-singular minimum — accurate digits roughly double each step).

### 2. Derivative-Free 1D Line Search: Ternary & Golden Section

A function $f$ is **unimodal** on $[a, b]$ if it has a unique minimizer $x^\star \in [a, b]$ and is strictly decreasing on $[a, x^\star]$ and strictly increasing on $[x^\star, b]$.

- **Ternary Search** (`L05`): Given bracket $[a, d]$ of width $L = d - a$, evaluate at $b = a + \frac{1}{3}L$ and $c = a + \frac{2}{3}L$.
  - If $f(b) < f(c)$, unimodality excludes $(c, d]$ $\implies$ set $d \leftarrow c$.
  - Otherwise, unimodality excludes $[a, b)$ $\implies$ set $a \leftarrow b$.
  - Each step shrinks width by $\frac{2}{3} \approx 0.6667$ at the cost of **2 new function evaluations** (efficiency factor per evaluation: $(2/3)^{1/2} \approx 0.8165$).

- **Golden Section Search** (`3M1`): Reuse one interior evaluation per step! Given $[a, b]$ with width $I_1 = b - a$, place interior points $c = b - \tau I_1$ and $d = a + \tau I_1$ where $\tau \in (0.5, 1)$ is fixed. After discarding one subinterval, the new width is $I_2 = \tau I_1$. To reuse the surviving point at the same relative position in the new interval, require:
  $$\frac{I_2}{I_1} = \frac{I_1 - I_2}{I_2} \iff \tau = \frac{1 - \tau}{\tau} \iff \tau^2 + \tau - 1 = 0 \implies \tau = \frac{\sqrt{5} - 1}{2} \approx 0.618034.$$
  *(Note: $\tau = \varphi^{-1}$ where $\varphi = \frac{1+\sqrt{5}}{2}$ is the golden ratio, and $1 - \tau = \tau^2 \approx 0.381966$.)*
  - If $f(c) < f(d)$: update $b \leftarrow d$, reuse $d \leftarrow c$ ($f(d) \leftarrow f(c)$), and evaluate only the new $c = b - \tau(b - a)$.
  - Otherwise: update $a \leftarrow c$, reuse $c \leftarrow d$ ($f(c) \leftarrow f(d)$), and evaluate only the new $d = a + \tau(b - a)$.
  - Each step shrinks width by $\tau \approx 0.618034$ using only **1 new function evaluation** (strictly better than ternary search's $0.8165$ per evaluation!).

*(Worked check on $f(x) = (x - 2)^2 + 1$ over $[0, 5]$: after 5 steps and only 7 total function evaluations, Golden Section narrows the bracket to $[1.90983, 2.36068]$, width $0.45085 = 5 \tau^5$.)*

### 3. 1D Newton & Secant Methods

- **1D Newton:** Minimize the local quadratic Taylor model $q(x) = f(x_k) + f'(x_k)(x - x_k) + \frac{1}{2}f''(x_k)(x - x_k)^2$ by setting $q'(x) = 0$:
  $$x_{k+1} = x_k - \frac{f'(x_k)}{f''(x_k)}.$$
  Quadratic convergence ($p = 2$) near a root of $f'$ with $f''(x^\star) > 0$; fails or climbs toward a maximum if $f''(x_k) \le 0$.
- **1D Secant (quasi-Newton):** Replace $f''(x_k)$ with the finite difference $\frac{f'(x_k) - f'(x_{k-1})}{x_k - x_{k-1}}$:
  $$x_{k+1} = x_k - f'(x_k)\,\frac{x_k - x_{k-1}}{f'(x_k) - f'(x_{k-1})}.$$
  Eliminates second derivatives and achieves superlinear order $p = \varphi \approx 1.618$.

### 4. Multivariate Steepest Descent & Fixed-Step Stability

Choose $\mathbf{d}_k = -\nabla f(\mathbf{x}_k)$ (the unit-norm steepest-descent direction by Proposition 5.1.2).

- **Exact line search orthogonality:** Minimizing $\phi(\alpha) = f(\mathbf{x}_k + \alpha \mathbf{d}_k)$ sets
  $$\phi'(\alpha_k) = \nabla f(\mathbf{x}_{k+1})^\top \mathbf{d}_k = 0 \implies \mathbf{d}_{k+1}^\top \mathbf{d}_k = 0.$$
  Consecutive search directions are **orthogonal**, producing characteristic zig-zagging in narrow valleys.
- **Quadratic exact step size:** For $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x} - \mathbf{b}^\top \mathbf{x}$ with $\mathbf{A} \succ 0$ and $\mathbf{g}_k = \mathbf{A}\mathbf{x}_k - \mathbf{b}$:
  $$\alpha_k = -\frac{\mathbf{g}_k^\top \mathbf{d}_k}{\mathbf{d}_k^\top \mathbf{A}\mathbf{d}_k} = \frac{\|\mathbf{g}_k\|_2^2}{\mathbf{g}_k^\top \mathbf{A}\mathbf{g}_k}.$$
  (For general $C^2$ functions, replace $\mathbf{A}$ with $\mathbf{H}(\mathbf{x}_k)$ for a Taylor step-size approximation.)
- **Kantorovich convergence bound:** Let $\kappa = \lambda_{\max}(\mathbf{A})/\lambda_{\min}(\mathbf{A})$ and define the $\mathbf{A}$-energy error $\|\mathbf{e}_k\|_{\mathbf{A}}^2 = (\mathbf{x}_k - \mathbf{x}^\star)^\top \mathbf{A}(\mathbf{x}_k - \mathbf{x}^\star) = 2[f(\mathbf{x}_k) - f(\mathbf{x}^\star)]$. Exact-line-search steepest descent satisfies:
  $$\|\mathbf{e}_{k+1}\|_{\mathbf{A}}^2 \le \left(\frac{\kappa - 1}{\kappa + 1}\right)^2 \|\mathbf{e}_k\|_{\mathbf{A}}^2, \qquad \|\mathbf{e}_{k+1}\|_{\mathbf{A}} \le \frac{\kappa - 1}{\kappa + 1}\|\mathbf{e}_k\|_{\mathbf{A}}.$$
  As $\kappa \to \infty$ (ill-conditioned ravines), $\frac{\kappa-1}{\kappa+1} \to 1$ and convergence crawls.
- **Fixed step-size stability (1D parabola):** For $J(\theta) = (\theta - 3)^2$, $J'(\theta) = 2(\theta - 3)$, so $\theta_{t+1} = \theta_t - 2\eta(\theta_t - 3)$. Writing the error $e_t = \theta_t - 3$:
  $$e_{t+1} = (1 - 2\eta)e_t \implies e_t = (1 - 2\eta)^t e_0.$$
  Convergence holds iff $|1 - 2\eta| < 1 \iff 0 < \eta < 1$. In general, for an $L$-smooth convex quadratic with Hessian eigenvalues in $[\lambda_{\min}, \lambda_{\max}]$, fixed-step GD converges iff $0 < \eta < 2/\lambda_{\max}$, with optimal rate $\frac{\kappa-1}{\kappa+1}$ at $\eta^\star = \frac{2}{\lambda_{\max} + \lambda_{\min}}$.

### 5. Heavy-Ball Momentum

Accumulate an exponentially decaying velocity of past gradients ($\mathbf{m}_0 = \mathbf{0}$, $\beta \in [0, 1)$):
$$\mathbf{m}_t = \beta \mathbf{m}_{t-1} + \nabla f(\mathbf{x}_{t-1}), \qquad \mathbf{x}_t = \mathbf{x}_{t-1} - \eta_t \mathbf{m}_t.$$
*(Note: `optimisation.ipynb` Cell 38 writes $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \eta \nabla f(\mathbf{x}_{t-1})$, $\mathbf{x}_t = \mathbf{x}_{t-1} - \mathbf{v}_t$, which is identical for constant $\eta$.)*
Consistent gradient components reinforce by a steady-state factor of $(1 - \beta)^{-1}$, while oscillating across-valley components cancel. On $J(\theta) = (\theta - 3)^2$, the error obeys the 2nd-order recurrence
$$e_t = (1 + \beta - 2\eta)e_{t-1} - \beta e_{t-2},$$
with characteristic equation $r^2 - (1 + \beta - 2\eta)r + \beta = 0$. By Schur–Cohn criteria, both roots lie inside the unit circle iff $0 < \eta < 1 + \beta$ (extending stability from $1.0$ to $1.9$ when $\beta = 0.9$!). For $\beta = 0.9$ and $\eta \in \{0.1, 0.5, 0.9, 1.0\}$, the roots are complex conjugates with modulus $|r| = \sqrt{\beta} \approx 0.9487$.

### 6. Multivariate Newton–Raphson Method

Expand $f$ to 2nd order around $\mathbf{x}_k$ with $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, $\mathbf{H}_k = \nabla^2 f(\mathbf{x}_k)$:
$$q_k(\mathbf{x}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2}(\mathbf{x} - \mathbf{x}_k)^\top \mathbf{H}_k(\mathbf{x} - \mathbf{x}_k).$$
Setting $\nabla q_k(\mathbf{x}) = \mathbf{g}_k + \mathbf{H}_k(\mathbf{x} - \mathbf{x}_k) = \mathbf{0}$ yields the **Newton linear system** $\mathbf{H}_k \mathbf{d}_k = -\mathbf{g}_k$ and update
$$\mathbf{x}_{k+1} = \mathbf{x}_k + \eta_k \mathbf{d}_k = \mathbf{x}_k - \eta_k \mathbf{H}_k^{-1}\mathbf{g}_k.$$
*(Always solve $\mathbf{H}_k \mathbf{d}_k = -\mathbf{g}_k$ numerically via Cholesky/LU/`solve`/`lstsq`; never explicitly form $\mathbf{H}_k^{-1}$.)*

- **Key properties:** Affine-invariant (handles arbitrary scaling $\kappa$ without zig-zagging); converges in **1 step** on any SPD quadratic ($\eta_k = 1$); local **quadratic convergence** ($p = 2$) when $\mathbf{H}(\mathbf{x}^\star) \succ 0$ and $f$ is Lipschitz-Hessian.
- **Damped / modified Newton safeguards:** When $\mathbf{H}_k$ is indefinite, $\mathbf{d}_k = -\mathbf{H}_k^{-1}\mathbf{g}_k$ need **not** be a descent direction — Newton treats maxima, minima, and saddles identically because it solves $\nabla f(\mathbf{x}) = \mathbf{0}$! Practical fixes include backtracking line search ($\eta_k \le 1$) and **Levenberg–Marquardt damping** $(\mathbf{H}_k + \gamma_k \mathbf{I})\mathbf{d}_k = -\mathbf{g}_k$ with $\gamma_k > 0$ chosen so $\mathbf{H}_k + \gamma_k\mathbf{I} \succ 0$.
- **Cost:** Forming and factoring $\mathbf{H}_k \in \mathbb{R}^{d\times d}$ takes $O(d^2)$ storage and $O(d^3)$ arithmetic per step — prohibitive for large $d$.

### 7. Barzilai–Borwein (BB) Method

BB mimics the 1D secant step by fitting a scalar multiple of the identity $\mathbf{H}_k \approx \alpha_k^{-1}\mathbf{I}$ to the secant pair $\mathbf{s}_{k-1} = \mathbf{x}_k - \mathbf{x}_{k-1}$ and $\mathbf{y}_{k-1} = \mathbf{g}_k - \mathbf{g}_{k-1}$:
$$\text{BB1: } \alpha_k^{\mathrm{BB1}} = \frac{\mathbf{s}_{k-1}^\top \mathbf{s}_{k-1}}{\mathbf{s}_{k-1}^\top \mathbf{y}_{k-1}}, \qquad \text{BB2: } \alpha_k^{\mathrm{BB2}} = \frac{\mathbf{s}_{k-1}^\top \mathbf{y}_{k-1}}{\|\mathbf{y}_{k-1}\|_2^2}, \qquad \mathbf{x}_{k+1} = \mathbf{x}_k - \alpha_k \mathbf{g}_k.$$
BB1 minimizes $\|\alpha^{-1}\mathbf{s}_{k-1} - \mathbf{y}_{k-1}\|_2^2$ (long step); BB2 minimizes $\|\mathbf{s}_{k-1} - \alpha\mathbf{y}_{k-1}\|_2^2$ (short step, matching `3M1` L196). BB requires $O(d)$ memory and often beats steepest descent dramatically despite being **non-monotonic** (it may temporarily increase $f$).

### 8. Conjugate Gradient (CG) Method

Minimize $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{A}\mathbf{x} - \mathbf{b}^\top \mathbf{x}$ ($\mathbf{A} \succ 0$, $\mathbf{x}\in\mathbb{R}^d$). Non-zero directions $\{\mathbf{d}_0, \ldots, \mathbf{d}_{d-1}\}$ are **$\mathbf{A}$-conjugate** if $\mathbf{d}_i^\top \mathbf{A}\mathbf{d}_j = 0$ for $i \neq j$. Collecting them into $\mathbf{S} = [\mathbf{d}_0 \;\cdots\; \mathbf{d}_{d-1}]$ and changing coordinates $\mathbf{x} = \mathbf{S}\mathbf{y}$ diagonalizes the objective:
$$f(\mathbf{S}\mathbf{y}) = \tfrac{1}{2}\mathbf{y}^\top (\mathbf{S}^\top \mathbf{A}\mathbf{S})\mathbf{y} - (\mathbf{S}^\top \mathbf{b})^\top \mathbf{y} = \sum_{j=0}^{d-1} \left[\tfrac{1}{2}(\mathbf{d}_j^\top \mathbf{A}\mathbf{d}_j)y_j^2 - (\mathbf{d}_j^\top \mathbf{b})y_j\right].$$
Because the problem decouples into $d$ independent 1D quadratics, exact line search along $\mathbf{d}_0, \ldots, \mathbf{d}_{d-1}$ finds the exact global minimum in **at most $d$ steps** (in exact arithmetic).

**Conjugate-direction recurrence:** Start with $\mathbf{d}_0 = -\mathbf{g}_0$ ($\mathbf{g}_k = \mathbf{A}\mathbf{x}_k - \mathbf{b}$). At step $k$:
1. Exact step size: $\alpha_k = -\frac{\mathbf{g}_k^\top \mathbf{d}_k}{\mathbf{d}_k^\top \mathbf{A}\mathbf{d}_k} = \frac{\|\mathbf{g}_k\|_2^2}{\mathbf{d}_k^\top \mathbf{A}\mathbf{d}_k}$.
2. Update: $\mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{d}_k$, $\mathbf{g}_{k+1} = \mathbf{g}_k + \alpha_k \mathbf{A}\mathbf{d}_k$.
3. Enforce $\mathbf{d}_k^\top \mathbf{A}\mathbf{d}_{k+1} = 0$ on $\mathbf{d}_{k+1} = -\mathbf{g}_{k+1} + \beta_{k+1}\mathbf{d}_k$:
   $$\beta_{k+1} = \frac{\mathbf{d}_k^\top \mathbf{A}\mathbf{g}_{k+1}}{\mathbf{d}_k^\top \mathbf{A}\mathbf{d}_k} \stackrel{\text{exact quad}}{=} \frac{\|\mathbf{g}_{k+1}\|_2^2}{\|\mathbf{g}_k\|_2^2} \quad (\text{Fletcher–Reeves}).$$
   *(For non-quadratic $f$, exact line search is used for $\alpha_k$ and Fletcher–Reeves $\beta_{k+1} = \|\mathbf{g}_{k+1}\|_2^2 / \|\mathbf{g}_k\|_2^2$, or Polak–Ribière, with periodic restarts to counter finite-precision loss of conjugacy.)*

### 9. Gauss–Newton Method (Nonlinear Least Squares)

To minimize $f(\mathbf{x}) = \|\mathbf{r}(\mathbf{x})\|_2^2 = \sum_{j=1}^m r_j(\mathbf{x})^2$ with Jacobian $\mathbf{J}(\mathbf{x}) = \mathbf{J}_{\mathbf{r}}(\mathbf{x}) \in \mathbb{R}^{m\times d}$:
- Exact gradient: $\nabla f(\mathbf{x}) = 2\,\mathbf{J}(\mathbf{x})^\top \mathbf{r}(\mathbf{x})$.
- Exact Hessian: $\mathbf{H}(\mathbf{x}) = 2\,\mathbf{J}(\mathbf{x})^\top \mathbf{J}(\mathbf{x}) + 2\sum_{j=1}^m r_j(\mathbf{x})\nabla^2 r_j(\mathbf{x})$.
- **Gauss–Newton approximation** (valid when residuals $r_j$ are small or $r_j$ is nearly linear): drop the second-derivative residual term so $\tilde{\mathbf{H}}(\mathbf{x}) = 2\,\mathbf{J}(\mathbf{x})^\top \mathbf{J}(\mathbf{x}) \succeq 0$ (guaranteed PSD, no Hessian computation needed!). Assuming full column rank of $\mathbf{J}(\mathbf{x}_k)$:
  $$\mathbf{d}_k = -\tilde{\mathbf{H}}(\mathbf{x}_k)^{-1}\nabla f(\mathbf{x}_k) = -\bigl(\mathbf{J}_k^\top \mathbf{J}_k\bigr)^{-1}\mathbf{J}_k^\top \mathbf{r}_k = -\mathbf{J}_k^+ \mathbf{r}_k.$$
  Equivalent to solving the linearized least-squares subproblem $\min_{\mathbf{d}} \|\mathbf{r}_k + \mathbf{J}_k \mathbf{d}\|_2^2$ (best computed via QR/SVD, not normal equations). Converges nearly quadratically for zero- or small-residual problems.

### Worked Example 5.2 — Quantitative Comparison of Multivariate Methods
1. **Anisotropic quadratic** $f(x, y) = \frac{1}{2}(10x^2 + y^2)$ ($\mathbf{A} = \mathrm{diag}(10, 1)$, $\kappa = 10$), start $\mathbf{x}_0 = (1, 10)^\top$, target $\|\nabla f\|_2 < 10^{-10}$:
   - Exact-line-search **Steepest Descent**: constant step $\alpha_k = \frac{100 + 100}{1000 + 100} = \frac{2}{11} \approx 0.181818$, exact orthogonality $|\mathbf{g}_k^\top \mathbf{g}_{k+1}| < 3\times 10^{-14}$, energy shrinks by $\left(\frac{10-1}{10+1}\right)^2 = \frac{81}{121} \approx 0.669421$ per step; takes **128 iterations**.
   - **Conjugate Gradient**: step 1 moves to $(-0.818182, 8.181818)^\top$ with $\beta_1 = 0.669421$; step 2 hits **$(-3.33\times 10^{-16}, -1.78\times 10^{-15})^\top$** ($\|\mathbf{g}_2\|_2 = 3.77\times 10^{-15}$) in **exactly $d = 2$ iterations**.
   - **BB2** converges in **12 iterations** (BB1 takes 109 on this symmetric start).
2. **Gauss–Newton nonlinear fit** of $r_j(\boldsymbol{\theta}) = \theta_1 e^{\theta_2 t_j} - y_j$ to $\{(0, 2.0), (1, 1.2), (2, 0.75)\}$ from $\boldsymbol{\theta}_0 = (1.5, -0.3)^\top$:

| $k$ | $\theta_1$ | $\theta_2$ | $\|\mathbf{r}_k\|_2^2$ | Step $\mathbf{d}_k$ |
|---:|---:|---:|---:|---|
| 0 | $1.500000$ | $-0.300000$ | $2.632414\times 10^{-1}$ | $(+0.489066, -0.219593)^\top$ |
| 1 | $1.989066$ | $-0.519593$ | $2.559165\times 10^{-3}$ | $(+0.006748, +0.022856)^\top$ |
| 2 | $1.995814$ | $-0.496737$ | $3.475833\times 10^{-4}$ | $(-0.000078, -0.000345)^\top$ |
| 3 | $1.995737$ | $-0.497083$ | $3.470665\times 10^{-4}$ | $(+0.000002, -0.000002)^\top$ |
| 4 | $1.995739$ | $-0.497085$ | $3.470665\times 10^{-4}$ | $(\approx 0, \approx 0)^\top$ |

---

## `05.3` Stochastic & Adaptive Optimization: SGD Convergence, Adagrad, RMSProp & Adam (Bias Correction)

### 1. Population Risk, Empirical Risk & Mini-Batch Gradients

In stochastic optimization, we minimize the **population risk** $L(\boldsymbol{\theta}) = \mathbb{E}_Z[\ell(\boldsymbol{\theta}, Z)]$. Given $N$ i.i.d. samples $\{z_n\}_{n=1}^N$, we approximate it by the **empirical risk**
$$\widehat{L}_N(\boldsymbol{\theta}) = \frac{1}{N}\sum_{n=1}^N \ell(\boldsymbol{\theta}, z_n).$$
Evaluating $\nabla \widehat{L}_N(\boldsymbol{\theta})$ costs $O(N)$ gradient evaluations per step. **Mini-batch SGD** samples a uniformly random subset $\mathcal{B}_t \subset \{1, \ldots, N\}$ of size $B \le N$ and computes
$$\mathbf{g}_t = \frac{1}{B}\sum_{n\in\mathcal{B}_t} \nabla_{\boldsymbol{\theta}} \ell(\boldsymbol{\theta}_{t-1}, z_n), \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \mathbf{g}_t.$$
For any fixed $\boldsymbol{\theta}$, $\mathbb{E}_{\mathcal{B}}[\mathbf{g}(\boldsymbol{\theta})] = \nabla \widehat{L}_N(\boldsymbol{\theta})$ (**unbiased** estimator). Writing $\boldsymbol{\varepsilon}_t = \mathbf{g}_t - \nabla \widehat{L}_N(\boldsymbol{\theta}_{t-1})$ with $\mathbb{E}[\boldsymbol{\varepsilon}_t \mid \boldsymbol{\theta}_{t-1}] = \mathbf{0}$, let $\sigma_g^2 = \frac{1}{N}\sum_{n=1}^N \|\nabla \ell(\boldsymbol{\theta}, z_n) - \nabla \widehat{L}_N(\boldsymbol{\theta})\|_2^2$. Under sampling **without replacement** from a finite dataset of size $N$:
$$\mathrm{Var}[\mathbf{g}(\boldsymbol{\theta})] = \frac{\sigma_g^2}{B}\cdot\frac{N - B}{N - 1} \qquad (\text{for } N > 1),$$
which drops to $0$ when $B = N$ (full-batch GD). Under i.i.d. sampling from the population, the finite-population correction vanishes and $\mathrm{Var}[\mathbf{g}(\boldsymbol{\theta})] = \sigma_g^2 / B$.

### 2. Consistency Proof for 1D Linear Regression Through the Origin

Let $Y = \theta^\star X + \varepsilon$, with $X \sim \mathcal{N}(0, 1)$ independent of $\varepsilon \sim \mathcal{N}(0, \sigma^2)$, and squared loss $\ell(\theta, (X, Y)) = (Y - \theta X)^2$.
1. **Population loss:** $L(\theta) = \mathbb{E}[((\theta^\star - \theta)X + \varepsilon)^2] = (\theta - \theta^\star)^2\mathbb{E}[X^2] + 2(\theta^\star - \theta)\mathbb{E}[X]\mathbb{E}[\varepsilon] + \mathbb{E}[\varepsilon^2] = (\theta - \theta^\star)^2 + \sigma^2$, uniquely minimized at $\theta^\star$ with value $\sigma^2$.
2. **Empirical loss — completing the square:** Define $A_N = \frac{1}{N}\sum_{n=1}^N x_n^2$, $B_N = \frac{1}{N}\sum_{n=1}^N x_n \varepsilon_n$, and $C_N = \frac{1}{N}\sum_{n=1}^N \varepsilon_n^2$. Assuming $A_N > 0$, substituting $y_n = \theta^\star x_n + \varepsilon_n$ yields
   $$\widehat{L}_N(\theta) = \frac{1}{N}\sum_{n=1}^N \bigl[(\theta^\star - \theta)x_n + \varepsilon_n\bigr]^2 = A_N(\theta - \theta^\star)^2 - 2B_N(\theta - \theta^\star) + C_N = A_N\bigl(\theta - \hat{\theta}_N\bigr)^2 + C_N - \frac{B_N^2}{A_N},$$
   where $\hat{\theta}_N = \frac{\sum_n x_n y_n}{\sum_n x_n^2} = \theta^\star + \frac{B_N}{A_N}$.
3. **Convergence via WLLN:** By the Weak Law of Large Numbers, $A_N \xrightarrow{p} \mathbb{E}[X^2] = 1$, $B_N \xrightarrow{p} \mathbb{E}[X\varepsilon] = 0$, and $C_N \xrightarrow{p} \mathbb{E}[\varepsilon^2] = \sigma^2$. By the Continuous Mapping Theorem, $\hat{\theta}_N \xrightarrow{p} \theta^\star$, $\widehat{L}_N(\hat{\theta}_N) \xrightarrow{p} \sigma^2$, and $\widehat{L}_N(\theta) \xrightarrow{p} L(\theta)$ uniformly on every bounded interval of $\theta$.

### 3. Robbins–Monro Conditions & Smooth SGD Descent Analysis

Compare deterministic GD ($\mathbf{x}_{t+1} = \mathbf{x}_t - \eta_t \nabla f(\mathbf{x}_t)$) with SGD ($\hat{\mathbf{x}}_{t+1} = \hat{\mathbf{x}}_t - \eta_t [\nabla f(\hat{\mathbf{x}}_t) + \boldsymbol{\varepsilon}_t]$), where $\mathbb{E}[\boldsymbol{\varepsilon}_t \mid \mathcal{F}_{t-1}] = \mathbf{0}$ and $\mathbb{E}[\|\boldsymbol{\varepsilon}_t\|_2^2 \mid \mathcal{F}_{t-1}] \le \sigma^2$.

- **Robbins–Monro step-size conditions** (`comp0086` p. 281):
  $$\sum_{t=1}^\infty \eta_t = \infty, \qquad \sum_{t=1}^\infty \eta_t^2 < \infty.$$
  *(Canonical schedule: $\eta_t = c / (t + t_0)^\gamma$ with $\gamma \in (0.5, 1]$.)*
  - First condition ensures iterates can travel arbitrarily far from $\hat{\mathbf{x}}_0$ regardless of initialization.
  - Second condition ensures accumulated gradient noise variance $\sum_{t=1}^\infty \eta_t^2 \sigma^2 < \infty$ remains bounded (for independent zero-mean noise terms $\eta_t \boldsymbol{\varepsilon}_t$, $\mathrm{Var}[\sum \eta_t \boldsymbol{\varepsilon}_t] = \sigma^2 \sum \eta_t^2$).
- **One-step $L$-smooth descent bound:** If $f$ has an $L$-Lipschitz gradient ($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\|_2 \le L\|\mathbf{x} - \mathbf{y}\|_2$), then $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \frac{L}{2}\|\mathbf{y}-\mathbf{x}\|_2^2$. Plugging in $\mathbf{y} = \hat{\mathbf{x}}_t - \eta_t \mathbf{g}_t$ and taking conditional expectation (using $\mathbb{E}[\|\mathbf{g}_t\|_2^2] = \|\nabla f(\hat{\mathbf{x}}_t)\|_2^2 + \mathbb{E}[\|\boldsymbol{\varepsilon}_t\|_2^2]$):
  $$\mathbb{E}[f(\hat{\mathbf{x}}_{t+1}) \mid \hat{\mathbf{x}}_t] \le f(\hat{\mathbf{x}}_t) - \eta_t\left(1 - \frac{L\eta_t}{2}\right)\|\nabla f(\hat{\mathbf{x}}_t)\|_2^2 + \frac{L\eta_t^2}{2}\sigma^2.$$
  For constant $\eta \in (0, 2/L)$, SGD descends until hitting a **noise ball** of radius $\propto \eta \sigma^2$; under Robbins–Monro decay, telescoping sums prove $\min_{t \le T} \mathbb{E}[\|\nabla f(\hat{\mathbf{x}}_t)\|_2^2] \to 0$.

### 4. Unified Preconditioned Framework: Adagrad, RMSProp & Adam

Adaptive methods replace the scalar step size with a diagonal preconditioner $\mathbf{M}_t$ that rescales each coordinate $d \in \{1, \ldots, D\}$ independently:
$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \mathbf{M}_t^{-1}\mathbf{g}_t.$$
All operations below (squares, square roots, divisions) are elementwise, $\epsilon > 0$ prevents division by zero, and $\mathbf{1}$ is the all-ones vector.

1. **Adagrad (Duchi et al., 2011):** Accumulates *all* past squared gradients equally ($\mathbf{v}_0 = \mathbf{0}$):
   $$\mathbf{v}_t = \mathbf{v}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t = \sum_{i=1}^t \mathbf{g}_i^2, \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \frac{\mathbf{g}_t}{\sqrt{\mathbf{v}_t + \epsilon\mathbf{1}}}.$$
   *Benefit:* Large steps on sparse/rare features; damped steps on steep coordinates. *Drawback:* $\mathbf{v}_t$ grows monotonically, so the effective step size shrinks prematurely to zero on dense/long runs.

2. **RMSProp (Hinton, 2012):** Replaces the sum with an exponential moving average (forgetting factor $\beta \in [0, 1)$, typically $0.9$):
   $$\mathbf{v}_t = \beta \mathbf{v}_{t-1} + (1 - \beta)\,\mathbf{g}_t^2, \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \frac{\mathbf{g}_t}{\sqrt{\mathbf{v}_t + \epsilon\mathbf{1}}}.$$
   Tracks *recent* gradient curvature and prevents premature stalling. *(Note: PyTorch places $\epsilon$ outside the square root as $\sqrt{\mathbf{v}_t} + \epsilon\mathbf{1}$.)*

3. **Adam — Adaptive Moment Estimation (Kingma & Ba, 2015):** Combines exponential moving averages of both the first moment (momentum) and second raw moment, initialized at $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ with default decay rates $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$:
   $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2.$$
   **Derivation of bias correction:** Unrolling the recurrence from $\mathbf{v}_0 = \mathbf{0}$ gives
   $$\mathbf{v}_t = (1 - \beta_2)\sum_{i=1}^t \beta_2^{t-i} \mathbf{g}_i^2.$$
   If the gradients are stationary with $\mathbb{E}[\mathbf{g}_i^2] = \mathbb{E}[\mathbf{g}^2]$, taking expectations yields a finite geometric series:
   $$\mathbb{E}[\mathbf{v}_t] = \mathbb{E}[\mathbf{g}^2]\,(1 - \beta_2)\sum_{i=1}^t \beta_2^{t-i} = \mathbb{E}[\mathbf{g}^2]\,(1 - \beta_2^t).$$
   Because $\beta_2 = 0.999$ gives $1 - \beta_2^1 = 0.001$, the raw estimate $\mathbf{v}_1$ is biased downward by a factor of $1000\times$! Dividing by $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$ removes this initialization bias:
   $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \qquad \boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon\mathbf{1}}.$$
   As $t \to \infty$, $\beta_1^t, \beta_2^t \to 0$ and the correction factors decay smoothly to $1$. *(Fixes `E-P0-11` where `optimisation.ipynb` Cell 45 omitted these corrections.)*

### Worked Example 5.3 — Adaptive Optimizers & Adam Bias Correction on $f(x, y) = 0.1x^2 + y^2$
Starting at $\mathbf{x}_0 = (5, 5)^\top$ with $\eta = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ (Adagrad $\epsilon = 10^{-10}$, RMSProp $\beta = 0.9$):

| Optimizer (60 steps) | Final $(x_{60}, y_{60})$ | Final $f(x_{60}, y_{60})$ | Behavior |
|---|---|---|---|
| **SGD** | $(1.48777, 7.66\times 10^{-6})$ | $0.221345$ | $y$ converges rapidly; flat $x$ direction lags |
| **Adagrad** | $(3.67128, 3.67128)$ | $14.826138$ | Premature slowdown from monotonic $\mathbf{v}_t$ |
| **RMSProp** | $(0.15974, 0.15974)$ | $0.028069$ | Equalizes curvature; fastest after 60 steps |
| **Adam (bias-corrected)** | $(0.48453, 0.48453)$ | $0.258246$ | Step 1: $\Delta x_1 = \Delta y_1 = -0.1 = -\eta$ |
| **Adam (NO bias correction)** | $(-0.18019, -0.18019)$ | $0.035716$ | Step 1: $\Delta x_1 = \Delta y_1 = -0.31623 = -3.162\eta$! |

**Why omitting bias correction causes a $3.162\times$ overshoot at $t = 1$:** With $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$, at $t = 1$ we have $\mathbf{m}_1 = (1-\beta_1)\mathbf{g}_1 = 0.1\mathbf{g}_1$ and $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2 = 0.001\mathbf{g}_1^2$. Without correction, the step magnitude is
$$\eta \frac{0.1}{\sqrt{0.001}} = \eta \sqrt{10} \approx 3.1623\,\eta,$$
violating Adam's advertised trust-region bound $|\Delta\theta_{t,d}| \lesssim \eta$! With bias correction, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$, $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, and the step is cleanly $-\eta\,\mathrm{sign}(\mathbf{g}_1)$.

---

## `05.4` Constrained Optimization: LP/Simplex, Lagrange Multipliers, KKT Conditions, Dual Lower Bound & Barrier Methods

### 1. Linear Programming (LP) & the Simplex Algorithm

A **standard-form LP** minimizes a linear objective over a convex polytope:
$$\min_{\mathbf{x}\in\mathbb{R}^n} \mathbf{c}^\top \mathbf{x} \quad \text{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b}, \quad \mathbf{x} \ge \mathbf{0},$$
where $\mathbf{A} \in \mathbb{R}^{m\times n}$ has full row rank $m < n$ and $\mathbf{b} \ge \mathbf{0}$. Inequalities are converted to equalities via non-negative **slack** variables ($\mathbf{a}_j^\top \mathbf{x} \le b_j \implies \mathbf{a}_j^\top \mathbf{x} + s_j = b_j, s_j \ge 0$) or **surplus** variables ($\mathbf{a}_j^\top \mathbf{x} \ge b_j \implies \mathbf{a}_j^\top \mathbf{x} - s_j = b_j, s_j \ge 0$).

- **Geometry & Basic Feasible Solutions (BFS):** Choosing $m$ linearly independent columns of $\mathbf{A}$ (the **basis** $\mathcal{B}$) and setting the remaining $n - m$ **non-basic** variables $\mathbf{x}_{\mathcal{N}} = \mathbf{0}$ yields a unique basic solution $\mathbf{x}_{\mathcal{B}} = \mathbf{A}_{\mathcal{B}}^{-1}\mathbf{b}$. It is a **BFS** (vertex/extreme point of the polytope) if $\mathbf{x}_{\mathcal{B}} \ge \mathbf{0}$. *(Fundamental Theorem of LP: if an LP has an optimal solution, at least one vertex is optimal.)*
- **Reduced costs:** Partitioning $\mathbf{c} = (\mathbf{c}_{\mathcal{B}}, \mathbf{c}_{\mathcal{N}})$ and eliminating $\mathbf{x}_{\mathcal{B}} = \mathbf{A}_{\mathcal{B}}^{-1}\mathbf{b} - \mathbf{A}_{\mathcal{B}}^{-1}\mathbf{A}_{\mathcal{N}}\mathbf{x}_{\mathcal{N}}$ gives
  $$\mathbf{c}^\top \mathbf{x} = \mathbf{c}_{\mathcal{B}}^\top \mathbf{A}_{\mathcal{B}}^{-1}\mathbf{b} + \underbrace{\bigl(\mathbf{c}_{\mathcal{N}}^\top - \mathbf{c}_{\mathcal{B}}^\top \mathbf{A}_{\mathcal{B}}^{-1}\mathbf{A}_{\mathcal{N}}\bigr)}_{\bar{\mathbf{c}}_{\mathcal{N}}^\top\text{ (reduced costs)}}\mathbf{x}_{\mathcal{N}}.$$
- **Phase I (finding an initial BFS):** If no obvious BFS exists (e.g., $\ge$ or $=$ constraints with $b_i > 0$), introduce non-negative **artificial** variables $a_i \ge 0$ to each such row and minimize $\sum_i a_i$. The original LP is feasible iff the Phase I optimum is $0$.
- **Phase II (vertex-to-vertex descent):**
  1. If all reduced costs $\bar{c}_j \ge 0$, the current BFS is **optimal**.
  2. Pick an **entering** non-basic variable $q \in \mathcal{N}$ with $\bar{c}_q < 0$.
  3. Compute pivot column $\mathbf{u} = \mathbf{A}_{\mathcal{B}}^{-1}\mathbf{a}_q$. If $\mathbf{u} \le \mathbf{0}$, the LP is **unbounded below**.
  4. **Minimum-ratio test:** Choose leaving row $p = \arg\min_{i : u_i > 0} (x_{\mathcal{B}, i} / u_i)$ to preserve $\mathbf{x}_{\mathcal{B}} \ge \mathbf{0}$. Pivot $\mathbf{A}_{\mathcal{B}}, \mathbf{b}, \bar{\mathbf{c}}$ and repeat.

#### Worked Example 5.4a — Two-Phase/Tableau Simplex
Minimize $f(x_1, x_2) = -3x_1 - 2x_2$ subject to $x_1 + x_2 \le 4$, $x_1 \le 2$, $x_2 \le 3$, $x_1, x_2 \ge 0$. Add slacks $s_1, s_2, s_3 \ge 0$:
- **Initial tableau (basis $\{s_1, s_2, s_3\}$):** $\mathbf{x} = (0, 0, 4, 2, 3)^\top$, $f = 0$, $\bar{\mathbf{c}} = (-3, -2, 0, 0, 0)$.
- **Pivot 1:** $x_1$ enters ($\bar{c}_1 = -3$). Ratios: $s_1: 4/1 = 4$; $s_2: 2/1 = 2$ (min!). $s_2$ leaves $\implies$ basis $\{s_1, x_1, s_3\}$, vertex $(2, 0)$, $f = -6$, $\bar{c}_2 = -2$, $\bar{c}_{s_2} = +3$.
- **Pivot 2:** $x_2$ enters ($\bar{c}_2 = -2$). Row $s_1$ becomes $x_2 + s_1 - s_2 = 2$. Ratios: $s_1: 2/1 = 2$ (min!); $s_3: 3/1 = 3$. $s_1$ leaves $\implies$ basis $\{x_2, x_1, s_3\}$, vertex **$(2, 2)$**, $f = -10$.
- **Optimality check:** Reduced costs are $\bar{c}_{s_1} = 2 \ge 0$, $\bar{c}_{s_2} = 1 \ge 0$, $\bar{c}_{x_1} = \bar{c}_{x_2} = \bar{c}_{s_3} = 0$ $\implies$ **optimal vertex $(2, 2)$, $f^\star = -10$**. (Check all 5 vertices: $(0,0)\!\to\!0$, $(2,0)\!\to\!-6$, $(2,2)\!\to\!-10$, $(1,3)\!\to\!-9$, $(0,3)\!\to\!-6$. Dual solution $\mathbf{y}^\star = (2, 1, 0)$ yields $-(4\cdot 2 + 2\cdot 1 + 3\cdot 0) = -10$, confirming strong duality.)

### 2. Equality Constraints & Lagrange Multipliers

Consider $\min_{\mathbf{x}\in\mathbb{R}^d} f(\mathbf{x})$ subject to $h_i(\mathbf{x}) = 0$ for $i = 1, \ldots, m$. Suppose $\mathbf{x}^\star$ is a local minimizer and the constraint gradients $\nabla h_1(\mathbf{x}^\star), \ldots, \nabla h_m(\mathbf{x}^\star)$ are linearly independent (**LICQ**).
- **Geometric proof:** For any tangent vector $\mathbf{v} \in \mathcal{T}(\mathbf{x}^\star) = \ker(\mathbf{J}_{\mathbf{h}}(\mathbf{x}^\star))$, moving along a feasible curve $\boldsymbol{\gamma}(s)$ with $\boldsymbol{\gamma}'(0) = \mathbf{v}$ gives $\left.\frac{\mathrm{d}}{\mathrm{d}s} f(\boldsymbol{\gamma}(s))\right|_{s=0} = \nabla f(\mathbf{x}^\star)^\top \mathbf{v} = 0$. Hence $\nabla f(\mathbf{x}^\star) \in \ker(\mathbf{J}_{\mathbf{h}}(\mathbf{x}^\star))^\perp = \mathrm{row}(\mathbf{J}_{\mathbf{h}}(\mathbf{x}^\star)) = \mathrm{span}\{\nabla h_1(\mathbf{x}^\star), \ldots, \nabla h_m(\mathbf{x}^\star)\}$. Therefore there exists a unique multiplier vector $\boldsymbol{\lambda}^\star \in \mathbb{R}^m$ (unrestricted in sign!) such that
  $$\nabla f(\mathbf{x}^\star) + \sum_{i=1}^m \lambda_i^\star \nabla h_i(\mathbf{x}^\star) = \mathbf{0}.$$
- **Lagrangian:** Define $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i h_i(\mathbf{x})$.
  - **First-order necessary:** $\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star) = \mathbf{0}$ and $\nabla_{\boldsymbol{\lambda}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star) = \mathbf{h}(\mathbf{x}^\star) = \mathbf{0}$.
  - **Second-order sufficient:** $\mathbf{v}^\top \nabla_{\mathbf{x}\mathbf{x}}^2 \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star)\mathbf{v} > 0$ for all non-zero tangent vectors $\mathbf{v} \in \mathcal{T}(\mathbf{x}^\star)\setminus\{\mathbf{0}\}$. *(Notice $\nabla_{\mathbf{x}\mathbf{x}}^2 \mathcal{L}$ need NOT be PD on all of $\mathbb{R}^d$, only on the tangent subspace!)*

### 3. Inequality Constraints & Karush–Kuhn–Tucker (KKT) Conditions

Consider the general nonlinear program:
$$\min_{\mathbf{x}\in\mathbb{R}^d} f(\mathbf{x}) \quad \text{s.t.} \quad h_i(\mathbf{x}) = 0 \;\; (i = 1, \ldots, m), \qquad g_j(\mathbf{x}) \le 0 \;\; (j = 1, \ldots, p),$$
with **Lagrangian** $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\mu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i h_i(\mathbf{x}) + \sum_{j=1}^p \mu_j g_j(\mathbf{x})$. An inequality $g_j$ is **active** at $\mathbf{x}^\star$ if $g_j(\mathbf{x}^\star) = 0$ and **inactive** if $g_j(\mathbf{x}^\star) < 0$.

- **Sign intuition for $\mu_j \ge 0$** (`MLMI/4F10/04`, `IIB-Notes/4F10`, `comp0086` p. 270): For a single active constraint $g(\mathbf{x}^\star) = 0$, moving strictly inside the feasible region requires $\nabla g(\mathbf{x}^\star)^\top \mathbf{v} < 0$. For $\mathbf{x}^\star$ to be a local minimum, $f$ cannot decrease along $\mathbf{v}$, so $\nabla f(\mathbf{x}^\star)^\top \mathbf{v} \ge 0$. Hence $\nabla f(\mathbf{x}^\star)$ and $\nabla g(\mathbf{x}^\star)$ must point in **opposite** directions: $\nabla f(\mathbf{x}^\star) = -\mu^\star \nabla g(\mathbf{x}^\star)$ with $\mu^\star \ge 0$.

**Theorem 5.4.1 (KKT Conditions):**
1. **Stationarity:** $\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\mu}^\star) = \nabla f(\mathbf{x}^\star) + \sum_{i=1}^m \lambda_i^\star \nabla h_i(\mathbf{x}^\star) + \sum_{j=1}^p \mu_j^\star \nabla g_j(\mathbf{x}^\star) = \mathbf{0}$.
2. **Primal feasibility:** $h_i(\mathbf{x}^\star) = 0\;\forall i$ and $g_j(\mathbf{x}^\star) \le 0\;\forall j$.
3. **Dual feasibility:** $\mu_j^\star \ge 0\;\forall j$ ($\lambda_i^\star \in \mathbb{R}$ unrestricted).
4. **Complementary slackness:** $\mu_j^\star g_j(\mathbf{x}^\star) = 0\;\forall j$ (either $g_j$ is active or $\mu_j^\star = 0$).

- **Necessity (non-convex):** Under a constraint qualification (e.g., **LICQ**: gradients of all equality and *active* inequality constraints at $\mathbf{x}^\star$ are linearly independent), KKT holds at every local minimum.
- **Sufficiency (convex):** If $f$ and all $g_j$ are **convex**, all $h_i$ are **affine**, and a feasible point satisfies **Slater's condition** ($\exists\,\tilde{\mathbf{x}}$ with $g_j(\tilde{\mathbf{x}}) < 0$ for all non-affine $g_j$ and $h_i(\tilde{\mathbf{x}}) = 0$), then KKT is **both necessary and sufficient** for a global minimum (zero duality gap). *(Conversely, when the feasible region $G = \{\mathbf{x} : g(\mathbf{x})\le 0\}$ is non-convex, multiple KKT points can exist with only one being the global minimum — `comp0086` p. 274.)*
- **First-order sensitivity (shadow prices):** Perturbing constraints to $h_i(\mathbf{x}) = \delta h_i$, $g_j(\mathbf{x}) \le \delta g_j$ (for active $j$) shifts the optimal point by $\delta \mathbf{x}$. By stationarity and the chain rule:
  $$\delta f^\star = \nabla f(\mathbf{x}^\star)^\top \delta \mathbf{x} = -\bigl(\boldsymbol{\lambda}^{\star\top}\mathbf{J}_{\mathbf{h}}(\mathbf{x}^\star) + \boldsymbol{\mu}^{\star\top}\mathbf{J}_{\mathbf{g}}(\mathbf{x}^\star)\bigr)\delta\mathbf{x} = -\boldsymbol{\lambda}^{\star\top}\delta\mathbf{h} - \boldsymbol{\mu}^{\star\top}\delta\mathbf{g}.$$
  Thus relaxing an active inequality ($\delta g_j > 0$) lowers the minimum objective by $\approx \mu_j^\star \delta g_j$.

### 4. Lagrange Dual Function & Weak Duality Lower-Bound Proof

Define the **Lagrange dual function** (`IIB-Notes/4F10-notes` L1071, standardized to $\inf$):
$$q(\boldsymbol{\lambda}, \boldsymbol{\mu}) := \inf_{\mathbf{x}\in\mathcal{X}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\mu}) = \inf_{\mathbf{x}\in\mathcal{X}}\left(f(\mathbf{x}) + \sum_{i=1}^m \lambda_i h_i(\mathbf{x}) + \sum_{j=1}^p \mu_j g_j(\mathbf{x})\right).$$
Because $q$ is the pointwise infimum of a family of affine functions of $(\boldsymbol{\lambda}, \boldsymbol{\mu})$, **$q$ is always concave** — even when the primal problem is non-convex!

**Theorem 5.4.2 (Weak Duality — Dual Lower Bound):** Let $p^\star = \inf_{\mathbf{x}\in C} f(\mathbf{x})$ be the primal optimal value. For every $\boldsymbol{\lambda} \in \mathbb{R}^m$ and every $\boldsymbol{\mu} \ge \mathbf{0}$,
$$q(\boldsymbol{\lambda}, \boldsymbol{\mu}) \le p^\star.$$
*Proof:* Take any primal-feasible $\tilde{\mathbf{x}} \in C$. Then $h_i(\tilde{\mathbf{x}}) = 0$ and $g_j(\tilde{\mathbf{x}}) \le 0$. Since $\mu_j \ge 0$, every term $\mu_j g_j(\tilde{\mathbf{x}}) \le 0$ and $\lambda_i h_i(\tilde{\mathbf{x}}) = 0$, so
$$q(\boldsymbol{\lambda}, \boldsymbol{\mu}) = \inf_{\mathbf{x}\in\mathcal{X}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\mu}) \le \mathcal{L}(\tilde{\mathbf{x}}, \boldsymbol{\lambda}, \boldsymbol{\mu}) = f(\tilde{\mathbf{x}}) + \underbrace{\sum_{i=1}^m \lambda_i h_i(\tilde{\mathbf{x}})}_{=0} + \underbrace{\sum_{j=1}^p \mu_j g_j(\tilde{\mathbf{x}})}_{\le 0} \le f(\tilde{\mathbf{x}}).$$
Taking the infimum over all $\tilde{\mathbf{x}} \in C$ yields $q(\boldsymbol{\lambda}, \boldsymbol{\mu}) \le p^\star$. $\square$

The **Lagrange dual problem** maximizes this best lower bound:
$$d^\star = \max_{\boldsymbol{\lambda}\in\mathbb{R}^m,\;\boldsymbol{\mu}\ge \mathbf{0}} q(\boldsymbol{\lambda}, \boldsymbol{\mu}),$$
which is always a **convex optimization problem** (maximizing a concave function over a convex cone). The non-negative difference $p^\star - d^\star \ge 0$ is the **duality gap**. Under convexity + Slater's condition, **strong duality** holds ($d^\star = p^\star$), and $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\mu}^\star)$ is a **saddle point** of the Lagrangian:
$$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\mu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\mu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\mu}^\star) \qquad \forall \mathbf{x}\in\mathcal{X},\;\forall\boldsymbol{\lambda},\;\forall\boldsymbol{\mu}\ge\mathbf{0}.$$
*(Cross-reference: Chapter 07 §07.1 applies this exact KKT/dual machinery to hard- and soft-margin Support Vector Machines.)*

### 5. Penalty & Interior-Point Barrier Methods

To solve constrained problems with unconstrained engines (such as Newton's method):

1. **Exterior quadratic penalty** (parameter $\rho > 0$ increasing $\rho \to \infty$):
   $$\min_{\mathbf{x}} \; \phi_{\mathrm{pen}}(\mathbf{x}; \rho) = f(\mathbf{x}) + \rho\sum_{i=1}^m h_i(\mathbf{x})^2 + \rho\sum_{j=1}^p \max\bigl(0, g_j(\mathbf{x})\bigr)^2.$$
   Allows slight constraint violation at finite $\rho$; large $\rho$ worsens the Hessian condition number $\kappa$ ($O(\rho)$).

2. **Interior-point barrier methods** (`3M1`, `comp0086` pp. 275–277): Restrict iterates strictly inside the feasible interior $g_j(\mathbf{x}) < 0$ by adding a smooth barrier that diverges to $+\infty$ as $g_j(\mathbf{x}) \to 0^-$ (approximating the non-differentiable indicator $I_{[0,\infty)}(g_j(\mathbf{x}))$):
   - **Inverse barrier:** $q(\mathbf{x}; t) = f(\mathbf{x}) - \frac{1}{t}\sum_{j=1}^p \frac{1}{g_j(\mathbf{x})}$.
   - **Logarithmic barrier:**
     $$\mathbf{x}^\star(t) = \arg\min_{\mathbf{x} : g_j(\mathbf{x}) < 0} \left[ f(\mathbf{x}) - \frac{1}{t}\sum_{j=1}^p \ln\bigl(-g_j(\mathbf{x})\bigr) \right].$$
   The curve $\{\mathbf{x}^\star(t) : t > 0\}$ is the **central path**. Setting the gradient to zero gives
   $$\nabla f\bigl(\mathbf{x}^\star(t)\bigr) + \sum_{j=1}^p \underbrace{\left(-\frac{1}{t\,g_j(\mathbf{x}^\star(t))}\right)}_{=:\,\mu_j^\star(t)\,>\,0} \nabla g_j\bigl(\mathbf{x}^\star(t)\bigr) = \mathbf{0}.$$
   Thus $\boldsymbol{\mu}^\star(t) > \mathbf{0}$ is automatically dual-feasible! For a convex problem, $\mathbf{x}^\star(t)$ minimizes $\mathcal{L}(\mathbf{x}, \boldsymbol{\mu}^\star(t))$, so by weak duality:
   $$q\bigl(\boldsymbol{\mu}^\star(t)\bigr) = f\bigl(\mathbf{x}^\star(t)\bigr) + \sum_{j=1}^p \mu_j^\star(t) g_j\bigl(\mathbf{x}^\star(t)\bigr) = f\bigl(\mathbf{x}^\star(t)\bigr) - \frac{p}{t} \le p^\star \le f\bigl(\mathbf{x}^\star(t)\bigr).$$
   **Exact suboptimality certificate:** Every point on the central path is guaranteed within **$p / t$** of the true constrained optimum $p^\star$:
   $$0 \le f\bigl(\mathbf{x}^\star(t)\bigr) - p^\star \le \frac{p}{t}.$$
   Standard barrier algorithms solve a sequence of Newton subproblems with $t_{k+1} = \gamma t_k$ ($\gamma \in [10, 20]$), warm-starting each step from $\mathbf{x}^\star(t_k)$ until $p / t < \varepsilon$.

### Worked Example 5.4b — KKT, Dual Lower Bound, Sensitivity & Log-Barrier Central Path
1. **Convex QP:** $\min (x_1 - 3)^2 + (x_2 - 2)^2$ s.t. $g(x_1, x_2) = x_1 + x_2 - 2 \le 0$.
   - Unconstrained minimum $(3, 2)$ violates $g \le 0$ ($g = 3 > 0$), so the constraint is active ($x_1 + x_2 = 2$).
   - Stationarity: $2(x_1 - 3) + \mu = 0$, $2(x_2 - 2) + \mu = 0 \implies x_1(\mu) = 3 - \frac{\mu}{2}$, $x_2(\mu) = 2 - \frac{\mu}{2}$.
   - Dual function: $q(\mu) = \mathcal{L}(x(\mu), \mu) = -\frac{1}{2}\mu^2 + 3\mu$ ($\mu \ge 0$), maximized at $\mu^\star = 3$ with $d^\star = 4.5$.
   - Primal solution: $\mathbf{x}^\star = (1.5, 0.5)^\top$, $p^\star = 1.5^2 + 1.5^2 = 4.5 = d^\star$ (strong duality verified!).
   - **Sensitivity check:** Relaxing $g \le 0.1$ gives $\mathbf{x} = (1.55, 0.55)^\top$, $f = 4.205$, so $\Delta f^\star = -0.295 \approx -\mu^\star \delta g = -0.300$.
   - **Log-barrier central path ($p = 1$):** Stationarity yields $t\mu^2 - 3t\mu - 1 = 0 \implies \mu(t) = \frac{3t + \sqrt{9t^2 + 4t}}{2t}$:

| $t$ | $\mathbf{x}^\star(t)$ | $\mu^\star(t)$ | $f(\mathbf{x}^\star(t))$ | $q(\mu^\star(t))$ | Gap $f - q$ | Bound $p/t$ |
|---:|---|---:|---:|---:|---:|---:|
| $1$ | $(1.348612, 0.348612)$ | $3.302776$ | $5.454163$ | $4.454163$ | $1.000000$ | $1.000000$ |
| $5$ | $(1.467376, 0.467376)$ | $3.065248$ | $4.697871$ | $4.497871$ | $0.200000$ | $0.200000$ |
| $10$ | $(1.483515, 0.483515)$ | $3.032971$ | $4.599456$ | $4.499456$ | $0.100000$ | $0.100000$ |
| $100$ | $(1.498335, 0.498335)$ | $3.003330$ | $4.509994$ | $4.499994$ | $0.010000$ | $0.010000$ |
| $1000$ | $(1.499833, 0.499833)$ | $3.000333$ | $4.501000$ | $4.499999$ | $0.001000$ | $0.001000$ |

2. **Non-convex disk-constrained problem (`Maths-for-ML` §1.1):** Minimize $f(x, y) = \sin x \cos y + 0.1(x^2 + y^2)$ subject to $g(x, y) = (x - 1.5)^2 + (y - 1)^2 - 4 \le 0$.
   - The unconstrained global minimum $(-1.306440, 0)$ lies outside the disk ($g = 4.886 > 0$).
   - The constrained global minimum lies on the boundary at $\theta \approx 3.443930\text{ rad}$, $(x^\star, y^\star) \approx (-0.409286, 0.404495)$ with $f^\star \approx -0.332727$.
   - KKT verification: $\nabla f \approx (0.761514, 0.237516)^\top$, $\nabla g \approx (-3.818572, -1.191010)^\top$, $\mu^\star \approx 0.199424 > 0$, $\|\nabla f + \mu^\star \nabla g\|_2 \approx 3.23 \times 10^{-11}$.

---

## Companion Lab (`L04`) — *Optimization Dynamics & Mini-Batch SGD Lab*

> **Source Basis:** `Maths-for-ML/tutorials/optimisation.ipynb` + `Maths-for-ML/Courseworks/2026/coursework2/m4ml_coursework2_questions.tex`.
> **Stack:** Python 3.10+, `numpy`, `matplotlib`, `plotly` (optional 3D surface), `torch` (Milestone 4 comparison). *[RUNTIME UNVERIFIED — offline VM for `numpy`/`matplotlib`/`plotly`/`torch`; all underlying math and trajectories verified in pure Python 3.12 stdlib.]*
> **Fixes Applied (`E-P0-11`):** Unifies the constrained/unconstrained objective to $f(x, y) = \sin x \cos y + 0.1(x^2 + y^2)$ (noting `optimisation.ipynb` Cell 25–26's separate $\sin x \sin y$ Newton demo explicitly); adds **Adam bias correction** $(1 - \beta_1^t), (1 - \beta_2^t)$ omitted in Cell 45; corrects Cell 27's false "if and only if" SOSC statement and removes Cell 33's dead slice `polygon[:, 2:]`.

### Milestone 1 — Stationary-Point Classifier & Quiver Plot
- **Task:**
  1. Write `parametric_quad_grad_hess(x, y, p)` returning `grad` `(2,)` and `hess` `(2, 2)` for $f(x, y) = (p - 1)x^2 + (p + 1)y^2$.
  2. Write `classify_stationary_point(hess, tol=1e-10)` returning one of `"strict_min"`, `"strict_max"`, `"saddle"`, or `"degenerate"` using symmetric eigenvalues (`np.linalg.eigvalsh`).
  3. Generate a contour + quiver plot (`plt.quiver`) for $p \in \{1.5, 0.5, -1.5\}$ over $[-2, 2]^2$.
- **Hints:** Use `np.meshgrid(..., indexing="xy")` for plotting with `contourf`; normalize quiver arrows or scale cautiously so vectors near the origin remain legible.
- **Expected Shapes & Outputs:** `grad.shape == (2,)`, `hess.shape == (2, 2)`; classifications at $(0, 0)$ give `"strict_min"` ($p=1.5$), `"saddle"` ($p=0.5$), `"strict_max"` ($p=-1.5$), and `"degenerate"` ($p=\pm 1$).

### Milestone 2 — GD ($\eta = 0.1$) vs Full Newton ($\eta = 1$) on 20 Ellipse Starts (`CW2` Ex. 1)
- **Task:**
  1. Implement `cw1_value(xy)`, `cw1_grad(xy)`, `cw1_hess(xy)` for $f(x, y) = \frac{x^3}{3} + xy^2 - x$.
  2. Generate 20 starting points on the zero-level ellipse $(\sqrt{3}\cos\theta_i, \sin\theta_i)$ with $\theta_i = \frac{2\pi i}{20}$ ($i = 0, \ldots, 19$).
  3. Implement `run_gd_cw1` ($\eta = 0.1$) and `run_newton_cw1` ($\eta = 1.0$, solving $\mathbf{H}\mathbf{s} = -\mathbf{g}$ with singularity guard `abs(det(H)) < 1e-12`). Stop when $\|\nabla f\|_2 \le 10^{-8}$, after `200` updates, or escape when $\max(|x|, |y|) > 10^6$.
  4. Plot side-by-side contour panels over $[-1.9, 1.9] \times [-1.5, 1.5]$ with the zero-level ellipse overlaid and summarize all 20 outcomes.
- **Hints:** Do **not** call `np.linalg.inv(H)` — use `np.linalg.solve(H, -g)` after checking `np.linalg.matrix_rank` or `abs(np.linalg.det(H))`.
- **Expected Shapes & Outputs:** `starts.shape == (20, 2)`; **4 exact stationary points:** $(1, 0)$ local min, $(-1, 0)$ local max, $(0, \pm 1)$ saddles. On the 20 uniform angles $\theta_i = 2\pi i/20$:
  - **GD ($\eta = 0.1$):** 9 converge to min $(1, 0)$ (84–94 iters), 2 hit saddles $(0, \pm 1)$ (exact $x_0 = 0$, 1 iter), 9 escape to $-\infty$ (11–14 iters).
  - **Newton ($\eta = 1$):** 7 converge to min $(1, 0)$ (5–7 iters), 7 converge to **local max $(-1, 0)$** (5–7 iters), 6 converge to **saddles $(0, \pm 1)$** (1–6 iters), 0 escape. *(Key insight: Newton solves $\nabla f = \mathbf{0}$ and is attracted to maxima and saddles whenever $\mathbf{H}$ is indefinite!)*

### Milestone 3 — Damped-Harmonic Design Matrix $\boldsymbol{\Phi} \in \mathbb{R}^{240 \times 8}$ & Mini-Batch SGD (`CW2` Ex. 2)
- **Task:**
  1. Generate $N = 240$ equally spaced times $t \in [0, 6]$ and noisy observations $y_i = s(t_i) + \varepsilon_i$ using `np.random.default_rng(42)` with $\sigma = 0.3$ around
     $$s(t) = 1 + 0.2t + e^{-t/2}\bigl[2\cos t - \sin(2t) + 0.5\cos(3t)\bigr].$$
  2. Build $\boldsymbol{\Phi} \in \mathbb{R}^{240 \times 8}$ with columns $[1,\; t,\; e^{-t/2}\cos t,\; e^{-t/2}\cos 2t,\; e^{-t/2}\cos 3t,\; e^{-t/2}\sin t,\; e^{-t/2}\sin 2t,\; e^{-t/2}\sin 3t]$ matching $\boldsymbol{\theta} = (b, c, a_1, a_2, a_3, d_1, d_2, d_3)^\top$.
  3. Solve for $\boldsymbol{\theta}^\star$ via `np.linalg.lstsq(Phi, y, rcond=None)[0]` and compute the reference half-MSE $\mathcal{L}(\boldsymbol{\theta}^\star) = \frac{1}{2N}\|\boldsymbol{\Phi}\boldsymbol{\theta}^\star - \mathbf{y}\|_2^2$.
  4. Pre-generate 200 epoch permutations using `np.random.default_rng(43)` and reuse them across $B \in \{240, 120, 80, 60, 30, 15\}$ with $\boldsymbol{\theta}_0 = \mathbf{0}$, constant $\eta = 0.02$, and mini-batch gradient $\frac{1}{B}\boldsymbol{\Phi}_{\mathcal{B}}^\top(\boldsymbol{\Phi}_{\mathcal{B}}\boldsymbol{\theta} - \mathbf{y}_{\mathcal{B}})$.
  5. Time each optimization loop cleanly with `time.perf_counter()` (excluding permutation generation, loss logging, and plotting). Plot $\mathcal{L}(\boldsymbol{\theta}) - \mathcal{L}(\boldsymbol{\theta}^\star)$ against (a) example gradients evaluated and (b) wall-clock time.
- **Hints:** Smaller $B$ gives more updates per epoch ($N/B$), so it drops faster per *example gradient* initially, but pays higher Python loop overhead per gradient in wall-clock time and higher variance near $\boldsymbol{\theta}^\star$.
- **Expected Shapes & Outputs:** `Phi.shape == (240, 8)`, `y.shape == (240,)`, `theta_star.shape == (8,)`; $\mathcal{L}(\boldsymbol{\theta}^\star) \approx 0.045$ ($\approx \frac{1}{2}\sigma^2$); after 200 epochs, the largest batch ($B = 240$, 200 updates) has a much larger gap than the smallest batch ($B = 15$, 3,200 updates).

### Milestone 4 — Hand-Implemented Bias-Corrected Adam vs PyTorch Optimizers
- **Task:**
  1. Implement `adam_optimize(grad_fn, theta0, lr=0.1, betas=(0.9, 0.999), eps=1e-8, steps=60, bias_correction=True)` returning `path` of shape `(steps + 1, D)` (`E-P0-11` fix: divide by $1 - \beta_1^t$ and $1 - \beta_2^t$ when `bias_correction=True`).
  2. Run on $f(x, y) = 0.1x^2 + y^2$ from $(5.0, 5.0)$ for 60 steps and compare against `torch.optim.Adam(..., lr=0.1, betas=(0.9, 0.999), eps=1e-8)` (plus `SGD`, `Adagrad`, `RMSprop`).
  3. Repeat on $J(\theta) = (\theta - 3)^2$ from $\theta_0 = 8.0$ comparing bias-corrected Adam vs uncorrected Adam vs SGD, printing step-1 displacements.
- **Hints:** Remember step counter `t` starts at `1` (not `0`), otherwise $1 - \beta^0 = 0$ causes division by zero!
- **Expected Shapes & Outputs:** `path.shape == (61, 2)`; `np.allclose(path_manual, path_torch, atol=1e-6)`; at $t = 1$ on $0.1x^2 + y^2$, bias-corrected Adam moves to `(4.9, 4.9)`, whereas uncorrected Adam jumps to `(4.68377, 4.68377)` ($3.162\times \eta$ overshoot).

---

### Standalone Verification Script (`verify_lab_04.py`)

```python
"""verify_lab_04.py — Standalone verification checks for Lab L04.
[RUNTIME UNVERIFIED — offline VM for numpy/torch]
"""
import numpy as np


def verify_all(sol):
    # M1: Stationary point classification across all 5 regimes
    for p, expected in [(1.5, "strict_min"), (0.5, "saddle"), (-1.5, "strict_max"),
                        (1.0, "degenerate"), (-1.0, "degenerate")]:
        g, H = sol.parametric_quad_grad_hess(0.0, 0.0, p)
        assert g.shape == (2,) and H.shape == (2, 2)
        assert np.allclose(g, 0.0)
        assert sol.classify_stationary_point(H) == expected

    # M2: Four exact stationary points + 20 ellipse starts
    for pt, expected in [([1.0, 0.0], "strict_min"), ([-1.0, 0.0], "strict_max"),
                         ([0.0, 1.0], "saddle"), ([0.0, -1.0], "saddle")]:
        arr = np.array(pt, dtype=np.float64)
        assert np.linalg.norm(sol.cw1_grad(arr)) < 1e-12
        assert sol.classify_stationary_point(sol.cw1_hess(arr)) == expected

    thetas = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    starts = np.column_stack([np.sqrt(3.0) * np.cos(thetas), np.sin(thetas)])
    assert starts.shape == (20, 2)
    gd_outcomes = [sol.run_gd_cw1(s)[1] for s in starts]
    nw_outcomes = [sol.run_newton_cw1(s)[1] for s in starts]
    assert gd_outcomes.count("strict_min") == 9
    assert gd_outcomes.count("escaped") == 9
    assert gd_outcomes.count("saddle") == 2
    assert nw_outcomes.count("strict_min") == 7
    assert nw_outcomes.count("strict_max") == 7
    assert nw_outcomes.count("saddle") == 6

    # M3: CW2 Ex 2 design matrix, lstsq gap < 1e-6 under tiny step check
    t, y, Phi = sol.generate_cw2_data(N=240, sigma=0.3, seed=42)
    assert t.shape == (240,) and y.shape == (240,) and Phi.shape == (240, 8)
    theta_star, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    loss_star = sol.half_mse(Phi, y, theta_star)
    assert 0.02 < loss_star < 0.08
    # Full-batch gradient at theta_star must vanish (< 1e-12)
    grad_star = (Phi.T @ (Phi @ theta_star - y)) / len(y)
    assert np.linalg.norm(grad_star) < 1e-12
    # Check normal-equation gap for B=15 vs B=240
    gap_240 = sol.run_minibatch_gd(Phi, y, batch_size=240, epochs=200, lr=0.02, seed=43)["final_gap"]
    gap_15 = sol.run_minibatch_gd(Phi, y, batch_size=15, epochs=200, lr=0.02, seed=43)["final_gap"]
    assert gap_15 < gap_240
    # Verify exact lstsq gap < 1e-6 when warm-started near optimum
    near_gap = sol.run_minibatch_gd(Phi, y, batch_size=240, epochs=50, lr=0.02,
                                    seed=43, theta0=theta_star + 1e-5)["final_gap"]
    assert near_gap < 1e-6

    # M4: Bias-corrected Adam matches exact step-1 formula & PyTorch (if installed)
    grad_an = lambda x: np.array([0.2 * x[0], 2.0 * x[1]], dtype=np.float64)
    p_corr = sol.adam_optimize(grad_an, np.array([5.0, 5.0]), lr=0.1, steps=60, bias_correction=True)
    p_nocorr = sol.adam_optimize(grad_an, np.array([5.0, 5.0]), lr=0.1, steps=60, bias_correction=False)
    assert p_corr.shape == (61, 2)
    assert np.allclose(p_corr[1], np.array([4.9, 4.9]), atol=1e-7)
    assert np.allclose(p_nocorr[1], np.array([5.0 - 0.1 * np.sqrt(10.0)] * 2), atol=1e-5)

    try:
        import torch
        w = torch.tensor([5.0, 5.0], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.1, betas=(0.9, 0.999), eps=1e-8)
        t_path = [w.detach().numpy().copy()]
        for _ in range(60):
            opt.zero_grad()
            (0.1 * w[0] ** 2 + w[1] ** 2).backward()
            opt.step()
            t_path.append(w.detach().numpy().copy())
        assert np.allclose(p_corr, np.array(t_path), atol=1e-6)
    except ImportError:
        pass

    print("verify_lab_04: ALL CHECKS PASSED!")
```

<details>
<summary><b>Click to reveal Reference SOLUTIONS for Lab L04</b></summary>

```python
"""solutions_lab_04.py — Clean reference solutions for Lab L04 (fixes E-P0-11).
[RUNTIME UNVERIFIED — offline VM for numpy/torch]
"""
import time
import numpy as np


def parametric_quad_grad_hess(x, y, p):
    grad = np.array([2.0 * (p - 1.0) * x, 2.0 * (p + 1.0) * y], dtype=np.float64)
    hess = np.array([[2.0 * (p - 1.0), 0.0], [0.0, 2.0 * (p + 1.0)]], dtype=np.float64)
    return grad, hess


def classify_stationary_point(hess, tol=1e-10):
    eigs = np.linalg.eigvalsh(hess)
    if np.all(eigs > tol):
        return "strict_min"
    if np.all(eigs < -tol):
        return "strict_max"
    if np.any(eigs > tol) and np.any(eigs < -tol):
        return "saddle"
    return "degenerate"


def cw1_value(xy):
    x, y = float(xy[0]), float(xy[1])
    return (x ** 3) / 3.0 + x * (y ** 2) - x


def cw1_grad(xy):
    x, y = float(xy[0]), float(xy[1])
    return np.array([x * x + y * y - 1.0, 2.0 * x * y], dtype=np.float64)


def cw1_hess(xy):
    x, y = float(xy[0]), float(xy[1])
    return np.array([[2.0 * x, 2.0 * y], [2.0 * y, 2.0 * x]], dtype=np.float64)


def _label_cw1_point(xy, tol=1e-3):
    targets = [
        (np.array([1.0, 0.0]), "strict_min"),
        (np.array([-1.0, 0.0]), "strict_max"),
        (np.array([0.0, 1.0]), "saddle"),
        (np.array([0.0, -1.0]), "saddle"),
    ]
    for pt, name in targets:
        if np.linalg.norm(xy - pt) < tol:
            return name
    return "unknown"


def run_gd_cw1(start, lr=0.1, tol=1e-8, max_iter=200, escape=1e6):
    x = np.array(start, dtype=np.float64, copy=True)
    path = [x.copy()]
    for _ in range(max_iter):
        g = cw1_grad(x)
        if np.linalg.norm(g) <= tol:
            return np.array(path), _label_cw1_point(x)
        x = x - lr * g
        path.append(x.copy())
        if np.max(np.abs(x)) > escape:
            return np.array(path), "escaped"
    if np.linalg.norm(cw1_grad(x)) <= tol:
        return np.array(path), _label_cw1_point(x)
    return np.array(path), "max_iter"


def run_newton_cw1(start, lr=1.0, tol=1e-8, max_iter=200, escape=1e6):
    x = np.array(start, dtype=np.float64, copy=True)
    path = [x.copy()]
    for _ in range(max_iter):
        g = cw1_grad(x)
        if np.linalg.norm(g) <= tol:
            return np.array(path), _label_cw1_point(x)
        H = cw1_hess(x)
        if abs(np.linalg.det(H)) < 1e-12:
            return np.array(path), "singular"
        step = np.linalg.solve(H, -g)
        x = x + lr * step
        path.append(x.copy())
        if np.max(np.abs(x)) > escape:
            return np.array(path), "escaped"
    if np.linalg.norm(cw1_grad(x)) <= tol:
        return np.array(path), _label_cw1_point(x)
    return np.array(path), "max_iter"


def generate_cw2_data(N=240, sigma=0.3, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0, N)
    decay = np.exp(-0.5 * t)
    s = 1.0 + 0.2 * t + decay * (2.0 * np.cos(t) - np.sin(2.0 * t) + 0.5 * np.cos(3.0 * t))
    y = s + rng.normal(loc=0.0, scale=sigma, size=N)
    Phi = np.column_stack([
        np.ones(N), t,
        decay * np.cos(t), decay * np.cos(2.0 * t), decay * np.cos(3.0 * t),
        decay * np.sin(t), decay * np.sin(2.0 * t), decay * np.sin(3.0 * t),
    ])
    return t, y, Phi


def half_mse(Phi, y, theta):
    r = Phi @ theta - y
    return 0.5 * float(np.mean(r * r))


def run_minibatch_gd(Phi, y, batch_size, epochs=200, lr=0.02, seed=43, theta0=None):
    N, D = Phi.shape
    theta_star, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    loss_star = half_mse(Phi, y, theta_star)
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(N) for _ in range(epochs)]

    theta = np.zeros(D, dtype=np.float64) if theta0 is None else np.array(theta0, dtype=np.float64, copy=True)
    epoch_thetas = [theta.copy()]
    updates = 0
    t0 = time.perf_counter()
    for perm in perms:
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            Phi_b = Phi[idx]
            y_b = y[idx]
            grad = (Phi_b.T @ (Phi_b @ theta - y_b)) / float(len(idx))
            theta = theta - lr * grad
            updates += 1
        epoch_thetas.append(theta.copy())
    elapsed = time.perf_counter() - t0
    gaps = np.array([half_mse(Phi, y, th) - loss_star for th in epoch_thetas])
    return {"theta": theta, "gaps": gaps, "final_gap": float(gaps[-1]), "updates": updates, "elapsed": elapsed}


def adam_optimize(grad_fn, theta0, lr=0.1, betas=(0.9, 0.999), eps=1e-8, steps=60, bias_correction=True):
    b1, b2 = betas
    theta = np.array(theta0, dtype=np.float64, copy=True)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    path = [theta.copy()]
    for t in range(1, steps + 1):
        g = np.asarray(grad_fn(theta), dtype=np.float64)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        if bias_correction:
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
        else:
            m_hat, v_hat = m, v
        theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(theta.copy())
    return np.array(path)
```

</details>

---

## Companion Lab (`L05`) — *Numerical Differentiation & Newton Logistic Classifier*

> **Source Basis:** `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/04_Classification/` (`PartA–D`, `functions.py`, `numerical.py`, `optimisation.py`, `utils.py`).
> **Notation Mapping:** Prince's $(\mathbf{x}, w, \boldsymbol{\phi})$ is mapped to textbook $(\mathbf{x}_n, y_n, \boldsymbol{\theta})$, with augmented feature matrix $\mathbf{X} \in \mathbb{R}^{D \times N}$ (bias row of ones prepended, matching `utils.add_bias(arr, axis=0)`) and column parameter vector $\boldsymbol{\theta} \in \mathbb{R}^{D \times 1}$.
> **Stack:** Python 3.10+, `numpy`, `scipy`, `matplotlib`. *[RUNTIME UNVERIFIED — offline VM for `numpy`/`scipy`/`matplotlib`; core ternary search, Rosenbrock derivatives, and logistic Newton verified in pure Python 3.12 stdlib.]*
> **Fixes Applied (`E-P0-27`):** (1) `LogisticRegressionNLL.jacobian` removes erroneous `-` sign and scalar-collapsing `np.sum(...)` → `self.x @ error.T`; (2) `LogisticRegressionNLL.hessian` replaces broken 2D `np.diag(probability * (1 - probability))` → `(self.x * w.ravel()) @ self.x.T`; (3) `LogisticRegressionNLL.__call__` uses numerically stable softplus `np.logaddexp(0.0, a) - y * a`; (4) `FiniteDifference.jacobian` casts arrays to `np.float64` instead of truncating via integer `np.zeros_like(x)`; (5) `Optimiser.step` uses `@staticmethod`, `np.all(...)`, and fixes the `max_iterations` off-by-one.

### Milestone 1 — 1D Ternary Line Search (`PartA`)
- **Task:**
  1. Implement `ternary_search(fn, start, end, tol=1e-4)` returning `(x_opt, f_opt, n_iters)`.
  2. Test on `my_function(x)` ($-\sin((1.8x)^2)$ on $[0, 1]$) and non-unimodal `my_function2(x)` (adds a narrow Gaussian dip $-e^{-0.5((x-0.2)/0.025)^2}$).
  3. Compare against multi-start `ternary_search` over sub-brackets (and optionally `scipy.optimize.minimize_scalar`).
- **Hints:** Verify `(d - a) > tol` shrinks monotonically by $2/3$ per iteration. On `my_function2`, a single global bracket $[0, 1]$ misses the narrow dip at $x = 0.2$ because $b = 1/3$ and $c = 2/3$ both step right over it!
- **Expected Shapes & Outputs:** On `my_function`, $x^\star \approx 0.696306$ (analytic $\sqrt{\pi/2}/1.8 \approx 0.696286$), $f(x^\star) \approx -1.000000$ in `23` iterations. On `my_function2`, `f(0.2) ≈ -1.129238` (missed by single-bracket ternary search, found with a bracket containing $0.2$).

### Milestone 2 — `float64` Finite-Difference Jacobian & Analytical Rosenbrock (`PartB`)
- **Task:**
  1. Complete `Rosenbrock` (`__call__`, `jacobian`, `hessian`) supporting both `(2, 1)` column vectors and `(2, H, W)` evaluation grids (`x[0], x[1]` instead of `x.squeeze()`).
  2. Fix `FiniteDifference.jacobian` to allocate `np.zeros(x.shape, dtype=np.float64)` and cast `x` to `np.float64` so integer inputs like `np.array([[1], [2]], dtype=np.int64)` do **not** silently truncate to integers (`E-P0-27`).
  3. Compare forward difference ($h = 10^{-3}$) and central difference ($h = 10^{-3}$) against analytical $\nabla f$ at `(1, 2)` and `(-1.2, 1.0)`.
- **Hints:** Forward difference has $O(h)$ truncation error; central difference $\frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x} - h\mathbf{e}_i)}{2h}$ has $O(h^2)$ error.
- **Expected Shapes & Outputs:** At `(1, 2)`: exact `[-400, 200]`, forward FD `[-399.7986, 200.1]`, central FD `[-399.9996, 200.0]`. At `(-1.2, 1.0)`: exact `[-215.6, -88.0]`, $\mathbf{H} = \begin{bmatrix} 1330 & 480 \\ 480 & 200 \end{bmatrix}$ ($\det \mathbf{H} = 35600$).

### Milestone 3 — Steepest Descent vs Newton Trajectories on Rosenbrock (`PartB`)
- **Task:**
  1. Fix `Optimiser.step` (`@staticmethod`), `optimise` loop termination (`np.all(...)` and `range(max_iterations)`), and `line_search` (use `scipy.optimize.minimize_scalar` or Armijo backtracking instead of Nelder–Mead `fmin` on 1D).
  2. Optimize `Rosenbrock` from `[-1.2, 1.0]` with `SteepestDescent` vs `NewtonMethod`, logging iteration count and final error $\|\mathbf{x}_k - (1, 1)^\top\|_2$.
- **Hints:** Rosenbrock's curved parabolic banana valley forces steepest descent into thousands of orthogonal zig-zags; Newton curves smoothly into $(1, 1)$.
- **Expected Shapes & Outputs:** `x_hist.shape == (T, 2, 1)`, `f_hist.shape == (T,)`; Newton reaches $(1, 1)$ in far fewer iterations than steepest descent (typically `< 25` vs `> 500`).

### Milestone 4 — Fixed Newton Logistic Regression on 2D Clusters & 24×24 Faces (`PartC`, `PartD`)
- **Task:**
  1. Implement the fixed `LogisticRegressionNLL` class (`E-P0-27`):
     - Logits $\mathbf{a} = \boldsymbol{\theta}^\top \mathbf{X} \in \mathbb{R}^{1 \times N}$, probabilities $\mathbf{p} = \sigma(\mathbf{a}) \in \mathbb{R}^{1 \times N}$.
     - Stable NLL: $\sum_{n=1}^N \bigl[\ln(1 + e^{a_n}) - y_n a_n\bigr]$ via `np.logaddexp(0.0, a)`.
     - Gradient: $\nabla_{\boldsymbol{\theta}} \mathrm{NLL} = \mathbf{X}(\mathbf{p} - \mathbf{y})^\top \in \mathbb{R}^{D \times 1}$.
     - Hessian: $\nabla_{\boldsymbol{\theta}}^2 \mathrm{NLL} = \mathbf{X}\,\mathrm{diag}\bigl(\mathbf{p} \odot (1 - \mathbf{p})\bigr)\mathbf{X}^\top \in \mathbb{R}^{D \times D}$, computed without allocating an $N \times N$ matrix via `(self.x * w.ravel()) @ self.x.T` (plus optional L2 ridge jitter $\lambda \mathbf{I}$ for rank-deficient pixel matrices).
  2. Train on the 2D Gaussian cluster problem (40 pts, `seed=3`) starting from `[1, -2, 2]`, and verify gradient/Hessian against finite differences.
  3. Extend to 24×24 flattened face patches (`577`-dim with bias; include a synthetic fallback generator when `FaceDetectData.mat` is absent or for offline tests).
- **Hints:** For $D = 577$ pixel features and small $N$ (or linearly separable data), the unregularized Hessian $\mathbf{X}\mathbf{W}\mathbf{X}^\top$ is singular or approaches zero as $\mathbf{p} \to \{0, 1\}$. Add a small ridge term $10^{-4}\mathbf{I}$ in the Hessian (corresponding to L2 regularization) when solving the Newton step!
- **Expected Shapes & Outputs:** `x.shape == (3, 40)`, `y.shape == (1, 40)`, `jacobian.shape == (3, 1)`, `hessian.shape == (3, 3)` (symmetric PSD); Newton converges in `~6–7` steps to $\|\nabla \mathrm{NLL}\|_2 < 10^{-8}$.

---

### Standalone Verification Script (`verify_lab_05.py`)

```python
"""verify_lab_05.py — Standalone verification checks for Lab L05 (fixes E-P0-27).
[RUNTIME UNVERIFIED — offline VM for numpy/scipy]
"""
import numpy as np


def verify_all(sol):
    # M1: Ternary search on my_function
    x_opt, f_opt, iters = sol.ternary_search(sol.my_function, 0.0, 1.0, tol=1e-4)
    assert abs(x_opt - np.sqrt(np.pi / 2.0) / 1.8) < 1e-3
    assert abs(f_opt - (-1.0)) < 1e-5
    assert iters == 23

    # M2: Integer input MUST NOT truncate finite differences (E-P0-27)
    r_fd = sol.finite_difference(sol.Rosenbrock, h=1e-3, central=True)
    r_exact = sol.Rosenbrock()
    x_int = np.array([[1], [2]], dtype=np.int64)
    g_fd = r_fd.jacobian(x_int)
    g_ex = r_exact.jacobian(x_int)
    assert g_fd.dtype == np.float64 and g_fd.shape == (2, 1)
    assert np.allclose(g_fd, g_ex, atol=1e-2)
    assert np.allclose(g_ex, np.array([[-400.0], [200.0]]))

    # M3: Rosenbrock Newton reaches (1, 1)
    x_hist, f_hist = sol.optimise(
        np.array([[-1.2], [1.0]], dtype=np.float64),
        tolerance=1e-6,
        function=r_exact,
        optimiser=sol.NewtonMethod,
        max_iterations=50,
    )
    assert np.allclose(x_hist[-1].ravel(), np.array([1.0, 1.0]), atol=1e-4)
    assert f_hist[-1] < 1e-8

    # M4: LogisticRegressionNLL shape, sign, PSD Hessian & FD check (E-P0-27)
    rng = np.random.default_rng(3)
    d1 = rng.normal(0.65, 0.15, size=(2, 20))
    d2 = rng.normal(0.40, 0.19, size=(2, 20))
    X = sol.add_bias(np.concatenate([d1, d2], axis=1), axis=0)  # (3, 40)
    y = np.concatenate([np.ones((1, 20)), np.zeros((1, 20))], axis=1)  # (1, 40)
    nll = sol.LogisticRegressionNLL(X, y)
    nll_fd = sol.finite_difference(sol.LogisticRegressionNLL, X, y, h=1e-6, central=True)
    theta0 = np.array([[1.0], [-2.0], [2.0]], dtype=np.float64)
    g = nll.jacobian(theta0)
    g_fd = nll_fd.jacobian(theta0)
    H = nll.hessian(theta0)
    assert g.shape == (3, 1) and H.shape == (3, 3)
    assert np.allclose(g, g_fd, atol=1e-5), "Gradient sign/value mismatch!"
    assert np.allclose(H, H.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(H) >= -1e-12)

    th_hist, _ = sol.optimise(theta0, 1e-8, nll, sol.NewtonMethod, max_iterations=30)
    assert np.linalg.norm(nll.jacobian(th_hist[-1])) < 1e-6
    print("verify_lab_05: ALL CHECKS PASSED!")
```

<details>
<summary><b>Click to reveal Reference SOLUTIONS for Lab L05</b></summary>

```python
"""solutions_lab_05.py — Clean reference solutions for Lab L05 (fixes E-P0-27).
[RUNTIME UNVERIFIED — offline VM for numpy/scipy]
"""
import numpy as np
from scipy.special import expit as sigmoid


def add_bias(arr, axis=0):
    shape = list(arr.shape)
    shape[axis] = 1
    return np.concatenate((np.ones(shape, dtype=np.float64), arr), axis=axis)


def my_function(x):
    if x < 0.0:
        return -x
    if x > 1.0:
        return -np.sin(1.8 ** 2) + x - 1.0
    return -np.sin((x * 1.8) ** 2)


def my_function2(x):
    if x < 0.0:
        return -x - np.exp(-0.5 * ((-0.2) / 0.025) ** 2)
    if x > 1.0:
        return -np.sin(1.8 ** 2) + x - 1.0
    return -np.sin((x * 1.8) ** 2) - np.exp(-0.5 * ((x - 0.2) / 0.025) ** 2)


def ternary_search(fn, start, end, tol=1e-4):
    a, d = float(start), float(end)
    iters = 0
    while (d - a) > tol:
        b = a + (d - a) / 3.0
        c = a + 2.0 * (d - a) / 3.0
        if fn(b) < fn(c):
            d = c
        else:
            a = b
        iters += 1
    mid = 0.5 * (a + d)
    return mid, float(fn(mid)), iters


class ScalarFunction:
    def __call__(self, x):
        raise NotImplementedError

    def jacobian(self, x):
        raise NotImplementedError

    def hessian(self, x):
        raise NotImplementedError


class Rosenbrock(ScalarFunction):
    def __call__(self, x):
        x1, x2 = x[0], x[1]
        val = 100.0 * (x2 - x1 ** 2) ** 2 + (1.0 - x1) ** 2
        return float(val.item()) if np.size(val) == 1 else val

    def jacobian(self, x):
        x1, x2 = float(np.asarray(x[0]).item()), float(np.asarray(x[1]).item())
        return np.array([
            [-400.0 * x1 * (x2 - x1 ** 2) - 2.0 * (1.0 - x1)],
            [200.0 * (x2 - x1 ** 2)],
        ], dtype=np.float64)

    def hessian(self, x):
        x1, x2 = float(np.asarray(x[0]).item()), float(np.asarray(x[1]).item())
        return np.array([
            [1200.0 * x1 ** 2 - 400.0 * x2 + 2.0, -400.0 * x1],
            [-400.0 * x1, 200.0],
        ], dtype=np.float64)


class LogisticRegressionNLL(ScalarFunction):
    """Binary logistic regression NLL (textbook params theta, features X (D, N), labels y (1, N))."""

    def __init__(self, x, y, l2=0.0):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64).reshape(1, -1)
        self.dims = self.x.shape[0]
        self.l2 = float(l2)

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=np.float64).reshape(self.dims, 1)
        a = theta.T @ self.x  # (1, N)
        nll = np.sum(np.logaddexp(0.0, a) - self.y * a)
        return float(nll + 0.5 * self.l2 * np.sum(theta * theta))

    def jacobian(self, theta):
        theta = np.asarray(theta, dtype=np.float64).reshape(self.dims, 1)
        prob = sigmoid(theta.T @ self.x)  # (1, N)
        error = prob - self.y             # (1, N)
        grad = self.x @ error.T + self.l2 * theta  # (D, 1) — FIXED sign & removed np.sum
        assert grad.shape == (self.dims, 1)
        return grad

    def hessian(self, theta):
        theta = np.asarray(theta, dtype=np.float64).reshape(self.dims, 1)
        prob = sigmoid(theta.T @ self.x)
        w = (prob * (1.0 - prob)).ravel()  # (N,) — FIXED 2D np.diag bug
        hess = (self.x * w) @ self.x.T + self.l2 * np.eye(self.dims)  # (D, D)
        assert hess.shape == (self.dims, self.dims)
        return hess


class FiniteDifference(ScalarFunction):
    def __init__(self, *args, h=1e-6, central=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.h = float(h)
        self.central = bool(central)

    def jacobian(self, x):
        x_f = np.array(x, dtype=np.float64, copy=True)  # FIXED integer truncation
        grad = np.zeros(x_f.shape, dtype=np.float64)
        for i in range(x_f.shape[0]):
            x_plus = x_f.copy()
            x_plus[i] += self.h
            if self.central:
                x_minus = x_f.copy()
                x_minus[i] -= self.h
                grad[i] = (self(x_plus) - self(x_minus)) / (2.0 * self.h)
            else:
                grad[i] = (self(x_plus) - self(x_f)) / self.h
        return grad


def finite_difference(function_type, *args, h=1e-6, central=True, **kwargs):
    name = f"{function_type.__name__}FiniteDifference"
    cls = type(name, (FiniteDifference, function_type), {})
    inst = cls(*args, **kwargs)
    inst.h = float(h)
    inst.central = bool(central)
    return inst


def backtracking_line_search(x, direction, function, alpha0=1.0, c1=1e-4, rho=0.5, max_bt=40):
    f0 = function(x)
    g0 = function.jacobian(x)
    slope = float((g0.T @ direction).item())
    if slope >= 0.0:
        direction = -g0
        slope = float((g0.T @ direction).item())
    alpha = alpha0
    for _ in range(max_bt):
        cand = x + alpha * direction
        if function(cand) <= f0 + c1 * alpha * slope:
            return cand
        alpha *= rho
    return x + alpha * direction


class Optimiser:
    @staticmethod
    def step(x, function):
        raise NotImplementedError


class NewtonMethod(Optimiser):
    @staticmethod
    def step(x, function):
        g = function.jacobian(x)
        H = function.hessian(x)
        d = -np.linalg.lstsq(H + 1e-10 * np.eye(H.shape[0]), g, rcond=None)[0]
        return backtracking_line_search(x, d, function)


class SteepestDescent(Optimiser):
    @staticmethod
    def step(x, function):
        d = -function.jacobian(x)
        return backtracking_line_search(x, d, function)


def optimise(start_position, tolerance, function, optimiser, max_iterations=100):
    x = np.array(start_position, dtype=np.float64, copy=True)
    x_hist = [x.copy()]
    f_hist = [function(x)]
    for _ in range(max_iterations):
        x_next = optimiser.step(x, function)
        x_hist.append(x_next.copy())
        f_hist.append(function(x_next))
        if np.all(np.abs(x_next - x) < tolerance) or np.linalg.norm(function.jacobian(x_next)) < tolerance:
            break
        x = x_next
    return np.stack(x_hist, axis=0), np.array(f_hist, dtype=np.float64)
```

</details>

---

## `05.Q` Worked Exercises & "Watch Out!" Technical Pitfall Box

### "Watch Out!" — Technical Pitfall Box
- **Newton saddle & maximum attraction:** Solving $\mathbf{H}_k\mathbf{d}_k = -\mathbf{g}_k$ finds roots of $\nabla f = \mathbf{0}$, **not** exclusively minima! Whenever $\mathbf{H}_k$ is indefinite, Newton can jump straight onto a saddle or climb to a local maximum (as seen on 13 of 20 ellipse starts in `L04`). Always verify $\mathbf{H} \succ 0$ or apply damping/backtracking.
- **Omitting Adam bias correction (`E-P0-11`):** With $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$ and $(\beta_1, \beta_2) = (0.9, 0.999)$, skipping $(1-\beta_1^t)$ and $(1-\beta_2^t)$ inflates step 1 by $\sqrt{10} \approx 3.162\times \eta$.
- **Integer `zeros_like` & 2D `np.diag` (`E-P0-27`):** `np.zeros_like(x)` inherits integer `dtype`, silently zeroing finite differences; `np.diag(arr)` on a `(1, N)` 2D row vector returns a **1-element** array instead of an `(N, N)` diagonal matrix.
- **KKT is necessary, NOT sufficient, without convexity:** On non-convex problems, multiple KKT points can satisfy stationarity, feasibility, and complementary slackness; check global optimality separately (or use convexity + Slater's condition).
- **Equality vs inequality multiplier signs:** Equality multipliers $\lambda_i$ are unrestricted in sign ($\mathbb{R}$); inequality multipliers for $g_j(\mathbf{x}) \le 0$ with $\mathcal{L} = f + \sum \mu_j g_j$ **must** satisfy $\mu_j \ge 0$. (Flipping to $g_j(\mathbf{x}) \ge 0$ with $\mathcal{L} = f - \sum \mu_j g_j$ keeps $\mu_j \ge 0$.)

### Q1 *(Stationary Points & Curvature — `Maths-for-ML` §1.7)*
Find and classify every stationary point of $f(x, y) = x^4 - 2x^2 + y^2$, and identify global minimizers.

**Worked Answer:**
$$\nabla f(x, y) = \begin{bmatrix} 4x(x^2 - 1) \\ 2y \end{bmatrix} = \mathbf{0} \implies (0, 0),\; (1, 0),\; (-1, 0).$$
The Hessian is $\mathbf{H}(x, y) = \mathrm{diag}(12x^2 - 4, 2)$:
- $(0, 0)$: $\mathbf{H} = \mathrm{diag}(-4, 2)$ (eigenvalues $-4, 2$) $\implies$ **saddle point**, $f = 0$.
- $(\pm 1, 0)$: $\mathbf{H} = \mathrm{diag}(8, 2) \succ 0$ (eigenvalues $8, 2$) $\implies$ **strict local minima**, $f = -1$.
Completing the square gives $f(x, y) = (x^2 - 1)^2 + y^2 - 1 \ge -1$, so **both $(1, 0)$ and $(-1, 0)$ are global minimizers**.

### Q2 *(GD Stability Recurrence — `Maths-for-ML` §1.7)*
For $J(\theta) = (\theta - 3)^2$ starting at $\theta_0 = 5$, derive the error recurrence for $e_t = \theta_t - 3$, determine the stable range of $\eta > 0$, and describe $\eta = 1$.

**Worked Answer:**
$J'(\theta) = 2(\theta - 3)$, so $\theta_{t+1} = \theta_t - 2\eta(\theta_t - 3)$. Subtracting $3$:
$$e_{t+1} = (1 - 2\eta)e_t, \qquad e_0 = 2 \implies e_t = 2(1 - 2\eta)^t.$$
Thus $e_t \to 0 \iff |1 - 2\eta| < 1 \iff \mathbf{0 < \eta < 1}$. (Example trajectories: $\eta = 0.1 \to [2, 1.6, 1.28, 1.024, 0.8192]$; $\eta = 0.5 \to [2, 0, 0, 0, 0]$; $\eta = 0.9 \to [2, -1.6, 1.28, -1.024, 0.8192]$; $\eta = 1.1 \to [2, -2.4, 2.88, -3.456, 4.1472]$ diverging.) At $\eta = 1$, $e_t = 2(-1)^t$, so $\theta_t$ oscillates indefinitely between $5$ and $1$.

### Q3 *(One-Step GD vs Newton — `Maths-for-ML` §1.7)*
For $f(x) = \frac{1}{4}x^4 + \frac{1}{2}x^2$ starting at $x_0 = 1$, compute one GD step ($\eta = 0.1$) and one full Newton step ($\eta = 1$). Which achieves a lower objective?

**Worked Answer:**
$f'(x) = x^3 + x \implies f'(1) = 2$; $f''(x) = 3x^2 + 1 \implies f''(1) = 4$. At $x_0 = 1$, $f(1) = 0.750000$.
- GD: $x_1^{\mathrm{GD}} = 1 - 0.1(2) = 0.8$, $f(0.8) = 0.1024 + 0.32 = 0.422400$.
- Newton: $x_1^{\mathrm{NW}} = 1 - \frac{2}{4} = 0.5$, $f(0.5) = 0.015625 + 0.125 = 0.140625$.
**Newton** achieves a substantially lower objective after one step ($0.140625 < 0.422400$; true global min is $x^\star = 0, f(0) = 0$).

### Q4 *(Mini-Batch Variance Without Replacement — `Maths-for-ML` §1.7)*
Let $a_1 = -3, a_2 = -1, a_3 = 1, a_4 = 3$ with $\ell_i(\theta) = \frac{1}{2}(\theta - a_i)^2$ and $L(\theta) = \frac{1}{4}\sum_{i=1}^4 \ell_i(\theta)$.
(a) Find $L'(\theta)$ and $\theta^\star$.
(b) At $\theta^\star$, compute the batch-gradient variance for $B \in \{1, 2, 4\}$ sampled uniformly without replacement.
(c) With a budget of 12 individual gradient evaluations, how many updates are performed for each $B$?

**Worked Answer:**
(a) $\ell_i'(\theta) = \theta - a_i$, so $L'(\theta) = \theta - \frac{1}{4}(-3-1+1+3) = \theta \implies \theta^\star = 0$.
(b) At $\theta^\star = 0$, per-sample gradients are $\{3, 1, -1, -3\}$ (mean $0$):
  - $B = 1$: $\mathrm{Var} = \frac{9 + 1 + 1 + 9}{4} = \mathbf{5}$.
  - $B = 2$: the $\binom{4}{2} = 6$ pair averages are $\{2, 1, 0, 0, -1, -2\}$ (mean $0$), $\mathrm{Var} = \frac{4+1+0+0+1+4}{6} = \mathbf{5/3 \approx 1.666667}$ (matches $\frac{\sigma_g^2}{B}\frac{N-B}{N-1} = \frac{5}{2}\cdot\frac{2}{3} = \frac{5}{3}$!).
  - $B = 4$: deterministic full gradient $0 \implies \mathrm{Var} = \mathbf{0}$.
(c) Number of updates $= 12 / B$: **12** ($B=1$), **6** ($B=2$), and **3** ($B=4$).

### Q5 *(KKT Conditions with Mixed Equality & Inequality Constraints)*
Solve $\min x_1^2 + 2x_2^2$ subject to $h(x_1, x_2) = x_1 + x_2 - 1 = 0$ and $g(x_1, x_2) = 0.8 - x_1 \le 0$. Verify KKT conditions and strong duality.

**Worked Answer:**
Form $\mathcal{L}(x_1, x_2, \lambda, \mu) = x_1^2 + 2x_2^2 + \lambda(x_1 + x_2 - 1) + \mu(0.8 - x_1)$.
1. Try inactive ($g < 0, \mu = 0$): $2x_1 + \lambda = 0$, $4x_2 + \lambda = 0$, $x_1 + x_2 = 1 \implies x_1 = \frac{2}{3} \approx 0.6667 < 0.8$ (violates $g \le 0$!).
2. Active ($x_1 = 0.8$): from $x_1 + x_2 = 1$, $x_2 = 0.2$.
   - Stationarity row 2: $4(0.2) + \lambda = 0 \implies \lambda^\star = -0.8$.
   - Stationarity row 1: $2(0.8) + (-0.8) - \mu = 0 \implies \mu^\star = +0.8 \ge 0$.
   - Complementary slackness: $\mu^\star g(\mathbf{x}^\star) = 0.8 \cdot 0 = 0$.
All KKT conditions hold; since the problem is strictly convex and Slater holds (e.g., $\tilde{\mathbf{x}} = (0.9, 0.1)^\top$ gives $h=0, g=-0.1<0$), **$\mathbf{x}^\star = (0.8, 0.2)^\top$ is the unique global minimizer with $f^\star = 0.64 + 0.08 = 0.720000$**.

### Q6 *(Log-Barrier Central Path & Exact Gap Certificate)*
Compute the exact central path $x^\star(t)$, dual multiplier $\mu^\star(t)$, and duality gap for $\min x$ subject to $x \ge 1$ (i.e., $g(x) = 1 - x \le 0$).

**Worked Answer:**
Barrier objective: $\phi_t(x) = x - \frac{1}{t}\ln(x - 1)$ on $x > 1$. Setting $\phi_t'(x) = 1 - \frac{1}{t(x - 1)} = 0$ gives:
$$x^\star(t) = 1 + \frac{1}{t}, \qquad \mu^\star(t) = -\frac{1}{t g(x^\star(t))} = \frac{1}{t(1/t)} = 1 \quad (\forall t > 0).$$
Dual value $q(1) = \inf_x [x + 1(1 - x)] = 1 = p^\star$, and gap $= f(x^\star(t)) - q(\mu^\star(t)) = (1 + 1/t) - 1 = 1/t = p/t$ exactly! At $t = 1, 10, 100$: $x^\star(t) = 2.00, 1.10, 1.01$.

### Q7 *(Newton Step on a Saddle-Point Function — `CW2` Ex. 1)*
For $f(x, y) = \frac{x^3}{3} + xy^2 - x$, evaluate the Newton direction at $\mathbf{x}_0 = (0.535, 0.951)^\top$ (angle $72^\circ$ on the zero-level ellipse) and explain why Newton moves away from $(1, 0)$ toward the saddle $(0, 1)$.

**Worked Answer:**
At $\mathbf{x}_0 = (0.535, 0.951)^\top$: $\mathbf{H}(\mathbf{x}_0) = \begin{bmatrix} 1.070 & 1.902 \\ 1.902 & 1.070 \end{bmatrix}$ has $\det \mathbf{H} = 4(0.535^2 - 0.951^2) \approx -2.473 < 0$ (**indefinite**). Because $\mathbf{x}_0$ lies on the $|y| > |x|$ side of the singular diagonals $y = \pm x$, Newton's quadratic model is a saddle pointing toward the nearest stationary root $(0, 1)$, reaching the saddle in 6 iterations; meanwhile GD ($\eta = 0.1$) descends smoothly along negative gradient to the local minimum $(1, 0)$ in 94 iterations.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `Maths-for-ML` | `chapters/optimisation.tex` (1,046 lines; §1.1–1.5, §1.7 primary; §1.6 deferred to Ch. 14); `tutorials/optimisation.ipynb` (57 cells); `tutorials/data/crickets.csv` (15 rows); `Courseworks/2026/coursework2/m4ml_coursework2_questions.tex` (116 lines) | `lecture_notes.pdf`; `m4ml_coursework2_questions.pdf`; `m4mlcw.sty`; `report_template.tex`; `tutorials/lecture_plot_style.py`; 15 `img/optimisation_*` assets + `img/xkcd_dependency.png` |
| `Part-IIA-Notes/3M1-Mathematical Methods/` | `Optimization.md` (439 lines) | 3 PNGs in `assets/Optimization/` (`golden-section-search.png`, `quadratic-comparison.png`, `summary-search-direction-methods.png`); `Linear Algebra.md` (Ch. 01) & `Stochastic Processes.md` (Ch. 02) |
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | `04_SVM_and_Kernels.ipynb` (15 cells total; KKT/duality cells 2–4 read; SVM/kernels deferred to Ch. 07) | 20 PNGs in `images/`; `.ipynb_checkpoints/`; `01–03` notebooks (covered in other chapters) |
| `IIB-Notes/4F10-notes/` | `main.tex` (lines 1030–1079: standalone KKT & dual lower-bound section) | `main.pdf`; 24 PNGs in `figs/`; remaining `main.tex` body (covered in Ch. 07/14/15) |
| `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/` | `lecture-notes-official/comp0086-lecture-slides.pdf` (**pp. 232–282**, 51 slide streams decoded partially via pure-Python `zlib`: convexity, KKT, log barrier, Robbins–Monro, SGD) | `comp0086-lecture-slides.pdf` pp. 1–231 (other chapters), **pp. 283–287** (no Orbanz-footer text streams found), vector diagrams & font-encoded glyphs; 4 past papers + 2 summative PDFs |
| `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/04_Classification/` | 4 `.py` (`functions.py` 91 lines, `numerical.py` 53 lines, `optimisation.py` 60 lines, `utils.py` 37 lines) + 4 `.ipynb` (`PartA` 20 cells, `PartB` 12 cells, `PartC` 12 cells, `PartD` 15 cells) | `FaceDetectData.mat` (binary dataset — synthetic fallback documented in `L05`); `machinevision.mplstyle`; `.DS_Store`; `__pycache__/*.pyc` |
| Pruned duplicates (per `00_SYLLABUS.md`) | — | `ucl-machine-learning-msc/comp0171/lectures-notes-official/week-4-optimization.pdf` (not cloned) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 05 |
|---|---|---|
| `E-P0-11` | `Maths-for-ML/tutorials/optimisation.ipynb` Cells 21–22, 25–26, 45 | Flagged and unified objective to $\sin x \cos y + 0.1(x^2 + y^2)$ (explicitly distinguishing `optimisation.ipynb` Cell 25–26's $\sin x \sin y$ Newton demo); added Kingma & Ba bias correction $(1-\beta_1^t), (1-\beta_2^t)$ in §05.3 and Lab `L04` Milestone 4 (verified $3.162\times \eta$ overshoot without it). |
| `E-P0-27` | `ucl-machine-learning-msc/comp0137/cs-labs/04_Classification/` (`functions.py` L70, L83; `numerical.py` L17) | Fixed `LogisticRegressionNLL.jacobian` (removed wrong `-` sign and scalar-collapsing `np.sum`), `hessian` (replaced broken 2D `np.diag` with `(self.x * w.ravel()) @ self.x.T`), `__call__` (`np.logaddexp`), and `FiniteDifference.jacobian` (`dtype=np.float64` allocation instead of integer `np.zeros_like`). |
| Source Gap | `Maths-for-ML/chapters/optimisation.tex` | Lagrange multipliers & KKT advertised in upstream `README.md` but absent in body; sourced cleanly from `3M1/Optimization.md`, `MLMI/4F10/04`, `IIB-Notes/4F10-notes/main.tex`, and `comp0086-lecture-slides.pdf` pp. 232–282. |

### C. Additional Inline Mathematical Errata Fixed Directly From Source Files
- **`Maths-for-ML/chapters/optimisation.tex`:** L49, L60 (logistic regression logit sign convention $\boldsymbol{\theta}^\top \mathbf{x} + b$ standardized vs upstream $-\boldsymbol{\theta}^\top \mathbf{x} + b$); L324 (`x^a` convex for $a \ge 1$ and $a \le 0$, not only $a > 1$); L380 (`\label{eq:tanget_PD1}` typo); §1.6 (learning rate $\lambda \to \eta_t$, L2 weight $\alpha \to \lambda$ noted; body deferred to Ch. 14).
- **`Maths-for-ML/tutorials/optimisation.ipynb`:** Cell 27 (false "local minimum **if and only if** $\nabla L=0, \nabla^2 L \succ 0$" → corrected to *sufficient*, counterexample $\theta^4$); Cell 33 (`ty = polygon[:,2:]` empty dead slice removed).
- **`Part-IIA-Notes/3M1-Mathematical Methods/Optimization.md`:** L7 (missing `< f(y)` in strong local min definition); L44, L381 (missing $\mathbf{d} \neq \mathbf{0}$); L47 ("strong local minimum" → any local minimum); **L92 (interval-reduction step 4 swaps subintervals $[x_4, x_2]/[x_1, x_3]$ instead of $[x_1, x_4]/[x_3, x_2]$)**; L171 (condition number written $k$ → $\kappa$, clarifying $\left(\frac{\kappa-1}{\kappa+1}\right)^2$ applies to squared energy norm $\|\mathbf{e}_k\|_{\mathbf{A}}^2$); L196 (BB2 stray paren & single bar); L234 (single bar for Euclidean norm); L287–288 (free vs non-basic variables & degenerate BFS); L303 (surplus vs slack variable for $\ge$); L329 (`g_i` → `g_j`); L371 (`i=, 2` → `i=1, 2`); L431, L436 (sum upper limit `m` → `p` inequality count; penalty/barrier parameter $\kappa \to \rho / t$).
- **`MLMI/4F10_Deep_Learning_and_Structured_Data/04_SVM_and_Kernels.ipynb`:** Cell 2 (mapped $\max, g\ge 0, \lambda\ge 0$ to textbook $\min, g\le 0, \mu\ge 0$; noted equality multiplier $\lambda_i$ may equal $0$); Cell 4 (incomplete argument list $\mathcal{L}(\mathbf{w}, b, \mathbf{a})$ omitting $\boldsymbol{\xi}, \boldsymbol{\mu}$).
- **`IIB-Notes/4F10-notes/main.tex`:** **L1053 (`\nabla f(x^*) = -\mu \nabla h(x^*)` → `-\mu \nabla g(x^*)`)**; L1047 (`> 0` → $\succeq 0$ necessary / $\succ 0$ sufficient); L1048 (`g(x^*) \le 0` → strict `< 0` for inactive case); L1056 ("must be positive" → $\mu \ge 0$); L1071 (missing parentheses & $\min \to \inf$).
- **`comp0137/cs-labs/04_Classification/optimisation.py`:** L17, 22, 35 (`step(x, function)` missing `@staticmethod`); L55 (built-in `all()` vs `np.all()` and off-by-one `i >= max_iterations`).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, `matplotlib`, `plotly`, `torch`, nor `pypdf` were installed on the sandbox VM, and outbound `pip`/`apt` installs were disallowed. `comp0086-lecture-slides.pdf` pp. 232–282 were probed using pure Python 3.12 stdlib `zlib` decompression (vector diagrams/font-encoded glyphs remain tagged `[UNVERIFIED / SKIPPED]`). Every numerical worked example, convergence table, iterative trajectory (Golden Section, Ternary Search, SD, CG, BB1/BB2, Gauss–Newton, SGD/Adagrad/RMSProp/Adam with & without bias correction, Simplex vertices, KKT/dual QP, disk-constrained optimum, log-barrier central path, all 20 `CW2` Ex. 1 ellipse starts, `CW2` Ex. 2 LS + mini-batch SGD, `L05` Rosenbrock FD & 2D logistic Newton), and every `05.Q` exercise was verified by `/tmp/m05_verify/verify_m05_all.py` (pure Python 3.12 stdlib). All fenced Python code blocks in `L04` and `L05` were syntax-checked via `ast.parse` and `py_compile.compile`; third-party package runtime execution is tagged `[RUNTIME UNVERIFIED — offline VM]`.
