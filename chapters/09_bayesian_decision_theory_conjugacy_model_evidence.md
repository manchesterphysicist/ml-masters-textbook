# Chapter 09 — Bayesian Decision Theory, Conjugacy & Model Evidence

> **Module:** `M09` (Part III — Bayesian Inference & Probabilistic Models) | **Difficulty:** Intermediate | **Estimated Reading Time:** 3.5 h | **Lab Time:** 2.0 h | **Companion Lab:** `L11` (*Grid Bayes, Conjugate Updating & Online Bayesian Linear Regression*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, transpose $\mathbf{A}^\top$, symmetric positive (semi-)definite matrices, spectral eigendecomposition $\mathbf{A} = \mathbf{U}\mathbf{D}\mathbf{U}^\top$, determinants, matrix inversion, and the Leibniz integral rule (differentiation under the integral sign).
- **Chapter 02 (`M02`):** probability spaces, sum/product/Bayes rules, discrete PMFs vs. continuous PDFs, expectations, Law of Total Expectation (Tower rule), and affine closure of multivariate Gaussians.
- **Chapter 03 (`M03`):** parametric families, sufficient statistics, maximum likelihood estimation (MLE), and frequentist risk vs. bias–variance trade-offs.
- Everything additional — Gamma and Beta integrals, matrix completing the square, the Schur complement block-matrix inverse, the Woodbury and Matrix Determinant Lemmas — is derived self-contained in **§09.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Apply the **Cox–Jaynes** sum/product/Bayes calculus consistently to continuous and discrete inference problems, distinguish **PDFs from PMFs**, identify **sufficient statistics**, perform **sequential (online) Bayesian updating**, diagnose the **base-rate fallacy**, and derive Bayes-optimal point estimators under **$L_2$** (posterior mean), **$L_1$** (posterior median), and **$0\text{-}1$** (MAP) losses.
2. Derive closed-form posteriors, MAP estimates, marginal likelihoods, and posterior predictive distributions for the five canonical conjugate families: **Beta–Bernoulli**, **Dirichlet–Multinomial**, **Normal–Normal** (1D and $D$-D), **Normal–Inverse-Gamma (NIG)**, and **Normal–Inverse-Wishart (NIW)**.
3. Prove the **multivariate Gaussian identities** — spectral **whitening**, partitioned **marginalization**, and **conditioning** (in both covariance and precision forms) — and derive exact **Bayesian linear regression (BLR)** posterior, **MAP = Ridge** equivalence ($\lambda = \sigma_n^2/\sigma_w^2$), aleatoric/epistemic predictive variance decomposition, **log marginal likelihood** (function-space and Woodbury forms), and $\mathcal{O}(1)$-memory **streaming sufficient statistics**.
4. Define **model evidence** and **Bayes factors**, explain **Bayesian Occam's Razor** via probability-mass conservation over the data space, and implement Murray et al.'s (2005) **$3\times 3$ binary grid** evidence experiment comparing $M_0, M_1, M_2, M_3$.
5. Complete Lab **`L11`** cleanly, resolving every flagged upstream bug (`E-P0-06`, `E-P0-08`, `E-P0-13`, `E-P0-19`) and replacing the unimplemented `comp0137` NIG stubs (`prac1_b`/`prac1_c`).

---

## `09.0` Prerequisite Bridge: Gamma/Beta Integrals, Completing the Square & Schur Complement Inverse

### Unified Notation Bridge

All formulas in this chapter follow `02_NOTATION_AND_ANNOTATIONS.md`. Source-specific symbols are translated below so that zero clashes remain across `MLMI`, `mphil-intro-module`, `Maths-for-ML`, `mlphysical`, and `comp0137`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Dataset & counts | $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$; grid/test size $M$ | `Maths-for-ML`: $n, X$; `comp0137`: $I, \mathbf{x}_i$ |
| Column vectors / matrices | $\mathbf{x}, \mathbf{w}, \boldsymbol{\theta}$; $\mathbf{X}, \boldsymbol{\Phi} \in \mathbb{R}^{N\times P}$, $\boldsymbol{\Sigma}, \boldsymbol{\Lambda}$ | `comp0137`: plain $x, w, \phi$; `mlphysical`: $X$ for design matrix |
| Transpose / Euclidean norm | $\mathbf{A}^\top$, $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top\mathbf{x}}$ | `A^T`, bare `\|\|x\|\|` |
| Noise variance vs. precision | $\sigma_n^2$ (variance), $\beta = \sigma_n^{-2}$ (precision) | `mphil-intro-module`: $\sigma_y^2$; `MLMI/4F13`: $\sigma_{\mathrm{noise}}^2$; `mlphysical`: $\beta$ |
| Prior weight variance & Ridge $\lambda$ | $\sigma_w^2$ (isotropic $\mathbf{S}_0 = \sigma_w^2\mathbf{I}_P$), $\lambda = \sigma_n^2 / \sigma_w^2$ | `mphil-intro-module`: inverted typo $\sigma_w^2/\sigma_y^2$ (`E-P0-06`); `mlphysical`: $\mathbf{S}_0 = \lambda\mathbf{I}$ |
| Radioactive decay length | $\lambda_{\mathrm{dec}} > 0$ (disambiguated locally from Ridge $\lambda$) | `MLMI1/01`, `mphil`: $\lambda$ |
| Eigendecomposition vs. precision | $\boldsymbol{\Sigma} = \mathbf{U}\mathbf{D}\mathbf{U}^\top$ ($\mathbf{D}$ diagonal); $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$ | `mlphysical/01`: overloads $\boldsymbol{\Lambda}$ for both eigenvalues and $\boldsymbol{\Sigma}^{-1}$ |
| Beta / Dirichlet params | $\mathrm{Beta}(a, b)$, $\mathrm{Dir}(\boldsymbol{\alpha})$ | `Maths-for-ML`, `MLMI/4F13`: $\mathrm{Beta}(\alpha, \beta)$ (avoids clash with noise precision $\beta$) |
| NIG / NIW params | $\mathrm{NIG}(m_0, \kappa_0, a_0, b_0)$; $\mathrm{NIW}(\mathbf{m}_0, \kappa_0, \nu_0, \mathbf{S}_0)$ | `comp0137` (Prince): $\mathrm{NIG}(\alpha, \beta, \gamma, \delta)$, $\mathrm{NIW}(\alpha, \boldsymbol{\Psi}, \gamma, \boldsymbol{\delta})$ |
| Probabilities & densities | $P(\cdot)$ (discrete PMF/event), $p(\cdot)$ (PDF) | `comp0137`: $\Pr(\cdot)$; `Maths-for-ML`: $\mathbb{P}$ |
| Logarithms | $\ln(\cdot)$ (**nats**; stated explicitly whenever numerical) | Mixed $\log$ / $\ln$ |

> **Prince (`comp0137`) quick translation:** Where Simon Prince writes $\Pr(w\mid \mathbf{x}, \boldsymbol{\phi})$ with world state $w$, image/data $\mathbf{x}$, and parameters $\boldsymbol{\phi}$, this textbook writes $p(\theta\mid \mathcal{D})$ with parameters $\boldsymbol{\theta}$ and observations $\mathbf{x}_n$ (or $y_n$).

### 1. Gamma, Beta, Multivariate Beta & Multivariate Gamma Functions

1. **Gamma function** (for $a > 0$):
   $$\Gamma(a) = \int_0^\infty t^{a-1} e^{-t}\,\mathrm{d}t.$$
   Integrating by parts yields the recurrence $\Gamma(a+1) = a\,\Gamma(a)$. With $\Gamma(1) = 1$, positive integers satisfy $\Gamma(n) = (n-1)!$, and substituting $t = u^2/2$ into the Gaussian integral gives $\Gamma(\tfrac{1}{2}) = \sqrt{\pi}$.
2. **Beta function** (for $a, b > 0$):
   $$B(a, b) = \int_0^1 \pi^{a-1}(1-\pi)^{b-1}\,\mathrm{d}\pi = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a+b)}.$$
   *Proof sketch:* Write $\Gamma(a)\Gamma(b) = \int_0^\infty \int_0^\infty s^{a-1} t^{b-1} e^{-(s+t)}\,\mathrm{d}s\,\mathrm{d}t$, change variables to $u = s+t \in (0,\infty)$ and $\pi = s/(s+t) \in (0,1)$ with Jacobian $|\det\mathbf{J}| = u$, and factor into $\Gamma(a+b)\,B(a,b)$.
3. **Multivariate Beta function** (for $\boldsymbol{\alpha} = (\alpha_1,\ldots,\alpha_K)^\top \in \mathbb{R}_{>0}^K$ on the $(K-1)$-simplex $\Delta_{K-1} = \{\boldsymbol{\pi} \in [0,1]^K : \sum_{k=1}^K \pi_k = 1\}$):
   $$B(\boldsymbol{\alpha}) = \int_{\Delta_{K-1}} \prod_{k=1}^K \pi_k^{\alpha_k - 1}\,\mathrm{d}\boldsymbol{\pi} = \frac{\prod_{k=1}^K \Gamma(\alpha_k)}{\Gamma\!\left(\sum_{k=1}^K \alpha_k\right)}.$$
   For $K=2$, $B(a, b)$ is recovered immediately.
4. **Multivariate Gamma function** (for dimension $D \ge 1$ and $\nu > D - 1$, used in Wishart/NIW normalizers):
   $$\Gamma_D\!\left(\frac{\nu}{2}\right) = \pi^{D(D-1)/4} \prod_{j=1}^D \Gamma\!\left(\frac{\nu + 1 - j}{2}\right).$$

### 2. Completing the Square (1D & Matrix Form)

For any scalar $a > 0$ and $b \in \mathbb{R}$:
$$-\frac{1}{2}(a x^2 - 2bx) = -\frac{1}{2}a\!\left(x - \frac{b}{a}\right)^2 + \frac{b^2}{2a}.$$
Its multivariate generalization is identical whenever $\mathbf{A} \in \mathbb{R}^{D\times D}$ is **symmetric positive definite** ($\mathbf{A} = \mathbf{A}^\top \succ \mathbf{0}$) and $\mathbf{b} \in \mathbb{R}^D$. Setting $\boldsymbol{\mu} = \mathbf{A}^{-1}\mathbf{b}$:
$$-\frac{1}{2}\!\left(\mathbf{x}^\top\mathbf{A}\mathbf{x} - 2\mathbf{x}^\top\mathbf{b}\right) = -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \mathbf{A} (\mathbf{x} - \boldsymbol{\mu}) + \frac{1}{2}\mathbf{b}^\top \mathbf{A}^{-1} \mathbf{b}.$$
*Check:* Expanding the RHS gives $-\frac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{x}^\top\mathbf{A}\boldsymbol{\mu} - \frac{1}{2}\boldsymbol{\mu}^\top\mathbf{A}\boldsymbol{\mu} + \frac{1}{2}\mathbf{b}^\top\mathbf{A}^{-1}\mathbf{b}$. Since $\mathbf{A}\boldsymbol{\mu} = \mathbf{b}$ and $\boldsymbol{\mu}^\top\mathbf{A}\boldsymbol{\mu} = \mathbf{b}^\top\mathbf{A}^{-1}\mathbf{b}$, the constant terms cancel identically.

**Gaussian integral corollary:** Integrating $\exp\!\bigl(-\frac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{x}^\top\mathbf{b}\bigr)$ over $\mathbb{R}^D$ yields:
$$\int_{\mathbb{R}^D} \exp\!\left(-\frac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{x}^\top\mathbf{b}\right)\mathrm{d}\mathbf{x} = (2\pi)^{D/2} |\mathbf{A}|^{-1/2} \exp\!\left(\frac{1}{2}\mathbf{b}^\top\mathbf{A}^{-1}\mathbf{b}\right).$$

### 3. Schur Complement Block-Matrix Inverse (`E-P0-19` Fixed)

Consider a partitioned matrix $\mathbf{M} = \begin{bmatrix}\mathbf{E} & \mathbf{F}\\ \mathbf{G} & \mathbf{H}\end{bmatrix}$ with square invertible $\mathbf{H}$ and invertible **Schur complement** $\mathbf{M}/\mathbf{H} := \mathbf{E} - \mathbf{F}\mathbf{H}^{-1}\mathbf{G}$. We block-diagonalize $\mathbf{M}$ by eliminating $\mathbf{F}$ on the left and $\mathbf{G}$ on the right:

1. **Pre-multiply** by $\mathbf{L}_1 = \begin{bmatrix}\mathbf{I} & \mathbf{A}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}$:
   $$\begin{bmatrix}\mathbf{I} & \mathbf{A}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}\begin{bmatrix}\mathbf{E} & \mathbf{F}\\ \mathbf{G} & \mathbf{H}\end{bmatrix} = \begin{bmatrix}\mathbf{E}+\mathbf{A}\mathbf{G} & \mathbf{F}+\mathbf{A}\mathbf{H}\\ \mathbf{G} & \mathbf{H}\end{bmatrix}.$$
   Setting $\mathbf{F} + \mathbf{A}\mathbf{H} = \mathbf{0}$ yields $\mathbf{A} = -\mathbf{F}\mathbf{H}^{-1}$, giving
   $$\begin{bmatrix}\mathbf{I} & -\mathbf{F}\mathbf{H}^{-1}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}\begin{bmatrix}\mathbf{E} & \mathbf{F}\\ \mathbf{G} & \mathbf{H}\end{bmatrix} = \begin{bmatrix}\mathbf{E}-\mathbf{F}\mathbf{H}^{-1}\mathbf{G} & \mathbf{0}\\ \mathbf{G} & \mathbf{H}\end{bmatrix}.$$
2. **Post-multiply** by $\mathbf{R}_1 = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{B} & \mathbf{I}\end{bmatrix}$ *(note: `+HB`, fixing `mlphysical/01` Eq. 110 typo `G - HB`)*:
   $$\begin{bmatrix}\mathbf{E}-\mathbf{F}\mathbf{H}^{-1}\mathbf{G} & \mathbf{0}\\ \mathbf{G} & \mathbf{H}\end{bmatrix}\begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{B} & \mathbf{I}\end{bmatrix} = \begin{bmatrix}\mathbf{E}-\mathbf{F}\mathbf{H}^{-1}\mathbf{G} & \mathbf{0}\\ \mathbf{G}+\mathbf{H}\mathbf{B} & \mathbf{H}\end{bmatrix}.$$
   Setting $\mathbf{G} + \mathbf{H}\mathbf{B} = \mathbf{0}$ yields $\mathbf{B} = -\mathbf{H}^{-1}\mathbf{G}$, so *(fixing `mlphysical/01` Eq. 115 LHS `E + FH^{-1}G`)*:
   $$\underbrace{\begin{bmatrix}\mathbf{I} & -\mathbf{F}\mathbf{H}^{-1}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}}_{\mathbf{L}_1} \mathbf{M} \underbrace{\begin{bmatrix}\mathbf{I} & \mathbf{0}\\ -\mathbf{H}^{-1}\mathbf{G} & \mathbf{I}\end{bmatrix}}_{\mathbf{R}_1} = \underbrace{\begin{bmatrix}\mathbf{M}/\mathbf{H} & \mathbf{0}\\ \mathbf{0} & \mathbf{H}\end{bmatrix}}_{\mathbf{C}}.$$
3. **Invert** $\mathbf{L}_1\mathbf{M}\mathbf{R}_1 = \mathbf{C} \implies \mathbf{M}^{-1} = \mathbf{R}_1\mathbf{C}^{-1}\mathbf{L}_1$ *(fixing `mlphysical/01` Eq. 123 typo `-HG^{-1}` $\to$ `-H^{-1}G`)*:
   $$\mathbf{M}^{-1} = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ -\mathbf{H}^{-1}\mathbf{G} & \mathbf{I}\end{bmatrix}\begin{bmatrix}(\mathbf{M}/\mathbf{H})^{-1} & \mathbf{0}\\ \mathbf{0} & \mathbf{H}^{-1}\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{F}\mathbf{H}^{-1}\\ \mathbf{0} & \mathbf{I}\end{bmatrix} = \begin{bmatrix}(\mathbf{M}/\mathbf{H})^{-1} & -(\mathbf{M}/\mathbf{H})^{-1}\mathbf{F}\mathbf{H}^{-1}\\ -\mathbf{H}^{-1}\mathbf{G}(\mathbf{M}/\mathbf{H})^{-1} & \mathbf{H}^{-1} + \mathbf{H}^{-1}\mathbf{G}(\mathbf{M}/\mathbf{H})^{-1}\mathbf{F}\mathbf{H}^{-1}\end{bmatrix}.$$
   Symmetrically, when $\mathbf{E}$ is invertible and $\mathbf{M}/\mathbf{E} := \mathbf{H} - \mathbf{G}\mathbf{E}^{-1}\mathbf{F}$:
   $$\mathbf{M}^{-1} = \begin{bmatrix}\mathbf{E}^{-1} + \mathbf{E}^{-1}\mathbf{F}(\mathbf{M}/\mathbf{E})^{-1}\mathbf{G}\mathbf{E}^{-1} & -\mathbf{E}^{-1}\mathbf{F}(\mathbf{M}/\mathbf{E})^{-1}\\ -(\mathbf{M}/\mathbf{E})^{-1}\mathbf{G}\mathbf{E}^{-1} & (\mathbf{M}/\mathbf{E})^{-1}\end{bmatrix}.$$
4. **Block determinant identity:** Since $\det(\mathbf{L}_1) = \det(\mathbf{R}_1) = 1$,
   $$|\mathbf{M}| = |\mathbf{H}|\,|\mathbf{E} - \mathbf{F}\mathbf{H}^{-1}\mathbf{G}| = |\mathbf{E}|\,|\mathbf{H} - \mathbf{G}\mathbf{E}^{-1}\mathbf{F}|.$$

### 4. Matrix Inversion (Woodbury) & Matrix Determinant Lemmas

Equating the top-left blocks of the two forms of $\mathbf{M}^{-1}$ with $\mathbf{E} = \mathbf{A}$, $\mathbf{F} = \mathbf{U}$, $\mathbf{G} = -\mathbf{V}$, $\mathbf{H} = \mathbf{C}^{-1}$ (so $\mathbf{M}/\mathbf{H} = \mathbf{A} + \mathbf{U}\mathbf{C}\mathbf{V}$ and $\mathbf{M}/\mathbf{E} = \mathbf{C}^{-1} + \mathbf{V}\mathbf{A}^{-1}\mathbf{U}$) yields the **Woodbury Identity** (for invertible $\mathbf{A}\in\mathbb{R}^{P\times P}$, $\mathbf{C}\in\mathbb{R}^{N\times N}$, and $\mathbf{U}\in\mathbb{R}^{P\times N}$, $\mathbf{V}\in\mathbb{R}^{N\times P}$):
$$(\mathbf{A} + \mathbf{U}\mathbf{C}\mathbf{V})^{-1} = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{U}(\mathbf{C}^{-1} + \mathbf{V}\mathbf{A}^{-1}\mathbf{U})^{-1}\mathbf{V}\mathbf{A}^{-1}.$$
Equating the two block determinant formulas for the same $\mathbf{M}$ yields the **Matrix Determinant Lemma**:
$$|\mathbf{A} + \mathbf{U}\mathbf{C}\mathbf{V}| = |\mathbf{A}|\,|\mathbf{C}|\,|\mathbf{C}^{-1} + \mathbf{V}\mathbf{A}^{-1}\mathbf{U}|.$$

### 5. Leibniz Integral Rule (Differentiation Under the Integral Sign)

For a smooth integrand $f(x, t)$ with fixed finite limits $[a, b]$:
$$\frac{\mathrm{d}}{\mathrm{d}\alpha}\int_a^b f(x, \alpha)\,\mathrm{d}x = \int_a^b \frac{\partial f(x, \alpha)}{\partial \alpha}\,\mathrm{d}x.$$
This identity converts normalizing-constant derivatives directly into moments of exponential-family densities (used in §09.1 for the truncated exponential mean). For variable limits $[a(\alpha), b(\alpha)]$, add boundary terms $f(b(\alpha),\alpha)b'(\alpha) - f(a(\alpha),\alpha)a'(\alpha)$.

### Worked Example 9.0 — Gamma/Beta, Schur Inverse & Woodbury Check
1. **Special functions:** $\Gamma(4) = 3! = 6$, $\Gamma(3.5) = \frac{5}{2}\cdot\frac{3}{2}\cdot\frac{1}{2}\sqrt{\pi} \approx 3.323351$. Beta function: $B(3,5) = \frac{2!\,4!}{7!} = \frac{1}{105} \approx 0.00952381$. Multivariate Beta: $B(2,3,4) = \frac{1!\,2!\,3!}{8!} = \frac{12}{40320} \approx 0.00029762$.
2. **Schur block inverse:** Let
   $$\mathbf{E} = \begin{bmatrix}4 & 1\\ 1 & 3\end{bmatrix},\quad \mathbf{F} = \begin{bmatrix}1 & 0.5\\ 0 & 1\end{bmatrix},\quad \mathbf{G} = \mathbf{F}^\top,\quad \mathbf{H} = \begin{bmatrix}2 & 0.2\\ 0.2 & 1.5\end{bmatrix}.$$
   Then $|\mathbf{H}| = 2.96$, $\mathbf{M}/\mathbf{H} = \mathbf{E} - \mathbf{F}\mathbf{H}^{-1}\mathbf{G} \approx \begin{bmatrix}3.391892 & 0.729730\\ 0.729730 & 2.324324\end{bmatrix}$ with $|\mathbf{M}/\mathbf{H}| \approx 7.351351$. Check: $|\mathbf{H}|\,|\mathbf{M}/\mathbf{H}| = 2.96 \times 7.351351 = 21.76 = |\mathbf{M}|$. The top blocks of $\mathbf{M}^{-1}$ match direct inversion to max error $1.11\times 10^{-16}$:
   $$(\mathbf{M}/\mathbf{H})^{-1} \approx \begin{bmatrix}0.316176 & -0.099265\\ -0.099265 & 0.461397\end{bmatrix}, \quad -(\mathbf{M}/\mathbf{H})^{-1}\mathbf{F}\mathbf{H}^{-1} \approx \begin{bmatrix}-0.156250 & -0.018382\\ 0.078125 & -0.284926\end{bmatrix}.$$
3. **Woodbury & determinant lemma:** With $\mathbf{A} = \begin{bmatrix}2 & 0.3\\ 0.3 & 1.5\end{bmatrix}$, $\mathbf{U} = \begin{bmatrix}1 & 1 & 1\\ 0 & 1 & 2\end{bmatrix}$, $\mathbf{V} = \mathbf{U}^\top$, $\mathbf{C} = 4\mathbf{I}_3$, the Woodbury identity holds to max entrywise error $1.11\times 10^{-16}$ and the determinant lemma to $5.68\times 10^{-14}$. Completing the square for $\mathbf{b} = [1.2, -0.7]^\top$ at $\mathbf{x} = [0.5, 2.0]^\top$ agrees to $1.78\times 10^{-15}$.

---

## `09.1` Cox–Jaynes Foundations, Sequential Updating, Base-Rate Fallacy & Decision-Theory Point Estimates ($L_2/L_1/0\text{-}1$)

### 1. Cox–Jaynes Axioms & Bayes' Calculus

Probabilistic inference rests on two principles (`MLMI1/01`, `mphil-intro-module/intro_to_inference`):
1. **Quantification of uncertainty:** The principled answer to an inference problem is a **probability distribution** over all plausible values of the unknown quantity $\boldsymbol{\theta}$ given observed data $\mathcal{D}$, not a single ad-hoc guess.
2. **Consistency calculus:** Cox (1946) proved that any system assigning real-valued plausibilities that obeys logical consistency (multiple derivation paths must agree) is isomorphic to probability theory; Ramsey (1926) showed via Dutch-book arguments that violating these rules admits guaranteed-loss bets (see Jaynes, *Probability Theory: The Logic of Science*).

The entire calculus follows from the **sum** and **product** rules:
$$\text{Sum rule:}\quad p(\mathbf{y}) = \int p(\mathbf{y}, \mathbf{z})\,\mathrm{d}\mathbf{z} \;\; \Bigl(\text{or } P(\mathbf{y}) = \sum_{\mathbf{z}} P(\mathbf{y}, \mathbf{z})\Bigr),$$
$$\text{Product rule:}\quad p(\mathbf{y}, \mathbf{z}) = p(\mathbf{z})\,p(\mathbf{y}\mid\mathbf{z}) = p(\mathbf{y})\,p(\mathbf{z}\mid\mathbf{y}).$$
Dividing the product rule by $p(\mathcal{D}) > 0$ gives **Bayes' rule**:
$$\underbrace{p(\boldsymbol{\theta}\mid\mathcal{D})}_{\text{posterior}} = \frac{\overbrace{p(\boldsymbol{\theta})}^{\text{prior}}\,\overbrace{p(\mathcal{D}\mid\boldsymbol{\theta})}^{\text{likelihood}}}{\underbrace{p(\mathcal{D})}_{\text{evidence (marginal likelihood)}}} \propto p(\boldsymbol{\theta})\,p(\mathcal{D}\mid\boldsymbol{\theta}), \qquad p(\mathcal{D}) = \int p(\mathcal{D}\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})\,\mathrm{d}\boldsymbol{\theta}.$$

> **PMF vs. PDF caveat:** For discrete variables, $P(x=a_i) \in [0, 1]$ is a probability mass ($\sum_i P(x=a_i) = 1$). For continuous variables, $p(x) \ge 0$ is a probability **density** ($\int p(x)\,\mathrm{d}x = 1$), which may exceed $1$ on a narrow interval; only integrals $\int_a^b p(x)\,\mathrm{d}x$ represent probabilities. Notice also the standard ML overloading: $p(\mathbf{y})$ and $p(\mathbf{y}\mid\mathbf{z})$ denote *different functions* distinguished by their argument lists.

**Forward vs. inverse modelling:** The joint distribution $p(\boldsymbol{\theta}, \mathcal{D}) = p(\boldsymbol{\theta})\,p(\mathcal{D}\mid\boldsymbol{\theta})$ defines a **forward (generative) model** (sample $\boldsymbol{\theta}$, then generate $\mathcal{D}$). Bayes' rule performs **inverse modelling** (observe $\mathcal{D}$, infer $\boldsymbol{\theta}$).

**Equivalence of i.i.d. factorization:** For observations $\mathcal{D} = \{x_1, \ldots, x_N\}$ that are conditionally independent given $\boldsymbol{\theta}$, repeated application of the product rule yields by induction:
$$p(x_1,\ldots,x_N\mid\boldsymbol{\theta}) = \prod_{n=1}^N p(x_n\mid\boldsymbol{\theta}).$$
Notice that swapping order of data leaves the likelihood unchanged (**exchangeability**).

### 2. Sequential (Online) Bayesian Updating

Suppose data $x_1, \ldots, x_N$ arrive sequentially and are conditionally i.i.d. given $\boldsymbol{\theta}$. After $x_1$, $p(\boldsymbol{\theta}\mid x_1) \propto p(x_1\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})$. After $x_2$:
$$p(\boldsymbol{\theta}\mid x_1, x_2) \propto p(x_1\mid\boldsymbol{\theta})\,p(x_2\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}) \propto p(x_2\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid x_1).$$
By induction, for all $N \ge 2$ *(fixing `Maths-for-ML/statistics.tex` L596 typo `p(\theta|x_i)` $\to$ `p(x_i|\theta)`)*:
$$p(\boldsymbol{\theta}\mid x_{1:N}) \propto p(x_N\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid x_{1:N-1}) \propto p(\boldsymbol{\theta})\prod_{n=1}^N p(x_n\mid\boldsymbol{\theta}).$$
**Key principle:** *Yesterday's posterior is today's prior.* Online updating yields the **exact same posterior** as batch updating regardless of data ordering (up to floating-point rounding), and requires storing only the current posterior (or sufficient statistics), not the raw history.

### 3. Case Study: Truncated Exponential Radioactive Decay (`MLMI1/01`, `mphil`)

Unstable particles emitted from a source decay after distance $x$ with decay length $\lambda_{\mathrm{dec}} > 0$, but the detector only records events inside $(x_{\min}, x_{\max}) = (5, 50)$:
$$p(x\mid\lambda_{\mathrm{dec}}) = \frac{1}{Z(\lambda_{\mathrm{dec}})}\exp\!\left(-\frac{x}{\lambda_{\mathrm{dec}}}\right)\,\mathbb{I}(x_{\min} < x < x_{\max}).$$
Normalizing over $[x_{\min}, x_{\max}]$ *(correcting swapped limits in `MLMI1/01` and `radioactive_heuristic_methods.ipynb`)*:
$$Z(\lambda_{\mathrm{dec}}) = \int_{x_{\min}}^{x_{\max}} e^{-x/\lambda_{\mathrm{dec}}}\,\mathrm{d}x = \lambda_{\mathrm{dec}}\!\left(e^{-x_{\min}/\lambda_{\mathrm{dec}}} - e^{-x_{\max}/\lambda_{\mathrm{dec}}}\right).$$

**Heuristic Method 1 (log-histogram OLS):** Dividing the detector into bins of width $w$, the expected count in $[x-w/2, x+w/2]$ is $\mathbb{E}[C_x] = N\int_{x-w/2}^{x+w/2} p(x'\mid\lambda_{\mathrm{dec}})\,\mathrm{d}x' \approx \frac{Nw}{Z(\lambda_{\mathrm{dec}})}e^{-x/\lambda_{\mathrm{dec}}}$, so $\ln\mathbb{E}[C_x] \approx -\frac{x}{\lambda_{\mathrm{dec}}} + \text{const.}$ Fitting a line to $(x_{\text{mid}}, \ln C_x)$ gives $\hat{\lambda}_{\mathrm{dec}} = -1/\text{slope}$. Pitfalls: strong sensitivity to arbitrary bin count (drops empty bins), no uncertainty estimate, and unjustified Gaussian sum-of-squares loss on Poisson log-counts.

**Heuristic Method 2 (mean matching via Leibniz rule):** Set $\tau = 1/\lambda_{\mathrm{dec}}$. Differentiating under the integral sign *(correcting `MLMI1/01` line 91 where $-x$ leaked outside the integral)*:
$$\frac{\mathrm{d}Z}{\mathrm{d}\tau} = \int_{x_{\min}}^{x_{\max}} \frac{\partial}{\partial\tau}e^{-\tau x}\,\mathrm{d}x = -\int_{x_{\min}}^{x_{\max}} x e^{-\tau x}\,\mathrm{d}x = -Z\,\mathbb{E}[x\mid\lambda_{\mathrm{dec}}].$$
Hence:
$$\mu(\lambda_{\mathrm{dec}}) = -\frac{\mathrm{d}}{\mathrm{d}\tau}\ln Z = \frac{1}{\tau} + \frac{x_{\min} e^{-\tau x_{\min}} - x_{\max} e^{-\tau x_{\max}}}{e^{-\tau x_{\min}} - e^{-\tau x_{\max}}} = \lambda_{\mathrm{dec}} + \frac{x_{\min} e^{-x_{\min}/\lambda_{\mathrm{dec}}} - x_{\max} e^{-x_{\max}/\lambda_{\mathrm{dec}}}}{e^{-x_{\min}/\lambda_{\mathrm{dec}}} - e^{-x_{\max}/\lambda_{\mathrm{dec}}}}.$$
**Three limit sanity checks:**
1. $\lambda_{\mathrm{dec}} \to 0^+$: $e^{-x_{\max}/\lambda_{\mathrm{dec}}} \ll e^{-x_{\min}/\lambda_{\mathrm{dec}}}$, so $\mu \to 0 + x_{\min} = x_{\min}$ (all decays bunch at the near edge).
2. $\lambda_{\mathrm{dec}} \to \infty$ *(fixing `radioactive_heuristic_methods.ipynb` C10 typo repeating $\lambda \to 0$)*: let $\tau \to 0^+$. Expanding $e^{-\tau x} = 1 - \tau x + \frac{1}{2}\tau^2 x^2 - \cdots$ gives $\mu \to \frac{x_{\min} + x_{\max}}{2}$ (uniform over the detector; *fixing `MLMI1/01` & `mphil` typo $(x_{\max}-x_{\min})/2$*).
3. $x_{\min}=0, x_{\max}\to\infty$: $Z(\lambda_{\mathrm{dec}}) \to \lambda_{\mathrm{dec}}$ and $\mu \to \lambda_{\mathrm{dec}}$ (standard exponential).

Pitfalls of Method 2: fails if empirical $\hat{\mu} \ge (x_{\min}+x_{\max})/2$ (no finite root exists), gives no uncertainty, and does not justify why the mean is special.

**Full Bayesian solution:** For i.i.d. decays $\mathcal{D} = \{x_n\}_{n=1}^N$, the likelihood reveals why the mean was special — $(N, \sum_{n=1}^N x_n)$ are **sufficient statistics**:
$$p(\mathcal{D}\mid\lambda_{\mathrm{dec}}) = \frac{1}{Z(\lambda_{\mathrm{dec}})^N}\exp\!\left(-\frac{1}{\lambda_{\mathrm{dec}}}\sum_{n=1}^N x_n\right) = \frac{1}{Z(\lambda_{\mathrm{dec}})^N}\exp\!\left(-\frac{N\hat{\mu}}{\lambda_{\mathrm{dec}}}\right).$$
Notice that a single event $x=15$ rules out very small $\lambda_{\mathrm{dec}}$ (exponential penalty) but remains ambivalent toward large $\lambda_{\mathrm{dec}}$ (flat plateau because $p(x\mid\lambda_{\mathrm{dec}})\to 1/(x_{\max}-x_{\min})$). With a uniform prior $p(\lambda_{\mathrm{dec}}) = \mathcal{U}(\lambda_{\mathrm{dec}}\mid 0, \lambda_{\max})$, the posterior is evaluated on a dense 1D grid $\lambda_g$ with spacing $\Delta\lambda$:
$$p(\lambda_{\mathrm{dec}}\mid\mathcal{D}) \propto p(\lambda_{\mathrm{dec}})\,p(\mathcal{D}\mid\lambda_{\mathrm{dec}}), \qquad \sum_g p(\lambda_g\mid\mathcal{D})\,\Delta\lambda = 1.$$
- **MAP vs. MLE** *(fixing `E-P0-13` `arg min` $\to$ `arg max` in `MLMI1/01`)*:
  $$\hat{\lambda}_{\mathrm{MAP}} = \arg\max_{\lambda_{\mathrm{dec}} < \lambda_{\max}} \left[p(\lambda_{\mathrm{dec}})\,p(\mathcal{D}\mid\lambda_{\mathrm{dec}})\right], \qquad \hat{\lambda}_{\mathrm{ML}} = \arg\max_{\lambda_{\mathrm{dec}} > 0} p(\mathcal{D}\mid\lambda_{\mathrm{dec}}).$$
  Because the uniform prior is constant on $(0, \lambda_{\max})$, $\hat{\lambda}_{\mathrm{MAP}}$ equals $\hat{\lambda}_{\mathrm{ML}}$ whenever the mode lies inside $(0, \lambda_{\max})$ and recovers unconstrained MLE as $\lambda_{\max} \to \infty$. Note also: differentiating $\ln p(\mathcal{D}\mid\lambda_{\mathrm{dec}}) = -N\ln Z(\lambda_{\mathrm{dec}}) - \tau N\hat{\mu}$ w.r.t. $\tau$ gives $\mu(\hat{\lambda}_{\mathrm{ML}}) = \hat{\mu}$, proving why Method 2 (mean matching) happened to equal the MLE!
- **Monotonic transform invariance** *(correcting `radio_monotonic.txt`)*: For any **strictly increasing** differentiable $f$ ($f' > 0$), $\arg\max f(\mathcal{Q}(\theta)) = \arg\max \mathcal{Q}(\theta)$, and at the stationary point $\frac{\mathrm{d}^2 f(\mathcal{Q})}{\mathrm{d}\theta^2} = f'(\mathcal{Q})\mathcal{Q}''(\theta)$ shares the sign of $\mathcal{Q}''(\theta)$. (If $f$ is strictly decreasing, maxima flip to minima.)
- **Posterior predictive** (for a new event $x^\star \in (x_{\min}, x_{\max})$):
  $$p(x^\star\mid\mathcal{D}) = \int p(x^\star\mid\lambda_{\mathrm{dec}})\,p(\lambda_{\mathrm{dec}}\mid\mathcal{D})\,\mathrm{d}\lambda_{\mathrm{dec}},$$
  where $p(x^\star\mid\lambda_{\mathrm{dec}})$ **must** use the truncated normalizer $Z(\lambda_{\mathrm{dec}})$ (fixing `E-P0-08`). Averaging over the right-skewed posterior produces a less overconfident, flatter predictive than the plug-in MAP predictive $p(x^\star\mid\hat{\lambda}_{\mathrm{MAP}})$.

### 4. Base-Rate Fallacy & Bayesian Decision Theory (`mphil/medical_example.ipynb`, `MLMI1/01`)

**Medical diagnosis (base-rate fallacy):** Let $a \in \{0, 1\}$ denote disease status (prior prevalence $P(a=1) = 0.05$, $P(a=0) = 0.95$) and $b \in \{0, 1\}$ denote test outcome with sensitivity $P(b=1\mid a=1) = 0.95$ and specificity $P(b=0\mid a=0) = 0.95$ (so false-positive rate $P(b=1\mid a=0) = 0.05$). By Bayes' rule *(fixing `E-P0-13` `a=2` $\to$ `a=0` in `MLMI1/01`)*:
$$P(a=1\mid b=1) = \frac{P(b=1\mid a=1)P(a=1)}{P(b=1\mid a=1)P(a=1) + P(b=1\mid a=0)P(a=0)} = \frac{0.95 \times 0.05}{0.95 \times 0.05 + 0.05 \times 0.95} = \frac{0.0475}{0.0950} = 0.50.$$
Even with a 95%-accurate test, the low base rate (5%) causes false positives from the large healthy population ($0.05 \times 0.95 = 0.0475$) to exactly equal true positives ($0.95 \times 0.05 = 0.0475$).

**Separating inference from decision making:** Given an action $t \in \mathcal{T}$ and reward $R(a, t)$ (equivalently negative loss $-L(a, t)$), **Bayesian Decision Theory** selects the action maximizing posterior expected reward:
$$R(t\mid\mathcal{D}) = \mathbb{E}_{p(a\mid\mathcal{D})}[R(a, t)], \qquad t^\star = \arg\max_{t\in\mathcal{T}} R(t\mid\mathcal{D}).$$
The posterior $p(a\mid\mathcal{D})$ is computed **once** and reused for any utility matrix.

### 5. Decision-Theory Derivation of Point Estimators ($L_2$, $L_1$, $0\text{-}1$ Loss)

Given posterior $p(x\mid\mathcal{D})$ and loss $L(x, \hat{x})$, the **Bayesian risk** is $R_{\mathrm{loss}}(\hat{x}) = \int L(x, \hat{x})\,p(x\mid\mathcal{D})\,\mathrm{d}x$, and $\hat{x}_{\mathrm{Bayes}} = \arg\min_{\hat{x}} R_{\mathrm{loss}}(\hat{x})$.

1. **Squared loss $L_2(x, \hat{x}) = (\hat{x} - x)^2 \implies$ Posterior Mean:**
   Differentiating under the integral sign w.r.t. $\hat{x}$:
   $$\frac{\mathrm{d}}{\mathrm{d}\hat{x}}\int (\hat{x} - x)^2 p(x\mid\mathcal{D})\,\mathrm{d}x = 2\int (\hat{x} - x)\,p(x\mid\mathcal{D})\,\mathrm{d}x = 2\bigl(\hat{x} - \mathbb{E}[x\mid\mathcal{D}]\bigr) = 0.$$
   Since the second derivative is $2 > 0$, the unique global minimizer is $\hat{x}_{L_2} = \mathbb{E}[x\mid\mathcal{D}]$.
2. **Absolute loss $L_1(x, \hat{x}) = |\hat{x} - x| \implies$ Posterior Median:**
   Split the integral at $\hat{x}$ so the absolute value becomes smooth on each piece:
   $$R_{L_1}(\hat{x}) = \int_{-\infty}^{\hat{x}} (\hat{x} - x)\,p(x\mid\mathcal{D})\,\mathrm{d}x + \int_{\hat{x}}^{\infty} (x - \hat{x})\,p(x\mid\mathcal{D})\,\mathrm{d}x.$$
   Applying Leibniz's rule (both boundary evaluations vanish identically because $(\hat{x}-\hat{x}) = 0$):
   $$\frac{\mathrm{d}R_{L_1}}{\mathrm{d}\hat{x}} = \int_{-\infty}^{\hat{x}} p(x\mid\mathcal{D})\,\mathrm{d}x - \int_{\hat{x}}^{\infty} p(x\mid\mathcal{D})\,\mathrm{d}x = 0 \iff P(x \le \hat{x}\mid\mathcal{D}) = P(x \ge \hat{x}\mid\mathcal{D}) = \frac{1}{2}.$$
   Since $\frac{\mathrm{d}^2 R_{L_1}}{\mathrm{d}\hat{x}^2} = 2p(\hat{x}\mid\mathcal{D}) \ge 0$, $R_{L_1}$ is convex and minimized at the **posterior median**.
3. **$0\text{-}1$ loss $L_{0\text{-}1}(x, \hat{x}) = \mathbb{I}(x \neq \hat{x}) \implies$ MAP (Discrete) / Mode ($\varepsilon$-Ball Continuous):**
   - *Discrete:* $R_{0\text{-}1}(\hat{x}) = P(x \neq \hat{x}\mid\mathcal{D}) = 1 - P(x = \hat{x}\mid\mathcal{D})$, minimized at $\hat{x}_{\mathrm{MAP}} = \arg\max_x P(x\mid\mathcal{D})$.
   - *Continuous limit:* For narrow tolerance loss $L_\varepsilon(x, \hat{x}) = 1 - \mathbb{I}(|x - \hat{x}| \le \varepsilon)$, $R_\varepsilon(\hat{x}) = 1 - \int_{\hat{x}-\varepsilon}^{\hat{x}+\varepsilon} p(x\mid\mathcal{D})\,\mathrm{d}x \approx 1 - 2\varepsilon\,p(\hat{x}\mid\mathcal{D})$, minimized as $\varepsilon \to 0^+$ at the **posterior mode** $\hat{x}_{\mathrm{MAP}} = \arg\max_x p(x\mid\mathcal{D})$.

### Worked Example 9.1 — Radioactive Decay, Medical Decision & Skewed Point Estimates
1. **Radioactive decay (`radioactive.npy`, $N=10$, seed $0$, true $\lambda_{\mathrm{dec}}=20$, $(x_{\min}, x_{\max})=(5, 50)$):**
   The 10 observations are $(15.92, 25.12, 18.46, 15.74, 11.02, 20.76, 11.51, 44.47, 9.67, 31.38)$, giving sufficient statistics $N = 10$, $\sum x_n = 204.059584$, $\hat{\mu} = 20.405958$.
   - *Single-point likelihood at $x=15$:* $\lambda_{\mathrm{dec}}=5 \Rightarrow Z=1.839170,\, p=0.027070$; $\lambda_{\mathrm{dec}}=10 \Rightarrow Z=5.997927,\, p=0.037201$ (highest); $\lambda_{\mathrm{dec}}=20 \Rightarrow Z=13.934316,\, p=0.033900$.
   - *Mean-matching root (Leibniz / MLE):* $\mu(0.5) = 5.5000 \to 5$, $\mu(10^4) = 27.4831 \to 27.5$; bisection gives $\hat{\lambda}_{\mathrm{MM}} = 22.317316$.
   - *1D grid Bayes* ($\lambda \in [0.1, 100]$, $M=1000$, exact $\Delta\lambda = 99.9/999$): posterior mean $= 48.6869$, std $= 24.8144$, $\hat{\lambda}_{\mathrm{MAP}} = 22.3000$ (RMS around MAP $= 36.2219$).
   - *Posterior predictive ($M_x=200$, exact $\Delta x = 45/199$):* mean $= 23.1003$, **corrected** std $= 12.7356$ (vs. buggy `radioactive.ipynb` C25 omitting `dx`, which gave `26.7817`!). The plug-in MAP predictive has mean $= 20.4690$, std $= 11.8885$ (noticeably narrower/overconfident). At $\hat{\lambda}_{\mathrm{MAP}} = 22.3$, omitting truncation (`E-P0-08` C21 bug) yields integral $0.6975$ instead of $\approx 1.00$!
2. **Medical treatment reward matrix:** $\mathbf{R} = \begin{bmatrix}R(a=0,t=0) & R(a=0,t=1)\\ R(a=1,t=0) & R(a=1,t=1)\end{bmatrix} = \begin{bmatrix}10 & 7\\ 3 & 5\end{bmatrix}$. With $P(a=1\mid b=1) = P(a=0\mid b=1) = 0.50$:
   $$R(t=0) = 10(0.5) + 3(0.5) = 6.5000, \qquad R(t=1) = 7(0.5) + 5(0.5) = 6.0000.$$
   Optimal decision: **$t^\star = 0$ (do not treat)**.
3. **Comparing point estimates on a skewed posterior $\mathrm{Beta}(2, 5)$:**
   - $0\text{-}1$ loss (MAP / mode): $\frac{a-1}{a+b-2} = \frac{1}{5} = 0.200000$.
   - $L_1$ loss (median): $0.264450$ (numerical CDF root).
   - $L_2$ loss (mean): $\frac{a}{a+b} = \frac{2}{7} \approx 0.285714$.
   On right-skewed posteriors, $\text{mode} < \text{median} < \text{mean}$.

---

## `09.2` Conjugate Families: Beta–Bernoulli, Dirichlet–Multinomial, Normal–Normal, NIG & NIW

### Definition — Conjugacy & Exponential-Family Motivation

A prior family $\mathcal{P}$ is **conjugate** to a likelihood family $p(\mathcal{D}\mid\boldsymbol{\theta})$ if, for every prior $p(\boldsymbol{\theta}) \in \mathcal{P}$ and dataset $\mathcal{D}$, the posterior $p(\boldsymbol{\theta}\mid\mathcal{D}) \propto p(\mathcal{D}\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})$ also belongs to $\mathcal{P}$.

**Why conjugacy matters:**
1. The normalizing constant (evidence) $p(\mathcal{D})$ is obtained algebraically by matching the kernel form of $\mathcal{P}$ — no numerical quadrature required.
2. Sequential updates reduce to simple additive updates of fixed-dimensional hyperparameters (exponential-family **natural parameters** and **pseudo-counts**).
3. Marginal predictive integrals $p(x^\star\mid\mathcal{D})$ evaluate in closed form.

### 1. Beta–Bernoulli / Beta–Binomial (`Maths-for-ML` §3.6, `MLMI/4F13/04`, `mlphysical/01`)

- **Likelihood:** $x_1,\ldots,x_N \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(\pi)$ with $k = \sum_{n=1}^N x_n$ successes (sufficient statistic):
  $$p(x_{1:N}\mid\pi) = \pi^k (1-\pi)^{N-k}, \qquad \hat{\pi}_{\mathrm{ML}} = \frac{k}{N}.$$
- **Prior:** $\pi \sim \mathrm{Beta}(a_0, b_0)$ with $a_0, b_0 > 0$:
  $$p(\pi\mid a_0, b_0) = \frac{1}{B(a_0, b_0)}\pi^{a_0-1}(1-\pi)^{b_0-1} = \frac{\Gamma(a_0+b_0)}{\Gamma(a_0)\Gamma(b_0)}\pi^{a_0-1}(1-\pi)^{b_0-1}.$$
  *(Special case: $a_0 = b_0 = 1$ gives $\mathcal{U}(0, 1)$; note `Maths-for-ML` L574 omits $1/B(a_0,b_0)$.)*
- **Posterior:** Multiplying likelihood and prior:
  $$p(\pi\mid x_{1:N}) \propto \pi^{k + a_0 - 1}(1-\pi)^{N - k + b_0 - 1} \implies \pi\mid x_{1:N} \sim \mathrm{Beta}(a_N, b_N),$$
  where $a_N = a_0 + k$ and $b_N = b_0 + N - k$.
  - **Mean:** $\mathbb{E}[\pi\mid x_{1:N}] = \frac{a_N}{a_N+b_N} = \frac{a_0+k}{a_0+b_0+N}$ (convex combination of prior mean $\frac{a_0}{a_0+b_0}$ and MLE $\frac{k}{N}$).
  - **MAP** (for $a_N, b_N > 1$): $\hat{\pi}_{\mathrm{MAP}} = \frac{a_N - 1}{a_N + b_N - 2} = \frac{a_0 + k - 1}{a_0 + b_0 + N - 2}$.
- **Marginal likelihood (evidence):**
  $$p(x_{1:N}) = \int_0^1 p(x_{1:N}\mid\pi)\,p(\pi)\,\mathrm{d}\pi = \frac{B(a_N, b_N)}{B(a_0, b_0)} = \frac{\Gamma(a_0+b_0)}{\Gamma(a_0)\Gamma(b_0)}\cdot\frac{\Gamma(a_N)\Gamma(b_N)}{\Gamma(a_N+b_N)}.$$
  *(For Binomial count $k$ given $N$, multiply by $\binom{N}{k}$ to obtain the Beta–Binomial PMF.)*
- **Posterior predictive:**
  $$P(x^\star = 1\mid x_{1:N}) = \int_0^1 \pi\,\mathrm{Beta}(\pi\mid a_N, b_N)\,\mathrm{d}\pi = \mathbb{E}[\pi\mid x_{1:N}] = \frac{a_0 + k}{a_0 + b_0 + N}.$$
  With uniform prior ($a_0=b_0=1$), this gives **Laplace's rule of succession**: $\frac{k+1}{N+2}$ (never assigns zero probability to unseen events).

### 2. Dirichlet–Multinomial (`Maths-for-ML` §3.7, `MLMI/4F13/04`, `comp0137` Decks 03–04)

- **Likelihood:** $N$ independent categorical draws over $K$ categories with counts $\mathbf{c} = (c_1,\ldots,c_K)^\top$, $\sum_{k=1}^K c_k = N$:
  $$p(x_{1:N}\mid\boldsymbol{\pi}) = \prod_{k=1}^K \pi_k^{c_k}, \qquad P(\mathbf{c}\mid N,\boldsymbol{\pi}) = \frac{N!}{c_1!\cdots c_K!}\prod_{k=1}^K \pi_k^{c_k}, \qquad \hat{\pi}_{k,\mathrm{ML}} = \frac{c_k}{N}.$$
- **Prior:** $\boldsymbol{\pi} \sim \mathrm{Dir}(\boldsymbol{\alpha}_0)$ with $\alpha_{0,k} > 0$, $\alpha_{0,\mathrm{tot}} = \sum_{k=1}^K \alpha_{0,k}$:
  $$p(\boldsymbol{\pi}\mid\boldsymbol{\alpha}_0) = \frac{1}{B(\boldsymbol{\alpha}_0)}\prod_{k=1}^K \pi_k^{\alpha_{0,k}-1}, \qquad B(\boldsymbol{\alpha}_0) = \frac{\prod_{k=1}^K \Gamma(\alpha_{0,k})}{\Gamma(\alpha_{0,\mathrm{tot}})}.$$
  *Sampling note (`MLMI/4F13/04`):* Draw $g_k \stackrel{\text{ind.}}{\sim} \mathrm{Gamma}(\alpha_k, 1)$ and normalize $\pi_k = g_k / \sum_j g_j$.
- **Posterior** *(fixing `Maths-for-ML` L682 typo $\alpha'_i + x_i$ $\to$ $\alpha_i + x_i$ and `MLMI/4F13/04` C5 line 142 mean-for-concentration typo)*:
  $$p(\boldsymbol{\pi}\mid\mathbf{c}) \propto \prod_{k=1}^K \pi_k^{\alpha_{0,k} + c_k - 1} \implies \boldsymbol{\pi}\mid\mathbf{c} \sim \mathrm{Dir}(\boldsymbol{\alpha}_N), \qquad \alpha_{N,k} = \alpha_{0,k} + c_k.$$
  - **MAP** (via simplex Lagrange multiplier $\sum_k \pi_k = 1$, valid for $\alpha_{N,k} > 1$): $\hat{\pi}_{k,\mathrm{MAP}} = \frac{\alpha_{0,k} + c_k - 1}{\alpha_{0,\mathrm{tot}} + N - K}$.
- **Posterior predictive & marginal likelihood:**
  $$P(x^\star = k\mid\mathbf{c}) = \mathbb{E}[\pi_k\mid\mathbf{c}] = \frac{\alpha_{0,k} + c_k}{\alpha_{0,\mathrm{tot}} + N}, \qquad P(\mathbf{c}) = \frac{N!}{\prod_k c_k!}\frac{B(\boldsymbol{\alpha}_N)}{B(\boldsymbol{\alpha}_0)}.$$

> **Document modelling link (`MLMI/4F13/04`):** In bag-of-words text corpora, word frequencies follow **Zipf's Law** (frequency $\propto 1/\text{rank}$). Placing $\mathrm{Dir}(\boldsymbol{\alpha})$ over document-topic weights $\boldsymbol{\theta}_d$ and $\mathrm{Dir}(\boldsymbol{\gamma})$ over topic-word distributions $\boldsymbol{\beta}_k$ yields the **Mixture of Categoricals (MoC)** (one topic per document; note in `MLMI/4F13/04` C4 line 100 the word product is $\prod_{n=1}^{N_d}$, not $\sum_{n=1}^{N_d}$) and **Latent Dirichlet Allocation (LDA)** (one topic per word). Integrating out $\boldsymbol{\theta}_d$ analytically via the Dirichlet–Multinomial predictive yields the Pólya-urn ("rich-get-richer") conditional $P(z_n = k\mid\mathbf{z}_{-n},\boldsymbol{\alpha}) = \frac{\alpha_k + c_{-n,k}}{\sum_j(\alpha_j + c_{-n,j})}$, forming the core of collapsed Gibbs sampling (covered in **Ch. 13**).

### 3. Normal–Normal (Known Variance $\sigma_n^2$, 1D & $D$-D) (`Maths-for-ML` §3.7, `mlphysical/01`)

**Univariate case:** $x_1,\ldots,x_N \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma_n^2)$ with known variance $\sigma_n^2$ and prior $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$.
$$p(\mu\mid x_{1:N}) \propto \exp\!\left(-\frac{1}{2\sigma_n^2}\sum_{n=1}^N (x_n - \mu)^2 - \frac{1}{2\tau_0^2}(\mu - \mu_0)^2\right).$$
Collecting terms in $\mu^2$ and $\mu$ and completing the square yields $\mu\mid x_{1:N} \sim \mathcal{N}(\mu_N, \tau_N^2)$ with *(fixing `Maths-for-ML` L726/730/735 typos: normalizer is $(2\pi\tau_N^2)^{1/2}$, not $^{n/2}$ or $^{N/2}$, and $\tau_N^2 = (\cdots)^{-1}$, not $\tau_N$)*:
$$\tau_N^{-2} = \tau_0^{-2} + \frac{N}{\sigma_n^2}, \qquad \mu_N = \tau_N^2\!\left(\frac{\mu_0}{\tau_0^2} + \frac{N\bar{x}}{\sigma_n^2}\right) = \frac{\tau_0^{-2}}{\tau_0^{-2} + N\sigma_n^{-2}}\mu_0 + \frac{N\sigma_n^{-2}}{\tau_0^{-2} + N\sigma_n^{-2}}\bar{x}.$$
**Interpretations:** (i) **Precisions add** (each datum contributes precision $\sigma_n^{-2}$, so $\tau_N^2 < \min(\tau_0^2, \sigma_n^2/N)$); (ii) the posterior mean is a **precision-weighted convex combination** of prior mean $\mu_0$ and MLE $\bar{x}$; (iii) since the Gaussian is symmetric and unimodal, mean = median = MAP.
- **Posterior predictive:** Because $x^\star = \mu + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma_n^2)$ independent of $\mu\mid x_{1:N}$,
  $$p(x^\star\mid x_{1:N}) = \mathcal{N}\!\left(x^\star\mid \mu_N,\; \sigma_n^2 + \tau_N^2\right).$$
  The plug-in predictive $\mathcal{N}(\bar{x}, \sigma_n^2)$ omits the parameter-uncertainty term $\tau_N^2$.

**Multivariate case:** $\mathbf{x}_1,\ldots,\mathbf{x}_N \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ (known $\boldsymbol{\Sigma} \succ \mathbf{0}$), prior $\boldsymbol{\mu} \sim \mathcal{N}(\boldsymbol{\mu}_0, \mathbf{S}_0)$. By matrix completing the square, $\boldsymbol{\mu}\mid\mathbf{x}_{1:N} \sim \mathcal{N}(\boldsymbol{\mu}_N, \mathbf{S}_N)$ with:
$$\mathbf{S}_N^{-1} = \mathbf{S}_0^{-1} + N\boldsymbol{\Sigma}^{-1}, \qquad \boldsymbol{\mu}_N = \mathbf{S}_N\!\left(\mathbf{S}_0^{-1}\boldsymbol{\mu}_0 + N\boldsymbol{\Sigma}^{-1}\bar{\mathbf{x}}\right), \qquad p(\mathbf{x}^\star\mid\mathbf{x}_{1:N}) = \mathcal{N}(\boldsymbol{\mu}_N, \boldsymbol{\Sigma} + \mathbf{S}_N).$$

### 4. Normal–Inverse-Gamma (NIG) — Unknown Mean $\mu$ & Variance $\sigma^2$ (`comp0137` Decks 03–04; replaces `prac1_b/c` stubs)

When **both** $\mu$ and $\sigma^2 > 0$ are unknown for $x_1,\ldots,x_N \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$, the conjugate joint prior is the **Normal–Inverse-Gamma** distribution:
$$p(\mu, \sigma^2\mid m_0, \kappa_0, a_0, b_0) = \mathcal{N}\!\left(\mu\;\middle|\; m_0, \frac{\sigma^2}{\kappa_0}\right)\,\mathrm{Inv\text{-}Gamma}(\sigma^2\mid a_0, b_0)$$
$$= \frac{\sqrt{\kappa_0}}{\sqrt{2\pi}}\frac{b_0^{a_0}}{\Gamma(a_0)}\,(\sigma^2)^{-(a_0 + 3/2)}\exp\!\left(-\frac{2b_0 + \kappa_0(\mu - m_0)^2}{2\sigma^2}\right), \qquad \kappa_0, a_0, b_0 > 0,\; m_0 \in \mathbb{R}.$$
*(Mapping to Prince `comp0137`: $m_0 \leftrightarrow \delta$, $\kappa_0 \leftrightarrow \gamma$, $a_0 \leftrightarrow \alpha$, $b_0 \leftrightarrow \beta$. Intuitively, $\kappa_0$ is the pseudo-sample count for the mean and $2a_0$ for the variance.)*

**Derivation of conjugate posterior:** Write the likelihood in terms of sample mean $\bar{x} = \frac{1}{N}\sum_{n=1}^N x_n$ and sum of squared deviations $\mathrm{SSD} = \sum_{n=1}^N (x_n - \bar{x})^2$:
$$\sum_{n=1}^N (x_n - \mu)^2 = \mathrm{SSD} + N(\bar{x} - \mu)^2.$$
Multiplying likelihood and prior gives:
$$p(\mu, \sigma^2\mid x_{1:N}) \propto (\sigma^2)^{-(a_0 + N/2 + 3/2)}\exp\!\left(-\frac{2b_0 + \mathrm{SSD} + \kappa_0(\mu - m_0)^2 + N(\mu - \bar{x})^2}{2\sigma^2}\right).$$
Completing the square in $\mu$:
$$\kappa_0(\mu - m_0)^2 + N(\mu - \bar{x})^2 = (\kappa_0 + N)\!\left(\mu - \frac{\kappa_0 m_0 + N\bar{x}}{\kappa_0 + N}\right)^2 + \frac{\kappa_0 N}{\kappa_0 + N}(\bar{x} - m_0)^2.$$
Matching directly to the NIG form yields $\mu, \sigma^2\mid x_{1:N} \sim \mathrm{NIG}(m_N, \kappa_N, a_N, b_N)$:
$$\kappa_N = \kappa_0 + N, \qquad m_N = \frac{\kappa_0 m_0 + N\bar{x}}{\kappa_0 + N}, \qquad a_N = a_0 + \frac{N}{2}, \qquad b_N = b_0 + \frac{1}{2}\mathrm{SSD} + \frac{\kappa_0 N}{2(\kappa_0 + N)}(\bar{x} - m_0)^2.$$

**Exact joint MAP estimate:** Setting $\partial_\mu \ln p = 0$ and $\partial_{\sigma^2} \ln p = 0$ gives:
$$\hat{\mu}_{\mathrm{MAP}} = m_N, \qquad \hat{\sigma}^2_{\mathrm{MAP}} = \frac{b_N}{a_N + 3/2}.$$
*(Note: If you reparameterize the density from $p(\mu, \sigma^2)$ to $p(\mu, \sigma)$ via the Jacobian $|\mathrm{d}(\sigma^2)/\mathrm{d}\sigma| = 2\sigma$, the power of $\sigma$ shifts from $-(2a_N+3)$ to $-(2a_N+2)$, placing the mode in $(\mu, \sigma)$-space at $\hat{\sigma}^2_{\mathrm{MAP},\sigma} = b_N / (a_N + 1)$. Always state which parameterization you maximize!)*

**Exact marginal likelihood (evidence):** Taking the ratio of NIG normalizing constants times $(2\pi)^{-N/2}$:
$$p(x_{1:N}) = \frac{\Gamma(a_N)}{\Gamma(a_0)}\frac{b_0^{a_0}}{b_N^{a_N}}\sqrt{\frac{\kappa_0}{\kappa_N}}\,(2\pi)^{-N/2}.$$

**Derivation of Student-$t$ posterior predictive:** For a new point $x^\star$, write $p(x^\star\mid x_{1:N}) = \frac{p(x_{1:N}, x^\star)}{p(x_{1:N})}$ using the NIG evidence formula with one extra datum (starting from the posterior $(m_N, \kappa_N, a_N, b_N)$):
$$p(x^\star\mid x_{1:N}) = \frac{\Gamma(a_N + \tfrac{1}{2})}{\Gamma(a_N)}\frac{b_N^{a_N}}{\bigl(b_N + \frac{\kappa_N}{2(\kappa_N+1)}(x^\star - m_N)^2\bigr)^{a_N+1/2}}\sqrt{\frac{\kappa_N}{\kappa_N+1}}\,(2\pi)^{-1/2}.$$
Factoring $b_N^{a_N+1/2}$ out of the denominator and setting $\nu_N = 2a_N$ and $s_N^2 = \frac{b_N(\kappa_N + 1)}{a_N \kappa_N}$ gives:
$$p(x^\star\mid x_{1:N}) = \mathrm{St}\!\left(x^\star\;\middle|\; \nu_N = 2a_N,\; \mu = m_N,\; s_N^2 = \frac{b_N(\kappa_N+1)}{a_N\kappa_N}\right) = \frac{\Gamma\!\left(\frac{\nu_N+1}{2}\right)}{\Gamma\!\left(\frac{\nu_N}{2}\right)\sqrt{\nu_N\pi s_N^2}}\left(1 + \frac{(x^\star - m_N)^2}{\nu_N s_N^2}\right)^{-(\nu_N+1)/2}.$$
Because $\sigma^2$ is integrated out, predictive tails decay as a **power law** $|x^\star|^{-(\nu_N+1)}$ instead of Gaussian $e^{-x^2}$, properly penalizing small-$N$ overconfidence. For $\nu_N > 2$, $\mathrm{Var}[x^\star\mid x_{1:N}] = \frac{\nu_N}{\nu_N - 2}s_N^2$.

### 5. Normal–Inverse-Wishart (NIW) — Unknown Mean $\boldsymbol{\mu}$ & Covariance $\boldsymbol{\Sigma}$ (`comp0137` Deck 03)

For $D$-dimensional data $\mathbf{x}_1,\ldots,\mathbf{x}_N \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with both $\boldsymbol{\mu}\in\mathbb{R}^D$ and $\boldsymbol{\Sigma}\succ\mathbf{0}$ unknown, the conjugate prior is **Normal–Inverse-Wishart** $\mathrm{NIW}(\mathbf{m}_0, \kappa_0, \nu_0, \mathbf{S}_0)$ ($\kappa_0 > 0$, $\nu_0 > D - 1$, $\mathbf{S}_0 \succ \mathbf{0}$):
$$p(\boldsymbol{\mu}, \boldsymbol{\Sigma}) = \mathcal{N}\!\left(\boldsymbol{\mu}\;\middle|\; \mathbf{m}_0, \frac{1}{\kappa_0}\boldsymbol{\Sigma}\right)\,\mathrm{IW}(\boldsymbol{\Sigma}\mid\nu_0, \mathbf{S}_0),$$
$$\mathrm{IW}(\boldsymbol{\Sigma}\mid\nu_0, \mathbf{S}_0) = \frac{|\mathbf{S}_0|^{\nu_0/2}}{2^{\nu_0 D/2}\Gamma_D(\nu_0/2)}\,|\boldsymbol{\Sigma}|^{-(\nu_0+D+1)/2}\exp\!\left(-\frac{1}{2}\mathrm{tr}\!\left(\mathbf{S}_0\boldsymbol{\Sigma}^{-1}\right)\right).$$
*(Mapping to Prince `comp0137` Deck 03 Slide 16: $\mathbf{m}_0\leftrightarrow\boldsymbol{\delta}$, $\kappa_0\leftrightarrow\gamma$, $\nu_0\leftrightarrow\alpha$ [noting Slide 16's "Corrected, vs. book version" flag], $\mathbf{S}_0\leftrightarrow\boldsymbol{\Psi}$.)*

Let $\bar{\mathbf{x}} = \frac{1}{N}\sum_{n=1}^N \mathbf{x}_n$ and scatter matrix $\mathbf{S}_{\mathrm{data}} = \sum_{n=1}^N (\mathbf{x}_n - \bar{\mathbf{x}})(\mathbf{x}_n - \bar{\mathbf{x}})^\top$. Writing the log-likelihood trace and completing the square in $\boldsymbol{\mu}$ yields $\boldsymbol{\mu}, \boldsymbol{\Sigma}\mid\mathbf{x}_{1:N} \sim \mathrm{NIW}(\mathbf{m}_N, \kappa_N, \nu_N, \mathbf{S}_N)$:
$$\kappa_N = \kappa_0 + N, \qquad \nu_N = \nu_0 + N, \qquad \mathbf{m}_N = \frac{\kappa_0\mathbf{m}_0 + N\bar{\mathbf{x}}}{\kappa_N},$$
$$\mathbf{S}_N = \mathbf{S}_0 + \mathbf{S}_{\mathrm{data}} + \frac{\kappa_0 N}{\kappa_N}(\bar{\mathbf{x}} - \mathbf{m}_0)(\bar{\mathbf{x}} - \mathbf{m}_0)^\top.$$
**Posterior predictive:** A $D$-variate Student-$t$ distribution with $\nu_t = \nu_N - D + 1$ degrees of freedom:
$$p(\mathbf{x}^\star\mid\mathbf{x}_{1:N}) = \mathrm{St}_D\!\left(\mathbf{x}^\star\;\middle|\; \nu_t = \nu_N - D + 1,\; \boldsymbol{\mu} = \mathbf{m}_N,\; \boldsymbol{\Sigma}_t = \frac{\kappa_N + 1}{\kappa_N(\nu_N - D + 1)}\mathbf{S}_N\right).$$
Check at $D=1$: with $\nu_0 = 2a_0$ and $S_0 = 2b_0$, $\nu_t = 2a_N$ and $\Sigma_t = \frac{(\kappa_N+1)(2b_N)}{\kappa_N(2a_N)} = \frac{b_N(\kappa_N+1)}{a_N\kappa_N}$, recovering NIG exactly!

### Master Conjugacy Summary Table

| Likelihood | Unknown Param(s) | Conjugate Prior | Posterior Hyperparams | Posterior Predictive |
|---|---|---|---|---|
| $\mathrm{Bern}(\pi)$ | $\pi \in [0,1]$ | $\mathrm{Beta}(a_0, b_0)$ | $a_0 + k,\; b_0 + N - k$ | $\mathrm{Bern}\!\left(\frac{a_N}{a_N+b_N}\right)$ |
| $\mathrm{Cat}/\mathrm{Mult}(\boldsymbol{\pi})$ | $\boldsymbol{\pi} \in \Delta_{K-1}$ | $\mathrm{Dir}(\boldsymbol{\alpha}_0)$ | $\alpha_{0,k} + c_k$ | $\mathrm{Cat}\!\left(\frac{\alpha_{N,k}}{\sum_j \alpha_{N,j}}\right)$ |
| $\mathcal{N}(\mu, \sigma_n^2)$ | $\mu \in \mathbb{R}$ | $\mathcal{N}(\mu_0, \tau_0^2)$ | $\tau_N^2=(\tau_0^{-2}+N\sigma_n^{-2})^{-1}$, $\mu_N=\tau_N^2(\mu_0\tau_0^{-2}+N\bar{x}\sigma_n^{-2})$ | $\mathcal{N}(\mu_N, \sigma_n^2 + \tau_N^2)$ |
| $\mathcal{N}(\mu, \sigma^2)$ | $(\mu, \sigma^2)$ | $\mathrm{NIG}(m_0, \kappa_0, a_0, b_0)$ | $\kappa_N, m_N, a_N, b_N$ (above) | $\mathrm{St}(2a_N, m_N, \frac{b_N(\kappa_N+1)}{a_N\kappa_N})$ |
| $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | $(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | $\mathrm{NIW}(\mathbf{m}_0, \kappa_0, \nu_0, \mathbf{S}_0)$ | $\kappa_N, \nu_N, \mathbf{m}_N, \mathbf{S}_N$ (above) | $\mathrm{St}_D(\nu_N-D+1, \mathbf{m}_N, \frac{\kappa_N+1}{\kappa_N(\nu_N-D+1)}\mathbf{S}_N)$ |

### Worked Example 9.2 — All Five Conjugate Families (incl. Self-Contained NIG Exercise)
1. **Beta–Bernoulli:** Prior $\mathrm{Beta}(2,2)$, data $k=7$ successes in $N=10$ trials.
   - Posterior: $\mathrm{Beta}(9, 5)$. Mean / predictive $P(x^\star=1\mid\mathcal{D}) = 9/14 \approx 0.642857$; MAP $= 8/12 \approx 0.666667$; MLE $= 7/10 = 0.700000$.
   - Marginal likelihood (exact sequence): $\ln p(x_{1:10}) = \ln\frac{B(9,5)}{B(2,2)} \approx -6.977748\text{ nats}$ ($p = 0.00093240$).
2. **Dirichlet–Multinomial:** Prior $\mathrm{Dir}(1,1,1)$, observed counts $\mathbf{c} = (12, 5, 3)^\top$ ($N=20$).
   - Posterior: $\mathrm{Dir}(13, 6, 4)$. Predictive probabilities $= (13/23, 6/23, 4/23) \approx (0.565217, 0.260870, 0.173913)$; MAP $= (12/20, 5/20, 3/20) = (0.60, 0.25, 0.15)$ (equals MLE because $\boldsymbol{\alpha}_0 = \mathbf{1}$).
3. **Normal–Normal:** Known $\sigma_n^2 = 2$, prior $\mu \sim \mathcal{N}(0, 4)$, data $x_{1:5} = (1.0, 2.0, 3.0, 4.0, 2.5)$ ($\bar{x} = 2.5$).
   - $\tau_N^2 = (0.25 + 2.5)^{-1} = 4/11 \approx 0.363636$; $\mu_N = \frac{4}{11}(0 + 6.25) = 25/11 \approx 2.272727$; predictive variance $= 2 + 4/11 \approx 2.363636$.
4. **NIG (replaces `comp0137` `prac1_b`/`prac1_c` unimplemented stubs):** Prior $m_0 = 0, \kappa_0 = 1, a_0 = 1, b_0 = 1$; data $x_{1:5} = (1.2, 0.5, 2.1, 3.0, -0.3)$ ($N=5$, $\bar{x} = 1.3000$, $\mathrm{SSD} = 6.7400$).
   - *MLE:* $\hat{\mu}_{\mathrm{ML}} = 1.300000$, $\hat{\sigma}^2_{\mathrm{ML}} = 6.74/5 = 1.348000$ ($\hat{\sigma}_{\mathrm{ML}} = 1.161034$).
   - *Posterior $\mathrm{NIG}$:* $\kappa_N = 6$, $m_N = \frac{0 + 5(1.3)}{6} \approx 1.083333$, $a_N = 1 + 2.5 = 3.5$, $b_N = 1 + 3.37 + \frac{1\cdot 5}{12}(1.3)^2 = 4.37 + 0.704167 \approx 5.074167$.
   - *Joint MAP in $(\mu, \sigma^2)$:* $\hat{\mu}_{\mathrm{MAP}} = 1.083333$, $\hat{\sigma}^2_{\mathrm{MAP}} = \frac{5.074167}{3.5 + 1.5} \approx 1.014833$ ($\hat{\sigma} = 1.007389$; in $(\mu,\sigma)$ Jacobian coords, $\hat{\sigma}^2_{\mathrm{MAP},\sigma} = \frac{5.074167}{4.5} \approx 1.127593$).
   - *Exact log evidence:* $\ln p(x_{1:5}) \approx -9.974167\text{ nats}$ (verified against $\ln p(x_{1:5}\mid\mu,\sigma^2) + \ln p_{\mathrm{prior}} - \ln p_{\mathrm{post}}$ at arbitrary $(\mu,\sigma^2)$ to $<10^{-12}$).
   - *Student-$t$ predictive:* $\nu_N = 7$, $\text{loc} = 1.083333$, $s_N^2 = \frac{5.074167 \times 7}{3.5 \times 6} \approx 1.691389$ ($s_N = 1.300534$, predictive variance $= \frac{7}{5}s_N^2 \approx 2.367944$). At $x^\star = 2.0$, $\ln p(x^\star\mid x_{1:5}) \approx -1.491572\text{ nats}$ ($p = 0.225019$, matching exact evidence-ratio to $<10^{-12}$).
   - *Tail comparison at $x^\star = 6.0$:* $p_{\mathrm{Bayes}\text{-}t} = 3.458\times 10^{-3}$ vs. $p_{\mathrm{ML}} = 9.498\times 10^{-5}$ (**36× heavier!**) vs. $p_{\mathrm{MAP}} = 2.662\times 10^{-6}$ (**1,300× heavier!**).
5. **NIW ($D=2$):** Prior $\mathbf{m}_0 = \mathbf{0}, \kappa_0 = 1, \nu_0 = 4, \mathbf{S}_0 = \mathbf{I}_2$; 3 points $(1,2), (2,3), (3,2.5)$ give $\bar{\mathbf{x}} = [2, 2.5]^\top$, $\kappa_N = 4$, $\nu_N = 7$, $\mathbf{m}_N = [1.5, 1.875]^\top$, $\mathbf{S}_N = \begin{bmatrix}6.0 & 4.25\\ 4.25 & 6.1875\end{bmatrix}$. Predictive is $\mathrm{St}_2(\nu_t = 6, \mathbf{m}_N, \boldsymbol{\Sigma}_t)$ with $\boldsymbol{\Sigma}_t = \frac{5}{24}\mathbf{S}_N = \begin{bmatrix}1.25 & 0.885417\\ 0.885417 & 1.289062\end{bmatrix}$.

---

## `09.3` Multivariate Gaussian Identities (Whitening, Marginal, Conditional) & Bayesian Linear Regression Evidence

### 1. Canonical MVN, Independent Matrix Form & Whitening (`E-P0-19` Fixed)

For $\mathbf{x} \in \mathbb{R}^D$, mean $\boldsymbol{\mu} \in \mathbb{R}^D$, symmetric positive definite covariance $\boldsymbol{\Sigma} \in \mathbb{R}^{D\times D}$ ($\boldsymbol{\Sigma}\succ\mathbf{0}$), and precision matrix $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$:
$$\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu},\boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{D/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right).$$
*(Fixes `mlphysical/01` p. 16 Eq. 30 missing minus sign and $\boldsymbol{\Sigma}\in\mathbb{R}^D$ missing $\times D$.)*

**$N$ i.i.d. observations** stacked as **rows** in $\mathbf{X} \in \mathbb{R}^{N\times D}$ ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}_N\boldsymbol{\mu}^\top$) *(fixing `mlphysical/01` Eq. 46–47 missing minus, wrong $(2\pi)^{1/2}/(2\pi)^{N/2}$, and transpose orientation)*:
$$p(\mathbf{X}\mid\boldsymbol{\mu},\boldsymbol{\Sigma}) = \prod_{n=1}^N \mathcal{N}(\mathbf{x}_n\mid\boldsymbol{\mu},\boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{ND/2}|\boldsymbol{\Sigma}|^{N/2}}\exp\!\left(-\frac{1}{2}\mathrm{tr}\!\left(\tilde{\mathbf{X}}\boldsymbol{\Sigma}^{-1}\tilde{\mathbf{X}}^\top\right)\right).$$

**Spectral decomposition & whitening (`E-P0-19` Eq. 42–44 fixed):** Since $\boldsymbol{\Sigma}$ is real symmetric PD, $\boldsymbol{\Sigma} = \mathbf{U}\mathbf{D}\mathbf{U}^\top$ with orthogonal $\mathbf{U}$ ($\mathbf{U}^\top\mathbf{U} = \mathbf{I}_D$) and diagonal $\mathbf{D} = \mathrm{diag}(d_1,\ldots,d_D)$ ($d_i > 0$). Thus $\boldsymbol{\Sigma}^{-1} = \mathbf{U}\mathbf{D}^{-1}\mathbf{U}^\top = \mathbf{U}\mathbf{D}^{-1/2}\mathbf{D}^{-1/2}\mathbf{U}^\top$. By $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$:
$$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \bigl(\underbrace{\mathbf{D}^{-1/2}\mathbf{U}^\top(\mathbf{x}-\boldsymbol{\mu})}_{\mathbf{z}}\bigr)^\top\bigl(\mathbf{D}^{-1/2}\mathbf{U}^\top(\mathbf{x}-\boldsymbol{\mu})\bigr) = \|\mathbf{z}\|_2^2.$$
*(Notice the matrix order! `mlphysical/01` Eq. 42–44 reversed it as $\mathbf{U}^\top\mathbf{D}^{-1/2}(\mathbf{x}-\boldsymbol{\mu})$, which does **not** whiten $\boldsymbol{\Sigma}$.)* Verify:
- **View 1 (PCA whitening):** $\mathbf{z} = \mathbf{D}^{-1/2}\mathbf{U}^\top(\mathbf{x}-\boldsymbol{\mu}) \implies \mathrm{Cov}[\mathbf{z}] = \mathbf{D}^{-1/2}\mathbf{U}^\top(\mathbf{U}\mathbf{D}\mathbf{U}^\top)\mathbf{U}\mathbf{D}^{-1/2} = \mathbf{I}_D$ (uncorrelated, unit variance).
- **View 2 (Decorrelation only):** $\tilde{\mathbf{z}} = \mathbf{U}^\top(\mathbf{x}-\boldsymbol{\mu}) \implies \mathrm{Cov}[\tilde{\mathbf{z}}] = \mathbf{D}$ (uncorrelated, eigenvalues $d_i$).

### 2. Partitioned MVN: Marginal & Conditional Distributions (`E-P0-19` Fixed)

Partition $\mathbf{x} = \begin{bmatrix}\mathbf{x}_1\\ \mathbf{x}_2\end{bmatrix} \in \mathbb{R}^{D_1+D_2}$ with $\boldsymbol{\mu} = \begin{bmatrix}\boldsymbol{\mu}_1\\ \boldsymbol{\mu}_2\end{bmatrix}$, $\boldsymbol{\Sigma} = \begin{bmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12}\\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{bmatrix}$, and $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1} = \begin{bmatrix}\boldsymbol{\Lambda}_{11} & \boldsymbol{\Lambda}_{12}\\ \boldsymbol{\Lambda}_{21} & \boldsymbol{\Lambda}_{22}\end{bmatrix}$ ($\boldsymbol{\Sigma}_{21} = \boldsymbol{\Sigma}_{12}^\top$, $\boldsymbol{\Lambda}_{21} = \boldsymbol{\Lambda}_{12}^\top$).

**A. Marginal $p(\mathbf{x}_1) = \int p(\mathbf{x}_1, \mathbf{x}_2)\,\mathrm{d}\mathbf{x}_2$:**
Expand the joint exponent $E = -\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Lambda}(\mathbf{x}-\boldsymbol{\mu})$ and complete the square in $\mathbf{x}_2$ *(fixing `mlphysical/01` Eq. 66–70 typos $\Lambda_{12}\mu_1\to\Lambda_{21}\mu_1$ and $\Sigma_{11}\to\Lambda_{11}$)*:
$$E = \underbrace{-\frac{1}{2}(\mathbf{x}_2 - \tilde{\boldsymbol{\mu}}_2)^\top\boldsymbol{\Lambda}_{22}(\mathbf{x}_2 - \tilde{\boldsymbol{\mu}}_2)}_{E_1} \underbrace{-\frac{1}{2}(\mathbf{x}_1 - \boldsymbol{\mu}_1)^\top(\boldsymbol{\Lambda}_{11} - \boldsymbol{\Lambda}_{12}\boldsymbol{\Lambda}_{22}^{-1}\boldsymbol{\Lambda}_{21})(\mathbf{x}_1 - \boldsymbol{\mu}_1)}_{E_2},$$
where $\tilde{\boldsymbol{\mu}}_2 = \boldsymbol{\mu}_2 - \boldsymbol{\Lambda}_{22}^{-1}\boldsymbol{\Lambda}_{21}(\mathbf{x}_1 - \boldsymbol{\mu}_1)$. Integrating out $\mathbf{x}_2$ uses $\int e^{E_1}\,\mathrm{d}\mathbf{x}_2 = (2\pi)^{D_2/2}|\boldsymbol{\Lambda}_{22}|^{-1/2}$. Applying the §09.0 Schur identities to $\boldsymbol{\Sigma}$ and $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$ gives:
$$\boldsymbol{\Lambda}_{22}^{-1} = \boldsymbol{\Sigma}_{22} - \boldsymbol{\Sigma}_{21}\boldsymbol{\Sigma}_{11}^{-1}\boldsymbol{\Sigma}_{12}, \qquad \boldsymbol{\Sigma}_{11}^{-1} = \boldsymbol{\Lambda}_{11} - \boldsymbol{\Lambda}_{12}\boldsymbol{\Lambda}_{22}^{-1}\boldsymbol{\Lambda}_{21},$$
and $|\boldsymbol{\Lambda}_{22}^{-1}|^{-1/2}|\boldsymbol{\Sigma}|^{1/2} = |\boldsymbol{\Sigma}_{11}|^{1/2}$ *(fixing Eq. 83 stray `|` and Eq. 87 duplicate $\Lambda_{12}$)*. Therefore:
$$p(\mathbf{x}_1) = \mathcal{N}(\mathbf{x}_1\mid\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_{11}), \qquad p(\mathbf{x}_2) = \mathcal{N}(\mathbf{x}_2\mid\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_{22}).$$

**B. Conditional $p(\mathbf{x}_1\mid\mathbf{x}_2) = p(\mathbf{x}_1,\mathbf{x}_2)/p(\mathbf{x}_2)$:**
Using the §09.0 Schur inverse factorization with $\mathbf{S} := \boldsymbol{\Sigma}/\boldsymbol{\Sigma}_{22} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$ *(fixing `mlphysical/01` Eq. 96–97 signs and stray `^{-1}`)*:
$$\begin{bmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12}\\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{bmatrix}^{-1} = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ -\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21} & \mathbf{I}\end{bmatrix}\begin{bmatrix}\mathbf{S}^{-1} & \mathbf{0}\\ \mathbf{0} & \boldsymbol{\Sigma}_{22}^{-1}\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}.$$
Multiplying into the quadratic form directly decouples the exponent:
$$E = -\frac{1}{2}\Bigl(\mathbf{x}_1 - \bigl(\boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2)\bigr)\Bigr)^\top \mathbf{S}^{-1} \Bigl(\mathbf{x}_1 - \bigl(\boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2)\bigr)\Bigr) - \frac{1}{2}(\mathbf{x}_2 - \boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2).$$
Subtracting the marginal exponent of $p(\mathbf{x}_2)$ leaves *(fixing `mlphysical/01` Eq. 98/100/101 typo $\Sigma_{21}\to\Sigma_{12}$)*:
$$p(\mathbf{x}_1\mid\mathbf{x}_2) = \mathcal{N}\!\left(\mathbf{x}_1\;\middle|\; \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2),\; \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}\right).$$
Equivalently, in **precision form** (from $E_1$ above, swapping $1\leftrightarrow 2$):
$$p(\mathbf{x}_1\mid\mathbf{x}_2) = \mathcal{N}\!\left(\mathbf{x}_1\;\middle|\; \boldsymbol{\mu}_1 - \boldsymbol{\Lambda}_{11}^{-1}\boldsymbol{\Lambda}_{12}(\mathbf{x}_2 - \boldsymbol{\mu}_2),\; \boldsymbol{\Lambda}_{11}^{-1}\right).$$

**C. General Linear-Gaussian Bayes Rule:**
If $p(\mathbf{w}) = \mathcal{N}(\mathbf{m}_0, \mathbf{S}_0)$ and $p(\mathbf{y}\mid\mathbf{w}) = \mathcal{N}(\boldsymbol{\Phi}\mathbf{w} + \mathbf{b},\, \mathbf{R})$, then the joint distribution is Gaussian with $\mathrm{Cov}[\mathbf{w}, \mathbf{y}] = \mathbf{S}_0\boldsymbol{\Phi}^\top$ and marginal $\mathrm{Cov}[\mathbf{y}] = \boldsymbol{\Phi}\mathbf{S}_0\boldsymbol{\Phi}^\top + \mathbf{R}$:
$$\begin{aligned}
p(\mathbf{y}) &= \mathcal{N}\!\left(\mathbf{y}\;\middle|\; \boldsymbol{\Phi}\mathbf{m}_0 + \mathbf{b},\; \mathbf{R} + \boldsymbol{\Phi}\mathbf{S}_0\boldsymbol{\Phi}^\top\right),\\
p(\mathbf{w}\mid\mathbf{y}) &= \mathcal{N}\!\left(\mathbf{w}\;\middle|\; \mathbf{S}_N(\mathbf{S}_0^{-1}\mathbf{m}_0 + \boldsymbol{\Phi}^\top\mathbf{R}^{-1}(\mathbf{y}-\mathbf{b})),\; \mathbf{S}_N\right), \quad \mathbf{S}_N = \bigl(\mathbf{S}_0^{-1} + \boldsymbol{\Phi}^\top\mathbf{R}^{-1}\boldsymbol{\Phi}\bigr)^{-1}.
\end{aligned}$$

### 3. Bayesian Linear Regression (BLR) — Exact Posterior, Ridge Equivalence & Predictive (`E-P0-06` Fixed)

Define the linear-in-parameters model with design matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N\times P}$ (row $n$ is $\boldsymbol{\phi}(\mathbf{x}_n)^\top$), homoscedastic noise precision $\beta = \sigma_n^{-2}$, and Gaussian prior on weights:
$$p(\mathbf{w}) = \mathcal{N}(\mathbf{w}\mid\mathbf{m}_0, \mathbf{S}_0), \qquad p(\mathbf{y}\mid\mathbf{X}, \mathbf{w}) = \mathcal{N}(\mathbf{y}\mid\boldsymbol{\Phi}\mathbf{w}, \beta^{-1}\mathbf{I}_N).$$
*(Note: the input density $p(\mathbf{X})$ cancels in Bayes' rule because $\mathbf{X}$ does not depend on $\mathbf{w}$ — fixing `mphil` `regression_bayesian.ipynb` C3 eq. 101.)*

1. **Exact posterior** (special case of Linear-Gaussian Bayes with $\mathbf{R} = \beta^{-1}\mathbf{I}_N, \mathbf{b} = \mathbf{0}$):
   $$p(\mathbf{w}\mid\mathcal{D}) = \mathcal{N}(\mathbf{w}\mid\mathbf{m}_N, \mathbf{S}_N), \qquad \mathbf{S}_N = \bigl(\mathbf{S}_0^{-1} + \beta\boldsymbol{\Phi}^\top\boldsymbol{\Phi}\bigr)^{-1}, \qquad \mathbf{m}_N = \mathbf{S}_N\!\left(\mathbf{S}_0^{-1}\mathbf{m}_0 + \beta\boldsymbol{\Phi}^\top\mathbf{y}\right).$$
2. **MAP = Ridge regression** (`E-P0-06` fixed): For isotropic zero-mean prior $\mathbf{m}_0 = \mathbf{0}$, $\mathbf{S}_0 = \sigma_w^2\mathbf{I}_P$, the negative log posterior is proportional to $\|\mathbf{y} - \boldsymbol{\Phi}\mathbf{w}\|_2^2 + \frac{\sigma_n^2}{\sigma_w^2}\|\mathbf{w}\|_2^2$. Therefore:
   $$\hat{\mathbf{w}}_{\mathrm{MAP}} = \mathbf{m}_N = \bigl(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P\bigr)^{-1}\boldsymbol{\Phi}^\top\mathbf{y}, \qquad \lambda = \frac{\sigma_n^2}{\sigma_w^2}.$$
   *(Fixes `mphil` `regression_bayesian.ipynb` C4 eqs 219–222, which omitted `^{-1}` and inverted $\lambda = \sigma_w^2/\sigma_y^2$!)* As $\sigma_w^2 \to \infty$ ($\lambda \to 0$), MAP recovers OLS/MLE; as $\sigma_w^2 \to 0$ ($\lambda \to \infty$), weights shrink to $\mathbf{0}$.
3. **Posterior predictive distribution** (for a test input $\mathbf{x}_*$ with features $\boldsymbol{\phi}_* = \boldsymbol{\phi}(\mathbf{x}_*)$):
   Since $y_* = \boldsymbol{\phi}_*^\top\mathbf{w} + \epsilon_*$ with $\epsilon_*\sim\mathcal{N}(0, \sigma_n^2)$ independent of $\mathbf{w}\mid\mathcal{D}$, affine Gaussian closure (or Tower rule) gives:
   $$p(y_*\mid\mathbf{x}_*, \mathcal{D}) = \mathcal{N}\!\left(y_*\;\middle|\; \boldsymbol{\phi}_*^\top\mathbf{m}_N,\; \underbrace{\sigma_n^2}_{\text{aleatoric}} + \underbrace{\boldsymbol{\phi}_*^\top\mathbf{S}_N\boldsymbol{\phi}_*}_{\text{epistemic}}\right).$$
   *(Fixes `MLMI/4F13/01` line 152 stray $\mathbf{I}$ on scalar $\sigma_n^2$, and `mlphysical/01` Eq. 27 $y\to y_*$.)* The epistemic variance grows smoothly as $\mathbf{x}_*$ moves away from the training inputs ("balancing a ruler on your finger"), whereas plug-in predictions freeze it at zero.

### 4. Exact Log Marginal Likelihood (Evidence) of BLR (`MLMI/4F13/01`)

Integrating out $\mathbf{w}$ directly gives the **function-space marginal likelihood**:
$$p(\mathbf{y}\mid\mathbf{X}, \mathcal{M}) = \int p(\mathbf{y}\mid\mathbf{X}, \mathbf{w})\,p(\mathbf{w})\,\mathrm{d}\mathbf{w} = \mathcal{N}\!\left(\mathbf{y}\;\middle|\; \boldsymbol{\Phi}\mathbf{m}_0,\; \mathbf{K}_y\right), \qquad \mathbf{K}_y := \boldsymbol{\Phi}\mathbf{S}_0\boldsymbol{\Phi}^\top + \sigma_n^2\mathbf{I}_N.$$
Thus:
$$\ln p(\mathbf{y}\mid\mathbf{X}, \mathcal{M}) = -\frac{N}{2}\ln(2\pi) - \frac{1}{2}\ln|\mathbf{K}_y| - \frac{1}{2}(\mathbf{y} - \boldsymbol{\Phi}\mathbf{m}_0)^\top\mathbf{K}_y^{-1}(\mathbf{y} - \boldsymbol{\Phi}\mathbf{m}_0).$$
**Equivalent weight-space form** (for $\mathbf{m}_0 = \mathbf{0}$, $\mathbf{S}_0 = \sigma_w^2\mathbf{I}_P$; proved via the §09.0 Woodbury and Matrix Determinant Lemmas — advantageous when $P \ll N$):
$$\ln p(\mathbf{y}\mid\mathbf{X}, \mathcal{M}) = \frac{P}{2}\ln(\sigma_w^{-2}) + \frac{N}{2}\ln(\beta) - \underbrace{\left[\frac{\beta}{2}\|\mathbf{y} - \boldsymbol{\Phi}\mathbf{m}_N\|_2^2 + \frac{1}{2\sigma_w^2}\|\mathbf{m}_N\|_2^2\right]}_{\text{regularized data-fit term } E(\mathbf{m}_N)} - \frac{1}{2}\ln|\mathbf{S}_N^{-1}| - \frac{N}{2}\ln(2\pi).$$
This foreshadows **Gaussian Processes** (**Ch. 11**), where $\boldsymbol{\Phi}\mathbf{S}_0\boldsymbol{\Phi}^\top$ generalizes directly to any PSD kernel matrix $\mathbf{K}$.

### 5. Streaming $\mathcal{O}(1)$-Memory Sufficient Statistics (`mphil/regression_bayesian.ipynb` Q1a–1b)

The posterior depends on the data strictly through $N$, $\boldsymbol{\mu}_{\phi y}^{(N)} = \frac{1}{N}\boldsymbol{\Phi}^\top\mathbf{y} \in \mathbb{R}^P$, and $\boldsymbol{\Sigma}_{\phi\phi}^{(N)} = \frac{1}{N}\boldsymbol{\Phi}^\top\boldsymbol{\Phi} \in \mathbb{R}^{P\times P}$. As datum $(\mathbf{x}_N, y_N)$ arrives, update in $\mathcal{O}(P^2)$ time and $\mathcal{O}(P^2)$ memory (independent of $N$):
$$\boldsymbol{\mu}_{\phi y}^{(N)} = \frac{N-1}{N}\boldsymbol{\mu}_{\phi y}^{(N-1)} + \frac{1}{N}\boldsymbol{\phi}(\mathbf{x}_N)y_N, \qquad \boldsymbol{\Sigma}_{\phi\phi}^{(N)} = \frac{N-1}{N}\boldsymbol{\Sigma}_{\phi\phi}^{(N-1)} + \frac{1}{N}\boldsymbol{\phi}(\mathbf{x}_N)\boldsymbol{\phi}(\mathbf{x}_N)^\top.$$
Then $\mathbf{S}_N = (\mathbf{S}_0^{-1} + \beta N \boldsymbol{\Sigma}_{\phi\phi}^{(N)})^{-1}$ and $\mathbf{m}_N = \mathbf{S}_N(\mathbf{S}_0^{-1}\mathbf{m}_0 + \beta N \boldsymbol{\mu}_{\phi y}^{(N)})$.

### Worked Example 9.3 — Whitening Bug Check, MVN Conditional & BLR on `reg_lin`
1. **Whitening (`E-P0-19` check):** Let $\boldsymbol{\Sigma} = \begin{bmatrix}2 & 1\\ 1 & 2\end{bmatrix} = \mathbf{U}\mathbf{D}\mathbf{U}^\top$ with $\mathbf{D} = \mathrm{diag}(3, 1)$ and $\mathbf{U} = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1\\ 1 & -1\end{bmatrix}$.
   - Correct $\mathbf{W}_{\mathrm{ok}} = \mathbf{D}^{-1/2}\mathbf{U}^\top$: $\mathbf{W}_{\mathrm{ok}}\boldsymbol{\Sigma}\mathbf{W}_{\mathrm{ok}}^\top = \begin{bmatrix}1 & 0\\ 0 & 1\end{bmatrix}$.
   - Reversed $\mathbf{W}_{\mathrm{bad}} = \mathbf{U}^\top\mathbf{D}^{-1/2}$: $\mathbf{W}_{\mathrm{bad}}\boldsymbol{\Sigma}\mathbf{W}_{\mathrm{bad}}^\top \approx \begin{bmatrix}1.910684 & -0.666667\\ -0.666667 & 0.755983\end{bmatrix} \neq \mathbf{I}_2$.
2. **MVN conditional:** With $\boldsymbol{\mu} = [1, 2]^\top$ and $\boldsymbol{\Sigma}$ above, observing $x_2 = 3$ yields $\mu_{1\mid 2} = 1 + \frac{1}{2}(3 - 2) = 1.5000$ and $\sigma^2_{1\mid 2} = 2 - \frac{1}{2}(1) = 1.5000$.
3. **BLR on `reg_lin_{x,y}.npy`** ($N=10$, $\boldsymbol{\phi}(x) = [1, x]^\top$, $\sigma_w^2 = 1.0$, $\sigma_n^2 = 0.03$, so $\beta = 100/3$ and $\lambda = 0.03$):
   $$\mathbf{m}_N = \begin{bmatrix}0.329105\\ 1.097448\end{bmatrix}, \qquad \mathbf{S}_N = \begin{bmatrix}0.009420 & -0.020496\\ -0.020496 & 0.065339\end{bmatrix}.$$
   - In-data prediction ($x_* = 0.3$): mean $= 0.658339$, epistemic var $= 0.003003$, aleatoric var $= 0.030000$, total std $= 0.181668$.
   - Extrapolation ($x_* = 2.0$): mean $= 2.524002$, epistemic var $= 0.188793$ (**63× larger**), aleatoric var $= 0.030000$, total std $= 0.467753$.
   - Log marginal likelihood: function-space and weight-space formulas both give $\ln p(\mathbf{y}\mid\mathbf{X}, \mathcal{M}_1) = +1.237576\text{ nats}$ (agreement $1.82\times 10^{-14}$).
   - Streaming sufficient statistics match batch $(\mathbf{m}_N, \mathbf{S}_N)$ to $<10^{-12}$.

---

## `09.4` Model Comparison & Bayesian Occam's Razor ($3\times 3$ Binary Grid Evidence)

### 1. Hierarchical Bayes, Bayes Factors & Automatic Complexity Penalty

To compare candidate models $\mathcal{M}_1, \ldots, \mathcal{M}_L$ (different basis sets, functional forms, or parameter counts), apply Bayes' rule **one level up**:
$$P(\mathcal{M}_\ell\mid\mathcal{D}) = \frac{p(\mathcal{D}\mid\mathcal{M}_\ell)\,P(\mathcal{M}_\ell)}{\sum_{j=1}^L p(\mathcal{D}\mid\mathcal{M}_j)\,P(\mathcal{M}_j)}, \qquad p(\mathcal{D}\mid\mathcal{M}_\ell) = \int p(\mathcal{D}\mid\boldsymbol{\theta}_\ell, \mathcal{M}_\ell)\,p(\boldsymbol{\theta}_\ell\mid\mathcal{M}_\ell)\,\mathrm{d}\boldsymbol{\theta}_\ell.$$
The **Bayes factor** comparing $\mathcal{M}_i$ against $\mathcal{M}_j$ is the ratio of their evidences:
$$\mathrm{BF}_{ij}(\mathcal{D}) = \frac{p(\mathcal{D}\mid\mathcal{M}_i)}{p(\mathcal{D}\mid\mathcal{M}_j)} \implies \frac{P(\mathcal{M}_i\mid\mathcal{D})}{P(\mathcal{M}_j\mid\mathcal{D})} = \mathrm{BF}_{ij}(\mathcal{D})\,\frac{P(\mathcal{M}_i)}{P(\mathcal{M}_j)}.$$
Because $p(\mathcal{D}\mid\mathcal{M}_\ell)$ is a valid probability distribution over the data space $\mathcal{D}$, it **must conserve total mass**:
$$\sum_{\mathcal{D}} p(\mathcal{D}\mid\mathcal{M}_\ell) = 1 \qquad \Bigl(\text{or }\int p(\mathcal{D}\mid\mathcal{M}_\ell)\,\mathrm{d}\mathcal{D} = 1\Bigr).$$
- A **too-simple model** cannot represent the observed dataset, so $p(\mathcal{D}\mid\mathcal{M}_{\mathrm{simple}})$ is small.
- A **too-complex model** spreads its fixed unit mass thinly across vastly many possible datasets, so even if its *maximum* likelihood $p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_{\mathrm{ML}}, \mathcal{M}_{\mathrm{complex}})$ is high, its *average* likelihood (evidence) is penalized!
- Under a local Gaussian (Laplace) approximation around $\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}$ (formalized in **Ch. 12**),
  $$p(\mathcal{D}\mid\mathcal{M}) \approx \underbrace{p(\mathcal{D}\mid\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}, \mathcal{M})}_{\text{best-fit likelihood}} \times \underbrace{p(\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}\mid\mathcal{M})\,(2\pi)^{P/2}|\mathbf{H}_{\mathrm{MAP}}|^{-1/2}}_{\text{Occam factor } \approx \frac{\text{posterior volume}}{\text{prior volume}} < 1}.$$
**No free lunch caveat (`mlphysical/notes/02_evidence.pdf` p. 4):** Occam's Razor is *not* model-free — it depends on the prior $p(\boldsymbol{\theta}\mid\mathcal{M})$ defining which datasets count as "simple".

### 2. Murray & Ghahramani (2005) $3\times 3$ Binary Grid Experiment (`mlphysical/notes/02_evidence.pdf` Part I)

Let the input grid consist of $9$ points $\mathbf{x}_i = (x_{i1}, x_{i2})^\top \in \{-1, 0, +1\}^2$ and binary labels $y_i \in \{-1, +1\}$. There are exactly $2^9 = 512$ possible datasets $\mathcal{D}$, small enough to evaluate the evidence $p(\mathcal{D}\mid\mathcal{M}_k)$ over **every single dataset** and verify $\sum_{\mathcal{D}=1}^{512} p(\mathcal{D}\mid\mathcal{M}_k) = 1$!

Define four nested models with prior $\boldsymbol{\theta}_k \sim \mathcal{N}(\mathbf{0}, \sigma_p^2\mathbf{I}_k)$, $\sigma_p^2 = 10^3$ (and logistic likelihood $\sigma(z) = (1+e^{-z})^{-1}$):
$$\begin{aligned}
\mathcal{M}_0 &: \quad p(\mathcal{D}\mid\mathcal{M}_0) = \frac{1}{2^9} = \frac{1}{512} \approx 0.001953 \quad (0\text{ parameters, uniform}),\\
\mathcal{M}_1 &: \quad p(\mathcal{D}\mid\boldsymbol{\theta}_1, \mathcal{M}_1) = \prod_{i=1}^9 \frac{1}{1 + e^{-y_i \theta_1 x_{i1}}} \quad (1\text{ param: } x_1\text{ slope only}),\\
\mathcal{M}_2 &: \quad p(\mathcal{D}\mid\boldsymbol{\theta}_2, \mathcal{M}_2) = \prod_{i=1}^9 \frac{1}{1 + e^{-y_i(\theta_1 x_{i1} + \theta_2 x_{i2})}} \quad (2\text{ params: through-origin plane}),\\
\mathcal{M}_3 &: \quad p(\mathcal{D}\mid\boldsymbol{\theta}_3, \mathcal{M}_3) = \prod_{i=1}^9 \frac{1}{1 + e^{-y_i(\theta_1 x_{i1} + \theta_2 x_{i2} + \theta_3)}} \quad (3\text{ params: affine plane with bias}).
\end{aligned}$$

**Monte Carlo evidence estimator (log-sum-exp stabilized):** Drawing $S$ i.i.d. prior samples $\boldsymbol{\theta}^{(s)} \sim \mathcal{N}(\mathbf{0}, \sigma_p^2\mathbf{I}_3)$ and letting $\ell_s = \ln p(\mathcal{D}\mid\boldsymbol{\theta}^{(s)}, \mathcal{M}_k)$ and $\ell_{\max} = \max_s \ell_s$:
$$\hat{p}(\mathcal{D}\mid\mathcal{M}_k) = \frac{1}{S}\sum_{s=1}^S p(\mathcal{D}\mid\boldsymbol{\theta}^{(s)}, \mathcal{M}_k) = \exp\!\left(\ell_{\max} + \ln\!\left[\frac{1}{S}\sum_{s=1}^S e^{\ell_s - \ell_{\max}}\right]\right).$$
*(Note: `mlphysical/02_evidence.pdf` p. 8 crashes with `ValueError: too many values to unpack` on `[theta, theta_prior] = generate_parameters(...)` and omits `exp`/`np` imports on pp. 6–7; fixed in Lab `L11`.)*

### Worked Example 9.4 — Exact Normalization & Four Winning Patterns on the $3\times 3$ Grid

Using $S = 4{,}000$ draws (`seed=42`, $\sigma_p^2 = 10^3$), normalization holds to machine precision for every model:
- $\sum_{\mathcal{D}} \hat{p}(\mathcal{D}\mid\mathcal{M}_k) = 1.000000000000$ for all $k \in \{0, 1, 2, 3\}$.
- Number of datasets beating the uniform baseline $\mathcal{M}_0$ ($1/512$): $\mathcal{M}_1$: **16**; $\mathcal{M}_2$: **44**; $\mathcal{M}_3$: **58**.
- *Analytical sanity check for $\mathcal{M}_1$:* As $\sigma_p\to\infty$, the 3 points at $x_1 = 0$ always have probability $1/2$ each ($1/8$ total), while the remaining 6 points match either $\mathrm{sign}(x_1)$ or $-\mathrm{sign}(x_1)$ with probability $1/2$ each. Hence $\mathcal{M}_1$ places $1/16 = 0.062500$ on each of the 16 axis-aligned patterns (vs. MC max $= 0.059331$ at finite $\sigma_p = \sqrt{1000}$).

| Dataset Pattern $\mathcal{D}$ (flattened $x_1, x_2$ order) | $\hat{p}(\mathcal{D}\mid\mathcal{M}_0)$ | $\hat{p}(\mathcal{D}\mid\mathcal{M}_1)$ | $\hat{p}(\mathcal{D}\mid\mathcal{M}_2)$ | $\hat{p}(\mathcal{D}\mid\mathcal{M}_3)$ | Winner & Key Bayes Factors |
|---|---:|---:|---:|---:|---|
| **`P1` (`x_1 ≥ 0`):** `(-1,-1,-1, 1,1,1, 1,1,1)` | `0.001953` | **`0.059331`** | `0.002833` | `0.027682` | **$\mathcal{M}_1$** ($\mathrm{BF}_{10}=30.38$, $\mathrm{BF}_{12}=20.95$, $\mathrm{BF}_{13}=2.14$) |
| **`P2` (`x_1+2x_2 ≥ 0`):** `(-1,-1,1, -1,1,1, -1,1,1)` | `0.001953` | `0.000079` | **`0.054582`** | `0.011582` | **$\mathcal{M}_2$** ($\mathrm{BF}_{20}=27.95$, $\mathrm{BF}_{21}=689.11$, $\mathrm{BF}_{23}=4.71$) |
| **`P3` (all `+1`):** `(1,1,1, 1,1,1, 1,1,1)` | `0.001953` | `0.000053` | `1.33e-6` | **`0.102474`** | **$\mathcal{M}_3$** ($\mathrm{BF}_{30}=52.47$, $\mathrm{BF}_{31}=1940.7$, $\mathrm{BF}_{32}=77036.7$) |
| **`P4` (checkerboard):** `(1,-1,1, -1,1,-1, 1,-1,1)` | **`0.001953`** | `0.000053` | `1.33e-6` | `2.57e-9` | **$\mathcal{M}_0$** ($\mathrm{BF}_{01}=36.99$, $\mathrm{BF}_{02}=1468.3$, $\mathrm{BF}_{03}=759596.0$) |

**Interpretation:** Every single model wins on its own complexity class — even $\mathcal{M}_0$ beats all logistic models by factors of $37\text{–}7.6\times 10^5$ on the non-linearly-separable checkerboard `P4`! Notice also a subtle insight on `P1`: $\mathcal{M}_3$ actually beats $\mathcal{M}_2$ ($\mathrm{BF}_{32} = 9.77$) because `P1` labels all three $x_1 = 0$ points `+1`, forcing origin-constrained $\mathcal{M}_2$ into a narrow parameter wedge $\theta_1 > |\theta_2| > 0$, whereas $\mathcal{M}_3$ easily shifts the intercept $\theta_3 > 0$.

---

## Companion Lab `L11` — Grid Bayes, Conjugate Updating & Online Bayesian Linear Regression

> **Sources:** `mphil-intro-module/intro_to_inference/*`, `mphil-intro-module/regression/regression_bayesian*.ipynb`, `Maths-for-ML/tutorials/statistics.ipynb` (part 2), plus `mlphysical/notes/02_evidence.pdf` Part I check.  
> **Stack:** Python 3 (`numpy`, `scipy.stats`, `matplotlib`).  
> **Fixes applied:** `E-P0-06` (missing matrix inverse & inverted $\lambda = \sigma_n^2/\sigma_w^2$), `E-P0-08` (truncated $Z(\lambda_{\mathrm{dec}})$ in posterior sample curves & missing `* dx` in predictive std), `E-P0-19` (`generate_parameters` unpack bug & missing imports), exact `linspace` spacing `/(M-1)`.  
> **Verification status:** Syntax verified via `ast.parse` and `py_compile`. Third-party runtime execution is **`[RUNTIME UNVERIFIED — offline VM]`**.

### Milestone 1 — Truncated Exponential Grid Bayes & Predictive (`E-P0-08` Fixed)
- **Goal:** Load `radioactive.npy` (or reproduce deterministically via the inverse-transform rejection generator with `seed=0`, $\lambda_{\mathrm{dec}}=20$, $(5,50)$, $N=10$). Compute the 1D posterior on a grid `lambdas` of shape `(1000,)` over `[0.1, 100.0]`, draw 4 posterior samples **shared** across left/right plots using the **truncated** normalizer $Z(\lambda_{\mathrm{dec}})$, and evaluate the 2D `meshgrid` posterior predictive `(200, 1000)` with exact `dx` and `dlam`.
- **Hint:** Compute log-likelihood first (`log_lik = -x.sum() / lambdas - N * np.log(Z)`) and subtract `log_lik.max()` before `np.exp` to avoid underflow for large $N$.
- **Expected shapes & outputs:** `x: (10,)`, `lambdas: (1000,)`, `post: (1000,)`, `lik_grid: (200, 1000)`, `pred: (200,)`; `sum(post) * dlam ≈ 1.0`, `mean(lambda) ≈ 48.69`, `MAP ≈ 22.30`, `mean(x*) ≈ 23.10`, `std(x*) ≈ 12.74`.

```python
import numpy as np
import matplotlib.pyplot as plt


def truncated_exp_Z(lam: np.ndarray | float, x_min: float = 5.0, x_max: float = 50.0):
    """Exact normalizing constant Z(lam) on (x_min, x_max). [E-P0-08 fix]"""
    return lam * (np.exp(-x_min / lam) - np.exp(-x_max / lam))


def generate_radioactive(n: int = 10, lam_true: float = 20.0,
                         x_min: float = 5.0, x_max: float = 50.0, seed: int = 0) -> np.ndarray:
    """Synthetic fallback reproducing mphil-intro-module/intro_to_inference/radioactive.npy."""
    rng = np.random.default_rng(seed)  # note: legacy repo uses np.random.seed(0)
    xs = []
    while len(xs) < n:
        u = 1.0 - rng.random()
        cand = -lam_true * np.log(u)
        if x_min < cand < x_max:
            xs.append(cand)
    return np.asarray(xs, dtype=np.float64)


def milestone_1_grid_bayes(x: np.ndarray, x_min: float = 5.0, x_max: float = 50.0):
    lambdas = np.linspace(0.1, 100.0, 1000)                # shape (1000,)
    dlam = (lambdas[-1] - lambdas[0]) / (lambdas.size - 1)
    Z = truncated_exp_Z(lambdas, x_min, x_max)

    # Log-domain likelihood shifted for numerical stability
    log_lik = -x.sum() / lambdas - x.size * np.log(Z)
    log_unnorm = log_lik - log_lik.max()                   # uniform prior on [0.1, 100.0]
    post = np.exp(log_unnorm)
    post /= post.sum() * dlam                              # shape (1000,)

    lam_mean = (post * lambdas * dlam).sum()
    lam_std = np.sqrt((post * (lambdas - lam_mean) ** 2 * dlam).sum())
    lam_map = lambdas[np.argmax(post)]

    # 2D meshgrid posterior predictive (truncated Z! [E-P0-08])
    xs = np.linspace(x_min, x_max, 200)                    # shape (200,)
    dx = (xs[-1] - xs[0]) / (xs.size - 1)
    l_grid, x_grid = np.meshgrid(lambdas, xs)              # each (200, 1000)
    Z_grid = truncated_exp_Z(l_grid, x_min, x_max)
    lik_grid = np.exp(-x_grid / l_grid) / Z_grid
    pred = (lik_grid * post[None, :]).sum(axis=1) * dlam   # shape (200,)

    x_mean = (pred * xs * dx).sum()
    x_std = np.sqrt((pred * (xs - x_mean) ** 2 * dx).sum())  # [E-P0-08: * dx included]

    # Single consistent draw of 4 posterior samples for both panels
    rng = np.random.default_rng(42)
    lam_samples = rng.choice(lambdas, size=4, p=post / post.sum())
    sample_curves = np.array([
        np.exp(-xs / ls) / truncated_exp_Z(ls, x_min, x_max) for ls in lam_samples
    ])                                                     # shape (4, 200)
    return {
        "lambdas": lambdas, "dlam": dlam, "post": post,
        "lam_mean": lam_mean, "lam_std": lam_std, "lam_map": lam_map,
        "xs": xs, "dx": dx, "pred": pred, "x_mean": x_mean, "x_std": x_std,
        "lam_samples": lam_samples, "sample_curves": sample_curves,
    }
```

### Milestone 2 — Dirichlet 3-Simplex & Posterior Concentration ($N = 0 \ldots 10^5$)
- **Goal:** Map 3-simplex points $\boldsymbol{\pi} = (\pi_1, \pi_2, \pi_3)$ to equilateral-triangle barycentric 2D coordinates $(u, v) = (\pi_2 + \pi_3/2,\; \sqrt{3}\pi_3/2)$, evaluate `dirichlet.pdf`, and track posterior concentration $\mathrm{Dir}(\mathbf{1}_K + \mathbf{c})$ across $N \in \{0, 10, 100, 10^3, 10^4, 10^5\}$.
- **Hint:** Clip tiny negative rounding artifacts in `pi_3 = np.maximum(0.0, 1.0 - pi_1 - pi_2)` and restrict interior points strictly inside the simplex when evaluating singular priors.
- **Expected shapes & outputs:** Posterior mean $\boldsymbol{\alpha}_N / \sum \alpha_{N,k}$ converges to true $\boldsymbol{\theta}$ at rate $\mathcal{O}(N^{-1/2})$; max Dirichlet std shrinks monotonically with $N$.

```python
from scipy.stats import dirichlet


def milestone_2_dirichlet_concentration(k: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    alpha_true_gen = 10.0 * (np.arange(k) + 1.0)
    theta_true = rng.dirichlet(alpha_true_gen)             # shape (K,)

    sample_sizes = [0, 10, 100, 1000, 10000, 100000]
    results = {}
    for n in sample_sizes:
        counts = rng.multinomial(n, theta_true) if n > 0 else np.zeros(k, dtype=np.int64)
        alpha_post = np.ones(k) + counts                   # uniform Dir(1,...,1) prior
        post_mean = alpha_post / alpha_post.sum()
        a0 = alpha_post.sum()
        post_var = alpha_post * (a0 - alpha_post) / (a0 ** 2 * (a0 + 1.0))
        draws = rng.dirichlet(alpha_post, size=100)        # shape (100, K)
        results[n] = {
            "alpha_post": alpha_post, "post_mean": post_mean,
            "post_std": np.sqrt(post_var), "draws": draws,
        }
    return theta_true, results


def simplex_grid_2d(num: int = 121):
    """Barycentric coordinates for 3-simplex plotting (Maths-for-ML tutorial style)."""
    a, b = np.meshgrid(np.linspace(0.0, 1.0, num), np.linspace(0.0, 1.0, num))
    mask = (a + b) <= 1.0
    a, b = a[mask], b[mask]
    c = np.maximum(0.0, 1.0 - a - b)
    pts = np.vstack((a, b, c))                             # shape (3, M)
    u, v = b + 0.5 * c, 0.5 * np.sqrt(3.0) * c             # triangle coords
    return pts, u, v
```

### Milestone 3 — Exact Conjugate BLR, Streaming Updates & 2D Log-Contour Grid (`E-P0-06` Fixed)
- **Goal:** Implement batch conjugate BLR posterior, Ridge MAP check ($\lambda = \sigma_n^2/\sigma_w^2$), aleatoric + epistemic posterior predictive, exact log marginal likelihood, $\mathcal{O}(P^2)$ streaming sufficient-statistic updates, and a max-shifted $100\times 100$ 2D weight-space log-posterior grid.
- **Hint:** Use `np.linalg.solve` (or Cholesky) instead of `np.linalg.inv` in production; track `log_prior` on the grid with max-shifting solely for visualization (`np.exp(log_post - log_post.max())`).
- **Expected shapes & outputs:** `Phi: (N, P)`, `mN: (P,)`, `SN: (P, P)`, `pred_mean/var: (M,)`, `log_grid: (100, 100)`.

```python
def blr_batch_posterior(Phi: np.ndarray, y: np.ndarray,
                        sigma_w2: float = 1.0, sigma_n2: float = 0.03,
                        m0: np.ndarray | None = None):
    """Exact conjugate BLR posterior & Ridge check. [E-P0-06 fix]"""
    N, P = Phi.shape
    if m0 is None:
        m0 = np.zeros(P, dtype=np.float64)
    beta = 1.0 / sigma_n2
    S0_inv = (1.0 / sigma_w2) * np.eye(P, dtype=np.float64)
    SN_inv = S0_inv + beta * (Phi.T @ Phi)
    SN = np.linalg.solve(SN_inv, np.eye(P))
    mN = np.linalg.solve(SN_inv, S0_inv @ m0 + beta * (Phi.T @ y))

    # Exact Ridge equivalence when m0 = 0: lam = sigma_n^2 / sigma_w^2
    lam = sigma_n2 / sigma_w2
    w_ridge = np.linalg.solve(Phi.T @ Phi + lam * np.eye(P), Phi.T @ y)
    return mN, SN, w_ridge


def blr_predictive(Phi_star: np.ndarray, mN: np.ndarray, SN: np.ndarray, sigma_n2: float):
    mean = Phi_star @ mN                                   # shape (M,)
    epistemic = np.einsum("mi,ij,mj->m", Phi_star, SN, Phi_star)
    return mean, sigma_n2 + epistemic, epistemic


def blr_log_evidence(Phi: np.ndarray, y: np.ndarray, sigma_w2: float, sigma_n2: float) -> float:
    """Function-space log marginal likelihood ln p(y | X, M) in nats."""
    N = y.shape[0]
    Ky = sigma_w2 * (Phi @ Phi.T) + sigma_n2 * np.eye(N)
    L = np.linalg.cholesky(Ky)
    alpha = np.linalg.solve(L, y)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return float(-0.5 * (N * np.log(2.0 * np.pi) + logdet + alpha @ alpha))


class StreamingBLR:
    """O(P^2)-memory online sufficient-statistics updater (mphil Q1b)."""

    def __init__(self, P: int, sigma_w2: float = 1.0, sigma_n2: float = 0.03):
        self.P = P
        self.sigma_w2 = sigma_w2
        self.sigma_n2 = sigma_n2
        self.n = 0
        self.mu_phi_y = np.zeros(P, dtype=np.float64)
        self.Sigma_phi_phi = np.zeros((P, P), dtype=np.float64)

    def update(self, phi_n: np.ndarray, y_n: float) -> None:
        self.n += 1
        w_old = (self.n - 1) / self.n
        w_new = 1.0 / self.n
        self.mu_phi_y = w_old * self.mu_phi_y + w_new * (phi_n * y_n)
        self.Sigma_phi_phi = w_old * self.Sigma_phi_phi + w_new * np.outer(phi_n, phi_n)

    def posterior(self) -> tuple[np.ndarray, np.ndarray]:
        beta = 1.0 / self.sigma_n2
        S0_inv = (1.0 / self.sigma_w2) * np.eye(self.P)
        SN_inv = S0_inv + beta * self.n * self.Sigma_phi_phi
        SN = np.linalg.solve(SN_inv, np.eye(self.P))
        mN = np.linalg.solve(SN_inv, beta * self.n * self.mu_phi_y)
        return mN, SN


def log_contour_grid_2d(x_seq: np.ndarray, y_seq: np.ndarray,
                        sigma_w2: float = 1.0, sigma_n2: float = 0.03,
                        grid_lim: float = 2.0, n_grid: int = 100):
    """Returns sequential max-shifted normalized posteriors on (n_grid, n_grid)."""
    w0_rng = np.linspace(-grid_lim, grid_lim, n_grid)
    w1_rng = np.linspace(-grid_lim, grid_lim, n_grid)
    W0, W1 = np.meshgrid(w0_rng, w1_rng)                   # shape (100, 100)
    grid = np.stack([W0, W1], axis=-1)                     # shape (100, 100, 2)
    log_prior = -0.5 * np.sum(grid ** 2, axis=-1) / sigma_w2
    frames = []
    for n in range(len(x_seq)):
        phi = np.array([1.0, x_seq[n]])                    # intercept, slope
        pred = grid @ phi                                  # shape (100, 100)
        log_lik = -0.5 * ((y_seq[n] - pred) ** 2) / sigma_n2
        log_post = log_prior + log_lik
        frames.append(np.exp(log_post - log_post.max()))
        log_prior = log_post.copy()
    return w0_rng, w1_rng, frames
```

### Verification & `SOLUTIONS` Check (`L11`) *(run after completing Milestones 1–3; `[RUNTIME UNVERIFIED — offline VM]`)*

```python
def verify_lab_11():
    # Milestone 1 checks
    x_rad = generate_radioactive(seed=0)
    m1 = milestone_1_grid_bayes(x_rad)
    assert np.isclose(m1["post"].sum() * m1["dlam"], 1.0, atol=1e-10)
    assert np.isclose(m1["pred"].sum() * m1["dx"], 1.0, atol=1e-2)
    assert 10.0 < m1["x_std"] < 16.0, "Check *dx in predictive std (E-P0-08)!"

    # Milestone 2 checks
    theta_true, res = milestone_2_dirichlet_concentration(k=5, seed=42)
    assert np.allclose(res[100000]["post_mean"], theta_true, atol=0.02)
    assert res[100000]["post_std"].max() < res[10]["post_std"].max()

    # Milestone 3 checks: batch vs streaming & Ridge equivalence
    rng = np.random.default_rng(7)
    x_lin = rng.uniform(0.0, 1.0, size=20)
    y_lin = 0.3 + 1.2 * x_lin + rng.normal(0.0, np.sqrt(0.03), size=20)
    Phi = np.column_stack([np.ones_like(x_lin), x_lin])
    mN_b, SN_b, w_ridge = blr_batch_posterior(Phi, y_lin, sigma_w2=1.0, sigma_n2=0.03)
    np.testing.assert_allclose(mN_b, w_ridge, rtol=1e-10, atol=1e-10)

    stream = StreamingBLR(P=2, sigma_w2=1.0, sigma_n2=0.03)
    for row, yn in zip(Phi, y_lin):
        stream.update(row, float(yn))
    mN_s, SN_s = stream.posterior()
    np.testing.assert_allclose(mN_s, mN_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(SN_s, SN_b, rtol=1e-12, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(SN_b) > 0.0)
    print("All L11 verification checks PASSED.")
```

*(Bonus snippet — bug-free `mlphysical/02_evidence.pdf` Part I MC evidence evaluator:)*
```python
def grid_evidence_mc(n_samples: int = 4000, sigma_p: float = 10.0 ** 1.5, seed: int = 42):
    import itertools
    rng = np.random.default_rng(seed)
    X = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.float64)
    all_Y = np.array(list(itertools.product((-1.0, 1.0), repeat=9)), dtype=np.float64)  # (512, 9)
    thetas = rng.normal(0.0, sigma_p, size=(n_samples, 3))                              # (S, 3)

    ev = np.zeros((4, 512), dtype=np.float64)
    ev[0] = 1.0 / 512.0
    for k, feats in [(1, X[:, [0]]), (2, X[:, [0, 1]]), (3, np.column_stack([X, np.ones(9)]))]:
        logits = thetas[:, :k] @ feats.T                                                # (S, 9)
        for idx, y in enumerate(all_Y):
            ll = -np.logaddexp(0.0, -y[None, :] * logits).sum(axis=1)                   # (S,)
            m = ll.max()
            ev[k, idx] = np.exp(m + np.log(np.mean(np.exp(ll - m))))
    assert np.allclose(ev.sum(axis=1), 1.0, atol=1e-10)
    return ev
```

---

## `09.Q` End-of-Chapter Exercises & Worked Solutions

> **Watch Out! — Top 6 Exam & Implementation Pitfalls in `M09`**
> 1. **Precision vs. variance confusion:** Never mix $\beta = \sigma_n^{-2}$ with $\sigma_n^2$, and never invert the Ridge penalty: $\lambda = \sigma_n^2/\sigma_w^2$ (NOT $\sigma_w^2/\sigma_n^2$, `E-P0-06`).
> 2. **Truncated normalizing constants & quadrature `dx`:** Every truncated distribution keeps its own $Z(\lambda_{\mathrm{dec}})$ inside posterior sampling *and* predictive integrals; every Riemann expectation/variance multiplies by `dx` (`E-P0-08`).
> 3. **Whitening matrix order:** Always $\mathbf{D}^{-1/2}\mathbf{U}^\top(\mathbf{x}-\boldsymbol{\mu})$, NOT $\mathbf{U}^\top\mathbf{D}^{-1/2}(\mathbf{x}-\boldsymbol{\mu})$ (`E-P0-19`).
> 4. **Gaussian conditional cross-block:** Mean shift is $\boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2)$, NOT $\boldsymbol{\Sigma}_{21}$ (`E-P0-19`).
> 5. **Base-rate fallacy & asymmetric decisions:** A 95%-accurate test does *not* imply $P(\text{disease}\mid +) = 0.95$; always apply Bayes' rule and separate posterior inference from utility optimization.
> 6. **NIG MAP parameterization:** Joint mode in $(\mu, \sigma^2)$ is $b_N/(a_N + 3/2)$, whereas in $(\mu, \sigma)$ (with Jacobian $2\sigma$) it is $\sqrt{b_N/(a_N + 1)}$.

### Q1 *(Noisy Gaussian Depth Sensor — `mphil/radioactive.ipynb` Q1)*
A sensor measures unknown distance $d$ with prior $p(d) = \mathcal{N}(d\mid 0, 1)$ and likelihood $p(y\mid d, \sigma_n^2) = \mathcal{N}(y\mid d, \sigma_n^2)$.
(a) Derive $p(d\mid y, \sigma_n^2)$.
(b) Evaluate numerically for $y = 3.0$, $\sigma_n^2 = 0.5$.
(c) Describe the limit $\sigma_n^2 \to \infty$.

**Worked Answer:**
(a) Multiplying prior and likelihood and completing the square in $d$:
$$p(d\mid y, \sigma_n^2) \propto \exp\!\left(-\frac{d^2}{2} - \frac{(y-d)^2}{2\sigma_n^2}\right) \propto \exp\!\left(-\frac{1}{2}\left(1 + \frac{1}{\sigma_n^2}\right)d^2 + \frac{y}{\sigma_n^2}d\right).$$
Hence $p(d\mid y, \sigma_n^2) = \mathcal{N}(d\mid \mu_d, \sigma_d^2)$ with $\sigma_d^2 = \left(1 + \sigma_n^{-2}\right)^{-1} = \frac{\sigma_n^2}{1 + \sigma_n^2}$ and $\mu_d = \sigma_d^2\frac{y}{\sigma_n^2} = \frac{y}{1 + \sigma_n^2}$.
(b) $\mu_d = \frac{3.0}{1.5} = 2.000000$, $\sigma_d^2 = \frac{0.5}{1.5} = \frac{1}{3} \approx 0.333333$.
(c) As $\sigma_n^2 \to \infty$ (useless sensor), $\mu_d \to 0$ and $\sigma_d^2 \to 1$: the posterior reverts cleanly to the prior $\mathcal{N}(0, 1)$.

### Q2 *(Biased Coin & Pseudo-Counts — `mphil/radioactive.ipynb` Q2)*
We observe $x_{1:9} = \{0,1,1,0,1,1,1,1,0\}$ ($k=6$ heads, $N=9$) with Bernoulli likelihood and prior $p(\pi\mid n_0, N_0) = \frac{1}{Z(n_0, N_0)}\pi^{n_0}(1-\pi)^{N_0 - n_0}$.
(a) Find the posterior $p(\pi\mid x_{1:9}, n_0, N_0)$, MAP estimate, and posterior mean.
(b) Interpret $n_0, N_0$, and state when MAP = MLE.
(c) Evaluate numerically for $(n_0, N_0) \in \{(0,0), (2,4), (5,10)\}$.

**Worked Answer:**
(a) Recognizing $p(\pi) = \mathrm{Beta}(\pi\mid n_0+1,\, N_0-n_0+1)$, the posterior is $\mathrm{Beta}(\pi\mid k+n_0+1,\, N-k+N_0-n_0+1)$ with $Z = B(n_0+1, N_0-n_0+1)$.
Setting $\frac{\mathrm{d}}{\mathrm{d}\pi}\bigl[(k+n_0)\ln\pi + (N-k+N_0-n_0)\ln(1-\pi)\bigr] = 0$ yields:
$$\hat{\pi}_{\mathrm{MAP}} = \frac{k + n_0}{N + N_0}, \qquad \mathbb{E}[\pi\mid x_{1:9}] = \frac{k + n_0 + 1}{N + N_0 + 2}.$$
(b) $n_0$ and $N_0$ act as **pseudo-counts** from a hypothetical prior experiment of $N_0$ tosses yielding $n_0$ heads. When $n_0 = N_0 = 0$ (uniform prior $\mathrm{Beta}(1,1)$), $\hat{\pi}_{\mathrm{MAP}} = k/N = \hat{\pi}_{\mathrm{ML}}$.
(c) With $k=6, N=9$ ($\hat{\pi}_{\mathrm{ML}} = 2/3 \approx 0.666667$):
- $(0, 0)$: MAP $= 0.666667$, mean $= 7/11 \approx 0.636364$.
- $(2, 4)$: MAP $= 8/13 \approx 0.615385$, mean $= 9/15 = 0.600000$.
- $(5, 10)$: MAP $= 11/19 \approx 0.578947$, mean $= 12/21 \approx 0.571429$.

### Q3 *(4-Door Monty Hall — `mphil/radioactive.ipynb` Q3)*
There are 4 doors ($1,2,3,4$). You pick door 1. The host opens door 4 (guaranteed not to hold the prize, choosing uniformly among empty doors other than yours). Use Bayes' rule to find $P(c=k\mid h=4)$ for $k=1,2,3,4$ and decide whether to stick or switch.

**Worked Answer:**
Uniform prior $P(c=k) = \frac{1}{4}$ for $k=1,2,3,4$. Host likelihoods $P(h=4\mid c=k)$:
- If $c=1$, host picks uniformly from $\{2,3,4\} \implies P(h=4\mid c=1) = \frac{1}{3}$.
- If $c=2$, host picks uniformly from $\{3,4\} \implies P(h=4\mid c=2) = \frac{1}{2}$.
- If $c=3$, host picks uniformly from $\{2,4\} \implies P(h=4\mid c=3) = \frac{1}{2}$.
- If $c=4$, host cannot open door 4 $\implies P(h=4\mid c=4) = 0$.

Evidence: $P(h=4) = \frac{1}{4}\bigl(\frac{1}{3} + \frac{1}{2} + \frac{1}{2} + 0\bigr) = \frac{1}{3}$. Posteriors:
$$P(c=1\mid h=4) = \frac{1/12}{1/3} = \frac{1}{4} = 0.250, \qquad P(c=2\mid h=4) = P(c=3\mid h=4) = \frac{1/8}{1/3} = \frac{3}{8} = 0.375, \qquad P(c=4\mid h=4) = 0.$$
**Decision:** **Switch** to door 2 or door 3 (raises win probability from $25\%$ to $37.5\%$, a $1.5\times$ gain).

### Q4 *(Optimal Bayes Estimators Under $L_2$ and $L_1$ — `mphil/medical_example.ipynb` Q1)*
Given a posterior $p(x\mid y)$ with finite mean and variance, show that $R(\hat{x}, x) = -(\hat{x}-x)^2$ is maximized at the posterior mean and $R(\hat{x}, x) = -|\hat{x}-x|$ at the posterior median. State when they coincide.

**Worked Answer:**
Maximizing $\mathbb{E}[R(\hat{x}, x)\mid y]$ is equivalent to minimizing $\mathbb{E}[L(\hat{x}, x)\mid y]$ with $L = -R$:
- For $L_2$: $\frac{\mathrm{d}}{\mathrm{d}\hat{x}}\mathbb{E}[(\hat{x}-x)^2\mid y] = 2(\hat{x}-\mathbb{E}[x\mid y]) = 0$ with second derivative $2 > 0 \implies \hat{x}^\star = \mathbb{E}[x\mid y]$.
- For $L_1$: $\frac{\mathrm{d}}{\mathrm{d}\hat{x}}\bigl[\int_{-\infty}^{\hat{x}}(\hat{x}-x)p(x\mid y)\,\mathrm{d}x + \int_{\hat{x}}^{\infty}(x-\hat{x})p(x\mid y)\,\mathrm{d}x\bigr] = P(x\le\hat{x}\mid y) - P(x\ge\hat{x}\mid y) = 0 \implies P(x\le\hat{x}^\star\mid y) = \tfrac{1}{2}$ (posterior median).
They coincide whenever the posterior is **symmetric** about its center (e.g., Gaussian, Student-$t$, Laplace).

### Q5 *(Beta–Bernoulli MAP vs. MLE — `Maths-for-ML` §3.9)*
In $N=4$ independent Bernoulli trials, $k=3$ succeed. With prior $\mathrm{Beta}(2,2)$ ($\propto \pi(1-\pi)$), find the posterior, MAP, mean, and MLE.

**Worked Answer:**
Posterior is $\mathrm{Beta}(2+3,\, 2+1) = \mathrm{Beta}(5, 3)$.
- $\hat{\pi}_{\mathrm{MAP}} = \frac{5-1}{5+3-2} = \frac{4}{6} = \frac{2}{3} \approx 0.666667$.
- $\mathbb{E}[\pi\mid\mathcal{D}] = \frac{5}{8} = 0.625000$.
- $\hat{\pi}_{\mathrm{ML}} = \frac{3}{4} = 0.750000$.
The symmetric prior $\mathrm{Beta}(2,2)$ regularizes both point estimates toward $1/2$.

### Q6 *(Decision Threshold Sensitivity — Medical Example)*
Using the reward matrix $\mathbf{R} = \begin{bmatrix}10 & 7\\ 3 & 5\end{bmatrix}$ from §09.1, find the minimum posterior disease probability $p^* = P(a=1\mid b=1)$ at which treatment ($t=1$) becomes optimal.

**Worked Answer:**
$$R(t=1) > R(t=0) \iff 7(1-p) + 5p > 10(1-p) + 3p \iff 7 - 2p > 10 - 7p \iff 5p > 3 \iff p > 0.60.$$
At $p = 0.50$, expected reward favors *no treatment* ($6.5 > 6.0$); a second independent test or higher base rate pushing $p > 0.60$ flips the decision.

### Q7 *(NIG Predictive vs. Gaussian Plug-in — `comp0137` Bonus)*
Why is the Bayesian posterior predictive under the NIG model a Student-$t$ rather than a Gaussian, and what happens as $N \to \infty$?

**Worked Answer:**
A Gaussian plug-in fixes $\sigma^2 = \hat{\sigma}^2$, giving light $e^{-x^2}$ tails. Marginalizing out unknown $\sigma^2$ averages Gaussians of all variances weighted by an Inverse-Gamma posterior, producing an infinite scale mixture of Gaussians whose density is a heavy-tailed Student-$t$ with $\nu_N = 2a_0 + N$ degrees of freedom. As $N \to \infty$, $\nu_N \to \infty$, $\kappa_N/(\kappa_N+1) \to 1$, $b_N/a_N \to \sigma_{\mathrm{true}}^2$, and the Student-$t$ converges smoothly to $\mathcal{N}(\mu_{\mathrm{true}}, \sigma_{\mathrm{true}}^2)$.

### Q8 *(Woodbury Proof of BLR Weight-Space Evidence)*
Show that for $\mathbf{m}_0 = \mathbf{0}$, $\mathbf{S}_0 = \sigma_w^2\mathbf{I}_P$, and $\mathbf{K}_y = \sigma_w^2\boldsymbol{\Phi}\boldsymbol{\Phi}^\top + \sigma_n^2\mathbf{I}_N$, the determinant factor $|\mathbf{K}_y|$ satisfies $\ln|\mathbf{K}_y| = N\ln\sigma_n^2 + P\ln\sigma_w^2 + \ln|\mathbf{S}_N^{-1}|$.

**Worked Answer:**
Apply the Matrix Determinant Lemma from §09.0 with $\mathbf{A} = \sigma_n^2\mathbf{I}_N$, $\mathbf{U} = \boldsymbol{\Phi}$, $\mathbf{C} = \sigma_w^2\mathbf{I}_P$, $\mathbf{V} = \boldsymbol{\Phi}^\top$:
$$|\mathbf{K}_y| = |\sigma_n^2\mathbf{I}_N|\,|\sigma_w^2\mathbf{I}_P|\,|\sigma_w^{-2}\mathbf{I}_P + \sigma_n^{-2}\boldsymbol{\Phi}^\top\boldsymbol{\Phi}| = (\sigma_n^2)^N (\sigma_w^2)^P |\mathbf{S}_N^{-1}|.$$
Taking $\ln$ immediately gives the stated identity.

### Q9 *(3D Partitioned MVN Conditioning)*
Given $\boldsymbol{\mu} = [0, 1, 2]^\top$ and $\boldsymbol{\Sigma} = \begin{bmatrix}2.0 & 1.0 & 0.5\\ 1.0 & 3.0 & 0.8\\ 0.5 & 0.8 & 2.5\end{bmatrix}$, compute the conditional distribution $p(x_1, x_2 \mid x_3 = 4)$.

**Worked Answer:**
With $\boldsymbol{\Sigma}_{12} = [0.5, 0.8]^\top$, $\boldsymbol{\Sigma}_{22} = 2.5$, $\boldsymbol{\Sigma}_{22}^{-1} = 0.4$, and $x_3 - \mu_3 = 2.0$:
$$\boldsymbol{\mu}_{12\mid 3} = \begin{bmatrix}0\\ 1\end{bmatrix} + 0.4(2.0)\begin{bmatrix}0.5\\ 0.8\end{bmatrix} = \begin{bmatrix}0.40\\ 1.64\end{bmatrix}, \qquad \boldsymbol{\Sigma}_{12\mid 3} = \begin{bmatrix}2.0 & 1.0\\ 1.0 & 3.0\end{bmatrix} - 0.4\begin{bmatrix}0.25 & 0.40\\ 0.40 & 0.64\end{bmatrix} = \begin{bmatrix}1.900 & 0.840\\ 0.840 & 2.744\end{bmatrix}.$$

### Q10 *(Bayesian Linear Regression Model Selection on `reg_lin`)*
Using the `reg_lin_{x,y}.npy` dataset ($N=10$, $\sigma_w^2 = 1.0$, $\sigma_n^2 = 0.03$), we evaluate the exact function-space log marginal likelihood for polynomials of degree $d \in \{0, 1, 2, 3\}$ ($P = d+1$):

| Degree $d$ ($P$) | $\ln|\mathbf{K}_y|$ | $\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y}$ | $\ln p(\mathbf{y}\mid\mathcal{M}_d)$ (nats) | Posterior $P(\mathcal{M}_d\mid\mathbf{y})$ (uniform prior) |
|---|---:|---:|---:|---:|
| `0` (`1`, constant) | `-29.253440` | `24.104242` | `-6.614786` | `0.0002` |
| **`1` (`2`, linear)** | `-26.525280` | `5.671357` | **`+1.237576`** | **`0.4481`** |
| `2` (`3`, quadratic) | `-25.727847` | `5.657279` | `+0.845898` | `0.3029` |
| `3` (`4`, cubic) | `-25.287346` | `5.610478` | `+0.649048` | `0.2488` |

Explain why $\mathcal{M}_1$ wins despite having a *worse* data-fit term $\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y}$ than $\mathcal{M}_2$ and $\mathcal{M}_3$.

**Worked Answer:**
Moving from $d=1$ to $d=2$ barely improves the data fit ($5.671357 \to 5.657279$, gain $= +0.00704$ nats), while the **complexity penalty** $\frac{1}{2}\ln|\mathbf{K}_y|$ worsens by $\frac{1}{2}(-25.727847 - (-26.525280)) = +0.39872$ nats, yielding a net drop of $-0.39168$ nats ($\mathrm{BF}_{12} = e^{0.39168} \approx 1.48$). Moving to $d=3$ drops another $0.19685$ nats ($\mathrm{BF}_{13} \approx 1.80$). Meanwhile $d=0$ is overwhelmingly rejected ($\mathrm{BF}_{10} \approx 2{,}571.80$) because its fit error explodes to `24.104`. This is Bayesian Occam's Razor operating analytically inside BLR.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/` | **3 `.ipynb`**: `MLMI1/01_Inference.ipynb` (4 cells), `4F13/01_Introduction.ipynb` (7 cells), `4F13/04_Modelling_Document_Collections.ipynb` (7 cells) | **45 PNGs** in `MLMI1/images/` (16 unembedded) & `4F13/images/` (29 incl. `image1_01`–`1_03`, `image4_01`–`4_05`); 244 other files in repo outside `M09` (247 total non-`.git`) |
| `mphil-intro-module/` | **10 text/code files + 3 `.npy`**: `radio_datagen.py`, `radioactive_heuristic_methods.ipynb` (16 cells), `radioactive.ipynb` (30 cells), `medical_example.ipynb` (7 cells), `old_stuff/{radio_bayes_proof,radio_lik,radio_monotonic}.txt`, `regression_bayesian.ipynb` (11 cells), `regression_bayesian-online-visualisations.ipynb` (6 cells), `helper_functions.py` (`sample_weights_from` excerpt); `.npy` decoded via pure Python `struct`: `radioactive.npy`, `reg_lin_x.npy`, `reg_lin_y.npy` | Worked-solution images (`solution-depth.png`, `solution-coin.png`, `solution-game-show-{1,2}.png`, `solution-dec-theory-{1,2}.png`) & 12 SVGs in `intro_to_inference/` (all answers re-derived analytically); other module folders & assets outside `M09` (209 total non-`.git`) |
| `Maths-for-ML/` | **2 files**: `chapters/statistics.tex` (L420–922, §3.6–3.9) & `tutorials/statistics.ipynb` (22 cells) | Compiled PDFs/figures & chapters outside `M09` (54 total non-`.git`) |
| `mlphysical/` | **2 PDFs (visually inspected page-by-page)**: `notes/01_introduction.pdf` (24/24 pp) & `notes/02_evidence.pdf` Part I (pp. 1–9 read for `M09`; pp. 10–27 viewed, deferred to Ch. 10) | 436 other repo files outside `M09` (438 total non-`.git`) |
| `ucl-machine-learning-msc/` *(sparse checkout)* | **2 PPTXs (XML text extracted) + 3 stub files**: `03_Probability_Distributions.pptx` (24 slides, 44 media), `04_Fitting_Probability_Models.pptx` (48 slides, 73 media), `01_FittingProbDistribs/{normal_inv_gamma.py,prac1_b.ipynb,prac1_c.ipynb}` | 117 embedded PPTX media objects (equations in slides are raster/OMML images); remaining files in `01_FittingProbDistribs/` (`prac1_a.ipynb`, `normal.py`, `log_normal.py`, `plot_normal.py`, `README.md`) & `__MACOSX` forks (26 total checked-out non-`.git`) |
| Pruned duplicates (per `00_SYLLABUS.md`) | — | `Part-IIA-Notes/3F8/Introduction to Inference.md` (51 lines; absorbed into `MLMI1/01`); `comp0171/week-5-model-comparison.pdf` (merged into §09.4; neither repo cloned for `M09`) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 09 |
|---|---|---|
| `E-P0-06` | `mphil-intro-module/regression/regression_bayesian.ipynb` C4 eqs 219–222 | Restored matrix inverse in $\mathbf{m}_N = (\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_P)^{-1}\boldsymbol{\Phi}^\top\mathbf{y}$ and corrected Ridge weight to $\lambda = \sigma_n^2 / \sigma_w^2$ (not $\sigma_w^2/\sigma_y^2$). |
| `E-P0-08` | `mphil-intro-module/intro_to_inference/radioactive.ipynb` C21, C25 | Used truncated normalizer $Z(\lambda_{\mathrm{dec}}) = \lambda_{\mathrm{dec}}(e^{-x_{\min}/\lambda_{\mathrm{dec}}} - e^{-x_{\max}/\lambda_{\mathrm{dec}}})$ in posterior sample curves (C21) and added missing `* dx` in predictive std (C25: `12.7356` vs buggy `26.7817`). Also used single consistent 4-sample draw across panels and exact `/(M-1)` grid spacing. |
| `E-P0-13` | `MLMI/MLMI1_Introduction_to_Machine_Learning/01_Inference.ipynb` C2 L143, L147 & C3 L165 | Corrected `\arg\min` → `\arg\max` for MLE and MAP, and fixed `a=2` → `a=0` in the medical Bayes denominator. |
| `E-P0-19` | `mlphysical/notes/01_introduction.pdf` (visually verified across all 24 pp) | Corrected: Eq. (30)/(46)–(47) missing `-` sign, $(2\pi)^{D/2}$ / $(2\pi)^{ND/2}$ constants, $\boldsymbol{\Sigma}\in\mathbb{R}^{D\times D}$, and row-stacked trace $\mathrm{tr}(\tilde{\mathbf{X}}\boldsymbol{\Sigma}^{-1}\tilde{\mathbf{X}}^\top)$; Eq. (42)–(44) reversed whitening order → $\mathbf{D}^{-1/2}\mathbf{U}^\top(\mathbf{x}-\boldsymbol{\mu})$ (verified numerically); Eq. (66)–(70)/(83)/(87) $\Lambda_{12}\to\Lambda_{21}$, $\Sigma_{11}\to\Lambda_{11}$, stray `|`, duplicate $\Lambda_{12}$; Eq. (96)–(101) block inverse factorization signs & $\Sigma_{21}\to\Sigma_{12}$ (verified to $5.55\times 10^{-17}$); Eq. (110)/(115)/(123) Schur `G+HB`, `E-FH^{-1}G`, `-H^{-1}G`; prose `"Cerces"`→Ceres, p. 4 `"200"` vs p. 5 `N=100`, Eq. (27) $y\to y_*$, Fig. 4 swapped panes. |
| `prac1_{b,c}` stubs | `ucl-machine-learning-msc/comp0137/cs-labs/01_FittingProbDistribs/` | Confirmed `normal_inv_gamma.py` returns `1.` and `prac1_b/c.ipynb` contain zeroed TODO placeholders; replaced with complete NIG derivation & Worked Example 9.2(4) (verified to $<10^{-12}$). |

### C. Additional Inline Source Errata Fixed Directly
- **`MLMI/MLMI1/01_Inference.ipynb`:** C1 L85, L91, L96 swapped integration limits $\int_{x_{\max}}^{x_{\min}}$ → $\int_{x_{\min}}^{x_{\max}}$; L91 leaked `-x` outside the integral; L108 wrote `(x_max - x_min)/2` → `(x_max + x_min)/2`.
- **`MLMI/4F13/01_Introduction.ipynb`:** C6 L107 omitted $\mathbf{I}_N$; L142 wrote $p(\mathbf{w}\mid\mathbf{x},\mathcal{M})$ instead of $p(\mathbf{w}\mid\mathcal{M})$; L152 attached $\mathbf{I}$ to scalar $\sigma_{\mathrm{noise}}^2$.
- **`MLMI/4F13/04_Modelling_Document_Collections.ipynb`:** C4 L100 wrote $\sum_{n=1}^{N_d}$ instead of $\prod_{n=1}^{N_d}$; C5 L142 placed the Dirichlet *mean* inside `Dir(...)` instead of the concentration vector $(c_1+\alpha_1,\ldots,c_K+\alpha_K)$; C6 L188 wrote $\boldsymbol{\beta}_{1:D}$ instead of $\boldsymbol{\theta}_{1:D}$.
- **`mphil-intro-module/`:** `radioactive_heuristic_methods.ipynb` C10 repeated $\lambda\to 0$ (second is $\lambda\to\infty$) & swapped integral limits, C14 wrote `(x_max - x_min)/2`; `radioactive.ipynb` C13 `heaviside(max - lam, 0)` zeros out the last grid point; `old_stuff/radio_bayes_proof.txt` wrote `p(A|B) = p(A|B)P(B)/p(A)`; `radio_lik.txt` dropped the minus sign in $\exp(-\sum x_n/\lambda)$; `radio_monotonic.txt` omitted the requirement $f' > 0$ for preserving extremum type; `regression_bayesian.ipynb` C2 L90 `m is not 1` (`SyntaxWarning`) & C3 eq. 101 dropped $\mathbf{w}$ in $p(\mathbf{y}\mid\mathbf{X},\mathbf{w},\sigma_y^2)$.
- **`Maths-for-ML/chapters/statistics.tex`:** L536 stray `)` in `p(\cD)|\theta)`; L574 omitted $1/B(a,b)$; L596 wrote $\prod p(\theta\mid x_i)$ instead of $\prod p(x_i\mid\theta)$; L682 wrote $\alpha'_i + x_i$ instead of $\alpha_i + x_i$; L726/L730 wrote $(2\pi\sigma_n^2)^{n/2}$ / $^{N/2}$ instead of $^{1/2}$; L735 wrote $\sigma_n = (\cdots)^{-1}$ instead of $\sigma_n^2$; L818 omitted `^N` on the Gaussian prefactor.
- **`mlphysical/notes/02_evidence.pdf` Part I:** p. 6 code omits `import numpy as np`; p. 7 calls bare `exp(...)`; p. 8 unpacks `[theta, theta_prior] = generate_parameters(...)` (single array return → `ValueError`). All fixed in `L11`'s `grid_evidence_mc`.

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, nor `matplotlib` are installed on this VM (no `pip`/`apt`). All numerical results in Worked Examples 9.0–9.4 and Exercises Q1–Q10 were verified with pure Python 3.12 stdlib scripts (`/tmp/m09_verify/verify_m09_math.py` plus supplementary checks). All Python code blocks in Lab `L11` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated NumPy/SciPy/Matplotlib APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
