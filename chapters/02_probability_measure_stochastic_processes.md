# Chapter 02 — Probability, Measure Theory & Stochastic Processes

> **Module:** `M02` (Part I — Maths & Stats Foundations) | **Difficulty:** Foundation → Advanced (§02.5) | **Estimated Reading Time:** 4.0 h | **Lab Time:** 2.0 h
>
> **Companion Lab:** `L01` — *Probability & Convergence Lab* (included after §02.5 — 5 guided milestones, standalone verification script `verify_lab_01.py`, and collapsed reference solutions).
>
> **Primary Sources:**
> - `Maths-for-ML/chapters/probability.tex` (787 lines — frequentist vs Bayesian, Kolmogorov axioms, discrete/continuous RVs, sum/product/Bayes rules, Monty Hall, moments, canonical distributions, affine Gaussians, CVT, elementary MC/rejection/IS/MH/GMM)
> - `Maths-for-ML/tutorials/probability.ipynb` (22 cells — Gaussian PDF/CDF, sigmoid, $\chi^2_k$, Box–Muller transform, 7 exercises; `lecture_plot_style.py` 36 lines inspected for standalone styling)
> - `Part-IIA-Notes/3F3-Statistical Signal Processing/Probability.md` (246 lines — axioms, chain rule, many-to-one & multivariate Jacobian CVT, inverse transform & rejection sampling, covariance PSD/square root, discrete Tower rule proof, PGF, characteristic functions)
> - `Part-IIA-Notes/3F3-Statistical Signal Processing/Random Processes.md` (139 lines — homogeneous Markov chains, irreducibility/recurrence/aperiodicity, ergodicity, WSS, autocorrelation, white noise, AR/MA/ARMA, LTI systems, PSD)
> - `Part-IIA-Notes/3M1-Mathematical Methods/Stochastic Processes.md` (314 lines — Chapman–Kolmogorov, stationary distribution, eigenvalues, detailed balance, Yule–Furry & birth–death CTMC, Brownian motion Fokker–Planck PDE, Wiener axioms, MC mean/variance, IS, rejection, finite-space MH detailed-balance proof)
> - `Part-IIB-Notes/4M24.tex` (600 lines — §1 MC/IS/control variates overview, §2 Riemann vs Lebesgue integral, $\sigma$-algebras, measures & Radon–Nikodym theorem, §4–6 metric/Banach/Hilbert/Sobolev spaces & weak derivatives; §3 MCMC, §7–9 infinite-dim Gaussians/pCN/Langevin/EBMs/scores forward-referenced to Ch. 13 & Ch. 15)
> - `4M24/Lecture_03.ipynb` (28 cells — pointwise vs uniform convergence, limit–integral swap counterexample, Darboux–Riemann upper/lower sums on Gaussian mixture)
> - `4M24/Lecture_07.ipynb` (8 cells — incompleteness of the open unit disk via Cauchy sequence)
>
> **Editorial Transparency & Errata Notes:**
> - **Resolved Errata IDs:**
>   - `E-P0-11` (`Maths-for-ML/tutorials/probability.ipynb` Cell 11/13): Fixed Box–Muller `U` (`10000`) vs `V` (`1000`) array-length broadcast crash (`N` unified across both arrays).
>   - `E-P0-18` (`4M24/Lecture_07.ipynb` Cells 1 & 5): Fixed wrong Cauchy distance formula (`|1/m - 1/n|` → $\left|\sqrt{1-1/n}-\sqrt{1-1/m}\right|$) and corrected `"Vector space"` label on the open unit disk (it is a metric subspace, *not* closed under addition or scalar multiplication).
>   - `E-P1-04` (`4M24/Lecture_03.ipynb` Cell 26): Replaced removed `np.int` with built-in Python `int`.
>   - `E-P1-12` (`4M24`): Confirmed Lectures 4, 9, and 13 are absent upstream (both top-level and `.ipynb_checkpoints`).
>   - `E-P2-14` (`Maths-for-ML/chapters/probability.tex` & `4M24/Lecture_03.ipynb`): Removed unfilled `\felipe{...}` TODO (L43); fixed `"intersection"`→**union** (L71), `"discrete (pdf)"`→**continuous** (L231), variance integrand extra square (L328), `2\V(X,Y)`→`2\Cov(X,Y)` (L357), `J_q`→`J_g` (L610–612), missing expectation integral (L643), truncated `"Riemann inegr"` (`Lecture_03` Cell 20), and enforced `density=True` (never `density="probability"`).
>   - **Additional inline source fixes documented where they appear:** `3F3/Probability.md` (L106 `|dg^{-1}/dy|`, L167 `E[XY]`, L185 CLT convergence in distribution, L217 $z=1$ evaluation, L223 casing); `3F3/Random Processes.md` (L3 `"inFor"`, L89/97/108 `\omega_W^2`→$\sigma_W^2$, L95 `|a|<1`, L119 lower limit `k=-\infty`); `3M1/Stochastic Processes.md` (L74 $i\ge 1$ in period GCD, L211 scaled vs standard Brownian variance, L217 drift-Wiener Fokker–Planck drift sign); `Part-IIB-Notes/4M24.tex` (L123 MCT/DCT caveat vs bare pointwise convergence, L314 countable vs finite basis, L403–416 complex Fourier $|c_k|^2$, $k\in\mathbb{Z}$, and $d$-D Sobolev constant).
> - **Unread / Skipped / Excluded Assets `[UNVERIFIED / SKIPPED]`:**
>   - `4M24/img/sm.png` (1 PNG — singular-measures Venn diagram; replaced by a clean text diagram in §02.5).
>   - `4M24/.ipynb_checkpoints/` (24 older draft checkpoints — excluded).
>   - `Maths-for-ML/lecture_notes.pdf` (1 compiled PDF) and `Maths-for-ML/img/probability_*.pdf` (3 PDFs: `probability_gaussian_pdf_cdf.pdf`, `probability_sigmoid.pdf`, `probability_xi-squared.pdf`; 30 other non-`M02` images/tex in `Maths-for-ML/img/` skipped).
>   - `Part-IIA-Notes/3M1-Mathematical Methods/assets/Stochastic Processes/particle-movement.png` (1 PNG — replaced by a clean text diagram in §02.3).
>   - `Part-IIB-Notes/4M24.pdf` (1 compiled PDF; `4M24.tex` read in full).
>   - Pruned/merged duplicates listed in `00_SYLLABUS.md` (not cloned): `ucl-machine-learning-msc/comp0137-machine-vision/lecture-notes-official/{02_Introduction_To_Probability,05_Normal_Distribution}.pptx` (Prince notation cross-reference box included in §02.1) and `comp0171/lectures-notes-official/week-2-parameter-estimation.pdf`.
>
> **Note on `M02` vs. Later Chapters:** To avoid duplication, frequentist estimation/Bessel/Cramér–Rao live in **Ch. 03**, full Wiener–Khinchin/entropy/KL live in **Ch. 04**, RKHS/Representer Theorem live in **Ch. 07**, and measure-theoretic MCMC (Gibbs, pCN, ULA/MALA, Parallel Tempering) & full Monte Carlo CLT proof live in **Ch. 13**.

---

### Learning Objectives

By the end of this chapter, you will be able to:

1. **Reason rigorously with probability spaces** $(\Omega, \mathcal{F}, P)$, apply the sum rule, product rule, Law of Total Probability, and Bayes' theorem, and manipulate canonical discrete/continuous distributions — including proving **affine closure of multivariate Gaussians**.
2. **Transform random variables and compute moments** using the 1D (invertible and many-to-one) and $d$D Jacobian Change-of-Variables Theorems (deriving **Box–Muller** and **$\chi^2_k$**), the **Tower Rule** (with proof), **Probability Generating Functions (PGFs)**, and **Characteristic Functions**.
3. **Model stochastic dynamics in discrete and continuous time**: prove Chapman–Kolmogorov and detailed balance $\implies$ stationarity for Markov chains, derive the Yule–Furry forward Kolmogorov ODEs and the **1D Brownian Fokker–Planck PDE**, and compute autocorrelation and **Power Spectral Density (PSD)** for WSS/AR/MA/ARMA processes.
4. **Build and analyze core Monte Carlo samplers**: prove unbiasedness and $O(N^{-1/2})$ variance decay of Monte Carlo integration, apply inverse-transform, rejection, importance, and hierarchical GMM sampling, and prove **detailed balance for finite-space Metropolis–Hastings**.
5. **Navigate the measure-theoretic foundations of modern ML** *(§02.5 Advanced Track)*: distinguish pointwise from uniform convergence, prove incompleteness via Cauchy sequences, contrast Darboux–Riemann sums with the **Lebesgue integral**, interpret PDFs and importance weights as **Radon–Nikodym derivatives**, and work with **Banach, Hilbert, and Sobolev** spaces (including weak derivatives).
6. **Complete Lab `L01`**, verifying Box–Muller sampling, $\chi^2_k$ densities, Monte Carlo $\pi$ variance bounds, Darboux–Riemann convergence, and open-disk Cauchy distances in Python.

### Prerequisites

- Chapter 01 (`M01`): column vectors, matrix transpose $\mathbf{A}^\top$, symmetric positive (semi-)definite matrices, determinants, eigenvalues, and spectral decomposition.
- Single-variable calculus: derivatives, Fundamental Theorem of Calculus (FTC), substitution, integration by parts, geometric series, and improper integrals.
- Everything beyond this — Gaussian integrals, multivariable Jacobians, 2nd-order Taylor expansions, complex exponentials, and unified notation — is reviewed right below in **§02.0**.

---

## `02.0` Prerequisite Bridge: Calculus, Jacobians & Complex Exponentials

> **Intuition First:** Probability turns "how likely?" into **areas and volumes** (integrals). Transforming a random variable stretches or squashes those volumes (Jacobians). Tracking waves, autocorrelation, and sums of random variables turns convolutions into simple multiplication using rotating arrows in the complex plane (complex exponentials). Spend ten minutes refreshing these four tools and every proof in Chapter 02 will flow effortlessly.

### Unified Notation Bridge (Resolving Cross-Source Conflicts)

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Probability of event $A$ | $P(A)$ | `Maths-for-ML` $\mathbb{P}(A)$, `comp0137` $\Pr(A)$ |
| PMF / PDF / CDF | $p_X(x)$ (PMF & PDF), $F_X(x)$ (CDF) | `Maths-for-ML` $P_X(x)$ for CDF; `3F3` $f_X(x)$ for PDF |
| Expectation / Variance / Covariance | $\mathbb{E}[\cdot],\; \mathrm{Var}[\cdot],\; \mathrm{Cov}[\cdot]$ | `3M1` $\mathcal{E}\{\cdot\}$; `3F3` $E[\cdot]$; `Maths-for-ML` $\mathbb{V}, \mathbb{C}\text{ov}$ |
| Stationary / MCMC target distribution | $\boldsymbol{\pi}$ (discrete), $\pi(\mathbf{x})$ (continuous) | `3M1` $\mathbf{x}^{(\infty)}$; `Maths-for-ML` $p(x)$ |
| Discrete-time Markov transition matrix | $\mathbf{P}$ ($P_{jk} = P(X_{t+1}=k \mid X_t=j)$) | `3F3/Random Processes` uses $Q$ (reserved here for CTMC rate matrix $\mathbf{Q}$) |
| Imaginary unit | $i$ ($i^2 = -1$) | EE convention $j$ (e.g., `3F1`/`3F3` estimation notes) |
| Transpose & Euclidean norm | $\mathbf{A}^\top$, $\|\mathbf{x}\|_2$ | `A^T`, bare `|x|` |
| Variance vs standard deviation | Always state $\sigma^2$ (var) or $\sigma$ (std) | Mixed across sources; `mathcal{N}(\mu, \sigma^2)` always takes **variance** |

### 1. FTC, Geometric Series & the Gaussian Integral

1. **Fundamental Theorem of Calculus (FTC):** If $F(x) = \int_{-\infty}^x p(u)\,\mathrm{d}u$ and $p$ is continuous at $x$, then $F'(x) = p(x)$ and $\int_a^b p(u)\,\mathrm{d}u = F(b) - F(a)$.
2. **Geometric Series & Differentiated Form:** For $|r| < 1$:
   $$\sum_{k=0}^{\infty} r^k = \frac{1}{1 - r}, \qquad \sum_{k=1}^{\infty} k r^{k-1} = \frac{\mathrm{d}}{\mathrm{d}r}\!\left(\frac{1}{1-r}\right) = \frac{1}{(1-r)^2}, \qquad \sum_{k=2}^{\infty} k(k-1) r^{k-2} = \frac{2}{(1-r)^3}.$$
3. **Standard Gaussian Integral (polar-coordinates trick):** Let $I = \int_{-\infty}^{\infty} e^{-x^2/2}\,\mathrm{d}x$. Squaring and switching to polar coordinates $(x, y) = (r\cos\theta, r\sin\theta)$ with area element $\mathrm{d}x\,\mathrm{d}y = r\,\mathrm{d}r\,\mathrm{d}\theta$:
   $$I^2 = \int_0^{2\pi}\!\!\int_0^{\infty} e^{-r^2/2}\, r\,\mathrm{d}r\,\mathrm{d}\theta = 2\pi \Bigl[-e^{-r^2/2}\Bigr]_0^{\infty} = 2\pi \quad \Longrightarrow \quad I = \sqrt{2\pi}.$$
   By substituting $u = (x - \mu)/\sigma$, $\int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi\sigma^2}} e^{-(x-\mu)^2/(2\sigma^2)}\,\mathrm{d}x = 1$.
4. **Integration by Parts:** $\int_a^b u(x) v'(x)\,\mathrm{d}x = \bigl[u(x)v(x)\bigr]_a^b - \int_a^b u'(x) v(x)\,\mathrm{d}x$. When $v$ vanishes at the boundary ($v(a)=v(b)=0$), the boundary term drops out — the key trick behind **weak derivatives** (§02.5) and **score matching** (Ch. 15).

### 2. Second-Order Taylor Expansion (for Diffusion PDEs)

For a smooth function $f(x, t)$ and small shifts $\Delta$ in space and $\tau$ in time:

$$
f(x + \Delta, t) = f(x, t) + \Delta\,\frac{\partial f}{\partial x}(x, t) + \frac{\Delta^2}{2!}\,\frac{\partial^2 f}{\partial x^2}(x, t) + O(\Delta^3),
$$

$$
f(x, t + \tau) = f(x, t) + \tau\,\frac{\partial f}{\partial t}(x, t) + O(\tau^2).
$$

### 3. Multivariable Jacobian Matrix & Volume Scaling

Suppose $\mathbf{x} = g(\mathbf{y})$ is a smooth, invertible map from $\mathbb{R}^d \to \mathbb{R}^d$, where $\mathbf{x} = (x_1, \dots, x_d)^\top$ and $\mathbf{y} = (y_1, \dots, y_d)^\top$. Its **Jacobian matrix** collects all first-order partial derivatives:

$$
\mathbf{J}_g(\mathbf{y}) = \frac{\partial g(\mathbf{y})}{\partial \mathbf{y}} = \begin{bmatrix} \frac{\partial g_1}{\partial y_1} & \cdots & \frac{\partial g_1}{\partial y_d} \\ \vdots & \ddots & \vdots \\ \frac{\partial g_d}{\partial y_1} & \cdots & \frac{\partial g_d}{\partial y_d} \end{bmatrix} \in \mathbb{R}^{d\times d}.
$$

Geometrically, an infinitesimal box of volume $\mathrm{d}y_1 \cdots \mathrm{d}y_d$ around $\mathbf{y}$ maps to a tilted parallelepiped around $\mathbf{x} = g(\mathbf{y})$ whose volume is scaled by the **absolute Jacobian determinant** $|\det \mathbf{J}_g(\mathbf{y})|$:

$$
\mathrm{d}x_1 \cdots \mathrm{d}x_d = \bigl|\det \mathbf{J}_g(\mathbf{y})\bigr|\,\mathrm{d}y_1 \cdots \mathrm{d}y_d.
$$

Always keep the **matrix** $\mathbf{J}_g(\mathbf{y})$ distinct from the **scalar determinant** $\det \mathbf{J}_g(\mathbf{y})$.

*Quick check (2D polar coordinates):* $x_1 = r\cos\theta$, $x_2 = r\sin\theta$ with $\mathbf{y} = (r, \theta)^\top$:
$$\mathbf{J}_g(r,\theta) = \begin{bmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{bmatrix} \implies |\det \mathbf{J}_g(r,\theta)| = \bigl|r(\cos^2\theta + \sin^2\theta)\bigr| = r.$$

### 4. Complex Exponentials & Orthogonality

By **Euler's formula**, for any real $\omega$ and $t$:

$$
e^{i\omega t} = \cos(\omega t) + i\sin(\omega t), \qquad |e^{i\omega t}| = \sqrt{\cos^2(\omega t) + \sin^2(\omega t)} = 1, \qquad \overline{e^{i\omega t}} = e^{-i\omega t}.
$$

Two identities appear throughout Characteristic Functions (§02.2) and Power Spectral Density (§02.3):
- **Differentiating w.r.t. $t$:** $\frac{\mathrm{d}^k}{\mathrm{d}t^k} e^{itx} = (ix)^k e^{itx}$, so evaluating at $t=0$ pulls down $i^k x^k$.
- **Fourier orthogonality:** For integers $m, k \in \mathbb{Z}$, $\frac{1}{2\pi}\int_{-\pi}^{\pi} e^{i(k-m)\omega}\,\mathrm{d}\omega = \delta_{km}$ ($1$ if $k=m$, else $0$).

---

## `02.1` Probability Spaces, Sum/Product/Bayes Rules, Canonical Distributions & Affine Gaussians

> **Intuition First:** Probability is logic generalized to handle uncertainty. Instead of only "true (1)" or "false (0)", we assign numbers in $[0, 1]$ to *events* (subsets of outcomes) so that they obey three ironclad consistency rules. Once those rules are in place, Bayes' theorem and marginalization fall out in two lines of algebra.

### Symbol Breakdown

| Symbol | Meaning (Plain English) | Domain / Shape |
|---|---|---|
| $\Omega$ | Sample space: set of all possible outcomes $\omega$ | Non-empty set |
| $\mathcal{F}$ | Event space ($\sigma$-algebra): measurable subsets of $\Omega$ | Collection of subsets of $\Omega$ |
| $P(A)$ | Probability of event $A \in \mathcal{F}$ | $[0, 1]$ |
| $X, Y$ | Random variables (capital letters); realized values $x, y$ (lowercase) | $X: \Omega \to \mathcal{X}$ |
| $p_X(x)$ | PMF (discrete: $P(X=x)$) or PDF (continuous: $F_X'(x)$) | $\ge 0$; sums/integrates to $1$ |
| $F_X(x)$ | Cumulative distribution function (CDF): $P(X \le x)$ | $[0, 1]$, non-decreasing |
| $F_X^{-1}(u)$ | Quantile function (inverse CDF, when $F_X$ strictly increases) | $u \in (0, 1) \mapsto \mathcal{X}$ |
| $\mu_X, \sigma_X^2$ | Mean $\mathbb{E}[X]$ and variance $\mathrm{Var}[X]$ | $\mathbb{R}$, $[0, \infty)$ |
| $\boldsymbol{\mu}, \boldsymbol{\Sigma}$ | Mean vector and covariance matrix of $\mathbf{X} \in \mathbb{R}^d$ | $\mathbb{R}^d$, $\mathbb{R}^{d\times d}$ PSD |

### 1. Frequentist vs. Bayesian Interpretations & Kolmogorov Axioms

Two complementary interpretations motivate probability in machine learning (`Maths-for-ML` §2.1):
- **Frequentist probability** interprets $P(A)$ as the long-run relative frequency of $A$ over infinitely many repeatable trials (e.g., coin flips, dice rolls). It struggles to assign probabilities directly to unique, non-repeatable events (e.g., *"Global mean surface temperature breaks its record in 2025"*).
- **Bayesian probability** interprets $P(A)$ as a calibrated degree of belief/uncertainty about $A$, combining **epistemic uncertainty** (missing knowledge about parameters or features — reducible with more data) and **aleatoric uncertainty** (inherent randomness/noise — irreducible).

Regardless of interpretation, both obey **Kolmogorov's axioms** on a **probability triple** $(\Omega, \mathcal{F}, P)$:
1. **Non-negativity:** $P(A) \ge 0$ for every event $A \in \mathcal{F}$.
2. **Normalization:** $P(\Omega) = 1$ (and consequently $P(\emptyset) = 0$).
3. **Countable additivity:** If $A_1, A_2, \dots \in \mathcal{F}$ are pairwise disjoint ($A_i \cap A_j = \emptyset$ for $i \neq j$), then
   $$P\!\left(\bigcup_{i=1}^{\infty} A_i\right) = \sum_{i=1}^{\infty} P(A_i).$$

From these three axioms follow immediately: $P(A^c) = 1 - P(A)$, $P(A) \le 1$, monotonicity ($A \subseteq B \implies P(A) \le P(B)$), and **inclusion–exclusion**:

$$
P(A \cup B) = P(A) + P(B) - P(A \cap B).
$$

> **Source Fix (`E-P2-14` — `Maths-for-ML/chapters/probability.tex`, L43 & L71):** The upstream draft left an unfilled `\felipe{...}` TODO example on L43 (we supply concrete dice/coin/continuous examples below) and wrote *"the probability of intersection, i.e., the probability of the events $\omega \in A$ or $\omega \in B$"* on L71 — the word should be **union** ($A \cup B$).

### 2. Conditional Probability, Independence, Chain Rule & Bayes' Theorem

For any events $A, B \in \mathcal{F}$ with $P(B) > 0$, the **conditional probability** of $A$ given $B$ is

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)}.
$$

- **Independence:** $A$ and $B$ are independent ($A \perp\!\!\!\perp B$) iff $P(A \cap B) = P(A)P(B)$. When $P(B)>0$, this implies $P(A \mid B) = P(A)$: knowing $B$ gives zero information about $A$.
- **Chain rule:** Repeatedly applying the definition gives
  $$P\!\left(\bigcap_{k=1}^{n} A_k\right) = P(A_1)\,P(A_2 \mid A_1)\,P(A_3 \mid A_1 \cap A_2)\cdots P\!\left(A_n \mid \bigcap_{k=1}^{n-1} A_k\right).$$
- **Law of Total Probability:** If $B_1, \dots, B_n$ partition $\Omega$ (disjoint, $\bigcup_k B_k = \Omega$, $P(B_k) > 0$), then
  $$P(A) = \sum_{k=1}^{n} P(A \mid B_k)\,P(B_k).$$
- **Bayes' Theorem:** Equating $P(A \cap B) = P(B \mid A)P(A) = P(A \mid B)P(B)$ yields
  $$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}.$$

**Random variables.** A random variable $X: \Omega \to \mathcal{T}$ maps outcomes to numerical quantities of interest (e.g., $\mathcal{T} = \{0, 1\}$, $\mathbb{N}$, or $\mathbb{R}^d$). *In practice, we drop $\omega$ and write $P(X \in S)$ for $P(\{\omega \in \Omega : X(\omega) \in S\})$.*
- **Sum Rule (marginalization):**
  $$p_X(x) = \sum_{y \in \mathcal{Y}} p_{X,Y}(x, y) \;\; \text{(discrete)}, \qquad p_X(x) = \int_{\mathcal{Y}} p_{X,Y}(x, y)\,\mathrm{d}y \;\; \text{(continuous)}.$$
- **Product Rule:** $p_{X,Y}(x, y) = p_{Y\mid X}(y \mid x)\,p_X(x) = p_{X\mid Y}(x \mid y)\,p_Y(y)$.
- **Law of Total Probability (RVs):** Combining sum and product rules gives $p_X(x) = \sum_{y} p_{X\mid Y}(x\mid y)p_Y(y)$ (or integral).
- **Bayes' Theorem (RVs):** $p_{X\mid Y}(x \mid y) = \dfrac{p_{Y\mid X}(y \mid x)\,p_X(x)}{p_Y(y)}$.

> **Worked Numerical Example 1 — Monty Hall via Bayes' Theorem (`Maths-for-ML` §2.2):**
> Three doors conceal one car and two goats. You pick Door 1. The host (who knows where the car is and *never* opens your door or the car's door) opens Door 3 showing a goat. Should you switch to Door 2?
>
> Let $A_k$ = *"car is behind door $k$"* ($k \in \{1,2,3\}$) and $B$ = *"host opens door 3"*.
> - **Prior:** $P(A_1) = P(A_2) = P(A_3) = \frac{1}{3}$.
> - **Likelihood:** If the car is behind Door 1, the host picks Door 2 or 3 equally, so $P(B \mid A_1) = \frac{1}{2}$. If behind Door 2, the host *must* open Door 3, so $P(B \mid A_2) = 1$. If behind Door 3, the host cannot open Door 3, so $P(B \mid A_3) = 0$.
> - **Evidence:** $P(B) = \frac{1}{2}\cdot\frac{1}{3} + 1\cdot\frac{1}{3} + 0\cdot\frac{1}{3} = \frac{1}{6} + \frac{1}{3} = \frac{1}{2}$.
> - **Posterior:**
>   $$P(A_1 \mid B) = \frac{\frac{1}{2}\cdot\frac{1}{3}}{\frac{1}{2}} = \frac{1}{3}, \qquad P(A_2 \mid B) = \frac{1\cdot\frac{1}{3}}{\frac{1}{2}} = \frac{2}{3}.$$
> Switching **doubles** your probability of winning (from $1/3$ to $2/3$). $\checkmark$

### 3. Discrete & Continuous Random Variables

1. **Discrete RV** ($\mathcal{X}$ finite or countably infinite): Specified by its **PMF** $p_X(x) = P(X = x) \in [0, 1]$ with $\sum_{x\in\mathcal{X}} p_X(x) = 1$.

   > **Worked Derivation — Geometric Distribution (Time to First Heads):**
   > Flip independent coins with $P(\text{H}) = p \in (0, 1)$ until the first head appears at trial $T \in \{1, 2, 3, \dots\}$. Then:
   > $$p_T(k) = (1 - p)^{k-1} p, \qquad F_T(k) = P(T \le k) = 1 - (1 - p)^k.$$
   > Using the geometric-series derivative identities from §02.0 with $r = 1 - p$:
   > $$\mathbb{E}[T] = \sum_{k=1}^{\infty} k (1-p)^{k-1} p = \frac{p}{\bigl(1 - (1-p)\bigr)^2} = \frac{1}{p}.$$
   > For the variance, compute the second factorial moment first:
   > $$\mathbb{E}[T(T-1)] = p(1-p)\sum_{k=2}^{\infty} k(k-1)(1-p)^{k-2} = p(1-p)\cdot\frac{2}{p^3} = \frac{2(1-p)}{p^2}.$$
   > Therefore $\mathbb{E}[T^2] = \mathbb{E}[T(T-1)] + \mathbb{E}[T] = \frac{2-p}{p^2}$, and
   > $$\mathrm{Var}[T] = \mathbb{E}[T^2] - (\mathbb{E}[T])^2 = \frac{2-p}{p^2} - \frac{1}{p^2} = \frac{1 - p}{p^2}.$$
   > *Check at $p = 1/2$:* $p_T(k) = 2^{-k}$, $\mathbb{E}[T] = 2$, $\mathrm{Var}[T] = \frac{0.5}{0.25} = 2$. $\checkmark$

2. **Continuous RV** ($\mathcal{X} = \mathbb{R}^d$ or uncountable subset): A single point has zero probability ($P(X=x)=0$). Instead we specify the **CDF** $F_X(x) = P(X \le x)$ (non-decreasing, right-continuous, $\lim_{x\to-\infty} F_X = 0$, $\lim_{x\to+\infty} F_X = 1$) and, when $F_X$ is differentiable (or absolutely continuous, §02.5), the **PDF** $p_X(x) = \frac{\mathrm{d}}{\mathrm{d}x} F_X(x) \ge 0$, giving
   $$P(a \le X \le b) = \int_a^b p_X(x)\,\mathrm{d}x = F_X(b) - F_X(a), \qquad P(x \le X \le x + \Delta x) \approx p_X(x)\,\Delta x.$$
   When $F_X$ is strictly increasing, its inverse $F_X^{-1}: (0,1) \to \mathcal{X}$ is the **quantile function** (used for confidence intervals and **inverse transform sampling**, §02.4).
3. **Multivariate RVs & Independence:** Joint CDF $F_{\mathbf{X}}(\mathbf{x}) = P(X_1 \le x_1, \dots, X_d \le x_d)$, joint PDF $p_{\mathbf{X}}(\mathbf{x}) = \frac{\partial^d F_{\mathbf{X}}}{\partial x_1 \cdots \partial x_d}$, conditional PDF $p_{Y\mid X}(y\mid x) = p_{X,Y}(x,y)/p_X(x)$ (when $p_X(x) > 0$). Components $X_1, \dots, X_d$ are mutually independent iff $F_{\mathbf{X}}(\mathbf{x}) = \prod_{k=1}^d F_{X_k}(x_k)$ (equivalently, the joint PMF/PDF factorizes).

*(Note: `Maths-for-ML/chapters/probability.tex` L231 accidentally wrote "discrete (pdf)" instead of "continuous (pdf)" and swapped $x/y$ in prose on L239 & L246 — fixed above under `E-P2-14`.)*

### 4. Moments, LOTUS, Variance & Covariance Matrix

- **Expectation:** $\mathbb{E}[X] = \sum_x x\,p_X(x)$ (discrete) or $\int_{\mathcal{X}} x\,p_X(x)\,\mathrm{d}x$ (continuous). Linear: $\mathbb{E}[aX + b] = a\mathbb{E}[X] + b$ and $\mathbb{E}\!\left[\sum_{k=1}^n X_k\right] = \sum_{k=1}^n \mathbb{E}[X_k]$ (even when dependent!).
- **Law of the Unconscious Statistician (LOTUS):** For any measurable function $g$, we don't need the distribution of $g(X)$ to compute its mean:
  $$\mathbb{E}[g(X)] = \sum_{x \in \mathcal{X}} g(x)\,p_X(x) \quad \text{(discrete)}, \qquad \mathbb{E}[g(X)] = \int_{\mathcal{X}} g(x)\,p_X(x)\,\mathrm{d}x \quad \text{(continuous)}.$$
- **Variance & Standard Deviation:** Setting $\mu_X = \mathbb{E}[X]$,
  $$\mathrm{Var}[X] = \mathbb{E}[(X - \mu_X)^2] = \int_{\mathcal{X}} (x^2 - 2x\mu_X + \mu_X^2)\,p_X(x)\,\mathrm{d}x = \mathbb{E}[X^2] - \mu_X^2, \qquad \mathrm{std}[X] = \sqrt{\mathrm{Var}[X]}.$$
  > **Source Fix (`E-P2-14` — `Maths-for-ML/chapters/probability.tex`, L328 & L357):** L328 accidentally wrote `(x^2 - 2x\mu_X + \mu_X^2)^2` (an extra outer square), and L357 wrote `2\mathbb{V}(X,Y)` instead of `2\mathrm{Cov}(X,Y)`. Both are corrected here.
- **Key variance properties:** $\mathrm{Var}[aX + b] = a^2\mathrm{Var}[X]$; $\mathrm{Var}[X + Y] = \mathrm{Var}[X] + \mathrm{Var}[Y] + 2\mathrm{Cov}[X, Y]$; for independent (or merely uncorrelated) RVs, $\mathrm{Var}\!\left[\sum_{k=1}^n X_k\right] = \sum_{k=1}^n \mathrm{Var}[X_k]$.
- **Covariance & Correlation:** $\mathrm{Cov}[X, Y] = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]$; Pearson correlation $\rho_{XY} = \frac{\mathrm{Cov}[X,Y]}{\mathrm{std}[X]\,\mathrm{std}[Y]} \in [-1, 1]$. **Independence $\implies$ uncorrelated ($\mathrm{Cov}[X,Y]=0$), but the converse is FALSE!** (Counterexample: $X \sim \mathcal{U}(-1,1)$, $Y = X^2 \implies \mathrm{Cov}[X,Y] = \mathbb{E}[X^3] - 0 = 0$, yet $Y$ is completely determined by $X$.)
- **Covariance Matrix:** For $\mathbf{X} \in \mathbb{R}^d$ with mean $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$,
  $$\boldsymbol{\Sigma} = \mathrm{Cov}[\mathbf{X}] = \mathbb{E}\bigl[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top\bigr] = \mathbb{E}[\mathbf{X}\mathbf{X}^\top] - \boldsymbol{\mu}\boldsymbol{\mu}^\top \in \mathbb{R}^{d\times d}.$$
  **Proof that $\boldsymbol{\Sigma}$ is symmetric PSD:** Symmetry is immediate from $(\mathbf{v}\mathbf{v}^\top)^\top = \mathbf{v}\mathbf{v}^\top$. For any $\mathbf{a} \in \mathbb{R}^d$,
  $$\mathbf{a}^\top \boldsymbol{\Sigma} \mathbf{a} = \mathbb{E}\bigl[\mathbf{a}^\top(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top\mathbf{a}\bigr] = \mathbb{E}\bigl[(\mathbf{a}^\top(\mathbf{X}-\boldsymbol{\mu}))^2\bigr] = \mathrm{Var}[\mathbf{a}^\top \mathbf{X}] \ge 0.$$
  By the Spectral Theorem (Ch. 01), $\boldsymbol{\Sigma} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ with $\lambda_k \ge 0$, so $\boldsymbol{\Sigma}$ always admits a **square root** $\mathbf{S} = \mathbf{Q}\boldsymbol{\Lambda}^{1/2}$ (or Cholesky factor $\mathbf{L}$) satisfying $\boldsymbol{\Sigma} = \mathbf{S}\mathbf{S}^\top$.

*(Side-Note Box — Prince's `comp0137` Notation: When reading Prince's *Computer Vision* notes later in Ch. 16, remember Prince swaps three letters: he writes $\Pr(\cdot)$ for probability, $\mathbf{x}$ for the observed **image**, $w$ for the **world label** $y$, and $\boldsymbol{\phi}$ for model **parameters** $\boldsymbol{\theta}$. We keep canonical textbook notation $\mathbf{x}/y/\boldsymbol{\theta}$ throughout.)*

### 5. Canonical Distributions & Affine Closure of Multivariate Gaussians

| Distribution | Notation & Support | PMF / PDF | Mean / Variance |
|---|---|---|---|
| **Bernoulli** | $\mathrm{Ber}(\theta)$, $y\in\{0,1\}$, $\theta\in[0,1]$ | $\theta^y(1-\theta)^{1-y}$ | $\theta$ / $\theta(1-\theta)$ |
| **Binomial** | $\mathrm{Bin}(N, \theta)$, $s\in\{0,\dots,N\}$ | $\binom{N}{s}\theta^s(1-\theta)^{N-s}$ | $N\theta$ / $N\theta(1-\theta)$ |
| **Discrete Uniform** | $\mathcal{U}(\{1,\dots,K\})$ | $1/K$ | $(K+1)/2$ / $(K^2-1)/12$ |
| **Continuous Uniform** | $\mathcal{U}(a, b)$, $x\in[a,b]$ | $1/(b-a)$ | $(a+b)/2$ / $(b-a)^2/12$ |
| **Geometric** | $\mathrm{Geom}(p)$, $k\in\{1,2,\dots\}$ | $(1-p)^{k-1}p$ | $1/p$ / $(1-p)/p^2$ |
| **Univariate Gaussian** | $\mathcal{N}(x\mid\mu,\sigma^2)$, $x\in\mathbb{R}$ | $(2\pi\sigma^2)^{-1/2}\exp\!\bigl(-\frac{(x-\mu)^2}{2\sigma^2}\bigr)$ | $\mu$ / $\sigma^2$ |
| **Multivariate Gaussian** | $\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu},\boldsymbol{\Sigma})$, $\boldsymbol{\Sigma}\succ\mathbf{0}$ | $(2\pi)^{-d/2}|\boldsymbol{\Sigma}|^{-1/2}\exp\!\bigl(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\bigr)$ | $\boldsymbol{\mu}$ / $\boldsymbol{\Sigma}$ |

*ML modeling bridges (`Maths-for-ML` §2.3):*
- **Logistic regression:** Unconstrain the log-odds via the sigmoid $\sigma(a) = (1 + e^{-a})^{-1} \in (0,1)$ and set $p(y \mid \mathbf{x}, \boldsymbol{\theta}) = \mathrm{Ber}\!\bigl(y \mid \sigma(\mathbf{w}^\top\mathbf{x} + b)\bigr)$.
- **Gaussian linear regression:** $Y \mid \mathbf{x} \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b,\, \sigma_n^2) \iff y = \mathbf{w}^\top\mathbf{x} + b + \varepsilon$, with noise $\varepsilon \sim \mathcal{N}(0, \sigma_n^2)$.

**Why Gaussians dominate ML:** (1) Central Limit Theorem; (2) **maximum entropy** among all distributions on $\mathbb{R}$ with fixed mean and variance; (3) directly parameterized by mean and covariance; (4) closed under affine maps, conditioning, marginalization, and products.

**Theorem (Affine Closure of Multivariate Gaussians).** If $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with $\mathbf{X} \in \mathbb{R}^d$, $\mathbf{A} \in \mathbb{R}^{m\times d}$, and $\mathbf{b} \in \mathbb{R}^m$, then

$$
\mathbf{Y} = \mathbf{A}\mathbf{X} + \mathbf{b} \sim \mathcal{N}\!\bigl(\mathbf{A}\boldsymbol{\mu} + \mathbf{b},\; \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top\bigr).
$$

*Proof (invertible square case here; general rectangular/singular case proved in one line via Characteristic Functions in §02.2!):*
First, by linearity of expectation: $\mathbb{E}[\mathbf{Y}] = \mathbf{A}\boldsymbol{\mu} + \mathbf{b}$ and $\mathrm{Cov}[\mathbf{Y}] = \mathbb{E}[\mathbf{A}(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top\mathbf{A}^\top] = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top$.
When $\mathbf{A} \in \mathbb{R}^{d\times d}$ is invertible, $\mathbf{x} = g(\mathbf{y}) = \mathbf{A}^{-1}(\mathbf{y} - \mathbf{b})$ has Jacobian $\mathbf{J}_g(\mathbf{y}) = \mathbf{A}^{-1}$. Using the multivariate CVT (§02.2) with $|\det \mathbf{A}^{-1}| = |\det \mathbf{A}|^{-1}$ and $|\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top|^{1/2} = |\det \mathbf{A}|\,|\boldsymbol{\Sigma}|^{1/2}$:
$$\begin{aligned}
p_{\mathbf{Y}}(\mathbf{y}) &= p_{\mathbf{X}}\bigl(\mathbf{A}^{-1}(\mathbf{y}-\mathbf{b})\bigr)\,|\det \mathbf{A}|^{-1} \\
&= \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}|\det\mathbf{A}|}\exp\!\left(-\frac{1}{2}\bigl(\mathbf{A}^{-1}(\mathbf{y}-\mathbf{b}-\mathbf{A}\boldsymbol{\mu})\bigr)^\top\boldsymbol{\Sigma}^{-1}\bigl(\mathbf{A}^{-1}(\mathbf{y}-\mathbf{b}-\mathbf{A}\boldsymbol{\mu})\bigr)\right) \\
&= \frac{1}{(2\pi)^{d/2}|\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{y}-\boldsymbol{\mu}_{\mathbf{Y}})^\top(\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top)^{-1}(\mathbf{y}-\boldsymbol{\mu}_{\mathbf{Y}})\right). \quad \square
\end{aligned}$$

*Sampling trick:* To draw $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, factor $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ (Cholesky), draw $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, and return $\mathbf{X} = \boldsymbol{\mu} + \mathbf{L}\mathbf{Z}$.

**Other Essential ML Distributions (Quick Reference):**
- **Heavy-tailed (robust noise/priors):** Student's $t_\nu$ (finite variance for $\nu > 2$), Cauchy ($t_1$, undefined mean & variance!).
- **Positive-only:** Exponential $\mathrm{Exp}(\lambda)$ ($p(x) = \lambda e^{-\lambda x}$, mean $1/\lambda$, var $1/\lambda^2$ — note rate $\lambda$ vs scale $1/\lambda$!), Gamma / Inverse-Gamma (conjugate variance prior), Chi-squared $\chi^2_k = \mathrm{Gamma}(k/2, 1/2)$ (derived in §02.2), Half-Gaussian.
- **Bounded / Shape-flexible:** Beta (on $[0,1]$, conjugate to Bernoulli/Binomial — Ch. 09), Dirichlet (simplex generalization), Laplace (sharp peak at 0, induces $L_1$/Lasso sparsity).

---

## `02.2` Change-of-Variables Theorem (1D Proof & $d$D Jacobian), Tower Rule, PGF & Characteristic Functions

> **Intuition First:** Suppose you squeeze a rubber sheet printed with ink (probability density). Whenever you squash an area down by half, the ink gets **twice as dark** to keep the total amount of ink equal to $1$. That stretching/squashing factor is the derivative $|dx/dy|$ in 1D and $|\det \mathbf{J}_g(\mathbf{y})|$ in $d$D. Meanwhile, the Tower Rule lets you compute a hard expectation by conditioning on a helper variable, and PGFs/Characteristic Functions convert messy sums of random variables into effortless products.

### Symbol Breakdown

| Symbol | Meaning (Plain English) | Domain / Shape |
|---|---|---|
| $Y = f(X)$, $x = g(y) = f^{-1}(y)$ | Forward transform and its inverse map | $\mathbb{R}^d \to \mathbb{R}^d$ |
| $\mathbf{J}_g(\mathbf{y}) = \frac{\partial g(\mathbf{y})}{\partial \mathbf{y}}$ | Jacobian matrix of the inverse transform $g = f^{-1}$ | $\mathbb{R}^{d\times d}$ |
| $\Gamma(\alpha) = \int_0^\infty u^{\alpha-1}e^{-u}\,\mathrm{d}u$ | Gamma function ($\Gamma(n)=(n-1)!$, $\Gamma(1/2)=\sqrt{\pi}$) | $\alpha > 0 \mapsto (0, \infty)$ |
| $\mathbb{E}[Y \mid X]$ | Conditional expectation (a random variable, function of $X$) | $\mathbb{R}$ |
| $G_X(z) = \mathbb{E}[z^X]$ | Probability generating function (PGF) | $z \in \mathbb{C}$, $|z|\le 1$ |
| $\varphi_X(t) = \mathbb{E}[e^{itX}]$ | Characteristic function (Fourier transform of PDF/PMF) | $t \in \mathbb{R} \mapsto \mathbb{C}$ |

### 1. Discrete Pushforward

If $X$ is discrete and $Y = f(X)$, simply sum the probability mass over every input that lands on $y$:

$$
p_Y(y) = \sum_{x : f(x) = y} p_X(x).
$$

*Quick check:* If $X \sim \mathcal{U}(\{0, 1, \dots, 9\})$ and $Y = X \bmod 2$ (odd $\mapsto 1$, even $\mapsto 0$), then $p_Y(1) = 5/10 = 1/2$ and $p_Y(0) = 5/10 = 1/2$.

### 2. 1D Change-of-Variables Theorem (Full Proof + Many-to-One Case)

**Theorem (1D Invertible CVT).** Let $X$ be a continuous RV with PDF $p_X$, and let $Y = f(X)$ where $f$ is differentiable and strictly monotonic with inverse $g = f^{-1}$ ($x = g(y)$). Then

$$
p_Y(y) = p_X\bigl(g(y)\bigr)\left|\frac{\mathrm{d}g(y)}{\mathrm{d}y}\right| = p_X(x)\left|\frac{\mathrm{d}x}{\mathrm{d}y}\right|.
$$

*Proof:*
- **Case 1 ($f$ strictly increasing):** $f(X) \le y \iff X \le g(y)$, so
  $$F_Y(y) = P(Y \le y) = P(X \le g(y)) = F_X\bigl(g(y)\bigr).$$
  Differentiating via the chain rule (and FTC) yields $p_Y(y) = F_X'(g(y))\,g'(y) = p_X(g(y))\,g'(y)$. Since $g$ is increasing, $g'(y) \ge 0$, so $g'(y) = |g'(y)|$.
- **Case 2 ($f$ strictly decreasing):** The inequality flips: $f(X) \le y \iff X \ge g(y)$, so
  $$F_Y(y) = P(X \ge g(y)) = 1 - F_X\bigl(g(y)\bigr).$$
  Differentiating gives $p_Y(y) = -p_X(g(y))\,g'(y)$. Since $g$ is decreasing, $g'(y) \le 0$, so $-g'(y) = |g'(y)|$.

Both cases unify as $p_Y(y) = p_X(g(y))\left|\frac{\mathrm{d}g(y)}{\mathrm{d}y}\right|$. $\square$

**Many-to-One Extension (`3F3/Probability.md` §III.1):** If $f$ is not globally invertible, and the equation $f(x) = y$ has distinct roots $x_1, \dots, x_m$ with $f'(x_k) \neq 0$, add the contributions from each local monotonic branch:

$$
p_Y(y) = \sum_{k=1}^{m} \frac{p_X(x_k)}{\bigl|f'(x_k)\bigr|}.
$$

*(Source Fix: `3F3/Probability.md` L106 wrote $\mathrm{d}g^{-1}/\mathrm{d}x$ instead of $\bigl|\mathrm{d}g^{-1}(y)/\mathrm{d}y\bigr|$ — fixed above.)*

> **Worked Example 2 — Deriving $\chi^2_1$ from $Z = X^2$:**
> Let $X \sim \mathcal{N}(0, 1)$ and $Y = X^2$ ($y > 0$). Here $f(x) = x^2$ is 2-to-1 with roots $x_1 = +\sqrt{y}$ and $x_2 = -\sqrt{y}$, and $|f'(x_k)| = 2|x_k| = 2\sqrt{y}$:
> $$p_Y(y) = \frac{p_X(\sqrt{y})}{2\sqrt{y}} + \frac{p_X(-\sqrt{y})}{2\sqrt{y}} = 2 \cdot \frac{1}{2\sqrt{y}} \cdot \frac{1}{\sqrt{2\pi}} e^{-y/2} = \frac{1}{\sqrt{2\pi}}\, y^{-1/2} e^{-y/2}, \qquad y > 0.$$
> Since $\Gamma(1/2) = \sqrt{\pi}$, this matches the $\chi^2_k$ PDF $p_{\chi^2_k}(z) = \dfrac{1}{2^{k/2}\Gamma(k/2)}\,z^{k/2 - 1} e^{-z/2}$ at $k = 1$! *(Notice $p_Y(y) \to +\infty$ as $y \to 0^+$ — PDFs can exceed $1$ as long as their integral equals $1$!)* $\checkmark$

### 3. Multivariate Jacobian CVT & Box–Muller Derivation

**Theorem ($d$D Change-of-Variables).** Let $\mathbf{X} \in \mathbb{R}^d$ have PDF $p_{\mathbf{X}}$, and let $\mathbf{Y} = f(\mathbf{X})$ be a smooth bijection (diffeomorphism) with inverse $\mathbf{x} = g(\mathbf{y}) = f^{-1}(\mathbf{y})$. Conservation of probability over any region $B$ and its preimage $A = g(B)$ requires $\int_B p_{\mathbf{Y}}(\mathbf{y})\,\mathrm{d}\mathbf{y} = \int_A p_{\mathbf{X}}(\mathbf{x})\,\mathrm{d}\mathbf{x} = \int_B p_{\mathbf{X}}(g(\mathbf{y}))\,|\det \mathbf{J}_g(\mathbf{y})|\,\mathrm{d}\mathbf{y}$, hence:

$$
p_{\mathbf{Y}}(\mathbf{y}) = p_{\mathbf{X}}\bigl(g(\mathbf{y})\bigr)\,\bigl|\det \mathbf{J}_g(\mathbf{y})\bigr|.
$$

*(Note `Maths-for-ML/chapters/probability.tex` L610–612 typo `J_q` fixed to `J_g` under `E-P2-14`. This exact formula is the engine of **Normalizing Flows** in Ch. 15!)*

> **Worked Derivation — Box–Muller Transform (`Maths-for-ML/tutorials/probability.ipynb` Cell 9):**
> Computers generate uniform numbers $U, V \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, 1)$. Define
> $$R = \sqrt{-2\ln U}, \qquad \Theta = 2\pi V, \qquad X_1 = R\cos\Theta, \qquad X_2 = R\sin\Theta.$$
> Prove that $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$.
>
> **Step 1 (Inverse map):** From $(x_1, x_2)$ recover $(r, \theta)$ via $r^2 = x_1^2 + x_2^2$, and then recover $(u, v)$:
> $$u = e^{-(x_1^2 + x_2^2)/2} = e^{-r^2/2}, \qquad v = \frac{\theta}{2\pi} = \frac{1}{2\pi}\operatorname{atan2}(x_2, x_1).$$
> **Step 2 (Jacobian determinant):** By the chain rule, $\det \frac{\partial(u,v)}{\partial(x_1,x_2)} = \det \frac{\partial(u,v)}{\partial(r,\theta)} \cdot \det \frac{\partial(r,\theta)}{\partial(x_1,x_2)}$.
> - Forward polar Jacobian from §02.0 gives $\det \frac{\partial(x_1,x_2)}{\partial(r,\theta)} = r \implies \det \frac{\partial(r,\theta)}{\partial(x_1,x_2)} = \frac{1}{r}$.
> - Map $(r,\theta) \mapsto (u,v)$ is diagonal: $\frac{\partial u}{\partial r} = -r e^{-r^2/2}$, $\frac{\partial v}{\partial \theta} = \frac{1}{2\pi}$, so $\left|\det \frac{\partial(u,v)}{\partial(r,\theta)}\right| = \frac{r}{2\pi} e^{-r^2/2}$.
> - Multiplying cancels $r$:
>   $$\left|\det \frac{\partial(u,v)}{\partial(x_1,x_2)}\right| = \frac{r}{2\pi} e^{-r^2/2} \cdot \frac{1}{r} = \frac{1}{2\pi} e^{-(x_1^2 + x_2^2)/2}.$$
> **Step 3 (Apply CVT):** Since $p_{U,V}(u,v) = 1$ on $(0,1)^2$,
> $$p_{X_1, X_2}(x_1, x_2) = 1 \cdot \frac{1}{2\pi} e^{-(x_1^2 + x_2^2)/2} = \left(\frac{1}{\sqrt{2\pi}} e^{-x_1^2/2}\right)\!\left(\frac{1}{\sqrt{2\pi}} e^{-x_2^2/2}\right).$$
> Because the joint PDF factorizes into two standard Gaussians, $X_1 \perp\!\!\!\perp X_2$ and $X_1, X_2 \sim \mathcal{N}(0, 1)$! $\checkmark$ *(Note: Guard $U > 0$ numerically so $\ln U$ never returns $-\infty$.)*

### 4. The Tower Rule (Law of Iterated Expectations) & Law of Total Variance

The conditional expectation $\mathbb{E}[Y \mid X]$ is a **random variable** (it depends on the random outcome of $X$): given $X = x$, its value is $\mathbb{E}[Y \mid X = x] = \sum_y y\,p_{Y\mid X}(y\mid x)$ (or $\int y\,p_{Y\mid X}(y\mid x)\,\mathrm{d}y$).

**Theorem (Tower Rule — `3F3/Probability.md` §V.6).** Assuming $\mathbb{E}[|Y|] < \infty$,

$$
\mathbb{E}\bigl[\mathbb{E}[Y \mid X]\bigr] = \mathbb{E}[Y].
$$

*Proof (discrete case; replace sums with integrals for continuous):*
$$\begin{aligned}
\mathbb{E}\bigl[\mathbb{E}[Y \mid X]\bigr] &= \sum_{x} \mathbb{E}[Y \mid X = x]\,p_X(x) \\
&= \sum_{x} \left(\sum_{y} y\,\frac{p_{X,Y}(x, y)}{p_X(x)}\right) p_X(x) \\
&= \sum_{y} y \underbrace{\left(\sum_{x} p_{X,Y}(x, y)\right)}_{p_Y(y)} = \sum_{y} y\,p_Y(y) = \mathbb{E}[Y]. \quad \square
\end{aligned}$$

**Corollary (Law of Total Variance / Eve's Law):** Decomposing $Y - \mathbb{E}[Y] = (Y - \mathbb{E}[Y\mid X]) + (\mathbb{E}[Y\mid X] - \mathbb{E}[Y])$, the cross term vanishes by the Tower Rule, leaving:

$$
\mathrm{Var}[Y] = \underbrace{\mathbb{E}\bigl[\mathrm{Var}[Y \mid X]\bigr]}_{\text{aleatoric (within-group)}} + \underbrace{\mathrm{Var}\bigl[\mathbb{E}[Y \mid X]\bigr]}_{\text{epistemic (between-group)}}.
$$

*(This exact decomposition reappears in Ch. 12 for Bayesian Deep Learning uncertainty quantification and Ch. 24 for Sobol sensitivity analysis!)*

> **Worked Numerical Example 3 — Tower Rule & Total Variance:**
> A coin with random bias $X \in \{0.2, 0.8\}$ (each with probability $1/2$) is flipped $n = 10$ times; let $Y \mid X = x \sim \mathrm{Bin}(10, x)$.
> - $\mathbb{E}[Y \mid X] = 10X \implies \mathbb{E}[Y] = \mathbb{E}[10X] = 10(0.5) = 5$.
> - $\mathrm{Var}[Y \mid X] = 10X(1-X) = 10(0.16) = 1.6$ for both $X=0.2$ and $X=0.8$, so $\mathbb{E}[\mathrm{Var}[Y\mid X]] = 1.6$.
> - $\mathrm{Var}[\mathbb{E}[Y\mid X]] = \mathrm{Var}[10X] = 100\,\mathrm{Var}[X] = 100\bigl(\frac{1}{2}(0.2-0.5)^2 + \frac{1}{2}(0.8-0.5)^2\bigr) = 100(0.09) = 9.0$.
> - Total variance: $\mathrm{Var}[Y] = 1.6 + 9.0 = 10.6$ (much larger than $\mathrm{Bin}(10, 0.5)$'s variance of $2.5$!). $\checkmark$

### 5. Probability Generating Functions (PGFs)

For a non-negative integer-valued RV $X \in \{0, 1, 2, \dots\}$, define its **PGF**:

$$
G_X(z) = \mathbb{E}[z^X] = \sum_{k=0}^{\infty} z^k p_X(k), \qquad |z| \le 1.
$$

*(For continuous RVs, $\mathbb{E}[z^X]$ defines a generating function on appropriate regions of $z$, though characteristic functions below are far safer because they always converge!)*

Key properties:
1. **Normalization:** $G_X(1) = \mathbb{E}[1^X] = 1$.
2. **Recovering PMF:** $p_X(k) = \dfrac{G_X^{(k)}(0)}{k!}$ (power-series coefficient extraction).
3. **Factorial moments:** $G_X'(1) = \mathbb{E}[X]$ and $G_X''(1) = \mathbb{E}[X(X-1)]$, so $\mathrm{Var}[X] = G_X''(1) + G_X'(1) - [G_X'(1)]^2$. *(Source fix: `3F3/Probability.md` L217 omitted evaluating at $z=1$.)*
4. **Independent sums & scaling:** If $X \perp\!\!\!\perp Y$, $G_{X+Y}(z) = \mathbb{E}[z^X z^Y] = G_X(z)\,G_Y(z)$, and $G_{aX}(z) = G_X(z^a)$.

> **Worked Example 4 — PGF of Binomial & Poisson:**
> - **Bernoulli($p$):** $G_X(z) = (1-p) + pz$. For $S = \sum_{j=1}^n X_j \sim \mathrm{Bin}(n, p)$, independence gives $G_S(z) = (1 - p + pz)^n$. Differentiating: $G_S'(1) = np$ and $G_S''(1) = n(n-1)p^2 \implies \mathrm{Var}[S] = n(n-1)p^2 + np - (np)^2 = np(1-p)$. $\checkmark$
> - **Poisson($\lambda$):** $G_X(z) = \sum_{k=0}^\infty e^{-\lambda}\frac{(\lambda z)^k}{k!} = e^{\lambda(z-1)}$. Thus if $X\sim\mathrm{Pois}(\lambda_1)$ and $Y\sim\mathrm{Pois}(\lambda_2)$ independently, $G_{X+Y}(z) = e^{(\lambda_1+\lambda_2)(z-1)} \implies X + Y \sim \mathrm{Pois}(\lambda_1 + \lambda_2)$! $\checkmark$

### 6. Characteristic Functions (Univariate & Multivariate)

The **characteristic function** replaces $z$ with $e^{it}$ ($t \in \mathbb{R}$), guaranteeing $|e^{itX}| = 1$ so **the expectation always exists for every random variable on Earth** (even Cauchy, which has no mean or MGF!):

$$
\varphi_X(t) = \mathbb{E}[e^{itX}] = G_X(e^{it}) = \int_{-\infty}^{\infty} e^{itx}\,p_X(x)\,\mathrm{d}x, \qquad \varphi_{\mathbf{X}}(\mathbf{t}) = \mathbb{E}[e^{i\mathbf{t}^\top \mathbf{X}}].
$$

Key properties:
1. **Uniqueness & Fourier inversion:** $\varphi_X = \varphi_Y$ iff $X$ and $Y$ have the same distribution. If $\int_{-\infty}^\infty |\varphi_X(t)|\,\mathrm{d}t < \infty$, the continuous PDF is recovered by
   $$p_X(x) = \frac{1}{2\pi}\int_{-\infty}^{\infty} e^{-itx}\,\varphi_X(t)\,\mathrm{d}t.$$
2. **Moment generation:** If $\mathbb{E}[|X|^k] < \infty$, then $\varphi_X^{(k)}(0) = i^k\,\mathbb{E}[X^k]$, i.e. $\mathbb{E}[X^k] = (-i)^k\,\varphi_X^{(k)}(0)$.
3. **Affine transformation:** $\varphi_{\mathbf{A}\mathbf{X}+\mathbf{b}}(\mathbf{t}) = \mathbb{E}[e^{i\mathbf{t}^\top(\mathbf{A}\mathbf{X}+\mathbf{b})}] = e^{i\mathbf{t}^\top\mathbf{b}}\,\varphi_{\mathbf{X}}(\mathbf{A}^\top\mathbf{t})$.
4. **Independence:** For independent $X, Y$, $\varphi_{aX + bY}(t) = \varphi_X(at)\,\varphi_Y(bt)$.

**Multivariate Gaussian Characteristic Function (One-Line Proof of General Affine Closure):**
For $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, independence gives $\varphi_{\mathbf{Z}}(\mathbf{u}) = \prod_{k=1}^d \varphi_{Z_k}(u_k)$. For scalar $Z \sim \mathcal{N}(0,1)$, completing the square in the exponent:
$$\varphi_Z(u) = \int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}z^2 + iuz}\,\mathrm{d}z = e^{-u^2/2}\underbrace{\int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}(z-iu)^2}\,\mathrm{d}z}_{1} = e^{-u^2/2}.$$
Hence $\varphi_{\mathbf{Z}}(\mathbf{u}) = \exp\!\left(-\frac{1}{2}\|\mathbf{u}\|_2^2\right)$. Writing $\mathbf{X} = \boldsymbol{\mu} + \mathbf{S}\mathbf{Z}$ with $\mathbf{S}\mathbf{S}^\top = \boldsymbol{\Sigma}$ and applying the affine identity:
$$\varphi_{\mathbf{X}}(\mathbf{t}) = e^{i\mathbf{t}^\top\boldsymbol{\mu}}\,\varphi_{\mathbf{Z}}(\mathbf{S}^\top\mathbf{t}) = \exp\!\left(i\mathbf{t}^\top\boldsymbol{\mu} - \frac{1}{2}\mathbf{t}^\top\mathbf{S}\mathbf{S}^\top\mathbf{t}\right) = \exp\!\left(i\mathbf{t}^\top\boldsymbol{\mu} - \frac{1}{2}\mathbf{t}^\top\boldsymbol{\Sigma}\mathbf{t}\right).$$
Now let $\mathbf{Y} = \mathbf{A}\mathbf{X} + \mathbf{b}$ for **any** matrix $\mathbf{A} \in \mathbb{R}^{m\times d}$ (even rectangular or singular!):
$$\varphi_{\mathbf{Y}}(\mathbf{t}) = e^{i\mathbf{t}^\top\mathbf{b}}\,\varphi_{\mathbf{X}}(\mathbf{A}^\top\mathbf{t}) = \exp\!\left(i\mathbf{t}^\top(\mathbf{A}\boldsymbol{\mu}+\mathbf{b}) - \frac{1}{2}\mathbf{t}^\top(\mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top)\mathbf{t}\right),$$
which is uniquely the characteristic function of $\mathcal{N}(\mathbf{A}\boldsymbol{\mu}+\mathbf{b},\, \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top)$! $\square$

*(Bonus: Setting $t$ in $\varphi_Z(t) = e^{-t^2/2} = 1 - \frac{t^2}{2} + \frac{t^4}{8} - \cdots$ and matching $\frac{\varphi_Z^{(4)}(0)}{4!} = \frac{1}{8}$ immediately gives $\mathbb{E}[Z^4] = 4!/8 = 3$ — kurtosis of a standard normal!)*

---

## `02.3` Markov Chains, Chapman–Kolmogorov, Birth–Death, Brownian Fokker–Planck PDE & WSS/ARMA

> **Intuition First:** A **stochastic process** $\{X_t : t \in T\}$ is a random function of time. Without structure, tracking the joint distribution of $X_0, X_1, \dots, X_T$ explodes exponentially. Two simplifying assumptions tame it: (1) **Markov property** — *the future depends on the past only through the present*; (2) **Wide-Sense Stationarity (WSS)** — *the mean and autocorrelation never drift over time*, which unlocks frequency-domain analysis (PSD) and AR/MA/ARMA filters.

### Symbol Breakdown

| Symbol | Meaning (Plain English) | Domain / Shape |
|---|---|---|
| $\mathcal{S}$ | State space of a Markov chain | Finite/countable set |
| $\mathbf{P}$ | Discrete-time row-stochastic transition matrix ($P_{jk} = P(X_{t+1}=k \mid X_t=j)$) | $\mathbb{R}^{|\mathcal{S}|\times |\mathcal{S}|}$ |
| $\boldsymbol{\pi}^{(n)}$ | Distribution **column** vector over states at step $n$ ($\boldsymbol{\pi}^{(n)\top}$ row) | $\Delta_{|\mathcal{S}|}$ (sums to 1) |
| $\mathbf{Q}$ | Continuous-time Markov generator **rate** matrix (rows sum to $0$) | $\mathbb{R}^{|\mathcal{S}|\times|\mathcal{S}|}$ |
| $f(x, t)$ / $p(x, t)$ | Particle/probability density at position $x$ and time $t$ | $[0, \infty)$ |
| $D, W_t$ | Diffusion coefficient and Wiener process (Brownian motion) | $D > 0$, $W_t \in \mathbb{R}$ |
| $R_X(k), S_X(e^{i\omega})$ | WSS autocorrelation at lag $k$ and Power Spectral Density (PSD) | $\mathbb{R}$, $[0, \infty)$ |

### 1. Discrete-Time Finite Markov Chains

A discrete-time process $\{X_t\}_{t\ge 0}$ on $\mathcal{S}$ satisfies the **Markov property** if for all $t \ge 0$,

$$
P(X_{t+1} = k \mid X_0 = j_0, \dots, X_t = j) = P(X_{t+1} = k \mid X_t = j).
$$

If these transition probabilities do not depend on $t$, the chain is **time-homogeneous**, encoded in the **row-stochastic transition matrix** $\mathbf{P}$:

$$
P_{jk} = P(X_{t+1} = k \mid X_t = j) \ge 0, \qquad \sum_{k \in \mathcal{S}} P_{jk} = 1 \quad (\text{every row sums to } 1).
$$

*(Note: `3F3/Random Processes.md` writes $Q$ for this matrix; we standardize on $\mathbf{P}$ to avoid clashing with the continuous-time rate matrix $\mathbf{Q}$ below.)*

**Chapman–Kolmogorov Equations (Proof).** Let $P_{jk}^{(n)} = P(X_{t+n} = k \mid X_t = j)$. For any split $0 \le s \le n$, partition over the intermediate state $X_{t+s} = l$ using the Law of Total Probability and the Markov property:

$$
P_{jk}^{(n)} = \sum_{l \in \mathcal{S}} P(X_{t+n} = k \mid X_{t+s} = l,\, X_t = j)\,P(X_{t+s} = l \mid X_t = j) = \sum_{l \in \mathcal{S}} P_{jl}^{(s)} P_{lk}^{(n-s)} = \bigl(\mathbf{P}^s \mathbf{P}^{n-s}\bigr)_{jk}.
$$

By induction, $\mathbf{P}^{(n)} = \mathbf{P}^n$! Thus the row distribution evolves as $\boldsymbol{\pi}^{(n)\top} = \boldsymbol{\pi}^{(0)\top}\mathbf{P}^n$.

**Stationary Distribution & Eigenvalue Bounds.** A probability vector $\boldsymbol{\pi}$ is **stationary** (invariant) if

$$
\boldsymbol{\pi}^\top \mathbf{P} = \boldsymbol{\pi}^\top \qquad \Longleftrightarrow \qquad \mathbf{P}^\top \boldsymbol{\pi} = \boldsymbol{\pi}.
$$

**Theorem (Eigenvalues of Row-Stochastic $\mathbf{P}$):**
1. $\lambda = 1$ is always an eigenvalue of $\mathbf{P}$ (since $\mathbf{P}\mathbf{1} = \mathbf{1}$).
2. Every eigenvalue satisfies $|\lambda| \le 1$.
*Proof of (2):* Let $\mathbf{P}\mathbf{v} = \lambda\mathbf{v}$ ($\mathbf{v} \neq \mathbf{0}$) and choose index $j$ maximizing $|v_j| > 0$. By the triangle inequality:
$$|\lambda|\,|v_j| = \left|\sum_k P_{jk} v_k\right| \le \sum_k P_{jk} |v_k| \le \left(\sum_k P_{jk}\right) |v_j| = |v_j| \implies |\lambda| \le 1. \quad \square$$

**Structural Classification:**
- **Communicate ($j \leftrightarrow k$):** $\exists m, n \ge 0$ with $(\mathbf{P}^m)_{jk} > 0$ and $(\mathbf{P}^n)_{kj} > 0$.
- **Irreducible:** All states in $\mathcal{S}$ communicate with one another. A finite irreducible chain has a **unique** stationary distribution $\boldsymbol{\pi}$.
- **Recurrent vs. Transient:** A subset $\tilde{\mathcal{S}} \subseteq \mathcal{S}$ is closed/recurrent if all pairs inside communicate and probability cannot leak out ($P_{jk}^i = 0$ for $j\in\tilde{\mathcal{S}}, k\notin\tilde{\mathcal{S}}$). States outside recurrent sets are transient (revisited only finitely often). A recurrent state is *positive recurrent* if its expected return time is finite (always true for finite $\mathcal{S}$).
- **Periodicity:** The period of state $k$ is $d(k) = \gcd\{i \ge 1 : (\mathbf{P}^i)_{kk} > 0\}$ *(fixing `3M1` L74 `$i \ge 0$` → `$i \ge 1$`)*. State $k$ is **aperiodic** if $d(k) = 1$ (e.g., if $P_{kk} > 0$, or both $(\mathbf{P}^i)_{kk} > 0$ and $(\mathbf{P}^{i+1})_{kk} > 0$).
- **Ergodic Convergence Theorem:** An irreducible, aperiodic, positive-recurrent chain (called **regular ergodic** on finite $\mathcal{S}$) converges to its unique $\boldsymbol{\pi}$ from *every* initial state, puts positive mass on every state ($\pi_k > 0$), and satisfies the ergodic theorem: time averages $\frac{1}{T}\sum_{t=1}^T f(X_t) \to \mathbb{E}_{\boldsymbol{\pi}}[f(X)]$. The **mixing rate** is controlled by the second-largest eigenvalue modulus $|\lambda_2| < 1$.

**Detailed Balance (Reversibility) $\implies$ Stationarity.** A distribution $\boldsymbol{\pi}$ and transition matrix $\mathbf{P}$ satisfy **detailed balance** if

$$
\pi_j P_{jk} = \pi_k P_{kj} \qquad \forall j, k \in \mathcal{S}.
$$

*Proof:* Sum over $j$: $\sum_j \pi_j P_{jk} = \sum_j \pi_k P_{kj} = \pi_k \sum_j P_{kj} = \pi_k \cdot 1 = \pi_k$. In vector form, $\boldsymbol{\pi}^\top \mathbf{P} = \boldsymbol{\pi}^\top$! $\square$ *(Detailed balance is the cornerstone of Metropolis–Hastings in §02.4 and Ch. 13.)*

> **Worked Numerical Example 5 — 2-State Weather Chain:**
> Suppose $\mathbf{P} = \begin{bmatrix} 0.7 & 0.3 \\ 0.4 & 0.6 \end{bmatrix}$ (Sun, Rain).
> - **Eigenvalues:** $\operatorname{tr}(\mathbf{P}) = 1.3$, $\det(\mathbf{P}) = 0.42 - 0.12 = 0.30 \implies \lambda_1 = 1$, $\lambda_2 = 0.3$. Since $|\lambda_2| = 0.3$, any starting distribution loses $70\%$ of its distance to $\boldsymbol{\pi}$ every single step!
> - **Detailed balance:** $\pi_1 (0.3) = \pi_2 (0.4)$ and $\pi_1 + \pi_2 = 1 \implies \boldsymbol{\pi} = \begin{bmatrix} 4/7 \\ 3/7 \end{bmatrix} \approx \begin{bmatrix} 0.5714 \\ 0.4286 \end{bmatrix}$.
> - **Check $\boldsymbol{\pi}^\top\mathbf{P}$:** $\frac{4}{7}(0.7) + \frac{3}{7}(0.4) = \frac{2.8 + 1.2}{7} = \frac{4}{7}$; $\frac{4}{7}(0.3) + \frac{3}{7}(0.6) = \frac{1.2 + 1.8}{7} = \frac{3}{7}$. $\checkmark$

### 2. Continuous-Time Markov Chains: Yule–Furry Birth & Birth–Death Processes

In continuous time, probability evolves over infinitesimal windows $\Delta t \to 0$ using a **transition rate matrix** $\mathbf{Q}$ whose **rows sum to zero** (conserving total probability mass): $\frac{\mathrm{d}\boldsymbol{\pi}(t)^\top}{\mathrm{d}t} = \boldsymbol{\pi}(t)^\top \mathbf{Q}$.

1. **Pure Birth (Yule–Furry) Process (`3M1` §II.1):** Each cell divides independently at rate $\lambda > 0$ per unit time, starting from $n(0) = n_0 \ge 1$ cells. Letting $P_n(t) = P(n(t) = n)$:
   $$P_n(t + \Delta t) = P_n(t)\bigl(1 - n\lambda\Delta t\bigr) + P_{n-1}(t)\bigl((n-1)\lambda\Delta t\bigr) + o(\Delta t).$$
   Rearranging and taking $\Delta t \to 0$ gives the **forward Kolmogorov ODEs**:
   $$\frac{\mathrm{d}P_n(t)}{\mathrm{d}t} = -n\lambda P_n(t) + (n-1)\lambda P_{n-1}(t), \qquad \mathbf{Q} = \begin{bmatrix} -\lambda & \lambda & 0 & \cdots \\ 0 & -2\lambda & 2\lambda & \cdots \\ 0 & 0 & -3\lambda & \ddots \\ \vdots & \vdots & \ddots & \ddots \end{bmatrix}.$$
   **Exact negative-binomial solution** (check at $n = n_0$: $P_{n_0}' = -n_0\lambda P_{n_0} \implies P_{n_0}(t) = e^{-\lambda n_0 t}$, and verify by induction!):
   $$P_n(t) = \binom{n - 1}{n - n_0} e^{-\lambda n_0 t}\bigl(1 - e^{-\lambda t}\bigr)^{n - n_0}, \qquad n \ge n_0.$$
   Its mean matches the deterministic ODE $n(t) = n_0 e^{\lambda t}$, and there is **no** stationary distribution (population grows unboundedly).

2. **Birth–Death Process:** Add a per-cell death rate $\mu > 0$:
   $$P_n(t + \Delta t) = P_n(t)\bigl(1 - n(\lambda + \mu)\Delta t\bigr) + P_{n-1}(t)\bigl((n-1)\lambda\Delta t\bigr) + P_{n+1}(t)\bigl((n+1)\mu\Delta t\bigr) + o(\Delta t),$$
   yielding $\dfrac{\mathrm{d}P_n}{\mathrm{d}t} = -n(\lambda+\mu)P_n + (n-1)\lambda P_{n-1} + (n+1)\mu P_{n+1}$ (with absorbing state $n=0$ where $P_0'(t) = \mu P_1(t)$). Setting $\frac{\mathrm{d}P_n}{\mathrm{d}t} = 0$ defines the stationary balance equations when they admit a normalizable solution (e.g., in M/M/1 queueing where rates are constant $\lambda, \mu$).

### 3. 1D Brownian Motion & the Fokker–Planck PDE

*(Text diagram replacing skipped `particle-movement.png` `[UNVERIFIED / SKIPPED]`):*
```text
   at time t:            ...   x - Δ  <----  x  ---->  x + Δ   ...
   jump prob p(Δ):             [arrives at x if jump = -Δ from x+Δ]
   at time t + τ:        f(x, t+τ) = ∫ f(x+Δ, t) p(-Δ) dΔ
```

**Derivation of the Simple Diffusion (Fokker–Planck) PDE (`3M1` §II.2):**
Let $f(x, t)$ be a smooth particle density at position $x$ and time $t$, and let $p(\Delta)$ be the position-independent PDF of displacement $\Delta$ over a tiny time step $\tau$. By continuous Chapman–Kolmogorov:

$$
f(x, t + \tau) = \int_{-\infty}^{\infty} f(x + \Delta, t)\,p(-\Delta)\,\mathrm{d}\Delta.
$$

Assume $p(\Delta)$ is symmetric ($p(-\Delta) = p(\Delta)$, so $\int \Delta\,p(\Delta)\,\mathrm{d}\Delta = 0$ and $\int p(\Delta)\,\mathrm{d}\Delta = 1$). Expand $f(x+\Delta, t)$ and $f(x, t+\tau)$ via Taylor's theorem (§02.0):

$$
f(x, t) + \tau\frac{\partial f}{\partial t} + O(\tau^2) = \int_{-\infty}^{\infty} \left(f(x, t) + \Delta\frac{\partial f}{\partial x} + \frac{\Delta^2}{2}\frac{\partial^2 f}{\partial x^2} + O(\Delta^3)\right) p(\Delta)\,\mathrm{d}\Delta = f(x, t) + \frac{\partial^2 f}{\partial x^2}\int_{-\infty}^{\infty} \frac{\Delta^2}{2} p(\Delta)\,\mathrm{d}\Delta + \cdots.
$$

Cancelling $f(x, t)$, dividing by $\tau$, and taking $\tau \to 0$ with **diffusion constant** $D = \lim_{\tau\to 0}\frac{1}{2\tau}\int_{-\infty}^{\infty}\Delta^2 p(\Delta)\,\mathrm{d}\Delta \in (0, \infty)$ yields the **diffusion / heat / Fokker–Planck PDE**:

$$
\frac{\partial f(x, t)}{\partial t} = D\,\frac{\partial^2 f(x, t)}{\partial x^2}.
$$

Its fundamental solution starting from a point mass at $x = 0$ ($t = 0$) is a spreading Gaussian: $f(x, t) = \frac{1}{\sqrt{4\pi D t}}\exp\!\left(-\frac{x^2}{4Dt}\right)$ (variance grows linearly as $\mathrm{Var}[X_t] = 2Dt$!).

**Wiener Process ($W_t$) Axioms:** A standard Wiener process (Brownian motion) satisfies $W_0 = 0$ and:
1. **Independent increments:** $W_t - W_s$ is independent of $\{W_r : r \le s\}$ for $0 \le s \le t$.
2. **Stationary increments:** The distribution of $W_{t+s} - W_s$ depends only on $t$.
3. **Gaussianity:** $W_t \sim \mathcal{N}(0, t)$, so $\mathbb{E}[W_t] = 0$ and $\mathrm{Cov}(W_t, W_s) = \mathbb{E}[W_t W_s] = \min(t, s)$. *(Source note: `3M1` L211 writes $2\alpha\min(t,s)$, which is the scaled Brownian motion $\sqrt{2\alpha}\,W_t$ with diffusion $D = \alpha$.)*
4. **Continuity:** Sample paths $t \mapsto W_t$ are continuous almost surely (yet nowhere differentiable!).

**General 1D Fokker–Planck PDEs:** For an SDE $\mathrm{d}X_t = a(X_t)\,\mathrm{d}t + \sqrt{2D}\,\mathrm{d}W_t$, the probability density $p(x,t)$ satisfies $\frac{\partial p}{\partial t} = -\frac{\partial}{\partial x}\bigl(a(x)p\bigr) + D\frac{\partial^2 p}{\partial x^2}$:
- **Wiener process with drift $a(x) = \mu$:** $\dfrac{\partial p}{\partial t} = -\mu\,\dfrac{\partial p}{\partial x} + D\,\dfrac{\partial^2 p}{\partial x^2}$. *(Source Fix on `3M1` L217: writing $+m\,\partial_x p$ corresponds to drift $-m$, i.e. $\mathrm{d}X_t = -m\,\mathrm{d}t + \sqrt{2D}\,\mathrm{d}W_t$! Always check: if a peak moves right with $\mu > 0$, on the left slope $\partial_x p > 0$ so $p$ must decrease ($\partial_t p < 0$) — hence the **minus** sign!)*
- **Ornstein–Uhlenbeck (mean-reverting) process $a(x) = -\beta x$ ($\beta > 0$), diffusion $B$:**
  $$\frac{\partial p}{\partial t} = \frac{\partial}{\partial x}\bigl(\beta x\,p(x, t)\bigr) + \frac{\partial^2}{\partial x^2}\bigl(B\,p(x, t)\bigr).$$
  *(Sign check: setting $\partial_t p = 0$ gives $\beta x p + B \partial_x p = 0 \implies p_\infty(x) \propto \exp\!\bigl(-\frac{\beta x^2}{2B}\bigr) = \mathcal{N}(0, B/\beta)$ — exact Gaussian stationary distribution!)*

*(Forward pointer: In **Ch. 13**, we apply Fokker–Planck to overdamped Langevin dynamics — and fix `E-P0-14`, the drift sign flip in `4M24.tex` L487!)*

### 4. Wide-Sense Stationarity (WSS), AR/MA/ARMA & Power Spectral Density (PSD)

A discrete-time process $\{X_t\}_{t\in\mathbb{Z}}$ is:
- **Strictly stationary** if $(X_0, \dots, X_k) \stackrel{d}{=} (X_m, \dots, X_{m+k})$ for all $m, k$.
- **Wide-Sense Stationary (WSS)** if $\mathbb{E}[X_t] = \mu$ (constant) and the **autocorrelation** $R_X(t, t+k) = \mathbb{E}[X_t X_{t+k}]$ depends only on lag $k$, written $R_X(k)$, with $R_X(0) = \mathbb{E}[X_t^2] < \infty$.
  *Properties of $R_X(k)$:* (1) even: $R_X(-k) = R_X(k)$; (2) $R_X(0) \ge 0$; (3) bounded: $|R_X(k)| \le R_X(0)$ (by Cauchy–Schwarz). Every strictly stationary process with finite second moment is WSS (converse holds for Gaussians).
- **White noise** $\{W_t\}$: Zero-mean WSS with $R_W(k) = \sigma_W^2\,\delta_{k,0}$ *(fixing `3F3` L89/97/108 typo $\omega_W^2 \to \sigma_W^2$)*.

**Canonical Linear Time-Series Models** (driven by white noise $W_t$):
- **$\mathrm{AR}(p)$ (Autoregressive):** $X_t = \sum_{j=1}^p a_j X_{t-j} + W_t$. For $\mathrm{AR}(1)$ ($X_t = a X_{t-1} + W_t$), the causal WSS condition is **$|a| < 1$** *(Source Fix on `3F3/Random Processes.md` L95: wrote `a < 1`, missing absolute value — $a = -1.5$ explodes!)*.
- **$\mathrm{MA}(q)$ (Moving Average):** $X_t = W_t + \sum_{j=1}^q b_j W_{t-j}$. Always WSS for any finite $b_j$.
- **BIBO-stable LTI system:** $Y_t = \sum_{k=-\infty}^{\infty} h_k X_{t-k}$ with $\sum_k |h_k| < \infty$ preserves WSS.
- **$\mathrm{ARMA}(p, q)$:** $X_t = \sum_{j=1}^p a_j X_{t-j} + \sum_{j=0}^q b_j W_{t-j}$ (usually $b_0 = 1$). When the AR roots lie outside the unit circle, $\mathrm{ARMA}(p,q)$ is the output of a stable LTI filter driven by white noise, hence WSS.

**Power Spectral Density (PSD).** The PSD of a WSS process is the DTFT of its autocorrelation *(Wiener–Khinchin theorem proved in Ch. 03/04)*:

$$
S_X(e^{i\omega}) = \sum_{k=-\infty}^{\infty} R_X(k)\,e^{-i\omega k}, \qquad R_X(k) = \frac{1}{2\pi}\int_{-\pi}^{\pi} S_X(e^{i\omega})\,e^{i\omega k}\,\mathrm{d}\omega.
$$

*(Source Fix on `3F3/Random Processes.md` L119: lower summation limit corrected from $k = \infty$ to $k = -\infty$.)* For real WSS processes, $S_X(e^{i\omega})$ is **even**, **real**, and **non-negative** ($S_X \ge 0$). Passing WSS $X_t$ through an LTI filter with frequency response $H(e^{i\omega}) = \sum_k h_k e^{-i\omega k}$ multiplies the PSD by $|H|^2$:

$$
S_Y(e^{i\omega}) = |H(e^{i\omega})|^2\,S_X(e^{i\omega}).
$$

*Spectral synthesis trick:* To generate noise with any desired PSD $S_X(e^{i\omega}) \ge 0$, feed unit-variance white noise through a filter with $|H(e^{i\omega})| = \sqrt{S_X(e^{i\omega})}$.

> **Worked Numerical Example 6 — $\mathrm{AR}(1)$ Variance, Autocorrelation & PSD:**
> Let $X_t = 0.5 X_{t-1} + W_t$ where $W_t \sim \mathcal{N}(0, 1)$ is white noise ($\sigma_W^2 = 1$).
> - **Variance $R_X(0)$:** $R_X(0) = \mathbb{E}[(0.5 X_{t-1} + W_t)^2] = 0.25 R_X(0) + 1 \implies R_X(0) = \frac{1}{1 - 0.5^2} = \frac{4}{3} \approx 1.3333$.
> - **Autocorrelation ($k \ge 0$):** Multiply by $X_{t-k}$ and take expectation: $R_X(k) = 0.5 R_X(k-1) \implies R_X(k) = \frac{4}{3}(0.5)^{|k|}$.
> - **PSD (via LTI formula):** $H(e^{i\omega}) = \frac{1}{1 - 0.5 e^{-i\omega}}$, $S_W(e^{i\omega}) = 1$, so
>   $$S_X(e^{i\omega}) = \frac{1}{|1 - 0.5 e^{-i\omega}|^2} = \frac{1}{1.25 - \cos\omega}.$$
>   Check DC ($\omega=0$): $S_X(1) = \frac{1}{0.25} = 4.0$ (low-frequency energy boosted!). Check Nyquist ($\omega=\pi$): $S_X(-1) = \frac{1}{2.25} = \frac{4}{9} \approx 0.4444$ (high frequencies attenuated!). $\checkmark$

---

## `02.4` Elementary Monte Carlo, Inverse Transform, Rejection, IS & MH Detailed-Balance Proof

> **Intuition First:** Most high-dimensional integrals in ML — partition functions, posterior expectations, marginal likelihoods — have no closed-form antiderivative. Grid quadrature explodes exponentially ($M^D$ points for $D$ dimensions). **Monte Carlo** sidesteps the curse of dimensionality by averaging random samples: its error shrinks like $1/\sqrt{N}$ regardless of $D$. When we cannot sample directly from $p$, we climb a ladder of four clever workarounds: **Inverse Transform → Rejection → Importance Sampling → Metropolis–Hastings MCMC**.

### Symbol Breakdown

| Symbol | Meaning (Plain English) | Domain / Shape |
|---|---|---|
| $\hat{P}_N = \frac{1}{N}\sum_{n=1}^N \delta_{\mathbf{x}_n}$ | Empirical measure from $N$ i.i.d. samples ($\delta_{\mathbf{x}_n}$ = Dirac point mass) | Probability measure |
| $\hat{I}_N = \frac{1}{N}\sum_{n=1}^N f(\mathbf{X}^{(n)})$ | Monte Carlo estimator of $I = \mathbb{E}_p[f(\mathbf{X})]$ | $\mathbb{R}$ |
| $q(\mathbf{x})$ or $q(\mathbf{x}' \mid \mathbf{x})$ | Easy-to-sample proposal distribution (static or conditional) | PDF / PMF |
| $M$ | Envelope constant in rejection sampling ($p(\mathbf{x}) \le M q(\mathbf{x})$) | $M \ge 1$ |
| $w_n = p(\mathbf{x}_n) / q(\mathbf{x}_n)$ | Importance weight correcting proposal mismatch | $[0, \infty)$ |
| $\alpha(\mathbf{x}, \mathbf{x}')$ | Metropolis–Hastings acceptance probability | $[0, 1]$ |

### 1. Empirical Measure & Monte Carlo Integration

Given i.i.d. samples $\mathbf{X}^{(1)}, \dots, \mathbf{X}^{(N)} \sim p$, the **empirical measure** is $\hat{P}_N(\mathbf{x}) = \frac{1}{N}\sum_{n=1}^N \delta_{\mathbf{X}^{(n)}}(\mathbf{x})$. Integrating a test function $f$ against $\hat{P}_N$ gives the **Monte Carlo estimator** *(fixing `Maths-for-ML` L643 missing integral notation under `E-P2-14`)*:

$$
I_f = \int f(\mathbf{x})\,p(\mathbf{x})\,\mathrm{d}\mathbf{x} = \mathbb{E}_p[f(\mathbf{X})] \;\approx\; \hat{I}_N = \int f(\mathbf{x})\,\hat{P}_N(\mathrm{d}\mathbf{x}) = \frac{1}{N}\sum_{n=1}^{N} f(\mathbf{X}^{(n)}).
$$

**Proof of Unbiasedness & $1/N$ Variance Decay (`3M1` §III.2):**
1. **Unbiased:** $\mathbb{E}[\hat{I}_N] = \frac{1}{N}\sum_{n=1}^N \mathbb{E}[f(\mathbf{X}^{(n)})] = \frac{1}{N}\cdot N I_f = I_f$.
2. **Variance:** Because samples are independent, variances add:
   $$\mathrm{Var}[\hat{I}_N] = \frac{1}{N^2}\sum_{n=1}^N \mathrm{Var}\bigl[f(\mathbf{X}^{(n)})\bigr] = \frac{\sigma_f^2}{N}, \qquad \text{std}[\hat{I}_N] = \frac{\sigma_f}{\sqrt{N}}.$$
   To estimate an integral $\int_V h(\mathbf{x})\,\mathrm{d}\mathbf{x}$ over a domain of volume $V$, set $p(\mathbf{x}) = 1/V$ (uniform) and $f(\mathbf{x}) = V h(\mathbf{x})$, giving $\frac{V}{N}\sum_{n=1}^N h(\mathbf{X}^{(n)})$.
- By the **Strong Law of Large Numbers (SLLN)**, $\hat{I}_N \to I_f$ almost surely as $N \to \infty$.
- By the **Central Limit Theorem (CLT)**, $\sqrt{N}(\hat{I}_N - I_f) \xrightarrow{d} \mathcal{N}(0, \sigma_f^2)$ (full MGF proof & control variates in Ch. 13).

### 2. Inverse Transform Sampling

Suppose $X$ has a continuous, strictly increasing CDF $F_X$ with tractable inverse $F_X^{-1}$.
1. Draw $U \sim \mathcal{U}(0, 1)$.
2. Return $X = F_X^{-1}(U)$.

*Proof of exactness:* $P(F_X^{-1}(U) \le x) = P(U \le F_X(x)) = F_X(x)$, since $U$ is uniform on $[0, 1]$ and $F_X(x) \in [0, 1]$! $\square$

*Worked example ($\mathrm{Exp}(\lambda)$):* $F_X(x) = 1 - e^{-\lambda x}$ for $x \ge 0$. Solving $u = 1 - e^{-\lambda x}$ gives $X = -\frac{1}{\lambda}\ln(1 - U)$ (equivalently $-\frac{1}{\lambda}\ln U$ since $1-U \sim \mathcal{U}(0,1)$).

### 3. Rejection Sampling

Suppose we want exact samples from $p(x)$ (or unnormalized $\tilde{p}(x) = Z p(x)$) and can sample from $q(x)$ with an envelope constant $M$ satisfying $p(x) \le M q(x)$ for all $x$:
1. Sample candidate $x' \sim q(x)$ and $u \sim \mathcal{U}(0, 1)$.
2. **Accept** $x'$ if $u \le \dfrac{p(x')}{M q(x')}$; otherwise **reject** and repeat.

*Proof of exactness & acceptance rate:*
$$P(\text{accept}) = \int P(\text{accept} \mid X'=x)\,q(x)\,\mathrm{d}x = \int \frac{p(x)}{M q(x)} q(x)\,\mathrm{d}x = \frac{1}{M}\int p(x)\,\mathrm{d}x = \frac{1}{M}.$$
By Bayes' theorem, the density of accepted samples is $p(x \mid \text{accept}) = \frac{(p(x)/(Mq(x)))\,q(x)}{1/M} = p(x)$! $\square$

> **Worked Numerical Example 7 — Rejection Sampling:**
> Target $p(x) = 6x(1-x)$ ($\mathrm{Beta}(2,2)$ on $[0,1]$) using proposal $q(x) = 1$ ($\mathcal{U}(0,1)$). The peak of $p(x)$ occurs at $x = 1/2$ with $p(1/2) = 1.5$, so the tightest constant is $M = 1.5$. Average acceptance probability is $1/M = 2/3 \approx 66.7\%$ (average $1.5$ draws per accepted sample). *(If a candidate $x' = 0.2, u = 0.8$ is drawn: $\frac{p(0.2)}{1.5\cdot 1} = \frac{0.96}{1.5} = 0.64 < 0.8 \implies$ **reject**.)* $\checkmark$

### 4. Importance Sampling (IS)

Instead of throwing away samples, **keep every sample** from proposal $q(\mathbf{x})$ (requiring $q(\mathbf{x}) > 0$ whenever $f(\mathbf{x})p(\mathbf{x}) \neq 0$) and reweight:

$$
\mathbb{E}_p[f(\mathbf{X})] = \int f(\mathbf{x})\,\frac{p(\mathbf{x})}{q(\mathbf{x})}\,q(\mathbf{x})\,\mathrm{d}\mathbf{x} = \mathbb{E}_q\!\bigl[f(\mathbf{X})\,w(\mathbf{X})\bigr] \;\approx\; \hat{I}_N^{\mathrm{IS}} = \frac{1}{N}\sum_{n=1}^{N} f(\mathbf{X}^{(n)})\,w_n, \quad w_n = \frac{p(\mathbf{X}^{(n)})}{q(\mathbf{X}^{(n)})}.
$$

- **Unbiased:** $\mathbb{E}_q[\hat{I}_N^{\mathrm{IS}}] = \mathbb{E}_q[f(\mathbf{X})p(\mathbf{X})/q(\mathbf{X})] = \mathbb{E}_p[f(\mathbf{X})]$.
- **Zero-variance optimal proposal (`4M24.tex` §1):** The variance difference between MC and IS is $\int f^2 p\,\mathrm{d}x - \int f^2 \frac{p^2}{q}\,\mathrm{d}x$ (for normalized $p, q$ with same mean). The optimal proposal is **$q^\star(\mathbf{x}) \propto |f(\mathbf{x})|\,p(\mathbf{x})$** (giving **zero** variance when $f \ge 0$!). *(Practically, pick $q$ with heavier tails than $p$ so $w_n$ never explodes.)*
- When $p$ is known only up to a normalizing constant ($\tilde{p} = Z p$), use **self-normalized IS**: $\sum_n \tilde{w}_n f(\mathbf{X}^{(n)}) / \sum_n \tilde{w}_n$ (covered in Ch. 13).

> **Worked Numerical Example 8 — 2-Sample Importance Weight Check:**
> Estimate $\mathbb{E}_p[X]$ for $p = \mathcal{N}(2, 1)$ using proposal $q = \mathcal{N}(0, 4)$ (std dev $2$) from two draws $x_1 = 1.0$, $x_2 = 3.0$:
> - $w_1 = \frac{\mathcal{N}(1\mid 2, 1)}{\mathcal{N}(1\mid 0, 4)} = \frac{0.24197}{0.17603} \approx 1.3746$.
> - $w_2 = \frac{\mathcal{N}(3\mid 2, 1)}{\mathcal{N}(3\mid 0, 4)} = \frac{0.24197}{0.06476} \approx 3.7365$.
> - Estimate: $\hat{I}_2^{\mathrm{IS}} = \frac{1}{2}(1.0 \cdot 1.3746 + 3.0 \cdot 3.7365) = \frac{12.5841}{2} \approx 6.292$ (high variance with $N=2$! Notice self-normalized IS gives $\frac{12.5841}{1.3746 + 3.7365} \approx 2.462$, far closer to the true mean $2.0$!). $\checkmark$

### 5. Hierarchical Sampling (Gaussian Mixture Model)

When $p(\mathbf{x})$ is a marginal of an easy-to-sample joint $p(\mathbf{x}, z) = p(z)p(\mathbf{x} \mid z)$, draw $z \sim p(z)$ first, then $\mathbf{x} \sim p(\mathbf{x} \mid z)$. For a **$K$-component GMM** with weights $\pi_k \ge 0$ ($\sum_{k=1}^K \pi_k = 1$):

$$
z_n \sim \mathrm{Cat}(\boldsymbol{\pi}), \qquad \mathbf{x}_n \mid (z_n = k) \sim \mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) \quad \Longrightarrow \quad \mathbf{x}_n \sim \sum_{k=1}^{K} \pi_k\,\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k).
$$

### 6. Metropolis–Hastings (MH) MCMC & Finite-Space Detailed-Balance Proof

In high dimensions, rejection sampling has exponentially tiny acceptance rates and IS weights collapse onto a single sample. **Metropolis–Hastings** builds an ergodic Markov chain whose stationary distribution is the target $\pi(\mathbf{x})$ — and **the normalizing constant $Z$ cancels out!**

Given current state $\mathbf{x}^{(t)}$ and proposal $q(\mathbf{x}' \mid \mathbf{x}^{(t)})$:
1. Draw candidate $\mathbf{x}' \sim q(\mathbf{x}' \mid \mathbf{x}^{(t)})$ and $u \sim \mathcal{U}(0, 1)$.
2. Compute the **acceptance probability**:
   $$\alpha(\mathbf{x}^{(t)}, \mathbf{x}') = \min\!\left\{1,\; \frac{\pi(\mathbf{x}')\,q(\mathbf{x}^{(t)} \mid \mathbf{x}')}{\pi(\mathbf{x}^{(t)})\,q(\mathbf{x}' \mid \mathbf{x}^{(t)})}\right\}.$$
3. If $u \le \alpha(\mathbf{x}^{(t)}, \mathbf{x}')$, set $\mathbf{x}^{(t+1)} = \mathbf{x}'$ (accept); else set $\mathbf{x}^{(t+1)} = \mathbf{x}^{(t)}$ (reject/stay).

*(When the proposal is symmetric, $q(\mathbf{x}\mid\mathbf{x}') = q(\mathbf{x}'\mid\mathbf{x})$, the proposal ratio cancels — giving the original **Metropolis** ratio $\min\{1, \pi(\mathbf{x}')/\pi(\mathbf{x})\}$.)*

**Theorem (Detailed Balance of Finite-Space MH — `3M1` §III.6).** Let $\boldsymbol{\pi} > \mathbf{0}$ be a target distribution on a finite state space $\mathcal{S}$, and let $\mathbf{R}$ be a proposal transition matrix ($r_{jk} = q(k \mid j)$). The induced MH transition matrix $\mathbf{P}$ has entries

$$
p_{jk} = r_{jk}\min\!\left\{\frac{\pi_k r_{kj}}{\pi_j r_{jk}},\, 1\right\} \quad (j \neq k), \qquad p_{jj} = 1 - \sum_{l \neq j} p_{jl}.
$$

Then $\mathbf{P}$ and $\boldsymbol{\pi}$ satisfy detailed balance: $\pi_j p_{jk} = \pi_k p_{kj}$ for all $j, k \in \mathcal{S}$.

*Proof:*
- **Case 1 ($j = k$):** $\pi_j p_{jj} = \pi_j p_{jj}$ holds trivially.
- **Case 2 ($j \neq k$):** If $r_{jk} = 0$ or $r_{kj} = 0$, both $\pi_j p_{jk}$ and $\pi_k p_{kj}$ are $0$ (if $r_{kj}=0$ and $r_{jk}>0$, the acceptance ratio is $0$). When both $r_{jk}, r_{kj} > 0$, pull the positive scalar $\pi_j r_{jk}$ inside the $\min$:
  $$\begin{aligned}
  \pi_j p_{jk} &= \pi_j r_{jk}\min\!\left\{\frac{\pi_k r_{kj}}{\pi_j r_{jk}},\, 1\right\} \\
  &= \min\!\bigl\{\pi_k r_{kj},\, \pi_j r_{jk}\bigr\} \\
  &= \pi_k r_{kj}\min\!\left\{1,\, \frac{\pi_j r_{jk}}{\pi_k r_{kj}}\right\} = \pi_k p_{kj}. \quad \square
  \end{aligned}$$

By §02.3, detailed balance implies $\boldsymbol{\pi}^\top \mathbf{P} = \boldsymbol{\pi}^\top$ ($\boldsymbol{\pi}$ is stationary!). Provided the proposal yields an irreducible and aperiodic chain, the MH chain converges to $\boldsymbol{\pi}$ from any initial state. *(Full measure-theoretic proof for continuous state spaces, Gibbs, pCN, ULA/MALA, and Parallel Tempering appear in **Ch. 13**.)*

---

## `02.5` *Advanced Track:* Pointwise vs. Uniform Convergence, Cauchy Completeness, Lebesgue Integral, Radon–Nikodym, Banach/Hilbert & Sobolev Spaces (`4M24`)

> **Intuition First:** Undergraduate calculus works nicely for smooth functions on $\mathbb{R}^d$, but modern ML constantly steps past those guardrails: taking limits inside expectations, mixing discrete and continuous probabilities, optimizing over infinite-dimensional function spaces (Gaussian Processes, RKHSs, score models). Measure theory and functional analysis are the safety rails that tell you *when* a limit can be swapped with an integral, *when* a PDF exists, and *how* to measure distance between functions.

*(Editorial note `E-P1-12`: In the companion `4M24` demo repository, Lectures 4, 9, and 13 do not exist upstream — neither in top-level folders nor in `.ipynb_checkpoints`. All theory here is grounded directly in `Part-IIB-Notes/4M24.tex` plus `4M24/Lecture_03.ipynb` and `4M24/Lecture_07.ipynb`.)*

### Symbol Breakdown

| Symbol | Meaning (Plain English) | Domain / Space |
|---|---|---|
| $f_n \to f$ / $f_n \rightrightarrows f$ | Pointwise vs. uniform convergence on domain $D$ | Sequence of functions |
| $U(f, P),\; L(f, P)$ | Upper and lower Darboux–Riemann sums for partition $P$ | $\mathbb{R}$ |
| $(X, \mathcal{F}, \mu)$ | Measure space: set $X$, $\sigma$-algebra $\mathcal{F}$, measure $\mu$ | $\mu: \mathcal{F} \to [0, \infty]$ |
| $\lambda$ | Lebesgue measure ($\lambda([a,b]) = b - a$, $\lambda(\mathbb{Q}) = 0$) | On $(\mathbb{R}, \mathcal{B}(\mathbb{R}))$ |
| $\nu \ll \mu$ / $\nu \perp \mu$ | $\nu$ absolutely continuous w.r.t. $\mu$ / mutually singular | Pair of measures |
| $\frac{\mathrm{d}\nu}{\mathrm{d}\mu}$ | Radon–Nikodym derivative (generalized density) | Non-negative measurable fn |
| $\ell_p, L_p(\Omega)$ | Banach spaces of $p$-summable sequences / $p$-integrable functions | $1 \le p \le \infty$ |
| $W^k_p(\Omega),\; D^s f$ | Sobolev space of functions with $k$ weak derivatives in $L_p$ | Smoothness space |

### 1. Pointwise vs. Uniform Convergence & the Limit–Integral Trap

Let $\{f_n\}_{n=1}^{\infty}$ be functions on a domain $D$:
- **Pointwise convergence:** For every $\varepsilon > 0$ and every $x \in D$, there exists $N(\varepsilon, x) \in \mathbb{N}$ such that $|f_n(x) - f(x)| < \varepsilon$ for all $n > N(\varepsilon, x)$. *(Notice $N$ is allowed to depend on $x$!)*
- **Uniform convergence:** For every $\varepsilon > 0$, there exists a *single* $N(\varepsilon) \in \mathbb{N}$ (independent of $x$!) such that $\sup_{x \in D} |f_n(x) - f(x)| < \varepsilon$ for all $n > N(\varepsilon)$.

Uniform convergence preserves **continuity** and permits swapping limits and integrals on bounded intervals: $\lim_{n\to\infty}\int_a^b f_n(x)\,\mathrm{d}x = \int_a^b \lim_{n\to\infty} f_n(x)\,\mathrm{d}x$. Pointwise convergence guarantees **neither**!

> **Worked Examples (`4M24/Lecture_03.ipynb`):**
> 1. **Discontinuous pointwise limit:** $f_n(x) = x^n$ on $[0, 1]$ consists of smooth continuous functions, yet converges pointwise to $f(x) = 0$ for $0 \le x < 1$ and $f(1) = 1$ (discontinuous!). It is *not* uniform because $\sup_{x\in[0,1]} |x^n - f(x)| = 1$ for every $n$.
> 2. **Uniform convergence:** $g_n(x) = x/n$ on $[0, 1]$ converges uniformly to $g(x) = 0$, because $\sup_{x\in[0,1]} |x/n - 0| = 1/n \to 0$.
> 3. **Classic limit–integral swap failure:** Consider $f_n(x) = 2n^2 x e^{-n^2 x^2}$ on $[0, 1]$.
>    - *Limit first, then integral:* At $x = 0$, $f_n(0) = 0$. For any fixed $x \in (0, 1]$, the exponential kills $n^2$, so $\lim_{n\to\infty} f_n(x) = 0$. Thus
>      $$\int_0^1 \lim_{n\to\infty} f_n(x)\,\mathrm{d}x = \int_0^1 0\,\mathrm{d}x = 0.$$
>    - *Integral first, then limit:* By substitution $u = n^2 x^2$ ($\mathrm{d}u = 2n^2 x\,\mathrm{d}x$):
>      $$\int_0^1 f_n(x)\,\mathrm{d}x = \Bigl[-e^{-n^2 x^2}\Bigr]_0^1 = 1 - e^{-n^2} \xrightarrow{n\to\infty} 1 \neq 0!$$
>    *(Geometrically, a spike of height $\sim n$ and width $\sim 1/n$ carries constant area $1$ while collapsing onto $x = 0$!)* $\checkmark$

### 2. Metric Spaces, Cauchy Sequences & Completeness

A **metric space** $(M, \rho)$ is a set equipped with a distance $\rho: M \times M \to [0, \infty)$ satisfying: (1) $\rho(x, y) = 0 \iff x = y$; (2) symmetry $\rho(x, y) = \rho(y, x)$; (3) triangle inequality $\rho(x, z) \le \rho(x, y) + \rho(y, z)$. (Every normed space is a metric space via $\rho(x,y) = \|x - y\|$.)

A sequence $\{x_n\}$ in $(M, \rho)$ is **Cauchy** if for every $\varepsilon > 0$ there exists $N \in \mathbb{N}$ such that $\rho(x_n, x_m) < \varepsilon$ for all $m, n > N$ (terms bunch arbitrarily close together). A metric space is **complete** if *every* Cauchy sequence converges to a limit **inside $M$**.

> **Source Fix (`E-P0-18` — `4M24/Lecture_07.ipynb`, Cells 1 & 5): Incompleteness of the Open Unit Disk.**
> Consider the open unit disk $V = \{\mathbf{v} \in \mathbb{R}^2 : \|\mathbf{v}\|_2 < 1\}$ with Euclidean metric $\rho(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2$.
> - **Fix 1 — NOT a vector space:** Upstream Cell 1 calls $V$ a *"Vector space"*. **False!** $V$ fails closure under both addition and scalar multiplication: $\mathbf{u} = [0.6, 0]^\top \in V$, yet $\mathbf{u} + \mathbf{u} = [1.2, 0]^\top \notin V$ and $2\mathbf{u} = [1.2, 0]^\top \notin V$. $V$ is a **metric subspace** of $\mathbb{R}^2$, not a vector space.
> - **Fix 2 — Exact Cauchy distance:** Define $\mathbf{v}_n = \left[\sqrt{\tfrac{1}{2}\bigl(1 - \tfrac{1}{n}\bigr)},\; \sqrt{\tfrac{1}{2}\bigl(1 - \tfrac{1}{n}\bigr)}\right]^\top$ for $n \ge 1$. Clearly $\|\mathbf{v}_n\|_2 = \sqrt{1 - \tfrac{1}{n}} < 1$, so every $\mathbf{v}_n \in V$. Compute the distance between $\mathbf{v}_n$ and $\mathbf{v}_m$:
>   $$\begin{aligned}
>   \|\mathbf{v}_n - \mathbf{v}_m\|_2 &= \sqrt{2\left(\sqrt{\frac{1}{2}\left(1 - \frac{1}{n}\right)} - \sqrt{\frac{1}{2}\left(1 - \frac{1}{m}\right)}\right)^2} \\
>   &= \left|\sqrt{1 - \frac{1}{n}} - \sqrt{1 - \frac{1}{m}}\right| \xrightarrow{n,m\to\infty} 0.
>   \end{aligned}$$
>   *(Upstream Cell 5 wrongly wrote $\left|\frac{1}{m} - \frac{1}{n}\right|$! Quick numerical check at $n=2, m=4$: true distance is $|\sqrt{0.5} - \sqrt{0.75}| \approx |0.7071 - 0.8660| = 0.1589$, NOT $|0.25 - 0.5| = 0.25$!)*
>   Thus $\{\mathbf{v}_n\}$ is Cauchy in $V$, yet its limit $\mathbf{v} = \left[\tfrac{1}{\sqrt{2}}, \tfrac{1}{\sqrt{2}}\right]^\top$ has $\|\mathbf{v}\|_2 = 1 \notin V$. Therefore $V$ is **incomplete**. $\checkmark$

### 3. Darboux–Riemann Sums vs. $\sigma$-Algebras, Measures & the Lebesgue Integral

**Darboux–Riemann Integration.** For a bounded function $f$ on $[a, b]$ and partition $a = x_0 < x_1 < \dots < x_n = b$ with $\Delta x_k = x_k - x_{k-1}$, define $M_k = \sup_{x\in[x_{k-1}, x_k]} f(x)$ and $m_k = \inf_{x\in[x_{k-1}, x_k]} f(x)$. The upper and lower Darboux sums are:

$$
U(f, P) = \sum_{k=1}^{n} M_k\,\Delta x_k, \qquad L(f, P) = \sum_{k=1}^{n} m_k\,\Delta x_k.
$$

If $\inf_P U(f, P) = \sup_P L(f, P) = A$, then $f$ is Riemann integrable with integral $\int_a^b f(x)\,\mathrm{d}x = A$. *(Source fix `E-P2-14`: `4M24/Lecture_03.ipynb` Cell 20 truncates mid-word `"Riemann inegr"`.)*

**Where Riemann fails:**
1. *Wildly discontinuous functions:* On the Dirichlet indicator $f(x) = \mathbf{1}_{\mathbb{Q}\cap[0,1]}(x)$ ($1$ on rationals, $0$ on irrationals), every subinterval contains both rationals and irrationals, so $U(f,P) = 1$ while $L(f,P) = 0$ forever — not Riemann integrable!
2. *Abstract domains:* Partitioning the domain into intervals makes no sense on probability spaces $\Omega$ (like images, graphs, or function spaces).
3. *Poor limit theorems:* Pointwise limits of Riemann-integrable functions need not be Riemann integrable.

**$\sigma$-Algebras & Measures.** Fix a set $X$:
- A **$\sigma$-algebra** $\mathcal{F}$ on $X$ is a collection of subsets containing $\emptyset$ and $X$, closed under complements ($A \in \mathcal{F} \implies A^c \in \mathcal{F}$) and countable unions ($A_i \in \mathcal{F} \implies \bigcup_{i=1}^\infty A_i \in \mathcal{F}$). On $\mathbb{R}$, the **Borel $\sigma$-algebra** $\mathcal{B}(\mathbb{R})$ is the smallest $\sigma$-algebra containing all open intervals.
- A **measure** $\mu: \mathcal{F} \to [0, \infty]$ satisfies $\mu(\emptyset) = 0$ and countable additivity $\mu\!\left(\bigcup_{i=1}^\infty E_i\right) = \sum_{i=1}^\infty \mu(E_i)$ for pairwise disjoint $E_i \in \mathcal{F}$ (implying monotonicity: $E_1 \subseteq E_2 \implies \mu(E_1) \le \mu(E_2)$). The triple $(X, \mathcal{F}, \mu)$ is a **measure space**.
- **Lebesgue measure $\lambda$** on $\mathbb{R}$ assigns interval length $\lambda([a,b]) = b - a$. Every singleton has $\lambda(\{x\}) = 0$, so by countable additivity every countable set has measure $0$ — in particular, **$\lambda(\mathbb{Q}) = 0$**!
- **Measurable function & RV:** $f: (X, \mathcal{F}_X) \to (Y, \mathcal{F}_Y)$ is measurable if $f^{-1}(B) \in \mathcal{F}_X$ for all $B \in \mathcal{F}_Y$. A real-valued random variable $X: (\Omega, \mathcal{F}, P) \to (\mathbb{R}, \mathcal{B}(\mathbb{R}))$ is simply a measurable function on a probability space ($\mu = P$ with $P(\Omega)=1$), and its expectation is $\mathbb{E}[X] = \int_\Omega X(\omega)\,\mathrm{d}P(\omega)$.

**The Lebesgue Integral ("Slice Horizontally, Not Vertically").** Instead of slicing the $x$-axis (domain), Lebesgue slices the **$y$-axis (range)** into level sets $E_k = \{x : y_k \le f(x) < y_{k+1}\}$ and adds up $\sum_k y_k\,\mu(E_k)$. Formally:
1. For a **simple function** $s(x) = \sum_{k=1}^m a_k \mathbf{1}_{A_k}(x)$ ($a_k \ge 0$, $A_k \in \mathcal{F}$), define $\int s\,\mathrm{d}\mu = \sum_{k=1}^m a_k\,\mu(A_k)$.
2. For any non-negative measurable $f \ge 0$, define $\int f\,\mathrm{d}\mu = \sup\left\{\int s\,\mathrm{d}\mu : 0 \le s \le f,\; s \text{ simple}\right\}$.
3. For signed $f = f^+ - f^-$ (where $f^+ = \max(f,0), f^- = \max(-f,0)$), define $\int f\,\mathrm{d}\mu = \int f^+\,\mathrm{d}\mu - \int f^-\,\mathrm{d}\mu$ (provided at least one is finite).

On the Dirichlet function $\mathbf{1}_{\mathbb{Q}\cap[0,1]}$, the Lebesgue integral is instant: $\int_{[0,1]} \mathbf{1}_{\mathbb{Q}}\,\mathrm{d}\lambda = 1 \cdot \lambda(\mathbb{Q}\cap[0,1]) + 0 \cdot \lambda([0,1]\setminus\mathbb{Q}) = 1 \cdot 0 = 0$! Every Riemann-integrable function is Lebesgue-integrable with the same value, and **not** vice versa.

> **Source Fix (`Part-IIB-Notes/4M24.tex`, L123):** The upstream note states *"Change of order of limit and integration only requires pointwise convergence."* **Careful — that is false without an extra hypothesis!** Even in Lebesgue integration, $f_n(x) = 2n^2xe^{-n^2x^2}$ converges pointwise to $0$ everywhere on $[0,1]$ yet $\int f_n\,\mathrm{d}\lambda \to 1 \neq 0$. Two famous theorems supply the exact missing condition:
> - **Monotone Convergence Theorem (MCT):** $0 \le f_1 \le f_2 \le \cdots$ converging pointwise to $f \implies \lim_{n\to\infty}\int f_n\,\mathrm{d}\mu = \int f\,\mathrm{d}\mu$.
> - **Dominated Convergence Theorem (DCT):** $f_n \to f$ pointwise (a.e.) AND $\exists$ integrable $g$ ($\int g\,\mathrm{d}\mu < \infty$) with $|f_n| \le g$ $\implies \lim_{n\to\infty}\int f_n\,\mathrm{d}\mu = \int f\,\mathrm{d}\mu$.

### 4. Absolute Continuity, Singular Measures & the Radon–Nikodym Theorem

For two measures $\mu, \nu$ on $(X, \mathcal{F})$:
- **Absolute continuity ($\nu \ll \mu$):** Every $\mu$-null set is also $\nu$-null: $\mu(A) = 0 \implies \nu(A) = 0$. *(Think: "$\nu$ cannot put mass where $\mu$ says there is zero space.")*
- **Mutual singularity ($\nu \perp \mu$):** There exists a measurable set $A \in \mathcal{F}$ with $\mu(A) = 0$ and $\nu(A^c) = 0$ — the two measures live on completely disjoint worlds! *(Text diagram replacing skipped `4M24/img/sm.png` `[UNVERIFIED / SKIPPED]`):*
```text
   +-------------------------------------------------------+
   |   Space X                                             |
   |   +---------------------+   +---------------------+   |
   |   |  Set A              |   |  Set A^c            |   |
   |   |  μ(A) = 0           |   |  μ(A^c) = 1         |   |
   |   |  ν(A) = 1           |   |  ν(A^c) = 0         |   |
   |   +---------------------+   +---------------------+   |
   |          Mutually singular:  ν ⊥ μ                    |
   +-------------------------------------------------------+
```
  *Example:* A Dirac mass $\delta_0$ and Lebesgue measure $\lambda$ are mutually singular ($\lambda(\{0\}) = 0$, $\delta_0(\mathbb{R}\setminus\{0\}) = 0$).

**Theorem (Radon–Nikodym).** Let $\mu, \nu$ be $\sigma$-finite measures on $(X, \mathcal{F})$. If $\nu \ll \mu$, there exists a ($\mu$-a.e. unique) non-negative measurable function $L = \frac{\mathrm{d}\nu}{\mathrm{d}\mu}$ — the **Radon–Nikodym derivative** — such that for every $A \in \mathcal{F}$ and integrable $F$:

$$
\nu(A) = \int_A \frac{\mathrm{d}\nu}{\mathrm{d}\mu}\,\mathrm{d}\mu, \qquad \int_X F\,\mathrm{d}\nu = \int_X F\,\frac{\mathrm{d}\nu}{\mathrm{d}\mu}\,\mathrm{d}\mu.
$$

**The Great Unification:** Four objects you already know are all Radon–Nikodym derivatives in disguise:

| ML / Probability Concept | Measure $\nu$ | Reference Measure $\mu$ | Radon–Nikodym Derivative $\frac{\mathrm{d}\nu}{\mathrm{d}\mu}$ |
|---|---|---|---|
| **PMF** $p_X(x)$ | Discrete law $P$ | Counting measure | $P(X = x)$ |
| **PDF** $p_X(x)$ | Continuous law $P$ | Lebesgue measure $\lambda$ | Density $p_X(x) = \frac{\mathrm{d}P}{\mathrm{d}\lambda}$ |
| **Importance Weight** $w(x)$ | Target $P$ | Proposal $Q$ ($P \ll Q$) | $w(x) = \frac{\mathrm{d}P}{\mathrm{d}Q} = \frac{p(x)}{q(x)}$ |
| **Bayes' Rule (incl. GPs!)** | Posterior $\mu^y$ | Prior $\mu^0$ | $\frac{\mathrm{d}\mu^y}{\mathrm{d}\mu^0}(f) \propto p(\mathbf{y} \mid f)$ |

### 5. Banach, Hilbert & Sobolev Spaces

1. **Normed & Banach Spaces:** A vector space $V$ with a norm $\|\cdot\|$ becomes a metric space with $\rho(x, y) = \|x - y\|$. A **Banach space** is a **complete normed space**. All finite-dimensional normed spaces (e.g., $\mathbb{R}^d$) are Banach. Infinite-dimensional workhorses ($1 \le p < \infty$):
   - $\ell_p$: sequences $\{x_k\}$ with $\|x\|_p = \left(\sum_{k=1}^\infty |x_k|^p\right)^{1/p} < \infty$.
   - $L_p(\Omega)$: equivalence classes of measurable functions (equal a.e.) with $\|f\|_{L_p} = \left(\int_\Omega |f(x)|^p\,\mathrm{d}\lambda\right)^{1/p} < \infty$.
2. **Hilbert Spaces:** A **Hilbert space** $\mathcal{H}$ is a **complete inner-product space** with induced norm $\|f\| = \sqrt{\langle f, f\rangle}$ (satisfying Cauchy–Schwarz $|\langle f, g\rangle| \le \|f\|\|g\|$, triangle inequality, and parallelogram law $\|f+g\|^2 + \|f-g\|^2 = 2(\|f\|^2 + \|g\|^2)$). An incomplete inner-product space is called *pre-Hilbert*.
   - A countable orthonormal set $\{e_k\}_{k=1}^\infty$ is a **complete orthonormal basis** *(Source Fix: `4M24.tex` L314 restricted basis to "finite")* iff **Parseval's identity** holds for every $f \in \mathcal{H}$:
     $$f = \sum_{k=1}^{\infty} \langle f, e_k\rangle\,e_k, \qquad \|f\|^2 = \sum_{k=1}^{\infty} |\langle f, e_k\rangle|^2.$$
   - Both $\ell^2$ and $L^2(\Omega)$ are Hilbert spaces, and Parseval's identity shows they are **isomorphic** ($\ell^2 \cong L^2$): Fourier coefficients $\{c_k = \langle f, \phi_k\rangle\} \in \ell^2$ act as exact coordinates for $f \in L^2$! *(In Ch. 07 we specialize to **RKHSs**, where point evaluation $f \mapsto f(x) = \langle f, k(\cdot, x)\rangle_{\mathcal{H}}$ is continuous — remember $L^2$ alone cannot evaluate functions at a single point because functions equal a.e. are identified!)*
3. **Sobolev Spaces & Weak Derivatives:** In ML and PDEs, functions often have kinks (like $\mathrm{ReLU}(x)$ or $|x|$) where classical derivatives fail at isolated points. A function $h \in L_1^{\text{loc}}(\Omega)$ is the **weak derivative** of $f$ (written $h = Df$) if for every smooth test function $\varphi$ vanishing on the boundary ($\varphi \in C_c^\infty(\Omega)$, e.g., $\varphi(a)=\varphi(b)=0$ on $[a,b]$):
   $$\int_\Omega f(x)\,\varphi'(x)\,\mathrm{d}x = -\int_\Omega h(x)\,\varphi(x)\,\mathrm{d}x.$$
   *(It simply promotes integration by parts into a definition!)*

   > **Worked Example 9 — Weak Derivative of $f(x) = |x|$ on $(-1, 1)$:**
   > Classically, $f'(x)$ fails to exist at $x = 0$. Test the candidate $h(x) = \operatorname{sgn}(x)$ ($-1$ for $x<0$, $+1$ for $x>0$):
   > $$\int_{-1}^{1} |x|\,\varphi'(x)\,\mathrm{d}x = \int_{-1}^{0} (-x)\varphi'(x)\,\mathrm{d}x + \int_{0}^{1} x\varphi'(x)\,\mathrm{d}x.$$
   > Integrate each piece by parts (with $\varphi(-1) = \varphi(1) = 0$):
   > $$= \Bigl[-x\varphi(x)\Bigr]_{-1}^0 + \int_{-1}^{0} \varphi(x)\,\mathrm{d}x + \Bigl[x\varphi(x)\Bigr]_0^1 - \int_0^1 \varphi(x)\,\mathrm{d}x = -\int_{-1}^{1} \operatorname{sgn}(x)\,\varphi(x)\,\mathrm{d}x.$$
   > Boundary terms at $0$ cancel identically, so $D|x| = \operatorname{sgn}(x) \in L^2(-1, 1)$, hence $|x| \in W^1_2(-1, 1)$! $\checkmark$

   The **Sobolev space** $W^k_p(\Omega)$ is the Banach space of functions whose weak derivatives up to order $k$ all lie in $L_p(\Omega)$, with norm $\|f\|_{W^k_p} = \left(\sum_{s=0}^k \int_\Omega |D^s f(x)|^p\,\mathrm{d}x\right)^{1/p}$. For $p = 2$, $W^k_2(\Omega)$ (often written $H^k(\Omega)$) is a **Hilbert space** whose inner product $\sum_{s=0}^k \langle D^s f, D^s g\rangle_{L^2}$ directly measures **smoothness**.

   *Preview of approximation rates (Ch. 07):* Expanding a $2\pi$-periodic $f \in W^s_2(-\pi, \pi)$ in the orthonormal basis $\{(2\pi)^{-1/2}e^{ikx}\}_{k\in\mathbb{Z}}$ with complex coefficients $c_k = \frac{1}{\sqrt{2\pi}}\int_{-\pi}^{\pi} f(x)e^{-ikx}\,\mathrm{d}x$ gives $\|f\|_{L^2}^2 = \sum_{k\in\mathbb{Z}} |c_k|^2$ and $\|D^s f\|_{L^2}^2 = \sum_{k\in\mathbb{Z}} |k|^{2s}|c_k|^2$. Truncating to $|k| \le n$ yields:
   $$\|f - f_n\|_{L^2}^2 = \sum_{|k| > n} |c_k|^2 = \sum_{|k| > n} \frac{1}{|k|^{2s}}\,|k|^{2s}|c_k|^2 \le \frac{1}{(n+1)^{2s}}\sum_{|k| > n} |k|^{2s}|c_k|^2 \le n^{-2s}\|f\|_{W^s_2}^2.$$
   *(Source Fix on `Part-IIB-Notes/4M24.tex` L403–416: corrected complex $|c_k|^2$, two-sided $k \in \mathbb{Z}$, $\le$ vs strict $<$, and noted the $d$-D curse-of-dimensionality rate $O(n^{-2s/d})$ — smoother $s$ speeds convergence, higher dimension $d$ slows it down!)*

---

## Companion Lab `L01` — Probability & Convergence Lab

> **Sources:** `Maths-for-ML/tutorials/probability.ipynb`, `4M24/Lecture_03.ipynb`, `4M24/Lecture_07.ipynb`.
> **Stack:** Python 3.10+, `numpy`, `scipy` (`scipy.stats`, `scipy.special`), `matplotlib` *(standalone — no external `lecture_plot_style` import required)*.
> **Upstream Bugs Fixed in This Lab:**
> - `E-P0-11`: Box–Muller `U` (`10000`) vs `V` (`1000`) length mismatch → unified `size=N`.
> - `E-P0-18`: Open-disk Cauchy distance `|1/m - 1/n|` → exact $\left|\sqrt{1-1/n}-\sqrt{1-1/m}\right|$, plus vector-space non-closure check.
> - `E-P1-04`: `np.int(Nsi)` (`AttributeError` on NumPy ≥ 1.24) → built-in `int(Nsi)`.
> - `E-P2-14`: Enforced `density=True` in all Matplotlib histograms (never `density="probability"`).

### Milestone Overview

| Milestone | Task | Expected Shapes / Key Outputs |
|---|---|---|
| **M1** | $\mathcal{U}(0,1)$ histogram convergence across $N \in \{10^2, 10^3, 10^4, 10^5\}$ | 1D array `(N,)`; flat histogram height $\to 1.0$ |
| **M2** | Fixed Box–Muller 2D Gaussian + running MC mean/var curves | `(N, 2)` matrix; mean $\to (0, 0)$, cov $\to \mathbf{I}_2$ |
| **M3** | Empirical $\chi^2_k = \sum_{j=1}^k Z_j^2$ from Box–Muller vs. analytic PDF | `(N,)` for $k \in \{1, 2, 5, 10\}$; mean $\to k$, var $\to 2k$ |
| **M4** | MC $\pi$ estimator (variance bound $\pi(4-\pi)$) + Darboux–Riemann sums on GMM | `rl <= exact <= ru`; gap $\to 0$ as $N \to 1000$ |
| **M5** | Open-disk Cauchy sequence + vector-space non-closure demo | `(1000, 2)` array; exact distance check + counterexamples |

---

### Milestone 1 — Uniform $\mathcal{U}(0,1)$ Histogram Convergence
- **Goal:** Sample $U \sim \mathcal{U}(0, 1)$ using `np.random.default_rng(42).uniform(0.0, 1.0, size=N)` for $N \in \{10^2, 10^3, 10^4, 10^5\}$ and plot a $2\times 2$ grid of normalized histograms (`density=True`, `bins=30`) overlaid with the exact PDF $p(u) = 1$.
- **Hints:** Always use `rng = np.random.default_rng(seed)` for reproducible draws. Check empirical mean ($\approx 0.5$) and variance ($\approx 1/12 \approx 0.0833$).

### Milestone 2 — Fixed Box–Muller 2D Gaussian & Running MC Convergence
- **Goal:** Write `box_muller(n, rng)` returning shape `(n, 2)` of i.i.d. $\mathcal{N}(0, 1)$ pairs. Plot a scatter of the first $2{,}000$ points, then plot the running Monte Carlo mean $\hat{\mu}_N$ and variance $\hat{\sigma}^2_N$ (for $X_1$) vs. $N \in [10, 20{,}000]$ alongside $\pm 1.96/\sqrt{N}$ and $\pm 1.96\sqrt{2/N}$ reference bands.
- **Hints:** Fix `E-P0-11` by generating **both** `u` and `v` with `size=n`, and clip `u = np.clip(u, np.finfo(float).tiny, 1.0)` (or use `1.0 - u` when sampling on `[0, 1)`) so `np.log(u)` never produces `-inf`.
- **Expected shapes:** `u.shape == v.shape == (n,)`, output `Z.shape == (n, 2)`.

### Milestone 3 — $\chi^2_k$ Empirical vs. Analytic PDF
- **Goal:** For each $k \in \{1, 2, 5, 10\}$, draw $N = 20{,}000$ samples of $Z = \sum_{j=1}^k X_j^2$ using your `box_muller` generator (no `rng.chisquare`!). Overlay normalized histograms (`density=True`) against the analytic PDF:
  $$p_{\chi^2_k}(z) = \frac{1}{2^{k/2}\,\Gamma(k/2)}\,z^{k/2 - 1} e^{-z/2}, \qquad z > 0.$$
- **Hints:** Since `box_muller` produces 2 independent normals per row, you can draw `n * ((k + 1) // 2)` rows, reshape to `(n, 2 * ((k + 1) // 2))`, slice `[:, :k]`, square, and sum across `axis=1`! Evaluate `scipy.special.gamma(k / 2)` for $z \ge 10^{-3}$ when $k = 1$ (since $z^{-1/2}$ blows up at $0$).

### Milestone 4 — Monte Carlo $\pi$ & Darboux–Riemann Sums (`4M24/Lecture_03.ipynb`)
- **Goal:**
  1. Draw $(U, V) \sim \mathcal{U}(0, 1)^2$ ($N = 100{,}000$) and estimate $\hat{\pi}_N = \frac{4}{N}\sum_{i=1}^N \mathbf{1}[U_i^2 + V_i^2 \le 1]$. Compare your empirical standard error against the exact theoretical value $\sqrt{\pi(4 - \pi)/N}$ (since $4\cdot\mathrm{Ber}(\pi/4)$ has variance $16\cdot\frac{\pi}{4}(1 - \frac{\pi}{4}) = \pi(4 - \pi) \approx 2.6968$).
  2. Implement `riemann_sums(f, a, b, n_parts, n_sub=300)` computing the lower ($L$) and upper ($U$) Darboux sums for the Gaussian mixture from `4M24/Lecture_03.ipynb`:
     $$f(x) = \mathcal{N}(x \mid \tfrac{1}{3}, 0.1^2) + 0.5\,\mathcal{N}(x \mid \tfrac{2}{3}, 0.1^2), \qquad x \in [0, 1].$$
     Sweep `Ns = [int(x) for x in np.floor(np.logspace(0, 3, 20))]` *(fixing `E-P1-04` `np.int`!)* and plot $L(N)$ and $U(N)$ converging to the exact integral $I_{\text{exact}} = \bigl[\Phi(\tfrac{2}{3}/0.1) - \Phi(-\tfrac{1}{3}/0.1)\bigr] + 0.5\bigl[\Phi(\tfrac{1}{3}/0.1) - \Phi(-\tfrac{2}{3}/0.1)\bigr]$.
- **Hints:** For `n_parts = 1`, `f` is non-monotonic so check `n_sub >= 300` per box. Notice `scipy.stats.norm.cdf` gives the exact reference integral!

### Milestone 5 — Open-Disk Cauchy Sequence (`4M24/Lecture_07.ipynb`, Fixing `E-P0-18`)
- **Goal:** Generate the sequence $\mathbf{v}_n = \left[\sqrt{\frac{1}{2}(1-\frac{1}{n})},\, \sqrt{\frac{1}{2}(1-\frac{1}{n})}\right]^\top$ for $n = 1, \dots, 1000$, plot it converging toward $\mathbf{v}_\infty = [1/\sqrt{2}, 1/\sqrt{2}]^\top$ on the unit circle boundary, and numerically verify:
  1. $\|\mathbf{v}_n - \mathbf{v}_m\|_2 = \left|\sqrt{1 - 1/n} - \sqrt{1 - 1/m}\right|$ (and show that `|1/m - 1/n|` is **wrong** for $n=2, m=4$!).
  2. $V$ is **not** a vector space by printing explicit counterexamples where $\mathbf{u}, \mathbf{w} \in V$ yet $\mathbf{u} + \mathbf{w} \notin V$ and $2\mathbf{u} \notin V$.

---

### Separate Automated Verification Script (`verify_lab_01.py`)

Run this script after implementing your five lab functions (without reading the solutions below first):

```python
import math
import numpy as np
from scipy.stats import norm

def verify_lab_01(box_muller, estimate_pi, riemann_sums, cauchy_seq, seed=123):
    rng = np.random.default_rng(seed)

    # M1: Uniform(0,1) mean & variance within 3 * sigma / sqrt(N)
    N = 50_000
    u = rng.uniform(0.0, 1.0, size=N)
    assert u.shape == (N,)
    assert abs(u.mean() - 0.5) < 3.0 * math.sqrt(1.0 / 12.0) / math.sqrt(N)
    assert abs(u.var(ddof=1) - 1.0 / 12.0) < 0.01

    # M2: Box-Muller (N, 2) mean ~ 0, cov ~ I_2
    z = box_muller(N, rng)
    assert z.shape == (N, 2)
    assert np.all(np.isfinite(z))
    assert np.all(np.abs(z.mean(axis=0)) < 3.0 / math.sqrt(N))
    cov = np.cov(z, rowvar=False)
    assert np.allclose(cov, np.eye(2), atol=0.05)

    # M3: Chi-squared empirical moments match E=k, Var=2k
    for k in (1, 2, 5, 10):
        m = (k + 1) // 2
        cols = box_muller(20_000 * m, rng).reshape(20_000, 2 * m)[:, :k]
        chi2_samp = np.sum(cols ** 2, axis=1)
        assert chi2_samp.shape == (20_000,)
        assert abs(chi2_samp.mean() - k) < 3.0 * math.sqrt(2.0 * k / 20_000)
        assert abs(chi2_samp.var(ddof=1) - 2.0 * k) < 0.15 * 2.0 * k

    # M4a: MC pi within 3 * sqrt(pi*(4-pi)/N)
    N_pi = 100_000
    pi_hat, pi_var_exact = estimate_pi(N_pi, rng)
    expected_var = math.pi * (4.0 - math.pi)
    assert math.isclose(pi_var_exact, expected_var, rel_tol=1e-12)
    assert abs(pi_hat - math.pi) < 3.0 * math.sqrt(expected_var / N_pi)

    # M4b: Darboux-Riemann sums bracket exact Gaussian mixture integral
    f = lambda x: norm.pdf(x, 1.0 / 3.0, 0.1) + 0.5 * norm.pdf(x, 2.0 / 3.0, 0.1)
    exact = (norm.cdf(1.0, 1.0 / 3.0, 0.1) - norm.cdf(0.0, 1.0 / 3.0, 0.1)) + \
            0.5 * (norm.cdf(1.0, 2.0 / 3.0, 0.1) - norm.cdf(0.0, 2.0 / 3.0, 0.1))
    rl, ru = riemann_sums(f, 0.0, 1.0, n_parts=200, n_sub=300)
    assert rl <= exact + 1e-4 and ru >= exact - 1e-4
    assert (ru - rl) < 0.05

    # M5: Open-disk Cauchy exact distance & non-closure
    vs = cauchy_seq(1000)
    assert vs.shape == (1000, 2)
    assert np.all(np.linalg.norm(vs, axis=1) < 1.0)
    d_true = abs(math.sqrt(1.0 - 1.0 / 2.0) - math.sqrt(1.0 - 1.0 / 4.0))
    d_emp = float(np.linalg.norm(vs[1] - vs[3]))  # n=2 (idx 1), m=4 (idx 3)
    assert math.isclose(d_emp, d_true, rel_tol=1e-12)
    assert not math.isclose(d_emp, abs(0.25 - 0.5), rel_tol=1e-2)  # rejects E-P0-18 bug
    print("All L01 verification checks PASSED.")
```

<details>
<summary><b>Click to reveal Reference SOLUTIONS for Lab L01</b></summary>

```python
import math
import numpy as np
from scipy.special import gamma
from scipy.stats import norm
import matplotlib.pyplot as plt

def box_muller(n: int, rng: np.random.Generator) -> np.ndarray:
    """Fix E-P0-11: draw equal-length U and V in (0, 1]. Returns shape (n, 2)."""
    u = 1.0 - rng.uniform(0.0, 1.0, size=n)  # strictly in (0, 1], safe for log
    v = rng.uniform(0.0, 1.0, size=n)
    r = np.sqrt(-2.0 * np.log(u))
    theta = 2.0 * np.pi * v
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)])

def chi2_pdf(z: np.ndarray, k: int) -> np.ndarray:
    coef = 1.0 / (2.0 ** (k / 2.0) * gamma(k / 2.0))
    return coef * (z ** (k / 2.0 - 1.0)) * np.exp(-0.5 * z)

def estimate_pi(n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Quarter-circle MC estimator for pi and exact single-trial variance pi*(4-pi)."""
    u = rng.uniform(0.0, 1.0, size=n)
    v = rng.uniform(0.0, 1.0, size=n)
    hits = (u * u + v * v) <= 1.0
    return float(4.0 * hits.mean()), math.pi * (4.0 - math.pi)

def riemann_sums(f, a: float, b: float, n_parts: int, n_sub: int = 300) -> tuple[float, float]:
    """Fix E-P1-04: use built-in int partition count."""
    n_parts = int(n_parts)
    edges = np.linspace(a, b, n_parts + 1)
    lower, upper = 0.0, 0.0
    for i in range(n_parts):
        xl, xu = edges[i], edges[i + 1]
        vals = f(np.linspace(xl, xu, n_sub))
        dx = xu - xl
        lower += float(np.min(vals)) * dx
        upper += float(np.max(vals)) * dx
    return lower, upper

def cauchy_seq(n_max: int) -> np.ndarray:
    """Fix E-P0-18: open unit disk Cauchy sequence v_n for n = 1..n_max."""
    n = np.arange(1, int(n_max) + 1, dtype=float)
    coord = np.sqrt(0.5 * (1.0 - 1.0 / n))
    return np.column_stack([coord, coord])

def run_l01_demo(seed: int = 42):
    rng = np.random.default_rng(seed)

    # M1: Uniform convergence (density=True, E-P2-14)
    fig, axes = plt.subplots(2, 2, figsize=(8, 5))
    for ax, n in zip(axes.ravel(), (100, 1_000, 10_000, 100_000)):
        u = rng.uniform(0.0, 1.0, size=n)
        ax.hist(u, bins=30, density=True, alpha=0.7)
        ax.axhline(1.0, color="k", linestyle="--")
        ax.set_title(f"U(0, 1), N={n:,}")
    fig.tight_layout()

    # M2: Box-Muller
    z = box_muller(20_000, rng)
    print(f"M2 Box-Muller mean={z.mean(axis=0).round(4)}, var={z.var(axis=0, ddof=1).round(4)}")

    # M3: Chi-squared check
    for k in (1, 2, 5, 10):
        m = (k + 1) // 2
        cols = box_muller(20_000 * m, rng).reshape(20_000, 2 * m)[:, :k]
        s = np.sum(cols ** 2, axis=1)
        print(f"M3 chi2(k={k}): mean={s.mean():.3f} (exact {k}), var={s.var(ddof=1):.3f} (exact {2*k})")

    # M4: MC pi & Darboux-Riemann convergence
    pi_hat, pi_var = estimate_pi(100_000, rng)
    print(f"M4 MC pi={pi_hat:.5f} (exact {math.pi:.5f}), theoretical SE={math.sqrt(pi_var/100_000):.5f}")
    f = lambda x: norm.pdf(x, 1.0 / 3.0, 0.1) + 0.5 * norm.pdf(x, 2.0 / 3.0, 0.1)
    ns = [int(x) for x in np.floor(np.logspace(0, 3, 20))]
    for n_p in (ns[0], ns[10], ns[-1]):
        rl, ru = riemann_sums(f, 0.0, 1.0, n_p)
        print(f"   N={n_p:4d}: L={rl:.4f}, U={ru:.4f}, gap={ru-rl:.4f}")

    # M5: Open-disk Cauchy & vector-space counterexample
    vs = cauchy_seq(1000)
    d_true = abs(math.sqrt(1.0 - 0.5) - math.sqrt(1.0 - 0.25))
    d_emp = float(np.linalg.norm(vs[1] - vs[3]))
    u_vec = np.array([0.6, 0.0])
    print(f"M5 ||v_2 - v_4||_2 = {d_emp:.6f} (exact {d_true:.6f}, buggy |1/4-1/2|=0.250000)")
    print(f"   Non-closure: ||u||={np.linalg.norm(u_vec):.1f} < 1, ||u+u||={np.linalg.norm(u_vec+u_vec):.1f} >= 1")
```

</details>

---

## `02.Q` CGP Worked Q&A + "Watch Out!" Box

> ### WATCH OUT! — Exam & Implementation Pitfall Box
>
> 1. **CVT Jacobian direction & absolute value:** For $\mathbf{Y} = f(\mathbf{X})$, write $p_{\mathbf{Y}}(\mathbf{y}) = p_{\mathbf{X}}(g(\mathbf{y}))\,|\det \mathbf{J}_g(\mathbf{y})|$ where $g = f^{-1}$ is the **inverse** map, and **never drop the absolute value** (decreasing transforms have negative derivatives!).
> 2. **PDF value $\neq$ probability:** A density can exceed $1$ (e.g., $\mathcal{U}(0, 0.1)$ has $p(x) = 10$; $\chi^2_1$ blows up at $0^+$). Only the *integral* $\int_A p(x)\,\mathrm{d}x$ must lie in $[0, 1]$.
> 3. **Swapping $\lim$ and $\int$:** Pointwise convergence is **NOT** enough (even for Lebesgue integrals!). Check uniform convergence, Monotone Convergence, or Dominated Convergence first — otherwise $f_n(x) = 2n^2 x e^{-n^2 x^2}$ fools you ($1 \neq 0$).
> 4. **Open disk $\neq$ vector space & wrong Cauchy norm (`E-P0-18`):** Bounded balls are never closed under addition or scalar multiplication. Always compute $\|\mathbf{v}_n - \mathbf{v}_m\|_2 = \left|\sqrt{1 - 1/n} - \sqrt{1 - 1/m}\right|$.
> 5. **Missing Hastings ratio in MH:** Whenever $q(\mathbf{x}' \mid \mathbf{x}) \neq q(\mathbf{x} \mid \mathbf{x}')$, omitting $q(\mathbf{x} \mid \mathbf{x}') / q(\mathbf{x}' \mid \mathbf{x})$ targets the **wrong** stationary distribution!
> 6. **Lab API traps (`E-P0-11`, `E-P1-04`, `E-P2-14`):** Match `U` and `V` lengths in Box–Muller; guard `U > 0` before `np.log`; use `int(...)` (never `np.int`); use `plt.hist(..., density=True)` (never `density="probability"`).
> 7. **Fokker–Planck drift sign & variance vs. std dev:** Positive drift $+\mu$ produces **$-\mu\,\partial_x p$** in the Fokker–Planck PDE. And always verify whether $\mathcal{N}(0, \sigma^2)$ receives **variance** (math/textbooks) or **std dev** (`scipy.stats.norm(..., scale=sigma)`).
> 8. **$\mathrm{AR}(1)$ stationarity & uncorrelated $\neq$ independent:** Stability requires **$|a| < 1$** (not just $a < 1$!). And $\mathrm{Cov}[X, Y] = 0$ only rules out *linear* dependence.

---

### End-of-Chapter Exercises with Fully Worked Answers

#### Q1 *(§02.1 — Bayes' Rule & Spam Filter, `Maths-for-ML` §2.6)*
In an email inbox, $25\%$ of messages are spam ($S$). A filter flags ($F$) $75\%$ of spam messages and $25\%$ of legitimate messages.
(a) Given a message is flagged, what is $P(S \mid F)$?
(b) In a separate two-line factory, Line $A$ makes $1/3$ of items (defect rate $1/10$) and Line $B$ makes $2/3$ (defect rate $1/20$). Find $P(A \cap D)$ and the overall defect rate $P(D)$.

**Worked Answer:**
(a) By Bayes' theorem and the Law of Total Probability:
$$P(F) = P(F\mid S)P(S) + P(F\mid S^c)P(S^c) = \tfrac{3}{4}\cdot\tfrac{1}{4} + \tfrac{1}{4}\cdot\tfrac{3}{4} = \tfrac{6}{16} = \tfrac{3}{8}.$$
$$P(S \mid F) = \frac{(3/4)(1/4)}{3/8} = \frac{3/16}{6/16} = \frac{1}{2} = 50\%.$$
*(Even a $75\%$-accurate filter produces half false positives when spam is only $25\%$ — the base-rate effect!)*
(b) $P(A \cap D) = P(A)P(D \mid A) = \frac{1}{3}\cdot\frac{1}{10} = \frac{1}{30}$. Overall: $P(D) = \frac{1}{30} + \frac{2}{3}\cdot\frac{1}{20} = \frac{1}{30} + \frac{1}{30} = \frac{1}{15}$. $\checkmark$

---

#### Q2 *(§02.1 — 4-Door Monty Hall Generalization)*
Repeat the Monty Hall problem with **4 doors** (1 car, 3 goats). You pick Door 1; the host opens **one** goat door (say Door 4) uniformly at random among the remaining goat doors. Find the probability of winning if you stay vs. switch to Door 2.

**Worked Answer:**
Priors: $P(A_k) = 1/4$ for $k=1,\dots,4$. Event $B$ = *"host opens Door 4"*.
- Likelihoods: $P(B \mid A_1) = 1/3$ (host chooses among Doors 2, 3, 4); $P(B \mid A_2) = P(B \mid A_3) = 1/2$ (host chooses among the two remaining goat doors); $P(B \mid A_4) = 0$.
- Evidence: $P(B) = \frac{1}{4}\bigl(\frac{1}{3} + \frac{1}{2} + \frac{1}{2} + 0\bigr) = \frac{1}{4}\cdot\frac{4}{3} = \frac{1}{3}$.
- Posteriors:
  $$P(A_1 \mid B) = \frac{(1/3)(1/4)}{1/3} = \frac{1}{4}, \qquad P(A_2 \mid B) = \frac{(1/2)(1/4)}{1/3} = \frac{3}{8} = 0.375.$$
Switching to Door 2 (or 3) beats staying ($0.375$ vs. $0.25$ — a $1.5\times$ boost!). $\checkmark$

---

#### Q3 *(§02.1 — Gaussian Marginals & Affine Combination, `Maths-for-ML` §2.6)*
(a) Let $\mathbf{X} = (X_1, X_2)^\top \sim \mathcal{N}\!\left(\begin{bmatrix}1\\-2\end{bmatrix}, \begin{bmatrix}4&2\\2&9\end{bmatrix}\right)$. Find the marginal distributions of $X_1, X_2$ and their correlation $\rho_{X_1,X_2}$.
(b) Let $\mathbf{U} = (U_1, U_2)^\top \sim \mathcal{N}\!\left(\mathbf{0}, \begin{bmatrix}2&1\\1&3\end{bmatrix}\right)$. Find the exact distribution of $Y = 2U_1 - U_2 + 1$.

**Worked Answer:**
(a) Selecting a coordinate is a linear map ($\mathbf{e}_1^\top \mathbf{X}$, $\mathbf{e}_2^\top \mathbf{X}$), so by affine closure: $X_1 \sim \mathcal{N}(1, 4)$ and $X_2 \sim \mathcal{N}(-2, 9)$. Their correlation is
$$\rho_{X_1, X_2} = \frac{\mathrm{Cov}[X_1, X_2]}{\sqrt{\mathrm{Var}[X_1]\,\mathrm{Var}[X_2]}} = \frac{2}{\sqrt{4}\sqrt{9}} = \frac{2}{6} = \frac{1}{3}.$$
(b) Write $Y = \mathbf{a}^\top \mathbf{U} + b$ with $\mathbf{a} = [2, -1]^\top$ and $b = 1$. Mean: $\mathbf{a}^\top\mathbf{0} + 1 = 1$. Variance:
$$\mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} = \begin{bmatrix}2&-1\end{bmatrix}\begin{bmatrix}2&1\\1&3\end{bmatrix}\begin{bmatrix}2\\-1\end{bmatrix} = \begin{bmatrix}2&-1\end{bmatrix}\begin{bmatrix}3\\-1\end{bmatrix} = 6 + 1 = 7.$$
Hence $Y \sim \mathcal{N}(1, 7)$ (variance $7$). $\checkmark$

---

#### Q4 *(§02.2 — Many-to-One CVT & 2D Jacobian)*
(a) Let $X \sim \mathcal{U}(-1, 2)$ and $Y = X^2$. Find the PDF $p_Y(y)$ for all $y \in \mathbb{R}$.
(b) Let $X_1, X_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(\lambda)$ ($x_1, x_2 > 0$). Transform to $S = X_1 + X_2$ and $W = X_1 / (X_1 + X_2)$. Find the joint PDF $p_{S,W}(s, w)$ and show $S \perp\!\!\!\perp W$.

**Worked Answer:**
(a) Note $Y \in [0, 4]$. Split into two regions:
- For $0 < y < 1$: **two** roots $x_1 = +\sqrt{y}$ and $x_2 = -\sqrt{y}$ both lie in $(-1, 2)$, each with $p_X(x_k) = \frac{1}{3}$ and $|f'(x_k)| = 2\sqrt{y}$, so $p_Y(y) = \frac{1/3}{2\sqrt{y}} + \frac{1/3}{2\sqrt{y}} = \frac{1}{3\sqrt{y}}$.
- For $1 < y < 4$: **only one** root $x_1 = +\sqrt{y}$ lies in $(-1, 2)$ (since $-\sqrt{y} < -1$), so $p_Y(y) = \frac{1}{6\sqrt{y}}$.
- Otherwise $p_Y(y) = 0$.
*(Integral check:* $\int_0^1 \frac{1}{3}y^{-1/2}\,\mathrm{d}y + \int_1^4 \frac{1}{6}y^{-1/2}\,\mathrm{d}y = \frac{2}{3}(1) + \frac{1}{3}(2 - 1) = \frac{2}{3} + \frac{1}{3} = 1$! $\checkmark$)
(b) Inverse map: $x_1 = sw$, $x_2 = s(1-w)$ for $s > 0$, $w \in (0, 1)$. Jacobian:
$$\mathbf{J}_g(s, w) = \begin{bmatrix} w & s \\ 1 - w & -s \end{bmatrix} \implies |\det \mathbf{J}_g(s, w)| = |-sw - s(1-w)| = s.$$
Joint PDF: $p_{S,W}(s, w) = \bigl(\lambda e^{-\lambda sw}\bigr)\bigl(\lambda e^{-\lambda s(1-w)}\bigr)\cdot s = \bigl(\lambda^2 s e^{-\lambda s}\bigr)\cdot 1$. It factorizes cleanly into $S \sim \mathrm{Gamma}(2, \lambda)$ and $W \sim \mathcal{U}(0, 1)$, so **$S \perp\!\!\!\perp W$**! $\checkmark$

---

#### Q5 *(§02.2 — Tower Rule, PGF & Characteristic Function)*
Let $N \sim \mathrm{Pois}(\mu)$ be the random number of claims arriving today, and given $N = n$, let the total payout be $S = \sum_{j=1}^n X_j$ where $X_j$ are i.i.d. with mean $m$ and variance $v$ (independent of $N$).
(a) Use the Tower Rule and Law of Total Variance to find $\mathbb{E}[S]$ and $\mathrm{Var}[S]$.
(b) Compute the characteristic function $\varphi_S(t)$ using the Tower Rule.

**Worked Answer:**
(a) $\mathbb{E}[S \mid N] = N m \implies \mathbb{E}[S] = \mathbb{E}[Nm] = \mu m$.
For variance: $\mathrm{Var}[S \mid N] = N v$ and $\mathrm{Var}[\mathbb{E}[S\mid N]] = \mathrm{Var}[Nm] = m^2\mathrm{Var}[N] = m^2\mu$. Thus:
$$\mathrm{Var}[S] = \mathbb{E}[Nv] + m^2\mu = \mu v + \mu m^2 = \mu(v + m^2) = \mu\,\mathbb{E}[X_1^2].$$
(b) Condition on $N$ and recall the Poisson PGF $G_N(z) = e^{\mu(z-1)}$:
$$\varphi_S(t) = \mathbb{E}\bigl[\mathbb{E}[e^{itS} \mid N]\bigr] = \mathbb{E}\bigl[\varphi_X(t)^N\bigr] = G_N\bigl(\varphi_X(t)\bigr) = \exp\!\bigl(\mu(\varphi_X(t) - 1)\bigr). \quad \checkmark$$

---

#### Q6 *(§02.3 — Markov Chain Stationary Distribution & $\mathrm{AR}(1)$ PSD)*
(a) Given $\mathbf{P} = \begin{bmatrix} 0.5 & 0.5 & 0 \\ 0.25 & 0.5 & 0.25 \\ 0 & 0.5 & 0.5 \end{bmatrix}$, show the chain is irreducible and aperiodic, and find its unique stationary distribution $\boldsymbol{\pi}$ via detailed balance.
(b) For the $\mathrm{AR}(1)$ process $X_t = -0.8 X_{t-1} + W_t$ ($\sigma_W^2 = 0.36$), verify WSS stability, compute $R_X(0)$ and $R_X(1)$, and evaluate the PSD at $\omega = 0$ and $\omega = \pi$.

**Worked Answer:**
(a) Irreducible: $1 \leftrightarrow 2 \leftrightarrow 3$ in 1 step, so all pairs communicate. Aperiodic: $P_{11} = 0.5 > 0 \implies d(1) = 1$ (and irreducibility passes aperiodicity to all states). Detailed balance:
- $\pi_1 P_{12} = \pi_2 P_{21} \implies \pi_1(0.5) = \pi_2(0.25) \implies \pi_2 = 2\pi_1$.
- $\pi_2 P_{23} = \pi_3 P_{32} \implies \pi_2(0.25) = \pi_3(0.5) \implies \pi_3 = \frac{1}{2}\pi_2 = \pi_1$.
*(Check $\pi_1 P_{13} = 0 = \pi_3 P_{31}$ trivially.)*
Normalize: $\pi_1 + 2\pi_1 + \pi_1 = 4\pi_1 = 1 \implies \boldsymbol{\pi} = \left[\frac{1}{4},\, \frac{1}{2},\, \frac{1}{4}\right]^\top$.
*(Verify $\boldsymbol{\pi}^\top\mathbf{P}$:* $\frac{1}{4}(0.5)+\frac{1}{2}(0.25) = \frac{1}{4}$; $\frac{1}{4}(0.5)+\frac{1}{2}(0.5)+\frac{1}{4}(0.5) = \frac{1}{2}$; $\frac{1}{2}(0.25)+\frac{1}{4}(0.5) = \frac{1}{4}$. Exact!) $\checkmark$
(b) Here $a = -0.8$, and $|a| = 0.8 < 1$, so the process is **WSS** (even though $a < 0$, it oscillates rather than exploding!).
- $R_X(0) = \frac{\sigma_W^2}{1 - a^2} = \frac{0.36}{1 - 0.64} = \frac{0.36}{0.36} = 1.0$.
- $R_X(1) = a\,R_X(0) = -0.8$.
- PSD: $S_X(e^{i\omega}) = \frac{0.36}{|1 + 0.8 e^{-i\omega}|^2} = \frac{0.36}{1.64 + 1.6\cos\omega}$.
  At $\omega = 0$ (DC): $S_X(1) = \frac{0.36}{3.24} = \frac{1}{9} \approx 0.1111$.
  At $\omega = \pi$ (Nyquist): $S_X(-1) = \frac{0.36}{0.04} = 9.0$ *(negative $a$ concentrates power at high frequencies!)*. $\checkmark$

---

#### Q7 *(§02.4 — Metropolis–Hastings Acceptance Ratio & Variance Decay)*
(a) In a 1D MH sampler targeting an unnormalized density $\tilde{\pi}(x) = x^2 e^{-x}$ ($x > 0$, i.e. $\mathrm{Gamma}(3, 1)$), the chain is at $x = 1$ and proposes $x' = 3$ using an **asymmetric** proposal $q(x' \mid x) = \mathrm{Exp}(1/x)$ (so rate $\lambda = 1/x$, mean $x$). Compute the exact acceptance probability $\alpha(1, 3)$.
(b) A Monte Carlo simulation has single-sample variance $\sigma_f^2 = 9$. How many i.i.d. samples $N$ are needed to reduce the estimator standard error below $0.01$?

**Worked Answer:**
(a) Note $q(x' \mid x) = \frac{1}{x} e^{-x'/x}$ (rate $1/x$):
- $\tilde{\pi}(3) / \tilde{\pi}(1) = \frac{9 e^{-3}}{1 e^{-1}} = 9 e^{-2}$.
- $q(1 \mid 3) = \frac{1}{3} e^{-1/3}$; $q(3 \mid 1) = 1 \cdot e^{-3}$. Proposal ratio: $\frac{q(1\mid 3)}{q(3\mid 1)} = \frac{1}{3} e^{8/3}$.
- Product: $9 e^{-2} \cdot \frac{1}{3} e^{8/3} = 3 e^{2/3} \approx 3(1.9477) = 5.843 > 1$.
Therefore $\alpha(1, 3) = \min(1, 3 e^{2/3}) = \mathbf{1.0}$ (always accept!). *(Notice the normalizing constant $Z = \Gamma(3) = 2$ cancelled automatically!)*
(b) We need $\frac{\sigma_f}{\sqrt{N}} < 0.01 \iff \frac{3}{\sqrt{N}} < 0.01 \iff \sqrt{N} > 300 \iff N > 90{,}000$ samples. $\checkmark$

---

#### Q8 *(§02.5 — Riemann Limit–Integral Trap & Open-Disk Cauchy Distance)*
(a) Show directly why $\lim_{n\to\infty}\int_0^1 f_n(x)\,\mathrm{d}x \neq \int_0^1 \lim_{n\to\infty} f_n(x)\,\mathrm{d}x$ for $f_n(x) = n\,\mathbf{1}_{(0,\, 1/n]}(x)$ on $[0, 1]$. Does this also violate the Dominated Convergence Theorem?
(b) For the open-disk Cauchy sequence $\mathbf{v}_n = \left[\sqrt{\frac{1}{2}(1-\frac{1}{n})},\, \sqrt{\frac{1}{2}(1-\frac{1}{n})}\right]^\top$ (`E-P0-18`), compute the exact distance $\|\mathbf{v}_5 - \mathbf{v}_{10}\|_2$ and contrast it with the buggy formula $|1/10 - 1/5|$.

**Worked Answer:**
(a) For every $x \in [0, 1]$: at $x = 0$, $f_n(0) = 0$; for $x > 0$, once $n > 1/x$ we have $x > 1/n$ so $f_n(x) = 0$. Hence $f_n(x) \to 0$ pointwise everywhere, so $\int_0^1 \lim_{n\to\infty} f_n(x)\,\mathrm{d}x = 0$. Yet for every $n \ge 1$, $\int_0^1 f_n(x)\,\mathrm{d}x = n \cdot \frac{1}{n} = 1 \to 1$. The DCT fails because the smallest pointwise envelope is $g(x) = \sup_n f_n(x) \ge \frac{1}{2x}$ on $(0, 1]$, which satisfies $\int_0^1 \frac{1}{2x}\,\mathrm{d}x = +\infty$ (not integrable!).
(b) Using the true formula:
$$\|\mathbf{v}_5 - \mathbf{v}_{10}\|_2 = \left|\sqrt{1 - \frac{1}{5}} - \sqrt{1 - \frac{1}{10}}\right| = |\sqrt{0.8} - \sqrt{0.9}| \approx |0.89443 - 0.94868| = 0.05426.$$
The buggy `4M24/Lecture_07.ipynb` formula gives $|0.1 - 0.2| = 0.10000$ — nearly **double** the true Euclidean distance! $\checkmark$

---

#### Q9 *(§02.5 — Sobolev Weak Derivative)*
Consider the piecewise linear "hat/ReLU-hinge" function $f(x) = \max(0, x)$ on $(-1, 1)$. Show directly from the weak-derivative definition that $Df(x) = \mathbf{1}_{(0, 1)}(x)$ (the Heaviside step function), and compute $\|f\|_{W^1_2(-1, 1)}^2$.

**Worked Answer:**
Let $\varphi \in C_c^\infty(-1, 1)$ (smooth with $\varphi(-1) = \varphi(1) = 0$). Then:
$$\int_{-1}^{1} \max(0, x)\,\varphi'(x)\,\mathrm{d}x = \int_{0}^{1} x\,\varphi'(x)\,\mathrm{d}x = \Bigl[x\,\varphi(x)\Bigr]_0^1 - \int_{0}^{1} 1\cdot\varphi(x)\,\mathrm{d}x = -\int_{-1}^{1} \mathbf{1}_{(0,1)}(x)\,\varphi(x)\,\mathrm{d}x.$$
The boundary term vanishes at $x = 1$ (since $\varphi(1) = 0$) and at $x = 0$ (since $x = 0$). Thus $Df = \mathbf{1}_{(0,1)} \in L^2(-1, 1)$!
Now compute the squared Sobolev norm:
$$\|f\|_{W^1_2(-1,1)}^2 = \int_{-1}^{1} |f(x)|^2\,\mathrm{d}x + \int_{-1}^{1} |Df(x)|^2\,\mathrm{d}x = \int_0^1 x^2\,\mathrm{d}x + \int_0^1 1\,\mathrm{d}x = \frac{1}{3} + 1 = \frac{4}{3}. \quad \checkmark$$
