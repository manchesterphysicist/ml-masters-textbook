# Chapter 15 — Deep Generative Models: VAEs, EBMs, Score Matching, GANs & Flows

> **Module:** `M15` (Part IV — Deep Learning, CV & NLP) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 2.5 h | **Companion Lab:** `L19` (*Convolutional VAE on Binarized MNIST*)

### Prerequisites
- **Chapter 12 (`M12`):** Kullback–Leibler (KL) divergence (forward vs. reverse asymmetry), Evidence Lower Bound (ELBO), mean-field variational inference, and score-function (REINFORCE) vs. reparameterization (pathwise) gradient estimators.
- **Chapter 13 (`M13`):** Detailed balance, overdamped Langevin SDE, Fokker–Planck PDE, Unadjusted Langevin Algorithm (ULA), Parallel Tempering (Replica Exchange), and self-normalized importance sampling (SNIS).
- **Chapter 14 (`M14`):** Multi-layer perceptrons, reverse-mode automatic differentiation (vector–Jacobian products, VJPs), batch normalization, 2D discrete convolution, and Adam optimization.
- Everything additional — matrix trace identities & Hutchinson's trace estimator, multivariate integration by parts, the diffeomorphic change-of-variables Jacobian determinant theorem, and 2D transposed convolution arithmetic — is developed self-contained in **§15.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate **Probabilistic PCA (pPCA)**, derive the amortized Gaussian **Variational Autoencoder (VAE)** ELBO, prove the closed-form multivariate Gaussian KL divergence, apply the **reparameterization trick**, prove **IWAE** bound monotonicity, and derive the **semi-supervised M2 VAE** objective.
2. Specify **Energy-Based Models (EBMs)**, derive the exact log-likelihood gradient (positive and negative phases), fix sign errors in **Contrastive Divergence (CD-$k$)** (`E-P0-14`), and generate samples via **overdamped Langevin dynamics** and **Parallel Tempering**.
3. Define the **Fisher divergence**, prove **Hyvärinen's implicit score matching** identity via integration by parts, derive **Sliced Score Matching (SSM)** and its variance-reduced variant, and quantify Gaussian vs. Rademacher projection variance.
4. Derive **Wake–Sleep**, **Reweighted Wake–Sleep (RWS)**, and **amortized importance sampling**; prove the **optimal GAN discriminator** and its exact **Jensen–Shannon divergence** objective; and apply **Normalizing Flows** (**RealNVP** affine coupling layers) for exact maximum likelihood estimation.
5. Diagnose critical implementation pitfalls including Bernoulli double-sigmoid/underflow, ignored `kld_weight` (`E-P0-22`), missing final `ReLU`, and batch-size double-counted epoch loss (`E-P0-29`).
6. Complete **Companion Lab `L19`**, implementing a `<10k`-parameter-per-network convolutional VAE on binarized MNIST with verified tensor shapes, numerical stability, and 2D latent traversal.

---

## `15.0` Prerequisite Bridge: Matrix Trace, Integration by Parts & Jacobian Change of Variables

### Unified Notation Bridge

Primary sources for `M15` (`MLMI/4F10/03`, `MLMI/MLMI4/1`, `Part-IIB-Notes/4M24.tex`, `comp0171` Weeks 8 & 10 / CW2 Part 2, and `dl_for_computer_vision/vae.py`) use conflicting symbols for parameters, latents, step sizes, and inverse temperatures. This chapter enforces `02_NOTATION_AND_ANNOTATIONS.md` strictly:

| Concept | Canonical Symbol (This Chapter) | Source Variants Replaced |
|---|---|---|
| Observed data & latent vector | $\mathbf{x}_n \in \mathbb{R}^D$, $\mathbf{z}_n \in \mathbb{R}^K$ ($K < D$ for VAEs; $K = D$ for flows) | `MLMI4/1` uses $y_n$ for data and $x_n$ for latent |
| Dataset & minibatch size | $\mathcal{D} = \{\mathbf{x}_n\}_{n=1}^N$, minibatch size $B$ | `comp0171` W8 p. 43 writes $M$ for minibatch size |
| Generative vs. inference parameters | Generative $\boldsymbol{\theta}$ ($p_{\boldsymbol{\theta}}$), encoder/guide $\boldsymbol{\phi}$ ($q_{\boldsymbol{\phi}}$), discriminator $\boldsymbol{\psi}$ ($D_{\boldsymbol{\psi}}$) | `MLMI/4F10/03` uses $\boldsymbol{\lambda}$ (gen) and $\tilde{\boldsymbol{\lambda}}$ (var); `4M24.tex` uses $\theta$ |
| Matrix transpose & trace | $\mathbf{A}^\top$, $\mathrm{tr}(\mathbf{A})$ | `MLMI` uses `A^T`; `4M24.tex` uses `\text{Tr}` |
| Information units | **Nats** ($\ln$) everywhere for $H(\cdot)$, $D_{\mathrm{KL}}(\cdot\|\cdot)$, $D_{\mathrm{JS}}(\cdot\|\cdot)$, $\mathcal{L}$ | Mixed `log` (natural) across sources |
| ELBO / variational lower bound | $\mathcal{L}(\mathbf{x}; \boldsymbol{\phi}, \boldsymbol{\theta}) \le \ln p_{\boldsymbol{\theta}}(\mathbf{x})$ (maximize $\mathcal{L}$) | `MLMI/4F10/03` writes $\mathcal{F}(q,\boldsymbol{\lambda})$; `comp0171` writes $\mathcal{L}$ |
| Inverse temperature vs. $\beta$-VAE weight | $\beta_{\mathrm{temp}} > 0$ (Boltzmann EBM / PT); $\beta_{\mathrm{KL}} > 0$ ($\beta$-VAE `kld_weight`) | `4M24.tex` writes $\beta$; `dl_for_cv` writes `kld_weight` (plain $\beta$ is reserved globally for precision) |
| Langevin step size & learning rate | $\epsilon > 0$ (Langevin/ULA discretization step); $\eta_t > 0$ (gradient optimizer LR) | `4M24.tex` writes $\gamma$ for Langevin step (globally reserved for RL discount) |
| Supervised / unsupervised split (M2 VAE) | $N_s$ labeled pairs, $N_u$ unlabeled points, classifier weight $\alpha_{\mathrm{cls}} > 0$ | `comp0171` W8 pp. 62–65 writes $N^s, N^u, \alpha$ |

---

### Lemma 15.0.1 (Matrix Trace Identities & Hutchinson's Trace Estimator)

For compatible matrices $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{D \times D}$ and column vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^D$:
1. **Linearity & cyclicity:** $\mathrm{tr}(a\mathbf{A} + b\mathbf{B}) = a\,\mathrm{tr}(\mathbf{A}) + b\,\mathrm{tr}(\mathbf{B})$, $\mathrm{tr}(\mathbf{A}^\top) = \mathrm{tr}(\mathbf{A})$, and $\mathrm{tr}(\mathbf{A}\mathbf{B}) = \mathrm{tr}(\mathbf{B}\mathbf{A})$ (hence $\mathbf{v}^\top\mathbf{A}\mathbf{v} = \mathrm{tr}(\mathbf{v}^\top\mathbf{A}\mathbf{v}) = \mathrm{tr}(\mathbf{A}\mathbf{v}\mathbf{v}^\top)$).
2. **Expectation of quadratic forms:** If $\mathbb{E}[\mathbf{v}] = \mathbf{0}$ and $\mathrm{Cov}[\mathbf{v}] = \mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}_D$, then
   $$\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top\mathbf{A}\mathbf{v}\right] = \mathbb{E}_{\mathbf{v}}\!\left[\mathrm{tr}(\mathbf{A}\mathbf{v}\mathbf{v}^\top)\right] = \mathrm{tr}\!\left(\mathbf{A}\,\mathbb{E}_{\mathbf{v}}[\mathbf{v}\mathbf{v}^\top]\right) = \mathrm{tr}(\mathbf{A}\mathbf{I}_D) = \mathrm{tr}(\mathbf{A}).$$
3. **Hutchinson variance (Gaussian vs. Rademacher):** For any symmetric matrix $\mathbf{A} = \mathbf{A}^\top \in \mathbb{R}^{D \times D}$:
   - If $\mathbf{v} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D)$ (standard Gaussian), then
     $$\mathrm{Var}_{\mathbf{v}}(\mathbf{v}^\top\mathbf{A}\mathbf{v}) = 2\|\mathbf{A}\|_F^2 = 2\sum_{i=1}^D A_{ii}^2 + 2\sum_{i \neq j} A_{ij}^2.$$
   - If $v_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\{-1, +1\})$ (Rademacher), then $v_i^2 = 1$ deterministically, so diagonal terms contribute **zero** variance:
     $$\mathrm{Var}_{\mathbf{v}}(\mathbf{v}^\top\mathbf{A}\mathbf{v}) = 2\sum_{i \neq j} A_{ij}^2 = 2\|\mathbf{A} - \mathrm{diag}(\mathbf{A})\|_F^2.$$

*Proof of (3).* For Gaussian $\mathbf{v}$, diagonalize $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ and set $\mathbf{u} = \mathbf{Q}^\top\mathbf{v} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D)$. Then $\mathbf{v}^\top\mathbf{A}\mathbf{v} = \sum_{i=1}^D \lambda_i u_i^2$ with independent $u_i^2 \sim \chi^2_1$, each having $\mathrm{Var}(u_i^2) = 2$. Hence $\mathrm{Var}(\mathbf{v}^\top\mathbf{A}\mathbf{v}) = 2\sum_{i=1}^D \lambda_i^2 = 2\,\mathrm{tr}(\mathbf{A}^2) = 2\|\mathbf{A}\|_F^2$. For Rademacher $\mathbf{v}$, write $\mathbf{v}^\top\mathbf{A}\mathbf{v} = \sum_i A_{ii} + 2\sum_{i < j} A_{ij} v_i v_j$. The products $v_i v_j$ ($i < j$) have zero mean, unit variance, and are **pairwise uncorrelated** because for $(i,j) \neq (k,\ell)$ at least one index appears once (with $\mathbb{E}[v_r] = 0$). Therefore $\mathrm{Var}(\mathbf{v}^\top\mathbf{A}\mathbf{v}) = 4\sum_{i < j} A_{ij}^2 = 2\sum_{i \neq j} A_{ij}^2$. $\square$

---

### Lemma 15.0.2 (Multivariate Integration by Parts / Divergence Theorem)

Let $f, g : \mathbb{R}^D \to \mathbb{R}$ be continuously differentiable ($C^1$) scalar fields such that $f(\mathbf{x})g(\mathbf{x}) \to 0$ as $\|\mathbf{x}\|_2 \to \infty$ sufficiently fast that boundary integrals over the sphere $S_R = \{\mathbf{x} : \|\mathbf{x}\|_2 = R\}$ vanish as $R \to \infty$, and both integrals below converge absolutely. Then for each coordinate $i \in \{1, \dots, D\}$:
$$\int_{\mathbb{R}^D} f(\mathbf{x})\,\frac{\partial g(\mathbf{x})}{\partial x_i}\,d\mathbf{x} = -\int_{\mathbb{R}^D} \frac{\partial f(\mathbf{x})}{\partial x_i}\,g(\mathbf{x})\,d\mathbf{x}.$$
Equivalently, for a $C^1$ vector field $\mathbf{h} : \mathbb{R}^D \to \mathbb{R}^D$ with vanishing flux at infinity,
$$\int_{\mathbb{R}^D} f(\mathbf{x})\,\big(\nabla_{\mathbf{x}} \cdot \mathbf{h}(\mathbf{x})\big)\,d\mathbf{x} = -\int_{\mathbb{R}^D} \nabla_{\mathbf{x}} f(\mathbf{x})^\top \mathbf{h}(\mathbf{x})\,d\mathbf{x}.$$

*Proof.* Apply Fubini's theorem to integrate with respect to $x_i$ first using the 1D Fundamental Theorem of Calculus:
$$\int_{-R}^{R} f(\mathbf{x})\,\partial_{x_i} g(\mathbf{x})\,dx_i = \big[f(\mathbf{x})g(\mathbf{x})\big]_{x_i=-R}^{x_i=+R} - \int_{-R}^{R} (\partial_{x_i} f(\mathbf{x}))\,g(\mathbf{x})\,dx_i.$$
The boundary bracket vanishes as $R \to \infty$ by hypothesis. Summing over $i=1,\dots,D$ with $g = h_i$ yields the divergence form. $\square$

---

### Lemma 15.0.3 (Diffeomorphic Change-of-Variables Theorem)

Let $\mathbf{f} : \mathbb{R}^D \to \mathbb{R}^D$ be a $C^1$ **diffeomorphism** (bijective, differentiable, with differentiable inverse $\mathbf{f}^{-1} : \mathbb{R}^D \to \mathbb{R}^D$). If $\mathbf{z} \sim p_Z$ and $\mathbf{x} = \mathbf{f}(\mathbf{z})$, then the induced density $p_X$ satisfies:
$$p_X(\mathbf{x}) = p_Z\!\big(\mathbf{f}^{-1}(\mathbf{x})\big)\,\left|\det \mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})\right| = p_Z(\mathbf{z})\,\left|\det \mathbf{J}_{\mathbf{f}}(\mathbf{z})\right|^{-1},$$
where $[\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})]_{ij} = \frac{\partial [\mathbf{f}^{-1}(\mathbf{x})]_i}{\partial x_j}$ and $[\mathbf{J}_{\mathbf{f}}(\mathbf{z})]_{ij} = \frac{\partial [\mathbf{f}(\mathbf{z})]_i}{\partial z_j}$. In log-space:
$$\ln p_X(\mathbf{x}) = \ln p_Z\!\big(\mathbf{f}^{-1}(\mathbf{x})\big) + \ln\!\left|\det \mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})\right| = \ln p_Z(\mathbf{z}) - \ln\!\left|\det \mathbf{J}_{\mathbf{f}}(\mathbf{z})\right|.$$
1. **Composition rule:** If $\mathbf{f} = \mathbf{f}_L \circ \cdots \circ \mathbf{f}_1$, set $\mathbf{h}_0 = \mathbf{z}$ and $\mathbf{h}_\ell = \mathbf{f}_\ell(\mathbf{h}_{\ell-1})$ with $\mathbf{h}_L = \mathbf{x}$. By the chain rule and $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$,
   $$\ln p_X(\mathbf{x}) = \ln p_Z(\mathbf{h}_0) + \sum_{\ell=1}^L \ln\!\left|\det \mathbf{J}_{\mathbf{f}_\ell^{-1}}(\mathbf{h}_\ell)\right| = \ln p_Z(\mathbf{h}_0) - \sum_{\ell=1}^L \ln\!\left|\det \mathbf{J}_{\mathbf{f}_\ell}(\mathbf{h}_{\ell-1})\right|.$$
2. **Triangular Jacobian speedup:** For an arbitrary $D\times D$ Jacobian, computing $\det\mathbf{J}$ costs $\mathcal{O}(D^3)$. If $\mathbf{J}$ is lower- or upper-triangular (or block-triangular with diagonal blocks $\mathbf{I}$ and $\mathbf{D}$), then $\ln|\det\mathbf{J}| = \sum_{i=1}^D \ln|J_{ii}|$ in **$\mathcal{O}(D)$** time.

---

### Lemma 15.0.4 (2D Convolution & Transposed Convolution Arithmetic; `E-P1-17`)

For a 2D spatial input of height $H_{\mathrm{in}}$ with kernel size $k$, stride $s$, padding $p$, and dilation $d$ (same formula for width $W$):
- **`Conv2d` output size:**
  $$H_{\mathrm{out}}^{\mathrm{conv}} = \left\lfloor \frac{H_{\mathrm{in}} + 2p - d(k - 1) - 1}{s} \right\rfloor + 1.$$
- **`ConvTranspose2d` output size** (with `output_padding` $p_{\mathrm{out}} \in \{0, \dots, \min(s, d) - 1\}$ resolving floor ambiguity when $s > 1$):
  $$H_{\mathrm{out}}^{\mathrm{tconv}} = (H_{\mathrm{in}} - 1)s - 2p + d(k - 1) + p_{\mathrm{out}} + 1.$$

Mathematically, if a valid/padded convolution is expressed as a sparse matrix multiplication $\mathrm{vec}(\mathbf{y}) = \mathbf{C}\,\mathrm{vec}(\mathbf{x})$, then a **transposed convolution** applies the transpose $\mathbf{C}^\top$: each input pixel $x_{i,j}$ **scales** the entire $k\times k$ kernel $\mathbf{K}$ and **adds** it to the output patch anchored at $(si - p, sj - p)$.

**Transcribed Example (`dl_for_computer_vision/images/transposed_convolution.png`, `E-P1-17`):** Let $s = 1$, $p = 0$, $d = 1$, $p_{\mathrm{out}} = 0$, with $2\times 2$ input and $2\times 2$ kernel:
$$\mathbf{X} = \begin{pmatrix} 0 & 1 \\ 2 & 3 \end{pmatrix}, \qquad \mathbf{K} = \begin{pmatrix} 3 & 1 \\ 0 & 2 \end{pmatrix} \;\Longrightarrow\; H_{\mathrm{out}}^{\mathrm{tconv}} = (2-1)(1) - 0 + 1 + 0 + 1 = 3.$$
Summing the four shifted, pixel-scaled copies of $\mathbf{K}$ inside a $3\times 3$ zero canvas gives:
$$\mathbf{Y} = \begin{pmatrix} 0 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix} + \begin{pmatrix} 0 & 3 & 1 \\ 0 & 0 & 2 \\ 0 & 0 & 0 \end{pmatrix} + \begin{pmatrix} 0 & 0 & 0 \\ 6 & 2 & 0 \\ 0 & 4 & 0 \end{pmatrix} + \begin{pmatrix} 0 & 0 & 0 \\ 0 & 9 & 3 \\ 0 & 0 & 6 \end{pmatrix} = \begin{pmatrix} 0 & 3 & 1 \\ 6 & 11 & 5 \\ 0 & 4 & 6 \end{pmatrix}.$$
Notice the center entry $Y_{1,1} = 0 + 0 + 2 + 9 = 11$, and when `s = 2, k = 3, p = 1` is applied to the $9\times 13$ binary `alien` image in `dl_for_computer_vision/vae.py`: `Conv2d` maps $(9,13) \to (5,7)$ and `ConvTranspose2d` with $p_{\mathrm{out}} = 0$ maps $(5,7) \to (9,13)$ exactly (whereas $p_{\mathrm{out}} = 1$ would produce $(10,14)$).

---

## `15.1` Probabilistic PCA, Amortized Gaussian VAEs, Reparameterization Trick & Semi-Supervised M2 VAE

### 15.1.1 Discriminative vs. Generative Modeling

Given labeled observations $\{(\mathbf{x}_n, y_n)\}_{n=1}^N$:
- A **discriminative model** learns the conditional distribution $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$ (or point predictor $f_{\boldsymbol{\theta}}(\mathbf{x}) \approx y$).
- A **generative model** learns the data marginal $p_{\boldsymbol{\theta}}(\mathbf{x})$ (unsupervised) or the joint distribution $p_{\boldsymbol{\theta}}(\mathbf{x}, y)$ (supervised/semi-supervised), enabling ancestral sampling, density evaluation (in tractable families), representation learning, and semi-supervised learning.

As highlighted in `comp0171` Week 8 (citing Ng & Jordan, 2002), a generative classifier (e.g., Gaussian naïve Bayes) and its discriminative counterpart (logistic regression) operate in two distinct sample-size regimes: the generative model typically converges faster in the **small-data regime** (stronger distributional inductive bias, $\mathcal{O}(\ln D)$ samples), while the discriminative model achieves lower asymptotic error in the **large-data regime** when the generative assumption $p(\mathbf{x}\mid y)$ is misspecified.

### 15.1.2 Linear Latent Variable Models & Probabilistic PCA (`E-P0-13`)

For centered data $\mathbf{X} \in \mathbb{R}^{N \times D}$ ($\frac{1}{N}\sum_{n=1}^N \mathbf{x}_n = \mathbf{0}$) and target latent dimension $K < D$, classical **PCA** seeks $\mathbf{Z} \in \mathbb{R}^{N \times K}$ and $\mathbf{W} \in \mathbb{R}^{D \times K}$ with $\mathbf{W}^\top\mathbf{W} = \mathbf{I}_K$ minimizing the Frobenius reconstruction error (correcting `comp0171` W8 p. 9, which writes $\|\mathbf{X} - \hat{\mathbf{X}}\|_2^2$ instead of $\|\mathbf{X} - \hat{\mathbf{X}}\|_F^2$):
$$\min_{\mathbf{W}, \mathbf{Z}} \|\mathbf{X} - \mathbf{Z}\mathbf{W}^\top\|_F^2 = \min_{\mathbf{W}, \mathbf{Z}} \sum_{n=1}^N \|\mathbf{x}_n - \mathbf{W}\mathbf{z}_n\|_2^2.$$
Alternating minimization gives: (1) $\mathbf{z}_n = \mathbf{W}^\top\mathbf{x}_n$ for fixed orthonormal $\mathbf{W}$; (2) $\mathbf{W} = \mathbf{X}^\top\mathbf{Z}(\mathbf{Z}^\top\mathbf{Z})^{-1}$ for fixed $\mathbf{Z}$ (in practice solved directly via truncated SVD of $\mathbf{X}$).

**Probabilistic PCA (pPCA; Roweis, 1998; Tipping & Bishop, 1999)** turns PCA into a latent-variable generative model (with **Factor Analysis** generalizing isotropic noise $\sigma^2\mathbf{I}_D$ to diagonal $\boldsymbol{\Psi} = \mathrm{diag}(\psi_1, \dots, \psi_D)$):
$$p(\mathbf{z}_n) = \mathcal{N}(\mathbf{z}_n \mid \mathbf{0}, \mathbf{I}_K), \qquad p(\mathbf{x}_n \mid \mathbf{z}_n) = \mathcal{N}(\mathbf{x}_n \mid \mathbf{W}\mathbf{z}_n + \boldsymbol{\mu}, \sigma^2\mathbf{I}_D).$$
Because both prior and conditional likelihood are linear-Gaussian, both the **marginal likelihood** and the **exact latent posterior** are closed-form Gaussians (full derivation in Chapter 08, §08.3):
$$p(\mathbf{x}_n \mid \mathbf{W}, \boldsymbol{\mu}, \sigma^2) = \mathcal{N}\!\left(\mathbf{x}_n \;\middle|\; \boldsymbol{\mu},\; \mathbf{W}\mathbf{W}^\top + \sigma^2\mathbf{I}_D\right),$$
$$p(\mathbf{z}_n \mid \mathbf{x}_n) = \mathcal{N}\!\left(\mathbf{z}_n \;\middle|\; \mathbf{M}^{-1}\mathbf{W}^\top(\mathbf{x}_n - \boldsymbol{\mu}),\; \sigma^2\mathbf{M}^{-1}\right), \qquad \mathbf{M} = \mathbf{W}^\top\mathbf{W} + \sigma^2\mathbf{I}_K.$$
*(Source typo fixed: `comp0171` W8 pp. 17–18 writes $\mathbf{x} - \boldsymbol{\mu}$ without subscript $i$ on $\mathbf{x}_i$.)*

If $\mathbf{S} = \frac{1}{N}\sum_{n=1}^N (\mathbf{x}_n - \bar{\mathbf{x}})(\mathbf{x}_n - \bar{\mathbf{x}})^\top$ has eigendecomposition eigenvalues $\lambda_1 \ge \dots \ge \lambda_D$ and top-$K$ eigenvectors $\mathbf{U}_K \in \mathbb{R}^{D \times K}$ with $\boldsymbol{\Lambda}_K = \mathrm{diag}(\lambda_1, \dots, \lambda_K)$, the Tipping–Bishop MLEs are:
$$\hat{\sigma}_{\mathrm{ML}}^2 = \frac{1}{D - K}\sum_{j=K+1}^D \lambda_j, \qquad \widehat{\mathbf{W}}_{\mathrm{ML}} = \mathbf{U}_K\!\left(\boldsymbol{\Lambda}_K - \hat{\sigma}_{\mathrm{ML}}^2\mathbf{I}_K\right)^{1/2}\mathbf{R},$$
for any orthogonal matrix $\mathbf{R} \in O(K)$. *(Resolves `E-P0-13`: `MLMI/MLMI4/1_Non_Linear_Dimensionality_Reduction.ipynb` Cell 5 omits the square and writes $\sigma^{\mathrm{ML}}$ instead of $\hat{\sigma}_{\mathrm{ML}}^2$.)* In the zero-noise limit $\sigma^2 \to 0^+$ with $\mathbf{W}^\top\mathbf{W} = \mathbf{I}_K$, we have $\mathbf{M} \to \mathbf{I}_K$, posterior covariance $\sigma^2\mathbf{M}^{-1} \to \mathbf{0}$, and posterior mean $\mathbf{M}^{-1}\mathbf{W}^\top(\mathbf{x}_n - \boldsymbol{\mu}) \to \mathbf{W}^\top(\mathbf{x}_n - \boldsymbol{\mu})$ — recovering orthogonal PCA projection exactly.

### 15.1.3 Variational Autoencoders (VAEs) & Amortized Inference

Replacing the linear decoder $\mathbf{W}\mathbf{z}_n + \boldsymbol{\mu}$ with a deep neural network $\mathbf{f}_{\boldsymbol{\theta}}(\mathbf{z}_n)$ yields a **deep latent-variable model**:
$$p(\mathbf{z}_n) = \mathcal{N}(\mathbf{z}_n \mid \mathbf{0}, \mathbf{I}_K), \qquad p_{\boldsymbol{\theta}}(\mathbf{x}_n \mid \mathbf{z}_n) = \mathcal{N}\!\left(\mathbf{x}_n \;\middle|\; \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{z}_n),\, \sigma^2\mathbf{I}_D\right) \;\;\text{or}\;\; \prod_{d=1}^D \mathrm{Bernoulli}\!\left(x_{nd} \;\middle|\; \sigma(u_{\boldsymbol{\theta}, d}(\mathbf{z}_n))\right).$$
Because $\mathbf{f}_{\boldsymbol{\theta}}(\mathbf{z}_n)$ is nonlinear, **both** the marginal likelihood $\ln p_{\boldsymbol{\theta}}(\mathbf{x}_n) = \ln \int p_{\boldsymbol{\theta}}(\mathbf{x}_n\mid\mathbf{z}_n)p(\mathbf{z}_n)\,d\mathbf{z}_n$ and the true posterior $p_{\boldsymbol{\theta}}(\mathbf{z}_n\mid\mathbf{x}_n)$ are analytically intractable.

Instead of optimizing separate local variational parameters for every datapoint $n = 1, \dots, N$ (which scales poorly with $N$ and cannot infer $\mathbf{z}_*$ for an unseen test point $\mathbf{x}_*$ without re-optimizing), a **Variational Autoencoder (VAE; Kingma & Welling, 2014; Rezende et al., 2014)** performs **amortized variational inference**: a single shared **inference network (encoder / guide)** with parameters $\boldsymbol{\phi}$ maps any input $\mathbf{x}$ directly to the parameters of a factorized Gaussian approximate posterior:
$$q_{\boldsymbol{\phi}}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}\!\left(\mathbf{z} \;\middle|\; \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}),\, \mathrm{diag}\!\big(\boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x})^2\big)\right).$$
To enforce positivity $\sigma_{\boldsymbol{\phi}, k}(\mathbf{x}) > 0$ smoothly, the encoder network outputs the **log-variance** vector $\boldsymbol{\ell}_{\boldsymbol{\phi}}(\mathbf{x}) = \ln \boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x})^2$ (so $\boldsymbol{\sigma}_{\boldsymbol{\phi}} = \exp(\tfrac{1}{2}\boldsymbol{\ell}_{\boldsymbol{\phi}})$) or log standard deviation $\ln \boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x})$ (or applies `softplus`).

#### Derivation of the Per-Datapoint and Dataset ELBO

Starting from the non-negative reverse KL divergence $D_{\mathrm{KL}}(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \| p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})) \ge 0$ (proven via $\ln y \le y - 1$ below):
$$\begin{aligned}
D_{\mathrm{KL}}\!\big(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \,\|\, p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})\big)
&= \int q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \ln \frac{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}{p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})}\,d\mathbf{z} \\
&= \int q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \ln \frac{p_{\boldsymbol{\theta}}(\mathbf{x})\,q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}{p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})}\,d\mathbf{z} \\
&= -\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\!\left[\ln \frac{p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})}{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\right] + \ln p_{\boldsymbol{\theta}}(\mathbf{x}).
\end{aligned}$$
Rearranging gives the exact decomposition (in nats):
$$\ln p_{\boldsymbol{\theta}}(\mathbf{x}_n) = \mathcal{L}(\mathbf{x}_n; \boldsymbol{\phi}, \boldsymbol{\theta}) + D_{\mathrm{KL}}\!\big(q_{\boldsymbol{\phi}}(\mathbf{z}_n\mid\mathbf{x}_n) \,\|\, p_{\boldsymbol{\theta}}(\mathbf{z}_n\mid\mathbf{x}_n)\big) \ge \mathcal{L}(\mathbf{x}_n; \boldsymbol{\phi}, \boldsymbol{\theta}),$$
where the **per-datapoint ELBO** splits cleanly into a **reconstruction term** minus a **KL regularization term**:
$$\mathcal{L}(\mathbf{x}_n; \boldsymbol{\phi}, \boldsymbol{\theta})
= \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}_n\mid\mathbf{x}_n)}\!\left[\ln \frac{p_{\boldsymbol{\theta}}(\mathbf{x}_n, \mathbf{z}_n)}{q_{\boldsymbol{\phi}}(\mathbf{z}_n\mid\mathbf{x}_n)}\right]
= \underbrace{\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}_n\mid\mathbf{x}_n)}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}_n \mid \mathbf{z}_n)\big]}_{\text{reconstruction log-likelihood}}
- \underbrace{D_{\mathrm{KL}}\!\big(q_{\boldsymbol{\phi}}(\mathbf{z}_n\mid\mathbf{x}_n) \,\|\, p(\mathbf{z}_n)\big)}_{\text{prior regularization (nats)}}.$$
The bound is tight ($\mathcal{L} = \ln p_{\boldsymbol{\theta}}(\mathbf{x}_n)$) if and only if $q_{\boldsymbol{\phi}}(\mathbf{z}_n\mid\mathbf{x}_n) = p_{\boldsymbol{\theta}}(\mathbf{z}_n\mid\mathbf{x}_n)$ almost everywhere. Because the dataset is i.i.d., $\ln p_{\boldsymbol{\theta}}(\mathbf{X}) = \sum_{n=1}^N \ln p_{\boldsymbol{\theta}}(\mathbf{x}_n) \ge \sum_{n=1}^N \mathcal{L}(\mathbf{x}_n; \boldsymbol{\phi}, \boldsymbol{\theta}) =: \mathcal{L}(\mathbf{X}; \boldsymbol{\phi}, \boldsymbol{\theta})$, and for a uniform random minibatch $\mathcal{B} \subset \{1,\dots,N\}$ of size $B$, the **unbiased minibatch estimator** is
$$\widehat{\mathcal{L}}(\mathbf{X}; \boldsymbol{\phi}, \boldsymbol{\theta}) = \frac{N}{B}\sum_{n \in \mathcal{B}} \mathcal{L}(\mathbf{x}_n; \boldsymbol{\phi}, \boldsymbol{\theta}).$$

**Exact-EM vs. Variational EM (`MLMI/4F10/03` C3 correction):** Classical EM sets $q^{(k)}(\mathbf{z}) = p(\mathbf{z}\mid\mathbf{x};\boldsymbol{\theta}^{(k)})$ so the bound is tight at $\boldsymbol{\theta}^{(k)}$, guaranteeing monotonic log-likelihood improvement:
$$\ln p(\mathbf{x};\boldsymbol{\theta}^{(k)}) = \mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k)}) \le \mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k+1)}) \le \ln p(\mathbf{x};\boldsymbol{\theta}^{(k+1)}).$$
When $q$ is restricted to an approximate family (Variational EM / VAE), the first step is an inequality $\ln p(\mathbf{x};\boldsymbol{\theta}^{(k)}) \ge \mathcal{L}(q^{(k)},\boldsymbol{\theta}^{(k)})$, so monotonic ascent is guaranteed **only for the ELBO $\mathcal{L}$**, not necessarily for $\ln p(\mathbf{x};\boldsymbol{\theta})$ itself (correcting the chained inequality printed in `MLMI/4F10/03` Cell 3).

**Variational Inference as an Autoencoder (`MLMI/MLMI4/1` C6):** For a Gaussian decoder $p_{\boldsymbol{\theta}}(\mathbf{x}\mid\mathbf{z}) = \mathcal{N}(\mathbf{x}\mid \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{z}), \sigma^2\mathbf{I}_D)$, the ELBO takes the regularized autoencoder form
$$\mathcal{L}(\mathbf{x}; q, \boldsymbol{\theta}) = -\frac{1}{2\sigma^2}\,\mathbb{E}_{q(\mathbf{z})}\!\left[\|\mathbf{x} - \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{z})\|_2^2\right] - \frac{D}{2}\ln(2\pi\sigma^2) - D_{\mathrm{KL}}\!\big(q(\mathbf{z}) \,\|\, p(\mathbf{z})\big).$$
This unifies four latent-variable inference regimes:

| Inference Flavour | Variational Family $q(\mathbf{z})$ | Optimization Objective |
|---|---|---|
| **Fixed-Family VI** | $q(\mathbf{z}) = \mathcal{N}(\mathbf{z} \mid \boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$ (local per $n$) | $\arg\max_{\boldsymbol{\theta}, \{\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q\}} \mathcal{L}$ |
| **Mean-Field / Structured VI** | $q(\mathbf{z}) = \prod_{k=1}^K q_k(z_k)$ | $\arg\max_{\boldsymbol{\theta}, \{q_k\}} \mathcal{L}$ (CAVI) |
| **Recognition Model (VAE)** | $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) = \mathcal{N}(\mathbf{z} \mid \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}), \mathrm{diag}(\boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x})^2))$ | $\arg\max_{\boldsymbol{\phi}, \boldsymbol{\theta}} \mathcal{L}$ (amortized SGD) |
| **Back-Constrained GP-LVM** | $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) = \delta(\mathbf{z} - g_{\boldsymbol{\phi}}(\mathbf{x}))$ (point mass) | $\arg\max_{\boldsymbol{\phi}, \boldsymbol{\theta}} \ln p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}=g_{\boldsymbol{\phi}}(\mathbf{x}))$ |

### 15.1.4 Closed-Form Multivariate Gaussian KL Divergence

First, recall **Gibbs' inequality** (fixing the missing `\ln` and flipped inequality sign in `MLMI/4F10/03` Cell 2): using $\ln y \le y - 1$ for all $y > 0$ (equality iff $y = 1$),
$$-D_{\mathrm{KL}}(p \| q) = \int p(\mathbf{z})\ln\frac{q(\mathbf{z})}{p(\mathbf{z})}\,d\mathbf{z} \le \int p(\mathbf{z})\!\left(\frac{q(\mathbf{z})}{p(\mathbf{z})} - 1\right)d\mathbf{z} = 1 - 1 = 0 \;\Longrightarrow\; D_{\mathrm{KL}}(p\|q) \ge 0.$$

**Theorem 15.1.1 (Multivariate Gaussian KL Divergence).** *For $p_1 = \mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ and $p_2 = \mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ on $\mathbb{R}^K$ with $\boldsymbol{\Sigma}_1, \boldsymbol{\Sigma}_2 \succ 0$:*
$$D_{\mathrm{KL}}(p_1 \| p_2) = \frac{1}{2}\!\left[\mathrm{tr}\!\big(\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Sigma}_1\big) - K + (\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1)^\top \boldsymbol{\Sigma}_2^{-1}(\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1) + \ln\frac{|\boldsymbol{\Sigma}_2|}{|\boldsymbol{\Sigma}_1|}\right].$$

*Proof.* Write $\ln\frac{p_1(\mathbf{z})}{p_2(\mathbf{z})} = \frac{1}{2}\ln\frac{|\boldsymbol{\Sigma}_2|}{|\boldsymbol{\Sigma}_1|} - \frac{1}{2}(\mathbf{z}-\boldsymbol{\mu}_1)^\top\boldsymbol{\Sigma}_1^{-1}(\mathbf{z}-\boldsymbol{\mu}_1) + \frac{1}{2}(\mathbf{z}-\boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_2^{-1}(\mathbf{z}-\boldsymbol{\mu}_2)$. Take $\mathbb{E}_{p_1}[\cdot]$:
- Using Lemma 15.0.1, $\mathbb{E}_{p_1}[(\mathbf{z}-\boldsymbol{\mu}_1)^\top\boldsymbol{\Sigma}_1^{-1}(\mathbf{z}-\boldsymbol{\mu}_1)] = \mathrm{tr}(\boldsymbol{\Sigma}_1^{-1}\mathbb{E}_{p_1}[(\mathbf{z}-\boldsymbol{\mu}_1)(\mathbf{z}-\boldsymbol{\mu}_1)^\top]) = \mathrm{tr}(\mathbf{I}_K) = K$.
- Writing $\mathbf{z}-\boldsymbol{\mu}_2 = (\mathbf{z}-\boldsymbol{\mu}_1) + (\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)$ and noting $\mathbb{E}_{p_1}[\mathbf{z}-\boldsymbol{\mu}_1] = \mathbf{0}$ eliminates cross terms:
  $$\mathbb{E}_{p_1}\!\big[(\mathbf{z}-\boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_2^{-1}(\mathbf{z}-\boldsymbol{\mu}_2)\big] = \mathrm{tr}(\boldsymbol{\Sigma}_2^{-1}\boldsymbol{\Sigma}_1) + (\boldsymbol{\mu}_1-\boldsymbol{\mu}_2)^\top\boldsymbol{\Sigma}_2^{-1}(\boldsymbol{\mu}_1-\boldsymbol{\mu}_2).$$
Combining the three terms completes the proof. $\square$

**VAE diagonal specialization:** Setting $p_1 = q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\sigma_1^2, \dots, \sigma_K^2))$ and $p_2 = p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_K)$ gives the exact analytical KL penalty:
$$D_{\mathrm{KL}}\!\big(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}_K)\big) = \frac{1}{2}\sum_{k=1}^K \left(\mu_k^2 + \sigma_k^2 - 1 - \ln\sigma_k^2\right) = -\frac{1}{2}\sum_{k=1}^K \left(1 + \ell_k - \mu_k^2 - e^{\ell_k}\right),$$
where $\ell_k = \ln\sigma_k^2$. (For $D_{\mathrm{KL}}(q\|p)$, the Monte Carlo estimator $\ln q(\mathbf{z}\mid\mathbf{x}) - \ln p(\mathbf{z})$ used in Lab `L19` Milestone 2 is unbiased but adds sampling variance compared to this zero-variance closed form.)

### 15.1.5 The Reparameterization Trick, $\beta$-VAE & Key Extensions

Taking gradients of the ELBO with respect to the **decoder** parameters $\boldsymbol{\theta}$ is immediate because $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$ does not depend on $\boldsymbol{\theta}$:
$$\nabla_{\boldsymbol{\theta}}\,\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}\mid\mathbf{z})\big] = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\!\big[\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(\mathbf{x}\mid\mathbf{z})\big].$$
Taking gradients with respect to the **encoder** parameters $\boldsymbol{\phi}$ is harder because $\boldsymbol{\phi}$ parameterizes the expectation distribution itself. While the score-function (REINFORCE) estimator from Chapter 12 works for any distribution, it suffers high variance for continuous deep networks.

**Reparameterization (pathwise) trick (Kingma & Welling, 2014):** Express $\mathbf{z} \sim q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$ as a deterministic, differentiable transformation $\mathbf{z} = \mathbf{g}_{\boldsymbol{\phi}}(\boldsymbol{\epsilon}, \mathbf{x})$ of an auxiliary parameter-free noise variable $\boldsymbol{\epsilon} \sim p(\boldsymbol{\epsilon})$. For a Gaussian encoder:
- Full covariance (`MLMI/4F10/03` C4): $\mathbf{z}^{(s)} = \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}) + \boldsymbol{\Sigma}_{\boldsymbol{\phi}}(\mathbf{x})^{1/2}\boldsymbol{\epsilon}^{(s)}$, $\boldsymbol{\epsilon}^{(s)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_K)$ (in practice via Cholesky factor $\mathbf{L}_{\boldsymbol{\phi}}(\mathbf{x})$).
- Diagonal covariance: $\mathbf{z}^{(s)} = \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}) + \boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x}) \odot \boldsymbol{\epsilon}^{(s)}$, $\boldsymbol{\epsilon}^{(s)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_K)$.

Now the expectation is over the fixed distribution $p(\boldsymbol{\epsilon})$, so differentiation passes directly inside the expectation and standard reverse-mode autodiff backpropagates cleanly through $\mathbf{g}_{\boldsymbol{\phi}}$:
$$\nabla_{\boldsymbol{\phi}, \boldsymbol{\theta}}\,\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}\mid\mathbf{z})\big]
= \mathbb{E}_{p(\boldsymbol{\epsilon})}\!\left[\nabla_{\boldsymbol{\phi}, \boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}\!\big(\mathbf{x} \mid \mathbf{g}_{\boldsymbol{\phi}}(\boldsymbol{\epsilon}, \mathbf{x})\big)\right]
\approx \frac{1}{S}\sum_{s=1}^S \nabla_{\boldsymbol{\phi}, \boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}\!\big(\mathbf{x} \mid \mathbf{g}_{\boldsymbol{\phi}}(\boldsymbol{\epsilon}^{(s)}, \mathbf{x})\big).$$
In mini-batch SGD ($B \ge 64$), $S = 1$ sample per datapoint is typically sufficient due to averaging across the batch.

**$\beta$-VAE & KL weighting (`E-P0-22`):** Weighting the KL term by a positive hyperparameter $\beta_{\mathrm{KL}} > 0$ gives the negative-ELBO loss:
$$\mathcal{J}_{\beta\text{-VAE}}(\mathbf{x}; \boldsymbol{\phi}, \boldsymbol{\theta}) = -\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}\mid\mathbf{z})\big] + \beta_{\mathrm{KL}}\,D_{\mathrm{KL}}\!\big(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \,\|\, p(\mathbf{z})\big).$$
Setting $\beta_{\mathrm{KL}} = 1$ recovers the exact negative ELBO; $\beta_{\mathrm{KL}} > 1$ encourages disentangled latent axes (Higgins et al., 2017) at the risk of **posterior collapse** ($q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \to p(\mathbf{z})$, ignoring $\mathbf{z}$); small $\beta_{\mathrm{KL}} \ll 1$ (e.g., `kld_weight=0.00025` in `dl_for_computer_vision/vae.py`, though note `vae.py:134` mistakenly ignores it!) prioritizes sharp reconstructions at the cost of a non-Gaussian aggregate latent space whose prior samples degrade.

**Notable Extensions (`comp0171` W8 pp. 48–53 & W10 p. 2):**
- *Convolutional VAEs* (CelebA, Lamb et al. 2016; binarized MNIST in Lab `L19`) replace MLPs with strided `Conv2d` encoders and `ConvTranspose2d` decoders.
- *Sequence & discrete-structure VAEs:* **SketchRNN** (Ha & Eck, 2017; bidirectional LSTM encoder, autoregressive LSTM decoder outputting $(\Delta i, \Delta j, \text{pen-up}, \text{pen-down}, \text{stop})$) and **Molecule VAEs** (Gómez-Bombarelli et al., 2018; lifting discrete SMILES string optimization into a continuous latent manifold).
- *Importance-Weighted Autoencoders (**IWAE**; Burda et al., 2015):* Drawing $S$ i.i.d. samples $\mathbf{z}^{(1)}, \dots, \mathbf{z}^{(S)} \stackrel{\text{i.i.d.}}{\sim} q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$ with unnormalized importance weights $w_s = p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}^{(s)}) / q_{\boldsymbol{\phi}}(\mathbf{z}^{(s)}\mid\mathbf{x})$, define
  $$\mathcal{L}_S(\mathbf{x}; \boldsymbol{\phi}, \boldsymbol{\theta}) = \mathbb{E}_{\mathbf{z}^{(1:S)} \sim q_{\boldsymbol{\phi}}}\!\left[\ln\!\left(\frac{1}{S}\sum_{s=1}^S \frac{p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}^{(s)})}{q_{\boldsymbol{\phi}}(\mathbf{z}^{(s)}\mid\mathbf{x})}\right)\right].$$
  At $S = 1$, $\mathcal{L}_1$ is the standard VAE ELBO. For every $S \ge 1$, **$\mathcal{L}_1 \le \mathcal{L}_S \le \mathcal{L}_{S+1} \le \ln p_{\boldsymbol{\theta}}(\mathbf{x})$**, with $\mathcal{L}_S \to \ln p_{\boldsymbol{\theta}}(\mathbf{x})$ as $S \to \infty$ (proved in Exercise `Q3`).

### 15.1.6 Semi-Supervised M2 VAE (`comp0171` W8 pp. 54–70)

Suppose a dataset contains $N_s$ **labeled** pairs $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N_s}$ with discrete class $y \in \{1, \dots, C\}$ and $N_u$ **unlabeled** observations $\{\mathbf{x}_j\}_{j=1}^{N_u}$. Following Kingma et al. (2014) **M2 model**, mirror the causal generation process by drawing class $y$ and continuous "style" latent $\mathbf{z}$ independently, then generating $\mathbf{x}$:
- **Generative model:** $p(\mathbf{z}) = \mathcal{N}(\mathbf{z}\mid\mathbf{0},\mathbf{I}_K)$, $p(y) = \mathrm{Cat}(y \mid \boldsymbol{\pi}_0)$, $p_{\boldsymbol{\theta}}(\mathbf{x}\mid y, \mathbf{z}) = f_{\boldsymbol{\theta}}(\mathbf{x}; y, \mathbf{z})$.
- **Inference factorization:** $q_{\boldsymbol{\phi}}(y, \mathbf{z}\mid\mathbf{x}) = q_{\boldsymbol{\phi}}(y\mid\mathbf{x})\,q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}, y)$, where $q_{\boldsymbol{\phi}}(y\mid\mathbf{x}) = \mathrm{Cat}(y\mid\boldsymbol{\pi}_{\boldsymbol{\phi}}(\mathbf{x}))$ is a **classifier network** and $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}, y) = \mathcal{N}(\mathbf{z}\mid\boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x},y), \mathrm{diag}(\boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x},y)^2))$. Note why $\mathbf{z}$ must depend on **both** $\mathbf{x}$ and $y$: although $y \perp \mathbf{z}$ marginally, observing $\mathbf{x}$ couples them via **explaining away** (a v-structure $y \to \mathbf{x} \leftarrow \mathbf{z}$).

1. **Supervised ELBO** (for observed $(\mathbf{x}, y)$, lower-bounding $\ln p_{\boldsymbol{\theta}}(\mathbf{x}, y)$):
   $$\mathcal{L}(\mathbf{x}, y; \boldsymbol{\phi}, \boldsymbol{\theta}) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}, y)}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}, y, \mathbf{z}) - \ln q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}, y)\big] = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}, y)}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}\mid y, \mathbf{z}) + \ln p(y)\big] - D_{\mathrm{KL}}\!\big(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x},y)\,\|\,p(\mathbf{z})\big).$$
2. **Unsupervised ELBO** (for unlabeled $\mathbf{x}$, marginalizing $y$ explicitly — no discrete reparameterization needed! — lower-bounding $\ln p_{\boldsymbol{\theta}}(\mathbf{x})$):
   $$\begin{aligned}
   \mathcal{U}(\mathbf{x}; \boldsymbol{\phi}, \boldsymbol{\theta})
   &= \mathbb{E}_{q_{\boldsymbol{\phi}}(y\mid\mathbf{x})\,q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x},y)}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}, y, \mathbf{z}) - \ln q_{\boldsymbol{\phi}}(y\mid\mathbf{x}) - \ln q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x},y)\big] \\
   &= \sum_{y=1}^C q_{\boldsymbol{\phi}}(y\mid\mathbf{x})\,\mathcal{L}(\mathbf{x}, y; \boldsymbol{\phi}, \boldsymbol{\theta}) + H\!\big(q_{\boldsymbol{\phi}}(y\mid\mathbf{x})\big),
   \end{aligned}$$
   where $H(q_{\boldsymbol{\phi}}(y\mid\mathbf{x})) = -\sum_{y=1}^C q_{\boldsymbol{\phi}}(y\mid\mathbf{x})\ln q_{\boldsymbol{\phi}}(y\mid\mathbf{x})$ is the classifier entropy in nats.
3. **Why an explicit classifier term is needed:** In the raw sum $\mathcal{J} = \sum_{i=1}^{N_s}\mathcal{L}(\mathbf{x}_i, y_i) + \sum_{j=1}^{N_u}\mathcal{U}(\mathbf{x}_j)$, the classifier $q_{\boldsymbol{\phi}}(y\mid\mathbf{x})$ **does not appear in $\mathcal{L}(\mathbf{x}_i, y_i)$ at all** — it would be trained solely from unlabeled data! Kingma et al. (2014) resolve this by adding a supervised cross-entropy term with weight $\alpha_{\mathrm{cls}} > 0$ (typically $\alpha_{\mathrm{cls}} = 0.1(N_s + N_u)/N_s$):
   $$\tilde{\mathcal{J}}(\boldsymbol{\phi}, \boldsymbol{\theta}) = \sum_{i=1}^{N_s} \mathcal{L}(\mathbf{x}_i, y_i; \boldsymbol{\phi}, \boldsymbol{\theta}) + \sum_{j=1}^{N_u} \mathcal{U}(\mathbf{x}_j; \boldsymbol{\phi}, \boldsymbol{\theta}) + \alpha_{\mathrm{cls}}\sum_{i=1}^{N_s} \ln q_{\boldsymbol{\phi}}(y_i \mid \mathbf{x}_i).$$
   *(Alternatively, Siddharth et al. 2017 [`comp0171` W10 p. 13] extend the model with a deterministic observation variable $\tilde{y}$ with $p(\tilde{y}\mid y) = \delta_{\tilde{y}}(y)$ so the supervised objective retains $q_{\boldsymbol{\phi}}(y\mid\mathbf{x})$ naturally without an ad-hoc $\alpha_{\mathrm{cls}}$ term.)* Note also that conditioning on $y$ lets $\mathbf{z}$ capture class-invariant handwriting style, enabling **style transfer / visual analogies** by fixing $\mathbf{z}$ and varying $y$. On MNIST, `comp0171` W8 p. 70 cites $3.33\%$ test error with only 100 labels (10/class) and $2.18\%$ with 3,000 labels (Kingma et al., 2014), reduced to $1.57\%$ by Siddharth et al. (2017).

---

### Worked Example 15.1 — 2D Latent VAE: Closed-Form KL, Reparameterization Gradients & Logits Stability

Let $K = 2$, $D = 3$, observed binary vector $\mathbf{x} = (1, 0, 1)^\top$, encoder output $\boldsymbol{\mu} = (0.6, -0.4)^\top$, $\boldsymbol{\sigma} = (0.5, 0.8)^\top$ (so $\boldsymbol{\ell} = \ln\boldsymbol{\sigma}^2 = (-1.386294, -0.446287)^\top$), and linear Bernoulli decoder $\mathbf{u}(\mathbf{z}) = \mathbf{W}\mathbf{z} + \mathbf{b}$ with
$$\mathbf{W} = \begin{pmatrix} 1.2 & -0.5 \\ -0.8 & 1.0 \\ 0.4 & 0.9 \end{pmatrix}, \qquad \mathbf{b} = \begin{pmatrix} 0.2 \\ -0.1 \\ 0.3 \end{pmatrix}.$$

1. **Exact KL divergence (nats):**
   - Dimension 1: $\frac{1}{2}(0.6^2 + 0.5^2 - 1 - \ln 0.25) = \frac{1}{2}(0.36 + 0.25 - 1 + 1.386294) = 0.498147\text{ nats}$.
   - Dimension 2: $\frac{1}{2}((-0.4)^2 + 0.8^2 - 1 - \ln 0.64) = \frac{1}{2}(0.16 + 0.64 - 1 + 0.446287) = 0.123144\text{ nats}$.
   - Total: $D_{\mathrm{KL}}(q_{\boldsymbol{\phi}}\|\mathcal{N}(\mathbf{0},\mathbf{I}_2)) = 0.621291\text{ nats}$.
   - Monte Carlo check ($10^5$ draws, seed `42`): $\widehat{D}_{\mathrm{KL}}^{\mathrm{MC}} = 0.618958 \pm 0.002332\text{ nats}$ ($|\Delta| = 0.002332$), $\mathbb{E}_q[\ln p(\mathbf{x}\mid\mathbf{z})] \approx -1.397081 \pm 0.001360\text{ nats}$, giving $\mathcal{L} \approx -2.018371\text{ nats}$.
2. **Single-sample reparameterization pass at $\boldsymbol{\epsilon} = (1.0, -0.5)^\top$:**
   - $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\boldsymbol{\epsilon} = (0.6 + 0.5\cdot 1.0,\; -0.4 + 0.8\cdot(-0.5))^\top = (1.1, -0.8)^\top$.
   - Decoder logits $\mathbf{u} = \mathbf{W}\mathbf{z} + \mathbf{b} = (1.92, -1.78, 0.02)^\top$; probabilities $\sigma(\mathbf{u}) = (0.872138, 0.144303, 0.505000)^\top$.
   - Log-likelihood $\ln p(\mathbf{x}\mid\mathbf{z}) = \sum_{d=1}^3 [x_d u_d - \ln(1+e^{u_d})] = -0.975843\text{ nats}$; single-sample $\hat{\mathcal{L}} = -0.975843 - 0.621291 = -1.597134\text{ nats}$.
3. **Exact pathwise gradients (verified to `< 1e-7` via central finite differences $h = 10^{-6}$):**
   - $\nabla_{\mathbf{u}} \ln p(\mathbf{x}\mid\mathbf{z}) = \mathbf{x} - \sigma(\mathbf{u}) = (0.127862, -0.144303, 0.495000)^\top$.
   - $\nabla_{\mathbf{z}} \ln p(\mathbf{x}\mid\mathbf{z}) = \mathbf{W}^\top(\mathbf{x}-\sigma(\mathbf{u})) = (0.466876, 0.237266)^\top$.
   - $\frac{\partial\hat{\mathcal{L}}}{\partial\mu_k} = \frac{\partial\ln p}{\partial z_k} - \mu_k \implies (-0.133124,\; 0.637266)^\top$.
   - $\frac{\partial\hat{\mathcal{L}}}{\partial\ell_k} = \frac{\partial\ln p}{\partial z_k}\cdot\tfrac{1}{2}\sigma_k\epsilon_k - \tfrac{1}{2}(e^{\ell_k}-1) \implies (0.491719,\; 0.132547)^\top$.
4. **Bernoulli `logits=` stability vs. naive `probs=` and double-sigmoid (`E-P0-29`):**
   - At $u = +50$ with target $x = 0$: in IEEE-754 `float64`, `sigmoid(50.0) == 1.0`, so `1.0 - sigmoid(50.0) == 0.0` and naive `log(1 - sigmoid(50))` produces $-\infty$ / `ValueError`. Using the stable logit identity $xu - \max(u,0) - \ln(1 + e^{-|u|})$ yields **`-50.00000000`** with exact gradient $-1$.
   - Worse, passing `sigmoid(u)` into `Bernoulli(logits=...)` applies $\sigma$ **twice**, clamping probabilities inside $[\sigma(0), \sigma(1)] = [0.500000, 0.731059]$ so the model can never predict a black pixel ($x = 0$) with probability $< 0.5$.
   - Effect of $\beta_{\mathrm{KL}}$ (`kld_weight`) on single-sample loss $-\ln p(\mathbf{x}\mid\mathbf{z}) + \beta_{\mathrm{KL}} D_{\mathrm{KL}}$: `0.975999` ($\beta_{\mathrm{KL}}=0.00025$), `1.597134` ($\beta_{\mathrm{KL}}=1.0$), `3.461006` ($\beta_{\mathrm{KL}}=4.0$).

---

### Worked Example 15.2 — Semi-Supervised M2 VAE (Exact vs. Amortized Gap Decomposition)

Consider a tractable binary-Gaussian M2 model: $p(y) = \frac{1}{2}$ for $y\in\{0,1\}$ ($c_y = 2y-1\in\{-1,+1\}$), $p(z)=\mathcal{N}(0,1)$, and $p_{\boldsymbol{\theta}}(x\mid y, z) = \mathcal{N}(x\mid c_y + z, \sigma_x^2)$ with $\sigma_x^2 = 0.5$ at observation $x = 0.8$.

- **Exact marginals & posteriors:** $p(x\mid y) = \mathcal{N}(x\mid c_y, 1.5)$ gives $\ln p(x\mid y=0) = -2.201671$, $\ln p(x\mid y=1) = -1.135004$, and exact marginal $\ln p(x) = \mathbf{-1.5323869408\text{ nats}}$. Exact posteriors are $p(y=1\mid x) = 0.743962$, $p(y=0\mid x) = 0.256038$, and $p(z\mid x,y) = \mathcal{N}(m_y, v_{\mathrm{post}})$ with $v_{\mathrm{post}} = \frac{\sigma_x^2}{1+\sigma_x^2} = \frac{1}{3}$, $m_0 = \frac{2}{3}(0.8+1) = 1.2$, and $m_1 = \frac{2}{3}(0.8-1) = -0.133333$.
- **Case A (exact posteriors):** $\mathcal{L}(x,0) = -2.894818$, $\mathcal{L}(x,1) = -1.828152$, $H(p(y\mid x)) = 0.568871\text{ nats}$, so
  $$\mathcal{U}(x) = 0.256038(-2.894818) + 0.743962(-1.828152) + 0.568871 = \mathbf{-1.5323869408\text{ nats}}$$
  (gap $= 2.22 \times 10^{-16}$, machine zero).
- **Case B (imperfect encoder):** Set $q(y=1\mid x)=0.70$, $q(z\mid x,0)=\mathcal{N}(1.0, 0.5)$, $q(z\mid x,1)=\mathcal{N}(0.0, 0.5)$. Then $\mathcal{L}(x,0)=-3.002086$, $\mathcal{L}(x,1)=-1.902086$, $H(q(y\mid x))=0.610864$, and $\mathcal{U}(x) = -1.621221\text{ nats}$. The exact variational gap matches the hierarchical KL sum identically:
  $$\ln p(x) - \mathcal{U}(x) = 0.088834 = \underbrace{D_{\mathrm{KL}}(q(y\mid x)\|p(y\mid x))}_{0.004900} + 0.30\underbrace{D_{\mathrm{KL}}(q_0\|p_0)}_{0.107267} + 0.70\underbrace{D_{\mathrm{KL}}(q_1\|p_1)}_{0.073934}.$$

---

## `15.2` Energy-Based Models (EBMs), Contrastive Divergence (CD-$k$) & Langevin Generative Sampling

### 15.2.1 Boltzmann Parameterization & Intractable Partition Function

An **Energy-Based Model (EBM)** defines an unnormalized log-probability via a scalar energy function $E_{\boldsymbol{\theta}} : \mathbb{R}^D \to \mathbb{R}$ (typically a neural network) at inverse temperature $\beta_{\mathrm{temp}} > 0$ (absorbed into $E_{\boldsymbol{\theta}}$ by setting $\beta_{\mathrm{temp}} = 1$ in training):
$$p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{1}{Z_{\boldsymbol{\theta}}}\exp\!\big(-\beta_{\mathrm{temp}} E_{\boldsymbol{\theta}}(\mathbf{x})\big), \qquad Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^D} \exp\!\big(-\beta_{\mathrm{temp}} E_{\boldsymbol{\theta}}(\mathbf{x})\big)\,d\mathbf{x}.$$
Low energy corresponds to high probability. Unlike VAEs or normalizing flows, $E_{\boldsymbol{\theta}}$ requires **no architectural invertibility or latent bottleneck**, but computing the partition function $Z_{\boldsymbol{\theta}}$ is generally intractable in high dimension $D$.

### 15.2.2 Exact MLE Gradient & Resolution of `E-P0-14`

For $\mathcal{L}(\boldsymbol{\theta}) = \mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}}}[\ln p_{\boldsymbol{\theta}}(\mathbf{x})] = -\mathbb{E}_{p_{\mathrm{data}}}[E_{\boldsymbol{\theta}}(\mathbf{x})] - \ln Z_{\boldsymbol{\theta}}$ (setting $\beta_{\mathrm{temp}} = 1$), differentiate $\ln Z_{\boldsymbol{\theta}}$ using the log-derivative identity:
$$\nabla_{\boldsymbol{\theta}} \ln Z_{\boldsymbol{\theta}} = \frac{1}{Z_{\boldsymbol{\theta}}} \int \exp\!\big(-E_{\boldsymbol{\theta}}(\mathbf{x})\big)\,\big(-\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x})\big)\,d\mathbf{x} = -\mathbb{E}_{\mathbf{x}\sim p_{\boldsymbol{\theta}}}\!\big[\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x})\big].$$
Substituting into $\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}) = -\mathbb{E}_{p_{\mathrm{data}}}[\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x})] - \nabla_{\boldsymbol{\theta}}\ln Z_{\boldsymbol{\theta}}$ yields the **canonical EBM maximum-likelihood gradient**:
$$\nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta})
= \underbrace{-\mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}}}\!\big[\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x})\big]}_{\text{positive phase (push data energy down)}}
\;+\; \underbrace{\mathbb{E}_{\mathbf{x}\sim p_{\boldsymbol{\theta}}}\!\big[\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x})\big]}_{\text{negative phase (push model-sample energy up)}}.$$
Equivalently, gradient **ascent** $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \eta\,\nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta})$ decreases $E_{\boldsymbol{\theta}}$ on real data and increases $E_{\boldsymbol{\theta}}$ on hallucinatory model samples.

> **Source Erratum Resolved (`E-P0-14`, `Part-IIB-Notes/4M24.tex` L550 & L560):**
> `4M24.tex` L550 prints $-\mathbb{E}_{p_{\mathrm{data}}}[-\nabla_\theta E_\theta] + \mathbb{E}_{p_\theta}[-\nabla_\theta E_\theta]$, which double-negates the data term and flips the sign of the **entire** gradient (driving gradient *ascent* to *minimize* log-likelihood!). L560 repeats the exact same sign inversion inside $\hat{\mathcal{L}}$. Worked Example 15.3 verifies this sign bug numerically.

### 15.2.3 Contrastive Divergence (`CD-k`; Hinton, 2002)

Because drawing exact i.i.d. samples from $p_{\boldsymbol{\theta}}$ at every gradient step is prohibitively expensive, **Contrastive Divergence ($\text{CD-}k$)** approximates the negative-phase expectation using short $k$-step MCMC chains **initialized at the training data**:
1. For each data point $\mathbf{x}_i \in \mathcal{B}$, initialize an MCMC chain targeting $p_{\boldsymbol{\theta}}$ at $\mathbf{x}_i^{(0)} = \mathbf{x}_i$.
2. Run $k$ steps of an MCMC transition kernel (e.g., Gibbs for RBMs or Langevin/ULA for continuous data) to obtain $\mathbf{x}_i^{(k)}$.
3. Compute the corrected **gradient-ascent** estimate (`E-P0-14` fix):
   $$\widehat{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{\mathrm{CD}\text{-}k} = \frac{1}{B}\sum_{i=1}^B \left(\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x}_i^{(k)}) - \nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x}_i^{(0)})\right).$$
4. Update $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \eta\,\widehat{\nabla_{\boldsymbol{\theta}}\mathcal{L}}_{\mathrm{CD}\text{-}k}$.

Intuitively, CD-$k$ approximates the gradient of the KL-difference $D_{\mathrm{KL}}(p_0 \| p_{\boldsymbol{\theta}}) - D_{\mathrm{KL}}(p_k \| p_{\boldsymbol{\theta}})$ (ignoring the weak dependence of $p_k$ on $\boldsymbol{\theta}$). It is **biased** for finite $k$ because $p_k \neq p_{\boldsymbol{\theta}}$, and can underestimate the energy of distant spurious modes never visited in $k$ steps. **Persistent CD (PCD)** mitigates this by retaining a replay buffer of Markov chains across gradient steps rather than restarting at data each time.

### 15.2.4 Langevin Generative Sampling & Parallel Tempering (`E-P0-14`)

Given an energy $E_{\boldsymbol{\theta}}(\mathbf{x})$, its spatial gradient defines the **score** $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\ln p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}(\mathbf{x})$, which is independent of $Z_{\boldsymbol{\theta}}$. As developed in Chapter 13 (§13.4), the **overdamped Langevin SDE**
$$d\mathbf{X}_t = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}(\mathbf{X}_t)\,dt + \sqrt{2}\,d\mathbf{B}_t = \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{X}_t)\,dt + \sqrt{2}\,d\mathbf{B}_t$$
has density $\rho_t$ obeying the **Fokker–Planck PDE**:
$$\frac{\partial \rho_t}{\partial t} = -\nabla \cdot \!\big(\rho_t \nabla_{\mathbf{x}}\ln p_{\boldsymbol{\theta}}\big) + \Delta \rho_t = \nabla \cdot \!\big(\rho_t \nabla_{\mathbf{x}} E_{\boldsymbol{\theta}} + \nabla\rho_t\big).$$
*(Resolves `E-P0-14`, `4M24.tex` L487: the source writes $+\nabla\cdot(\rho_t\nabla\ln\pi) + \Delta\rho_t$, which fails stationarity! With the correct minus sign, setting $\rho_t = p_{\boldsymbol{\theta}}$ yields $-\nabla\cdot(p_{\boldsymbol{\theta}}\frac{\nabla p_{\boldsymbol{\theta}}}{p_{\boldsymbol{\theta}}}) + \Delta p_{\boldsymbol{\theta}} = -\Delta p_{\boldsymbol{\theta}} + \Delta p_{\boldsymbol{\theta}} = 0$.)*

Euler–Maruyama discretization with step size **$\epsilon > 0$** (replacing `4M24`'s $\gamma$) produces **ULA generative sampling**:
$$\mathbf{X}_{k+1} = \mathbf{X}_k + \epsilon\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{X}_k) + \sqrt{2\epsilon}\,\mathbf{W}_{k+1}, \qquad \mathbf{W}_{k+1} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mathbf{0}, \mathbf{I}_D).$$
When $p_{\boldsymbol{\theta}}$ is strongly multimodal with high energy barriers, single-chain Langevin sampling mixes exponentially slowly. **Parallel Tempering (Replica Exchange; `4M24.tex` L595–599)** runs parallel chains on tempered targets $\pi_{\beta_r}(\mathbf{x}) \propto \exp(-\beta_r E_{\boldsymbol{\theta}}(\mathbf{x}))$ with $0 < \beta_1 < \dots < \beta_R = 1$, proposing swaps $(\mathbf{x}^{(i)}, \mathbf{x}^{(j)}) \mapsto (\mathbf{x}^{(j)}, \mathbf{x}^{(i)})$ accepted with probability
$$\alpha = \min\!\left(1,\, \frac{\pi_{\beta_i}(\mathbf{x}^{(j)})\,\pi_{\beta_j}(\mathbf{x}^{(i)})}{\pi_{\beta_i}(\mathbf{x}^{(i)})\,\pi_{\beta_j}(\mathbf{x}^{(j)})}\right) = \min\!\Big(1,\, \exp\!\big((\beta_i - \beta_j)(E_{\boldsymbol{\theta}}(\mathbf{x}^{(i)}) - E_{\boldsymbol{\theta}}(\mathbf{x}^{(j)}))\big)\Big).$$

---

### Worked Example 15.3 — 1D Gaussian EBM: Exact MLE Gradient, CD-$k$ Bias & `E-P0-14` Sign Check

Let $E_\theta(x) = \frac{1}{2}\theta x^2$ ($\theta > 0$), so $p_\theta(x) = \mathcal{N}(x \mid 0, \theta^{-1})$ with $Z_\theta = \sqrt{2\pi/\theta}$ and score $s_\theta(x) = -\theta x$. Suppose the data has empirical second moment $\mathbb{E}_{p_{\mathrm{data}}}[x^2] = 2.0$, so the exact MLE is $\hat{\theta}_{\mathrm{MLE}} = 1/2.0 = 0.5$.

1. **Exact gradient at $\theta_0 = 1.0$ (too tight — needs to decrease toward $0.5$):**
   - Since $\partial_\theta E_\theta(x) = \frac{1}{2}x^2$:
     $$\nabla_\theta \mathcal{L}(\theta_0) = -\frac{1}{2}\mathbb{E}_{p_{\mathrm{data}}}[x^2] + \frac{1}{2}\mathbb{E}_{p_{\theta_0}}[x^2] = -\frac{1}{2}(2.0) + \frac{1}{2}(1.0) = \mathbf{-0.5 < 0}.$$
     Gradient ascent $\theta \leftarrow \theta_0 + \eta(-0.5)$ correctly **decreases** $\theta$ toward $\hat{\theta}_{\mathrm{MLE}} = 0.5$.
   - The double-negated expression in `4M24.tex` L550 yields $+\frac{1}{2}(2.0) - \frac{1}{2}(1.0) = +0.5 > 0$, pushing $\theta$ **upward away from $0.5$** until variance collapses!
2. **Exact CD-$k$ expectation under ULA ($\epsilon = 0.2$, $\theta_0 = 1.0$):**
   The ULA step is linear: $x^{(t+1)} = (1 - \epsilon\theta_0)x^{(t)} + \sqrt{2\epsilon}\,w^{(t)} = 0.8\,x^{(t)} + \sqrt{0.4}\,w^{(t)}$. Its second moment obeys the exact recursion $v_{t+1} = 0.64\,v_t + 0.4$ starting from $v_0 = 2.0$, with ULA stationary variance $v_\infty = \frac{0.4}{1 - 0.64} = 1.111111$ (showing the $\mathcal{O}(\epsilon)$ discretization bias above the true variance $1.000000$, consistent with Theorem 13.9: $(1 - \epsilon/2)^{-1} = 1/0.9 = 1.111111$).

| Chain Steps $k$ | $\mathbb{E}[(x^{(k)})^2]$ | $\mathbb{E}[\widehat{\nabla_\theta\mathcal{L}}_{\mathrm{CD}\text{-}k}]$ | Bias vs. Exact ($-0.500000$) |
|---:|---:|---:|---:|
| $k = 1$ | `1.680000` | `-0.160000` | `+0.340000` |
| $k = 2$ | `1.475200` | `-0.262400` | `+0.237600` |
| $k = 5$ | `1.206555` | `-0.396723` | `+0.103277` |
| $k = 10$ | `1.121359` | `-0.439320` | `+0.060680` |
| $k = 20$ | `1.111229` | `-0.444385` | `+0.055615` |

*(Monte Carlo cross-check over $50{,}000$ trajectories, seed `7`: `k=1` gives `1.6774`, `k=5` gives `1.2100`.)*

---

## `15.3` Score-Based Models: Fisher Divergence, Hyvärinen Score Matching & Sliced Score Matching

### 15.3.1 The Score Function & Fisher Divergence

A **score-based model** directly parameterizes the **Stein score** $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \approx \nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})$ (either explicitly as a vector-valued neural network $\mathbf{s}_{\boldsymbol{\theta}} : \mathbb{R}^D \to \mathbb{R}^D$, or implicitly as $-\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}(\mathbf{x})$). Because $\nabla_{\mathbf{x}} \ln Z_{\boldsymbol{\theta}} = \mathbf{0}$, the intractable partition function vanishes completely. We fit $\mathbf{s}_{\boldsymbol{\theta}}$ by minimizing the **Fisher divergence**:
$$J(\boldsymbol{\theta}) = \frac{1}{2}\,\mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}}}\!\left[\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})\big\|_2^2\right].$$
The target score $\nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})$ is unknown, yet Hyvärinen (2005) showed it can be eliminated **exactly** via integration by parts.

### 15.3.2 Theorem 15.3.1 — Hyvärinen Implicit Score Matching

*Assume $p_{\mathrm{data}}$ is $C^1$ and strictly positive on $\mathbb{R}^D$, $\mathbf{s}_{\boldsymbol{\theta}}$ is $C^1$, all expectations below are finite, and $p_{\mathrm{data}}(\mathbf{x})\,s_{\boldsymbol{\theta}, i}(\mathbf{x}) \to 0$ as $\|\mathbf{x}\|_2 \to \infty$ (with vanishing boundary flux for Lemma 15.0.2). Then:*
$$J(\boldsymbol{\theta}) = J_{\mathrm{SM}}(\boldsymbol{\theta}) + C_{\mathrm{data}}, \qquad J_{\mathrm{SM}}(\boldsymbol{\theta}) = \mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}}}\!\left[\mathrm{tr}\!\big(\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\big) + \frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|_2^2\right],$$
*where $[\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})]_{ij} = \frac{\partial s_{\boldsymbol{\theta}, i}(\mathbf{x})}{\partial x_j}$ is the score Jacobian and $C_{\mathrm{data}} = \frac{1}{2}\mathbb{E}_{p_{\mathrm{data}}}[\|\nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})\|_2^2]$ is independent of $\boldsymbol{\theta}$.*

*Proof.* Expand the squared norm inside $J(\boldsymbol{\theta})$:
$$J(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{p_{\mathrm{data}}}\!\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|_2^2\big] - \mathbb{E}_{p_{\mathrm{data}}}\!\big[\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})^\top \nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})\big] + C_{\mathrm{data}}.$$
Rewrite the cross term using $p_{\mathrm{data}}(\mathbf{x})\nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x}) = \nabla_{\mathbf{x}} p_{\mathrm{data}}(\mathbf{x})$ and apply Lemma 15.0.2 coordinate-by-coordinate:
$$\begin{aligned}
-\mathbb{E}_{p_{\mathrm{data}}}\!\big[\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})^\top \nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})\big]
&= -\sum_{i=1}^D \int_{\mathbb{R}^D} s_{\boldsymbol{\theta}, i}(\mathbf{x})\,\frac{\partial p_{\mathrm{data}}(\mathbf{x})}{\partial x_i}\,d\mathbf{x} \\
&= +\sum_{i=1}^D \int_{\mathbb{R}^D} p_{\mathrm{data}}(\mathbf{x})\,\frac{\partial s_{\boldsymbol{\theta}, i}(\mathbf{x})}{\partial x_i}\,d\mathbf{x}
= \mathbb{E}_{p_{\mathrm{data}}}\!\Big[\mathrm{tr}\!\big(\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\big)\Big].
\end{aligned}$$
Substituting back gives $J(\boldsymbol{\theta}) = J_{\mathrm{SM}}(\boldsymbol{\theta}) + C_{\mathrm{data}}$. $\square$

**Computational bottleneck:** Computing $\mathrm{tr}(\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})) = \sum_{i=1}^D \frac{\partial s_{\boldsymbol{\theta}, i}}{\partial x_i}$ with reverse-mode autodiff requires **$D$ separate backward passes** per datapoint (one per coordinate $i$), which is intractable for high-dimensional images (e.g., $D = 3 \times 256 \times 256 = 196{,}608$).

### 15.3.3 Theorem 15.3.2 — Sliced Score Matching (SSM; Song et al., 2019; `4M24.tex` L576–584)

To eliminate the $\mathcal{O}(D)$ backward passes, project both scores onto a random direction $\mathbf{v} \sim p_v$ with $\mathbb{E}[\mathbf{v}] = \mathbf{0}$ and $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}_D$ (e.g., standard Gaussian $\mathcal{N}(\mathbf{0}, \mathbf{I}_D)$ or Rademacher $\mathrm{Unif}(\{-1, +1\}^D)$):
$$J_{\mathrm{sliced}}(\boldsymbol{\theta}) = \frac{1}{2}\,\mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}},\,\mathbf{v}\sim p_v}\!\left[\Big(\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \mathbf{v}^\top\nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x})\Big)^2\right].$$

*Theorem (Raw & Variance-Reduced SSM).* Under the boundary conditions of Theorem 15.3.1:
1. **Raw SSM:**
   $$J_{\mathrm{SSM}}(\boldsymbol{\theta}) = \mathbb{E}_{p_{\mathrm{data}},\,p_v}\!\left[\mathbf{v}^\top \nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\,\mathbf{v} + \frac{1}{2}\big(\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\big)^2\right] = J_{\mathrm{sliced}}(\boldsymbol{\theta}) - C_{\mathrm{data}}.$$
2. **Variance-Reduced SSM (integrating out $\mathbf{v}$ in the quadratic term; `4M24.tex` L578):**
   $$J_{\mathrm{SSM\text{-}VR}}(\boldsymbol{\theta}) = \mathbb{E}_{p_{\mathrm{data}},\,p_v}\!\left[\mathbf{v}^\top \nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\,\mathbf{v} + \frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|_2^2\right] = J_{\mathrm{SM}}(\boldsymbol{\theta}) = J(\boldsymbol{\theta}) - C_{\mathrm{data}}.$$

*Proof.* For any fixed $\mathbf{v}$, apply Lemma 15.0.2 to the scalar field $f(\mathbf{x}) = \mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})$ and vector field $\mathbf{h}(\mathbf{x}) = p_{\mathrm{data}}(\mathbf{x})\mathbf{v}$:
$$-\int (\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}})(\mathbf{v}^\top\nabla_{\mathbf{x}} p_{\mathrm{data}})\,d\mathbf{x} = \int p_{\mathrm{data}}(\mathbf{x})\,\mathbf{v}^\top \nabla_{\mathbf{x}}\!\big(\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\big)\,d\mathbf{x} = \mathbb{E}_{p_{\mathrm{data}}}\!\big[\mathbf{v}^\top\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\,\mathbf{v}\big].$$
Taking $\mathbb{E}_{\mathbf{v}}$ and applying Lemma 15.0.1 gives $\mathbb{E}_{\mathbf{v}}[(\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}})^2] = \|\mathbf{s}_{\boldsymbol{\theta}}\|_2^2$ and $\mathbb{E}_{\mathbf{v}}[\mathbf{v}^\top\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}\mathbf{v}] = \mathrm{tr}(\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}})$, proving both (1) and (2). $\square$

**Why SSM is $\mathcal{O}(1)$ in reverse-mode autodiff:** For each sample $(\mathbf{x}_i, \mathbf{v}_i)$, form the scalar $a_i = \mathbf{v}_i^\top \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_i)$, take **one** reverse-mode gradient $\mathbf{g}_i = \nabla_{\mathbf{x}_i} a_i = (\nabla_{\mathbf{x}_i}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_i))^\top \mathbf{v}_i$, and dot with $\mathbf{v}_i$: $\mathbf{v}_i^\top \mathbf{g}_i = \mathbf{v}_i^\top \nabla_{\mathbf{x}_i}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_i)\mathbf{v}_i$. That needs only **two** reverse-mode passes total (independent of $D$), regardless of how large $D$ is! With one $\mathbf{v}_i$ per datapoint:
$$\hat{J}_{\mathrm{SSM\text{-}VR}}(\boldsymbol{\theta}) = \frac{1}{B}\sum_{i=1}^B \left[\mathbf{v}_i^\top \nabla_{\mathbf{x}_i}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_i)\,\mathbf{v}_i + \frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_i)\|_2^2\right].$$

**Practical Extensions (Manifold Hypothesis & Denoising):**
1. *Denoising Score Matching (Vincent, 2011):* Perturb data with Gaussian noise $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0}, \mathbf{I}_D)$). Matching $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ to the known conditional score $\nabla_{\tilde{\mathbf{x}}}\ln q_\sigma(\tilde{\mathbf{x}}\mid\mathbf{x}) = -(\tilde{\mathbf{x}}-\mathbf{x})/\sigma^2 = -\boldsymbol{\epsilon}/\sigma$ requires **no Jacobian trace at all** and provides a well-defined score even when data lies on a low-dimensional manifold.
2. *Annealed Langevin sampling:* Unperturbed score matching estimates $\nabla_{\mathbf{x}}\ln p_{\mathrm{data}}$ poorly in low-density regions between modes (few training samples), causing Langevin chains to stall or mix with wrong mode weights; Noise Conditional Score Networks (NCSN; Song & Ermon, 2019) condition $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, \sigma_k)$ across decreasing noise scales $\sigma_1 > \dots > \sigma_L$ and run Langevin sampling from coarse to fine noise.

---

### Worked Example 15.4 — 2D Correlated Gaussian: Exact Hyvärinen SM & SSM Variance

Let $p_{\mathrm{data}}(\mathbf{x}) = \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ with $\boldsymbol{\Sigma} = \begin{pmatrix} 1.0 & 0.6 \\ 0.6 & 1.0 \end{pmatrix}$ ($\det\boldsymbol{\Sigma} = 0.64$), so $\boldsymbol{\Sigma}^{-1} = \begin{pmatrix} 1.5625 & -0.9375 \\ -0.9375 & 1.5625 \end{pmatrix}$ and true score $\nabla_{\mathbf{x}}\ln p_{\mathrm{data}}(\mathbf{x}) = -\boldsymbol{\Sigma}^{-1}\mathbf{x}$. Model the score as $\mathbf{s}_{\boldsymbol{\Lambda}}(\mathbf{x}) = -\boldsymbol{\Lambda}\mathbf{x}$ with symmetric $\boldsymbol{\Lambda}$. Then $\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\Lambda}}(\mathbf{x}) = -\boldsymbol{\Lambda}$, so:
$$J_{\mathrm{SM}}(\boldsymbol{\Lambda}) = -\mathrm{tr}(\boldsymbol{\Lambda}) + \frac{1}{2}\,\mathrm{tr}(\boldsymbol{\Lambda}^2\boldsymbol{\Sigma}), \qquad C_{\mathrm{data}} = \frac{1}{2}\,\mathrm{tr}(\boldsymbol{\Sigma}^{-1}) = 1.562500.$$
Setting $\nabla_{\boldsymbol{\Lambda}} J_{\mathrm{SM}}(\boldsymbol{\Lambda}) = -\mathbf{I} + \frac{1}{2}(\boldsymbol{\Lambda}\boldsymbol{\Sigma} + \boldsymbol{\Sigma}\boldsymbol{\Lambda}) = \mathbf{0}$ recovers $\boldsymbol{\Lambda}^* = \boldsymbol{\Sigma}^{-1}$ **without ever computing $\det\boldsymbol{\Lambda}$**.

| Model Precision $\boldsymbol{\Lambda}$ | Exact $J(\boldsymbol{\Lambda})$ | Exact $J_{\mathrm{SM}}(\boldsymbol{\Lambda})$ | $J_{\mathrm{SM}} + C_{\mathrm{data}}$ |
|---|---:|---:|---:|
| $\boldsymbol{\Lambda}_0 = \mathbf{I}_2$ | `0.562500` | `-1.000000` | `0.562500` |
| $\boldsymbol{\Lambda}_{\mathrm{test}} = \begin{pmatrix}1.2 & -0.4 \\ -0.4 & 1.2\end{pmatrix}$ | `0.186500` | `-1.376000` | `0.186500` |
| $\boldsymbol{\Lambda}^* = \boldsymbol{\Sigma}^{-1}$ | `0.000000` | `-1.562500` | `0.000000` |

**SSM estimator variance at $\boldsymbol{\Lambda}_{\mathrm{test}}$ ($50{,}000$ draws, seed `123`):**
- *Trace term alone* $\mathbf{v}^\top(-\boldsymbol{\Lambda}_{\mathrm{test}})\mathbf{v}$: Gaussian variance = `6.33754` (exact theory $2\|\boldsymbol{\Lambda}_{\mathrm{test}}\|_F^2 = 2(1.44+0.16+0.16+1.44) = \mathbf{6.40000}$); Rademacher variance = `0.64001` (exact theory $2\sum_{i\neq j}\Lambda_{ij}^2 = 2(0.16+0.16) = \mathbf{0.64000}$ — a **$10\times$ reduction** because diagonal entries vanish!).
- *Full objective variance* (vs. exact $J_{\mathrm{SM}} = -1.376000$):
  - Raw Gaussian SSM: mean `-1.38399`, total var `6.49983` (conditional at $\mathbf{x}=(1, 0.5)$: var `4.8730`).
  - VR Gaussian SSM (`4M24.tex` L578): mean `-1.38192`, total var `7.41486` (conditional at $\mathbf{x}=(1, 0.5)$: var `6.5593`).
  - **VR Rademacher SSM:** mean `-1.38170`, total var **`1.66178`** (conditional at $\mathbf{x}=(1, 0.5)$: var **`0.6400`**!).
  *(Subtlety revealed by numerical verification: with Gaussian $\mathbf{v}$, the raw quadratic term $+\frac{1}{2}(\mathbf{v}^\top\mathbf{s})^2$ and trace term $\mathbf{v}^\top(-\boldsymbol{\Lambda})\mathbf{v}$ partially cancel via negative correlation in $\|\mathbf{v}\|_2^2$, so VR-Gaussian alone can have slightly higher variance than raw-Gaussian; switching to **Rademacher** $\mathbf{v}\in\{-1,+1\}^D$ removes all diagonal trace variance and slashes total variance nearly $4\times$.)*

---

## `15.4` Likelihood-Free & Exact-Density Alternatives: Wake–Sleep / RWS, GANs & Normalizing Flows

### 15.4.1 Wake–Sleep, Reweighted Wake–Sleep & Amortized Inference (`comp0171` W10 pp. 3–17, 21–29)

VAEs fit $\boldsymbol{\phi}$ by minimizing the **reverse** (exclusive / mode-seeking) KL divergence $D_{\mathrm{KL}}(q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) \| p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x}))$. Minimizing the **forward** (inclusive / mass-covering) KL divergence instead gives:
$$\min_{\boldsymbol{\phi}}\,D_{\mathrm{KL}}\!\big(p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x}) \,\|\, q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})\big) = \max_{\boldsymbol{\phi}}\,\mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})}\!\big[\ln q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})\big].$$
Because the expectation is under $p_{\boldsymbol{\theta}}$, **no reparameterization trick is needed** — discrete latents $\mathbf{z}$ pose no differentiability obstacle!

1. **Wake–Sleep (Dayan et al., 1995):** Alternates two phases:
   - **Wake phase (update $\boldsymbol{\theta}$ on real data $\mathbf{x}\sim p_{\mathrm{data}}$):** Draw $\mathbf{z}\sim q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$ and maximize $\mathbb{E}_{q_{\boldsymbol{\phi}}}[\ln p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})]$ (equivalently maximizing the ELBO w.r.t. $\boldsymbol{\theta}$). *(Precision note fixing `comp0171` W10 p. 5: the slide writes $\min_{\boldsymbol{\theta}} D_{\mathrm{KL}}(q_{\boldsymbol{\phi}}\|p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})) = \max_{\boldsymbol{\theta}}\mathbb{E}_{q_{\boldsymbol{\phi}}}[\ln p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})]$, which is true for the conditional posterior KL, whereas updating $\boldsymbol{\theta}$ on $\ln p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})$ maximizes the ELBO $\mathcal{L}(\mathbf{x};\boldsymbol{\phi},\boldsymbol{\theta}) = \ln p_{\boldsymbol{\theta}}(\mathbf{x}) - D_{\mathrm{KL}}(q_{\boldsymbol{\phi}}\|p_{\boldsymbol{\theta}})$ — both increase log-joint fit, not strictly posterior KL alone!)*
   - **Sleep phase (update $\boldsymbol{\phi}$ on "dreamed" data $(\mathbf{x}, \mathbf{z})\sim p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})$):** Minimize $\mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{x})}[D_{\mathrm{KL}}(p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})\|q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}))] = \mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{x},\mathbf{z})}[-\ln q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})] + \text{const.}$ *(Note typo on `comp0171` W10 p. 6: missing closing bracket `]` inside $\mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{x})}[D_{\mathrm{KL}}(\cdot)]$.)*
   - *Limitation:* Early in training, dreamed samples from $p_{\boldsymbol{\theta}}$ lie far from real data, starving $q_{\boldsymbol{\phi}}$ of relevant updates.
2. **Reweighted Wake–Sleep (RWS; Bornschein & Bengio, 2015):** Replaces dreamed data in the $\boldsymbol{\phi}$-update with real data $\tilde{p}(\mathbf{x}) = p_{\mathrm{data}}(\mathbf{x})$, estimating $\mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x})}[-\nabla_{\boldsymbol{\phi}}\ln q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})]$ via **self-normalized importance sampling (SNIS)** using $S$ draws $\mathbf{z}^{(1)}, \dots, \mathbf{z}^{(S)} \sim q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$:
   $$\tilde{w}_s = \frac{p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}^{(s)})}{q_{\boldsymbol{\phi}}(\mathbf{z}^{(s)}\mid\mathbf{x})}, \qquad w_s = \frac{\tilde{w}_s}{\sum_{j=1}^S \tilde{w}_j}, \qquad \nabla_{\boldsymbol{\phi}}\widehat{\mathcal{J}}_{\mathrm{wake}}(\boldsymbol{\phi}) \approx -\sum_{s=1}^S w_s\,\nabla_{\boldsymbol{\phi}}\ln q_{\boldsymbol{\phi}}(\mathbf{z}^{(s)}\mid\mathbf{x})$$
   (with `stop_gradient` on $w_s$). RWS also updates $\boldsymbol{\theta}$ with the same importance weights (an IWAE-like gradient). Because SNIS is biased for finite $S$, multiple samples $S > 1$ are needed, and there is no single unified objective guaranteeing fixed-point convergence — yet RWS handles discrete latents seamlessly.
3. **Amortized Importance Sampling / Inference Compilation (Paige & Wood, 2016; `comp0171` W10 pp. 21–29):** For a fixed generative simulator $p(\mathbf{x}, \mathbf{z})$ (no learned decoder $\boldsymbol{\theta}$), train an inverse neural proposal $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$ completely **offline** by minimizing $\mathbb{E}_{p(\mathbf{x})}[D_{\mathrm{KL}}(p(\mathbf{z}\mid\mathbf{x})\|q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}))] = \mathbb{E}_{p(\mathbf{x},\mathbf{z})}[-\ln q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})] + \text{const.}$ using infinite ancestral samples $(\mathbf{x}, \mathbf{z})\sim p(\mathbf{x}, \mathbf{z})$. At test time, $q_{\boldsymbol{\phi}}$ acts as a high-quality IS/SMC proposal. Deep probabilistic programming frameworks such as **Pyro** (`model` + `guide` programs in PyTorch) automate ELBO/RWS inference over compositional structured models (e.g., Multi-MNIST counting & localization, Siddharth et al. 2017).

### 15.4.2 Generative Adversarial Networks (GANs; Goodfellow et al., 2014)

A **GAN** defines an **implicit (likelihood-free)** generative model: sample $\mathbf{z} \sim p(\mathbf{z})$ and push it deterministically through a generator network $\mathbf{x} = G_{\boldsymbol{\theta}}(\mathbf{z})$ (no additive output noise, so the pushforward density $p_G$ is generally singular and intractable to evaluate or train via ELBO). Instead, train a binary classifier (**discriminator**) $D_{\boldsymbol{\psi}} : \mathbb{R}^D \to (0, 1)$ outputting the probability that $\mathbf{x}$ is real, in a two-player minimax game:
$$\min_{\boldsymbol{\theta}}\,\max_{\boldsymbol{\psi}}\; V(D_{\boldsymbol{\psi}}, G_{\boldsymbol{\theta}}) = \mathbb{E}_{\mathbf{x}\sim p_{\mathrm{data}}}\!\big[\ln D_{\boldsymbol{\psi}}(\mathbf{x})\big] + \mathbb{E}_{\mathbf{z}\sim p(\mathbf{z})}\!\big[\ln\big(1 - D_{\boldsymbol{\psi}}(G_{\boldsymbol{\theta}}(\mathbf{z}))\big)\big].$$

**Theorem 15.4.1 (Optimal Discriminator & Jensen–Shannon Divergence).** *For any fixed generator $G$ with induced density $p_G$:*
1. *The unconstrained optimal discriminator maximizing $V(D, G)$ is*
   $$D^*_G(\mathbf{x}) = \frac{p_{\mathrm{data}}(\mathbf{x})}{p_{\mathrm{data}}(\mathbf{x}) + p_G(\mathbf{x})}$$
   *everywhere $p_{\mathrm{data}}(\mathbf{x}) + p_G(\mathbf{x}) > 0$.*
2. *Substituting $D^*_G$ gives*
   $$V(D^*_G, G) = -\ln 4 + 2\,D_{\mathrm{JS}}(p_{\mathrm{data}} \| p_G),$$
   *where the **Jensen–Shannon divergence** (nats) is $D_{\mathrm{JS}}(p\|q) = \frac{1}{2}D_{\mathrm{KL}}(p\|m) + \frac{1}{2}D_{\mathrm{KL}}(q\|m)$ with $m = \frac{1}{2}(p + q)$. Since $D_{\mathrm{JS}} \ge 0$ with equality iff $p = q$, the global minimum is $V^* = -\ln 4$ achieved uniquely at $p_G = p_{\mathrm{data}}$ (where $D^*(\mathbf{x}) = \frac{1}{2}$).*

*Proof.* (1) Write $V(D, G) = \int \big[p_{\mathrm{data}}(\mathbf{x})\ln D(\mathbf{x}) + p_G(\mathbf{x})\ln(1-D(\mathbf{x}))\big]\,d\mathbf{x}$. For fixed $a, b \ge 0$ ($a+b > 0$), $h(d) = a\ln d + b\ln(1-d)$ is strictly concave on $(0,1)$ with derivative $h'(d) = \frac{a}{d} - \frac{b}{1-d} = 0 \iff d^* = \frac{a}{a+b}$.
(2) Plug $D^*_G$ into $V$ and multiply/divide inside each logarithm by $\frac{1}{2}$:
$$\begin{aligned}
V(D^*_G, G)
&= \int \left[p_{\mathrm{data}}(\mathbf{x})\ln\frac{p_{\mathrm{data}}(\mathbf{x})}{2m(\mathbf{x})} + p_G(\mathbf{x})\ln\frac{p_G(\mathbf{x})}{2m(\mathbf{x})}\right]d\mathbf{x} \\
&= -\ln 2\int (p_{\mathrm{data}} + p_G)\,d\mathbf{x} + D_{\mathrm{KL}}(p_{\mathrm{data}}\|m) + D_{\mathrm{KL}}(p_G\|m)
= -\ln 4 + 2\,D_{\mathrm{JS}}(p_{\mathrm{data}}\|p_G). \;\square
\end{aligned}$$

**Training dynamics & pitfalls:**
- *Vanishing gradients & non-saturating loss:* Early in training, $p_G$ and $p_{\mathrm{data}}$ are poorly overlapped, so $D(G(\mathbf{z})) \approx 0$ and $\frac{\partial}{\partial D}\ln(1-D) = -\frac{1}{1-D} \approx -1$ provides weak gradients to $G$. In practice, $G$ **maximizes** $\mathbb{E}[\ln D(G(\mathbf{z}))]$ (i.e., minimizes $-\ln D(G(\mathbf{z}))$), whose gradient $-\frac{1}{D}$ is strong when $D(G(\mathbf{z})) \approx 0$ while sharing the same fixed point.
- *Strengths & weaknesses:* Sharp, photorealistic samples (no pixel-averaging Gaussian/Bernoulli blur); notorious for **mode collapse** ($G$ maps all $\mathbf{z}$ to a few realistic modes), **non-convergence / oscillation** of minimax SGD, and lack of tractable likelihood $p_G(\mathbf{x})$. *(For a full PyTorch/TensorFlow medical DCGAN lab, see **Chapter 27 [`M27`]** — fetal ultrasound synthesis.)*

### 15.4.3 Normalizing Flows (`comp0171` W10 p. 20; Papamakarios et al., 2019)

A **normalizing flow** also defines an exact deterministic transformation $\mathbf{z} \sim p_Z$, $\mathbf{x} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{z})$, but restricts $\mathbf{f}_{\boldsymbol{\theta}} : \mathbb{R}^D \to \mathbb{R}^D$ to be a **diffeomorphism** (bijective and differentiable with differentiable inverse). Consequently, $\mathbf{z}$ and $\mathbf{x}$ **must share the same dimension $D$** (no dimensionality-reducing bottleneck). By Lemma 15.0.3, the exact log-likelihood is available directly for maximum likelihood training (**no ELBO required**):
$$\ln p_X(\mathbf{x}; \boldsymbol{\theta}) = \ln p_Z\!\big(\mathbf{f}_{\boldsymbol{\theta}}^{-1}(\mathbf{x})\big) + \ln\!\left|\det \mathbf{J}_{\mathbf{f}_{\boldsymbol{\theta}}^{-1}}(\mathbf{x})\right|.$$
*(Notation note on `comp0171` W10 p. 20: the slide writes $\log\det\big|\frac{\partial f_\theta^{-1}}{\partial\mathbf{x}}\big|$, which conflates matrix absolute value with determinant absolute value; write $\ln|\det\mathbf{J}_{\mathbf{f}_{\boldsymbol{\theta}}^{-1}}(\mathbf{x})|$ cleanly.)*

**RealNVP Affine Coupling Layers (Dinh et al., 2017):** Partition $\mathbf{z} = (\mathbf{z}_{1:d}, \mathbf{z}_{d+1:D}) \in \mathbb{R}^D$ ($1 \le d < D$) and let $s, t : \mathbb{R}^d \to \mathbb{R}^{D-d}$ be **arbitrary** (non-invertible!) neural networks:
$$\begin{aligned}
\text{Forward }\mathbf{x} = \mathbf{f}(\mathbf{z}): &\qquad \mathbf{x}_{1:d} = \mathbf{z}_{1:d}, \qquad \mathbf{x}_{d+1:D} = \mathbf{z}_{d+1:D} \odot \exp\!\big(s(\mathbf{z}_{1:d})\big) + t(\mathbf{z}_{1:d}), \\
\text{Inverse }\mathbf{z} = \mathbf{f}^{-1}(\mathbf{x}): &\qquad \mathbf{z}_{1:d} = \mathbf{x}_{1:d}, \qquad \mathbf{z}_{d+1:D} = \big(\mathbf{x}_{d+1:D} - t(\mathbf{x}_{1:d})\big) \odot \exp\!\big(-s(\mathbf{x}_{1:d})\big).
\end{aligned}$$
The forward Jacobian is **block lower-triangular**, so its determinant reduces to the product of diagonal blocks in $\mathcal{O}(D)$ time:
$$\mathbf{J}_{\mathbf{f}}(\mathbf{z}) = \begin{pmatrix} \mathbf{I}_d & \mathbf{0} \\ \frac{\partial \mathbf{x}_{d+1:D}}{\partial \mathbf{z}_{1:d}} & \mathrm{diag}\!\big(\exp(s(\mathbf{z}_{1:d}))\big) \end{pmatrix} \;\Longrightarrow\; \ln|\det\mathbf{J}_{\mathbf{f}}(\mathbf{z})| = \sum_{j=1}^{D-d} s_j(\mathbf{z}_{1:d}), \qquad \ln|\det\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})| = -\sum_{j=1}^{D-d} s_j(\mathbf{x}_{1:d}).$$
Stacking $L$ coupling layers while alternating/permuting which coordinates are kept fixed yields an expressive bijection with fast single-pass sampling, exact single-pass inversion, and exact log-likelihood evaluation.

### 15.4.4 Master Comparison of Deep Generative Model Families

| Family | Exact $\ln p_{\boldsymbol{\theta}}(\mathbf{x})$? | Sampling Speed | Training Objective | Latent Dim $K$ | Primary Trade-off |
|---|---|---|---|---|---|
| **VAE** | Lower bound ($\mathcal{L} \le \ln p$) | Fast (1 pass) | Amortized ELBO (reverse KL) | $K < D$ (flexible) | Blurry reconstructions / posterior collapse |
| **EBM** | Up to unknown $Z_{\boldsymbol{\theta}}$ | Slow (MCMC / Langevin) | CD-$k$ / MLE approx | None required | Very flexible energy; hard sampling & mixing |
| **Score-Based** | Up to unknown $Z_{\boldsymbol{\theta}}$ | Slow (Langevin / annealed) | Fisher divergence (SM/SSM/DSM) | None required | Avoids $Z_{\boldsymbol{\theta}}$; needs noise annealing on manifolds |
| **GAN** | No (implicit likelihood) | Fast (1 pass) | Minimax / non-saturating JSD | $K \le D$ (flexible) | Sharp samples; mode collapse & unstable training |
| **Normalizing Flow** | **Yes (exact!)** | Fast (1 pass, if coupling) | Exact MLE (change of vars) | **$K = D$ required** | Exact density & invertibility; high parameter/dim cost |

---

### Worked Example 15.5 — GAN Optimal Discriminator/JSD & 2D RealNVP Coupling Flow

**Part A — 1D Shifted Gaussian GAN:** Let $p_{\mathrm{data}} = \mathcal{N}(0, 1)$ and $p_G = \mathcal{N}(1, 1)$. The log-likelihood ratio is $\ln\frac{p_{\mathrm{data}}(x)}{p_G(x)} = -\frac{1}{2}x^2 + \frac{1}{2}(x-1)^2 = \frac{1}{2} - x$, so the optimal discriminator is the exact logistic sigmoid $D^*(x) = \sigma(0.5 - x)$:

| $x$ | `-1.0` | `0.0` | `0.5` | `1.0` | `2.0` |
|---|---:|---:|---:|---:|---:|
| $D^*(x) = \sigma(0.5 - x)$ | `0.817574` | `0.622459` | `0.500000` | `0.377541` | `0.182426` |

Composite Simpson quadrature ($n = 4{,}000$ subintervals on $[-10, 11]$) gives:
$$D_{\mathrm{JS}}(p_{\mathrm{data}} \| p_G) = 0.1114214822\text{ nats}, \qquad V(D^*, G) = -1.1634513968\text{ nats},$$
matching $-\ln 4 + 2\,D_{\mathrm{JS}} = -1.3862943611 + 0.2228429643 = -1.1634513968\text{ nats}$ to $|\Delta| = 3.33 \times 10^{-15}$.

**Part B — 2D RealNVP Affine Coupling Flow:** Let $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ and define $x_1 = z_1$, $x_2 = z_2 e^{s(z_1)} + t(z_1)$ with $s(u) = 0.5\tanh(u)$ and $t(u) = u^2$. Evaluate at $\mathbf{x} = (1.0, 2.5)^\top$:
1. $s(x_1) = 0.5\tanh(1.0) = 0.38079708$, $t(x_1) = 1.0^2 = 1.0$.
2. Exact inverse: $z_1 = 1.0$, $z_2 = (2.5 - 1.0)e^{-0.38079708} = 1.02497480$ (round-trip error $\|\mathbf{f}(\mathbf{f}^{-1}(\mathbf{x}))-\mathbf{x}\|_2 < 10^{-14}$).
3. Jacobian log-determinant: $\ln|\det\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})| = -s(x_1) = -0.38079708$ (matches $2\times 2$ central finite-difference Jacobian to $4.85 \times 10^{-11}$).
4. Exact density: $\ln p_Z(\mathbf{z}) = -\ln(2\pi) - \frac{1}{2}(1.0^2 + 1.02497480^2) = -2.86316374$, hence
   $$\ln p_X(\mathbf{x}) = -2.86316374 - 0.38079708 = -3.24396082\text{ nats} \;\Longrightarrow\; p_X(\mathbf{x}) = 0.03900908.$$
5. Normalization check via 2D composite Simpson quadrature ($200\times 200$ intervals): $\iint_{\mathbb{R}^2} p_X(\mathbf{x})\,dx_1\,dx_2 = \mathbf{1.0000000000}$ (error $= 3.22\times 10^{-15}$).

---

## Companion Lab `L19` — Convolutional VAE on Binarized MNIST

> **Sources:** `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/coursework-2/(Part 2) Variational auto-encoder.ipynb` (primary) and `dl_for_computer_vision/vae.py` (spiral traversal + transposed-conv intuition).
> **Stack:** Python 3, PyTorch 2.x (`torch`, `torch.nn`, `torch.distributions`), `torchvision`, `matplotlib`.
> **Verification Status:** Syntax-checked via `ast.parse` and `py_compile` on pure-Python VM; third-party tensor execution is **`[RUNTIME UNVERIFIED — offline VM]`**. All layer output shapes and parameter counts were independently verified in pure Python 3.12 stdlib.

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

#### Milestone 1 — Parameter-Budgeted Convolutional `Encoder` & `Decoder` (`E-P0-29`)
Build `Encoder(D_latent)` and `Decoder(D_latent)` for binarized MNIST inputs of shape `(B, 1, 28, 28)` (axis order `(batch, channel, height, width)`). With `D_latent = 10`, **each** network must stay strictly **below 10,000 trainable parameters** while achieving realistic reconstructions.

| Stage | Layer (`Encoder`) | Output Shape `(B, C, H, W)` | Params (`D_latent=10`) |
|---|---|---|---:|
| Input | Binarized image $\mathbf{x}$ | `(B, 1, 28, 28)` | — |
| Block 1 | `Conv2d(1, 6, k=4, s=2, p=1)` + `BatchNorm2d(6)` + `ReLU` | `(B, 6, 14, 14)` | `102 + 12` |
| Block 2 | `Conv2d(6, 12, k=4, s=2, p=1)` + `BatchNorm2d(12)` + `ReLU` | `(B, 12, 7, 7)` | `1,164 + 24` |
| Block 3 | `Conv2d(12, 16, k=3, s=2, p=1)` + `BatchNorm2d(16)` + **`ReLU`** | `(B, 16, 4, 4)` | `1,744 + 32` |
| Head | `Flatten` $\to$ `(B, 256)` $\to$ `Linear(256, D_latent)` $\times 2$ ($\boldsymbol{\mu}, \boldsymbol{\ell}$) | `dist.Normal(B, D_latent)` | `2,570 + 2,570` |
| **Total** | **`Encoder` total trainable parameters** | — | **`8,218` (`< 10,000`)** |

| Stage | Layer (`Decoder`) | Output Shape `(B, C, H, W)` | Params (`D_latent=10`) |
|---|---|---|---:|
| Input | Latent sample $\mathbf{z}$ | `(B, 10)` | — |
| Stem | `Linear(D_latent, 256)` + `ReLU` + `view(-1, 16, 4, 4)` | `(B, 16, 4, 4)` | `2,816` |
| Up 1 | `ConvTranspose2d(16, 12, k=3, s=2, p=1, op=0)` + `ReLU` | `(B, 12, 7, 7)` | `1,740` |
| Up 2 | `ConvTranspose2d(12, 6, k=3, s=2, p=1, op=1)` + `ReLU` | `(B, 6, 14, 14)` | `654` |
| Up 3 | `ConvTranspose2d(6, 1, k=3, s=2, p=1, op=1)` (**raw logits!**) | `dist.Bernoulli(logits=...)` | `55` |
| **Total** | **`Decoder` total trainable parameters** | — | **`5,265` (`< 10,000`)** |

- **Hints & `E-P0-29` Fixes:**
  1. The upstream CW2 Cell 9 **forgot `nn.ReLU()`** after the third `BatchNorm2d(16)` before `Flatten()`, collapsing that block into a linear projection before the `mu`/`logvar` heads. Include `nn.ReLU()`.
  2. The upstream CW2 Cell 10 passes `torch.sigmoid(...)` into `dist.Bernoulli(...)` (probabilities). Always return **`dist.Bernoulli(logits=logits)`** so PyTorch evaluates log-probabilities stably in logit space (avoiding `log(0)` underflow at extreme logits, and eliminating any risk of double-sigmoid).
  3. Clamp `logvar` gently (e.g., `torch.clamp(logvar, -10.0, 10.0)`) only if needed for numerical safety during aggressive LR runs; use `sigma = torch.exp(0.5 * logvar)`.

#### Milestone 2 — Reparameterized `ELBO_VAE` & Active `kld_weight` (`E-P0-22`)
Implement `ELBO_VAE(enc, dec, x, kld_weight=1.0, analytic_kl=False)` returning a tensor of shape `(B,)` containing the **per-datapoint** objective:
- Sample `z = q_z_x.rsample()` (NOT `.sample()`, which detaches gradients from $\boldsymbol{\phi}$!).
- Sum pixel log-likelihood over spatial dims: `log_p_x_z = p_x_z.log_prob(x).sum(dim=(1, 2, 3))` $\to$ shape `(B,)`.
- Compute KL in nats using either single-sample MC (`q_z_x.log_prob(z).sum(dim=1) - prior.log_prob(z).sum(dim=1)` with device-safe `prior = dist.Normal(torch.zeros_like(z), torch.ones_like(z))`) or exact closed-form `dist.kl_divergence(q_z_x, prior).sum(dim=1)`.
- **Fix `E-P0-22` (`dl_for_cv/vae.py:134`):** Actually multiply the KL term by `kld_weight` (`return log_p_x_z - kld_weight * kl_div`) so `beta_vae_loss` honors `kld_weight`.
- **Fix CW2 Cell 16 epoch-loss bug:** Since `loss = -elbos.sum()` is already summed over the batch of size $B$, accumulate `train_loss += loss.item() / len(dataset)` (NOT `* x.shape[0] / len(dataset)`, which over-reports loss by a factor of $B = 100$!).

#### Milestone 3 — Training, Evaluation, 2D Latent Traversal & Offline Fallback (`E-P0-29`, `E-P1-06`)
- Wrap **all** evaluation, reconstruction, prior sampling, and latent traversal calls in `with torch.no_grad():` and `enc.eval(); dec.eval()` (`E-P1-06` fix for `dl_for_cv/vae.py:185-196`).
- **Fix CW2 Cell 24 `plot_2d_latent`:** (1) pass `x_batch` explicitly (no globals); (2) center encoder means before `torch.linalg.svd`; (3) pass `indexing="ij"` to `torch.meshgrid`; (4) call `plt.show()` **after** `plt.imshow(...)`, never before!
- Include `vae.py`'s polar spiral traversal (`sample_latent_spiral`) replacing hardcoded `3.1415` with `math.pi`.
- Include a pure-PyTorch synthetic binarized-shapes fallback (`make_synthetic_binarized_digits`) so the lab runs offline without downloading MNIST.

---

### Verification & Reference `SOLUTIONS` — Lab `L19`

```python
"""Companion Lab L19 — Modernized Convolutional VAE (PyTorch 2.x).
Fixes: E-P0-22 (active kld_weight), E-P0-29 (missing ReLU, Bernoulli logits=,
premature plt.show), E-P1-06 (explicit torch.no_grad / eval).
[RUNTIME UNVERIFIED — offline VM]
"""
import itertools
import math
from typing import List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.distributions as dist
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Encoder(nn.Module):
    """Convolutional inference network q_phi(z | x) for (B, 1, 28, 28) binary images."""

    def __init__(self, d_latent: int = 10) -> None:
        super().__init__()
        self.d_latent = d_latent
        self.network = nn.Sequential(
            # (B, 1, 28, 28) -> (B, 6, 14, 14)
            nn.Conv2d(1, 6, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            # (B, 6, 14, 14) -> (B, 12, 7, 7)
            nn.Conv2d(6, 12, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            # (B, 12, 7, 7) -> (B, 16, 4, 4)  [E-P0-29 fix: added missing ReLU]
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Flatten(),  # (B, 256)
        )
        self.fc_mu = nn.Linear(16 * 4 * 4, d_latent)
        self.fc_logvar = nn.Linear(16 * 4 * 4, d_latent)

    def forward(self, x: torch.Tensor) -> dist.Normal:
        features = self.network(x)
        mu = self.fc_mu(features)
        logvar = torch.clamp(self.fc_logvar(features), min=-10.0, max=10.0)
        sigma = torch.exp(0.5 * logvar)
        assert mu.shape == (x.shape[0], self.d_latent)
        assert mu.shape == sigma.shape
        return dist.Normal(mu, sigma)


class Decoder(nn.Module):
    """Transposed-conv generative network p_theta(x | z) returning Bernoulli logits."""

    def __init__(self, d_latent: int = 10) -> None:
        super().__init__()
        self.d_latent = d_latent
        self.latent_to_features = nn.Sequential(
            nn.Linear(d_latent, 16 * 4 * 4),
            nn.ReLU(),
        )
        self.feature_to_image = nn.Sequential(
            # (B, 16, 4, 4) -> (B, 12, 7, 7)
            nn.ConvTranspose2d(16, 12, kernel_size=3, stride=2, padding=1, output_padding=0),
            nn.ReLU(),
            # (B, 12, 7, 7) -> (B, 6, 14, 14)
            nn.ConvTranspose2d(12, 6, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            # (B, 6, 14, 14) -> (B, 1, 28, 28) raw logits
            nn.ConvTranspose2d(6, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, z: torch.Tensor) -> dist.Bernoulli:
        features = self.latent_to_features(z).view(-1, 16, 4, 4)
        logits = self.feature_to_image(features)
        assert logits.shape == (z.shape[0], 1, 28, 28)
        # E-P0-29 fix: pass logits= directly (numerically stable, no double-sigmoid)
        return dist.Bernoulli(logits=logits)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def elbo_vae(
    enc: Encoder,
    dec: Decoder,
    x: torch.Tensor,
    kld_weight: float = 1.0,
    analytic_kl: bool = False,
) -> torch.Tensor:
    """Return per-datapoint (weighted) ELBO of shape (batch_size,) in nats.

    With kld_weight=1.0 this is the exact ELBO lower bound on log p(x).
    """
    q_z_x = enc(x)
    z = q_z_x.rsample()  # pathwise reparameterization: shape (B, d_latent)

    p_x_z = dec(z)
    log_p_x_z = p_x_z.log_prob(x).sum(dim=(1, 2, 3))  # shape (B,)

    prior = dist.Normal(torch.zeros_like(z), torch.ones_like(z))
    if analytic_kl:
        kl_div = dist.kl_divergence(q_z_x, prior).sum(dim=1)
    else:
        log_q_z_x = q_z_x.log_prob(z).sum(dim=1)
        log_p_z = prior.log_prob(z).sum(dim=1)
        kl_div = log_q_z_x - log_p_z

    # E-P0-22 fix: kld_weight is actually applied!
    elbo = log_p_x_z - kld_weight * kl_div
    assert elbo.shape == (x.shape[0],)
    return elbo


def run_training(
    n_epochs: int,
    enc: Encoder,
    dec: Decoder,
    train_loader: DataLoader,
    lr: float = 1e-3,
    kld_weight: float = 1.0,
    analytic_kl: bool = True,
    device: str = "cpu",
) -> List[float]:
    """Train VAE and return mean negative (weighted) ELBO per image per epoch."""
    enc.to(device)
    dec.to(device)
    opt = torch.optim.Adam(itertools.chain(enc.parameters(), dec.parameters()), lr=lr)
    n_total = len(train_loader.dataset)
    history: List[float] = []

    for epoch in range(1, n_epochs + 1):
        enc.train()
        dec.train()
        epoch_loss_sum = 0.0
        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)
            opt.zero_grad()
            elbos = elbo_vae(enc, dec, x_batch, kld_weight=kld_weight, analytic_kl=analytic_kl)
            loss = -elbos.sum()
            loss.backward()
            opt.step()
            # Fix CW2 Cell 16: do NOT multiply loss.item() by x_batch.shape[0] again!
            epoch_loss_sum += loss.item()
        mean_nll = epoch_loss_sum / n_total
        history.append(mean_nll)
        if epoch == 1 or epoch % 5 == 0 or epoch == n_epochs:
            print(f"Epoch {epoch:3d}/{n_epochs} | mean -ELBO = {mean_nll:.4f} nats/image")
    return history


def plot_2d_latent_svd(
    enc: Encoder,
    dec: Decoder,
    x_batch: torch.Tensor,
    grid_size: int = 15,
    device: str = "cpu",
) -> torch.Tensor:
    """Plot 2D SVD cross-section (or full 2D space if d_latent==2) through latent means."""
    enc.eval()
    dec.eval()
    with torch.no_grad():
        means = enc(x_batch.to(device)).mean
        center = means.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(means - center, full_matrices=False)
        basis = vh[:2]  # (2, d_latent)
        points = dist.Normal(0.0, 1.0).icdf(torch.linspace(0.01, 0.99, grid_size, device=device))
        xx, yy = torch.meshgrid(points, points, indexing="ij")
        coords = torch.stack((xx, yy), dim=0).reshape(2, -1).T  # (grid_size^2, 2)
        z_grid = center + coords @ basis
        probs = dec(z_grid).mean.cpu()  # (grid_size^2, 1, 28, 28)

    canvas = probs.view(grid_size, grid_size, 28, 28).permute(0, 2, 1, 3).reshape(
        grid_size * 28, grid_size * 28
    )
    plt.figure(figsize=(8, 8))
    plt.imshow(canvas.numpy(), cmap="gray", vmin=0.0, vmax=1.0)
    plt.axis("off")
    plt.title("VAE 2D Latent Traversal (SVD Cross-Section)")
    plt.tight_layout()
    plt.show()  # E-P0-29 fix: show() called AFTER imshow()
    return probs


def sample_latent_spiral(
    dec: Decoder,
    num_steps: int = 18,
    r_min: float = 0.1,
    r_max: float = 2.5,
    turns: float = 2.0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Polar spiral traversal for a 2D latent space (replaces hardcoded 3.1415)."""
    assert dec.d_latent == 2, "Spiral traversal requires d_latent == 2."
    dec.eval()
    with torch.no_grad():
        r = torch.linspace(r_min, r_max, num_steps, device=device)
        theta = torch.linspace(0.0, 2.0 * math.pi * turns, num_steps, device=device)
        z = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
        probs = dec(z).mean.cpu()
    return z.cpu(), probs


def make_synthetic_binarized_digits(n_samples: int = 256, seed: int = 0) -> TensorDataset:
    """Offline fallback generating (N, 1, 28, 28) binary rings/bars/crosses."""
    gen = torch.Generator().manual_seed(seed)
    grid = torch.linspace(-1.0, 1.0, 28)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    images = torch.zeros(n_samples, 1, 28, 28)
    for i in range(n_samples):
        cls = i % 3
        cx = float((torch.rand(1, generator=gen) - 0.5) * 0.4)
        cy = float((torch.rand(1, generator=gen) - 0.5) * 0.4)
        if cls == 0:  # ring
            r = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            mask = (r > 0.35) & (r < 0.55)
        elif cls == 1:  # vertical bar
            mask = (torch.abs(xx - cx) < 0.12) & (torch.abs(yy - cy) < 0.65)
        else:  # cross
            mask = ((torch.abs(xx - cx) < 0.12) & (torch.abs(yy - cy) < 0.6)) | (
                (torch.abs(yy - cy) < 0.12) & (torch.abs(xx - cx) < 0.6)
            )
        images[i, 0] = mask.float()
    return TensorDataset(images)


def verify_lab_l19() -> None:
    """Shape, parameter-budget, gradient-flow, and kld_weight verification checks."""
    torch.manual_seed(42)
    enc = Encoder(d_latent=10)
    dec = Decoder(d_latent=10)
    n_enc, n_dec = count_parameters(enc), count_parameters(dec)
    assert n_enc == 8218 and n_enc < 10_000, f"Unexpected enc params: {n_enc}"
    assert n_dec == 5265 and n_dec < 10_000, f"Unexpected dec params: {n_dec}"

    ds = make_synthetic_binarized_digits(n_samples=64, seed=0)
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    x = next(iter(loader))[0]

    # Check active kld_weight changes loss value strictly (E-P0-22)
    e1 = elbo_vae(enc, dec, x, kld_weight=1.0, analytic_kl=True)
    torch.manual_seed(7)
    el_a = elbo_vae(enc, dec, x, kld_weight=0.0, analytic_kl=True)
    torch.manual_seed(7)
    el_b = elbo_vae(enc, dec, x, kld_weight=2.0, analytic_kl=True)
    assert not torch.allclose(el_a, el_b), "kld_weight had no effect!"
    assert (el_b <= el_a + 1e-6).all(), "KL must be non-negative!"

    # Check encoder + decoder gradients are non-zero via rsample()
    (-e1.sum()).backward()
    assert enc.fc_mu.weight.grad.abs().sum() > 0.0
    assert dec.latent_to_features[0].weight.grad.abs().sum() > 0.0

    # Check monotonic improvement over short synthetic run
    hist = run_training(15, enc, dec, loader, lr=3e-3, kld_weight=1.0, analytic_kl=True)
    assert hist[-1] < hist[0], f"Expected ELBO improvement, got {hist[0]} -> {hist[-1]}"
    print("Lab L19 checks PASSED!")
```

---

## `15.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! Top 5 Deep Generative Modeling Pitfalls**
> 1. **Double-sigmoid & `probs=` underflow (`E-P0-29`):** Never pass `torch.sigmoid(logits)` into `dist.Bernoulli(logits=...)` — that applies $\sigma$ twice, bounding probabilities to $[0.5, 0.731]$. Conversely, passing `probs=torch.sigmoid(logits)` invites `log(0)` underflow at large logits (`|u| >= 50`). Always return `dist.Bernoulli(logits=logits)`.
> 2. **Ignored `kld_weight` (`E-P0-22`) & posterior collapse:** In `dl_for_computer_vision/vae.py:134`, `loss_function(..., kld_weight)` accepts `kld_weight` and discards it. Always multiply the KL term explicitly and monitor **both** reconstruction NLL and KL separately so KL $= 0$ (posterior collapse) is caught immediately.
> 3. **EBM double-negation (`E-P0-14`):** For $p_{\boldsymbol{\theta}} \propto e^{-E_{\boldsymbol{\theta}}}$, gradient **ascent** on $\ln p_{\boldsymbol{\theta}}$ uses $-\mathbb{E}_{p_{\mathrm{data}}}[\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}] + \mathbb{E}_{p_{\boldsymbol{\theta}}}[\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}]$. Always sanity-check the sign on a 1D Gaussian energy $E_\theta = \frac{1}{2}\theta x^2$.
> 4. **Batch-size double-counting & silent eval bugs (`E-P0-29`, `E-P1-06`):** If `loss = -elbos.sum()`, dividing by `len(dataset)` gives mean per-image NLL; multiplying by `x.shape[0]` again inflates metrics by $B$. Always wrap eval/sampling in `with torch.no_grad():` and call `plt.show()` **after** `plt.imshow(...)`.
> 5. **Normalizing Flow Jacobian direction:** For $\mathbf{x} = \mathbf{f}(\mathbf{z})$, the data log-density adds $+\ln|\det\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})|$ (or **subtracts** $-\ln|\det\mathbf{J}_{\mathbf{f}}(\mathbf{z})|$). Flipping the sign turns density estimation upside down.

---

### Q1 *(pPCA MLE & Zero-Noise Limit)*
A centered 4D dataset has sample covariance eigenvalues $\lambda = (5.0, 2.0, 0.5, 0.3)$ and we fit pPCA with latent dimension $K = 2$. Compute $\hat{\sigma}_{\mathrm{ML}}^2$ and the posterior mean shrinkage factors along the top two principal axes. What happens as $\sigma^2 \to 0^+$ when $\mathbf{W}^\top\mathbf{W} = \mathbf{I}_K$?

**Worked Solution.**
Using the Tipping–Bishop MLE (correcting `MLMI4/1` `E-P0-13` to a variance, not std):
$$\hat{\sigma}_{\mathrm{ML}}^2 = \frac{1}{D - K}\sum_{j=3}^4 \lambda_j = \frac{0.5 + 0.3}{2} = \mathbf{0.4000}.$$
At the MLE with $\mathbf{R} = \mathbf{I}_2$, $\mathbf{M} = \widehat{\mathbf{W}}_{\mathrm{ML}}^\top\widehat{\mathbf{W}}_{\mathrm{ML}} + \hat{\sigma}_{\mathrm{ML}}^2\mathbf{I}_2 = \boldsymbol{\Lambda}_2$, so the shrinkage factor along eigenvector $\mathbf{u}_k$ is $(\lambda_k - \hat{\sigma}_{\mathrm{ML}}^2)/\lambda_k$:
- $k = 1$: $(5.0 - 0.4)/5.0 = \mathbf{0.92}$;
- $k = 2$: $(2.0 - 0.4)/2.0 = \mathbf{0.80}$.
If instead $\mathbf{W}^\top\mathbf{W} = \mathbf{I}_K$ and $\sigma^2 \to 0^+$, then $\mathbf{M} = \mathbf{I}_K + \sigma^2\mathbf{I}_K \to \mathbf{I}_K$, the posterior covariance $\sigma^2\mathbf{M}^{-1} \to \mathbf{0}$, and the posterior mean $\mathbf{M}^{-1}\mathbf{W}^\top(\mathbf{x}_n - \boldsymbol{\mu}) \to \mathbf{W}^\top(\mathbf{x}_n - \boldsymbol{\mu})$, recovering deterministic orthogonal PCA.

### Q2 *(Asymmetry of Gaussian KL Divergence)*
Compute both $D_{\mathrm{KL}}(q\|p)$ and $D_{\mathrm{KL}}(p\|q)$ (in nats) for $q = \mathcal{N}(1.0, 0.25)$ and $p = \mathcal{N}(0.0, 1.0)$. Explain why VAEs optimize the former while Sleep/RWS optimizes the latter.

**Worked Solution.**
By Theorem 15.1.1 ($K=1$):
$$D_{\mathrm{KL}}(q \| p) = \frac{1}{2}\!\left(\frac{0.25}{1.0} - 1 + \frac{(0 - 1)^2}{1.0} + \ln\frac{1.0}{0.25}\right) = \frac{1}{2}(0.25 + \ln 4) = \mathbf{0.818147\text{ nats}},$$
$$D_{\mathrm{KL}}(p \| q) = \frac{1}{2}\!\left(\frac{1.0}{0.25} - 1 + \frac{(1 - 0)^2}{0.25} + \ln\frac{0.25}{1.0}\right) = \frac{1}{2}(7 - \ln 4) = \mathbf{2.806853\text{ nats}}.$$
$D_{\mathrm{KL}}(q\|p)$ takes expectation under $q$, so it strongly penalizes placing $q$-mass where $p$ is tiny (**mode-seeking / exclusive**), and allows closed-form/reparameterized VAE optimization. $D_{\mathrm{KL}}(p\|q)$ takes expectation under $p$, penalizing any region where $p > 0$ and $q \approx 0$ (**mass-covering / inclusive**), making it ideal for importance sampling proposals (RWS / inference compilation).

### Q3 *(Proof of IWAE Bound Tightness)*
Prove that for any $S \ge 1$ and i.i.d. $\mathbf{z}^{(1)}, \dots, \mathbf{z}^{(S)} \sim q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x})$ (with $\mathrm{supp}(p_{\boldsymbol{\theta}}(\cdot\mid\mathbf{x})) \subseteq \mathrm{supp}(q_{\boldsymbol{\phi}}(\cdot\mid\mathbf{x}))$), $\mathcal{L}_S \le \ln p_{\boldsymbol{\theta}}(\mathbf{x})$ and $\mathcal{L}_S \le \mathcal{L}_{S+1}$.

**Worked Solution.**
Let $w_s = p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}^{(s)}) / q_{\boldsymbol{\phi}}(\mathbf{z}^{(s)}\mid\mathbf{x})$, so $\mathbb{E}_{q_{\boldsymbol{\phi}}}[w_s] = \int p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})\,d\mathbf{z} = p_{\boldsymbol{\theta}}(\mathbf{x})$.
1. *Upper bound:* Since $\ln$ is concave, Jensen's inequality gives
   $$\mathcal{L}_S = \mathbb{E}\!\left[\ln\!\left(\frac{1}{S}\sum_{s=1}^S w_s\right)\right] \le \ln\!\left(\frac{1}{S}\sum_{s=1}^S \mathbb{E}[w_s]\right) = \ln p_{\boldsymbol{\theta}}(\mathbf{x}).$$
2. *Monotonicity:* Let $I \subset \{1, \dots, S+1\}$ be a uniformly random subset of size $S$. There are $\binom{S+1}{S} = S+1$ such subsets, each containing every index $s$ exactly $S$ times, so $\mathbb{E}_I\!\left[\frac{1}{S}\sum_{s\in I} w_s\right] = \frac{1}{S+1}\sum_{s=1}^{S+1} w_s$. Applying Jensen's inequality over $I$ yields:
   $$\mathcal{L}_S = \mathbb{E}_{\mathbf{z}^{(1:S+1)}}\mathbb{E}_I\!\left[\ln\!\left(\frac{1}{S}\sum_{s\in I} w_s\right)\right] \le \mathbb{E}_{\mathbf{z}^{(1:S+1)}}\!\left[\ln\!\left(\mathbb{E}_I\!\left[\frac{1}{S}\sum_{s\in I} w_s\right]\right)\right] = \mathcal{L}_{S+1}.$$
Numerical check ($p(z)=\mathcal{N}(0,1)$, $p(x\mid z)=\mathcal{N}(z,1)$, $x=2.0$, $q=p(z)$, $50{,}000$ trials): $\mathcal{L}_1 = -3.40791 < \mathcal{L}_2 = -2.76925 < \mathcal{L}_{10} = -2.33647 < \ln p(x) = -2.26551\text{ nats}$.

### Q4 *(Semi-Supervised M2 VAE Classifier Gradient)*
In the M2 objective $\mathcal{J} = \sum_{i=1}^{N_s}\mathcal{L}(\mathbf{x}_i, y_i) + \sum_{j=1}^{N_u}\mathcal{U}(\mathbf{x}_j)$, explain mathematically why $\nabla_{\boldsymbol{\phi}_{\mathrm{cls}}} \mathcal{L}(\mathbf{x}_i, y_i) = \mathbf{0}$ (where $\boldsymbol{\phi}_{\mathrm{cls}}$ parameterizes $q_{\boldsymbol{\phi}}(y\mid\mathbf{x})$), and write the augmented objective that fixes it.

**Worked Solution.**
For a labeled pair $(\mathbf{x}_i, y_i)$, the label $y_i$ is **observed**, so the variational family only infers $\mathbf{z}_i$ via $q_{\boldsymbol{\phi}}(\mathbf{z}_i\mid\mathbf{x}_i, y_i)$:
$$\mathcal{L}(\mathbf{x}_i, y_i; \boldsymbol{\phi}, \boldsymbol{\theta}) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}_i\mid\mathbf{x}_i, y_i)}\!\big[\ln p_{\boldsymbol{\theta}}(\mathbf{x}_i, y_i, \mathbf{z}_i) - \ln q_{\boldsymbol{\phi}}(\mathbf{z}_i\mid\mathbf{x}_i, y_i)\big].$$
Neither the expectation nor the integrand contains $q_{\boldsymbol{\phi}}(y\mid\mathbf{x}_i)$, so its gradient with respect to $\boldsymbol{\phi}_{\mathrm{cls}}$ is identically zero. Adding $+\alpha_{\mathrm{cls}}\sum_{i=1}^{N_s}\ln q_{\boldsymbol{\phi}}(y_i\mid\mathbf{x}_i)$ yields $\tilde{\mathcal{J}}$ so the classifier receives direct supervised cross-entropy gradients alongside the unsupervised objective $\mathcal{U}(\mathbf{x}_j)$.

### Q5 *(EBM MLE Sign & Fokker–Planck Stationarity)*
Verify directly that $\rho_t = p_{\boldsymbol{\theta}} \propto e^{-E_{\boldsymbol{\theta}}}$ is a stationary solution of the corrected Fokker–Planck PDE $\partial_t\rho_t = -\nabla\cdot(\rho_t\nabla\ln p_{\boldsymbol{\theta}}) + \Delta\rho_t$, and show why `4M24.tex` L487 fails.

**Worked Solution.**
Substitute $\rho_t = p_{\boldsymbol{\theta}}$ and use $\nabla\ln p_{\boldsymbol{\theta}} = \frac{\nabla p_{\boldsymbol{\theta}}}{p_{\boldsymbol{\theta}}}$:
$$\frac{\partial p_{\boldsymbol{\theta}}}{\partial t} = -\nabla\cdot\!\left(p_{\boldsymbol{\theta}}\frac{\nabla p_{\boldsymbol{\theta}}}{p_{\boldsymbol{\theta}}}\right) + \Delta p_{\boldsymbol{\theta}} = -\nabla\cdot(\nabla p_{\boldsymbol{\theta}}) + \Delta p_{\boldsymbol{\theta}} = -\Delta p_{\boldsymbol{\theta}} + \Delta p_{\boldsymbol{\theta}} = 0.$$
With `4M24.tex` L487's wrong `+` sign, the RHS equals $+2\Delta p_{\boldsymbol{\theta}} \neq 0$, so the target density is not stationary (it diffuses rather than equilibrating).

### Q6 *(Hyvärinen vs. Sliced Score Matching Complexity)*
Compare the reverse-mode autodiff cost of $J_{\mathrm{SM}}(\boldsymbol{\theta})$ vs. $J_{\mathrm{SSM\text{-}VR}}(\boldsymbol{\theta})$ for a $D$-dimensional score network $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})$, and derive the variance ratio $\mathrm{Var}(\mathbf{v}^\top\mathbf{A}\mathbf{v})_{\mathrm{Rad}} / \mathrm{Var}(\mathbf{v}^\top\mathbf{A}\mathbf{v})_{\mathrm{Gauss}}$ for $\mathbf{A} = \mathrm{diag}(a_1, \dots, a_D)$.

**Worked Solution.**
Computing $\mathrm{tr}(\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})) = \sum_{i=1}^D \partial s_{\boldsymbol{\theta}, i}/\partial x_i$ in reverse-mode autodiff requires **$D$** vector–Jacobian products (one per output coordinate $i$), costing $\mathcal{O}(D)$ backward passes. Computing $\mathbf{v}^\top\nabla_{\mathbf{x}}\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\mathbf{v} = \mathbf{v}^\top\nabla_{\mathbf{x}}(\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}))$ requires only **1** backward pass to differentiate the scalar $\mathbf{v}^\top\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})$ w.r.t. $\mathbf{x}$ (plus 1 outer pass for $\nabla_{\boldsymbol{\theta}}$), independent of $D$.
For diagonal $\mathbf{A} = \mathrm{diag}(a_1, \dots, a_D)$, all off-diagonal entries vanish ($A_{ij} = 0$ for $i\neq j$). By Lemma 15.0.1:
$$\mathrm{Var}(\mathbf{v}^\top\mathbf{A}\mathbf{v})_{\mathrm{Gauss}} = 2\sum_{i=1}^D a_i^2, \qquad \mathrm{Var}(\mathbf{v}^\top\mathbf{A}\mathbf{v})_{\mathrm{Rad}} = 2\sum_{i\neq j} 0 = \mathbf{0},$$
so the variance ratio is **zero** (exact trace recovery with a single Rademacher draw!).

### Q7 *(GAN Non-Saturating Gradient Magnitude)*
Compare $\frac{\partial}{\partial D}\ln(1 - D)$ (minimax loss) against $\frac{\partial}{\partial D}(-\ln D)$ (non-saturating minimization loss) at $D(G(\mathbf{z})) \in \{0.01, 0.1, 0.5, 0.9\}$, and explain why early GAN training prefers the latter.

**Worked Solution.**
Differentiating directly: $\frac{d}{dD}\ln(1-D) = -\frac{1}{1-D}$ and $\frac{d}{dD}(-\ln D) = -\frac{1}{D}$.

| $D(G(\mathbf{z}))$ | `0.01` | `0.10` | `0.50` | `0.90` |
|---|---:|---:|---:|---:|
| $\frac{d}{dD}\ln(1-D)$ | `-1.0101` | `-1.1111` | `-2.0000` | `-10.0000` |
| $\frac{d}{dD}(-\ln D)$ | **`-100.0000`** | **`-10.0000`** | `-2.0000` | `-1.1111` |

When the discriminator easily spots poor early samples ($D(G(\mathbf{z})) \approx 0.01$), the minimax loss gives a weak slope (`-1.01`, and $\frac{d}{du}\ln(1-\sigma(u)) = -\sigma(u) \approx -0.01$ in logit space!), stalling generator learning. The non-saturating loss delivers a nearly $100\times$ stronger gradient (`-100.00`, and $\frac{d}{du}(-\ln\sigma(u)) = -(1-\sigma(u)) \approx -0.99$ in logit space!) while matching slopes at equilibrium $D = 0.5$.

### Q8 *(2-Layer RealNVP Composition & `ConvTranspose2d` Sizing)*
**(a)** Consider a 2-layer alternating RealNVP flow on $\mathbb{R}^2$:
Layer 1: $y_1 = z_1$, $y_2 = z_2 e^{0.5 z_1} + z_1$;
Layer 2: $x_1 = y_1 e^{-0.25 y_2} + 1$, $x_2 = y_2$.
Compute $\mathbf{x} = \mathbf{f}(\mathbf{z})$, exact $\mathbf{f}^{-1}(\mathbf{x})$, and $\ln|\det\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})|$ at $\mathbf{z} = (1.0, 2.0)^\top$.
**(b)** In `dl_for_computer_vision/vae.py`, a $32\times 32$ input passes through 4 `Conv2d(k=3, s=2, p=1)` layers, then 4 `ConvTranspose2d(k=3, s=2, p=1, output_padding=?)` layers. Verify the spatial dimensions for `output_padding=1` vs. `output_padding=0`.

**Worked Solution.**
**(a)** Forward pass:
- Layer 1: $y_1 = 1.0$, $y_2 = 2.0 e^{0.5} + 1.0 = 4.297443$, $\ln|\det\mathbf{J}_1| = 0.5(1.0) = 0.5$.
- Layer 2: $x_1 = 1.0 e^{-0.25(4.297443)} + 1.0 = 1.341516$, $x_2 = 4.297443$, $\ln|\det\mathbf{J}_2| = -0.25(4.297443) = -1.074361$.
- Total forward log-det: $0.5 - 1.074361 = -0.574361$, so inverse log-det $\ln|\det\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})| = \mathbf{+0.574361}$.
- Exact inverse check: $y_2 = x_2 = 4.297443$; $y_1 = (x_1 - 1)e^{+0.25 y_2} = 1.0$; $z_1 = y_1 = 1.0$; $z_2 = (y_2 - y_1)e^{-0.5 z_1} = 2.0$.

**(b)** Using Lemma 15.0.4:
- Encoder (`Conv2d(k=3, s=2, p=1)`): $32 \to 16 \to 8 \to 4 \to \mathbf{2}$.
- Decoder with **`output_padding=1`**: $H_{\mathrm{out}} = 2H_{\mathrm{in}}$, giving $2 \to 4 \to 8 \to 16 \to \mathbf{32}$ (exact match!).
- Decoder with **`output_padding=0`**: $H_{\mathrm{out}} = 2H_{\mathrm{in}} - 1$, giving $2 \to 3 \to 5 \to 9 \to \mathbf{17}$ (wrong size — fails reconstruction loss shape match!).

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | `03_VAE_and_Ensemble_Methods.ipynb` (9 cells; Cells 0–4 VAE) | 3 other notebooks outside `M15`; 8 `.ipynb_checkpoints/`; 20 PNGs (`images/image01–20.png`) |
| `MLMI/MLMI4_Advanced_Machine_Learning/` | `1_Non_Linear_Dimensionality_Reduction.ipynb` (7 cells; Cells 4–6 AE/pPCA/VI-as-AE) | `0_Introduction.ipynb` (header stub); 2 checkpoints; `images/figures.pptx` & 6 PNGs |
| `Part-IIB-Notes/` | `4M24.tex` (601 lines; L470–601 Langevin/EBMs/CD-$k$/SM/SSM/PT) | `4M24.pdf` & 5 other `.tex`/`.pdf` modules + `figures/` outside `M15` |
| `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/` | **2 official lecture PDFs** (visually verified): `week-8-deep-generative-models.pdf` (70 pp), `week-10-deep-generative-models-part-two.pdf` (29 pp); **1 CW notebook:** `coursework-2/(Part 2) Variational auto-encoder.ipynb` (36 cells) | 19 other official lecture PDFs, `comp0171-lec-notes-melodie-v1.pdf` (161 pp), 3 past-paper PDFs, 2 binary `.pt` datasets (`data.pt`, `two_moons.pt`), 7 unrelated notebooks/`README.md`; **absent upstream** Weeks 3–5 & 8–10 exercise notebooks (`E-P1-12`) |
| `dl_for_computer_vision/` | `vae.py` (472 lines); `lecture_notes_1.ipynb` (88 cells; VAE/transposed-conv Cells 64–69); `images/transposed_convolution.png` (visually verified — resolves `E-P1-17`) | `api_key.txt` (never read/copied — `E-P0-01`), 2 other notebooks, 21 other `.py` modules, 26 JSON schemas, remaining 91 media files (47 `.jpg`, 16 `.png`, 27 `.svg`, 1 `.mp4`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 15 |
|---|---|---|
| `E-P0-13` | `MLMI/MLMI4/1_Non_Linear_Dimensionality_Reduction.ipynb` Cell 5 | Fixed $\sigma^{\mathrm{ML}}$ to variance $\hat{\sigma}_{\mathrm{ML}}^2 = \frac{1}{D-K}\sum_{j=K+1}^D \lambda_j$ in §15.1.2 & Q1. |
| `E-P0-14` | `Part-IIB-Notes/4M24.tex` L487, L550, L560 | **L487:** corrected Fokker–Planck drift sign to $-\nabla\cdot(\rho_t\nabla\ln p_{\boldsymbol{\theta}}) + \Delta\rho_t$ (§15.2.4, Q5). **L550/L560:** removed double negation in EBM MLE gradient and CD-$k$ ascent estimator (§15.2.2–15.2.3, WE 15.3). |
| `E-P0-22` | `dl_for_computer_vision/vae.py:129-135` | Fixed ignored `kld_weight` argument in Lab `L19` `elbo_vae()` (`log_p_x_z - kld_weight * kl_div`) with explicit unit assertion verifying `kld_weight` alters the loss. |
| `E-P0-29` | `comp0171` CW2 Part 2 (Cells 9, 10, 24) | **C9:** added missing `nn.ReLU()` after `BatchNorm2d(16)`. **C10:** switched `dist.Bernoulli(torch.sigmoid(...))` to stable `dist.Bernoulli(logits=logits)` (avoiding `log(0)` underflow and double-sigmoid). **C24:** moved `plt.show()` after `plt.imshow(...)`, centered SVD means, added `indexing="ij"`, removed globals. |
| `E-P1-06` | `dl_for_computer_vision/vae.py:185-196` | Wrapped evaluation, reconstruction, prior sampling, and latent traversal explicitly in `with torch.no_grad():` and `enc.eval(); dec.eval()` in Lab `L19`. |
| `E-P1-12` | `comp0171` absent Weeks 3–5 & 8–10 exercise notebooks | Flagged cleanly; self-contained WE 15.1–15.5, Lab `L19`, and Q1–Q8 provide full coverage without fabricating upstream files. |
| `E-P1-15` | Out-of-scope Cluster 2 PDFs | Left tagged `[UNVERIFIED / SKIPPED]` in §A. |
| `E-P1-17` | `dl_for_computer_vision/images/transposed_convolution.png` | Visually verified and transcribed verbatim in Lemma 15.0.4 (`[[0,3,1],[6,11,5],[0,4,6]]`). |
| `E-P2-04` | `dl_for_computer_vision/LICENSE` | Attribution footer: Cambridge 4F12 `dl_for_computer_vision` examples adapted under **MIT License (2024)**, Matthew A. Johnson. |

### C. Additional Inline Mathematical & Code Typos Corrected Directly From Source Files
- **`MLMI/4F10/03_VAE_and_Ensemble_Methods.ipynb`:** Cell 1 drops $p(\mathbf{z})$ in FA auxiliary function; Cell 2 drops `\ln` and flips inequality direction in Gibbs' proof; Cell 3 chains $\mathcal{L}^{(k)} \ge \mathcal{F}^{(k)} \le \mathcal{F}^{(k+1)} \le \mathcal{L}^{(k+1)}$ (clarified VEM guarantees monotonic ELBO only).
- **`comp0171/lectures-notes-official/week-8-deep-generative-models.pdf`:** p. 9 writes $\|\mathbf{X}-\hat{\mathbf{X}}\|_2^2$ instead of Frobenius norm $\|\cdot\|_F^2$; pp. 17–18 omit subscript $i$ on $\mathbf{x}_i$ inside $p(\mathbf{z}_i\mid\mathbf{x}_i)$.
- **`comp0171/lectures-notes-official/week-10-deep-generative-models-part-two.pdf`:** p. 5 equates minimizing $D_{\mathrm{KL}}(q_{\boldsymbol{\phi}}\|p_{\boldsymbol{\theta}}(\mathbf{z}\mid\mathbf{x}))$ directly to Wake phase $\ln p_{\boldsymbol{\theta}}(\mathbf{x},\mathbf{z})$ (clarified joint ELBO vs. conditional posterior KL); p. 6 drops closing `]` in $\mathbb{E}_{p_{\boldsymbol{\theta}}(\mathbf{x})}[D_{\mathrm{KL}}(\cdot)]$; p. 20 writes $\log\det|\partial f^{-1}/\partial\mathbf{x}|$ instead of $\ln|\det\mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x})|$.
- **`comp0171` CW2 Part 2 notebook:** Cell 16 multiplies already-summed batch loss `-elbos.sum()` by `X.shape[0]` a second time (reporting `~10,000` instead of `~100` nats/image — fixed in Lab `L19`); Cell 20 evaluates `dec(enc(X).sample())` outside `no_grad()`; Cell 24 `torch.meshgrid` lacks `indexing="ij"`.
- **`dl_for_computer_vision/lecture_notes_1.ipynb` Cell 64:** writes $\mathcal{N}(\mu, \sigma)$ instead of $\mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2))$ (variance vs. std).
- **`dl_for_computer_vision/vae.py` L258 & L429:** replaces truncated constant `3.1415` with `math.pi`.

### D. Verification Environment Note
- **Offline VM constraint:** Neither `torch`, `torchvision`, `numpy`, nor `matplotlib` is installed on this VM (no `pip`/`apt`). Every numerical figure in Lemma 15.0.4, Worked Examples 15.1–15.5, Lab `L19` parameter counts (`8,218` and `5,265`), and Exercises Q1–Q8 was verified using pure Python 3.12 stdlib (`/tmp/m15_verify/verify_m15.py`: finite-difference gradients `< 1e-7`, M2 gap `2.22e-16`, Simpson JSD/GAN identity `3.33e-15`, RealNVP 2D normalization error `3.22e-15`, Jacobian check `4.85e-11`, MC SSM variance convergence). All Python code blocks in Lab `L19` were syntax-checked via `ast.parse` and `py_compile`; PyTorch runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
