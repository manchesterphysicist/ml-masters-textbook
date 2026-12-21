# Chapter 08 — Unsupervised Learning, Dimensionality Reduction & Network Models

> **Module:** `M08` (Part II — Classical ML & Optimization) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 3.0 h | **Companion Lab:** `L10` (*Clustering, Multivariate MoG EM & Laplacian Interpolation*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, transpose $\mathbf{A}^\top$, symmetric positive (semi-)definite matrices, spectral theorem, orthogonal eigendecomposition, Moore–Penrose pseudoinverse $\mathbf{A}^+$, and linear solvers.
- **Chapter 02 (`M02`):** multivariate Gaussian densities, conditional/marginal Gaussian identities, covariance matrices, discrete/continuous expectations, and Markov-chain stationary distributions.
- **Chapter 04 (`M04`):** Shannon entropy, bits ($\log_2$) vs. nats ($\ln$), and Kullback–Leibler (KL) divergence.
- **Chapter 05 (`M05`):** multivariable gradients, Hessians, constrained optimization via Lagrange multipliers, and coordinate descent.
- Everything additional — matrix calculus for $\ln|\boldsymbol{\Sigma}|$ and $\boldsymbol{\Sigma}^{-1}$, functional derivatives, spectral graph theory, and probability generating functions (PGFs) — is developed self-contained in **§08.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate **$K$-means** as constrained coordinate descent on a Lyapunov distortion function, prove finite termination, derive **$K$-means++** ($D^2$) seeding probabilities, calculate exact RGB color-quantization bit-rates, and diagnose spherical/hard-assignment pathologies.
2. Prove **Gibbs' inequality** ($D_{\mathrm{KL}}(q\|p) \ge 0$) via Lagrange multipliers and calculus of variations, derive the **Variational Free Energy (ELBO)** formulation of **EM** (including stationary-point and joint-maximum theorems), execute the full multivariate **GMM E/M-steps** via matrix calculus, and generalize EM to exponential families and MAP estimation.
3. Derive **ISOMAP** (Dijkstra shortest paths + Classical MDS double centering), **Probabilistic PCA** (Tipping–Bishop closed-form MLE, posterior mean shrinkage, and $\sigma^2 \to 0^+$ limit), **GP-LVM** (including back-constraints), and situate them within the unified **$4\times 3$ probabilistic latent DR taxonomy** and VI-as-autoencoder framework.
4. Compute and interpret network metrics (**eigenvector centrality**, **PageRank**, **betweenness**, **clustering/transitivity**, **assortativity**, **modularity**), apply **Graph Fourier Transform**, **Kirchhoff's Matrix-Tree Theorem**, and **Fiedler spectral clustering**, analyze **ER / Watts–Strogatz / Barabási–Albert / Configuration (Molloy–Reed)** random graphs, and derive **SBM cavity/EM community detection**.
5. Derive and compare **Harmonic Laplacian Interpolation (LI)** and **Laplacian Kernel Interpolation (LKI)**, proving their exact equivalence under zero-sum labels and quantifying the constant Lagrange-multiplier shift under class imbalance.
6. Complete Lab **`L10`**, fixing every flagged upstream bug in `free_energy()`, `compute_weight_knn()`, `LI`, and `LKI`.

---

## `08.0` Prerequisite Bridge: Matrix Calculus ($\partial\log|\boldsymbol{\Sigma}|$), Spectral Graph Theory & PGFs

### Unified Notation Bridge

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Observed data & design matrix | $\mathbf{x}_n \in \mathbb{R}^D$, $\mathbf{X} \in \mathbb{R}^{N\times D}$ | `MLMI4/1`: $\mathbf{y}_n$ (swapped!) |
| Latent vector / discrete latent | $\mathbf{z}_n \in \mathbb{R}^K$ (continuous), $z_n \in \{1,\dots,K\}$ (discrete) | `MLMI4/1`: $\mathbf{x}_n$; `MLMI1/05` & `mphil`: $s_n$; `comp0086`: $s_i$ |
| Hard assignment / soft responsibility | $r_{nk} \in \{0,1\}$ ($K$-means), $r_{nk} \in [0,1]$ (GMM EM), matrix $\mathbf{R}\in\mathbb{R}^{N\times K}$ | `mphil`: $s_{nk}$ and $q(s_n=k)$; `MLMI1/04`: $s_{n,k}$ |
| Parameters & counts | $\boldsymbol{\theta} = \{\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}_{k=1}^K$; $N$ samples, $K$ clusters/latents, $D$ dims | `comp0086`: $\mu_m, \Sigma_m, \Lambda, \Psi$; `MLMI4/1`: $\theta, \sigma$ |
| ELBO / Free Energy | $\mathcal{L}(q, \boldsymbol{\theta}) = \ln p(\mathbf{X}\mid\boldsymbol{\theta}) - D_{\mathrm{KL}}(q(\mathbf{Z})\|p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}))$ (**nats**) | `MLMI1/05`, `mphil`, `comp0086`: $\mathcal{F}(q,\theta)$ |
| Logarithms & units | $\ln(\cdot)$ (**nats**) in ML/EM/VI; $\log_2(\cdot)$ (**bits**) in RGB coding (§08.1) | Mixed `log` without base |
| Graph & Laplacian *(§08.4–§08.5 scope)* | $N$ nodes, $E$ edges, binary $\mathbf{A}$ / weighted $\mathbf{W}$, degree $\mathbf{D}=\mathrm{diag}(k_1,\dots,k_N)$, **$\mathbf{L}=\mathbf{D}-\mathbf{A}$** (or $\mathbf{D}-\mathbf{W}$) | `4F7`: $n, m, \mathcal{L}$ (reserved here for ELBO), $A$ |
| Graph spectrum & random graphs | $0=\lambda_0 \le \lambda_1 \le \dots \le \lambda_{N-1}$; Poisson mean degree $\bar{k}$; PageRank damping $\alpha_{\mathrm{PR}}\in(0,1)$; SBM prob. $\omega_{rs}$ | `4F7`: $\lambda$ for mean degree, $\alpha$ for PageRank, $w_{rs}$ in M-step |
| Transpose & norms | $\mathbf{A}^\top$, $\|\mathbf{x}\|_2$, $\mathrm{tr}(\mathbf{A})$, $|\mathbf{A}|=\det(\mathbf{A})$ | `A^T`, bare `\|x\|`, `\text{Tr}` |

> **Scope note:** In **§08.4–§08.5**, uppercase $\mathbf{W}$ denotes a symmetric non-negative graph weight/adjacency matrix (following `COMP0078` Part 2), whereas in **§08.3** $\mathbf{W}\in\mathbb{R}^{D\times K}$ denotes the factor/pPCA loading matrix (following `comp0086`). Context and dimensions are always stated explicitly.

### 1. Matrix Calculus for Symmetric Positive-Definite Covariances

Let $\boldsymbol{\Sigma}(t) \in \mathbb{R}^{D\times D}$ be a smooth family of symmetric positive-definite ($\boldsymbol{\Sigma} \succ \mathbf{0}$) matrices depending on a scalar parameter $t$ (for example, any single entry $\Sigma_{ab}$).

**Lemma 8.0.1 (Derivative of Log-Determinant — Jacobi's Formula).** For any invertible differentiable matrix $\boldsymbol{\Sigma}(t)$,
$$\frac{\partial \ln|\boldsymbol{\Sigma}|}{\partial t} = \mathrm{tr}\!\left(\boldsymbol{\Sigma}^{-1}\frac{\partial\boldsymbol{\Sigma}}{\partial t}\right), \qquad \text{and hence} \qquad \frac{\partial \ln|\boldsymbol{\Sigma}|}{\partial \boldsymbol{\Sigma}} = \boldsymbol{\Sigma}^{-\top} = \boldsymbol{\Sigma}^{-1} \;\;(\text{for symmetric }\boldsymbol{\Sigma}\succ\mathbf{0}).$$

*Proof (closing the eigenvector-derivative gap in `clust_mog.ipynb`).* Since $\boldsymbol{\Sigma}(t)$ is real symmetric and positive-definite, its eigendecomposition is $\boldsymbol{\Sigma}(t) = \sum_{d=1}^D \lambda_d(t)\,\mathbf{u}_d(t)\mathbf{u}_d(t)^\top$ with $\lambda_d(t) > 0$ and orthonormal eigenvectors $\mathbf{u}_d^\top\mathbf{u}_{d'} = \delta_{dd'}$. Differentiating $\mathbf{u}_d^\top\mathbf{u}_d = 1$ gives $2\,\mathbf{u}_d^\top\frac{\partial\mathbf{u}_d}{\partial t} = 0$, so $\mathbf{u}_d^\top\frac{\partial\mathbf{u}_d}{\partial t} = 0$. Now differentiate $\boldsymbol{\Sigma}(t)$ by the product rule:
$$\frac{\partial\boldsymbol{\Sigma}}{\partial t} = \sum_{d=1}^D \left[\frac{\partial\lambda_d}{\partial t}\mathbf{u}_d\mathbf{u}_d^\top + \lambda_d\frac{\partial\mathbf{u}_d}{\partial t}\mathbf{u}_d^\top + \lambda_d\mathbf{u}_d\frac{\partial\mathbf{u}_d^\top}{\partial t}\right].$$
Left-multiplying by $\boldsymbol{\Sigma}^{-1} = \sum_{c=1}^D \lambda_c^{-1}\mathbf{u}_c\mathbf{u}_c^\top$ and taking the trace via cyclic invariance ($\mathrm{tr}(\mathbf{a}\mathbf{b}^\top)=\mathbf{b}^\top\mathbf{a}$):
$$\mathrm{tr}\!\left(\boldsymbol{\Sigma}^{-1}\frac{\partial\boldsymbol{\Sigma}}{\partial t}\right) = \sum_{d=1}^D \left[\frac{1}{\lambda_d}\frac{\partial\lambda_d}{\partial t}\underbrace{(\mathbf{u}_d^\top\mathbf{u}_d)}_{1} + \underbrace{\mathbf{u}_d^\top\frac{\partial\mathbf{u}_d}{\partial t}}_{0} + \underbrace{\frac{\partial\mathbf{u}_d^\top}{\partial t}\mathbf{u}_d}_{0}\right] = \sum_{d=1}^D \frac{1}{\lambda_d}\frac{\partial\lambda_d}{\partial t} = \frac{\partial}{\partial t}\sum_{d=1}^D \ln\lambda_d = \frac{\partial\ln|\boldsymbol{\Sigma}|}{\partial t}.$$
Setting $t = \Sigma_{ab}$ gives $\frac{\partial\boldsymbol{\Sigma}}{\partial\Sigma_{ab}} = \mathbf{e}_a\mathbf{e}_b^\top$, so $\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\mathbf{e}_a\mathbf{e}_b^\top) = (\boldsymbol{\Sigma}^{-1})_{ba} = (\boldsymbol{\Sigma}^{-\top})_{ab}$. (Note: strictly accounting for symmetry $\Sigma_{ab}=\Sigma_{ba}$ yields $2(\boldsymbol{\Sigma}^{-1})_{ab}$ off-diagonal, which leaves stationary points $\nabla_{\boldsymbol{\Sigma}}\mathcal{L}=\mathbf{0}$ unchanged; see the "Watch Out!" box in §08.Q.) $\square$

**Lemma 8.0.2 (Derivative of Matrix Inverse & Quadratic Trace).** For invertible $\boldsymbol{\Sigma}(t)$ and constant matrix $\mathbf{M}\in\mathbb{R}^{D\times D}$:
$$\frac{\partial\boldsymbol{\Sigma}^{-1}}{\partial t} = -\boldsymbol{\Sigma}^{-1}\frac{\partial\boldsymbol{\Sigma}}{\partial t}\boldsymbol{\Sigma}^{-1}, \qquad \frac{\partial}{\partial\boldsymbol{\Sigma}}\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\mathbf{M}) = -\boldsymbol{\Sigma}^{-\top}\mathbf{M}^\top\boldsymbol{\Sigma}^{-\top}.$$

*Proof.* Differentiate $\boldsymbol{\Sigma}\boldsymbol{\Sigma}^{-1} = \mathbf{I}_D$: $\frac{\partial\boldsymbol{\Sigma}}{\partial t}\boldsymbol{\Sigma}^{-1} + \boldsymbol{\Sigma}\frac{\partial\boldsymbol{\Sigma}^{-1}}{\partial t} = \mathbf{0}$. Left-multiply by $\boldsymbol{\Sigma}^{-1}$ to obtain the first identity. For the second, use linearity and cyclicity of trace with $t = \Sigma_{ab}$:
$$\frac{\partial}{\partial\Sigma_{ab}}\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\mathbf{M}) = \mathrm{tr}\!\left(-\boldsymbol{\Sigma}^{-1}\mathbf{e}_a\mathbf{e}_b^\top\boldsymbol{\Sigma}^{-1}\mathbf{M}\right) = -\mathbf{e}_b^\top\boldsymbol{\Sigma}^{-1}\mathbf{M}\boldsymbol{\Sigma}^{-1}\mathbf{e}_a = -\left(\boldsymbol{\Sigma}^{-1}\mathbf{M}\boldsymbol{\Sigma}^{-1}\right)_{ba} = -\left(\boldsymbol{\Sigma}^{-\top}\mathbf{M}^\top\boldsymbol{\Sigma}^{-\top}\right)_{ab}.$$
When both $\boldsymbol{\Sigma}$ and $\mathbf{M}$ are symmetric, this simplifies to $-\boldsymbol{\Sigma}^{-1}\mathbf{M}\boldsymbol{\Sigma}^{-1}$. $\square$

### 2. Lagrange Multipliers & Functional Derivatives

For a functional $\mathcal{J}[q] = \int \phi(q(\mathbf{z}), \mathbf{z})\,d\mathbf{z}$ defined over smooth densities $q(\mathbf{z})$, the **first** and **second functional (variational) derivatives** are defined by expanding $\mathcal{J}[q + \varepsilon\eta]$ for any smooth perturbation $\eta(\mathbf{z})$:
$$\mathcal{J}[q + \varepsilon\eta] = \mathcal{J}[q] + \varepsilon \int \frac{\delta \mathcal{J}}{\delta q(\mathbf{z})}\,\eta(\mathbf{z})\,d\mathbf{z} + \frac{\varepsilon^2}{2}\int \frac{\delta^2 \mathcal{J}}{\delta q(\mathbf{z})^2}\,\eta(\mathbf{z})^2\,d\mathbf{z} + \mathcal{O}(\varepsilon^3).$$
For a pointwise integrand $\phi(q(\mathbf{z}), \mathbf{z})$, these reduce to ordinary partial derivatives with respect to the value $q$: $\frac{\delta\mathcal{J}}{\delta q(\mathbf{z})} = \frac{\partial\phi}{\partial q}(q(\mathbf{z}),\mathbf{z})$ and $\frac{\delta^2\mathcal{J}}{\delta q(\mathbf{z})^2} = \frac{\partial^2\phi}{\partial q^2}(q(\mathbf{z}),\mathbf{z})$. Subject to $\int q(\mathbf{z})\,d\mathbf{z} = 1$, stationarity requires $\frac{\delta}{\delta q(\mathbf{z})}\bigl(\mathcal{J}[q] + \lambda(1 - \int q\,d\mathbf{z})\bigr) = 0$.

### 3. Spectral Graph Theory Essentials

Let $G = (V, E)$ be an undirected weighted graph with $N = |V|$ vertices, symmetric non-negative weight matrix $\mathbf{W}\in\mathbb{R}^{N\times N}$ ($W_{ii}=0$, $W_{ij}=W_{ji}\ge 0$), and diagonal degree matrix $\mathbf{D} = \mathrm{diag}(k_1,\dots,k_N)$ where $k_i = \sum_{j=1}^N W_{ij}$. The **unnormalized graph Laplacian** is $\mathbf{L} = \mathbf{D} - \mathbf{W}$. For any node signal $\mathbf{v} \in \mathbb{R}^N$:
$$\mathbf{v}^\top\mathbf{L}\mathbf{v} = \sum_{i=1}^N k_i v_i^2 - \sum_{i,j=1}^N W_{ij} v_i v_j = \frac{1}{2}\sum_{i,j=1}^N W_{ij}(v_i^2 - 2v_i v_j + v_j^2) = \frac{1}{2}\sum_{i,j=1}^N W_{ij}(v_i - v_j)^2 \ge 0.$$
Thus $\mathbf{L}$ is symmetric positive semi-definite ($\mathbf{L} \succeq \mathbf{0}$) with real eigenvalues $0 = \lambda_0 \le \lambda_1 \le \dots \le \lambda_{N-1}$ and orthonormal eigenvectors $\mathbf{u}_0, \dots, \mathbf{u}_{N-1}$. Note the factor $\frac{1}{2}$ when summing over all ordered pairs $(i,j)$ (equivalently $\sum_{\{i,j\}\in E} W_{ij}(v_i-v_j)^2$ over unordered edges). By the **Courant–Fischer min–max theorem**, if $G$ is connected ($\mathbf{u}_0 = \frac{1}{\sqrt{N}}\mathbf{1}_N$), the second smallest eigenvalue (**algebraic connectivity** / Fiedler value) satisfies
$$\lambda_1 = \min_{\mathbf{v}\perp\mathbf{1}_N,\;\|\mathbf{v}\|_2=1} \mathbf{v}^\top\mathbf{L}\mathbf{v}.$$

### 4. Probability Generating Functions (PGFs)

For a non-negative integer random variable $K$ with PMF $p_k = P(K=k)$ ($k=0,1,2,\dots$), its **PGF** is $g_p(z) = \mathbb{E}[z^K] = \sum_{k=0}^\infty p_k z^k$ for $|z|\le 1$. Essential properties:
1. Normalization: $g_p(1) = \sum_k p_k = 1$.
2. Mean: $g_p'(1) = \sum_k k p_k = \mathbb{E}[K]$.
3. Second factorial moment: $g_p''(1) = \sum_k k(k-1)p_k = \mathbb{E}[K^2] - \mathbb{E}[K]$.
4. Convexity on $[0,1]$: $g_p'(z) \ge 0$ and $g_p''(z) \ge 0$ for all $z\in[0,1]$.

### Worked Example 8.0 *(Matrix Calculus & Laplacian Quadratic Form)*
1. Let $\boldsymbol{\Sigma}(t) = \begin{pmatrix} 2+t & 1 \\ 1 & 3+2t \end{pmatrix}$. At $t=0$: $|\boldsymbol{\Sigma}(0)| = 6 - 1 = 5$, $\boldsymbol{\Sigma}(0)^{-1} = \frac{1}{5}\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix} = \begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix}$, and $\frac{d\boldsymbol{\Sigma}}{dt} = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix}$.
   - **Jacobi's formula:** $\frac{d}{dt}\ln|\boldsymbol{\Sigma}|\big|_{t=0} = \mathrm{tr}\!\left(\begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix}\right) = 0.6 + 0.8 = 1.400000$ ($= 7/5$). Direct check: $|\boldsymbol{\Sigma}(t)| = (2+t)(3+2t) - 1 = 5 + 7t + 2t^2$, so $\frac{7+4t}{5+7t+2t^2}\big|_{t=0} = \frac{7}{5}$.
   - **Inverse derivative:** $\frac{d\boldsymbol{\Sigma}^{-1}}{dt}\big|_{t=0} = -\begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix}\begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix} = \begin{pmatrix} -0.44 & 0.28 \\ 0.28 & -0.36 \end{pmatrix}$.
   - Central finite differences at $h = 10^{-7}$ agree to $< 10^{-7}$.
2. For a 3-node weighted path $1 \overset{2}{\text{—}} 2 \overset{1}{\text{—}} 3$, $\mathbf{L} = \begin{pmatrix} 2 & -2 & 0 \\ -2 & 3 & -1 \\ 0 & -1 & 1 \end{pmatrix}$. For $\mathbf{v} = (1, 0, -2)^\top$, $\mathbf{L}\mathbf{v} = (2, 0, -2)^\top$ and $\mathbf{v}^\top\mathbf{L}\mathbf{v} = 2 + 0 + 4 = 6.000000$. Edge-sum check: $2(1-0)^2 + 1(0-(-2))^2 = 2 + 4 = 6.000000$.

---

## `08.1` $K$-Means Coordinate Descent, Lyapunov Proof, $K$-Means++ & Color Quantization

### 1. Problem Formulation & Coordinate-Descent Derivation

Given unlabeled points $\{\mathbf{x}_n\}_{n=1}^N \subset \mathbb{R}^D$ and a chosen cluster count $K \in \{1,\dots,N\}$, introduce a **1-of-$K$ binary assignment matrix** $\mathbf{R} \in \{0,1\}^{N\times K}$ satisfying $\sum_{k=1}^K r_{nk} = 1$ for every $n$, and cluster centroids $\{\boldsymbol{\mu}_k\}_{k=1}^K \subset \mathbb{R}^D$. $K$-means minimizes the **within-cluster sum-of-squares distortion**:
$$\mathcal{C}(\mathbf{R}, \{\boldsymbol{\mu}_k\}) = \sum_{n=1}^N \sum_{k=1}^K r_{nk}\,\|\mathbf{x}_n - \boldsymbol{\mu}_k\|_2^2.$$
Because jointly optimizing discrete $\mathbf{R}$ and continuous $\{\boldsymbol{\mu}_k\}$ is **NP-hard**, Lloyd's $K$-means algorithm performs alternating **coordinate descent**:

1. **Assignment step (fix $\{\boldsymbol{\mu}_k\}$, minimize over $\mathbf{R}$):** The sum decouples across $n$. For each point $\mathbf{x}_n$, putting $r_{nk}=1$ at the nearest centroid uniquely minimizes its contribution (breaking ties deterministically, e.g., smallest index $k$):
   $$r_{nk}^{(t)} = \begin{cases} 1 & \text{if } k = \arg\min_{j \in \{1,\dots,K\}} \|\mathbf{x}_n - \boldsymbol{\mu}_j^{(t-1)}\|_2^2, \\ 0 & \text{otherwise.} \end{cases}$$
2. **Update step (fix $\mathbf{R}^{(t)}$, minimize over $\{\boldsymbol{\mu}_k\}$):** Differentiating with respect to $\boldsymbol{\mu}_k$ yields
   $$\nabla_{\boldsymbol{\mu}_k}\mathcal{C} = 2\sum_{n=1}^N r_{nk}^{(t)}(\boldsymbol{\mu}_k - \mathbf{x}_n) = \mathbf{0} \;\Longrightarrow\; \boldsymbol{\mu}_k^{(t)} = \frac{1}{N_k^{(t)}}\sum_{n=1}^N r_{nk}^{(t)}\mathbf{x}_n, \qquad N_k^{(t)} = \sum_{n=1}^N r_{nk}^{(t)}.$$
   Since the Hessian $\nabla_{\boldsymbol{\mu}_k}^2\mathcal{C} = 2 N_k^{(t)}\mathbf{I}_D \succ \mathbf{0}$ whenever $N_k^{(t)} \ge 1$, this is the unique global minimizer for fixed $\mathbf{R}^{(t)}$. *(If $N_k^{(t)} = 0$, the empty cluster leaves $\boldsymbol{\mu}_k$ unconstrained; standard remediation re-seeds it to the data point farthest from its assigned centroid or keeps $\boldsymbol{\mu}_k^{(t-1)}$.)*
3. **Termination:** Stop when $\mathbf{R}^{(t)} = \mathbf{R}^{(t-1)}$.

### 2. Lyapunov Convergence Proof

**Theorem 8.1.1 (Finite Convergence of $K$-Means).** Lloyd's $K$-means algorithm with deterministic tie-breaking monotonically decreases $\mathcal{C}$ and terminates in finitely many iterations.

*Proof.* At iteration $t$, the assignment step chooses the globally optimal $\mathbf{R}^{(t)}$ for fixed $\{\boldsymbol{\mu}_k^{(t-1)}\}$, and the update step chooses the globally optimal $\{\boldsymbol{\mu}_k^{(t)}\}$ for fixed $\mathbf{R}^{(t)}$. Therefore:
$$\mathcal{C}(\mathbf{R}^{(t)}, \{\boldsymbol{\mu}_k^{(t)}\}) \le \mathcal{C}(\mathbf{R}^{(t)}, \{\boldsymbol{\mu}_k^{(t-1)}\}) \le \mathcal{C}(\mathbf{R}^{(t-1)}, \{\boldsymbol{\mu}_k^{(t-1)}\}).$$
Furthermore, $\mathcal{C} \ge 0$ is bounded below. Because each partition $\mathbf{R}$ uniquely determines its optimal centroids $\{\boldsymbol{\mu}_k(\mathbf{R})\}$, the objective is a **discrete Lyapunov function** on the finite set of $K^N$ possible assignments (in fact at most $S(N,K)$ distinct non-empty partitions, where $S(N,K)$ is the Stirling number of the second kind). If an iteration changes $\mathbf{R}^{(t)} \ne \mathbf{R}^{(t-1)}$ with a strictly lower cost, no partition can ever be revisited, forcing termination in finitely many steps at a local minimum (coordinate-wise optimum). $\square$

### 3. $K$-Means++ Seeding (`E-P0-13` Fix)

Poor random initialization traps $K$-means in arbitrarily bad local minima. **$K$-means++** (Arthur & Vassilvitskii, 2007) spreads initial centroids sequentially:
1. Choose the first centroid $\boldsymbol{\mu}_1$ uniformly at random from $\{\mathbf{x}_1,\dots,\mathbf{x}_N\}$.
2. Let $\mathcal{M}$ be the set of centroids chosen so far. For each $\mathbf{x}_i \in \{\mathbf{x}_1,\dots,\mathbf{x}_N\}$, compute its **shortest Euclidean distance** to $\mathcal{M}$: $D(\mathbf{x}_i) = \min_{\boldsymbol{\mu}\in\mathcal{M}} \|\mathbf{x}_i - \boldsymbol{\mu}\|_2$.
3. Sample the next centroid $\boldsymbol{\mu}_{|\mathcal{M}|+1} = \mathbf{x}_i$ with probability proportional to the **squared** distance:
   $$P(\mathbf{x}_i) = \frac{D(\mathbf{x}_i)^2}{\sum_{j=1}^N D(\mathbf{x}_j)^2}.$$
4. Repeat Steps 2–3 until $|\mathcal{M}| = K$, then run standard $K$-means.

> **Source correction (`E-P0-13`):** `MLMI/MLMI1/04_Clustering.ipynb` Cell 3 states sampling probability proportional to $d(\mathcal{M}, \mathbf{x}_i)$ without squaring. The true $K$-means++ weighting is $D(\mathbf{x}_i)^2$ ($D^2$-weighting), which yields the celebrated expected approximation guarantee:
> $$\mathbb{E}[\mathcal{C}] \le 8(\ln K + 2)\,\mathcal{C}_{\mathrm{opt}}.$$

### 4. Lossy Image Compression (RGB Color Quantization)

Treating an $H\times W$ RGB image as $N = HW$ points in $\{0,\dots,255\}^3 \subset \mathbb{R}^3$ (24 bits per pixel: 8 bits per channel), raw storage requires $B_{\mathrm{raw}} = 24N$ bits. Encoding each pixel by its nearest cluster index $k \in \{1,\dots,K\}$ and storing the $K$-entry RGB palette requires:
- **Information-theoretic (entropy-coded index lower bound):** $B_{\mathrm{cont}} = 24K + N\log_2 K$ bits *(correcting `clustering_k_means_images.ipynb` C1, which drops $N$ and writes $24K + \log_2 K$ in prose)*.
- **Fixed-width binary index encoding:** $B_{\mathrm{fixed}} = 24K + N\lceil\log_2 K\rceil$ bits.

Compression ratio is $B / B_{\mathrm{raw}}$. Note that color-space $K$-means clusters purely in intensity/RGB space and ignores spatial $(x,y)$ coordinates: multi-colored objects get fractured across clusters, making $K$-means unreliable as a standalone image segmenter (only useful as a preprocessing step).

### 5. Anisotropic-Cluster Pathology & Hard-Assignment Limit

Because $\|\mathbf{x}_n - \boldsymbol{\mu}_k\|_2^2$ weights all feature directions equally (inducing **isotropic Voronoi-cell** boundaries = perpendicular bisectors), $K$-means splits elongated clusters whenever a neighboring spherical cluster is closer in Euclidean distance to the elongated cluster's tails (as in `clustering_datagen_pathology.py`, where $\boldsymbol{\Sigma}_1 = \mathrm{diag}(10, 0.1)$ sits between spherical blobs $\boldsymbol{\Sigma}_0 = \boldsymbol{\Sigma}_2 = \mathrm{diag}(0.2, 0.2)$). Replacing fixed Euclidean distance with a single global metric fails if clusters elongate in *different* directions. Furthermore, hard binary assignments $r_{nk}\in\{0,1\}$ discard assignment uncertainty. Both flaws motivate **Mixture of Gaussians (GMM)** with per-cluster full covariances $\boldsymbol{\Sigma}_k$ and soft posterior responsibilities $r_{nk} \in [0,1]$ (§08.2).

### Worked Example 8.1 *($K$-Means, $K$-Means++ & Full-HD RGB Compression)*
1. **Lloyd's iterations:** Take 6 points in $\mathbb{R}^2$: $\mathbf{x}_1=(0,0),\,\mathbf{x}_2=(1,0),\,\mathbf{x}_3=(0,1),\,\mathbf{x}_4=(4,3),\,\mathbf{x}_5=(5,3),\,\mathbf{x}_6=(4,4)$, $K=2$, poor initialization $\boldsymbol{\mu}_1^{(0)}=(0,0),\,\boldsymbol{\mu}_2^{(0)}=(1,0)$:
   - *Iter 0:* $\mathbf{s}=[0,1,0,1,1,1]$, $\mathcal{C}_{\mathrm{assign}} = 0+0+1+18+25+25 = 69.000000$. Update: $\boldsymbol{\mu}_1=(0,0.5)$, $\boldsymbol{\mu}_2=(3.5,2.5)$, $\mathcal{C}_{\mathrm{update}} = 18.500000$.
   - *Iter 1:* $\mathbf{s}=[0,0,0,1,1,1]$, $\mathcal{C}_{\mathrm{assign}} = 7.250000$. Update: $\boldsymbol{\mu}_1=(\tfrac{1}{3},\tfrac{1}{3})$, $\boldsymbol{\mu}_2=(4\tfrac{1}{3},3\tfrac{1}{3})$, $\mathcal{C}_{\mathrm{update}} = 2.666667$.
   - *Iter 2:* $\mathbf{s}=[0,0,0,1,1,1]$ unchanged $\implies$ **converged** ($\mathcal{C}: 69.0 \to 18.5 \to 7.25 \to 2.666667$).
2. **$K$-means++ seeding:** Given $\boldsymbol{\mu}_1 = \mathbf{x}_1 = (0,0)$, squared distances are $D^2 = [0, 1, 1, 25, 34, 32]$ ($\sum D^2 = 93$). Correct $D^2$-probabilities are $[0,\,0.010753,\,0.010753,\,0.268817,\,0.365591,\,0.344086]$ (vs. erroneous linear-$D$ probabilities $[0,\,0.054090,\,0.054090,\,0.270449,\,0.315394,\,0.305978]$, which give $5\times$ too much mass to nearby points $\mathbf{x}_2,\mathbf{x}_3$).
3. **1080p RGB quantization:** $N = 1920\times 1080 = 2{,}073{,}600$, $B_{\mathrm{raw}} = 24N = 49{,}766{,}400$ bits:
   - $K=2$: $B_{\mathrm{cont}} = 2{,}073{,}648$ bits ($4.1668\%$; `clustering_k_means_images.ipynb` truncates to $4.16\%$); $B_{\mathrm{fixed}} = 2{,}073{,}648$ bits ($4.1668\%$, 1 bit/px).
   - $K=5$: $B_{\mathrm{cont}} = 4{,}814{,}870.10$ bits ($9.6749\%$); $B_{\mathrm{fixed}} = 6{,}220{,}920$ bits ($12.5002\%$, 3 bits/px).
   - $K=20$: $B_{\mathrm{cont}} = 8{,}962{,}430.10$ bits ($18.0090\%$); $B_{\mathrm{fixed}} = 10{,}368{,}480$ bits ($20.8343\%$, 5 bits/px).

---

## `08.2` Multivariate GMMs, Calculus-of-Variations KL Proof, Free-Energy EM & Exact M-Step

### 1. Multivariate Gaussian Mixture Model (GMM)

Each observation $\mathbf{x}_n \in \mathbb{R}^D$ is paired with a latent categorical variable $z_n \in \{1,\dots,K\}$ (written equivalently as 1-of-$K$ vector $\mathbf{z}_n$). The generative process is:
$$P(z_n = k \mid \boldsymbol{\theta}) = \pi_k, \qquad p(\mathbf{x}_n \mid z_n = k, \boldsymbol{\theta}) = \mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) = \frac{1}{(2\pi)^{D/2}|\boldsymbol{\Sigma}_k|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}_n - \boldsymbol{\mu}_k)^\top\boldsymbol{\Sigma}_k^{-1}(\mathbf{x}_n - \boldsymbol{\mu}_k)\right),$$
with parameters $\boldsymbol{\theta} = \{\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k\}_{k=1}^K$ satisfying $\pi_k \ge 0$, $\sum_{k=1}^K \pi_k = 1$, and $\boldsymbol{\Sigma}_k \succ \mathbf{0}$. Marginalizing the latent assignments yields the observed-data log-likelihood (in **nats**):
$$\ell(\boldsymbol{\theta}) = \ln p(\mathbf{X} \mid \boldsymbol{\theta}) = \sum_{n=1}^N \ln\!\left(\sum_{k=1}^K \pi_k\,\mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)\right).$$
Because a **log-of-sum** couples all parameters inside the logarithm, setting $\nabla_{\boldsymbol{\theta}}\ell(\boldsymbol{\theta}) = \mathbf{0}$ has no closed-form solution. Two structural properties also govern optimization:
- **Label-permutation non-identifiability:** Any of the $K!$ permutations of component indices produces an identical marginal density and log-likelihood, yielding at least $K!$ equivalent maxima (plus genuinely suboptimal local maxima).
- **Singularity pathology:** If a single component collapses onto one data point ($\boldsymbol{\mu}_k = \mathbf{x}_n$) with variance $\sigma_k^2 \to 0^+$ while the remaining $K-1$ components fit the other $N-1$ points, the component density $\propto \sigma_k^{-D} \to +\infty$, sending $\ell(\boldsymbol{\theta}) \to +\infty$. Unconstrained MLE for GMMs is therefore unbounded above; remedies include covariance regularization ($\boldsymbol{\Sigma}_k + \varepsilon\mathbf{I}_D$), parameter tying, or Bayesian/MAP priors (§08.2.5).

### 2. Gibbs' Inequality ($D_{\mathrm{KL}}(q\|p) \ge 0$) via Calculus of Variations (`E-P0-07` Fix)

Define the Kullback–Leibler divergence (in **nats**) from $p$ to $q$:
$$D_{\mathrm{KL}}(q \| p) = \int q(\mathbf{z})\ln\frac{q(\mathbf{z})}{p(\mathbf{z})}\,d\mathbf{z} = -\int q(\mathbf{z})\ln\frac{p(\mathbf{z})}{q(\mathbf{z})}\,d\mathbf{z},$$
with the integral replaced by a sum $\sum_{\mathbf{z}}$ for discrete distributions (and convention $0\ln 0 = 0$).

**Theorem 8.2.1 (Gibbs' Inequality).** For any two probability distributions $q, p$ with $\mathrm{supp}(q)\subseteq\mathrm{supp}(p)$, $D_{\mathrm{KL}}(q\|p) \ge 0$, with equality if and only if $q = p$ (almost everywhere).

*Proof (Continuous, Calculus of Variations).* Form the Lagrangian enforcing $\int q(\mathbf{z})\,d\mathbf{z} = 1$:
$$\mathcal{J}[q, \lambda] = \int \bigl[q(\mathbf{z})\ln q(\mathbf{z}) - q(\mathbf{z})\ln p(\mathbf{z})\bigr]\,d\mathbf{z} + \lambda\!\left(1 - \int q(\mathbf{z})\,d\mathbf{z}\right).$$
Take the first functional derivative and set it to zero:
$$\frac{\delta\mathcal{J}}{\delta q(\mathbf{z})} = \ln q(\mathbf{z}) + 1 - \ln p(\mathbf{z}) - \lambda = 0 \;\Longrightarrow\; q(\mathbf{z}) = p(\mathbf{z})\,e^{\lambda - 1}.$$
Enforcing normalization gives $1 = e^{\lambda-1}\int p(\mathbf{z})\,d\mathbf{z} = e^{\lambda-1}$, so $\lambda = 1$ and the unique stationary point is $q(\mathbf{z}) = p(\mathbf{z})$, where $D_{\mathrm{KL}}(p\|p) = \int p(\mathbf{z})\ln 1\,d\mathbf{z} = 0$. Now compute the second functional derivative (for any admissible perturbation $\eta$ with $\int \eta\,d\mathbf{z}=0$):
$$\frac{\delta^2\mathcal{J}}{\delta q(\mathbf{z})^2} = \frac{1}{q(\mathbf{z})} > 0 \quad (\forall\,\mathbf{z}\text{ with }q(\mathbf{z})>0).$$
Because the second variation $\int \frac{\eta(\mathbf{z})^2}{q(\mathbf{z})}\,d\mathbf{z} > 0$ for every non-zero $\eta$, the functional is **strictly convex** in $q$, so the unique stationary point $q = p$ is a **strict global minimum** — *correcting `clust_mog.ipynb` C4, which erroneously concludes "maximum" from positive second derivative* (`E-P0-07`).

*Discrete counterpart (`comp0086` p. 130):* Replace $\int$ with $\sum_i$ and functional derivatives with $\frac{\partial\mathcal{J}}{\partial q_i} = \ln(q_i/p_i) + 1 - \lambda = 0$ and diagonal positive-definite Hessian $\frac{\partial^2\mathcal{J}}{\partial q_i\partial q_j} = \frac{\delta_{ij}}{q_i} > 0$. $\square$

### 3. Variational Free Energy (ELBO) Formulation of EM

For any distribution $q(\mathbf{Z})$ over the latent variables $\mathbf{Z} = (z_1,\dots,z_N)$ with $\mathrm{supp}(q)\subseteq\mathrm{supp}(p(\cdot\mid\mathbf{X},\boldsymbol{\theta}))$, expand the **Evidence Lower Bound (ELBO)** / Free Energy:
$$\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q\!\left[\ln p(\mathbf{X}, \mathbf{Z}\mid\boldsymbol{\theta})\right] - \mathbb{E}_q\!\left[\ln q(\mathbf{Z})\right] = \mathbb{E}_q\!\left[\ln p(\mathbf{X}, \mathbf{Z}\mid\boldsymbol{\theta})\right] + H(q).$$
Substituting $p(\mathbf{X}, \mathbf{Z}\mid\boldsymbol{\theta}) = p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta})\,p(\mathbf{X}\mid\boldsymbol{\theta})$ and using $\mathbb{E}_q[\ln p(\mathbf{X}\mid\boldsymbol{\theta})] = \ln p(\mathbf{X}\mid\boldsymbol{\theta})$ yields the exact identity:
$$\ell(\boldsymbol{\theta}) = \ln p(\mathbf{X}\mid\boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\!\left(q(\mathbf{Z}) \,\|\, p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta})\right).$$
By Theorem 8.2.1, $D_{\mathrm{KL}} \ge 0$, so $\mathcal{L}(q, \boldsymbol{\theta}) \le \ell(\boldsymbol{\theta})$ with equality iff $q(\mathbf{Z}) = p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta})$. EM performs **coordinate ascent on $\mathcal{L}(q,\boldsymbol{\theta})$**:

- **E-step (fix $\boldsymbol{\theta}^{(t-1)}$, maximize $\mathcal{L}$ over $q$):** Equivalently minimize $D_{\mathrm{KL}}(q\|p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^{(t-1)}))$, giving
  $$q^{(t)}(\mathbf{Z}) = p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^{(t-1)}), \qquad \mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t-1)}) = \ell(\boldsymbol{\theta}^{(t-1)}).$$
- **M-step (fix $q^{(t)}$, maximize $\mathcal{L}$ over $\boldsymbol{\theta}$):** Since $H(q^{(t)})$ is independent of $\boldsymbol{\theta}$, maximize the **expected complete-data log-likelihood** $\mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^{(t-1)}) = \mathbb{E}_{q^{(t)}}[\ln p(\mathbf{X},\mathbf{Z}\mid\boldsymbol{\theta})]$:
  $$\boldsymbol{\theta}^{(t)} = \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^{(t-1)}).$$

**Theorem 8.2.2 (Monotonicity & Generalized EM).** Every EM iteration satisfies
$$\ell(\boldsymbol{\theta}^{(t-1)}) \overset{\text{E-step}}{=} \mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t-1)}) \overset{\text{M-step}}{\le} \mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) \overset{\text{ELBO}}{\le} \ell(\boldsymbol{\theta}^{(t)}).$$
The proof still holds if the M-step merely *increases* $\mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^{(t-1)})$ rather than globally maximizing it (**Generalized EM / GEM**).

**Theorem 8.2.3 (Fixed Points Are Stationary Points — Fisher's Identity).** Suppose $p(\mathbf{X},\mathbf{Z}\mid\boldsymbol{\theta})$ is differentiable in $\boldsymbol{\theta}$ and $\boldsymbol{\theta}^\star$ is an interior fixed point of EM, so $\nabla_{\boldsymbol{\theta}}\mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^\star)\big|_{\boldsymbol{\theta}^\star} = \mathbf{0}$. Then $\nabla_{\boldsymbol{\theta}}\ell(\boldsymbol{\theta}^\star) = \mathbf{0}$.

*Proof.* Write $\ell(\boldsymbol{\theta}) = \mathbb{E}_{q^\star}[\ln p(\mathbf{X},\mathbf{Z}\mid\boldsymbol{\theta})] - \mathbb{E}_{q^\star}[\ln p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta})]$ with $q^\star = p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^\star)$ held fixed. Differentiating with respect to $\boldsymbol{\theta}$ at $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$:
$$\nabla_{\boldsymbol{\theta}}\ell(\boldsymbol{\theta}^\star) = \nabla_{\boldsymbol{\theta}}\mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^\star)\big|_{\boldsymbol{\theta}^\star} - \underbrace{\int p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^\star)\,\frac{\nabla_{\boldsymbol{\theta}} p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^\star)}{p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^\star)}\,d\mathbf{Z}}_{=\;\nabla_{\boldsymbol{\theta}}\int p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta})\,d\mathbf{Z}\;=\;\nabla_{\boldsymbol{\theta}}(1)\;=\;\mathbf{0}} = \nabla_{\boldsymbol{\theta}}\mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^\star)\big|_{\boldsymbol{\theta}^\star} = \mathbf{0}. \quad\square$$

*(Correction to `comp0086` slide p. 132:)* Differentiating $\ell(\boldsymbol{\theta}) = \mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^\star) - \mathbb{E}_{q^\star}[\ln p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta})]$ a *second* time gives the **Louis missing-information identity**:
$$\nabla_{\boldsymbol{\theta}}^2\ell(\boldsymbol{\theta}^\star) = \underbrace{\nabla_{\boldsymbol{\theta}}^2\mathcal{Q}(\boldsymbol{\theta}\mid\boldsymbol{\theta}^\star)\big|_{\boldsymbol{\theta}^\star}}_{-\mathbf{I}_{\mathrm{comp}}\;\preceq\;\mathbf{0}} + \underbrace{\bigl(-\mathbb{E}_{q^\star}[\nabla_{\boldsymbol{\theta}}^2\ln p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^\star)]\bigr)}_{+\mathbf{I}_{\mathrm{miss}}\;\succeq\;\mathbf{0}}.$$
Because **adding** $\mathbf{I}_{\mathrm{miss}}\succeq\mathbf{0}$ to a negative-definite matrix can flip an eigenvalue positive, the slide claim that $\nabla^2\mathcal{Q}\prec 0 \implies \nabla^2\ell \prec 0$ is **false in general** (EM can converge to a saddle point of $\ell$!). What *does* hold (Neal & Hinton, 1998) is that if $(q^\star, \boldsymbol{\theta}^\star)$ is a **joint** local maximum of $\mathcal{L}(q, \boldsymbol{\theta})$, then $\boldsymbol{\theta}^\star$ is guaranteed to be a local maximum of $\ell(\boldsymbol{\theta})$ (since $\ell(\boldsymbol{\theta}) = \max_q \mathcal{L}(q,\boldsymbol{\theta})$ near $\boldsymbol{\theta}^\star$, and a slight move $\boldsymbol{\theta}$ gives $\ell(\boldsymbol{\theta}) = \mathcal{L}(q(\boldsymbol{\theta}),\boldsymbol{\theta}) \le \mathcal{L}(q^\star,\boldsymbol{\theta}^\star) = \ell(\boldsymbol{\theta}^\star)$).

### 4. Exact Multivariate GMM E-Step, M-Step & Zero-Variance Limit

For i.i.d. observations, $p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}) = \prod_{n=1}^N p(z_n\mid\mathbf{x}_n,\boldsymbol{\theta})$ factorizes across data points.

**E-step (Responsibilities).** Define the unnormalized joint density $u_{nk} = \pi_k\,\mathcal{N}(\mathbf{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)$. Then
$$r_{nk} = q(z_n = k) = \frac{u_{nk}}{\sum_{j=1}^K u_{nj}}, \qquad \text{computed in log-space as } \ln r_{nk} = \ln u_{nk} - \operatorname{logsumexp}_{j=1}^K(\ln u_{nj}).$$
Notice that the exact multivariate normalizer is $(2\pi)^{-D/2}|\boldsymbol{\Sigma}_k|^{-1/2}$ — *not* $(2\pi |\boldsymbol{\Sigma}_k|)^{-1/2}$ or $(2\pi |\boldsymbol{\Sigma}_k|)^{-1}$ (fixing `E-P0-07`).

**M-step.** Dropping constants independent of $\boldsymbol{\theta}$, the expected complete-data log-likelihood is
$$\mathcal{Q}(\boldsymbol{\theta}) = \sum_{n=1}^N \sum_{k=1}^K r_{nk}\left[\ln\pi_k - \frac{D}{2}\ln(2\pi) - \frac{1}{2}\ln|\boldsymbol{\Sigma}_k| - \frac{1}{2}(\mathbf{x}_n - \boldsymbol{\mu}_k)^\top\boldsymbol{\Sigma}_k^{-1}(\mathbf{x}_n - \boldsymbol{\mu}_k)\right].$$
Let $N_k = \sum_{n=1}^N r_{nk}$ be the effective count assigned to component $k$ ($\sum_{k=1}^K N_k = N$).
1. **Mixing weights $\pi_k$:** Form $\mathcal{Q} + \lambda\bigl(1 - \sum_{k=1}^K \pi_k\bigr)$. Setting $\frac{\partial}{\partial\pi_j} = \frac{N_j}{\pi_j} - \lambda = 0$ gives $\lambda\pi_j = N_j$. Summing over $j=1,\dots,K$ yields $\lambda = \sum_j N_j = N$, hence
   $$\pi_j^{\mathrm{new}} = \frac{N_j}{N}.$$
2. **Means $\boldsymbol{\mu}_k$:** Using $\nabla_{\boldsymbol{\mu}}\bigl[-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\bigr] = \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})$,
   $$\nabla_{\boldsymbol{\mu}_j}\mathcal{Q} = \boldsymbol{\Sigma}_j^{-1}\sum_{n=1}^N r_{nj}(\mathbf{x}_n - \boldsymbol{\mu}_j) = \mathbf{0} \;\Longrightarrow\; \boldsymbol{\mu}_j^{\mathrm{new}} = \frac{1}{N_j}\sum_{n=1}^N r_{nj}\mathbf{x}_n.$$
3. **Covariances $\boldsymbol{\Sigma}_k$:** Define the responsibility-weighted scatter matrix $\mathbf{M}_j = \sum_{n=1}^N r_{nj}(\mathbf{x}_n - \boldsymbol{\mu}_j^{\mathrm{new}})(\mathbf{x}_n - \boldsymbol{\mu}_j^{\mathrm{new}})^\top$ (symmetric PSD). By the trace trick, $\sum_n r_{nj}(\mathbf{x}_n-\boldsymbol{\mu}_j)^\top\boldsymbol{\Sigma}_j^{-1}(\mathbf{x}_n-\boldsymbol{\mu}_j) = \mathrm{tr}(\boldsymbol{\Sigma}_j^{-1}\mathbf{M}_j)$. Applying Lemmas 8.0.1 and 8.0.2 directly to $\mathcal{Q}$:
   $$\frac{\partial\mathcal{Q}}{\partial\boldsymbol{\Sigma}_j} = -\frac{N_j}{2}\boldsymbol{\Sigma}_j^{-1} + \frac{1}{2}\boldsymbol{\Sigma}_j^{-1}\mathbf{M}_j\boldsymbol{\Sigma}_j^{-1} = \mathbf{0} \;\Longrightarrow\; \boldsymbol{\Sigma}_j^{\mathrm{new}} = \frac{1}{N_j}\mathbf{M}_j = \frac{1}{N_j}\sum_{n=1}^N r_{nj}(\mathbf{x}_n - \boldsymbol{\mu}_j^{\mathrm{new}})(\mathbf{x}_n - \boldsymbol{\mu}_j^{\mathrm{new}})^\top.$$
   (In 1D, this reduces to $(\sigma_j^2)^{\mathrm{new}} = \frac{1}{N_j}\sum_{n=1}^N r_{nj}(x_n - \mu_j^{\mathrm{new}})^2$.)

**Link to $K$-means ($\sigma^2 \to 0^+$ limit):** Fix tied isotropic covariances $\boldsymbol{\Sigma}_k = \sigma^2\mathbf{I}_D$ and uniform weights $\pi_k = 1/K$. As $\sigma^2 \to 0^+$, the softmax responsibility $r_{nk} \propto \exp(-\|\mathbf{x}_n-\boldsymbol{\mu}_k\|_2^2/(2\sigma^2))$ concentrates to the 1-of-$K$ hard indicator of the nearest centroid, while $-\sigma^2\mathcal{Q}$ converges to $\frac{1}{2}\sum_{n,k} r_{nk}\|\mathbf{x}_n-\boldsymbol{\mu}_k\|_2^2$ — recovering Lloyd's $K$-means exactly!

### 5. Exponential-Family EM & MAP EM (`comp0086` pp. 126–128)

Suppose the complete-data joint $p(\mathbf{X}, \mathbf{Z}\mid\boldsymbol{\theta})$ lies in a canonical exponential family:
$$p(\mathbf{x}_n, z_n \mid \boldsymbol{\eta}) = h(\mathbf{x}_n, z_n)\exp\!\bigl(\boldsymbol{\eta}^\top \mathbf{T}(\mathbf{x}_n, z_n) - A(\boldsymbol{\eta})\bigr),$$
where $\boldsymbol{\eta}$ are natural parameters, $\mathbf{T}$ are sufficient statistics, and $A(\boldsymbol{\eta}) = \ln Z(\boldsymbol{\eta})$ is the log-partition function. Then the ELBO dependence on $\boldsymbol{\eta}$ is
$$\mathcal{L}(q, \boldsymbol{\eta}) = \boldsymbol{\eta}^\top \sum_{n=1}^N \mathbb{E}_q[\mathbf{T}(\mathbf{x}_n, z_n)] - N\,A(\boldsymbol{\eta}) + \text{const.}$$
- **E-step:** Compute only the **expected sufficient statistics** $\bar{\mathbf{T}} = \frac{1}{N}\sum_{n=1}^N \mathbb{E}_{p(z_n\mid\mathbf{x}_n,\boldsymbol{\eta}^{(t-1)})}[\mathbf{T}(\mathbf{x}_n, z_n)]$.
- **M-step:** Solve the moment-matching equation $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \bar{\mathbf{T}}$ (strictly concave in $\boldsymbol{\eta}$!). For an exponential-family mixture with component matrix $\mathbf{H} = [\boldsymbol{\eta}_1,\dots,\boldsymbol{\eta}_K]$ and log-partition vector $\mathbf{a} = (A(\boldsymbol{\eta}_1),\dots,A(\boldsymbol{\eta}_K))^\top$, $\bar{T}_k = \frac{1}{N_k}\sum_n r_{nk}\mathbf{T}(\mathbf{x}_n)$ and $\pi_k^{\mathrm{new}} = N_k/N$.
- **MAP EM:** Given a conjugate prior $p(\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top\boldsymbol{\tau}_0 - \nu_0 A(\boldsymbol{\eta}))$, maximize the augmented Free Energy $\mathcal{L}_{\mathrm{MAP}}(q, \boldsymbol{\eta}) = \mathcal{L}(q,\boldsymbol{\eta}) + \ln p(\boldsymbol{\eta}) \le \ln p(\mathbf{X}\mid\boldsymbol{\eta}) + \ln p(\boldsymbol{\eta})$. The **E-step is unchanged**, and the M-step simply adds pseudo-counts: $\nabla_{\boldsymbol{\eta}}A(\boldsymbol{\eta}) = \frac{N\bar{\mathbf{T}} + \boldsymbol{\tau}_0}{N + \nu_0}$. For GMMs, a Normal–Inverse-Wishart prior adds a positive-definite scatter term to $\mathbf{M}_j$, eliminating variance-collapse singularities.

### Worked Example 8.2 *(1D 2-Component GMM EM & Exact Monotonic ELBO)*
Take $N=4$ points $\mathbf{x} = (0, 1, 5, 6)$ with asymmetric initial parameters $\pi_1^{(0)}=\pi_2^{(0)}=0.5$, $\mu_1^{(0)}=0.5,\;\mu_2^{(0)}=5.5$, $(\sigma_1^2)^{(0)}=1.0,\;(\sigma_2^2)^{(0)}=4.0$ (chosen asymmetric so the normalizer $-\frac{1}{2}\ln\sigma_k^2$ varies across components).
- **E-step 1:** Evaluate $\ln u_{nk} = \ln\pi_k - \frac{1}{2}\ln(2\pi) - \frac{1}{2}\ln\sigma_k^2 - \frac{(x_n-\mu_k)^2}{2\sigma_k^2}$ and normalize:
  - $n=1\,(x=0)$: $r_{1,\cdot} = [0.987250,\,0.012750]$
  - $n=2\,(x=1)$: $r_{2,\cdot} = [0.956868,\,0.043132]$
  - $n=3\,(x=5)$: $r_{3,\cdot} = [0.000083,\,0.999917]$
  - $n=4\,(x=6)$: $r_{4,\cdot} = [0.000001,\,0.999999]$
  - Log-likelihood and post-E-step ELBO coincide identically: $\ell(\boldsymbol{\theta}^{(0)}) = \mathcal{L}(q^{(1)}, \boldsymbol{\theta}^{(0)}) = -8.090132\text{ nats}$.
- **M-step 1:**
  - $N_1 = 1.944201,\; N_2 = 2.055799 \implies \pi_1^{(1)} = 0.486050,\;\pi_2^{(1)} = 0.513950$.
  - $\mu_1^{(1)} = 0.492379,\;\mu_2^{(1)} = 5.371496$.
  - $(\sigma_1^2)^{(1)} = 0.250801,\;(\sigma_2^2)^{(1)} = 0.839159$.
- **Monotonicity & KL Gap Check:**
  - $\mathcal{L}(q^{(1)}, \boldsymbol{\theta}^{(1)}) = -6.675102\text{ nats}$ (up by $+1.415030$ nats over $\mathcal{L}(q^{(1)},\boldsymbol{\theta}^{(0)})$).
  - Running E-step 2 gives $\ell(\boldsymbol{\theta}^{(1)}) = -6.206072\text{ nats}$, so $D_{\mathrm{KL}}(q^{(1)}\|p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}^{(1)})) = \ell(\boldsymbol{\theta}^{(1)}) - \mathcal{L}(q^{(1)},\boldsymbol{\theta}^{(1)}) = 0.469030\text{ nats} > 0$.
  - Notice the normalizer impact: omitting $-\frac{1}{2}\ln(2\pi\sigma_k^2)$ shifts $\mathcal{L}(q^{(1)},\boldsymbol{\theta}^{(1)})$ by $-2.150999\text{ nats}$!
- **Iteration 2:** $\pi^{(2)} = [0.499997,\,0.500003]$, $\mu^{(2)} = [0.499997,\,5.499975]$, $\sigma^{2\,(2)} = [0.250000,\,0.250110]$, $\ell(\boldsymbol{\theta}^{(2)}) = -5.675754\text{ nats}$.

---

## `08.3` Nonlinear DR: ISOMAP (Dijkstra + Classical MDS), pPCA, GP-LVM & Unified $4\times 3$ Taxonomy

### 1. Linear PCA Recap (Maximum-Variance Lagrangian)

For centered data $\bar{\mathbf{x}} = \frac{1}{N}\sum_{n=1}^N \mathbf{x}_n = \mathbf{0}$ with sample covariance $\mathbf{S} = \frac{1}{N}\sum_{n=1}^N \mathbf{x}_n\mathbf{x}_n^\top \in \mathbb{R}^{D\times D}$, projecting onto a unit vector $\mathbf{u}\in\mathbb{R}^D$ yields variance $\mathbf{u}^\top\mathbf{S}\mathbf{u}$. Maximizing $\mathbf{u}^\top\mathbf{S}\mathbf{u} - \lambda(\mathbf{u}^\top\mathbf{u} - 1)$ gives $\mathbf{S}\mathbf{u} = \lambda\mathbf{u}$. Thus the optimal $K$-dimensional linear subspace is spanned by the **$K$ eigenvectors of $\mathbf{S}$ with the largest eigenvalues** $\lambda_1 \ge \dots \ge \lambda_K$ *(fixing `MLMI4/1` C3, which writes "$N$ eigenvectors")*. Equivalently, PCA minimizes the squared reconstruction error $\sum_{n=1}^N \|\mathbf{x}_n - \mathbf{U}_K\mathbf{U}_K^\top\mathbf{x}_n\|_2^2$.

### 2. ISOMAP: Geodesic Distances via Dijkstra & Classical MDS

When data lie on a curved low-dimensional manifold embedded in $\mathbb{R}^D$ (e.g., a Swiss roll), straight-line Euclidean distance shortcuts across empty ambient space. **ISOMAP** replaces ambient Euclidean distances with **graph geodesic distances** along a neighborhood graph:
1. **Neighborhood graph:** Connect each point $\mathbf{x}_i$ to its $k$ nearest neighbors (or $\varepsilon$-ball neighbors) with edge weight $w_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|_2$.
2. **All-pairs shortest paths (Dijkstra's algorithm, 6 steps):** For each source node $s$: (1) put all nodes in the unvisited set; (2) set tentative distance $d(s)=0$, $d(v)=\infty$ for $v\ne s$; (3) for every unvisited neighbor $v$ of current node $u$, set $d(v) \leftarrow \min(d(v),\,d(u)+w_{uv})$; (4) remove $u$ from unvisited; (5) stop if destination is visited or smallest tentative distance is $\infty$; (6) pick the unvisited node with smallest $d(\cdot)$ as next $u$ and return to Step 3. (Floyd–Warshall also works in $\mathcal{O}(N^3)$; min-heap Dijkstra runs in $\mathcal{O}(N(E+N\ln N))$.)
3. **Classical MDS (Principal Coordinates Analysis / PCoA):** Let $\mathbf{D}^{(2)} = [d_{ij}^2] \in \mathbb{R}^{N\times N}$ be the squared geodesic distance matrix, and define the **centering matrix** $\mathbf{J} = \mathbf{I}_N - \frac{1}{N}\mathbf{1}_N\mathbf{1}_N^\top$ (symmetric, idempotent $\mathbf{J}^2=\mathbf{J}$, $\mathbf{J}\mathbf{1}_N=\mathbf{0}$). If the distances are Euclidean for centered coordinates $\mathbf{Z}\in\mathbb{R}^{N\times K}$ ($\mathbf{1}_N^\top\mathbf{Z}=\mathbf{0}$, Gram matrix $\mathbf{B}=\mathbf{Z}\mathbf{Z}^\top$), then $d_{ij}^2 = \|\mathbf{z}_i\|_2^2 + \|\mathbf{z}_j\|_2^2 - 2\mathbf{z}_i^\top\mathbf{z}_j$, i.e., $\mathbf{D}^{(2)} = \mathbf{c}\mathbf{1}_N^\top + \mathbf{1}_N\mathbf{c}^\top - 2\mathbf{Z}\mathbf{Z}^\top$ where $c_i = \|\mathbf{z}_i\|_2^2$. Applying **double centering** kills both rank-1 terms:
   $$\mathbf{B} = -\frac{1}{2}\mathbf{J}\mathbf{D}^{(2)}\mathbf{J} = -\frac{1}{2}\mathbf{J}(\mathbf{c}\mathbf{1}_N^\top + \mathbf{1}_N\mathbf{c}^\top - 2\mathbf{Z}\mathbf{Z}^\top)\mathbf{J} = \mathbf{J}\mathbf{Z}\mathbf{Z}^\top\mathbf{J} = \mathbf{Z}\mathbf{Z}^\top.$$
   Eigendecompose $\mathbf{B} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$, keep the $K$ largest positive eigenvalues $\boldsymbol{\Lambda}_K = \mathrm{diag}(\lambda_1,\dots,\lambda_K)$ and eigenvectors $\mathbf{U}_K\in\mathbb{R}^{N\times K}$, and recover the embedding:
   $$\mathbf{Z} = \mathbf{U}_K\boldsymbol{\Lambda}_K^{1/2} \in \mathbb{R}^{N\times K}.$$

**Limitations:** (1) Non-parametric — requires optimizing/re-running for all $N$ points; (2) slow for large $N$ or $K$ (dense $N\times N$ eigendecomposition); (3) **no fast out-of-sample encoder** $\mathbf{x}_{\mathrm{new}}\mapsto\mathbf{z}_{\mathrm{new}}$; (4) **no generative decoder** $\mathbf{z}_{\mathrm{new}}\mapsto\mathbf{x}_{\mathrm{new}}$; (5) sensitive to "short-circuit" edges if $k$ or $\varepsilon$ is too large.

### 3. Autoencoders & Variational Inference as an Autoencoder

A deterministic **autoencoder** learns encoder $g_{\boldsymbol{\phi}}:\mathbb{R}^D\to\mathbb{R}^K$ and decoder $f_{\boldsymbol{\theta}}:\mathbb{R}^K\to\mathbb{R}^D$ minimizing $\sum_{n=1}^N \|\mathbf{x}_n - f_{\boldsymbol{\theta}}(g_{\boldsymbol{\phi}}(\mathbf{x}_n))\|_2^2 + \text{constraints}$ (bottleneck $K < D$, sparsity, complexity, or input corruption/dropout to prevent learning the identity map). With linear maps $\boldsymbol{\Phi},\boldsymbol{\Theta}$, this recovers the PCA subspace.

Casting DR as a probabilistic generative model $p(\mathbf{x}\mid\mathbf{z},\boldsymbol{\theta}) = \mathcal{N}(\mathbf{x}\mid f_{\boldsymbol{\theta}}(\mathbf{z}), \sigma^2\mathbf{I}_D)$ with prior $p(\mathbf{z})$ yields the exact ELBO decomposition (**Variational Inference as an Autoencoder**, `MLMI4/1` C6):
$$\mathcal{L}(q, \boldsymbol{\theta}) = \underbrace{\mathbb{E}_{q(\mathbf{z})}\!\left[\ln p(\mathbf{x}\mid\mathbf{z},\boldsymbol{\theta})\right]}_{\text{reconstruction term}} - \underbrace{D_{\mathrm{KL}}\!\left(q(\mathbf{z}) \,\|\, p(\mathbf{z})\right)}_{\text{prior regularizer}} = -\frac{1}{2\sigma^2}\mathbb{E}_q\!\left[\|\mathbf{x}-f_{\boldsymbol{\theta}}(\mathbf{z})\|_2^2\right] - \frac{D}{2}\ln(2\pi\sigma^2) - D_{\mathrm{KL}}(q(\mathbf{z})\|p(\mathbf{z})).$$

| VI Flavour | Variational Family $q(\mathbf{z})$ | Learning Objective |
|---|---|---|
| **Fixed-Family VI** | $q(\mathbf{z}) = \mathcal{N}(\mathbf{z}\mid\boldsymbol{\mu}_q,\boldsymbol{\Sigma}_q)$ | $\arg\max_{\boldsymbol{\theta},\boldsymbol{\mu}_q,\boldsymbol{\Sigma}_q} \mathcal{L}(q,\boldsymbol{\theta})$ |
| **Structured / Mean-Field VI** | $q(\mathbf{z}) = \prod_{k=1}^K q_k(z_k)$ | $\arg\max_{\{q_k\},\boldsymbol{\theta}} \mathcal{L}(\{q_k\},\boldsymbol{\theta})$ |
| **Recognition Model (VAE)** | $q_{\boldsymbol{\phi}}(\mathbf{z}\mid\mathbf{x}) = \mathcal{N}(\mathbf{z}\mid\boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}),\boldsymbol{\Sigma}_{\boldsymbol{\phi}}(\mathbf{x}))$ | $\arg\max_{\boldsymbol{\phi},\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\phi},\boldsymbol{\theta})$ *(amortized)* |
| **MAP / GP-LVM** | $q_{\boldsymbol{\phi}}(\mathbf{z}) = \delta(\mathbf{z} - g_{\boldsymbol{\phi}}(\mathbf{x}))$ | $\arg\max_{\mathbf{z},\boldsymbol{\theta}} \ln p(\mathbf{x},\mathbf{z}\mid\boldsymbol{\theta})$ *(point mass)* |

### 4. Unified $4 \times 3$ Probabilistic Latent DR Taxonomy (`MLMI4/1` C5)

The three columns correspond to three graphical structures verified from `MLMI4/images/image1_03..05.png`: **Static** ($\mathbf{z}\to\mathbf{x}$), **Multi-View** (shared $\mathbf{z}$ + private $\mathbf{z}_1,\mathbf{z}_2$ generating $\mathbf{x}_1,\mathbf{x}_2$), and **Temporal / State-Space** (Markov chain $\mathbf{z}_1\to\mathbf{z}_2\to\mathbf{z}_3$ with emissions $\mathbf{z}_t\to\mathbf{x}_t$):

| Model Class | Static ($\mathbf{z}\to\mathbf{x}$) | Multi-View ($\mathbf{z}, \mathbf{z}_1, \mathbf{z}_2 \to \mathbf{x}_1, \mathbf{x}_2$) | Temporal ($\mathbf{z}_{t-1}\to\mathbf{z}_t\to\mathbf{x}_t$) |
|---|---|---|---|
| **Full Linear** *(diagonal noise $\boldsymbol{\Psi}$)* | **Factor Analysis (FA):** $p(\mathbf{z})=\mathcal{N}(\mathbf{0},\mathbf{I}_K)$, $p(\mathbf{x}\mid\mathbf{z})=\mathcal{N}(\mathbf{W}\mathbf{z},\boldsymbol{\Psi})$ | **Inter-battery FA:** $p(\mathbf{x}_i\mid\mathbf{z},\mathbf{z}_i)=\mathcal{N}(\mathbf{W}_i^{\mathrm{sh}}\mathbf{z}+\mathbf{W}_i^{\mathrm{pri}}\mathbf{z}_i,\boldsymbol{\Psi}_i)$ | **LGSSM (Ch. 10):** $p(\mathbf{z}_t\mid\mathbf{z}_{t-1})=\mathcal{N}(\mathbf{A}\mathbf{z}_{t-1},\mathbf{Q})$, $p(\mathbf{x}_t\mid\mathbf{z}_t)=\mathcal{N}(\mathbf{C}\mathbf{z}_t,\mathbf{R})$ |
| **Special Linear** *(isotropic $\boldsymbol{\Psi}=\sigma^2\mathbf{I}$)* | **pPCA:** $\boldsymbol{\Psi}=\sigma^2\mathbf{I}_D$ | **Canonical Correlation Analysis (CCA):** $\boldsymbol{\Psi}_i=\sigma^2\mathbf{I}$ | **Slow Feature Analysis (SFA):** $\boldsymbol{\Psi}=\sigma^2\mathbf{I}$, $\mathbf{Q}=\mathbf{I}-\mathbf{A}^2$, $\mathbf{A}=\mathrm{diag}(a_1,\dots,a_K)$ |
| **GP Maps** ($\mathbf{x}=\mathbf{f}(\mathbf{z})$) | **GP-LVM** | **Multi-view GP-LVM** | **GP Dynamical System (GPDS)** |
| **Others** | e.g., **ICA** | **Information Bottleneck** (style & content) | e.g., **GP-SSM** |

### 5. Factor Analysis & Probabilistic PCA (`MLMI4/1` C5 + `comp0086` pp. 66–82)

In **Factor Analysis (FA)**, $\mathbf{z}_n \sim \mathcal{N}(\mathbf{0},\mathbf{I}_K)$ ($K<D$) and $\mathbf{x}_n = \mathbf{W}\mathbf{z}_n + \boldsymbol{\mu} + \boldsymbol{\epsilon}_n$ with diagonal noise $\boldsymbol{\epsilon}_n\sim\mathcal{N}(\mathbf{0},\boldsymbol{\Psi})$ ($\boldsymbol{\Psi}=\mathrm{diag}(\psi_1,\dots,\psi_D)$). **Probabilistic PCA (pPCA)** restricts noise to be **isotropic**: $\boldsymbol{\Psi} = \sigma^2\mathbf{I}_D$. Marginalizing $\mathbf{z}_n$ gives:
$$p(\mathbf{x}_n\mid\mathbf{W},\boldsymbol{\mu},\sigma^2) = \mathcal{N}(\mathbf{x}_n\mid\boldsymbol{\mu}, \mathbf{C}), \qquad \mathbf{C} = \mathbf{W}\mathbf{W}^\top + \sigma^2\mathbf{I}_D \in \mathbb{R}^{D\times D}.$$
Compared to a full-covariance Gaussian with $D(D+1)/2$ free parameters, pPCA uses only $DK + 1 - K(K-1)/2$ effective covariance parameters (due to rotational symmetry $\mathbf{W}\mathbf{R}(\mathbf{W}\mathbf{R})^\top = \mathbf{W}\mathbf{W}^\top$).

**Tipping–Bishop Closed-Form MLE.** With $\hat{\boldsymbol{\mu}}_{\mathrm{ML}} = \bar{\mathbf{x}}$ and sample covariance $\mathbf{S} = \frac{1}{N}\sum_{n=1}^N (\mathbf{x}_n-\bar{\mathbf{x}})(\mathbf{x}_n-\bar{\mathbf{x}})^\top$, the marginal log-likelihood is
$$\ell(\mathbf{W},\sigma^2) = -\frac{N}{2}\bigl[D\ln(2\pi) + \ln|\mathbf{C}| + \mathrm{tr}(\mathbf{C}^{-1}\mathbf{S})\bigr].$$
Applying Lemmas 8.0.1–8.0.2 and the chain rule $\frac{\partial\mathbf{C}}{\partial W_{ij}} = \mathbf{e}_i\mathbf{e}_j^\top\mathbf{W}^\top + \mathbf{W}\mathbf{e}_j\mathbf{e}_i^\top$:
$$\frac{\partial\ell}{\partial\mathbf{W}} = -N\bigl(\mathbf{C}^{-1}\mathbf{W} - \mathbf{C}^{-1}\mathbf{S}\mathbf{C}^{-1}\mathbf{W}\bigr) = \mathbf{0} \;\Longrightarrow\; \mathbf{S}\mathbf{C}^{-1}\mathbf{W} = \mathbf{W}.$$
Tipping & Bishop (1999) prove via the SVD $\mathbf{W} = \mathbf{U}_K\mathbf{L}\mathbf{R}^\top$ that all stationary points satisfy either $\mathbf{W}=\mathbf{0}$ (minimum), $\mathbf{C}=\mathbf{S}$ (exact if $K=D$), or aligned with eigenvectors of $\mathbf{S}$:
$$\hat{\sigma}_{\mathrm{ML}}^2 = \frac{1}{D-K}\sum_{j=K+1}^D \lambda_j, \qquad \widehat{\mathbf{W}}_{\mathrm{ML}} = \mathbf{U}_K\!\left(\boldsymbol{\Lambda}_K - \hat{\sigma}_{\mathrm{ML}}^2\mathbf{I}_K\right)^{1/2}\mathbf{R},$$
where $\mathbf{U}_K\in\mathbb{R}^{D\times K}$ holds the top $K$ eigenvectors of $\mathbf{S}$, $\boldsymbol{\Lambda}_K = \mathrm{diag}(\lambda_1,\dots,\lambda_K)$, and $\mathbf{R}\in O(K)$ is an arbitrary orthogonal matrix (`E-P0-13` fix: `MLMI4/1` C5 writes $\sigma^{\mathrm{ML}}$ instead of $\hat{\sigma}_{\mathrm{ML}}^2$ — the average discarded eigenvalue is a **variance**, not a standard deviation!).

**Latent Posterior & $\sigma^2\to 0^+$ PCA Limit.** By completing the square in $p(\mathbf{z}_n\mid\mathbf{x}_n)\propto p(\mathbf{z}_n)p(\mathbf{x}_n\mid\mathbf{z}_n)$:
$$p(\mathbf{z}_n\mid\mathbf{x}_n) = \mathcal{N}\!\left(\mathbf{z}_n \;\middle|\; \mathbf{M}^{-1}\mathbf{W}^\top(\mathbf{x}_n - \boldsymbol{\mu}),\;\; \sigma^2\mathbf{M}^{-1}\right), \qquad \mathbf{M} = \mathbf{W}^\top\mathbf{W} + \sigma^2\mathbf{I}_K.$$
At the MLE (with $\mathbf{R}=\mathbf{I}_K$), $\mathbf{W}^\top\mathbf{W} = \boldsymbol{\Lambda}_K - \hat{\sigma}_{\mathrm{ML}}^2\mathbf{I}_K$, so $\mathbf{M} = \boldsymbol{\Lambda}_K$! Consequently, the posterior mean **shrinks** each projected coordinate by $\frac{\lambda_k - \hat{\sigma}_{\mathrm{ML}}^2}{\lambda_k}$ relative to orthogonal PCA:
$$\widehat{\mathbf{x}}_n = \boldsymbol{\mu} + \widehat{\mathbf{W}}_{\mathrm{ML}}\mathbb{E}[\mathbf{z}_n\mid\mathbf{x}_n] = \boldsymbol{\mu} + \sum_{k=1}^K \left(\frac{\lambda_k - \hat{\sigma}_{\mathrm{ML}}^2}{\lambda_k}\right)\mathbf{u}_k\mathbf{u}_k^\top(\mathbf{x}_n - \boldsymbol{\mu}).$$
As $\sigma^2 \to 0^+$, the posterior covariance $\sigma^2\mathbf{M}^{-1}\to\mathbf{0}$ (collapsing to a Dirac delta), $\widehat{\mathbf{W}}_{\mathrm{ML}}\to\mathbf{U}_K\boldsymbol{\Lambda}_K^{1/2}\mathbf{R}$, and the shrinkage factor approaches $1$ — recovering classical orthogonal PCA projection exactly.

### 6. GP-LVM & Back-Constrained GP-LVM (`MLMI4/1` C5)

In **Gaussian Process Latent Variable Models (GP-LVM)** (Lawrence, 2004), the linear mapping $\mathbf{W}\mathbf{z}$ of pPCA is replaced by $D$ independent GP draws $f_d \sim \mathcal{GP}(0, k(\mathbf{z}, \mathbf{z}'))$ with noisy observations $x_{nd} = f_d(\mathbf{z}_n) + \epsilon_{nd}$, $\epsilon_{nd}\sim\mathcal{N}(0,\sigma_n^2)$, and isotropic latent prior $p(\mathbf{z}_n) = \mathcal{N}(\mathbf{0}, \mathbf{I}_K)$. Marginalizing the functions $\{f_d\}_{d=1}^D$ yields a product of $D$ multivariate Gaussians with shared $N\times N$ covariance $\mathbf{K}_y(\mathbf{Z}) = \mathbf{K}(\mathbf{Z},\mathbf{Z}) + \sigma_n^2\mathbf{I}_N$:
$$p(\mathbf{X}\mid\mathbf{Z},\boldsymbol{\theta}) = \prod_{d=1}^D \mathcal{N}\!\left(\mathbf{x}_{:,d}\mid\mathbf{0}, \mathbf{K}_y(\mathbf{Z})\right).$$
Optimizing the latent coordinates $\mathbf{Z}\in\mathbb{R}^{N\times K}$ via **MAP estimation** maximizes:
$$\ln p(\mathbf{Z}\mid\mathbf{X},\boldsymbol{\theta}) = \ln p(\mathbf{Z}) - \frac{D}{2}\ln|\mathbf{K}_y(\mathbf{Z})| - \frac{1}{2}\mathrm{tr}\!\left(\mathbf{K}_y(\mathbf{Z})^{-1}\mathbf{X}\mathbf{X}^\top\right) + \text{const.}$$
*(Note: `MLMI4/1` C5 writes $-\frac{1}{2}\log\det\Sigma$ omitting the factor $D$ multiplying the log-determinant across all $D$ output dimensions!)* Setting a linear kernel $k(\mathbf{z},\mathbf{z}') = \mathbf{z}^\top\mathbf{z}'$ recovers the **dual formulation of pPCA**.

- **Back-constrained GP-LVM:** Pure GP-LVM optimizes $NK$ free latent positions and has no fast mapping $\mathbf{x}_{\mathrm{new}}\mapsto\mathbf{z}_{\mathrm{new}}$ (nor does it automatically preserve local similarities in $\mathbf{X}$). Introducing a smooth parametric recognition map $\mathbf{z}_n = g_{\boldsymbol{\phi}}(\mathbf{x}_n)$ jointly optimizes $(\boldsymbol{\phi}, \boldsymbol{\theta})$ on the same log-joint objective $\ln p(\mathbf{X}, \mathbf{Z}=g_{\boldsymbol{\phi}}(\mathbf{X})\mid\boldsymbol{\theta})$, amortizing inference and enforcing smooth topology preservation.

### Worked Example 8.3 *(ISOMAP / Classical MDS & pPCA Shrinkage)*
1. **ISOMAP on a 4-point bent chain:** Suppose points $0\text{—}1\text{—}2\text{—}3$ lie on a curved manifold with $k=1$ nearest-neighbor edge lengths $w_{01}=1,\;w_{12}=2,\;w_{23}=1$.
   - Dijkstra all-pairs geodesic distance matrix $\mathbf{D}$ and double-centered $\mathbf{B} = -\frac{1}{2}\mathbf{J}\mathbf{D}^{(2)}\mathbf{J}$:
     $$\mathbf{D} = \begin{pmatrix} 0 & 1 & 3 & 4 \\ 1 & 0 & 2 & 3 \\ 3 & 2 & 0 & 1 \\ 4 & 3 & 1 & 0 \end{pmatrix} \;\Longrightarrow\; \mathbf{B} = \begin{pmatrix} 4 & 2 & -2 & -4 \\ 2 & 1 & -1 & -2 \\ -2 & -1 & 1 & 2 \\ -4 & -2 & 2 & 4 \end{pmatrix}.$$
   - Eigenvalues of $\mathbf{B}$: $\{0, 0, 0, 10\}$ (exact rank-1 manifold!). Top eigenvector $\mathbf{u}_1 = \frac{1}{\sqrt{10}}(-2, -1, 1, 2)^\top$.
   - 1D embedding: $\mathbf{z} = \sqrt{10}\,\mathbf{u}_1 = (-2.0,\,-1.0,\,1.0,\,2.0)^\top$, which recovers **every** geodesic distance $|z_i - z_j| = d_{ij}$ exactly!
2. **pPCA ($D=3, K=1$):** Let sample covariance $\mathbf{S}$ have eigenvalues $\lambda_1 = 5.0,\;\lambda_2 = 1.4,\;\lambda_3 = 0.6$.
   - $\hat{\sigma}_{\mathrm{ML}}^2 = \frac{1.4 + 0.6}{3 - 1} = 1.000000$ (average of discarded variances).
   - $\widehat{\mathbf{w}}_{\mathrm{ML}} = \sqrt{5.0 - 1.0}\,\mathbf{u}_1 = 2.000000\,\mathbf{u}_1$.
   - $M = \|\widehat{\mathbf{w}}_{\mathrm{ML}}\|_2^2 + \hat{\sigma}_{\mathrm{ML}}^2 = 4 + 1 = 5.000000$.
   - Posterior variance: $\sigma^2 M^{-1} = 1/5 = 0.200000$.
   - Posterior mean factor: $M^{-1}\|\widehat{\mathbf{w}}_{\mathrm{ML}}\|_2 = 2/5 = 0.400000$; reconstruction shrinkage: $\frac{\lambda_1-\hat{\sigma}_{\mathrm{ML}}^2}{\lambda_1} = \frac{4}{5} = 0.800000$ (vs. $1.0$ for noiseless PCA).

---

## `08.4` Network Science: Centralities, PageRank, Laplacian/Matrix-Tree, Fiedler Clustering, ER/WS/BA/Config & SBM

### 1. Graph Preliminaries & Metrics (`Part-IIB/4F7_networks.tex`)

Let $G=(V,E)$ be a simple undirected graph with $N$ nodes, $E$ edges, symmetric binary adjacency matrix $\mathbf{A}\in\{0,1\}^{N\times N}$ ($A_{ii}=0$), and degrees $k_i = \sum_{j=1}^N A_{ij}$. The mean degree is $\bar{k} = \frac{1}{N}\sum_{i=1}^N k_i = \frac{2E}{N}$. A graph is **bipartite** if $V$ partitions into two sets with no intra-set edges; **components** are maximal reachable node sets; the **shortest-path distance** $s(i,j)$ is the minimum edge count from $i$ to $j$ (forming a metric on each component); the **diameter** is $\max_{i,j} s(i,j)$.

- **Eigenvector centrality:** Importance proportional to neighbors' importance: $x_i = \alpha\sum_{j=1}^N A_{ij}x_j$, or $\mathbf{x} = \alpha\mathbf{A}\mathbf{x}$. By the Perron–Frobenius theorem, for a connected graph the unique non-negative solution is the principal eigenvector of $\mathbf{A}$ (largest eigenvalue $\lambda_{\max}(\mathbf{A})$).
- **PageRank:** Stationary distribution of a random surfer who follows a random outgoing edge with probability $\alpha_{\mathrm{PR}}\in(0,1)$ (typically $0.85$) and teleports uniformly with probability $1-\alpha_{\mathrm{PR}}$. Let $\mathbf{P} = \mathbf{D}^{-1}\mathbf{A}$ be the row-stochastic transition matrix ($P_{ij} = A_{ij}/k_i$, assuming no dangling nodes $k_i>0$; *note: `4F7` L58 writes $W_{ij}=A_{ij}/k_j$ instead of $k_i$*). Then:
  $$x_i = \alpha_{\mathrm{PR}}\sum_{j=1}^N \frac{A_{ji}}{k_j} x_j + \frac{1-\alpha_{\mathrm{PR}}}{N} \;\Longleftrightarrow\; \mathbf{x} = \alpha_{\mathrm{PR}}\mathbf{P}^\top\mathbf{x} + \frac{1-\alpha_{\mathrm{PR}}}{N}\mathbf{1}_N.$$
  Since $\rho(\alpha_{\mathrm{PR}}\mathbf{P}^\top) = \alpha_{\mathrm{PR}} < 1$, the Neumann series (Theorem 7.0.2) converges to the exact walk expansion:
  $$\mathbf{x} = \frac{1-\alpha_{\mathrm{PR}}}{N}\left(\mathbf{I}_N - \alpha_{\mathrm{PR}}\mathbf{P}^\top\right)^{-1}\mathbf{1}_N = \sum_{t=0}^\infty (1-\alpha_{\mathrm{PR}})\alpha_{\mathrm{PR}}^t\,\frac{1}{N}(\mathbf{P}^\top)^t\mathbf{1}_N.$$
- **Betweenness centrality:** Fraction of shortest paths passing through node $i$:
  $$b_i = \sum_{\substack{j < k \\ j,k \ne i}} \frac{\sigma_{jki}}{\sigma_{jk}},$$
  where $\sigma_{jk}$ is the number of shortest paths between $j$ and $k$, and $\sigma_{jki}$ is the count passing through $i$. *(Unordered-pair convention $j<k$; ordered pairs double $b_i$. Note that for two $n$-cliques joined by a single bridge edge $(u,v)$, the bridge endpoints have $b_u = b_v = (n-1)n$ under unordered pairs — matching `4F7` L65 — since $n-1$ nodes in $u$'s clique each have shortest paths to all $n$ nodes in $v$'s clique through $u$!)*
- **Clustering coefficient & transitivity:** A triangle exists through $i,j,k$ iff $A_{ij}A_{jk}A_{ik}=1$. Local clustering ($k_i \ge 2$), average local clustering, and global transitivity are:
  $$c_i = \frac{\sum_{j,k} A_{ij}A_{jk}A_{ik}}{k_i(k_i-1)}, \qquad \bar{c} = \frac{1}{N}\sum_{i=1}^N c_i, \qquad C = \frac{\sum_{i,j,k} A_{ij}A_{jk}A_{ik}}{\sum_{i=1}^N k_i(k_i-1)}.$$
- **Scalar assortativity ($r$):** Pearson correlation of a nodal attribute $x_i$ across all $2E$ directed edge stubs:
  $$r = \frac{\frac{1}{2E}\sum_{i,j} A_{ij}x_i x_j - \left(\frac{1}{2E}\sum_i k_i x_i\right)^2}{\frac{1}{2E}\sum_i k_i x_i^2 - \left(\frac{1}{2E}\sum_i k_i x_i\right)^2} \in [-1, 1].$$
- **Categorical modularity ($Q$):** Excess fraction of edges inside assigned groups $g_i$ compared to a degree-preserving random null model ($P_{ij}^{\mathrm{null}} = \frac{k_i k_j}{2E}$):
  $$Q = \sum_r \left[\frac{1}{2E}\sum_{i,j} A_{ij}\delta_{g_i,r}\delta_{g_j,r} - \left(\frac{1}{2E}\sum_i k_i\delta_{g_i,r}\right)^2\right] = \frac{1}{2E}\sum_{i,j}\left(A_{ij} - \frac{k_i k_j}{2E}\right)\delta_{g_i,g_j}.$$

### 2. Graph Fourier Transform, Kirchhoff Matrix-Tree & Fiedler Spectral Clustering

Motivated by the 1D finite-difference Laplacian $-\frac{d^2 f}{dx^2} \approx \frac{2f(x)-f(x+h)-f(x-h)}{h^2}$ at $h=1$, the graph Laplacian $\mathbf{L} = \mathbf{D} - \mathbf{A}$ acts as $(\mathbf{L}\mathbf{y})_i = \sum_j A_{ij}(y_i - y_j)$. Expanding $\mathbf{y} = \sum_{\alpha=0}^{N-1} c_\alpha \mathbf{u}_\alpha$ with $c_\alpha = \mathbf{u}_\alpha^\top\mathbf{y}$ defines the **Graph Fourier Transform** (low $\lambda_\alpha$ = smooth modes; high $\lambda_\alpha$ = oscillatory modes). Key facts:
1. $\mathbf{L}\succeq\mathbf{0}$ (all $\lambda_\alpha \ge 0$).
2. $\mathbf{u}_0 = \frac{1}{\sqrt{N}}\mathbf{1}_N$ is always an eigenvector with $\lambda_0 = 0$.
3. The multiplicity of eigenvalue $0$ equals the number of connected components; thus $\lambda_1 = 0 \iff G$ is disconnected.

**Theorem 8.4.1 (Kirchhoff's Matrix-Tree Theorem).** The number of spanning trees $t(G)$ satisfies the deletion–contraction recurrence $t(G) = t(G\setminus e) + t(G/e)$, equals **any** first principal cofactor of $\mathbf{L}$, and equals the normalized product of non-zero Laplacian eigenvalues:
$$t(G) = \det\!\bigl(\mathbf{L}^{(i,i)}\bigr) = \frac{1}{N}\prod_{j=1}^{N-1}\lambda_j \qquad (\text{for any } i\in\{1,\dots,N\}).$$

*(Here $\mathbf{L}^{(i,i)}$ deletes row $i$ and column $i$ of $\mathbf{L}$. The second equality follows from the coefficient of $-\lambda$ in the characteristic polynomial $\det(\lambda\mathbf{I}_N - \mathbf{L}) = \lambda\prod_{j=1}^{N-1}(\lambda-\lambda_j)$, which equals both $(-1)^{N-1}\prod_{j=1}^{N-1}\lambda_j$ and $(-1)^{N-1}\sum_{i=1}^N \det(\mathbf{L}^{(i,i)}) = (-1)^{N-1} N t(G)$.)*

**Normalized Laplacians:** To prevent high-degree hubs from dominating cuts, define the random-walk and symmetric normalized Laplacians:
$$\mathbf{L}_{\mathrm{rw}} = \mathbf{D}^{-1}\mathbf{L} = \mathbf{I}_N - \mathbf{D}^{-1}\mathbf{A}, \qquad \mathbf{L}_{\mathrm{sym}} = \mathbf{D}^{-1/2}\mathbf{L}\mathbf{D}^{-1/2}, \quad (\mathbf{L}_{\mathrm{sym}})_{ij} = \begin{cases} 1 & i=j, \\ -\frac{A_{ij}}{\sqrt{k_i k_j}} & i\ne j. \end{cases}$$

**Fiedler Spectral Clustering:** Minimizing the normalized cut-surrogate $\frac{1}{2}\sum_{i,j} A_{ij}(x_i - x_j)^2 = \mathbf{x}^\top\mathbf{L}\mathbf{x}$ *(restoring the $\frac{1}{2}$ factor omitted in `4F7` L181)* subject to $\mathbf{1}_N^\top\mathbf{x} = 0$ (avoiding trivial all-one-group solutions) and $\|\mathbf{x}\|_2^2 = 1$ (enforcing non-trivial variance) reduces to minimizing $\sum_{j=1}^{N-1} c_j^2\lambda_j$ with $\sum_{j=1}^{N-1} c_j^2 = 1$. The exact minimizer is the **Fiedler vector** $\mathbf{x}^\star = \mathbf{u}_1$ (eigenvector of $\lambda_1$); bipartition by sign: group $1$ if $u_{1,i} \ge 0$, group $2$ if $u_{1,i} < 0$.

### 3. Random Graph Models

| Model | Construction / Likelihood | Key Analytical Results |
|---|---|---|
| **Erdős–Rényi $G(N,p)$ & Poisson** | Independent $A_{ij}\sim\mathrm{Bernoulli}(p)$ ($i<j$); $P(\mathbf{A})=\prod_{i<j}p^{A_{ij}}(1-p)^{1-A_{ij}}$; MLE $\hat{p}=\frac{2E}{N(N-1)}$ | Degree $p_k=\binom{N-1}{k}p^k(1-p)^{N-1-k} \xrightarrow{p=\bar{k}/N} \frac{\bar{k}^k e^{-\bar{k}}}{k!}$. Giant component iff **$\bar{k}>1$** ($p>1/N$). Locally tree-like: $\mathbb{E}[\#\text{tri}]=\binom{N}{3}p^3\to\frac{\bar{k}^3}{6}$, $\mathbb{E}[\#\text{4-cyc}]=3\binom{N}{4}p^4(1-p)^2\to\frac{\bar{k}^4}{8}$, motif $(s,k)$ scales $\mathcal{O}(N^{s-k})$. Small components follow Borel law $\pi(s)=\frac{(s\bar{k})^{s-1}e^{-s\bar{k}}}{s!}$; at $\bar{k}=1$, $\pi(s)\sim\frac{1}{\sqrt{2\pi}}s^{-3/2}$ and $\mathbb{E}[s]=\infty$. |
| **Watts–Strogatz** | Ring lattice ($N$ nodes, $k_0$ even nearest neighbors), rewire each edge w.p. $p$ | Before rewiring: each node participates in $\frac{3k_0(k_0-2)}{8}$ triangles, $c_i=\frac{3(k_0-2)}{4(k_0-1)}$, avg path $\ell \approx \frac{N+k_0-1}{2k_0}$. For any fixed $p>0$: **small-world** distance $\mathcal{O}(\ln N)$ with high clustering retained. |
| **Barabási–Albert** | Grow one node at a time, attaching $c$ edges w.p. $\propto k_i / \sum_j k_j = k_i/(2cN)$ | Heavy-tailed **power-law** degree distribution $p_k \sim k^{-3}$ (exact $p_k = \frac{2c(c+1)}{k(k+1)(k+2)}$), mean degree $2c$, **diverging variance** $\sum_k (k-2c)^2 p_k \to \infty$ as $N\to\infty$. |
| **Configuration Model** | Draw $k_i\sim p_k$, pair half-edges (stubs) uniformly at random | Excess degree $q_k = \frac{(k+1)p_{k+1}}{\mathbb{E}[k]}$, PGF $g_q(z) = \frac{g_p'(z)}{g_p'(1)}$. Self-consistency for non-giant-component probabilities: $u = g_p(w)$, $w = g_q(w)$. **Molloy–Reed giant component criterion:** $\mathbb{E}[k^2] > 2\mathbb{E}[k]$. |

**Proof of Molloy–Reed Criterion (via PGFs).** The fixed-point equation $w = g_q(w)$ always has the trivial root $w = 1$ (no giant component, since $u = g_p(1) = 1$). Because $g_q$ is convex and strictly increasing on $[0,1]$ with $g_q(0) = q_0 \ge 0$, a unique root $w^\star \in [0,1)$ exists if and only if the slope at $w=1$ exceeds $1$:
$$g_q'(1) > 1 \;\Longleftrightarrow\; \frac{g_p''(1)}{g_p'(1)} > 1 \;\Longleftrightarrow\; \frac{\mathbb{E}[k(k-1)]}{\mathbb{E}[k]} > 1 \;\Longleftrightarrow\; \mathbb{E}[k^2] > 2\mathbb{E}[k]. \quad\square$$
*(Check: for Poisson($\bar{k}$), $\mathbb{E}[k^2]=\bar{k}^2+\bar{k} > 2\bar{k} \iff \bar{k}>1$, recovering Erdős–Rényi!)*

### 4. Stochastic Block Model (SBM) & Community Detection

Each node $i$ belongs to latent group $g_i\in\{1,\dots,K\}$; edges are drawn independently via $A_{ij}\sim\mathrm{Bernoulli}(\omega_{g_i g_j})$ ($i<j$):
$$P(\mathbf{A}\mid\mathbf{g},\boldsymbol{\omega}) = \prod_{i<j}\omega_{g_i g_j}^{A_{ij}}(1-\omega_{g_i g_j})^{1-A_{ij}}.$$
To infer node community posteriors $Q_{ir} = P(g_i=r\mid\mathbf{A},\boldsymbol{\omega})$ (assuming uniform group prior $\pi_r=1/K$ for clarity; generalize by multiplying by $\pi_r$), isolate node $i$'s factors:
$$Q_{ir} \propto \sum_{\mathbf{g}_{\setminus i}}\left(\prod_{j\ne i}\omega_{r g_j}^{A_{ij}}(1-\omega_{r g_j})^{1-A_{ij}}\right)\underbrace{P(\mathbf{g}_{\setminus i}\mid\mathbf{A}_{\setminus i},\boldsymbol{\omega})}_{\approx\;\prod_{j\ne i} Q_{j g_j}}.$$
Under the cavity/mean-field factorization assumption (removing node $i$ leaves others nearly unaffected and factorized), the sum and product swap to yield the **E-step**:
$$Q_{ir} \propto \prod_{j\ne i}\sum_{s=1}^K \omega_{rs}^{A_{ij}}(1-\omega_{rs})^{1-A_{ij}}\,Q_{js}, \qquad \hat{g}_i = \arg\max_r Q_{ir}.$$
Maximizing the EM lower bound $\mathcal{Q}(\boldsymbol{\omega}) = \sum_{i<j}\sum_{r,s} Q_{ir}Q_{js}\bigl[A_{ij}\ln\omega_{rs} + (1-A_{ij})\ln(1-\omega_{rs})\bigr]$ yields the **M-step** *(fixing `4F7` L328 symbol $w_{rs}\to\omega_{rs}$ and clarifying $i\ne j$)*:
$$\omega_{rs}^{\mathrm{new}} = \frac{\sum_{i\ne j} A_{ij}Q_{ir}Q_{js}}{\sum_{i\ne j} Q_{ir}Q_{js}}.$$

### Worked Example 8.4 *(6-Node Two-Triangle Bridge Graph)*
Take two triangles $\{0,1,2\}$ and $\{3,4,5\}$ joined by a single bridge edge $(2,3)$: $N=6$, $E=7$, degrees $\mathbf{k}=(2,2,3,3,2,2)$, mean degree $\bar{k}=14/6 = 2.333333$.
- **Clustering:** $c_i = [1.0, 1.0, \tfrac{1}{3}, \tfrac{1}{3}, 1.0, 1.0]$, so average local $\bar{c} = \frac{14/3}{6} = 0.777778$ and global transitivity $C = \frac{12}{20} = 0.600000$.
- **Betweenness:** Unordered $b_i = [0, 0, 6, 6, 0, 0]$ (each bridge endpoint sits on $2\times 3 = 6$ cross-triangle shortest paths; ordered pairs give $12$).
- **Modularity** (partition $\{0,1,2\}$ vs $\{3,4,5\}$): $Q = \frac{5}{14} \approx 0.357143 > 0$.
- **Degree assortativity:** $r = -\frac{1}{6} \approx -0.166667$ (because the bridge connects degree-3 nodes while triangles mix degree-2 and degree-3 nodes).
- **Eigenvector centrality** ($\lambda_{\max}(\mathbf{A}) = 1+\sqrt{2} \approx 2.414214$): $L_2$-normalized $[0.353553, 0.353553, 0.500000, 0.500000, 0.353553, 0.353553]$ (sum-normalized: $[0.146447, 0.146447, 0.207107, \dots]$).
- **PageRank** ($\alpha_{\mathrm{PR}}=0.85$): $\mathbf{x} = [0.145985, 0.145985, 0.208029, 0.208029, 0.145985, 0.145985]$ ($\sum x_i = 1.0$).
- **Laplacian spectrum & Fiedler cut:** Eigenvalues of $\mathbf{L}$ are $\{0,\;0.438447,\;3.0,\;3.0,\;3.0,\;4.561553\}$. Fiedler vector:
  $$\mathbf{u}_1 = (+0.464705,\;+0.464705,\;+0.260956,\;-0.260956,\;-0.464705,\;-0.464705)^\top,$$
  whose sign recovers the two triangles $\{0,1,2\}$ vs. $\{3,4,5\}$ cleanly!
- **Kirchhoff Matrix-Tree:** Cofactor $\det(\mathbf{L}^{(0,0)}) = 9.000000$; spectral $\frac{1}{6}(0.438447)(3^3)(4.561553) = \frac{1}{6}(54) = 9.000000$ (directly: 3 spanning trees per triangle $\times$ 1 bridge edge $\times$ 3 $= 9$).
- **Normalized Laplacian $\mathbf{L}_{\mathrm{sym}}$ eigenvalues:** $\{0,\;0.204666,\;1.166667,\;1.5,\;1.5,\;1.628667\}$.
- **Molloy–Reed test:** For $p_1=0.2,\,p_2=0.5,\,p_3=0.3$: $\mathbb{E}[k]=2.1$, $\mathbb{E}[k^2]=4.9 > 2\mathbb{E}[k]=4.2 \implies$ **giant component exists**.

---

## `08.5` Semi-Supervised Graph Learning: Harmonic Laplacian Interpolation (LI) vs LKI

Given $N = l + u$ points ordered as labeled $L = \{1,\dots,l\}$ with labels $\mathbf{y}_L \in \{-1,+1\}^l$ and unlabeled $U = \{l+1,\dots,N\}$, form the **symmetrized $k$-NN adjacency matrix** $\mathbf{W}$ (excluding self-loops: $W_{ij}=W_{ji}=1$ if $j\in\mathcal{N}_k(i)$ or $i\in\mathcal{N}_k(j)$, else $0$), degree matrix $\mathbf{D}=\mathrm{diag}(\mathbf{W}\mathbf{1}_N)$, and unnormalized Laplacian $\mathbf{L} = \mathbf{D} - \mathbf{W}$, partitioned into blocks:
$$\mathbf{L} = \begin{pmatrix} \mathbf{L}_{LL} & \mathbf{L}_{LU} \\ \mathbf{L}_{UL} & \mathbf{L}_{UU} \end{pmatrix}.$$

### 1. Harmonic Laplacian Interpolation (LI)

LI minimizes the graph Dirichlet energy $\mathbf{v}^\top\mathbf{L}\mathbf{v} = \frac{1}{2}\sum_{i,j} W_{ij}(v_i-v_j)^2$ subject to hard constraints $\mathbf{v}_L = \mathbf{y}_L$. Setting the gradient with respect to $\mathbf{v}_U$ to zero gives:
$$\nabla_{\mathbf{v}_U}(\mathbf{v}^\top\mathbf{L}\mathbf{v}) = 2(\mathbf{L}_{UU}\mathbf{v}_U + \mathbf{L}_{UL}\mathbf{y}_L) = \mathbf{0} \;\Longrightarrow\; \mathbf{L}_{UU}\mathbf{v}_U^{\mathrm{LI}} = -\mathbf{L}_{UL}\mathbf{y}_L.$$
Because $\mathbf{L}_{UU} = \mathbf{D}_{UU} - \mathbf{W}_{UU}$, this is identical to the **discrete harmonic property** $v_i = \frac{1}{k_i}\sum_{j} W_{ij} v_j$ for all $i\in U$ — i.e., $(\mathbf{I}-\mathbf{P}_{UU})\mathbf{v}_U = \mathbf{P}_{UL}\mathbf{y}_L$ from `4F7` §3.1! If every connected component contains at least one labeled node, $\mathbf{L}_{UU}\succ\mathbf{0}$ is strictly positive-definite (proof: if $\mathbf{v}_U^\top\mathbf{L}_{UU}\mathbf{v}_U = 0$, extending $\mathbf{v}_U$ by $\mathbf{v}_L=\mathbf{0}$ gives $\mathbf{v}^\top\mathbf{L}\mathbf{v}=0$, so $\mathbf{v}$ is constant on each component and hence $\mathbf{0}$ everywhere). Predictions are $\hat{y}_i = \mathrm{sign}(v_i^{\mathrm{LI}})$.

### 2. Laplacian Kernel Interpolation (LKI)

Let $\mathbf{L}^+ = \sum_{j:\,\lambda_j > 0} \lambda_j^{-1}\mathbf{u}_j\mathbf{u}_j^\top$ be the Moore–Penrose pseudoinverse of $\mathbf{L}$ (serving as a PSD reproducing kernel on the zero-mean subspace $\mathbf{1}_N^\perp$). Restricting to labeled nodes defines the kernel Gram matrix $\mathbf{K}_{LL} = (\mathbf{L}^+)_{LL} \in \mathbb{R}^{l\times l}$. LKI computes:
$$\boldsymbol{\alpha} = \mathbf{K}_{LL}^+\mathbf{y}_L \in \mathbb{R}^l, \qquad \mathbf{v}^{\mathrm{LKI}} = (\mathbf{L}^+)_{:,L}\,\boldsymbol{\alpha} = \sum_{i=1}^l \alpha_i\,(\mathbf{L}^+)\mathbf{e}_i \in \mathbb{R}^N,$$
where $\mathbf{e}_i\in\mathbb{R}^N$ is the $i$-th standard basis vector. Predictions are $\hat{y}_i = \mathrm{sign}(v_i^{\mathrm{LKI}})$.

### 3. Exact Theoretical Relationship: LI vs. LKI

**Theorem 8.5.1 (Zero-Mean Equivalence & Constant Shift).** On a connected graph with labeled set $L\ne\emptyset$ and $U\ne\emptyset$, LKI uniquely solves the **zero-mean-constrained** Dirichlet problem:
$$\mathbf{v}^{\mathrm{LKI}} = \arg\min_{\mathbf{v}\in\mathbb{R}^N} \mathbf{v}^\top\mathbf{L}\mathbf{v} \qquad \text{s.t.} \quad \mathbf{v}_L = \mathbf{y}_L, \quad \mathbf{1}_N^\top\mathbf{v} = 0.$$
Consequently, letting $\mu = \frac{1}{N}\mathbf{1}_l^\top\boldsymbol{\alpha}$ be the Lagrange multiplier for $\mathbf{1}_N^\top\mathbf{v}=0$:
$$\mathbf{v}_U^{\mathrm{LKI}} = \mathbf{v}_U^{\mathrm{LI}} - \mu\,\mathbf{L}_{UU}^{-1}\mathbf{1}_U.$$
*Proof.* Since $\mathbf{L}^+\mathbf{1}_N = \mathbf{0}$, $\mathbf{1}_N^\top\mathbf{v}^{\mathrm{LKI}} = 0$ holds automatically. Moreover, $\mathbf{L}\mathbf{L}^+ = \mathbf{I}_N - \frac{1}{N}\mathbf{1}_N\mathbf{1}_N^\top$ (the orthogonal projector onto $\mathbf{1}_N^\perp$). Thus for every unlabeled node $i\in U$:
$$(\mathbf{L}\mathbf{v}^{\mathrm{LKI}})_i = \mathbf{e}_i^\top\!\left(\mathbf{I}_N - \frac{1}{N}\mathbf{1}_N\mathbf{1}_N^\top\right)\!\begin{pmatrix}\boldsymbol{\alpha}\\\mathbf{0}_U\end{pmatrix} = -\frac{\mathbf{1}_l^\top\boldsymbol{\alpha}}{N} = -\mu,$$
so $\mathbf{L}_{UU}\mathbf{v}_U^{\mathrm{LKI}} + \mathbf{L}_{UL}\mathbf{y}_L = -\mu\mathbf{1}_U$. Subtracting $\mathbf{L}_{UU}\mathbf{v}_U^{\mathrm{LI}} + \mathbf{L}_{UL}\mathbf{y}_L = \mathbf{0}$ yields $\mathbf{v}_U^{\mathrm{LKI}} - \mathbf{v}_U^{\mathrm{LI}} = -\mu\mathbf{L}_{UU}^{-1}\mathbf{1}_U$. (Note: on a connected graph with $U\ne\emptyset$, $\mathbf{K}_{LL}$ is invertible because $\mathbf{c}^\top\mathbf{K}_{LL}\mathbf{c}=0 \implies (\mathbf{c},\mathbf{0}_U)^\top \in \mathrm{span}(\mathbf{1}_N) \implies \mathbf{c}=\mathbf{0}$, so $\mathbf{v}_L^{\mathrm{LKI}}=\mathbf{y}_L$ holds identically.) $\square$

- **Practical implication:** When the labeled set is balanced and symmetrically placed ($\mathbf{1}_N^\top\mathbf{v}^{\mathrm{LI}}=0$), $\mu=0$ and **LI $\equiv$ LKI**. When class labels are imbalanced (or many labeled points sit in one cluster), LKI forces the global mean to $0$ (shifting unlabeled scores toward the *minority* class — helpful when true classes are balanced overall, harmful when true unlabeled priors match the labeled imbalance!).

### 4. Critical Audit of Upstream Bugs (`E-P0-31`)

In `UCL-MSc-DSML/COMP0078/Coursework 2/Part 2 - Laplacian Interpolation.ipynb`, **three critical bugs** break both algorithms:
1. `compute_weight_KNN(X_train, X_test, k=3)` **ignores `k`** and hardcodes `idx[i][1:4]` (and fails to guard self-loops against floating-point ties via `np.fill_diagonal(D, np.inf)`).
2. `LI` computes `L = D - W` and **never uses it**, running only **1 single Gauss–Seidel pass** instead of solving $\mathbf{L}_{UU}\mathbf{v}_U = -\mathbf{L}_{UL}\mathbf{y}_L$.
3. `LKI` forms the upper-triangular half-adjacency `E` instead of standard basis vectors $\mathbf{e}_i$, computing `alpha[i] * E[i].T @ L_plus` instead of `alpha[i] * L_plus[:, i]`.

### Worked Example 8.5 *(LI vs. LKI on a 5-Node Unweighted Path)*
Consider the path $0\text{—}1\text{—}2\text{—}3\text{—}4$ ($N=5$).
- **Case A (Balanced: $L=\{0,4\},\;\mathbf{y}_L=(+1,-1)^\top$):**
  - $\mathbf{v}^{\mathrm{LI}} = (1.0,\,0.5,\,0.0,\,-0.5,\,-1.0)^\top$ (sum $= 0$).
  - $\boldsymbol{\alpha} = (0.5,-0.5)^\top$, $\mu=0$, and $\mathbf{v}^{\mathrm{LKI}} = (1.0,\,0.5,\,0.0,\,-0.5,\,-1.0)^\top = \mathbf{v}^{\mathrm{LI}}$ identically!
- **Case B (Unbalanced: $L=\{0,1,4\},\;\mathbf{y}_L=(+1,+1,-1)^\top$, $U=\{2,3\}$):**
  - **LI:** $\mathbf{L}_{UU}=\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$, $-\mathbf{L}_{UL}\mathbf{y}_L=(1,-1)^\top \implies \mathbf{v}_U^{\mathrm{LI}}=(\tfrac{1}{3},-\tfrac{1}{3})^\top$, so $\mathbf{v}^{\mathrm{LI}}=(1,\,1,\,\tfrac{1}{3},\,-\tfrac{1}{3},\,-1)^\top$ (sum $=+1$, Dirichlet energy $=1.333333$).
  - **LKI:** $\boldsymbol{\alpha}=(0.5,\,1.666667,\,0.333333)^\top$, $\mu = \frac{2.5}{5} = 0.500000$, and $\mathbf{v}^{\mathrm{LKI}}=(1,\,1,\,-0.166667,\,-0.833333,\,-1)^\top$ (sum $=0$, Dirichlet energy $=1.833333$).
  - **Exact shift check:** $(\mathbf{L}\mathbf{v}^{\mathrm{LKI}})_U = (-0.5,\,-0.5)^\top = -\mu\mathbf{1}_U$, and $\mathbf{v}_U^{\mathrm{LKI}} - \mathbf{v}_U^{\mathrm{LI}} = (-0.5,\,-0.5)^\top = -\mu\mathbf{L}_{UU}^{-1}\mathbf{1}_U$! Notice node $2$ flips sign from $+0.333$ (LI) to $-0.167$ (LKI)!

---

## Companion Lab (`L10`): Clustering, Multivariate MoG EM & Laplacian Interpolation

> **Sources:** `mphil-intro-module/clustering_and_em/{clustering_k_means,clustering_k_means_images,clust_mog}.ipynb`, `UCL-MSc-DSML/COMP0078/Coursework 2/Part 2 - Laplacian Interpolation.ipynb`.  
> **Stack:** Python 3 (`numpy`, `scipy.linalg`, `PIL`, `matplotlib`).  
> **Runtime Tag:** `[RUNTIME UNVERIFIED — offline VM]` — Syntax-checked via `ast.parse` and `py_compile` and audited against deprecated APIs; execute locally once scientific packages are installed.  
> **Errata Fixed:** `E-P0-07` (`free_energy()` normalizer $(2\pi)^{D/2}|\boldsymbol{\Sigma}_k|^{1/2}$), `E-P0-31` (`compute_weight_knn` honoring `k`, exact linear solve for LI, basis-vector $\mathbf{e}_i$ LKI), `E-P1-04` (modern NumPy 2.x APIs).

### Setup & Self-Contained Synthetic Data Generator
Use real upstream files (`clustering_2d.npy`, `clust_kmeans_pathology.npy`, `dtrain13_{50..400}.csv`) when present, or the deterministic synthetic generators below:

```python
import numpy as np


def make_synthetic_gmm_2d(seed: int = 10, n_samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic standardized 2D 3-cluster dataset matching clustering_datagen.py."""
    rng = np.random.default_rng(seed)
    means = np.array([[10.0, 10.0], [5.0, 13.0], [6.0, 2.0]])
    covs = np.array([
        [[1.5, 0.0], [0.0, 1.5]],
        [[1.0, 0.9], [0.9, 1.0]],
        [[1.5, 0.5], [0.5, 1.5]],
    ])
    y = rng.choice(3, size=n_samples, p=[0.4, 0.3, 0.3])
    X = np.array([rng.multivariate_normal(means[k], covs[k]) for k in y], dtype=np.float64)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


def make_synthetic_pathology_2d(seed: int = 0, n_samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Anisotropic middle cluster flanked by spherical blobs (clustering_datagen_pathology.py)."""
    rng = np.random.default_rng(seed)
    means = np.array([[-4.0, -2.5], [0.0, 0.0], [4.0, 2.5]])
    covs = np.array([
        [[0.2, 0.0], [0.0, 0.2]],
        [[10.0, 0.0], [0.0, 0.1]],
        [[0.2, 0.0], [0.0, 0.2]],
    ])
    y = rng.choice(3, size=n_samples, p=[0.25, 0.5, 0.25])
    X = np.array([rng.multivariate_normal(means[k], covs[k]) for k in y], dtype=np.float64)
    return X, y


def make_synthetic_two_moons_graph(seed: int = 0, n_samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic binary {-1, +1} manifold dataset mirroring USPS 1-vs-3 structure."""
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    t1 = rng.uniform(0.0, np.pi, size=half)
    t2 = rng.uniform(0.0, np.pi, size=n_samples - half)
    X1 = np.column_stack([np.cos(t1), np.sin(t1)]) + rng.normal(0.0, 0.08, (half, 2))
    X2 = np.column_stack([1.0 - np.cos(t2), 0.5 - np.sin(t2)]) + rng.normal(0.0, 0.08, (n_samples - half, 2))
    X = np.vstack([X1, X2]).astype(np.float64)
    y = np.concatenate([np.ones(half), -np.ones(n_samples - half)])
    return X, y
```

### Milestone 1 — Vectorized $K$-Means, $K$-Means++ & RGB Quantization Bit-Rate
- **Goal:** Implement `kmeans_plusplus_init(X, K, rng)`, `k_means(X, K, max_steps=100, mu_init=None, seed=0)`, and `rgb_compression_stats(height, width, K)`.
- **Expected shapes:** `X`: `(N, D)`, `R`: `(N, K)` one-hot rows (`R.sum(axis=1) == 1`), `mus`: `(K, D)`, `losses`: list of floats of length $\le \text{max\_steps}+1$.
- **Hints:**
  1. Notice in upstream `clustering_k_means_images.ipynb` C6/C8 that `mu_init` had shape `(K, 1)` instead of `(K, D)` and was ignored inside `k_means` because `s` was initialized randomly! Initialize `R` from `mu_init` first (assignment step), not randomly.
  2. Guard empty clusters (`N_k == 0`) by re-seeding the centroid to the point with maximum squared distance to its assigned centroid.
  3. Compute squared distances cleanly via `np.sum((X[:, None, :] - mus[None, :, :]) ** 2, axis=2)` (`(N, K)`).
  4. Return both continuous `24*K + N*np.log2(K)` and fixed-width `24*K + N*int(np.ceil(np.log2(K)))` bits.

### Milestone 2 — Multivariate MoG EM with Log-Sum-Exp & Exact Free Energy (`E-P0-07`)
- **Goal:** Implement `free_energy(X, R, mus, pis, covs)`, `mog_e_step(X, mus, pis, covs)`, `mog_m_step(X, R, reg=1e-6)`, and `mog_em(X, K, mu_init, pi_init, cov_init, max_steps=30, reg=1e-6)`.
- **Expected shapes:** `X`: `(N, D)`, `R`: `(N, K)` (`R.sum(axis=1) ≈ 1`), `mus`: `(K, D)`, `pis`: `(K,)`, `covs`: `(K, D, D)`, `elbo_hist`: list of floats (nats).
- **Hints:**
  1. Use `np.linalg.slogdet(covs[k])` to compute `log_det_k` stably, and include **`-0.5 * D * np.log(2.0 * np.pi) - 0.5 * log_det_k`** inside both `mog_e_step` and `free_energy`.
  2. Stabilize responsibilities using the log-sum-exp trick: `shift = log_joint.max(axis=1, keepdims=True)`.
  3. Compute full covariance updates using `np.einsum('nk,nkd,nke->kde', R, diff, diff) / N_k[:, None, None]`, adding `reg * np.eye(D)` to prevent singularity collapse.
  4. Verify monotonic ascent: `elbo_hist[t+1] >= elbo_hist[t] - 1e-8` at every E- and M-step, and compare `k_means` vs. `mog_em` on `make_synthetic_pathology_2d()`.

### Milestone 3 — Fixed Symmetrized $k$-NN Graph, Exact LI & LKI (`E-P0-31`)
- **Goal:** Implement `compute_weight_knn(X, k=3)`, `laplacian_interpolation(X_train, X_test, y_train, y_test, k=3)`, `laplacian_kernel_interpolation(X_train, X_test, y_train, y_test, k=3)`, and a 20-run evaluation harness.
- **Expected shapes:** `X_train`: `(l, D)`, `X_test`: `(u, D)`, `W, D_mat, L`: `(l+u, l+u)`, `v`: `(l+u,)`.
- **Hints:**
  1. Compute squared distances `dist_sq = np.clip(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0, None)`. **Call `np.fill_diagonal(dist_sq, np.inf)`** before `np.argsort`, then take `idx[i, :k]` — honoring `k` strictly and preventing self-loops!
  2. Symmetrize `W[i, nbrs] = 1.0; W[nbrs, i] = 1.0`.
  3. In **LI**, form `L_UU = L[l:, l:]`, `L_UL = L[l:, :l]`, and solve `L_UU @ v_U = -L_UL @ y_train` via `scipy.linalg.solve(..., assume_a="pos")` (with `np.linalg.lstsq` fallback if a component has no labeled nodes).
  4. In **LKI**, compute `L_plus = np.linalg.pinv(L)`, `K_LL = L_plus[:l, :l]`, `alpha = np.linalg.pinv(K_LL) @ y_train`, and `v = L_plus[:, :l] @ alpha` (which equals $\sum_{i=0}^{l-1} \alpha_i \mathbf{L}^+ \mathbf{e}_i$).

---

### Separate Verification & Reference `SOLUTIONS` Check (`L10`)

<details>
<summary><strong>Click to reveal reference implementations & automated assertions (try Milestones 1–3 first!)</strong></summary>

```python
import numpy as np
from scipy.linalg import solve as sp_solve


def kmeans_plusplus_init(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """K-means++ D^2 seeding (fixes E-P0-13)."""
    N, D = X.shape
    centers = np.empty((K, D), dtype=np.float64)
    centers[0] = X[rng.integers(N)]
    for k in range(1, K):
        dist_sq = np.sum((X[:, None, :] - centers[None, :k, :]) ** 2, axis=2)
        min_d2 = dist_sq.min(axis=1)
        total = min_d2.sum()
        probs = np.full(N, 1.0 / N) if total == 0.0 else min_d2 / total
        centers[k] = X[rng.choice(N, p=probs)]
    return centers


def k_means(
    X: np.ndarray,
    K: int,
    max_steps: int = 100,
    mu_init: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Vectorized Lloyd's K-means with empty-cluster guard."""
    N, D = X.shape
    rng = np.random.default_rng(seed)
    mus = kmeans_plusplus_init(X, K, rng) if mu_init is None else np.array(mu_init, dtype=np.float64, copy=True)
    assert mus.shape == (K, D), f"Expected mu_init shape ({K}, {D}), got {mus.shape}"

    R = np.zeros((N, K), dtype=np.float64)
    prev_idx: np.ndarray | None = None
    losses: list[float] = []

    for _ in range(max_steps):
        dist_sq = np.sum((X[:, None, :] - mus[None, :, :]) ** 2, axis=2)
        idx = np.argmin(dist_sq, axis=1)
        R.fill(0.0)
        R[np.arange(N), idx] = 1.0
        losses.append(float(np.sum(dist_sq[np.arange(N), idx])))

        if prev_idx is not None and np.array_equal(idx, prev_idx):
            break
        prev_idx = idx.copy()

        counts = R.sum(axis=0)
        new_mus = mus.copy()
        for k in range(K):
            if counts[k] > 0:
                new_mus[k] = X[idx == k].mean(axis=0)
            else:
                far_idx = int(np.argmax(dist_sq[np.arange(N), idx]))
                new_mus[k] = X[far_idx]
        mus = new_mus

    return R, mus, losses


def rgb_compression_stats(height: int, width: int, K: int) -> dict[str, float]:
    """Exact continuous & fixed-width RGB quantization bit-rates."""
    N = height * width
    raw = 24.0 * N
    cont = 24.0 * K + N * float(np.log2(K))
    fixed = 24.0 * K + N * int(np.ceil(np.log2(K)))
    return {"raw_bits": raw, "cont_bits": cont, "fixed_bits": fixed, "cont_pct": 100.0 * cont / raw, "fixed_pct": 100.0 * fixed / raw}


def _log_gaussian_matrix(X: np.ndarray, mus: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Compute log N(x_n | mu_k, Sigma_k) with exact (2*pi)^(D/2)|Sigma_k|^(1/2) normalizer."""
    N, D = X.shape
    K = mus.shape[0]
    log_probs = np.empty((N, K), dtype=np.float64)
    const = -0.5 * D * np.log(2.0 * np.pi)
    for k in range(K):
        diff = X - mus[k]
        sign, log_det = np.linalg.slogdet(covs[k])
        if sign <= 0:
            raise ValueError(f"Covariance matrix for component {k} is not positive definite.")
        sol = np.linalg.solve(covs[k], diff.T)  # (D, N)
        maha = np.sum(diff.T * sol, axis=0)     # (N,)
        log_probs[:, k] = const - 0.5 * log_det - 0.5 * maha
    return log_probs


def free_energy(
    X: np.ndarray,
    R: np.ndarray,
    mus: np.ndarray,
    pis: np.ndarray,
    covs: np.ndarray,
) -> float:
    """Exact ELBO / Free Energy in nats (fixes E-P0-07 normalizer)."""
    log_joint = _log_gaussian_matrix(X, mus, covs) + np.log(np.clip(pis, 1e-300, None))[None, :]
    safe_R = np.clip(R, 1e-300, None)
    return float(np.sum(R * (log_joint - np.log(safe_R))))


def mog_em(
    X: np.ndarray,
    K: int,
    mu_init: np.ndarray,
    pi_init: np.ndarray,
    cov_init: np.ndarray,
    max_steps: int = 30,
    reg: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Multivariate GMM EM with exact monotonic ELBO tracking."""
    N, D = X.shape
    mus = np.array(mu_init, dtype=np.float64, copy=True)
    pis = np.array(pi_init, dtype=np.float64, copy=True)
    covs = np.array(cov_init, dtype=np.float64, copy=True)
    R = np.full((N, K), 1.0 / K, dtype=np.float64)
    elbo_hist: list[float] = [free_energy(X, R, mus, pis, covs)]
    eye_D = np.eye(D, dtype=np.float64)

    for _ in range(max_steps):
        # E-step (log-sum-exp stabilized)
        log_joint = _log_gaussian_matrix(X, mus, covs) + np.log(np.clip(pis, 1e-300, None))[None, :]
        shift = log_joint.max(axis=1, keepdims=True)
        log_norm = shift + np.log(np.sum(np.exp(log_joint - shift), axis=1, keepdims=True))
        R = np.exp(log_joint - log_norm)
        elbo_hist.append(free_energy(X, R, mus, pis, covs))

        # M-step (vectorized via einsum)
        N_k = np.maximum(R.sum(axis=0), 1e-12)
        pis = N_k / N
        mus = (R.T @ X) / N_k[:, None]
        diff = X[:, None, :] - mus[None, :, :]  # (N, K, D)
        covs = np.einsum("nk,nkd,nke->kde", R, diff, diff) / N_k[:, None, None]
        covs = covs + reg * eye_D[None, :, :]
        elbo_hist.append(free_energy(X, R, mus, pis, covs))

    return R, mus, pis, covs, elbo_hist


def compute_weight_knn(X: np.ndarray, k: int = 3) -> np.ndarray:
    """Symmetrized k-NN binary adjacency matrix (honors k, excludes self-loops; fixes E-P0-31)."""
    N = X.shape[0]
    sq = np.sum(X * X, axis=1)
    dist_sq = np.clip(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0, None)
    np.fill_diagonal(dist_sq, np.inf)
    idx = np.argsort(dist_sq, axis=1)[:, :k]
    W = np.zeros((N, N), dtype=np.float64)
    rows = np.arange(N)[:, None]
    W[rows, idx] = 1.0
    W[idx, rows] = 1.0
    return W


def laplacian_interpolation(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    k: int = 3,
) -> tuple[float, np.ndarray]:
    """Exact harmonic LI solving L_UU v_U = -L_UL y_L (fixes E-P0-31)."""
    X = np.vstack([X_train, X_test])
    l = len(y_train)
    W = compute_weight_knn(X, k=k)
    L = np.diag(W.sum(axis=1)) - W
    L_UU = L[l:, l:]
    rhs = -L[l:, :l] @ y_train
    try:
        v_U = sp_solve(L_UU, rhs, assume_a="pos")
    except np.linalg.LinAlgError:
        v_U, *_ = np.linalg.lstsq(L_UU, rhs, rcond=None)
    v = np.concatenate([y_train.astype(np.float64), v_U])
    err = float(np.mean(np.sign(v[l:]) != y_test))
    return err, v


def laplacian_kernel_interpolation(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    k: int = 3,
) -> tuple[float, np.ndarray]:
    """Exact LKI via Moore-Penrose pseudoinverse L^+ basis columns (fixes E-P0-31)."""
    X = np.vstack([X_train, X_test])
    l = len(y_train)
    W = compute_weight_knn(X, k=k)
    L = np.diag(W.sum(axis=1)) - W
    L_plus = np.linalg.pinv(L)
    K_LL = L_plus[:l, :l]
    alpha = np.linalg.pinv(K_LL) @ y_train
    v = L_plus[:, :l] @ alpha
    err = float(np.mean(np.sign(v[l:]) != y_test))
    return err, v


def verify_lab10() -> None:
    """Automated verification suite for Lab L10."""
    X, _ = make_synthetic_gmm_2d(seed=10, n_samples=100)
    # Milestone 1: K-means
    R_km, mus_km, losses = k_means(X, K=3, max_steps=50, seed=0)
    assert R_km.shape == (100, 3) and mus_km.shape == (3, 2)
    assert np.allclose(R_km.sum(axis=1), 1.0)
    assert all(losses[i + 1] <= losses[i] + 1e-10 for i in range(len(losses) - 1))
    stats = rgb_compression_stats(1920, 1080, 5)
    assert abs(stats["cont_pct"] - 9.6749) < 1e-3

    # Milestone 2: GMM EM monotonic ELBO
    mu_init = np.array([[-0.5, -1.5], [-0.5, 1.0], [1.0, 0.75]])
    pi_init = np.full(3, 1.0 / 3.0)
    cov_init = np.stack([np.eye(2)] * 3)
    R_em, mus_em, pis_em, covs_em, elbo_hist = mog_em(X, 3, mu_init, pi_init, cov_init, max_steps=15)
    assert R_em.shape == (100, 3) and covs_em.shape == (3, 2, 2)
    assert np.allclose(R_em.sum(axis=1), 1.0)
    assert np.isclose(pis_em.sum(), 1.0)
    assert all(elbo_hist[i + 1] >= elbo_hist[i] - 1e-8 for i in range(len(elbo_hist) - 1))

    # Milestone 3: LI & LKI exactness on synthetic two-moons
    Xm, ym = make_synthetic_two_moons_graph(seed=0, n_samples=60)
    train_idx = np.array([0, 1, 2, 30, 31, 32])
    test_idx = np.setdiff1d(np.arange(60), train_idx)
    X_tr, y_tr = Xm[train_idx], ym[train_idx]
    X_te, y_te = Xm[test_idx], ym[test_idx]
    W = compute_weight_knn(np.vstack([X_tr, X_te]), k=5)
    assert np.allclose(W, W.T) and np.allclose(np.diag(W), 0.0)
    L = np.diag(W.sum(axis=1)) - W
    _, v_li = laplacian_interpolation(X_tr, X_te, y_tr, y_te, k=5)
    _, v_lki = laplacian_kernel_interpolation(X_tr, X_te, y_tr, y_te, k=5)
    assert np.allclose(v_li[:len(y_tr)], y_tr)
    assert np.max(np.abs((L @ v_li)[len(y_tr):])) < 1e-9
    assert abs(v_lki.sum()) < 1e-9
    print("Lab L10 verification passed!")
```
</details>

---

## `08.Q` "Watch Out!" Pitfall Box & End-of-Chapter Worked Q&A

> **Watch Out! — Seven Classic `M08` Pitfalls**
> 1. **Anisotropic $K$-means pathology:** Euclidean distortion imposes spherical Voronoi boundaries; elongated clusters get sliced apart by neighboring compact clusters.
> 2. **$K$-means++ linear vs. squared distance:** Always weight candidates by $D(\mathbf{x}_i)^2$, not $D(\mathbf{x}_i)$.
> 3. **GMM normalizer & singularity collapse:** Dropping $(2\pi)^{D/2}|\boldsymbol{\Sigma}_k|^{1/2}$ biases the ELBO (and shifts responsibilities when $|\boldsymbol{\Sigma}_k|$ varies); unregularized MLE diverges to $+\infty$ if a component collapses onto a single point.
> 4. **Symmetric matrix derivative factor:** Treating $\boldsymbol{\Sigma}$ as unconstrained gives $\frac{\partial\ln|\boldsymbol{\Sigma}|}{\partial\boldsymbol{\Sigma}}=\boldsymbol{\Sigma}^{-\top}$; stationary equations agree with the symmetric-constrained derivative ($2\boldsymbol{\Sigma}^{-1}-\mathrm{diag}(\boldsymbol{\Sigma}^{-1})$), *except* in raw gradient-descent step sizes.
> 5. **EM label permutation & saddles:** GMMs have $K!$ equivalent permuted maxima and can converge to bad local optima or saddles (Louis' identity adds $+\mathbf{I}_{\mathrm{miss}}\succeq\mathbf{0}$ to $\nabla^2\mathcal{Q}$).
> 6. **Missing $\frac{1}{2}$ in Laplacian quadratic form:** $\mathbf{v}^\top\mathbf{L}\mathbf{v} = \frac{1}{2}\sum_{i,j} W_{ij}(v_i-v_j)^2 = \sum_{\{i,j\}\in E} W_{ij}(v_i-v_j)^2$.
> 7. **Graph interpolation bugs:** In `compute_weight_knn`, always exclude self-loops (`diag = inf`) and honor `k`; in `LKI`, multiply by pseudoinverse columns $(\mathbf{L}^+)_{:,L}$ (never adjacency `E`), and remember LKI enforces $\mathbf{1}_N^\top\mathbf{v}=0$.

### Q1 *($K$-Means Coordinate Descent)*
Run Lloyd's $K$-means ($K=2$) on 1D points $\{1, 2, 4, 10, 11\}$ starting from poor centroids $\mu_1^{(0)}=1,\;\mu_2^{(0)}=2$. Report assignments, updated centroids, and distortion $\mathcal{C}$ at every iteration until convergence.

**Worked Answer:**
- *Iter 0:* $\mathbf{s}=[0,1,1,1,1]$, $\mathcal{C}_{\mathrm{assign}} = 0+0+4+64+81 = 149.0000$. Update: $\mu_1=1.0000,\;\mu_2=\frac{2+4+10+11}{4}=6.7500$, $\mathcal{C}_{\mathrm{update}} = 58.7500$.
- *Iter 1:* $\mathbf{s}=[0,0,1,1,1]$, $\mathcal{C}_{\mathrm{assign}} = 37.1875$. Update: $\mu_1=1.5000,\;\mu_2=8.3333$, $\mathcal{C}_{\mathrm{update}} = 29.1667$.
- *Iter 2:* $\mathbf{s}=[0,0,0,1,1]$, $\mathcal{C}_{\mathrm{assign}} = 16.6389$. Update: $\mu_1=2.3333,\;\mu_2=10.5000$, $\mathcal{C}_{\mathrm{update}} = 5.1667$.
- *Iter 3:* $\mathbf{s}=[0,0,0,1,1]$ unchanged $\implies$ **converged** with $\mathcal{C} = 5.1667$.

### Q2 *(RGB Quantization Bit-Rate)*
An $800\times 600$ 24-bit RGB image is compressed with $K$-means. Compute raw bits, compressed bits, and compression ratios at $K=8$ and $K=16$ using $B = 24K + N\log_2 K$.

**Worked Answer:**
$N = 800\times 600 = 480{,}000$, $B_{\mathrm{raw}} = 24N = 11{,}520{,}000$ bits.
- $K=8$ ($\log_2 8 = 3$): $B = 192 + 1{,}440{,}000 = 1{,}440{,}192$ bits ($12.5017\%$).
- $K=16$ ($\log_2 16 = 4$): $B = 384 + 1{,}920{,}000 = 1{,}920{,}384$ bits ($16.6700\%$).

### Q3 *(KL Divergence Asymmetry & Units)*
For $q = (0.5, 0.5)$ and $p = (0.9, 0.1)$, compute both $D_{\mathrm{KL}}(q\|p)$ and $D_{\mathrm{KL}}(p\|q)$ in **nats** and **bits**.

**Worked Answer:**
- $D_{\mathrm{KL}}(q\|p) = 0.5\ln\frac{0.5}{0.9} + 0.5\ln\frac{0.5}{0.1} = 0.510826\text{ nats} = 0.736966\text{ bits}$.
- $D_{\mathrm{KL}}(p\|q) = 0.9\ln\frac{0.9}{0.5} + 0.1\ln\frac{0.1}{0.5} = 0.368064\text{ nats} = 0.531004\text{ bits}$.
Both are strictly positive and unequal ($0.510826 \ne 0.368064$).

### Q4 *(Diagnosing `clust_mog.ipynb` `free_energy()` Bias — `E-P0-07`)*
The upstream `free_energy()` uses prefactor $(2\pi|\boldsymbol{\Sigma}_k|)^{-1}$ instead of $(2\pi)^{-D/2}|\boldsymbol{\Sigma}_k|^{-1/2}$. Compute the exact per-point log-normalizer bias for (a) $D=2,\;\boldsymbol{\Sigma}=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ and (b) $D=3,\;|\boldsymbol{\Sigma}|=8$.

**Worked Answer:**
Bias $= \left(\frac{D}{2}-1\right)\ln(2\pi) - \frac{1}{2}\ln|\boldsymbol{\Sigma}|$.
- (a) $D=2,\;|\boldsymbol{\Sigma}|=3$: true $= -2.387183$, buggy $= -2.936489$, bias $= -\frac{1}{2}\ln 3 = -0.549306\text{ nats}$.
- (b) $D=3,\;|\boldsymbol{\Sigma}|=8$: true $= -3.796536$, buggy $= -3.917319$, bias $= 0.5\ln(2\pi) - 0.5\ln 8 = -0.120782\text{ nats}$.

### Q5 *(Matrix Calculus for Precision)*
Let $\boldsymbol{\Sigma} = \begin{pmatrix} 4 & 1 \\ 1 & 3 \end{pmatrix}$. Compute $\frac{\partial\ln|\boldsymbol{\Sigma}|}{\partial\boldsymbol{\Sigma}}$ and $\frac{\partial}{\partial\boldsymbol{\Sigma}}\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\mathbf{M})$ at $\mathbf{M} = \boldsymbol{\Sigma}$.

**Worked Answer:**
$|\boldsymbol{\Sigma}| = 12 - 1 = 11$, so $\boldsymbol{\Sigma}^{-1} = \frac{1}{11}\begin{pmatrix} 3 & -1 \\ -1 & 4 \end{pmatrix} = \begin{pmatrix} 0.272727 & -0.090909 \\ -0.090909 & 0.363636 \end{pmatrix}$.
- $\frac{\partial\ln|\boldsymbol{\Sigma}|}{\partial\boldsymbol{\Sigma}} = \boldsymbol{\Sigma}^{-1}$.
- $\frac{\partial}{\partial\boldsymbol{\Sigma}}\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\mathbf{M})\big|_{\mathbf{M}=\boldsymbol{\Sigma}} = -\boldsymbol{\Sigma}^{-1}\boldsymbol{\Sigma}\boldsymbol{\Sigma}^{-1} = -\boldsymbol{\Sigma}^{-1}$ (so $\frac{\partial}{\partial\boldsymbol{\Sigma}}(-\frac{1}{2}\ln|\boldsymbol{\Sigma}| - \frac{1}{2}\mathrm{tr}(\boldsymbol{\Sigma}^{-1}\mathbf{M})) = \mathbf{0}$ at $\boldsymbol{\Sigma}=\mathbf{M}$!).

### Q6 *(Classical MDS on an Equilateral Triangle)*
Three points form an equilateral triangle of side length $2$. Compute $\mathbf{D}^{(2)}$, the double-centered matrix $\mathbf{B} = -\frac{1}{2}\mathbf{J}\mathbf{D}^{(2)}\mathbf{J}$, and its eigenvalues.

**Worked Answer:**
$\mathbf{D}^{(2)} = \begin{pmatrix}0&4&4\\4&0&4\\4&4&0\end{pmatrix}$. Since every row/column mean is $8/3$ and the grand mean is $8/3$:
$$\mathbf{B} = \begin{pmatrix} 4/3 & -2/3 & -2/3 \\ -2/3 & 4/3 & -2/3 \\ -2/3 & -2/3 & 4/3 \end{pmatrix} = 2\mathbf{J}_3.$$
Since $\mathbf{J}_3$ is a rank-2 orthogonal projector, the eigenvalues of $\mathbf{B}$ are $\{0,\;2,\;2\}$, recovering the exact 2D equilateral triangle (distance squared between any two vertices $= 4/3 + 4/3 - 2(-2/3) = 4$).

### Q7 *(pPCA MLE & Shrinkage)*
For $D=4$, $K=2$, sample covariance $\mathbf{S}$ has eigenvalues $(10, 6, 3, 1)$. Compute $\hat{\sigma}_{\mathrm{ML}}^2$, the singular values of $\widehat{\mathbf{W}}_{\mathrm{ML}}$, and the two posterior-reconstruction shrinkage factors.

**Worked Answer:**
- $\hat{\sigma}_{\mathrm{ML}}^2 = \frac{3 + 1}{4 - 2} = 2.000000$.
- Singular values: $\sqrt{10-2} = 2\sqrt{2} \approx 2.828427$, and $\sqrt{6-2} = 2.000000$.
- Reconstruction shrinkage factors: $\frac{\lambda_1-\hat{\sigma}_{\mathrm{ML}}^2}{\lambda_1} = \frac{8}{10} = 0.800000$ and $\frac{\lambda_2-\hat{\sigma}_{\mathrm{ML}}^2}{\lambda_2} = \frac{4}{6} \approx 0.666667$.

### Q8 *(Kirchhoff's Matrix-Tree & Deletion–Contraction)*
Compute the number of spanning trees $t(K_4)$ and $t(K_4\setminus e)$ (the diamond graph) using both the cofactor and spectral formulas, and verify deletion–contraction $t(K_4) = t(K_4\setminus e) + t(K_4/e)$.

**Worked Answer:**
- $K_4$: $\mathbf{L}$ eigenvalues $\{0,4,4,4\} \implies t(K_4) = \frac{1}{4}(4^3) = 16$ (cofactor $=16$).
- Diamond ($K_4\setminus e$): $\mathbf{L}$ eigenvalues $\{0,2,4,4\} \implies t(K_4\setminus e) = \frac{1}{4}(2\cdot 4\cdot 4) = 8$ (cofactor $=8$).
- Contraction ($K_4/e$): 3-node multigraph with edge weights $(2,2,1)$, Laplacian $\begin{pmatrix}3&-2&-1\\-2&4&-2\\-1&-2&3\end{pmatrix}$, cofactor $\det\begin{pmatrix}4&-2\\-2&3\end{pmatrix} = 12 - 4 = 8$.
- Check: $t(K_4\setminus e) + t(K_4/e) = 8 + 8 = 16 = t(K_4)$.

### Q9 *(Erdős–Rényi Poisson Limit & Critical Borel Law)*
For a large Poisson random graph with mean degree $\bar{k}=2$: (a) compute the asymptotic expected counts of triangles and 4-cycles, and solve numerically for the giant-component fraction $S = 1 - u$. (b) At criticality ($\bar{k}=1$), evaluate the exact Borel probability $\pi(s)$ vs. Stirling approximation $\frac{1}{\sqrt{2\pi}}s^{-3/2}$ at $s=1,2,4$.

**Worked Answer:**
- (a) $\mathbb{E}[\#\text{tri}] = \frac{2^3}{6} = \frac{4}{3} \approx 1.333333$; $\mathbb{E}[\#\text{4-cyc}] = \frac{2^4}{8} = 2.000000$. Fixed-point iteration of $w = g_p(w) = e^{\bar{k}(w-1)} = e^{2(w-1)}$ converges to $w = u \approx 0.203188$, giving giant-component fraction $S = 1 - u \approx 0.796812$ ($79.7\%$).
- (b) At $\bar{k}=1$:
  - $s=1$: exact $e^{-1} = 0.367879$, Stirling $0.398942$.
  - $s=2$: exact $2e^{-2}/2 = 0.135335$, Stirling $0.141047$.
  - $s=4$: exact $4^3 e^{-4}/24 = 0.048842$, Stirling $0.049868$.

### Q10 *(Weighted Harmonic LI vs. LKI)*
Consider the 4-node weighted path $0\overset{2}{\text{—}}1\overset{1}{\text{—}}2\overset{2}{\text{—}}3$ with labeled nodes $L=\{0,3\}$ and $\mathbf{y}_L = (+1, -1)^\top$. Find $\mathbf{v}^{\mathrm{LI}}$, $\mathbf{v}^{\mathrm{LKI}}$, and $\boldsymbol{\alpha}$.

**Worked Answer:**
Effective conductances are $(2, 1, 2)$, so resistances are $(0.5, 1.0, 0.5)$ (total $2.0$). By voltage division (or solving $\mathbf{L}_{UU}=\begin{pmatrix}3&-1\\-1&3\end{pmatrix}$ against $-\mathbf{L}_{UL}\mathbf{y}_L=(2,-2)^\top$):
- $\mathbf{v}^{\mathrm{LI}} = (1.0,\,0.5,\,-0.5,\,-1.0)^\top$ (zero sum!).
- Since $\mathbf{1}_4^\top\mathbf{v}^{\mathrm{LI}}=0$, $\mathbf{v}^{\mathrm{LKI}} = \mathbf{v}^{\mathrm{LI}} = (1.0,\,0.5,\,-0.5,\,-1.0)^\top$, with boundary currents $\boldsymbol{\alpha} = \mathbf{L}\mathbf{v}|_L = (+1.0, -1.0)^\top$.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/MLMI1_Introduction_to_Machine_Learning/` | `04_Clustering.ipynb` (4 cells), `05_EM_Algorithm.ipynb` (5 cells) | `images/image01.png`–`image16.png` (16 PNGs); notebooks `01–03, 06` (covered in other chapters) |
| `MLMI/MLMI4_Advanced_Machine_Learning/` | `1_Non_Linear_Dimensionality_Reduction.ipynb` (7 cells) + `image1_03.png`, `image1_04.png`, `image1_05.png` (3 taxonomy icons visually inspected) | `image1_01.png`, `image1_02.png`, `image1_06.png`, `figures.pptx`; `0_Introduction.ipynb` |
| `mphil-intro-module/clustering_and_em/` | 4 `.ipynb` (`clustering_intro`, `clustering_k_means`, `clustering_k_means_images`, `clust_mog`) + 4 `.py` (`clustering_datagen`, `clustering_datagen_pathology`, `clustering_intro_example`, `clustering_kmeans_pathologies`) | 3 `.py` (`clust_convergence_animation`, `clust_kmeans_fail_ex`, `clust_permutted_mog`), 3 `.npy`, 10 photos, 8 figures |
| `Part-IIB-Notes/` | `4F7_networks.tex` (all 337 lines) | `4F7_networks.pdf` (210 KB) |
| `UCL-MSc-DSML/COMP0078 Supervised Learning/` | `Coursework 2/Part 2 - Laplacian Interpolation.ipynb` (19 cells), `Converting dat files into csv.ipynb` (7 cells) | **14 PDFs** (`report.pdf` etc.); `dtrain13_*.dat`/`.csv` datasets; other CW notebooks covered in Ch. 06–07 |
| `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/` | `lecture-notes-official/comp0086-lecture-slides.pdf` (**targeted pages 66–85 & 115–135** extracted via pure-Python `zlib` stream parser) | Remaining slide pages (pp. 1–65, 86–114, 136–287) & **6 non-lecture PDFs** (4 past papers, `summative-questions.pdf`, `summative-report.pdf`) |
| Pruned duplicates (per `00_SYLLABUS.md`) | — | `Part-IIA-Notes/3F8/Unsupervised Learning.md`; `comp0137/02_PracticalMixGauss/` & `MoGCribSheet.pdf` (retained in Ch. 16) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 08 |
|---|---|---|
| `E-P0-07` | `mphil-intro-module/clustering_and_em/clust_mog.ipynb` C4, C5, C7, C8 | Corrected KL proof conclusion from "maximum" to **strict global minimum** ($\delta^2 D_{\mathrm{KL}}/\delta q^2 = 1/q > 0$); fixed missing minus sign in C5 KL definition; restored exact multivariate normalizer $(2\pi)^{-D/2}|\boldsymbol{\Sigma}_k|^{-1/2}$ in §08.2.4, Worked Example 8.2, Exercise Q4, and Lab `L10` `free_energy()` / `mog_em()`. |
| `E-P0-13` | `MLMI/MLMI1/04_Clustering.ipynb` C3; `MLMI/MLMI4/1_Non_Linear_Dimensionality_Reduction.ipynb` C5 | Fixed $K$-means++ seeding probability from linear $d(\mathcal{M}, \mathbf{x}_i)$ to squared **$D(\mathbf{x}_i)^2$** (§08.1.3); fixed pPCA MLE from $\sigma^{\mathrm{ML}}$ to **$\hat{\sigma}_{\mathrm{ML}}^2 = \frac{1}{D-K}\sum_{k=K+1}^D \lambda_k$** (§08.3.5). |
| `E-P0-31` | `UCL-MSc-DSML/COMP0078/Coursework 2/Part 2 - Laplacian Interpolation.ipynb` C8, C10, C12 | Fixed `compute_weight_knn` to honor `k` and exclude self-loops (`diag = inf`); replaced 1-pass Gauss–Seidel in `LI` with exact linear solve $\mathbf{L}_{UU}\mathbf{v}_U = -\mathbf{L}_{UL}\mathbf{y}_L$; replaced half-adjacency `E` in `LKI` with basis-column pseudoinverse $(\mathbf{L}^+)_{:,L}(\mathbf{L}^+_{LL})^+\mathbf{y}_L$ (§08.5 & Lab `L10`). |
| `E-P1-04` | NumPy 2.x removals | Verified zero deprecated `np.int`, `np.float`, `np.bool`, `np.NAN`, `np.matrix`, `np.trapz` usages across Lab `L10`. |
| `E-P1-15` | `comp0086` (6 non-lecture PDFs), `DSML/COMP0078` (14 PDFs) | All unread PDFs kept tagged `[UNVERIFIED / SKIPPED]`. |

### C. Additional Inline Source Errata Fixed Directly From Source Files
- **`mphil-intro-module/clustering_and_em/clustering_k_means_images.ipynb`:** C1 prose drops $N$ (`24K + log_2 K` → $24K + N\log_2 K$) and truncates $4.1668\%$ to `4.16%`; C6/C8 pass `mu_init` of shape `(K, 1)` instead of `(K, D)` and C4 ignores `mu_init` via random membership init (fixed in Lab `L10`).
- **`mphil-intro-module/clustering_and_em/clust_mog.ipynb`:** C6 proof omits $\mathbf{u}_d^\top\frac{\partial\mathbf{u}_d}{\partial x} = 0$ (closed in Lemma 8.0.1) and contains a sign typo inside the substituted trace (`+ 1/2 Tr(-...)` instead of `+ 1/2 Tr(+...)`).
- **`MLMI/MLMI4/1_Non_Linear_Dimensionality_Reduction.ipynb`:** C3 writes `"N eigenvectors"` instead of **$K$ eigenvectors**; C5 GP-LVM MAP objective drops the factor $D$ multiplying $-\frac{1}{2}\ln|\mathbf{K}_y(\mathbf{Z})|$.
- **`Part-IIB-Notes/4F7_networks.tex`:** L58 writes $W_{ij}=A_{ij}/k_j$ instead of row-stochastic $P_{ij}=A_{ij}/k_i$; L181 drops the factor $\frac{1}{2}$ in $\frac{1}{2}\sum_{i,j} A_{ij}(x_i-x_j)^2 = \mathbf{x}^\top\mathbf{L}\mathbf{x}$; L328 writes $w_{rs}$ instead of $\omega_{rs}$ (and omits $i\ne j$); L199/L201 reuse $\lambda$ for mean degree (renamed $\bar{k}$ here).
- **`comp0086-lecture-slides.pdf` p. 132:** Hessian claim that $\nabla^2\mathcal{Q}\prec 0 \implies \nabla^2\ell\prec 0$ overlooks the sign of the missing-information term ($+\mathbf{I}_{\mathrm{miss}}\succeq\mathbf{0}$ in Louis' identity); corrected with Neal & Hinton's joint-maximum theorem in §08.2.3.

### D. Verification Environment Note
- **Offline VM constraint:** Only Python 3.12 stdlib (plus `PIL`) is available; `numpy`, `scipy`, `pandas`, and `matplotlib` are not installed (no `pip`/`apt`). All numerical results in Worked Examples 8.0–8.5 and Exercises Q1–Q10 were computed and asserted via pure Python 3.12 stdlib (`/tmp/m08_verify/verify_m08_math.py`). All Python code blocks in Lab `L10` were verified via `ast.parse` and `py_compile` and audited for deprecated APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
