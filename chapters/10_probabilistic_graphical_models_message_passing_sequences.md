# Chapter 10 — Probabilistic Graphical Models, Message Passing & Structured Sequences

> **Module:** `M10` (Part III — Bayesian Inference & Probabilistic Models) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.5 h | **Lab Time:** 3.0 h | **Companion Lab:** `L12` (*LGSSM Kalman/RTS Smoother & Viterbi Stereo MRF*)

### Prerequisites
- **Chapter 02 (`M02`):** probability axioms, sum/product/Bayes rules, discrete & continuous random variables, conditional independence basics, discrete Markov chains, and stationary distributions.
- **Chapter 08 (`M08`):** matrix calculus ($\partial\mathrm{tr}(\mathbf{A}\mathbf{B})/\partial\mathbf{A} = \mathbf{B}^\top$, $\partial\ln|\boldsymbol{\Sigma}|/\partial\boldsymbol{\Sigma} = \boldsymbol{\Sigma}^{-1}$), EM free-energy/ELBO lower bound via Jensen's inequality.
- **Chapter 09 (`M09`):** multivariate Gaussian identities (marginalization, Schur-complement conditioning, completing the square, precision matrix $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$), Bayes' rule, and model evidence.
- Everything additional — d-separation, Hammersley–Clifford factorization, bipartite factor graphs, exact Sum–Product / Max–Sum message passing, dynamic programming, and log-sum-exp arithmetic — is introduced self-contained in **§10.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Specify **Bayesian Networks (DAGs)** and **Markov Networks (MRFs)**, verify conditional independence via **d-separation** and **undirected graph separation**, convert BNs to MNs via **moralization**, prove the **sparse Gaussian precision theorem** ($\Lambda_{ij} = 0 \iff x_i \perp x_j \mid \mathbf{x}_{\setminus\{i,j\}}$), and formulate the **binary Ising model** for image denoising.
2. Construct **bipartite factor graphs** (including the TrueSkill rating graph), derive and execute exact **Sum–Product Belief Propagation** and **Max–Sum MAP** on trees, and apply **ICM**, **local Markov-blanket Gibbs sampling**, and **Mean-Field Variational Bayes (MF-VB)** to cyclic 2D Ising grids.
3. Derive **log-domain Forward–Backward** and **Viterbi** dynamic programming for discrete **HMMs** (fixing the backward-index bug `E-P0-13`), compute Baum–Welch EM updates, diagnose the **Label Bias Problem** in **MEMMs**, and derive **Linear-Chain** and **General Sequence CRFs**.
4. Derive the exact **Kalman Filter**, **Rauch–Tung–Striebel (RTS) Smoother**, and **lag-one cross-covariance $\mathbf{V}_{t+1,t\mid T}$** (proving equivalence between the direct RTS form and the Shumway–Stoffer backward recursion), plus closed-form **LGSSM EM M-step** updates.
5. Complete **Companion Lab `L12`**, resolving all flagged upstream bugs in `ssm_kalman.py` (`E-P2-13`) and `05_GraphicalModels/functions.py` (`E-P0-27`).

---

## `10.0` Prerequisite Bridge: Conditional Independence, Factor Graphs & Dynamic Programming

### Unified Notation Bridge

Several `M10` source repositories clash severely on latent vs. observed variable names (notably a 3-way conflict in LGSSMs). This chapter strictly enforces `02_NOTATION_AND_ANNOTATIONS.md`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Vectors & matrices | Column vectors $\mathbf{x}, \mathbf{z} \in \mathbb{R}^D$; matrices $\mathbf{A}, \mathbf{C}, \mathbf{Q}, \mathbf{R}, \boldsymbol{\Sigma}, \boldsymbol{\Lambda}$; transpose $\top$ | `MLMI`: mixed `A^T`, plain $x_t$ |
| **HMM / LGSSM** latent vs. observation | Latent **$\mathbf{z}_t \in \mathbb{R}^K$** (HMM: $z_t \in \{1,\dots,K\}$); Observation **$\mathbf{x}_t \in \mathbb{R}^D$** | `comp0086/ssm_kalman.{py,m}`: $y_t$ latent / $x_t$ obs; `MLMI1/06`: $x_t$ latent / $y_t$ obs; `MLMI/4F10/01`: $q_t$ latent / $\mathbf{x}_t$ obs; `comp0086` slides (LGSSM): $\mathbf{z}_t/\mathbf{x}_t$ (matches canonical); `comp0086` slides (HMM): $s_t/\mathbf{x}_t$; `comp0137` (Prince): $w_n/x_n$ |
| LGSSM parameters | Dynamics $\mathbf{A}\in\mathbb{R}^{K\times K}, \mathbf{Q}\in\mathbb{R}^{K\times K}$; Emission $\mathbf{C}\in\mathbb{R}^{D\times K}, \mathbf{R}\in\mathbb{R}^{D\times D}$; Initial $\boldsymbol{\mu}_1\in\mathbb{R}^K, \mathbf{V}_1\in\mathbb{R}^{K\times K}$ | `4F10/01`: $\boldsymbol{\Sigma}_{\boldsymbol{\nu}}, \boldsymbol{\Sigma}_{\boldsymbol{\epsilon}}$; `ssm_kalman`: `y_init, Q_init` |
| Discrete HMM parameters | Initial $\boldsymbol{\pi}\in\Delta_K$; Transition $\mathbf{A}\in\mathbb{R}^{K\times K}$ with $A_{ij} = P(z_t=j\mid z_{t-1}=i)$; Emission $b_j(\mathbf{x}_t) = p(\mathbf{x}_t\mid z_t=j)$ | `MLMI1/06`: $T_{k,l}, S_{l,k}$ (column-stochastic!); `comp0086` slides: $\Phi_{ij}$ transition, $A_j(x_t)$ emission |
| **Ising MRF** latent vs. observation | Latent spins $z_i \in \{-1, +1\}$; noisy pixels $x_i$; symmetric weights $w_{ij} = w_{ji}$; log-likelihood $L_i(z_i)$ | `mlphysical/notes/02_evidence.pdf`: $x_i$ latent / $y_i$ observed |
| Posterior moments (LGSSM) | Filtered $\hat{\mathbf{z}}_{t\mid t}, \mathbf{V}_{t\mid t}$; Predicted $\hat{\mathbf{z}}_{t\mid t-1}, \mathbf{V}_{t\mid t-1}$; Smoothed $\hat{\mathbf{z}}_{t\mid T}, \mathbf{V}_{t\mid T}$; Lag-one $\mathbf{V}_{t+1,t\mid T}$ | `ssm_kalman` / Orbanz slides: $\hat{\mathbf{y}}_t^t, \hat{\mathbf{y}}_t^T, \mathbf{V}_{\text{joint}}$ |
| Information & divergence | Natural log $\ln$ (**nats** explicitly stated); $D_{\mathrm{KL}}(q\|p)$; ELBO $\mathcal{L}(q,\boldsymbol{\theta}) = \mathbb{E}_q[\ln p(\mathbf{x},\mathbf{z}\mid\boldsymbol{\theta})] - \mathbb{E}_q[\ln q(\mathbf{z})]$ | `02_evidence.pdf`: $\mathrm{KL}$, $\log$; `comp0086` slides: $\mathcal{F}(q,\theta)$ |
| Precision matrix | $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$ with entries $\Lambda_{ij}$ | `4F10/01`: $\lambda_{i,j}$ (avoid clash with CRF weights $\lambda_m$ and AR(1) $\lambda_{\mathrm{AR}}$) |

*(Note: In `L12` Python code, we preserve parameter docstrings mapping textbook `z` to upstream `ssm_kalman.py`'s `y` only in a compatibility note, while using canonical `z` and `x` everywhere in new textbook implementations.)*

### 1. Conditional Independence (CI)
Random variables (or sets of variables) $A$ and $B$ are **conditionally independent given $C$**, written $A \perp B \mid C$, if and only if
$$p(A, B \mid C) = p(A \mid C)\,p(B \mid C) \quad \Longleftrightarrow \quad p(A \mid B, C) = p(A \mid C)$$
for all values with $p(C) > 0$. Equivalently, the joint factors as $p(A, B, C) = g(A, C)\,h(B, C)$ for some non-negative functions $g, h$.

*Why it matters:* An unstructured joint distribution over $N$ binary variables requires $2^N - 1$ independent parameters (e.g., $2^{100} \approx 1.27\times 10^{30}$ for a $10\times 10$ binary image). Exploiting CI via graphical factorization reduces both storage and inference cost from exponential to polynomial in the largest clique or treewidth.

### 2. Dynamic Programming (DP) & Optimal Substructure
A sequence optimization or summation problem exhibits **optimal substructure** if an optimal (or marginal) quantity at step $t$ depends only on the optimal (or marginal) quantities at step $t-1$ through a bounded state variable $z_{t-1} \in \{1,\dots,K\}$. DP trades time for memoized table storage:
- Naive sequence summation/maximization: $\mathcal{O}(K^T)$ operations.
- DP forward/backward recursion on a chain of length $T$: **$\mathcal{O}(TK^2)$** time and **$\mathcal{O}(TK)$** memory (or $\mathcal{O}(K)$ if only the final likelihood is needed).

### 3. Log-Sum-Exp Numerical Stability
Multiplying $T$ probabilities $p_t \in (0, 1)$ underflows IEEE 754 `float64` (minimum normal $\approx 2.23\times 10^{-308}$) quickly for $T \gtrsim 1000$. Working in natural-log space (**nats**) converts products to sums, and requires computing $\ln\sum_{k=1}^K e^{a_k}$ stably via the **log-sum-exp** shift trick:
$$\operatorname{lse}(a_1, \dots, a_K) \equiv \ln \sum_{k=1}^K e^{a_k} = m + \ln \sum_{k=1}^K e^{a_k - m}, \qquad m = \max_{1 \le k \le K} a_k.$$
Because every exponent satisfies $a_k - m \le 0$, no term overflows, and at least one term equals $e^0 = 1$, preventing total underflow.

*Worked mini-check:* For $\mathbf{a} = (-1000, -1001, -1002)$, direct `exp(-1000)` underflows to `0.0` giving `-inf`. With $m = -1000$:
$$\operatorname{lse}(\mathbf{a}) = -1000 + \ln\!\left(e^0 + e^{-1} + e^{-2}\right) = -1000 + \ln(1.503215) = -999.592394.$$

### 4. Partitioned Multivariate Gaussian Identities & Schur Complement (Recap of `M09`)
Let $\mathbf{u} = \begin{pmatrix} \mathbf{u}_A \\ \mathbf{u}_B \end{pmatrix} \sim \mathcal{N}\!\left(\begin{pmatrix} \boldsymbol{\mu}_A \\ \boldsymbol{\mu}_B \end{pmatrix}, \begin{pmatrix} \boldsymbol{\Sigma}_{AA} & \boldsymbol{\Sigma}_{AB} \\ \boldsymbol{\Sigma}_{BA} & \boldsymbol{\Sigma}_{BB} \end{pmatrix}\right)$ with $\boldsymbol{\Sigma}_{BA} = \boldsymbol{\Sigma}_{AB}^\top$ and precision $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1} = \begin{pmatrix} \boldsymbol{\Lambda}_{AA} & \boldsymbol{\Lambda}_{AB} \\ \boldsymbol{\Lambda}_{BA} & \boldsymbol{\Lambda}_{BB} \end{pmatrix}$. Then:
1. **Marginal:** $\mathbf{u}_A \sim \mathcal{N}(\boldsymbol{\mu}_A, \boldsymbol{\Sigma}_{AA})$.
2. **Conditional (moment form):**
   $$\mathbf{u}_A \mid \mathbf{u}_B \sim \mathcal{N}\!\left(\boldsymbol{\mu}_A + \boldsymbol{\Sigma}_{AB}\boldsymbol{\Sigma}_{BB}^{-1}(\mathbf{u}_B - \boldsymbol{\mu}_B),\; \boldsymbol{\Sigma}_{AA} - \boldsymbol{\Sigma}_{AB}\boldsymbol{\Sigma}_{BB}^{-1}\boldsymbol{\Sigma}_{BA}\right).$$
3. **Conditional (precision form):** Using the block inverse Schur-complement identity,
   $$\boldsymbol{\Lambda}_{AA} = \left(\boldsymbol{\Sigma}_{AA} - \boldsymbol{\Sigma}_{AB}\boldsymbol{\Sigma}_{BB}^{-1}\boldsymbol{\Sigma}_{BA}\right)^{-1},$$
   so the conditional precision of $\mathbf{u}_A \mid \mathbf{u}_B$ is simply the upper-left subblock $\boldsymbol{\Lambda}_{AA}$ of the joint precision matrix.

---

## `10.1` Bayesian Networks (DAGs, d-Separation), Markov Networks (Cliques, Sparse Gaussian Precision) & Ising Model

A **Probabilistic Graphical Model (PGM)** pairs a graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, whose vertices $\mathcal{V} = \{1,\dots,d\}$ represent random variables $X_1,\dots,X_d$, with a family of probability distributions that factorize according to $\mathcal{G}$.

### 10.1.1 Bayesian Networks (Directed Acyclic Graphs)

A **Bayesian Network (BN)** is defined on a **directed acyclic graph (DAG)** $\mathcal{G}$. Ordering vertices topologically ($X_i$ precedes all its descendants), the chain rule combined with the Markov assumption gives the **DAG factorization**:
$$p(X_1, \dots, X_d) = \prod_{i=1}^d p\!\left(X_i \mid \mathrm{PA}^{\mathcal{G}}_{X_i}\right),$$
where $\mathrm{PA}^{\mathcal{G}}_{X_i}$ denotes the set of parents of $X_i$ in $\mathcal{G}$. Each factor is a normalized **conditional probability distribution (CPD)** (or table, CPT, for discrete variables), so $\sum_{x_i} p(x_i \mid \mathrm{PA}^{\mathcal{G}}_{X_i}) = 1$ automatically ensures the full joint sums to $1$ with no global partition function needed.

**Local Markov property:** Every node is conditionally independent of its non-descendants $\mathrm{ND}^{\mathcal{G}}_{X_i}$ given its parents:
$$X_i \perp \mathrm{ND}^{\mathcal{G}}_{X_i} \mid \mathrm{PA}^{\mathcal{G}}_{X_i}.$$

**Parameter savings:** For $d$ binary variables where each node has at most $p$ parents, a full joint requires $2^d - 1$ parameters, whereas a BN requires at most $d \cdot 2^p$. For $d = 6$ binary variables:
- Full joint: $2^6 - 1 = 63$ parameters.
- Chain BN ($X_1 \to X_2 \to \dots \to X_6$, $p=1$): $1 + 5\times 2 = 11$ parameters.
- $2\times 3$ directed grid BN (parent counts $[0,1,1,1,2,2]$): $1 + 2 + 2 + 2 + 4 + 4 = 15$ parameters (or $17$ with three 2-parent nodes $[0,1,1,2,2,2]$).

#### Complete d-Separation Rules (Global CI in DAGs)
To test whether $A \perp B \mid C$ holds in *all* distributions factorizing over a DAG $\mathcal{G}$, inspect every **undirected trail (path)** $\pi$ connecting a node in $A$ to a node in $B$. A triple of consecutive nodes $(U, V, W)$ on $\pi$ is **blocked** given observed set $C$ under the following three cases:

| Motif | Directed Structure | $V \notin C$ (and no descendant in $C$) | $V \in C$ (or a descendant of $V$ is in $C$) |
|---|---|---|---|
| **Chain** (head-to-tail) | $U \to V \to W$ | Active (open) | **Blocked** |
| **Fork** (tail-to-tail / common cause) | $U \leftarrow V \to W$ | Active (open) | **Blocked** |
| **Collider** (head-to-head / v-structure) | $U \to V \leftarrow W$ | **Blocked** | **Active** (*explaining away!*) |

A trail $\pi$ is **blocked** by $C$ if *at least one* triple along $\pi$ is blocked. Sets $A$ and $B$ are **d-separated** by $C$ (implying $A \perp B \mid C$) if *every* trail between $A$ and $B$ is blocked by $C$.

*Derivation of the collider rule:* For $U \to V \leftarrow W$, $p(u, v, w) = p(u)p(w)p(v\mid u, w)$. Marginalizing $V$ gives $p(u, w) = p(u)p(w)\sum_v p(v\mid u,w) = p(u)p(w)$, so $U \perp W \mid \emptyset$ (blocked). Conditioning on $V=v$ (or any descendant $D$ of $V$) gives $p(u, w \mid v) \propto p(u)p(w)p(v\mid u, w)$, which generally fails to factorize in $(u, w)$ (active — *explaining away*).

**Markov Blanket in a BN:** The minimal set $\mathrm{MB}(X_i)$ such that $X_i \perp \mathcal{V}\setminus(\{X_i\}\cup \mathrm{MB}(X_i)) \mid \mathrm{MB}(X_i)$ consists of $X_i$'s **parents**, **children**, and **co-parents** (other parents of $X_i$'s children, because observing a child opens the collider trail to its co-parents).

### 10.1.2 Markov Networks (Undirected Graphical Models / MRFs)

A **Markov Network (MN)** or **Markov Random Field (MRF)** uses an **undirected** graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ to encode symmetric dependencies (such as pixel neighborhoods in images).

- **Clique:** A subset of nodes $D \subseteq \mathcal{V}$ in which every pair of distinct nodes is connected by an edge. A **maximal clique** is a clique that cannot be strictly enlarged while remaining fully connected.
- **Gibbs Factorization:** Using strictly positive **clique potential functions** $\psi_c(\mathbf{x}_c) > 0$ over cliques $c \in \mathcal{C}$ (typically the maximal cliques):
  $$p(\mathbf{x}) = \frac{1}{Z} \prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c), \qquad Z = \sum_{\mathbf{x}} \prod_{c \in \mathcal{C}} \psi_c(\mathbf{x}_c),$$
  with $\sum_{\mathbf{x}}$ replaced by $\int d\mathbf{x}$ for continuous variables. Equivalently, writing $\psi_c(\mathbf{x}_c) = \exp(-E_c(\mathbf{x}_c))$ (or $\exp(+s_c(\mathbf{x}_c))$ for log-potentials / compatibility scores), $p(\mathbf{x}) = Z^{-1}\exp\!\left(-\sum_{c\in\mathcal{C}} E_c(\mathbf{x}_c)\right)$ is a **Boltzmann/Gibbs distribution**. The normalizing constant $Z$ is the **partition function** — generally **intractable** to compute directly because summing over all configurations costs $\mathcal{O}(K^N)$.
- **Hammersley–Clifford Theorem:** A strictly positive distribution $p(\mathbf{x}) > 0$ satisfies the pairwise/local/global Markov properties of an undirected graph $\mathcal{G}$ **if and only if** it factorizes as a product of positive potentials over the cliques of $\mathcal{G}$.
- **Global Markov Property:** $A \perp B \mid C$ holds whenever $C$ **graph-separates** $A$ from $B$ — i.e., every undirected path from any node in $A$ to any node in $B$ passes through at least one node in $C$.
- **Markov Blanket in an MN:** Simply the immediate neighborhood $\mathrm{MB}(X_i) = \mathcal{N}(i) = \{j : (i,j)\in\mathcal{E}\}$.
- **Moralization (BN $\to$ MN):** To convert any DAG $\mathcal{G}_{\mathrm{dir}}$ into an undirected MN capturing all its dependencies (possibly losing collider independencies), add undirected edges between all pairs of **co-parents** of every node ("marrying" parents) and drop all arrow directions. Each family $\{X_i\} \cup \mathrm{PA}(X_i)$ becomes a clique carrying potential $\psi_i(x_i, \mathbf{x}_{\mathrm{PA}(i)}) = p(x_i \mid \mathbf{x}_{\mathrm{PA}(i)})$, with $Z = 1$.

> **Expressiveness gap:** Neither DAGs nor MNs strictly subsume the other. A single v-structure $U \to V \leftarrow W$ has no exact undirected MN (moralization adds $(U,W)$, losing $U\perp W$). Conversely, a 4-cycle MRF $X_1 - X_2 - X_3 - X_4 - X_1$ with $X_1 \perp X_3 \mid \{X_2, X_4\}$ and $X_2 \perp X_4 \mid \{X_1, X_3\}$ has no exact DAG (any acyclic orientation creates at least one collider).

### 10.1.3 Theorem: Sparse Gaussian Precision Matrix (Gaussian MRFs)

**Theorem 10.1.1 (Precision Sparsity & Conditional Independence):** Let $\mathbf{x} = (x_1, \dots, x_d)^\top \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ with positive definite covariance $\boldsymbol{\Sigma} \succ \mathbf{0}$ and precision matrix $\boldsymbol{\Lambda} = \boldsymbol{\Sigma}^{-1}$. Then for any distinct $i \ne j$:
$$\Lambda_{ij} = 0 \quad \Longleftrightarrow \quad x_i \perp x_j \mid \mathbf{x}_{\setminus\{i,j\}}.$$

*Proof:* Without loss of generality center $\tilde{\mathbf{x}} = \mathbf{x} - \boldsymbol{\mu}$. Expanding the multivariate Gaussian density (fixing the dropped $d$ and $-\frac{1}{2}$ typos in `MLMI/4F10/01` cell 6):
$$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}} \exp\!\left(-\frac{1}{2}\tilde{\mathbf{x}}^\top \boldsymbol{\Lambda}\tilde{\mathbf{x}}\right) = \frac{|\boldsymbol{\Lambda}|^{1/2}}{(2\pi)^{d/2}} \exp\!\left(-\frac{1}{2}\sum_{i=1}^d \Lambda_{ii}\tilde{x}_i^2 - \sum_{i < j} \Lambda_{ij}\tilde{x}_i\tilde{x}_j\right).$$
Therefore $p(\mathbf{x})$ factors into node potentials $\psi_i(x_i) = \exp(-\frac{1}{2}\Lambda_{ii}\tilde{x}_i^2)$ and pairwise edge potentials $\psi_{ij}(x_i, x_j) = \exp(-\Lambda_{ij}\tilde{x}_i\tilde{x}_j)$ over the edge set $\mathcal{E} = \{(i,j) : i < j,\; \Lambda_{ij} \ne 0\}$.

More directly, let $A = \{i, j\}$ and $B = \mathcal{V}\setminus\{i,j\}$. By the Schur-complement precision identity (§10.0.4), the conditional distribution of $(x_i, x_j) \mid \mathbf{x}_B$ is bivariate Gaussian with precision matrix
$$\boldsymbol{\Lambda}_{AA} = \begin{pmatrix} \Lambda_{ii} & \Lambda_{ij} \\ \Lambda_{ij} & \Lambda_{jj} \end{pmatrix}.$$
Inverting this $2\times 2$ matrix gives the conditional covariance:
$$\boldsymbol{\Sigma}_{A\mid B} = \boldsymbol{\Lambda}_{AA}^{-1} = \frac{1}{\Lambda_{ii}\Lambda_{jj} - \Lambda_{ij}^2} \begin{pmatrix} \Lambda_{jj} & -\Lambda_{ij} \\ -\Lambda_{ij} & \Lambda_{ii} \end{pmatrix},$$
so the partial correlation is $\rho_{ij \mid B} = -\Lambda_{ij} / \sqrt{\Lambda_{ii}\Lambda_{jj}}$. Because two jointly Gaussian variables are independent iff their covariance is zero, $\Lambda_{ij} = 0 \iff \mathrm{Cov}(x_i, x_j \mid \mathbf{x}_B) = 0 \iff x_i \perp x_j \mid \mathbf{x}_B$. $\square$

#### Worked Example 10.1 — $3\times 3$ Gaussian Markov Chain
Consider a zero-mean 3D Gaussian with tridiagonal precision matrix ($\Lambda_{13} = \Lambda_{31} = 0$, encoding the chain $z_1 - z_2 - z_3$):
$$\boldsymbol{\Lambda} = \begin{pmatrix} 2.0 & -1.0 & 0.0 \\ -1.0 & 2.5 & -1.0 \\ 0.0 & -1.0 & 2.0 \end{pmatrix}.$$
Inverting gives the dense covariance matrix:
$$\boldsymbol{\Sigma} = \boldsymbol{\Lambda}^{-1} = \begin{pmatrix} 0.666667 & 0.333333 & 0.166667 \\ 0.333333 & 0.666667 & 0.333333 \\ 0.166667 & 0.333333 & 0.666667 \end{pmatrix}.$$
- **Marginal correlation:** $\rho_{13} = \Sigma_{13} / \sqrt{\Sigma_{11}\Sigma_{33}} = 0.166667 / 0.666667 = \mathbf{0.250000} \ne 0$ ($z_1$ and $z_3$ are *marginally dependent*).
- **Conditional covariance given $z_2$:**
  $$\Sigma_{13\mid 2} = \Sigma_{13} - \frac{\Sigma_{12}\Sigma_{23}}{\Sigma_{22}} = 0.166667 - \frac{0.333333^2}{0.666667} = \mathbf{0.000000},$$
  $$\boldsymbol{\Sigma}_{\{1,3\}\mid 2} = \begin{pmatrix} 0.500000 & 0.000000 \\ 0.000000 & 0.500000 \end{pmatrix} = \boldsymbol{\Lambda}_{\{1,3\},\{1,3\}}^{-1}.$$
  Zero in $\boldsymbol{\Lambda}$ encodes conditional independence even when $\boldsymbol{\Sigma}$ is completely dense.

### 10.1.4 Binary Ising Model for Image Denoising
Following `mlphysical/notes/02_evidence.pdf` (Part II), adopt canonical textbook symbols: let latent binary pixels be $z_i \in \{-1, +1\}$ ($i = 1, \dots, N$, where $+1$ = white, $-1$ = black) on a 2D lattice with undirected edge set $\mathcal{E}$ (e.g., 4-neighborhood), and observed noisy grayscale pixels be $x_i$.

1. **Ising Prior (encouraging spatial smoothness):**
   $$p(\mathbf{z}) = \frac{1}{Z_0} \exp\!\big(E_0(\mathbf{z})\big), \qquad E_0(\mathbf{z}) = \sum_{\{i,j\}\in\mathcal{E}} w_{ij} z_i z_j = \frac{1}{2}\sum_{i=1}^N \sum_{j\in\mathcal{N}(i)} w_{ij} z_i z_j,$$
   with symmetric couplings $w_{ij} = w_{ji} > 0$. *(Erratum note `E-P0-19`: `02_evidence.pdf` p. 11 Eq. (3) omits the $\frac{1}{2}$ when double-summing over $i$ and $j\in\mathcal{N}(i)$; writing $\sum_{\{i,j\}\in\mathcal{E}}$ counts each undirected edge exactly once and makes the conditional derivation below exact.)* When $z_i = z_j$, $z_i z_j = +1$ increases log-probability by $+w_{ij}$; disagreement subtracts $w_{ij}$.

2. **Factorized Observation Likelihood:**
   $$p(\mathbf{x} \mid \mathbf{z}) = \prod_{i=1}^N p(x_i \mid z_i) = \frac{1}{Z_1} \exp\!\left(\sum_{i=1}^N L_i(z_i)\right),$$
   where two standard local log-likelihoods are:
   - **Additive Gaussian noise** ($x_i \mid z_i \sim \mathcal{N}(\mu(z_i), \sigma_n^2)$ with $\mu(+1)=1, \mu(-1)=0$): $L_i(z_i) = -\frac{(x_i - \mu(z_i))^2}{2\sigma_n^2}$.
   - **Binary symmetric / salt-and-pepper flip noise** (pixel flipped with probability $\epsilon \in (0, 0.5)$ for binary $x_i \in \{-1, +1\}$): $L_i(z_i) = \ln(1-\epsilon)$ if $x_i = z_i$, else $\ln\epsilon$, so $\frac{1}{2}(L_i(+1) - L_i(-1)) = \frac{1}{2}x_i\ln\!\frac{1-\epsilon}{\epsilon}$.

3. **Joint Distribution & Intractable Posterior:**
   $$p(\mathbf{z}, \mathbf{x}) = \frac{1}{Z_0 Z_1} \exp\!\left(\sum_{i=1}^N L_i(z_i) + \sum_{\{i,j\}\in\mathcal{E}} w_{ij} z_i z_j\right), \qquad p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{z}, \mathbf{x})}{\sum_{\mathbf{z}\in\{-1,+1\}^N} p(\mathbf{z}, \mathbf{x})}.$$
   Even a $10\times 10$ image requires $2^{100}$ terms in the posterior denominator — forcing approximate inference (§10.2).

#### Worked Example 10.2 — Exact $2\times 2$ Ising Prior Partition Function
For a $2\times 2$ lattice ($N=4$ spins, $2^4=16$ states) with 4 undirected edges $\mathcal{E}=\{(1,2),(1,3),(2,4),(3,4)\}$ and uniform coupling $w_{ij} = 0.5$:
- **2 states** (all $+1$ or all $-1$): 4 agreeing edges $\Rightarrow E_0 = 4(0.5) = +2.0$, weight $e^{2} \approx 7.389056$.
- **2 states** (checkerboards): 4 disagreeing edges $\Rightarrow E_0 = 4(-0.5) = -2.0$, weight $e^{-2} \approx 0.135335$.
- **12 states** (3-and-1 or striped 2-and-2): 2 agreeing & 2 disagreeing edges $\Rightarrow E_0 = 0.0$, weight $e^0 = 1.0$.

Summing gives $Z_0 = 2 e^{2} + 12 + 2 e^{-2} = 4\cosh(2) + 12 = \mathbf{27.048783}$. Thus $P(\text{all }+1) = e^2 / Z_0 = \mathbf{0.273175}$ vs. $P(\text{checkerboard}) = e^{-2} / Z_0 = \mathbf{0.005003}$ — over $54\times$ preference for smooth states.

---

## `10.2` Factor Graphs, Sum–Product Belief Propagation & Mean-Field VB / ICM on Ising Denoising

### 10.2.1 Bipartite Factor Graphs

A **factor graph** is an undirected bipartite graph $\mathcal{G}_F = (\mathcal{V}, \mathcal{F}, \mathcal{E})$ representing the factorization
$$p(\mathbf{z}) = \frac{1}{Z} \prod_{a \in \mathcal{F}} f_a(\mathbf{z}_a),$$
with **variable nodes** $z_i \in \mathcal{V}$ (drawn as circles), **factor nodes** $f_a \in \mathcal{F}$ (drawn as filled squares), and edges connecting $z_i$ to $f_a$ iff $z_i \in \mathbf{z}_a$.

- **BN $\to$ Factor Graph:** Place one factor node $f_i(z_i, \mathbf{z}_{\mathrm{PA}(i)}) = p(z_i \mid \mathbf{z}_{\mathrm{PA}(i)})$ per variable ($Z=1$).
- **MN $\to$ Factor Graph:** Place one factor node $f_c(\mathbf{z}_c) = \psi_c(\mathbf{z}_c)$ per clique (resolving ambiguity when a 3-clique could mean either one ternary factor or three pairwise factors).
- **Concrete Example — TrueSkill Rating Graph (`MLMI/4F13/03`):** For $G$ games with player skills $w_i \sim \mathcal{N}(\mu_0, \sigma_0^2)$, game $g$ between players $(I_g, J_g)$ introduces latent performance difference $t_g \mid w_{I_g}, w_{J_g} \sim \mathcal{N}(w_{I_g}-w_{J_g}, 1)$ and binary outcome $y_g = \mathrm{sign}(t_g) \in \{-1, +1\}$:
  $$p(\mathbf{w}, \mathbf{t} \mid \mathbf{y}) \propto \left[\prod_i \mathcal{N}(w_i \mid \mu_0, \sigma_0^2)\right] \left[\prod_{g=1}^G \underbrace{\mathcal{N}(t_g \mid w_{I_g}-w_{J_g}, 1)}_{h_g(w_{I_g}, w_{J_g}, t_g)} \underbrace{\mathbb{I}\!\left(y_g = \mathrm{sign}(t_g)\right)}_{o_g(t_g)}\right].$$
  *(Exact Expectation Propagation moment-matching on this non-Gaussian factor graph is deferred to **Chapter 12 (`M12`)**; here note the bipartite structure separates prior, game-coupling, and outcome factors cleanly. Note: `4F13/03` L33 typo `-1 -> Player 1 wins` is corrected to `Player 2 wins`.)*

### 10.2.2 Exact Sum–Product Belief Propagation on Trees

When a factor graph is a **tree** (connected and acyclic — even if the underlying variable graph had cliques that formed local loops, as noted in `comp0137` Deck 11 slide 63), exact marginalization exploits the **distributive law** to convert exponential sums-of-products into local products-of-sums.

Let $\mathcal{N}(i) \subseteq \mathcal{F}$ be the factors neighboring variable $z_i$, and $\mathcal{N}(a) \subseteq \mathcal{V}$ be the variables neighboring factor $f_a$. Define two message types:

1. **Variable-to-factor message** ($z_i \to f_a$):
   $$m_{z_i \to f_a}(z_i) = \prod_{b \in \mathcal{N}(i)\setminus\{a\}} m_{f_b \to z_i}(z_i)$$
   *(Base case: if $z_i$ is a leaf variable with degree $1$, the empty product gives $m_{z_i \to f_a}(z_i) = 1$; if $z_i$ is observed at $\hat{z}_i$, send the indicator $\delta(z_i, \hat{z}_i)$.)*

2. **Factor-to-variable message** ($f_a \to z_i$):
   $$m_{f_a \to z_i}(z_i) = \sum_{\mathbf{z}_a \setminus \{z_i\}} f_a(\mathbf{z}_a) \prod_{j \in \mathcal{N}(a)\setminus\{i\}} m_{z_j \to f_a}(z_j)$$
   *(Base case: if $f_a$ is a leaf unary factor connected only to $z_i$, $m_{f_a \to z_i}(z_i) = f_a(z_i)$.)*

3. **Unnormalized Marginals (after two passes — leaves $\to$ root $\to$ leaves):**
   $$\tilde{p}(z_i) = \prod_{a \in \mathcal{N}(i)} m_{f_a \to z_i}(z_i) = Z\,p(z_i), \qquad p(z_i) = \frac{\tilde{p}(z_i)}{\sum_{z_i'} \tilde{p}(z_i')},$$
   and for any factor clique $\mathbf{z}_a$:
   $$\tilde{p}(\mathbf{z}_a) = f_a(\mathbf{z}_a) \prod_{j \in \mathcal{N}(a)} m_{z_j \to f_a}(z_j) = Z\,p(\mathbf{z}_a).$$

*Exactness proof sketch (induction on subtrees):* Removing edge $(z_i, f_a)$ from a tree splits the graph into two disjoint subtrees: $T_{z_i \to f_a}$ (containing $z_i$) and $T_{f_a \to z_i}$ (containing $f_a$). By structural induction, $m_{z_i \to f_a}(z_i)$ equals the exact sum over all variables strictly inside $T_{z_i \to f_a}$ of the product of all factors inside $T_{z_i \to f_a}$; similarly $m_{f_a \to z_i}(z_i)$ equals the exact sum over all variables strictly inside $T_{f_a \to z_i}$ of the product of all factors inside $T_{f_a \to z_i}$. At node $z_i$, every factor in the tree lies in a unique subtree attached to one neighbor $a \in \mathcal{N}(i)$, so by the distributive law:
$$\sum_{\mathbf{z}\setminus\{z_i\}} \prod_{c\in\mathcal{F}} f_c(\mathbf{z}_c) = \prod_{a\in\mathcal{N}(i)} \left(\sum_{\mathbf{z}_{T_{f_a\to z_i}}\setminus\{z_i\}} \prod_{c\in T_{f_a\to z_i}} f_c(\mathbf{z}_c)\right) = \prod_{a\in\mathcal{N}(i)} m_{f_a\to z_i}(z_i).$$
Therefore $\sum_{z_i} \tilde{p}(z_i) = Z$ identically at *every* variable node $z_i$ (a built-in debugging check!). $\square$

**Max–Sum (MAP) correspondence & Loopy BP:**
- Replacing $(\sum, \times)$ with $(\max, +)$ in natural-log space yields the **Max–Sum algorithm**, which computes the exact MAP configuration $\arg\max_{\mathbf{z}} \ln p(\mathbf{z})$ on trees by storing backpointers at every `max` step. On a chain, Sum–Product reduces to Forward–Backward and Max–Sum reduces to Viterbi (§10.3).
- On graphs **with cycles** (e.g., 2D pixel grids), **Loopy Belief Propagation** iterates the same message updates until approximate convergence. It is neither guaranteed to converge nor exact (cycles double-count evidence), though fixed points correspond to stationary points of the **Bethe free energy**.

#### Worked Example 10.3 — Exact Sum–Product on a 3-Variable Chain
Consider binary chain $z_1 - z_2 - z_3$ ($z_i \in \{0,1\}$) with factor graph $f_1(z_1) - z_1 - f_{12}(z_1,z_2) - z_2 - f_{23}(z_2,z_3) - z_3 - f_3(z_3)$ and potentials:
$$\mathbf{f}_1 = [0.6, 0.4], \quad \mathbf{F}_{12} = \begin{pmatrix} 0.7 & 0.3 \\ 0.2 & 0.8 \end{pmatrix}, \quad \mathbf{F}_{23} = \begin{pmatrix} 0.9 & 0.1 \\ 0.4 & 0.6 \end{pmatrix}, \quad \mathbf{f}_3 = [0.2, 0.8].$$
(Rows index the left variable, columns index the right variable.)

- **Forward pass ($z_1 \to z_3$):**
  - $m_{f_1 \to z_1} = m_{z_1 \to f_{12}} = [0.6, 0.4]$.
  - $m_{f_{12} \to z_2}(0) = 0.7(0.6) + 0.2(0.4) = 0.50$; $m_{f_{12} \to z_2}(1) = 0.3(0.6) + 0.8(0.4) = 0.50 \Rightarrow [0.50, 0.50]$.
  - $m_{z_2 \to f_{23}} = [0.50, 0.50]$.
  - $m_{f_{23} \to z_3}(0) = 0.9(0.5) + 0.4(0.5) = 0.65$; $m_{f_{23} \to z_3}(1) = 0.1(0.5) + 0.6(0.5) = 0.35 \Rightarrow [0.65, 0.35]$.
- **Backward pass ($z_3 \to z_1$):**
  - $m_{f_3 \to z_3} = m_{z_3 \to f_{23}} = [0.2, 0.8]$.
  - $m_{f_{23} \to z_2}(0) = 0.9(0.2) + 0.1(0.8) = 0.26$; $m_{f_{23} \to z_2}(1) = 0.4(0.2) + 0.6(0.8) = 0.56 \Rightarrow [0.26, 0.56]$.
  - $m_{z_2 \to f_{12}} = [0.26, 0.56]$.
  - $m_{f_{12} \to z_1}(0) = 0.7(0.26) + 0.3(0.56) = 0.35$; $m_{f_{12} \to z_1}(1) = 0.2(0.26) + 0.8(0.56) = 0.50 \Rightarrow [0.35, 0.50]$.
- **Marginals & Partition Function Check:**
  - $\tilde{p}(z_1) = [0.6\cdot 0.35,\; 0.4\cdot 0.50] = [0.21, 0.20]$, sum $Z = \mathbf{0.410000} \implies p(z_1) = [\mathbf{0.512195},\; \mathbf{0.487805}]$.
  - $\tilde{p}(z_2) = [0.5\cdot 0.26,\; 0.5\cdot 0.56] = [0.13, 0.28]$, sum $Z = \mathbf{0.410000} \implies p(z_2) = [\mathbf{0.317073},\; \mathbf{0.682927}]$.
  - $\tilde{p}(z_3) = [0.65\cdot 0.2,\; 0.35\cdot 0.8] = [0.13, 0.28]$, sum $Z = \mathbf{0.410000} \implies p(z_3) = [\mathbf{0.317073},\; \mathbf{0.682927}]$.
  - Brute-force enumeration over all $2^3 = 8$ states matches identically to machine precision.
  - Max–Sum MAP configuration is $(1, 1, 1)$ with joint probability $0.4\cdot 0.8\cdot 0.6\cdot 0.8 / 0.41 = \mathbf{0.374634}$.

### 10.2.3 Approximate Inference on the Cyclic 2D Ising Model

On a 2D Ising lattice (§10.1.4), tree BP is no longer exact. Below are the three canonical inference algorithms from `mlphysical/notes/02_evidence.pdf` (Part II), all exploiting the local Markov blanket $\mathcal{N}(i)$.

First, compute the **exact local full conditional**. Factoring out all terms involving $z_i$ from the joint log-probability gives:
$$\ln p(z_i, \mathbf{z}_{\neg i}, \mathbf{x}) = L_i(z_i) + z_i \sum_{j \in \mathcal{N}(i)} w_{ij} z_j + \text{const.},$$
where $\text{const.}$ does not depend on $z_i$. Normalizing over $z_i \in \{-1, +1\}$ and using $\frac{e^a}{e^a + e^b} = \frac{1}{1 + e^{-(a-b)}} = \sigma(a - b)$ yields:
$$P(z_i = +1 \mid \mathbf{z}_{\mathcal{N}(i)}, x_i) = \sigma\!\left(2\sum_{j\in\mathcal{N}(i)} w_{ij} z_j + L_i(+1) - L_i(-1)\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}.$$

#### 1. Iterated Conditional Modes (ICM — Algorithm 1)
Deterministic greedy coordinate ascent on $\ln p(\mathbf{z} \mid \mathbf{x})$:
1. Initialize $\mathbf{z}^{(0)}$ (e.g., thresholded observation $x_i$).
2. Sweep over nodes $i = 1, \dots, N$ and set
   $$z_i \leftarrow \begin{cases} +1 & \text{if } 2\sum_{j\in\mathcal{N}(i)} w_{ij} z_j + L_i(+1) - L_i(-1) > 0, \\ -1 & \text{otherwise.} \end{cases}$$
3. Repeat until a full sweep produces no flips (convergence to a *local* mode of the posterior is guaranteed because the log-joint strictly increases on every flip).

#### 2. Local Markov-Blanket Gibbs Sampling (Algorithms 2–3)
Stochastic MCMC sampling targeting the exact posterior $p(\mathbf{z} \mid \mathbf{x})$:
1. Initialize $\mathbf{z}^{(0)}$.
2. For iteration $\tau = 0, \dots, T-1$ and each node $i = 1, \dots, N$ (systematic or random scan):
   - Compute $p_i = \sigma\!\left(2\sum_{j\in\mathcal{N}(i)} w_{ij} z_j + L_i(+1) - L_i(-1)\right)$ using the most recent neighbor values.
   - Draw $u \sim \mathcal{U}(0, 1)$; set $z_i^{(\tau+1)} = +1$ if $u < p_i$, else $-1$.
3. After burn-in, average samples to estimate marginal posteriors $P(z_i = +1 \mid \mathbf{x}) \approx \frac{1}{S}\sum_s \mathbb{I}(z_i^{(s)} = +1)$. *(Full detailed-balance/ergodicity theory is covered in Chapter 13.)*

#### 3. Mean-Field Variational Bayes (MF-VB — Algorithm 4)
Deterministic approximation minimizing the reverse KL divergence $D_{\mathrm{KL}}(q(\mathbf{z}) \| p(\mathbf{z}\mid\mathbf{x}))$.

**Step 1 — Evidence Lower Bound (ELBO):** For any distribution $q(\mathbf{z})$ with support matching $p$, Jensen's inequality on concave $\ln(\cdot)$ gives:
$$\ln p(\mathbf{x}) = \ln \sum_{\mathbf{z}} q(\mathbf{z}) \frac{p(\mathbf{z}, \mathbf{x})}{q(\mathbf{z})} \ge \sum_{\mathbf{z}} q(\mathbf{z}) \ln \frac{p(\mathbf{z}, \mathbf{x})}{q(\mathbf{z})} = \mathbb{E}_q[\ln p(\mathbf{z}, \mathbf{x})] + H(q) \equiv \mathcal{L}(q),$$
with exact gap identity (**nats**):
$$\ln p(\mathbf{x}) = \mathcal{L}(q) + D_{\mathrm{KL}}\!\big(q(\mathbf{z}) \,\|\, p(\mathbf{z}\mid\mathbf{x})\big), \qquad D_{\mathrm{KL}} \ge 0.$$

**Step 2 — Mean-Field Coordinate Ascent:** Assume complete factorization $q(\mathbf{z}) = \prod_{i=1}^N q_i(z_i)$. Isolating a single factor $q_j(z_j)$ and denoting $q_{\neg j}(\mathbf{z}_{\neg j}) = \prod_{i\ne j} q_i(z_i)$ *(fixing `E-P0-19` Eq. (33) missing subscripts on $q_i(z_i)$)*:
$$\mathcal{L}(q) = \sum_{z_j} q_j(z_j) \underbrace{\mathbb{E}_{q_{\neg j}}[\ln p(\mathbf{z}, \mathbf{x})]}_{\ln \tilde{f}_j(z_j)} - \sum_{z_j} q_j(z_j) \ln q_j(z_j) + \text{const.} = -D_{\mathrm{KL}}\!\big(q_j \,\|\, f_j\big) + \text{const.},$$
where $f_j(z_j) = \tilde{f}_j(z_j) / Z_j$ is the normalized distribution satisfying $\ln f_j(z_j) = \mathbb{E}_{q_{\neg j}}[\ln p(\mathbf{z}, \mathbf{x})] + \text{const.}$ Because KL is uniquely minimized at $0$ when $q_j = f_j$, the optimal coordinate update is:
$$\ln q_i^*(z_i) = \mathbb{E}_{q_{\neg i}}[\ln p(\mathbf{z}, \mathbf{x})] + \text{const.}$$

**Step 3 — Ising Mean-Field Fixed-Point Equations:** Taking expectation of $\ln p(\mathbf{z}, \mathbf{x}) = L_i(z_i) + z_i \sum_{k\in\mathcal{N}(i)} w_{ik} z_k + \text{const.}$ under $q_{\neg i}$ and defining variational mean $\mu_k \equiv \mathbb{E}_{q_k}[z_k] \in [-1, +1]$:
$$\ln q_i^*(z_i) = L_i(z_i) + z_i \underbrace{\sum_{k\in\mathcal{N}(i)} w_{ik} \mu_k}_{m_i} + \text{const.}$$
Normalizing over $z_i \in \{-1, +1\}$ with $a_i \equiv m_i + \tfrac{1}{2}\big(L_i(+1) - L_i(-1)\big)$ gives:
$$q_i^*(z_i = +1) = \frac{e^{m_i + L_i(+1)}}{e^{m_i + L_i(+1)} + e^{-m_i + L_i(-1)}} = \frac{1}{1 + e^{-2a_i}} = \sigma(2a_i), \qquad q_i^*(z_i = -1) = \sigma(-2a_i).$$
Computing the expected spin $\mu_i$ *(explicitly fixing `E-P0-19` p. 25 Eq. (64), which duplicated $q_i(x_i=1)$ instead of $q_i(x_i=-1)$, and prose `tanh(2a_i)`)*:
$$\mu_i = (+1)\,q_i^*(z_i = +1) + (-1)\,q_i^*(z_i = -1) = \frac{e^{a_i}}{e^{a_i}+e^{-a_i}} - \frac{e^{-a_i}}{e^{a_i}+e^{-a_i}} = \frac{e^{a_i}-e^{-a_i}}{e^{a_i}+e^{-a_i}} = \tanh(a_i).$$
Thus each coordinate-ascent sweep updates:
$$m_i = \sum_{j\in\mathcal{N}(i)} w_{ij}\mu_j, \qquad \mu_i \leftarrow \tanh\!\left(m_i + \tfrac{1}{2}\big(L_i(+1) - L_i(-1)\big)\right),$$
monotonically increasing the ELBO $\mathcal{L}(q)$ at every step.

#### Worked Example 10.4 — Coupled 2-Spin Ising System: Exact vs. MF-VB vs. Gibbs
Let $N = 2$, coupling $w_{12} = 0.6$, and half log-likelihood ratios $h_i = \frac{1}{2}(L_i(+1)-L_i(-1))$ with $h_1 = 0.8, h_2 = -0.3$. Joint unnormalized weight is $\exp(w_{12} z_1 z_2 + h_1 z_1 + h_2 z_2)$.

- **Exact Posterior:** Partition function $Z = \mathbf{5.940742}$ ($\ln Z = \mathbf{1.781834}$ nats):
  $$P(+1,+1) = 0.505689, \quad P(+1,-1) = 0.277528, \quad P(-1,+1) = 0.030751, \quad P(-1,-1) = 0.186032.$$
  Exact marginals: $P(z_1=+1) = \mathbf{0.783217}$ ($\mathbb{E}[z_1] = \mathbf{0.566433}$); $P(z_2=+1) = \mathbf{0.536440}$ ($\mathbb{E}[z_2] = \mathbf{0.072879}$).
- **Gibbs Conditional:** $P(z_1=+1 \mid z_2=+1) = \sigma(2(0.6+0.8)) = \mathbf{0.942676}$; $P(z_1=+1 \mid z_2=-1) = \sigma(2(-0.6+0.8)) = \mathbf{0.598688}$.
- **MF-VB Coordinate Ascent** (initialized $\mu_1 = \mu_2 = 0$, updating $\mu_1$ then $\mu_2$):
  - Iter 1: $\mu_1 = \tanh(0.8) = 0.664037$, $\mu_2 = \tanh(0.6\cdot 0.664037 - 0.3) = 0.098105$, $\mathcal{L} = 1.681884$ ($D_{\mathrm{KL}} = 0.099950$).
  - Iter 2: $\mu_1 = 0.695672$, $\mu_2 = 0.116866$, $\mathcal{L} = 1.683005$ ($D_{\mathrm{KL}} = 0.098829$).
  - Iter 3: $\mu_1 = 0.701435$, $\mu_2 = 0.120276$, $\mathcal{L} = 1.683044$ ($D_{\mathrm{KL}} = 0.098790$).
  - Converged (iter 15): $\mu_1 = \mathbf{0.702700}$ ($q_1(+1)=\mathbf{0.851350}$), $\mu_2 = \mathbf{0.121024}$ ($q_2(+1)=\mathbf{0.560512}$), $\mathcal{L} = \mathbf{1.683045}$, $D_{\mathrm{KL}} = \mathbf{0.098789}$ nats.

Notice the classic **mean-field overconfidence**: MF-VB matches the mode $(+1,+1)$ and increases $\mathcal{L}$ monotonically, yet pushes $\mu_1$ from $0.566433$ up to $0.702700$ because a factorized $q_1(z_1)q_2(z_2)$ cannot represent the positive correlation between $z_1$ and $z_2$.

---

## `10.3` HMMs: Log-Domain Forward–Backward, Viterbi Decoding, MEMMs & Linear-Chain/General CRFs

### 10.3.1 Bridge: Markov Chains & AR(1) Stationary Variance (`MLMI1/06`)
Before introducing hidden states, recall two observed-sequence baselines:
- **Discrete 1st-order Markov chain (bigram):** $z_t \in \{1,\dots,K\}$, $P(z_t \mid z_{1:t-1}) = P(z_t \mid z_{t-1}) = A_{z_{t-1}, z_t}$ (row-stochastic: $\sum_{j=1}^K A_{ij} = 1$). A stationary distribution $\boldsymbol{\pi}^\infty$ satisfies $(\boldsymbol{\pi}^\infty)^\top = (\boldsymbol{\pi}^\infty)^\top \mathbf{A}$ (left eigenvector of $\mathbf{A}$ with eigenvalue $1$). *(Note: `MLMI1/06` uses column-stochastic $T_{k,l} = P(z_t=k\mid z_{t-1}=l)$; here $\mathbf{T} = \mathbf{A}^\top$.)*
- **Continuous AR(1) Gaussian process:** $x_t = \lambda_{\mathrm{AR}} x_{t-1} + \sigma \epsilon_t$ with $\epsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$. For $|\lambda_{\mathrm{AR}}| < 1$, taking mean and second moment at stationarity ($\mathbb{E}[x_t^2] = \mathbb{E}[x_{t-1}^2] = \sigma_\infty^2$, using $\mathbb{E}[x_{t-1}\epsilon_t] = 0$) gives:
  $$\mu_\infty = 0, \qquad \sigma_\infty^2 = \lambda_{\mathrm{AR}}^2 \sigma_\infty^2 + \sigma^2 \implies \sigma_\infty^2 = \frac{\sigma^2}{1 - \lambda_{\mathrm{AR}}^2}.$$
  *(Numerical check: $\lambda_{\mathrm{AR}}=0.8, \sigma=0.6 \implies \sigma_\infty^2 = 0.36/0.36 = 1.000000$.)*

### 10.3.2 Discrete Hidden Markov Model (HMM)

An **HMM** introduces latent discrete states $z_t \in \{1,\dots,K\}$ generating observations $\mathbf{x}_t$ ($t = 1,\dots,T$) under two conditional independencies:
1. $P(z_t \mid z_{1:t-1}, \mathbf{x}_{1:t-1}) = P(z_t \mid z_{t-1}) = A_{z_{t-1}, z_t}$ (Markov dynamics),
2. $p(\mathbf{x}_t \mid z_{1:T}, \mathbf{x}_{1:t-1}) = p(\mathbf{x}_t \mid z_t) = b_{z_t}(\mathbf{x}_t)$ (conditional emission).

With initial distribution $\pi_j = P(z_1 = j)$, the joint distribution and marginal likelihood are:
$$p(z_{1:T}, \mathbf{x}_{1:T}) = \pi_{z_1} b_{z_1}(\mathbf{x}_1) \prod_{t=2}^T A_{z_{t-1}, z_t} b_{z_t}(\mathbf{x}_t), \qquad p(\mathbf{x}_{1:T}) = \sum_{z_{1:T}\in\{1,\dots,K\}^T} p(z_{1:T}, \mathbf{x}_{1:T}).$$
*(Note: Some speech texts like `4F10/01` include non-emitting entry/exit states $1$ and $N$; we use the standard $K$ emitting-state formulation throughout and note the boundary mapping below.)*

### 10.3.3 Forward–Backward Algorithm (Exact & Log-Domain)

Define the **forward** and **backward** variables for $t = 1,\dots,T$ and $i, j \in \{1,\dots,K\}$:
$$\alpha_t(j) \equiv p(\mathbf{x}_{1:t}, z_t = j), \qquad \beta_t(i) \equiv p(\mathbf{x}_{t+1:T} \mid z_t = i).$$

- **Forward recursion** ($t = 1 \to T$, $\mathcal{O}(TK^2)$):
  $$\alpha_1(j) = \pi_j\,b_j(\mathbf{x}_1), \qquad \alpha_t(j) = \left[\sum_{i=1}^K \alpha_{t-1}(i)\,A_{ij}\right] b_j(\mathbf{x}_t), \qquad p(\mathbf{x}_{1:T}) = \sum_{j=1}^K \alpha_T(j).$$
- **Backward recursion** ($t = T \to 1$, $\mathcal{O}(TK^2)$):
  $$\beta_T(i) = 1, \qquad \beta_t(i) = \sum_{k=1}^K A_{ik}\,b_k(\mathbf{x}_{t+1})\,\beta_{t+1}(k).$$
  > **Erratum Fix (`E-P0-13`):** `MLMI/4F10/01_Probability_Theory_and_Graphical_Models.ipynb` (cell 11, line 393) writes $\log(a_{kj})$ inside $\beta_j(t)$ — reversing the transition indices! Because the chain moves forward from $z_t = j$ to $z_{t+1} = k$, the transition probability **must** be $A_{jk} = P(z_{t+1} = k \mid z_t = j)$, **never** $A_{kj}$.

- **Log-domain Forward–Backward** (prevents underflow via $\operatorname{lse}$): letting $\tilde{\alpha}_t(j) = \ln\alpha_t(j)$ and $\tilde{\beta}_t(j) = \ln\beta_t(j)$,
  $$\tilde{\alpha}_1(j) = \ln\pi_j + \ln b_j(\mathbf{x}_1), \qquad \tilde{\alpha}_t(j) = \operatorname{lse}_{i=1}^K\!\big(\tilde{\alpha}_{t-1}(i) + \ln A_{ij}\big) + \ln b_j(\mathbf{x}_t),$$
  $$\tilde{\beta}_T(j) = 0, \qquad \tilde{\beta}_t(j) = \operatorname{lse}_{k=1}^K\!\big(\ln A_{jk} + \ln b_k(\mathbf{x}_{t+1}) + \tilde{\beta}_{t+1}(k)\big),$$
  $$\ln p(\mathbf{x}_{1:T}) = \operatorname{lse}_{j=1}^K \tilde{\alpha}_T(j).$$

- **Exact Posterior Marginals & Invariance:** Because $\alpha_t(j)\beta_t(j) = p(\mathbf{x}_{1:t}, z_t=j)\,p(\mathbf{x}_{t+1:T}\mid z_t=j) = p(\mathbf{x}_{1:T}, z_t=j)$:
  $$\sum_{j=1}^K \alpha_t(j)\beta_t(j) = p(\mathbf{x}_{1:T}) \quad \forall t \in \{1,\dots,T\},$$
  $$\gamma_t(j) \equiv P(z_t = j \mid \mathbf{x}_{1:T}) = \frac{\exp(\tilde{\alpha}_t(j) + \tilde{\beta}_t(j))}{\sum_{l=1}^K \exp(\tilde{\alpha}_t(l) + \tilde{\beta}_t(l))},$$
  $$\xi_t(i, j) \equiv P(z_t = i, z_{t+1} = j \mid \mathbf{x}_{1:T}) = \frac{\exp(\tilde{\alpha}_t(i) + \ln A_{ij} + \ln b_j(\mathbf{x}_{t+1}) + \tilde{\beta}_{t+1}(j))}{p(\mathbf{x}_{1:T})}, \qquad t=1,\dots,T-1.$$

- **Baum–Welch (EM) Parameter Updates** (`comp0086` slide 163; for $L$ independent sequences $\mathbf{x}^{(l)}_{1:T^{(l)}}$):
  $$\pi_i^{\mathrm{new}} = \frac{1}{L}\sum_{l=1}^L \gamma_1^{(l)}(i), \qquad A_{ij}^{\mathrm{new}} = \frac{\sum_{l=1}^L \sum_{t=1}^{T^{(l)}-1} \xi_t^{(l)}(i,j)}{\sum_{l=1}^L \sum_{t=1}^{T^{(l)}-1} \gamma_t^{(l)}(i)},$$
  and for discrete emission symbol $v$, $b_i^{\mathrm{new}}(v) = \frac{\sum_{l,t} \mathbb{I}(x_t^{(l)}=v)\gamma_t^{(l)}(i)}{\sum_{l,t} \gamma_t^{(l)}(i)}$ (for Gaussian emissions $\mathcal{N}(\boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i)$, use responsibility-weighted sample mean and covariance with weights $\gamma_t^{(l)}(i)$).

### 10.3.4 Log-Domain Viterbi Decoding & Stereo Chain-MRF Cost Formulation

Forward–Backward yields per-step marginal posteriors $\gamma_t(j)$; choosing $\arg\max_j \gamma_t(j)$ independently maximizes the expected number of individually correct states, **not** the probability of the complete sequence — and can even produce an impossible zero-probability path (see **Q6**).

To find the single **most probable state sequence** $\hat{\mathbf{z}}_{1:T} = \arg\max_{\mathbf{z}_{1:T}} \ln p(\mathbf{z}_{1:T}, \mathbf{x}_{1:T})$, define the max-path log-score:
$$\delta_t(j) \equiv \max_{z_{1:t-1}} \ln p(z_{1:t-1}, z_t = j, \mathbf{x}_{1:t}).$$
- **Initialization:** $\delta_1(j) = \ln\pi_j + \ln b_j(\mathbf{x}_1)$ for $j = 1,\dots,K$.
- **Recursion** ($t = 2,\dots,T$, $j = 1,\dots,K$):
  $$\delta_t(j) = \max_{1\le i\le K}\!\big\{\delta_{t-1}(i) + \ln A_{ij}\big\} + \ln b_j(\mathbf{x}_t), \qquad \psi_t(j) = \arg\max_{1\le i\le K}\!\big\{\delta_{t-1}(i) + \ln A_{ij}\big\}.$$
- **Termination & Backtracking:**
  $$\ln p(\hat{\mathbf{z}}_{1:T}, \mathbf{x}_{1:T}) = \max_{1\le j\le K} \delta_T(j), \qquad \hat{z}_T = \arg\max_{1\le j\le K} \delta_T(j), \qquad \hat{z}_t = \psi_{t+1}(\hat{z}_{t+1}) \;\; (t = T-1,\dots,1).$$
*(Note: With HTK-style non-emitting boundary states $1$ (start) and $N$ (end), initialize $\delta_0(1)=0$, $\delta_0(j)=-\infty$ for $j\ne 1$, and terminate with $\max_{1<k<N}\{\delta_T(k)+\ln A_{kN}\}$, matching `4F10/01` cell 10.)*

**Equivalence to Minimum-Cost Chain-MRF Stereo DP (`comp0137` Lab 05):**
Minimizing negative log-posterior $-\ln p(\mathbf{d}_{1:W} \mid I_L, I_R)$ along a rectified stereo scanline of width $W$ with disparity labels $d_p \in \{0,\dots,D_{\max}-1\}$ maps directly onto Viterbi by setting:
- **Unary cost:** $u(d, p) = -\ln \mathcal{N}\!\big(I_L(y, p) \mid I_R(y, p - d),\, \sigma_n^2\big) = \frac{(I_L(y,p)-I_R(y,p-d))^2}{2\sigma_n^2} + \text{const.}$ (with safe sign/offset convention for left vs. right shift).
- **Pairwise smoothness cost:** $v(d', d) = \alpha\,\mathbb{I}(d' \ne d)$ (Potts penalty, `practical5b.ipynb`) or truncated linear/quadratic penalty (`practical5a.ipynb`).
- **DP recursion:** $M(d, p) = u(d, p) + \min_{d'} \{M(d', p-1) + v(d', d)\}$, storing parent index $\mathrm{par}(d, p) = \arg\min_{d'}\{\dots\}$ and backtracking from $\arg\min_d M(d, W-1)$ after the *entire* forward loop completes!

#### Worked Example 10.5 — 2-State, $T=3$ HMM & Proof of the `4F10/01` Backward Bug (`E-P0-13`)
Let $K=2, T=3$, $\boldsymbol{\pi} = [0.6, 0.4]$, $\mathbf{A} = \begin{pmatrix} 0.7 & 0.3 \\ 0.4 & 0.6 \end{pmatrix}$, and emission likelihoods $b_j(\mathbf{x}_t)$:
- $t=1$: $[0.5, 0.1]$; $\quad t=2$: $[0.4, 0.3]$; $\quad t=3$: $[0.1, 0.6]$.

1. **Forward ($\alpha$):**
   - $\alpha_1 = [0.6(0.5),\; 0.4(0.1)] = [0.300000,\; 0.040000]$.
   - $\alpha_2(1) = (0.3\cdot 0.7 + 0.04\cdot 0.4)(0.4) = 0.090400$; $\alpha_2(2) = (0.3\cdot 0.3 + 0.04\cdot 0.6)(0.3) = 0.034200$.
   - $\alpha_3(1) = (0.0904\cdot 0.7 + 0.0342\cdot 0.4)(0.1) = 0.007696$; $\alpha_3(2) = (0.0904\cdot 0.3 + 0.0342\cdot 0.6)(0.6) = 0.028584$.
   - Evidence: $p(\mathbf{x}_{1:3}) = 0.007696 + 0.028584 = \mathbf{0.036280}$ ($\ln p(\mathbf{x}_{1:3}) = \mathbf{-3.316489}$ nats).
2. **Backward ($\beta$, corrected index $A_{jk}$):**
   - $\beta_3 = [1.0, 1.0]$.
   - $\beta_2(1) = 0.7(0.1)(1) + 0.3(0.6)(1) = \mathbf{0.250000}$; $\beta_2(2) = 0.4(0.1)(1) + 0.6(0.6)(1) = \mathbf{0.400000}$.
   - $\beta_1(1) = 0.7(0.4)(0.25) + 0.3(0.3)(0.40) = \mathbf{0.106000}$; $\beta_1(2) = 0.4(0.4)(0.25) + 0.6(0.3)(0.40) = \mathbf{0.112000}$.
3. **Invariance Check:**
   - $t=1$: $0.300000(0.106) + 0.040000(0.112) = \mathbf{0.036280}$.
   - $t=2$: $0.090400(0.250) + 0.034200(0.400) = \mathbf{0.036280}$.
   - *Contrast with buggy `4F10/01` ($A_{kj}$):* Evaluating the transposed formula $\beta_1^{\mathrm{bug}}(j) = \sum_k A_{kj} b_k(\mathbf{x}_2)\beta_2(k)$ with $\boldsymbol{\beta}_2 = [0.25, 0.40]$ gives $\beta_1^{\mathrm{bug}}(1) = 0.7(0.4)(0.25) + 0.4(0.3)(0.40) = \mathbf{0.118000}$ and $\beta_1^{\mathrm{bug}}(2) = 0.3(0.4)(0.25) + 0.6(0.3)(0.40) = \mathbf{0.102000}$, yielding $\boldsymbol{\alpha}_1^\top \boldsymbol{\beta}_1^{\mathrm{bug}} = 0.30(0.118) + 0.04(0.102) = \mathbf{0.039480} \ne 0.036280$! Invariance breaks immediately whenever transition indices are transposed.
4. **Posteriors ($\gamma_t$ and $\xi_t$):**
   - $\gamma_1 = [0.876516, 0.123484]$, $\gamma_2 = [0.622933, 0.377067]$, $\gamma_3 = [0.212128, 0.787872]$.
   - $\boldsymbol{\xi}_1 = \begin{pmatrix} 0.578831 & 0.297685 \\ 0.044101 & 0.079383 \end{pmatrix}$, $\boldsymbol{\xi}_2 = \begin{pmatrix} 0.174421 & 0.448512 \\ 0.037707 & 0.339361 \end{pmatrix}$.
5. **Viterbi Decoding:**
   - Optimal path $\hat{\mathbf{z}}_{1:3} = [1, 1, 2]$ with joint probability $0.6(0.5)\cdot 0.7(0.4)\cdot 0.3(0.6) = \mathbf{0.015120}$ ($\ln = \mathbf{-4.191737}$ nats). Here marginal MAP also yields $[1, 1, 2]$.

### 10.3.5 Discriminative Sequence Models: MEMMs, Label Bias & CRFs

Generative HMMs model the joint $p(\mathbf{z}_{1:T}, \mathbf{x}_{1:T})$, forcing strong conditional independence assumptions on $\mathbf{x}_t$ (making overlapping or long-range input features awkward). Discriminative sequence models model $P(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T})$ directly.

#### Maximum Entropy Markov Models (MEMMs) & The Label Bias Problem
An **MEMM** replaces local generative terms with **locally normalized** log-linear classifiers at every time step:
$$P(z_{1:T} \mid \mathbf{x}_{1:T}) = \prod_{t=1}^T P(z_t \mid z_{t-1}, \mathbf{x}_t), \qquad P(z_t \mid z_{t-1}, \mathbf{x}_t) = \frac{1}{Z_t(z_{t-1}, \mathbf{x}_t)} \exp\!\left(\sum_{m=1}^M \lambda_m f_m(z_t, z_{t-1}, \mathbf{x}_t)\right).$$
**The Label Bias Problem:** Because $Z_t(z_{t-1}, \mathbf{x}_t)$ normalizes **per previous state $z_{t-1}$**, probability mass entering a state with **low outgoing branching entropy** (e.g., only 1 allowed next state) is passed on with probability $1.0$ *regardless of how incompatible the observation $\mathbf{x}_t$ is*!

*Worked numerical illustration:* Suppose at $t=1$, $P(z_1=A \mid \mathbf{x}_1) = 0.6$ and $P(z_1=B \mid \mathbf{x}_1) = 0.4$. From $A$, two transitions exist ($A\to C$ with prob $0.55$ and $A\to D$ with prob $0.45$); from $B$, only one transition exists ($B\to E$ with prob $1.0$ forced by local normalization). Then:
$$P(A \to C) = 0.6 \times 0.55 = \mathbf{0.3300}, \quad P(A \to D) = 0.6 \times 0.45 = \mathbf{0.2700}, \quad P(B \to E) = 0.4 \times 1.0 = \mathbf{0.4000}.$$
State $B\to E$ wins despite $A$ having stronger evidence at $t=1$ and ignoring $\mathbf{x}_2$ completely along $B\to E$.

#### Linear-Chain Conditional Random Fields (CRFs)
A **Linear-Chain CRF** fixes label bias by using a **single global partition function $Z(\mathbf{x}_{1:T})$** over the entire sequence:
$$P(z_{1:T} \mid \mathbf{x}_{1:T}; \boldsymbol{\lambda}) = \frac{1}{Z(\mathbf{x}_{1:T}; \boldsymbol{\lambda})} \exp\!\left(\sum_{t=1}^T \sum_{m=1}^M \lambda_m f_m(z_t, z_{t-1}, \mathbf{x}_{1:T}, t)\right),$$
$$Z(\mathbf{x}_{1:T}; \boldsymbol{\lambda}) = \sum_{\mathbf{z}\in\{1,\dots,K\}^T} \exp\!\left(\sum_{t=1}^T \sum_{m=1}^M \lambda_m f_m(z_t, z_{t-1}, \mathbf{x}_{1:T}, t)\right).$$
*(Erratum fixes from `MLMI/4F10/01` cell 12: line 441 inner sum index $\sum_{t=1}^{D_t} \to \sum_{i=1}^{D_t}$; line 464 MLE writes $P(y_{1:T}\mid\mathbf{x}_{1:T},\boldsymbol{\lambda})$ mixing labels $y$ and $q$.)*

A common factored special case (**simple linear-chain CRF**, `4F10/01`) splits parameters into transition weights $\boldsymbol{\lambda}^{\mathrm{tr}}$ and emission/acoustic weights $\boldsymbol{\lambda}^{\mathrm{em}}$:
$$\sum_{t=1}^T \left[(\boldsymbol{\lambda}^{\mathrm{tr}})^\top \mathbf{f}^{\mathrm{tr}}(z_t, z_{t-1}) + (\boldsymbol{\lambda}^{\mathrm{em}})^\top \mathbf{f}^{\mathrm{em}}(z_t, \mathbf{x}_t)\right].$$
Setting $\lambda^{\mathrm{tr}}_{ij} = \ln A_{ij}$ and $\lambda^{\mathrm{em}}_{j} = \ln b_j(\mathbf{x}_t)$ shows that **every HMM induces a linear-chain CRF** whose unnormalized scores match exactly (while the CRF drops the row-sum constraint $\sum_j A_{ij} = 1$).

- **Tractable inference:** Defining $\log$-potential matrix $\Psi_t(i, j) = \sum_m \lambda_m f_m(j, i, \mathbf{x}_{1:T}, t)$, the exact same $\mathcal{O}(TK^2)$ log-domain Forward–Backward algorithm computes $\ln Z(\mathbf{x}_{1:T})$, node marginals $P(z_t = j\mid\mathbf{x}_{1:T})$, and edge marginals $P(z_{t-1}=i, z_t=j\mid\mathbf{x}_{1:T})$. Viterbi finds the exact MAP sequence.
- **Convex supervised MLE:** Given labeled dataset $\{(\mathbf{x}^{(n)}, \mathbf{z}^{(n)})\}_{n=1}^N$ (fully observed — no EM required), define total feature vector $\mathbf{F}(\mathbf{z}, \mathbf{x}) = \sum_{t=1}^T \mathbf{f}(z_t, z_{t-1}, \mathbf{x}, t)$. The regularized negative log-likelihood
  $$\mathcal{J}(\boldsymbol{\lambda}) = -\sum_{n=1}^N \Big[\boldsymbol{\lambda}^\top \mathbf{F}(\mathbf{z}^{(n)}, \mathbf{x}^{(n)}) - \ln Z(\mathbf{x}^{(n)}; \boldsymbol{\lambda})\Big] + \frac{\lambda_{\mathrm{reg}}}{2}\|\boldsymbol{\lambda}\|_2^2$$
  is **strictly convex** in $\boldsymbol{\lambda}$ (for $\lambda_{\mathrm{reg}} > 0$) because $\ln Z$ is a log-sum-exp function (convex). Its gradient equals empirical minus model-expected feature counts:
  $$\nabla_{\boldsymbol{\lambda}} \mathcal{J}(\boldsymbol{\lambda}) = -\sum_{n=1}^N \Big[\mathbf{F}(\mathbf{z}^{(n)}, \mathbf{x}^{(n)}) - \mathbb{E}_{P(\mathbf{z}\mid\mathbf{x}^{(n)};\boldsymbol{\lambda})}[\mathbf{F}(\mathbf{z}, \mathbf{x}^{(n)})]\Big] + \lambda_{\mathrm{reg}}\boldsymbol{\lambda},$$
  optimized globally with L-BFGS or SGD.

#### General Sequence CRFs
For arbitrary undirected clique structures $\mathbf{C}$ repeated across time steps (e.g., factorial CRFs, skip-chain CRFs):
$$P(z_{1:T} \mid \mathbf{x}_{1:T}; \boldsymbol{\lambda}) = \frac{1}{Z(\mathbf{x}_{1:T})} \exp\!\left(\sum_{t=1}^T \sum_{\mathcal{C}\in\mathbf{C}} \boldsymbol{\lambda}_{\mathcal{C}}^\top \mathbf{f}_{\mathcal{C}}(\mathbf{z}_{\mathcal{C}, t}, \mathbf{x}_{1:T}, t)\right).$$
The objective remains convex in $\boldsymbol{\lambda}$, though computing $Z$ and clique expectations requires junction-tree or approximate inference (loopy BP, MF-VB, or MCMC) when cliques form cycles.

---

## `10.4` Linear-Gaussian State-Space Models: Exact Kalman Filter, RTS Smoother & Lag-One Covariance (for EM)

A **Linear-Gaussian State-Space Model (LGSSM)** (also called a Linear Dynamical System, LDS) is the continuous-latent counterpart of the HMM, with latent state **$\mathbf{z}_t \in \mathbb{R}^K$** and observation **$\mathbf{x}_t \in \mathbb{R}^D$** ($t = 1, \dots, T$):
$$\begin{aligned}
\mathbf{z}_1 &\sim \mathcal{N}(\boldsymbol{\mu}_1, \mathbf{V}_1), \\
\mathbf{z}_t &= \mathbf{A}\mathbf{z}_{t-1} + \mathbf{w}_t, & \mathbf{w}_t &\sim \mathcal{N}(\mathbf{0}, \mathbf{Q}), \quad t = 2,\dots,T, \\
\mathbf{x}_t &= \mathbf{C}\mathbf{z}_t + \mathbf{v}_t, & \mathbf{v}_t &\sim \mathcal{N}(\mathbf{0}, \mathbf{R}), \quad t = 1,\dots,T,
\end{aligned}$$
with independent Gaussian noises $\mathbf{w}_t, \mathbf{v}_t$ and $\mathbf{Q} \succeq \mathbf{0}, \mathbf{R} \succ \mathbf{0}$. Because every factor is linear-Gaussian, the full joint $p(\mathbf{z}_{1:T}, \mathbf{x}_{1:T})$ is jointly Gaussian, so all filtering, smoothing, and lag-one posteriors are **exact closed-form Gaussians** (and the marginal MAP equals the joint MAP: $\hat{\mathbf{z}}_{1:T}^{\mathrm{marg}} = \hat{\mathbf{z}}_{1:T}^{\mathrm{joint}}$).

Define shorthand moments for $\tau \in \{t-1, t, T\}$:
$$\hat{\mathbf{z}}_{t\mid\tau} \equiv \mathbb{E}[\mathbf{z}_t \mid \mathbf{x}_{1:\tau}], \qquad \mathbf{V}_{t\mid\tau} \equiv \mathrm{Cov}[\mathbf{z}_t \mid \mathbf{x}_{1:\tau}], \qquad \mathbf{V}_{t+1,t\mid T} \equiv \mathrm{Cov}[\mathbf{z}_{t+1}, \mathbf{z}_t \mid \mathbf{x}_{1:T}].$$

### 10.4.1 Exact Forward Kalman Filter

The filter recursively alternates **prediction** (dynamics propagation) and **measurement update** (Bayes conditioning):

**Step 1 — Initialization ($t = 1$):** Set prior prediction $\hat{\mathbf{z}}_{1\mid 0} = \boldsymbol{\mu}_1$, $\mathbf{V}_{1\mid 0} = \mathbf{V}_1$.

**Step 2 — Measurement Update (at time $t$, given $\hat{\mathbf{z}}_{t\mid t-1}, \mathbf{V}_{t\mid t-1}$):**
Since $\mathbf{x}_t = \mathbf{C}\mathbf{z}_t + \mathbf{v}_t$ with $\mathbf{v}_t \perp \mathbf{z}_t \mid \mathbf{x}_{1:t-1}$, the joint conditional distribution of $(\mathbf{z}_t, \mathbf{x}_t)$ given $\mathbf{x}_{1:t-1}$ is Gaussian:
$$\begin{pmatrix}\mathbf{z}_t \\ \mathbf{x}_t\end{pmatrix} \Big|\, \mathbf{x}_{1:t-1} \sim \mathcal{N}\!\left(\begin{pmatrix}\hat{\mathbf{z}}_{t\mid t-1} \\ \mathbf{C}\hat{\mathbf{z}}_{t\mid t-1}\end{pmatrix},\; \begin{pmatrix}\mathbf{V}_{t\mid t-1} & \mathbf{V}_{t\mid t-1}\mathbf{C}^\top \\ \mathbf{C}\mathbf{V}_{t\mid t-1} & \mathbf{C}\mathbf{V}_{t\mid t-1}\mathbf{C}^\top + \mathbf{R}\end{pmatrix}\right).$$
Define the **innovation** $\mathbf{e}_t \in \mathbb{R}^D$, **innovation covariance** $\mathbf{S}_t \in \mathbb{R}^{D\times D}$, and **Kalman gain** $\mathbf{K}_t \in \mathbb{R}^{K\times D}$:
$$\mathbf{e}_t = \mathbf{x}_t - \mathbf{C}\hat{\mathbf{z}}_{t\mid t-1}, \qquad \mathbf{S}_t = \mathbf{C}\mathbf{V}_{t\mid t-1}\mathbf{C}^\top + \mathbf{R}, \qquad \mathbf{K}_t = \mathbf{V}_{t\mid t-1}\mathbf{C}^\top \mathbf{S}_t^{-1}.$$
Applying the Gaussian conditioning identity (§10.0.4) yields the filtered posterior $p(\mathbf{z}_t \mid \mathbf{x}_{1:t}) = \mathcal{N}(\hat{\mathbf{z}}_{t\mid t}, \mathbf{V}_{t\mid t})$:
$$\hat{\mathbf{z}}_{t\mid t} = \hat{\mathbf{z}}_{t\mid t-1} + \mathbf{K}_t \mathbf{e}_t, \qquad \mathbf{V}_{t\mid t} = (\mathbf{I}_K - \mathbf{K}_t\mathbf{C})\mathbf{V}_{t\mid t-1}.$$
*(Numerical stability — **Joseph form**:* Finite-precision subtraction $\mathbf{V}_{t\mid t-1} - \mathbf{K}_t\mathbf{C}\mathbf{V}_{t\mid t-1}$ can lose symmetry or positive semi-definiteness. The algebraically identical **Joseph stabilized form** is guaranteed symmetric PSD:
$$\mathbf{V}_{t\mid t} = (\mathbf{I}_K - \mathbf{K}_t\mathbf{C})\mathbf{V}_{t\mid t-1}(\mathbf{I}_K - \mathbf{K}_t\mathbf{C})^\top + \mathbf{K}_t \mathbf{R}\mathbf{K}_t^\top,$$
and one should also enforce $\mathbf{V}_{t\mid t} \leftarrow \frac{1}{2}(\mathbf{V}_{t\mid t} + \mathbf{V}_{t\mid t}^\top)$.)

The predictive marginal $p(\mathbf{x}_t \mid \mathbf{x}_{1:t-1}) = \mathcal{N}(\mathbf{C}\hat{\mathbf{z}}_{t\mid t-1}, \mathbf{S}_t)$ yields the **exact marginal log-likelihood** by the chain rule:
$$\ell(\boldsymbol{\theta}) = \ln p(\mathbf{x}_{1:T} \mid \boldsymbol{\theta}) = \sum_{t=1}^T \ell_t, \qquad \ell_t = -\frac{1}{2}\left(D\ln(2\pi) + \ln|\mathbf{S}_t| + \mathbf{e}_t^\top \mathbf{S}_t^{-1}\mathbf{e}_t\right).$$

**Step 3 — Prediction (for $t+1$):** By affine Gaussian closure on $\mathbf{z}_{t+1} = \mathbf{A}\mathbf{z}_t + \mathbf{w}_{t+1}$:
$$\hat{\mathbf{z}}_{t+1\mid t} = \mathbf{A}\hat{\mathbf{z}}_{t\mid t}, \qquad \mathbf{V}_{t+1\mid t} = \mathbf{A}\mathbf{V}_{t\mid t}\mathbf{A}^\top + \mathbf{Q}.$$

### 10.4.2 Exact Backward Rauch–Tung–Striebel (RTS) Smoother

To compute $p(\mathbf{z}_t \mid \mathbf{x}_{1:T})$ for $t = T-1, \dots, 1$, use the Markov property $\mathbf{z}_t \perp \mathbf{x}_{t+1:T} \mid \mathbf{z}_{t+1}$:
$$p(\mathbf{z}_t \mid \mathbf{x}_{1:T}) = \int p(\mathbf{z}_t \mid \mathbf{z}_{t+1}, \mathbf{x}_{1:t})\,p(\mathbf{z}_{t+1} \mid \mathbf{x}_{1:T})\,d\mathbf{z}_{t+1}.$$
First obtain $p(\mathbf{z}_t \mid \mathbf{z}_{t+1}, \mathbf{x}_{1:t})$ from the joint Gaussian conditioned on $\mathbf{x}_{1:t}$:
$$\begin{pmatrix}\mathbf{z}_t \\ \mathbf{z}_{t+1}\end{pmatrix} \Big|\, \mathbf{x}_{1:t} \sim \mathcal{N}\!\left(\begin{pmatrix}\hat{\mathbf{z}}_{t\mid t} \\ \hat{\mathbf{z}}_{t+1\mid t}\end{pmatrix},\; \begin{pmatrix}\mathbf{V}_{t\mid t} & \mathbf{V}_{t\mid t}\mathbf{A}^\top \\ \mathbf{A}\mathbf{V}_{t\mid t} & \mathbf{V}_{t+1\mid t}\end{pmatrix}\right).$$
Define the **smoother gain** $\mathbf{J}_t \in \mathbb{R}^{K\times K}$:
$$\mathbf{J}_t = \mathbf{V}_{t\mid t}\mathbf{A}^\top \mathbf{V}_{t+1\mid t}^{-1} = \mathbf{V}_{t\mid t}\mathbf{A}^\top (\mathbf{A}\mathbf{V}_{t\mid t}\mathbf{A}^\top + \mathbf{Q})^{-1}.$$
Then $\mathbf{z}_t \mid \mathbf{z}_{t+1}, \mathbf{x}_{1:t} \sim \mathcal{N}\!\big(\hat{\mathbf{z}}_{t\mid t} + \mathbf{J}_t(\mathbf{z}_{t+1} - \hat{\mathbf{z}}_{t+1\mid t}),\; \mathbf{V}_{t\mid t} - \mathbf{J}_t\mathbf{V}_{t+1\mid t}\mathbf{J}_t^\top\big)$. Substituting $\mathbf{z}_{t+1} \mid \mathbf{x}_{1:T} \sim \mathcal{N}(\hat{\mathbf{z}}_{t+1\mid T}, \mathbf{V}_{t+1\mid T})$ and applying the laws of total expectation and variance gives the **RTS smoother** (initialized at $\hat{\mathbf{z}}_{T\mid T} = \hat{\mathbf{z}}_{T\mid T}^{\mathrm{filt}}$, $\mathbf{V}_{T\mid T} = \mathbf{V}_{T\mid T}^{\mathrm{filt}}$):
$$\hat{\mathbf{z}}_{t\mid T} = \hat{\mathbf{z}}_{t\mid t} + \mathbf{J}_t\!\left(\hat{\mathbf{z}}_{t+1\mid T} - \mathbf{A}\hat{\mathbf{z}}_{t\mid t}\right),$$
$$\mathbf{V}_{t\mid T} = \mathbf{V}_{t\mid t} + \mathbf{J}_t\!\left(\mathbf{V}_{t+1\mid T} - \mathbf{V}_{t+1\mid t}\right)\mathbf{J}_t^\top, \qquad t = T-1, \dots, 1.$$
Symmetrize $\mathbf{V}_{t\mid T} \leftarrow \frac{1}{2}(\mathbf{V}_{t\mid T} + \mathbf{V}_{t\mid T}^\top)$ to prevent numerical asymmetry.

### 10.4.3 Lag-One Cross-Covariance $\mathbf{V}_{t+1,t\mid T}$ (Equivalence Proof)

The EM M-step requires $\mathbf{V}_{t+1,t\mid T} = \mathrm{Cov}[\mathbf{z}_{t+1}, \mathbf{z}_t \mid \mathbf{x}_{1:T}]$ for $t = 1, \dots, T-1$.

**Direct RTS Identity (exact & simple):** Using the conditional linear relation $\mathbb{E}[\mathbf{z}_t \mid \mathbf{z}_{t+1}, \mathbf{x}_{1:T}] = \hat{\mathbf{z}}_{t\mid t} + \mathbf{J}_t(\mathbf{z}_{t+1} - \hat{\mathbf{z}}_{t+1\mid t})$ and the law of total covariance:
$$\mathbf{V}_{t, t+1\mid T} = \mathbb{E}\!\left[\big(\mathbf{z}_t - \hat{\mathbf{z}}_{t\mid T}\big)\big(\mathbf{z}_{t+1} - \hat{\mathbf{z}}_{t+1\mid T}\big)^\top \Big|\, \mathbf{x}_{1:T}\right] = \mathbb{E}\!\left[\mathbf{J}_t\big(\mathbf{z}_{t+1} - \hat{\mathbf{z}}_{t+1\mid T}\big)\big(\mathbf{z}_{t+1} - \hat{\mathbf{z}}_{t+1\mid T}\big)^\top \Big|\, \mathbf{x}_{1:T}\right] = \mathbf{J}_t \mathbf{V}_{t+1\mid T}.$$
Taking the transpose immediately yields:
$$\mathbf{V}_{t+1, t\mid T} = \mathbf{V}_{t+1\mid T}\,\mathbf{J}_t^\top \qquad (t = 1, \dots, T-1).$$

**Equivalence to Shumway–Stoffer Recursion (used in `comp0086/summative/ssm_kalman.{py,m}`):**
1. At $t = T-1$: $\mathbf{V}_{T\mid T} = (\mathbf{I}_K - \mathbf{K}_T\mathbf{C})\mathbf{V}_{T\mid T-1}$. Substituting $\mathbf{J}_{T-1}^\top = \mathbf{V}_{T\mid T-1}^{-1}\mathbf{A}\mathbf{V}_{T-1\mid T-1}$ gives:
   $$\mathbf{V}_{T, T-1\mid T} = (\mathbf{I}_K - \mathbf{K}_T\mathbf{C})\mathbf{V}_{T\mid T-1}\mathbf{V}_{T\mid T-1}^{-1}\mathbf{A}\mathbf{V}_{T-1\mid T-1} = (\mathbf{I}_K - \mathbf{K}_T\mathbf{C})\mathbf{A}\mathbf{V}_{T-1\mid T-1}.$$
2. For $t = T-2, \dots, 1$: substitute the RTS variance update $\mathbf{V}_{t+1\mid T} = \mathbf{V}_{t+1\mid t+1} + \mathbf{J}_{t+1}(\mathbf{V}_{t+2\mid T} - \mathbf{V}_{t+2\mid t+1})\mathbf{J}_{t+1}^\top$ into $\mathbf{V}_{t+1\mid T}\mathbf{J}_t^\top$, and use $\mathbf{V}_{t+2\mid T}\mathbf{J}_{t+1}^\top = \mathbf{V}_{t+2,t+1\mid T}$ and $\mathbf{V}_{t+2\mid t+1}\mathbf{J}_{t+1}^\top = \mathbf{A}\mathbf{V}_{t+1\mid t+1}$:
   $$\mathbf{V}_{t+1, t\mid T} = \mathbf{V}_{t+1\mid t+1}\mathbf{J}_t^\top + \mathbf{J}_{t+1}\!\left(\mathbf{V}_{t+2,t+1\mid T} - \mathbf{A}\mathbf{V}_{t+1\mid t+1}\right)\mathbf{J}_t^\top.$$
Both expressions are **algebraically identical** to machine precision! *(Note: `ssm_kalman.py` allocates `V_joint` of shape `(T, K, K)` leaving the last slice permanently zero-padded; `L12` cleans this to `(T-1, K, K)`.)*

### 10.4.4 Exact Batch EM M-Step for LGSSM (`comp0086` Slides 155–157)

The complete-data log-likelihood is:
$$\ln p(\mathbf{z}_{1:T}, \mathbf{x}_{1:T} \mid \boldsymbol{\theta}) = \ln \mathcal{N}(\mathbf{z}_1 \mid \boldsymbol{\mu}_1, \mathbf{V}_1) + \sum_{t=2}^T \ln \mathcal{N}(\mathbf{z}_t \mid \mathbf{A}\mathbf{z}_{t-1}, \mathbf{Q}) + \sum_{t=1}^T \ln \mathcal{N}(\mathbf{x}_t \mid \mathbf{C}\mathbf{z}_t, \mathbf{R}).$$
In the **E-step**, run the Kalman filter + RTS smoother + lag-one covariance to obtain the expected sufficient statistics under $q^* = p(\mathbf{z}_{1:T} \mid \mathbf{x}_{1:T}, \boldsymbol{\theta}^{\mathrm{old}})$:
$$\mathbf{P}_t \equiv \mathbb{E}_q[\mathbf{z}_t \mathbf{z}_t^\top] = \mathbf{V}_{t\mid T} + \hat{\mathbf{z}}_{t\mid T}\hat{\mathbf{z}}_{t\mid T}^\top \;\; (t=1,\dots,T), \qquad \mathbf{P}_{t+1,t} \equiv \mathbb{E}_q[\mathbf{z}_{t+1}\mathbf{z}_t^\top] = \mathbf{V}_{t+1,t\mid T} + \hat{\mathbf{z}}_{t+1\mid T}\hat{\mathbf{z}}_{t\mid T}^\top \;\; (t=1,\dots,T-1).$$
In the **M-step**, maximize $\mathcal{Q}(\boldsymbol{\theta}) = \mathbb{E}_q[\ln p(\mathbf{z}_{1:T}, \mathbf{x}_{1:T} \mid \boldsymbol{\theta})]$ using $\frac{\partial}{\partial\mathbf{M}}\mathrm{tr}(\mathbf{M}\mathbf{B}) = \mathbf{B}^\top$ and $\frac{\partial}{\partial\boldsymbol{\Sigma}^{-1}}\ln|\boldsymbol{\Sigma}^{-1}| = \boldsymbol{\Sigma}$:
$$\begin{aligned}
\boldsymbol{\mu}_1^{\mathrm{new}} &= \hat{\mathbf{z}}_{1\mid T}, & \mathbf{V}_1^{\mathrm{new}} &= \mathbf{V}_{1\mid T}, \\
\mathbf{A}^{\mathrm{new}} &= \left(\sum_{t=1}^{T-1} \mathbf{P}_{t+1,t}\right)\!\left(\sum_{t=1}^{T-1} \mathbf{P}_t\right)^{-1}, & \mathbf{Q}^{\mathrm{new}} &= \frac{1}{T-1}\left(\sum_{t=2}^T \mathbf{P}_t - \mathbf{A}^{\mathrm{new}}\sum_{t=1}^{T-1} \mathbf{P}_{t+1,t}^\top\right), \\
\mathbf{C}^{\mathrm{new}} &= \left(\sum_{t=1}^T \mathbf{x}_t \hat{\mathbf{z}}_{t\mid T}^\top\right)\!\left(\sum_{t=1}^T \mathbf{P}_t\right)^{-1}, & \mathbf{R}^{\mathrm{new}} &= \frac{1}{T}\left(\sum_{t=1}^T \mathbf{x}_t\mathbf{x}_t^\top - \mathbf{C}^{\mathrm{new}}\sum_{t=1}^T \hat{\mathbf{z}}_{t\mid T}\mathbf{x}_t^\top\right).
\end{aligned}$$
*(Symmetrize $\mathbf{Q}^{\mathrm{new}}, \mathbf{R}^{\mathrm{new}}$ in floating point. Because this is exact EM, the marginal log-likelihood is guaranteed non-decreasing: $\ell(\boldsymbol{\theta}^{\mathrm{new}}) \ge \ell(\boldsymbol{\theta}^{\mathrm{old}})$!)*

#### Worked Example 10.6 — 1D $T=3$ LGSSM Verified Against Exact $3\times 3$ Joint Conditioning
Let $K = D = 1$, $\mu_1 = 0, V_1 = 1.0$, $a = 0.8, q = 0.5$, $c = 1.2, r = 0.4$, and observations $\mathbf{x} = (1.0, 0.5, 2.0)$.

1. **Forward Kalman Filter:**

| $t$ | $\hat{z}_{t\mid t-1}$ | $V_{t\mid t-1}$ | $e_t$ | $S_t$ | $K_t$ | $\hat{z}_{t\mid t}$ | $V_{t\mid t}$ | $\ell_t$ (nats) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000000 | 1.000000 | 1.000000 | 1.840000 | 0.652174 | 0.652174 | 0.217391 | $-1.495560$ |
| 2 | 0.521739 | 0.639130 | $-0.126087$ | 1.320348 | 0.580875 | 0.448498 | 0.193625 | $-1.063906$ |
| 3 | 0.358799 | 0.623920 | 1.569442 | 1.298445 | 0.576616 | 1.263764 | 0.192205 | $-1.998021$ |

   Total log-likelihood: $\sum_{t=1}^3 \ell_t = \mathbf{-4.557488}$ nats (exact match to the $3\times 3$ joint Gaussian marginal $\ln\mathcal{N}(\mathbf{x}\mid\mathbf{0}, \boldsymbol{\Sigma}_{xx}) = \mathbf{-4.557488}$).

2. **Backward RTS Smoother:**
   - $t = 3$: $\hat{z}_{3\mid 3} = \mathbf{1.263764}$, $V_{3\mid 3} = \mathbf{0.192205}$.
   - $t = 2$: $J_2 = 0.193625(0.8)/0.623920 = \mathbf{0.248269}$, $\hat{z}_{2\mid 3} = \mathbf{0.673173}$, $V_{2\mid 3} = \mathbf{0.167015}$.
   - $t = 1$: $J_1 = 0.217391(0.8)/0.639130 = \mathbf{0.272109}$, $\hat{z}_{1\mid 3} = \mathbf{0.693380}$, $V_{1\mid 3} = \mathbf{0.182434}$.
   Every smoothed mean and variance matches exact $3\times 3$ block conditioning to $< 10^{-12}$.

3. **Lag-One Covariance Parity:**
   - $(t+1=3, t=2)$: Direct $V_{3\mid 3} J_2 = \mathbf{0.047719}$; Shumway–Stoffer $(1 - K_3 c)a V_{2\mid 2} = \mathbf{0.047719}$; Exact $\Sigma_{32\mid \mathbf{x}} = \mathbf{0.047719}$.
   - $(t+1=2, t=1)$: Direct $V_{2\mid 3} J_1 = \mathbf{0.045446}$; Shumway–Stoffer = $\mathbf{0.045446}$; Exact $\Sigma_{21\mid \mathbf{x}} = \mathbf{0.045446}$.

4. **One EM M-Step Update:**
   $\mu_1^{\mathrm{new}} = 0.693380$, $V_1^{\mathrm{new}} = 0.182434$, $a^{\mathrm{new}} = 1.099170$, $q^{\mathrm{new}} = 0.429462$, $c^{\mathrm{new}} = 1.157778$, $r^{\mathrm{new}} = 0.377071$.
   Re-running the Kalman filter gives $\ell^{\mathrm{new}} = \mathbf{-3.474262} > \ell^{\mathrm{old}} = \mathbf{-4.557488}$ (gain **$+1.083226$ nats**).

---

## Companion Lab `L12` — LGSSM Kalman/RTS Smoother & Viterbi Stereo MRF

> **Primary Sources:** `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/summative/ssm_kalman.{py,m}` (MATLAB `.m` read-only reference) & `comp0137-machine-vision/cs-labs/05_GraphicalModels/{functions.py,practical5a.ipynb,practical5b.ipynb}`.
> **Stack:** Python 3 (`numpy`, `scipy.io`, `matplotlib`). Third-party package runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`** (all syntax checked via `ast.parse` and `py_compile`).

### Bugs Fixed vs. Upstream Sources
- **`E-P2-13` (`ssm_kalman.py`):** (1) L42 assert string prints `(d, k)` instead of `(d, d)`; (2) L22 typo `"innovariations"` → `"innovations"`; (3) `V_joint` allocates `(T, K, K)` leaving the last slice permanently zero-padded → allocate clean `(T-1, K, K)`; (4) enforce Joseph PSD covariance update + symmetrization; (5) transpose `ssm_spins.txt` from `(1000, 5)` to `(5, 1000)`.
- **`E-P0-27` (`05_GraphicalModels/functions.py` & `practical5a.ipynb`):** (1) Move `return` **outside** the `for cPosition` loop (upstream L53 terminates after column 1, leaving backward trace dead code with no `return bestPath`); (2) fix `practical5a.ipynb` L109 pairwise index `.reshape((1, nY))` → `nX - 1` (upstream only worked because `nX - 1 == nY == 5`); (3) implement vectorized `dynamic_program_vec` (stub upstream).

### Guided Milestones (Try Before Checking Reference Solutions!)

#### Milestone 1 — Data Loading, Validation & Synthetic Fallback
- Load `ssm_spins.txt` (`1000` rows $\times$ `5` columns) via `np.loadtxt` and transpose to shape **`(D, T) = (5, 1000)`**.
- If the file is unavailable locally, generate synthetic LGSSM data of shape `(D, T)` with a seeded RNG (`np.random.default_rng(42)`).
- *Hint:* Validate all matrix shapes explicitly with `ValueError` (avoid bare `assert` strings in production code, and make sure `R` is validated as `(D, D)`, **not** `(D, K)`!).

#### Milestone 2 — Exact Kalman Filter, RTS Smoother, Lag-One Covariance & 1 EM Step
- Implement `run_ssm_kalman(X, mu_init, V_init, A, Q, C, R, mode="smooth")` using canonical textbook symbols (`z` latent of dim `K`, `x` observed of dim `D`).
- Expected output shapes:
  - `z_hat`: `(K, T)`
  - `V_hat`: `(T, K, K)` (symmetric PSD)
  - `V_joint`: `(T - 1, K, K)` when `mode="smooth"`, else `None` (no dead zero-padded slice!)
  - `log_lik`: `(T,)` where `log_lik.sum()` equals $\ln p(\mathbf{x}_{1:T})$.
- *Hint:* Use `np.linalg.slogdet` and `np.linalg.solve` rather than explicit `np.linalg.inv` where possible, and apply the **Joseph form** for `V_filt[t]`.
- Bonus: implement `em_step_lgssm(X, z_hat, V_hat, V_joint)` returning updated `(mu_init, V_init, A, Q, C, R)` and verify $\ell^{\mathrm{new}} \ge \ell^{\mathrm{old}}$.

#### Milestone 3 — Chain-MRF Viterbi Stereo Disparity DP
- Implement `dynamic_program(unary_costs, pairwise_costs)` for inputs `unary_costs` `(S, W)` and `pairwise_costs` `(S, S)`, returning `best_path` of integer shape **`(W,)`** and scalar `total_cost`.
- Implement vectorized `dynamic_program_vec(unary_costs, pairwise_costs)` eliminating the two inner loops over states via broadcasting `(S, 1)` + `(S, S)`.
- Compute stereo unary costs along scanline `y` for disparity `d` in `0..max_disp-1` using Gaussian NLL `(I_L[y, x] - I_R[y, x - d])**2 / (2 * noise_sd**2)` (skipping invalid negative indices or shifting `x` to start at `max_disp - 1` cleanly — note `practical5b` shifts by `+cDisp` depending on camera order!).
- *Watch out:* Put `return best_path, total_cost` **after** the backward-pass loop, **never** inside the forward loop!

---

### Verification Checks & Reference Solutions (`L12`)

> `[RUNTIME UNVERIFIED — offline VM]` — Syntax verified with `ast.parse` and `py_compile`; mathematical logic independently verified in pure Python 3 stdlib (§10.4 & `verify_m10_math.py`).

```python
import numpy as np


def load_or_simulate_lgssm(path=None, seed=42, D=5, K=2, T=1000):
    """Milestone 1: Load ssm_spins.txt -> (D, T) or simulate synthetic LGSSM data."""
    if path is not None:
        raw = np.loadtxt(path)  # ssm_spins.txt has shape (1000, 5)
        if raw.ndim != 2:
            raise ValueError(f"Expected 2D array from {path}, got shape {raw.shape}")
        return raw.T.astype(np.float64)  # canonical (D, T) = (5, 1000)

    rng = np.random.default_rng(seed)
    A = np.array([[0.95, 0.10], [0.0, 0.85]], dtype=np.float64)
    Q = 0.2 * np.eye(K, dtype=np.float64)
    C = rng.normal(0.0, 1.0, size=(D, K))
    R = 0.3 * np.eye(D, dtype=np.float64)

    Z = np.zeros((K, T), dtype=np.float64)
    X = np.zeros((D, T), dtype=np.float64)
    Z[:, 0] = rng.multivariate_normal(np.zeros(K), np.eye(K))
    for t in range(T):
        if t > 0:
            Z[:, t] = A @ Z[:, t - 1] + rng.multivariate_normal(np.zeros(K), Q)
        X[:, t] = C @ Z[:, t] + rng.multivariate_normal(np.zeros(D), R)
    return X, Z, (np.zeros(K), np.eye(K), A, Q, C, R)


def run_ssm_kalman(X, mu_init, V_init, A, Q, C, R, mode="smooth"):
    """
    Milestone 2: Exact Kalman filter, RTS smoother, and lag-one covariance (E-P2-13 fixed).
    Note: upstream ssm_kalman.py used (y_init, Q_init) and latent y_t; here latent is z_t.
    Shapes: X (D, T), mu_init (K,), V_init (K, K), A (K, K), Q (K, K), C (D, K), R (D, D).
    Returns: z_hat (K, T), V_hat (T, K, K), V_joint (T-1, K, K) or None, log_lik (T,).
    """
    if mode not in {"filt", "forw", "smooth"}:
        raise ValueError(f"mode must be 'filt', 'forw', or 'smooth', got {mode!r}")

    X = np.asarray(X, dtype=np.float64)
    mu_init = np.asarray(mu_init, dtype=np.float64)
    V_init = np.asarray(V_init, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)  # innovations covariance (typo fixed)
    C = np.asarray(C, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    D, K = C.shape
    T = X.shape[1]

    if X.shape != (D, T):
        raise ValueError(f"Shape of X must be ({D}, {T}), got {X.shape}")
    if mu_init.shape != (K,):
        raise ValueError(f"Shape of mu_init must be ({K},), got {mu_init.shape}")
    if V_init.shape != (K, K):
        raise ValueError(f"Shape of V_init must be ({K}, {K}), got {V_init.shape}")
    if A.shape != (K, K):
        raise ValueError(f"Shape of A must be ({K}, {K}), got {A.shape}")
    if Q.shape != (K, K):
        raise ValueError(f"Shape of Q must be ({K}, {K}), got {Q.shape}")
    if R.shape != (D, D):
        # Fixed E-P2-13: upstream message erroneously printed (D, K)
        raise ValueError(f"Shape of R must be ({D}, {D}), got {R.shape}")

    z_filt = np.zeros((K, T), dtype=np.float64)
    V_filt = np.zeros((T, K, K), dtype=np.float64)
    V_pred_arr = np.zeros((T, K, K), dtype=np.float64)
    K_gain = np.zeros((T, K, D), dtype=np.float64)
    log_lik = np.zeros(T, dtype=np.float64)

    I_K = np.eye(K, dtype=np.float64)
    z_pred = mu_init.copy()
    V_pred = 0.5 * (V_init + V_init.T)

    # Forward Kalman filter pass
    for t in range(T):
        V_pred_arr[t] = V_pred
        innov = X[:, t] - C @ z_pred
        S = C @ V_pred @ C.T + R
        S = 0.5 * (S + S.T)

        sign, logdet = np.linalg.slogdet(2.0 * np.pi * S)
        if sign <= 0:
            raise np.linalg.LinAlgError(f"Non-PD innovation covariance at t={t}")
        S_inv_innov = np.linalg.solve(S, innov)
        log_lik[t] = -0.5 * (logdet + innov @ S_inv_innov)

        # K_t = V_pred @ C.T @ S^{-1} solved stably via transpose
        K_t = np.linalg.solve(S, C @ V_pred).T
        K_gain[t] = K_t

        z_filt[:, t] = z_pred + K_t @ innov
        # Joseph stabilized covariance update (preserves PSD)
        IKC = I_K - K_t @ C
        V_f = IKC @ V_pred @ IKC.T + K_t @ R @ K_t.T
        V_filt[t] = 0.5 * (V_f + V_f.T)

        z_pred = A @ z_filt[:, t]
        V_pred = A @ V_filt[t] @ A.T + Q
        V_pred = 0.5 * (V_pred + V_pred.T)

    if mode in {"filt", "forw"}:
        return z_filt, V_filt, None, log_lik

    # Backward RTS smoother pass
    z_hat = np.zeros((K, T), dtype=np.float64)
    V_hat = np.zeros((T, K, K), dtype=np.float64)
    J = np.zeros((max(T - 1, 0), K, K), dtype=np.float64)
    V_joint = np.zeros((max(T - 1, 0), K, K), dtype=np.float64)  # no dead zero last slice!

    z_hat[:, -1] = z_filt[:, -1]
    V_hat[-1] = V_filt[-1]

    for t in range(T - 2, -1, -1):
        V_next_pred = V_pred_arr[t + 1]
        J[t] = np.linalg.solve(V_next_pred, A @ V_filt[t]).T
        z_hat[:, t] = z_filt[:, t] + J[t] @ (z_hat[:, t + 1] - A @ z_filt[:, t])
        V_s = V_filt[t] + J[t] @ (V_hat[t + 1] - V_next_pred) @ J[t].T
        V_hat[t] = 0.5 * (V_s + V_s.T)

    # Lag-one covariance V_{t+1, t | T} = V_{t+1 | T} @ J_t^T (equivalent to Shumway-Stoffer)
    if T >= 2:
        for t in range(T - 1):
            V_joint[t] = V_hat[t + 1] @ J[t].T

    return z_hat, V_hat, V_joint, log_lik


def em_step_lgssm(X, z_hat, V_hat, V_joint):
    """Exact batch EM M-step update for LGSSM parameters."""
    D, T = X.shape
    K = z_hat.shape[0]
    if T < 2:
        raise ValueError("Need T >= 2 for dynamics EM update")

    P_sum_all = V_hat.sum(axis=0) + z_hat @ z_hat.T                # sum_{t=1..T} E[z_t z_t^T]
    P_sum_prev = V_hat[:-1].sum(axis=0) + z_hat[:, :-1] @ z_hat[:, :-1].T
    P_sum_next = V_hat[1:].sum(axis=0) + z_hat[:, 1:] @ z_hat[:, 1:].T
    P_lag = V_joint.sum(axis=0) + z_hat[:, 1:] @ z_hat[:, :-1].T   # sum E[z_{t+1} z_t^T]

    mu_new = z_hat[:, 0].copy()
    V_new = 0.5 * (V_hat[0] + V_hat[0].T)

    A_new = np.linalg.solve(P_sum_prev.T, P_lag.T).T
    Q_new = (P_sum_next - A_new @ P_lag.T) / (T - 1)
    Q_new = 0.5 * (Q_new + Q_new.T)

    XZ = X @ z_hat.T
    C_new = np.linalg.solve(P_sum_all.T, XZ.T).T
    R_new = (X @ X.T - C_new @ XZ.T) / T
    R_new = 0.5 * (R_new + R_new.T)

    return mu_new, V_new, A_new, Q_new, C_new, R_new


def dynamic_program(unary_costs, pairwise_costs):
    """
    Milestone 3: Exact minimum-cost chain-MRF Viterbi DP (E-P0-27 fixed).
    unary_costs: (S, W), pairwise_costs: (S, S) with [prev_state, curr_state].
    Returns: best_path (W,) int64, total_cost float.
    """
    unary = np.asarray(unary_costs, dtype=np.float64)
    pair = np.asarray(pairwise_costs, dtype=np.float64)
    n_states, n_pos = unary.shape

    min_cost = np.zeros((n_states, n_pos), dtype=np.float64)
    parents = np.zeros((n_states, n_pos), dtype=np.int64)
    min_cost[:, 0] = unary[:, 0]

    for pos in range(1, n_pos):
        for s in range(n_states):
            cand = min_cost[:, pos - 1] + pair[:, s] + unary[s, pos]
            ind = int(np.argmin(cand))
            min_cost[s, pos] = cand[ind]
            parents[s, pos] = ind
    # Fixed E-P0-27: return is OUTSIDE the loop so backward pass runs!

    best_path = np.zeros(n_pos, dtype=np.int64)
    last_ind = int(np.argmin(min_cost[:, -1]))
    best_path[-1] = last_ind
    total_cost = float(min_cost[last_ind, -1])

    for pos in range(n_pos - 2, -1, -1):
        best_path[pos] = parents[best_path[pos + 1], pos + 1]

    return best_path, total_cost


def dynamic_program_vec(unary_costs, pairwise_costs):
    """Vectorized O(W * S^2) chain-MRF Viterbi DP."""
    unary = np.asarray(unary_costs, dtype=np.float64)
    pair = np.asarray(pairwise_costs, dtype=np.float64)
    n_states, n_pos = unary.shape

    min_cost = np.zeros((n_states, n_pos), dtype=np.float64)
    parents = np.zeros((n_states, n_pos), dtype=np.int64)
    min_cost[:, 0] = unary[:, 0]

    for pos in range(1, n_pos):
        # scores[prev, curr] = min_cost[prev, pos-1] + pair[prev, curr]
        scores = min_cost[:, pos - 1:pos] + pair
        parents[:, pos] = np.argmin(scores, axis=0)
        min_cost[:, pos] = scores[parents[:, pos], np.arange(n_states)] + unary[:, pos]

    best_path = np.zeros(n_pos, dtype=np.int64)
    best_path[-1] = int(np.argmin(min_cost[:, -1]))
    total_cost = float(min_cost[best_path[-1], -1])
    for pos in range(n_pos - 2, -1, -1):
        best_path[pos] = parents[best_path[pos + 1], pos + 1]

    return best_path, total_cost


def path_cost(best_path, unary_costs, pairwise_costs):
    """General path-cost evaluator (fixes practical5a.ipynb L109 reshape((1, nY)) bug)."""
    unary = np.asarray(unary_costs, dtype=np.float64)
    pair = np.asarray(pairwise_costs, dtype=np.float64)
    p = np.asarray(best_path, dtype=np.int64)
    n_pos = p.shape[0]
    u_cost = float(np.sum(unary[p, np.arange(n_pos)]))
    p_cost = float(np.sum(pair[p[:-1], p[1:]]))
    return u_cost + p_cost


def verify_l12():
    """Self-contained verification suite (asserts PSD, EM monotonicity, DP parity)."""
    # 1. Verify 1D T=3 LGSSM against Worked Example 10.6
    X = np.array([[1.0, 0.5, 2.0]])
    mu0, V0 = np.array([0.0]), np.array([[1.0]])
    A, Q = np.array([[0.8]]), np.array([[0.5]])
    C, R = np.array([[1.2]]), np.array([[0.4]])
    z_hat, V_hat, V_joint, ll = run_ssm_kalman(X, mu0, V0, A, Q, C, R, mode="smooth")
    assert z_hat.shape == (1, 3) and V_hat.shape == (3, 1, 1) and V_joint.shape == (2, 1, 1)
    assert np.isclose(ll.sum(), -4.557488, atol=1e-5)
    assert np.allclose(z_hat.ravel(), [0.693380, 0.673173, 1.263764], atol=1e-5)
    assert np.allclose(V_joint.ravel(), [0.045446, 0.047719], atol=1e-5)

    # 2. Verify EM monotonicity & PSD eigenvalues on synthetic 2D LGSSM
    X_s, _, params = load_or_simulate_lgssm(path=None, seed=42, D=5, K=2, T=60)
    z_h, V_h, V_j, ll_old = run_ssm_kalman(X_s, *params, mode="smooth")
    assert np.all(np.linalg.eigvalsh(V_h) >= -1e-12)
    params_new = em_step_lgssm(X_s, z_h, V_h, V_j)
    _, V_h2, _, ll_new = run_ssm_kalman(X_s, *params_new, mode="smooth")
    assert np.all(np.linalg.eigvalsh(V_h2) >= -1e-12)
    assert ll_new.sum() >= ll_old.sum() - 1e-8

    # 3. Verify practical5a stereo DP (loop vs vectorized vs exact cost 17.4)
    unary = np.array([
        [2.0, 1.1, 5.7, 1.5, 6.0, 3.1],
        [0.8, 4.8, 1.0, 3.0, 6.9, 3.3],
        [4.3, 2.3, 2.4, 2.4, 6.6, 6.2],
        [6.4, 0.0, 6.1, 0.8, 7.1, 2.1],
        [2.3, 2.2, 4.9, 8.9, 1.0, 9.8],
    ])
    pair = np.array([
        [0, 2, 100, 100, 100],
        [2, 0, 2, 100, 100],
        [100, 2, 0, 2, 100],
        [100, 100, 2, 0, 2],
        [100, 100, 100, 2, 0],
    ])
    p1, c1 = dynamic_program(unary, pair)
    p2, c2 = dynamic_program_vec(unary, pair)
    assert np.array_equal(p1, p2) and np.array_equal(p1, [1, 2, 2, 3, 4, 3])
    assert np.isclose(c1, 17.4) and np.isclose(c2, 17.4)
    assert np.isclose(path_cost(p1, unary, pair), 17.4)
```

---

## `10.Q` Exercises (with Worked Solutions) & Technical Pitfalls

> **Watch Out! Five Classic `M10` Pitfalls**
> 1. **Probability underflow:** Multiplying HMM probabilities directly collapses to `0.0` in float64 well before $T=1000$. Always compute $\tilde{\alpha}, \tilde{\beta}, \delta$ in natural-log space with `logsumexp` (**nats**).
> 2. **State vs. observation notation swap:** Always verify whether a paper/codebase calls the latent state $\mathbf{z}_t$ (`comp0086` slides, this book), $\mathbf{y}_t$ (`ssm_kalman.{py,m}`), or $\mathbf{x}_t$ (`MLMI1/06`, `4F7`, `3F2`). Transposing `A` and `C` or passing `R` of shape `(D, K)` follows directly from mixing conventions.
> 3. **Premature `return` inside DP loops:** As in `comp0137/05_GraphicalModels/functions.py` L53 (`E-P0-27`), indenting `return` inside the column loop silently skips the backward pass. Always verify total cost independently with `path_cost()`.
> 4. **Transposed HMM backward index (`E-P0-13`):** In $\beta_t(j)$, transitions go *forward* $j \to k$, so always use $A_{jk}$, never $A_{kj}$. Sanity-check $\sum_j \alpha_t(j)\beta_t(j) = p(\mathbf{x}_{1:T})$ across *every* $t$.
> 5. **Non-PSD covariance drift & cyclic overconfidence:** Naive Kalman updates $\mathbf{V} - \mathbf{K}\mathbf{C}\mathbf{V}$ can develop tiny negative eigenvalues; use the **Joseph form** plus symmetrization. On cyclic graphs (grids), MF-VB underestimates marginal uncertainty and loopy BP can fail to converge.

### Q1 *(DAG d-Separation & Parameter Counts)*
In the DAG $A \to C \leftarrow B$, $C \to D$: (a) Is $A \perp B \mid \emptyset$? (b) Is $A \perp B \mid D$? (c) Count parameters for 6 binary variables under a full joint vs. a chain BN.

**Worked Answer:**
(a) **Yes.** The unique trail $A \to C \leftarrow B$ has a collider at $C$, and neither $C$ nor its descendant $D$ is observed, so the trail is blocked.
(b) **No.** Observing descendant $D$ of collider $C$ *activates* the trail $A \to C \leftarrow B$ (*explaining away*).
(c) Full joint: $2^6 - 1 = \mathbf{63}$ parameters. Chain BN: $1 + 5\times 2 = \mathbf{11}$ parameters.

### Q2 *(Sparse Gaussian Precision Matrix)*
Given zero-mean 3D Gaussian with precision
$$\boldsymbol{\Lambda} = \begin{pmatrix} 4.0 & -1.0 & 0.5 \\ -1.0 & 3.0 & 0.0 \\ 0.5 & 0.0 & 2.0 \end{pmatrix},$$
compute $\boldsymbol{\Sigma} = \boldsymbol{\Lambda}^{-1}$ and verify $\mathrm{Cov}(z_2, z_3 \mid z_1) = 0$.

**Worked Answer:**
$$\boldsymbol{\Sigma} = \begin{pmatrix} 0.282353 & 0.094118 & -0.070588 \\ 0.094118 & 0.364706 & -0.023529 \\ -0.070588 & -0.023529 & 0.517647 \end{pmatrix}.$$
Even though $\Sigma_{23} = -0.023529 \ne 0$, conditioning on $z_1$ yields:
$$\mathrm{Cov}(z_2, z_3 \mid z_1) = \Sigma_{23} - \frac{\Sigma_{21}\Sigma_{13}}{\Sigma_{11}} = -0.023529 - \frac{(0.094118)(-0.070588)}{0.282353} = \mathbf{0.000000},$$
confirming $\Lambda_{23} = 0 \iff z_2 \perp z_3 \mid z_1$.

### Q3 *(Factor Graph & Sum–Product Partition Function Check)*
Explain why checking $\sum_{z_i}\tilde{p}(z_i) = Z$ at every variable node $z_i$ catches bugs in Sum–Product Belief Propagation on trees, and compute the exact normalization check for Worked Example 10.3 if $m_{f_{23}\to z_2}$ is erroneously normalized before being passed backward.

**Worked Answer:**
On a tree, each variable $z_i$ partitions all factors into disjoint subtrees, so the product of *unnormalized* incoming messages equals the exact sum over all other variables of the full joint, guaranteeing $\sum_{z_i}\tilde{p}(z_i) = Z$ for all $i$. If $m_{f_{23}\to z_2}$ is normalized to sum to $1$ ($[0.26, 0.56]/0.82$), then $\sum_{z_2}\tilde{p}(z_2) = 0.50 \ne 0.41$ (scaled by $1/0.82$): the *normalized* marginal $p(z_2)$ remains exact, but you lose the consistent partition function $Z$ across nodes (so normalize only at the end or track $\ln c_a$ scale factors).

### Q4 *(Ising Gibbs vs. MF-VB Node Update)*
A binary Ising node $z_i \in \{-1, +1\}$ has 4 neighbors, all coupled with $w_{ij} = 0.5$, and observation log-likelihood difference $L_i(+1) - L_i(-1) = 1.2$. Compute: (a) the Gibbs conditional $P(z_i=+1 \mid \mathbf{z}_{\mathcal{N}(i)} = \mathbf{1}, x_i)$, and (b) the MF-VB expected spin $\mu_i$ and probability $q_i^*(z_i=+1)$ when all 4 neighbors currently have $\mu_j = 0.5$.

**Worked Answer:**
(a) Gibbs: logit $= 2\sum_{j} w_{ij}z_j + (L_i(+1)-L_i(-1)) = 2(4\cdot 0.5\cdot 1) + 1.2 = 5.2 \implies P(z_i=+1) = \sigma(5.2) = \mathbf{0.994514}$.
(b) MF-VB: $m_i = 4(0.5)(0.5) = 1.0$, $a_i = 1.0 + \tfrac{1}{2}(1.2) = 1.6 \implies \mu_i = \tanh(1.6) = \mathbf{0.921669}$, and $q_i^*(z_i=+1) = \sigma(2\cdot 1.6) = \sigma(3.2) = \mathbf{0.960834}$. (Note the identity $\mu_i = 2q_i^*(+1)-1 = 2(0.960834)-1 = 0.921669$.)

### Q5 *(Why `E-P0-13` Breaks Forward–Backward)*
Show numerically why substituting $A_{kj}$ for $A_{jk}$ in $\beta_1(j)$ of Worked Example 10.5 violates $\sum_j \alpha_1(j)\beta_1(j) = p(\mathbf{x}_{1:3})$.

**Worked Answer:**
With $\boldsymbol{\beta}_2 = [0.25, 0.40]$ and $\mathbf{b}(\mathbf{x}_2) = [0.4, 0.3]$:
- True $\beta_1(1) = A_{11}(0.4)(0.25) + A_{12}(0.3)(0.40) = 0.106$; $\beta_1(2) = A_{21}(0.4)(0.25) + A_{22}(0.3)(0.40) = 0.112$. Dot product with $\boldsymbol{\alpha}_1 = [0.30, 0.04]$ is $0.036280 = p(\mathbf{x}_{1:3})$.
- Buggy $\beta_1^{\mathrm{bug}}(1) = A_{11}(0.4)(0.25) + A_{21}(0.3)(0.40) = 0.118$; $\beta_1^{\mathrm{bug}}(2) = A_{12}(0.4)(0.25) + A_{22}(0.3)(0.40) = 0.102$. Dot product with $\boldsymbol{\alpha}_1$ is $0.30(0.118)+0.04(0.102) = \mathbf{0.039480} \ne 0.036280$, violating forward–backward invariance.

### Q6 *(Marginal MAP Can Have Zero Joint Probability!)*
Consider a 3-state, $T=2$ HMM with $\boldsymbol{\pi} = [0.5, 0.25, 0.25]$, transition matrix forbidding self-transitions
$$\mathbf{A} = \begin{pmatrix} 0 & 0.5 & 0.5 \\ 0.5 & 0 & 0.5 \\ 0.5 & 0.5 & 0 \end{pmatrix},$$
and emissions $\mathbf{b}(\mathbf{x}_1) = [1.0, 0.8, 0.8]$, $\mathbf{b}(\mathbf{x}_2) = [1.0, 0.4, 0.4]$. Find (a) the per-step marginal MAP path and its joint probability, and (b) the Viterbi MAP path(s) and probability.

**Worked Answer:**
Partition function $p(\mathbf{x}_{1:2}) = \mathbf{0.48}$. Exact joint posteriors $P(z_1, z_2 \mid \mathbf{x}_{1:2})$ are $0$ on the diagonal and:
- $P(1,2) = P(1,3) = 0.5(1.0)(0.5)(0.4)/0.48 = 0.10/0.48 = \mathbf{0.208333}$,
- $P(2,1) = P(3,1) = 0.25(0.8)(0.5)(1.0)/0.48 = 0.10/0.48 = \mathbf{0.208333}$,
- $P(2,3) = P(3,2) = 0.25(0.8)(0.5)(0.4)/0.48 = 0.04/0.48 = \mathbf{0.083333}$.
(a) Marginals: $\boldsymbol{\gamma}_1 = \boldsymbol{\gamma}_2 = [\mathbf{0.416667}, 0.291667, 0.291667]$. Marginal MAP selects $(1, 1)$, which has **exact probability $0.0$**!
(b) Viterbi selects any of the four tied valid paths $\{(1,2), (1,3), (2,1), (3,1)\}$, each with probability $\mathbf{0.208333}$.

### Q7 *(Log-Sum-Exp Computation)*
Compute $\operatorname{lse}(-1000, -1001, -1002)$ analytically without floating-point underflow.

**Worked Answer:**
Shift by $m = -1000$: $-1000 + \ln(1 + e^{-1} + e^{-2}) = -1000 + \ln(1 + 0.367879 + 0.135335) = -1000 + \ln(1.503215) = \mathbf{-999.592394}$.

### Q8 *(Linear-Chain CRF Equivalence & Feature Expectation)*
Cast the $T=3$ HMM of Worked Example 10.5 as a linear-chain CRF with $\lambda_{ij}^{\mathrm{tr}} = \ln A_{ij}$, $\lambda_{j}^{\mathrm{em}} = \ln b_j(\mathbf{x}_t)$, and start weights $\ln\pi_j$. Verify (a) $Z(\mathbf{x}_{1:3}) = p(\mathbf{x}_{1:3})$, and (b) compute the expected count of transition $1 \to 1$, $\mathbb{E}_{P(\mathbf{z}\mid\mathbf{x})}[\sum_{t=1}^2 \mathbb{I}(z_t=1, z_{t+1}=1)]$.

**Worked Answer:**
(a) Each path score equals $\ln(\pi_{z_1} b_{z_1}(\mathbf{x}_1)\prod_{t=2}^3 A_{z_{t-1},z_t}b_{z_t}(\mathbf{x}_t))$, so $Z(\mathbf{x}_{1:3}) = \sum_{\mathbf{z}} p(\mathbf{z}, \mathbf{x}_{1:3}) = \mathbf{0.036280}$.
(b) By linearity of expectation, $\mathbb{E}[\text{count}(1\to 1)] = \xi_1(1,1) + \xi_2(1,1) = 0.578831 + 0.174421 = \mathbf{0.753252}$ (exact match to brute force).

### Q9 *(Kalman Filter Update Step & Joseph Equivalence — 2D Latent, 1D Obs)*
For a 2D LGSSM with $\boldsymbol{\mu}_1 = \mathbf{0}$, $\mathbf{V}_1 = \mathbf{I}_2$, $\mathbf{A} = \begin{pmatrix} 0.9 & 0.1 \\ 0 & 0.8 \end{pmatrix}$, $\mathbf{Q} = \mathrm{diag}(0.2, 0.3)$, $\mathbf{C} = \begin{pmatrix} 1.0 & 0.5 \end{pmatrix}$, $R = 0.25$, and observation $x_1 = 1.5$, compute $S_1, \mathbf{K}_1, \hat{\mathbf{z}}_{1\mid 1}, \mathbf{V}_{1\mid 1}$ (verify Joseph form), and the one-step prediction $\hat{\mathbf{z}}_{2\mid 1}, \mathbf{V}_{2\mid 1}$.

**Worked Answer:**
- $S_1 = \mathbf{C}\mathbf{I}_2\mathbf{C}^\top + 0.25 = (1^2 + 0.5^2) + 0.25 = \mathbf{1.500000}$.
- $\mathbf{K}_1 = \mathbf{I}_2 \mathbf{C}^\top / 1.5 = [0.666667, 0.333333]^\top$.
- $\hat{\mathbf{z}}_{1\mid 1} = \mathbf{K}_1(1.5) = \mathbf{[1.000000,\; 0.500000]^\top}$.
- $\mathbf{V}_{1\mid 1} = \mathbf{I}_2 - \mathbf{K}_1\mathbf{C} = \begin{pmatrix} 0.333333 & -0.333333 \\ -0.333333 & 0.833333 \end{pmatrix}$ (Joseph form matches identically to $< 10^{-15}$).
- Predict $t=2$: $\hat{\mathbf{z}}_{2\mid 1} = \mathbf{A}\hat{\mathbf{z}}_{1\mid 1} = \mathbf{[0.950000,\; 0.400000]^\top}$, $\mathbf{V}_{2\mid 1} = \mathbf{A}\mathbf{V}_{1\mid 1}\mathbf{A}^\top + \mathbf{Q} = \begin{pmatrix} 0.418333 & -0.173333 \\ -0.173333 & 0.833333 \end{pmatrix}$.

### Q10 *(Derivation of LGSSM EM Update for $\mathbf{C}$)*
Derive the closed-form EM M-step update $\mathbf{C}^{\mathrm{new}} = \big(\sum_{t=1}^T \mathbf{x}_t \hat{\mathbf{z}}_{t\mid T}^\top\big)\big(\sum_{t=1}^T \mathbf{P}_t\big)^{-1}$ from the expected complete-data log-likelihood.

**Worked Answer:**
Keep only terms containing $\mathbf{C}$ in $\mathcal{Q}(\boldsymbol{\theta})$:
$$\mathcal{Q}_{\mathbf{C}} = -\frac{1}{2}\sum_{t=1}^T \mathbb{E}_q\!\left[(\mathbf{x}_t - \mathbf{C}\mathbf{z}_t)^\top \mathbf{R}^{-1}(\mathbf{x}_t - \mathbf{C}\mathbf{z}_t)\right] = \mathrm{tr}\!\left(\mathbf{C}\!\left(\sum_{t=1}^T \hat{\mathbf{z}}_{t\mid T}\mathbf{x}_t^\top\right)\!\mathbf{R}^{-1}\right) - \frac{1}{2}\mathrm{tr}\!\left(\mathbf{C}^\top \mathbf{R}^{-1}\mathbf{C}\sum_{t=1}^T \mathbf{P}_t\right) + \text{const.}$$
Using $\frac{\partial}{\partial\mathbf{C}}\mathrm{tr}(\mathbf{C}\mathbf{B}) = \mathbf{B}^\top$ and $\frac{\partial}{\partial\mathbf{C}}\mathrm{tr}(\mathbf{C}^\top\mathbf{R}^{-1}\mathbf{C}\mathbf{S}) = 2\mathbf{R}^{-1}\mathbf{C}\mathbf{S}$ (for symmetric $\mathbf{R}^{-1}, \mathbf{S}$):
$$\frac{\partial \mathcal{Q}_{\mathbf{C}}}{\partial \mathbf{C}} = \mathbf{R}^{-1}\sum_{t=1}^T \mathbf{x}_t \hat{\mathbf{z}}_{t\mid T}^\top - \mathbf{R}^{-1}\mathbf{C}\sum_{t=1}^T \mathbf{P}_t = \mathbf{0}.$$
Left-multiplying by $\mathbf{R}$ (invertible) and right-multiplying by $(\sum_{t=1}^T \mathbf{P}_t)^{-1}$ gives $\mathbf{C}^{\mathrm{new}} = \big(\sum_{t=1}^T \mathbf{x}_t \hat{\mathbf{z}}_{t\mid T}^\top\big)\big(\sum_{t=1}^T \mathbf{P}_t\big)^{-1}$.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | `01_Probability_Theory_and_Graphical_Models.ipynb` (13 cells) | `images/image01.png`–`image07.png` (7 PNGs referenced in `01`; 13 other PNGs belong to `02`) |
| `MLMI/4F13_Probabilistic_Machine_Learning/` | `03_Probabilistic_Ranking.ipynb` (7 cells; factor-graph & Sum–Product core used here; EP deferred to Ch. 12) | `images/image3_01.png`–`image3_02.png` (2 PNGs referenced; 27 other PNGs outside `03`) |
| `MLMI/MLMI1_Introduction_to_Machine_Learning/` | `06_Sequence_Modelling.ipynb` (7 cells) | `images/image01.png`–`image16.png` (16 unembedded PNGs) |
| `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/` | `summative/ssm_kalman.py` (100 lines), `summative/ssm_kalman.m` (109 lines, read-only cross-ref), `summative/ssm_spins.txt` & `ssm_spins_test.txt` (shape/headers verified: 1,000 × 5 each), `lecture-notes-official/comp0086-lecture-slides.pdf` (**partial stream extraction via pure-Python `zlib`**: FlateDecode streams 636–650 & 655 = Orbanz slides 145–159, 163 covering HMM Forward–Backward/Viterbi/Baum–Welch, Kalman filter/smoother, batch EM M-steps for $\mathbf{C}, \mathbf{A}$, online gradient) | **6 non-lecture PDFs** (`past-paper/`: 4 exams; `summative/`: `comp0086-summative-{questions,report}.pdf`) tagged **`[UNVERIFIED / SKIPPED]`** (`E-P1-15`); non-sequence slides of `comp0086-lecture-slides.pdf`; unrelated summative files (`gibbs_sampler.py`, `bindigit.py`, `binarydigits.txt`, `geyser.txt`, `message.txt`, `symbols.txt`, `war_and_peace.txt`) |
| `ucl-machine-learning-msc/comp0137-machine-vision/` | `cs-labs/05_GraphicalModels/{functions.py,practical5a.ipynb,practical5b.ipynb}` (code cells read); `lecture-notes-official/11_Models_For_Chains_And_Trees.pptx` (82 slides text-extracted via `zipfile`/XML) | Binary media/data in `05_GraphicalModels/` (`Scene1Disp.pgm`, `Scene1L.ppm`, `Scene1R.ppm`, `StereoData.mat`, `.DS_Store`, `__pycache__`) and embedded base64 PNGs inside `practical5a/5b.ipynb` |
| `ucl-machine-learning-msc/comp0168-machine-learning-seminar/` | Audited headers of all 6 files in `tutorial-notebooks/message-passing-tutorial/` to confirm HTML corruption (`E-P0-03`) | All **6 corrupted HTML files** (`algorithms.py`, `belief-propagation.ipynb`, `cora.ipynb`, `loopy-bp.ipynb`, `max-product-bp.ipynb`, `models.py`) **excluded** |
| `mlphysical/notes/` | `02_evidence.pdf` (27/27 pp visually inspected via `view_file`; Part II pp. 10–27 used here) | Part I (pp. 1–9, Occam's Razor) covered in Ch. 09 |

*(Note: Optional secondary recaps noted in `00_SYLLABUS.md` — `Part-IIA-Notes/3F8/Sequence modelling.md` and `comp0171/week-3-graphical-models.pdf` — were pruned as redundant and not re-cloned/read.)*

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 10 |
|---|---|---|
| `E-P0-03` | `comp0168/tutorial-notebooks/message-passing-tutorial/*` (6 files) | Confirmed all 6 begin with `<!DOCTYPE html>` (saved GitHub web pages). Excluded completely; Sum–Product sourced cleanly from `MLMI/4F13/03` + `comp0137` Deck 11. |
| `E-P0-13` | `MLMI/4F10/01_Probability_Theory_and_Graphical_Models.ipynb` cell 11, L393 | Fixed backward transition index inside $\beta_t(j)$: $\ln A_{kj} \to \ln A_{jk}$. Demonstrated numerically in Worked Example 10.5 and Q5 ($\boldsymbol{\alpha}_1^\top \boldsymbol{\beta}_1^{\mathrm{bug}} = 0.039480 \ne 0.036280$). |
| `E-P0-19` | `mlphysical/notes/02_evidence.pdf` Part II (p. 11, p. 20, p. 22 Eq. 33, p. 25 Eq. 64) | Fixed Ising double-counted undirected sum via $\sum_{\{i,j\}\in\mathcal{E}} w_{ij}z_i z_j = \frac{1}{2}\sum_i\sum_{j\in\mathcal{N}(i)} w_{ij}z_i z_j$; ignored uncompiled `"Figure ??"`; restored missing subscripts on $q_i(z_i)$ in Eq. (33); **fixed duplicate $q_i(x_i=1)$ in Eq. (64)** to $(+1)q_i^*(z_i=+1)+(-1)q_i^*(z_i=-1)$; corrected prose `tanh(2a_i)` → `tanh(a_i)`. |
| `E-P0-27` | `comp0137/cs-labs/05_GraphicalModels/functions.py` L53, L74 | Moved `return` outside the forward column loop so the backward pass executes and returns `(best_path, total_cost)`. Also implemented vectorized `dynamic_program_vec` and fixed `practical5a.ipynb` L109 `.reshape((1, nY))` bug via `path_cost()`. |
| `E-P1-15` | `comp0086` 6 non-lecture PDFs (`past-paper/` ×4, `summative/` ×2) | Kept tagged **`[UNVERIFIED / SKIPPED]`** (not read). |
| `E-P2-13` | `comp0086/summative/ssm_kalman.{py,m}`, `ssm_spins.txt` | Fixed L42 assert string `(d, k)` → `(D, D)`; fixed `"innovariations"` → `"innovations"`; removed dead zero-padded `V_joint[-1]` by allocating `(T-1, K, K)`; enforced Joseph PSD update; documented `(1000, 5)` → `(5, 1000)` transpose. |

### C. Additional Inline Mathematical & Code Typos Corrected Directly From Source Files
- **`MLMI/4F10/01`:** cell 6 L208–209 (missing $d$ in $(2\pi)^{d/2}$, missing $-\frac{1}{2}$ in Gaussian exponent, unstated zero-mean); cell 12 L441 ($\sum_{t=1}^{D_t}\to\sum_{i=1}^{D_t}$); cell 12 L464 ($y_{1:T}$ vs $q_{1:T}$).
- **`MLMI/4F13/03`:** L33 (`-1 -> Player 1 wins` → `Player 2 wins`); L194–195 (missing parens and loser sign in TrueSkill $\tilde{\boldsymbol{\mu}}$); L227 (`m_{t\to f}` missing `(t)`); L251 (`\mu` → `\lambda` precision init).
- **`MLMI/MLMI1/06`:** L41 (`p(y_l=1)` → `p(y_1=l)`); L108 (`p(t_t)` → `p(y_t)`); L130 (labels joint $p(\mathbf{z}_{1:T}, \mathbf{x}_{1:T})$ as conditional $p(\mathbf{y}_{1:T}\mid\mathbf{x}_{1:T})$ and omits $p(\mathbf{z}_1)$).
- **`mlphysical/notes/02_evidence.pdf` Part II:** p. 14 code (`scipy.misc.imread` removed, `[1:N]` drops index 0, `im2` overwritten); p. 17 Alg. 2 (`z_1^{(\tau)+1}` → `z_1^{(\tau+1)}`, `p(z_2|\dots)` → `p(z_N|\dots)`); p. 24 (`[1,-]` → `\{-1,+1\}`); p. 26 Alg. 4 (unused `x`, missing superscript on `m_i^{\tau+1}`).
- **`comp0086-lecture-slides.pdf`:** slide 148 (`\hat{z}_i^0` → `\hat{z}_1^0`); slide 158 (omits subscript $t$ on $\mathbf{C}, \boldsymbol{\Sigma}$, writes $\hat{\mathbf{z}}_{t-1}^t$ for $\hat{\mathbf{z}}_t^{t-1}$).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `scipy`, nor `matplotlib` are installed on this VM (no `pip`/`apt`). Every numerical result in Worked Examples 10.1–10.6 and Exercises Q1–Q10 was verified with pure Python 3.12 stdlib (`/tmp/m10_verify/verify_m10_math.py`, exact agreement `< 1e-12` vs. brute-force enumeration and exact $3\times 3$ joint Gaussian conditioning). All Python code blocks in Lab `L12` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated NumPy 2.x/SciPy APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
