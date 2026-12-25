# Chapter 22 — Game Theory, Multi-Agent Equilibria & Causal Inference

> **Module:** `M22` (Part V — Sequential Decision Making, RL & Causal Inference) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 3.5 h | **Lab Time:** 4.0 h | **Companion Lab:** `L28` (*Equilibrium Computation & Lemke–Howson Lab*)

### Prerequisites
- **Chapter 01 (`M01`):** matrix multiplication, transposes, linear systems, invertibility, spectral radius / eigenvalues, and basic vector-space geometry.
- **Chapter 02 (`M02`):** probability spaces, conditional expectation, Law of Total Probability, discrete-time Markov chains, and transition matrices.
- **Chapter 05 (`M05`):** first- and second-order optimality conditions (FOC/SOC), concavity/convexity, constrained optimization, linear programming (LP), and slack variables.
- **Chapter 21 (`M21`):** Markov Decision Processes (MDPs), discounted infinite-horizon returns, geometric series bounds, best-response/value-iteration fixed-point thinking, and Bellman-style linear systems $(\mathbf{I} - \gamma\mathbf{P})^{-1}\mathbf{r}$.
- Everything additional — normal-form games, mixed-strategy Nash Equilibrium (NE), Cournot/Stackelberg oligopoly, best-response dynamics, memory-1 Markovian repeated games, Grim Trigger / Limited Punishment($k$) / Tit-for-Tat thresholds, zero-sum minimax LP duality, bimatrix best-response polyhedra, support & vertex enumeration, **Lemke–Howson** complementary pivoting, structural causal models (SCMs), Pearl's `do`-operator, Simpson's & Berkson's paradoxes, confounders vs. colliders vs. mediators, G-formula ATE estimation, and applied Cox PH sensitivity analysis — is developed self-contained in **§22.0–§22.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate finite and continuous normal-form games, compute pure and mixed Nash equilibria via upper-envelope indifference, saddle-point analysis, and best-response intersections, solve $K$-firm Cournot and leader–follower Stackelberg models, and analyze convergence versus cycling in best-response dynamics.
2. Derive the exact matrix expected return $V_i = \mathbf{p}_0^\top(\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})^{-1}\mathbf{r}_i$ for memory-1 Markovian strategies in the Iterated Prisoner's Dilemma (IPD), and prove exact discount-factor NE thresholds for Grim Trigger, Limited Punishment($k$), and Tit-for-Tat.
3. Reduce two-player zero-sum games to linear programs via the epigraph minimax trick, prove the bimatrix Indifference Principle, compute all Nash equilibria via support and vertex enumeration on normalized best-response polyhedra $(\mathcal{P}, \mathcal{Q})$, and execute **Lemke–Howson** complementary pivoting (both slack-tableau and division-free integer pivoting).
4. Distinguish associational conditioning $P(Y \mid T = t)$ from causal intervention $P(Y \mid \mathrm{do}(T = t))$, resolve Simpson's and Berkson's paradoxes via the back-door adjustment formula and collider analysis, estimate the Average Treatment Effect (ATE) via the 3-step G-formula, and apply confounder-versus-mediator reasoning in clinical survival analysis (Cox proportional hazards).
5. Complete **Companion Lab `L28`**, implementing and verifying all equilibrium solvers (`nashpy` cross-checks, Cournot dynamics, IPD Markov matrix vs. Monte Carlo, minimax LP, support/vertex enumeration, non-mutating DFS, and Lemke–Howson pivoting) with all upstream errata resolved.

---

## `22.0` Prerequisite Bridge: First-Order Conditions, Discrete Markov Chains & Linear Programming

### Unified Notation Bridge

`M22` synthesizes UCL `comp0124-multi-agent-artificial-intelligence` (`MAAI-lab1`–`MAAI-lab4`), Cambridge `mlphysical` (`slides/07-01-causal-inference.pdf`), and Oxford `rap_wearables` (`4_Disease_Association_Analysis.Rmd`). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.8, this chapter enforces canonical notation globally and disambiguates every source collision:

| Concept | Canonical Symbol (Ch. 22) | Source Variants Replaced | Scope / Notes |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, q, t, u, v$; bold lowercase $\mathbf{x}, \mathbf{y}, \mathbf{p}_0, \mathbf{r}_i, \mathbf{1}, \mathbf{0}$; bold uppercase $\mathbf{A}, \mathbf{B}, \mathbf{P}, \mathbf{I}$ | Mixed plain/bold; `A^T` | Transpose $\top$; fixed uppercase $M, N, K, T$ for sizes/dimensions |
| Bimatrix game payoffs | $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{M \times N}$ (row player 1, col player 2) | `MAAI-lab1..3`: $\mathbf{R}^1, \mathbf{R}^2$ or $\mathbf{R}^A, \mathbf{R}^B$ | Zero-sum iff $\mathbf{B} = -\mathbf{A}$; expected payoffs $u_1(\mathbf{x}, \mathbf{y}) = \mathbf{x}^\top\mathbf{A}\mathbf{y}$, $u_2(\mathbf{x}, \mathbf{y}) = \mathbf{x}^\top\mathbf{B}\mathbf{y}$ |
| Mixed-strategy simplex | $\Delta_{\mathcal{A}_i}$ (shorthand $\Delta_M, \Delta_N$); $\mathbf{x} \in \Delta_M, \mathbf{y} \in \Delta_N$ | `MAAI-lab1`: $\alpha, \beta$; `MAAI-lab4`: $\mu, \nu, x, y$ | Always column probability vectors ($\mathbf{x} \ge \mathbf{0}, \mathbf{1}^\top\mathbf{x} = 1$) |
| Repeated-game discount factor | **$\delta_{\mathrm{disc}} \in (0, 1)$** | `comp0124`: $\delta$ | Disambiguated from RL discount $\gamma$, TD RPE $\delta_t$, and Kronecker $\delta_{ij}$ |
| Cournot/Stackelberg quantities & parameters | Quantities $q_i$, total $Q = \sum_{i=1}^K q_i$, intercept $p_0$, slope $b > 0$, marginal cost $c_i$ | `MAAI-lab2`: $a_i, \alpha, \gamma_i$ | Avoids collision with discrete action $a$, RL discount $\gamma$, and step size $\alpha$ |
| Best-response polyhedra | $\bar{\mathcal{P}}, \bar{\mathcal{Q}}$ (unnormalized); $\mathcal{P}, \mathcal{Q}$ (normalized) | `MAAI-lab4`: $\bar{P}, \bar{Q}, P, Q$ | Distinct from probability $P(\cdot)$, Markov matrix $\mathbf{P}$, and state value $Q^\pi$ |
| Support sets & vertex labels | $I \subseteq \{1,\dots,M\}$, $J \subseteq \{1,\dots,N\}$; full label set $\mathcal{L}_{\mathrm{all}} = \{1,\dots,M+N\}$ (0-indexed $\{0,\dots,M+N-1\}$ in code) | `MAAI-lab4`: mixes 0- and 1-indexing | Explicitly state 0- vs. 1-indexing whenever tracing tableau columns |
| Causal variables & intervention | Treatment $T$, outcome $Y$, confounders $\mathbf{Z}$, collider $C$, mediator $M_{\mathrm{med}}$; $\mathrm{do}(T = t)$, $\mathrm{ATE}(t_1, t_2)$ | `07-01`: $T, Y, Z, \mathbb{P}$ | Always separate $P(Y \mid T=t)$ (observational) from $P(Y \mid \mathrm{do}(T=t))$ (interventional) |
| Clinical survival hazard & ratio | $h(t \mid \mathbf{x}) = h_0(t)\exp(\boldsymbol{\beta}^\top\mathbf{x})$, $\mathrm{HR}$, $\mathrm{OR}$, $\mathrm{RR}$ | `rap_wearables`: R formula labels | Never equate $\mathrm{OR}$ with $\mathrm{RR}$ unless rare-disease assumption holds |

### 1. Concave Quadratic Optimization, First-Order Conditions & Boundary Projection

Consider a scalar player choosing $q \in [0, q_{\max}]$ to maximize a smooth utility $u(q)$. If $u$ is twice continuously differentiable:
- **First-order condition (FOC):** Any *interior* maximizer $q^* \in (0, q_{\max})$ satisfies $u'(q^*) = 0$.
- **Second-order condition (SOC):** If $u''(q) < 0$ for all $q \in [0, q_{\max}]$, then $u$ is **strictly concave**, so any stationary point $q^*$ is the **unique global maximizer** on $\mathbb{R}$.
- **Boundary projection:** For a strictly concave univariate function, if the unconstrained root $\tilde{q}$ falls outside $[0, q_{\max}]$, the constrained maximizer is the projection $\mathrm{clip}(\tilde{q}, 0, q_{\max})$: specifically, $q^* = 0$ if $\tilde{q} \le 0$ (e.g., firm marginal cost exceeds market price even at zero output) and $q^* = q_{\max}$ if $\tilde{q} \ge q_{\max}$.

For a quadratic revenue-minus-cost payoff $u_i(q_i, q_{-i}) = q_i\bigl(p_0 - b(q_i + Q_{-i})\bigr) - c_i q_i$ with $b > 0$ and $Q_{-i} = \sum_{j \ne i} q_j$:
$$\frac{\partial u_i}{\partial q_i} = p_0 - c_i - b Q_{-i} - 2b q_i, \qquad \frac{\partial^2 u_i}{\partial q_i^2} = -2b < 0.$$
Setting $\partial u_i / \partial q_i = 0$ and clipping at zero (since negative production is forbidden) gives the unique best response
$$q_i^{\mathrm{BR}}(Q_{-i}) = \max\!\left(0,\; \frac{p_0 - c_i - b Q_{-i}}{2b}\right).$$

### 2. Discrete-Time Markov Chains & the Neumann Series

Let $\{S_k\}_{k=0}^\infty$ be a time-homogeneous discrete-time Markov chain on a finite state space $\mathcal{S} = \{1, \dots, S\}$ with row-stochastic transition matrix $\mathbf{P} \in \mathbb{R}^{S \times S}$:
$$P_{rs} = P(S_{k+1} = s \mid S_k = r) \ge 0, \qquad \sum_{s=1}^S P_{rs} = 1 \quad \forall r \in \mathcal{S}.$$
Let $\mathbf{p}_k \in \Delta_S$ be the **column vector** of state probabilities at time $k$, so $\mathbf{p}_k^\top$ is a row vector. By the Law of Total Probability,
$$p_{k+1, s} = \sum_{r=1}^S p_{k, r} P_{rs} \iff \mathbf{p}_{k+1}^\top = \mathbf{p}_k^\top \mathbf{P} \implies \mathbf{p}_k^\top = \mathbf{p}_0^\top \mathbf{P}^k.$$

**Theorem 22.1 (Neumann Series for Discounted Stochastic Matrices).** For any row-stochastic matrix $\mathbf{P} \in \mathbb{R}^{S \times S}$ and discount factor $\delta_{\mathrm{disc}} \in [0, 1)$, the matrix $\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P}$ is nonsingular and
$$\sum_{k=0}^\infty \delta_{\mathrm{disc}}^k \mathbf{P}^k = (\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})^{-1}.$$

*Proof.* Since $\mathbf{P}$ is row-stochastic, its induced $\ell_\infty$ operator norm is $\|\mathbf{P}\|_\infty = \max_r \sum_s |P_{rs}| = 1$. Hence every eigenvalue $\lambda$ of $\mathbf{P}$ satisfies $|\lambda| \le 1$, so the spectral radius of $\delta_{\mathrm{disc}}\mathbf{P}$ satisfies $\rho(\delta_{\mathrm{disc}}\mathbf{P}) \le \|\delta_{\mathrm{disc}}\mathbf{P}\|_\infty = \delta_{\mathrm{disc}} < 1$. Therefore $1$ is not an eigenvalue of $\delta_{\mathrm{disc}}\mathbf{P}$, making $\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P}$ invertible. Let $\mathbf{S}_T = \sum_{k=0}^T \delta_{\mathrm{disc}}^k \mathbf{P}^k$. The telescoping identity gives
$$(\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})\mathbf{S}_T = \mathbf{I} - (\delta_{\mathrm{disc}}\mathbf{P})^{T+1}.$$
Because $\|(\delta_{\mathrm{disc}}\mathbf{P})^{T+1}\|_\infty \le \delta_{\mathrm{disc}}^{T+1} \to 0$ as $T \to \infty$, multiplying by $(\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})^{-1}$ yields $\lim_{T\to\infty} \mathbf{S}_T = (\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})^{-1}$. $\square$

For a bounded reward vector $\mathbf{r} \in \mathbb{R}^S$ with $|r_s| \le r_{\max}$, the infinite-horizon expected discounted return from initial distribution $\mathbf{p}_0$ is $\mathbf{p}_0^\top(\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})^{-1}\mathbf{r}$, and truncating after $T$ periods ($k = 0, \dots, T-1$) incurs absolute error at most $\frac{r_{\max}\,\delta_{\mathrm{disc}}^T}{1 - \delta_{\mathrm{disc}}}$.

### 3. Linear Programming, Slack Variables, Epigraph Trick & Basis Pivoting

A **linear program (LP)** in standard equality form minimizes a linear objective over a convex polyhedron:
$$\min_{\mathbf{x} \in \mathbb{R}^n}\; \mathbf{c}^\top \mathbf{x} \qquad \text{s.t.} \quad \mathbf{G}\mathbf{x} = \mathbf{h}, \quad \mathbf{x} \ge \mathbf{0},$$
where $\mathbf{G} \in \mathbb{R}^{m \times n}$ has full row rank $m \le n$. Any maximization objective converts via $\max \mathbf{c}^\top\mathbf{x} \iff \min (-\mathbf{c})^\top\mathbf{x}$. Any inequality constraint $\mathbf{g}_i^\top \mathbf{x} \le h_i$ converts to an equality by introducing a nonnegative **slack variable** $s_i \ge 0$:
$$\mathbf{g}_i^\top \mathbf{x} + s_i = h_i, \qquad s_i \ge 0.$$
Notice that $s_i = 0$ if and only if inequality $i$ is **tight (active)** at $\mathbf{x}$.

**Epigraph (Minimax) Trick.** To minimize a pointwise maximum of $M$ linear functions $f(\mathbf{y}) = \max_{1 \le i \le M} \mathbf{g}_i^\top \mathbf{y}$ over a polyhedron $\mathcal{Y}$, introduce a free scalar epigraph variable $w_{\max} \in \mathbb{R}$:
$$\min_{\mathbf{y} \in \mathcal{Y}}\; \max_{1 \le i \le M} \mathbf{g}_i^\top \mathbf{y} \iff \min_{\mathbf{y} \in \mathcal{Y},\, w_{\max} \in \mathbb{R}}\; w_{\max} \quad \text{s.t.} \quad \mathbf{g}_i^\top \mathbf{y} - w_{\max} \le 0 \quad \forall i \in \{1, \dots, M\}.$$
At optimality, $w_{\max}^* = \max_i \mathbf{g}_i^\top \mathbf{y}^*$; otherwise $w_{\max}$ could be lowered strictly without violating any inequality. Crucially, **$w_{\max}$ is unrestricted in sign** (`bounds=(None, None)` in `scipy.optimize.linprog` when negative values are possible!).

**Basic Feasible Solutions (BFS) & Minimum-Ratio Pivoting.** For $\mathbf{G}\mathbf{z} = \mathbf{h}, \mathbf{z} \ge \mathbf{0}$ with $\mathbf{G} \in \mathbb{R}^{m \times n}$ (full row rank $m$), a **basis** $\mathcal{B} = (b_1, \dots, b_m)$ selects $m$ linearly independent columns forming an invertible submatrix $\mathbf{G}_{\mathcal{B}} \in \mathbb{R}^{m \times m}$. Setting all nonbasic variables $z_j = 0$ ($j \notin \mathcal{B}$) yields the unique basic solution $\mathbf{z}_{\mathcal{B}} = \mathbf{G}_{\mathcal{B}}^{-1}\mathbf{h}$; it is a **BFS** (geometrically, a **vertex** of the polyhedron) if $\mathbf{z}_{\mathcal{B}} \ge \mathbf{0}$.

To move along an edge of the polyhedron by **entering** a nonbasic index $e \notin \mathcal{B}$ (increasing $z_e = \theta \ge 0$ while keeping all other nonbasic variables at zero), feasibility requires
$$\mathbf{z}_{\mathcal{B}}(\theta) = \mathbf{G}_{\mathcal{B}}^{-1}\mathbf{h} - \theta\,\mathbf{G}_{\mathcal{B}}^{-1}\mathbf{G}_{:,e} = \mathbf{z}_{\mathcal{B}} - \theta\,\mathbf{d} \ge \mathbf{0}, \qquad \mathbf{d} = \mathbf{G}_{\mathcal{B}}^{-1}\mathbf{G}_{:,e}.$$
To maintain nonnegativity while increasing $\theta$ as far as possible, the **minimum-ratio test** selects the leaving row
$$t^* = \arg\min_{\substack{1 \le i \le m \\ d_i > 0}} \frac{z_{b_i}}{d_i}, \qquad \theta^* = \frac{z_{b_{t^*}}}{d_{t^*}}.$$
Replacing $b_{t^*}$ with $e$ produces an adjacent BFS sharing $m - 1$ basic variables (and, in the dual halfspace picture, $m - 1$ active hyperplanes). A basis is **nondegenerate** if $z_{b_i} > 0$ for all $i$ (so $\theta^* > 0$ and the leaving row $t^*$ is unique whenever $\theta^*$ has no ties).

### Worked Example 22.0 — Bakery LP, Epigraph Trick & Neumann Series

1. **Bakery LP (`MAAI-lab4` Q1).** A bakery solves
   $$\max_{x_1, x_2 \ge 0}\; 8x_1 + 5x_2 \quad \text{s.t.} \quad 6x_1 + 3x_2 \le 102, \quad x_1 + 2x_2 \le 96.$$
   Divide the first constraint by 3: $2x_1 + x_2 \le 34$. Notice that for any $(x_1, x_2) \ge \mathbf{0}$ satisfying $2x_1 + x_2 \le 34$, we automatically have $x_1 + 2x_2 \le 2(2x_1 + x_2) \le 68 < 96$ — so **constraint 2 is strictly redundant**! The feasible triangle has vertices:
   - $(0, 0) \implies 8(0) + 5(0) = 0$;
   - $(17, 0) \implies 8(17) + 5(0) = 136$;
   - $(0, 34) \implies 8(0) + 5(34) = \mathbf{170}$.
   Hence the unique exact optimum is $(x_1^*, x_2^*) = (0, 34)$ with profit **£170** (slack variables $s_1 = 0, s_2 = 28$). *(Source note: `MAAI-lab4` Cell 5 prints saved output `[12., 30.] -246.0`, which violates $6(12) + 3(30) = 162 \not\le 102$ and instead corresponds to right-hand sides such as `b_ub = [162, 72]`; see Editorial & Errata Appendix.)*

2. **Minimax epigraph example.** Minimize $|x - 1| = \max(x - 1, -x + 1)$ over $x \in \mathbb{R}$:
   $$\min_{x, w_{\max} \in \mathbb{R}}\; w_{\max} \quad \text{s.t.} \quad x - w_{\max} \le 1, \quad -x - w_{\max} \le -1.$$
   Adding the two constraints gives $-2w_{\max} \le 0 \implies w_{\max} \ge 0$, achieved uniquely at $x^* = 1, w_{\max}^* = 0$.

3. **2×2 Markov chain Neumann series check.** Let $\mathbf{P} = \begin{pmatrix} 0.8 & 0.2 \\ 0.4 & 0.6 \end{pmatrix}$, $\delta_{\mathrm{disc}} = 0.9$, and $\mathbf{r} = \begin{pmatrix} 2 \\ 1 \end{pmatrix}$. Then
   $$\mathbf{I} - 0.9\mathbf{P} = \begin{pmatrix} 0.28 & -0.18 \\ -0.36 & 0.46 \end{pmatrix}, \qquad \det(\mathbf{I} - 0.9\mathbf{P}) = 0.28(0.46) - (-0.18)(-0.36) = 0.1288 - 0.0648 = 0.064.$$
   Solving $(\mathbf{I} - 0.9\mathbf{P})\mathbf{v} = \mathbf{r}$ gives
   $$\mathbf{v} = \frac{1}{0.064}\begin{pmatrix} 0.46 & 0.18 \\ 0.36 & 0.28 \end{pmatrix}\begin{pmatrix} 2 \\ 1 \end{pmatrix} = \frac{1}{0.064}\begin{pmatrix} 1.10 \\ 1.00 \end{pmatrix} = \begin{pmatrix} 17.1875 \\ 15.6250 \end{pmatrix}.$$
   Pure-Python verification against the truncated partial sum $\sum_{k=0}^{250} 0.9^k \mathbf{P}^k \mathbf{r}$ matches to maximum error $\mathbf{5.52 \times 10^{-11}}$.

---

## `22.1` Normal-Form Games, Mixed NE, Cournot/Stackelberg Duopoly & Best-Response Dynamics

### 1. Finite Normal-Form Games, Mixed Extensions & Nash Equilibrium

A finite $K$-player **normal-form (strategic-form / matrix) game** is a tuple $\Gamma = (\mathcal{N}, \{\mathcal{A}_i\}_{i=1}^K, \{u_i\}_{i=1}^K)$, where:
- $\mathcal{N} = \{1, \dots, K\}$ is the finite set of players;
- $\mathcal{A}_i$ is the finite pure-action set of player $i$, with joint action profile $a = (a_1, \dots, a_K) \in \mathcal{A} = \prod_{i=1}^K \mathcal{A}_i$ (write $a_{-i}$ for all opponents' actions);
- $u_i : \mathcal{A} \to \mathbb{R}$ is player $i$'s scalar payoff function.

A **mixed strategy** for player $i$ is a probability distribution $\boldsymbol{\pi}_i \in \Delta_{\mathcal{A}_i} = \{\mathbf{p} \in \mathbb{R}^{|\mathcal{A}_i|} : p_a \ge 0,\; \sum_{a \in \mathcal{A}_i} p_a = 1\}$. Under independent randomization across players, the **expected payoff** of player $i$ is
$$V_i(\boldsymbol{\pi}_i, \boldsymbol{\pi}_{-i}) = \sum_{a \in \mathcal{A}} \left(\prod_{j=1}^K \pi_j(a_j)\right) u_i(a).$$
For a two-player **bimatrix game** $(\mathbf{A}, \mathbf{B})$ with $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{M \times N}$ ($M = |\mathcal{A}_1|$, $N = |\mathcal{A}_2|$), denoting $\mathbf{x} \in \Delta_M$ for the row player and $\mathbf{y} \in \Delta_N$ for the column player, expected payoffs take the bilinear matrix forms
$$V_1(\mathbf{x}, \mathbf{y}) = \mathbf{x}^\top \mathbf{A} \mathbf{y} = \sum_{i=1}^M \sum_{j=1}^N x_i A_{ij} y_j, \qquad V_2(\mathbf{x}, \mathbf{y}) = \mathbf{x}^\top \mathbf{B} \mathbf{y} = \sum_{i=1}^M \sum_{j=1}^N x_i B_{ij} y_j.$$
For $2 \times 2$ games parameterized by $x_1 = p$ (so $\mathbf{x} = (p, 1-p)^\top$) and $y_1 = q$ (so $\mathbf{y} = (q, 1-q)^\top$), this expands to
$$V_i(p, q) = pq\,r^{(i)}_{11} + p(1-q)\,r^{(i)}_{12} + (1-p)q\,r^{(i)}_{21} + (1-p)(1-q)\,r^{(i)}_{22}.$$

**Definition 22.1 (Best-Response Correspondence & Nash Equilibrium).** Player $i$'s **best-response correspondence** to opponents' profile $\boldsymbol{\pi}_{-i}$ is
$$\mathrm{BR}_i(\boldsymbol{\pi}_{-i}) \triangleq \arg\max_{\boldsymbol{\pi}_i \in \Delta_{\mathcal{A}_i}}\; V_i(\boldsymbol{\pi}_i, \boldsymbol{\pi}_{-i}).$$
A strategy profile $\boldsymbol{\pi}^* = (\boldsymbol{\pi}_1^*, \dots, \boldsymbol{\pi}_K^*)$ is a **Nash Equilibrium (NE)** if every player simultaneously plays a best response:
$$\boldsymbol{\pi}_i^* \in \mathrm{BR}_i(\boldsymbol{\pi}_{-i}^*) \iff V_i(\boldsymbol{\pi}_i^*, \boldsymbol{\pi}_{-i}^*) \ge V_i(\boldsymbol{\pi}_i, \boldsymbol{\pi}_{-i}^*) \quad \forall \boldsymbol{\pi}_i \in \Delta_{\mathcal{A}_i},\;\forall i \in \mathcal{N}.$$
A NE is **pure** if every $\boldsymbol{\pi}_i^*$ is a Dirac point mass (one-hot vertex of $\Delta_{\mathcal{A}_i}$), and **mixed** (strictly mixed if all probabilities are positive) otherwise.

**Theorem 22.2 (Nash, 1950 — Existence of Mixed NE).** Every finite normal-form game $\Gamma$ possesses at least one mixed-strategy Nash equilibrium.

*Proof idea.* Define the product simplex $\Delta = \prod_{i=1}^K \Delta_{\mathcal{A}_i}$, which is nonempty, compact, and convex in Euclidean space. The joint best-response correspondence $\mathrm{BR}(\boldsymbol{\pi}) = \prod_{i=1}^K \mathrm{BR}_i(\boldsymbol{\pi}_{-i})$ maps $\Delta$ into nonempty convex subsets of $\Delta$ (since $V_i(\cdot, \boldsymbol{\pi}_{-i})$ is linear on a compact simplex) and has a closed graph (by continuity of $V_i$). By **Kakutani's Fixed-Point Theorem** (or Brouwer's theorem applied to Nash's continuous regret-update map), there exists $\boldsymbol{\pi}^* \in \Delta$ with $\boldsymbol{\pi}^* \in \mathrm{BR}(\boldsymbol{\pi}^*)$. $\square$

*Dominance & Pareto Efficiency.* Strategy $a_i$ **strictly dominates** $a_i'$ if $u_i(a_i, a_{-i}) > u_i(a_i', a_{-i})$ for all $a_{-i}$ (a strictly dominated pure strategy receives probability 0 in *every* NE). An outcome $a$ is **Pareto dominated** by $a'$ if $u_i(a') \ge u_i(a)$ for all $i$ with strict inequality for at least one $i$; otherwise $a$ is **Pareto efficient**. Crucially, Nash equilibria need **not** be Pareto efficient (e.g., mutual defection in the Prisoner's Dilemma).

### 2. Canonical $2 \times 2$ Games: Indifference, Saddle Points & Best-Response Curves

Because $V_1(\mathbf{x}, \mathbf{y})$ is linear in $\mathbf{x}$, a mixed strategy with $p \in (0, 1)$ can be a best response to $\mathbf{y} = (q, 1-q)^\top$ **if and only if** player 1 is indifferent between both pure actions:
$$(\mathbf{A}\mathbf{y})_1 = (\mathbf{A}\mathbf{y})_2 \iff A_{11} q + A_{12}(1-q) = A_{21} q + A_{22}(1-q) \implies q^* = \frac{A_{22} - A_{12}}{(A_{11} - A_{21}) + (A_{22} - A_{12})}.$$
Symmetrically, player 2's indifference determines player 1's mixing probability $p^*$:
$$(\mathbf{B}^\top\mathbf{x})_1 = (\mathbf{B}^\top\mathbf{x})_2 \iff B_{11} p + B_{21}(1-p) = B_{12} p + B_{22}(1-p) \implies p^* = \frac{B_{22} - B_{21}}{(B_{11} - B_{12}) + (B_{22} - B_{21})}.$$
This gives the **upper-envelope method**: plot the two lines $V_1(1, q)$ and $V_1(0, q)$ against $q \in [0, 1]$; the upper envelope traces player 1's best payoff, and the crossing point marks $q^*$ where player 1's best-response correspondence jumps vertically between $p = 0$ and $p = 1$.

Table 22.1 collects all five canonical $2 \times 2$ games from `MAAI-lab1` and `MAAI-lab2`:

| Game (Source) | $\mathbf{A}$ (Row 1) | $\mathbf{B}$ (Col 2) | Pure NEs $(p, q)$ | Mixed NE $(p^*, q^*)$ | Equilibrium Payoffs $(u_1, u_2)$ |
|---|---|---|---|---|---|
| **Watching Movies** (`lab1` Q2–Q4) | $\begin{pmatrix} 3 & 1 \\ 0 & 2 \end{pmatrix}$ | $\begin{pmatrix} 2 & 1 \\ 0 & 3 \end{pmatrix}$ | $(1,1)$, $(0,0)$ | $\bigl(\tfrac{3}{4},\, \tfrac{1}{4}\bigr)$ | $(3,2)$, $(2,3)$, $(\tfrac{3}{2}, \tfrac{3}{2})$ |
| **Matching Pennies** (`lab1` Q5–Q7) | $\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}$ | $\begin{pmatrix} -1 & 1 \\ 1 & -1 \end{pmatrix}$ | None | $\bigl(\tfrac{1}{2},\, \tfrac{1}{2}\bigr)$ | $(0, 0)$ *(saddle point)* |
| **Hawk–Dove** (`lab1` Q8–Q10) | $\begin{pmatrix} 0 & 3 \\ 1 & 2 \end{pmatrix}$ | $\begin{pmatrix} 0 & 1 \\ 3 & 2 \end{pmatrix}$ | $(1,0)$, $(0,1)$ | $\bigl(\tfrac{1}{2},\, \tfrac{1}{2}\bigr)$ | $(3,1)$, $(1,3)$, $(\tfrac{3}{2}, \tfrac{3}{2})$ |
| **Pure Coordination** (`lab2` Q1) | $\begin{pmatrix} 1 & 0 \\ 0 & 4 \end{pmatrix}$ | $\begin{pmatrix} 1 & 0 \\ 0 & 4 \end{pmatrix}$ | $(1,1)$, $(0,0)$ | $\bigl(\tfrac{4}{5},\, \tfrac{4}{5}\bigr)$ | $(1,1)$, $(4,4)$, $(\tfrac{4}{5}, \tfrac{4}{5})$ |
| **Asymmetric $2\times 2$** (`lab2` Q2) | $\begin{pmatrix} 1 & 3 \\ 4 & 0 \end{pmatrix}$ | $\begin{pmatrix} -1 & 0 \\ 2 & -1 \end{pmatrix}$ | $(1,0)$, $(0,1)$ | $\bigl(\tfrac{3}{4},\, \tfrac{1}{2}\bigr)$ | $(3,0)$, $(4,2)$, $(2, -\tfrac{1}{4})$ |

*Erratum check (`MAAI-lab1` Cell 13):* For **Watching Movies**, **Bob's** indifference condition determines Alice's strategy $p^*$:
$$2p + 0(1-p) = 1p + 3(1-p) \implies 4p = 3 \implies p^* = \tfrac{3}{4},$$
and **Alice's** indifference condition determines Bob's strategy $q^*$:
$$3q + 1(1-q) = 0q + 2(1-q) \implies 4q = 1 \implies q^* = \tfrac{1}{4}.$$
(Upstream `MAAI-lab1` Cell 13 swaps the labels "Alice" and "Bob" above those two equations.)

*Saddle-point check (`MAAI-lab1` Cell 24):* In **Matching Pennies**, $V_1(p, q) = (2p - 1)(2q - 1)$, a hyperbolic paraboloid whose unique saddle point is $(p^*, q^*) = (0.5, 0.5)$ where $V_1(0.5, q) = 0$ is minimized over $q$ and maximized over $p$. Note that when evaluating on a 2D NumPy grid `X, Y = np.meshgrid(p_grid, q_grid, indexing='ij')`, axis 0 indexes `p` and axis 1 indexes `q`; default `indexing='xy'` transposes the axes and swaps `sp[0]`/`sp[1]`!

*Equilibrium selection note (`MAAI-lab2` Q1c):* In Pure Coordination ($\mathbf{A} = \mathbf{B} = \mathrm{diag}(1, 4)$), $(2, 2)$ yielding $(4, 4)$ both **Pareto dominates** $(1, 1)$ and $(\frac{4}{5}, \frac{4}{5})$ and **risk-dominates** $(1, 1)$ (Harsanyi–Selten risk dominance compares deviation-loss products: $(4-0)(4-0) = 16 > (1-0)(1-0) = 1$; equivalently, action 2 is the unique best response whenever the opponent plays action 2 with probability $> 1/5$, whereas action 1 requires $> 4/5$). Thus $(2, 2)$ is the focal equilibrium prediction.

*Piecewise best-response correspondence (`MAAI-lab2` Q2):* For $\mathbf{A} = \begin{pmatrix}1&3\\4&0\end{pmatrix}, \mathbf{B} = \begin{pmatrix}-1&0\\2&-1\end{pmatrix}$:
- Alice's pure-action payoffs: $V_1(1, q) = 3 - 2q$ vs. $V_1(0, q) = 4q$; maximum payoff is $\max(3 - 2q, 4q)$ with
  $$\mathrm{BR}_1(q) = \begin{cases} \{1\}, & 0 \le q < \tfrac{1}{2}, \\ [0, 1], & q = \tfrac{1}{2}, \\ \{0\}, & \tfrac{1}{2} < q \le 1. \end{cases}$$
- Bob's pure-action payoffs: $V_2(p, 1) = 2 - 3p$ vs. $V_2(p, 0) = p - 1$; maximum payoff is $\max(2 - 3p, p - 1)$ with
  $$\mathrm{BR}_2(p) = \begin{cases} \{1\}, & 0 \le p < \tfrac{3}{4}, \\ [0, 1], & p = \tfrac{3}{4}, \\ \{0\}, & \tfrac{3}{4} < p \le 1. \end{cases}$$
Plotting both correspondences on $[0, 1]^2$ reveals three intersections: $(1, 0)$, $(0, 1)$, and $(\frac{3}{4}, \frac{1}{2})$.

### 3. Continuous Cournot Oligopoly & Stackelberg Leader–Follower Games

In a **Cournot market**, $K$ firms simultaneously choose production quantities $q_i \in [0, q_{\max}]$ facing a linear inverse demand $p(Q) = \max(0, p_0 - bQ)$ with total output $Q = \sum_{j=1}^K q_j$, $p_0, b > 0$, and constant marginal cost $c_i \in [0, p_0)$. Firm $i$'s profit is
$$u_i(q_i, q_{-i}) = q_i\,p(Q) - c_i q_i.$$

**Symmetric $K$-Firm Cournot NE & Competitive Limit (`MAAI-lab2` Q3).** Let $c_i = c$ for all $i = 1, \dots, K$. Assuming positive market price at equilibrium, firm $i$'s FOC yields
$$p_0 - c - b\sum_{j \ne i} q_j - 2b q_i = 0 \iff p_0 - c - b Q^* - b q_i^* = 0.$$
Summing over all $i = 1, \dots, K$ gives $K(p_0 - c) - (K + 1)b Q^* = 0$, so
$$Q^* = \frac{K(p_0 - c)}{(K + 1)b}, \qquad q_i^* = \frac{p_0 - c}{(K + 1)b}, \qquad p^* = p_0 - bQ^* = \frac{p_0 + Kc}{K + 1}, \qquad u_i^* = \frac{(p_0 - c)^2}{(K + 1)^2 b}.$$
(For `MAAI-lab2` Q3 with $b = 1$: $q_i^* = (p_0 - c)/(K + 1)$ and $p^* = (p_0 + Kc)/(K + 1)$.) Taking the competitive limit:
$$\lim_{K \to \infty} p^* = \lim_{K \to \infty} \frac{p_0/K + c}{1 + 1/K} = c, \qquad \lim_{K \to \infty} Q^* = \frac{p_0 - c}{b}, \qquad \lim_{K \to \infty} u_i^* = 0.$$
As the number of firms grows without bound, price converges to marginal cost $c$ (perfect competition) and economic profit vanishes. For $K = 1$ (monopoly), $q_1^* = (p_0 - c)/(2b)$ and $p^* = (p_0 + c)/2$.

**Stackelberg Duopoly via Backward Induction (`MAAI-lab2` Q4).** Now suppose $K = 2$ with sequential moves: the **leader** (firm 1) commits to $q_1 \ge 0$ first; observing $q_1$, the **follower** (firm 2) selects $q_2 \ge 0$. Notice firm 2's pure strategy is now a *function* $s_2 : [0, \infty) \to [0, \infty)$, and we solve for the **Subgame-Perfect Nash Equilibrium (SPNE)** by backward induction:
1. *Stage 2 (follower):* Given any $q_1$, firm 2 plays its Cournot best response:
   $$q_2^{\mathrm{BR}}(q_1) = \max\!\left(0,\; \frac{p_0 - c_2 - b q_1}{2b}\right).$$
2. *Stage 1 (leader):* Anticipating $q_2^{\mathrm{BR}}(q_1)$ in the interior regime $q_1 < (p_0 - c_2)/b$, firm 1 maximizes
   $$u_1\bigl(q_1, q_2^{\mathrm{BR}}(q_1)\bigr) = q_1\!\left(p_0 - b q_1 - \frac{p_0 - c_2 - b q_1}{2} - c_1\right) = q_1\!\left(\frac{p_0 + c_2 - 2c_1}{2} - \frac{b}{2} q_1\right).$$
   Its FOC $\frac{p_0 + c_2 - 2c_1}{2} - b q_1 = 0$ yields the Stackelberg leader quantity, follower response, price, and profits:
   $$q_1^{\mathrm{S}} = \frac{p_0 + c_2 - 2c_1}{2b}, \qquad q_2^{\mathrm{S}} = \frac{p_0 + 2c_1 - 3c_2}{4b} \quad \text{(if } p_0 + 2c_1 > 3c_2\text{, else } 0\text{)}.$$
   In the symmetric case $c_1 = c_2 = c$:
   $$q_1^{\mathrm{S}} = \frac{p_0 - c}{2b}, \qquad q_2^{\mathrm{S}} = \frac{p_0 - c}{4b}, \qquad p^{\mathrm{S}} = \frac{p_0 + 3c}{4}, \qquad u_1^{\mathrm{S}} = \frac{(p_0 - c)^2}{8b}, \qquad u_2^{\mathrm{S}} = \frac{(p_0 - c)^2}{16b}.$$
   Comparing against symmetric Cournot ($u_1^* = u_2^* = \frac{(p_0 - c)^2}{9b}$): the leader gains a **first-mover advantage** ($\frac{1}{8} > \frac{1}{9}$, producing the monopoly output!) while the follower is squeezed ($\frac{1}{16} < \frac{1}{9}$), and consumers benefit from higher total output ($\frac{3}{4} > \frac{2}{3}$) and lower price.

*Why commitment matters:* The Stackelberg outcome $(q_1^{\mathrm{S}}, q_2^{\mathrm{S}})$ is **not** a simultaneous-move Cournot NE because $q_1^{\mathrm{BR}}(q_2^{\mathrm{S}}) = \frac{3(p_0 - c)}{8b} \ne \frac{p_0 - c}{2b}$; firm 1 profits only because its commitment is irreversible and observable before firm 2 moves. (Note: if $p_0 + 2c_1 \le 3c_2$, the leader deters entry completely if $q_1^{\mathrm{S}}$ lies at or above the limit output $(p_0 - c_2)/b$.)

### 4. Cournot Best-Response Dynamics & Non-Potential Cycling

Consider three discrete-time adjustment rules starting from an initial profile $(q_1^{(0)}, q_2^{(0)})$:
1. **Alternating (Gauss–Seidel) BR:** $q_1^{(t+1)} = q_1^{\mathrm{BR}}(q_2^{(t)})$, then $q_2^{(t+1)} = q_2^{\mathrm{BR}}(q_1^{(t+1)})$.
2. **Simultaneous (Jacobi) BR:** $q_1^{(t+1)} = q_1^{\mathrm{BR}}(q_2^{(t)})$ and $q_2^{(t+1)} = q_2^{\mathrm{BR}}(q_1^{(t)})$.
3. **Average-history BR (window $t_{\mathrm{back}}$):** each firm best-responds to the mean of the opponent's last $t_{\mathrm{back}}$ actions, $\bar{q}_{-i}^{(t)} = \frac{1}{\min(t+1, t_{\mathrm{back}})}\sum_{\tau = \max(0, t - t_{\mathrm{back}} + 1)}^t q_{-i}^{(\tau)}$.

**Theorem 22.3 (Contraction of Linear Cournot Duopoly BR Dynamics).** For interior linear duopoly with $q_1^{\mathrm{BR}}(q_2) = \frac{p_0 - c_1}{2b} - \frac{1}{2}q_2$ and $q_2^{\mathrm{BR}}(q_1) = \frac{p_0 - c_2}{2b} - \frac{1}{2}q_1$, the error vector $\mathbf{e}^{(t)} = \mathbf{q}^{(t)} - \mathbf{q}^*$ satisfies:
- *Simultaneous BR:* $\mathbf{e}^{(t+1)} = \begin{pmatrix} 0 & -1/2 \\ -1/2 & 0 \end{pmatrix}\mathbf{e}^{(t)}$, so $\|\mathbf{e}^{(t)}\|_\infty \le 2^{-t}\|\mathbf{e}^{(0)}\|_\infty$ (linear convergence rate $\frac{1}{2}$ per step).
- *Alternating BR:* $e_1^{(t+1)} = \frac{1}{4} e_1^{(t)}$ and $e_2^{(t+1)} = \frac{1}{4} e_2^{(t)}$, so errors shrink by factor **$\frac{1}{4}$ per full round** (twice as fast per variable update in asymptotic rate).

*General warning — cycling in non-potential games (`MAAI-lab2` Q6):* Best-response dynamics are guaranteed to converge to pure NEs in **exact potential games** (and in 2-player contraction games like Cournot duopoly), *not* in general games! Consider the symmetric $3 \times 3$ game
$$(\mathbf{A}, \mathbf{B}) = \begin{pmatrix} (0,0) & (4,5) & (5,4) \\ (5,4) & (0,0) & (4,5) \\ (4,5) & (5,4) & (0,0) \end{pmatrix}.$$
Every cell off the diagonal gives a strict incentive for one player to switch (e.g., from $(0,0)$ player 1 jumps to row 1 for payoff $5$; then player 2 jumps to col 2 for payoff $5$). Alternating BR from $(0, 0)$ immediately locks into a **6-cycle** of pure strategy profiles:
$$(1, 0) \to (1, 2) \to (0, 2) \to (0, 1) \to (2, 1) \to (2, 0) \to (1, 0) \to \cdots$$
(0-indexed), never visiting any diagonal cell or converging to the unique symmetric mixed NE $\mathbf{x}^* = \mathbf{y}^* = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})^\top$.

### Worked Example 22.1 — Cournot, Stackelberg & BR Trajectories

1. **Cournot Lab 1 (`MAAI-lab1` Part II):** $p(Q) = 2 - 0.01(q_1 + q_2)$, $c_1 = c_2 = 0.5$ ($p_0 = 2, b = 0.01$).
   - Best responses: $q_1^{\mathrm{BR}}(q_2) = 75 - 0.5q_2$, $q_2^{\mathrm{BR}}(q_1) = 75 - 0.5q_1$.
   - Sample checks: $q_1^{\mathrm{BR}}(20) = 65$ gives $u_1(65, 20) = (2 - 0.85 - 0.5)(65) = \mathbf{42.25}$; $q_2^{\mathrm{BR}}(70) = 40$ gives $u_2(70, 40) = (2 - 1.10 - 0.5)(40) = \mathbf{16.0}$.
   - Nash equilibrium: $q_1^* = q_2^* = \mathbf{50}$, $p^* = \mathbf{1.0}$, $u_1^* = u_2^* = \mathbf{25.0}$.
2. **Asymmetric Cournot vs. Stackelberg (`MAAI-lab2` Q5):** $p_0 = 12, b = 1, c_1 = 1, c_2 = 2$.
   - BRs: $q_1^{\mathrm{BR}}(q_2) = (11 - q_2)/2$, $q_2^{\mathrm{BR}}(q_1) = (10 - q_1)/2$.
   - *Cournot NE:* Solve $q_1 = (11 - (10 - q_1)/2)/2 \implies 4q_1 = 12 + q_1 \implies \mathbf{q_1^* = 4, q_2^* = 3}$, $p^* = 5$, $u_1^* = 4(5-1) = \mathbf{16}$, $u_2^* = 3(5-2) = \mathbf{9}$.
   - *Stackelberg SPNE (firm 1 leads):* $q_1^{\mathrm{S}} = \frac{12 + 2 - 2}{2} = \mathbf{6}$, $q_2^{\mathrm{S}} = \frac{10 - 6}{2} = \mathbf{2}$, $p^{\mathrm{S}} = 4$, $u_1^{\mathrm{S}} = 6(4-1) = \mathbf{18}$, $u_2^{\mathrm{S}} = 2(4-2) = \mathbf{4}$. Notice the leader's profit rises from 16 to 18 while the follower's drops from 9 to 4.
   - *BR trajectories from $(0, 0)$ (verified in pure Python):*
     - Alternating BR: $t=1\!: (5.500, 2.250)$, $t=2\!: (4.375, 2.8125)$, $t=5\!: (4.005859, 2.997070)$, $t=10\!: (4.000006, 2.999997)$, $t=20\!: (4.000000, 3.000000)$.
     - Simultaneous BR: $t=1\!: (5.500, 5.000)$, $t=2\!: (3.000, 2.250)$, $t=5\!: (4.093750, 3.125000)$, $t=10\!: (3.996094, 2.997070)$, $t=25\!: (4.000000, 3.000000)$.
     - Average-history BR ($t_{\mathrm{back}} = 3, 5$): converges smoothly without overshooting oscillation, reaching $(4.000000, 3.000000)$ and $(3.999999, 3.000001)$ respectively by $t = 60$.

---

## `22.2` Repeated Games & Markovian IPD

### 1. Infinitely Repeated Games & the Stage-Game Prisoner's Dilemma

In an **infinitely repeated game**, a simultaneous stage game $\Gamma$ is played at discrete rounds $k = 0, 1, 2, \dots$. Player $i$'s action at round $k$ may depend on the full history $h^k = (a^0, \dots, a^{k-1})$. Given an infinite play path $h = (a^0, a^1, \dots)$ and discount factor $\delta_{\mathrm{disc}} \in (0, 1)$, player $i$'s discounted total utility is
$$U_i(h) = \sum_{k=0}^\infty \delta_{\mathrm{disc}}^k\, u_i(a^k).$$
By the geometric series bound (§22.0), truncating simulation rollouts after $T$ rounds ($k = 0, \dots, T-1$) incurs maximum error $\frac{r_{\max}\delta_{\mathrm{disc}}^T}{1 - \delta_{\mathrm{disc}}}$. For the canonical IPD stage game used in `MAAI-lab2` and `MAAI-lab3`,
$$\mathbf{A} = \begin{pmatrix} 2 & 0 \\ 3 & 1 \end{pmatrix}, \qquad \mathbf{B} = \begin{pmatrix} 2 & 3 \\ 0 & 1 \end{pmatrix},$$
with action `0` = Cooperate (`C`) and action `1` = Defect (`D`), the maximum payoff is $r_{\max} = 3$. At $T = 100$ and $\delta_{\mathrm{disc}} = 0.9$, the truncation error is at most $\frac{3 \times 0.9^{100}}{0.1} = \mathbf{7.9684 \times 10^{-4}}$, justifying finite $T = 100$ rollouts as an accurate proxy for the infinite horizon.

In the *one-shot* Prisoner's Dilemma, `D` strictly dominates `C` ($3 > 2$ and $1 > 0$), so $(\mathrm{D}, \mathrm{D})$ with payoff $(1, 1)$ is the unique NE even though $(\mathrm{C}, \mathrm{C})$ gives $(2, 2)$. In the *repeated* game, threats of future punishment sustain cooperation as a NE whenever $\delta_{\mathrm{disc}}$ is sufficiently close to 1 (a concrete instance of the **Folk Theorem**).

### 2. Memory-1 Markovian Strategies & Exact Matrix Expected Return

A **memory-1 Markov strategy** conditions each player's cooperation probability solely on the joint action $s \in \mathcal{S} = \{\mathrm{CC}, \mathrm{CD}, \mathrm{DC}, \mathrm{DD}\}$ (indexed $0, 1, 2, 3$ respectively) of the *immediately preceding* round:
- **Player 1:** initial $P(a_1^0 = \mathrm{C}) = \theta_0$, conditional $\boldsymbol{\theta} = (\theta_1, \theta_2, \theta_3, \theta_4)^\top = \bigl(\pi_1(\mathrm{C}\mid\mathrm{CC}), \pi_1(\mathrm{C}\mid\mathrm{CD}), \pi_1(\mathrm{C}\mid\mathrm{DC}), \pi_1(\mathrm{C}\mid\mathrm{DD})\bigr)^\top$.
- **Player 2:** initial $P(a_2^0 = \mathrm{C}) = \beta_0$, conditional $\boldsymbol{\beta} = (\beta_1, \beta_2, \beta_3, \beta_4)^\top = \bigl(\pi_2(\mathrm{C}\mid\mathrm{CC}), \pi_2(\mathrm{C}\mid\mathrm{CD}), \pi_2(\mathrm{C}\mid\mathrm{DC}), \pi_2(\mathrm{C}\mid\mathrm{DD})\bigr)^\top$.

*(Always verify perspective alignment! State `CD` means player 1 played `C` and player 2 played `D`, so both $\theta_2$ and $\beta_2$ index the exact same joint history `CD`.)*

The initial joint-action distribution column vector $\mathbf{p}_0 \in \Delta_4$ and one-step transition matrix $\mathbf{P}(\boldsymbol{\theta}, \boldsymbol{\beta}) \in \mathbb{R}^{4 \times 4}$ are
$$\mathbf{p}_0 = \begin{pmatrix} \theta_0 \beta_0 \\ \theta_0 (1 - \beta_0) \\ (1 - \theta_0) \beta_0 \\ (1 - \theta_0)(1 - \beta_0) \end{pmatrix}, \qquad \mathbf{P}(\boldsymbol{\theta}, \boldsymbol{\beta}) = \begin{pmatrix}
\theta_1 \beta_1 & \theta_1 (1 - \beta_1) & (1 - \theta_1)\beta_1 & (1 - \theta_1)(1 - \beta_1) \\
\theta_2 \beta_2 & \theta_2 (1 - \beta_2) & (1 - \theta_2)\beta_2 & (1 - \theta_2)(1 - \beta_2) \\
\theta_3 \beta_3 & \theta_3 (1 - \beta_3) & (1 - \theta_3)\beta_3 & (1 - \theta_3)(1 - \beta_3) \\
\theta_4 \beta_4 & \theta_4 (1 - \beta_4) & (1 - \theta_4)\beta_4 & (1 - \theta_4)(1 - \beta_4)
\end{pmatrix}.$$
(For uniform initial randomization $\theta_0 = \beta_0 = 0.5$, $\mathbf{p}_0 = (0.25, 0.25, 0.25, 0.25)^\top$.)

**Derivation of Exact Return.** Let $\mathbf{r}_1 = (2, 0, 3, 1)^\top$ and $\mathbf{r}_2 = (2, 3, 0, 1)^\top$ be the stage-payoff vectors ordered $(\mathrm{CC}, \mathrm{CD}, \mathrm{DC}, \mathrm{DD})$. By induction, $\mathbf{p}_k^\top = \mathbf{p}_0^\top \mathbf{P}^k$ for all $k \ge 0$ (base case $k=0$: $\mathbf{p}_0^\top \mathbf{I} = \mathbf{p}_0^\top$; inductive step: $\mathbf{p}_{k+1}^\top = \mathbf{p}_k^\top \mathbf{P} = \mathbf{p}_0^\top \mathbf{P}^{k+1}$). By linearity of expectation and **Theorem 22.1** (Neumann series, since $\delta_{\mathrm{disc}} \in (0, 1)$ and $\mathbf{P}$ is row-stochastic):
$$V_i(\theta_0, \boldsymbol{\theta}; \beta_0, \boldsymbol{\beta}) = \mathbb{E}\!\left[\sum_{k=0}^\infty \delta_{\mathrm{disc}}^k u_i(a^k)\right] = \sum_{k=0}^\infty \delta_{\mathrm{disc}}^k\,\mathbf{p}_k^\top \mathbf{r}_i = \mathbf{p}_0^\top \left(\sum_{k=0}^\infty \delta_{\mathrm{disc}}^k \mathbf{P}^k\right)\mathbf{r}_i = \mathbf{p}_0^\top (\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})^{-1}\mathbf{r}_i.$$
Notice the direct parallel with the MDP Bellman evaluation equation from Chapter 21 (`M21`): $\mathbf{v} = (\mathbf{I} - \gamma\mathbf{P}^\pi)^{-1}\mathbf{r}^\pi$ is the exact same linear operator!

### 3. Equilibrium Thresholds for Classical IPD Strategies

Consider the general symmetric Prisoner's Dilemma with payoff labels $T > R > P > S$ and $2R > T + S$ (so sustained cooperation outperforms alternating exploitation). For the `MAAI-lab3` matrix: $R = 2$ (`CC`), $T = 3$ (`DC`), $P = 1$ (`DD`), $S = 0$ (`CD`).

1. **Grim Trigger (GT):** Play `C` initially; continue playing `C` as long as the opponent has never played `D`; otherwise play `D` forever.
   - *Mutual cooperation payoff:* $U_{\mathrm{GT}}(\mathrm{C}^\infty) = \sum_{k=0}^\infty \delta_{\mathrm{disc}}^k R = \frac{R}{1 - \delta_{\mathrm{disc}}}$.
   - *Best unilateral deviation:* Defect at round $k = 0$ (earning $T$), triggering permanent mutual defection (earning $P$ for all $k \ge 1$):
     $$U_{\mathrm{dev}} = T + \sum_{k=1}^\infty \delta_{\mathrm{disc}}^k P = T + \frac{\delta_{\mathrm{disc}} P}{1 - \delta_{\mathrm{disc}}}.$$
   - *NE condition:* $\frac{R}{1 - \delta_{\mathrm{disc}}} \ge T + \frac{\delta_{\mathrm{disc}} P}{1 - \delta_{\mathrm{disc}}} \iff R \ge T(1 - \delta_{\mathrm{disc}}) + \delta_{\mathrm{disc}} P \iff \delta_{\mathrm{disc}} \ge \frac{T - R}{T - P}$.
   - For $(T, R, P, S) = (3, 2, 1, 0)$: **$\delta_{\mathrm{disc}} \ge \frac{3 - 2}{3 - 1} = \frac{1}{2}$**. (Moreover, GT is a **Subgame-Perfect NE** for $\delta_{\mathrm{disc}} \ge \frac{1}{2}$ because after any defection history both players play `All-D`, which is itself a NE!)

2. **Limited Punishment($k$) (`LP_k`):** Play `C` until the opponent defects; then play `D` for exactly $k$ consecutive rounds before resetting to `C` *regardless of what the opponent did during punishment*.
   - Under `MAAI-lab3` payoffs $(T, R, P, S) = (3, 2, 1, 0)$, consider player 2 deviating against `LP_k` starting at $t = 0$. If player 2 defects at $t = 0$, `LP_k` plays `D` for rounds $t = 1, \dots, k$ and returns to `C` at $t = k + 1$. Since player 2 earns $P = 1$ (vs. $S = 0$) during punishment, player 2's best response during the $k$ punishment rounds is to play `D` as well (`All-D` for $k + 1$ rounds, i.e., `first_k_d(k + 1)` in `MAAI-lab3` Cell 11!), then revert to `C` at $t = k + 1$ to restart the cycle.
   - By the one-shot deviation principle, sustaining mutual cooperation requires `All-C` over the $(k+1)$-round cycle to beat defecting for $k+1$ rounds (payoff $T$ at $t=0$, then $P$ at $t=1,\dots,k$, then restarting identical continuation value $V_{\mathrm{C}}$ at $t=k+1$):
     $$\sum_{t=0}^k \delta_{\mathrm{disc}}^t R \ge T + \sum_{t=1}^k \delta_{\mathrm{disc}}^t P.$$
   - For general $(T, R, P)$, simplifying the geometric sums gives
     $$(T - R) \le (R - P)\frac{\delta_{\mathrm{disc}}(1 - \delta_{\mathrm{disc}}^k)}{1 - \delta_{\mathrm{disc}}}.$$
   - Substituting $(T, R, P) = (3, 2, 1)$ yields $T - R = R - P = 1$, so
     $$1 - \delta_{\mathrm{disc}} \le \delta_{\mathrm{disc}} - \delta_{\mathrm{disc}}^{k+1} \iff \mathbf{\delta_{\mathrm{disc}}^{k+1} - 2\delta_{\mathrm{disc}} + 1 \le 0}.$$
   - *Exact root analysis on $(0, 1)$:* Let $f_k(\delta_{\mathrm{disc}}) = \delta_{\mathrm{disc}}^{k+1} - 2\delta_{\mathrm{disc}} + 1$. Note $f_k(0) = 1$, $f_k(1) = 0$, and $f_k'(\delta_{\mathrm{disc}}) = (k+1)\delta_{\mathrm{disc}}^k - 2$.
     - **$k = 0$:** $f_0(\delta_{\mathrm{disc}}) = 1 - \delta_{\mathrm{disc}} > 0$ on $(0, 1)$ — **no NE** for any $\delta_{\mathrm{disc}} \in (0, 1)$.
     - **$k = 1$:** $f_1(\delta_{\mathrm{disc}}) = \delta_{\mathrm{disc}}^2 - 2\delta_{\mathrm{disc}} + 1 = (1 - \delta_{\mathrm{disc}})^2 > 0$ on $(0, 1)$ — **no NE** for any $\delta_{\mathrm{disc}} \in (0, 1)$.
     - **$k = 2$:** $f_2(\delta_{\mathrm{disc}}) = \delta_{\mathrm{disc}}^3 - 2\delta_{\mathrm{disc}} + 1 = (\delta_{\mathrm{disc}} - 1)(\delta_{\mathrm{disc}}^2 + \delta_{\mathrm{disc}} - 1) \le 0 \iff \delta_{\mathrm{disc}}^2 + \delta_{\mathrm{disc}} - 1 \ge 0 \iff \delta_{\mathrm{disc}} \ge \frac{\sqrt{5} - 1}{2} \approx \mathbf{0.618034}$ (the reciprocal golden ratio!).
     - **$k \ge 3$:** Unique root $\delta_{\mathrm{disc}}^*(k) \in (0.5, 1)$ strictly decreasing toward $0.5^+$ as $k \to \infty$ (Table 22.2). Note that because $\delta_{\mathrm{disc}}^{k+1} \to 0$ as $k \to \infty$, we recover the Grim Trigger inequality $1 - 2\delta_{\mathrm{disc}} \le 0 \iff \delta_{\mathrm{disc}} \ge 0.5$.

   | $k$ | $0$ | $1$ | $2$ | $3$ | $4$ | $5$ | $6$ | $7$ | $8$ | $9$ | $10$ | $\infty$ (GT) |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | Exact lower bound $\delta_{\mathrm{disc}}^*(k)$ | None | None | $0.618034$ | $0.543689$ | $0.518790$ | $0.508660$ | $0.504138$ | $0.502017$ | $0.500994$ | $0.500493$ | $0.500245$ | $0.500000$ |

3. **Tit-for-Tat (TFT):** Play `C` at $k = 0$; thereafter copy the opponent's immediately preceding action ($a_i^k = a_{-i}^{k-1}$).
   - Against TFT, a deviating opponent faces a two-state decision after defecting once: either keep defecting (`All-D`, earning $T, P, P, P, \dots$) or return to cooperation (`Alternate`: `DCDCDC…`, earning $T, S, T, S, \dots$).
   - *vs. `All-C`:* $U_{\mathrm{All\text{-}C}} = \frac{R}{1 - \delta_{\mathrm{disc}}}$.
   - *vs. `All-D`:* $U_{\mathrm{All\text{-}D}} = T + \frac{\delta_{\mathrm{disc}} P}{1 - \delta_{\mathrm{disc}}} \implies U_{\mathrm{All\text{-}C}} \ge U_{\mathrm{All\text{-}D}} \iff \delta_{\mathrm{disc}} \ge \frac{T - R}{T - P}$.
   - *vs. `Alternate`:* $U_{\mathrm{Alt}} = \frac{T + \delta_{\mathrm{disc}} S}{1 - \delta_{\mathrm{disc}}^2} \implies U_{\mathrm{All\text{-}C}} \ge U_{\mathrm{Alt}} \iff R(1 + \delta_{\mathrm{disc}}) \ge T + \delta_{\mathrm{disc}} S \iff \delta_{\mathrm{disc}} \ge \frac{T - R}{R - S}$.
   - Combining both conditions gives the exact NE threshold for $(\mathrm{TFT}, \mathrm{TFT})$:
     $$\delta_{\mathrm{disc}} \ge \max\!\left(\frac{T - R}{T - P},\; \frac{T - R}{R - S}\right).$$
   - For $(T, R, P, S) = (3, 2, 1, 0)$: $\frac{T-R}{T-P} = \frac{1}{2}$ and $\frac{T-R}{R-S} = \frac{1}{2}$, so **$\delta_{\mathrm{disc}} \ge 0.5$**! At $\delta_{\mathrm{disc}} = 0.5$, all three opponent strategies tie identically at $4.0000$; for $\delta_{\mathrm{disc}} = 0.9$, `All-C` scores $20.0000$, `Alternate` scores $15.7895$, and `All-D` scores $12.0000$; for $\delta_{\mathrm{disc}} = 0.3$, `All-D` ($3.4286$) and `Alternate` ($3.2967$) both beat `All-C` ($2.8571$).
   - *Remark on subgame perfection:* Unlike Grim Trigger, `(TFT, TFT)` is a NE for $\delta_{\mathrm{disc}} \ge 0.5$ but is **not** subgame-perfect for $\delta_{\mathrm{disc}} < 1$ when $T + S < 2R$ (after a `DC` history, TFT itself prefers alternating unless $\delta_{\mathrm{disc}}$ equals $\frac{T-R}{R-S}$ and satisfies both continuation checks).

### Worked Example 22.2 — Memory-1 IPD Analytical vs. Monte Carlo Validation (`MAAI-lab2` Q7–Q8)

Let $\delta_{\mathrm{disc}} = 0.9$, $\theta_0 = \beta_0 = 0.5$, $\boldsymbol{\theta} = (0.1, 0.5, 0.3, 0.2)^\top$, and $\boldsymbol{\beta} = (0.7, 0.4, 0.1, 0.9)^\top$. Computing each row of $\mathbf{P}(\boldsymbol{\theta}, \boldsymbol{\beta})$ gives
$$\mathbf{P} = \begin{pmatrix}
0.07 & 0.03 & 0.63 & 0.27 \\
0.20 & 0.30 & 0.20 & 0.30 \\
0.03 & 0.27 & 0.07 & 0.63 \\
0.18 & 0.02 & 0.72 & 0.08
\end{pmatrix}.$$
Solving $(\mathbf{I} - 0.9\mathbf{P})\mathbf{v}_i = \mathbf{r}_i$ with $\mathbf{r}_1 = (2, 0, 3, 1)^\top$, $\mathbf{r}_2 = (2, 3, 0, 1)^\top$, and $\mathbf{p}_0 = (0.25, 0.25, 0.25, 0.25)^\top$ yields exact infinite-horizon discounted returns:
$$V_1 = \mathbf{p}_0^\top \mathbf{v}_1 = \mathbf{16.939608}, \qquad V_2 = \mathbf{p}_0^\top \mathbf{v}_2 = \mathbf{10.991835}.$$
*(Sanity check: $V_1 + V_2 = 27.931443 \le \frac{4}{1 - 0.9} = 40.0$, because mutual cooperation yields $2+2=4$ while asymmetric exploitation yields $3+0=3$.)* A pure-Python 300-run Monte Carlo validation (`seed=42`, $T = 100$) yields $\hat{V}_1 = 16.999487$ and $\hat{V}_2 = 11.047984$, within sampling noise ($< 0.4\%$ relative error) of the exact closed form.

---

## `22.3` Zero-Sum Minimax LP, Support/Vertex Enumeration & Lemke–Howson Complementary Pivoting

### 1. Two-Player Zero-Sum Games & Minimax LP Reduction

A two-player bimatrix game $(\mathbf{A}, \mathbf{B})$ is **zero-sum** if $\mathbf{B} = -\mathbf{A}$. Player 1 (row) maximizes $\mathbf{x}^\top \mathbf{A} \mathbf{y}$ while player 2 (column) minimizes it.

**Theorem 22.4 (von Neumann Minimax Theorem, 1928).** For every finite matrix $\mathbf{A} \in \mathbb{R}^{M \times N}$,
$$\max_{\mathbf{x} \in \Delta_M}\; \min_{\mathbf{y} \in \Delta_N}\; \mathbf{x}^\top \mathbf{A} \mathbf{y} = \min_{\mathbf{y} \in \Delta_N}\; \max_{\mathbf{x} \in \Delta_M}\; \mathbf{x}^\top \mathbf{A} \mathbf{y} = v^*,$$
where $v^* \in \mathbb{R}$ is the unique **value of the game**. Moreover, $(\mathbf{x}^*, \mathbf{y}^*)$ is a Nash equilibrium iff $\mathbf{x}^*$ achieves the maximin and $\mathbf{y}^*$ achieves the minimax, and every NE yields the same payoff $(v^*, -v^*)$.

**Epigraph LP Formulation.** For any fixed $\mathbf{y} \in \Delta_N$, $\max_{\mathbf{x} \in \Delta_M} \mathbf{x}^\top(\mathbf{A}\mathbf{y}) = \max_{1 \le i \le M} (\mathbf{A}\mathbf{y})_i$ because the maximum of a linear function over a simplex is attained at a vertex. Applying the epigraph trick (§22.0) turns the column player's problem into an LP with $N + 1$ variables $(\mathbf{y}, w_{\max})$:
$$\min_{\mathbf{y} \in \mathbb{R}^N,\, w_{\max} \in \mathbb{R}}\; w_{\max} \qquad \text{s.t.} \quad \mathbf{A}\mathbf{y} - w_{\max}\mathbf{1}_M \le \mathbf{0}_M, \quad \mathbf{1}_N^\top \mathbf{y} = 1, \quad \mathbf{y} \ge \mathbf{0}_N.$$
Its LP **dual** directly solves for the row player's optimal strategy $\mathbf{x}^* \in \Delta_M$ and the exact same game value $v^* = w_{\min}^* = w_{\max}^*$ (strong LP duality proves von Neumann's theorem!):
$$\max_{\mathbf{x} \in \mathbb{R}^M,\, w_{\min} \in \mathbb{R}}\; w_{\min} \qquad \text{s.t.} \quad \mathbf{A}^\top \mathbf{x} - w_{\min}\mathbf{1}_N \ge \mathbf{0}_N, \quad \mathbf{1}_M^\top \mathbf{x} = 1, \quad \mathbf{x} \ge \mathbf{0}_M.$$
*(Pitfall: `scipy.optimize.linprog` defaults to `bounds=(0, None)` for every variable! Always pass `bounds=[(0, None)] * N + [(None, None)]` so negative game values such as $v^* = -2.5$ in $\mathbf{A} = \begin{pmatrix}-3&-1\\-2&-4\end{pmatrix}$ are not falsely clipped to 0!)*

### 2. Bimatrix Best-Response Condition & Support Enumeration

For general-sum bimatrix games $(\mathbf{A}, \mathbf{B}) \in \mathbb{R}^{M \times N} \times \mathbb{R}^{M \times N}$, zero-sum LP duality no longer applies. Instead, we rely on the fundamental **Best-Response (Indifference) Condition**:

**Theorem 22.5 (Support Characterization of NE).** Let $\mathrm{supp}(\mathbf{x}) = \{i : x_i > 0\}$ and $\mathrm{supp}(\mathbf{y}) = \{j : y_j > 0\}$. A strategy pair $(\mathbf{x}, \mathbf{y}) \in \Delta_M \times \Delta_N$ is a Nash equilibrium of $(\mathbf{A}, \mathbf{B})$ **if and only if** there exist scalars $u, v \in \mathbb{R}$ such that:
1. $x_i > 0 \implies (\mathbf{A}\mathbf{y})_i = u = \max_{1 \le k \le M} (\mathbf{A}\mathbf{y})_k$ (every played row achieves the maximum payoff $u$);
2. $y_j > 0 \implies (\mathbf{B}^\top\mathbf{x})_j = v = \max_{1 \le \ell \le N} (\mathbf{B}^\top\mathbf{x})_\ell$ (every played column achieves the maximum payoff $v$).

*Proof.* ($\Rightarrow$) Suppose $\mathbf{x} \in \mathrm{BR}_1(\mathbf{y})$, let $u = \max_k (\mathbf{A}\mathbf{y})_k$. Since $\mathbf{x} \in \Delta_M$, $\sum_i x_i (\mathbf{A}\mathbf{y})_i \le \sum_i x_i u = u$, with equality iff every $i$ with $x_i > 0$ has $(\mathbf{A}\mathbf{y})_i = u$. Because any pure action $k$ achieving $u$ is feasible, a best response must achieve equality. ($\Leftarrow$) Conversely, if (1) holds, then $\mathbf{x}^\top\mathbf{A}\mathbf{y} = u \ge \mathbf{x}'^\top\mathbf{A}\mathbf{y}$ for all $\mathbf{x}' \in \Delta_M$, so $\mathbf{x} \in \mathrm{BR}_1(\mathbf{y})$. Identical reasoning applies to $\mathbf{y}$. $\square$

**Algorithm 22.1 (Support Enumeration).** For nondegenerate games, every NE has equal support sizes $|I| = |J| = k \in \{1, \dots, \min(M, N)\}$:
1. For each $k = 1, \dots, \min(M, N)$, and every pair of $k$-subsets $I \subseteq \{1,\dots,M\}$, $J \subseteq \{1,\dots,N\}$:
2. Solve the two $(k + 1) \times (k + 1)$ linear systems (fixing $x_i = 0$ for $i \notin I$, $y_j = 0$ for $j \notin J$):
   $$\begin{pmatrix} \mathbf{B}_{I,J}^\top & -\mathbf{1}_k \\ \mathbf{1}_k^\top & 0 \end{pmatrix}\begin{pmatrix} \mathbf{x}_I \\ v \end{pmatrix} = \begin{pmatrix} \mathbf{0}_k \\ 1 \end{pmatrix}, \qquad \begin{pmatrix} \mathbf{A}_{I,J} & -\mathbf{1}_k \\ \mathbf{1}_k^\top & 0 \end{pmatrix}\begin{pmatrix} \mathbf{y}_J \\ u \end{pmatrix} = \begin{pmatrix} \mathbf{0}_k \\ 1 \end{pmatrix}.$$
3. Skip if either matrix is singular, or if any entry of $\mathbf{x}_I$ or $\mathbf{y}_J$ is negative.
4. Check full best-response inequalities: $u = \max_i (\mathbf{A}\mathbf{y})_i$ and $v = \max_j (\mathbf{B}^\top\mathbf{x})_j$. If satisfied, record $(\mathbf{x}, \mathbf{y})$.

*(Complexity caveat: Support enumeration checks $\sum_{k=1}^{\min(M,N)} \binom{M}{k}\binom{N}{k} = \binom{M+N}{M} - 1$ pairs — exponential in the game size! For degenerate games, unequal-size supports can also appear.)*

**Exact Trace on the `MAAI-lab4` $3 \times 2$ Bimatrix Game.** Consider
$$\mathbf{A} = \begin{pmatrix} 3 & 3 \\ 2 & 5 \\ 0 & 6 \end{pmatrix}, \qquad \mathbf{B} = \begin{pmatrix} 3 & 2 \\ 2 & 6 \\ 3 & 1 \end{pmatrix}.$$
*(Erratum `E-P0-26`: The corrected joint payoff table below fixes `MAAI-lab4` Cell 25 rows 2–3!)*

| Row \ Col | Col 1 | Col 2 |
|---|---|---|
| **Row 1** | $(3, 3)$ | $(3, 2)$ |
| **Row 2** | $(2, 2)$ | $(5, 6)$ |
| **Row 3** | $(0, 3)$ | $(6, 1)$ |

Checking all $\binom{5}{2} - 1 = 9$ equal-size support pairs yields exactly **3 Nash equilibria** (verified with exact rational `Fraction` arithmetic):
- **NE1 ($I = \{1\}, J = \{1\}$):** $\mathbf{x} = (1, 0, 0)^\top, \mathbf{y} = (1, 0)^\top$, $\mathbf{A}\mathbf{y} = (3, 2, 0)^\top$, $\mathbf{B}^\top\mathbf{x} = (3, 2)^\top$, payoffs **$(u, v) = (3, 3)$**.
- **NE2 ($I = \{1, 2\}, J = \{1, 2\}$):** Solving $3y_1 + 3y_2 = u,\; 2y_1 + 5y_2 = u,\; y_1 + y_2 = 1$ gives $\mathbf{y} = (\frac{2}{3}, \frac{1}{3})^\top, u = 3$ with $\mathbf{A}\mathbf{y} = (3, 3, 2)^\top$. Solving $3x_1 + 2x_2 = v,\; 2x_1 + 6x_2 = v,\; x_1 + x_2 = 1$ gives $\mathbf{x} = (\frac{4}{5}, \frac{1}{5}, 0)^\top$ and
  $$v = 3\left(\frac{4}{5}\right) + 2\left(\frac{1}{5}\right) = \mathbf{\frac{14}{5} = 2.8}, \qquad \mathbf{B}^\top\mathbf{x} = \left(\frac{14}{5}, \frac{14}{5}\right)^\top.$$
  *(Erratum `E-P0-26`: `MAAI-lab4` Cell 27 erroneously computes $v = 14/3$ instead of $14/5 = 2.8$!)*
- **NE3 ($I = \{2, 3\}, J = \{1, 2\}$):** $\mathbf{x} = (0, \frac{1}{3}, \frac{2}{3})^\top, \mathbf{y} = (\frac{1}{3}, \frac{2}{3})^\top$, $\mathbf{A}\mathbf{y} = (3, 4, 4)^\top$, $\mathbf{B}^\top\mathbf{x} = (\frac{8}{3}, \frac{8}{3})^\top$, payoffs **$(u, v) = (4, \frac{8}{3})$**.

### 3. Best-Response Polyhedra, Complete Labeling & Vertex Enumeration

To visualize and compute equilibria geometrically, define the **unnormalized best-response polyhedra** (epigraphs of the players' best-response values):
$$\bar{\mathcal{Q}} = \{(\mathbf{y}, u) \in \mathbb{R}^{N+1} : \mathbf{A}\mathbf{y} \le u\mathbf{1}_M,\; \mathbf{y} \ge \mathbf{0}_N,\; \mathbf{1}_N^\top\mathbf{y} = 1\},$$
$$\bar{\mathcal{P}} = \{(\mathbf{x}, v) \in \mathbb{R}^{M+1} : \mathbf{B}^\top\mathbf{x} \le v\mathbf{1}_N,\; \mathbf{x} \ge \mathbf{0}_M,\; \mathbf{1}_M^\top\mathbf{x} = 1\}.$$

**Positive Shift Invariance & Projective Normalization.** Adding any constant $c > 0$ to every entry of $\mathbf{A}$ and $\mathbf{B}$ leaves all best responses and Nash equilibria completely unchanged, while ensuring $A_{ij} > 0, B_{ij} > 0$ (or nonnegative with no zero row/column) so that $u > 0$ and $v > 0$ for every feasible $(\mathbf{y}, u) \in \bar{\mathcal{Q}}$ and $(\mathbf{x}, v) \in \bar{\mathcal{P}}$. Defining rescaled vectors $\hat{\mathbf{x}} = \mathbf{x}/v \ge \mathbf{0}_M$ and $\hat{\mathbf{y}} = \mathbf{y}/u \ge \mathbf{0}_N$ eliminates the epigraph variables $(u, v)$ and drops the sum-to-one constraint (since $\mathbf{1}^\top\hat{\mathbf{x}} = 1/v$ recovers $v$ automatically!), yielding the **bounded, simplified best-response polyhedra** (von Stengel, 2002):
$$\mathcal{P} = \{\hat{\mathbf{x}} \in \mathbb{R}^M : -\hat{\mathbf{x}} \le \mathbf{0}_M,\; \mathbf{B}^\top\hat{\mathbf{x}} \le \mathbf{1}_N\}, \qquad \mathcal{Q} = \{\hat{\mathbf{y}} \in \mathbb{R}^N : \mathbf{A}\hat{\mathbf{y}} \le \mathbf{1}_M,\; -\hat{\mathbf{y}} \le \mathbf{0}_N\}.$$
*(Halfspace form $\mathbf{H}\mathbf{z} + \mathbf{b} \le \mathbf{0}$: for $\mathcal{P}$, $\mathbf{H}_{\mathcal{P}} = \begin{pmatrix}-\mathbf{I}_M \\ \mathbf{B}^\top\end{pmatrix}$, $\mathbf{b}_{\mathcal{P}} = \begin{pmatrix}\mathbf{0}_M \\ -\mathbf{1}_N\end{pmatrix}$; for $\mathcal{Q}$, $\mathbf{H}_{\mathcal{Q}} = \begin{pmatrix}\mathbf{A} \\ -\mathbf{I}_N\end{pmatrix}$, $\mathbf{b}_{\mathcal{Q}} = \begin{pmatrix}-\mathbf{1}_M \\ \mathbf{0}_N\end{pmatrix}$. Note `MAAI-lab4` Cell 40 writes $Qx + b \le 0$ instead of $\mathbf{H}_{\mathcal{Q}}\hat{\mathbf{y}} + \mathbf{b}_{\mathcal{Q}} \le \mathbf{0}$.)*

**Labeling.** Assign the $M + N$ inequalities of both $\mathcal{P}$ and $\mathcal{Q}$ the unified label set $\mathcal{L}_{\mathrm{all}} = \{0, \dots, M-1\} \cup \{M, \dots, M+N-1\}$ (row labels $0,\dots,M-1$; column labels $M,\dots,M+N-1$). A point's **label set** $L(\hat{\mathbf{x}}) \subseteq \mathcal{L}_{\mathrm{all}}$ (resp. $L(\hat{\mathbf{y}})$) records all tight (binding) inequalities at that point:
- In $\mathcal{P}$: row label $i$ iff $\hat{x}_i = 0$ (unplayed); column label $M + j$ iff $(\mathbf{B}^\top\hat{\mathbf{x}})_j = 1$ (column $j$ is a best response).
- In $\mathcal{Q}$: row label $i$ iff $(\mathbf{A}\hat{\mathbf{y}})_i = 1$ (row $i$ is a best response); column label $M + j$ iff $\hat{y}_j = 0$ (unplayed).

**Theorem 22.6 (Complete Labeling Characterization of NE).** A non-origin pair $(\hat{\mathbf{x}}, \hat{\mathbf{y}}) \in (\mathcal{P}\setminus\{\mathbf{0}\}) \times (\mathcal{Q}\setminus\{\mathbf{0}\})$ corresponds to a Nash equilibrium $\bigl(\hat{\mathbf{x}}/(\mathbf{1}^\top\hat{\mathbf{x}}),\; \hat{\mathbf{y}}/(\mathbf{1}^\top\hat{\mathbf{y}})\bigr)$ **if and only if** it is **completely labeled**:
$$L(\hat{\mathbf{x}}) \cup L(\hat{\mathbf{y}}) = \mathcal{L}_{\mathrm{all}}.$$

*Proof.* Label $i \in \{0,\dots,M-1\}$ belongs to $L(\hat{\mathbf{x}}) \cup L(\hat{\mathbf{y}})$ iff *either* $\hat{x}_i = 0$ *or* $(\mathbf{A}\hat{\mathbf{y}})_i = 1 = \max_k (\mathbf{A}\hat{\mathbf{y}})_k$, which is precisely Theorem 22.5(1) after dividing by $u = 1/(\mathbf{1}^\top\hat{\mathbf{y}}) > 0$. Symmetrically, label $M + j$ ensures Theorem 22.5(2) after dividing by $v = 1/(\mathbf{1}^\top\hat{\mathbf{x}}) > 0$. The artificial origin $(\mathbf{0}_M, \mathbf{0}_N)$ is also completely labeled ($L(\mathbf{0}_M) = \{0,\dots,M-1\}$, $L(\mathbf{0}_N) = \{M,\dots,M+N-1\}$) but cannot be normalized into a probability distribution. $\square$

**Vertex Enumeration** enumerates all $\binom{M+N}{M}$ intersections of $M$ hyperplanes in $\mathcal{P}$ (retaining feasible ones) and all $\binom{M+N}{N}$ intersections of $N$ hyperplanes in $\mathcal{Q}$, discards both origins, checks $L(\hat{\mathbf{x}}) \cup L(\hat{\mathbf{y}}) = \mathcal{L}_{\mathrm{all}}$, and **normalizes** $\mathbf{x} = \hat{\mathbf{x}} / \sum_i \hat{x}_i$ and $\mathbf{y} = \hat{\mathbf{y}} / \sum_j \hat{y}_j$.

### 4. The Lemke–Howson Algorithm (Complementary Pivoting)

Rather than computing all vertices of $\mathcal{P}$ and $\mathcal{Q}$, the **Lemke–Howson (LH) algorithm** (1964) finds *one* Nash equilibrium by walking along a unique path of **almost-completely-labeled** vertex pairs on the 1-skeleton (edge graph) of $\mathcal{P} \times \mathcal{Q}$. Assume $(\mathbf{A}, \mathbf{B})$ is **nondegenerate**: every vertex of $\mathcal{P}$ has exactly $M$ labels, every vertex of $\mathcal{Q}$ has exactly $N$ labels, and dropping any single label at a vertex moves uniquely along an edge to an adjacent vertex that picks up exactly one new label.

**Algorithm 22.2 (Lemke–Howson Complementary Pivoting).**
1. Choose any starting **missing label** $k_0 \in \mathcal{L}_{\mathrm{all}} = \{0, \dots, M + N - 1\}$.
2. Initialize at the artificial completely-labeled pair $(\hat{\mathbf{x}}, \hat{\mathbf{y}}) = (\mathbf{0}_M, \mathbf{0}_N)$ with $L(\hat{\mathbf{x}}) = \{0,\dots,M-1\}$ and $L(\hat{\mathbf{y}}) = \{M,\dots,M+N-1\}$.
3. Set $\ell \leftarrow k_0$. Drop $\ell$ from whichever polyhedron currently owns it ($\mathcal{P}$ if $k_0 < M$; $\mathcal{Q}$ if $k_0 \ge M$), moving along the unique edge to pick up a new label $\ell'$.
4. **Loop:**
   - If $\ell' = k_0$: **STOP!** The pair $(\hat{\mathbf{x}}, \hat{\mathbf{y}})$ is completely labeled and non-origin; return normalized $\mathbf{x} = \hat{\mathbf{x}} / (\mathbf{1}^\top\hat{\mathbf{x}})$, $\mathbf{y} = \hat{\mathbf{y}} / (\mathbf{1}^\top\hat{\mathbf{y}})$.
   - Otherwise, $\ell'$ is the unique **duplicate label** appearing in both $L(\hat{\mathbf{x}})$ and $L(\hat{\mathbf{y}})$. Drop $\ell'$ from the *other* polyhedron (the one that already held $\ell'$), pivoting to an adjacent vertex and picking up a new label $\ell''$. Set $\ell' \leftarrow \ell''$ and repeat.

**Theorem 22.7 (Finite Termination & Odd-NE Parity Theorem).** For any nondegenerate bimatrix game $(\mathbf{A}, \mathbf{B})$ and any $k_0 \in \mathcal{L}_{\mathrm{all}}$, the Lemke–Howson algorithm terminates in finitely many steps at a Nash equilibrium. Moreover, every nondegenerate bimatrix game has an **odd** number of Nash equilibria.

*Proof.* Fix $k_0 \in \mathcal{L}_{\mathrm{all}}$, and construct the undirected graph $G_{k_0}$ whose vertices are all **$(k_0)$-almost-completely-labeled** pairs $(\hat{\mathbf{x}}, \hat{\mathbf{y}}) \in \mathcal{P} \times \mathcal{Q}$ satisfying $L(\hat{\mathbf{x}}) \cup L(\hat{\mathbf{y}}) \supseteq \mathcal{L}_{\mathrm{all}} \setminus \{k_0\}$. By nondegeneracy, $|L(\hat{\mathbf{x}})| + |L(\hat{\mathbf{y}})| = M + N$, so each node in $G_{k_0}$ falls into exactly one of two types:
- *Completely labeled* ($L(\hat{\mathbf{x}}) \cup L(\hat{\mathbf{y}}) = \mathcal{L}_{\mathrm{all}}$): includes the artificial origin $(\mathbf{0}, \mathbf{0})$ and all Nash equilibria. Exactly **one** label ($k_0$) can be dropped, so its degree in $G_{k_0}$ is **1**.
- *Missing $k_0$ with one duplicate label $d$*: $d$ can be dropped from either $\mathcal{P}$ or $\mathcal{Q}$, so its degree in $G_{k_0}$ is **2**.

Since $\mathcal{P} \times \mathcal{Q}$ has finitely many vertices, $G_{k_0}$ is a finite graph whose connected components are either closed cycles (degree-2 nodes) or disjoint paths connecting pairs of degree-1 endpoints. Starting at the degree-1 node $(\mathbf{0}, \mathbf{0})$, LH walks a simple path without revisiting any node and must terminate at a *different* degree-1 node — necessarily a Nash equilibrium! Furthermore, by the **handshaking lemma**, every finite graph has an **even** number of odd-degree vertices. Since the odd-degree vertices are exactly $\{(\mathbf{0}, \mathbf{0})\} \cup \{\text{NEs}\}$, the number of Nash equilibria must be **odd**. $\square$

**Slack-Tableau & Division-Free Integer Pivoting.** Converting $\mathcal{P}$ and $\mathcal{Q}$ to standard equality form with slack variables yields the two initial tableaus:
$$\mathbf{T}_{\mathcal{P}} = \begin{bmatrix} \mathbf{B}^\top & \mathbf{I}_N \end{bmatrix} \in \mathbb{R}^{N \times (M+N)}, \quad \mathbf{b}_{\mathcal{P}} = \mathbf{1}_N, \qquad \mathbf{T}_{\mathcal{Q}} = \begin{bmatrix} \mathbf{I}_M & \mathbf{A} \end{bmatrix} \in \mathbb{R}^{M \times (M+N)}, \quad \mathbf{b}_{\mathcal{Q}} = \mathbf{1}_M.$$
At the origin, the **nonbasic** (zero, hence *active/labeled*) variables are $\mathcal{B}_{\mathcal{P}}^c = \{0, \dots, M-1\}$ and $\mathcal{B}_{\mathcal{Q}}^c = \{M, \dots, M+N-1\}$, so the initial bases are $\mathcal{B}_{\mathcal{P}} = \{M, \dots, M+N-1\}$ and $\mathcal{B}_{\mathcal{Q}} = \{0, \dots, M-1\}$.
- **Dropping label $\ell$** from a polyhedron means **entering variable $\ell$ into its basis** via the minimum-ratio test (§22.0); the variable $\ell'$ that **leaves the basis** becomes zero (hence is the newly **picked-up label**)!
- **Division-free integer pivoting** (for integer payoff matrices $\mathbf{A}, \mathbf{B}$): if row $p$ is the pivot row for entering column $e$ with pivot entry $a_{pe} > 0$, update every other row $i \ne p$ via
  $$\mathbf{T}_{i,:} \leftarrow a_{pe}\,\mathbf{T}_{i,:} - a_{ie}\,\mathbf{T}_{p,:}, \qquad b_i \leftarrow a_{pe}\,b_i - a_{ie}\,b_p.$$
  This preserves exact integer arithmetic (eliminating floating-point drift and `linalg.solve`), though without dividing out $\gcd$ factors (Bareiss's algorithm), integer magnitudes can grow exponentially on large games.

### Worked Example 22.3 — Complete Vertex & Lemke–Howson Trace (`MAAI-lab4` $3\times 2$ Game)

For $\mathbf{A} = \begin{pmatrix}3&3\\2&5\\0&6\end{pmatrix}$ and $\mathbf{B} = \begin{pmatrix}3&2\\2&6\\3&1\end{pmatrix}$ ($M=3, N=2$, 0-indexed labels $\{0,1,2\}$ for rows and $\{3,4\}$ for columns):

**Vertices of $\mathcal{P}$ (6 vertices, including origin):**
$(0,0,0)$ `{0,1,2}`; $(0,0,\tfrac{1}{3})$ `{0,1,3}`; $(0,\tfrac{1}{6},0)$ `{0,2,4}`; $(0,\tfrac{1}{8},\tfrac{1}{4})$ `{0,3,4}`; $(\tfrac{1}{3},0,0)$ `{1,2,3}`; $(\tfrac{2}{7},\tfrac{1}{14},0)$ `{2,3,4}`.

**Vertices of $\mathcal{Q}$ (5 vertices, including origin):**
$(0,0)$ `{3,4}`; $(\tfrac{1}{3},0)$ `{0,4}`; $(\tfrac{2}{9},\tfrac{1}{9})$ `{0,1}`; $(\tfrac{1}{12},\tfrac{1}{6})$ `{1,2}`; $(0,\tfrac{1}{6})$ `{2,3}`.

**Completely labeled non-origin pairs (rescaled to probabilities):**
1. $\hat{\mathbf{x}} = (\tfrac{1}{3},0,0)$ `{1,2,3}` + $\hat{\mathbf{y}} = (\tfrac{1}{3},0)$ `{0,4}` $\implies$ **NE1:** $\mathbf{x} = (1,0,0)^\top, \mathbf{y} = (1,0)^\top$.
2. $\hat{\mathbf{x}} = (\tfrac{2}{7},\tfrac{1}{14},0)$ `{2,3,4}` + $\hat{\mathbf{y}} = (\tfrac{2}{9},\tfrac{1}{9})$ `{0,1}` $\implies$ $\sum\hat{x} = \tfrac{5}{14}, \sum\hat{y} = \tfrac{1}{3}$ $\implies$ **NE2:** $\mathbf{x} = (\tfrac{4}{5},\tfrac{1}{5},0)^\top, \mathbf{y} = (\tfrac{2}{3},\tfrac{1}{3})^\top$.
3. $\hat{\mathbf{x}} = (0,\tfrac{1}{8},\tfrac{1}{4})$ `{0,3,4}` + $\hat{\mathbf{y}} = (\tfrac{1}{12},\tfrac{1}{6})$ `{1,2}` $\implies$ $\sum\hat{x} = \tfrac{3}{8}, \sum\hat{y} = \tfrac{1}{4}$ $\implies$ **NE3:** $\mathbf{x} = (0,\tfrac{1}{3},\tfrac{2}{3})^\top, \mathbf{y} = (\tfrac{1}{3},\tfrac{2}{3})^\top$.

*(Note: `MAAI-lab4` Cells 55 & 62 stop at printing the unnormalized vertices `[0, 0.125, 0.25]` and `[0.08333333, 0.16666667]` instead of dividing by `0.375` and `0.25`!)*

**Lemke–Howson Pivot Trace across ALL 5 Missing Labels ($k_0 \in \{0,1,2,3,4\}$):**

| $k_0$ | Steps | Pivot Sequence `(Poly, enter→leave, new_basis)` | Terminal NE |
|---|---|---|---|
| `0` | 2 | `(P, 0→3, [0,4])`, `(Q, 3→0, [3,1,2])` | **NE1** $((1,0,0), (1,0))$ |
| `1` | 4 | `(P, 1→4, [3,1])`, `(Q, 4→2, [0,1,4])`, `(P, 2→3, [2,1])`, `(Q, 3→1, [0,3,4])` | **NE3** $((0,\tfrac{1}{3},\tfrac{2}{3}), (\tfrac{1}{3},\tfrac{2}{3}))$ |
| `2` | 3 | `(P, 2→3, [2,4])`, `(Q, 3→0, [3,1,2])`, `(P, 0→2, [0,4])` | **NE1** $((1,0,0), (1,0))$ |
| `3` | 2 | `(Q, 3→0, [3,1,2])`, `(P, 0→3, [0,4])` | **NE1** $((1,0,0), (1,0))$ |
| `4` | 4 | `(Q, 4→2, [0,1,4])`, `(P, 2→3, [2,4])`, `(Q, 3→1, [0,3,4])`, `(P, 1→4, [2,1])` | **NE3** $((0,\tfrac{1}{3},\tfrac{2}{3}), (\tfrac{1}{3},\tfrac{2}{3}))$ |

Notice an illuminating property of Lemke–Howson: **NE2** $((4/5,1/5,0),(2/3,1/3))$ is *unreachable* from the artificial origin under any single missing label $k_0$ — this is why LH finds *one* equilibrium quickly rather than all equilibria (e.g., in $G_1$, the origin connects to NE3 while NE1 and NE2 connect to each other).

**Integer-Pivoting Trace for $k_0 = 1$ (exact integers verified in pure Python):**
1. Enter `1` into $\mathbf{T}_{\mathcal{P}} = \begin{bmatrix}3&2&3&1&0\\2&6&1&0&1\end{bmatrix}, \mathbf{b}_{\mathcal{P}} = [1, 1]^\top$: ratios $\tfrac{1}{2}$ vs. $\tfrac{1}{6}$ $\implies$ pivot row 1 (`leaving=4`). New row 0: $6[3,2,3,1,0] - 2[2,6,1,0,1] = [14,0,16,6,-2]$, $b_0 = 4$. Basis `[3, 1]`.
2. Enter `4` into $\mathbf{T}_{\mathcal{Q}} = \begin{bmatrix}1&0&0&3&3\\0&1&0&2&5\\0&0&1&0&6\end{bmatrix}, \mathbf{b}_{\mathcal{Q}} = [1,1,1]^\top$: ratios $\tfrac{1}{3}, \tfrac{1}{5}, \tfrac{1}{6}$ $\implies$ pivot row 2 (`leaving=2`). New rows 0, 1: `[6,0,-3,18,0]` ($b_0=3$), `[0,6,-5,12,0]` ($b_1=1$). Basis `[0, 1, 4]`.
3. Enter `2` into $\mathcal{P}$: ratios $\tfrac{4}{16}=\tfrac{1}{4}$ vs. $\tfrac{1}{1}=1$ $\implies$ pivot row 0 (`leaving=3`). New row 1: $16[2,6,1,0,1] - 1[14,0,16,6,-2] = [18,96,0,-6,18]$, $b_1 = 12$. Basis `[2, 1]`.
4. Enter `3` into $\mathcal{Q}$: ratios $\tfrac{3}{18}=\tfrac{1}{6}$ vs. $\tfrac{1}{12}$ $\implies$ pivot row 1 (`leaving=1 == k0`, STOP!). Final bases `[2, 1]` and `[0, 3, 4]`, giving $\hat{\mathbf{x}} = (0, \tfrac{12}{96}, \tfrac{4}{16}) = (0, \tfrac{1}{8}, \tfrac{1}{4})$ and $\hat{\mathbf{y}} = (\tfrac{1}{12}, \tfrac{1}{6})$ $\implies$ **NE3**!

---
## `22.4` Causal Inference Foundations: Regression vs. Causation, Simpson's & Berkson's Paradoxes, Confounders vs. Mediators & ATE

### 1. Three Uses of Regression & Pearl's `do`-Operator

Building on `mlphysical/slides/07-01-causal-inference.pdf` (Javier González, 2020), a regression model $Y = f(X_1, \dots, X_p) + \varepsilon$ (linear, Bayesian linear, or Gaussian Process $f \sim \mathcal{GP}(0, k)$) can answer three fundamentally different questions:
1. **Prediction:** estimate $P(Y \mid X = x)$ for a new passively observed input $x$.
2. **Latent properties:** infer properties of the underlying function $f$ (e.g., $P(\arg\min_x f(x))$ in Bayesian Optimization, Ch. 23).
3. **Causal effect:** determine whether *actively intervening* on treatment $T$ changes the distribution of outcome $Y$.

**Definition 22.2 (Structural Causal Model, `do`-Operator & Causal Effect).** A **Structural Causal Model (SCM)** encodes physical data-generating mechanisms as deterministic assignments $V_k := f_k(\mathrm{Pa}_k, U_k)$ organized in a **directed acyclic graph (DAG)** $\mathcal{G}$, where $\mathrm{Pa}_k$ are the causal parents of $V_k$ and $U_k$ are independent exogenous noise terms. Pearl's **intervention operator** $\mathrm{do}(T = t)$ models an idealized experiment that replaces the structural equation for $T$ with the constant $T := t$ — graphically **deleting all incoming arrows into $T$** (*graph mutilation*) while holding all other mechanisms unchanged. We say $T$ causally affects $Y$ iff $P(Y \mid \mathrm{do}(T = t))$ varies with $t$. In general:
$$P(Y \mid \mathrm{do}(T = t)) \ne P(Y \mid T = t).$$
*Example (Drug 1 vs. Drug 2, `07-01` Slides 7–11):* In observational data for Drug 2, higher doses correlate with *longer* hospital recovery times. Stratifying by `Age` reverses the slope within every age bracket (`20–40`, `40–60`, `60–80`, `80+`): `Age` is a **confounder** ($\text{Dose} \leftarrow \text{Age} \to \text{Recovery}$) because older patients both suffer more severe disease and are prescribed higher doses. Conditioning passively on `Dose = 3` (`P(Recovery | Dose = 3)`) disproportionately selects young patients, whereas intervening `do(Dose = 3)` applies dose 3 across the *entire* population age distribution.

### 2. Three Fundamental DAG Motifs: Chain, Fork (Confounder) & Collider

Every causal path between $T$ and $Y$ decomposes into three local triples (recall d-separation from Ch. 10 `M10`):

| Motif | DAG Structure | Unconditional $T, Y$ | After Conditioning on $W$ | Causal Guidance for Total Effect $T \to Y$ |
|---|---|---|---|---|
| **Chain (Mediator)** | $T \to M_{\mathrm{med}} \to Y$ | Dependent | **Independent** (blocks indirect path) | Do **NOT** adjust for $M_{\mathrm{med}}$ when estimating total effect |
| **Fork (Confounder)** | $T \leftarrow Z \to Y$ | Dependent (spurious back-door) | **Independent** (blocks back-door path) | **MUST** adjust for $Z$ |
| **Collider** | $T \to C \leftarrow Y$ | **Independent** | **Dependent** (opens path / "explaining away") | Do **NOT** adjust for $C$ (or any descendant of $C$) |

### 3. Simpson's Paradox & the Back-Door Adjustment Formula

**Simpson's Paradox** occurs when an association observed within every stratum of a third variable disappears or reverses once the strata are pooled.

**Theorem 22.8 (Back-Door Adjustment Formula).** If a set of observed variables $\mathbf{Z}$ is an **admissible adjustment set** satisfying Pearl's **Back-Door Criterion** relative to $(T, Y)$ — namely, (i) no node in $\mathbf{Z}$ is a descendant of $T$, and (ii) $\mathbf{Z}$ blocks every back-door path between $T$ and $Y$ (every path containing an arrow *into* $T$) — then the interventional distribution is identified from observational data via
$$P(Y \mid \mathrm{do}(T = t)) = \sum_{\mathbf{z}} P(Y \mid T = t, \mathbf{Z} = \mathbf{z})\, P(\mathbf{Z} = \mathbf{z})$$
for discrete $\mathbf{Z}$, and $P(Y \mid \mathrm{do}(T = t)) = \int P(Y \mid T = t, \mathbf{Z} = \mathbf{z})\, p(\mathbf{Z} = \mathbf{z})\,d\mathbf{z}$ for continuous $\mathbf{Z}$.

*Proof.* Under the back-door criterion, conditioning on $\mathbf{Z}$ leaves the causal mechanism $P(Y \mid T, \mathbf{Z})$ invariant to the intervention $\mathrm{do}(T = t)$ (i.e., $P(Y \mid \mathrm{do}(T = t), \mathbf{Z} = \mathbf{z}) = P(Y \mid T = t, \mathbf{Z} = \mathbf{z})$), and because $\mathbf{Z}$ contains no descendants of $T$, its marginal distribution is unaffected ($P(\mathbf{Z} = \mathbf{z} \mid \mathrm{do}(T = t)) = P(\mathbf{Z} = \mathbf{z})$). Marginalizing $\mathbf{Z}$ by the Law of Total Probability completes the proof:
$$P(Y \mid \mathrm{do}(T = t)) = \sum_{\mathbf{z}} P(Y \mid \mathrm{do}(T = t), \mathbf{Z} = \mathbf{z})\, P(\mathbf{Z} = \mathbf{z} \mid \mathrm{do}(T = t)) = \sum_{\mathbf{z}} P(Y \mid T = t, \mathbf{Z} = \mathbf{z})\, P(\mathbf{Z} = \mathbf{z}). \quad \square$$

**Classic Kidney Stones Dataset (`07-01` Slides 14–16; Charig et al., 1986).**

| Stone Size $Z$ | Population Share $P(Z)$ | Treatment A (open surgery) | Treatment B (percutaneous) | Winner |
|---|---|---|---|---|
| **Small stones** | $357/700 = \mathbf{0.51}$ | $81/87 = \mathbf{93.10\%}$ | $234/270 = 86.67\%$ | **A** |
| **Large stones** | $343/700 = \mathbf{0.49}$ | $192/263 = \mathbf{73.00\%}$ | $55/80 = 68.75\%$ | **A** |
| *Pooled (naive)* | $700/700 = 1.00$ | $273/350 = 78.00\%$ | $289/350 = \mathbf{82.57\%}$ | *B (confounded!)* |

Treatment A outperforms B for *both* small and large stones, yet appears worse when pooled because doctors assign the more invasive Treatment A predominantly to severe large stones ($263/350 = 75.1\%$) and Treatment B to mild small stones ($270/350 = 77.1\%$). Applying the Back-Door Adjustment Formula with $Z = \text{Stone Size}$ gives:
$$P(\text{Rec} \mid \mathrm{do}(T = A)) = 0.51\left(\frac{81}{87}\right) + 0.49\left(\frac{192}{263}\right) = 0.474828 + 0.357719 = \mathbf{0.832546},$$
$$P(\text{Rec} \mid \mathrm{do}(T = B)) = 0.51\left(\frac{234}{270}\right) + 0.49\left(\frac{55}{80}\right) = 0.442000 + 0.336875 = \mathbf{0.778875}.$$
*(Precision note: `07-01` Slide 16 reports `0.8325` and `0.7788`, truncating `0.778875` rather than rounding to `0.7789`.)* Thus the true causal Average Treatment Effect is $\mathrm{ATE}(A, B) = 0.832546 - 0.778875 = \mathbf{+0.053671}$ (+5.37 percentage points in favor of Treatment A).

### 4. Berkson's Paradox (Collider / Selection Bias)

**Berkson's Paradox** occurs when two causally *independent* variables ($T \perp\!\!\!\perp Y$, so $P(Y \mid \mathrm{do}(T = t)) = P(Y)$) become statistically *dependent* when conditioning on a common effect (**collider** $C$: $T \to C \leftarrow Y$). Intuitively, knowing that a patient is hospitalized ($C = 1$) *explains away* the admission: if the patient does *not* have respiratory disease, they are more likely to have bone disease (and vice versa, or depending on the exact admission interaction mechanism, rates distort strongly relative to the general population).

**Respiratory Disease, Bone Disease & Hospitalization (`07-01` Slides 19–20).**

| Respiratory Disease $T$ | General Population: Bone Yes / No (% Yes) | Hospitalized (last 6 mo, $C=1$): Bone Yes / No (% Yes) |
|---|---|---|
| **Yes** | $17 / 207$ (**$7.59\%$**, rounded $7.6\%$) | $5 / 15$ (**$25.00\%$**) |
| **No** | $184 / 2376$ (**$7.19\%$**, rounded $7.2\%$) | $18 / 219$ (**$7.59\%$**, rounded $7.6\%$) |
| *Odds Ratio (OR)* | $\frac{17 \times 2376}{207 \times 184} = \mathbf{1.0605}$ ($\approx 1$, independent) | $\frac{5 \times 219}{15 \times 18} = \mathbf{4.0556}$ (spurious association!) |

*(Source erratum caught in `07-01`: Slide 19 misprints the general-population percentages as `8.4%` and `7.7%` despite listing the exact same counts $17/224$ and $184/2560$ that Slide 20 correctly computes as `7.6%` and `7.2%`!)* Adjusting for the collider `Hospitalization` is strictly wrong:
$$P(\text{Bone} \mid \mathrm{do}(\text{Resp} = 1)) = P(\text{Bone}) \ne \sum_{c \in \{0,1\}} P(\text{Bone} \mid \text{Resp} = 1, C = c)\, P(C = c).$$

### 5. Estimating the Average Treatment Effect (ATE) & the Four Statistical Fairy Tales

The **Average Treatment Effect** comparing interventions $t_1$ and $t_2$ is
$$\mathrm{ATE}(t_1, t_2) \triangleq \mathbb{E}[Y \mid \mathrm{do}(T = t_1)] - \mathbb{E}[Y \mid \mathrm{do}(T = t_2)].$$
With observational data $\{(t_i, \mathbf{z}_i, y_i)\}_{i=1}^N$ *(fixing `07-01` Slide 25's typo `{t_i, z_i, t_i}`)*, **parametric/nonparametric G-formula estimation** proceeds in three decoupled steps:
1. **Identification:** Construct a causal DAG from domain knowledge and verify an admissible adjustment set $\mathbf{Z}$ (plus positivity: $p(T = t \mid \mathbf{Z} = \mathbf{z}) > 0$ on the support of $\mathbf{Z}$).
2. **Estimation (outcome modeling):** Fit a regression model $m(t, \mathbf{z}) \approx \mathbb{E}[Y \mid T = t, \mathbf{Z} = \mathbf{z}]$ — e.g., linear regression $m(t, \mathbf{z}) = w_0 + \tau t + \mathbf{w}^\top \mathbf{z}$, or a Gaussian Process posterior mean $m(t, \mathbf{z})$.
3. **Marginalization (empirical G-formula):** Average the counterfactual predictions over the empirical confounder distribution:
   $$\widehat{\mathrm{ATE}}(t_1, t_2) = \frac{1}{N}\sum_{i=1}^N m(t_1, \mathbf{z}_i) - \frac{1}{N}\sum_{i=1}^N m(t_2, \mathbf{z}_i).$$

*Linear-model special case (`07-01` Slide 26 fix):* When $m(t, \mathbf{z}) = w_0 + \tau t + \mathbf{w}^\top \mathbf{z}$ is correctly specified,
$$\mathbb{E}[Y \mid \mathrm{do}(T = t_1)] = w_0 + \tau t_1 + \mathbf{w}^\top \mathbb{E}[\mathbf{Z}], \qquad \frac{\partial\,\mathbb{E}[Y \mid \mathrm{do}(T = t)]}{\partial t} = \tau, \qquad \mathrm{ATE}(t_1, t_2) = \tau(t_1 - t_2).$$
*(Erratum note: `07-01` Slide 26 drops $w_0 + \mathbf{w}^\top\mathbb{E}[\mathbf{Z}]$ when writing $\mathbb{E}[Y \mid \mathrm{do}(T = t_1)] = \tau t_1$, which only holds if $Y$ and $\mathbf{Z}$ are centered with zero intercept.)*

**The Four Statistical Fairy Tales (`07-01` Slides 28–31):**
1. *"To estimate a causal effect, all I need is more data."* **False:** Identification and estimation are orthogonal; with $N \to \infty$ observational samples, an unadjusted confounded regression converges precisely to the *wrong* number (consistent estimation of a biased estimand).
2. *"It is safe to throw every observed variable into the model."* **False:** Conditioning on **colliders** creates spurious paths (Berkson's paradox), and conditioning on **mediators** blocks part of the causal effect you seek to measure.
3. *"I can do hypothesis-free causal inference."* **False:** Causal conclusions strictly require untestable structural assumptions (e.g., no unmeasured confounding, DAG edge directions) made explicit in a causal graph.
4. *"All the validation I need can be done inside my dataset."* **False:** Internal cross-validation measures *predictive* accuracy, not causal validity; detecting unobserved confounders ("unknown unknowns") requires external validation via randomized controlled trials (RCTs) or natural experiments.

### 6. Applied Epidemiology Bridge: Confounder vs. Mediator & Cox PH (`rap_wearables`)

In `rap_wearables/4_Disease_Association_Analysis.Rmd` (UK Biobank Research Analysis Platform; standardized on **JupyterLab with R kernel** per `E-P2-05`, Oxford Academic Use Licence `E-P2-04`), incident cardiovascular disease (`ind_inc_cvd`) is modeled against accelerometer-derived `overall_activity_quarters` ($T$) using a **Cox Proportional Hazards (PH) model**:
$$h(t \mid \mathbf{x}) = h_0(t)\exp(\boldsymbol{\beta}^\top \mathbf{x}), \qquad \mathrm{HR}_j = \exp(\beta_j),$$
adjusting for baseline confounders (`age_entry_years`, `sex`, `ethnicity`, `tdi_quarters`, `age_education`, `smoking`, `alcohol`). Scaled **Schoenfeld residuals** (`cox.zph`) revealed evidence that `sex` violated the proportional-hazards assumption (non-horizontal residual trend), resolved by **stratifying on sex** (`strata(sex)`), allowing a separate baseline hazard $h_{0,\text{sex}}(t)$ per stratum while sharing common $\boldsymbol{\beta}$.

*Causal role of BMI (Confounder vs. Mediator Sensitivity Analysis):* Why was **BMI** *excluded* from the primary Cox model and tested separately in a sensitivity analysis?
- **Confounder view ($\text{Activity} \leftarrow \text{BMI} \to \text{CVD}$):** Higher adiposity discourages physical activity *and* independently increases CVD risk; omitting BMI induces residual confounding (biasing HR downward, making activity look more protective).
- **Mediator view ($\text{Activity} \to \text{BMI} \to \text{CVD}$):** Physical activity lowers adiposity, which in turn reduces CVD risk; adjusting for BMI blocks the indirect protective pathway (over-adjustment bias, attenuating HR toward $1.0$).

In the notebook's reported sensitivity output, adding BMI attenuated the Quarter 4 vs. Quarter 1 activity hazard ratio from **$\mathrm{HR} = 0.64$ to $\mathrm{HR} = 0.72$** — a textbook illustration that **observational data alone cannot distinguish confounding from mediation**, and therefore both models are reported transparently alongside domain assumptions. *(Note: in `4_Disease_Association_Analysis.Rmd`, `HR` is a hazard ratio — do **not** confuse it with Odds Ratio `OR` or Risk Ratio `RR`; see `Q10` and `02_NOTATION_AND_ANNOTATIONS.md` §1.8.)*

### Worked Example 22.4 — Exact Bias Formulas in Linear SCMs (Confounder, Mediator, Collider)

Verify all three DAG motifs analytically with unit-variance variables and compare to a pure-Python Monte Carlo check ($N = 20{,}000$, `seed=123`):

1. **Confounder ($Z \to T, Z \to Y, T \to Y$):** $Z \sim \mathcal{N}(0, 1)$, $T = 0.8 Z + \varepsilon_T$ ($\mathrm{Var}[\varepsilon_T] = 0.36 \implies \mathrm{Var}[T] = 1$), $Y = 1.5 T + 2.0 Z + \varepsilon_Y$. True causal effect $\tau = \mathbf{1.5}$.
   - *Unadjusted OLS slope:* $\beta_{\mathrm{naive}} = 1.5 + 2.0\frac{\mathrm{Cov}(T, Z)}{\mathrm{Var}(T)} = 1.5 + 2.0(0.8) = \mathbf{3.1000}$ (huge upward bias $+1.6$!).
   - *MC ($N = 20{,}000$):* naive $= 3.1132$, adjusted for $Z$ $= \mathbf{1.5053}$.
2. **Mediator ($T \to M_{\mathrm{med}} \to Y, T \to Y$):** $T \sim \mathcal{N}(0, 1)$, $M_{\mathrm{med}} = 0.7 T + \varepsilon_M$ ($\mathrm{Var}[\varepsilon_M] = 0.51$), $Y = 1.0 T + 2.0 M_{\mathrm{med}} + \varepsilon_Y$.
   - *True total causal effect:* $1.0 + 2.0(0.7) = \mathbf{2.4000}$ (unadjusted regression recovers it!).
   - *Conditioning on $M_{\mathrm{med}}$:* isolates only the **direct effect** $\mathbf{1.0000}$ (blocking the indirect effect $+1.4$).
   - *MC ($N = 20{,}000$):* unadjusted $= 2.4133$, adjusted for $M_{\mathrm{med}}$ $= \mathbf{1.0089}$.
3. **Collider ($T \to C \leftarrow Y$, $T \perp\!\!\!\perp Y$):** $T, Y, \varepsilon_C \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, $C = T + Y + \varepsilon_C$. True causal effect $\tau = \mathbf{0.0}$.
   - *Conditional regression of $Y$ on $(T, C)$:* Since $\mathrm{Var}[C] = 3$, $\mathrm{Cov}(T, C) = \mathrm{Cov}(Y, C) = 1$, Gaussian conditioning gives $\mathrm{Cov}(T, Y \mid C) = 0 - \frac{1}{3} = -\frac{1}{3}$ and $\mathrm{Var}(T \mid C) = 1 - \frac{1}{3} = \frac{2}{3}$, so the partial slope on $T$ is $\beta_{T \mid C} = \frac{-1/3}{2/3} = \mathbf{-0.5000}$!
   - *MC ($N = 20{,}000$):* unadjusted $= 0.0121$, adjusted for $C$ $= \mathbf{-0.5005}$.

---

## Companion Lab `L28` — Equilibrium Computation & Lemke–Howson Lab

> **Source Mapping:** `ucl-machine-learning-msc/comp0124-multi-agent-artificial-intelligence/computer-practicals/MAAI-lab{1..4}*.ipynb` (upstream `MAAI-lab2` Cell 24 partial Lab 3 spoil stripped from milestone prompts).  
> **Stack:** Python 3 (`numpy`, `scipy.optimize.linprog`, `nashpy`, `pandas`, `seaborn`, `matplotlib`).  
> **Fixes Applied:** Resolves **`E-P0-26`** (5× `np.float`, DFS `basis_indices` mutation, payoff table rows 2–3, `14/5 = 2.8`, unnormalized LH outputs, `lab1` saddle `meshgrid` indexing & indifference labels, `lab3` `k=0..10` range) and **`E-P1-04`** (NumPy 2.x removals), plus negative-value zero-sum `w_max` unbounded `bounds=(None, None)` and Bakery LP `b_ub` check.  
> **Runtime Tag:** `[RUNTIME UNVERIFIED — offline VM]` for third-party libraries (`numpy`, `scipy`, `nashpy`, `pandas`, `seaborn`, `matplotlib`). Pure-Python core algorithms are independently verified in `/tmp/m22_verify/verify_m22.py`.

### Milestone 1 — Normal-Form Games, Cournot/Stackelberg & Best-Response Dynamics (`MAAI-lab1`, `lab2`)
1. **Expected payoff & $2\times 2$ NE:** Implement `expected_payoff(a, b, R)` using matrix form `[a, 1-a] @ R @ [b, 1-b]` (vectorized over grid arrays `X, Y` from `np.meshgrid(grid, grid, indexing='ij')`). Verify *Watching Movies*, *Matching Pennies* (saddle point via `all_saddles`), *Hawk–Dove*, *Pure Coordination*, and *Asymmetric $2\times 2$* against `nashpy.Game(A, B).support_enumeration()`.
2. **Expected shapes & checks:** `X.shape == Y.shape == Z.shape == (100, 100)`; `all_saddles(Z_a)` returns `{(50, 50)}` corresponding to `(0.5, 0.5)` with `Z_a[50, 50] == 0.0`.
3. **Cournot & BR dynamics:** Implement `cournot_br_dynamics(p0=12.0, b=1.0, c1=1.0, c2=2.0)` comparing alternating, simultaneous, and average-history ($t_{\mathrm{back}} \in \{3, 5\}$) updates from `(0.0, 0.0)`. Also run alternating BR on the $3\times 3$ non-potential game and detect the exact period-6 cycle.
4. **Hints:** For `Z_a`, `indexing='ij'` ensures row index `i` maps to `p_1` and column index `j` maps to `p_2`, preventing the `sp[0]`/`sp[1]` swap bug in `MAAI-lab1` Cell 24.

### Milestone 2 — Repeated IPD Markov Chain & Strategy Thresholds (`MAAI-lab2` Part III, `lab3`)
1. **Build `IteratedGame` environment & strategies from scratch** (implement `step`, `reset`, `GrimTrigger`, `LimitedPunish(k)`, `TitForTat`, `FirstKD(k)`, `AllC`, `AllD`, `Alternate` — no peek at solutions!).
2. **Exact Markov return vs. MC rollouts:** Implement `memory1_analytical(theta1, theta2, r1, r2, delta_disc)` solving $(\mathbf{I} - \delta_{\mathrm{disc}}\mathbf{P})\mathbf{v}_i = \mathbf{r}_i$ via `np.linalg.solve` (preferred over `np.linalg.inv`). Compare against 300 seeded rollouts (`max_step=100`, `delta_disc=0.9`).
3. **Threshold sweep (`k = 0..10`):** Fix the `MAAI-lab3` Cell 11 loop from `range(1, 10)` to **`range(0, 11)`**, returning `np.nan` when no $\delta_{\mathrm{disc}} \in (0, 0.99]$ makes `AllC` beat `FirstKD(k+1)` (expected for `k = 0, 1`!). Verify `delta*(2) ≈ 0.618`, decreasing to `≈ 0.500` by `k = 10`.
4. **Expected shapes & outputs:** `P.shape == (4, 4)` with row sums `1.0`; `V1 ≈ 16.9396`, `V2 ≈ 10.9918`; TFT returns tie at `4.0` when `delta_disc == 0.5`.

### Milestone 3 — Zero-Sum Minimax LP & Support/Vertex Enumeration (`MAAI-lab4` Parts 1–2)
1. **Zero-sum LP solver:** Formulate `solve_zero_sum_lp(A)` for `A` of shape `(M, N)` using `scipy.optimize.linprog(..., method="highs")` with decision vector `[y_0, ..., y_{N-1}, w_max]` of shape `(N + 1,)` and **`bounds=[(0, None)] * N + [(None, None)]`** (crucial for negative game values!). Test on Rock–Paper–Scissors (`v* = 0`), Presidency Strategies (`v* = 1/7`), and negative matrix `[[-3,-1],[-2,-4]]` (`v* = -2.5`).
2. **Support & Vertex Enumeration:** Build `support_enumeration(A, B)` (using `itertools.combinations` instead of mutable default-arg recursion!) and `vertex_enumeration(A, B)` over `P_halfspaces` of shape `(M + N, M + 1)` and `Q_halfspaces` of shape `(M + N, N + 1)`. Always discard the origin and **normalize** each vertex to sum to `1.0`.
3. **Expected outputs:** On the $3\times 2$ bimatrix game, both algorithms return all 3 NEs including NE2 `x=[0.8, 0.2, 0.0], y=[0.6667, 0.3333]` with `v = 14/5 = 2.8` (not `14/3`!).

### Milestone 4 — Fixed Lemke–Howson Complementary Pivoting & Non-Mutating DFS (`MAAI-lab4` Part 3)
1. **Fix all 5 `np.float` removals** (`E-P1-04`, `E-P0-26`): replace `np.finfo(np.float).max` with `np.finfo(float).max` (or `np.inf`).
2. **Fix DFS mutation bug:** In `dfs_vertices`, copy `basis_indices = list(basis_indices)` inside every branch (or return a new list from `pivoting()`) so sibling branches do not corrupt each other's basis; track visited bases using `frozenset(basis_indices)`.
3. **Implement both slack-tableau LH and integer-pivoting LH:** Support *any* starting missing label `k0 in range(M + N)` (entering `P` first if `k0 < M`, else `Q` first), and **normalize** the terminal raw vertices `x_raw / x_raw.sum()`, `y_raw / y_raw.sum()`!
4. **Separate Verification Assertions:** Assert `abs(x.sum() - 1) < 1e-10`, `abs(y.sum() - 1) < 1e-10`, `x >= -1e-12`, `y >= -1e-12`, and exact best-response indifference: `np.isclose((A @ y)[x > 1e-9], (A @ y).max()).all()` and `np.isclose((B.T @ x)[y > 1e-9], (B.T @ x).max()).all()`.

---

### Reference Implementation & Verification Suite (`L28_solutions.py`)

> **Note:** Syntax-verified via `ast.parse` and `py_compile`. Execution with `numpy`, `scipy`, and `nashpy` is tagged **`[RUNTIME UNVERIFIED — offline VM]`**; pure-Python equivalents of every solver passed assertions in `/tmp/m22_verify/verify_m22.py`.

```python
"""L28_solutions.py — Companion Lab L28 Reference Solutions (M22).

Fixes E-P0-26 and E-P1-04 across MAAI-lab1..4:
  - Replaces removed np.float with float / np.inf.
  - Uses indexing='ij' on meshgrid for saddle-point coordinates.
  - Uses bounds=[(0, None)]*N + [(None, None)] in zero-sum minimax LP.
  - Uses non-mutating basis copies in DFS vertex enumeration.
  - Normalizes Lemke-Howson and vertex-enumeration outputs to probabilities.
  - Uses range(0, 11) in Limited Punishment(k) sweep with NaN for k in {0, 1}.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Milestone 1: Normal-form games, saddle points & Cournot BR dynamics
# ---------------------------------------------------------------------------
def expected_payoff_2x2(p: np.ndarray | float, q: np.ndarray | float, R: np.ndarray) -> np.ndarray:
    """Vectorized expected payoff V(p, q) for a 2x2 payoff matrix R."""
    return (
        p * q * R[0, 0]
        + p * (1.0 - q) * R[0, 1]
        + (1.0 - p) * q * R[1, 0]
        + (1.0 - p) * (1.0 - q) * R[1, 1]
    )


def find_saddle_points(Z: np.ndarray, atol: float = 1e-12) -> List[Tuple[int, int]]:
    """Return (row, col) indices of minimax saddle points (max over axis=0, min over axis=1)."""
    row_mins = Z.min(axis=1, keepdims=True)
    col_maxs = Z.max(axis=0, keepdims=True)
    mask_1 = np.isclose(Z, row_mins, atol=atol) & np.isclose(Z, col_maxs, atol=atol)
    row_maxs = Z.max(axis=1, keepdims=True)
    col_mins = Z.min(axis=0, keepdims=True)
    mask_2 = np.isclose(Z, row_maxs, atol=atol) & np.isclose(Z, col_mins, atol=atol)
    return [tuple(map(int, idx)) for idx in np.argwhere(mask_1 | mask_2)]


def cournot_br(q_other: float, p0: float, b: float, c_i: float) -> float:
    return max(0.0, (p0 - c_i - b * q_other) / (2.0 * b))


def simulate_cournot_dynamics(
    mode: str = "alternating",
    steps: int = 40,
    q0: Tuple[float, float] = (0.0, 0.0),
    p0: float = 12.0,
    b: float = 1.0,
    c1: float = 1.0,
    c2: float = 2.0,
    t_back: int = 5,
) -> np.ndarray:
    """Return trajectory of shape (steps + 1, 2)."""
    h1, h2 = [float(q0[0])], [float(q0[1])]
    for _ in range(steps):
        if mode == "alternating":
            q1 = cournot_br(h2[-1], p0, b, c1)
            q2 = cournot_br(q1, p0, b, c2)
        elif mode == "simultaneous":
            q1 = cournot_br(h2[-1], p0, b, c1)
            q2 = cournot_br(h1[-1], p0, b, c2)
        elif mode == "average_history":
            m1 = float(np.mean(h1[-t_back:]))
            m2 = float(np.mean(h2[-t_back:]))
            q1 = cournot_br(m2, p0, b, c1)
            q2 = cournot_br(m1, p0, b, c2)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        h1.append(q1)
        h2.append(q2)
    return np.column_stack([h1, h2])


def detect_3x3_cycle(steps: int = 12, start: Tuple[int, int] = (0, 0)) -> List[Tuple[int, int]]:
    A = np.array([[0, 4, 5], [5, 0, 4], [4, 5, 0]])
    B = np.array([[0, 5, 4], [4, 0, 5], [5, 4, 0]])
    a1, a2 = start
    traj = [(a1, a2)]
    for t in range(steps):
        if t % 2 == 0:
            a1 = int(np.argmax(A[:, a2]))
        else:
            a2 = int(np.argmax(B[a1, :]))
        traj.append((a1, a2))
    return traj


# ---------------------------------------------------------------------------
# Milestone 2: Repeated IPD Markov chain & strategies
# ---------------------------------------------------------------------------
class IteratedGame:
    """Two-player repeated matrix game (0 = C, 1 = D)."""

    def __init__(self, payoff1: np.ndarray, payoff2: np.ndarray, max_step: int = 100) -> None:
        self.payoff1 = np.asarray(payoff1, dtype=float)
        self.payoff2 = np.asarray(payoff2, dtype=float)
        self.max_step_num = max_step
        self.history: Dict[str, List[int]] = {"agent1": [], "agent2": []}
        self.step_num = 0

    def reset(self) -> Dict[str, List[int]]:
        self.history = {"agent1": [], "agent2": []}
        self.step_num = 0
        return self.history

    def step(self, a1: int, a2: int) -> Tuple[float, float, Dict[str, List[int]], bool]:
        r1 = float(self.payoff1[a1, a2])
        r2 = float(self.payoff2[a1, a2])
        self.history["agent1"].append(int(a1))
        self.history["agent2"].append(int(a2))
        self.step_num += 1
        done = self.step_num >= self.max_step_num
        return r1, r2, self.history, done


class Memory1Agent:
    """Memory-1 Markov strategy parameterized by [p_init, p(C|CC), p(C|CD), p(C|DC), p(C|DD)]."""

    def __init__(self, theta: np.ndarray, rng: np.random.Generator) -> None:
        self.theta = np.asarray(theta, dtype=float)
        self.rng = rng

    def step(self, history: Dict[str, List[int]]) -> int:
        if len(history["agent1"]) == 0:
            p_coop = self.theta[0]
        else:
            state_idx = history["agent1"][-1] * 2 + history["agent2"][-1]
            p_coop = self.theta[1 + state_idx]
        return 0 if self.rng.random() < p_coop else 1


class GrimTriggerAgent:
    def __init__(self, idx: int = 0) -> None:
        self.opp = "agent2" if idx == 0 else "agent1"

    def step(self, history: Dict[str, List[int]]) -> int:
        return 1 if 1 in history[self.opp] else 0


class LimitedPunishAgent:
    """Punishes opponent defection for k rounds, then resets to C regardless."""

    def __init__(self, k: int = 2, idx: int = 0) -> None:
        self.k = k
        self.opp = "agent2" if idx == 0 else "agent1"
        self.remaining = 0

    def reset(self) -> None:
        self.remaining = 0

    def step(self, history: Dict[str, List[int]]) -> int:
        opp_hist = history[self.opp]
        if self.remaining > 0:
            self.remaining -= 1
            return 1
        if opp_hist and opp_hist[-1] == 1 and self.k > 0:
            self.remaining = self.k - 1
            return 1
        return 0


class TitForTatAgent:
    def __init__(self, idx: int = 0) -> None:
        self.opp = "agent2" if idx == 0 else "agent1"

    def step(self, history: Dict[str, List[int]]) -> int:
        opp_hist = history[self.opp]
        return 0 if not opp_hist else opp_hist[-1]


class FirstKDAgent:
    def __init__(self, k: int) -> None:
        self.k = k

    def step(self, history: Dict[str, List[int]]) -> int:
        return 1 if len(history["agent1"]) < self.k else 0


class AllCAgent:
    def step(self, history: Dict[str, List[int]]) -> int:
        return 0


class AllDAgent:
    def step(self, history: Dict[str, List[int]]) -> int:
        return 1


class AlternateAgent:
    """DCDCDC..."""

    def step(self, history: Dict[str, List[int]]) -> int:
        return 1 if len(history["agent1"]) % 2 == 0 else 0


def discounted_return(rewards: List[float], delta_disc: float) -> float:
    arr = np.asarray(rewards, dtype=float)
    discounts = delta_disc ** np.arange(arr.size, dtype=float)
    return float(np.dot(arr, discounts))


def evaluate_pair(env: IteratedGame, agent1, agent2, delta_disc: float) -> Tuple[float, float]:
    history = env.reset()
    for ag in (agent1, agent2):
        if hasattr(ag, "reset"):
            ag.reset()
    r1_list: List[float] = []
    r2_list: List[float] = []
    done = False
    while not done:
        a1 = agent1.step(history)
        a2 = agent2.step(history)
        r1, r2, history, done = env.step(a1, a2)
        r1_list.append(r1)
        r2_list.append(r2)
    return discounted_return(r1_list, delta_disc), discounted_return(r2_list, delta_disc)


def memory1_analytical(
    theta1: np.ndarray,
    theta2: np.ndarray,
    reward1: np.ndarray,
    reward2: np.ndarray,
    delta_disc: float,
) -> Tuple[float, float]:
    """Exact return p0^T (I - delta_disc * P)^{-1} r_i for memory-1 IPD strategies."""
    t0, th = float(theta1[0]), np.asarray(theta1[1:], dtype=float)
    b0, be = float(theta2[0]), np.asarray(theta2[1:], dtype=float)
    p0 = np.array([t0 * b0, t0 * (1.0 - b0), (1.0 - t0) * b0, (1.0 - t0) * (1.0 - b0)])
    P = np.column_stack([th * be, th * (1.0 - be), (1.0 - th) * be, (1.0 - th) * (1.0 - be)])
    M_mat = np.eye(4) - delta_disc * P
    v1 = float(p0 @ np.linalg.solve(M_mat, reward1))
    v2 = float(p0 @ np.linalg.solve(M_mat, reward2))
    return v1, v2


def limited_punish_delta_bounds(max_k: int = 10, num_grid: int = 200) -> Dict[int, float]:
    """Simulation sweep for k=0..max_k; returns np.nan when no delta in (0, 0.99] sustains NE."""
    pay1 = np.array([[2, 0], [3, 1]])
    pay2 = np.array([[2, 3], [0, 1]])
    env = IteratedGame(pay1, pay2, max_step=100)
    grid = np.linspace(0.01, 0.99, num_grid)
    bounds: Dict[int, float] = {}
    for k in range(0, max_k + 1):
        found = float("nan")
        for delta_disc in grid:
            _, r_coop = evaluate_pair(env, LimitedPunishAgent(k, idx=0), AllCAgent(), delta_disc)
            _, r_dev = evaluate_pair(env, LimitedPunishAgent(k, idx=0), FirstKDAgent(k + 1), delta_disc)
            if r_coop >= r_dev:
                found = float(delta_disc)
                break
        bounds[k] = found
    return bounds


# ---------------------------------------------------------------------------
# Milestone 3: Zero-sum minimax LP & support / vertex enumeration
# ---------------------------------------------------------------------------
def solve_zero_sum_lp(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve zero-sum matrix game A (row max, col min) via primal & dual HiGHS LPs."""
    A = np.asarray(A, dtype=float)
    M, N = A.shape

    # Column player primal: min w_max s.t. A y - w_max 1 <= 0, 1^T y = 1, y >= 0, w_max free
    c_col = np.zeros(N + 1)
    c_col[-1] = 1.0
    A_ub_col = np.concatenate([A, -np.ones((M, 1))], axis=1)
    b_ub_col = np.zeros(M)
    A_eq_col = np.concatenate([np.ones((1, N)), np.zeros((1, 1))], axis=1)
    b_eq_col = np.array([1.0])
    bounds_col = [(0.0, None)] * N + [(None, None)]
    res_col = linprog(c_col, A_ub=A_ub_col, b_ub=b_ub_col, A_eq=A_eq_col, b_eq=b_eq_col,
                      bounds=bounds_col, method="highs")
    if not res_col.success:
        raise RuntimeError(f"Column LP failed: {res_col.message}")
    y = res_col.x[:N]
    val = float(res_col.fun)

    # Row player dual: max w_min <=> min -w_min s.t. -A^T x + w_min 1 <= 0, 1^T x = 1, x >= 0
    c_row = np.zeros(M + 1)
    c_row[-1] = -1.0
    A_ub_row = np.concatenate([-A.T, np.ones((N, 1))], axis=1)
    b_ub_row = np.zeros(N)
    A_eq_row = np.concatenate([np.ones((1, M)), np.zeros((1, 1))], axis=1)
    b_eq_row = np.array([1.0])
    bounds_row = [(0.0, None)] * M + [(None, None)]
    res_row = linprog(c_row, A_ub=A_ub_row, b_ub=b_ub_row, A_eq=A_eq_row, b_eq=b_eq_row,
                      bounds=bounds_row, method="highs")
    if not res_row.success:
        raise RuntimeError(f"Row LP failed: {res_row.message}")
    x = res_row.x[:M]
    return x, y, val


def verify_ne(A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray, tol: float = 1e-8) -> None:
    """Assert simplex validity and Best-Response Indifference Condition."""
    assert abs(x.sum() - 1.0) < tol and abs(y.sum() - 1.0) < tol
    assert np.all(x >= -tol) and np.all(y >= -tol)
    Ay = A @ y
    BTx = B.T @ x
    assert np.allclose(Ay[x > tol], Ay.max(), atol=tol), f"Row BR violated: {x}, {Ay}"
    assert np.allclose(BTx[y > tol], BTx.max(), atol=tol), f"Col BR violated: {y}, {BTx}"


def support_enumeration(A: np.ndarray, B: np.ndarray, tol: float = 1e-9) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Find all equal-support NEs for a nondegenerate bimatrix game (A, B)."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    M, N = A.shape
    nes: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, min(M, N) + 1):
        rhs = np.zeros(k + 1)
        rhs[-1] = 1.0
        for I in itertools.combinations(range(M), k):
            for J in itertools.combinations(range(N), k):
                A_sub = A[np.ix_(I, J)]
                B_sub = B[np.ix_(I, J)]
                mat_x = np.block([[B_sub.T, -np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
                mat_y = np.block([[A_sub, -np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
                try:
                    sol_x = np.linalg.solve(mat_x, rhs)
                    sol_y = np.linalg.solve(mat_y, rhs)
                except np.linalg.LinAlgError:
                    continue
                x_s, v = sol_x[:-1], sol_x[-1]
                y_s, u = sol_y[:-1], sol_y[-1]
                if np.any(x_s < -tol) or np.any(y_s < -tol):
                    continue
                x = np.zeros(M)
                y = np.zeros(N)
                x[list(I)] = np.maximum(0.0, x_s)
                y[list(J)] = np.maximum(0.0, y_s)
                if np.isclose(u, (A @ y).max(), atol=tol) and np.isclose(v, (B.T @ x).max(), atol=tol):
                    nes.append((x, y))
    return nes


def halfspaces_to_vertices(halfspaces: np.ndarray, tol: float = 1e-9) -> List[Tuple[np.ndarray, frozenset]]:
    H, b = halfspaces[:, :-1], halfspaces[:, -1]
    num_c, dim = H.shape
    verts: List[Tuple[np.ndarray, frozenset]] = []
    for label in itertools.combinations(range(num_c), dim):
        try:
            z = np.linalg.solve(H[list(label)], -b[list(label)])
        except np.linalg.LinAlgError:
            continue
        if np.all(H @ z + b <= tol):
            verts.append((z, frozenset(label)))
    return verts


def vertex_enumeration(A: np.ndarray, B: np.ndarray, tol: float = 1e-9) -> List[Tuple[np.ndarray, np.ndarray]]:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    shift = 0.0
    if A.min() <= 0.0 or B.min() <= 0.0:
        shift = 1.0 - min(float(A.min()), float(B.min()))
    As, Bs = A + shift, B + shift
    M, N = As.shape
    P_hs = np.block([[-np.eye(M), np.zeros((M, 1))], [Bs.T, -np.ones((N, 1))]])
    Q_hs = np.block([[As, -np.ones((M, 1))], [-np.eye(N), np.zeros((N, 1))]])
    P_verts = halfspaces_to_vertices(P_hs, tol=tol)
    Q_verts = halfspaces_to_vertices(Q_hs, tol=tol)
    full_labels = frozenset(range(M + N))
    nes: List[Tuple[np.ndarray, np.ndarray]] = []
    for x_raw, p_lbl in P_verts:
        if np.allclose(x_raw, 0.0, atol=tol):
            continue
        for y_raw, q_lbl in Q_verts:
            if np.allclose(y_raw, 0.0, atol=tol):
                continue
            if (p_lbl | q_lbl) == full_labels:
                nes.append((x_raw / x_raw.sum(), y_raw / y_raw.sum()))
    return nes


# ---------------------------------------------------------------------------
# Milestone 4: Non-mutating DFS & Lemke-Howson (slack-tableau + integer pivot)
# ---------------------------------------------------------------------------
def tableau_pivot(tab: np.ndarray, rhs: np.ndarray, basis: List[int], entering: int,
                  tol: float = 1e-12) -> Tuple[int, List[int]]:
    """Non-mutating minimum-ratio basis pivot returning (leaving_label, new_basis)."""
    B_mat = tab[:, basis]
    x_B = np.linalg.solve(B_mat, rhs)
    d = np.linalg.solve(B_mat, tab[:, entering])
    best_ratio = np.finfo(float).max  # Fixes E-P1-04 / E-P0-26 (removed np.float)
    t = -1
    for i in range(tab.shape[0]):
        if d[i] > tol:
            ratio = x_B[i] / d[i]
            if ratio < best_ratio - tol:
                best_ratio = ratio
                t = i
    if t == -1:
        raise RuntimeError(f"Unbounded pivot on entering column {entering}")
    new_basis = list(basis)  # Non-mutating copy (fixes E-P0-26 DFS mutation bug)
    leaving = new_basis[t]
    new_basis[t] = entering
    return leaving, new_basis


def dfs_polyhedron_vertices(tab: np.ndarray, rhs: np.ndarray, init_basis: List[int], M: int) -> List[np.ndarray]:
    visited: set[frozenset[int]] = set()
    vertices: List[np.ndarray] = []

    def _dfs(basis: List[int]) -> None:
        key = frozenset(basis)
        if key in visited:
            return
        visited.add(key)
        x_B = np.linalg.solve(tab[:, basis], rhs)
        vec = np.zeros(tab.shape[1])
        vec[basis] = x_B
        vertices.append(vec[:M])
        for entering in range(tab.shape[1]):
            if entering not in basis:
                _, next_basis = tableau_pivot(tab, rhs, basis, entering)
                _dfs(next_basis)

    _dfs(list(init_basis))
    return vertices


def lemke_howson(A: np.ndarray, B: np.ndarray, missing_label: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Slack-tableau Lemke-Howson returning normalized probabilities (x, y)."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    shift = 0.0
    if A.min() <= 0.0 or B.min() <= 0.0:
        shift = 1.0 - min(float(A.min()), float(B.min()))
    As, Bs = A + shift, B + shift
    M, N = As.shape
    if not (0 <= missing_label < M + N):
        raise ValueError(f"missing_label must be in [0, {M + N - 1}]")

    P_tab = np.concatenate([Bs.T, np.eye(N)], axis=1)
    Q_tab = np.concatenate([np.eye(M), As], axis=1)
    P_rhs, Q_rhs = np.ones(N), np.ones(M)
    P_basis, Q_basis = list(range(M, M + N)), list(range(M))

    label = missing_label
    turn = "P" if missing_label < M else "Q"
    while True:
        if turn == "P":
            label, P_basis = tableau_pivot(P_tab, P_rhs, P_basis, label)
            if label == missing_label:
                break
            turn = "Q"
        else:
            label, Q_basis = tableau_pivot(Q_tab, Q_rhs, Q_basis, label)
            if label == missing_label:
                break
            turn = "P"

    x_vec = np.zeros(M + N)
    x_vec[P_basis] = np.linalg.solve(P_tab[:, P_basis], P_rhs)
    y_vec = np.zeros(M + N)
    y_vec[Q_basis] = np.linalg.solve(Q_tab[:, Q_basis], Q_rhs)
    x_raw, y_raw = x_vec[:M], y_vec[M:]
    return x_raw / x_raw.sum(), y_raw / y_raw.sum()


def lemke_howson_integer(A: np.ndarray, B: np.ndarray, missing_label: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Division-free integer-pivoting Lemke-Howson for integer payoff matrices."""
    A_int = np.asarray(A, dtype=object)
    B_int = np.asarray(B, dtype=object)
    min_val = min(int(A_int.min()), int(B_int.min()))
    if min_val <= 0:
        shift = 1 - min_val
        A_int = A_int + shift
        B_int = B_int + shift
    M, N = A_int.shape
    P_tab = np.concatenate([B_int.T.copy(), np.eye(N, dtype=object)], axis=1)
    Q_tab = np.concatenate([np.eye(M, dtype=object), A_int.copy()], axis=1)
    P_rhs = np.ones(N, dtype=object)
    Q_rhs = np.ones(M, dtype=object)
    P_basis, Q_basis = list(range(M, M + N)), list(range(M))

    def _int_pivot(tab, rhs, basis, entering):
        m = tab.shape[0]
        best_ratio = np.finfo(float).max
        piv_r = -1
        for i in range(m):
            if tab[i, entering] > 0:
                ratio = float(rhs[i]) / float(tab[i, entering])
                if ratio < best_ratio:
                    best_ratio = ratio
                    piv_r = i
        t = next(i for i in range(m) if tab[piv_r, basis[i]] != 0)
        leaving = basis[t]
        piv_val = tab[piv_r, entering]
        for i in range(m):
            if i != piv_r:
                factor = tab[i, entering]
                rhs[i] = rhs[i] * piv_val - rhs[piv_r] * factor
                tab[i] = tab[i] * piv_val - tab[piv_r] * factor
        new_basis = list(basis)
        new_basis[t] = entering
        return leaving, new_basis

    label = missing_label
    turn = "P" if missing_label < M else "Q"
    while True:
        if turn == "P":
            label, P_basis = _int_pivot(P_tab, P_rhs, P_basis, label)
            if label == missing_label:
                break
            turn = "Q"
        else:
            label, Q_basis = _int_pivot(Q_tab, Q_rhs, Q_basis, label)
            if label == missing_label:
                break
            turn = "P"

    def _extract(tab, rhs, basis):
        out = np.zeros(M + N, dtype=float)
        for col in basis:
            row = next(i for i in range(tab.shape[0]) if tab[i, col] != 0)
            out[col] = float(rhs[row]) / float(tab[row, col])
        return out

    x_raw = _extract(P_tab, P_rhs, P_basis)[:M]
    y_raw = _extract(Q_tab, Q_rhs, Q_basis)[M:]
    return x_raw / x_raw.sum(), y_raw / y_raw.sum()


def run_verification_suite() -> None:
    # 1. Matching Pennies saddle check
    grid = np.round(np.arange(0.0, 1.0, 0.01), 3)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    Z_mp = expected_payoff_2x2(X, Y, np.array([[1, -1], [-1, 1]]))
    assert find_saddle_points(Z_mp) == [(50, 50)]

    # 2. Cournot convergence & 3x3 cycling
    traj = simulate_cournot_dynamics("alternating", steps=25)
    assert np.allclose(traj[-1], [4.0, 3.0], atol=1e-5)
    cyc = detect_3x3_cycle(steps=10)
    assert cyc[1] == cyc[7]

    # 3. IPD exact analytical check
    v1, v2 = memory1_analytical(
        np.array([0.5, 0.1, 0.5, 0.3, 0.2]),
        np.array([0.5, 0.7, 0.4, 0.1, 0.9]),
        np.array([2, 0, 3, 1]),
        np.array([2, 3, 0, 1]),
        delta_disc=0.9,
    )
    assert np.isclose(v1, 16.939608, atol=1e-4) and np.isclose(v2, 10.991835, atol=1e-4)

    # 4. Zero-sum LPs (including negative value!)
    x_ps, y_ps, v_ps = solve_zero_sum_lp(np.array([[3, -1], [-2, 1]]))
    assert np.allclose(x_ps, [3 / 7, 4 / 7]) and np.allclose(y_ps, [2 / 7, 5 / 7]) and np.isclose(v_ps, 1 / 7)
    x_neg, y_neg, v_neg = solve_zero_sum_lp(np.array([[-3, -1], [-2, -4]]))
    assert np.allclose(x_neg, [0.5, 0.5]) and np.allclose(y_neg, [0.75, 0.25]) and np.isclose(v_neg, -2.5)

    # 5. Bimatrix 3x2: Support Enum, Vertex Enum, DFS & Lemke-Howson
    A = np.array([[3, 3], [2, 5], [0, 6]], dtype=float)
    B = np.array([[3, 2], [2, 6], [3, 1]], dtype=float)
    nes_supp = support_enumeration(A, B)
    nes_vert = vertex_enumeration(A, B)
    assert len(nes_supp) == 3 and len(nes_vert) == 3
    for x, y in nes_supp + nes_vert:
        verify_ne(A, B, x, y)
    P_tab = np.concatenate([B.T, np.eye(2)], axis=1)
    assert len(dfs_polyhedron_vertices(P_tab, np.ones(2), [3, 4], M=3)) == 6
    for k0 in range(5):
        x_lh, y_lh = lemke_howson(A, B, missing_label=k0)
        verify_ne(A, B, x_lh, y_lh)
    x_int, y_int = lemke_howson_integer(A, B, missing_label=1)
    verify_ne(A, B, x_int, y_int)
    print("All L28 assertions passed!")


if __name__ == "__main__":
    run_verification_suite()
```

---

## `22.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> ### Watch Out! Common Exam & Implementation Pitfalls
> 1. **Swapped Payoff Rows & Arithmetic Errors (`E-P0-26`):** Always verify bimatrix table entries directly from $\mathbf{A}_{ij}, \mathbf{B}_{ij}$ before solving indifference equations (`MAAI-lab4` Cell 25 transposed rows 2–3, and Cell 27 wrote $14/3$ instead of **$14/5 = 2.8$**).
> 2. **Unnormalized Polyhedron Vertices (`E-P0-26`):** Vertices $\hat{\mathbf{x}} \in \mathcal{P}$ and $\hat{\mathbf{y}} \in \mathcal{Q}$ represent $\mathbf{x}/v$ and $\mathbf{y}/u$ — **always** divide by $\sum \hat{x}_i$ and $\sum \hat{y}_j$ before reporting mixed strategies or computing expected payoffs.
> 3. **Unsigned `w_max` in `scipy.optimize.linprog`:** Default `bounds=(0, None)` silently clips negative zero-sum game values to `0`. Always pass `bounds=[(0, None)]*N + [(None, None)]`.
> 4. **Mutating `basis_indices` & Removed `np.float` (`E-P0-26`, `E-P1-04`):** Copy `list(basis_indices)` on every DFS pivot branch so backtracking does not corrupt sibling branches, and replace `np.finfo(np.float).max` with `np.finfo(float).max`.
> 5. **Collider & Mediator Over-Adjustment (`07-01`, `rap_wearables`):** Never throw every covariate into a causal regression! Conditioning on a **collider** induces spurious correlation (Berkson's paradox), conditioning on a **mediator** blocks part of the total causal effect, and reporting $\mathrm{OR}$ as $\mathrm{RR}$ fails whenever the outcome is not rare.

### Q1 *(Mixed NE — Battle of the Sexes)*
Find all Nash equilibria of $\mathbf{A} = \begin{pmatrix}2&0\\0&1\end{pmatrix}, \mathbf{B} = \begin{pmatrix}1&0\\0&2\end{pmatrix}$ and their expected payoffs.

**Worked Answer:** Pure NEs are $(1,1)$ with payoffs $(2, 1)$ and $(2,2)$ with payoffs $(1, 2)$. For the mixed NE, player 2's indifference gives $1p = 2(1-p) \implies p^* = \frac{2}{3}$, and player 1's indifference gives $2q = 1(1-q) \implies q^* = \frac{1}{3}$. Thus $\mathbf{x}^* = (\frac{2}{3}, \frac{1}{3})^\top, \mathbf{y}^* = (\frac{1}{3}, \frac{2}{3})^\top$, yielding expected payoffs $u_1 = \frac{2}{3}$ and $u_2 = \frac{2}{3}$.

### Q2 *(Asymmetric 3-Firm Cournot)*
Three firms face inverse demand $p(Q) = 20 - Q$ ($b = 1$) with marginal costs $c_1 = 2, c_2 = 5, c_3 = 5$. Find the Cournot NE quantities, price, and profits.

**Worked Answer:** Interior FOCs satisfy $q_i^* = p^* - c_i$. Summing gives $Q^* = 3p^* - (2 + 5 + 5) = 3(20 - Q^*) - 12 = 48 - 3Q^* \implies 4Q^* = 48 \implies Q^* = 12$ and $p^* = 20 - 12 = \mathbf{8}$. Hence $q_1^* = 6, q_2^* = 3, q_3^* = 3$, with profits $u_i^* = (q_i^*)^2$: **$u_1^* = 36, u_2^* = 9, u_3^* = 9$**.

### Q3 *(Stackelberg Leader–Follower)*
Two firms face $p(Q) = 10 - 2Q$ with identical marginal costs $c_1 = c_2 = 2$. Firm 1 leads. Find the SPNE quantities, price, and profits.

**Worked Answer:** Here $p_0 = 10, b = 2, c = 2$. Follower's BR is $q_2^{\mathrm{BR}}(q_1) = \max(0, 2 - 0.5q_1)$. Leader maximizes $q_1(10 - 2q_1 - 2(2 - 0.5q_1) - 2) = q_1(4 - q_1) \implies q_1^{\mathrm{S}} = \mathbf{2}$, $q_2^{\mathrm{S}} = 2 - 1 = \mathbf{1}$, $p^{\mathrm{S}} = 10 - 6 = \mathbf{4}$. Profits: $u_1^{\mathrm{S}} = 2(4-2) = \mathbf{4}$, $u_2^{\mathrm{S}} = 1(4-2) = \mathbf{2}$.

### Q4 *(General IPD Grim Trigger Threshold)*
In a repeated Prisoner's Dilemma with stage payoffs $T = 5$ (`DC`), $R = 3$ (`CC`), $P = 1$ (`DD`), $S = 0$ (`CD`), find the minimum $\delta_{\mathrm{disc}}$ supporting mutual cooperation under Grim Trigger.

**Worked Answer:** $\delta_{\mathrm{disc}} \ge \frac{T - R}{T - P} = \frac{5 - 3}{5 - 1} = \mathbf{0.5}$.

### Q5 *(Memory-1 Pavlov vs. `All-D`)*
Using $\mathbf{r}_1 = (2, 0, 3, 1)^\top$, $\mathbf{r}_2 = (2, 3, 0, 1)^\top$, $\delta_{\mathrm{disc}} = 0.8$, and uniform initial $\mathbf{p}_0 = (0.25, 0.25, 0.25, 0.25)^\top$, compute exact discounted returns when Win-Stay-Lose-Shift (Pavlov: $\boldsymbol{\theta} = (1, 0, 0, 1)^\top$) plays `All-D` ($\boldsymbol{\beta} = (0, 0, 0, 0)^\top$).

**Worked Answer:** Forming $\mathbf{P}(\boldsymbol{\theta}, \boldsymbol{\beta})$ gives rows `[0, 1, 0, 0]`, `[0, 0, 0, 1]`, `[0, 0, 0, 1]`, `[0, 1, 0, 0]`: at $k = 0$ average rewards are $(1.5, 1.5)$; at $k = 1$ state distribution is `(0, 0.5, 0, 0.5)` giving rewards $(0.5, 2.0)$; thereafter the two half-mass trajectories alternate `CD` $\leftrightarrow$ `DD`, yielding exact expected stage payoff $(0.5, 2.0)$ for *every* $k \ge 1$! Hence:
$$V_1 = 1.5 + 0.5\frac{0.8}{1 - 0.8} = 1.5 + 2.0 = \mathbf{3.5}, \qquad V_2 = 1.5 + 2.0\frac{0.8}{1 - 0.8} = 1.5 + 8.0 = \mathbf{9.5}.$$

### Q6 *(Zero-Sum $2 \times 2$ Closed Form)*
Find the value $v^*$ and optimal mixed strategies $(\mathbf{x}^*, \mathbf{y}^*)$ for the zero-sum matrix $\mathbf{A} = \begin{pmatrix}4 & -2 \\ 1 & 3\end{pmatrix}$.

**Worked Answer:** No pure saddle point exists (row mins $-2, 1$; col maxes $4, 3$). Setting $(\mathbf{A}\mathbf{y})_1 = (\mathbf{A}\mathbf{y})_2$: $4q - 2(1-q) = q + 3(1-q) \implies 8q = 5 \implies q^* = \mathbf{\frac{5}{8}}$, so $\mathbf{y}^* = (\frac{5}{8}, \frac{3}{8})^\top$. Setting $(\mathbf{A}^\top\mathbf{x})_1 = (\mathbf{A}^\top\mathbf{x})_2$: $4p + (1-p) = -2p + 3(1-p) \implies 8p = 2 \implies p^* = \mathbf{\frac{1}{4}}$, so $\mathbf{x}^* = (\frac{1}{4}, \frac{3}{4})^\top$. Value: $v^* = 4(\frac{5}{8}) - 2(\frac{3}{8}) = \frac{14}{8} = \mathbf{1.75}$.

### Q7 *(Support Enumeration Check)*
List all Nash equilibria of the $2\times 2$ bimatrix game $\mathbf{A} = \begin{pmatrix}3&0\\1&2\end{pmatrix}, \mathbf{B} = \begin{pmatrix}2&1\\0&3\end{pmatrix}$ and verify each by Theorem 22.5.

**Worked Answer:** Checking all 4 pure pairs and 1 full-support pair yields 3 NEs:
1. $(1, 0), (1, 0)$: $\mathbf{A}\mathbf{y} = (3, 1)^\top$, $\mathbf{B}^\top\mathbf{x} = (2, 1)^\top$, payoffs $(3, 2)$.
2. $(0, 1), (0, 1)$: $\mathbf{A}\mathbf{y} = (0, 2)^\top$, $\mathbf{B}^\top\mathbf{x} = (0, 3)^\top$, payoffs $(2, 3)$.
3. $(\frac{3}{4}, \frac{1}{4}), (\frac{1}{2}, \frac{1}{2})$: $\mathbf{A}\mathbf{y} = (1.5, 1.5)^\top$, $\mathbf{B}^\top\mathbf{x} = (1.5, 1.5)^\top$, payoffs $(1.5, 1.5)$.

### Q8 *(Normalizing Best-Response Polyhedron Vertices)*
A vertex-enumeration solver outputs the unnormalized pair $\hat{\mathbf{x}} = (0, 0.125, 0.25)^\top \in \mathcal{P}$ and $\hat{\mathbf{y}} = (0.083333, 0.166667)^\top \in \mathcal{Q}$ for a game shifted by $c = 0$. Recover the normalized NE strategies $(\mathbf{x}^*, \mathbf{y}^*)$ and the players' expected equilibrium payoffs $(u^*, v^*)$.

**Worked Answer:** The reciprocal sums directly equal the payoffs: $v^* = 1/(0 + 0.125 + 0.25) = 1/0.375 = \mathbf{8/3 \approx 2.6667}$ and $u^* = 1/(0.083333 + 0.166667) = 1/0.25 = \mathbf{4.0}$. Normalizing gives $\mathbf{x}^* = (0, \frac{1}{3}, \frac{2}{3})^\top$ and $\mathbf{y}^* = (\frac{1}{3}, \frac{2}{3})^\top$.

### Q9 *(Simpson's Paradox & Back-Door Adjustment)*
In a clinical observational study, Drug A heals $90/100$ mild cases and $100/200$ severe cases; Drug B heals $170/200$ mild cases and $40/100$ severe cases. Compute the naive pooled rates, the back-door adjusted interventional probabilities $P(\text{Heal} \mid \mathrm{do}(A))$ and $P(\text{Heal} \mid \mathrm{do}(B))$, and $\mathrm{ATE}(A, B)$.

**Worked Answer:** Total mild $= 300$, total severe $= 300$, so $P(\text{Mild}) = P(\text{Severe}) = 0.5$.
- *Naive:* $P(\text{Heal} \mid A) = 190/300 = \mathbf{0.6333}$, $P(\text{Heal} \mid B) = 210/300 = \mathbf{0.7000}$ (B looks better!).
- *Adjusted:* $P(\text{Heal} \mid \mathrm{do}(A)) = 0.5(0.90) + 0.5(0.50) = \mathbf{0.7000}$; $P(\text{Heal} \mid \mathrm{do}(B)) = 0.5(0.85) + 0.5(0.40) = \mathbf{0.6250}$.
- *True causal effect:* $\mathrm{ATE}(A, B) = 0.7000 - 0.6250 = \mathbf{+0.0750}$ (+7.5 percentage points favoring Drug A).

### Q10 *(Odds Ratio vs. Risk Ratio Pitfall)*
Compare $\mathrm{RR}$ and $\mathrm{OR}$ when treatment raises event risk (a) from $p_0 = 0.50$ to $p_1 = 0.60$, and (b) from $p_0 = 0.01$ to $p_1 = 0.012$. Explain why reporting `(OR - 1) * 100%` as percentage risk increase is misleading in (a).

**Worked Answer:**
- (a) $\mathrm{RR} = 0.60/0.50 = \mathbf{1.2000}$ (+20% risk), whereas $\mathrm{OR} = \frac{0.60/0.40}{0.50/0.50} = \mathbf{1.5000}$ (+50% odds — a 2.5× exaggeration of relative risk because baseline prevalence is high!).
- (b) $\mathrm{RR} = 0.012/0.01 = \mathbf{1.2000}$, and $\mathrm{OR} = \frac{0.012/0.988}{0.01/0.99} = \mathbf{1.2024}$ (nearly identical under the rare-disease assumption).

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `ucl-machine-learning-msc/comp0124-multi-agent-artificial-intelligence/` | **5 files:** `README.md` + **4 `.ipynb` notebooks** extracted completely (`MAAI-lab1-game-theory.ipynb` [48 cells], `MAAI-lab2.ipynb` [29 cells], `MAAI-lab3-repeated-games.ipynb` [14 cells], `MAAI-lab4-nash-equilibria.ipynb` [64 cells]) | **7 official lecture PDFs** (`lemke-howson-algo-note.pdf`, `week1`–`week5b`), plus `MAAI-lab2` Cell 14 base64 PNG trajectory diagram (`[IMAGE-TRAPPED]`) and notebook cell output PNGs |
| `mlphysical/` | **1 PDF read visually & OCR-verified in full:** `slides/07-01-causal-inference.pdf` (43 PDF pages, slides 1–32) | Remaining `mlphysical` PDFs/HTMLs/notebooks not mapped to `M22` (covered in Ch. 11, 21, 23, 24) |
| `rap_wearables/` | **2 files read completely:** `4_Disease_Association_Analysis.Rmd` (290 lines), `LICENCE.md` (53 lines) | Remaining 9 files in `rap_wearables` (`1_Extract_Data.ipynb`, `2_Further_Prep_in_R.Rmd`, `3_Explore_Accelerometer_Data.Rmd`, etc.) mapped to Ch. 28 (`M28`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 22 |
|---|---|---|
| `E-P0-26` | `comp0124/computer-practicals/MAAI-lab{1..4}*.ipynb` | Fixed ALL items: (1) 5× `np.float` $\to$ `float` in `MAAI-lab4` C53/55/58/60/62; (2) non-mutating `list(basis)` copy in DFS C53; (3) corrected payoff table rows 2–3 in C25 (`(2,2),(5,6)` and `(0,3),(6,1)`); (4) corrected `14/3` $\to$ **`14/5 = 2.8`** & swapped sums/`0u` typo in C27; (5) normalized LH & vertex-enum outputs in C55/62; (6) fixed `MAAI-lab1` C24 `meshgrid(indexing='ij')` & C13 swapped Alice/Bob labels; (7) fixed `MAAI-lab3` C11 loop `range(1,10)` $\to$ `range(0,11)` (`NaN` for `k=0,1`). |
| `E-P1-04` | `comp0124/computer-practicals/MAAI-lab4-nash-equilibria.ipynb` | Replaced removed NumPy 2.x alias `np.float` with Python builtin `float` across `L28_solutions.py`. |
| `E-P1-15` | `comp0124/lecture-notes-official/*.pdf` (7 PDFs) | Left `[UNVERIFIED / SKIPPED]` per locked editorial decision #5; all derivations in §22.0–§22.3 come directly from verified lab notebooks + first-principles proofs. |
| `E-P2-04` | `rap_wearables/LICENCE.md` | Attribution footer added below (**Oxford Academic Use Licence**, Copyright © 2022, University of Oxford — non-commercial academic use only). |
| `E-P2-05` | `rap_wearables/4_Disease_Association_Analysis.Rmd:11` | Standardized on **JupyterLab (R kernel)** per locked decision #4. |
| `E-P2-14` | `MAAI-lab4` C0 (`"Lab 3"`), `4_Disease_Association_Analysis.Rmd:19,62,108,200` | Corrected chapter title to Lab 4; noted stray `#` heading, `"mg"` unit on categorical quarter labels, `"±2σ±2 band"`, and deprecated `ggplot2` `size=` (use `linewidth=`). |

### C. Additional Inline Errata Caught Directly During Verification
- **`MAAI-lab4-nash-equilibria.ipynb` Cells 3–5 (Bakery LP):** Stated constraints $6x_1 + 3x_2 \le 102,\; x_1 + 2x_2 \le 96,\; x_1,x_2 \ge 0$ make constraint 2 strictly redundant and yield unique optimum **$(0, 34)$ with profit £170**; Cell 5's saved output `[12., 30.] -246.0` violates constraint 1 ($6(12)+3(30)=162 > 102$) and corresponds to different RHS values (e.g., `b_ub = [162, 72]`).
- **`MAAI-lab4-nash-equilibria.ipynb` Cell 13 vs. 16:** Prose requests `cvxopt` while code uses `scipy.optimize.linprog` (standardized on `linprog(..., method="highs")` with explicit `bounds=[(0, None)]*N + [(None, None)]`).
- **`MAAI-lab4-nash-equilibria.ipynb` Cells 36, 39, 40:** Cell 36 labels vertex `(0, 6)` as shared with `(col 2)` instead of `(col 1)` ($y_1 = 0$); Cell 39 writes $x_2 = 2/3$ instead of $x_3 = 2/3$ in the parallel label table (also Cell 39 row 3); Cell 40 writes `Qx + b <= 0` instead of `Qy + b <= 0`.
- **`MAAI-lab2.ipynb` Cell 24:** Contains partial completed Lab 3 Step 1/3 helper code; stripped from Milestone 2 prompts in `L28`.
- **`mlphysical/slides/07-01-causal-inference.pdf`:** Slide 16 truncates $0.778875$ to `0.7788` (rounds to `0.7789`); **Slide 19 misprints Berkson general-pop percentages as `8.4%` and `7.7%`** (exact counts $17/224 = 7.59\%$ and $184/2560 = 7.19\%$, correctly shown as `7.6%` and `7.2%` on Slide 20); Slide 25 writes sample `{t_i, z_i, t_i}` instead of `{t_i, z_i, y_i}`; Slide 26 writes $\mathbb{E}[Y \mid \mathrm{do}(T=t_1)] = \tau t_1$ omitting $w_0 + \mathbf{w}^\top\mathbb{E}[\mathbf{Z}]$.

### D. License Attribution & Verification Environment Note
- **Attribution (`E-P2-04`):** Portions of §22.4.6 reference `rap_wearables` — **Copyright © 2022, University of Oxford**, distributed under the **Oxford Academic Use Licence** (non-commercial academic/scholarly use only).
- **Offline VM Verification:** Neither `numpy`, `scipy`, nor `nashpy` is installed in this offline VM (no `pip`/`apt`). Every numerical value, equilibrium, root, Markov chain simulation, vertex set, integer/tableau Lemke–Howson trace, SCM bias formula, and `Q1`–`Q10` answer was independently verified in pure Python 3.12 stdlib (`/tmp/m22_verify/verify_m22.py` — all assertions passed). `L28_solutions.py` was syntax-checked via `ast.parse` and `py_compile`; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
