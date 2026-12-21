# Chapter 21 — Reinforcement Learning & Neurocomputational Decision Making

> **Module:** `M21` (Part V — Sequential Decision Making, RL & Causal Inference) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 2.0 h | **Companion Lab:** `L27` (*Tabular RL & Continuous Control — `gymnasium` Mountain Car*)

### Prerequisites
- **Chapter 02 (`M02`):** probability spaces, discrete/continuous random variables, conditional expectation, Law of Total Expectation (Tower property), Markov chains, and Jensen's inequality.
- **Chapter 13 (`M13`):** importance sampling (IS), variance of importance-weighted estimators, stochastic differential equations (SDEs), Brownian motion / Wiener process $W_t$, and Euler–Maruyama discretisation.
- **Chapter 20 (`M20`):** discrete-time dynamic programming (DP), cost-to-go / value functions, Bellman's principle of optimality, and optimal control vs. closed-loop feedback.
- Everything additional — geometric series return bounds, Banach's Fixed-Point Theorem in $\ell_\infty$, stochastic approximation (Robbins–Monro conditions), Bellman contraction proofs, Policy/Value Iteration, MC/TD/SARSA/Q-learning/Expected SARSA/Dyna-Q/Prioritised Sweeping, DQN and continuous Actor–Critic, Marr's three levels, Rescorla–Wagner, dopamine TD RPE, Hodgkin–Huxley ODEs, Bayesian multisensory cue integration, SDT/ROC, and the Drift-Diffusion Model (DDM) — is developed self-contained in **§21.0–§21.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate finite- and infinite-horizon Markov Decision Processes (MDPs), distinguish open-loop from closed-loop control, derive the Bellman expectation and optimality equations, and prove contraction, uniqueness, Policy Improvement, and Value Iteration error bounds in $\|\cdot\|_\infty$.
2. Implement and mathematically compare model-free prediction and control algorithms — first-/every-visit MC, on-policy $\varepsilon$-greedy MC, off-policy weighted-IS MC, TD(0), SARSA, Q-learning (including maximization bias), Expected SARSA (with variance-reduction proof), Tabular Dyna-Q, and Prioritised Sweeping.
3. Derive Deep Q-Network (DQN) semi-gradient updates (with experience replay and target networks) and continuous-action deterministic Actor–Critic updates via the chain rule, map exactly between reward-maximization RL and cost-minimization optimal control, and contrast model-free RL with direct Bayesian optimization and dynamics-emulator BO on Mountain Car.
4. Bridge RL to computational neuroscience via Marr's three levels, synaptic plasticity and dopamine RPE, the Rescorla–Wagner SGD rule and tapped-delay-line TD bootstrapping, Hodgkin–Huxley membrane ODEs, precision-weighted Bayesian multisensory cue integration, optimal Signal Detection Theory (SDT/ROC) thresholds, and exact Drift-Diffusion Model (DDM) accuracy and reaction-time formulas.
5. Complete **Companion Lab `L27`**, verifying Gridworld PI/VI/SARSA/Q-learning/Expected SARSA/Dyna-Q convergence and solving `MountainCarContinuous-v0` under the modernized `gymnasium` (`terminated, truncated`) API.

---

## `21.0` Prerequisite Bridge: Geometric Series, Conditional Expectations & Euler–Maruyama SDEs

### Unified Notation Bridge

`M21` synthesizes Cambridge `MLMI/MLMI7_Reinforcement_Learning_and_Decision_Making` (primary spine), `MLMI/4G3_Computational_Neuroscience`, `IIB-Notes/4F3-notes/main.tex` (RL chapter, diff-verified identical to `detailed.tex`), `Part-IIA-Notes/3G3-Introduction to Neuroscience`, and `mlphysical` (`slides/l48-mlpw-08.pdf` and `_notebooks/06-02-multifidelity.ipynb`). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.6, this chapter enforces canonical notation globally and disambiguates every source collision:

| Concept | Canonical Symbol (Ch. 21) | Source Variants Replaced | Scope / Notes |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, s, r, t, k, \gamma$; bold lowercase $\mathbf{v}, \mathbf{r}, \mathbf{w}, \boldsymbol{\theta}, \boldsymbol{\phi}, \mathbf{s}, \mathbf{a}$; bold uppercase $\mathbf{P}, \mathbf{I}, \mathbf{Q}$ | Mixed plain/bold; `A^T` | Transpose $\top$; fixed uppercase $S = \lvert\mathcal{S}\rvert$, $A = \lvert\mathcal{A}\rvert$, $T, B, N$ |
| MDP 5-tuple | $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ | `l48-mlpw-08`: $(S, A, T, R)$ | Transition probability $P(s' \mid s, a)$; joint kernel $p(s', r \mid s, a)$ |
| Cumulative return | $G_t = \sum_{k=0}^\infty \gamma^k r_{t+k+1}$ | `MLMI7`, `4G3`: $R_t$; `l48-mlpw-08`: $G$ | Separates return $G_t$ from immediate reward $r_t$ and reward function $R$ |
| Discount factor | $\gamma \in [0, 1)$ ($\gamma = 1$ episodic) | `4F3`: $\lambda \le 1$; `3G3` TD: implicit $\gamma = 1$ | Distinct from regularization $\lambda$, membrane length constant $\lambda_m$, and IPD discount $\delta_{\mathrm{disc}}$ |
| Value functions | $V^\pi(s), Q^\pi(s, a), V^*(s), Q^*(s, a)$ | `MLMI7`: $V_\pi, Q_\pi, V_*, Q_*$; `4F3`: $V(x), Q(x,u)$ | Uppercase $V, Q$ globally (`02_NOTATION_AND_ANNOTATIONS.md` §1.6) |
| Policy | $\pi(a \mid s)$ (deterministic $a = \pi(s)$) | `MLMI7`: $\pi(a,s), \pi(s,a)$; `4G3`: $\pi(s,a)$; `4F3`: $\Pi_w$ | Conditioning bar always explicit for stochastic policies |
| Behaviour policy vs. DDM drift | $\mu(a \mid s)$ (off-policy MC); $\mu_{\mathrm{d}}$ (DDM drift) | `MLMI7`: $\mu(a_t, s_t)$; `3G3`: $\mu$ | Prevents clash between behaviour policy and drift rate |
| TD / reward prediction error (RPE) | $\delta_t$ | `3G3`: $\delta(t)$ | Disambiguated from Kronecker $\delta_{ij}$ and IPD discount $\delta_{\mathrm{disc}}$ |
| Step size vs. learning rate | $\alpha$ (tabular TD/Q/Dyna-Q); $\eta$ (SGD, RW, DQN/AC) | `MLMI7`: $\alpha$; `3G3`/`4G3`: $\epsilon$ (clashes with $\varepsilon$-greedy!) | Reserves $\varepsilon$ strictly for $\varepsilon$-greedy exploration and $\varepsilon_t \sim \mathcal{N}(0, 1)$ Gaussian noise |
| Reward-max vs. cost-min (`4F3`) | Maximize reward $r_t$; `4F3` minimizes cost $c_t = -r_t$ | `4F3`: $\min_u, c(x, u), J(x_0)$ | Explicit sign-duality table provided in §21.3.2 |
| Membrane length constant & axon radius | $\lambda_m$, $R_{\mathrm{axon}}$ | `3G3`: $\lambda, R$ | Avoids clash with regularization $\lambda$ and reward function $R$ |
| Entropy / LLR units | Natural log $\ln$ = **nats** | `3G3` writes ambiguous $\log$ | All log-odds, LPR, and LLR formulas use natural log (**nats**) explicitly |

### 1. Geometric Series, Bounded Returns & Banach Fixed-Point Theorem

For any discount factor $\gamma \in [0, 1)$ and nonnegative integer horizon $T \ge 1$, the finite and infinite geometric series satisfy
$$\sum_{k=0}^{T-1} \gamma^k = \frac{1 - \gamma^T}{1 - \gamma}, \qquad \sum_{k=0}^{\infty} \gamma^k = \frac{1}{1 - \gamma}, \qquad \sum_{k=T}^{\infty} \gamma^k = \frac{\gamma^T}{1 - \gamma}.$$
If every immediate reward is uniformly bounded, $|r_t| \le R_{\max} < \infty$, then the discounted infinite-horizon return $G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$ converges absolutely and obeys
$$|G_t| \le \sum_{k=0}^{\infty} \gamma^k |r_{t+k+1}| \le \frac{R_{\max}}{1 - \gamma}, \qquad \left|G_t - \sum_{k=0}^{T-1} \gamma^k r_{t+k+1}\right| \le \frac{R_{\max}\,\gamma^T}{1 - \gamma}.$$
Intuitively, $(1 - \gamma)^{-1}$ acts as the **effective planning horizon**: for $\gamma = 0.9$, $(1 - \gamma)^{-1} = 10$ steps; as $\gamma \to 1^-$, the agent weights distant rewards almost equally with immediate rewards, whereas at $\gamma = 0$ the agent is completely myopic.

Let $(\mathcal{X}, d)$ be a complete metric space. An operator $\mathcal{T}: \mathcal{X} \to \mathcal{X}$ is a **$\gamma$-contraction** (with $0 \le \gamma < 1$) if
$$d(\mathcal{T} u, \mathcal{T} v) \le \gamma\, d(u, v) \qquad \forall\, u, v \in \mathcal{X}.$$

**Theorem 21.1 (Banach Fixed-Point Theorem).** Every $\gamma$-contraction $\mathcal{T}$ on a nonempty complete metric space $(\mathcal{X}, d)$ possesses a **unique** fixed point $v^* \in \mathcal{X}$ satisfying $\mathcal{T} v^* = v^*$. Moreover, for any initialization $v_0 \in \mathcal{X}$, the Picard iteration $v_{k+1} = \mathcal{T} v_k$ satisfies:
1. **A priori geometric convergence:** $d(v_k, v^*) \le \gamma^k\, d(v_0, v^*)$ and $d(v_k, v^*) \le \frac{\gamma^k}{1 - \gamma}\, d(v_1, v_0)$.
2. **A posteriori stopping bound:** $d(v_k, v^*) \le \frac{\gamma}{1 - \gamma}\, d(v_k, v_{k-1})$ for all $k \ge 1$.

*Proof (sketch of (2)).* By the triangle inequality and repeated contraction, for any $m \ge 1$,
$$d(v_k, v_{k+m}) \le \sum_{j=0}^{m-1} d(v_{k+j}, v_{k+j+1}) \le \sum_{j=0}^{m-1} \gamma^{j+1} d(v_k, v_{k-1}) \le \frac{\gamma}{1 - \gamma} d(v_k, v_{k-1}).$$
Hence $\{v_k\}$ is Cauchy in the complete space $\mathcal{X}$ and converges to some $v^* \in \mathcal{X}$. By continuity of $\mathcal{T}$, $\mathcal{T} v^* = \lim_{k\to\infty} \mathcal{T} v_k = \lim_{k\to\infty} v_{k+1} = v^*$. Uniqueness follows because if $\mathcal{T} u^* = u^*$ and $\mathcal{T} v^* = v^*$, then $d(u^*, v^*) = d(\mathcal{T} u^*, \mathcal{T} v^*) \le \gamma\, d(u^*, v^*)$ with $\gamma < 1$, forcing $d(u^*, v^*) = 0$. Taking $m \to \infty$ yields (2). $\square$

In tabular RL with finite state space $|\mathcal{S}| = S$, we equip $\mathbb{R}^S$ with the **supremum ($\ell_\infty$) norm**
$$\|\mathbf{u} - \mathbf{v}\|_\infty = \max_{s \in \mathcal{S}} |u(s) - v(s)|,$$
under which $(\mathbb{R}^S, \|\cdot\|_\infty)$ is complete. Both Bellman operators $\mathcal{T}^\pi$ and $\mathcal{T}^*$ will be shown to be $\gamma$-contractions in $\|\cdot\|_\infty$ (§21.1.4).

### 2. Conditional Expectations, Tower Property & Markov Factorization

From Chapter 02 (`M02`), for any integrable random variable $Y$ and random variables $X, Z$ on the same probability space, the **Law of Total Expectation (Tower Property)** states
$$\mathbb{E}\!\left[\mathbb{E}[Y \mid X, Z] \mid X\right] = \mathbb{E}[Y \mid X].$$
For a discrete state transition $S_{t+1} \sim P(\cdot \mid S_t, A_t)$ and stochastic policy $A_t \sim \pi(\cdot \mid S_t)$, applying the Tower Property recursively unwinds infinite-horizon expected returns into one-step Bellman equations:
$$\mathbb{E}_\pi[G_t \mid S_t = s] = \mathbb{E}_\pi\!\left[r_{t+1} + \gamma\, \mathbb{E}_\pi[G_{t+1} \mid S_{t+1}, S_t, A_t] \,\middle|\, S_t = s\right] = \mathbb{E}_\pi\!\left[r_{t+1} + \gamma\, V^\pi(S_{t+1}) \,\middle|\, S_t = s\right],$$
where the Markov property drops the conditioning on $(S_t, A_t)$ inside the inner expectation once $S_{t+1}$ is known.

### 3. Robbins–Monro Stochastic Approximation & Semi-Gradient Updates

Suppose we seek the root $v^*$ of an unknown expectation $g(v) = \mathbb{E}[Y \mid \cdot] - v = 0$ using noisy i.i.d. observations $Y_k = \mathbb{E}[Y] + \xi_k$ with $\mathbb{E}[\xi_k] = 0$ and bounded variance. The incremental stochastic approximation update
$$v_{k+1} = v_k + \alpha_k (Y_k - v_k) = (1 - \alpha_k) v_k + \alpha_k Y_k$$
converges almost surely to $v^*$ (Robbins–Monro, 1951; see also `M13`) provided the positive step sizes $\{\alpha_k\}$ satisfy
$$\sum_{k=0}^{\infty} \alpha_k = \infty \qquad \text{and} \qquad \sum_{k=0}^{\infty} \alpha_k^2 < \infty.$$
The first condition guarantees that initial estimation errors can always be overcome regardless of how far $v_0$ starts from $v^*$; the second ensures that random noise fluctuations eventually vanish (e.g., $\alpha_k = 1/(k+1)$ satisfies both, whereas a constant $\alpha_k = \alpha > 0$ fails the second condition and tracks non-stationary distributions with persistent variance proportional to $\alpha$).

For parametric value approximation $Q_{\boldsymbol{\theta}}(s, a)$ trained against a **bootstrapped target** $y_t = r_{t+1} + \gamma \max_{a'} Q_{\boldsymbol{\theta}}(s_{t+1}, a')$, treating $y_t$ as a constant (via a stop-gradient) yields a **semi-gradient** update:
$$\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k + \eta_k \bigl(y_t - Q_{\boldsymbol{\theta}_k}(s_t, a_t)\bigr) \nabla_{\boldsymbol{\theta}} Q_{\boldsymbol{\theta}_k}(s_t, a_t).$$
This is *not* the true gradient of $\frac{1}{2}\mathbb{E}[(y_t - Q_{\boldsymbol{\theta}}(s_t, a_t))^2]$ because it drops the derivative $\nabla_{\boldsymbol{\theta}} y_t$. In tabular RL it reduces identically to standard Q-learning; with nonlinear function approximation it can diverge without stabilization (§21.3.1).

### 4. Itô SDEs & Euler–Maruyama Discretisation

In **§21.4.5**, continuous-time evidence accumulation is modeled by a **drift-diffusion stochastic differential equation (SDE)** driven by a standard Wiener process (Brownian motion) $W_t$:
$$dX_t = \mu_{\mathrm{d}}\,dt + \sigma_{\mathrm{d}}\,dW_t,$$
where $\mu_{\mathrm{d}} \in \mathbb{R}$ is the constant drift rate and $\sigma_{\mathrm{d}} > 0$ is the diffusion coefficient. Recall the fundamental Wiener increment property: over any interval $[t, t + \Delta t]$ with $\Delta t > 0$,
$$\Delta W_t = W_{t+\Delta t} - W_t \sim \mathcal{N}(0, \Delta t) \stackrel{d}{=} \sqrt{\Delta t}\,\varepsilon_t, \qquad \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$
Substituting into the integral form produces the **Euler–Maruyama discretisation**:
$$X_{t+\Delta t} = X_t + \mu_{\mathrm{d}}\,\Delta t + \sigma_{\mathrm{d}}\sqrt{\Delta t}\,\varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, 1).$$
Notice the critical scaling: deterministic drift scales as **$\Delta t$**, whereas stochastic diffusion standard deviation scales as **$\sqrt{\Delta t}$** so that total variance over any fixed macroscopic time $T = K\Delta t$ stays invariant: $\mathrm{Var}[X_T - X_0] = K (\sigma_{\mathrm{d}}^2 \Delta t) = \sigma_{\mathrm{d}}^2 T$.

### Worked Example 21.0 — Return Bounds, Tower Property & Euler–Maruyama Step

1. **Discounted return bound.** Suppose $|r_t| \le R_{\max} = 2$ and $\gamma = 0.9$. Then:
   $$|G_t| \le \frac{2}{1 - 0.9} = 20.0, \qquad \text{truncation tail after } T = 10 \text{ steps} \le \frac{2 \times 0.9^{10}}{1 - 0.9} = \frac{2 \times 0.34867844}{0.1} = 6.973569.$$
   Check: the first 10 terms sum to $\frac{2(1 - 0.9^{10})}{0.1} = 13.026431$, and $13.026431 + 6.973569 = 20.000000$.
2. **Two-step Tower property.** From $s_0$, the agent receives $r_1 = 1$ and moves to $s_{1A}$ with probability $0.7$, or receives $r_1 = 2$ and moves to $s_{1B}$ with probability $0.3$. From $s_{1A}$, terminal reward $r_2$ is $10$ (prob $0.5$) or $4$ (prob $0.5$). From $s_{1B}$, $r_2$ is $20$ (prob $0.2$) or $0$ (prob $0.8$). With $\gamma = 0.9$:
   - Conditional next-state values: $\mathbb{E}[r_2 \mid s_{1A}] = 0.5(10) + 0.5(4) = 7.0$ and $\mathbb{E}[r_2 \mid s_{1B}] = 0.2(20) + 0.8(0) = 4.0$.
   - Via Tower property: $\mathbb{E}[r_1 + \gamma r_2 \mid s_0] = 0.7(1 + 0.9 \times 7.0) + 0.3(2 + 0.9 \times 4.0) = 0.7(7.3) + 0.3(5.6) = 5.11 + 1.68 = \mathbf{6.79}$.
   - Direct sum over all 4 leaves: $0.35(10.0) + 0.35(4.6) + 0.06(20.0) + 0.24(2.0) = 3.50 + 1.61 + 1.20 + 0.48 = \mathbf{6.79}$. Exact agreement.
3. **Euler–Maruyama DDM increment.** For $\mu_{\mathrm{d}} = 0.4$, $\sigma_{\mathrm{d}} = 1.0$, and $\Delta t = 0.01$:
   $$\mathbb{E}[\Delta X_t] = \mu_{\mathrm{d}}\Delta t = \mathbf{0.004}, \qquad \mathrm{Var}[\Delta X_t] = \sigma_{\mathrm{d}}^2 \Delta t = \mathbf{0.01}, \qquad \mathrm{Std}[\Delta X_t] = \sigma_{\mathrm{d}}\sqrt{\Delta t} = \mathbf{0.10}.$$
   A 50,000-sample pure-Python Monte Carlo check produces empirical mean $0.004089$ and variance $0.010022$. Over a single 10 ms bin, stochastic noise ($0.10$) is **25× larger** than the signal drift ($0.004$); only temporal integration over many bins extracts the signal.

---

## `21.1` MDPs, Bellman Expectation & Optimality Equations, Policy/Value Iteration & GPI

### 1. Formal Markov Decision Process & Task Taxonomy

A finite **Markov Decision Process (MDP)** is a 5-tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ specifying:
- A finite state space $\mathcal{S}$ of size $S = |\mathcal{S}|$ and a finite action space $\mathcal{A}$ of size $A = |\mathcal{A}|$ (or measurable continuous spaces $\mathcal{S} \subseteq \mathbb{R}^{n_s}, \mathcal{A} \subseteq \mathbb{R}^{n_a}$ in §21.3).
- A **joint transition-reward kernel** $p(s', r \mid s, a) = P(S_{t+1} = s', R_{t+1} = r \mid S_t = s, A_t = a)$ satisfying the **Markov property**:
  $$p(s_{t+1}, r_{t+1} \mid s_{0:t}, a_{0:t}, r_{1:t}) = p(s_{t+1}, r_{t+1} \mid s_t, a_t).$$
- Marginal **state-transition probabilities** $P(s' \mid s, a) = \sum_{r \in \mathcal{R}} p(s', r \mid s, a)$ (note: when $\mathcal{R}$ is continuous, sums are replaced by integrals).
- **Expected rewards**:
  $$r(s, a) \triangleq \mathbb{E}[r_{t+1} \mid S_t = s, A_t = a] = \sum_{s' \in \mathcal{S}} \sum_{r \in \mathcal{R}} r\, p(s', r \mid s, a),$$
  $$r(s, a, s') \triangleq \mathbb{E}[r_{t+1} \mid S_t = s, A_t = a, S_{t+1} = s'] = \sum_{r \in \mathcal{R}} r\, p(r \mid s, a, s') = \frac{\sum_{r \in \mathcal{R}} r\, p(s', r \mid s, a)}{P(s' \mid s, a)},$$
  for $P(s' \mid s, a) > 0$. *(This restores the missing factor $r$ inside the first sum of `MLMI7` Cell 3.)*
- A **discount factor** $\gamma \in [0, 1]$ balancing immediate versus future rewards.

Two task structures arise:
- **Episodic tasks:** Interaction splits into independent episodes terminating in a **stopping (absorbing) set** $\mathcal{X}_s \subset \mathcal{S}$ (`4F3` Ch. 3) at a random finite horizon $T < \infty$, where every state $s \in \mathcal{X}_s$ transitions only to itself with zero reward ($r = 0$, $V^\pi(s) = Q^\pi(s, a) = 0$). Here $\gamma = 1$ is admissible because termination guarantees finite return $G_t = \sum_{k=0}^{T-t-1} r_{t+k+1}$.
- **Continuing tasks:** Interaction continues indefinitely ($T = \infty$), requiring $\gamma \in [0, 1)$ so the geometric return $G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$ remains bounded.

A (stationary) **policy** $\pi$ maps each state to a probability distribution over actions, $\pi(a \mid s) = P(A_t = a \mid S_t = s)$ with $\sum_{a \in \mathcal{A}} \pi(a \mid s) = 1$.

### 2. Probabilistic RL Joint Factorization & Open-Loop vs. Closed-Loop Control

Viewing RL as sequential probabilistic inference (`l48-mlpw-08.pdf`, slides 32–34), an episode trajectory $\tau = (s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_T)$ generated under dynamics model $f$, policy $\pi$, discount $\gamma$, and parameters $\boldsymbol{\theta}$ obeys the Markov joint factorization
$$p(s_{1:T}, a_{0:T-1}, r_{1:T}, f, \pi, \gamma, \boldsymbol{\theta} \mid s_0) = p(f, \pi, \gamma, \boldsymbol{\theta}) \prod_{t=0}^{T-1} p(r_{t+1} \mid s_{t+1}, s_t, a_t, \boldsymbol{\theta})\, p(s_{t+1} \mid s_t, a_t, f)\, \pi(a_t \mid s_t).$$
- **Model-based RL** explicitly infers posterior uncertainty over the dynamics $p(s_{t+1} \mid s_t, a_t, f)$ (and optionally reward model) and uses planning to optimize $\pi$.
- **Model-free RL** avoids learning $p(s_{t+1} \mid s_t, a_t, f)$ explicitly, instead estimating value functions directly from sampled trajectories.

A foundational distinction highlighted in `4G3` §1.2 is **open-loop** versus **closed-loop** sequential decision making. Consider a 2-step decision problem from $s_0$ with stochastic next state $s_1 \sim P(\cdot \mid s_0, a_0)$:
- **Open-loop control** commits to the entire action sequence $(a_0, a_1)$ *before* observing $s_1$:
  $$V_0^{\mathrm{OL}}(s_0) = \max_{a_0 \in \mathcal{A}} \max_{a_1 \in \mathcal{A}} \left[ r(s_0, a_0) + \gamma \sum_{s_1 \in \mathcal{S}} P(s_1 \mid s_0, a_0)\, r(s_1, a_1) \right].$$
- **Closed-loop (feedback) control** observes the realized state $s_1$ *before* choosing $a_1$:
  $$V_0^{\mathrm{CL}}(s_0) = \max_{a_0 \in \mathcal{A}} \left[ r(s_0, a_0) + \gamma \sum_{s_1 \in \mathcal{S}} P(s_1 \mid s_0, a_0) \max_{a_1 \in \mathcal{A}} r(s_1, a_1) \right].$$

**Proposition 21.2 (Value of Feedback Information).** For every finite MDP, $V_0^{\mathrm{CL}}(s_0) \ge V_0^{\mathrm{OL}}(s_0)$.

*Proof.* Because $f(\mathbf{z}) = \max_j z_j$ is convex, Jensen's inequality gives, for every fixed $a_0$,
$$\max_{a_1} \mathbb{E}_{s_1 \mid s_0, a_0}\!\left[r(s_1, a_1)\right] \le \mathbb{E}_{s_1 \mid s_0, a_0}\!\left[\max_{a_1} r(s_1, a_1)\right].$$
Adding $r(s_0, a_0)$, multiplying by $\gamma \ge 0$, and taking $\max_{a_0}$ on both sides gives $V_0^{\mathrm{OL}}(s_0) \le V_0^{\mathrm{CL}}(s_0)$. Equality holds only if there is a single action $a_1^*$ optimal across all reachable states $s_1$. $\square$

### 3. Value Functions & Bellman Expectation Equations

For any fixed policy $\pi$, the **state-value function** $V^\pi(s)$ and **action-value function** $Q^\pi(s, a)$ are defined as
$$V^\pi(s) \triangleq \mathbb{E}_\pi[G_t \mid S_t = s], \qquad Q^\pi(s, a) \triangleq \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a].$$
Using $G_t = r_{t+1} + \gamma G_{t+1}$ and the Tower Property:
$$\begin{aligned}
V^\pi(s) &= \mathbb{E}_\pi\!\left[r_{t+1} + \gamma G_{t+1} \,\middle|\, S_t = s\right] \\
&= \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} \sum_{r \in \mathcal{R}} p(s', r \mid s, a) \Bigl(r + \gamma\,\mathbb{E}_\pi[G_{t+1} \mid S_{t+1} = s']\Bigr) \\
&= \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V^\pi(s')\right].
\end{aligned}$$
Similarly, conditioning on the initial action $A_t = a$ removes the outer sum over $a$, and expanding $V^\pi(s') = \sum_{a'} \pi(a' \mid s') Q^\pi(s', a')$ yields:
$$\begin{aligned}
Q^\pi(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V^\pi(s') \\
&= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \sum_{a' \in \mathcal{A}} \pi(a' \mid s')\, Q^\pi(s', a').
\end{aligned}$$
These two identities are the **Bellman Expectation Equations**, linked directly by $V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a)$.

**Vector-Matrix Closed Form.** Stack the state values into $\mathbf{v}^\pi \in \mathbb{R}^S$, define the policy-induced expected reward vector $r^\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$ ($\mathbf{r}^\pi \in \mathbb{R}^S$), and define the row-stochastic transition matrix $(\mathbf{P}^\pi)_{s, s'} = \sum_a \pi(a \mid s)\, P(s' \mid s, a)$ ($\mathbf{P}^\pi \in \mathbb{R}^{S \times S}$). The Bellman expectation equation becomes a linear system:
$$\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma \mathbf{P}^\pi \mathbf{v}^\pi \iff (\mathbf{I}_S - \gamma \mathbf{P}^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi.$$

**Invertibility Proof.** Because $\mathbf{P}^\pi$ is row-stochastic (nonnegative entries, every row sums to 1), its induced $\ell_\infty$ operator norm is $\|\mathbf{P}^\pi\|_\infty = \max_s \sum_{s'} |(\mathbf{P}^\pi)_{s, s'}| = 1$. Therefore, for any $\gamma \in [0, 1)$, every eigenvalue $\lambda$ of $\gamma \mathbf{P}^\pi$ satisfies $|\lambda| \le \|\gamma \mathbf{P}^\pi\|_\infty = \gamma < 1$, so the spectral radius obeys $\rho(\gamma \mathbf{P}^\pi) \le \gamma < 1$. Consequently, $\mathbf{I}_S - \gamma \mathbf{P}^\pi$ is strictly invertible and its inverse expands as a convergent Neumann series:
$$\mathbf{v}^\pi = (\mathbf{I}_S - \gamma \mathbf{P}^\pi)^{-1} \mathbf{r}^\pi = \sum_{k=0}^{\infty} (\gamma \mathbf{P}^\pi)^k \mathbf{r}^\pi.$$
Direct inversion costs $\mathcal{O}(S^3)$, which is exact for small MDPs ($S \lesssim 10^3$) and motivates iterative DP for larger state spaces.

### 4. Bellman Optimality Equations & $\gamma$-Contraction Proof

Define the **optimal value functions**
$$V^*(s) \triangleq \max_{\pi} V^\pi(s), \qquad Q^*(s, a) \triangleq \max_{\pi} Q^\pi(s, a).$$
Under an optimal policy $\pi^*$, the value of a state must equal the expected return for the single best action from that state, yielding the nonlinear **Bellman Optimality Equations**:
$$V^*(s) = \max_{a \in \mathcal{A}} \left[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V^*(s') \right],$$
$$Q^*(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q^*(s', a').$$
Notice the crucial practical advantage of $Q^*$: recovering an optimal deterministic policy from $V^*$ requires one-step lookahead using the model $(P, r)$, whereas recovering $\pi^*$ from $Q^*$ requires **no model at all**:
$$\pi^*(s) \in \arg\max_{a \in \mathcal{A}} Q^*(s, a).$$

Define the **Bellman expectation operator** $\mathcal{T}^\pi: \mathbb{R}^S \to \mathbb{R}^S$ and **Bellman optimality operator** $\mathcal{T}^*: \mathbb{R}^S \to \mathbb{R}^S$ componentwise by
$$(\mathcal{T}^\pi V)(s) \triangleq \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V(s')\right],$$
$$(\mathcal{T}^* V)(s) \triangleq \max_{a \in \mathcal{A}} \left[r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, V(s')\right].$$

**Theorem 21.3 (Bellman Contraction & Uniqueness).** For any finite MDP with $\gamma \in [0, 1)$, both $\mathcal{T}^\pi$ and $\mathcal{T}^*$ are **$\gamma$-contractions** on $(\mathbb{R}^S, \|\cdot\|_\infty)$. Consequently:
1. $V^\pi$ is the unique fixed point of $\mathcal{T}^\pi$, and $V^*$ is the unique fixed point of $\mathcal{T}^*$.
2. For any $V_0 \in \mathbb{R}^S$, iterating $V_{k+1} = \mathcal{T}^* V_k$ converges geometrically: $\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$.
3. (Identically, the action-value operator $(\mathcal{T}_Q^* Q)(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q(s', a')$ is a $\gamma$-contraction on $(\mathbb{R}^{S \times A}, \|\cdot\|_\infty)$ with unique fixed point $Q^*$.)

*Proof.* First recall the elementary inequality $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$ (since for every $a$, $f(a) = g(a) + (f(a) - g(a)) \le \max_b g(b) + \max_b |f(b) - g(b)|$; maximize over $a$ and swap $f, g$). Now take any $U, V \in \mathbb{R}^S$ and any state $s \in \mathcal{S}$:
$$\begin{aligned}
|(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)|
&\le \max_{a \in \mathcal{A}} \left| \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\,\bigl(U(s') - V(s')\bigr) \right| \\
&\le \gamma \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, |U(s') - V(s')| \\
&\le \gamma \max_{a \in \mathcal{A}} \underbrace{\left(\sum_{s' \in \mathcal{S}} P(s' \mid s, a)\right)}_{= 1} \|U - V\|_\infty = \gamma\,\|U - V\|_\infty.
\end{aligned}$$
Taking $\max_{s \in \mathcal{S}}$ on the left gives $\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$. The proof for $\mathcal{T}^\pi$ is identical, replacing $\max_a$ with $\sum_a \pi(a \mid s)$ (which also sums to 1). Uniqueness and geometric convergence follow immediately from Banach's Fixed-Point Theorem (Theorem 21.1). $\square$

### 5. Policy Improvement, Policy Iteration, Value Iteration & GPI

**Theorem 21.4 (Policy Improvement Theorem).** Let $\pi$ and $\pi'$ be any pair of deterministic policies such that
$$Q^\pi(s, \pi'(s)) \ge V^\pi(s) \qquad \forall\, s \in \mathcal{S}.$$
Then $V^{\pi'}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$. Moreover, if the inequality is strict at least at one state $s_0$, then $V^{\pi'}(s_0) > V^\pi(s_0)$.

*Proof (Telescoping Expansion).* For every $s \in \mathcal{S}$, by hypothesis and the Bellman expectation definition of $Q^\pi$:
$$\begin{aligned}
V^\pi(s) &\le Q^\pi(s, \pi'(s)) = \mathbb{E}_{\pi'}\!\left[r_{t+1} + \gamma\, V^\pi(S_{t+1}) \,\middle|\, S_t = s\right] \\
&\le \mathbb{E}_{\pi'}\!\left[r_{t+1} + \gamma\, Q^\pi(S_{t+1}, \pi'(S_{t+1})) \,\middle|\, S_t = s\right] \\
&= \mathbb{E}_{\pi'}\!\left[r_{t+1} + \gamma\, r_{t+2} + \gamma^2 V^\pi(S_{t+2}) \,\middle|\, S_t = s\right] \\
&\;\;\vdots \\
&\le \mathbb{E}_{\pi'}\!\left[\sum_{k=0}^{n-1} \gamma^k r_{t+k+1} + \gamma^n V^\pi(S_{t+n}) \,\middle|\, S_t = s\right].
\end{aligned}$$
Since $V^\pi$ is uniformly bounded ($|V^\pi(s')| \le R_{\max}/(1-\gamma)$) and $\gamma \in [0, 1)$, $\gamma^n V^\pi(S_{t+n}) \to 0$ as $n \to \infty$, yielding $V^\pi(s) \le \mathbb{E}_{\pi'}[G_t \mid S_t = s] = V^{\pi'}(s)$. If $Q^\pi(s_0, \pi'(s_0)) > V^\pi(s_0)$, the very first inequality is already strict, so $V^{\pi'}(s_0) > V^\pi(s_0)$. $\square$

Choosing the **greedy policy** $\pi'(s) = \arg\max_{a \in \mathcal{A}} Q^\pi(s, a)$ satisfies $Q^\pi(s, \pi'(s)) = \max_a Q^\pi(s, a) \ge \sum_a \pi(a \mid s) Q^\pi(s, a) = V^\pi(s)$ everywhere. This drives the two canonical dynamic programming algorithms (transcribed cleanly from `MLMI7` `image03.png` and `image04.png`, which were image-trapped in the source notebook):

**Algorithm 21.1 — Policy Iteration (`MLMI7` `image03.png`):**
1. Initialize $V(s) \in \mathbb{R}$ and deterministic policy $\pi(s) \in \mathcal{A}$ arbitrarily for all $s \in \mathcal{S}$; pick tolerance $\theta_{\mathrm{tol}} > 0$.
2. **Repeat:**
   - *(Policy Evaluation):* Repeat $\Delta \leftarrow 0$; for each $s \in \mathcal{S}$: $v \leftarrow V(s)$; $V(s) \leftarrow \sum_a \pi(a \mid s)\sum_{s',r} p(s',r \mid s,a)(r + \gamma V(s'))$; $\Delta \leftarrow \max(\Delta, |v - V(s)|)$; until $\Delta < \theta_{\mathrm{tol}}$ (or solve $(\mathbf{I}_S - \gamma \mathbf{P}^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi$ directly).
   - *(Policy Improvement):* `policy_stable <- True`; for each $s \in \mathcal{S}$: $a_{\mathrm{old}} \leftarrow \pi(s)$; $\pi(s) \leftarrow \arg\max_{a \in \mathcal{A}} \sum_{s',r} p(s',r \mid s,a)(r + \gamma V(s'))$; if $a_{\mathrm{old}} \ne \pi(s)$, set `policy_stable <- False`. *(Note: fixes `MLMI7` Cell 6 typo $\sum_{s,r} \to \sum_{s',r}$.)*
3. **Until** `policy_stable` is `True`. Return $(V, \pi)$.

Because a finite MDP has only $A^S$ deterministic policies and each non-terminal iteration strictly improves at least one state value (Theorem 21.4), Policy Iteration terminates in **finitely many iterations** at the exact optimal pair $(V^*, \pi^*)$ — satisfying both $V^{\pi} = \mathcal{T}^\pi V^\pi$ and $\pi$ greedy w.r.t. $V^\pi$, hence $V^\pi = \mathcal{T}^* V^\pi$.

**Algorithm 21.2 — Value Iteration (`MLMI7` `image04.png`):**
1. Initialize $V_0(s)$ arbitrarily for all $s \in \mathcal{S}$ (with $V_0(s) = 0$ for terminal $s$); pick tolerance $\theta_{\mathrm{tol}} > 0$.
2. **Repeat** for $k = 0, 1, 2, \dots$:
   - For each $s \in \mathcal{S}$: $V_{k+1}(s) \leftarrow \max_{a \in \mathcal{A}} \sum_{s',r} p(s',r \mid s,a)\bigl(r + \gamma V_k(s')\bigr)$.
3. **Until** $\|V_{k+1} - V_k\|_\infty < \theta_{\mathrm{tol}}$ (guaranteeing $\|V_{k+1} - V^*\|_\infty \le \frac{\gamma}{1-\gamma}\,\theta_{\mathrm{tol}}$ by Theorem 21.1).
4. Extract greedy policy $\pi(s) \leftarrow \arg\max_{a \in \mathcal{A}} \sum_{s',r} p(s',r \mid s,a)(r + \gamma V_{k+1}(s'))$.

**Generalised Policy Iteration (GPI).** Policy Iteration runs evaluation to exact convergence before one improvement sweep; Value Iteration truncates evaluation to a *single* sweep (fusing evaluation and improvement into $\mathcal{T}^*$). **GPI** (`4G3` §1.3, `4F3` Ch. 3) refers to *any* interaction between the two competing yet cooperating processes: making $V$ consistent with $\pi$ (evaluation) and making $\pi$ greedy with respect to $V$ (improvement). Whenever both stabilize simultaneously, $V$ satisfies the Bellman expectation equation for $\pi$ and $\pi$ is greedy for $V$, forcing $V = V^*$ and $\pi = \pi^*$.

### Worked Example 21.1 — 3-State MDP: Policy Iteration, Value Iteration & Open- vs. Closed-Loop Gap

Consider a continuing 3-state MDP ($\mathcal{S} = \{s_0, s_1, s_2\}$, $\mathcal{A} = \{a_0, a_1\}$, $\gamma = 0.8$):

| $(s, a)$ | Transitions $P(s' \mid s, a)$ | Expected reward $r(s, a)$ |
|---|---|---|
| $(s_0, a_0)$ | $0.8 \to s_1,\; 0.2 \to s_0$ | $1.0$ |
| $(s_0, a_1)$ | $0.5 \to s_2,\; 0.5 \to s_0$ | $0.0$ |
| $(s_1, a_0)$ | $0.6 \to s_2,\; 0.4 \to s_1$ | $2.0$ |
| $(s_1, a_1)$ | $0.9 \to s_0,\; 0.1 \to s_2$ | $3.0$ |
| $(s_2, a_0)$ | $0.7 \to s_2,\; 0.3 \to s_0$ | $4.0$ |
| $(s_2, a_1)$ | $0.5 \to s_1,\; 0.5 \to s_0$ | $1.0$ |

1. **Policy Iteration starting from suboptimal $\pi_0 = (a_1, a_1, a_1)$.**
   - *Eval $\pi_0$:* Solve $(\mathbf{I}_3 - 0.8\mathbf{P}^{\pi_0})\mathbf{v}^{\pi_0} = (0, 3, 1)^\top$:
     $$\begin{bmatrix} 0.60 & 0 & -0.40 \\ -0.72 & 1.00 & -0.08 \\ -0.40 & -0.40 & 1.00 \end{bmatrix} \mathbf{v}^{\pi_0} = \begin{bmatrix} 0 \\ 3 \\ 1 \end{bmatrix} \implies \mathbf{v}^{\pi_0} = \begin{bmatrix} 2.879581 \\ 5.418848 \\ 4.319372 \end{bmatrix}.$$
   - *Action values $Q^{\pi_0}(s, a)$:*
     - $Q^{\pi_0}(s_0, a_0) = 1.0 + 0.8(0.8 \times 5.418848 + 0.2 \times 2.879581) = 4.928796 > 2.879581 = Q^{\pi_0}(s_0, a_1) \implies a_0$.
     - $Q^{\pi_0}(s_1, a_0) = 2.0 + 0.8(0.6 \times 4.319372 + 0.4 \times 5.418848) = 5.807330 > 5.418848 = Q^{\pi_0}(s_1, a_1) \implies a_0$.
     - $Q^{\pi_0}(s_2, a_0) = 4.0 + 0.8(0.7 \times 4.319372 + 0.3 \times 2.879581) = 7.109948 > 4.319372 = Q^{\pi_0}(s_2, a_1) \implies a_0$.
   - *Improve:* $\pi_1 = (a_0, a_0, a_0)$ strictly improves every state.
   - *Eval $\pi_1$:* Solving $(\mathbf{I}_3 - 0.8\mathbf{P}^{\pi_1})\mathbf{v}^{\pi_1} = (1, 2, 4)^\top$ gives
     $$\mathbf{v}^{\pi_1} = \begin{bmatrix} 11.774775 \\ 13.891892 \\ 15.513514 \end{bmatrix}.$$
   - *Action values $Q^{\pi_1}(s, a)$:*
     $Q^{\pi_1}(s_0, a_0) = 11.774775 > 10.915315 = Q^{\pi_1}(s_0, a_1)$;
     $Q^{\pi_1}(s_1, a_0) = 13.891892 > 12.718919 = Q^{\pi_1}(s_1, a_1)$;
     $Q^{\pi_1}(s_2, a_0) = 15.513514 > 11.266667 = Q^{\pi_1}(s_2, a_1)$.
   - *Converged:* $\pi_2 = \pi_1 = \pi^* = (a_0, a_0, a_0)$, $\mathbf{v}^* = (11.774775, 13.891892, 15.513514)^\top$, with Bellman optimality residual $\|\mathcal{T}^* \mathbf{v}^* - \mathbf{v}^*\|_\infty = 1.78 \times 10^{-15}$.

2. **Value Iteration from $\mathbf{v}_0 = (0, 0, 0)^\top$.** Using $\frac{\gamma}{1 - \gamma} = \frac{0.8}{0.2} = 4.0$:

| $k$ | $V_k(s_0)$ | $V_k(s_1)$ | $V_k(s_2)$ | $\|V_k - V_{k-1}\|_\infty$ | Bound $4\|V_k - V_{k-1}\|_\infty$ | True $\|V_k - V^*\|_\infty$ |
|---:|---:|---:|---:|---:|---:|---:|
| $1$ | $1.000000$ | $3.000000$ | $4.000000$ | $4.000000$ | $16.000000$ | $11.513514$ |
| $2$ | $3.080000$ | $4.880000$ | $6.480000$ | $2.480000$ | $9.920000$ | $9.033514$ |
| $3$ | $4.616000$ | $6.672000$ | $8.368000$ | $1.888000$ | $7.552000$ | $7.219892$ |
| $4$ | $6.008640$ | $8.151680$ | $9.793920$ | $1.479680$ | $5.918720$ | $5.766135$ |

   Every single iterate strictly obeys $\|V_k - V^*\|_\infty \le 4\|V_k - V_{k-1}\|_\infty$. Notice also that at $k = 1$, $V_1(s_1) = 3.0$ temporarily prefers $a_1$ (myopic reward $3.0 > 2.0$), before future-state value propagation flips $s_1$ to $a_0$ at $k = 2$.

3. **Open-loop vs. closed-loop strict gap (`4G3` §1.2).** From $s_0$ ($\gamma = 1$): choosing $a_0 = 0$ gives $r_1 = 0$ and lands in $s_{1A}$ (prob $0.5$) or $s_{1B}$ (prob $0.5$); choosing $a_0 = 1$ gives $r_1 = 5$ and terminates ($r_2 = 0$). In $s_{1A}$, $a_1 = 0$ yields $+10$ and $a_1 = 1$ yields $-2$; in $s_{1B}$, the rewards are reversed ($a_1 = 0 \to -2$, $a_1 = 1 \to +10$).
   - **Open-loop** must fix $a_1$ before seeing $s_1$: choosing $a_0 = 0$ yields $\max(0.5(10)+0.5(-2), 0.5(-2)+0.5(10)) = \mathbf{4.00} < 5.00$, so open-loop selects $a_0 = 1$ for total value **$5.00$**.
   - **Closed-loop** observes $s_1$ and picks the matching optimal $a_1$: choosing $a_0 = 0$ yields $0.5\max(10,-2) + 0.5\max(-2,10) = \mathbf{10.00} > 5.00$, so closed-loop selects $a_0 = 0$ for total value **$10.00$**.
   - The **value of feedback information** is strictly $10.00 - 5.00 = \mathbf{5.00}$.

---

## `21.2` Model-Free RL: Monte Carlo, TD(0), SARSA, Q-Learning, Expected SARSA, Dyna-Q & Prioritised Sweeping

When the transition kernel $P(s' \mid s, a)$ and reward function $r(s, a)$ are unknown, we learn value functions directly from sampled experience trajectories $(s_0, a_0, r_1, s_1, a_1, r_2, \dots)$.

### 1. Monte Carlo Prediction & On-Policy $\varepsilon$-Greedy Control

**Monte Carlo (MC) Prediction** estimates $V^\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$ from complete episodic returns $G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k+1}$ (`MLMI7` `image05.png`):
- **First-visit MC** averages $G_t$ only over the *first* time $s$ is visited in each episode. Because episodes are i.i.d., each sample return is an unbiased, independent draw with mean $V^\pi(s)$ and standard error falling as $\mathcal{O}(n^{-1/2})$ (variance decreases as $1/n$).
- **Every-visit MC** averages $G_t$ over *all* visits to $s$ in an episode (slightly correlated within an episode, still consistent).
- **Algorithm 21.3 — MC Prediction (`MLMI7` `image05.png`):** Initialize $V(s)$ arbitrarily, `Returns(s) <- []`; repeatedly generate an episode under $\pi$, compute $G_t$ backwards via $G \leftarrow \gamma G + r_{t+1}$, append $G$ to `Returns(s_t)` (checking first-visit if desired), and update $V(s_t) \leftarrow \mathrm{mean}(\text{Returns}(s_t))$ — or incrementally $V(s_t) \leftarrow V(s_t) + \frac{1}{N(s_t)}(G_t - V(s_t))$.

Without a model, $V$ alone cannot select greedy actions, so **MC Control** estimates $Q^\pi(s, a)$. To guarantee ongoing exploration without exploring-starts, **on-policy $\varepsilon$-greedy MC control** (`MLMI7` `image06.png`) updates a policy $\pi$ that is $\varepsilon$-soft:
$$\pi(a \mid s) = \begin{cases} 1 - \varepsilon + \dfrac{\varepsilon}{A}, & a = \arg\max_{a'} Q(s, a'), \\[6pt] \dfrac{\varepsilon}{A}, & \text{otherwise.} \end{cases}$$

**Proposition 21.5 ($\varepsilon$-Soft Policy Improvement).** For any $\varepsilon$-soft policy $\pi$, the $\varepsilon$-greedy policy $\pi'$ with respect to $Q^\pi$ satisfies $V^{\pi'}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$.

*Proof.* At any state $s$, since $\pi(a \mid s) \ge \varepsilon / A$ for all $a \in \mathcal{A}$ and $\sum_a (\pi(a \mid s) - \varepsilon / A) = 1 - \varepsilon$:
$$\begin{aligned}
\sum_{a \in \mathcal{A}} \pi'(a \mid s)\, Q^\pi(s, a)
&= \frac{\varepsilon}{A} \sum_{a \in \mathcal{A}} Q^\pi(s, a) + (1 - \varepsilon) \max_{a \in \mathcal{A}} Q^\pi(s, a) \\
&\ge \frac{\varepsilon}{A} \sum_{a \in \mathcal{A}} Q^\pi(s, a) + (1 - \varepsilon) \sum_{a \in \mathcal{A}} \frac{\pi(a \mid s) - \varepsilon / A}{1 - \varepsilon}\, Q^\pi(s, a) \\
&= \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a) = V^\pi(s).
\end{aligned}$$
By the stochastic version of the Policy Improvement Theorem (Theorem 21.4), $V^{\pi'}(s) \ge V^\pi(s)$. $\square$

*(Note: in `MLMI7` `image06.png`, Line 11 writes $\pi(s) = \arg\max_a Q(s, a)$ while Line 5 samples $\varepsilon$-greedily; writing the explicit $\varepsilon$-greedy policy $\pi(a \mid s)$ above eliminates the ambiguity.)*

### 2. Off-Policy Monte Carlo Control (Weighted Importance Sampling)

In **off-policy learning**, the **behaviour policy** $\mu(a \mid s)$ generates episodes while we evaluate or optimize a different **target policy** $\pi(a \mid s)$ (typically greedy with respect to $Q$). Unbiasedness requires the **coverage assumption**:
$$\pi(a \mid s) > 0 \implies \mu(a \mid s) > 0 \qquad \forall\, s \in \mathcal{S}, a \in \mathcal{A}.$$
Given an episode suffix $(A_t, S_{t+1}, A_{t+1}, \dots, S_T)$ starting after state-action pair $(S_t, A_t)$, the probability ratio of that suffix under $\pi$ versus $\mu$ cancels the unknown environment transitions $P(s_{k+1} \mid s_k, a_k)$ completely:
$$\rho_{t:T-1} = \frac{\prod_{k=t}^{T-1} \pi(A_k \mid S_k)\, P(S_{k+1} \mid S_k, A_k)}{\prod_{k=t}^{T-1} \mu(A_k \mid S_k)\, P(S_{k+1} \mid S_k, A_k)} = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{\mu(A_k \mid S_k)}.$$
When estimating $Q^\pi(S_t, A_t)$, $A_t$ is already conditioned upon, so the weight covers only $k = t+1, \dots, T-1$ (i.e. $W = \rho_{t+1:T-1}$, with empty product $W = 1$ at $t = T-1$). **Ordinary IS** divides by visit count $n$ (unbiased, potentially infinite variance); **Weighted IS** divides by the cumulative weight $C(s, a) = \sum_{i} W_i$ (biased for finite $n$ — shrinking to $0$ asymptotically — but dramatically lower, typically finite variance).

**Algorithm 21.4 — Off-Policy MC Control with Weighted IS (fixed from `MLMI7` `image07.png`):**
1. Initialize $Q(s, a)$ arbitrarily, $C(s, a) \leftarrow 0$ for all $(s, a)$, and $\pi(s) \leftarrow \arg\max_a Q(s, a)$ (deterministic greedy, breaking ties consistently).
2. **Repeat:**
   - Generate an episode $(s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T, s_T)$ using a soft behaviour policy $\mu(a \mid s) > 0$.
   - Set $G \leftarrow 0$, $W \leftarrow 1$.
   - **For** $t = T - 1, T - 2, \dots, 0$: *(fixes `image07.png` off-by-one `t = T`)*
     - $G \leftarrow \gamma G + r_{t+1}$
     - $C(s_t, a_t) \leftarrow C(s_t, a_t) + W$
     - $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \dfrac{W}{C(s_t, a_t)}\bigl(G - Q(s_t, a_t)\bigr)$
     - $\pi(s_t) \leftarrow \arg\max_a Q(s_t, a)$ *(fixes `image07.png` $\pi(s) \to \pi(s_t)$)*
     - **If** $a_t \ne \pi(s_t)$ **then break** *(since $\pi(a_t \mid s_t) = 0$ zeroes $W$ for all earlier $t' < t$; note $Q(s_t, a_t)$ IS still updated first because $W = \rho_{t+1:T-1}$ does not include factor $t$!)*
     - $W \leftarrow W \cdot \dfrac{1}{\mu(a_t \mid s_t)}$ *(fixes `image07.png` $\mu(a_t, s_t) \to \mu(a_t \mid s_t)$)*

*Limitation:* Because any single exploratory action zeroes $\rho$, off-policy MC learns strictly from the *greedy tail* of episodes — motivating bootstrapping TD methods that learn from every single step.

### 3. Temporal-Difference Prediction: TD(0)

**TD(0)** merges MC sampling (no environment model) with DP bootstrapping (updating from an existing estimate after a single transition):
$$V(s_t) \leftarrow V(s_t) + \alpha\,\delta_t, \qquad \delta_t \triangleq r_{t+1} + \gamma\, V(s_{t+1}) - V(s_t),$$
where $\alpha \in (0, 1]$ is the step size and $\delta_t$ is the **TD error** (with $V(s_{t+1}) = 0$ when $s_{t+1}$ is truly terminal).

| Property | Monte Carlo (MC) | TD(0) | Dynamic Programming (DP) |
|---|---|---|---|
| Requires model $(P, R)$? | No | No | Yes |
| Updates using full episode or 1 step? | Full episode ($G_t$) | 1 step ($r_{t+1} + \gamma V(s_{t+1})$) | Full expectation over all $(s', r)$ |
| Bootstraps from estimate? | No | Yes | Yes |
| Estimate bias (fixed $V$) | Unbiased ($\mathbb{E}[G_t] = V^\pi$) | Biased (while $V \ne V^\pi$) | Exact target given $V$ |
| Variance | Higher (sum of many random transitions) | Lower (1 random transition) | Zero (expectation) |
| Works in continuing tasks? | No | Yes | Yes |

Under Robbins–Monro step sizes ($\sum \alpha_t = \infty, \sum \alpha_t^2 < \infty$), TD(0) converges in probability/almost surely to the exact $V^\pi$ for any fixed policy $\pi$.

### 4. On-Policy & Off-Policy TD Control: SARSA, Q-Learning & Expected SARSA

All three tabular TD control algorithms share the same template $Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha\bigl(\hat{y}_t - Q(s_t, a_t)\bigr)$ with $Q(s_{\mathrm{term}}, \cdot) = 0$; they differ **solely** in their bootstrap target $\hat{y}_t$:

1. **SARSA (`MLMI7` `image08.png`) — On-Policy TD Control:**
   Uses the quintuple $(s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1})$, where $a_{t+1}$ is actually sampled from the current $\varepsilon$-greedy policy $\pi$:
   $$\hat{y}_t^{\mathrm{SARSA}} = r_{t+1} + \gamma\, Q(s_{t+1}, a_{t+1}).$$
   *Algorithm:* Initialize $Q$ with $Q(\mathrm{term}, \cdot) = 0$. Each episode: initialize $s$, choose $a$ $\varepsilon$-greedily; loop: take $a$, observe $(r, s')$, choose $a'$ $\varepsilon$-greedily, update $Q(s, a) \leftarrow Q(s, a) + \alpha(r + \gamma Q(s', a') - Q(s, a))$, set $s \leftarrow s', a \leftarrow a'$ until $s$ is terminal. Because it accounts for exploratory actions, SARSA learns the *safe* optimal $\varepsilon$-greedy policy (e.g., walking inland in Cliff Walking).

2. **Q-Learning (`MLMI7` `image09.png`, `4F3` Ch. 3) — Off-Policy TD Control:**
   Directly approximates $Q^*$ independently of the behaviour policy generating $(s_t, a_t, r_{t+1}, s_{t+1})$:
   $$\hat{y}_t^{\mathrm{Q}} = r_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a').$$
   *Algorithm:* Initialize $Q$ with $Q(\mathrm{term}, \cdot) = 0$. Each episode: initialize $s$; loop: choose $a$ $\varepsilon$-greedily, take $a$, observe $(r, s')$, update $Q(s, a) \leftarrow Q(s, a) + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$, set $s \leftarrow s'$ until $s$ is terminal. Provided every $(s, a)$ pair is visited infinitely often and $\alpha_t$ satisfies Robbins–Monro conditions, $Q \to Q^*$ with probability 1 (Watkins & Dayan, 1992).

   **Maximization Bias (Jensen's Inequality Proof).** Even when each entry $\hat{Q}(s', a)$ is an *unbiased* estimator of $Q^*(s', a)$ with zero-mean estimation noise $\xi_a$ ($\mathbb{E}[\hat{Q}(s', a)] = Q^*(s', a)$), the Q-learning target is systematically **positively biased** because $f(\mathbf{z}) = \max_a z_a$ is convex:
   $$\mathbb{E}\!\left[\max_{a' \in \mathcal{A}} \hat{Q}(s', a')\right] \ge \max_{a' \in \mathcal{A}} \mathbb{E}\!\left[\hat{Q}(s', a')\right] = \max_{a' \in \mathcal{A}} Q^*(s', a').$$
   For two actions with true value $0$ and i.i.d. $\mathcal{N}(0, \sigma^2)$ noise, $\mathbb{E}[\max(\hat{Q}_1, \hat{Q}_2)] = \sigma/\sqrt{\pi} \approx 0.5642\,\sigma > 0$. (*Double Q-learning* removes this bias by decoupling action selection $\arg\max_{a'} Q_A(s', a')$ from value evaluation $Q_B(s', \cdot)$.)

3. **Expected SARSA (`MLMI7` Cell 16 — fixing missing $r_{t+1} + \gamma$):**
   Replaces the sampled next action $a_{t+1}$ with its exact expectation under the target policy $\pi(\cdot \mid s_{t+1})$:
   $$\hat{y}_t^{\mathrm{ES}} = r_{t+1} + \gamma \sum_{a' \in \mathcal{A}} \pi(a' \mid s_{t+1})\, Q(s_{t+1}, a').$$
   Setting $\pi$ to the $\varepsilon$-greedy behaviour policy gives **on-policy** Expected SARSA; setting $\pi$ to the greedy policy recovers **Q-learning** as a special case!

**Proposition 21.6 (Variance Reduction of Expected SARSA).** For fixed $Q$, conditional on $(s_t, a_t, r_{t+1}, s_{t+1})$, Expected SARSA has the exact same conditional mean target as SARSA and **strictly smaller or equal variance**:
$$\mathbb{E}_{a' \sim \pi}\!\left[\hat{y}_t^{\mathrm{SARSA}}\right] = \hat{y}_t^{\mathrm{ES}}, \qquad \mathrm{Var}_{a' \sim \pi}\!\left[\hat{y}_t^{\mathrm{ES}}\right] = 0 \le \gamma^2 \mathrm{Var}_{a' \sim \pi}\!\left[Q(s_{t+1}, a')\right] = \mathrm{Var}_{a' \sim \pi}\!\left[\hat{y}_t^{\mathrm{SARSA}}\right].$$
By the Law of Total Variance, unconditionally $\mathrm{Var}[\hat{y}_t^{\mathrm{ES}}] \le \mathrm{Var}[\hat{y}_t^{\mathrm{SARSA}}]$, allowing larger step sizes $\alpha$ without destabilizing learning.

### 5. Planning & Learning Integration: Dyna-Q & Prioritised Sweeping

**Direct RL** updates $Q$ solely from real environment transitions; **planning** updates $Q$ from simulated transitions queried from a learned model $\widehat{\mathrm{Model}}(s, a) \mapsto (r, s')$. The **Dyna architecture** (`MLMI7` `image10.png`) unifies both in a single loop: every real transition drives (i) direct RL, (ii) model learning, and (iii) $n_{\mathrm{plan}}$ simulated planning backups.

**Algorithm 21.5 — Tabular Dyna-Q (deterministic model; transcribed & fixed from `MLMI7` `image11.png`):**
1. Initialize $Q(s, a) \leftarrow 0$ (with $Q(\mathrm{term}, \cdot) = 0$) and empty table $\mathrm{Model}(s, a)$ for all $(s, a)$.
2. **Repeat** each episode: initialize real state $s$.
3. **Repeat** while $s$ is not terminal:
   - Choose $a$ $\varepsilon$-greedily from $Q(s, \cdot)$; take $a$, observe $(r, s')$.
   - *(Direct RL):* $Q(s, a) \leftarrow Q(s, a) + \alpha\bigl(r + \gamma \max_{a'} Q(s', a') - Q(s, a)\bigr)$.
   - *(Model Learning):* $\mathrm{Model}(s, a) \leftarrow (r, s')$.
   - *(Planning):* **For** $j = 1, \dots, n_{\mathrm{plan}}$:
     - Sample a previously observed pair $(s_{\mathrm{p}}, a_{\mathrm{p}})$ uniformly at random. *(Fixes `image11.png` L9/L12, which overwrote the real state $s \leftarrow s'$ inside the planning loop!)*
     - $(r_{\mathrm{p}}, s'_{\mathrm{p}}) \leftarrow \mathrm{Model}(s_{\mathrm{p}}, a_{\mathrm{p}})$.
     - $Q(s_{\mathrm{p}}, a_{\mathrm{p}}) \leftarrow Q(s_{\mathrm{p}}, a_{\mathrm{p}}) + \alpha\bigl(r_{\mathrm{p}} + \gamma \max_{a'} Q(s'_{\mathrm{p}}, a') - Q(s_{\mathrm{p}}, a_{\mathrm{p}})\bigr)$.
   - Advance real state: $s \leftarrow s'$.

Random sampling in Dyna-Q wastes planning updates on transitions whose TD error is already zero. **Prioritised Sweeping** replaces uniform sampling with a max-priority queue `PQueue` ordered by **TD-error magnitude (urgency)**, propagating updates backwards along predecessor transitions.

**Algorithm 21.6 — Prioritised Sweeping (deterministic model; transcribed & fixed from `MLMI7` `image12.png`):**
1. Initialize $Q(s, a)$, empty $\mathrm{Model}(s, a)$, predecessor map $\mathrm{Pred}(s) = \emptyset$, and empty max-heap `PQueue`; choose threshold $\theta_{\mathrm{prio}} > 0$ and planning budget $n_{\mathrm{plan}}$.
2. **Repeat** each episode: initialize $s$; loop while $s$ is not terminal:
   - Choose $a$ $\varepsilon$-greedily; take $a$, observe $(r, s')$.
   - $\mathrm{Model}(s, a) \leftarrow (r, s')$; add $(s, a, r)$ to $\mathrm{Pred}(s')$.
   - Compute urgency $\rho \leftarrow \bigl|r + \gamma \max_{a'} Q(s', a') - Q(s, a)\bigr|$. *(Symbol $\rho$ avoids clashing with transition matrix $\mathbf{P}$!)*
   - If $\rho > \theta_{\mathrm{prio}}$, push $(s, a)$ into `PQueue` with priority $\rho$.
   - **Repeat** up to $n_{\mathrm{plan}}$ times while `PQueue` is non-empty:
     - Pop highest-priority $(s_{\mathrm{p}}, a_{\mathrm{p}}) \leftarrow \text{pop}(\text{PQueue})$; retrieve $(r_{\mathrm{p}}, s'_{\mathrm{p}}) \leftarrow \mathrm{Model}(s_{\mathrm{p}}, a_{\mathrm{p}})$.
     - $Q(s_{\mathrm{p}}, a_{\mathrm{p}}) \leftarrow Q(s_{\mathrm{p}}, a_{\mathrm{p}}) + \alpha\bigl(r_{\mathrm{p}} + \gamma \max_{a'} Q(s'_{\mathrm{p}}, a') - Q(s_{\mathrm{p}}, a_{\mathrm{p}})\bigr)$.
     - **For all** $(\hat{s}, \hat{a}, \hat{r}) \in \mathrm{Pred}(s_{\mathrm{p}})$:
       - $\hat{\rho} \leftarrow \bigl|\hat{r} + \gamma \max_{a''} Q(s_{\mathrm{p}}, a'') - Q(\hat{s}, \hat{a})\bigr|$.
       - If $\hat{\rho} > \theta_{\mathrm{prio}}$, push $(\hat{s}, \hat{a})$ into `PQueue` with priority $\hat{\rho}$.
   - Advance $s \leftarrow s'$.

### 6. Four Learning Systems Taxonomy (`4G3` §1.4)

| System | Mechanism | Sample Efficiency | Control Cost at Runtime | Biological Analogue (`4G3` §1.5) |
|---|---|---|---|---|
| **0. Monte Carlo** | Average full episodic returns | Low | Low (table lookup) | Batch return averaging |
| **1. Caching-based (TD / Q)** | Online bootstrap update ($\delta_t$) | Moderate | Very low (habit lookup) | Striatal implicit procedural memory |
| **2. Model-based (DP / Dyna)** | Estimate $P, r$; plan backups | High ("clever learning") | High ("hard control") | Hippocampal / PFC explicit facts |
| **3. Episodic memory** | Store successful sequences directly | Very high (one-shot) | Retrieval/matching | Medial temporal lobe explicit events |

### Worked Example 21.2 — Unified Numerical Trace (MC, TD(0), SARSA, Q, Expected SARSA, WIS & Prioritised Sweeping)

1. **MC vs. TD(0).** Consider the episode $s_0 \xrightarrow{a_0,\, r=0} s_1 \xrightarrow{a_0,\, r=1} s_2 \xrightarrow{a_1,\, r=10} s_T$ with $\gamma = 0.9$, $\alpha = 0.5$, and initial values $V(s_0) = 1.0$, $V(s_1) = 2.0$, $V(s_2) = 4.0$, $V(s_T) = 0.0$.
   - *MC returns:* $G_2 = 10.0$, $G_1 = 1 + 0.9(10) = 10.0$, $G_0 = 0 + 0.9(10) = 9.0$.
   - *Incremental MC ($V \leftarrow V + 0.5(G - V)$):* $V(s_0) = \mathbf{5.0}$, $V(s_1) = \mathbf{6.0}$, $V(s_2) = \mathbf{7.0}$.
   - *TD(0) errors:* $\delta_0 = 0 + 0.9(2) - 1 = \mathbf{0.8}$, $\delta_1 = 1 + 0.9(4) - 2 = \mathbf{2.6}$, $\delta_2 = 10 + 0.9(0) - 4 = \mathbf{6.0}$.
   - *TD(0) updates ($V \leftarrow V + 0.5\delta$):* $V(s_0) = \mathbf{1.4}$, $V(s_1) = \mathbf{3.3}$, $V(s_2) = \mathbf{7.0}$. (Notice only the terminal step agrees identically with MC!)

2. **SARSA vs. Q-Learning vs. Expected SARSA.** On transition $(s_0, a_0, r = 1, s_1, a_1 = 1)$ with $Q(s_0, a_0) = 2.0$, $Q(s_1, 0) = 8.0$ (greedy), $Q(s_1, 1) = 3.0$ (exploratory action taken), $\gamma = 0.9$, $\alpha = 0.5$, and $\varepsilon = 0.2$ over $A = 2$ actions ($\pi(0 \mid s_1) = 0.8 + 0.1 = 0.9$, $\pi(1 \mid s_1) = 0.1$):
   - **SARSA:** $\hat{y} = 1 + 0.9(3.0) = 3.70 \implies Q_{\text{new}} = 2.0 + 0.5(3.70 - 2.0) = \mathbf{2.850}$.
   - **Q-Learning:** $\hat{y} = 1 + 0.9\max(8.0, 3.0) = 8.20 \implies Q_{\text{new}} = 2.0 + 0.5(8.20 - 2.0) = \mathbf{5.100}$.
   - **Expected SARSA:** $\mathbb{E}_\pi[Q(s_1, a')] = 0.9(8.0) + 0.1(3.0) = 7.50$, $\hat{y} = 1 + 0.9(7.50) = 7.75 \implies Q_{\text{new}} = 2.0 + 0.5(7.75 - 2.0) = \mathbf{4.875}$.

3. **Off-Policy MC Weighted IS (Algorithm 21.4).** On the same episode with soft behaviour $\mu(a \mid s) = 0.5$ everywhere, prior tables $C(s_2, a_2) = 2, Q(s_2, a_2) = 5$, $C(s_1, a_1) = 1, Q(s_1, a_1) = 4$, $C(s_0, a_0) = 0, Q(s_0, a_0) = 0$, and greedy target matching at $t = 2, 1$ but **not** at $t = 0$:
   - $t = 2$: $G = 10.0$, $W = 1.0$, $C(s_2, a_2) = 3.0$, $Q(s_2, a_2) = 5 + \frac{1}{3}(10 - 5) = \mathbf{6.6667}$; match $\implies W \leftarrow 1/0.5 = 2.0$.
   - $t = 1$: $G = 10.0$, $W = 2.0$, $C(s_1, a_1) = 3.0$, $Q(s_1, a_1) = 4 + \frac{2}{3}(10 - 4) = \mathbf{8.0000}$; match $\implies W \leftarrow 2/0.5 = 4.0$.
   - $t = 0$: $G = 9.0$, $W = 4.0$, $C(s_0, a_0) = 4.0$, $Q(s_0, a_0) = 0 + \frac{4}{4}(9 - 0) = \mathbf{9.0000}$; $a_0 \ne \pi(s_0) \implies$ **break**.

4. **Prioritised Sweeping chain propagation.** Consider $s_0 \xrightarrow{a_0, 0} s_1 \xrightarrow{a_0, 0} s_2 \xrightarrow{a_0, 10} s_T$ with all $Q = 0$, $\gamma = 0.9$, $\alpha = 0.5$, $\theta_{\mathrm{prio}} = 0.1$, and already-recorded predecessors. Upon observing $(s_2, a_0, 10, s_T)$:
   - Pop $(s_2, a_0)$ with urgency $\rho = |10 + 0 - 0| = \mathbf{10.000} \implies Q(s_2, a_0) = 0 + 0.5(10) = \mathbf{5.0000}$.
   - Push predecessor $(s_1, a_0)$ with $\hat{\rho} = |0 + 0.9(5.0) - 0| = \mathbf{4.500}$; pop $\implies Q(s_1, a_0) = \mathbf{2.2500}$.
   - Push predecessor $(s_0, a_0)$ with $\hat{\rho} = |0 + 0.9(2.25) - 0| = \mathbf{2.025}$; pop $\implies Q(s_0, a_0) = \mathbf{1.0125}$.
   In **one** real transition, reward information propagated all 3 steps back to the start state — whereas flat Q-learning would need 3 separate episodes!

---

## `21.3` Deep RL Overview: DQN (Replay Buffer, Target Network) & Continuous-Action Actor–Critic

When state spaces are high-dimensional or continuous, tabular $Q(s, a)$ storage is infeasible. We introduce a parametric **function approximator** $Q_{\boldsymbol{\theta}}(\mathbf{s}, a)$ (linear feature model or deep neural network outputting one value per discrete action $a \in \mathcal{A}$).

### 1. Semi-Gradient Bellman Residual & Deep Q-Network (DQN)

Minimizing the squared Bellman optimality residual (`l48-mlpw-08.pdf` slide 38, fixing `\arg\max` $\to$ `\max`; `4F3` Ch. 3):
$$\mathcal{L}(\boldsymbol{\theta}) = \mathbb{E}\!\left[\frac{1}{2}\Bigl(y_t - Q_{\boldsymbol{\theta}}(\mathbf{s}_t, a_t)\Bigr)^2\right], \qquad y_t = r_{t+1} + \gamma \max_{a' \in \mathcal{A}} Q_{\boldsymbol{\theta}^-}(\mathbf{s}_{t+1}, a').$$
*(Set $y_t = r_{t+1}$ whenever $\mathbf{s}_{t+1}$ is truly terminal — never on artificial time-limit truncation!)*

Naive online neural Q-learning suffers from the **Deadly Triad** (Sutton & Barto): combining **(1) function approximation**, **(2) bootstrapping**, and **(3) off-policy training** can cause unbounded divergence. **DQN** (Mnih et al., 2015; `4F3` Ch. 3) stabilizes training with two mechanisms:
1. **Experience Replay Buffer** $\mathcal{D}_t = \{e_0, \dots, e_t\}$, where each transition is $e_k = (\mathbf{s}_k, a_k, r_{k+1}, \mathbf{s}_{k+1}, d_k)$ with terminal flag $d_k \in \{0, 1\}$. Sampling a uniform random mini-batch of size $B$ breaks temporal correlation across consecutive transitions and reuses past data multiple times:
   $$\hat{\mathcal{L}}(\boldsymbol{\theta}) = \frac{1}{2B} \sum_{k=1}^{B} \bigl(y_k - Q_{\boldsymbol{\theta}}(\mathbf{s}_k, a_k)\bigr)^2, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \frac{\eta}{B} \sum_{k=1}^{B} \bigl(y_k - Q_{\boldsymbol{\theta}}(\mathbf{s}_k, a_k)\bigr) \nabla_{\boldsymbol{\theta}} Q_{\boldsymbol{\theta}}(\mathbf{s}_k, a_k).$$
2. **Target Network** $Q_{\boldsymbol{\theta}^-}$: A delayed copy of $Q_{\boldsymbol{\theta}}$ (synced periodically every $C$ steps, $\boldsymbol{\theta}^- \leftarrow \boldsymbol{\theta}$, or Polyak-averaged $\boldsymbol{\theta}^- \leftarrow \tau\boldsymbol{\theta} + (1 - \tau)\boldsymbol{\theta}^-$) freezes the regression target $y_k$ so updates do not chase a moving target on every gradient step.

Exploration follows an $\varepsilon$-greedy behaviour policy:
$$a_t = \begin{cases} \arg\max_{a \in \mathcal{A}} Q_{\boldsymbol{\theta}}(\mathbf{s}_t, a), & \text{with probability } 1 - \varepsilon, \\ \text{uniform random action in } \mathcal{A}, & \text{with probability } \varepsilon. \end{cases}$$
*(Fixes `4F3` L1032 typo $\arg\min_u Q(x_t, y) \to \arg\min_u Q(x_t, u)$.)*

### 2. Reward-Maximization vs. `4F3` Cost-Minimization Correspondence

Because `M20` (`4F3`) minimizes cumulative stage cost while RL (`MLMI7`, `4G3`, `gymnasium`) maximizes cumulative reward, the two formalisms are exact sign duals under $c_t = -r_{t+1}$, $Q_{\mathrm{cost}} = -Q_{\mathrm{rew}}$, and $V_{\mathrm{cost}} = -V_{\mathrm{rew}}$:

| Concept | Reward-Maximization RL (Textbook Canonical) | Cost-Minimization Optimal Control (`4F3` Ch. 3) |
|---|---|---|
| Stage signal & discount | Reward $r_{t+1}$, discount $\gamma \in [0, 1]$ | Cost $c(\mathbf{x}_k, \mathbf{u}_k)$, discount $\lambda \in [0, 1]$ |
| Bellman optimality | $V^*(\mathbf{s}) = \max_a [r + \gamma \mathbb{E} V^*(\mathbf{s}')]$ | $V(\mathbf{x}) = \min_u [c + \lambda V(f(\mathbf{x}, \mathbf{u}))]$ |
| Q-learning target | $y_t = r_{t+1} + \gamma \max_{a'} Q_{\boldsymbol{\theta}^-}(\mathbf{s}_{t+1}, a')$ | $y_t = c_t + \lambda \min_u Q_{\boldsymbol{\theta}^-}(\mathbf{x}_{t+1}, u)$ |
| Greedy action | $\arg\max_a Q(\mathbf{s}, a)$ | $\arg\min_u Q(\mathbf{x}, u)$ |
| Actor objective | **Maximize** $\mathbb{E}[Q_{\boldsymbol{\theta}}(\mathbf{s}, \boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s}))]$ | **Minimize** $\mathbb{E}[Q_{\boldsymbol{\theta}}(\mathbf{x}, \boldsymbol{\Pi}_{\mathbf{w}}(\mathbf{x}))]$ |

### 3. Continuous-Action Deterministic Actor–Critic (`4F3` Ch. 3)

For continuous action spaces $\mathcal{A} \subseteq \mathbb{R}^{n_a}$, evaluating $\max_{\mathbf{a} \in \mathcal{A}} Q_{\boldsymbol{\theta}}(\mathbf{s}, \mathbf{a})$ at every backup requires solving a non-convex inner optimization. **Actor–Critic** methods eliminate this inner optimization by introducing a second parametric network — the **actor** $\boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s}) \in \mathcal{A}$ — paired with the **critic** $Q_{\boldsymbol{\theta}}(\mathbf{s}, \mathbf{a})$:

1. **Critic update (policy evaluation):** Minimize TD squared error using target networks $(\boldsymbol{\theta}^-, \mathbf{w}^-)$:
   $$\mathcal{L}_Q(\boldsymbol{\theta}) = \frac{1}{2B} \sum_{k=1}^{B} \bigl(y_k - Q_{\boldsymbol{\theta}}(\mathbf{s}_k, \mathbf{a}_k)\bigr)^2, \qquad y_k = r_{k+1} + \gamma (1 - d_k)\, Q_{\boldsymbol{\theta}^-}\!\bigl(\mathbf{s}_{k+1}, \boldsymbol{\pi}_{\mathbf{w}^-}(\mathbf{s}_{k+1})\bigr).$$
2. **Actor update (deterministic policy improvement):** Maximize the critic's valuation of the actor's action (equivalently minimize $-\mathcal{J}_{\boldsymbol{\pi}}(\mathbf{w})$):
   $$\mathcal{J}_{\boldsymbol{\pi}}(\mathbf{w}) = \frac{1}{B} \sum_{k=1}^{B} Q_{\boldsymbol{\theta}}\!\bigl(\mathbf{s}_k, \boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s}_k)\bigr).$$
   *(Fixes `4F3` L1045 index mismatch $\Pi_w(x_t) \to \Pi_w(x_k)$ inside the mini-batch sum.)*

**Deterministic Policy Gradient (Chain Rule).** Holding critic weights $\boldsymbol{\theta}$ fixed, applying the multivariable chain rule yields the exact actor ascent direction (Silver et al., 2014):
$$\nabla_{\mathbf{w}} \mathcal{J}_{\boldsymbol{\pi}}(\mathbf{w}) = \frac{1}{B} \sum_{k=1}^{B} \left.\nabla_{\mathbf{w}} \boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s}_k)\right. \left.\nabla_{\mathbf{a}} Q_{\boldsymbol{\theta}}(\mathbf{s}_k, \mathbf{a})\right|_{\mathbf{a} = \boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s}_k)},$$
where $\nabla_{\mathbf{w}} \boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s}_k) \in \mathbb{R}^{d_w \times n_a}$ is the transposed Jacobian of the actor and $\nabla_{\mathbf{a}} Q_{\boldsymbol{\theta}}(\mathbf{s}_k, \mathbf{a}) \in \mathbb{R}^{n_a}$ is the critic's action gradient. The actor ascends $\mathbf{w} \leftarrow \mathbf{w} + \eta_{\mathbf{w}} \nabla_{\mathbf{w}} \mathcal{J}_{\boldsymbol{\pi}}(\mathbf{w})$ (adding exploration noise to $\mathbf{a}_t$ during data collection, as in DDPG/TD3).

### 4. Model-Free RL vs. Direct BO vs. Dynamics Emulation (`mlphysical` Mountain Car)

In `MountainCarContinuous-v0`, an underpowered car with state $\mathbf{s}_t = (p_t, v_t)^\top \in [-1.2, 0.6] \times [-0.07, 0.07]$ and continuous throttle $u_t \in [-1, 1]$ obeys the exact discrete-time nonlinear dynamics:
$$\begin{aligned}
v_{t+1} &= \operatorname{clip}\!\bigl(v_t + 0.0015\, u_t - 0.0025 \cos(3 p_t),\; -0.07,\; +0.07\bigr), \\
p_{t+1} &= \operatorname{clip}\!\bigl(p_t + v_{t+1},\; -1.2,\; +0.6\bigr),
\end{aligned}$$
with an inelastic left wall ($v_{t+1} = 0$ if $p_{t+1} = -1.2$ and $v_{t+1} < 0$), termination at the goal $p_{t+1} \ge 0.45$, and step reward
$$r_{t+1} = 100\,\mathbb{I}[p_{t+1} \ge 0.45] - 0.1\, u_t^2.$$
Because gravity pulls backward with peak magnitude $0.0025 > 0.0015$ (maximum engine force), driving straight right fails; the car must rock back and forth to pump mechanical energy. `mlphysical` (`06-02-multifidelity.ipynb`) parameterizes a linear policy $u_t = \operatorname{clip}(\theta_0 + \theta_p p_t + \theta_v v_t, -1, 1)$ over domain $[-1,1]\times[-1.2,1.0]\times[-1/0.07, 1/0.07]$ and compares three paradigms:

| Paradigm | What Is Modeled | Simulator Calls (500 steps/ep.) | Key Trade-off |
|---|---|---|---|
| **Model-free RL (DQN / Actor–Critic)** | $Q_{\boldsymbol{\theta}}(\mathbf{s}, a)$ and/or $\boldsymbol{\pi}_{\mathbf{w}}(\mathbf{s})$ | Many full episodes (typically $10^4$–$10^6$ steps) | Handles arbitrary nonlinear policies, high sample cost |
| **Direct BO on episodic return** | GP over $R_T(\boldsymbol{\theta})$ | $75 \times 500 = \mathbf{37{,}500}$ dynamics calls (`25` init + `50` BO) | Simple black-box, discards transition structure |
| **Dynamics-emulator BO** | Two Matérn-5/2 GPs over $(\Delta p_{t+1}, \Delta v_{t+1})$ | **$\mathbf{500}$** dynamics calls (**75× reduction!**) | Exploits Markov structure; accumulates rollout error on edges |

> **Source Bug Flag (`E-P0-20`):** In `mlphysical/_notebooks/06-02-multifidelity.ipynb` Cells 255 & 258, the dynamics-emulated BO loop builds a fresh surrogate `model_dynamics_emulated_emukit` but mistakenly passes the **stale** direct-BO model `model_emukit` into `ExpectedImprovement(model_emukit)`! Always assert that the acquisition function wraps the *exact same* surrogate object passed to the BO loop. The full modernized `GPyTorch`/`BoTorch` multi-fidelity GP emulator completes in Chapter 24 (`L30`).

### Worked Example 21.3 — DQN Semi-Gradient, Continuous Actor–Critic & Mountain Car Step

1. **Linear DQN mini-batch step.** Let $Q_{\boldsymbol{\theta}}(\mathbf{s}, a) = \boldsymbol{\theta}^\top \boldsymbol{\phi}(\mathbf{s}, a)$ with $\boldsymbol{\theta} = \boldsymbol{\theta}^- = (1.0, 0.5)^\top$, $\gamma = 0.9$, $\eta = 0.1$, and batch ($B = 2$):
   - Transition 1 (non-terminal): $\boldsymbol{\phi}_1 = (1, 0)^\top$, $r_1 = 2.0$, $\boldsymbol{\phi}'_{1,\max} = (0, 1)^\top \implies Q_1 = 1.0$, $y_1 = 2.0 + 0.9(0.5) = \mathbf{2.45}$, TD error $y_1 - Q_1 = \mathbf{+1.45}$.
   - Transition 2 (terminal, $d_2 = 1$): $\boldsymbol{\phi}_2 = (1, 2)^\top$, $r_2 = 1.0$, $\boldsymbol{\phi}'_{2,\max} = (1, 1)^\top \implies Q_2 = 2.0$, $y_2 = \mathbf{1.0}$ (no bootstrap!), TD error $y_2 - Q_2 = \mathbf{-1.00}$.
   - Half-MSE loss: $\hat{\mathcal{L}} = \frac{1}{4}(1.45^2 + (-1.0)^2) = \frac{3.1025}{4} = \mathbf{0.775625}$.
   - Semi-gradient: $\mathbf{g} = \frac{1}{2}\bigl(-1.45(1, 0)^\top + 1.0(1, 2)^\top\bigr) = (-0.225, 1.000)^\top$.
   - Updated weights: $\boldsymbol{\theta}_{\text{new}} = (1.0, 0.5)^\top - 0.1(-0.225, 1.000)^\top = \mathbf{(1.0225,\; 0.4000)^\top}$.

2. **Continuous Actor–Critic gradient ascent.** Let critic $Q_{\boldsymbol{\theta}}(s, a) = -(a - 2s)^2 + 5$ and linear actor $\pi_w(s) = w s$ at $s = 1.0$, $w = 0.5$, $\eta = 0.1$:
   - Action $a = 0.5$, critic value $Q = -(0.5 - 2.0)^2 + 5 = \mathbf{2.75}$.
   - Chain rule: $\frac{\partial Q}{\partial a} = -2(a - 2s) = -2(-1.5) = +3.0$, $\frac{\partial \pi_w}{\partial w} = s = 1.0 \implies \nabla_w Q = \mathbf{+3.0}$.
   - Update: $w_{\text{new}} = 0.5 + 0.1(3.0) = \mathbf{0.80}$, raising $Q(1, 0.8) = -(0.8 - 2.0)^2 + 5 = \mathbf{3.56} > 2.75$.

3. **One exact `MountainCarContinuous-v0` step.** From $p_0 = -0.5$, $v_0 = 0.0$, throttle $u_0 = +1.0$:
   - $v_1 = 0.0 + 0.0015(1.0) - 0.0025\cos(-1.5) = 0.0015 - 0.0025(0.07073720) = \mathbf{+0.00132316}$.
   - $p_1 = -0.5 + 0.00132316 = \mathbf{-0.49867684}$; step reward $r_1 = -0.1(1.0)^2 = \mathbf{-0.10}$.

---

## `21.4` Computational Neuroscience Bridge: Marr's Levels, Rescorla–Wagner, Dopamine TD RPE, Hodgkin–Huxley, SDT/ROC & Drift-Diffusion SDE

### 1. Marr's Three Levels, Neural Coding & Biological Grounding

David Marr (`4G3/0_Introduction`) argued that any information-processing system — biological or artificial — must be understood at three complementary levels:
1. **Computational level:** *What* problem is solved and *why* (e.g., maximize expected discounted return; minimize posterior expected loss).
2. **Algorithmic / representational level:** *What* representations and algorithms compute it (e.g., TD prediction error $\delta_t$; population coding; Euler accumulation of LLR).
3. **Implementational / physical level:** *How* physical hardware realizes the algorithm (e.g., dopaminergic VTA-to-striatum synapses; AMPA/NMDA ion channels).

**Cortex vs. Silicon CPU (`4G3/0_Introduction`):**

| Metric | $1\,\mathrm{mm}^3$ of Cerebral Cortex | $1\,\mathrm{mm}^2$ of Silicon CPU |
|---|---|---|
| Active elements | $\approx 50{,}000$ neurons | $\approx 1{,}000{,}000$ transistors |
| Fan-out (connections/element) | $\approx 10{,}000$ synapses/neuron | $\approx 3$ connections/transistor |
| Total wiring length | $\approx 4\,\mathrm{km}$ of axons | $\approx 0.003\,\mathrm{km}$ of wire |

**Neural Coding Schemes (`3G3/Perception and Action` §II.3):**
- **Local code:** Non-overlapping receptive fields tile sensory space (easy readout, combinatorial explosion in dimension).
- **Intensity (rate) code:** One neuron per dimension encodes magnitude via firing rate (fewer neurons, slow readout, cannot represent multiple stimuli simultaneously).
- **Coarse / ensemble (population) code:** Large overlapping receptive fields activate many neurons simultaneously (fast readout, noise averages across population, multi-stimulus capacity). Uncertainty can be encoded either parametrically (neural activities = basis weights of $p(x \mid s)$) or via sampling (neural activity trajectories = samples from $p(x \mid s)$).

**Synaptic Plasticity & Experimental Terminology (`3G3/Learning and Memory` §II–IV):**
- Glutamate-gated **AMPA** receptors carry constant-conductance early EPSPs; **NMDA** receptors have a voltage-dependent $\mathrm{Mg}^{2+}$ block and open only when *both* presynaptic glutamate binds *and* the postsynaptic membrane is depolarized, acting as a **molecular coincidence detector** admitting $\mathrm{Ca}^{2+}$ to trigger **LTP** (rapid, high $\mathrm{Ca}^{2+}$) or **LTD** (slow, low $\mathrm{Ca}^{2+}$).
- Plus-maze inactivation studies show an arbitration shift from **hippocampal place-based** (model-based, sensitive to outcome devaluation) learning early in training to **striatal response-based** (habitual/caching, insensitive to devaluation) learning after extended training.
- **Terminology correction (`E-P0-12` — resolving `3G3` L160/L167 swap):**
  - ***In vivo*** (*"in the living organism"*): recordings in anaesthetized or awake, freely behaving animals (intact anatomy; harder intracellular stability).
  - ***In vitro*** (*"in glass / in the dish"*): excised brain slices or cell cultures (stable, repeatable electrodes; pruned long-range connections).

### 2. Rescorla–Wagner Rule (`3G3/Learning and Memory` §V.1)

In Pavlovian conditioning, an organism predicts an unconditioned stimulus (US) $u \in \{0, 1\}$ from binary conditioned stimuli (CS) $s_i \in \{0, 1\}$ via a linear predictor $r = \sum_i s_i w_i$. Minimizing squared prediction error $E(\mathbf{w}) = \frac{1}{2}(u - r)^2$ by stochastic gradient descent gives
$$-\frac{\partial E}{\partial w_i} = \underbrace{(u - r)}_{\delta}\, s_i \implies w_i \leftarrow w_i + \eta\,\delta\, s_i,$$
where $\eta \ll 1$ is the learning rate and $\delta = u - r$ is the signed prediction error. *(We use $\eta$ here instead of `3G3`'s $\epsilon$ to keep $\varepsilon$ reserved for $\varepsilon$-greedy exploration.)*

For a single CS ($s = 1$) paired consistently with US ($u = 1$), the error recurrence $\delta_{k+1} = (1 - \eta)\delta_k$ solves in closed form to exponential approach with time constant $\tau \approx 1/\eta$:
$$w_k = 1 - (1 - \eta)^k \quad \text{(acquisition from } w_0 = 0\text{)}, \qquad w_k = w_0(1 - \eta)^k \quad \text{(extinction, } u = 0\text{)}.$$
Under **partial reinforcement** ($u \sim \mathrm{Bernoulli}(p)$ i.i.d.), taking expectations gives $\mathbb{E}[w_{k+1}] = (1 - \eta)\mathbb{E}[w_k] + \eta p \to p$. In stationarity, squaring $w_{k+1} - p = (1 - \eta)(w_k - p) + \eta(u_k - p)$ and taking expectations gives
$$\mathrm{Var}[w_\infty] = (1 - \eta)^2 \mathrm{Var}[w_\infty] + \eta^2 p(1 - p) \implies \mathrm{Var}[w_\infty] = \frac{\eta}{2 - \eta}\, p(1 - p).$$
This single equation accounts for **6 classical conditioning regimes**: (1) acquisition, (2) extinction, (3) partial reinforcement (mean $p$, fluctuation trade-off governed by $\eta$), (4) **overshadowing** (two CSs split the prediction weight according to salience/learning rates $\eta_1, \eta_2$), (5) **blocking** (if $w_1 = 1$ already predicts $u = 1$, then $\delta = 0$ so adding $\mathrm{CS}_2$ produces $\Delta w_2 = 0$), and (6) **inhibitory conditioning** (if $\mathrm{CS}_1 \to u = 1$ and $\mathrm{CS}_1 + \mathrm{CS}_2 \to u = 0$, then $w_1 \to +1, w_2 \to -1$). **Crucial limitation:** Rescorla–Wagner only predicts *simultaneous* US from CS and therefore **cannot explain secondary (higher-order) conditioning**, where $\mathrm{CS}_2$ precedes $\mathrm{CS}_1$ with no US present.

### 3. Tapped-Delay-Line TD Learning, Dopamine RPE & Arbitration (`3G3` §V.2–4, `4G3` §1.5)

To predict *total future reward* $\sum_{\tau' = t}^{T} u(\tau')$ within a trial of length $T$ (setting $\gamma = 1$ for short trials), `3G3` introduces a **tapped-delay-line** representation:
$$r(t) = \sum_i \sum_{\tau=0}^{t} s_i(t - \tau)\, w_i(\tau), \qquad E(t) = \frac{1}{2}\!\left(\sum_{\tau'=t}^{T} u(\tau') - r(t)\right)^2.$$
Taking the **negative** gradient with respect to $w_i(\tau)$ *(fixing the missing minus sign in `3G3` L420 and L433!)* yields
$$-\frac{\partial E(t)}{\partial w_i(\tau)} = \left(\sum_{\tau'=t}^{T} u(\tau') - r(t)\right) s_i(t - \tau).$$
Replacing the unknown future tail $\sum_{\tau'=t+1}^{T} u(\tau')$ by the **bootstrapped** prediction $r(t + 1)$ (or $\gamma r(t + 1)$ when discounted) yields the **TD error** and online weight update:
$$\delta_t \triangleq u(t) + r(t + 1) - r(t), \qquad w_i(\tau) \leftarrow w_i(\tau) + \eta\,\delta_t\, s_i(t - \tau).$$
(For a single state transition with general $\gamma$, this reduces identically to §21.2.3: $\hat{V}^\pi(s_t) \leftarrow \hat{V}^\pi(s_t) + \alpha[r_{t+1} + \gamma \hat{V}^\pi(s_{t+1}) - \hat{V}^\pi(s_t)]$.)

**Neurobiological evidence (`3G3` §V.3–4, `4G3` §1.5):**
- Midbrain dopaminergic neurons in the **ventral tegmental area (VTA)** and substantia nigra pars compacta closely match $\delta_t$:
  - *Before training:* burst at unexpected reward ($\delta_{t_{\mathrm{US}}} > 0$), silent at CS.
  - *After training:* burst **shifts backward in time** to the earliest predictive CS ($\delta_{t_{\mathrm{CS}}} > 0$), baseline firing at the now-predicted US ($\delta_{t_{\mathrm{US}}} \approx 0$).
  - *Reward omission:* sharp **dip below baseline** at the expected reward time ($\delta_{t_{\mathrm{US}}} < 0$).
- Because $\Delta r(t) = r(t+1) - r(t) > 0$ drives learning even when $u(t) = 0$, TD immediately explains **secondary conditioning**.
- **Outcome devaluation** separates hippocampal/prefrontal **model-based** control (immediately sensitive to re-valued outcomes) from striatal **caching/habitual** control (insensitive until re-experienced). Theory predicts the brain arbitrates toward whichever controller has **lower predictive uncertainty** — shifting to habits as trial count and task complexity grow.

### 4. Passive Cable Constants & Hodgkin–Huxley ODEs (`3G3/Perception and Action` §I)

At rest ($V_{\mathrm{rest}} \approx -70\,\mathrm{mV}$), the membrane potential interpolates between the Nernst equilibrium potentials of $\mathrm{K}^+$ ($E_{\mathrm{K}^+} \approx -77$ to $-85\,\mathrm{mV}$), $\mathrm{Na}^+$ ($E_{\mathrm{Na}^+} \approx +50\,\mathrm{mV}$), and $\mathrm{Cl}^-$ ($E_{\mathrm{Cl}^-} \approx -54.4\,\mathrm{mV}$). Passive electrotonic attenuation obeys two characteristic scales:
$$\tau_m = C_m r_m, \qquad \lambda_m = \sqrt{\frac{R_{\mathrm{axon}}\, r_m}{2 r_L}},$$
where $C_m$ is specific membrane capacitance, $r_m$ is specific membrane resistance (inversely proportional to open channel density), $r_L$ is intracellular longitudinal resistivity, and $R_{\mathrm{axon}}$ is axon radius. Myelination dramatically increases $r_m$ (and decreases $C_m$), extending $\lambda_m$ and enabling fast saltatory conduction.

Active action-potential generation is modeled by the 4-dimensional **Hodgkin–Huxley coupled nonlinear ODE system**:
$$C_m \frac{dV_m}{dt} = -\bar{g}_{\mathrm{K}^+} n^4 (V_m - E_{\mathrm{K}^+}) - \bar{g}_{\mathrm{Na}^+} m^3 h (V_m - E_{\mathrm{Na}^+}) - g_{\mathrm{Cl}^-} (V_m - E_{\mathrm{Cl}^-}) + I_{\mathrm{ext}}(t),$$
$$\tau_x(V_m) \frac{dx}{dt} = -x(t) + x_\infty(V_m), \qquad x \in \{m, h, n\},$$
where $\bar{g}_{\mathrm{K}^+}, \bar{g}_{\mathrm{Na}^+}$ are peak conductances, $m$ (fast $\mathrm{Na}^+$ activation), $h$ (slow $\mathrm{Na}^+$ inactivation), and $n$ (slow $\mathrm{K}^+$ activation) take values in $[0, 1]$, and $I_{\mathrm{ext}}$ is any injected stimulus current. *(Note: the passive cable PDE and Nernst logarithmic equation are omitted in `3G3` and noted as context only.)*
- **Depolarization upstroke:** rising $V_m$ opens fast $m$ gates ($\tau_m \ll \tau_h, \tau_n$), creating positive feedback via inward $\mathrm{Na}^+$ current ($V_m - E_{\mathrm{Na}^+} < 0$).
- **Repolarization & refractory period:** slower $h \to 0$ inactivates $\mathrm{Na}^+$ channels while $n$ opens $\mathrm{K}^+$ channels, driving $V_m$ back toward $E_{\mathrm{K}^+}$; while $h$ remains low, the membrane cannot immediately fire again.

### 5. Bayesian Multisensory Integration, SDT/ROC & Drift-Diffusion SDE (`3G3` §II–IV)

#### (a) Precision-Weighted Bayesian Cue Integration
Suppose a latent stimulus $x \in \mathbb{R}$ (e.g., heading angle) generates conditionally independent Gaussian sensory cues $s_1 \mid x \sim \mathcal{N}(x, \sigma_1^2)$ and $s_2 \mid x \sim \mathcal{N}(x, \sigma_2^2)$ under a flat (broad) prior. Multiplying the two likelihoods and completing the square yields
$$\ln p(x \mid s_1, s_2) = -\frac{(x - s_1)^2}{2\sigma_1^2} - \frac{(x - s_2)^2}{2\sigma_2^2} + \text{const} = -\frac{(x - \mu_{\mathrm{post}})^2}{2\sigma_{\mathrm{post}}^2} + \text{const},$$
with **precision-weighted** posterior variance and mean:
$$\frac{1}{\sigma_{\mathrm{post}}^2} = \frac{1}{\sigma_1^2} + \frac{1}{\sigma_2^2} \implies \sigma_{\mathrm{post}}^2 = \frac{\sigma_1^2 \sigma_2^2}{\sigma_1^2 + \sigma_2^2} < \min(\sigma_1^2, \sigma_2^2),$$
$$\mu_{\mathrm{post}} = w_1 s_1 + w_2 s_2, \qquad w_i = \frac{\sigma_i^{-2}}{\sigma_1^{-2} + \sigma_2^{-2}}.$$
The combined estimate shifts toward the *more reliable* (smaller-variance) cue, and its variance is **strictly smaller** than either unimodal variance alone — explaining steeper bimodal psychometric curves and enhanced sensitivity in **congruent MSTd neurons** (whose choice probability exceeds $0.5$).

#### (b) Bayesian Decision Theory & Signal Detection Theory (SDT / ROC)
Given posterior belief $p(x \mid s)$ and loss $\mathcal{L}(a, x)$, the Bayes-optimal action minimizes expected loss: $a^* = \arg\min_a \mathbb{E}_{p(x \mid s)}[\mathcal{L}(a, x)]$ (human sensorimotor pointing closely matches a robust **Huber-like** loss: quadratic for small errors, linear for large outliers).

In binary **Signal Detection Theory** ($H_1$ = noise/absent, $H_2$ = signal/present), let $v_{ij}$ denote the value (payoff) of choosing decision $j \in \{1, 2\}$ when hypothesis $i \in \{1, 2\}$ is true (with $v_{11} > v_{12}$ and $v_{22} > v_{21}$). Given sensory observation $s$, choosing $H_2$ yields higher expected value than choosing $H_1$ iff
$$P(H_1 \mid s)\, v_{12} + P(H_2 \mid s)\, v_{22} > P(H_1 \mid s)\, v_{11} + P(H_2 \mid s)\, v_{21}$$
$$\iff \frac{P(H_2 \mid s)}{P(H_1 \mid s)} > \frac{v_{11} - v_{12}}{v_{22} - v_{21}} \iff \underbrace{\ln \frac{P(H_2 \mid s)}{P(H_1 \mid s)}}_{\text{LPR (nats)}} > \ln \frac{v_{11} - v_{12}}{v_{22} - v_{21}}.$$
Splitting the posterior odds via Bayes' rule separates sensory evidence (**LLR**) from prior log-odds:
$$\underbrace{\ln \frac{p(s \mid H_2)}{p(s \mid H_1)}}_{\text{LLR (nats)}} > \ln \frac{v_{11} - v_{12}}{v_{22} - v_{21}} - \ln \frac{P(H_2)}{P(H_1)}.$$
Sweeping threshold $\theta$ from $-\infty$ to $+\infty$ traces the **ROC curve** plotting Hit Rate $\mathrm{HR}(\theta) = P(s > \theta \mid H_2)$ against False Alarm Rate $\mathrm{FAR}(\theta) = P(s > \theta \mid H_1)$. For equal-variance Gaussians $s \mid H_1 \sim \mathcal{N}(0, \sigma^2)$ and $s \mid H_2 \sim \mathcal{N}(\Delta\mu, \sigma^2)$ with sensitivity index $d' = \Delta\mu / \sigma$, the optimal criterion satisfies $\theta^*/\sigma = d'/2 + \mathrm{LLR}_{\mathrm{thr}} / d'$.

#### (c) Sequential LLR Accumulation & Drift-Diffusion Model (DDM)
For i.i.d. coin flips testing $H_1$: $P(H) = 0.5$ vs. $H_2$: $P(H) = 0.6$, the sequential decision variable (log-posterior odds under equal priors) updates additively:
$$\mathrm{DV}_n = \mathrm{DV}_{n-1} + \ln\frac{P(s_n \mid H_2)}{P(s_n \mid H_1)} = \begin{cases} \mathrm{DV}_{n-1} + \ln(0.6/0.5) \approx \mathrm{DV}_{n-1} + 0.1823\text{ nats}, & s_n = H, \\ \mathrm{DV}_{n-1} + \ln(0.4/0.5) \approx \mathrm{DV}_{n-1} - 0.2231\text{ nats}, & s_n = T. \end{cases}$$
In continuous time (e.g., random-dot motion discrimination with coherence $c\%$), this accumulates as the **Drift-Diffusion Model SDE**:
$$dX_t = \mu_{\mathrm{d}}\,dt + \sigma_{\mathrm{d}}\,dW_t, \qquad X_0 = z_0 \in (-B, +B),$$
terminating at the first hitting time $T_{\mathrm{hit}} = \inf\{t \ge 0 : |X_t| \ge B\}$: **drift $\mu_{\mathrm{d}}$** encodes stimulus strength, **symmetric bound $\pm B$** sets the speed–accuracy trade-off, and **starting point $z_0$** encodes prior/response bias. Neurophysiologically, **MT** neurons supply noisy momentary evidence while **LIP** neurons integrate evidence until hitting a fixed firing-rate threshold ($B$) to trigger a saccade.

**Exact DDM Accuracy & Mean Reaction Time (Derivation via Itô's Lemma / Kolmogorov Backward ODE).**
Let $p(x) = P(X_{T_{\mathrm{hit}}} = +B \mid X_0 = x)$ and $m(x) = \mathbb{E}[T_{\mathrm{hit}} \mid X_0 = x]$ with $\mu_{\mathrm{d}} \ne 0$. By the infinitesimal generator $\mathcal{L} f(x) = \mu_{\mathrm{d}} f'(x) + \frac{1}{2}\sigma_{\mathrm{d}}^2 f''(x)$:
1. **Hitting probability:** $\mathcal{L} p(x) = 0$ with $p(-B) = 0, p(+B) = 1$. Setting $\kappa \triangleq \frac{2\mu_{\mathrm{d}}}{\sigma_{\mathrm{d}}^2}$, the general solution is $p(x) = C_1 + C_2 e^{-\kappa x}$. Applying boundary conditions yields
   $$p(x) = \frac{e^{\kappa B} - e^{-\kappa x}}{e^{\kappa B} - e^{-\kappa B}} \xrightarrow{\;x = 0\;} P(+B) = \frac{1}{1 + e^{-2\mu_{\mathrm{d}} B / \sigma_{\mathrm{d}}^2}}.$$
2. **Mean reaction time:** $\mathcal{L} m(x) = -1$ with $m(-B) = m(+B) = 0$. A particular solution is $-x/\mu_{\mathrm{d}}$, so $m(x) = -\frac{x}{\mu_{\mathrm{d}}} + C_1 + C_2 e^{-\kappa x}$. Applying boundary conditions gives $C_2 = -\frac{2B}{\mu_{\mathrm{d}}(e^{\kappa B} - e^{-\kappa B})}$ and $C_1 = \frac{B}{\mu_{\mathrm{d}}}\frac{e^{\kappa B} + e^{-\kappa B}}{e^{\kappa B} - e^{-\kappa B}}$, hence
   $$m(x) = \frac{B}{\mu_{\mathrm{d}}}\cdot\frac{e^{\kappa B} + e^{-\kappa B} - 2 e^{-\kappa x}}{e^{\kappa B} - e^{-\kappa B}} - \frac{x}{\mu_{\mathrm{d}}} \xrightarrow{\;x = 0\;} \mathbb{E}[T_{\mathrm{hit}}] = \frac{B}{\mu_{\mathrm{d}}} \tanh\!\left(\frac{\mu_{\mathrm{d}} B}{\sigma_{\mathrm{d}}^2}\right).$$
*(Check: as $B \to 0$, $P(+B) \to 0.5$ and $\mathbb{E}[T_{\mathrm{hit}}] \approx B^2/\sigma_{\mathrm{d}}^2 \to 0$; as $B \to \infty$, for $\mu_{\mathrm{d}} > 0$, $P(+B) \to 1$ and $\mathbb{E}[T_{\mathrm{hit}}] \approx B/\mu_{\mathrm{d}}$.)*

### Worked Example 21.4 — Neuroscience Calculations (RW, TD, HH, Cue Integration, SDT & DDM)

1. **Rescorla–Wagner ($\eta = 0.2$).**
   - *Acquisition ($u = 1, w_0 = 0$):* Trial 1: $\delta = 1.0, w_1 = \mathbf{0.200}$; Trial 2: $\delta = 0.8, w_2 = \mathbf{0.360}$; Trial 3: $\delta = 0.64, w_3 = \mathbf{0.488}$ ($= 1 - 0.8^3$).
   - *Extinction ($u = 0, w_0 = 1$):* Trial 1: $\delta = -1.0, w_1 = \mathbf{0.800}$; Trial 2: $\delta = -0.8, w_2 = \mathbf{0.640}$; Trial 3: $\delta = -0.64, w_3 = \mathbf{0.512}$ ($= 0.8^3$).
   - *Partial reinforcement ($p = 0.6, \eta = 0.2$):* $\mathbb{E}[w_\infty] = \mathbf{0.600}$, $\mathrm{Var}[w_\infty] = \frac{0.2}{1.8}(0.6)(0.4) = \mathbf{0.026667}$ ($\mathrm{std} = \mathbf{0.1633}$). *(200k-step MC check: mean $0.59943$, var $0.02663$.)*
2. **Tapped-delay-line TD ($\gamma = 1, \eta = 0.2$; CS at $t = 0$, US $= 1$ at $t = 2$, $w(\tau) = 0$ initially):**
   - Trial 1: $\boldsymbol{\delta} = (0.00, 0.00, \mathbf{1.00}) \implies \mathbf{w} = (0.000, 0.000, \mathbf{0.200})$.
   - Trial 2: $\boldsymbol{\delta} = (0.00, \mathbf{0.20}, 0.80) \implies \mathbf{w} = (0.000, \mathbf{0.040}, 0.360)$.
   - Trial 3: $\boldsymbol{\delta} = (\mathbf{0.04}, 0.32, 0.64) \implies \mathbf{w} = (\mathbf{0.008}, 0.104, 0.488)$.
   The RPE visibly marches **backward** from the reward ($t = 2$) toward the CS onset ($t = 0$) trial by trial!
3. **Hodgkin–Huxley instantaneous currents** ($V_m = -50\,\mathrm{mV}$, $C_m = 1\,\mu\mathrm{F/cm^2}$, $\bar{g}_{\mathrm{K}^+} = 36$, $\bar{g}_{\mathrm{Na}^+} = 120$, $g_{\mathrm{Cl}^-} = 0.3\,\mathrm{mS/cm^2}$, $E_{\mathrm{K}^+} = -77$, $E_{\mathrm{Na}^+} = +50$, $E_{\mathrm{Cl}^-} = -54.4\,\mathrm{mV}$, $m = 0.25, h = 0.50, n = 0.35$):
   - $g_{\mathrm{K}^+} = 36(0.35^4) = 0.54022\,\mathrm{mS/cm^2} \implies I_{\mathrm{K}^+} = 0.54022(27) = +14.5861\,\mu\mathrm{A/cm^2}$.
   - $g_{\mathrm{Na}^+} = 120(0.25^3)(0.50) = 0.93750\,\mathrm{mS/cm^2} \implies I_{\mathrm{Na}^+} = 0.93750(-100) = -93.7500\,\mu\mathrm{A/cm^2}$.
   - $I_{\mathrm{Cl}^-} = 0.3(4.4) = +1.3200\,\mu\mathrm{A/cm^2} \implies dV_m/dt = -(14.5861 - 93.7500 + 1.3200) = \mathbf{+77.8439\,\mathrm{mV/ms}}$ (rapid depolarizing upstroke!).
4. **Multisensory Bayesian cue integration:** visual $(s_V = 10^\circ, \sigma_V = 3^\circ)$ + vestibular $(s_A = 14^\circ, \sigma_A = 4^\circ)$:
   - $\sigma_V^{-2} = \frac{1}{9}$, $\sigma_A^{-2} = \frac{1}{16} \implies \sigma_{\mathrm{post}}^2 = \frac{144}{25} = \mathbf{5.76}$ ($\sigma_{\mathrm{post}} = \mathbf{2.40^\circ} < 3^\circ$).
   - Weights: $w_V = \mathbf{0.64}$, $w_A = \mathbf{0.36} \implies \mu_{\mathrm{post}} = 0.64(10) + 0.36(14) = \mathbf{11.44^\circ}$.
5. **Optimal SDT threshold:** $v_{11} = 0, v_{12} = -2, v_{21} = -5, v_{22} = 10$, priors $P(H_1) = 0.7, P(H_2) = 0.3$:
   - $\mathrm{LPR}_{\mathrm{thr}} = \ln\frac{2}{15} = \mathbf{-2.014903\,\mathrm{nats}}$; prior log-odds $= \ln\frac{0.3}{0.7} = \mathbf{-0.847298\,\mathrm{nats}}$.
   - $\mathrm{LLR}_{\mathrm{thr}} = -2.014903 - (-0.847298) = \mathbf{-1.167605\,\mathrm{nats}}$ (likelihood ratio $\frac{7}{22.5} = 0.311111$).
   - For equal-variance Gaussian $d' = 2.0$: $\theta^*/\sigma = 1.0 + \frac{-1.167605}{2.0} = \mathbf{0.416197}$, giving $\mathrm{HR} = 1 - \Phi(0.416197 - 2) = \mathbf{0.9434}$ and $\mathrm{FAR} = 1 - \Phi(0.416197) = \mathbf{0.3386}$.
6. **DDM exact vs. Euler–Maruyama MC** ($\mu_{\mathrm{d}} = 0.5, \sigma_{\mathrm{d}} = 1.0, B = 1.0, z_0 = 0$):
   - Exact: $\kappa B = \frac{2(0.5)(1.0)}{1.0} = 1.0 \implies P(+B) = (1 + e^{-1})^{-1} = \mathbf{0.731059}$; $\mathbb{E}[T_{\mathrm{hit}}] = \frac{1.0}{0.5}\tanh(0.5) = \mathbf{0.924234\,\mathrm{s}}$.
   - 4,000-trial Euler–Maruyama MC ($\Delta t = 0.002\,\mathrm{s}$): $P(+B) = \mathbf{0.7408}$, $\mathbb{E}[T_{\mathrm{hit}}] = \mathbf{0.9700\,\mathrm{s}}$ (discrete overshoot adds $\mathcal{O}(\sqrt{\Delta t})$ to mean RT!).

---

## Companion Lab `L27` — Tabular RL & Continuous Control (`gymnasium` Mountain Car)

> **Sources:** `MLMI/MLMI7_Reinforcement_Learning_and_Decision_Making` (Algorithms 21.1–21.6), `mlphysical/_notebooks/06-02-multifidelity.ipynb` (Mountain Car section)
> **Stack:** **Modernized** Python 3.12 (`gymnasium`, `numpy`, `matplotlib`; replaces deprecated `gym`) — **`[RUNTIME UNVERIFIED — offline VM]`**
> **Errata Fixed in This Lab:** `E-P1-02` (`gym` $\to$ `gymnasium` `reset() -> (obs, info)` and `step() -> (obs, reward, terminated, truncated, info)` API), `E-P0-20` (explicit surrogate-identity guard preventing stale `model_emukit` bug), `E-P1-17` (fixed `MLMI7` `image03`–`12` pseudocode, incl. Dyna-Q real-state preservation). *(Full multi-fidelity GP emulator BO completes in Chapter 24 / `L30`.)*

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — 4×4 Gridworld with Inner Wall (PI, VI, SARSA, Q-Learning, Expected SARSA, Dyna-Q):**
   - Build a deterministic `GridworldEnv` on states `0..15` (`start=0`, `goal=15`, `walls={5, 6}`, actions `{0: Up, 1: Right, 2: Down, 3: Left}`, reward `-1.0` per step, `0.0` at goal, `gamma=0.95`).
   - Implement `policy_iteration(env)` and `value_iteration(env, tol=1e-12)` returning `(V, pi)` with shapes `V: (16,)`, `pi: (16,)`.
   - Implement `run_tabular_td(env, algo, episodes=100, n_plan=0, seed=42)` supporting `algo in {"sarsa", "qlearn", "esarsa"}` plus `n_plan > 0` for Tabular Dyna-Q.
   - *Expected shapes:* `Q: (16, 4)`, `ep_steps: (episodes,)`.
   - *Hint:* For Dyna-Q planning, draw `(ps, pa)` into *separate* variables so you never overwrite the agent's live state `s`! Never bootstrap past `terminated=True`.

2. **Milestone 2 — Modernized `gymnasium` `MountainCarContinuous-v0` Rollout Wrapper:**
   - Implement `make_mountain_car(seed=0)` using `gymnasium.make("MountainCarContinuous-v0")` (with a pure-NumPy physics fallback for offline verification).
   - Implement `rollout_linear_policy(env, theta, max_steps=500, seed=0)` accepting `theta: (3,)` for `u = clip(theta[0] + theta[1]*p + theta[2]*v, -1.0, 1.0)` and unpacking `obs, reward, terminated, truncated, info = env.step(action)`.
   - Compare a random linear policy against an energy-pumping heuristic (`u = clip(25.0 * v, -1.0, 1.0)` and bang-bang `u = +1.0 if v >= 0 else -1.0`) over 20 seeded initial states.
   - *Expected shapes:* `obs: (2,)`, `action: (1,)` (`dtype=np.float32`).
   - *Hint:* `MountainCarContinuous-v0` stops episodes on `terminated or truncated`, whereas TD bootstrapping masks out **only** `terminated`!

3. **Milestone 3 — Separate Verification Checks:**
   - Assert Bellman optimality residual `max_s |(T* V)(s) - V(s)| < 1e-6` and `||V_PI - V_VI||_inf < 1e-6`.
   - Assert all 4 model-free agents recover the optimal 6-step greedy path (`0 -> 4 -> 8 -> 12 -> 13 -> 14 -> 15` or equivalent length 6) and Dyna-Q (`n_plan=10`) cuts early-episode mean steps over the first 10 episodes by at least 30% versus Q-learning (`n_plan=0`).
   - Assert the heuristic controller solves `20/20` Mountain Car rollouts with mean return `> +85.0`.
   - Assert `verify_surrogate_binding(bo_model, acq_model)` raises `ValueError` if a stale model object is passed (`E-P0-20` regression test).

---

### Verification & Reference `SOLUTIONS` — Lab `L27`

*(Third-party runtime execution tagged `[RUNTIME UNVERIFIED — offline VM]`; syntax verified via `ast.parse` and `py_compile`. All tabular RL and Mountain Car physics logic was independently verified in pure Python 3 stdlib.)*

```python
# L27_solutions.py — Modernized Tabular RL & gymnasium Mountain Car Lab
# [RUNTIME UNVERIFIED — offline VM]
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

try:
    import gymnasium as gym
except ImportError:
    gym = None  # Offline fallback uses MountainCarPhysicsEnv below


# ---------------------------------------------------------------------------
# Milestone 1: 4x4 Gridworld & Tabular DP / TD / Dyna-Q
# ---------------------------------------------------------------------------

class GridworldEnv:
    """Deterministic 4x4 Gridworld with inner wall {5, 6}, goal=15."""

    ACTIONS: List[Tuple[int, int]] = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, gamma: float = 0.95) -> None:
        self.n_grid = 4
        self.n_states = 16
        self.n_actions = 4
        self.start = 0
        self.goal = 15
        self.walls = {5, 6}
        self.gamma = gamma
        self.active_states = [
            s for s in range(self.n_states)
            if s != self.goal and s not in self.walls
        ]
        self.state = self.start

    def reset(self) -> int:
        self.state = self.start
        return self.state

    def transition(self, s: int, a: int) -> Tuple[int, float, bool]:
        """Pure transition model (used by DP and step())."""
        if s == self.goal:
            return self.goal, 0.0, True
        r, c = divmod(s, self.n_grid)
        dr, dc = self.ACTIONS[a]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.n_grid and 0 <= nc < self.n_grid:
            ns = nr * self.n_grid + nc
            if ns in self.walls:
                ns = s
        else:
            ns = s
        if ns == self.goal:
            return ns, 0.0, True
        return ns, -1.0, False

    def step(self, a: int) -> Tuple[int, float, bool]:
        ns, rew, terminated = self.transition(self.state, a)
        self.state = ns
        return ns, rew, terminated


def bellman_optimality_residual(env: GridworldEnv, V: np.ndarray) -> float:
    """Return ||T* V - V||_inf over all active states."""
    res = 0.0
    for s in env.active_states:
        q_vals = [
            rew + (0.0 if done else env.gamma * V[ns])
            for a in range(env.n_actions)
            for ns, rew, done in [env.transition(s, a)]
        ]
        res = max(res, abs(max(q_vals) - float(V[s])))
    return res


def policy_iteration(
    env: GridworldEnv, tol: float = 1e-12, max_iter: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Policy Iteration returning V: (16,), pi: (16,)."""
    V = np.zeros(env.n_states, dtype=np.float64)
    pi = np.ones(env.n_states, dtype=np.int64)
    for _ in range(max_iter):
        # Policy evaluation
        for _ in range(1000):
            delta = 0.0
            for s in env.active_states:
                ns, rew, done = env.transition(s, int(pi[s]))
                v_new = rew + (0.0 if done else env.gamma * float(V[ns]))
                delta = max(delta, abs(v_new - float(V[s])))
                V[s] = v_new
            if delta < tol:
                break
        # Policy improvement
        stable = True
        for s in env.active_states:
            old_a = int(pi[s])
            q_vals = [
                rew + (0.0 if done else env.gamma * float(V[ns]))
                for a in range(env.n_actions)
                for ns, rew, done in [env.transition(s, a)]
            ]
            best_a = int(np.argmax(q_vals))
            pi[s] = best_a
            if best_a != old_a:
                stable = False
        if stable:
            break
    return V, pi


def value_iteration(
    env: GridworldEnv, tol: float = 1e-12, max_iter: int = 1000
) -> Tuple[np.ndarray, np.ndarray]:
    """Value Iteration returning V: (16,), pi: (16,)."""
    V = np.zeros(env.n_states, dtype=np.float64)
    for _ in range(max_iter):
        V_new = V.copy()
        delta = 0.0
        for s in env.active_states:
            q_vals = [
                rew + (0.0 if done else env.gamma * float(V[ns]))
                for a in range(env.n_actions)
                for ns, rew, done in [env.transition(s, a)]
            ]
            V_new[s] = max(q_vals)
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        if delta < tol:
            break
    pi = np.zeros(env.n_states, dtype=np.int64)
    for s in env.active_states:
        q_vals = [
            rew + (0.0 if done else env.gamma * float(V[ns]))
            for a in range(env.n_actions)
            for ns, rew, done in [env.transition(s, a)]
        ]
        pi[s] = int(np.argmax(q_vals))
    return V, pi


def _eps_greedy(q_row: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(q_row.shape[0]))
    max_q = np.max(q_row)
    best = np.flatnonzero(q_row == max_q)
    return int(rng.choice(best))


def run_tabular_td(
    env: GridworldEnv,
    algo: str = "qlearn",
    episodes: int = 100,
    alpha: float = 0.5,
    eps: float = 0.1,
    n_plan: int = 0,
    max_steps: int = 200,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run SARSA, Q-learning, Expected SARSA, or Tabular Dyna-Q.

    Returns Q: (16, 4) and ep_steps: (episodes,).
    """
    if algo not in {"sarsa", "qlearn", "esarsa"}:
        raise ValueError(f"Unknown algo={algo!r}")
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions), dtype=np.float64)
    model: Dict[Tuple[int, int], Tuple[float, int, bool]] = {}
    observed: List[Tuple[int, int]] = []
    ep_steps = np.zeros(episodes, dtype=np.int64)

    for ep in range(episodes):
        s = env.reset()
        a = _eps_greedy(Q[s], eps, rng)
        for t in range(1, max_steps + 1):
            if algo != "sarsa":
                a = _eps_greedy(Q[s], eps, rng)
            ns, rew, terminated = env.step(a)

            if algo == "sarsa":
                na = _eps_greedy(Q[ns], eps, rng) if not terminated else 0
                target = rew + (0.0 if terminated else env.gamma * Q[ns, na])
                Q[s, a] += alpha * (target - Q[s, a])
                s, a = ns, na
            elif algo == "qlearn":
                target = rew + (0.0 if terminated else env.gamma * np.max(Q[ns]))
                Q[s, a] += alpha * (target - Q[s, a])
                if n_plan > 0:
                    if (s, a) not in model:
                        observed.append((s, a))
                    model[(s, a)] = (rew, ns, terminated)
                    for _ in range(n_plan):
                        # Separate planning vars prevent clobbering live state s!
                        idx = int(rng.integers(len(observed)))
                        ps, pa = observed[idx]
                        pr, pns, pterm = model[(ps, pa)]
                        ptarget = pr + (0.0 if pterm else env.gamma * np.max(Q[pns]))
                        Q[ps, pa] += alpha * (ptarget - Q[ps, pa])
                s = ns
            else:  # Expected SARSA (on-policy under eps-greedy target)
                if terminated:
                    exp_q = 0.0
                else:
                    max_q = np.max(Q[ns])
                    best_mask = Q[ns] == max_q
                    probs = np.full(env.n_actions, eps / env.n_actions)
                    probs[best_mask] += (1.0 - eps) / float(np.sum(best_mask))
                    exp_q = float(np.dot(probs, Q[ns]))
                target = rew + env.gamma * exp_q
                Q[s, a] += alpha * (target - Q[s, a])
                s = ns

            if terminated:
                ep_steps[ep] = t
                break
        else:
            ep_steps[ep] = max_steps

    return Q, ep_steps


# ---------------------------------------------------------------------------
# Milestone 2: Modernized gymnasium MountainCarContinuous-v0 Wrapper
# ---------------------------------------------------------------------------

class MountainCarPhysicsEnv:
    """Exact MountainCarContinuous-v0 fallback matching gymnasium step API."""

    def __init__(self, max_episode_steps: int = 500) -> None:
        self.min_pos, self.max_pos = -1.2, 0.6
        self.max_speed = 0.07
        self.goal_pos = 0.45
        self.power = 0.0015
        self.max_episode_steps = max_episode_steps
        self._steps = 0
        self.state = np.array([-0.5, 0.0], dtype=np.float32)

    def reset(self, *, seed: int | None = None) -> Tuple[np.ndarray, dict]:
        rng = np.random.default_rng(seed)
        self._steps = 0
        p0 = float(rng.uniform(-0.6, -0.4))
        self.state = np.array([p0, 0.0], dtype=np.float32)
        return self.state.copy(), {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        u = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        p, v = float(self.state[0]), float(self.state[1])
        v = float(np.clip(v + self.power * u - 0.0025 * np.cos(3.0 * p), -self.max_speed, self.max_speed))
        p = float(np.clip(p + v, self.min_pos, self.max_pos))
        if p == self.min_pos and v < 0.0:
            v = 0.0
        self.state = np.array([p, v], dtype=np.float32)
        self._steps += 1
        terminated = bool(p >= self.goal_pos)
        truncated = bool(self._steps >= self.max_episode_steps and not terminated)
        reward = (100.0 if terminated else 0.0) - 0.1 * (u ** 2)
        return self.state.copy(), float(reward), terminated, truncated, {}


def make_mountain_car(max_episode_steps: int = 500):
    """Instantiate gymnasium MountainCarContinuous-v0 (E-P1-02 fix)."""
    if gym is not None:
        return gym.make("MountainCarContinuous-v0", max_episode_steps=max_episode_steps)
    return MountainCarPhysicsEnv(max_episode_steps=max_episode_steps)


def rollout_policy(
    env,
    policy_fn: Callable[[np.ndarray], float],
    max_steps: int = 500,
    seed: int = 0,
) -> Tuple[float, int, bool]:
    """Run one episode using the gymnasium (terminated, truncated) API."""
    obs, _ = env.reset(seed=seed)
    total_return = 0.0
    for step in range(1, max_steps + 1):
        u = float(np.clip(policy_fn(obs), -1.0, 1.0))
        action = np.array([u], dtype=np.float32)  # shape (1,)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_return += float(reward)
        if terminated or truncated:
            return total_return, step, bool(terminated)
    return total_return, max_steps, False


def verify_surrogate_binding(bo_model: object, acq_model: object) -> None:
    """Guard against E-P0-20 stale-model mismatch in dynamics-emulated BO."""
    if bo_model is not acq_model:
        raise ValueError(
            "E-P0-20 violation: ExpectedImprovement wraps a different model "
            "object than the BO loop surrogate!"
        )


# ---------------------------------------------------------------------------
# Milestone 3: Verification Suite
# ---------------------------------------------------------------------------

def run_verification_checks() -> None:
    env = GridworldEnv(gamma=0.95)
    V_pi, pi_pi = policy_iteration(env)
    V_vi, pi_vi = value_iteration(env)
    assert np.max(np.abs(V_pi - V_vi)) < 1e-10
    assert bellman_optimality_residual(env, V_pi) < 1e-6

    results = {}
    for name, algo, n_plan in [
        ("sarsa", "sarsa", 0),
        ("qlearn", "qlearn", 0),
        ("esarsa", "esarsa", 0),
        ("dynaq", "qlearn", 10),
    ]:
        Q, steps = run_tabular_td(env, algo=algo, episodes=100, n_plan=n_plan, seed=42)
        results[name] = (Q, steps)
        # Verify optimal 6-step greedy rollout
        s = env.reset()
        for t in range(1, 30):
            s, _, done = env.step(int(np.argmax(Q[s])))
            if done:
                assert t == 6, f"{name} took {t} steps instead of 6"
                break
        else:
            raise AssertionError(f"{name} greedy policy failed to reach goal")

    assert float(np.mean(results["dynaq"][1][:10])) < 0.7 * float(np.mean(results["qlearn"][1][:10]))

    mc_env = make_mountain_car(max_episode_steps=500)
    heur_returns = [
        rollout_policy(mc_env, lambda obs: 25.0 * float(obs[1]), seed=i)[0]
        for i in range(20)
    ]
    assert float(np.mean(heur_returns)) > 85.0

    # Regression check for E-P0-20
    stale, fresh = object(), object()
    try:
        verify_surrogate_binding(fresh, stale)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected E-P0-20 guard to raise ValueError")
    verify_surrogate_binding(fresh, fresh)


if __name__ == "__main__":
    run_verification_checks()
    print("Lab L27 verification checks passed!")
```

**Pure-Python Offline Benchmark Outputs (Verified):**
- **Gridworld (`gamma=0.95`, walls `{5, 6}`):** `||V_PI - V_VI||_inf = 0.00e+00`, `V*(0) = -4.524381`, VI converged in 6 sweeps. Over 100 episodes (`seed=42`):
  - `SARSA`: first-10 mean `22.1` steps → last-10 mean `6.8` steps (optimal greedy path `6`).
  - `Q-learning`: first-10 mean `22.4` steps → last-10 mean `6.6` steps (optimal greedy path `6`).
  - `Expected SARSA`: first-10 mean `21.2` steps → last-10 mean `6.4` steps (optimal greedy path `6`).
  - `Dyna-Q (n=10)`: first-10 mean **`12.6` steps** → last-10 mean `6.5` steps (optimal greedy path `6`; **44% fewer steps** in the first 10 episodes!).
- **`MountainCarContinuous-v0` (20 seeds, `max_steps=500`):**
  - Random linear policy: solved **`4/20`**, mean return **`+2.22`**, mean steps `453.6`.
  - Linear velocity heuristic $u = \operatorname{clip}(25 v, -1, 1)$: solved **`20/20`**, mean return **`+94.94`**, mean steps `185.2`.
  - Bang-bang velocity heuristic $u = \operatorname{sign}(v)$: solved **`20/20`**, mean return **`+89.34`**, mean steps **`106.6`** (faster, higher energy penalty $-0.1 u^2$).

---

## `21.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! Six Classic RL & Neuroscience Exam Pitfalls**
> 1. ***In vivo* vs. *in vitro* swap (`E-P0-12`):** `3G3/Learning and Memory.md` L160/L167 swaps them! Remember: ***in vivo*** = *living organism* (behaving or anaesthetized); ***in vitro*** = *in glass / dish* (brain slice or cell culture).
> 2. **Maximization bias & the Deadly Triad:** $\mathbb{E}[\max_a \hat{Q}] \ge \max_a \mathbb{E}[\hat{Q}]$ inflates Q-learning targets when estimates are noisy; combining function approximation + bootstrapping + off-policy updates can diverge without replay buffers and target networks.
> 3. **`terminated` vs. `truncated` bootstrapping bug (`E-P1-02`):** In `gymnasium`, only mask out the bootstrap term $\gamma V(s')$ when `terminated=True` (absorbing goal/failure). Setting the target to `r` on `truncated=True` (arbitrary time limit) silently alters the MDP into a finite-horizon problem!
> 4. **Stale surrogate in dynamics-emulated BO (`E-P0-20`):** Always confirm `ExpectedImprovement` wraps the *same* GP instance passed to `BayesianOptimizationLoop` (`bo_model is acq_model`).
> 5. **Dyna-Q live-state clobbering (`MLMI7` `image11.png`):** Simulated planning loops must use separate local variables `(ps, pa, pns)` — never overwrite the agent's current environment state `s`!
> 6. **Sign errors in gradients & cost-vs-reward duality:** `3G3` L420/L433 drops the minus sign on $-\partial E/\partial w$; `4F3` minimizes cost ($\min_u, c_t$) whereas standard RL maximizes reward ($\max_a, r_t$). Always check the sign of your TD update before running!

### Q1 *(Discounted Return Bound & Truncation Error)*
An agent receives bounded rewards $|r_t| \le 5$ with discount $\gamma = 0.96$. Find the maximum possible absolute return $|G_t|$ and the maximum truncation error from stopping at $T = 50$ steps.

**Worked Answer:**
$$|G_t| \le \frac{R_{\max}}{1 - \gamma} = \frac{5}{0.04} = \mathbf{125.0}, \qquad \left|G_t - \sum_{k=0}^{49} \gamma^k r_{t+k+1}\right| \le \frac{5 \times 0.96^{50}}{0.04} = \mathbf{16.2357}.$$

### Q2 *(Exact 2-State Bellman Matrix Solve)*
In a 2-state Markov Reward Process with $\gamma = 0.5$, $P(s_0 \mid s_0) = 0.5$, $P(s_1 \mid s_0) = 0.5$, $r(s_0) = 2$; and $P(s_0 \mid s_1) = 0.2$, $P(s_1 \mid s_1) = 0.8$, $r(s_1) = 0$, find $\mathbf{v}^\pi = (V^\pi(s_0), V^\pi(s_1))^\top$.

**Worked Answer:** Form $(\mathbf{I}_2 - \gamma \mathbf{P}^\pi)\mathbf{v}^\pi = \mathbf{r}^\pi$:
$$\begin{bmatrix} 0.75 & -0.25 \\ -0.10 & 0.60 \end{bmatrix} \begin{bmatrix} V(s_0) \\ V(s_1) \end{bmatrix} = \begin{bmatrix} 2 \\ 0 \end{bmatrix}.$$
Determinant $= 0.75(0.60) - (-0.25)(-0.10) = 0.45 - 0.025 = 0.425$. Inverting gives:
$$V(s_0) = \frac{0.60(2)}{0.425} = \frac{48}{17} \approx \mathbf{2.823529}, \qquad V(s_1) = \frac{0.10(2)}{0.425} = \frac{8}{17} \approx \mathbf{0.470588}.$$

### Q3 *(Value Iteration Stopping Criterion)*
Value Iteration with $\gamma = 0.9$ stops when $\|V_{k+1} - V_k\|_\infty = 0.05$. Bound $\|V_{k+1} - V^*\|_\infty$.

**Worked Answer:** By Theorem 21.1(2) and Theorem 21.3:
$$\|V_{k+1} - V^*\|_\infty \le \frac{\gamma}{1 - \gamma}\,\|V_{k+1} - V_k\|_\infty = \frac{0.9}{0.1}(0.05) = \mathbf{0.45}.$$

### Q4 *(Off-Policy Importance Sampling Ratio)*
For a 3-step trajectory suffix $(t, t+1, t+2)$ where a deterministic target policy agrees with every action ($\pi(a_k \mid s_k) = 1$) and the behaviour policy plays uniformly over 4 actions ($\mu(a_k \mid s_k) = 0.25$), compute the IS ratio $\rho_{t:t+2}$.

**Worked Answer:**
$$\rho_{t:t+2} = \prod_{k=t}^{t+2} \frac{\pi(a_k \mid s_k)}{\mu(a_k \mid s_k)} = \left(\frac{1}{0.25}\right)^3 = 4^3 = \mathbf{64.0}.$$
*(This exponential $4^L$ blow-up explains why ordinary IS suffers severe variance on long trajectories!)*

### Q5 *(Q-Learning vs. SARSA vs. Expected SARSA)*
Given $(s, a, r = 2, s', a' = 1)$ with $Q(s, a) = 1$, $\gamma = 0.9$, $\alpha = 0.4$, $Q(s', \cdot) = (10, 4, 1)$ over $A = 3$ actions, and $\varepsilon = 0.3$ $\varepsilon$-greedy policy, compute the updated $Q(s, a)$ under Q-learning, SARSA, and Expected SARSA.

**Worked Answer:**
- **Q-learning:** $Q_{\text{new}} = 1 + 0.4(2 + 0.9 \times 10 - 1) = 1 + 0.4(10) = \mathbf{5.00}$.
- **SARSA** ($a' = 1 \implies Q = 4$): $Q_{\text{new}} = 1 + 0.4(2 + 0.9 \times 4 - 1) = 1 + 0.4(4.6) = \mathbf{2.84}$.
- **Expected SARSA:** $\pi(a \mid s') = (0.8, 0.1, 0.1)$, so $\mathbb{E}_\pi[Q(s', \cdot)] = 0.8(10) + 0.1(4) + 0.1(1) = 8.50$, giving $Q_{\text{new}} = 1 + 0.4(2 + 0.9 \times 8.50 - 1) = 1 + 0.4(8.65) = \mathbf{4.46}$.

### Q6 *(Exact Maximization Bias for Two Gaussian Actions)*
Two actions have identical true value $Q^*(s, a_1) = Q^*(s, a_2) = 0$, and their estimates are independent $\hat{Q}_1, \hat{Q}_2 \sim \mathcal{N}(0, \sigma^2)$ with $\sigma = 1$. Compute the exact maximization bias $\mathbb{E}[\max(\hat{Q}_1, \hat{Q}_2)]$.

**Worked Answer:** Write $\max(Z_1, Z_2) = \frac{1}{2}(Z_1 + Z_2 + |Z_1 - Z_2|)$. Since $D = Z_1 - Z_2 \sim \mathcal{N}(0, 2\sigma^2)$ and $\mathbb{E}[|D|] = \sqrt{2/\pi}\,\mathrm{Std}[D] = \sqrt{2/\pi}\cdot\sqrt{2}\,\sigma = 2\sigma/\sqrt{\pi}$:
$$\mathbb{E}[\max(\hat{Q}_1, \hat{Q}_2)] = \frac{\sigma}{\sqrt{\pi}} = \frac{1}{\sqrt{\pi}} \approx \mathbf{+0.564190}.$$

### Q7 *(DQN Reward-Max vs. `4F3` Cost-Min Sign Duality)*
At a non-terminal transition with $\gamma = \lambda = 0.9$, suppose reward $r = -3$ and $\max_{a'} Q_{\mathrm{rew}}(s', a') = -2$. Show that `4F3`'s cost-minimization target with $c = -r = +3$ and $Q_{\mathrm{cost}} = -Q_{\mathrm{rew}}$ is the exact negation.

**Worked Answer:**
$$y_{\mathrm{rew}} = -3 + 0.9(-2) = \mathbf{-4.80}, \qquad y_{\mathrm{cost}} = +3 + 0.9\min_{u'} Q_{\mathrm{cost}}(s', u') = +3 + 0.9(+2) = \mathbf{+4.80} = -y_{\mathrm{rew}}.$$
(Because $\min_u (-f(u)) = -\max_u f(u)$, greedy actions coincide identically!)

### Q8 *(Rescorla–Wagner Partial Reinforcement)*
Under partial reinforcement $u \sim \mathrm{Bernoulli}(0.4)$ with learning rate $\eta = 0.25$, find the asymptotic mean and stationary variance of $w_\infty$.

**Worked Answer:**
$$\mathbb{E}[w_\infty] = p = \mathbf{0.40}, \qquad \mathrm{Var}[w_\infty] = \frac{\eta}{2 - \eta}\,p(1 - p) = \frac{0.25}{1.75}(0.4)(0.6) = \frac{0.06}{1.75} = \mathbf{0.034286}$$
($\mathrm{Std}[w_\infty] = \mathbf{0.185164}$).

### Q9 *(Multisensory Cue Integration)*
Two independent cues give $s_1 = 20, \sigma_1 = 2$ and $s_2 = 26, \sigma_2 = 4$ (flat prior). Find the Bayes-optimal posterior mean $\mu_{\mathrm{post}}$ and standard deviation $\sigma_{\mathrm{post}}$.

**Worked Answer:** Precisions are $1/4 = 0.25$ and $1/16 = 0.0625$ (sum $= 5/16 = 0.3125$). Thus:
$$\sigma_{\mathrm{post}}^2 = \frac{16}{5} = \mathbf{3.20}, \quad \sigma_{\mathrm{post}} = \mathbf{1.7889}, \quad \mu_{\mathrm{post}} = \frac{4}{5}(20) + \frac{1}{5}(26) = \mathbf{21.20}.$$

### Q10 *(DDM Accuracy & Mean Reaction Time)*
For a symmetric-bound DDM starting at $z_0 = 0$ with drift $\mu_{\mathrm{d}} = 0.3\,\mathrm{s}^{-1}$, diffusion $\sigma_{\mathrm{d}} = 0.6\,\mathrm{s}^{-1/2}$, and bound $B = 0.9$, compute exact accuracy $P(+B)$ and mean decision time $\mathbb{E}[T_{\mathrm{hit}}]$.

**Worked Answer:** First compute $\frac{\mu_{\mathrm{d}} B}{\sigma_{\mathrm{d}}^2} = \frac{0.3 \times 0.9}{0.36} = 0.75$ and $\frac{2\mu_{\mathrm{d}} B}{\sigma_{\mathrm{d}}^2} = 1.50$:
$$P(+B) = \frac{1}{1 + e^{-1.50}} = \mathbf{0.817574}, \qquad \mathbb{E}[T_{\mathrm{hit}}] = \frac{0.9}{0.3}\tanh(0.75) = 3.0 \times 0.635149 = \mathbf{1.905447\,\mathrm{s}}.$$

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/MLMI7_Reinforcement_Learning_and_Decision_Making/` | **1 `.ipynb`** (`Lecture_Summary.ipynb`, 20 cells) + **10 PNGs visually transcribed** (`image03.png`–`image12.png`) | `image01.png`, `image02.png`, `figures.pptx`, `~$figures.pptx` (lock file), `.ipynb_checkpoints/` (4 files + checkpoints) |
| `MLMI/4G3_Computational_Neuroscience/` | **2 `.ipynb`** (`0_Introduction.ipynb`, 3 cells; `1_Reinforcement_Learning.ipynb`, 7 cells) | **7 PNGs** (`image0_01`–`0_02`, `image1_01`–`1_05`), `figures.pptx`, `~$figures.pptx` (lock file), `.ipynb_checkpoints/` |
| `IIB-Notes/4F3-notes/` | **RL chapter in `main.tex`** (L935–L1051, diff-verified identical to `detailed.tex` Ch. 3) | `detailed.pdf`, `main.pdf`, `figs/{lft,pol_iteration,red_horizon}.png`, `Icon\r` |
| `Part-IIA-Notes/3G3-Introduction to Neuroscience/` | **2 `.md` files** (`Learning and Memory.md`, 465 L; `Perception and Action.md`, 352 L) | **53 PNGs** (29 in `assets/Learning and Memory/`, 24 in `assets/Perception and Action/`) |
| `mlphysical/` | **`_notebooks/06-02-multifidelity.ipynb`** (280 cells; Mountain Car cells 168–272 audited), **`_lamd/multifidelity.md`** (154 L), **`_lectures/04-02-reinforcement-learning.html`** (42 L stub), **`slides/l48-mlpw-08.pdf`** (text extracted via Python `zlib` across 45 slides) | Visual figures/diagrams inside `l48-mlpw-08.pdf` and external `mountain_car.py` download URL (re-implemented from exact `MountainCarContinuous-v0` physics in `L27`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 21 |
|---|---|---|
| `E-P0-12` | `Part-IIA-Notes/3G3-Introduction to Neuroscience/Learning and Memory.md` L160 & L167 | Fixed swapped *in vivo* / *in vitro* definitions in **§21.4.1** and **Watch Out! #1** (*in vivo* = living organism; *in vitro* = slice / dish). |
| `E-P0-20` | `mlphysical/_notebooks/06-02-multifidelity.ipynb` Cells 255 & 258 | Flagged stale `model_emukit` passed to `ExpectedImprovement` in dynamics-emulated BO (**§21.3.4**, **Watch Out! #4**); added `verify_surrogate_binding` regression guard in **Lab `L27`**. |
| `E-P1-02` | `mlphysical/_notebooks/06-02-multifidelity.ipynb` Cells 177–180, 215–216, 265–266 | Modernized `gym` $\to$ **`gymnasium`** (`reset() -> (obs, info)` and `step() -> (obs, reward, terminated, truncated, info)`) in **Lab `L27`** and flagged `terminated` vs `truncated` bootstrap rule (**Watch Out! #3**). |
| `E-P1-17` | `MLMI/MLMI7_Reinforcement_Learning_and_Decision_Making/images/image03.png`–`image12.png` | Visually inspected and transcribed all 10 algorithm/architecture figures into clean Algorithms `21.1`–`21.6` (patching off-by-one/variable bugs logged in §C below). |

### C. Additional Inline Mathematical, Pseudocode & Notation Typos Corrected Directly from Source
- **`MLMI/MLMI7/Lecture_Summary.ipynb`:** Cell 3 missing factor $r$ in numerator of $r(s, a, s') = \sum_r r p(r \mid s, a, s')$; Cell 4 mixes $\pi(a, s)$ and $\pi(s', a')$ (standardized to $\pi(a \mid s)$); Cell 6 Policy Improvement sums over `s,r` instead of `s',r`; Cell 16 Expected SARSA omits $r_{t+1} + \gamma$ in line 1 of the update; Cell 18 duplicates section number `4.4` (should be `4.6`).
- **`MLMI/MLMI7/images/`:** `image06.png` L11 writes deterministic $\pi(s) = \arg\max_a Q$ while L5 acts $\varepsilon$-greedily; `image07.png` L5 starts `t = T` (should be `T - 1`), L9 uses $\pi(s)$ (should be $\pi(s_t)$), L13 uses $\mu(a_t, s_t)$ (should be $\mu(a_t \mid s_t)$); `image11.png` L9/L12 overwrites live state `s` during Dyna-Q planning (separated into `ps, pa, pns`); `image12.png` overloads `P` for both priority and transition probability (renamed to urgency $\rho$) and omits the $n_{\mathrm{plan}}$ cap on queue pops.
- **`MLMI/4G3_Computational_Neuroscience/1_Reinforcement_Learning.ipynb`:** Cell 1 writes finite-horizon sum upper bound $\infty$ instead of $T - t$; Cell 3 uses $\pi(s, a)$ (standardized to $\pi(a \mid s)$) and says Bellman optimality is "useful only when there is no information on transition & reward prob." (backwards — solving it requires the model!).
- **`IIB-Notes/4F3-notes/main.tex`:** L939 starts finite-horizon cost at $k=1$ (should be $k=0$); L943 writes terminal cost $J_h(x_k)$ (should be $J_h(x_h)$); L981 mixes $\pi(s)$ and $c(x, u)$; L1032 writes $\arg\min_u Q(x_t, y)$ (should be $Q(x_t, u)$); L1045 writes $\Pi_w(x_t)$ inside the $k$-indexed mini-batch sum (should be $\Pi_w(x_k)$).
- **`Part-IIA-Notes/3G3-Introduction to Neuroscience/`:** `Learning and Memory.md` L160/L167 swaps *in vivo*/*in vitro* (`E-P0-12`); L344 labels CS $s_i$ "conditional response" (should be "conditioned stimulus"); L358/L438 uses $\epsilon$ for learning rate (renamed $\eta$); L420/L433 drops the minus sign on $-\partial E/\partial w_i(\tau)$. `Perception and Action.md` L19/L28 reuses $\lambda$ and $R$ (renamed $\lambda_m, R_{\mathrm{axon}}$); L295 writes `log` without base (explicitly **nats**, $\ln$).
- **`mlphysical/slides/l48-mlpw-08.pdf`:** Slide 38 writes `\arg\max_{a_1} Q_\theta(s_1, a_1)` inside the Q-learning squared error (should be `\max_{a_1}`); Slide 25 writes $\gamma \in (0, 1]$ for infinite-horizon return (requires $\gamma < 1$ for guaranteed convergence).

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy` nor `gymnasium` is installed on this VM (no `pip`/`apt`). Every numerical calculation in Worked Examples `21.0`–`21.4`, Lab `L27` benchmarks (4×4 Gridworld PI/VI/SARSA/Q-learning/Expected SARSA/Dyna-Q + 20-seed `MountainCarContinuous-v0` physics), and `Q1`–`Q10` was verified independently in pure Python 3.12 stdlib (`/tmp/m21_verify/verify_m21.py` — all assertions passed). `L27_solutions.py` was syntax-checked via `ast.parse` and `py_compile`; its third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
