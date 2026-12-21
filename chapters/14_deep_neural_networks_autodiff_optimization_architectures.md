# Chapter 14 — Deep Neural Networks, Autodiff, Optimization & Architectures

> **Module:** `M14` (Part IV — Deep Learning, CV & NLP) | **Difficulty:** Intermediate | **Estimated Reading Time:** 4.0 h | **Lab Time:** 4.0 h | **Companion Labs:** `L17` (*From-Scratch Backprop, Modular NumPy MLP & PyTorch Verification*) & `L18` (*Order-Selection Mixture, Conv-ELM & Prototypical Networks*)

### Prerequisites
- **Chapter 01 (`M01`):** matrix multiplication, transpose $\mathbf{A}^\top$, symmetric positive-definite matrices, eigenvalues, Euclidean and Frobenius norms ($\|\mathbf{x}\|_2, \|\mathbf{A}\|_F$), and rank-deficient / regularized least squares.
- **Chapter 04 (`M04`):** Shannon entropy, cross-entropy, KL divergence (in **nats** using $\ln$), and basic discrete convolution intuition.
- **Chapter 05 (`M05`):** multivariable gradients, Jacobians, Hessians, second-order Taylor expansions, SGD, Momentum, Adam with bias correction, and Newton–Raphson optimization.
- **Chapter 06 (`M06`):** linear/logistic/softmax regression, MLE vs. MAP (Ridge/L2 regularization), bias–variance trade-off, polynomial basis expansions, and strict train/validation/test separation.
- Everything additional — higher-order tensor Jacobians, vector–Jacobian products (VJPs), dual-number arithmetic, variance of independent sums, half-normal rectified second moments, and the Beta distribution for MixUp — is bridged self-contained in **§14.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Formulate **perceptrons** and **deep MLPs**, explain the **Universal Approximation Theorem (UAT)** and depth vs. width, demonstrate **3D XOR latent separability**, compare activations/pooling/**Mixture Density Networks (MDNs)**, formulate **targeted $L_2$ adversarial attacks**, and prove **vanishing/exploding gradient bounds**.
2. Contrast finite differences, symbolic differentiation, **forward-mode AD (dual numbers)**, and **reverse-mode AD (computation graphs & VJPs)**; derive and verify the **affine VJP**, **column-vector and batched matrix backpropagation** (with Softmax–CE cancellation), and **PyTorch `nn.Linear` transpose conventions**.
3. Derive **Xavier/LeCun and He initialization**, **BatchNorm** (forward, exact backward, Bessel test variance) vs. **LayerNorm**, **L2 weight decay**, **inverted Dropout**, **Newton / Levenberg–Marquardt / QuickProp**, **ResNet / Highway** gradient highways, the **Lottery Ticket Hypothesis**, and **Mixture of Experts (MoE) / Switch Transformer** routing.
4. Derive **differentiable polynomial order selection** (`SingleOrderChooser`), **Convolutional Extreme Learning Machines (ELMs)** with unpenalized-bias Ridge least squares and **MixUp**, and **Prototypical Networks** (including linear-classifier equivalence) vs. amortized **MetaLogisticRegression**.
5. Diagnose and resolve critical upstream bugs (including `E-P0-01`, `E-P0-14`, `E-P0-22`, `E-P0-27`, `E-P0-28`, and `E-P0-30`).
6. Complete **Companion Labs `L17` and `L18`** with finite-difference and PyTorch `autograd` verification checks.

---

## `14.0` Prerequisite Bridge: Tensor Jacobians, Chain Rule & Variance of Independent Sums

### Unified Notation Bridge

`M14` synthesizes Cambridge (`MLMI/4F10/02`, `Part-IIB/4F10.tex`), Imperial (`Maths-for-ML` §1.6), and UCL/CL (`comp0171`, `comp0137`, `comp0197`, `comp0168`, `dl_for_computer_vision`). All equations enforce `02_NOTATION_AND_ANNOTATIONS.md`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Scalars, column vectors, matrices | $x$, $\mathbf{x}, \mathbf{w}, \mathbf{b}, \boldsymbol{\theta}$, $\mathbf{W}^{(k)}, \mathbf{H}$ | `Maths-for-ML`: row vectors in §1.6, plain $W^{(k)}$; `4F10.tex`: $A, \phi_t$ |
| Batch-first matrices *(labs & batched backprop)* | $\mathbf{X}\in\mathbb{R}^{B\times D}$, $\mathbf{H}^{(k)}\in\mathbb{R}^{B\times n_k}$, $\mathbf{W}^{(k)}\in\mathbb{R}^{n_{k-1}\times n_k}$ | `Maths-for-ML`: $N$ batch size; `comp0137`: `W` augmented with bias row |
| PyTorch `nn.Linear` weight layout | $\mathbf{W}_{\text{pt}} = (\mathbf{W}^{(k)})^\top \in \mathbb{R}^{n_k \times n_{k-1}}$ | Implicit in `nn.Linear(in, out)` (`x @ W_pt.T + b`) |
| Transpose & Hadamard product | $\mathbf{A}^\top$, $\odot$ | `MLMI/4F10/02`: `^T`; `dl_for_cv`: `^{\mathrm{T}}` |
| Dataset, targets & counts | $\mathcal{D}=\{(\mathbf{x}_n, y_n)\}_{n=1}^N$; one-hot $\mathbf{y}_n\in\{0,1\}^K$; binary margin $y_n\in\{-1,+1\}$; batch size $B$ | `MLMI/4F10/02` & `comp0197`: $t_p, t_n$; `Maths-for-ML`: $d, N$ |
| Logarithm & entropy/loss units | $\ln$ (**nats** explicitly stated) | Sources write $\log$ without specifying base |
| Learning rate & momentum | $\eta_t$ (GD/SGD/Adam), $\beta_{\mathrm{mom}}$ (momentum) | `Maths-for-ML`: $\lambda$; `4F10.tex`: $\alpha$; `MLMI/4F10`: $\alpha$ |
| Regularization, damping & MixUp | $\lambda$ (L2 weight decay), $\lambda_{\mathrm{LM}}$ (Levenberg–Marquardt), $\lambda_{\mathrm{adv}}$ (adversarial), $\lambda_{\mathrm{mix}}$ (MixUp) | `Maths-for-ML`: $\alpha$; `MLMI/4F10`: $\nu$ (L2) and $\lambda$ (LM) |
| Adam moments | $\mathbf{m}_t, \mathbf{v}_t, \hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$ ($\beta_1=0.9, \beta_2=0.999$) | `4F10.tex`: $\beta, \gamma, \tilde{m}_t, \tilde{v}_t$ |
| Normalization affine params *(local scope)* | $\gamma_j, \beta_j$ (BatchNorm/LayerNorm scale & shift; disambiguated from RL discount $\gamma$ and Dirichlet $\beta$) | `4F10.tex`: omits scale/shift |
| Polynomial degree & feature count | Degree $M$ (exact order $m$), features $p_{\text{exact}}(D,m)$ and $p_{\le M}(D)$ | `comp0197/task1`: $M, p$ |

> **Convention Note:** In **theory derivations** (column-vector form), an affine layer writes $\mathbf{z}^{(k)} = \mathbf{W}^{(k)}\mathbf{h}^{(k-1)} + \mathbf{b}^{(k)}$ with $\mathbf{W}^{(k)}\in\mathbb{R}^{n_k\times n_{k-1}}$. In **batched matrix / NumPy / PyTorch labs**, inputs are stacked as rows $\mathbf{H}^{(k-1)}\in\mathbb{R}^{B\times n_{k-1}}$, so the layer computes $\mathbf{U}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}_{\text{row}}^{(k)} + \mathbf{1}_B(\mathbf{b}^{(k)})^\top$ with $\mathbf{W}_{\text{row}}^{(k)} = (\mathbf{W}^{(k)})^\top \in \mathbb{R}^{n_{k-1}\times n_k}$. Every equation explicitly states its convention.

### 1. Tensor Jacobians & Multivariable Chain Rule

Consider a differentiable map $\mathbf{f} : \mathbb{R}^{M\times N\times P} \to \mathbb{R}^{R\times S\times T}$. Its **Jacobian** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ collects the partial derivative of every output coordinate with respect to every input coordinate:
$$\left[\mathbf{J}_{\mathbf{f}}(\mathbf{x})\right]_{r,s,t,m,n,p} = \frac{\partial f_{r,s,t}(\mathbf{x})}{\partial x_{m,n,p}}, \qquad \mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{R\times S\times T\times M\times N\times P}.$$
For vector-valued maps $\mathbf{f} : \mathbb{R}^d \to \mathbb{R}^m$ and $\mathbf{g} : \mathbb{R}^m \to \mathbb{R}^p$, the **multivariable chain rule** states that the Jacobian of the composition $\mathbf{h}(\mathbf{x}) = \mathbf{g}(\mathbf{f}(\mathbf{x}))$ is the matrix product:
$$\mathbf{J}_{\mathbf{h}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{p\times d}.$$
For a scalar loss $J = \ell(\mathbf{u})$ with $\mathbf{u} = \mathbf{f}(\mathbf{x})$, the gradient is $\nabla_{\mathbf{x}} J = \mathbf{J}_{\mathbf{f}}(\mathbf{x})^\top \nabla_{\mathbf{u}} J \in \mathbb{R}^d$. For a composition of $L$ layers $\mathbf{h}^{(L)} = f_L \circ \cdots \circ f_1(\mathbf{x})$, the Jacobian is $\mathbf{J}_{f_L}\cdots \mathbf{J}_{f_1}$ — **matrix multiplication is associative**, so evaluating from right to left (forward-mode) vs. left to right (reverse-mode) yields the exact same derivative at vastly different computational costs (§14.2).

### 2. Hadamard Product, Frobenius Inner Product & Adjoint Identity

For two tensors $\mathbf{A}, \mathbf{B}$ of identical shape:
- **Hadamard (elementwise) product:** $(\mathbf{A}\odot\mathbf{B})_{ij} = A_{ij} B_{ij}$. For any vectors $\mathbf{u}, \mathbf{v}, \mathbf{w}\in\mathbb{R}^d$, $\mathbf{u}\odot\mathbf{v} = \mathrm{diag}(\mathbf{u})\mathbf{v}$ and $\mathbf{w}^\top(\mathbf{u}\odot\mathbf{v}) = (\mathbf{w}\odot\mathbf{u})^\top\mathbf{v}$.
- **Frobenius inner product:** $\langle \mathbf{A}, \mathbf{B}\rangle_F = \mathrm{tr}(\mathbf{A}^\top\mathbf{B}) = \sum_{i,j} A_{ij} B_{ij}$, inducing the Frobenius norm $\|\mathbf{A}\|_F = \sqrt{\langle\mathbf{A},\mathbf{A}\rangle_F}$.
- **Cyclic trace property (key for VJPs):** For compatible matrices $\mathbf{V}\in\mathbb{R}^{m\times 1}, \mathbf{X}\in\mathbb{R}^{n\times 1}, \mathbf{A}\in\mathbb{R}^{m\times n}$,
  $$\langle \mathbf{v}, (\delta\mathbf{A})\mathbf{x}\rangle = \mathbf{v}^\top(\delta\mathbf{A})\mathbf{x} = \mathrm{tr}\!\big(\mathbf{x}\mathbf{v}^\top\,\delta\mathbf{A}\big) = \mathrm{tr}\!\big((\mathbf{v}\mathbf{x}^\top)^\top\,\delta\mathbf{A}\big) = \langle \mathbf{v}\mathbf{x}^\top, \delta\mathbf{A}\rangle_F.$$
  Similarly, $\langle \mathbf{v}, \mathbf{A}\,\delta\mathbf{x}\rangle = \mathbf{v}^\top\mathbf{A}\,\delta\mathbf{x} = (\mathbf{A}^\top\mathbf{v})^\top\delta\mathbf{x} = \langle \mathbf{A}^\top\mathbf{v}, \delta\mathbf{x}\rangle$.

### 3. Variance of Independent Sums & Rectified Half-Normal Second Moment

Let $w_1,\dots,w_n$ and $x_1,\dots,x_n$ be mutually independent zero-mean random variables with variances $\sigma_w^2 = \mathrm{Var}[w_j]$ and $\sigma_x^2 = \mathrm{Var}[x_j]$, and let $u = \sum_{j=1}^n w_j x_j$. Then:
$$\mathbb{E}[u] = \sum_{j=1}^n \mathbb{E}[w_j]\mathbb{E}[x_j] = 0, \qquad \mathrm{Var}[u] = \mathbb{E}[u^2] = \sum_{j=1}^n \mathbb{E}[w_j^2]\mathbb{E}[x_j^2] + \sum_{j\neq k} \underbrace{\mathbb{E}[w_j w_k]}_{0}\mathbb{E}[x_j x_k] = n\,\sigma_w^2\,\sigma_x^2.$$
If $x_j$ is produced by a **ReLU** applied to a **symmetric zero-mean** pre-activation $z_j$ (so $x_j = \max(0, z_j)$ has density symmetric about $0$ before rectification):
$$\mathbb{E}[x_j^2] = \int_0^\infty z^2 p(z)\,dz = \frac{1}{2}\int_{-\infty}^\infty z^2 p(z)\,dz = \frac{1}{2}\mathrm{Var}[z_j].$$
Note that $\mathbb{E}[x_j] > 0$ after ReLU, so in He initialization (§14.3) we preserve the **second moment** $\mathbb{E}[x_j^2]$ (rather than the centered variance $\mathrm{Var}[x_j]$):
$$\mathrm{Var}[u_{\ell}] = n_{\ell-1}\,\sigma_{w_\ell}^2\,\mathbb{E}[x_{\ell-1}^2] = \frac{n_{\ell-1}}{2}\,\sigma_{w_\ell}^2\,\mathrm{Var}[u_{\ell-1}].$$

### 4. Beta Distribution & Convex Combinations (MixUp)

A random variable $\lambda_{\mathrm{mix}} \sim \mathrm{Beta}(\alpha, \alpha)$ ($\alpha > 0$) has support $[0, 1]$ and symmetric PDF
$$p(\lambda_{\mathrm{mix}}; \alpha) = \frac{\Gamma(2\alpha)}{\Gamma(\alpha)^2}\,\lambda_{\mathrm{mix}}^{\alpha-1}(1 - \lambda_{\mathrm{mix}})^{\alpha-1}, \qquad \mathbb{E}[\lambda_{\mathrm{mix}}] = \frac{1}{2}, \qquad \mathrm{Var}[\lambda_{\mathrm{mix}}] = \frac{1}{4(2\alpha + 1)}.$$
- When $\alpha = 1$: $\mathrm{Beta}(1, 1) \equiv \mathcal{U}(0, 1)$ (flat uniform density; $\mathrm{Var} = \frac{1}{12}$).
- When $\alpha < 1$ (e.g., $\alpha = 0.4$): U-shaped density concentrating mass near $0$ and $1$ ($\mathrm{Var} = \frac{1}{7.2} \approx 0.1389$), keeping interpolated samples close to real training examples.
- When $\alpha > 1$: bell-shaped density concentrating mass near $0.5$ (stronger blending).

---

## `14.1` From Perceptron to Deep MLP: UAT, 3D XOR Geometry, Activations, Loss Surfaces & Vanishing Gradients

### 14.1.1 McCulloch–Pitts TLU & Rosenblatt Perceptron

The **McCulloch–Pitts Threshold Logic Unit (1943)** and **Rosenblatt Perceptron (1957)** compute a binary classification from an input $\mathbf{x}\in\mathbb{R}^D$ (augmented with a constant $1$ entry to absorb bias $b$ into $\mathbf{w}$):
$$y(\mathbf{x}) = f(\mathbf{w}^\top\mathbf{x}), \qquad f(z) = \begin{cases} +1 & \text{if } z \ge 0, \\ -1 & \text{if } z < 0. \end{cases}$$
Given labeled examples $\{(\mathbf{x}_n, y_n)\}_{n=1}^N$ with $y_n\in\{-1,+1\}$, let $\mathcal{M}(\mathbf{w}) = \{n : y_n \mathbf{w}^\top\mathbf{x}_n \le 0\}$ be the set of misclassified points. The **perceptron criterion** penalizes only misclassified points:
$$E_{\mathrm{P}}(\mathbf{w}) = -\sum_{n \in \mathcal{M}(\mathbf{w})} y_n\,\mathbf{w}^\top\mathbf{x}_n \ge 0.$$
Performing online stochastic gradient descent with unit step size yields the classic **Perceptron update rule** whenever example $n$ is misclassified:
$$\mathbf{w} \leftarrow \mathbf{w} - \nabla_{\mathbf{w}}\big(-y_n\mathbf{w}^\top\mathbf{x}_n\big) = \mathbf{w} + y_n\mathbf{x}_n.$$
By Novikoff's convergence theorem, if the dataset is linearly separable with margin, this loop terminates in finitely many mistakes; if not (e.g., **XOR**), it oscillates indefinitely.

### 14.1.2 Deep MLPs, Universal Approximation Theorem & Depth vs. Width

Stacking $L$ layers of affine transformations with elementwise nonlinear activations $\phi^{(k)}$ yields a **deep Multilayer Perceptron (MLP)**:
$$\mathbf{h}^{(0)} = \mathbf{x} \in \mathbb{R}^{n_0}, \qquad \mathbf{z}^{(k)} = \mathbf{W}^{(k)}\mathbf{h}^{(k-1)} + \mathbf{b}^{(k)}, \qquad \mathbf{h}^{(k)} = \phi^{(k)}(\mathbf{z}^{(k)}) \quad (k=1,\dots,L),$$
with output $\hat{\mathbf{y}} = g(\mathbf{W}^{(L+1)}\mathbf{h}^{(L)} + \mathbf{b}^{(L+1)})$.

- **Why nonlinearity is mandatory:** If every $\phi^{(k)}$ is linear ($\phi^{(k)}(\mathbf{z}) = \mathbf{z}$), the entire $L$-layer stack collapses algebraically to a single affine map:
  $$\mathbf{y} = \mathbf{W}^{(L+1)}\mathbf{W}^{(L)}\cdots\mathbf{W}^{(1)}\mathbf{x} + \tilde{\mathbf{b}} = \mathbf{W}_{\mathrm{eff}}\mathbf{x} + \tilde{\mathbf{b}}.$$
  Depth adds zero expressive power without nonlinearities.
- **Universal Approximation Theorem (UAT — Cybenko 1989; Hornik 1991):** Let $K \subset \mathbb{R}^D$ be a compact subset and let $\phi : \mathbb{R} \to \mathbb{R}$ be a continuous, non-constant, bounded (or more generally, non-polynomial) activation function. Then for any continuous target function $f \in C(K)$ and any tolerance $\varepsilon > 0$, there exist a finite hidden width $H$, weights $\mathbf{W}^{(1)}\in\mathbb{R}^{H\times D}$, biases $\mathbf{b}^{(1)}\in\mathbb{R}^H$, and readout vector $\mathbf{w}^{(2)}\in\mathbb{R}^H$ such that
  $$\sup_{\mathbf{x}\in K} \left| f(\mathbf{x}) - (\mathbf{w}^{(2)})^\top \phi\!\big(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}\big) \right| < \varepsilon.$$
- **Depth vs. width:** Although UAT guarantees existence for a *single* wide hidden layer, representing compositional/hierarchical functions (e.g., parity, nested boundaries, visual scenes) with width alone can require exponentially many units, whereas a deep network builds exponentially many linear regions (for ReLU) per parameter by composing simpler features. *Note:* The total parameter count $\sum_k (n_k n_{k-1} + n_k)$ must be balanced against the quantity of training data to avoid overfitting without proper regularization.

### 14.1.3 3D XOR Latent Geometry

A single linear classifier cannot solve 2D XOR $\{(0,0)\mapsto 0, (1,1)\mapsto 0, (0,1)\mapsto 1, (1,0)\mapsto 1\}$ (or symmetrically on $\{\pm 1\}^2$). Geometrically, an MLP solves XOR by learning a nonlinear feature map $\mathbf{h} = \tanh(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) \in (-1,1)^H$ that **lifts the 2D plane into a higher-dimensional latent space** (e.g., $\mathbb{R}^3$ as in `dl_for_computer_vision/mlp.py`) where the two classes become **linearly separable by a hyperplane**. The same mechanism turns concentric circles ("bullseye") into linearly separable bowls in $\mathbb{R}^3$.

#### Worked Example 14.1 — Explicit `2 → 3 → 2` `tanh` MLP Solving XOR in $\mathbb{R}^3$
Consider the 4 XOR corners on $\{\pm 1\}^2$: class $0$ at $(-1,-1)$ and $(1,1)$; class $1$ at $(-1,1)$ and $(1,-1)$. Let
$$\mathbf{W}^{(1)} = \begin{bmatrix} 2 & 2 \\ 2 & -2 \\ -2 & 2 \end{bmatrix}, \quad \mathbf{b}^{(1)} = \begin{bmatrix} -2 \\ -2 \\ -2 \end{bmatrix}, \quad \mathbf{W}^{(2)} = \begin{bmatrix} 2 & -2 & -2 \\ -2 & 2 & 2 \end{bmatrix}, \quad \mathbf{b}^{(2)} = \begin{bmatrix} 1 \\ -1 \end{bmatrix}.$$
Notice the logit difference is $z_0 - z_1 = 2(\mathbf{w}_{\mathrm{sep}}^\top \mathbf{h} + b_{\mathrm{sep}})$ with separating hyperplane $\mathbf{w}_{\mathrm{sep}} = [2, -2, -2]^\top$, $b_{\mathrm{sep}} = 1$.

| Input $\mathbf{x}$ | Class $y$ | Pre-activation $\mathbf{u}$ | Latent $\mathbf{h} = \tanh(\mathbf{u})$ | Separator $\mathbf{w}_{\mathrm{sep}}^\top\mathbf{h}+b_{\mathrm{sep}}$ | Logits $\mathbf{z}$ | Softmax $\mathbf{p}$ | CE Loss (nats) |
|---|---:|---|---|---|---|---|---:|
| $(-1, -1)$ | $0$ | $[-6, -2, -2]^\top$ | $[-0.999988, -0.964028, -0.964028]^\top$ | $+2.856135$ | $[+2.856135, -2.856135]^\top$ | $[0.996706, 0.003294]^\top$ | $0.003300$ |
| $(+1, +1)$ | $0$ | $[+2, -2, -2]^\top$ | $[+0.964028, -0.964028, -0.964028]^\top$ | $+6.784165$ | $[+6.784165, -6.784165]^\top$ | $[0.999999, 0.000001]^\top$ | $0.000001$ |
| $(-1, +1)$ | $1$ | $[-2, -6, +2]^\top$ | $[-0.964028, -0.999988, +0.964028]^\top$ | $-0.856135$ | $[-0.856135, +0.856135]^\top$ | $[0.152870, 0.847130]^\top$ | $0.165901$ |
| $(+1, -1)$ | $1$ | $[-2, +2, -6]^\top$ | $[-0.964028, +0.964028, -0.999988]^\top$ | $-0.856135$ | $[-0.856135, +0.856135]^\top$ | $[0.152870, 0.847130]^\top$ | $0.165901$ |

Every class-0 corner has strictly positive signed distance to the hyperplane ($\ge +2.856$), every class-1 corner has strictly negative signed distance ($-0.856$), accuracy is $100\%$, and the mean cross-entropy loss is **$0.083776$ nats**.

### 14.1.4 Activation Functions, Pooling/Maxout, Autoencoders & MDNs

| Activation $\phi(z)$ | Formula | Output Range | Derivative $\phi'(z)$ | Key Property |
|---|---|---|---|---|
| **Heaviside** | $\mathbb{I}[z \ge 0]$ | $\{0, 1\}$ | $0$ a.e. ($\delta(z)$) | Non-differentiable; perceptron only |
| **Sigmoid** | $\sigma(z) = \frac{1}{1+e^{-z}}$ | $(0, 1)$ | $\sigma(z)(1-\sigma(z)) \le \frac{1}{4}$ | Saturates at both tails; not zero-centered |
| **$\tanh$** | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | $1 - \tanh^2(z) \le 1$ | Zero-centered; saturates at tails |
| **Softmax** | $\frac{\exp(z_i)}{\sum_j \exp(z_j)}$ | $\Delta_{K-1}$ | $p_i(\delta_{ij} - p_j)$ | Coupled Jacobian (non-diagonal) |
| **ReLU** | $\max(0, z)$ | $[0, \infty)$ | $\mathbb{I}[z > 0]$ | Non-saturating for $z>0$; *dying ReLU* if $z<0$ |
| **Leaky ReLU** | $\max(\alpha z, z)$ ($0<\alpha<1$) | $(-\infty, \infty)$ | $1$ if $z>0$, $\alpha$ if $z<0$ | Prevents dead neurons |
| **Noisy ReLU** | $\max(0, z+\epsilon)$, $\epsilon\sim\mathcal{N}(0,\sigma^2)$ | $[0, \infty)$ | Stochastic subgradient | Smooths ReLU near $0$ |
| **Softplus** | $\ln(1 + e^z) = \max(z,0) + \ln(1+e^{-|z|})$ | $(0, \infty)$ | $\sigma(z)$ | Overflow-safe form avoids `exp(z)` blow-up |
| **GELU** | $z\,\Phi(z) \approx \frac{1}{2}z\!\left(1+\tanh\!\left[\sqrt{\frac{2}{\pi}}(z+0.044715 z^3)\right]\right)$ | $(-0.17, \infty)$ | $\Phi(z) + z\varphi(z)$ | Smooth probabilistic gating (Transformers) |

**Pooling / Maxout Units** (reducing activations or combining feature channels):
- **Maxout:** $\phi(y_1,\dots,y_m) = \max_j y_j$ (piecewise-linear universal approximator of convex functions).
- **Soft-Maxout (LogSumExp):** $\phi(y_1,\dots,y_m) = \ln\!\big(\sum_{j=1}^m e^{y_j}\big)$ (smooth upper bound on $\max_j y_j$).
- **$p$-Norm pooling:** $\phi(y_1,\dots,y_m) = \big(\sum_{j=1}^m |y_j|^p\big)^{1/p}$ (recovers average pooling up to $1/m$ at $p=1$, $\ell_2$ pooling at $p=2$, max-magnitude pooling as $p\to\infty$).

**Autoencoders:** An encoder $f_{\mathrm{enc}}(\mathbf{x})$ maps $\mathbf{x}\in\mathbb{R}^D$ to a bottleneck latent code $\mathbf{h}\in\mathbb{R}^d$ ($d \ll D$ for undercomplete compression), and a decoder $f_{\mathrm{dec}}(\mathbf{h})$ reconstructs $\hat{\mathbf{x}}$ by minimizing $\sum_{n=1}^N \ell(\mathbf{x}_n, \hat{\mathbf{x}}_n)$ (e.g., MSE or binary cross-entropy). Passing corrupted inputs $\tilde{\mathbf{x}}_n$ to predict clean $\mathbf{x}_n$ yields a **denoising autoencoder**; probabilistic extensions (VAEs) appear in Chapter 15.

**Mixture Density Networks (MDNs — Bishop 1994):** Standard MSE regression predicts the conditional mean $\mathbb{E}[\mathbf{y}\mid\mathbf{x}]$, which fails catastrophically for multi-modal targets (averaging two valid modes produces an invalid midpoint). An MDN predicts the parameters of an $M$-component Gaussian Mixture conditional density:
$$p(\mathbf{y}\mid\mathbf{x}; \boldsymbol{\theta}) = \sum_{m=1}^M \pi_m(\mathbf{x})\,\mathcal{N}\!\big(\mathbf{y}\mid \boldsymbol{\mu}_m(\mathbf{x}),\, \boldsymbol{\Sigma}_m(\mathbf{x})\big),$$
where the network outputs satisfy the parameter constraints:
- Mixing weights $\pi_m(\mathbf{x}) = \mathrm{softmax}(z_m^{(\pi)}(\mathbf{x}))$ so $\pi_m \ge 0$ and $\sum_{m=1}^M \pi_m(\mathbf{x}) = 1$;
- Means $\boldsymbol{\mu}_m(\mathbf{x}) = \mathbf{z}_m^{(\mu)}(\mathbf{x}) \in \mathbb{R}^{D_y}$ (unconstrained linear outputs);
- Variances/scales (isotropic or diagonal) $\sigma_m(\mathbf{x}) = \exp(z_m^{(\sigma)}(\mathbf{x})) > 0$ (or $\mathrm{softplus}(z_m^{(\sigma)}) + \varepsilon$).

Training minimizes the negative log-likelihood $-\frac{1}{N}\sum_{n=1}^N \ln p(\mathbf{y}_n\mid\mathbf{x}_n;\boldsymbol{\theta})$ via the log-sum-exp trick for numerical stability.

### 14.1.5 Training Criteria, Output Units, Non-Convex Surfaces & Adversarial Attacks

Following `Maths-for-ML` §1.6, the canonical objective is the **empirical mean negative log-likelihood** (**nats**):
$$J(\boldsymbol{\theta}) = -\frac{1}{N}\sum_{n=1}^N \ln p_{\mathrm{model}}(\mathbf{y}_n \mid \mathbf{x}_n; \boldsymbol{\theta}).$$

| Task | Output Unit | Likelihood Assumption | Per-Example Loss $J_n$ |
|---|---|---|---|
| Regression | Linear $\hat{\mathbf{y}} = \mathbf{z}$ | $\mathcal{N}(\mathbf{y}\mid\hat{\mathbf{y}}, \mathbf{I})$ | $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ *(up to constant)* |
| Binary classification | Sigmoid $\hat{y} = \sigma(z)$ | $\mathrm{Bernoulli}(y\mid\hat{y})$ | $-[y\ln\hat{y} + (1-y)\ln(1-\hat{y})]$ |
| $K$-class classification | Softmax $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{z})$ | $\mathrm{Categorical}(\mathbf{y}\mid\hat{\mathbf{y}})$ | $-\sum_{k=1}^K y_k \ln \hat{y}_k$ |

*(Note: `MLMI/4F10/02` Cell 4 writes LS MLE as $+\sum_n \ln p(\mathbf{y}_n\mid\mathbf{x}_n;\boldsymbol{\theta})$ without the minus sign; minimizing the loss requires the **negative** log-likelihood shown above.)*

Unlike linear/logistic regression (Chapter 06), deep network loss surfaces $J(\boldsymbol{\theta})$ are **highly non-convex**: they exhibit permutation symmetries (swapping two hidden neurons leaves $J$ unchanged), vast flat plateaus, high-dimensional saddle points, and multiple local minima.

**Targeted $L_2$ Input-Space Adversarial Optimization:** Because a trained network $f_{\boldsymbol{\theta}}$ is differentiable with respect to its *input* $\mathbf{x}$ as well as its weights $\boldsymbol{\theta}$, we can hold $\boldsymbol{\theta}$ fixed and optimize a perturbed input $\mathbf{x}'$ toward a wrong target class $y_{\mathrm{target}} \neq y_{\mathrm{true}}$ while penalizing Euclidean distortion:
$$\min_{\mathbf{x}' \in [0,1]^D} \; \mathcal{L}_{\mathrm{CE}}\!\big(f_{\boldsymbol{\theta}}(\mathbf{x}'),\, y_{\mathrm{target}}\big) + \lambda_{\mathrm{adv}}\,\|\mathbf{x}' - \mathbf{x}\|_2^2.$$
*(Clarification on source docs: `dl_for_computer_vision` README/Plan refers to `adversarial.py` as FGSM, whereas the actual code in `mlp.py` and `lecture_notes_0.ipynb` Cell 77 solves the **iterative clamped $L_2$-penalized optimization** above via gradient descent on $\mathbf{x}'$.)*

### 14.1.6 Vanishing & Exploding Gradients

Consider an $L$-layer chain $\mathbf{h}^{(\ell)} = \phi(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)})$. By the chain rule, the gradient arriving at layer $k < L$ from the loss involves a product of $L - k$ Jacobians:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(k)}} = \left[\prod_{\ell=k}^{L-1} \mathrm{diag}\!\big(\phi'(\mathbf{z}^{(\ell)})\big)\,(\mathbf{W}^{(\ell+1)})^\top\right] \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(L)}}.$$
Taking the spectral norm $\|\cdot\|_2$ yields the multiplicative bound:
$$\left\|\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(k)}}\right\|_2 \le \left(\prod_{\ell=k}^{L-1} \|\phi'(\mathbf{z}^{(\ell)})\|_\infty\,\|\mathbf{W}^{(\ell+1)}\|_2\right)\left\|\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(L)}}\right\|_2.$$
- **Sigmoid:** $\sigma'(z) = \sigma(z)(1-\sigma(z)) \le \frac{1}{4}$ everywhere (maximum at $z=0$). Even if $\|\mathbf{W}^{(\ell)}\|_2 = 1$, gradients decay at least as **$4^{-(L-k)}$** (and faster when units saturate).
- **$\tanh$:** $\tanh'(z) = 1-\tanh^2(z) \le 1$; gradients avoid automatic $1/4$ shrinkage near $z=0$ but still collapse rapidly when $|z| \gg 1$ (where $|\tanh'(z)| \to 0$).
- **Exploding gradients:** If $\|\mathbf{W}^{(\ell)}\|_2\,\|\phi'\|_\infty > 1$ consistently across depth, gradients grow exponentially ($> 10^{10}$), causing `NaN` divergence (mitigated by initialization §14.3.1, normalization §14.3.2, residual connections §14.3.5, and gradient clipping).
- **ReLU:** For active units ($z > 0$), $\phi'(z) = 1$, so gradients do not saturate. However, permanently negative pre-activations suffer **dying ReLU** ($\phi'(z) = 0$ identically).

#### Worked Example 14.2 — 20-Layer Vanishing Gradient Comparison
For a 1D chain with unit weights $w_\ell = 1$ and $z_\ell = 0$, sigmoid gives exact products $0.25^1 = 0.25$, $0.25^{10} = 9.536743\times 10^{-7}$, and $0.25^{20} = 9.094947\times 10^{-13}$ (with $4^{-19} = 3.637979\times 10^{-12}$ across 19 transitions).

On a deterministic 20-layer width-2 chain $\mathbf{h}^{(\ell)} = \phi(\mathbf{W}\mathbf{h}^{(\ell-1)})$ with $\mathbf{W} = \begin{bmatrix}0.8 & 0.2 \\ 0.2 & 0.8\end{bmatrix}$ ($\lambda_{\max}(\mathbf{W}) = 1.0, \lambda_{\min}(\mathbf{W}) = 0.6$), initial input $\mathbf{h}^{(0)} = [0.6, 0.4]^\top$, and upstream gradient $\mathbf{g}_{\mathbf{y}} = [1.0, 0.5]^\top$:

| Activation | Final Output $\mathbf{h}^{(20)}$ | $\|\partial/\partial\mathbf{u}^{(20)}\|_2$ | $\|\partial/\partial\mathbf{u}^{(10)}\|_2$ | $\|\partial/\partial\mathbf{u}^{(1)}\|_2$ | Ratio $\ell=1 / \ell=20$ |
|---|---|---:|---:|---:|---:|
| **Sigmoid** | $[0.659046, 0.659046]^\top$ | $2.512271\times 10^{-1}$ | $7.821741\times 10^{-8}$ | $1.211768\times 10^{-13}$ | **$4.823398\times 10^{-13}$** |
| **ReLU** | $[0.500004, 0.499996]^\top$ | $1.118034$ | $1.060662$ | $1.060660$ | **$0.948683$** |

Layer 1 of the sigmoid network receives a gradient **12 orders of magnitude smaller** than layer 20 (below `float32` precision $\approx 10^{-7}$), whereas ReLU preserves gradient magnitude at $94.9\%$ across all 20 layers (converging along the $\lambda_{\max}=1$ eigenvector $[1,1]^\top/\sqrt{2}$).

---

## `14.2` Algorithmic Differentiation: Forward-Mode Dual Numbers, Reverse-Mode VJPs & Matrix Backprop

### 14.2.1 Why Not Finite Differences or Symbolic Differentiation?

| Method | Exactness | Cost for $\nabla f \in \mathbb{R}^D$ ($f:\mathbb{R}^D\to\mathbb{R}$) | Memory | Control Flow / Loops |
|---|---|---|---|---|
| **Finite Differences** | Approximate (truncation + roundoff) | $\mathcal{O}(D\cdot T_f)$ ($D+1$ or $2D$ evals) | $\mathcal{O}(1)$ | Works (noisy across branches) |
| **Symbolic Diff** | Exact (closed form) | Can swell exponentially without CSE | Expression DAG | Fails on branches/randomness (`week-4-autodiff.pdf` p. 4) |
| **Forward-Mode AD** | Exact to machine precision | $\mathcal{O}(D\cdot T_f)$ (1 pass per input dim) | $\mathcal{O}(1)$ extra | Straightforward per execution trace |
| **Reverse-Mode AD** | Exact to machine precision | **$\mathcal{O}(T_f)$** (1 fwd + 1 bwd pass!) | $\mathcal{O}(T_f)$ tape | Handles dynamic branches cleanly (define-by-run) |

For **symbolic expression swell**, consider $f(x_1, x_2) = (x_1^2 + x_2^2)^2$: naive symbolic differentiation produces $2(x_1^2 + x_2^2)2x_1$ and $2(x_1^2 + x_2^2)2x_2$ redundantly, whereas caching the shared intermediate $\kappa = 4(x_1^2 + x_2^2)$ gives $\kappa x_1, \kappa x_2$. Even worse, symbolic engines cannot differentiate stochastic/recursive control flow such as:
```python
def f(theta):
    y = theta + Normal(0, 1).sample()
    return y if y > 2.0 else theta + f(theta + 0.5 * theta**2)
```
Algorithmic differentiation (AD) differentiates the **executed elementary operations**, achieving machine-precision derivatives with automatic intermediate reuse.

### 14.2.2 Forward-Mode AD & Dual Numbers

**Dual numbers** form the commutative algebra $\mathbb{R}[\epsilon]/(\epsilon^2)$, introducing a **nilpotent** infinitesimal symbol $\epsilon \neq 0$ satisfying $\epsilon^2 = 0$. *(Errata note: `week-4-autodiff.pdf` pp. 9–10 mistakenly calls $\epsilon$ "idempotent" [which means $\epsilon^2 = \epsilon$]; the correct algebraic term is **nilpotent** of index 2.)*

For any smooth scalar function $f$, Taylor expansion truncates **exactly** at first order because all terms $\epsilon^k$ ($k \ge 2$) vanish identically:
$$f(x + \dot{x}\epsilon) = f(x) + f'(x)\,\dot{x}\,\epsilon.$$
Writing a dual number as $u = (u_{\mathrm{val}}, \dot{u}) \equiv u_{\mathrm{val}} + \dot{u}\epsilon$, operator overloading enforces elementary derivative rules automatically:
$$(u + v) = (u_{\mathrm{val}} + v_{\mathrm{val}},\; \dot{u} + \dot{v}), \qquad (u \cdot v) = (u_{\mathrm{val}} v_{\mathrm{val}},\; u_{\mathrm{val}}\dot{v} + \dot{u} v_{\mathrm{val}}),$$
$$\frac{u}{v} = \left(\frac{u_{\mathrm{val}}}{v_{\mathrm{val}}},\; \frac{\dot{u} v_{\mathrm{val}} - u_{\mathrm{val}}\dot{v}}{v_{\mathrm{val}}^2}\right), \qquad \sin(u) = \big(\sin u_{\mathrm{val}},\; \dot{u}\cos u_{\mathrm{val}}\big), \qquad e^u = \big(e^{u_{\mathrm{val}}},\; \dot{u}\,e^{u_{\mathrm{val}}}\big).$$
In vector form, seeding $\dot{\mathbf{x}} = \mathbf{v}\in\mathbb{R}^D$ computes the **Jacobian–Vector Product (JVP)** $\mathbf{J}_f(\mathbf{x})\mathbf{v} \in \mathbb{R}^M$ in a single forward pass with zero tape storage. Thus, forward-mode AD is optimal when $D \ll M$ (few inputs, many outputs).

### 14.2.3 Reverse-Mode AD, Computation Graphs & Vector–Jacobian Products (VJPs)

In deep learning, a scalar loss maps millions/billions of parameters to $1$ scalar ($D \gg M = 1$), so reverse-mode AD dominates. It runs in two phases:
1. **Forward pass:** Execute primitive operations $v_i = f_i(\mathrm{pa}(v_i))$ in topological order, recording a directed acyclic computation graph (DAG / tape) holding intermediate values needed for local derivatives.
2. **Reverse pass:** Seed the output adjoint $\bar{v}_{\mathrm{out}} = \frac{\partial J}{\partial v_{\mathrm{out}}} = 1$, then traverse the DAG in **reverse topological order**, accumulating adjoints from all children:
   $$\bar{v}_i \equiv \frac{\partial J}{\partial v_i} = \sum_{j \in \mathrm{ch}(i)} \bar{v}_j\,\frac{\partial v_j}{\partial v_i}.$$

**Tensor Generalization — Vector–Jacobian Products (VJPs):** As noted in `Part-IIB/4F10.tex`, if $f:\mathbb{R}^{M\times N\times P}\to\mathbb{R}^{R\times S\times T}$, explicitly forming the 6-D Jacobian $\mathbf{J}_f \in \mathbb{R}^{R\times S\times T\times M\times N\times P}$ is astronomically expensive. Instead, every primitive implements its **VJP** operator (pullback):
$$\vec{f}(\mathbf{x}; \mathbf{v}) \equiv \mathbf{J}_f(\mathbf{x})^\top \mathbf{v},$$
where $\mathbf{v}$ is the incoming adjoint of the same shape as $f(\mathbf{x})$, and $\vec{f}(\mathbf{x};\mathbf{v})$ has the same shape as $\mathbf{x}$. For a multi-output primitive $(p, q) = f(x, y)$, the reverse rule is $(\bar{x}, \bar{y}) \mathrel{+}= \vec{f}(x, y; \bar{p}, \bar{q})$.

**Proof of the Affine VJP (`Part-IIB/4F10.tex`):** Consider $\mu(\mathbf{A}, \mathbf{x}, \mathbf{b}) = \mathbf{A}\mathbf{x} + \mathbf{b}$ with $\mathbf{A}\in\mathbb{R}^{m\times n}, \mathbf{x}\in\mathbb{R}^n, \mathbf{b}\in\mathbb{R}^m$, and incoming adjoint $\mathbf{v}\in\mathbb{R}^m$. Taking the first differential gives $\delta\mu = (\delta\mathbf{A})\mathbf{x} + \mathbf{A}\,\delta\mathbf{x} + \delta\mathbf{b}$. Taking the inner product with $\mathbf{v}$ and using the §14.0 cyclic-trace identity:
$$\langle \mathbf{v}, \delta\mu\rangle = \langle \mathbf{v}, (\delta\mathbf{A})\mathbf{x}\rangle + \langle \mathbf{v}, \mathbf{A}\,\delta\mathbf{x}\rangle + \langle \mathbf{v}, \delta\mathbf{b}\rangle = \langle \mathbf{v}\mathbf{x}^\top, \delta\mathbf{A}\rangle_F + \langle \mathbf{A}^\top\mathbf{v}, \delta\mathbf{x}\rangle + \langle \mathbf{v}, \delta\mathbf{b}\rangle.$$
Reading off the coefficients of $(\delta\mathbf{A}, \delta\mathbf{x}, \delta\mathbf{b})$ directly gives:
$$\vec{\mu}(\mathbf{A}, \mathbf{x}, \mathbf{b}; \mathbf{v}) = \big(\mathbf{v}\mathbf{x}^\top,\; \mathbf{A}^\top\mathbf{v},\; \mathbf{v}\big).$$
No $m\times (mn)$ Jacobian is ever instantiated.

**Hessian–Vector Products (HVPs) in $\mathcal{O}(T_f)$:** As flagged in `week-4-autodiff.pdf` p. 29, computing a full Hessian $\mathbf{H}\in\mathbb{R}^{D\times D}$ costs $\mathcal{O}(D\cdot T_f)$, whereas **forward-over-reverse** (applying JVP to $\nabla f$) evaluates $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla f}(\mathbf{x})\mathbf{v}$ in $\mathcal{O}(T_f)$ time without materializing $\mathbf{H}$.

#### Worked Example 14.3 — Forward Dual vs. Reverse-Mode AD on $f(v_1, v_2) = v_1 v_2 - \sin(v_2)$
Evaluate value and gradient at $(v_1, v_2) = (2.0,\, \pi/3)$ (so $\pi/3 = 1.047198$, $\sin(\pi/3) = \sqrt{3}/2 = 0.866025$, $\cos(\pi/3) = 0.5$):

- **Forward-Mode (2 separate dual passes):**
  - *Pass 1 (seed $(2+\epsilon, \pi/3)$):* $(2+\epsilon)(\pi/3) - \sin(\pi/3) = (2\pi/3 - \sqrt{3}/2) + (\pi/3)\epsilon \implies f = \mathbf{1.228370},\; \frac{\partial f}{\partial v_1} = \mathbf{1.047198}$.
  - *Pass 2 (seed $(2, \pi/3+\epsilon)$):* $2(\pi/3+\epsilon) - \big(\sin(\pi/3) + \cos(\pi/3)\epsilon\big) = \mathbf{1.228370} + (2 - 0.5)\epsilon \implies \frac{\partial f}{\partial v_2} = \mathbf{1.500000}$.
- **Reverse-Mode (1 forward + 1 backward pass):**
  - *Forward tape:* $v_3 = v_1 v_2 = 2.094395$ ($\frac{\partial v_3}{\partial v_1} = v_2$, $\frac{\partial v_3}{\partial v_2} = v_1$); $v_4 = \sin(v_2) = 0.866025$ ($\frac{\partial v_4}{\partial v_2} = \cos v_2 = 0.5$); $v_5 = v_3 - v_4 = \mathbf{1.228370}$ ($\frac{\partial v_5}{\partial v_3} = 1$, $\frac{\partial v_5}{\partial v_4} = -1$).
  - *Backward adjoints:* $\bar{v}_5 = 1.0$; $\bar{v}_4 = \bar{v}_5(-1) = -1.0$; $\bar{v}_3 = \bar{v}_5(1) = 1.0$; $\bar{v}_1 = \bar{v}_3 v_2 = \mathbf{1.047198}$; $\bar{v}_2 = \bar{v}_3 v_1 + \bar{v}_4 \cos(v_2) = (1)(2) + (-1)(0.5) = \mathbf{1.500000}$.
  - *Verification:* Central finite differences ($h = 10^{-6}$) agree to $|g_1 - \mathrm{fd}_1| = 7.82\times 10^{-11}$, $|g_2 - \mathrm{fd}_2| = 1.24\times 10^{-11}$.

### 14.2.4 Matrix-Form & Batched Backpropagation (Column vs. Row Convention)

**A. Single-Example Column-Vector Form (`MLMI/4F10/02`):**
Let $\mathbf{z}^{(k)} = \mathbf{W}^{(k)}\mathbf{h}^{(k-1)} + \mathbf{b}^{(k)}$ and $\mathbf{h}^{(k)} = \boldsymbol{\phi}^{(k)}(\mathbf{z}^{(k)})$ with $\mathbf{W}^{(k)}\in\mathbb{R}^{n_k\times n_{k-1}}$. Define the pre-activation error vector $\boldsymbol{\delta}^{(k)} \equiv \frac{\partial E}{\partial \mathbf{z}^{(k)}} \in \mathbb{R}^{n_k}$ and the activation Jacobian matrix $\boldsymbol{\Lambda}^{(k)} \equiv \left(\frac{\partial \mathbf{h}^{(k)}}{\partial \mathbf{z}^{(k)}}\right)^\top \in \mathbb{R}^{n_k\times n_k}$. By the chain rule (and the affine VJP from §14.2.3):
$$\boldsymbol{\delta}^{(k)} = \boldsymbol{\Lambda}^{(k)}\,(\mathbf{W}^{(k+1)})^\top \boldsymbol{\delta}^{(k+1)}, \qquad \frac{\partial E}{\partial \mathbf{W}^{(k)}} = \boldsymbol{\delta}^{(k)}(\mathbf{h}^{(k-1)})^\top, \qquad \frac{\partial E}{\partial \mathbf{b}^{(k)}} = \boldsymbol{\delta}^{(k)}.$$
For elementwise activations, $\boldsymbol{\Lambda}^{(k)} = \mathrm{diag}\big(\phi^{(k)\prime}(\mathbf{z}^{(k)})\big)$ is diagonal, so $\boldsymbol{\Lambda}^{(k)}\mathbf{v} = \phi^{(k)\prime}(\mathbf{z}^{(k)}) \odot \mathbf{v}$. For coupled layers such as **Softmax**, $\boldsymbol{\Lambda}^{(k)}$ is full and symmetric: $\Lambda^{(k)}_{ij} = p_i(\delta_{ij} - p_j)$.

**B. Batched Row-Vector Form (`Maths-for-ML` §1.6, Algorithms 1 & 2):**
For a mini-batch of $B$ examples stacked as rows $\mathbf{H}^{(0)} = \mathbf{X} \in \mathbb{R}^{B\times D}$, with row-convention weights $\mathbf{W}^{(k)}\in\mathbb{R}^{n_{k-1}\times n_k}$, biases $\mathbf{b}^{(k)}\in\mathbb{R}^{n_k}$, and mean batch loss $J = \frac{1}{B}\sum_{b=1}^B J_b$:

- **Forward Pass (Algorithm 1):**
  For $k = 1,\dots,L$: $\;\mathbf{U}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{1}_B(\mathbf{b}^{(k)})^\top$, $\;\mathbf{H}^{(k)} = f^{(k)}(\mathbf{U}^{(k)})$.
  Output: $\;\mathbf{Z} = \mathbf{H}^{(L)}\mathbf{W}_{\mathrm{out}} + \mathbf{1}_B\mathbf{b}_{\mathrm{out}}^\top$, $\;\hat{\mathbf{Y}} = g(\mathbf{Z})$, $\;J = \frac{1}{B}\sum_{b=1}^B L(\hat{\mathbf{y}}_b, \mathbf{y}_b)$.

- **Backward Pass (Algorithm 2):**
  Let $\boldsymbol{\Delta}^{\mathrm{out}} \in \mathbb{R}^{B\times K}$ have rows $\partial J_b / \partial \mathbf{z}_b$ (i.e. **without** the $1/B$ factor inside $\boldsymbol{\Delta}$, applying $\frac{1}{B}$ cleanly when aggregating parameter gradients — or equivalently include $\frac{1}{B}$ inside $\boldsymbol{\Delta}$ and drop it from the parameter sums; never do both or neither!). Then:
  $$\frac{\partial J}{\partial \mathbf{W}_{\mathrm{out}}} = \frac{1}{B}(\mathbf{H}^{(L)})^\top\boldsymbol{\Delta}^{\mathrm{out}}, \qquad \frac{\partial J}{\partial \mathbf{b}_{\mathrm{out}}} = \frac{1}{B}(\boldsymbol{\Delta}^{\mathrm{out}})^\top\mathbf{1}_B,$$
  $$\boldsymbol{\Delta}^{(L)} = \big(\boldsymbol{\Delta}^{\mathrm{out}}\mathbf{W}_{\mathrm{out}}^\top\big)\odot (f^{(L)})'(\mathbf{U}^{(L)}),$$
  and for $k = L-1,\dots,1$:
  $$\boldsymbol{\Delta}^{(k)} = \big(\boldsymbol{\Delta}^{(k+1)}(\mathbf{W}^{(k+1)})^\top\big)\odot (f^{(k)})'(\mathbf{U}^{(k)}), \qquad \frac{\partial J}{\partial \mathbf{W}^{(k)}} = \frac{1}{B}(\mathbf{H}^{(k-1)})^\top\boldsymbol{\Delta}^{(k)}, \qquad \frac{\partial J}{\partial \mathbf{b}^{(k)}} = \frac{1}{B}(\boldsymbol{\Delta}^{(k)})^\top\mathbf{1}_B.$$
  *(PyTorch `nn.Linear` correspondence: Because `nn.Linear` stores $\mathbf{W}_{\mathrm{pt}} = (\mathbf{W}^{(k)})^\top$, its gradient satisfies $\nabla_{\mathbf{W}_{\mathrm{pt}}} J = (\nabla_{\mathbf{W}^{(k)}} J)^\top$ — verified via `torch.testing.assert_close` in Lab `L17`.)*

**C. Proof of Softmax–Cross-Entropy Jacobian Cancellation:**
For a single sample with one-hot target $\mathbf{y}\in\{0,1\}^K$ ($\sum_c y_c = 1$), logits $\mathbf{z}\in\mathbb{R}^K$, softmax probabilities $p_c = e^{z_c}/\sum_j e^{z_j}$, and loss $J_n = -\sum_{c=1}^K y_c \ln p_c$:
$$\frac{\partial J_n}{\partial z_k} = -\sum_{c=1}^K \frac{y_c}{p_c}\frac{\partial p_c}{\partial z_k} = -\sum_{c=1}^K \frac{y_c}{p_c}\,p_c(\delta_{ck} - p_k) = -\sum_{c=1}^K y_c(\delta_{ck} - p_k) = -y_k + p_k\underbrace{\sum_{c=1}^K y_c}_{1} = p_k - y_k.$$
For a mini-batch mean $J = \frac{1}{B}\sum_{b=1}^B J_b$, $\frac{\partial J}{\partial \mathbf{Z}} = \frac{1}{B}(\mathbf{P} - \mathbf{Y})$. Combining Softmax and Cross-Entropy (using the log-sum-exp shift $z_k - \max_j z_j$) prevents catastrophic `log(0)` underflow and `exp` overflow.

> **Errata Fix (`E-P0-22` — `dl_for_computer_vision/lecture_notes_0.ipynb` Cells 42 & 46):**
> Cell 42 writes $\frac{\partial L}{\partial \mathbf{W}} = \mathbf{x}\boldsymbol{\delta}^\top$ (transposed from column-vector $\boldsymbol{\delta}\mathbf{x}^\top$), $\frac{\partial L}{\partial \mathbf{b}} = \sum_i \delta_i$ (collapsing the vector bias gradient to a scalar instead of $\boldsymbol{\delta}$), and conflates $\partial y_k$ with $\partial y_i$ in the softmax chain rule. Cell 46 repeats the transposed outer product and scalar sum over both $d$ and $i$. The exact batched equations in **B** above resolve all three errors.

#### Worked Example 14.4 — Full Batched 2-Layer MLP Forward, Backward & Affine VJP Check
Take $B = 2$, architecture `2 → 2 → 2` with `tanh` hidden activation and Softmax–CE mean loss (row-vector convention):
$$\mathbf{X} = \begin{bmatrix}1.0 & -1.0 \\ 0.5 & 2.0\end{bmatrix}, \quad \mathbf{Y} = \begin{bmatrix}1 & 0 \\ 0 & 1\end{bmatrix}, \quad \mathbf{W}^{(1)} = \begin{bmatrix}0.5 & -0.2 \\ 0.3 & 0.4\end{bmatrix}, \quad \mathbf{b}^{(1)} = \begin{bmatrix}0.1 \\ -0.1\end{bmatrix},$$
$$\mathbf{W}^{(2)} = \begin{bmatrix}0.6 & -0.5 \\ -0.4 & 0.8\end{bmatrix}, \quad \mathbf{b}^{(2)} = \begin{bmatrix}0.0 \\ 0.2\end{bmatrix}.$$
- **Forward pass:**
  - $\mathbf{U}^{(1)} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{1}_2(\mathbf{b}^{(1)})^\top = \begin{bmatrix}0.30 & -0.70 \\ 0.95 & 0.60\end{bmatrix}$, $\;\mathbf{H}^{(1)} = \tanh(\mathbf{U}^{(1)}) = \begin{bmatrix}0.291313 & -0.604368 \\ 0.739783 & 0.537050\end{bmatrix}$.
  - $\mathbf{Z} = \mathbf{H}^{(1)}\mathbf{W}^{(2)} + \mathbf{1}_2(\mathbf{b}^{(2)})^\top = \begin{bmatrix}0.416535 & -0.429151 \\ 0.229050 & 0.259748\end{bmatrix}$, $\;\mathbf{P} = \mathrm{softmax}(\mathbf{Z}) = \begin{bmatrix}0.699661 & 0.300339 \\ 0.492326 & 0.507674\end{bmatrix}$.
  - Mean CE loss: $J = -\frac{1}{2}\big(\ln 0.699661 + \ln 0.507674\big) = \mathbf{0.517537\text{ nats}}$.
- **Backward pass ($\boldsymbol{\Delta}^{\mathrm{out}} = \mathbf{P} - \mathbf{Y}$):**
  - $\boldsymbol{\Delta}^{\mathrm{out}} = \begin{bmatrix}-0.300339 & 0.300339 \\ 0.492326 & -0.492326\end{bmatrix}$.
  - $\frac{\partial J}{\partial \mathbf{W}^{(2)}} = \frac{1}{2}(\mathbf{H}^{(1)})^\top\boldsymbol{\Delta}^{\mathrm{out}} = \begin{bmatrix}0.138361 & -0.138361 \\ 0.222959 & -0.222959\end{bmatrix}$, $\;\frac{\partial J}{\partial \mathbf{b}^{(2)}} = \begin{bmatrix}0.095994 \\ -0.095994\end{bmatrix}$.
  - $\frac{\partial J}{\partial \mathbf{H}^{(1)}} = \boldsymbol{\Delta}^{\mathrm{out}}(\mathbf{W}^{(2)})^\top$ (unscaled) $= \begin{bmatrix}-0.330373 & 0.360407 \\ 0.541559 & -0.590791\end{bmatrix}$.
  - $\boldsymbol{\Delta}^{(1)} = \big(\boldsymbol{\Delta}^{\mathrm{out}}(\mathbf{W}^{(2)})^\top\big)\odot(1 - (\mathbf{H}^{(1)})^{\odot 2}) = \begin{bmatrix}-0.302336 & 0.228764 \\ 0.245175 & -0.420394\end{bmatrix}$.
  - $\frac{\partial J}{\partial \mathbf{W}^{(1)}} = \frac{1}{2}\mathbf{X}^\top\boldsymbol{\Delta}^{(1)} = \begin{bmatrix}-0.089874 & 0.009284 \\ 0.396343 & -0.534776\end{bmatrix}$, $\;\frac{\partial J}{\partial \mathbf{b}^{(1)}} = \begin{bmatrix}-0.028581 \\ -0.095815\end{bmatrix}$.
- **Verification:** Maximum error across all 12 parameters against central finite differences ($h = 10^{-6}$) is **$6.76\times 10^{-11}$**.
- **Affine VJP Adjoint Check:** For $\mathbf{A} = \begin{bmatrix}1.5 & -0.5 \\ 0.2 & 2.0\end{bmatrix}$, $\mathbf{x} = \begin{bmatrix}0.7 \\ -1.2\end{bmatrix}$, $\mathbf{v} = \begin{bmatrix}0.3 \\ -0.8\end{bmatrix}$ and perturbations $\delta\mathbf{A} = \begin{bmatrix}0.1 & -0.2 \\ 0.05 & 0.3\end{bmatrix}$, $\delta\mathbf{x} = \begin{bmatrix}-0.4 \\ 0.25\end{bmatrix}$, $\delta\mathbf{b} = \begin{bmatrix}0.15 \\ -0.05\end{bmatrix}$, both $\langle \mathbf{v}, (\delta\mathbf{A})\mathbf{x} + \mathbf{A}\delta\mathbf{x} + \delta\mathbf{b}\rangle$ and $\langle \mathbf{v}\mathbf{x}^\top, \delta\mathbf{A}\rangle_F + \langle \mathbf{A}^\top\mathbf{v}, \delta\mathbf{x}\rangle + \langle \mathbf{v}, \delta\mathbf{b}\rangle$ equal **$-0.1155000000$** (diff $0.00\times 10^{0}$).

---

## `14.3` Training Dynamics: Xavier/He Init, BatchNorm vs LayerNorm, Dropout, QuickProp/LM, ResNet, Lottery Ticket & MoE

### 14.3.1 Variance-Preserving Weight Initialization

From §14.0.3, a linear layer with $n_{\mathrm{in}}$ inputs and $n_{\mathrm{out}}$ outputs satisfies $\mathrm{Var}[u_i] = n_{\mathrm{in}}\,\sigma_w^2\,\mathrm{Var}[x_j]$ forward, and $\mathrm{Var}[\delta_j] = n_{\mathrm{out}}\,\sigma_w^2\,\mathrm{Var}[\delta_i]$ backward (assuming unit-slope activation around $0$):

| Scheme | Weight Variance $\sigma_w^2$ | Intended Activation | Derivation Basis |
|---|---|---|---|
| **LeCun** (fan-in) | $\frac{1}{n_{\mathrm{in}}}$ | Linear, SELU, $\tanh$ (forward) | Keeps forward $\mathrm{Var}[u] = \mathrm{Var}[x]$ |
| **Xavier / Glorot** | $\frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}}$ | Linear, $\tanh$, Sigmoid | Harmonic compromise between fwd ($1/n_{\mathrm{in}}$) and bwd ($1/n_{\mathrm{out}}$) |
| **He / Kaiming** | $\frac{2}{n_{\mathrm{in}}}$ (or $\frac{2}{n_{\mathrm{out}}}$ bwd) | **ReLU** (for Leaky ReLU: $\frac{2}{(1+\alpha^2)n_{\mathrm{in}}}$) | Compensates factor $\frac{1}{2}$ from zeroing negative half-line (§14.0.3) |

*(Source erratum note: `comp0137/cs-labs/08_NeuralNets/layers/affine_layer.py` lines 25–29 initializes with $\sqrt{1/n_{\mathrm{in}}}$ — which is **LeCun** init — while mislabeling it "He initialisation (He et al., 2015)".)*

#### Worked Example 14.5 — Variance Propagation Across $L = 10$ Layers ($n = 256$)
- **LeCun / square Xavier ($\sigma_w^2 = 1/256 = 0.003906$) with ReLU:** $(n\sigma_w^2/2)^{10} = 2^{-10} = \mathbf{9.765625\times 10^{-4}}$ (signal shrinks by $>1000\times$).
- **He ($\sigma_w^2 = 2/256 = 0.007812$) with ReLU:** $(n\sigma_w^2/2)^{10} = 1^{10} = \mathbf{1.000000}$ (exact preservation).
- **He ($\sigma_w^2 = 2/256$) with Linear activations:** $(n\sigma_w^2)^{10} = 2^{10} = \mathbf{1024.0}$ (explodes!).
- **Naive $\sigma_w = 0.1$ ($\sigma_w^2 = 0.01$):** ReLU explodes to $(256\cdot 0.01/2)^{10} = \mathbf{11.805916}$; Linear explodes to $(2.56)^{10} = \mathbf{12089.26}$.

### 14.3.2 Batch Normalization vs. Layer Normalization

For a mini-batch matrix $\mathbf{Z} \in \mathbb{R}^{B\times D}$ (row $b$ = example, column $j$ = feature/channel):

- **Batch Normalization (BatchNorm — Ioffe & Szegedy 2015):** Normalizes **each feature $j$ across the mini-batch $b=1,\dots,B$**:
  $$\tilde{\mu}_j = \frac{1}{B}\sum_{b=1}^B Z_{bj}, \qquad \tilde{\sigma}_j^2 = \frac{1}{B}\sum_{b=1}^B (Z_{bj} - \tilde{\mu}_j)^2, \qquad \hat{Z}_{bj} = \frac{Z_{bj} - \tilde{\mu}_j}{\sqrt{\tilde{\sigma}_j^2 + \varepsilon}}, \qquad Y_{bj} = \gamma_j \hat{Z}_{bj} + \beta_j.$$
  *(Note: $\gamma_j, \beta_j$ are learnable per-feature scale/shift parameters — locally scoped here, distinct from RL discount $\gamma$.)*
  - **Inference (test time):** Replace mini-batch statistics with running population estimates. Because the mini-batch variance $\tilde{\sigma}_j^2$ is biased by $\frac{B-1}{B}$, the unbiased population variance estimate (`MLMI/4F10/02`) is:
    $$\bar{\mu}_j = \mathbb{E}[\tilde{\mu}_j], \qquad \bar{\sigma}_j^2 = \frac{B}{B - 1}\,\mathbb{E}[\tilde{\sigma}_j^2].$$
  - **Exact BatchNorm Backward Derivation:** Given upstream gradient $dY_{bj} = \frac{\partial \mathcal{L}}{\partial Y_{bj}}$, define $d\hat{Z}_{bj} = dY_{bj}\,\gamma_j$ and $s_j = (\tilde{\sigma}_j^2 + \varepsilon)^{-1/2}$. Differentiating through both $\tilde{\mu}_j$ and $\tilde{\sigma}_j^2$:
    $$\frac{\partial \mathcal{L}}{\partial \gamma_j} = \sum_{b=1}^B dY_{bj}\,\hat{Z}_{bj}, \qquad \frac{\partial \mathcal{L}}{\partial \beta_j} = \sum_{b=1}^B dY_{bj},$$
    $$\frac{\partial \mathcal{L}}{\partial \tilde{\sigma}_j^2} = -\frac{1}{2} s_j^3 \sum_{b=1}^B d\hat{Z}_{bj}(Z_{bj} - \tilde{\mu}_j) = -\frac{1}{2}s_j^2\sum_{b=1}^B d\hat{Z}_{bj}\hat{Z}_{bj},$$
    $$\frac{\partial \mathcal{L}}{\partial \tilde{\mu}_j} = -s_j \sum_{b=1}^B d\hat{Z}_{bj} + \frac{\partial \mathcal{L}}{\partial \tilde{\sigma}_j^2}\underbrace{\left(-\frac{2}{B}\sum_{b=1}^B(Z_{bj}-\tilde{\mu}_j)\right)}_{0} = -s_j\sum_{b=1}^B d\hat{Z}_{bj}.$$
    Combining all three paths into $\frac{\partial \mathcal{L}}{\partial Z_{bj}}$ simplifies cleanly to:
    $$\frac{\partial \mathcal{L}}{\partial Z_{bj}} = \frac{s_j}{B}\left(B\,d\hat{Z}_{bj} - \sum_{a=1}^B d\hat{Z}_{aj} - \hat{Z}_{bj}\sum_{a=1}^B d\hat{Z}_{aj}\hat{Z}_{aj}\right).$$

- **Layer Normalization (LayerNorm — Ba et al. 2016):** Normalizes **each example $b$ independently across its features $j=1,\dots,D$**:
  $$\mu_b = \frac{1}{D}\sum_{j=1}^D Z_{bj}, \qquad \sigma_b^2 = \frac{1}{D}\sum_{j=1}^D (Z_{bj} - \mu_b)^2, \qquad \hat{Z}_{bj} = \frac{Z_{bj} - \mu_b}{\sqrt{\sigma_b^2 + \varepsilon}}, \qquad Y_{bj} = \gamma_j \hat{Z}_{bj} + \beta_j.$$
  *(Errata Fix `E-P0-22` — `dl_for_computer_vision/lecture_notes_2.ipynb` Cell 35: The notebook places the square **outside** the sum, $\big(\sum_j (Z_{bj}-\mu_b)\big)^2$, which is identically **$0$** by definition of the mean! Always sum the squared deviations $\sum_j (Z_{bj}-\mu_b)^2$.)*

| Property | BatchNorm | LayerNorm |
|---|---|---|
| Reduction axis for $\mathbf{Z}\in\mathbb{R}^{B\times D}$ | Across batch (`dim=0`) | Across features (`dim=-1`) |
| Depends on batch size $B$? | Yes (noisy when $B$ is small) | **No** (works at $B=1$) |
| Train vs. Eval behavior | Different (uses running $\bar{\mu}, \bar{\sigma}^2$ at eval) | Identical |
| Primary use | CNNs (`BatchNorm2d` over $(B,H,W)$) | Transformers, RNNs, variable-length sequences |

#### Worked Example 14.6 — BatchNorm vs. LayerNorm & Exact Backward Verification
Let $\mathbf{Z} = \begin{bmatrix}1 & 10 & -2 \\ 2 & 20 & 0 \\ 6 & 30 & 2\end{bmatrix}$ ($B=3, D=3$, $\varepsilon = 10^{-5}$):
- **BatchNorm (columnwise):** $\tilde{\boldsymbol{\mu}} = [3.0, 20.0, 0.0]$, biased $\tilde{\boldsymbol{\sigma}}^2 = [4.666667, 66.666667, 2.666667]$, Bessel-unbiased test variance $\frac{3}{2}\tilde{\boldsymbol{\sigma}}^2 = [7.0, 100.0, 4.0]$, and
  $$\hat{\mathbf{Z}}_{\mathrm{BN}} = \begin{bmatrix}-0.925819 & -1.224745 & -1.224743 \\ -0.462910 & 0.000000 & 0.000000 \\ 1.388729 & 1.224745 & 1.224743\end{bmatrix}.$$
- **LayerNorm (rowwise):** $\boldsymbol{\mu} = [3.0, 7.333333, 12.666667]$, $\boldsymbol{\sigma}^2 = [26.0, 80.888889, 152.888889]$ (whereas the buggy Cell 35 formula yields $[0.0, 0.0, 0.0]$!), and
  $$\hat{\mathbf{Z}}_{\mathrm{LN}} = \begin{bmatrix}-0.392232 & 1.372813 & -0.980580 \\ -0.592999 & 1.408374 & -0.815374 \\ -0.539164 & 1.401826 & -0.862662\end{bmatrix}.$$
- **BatchNorm Backward (column $j=0$, $\gamma_0 = 1.5$, $d\mathbf{Y}_{:,0} = [0.5, -1.0, 2.0]^\top$):**
  $\frac{\partial \mathcal{L}}{\partial \gamma_0} = 2.777457$, $\frac{\partial \mathcal{L}}{\partial \beta_0} = 1.500000$, and $\frac{\partial \mathcal{L}}{\partial \mathbf{Z}_{:,0}} = [0.595168, -0.743962, 0.148794]^\top$ (note sum $= 0$ up to $\varepsilon$!). Central FD check max error: **$5.53\times 10^{-10}$**.

### 14.3.3 Regularization: L2 Weight Decay & Inverted Dropout

- **L2 Weight Decay:** Adding $\frac{\lambda}{2}\sum_{k=1}^{L+1}\|\mathbf{W}^{(k)}\|_F^2$ to $J(\boldsymbol{\theta})$ modifies the gradient descent step to
  $$\mathbf{W}^{(k)} \leftarrow (1 - \eta\lambda)\mathbf{W}^{(k)} - \eta\nabla_{\mathbf{W}^{(k)}} J(\boldsymbol{\theta}).$$
  Biases $\mathbf{b}^{(k)}$, normalization affine parameters ($\gamma_j, \beta_j$), and **routing/order-selection logits** (see §14.4.1!) are normally **excluded** from weight decay.
- **Inverted Dropout:** During training, each hidden unit is independently retained with probability $q = 1 - p_{\mathrm{drop}}$ via mask $m_i \sim \mathrm{Bernoulli}(q)$ and scaled by $1/q$:
  $$\tilde{h}_i = \frac{m_i\,h_i}{1 - p_{\mathrm{drop}}}.$$
  Because $\mathbb{E}[\tilde{h}_i] = h_i$, **no rescaling is required at test time** (unlike classic dropout). Dropout acts as implicit weight-sharing ensemble regularization; retaining dropout at test time yields MC Dropout Bayesian approximations (Chapter 12).

### 14.3.4 Optimization Refinements & Second-Order Methods (Newton, LM, QuickProp)

Standard first-order optimizers — **SGD**, **Momentum**, **Adagrad**, **RMSProp**, and **bias-corrected Adam** ($\mathbf{m}_t, \mathbf{v}_t, \hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$) — were derived in Chapter 05 (`M05`). Two additional heuristics/methods appear in `MLMI/4F10/02`:

1. **Adaptive Learning-Rate Heuristic (Bold Driver):**
   $$\eta_{t+1} = \begin{cases} 1.1\,\eta_t & \text{if } E(\boldsymbol{\theta}_t) < E(\boldsymbol{\theta}_{t-1}), \\ 0.5\,\eta_t & \text{if } E(\boldsymbol{\theta}_t) > E(\boldsymbol{\theta}_{t-1}). \end{cases}$$
2. **Newton's Method & Levenberg–Marquardt (LM) Damping:** Expanding $E(\boldsymbol{\theta}) \approx E(\boldsymbol{\theta}_t) + (\boldsymbol{\theta}-\boldsymbol{\theta}_t)^\top\mathbf{g}_t + \frac{1}{2}(\boldsymbol{\theta}-\boldsymbol{\theta}_t)^\top\mathbf{H}_t(\boldsymbol{\theta}-\boldsymbol{\theta}_t)$ and setting $\nabla E(\boldsymbol{\theta}) = \mathbf{g}_t + \mathbf{H}_t(\boldsymbol{\theta}-\boldsymbol{\theta}_t) = \mathbf{0}$ yields:
   $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \mathbf{H}_t^{-1}\mathbf{g}_t.$$
   > **Errata Fix (`E-P0-14` — `Part-IIB-Notes/4F10.tex` lines 277 & 280):** The source erroneously inserts a factor of $\frac{1}{2}$ in both Newton ($\boldsymbol{\theta}_t - \frac{1}{2}\mathbf{H}^{-1}\mathbf{g}$) and damped Newton ($\boldsymbol{\theta}_t - \frac{1}{2}(\mathbf{H}+\lambda\mathbf{I})^{-1}\mathbf{g}$). The quadratic's $\frac{1}{2}$ cancels the factor $2$ from differentiating $(\boldsymbol{\theta}-\boldsymbol{\theta}_t)^\top\mathbf{H}(\boldsymbol{\theta}-\boldsymbol{\theta}_t)$! Keeping $\frac{1}{2}$ destroys 1-step quadratic exactness.

   Because forming $\mathbf{H}$ costs $\mathcal{O}(D^2)$ and inverting it costs $\mathcal{O}(D^3)$ — and because an **indefinite** Hessian sends Newton toward saddles or maxima — **Levenberg–Marquardt damping** enforces positive definiteness by solving $(\mathbf{H}_t + \lambda_{\mathrm{LM}}\mathbf{I})\mathbf{d}_t = -\mathbf{g}_t$ ($\lambda_{\mathrm{LM}} > -\lambda_{\min}(\mathbf{H}_t)$), smoothly interpolating between Newton ($\lambda_{\mathrm{LM}}\to 0$) and small-step gradient descent ($\lambda_{\mathrm{LM}}\to\infty$).

3. **QuickProp (Fahlman 1988):** Assumes a locally quadratic surface with **diagonal Hessian** (independent weights). For a single scalar parameter $\theta$ with step $\Delta\theta_{\tau-1} = \theta_\tau - \theta_{\tau-1}$:
   $$E(\theta) \approx E(\theta_\tau) + b(\theta - \theta_\tau) + a(\theta - \theta_\tau)^2 \implies g(\theta) = b + 2a(\theta - \theta_\tau).$$
   Evaluating at $\theta_\tau$ gives $b = g_\tau$. Evaluating at $\theta_{\tau-1} = \theta_\tau - \Delta\theta_{\tau-1}$ gives $g_{\tau-1} = g_\tau - 2a\,\Delta\theta_{\tau-1}$, hence $2a = (g_\tau - g_{\tau-1})/\Delta\theta_{\tau-1}$. Setting the next gradient $g(\theta_\tau + \Delta\theta_\tau) = g_\tau + 2a\,\Delta\theta_\tau = 0$ yields:
   $$\Delta\theta_\tau = -\frac{g_\tau}{2a} = \frac{g_\tau}{g_{\tau-1} - g_\tau}\,\Delta\theta_{\tau-1}.$$
   *Practical safeguards:* If curvature is non-positive ($g_{\tau-1} - g_\tau \le 0$ for $\Delta\theta_{\tau-1} < 0$, or zero denominator), fall back to SGD; cap $|\Delta\theta_\tau| \le \mu_{\max}|\Delta\theta_{\tau-1}|$ (typically $\mu_{\max} = 1.75$).

#### Worked Example 14.7 — Newton vs. Erroneous $\frac{1}{2}$-Newton, LM Damping & QuickProp
- **Convex quadratic** $f(x, y) = 5x^2 + 0.5y^2$ from $(2, 4)$ ($f = 28.00$, $\mathbf{H} = \mathrm{diag}(10, 1)$, $\mathbf{g} = [20, 4]^\top$):
  - **Correct Newton:** $(2,4) - (2,4) = \mathbf{(0.00, 0.00)}$, $f = \mathbf{0.00}$ (exact in 1 step).
  - **Buggy $\frac{1}{2}$-Newton (`4F10.tex`):** $(2,4) - (1,2) = \mathbf{(1.00, 2.00)}$, $f = \mathbf{7.00}$ (only halves the error; linear rate $0.5^k$).
- **Saddle** $f(x, y) = x^2 - y^2$ at $(1, 1)$ ($\mathbf{H} = \mathrm{diag}(2, -2)$, $\mathbf{g} = [2, -2]^\top$):
  - Raw Newton step $\mathbf{d}_{\mathrm{raw}} = -\mathbf{H}^{-1}\mathbf{g} = [-1, -1]^\top$ gives $\mathbf{g}^\top\mathbf{d}_{\mathrm{raw}} = \mathbf{0.0000}$ (**not** a descent direction!).
  - LM damping with $\lambda_{\mathrm{LM}} = 3.0$: $\mathbf{H} + 3\mathbf{I} = \mathrm{diag}(5, 1) \succ 0$, $\mathbf{d}_{\mathrm{LM}} = [-0.4, 2.0]^\top$, giving $\mathbf{g}^\top\mathbf{d}_{\mathrm{LM}} = \mathbf{-4.800000 < 0}$ (strict descent).
- **QuickProp** on $f(\theta) = 0.25\theta^4 + 0.5\theta^2$ ($g(\theta) = \theta^3 + \theta$) with $\theta_{\tau-1} = 2.0$ ($g = 10.0000$) and $\theta_\tau = 1.5$ ($g = 4.8750$, $\Delta\theta_{\tau-1} = -0.5$):
  $$\Delta\theta_\tau = \frac{4.8750}{10.0000 - 4.8750}(-0.5) = \mathbf{-0.475610} \implies \theta_{\tau+1} = \mathbf{1.024390}\;\;(g = 2.099360).$$
  For comparison, exact Newton ($f''(1.5) = 7.75$) gives $\Delta\theta_{\mathrm{N}} = -4.875/7.75 = -0.629032 \implies \theta_{\mathrm{N}} = 0.870968$ ($g = 1.531671$).

### 14.3.5 Architectures for Deep Optimization & Sparse Scaling

- **Residual Networks (ResNets — He et al. 2016):** Instead of learning a direct map $\mathbf{y} = \mathcal{H}(\mathbf{x})$, each block learns the residual $\mathcal{F}(\mathbf{x}) = \mathcal{H}(\mathbf{x}) - \mathbf{x}$:
  $$\mathbf{h}^{(\ell+1)} = \mathbf{h}^{(\ell)} + \mathcal{F}_\ell(\mathbf{h}^{(\ell)}).$$
  Unrolling from $k$ to $L$ gives $\mathbf{h}^{(L)} = \mathbf{h}^{(k)} + \sum_{\ell=k}^{L-1}\mathcal{F}_\ell(\mathbf{h}^{(\ell)})$, so the gradient contains an **unattenuated identity highway**:
  $$\frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(k)}} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}^{(L)}}\left(\mathbf{I} + \frac{\partial}{\partial \mathbf{h}^{(k)}}\sum_{\ell=k}^{L-1}\mathcal{F}_\ell(\mathbf{h}^{(\ell)})\right).$$
- **Highway Networks (Srivastava et al. 2015):** Generalize skip connections with a learned sigmoid transform gate $\mathbf{T}(\mathbf{x}) = \sigma(\mathbf{W}_T\mathbf{x} + \mathbf{b}_T)$:
  $$\mathbf{y} = \mathbf{T}(\mathbf{x})\odot \mathcal{F}(\mathbf{x}) + (\mathbf{1} - \mathbf{T}(\mathbf{x}))\odot \mathbf{x}.$$
  Setting $\mathbf{T} \equiv \frac{1}{2}$ (up to scaling) recovers additive residuals; biasing $\mathbf{b}_T < 0$ initially favors identity carry-through.
- **Lottery Ticket Hypothesis (Frankle & Carbin 2019):** A dense, randomly initialized network $f(\mathbf{x}; \boldsymbol{\theta}_0)$ contains sparse subnetworks (**winning tickets**) $f(\mathbf{x}; \mathbf{m}\odot\boldsymbol{\theta}_0)$ ($\mathbf{m}\in\{0,1\}^{|\boldsymbol{\theta}|}$) that — when trained in isolation from their **original** initialization $\boldsymbol{\theta}_0$ — match or exceed the full network's accuracy in comparable or fewer iterations. Randomly re-initializing the same mask $\mathbf{m}$ typically degrades performance significantly.
- **Mixture of Experts (MoE) & Switch Transformer:** Classic MoE combines $M$ expert models using an input-dependent gating distribution:
  $$P(y \mid \mathbf{x}^*, \boldsymbol{\theta}) = \sum_{m=1}^M P(e_m \mid \mathbf{x}^*, \boldsymbol{\theta})\,P(y \mid \mathbf{x}^*, \boldsymbol{\theta}, e_m), \qquad P(e_m\mid\mathbf{x}^*) = \mathrm{softmax}(\mathbf{W}_g\mathbf{x}^*)_m.$$
  Evaluating all $M$ experts scales compute linearly in $M$. The **Switch Transformer** (Fedus et al. 2021) routes each token sparsely to only the **top-1 expert** $m^* = \arg\max_m p_m(\mathbf{x})$, multiplying the selected expert's output by its routing probability $p_{m^*}(\mathbf{x})$ so gradients still train the router. To prevent **router collapse** (all tokens routed to one expert), training adds a differentiable load-balancing auxiliary loss $\mathcal{L}_{\mathrm{aux}} = \alpha_{\mathrm{bal}}\,M\sum_{m=1}^M f_m P_m$, where $f_m$ is the fraction of tokens dispatched to expert $m$ and $P_m$ is the mean router probability for expert $m$.

---

## `14.4` Random-Feature ELMs, Differentiable Order Selection, MixUp & Metric Meta-Learning (Prototypical Networks)

### 14.4.1 Polynomial Feature Counts & Differentiable Order Selection (`SingleOrderChooser`)

For a $D$-dimensional input $\mathbf{x}\in\mathbb{R}^D$, the number of distinct monomials (combinations with replacement — **stars and bars**) of **exact** degree $m$ and **cumulative** degree $\le M$ are:
$$p_{\mathrm{exact}}(D, m) = \binom{D + m - 1}{m}, \qquad p_{\le M}(D) = \sum_{m=0}^M \binom{D + m - 1}{m} = \binom{D + M}{M}.$$

In `comp0197/task1/task1a.py`, `SingleOrderChooser` replaces discrete cross-validation over $m\in\{1,\dots,M_{\max}\}$ with a **differentiable mixture of logistic models** parameterized by gating logits $\boldsymbol{\theta}\in\mathbb{R}^{M_{\max}}$ and per-order weights $\mathbf{w}_m\in\mathbb{R}^{p_{\mathrm{exact}}(D,m)}$:
$$\hat{y}(\mathbf{x}) = \sum_{m=1}^{M_{\max}} \pi_m\,\sigma\!\big(\boldsymbol{\phi}_m(\mathbf{x})^\top\mathbf{w}_m\big), \qquad \boldsymbol{\pi} = \mathrm{softmax}(\boldsymbol{\theta}).$$
At inference, the model selects the single discrete order $\hat{M} = \arg\max_m \pi_m$.

> **Errata Fixes (`E-P0-30` — `comp0197/task1/`):**
> 1. **Zero weight decay on gating logits $\boldsymbol{\theta}$:** Applying `weight_decay=0.01` to *all* `model.parameters()` penalizes $\|\boldsymbol{\theta}\|_2^2$, pushing $\boldsymbol{\theta}\to\mathbf{0}$ and biasing $\boldsymbol{\pi}$ artificially toward uniform $(1/M_{\max},\dots,1/M_{\max})$. Put $\boldsymbol{\theta}$ in a separate optimizer parameter group with `weight_decay=0.0`.
> 2. **Smooth RMSE loss:** `MyRootMeanSquare` computes $\sqrt{\mathrm{MSE}}$, whose derivative $\frac{1}{2\sqrt{\mathrm{MSE}}}$ blows up (`NaN`) at $\mathrm{MSE} = 0$. Replace with $\sqrt{\mathrm{MSE} + \varepsilon}$ ($\varepsilon = 10^{-8}$).

### 14.4.2 Convolutional Extreme Learning Machines (ELM), Ridge LS, MixUp & Data-Leakage Hygiene

A **Convolutional ELM** (`comp0197/task2/`) freezes a randomly initialized `Conv2d` layer ($\mathbf{W}_{\mathrm{conv}} \sim \mathcal{N}(0, \sigma_{\mathrm{init}}^2)$), applies ReLU (and optionally pooling before flattening), producing fixed random features $\mathbf{h}_n \in \mathbb{R}^P$ stacked into $\mathbf{H}\in\mathbb{R}^{N\times P}$. Only the linear readout $(\mathbf{W}, \mathbf{b})$ is trained — either by mini-batch SGD with cross-entropy, or in **closed form** via incremental Ridge least squares against one-hot targets $\mathbf{Y}\in\{0,1\}^{N\times K}$.

To solve for an **unpenalized bias** alongside regularized weights (fixing `E-P0-30`'s zeroed bias in `task2a.py`), augment $\tilde{\mathbf{H}} = [\mathbf{H},\, \mathbf{1}_N] \in \mathbb{R}^{N\times(P+1)}$ and construct the diagonal penalty matrix $\mathbf{D}_\lambda = \mathrm{diag}(\lambda,\dots,\lambda, 0) \in \mathbb{R}^{(P+1)\times(P+1)}$:
$$\mathbf{A} = \sum_{\text{batch}} \tilde{\mathbf{H}}_b^\top \tilde{\mathbf{H}}_b, \qquad \mathbf{B} = \sum_{\text{batch}} \tilde{\mathbf{H}}_b^\top \mathbf{Y}_b, \qquad (\mathbf{A} + \mathbf{D}_\lambda)\tilde{\mathbf{W}} = \mathbf{B},$$
where the last row of $\tilde{\mathbf{W}}\in\mathbb{R}^{(P+1)\times K}$ gives the exact bias $\mathbf{b}^\top$ and the top $P$ rows give $\mathbf{W}$.

- **Memory/compute trade-off:** Flattening raw `32×32` CIFAR-10 feature maps with $C_{\mathrm{hid}} = 16$ gives $P = 16\times 32\times 32 = 16{,}384$. Storing $\mathbf{A}\in\mathbb{R}^{P\times P}$ in `float32` requires **$1.074\text{ GB}$ ($1.000\text{ GiB}$)** and solving $(\mathbf{A}+\mathbf{D}_\lambda)\tilde{\mathbf{W}}=\mathbf{B}$ takes $\sim P^3/3 \approx 1.466\times 10^{12}$ FLOPs! Applying **spatial pooling** (e.g., `AdaptiveAvgPool2d((4,4))` or GAP) cuts $P$ dramatically, reducing cost by orders of magnitude.
- **MixUp (Zhang et al. 2018):** Sample $\lambda_{\mathrm{mix}} \sim \mathrm{Beta}(\alpha, \alpha)$ and a random batch permutation $\pi$, forming convex input/label combinations:
  $$\tilde{\mathbf{x}}_i = \lambda_{\mathrm{mix}}\mathbf{x}_i + (1-\lambda_{\mathrm{mix}})\mathbf{x}_{\pi(i)}, \qquad \tilde{\mathbf{y}}_i = \lambda_{\mathrm{mix}}\mathbf{y}_i + (1-\lambda_{\mathrm{mix}})\mathbf{y}_{\pi(i)}.$$
  By linearity of cross-entropy in the target vector, $\mathcal{L}_{\mathrm{CE}}(f(\tilde{\mathbf{x}}_i), \tilde{\mathbf{y}}_i) = \lambda_{\mathrm{mix}}\mathcal{L}_{\mathrm{CE}}(f(\tilde{\mathbf{x}}_i), y_i) + (1-\lambda_{\mathrm{mix}})\mathcal{L}_{\mathrm{CE}}(f(\tilde{\mathbf{x}}_i), y_{\pi(i)})$.
- **Ensemble ELM:** Averaging logits of $M$ independently initialized ELMs reduces variance from random feature draws.
- **The Two Commandments of Data Hygiene (`dl_for_computer_vision/nb0` C47 & `E-P0-30`):** Never train on test data, and **never select hyperparameters on test data**. Always carve out a disjoint validation split from the training set (e.g., 45k train / 5k val / 10k test on CIFAR-10) and evaluate test accuracy exactly once.

#### Worked Example 14.8 — Polynomial Counts, MixUp Beta Moments & Unpenalized-Bias Ridge ELM
- **Monomial counts ($D = 5$):**
  $M=1$: $p_{\mathrm{exact}}=5, p_{\le 1}=6$; $\;M=2$: $p_{\mathrm{exact}}=15, p_{\le 2}=21$; $\;M=3$: $p_{\mathrm{exact}}=35, p_{\le 3}=56$; $\;M=4$: $p_{\mathrm{exact}}=70, p_{\le 4}=126$; $\;M=5$: $p_{\mathrm{exact}}=126, p_{\le 5}=252$.
- **MixUp Beta($\alpha, \alpha$) variance** ($\mathbb{E}[\lambda_{\mathrm{mix}}] = 0.5$): $\alpha=0.2 \to \mathrm{Var}=0.178571$; $\alpha=0.4 \to \mathrm{Var}=0.138889$; $\alpha=1.0 \to \mathrm{Var}=0.083333$; $\alpha=2.0 \to \mathrm{Var}=0.050000$.
- **Bias handling in Ridge ELM ($\lambda = 0.1$):** Consider 4 observations $\mathbf{H} = \begin{bmatrix}1&0\\2&1\\0&2\\1&2\end{bmatrix}$ generated from $y = 8 + 2h_1 + 2h_2$ (strong intercept): $\mathbf{y} = [10, 13, 12, 14]^\top$ (note row 2 has $8+4+2=14$, perturbed to $13$).

| Bias Treatment | Weights $\mathbf{w}$ | Intercept $b$ | Train MSE |
|---|---|---:|---:|
| Zeroed bias (`task2a.py` bug) | $[4.935459,\; 4.973424]^\top$ | $0.000000$ | **$8.511268$** |
| Penalized bias ($\lambda$ on $b$) | $[1.921226,\; 2.308401]^\top$ | $7.261730$ | $0.223159$ |
| **Unpenalized augmented bias** ($\mathbf{D}_\lambda$ last entry $0$) | $[1.323972,\; 1.780341]^\top$ | $8.700602$ | **$0.064374$** |

Zeroing the bias in `task2a.py` inflates the MSE by **$>130\times$** and severely distorts the slope weights to compensate for the missing intercept.

### 14.4.3 Metric & Amortized Meta-Learning (Prototypical Networks)

In **episodic few-shot meta-learning**, each task $\tau$ provides a **support set** $\mathcal{S}_\tau = \{(\mathbf{x}_i, y_i)\}$ (used to adapt/form prototypes) and a **disjoint query set** $\mathcal{Q}_\tau$ (used to compute the meta-training loss so the learner generalizes rather than memorizes).

- **Prototypical Networks (Snell et al. 2017):** A shared embedding network $f_{\boldsymbol{\theta}} : \mathbb{R}^D \to \mathbb{R}^E$ maps inputs into metric space. Each class prototype is the support mean:
  $$\mathbf{c}_k = \frac{1}{|\mathcal{S}_k|} \sum_{(\mathbf{x}_i, y_i) \in \mathcal{S}_k} f_{\boldsymbol{\theta}}(\mathbf{x}_i).$$
  A query point $\mathbf{x}^*$ receives **raw logits** equal to negative squared Euclidean distance to each prototype:
  $$z_k(\mathbf{x}^*) = -\|f_{\boldsymbol{\theta}}(\mathbf{x}^*) - \mathbf{c}_k\|_2^2, \qquad P(y=k \mid \mathbf{x}^*, \mathcal{S}) = \frac{\exp(z_k(\mathbf{x}^*))}{\sum_j \exp(z_j(\mathbf{x}^*))}.$$
- **Proof of Linear-Classifier Equivalence:** Expand the negative squared distance:
  $$-\|f(\mathbf{x}^*) - \mathbf{c}_k\|_2^2 = -\underbrace{\|f(\mathbf{x}^*)\|_2^2}_{\text{constant across } k} + \underbrace{2\mathbf{c}_k^\top}_{\mathbf{w}_k^\top} f(\mathbf{x}^*) \underbrace{- \|\mathbf{c}_k\|_2^2}_{b_k}.$$
  Because softmax is shift-invariant, the constant $-\|f(\mathbf{x}^*)\|_2^2$ cancels identically! Thus, Prototypical Networks induce a **linear classifier** in embedding space with weights $\mathbf{w}_k = 2\mathbf{c}_k$ and biases $b_k = -\|\mathbf{c}_k\|_2^2$.

> **Errata Fix (`E-P0-28` — `comp0168/prototypical-network-tutorial.ipynb`):**
> `PrototypeNetwork.fit()` returns the **log-probability** $\ln p_1 = z_1 - \mathrm{logsumexp}(\mathbf{z}) \in (-\infty, 0]$, and the training loop passes it as `logits=` into `dist.Bernoulli(logits=...)`! This applies sigmoid *a second time*, capping the predicted probability at $\sigma(\ln p_1) = \frac{p_1}{1 + p_1} \le \mathbf{0.5}$ for all inputs!
> - **Correct binary logit:** $\text{logit} = z_1 - z_0 = \ln\frac{p_1}{1 - p_1} \in (-\infty, +\infty)$ (or use `dist.Categorical(logits=z)` directly for $K \ge 2$).
> - **Support/query leakage & `np.int`:** Split each task into disjoint support $\mathcal{S}_\tau$ and query $\mathcal{Q}_\tau$ *after* applying the random permutation `idx` (which `MetaLogisticRegression` computes and ignores!), and replace removed `np.int(...)` with Python `int(...)` (`E-P1-04`).

- **Amortized `MetaLogisticRegression` (DeepSets-style):** Embeds each support example via $\phi_{\mathrm{emb}}$, pools per class by mean (permutation-invariant over support order), concatenates $[\mathbf{h}_0, \mathbf{h}_1]$, and predicts linear classifier weights $\hat{\mathbf{w}} = g_{\mathrm{out}}([\mathbf{h}_0, \mathbf{h}_1])$ evaluated on **query** points $\boldsymbol{\Phi}_{\mathcal{Q}}\hat{\mathbf{w}}$.

#### Worked Example 14.9 — Prototypical Network Equivalence & Quantifying the `E-P0-28` Bug
Support set in $\mathbb{R}^2$: $\mathcal{S}_0 = \{(0,0), (2,0)\} \implies \mathbf{c}_0 = [1, 0]^\top$; $\;\mathcal{S}_1 = \{(0,4), (2,4)\} \implies \mathbf{c}_1 = [1, 4]^\top$. Query point $\mathbf{x}^* = [1, 3]^\top$:
- Negative squared distances: $z_0 = -(0^2 + 3^2) = -9.0$, $z_1 = -(0^2 + 1^2) = -1.0 \implies \mathbf{p} = [0.000335, \mathbf{0.999665}]^\top$.
- Linear equivalence ($\mathbf{w}_k = 2\mathbf{c}_k, b_k = -\|\mathbf{c}_k\|_2^2$): $\ell_0 = 2(1\cdot 1 + 0\cdot 3) - 1 = 1.0$, $\ell_1 = 2(1\cdot 1 + 4\cdot 3) - 17 = 9.0 \implies \mathrm{softmax}([1.0, 9.0]) = [0.000335, \mathbf{0.999665}]^\top$ (exact match; logit diff $9 - 1 = -1 - (-9) = 8.0$).
- **Quantifying `E-P0-28` double-sigmoid:**
  - On this query ($p_1 = 0.999665$): $\ln p_1 = -0.000335 \implies \sigma(\ln p_1) = \mathbf{0.499916}$ (wrong class under $0.5$ threshold!).
  - At true $p = 0.90$: $\sigma(\ln 0.90) = \frac{0.90}{1.90} = \mathbf{0.473684}$.
  - At true $p = 1.00$: $\sigma(\ln 1.00) = \sigma(0) = \mathbf{0.500000}$ (hard upper bound!).

---

## Companion Lab `L17` — From-Scratch Backprop, Modular NumPy MLP & PyTorch Verification

> **Sources:** `Maths-for-ML/tutorials/backprop.ipynb`, `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/08_NeuralNets/`, `dl_for_computer_vision/lecture_notes_0.ipynb` & `mlp.py`.
> **Stack:** Python (`numpy`, `torch`, `matplotlib`). *Note: Because this VM is offline with no third-party packages installed, all Python blocks below were syntax-checked via `ast.parse` and `py_compile`; third-party execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.*
> **Security (`E-P0-01`):** The broken Azure Vision API demo referencing `api_key.txt` in `dl_for_computer_vision/lecture_notes_0.ipynb` Cell 5 is **permanently removed**. Do not copy or inspect any secret file.

### Guided Milestones (Attempt Before Checking `L17 SOLUTIONS`)

- **Milestone 1 — Batched 4-Hidden-Layer `tanh` Backprop vs. PyTorch `autograd`:**
  1. Generate $N = 200$ synthetic regression pairs $(x_n, y_n)$ with $x_n \in [-3, 3]$, $y_n = 0$ if $|x_n| < 1$ else $\sin(3x_n) + 0.3\,\mathrm{sign}(x_n)$, plus noise $0.1\varepsilon_n$. Shapes: `x: (200, 1)`, `y: (200, 1)`.
  2. Build `[1, 16, 16, 16, 16, 1]` with row-convention weights `W[i]: (n_in, n_out)` and `b[i]: (n_out,)`. Save clones for PyTorch.
  3. Implement manual forward & backward passes (remember `grad_y_pred = 2 * (y_pred - y) / y_pred.numel()` because `F.mse_loss` averages over all elements!).
  4. Copy `W[i].T` into `nn.Linear.weight` and verify at step 0 via `torch.testing.assert_close`.
  - *Hint:* Verify `loss.item()` matches between manual and `autograd` across 3,000 epochs ($\eta = 0.02$).

- **Milestone 2 — Fixed Modular NumPy Layers (`comp0137/08_NeuralNets`):**
  Implement `AffineLayer`, `ReLULayer`, `SigmoidLayer`, `SoftplusLayer`, and `CrossEntropySoftmaxLayer` with **no bugs**:
  - `AffineLayer(n_in, n_out, init="he")`: augment `x: (B, n_in)` → `(B, n_in+1)`; use He std $\sqrt{2/n_{\mathrm{in}}}$ (or explicit `"lecun"` $\sqrt{1/n_{\mathrm{in}}}$ — fixing the mislabel in `E-P0-27`!).
  - `SigmoidLayer.backward(dLdy)`: multiply `dLdy` by **`self.y * (1.0 - self.y)`** — NEVER `sigmoid(dLdy)` (`E-P0-27` bug!).
  - `SoftplusLayer.forward(x)`: use overflow-safe `np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))`.
  - `CrossEntropySoftmaxLayer.backward(dLdy=1.0)`: return **`dLdy * (self.softmax_output - self.target) / B`** — honoring both `1/B` and upstream scalar `dLdy` (`E-P0-27` bug!).
  - Remember to initialize `dydx = np.zeros_like(self.x, dtype=float)` in `ReLULayer` if integer inputs could be passed.

- **Milestone 3 — 20-Layer Vanishing Gradient Demo & `nn.Module.forward` Hygiene:**
  Reproduce the 20-layer width-2 gradient magnitude sweep comparing `sigmoid` vs. `relu` on log/linear scales (fixing `dl_for_cv/mlp.py` line 27 to override **`forward(self, x)`**, NOT `__call__`, and wrapping `evaluate_model()` in `with torch.no_grad():` — `E-P1-06`).

### Separate Verification Checks & Reference Solutions (`L17 SOLUTIONS`)

> `[RUNTIME UNVERIFIED — offline VM]` — verified with `ast.parse` and `py_compile` only.

```python
# L17 SOLUTIONS & VERIFICATION CHECKS [RUNTIME UNVERIFIED — offline VM]
import numpy as np


class AffineLayer:
    def __init__(self, n_in: int, n_out: int, init: str = "he", rng=None):
        rng = np.random.default_rng(1337) if rng is None else rng
        if init == "he":
            scale = np.sqrt(2.0 / n_in)
        elif init == "lecun":
            scale = np.sqrt(1.0 / n_in)
        elif init == "xavier":
            scale = np.sqrt(2.0 / (n_in + n_out))
        else:
            raise ValueError(f"Unknown init scheme: {init}")
        b = 0.01 * np.ones((1, n_out), dtype=np.float64)
        self.W = np.concatenate(
            [scale * rng.standard_normal((n_in, n_out)), b], axis=0
        )
        self.x = None
        self.y = None
        self.dLdW = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_aug = np.concatenate(
            [x, np.ones((x.shape[0], 1), dtype=x.dtype)], axis=1
        )
        self.x = x_aug
        self.y = x_aug @ self.W
        return self.y

    def backward(self, dLdy: np.ndarray) -> np.ndarray:
        self.dLdW = self.x.T @ dLdy
        return dLdy @ self.W[:-1, :].T


class ReLULayer:
    def __init__(self):
        self.x = None
        self.y = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        self.y = np.maximum(0.0, x)
        return self.y

    def backward(self, dLdy: np.ndarray) -> np.ndarray:
        mask = (self.x > 0).astype(dLdy.dtype)
        return dLdy * mask


class SigmoidLayer:
    def __init__(self):
        self.y = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_clip = np.clip(x, -500.0, 500.0)
        self.y = 1.0 / (1.0 + np.exp(-x_clip))
        return self.y

    def backward(self, dLdy: np.ndarray) -> np.ndarray:
        # Fixed E-P0-27: use cached self.y, NEVER sigmoid(dLdy)
        return dLdy * self.y * (1.0 - self.y)


class SoftplusLayer:
    def __init__(self):
        self.x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))

    def backward(self, dLdy: np.ndarray) -> np.ndarray:
        sig = 1.0 / (1.0 + np.exp(-np.clip(self.x, -500.0, 500.0)))
        return dLdy * sig


class CrossEntropySoftmaxLayer:
    def __init__(self):
        self.softmax_output = None
        self.target = None

    def forward(self, x: np.ndarray, target: np.ndarray) -> float:
        x_shift = x - np.amax(x, axis=1, keepdims=True)
        ex = np.exp(x_shift)
        self.softmax_output = ex / np.sum(ex, axis=1, keepdims=True)
        self.target = target
        batch_size = x.shape[0]
        return float(
            -np.sum(target * np.log(self.softmax_output + 1e-15)) / batch_size
        )

    def backward(self, dLdy: float = 1.0) -> np.ndarray:
        # Fixed E-P0-27: honor BOTH scalar upstream dLdy and 1/batch_size
        batch_size = self.softmax_output.shape[0]
        return dLdy * (self.softmax_output - self.target) / batch_size


def verify_layer_finite_diff(layer_fn, x: np.ndarray, eps: float = 1e-6):
    """Compare analytical backward(dLdy) against central finite differences."""
    rng = np.random.default_rng(0)
    y = layer_fn.forward(x.copy())
    dLdy = rng.standard_normal(y.shape)
    grad_ana = layer_fn.backward(dLdy)
    grad_num = np.zeros_like(x, dtype=np.float64)
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        fp = np.sum(dLdy * layer_fn.forward(xp))
        fm = np.sum(dLdy * layer_fn.forward(xm))
        grad_num[idx] = (fp - fm) / (2.0 * eps)
    max_err = float(np.max(np.abs(grad_ana - grad_num)))
    assert max_err < 1e-6, f"Finite-diff mismatch: {max_err:.3e}"
    return max_err


def run_l17_checks():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((4, 3))
    print("Affine err:", verify_layer_finite_diff(AffineLayer(3, 5), x))
    print("ReLU err:", verify_layer_finite_diff(ReLULayer(), x + 0.1))
    print("Sigmoid err:", verify_layer_finite_diff(SigmoidLayer(), x))
    print("Softplus err:", verify_layer_finite_diff(SoftplusLayer(), x))

    ce = CrossEntropySoftmaxLayer()
    logits = np.array([[-0.1, 0.3], [0.2, -0.3]], dtype=np.float64)
    target = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ce.forward(logits, target)
    upstream = -0.1
    dLdx_ana = ce.backward(upstream)
    dLdx_num = np.zeros_like(logits)
    eps = 1e-6
    for idx in np.ndindex(logits.shape):
        lp, lm = logits.copy(), logits.copy()
        lp[idx] += eps
        lm[idx] -= eps
        dLdx_num[idx] = upstream * (
            ce.forward(lp, target) - ce.forward(lm, target)
        ) / (2.0 * eps)
    ce_err = float(np.max(np.abs(dLdx_ana - dLdx_num)))
    assert ce_err < 1e-6, f"CE-Softmax error: {ce_err:.3e}"
    print("CE-Softmax err:", ce_err)
```

```python
# L17 Milestone 1 & 3 PyTorch Check [RUNTIME UNVERIFIED — offline VM]
import torch
import torch.nn as nn
import torch.nn.functional as F


def verify_manual_vs_autograd(seed: int = 42, epochs: int = 3000, lr: float = 0.02):
    torch.manual_seed(seed)
    N = 200
    x = torch.linspace(-3, 3, N).unsqueeze(1)  # (200, 1)
    y = torch.where(
        x.abs() < 1.0,
        torch.zeros_like(x),
        torch.sin(3 * x) + 0.3 * torch.sign(x),
    ) + 0.1 * torch.randn_like(x)

    widths = [1, 16, 16, 16, 16, 1]
    W = [torch.randn(widths[i], widths[i + 1]) * 0.5 for i in range(len(widths) - 1)]
    b = [torch.zeros(widths[i + 1]) for i in range(len(widths) - 1)]
    init_W = [w.clone() for w in W]
    init_b = [bi.clone() for bi in b]

    first_dW, first_db = None, None
    for t in range(epochs):
        h = [x]
        for i in range(len(W) - 1):
            h.append(torch.tanh(h[-1] @ W[i] + b[i]))
        y_pred = h[-1] @ W[-1] + b[-1]
        grad_y_pred = 2.0 * (y_pred - y) / y_pred.numel()

        dW, db = [None] * len(W), [None] * len(b)
        dW[-1] = h[-1].T @ grad_y_pred
        db[-1] = grad_y_pred.sum(0)
        delta = grad_y_pred @ W[-1].T
        for i in reversed(range(len(W) - 1)):
            delta = delta * (1.0 - h[i + 1] ** 2)
            dW[i] = h[i].T @ delta
            db[i] = delta.sum(0)
            if i != 0:
                delta = delta @ W[i].T
        if t == 0:
            first_dW, first_db = [g.clone() for g in dW], [g.clone() for g in db]
        for i in range(len(W)):
            W[i] -= lr * dW[i]
            b[i] -= lr * db[i]

    model = nn.Sequential(
        nn.Linear(1, 16), nn.Tanh(),
        nn.Linear(16, 16), nn.Tanh(),
        nn.Linear(16, 16), nn.Tanh(),
        nn.Linear(16, 16), nn.Tanh(),
        nn.Linear(16, 1),
    )
    linear_layers = list(model[::2])
    with torch.no_grad():
        for layer, w0, b0 in zip(linear_layers, init_W, init_b):
            layer.weight.copy_(w0.T)  # nn.Linear stores (out, in)
            layer.bias.copy_(b0)

    F.mse_loss(model(x), y).backward()
    for layer, gw, gb in zip(linear_layers, first_dW, first_db):
        torch.testing.assert_close(layer.weight.grad, gw.T)
        torch.testing.assert_close(layer.bias.grad, gb)
    return "PASS: manual and autograd gradients match exactly at step 0"


class CleanMLP(nn.Module):
    """Fixed E-P1-06: override forward(), not __call__()."""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.linear0 = nn.Linear(input_dim, hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear1(torch.tanh(self.linear0(x)))
```

*(Note: Upstream `comp0137/08_NeuralNets/Practical10b.ipynb` loads pretrained `weights.mat` and `mnist_test.mat` to run a 784–500–500–500–784 autoencoder PCA latent traversal; those `.mat` binaries are skipped here and flagged `[UNVERIFIED / SKIPPED]` in the Appendix.)*

---

## Companion Lab `L18` — Order-Selection Mixture, Conv-ELM & Prototypical Networks

> **Sources:** `ucl-machine-learning-msc/comp0197-applied-deep-learning/coursework-individual/{task1,task2}/*`, `comp0168-machine-learning-seminar/tutorial-notebooks/prototypical-network-tutorial.ipynb`.
> **Stack:** Python (`torch`, `torchvision`, `numpy`, `sklearn`). Tagged **`[RUNTIME UNVERIFIED — offline VM]`**.

### Guided Milestones (Attempt Before Checking `L18 SOLUTIONS`)

- **Milestone 1 — `SingleOrderChooser` & Smooth RMSE (`comp0197/task1`):**
  1. Build exact-order polynomial features `Phi_m: (N, comb(D + m - 1, m))`.
  2. Fix `SafeRMSELoss`: return `torch.sqrt(mse + 1e-8)` so gradients remain finite when residual $\to 0$ (`E-P0-30`).
  3. Build `SingleOrderChooser(D, M_max)` with logits `theta: (M_max,)` and `ParameterList` of `w_m`.
  4. Configure `SGD` with **two parameter groups**: `{"params": model.w_list.parameters(), "weight_decay": 0.01}` and `{"params": [model.theta], "weight_decay": 0.0}` (`E-P0-30`).

- **Milestone 2 — Conv-ELM, Augmented-Bias Ridge LS & Leakage-Free Validation (`comp0197/task2`):**
  1. Add `AdaptiveAvgPool2d((pool_hw, pool_hw))` (or configurable `spatial_size`) inside `FixedConvELM` so the flattened dimension `P = hidden_channels * pool_hw**2` stays tractable (avoiding the hardcoded `32*32` and 1 GB `16384×16384` matrix!).
  2. In `fit_elm_ls`, augment `h_aug = torch.cat([h, torch.ones(B, 1, device=h.device)], dim=1)` and penalize only the first `P` diagonal entries (`D_lam[-1, -1] = 0.0`), writing `W_aug[:-1].T` to `weight` and `W_aug[-1]` to `bias` (`E-P0-30`).
  3. Fix `CleanMixUp` so it **never** resets global RNG seeds inside `__init__` and generates `torch.randperm(batch_size, device=x.device)` (`E-P0-30`).
  4. Split `train` into **disjoint train/val** subsets (never touch `test_loader` during grid/random search!). Provide a synthetic tensor fallback if CIFAR-10 cannot be downloaded.

- **Milestone 3 — Fixed Prototypical Network & `MetaLogisticRegression` (`comp0168`):**
  1. Implement `FixedPrototypeNetwork` returning **raw negative squared Euclidean distances** `z: (N_q, 2)` (so `binary_logit = z[:, 1] - z[:, 0]`, eliminating the `E-P0-28` double-sigmoid $\le 0.5$ cap!).
  2. On every episode, shuffle with `idx = torch.randperm(len(y))`, split into **disjoint** `support` and `query` indices, call `fit(support)`, and compute loss **strictly on `query`** (`E-P0-28`).
  3. Replace deprecated `np.int(...)` with Python `int(...)` (`E-P1-04`), and actually index `Phi[idx]` / `y[idx]` in `MetaLogisticRegression`.

### Separate Verification Checks & Reference Solutions (`L18 SOLUTIONS`)

> `[RUNTIME UNVERIFIED — offline VM]` — verified with `ast.parse` and `py_compile` only.

```python
# L18 SOLUTIONS & VERIFICATION CHECKS [RUNTIME UNVERIFIED — offline VM]
import math
from itertools import combinations_with_replacement
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist


# --- Milestone 1: SafeRMSE & SingleOrderChooser (fixes E-P0-30) ---
class SafeRMSELoss(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = torch.mean((y_pred - target) ** 2)
        return torch.sqrt(mse + self.eps)


def build_exact_poly(X: torch.Tensor, order: int) -> torch.Tensor:
    N, D = X.shape
    if order == 0:
        return torch.ones((N, 1), dtype=X.dtype, device=X.device)
    combos = list(combinations_with_replacement(range(D), order))
    cols = []
    for combo in combos:
        col = torch.ones(N, dtype=X.dtype, device=X.device)
        for j in combo:
            col = col * X[:, j]
        cols.append(col)
    return torch.stack(cols, dim=1)  # (N, comb(D + order - 1, order))


class SingleOrderChooser(nn.Module):
    def __init__(self, D: int, M_max: int):
        super().__init__()
        self.D = D
        self.M_max = M_max
        self.theta = nn.Parameter(torch.zeros(M_max))
        self.w_list = nn.ParameterList([
            nn.Parameter(0.01 * torch.randn(math.comb(D + m - 1, m)))
            for m in range(1, M_max + 1)
        ])

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.theta, dim=0)
        y_mix = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
        for idx in range(self.M_max):
            Phi_m = build_exact_poly(X, idx + 1)
            y_mix = y_mix + probs[idx] * torch.sigmoid(Phi_m @ self.w_list[idx])
        return y_mix

    def make_optimizer(self, lr: float = 0.01, weight_decay: float = 0.01):
        # Fixed E-P0-30: zero weight decay on gating logits theta
        return torch.optim.SGD([
            {"params": list(self.w_list.parameters()), "weight_decay": weight_decay},
            {"params": [self.theta], "weight_decay": 0.0},
        ], lr=lr)


# --- Milestone 2: FixedConvELM, Augmented Ridge LS & CleanMixUp (fixes E-P0-30) ---
class FixedConvELM(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        hidden_channels: int = 32,
        pool_hw: int = 4,
        std_init: float = 0.1,
        kernel_size: int = 5,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, hidden_channels,
            kernel_size=kernel_size, stride=1,
            padding=kernel_size // 2, bias=False,
        )
        with torch.no_grad():
            nn.init.normal_(self.conv.weight, mean=0.0, std=std_init)
        self.conv.weight.requires_grad_(False)
        self.pool = nn.AdaptiveAvgPool2d((pool_hw, pool_hw))
        self.hidden_dim = hidden_channels * pool_hw * pool_hw
        self.linear = nn.Linear(self.hidden_dim, num_classes, bias=True)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv(x))
        return self.pool(h).flatten(start_dim=1)  # (B, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.extract_features(x))


def fit_elm_ridge_augmented(
    elm: FixedConvELM,
    train_loader,
    ridge_lambda: float = 1e-2,
    device: str = "cpu",
):
    """Exact Ridge LS with UNPENALIZED augmented bias column (fixes E-P0-30)."""
    elm.to(device).eval()
    P = elm.hidden_dim
    K = elm.linear.out_features
    A = torch.zeros((P + 1, P + 1), dtype=torch.float64)
    B_mat = torch.zeros((P + 1, K), dtype=torch.float64)

    with torch.no_grad():
        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            h = elm.extract_features(inputs).cpu().to(torch.float64)
            ones = torch.ones((h.size(0), 1), dtype=torch.float64)
            h_aug = torch.cat([h, ones], dim=1)  # (B, P+1)
            Y_oh = F.one_hot(targets.cpu().long(), num_classes=K).to(torch.float64)
            A += h_aug.T @ h_aug
            B_mat += h_aug.T @ Y_oh

    reg = torch.full((P + 1,), ridge_lambda, dtype=torch.float64)
    reg[-1] = 0.0  # Do NOT penalize bias term
    W_aug = torch.linalg.solve(A + torch.diag(reg), B_mat)
    with torch.no_grad():
        elm.linear.weight.copy_(W_aug[:-1].T.to(device=device, dtype=elm.linear.weight.dtype))
        elm.linear.bias.copy_(W_aug[-1].to(device=device, dtype=elm.linear.bias.dtype))


class CleanMixUp:
    """Fixed E-P0-30: no global RNG reset; device-safe randperm."""
    def __init__(self, alpha: float = 0.4, generator: torch.Generator = None):
        self.alpha = alpha
        self.generator = generator

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        if self.alpha <= 0.0:
            return x, y, y, 1.0
        beta = dist.Beta(self.alpha, self.alpha)
        lam = float(beta.sample().item())
        perm = torch.randperm(x.size(0), generator=self.generator, device=x.device)
        return lam * x + (1.0 - lam) * x[perm], y, y[perm], lam


# --- Milestone 3: Fixed Prototypical Network & MetaLogisticRegression (E-P0-28, E-P1-04) ---
class FixedPrototypeNetwork(nn.Module):
    def __init__(self, in_dim: int = 10, hidden_dim: int = 200, emb_dim: int = 100):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, emb_dim),
            nn.Softplus(),
        )
        self.register_buffer("prototypes", None)

    def fit_support(self, Phi_s: torch.Tensor, y_s: torch.Tensor):
        emb = self.encoder(Phi_s)
        c0 = emb[y_s == 0].mean(dim=0)
        c1 = emb[y_s == 1].mean(dim=0)
        self.prototypes = torch.stack([c0, c1], dim=0)  # (2, emb_dim)

    def query_logits(self, Phi_q: torch.Tensor) -> torch.Tensor:
        # Raw negative squared Euclidean distances (NO logsumexp!)
        emb = self.encoder(Phi_q)  # (N_q, emb_dim)
        diff = emb[:, None, :] - self.prototypes[None, :, :]  # (N_q, 2, emb_dim)
        return -diff.pow(2).sum(dim=-1)  # (N_q, 2)

    def forward(self, Phi_q: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.query_logits(Phi_q), dim=-1)


def protonet_episode_loss(model: FixedPrototypeNetwork, Phi: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Fixed E-P0-28: permute AND split disjoint support vs query; use raw logits
    idx = torch.randperm(len(y), device=y.device)
    cutoff = int(0.5 * len(y))
    s_idx, q_idx = idx[:cutoff], idx[cutoff:]
    # Ensure both classes appear in support before updating
    if (y[s_idx] == 0).sum() == 0 or (y[s_idx] == 1).sum() == 0:
        return torch.tensor(0.0, device=y.device, requires_grad=True)
    model.fit_support(Phi[s_idx], y[s_idx])
    logits_q = model.query_logits(Phi[q_idx])  # (N_q, 2)
    return F.cross_entropy(logits_q, y[q_idx].long())


def verify_l18_checks():
    # 1. SafeRMSE zero-residual gradient must be finite
    rmse = SafeRMSELoss()
    p = torch.tensor([0.5, 0.5], requires_grad=True)
    loss = rmse(p, torch.tensor([0.5, 0.5]))
    loss.backward()
    assert torch.isfinite(p.grad).all(), "NaN gradient in SafeRMSE!"

    # 2. SingleOrderChooser optimizer param groups check
    chooser = SingleOrderChooser(D=5, M_max=4)
    opt = chooser.make_optimizer()
    assert opt.param_groups[1]["weight_decay"] == 0.0

    # 3. Prototypical net probability can exceed 0.5 (unlike buggy E-P0-28!)
    pn = FixedPrototypeNetwork(in_dim=4, hidden_dim=16, emb_dim=8)
    Phi = torch.cat([torch.zeros(6, 4) - 3.0, torch.zeros(6, 4) + 3.0], dim=0)
    y = torch.tensor([0] * 6 + [1] * 6)
    pn.fit_support(Phi[[0, 1, 6, 7]], y[[0, 1, 6, 7]])
    probs = pn(Phi[[2, 8]])
    assert probs.max().item() > 0.5, "ProtoNet capped at 0.5 (double-sigmoid bug)!"
```

---

## `14.Q` Worked Q&A & "Watch Out!" Pitfalls Box

> ### Watch Out! High-Yield Exam & Implementation Pitfalls
> 1. **LayerNorm variance bug (`E-P0-22`):** Squaring *outside* the sum $\big(\sum_j (z_j - \mu)\big)^2$ is always identically **$0$**. Always sum squared deviations: $\sum_j (z_j - \mu)^2$.
> 2. **LayerNorm vs. BatchNorm axis swap:** On `(B, D)`, BatchNorm reduces over `dim=0` (batch) and needs Bessel factor $\frac{B}{B-1}$ for unbiased eval variance; LayerNorm reduces over `dim=-1` (features) and is identical at train/eval.
> 3. **Weight decay on routing/order logits (`E-P0-30`):** Including `theta` in `SGD(..., weight_decay=0.01)` pulls softmax weights toward uniform. Always isolate gating logits with `weight_decay=0.0`.
> 4. **The `sigmoid(dLdy)` backprop bug (`E-P0-27`):** `SigmoidLayer.backward(dLdy)` must multiply `dLdy` by cached `self.y * (1 - self.y)`, never apply sigmoid to the upstream gradient `dLdy`.
> 5. **Double-sigmoid in `Bernoulli(logits=log_p)` (`E-P0-28`):** Passing a log-probability ($\le 0$) into `logits=` caps predicted probability at $\sigma(0) = 0.5$. Pass the **log-odds** $z_1 - z_0$ (or `Categorical(logits=z)`).
> 6. **Extraneous $\frac{1}{2}$ in Newton (`E-P0-14`):** The correct Newton step is $\boldsymbol{\theta} - \mathbf{H}^{-1}\mathbf{g}$, NOT $\boldsymbol{\theta} - \frac{1}{2}\mathbf{H}^{-1}\mathbf{g}$.
> 7. **Test-set hyperparameter leakage (`E-P0-30`):** Selecting `(hidden_channels, ridge_lambda, conv_std)` on CIFAR-10 `test_loader` invalidates reported generalization metrics.
> 8. **`nn.Module` `forward` vs. `__call__` (`E-P1-06`):** Always override `forward()`, never `__call__()`, or PyTorch hooks and module dispatching break.

### Q1 *(Linear Separability of XOR)*
Prove algebraically that no single-layer perceptron $y = \mathrm{sign}(w_1 x_1 + w_2 x_2 + b)$ can classify XOR on $\{0, 1\}^2$.

**Worked Answer:**
Require $b < 0$ for $(0,0)$, $w_1 + w_2 + b < 0$ for $(1,1)$, $w_1 + b > 0$ for $(1,0)$, and $w_2 + b > 0$ for $(0,1)$. Adding the two negative inequalities gives $w_1 + w_2 + 2b < 0$; adding the two positive inequalities gives $w_1 + w_2 + 2b > 0$ — a direct contradiction (since $(0,0)+(1,1) = (1,1) = (0,1)+(1,0)$).

### Q2 *(Forward-Mode Dual Arithmetic)*
Compute $g(\pi/2)$ and $g'(\pi/2)$ for $g(x) = x^2 \sin(x)$ using dual numbers ($\epsilon^2 = 0$).

**Worked Answer:**
$$(\tfrac{\pi}{2} + \epsilon)^2 = \tfrac{\pi^2}{4} + \pi\epsilon, \qquad \sin(\tfrac{\pi}{2} + \epsilon) = \sin\tfrac{\pi}{2} + \cos\tfrac{\pi}{2}\,\epsilon = 1 + 0\epsilon.$$
Multiplying gives $g(\tfrac{\pi}{2}+\epsilon) = \frac{\pi^2}{4} + \pi\epsilon$. Thus $g(\pi/2) = \mathbf{2.467401}$ and $g'(\pi/2) = \pi = \mathbf{3.141593}$.

### Q3 *(Parameter Count & AD Choice)*
How many trainable parameters does a `784 → 64 → 10` MNIST MLP (`dl_for_cv`) have, and why is reverse-mode AD vastly faster than forward-mode for training it?

**Worked Answer:**
Layer 1: $784\times 64 + 64 = \mathbf{50{,}240}$; Layer 2: $64\times 10 + 10 = \mathbf{650}$; Total: **$50{,}890$** parameters. Since the scalar loss maps $D = 50{,}890$ inputs to $M = 1$ output, forward-mode needs $50{,}890$ passes per step whereas reverse-mode computes the entire gradient in $\mathcal{O}(1)$ forward + backward pass.

### Q4 *(Softmax–Cross-Entropy Gradient)*
For logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ and true class $y = 0$ ($B = 1$), compute $\mathbf{p}$, CE loss (in nats), and $\nabla_{\mathbf{z}} J$.

**Worked Answer:**
$e^{\mathbf{z}} = [7.389056, 2.718282, 1.000000]^\top$, sum $= 11.107338$, so $\mathbf{p} = \mathbf{[0.665241, 0.244728, 0.090031]}^\top$. Loss $= -\ln(0.665241) = \mathbf{0.407606\text{ nats}}$. Gradient $\mathbf{p} - \mathbf{e}_0 = \mathbf{[-0.334759, 0.244728, 0.090031]}^\top$.

### Q5 *(Initialization Scales)*
For a `Linear(512 → 128)` layer, compute the weight standard deviations under LeCun, Xavier/Glorot, and He initialization, and state the ratio of He variance to LeCun variance.

**Worked Answer:**
LeCun: $\sqrt{1/512} = \mathbf{0.044194}$. Xavier/Glorot: $\sqrt{2/(512+128)} = \sqrt{2/640} = \mathbf{0.055902}$. He: $\sqrt{2/512} = \mathbf{0.062500}$. Variance ratio $\sigma_{\mathrm{He}}^2 / \sigma_{\mathrm{LeCun}}^2 = \mathbf{2.0}$.

### Q6 *(BatchNorm Bessel Correction)*
If a BatchNorm layer observes biased mini-batch variance $\tilde{\sigma}_j^2 = 1.5$, compute the Bessel-unbiased test-time variance estimate for (a) $B = 4$ and (b) $B = 32$.

**Worked Answer:**
$\bar{\sigma}_j^2 = \frac{B}{B-1}\tilde{\sigma}_j^2$: (a) $1.5 \times \frac{4}{3} = \mathbf{2.000000}$ ($+33.3\%$ correction); (b) $1.5 \times \frac{32}{31} = \mathbf{1.548387}$ ($+3.2\%$ correction).

### Q7 *(Inverted Dropout Scaling)*
To keep expected activation magnitude identical between train and eval without modifying eval-time weights, what scaling factor multiplies surviving neurons for $p_{\mathrm{drop}} = 0.2$ and $p_{\mathrm{drop}} = 0.5$?

**Worked Answer:**
Scale by $\frac{1}{1 - p_{\mathrm{drop}}}$: $p_{\mathrm{drop}} = 0.2 \implies \frac{1}{0.8} = \mathbf{1.2500}$; $p_{\mathrm{drop}} = 0.5 \implies \frac{1}{0.5} = \mathbf{2.0000}$.

### Q8 *(Newton vs. Erroneous $\frac{1}{2}$-Newton)*
Starting at $\mathbf{x}_0$ on a strictly convex quadratic $f(\mathbf{x})$, compare the remaining error $\|\mathbf{x}_5 - \mathbf{x}^*\| / \|\mathbf{x}_0 - \mathbf{x}^*\|$ after $k = 5$ iterations of exact Newton vs. `4F10.tex`'s erroneous $\boldsymbol{\theta} - \frac{1}{2}\mathbf{H}^{-1}\mathbf{g}$.

**Worked Answer:**
Exact Newton hits $\mathbf{x}^*$ on step $1$, so error at $k = 5$ is **$\mathbf{0.0}$**. The erroneous $\frac{1}{2}$-Newton obeys $\mathbf{e}_{k+1} = \frac{1}{2}\mathbf{e}_k$, leaving $0.5^5 = \mathbf{0.03125}$ ($3.125\%$) of the initial error.

### Q9 *(Polynomial Monomial Combinatorics)*
For input dimension $D = 10$ and degree $M = 3$, compute the number of exact-degree monomials $p_{\mathrm{exact}}(10, 3)$ and cumulative monomials $p_{\le 3}(10)$.

**Worked Answer:**
$p_{\mathrm{exact}}(10, 3) = \binom{10+3-1}{3} = \binom{12}{3} = \mathbf{220}$; $p_{\le 3}(10) = \binom{10+3}{3} = \binom{13}{3} = \mathbf{286}$.

### Q10 *(Dense ELM Normal-Equation Memory & FLOPs)*
In `comp0197/task2/task2a.py`, compute the `float32` memory of the normal matrix $\mathbf{A} = \mathbf{H}^\top\mathbf{H} \in \mathbb{R}^{P\times P}$ and approximate Cholesky/solve FLOPs ($P^3/3$) for (a) $P = 8{,}192$ and (b) $P = 16{,}384$.

**Worked Answer:**
- (a) $P = 8{,}192$: $8192^2 \times 4 = 268{,}435{,}456\text{ B}$ ($\mathbf{0.268\text{ GB} / 0.250\text{ GiB}}$); FLOPs $\approx \mathbf{1.833\times 10^{11}}$.
- (b) $P = 16{,}384$: $16384^2 \times 4 = 1{,}073{,}741{,}824\text{ B}$ ($\mathbf{1.074\text{ GB} / 1.000\text{ GiB}}$); FLOPs $\approx \mathbf{1.466\times 10^{12}}$ ($8\times$ more compute!).

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | `02_Neural_Networks.ipynb` (16 cells, spine) | `01, 03, 04` (Ch. 07/10/12/15); 20 PNGs (`image01`–`20.png`) |
| `Part-IIB-Notes/` | `4F10.tex` (lines 180–599 read) | `4F10.pdf`; 12 PNGs in `figures/4F10/` |
| `Maths-for-ML/` | `chapters/optimisation.tex` (lines 750–1045, §1.6), `tutorials/backprop.ipynb` (12 cells) | Earlier `optimisation.tex` sections (Ch. 05); other chapters/tutorials |
| `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/` | `lectures-notes-official/week-4-autodiff.pdf` (29 pp visually & OCR read) | Other 24 PDFs, datasets, and exercises (outside `M14` / covered in Ch. 11–13, 15) |
| `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/08_NeuralNets/` | 9 `.py` (`layers/{affine,relu,sigmoid,softmax,softplus,crossentropy_softmax}_layer.py`, `mlp.py`, `tests.py`, `utils.py`) + 2 `.ipynb` (`Practical10a`, `Practical10b`) | 8 `__pycache__`, 2 `.mat` (`mnist_test.mat`, `weights.mat`), 1 `.npz` (`test_net.npz`) |
| `ucl-machine-learning-msc/comp0197-applied-deep-learning/` | 5 `.py` (`task1/{task,task1a}.py`, `task2/{models,task,task2a}.py`) | 10 `.pdf` (`E-P1-15`), 2 `.pt` weights, 4 `__pycache__`, `README.md` |
| `ucl-machine-learning-msc/comp0168-machine-learning-seminar/` | `tutorial-notebooks/prototypical-network-tutorial.ipynb` (23 cells) | 8 `.pdf` (`E-P1-15`), 6 other `.ipynb`, 2 `.py`, `README.md` |
| `dl_for_computer_vision/` | `lecture_notes_0.ipynb` (93 cells; C4–5 redacted), `activations.py`, `perceptron.py`, `gradient_descent.py`, `multiperceptron.py`, `mlp.py` (587 lines; C1–260 & 480–587 read) | **`api_key.txt` (NEVER read/opened — `E-P0-01`)**; `lecture_notes_{1,2}.ipynb` & other `.py` (Ch. 15/17/18); 92 media files, 26 `.json` |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Resolution in Chapter 14 |
|---|---|---|
| `E-P0-01` | `dl_for_computer_vision/api_key.txt` + `lecture_notes_0.ipynb` C5 | Secret **never read/copied**; broken Azure Vision v2.1 API call permanently removed from `L17`. |
| `E-P0-14` | `Part-IIB-Notes/4F10.tex` L277 & L280 | Removed extraneous $\frac{1}{2}$ from Newton ($\boldsymbol{\theta}-\mathbf{H}^{-1}\mathbf{g}$) and damped Newton; quantified 1-step exactness vs. $0.5^k$ decay in WE 14.7 & Q8. *(L143/L433/L593 belong to Ch. 07/18/other.)* |
| `E-P0-22` | `dl_for_computer_vision/` `nb0` C42/46 & `nb2` C35 | Fixed transposed weight gradient $\mathbf{x}\boldsymbol{\delta}^\top$, scalar bias gradient $\sum_i\delta_i$, and softmax chain rule (§14.2.4, WE 14.4); fixed LayerNorm variance squared-outside-sum bug (gives $0.0$ in WE 14.6!). *(Other `nb1/nb2`/`facenet`/`vae`/`resnet` items belong to Ch. 15/17/18.)* |
| `E-P0-27` | `comp0137/cs-labs/08_NeuralNets/` | Fixed `sigmoid_layer.py` `sigmoid(dLdy)` bug → `dLdy * self.y * (1 - self.y)`; fixed `crossentropy_softmax_layer.py` to honor both `1/B` and upstream `dLdy`; fixed `affine_layer.py` He vs. LeCun mislabel (`L17` M2). |
| `E-P0-28` | `comp0168/prototypical-network-tutorial.ipynb` | Replaced log-prob-as-logit double-sigmoid ($\le 0.5$ cap, quantified in WE 14.9) with raw negative squared Euclidean logits + `F.cross_entropy`; enforced permuted disjoint support/query splits (`L18` M3). |
| `E-P0-30` | `comp0197/` `task1/*` & `task2/*` | Added `eps=1e-8` to `SafeRMSELoss`; isolated `theta` with `weight_decay=0.0`; replaced zeroed bias with unpenalized augmented Ridge LS (`D_lam[-1,-1]=0`, WE 14.8); added `AdaptiveAvgPool2d` to avoid 1 GB `16384^2` matrix; removed global RNG reset in `CleanMixUp` + added `device=x.device`; enforced val-only hyperparameter tuning (`L18` M1–M2). |
| `E-P1-04` | `comp0168/prototypical-network-tutorial.ipynb` C19 | Replaced removed `np.int(...)` with Python `int(...)` (`L18` M3). |
| `E-P1-06` | `dl_for_computer_vision/mlp.py` L27 | Replaced `def __call__(self, x)` override inside `nn.Module` subclass with `def forward(self, x)` (`L17` `CleanMLP`). |
| `E-P1-15` | `comp0197` (10 PDFs) & `comp0168` (8 PDFs) | Left tagged `[UNVERIFIED / SKIPPED]` in §A. |
| `E-P2-04` | `dl_for_computer_vision/LICENSE` | Cambridge 4F12 MIT 2024 license noted for attribution. |

### C. Additional Inline Source Typos Corrected
- **`comp0171/week-4-autodiff.pdf` pp. 9–10:** States $\epsilon$ with $\epsilon^2 = 0$ is "idempotent" — corrected to **nilpotent** (of index 2).
- **`MLMI/4F10/02_Neural_Networks.ipynb` C4:** LS MLE objective missing leading minus sign — corrected to negative log-likelihood (§14.1.5).
- **`comp0137/08_NeuralNets/layers/softplus_layer.py`:** Copy-pasted softmax comment and unguarded `np.log(1 + np.exp(x))` overflow — replaced with overflow-safe `np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))`.
- **`comp0197/task1/task.py:215` & `task1a.py:63`:** Duplicate assignment `w_list = w_list = [...]` and unused `LogisticRegressionModel` noted.
- **`dl_for_computer_vision/mlp.py` `evaluate_model()`:** Lacks `with torch.no_grad():` context — added in `L17` guidance.

### D. Verification Environment Note
- **Offline VM constraint:** Neither `numpy`, `torch`, `torchvision`, `sklearn`, nor `matplotlib` are installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples 14.1–14.9 and Q1–Q10 was verified using pure Python 3.12 stdlib (`/tmp/m14_verify/verify_m14_math.py`, finite-difference errors `< 6e-10`). All Python code blocks in Labs `L17` and `L18` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
