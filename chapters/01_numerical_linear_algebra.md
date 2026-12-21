# Chapter 01 — Numerical Linear Algebra, Matrix Calculus & Compute Systems Bridge

> **Module:** `M01` (Part I — Maths & Stats Foundations) | **Difficulty:** Foundation | **Estimated Reading Time:** 3.0 h | **Lab Time:** 0 h
>
> **Companion Lab:** *None — theory and worked Q&A only.* (An optional Python/NumPy scientific computing refresher from `MPHY0030` appears in Chapter 25.)
>
> **Primary Sources:**
> - `Part-IIA-Notes/3M1-Mathematical Methods/Linear Algebra.md` (496 lines — norms, conditioning, Vandermonde/Runge, Legendre/Chebyshev polynomials, pseudoinverse, Power/Jacobi/Gauss–Seidel/CG solvers, SVD least squares, PCA)
> - `MLMI/Mathematics_Review.ipynb` (5 cells — Leibniz integral rule, Rayleigh quotient)
> - `Part-IIB-Notes/4F14.tex` (560 lines — concise hardware systems context box: CPU performance equation, Amdahl's law, pipelining, cache/TLB/virtual memory, DMA, Flynn's taxonomy, SIMD/NUMA/SMT)
>
> **Editorial Transparency & Errata Notes:**
> - **Resolved Errata IDs:** `E-P0-12` (`3M1` Hermitian transpose index swap & PCA singular-value scaling), `E-P1-18` (excluded out-of-scope PDF-only stubs), `E-P2-09` (`4F14.tex` `tlb.png` vs `TLB.png` filename case mismatch). Additional inline typos discovered directly in the cloned sources (e.g., `3M1` Chebyshev root formula, dropped $\delta$ in perturbation bound, `I_{n\times n}` centering typo, `\mathcal{C}` typo, PSD wording, Rayleigh wording, and `MLMI/Mathematics_Review.ipynb` real transpose on a complex Hermitian matrix) are explicitly flagged and fixed where each concept appears.
> - **Unread / Excluded Assets `[UNVERIFIED / SKIPPED]`:** `Part-IIA-Notes/3M1-Mathematical Methods/assets/Linear Algebra/reduced-svd.png` (1 PNG — replaced by a clean text block diagram in §01.4); `Part-IIB-Notes/4F14.pdf` (1 PDF) and 27 PNGs in `Part-IIB-Notes/figures/4F14/` (including unreferenced `datapath.png` and `full_adder.png`); out-of-scope PDF-only stubs `Part-IIA-Notes/3C6-Vibration/` (2 `.md` stubs + PDFs) and `Part-IIA-Notes/3G2-Mathematical Physiology/` (4 `.md` stubs + PDFs).

---

### Learning Objectives

By the end of this chapter, you will be able to:

1. **Manipulate Hermitian, unitary, and positive (semi-)definite matrices** cleanly, distinguish theoretical column-vector conventions from batch-first `(N, D)` arrays, and compute linear and quadratic matrix derivatives.
2. **Derive the matrix operator norms** $\|\mathbf{A}\|_1$, $\|\mathbf{A}\|_\infty$, and $\|\mathbf{A}\|_2 = \sqrt{\lambda_{\max}(\mathbf{A}^H\mathbf{A})}$, evaluate the Frobenius norm $\|\mathbf{A}\|_F$, prove perturbation error bounds using $\kappa(\mathbf{A})$, and explain why Vandermonde interpolation suffers from ill-conditioning and the Runge effect.
3. **Construct Legendre and Chebyshev orthogonal polynomials**, prove weighted orthogonality, apply the Chebyshev minimax property, and prove the **second-order accuracy** of the Rayleigh quotient.
4. **Analyze and execute iterative linear solvers** — Power Iteration, Jacobi, Gauss–Seidel (with the spectral-radius convergence proof), and Conjugate Gradient (with $\mathbf{A}$-conjugacy, exact termination, Chebyshev $\sqrt{\kappa_2}$ error bound, and preconditioning).
5. **Compute full/reduced SVDs**, derive full-rank and rank-deficient minimum-norm least-squares solutions, connect **PCA directly to the SVD of centered data** ($\lambda_i(\mathbf{S}) = \sigma_i^2/(N-1)$), and apply **Leibniz's integral rule**.
6. **Reason about ML compute bottlenecks** using the CPU performance equation, Amdahl's law, memory hierarchy/caches/TLB, DMA, SIMD/SIMT parallelism, and cache-coherency tradeoffs.

### Prerequisites

- Basic undergraduate linear algebra: vectors, matrix addition/multiplication, determinants, inverses, solving $2\times 2$ and $3\times 3$ linear systems, and finding eigenvalues/eigenvectors.
- Single-variable calculus (derivatives, definite integrals, substitution, Fundamental Theorem of Calculus) and basic complex numbers ($z = a + bi$, conjugate $\bar{z} = a - bi$, modulus $|z| = \sqrt{\bar{z}z}$).
- Everything beyond this — Hermitian inner products, positive definiteness, matrix derivatives, operator/Frobenius norms, spectral conditioning, and differentiation under the integral sign — is built from scratch right here.

---

## `01.0` Baseline Check: Vectors, Matrices, Eigenvalues & Matrix Derivatives *(Bridge)*

> **Intuition First:** Almost every machine learning algorithm boils down to transforming lists of numbers (vectors) with linear maps (matrices), measuring how big errors are (norms), and nudging parameters downhill (derivatives). Before we measure matrix stretching or solve giant systems, let's lock down the exact algebraic rules — especially when complex numbers enter the picture, which will reappear in Fourier transforms (Ch. 04) and signal processing.

### Symbol Breakdown

| Symbol | Meaning (Plain English) | Typical Shape / Domain |
|---|---|---|
| $a, x, k, t$ | Scalars (italic lowercase) | $\mathbb{R}$ or $\mathbb{C}$ |
| $N, D, K, M, T$ | Fixed dataset/feature/class/sequence sizes | $\mathbb{N}$ |
| $m, n$ | Generic matrix row and column counts | $\mathbb{N}$ |
| $\mathbf{x}, \mathbf{y}, \mathbf{b}$ | **Column** vectors (bold lowercase) | $\mathbb{R}^n$ or $\mathbb{C}^n$ |
| $\mathbf{A}, \mathbf{B}, \mathbf{M}, \mathbf{Q}$ | Matrices (bold uppercase) | $\mathbb{R}^{m\times n}$ or $\mathbb{C}^{m\times n}$ |
| $\mathbf{A}^\top$ | Transpose: swap rows and columns | $\mathbb{C}^{n\times m}$ |
| $\mathbf{A}^H$ | Hermitian (conjugate) transpose: swap rows/columns *and* complex-conjugate | $\mathbb{C}^{n\times m}$ |
| $\mathbf{A}^+$ | Moore–Penrose pseudoinverse | $\mathbb{C}^{n\times m}$ |
| $\mathbf{I}_n$ (or $\mathbf{I}$) | $n\times n$ identity matrix | $\mathbb{R}^{n\times n}$ |
| $\bar{z}$ | Complex conjugate of scalar $z = a + bi$, i.e., $a - bi$ | $\mathbb{C}$ |
| $\mathbf{M} \succ \mathbf{0}$ / $\mathbf{M} \succeq \mathbf{0}$ | Positive definite / positive semi-definite Hermitian matrix | $\mathbb{C}^{n\times n}$ |

### 1. Vector Spaces, Subspaces & Matrix Multiplication

A **vector space** $V$ over a field $\mathbb{F}$ (for us, $\mathbb{R}$ or $\mathbb{C}$) is a collection of vectors closed under addition and scalar multiplication: for all $\mathbf{u}, \mathbf{v} \in V$ and scalars $\alpha, \beta \in \mathbb{F}$, the linear combination $\alpha\mathbf{u} + \beta\mathbf{v}$ stays in $V$. Choosing $\alpha = 0$ shows every vector space must contain the zero vector $\mathbf{0}$. A **subspace** $W \subseteq V$ is a non-empty subset that obeys these exact same closure rules (geometrically, a line, plane, or hyperplane passing through the origin).

A matrix $\mathbf{A} \in \mathbb{C}^{m\times n}$ represents a linear operator mapping $\mathbb{C}^n \to \mathbb{C}^m$. In index notation, if $\mathbf{A} \in \mathbb{C}^{m\times p}$ and $\mathbf{B} \in \mathbb{C}^{p\times n}$, their product $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{C}^{m\times n}$ has entries

$$
C_{ij} = \sum_{k=1}^{p} A_{ik} B_{kj}.
$$

### 2. Transpose, Hermitian Transpose & Inner Product

The **transpose** swaps row and column indices:

$$
(\mathbf{A}^\top)_{ij} = A_{ji}.
$$

The **Hermitian transpose** (also called the conjugate transpose) swaps row and column indices **and** takes the complex conjugate of every entry:

$$
(\mathbf{A}^H)_{ij} = \overline{A_{ji}} \qquad \Longleftrightarrow \qquad \mathbf{A}^H = \overline{\mathbf{A}^\top} = \bar{\mathbf{A}}^\top.
$$

> **Source Fix (`E-P0-12` — `Part-IIA-Notes/3M1-Mathematical Methods/Linear Algebra.md`, L20):** The upstream note wrote $(\mathbf{A}^H)_{ij} = \bar{A}_{ij}$, accidentally omitting the index swap $i \leftrightarrow j$ even though L22 correctly wrote $\mathbf{A}^H = \overline{\mathbf{A}^\top}$. The true entrywise definition is $(\mathbf{A}^H)_{ij} = \overline{A_{ji}}$.

Matrix products reverse order under both transposes:

$$
(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top \mathbf{A}^\top, \qquad (\mathbf{A}\mathbf{B})^H = \mathbf{B}^H \mathbf{A}^H.
$$

*Quick proof:* $\bigl((\mathbf{A}\mathbf{B})^H\bigr)_{ij} = \overline{(\mathbf{A}\mathbf{B})_{ji}} = \overline{\sum_k A_{jk} B_{ki}} = \sum_k \overline{B_{ki}}\,\overline{A_{jk}} = \sum_k (\mathbf{B}^H)_{ik} (\mathbf{A}^H)_{kj} = (\mathbf{B}^H \mathbf{A}^H)_{ij}$.

The **Hermitian inner product** (dot product) between two column vectors $\mathbf{x}, \mathbf{y} \in \mathbb{C}^n$ is

$$
\langle \mathbf{x}, \mathbf{y} \rangle = \mathbf{x}^H \mathbf{y} = \sum_{i=1}^{n} \overline{x_i}\, y_i.
$$

Conjugating the first vector ensures $\mathbf{x}^H \mathbf{x} = \sum_{i=1}^{n} |x_i|^2 \ge 0$ is always a **non-negative real number** (zero iff $\mathbf{x} = \mathbf{0}$). Notice also the conjugate symmetry $\mathbf{y}^H \mathbf{x} = \overline{\mathbf{x}^H \mathbf{y}}$. When $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$, this reduces to $\mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{n} x_i y_i$.

### 3. Hermitian, Unitary & Spectral Properties

- A square matrix $\mathbf{M} \in \mathbb{C}^{n\times n}$ is **Hermitian** if $\mathbf{M}^H = \mathbf{M}$. For real matrices, this reduces to **symmetric** ($\mathbf{M}^\top = \mathbf{M}$).
- A square matrix $\mathbf{Q} \in \mathbb{C}^{n\times n}$ is **unitary** if $\mathbf{Q}^H = \mathbf{Q}^{-1}$, i.e., $\mathbf{Q}^H \mathbf{Q} = \mathbf{Q}\mathbf{Q}^H = \mathbf{I}_n$. For real matrices, this reduces to **orthogonal** ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{Q}\mathbf{Q}^\top = \mathbf{I}_n$). Geometrically, unitary/orthogonal matrices act like pure rotations and reflections: they preserve lengths and angles.
- A pair $(\lambda, \mathbf{x})$ with $\mathbf{x} \neq \mathbf{0}$ is an **eigenpair** of $\mathbf{A} \in \mathbb{C}^{n\times n}$ if $\mathbf{A}\mathbf{x} = \lambda \mathbf{x}$.

**Theorem (Two Key Properties of Hermitian Matrices).** Let $\mathbf{M} \in \mathbb{C}^{n\times n}$ be Hermitian ($\mathbf{M}^H = \mathbf{M}$). Then:
1. Every eigenvalue $\lambda$ of $\mathbf{M}$ is **real**.
2. Eigenvectors corresponding to **distinct** eigenvalues are **orthogonal** ($\mathbf{x}_1^H \mathbf{x}_2 = 0$).

*Proof:*
1. Suppose $\mathbf{M}\mathbf{x} = \lambda \mathbf{x}$ with $\mathbf{x} \neq \mathbf{0}$. Left-multiply by $\mathbf{x}^H$:
   $$\mathbf{x}^H \mathbf{M} \mathbf{x} = \lambda (\mathbf{x}^H \mathbf{x}).$$
   Take the Hermitian transpose (conjugate) of this scalar equation. Since $(\mathbf{x}^H\mathbf{M}\mathbf{x})^H = \mathbf{x}^H\mathbf{M}^H\mathbf{x} = \mathbf{x}^H\mathbf{M}\mathbf{x}$, the left-hand side is unchanged, so
   $$\mathbf{x}^H \mathbf{M} \mathbf{x} = \bar{\lambda} (\mathbf{x}^H \mathbf{x}).$$
   Subtracting gives $(\lambda - \bar{\lambda})(\mathbf{x}^H \mathbf{x}) = 0$. Since $\mathbf{x}^H\mathbf{x} > 0$, we conclude $\lambda = \bar{\lambda} \in \mathbb{R}$.
2. Suppose $\mathbf{M}\mathbf{x}_1 = \lambda_1 \mathbf{x}_1$ and $\mathbf{M}\mathbf{x}_2 = \lambda_2 \mathbf{x}_2$ with $\lambda_1 \neq \lambda_2$. Then
   $$\lambda_2 (\mathbf{x}_1^H \mathbf{x}_2) = \mathbf{x}_1^H (\mathbf{M}\mathbf{x}_2) = (\mathbf{M}^H \mathbf{x}_1)^H \mathbf{x}_2 = (\mathbf{M}\mathbf{x}_1)^H \mathbf{x}_2 = \overline{\lambda_1}\, (\mathbf{x}_1^H \mathbf{x}_2) = \lambda_1 (\mathbf{x}_1^H \mathbf{x}_2),$$
   using $\lambda_1 \in \mathbb{R}$. Thus $(\lambda_2 - \lambda_1)(\mathbf{x}_1^H \mathbf{x}_2) = 0$. Since $\lambda_1 \neq \lambda_2$, we must have $\mathbf{x}_1^H \mathbf{x}_2 = 0$. $\square$

Even when eigenvalues repeat, the **Spectral Theorem** guarantees that every Hermitian matrix $\mathbf{M} \in \mathbb{C}^{n\times n}$ has a full orthonormal basis of eigenvectors forming the columns of a unitary matrix $\mathbf{Q}$, such that

$$
\mathbf{M} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^H \qquad \Longleftrightarrow \qquad \mathbf{Q}^H \mathbf{M} \mathbf{Q} = \boldsymbol{\Lambda},
$$

where $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$ contains the real eigenvalues of $\mathbf{M}$.

### 4. Positive Definite & Positive Semi-Definite Matrices

Let $\mathbf{M} \in \mathbb{C}^{n\times n}$ be Hermitian:
- $\mathbf{M}$ is **positive definite (PD)**, written $\mathbf{M} \succ \mathbf{0}$, if $\mathbf{x}^H \mathbf{M} \mathbf{x} > 0$ for all $\mathbf{x} \in \mathbb{C}^n \setminus \{\mathbf{0}\}$. Equivalently, all eigenvalues satisfy $\lambda_i > 0$.
- $\mathbf{M}$ is **positive semi-definite (PSD)**, written $\mathbf{M} \succeq \mathbf{0}$, if $\mathbf{x}^H \mathbf{M} \mathbf{x} \ge 0$ for all $\mathbf{x} \in \mathbb{C}^n$. Equivalently, all eigenvalues satisfy $\lambda_i \ge 0$ *(non-negative — fixing the minor wording "positive" in `3M1` L63)*.

**Essential ML Lemma ($\mathbf{A}^H \mathbf{A}$ is always Hermitian PSD).** For *any* matrix $\mathbf{A} \in \mathbb{C}^{m\times n}$ (even tall, wide, or rank-deficient):
1. $(\mathbf{A}^H \mathbf{A})^H = \mathbf{A}^H (\mathbf{A}^H)^H = \mathbf{A}^H \mathbf{A}$, so it is Hermitian.
2. For every $\mathbf{x} \in \mathbb{C}^n$, $\mathbf{x}^H (\mathbf{A}^H \mathbf{A}) \mathbf{x} = (\mathbf{A}\mathbf{x})^H (\mathbf{A}\mathbf{x}) = \|\mathbf{A}\mathbf{x}\|_2^2 \ge 0$.

Therefore, all eigenvalues of $\mathbf{A}^H \mathbf{A}$ (and, symmetrically, of $\mathbf{A}\mathbf{A}^H$) are real and non-negative. Moreover, $\mathbf{A}^H\mathbf{A} \succ \mathbf{0}$ iff $\mathbf{A}\mathbf{x} = \mathbf{0} \implies \mathbf{x} = \mathbf{0}$ (i.e., $\mathbf{A}$ has full column rank $n$).

### 5. Rank & Sparsity

The **rank** of $\mathbf{A} \in \mathbb{C}^{m\times n}$ is the dimension of its column space, which always equals the dimension of its row space:

$$
\operatorname{rank}(\mathbf{A}) \le \min(m, n).
$$

We say $\mathbf{A}$ is **full rank** if $\operatorname{rank}(\mathbf{A}) = \min(m, n)$, and **rank-deficient** if $\operatorname{rank}(\mathbf{A}) < \min(m, n)$. A **sparse matrix** is one in which most entries are zero; storing only the non-zeros (count $\operatorname{nnz}(\mathbf{A}) \ll mn$) cuts memory and matrix–vector product cost from $O(mn)$ to $O(\operatorname{nnz}(\mathbf{A}))$.

### 6. Prerequisite Bridge: Matrix Derivatives (Denominator Layout)

In optimization and least squares, we differentiate a scalar objective $f(\mathbf{x}) \in \mathbb{R}$ with respect to a column vector $\mathbf{x} \in \mathbb{R}^n$. The **gradient** collects all partial derivatives into a column vector of the same shape as $\mathbf{x}$:

$$
\nabla_{\mathbf{x}} f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n.
$$

Two identities do almost all the heavy lifting in this chapter:

1. **Linear form:** $f(\mathbf{x}) = \mathbf{a}^\top \mathbf{x} = \sum_{j=1}^n a_j x_j$. Differentiating with respect to $x_k$ picks out $a_k$, so
   $$\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}.$$
2. **Quadratic form:** $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{M} \mathbf{x} = \sum_{i=1}^n \sum_{j=1}^n M_{ij} x_i x_j$. Using the product rule on $x_k$:
   $$\frac{\partial}{\partial x_k}\!\left(\sum_{i,j} M_{ij} x_i x_j\right) = \sum_{j=1}^n M_{kj} x_j + \sum_{i=1}^n M_{ik} x_i = \bigl((\mathbf{M} + \mathbf{M}^\top)\mathbf{x}\bigr)_k.$$
   Therefore,
   $$\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{M} \mathbf{x}) = (\mathbf{M} + \mathbf{M}^\top)\mathbf{x} \xrightarrow{\text{if }\mathbf{M}=\mathbf{M}^\top} 2\mathbf{M}\mathbf{x}.$$

*Complex quadratic note:* For a complex vector $\mathbf{x} \in \mathbb{C}^n$ and Hermitian $\mathbf{M} \succ \mathbf{0}$, expanding the real-valued objective $f(\mathbf{x}) = \mathbf{x}^H \mathbf{M} \mathbf{x} - \mathbf{x}^H \mathbf{b} - \mathbf{b}^H \mathbf{x} + c$ around a candidate $\hat{\mathbf{x}}$ by writing $\mathbf{x} = \hat{\mathbf{x}} + \mathbf{h}$ gives a **completing-the-square** identity without needing complex Wirtinger calculus:

$$
f(\hat{\mathbf{x}} + \mathbf{h}) = f(\hat{\mathbf{x}}) + 2\operatorname{Re}\!\bigl(\mathbf{h}^H (\mathbf{M}\hat{\mathbf{x}} - \mathbf{b})\bigr) + \mathbf{h}^H \mathbf{M} \mathbf{h}.
$$

Since $\mathbf{h}^H \mathbf{M} \mathbf{h} > 0$ for all $\mathbf{h} \neq \mathbf{0}$, $\hat{\mathbf{x}}$ is the unique global minimizer if and only if $\mathbf{M}\hat{\mathbf{x}} = \mathbf{b}$. We will use this slick identity in §01.3 and §01.4!

---

### Worked Example `01.0` — Hermitian Eigenpairs, Positive Definiteness & Quadratic Gradient

Consider the complex matrix

$$
\mathbf{M} = \begin{bmatrix} 5 & 1 - i \\ 1 + i & 4 \end{bmatrix}.
$$

1. **Check Hermitian:** Swap rows/columns and conjugate each entry:
   $$\mathbf{M}^H = \begin{bmatrix} \overline{5} & \overline{1 + i} \\ \overline{1 - i} & \overline{4} \end{bmatrix} = \begin{bmatrix} 5 & 1 - i \\ 1 + i & 4 \end{bmatrix} = \mathbf{M}. \quad \checkmark$$
2. **Eigenvalues:** $\det(\mathbf{M} - \lambda \mathbf{I}_2) = (5 - \lambda)(4 - \lambda) - (1-i)(1+i) = \lambda^2 - 9\lambda + 20 - 2 = \lambda^2 - 9\lambda + 18 = (\lambda - 6)(\lambda - 3) = 0$.
   Hence $\lambda_1 = 6$, $\lambda_2 = 3$. Both are real and strictly positive, so $\mathbf{M} \succ \mathbf{0}$.
3. **Orthogonal eigenvectors:**
   - For $\lambda_1 = 6$: $(\mathbf{M} - 6\mathbf{I}_2) = \begin{bmatrix} -1 & 1-i \\ 1+i & -2 \end{bmatrix}$. Row 1 gives $x_1 = (1-i)x_2$, so $\mathbf{v}_1 = \frac{1}{\sqrt{3}}\begin{bmatrix} 1-i \\ 1 \end{bmatrix}$ (since $|1-i|^2 + 1^2 = 3$).
   - For $\lambda_2 = 3$: $(\mathbf{M} - 3\mathbf{I}_2) = \begin{bmatrix} 2 & 1-i \\ 1+i & 1 \end{bmatrix}$. Row 2 gives $(1+i)x_1 + x_2 = 0$, so $\mathbf{v}_2 = \frac{1}{\sqrt{3}}\begin{bmatrix} 1 \\ -(1+i) \end{bmatrix}$.
   - Check orthogonality using the Hermitian inner product:
     $$\mathbf{v}_1^H \mathbf{v}_2 = \frac{1}{3}\Bigl(\overline{(1-i)}\cdot 1 + \overline{1}\cdot (-(1+i))\Bigr) = \frac{1}{3}\bigl((1+i) - (1+i)\bigr) = 0. \quad \checkmark$$
4. **Real quadratic gradient check:** For the real symmetric part $\mathbf{M}_{\mathrm{re}} = \begin{bmatrix} 5 & 1 \\ 1 & 4 \end{bmatrix}$ and $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{M}_{\mathrm{re}} \mathbf{x} = 5x_1^2 + 2x_1 x_2 + 4x_2^2$, partial differentiation gives $\nabla f(\mathbf{x}) = \begin{bmatrix} 10x_1 + 2x_2 \\ 2x_1 + 8x_2 \end{bmatrix} = 2\begin{bmatrix} 5 & 1 \\ 1 & 4 \end{bmatrix}\mathbf{x} = 2\mathbf{M}_{\mathrm{re}}\mathbf{x}$. $\checkmark$

> **Watch Out! — Column Vectors in Theory vs Batch-First Rows in Code**
>
> Throughout this textbook, vectors $\mathbf{x}$ are **column vectors** ($\mathbb{R}^D$). In NumPy and PyTorch labs, datasets are stored **batch-first** with shape `(N, D)`, meaning sample $n$ sits as a *row* $\mathbf{x}_n^\top$ inside the design matrix $\mathbf{X} \in \mathbb{R}^{N\times D}$. Always check shapes explicitly before multiplying! Also never omit the conjugation or index swap in $\mathbf{A}^H$ (`E-P0-12`): $\mathbf{v}_1^\top \mathbf{v}_2$ above gives $\frac{1}{3}((1-i)-(1+i)) = -\frac{2i}{3} \neq 0$, falsely suggesting the eigenvectors aren't orthogonal.

---

## `01.1` Norms, Operator Norm Derivation & Conditioning

> **Intuition First:** A **norm** is simply a mathematically rigorous ruler that tells you "how big" a vector or matrix is. For a matrix $\mathbf{A}$, the **operator norm** asks: *"What is the worst-case stretching factor $\mathbf{A}$ can apply to any input vector?"* And the **condition number** $\kappa(\mathbf{A})$ compares the *biggest* stretch to the *smallest* stretch — if a matrix squashes one direction nearly flat while stretching another wildly, tiny measurement noise gets catastrophically amplified when you try to invert $\mathbf{A}$.

### 1. Vector Norms & Unit Balls

A function $\|\cdot\| : V \to \mathbb{R}$ is a **vector norm** if for all $\mathbf{x}, \mathbf{y} \in V$ and scalars $k \in \mathbb{F}$:

1. **Positivity:** $\|\mathbf{x}\| > 0$ when $\mathbf{x} \neq \mathbf{0}$, and $\|\mathbf{x}\| = 0 \iff \mathbf{x} = \mathbf{0}$.
2. **Absolute homogeneity:** $\|k\mathbf{x}\| = |k|\,\|\mathbf{x}\|$.
3. **Triangle inequality:** $\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$.

The standard **$\ell_p$ norms** ($p \ge 1$) on $\mathbb{C}^n$ are

$$
\|\mathbf{x}\|_p = \left(\sum_{i=1}^{n} |x_i|^p\right)^{1/p}, \qquad \|\mathbf{x}\|_\infty = \lim_{p\to\infty} \|\mathbf{x}\|_p = \max_{1\le i\le n} |x_i|.
$$

In particular, $\|\mathbf{x}\|_1 = \sum_i |x_i|$ (Manhattan distance), $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^H \mathbf{x}}$ (Euclidean length), and $\|\mathbf{x}\|_\infty = \max_i |x_i|$ (largest coordinate magnitude). Note the convention from `02_NOTATION_AND_ANNOTATIONS.md`: reserve $|\cdot|$ for scalar absolute value, complex modulus, determinant, or set cardinality — always write $\|\mathbf{x}\|_2$ for vector length.

Given any norm, the **open unit ball** is $\{\mathbf{x} \in V : \|\mathbf{x}\| < 1\}$, the **closed unit ball** is $\{\mathbf{x} \in V : \|\mathbf{x}\| \le 1\}$, and the **unit sphere** is $\{\mathbf{x} \in V : \|\mathbf{x}\| = 1\}$. In $\mathbb{R}^2$, these shapes are a diamond ($\ell_1$), a circle ($\ell_2$), and a square ($\ell_\infty$).

The **$\mathbf{A}$-energy norm** induced by a Hermitian matrix $\mathbf{A}$ is defined by

$$
\|\mathbf{x}\|_{\mathbf{A}} = \sqrt{\mathbf{x}^H \mathbf{A} \mathbf{x}}, \qquad \|\mathbf{x}\|_{\mathbf{A}}^2 = \mathbf{x}^H \mathbf{A} \mathbf{x}.
$$

For $\|\cdot\|_{\mathbf{A}}$ to satisfy positivity (and be real-valued), $\mathbf{A}$ **must be Hermitian positive definite** ($\mathbf{A} \succ \mathbf{0}$). (It satisfies the triangle inequality via Cauchy–Schwarz applied to the inner product $\langle \mathbf{x}, \mathbf{y}\rangle_{\mathbf{A}} = \mathbf{x}^H \mathbf{A} \mathbf{y}$.) We will use $\|\cdot\|_{\mathbf{A}}$ to measure convergence of Conjugate Gradient in §01.3.

### 2. Induced Operator Norms (with Full Derivations)

Given a vector norm $\|\cdot\|_p$, the **induced operator norm** of $\mathbf{A} \in \mathbb{C}^{m\times n}$ measures the maximum relative amplification of any nonzero vector:

$$
\|\mathbf{A}\|_p = \max_{\mathbf{x} \in \mathbb{C}^n \setminus \{\mathbf{0}\}} \frac{\|\mathbf{A}\mathbf{x}\|_p}{\|\mathbf{x}\|_p} = \max_{\|\mathbf{x}\|_p = 1} \|\mathbf{A}\mathbf{x}\|_p.
$$

(The second equality follows from homogeneity: replacing $\mathbf{x}$ with $\mathbf{x}/\|\mathbf{x}\|_p$ leaves the ratio unchanged.) Operator norms are automatically **submultiplicative**: $\|\mathbf{A}\mathbf{x}\|_p \le \|\mathbf{A}\|_p \|\mathbf{x}\|_p$ and $\|\mathbf{A}\mathbf{B}\|_p \le \|\mathbf{A}\|_p \|\mathbf{B}\|_p$.

#### Derivation of $\|\mathbf{A}\|_1$ (Maximum Column Sum)

For any $\mathbf{x} \in \mathbb{C}^n$, apply the triangle inequality to the columns of $\mathbf{A}$:

$$
\|\mathbf{A}\mathbf{x}\|_1 = \sum_{i=1}^{m} \left|\sum_{j=1}^{n} a_{ij} x_j\right| \le \sum_{i=1}^{m} \sum_{j=1}^{n} |a_{ij}|\,|x_j| = \sum_{j=1}^{n} \left(\sum_{i=1}^{m} |a_{ij}|\right) |x_j| \le \left(\max_{1\le j\le n} \sum_{i=1}^{m} |a_{ij}|\right) \|\mathbf{x}\|_1.
$$

Thus $\|\mathbf{A}\|_1 \le \max_j \sum_i |a_{ij}|$. To show this bound is **attained**, let $j^\star$ be the column index achieving the maximum, and pick the standard basis vector $\mathbf{x} = \mathbf{e}_{j^\star}$ (which has $\|\mathbf{e}_{j^\star}\|_1 = 1$). Then $\mathbf{A}\mathbf{e}_{j^\star}$ is column $j^\star$, so $\|\mathbf{A}\mathbf{e}_{j^\star}\|_1 = \sum_{i=1}^m |a_{ij^\star}|$. Hence

$$
\|\mathbf{A}\|_1 = \max_{1\le j\le n} \sum_{i=1}^{m} |a_{ij}| \qquad \text{(maximum absolute column sum).}
$$

#### Derivation of $\|\mathbf{A}\|_\infty$ (Maximum Row Sum)

For any $\mathbf{x} \in \mathbb{C}^n$:

$$
\|\mathbf{A}\mathbf{x}\|_\infty = \max_{1\le i\le m} \left|\sum_{j=1}^{n} a_{ij} x_j\right| \le \max_{1\le i\le m} \sum_{j=1}^{n} |a_{ij}|\,|x_j| \le \left(\max_{1\le i\le m} \sum_{j=1}^{n} |a_{ij}|\right) \|\mathbf{x}\|_\infty.
$$

Let $i^\star$ be the row index achieving the maximum. Define $\mathbf{x}$ with $\|\mathbf{x}\|_\infty = 1$ by setting $x_j = \overline{a_{i^\star j}}/|a_{i^\star j}|$ if $a_{i^\star j} \neq 0$ and $x_j = 1$ otherwise (for real matrices, simply $x_j = \operatorname{sign}(a_{i^\star j})$). Then row $i^\star$ yields $\sum_j a_{i^\star j} x_j = \sum_j |a_{i^\star j}|$, attaining the bound. Hence

$$
\|\mathbf{A}\|_\infty = \max_{1\le i\le m} \sum_{j=1}^{n} |a_{ij}| \qquad \text{(maximum absolute row sum).}
$$

#### Derivation of $\|\mathbf{A}\|_2$ (Spectral Norm)

Square the operator 2-norm definition:

$$
\|\mathbf{A}\|_2^2 = \max_{\mathbf{x} \in \mathbb{C}^n \setminus \{\mathbf{0}\}} \frac{\|\mathbf{A}\mathbf{x}\|_2^2}{\|\mathbf{x}\|_2^2} = \max_{\mathbf{x} \in \mathbb{C}^n \setminus \{\mathbf{0}\}} \frac{(\mathbf{A}\mathbf{x})^H (\mathbf{A}\mathbf{x})}{\mathbf{x}^H \mathbf{x}} = \max_{\mathbf{x} \in \mathbb{C}^n \setminus \{\mathbf{0}\}} \frac{\mathbf{x}^H (\mathbf{A}^H \mathbf{A}) \mathbf{x}}{\mathbf{x}^H \mathbf{x}}.
$$

By the lemma in §01.0, $\mathbf{M} = \mathbf{A}^H \mathbf{A} \in \mathbb{C}^{n\times n}$ is Hermitian PSD, so it admits an orthonormal eigenbasis $\{\mathbf{v}_1, \dots, \mathbf{v}_n\}$ with real eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n \ge 0$, where $\lambda_1 = \lambda_{\max}(\mathbf{A}^H\mathbf{A})$. Expand any nonzero $\mathbf{x}$ in this basis as $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ ($c_i = \mathbf{v}_i^H \mathbf{x}$). By orthonormality:

$$
\mathbf{x}^H \mathbf{x} = \sum_{i=1}^n |c_i|^2, \qquad \mathbf{x}^H (\mathbf{A}^H \mathbf{A}) \mathbf{x} = \left(\sum_{i=1}^n \overline{c_i}\mathbf{v}_i^H\right)\left(\sum_{j=1}^n c_j \lambda_j \mathbf{v}_j\right) = \sum_{i=1}^n \lambda_i |c_i|^2.
$$

Therefore,

$$
\frac{\mathbf{x}^H (\mathbf{A}^H \mathbf{A}) \mathbf{x}}{\mathbf{x}^H \mathbf{x}} = \frac{\sum_{i=1}^n \lambda_i |c_i|^2}{\sum_{i=1}^n |c_i|^2} \le \frac{\lambda_{\max}(\mathbf{A}^H \mathbf{A}) \sum_{i=1}^n |c_i|^2}{\sum_{i=1}^n |c_i|^2} = \lambda_{\max}(\mathbf{A}^H \mathbf{A}).
$$

Choosing $\mathbf{x} = \mathbf{v}_1$ gives $\frac{\mathbf{v}_1^H (\mathbf{A}^H\mathbf{A})\mathbf{v}_1}{\mathbf{v}_1^H \mathbf{v}_1} = \lambda_1 = \lambda_{\max}(\mathbf{A}^H\mathbf{A})$, attaining equality. Taking square roots yields

$$
\|\mathbf{A}\|_2 = \sqrt{\lambda_{\max}(\mathbf{A}^H \mathbf{A})} = \sigma_1(\mathbf{A}),
$$

where $\sigma_1(\mathbf{A})$ is the largest **singular value** of $\mathbf{A}$ (introduced fully in §01.4).

- **Hermitian special case:** If $\mathbf{A}^H = \mathbf{A}$ with eigenvalues $\lambda_i \in \mathbb{R}$, then $\mathbf{A}^H \mathbf{A} = \mathbf{A}^2$ has eigenvalues $\lambda_i^2$, so
  $$\|\mathbf{A}\|_2 = \sqrt{\max_i \lambda_i^2} = \max_i |\lambda_i| = |\lambda|_{\max}(\mathbf{A}).$$

### 3. Frobenius Norm & Unitary Invariance

The **Frobenius norm** treats an $m \times n$ matrix like one flattened vector of length $mn$:

$$
\|\mathbf{A}\|_F = \sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n} |a_{ij}|^2} = \sqrt{\operatorname{tr}(\mathbf{A}^H \mathbf{A})} = \sqrt{\sum_{i=1}^{\min(m,n)} \sigma_i^2}.
$$

*(Quick check of the trace identity:* $(\mathbf{A}^H\mathbf{A})_{jj} = \sum_{i=1}^m \overline{a_{ij}} a_{ij} = \sum_{i=1}^m |a_{ij}|^2$, so summing over $j$ gives $\sum_{i,j} |a_{ij}|^2$. And since trace is similarity-invariant, $\operatorname{tr}(\mathbf{A}^H\mathbf{A}) = \sum_i \lambda_i(\mathbf{A}^H\mathbf{A}) = \sum_i \sigma_i^2$.)

**Unitary Invariance Proofs.** Let $\mathbf{Q}$ be unitary ($\mathbf{Q}^H \mathbf{Q} = \mathbf{I}$):
- **Vector 2-norm:** $\|\mathbf{Q}\mathbf{x}\|_2^2 = \mathbf{x}^H \mathbf{Q}^H \mathbf{Q} \mathbf{x} = \mathbf{x}^H \mathbf{x} = \|\mathbf{x}\|_2^2 \implies \|\mathbf{Q}\mathbf{x}\|_2 = \|\mathbf{x}\|_2$.
- **Matrix 2-norm:** Left-multiplication gives $\|\mathbf{Q}\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \frac{\|\mathbf{Q}(\mathbf{A}\mathbf{x})\|_2}{\|\mathbf{x}\|_2} = \max_{\mathbf{x}\neq\mathbf{0}} \frac{\|\mathbf{A}\mathbf{x}\|_2}{\|\mathbf{x}\|_2} = \|\mathbf{A}\|_2$. Right-multiplication (substituting $\mathbf{y} = \mathbf{Q}\mathbf{x}$, which preserves $\|\mathbf{y}\|_2 = \|\mathbf{x}\|_2$) gives $\|\mathbf{A}\mathbf{Q}\|_2 = \|\mathbf{A}\|_2$.
- **Frobenius norm:** $\|\mathbf{Q}\mathbf{A}\|_F^2 = \operatorname{tr}(\mathbf{A}^H \mathbf{Q}^H \mathbf{Q} \mathbf{A}) = \operatorname{tr}(\mathbf{A}^H \mathbf{A}) = \|\mathbf{A}\|_F^2$, and by cyclic property of trace, $\|\mathbf{A}\mathbf{Q}\|_F^2 = \operatorname{tr}(\mathbf{Q}^H \mathbf{A}^H \mathbf{A} \mathbf{Q}) = \operatorname{tr}(\mathbf{A}^H \mathbf{A}\mathbf{Q}\mathbf{Q}^H) = \|\mathbf{A}\|_F^2$.

### 4. Condition Number & Perturbation Error Bounds

For an invertible matrix $\mathbf{A} \in \mathbb{C}^{n\times n}$, the **condition number** relative to an induced operator norm $\|\cdot\|$ is

$$
\kappa(\mathbf{A}) = \|\mathbf{A}\|\,\|\mathbf{A}^{-1}\|.
$$

Because $1 = \|\mathbf{I}_n\| = \|\mathbf{A}\mathbf{A}^{-1}\| \le \|\mathbf{A}\|\,\|\mathbf{A}^{-1}\| = \kappa(\mathbf{A})$, we always have $\kappa(\mathbf{A}) \ge 1$. A matrix with $\kappa(\mathbf{A}) \approx 1$ is **well-conditioned**; one with large $\kappa(\mathbf{A})$ is **ill-conditioned**.

For the **2-norm**, note that the eigenvalues of $(\mathbf{A}^{-1})^H \mathbf{A}^{-1} = (\mathbf{A}\mathbf{A}^H)^{-1}$ are the reciprocals of the eigenvalues of $\mathbf{A}\mathbf{A}^H$ (which equal those of $\mathbf{A}^H\mathbf{A}$ for square invertible $\mathbf{A}$). Hence $\|\mathbf{A}^{-1}\|_2 = 1/\sqrt{\lambda_{\min}(\mathbf{A}^H\mathbf{A})} = 1/\sigma_{\min}(\mathbf{A})$, giving

$$
\kappa_2(\mathbf{A}) = \frac{\sqrt{\lambda_{\max}(\mathbf{A}^H \mathbf{A})}}{\sqrt{\lambda_{\min}(\mathbf{A}^H \mathbf{A})}} = \frac{\sigma_{\max}(\mathbf{A})}{\sigma_{\min}(\mathbf{A})}.
$$

If $\mathbf{A}$ is **Hermitian**, $\kappa_2(\mathbf{A}) = \frac{|\lambda(\mathbf{A})|_{\max}}{|\lambda(\mathbf{A})|_{\min}}$. If $\mathbf{Q}$ is **unitary**, all singular values equal $1$, so $\kappa_2(\mathbf{Q}) = 1$ (perfectly conditioned!).

#### Perturbation Bound 1: Error in the Right-Hand Side $\mathbf{b}$

Suppose $\mathbf{A}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} \neq \mathbf{0}$) and a perturbation $\delta\mathbf{b}$ shifts the solution to $\mathbf{x} + \delta\mathbf{x}$:

$$
\mathbf{A}(\mathbf{x} + \delta\mathbf{x}) = \mathbf{b} + \delta\mathbf{b}.
$$

Subtracting $\mathbf{A}\mathbf{x} = \mathbf{b}$ gives $\mathbf{A}\,\delta\mathbf{x} = \delta\mathbf{b}$, so $\delta\mathbf{x} = \mathbf{A}^{-1}\delta\mathbf{b}$. Taking norms yields two inequalities:

$$
\|\delta\mathbf{x}\| \le \|\mathbf{A}^{-1}\|\,\|\delta\mathbf{b}\| \qquad \text{and} \qquad \|\mathbf{b}\| = \|\mathbf{A}\mathbf{x}\| \le \|\mathbf{A}\|\,\|\mathbf{x}\| \implies \frac{1}{\|\mathbf{x}\|} \le \frac{\|\mathbf{A}\|}{\|\mathbf{b}\|}.
$$

Multiplying them together gives the **relative error bound** *(fixing the dropped $\delta$ in `3M1` L158, which printed $\|\mathbf{b}\|/\|\mathbf{b}\|$)*:

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \|\mathbf{A}\|\,\|\mathbf{A}^{-1}\|\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|} = \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}.
$$

#### Perturbation Bound 2: Error in the Matrix $\mathbf{A}$

Now suppose $\mathbf{b}$ is exact, $\mathbf{A}$ is perturbed to $\mathbf{A} + \delta\mathbf{A}$, and $(\mathbf{A} + \delta\mathbf{A})(\mathbf{x} + \delta\mathbf{x}) = \mathbf{b}$. Expanding gives $\mathbf{A}\mathbf{x} + \mathbf{A}\,\delta\mathbf{x} + \delta\mathbf{A}(\mathbf{x} + \delta\mathbf{x}) = \mathbf{b}$. Subtracting $\mathbf{A}\mathbf{x} = \mathbf{b}$ leaves

$$
\delta\mathbf{x} = -\mathbf{A}^{-1}\,\delta\mathbf{A}\,(\mathbf{x} + \delta\mathbf{x}).
$$

Taking norms and dividing by $\|\mathbf{x} + \delta\mathbf{x}\|$ yields

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x} + \delta\mathbf{x}\|} \le \|\mathbf{A}^{-1}\|\,\|\delta\mathbf{A}\| = \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{A}\|}{\|\mathbf{A}\|}.
$$

**Rule of thumb in IEEE 754 `float64` (machine epsilon $\varepsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$, ~16 decimal digits):** If $\kappa_2(\mathbf{A}) \approx 10^k$, expect to lose roughly $k$ digits of accuracy in $\hat{\mathbf{x}}$!

> **Watch Out! — Conditioning $\neq$ Determinant**
>
> A tiny determinant does *not* imply ill-conditioning, and a determinant of $1$ does *not* guarantee good conditioning!
> - Take $\mathbf{B}_1 = 0.01\,\mathbf{I}_{10}$: $\det(\mathbf{B}_1) = 10^{-20}$ (tiny!), yet $\kappa_2(\mathbf{B}_1) = \frac{0.01}{0.01} = 1$ (perfectly conditioned!).
> - Take $\mathbf{B}_2 = \begin{bmatrix} 10^4 & 0 \\ 0 & 10^{-4} \end{bmatrix}$: $\det(\mathbf{B}_2) = 1$, yet $\kappa_2(\mathbf{B}_2) = \frac{10^4}{10^{-4}} = 10^8$ (severely ill-conditioned!).

### 5. Vandermonde Matrices & the Runge Phenomenon

Suppose we want to interpolate $n+1$ distinct data points $\{(x_i, y_i)\}_{i=0}^n$ with a degree-$n$ polynomial $p(x) = c_0 + c_1 x + \dots + c_n x^n$. Enforcing $p(x_i) = y_i$ gives the linear system $\mathbf{V}\mathbf{c} = \mathbf{y}$, where $\mathbf{V}$ is the **Vandermonde matrix**:

$$
\mathbf{V} = \begin{bmatrix} 1 & x_0 & x_0^2 & \cdots & x_0^n \\ 1 & x_1 & x_1^2 & \cdots & x_1^n \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 1 & x_n & x_n^2 & \cdots & x_n^n \end{bmatrix}.
$$

Two disasters strike as $n$ grows (especially on $[-1, 1]$):
1. **Algebraic ill-conditioning:** High powers $x^k$ and $x^{k+2}$ look nearly identical on $[-1, 1]$ (nearly collinear columns), so $\kappa_2(\mathbf{V})$ grows **exponentially** with $n$.
2. **Analytic instability (Runge phenomenon):** Even in *exact* arithmetic, interpolating a smooth bell-like function such as Runge's classic function $f(x) = \frac{1}{1 + 25x^2}$ on $[-1, 1]$ using **equispaced** nodes produces wild oscillations near the endpoints $x = \pm 1$ whose amplitude *diverges* as $n \to \infty$.

Both problems are solved in §01.2 by switching from the monomial basis $\{1, x, x^2, \dots\}$ to **orthogonal polynomials** and non-equispaced **Chebyshev nodes**.

---

### Worked Example `01.1` — Four Matrix Norms, $\kappa_2(\mathbf{A})$ & Attaining the Worst-Case Bound

Let $\mathbf{A} = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$.

1. **1-norm:** Column sums of absolute values are $|3| + |4| = 7$ and $|0| + |5| = 5$. Thus $\|\mathbf{A}\|_1 = 7$.
2. **$\infty$-norm:** Row sums of absolute values are $|3| + |0| = 3$ and $|4| + |5| = 9$. Thus $\|\mathbf{A}\|_\infty = 9$.
3. **Frobenius norm:** $\|\mathbf{A}\|_F = \sqrt{3^2 + 0^2 + 4^2 + 5^2} = \sqrt{50} = 5\sqrt{2} \approx 7.071$.
4. **Spectral 2-norm & condition number:** Compute
   $$\mathbf{A}^\top \mathbf{A} = \begin{bmatrix} 3 & 4 \\ 0 & 5 \end{bmatrix}\begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix} = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}.$$
   Its eigenvalues satisfy $(25 - \lambda)^2 - 400 = 0 \implies \lambda_1 = 45,\; \lambda_2 = 5$, with orthonormal eigenvectors $\mathbf{v}_1 = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\1\end{bmatrix}$ and $\mathbf{v}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\-1\end{bmatrix}$. Thus:
   - Singular values: $\sigma_1 = \sqrt{45} = 3\sqrt{5} \approx 6.708$, $\sigma_2 = \sqrt{5} \approx 2.236$.
   - $\|\mathbf{A}\|_2 = \sigma_1 = 3\sqrt{5} \approx 6.708$ (notice all four norms are distinct, and $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F$!).
   - $\kappa_2(\mathbf{A}) = \frac{\sigma_1}{\sigma_2} = \frac{3\sqrt{5}}{\sqrt{5}} = 3$.
5. **Worst-case perturbation equality check:** Take $\mathbf{x} = \mathbf{v}_1$ (norm $1$), so $\mathbf{b} = \mathbf{A}\mathbf{v}_1 = \frac{1}{\sqrt{2}}\begin{bmatrix}3\\9\end{bmatrix} = 3\sqrt{5}\,\mathbf{u}_1$ with $\mathbf{u}_1 = \frac{1}{\sqrt{10}}\begin{bmatrix}1\\3\end{bmatrix}$ and $\|\mathbf{b}\|_2 = 3\sqrt{5}$. Perturb $\mathbf{b}$ along the *least-stretched* output direction $\mathbf{u}_2 = \frac{1}{\sqrt{10}}\begin{bmatrix}3\\-1\end{bmatrix}$ (orthogonal to $\mathbf{u}_1$, with $\mathbf{A}\mathbf{v}_2 = \sqrt{5}\,\mathbf{u}_2$): let $\delta\mathbf{b} = 0.1\,\mathbf{u}_2$. Then $\delta\mathbf{x} = \mathbf{A}^{-1}\delta\mathbf{b} = \frac{0.1}{\sqrt{5}}\mathbf{v}_2$, so
   $$\frac{\|\delta\mathbf{x}\|_2 / \|\mathbf{x}\|_2}{\|\delta\mathbf{b}\|_2 / \|\mathbf{b}\|_2} = \frac{0.1/\sqrt{5}}{0.1/(3\sqrt{5})} = 3 = \kappa_2(\mathbf{A}). \quad \checkmark$$

---

## `01.2` Orthogonal Polynomials (Legendre, Chebyshev) & Rayleigh Quotient

> **Intuition First:** Monomials $1, x, x^2, x^3, \dots$ all point in nearly the same direction on $[-1, 1]$ — like using almost-parallel axes to give directions in a city. **Orthogonal polynomials** are built to sit at "right angles" under a chosen integral inner product, making polynomial approximations stable, decoupled, and minimax-optimal. Meanwhile, the **Rayleigh quotient** is the single best scalar guess for an eigenvalue given an approximate eigenvector — and remarkably, its error shrinks as the *square* of the eigenvector error!

### 1. Legendre Polynomials $P_n(x)$

The **Legendre polynomials** $\{P_n\}_{n=0}^\infty$ are orthogonal on $[-1, 1]$ with unit weight $w(x) = 1$:

$$
\int_{-1}^{1} P_m(x) P_n(x)\,\mathrm{d}x = \frac{2}{2n+1}\,\delta_{mn}, \qquad \delta_{mn} = \begin{cases} 1 & m = n, \\ 0 & m \neq n. \end{cases}
$$

They are generated cleanly by **Bonnet's three-term recurrence** starting from $P_0(x) = 1$ and $P_1(x) = x$:

$$
(n + 1) P_{n+1}(x) = (2n + 1) x P_n(x) - n P_{n-1}(x), \qquad n \ge 1.
$$

The first four Legendre polynomials are:

$$
P_0(x) = 1, \qquad P_1(x) = x, \qquad P_2(x) = \frac{1}{2}(3x^2 - 1), \qquad P_3(x) = \frac{1}{2}(5x^3 - 3x).
$$

*Quick verification:* $\int_{-1}^1 P_1(x)P_2(x)\,\mathrm{d}x = 0$ (odd integrand on symmetric interval), and $\int_{-1}^1 P_2(x)^2\,\mathrm{d}x = \frac{1}{4}\int_{-1}^1 (9x^4 - 6x^2 + 1)\,\mathrm{d}x = \frac{1}{2}\!\left(\frac{9}{5} - 2 + 1\right) = \frac{2}{5} = \frac{2}{2(2)+1}$. $\checkmark$

Expanding a target function as $f(x) \approx \sum_{k=0}^n \alpha_k P_k(x)$ decouples the least-squares coefficients directly: $\alpha_k = \frac{2k+1}{2}\int_{-1}^1 f(x)P_k(x)\,\mathrm{d}x$ — zero matrix inversion required!

### 2. Chebyshev Polynomials $T_n(x)$

The **Chebyshev polynomials of the first kind** are disguised cosines! For $\theta \in [0, \pi]$ and $x = \cos\theta \in [-1, 1]$:

$$
T_n(\cos\theta) = \cos(n\theta) \qquad \Longleftrightarrow \qquad T_n(x) = \cos\!\bigl(n\arccos x\bigr).
$$

#### Derivation of the Three-Term Recurrence

Use the cosine sum/difference identities:

$$
\cos((n+1)\theta) + \cos((n-1)\theta) = 2\cos\theta\cos(n\theta).
$$

Substituting $x = \cos\theta$ and $T_k(x) = \cos(k\theta)$ immediately gives (shifting index $n+1 \to n$):

$$
T_0(x) = 1, \qquad T_1(x) = x, \qquad T_n(x) = 2x T_{n-1}(x) - T_{n-2}(x) \quad (n \ge 2).
$$

By induction, $T_n(x)$ is indeed a polynomial of degree $n$ with leading term $2^{n-1} x^n$ (for $n \ge 1$). The first four are:

$$
T_0(x) = 1, \qquad T_1(x) = x, \qquad T_2(x) = 2x^2 - 1, \qquad T_3(x) = 4x^3 - 3x.
$$

#### Equioscillation Extrema & Corrected Roots

Because $|\cos(n\theta)| \le 1$, we have $\|T_n\|_\infty = \max_{x\in[-1,1]} |T_n(x)| = 1$. Its **$n+1$ extrema** occur where $n\theta = \pi k$:

$$
x_k = \cos\!\left(\frac{\pi k}{n}\right), \qquad T_n(x_k) = (-1)^k, \qquad k = 0, 1, \dots, n.
$$

Its **$n$ distinct roots** (the **Chebyshev nodes**) occur where $\cos(n\theta) = 0$, i.e., $n\theta = \frac{(2k-1)\pi}{2}$:

$$
t_k = \cos\!\left(\frac{(2k - 1)\pi}{2n}\right), \qquad k = 1, 2, \dots, n.
$$

> **Source Fix (`Part-IIA-Notes/3M1-Mathematical Methods/Linear Algebra.md`, L193):** The upstream note contains a typo writing $t_k = \cos((2-k)\pi / 2n)$, which fails to vanish on $T_n$ (e.g., for $n=3, k=2$, it gives $\cos 0 = 1$ where $T_3(1)=1 \neq 0$!). The correct formula is $t_k = \cos\!\left(\frac{(2k-1)\pi}{2n}\right)$.

**Geometric intuition (why Chebyshev nodes cure Runge's effect):** Imagine placing $n$ points at equal *angles* along the upper unit semicircle, then projecting them straight down onto the diameter $[-1, 1]$. The points naturally **cluster tightly near $\pm 1$** (where equispaced polynomials oscillate wildly) and space out near $0$, flattening the interpolation error across the whole interval.

#### Derivation of Weighted Orthogonality

Substitute $x = \cos\theta$, so $\mathrm{d}x = -\sin\theta\,\mathrm{d}\theta$ and $\sqrt{1 - x^2} = \sin\theta$ for $\theta \in [0, \pi]$ (flipping limits cancels the minus sign):

$$
\int_{-1}^{1} T_n(x) T_m(x)\,\frac{\mathrm{d}x}{\sqrt{1 - x^2}} = \int_{0}^{\pi} \cos(n\theta)\cos(m\theta)\,\mathrm{d}\theta = \frac{1}{2}\int_{0}^{\pi} \bigl[\cos((n-m)\theta) + \cos((n+m)\theta)\bigr]\,\mathrm{d}\theta.
$$

Since $\int_0^\pi \cos(k\theta)\,\mathrm{d}\theta = \bigl[\frac{\sin(k\theta)}{k}\bigr]_0^\pi = 0$ for every integer $k \neq 0$ and equals $\pi$ when $k = 0$:

$$
\int_{-1}^{1} T_n(x) T_m(x)\,\frac{\mathrm{d}x}{\sqrt{1 - x^2}} = \begin{cases} 0 & n \neq m, \\ \pi & n = m = 0, \\ \pi/2 & n = m \neq 0. \end{cases}
$$

#### Chebyshev Minimax Property

Let $\mathcal{P}_n$ be the set of all real polynomials of degree at most $n$. For any fixed point $y \notin (-1, 1)$:

$$
\min \bigl\{ \|p\|_\infty : p \in \mathcal{P}_n,\; -1 \le x \le 1,\; p(y) = 1 \bigr\} = \frac{1}{|T_n(y)|},
$$

uniquely attained by the scaled Chebyshev polynomial

$$
p^\star(x) = \frac{T_n(x)}{T_n(y)}.
$$

*Proof sketch (oscillation argument):* Suppose some $q \in \mathcal{P}_n$ with $q(y) = 1$ had $\|q\|_\infty < 1/|T_n(y)|$. Define $d(x) = p^\star(x) - q(x) \in \mathcal{P}_n$. At the $n+1$ Chebyshev extrema $x_0 > x_1 > \dots > x_n$, $p^\star(x_k) = \pm 1/T_n(y)$ strictly dominates $q(x_k)$, so $d(x_k)$ **alternates sign $n+1$ times**. By the Intermediate Value Theorem, $d$ has at least $n$ distinct roots inside $(-1, 1)$. Yet $d(y) = 1 - 1 = 0$ gives an **$(n+1)$-th distinct root** outside $(-1, 1)$! A degree-$n$ polynomial with $n+1$ roots must be identically zero — contradiction. $\square$

*(Monic corollary:)* Applying the same argument to monic polynomials $x^n + \dots$ yields $\min \|x^n + \dots\|_\infty = 2^{1-n}$, uniquely attained by $2^{1-n} T_n(x)$. We will plug the external-normalization minimax property straight into the Conjugate Gradient convergence proof in §01.3!

### 3. The Rayleigh Quotient

Given a Hermitian matrix $\mathbf{A} \in \mathbb{C}^{n\times n}$ and a nonzero vector $\mathbf{x} \in \mathbb{C}^n$, the **Rayleigh quotient** is

$$
R(\mathbf{A}, \mathbf{x}) = \frac{\mathbf{x}^H \mathbf{A} \mathbf{x}}{\mathbf{x}^H \mathbf{x}}.
$$

> **Source Fix (`MLMI/Mathematics_Review.ipynb` Cell 3 & `3M1` L246/L256):**
> - `MLMI/Mathematics_Review.ipynb` writes $C_n(x,y) = \frac{\mathbf{n}^\top \mathbf{A}\mathbf{n}}{\mathbf{n}^\top\mathbf{n}}$ while defining $\mathbf{A}$ as complex Hermitian — for complex $\mathbf{n}$, you **must** use the Hermitian transpose $\mathbf{n}^H$.
> - `3M1` L246 says "estimate the eigenvector $\mathbf{x}$" when the displayed minimization actually estimates the **eigenvalue** $\lambda^\star$ given an approximate eigenvector $\mathbf{x}$.
> - `3M1` L256 says "the error in the eigenvector is second order" — in fact, a *first-order* $O(\epsilon)$ error in the eigenvector yields a **second-order $O(\epsilon^2)$ error in the eigenvalue estimate** $R(\mathbf{A}, \mathbf{x})$!

#### Derivation as Optimal Eigenvalue Estimate

Fix an approximate eigenvector $\mathbf{x} \neq \mathbf{0}$ and choose $\mu \in \mathbb{C}$ to minimize the residual norm squared:

$$
g(\mu) = \|\mathbf{A}\mathbf{x} - \mu\mathbf{x}\|_2^2 = \mathbf{x}^H \mathbf{A}^H \mathbf{A}\mathbf{x} - \mu\,\mathbf{x}^H \mathbf{A}^H \mathbf{x} - \bar{\mu}\,\mathbf{x}^H \mathbf{A}\mathbf{x} + |\mu|^2 (\mathbf{x}^H \mathbf{x}).
$$

Complete the square with $\lambda^\star = \frac{\mathbf{x}^H \mathbf{A}\mathbf{x}}{\mathbf{x}^H \mathbf{x}}$ (which is real for Hermitian $\mathbf{A}$):

$$
g(\mu) = (\mathbf{x}^H \mathbf{x})\,|\mu - \lambda^\star|^2 + \underbrace{\mathbf{x}^H \mathbf{A}^2 \mathbf{x} - \frac{(\mathbf{x}^H \mathbf{A}\mathbf{x})^2}{\mathbf{x}^H \mathbf{x}}}_{\text{independent of }\mu}.
$$

Since $\mathbf{x}^H\mathbf{x} > 0$, this is uniquely minimized at $\mu = \lambda^\star = R(\mathbf{A}, \mathbf{x})$.

#### Three Core Properties (for Hermitian $\mathbf{A}$)

1. **Real-valued:** $\overline{R(\mathbf{A}, \mathbf{x})} = \frac{(\mathbf{x}^H\mathbf{A}\mathbf{x})^H}{\mathbf{x}^H\mathbf{x}} = \frac{\mathbf{x}^H\mathbf{A}^H\mathbf{x}}{\mathbf{x}^H\mathbf{x}} = R(\mathbf{A}, \mathbf{x}) \in \mathbb{R}$.
2. **Spectral bounds:** Expanding $\mathbf{x} = \sum_i c_i \mathbf{v}_i$ in an orthonormal eigenbasis (just as in §01.1) shows $R(\mathbf{A}, \mathbf{x}) = \frac{\sum_i \lambda_i |c_i|^2}{\sum_i |c_i|^2}$ is a convex combination of eigenvalues, so
   $$\lambda_{\min}(\mathbf{A}) \le R(\mathbf{A}, \mathbf{x}) \le \lambda_{\max}(\mathbf{A}).$$
3. **Second-order accuracy (proof):** Let $\mathbf{v}_i$ be a unit eigenvector ($\mathbf{A}\mathbf{v}_i = \lambda_i \mathbf{v}_i$, $\|\mathbf{v}_i\|_2 = 1$), and perturb it by $\mathbf{x} = \mathbf{v}_i + \epsilon \mathbf{w}$ where $\mathbf{w} \perp \mathbf{v}_i$ ($\mathbf{v}_i^H \mathbf{w} = 0$) and $\epsilon \in \mathbb{R}$. Notice the cross-terms in the numerator *vanish*:
   $$\mathbf{v}_i^H \mathbf{A}\mathbf{w} = (\mathbf{A}\mathbf{v}_i)^H \mathbf{w} = \lambda_i (\mathbf{v}_i^H \mathbf{w}) = 0, \qquad \mathbf{w}^H \mathbf{A}\mathbf{v}_i = \lambda_i (\mathbf{w}^H \mathbf{v}_i) = 0.$$
   Hence:
   $$R(\mathbf{A}, \mathbf{v}_i + \epsilon\mathbf{w}) = \frac{\lambda_i + \epsilon^2 \mathbf{w}^H \mathbf{A}\mathbf{w}}{1 + \epsilon^2 \|\mathbf{w}\|_2^2} = \lambda_i + \epsilon^2\,\frac{\mathbf{w}^H (\mathbf{A} - \lambda_i \mathbf{I})\mathbf{w}}{1 + \epsilon^2 \|\mathbf{w}\|_2^2} = \lambda_i + O(\epsilon^2). \quad \square$$

---

### Worked Example `01.2` — Chebyshev $T_3$ Nodes & Rayleigh Quotient Second-Order Accuracy

1. **Chebyshev $T_3(x) = 4x^3 - 3x$ roots:** Using $t_k = \cos\!\left(\frac{(2k-1)\pi}{6}\right)$ for $k=1,2,3$:
   - $t_1 = \cos(\pi/6) = \frac{\sqrt{3}}{2} \approx 0.8660$: $T_3(\sqrt{3}/2) = 4\!\left(\frac{3\sqrt{3}}{8}\right) - \frac{3\sqrt{3}}{2} = 0$. $\checkmark$
   - $t_2 = \cos(\pi/2) = 0$: $T_3(0) = 0$. $\checkmark$
   - $t_3 = \cos(5\pi/6) = -\frac{\sqrt{3}}{2} \approx -0.8660$: $T_3(-\sqrt{3}/2) = 0$. $\checkmark$
2. **Rayleigh quotient accuracy:** Take $\mathbf{A} = \begin{bmatrix} 3 & 2 \\ 2 & 3 \end{bmatrix}$ ($\lambda_1 = 5$, $\mathbf{v}_1 = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\1\end{bmatrix}$; $\lambda_2 = 1$, $\mathbf{v}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\-1\end{bmatrix}$). Perturb $\mathbf{v}_1$ by $\epsilon = 0.1$ (a **10%** eigenvector error) along $\mathbf{v}_2$: $\mathbf{x} = \mathbf{v}_1 + 0.1\mathbf{v}_2$. Then:
   $$R(\mathbf{A}, \mathbf{x}) = \frac{5(1)^2 + 1(0.1)^2}{1^2 + (0.1)^2} = \frac{5.01}{1.01} \approx 4.9604.$$
   The relative eigenvalue error is $\frac{|4.9604 - 5|}{5} \approx 0.0079$ — under **0.8%**, roughly $\epsilon^2 = 0.01$! $\checkmark$

---

## `01.3` Iterative Solvers (Jacobi, Gauss–Seidel, Conjugate Gradient) & Convergence Bounds

> **Intuition First:** Direct solvers like Gaussian elimination cost $O(n^3)$ operations and destroy sparsity ("fill-in"). For a sparse linear system with $n = 10^6$ unknowns (think graph Laplacians in Ch. 08, PDEs, or Gaussian processes), $O(n^3) = 10^{18}$ flops is impossible. **Iterative solvers** start from a guess $\mathbf{x}_0$ and refine it using only cheap matrix–vector products $\mathbf{A}\mathbf{x}_k$, stopping as soon as the residual is small enough.

### 1. Power Iteration (Finding the Dominant Eigenpair)

To estimate the eigenvector associated with the largest-magnitude eigenvalue $|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_n|$ of a diagonalizable matrix $\mathbf{A}$: start with a random unit vector $\mathbf{x}_0 = \sum_{i=1}^n c_i \mathbf{v}_i$ (assuming $c_1 \neq 0$) and repeatedly apply $\mathbf{A}$:

$$
\mathbf{A}^k \mathbf{x}_0 = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i = \lambda_1^k \left( c_1 \mathbf{v}_1 + \sum_{i=2}^n c_i \left(\frac{\lambda_i}{\lambda_1}\right)^k \mathbf{v}_i \right).
$$

Because $|\lambda_i / \lambda_1| < 1$ for every $i \ge 2$, the trailing terms vanish geometrically at rate $|\lambda_2 / \lambda_1|^k$, so the direction aligns with $\mathbf{v}_1$. In practice, **normalize at every step** to prevent overflow/underflow:

$$
\mathbf{x}_{k+1} = \frac{\mathbf{A}\mathbf{x}_k}{\|\mathbf{A}\mathbf{x}_k\|_2}, \qquad \lambda^{(k+1)} = R(\mathbf{A}, \mathbf{x}_{k+1}) = \mathbf{x}_{k+1}^H \mathbf{A} \mathbf{x}_{k+1}.
$$

Pairing Power Iteration with the Rayleigh quotient gives $O(|\lambda_2/\lambda_1|^{2k})$ accuracy in $\lambda^{(k)}$ when $\mathbf{A}$ is Hermitian!

### 2. Stationary Splitting Methods (Richardson, Jacobi, Gauss–Seidel)

To solve $\mathbf{A}\mathbf{x} = \mathbf{b}$, split $\mathbf{A} = \mathbf{N} - \mathbf{P}$ where $\mathbf{N}$ is easy to invert. Rewrite $\mathbf{A}\mathbf{x} = \mathbf{b}$ as $\mathbf{N}\mathbf{x} = \mathbf{b} + \mathbf{P}\mathbf{x}$ and iterate:

$$
\mathbf{N}\mathbf{x}_{k+1} = \mathbf{b} + \mathbf{P}\mathbf{x}_k \qquad \Longleftrightarrow \qquad \mathbf{x}_{k+1} = \mathbf{N}^{-1}\mathbf{b} + \mathbf{N}^{-1}\mathbf{P}\mathbf{x}_k.
$$

Decomposing $\mathbf{A} = \mathbf{D} + \mathbf{L} + \mathbf{U}$ (diagonal, strictly lower-triangular, strictly upper-triangular) yields the classic choices:

| Method | Splitting Matrix $\mathbf{N}$ | Remainder $\mathbf{P} = \mathbf{N} - \mathbf{A}$ | Update Character |
|---|---|---|---|
| **Richardson** | $\mathbf{I}$ | $\mathbf{I} - \mathbf{A}$ | Trivial; rarely converges unscaled |
| **Jacobi** | $\mathbf{D}$ | $-(\mathbf{L} + \mathbf{U})$ | Uses only *old* entries $\mathbf{x}_k$ — trivially parallel! |
| **Gauss–Seidel** | $\mathbf{D} + \mathbf{L}$ | $-\mathbf{U}$ | Forward-substitutes *newest* entries immediately (usually faster than Jacobi) |

#### Spectral-Radius Convergence Proof

Let $\mathbf{x}_{\text{exact}}$ satisfy $\mathbf{N}\mathbf{x}_{\text{exact}} = \mathbf{b} + \mathbf{P}\mathbf{x}_{\text{exact}}$, and define the error $\mathbf{e}_k = \mathbf{x}_{\text{exact}} - \mathbf{x}_k$. Subtracting the iteration equation from the exact equation cancels $\mathbf{b}$:

$$
\mathbf{N}\mathbf{e}_{k+1} = \mathbf{P}\mathbf{e}_k \implies \mathbf{e}_{k+1} = \mathbf{G}\mathbf{e}_k \implies \mathbf{e}_k = \mathbf{G}^k \mathbf{e}_0, \qquad \mathbf{G} = \mathbf{N}^{-1}\mathbf{P}.
$$

Define the **spectral radius** of any square matrix $\mathbf{G}$ as $\rho(\mathbf{G}) = \max_i |\lambda_i(\mathbf{G})|$. Assuming $\mathbf{G}$ is diagonalizable with eigenpairs $\{(\lambda_i, \mathbf{u}_i)\}$, expand $\mathbf{e}_0 = \sum_{i=1}^n c_i \mathbf{u}_i$:

$$
\mathbf{e}_k = \mathbf{G}^k \mathbf{e}_0 = \sum_{i=1}^n c_i \lambda_i^k \mathbf{u}_i.
$$

Therefore $\mathbf{e}_k \to \mathbf{0}$ for **every** starting error $\mathbf{e}_0$ if and only if $|\lambda_i(\mathbf{G})| < 1$ for all $i$, i.e.,

$$
\rho(\mathbf{N}^{-1}\mathbf{P}) < 1.
$$

*(Technical note:* This necessary-and-sufficient criterion holds even for non-diagonalizable $\mathbf{G}$, since each Jordan block power $J_m(\lambda)^k$ contains terms $\binom{k}{j}\lambda^{k-j}$ which still decay to $0$ iff $|\lambda| < 1$.) The smaller $\rho(\mathbf{N}^{-1}\mathbf{P})$, the faster the asymptotic convergence. A handy **sufficient** (not necessary) condition for both Jacobi and Gauss–Seidel to converge is **strict diagonal dominance**: $|a_{ii}| > \sum_{j \neq i} |a_{ij}|$ for every row $i$.

### 3. Conjugate Gradient (CG) — Optimal Krylov Solver for HPD Systems

> **Strict requirement:** Conjugate Gradient applies **only** to **Hermitian positive definite (HPD)** systems $\mathbf{A} \succ \mathbf{0}$ (symmetric positive definite in $\mathbb{R}^{n\times n}$).

#### Equivalence to Quadratic Minimization

Define the strictly convex bowl $\phi(\mathbf{x}) = \frac{1}{2}\mathbf{x}^H \mathbf{A}\mathbf{x} - \operatorname{Re}(\mathbf{b}^H \mathbf{x})$. From our §01.0 completing-the-square identity, with $\mathbf{e} = \mathbf{x} - \mathbf{x}_{\text{exact}}$ and $\mathbf{A}\mathbf{x}_{\text{exact}} = \mathbf{b}$:

$$
\phi(\mathbf{x}) = \frac{1}{2}\|\mathbf{x} - \mathbf{x}_{\text{exact}}\|_{\mathbf{A}}^2 - \frac{1}{2}\mathbf{x}_{\text{exact}}^H \mathbf{A}\mathbf{x}_{\text{exact}}.
$$

So minimizing $\phi(\mathbf{x})$ is *identical* to minimizing the $\mathbf{A}$-norm error $\|\mathbf{e}\|_{\mathbf{A}}$, and solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ means finding the bottom of this bowl!

#### Derivation via $\mathbf{A}$-Conjugate Directions

Two nonzero vectors $\mathbf{p}_i, \mathbf{p}_j \in \mathbb{C}^n$ are **$\mathbf{A}$-conjugate** (orthogonal in the $\mathbf{A}$-inner product) if

$$
\mathbf{p}_i^H \mathbf{A} \mathbf{p}_j = 0 \qquad (i \neq j).
$$

Any set of $n$ nonzero mutually $\mathbf{A}$-conjugate vectors $\{\mathbf{p}_0, \dots, \mathbf{p}_{n-1}\}$ is automatically linearly independent (if $\sum_i \alpha_i \mathbf{p}_i = \mathbf{0}$, left-multiplying by $\mathbf{p}_j^H\mathbf{A}$ yields $\alpha_j \mathbf{p}_j^H\mathbf{A}\mathbf{p}_j = 0 \implies \alpha_j = 0$ since $\mathbf{A} \succ \mathbf{0}$). Thus we can write the exact error from $\mathbf{x}_0$ as $\mathbf{x}_{\text{exact}} - \mathbf{x}_0 = \sum_{i=0}^{n-1} \alpha_i \mathbf{p}_i$. Left-multiplying $\mathbf{A}(\mathbf{x}_{\text{exact}} - \mathbf{x}_0) = \mathbf{b} - \mathbf{A}\mathbf{x}_0 = \mathbf{r}_0$ by $\mathbf{p}_j^H$ collapses the sum to a single term:

$$
\mathbf{p}_j^H \mathbf{r}_0 = \sum_{i=0}^{n-1} \alpha_i \mathbf{p}_j^H \mathbf{A} \mathbf{p}_i = \alpha_j \mathbf{p}_j^H \mathbf{A} \mathbf{p}_j \implies \alpha_j = \frac{\mathbf{p}_j^H \mathbf{r}_0}{\mathbf{p}_j^H \mathbf{A} \mathbf{p}_j}.
$$

*(When $\mathbf{x}_0 = \mathbf{0}$, $\mathbf{r}_0 = \mathbf{b}$, recovering `3M1`'s formula $\alpha_j = \frac{\mathbf{p}_j^H \mathbf{b}}{\mathbf{p}_j^H \mathbf{A}\mathbf{p}_j}$.)* Because the partial residual $\mathbf{r}_j = \mathbf{b} - \mathbf{A}\mathbf{x}_j = \mathbf{r}_0 - \sum_{i=0}^{j-1} \alpha_i \mathbf{A}\mathbf{p}_i$ satisfies $\mathbf{p}_j^H \mathbf{r}_j = \mathbf{p}_j^H \mathbf{r}_0$, we can equivalently write $\alpha_j = \frac{\mathbf{p}_j^H \mathbf{r}_j}{\mathbf{p}_j^H \mathbf{A}\mathbf{p}_j}$ — which is also the exact line-search step minimizing $\phi(\mathbf{x}_j + \alpha \mathbf{p}_j)$!

**Practical Conjugate Gradient Algorithm.** Instead of precomputing $n$ conjugate directions via expensive Gram–Schmidt, CG builds $\mathbf{p}_{k+1}$ *on the fly* from the current residual $\mathbf{r}_{k+1}$ and just the **one previous** direction $\mathbf{p}_k$. Enforcing $\mathbf{p}_k^H \mathbf{A}\mathbf{p}_{k+1} = 0$ on $\mathbf{p}_{k+1} = \mathbf{r}_{k+1} + \beta_k \mathbf{p}_k$ and using mutual residual orthogonality ($\mathbf{r}_i^H \mathbf{r}_j = 0$ for $i \neq j$) gives the remarkably compact recurrence:

1. Initialize $\mathbf{r}_0 = \mathbf{b} - \mathbf{A}\mathbf{x}_0$, $\mathbf{p}_0 = \mathbf{r}_0$.
2. For $k = 0, 1, 2, \dots$:
   $$\alpha_k = \frac{\mathbf{r}_k^H \mathbf{r}_k}{\mathbf{p}_k^H \mathbf{A} \mathbf{p}_k}, \qquad \mathbf{x}_{k+1} = \mathbf{x}_k + \alpha_k \mathbf{p}_k, \qquad \mathbf{r}_{k+1} = \mathbf{r}_k - \alpha_k \mathbf{A} \mathbf{p}_k,$$
   $$\beta_k = \frac{\mathbf{r}_{k+1}^H \mathbf{r}_{k+1}}{\mathbf{r}_k^H \mathbf{r}_k}, \qquad \mathbf{p}_{k+1} = \mathbf{r}_{k+1} + \beta_k \mathbf{p}_k.$$

*(Here $\alpha_k$ follows the unified line-search notation of `02_NOTATION_AND_ANNOTATIONS.md`, and $\beta_k$ is the CG direction-update scalar — unrelated to noise precision.)* Remarkably, each iteration requires **only one** matrix–vector product $\mathbf{A}\mathbf{p}_k$!

#### Convergence Properties & Chebyshev Error Bound

1. **Monotone in the $\mathbf{A}$-norm:** $\mathbf{x}_k$ uniquely minimizes $\|\mathbf{e}_k\|_{\mathbf{A}}$ over the affine Krylov subspace $\mathbf{x}_0 + \operatorname{span}\{\mathbf{r}_0, \mathbf{A}\mathbf{r}_0, \dots, \mathbf{A}^{k-1}\mathbf{r}_0\}$, so $\|\mathbf{e}_{k+1}\|_{\mathbf{A}} \le \|\mathbf{e}_k\|_{\mathbf{A}}$.
2. **Exact termination:** In exact arithmetic, CG solves $\mathbf{A}\mathbf{x} = \mathbf{b}$ in **at most $m$ iterations**, where $m \le n$ is the number of *distinct* eigenvalues of $\mathbf{A}$. (With floating-point round-off, orthogonality drifts, so CG is used as an *iterative* solver.)
3. **Chebyshev $\sqrt{\kappa_2}$ convergence bound:** Every iterate satisfies $\mathbf{e}_k = p_k(\mathbf{A})\mathbf{e}_0$ for some polynomial $p_k \in \mathcal{P}_k$ with $p_k(0) = 1$. Expanding $\mathbf{e}_0$ in the orthonormal eigenbasis of $\mathbf{A}$ yields
   $$\frac{\|\mathbf{e}_k\|_{\mathbf{A}}}{\|\mathbf{e}_0\|_{\mathbf{A}}} = \min_{\substack{p \in \mathcal{P}_k \\ p(0)=1}} \frac{\|p(\mathbf{A})\mathbf{e}_0\|_{\mathbf{A}}}{\|\mathbf{e}_0\|_{\mathbf{A}}} \le \min_{\substack{p \in \mathcal{P}_k \\ p(0)=1}} \max_{\lambda \in [\lambda_{\min}, \lambda_{\max}]} |p(\lambda)|.$$
   Mapping $[\lambda_{\min}, \lambda_{\max}] \mapsto [-1, 1]$ via $t(\lambda) = \frac{\lambda_{\max} + \lambda_{\min} - 2\lambda}{\lambda_{\max} - \lambda_{\min}}$ maps $\lambda = 0$ to $y = \frac{\lambda_{\max} + \lambda_{\min}}{\lambda_{\max} - \lambda_{\min}} = \frac{\kappa_2 + 1}{\kappa_2 - 1} > 1$. Applying the **Chebyshev minimax property** from §01.2 gives $\frac{1}{T_k(y)}$; expanding $T_k(y) = \frac{1}{2}\!\left[(y+\sqrt{y^2-1})^k + (y-\sqrt{y^2-1})^k\right] \ge \frac{1}{2}\!\left(\frac{\sqrt{\kappa_2}+1}{\sqrt{\kappa_2}-1}\right)^k$ yields the classic bound:

   $$
   \frac{\|\mathbf{e}_k\|_{\mathbf{A}}}{\|\mathbf{e}_0\|_{\mathbf{A}}} \le 2\left(\frac{\sqrt{\kappa_2(\mathbf{A})} - 1}{\sqrt{\kappa_2(\mathbf{A})} + 1}\right)^k.
   $$

   Compare this with steepest descent (Ch. 05), whose rate is $\frac{\kappa_2 - 1}{\kappa_2 + 1}$: if $\kappa_2 = 10^4$, steepest descent needs $\sim 10^4$ iterations per factor-$e$ drop, while CG needs only $\sim \sqrt{10^4} = 100$ iterations!

#### Preconditioning

If $\mathbf{M}_p \approx \mathbf{A}$ is cheap to invert (using $\mathbf{M}_p$ here to avoid colliding with splitting remainder $\mathbf{P}$), **left preconditioning** solves $\mathbf{M}_p^{-1}\mathbf{A}\mathbf{x} = \mathbf{M}_p^{-1}\mathbf{b}$ with $\kappa_2(\mathbf{M}_p^{-1}\mathbf{A}) \ll \kappa_2(\mathbf{A})$. To preserve HPD symmetry for CG, use **split preconditioning** with $\mathbf{M}_p = \mathbf{L}\mathbf{L}^H$: solve the symmetric system $(\mathbf{L}^{-1}\mathbf{A}\mathbf{L}^{-H})\mathbf{y} = \mathbf{L}^{-1}\mathbf{b}$, then recover $\mathbf{x} = \mathbf{L}^{-H}\mathbf{y}$. (In practice, Preconditioned CG folds $\mathbf{L}$ into a single solve $\mathbf{M}_p \mathbf{z}_k = \mathbf{r}_k$ per step.)

---

### Worked Example `01.3` — Jacobi vs Gauss–Seidel vs CG on a $2\times 2$ SPD System

Solve $\mathbf{A}\mathbf{x} = \mathbf{b}$ with $\mathbf{A} = \begin{bmatrix} 4 & 1 \\ 1 & 3 \end{bmatrix}$ and $\mathbf{b} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$, starting from $\mathbf{x}_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$. Exact solution: $\mathbf{x}_{\text{exact}} = \frac{1}{11}\begin{bmatrix} 1 \\ 7 \end{bmatrix} \approx \begin{bmatrix} 0.0909 \\ 0.6364 \end{bmatrix}$. Eigenvalues of $\mathbf{A}$ are $\frac{7 \pm \sqrt{5}}{2}$, so $\mathbf{A} \succ \mathbf{0}$ and $\mathbf{A}$ is strictly diagonally dominant.

1. **Jacobi** ($\mathbf{N} = \operatorname{diag}(4,3)$, $\mathbf{P} = \begin{bmatrix}0&-1\\-1&0\end{bmatrix}$):
   - Iteration matrix $\mathbf{G}_J = \mathbf{N}^{-1}\mathbf{P} = \begin{bmatrix} 0 & -1/4 \\ -1/3 & 0 \end{bmatrix}$, eigenvalues $\pm\frac{1}{\sqrt{12}} \implies \rho(\mathbf{G}_J) = \frac{1}{\sqrt{12}} \approx 0.2887 < 1$ (converges).
   - $\mathbf{x}_1 = \begin{bmatrix} 1/4 \\ 2/3 \end{bmatrix} = \begin{bmatrix} 0.2500 \\ 0.6667 \end{bmatrix}$ ($\|\mathbf{e}_1\|_2 \approx 0.1620$); $\mathbf{x}_2 = \begin{bmatrix} 1/12 \\ 7/12 \end{bmatrix} \approx \begin{bmatrix} 0.0833 \\ 0.5833 \end{bmatrix}$ ($\|\mathbf{e}_2\|_2 \approx 0.0536$).
2. **Gauss–Seidel** ($\mathbf{N} = \begin{bmatrix}4&0\\1&3\end{bmatrix}$, $\mathbf{P} = \begin{bmatrix}0&-1\\0&0\end{bmatrix}$):
   - Iteration matrix $\mathbf{G}_{GS} = \mathbf{N}^{-1}\mathbf{P} = \begin{bmatrix} 0 & -1/4 \\ 0 & 1/12 \end{bmatrix}$, eigenvalues $0, \frac{1}{12} \implies \rho(\mathbf{G}_{GS}) = \frac{1}{12} \approx 0.0833 = \rho(\mathbf{G}_J)^2$ (twice the asymptotic rate!).
   - $\mathbf{x}_1 = \begin{bmatrix} 1/4 \\ (2 - 1/4)/3 \end{bmatrix} = \begin{bmatrix} 0.2500 \\ 0.5833 \end{bmatrix}$ ($\|\mathbf{e}_1\|_2 \approx 0.1677$); $\mathbf{x}_2 = \begin{bmatrix} (1 - 7/12)/4 \\ (2 - 5/48)/3 \end{bmatrix} = \begin{bmatrix} 5/48 \\ 91/144 \end{bmatrix} \approx \begin{bmatrix} 0.1042 \\ 0.6319 \end{bmatrix}$ ($\|\mathbf{e}_2\|_2 \approx 0.0140$).
3. **Conjugate Gradient** ($\mathbf{r}_0 = \mathbf{p}_0 = \begin{bmatrix}1\\2\end{bmatrix}$):
   - **Step $k=0$:** $\mathbf{A}\mathbf{p}_0 = \begin{bmatrix}6\\7\end{bmatrix}$, $\mathbf{r}_0^\top\mathbf{r}_0 = 5$, $\mathbf{p}_0^\top\mathbf{A}\mathbf{p}_0 = 6 + 14 = 20 \implies \alpha_0 = \frac{5}{20} = \frac{1}{4}$.
     $$\mathbf{x}_1 = \begin{bmatrix}0.25\\0.50\end{bmatrix}, \qquad \mathbf{r}_1 = \begin{bmatrix}1\\2\end{bmatrix} - \frac{1}{4}\begin{bmatrix}6\\7\end{bmatrix} = \begin{bmatrix}-1/2\\1/4\end{bmatrix}.$$
     Check orthogonality: $\mathbf{r}_0^\top\mathbf{r}_1 = -\frac{1}{2} + \frac{1}{2} = 0$. $\checkmark$
     Compute $\beta_0 = \frac{\mathbf{r}_1^\top\mathbf{r}_1}{\mathbf{r}_0^\top\mathbf{r}_0} = \frac{5/16}{5} = \frac{1}{16}$, so $\mathbf{p}_1 = \begin{bmatrix}-1/2\\1/4\end{bmatrix} + \frac{1}{16}\begin{bmatrix}1\\2\end{bmatrix} = \begin{bmatrix}-7/16\\3/8\end{bmatrix}$.
     Check $\mathbf{A}$-conjugacy: $\mathbf{p}_0^\top\mathbf{A}\mathbf{p}_1 = \begin{bmatrix}6 & 7\end{bmatrix}\begin{bmatrix}-7/16\\3/8\end{bmatrix} = -\frac{42}{16} + \frac{42}{16} = 0$. $\checkmark$
   - **Step $k=1$:** $\mathbf{A}\mathbf{p}_1 = \begin{bmatrix}-11/8\\11/16\end{bmatrix}$, $\mathbf{p}_1^\top\mathbf{A}\mathbf{p}_1 = \frac{77}{128} + \frac{33}{128} = \frac{110}{128} = \frac{55}{64}$. Thus $\alpha_1 = \frac{5/16}{55/64} = \frac{4}{11}$.
     $$\mathbf{x}_2 = \begin{bmatrix}1/4\\1/2\end{bmatrix} + \frac{4}{11}\begin{bmatrix}-7/16\\3/8\end{bmatrix} = \begin{bmatrix}1/11\\7/11\end{bmatrix} = \mathbf{x}_{\text{exact}}!$$
     Exact solution in $n = 2$ steps! $\checkmark$

---

## `01.4` Full/Reduced SVD, Rank-Deficient Least Squares, PCA & Leibniz Integral Rule

> **Intuition First:** Eigendecomposition only works on *square, non-defective* matrices. The **Singular Value Decomposition (SVD)** is the Swiss-army knife that works on **every single matrix in the universe** — tall, wide, square, or rank-deficient. Geometrically, every linear map $\mathbf{A}$ does just three simple things in sequence: (1) **rotate** ($\mathbf{V}^H$), (2) **stretch/squash along coordinate axes** ($\boldsymbol{\Sigma}$), and (3) **rotate** ($\mathbf{U}$).

### 1. Full & Reduced Singular Value Decomposition

For **any** matrix $\mathbf{A} \in \mathbb{C}^{m\times n}$ with rank $r \le p = \min(m, n)$, the **full SVD** is

$$
\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^H,
$$

where:
- $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_m] \in \mathbb{C}^{m\times m}$ is **unitary** (left singular vectors),
- $\mathbf{V} = [\mathbf{v}_1, \dots, \mathbf{v}_n] \in \mathbb{C}^{n\times n}$ is **unitary** (right singular vectors),
- $\boldsymbol{\Sigma} \in \mathbb{R}^{m\times n}$ is rectangular-diagonal with sorted **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ and $\sigma_{r+1} = \dots = \sigma_p = 0$.

#### Linking $\mathbf{U}, \boldsymbol{\Sigma}, \mathbf{V}$ to $\mathbf{A}^H\mathbf{A}$ and $\mathbf{A}\mathbf{A}^H$

Form the two Hermitian PSD Gram matrices:

$$
\mathbf{A}^H\mathbf{A} = \mathbf{V}\boldsymbol{\Sigma}^\top \underbrace{\mathbf{U}^H\mathbf{U}}_{\mathbf{I}_m}\boldsymbol{\Sigma}\mathbf{V}^H = \mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma})\mathbf{V}^H, \qquad \mathbf{A}\mathbf{A}^H = \mathbf{U}\boldsymbol{\Sigma}\underbrace{\mathbf{V}^H\mathbf{V}}_{\mathbf{I}_n}\boldsymbol{\Sigma}^\top\mathbf{U}^H = \mathbf{U}(\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top)\mathbf{U}^H.
$$

Thus:
- The columns of $\mathbf{V}$ are orthonormal eigenvectors of $\mathbf{A}^H\mathbf{A}$, and the eigenvalues of $\mathbf{A}^H\mathbf{A}$ are the diagonal entries of $\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}$ (i.e., $\sigma_1^2, \dots, \sigma_r^2$, padded with zeros).
- The columns of $\mathbf{U}$ are orthonormal eigenvectors of $\mathbf{A}\mathbf{A}^H$, and the **non-zero** eigenvalues of $\mathbf{A}\mathbf{A}^H$ match those of $\mathbf{A}^H\mathbf{A}$ *(clarifying `3M1` L355 — when $m \neq n$, the larger matrix simply has $|m-n|$ extra zero eigenvalues)*.
- **Sign consistency:** Never pick the signs of $\mathbf{u}_i$ and $\mathbf{v}_i$ independently! From $\mathbf{A}\mathbf{V} = \mathbf{U}\boldsymbol{\Sigma}$, always enforce
  $$\mathbf{A}\mathbf{v}_i = \sigma_i \mathbf{u}_i \qquad (i = 1, \dots, r).$$
- **Hermitian PSD special case:** If $\mathbf{A}$ is Hermitian *positive semi-definite* ($\lambda_i \ge 0$), then $\mathbf{U} = \mathbf{V} = \mathbf{Q}$ and $\boldsymbol{\Sigma} = \boldsymbol{\Lambda}$. If $\mathbf{A}$ is Hermitian with *negative* eigenvalues *(clarifying `3M1` L349)*, then $\sigma_i = |\lambda_i|$ and the corresponding column of $\mathbf{U}$ flips sign ($\mathbf{u}_i = \operatorname{sign}(\lambda_i)\mathbf{v}_i$) so singular values stay non-negative!

#### Full vs Reduced (Thin/Compact) SVD

When $m > n$ (tall matrix, common in ML with $N$ samples and $D$ features), the last $m - n$ rows of $\boldsymbol{\Sigma}$ are pure zeros, so the last $m - n$ columns of $\mathbf{U}$ multiply nothing! Dropping them yields the **reduced SVD** (and if $\operatorname{rank}(\mathbf{A}) = r < \min(m, n)$, dropping all zero singular values gives the **compact SVD**):

```text
Full SVD (m > n):                    Reduced / Thin SVD (m > n):
  [ A ]  =  [  U_1  | U_2 ] [ Σ_1 ] [ V^H ]      [ A ]  =  [ U_1 ] [ Σ_1 ] [ V^H ]
  (m x n)   (m x n) (m x m-n)(n x n)(n x n)      (m x n)   (m x n) (n x n) (n x n)
                             [  0  ]
                            (m-n x n)
```

*(Diagram replaces `[UNVERIFIED / SKIPPED]` `Part-IIA-Notes/3M1-Mathematical Methods/assets/Linear Algebra/reduced-svd.png`.)*

#### Low-Rank Approximation & Effective Rank

Expanding $\mathbf{A} = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^H$ writes $\mathbf{A}$ as a sum of rank-1 outer products. Truncating to the top $k < r$ terms gives $\mathbf{A}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^H$. By the **Eckart–Young–Mirsky Theorem**, $\mathbf{A}_k$ is the **best possible rank-$k$ approximation** to $\mathbf{A}$ in both $\|\cdot\|_2$ and $\|\cdot\|_F$:

$$
\min_{\operatorname{rank}(\mathbf{B})\le k} \|\mathbf{A} - \mathbf{B}\|_2 = \|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}, \qquad \min_{\operatorname{rank}(\mathbf{B})\le k} \|\mathbf{A} - \mathbf{B}\|_F = \|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}.
$$

In noisy data, the **effective rank** is the number of singular values lying noticeably above the noise floor.

### 2. Least-Squares Data Fitting & Pseudoinverse via SVD

Given an overdetermined system $\mathbf{A}\mathbf{x} \approx \mathbf{b}$ ($\mathbf{A} \in \mathbb{C}^{m\times n}$, $\mathbf{b} \in \mathbb{C}^m$), define the residual $\mathbf{r}(\hat{\mathbf{x}}) = \mathbf{A}\hat{\mathbf{x}} - \mathbf{b}$ and minimize the squared $\ell_2$ error:

$$
r(\hat{\mathbf{x}}) = \|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|_2^2 = \hat{\mathbf{x}}^H \mathbf{A}^H \mathbf{A}\hat{\mathbf{x}} - \hat{\mathbf{x}}^H \mathbf{A}^H\mathbf{b} - \mathbf{b}^H \mathbf{A}\hat{\mathbf{x}} + \mathbf{b}^H\mathbf{b}.
$$

By §01.0 (completing the square, or setting $\nabla_{\hat{\mathbf{x}}} r = \mathbf{0}$ in the real case), every minimizer satisfies the **Normal Equations**:

$$
\mathbf{A}^H \mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^H \mathbf{b}.
$$

When $\mathbf{A}$ has full column rank $n$, $\mathbf{A}^H\mathbf{A}$ is invertible and the unique solution is $\hat{\mathbf{x}} = (\mathbf{A}^H\mathbf{A})^{-1}\mathbf{A}^H\mathbf{b} = \mathbf{A}^+\mathbf{b}$. However, forming $\mathbf{A}^H\mathbf{A}$ **squares the condition number** (see the `01.Q` "Watch Out!" box!). SVD avoids forming $\mathbf{A}^H\mathbf{A}$ entirely.

#### Case A: Full Column Rank SVD Least Squares (Complete Derivation)

*Note: `3M1` L382 defers this proof to external lecture notes — we derive it fully here.* Partition the full SVD ($m \ge n$, $\operatorname{rank}(\mathbf{A}) = n$) as $\mathbf{A} = \begin{bmatrix}\mathbf{U}_1 & \mathbf{U}_2\end{bmatrix}\begin{bmatrix}\boldsymbol{\Sigma}_1 \\ \mathbf{0}\end{bmatrix}\mathbf{V}^H$, where $\boldsymbol{\Sigma}_1 = \operatorname{diag}(\sigma_1,\dots,\sigma_n) \succ \mathbf{0}$. Because $\mathbf{U}^H$ is unitary, it preserves the 2-norm:

$$
\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|_2^2 = \bigl\|\mathbf{U}^H(\mathbf{A}\hat{\mathbf{x}} - \mathbf{b})\bigr\|_2^2 = \left\|\begin{bmatrix}\boldsymbol{\Sigma}_1 \\ \mathbf{0}\end{bmatrix}\mathbf{V}^H\hat{\mathbf{x}} - \begin{bmatrix}\mathbf{U}_1^H\mathbf{b} \\ \mathbf{U}_2^H\mathbf{b}\end{bmatrix}\right\|_2^2 = \|\boldsymbol{\Sigma}_1 \mathbf{V}^H\hat{\mathbf{x}} - \mathbf{U}_1^H\mathbf{b}\|_2^2 + \|\mathbf{U}_2^H\mathbf{b}\|_2^2.
$$

The second term $\|\mathbf{U}_2^H\mathbf{b}\|_2^2$ does not depend on $\hat{\mathbf{x}}$ (it is the irreducible residual energy orthogonal to the column space of $\mathbf{A}$). The first term is uniquely minimized to $0$ by setting $\boldsymbol{\Sigma}_1\mathbf{V}^H\hat{\mathbf{x}} = \mathbf{U}_1^H\mathbf{b}$, yielding

$$
\hat{\mathbf{x}} = \mathbf{V}\boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b} = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^H\mathbf{b}, \qquad \mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^H,
$$

where $\boldsymbol{\Sigma}^+ \in \mathbb{R}^{n\times m}$ transposes $\boldsymbol{\Sigma}$ and inverts every nonzero singular value: $\boldsymbol{\Sigma}^+ = \begin{bmatrix} \boldsymbol{\Sigma}_1^{-1} & \mathbf{0} \end{bmatrix}$.

**Stability bound:** Since $\|\hat{\mathbf{x}}\|_2^2 = \|\mathbf{V}\boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b}\|_2^2 = \|\boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b}\|_2^2 = \sum_{i=1}^n \frac{|\mathbf{u}_i^H\mathbf{b}|^2}{\sigma_i^2}$, keeping just the last term ($\sigma_n = \sigma_{\min}$) gives

$$
\|\hat{\mathbf{x}}\|_2^2 \ge \frac{|\mathbf{u}_n^H \mathbf{b}|^2}{\sigma_{\min}^2}.
$$

If $\sigma_{\min}$ is tiny, any noise component in $\mathbf{b}$ along $\mathbf{u}_n$ gets blown up by $1/\sigma_{\min}$!

#### Case B: Rank-Deficient SVD Least Squares & Minimum-Norm Solution

If $\operatorname{rank}(\mathbf{A}) = r < \min(m, n)$, partition $\mathbf{U} = [\mathbf{U}_1\;\mathbf{U}_2]$ ($\mathbf{U}_1 \in \mathbb{C}^{m\times r}$), $\mathbf{V} = [\mathbf{V}_1\;\mathbf{V}_2]$ ($\mathbf{V}_1 \in \mathbb{C}^{n\times r}$, $\mathbf{V}_2 \in \mathbb{C}^{n\times(n-r)}$), and $\boldsymbol{\Sigma} = \operatorname{diag}(\boldsymbol{\Sigma}_1, \mathbf{0})$ with $\boldsymbol{\Sigma}_1 \in \mathbb{R}^{r\times r}$ invertible. Write $\mathbf{V}^H\hat{\mathbf{x}} = \begin{bmatrix}\mathbf{w}_1 \\ \mathbf{w}_2\end{bmatrix}$ ($\mathbf{w}_1 \in \mathbb{C}^r$, $\mathbf{w}_2 \in \mathbb{C}^{n-r}$). Again by unitary invariance:

$$
\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|_2^2 = \|\boldsymbol{\Sigma}_1 \mathbf{w}_1 - \mathbf{U}_1^H\mathbf{b}\|_2^2 + \|\mathbf{U}_2^H\mathbf{b}\|_2^2.
$$

This is minimized iff $\mathbf{w}_1 = \boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b}$, while $\mathbf{w}_2 = \mathbf{z} \in \mathbb{C}^{n-r}$ is **completely free** *(fixing `3M1` L426 typo $\mathcal{C}^{n-r} \to \mathbb{C}^{n-r}$)*. Multiplying by $\mathbf{V} = [\mathbf{V}_1\;\mathbf{V}_2]$ gives the infinite family of least-squares solutions:

$$
\hat{\mathbf{x}} = \mathbf{V}_1\boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b} + \mathbf{V}_2\mathbf{z}, \qquad \mathbf{z} \in \mathbb{C}^{n-r}.
$$

Because $\mathbf{V}_1^H\mathbf{V}_2 = \mathbf{0}$, Pythagoras gives $\|\hat{\mathbf{x}}\|_2^2 = \|\mathbf{V}_1\boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b}\|_2^2 + \|\mathbf{z}\|_2^2$. Therefore, setting $\mathbf{z} = \mathbf{0}$ yields the **unique minimum-$\ell_2$-norm least-squares solution**, defining the general **Moore–Penrose pseudoinverse**:

$$
\hat{\mathbf{x}}_{\min} = \mathbf{A}^+\mathbf{b} = \mathbf{V}_1\boldsymbol{\Sigma}_1^{-1}\mathbf{U}_1^H\mathbf{b} = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^H\mathbf{b}.
$$

*(Note: $\boldsymbol{\Sigma}^+$ inverts only the $r$ nonzero singular values $\sigma_1,\dots,\sigma_r$ and leaves the zero entries as $0$.)*

### 3. Principal Component Analysis (PCA) via SVD

> **Intuition First:** Imagine projecting a cloud of $N$ data points in $\mathbb{R}^D$ onto a single line (direction unit vector $\mathbf{a}$, $\|\mathbf{a}\|_2 = 1$). PCA finds the orthogonal directions along which the projected points **spread out the most** (maximum sample variance), rotating the coordinate system into axes ordered from highest to lowest variance.

Let the **design matrix** $\mathbf{X} \in \mathbb{R}^{N\times D}$ hold $N$ observations as rows $\mathbf{x}_n^\top$ (matching `02_NOTATION_AND_ANNOTATIONS.md` §1.1!). With $\mathbf{1}_N = [1,\dots,1]^\top \in \mathbb{R}^N$:

- **Sample mean:** $\bar{\mathbf{x}} = \frac{1}{N}\mathbf{X}^\top\mathbf{1}_N \in \mathbb{R}^D$.
- **Centering matrix:** $\mathbf{C}_N = \mathbf{I}_N - \frac{1}{N}\mathbf{1}_N\mathbf{1}_N^\top \in \mathbb{R}^{N\times N}$. Note $\mathbf{C}_N$ is both **symmetric** ($\mathbf{C}_N^\top = \mathbf{C}_N$) and **idempotent** ($\mathbf{C}_N^2 = \mathbf{C}_N$, since $\mathbf{1}_N^\top\mathbf{1}_N = N$).
- **Centered data matrix:** $\mathbf{X}_c = \mathbf{C}_N\mathbf{X} = \mathbf{X} - \frac{1}{N}\mathbf{1}_N\mathbf{1}_N^\top\mathbf{X} = \mathbf{X} - \mathbf{1}_N\bar{\mathbf{x}}^\top$ *(fixing `3M1` L480 typo, which wrote $\mathbf{I}_{n\times n}$ instead of $\mathbf{1}_{n\times n}$, and using $\mathbf{X}_c$ to avoid clashing with homogeneous $\tilde{\mathbf{X}}$ or estimator $\hat{\mathbf{X}}$)*.
- **Sample covariance matrix** ($D \times D$):
  $$\mathbf{S} = \frac{1}{N - 1}\mathbf{X}_c^\top\mathbf{X}_c \in \mathbb{R}^{D\times D}.$$

Projecting the dataset onto a unit vector $\mathbf{a} \in \mathbb{R}^D$ produces $\mathbf{d} = \mathbf{X}\mathbf{a} \in \mathbb{R}^N$ with sample mean $\bar{d} = \frac{1}{N}\mathbf{1}_N^\top\mathbf{X}\mathbf{a} = \bar{\mathbf{x}}^\top\mathbf{a}$ and sample variance

$$
q(\mathbf{a}) = \frac{1}{N - 1}\sum_{n=1}^{N} (d_n - \bar{d})^2 = \frac{1}{N - 1}\|\mathbf{X}_c\mathbf{a}\|_2^2 = \mathbf{a}^\top \mathbf{S}\mathbf{a} = R(\mathbf{S}, \mathbf{a}) \quad (\text{for }\|\mathbf{a}\|_2 = 1).
$$

By the Rayleigh quotient (§01.2), variance is maximized when $\mathbf{a}$ is the **eigenvector** corresponding to the largest eigenvalue of $\mathbf{S}$, and subsequent orthogonal principal axes correspond to the remaining eigenvectors in descending eigenvalue order.

#### Connecting PCA Directly to the SVD of $\mathbf{X}_c$

Take the SVD of the centered data matrix $\mathbf{X}_c = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (with $\mathbf{U} \in \mathbb{R}^{N\times N}$, $\boldsymbol{\Sigma} \in \mathbb{R}^{N\times D}$, $\mathbf{V} \in \mathbb{R}^{D\times D}$). Plugging directly into $\mathbf{S}$:

$$
\mathbf{S} = \frac{1}{N - 1}\mathbf{X}_c^\top\mathbf{X}_c = \frac{1}{N - 1}\mathbf{V}\bigl(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\bigr)\mathbf{V}^\top = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top, \qquad \lambda_i(\mathbf{S}) = \frac{\sigma_i^2(\mathbf{X}_c)}{N - 1}.
$$

> **Source Fix (`E-P0-12` — `Part-IIA-Notes/3M1-Mathematical Methods/Linear Algebra.md`, L494 & L496):** The upstream note states *"The eigenvalues of $\mathbf{S}$ are the singular values of $\hat{\mathbf{X}}$"*, omitting **both** the square and the $\frac{1}{N-1}$ factor! The exact relation is $\lambda_i(\mathbf{S}) = \frac{\sigma_i^2(\mathbf{X}_c)}{N-1}$. Also note the principal directions are the **right** singular vectors $\mathbf{V}$ of $\mathbf{X}_c$, and computing PCA via the SVD of $\mathbf{X}_c$ avoids forming $\mathbf{X}_c^\top\mathbf{X}_c$ (preventing $\kappa_2^2$ precision loss!).

### 4. Leibniz's Integral Rule (`MLMI/Mathematics_Review.ipynb`)

When differentiating an integral whose integrand *and/or* limits depend on a parameter $x$ (essential for expected values, Bayesian marginal likelihoods, and score-function gradients in Ch. 02–03 & 12):

$$
\frac{\mathrm{d}}{\mathrm{d}x}\left(\int_{a(x)}^{b(x)} f(x, t)\,\mathrm{d}t\right) = f\bigl(x, b(x)\bigr)\,\frac{\mathrm{d}b}{\mathrm{d}x} - f\bigl(x, a(x)\bigr)\,\frac{\mathrm{d}a}{\mathrm{d}x} + \int_{a(x)}^{b(x)} \frac{\partial}{\partial x} f(x, t)\,\mathrm{d}t.
$$

*Derivation (multivariable chain rule + FTC):* Define $G(x, u, v) = \int_u^v f(x, t)\,\mathrm{d}t$. Then our integral is $G(x, a(x), b(x))$. By the multivariable chain rule:

$$
\frac{\mathrm{d}}{\mathrm{d}x} G(x, a(x), b(x)) = \frac{\partial G}{\partial v}\frac{\mathrm{d}b}{\mathrm{d}x} + \frac{\partial G}{\partial u}\frac{\mathrm{d}a}{\mathrm{d}x} + \frac{\partial G}{\partial x}.
$$

By the Fundamental Theorem of Calculus, $\frac{\partial G}{\partial v} = f(x, v)$ and $\frac{\partial G}{\partial u} = -f(x, u)$. Assuming $f$ and $\frac{\partial f}{\partial x}$ are continuous on the relevant region (allowing us to swap $\frac{\partial}{\partial x}$ and $\int$), $\frac{\partial G}{\partial x} = \int_u^v \frac{\partial f}{\partial x}(x, t)\,\mathrm{d}t$. Evaluating at $u = a(x), v = b(x)$ completes the proof. $\square$

**Constant-limit special case** ($a, b$ independent of $x$):

$$
\frac{\mathrm{d}}{\mathrm{d}x}\left(\int_{a}^{b} f(x, t)\,\mathrm{d}t\right) = \int_{a}^{b} \frac{\partial}{\partial x} f(x, t)\,\mathrm{d}t.
$$

*(Regularity watch-out:* Always verify integrability/continuity before swapping $\frac{\mathrm{d}}{\mathrm{d}x}$ and $\int$ on improper integrals — e.g., when the support of a PDF depends on parameter $\theta$, as in $\mathcal{U}(0, \theta)$ in Ch. 03, the boundary terms do *not* vanish!)

---

### Worked Example `01.4` — Rank-1 SVD LS, PCA via SVD & Leibniz's Rule

1. **Rank-deficient SVD least squares:** Let $\mathbf{A} = \begin{bmatrix} 2 & 2 \\ 1 & 1 \end{bmatrix}$ ($\operatorname{rank} = 1$) and $\mathbf{b} = \begin{bmatrix} 3 \\ 4 \end{bmatrix}$.
   - Notice $\mathbf{A} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \end{bmatrix}$ has norm factors $\sqrt{5}$ and $\sqrt{2}$, so $\sigma_1 = \sqrt{10}$, $\sigma_2 = 0$, $\mathbf{u}_1 = \frac{1}{\sqrt{5}}\begin{bmatrix}2\\1\end{bmatrix}$, $\mathbf{v}_1 = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\1\end{bmatrix}$, and nullspace basis $\mathbf{v}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\-1\end{bmatrix}$.
   - Minimum-norm solution:
     $$\hat{\mathbf{x}}_{\min} = \mathbf{v}_1 \sigma_1^{-1} (\mathbf{u}_1^\top \mathbf{b}) = \frac{1}{\sqrt{2}}\begin{bmatrix}1\\1\end{bmatrix} \cdot \frac{1}{\sqrt{10}} \cdot \frac{2(3) + 1(4)}{\sqrt{5}} = \frac{10}{10}\begin{bmatrix}1\\1\end{bmatrix} = \begin{bmatrix}1\\1\end{bmatrix}.$$
   - General LS family: $\hat{\mathbf{x}} = \begin{bmatrix}1\\1\end{bmatrix} + c\begin{bmatrix}1\\-1\end{bmatrix}$ for any $c \in \mathbb{R}$. All give the same residual $\mathbf{r} = \begin{bmatrix}4\\2\end{bmatrix} - \begin{bmatrix}3\\4\end{bmatrix} = \begin{bmatrix}1\\-2\end{bmatrix}$ ($\|\mathbf{r}\|_2 = \sqrt{5}$), and $c = 0$ uniquely minimizes $\|\hat{\mathbf{x}}\|_2 = \sqrt{2}$. $\checkmark$

2. **PCA via SVD:** Let $\mathbf{X} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 4 \\ 7 & 6 \end{bmatrix} \in \mathbb{R}^{4\times 2}$ ($N = 4, D = 2$).
   - Column means: $\bar{\mathbf{x}} = \begin{bmatrix} 4 \\ 4 \end{bmatrix}$. Centered data: $\mathbf{X}_c = \begin{bmatrix} -3 & -2 \\ -1 & 0 \\ 1 & 0 \\ 3 & 2 \end{bmatrix}$.
   - Covariance: $\mathbf{S} = \frac{1}{3}\mathbf{X}_c^\top\mathbf{X}_c = \frac{1}{3}\begin{bmatrix} 20 & 12 \\ 12 & 8 \end{bmatrix}$.
   - Characteristic polynomial of $3\mathbf{S}$: $\mu^2 - 28\mu + (160 - 144) = \mu^2 - 28\mu + 16 = 0 \implies \mu_{1,2} = 14 \pm 6\sqrt{5}$.
   - Therefore $\lambda_1(\mathbf{S}) = \frac{14 + 6\sqrt{5}}{3} \approx 9.1388$ and $\lambda_2(\mathbf{S}) = \frac{14 - 6\sqrt{5}}{3} \approx 0.1945$.
   - The singular values of $\mathbf{X}_c$ are $\sigma_{1,2} = \sqrt{14 \pm 6\sqrt{5}}$ ($\sigma_1 \approx 5.2361$, $\sigma_2 \approx 0.7639$). Verify: $\frac{\sigma_1^2}{N-1} = \frac{14 + 6\sqrt{5}}{3} = \lambda_1(\mathbf{S})$ and $\frac{\sigma_2^2}{N-1} = \frac{14 - 6\sqrt{5}}{3} = \lambda_2(\mathbf{S})$! $\checkmark$

3. **Leibniz's integral rule:** Compute $F'(x)$ for $F(x) = \int_0^{x^2} \sin(xt)\,\mathrm{d}t$ ($x > 0$):
   - *By the rule:*
     $$F'(x) = \sin(x^3)\cdot(2x) - 0 + \int_0^{x^2} t\cos(xt)\,\mathrm{d}t = 2x\sin(x^3) + \left[\frac{t\sin(xt)}{x} + \frac{\cos(xt)}{x^2}\right]_0^{x^2} = 3x\sin(x^3) + \frac{\cos(x^3) - 1}{x^2}.$$
   - *Direct check:* $F(x) = \left[-\frac{\cos(xt)}{x}\right]_0^{x^2} = \frac{1 - \cos(x^3)}{x}$. Quotient rule gives $F'(x) = \frac{3x^2\sin(x^3)\cdot x - (1 - \cos(x^3))}{x^2} = 3x\sin(x^3) + \frac{\cos(x^3) - 1}{x^2}$. Exact match! $\checkmark$

---

## `01.5` Hardware Context Box: CPU Performance, Amdahl's Law, Memory Hierarchy & Parallelism

> **Why this box is here:** Mathematical complexity counts floating-point operations (**FLOPs**), but real ML wall-clock time is often dominated by **memory traffic**, **serial bottlenecks**, and **parallelism**. This concise box distils the essential systems concepts from `Part-IIB-Notes/4F14.tex` (compressing MIPS assembly encoding and carry-lookahead ALU gate-delay arithmetic, which are out of scope for ML theory). *Note (`E-P2-09`):* `4F14.tex` L385 references `figures/4F14/tlb.png` whereas the actual file on disk is `TLB.png` (case mismatch on Linux); all 27 PNGs and `4F14.pdf` are logged `[UNVERIFIED / SKIPPED]`.

### 1. CPU Performance Equation & Amdahl's Law

A CPU executes instructions via a **fetch–decode–execute** cycle using a control unit, ALU, and fast registers. Execution time (latency for one job; contrast with **throughput**, work per unit time) obeys the **CPU performance equation**:

$$
T_{\text{exec}} = N_{\text{inst}} \times \mathrm{CPI} \times T_{\text{clk}},
$$

where $N_{\text{inst}}$ is the dynamic instruction count, $\mathrm{CPI}$ is average clock cycles per instruction, and $T_{\text{clk}} = 1/f_{\text{clk}}$ is the clock period. Common throughput metric: **FLOPS** (floating-point operations per second).

**Amdahl's Law ("Make the common case fast").** If you accelerate a fraction $f \in [0, 1]$ of runtime by a speedup factor $s > 1$, the new runtime is

$$
t_{\text{new}} = t_{\text{old}} \left[(1 - f) + \frac{f}{s}\right] \qquad \Longrightarrow \qquad S_{\text{total}} = \frac{t_{\text{old}}}{t_{\text{new}}} = \frac{1}{(1 - f) + f/s}.
$$

Even with an *infinitely fast* accelerator ($s \to \infty$), total speedup is hard-capped at $\frac{1}{1 - f}$.

*Quick ML example:* If data loading takes $20\%$ of a training epoch ($1 - f = 0.20$) and GPU training takes $80\%$ ($f = 0.80$), moving to a $10\times$ faster GPU ($s = 10$) reduces epoch time to $0.20 + 0.08 = 0.28\,t_{\text{old}}$ — only a **$3.57\times$** speedup, and never more than $5\times$!

### 2. Pipelining, Hazards & Superscalar Execution

A classic **5-stage pipeline** overlaps instructions across `IF` (fetch), `ID` (decode/register read), `EX` (execute/address), `MEM` (memory access), and `WB` (write-back). Ideal speedup is bounded by $T_{\text{single}} / \max_s T_s$ (approaching $\approx 4\text{--}5\times$ for long streams; `4F14.tex` cites `4:1` due to stage imbalance/overheads).

- **Data hazards** (using a value not yet written back) are mitigated by **data forwarding** directly to ALU inputs, or by inserting **stalls/bubbles** (notably for load-use hazards where memory data arrives too late for the next instruction's `EX` stage).
- **Branch hazards** (next PC unknown until resolved) are mitigated by stalling, predict-not-taken + flush, dynamic **branch prediction**, or delayed branches.
- **Superscalar** CPUs issue multiple independent instructions per cycle; **superpipelining** cuts stages finer for shorter $T_{\text{clk}}$.

### 3. Memory Hierarchy, Caches, Virtual Memory & TLB

Memory tiers exploit two forms of **locality**: **temporal** (recently accessed data is reused soon, e.g., loop accumulators) and **spatial** (nearby addresses are accessed together, e.g., contiguous rows of a **row-major** NumPy/C array!). Walking a row-major matrix column-by-column destroys spatial locality and triggers cache misses on every read.

- **Caches** group bytes into **blocks**. In a **direct-mapped cache**, each block maps to one slot:
  $$\text{index} = \left\lfloor \frac{\text{byte address}}{\text{bytes per block}} \right\rfloor \bmod (\text{\# blocks in cache}).$$
  Each entry holds a valid bit, a **tag** (upper address bits identifying which memory block is stored), and data (indexed within the block by the **block offset**). **Set-associative** caches allow a block into any of $k$ ways within its indexed set (reducing conflict misses); **fully associative** caches allow placement anywhere. Replacement policies include **Random** and **LRU** (Least Recently Used).
- **Write policies:** **Write-through** updates cache and main memory together (simpler, often buffered); **write-back** updates only the cache and sets a **dirty bit**, flushing to memory only upon eviction (saves memory bandwidth!).
- **Memory stall time:** $T_{\text{exec}} = (\text{CPU cycles} + N_{\text{inst}} \times \text{misses/inst} \times \text{miss penalty}) \times T_{\text{clk}}$.
- **Virtual memory & TLB:** Gives each process an isolated, larger-than-RAM address space divided into **pages**. A per-process **page table** maps virtual page numbers (VPNs) to physical page numbers (PPNs), using write-back + dirty bits; a missing page triggers an expensive **page fault**. Because looking up the page table in RAM on every memory access would double latency, a small, fast **Translation Lookaside Buffer (TLB)** caches recent VPN→PPN translations (flushed or tagged with a process ID on context switches).

### 4. I/O, DMA & Point-to-Point Interconnects

- **Polling** wastes CPU cycles checking status bits; **interrupts** notify the CPU when idle devices need service; **DMA (Direct Memory Access)** transfers whole blocks directly between disk/GPU and RAM while freeing the CPU (interrupting only at start/end). With write-back caches, DMA requires **cache coherency** care (flush dirty lines before DMA read; invalidate stale lines after DMA write).
- Parallel buses suffer from clock skew and crosstalk; modern high-speed links switched to **serial point-to-point** links (e.g., PATA $\to$ **SATA**, PCI $\to$ **PCIe** for GPUs and NVMe drives).

### 5. Parallelism: Flynn's Taxonomy, Coherency & ML Roofline Takeaway

| Class | Meaning | Modern ML Example |
|---|---|---|
| **SISD** | Single instruction, single data | Classic scalar CPU thread |
| **SIMD** | Single instruction, multiple data | CPU AVX-512 vector units; GPU warps/SIMT tensor cores running matrix multiply |
| **MISD** | Multiple instructions, single data | Specialized fault-tolerant avionics |
| **MIMD** | Multiple instructions, multiple data | Multi-core CPUs, multi-GPU nodes, distributed clusters |

- **Shared-memory MIMD:** **UMA/SMP** gives uniform latency to all cores; **NUMA** gives each socket fast local RAM and slower remote RAM. Keeping private L1/L2 caches coherent uses **bus snooping** (practical SMPs favor write-back + **write-invalidate** over write-update) or **directory-based** protocols at larger scale.
- **Network metrics:** **Total bandwidth** $= (\text{\# links}) \times (\text{bandwidth/link})$ (best case); **bisection bandwidth** sums link bandwidth crossing a cut that splits the network in two (worst-case bottleneck for all-reduce gradient sync!).
- **SMT vs multi-core:** **Simultaneous multithreading (SMT)** shares one superscalar core across multiple hardware threads (each with its own registers, PC, and TLB); **multi-core** replicates whole physical cores.
- **ML takeaway (Compute-bound vs Memory-bound):** Dense matrix–matrix multiply ($\mathbf{A}\mathbf{B}$, BLAS-3) performs $O(n^3)$ flops on $O(n^2)$ data — **high arithmetic intensity** that saturates SIMD/GPU cores. Matrix–vector multiply ($\mathbf{A}\mathbf{x}$, BLAS-2) and sparse solvers (Jacobi/CG) do $O(\operatorname{nnz})$ flops on $O(\operatorname{nnz})$ bytes — **memory-bandwidth-bound**, so cache locality and memory bandwidth rule runtime!

---

## `01.Q` CGP Worked Q&A + "Watch Out!" Box

> ### WATCH OUT! — Exam & Implementation Pitfall Box
>
> **#1 Biggest Trap: Squaring the Condition Number in Normal Equations!**
> Solving least squares via the normal equations $\mathbf{A}^H\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^H\mathbf{b}$ forms a matrix whose 2-norm condition number is **squared**:
> $$\kappa_2(\mathbf{A}^H\mathbf{A}) = \frac{\lambda_{\max}(\mathbf{A}^H\mathbf{A})}{\lambda_{\min}(\mathbf{A}^H\mathbf{A})} = \frac{\sigma_{\max}(\mathbf{A})^2}{\sigma_{\min}(\mathbf{A})^2} = \bigl[\kappa_2(\mathbf{A})\bigr]^2.$$
> **Concrete failure (Läuchli matrix in IEEE 754 `float64`, $\varepsilon_{\text{mach}} \approx 2.2\times 10^{-16}$):** Take
> $$\mathbf{A} = \begin{bmatrix} 1 & 1 \\ \varepsilon & 0 \\ 0 & \varepsilon \end{bmatrix} \quad (\varepsilon = 10^{-8}).$$
> Its exact singular values are $\sqrt{2 + \varepsilon^2} \approx 1.414$ and $\varepsilon = 10^{-8}$, so $\kappa_2(\mathbf{A}) \approx 1.41 \times 10^8$ — **still solvable to ~8 digits of accuracy using SVD or QR!** Yet in `float64`, $\varepsilon^2 = 10^{-16} < \varepsilon_{\text{mach}}/2$, so $1 + \varepsilon^2$ rounds **identically to $1$**:
> $$\mathrm{fl}(\mathbf{A}^\top\mathbf{A}) = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} \quad \Longrightarrow \quad \text{rank collapses to } 1 \text{ (completely singular!)}.$$
> **Rule:** Never form $\mathbf{A}^H\mathbf{A}$ (or $\mathbf{X}_c^\top\mathbf{X}_c$ for PCA!) when $\kappa_2(\mathbf{A})$ might be large — use **SVD** (or QR factorization, Ch. 06).
>
> **Six More Classic Traps:**
> 2. **Determinant $\neq$ conditioning:** $\det(0.01\mathbf{I}_{10}) = 10^{-20}$ has $\kappa_2 = 1$, while $\det(\operatorname{diag}(10^4, 10^{-4})) = 1$ has $\kappa_2 = 10^8$.
> 3. **Complex conjugation (`E-P0-12` & `Mathematics_Review.ipynb`):** Always swap indices *and* conjugate: $(\mathbf{A}^H)_{ij} = \overline{A_{ji}}$. Use $\mathbf{x}^H\mathbf{A}\mathbf{x}$ (never $\mathbf{x}^\top\mathbf{A}\mathbf{x}$) in Rayleigh quotients for complex Hermitian matrices.
> 4. **PCA eigenvalues vs singular values (`E-P0-12`):** $\lambda_i(\mathbf{S}) = \frac{\sigma_i^2(\mathbf{X}_c)}{N-1}$, *not* $\sigma_i(\mathbf{X}_c)$, and principal axes are the **right** singular vectors $\mathbf{V}$ of $\mathbf{X}_c$ ($N \times D$).
> 5. **CG requires HPD ($\mathbf{A} \succ \mathbf{0}$):** Applying CG to a non-symmetric or indefinite matrix can divide by zero ($\mathbf{p}_k^H\mathbf{A}\mathbf{p}_k = 0$) or diverge.
> 6. **Chebyshev root formula (`3M1` typo):** Use $t_k = \cos\!\left(\frac{(2k-1)\pi}{2n}\right)$, *not* $\cos\!\left(\frac{(2-k)\pi}{2n}\right)$.
> 7. **Amdahl's serial wall:** If $1 - f$ is unaccelerated, no hardware speedup $s$ can ever beat $1/(1-f)$.

---

### End-of-Chapter Exercises with Fully Worked Answers

#### Q1 *(§01.0 — Hermitian, PSD & Matrix Derivative)*
Let $\mathbf{M} = \begin{bmatrix} 2 & -i \\ i & 2 \end{bmatrix}$ and $f(\mathbf{x}) = \mathbf{x}^\top \begin{bmatrix} 3 & 2 \\ 0 & 1 \end{bmatrix} \mathbf{x} - \begin{bmatrix} 1 \\ 4 \end{bmatrix}^\top \mathbf{x}$ for $\mathbf{x} \in \mathbb{R}^2$.
(a) Determine whether $\mathbf{M}$ is Hermitian and positive definite.
(b) Compute $\nabla_{\mathbf{x}} f(\mathbf{x})$ and find the stationary point.

**Worked Answer:**
(a) $\mathbf{M}^H = \begin{bmatrix} 2 & \bar{i} \\ \overline{-i} & 2 \end{bmatrix} = \begin{bmatrix} 2 & -i \\ i & 2 \end{bmatrix} = \mathbf{M}$, so $\mathbf{M}$ is Hermitian. Its characteristic polynomial is $(2-\lambda)^2 - (-i)(i) = (2-\lambda)^2 - 1 = 0 \implies \lambda_1 = 3, \lambda_2 = 1$. Since both eigenvalues are strictly positive, $\mathbf{M} \succ \mathbf{0}$.
(b) Let $\mathbf{B} = \begin{bmatrix}3&2\\0&1\end{bmatrix}$ (note $\mathbf{B}$ is *not* symmetric!). Using $\nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{B}\mathbf{x}) = (\mathbf{B} + \mathbf{B}^\top)\mathbf{x}$:
$$\nabla_{\mathbf{x}} f(\mathbf{x}) = \left(\begin{bmatrix}3&2\\0&1\end{bmatrix} + \begin{bmatrix}3&0\\2&1\end{bmatrix}\right)\mathbf{x} - \begin{bmatrix}1\\4\end{bmatrix} = \begin{bmatrix}6&2\\2&2\end{bmatrix}\mathbf{x} - \begin{bmatrix}1\\4\end{bmatrix}.$$
Setting $\nabla_{\mathbf{x}} f(\mathbf{x}) = \mathbf{0}$ gives $\mathbf{x}^\star = \frac{1}{8}\begin{bmatrix}2&-2\\-2&6\end{bmatrix}\begin{bmatrix}1\\4\end{bmatrix} = \frac{1}{8}\begin{bmatrix}-6\\22\end{bmatrix} = \begin{bmatrix}-3/4\\11/4\end{bmatrix}$. *(Check:* $f(\mathbf{x}) = 3x_1^2 + 2x_1x_2 + x_2^2 - x_1 - 4x_2 \implies \partial_1 f = 6x_1+2x_2-1$, $\partial_2 f = 2x_1+2x_2-4$.) $\checkmark$

---

#### Q2 *(§01.1 — Matrix Norms & Perturbation Bound)*
For $\mathbf{A} = \begin{bmatrix} 1 & -2 \\ 0 & 4 \end{bmatrix}$:
(a) Compute $\|\mathbf{A}\|_1$, $\|\mathbf{A}\|_\infty$, and $\|\mathbf{A}\|_F$.
(b) If $\mathbf{A}\mathbf{x} = \mathbf{b}$ and $\kappa_2(\mathbf{A}) \approx 5.05$, give an upper bound on the relative solution error $\frac{\|\delta\mathbf{x}\|_2}{\|\mathbf{x}\|_2}$ when $\mathbf{b}$ suffers a $0.5\%$ relative measurement error. Also show that the exact $\kappa_2(\mathbf{A})$ is $\sqrt{\frac{21 + \sqrt{377}}{21 - \sqrt{377}}} \approx 5.052$.

**Worked Answer:**
(a) Column sums: $|1|+|0|=1$, $|-2|+|4|=6 \implies \|\mathbf{A}\|_1 = 6$. Row sums: $|1|+|-2|=3$, $|0|+|4|=4 \implies \|\mathbf{A}\|_\infty = 4$. Frobenius: $\|\mathbf{A}\|_F = \sqrt{1^2+(-2)^2+0^2+4^2} = \sqrt{21} \approx 4.583$.
(b) $\mathbf{A}^\top\mathbf{A} = \begin{bmatrix}1&-2\\-2&20\end{bmatrix}$ has $\operatorname{tr}=21$, $\det=16$, so $\lambda_{1,2} = \frac{21 \pm \sqrt{21^2 - 64}}{2} = \frac{21 \pm \sqrt{377}}{2}$. Thus
$$\kappa_2(\mathbf{A}) = \sqrt{\frac{\lambda_1}{\lambda_2}} = \sqrt{\frac{21 + \sqrt{377}}{21 - \sqrt{377}}} \approx 5.052.$$
By Perturbation Bound 1, $\frac{\|\delta\mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \kappa_2(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|_2}{\|\mathbf{b}\|_2} \approx 5.052 \times 0.5\% \approx 2.53\%$. $\checkmark$

---

#### Q3 *(§01.2 — Chebyshev Nodes & Rayleigh Quotient)*
(a) Compute all four roots of the Chebyshev polynomial $T_4(x) = 8x^4 - 8x^2 + 1$ and verify $T_4(t_1) = 0$.
(b) Given $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ and approximate eigenvector $\mathbf{x} = \begin{bmatrix} 1 \\ 0.9 \end{bmatrix}$, compute $R(\mathbf{A}, \mathbf{x})$ and compare it to the true largest eigenvalue $\lambda_1 = 3$.

**Worked Answer:**
(a) Using $t_k = \cos\!\left(\frac{(2k-1)\pi}{8}\right)$ for $k=1,2,3,4$:
$$t_1 = \cos(\pi/8) \approx 0.9239, \quad t_2 = \cos(3\pi/8) \approx 0.3827, \quad t_3 = \cos(5\pi/8) \approx -0.3827, \quad t_4 = \cos(7\pi/8) \approx -0.9239.$$
Check $t_1$: $\cos^2(\pi/8) = \frac{1 + \cos(\pi/4)}{2} = \frac{2 + \sqrt{2}}{4}$, $\cos^4(\pi/8) = \frac{6 + 4\sqrt{2}}{16}$. Then $T_4(t_1) = 8\cdot\frac{6+4\sqrt{2}}{16} - 8\cdot\frac{2+\sqrt{2}}{4} + 1 = (3 + 2\sqrt{2}) - (4 + 2\sqrt{2}) + 1 = 0$. $\checkmark$
(b) $\mathbf{A}\mathbf{x} = \begin{bmatrix} 2.9 \\ 2.8 \end{bmatrix}$, $\mathbf{x}^\top\mathbf{A}\mathbf{x} = 2.9 + 2.52 = 5.42$, $\mathbf{x}^\top\mathbf{x} = 1 + 0.81 = 1.81$. Thus
$$R(\mathbf{A}, \mathbf{x}) = \frac{5.42}{1.81} \approx 2.9945.$$
Notice the direction error from $\begin{bmatrix}1\\1\end{bmatrix}$ is $\sim 5\%$, yet the eigenvalue error is $\frac{|2.9945-3|}{3} \approx 0.18\%$ — classic $O(\epsilon^2)$ Rayleigh accuracy! $\checkmark$

---

#### Q4 *(§01.3 — Stationary Spectral Radius & CG Bound)*
(a) Suppose $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$. Compute the spectral radii of the Jacobi and Gauss–Seidel iteration matrices. Does each converge?
(b) For an SPD matrix with $\kappa_2(\mathbf{A}) = 100$, use the Chebyshev CG error bound to estimate how many iterations $k$ guarantee $\frac{\|\mathbf{e}_k\|_{\mathbf{A}}}{\|\mathbf{e}_0\|_{\mathbf{A}}} \le 10^{-4}$.

**Worked Answer:**
(a) **Jacobi:** $\mathbf{N} = 2\mathbf{I}_2$, $\mathbf{P} = \begin{bmatrix}0&-1\\-1&0\end{bmatrix}$, $\mathbf{G}_J = \begin{bmatrix}0&-1/2\\-1/2&0\end{bmatrix}$, eigenvalues $\pm 1/2 \implies \rho(\mathbf{G}_J) = 0.5 < 1$ (converges).
**Gauss–Seidel:** $\mathbf{N} = \begin{bmatrix}2&0\\1&2\end{bmatrix}$, $\mathbf{P} = \begin{bmatrix}0&-1\\0&0\end{bmatrix}$, $\mathbf{G}_{GS} = \begin{bmatrix}0&-1/2\\0&1/4\end{bmatrix}$, eigenvalues $0, 1/4 \implies \rho(\mathbf{G}_{GS}) = 0.25 < 1$ (converges twice as fast).
(b) Here $\sqrt{\kappa_2} = 10$, so $\frac{\sqrt{\kappa_2}-1}{\sqrt{\kappa_2}+1} = \frac{9}{11}$. We need
$$2\left(\frac{9}{11}\right)^k \le 10^{-4} \iff \left(\frac{11}{9}\right)^k \ge 2\times 10^4 \iff k \ge \frac{\ln(2\times 10^4)}{\ln(11/9)} = \frac{9.9035}{0.2007} \approx 49.35.$$
So $k = 50$ iterations guarantee at least a $10^{-4}$ reduction in the $\mathbf{A}$-norm error (even if $n = 10^6$!). $\checkmark$

---

#### Q5 *(§01.4 — Minimum-Norm Least Squares)*
Find the general least-squares solution family and the unique minimum-$\ell_2$-norm solution to $\mathbf{A}\mathbf{x} \approx \mathbf{b}$ where $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$ and $\mathbf{b} = \begin{bmatrix} 5 \\ 0 \end{bmatrix}$.

**Worked Answer:**
Write the rank-1 matrix as $\mathbf{A} = \begin{bmatrix}1\\2\end{bmatrix}\begin{bmatrix}1&2\end{bmatrix}$, so $\sigma_1 = \sqrt{5}\cdot\sqrt{5} = 5$, $\sigma_2 = 0$, $\mathbf{u}_1 = \frac{1}{\sqrt{5}}\begin{bmatrix}1\\2\end{bmatrix}$, $\mathbf{v}_1 = \frac{1}{\sqrt{5}}\begin{bmatrix}1\\2\end{bmatrix}$, and nullspace vector $\mathbf{v}_2 = \frac{1}{\sqrt{5}}\begin{bmatrix}-2\\1\end{bmatrix}$.
Compute $\mathbf{u}_1^\top\mathbf{b} = \frac{5 + 0}{\sqrt{5}} = \sqrt{5}$. Then:
$$\hat{\mathbf{x}}_{\min} = \mathbf{v}_1 \sigma_1^{-1} (\mathbf{u}_1^\top\mathbf{b}) = \frac{1}{\sqrt{5}}\begin{bmatrix}1\\2\end{bmatrix} \cdot \frac{1}{5} \cdot \sqrt{5} = \begin{bmatrix}0.2\\0.4\end{bmatrix}.$$
General LS family: $\hat{\mathbf{x}} = \begin{bmatrix}0.2\\0.4\end{bmatrix} + c\begin{bmatrix}-2\\1\end{bmatrix}$ ($c \in \mathbb{R}$). Minimum norm: $\|\hat{\mathbf{x}}_{\min}\|_2 = \sqrt{0.04 + 0.16} = \frac{1}{\sqrt{5}} \approx 0.4472$. *(Check residual:* $\mathbf{A}\hat{\mathbf{x}}_{\min} - \mathbf{b} = \begin{bmatrix}1\\2\end{bmatrix} - \begin{bmatrix}5\\0\end{bmatrix} = \begin{bmatrix}-4\\2\end{bmatrix}$, orthogonal to $\mathbf{u}_1$!) $\checkmark$

---

#### Q6 *(§01.4 — Leibniz's Integral Rule)*
Compute $\frac{\mathrm{d}}{\mathrm{d}x}\int_x^{x^3} e^{-xt}\,\mathrm{d}t$ for $x > 0$ using Leibniz's rule.

**Worked Answer:**
With $a(x) = x$, $b(x) = x^3$, and $f(x, t) = e^{-xt}$ (so $\frac{\partial f}{\partial x} = -te^{-xt}$):
$$\frac{\mathrm{d}}{\mathrm{d}x}\int_x^{x^3} e^{-xt}\,\mathrm{d}t = e^{-x^4}(3x^2) - e^{-x^2}(1) - \int_x^{x^3} t e^{-xt}\,\mathrm{d}t.$$
By integration by parts, $\int_x^{x^3} t e^{-xt}\,\mathrm{d}t = \left[-\frac{t}{x}e^{-xt} - \frac{1}{x^2}e^{-xt}\right]_x^{x^3} = \left(1 + \frac{1}{x^2}\right)e^{-x^2} - \left(x^2 + \frac{1}{x^2}\right)e^{-x^4}$. Substituting back gives
$$\frac{\mathrm{d}}{\mathrm{d}x}\int_x^{x^3} e^{-xt}\,\mathrm{d}t = \left(4x^2 + \frac{1}{x^2}\right)e^{-x^4} - \left(2 + \frac{1}{x^2}\right)e^{-x^2}.$$
*(Direct check:* $F(x) = \frac{e^{-x^2} - e^{-x^4}}{x} \implies F'(x) = \frac{(-2xe^{-x^2}+4x^3e^{-x^4})x - (e^{-x^2}-e^{-x^4})}{x^2} = (4x^2+x^{-2})e^{-x^4} - (2+x^{-2})e^{-x^2}$. Exact match!) $\checkmark$

---

#### Q7 *(§01.5 — Amdahl's Law & Direct-Mapped Cache)*
(a) In a distributed ML training job, $75\%$ of runtime is parallelizable matrix math and $25\%$ is serial gradient synchronization. What is the speedup when using $s = 15$ GPUs (ideal linear scaling on the parallel part), and what is the maximum possible speedup as $s \to \infty$?
(b) A direct-mapped cache holds $1{,}024$ blocks, with $64$ bytes per block and $32$-bit byte addresses. Compute the bit widths of the block offset, cache index, and tag, and find the cache index of byte address `0x000010A0` ($4{,}256$).

**Worked Answer:**
(a) By Amdahl's law ($f = 0.75, 1-f = 0.25, s = 15$):
$$S_{\text{total}} = \frac{1}{0.25 + 0.75/15} = \frac{1}{0.25 + 0.05} = \frac{1}{0.30} = \frac{10}{3} \approx 3.33\times.$$
Maximum speedup as $s \to \infty$: $\frac{1}{1 - f} = \frac{1}{0.25} = 4.0\times$.
(b) Block offset bits $= \log_2(64) = 6$; index bits $= \log_2(1{,}024) = 10$; tag bits $= 32 - 10 - 6 = 16$.
For byte address $4{,}256$: block address $= \lfloor 4{,}256 / 64 \rfloor = 66$ (remainder $32$, the byte offset within the block). Cache index $= 66 \bmod 1{,}024 = 66$. $\checkmark$
