# Chapter 16 — Classical & Projective Computer Vision

> **Module:** `M16` (Part IV — Deep Learning, CV & NLP) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 4.0 h | **Companion Labs:** `L20` (*RGB MoG Apple Segmentation & ROC/AUC*) & `L21` (*DLT Homographies, Panorama, Planar AR Pose & Condensation Tracking*)

### Prerequisites
- **Chapter 01 (`M01`):** full/reduced SVD, Rayleigh quotient $\lambda_{\min} \le \frac{\mathbf{v}^\top\mathbf{A}\mathbf{v}}{\mathbf{v}^\top\mathbf{v}} \le \lambda_{\max}$, QR factorization, and linear least squares.
- **Chapter 04 (`M04`):** 2D discrete/continuous convolution, separable filtering, and Fourier low-pass / band-pass views of Gaussian kernels.
- **Chapter 08 (`M08`):** multivariate Gaussian mixture models (GMMs), EM updates, and Free-Energy monotonicity.
- **Chapter 10 (`M10`):** recursive Bayesian filtering (Chapman–Kolmogorov prediction + Bayes update) and discrete state-space models.
- **Chapter 13 (`M13`):** sequential Monte Carlo (bootstrap particle filter), importance weighting, effective sample size (ESS), and inverse-CDF / systematic resampling.
- Everything additional — projective spaces $\mathbb{P}^2/\mathbb{P}^3$, skew-symmetric cross-product matrices $[\mathbf{t}]_\times$, orthogonal Procrustes projection onto $SO(3)$, Harris/SIFT/DoG scale space, RQ-via-QR camera decomposition, epipolar/fundamental/essential geometry, metric SVD reconstruction with 4-way cheirality, bundle adjustment, and Condensation visual tracking — is introduced self-contained in **§16.0** and derived step by step in **§16.1–§16.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Operate fluently in projective spaces $\mathbb{P}^2/\mathbb{P}^3$, apply the skew-symmetric cofactor identity $[\mathbf{M}\mathbf{t}]_\times = (\det\mathbf{M})\mathbf{M}^{-\top}[\mathbf{t}]_\times\mathbf{M}^{-1}$, solve homogeneous systems $\mathbf{A}\mathbf{h}=\mathbf{0}$ via SVD nullspace, and project noisy frames onto $SO(3)$ with the correct last-column reflection guard.
2. Derive separable Gaussian filtering, truncation bounds, Canny/Marr–Hildreth edge operators, the Harris–Stephens structure tensor and eigenvalue-ratio threshold, LoG blob scale selection, the DoG heat-equation approximation, and the 128-D SIFT descriptor pipeline with Lowe's ratio test.
3. Formulate the full pinhole camera model $\tilde{\mathbf{x}} = \mathbf{K}[\mathbf{R}\mid\mathbf{t}]\tilde{\mathbf{X}}$, radial distortion, planar homographies, conic projection $\mathbf{C}' = \mathbf{H}^{-\top}\mathbf{C}\mathbf{H}^{-1}$, Hartley-normalized DLT calibration, RQ-via-QR decomposition, planar extrinsic pose recovery (`estimatePlanePose`), pure-rotation RANSAC mosaicing, and the projective cross-ratio invariance proof.
4. Derive the Essential matrix $\mathbf{E} = [\mathbf{t}]_\times\mathbf{R}$ and Fundamental matrix $\mathbf{F} = \mathbf{K}'^{-\top}\mathbf{E}\mathbf{K}^{-1}$, execute the normalized 8-point algorithm with rank-2 SVD projection, prove the 4-way SVD metric reconstruction with linear DLT triangulation and cheirality disambiguation, formulate bundle adjustment, and derive projective and affine stereo factorizations.
5. Build generative RGB Mixture-of-Gaussians pixel classifiers with log-sum-exp posteriors and sorted-FPR ROC–AUC evaluation, and implement a 2D/4D **Condensation** particle filter coupled to planar AR pose estimation.
6. Complete **Companion Labs `L20` and `L21`**, resolving every upstream bug and deprecated API flagged in `02_NOTATION_AND_ANNOTATIONS.md`.

---

## `16.0` Prerequisite Bridge: Homogeneous $\mathbb{P}^2/\mathbb{P}^3$, Skew-Symmetric Cross Products & $SO(3)$ Procrustes

### Unified Notation Bridge (Including Prince `comp0137` Inversion)

`M16` synthesizes Cambridge `MLMI/4F12`, `Part-IIB-Notes/4F12.tex`, and UCL `comp0137` (Simon Prince, *Computer Vision: Models, Learning, and Inference*). This chapter enforces `02_NOTATION_AND_ANNOTATIONS.md` strictly:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Vectors & matrices | Bold lowercase column vectors $\mathbf{x}, \mathbf{t}, \mathbf{h}, \mathbf{p}$; bold uppercase matrices $\mathbf{A}, \mathbf{K}, \mathbf{R}, \mathbf{H}, \mathbf{E}, \mathbf{F}, \mathbf{P}$; transpose $\top$ | `MLMI/4F12`: upright `\text{A}, \text{E}, \text{F}`, `^T`; `4F12.tex`: `\mathrm{R}, \mathbf{T}, \mathrm{H}, \mathrm{C}` |
| Homogeneous pixel vs. metric image plane | Pixel: $\mathbf{x}_{\mathrm{px}} = (u, v)^\top$, homogeneous $\tilde{\mathbf{x}} = (su, sv, s)^\top$; metric camera plane: $\mathbf{x}_c = (x, y)^\top$; normalized ray: $\mathbf{p} = (x/f, y/f, 1)^\top = \mathbf{K}^{-1}\tilde{\mathbf{x}}$ | `MLMI/4F12` & `4F12.tex`: $\tilde{\mathbf{w}} = (su, sv, s)^\top$ for pixel coords, $\mathbf{p} = (x, y, f)^\top$ for ray |
| 3D world & camera points | World $\mathbf{X} = (X, Y, Z)^\top$, $\tilde{\mathbf{X}} = (\lambda X, \lambda Y, \lambda Z, \lambda)^\top$; camera frame $\mathbf{X}_c = \mathbf{R}\mathbf{X} + \mathbf{t}$ | `4F12.tex`: $\mathbf{X}_c = \mathrm{R}\mathbf{X} + \mathbf{T}$ |
| Probability & density | $P(A)$ (event/discrete), $p(\mathbf{x})$ (PDF), $\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu},\boldsymbol{\Sigma})$ | `comp0137` (Prince): $\Pr(\cdot)$ |
| **Prince (`comp0137`) inversion** | Observed data/pixel **$\mathbf{x}_n$** (or image $I$); class label **$y_n \in \{0,1\}$**; latent temporal state **$\mathbf{z}_t$**; parameters **$\boldsymbol{\theta}$** | Prince uses **$\mathbf{x}$** = image, **$w$** = world state/label, **$\boldsymbol{\phi}$** = parameters |
| Camera extrinsics & norms | $\mathbf{R} \in SO(3)$ ($\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3$, $\det\mathbf{R}=+1$), $\mathbf{t} \in \mathbb{R}^3$; Euclidean norm $\|\cdot\|_2$, Frobenius $\|\cdot\|_F$ | `4F12.tex`: `|\nabla S|` for gradient magnitude (reserved here for scalars/determinants) |

> **Side-Note — Translating Prince (`comp0137`):** Whenever you cross-check `comp0137` slides (`07`, `14`–`17`, `19`) or starter notebooks against this chapter, mentally apply the dictionary $\Pr \to P/p$, $w \to y$ (in classification) or $\mathbf{z}_t$ (in Condensation tracking), $\boldsymbol{\phi} \to \boldsymbol{\theta}$, and $\mathbf{x} \to \mathbf{x}_n$ (observed RGB pixel) or $\mathbf{x}_t$ (frame observation). Inside projective geometry sections (§16.2–§16.3), $\mathbf{x}_c$ denotes the 2D image point and $\tilde{\mathbf{x}} = \mathbf{K}[\mathbf{R}\mid\mathbf{t}]\tilde{\mathbf{X}}$ denotes its homogeneous pixel coordinate.

### 1. Projective Spaces $\mathbb{P}^2$ and $\mathbb{P}^3$

In Euclidean space $\mathbb{R}^2$, perspective division $x = f X_c / Z_c$ is nonlinear and parallel lines never intersect. Embedding $\mathbb{R}^d$ into **projective space** $\mathbb{P}^d = (\mathbb{R}^{d+1} \setminus \{\mathbf{0}\}) / \sim$ restores linearity:
- **Equivalence relation:** Two nonzero vectors $\tilde{\mathbf{x}}_1, \tilde{\mathbf{x}}_2 \in \mathbb{R}^{d+1}\setminus\{\mathbf{0}\}$ represent the *same* projective point, written $\tilde{\mathbf{x}}_1 \sim \tilde{\mathbf{x}}_2$ (or $\tilde{\mathbf{x}}_1 = \lambda\tilde{\mathbf{x}}_2$), iff $\exists\,\lambda \in \mathbb{R}\setminus\{0\}$ such that $\tilde{\mathbf{x}}_1 = \lambda\tilde{\mathbf{x}}_2$. The zero vector $\mathbf{0}$ is undefined in $\mathbb{P}^d$.
- **Cartesian $\leftrightarrow$ Homogeneous conversions:**
  $$\mathbb{R}^2 \to \mathbb{P}^2:\ \begin{bmatrix} x \\ y \end{bmatrix} \mapsto \tilde{\mathbf{x}} = \begin{bmatrix} sx \\ sy \\ s \end{bmatrix}\ (s\neq 0), \qquad \mathbb{P}^2 \to \mathbb{R}^2:\ \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} \mapsto \begin{bmatrix} x_1/x_3 \\ x_2/x_3 \end{bmatrix}\ (x_3\neq 0),$$
  $$\mathbb{R}^3 \to \mathbb{P}^3:\ \begin{bmatrix} X \\ Y \\ Z \end{bmatrix} \mapsto \tilde{\mathbf{X}} = \begin{bmatrix} \lambda X \\ \lambda Y \\ \lambda Z \\ \lambda \end{bmatrix}\ (\lambda\neq 0), \qquad \mathbb{P}^3 \to \mathbb{R}^3:\ \begin{bmatrix} X_1 \\ X_2 \\ X_3 \\ X_4 \end{bmatrix} \mapsto \begin{bmatrix} X_1/X_4 \\ X_2/X_4 \\ X_3/X_4 \end{bmatrix}\ (X_4\neq 0).$$
- **Ideal points (points at infinity):** Vectors with last coordinate $x_3 = 0$ (in $\mathbb{P}^2$) or $X_4 = 0$ (in $\mathbb{P}^3$) represent directions rather than finite points. All ideal points in $\mathbb{P}^2$ lie on the **line at infinity** $\tilde{\mathbf{l}}_\infty = (0, 0, 1)^\top$; all ideal points in $\mathbb{P}^3$ lie on the **plane at infinity** $\tilde{\boldsymbol{\pi}}_\infty = (0, 0, 0, 1)^\top$.
- **Lines and point–line duality in $\mathbb{P}^2$:** A line $ax + by + c = 0$ is represented by the homogeneous vector $\tilde{\mathbf{l}} = (a, b, c)^\top \in \mathbb{P}^2$ via the incidence equation $\tilde{\mathbf{l}}^\top \tilde{\mathbf{x}} = 0$.
  - The unique line joining two distinct points $\tilde{\mathbf{x}}_1, \tilde{\mathbf{x}}_2 \in \mathbb{P}^2$ is $\tilde{\mathbf{l}} = \tilde{\mathbf{x}}_1 \times \tilde{\mathbf{x}}_2$ (since $\tilde{\mathbf{x}}_i^\top(\tilde{\mathbf{x}}_1 \times \tilde{\mathbf{x}}_2) = 0$).
  - By exact duality, the intersection of two distinct lines $\tilde{\mathbf{l}}_1, \tilde{\mathbf{l}}_2 \in \mathbb{P}^2$ is $\tilde{\mathbf{x}} = \tilde{\mathbf{l}}_1 \times \tilde{\mathbf{l}}_2$. Parallel lines share normal $(a, b)^\top$ and intersect at the ideal point $(-b, a, 0)^\top$.
- **Transformation of lines under a homography:** If points transform as $\tilde{\mathbf{x}}' \sim \mathbf{H}\tilde{\mathbf{x}}$ with invertible $\mathbf{H} \in \mathbb{R}^{3\times 3}$, then point–line incidence is preserved iff
  $$0 = \tilde{\mathbf{l}}^\top \tilde{\mathbf{x}} = \tilde{\mathbf{l}}^\top \mathbf{H}^{-1}\tilde{\mathbf{x}}' = (\mathbf{H}^{-\top}\tilde{\mathbf{l}})^\top \tilde{\mathbf{x}}' \implies \tilde{\mathbf{l}}' \sim \mathbf{H}^{-\top}\tilde{\mathbf{l}}.$$
  Thus points transform **covariantly** ($\mathbf{H}$), while lines transform **contravariantly** ($\mathbf{H}^{-\top}$).

### 2. Skew-Symmetric Cross-Product Matrix $[\mathbf{t}]_\times$

For any $\mathbf{t} = (t_x, t_y, t_z)^\top \in \mathbb{R}^3$, define the linear operator
$$[\mathbf{t}]_\times \triangleq \begin{bmatrix} 0 & -t_z & t_y \\ t_z & 0 & -t_x \\ -t_y & t_x & 0 \end{bmatrix}, \qquad \text{so that } [\mathbf{t}]_\times \mathbf{v} = \mathbf{t} \times \mathbf{v} \quad \forall\,\mathbf{v}\in\mathbb{R}^3.$$

Four algebraic identities drive all of §16.3:
1. **Skew-symmetry:** $[\mathbf{t}]_\times^\top = -[\mathbf{t}]_\times$. Hence $\mathbf{v}^\top[\mathbf{t}]_\times\mathbf{v} = 0$ for every $\mathbf{v}\in\mathbb{R}^3$.
2. **Rank & nullspace:** For $\mathbf{t} \neq \mathbf{0}$, $[\mathbf{t}]_\times$ has **rank 2** and 1D nullspace $\ker([\mathbf{t}]_\times) = \operatorname{span}\{\mathbf{t}\}$ (since $\mathbf{t}\times\mathbf{v} = \mathbf{0} \iff \mathbf{v}\parallel\mathbf{t}$). Its singular values are $(\|\mathbf{t}\|_2, \|\mathbf{t}\|_2, 0)$.
3. **Square identity:** By the BAC–CAB rule $\mathbf{t}\times(\mathbf{t}\times\mathbf{v}) = (\mathbf{t}^\top\mathbf{v})\mathbf{t} - \|\mathbf{t}\|_2^2\mathbf{v}$,
   $$[\mathbf{t}]_\times^2 = \mathbf{t}\mathbf{t}^\top - \|\mathbf{t}\|_2^2\mathbf{I}_3.$$
4. **Cofactor (linear-map) identity:** For any invertible $\mathbf{M} \in \mathbb{R}^{3\times 3}$ and any $\mathbf{a}, \mathbf{b}, \mathbf{c} \in \mathbb{R}^3$,
   $$(\mathbf{M}\mathbf{c})^\top\bigl((\mathbf{M}\mathbf{a})\times(\mathbf{M}\mathbf{b})\bigr) = \det(\mathbf{M})\det[\mathbf{c}\ \mathbf{a}\ \mathbf{b}] = \det(\mathbf{M})\,\mathbf{c}^\top(\mathbf{a}\times\mathbf{b}) = (\mathbf{M}\mathbf{c})^\top\bigl(\det(\mathbf{M})\,\mathbf{M}^{-\top}(\mathbf{a}\times\mathbf{b})\bigr).$$
   Since $\mathbf{M}$ is surjective, $(\mathbf{M}\mathbf{a})\times(\mathbf{M}\mathbf{b}) = \det(\mathbf{M})\,\mathbf{M}^{-\top}(\mathbf{a}\times\mathbf{b})$. Substituting $\mathbf{a}=\mathbf{t}$ and $\mathbf{b}=\mathbf{M}^{-1}\mathbf{v}$ yields:
   $$[\mathbf{M}\mathbf{t}]_\times = \det(\mathbf{M})\,\mathbf{M}^{-\top}[\mathbf{t}]_\times\mathbf{M}^{-1}, \qquad \text{or equivalently} \qquad \mathbf{M}^{-\top}[\mathbf{t}]_\times = \det(\mathbf{M})^{-1}\,[\mathbf{M}\mathbf{t}]_\times\mathbf{M}.$$
   In particular, for any proper rotation $\mathbf{R}\in SO(3)$ ($\det\mathbf{R}=1$, $\mathbf{R}^{-\top}=\mathbf{R}$), $[\mathbf{R}\mathbf{t}]_\times = \mathbf{R}[\mathbf{t}]_\times\mathbf{R}^\top$.

### 3. SVD Nullspace Solver & Orthogonal Procrustes Projection onto $SO(3)$

**Homogeneous least squares (`solveAXEqualsZero`):** Many geometric estimation problems reduce to finding a nonzero parameter vector $\mathbf{h} \in \mathbb{R}^n$ solving $\mathbf{A}\mathbf{h} = \mathbf{0}$ for $\mathbf{A}\in\mathbb{R}^{m\times n}$ ($m \ge n-1$). Because scale is arbitrary, we impose $\|\mathbf{h}\|_2 = 1$ and minimize the Rayleigh quotient:
$$\hat{\mathbf{h}} = \arg\min_{\|\mathbf{h}\|_2 = 1} \|\mathbf{A}\mathbf{h}\|_2^2 = \arg\min_{\|\mathbf{h}\|_2 = 1} \frac{\mathbf{h}^\top (\mathbf{A}^\top\mathbf{A})\mathbf{h}}{\mathbf{h}^\top\mathbf{h}}.$$
Writing the SVD $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ with singular values $\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_n \ge 0$, substituting $\mathbf{y} = \mathbf{V}^\top\mathbf{h}$ ($\|\mathbf{y}\|_2 = 1$) gives $\|\mathbf{A}\mathbf{h}\|_2^2 = \sum_{j=1}^n \sigma_j^2 y_j^2 \ge \sigma_n^2$, attained at $\mathbf{y} = \mathbf{e}_n$, i.e., **$\hat{\mathbf{h}} = \mathbf{v}_n$** (the last column of $\mathbf{V}$, equivalently the last row of $\mathbf{V}^\top$ returned by `np.linalg.svd`).

**Orthogonal Procrustes projection onto $V_2(\mathbb{R}^3)$ and $SO(3)$:** Given a noisy $3\times 2$ matrix $\mathbf{M}_{1:2} \in \mathbb{R}^{3\times 2}$ with thin SVD $\mathbf{M}_{1:2} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ ($\mathbf{U}\in\mathbb{R}^{3\times 2}$, $\mathbf{V}\in\mathbb{R}^{2\times 2}$), we seek the closest orthonormal $3\times 2$ frame $\mathbf{R}_{1:2}^\top\mathbf{R}_{1:2} = \mathbf{I}_2$ in Frobenius norm:
$$\|\mathbf{M}_{1:2} - \mathbf{R}_{1:2}\|_F^2 = \|\mathbf{M}_{1:2}\|_F^2 + 2 - 2\operatorname{tr}(\mathbf{R}_{1:2}^\top\mathbf{M}_{1:2}).$$
Maximizing $\operatorname{tr}(\mathbf{R}_{1:2}^\top\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top) = \operatorname{tr}(\mathbf{V}^\top\mathbf{R}_{1:2}^\top\mathbf{U}\boldsymbol{\Sigma}) = \sum_{j=1}^2 \sigma_j (\mathbf{V}^\top\mathbf{R}_{1:2}^\top\mathbf{U})_{jj}$ over contractions $(\mathbf{V}^\top\mathbf{R}_{1:2}^\top\mathbf{U})_{jj} \le 1$ is uniquely maximized when $\mathbf{U}^\top\mathbf{R}_{1:2}\mathbf{V} = \mathbf{I}_2$, giving:
$$\mathbf{R}_{1:2} = \mathbf{U}\mathbf{V}^\top = \mathbf{U}_{\mathrm{full}}\mathbf{I}_{3\times 2}\mathbf{V}^\top.$$
Completing $\mathbf{r}_3 = \mathbf{r}_1 \times \mathbf{r}_2$ automatically yields $\mathbf{R} = [\mathbf{r}_1\ \mathbf{r}_2\ \mathbf{r}_3] \in SO(3)$ with $\det\mathbf{R} = \mathbf{r}_3^\top(\mathbf{r}_1\times\mathbf{r}_2) = \|\mathbf{r}_3\|_2^2 = +1$ (for exact rank-2 orthonormal columns).

For a noisy square $3\times 3$ matrix $\mathbf{M} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, $\mathbf{R}_0 = \mathbf{U}\mathbf{V}^\top \in O(3)$ may be an improper rotation (reflection) with $\det(\mathbf{U}\mathbf{V}^\top) = -1$. The closest proper rotation in $SO(3)$ in Frobenius norm flips the sign of the **last** singular component (corresponding to the smallest singular value $\sigma_3$, incurring the minimum penalty $2\sigma_3$):
$$\mathbf{R} = \mathbf{U}\,\operatorname{diag}\!\bigl(1,\, 1,\, \det(\mathbf{U}\mathbf{V}^\top)\bigr)\,\mathbf{V}^\top \in SO(3).$$
When flipping a column of an already-formed $\mathbf{R}_0$ with $\mathbf{r}_3 = \mathbf{r}_1\times\mathbf{r}_2$ (as in `estimatePlanePose`), flipping the **last column** `R[:, -1] *= -1` changes $\det\mathbf{R}$ from $-1$ to $+1$ while preserving the two data-fitted columns $\mathbf{r}_1, \mathbf{r}_2$. Flipping the middle column `R[:, -2] *= -1` (the `comp0137` bug `E-P0-27`) corrupts $\mathbf{r}_2$ and turns a reflection check into a $180^\circ$ rotation about $\mathbf{r}_1$!

---

### Worked Example 16.1 — Projective Intersection, Cofactor Identity & $SO(3)$ Procrustes

1. **Vanishing point of parallel lines:** Consider the two parallel lines in $\mathbb{R}^2$, $y = 0.5x$ (joining $(0,0)$ and $(4,2)$) and $y = 0.5x + 3$ (joining $(0,3)$ and $(4,5)$):
   $$\tilde{\mathbf{l}}_1 = \begin{bmatrix}0\\0\\1\end{bmatrix} \times \begin{bmatrix}4\\2\\1\end{bmatrix} = \begin{bmatrix}-2\\4\\0\end{bmatrix}, \qquad \tilde{\mathbf{l}}_2 = \begin{bmatrix}0\\3\\1\end{bmatrix} \times \begin{bmatrix}4\\5\\1\end{bmatrix} = \begin{bmatrix}-2\\4\\-12\end{bmatrix}.$$
   Their projective intersection is:
   $$\tilde{\mathbf{x}}_{\mathrm{vp}} = \tilde{\mathbf{l}}_1 \times \tilde{\mathbf{l}}_2 = \begin{bmatrix}-48\\-24\\0\end{bmatrix} \sim \begin{bmatrix}2\\1\\0\end{bmatrix},$$
   an ideal point ($s = 0$) pointing along the shared direction $(2, 1)^\top$ (slope $0.5$).

2. **Cofactor identity check:** Let $\mathbf{t} = (2, -1, 3)^\top$ and $\mathbf{M} = \begin{bmatrix}2 & 1 & 0\\ 0 & 3 & 1\\ 1 & 0 & 2\end{bmatrix}$ ($\det\mathbf{M} = 13$). Direct evaluation of $[\mathbf{M}\mathbf{t}]_\times$ and $\det(\mathbf{M})\,\mathbf{M}^{-\top}[\mathbf{t}]_\times\mathbf{M}^{-1}$ agrees to Frobenius error $5.20 \times 10^{-16}$ (pure float64 roundoff).

3. **Procrustes projection & reflection guard:** For the noisy $3\times 2$ matrix $\mathbf{H}_{1:2} = \begin{bmatrix}0.92 & -0.35\\ 0.38 & 0.90\\ 0.05 & -0.10\end{bmatrix}$, SVD yields singular values $\sigma_1 = 0.998698$, $\sigma_2 = 0.968711$. Setting $\mathbf{R}_{1:2} = \mathbf{U}\mathbf{V}^\top$ and $\mathbf{r}_3 = \mathbf{r}_1 \times \mathbf{r}_2$ produces:
   $$\mathbf{R} = \begin{bmatrix} 0.925938 & -0.367801 & -0.085793 \\ 0.374221 & 0.924137 & 0.077007 \\ 0.050961 & -0.103409 & 0.993333 \end{bmatrix}, \qquad \det(\mathbf{R}) = +1.000000,\ \|\mathbf{R}^\top\mathbf{R}-\mathbf{I}_3\|_F < 10^{-12}.$$
   By contrast, on the reflection $\mathbf{M}_{\mathrm{ref}} = \operatorname{diag}(1, 1, -1)$ ($\det = -1$):
   - Correct last-column flip `R[:, -1] *= -1` returns $\operatorname{diag}(1, 1, 1)$ ($\det = +1$, preserving $\mathbf{r}_1, \mathbf{r}_2$).
   - Buggy middle-column flip `R[:, -2] *= -1` (`E-P0-27`) returns $\operatorname{diag}(1, -1, -1)$ ($\det = +1$, destroying both $\mathbf{r}_2$ and $\mathbf{r}_3$!).

---

## `16.1` Local Features: Canny/LoG, Harris Structure Tensor (Rayleigh Quotient), Scale Space/DoG & SIFT

### 1. The 3R's & Local Feature Taxonomy

Classical computer vision addresses the **3R's** (`MLMI/4F12/01`): **Registration** (aligning views/models), **Recognition** (classifying objects/scenes), and **Reconstruction** (recovering 3D geometry from 2D images). Local feature extraction compresses raw pixel arrays into compact, repeatable, generic descriptors while discarding redundant appearance. Four local intensity primitives partition an image:
- **Featureless region:** smooth intensity variation ($\nabla I \approx \mathbf{0}$).
- **Edge:** strong intensity discontinuity along *one* direction (allows 1D localization only; suffers the aperture problem and lacks intrinsic scale).
- **Corner:** strong intensity discontinuity along *two* orthogonal directions (localizes in 2D).
- **Blob:** compact roughly circular region of uniform intensity distinct from its surround (localizes in 2D *and* selects an intrinsic scale $\sigma$).

### 2. 1D & 2D Gaussian Filtering, Separability & Edge Detection

Smoothing an image $I$ with a Gaussian kernel suppresses high-frequency sensor noise prior to numerical differentiation.

- **1D and 2D Gaussian kernels:**
  $$g_\sigma(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{x^2}{2\sigma^2}\right), \qquad G_\sigma(x,y) = \frac{1}{2\pi\sigma^2}\exp\!\left(-\frac{x^2+y^2}{2\sigma^2}\right) = g_\sigma(x)\,g_\sigma(y).$$
  Let $S = G_\sigma * I$ denote the smoothed image. By the derivative property of convolution, $\frac{\partial S}{\partial x} = \frac{\partial G_\sigma}{\partial x} * I$ and $\nabla^2 S = (\nabla^2 G_\sigma) * I$.

- **Frequency-domain interpretation (`4F12.tex`):** Under the Fourier transform, $g_\sigma(x) \leftrightarrow \hat{g}_\sigma(\omega) = \exp(-\sigma^2\omega^2/2)$, a **low-pass** filter with bandwidth $\sigma' = 1/\sigma$ (larger spatial $\sigma$ yields stronger smoothing and coarser edges). The 1D Laplacian of Gaussian satisfies $g_\sigma''(x) \leftrightarrow -\omega^2 \hat{g}_\sigma(\omega)$, a **band-pass** filter suppressing both DC uniform regions and high-frequency pixel noise.

- **Kernel truncation & separability speedup:** Truncating a discrete kernel of width $K = 2n + 1$ so discarded samples fall below $10^{-3}$ of the peak $G_\sigma(0,0)$ requires:
  $$\exp\!\left(-\frac{n^2}{2\sigma^2}\right) < 10^{-3} \iff n > \sigma\sqrt{2\ln 1000} \approx 3.7169\,\sigma.$$
  *(Note: `4F12.tex` L72 states the slightly tighter heuristic $n > 3.7\sigma - 1$, which drops the outermost sample slightly above $10^{-3}$ at small $\sigma$.)* Because $G_\sigma(x,y) = g_\sigma(x)\,g_\sigma(y)$, the 2D convolution splits into two sequential 1D passes:
  $$S(x,y) = \sum_{u=-n}^{n} g_\sigma(u) \left[\sum_{v=-n}^{n} g_\sigma(v)\,I(x-u, y-v)\right],$$
  reducing per-pixel multiply–adds from $(2n+1)^2$ to $2(2n+1)$, a speedup factor of $\frac{2n+1}{2}$.

- **Discrete finite-difference stencils** (via Taylor expansion):
  $$\frac{\partial S}{\partial x} \approx \frac{S(x+1,y) - S(x-1,y)}{2} \iff \tfrac{1}{2}[1,\ 0,\ -1]\text{ (convolution kernel, flipped from correlation)},$$
  $$\frac{\partial^2 S}{\partial x^2} \approx S(x+1,y) - 2S(x,y) + S(x-1,y) \iff [1,\ -2,\ 1],$$
  $$\nabla^2 S(x,y) = \left(\frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}\right)S \iff \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}.$$
  *(Sign check: in discrete **convolution** $(h * S)(x) = \sum_u h(u)S(x-u)$, the kernel $[+1/2, 0, -1/2]$ computes $\frac{1}{2}S(x+1) - \frac{1}{2}S(x-1)$ when indexed as $h(-1)=+1/2, h(1)=-1/2$.)*

- **Canny edge detector (1986):**
  1. Smooth $I$ with $G_\sigma$ to obtain $S = G_\sigma * I$.
  2. Compute gradient $\nabla S = (S_x, S_y)^\top$, magnitude $\|\nabla S\|_2$, and unit direction $\hat{\mathbf{g}} = \nabla S / \|\nabla S\|_2$.
  3. **Non-maximum suppression (NMS):** retain candidate edge elements (*edgels*) only where $\|\nabla S\|_2$ is strictly greater than interpolated neighboring magnitudes along $\pm\hat{\mathbf{g}}$.
  4. **Thresholding (and hysteresis):** keep edgels above high threshold (or connected to high-threshold edgels while remaining above low threshold).

- **Marr–Hildreth operator (1980):** Isotropic alternative that locates **zero-crossings** of the Laplacian of Gaussian response $(\nabla^2 G_\sigma) * I$, avoiding explicit directional NMS at the cost of poorer localization near sharp corners.

### 3. Corner Detection & Harris–Stephens Structure Tensor (Rayleigh Quotient)

Normalized cross-correlation (NCC) can detect corners by finding patches with sharply peaked autocorrelation, but evaluating NCC densely is expensive. Harris & Stephens (1987) replace patch correlation with a local differential approximation.

Let $S = G_{\sigma_d} * I$ be the pre-smoothed image. The directional derivative along a unit vector $\hat{\mathbf{n}} = \mathbf{n}/\|\mathbf{n}\|_2$ is $S_n = \nabla S^\top \hat{\mathbf{n}} \approx S(\mathbf{x} + \hat{\mathbf{n}}) - S(\mathbf{x})$. Its square is:
$$S_n^2 = \frac{\mathbf{n}^\top (\nabla S\,\nabla S^\top)\mathbf{n}}{\mathbf{n}^\top\mathbf{n}} = \frac{\mathbf{n}^\top \begin{bmatrix} S_x^2 & S_x S_y \\ S_x S_y & S_y^2 \end{bmatrix} \mathbf{n}}{\mathbf{n}^\top\mathbf{n}}.$$
Because $\nabla S\,\nabla S^\top$ has rank 1, smoothing the squared directional change with an integration Gaussian window $G_{\sigma_i}$ (denoted $\langle\cdot\rangle$) yields a generally rank-2 symmetric positive semidefinite (PSD) **structure tensor** $\mathbf{A}(x,y)$:
$$C_{\mathbf{n}}(x,y) = G_{\sigma_i} * S_n^2 = \frac{\mathbf{n}^\top \mathbf{A}(x,y)\,\mathbf{n}}{\mathbf{n}^\top\mathbf{n}}, \qquad \mathbf{A}(x,y) = \begin{bmatrix} \langle S_x^2 \rangle & \langle S_x S_y \rangle \\ \langle S_x S_y \rangle & \langle S_y^2 \rangle \end{bmatrix}.$$
Let $0 \le \lambda_1 \le \lambda_2$ be the eigenvalues of $\mathbf{A}(x,y)$. By the **Rayleigh quotient** bound (`M01`),
$$\lambda_1 \le C_{\mathbf{n}}(x,y) \le \lambda_2 \qquad \forall\,\mathbf{n}\in\mathbb{R}^2\setminus\{\mathbf{0}\},$$
with extrema achieved along the corresponding eigenvectors:
- **Flat region:** $\lambda_1 \approx \lambda_2 \approx 0$ (small intensity change in all directions).
- **Edge:** $\lambda_1 \approx 0$, $\lambda_2 \gg 0$ (small change along edge tangent, large across normal).
- **Corner:** $\lambda_1, \lambda_2$ both large (strong intensity variation in *every* direction).

To avoid explicit square-root eigenvalue solves at every pixel, the **Harris–Stephens corner response** uses $\det(\mathbf{A}) = \lambda_1\lambda_2$ and $\operatorname{tr}(\mathbf{A}) = \lambda_1 + \lambda_2$:
$$M_c = \lambda_1\lambda_2 - \kappa(\lambda_1 + \lambda_2)^2 = \det(\mathbf{A}) - \kappa\,(\operatorname{tr}\mathbf{A})^2, \qquad \kappa \in [0.04, 0.15].$$
*(Erratum resolved — `E-P0-13`: `MLMI/4F12/02` Cell 4 omits the exponent `2` on $\operatorname{tr}\mathbf{A}$. Without the square, $M_c$ is dimensionally inconsistent: $\det(\mathbf{A})$ scales as intensity$^4$ while $\operatorname{tr}(\mathbf{A})$ scales as intensity$^2$, causing edges to produce false large positive corner scores — see Worked Example 16.2.)*

**Eigenvalue-ratio corner criterion:** For $\lambda_1 > 0$, let $r = \lambda_2 / \lambda_1 \ge 1$. Dividing $M_c > 0$ by $\lambda_1^2 > 0$ gives:
$$M_c > 0 \iff r - \kappa(r + 1)^2 > 0 \iff \frac{(r + 1)^2}{r} < \frac{1}{\kappa}.$$
Since $f(r) = (r+1)^2/r = r + 2 + 1/r$ is strictly increasing for $r \ge 1$, the maximum permissible anisotropy ratio is $r_{\max}(\kappa) = \frac{1 - 2\kappa + \sqrt{1 - 4\kappa}}{2\kappa}$. This exact ratio test reappears in SIFT's Hessian edge rejection!

### 4. Blob Detection, Continuous Scale Space & DoG Octave Pyramid

**LoG radial profile and matched blob radius:** Differentiating the 2D Gaussian $G_\sigma(r) = \frac{1}{2\pi\sigma^2}e^{-r^2/(2\sigma^2)}$ ($r^2 = x^2+y^2$) twice gives:
$$\frac{\partial G_\sigma}{\partial x} = -\frac{x}{\sigma^2}G_\sigma, \qquad \frac{\partial^2 G_\sigma}{\partial x^2} = \frac{x^2 - \sigma^2}{\sigma^4}G_\sigma,$$
so summing over $x$ and $y$ yields the **Laplacian of Gaussian (LoG)**:
$$\nabla^2 G_\sigma(x,y) = \frac{r^2 - 2\sigma^2}{\sigma^4}G_\sigma(x,y) = \frac{r^2 - 2\sigma^2}{2\pi\sigma^6}\exp\!\left(-\frac{r^2}{2\sigma^2}\right).$$
Setting $\nabla^2 G_\sigma(r) = 0$ locates the radial **zero-crossing ring at $r = \sqrt{2}\,\sigma$**. Consequently, a bright circular disk of radius $R$ attains its peak (negative) response to the **scale-normalized LoG** $\sigma^2 \nabla^2 G_\sigma$ when $\sigma = R/\sqrt{2}$ (i.e., matched blob radius $R = \sqrt{2}\,\sigma$).

**Continuous scale space & Gaussian semigroup proof:** Define scale space $L(x,y,t) = G(x,y,t) * I(x,y)$ with variance parameter $t = \sigma^2$. Because the 2D Fourier transform of $G_\sigma$ is $\hat{G}_\sigma(\boldsymbol{\omega}) = \exp(-\sigma^2\|\boldsymbol{\omega}\|_2^2/2)$,
$$\hat{G}_{\sigma_1}(\boldsymbol{\omega})\,\hat{G}_{\sigma_2}(\boldsymbol{\omega}) = \exp\!\left(-\frac{(\sigma_1^2+\sigma_2^2)\|\boldsymbol{\omega}\|_2^2}{2}\right) = \hat{G}_{\sqrt{\sigma_1^2+\sigma_2^2}}(\boldsymbol{\omega}) \implies G_{\sigma_1} * G_{\sigma_2} = G_{\sqrt{\sigma_1^2+\sigma_2^2}}.$$

**Difference-of-Gaussians (DoG) heat-equation proof:** Differentiating $\hat{G}_\sigma(\boldsymbol{\omega})$ with respect to $\sigma$ gives $\frac{\partial \hat{G}_\sigma}{\partial \sigma} = -\sigma\|\boldsymbol{\omega}\|_2^2\hat{G}_\sigma$, which transforms back to the diffusion (heat) PDE:
$$\frac{\partial G}{\partial \sigma} = \sigma\,\nabla^2 G.$$
Applying a first-order forward finite difference between scales $\sigma$ and $k\sigma$ ($k > 1$) yields:
$$\frac{G(x,y,k\sigma) - G(x,y,\sigma)}{k\sigma - \sigma} \approx \sigma\,\nabla^2 G(x,y,\sigma) \implies G(x,y,k\sigma) - G(x,y,\sigma) \approx (k - 1)\,\sigma^2 \nabla^2 G(x,y,\sigma).$$
Thus DoG automatically computes an approximation to the **scale-normalized** LoG $\sigma^2\nabla^2 G$ (scaled by constant factor $k - 1$) using only image subtractions!

**Octave pyramid construction:** Sample scale geometrically across $s$ intervals per octave (where $\sigma$ doubles):
$$\sigma_i = 2^{i/s}\sigma_0 = k\,\sigma_{i-1}, \qquad k = 2^{1/s}.$$
Using the semigroup property $G(\sigma_{i+1}) = G(\sigma_i) * G(\sigma_{k_i})$, each step requires only an incremental Gaussian blur of standard deviation:
$$\sigma_{k_i} = \sqrt{\sigma_{i+1}^2 - \sigma_i^2} = \sigma_i\sqrt{2^{2/s} - 1}.$$
Once $\sigma_s = 2\sigma_0$ is reached, the image is downsampled by a factor of 2 along each axis (1/4 the pixels), and the same incremental kernels are reused for the next octave. Subtracting adjacent smoothed levels produces the DoG pyramid, where candidate blobs are strict local extrema among their **26 neighbors** (8 in the same scale, 9 above, 9 below).

### 5. Patch Matching (NCC, ZNCC), SIFT & Textons

**Normalized Cross-Correlation (NCC) & Zero-Normalized patches (ZNCC):** Raw inner-product correlation $\mathrm{CC}(P_1, P_2) = \sum_{i=1}^N P_1[i]P_2[i]$ fails under brightness shifts and contrast scaling. Standardizing an image patch of $N$ pixels via
$$\mu = \frac{1}{N}\sum_{(u,v)} I(x+u,y+v), \qquad \sigma^2 = \frac{1}{N}\sum_{(u,v)} \bigl(I(x+u,y+v)-\mu\bigr)^2, \qquad \mathrm{ZN}(u,v) = \frac{I(x+u,y+v)-\mu}{\sigma}$$
renders $\mathrm{ZN}$ exactly invariant to positive affine illumination changes $I \mapsto aI + b$ ($a > 0$), since $\mu' = a\mu + b$ and $\sigma' = a\sigma$ cancel in the ratio. Uncentered NCC uses $c(x,y) = \frac{\sum P(u,v)I(x+u,y+v)}{\sqrt{\sum P^2 \sum I^2}} \in [-1, 1]$ (scale-invariant only).

**Scale-Invariant Feature Transform (SIFT):**
- *5-step Keypoint Detector:*
  1. Build the Gaussian/DoG octave pyramid.
  2. Find 3D scale-space local extrema by comparing each DoG pixel against its 26 neighbors.
  3. Discard low-contrast extrema (sensitive to noise; typically after sub-pixel quadratic refinement).
  4. Discard edge-like extrema via the principal-curvature ratio test on the 2D DoG Hessian $\mathbf{H}_{\mathrm{DoG}}$: reject if $(\operatorname{tr}\mathbf{H}_{\mathrm{DoG}})^2 / \det(\mathbf{H}_{\mathrm{DoG}}) \ge (r_{\mathrm{th}}+1)^2 / r_{\mathrm{th}}$ (same algebra as Harris!).
  5. Assign dominant orientation from a 36-bin ($10^\circ$/bin) histogram of gradient orientations in a local neighborhood smoothed by a Gaussian window of width $1.5\sigma$.
- *6-step 128-D Descriptor:*
  1. Sample an $N \times N$ patch ($N = 16$) centered on the keypoint at its detected scale, rotated into the dominant orientation frame.
  2. Compute the gradient vector at every pixel in the patch.
  3. Partition the patch into $c = 16$ cells ($4 \times 4$ grid of $4\times 4$-pixel subregions).
  4. Within each cell, build a $d = 8$-bin orientation histogram weighted by gradient magnitude and a spatial Gaussian window of $\sigma_{\mathrm{win}} = 0.5 \times \text{patch width}$ (down-weighting outer pixels sensitive to occlusion).
  5. Concatenate into a $c \times d = 128$-D vector $\mathbf{f}$ and $L_2$-normalize: $\mathbf{f} \leftarrow \mathbf{f} / \|\mathbf{f}\|_2$.
  6. Clip every entry to $\le 0.2$ (suppressing specular/nonlinear lighting saturation) and re-normalize to unit $L_2$ norm.
- *8 Invariances:* translation (keypoint-centered), scale (characteristic octave level), rotation (relative to dominant orientation), partial occlusion (Gaussian spatial weighting), local positional shift ($4\times 4$ cell pooling), local rotational shift (coarse $45^\circ$ histogram bins), affine illumination ($L_2$ normalization), and nonlinear illumination (0.2 clipping + re-normalization). *Limitations:* degrades across severe viewpoint changes and heavy object-boundary occlusion.
- *Matching & Lowe's ratio test:* Search nearest neighbors in $\mathbb{R}^{128}$ via a $k$-d tree under Euclidean distance $d(\mathbf{f}_a, \mathbf{f}_b) = \|\mathbf{f}_a - \mathbf{f}_b\|_2$. Accept the top match $\mathbf{f}_1$ over second-nearest $\mathbf{f}_2$ iff
  $$\frac{\|\mathbf{f}_m - \mathbf{f}_1\|_2}{\|\mathbf{f}_m - \mathbf{f}_2\|_2} < 0.7.$$
  *(Cambridge `4F12` uses `0.7`; Lowe's original paper uses `0.8` — both suppress ambiguous repetitive textures.)*

**Texture & Textons:** Repetitive surface patterns are characterized by a **48-filter bank** (`MLMI/4F12/02`): **8** LoG filters + **4** isotropic Gaussian filters (at distinct scales) + **36** oriented filters (**6** angles $\times$ **3** scales $\times$ **2** phases: first and second Gaussian derivatives along the minor axis). The concatenated filter response vector at each pixel defines its **texton** descriptor.

---

### Worked Example 16.2 — Truncation Radius, Harris Erratum (`E-P0-13`) & DoG Schedule

1. **Gaussian truncation & separability:** For $\sigma \in \{1.0, 1.6, 2.0\}$, solving $e^{-n^2/(2\sigma^2)} < 10^{-3}$ gives $n > \sigma\sqrt{2\ln 1000} = 3.716922\,\sigma$:
   - $\sigma = 1.0$: $n > 3.716922 \implies n = 4$, kernel width $2n+1 = 9$, separable speedup $= 9/2 = \mathbf{4.50\times}$ (81 vs. 18 mult-adds).
   - $\sigma = 1.6$: $n > 5.947076 \implies n = 6$, kernel width $13$, speedup $= \mathbf{6.50\times}$.
   - $\sigma = 2.0$: $n > 7.433844 \implies n = 8$, kernel width $17$, speedup $= \mathbf{8.50\times}$.

2. **Harris structure tensor (correct vs. `E-P0-13` buggy formula):** Take $\kappa = 0.04$:
   - *Corner patch:* $\mathbf{A} = \begin{bmatrix}9 & 2\\ 2 & 6\end{bmatrix}$ has $\det(\mathbf{A}) = 50$, $\operatorname{tr}(\mathbf{A}) = 15$, eigenvalues $\lambda_1 = 5$, $\lambda_2 = 10$ ($r = 2.0$).
     - **Correct:** $M_c = 50 - 0.04 \times 15^2 = 50 - 9 = \mathbf{+41.00}$ (strong corner).
     - **Buggy (`4F12/02`, missing square):** $50 - 0.04 \times 15 = 49.40$.
   - *Edge patch:* $\mathbf{A} = \begin{bmatrix}100 & 0\\ 0 & 1\end{bmatrix}$ has $\det(\mathbf{A}) = 100$, $\operatorname{tr}(\mathbf{A}) = 101$ ($\lambda_1=1, \lambda_2=100$).
     - **Correct:** $M_c = 100 - 0.04 \times 101^2 = 100 - 408.04 = \mathbf{-308.04}$ (strongly rejected as edge!).
     - **Buggy (missing square):** $100 - 0.04 \times 101 = \mathbf{+95.96}$ (**catastrophic false corner**, scoring nearly double the true corner!).
   - *Max eigenvalue ratio at $\kappa = 0.04$:* Solving $r^2 - 23r + 1 < 0$ gives $r_{\max} = \frac{23 + \sqrt{525}}{2} = \mathbf{22.9564}$.

3. **DoG incremental blurs for $s = 3$ intervals/octave, $\sigma_0 = 1.6$:**
   Using $\sigma_i = 2^{i/3}(1.6)$ and $\sigma_{k_i} = \sigma_i\sqrt{2^{2/3}-1} = 0.766421\,\sigma_i$:
   - $i=0$: $\sigma_0 = 1.600000$, $\sigma_{k_0} = 1.226273$
   - $i=1$: $\sigma_1 = 2.015874$, $\sigma_{k_1} = 1.545008$
   - $i=2$: $\sigma_2 = 2.539842$, $\sigma_{k_2} = 1.946588$
   - $i=3$: $\sigma_3 = 3.200000$ ($= 2\sigma_0$, ready to downsample by $2\times$), $\sigma_{k_3} = 2.452547$.

---

## `16.2` Pinhole Camera ($\mathbf{K}[\mathbf{R}\mid\mathbf{t}]$), Conic Projection, Planar Homographies, DLT, QR/RQ & RANSAC Mosaicing

### 1. Orthographic vs. Perspective Projection, Vanishing Points & Horizon Line

- **Orthographic projection** projects a 3D point $\mathbf{X}$ onto the plane orthogonal to unit optical axis $\mathbf{k}$ using parallel rays:
  $$\mathbf{x} = \mathbf{X} - (\mathbf{X}^\top\mathbf{k})\mathbf{k} = (\mathbf{k} \times \mathbf{X}) \times \mathbf{k}.$$
- **Perspective (pinhole) projection** traces rays through a single optical center to an image plane at focal length $f$ along $Z_c$. By similar triangles,
  $$x = \frac{f X_c}{Z_c}, \qquad y = \frac{f Y_c}{Z_c}.$$
  Perspective projection preserves straight lines but does *not* preserve length ratios, angles, or symmetry.
- **Vanishing points & horizon line:** Consider a 3D line $\mathbf{X}_c(\lambda) = \mathbf{a} + \lambda\mathbf{b}$ with direction $\mathbf{b} = (b_x, b_y, b_z)^\top$. As $\lambda \to \infty$, its perspective image converges to the **vanishing point**:
  $$\mathbf{x}_{\mathrm{vp}} = \lim_{\lambda\to\infty} f\begin{bmatrix}(a_x+\lambda b_x)/(a_z+\lambda b_z) \\ (a_y+\lambda b_y)/(a_z+\lambda b_z)\end{bmatrix} = f\begin{bmatrix}b_x/b_z \\ b_y/b_z\end{bmatrix},$$
  which depends solely on the direction $\mathbf{b}$ (independent of $\mathbf{a}$). Thus all parallel lines share a vanishing point (at infinity when $b_z = 0$, i.e., fronto-parallel lines). All parallel planes intersect at a single line at infinity in $\mathbb{P}^3$, whose image is the **horizon line** containing the vanishing points of every parallel line family lying on those planes.

### 2. Full 3-Stage Camera Model, $\mathbf{K}[\mathbf{R}\mid\mathbf{t}]$ & Radial Distortion

Mapping a 3D world point $\tilde{\mathbf{X}} = (X, Y, Z, 1)^\top$ to a pixel coordinate $\tilde{\mathbf{x}} = (su, sv, s)^\top$ decomposes into three linear homogeneous stages:

1. **Extrinsic rigid-body transform** (world $\to$ camera frame): $\mathbf{X}_c = \mathbf{R}\mathbf{X} + \mathbf{t}$, with $\mathbf{R}\in SO(3)$ and $\mathbf{t}\in\mathbb{R}^3$:
   $$\tilde{\mathbf{X}}_c = \mathbf{P}_r \tilde{\mathbf{X}} = \begin{bmatrix} r_{11} & r_{12} & r_{13} & t_x \\ r_{21} & r_{22} & r_{23} & t_y \\ r_{31} & r_{32} & r_{33} & t_z \\ 0 & 0 & 0 & 1 \end{bmatrix}\begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}.$$
2. **Ideal perspective projection** (camera 3D $\to$ metric image plane):
   $$\tilde{\mathbf{x}}_c = \mathbf{P}_p \tilde{\mathbf{X}}_c = \begin{bmatrix} f & 0 & 0 & 0 \\ 0 & f & 0 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}\begin{bmatrix} X_c \\ Y_c \\ Z_c \\ 1 \end{bmatrix} = \begin{bmatrix} f X_c \\ f Y_c \\ Z_c \end{bmatrix}.$$
3. **Sensor / CCD digitization** (metric image plane $\to$ pixel coordinates, with pixel densities $k_u, k_v$ and principal point $(u_0, v_0)$):
   $$u = u_0 + k_u x, \qquad v = v_0 + k_v y \iff \tilde{\mathbf{x}} = \mathbf{P}_c \tilde{\mathbf{x}}_c = \begin{bmatrix} k_u & 0 & u_0 \\ 0 & k_v & v_0 \\ 0 & 0 & 1 \end{bmatrix}\begin{bmatrix} f X_c \\ f Y_c \\ Z_c \end{bmatrix}.$$

In expanded Cartesian form (fixing the `MLMI/4F12/03` Cell 4 typo $T_x \to T_y$ in the $v$-numerator):
$$u = u_0 + \frac{\alpha_u(r_{11}X + r_{12}Y + r_{13}Z + t_x)}{r_{31}X + r_{32}Y + r_{33}Z + t_z}, \qquad v = v_0 + \frac{\alpha_v(r_{21}X + r_{22}Y + r_{23}Z + t_y)}{r_{31}X + r_{32}Y + r_{33}Z + t_z},$$
where $\alpha_u = f k_u$, $\alpha_v = f k_v$, and $\alpha_v/\alpha_u$ is the pixel aspect ratio. Composing the three stages yields the **perspective camera matrix** $\mathbf{P}_{ps}$ (**10 DoF**: 3 for $\mathbf{R}$, 3 for $\mathbf{t}$, 2 for $\alpha_u, \alpha_v$, and 2 for $u_0, v_0$):
$$\tilde{\mathbf{x}} = \mathbf{P}_{ps}\tilde{\mathbf{X}} = \mathbf{K}[\mathbf{R}\mid\mathbf{t}]\tilde{\mathbf{X}}, \qquad \mathbf{K} = \begin{bmatrix} \alpha_u & \gamma_{\mathrm{skew}} & u_0 \\ 0 & \alpha_v & v_0 \\ 0 & 0 & 1 \end{bmatrix}\quad (\gamma_{\mathrm{skew}} = 0\text{ for rectangular pixels; 11 DoF with skew}).$$
Relaxing the orthogonality and zero-skew constraints gives a general **projective camera** $\mathbf{P} \in \mathbb{R}^{3\times 4}$ (**11 DoF**, since $3\times 4 = 12$ entries minus 1 for overall nonzero scale).

**Camera optical center $\mathbf{C}_{\mathrm{cam}}$:** The camera center is the unique 3D point whose image is undefined ($\mathbf{P}\tilde{\mathbf{C}}_{\mathrm{cam}} = \mathbf{0}$). Writing $\mathbf{P} = [\mathbf{M}\mid\mathbf{p}_4]$ with $\mathbf{M} = \mathbf{K}\mathbf{R}$ invertible and $\mathbf{p}_4 = \mathbf{K}\mathbf{t}$,
$$\mathbf{M}\mathbf{C}_{\mathrm{cam}} + \mathbf{p}_4 = \mathbf{0} \implies \mathbf{C}_{\mathrm{cam}} = -\mathbf{M}^{-1}\mathbf{p}_4 = -\mathbf{R}^\top\mathbf{t}.$$

**Radial lens distortion (`comp0137` Deck 14):** Real lenses bend rays radially away from (pincushion, $\kappa_1 > 0$) or toward (barrel, $\kappa_1 < 0$) the optical axis. Writing normalized image coordinates $\mathbf{x}_n = (X_c/Z_c, Y_c/Z_c)^\top$ and $r^2 = \|\mathbf{x}_n\|_2^2$, the Brown–Conrady radial model maps $\mathbf{x}_n \mapsto \mathbf{x}_d = (1 + \kappa_1 r^2 + \kappa_2 r^4)\mathbf{x}_n$ before applying $\mathbf{K}$.

### 3. Planar Homographies, Line Viewing & Conic Projection

- **Viewing a plane ($Z = 0$):** Setting $Z = 0$ drops column 3 of $\mathbf{P}$, collapsing the mapping from plane coordinates $\tilde{\mathbf{X}}^p = (X, Y, 1)^\top$ to image pixels $\tilde{\mathbf{x}}$ into a $3\times 3$ **planar homography (collineation)** $\mathbf{H}$:
  $$\tilde{\mathbf{x}} \sim \mathbf{H}\tilde{\mathbf{X}}^p = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix}\begin{bmatrix} X \\ Y \\ 1 \end{bmatrix}, \qquad \mathbf{H} \sim \mathbf{K}[\mathbf{r}_1\ \mathbf{r}_2\ \mathbf{t}].$$
  A general homography has **8 DoF** (9 entries minus overall scale): 6 DoF form the **affine subgroup** (1 rotation, 1 isotropic scale, 2 shear/anisotropy, 2 translation) plus 2 projective "fanning" parameters $(h_{31}, h_{32})$.
- **Viewing a line ($Y=Z=0$):** Drops columns 2 and 3, giving a $3\times 2$ matrix $\mathbf{P}^l$ (**5 DoF**, requiring $\ge 3$ point correspondences).
- **Conic projection theorem (`4F12.tex`):** A conic (circle, ellipse, parabola, hyperbola) in a world plane satisfies the quadratic form $\tilde{\mathbf{X}}^\top\mathbf{C}\tilde{\mathbf{X}} = 0$ with symmetric $\mathbf{C}\in\mathbb{R}^{3\times 3}$ (e.g., circle $X^2 + Y^2 - r^2 = 0 \implies \mathbf{C} = \operatorname{diag}(1, 1, -r^2)$). Under an invertible homography $\tilde{\mathbf{x}} = \mathbf{H}\tilde{\mathbf{X}}$, substituting $\tilde{\mathbf{X}} = \mathbf{H}^{-1}\tilde{\mathbf{x}}$ yields:
  $$(\mathbf{H}^{-1}\tilde{\mathbf{x}})^\top \mathbf{C} (\mathbf{H}^{-1}\tilde{\mathbf{x}}) = \tilde{\mathbf{x}}^\top \underbrace{(\mathbf{H}^{-\top}\mathbf{C}\mathbf{H}^{-1})}_{\mathbf{C}'}\tilde{\mathbf{x}} = 0.$$
  Thus circles project to ellipses (or general conics) via the congruence transform **$\mathbf{C}' = \mathbf{H}^{-\top}\mathbf{C}\mathbf{H}^{-1}$**.

### 4. DLT Calibration, Hartley Normalization, RQ-via-QR & World Recovery

**Direct Linear Transform (DLT) for 3D camera calibration:** Writing $\mathbf{p}_1^\top, \mathbf{p}_2^\top, \mathbf{p}_3^\top$ for the rows of $\mathbf{P}\in\mathbb{R}^{3\times 4}$, the relation $\tilde{\mathbf{x}}_i \sim \mathbf{P}\tilde{\mathbf{X}}_i$ implies $\tilde{\mathbf{x}}_i \times (\mathbf{P}\tilde{\mathbf{X}}_i) = \mathbf{0}$, yielding two linearly independent equations per correspondence $(u_i, v_i) \leftrightarrow \tilde{\mathbf{X}}_i$:
$$\begin{bmatrix} \mathbf{0}^\top & -\tilde{\mathbf{X}}_i^\top & v_i\tilde{\mathbf{X}}_i^\top \\ \tilde{\mathbf{X}}_i^\top & \mathbf{0}^\top & -u_i\tilde{\mathbf{X}}_i^\top \end{bmatrix}\begin{bmatrix}\mathbf{p}_1 \\ \mathbf{p}_2 \\ \mathbf{p}_3\end{bmatrix} = \mathbf{0}.$$
Stacking $N$ non-coplanar, non-collinear points gives a $2N \times 12$ matrix $\mathbf{A}\mathbf{p} = \mathbf{0}$, requiring **$N \ge 6$** points (since $\mathbf{P}$ has 11 DoF and each point supplies 2 constraints). Solving via the SVD nullspace (§16.0) provides the algebraic initialization, which is then refined via nonlinear **Gold-Standard reprojection minimization**:
$$\min_{\mathbf{P}} \sum_{i=1}^N \left[\left(u_i - \frac{\mathbf{p}_1^\top\tilde{\mathbf{X}}_i}{\mathbf{p}_3^\top\tilde{\mathbf{X}}_i}\right)^2 + \left(v_i - \frac{\mathbf{p}_2^\top\tilde{\mathbf{X}}_i}{\mathbf{p}_3^\top\tilde{\mathbf{X}}_i}\right)^2\right].$$

**DLT for 2D planar homography:** Each correspondence $(x_i, y_i) \leftrightarrow (x_i', y_i')$ contributes two rows to a $2N \times 9$ system $\mathbf{A}\mathbf{h} = \mathbf{0}$ (vectorizing $\mathbf{H}$ **row-major** as $\mathbf{h} = [\mathbf{h}_1^\top, \mathbf{h}_2^\top, \mathbf{h}_3^\top]^\top$):
$$\begin{bmatrix} -x_i & -y_i & -1 & 0 & 0 & 0 & x_i'x_i & x_i'y_i & x_i' \\ 0 & 0 & 0 & -x_i & -y_i & -1 & y_i'x_i & y_i'y_i & y_i' \end{bmatrix}\mathbf{h} = \mathbf{0}.$$
Requires **$N \ge 4$** points with no three collinear (8 DoF).

**Hartley isotropic normalization:** Raw pixel coordinates (order $10^2$–$10^3$) make columns of $\mathbf{A}$ differ by $10^6$ in magnitude, severely inflating $\kappa(\mathbf{A})$. Before running DLT, apply similarity transforms $\mathbf{T}_1, \mathbf{T}_2$ that translate each point set's centroid to $\mathbf{0}$ and scale its average Euclidean distance from the origin to $\sqrt{2}$:
$$\mathbf{T} = \begin{bmatrix} s & 0 & -s\bar{x} \\ 0 & s & -s\bar{y} \\ 0 & 0 & 1 \end{bmatrix}, \qquad s = \frac{\sqrt{2}}{\frac{1}{N}\sum_{i=1}^N \sqrt{(x_i-\bar{x})^2 + (y_i-\bar{y})^2}}.$$
Solve DLT on normalized points to get $\tilde{\mathbf{H}}$, then unnormalize via **$\mathbf{H} = \mathbf{T}_2^{-1}\tilde{\mathbf{H}}\mathbf{T}_1$**.

**Decomposing $\mathbf{P} = [\mathbf{M}\mid\mathbf{p}_4]$ into $(\mathbf{K}, \mathbf{R}, \mathbf{t})$ — RQ vs. QR:** Because $\mathbf{K}$ is **upper-triangular** and $\mathbf{R}$ is **orthogonal**, factoring $\mathbf{M} = \mathbf{K}\mathbf{R}$ is strictly an **RQ** decomposition (not QR, which puts orthogonal on the left!). *(Note: Cambridge `4F12` refers loosely to "QR decomposition".)* Compute RQ cleanly from standard `np.linalg.qr` using the matrix-inverse identity:
1. Normalize $\mathbf{P}$ by $1/\|\mathbf{m}_3\|_2$ (where $\mathbf{m}_3^\top$ is row 3 of $\mathbf{M}$) so that the third row of $\mathbf{R}$ has unit norm.
2. Compute standard QR of $\mathbf{M}^{-1}$: $\mathbf{M}^{-1} = \mathbf{Q}\mathbf{U}$ ($\mathbf{Q}$ orthogonal, $\mathbf{U}$ upper-triangular).
3. Invert both sides: $\mathbf{M} = \mathbf{U}^{-1}\mathbf{Q}^\top$. Because the inverse of an upper-triangular matrix is upper-triangular, setting $\mathbf{K} = \mathbf{U}^{-1}$ and $\mathbf{R} = \mathbf{Q}^\top$ gives $\mathbf{M} = \mathbf{K}\mathbf{R}$!
4. Enforce positive intrinsics ($K_{ii} > 0$) using the sign matrix $\mathbf{D} = \operatorname{diag}(\operatorname{sign}(K_{11}), \operatorname{sign}(K_{22}), \operatorname{sign}(K_{33}))$: replace $\mathbf{K} \leftarrow \mathbf{K}\mathbf{D}$ and $\mathbf{R} \leftarrow \mathbf{D}\mathbf{R}$ (since $\mathbf{D}^2 = \mathbf{I}_3$, $\mathbf{K}\mathbf{R}$ is unchanged).
5. Enforce $\det\mathbf{R} = +1$: if $\det\mathbf{R} < 0$, negate the entire normalized camera matrix $\mathbf{P} \leftarrow -\mathbf{P}$ (so $\mathbf{R} \leftarrow -\mathbf{R}$, $\mathbf{p}_4 \leftarrow -\mathbf{p}_4$, while $\mathbf{K}$ stays positive).
6. Normalize $\mathbf{K}$ by $K_{33}$ (already $1$ after step 1) and recover translation **$\mathbf{t} = \mathbf{K}^{-1}\mathbf{p}_4$**.

**Recovery of world position from a single calibrated image:**
- *1D line:* $2\times 2$ projective matrix gives unique $X = \frac{p_{32}u - p_{12}}{-p_{31}u + p_{11}}$.
- *2D plane:* Invert the $3\times 3$ homography $\tilde{\mathbf{X}}^p \sim \mathbf{H}^{-1}\tilde{\mathbf{x}}$ for unique $(X, Y)$.
- *3D space:* Depth is lost; $\tilde{\mathbf{x}}$ determines only the back-projected ray $\mathbf{X}(\mu) = \mathbf{C}_{\mathrm{cam}} + \mu\,\mathbf{M}^{-1}\tilde{\mathbf{x}}$ ($\mu > 0$).

### 5. Planar Extrinsic Pose Estimation (`estimatePlanePose`, `comp0137` Lab 06)

When $\mathbf{K}$ is known and a planar target lies at $Z = 0$ with known 3D points $(X_i, Y_i, 0)^\top$ matched to pixel observations $\tilde{\mathbf{x}}_i$:
1. Convert pixels to normalized camera coordinates: $\tilde{\mathbf{x}}_{n,i} = \mathbf{K}^{-1}\tilde{\mathbf{x}}_i$ and dehomogenize to 2D.
2. Estimate the planar homography $\mathbf{H}_n \in \mathbb{R}^{3\times 3}$ mapping $(X_i, Y_i)^\top \mapsto \mathbf{x}_{n,i}$ via DLT. Since $\mathbf{H}_n = s[\mathbf{r}_1\ \mathbf{r}_2\ \mathbf{t}]$ for some nonzero scale $s \in \mathbb{R}$,
3. Project the first two columns $\mathbf{H}_{1:2} = [\mathbf{h}_1\ \mathbf{h}_2]$ onto the closest orthonormal frame via thin SVD $\mathbf{H}_{1:2} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \implies \mathbf{R}_{1:2} = \mathbf{U}\mathbf{V}^\top$.
4. Compute $\mathbf{r}_3 = \mathbf{r}_1 \times \mathbf{r}_2$, form $\mathbf{R} = [\mathbf{r}_1\ \mathbf{r}_2\ \mathbf{r}_3]$, and enforce proper rotation with **`if det(R) < 0: R[:, -1] *= -1`** (fixing `E-P0-27`, which erroneously flipped `R[:, -2]`).
5. Estimate the positive scale factor $s = \frac{1}{2}(\|\mathbf{h}_1\|_2 + \|\mathbf{h}_2\|_2)$ (or the least-squares optimal $s = \frac{1}{2}\operatorname{tr}(\mathbf{R}_{1:2}^\top\mathbf{H}_{1:2})$ when noise is significant) and recover $\mathbf{t} = \mathbf{h}_3 / s$.
6. **Cheirality check:** If $t_z < 0$ (plane placed behind the camera because DLT returned $-\mathbf{H}_n$), flip $\mathbf{r}_1 \leftarrow -\mathbf{r}_1$, $\mathbf{r}_2 \leftarrow -\mathbf{r}_2$, $\mathbf{t} \leftarrow -\mathbf{t}$. Notice $\mathbf{r}_3 = (-\mathbf{r}_1)\times(-\mathbf{r}_2)$ is unchanged, so $\det\mathbf{R} = +1$ is preserved while placing the plane in front of the camera ($t_z > 0$).

### 6. Pure-Rotation Image Mosaicing & 5-Step RANSAC

If a camera rotates purely about its optical center ($\mathbf{t} = \mathbf{0}$) from view 1 ($\mathbf{K}$) to view 2 ($\mathbf{K}'$), any 3D point $\mathbf{X}$ projects as $\tilde{\mathbf{x}} \sim \mathbf{K}\mathbf{X}$ and $\tilde{\mathbf{x}}' \sim \mathbf{K}'\mathbf{R}\mathbf{X}$. Eliminating $\mathbf{X}$ gives the depth-independent **rotational homography**:
$$\tilde{\mathbf{x}}' \sim \mathbf{K}'\mathbf{R}\mathbf{K}^{-1}\tilde{\mathbf{x}} \qquad (\text{or } \mathbf{H} = \mathbf{K}\mathbf{R}\mathbf{K}^{-1}\text{ for fixed intrinsics}).$$
To reject false feature correspondences (outliers), embed DLT inside **5-step RANSAC** (`4F12.tex`):
1. Detect and match local features (e.g., SIFT + ratio test) between two overlapping views.
2. Randomly draw a minimal subset of size $s$ ($s = 4$ for homography, $s = 8$ for 8-point $\mathbf{F}$).
3. Fit the candidate model $\mathbf{H}$ from the minimal subset.
4. Project all matches and count inliers with symmetric/forward transfer error below threshold $\tau$.
5. Repeat Steps 2–4 for $N_{\mathrm{iter}}$ trials, retaining the model with the largest inlier set (and optionally refitting DLT on all inliers).

**Minimum trial count:** With outlier fraction $\varepsilon \in (0, 1)$, the probability a single minimal sample of size $s$ is outlier-free is $(1-\varepsilon)^s$. To guarantee at least one clean sample with confidence $p$ (e.g., $0.99$):
$$1 - \bigl(1 - (1-\varepsilon)^s\bigr)^{N_{\mathrm{iter}}} \ge p \implies N_{\mathrm{iter}} \ge \frac{\ln(1 - p)}{\ln\!\bigl(1 - (1-\varepsilon)^s\bigr)}.$$

### 7. Weak Perspective, Affine Cameras, Invariants & Cross-Ratio Proof

**Weak perspective & affine camera:** When the scene depth variation $\Delta Z_c$ is much smaller than the average depth $Z_c^{\mathrm{av}}$, replacing $Z_c \approx Z_c^{\mathrm{av}}$ linearizes perspective division:
$$\mathbf{P}_{wp} = \mathbf{P}_c \mathbf{P}_{pll} \mathbf{P}_r = \begin{bmatrix} \alpha_u r_{11} & \alpha_u r_{12} & \alpha_u r_{13} & \alpha_u t_x + u_0 Z_c^{\mathrm{av}} \\ \alpha_v r_{21} & \alpha_v r_{22} & \alpha_v r_{23} & \alpha_v t_y + v_0 Z_c^{\mathrm{av}} \\ 0 & 0 & 0 & Z_c^{\mathrm{av}} \end{bmatrix}.$$
*(Note: this fixes two typos in `MLMI/4F12/03` Cell 11, which wrote $fk_u$ instead of $fk_v$ in row 2 and $Z_c^{ac}$ instead of $Z_c^{\mathrm{av}}$ in entry $(3,4)$.)* Relaxing the orthogonality constraints yields the general **affine camera**:
$$\mathbf{P}_{\mathrm{aff}} = \begin{bmatrix} p_{11} & p_{12} & p_{13} & p_{14} \\ p_{21} & p_{22} & p_{23} & p_{24} \\ 0 & 0 & 0 & 1 \end{bmatrix},$$
with **8 DoF** in 3D ($\ge 4$ points), **6 DoF** in 2D ($\ge 3$ points), and **4 DoF** in 1D ($\ge 2$ points) — better conditioned than full projective calibration when perspective distortion is weak.

**4-tier invariant hierarchy (planar scenes):**
1. *Euclidean* (fixed fronto-parallel distance): lengths, areas, angles.
2. *Similarity* (varying fronto-parallel distance): ratios of lengths, angles.
3. *Affine* (weak perspective): parallelism, ratios of collinear lengths, ratios of areas.
4. *Projective* (full perspective): concurrency, collinearity, tangent discontinuities, cusps, order of contact (intersection, tangency, inflection), and the **cross-ratio**.

**Proof of Cross-Ratio invariance:** Under any invertible 1D projectivity $l_i = \frac{p X_i + q}{r X_i + 1}$ ($p - qr \neq 0$), the difference between any two projected coordinates is:
$$l_j - l_i = \frac{(p X_j + q)(r X_i + 1) - (p X_i + q)(r X_j + 1)}{(r X_j + 1)(r X_i + 1)} = \frac{(p - qr)(X_j - X_i)}{(r X_j + 1)(r X_i + 1)}.$$
Forming the **cross-ratio** of four distinct collinear points $a, b, c, d$, every factor $(p - qr)$ and every denominator $(r X_i + 1)$ cancels identically between numerator and denominator:
$$\mathrm{CR}(a, b, c, d) = \frac{(l_d - l_a)(l_c - l_b)}{(l_d - l_b)(l_c - l_a)} = \frac{(X_d - X_a)(X_c - X_b)}{(X_d - X_b)(X_c - X_a)}.$$
For **5 coplanar points** $\{a, b, c, d, e\}$, intersecting lines through the points constructs two pencils of 4 rays yielding two independent projective invariants $\delta_1, \delta_2$ (`MLMI/4F12/03`). Equivalently, in **canonical views**, one computes the unique homography mapping 4 distinguished coplanar points onto the corners of the unit square and evaluates the transformed coordinates of all remaining points as a viewpoint-invariant signature.

---

### Worked Example 16.3 — RQ-via-QR Decomposition, Cross-Ratio & RANSAC Bounds

1. **RQ-via-QR recovery of $(\mathbf{K}, \mathbf{R}, \mathbf{t})$:** Suppose a calibrated camera has $\mathbf{K} = \begin{bmatrix}800 & 0 & 320\\ 0 & 600 & 240\\ 0 & 0 & 1\end{bmatrix}$, $\mathbf{R} = \mathbf{R}_y(30^\circ) = \begin{bmatrix}0.866025 & 0 & 0.5\\ 0 & 1 & 0\\ -0.5 & 0 & 0.866025\end{bmatrix}$, and $\mathbf{t} = (10, -5, 50)^\top$. Its exact projection matrix is $\mathbf{P}_{\mathrm{true}} = [\mathbf{M}_{\mathrm{true}}\mid\mathbf{p}_{4,\mathrm{true}}]$ with:
   $$\mathbf{M}_{\mathrm{true}} = \begin{bmatrix}532.820323 & 0 & 677.128129\\ -120 & 600 & 207.846097\\ -0.5 & 0 & 0.866025\end{bmatrix}, \qquad \mathbf{p}_{4,\mathrm{true}} = \begin{bmatrix}24000\\ 9000\\ 50\end{bmatrix}.$$
   Now suppose DLT returns $\mathbf{P}_{\mathrm{obs}} = -2\,\mathbf{P}_{\mathrm{true}}$ (arbitrary negative scale). Dividing by $\|\mathbf{m}_{3,\mathrm{obs}}\|_2 = 2$, running QR on $\mathbf{M}_n^{-1} = \mathbf{Q}\mathbf{U}$, setting $\mathbf{K} = \mathbf{U}^{-1}, \mathbf{R} = \mathbf{Q}^\top$, fixing signs via $\mathbf{D}$ so $K_{ii}>0$, flipping $\mathbf{P}_n \leftarrow -\mathbf{P}_n$ when $\det\mathbf{R} < 0$, and computing $\mathbf{t} = \mathbf{K}^{-1}\mathbf{p}_{4,n}$ recovers $\mathbf{K}$ to Frobenius error $3.77\times 10^{-13}$, $\mathbf{R}$ to $3.04\times 10^{-16}$ ($\det\mathbf{R} = +1$), and $\mathbf{t} = (10, -5, 50)^\top$ to $< 10^{-12}$.

2. **Cross-ratio verification:** For collinear points $X = (0, 1, 3, 6)$:
   $$\mathrm{CR}(X) = \frac{(6-0)(3-1)}{(6-1)(3-0)} = \frac{12}{15} = \mathbf{0.800000}.$$
   Under $l(X) = \frac{2X + 5}{0.5X + 1}$, the projected points are $l = (5.0,\ 4.666667,\ 4.4,\ 4.25)$, and $\mathrm{CR}(l) = \mathbf{0.800000}$ identically.

3. **RANSAC minimum trials ($p = 0.99$):**
   - Homography ($s=4$, $\varepsilon = 0.4$): $N_{\mathrm{iter}} \ge \frac{\ln 0.01}{\ln(1 - 0.6^4)} = 33.1779 \implies \mathbf{34}$ trials.
   - Homography ($s=4$, $\varepsilon = 0.5$): $N_{\mathrm{iter}} \ge \frac{\ln 0.01}{\ln(1 - 0.5^4)} = 71.3554 \implies \mathbf{72}$ trials.
   - Fundamental 8-point ($s=8$, $\varepsilon = 0.4$): $N_{\mathrm{iter}} \ge \frac{\ln 0.01}{\ln(1 - 0.6^8)} = 271.8709 \implies \mathbf{272}$ trials.

### Worked Example 16.4 — Conic Projection & Planar Pose Cheirality Flip

1. **Circle projected under a homography:** Let the world circle $X^2 + Y^2 - 4 = 0$ ($\mathbf{C} = \operatorname{diag}(1, 1, -4)$) undergo the affine homography $\mathbf{H} = \begin{bmatrix}2 & 0 & 1\\ 0 & 1 & 2\\ 0 & 0 & 1\end{bmatrix}$ (so $\mathbf{H}^{-1} = \begin{bmatrix}0.5 & 0 & -0.5\\ 0 & 1 & -2\\ 0 & 0 & 1\end{bmatrix}$). Then:
   $$\mathbf{C}' = \mathbf{H}^{-\top}\mathbf{C}\mathbf{H}^{-1} = \begin{bmatrix}0.25 & 0 & -0.25\\ 0 & 1 & -2\\ -0.25 & -2 & 0.25\end{bmatrix}.$$
   Check: the circle boundary point $\tilde{\mathbf{X}} = (2, 0, 1)^\top$ maps to $\tilde{\mathbf{x}} = (5, 2, 1)^\top$, and $\tilde{\mathbf{x}}^\top\mathbf{C}'\tilde{\mathbf{x}} = 0.25(25) + 4 - 2.5 - 8 + 0.25 = \mathbf{0}$. Similarly $(0,2,1)^\top \mapsto (1,4,1)^\top$ gives $\tilde{\mathbf{x}}^\top\mathbf{C}'\tilde{\mathbf{x}} = \mathbf{0}$.

2. **Planar pose with negative DLT scale:** Let $\mathbf{H}_n = -1.5\,[\mathbf{r}_1\ \mathbf{r}_2\ \mathbf{t}]$ where $\mathbf{R}_{\mathrm{true}} = \mathbf{R}_y(20^\circ)$ and $\mathbf{t}_{\mathrm{true}} = (15, -10, 200)^\top$. Running SVD on $\mathbf{H}_{1:2}$ gives $\det\mathbf{R} = +1$ and positive scale $s_{\mathrm{est}} = \frac{1}{2}(\|\mathbf{h}_1\|_2 + \|\mathbf{h}_2\|_2) = 1.500000$, which produces $\mathbf{t} = -\mathbf{t}_{\mathrm{true}}$ with $t_z = -200 < 0$. Applying the cheirality flip $(\mathbf{r}_1, \mathbf{r}_2, \mathbf{t}) \leftarrow (-\mathbf{r}_1, -\mathbf{r}_2, -\mathbf{t})$ recovers $\mathbf{R}_{\mathrm{true}}$ (error $0.00$), $\det\mathbf{R} = +1.000000$, and $\mathbf{t}_{\mathrm{true}} = (15, -10, 200)^\top$ exactly.

---

## `16.3` Epipolar Geometry: Essential ($\mathbf{E}$) & Fundamental ($\mathbf{F}$) 8-Point, Metric SVD Reconstruction, Cheirality & Bundle Adjustment

### 1. Epipolar Geometry & Essential Matrix Derivation

Consider two calibrated cameras observing a 3D point $\mathbf{X}$, with the world frame aligned to camera 1: $\mathbf{X}_c = \mathbf{X}$, $\mathbf{X}_c' = \mathbf{R}\mathbf{X}_c + \mathbf{t}$ ($\mathbf{R}\in SO(3)$, $\mathbf{t}\neq \mathbf{0}$). Define the normalized rays $\mathbf{p} = \mathbf{K}^{-1}\tilde{\mathbf{x}}$ and $\mathbf{p}' = \mathbf{K}'^{-1}\tilde{\mathbf{x}}'$, so $\mathbf{X}_c = \lambda\mathbf{p}$ and $\mathbf{X}_c' = \lambda'\mathbf{p}'$ with distinct positive depths $\lambda, \lambda' > 0$.

- The **baseline** joins the two optical centers.
- The **epipole** $\mathbf{p}_e$ (resp. $\mathbf{p}_e'$) is the projection of camera 2's optical center into camera 1 (resp. camera 1's center into camera 2).
- The **epipolar plane** is spanned by $\mathbf{X}$, $\mathbf{C}_1$, and $\mathbf{C}_2$; its intersection with each image plane is an **epipolar line** passing through that image's epipole.

**Derivation of the Essential matrix $\mathbf{E}$:** Taking the cross product of $\mathbf{t}$ with $\mathbf{X}_c' = \mathbf{R}\mathbf{X}_c + \mathbf{t}$ eliminates $\mathbf{t}$:
$$\mathbf{t} \times \mathbf{X}_c' = \mathbf{t} \times (\mathbf{R}\mathbf{X}_c + \mathbf{t}) = \mathbf{t} \times (\mathbf{R}\mathbf{X}_c) = [\mathbf{t}]_\times\mathbf{R}\mathbf{X}_c.$$
Now take the dot product with **$\mathbf{X}_c'$** (fixing the typo in `Part-IIB-Notes/4F12.tex` L480–481, which writes $\mathbf{X}_c\cdot(\mathbf{t}\times\mathbf{X}_c')=0$ and $\lambda^2$ instead of $\lambda'\lambda$):
$$\mathbf{X}_c'^\top (\mathbf{t} \times \mathbf{X}_c') = 0 \implies \mathbf{X}_c'^\top [\mathbf{t}]_\times\mathbf{R}\mathbf{X}_c = 0 \implies \lambda'\lambda\,\mathbf{p}'^\top \mathbf{E}\,\mathbf{p} = 0.$$
Dividing by $\lambda'\lambda > 0$ yields the **epipolar constraint**:
$$\mathbf{p}'^\top \mathbf{E}\,\mathbf{p} = 0, \qquad \mathbf{E} \triangleq [\mathbf{t}]_\times \mathbf{R}.$$

**Epipole nullspaces & Huang–Faugeras characterization:**
- Right nullspace: camera 2's center satisfies $\mathbf{0} = \mathbf{R}\mathbf{X}_c + \mathbf{t} \implies \mathbf{p}_e \propto -\mathbf{R}^\top\mathbf{t}$, and $\mathbf{E}\mathbf{p}_e \propto [\mathbf{t}]_\times\mathbf{R}(-\mathbf{R}^\top\mathbf{t}) = -[\mathbf{t}]_\times\mathbf{t} = \mathbf{0}$.
- Left nullspace: $\mathbf{p}_e' \propto \mathbf{t}$, and $\mathbf{E}^\top\mathbf{p}_e' = \mathbf{R}^\top[\mathbf{t}]_\times^\top\mathbf{t} = -\mathbf{R}^\top(\mathbf{t}\times\mathbf{t}) = \mathbf{0}$.
- **Degrees of freedom & singular values:** Because $\mathbf{E} = [\mathbf{t}]_\times\mathbf{R}$ depends on 3 DoF for $\mathbf{R}$ and 3 DoF for $\mathbf{t}$ minus 1 for overall scale, $\mathbf{E}$ has **5 DoF**. Since $\mathbf{R}$ is orthogonal, $\mathbf{E}$ shares the singular values of $[\mathbf{t}]_\times$: **$(\sigma, \sigma, 0)$** (two equal nonzero singular values and one zero — the Huang–Faugeras necessary and sufficient condition!).

### 2. Fundamental Matrix, Normalized 8-Point Algorithm & Stereo Correspondence

Substituting $\mathbf{p} = \mathbf{K}^{-1}\tilde{\mathbf{x}}$ and $\mathbf{p}' = \mathbf{K}'^{-1}\tilde{\mathbf{x}}'$ into $\mathbf{p}'^\top\mathbf{E}\mathbf{p} = 0$ defines the **Fundamental matrix** $\mathbf{F}$ relating *uncalibrated* pixel coordinates:
$$\tilde{\mathbf{x}}'^\top \mathbf{F}\,\tilde{\mathbf{x}} = 0, \qquad \mathbf{F} \triangleq \mathbf{K}'^{-\top}\mathbf{E}\mathbf{K}^{-1}.$$
- **Epipolar lines:** $\tilde{\mathbf{l}}' = \mathbf{F}\tilde{\mathbf{x}}$ in image 2 (since $\tilde{\mathbf{x}}'^\top\tilde{\mathbf{l}}' = 0$), and $\tilde{\mathbf{l}} = \mathbf{F}^\top\tilde{\mathbf{x}}'$ in image 1.
- **Epipoles:** $\mathbf{F}\tilde{\mathbf{x}}_e = \mathbf{0}$ and $\mathbf{F}^\top\tilde{\mathbf{x}}_e' = \mathbf{0}$ (with $\tilde{\mathbf{x}}_e \sim \mathbf{K}\mathbf{p}_e$, $\tilde{\mathbf{x}}_e' \sim \mathbf{K}'\mathbf{p}_e'$).
- **Degrees of freedom:** **7 DoF** (9 entries minus 1 for overall scale minus 1 for the rank-2 constraint $\det\mathbf{F} = 0$).

**Hartley Normalized 8-Point Algorithm:** Each match $(u_i, v_i) \leftrightarrow (u_i', v_i')$ contributes one linear equation in the 9 row-major entries $\mathbf{f} = (f_{11}, f_{12}, f_{13}, f_{21}, f_{22}, f_{23}, f_{31}, f_{32}, f_{33})^\top$:
$$\begin{bmatrix} u_1'u_1 & u_1'v_1 & u_1' & v_1'u_1 & v_1'v_1 & v_1' & u_1 & v_1 & 1 \\ \vdots & \vdots & \vdots & \vdots & \vdots & \vdots & \vdots & \vdots & \vdots \\ u_N'u_N & u_N'v_N & u_N' & v_N'u_N & v_N'v_N & v_N' & u_N & v_N & 1 \end{bmatrix}\mathbf{f} = \mathbf{0}.$$
1. Apply Hartley isotropic normalization (§16.2.4): $\hat{\mathbf{x}}_i = \mathbf{T}\tilde{\mathbf{x}}_i$, $\hat{\mathbf{x}}_i' = \mathbf{T}'\tilde{\mathbf{x}}_i'$.
2. Build $\mathbf{A}\in\mathbb{R}^{N\times 9}$ ($N \ge 8$) from normalized coordinates and extract $\hat{\mathbf{f}}$ as the last right singular vector of $\mathbf{A}$; reshape to $\hat{\mathbf{F}} \in \mathbb{R}^{3\times 3}$.
3. **Rank-2 enforcement** (Eckart–Young optimal Frobenius projection): compute $\hat{\mathbf{F}} = \mathbf{U}\operatorname{diag}(\sigma_1, \sigma_2, \sigma_3)\mathbf{V}^\top$ and set the smallest singular value to zero: $\hat{\mathbf{F}}_2 = \mathbf{U}\operatorname{diag}(\sigma_1, \sigma_2, 0)\mathbf{V}^\top$.
4. **Unnormalize:** $\mathbf{F} = \mathbf{T}'^\top \hat{\mathbf{F}}_2 \mathbf{T}$ (guaranteed rank 2 since $\mathbf{T}, \mathbf{T}'$ are invertible).

*(For minimal $N = 7$ correspondences, enforcing $\det(\mathbf{F}_1 + \alpha\mathbf{F}_2) = 0$ on the 2D nullspace yields a cubic with 1 or 3 real solutions — useful inside RANSAC.)*

**Stereo correspondence constraints & 3-stage matching (`4F12`):**
1. *Epipolar constraint:* match lies on corresponding epipolar line.
2. *Uniqueness:* an opaque surface point produces at most one match per view.
3. *Ordering:* projections of opaque surface points preserve left–right order (violated by transparent objects or narrow foreground occluders creating a *forbidden zone*).
4. *Figural continuity:* matches along continuous edges/contours remain continuous.
5. *Disparity gradient:* smooth surfaces yield locally smooth disparity changes.

Standard matching proceeds in 3 stages: **(1) unguided matching** (NCC/SIFT seed matches) $\to$ **(2) robust epipolar estimation** (RANSAC 8-point $\mathbf{F}$) $\to$ **(3) guided matching** (restricting search to narrow bands along epipolar lines; optionally after **planar epipolar rectification** warps both images so epipolar lines become horizontal scanlines, `comp0137` Deck 16).

### 3. Metric 3D Reconstruction via SVD of $\mathbf{E}$, Triangulation & 4-Way Cheirality

Given $\mathbf{F}$ and known intrinsics $\mathbf{K}, \mathbf{K}'$, compute $\mathbf{E} = \mathbf{K}'^\top\mathbf{F}\mathbf{K}$. Let its SVD (after optionally replacing the two nonzero singular values by their average or $1$, and enforcing $\det\mathbf{U} = \det\mathbf{V} = +1$ by negating the third column if needed) be $\mathbf{E} = \mathbf{U}\operatorname{diag}(1, 1, 0)\mathbf{V}^\top$.

Define the orthogonal $90^\circ$ rotation $\mathbf{W}$ and skew-symmetric $\mathbf{Z}$:
$$\mathbf{W} = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \qquad \mathbf{Z} = \begin{bmatrix} 0 & 1 & 0 \\ -1 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}.$$
Direct multiplication confirms:
$$\mathbf{Z}\mathbf{W} = \operatorname{diag}(1, 1, 0), \qquad \mathbf{Z}\mathbf{W}^\top = \operatorname{diag}(-1, -1, 0), \qquad \mathbf{U}\mathbf{Z}\mathbf{U}^\top = \pm[\mathbf{u}_3]_\times,$$
where $\mathbf{u}_3$ is the third column of $\mathbf{U}$ (since $\mathbf{u}_3$ spans $\ker(\mathbf{U}\mathbf{Z}\mathbf{U}^\top)$ and $\|\mathbf{u}_3\|_2 = 1$). Because $\mathbf{E}$ is defined only up to sign, the **exact 4 valid $(\mathbf{R}, \mathbf{t})$ factorizations** (up to positive translation scale) are:
$$\mathbf{R} \in \bigl\{\mathbf{U}\mathbf{W}\mathbf{V}^\top,\; \mathbf{U}\mathbf{W}^\top\mathbf{V}^\top\bigr\}, \qquad \mathbf{t} \in \bigl\{+\mathbf{u}_3,\; -\mathbf{u}_3\bigr\}.$$
Setting $\mathbf{P} = \mathbf{K}[\mathbf{I}_3\mid\mathbf{0}]$ and $\mathbf{P}' = \mathbf{K}'[\mathbf{R}\mid\mathbf{t}]$ recovers the scene up to an unknown global **scale factor** (the true baseline length $\|\mathbf{t}\|_2$).

**Linear DLT triangulation:** Given a correspondence $\tilde{\mathbf{x}} \leftrightarrow \tilde{\mathbf{x}}'$ and camera pair $(\mathbf{P}, \mathbf{P}')$, the cross-product equations $\tilde{\mathbf{x}}\times(\mathbf{P}\tilde{\mathbf{X}}) = \mathbf{0}$ and $\tilde{\mathbf{x}}'\times(\mathbf{P}'\tilde{\mathbf{X}}) = \mathbf{0}$ yield the $4\times 4$ homogeneous system:
$$\begin{bmatrix} u\mathbf{p}_3^\top - \mathbf{p}_1^\top \\ v\mathbf{p}_3^\top - \mathbf{p}_2^\top \\ u'\mathbf{p}_3'^\top - \mathbf{p}_1'^\top \\ v'\mathbf{p}_3'^\top - \mathbf{p}_2'^\top \end{bmatrix}\tilde{\mathbf{X}} = \mathbf{0},$$
whose SVD nullspace vector $\tilde{\mathbf{X}}$ dehomogenizes to the 3D estimate $\mathbf{X} = (X_1/X_4, X_2/X_4, X_3/X_4)^\top$.

**4-way cheirality disambiguation:** Geometrically, the four $(\mathbf{R}, \pm\mathbf{t})$ pairs correspond to rotating camera 2 by $180^\circ$ about the baseline (twisted pair) and flipping the baseline direction. A visible 3D point $\mathbf{X}$ lies strictly **in front of both cameras** iff
$$Z_1 = X_z > 0 \qquad \text{AND} \qquad Z_2 = (\mathbf{R}\mathbf{X} + \mathbf{t})_z > 0.$$
In a noise-free view (and by majority vote across all inliers under noise), **exactly one** of the 4 candidates passes the cheirality test.

### 4. Bundle Adjustment

Linear triangulation and pairwise $\mathbf{E}$-decomposition minimize algebraic error rather than pixel measurement noise. **Bundle adjustment** jointly refines all $M$ camera parameterizations $\{\mathbf{P}_j\}_{j=1}^M$ and all $N$ 3D structure points $\{\mathbf{X}_i\}_{i=1}^N$ by minimizing total squared reprojection error:
$$\min_{\{\mathbf{P}_j\}, \{\mathbf{X}_i\}} \sum_{j=1}^M \sum_{i=1}^N v_{ij}\,\bigl\|\mathbf{x}_{ij} - \pi(\mathbf{P}_j\tilde{\mathbf{X}}_i)\bigr\|_2^2,$$
where $v_{ij} \in \{0, 1\}$ indicates visibility and $\pi(a,b,c) = (a/c, b/c)^\top$. Solved via damped Gauss–Newton / **Levenberg–Marquardt**, the normal matrix $\mathbf{J}^\top\mathbf{J} + \lambda\mathbf{I} = \begin{bmatrix}\mathbf{A}_{\mathrm{cam}} & \mathbf{B}\\ \mathbf{B}^\top & \mathbf{C}_{\mathrm{pt}}\end{bmatrix}$ has a **block-diagonal** point–point block $\mathbf{C}_{\mathrm{pt}}$ ($3\times 3$ blocks, independent across points!), enabling exact elimination via the **Schur complement** $(\mathbf{A}_{\mathrm{cam}} - \mathbf{B}\mathbf{C}_{\mathrm{pt}}^{-1}\mathbf{B}^\top)\Delta\mathbf{c} = \mathbf{g}_c - \mathbf{B}\mathbf{C}_{\mathrm{pt}}^{-1}\mathbf{g}_p$ at cost $\mathcal{O}(M^3 + N)$ instead of $\mathcal{O}((M+N)^3)$.

### 5. Projective Reconstruction & Affine Stereo

**Projective factorization of $\mathbf{F}$** (fixing `MLMI/4F12/04` Cell 8 typo $\mathbf{K}'^\top \to \mathbf{K}'^{-\top}$): Using the cofactor identity from §16.0.2 ($\mathbf{M}^{-\top}[\mathbf{t}]_\times = \det(\mathbf{M})^{-1}[\mathbf{M}\mathbf{t}]_\times\mathbf{M}$ with $\mathbf{M} = \mathbf{K}'$):
$$\mathbf{F} = \mathbf{K}'^{-\top}[\mathbf{t}]_\times\mathbf{R}\mathbf{K}^{-1} \propto [\mathbf{K}'\mathbf{t}]_\times (\mathbf{K}'\mathbf{R}\mathbf{K}^{-1}) = [\mathbf{e}']_\times \mathbf{M}_\infty,$$
where $\mathbf{e}' \sim \mathbf{K}'\mathbf{t}$ is the right epipole and $\mathbf{M}_\infty = \mathbf{K}'\mathbf{R}\mathbf{K}^{-1}$ is the infinite homography induced by the plane at infinity. Without knowing $\mathbf{K}, \mathbf{K}'$, any matrix $\mathbf{M} = [\mathbf{e}']_\times\mathbf{F} + \mathbf{e}'\mathbf{v}^\top$ (arbitrary $\mathbf{v}\in\mathbb{R}^3$) produces the same $\mathbf{F}$ (up to scale). Thus uncalibrated cameras $\mathbf{P}_0 = [\mathbf{I}_3\mid\mathbf{0}]$, $\mathbf{P}_0' = [\mathbf{M}\mid\mathbf{e}']$ reconstruct the 3D scene only up to a $4\times 4$ **projective ambiguity** $\mathbf{H} \in PGL(4)$ (**15 DoF**, since $(\mathbf{P}_0\mathbf{H}^{-1})(\mathbf{H}\tilde{\mathbf{X}}) = \mathbf{P}_0\tilde{\mathbf{X}}$):
$$\mathbf{P}\mathbf{H} = [\mathbf{I}_3\mid\mathbf{0}], \qquad \mathbf{P}'\mathbf{H} = [\mathbf{M}\mid\mathbf{e}'], \qquad \mathbf{H} = \begin{bmatrix} s\mathbf{R}_w & \mathbf{t}_w \\ \mathbf{0}^\top & 1 \end{bmatrix}\begin{bmatrix} \mathbf{K}^{-1} & \mathbf{0} \\ \mathbf{0}^\top & 1 \end{bmatrix}\begin{bmatrix} \mathbf{I}_3 & \mathbf{0} \\ \mathbf{v}^\top & 1 \end{bmatrix}.$$
This ambiguity is removed by knowing $\mathbf{K}, \mathbf{K}'$, scene parallelism/orthogonality constraints, or **5 known 3D scene points**.

**Affine stereo & affine fundamental matrix:** Under two affine cameras with camera 1 aligned to the world frame ($\mathbf{x} = \begin{bmatrix}p_{11} & 0 & 0 & p_{14}\\ 0 & p_{22} & 0 & p_{24}\end{bmatrix}\tilde{\mathbf{X}}$), solving for $(X, Y)$ in terms of $(u, v)$ and substituting into camera 2 yields:
$$\mathbf{x}' = \underbrace{\begin{bmatrix} p_{11}'\frac{u-p_{14}}{p_{11}} + p_{12}'\frac{v-p_{24}}{p_{22}} + p_{14}' \\ p_{21}'\frac{u-p_{14}}{p_{11}} + p_{22}'\frac{v-p_{24}}{p_{22}} + p_{24}' \end{bmatrix}}_{\mathbf{a}(\mathbf{x})} + Z\underbrace{\begin{bmatrix} p_{13}' \\ p_{23}' \end{bmatrix}}_{\mathbf{b}}.$$
Because $\mathbf{b}$ is independent of $\mathbf{x}$, **all epipolar lines in affine stereo are parallel** (epipoles lie at infinity). Equivalently, the **affine fundamental matrix** has the linear form (4 DoF):
$$\mathbf{F}_A = \begin{bmatrix} 0 & 0 & a \\ 0 & 0 & b \\ c & d & 1 \end{bmatrix}, \qquad \tilde{\mathbf{x}}'^\top\mathbf{F}_A\tilde{\mathbf{x}} = a u' + b v' + c u + d v + 1 = 0.$$

---

### Worked Example 16.5 — Epipolar Geometry, 4-Way SVD Reconstruction & Cheirality

1. **Canonical horizontal stereo pair:** Let $\mathbf{K} = \mathbf{K}' = \begin{bmatrix}500 & 0 & 320\\ 0 & 500 & 240\\ 0 & 0 & 1\end{bmatrix}$, $\mathbf{R} = \mathbf{I}_3$, and $\mathbf{t} = (-2, 0, 0)^\top$ (camera 2 shifted $+2$ along $+X$). Then:
   $$\mathbf{E} = [\mathbf{t}]_\times\mathbf{I}_3 = \begin{bmatrix}0 & 0 & 0\\ 0 & 0 & 2\\ 0 & -2 & 0\end{bmatrix}, \qquad \mathbf{F} = \mathbf{K}'^{-\top}\mathbf{E}\mathbf{K}^{-1} = \begin{bmatrix}0 & 0 & 0\\ 0 & 0 & 0.004\\ 0 & -0.004 & 0\end{bmatrix}.$$
   The 3D point $\mathbf{X} = (1, 0.5, 5)^\top$ gives normalized rays $\mathbf{p} = (0.2, 0.1, 1)^\top$, $\mathbf{p}' = (-0.2, 0.1, 1)^\top$ and pixels $\tilde{\mathbf{x}} = (420, 290, 1)^\top$, $\tilde{\mathbf{x}}' = (220, 290, 1)^\top$ (same scanline $v = v' = 290$!). Check: $\mathbf{p}'^\top\mathbf{E}\mathbf{p} = 0$, $\tilde{\mathbf{x}}'^\top\mathbf{F}\tilde{\mathbf{x}} = 0$, and the ideal epipole $\tilde{\mathbf{x}}_e = (1, 0, 0)^\top$ satisfies $\mathbf{F}\tilde{\mathbf{x}}_e = \mathbf{0}$.

2. **Non-parallel stereo 4-way SVD & cheirality test:** Let $\mathbf{R}_2 = \mathbf{R}_y(30^\circ)$ and $\mathbf{t}_2 = (-1.5, 0.2, 0.8)^\top$ ($\|\mathbf{t}_2\|_2 = 1.711724$, $\hat{\mathbf{t}}_2 = \mathbf{t}_2/\|\mathbf{t}_2\|_2$), with $\mathbf{E}_2 = [\hat{\mathbf{t}}_2]_\times\mathbf{R}_2$ (singular values $(1, 1, 0)$). A 3D point $\mathbf{X} = (0.5, -0.3, 4.0)^\top$ projects to $\mathbf{p}_1 = (0.125, -0.075, 1)^\top$ and $\mathbf{p}_2 = (0.23243, -0.02491, 1)^\top$, satisfying $\mathbf{p}_2^\top\mathbf{E}_2\mathbf{p}_1 = 0$.
   Extracting all 4 SVD candidates $(\mathbf{R}_c, \mathbf{t}_c)$ (with $\det\mathbf{U}=\det\mathbf{V}=+1$) and triangulating via the $4\times 4$ DLT system yields:

   | Candidate | $(\mathbf{R}_c, \mathbf{t}_c)$ | Triangulated $\hat{\mathbf{X}}$ (scaled) | $Z_1$ | $Z_2$ | In front of both? |
   |---|---|---|---|---|---|
   | 1 | $(\mathbf{U}\mathbf{W}\mathbf{V}^\top,\ +\mathbf{u}_3)$ | $(-1.3096,\ 0.7858,\ -10.4769)$ | $-10.4769$ | $+10.5138$ | False |
   | 2 | $(\mathbf{U}\mathbf{W}\mathbf{V}^\top,\ -\mathbf{u}_3)$ | $(+1.3096,\ -0.7858,\ +10.4769)$ | $+10.4769$ | $-10.5138$ | False |
   | **3** | **$({\mathbf{U}\mathbf{W}^\top\mathbf{V}^\top},\ +\mathbf{u}_3)$** | **$(+0.2921,\ -0.1753,\ +2.3368)$** | **$+2.3368$** | **$+2.3451$** | **True (Unique!)** |
   | 4 | $(\mathbf{U}\mathbf{W}^\top\mathbf{V}^\top,\ -\mathbf{u}_3)$ | $(-0.2921,\ +0.1753,\ -2.3368)$ | $-2.3368$ | $-2.3451$ | False |

   Check scale recovery: $\mathbf{X} / \|\mathbf{t}_2\|_2 = (0.5, -0.3, 4.0) / 1.711724 = (0.2921, -0.1753, 2.3368)$, matching Candidate 3 exactly (with rotation error $1.76\times 10^{-16}$ and unit-translation error $1.12\times 10^{-16}$)!

---

## `16.4` Generative RGB Segmentation (MoG) & Sequential Monte Carlo Tracking (Condensation Particle Filter)

### 1. Generative Pixel Classification with RGB Gaussian Mixtures (`comp0137` Deck 07, Lab 02, CW1)

To segment foreground pixels (e.g., skin or apples, $y_n = 1$) from background ($y_n = 0$) using RGB color observations $\mathbf{x}_n \in [0, 1]^3$, fit a separate $K_c$-component **Mixture of Gaussians (MoG)** to each class's training pixels:
$$p(\mathbf{x}_n \mid y_n = c;\, \boldsymbol{\theta}_c) = \sum_{k=1}^{K_c} \pi_{c,k}\,\mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_{c,k}, \boldsymbol{\Sigma}_{c,k}), \qquad \sum_{k=1}^{K_c} \pi_{c,k} = 1,\ \pi_{c,k} \ge 0.$$
*(Note: this follows the unified notation $\mathbf{x}_n, y_n, \boldsymbol{\theta}_c$ — inverting Prince's $\mathbf{x}/w/\boldsymbol{\phi}$.)* At inference time, apply Bayes' rule to compute the per-pixel foreground posterior:
$$P(y_n = 1 \mid \mathbf{x}_n) = \frac{p(\mathbf{x}_n \mid y_n = 1)\,P(y_n = 1)}{p(\mathbf{x}_n \mid y_n = 1)\,P(y_n = 1) + p(\mathbf{x}_n \mid y_n = 0)\,P(y_n = 0)}.$$
Always evaluate mixture densities in **log space** via log-sum-exp ($\ln p(\mathbf{x}_n\mid y_n=c) = \operatorname{logsumexp}_k[\ln\pi_{c,k} + \ln\mathcal{N}(\mathbf{x}_n\mid\boldsymbol{\mu}_{c,k},\boldsymbol{\Sigma}_{c,k})]$) and compute the binary posterior via the logistic sigmoid $\sigma(\ell_1 - \ell_0)$ where $\ell_c = \ln P(y=c) + \ln p(\mathbf{x}_n\mid y=c)$ — preventing `0 / 0 = NaN` underflow on outlier pixels!

**EM fitting recap & stability fixes** (full Free-Energy proof in **Ch. 08**):
- **E-step:** responsibilities $r_{nk} = \frac{\pi_k\mathcal{N}(\mathbf{x}_n\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}{\sum_{j=1}^K \pi_j\mathcal{N}(\mathbf{x}_n\mid\boldsymbol{\mu}_j,\boldsymbol{\Sigma}_j)}$ (computed via log-sum-exp).
- **M-step:** $N_k = \sum_{n=1}^N r_{nk}$, $\pi_k = N_k/N$, $\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_n r_{nk}\mathbf{x}_n$, $\boldsymbol{\Sigma}_k = \frac{1}{N_k}\sum_n r_{nk}(\mathbf{x}_n-\boldsymbol{\mu}_k)(\mathbf{x}_n-\boldsymbol{\mu}_k)^\top + \varepsilon\mathbf{I}_3$ (diagonal jitter $\varepsilon \approx 10^{-5}$ prevents singular collapse onto a single color).
- **Convergence:** Stop when the change in **log-likelihood** $|\mathcal{L}^{(t)} - \mathcal{L}^{(t-1)}| < \text{tol}$ (or $|\boldsymbol{\pi}^{(t)} - \boldsymbol{\pi}^{(t-1)}|_1 < \text{tol}$). *Never* compare normalized weights (summing to 1) against unnormalized responsibility counts $N_k$ (summing to $N$) — the `E-P0-27` bug in `practicalMixGauss_Apples.ipynb`!
- **Initialization:** Sample initial means from the data (not $\mathcal{N}(\mathbf{0}, \mathbf{I})$ outside $[0,1]^3$) and wrap covariance scaling in parentheses `(2.5 + 1.5 * rng.uniform()) * np.eye(d)` (fixing `E-P0-27` `MixGaussC` C17, where missing parentheses added `2.5` to off-diagonal entries!).

**ROC curve & AUC evaluation:** Thresholding $P(y_n=1\mid\mathbf{x}_n) \ge \tau$ yields $(\mathrm{TP}, \mathrm{FP}, \mathrm{TN}, \mathrm{FN})$ and rates $\mathrm{TPR}(\tau) = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$, $\mathrm{FPR}(\tau) = \frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}}$. Sweep thresholds $\tau$ in **descending** order (from $> 1$ down to $0$), so $\mathrm{FPR}$ increases monotonically from $0$ to $1$, include endpoints $(0,0)$ and $(1,1)$, and integrate with NumPy 2.x **`np.trapezoid(tpr, fpr)`** (never removed `np.trapz`, and never integrate over decreasing `fpr`, which negates the AUC — `E-P0-27`, `E-P1-04`!).

*(Bridge note on **Models for Shape**, `comp0137` Deck 17: Classical landmark-based shape modeling complements appearance segmentation via active contours/Snakes, Generalized Procrustes Analysis, and Active Shape Models/PPCA. Full SVD-ICP and statistical motion model derivations appear in **Ch. 25 [`M25`]** to avoid duplication.)*

### 2. Recursive Bayesian Filtering & Condensation Particle Filter (`comp0137` Deck 19, Lab 07, CW2)

Consider tracking a visual target with latent state $\mathbf{z}_t$ from video frames $\mathbf{x}_{1:t}$ under a first-order Markov state-space model (`M10`, `M13`):
- **Prediction (Chapman–Kolmogorov):**
  $$p(\mathbf{z}_t \mid \mathbf{x}_{1:t-1}) = \int p(\mathbf{z}_t \mid \mathbf{z}_{t-1})\,p(\mathbf{z}_{t-1} \mid \mathbf{x}_{1:t-1})\,d\mathbf{z}_{t-1}.$$
- **Update (Bayes' rule):**
  $$p(\mathbf{z}_t \mid \mathbf{x}_{1:t}) = \frac{p(\mathbf{x}_t \mid \mathbf{z}_t)\,p(\mathbf{z}_t \mid \mathbf{x}_{1:t-1})}{\int p(\mathbf{x}_t \mid \mathbf{z}_t)\,p(\mathbf{z}_t \mid \mathbf{x}_{1:t-1})\,d\mathbf{z}_t}.$$

When clutter, occlusion, or appearance ambiguity makes the measurement likelihood $p(\mathbf{x}_t\mid\mathbf{z}_t)$ strongly **multi-modal and non-Gaussian**, the Kalman filter's unimodal Gaussian collapses to the wrong mode (or averages between two modes). **Condensation** (*Conditional Density Propagation*, Isard & Blake 1996) — identical to the bootstrap particle filter (`M13`) — represents the filtering posterior as $M$ weighted particles $\{(\mathbf{z}_t^{(i)}, w_t^{(i)})\}_{i=1}^M$ with $\sum_{i=1}^M w_t^{(i)} = 1$:

$$\hat{p}(\mathbf{z}_t \mid \mathbf{x}_{1:t}) \approx \sum_{i=1}^M w_t^{(i)}\,\delta(\mathbf{z}_t - \mathbf{z}_t^{(i)}).$$

One Condensation iteration performs three steps:
1. **Selection (Resampling):** Draw $M$ ancestor indices $a_t^{(i)} \in \{0,\dots,M-1\}$ from $\mathrm{Cat}(w_{t-1}^{(0)},\dots,w_{t-1}^{(M-1)})$ using cumulative sum $c_j = \sum_{m=0}^j w_{t-1}^{(m)}$:
   - *Multinomial inverse-CDF:* draw $u^{(i)} \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0,1)$ and find the smallest $j$ with $c_j \ge u^{(i)}$ (`np.searchsorted`, $\mathcal{O}(M\log M)$, replacing the slow $\mathcal{O}(M^2)$ nested loop in `labB`).
   - *Systematic (low-variance) resampling:* draw a single $u_0 \sim \mathcal{U}(0, 1/M)$, set $u^{(i)} = u_0 + i/M$, and march a single pointer ($\mathcal{O}(M)$, strictly lower variance!).
2. **Drift + Diffusion (Motion Prediction):** Propagate each resampled ancestor through the dynamics:
   - *2D Brownian motion* (`labA`, state $\mathbf{z}_t = [r_t, c_t]^\top$):
     $$\mathbf{z}_t^{(i)} = \mathbf{z}_{t-1}^{(a_t^{(i)})} + \boldsymbol{\eta}_t^{(i)}, \qquad \boldsymbol{\eta}_t^{(i)} \sim \mathcal{N}(\mathbf{0}, \sigma_p^2\mathbf{I}_2).$$
   - *4D constant-velocity model* (`labB`, state $\mathbf{z}_t = [r_t, c_t, \dot{r}_t, \dot{c}_t]^\top$):
     $$\mathbf{z}_t^{(i)} = \begin{bmatrix} \mathbf{I}_2 & \mathbf{I}_2 \\ \mathbf{0} & \mathbf{I}_2 \end{bmatrix}\mathbf{z}_{t-1}^{(a_t^{(i)})} + \boldsymbol{\eta}_t^{(i)}, \qquad \boldsymbol{\eta}_t^{(i)} \sim \mathcal{N}\!\bigl(\mathbf{0}, \operatorname{diag}(\sigma_p^2, \sigma_p^2, \sigma_v^2, \sigma_v^2)\bigr).$$
3. **Measurement Weighting & Normalization:** Evaluate the non-negative likelihood map $L_t(r, c) \ge 0$ at each particle's sub-pixel position $(r_t^{(i)}, c_t^{(i)})$ using `scipy.interpolate.RegularGridInterpolator` (replacing removed `interp2d`, `E-P1-05`). Assign $\tilde{w}_t^{(i)} = L_t(r_t^{(i)}, c_t^{(i)})$ if in-bounds (else $0$), and normalize $w_t^{(i)} = \tilde{w}_t^{(i)} / \sum_j \tilde{w}_t^{(j)}$ (if the sum is $0$, reset uniformly to $1/M$ to recover from total occlusion). Monitor weight degeneracy via the **Effective Sample Size**:
   $$\mathrm{ESS}_t = \frac{1}{\sum_{i=1}^M (w_t^{(i)})^2} \in [1, M].$$

**Exact center-aligned padding for `cv2.matchTemplate`:** Given an image of shape $(H, W)$ and a template of shape $(T_h, T_w)$, `cv2.matchTemplate` outputs a correlation map of shape $(H - T_h + 1, W - T_w + 1)$ whose entry $(r, c)$ corresponds to placing the template's *top-left* corner at $(r, c)$ — i.e., its *center* at $(r + \lfloor T_h/2\rfloor, c + \lfloor T_w/2\rfloor)$. To restore exact $(H, W)$ center-aligned coordinates, pad with:
$$\text{pad\_top} = \lfloor T_h/2 \rfloor,\quad \text{pad\_bot} = T_h - 1 - \text{pad\_top},\quad \text{pad\_left} = \lfloor T_w/2 \rfloor,\quad \text{pad\_right} = T_w - 1 - \text{pad\_left}.$$
This fixes `E-P0-27` in `labB`, which padded by `(T_h, T_h)` and `(T_w, T_w)`, inflating the map to $(H + T_h + 1, W + T_w + 1)$ and shifting every particle lookup! Also clamp negative `TM_CCOEFF` outputs to `0.0` before normalizing.

**Combined Tracking + Planar AR Pipeline (`HW2_TrackingAndHomographies`):** Run 4 independent Condensation trackers for the corners $(\mathbf{x}_{\mathrm{LL}}, \mathbf{x}_{\mathrm{UL}}, \mathbf{x}_{\mathrm{UR}}, \mathbf{x}_{\mathrm{LR}})$ of a planar marker across frames $t = 0, \dots, T-1$. At each frame, take the weighted particle mean (or top-$k$ mode) of each corner, estimate the extrinsic pose $\mathbf{T}_t = [\mathbf{R}_t\mid\mathbf{t}_t]$ via `estimatePlanePose`, and project a 3D wireframe cube into the image with `projectiveCamera(K, T_t, X_cube)`.

---

### Worked Example 16.6 — RGB MoG Posterior, Sorted-FPR ROC/AUC & Condensation ESS

1. **2-component apple MoG vs. 1-component background:** Let $P(\text{apple}) = 0.3$, background $\mathcal{N}((0.2, 0.2, 0.8)^\top, 0.09\mathbf{I}_3)$, and apple mixture $0.6\,\mathcal{N}((0.8, 0.2, 0.1)^\top, 0.04\mathbf{I}_3) + 0.4\,\mathcal{N}((0.2, 0.7, 0.2)^\top, 0.04\mathbf{I}_3)$:
   - Red apple pixel $(0.75, 0.22, 0.12)^\top$: $p(\mathbf{x}\mid y=1) = 4.573335$, $p(\mathbf{x}\mid y=0) = 0.033488 \implies P(y=1\mid\mathbf{x}) = \mathbf{0.983201}$.
   - Green apple pixel $(0.25, 0.68, 0.22)^\top$: $p(\mathbf{x}\mid y=1) = 3.051480$, $p(\mathbf{x}\mid y=0) = 0.099492 \implies P(y=1\mid\mathbf{x}) = \mathbf{0.929301}$.
   - Blue sky pixel $(0.18, 0.25, 0.82)^\top$: $p(\mathbf{x}\mid y=1) = 0.002116$, $p(\mathbf{x}\mid y=0) = 2.308896 \implies P(y=1\mid\mathbf{x}) = \mathbf{0.000393}$.

2. **ROC–AUC sign bug (`E-P0-27`):** Given labels $y = (1, 1, 0, 1, 0)$ and scores $\hat{p} = (0.90, 0.70, 0.60, 0.40, 0.10)$:
   - *Buggy ascending thresholds* $\tau = (0.0, 0.2, 0.5, 0.65, 0.8, 1.0)$: $\mathrm{FPR} = (1.0, 0.5, 0.5, 0.0, 0.0, 0.0)$, $\mathrm{TPR} = (1.0, 1.0, 0.6667, 0.6667, 0.3333, 0.0) \implies \mathrm{trapezoid}(\mathrm{TPR}, \mathrm{FPR}) = \mathbf{-0.833333}$!
   - *Correct descending thresholds* $\tau = (1.0, 0.8, 0.65, 0.5, 0.2, 0.0)$: $\mathrm{FPR} = (0.0, 0.0, 0.0, 0.5, 0.5, 1.0)$, $\mathrm{TPR} = (0.0, 0.3333, 0.6667, 0.6667, 1.0, 1.0) \implies \mathrm{trapezoid}(\mathrm{TPR}, \mathrm{FPR}) = \mathbf{+0.833333} = 5/6$.

3. **One-step 4-particle Condensation update:** Suppose unnormalized weights are $\tilde{\mathbf{w}}_{t-1} = (2.0, 14.0, 3.0, 1.0)$ (sum $20.0$).
   - Normalized weights: $\mathbf{w}_{t-1} = (0.10, 0.70, 0.15, 0.05)$, CDF $\mathbf{c} = (0.10, 0.80, 0.95, 1.00)$.
   - Effective Sample Size: $\mathrm{ESS}_{t-1} = (0.01 + 0.49 + 0.0225 + 0.0025)^{-1} = 1/0.525 = \mathbf{1.904762}$ (less than half of $M=4$).
   - Systematic resampling with $u_0 = 0.03$: thresholds $(0.03, 0.28, 0.53, 0.78)$ select ancestor indices **`[0, 1, 1, 1]`**.
   - After motion propagation, if the new likelihood map returns $(0.5, 4.0, 1.5, 0.0)$ (sum $6.0$), normalized weights become $(0.083333, 0.666667, 0.250000, 0.000000)$ with $\mathrm{ESS}_t = \mathbf{1.945946}$.

---

## Companion Lab `L20` — RGB MoG Apple Segmentation & ROC/AUC

> **Sources:** `comp0137/cs-labs/02_PracticalMixGauss/practicalMixGauss{A,B,C}.ipynb`, `comp0137/coursework-1/practicalMixGauss_Apples.ipynb`
> **Stack:** Python 3.12 (`numpy`, `scipy`, `PIL`, `matplotlib`) — **`[RUNTIME UNVERIFIED — offline VM]`**
> **Errata Fixed in This Lab:** `E-P0-27` (`MixGaussC` C17 covariance init parentheses; `Apples` EM weight-vs-count convergence bug, `n_components=1` → $K \ge 3$, unsorted decreasing `fpr` negative AUC), `E-P1-04` (removed `np.trapz` → `np.trapezoid`).

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — Single-Gaussian Skin/Color Bayes Classifier (`MixGaussA`):**
   - Implement `fit_single_gaussian(data)` taking pixel matrix `data` of shape `(N, 3)` and returning `mean: (3,)` and `cov: (3, 3)` (using `reg * np.eye(3)` stability jitter).
   - Implement `gaussian_log_pdf(data, mean, cov)` using Cholesky factorization (avoiding raw `np.linalg.inv` and `np.linalg.det` underflow).
   - *Expected shapes:* `log_p: (N,)`.
   - *Hint:* For $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$, $\ln|\boldsymbol{\Sigma}| = 2\sum_i \ln L_{ii}$ and $(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \|\mathbf{L}^{-1}(\mathbf{x}-\boldsymbol{\mu})\|_2^2$.

2. **Milestone 2 — Log-Space Multivariate MoG EM (`MixGaussC` + `Apples`):**
   - Implement `fit_mog_em(data, n_components=3, max_iter=100, tol=1e-5, reg=1e-5, seed=0)` returning `{"weights": (K,), "means": (K, D), "covs": (K, D, D), "log_likes": list[float]}`.
   - Initialize means by sampling `K` distinct rows from `data`, and initialize covariances as `(2.5 + 1.5 * rng.uniform()) * diag_var` (parenthesized! Fixing `E-P0-27`).
   - Stop when `iteration > 0 and abs(ll - prev_ll) < tol` (fixing `E-P0-27` normalized-vs-unnormalized comparison!).
   - *Expected output:* `log_likes` is monotonically non-decreasing (up to `1e-6`), `weights.sum() ≈ 1.0`.

3. **Milestone 3 — Bayes Posterior Segmentation & Sorted-FPR ROC–AUC (`Apples`):**
   - Implement `segment_rgb_image(img_rgb, fg_model, bg_model, prior_fg=0.3)` returning posterior heatmap `post: (H, W)` in `[0, 1]` using log-sum-exp and logistic sigmoid (zero `0/0` NaNs!).
   - Implement `compute_roc_auc(y_true, y_score)` sweeping **descending** thresholds, appending endpoints `(0,0)` and `(1,1)`, and computing `auc = float(np.trapezoid(tpr, fpr))`.
   - Include `make_synthetic_apple_scene()` so you can verify everything without external apple photos.
   - *Separate verification check:* `0.0 <= auc <= 1.0`, monotonic EM log-likelihood, and `auc > 0.95` on the synthetic two-mode apple scene.

---

### Verification & Reference `SOLUTIONS` — Lab `L20`

*(Third-party runtime execution tagged `[RUNTIME UNVERIFIED — offline VM]`; syntax verified via `ast.parse` and `py_compile`.)*

```python
# L20_solutions.py — Reference solutions (numpy, scipy)
# [RUNTIME UNVERIFIED — offline VM]
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, logsumexp


def fit_single_gaussian(data: np.ndarray, reg: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Fit MLE Gaussian mean (D,) and regularized covariance (D, D) to data (N, D)."""
    data = np.asarray(data, dtype=float)
    n, d = data.shape
    mean = data.mean(axis=0)
    centered = data - mean
    cov = (centered.T @ centered) / max(n, 1) + reg * np.eye(d)
    return mean, cov


def gaussian_log_pdf(data: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Evaluate multivariate Normal log-density for batch data (N, D) via Cholesky."""
    data = np.asarray(data, dtype=float)
    d = data.shape[1]
    chol = np.linalg.cholesky(cov)
    diff = (data - mean).T  # (D, N)
    sol = solve_triangular(chol, diff, lower=True)  # (D, N)
    quad = np.sum(sol ** 2, axis=0)  # (N,)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)


def fit_mog_em(
    data: np.ndarray,
    n_components: int = 3,
    max_iter: int = 100,
    tol: float = 1e-5,
    reg: float = 1e-5,
    seed: int = 0,
) -> dict:
    """Log-space EM for a K-component MoG on data (N, D). Fixes E-P0-27."""
    data = np.asarray(data, dtype=float)
    n, d = data.shape
    if n_components < 1 or n_components > n:
        raise ValueError("n_components must lie in [1, N]")
    rng = np.random.default_rng(seed)

    # Data-driven initialization (avoids N(0, I) outside [0, 1]^3)
    init_idx = rng.choice(n, size=n_components, replace=False)
    means = data[init_idx].copy()  # (K, D)
    data_var = np.var(data, axis=0) + reg
    # Parenthesized scalar factor prevents off-diagonal corruption (MixGaussC C17 fix)
    covs = np.stack(
        [(1.0 + 0.5 * rng.uniform()) * np.diag(data_var) for _ in range(n_components)],
        axis=0,
    )  # (K, D, D)
    weights = np.full(n_components, 1.0 / n_components, dtype=float)  # (K,)
    log_likes: list[float] = []

    for iteration in range(max_iter):
        # E-step in log space
        log_weighted = np.empty((n, n_components), dtype=float)
        for k in range(n_components):
            log_weighted[:, k] = np.log(weights[k] + 1e-300) + gaussian_log_pdf(
                data, means[k], covs[k]
            )
        log_norm = logsumexp(log_weighted, axis=1, keepdims=True)  # (N, 1)
        ll = float(np.sum(log_norm))
        log_likes.append(ll)
        resp = np.exp(log_weighted - log_norm)  # (N, K)

        # M-step
        nk = resp.sum(axis=0)  # (K,)
        weights = nk / n
        for k in range(n_components):
            if nk[k] < 1e-8:
                # Re-seed collapsed component to a random data point
                means[k] = data[rng.integers(0, n)]
                covs[k] = np.diag(data_var)
                continue
            rk = resp[:, k]
            means[k] = (rk[:, None] * data).sum(axis=0) / nk[k]
            diff = data - means[k]
            covs[k] = (rk[:, None] * diff).T @ diff / nk[k] + reg * np.eye(d)

        # Proper log-likelihood convergence check (fixes Apples C7 weights-vs-counts bug)
        if iteration > 0 and abs(log_likes[-1] - log_likes[-2]) < tol:
            break

    return {"weights": weights, "means": means, "covs": covs, "log_likes": log_likes}


def mog_log_likelihood(data: np.ndarray, model: dict) -> np.ndarray:
    """Evaluate per-sample log p(x | model) for data (N, D)."""
    w = model["weights"]
    means = model["means"]
    covs = model["covs"]
    k_cnt = len(w)
    lw = np.empty((data.shape[0], k_cnt), dtype=float)
    for k in range(k_cnt):
        lw[:, k] = np.log(w[k] + 1e-300) + gaussian_log_pdf(data, means[k], covs[k])
    return logsumexp(lw, axis=1)


def segment_rgb_image(
    img_rgb: np.ndarray,
    fg_model: dict,
    bg_model: dict,
    prior_fg: float = 0.3,
) -> np.ndarray:
    """Return pixelwise posterior P(fg | x) of shape (H, W) with zero 0/0 underflow."""
    h, w, _ = img_rgb.shape
    pixels = img_rgb.reshape(-1, 3).astype(float)
    log_fg = np.log(prior_fg) + mog_log_likelihood(pixels, fg_model)
    log_bg = np.log(1.0 - prior_fg) + mog_log_likelihood(pixels, bg_model)
    post = expit(log_fg - log_bg)
    return post.reshape(h, w)


def compute_roc_auc(
    y_true: np.ndarray, y_score: np.ndarray, n_thresholds: int = 200
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ascending-FPR ROC curve and positive AUC via np.trapezoid (NumPy 2.x)."""
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    pos = max(int(np.sum(y_true == 1)), 1)
    neg = max(int(np.sum(y_true == 0)), 1)

    # Descending thresholds guarantee ascending FPR from 0 -> 1
    thresholds = np.linspace(1.0, 0.0, n_thresholds)
    fpr = [0.0]
    tpr = [0.0]
    for th in thresholds:
        pred = y_score >= th
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fpr.append(fp / neg)
        tpr.append(tp / pos)
    fpr.append(1.0)
    tpr.append(1.0)

    fpr_arr = np.asarray(fpr, dtype=float)
    tpr_arr = np.asarray(tpr, dtype=float)
    order = np.argsort(fpr_arr, kind="mergesort")
    fpr_arr, tpr_arr = fpr_arr[order], tpr_arr[order]
    auc = float(np.trapezoid(tpr_arr, fpr_arr))  # Replaces removed np.trapz
    return fpr_arr, tpr_arr, auc


def make_synthetic_apple_scene(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Self-contained synthetic RGB scene with red+green apples on blue/wood background."""
    rng = np.random.default_rng(seed)
    h, w = 80, 120
    img = np.zeros((h, w, 3), dtype=float)
    mask = np.zeros((h, w), dtype=int)
    # Background mixture (blue sky top, warm brown table bottom)
    img[:40] = np.clip(rng.normal([0.20, 0.30, 0.78], 0.08, size=(40, w, 3)), 0.0, 1.0)
    img[40:] = np.clip(rng.normal([0.42, 0.30, 0.18], 0.07, size=(40, w, 3)), 0.0, 1.0)
    yy, xx = np.ogrid[:h, :w]
    red_apple = (xx - 35) ** 2 + (yy - 45) ** 2 <= 16 ** 2
    green_apple = (xx - 82) ** 2 + (yy - 48) ** 2 <= 15 ** 2
    img[red_apple] = np.clip(rng.normal([0.82, 0.16, 0.12], 0.07, size=(int(red_apple.sum()), 3)), 0.0, 1.0)
    img[green_apple] = np.clip(rng.normal([0.20, 0.74, 0.18], 0.07, size=(int(green_apple.sum()), 3)), 0.0, 1.0)
    mask[red_apple | green_apple] = 1
    return img, mask


def verify_l20() -> dict:
    """Standalone verification suite for Lab L20."""
    train_img, train_mask = make_synthetic_apple_scene(seed=0)
    test_img, test_mask = make_synthetic_apple_scene(seed=1)

    fg_model = fit_mog_em(train_img[train_mask == 1], n_components=3, max_iter=60, seed=0)
    bg_model = fit_mog_em(train_img[train_mask == 0], n_components=3, max_iter=60, seed=1)

    assert abs(fg_model["weights"].sum() - 1.0) < 1e-12
    assert abs(bg_model["weights"].sum() - 1.0) < 1e-12
    fg_diffs = np.diff(fg_model["log_likes"])
    assert np.all(fg_diffs >= -1e-6), f"Non-monotonic EM LL: min diff={fg_diffs.min()}"

    post = segment_rgb_image(test_img, fg_model, bg_model, prior_fg=0.25)
    assert post.shape == test_mask.shape and np.all(np.isfinite(post))
    _, _, auc = compute_roc_auc(test_mask, post)
    assert 0.95 < auc <= 1.0, f"Unexpected AUC: {auc}"
    return {"auc": auc, "fg_iters": len(fg_model["log_likes"])}
```

---

## Companion Lab `L21` — DLT Homographies, Panorama, Planar AR Pose & Condensation Tracking

> **Sources:** `comp0137/cs-labs/06_Homographies/practical{1A,1B,2A,2B}.ipynb`, `comp0137/cs-labs/07_Condensation/lab{A,B}.ipynb`, `comp0137/coursework-2/HW2_{Practical7c,TrackingAndHomographies}.ipynb`
> **Stack:** Python 3.12 (`numpy`, `scipy.interpolate.RegularGridInterpolator`, `cv2`, `matplotlib`) — **`[RUNTIME UNVERIFIED — offline VM]`**
> **Errata Fixed in This Lab:** `E-P0-27` (`R[:, -2]` → `R[:, -1]` reflection flip in `2A/2B/HW2`; `labB` double-padding shift, negative `TM_CCOEFF` weights, `<= imgHeight`/`<= imgWidth` off-by-one bounds), `E-P1-05` (`scipy.interpolate.interp2d` → `RegularGridInterpolator`).

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — Normalized DLT Homography & Vectorized Panorama (`1A` + `1B`):**
   - Implement `normalize_points_2d(pts)` (`pts: (2, N)`), `solve_ax_equals_zero(A)`, and `calc_best_homography(pts1, pts2, normalize=True)` returning `H: (3, 3)`.
   - Implement `warp_and_stitch_panorama(canvas, src_img, H_canvas_to_src)` using vectorized homogeneous coordinates and `RegularGridInterpolator` (zero Python pixel loops!).
   - *Expected shapes:* `H: (3, 3)`, `A: (2*N, 9)`, reprojection error `< 1e-8` on noiseless correspondences.
   - *Hint:* Unnormalize via `T2_inv @ H_norm @ T1` and normalize so `H[-1, -1] = 1.0` when nonzero.

2. **Milestone 2 — Pinhole Projection & Fixed `estimate_plane_pose` AR Cube (`2A` + `2B`):**
   - Implement `projective_camera(K, T, X_world)` mapping `X_world: (3, N)` through `K: (3, 3)` and `T: (4, 4)` to `(2, N)`.
   - Implement `estimate_plane_pose(X_im, X_world, K)` returning `T: (4, 4)` with SVD Procrustes orthonormalization of `H[:, :2]`, **exact `if np.linalg.det(R) < 0: R[:, -1] *= -1` reflection guard** (`E-P0-27`), isotropic scale `0.5 * (norm(h1) + norm(h2))`, and `t[2] < 0` cheirality flip.
   - *Expected checks:* `abs(np.linalg.det(R) - 1.0) < 1e-10`, `||R.T @ R - I||_F < 1e-10`, `t[2] > 0`.

3. **Milestone 3 — Modernized Condensation Particle Filter & 4-Corner Planar AR Tracking (`labA`, `labB`, `HW2`):**
   - Implement `compute_template_likelihood(image, template, mask_upper_half=False)` with **exact center-aligned padding** (`pad_top = th // 2`, `pad_bot = th - 1 - pad_top`, etc. — fixing `E-P0-27` double-padding!) and non-negative clamp.
   - Implement `systematic_resample(weights, rng)` ($\mathcal{O}(M)$) and `condensation_step(...)` supporting both `mode="2d"` `(M, 2)` and `mode="4d_cv"` `(M, 4)` via `RegularGridInterpolator` (constructed **once per frame**, fixing `E-P1-05`!).
   - Wire 4 corner trackers into `track_planar_ar_sequence(...)` to project a 3D wireframe cube per frame.
   - *Separate verification check:* zero-weight fallback returns uniform `1/M`; synthetic moving blob tracked within `< 5 px` RMSE over 15 frames.

---

### Verification & Reference `SOLUTIONS` — Lab `L21`

*(Third-party runtime execution tagged `[RUNTIME UNVERIFIED — offline VM]`; syntax verified via `ast.parse` and `py_compile`.)*

```python
# L21_solutions.py — Reference solutions (numpy, scipy, cv2)
# [RUNTIME UNVERIFIED — offline VM]
import cv2 as cv
import numpy as np
from scipy.interpolate import RegularGridInterpolator


# --- Milestone 1: Normalized DLT Homography & Vectorized Panorama ---
def normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization for 2D Cartesian points of shape (2, N)."""
    pts = np.asarray(pts, dtype=float)
    centroid = pts.mean(axis=1, keepdims=True)  # (2, 1)
    shifted = pts - centroid
    mean_dist = np.mean(np.linalg.norm(shifted, axis=0))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0, 0]],
            [0.0, scale, -scale * centroid[1, 0]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    pts_hom = np.vstack([pts, np.ones((1, pts.shape[1]), dtype=float)])
    pts_norm = (T @ pts_hom)[:2, :]
    return pts_norm, T


def solve_ax_equals_zero(A: np.ndarray) -> np.ndarray:
    """Solve min ||A h||_2 subject to ||h||_2 = 1 via SVD right nullspace."""
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    h = Vt[-1, :]
    return h / np.linalg.norm(h)


def calc_best_homography(
    pts1_cart: np.ndarray, pts2_cart: np.ndarray, normalize: bool = True
) -> np.ndarray:
    """Compute 3x3 homography H mapping pts1_cart -> pts2_cart via (normalized) DLT."""
    pts1 = np.asarray(pts1_cart, dtype=float)
    pts2 = np.asarray(pts2_cart, dtype=float)
    n = pts1.shape[1]
    if n < 4:
        raise ValueError("DLT homography requires at least 4 point correspondences.")

    if normalize:
        p1, T1 = normalize_points_2d(pts1)
        p2, T2 = normalize_points_2d(pts2)
    else:
        p1, p2 = pts1, pts2
        T1 = T2 = np.eye(3, dtype=float)

    A = np.zeros((2 * n, 9), dtype=float)
    x, y = p1[0, :], p1[1, :]
    xp, yp = p2[0, :], p2[1, :]
    A[0::2, 0] = -x
    A[0::2, 1] = -y
    A[0::2, 2] = -1.0
    A[0::2, 6] = xp * x
    A[0::2, 7] = xp * y
    A[0::2, 8] = xp

    A[1::2, 3] = -x
    A[1::2, 4] = -y
    A[1::2, 5] = -1.0
    A[1::2, 6] = yp * x
    A[1::2, 7] = yp * y
    A[1::2, 8] = yp

    H_norm = solve_ax_equals_zero(A).reshape(3, 3)
    H = np.linalg.inv(T2) @ H_norm @ T1
    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]
    return H


def warp_and_stitch_panorama(
    canvas: np.ndarray, src_img: np.ndarray, H_canvas_to_src: np.ndarray
) -> np.ndarray:
    """Vectorized backward-warping panorama stitch using RegularGridInterpolator."""
    out = canvas.copy().astype(float)
    hc, wc = canvas.shape[:2]
    hs, ws = src_img.shape[:2]

    yy, xx = np.indices((hc, wc), dtype=float)
    coords = np.stack([xx.ravel(), yy.ravel(), np.ones(hc * wc, dtype=float)], axis=0)  # (3, H*W)
    proj = H_canvas_to_src @ coords
    denom = proj[2, :]
    valid_w = np.abs(denom) > 1e-9
    sx = np.where(valid_w, proj[0, :] / np.where(valid_w, denom, 1.0), -1.0)
    sy = np.where(valid_w, proj[1, :] / np.where(valid_w, denom, 1.0), -1.0)
    inside = valid_w & (sx >= 0.0) & (sx <= ws - 1.0) & (sy >= 0.0) & (sy <= hs - 1.0)

    interp = RegularGridInterpolator(
        (np.arange(hs, dtype=float), np.arange(ws, dtype=float)),
        src_img.astype(float),
        bounds_error=False,
        fill_value=0.0,
    )
    query = np.stack([sy[inside], sx[inside]], axis=-1)  # (M, 2) in (row, col)
    out_flat = out.reshape(-1, src_img.shape[2]) if src_img.ndim == 3 else out.reshape(-1)
    out_flat[inside] = interp(query)
    return out


# --- Milestone 2: Pinhole Camera & Fixed estimate_plane_pose ---
def projective_camera(K: np.ndarray, T: np.ndarray, X_world: np.ndarray) -> np.ndarray:
    """Project 3D points X_world (3, N) via intrinsics K (3, 3) and extrinsics T (4, 4)."""
    n = X_world.shape[1]
    X_hom = np.vstack([X_world.astype(float), np.ones((1, n), dtype=float)])  # (4, N)
    X_cam = (T @ X_hom)[:3, :]  # (3, N)
    x_hom = K @ X_cam  # (3, N)
    return x_hom[:2, :] / x_hom[2:3, :]


def estimate_plane_pose(X_im: np.ndarray, X_world: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Estimate extrinsic pose T (4, 4) of plane Z=0 relative to camera. Fixes E-P0-27."""
    n = X_im.shape[1]
    X_im_hom = np.vstack([X_im.astype(float), np.ones((1, n), dtype=float)])
    X_cam_hom = np.linalg.inv(K) @ X_im_hom
    X_cam_cart = X_cam_hom[:2, :] / X_cam_hom[2:3, :]

    H = calc_best_homography(X_world[:2, :], X_cam_cart, normalize=True)

    # Procrustes orthonormalization of first two columns of H
    U, _, Vt = np.linalg.svd(H[:, :2], full_matrices=False)  # U: (3, 2), Vt: (2, 2)
    R12 = U @ Vt  # (3, 2)
    r3 = np.cross(R12[:, 0], R12[:, 1])
    R = np.column_stack([R12, r3])  # (3, 3)

    # Correct reflection guard: flip LAST column (NOT -2!) — E-P0-27 fix
    if np.linalg.det(R) < 0.0:
        R[:, -1] *= -1.0

    # Positive isotropic scale factor
    scale = 0.5 * (np.linalg.norm(H[:, 0]) + np.linalg.norm(H[:, 1]))
    t = H[:, 2] / max(scale, 1e-12)

    # Cheirality check: ensure plane lies in front of camera (t_z > 0)
    if t[2] < 0.0:
        R[:, 0:2] *= -1.0
        t = -t

    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# --- Milestone 3: Condensation Particle Filter & 4-Corner AR Tracking ---
def compute_template_likelihood(
    image: np.ndarray, template: np.ndarray, mask_upper_half: bool = False
) -> np.ndarray:
    """Exact center-aligned non-negative TM_CCOEFF likelihood map of shape (H, W)."""
    resp = cv.matchTemplate(image, template, cv.TM_CCOEFF).astype(float)
    if mask_upper_half:
        resp[: resp.shape[0] // 2, :] = 0.0
    resp = np.maximum(resp, 0.0)

    # Exact center-aligned padding (fixes labB double-padding bug — E-P0-27)
    th, tw = template.shape[:2]
    pad_top = th // 2
    pad_bot = th - 1 - pad_top
    pad_left = tw // 2
    pad_right = tw - 1 - pad_left
    padded = np.pad(resp, ((pad_top, pad_bot), (pad_left, pad_right)), mode="constant")
    return cv.GaussianBlur(padded, (9, 9), sigmaX=2.0)


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """O(M) low-variance systematic resampling returning ancestor indices (M,)."""
    m = len(weights)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / m)
    positions = u0 + np.arange(m, dtype=float) / m
    return np.searchsorted(cdf, positions, side="right").clip(0, m - 1)


def condensation_step(
    particles: np.ndarray,
    weights: np.ndarray,
    likelihood_map: np.ndarray,
    motion_std_pos: float,
    motion_std_vel: float,
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """One Condensation filter step (row, col[, drow, dcol]). Fixes E-P0-27 & E-P1-05."""
    h, w = likelihood_map.shape
    m = particles.shape[0]

    # 1. Selection (systematic resampling)
    ancestors = systematic_resample(weights, rng)
    particles_new = particles[ancestors].copy()

    # 2. Drift + diffusion
    if mode == "2d":
        particles_new[:, :2] += motion_std_pos * rng.standard_normal((m, 2))
    elif mode == "4d_cv":
        particles_new[:, :2] += particles_new[:, 2:4] + motion_std_pos * rng.standard_normal((m, 2))
        particles_new[:, 2:4] += motion_std_vel * rng.standard_normal((m, 2))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # 3. Measurement weighting via RegularGridInterpolator (replaces interp2d)
    interp = RegularGridInterpolator(
        (np.arange(h, dtype=float), np.arange(w, dtype=float)),
        likelihood_map.astype(float),
        bounds_error=False,
        fill_value=0.0,
    )
    in_bounds = (
        (particles_new[:, 0] >= 0.0)
        & (particles_new[:, 0] <= h - 1.0)
        & (particles_new[:, 1] >= 0.0)
        & (particles_new[:, 1] <= w - 1.0)
    )
    new_weights = np.zeros(m, dtype=float)
    new_weights[in_bounds] = np.maximum(interp(particles_new[in_bounds, :2]), 0.0)

    w_sum = float(np.sum(new_weights))
    if w_sum > 1e-15:
        new_weights /= w_sum
    else:
        new_weights.fill(1.0 / m)  # Occlusion/degeneracy recovery
    ess = float(1.0 / np.sum(new_weights ** 2))
    return particles_new, new_weights, ess


def track_planar_ar_sequence(
    frames: list[np.ndarray],
    corner_templates: dict[str, np.ndarray],
    X_plane: np.ndarray,
    X_cube: np.ndarray,
    K: np.ndarray,
    n_particles: int = 800,
    seed: int = 0,
) -> list[dict]:
    """Track 4 planar corners (LL, UL, UR, LR) and project wireframe AR cube per frame."""
    rng = np.random.default_rng(seed)
    order = ("ll", "ul", "ur", "lr")
    h, w = frames[0].shape[:2]

    state = {}
    for key in order:
        parts = np.column_stack(
            [
                rng.uniform(0.0, h - 1.0, size=n_particles),
                rng.uniform(0.0, w - 1.0, size=n_particles),
                5.0 * rng.standard_normal(n_particles),
                5.0 * rng.standard_normal(n_particles),
            ]
        )
        state[key] = (parts, np.full(n_particles, 1.0 / n_particles, dtype=float))

    results = []
    for frame in frames:
        corners_xy = np.zeros((2, 4), dtype=float)
        ess_map = {}
        for idx, key in enumerate(order):
            lik = compute_template_likelihood(frame, corner_templates[key])
            parts, weights, ess = condensation_step(
                state[key][0], state[key][1], lik,
                motion_std_pos=4.0, motion_std_vel=4.0, mode="4d_cv", rng=rng,
            )
            state[key] = (parts, weights)
            est_rc = weights @ parts[:, :2]
            corners_xy[:, idx] = [est_rc[1], est_rc[0]]  # (x=col, y=row)
            ess_map[key] = ess

        T_est = estimate_plane_pose(corners_xy, X_plane, K)
        cube_2d = projective_camera(K, T_est, X_cube)
        results.append({"corners_xy": corners_xy, "T": T_est, "cube_2d": cube_2d, "ess": ess_map})
    return results


def verify_l21() -> dict:
    """Standalone verification suite for Lab L21 (homography, pose, Condensation)."""
    K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
    X_plane = np.array([[-50, -50, 50, 50, 0], [50, -50, -50, 50, 0], [0, 0, 0, 0, 0]], dtype=float)
    phi = np.deg2rad(20.0)
    T_true = np.eye(4)
    T_true[:3, :3] = [[np.cos(phi), 0.0, np.sin(phi)], [0.0, 1.0, 0.0], [-np.sin(phi), 0.0, np.cos(phi)]]
    T_true[:3, 3] = [15.0, -10.0, 200.0]

    x_im = projective_camera(K, T_true, X_plane)
    T_est = estimate_plane_pose(x_im, X_plane, K)
    R_est, t_est = T_est[:3, :3], T_est[:3, 3]
    assert abs(np.linalg.det(R_est) - 1.0) < 1e-10
    assert np.linalg.norm(R_est.T @ R_est - np.eye(3)) < 1e-10
    assert t_est[2] > 0.0
    reproj_err = float(np.max(np.linalg.norm(projective_camera(K, T_est, X_plane) - x_im, axis=0)))
    assert reproj_err < 1e-8

    # Synthetic moving Gaussian blob test for Condensation (no OpenCV needed)
    rng = np.random.default_rng(7)
    h, w, m = 64, 64, 400
    yy, xx = np.mgrid[0:h, 0:w]
    parts = np.column_stack([rng.uniform(0, h - 1, m), rng.uniform(0, w - 1, m), np.zeros((m, 2))])
    weights = np.full(m, 1.0 / m)
    for t in range(15):
        true_rc = np.array([20.0 + 1.5 * t, 15.0 + 2.0 * t])
        lik = np.exp(-0.5 * ((yy - true_rc[0]) ** 2 + (xx - true_rc[1]) ** 2) / 16.0)
        parts, weights, _ = condensation_step(parts, weights, lik, 2.5, 1.0, "4d_cv", rng)
    est_rc = weights @ parts[:, :2]
    track_err = float(np.linalg.norm(est_rc - np.array([20.0 + 1.5 * 14, 15.0 + 2.0 * 14])))
    assert track_err < 5.0, f"Tracking error too large: {track_err}"
    return {"reproj_err": reproj_err, "track_err_px": track_err}
```

---

## `16.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! — Seven Classic Exam & Implementation Traps (`M16`)**
> 1. **`det(R) < 0` reflection flip (`E-P0-27`):** Always flip `R[:, -1] *= -1`, *never* `R[:, -2] *= -1`. Flipping column 2 corrupts an estimated rotation axis instead of inverting orientation.
> 2. **`interp2d` removal (`E-P1-05`):** `scipy.interpolate.interp2d` was removed in SciPy 1.14. Use `RegularGridInterpolator((row_grid, col_grid), map_2d)` with `(row, col)` queries.
> 3. **`np.trapz` removal & negative AUC (`E-P0-27`, `E-P1-04`):** NumPy 2.0 removed `np.trapz` (use `np.trapezoid`), and sweeping ROC thresholds ascending makes `fpr` decrease from 1 to 0, producing a negative AUC unless sorted ascending!
> 4. **Template-matching double padding (`E-P0-27`):** `cv2.matchTemplate` shrinks by `(T_h - 1, T_w - 1)`, *not* `(2T_h, 2T_w)`. Pad by `(T_h//2, T_h - 1 - T_h//2)` vertically and analogously horizontally, and clamp negative `TM_CCOEFF` values to `0.0`.
> 5. **RQ vs. QR camera decomposition:** $\mathbf{M} = \mathbf{K}\mathbf{R}$ has upper-triangular $\mathbf{K}$ on the *left* and orthogonal $\mathbf{R}$ on the *right* — use **RQ** (via QR of $\mathbf{M}^{-1}$), not raw `qr(M)`!
> 6. **Missing square in Harris score (`E-P0-13`):** $M_c = \det(\mathbf{A}) - \kappa\,(\operatorname{tr}\mathbf{A})^2$, **not** $\det(\mathbf{A}) - \kappa\operatorname{tr}(\mathbf{A})$. Omitting the square destroys scale invariance and floods edges with false corners.
> 7. **Prince (`comp0137`) notation inversion:** In `comp0137` sources, $\mathbf{x}$ is the image, $w$ is the world state/label, and $\boldsymbol{\phi}$ denotes parameters. Always translate to $\mathbf{x}_n$/$I$, $y_n$/$\mathbf{z}_t$, and $\boldsymbol{\theta}$ before mixing derivations with `MLMI/4F12`.

### Q1 *(Gaussian Truncation & Separable Speedup)*
A 2D Gaussian smoothing kernel with $\sigma = 2.5$ is truncated so discarded samples are $< 10^{-3}$ of the central peak. Find the smallest integer half-width $n$, the kernel size $K = 2n+1$, the per-pixel multiply–add count for direct vs. separable 2D convolution, and the speedup ratio.

**Worked Answer:**
Require $\exp(-n^2/(2\sigma^2)) < 10^{-3} \iff n > 2.5\sqrt{2\ln 1000} = 2.5 \times 3.716922 = 9.292305$. Thus $n = \mathbf{10}$, kernel size $K = 2(10)+1 = \mathbf{21}$. Direct 2D convolution requires $21^2 = \mathbf{441}$ mult-adds/pixel; separable filtering requires $2 \times 21 = \mathbf{42}$ mult-adds/pixel, a speedup of $441/42 = \mathbf{10.5\times}$.

### Q2 *(Harris Corner Score & Eigenvalue Ratio)*
Given structure tensor $\mathbf{A} = \begin{bmatrix}16 & 4\\ 4 & 4\end{bmatrix}$ and $\kappa = 0.05$, compute $\det(\mathbf{A})$, $\operatorname{tr}(\mathbf{A})$, the eigenvalues $\lambda_1, \lambda_2$, the Harris score $M_c$, the anisotropy ratio $r = \lambda_2/\lambda_1$, and verify whether $r < r_{\max}(0.05)$.

**Worked Answer:**
$\det(\mathbf{A}) = 64 - 16 = \mathbf{48}$, $\operatorname{tr}(\mathbf{A}) = 16 + 4 = \mathbf{20}$. Eigenvalues solve $\lambda^2 - 20\lambda + 48 = 0$: $\lambda = 10 \pm \sqrt{52}$, so $\lambda_1 = \mathbf{2.788897}$, $\lambda_2 = \mathbf{17.211103}$.
$$M_c = 48 - 0.05 \times 20^2 = 48 - 20 = \mathbf{+28.0} > 0\quad (\text{corner}).$$
Check ratio: $r = 17.211103 / 2.788897 = \mathbf{6.171293}$. Max ratio at $\kappa = 0.05$ solves $r^2 - 18r + 1 = 0 \implies r_{\max} = 9 + \sqrt{80} = \mathbf{17.944272}$. Indeed $r = 6.171 < 17.944 \iff M_c > 0$.

### Q3 *(LoG Blob Scale & DoG Incremental Blur)*
A bright circular blob has radius $R = 8$ pixels. What LoG scale $\sigma$ maximizes the scale-normalized response $\sigma^2\nabla^2 G_\sigma$ at its center? Separately, in a DoG octave with $s = 4$ intervals and $\sigma_0 = 1.0$, find the first incremental blur $\sigma_{k_0}$.

**Worked Answer:**
The radial zero-crossing of $\nabla^2 G_\sigma(r)$ lies at $r = \sqrt{2}\sigma$, so matching $R = 8$ requires $\sigma = 8/\sqrt{2} = 4\sqrt{2} \approx \mathbf{5.656854}$ pixels. For $s = 4, \sigma_0 = 1.0$:
$$\sigma_{k_0} = \sigma_0\sqrt{2^{2/4} - 1} = \sqrt{\sqrt{2} - 1} \approx \mathbf{0.643594}.$$

### Q4 *(Cross-Ratio Invariance)*
Verify that the cross-ratio of four collinear points $X = (1, 2, 4, 9)$ is unchanged under the 1D projective map $l(X) = \frac{3X - 1}{X + 2}$.

**Worked Answer:**
$$\mathrm{CR}(X) = \frac{(9-1)(4-2)}{(9-2)(4-1)} = \frac{8 \times 2}{7 \times 3} = \frac{16}{21} \approx \mathbf{0.761905}.$$
Mapped coordinates: $l = (2/3,\ 5/4,\ 11/6,\ 26/11) \approx (0.666667,\ 1.250000,\ 1.833333,\ 2.363636)$. Computing:
$$\mathrm{CR}(l) = \frac{(26/11 - 2/3)(11/6 - 5/4)}{(26/11 - 5/4)(11/6 - 2/3)} = \frac{(56/33)(7/12)}{(49/44)(7/6)} = \frac{16}{21} \approx \mathbf{0.761905}.$$

### Q5 *(Conic Projection)*
Compute the projected conic matrix $\mathbf{C}'$ of the unit circle $X^2 + Y^2 - 1 = 0$ under the shear-and-scale homography $\mathbf{H} = \begin{bmatrix}2 & 1 & 0\\ 0 & 1 & 0\\ 0 & 0 & 1\end{bmatrix}$, and verify the transformed boundary points $\mathbf{H}(1,0,1)^\top$ and $\mathbf{H}(0,1,1)^\top$.

**Worked Answer:**
$\mathbf{C} = \operatorname{diag}(1, 1, -1)$ and $\mathbf{H}^{-1} = \begin{bmatrix}0.5 & -0.5 & 0\\ 0 & 1 & 0\\ 0 & 0 & 1\end{bmatrix}$. Hence:
$$\mathbf{C}' = \mathbf{H}^{-\top}\mathbf{C}\mathbf{H}^{-1} = \begin{bmatrix}0.5 & 0 & 0\\ -0.5 & 1 & 0\\ 0 & 0 & 1\end{bmatrix}\begin{bmatrix}0.5 & -0.5 & 0\\ 0 & 1 & 0\\ 0 & 0 & -1\end{bmatrix} = \begin{bmatrix}0.25 & -0.25 & 0\\ -0.25 & 1.25 & 0\\ 0 & 0 & -1\end{bmatrix}.$$
Check: $(2,0,1)^\top \mapsto 0.25(4) - 1 = 0$; $(1,1,1)^\top \mapsto 0.25 - 0.5 + 1.25 - 1 = 0$.

### Q6 *(Camera Center & Translation Recovery)*
A camera matrix is $\mathbf{P} = [\mathbf{M}\mid\mathbf{p}_4]$ with $\mathbf{M} = \mathbf{K} = \begin{bmatrix}500 & 0 & 250\\ 0 & 500 & 200\\ 0 & 0 & 1\end{bmatrix}$ ($\mathbf{R}=\mathbf{I}_3$) and $\mathbf{p}_4 = (-1000, 500, 10)^\top$. Recover the translation $\mathbf{t}$ and optical center $\mathbf{C}_{\mathrm{cam}}$.

**Worked Answer:**
Since $\mathbf{R} = \mathbf{I}_3$, $\mathbf{t} = \mathbf{K}^{-1}\mathbf{p}_4$: from row 3, $t_z = 10$; from row 1, $500 t_x + 250(10) = -1000 \implies t_x = -7$; from row 2, $500 t_y + 200(10) = 500 \implies t_y = -3$. Hence $\mathbf{t} = \mathbf{(-7, -3, 10)^\top}$ and $\mathbf{C}_{\mathrm{cam}} = -\mathbf{R}^\top\mathbf{t} = \mathbf{(7, 3, -10)^\top}$. Verify: $\mathbf{M}\mathbf{C}_{\mathrm{cam}} + \mathbf{p}_4 = \mathbf{0}$.

### Q7 *(RANSAC Trials: Homography vs. 7-Point & 8-Point $\mathbf{F}$)*
With outlier fraction $\varepsilon = 0.40$ and required confidence $p = 0.99$, compare the minimum RANSAC trial count for a 4-point homography, 7-point fundamental matrix, and 8-point fundamental matrix.

**Worked Answer:**
Using $N_{\mathrm{iter}} = \lceil \ln(0.01) / \ln(1 - 0.6^s) \rceil$:
- $s = 4$ (homography): $33.1779 \implies \mathbf{34}$ trials.
- $s = 7$ (7-pt $\mathbf{F}$): $162.1945 \implies \mathbf{163}$ trials.
- $s = 8$ (8-pt $\mathbf{F}$): $271.8709 \implies \mathbf{272}$ trials.

### Q8 *(Essential Matrix Singular Values & Nullspace)*
For a vertical pure translation $\mathbf{t} = (0, 3, 0)^\top$ and $\mathbf{R} = \mathbf{I}_3$, write down the unit-normalized Essential matrix $\mathbf{E}$, its singular values, and both epipoles.

**Worked Answer:**
Normalizing $\hat{\mathbf{t}} = (0, 1, 0)^\top$ gives:
$$\mathbf{E} = [\hat{\mathbf{t}}]_\times = \begin{bmatrix}0 & 0 & 1\\ 0 & 0 & 0\\ -1 & 0 & 0\end{bmatrix}.$$
Its singular values are $(1, 1, 0)$, its right epipole (solving $\mathbf{E}\mathbf{p}_e = \mathbf{0}$) is $\mathbf{p}_e \propto (0, 1, 0)^\top$, and its left epipole ($\mathbf{E}^\top\mathbf{p}_e' = \mathbf{0}$) is $\mathbf{p}_e' \propto (0, 1, 0)^\top$.

### Q9 *(Affine Fundamental Matrix)*
Given $\mathbf{F}_A = \begin{bmatrix}0 & 0 & 1\\ 0 & 0 & -2\\ 3 & -6 & 4\end{bmatrix}$, show that every epipolar line in image 2 has identical slope and find the right epipole $\tilde{\mathbf{x}}_e'$.

**Worked Answer:**
For any point $\tilde{\mathbf{x}} = (u, v, 1)^\top$ in image 1, the epipolar line in image 2 is $\tilde{\mathbf{l}}' = \mathbf{F}_A\tilde{\mathbf{x}} = (1, -2, 3u - 6v + 4)^\top$, i.e., $u' - 2v' + (3u - 6v + 4) = 0$. Its normal $(1, -2)^\top$ is independent of $(u, v)$, giving constant slope $dv'/du' = \mathbf{1/2}$. All parallel lines meet at the ideal right epipole $\tilde{\mathbf{x}}_e' = (2, 1, 0)^\top$ (check: $\mathbf{F}_A^\top\tilde{\mathbf{x}}_e' = \mathbf{0}$).

### Q10 *(ROC–AUC & Particle Filter Degeneracy)*
(a) Compute exact ROC–AUC for labels $y = (1, 0, 1, 0)$ and scores $\hat{p} = (0.8, 0.6, 0.5, 0.2)$ using descending thresholds $(1.0, 0.7, 0.55, 0.3, 0.0)$. (b) A 4-particle Condensation filter has weights $(0.5, 0.5, 0.0, 0.0)$; compute its ESS.

**Worked Answer:**
- (a) At thresholds $(1.0, 0.7, 0.55, 0.3, 0.0)$: $\mathrm{FPR} = (0.0, 0.0, 0.5, 0.5, 1.0)$, $\mathrm{TPR} = (0.0, 0.5, 0.5, 1.0, 1.0)$. Trapezoidal integral: $0.5(0.5+0.5)(0.5) + 0.5(1.0+1.0)(0.5) = 0.25 + 0.50 = \mathbf{0.75}$.
- (b) $\mathrm{ESS} = \frac{1}{0.5^2 + 0.5^2 + 0 + 0} = \frac{1}{0.5} = \mathbf{2.0}$.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F12_Computer_Vision/` | **4 notebooks:** `01_Introduction.ipynb`, `02_Feature_Extraction_and_Description.ipynb`, `03_Projection.ipynb`, `04_Stereo_Vision_and_Multiview_Geometry.ipynb` | `05_Neural_Networks_for_Computer_Vision.ipynb` (Ch. 17), 20 PNGs in `images/`, `.ipynb_checkpoints/` |
| `Part-IIB-Notes/` | **1 `.tex` file:** `4F12.tex` (634 lines; §1–§3 lines 1–568 used, §4 lines 570–634 deferred to Ch. 17) | `4F12.pdf` (1.04 MB), 11 PNGs in `figures/4F12/` |
| `ucl-machine-learning-msc/comp0137-machine-vision/` | **13 unique M16 notebooks** (`cs-labs/02_PracticalMixGauss/practicalMixGauss{A,B,C,D}.ipynb`, `06_Homographies/practical{1A,1B,2A,2B}.ipynb`, `07_Condensation/lab{A,B}.ipynb`, `coursework-1/practicalMixGauss_Apples.ipynb`, `coursework-2/HW2_{Practical7c,TrackingAndHomographies}.ipynb`) + **6 PPTX slide decks** via OOXML (`07`, `14`, `15plus`, `16`, `17`, `19`) | **10 SHA-256 byte-identical duplicate notebooks** in `coursework-{1,2}/` (deduplicated); `07_Modeling_Complex_Densities.pptx` contains **1 `[IMAGE-TRAPPED / UNVERIFIED]` `.emf`** (`ppt/media/image74.emf`); 7 PDFs (`MoGCribSheet.pdf` ×2 dup, `machinevision-HW1.pdf`, `comp0137-coursework2-question.pdf`, `comp0137-cheatsheet.pdf`, `comp0137-lec-notes-melodie-v1/v2.pdf`, `E-P1-15`); `LoadApplesScript.m` (MATLAB ref); `Attributions.txt` ×2; binary images/data (`.jpg`, `.png`, `.jpeg`, `.mat`, `.npy`, `.DS_Store`, `.pyc`, `__MACOSX` forks); out-of-scope labs (`01,03,04,05,08,09`) & decks (`02–06,08–11,21–25`) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Resolution in Chapter 16 |
|---|---|---|
| `E-P0-13` | `MLMI/4F12/02_Feature_Extraction_and_Description.ipynb` C4 | Restored square in Harris score: $M_c = \det(\mathbf{A}) - \kappa\,(\operatorname{tr}\mathbf{A})^2$ (§16.1.3, Worked Ex. 16.2 shows edge score drops from $+95.96$ false positive to $-308.04$). |
| `E-P0-27` | `comp0137/` (`06/practical2A,2B`, `HW2_TrackingAndHomographies`, `CW1/Apples`, `02/MixGaussC` C17, `07/labB`) | Fixed `R[:, -2]` → `R[:, -1]` reflection flip (`L21`, Worked Ex. 16.1); fixed `MixGaussC` C17 covariance parens & `Apples` EM weight-norm convergence check + $K \ge 3$ + ascending-FPR AUC (`L20`, Worked Ex. 16.6); fixed `labB` double-padding, negative `TM_CCOEFF`, and `<= imgHeight/imgWidth` bounds (`L21`). *(Labs `03/04/05/08` belong to Ch. 05/06/10/14.)* |
| `E-P1-04` | `comp0137/coursework-1/practicalMixGauss_Apples.ipynb` C22 | Replaced removed NumPy 2.0 `np.trapz` with `np.trapezoid` (`L20`). |
| `E-P1-05` | `comp0137/cs-labs/07_Condensation/labA.ipynb` C4 | Replaced removed `scipy.interpolate.interp2d` with `scipy.interpolate.RegularGridInterpolator` (`L21`). |
| `E-P1-14` | `comp0137/lecture-notes-official/07_Modeling_Complex_Densities.pptx` | Flagged 1 `[IMAGE-TRAPPED / UNVERIFIED]` `.emf` (`ppt/media/image74.emf`); remaining 66 `.emf`/`.wmf` formulas belong to decks `21–25` (Ch. 17). |
| `E-P1-15` | `comp0137/` 7 PDFs | Kept tagged `[UNVERIFIED / SKIPPED]` per locked decision #5. |
| `E-P2-09` | `Part-IIB-Notes/4F12.tex` (`cnn.png`/`CNN.png`) | Logged; belongs to §4 deep-vision overview (Ch. 17). |
| `E-P2-14` | `comp0137` prose/docs | Normalized Prince's inverted notation ($\mathbf{x}/w/\boldsymbol{\phi}$) cleanly in §16.0 table & side-note. |

### C. Additional Inline Mathematical & Code Typos Corrected Directly from Source
- **`MLMI/4F12/03_Projection.ipynb` C4:** $v$-equation numerator wrote `r_{23}Z + T_x` → corrected to `r_{23}Z + t_y`.
- **`MLMI/4F12/03_Projection.ipynb` C11:** Weak perspective matrix $\mathbf{P}_{wp}$ wrote `f k_u` in row 2 → corrected to `\alpha_v = f k_v`, and `Z_c^{ac}` in entry `(3,4)` → corrected to `Z_c^{\mathrm{av}}`.
- **`MLMI/4F12/04_Stereo_Vision_and_Multiview_Geometry.ipynb` C8:** Projective factorization wrote `\mathbf{F} = \mathbf{K}'^\top[\mathbf{t}]_\times\mathbf{R}\mathbf{K}^{-1}` → corrected to `\mathbf{K}'^{-\top}[\mathbf{t}]_\times\mathbf{R}\mathbf{K}^{-1}` (matching C5).
- **`Part-IIB-Notes/4F12.tex` L480–481:** Epipolar derivation wrote `\mathbf{X}_c\cdot(\mathbf{T}\times\mathbf{X}_c')=0` and `\lambda^2` → corrected to `\mathbf{X}_c'\cdot(\mathbf{t}\times\mathbf{X}_c')=0` and `\lambda'\lambda`.
- **`comp0137` `Apples` C7 & `labB` C3:** Added data-driven initialization and log-sum-exp underflow guard in `L20`; replaced $\mathcal{O}(M^2)$ nested resampling loop with $\mathcal{O}(M)$ `systematic_resample` and zero-weight recovery fallback in `L21`.

### D. Verification Environment Note
- **Offline VM constraint:** `numpy`, `scipy`, `cv2`, `PIL`, and `matplotlib` are not installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples 16.1–16.6 and Q1–Q10 was verified with pure Python 3.12 stdlib (`/tmp/m16_verify/verify_m16_math.py`, exact agreement `< 1e-12`). All Python code blocks in Labs `L20` and `L21` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated/buggy APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
