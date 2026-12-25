# Chapter 26 — Classical & Deep Medical Image Registration

> **Module:** `M26` (Part VII — Medical Image Analysis & Healthcare Data Science) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 5.0 h | **Companion Labs:** `L33` (*Classical Registration Workshops 1–3, Python 3 Modernized*) & `L34` (*Deep Deformable PT/TF 2.x & MONAI Affine Registration*)

### Prerequisites
- **Chapter 04 (`M04`):** discrete Fourier/convolution intuition, Shannon entropy, KL divergence, and mutual information (nats vs. bits).
- **Chapter 14 (`M14`):** convolutional networks, U-Net encoder–decoder skip connections, backpropagation, and Adam optimization.
- **Chapter 17 (`M17`):** spatial feature hierarchies, bilinear upsampling/transposed convolution arithmetic, and PyTorch `eval()`/`no_grad()` discipline.
- **Chapter 25 (`M25`):** medical imaging physics (CT Hounsfield Units, unsigned `uint8`/`uint16` scaling, T1/T2/cine-MR intensities), `RAS` vs. array `(z, y, x)` axis order, 2D homogeneous affine transforms, and pull-back `interpn` resampling.
- Everything additional — image gradients, empirical joint histograms, complete **MI & NMI derivations**, push vs. pull resampling, nearest/bilinear/cubic B-spline kernels, **Additive & Diffeomorphic Demons** (including the Sherman–Morrison rank-1 derivation and scaling-and-squaring exponential map), $2\times 2$ **Jacobian determinant folding diagnostics**, differentiable spatial transformers (`grid_sample` vs. `gather_nd`), **bending energy** coordinate-scale normalization, and **MONAI `GlobalNet`** affine registration — is developed self-contained in **§26.0–§26.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Compute discrete image gradients, empirical joint histograms on overlap masks, marginal/joint Shannon entropies (explicitly tracking **nats** vs. **bits**), **Mutual Information** $I(A;B)$, and **Normalized Mutual Information** $\mathrm{NMI}(A,B)$, proving non-negativity, upper bounds, and Studholme overlap robustness (`E-P1-07`).
2. Construct homogeneous 2D affine transforms, contrast **pull-back** vs. **push-forward** resampling and matrix composition vs. repeated resampling, derive nearest-neighbor, bilinear, and cubic B-spline (`'splinef2d'`) interpolation weights, and diagnose SSD/MSD/NCC/MI/NMI behavior across 8-bit/16-bit CT and MR pairs (fixing `E-P0-43`).
3. Derive **Thirion's Demons** update from a variational split-energy functional via the Sherman–Morrison identity, prove the step-size bound $\|\delta\mathbf{u}\|_2 \le 1/(2\alpha)$, analyze fluid ($\sigma_{\mathrm{fluid}}$) vs. elastic ($\sigma_{\mathrm{elastic}}$) Gaussian regularization, formulate **Compositive and Exponential-Map Diffeomorphic Demons**, and implement leak-free multi-resolution Gaussian pyramids (fixing `E-P0-43` and `E-P1-07`).
4. Evaluate vectorized $2\times 2$ deformation Jacobians $\mathbf{J}_{\mathcal{T}}(\mathbf{x})$, detect topology-violating folding ($\det(\mathbf{J}_{\mathcal{T}})\le 0$), and prove topology preservation under diffeomorphic composition via the chain rule.
5. Implement and audit unsupervised 2D deformable **U-Net DDF** registration in both **PyTorch** (`F.grid_sample`, `align_corners=False`, `[-1, 1]` coordinates) and **TensorFlow 2.x** (`tf.gather_nd`, pixel coordinates) with matched coordinate-normalized **bending energy** and overlap-safe **NCC** (`E-P0-41`), plus **MONAI `GlobalNet` + `Warp`** affine registration (`E-P1-06`, `E-P2-14`), completing **Companion Labs `L33` and `L34`**.

---

## `26.0` Prerequisite Bridge: Image Gradients, Joint Histograms, Shannon Entropy (nats vs bits), MI & NMI Derivations

### Unified Notation Bridge

`M26` consolidates UCL `ipmi-registration` (MPHY0025 Workshops 1–3; Python port of Dr Jamie McClelland's MATLAB labs), `MPHY0041/tutorials/registration/` (unsupervised 2D CT deformable U-Net in PyTorch and TF 2.x), and `MPHY0043/tutorials/registration/` (MONAI `GlobalNet` 2D affine registration on MedNIST X-ray hands). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.8, the table below resolves every symbol collision across these sources:

| Concept | Canonical Symbol (Ch. 26) | Source Variants Replaced | Convention / Disambiguation |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, x, \theta, \lambda$; bold lowercase $\mathbf{x}, \mathbf{u}, \mathbf{g}, \boldsymbol{\theta}$; bold uppercase $\mathbf{M}, \mathbf{R}, \mathbf{T}_1, \mathbf{J}_{\mathcal{T}}$ | `ipmi`: `def_field`, `J_Mat`, `aff_mat`; `MPHY0041`: `DDF` | Column vectors in theory; transpose written $\top$; norms $\|\cdot\|_2, \|\cdot\|_F$ |
| Fixed (target) & Moving (source) images | $I_F(\mathbf{x})$ (fixed/target), $I_M(\mathbf{x})$ (moving/source) | `ipmi`: $T$ (target), $S$ (source); `MPHY0041`: `fixed_images`, `moving_images` | Pull-back convention: warped moving image $I_M(\mathcal{T}(\mathbf{x})) \approx I_F(\mathbf{x})$ |
| Spatial warp & displacement field | $\mathcal{T}(\mathbf{x}) = \mathbf{x} + \mathbf{u}(\mathbf{x})$ | `ipmi`: `def_field` ($\mathcal{T}$), `disp_field` ($\mathbf{u}$); `MPHY0041`: `ddfs` ($\mathbf{u}$) | Explicitly distinguish coordinate map $\mathcal{T}(\mathbf{x})$ from displacement $\mathbf{u}(\mathbf{x})$ |
| Deformation Jacobian & determinant | Matrix $\mathbf{J}_{\mathcal{T}}(\mathbf{x}) = \nabla\mathcal{T}(\mathbf{x})$; scalar $\det(\mathbf{J}_{\mathcal{T}})$ | `ipmi`: `J` for scalar $\det(J)$, `J_Mat` for matrix | Fold iff $\det(\mathbf{J}_{\mathcal{T}}(\mathbf{x})) \le 0$ (never bare $J$ for determinant) |
| Image intensity random variables | $A = I_F(\mathbf{x})$, $B = I_M(\mathcal{T}(\mathbf{x}))$ for $\mathbf{x}\in\Omega_{\mathrm{ov}}$ | `ipmi`: raw unmasked `A`, `B` | Evaluated strictly over the finite joint overlap mask $\Omega_{\mathrm{ov}}$ |
| Entropy & information units | $H(A)$ (**nats**, $\ln$); $H_2(A)$ (**bits**, $\log_2$) | `ipmi/w2/utils.py`: undocumented `np.log` | Always state units explicitly: $H_2(A) = H(A) / \ln 2$ |
| Regularization weight & energy | $\lambda_{\mathrm{reg}}$ (or $\lambda$); $\mathcal{R}_{\mathrm{grad},2}(\mathbf{u})$, $\mathcal{R}_{\mathrm{BE}}(\mathbf{u})$ | `MPHY0041`: `weight_regulariser = 0.01` | Coordinate scale (`[-1, 1]` vs. pixel `[0..H-1]`) must be matched across frameworks |
| Array / tensor axis order | Explicit tuple next to every shape | `ipmi` `'standard orientation'` `(X, Y)` vs. `'ij'` `(H, W)` | PyTorch images `(B, C, H, W)` & `grid_sample` `(B, H, W, 2)` `(x, y)`; TF `(B, H, W, C)` |

*(Self-contained bridge note [`E-P1-07`]: Upstream `ipmi-registration` Workshops 2–3 defer entropy, MI/NMI, Demons, and spline interpolation derivations to external lecture slides not included in the repository. All derivations are presented completely below.)*

---

### 1. Discrete Image Gradients & Second-Order Derivatives

Let $I : \Omega \to \mathbb{R}$ be a scalar 2D image sampled on a regular integer grid $\Omega = \{0, \dots, N_x - 1\} \times \{0, \dots, N_y - 1\}$ with unit pixel spacing (or physical spacing $(\Delta x, \Delta y)$ in `mm`). Its continuous spatial gradient is the column vector
$$\nabla I(\mathbf{x}) = \begin{bmatrix} \partial_x I(\mathbf{x}) \\ \partial_y I(\mathbf{x}) \end{bmatrix} \in \mathbb{R}^2,$$
pointing in the direction of steepest intensity increase.

Using **second-order central finite differences** on interior pixels ($1 \le i \le N_x - 2$, $1 \le j \le N_y - 2$) and first-order one-sided differences at boundaries — matching `numpy.gradient(I)` exactly — gives:
$$\frac{\partial I}{\partial x}\bigg|_{(i,j)} \approx \begin{cases}
I_{1,j} - I_{0,j}, & i = 0, \\
\dfrac{I_{i+1,j} - I_{i-1,j}}{2}, & 1 \le i \le N_x - 2, \\
I_{N_x-1,j} - I_{N_x-2,j}, & i = N_x - 1,
\end{cases}$$
with the analogous formula along axis 1 ($j$) for $\partial_y I$. For physical voxel spacing $(\Delta x, \Delta y)$, divide by $\Delta x$ and $\Delta y$ respectively so $\nabla I$ carries units of intensity per millimeter.

For smooth displacement fields $\mathbf{u}(x, y) = (u_x(x, y), u_y(x, y))^\top$, the **second partial derivatives** entering the bending energy (§26.4) follow by applying central differences twice (or the standard 3-point stencil):
$$\partial_{xx} u_x \approx \frac{u_x(i+1, j) - 2 u_x(i, j) + u_x(i-1, j)}{\Delta x^2}, \qquad \partial_{xy} u_x \approx \frac{u_x(i+1, j+1) - u_x(i+1, j-1) - u_x(i-1, j+1) + u_x(i-1, j-1)}{4\,\Delta x\,\Delta y}.$$
*(Note: `MPHY0041` applies the central difference operator `gradient_dx`/`gradient_dy` twice, which corresponds to spacing $2\Delta x$ in the pure unmixed derivative $\partial_{xx}$ — shrinking the output interior by 2 pixels per axis at each application, i.e., $H \to H-2 \to H-4$.)*

---

### 2. Empirical Joint Histograms on Overlap Masks

In image registration, rotating or deforming $I_M$ leaves out-of-field-of-view pixels undefined (`NaN` in pull-back resampling). Define the **joint overlap mask**:
$$\Omega_{\mathrm{ov}} = \{\mathbf{x} \in \Omega : I_F(\mathbf{x}) \text{ is finite} \;\land\; I_M(\mathcal{T}(\mathbf{x})) \text{ is finite}\}, \qquad N_{\mathrm{ov}} = |\Omega_{\mathrm{ov}}|.$$

Partition the intensity ranges of $A = \{I_F(\mathbf{x})\}_{\mathbf{x}\in\Omega_{\mathrm{ov}}}$ and $B = \{I_M(\mathcal{T}(\mathbf{x}))\}_{\mathbf{x}\in\Omega_{\mathrm{ov}}}$ into $K_A$ and $K_B$ bins (e.g., `num_bins = [32, 32]` in `ipmi-registration/workshop_2/utils.py`). Let $c_{ab} \in \mathbb{N}_0$ be the count of pixels $\mathbf{x} \in \Omega_{\mathrm{ov}}$ whose intensities fall simultaneously into bin $a \in \{1, \dots, K_A\}$ and bin $b \in \{1, \dots, K_B\}$. Then $\sum_{a,b} c_{ab} = N_{\mathrm{ov}}$, and the **empirical joint and marginal probability mass functions (PMFs)** are:
$$p_{AB}(a, b) = \frac{c_{ab}}{N_{\mathrm{ov}}}, \qquad p_A(a) = \sum_{b=1}^{K_B} p_{AB}(a, b), \qquad p_B(b) = \sum_{a=1}^{K_A} p_{AB}(a, b).$$

---

### 3. Shannon Entropy (nats vs. bits), Conditional Entropy & Chain Rule

The **Shannon entropy** of a discrete random variable $A$ quantifies average uncertainty (spread of its histogram). Using the standard continuity convention $0\ln 0 := 0$ (since $\lim_{p\to 0^+} p\ln p = 0$):
$$H(A) = -\sum_{a : p_A(a) > 0} p_A(a)\ln p_A(a) \quad [\text{nats}], \qquad H_2(A) = -\sum_{a : p_A(a) > 0} p_A(a)\log_2 p_A(a) = \frac{H(A)}{\ln 2} \quad [\text{bits}].$$
Similarly, the **marginal entropy** of $B$ and **joint entropy** of $(A, B)$ are (in **nats**):
$$H(B) = -\sum_{b : p_B(b) > 0} p_B(b)\ln p_B(b), \qquad H(A, B) = -\sum_{a,b : p_{AB}(a,b) > 0} p_{AB}(a, b)\ln p_{AB}(a, b).$$

**Geometric intuition for registration:** When two images are well aligned, each anatomical tissue class in $I_F$ maps consistently to a narrow intensity band in $I_M$ (even across nonlinear CT $\leftrightarrow$ MR contrast flips). The 2D joint histogram clusters into sharp ridges or peaks, yielding **small** $H(A, B)$. Misalignment blurs those clusters across many bins, increasing $H(A, B)$.

**Key bounds & chain rule:**
1. $0 \le H(A) \le \ln K_A$ nats (minimum $0$ for a constant image; maximum $\ln K_A$ for a uniform histogram).
2. **Conditional entropy:** $H(B \mid A) = -\sum_{a,b} p_{AB}(a,b)\ln p_{B\mid A}(b \mid a) \ge 0$, where $p_{B\mid A}(b \mid a) = p_{AB}(a, b) / p_A(a)$.
3. **Chain rule:** Since $p_{AB}(a,b) = p_A(a)\,p_{B\mid A}(b\mid a)$,
   $$H(A, B) = -\sum_{a,b} p_{AB}(a,b)\big[\ln p_A(a) + \ln p_{B\mid A}(b\mid a)\big] = H(A) + H(B \mid A) = H(B) + H(A \mid B).$$
4. **Subadditivity:** By Jensen's inequality (or MI non-negativity below), $H(A, B) \le H(A) + H(B)$, with equality iff $A \perp\!\!\!\perp B$.

---

### 4. Mutual Information (MI) Derivation & Bounds

**Mutual information** measures the statistical dependence between $A$ and $B$ as the Kullback–Leibler (KL) divergence between the joint PMF $p_{AB}$ and the product of marginals $p_A p_B$:
$$I(A; B) := D_{\mathrm{KL}}\!\big(p_{AB} \,\|\, p_A p_B\big) = \sum_{a,b : p_{AB}(a,b) > 0} p_{AB}(a, b)\ln\frac{p_{AB}(a, b)}{p_A(a)\,p_B(b)} \quad [\text{nats}].$$

**Algebraic equivalence to entropies:** Expanding the logarithm,
$$\begin{aligned}
I(A; B) &= \sum_{a,b} p_{AB}(a,b)\ln p_{AB}(a,b) - \sum_{a} \underbrace{\left(\sum_b p_{AB}(a,b)\right)}_{p_A(a)}\ln p_A(a) - \sum_{b} \underbrace{\left(\sum_a p_{AB}(a,b)\right)}_{p_B(b)}\ln p_B(b) \\
&= H(A) + H(B) - H(A, B) = H(A) - H(A \mid B) = H(B) - H(B \mid A).
\end{aligned}$$

**Proof of non-negativity (Gibbs' inequality):** Using the strict convexity of $-\ln(\cdot)$ (or equivalently $\ln t \le t - 1$ for $t > 0$ with equality iff $t = 1$):
$$-I(A; B) = \sum_{a,b : p_{AB}(a,b) > 0} p_{AB}(a,b)\ln\frac{p_A(a)p_B(b)}{p_{AB}(a,b)} \le \sum_{a,b : p_{AB}(a,b) > 0} p_{AB}(a,b)\left(\frac{p_A(a)p_B(b)}{p_{AB}(a,b)} - 1\right) = \sum_{a,b : p_{AB}(a,b)>0} p_A(a)p_B(b) - 1 \le 0.$$
Hence $I(A; B) \ge 0$, with equality iff $p_{AB}(a,b) = p_A(a)p_B(b)$ for all $(a, b)$ ($A$ and $B$ independent).

**Proof of upper bound:** Because $H(A \mid B) \ge 0$ and $H(B \mid A) \ge 0$,
$$I(A; B) = H(A) - H(A \mid B) \le H(A), \qquad I(A; B) = H(B) - H(B \mid A) \le H(B) \implies \boxed{0 \le I(A; B) \le \min\big(H(A), H(B)\big).}$$
Equality $I(A; B) = H(A)$ occurs iff $A$ is a deterministic function of $B$ ($H(A\mid B)=0$). In particular, if $B = f(A)$ for any **invertible** (possibly wildly nonlinear, non-monotonic) mapping $f$, then $H(A,B) = H(A) = H(B)$ and $I(A;B)$ attains its maximum — explaining why MI excels for **multi-modal** registration (e.g., CT $\leftrightarrow$ T1/T2 MR).

---

### 5. Normalized Mutual Information (NMI) & Overlap Robustness

**Why raw MI fails under changing overlap:** As two images move out of overlap, $\Omega_{\mathrm{ov}}$ shrinks. Often the remaining overlap contains mostly homogeneous air/background pixels, causing *both* marginal entropies $H(A), H(B)$ and joint entropy $H(A, B)$ to change simultaneously. In fact, $I(A; B)$ can actually *increase* when misaligned background dominates, or drop strictly because the denominator of anatomical diversity disappeared.

**Studholme, Hill & Hawkes (1999) NMI:** Define
$$\boxed{\mathrm{NMI}(A, B) := \frac{H(A) + H(B)}{H(A, B)} = 1 + \frac{I(A; B)}{H(A, B)}.}$$
*(Note: Some references define the symmetric uncertainty variant $\mathrm{NMI}_{\mathrm{SU}} = 2 I(A; B) / [H(A) + H(B)] \in [0, 1]$, which satisfies $\mathrm{NMI}_{\mathrm{SU}} = 2 - 2/\mathrm{NMI}$. We use Studholme's ratio $(H(A)+H(B))/H(A,B)$ standard in medical image registration and `ipmi-registration`.)*

**Exact properties:**
1. **Unit-invariant:** Because $H_2 = H / \ln 2$ cancels between numerator and denominator, $\mathrm{NMI}(A,B)$ takes the exact same dimensionless value in **nats** and **bits**.
2. **Tight bounds $[1, 2]$:** Since $H(A, B) \le H(A) + H(B)$ (subadditivity) and $H(A, B) \ge \max(H(A), H(B)) \ge \frac{1}{2}(H(A) + H(B))$,
   $$1 \le \mathrm{NMI}(A, B) \le 2,$$
   attaining $1$ iff $A \perp\!\!\!\perp B$, and attaining $2$ iff $H(A) = H(B) = H(A, B)$ (exact bijective intensity correspondence).
3. **Overlap invariance:** If a misalignment changes the marginal entropies $H(A), H(B)$ proportionally to the joint entropy $H(A, B)$, the ratio remains far more stable than raw $I(A; B)$ or raw $-H(A, B)$ (see Worked Example `26.0`).

---

### Worked Example `26.0` — Joint Histogram, Entropy (nats vs. bits), MI & NMI on a $4\times 4$ Multi-Modal Pair

Consider two $4\times 4$ quantized images ($N_{\mathrm{ov}} = 16$ pixels, intensities in $\{0, 1, 2, 3\}$) modeling a nonlinear CT–MR mapping ($0 \mapsto 3$, $1 \mapsto 0$, $2 \mapsto 2$, $3 \mapsto 1$) corrupted by 2 noisy pixels:
$$I_F = \begin{bmatrix}0&0&1&1\\0&0&1&1\\2&2&3&3\\2&2&3&3\end{bmatrix}, \qquad
I_M^{\mathrm{al}} = \begin{bmatrix}3&3&0&0\\3&3&0&2\\2&2&1&1\\2&3&1&1\end{bmatrix}, \qquad
I_M^{\mathrm{mis}} = \begin{bmatrix}2&3&1&1\\3&3&0&0\\3&3&0&2\\2&2&1&1\end{bmatrix}.$$
Notice $I_M^{\mathrm{mis}}$ shifts $I_M^{\mathrm{al}}$ downward by 1 row (periodic wrap).

1. **Aligned pair $(I_F, I_M^{\mathrm{al}})$:**
   - Joint counts $c_{ab}$: $(0,3)\!:\!4,\; (1,0)\!:\!3,\; (1,2)\!:\!1,\; (2,2)\!:\!3,\; (2,3)\!:\!1,\; (3,1)\!:\!4$ (sum $= 16$).
   - Marginals of $A = I_F$: $(4, 4, 4, 4)/16 = (1/4, 1/4, 1/4, 1/4) \implies H(A) = \ln 4 = 1.386294\text{ nats} = 2.000000\text{ bits}$.
   - Marginals of $B = I_M^{\mathrm{al}}$: $(3, 4, 4, 5)/16 \implies$
     $$H(B) = -\Big(\tfrac{3}{16}\ln\tfrac{3}{16} + 2\cdot\tfrac{4}{16}\ln\tfrac{4}{16} + \tfrac{5}{16}\ln\tfrac{5}{16}\Big) = 1.370502\text{ nats} = 1.977217\text{ bits}.$$
   - Joint entropy:
     $$H(A, B) = -\Big(2\cdot\tfrac{4}{16}\ln\tfrac{4}{16} + 2\cdot\tfrac{3}{16}\ln\tfrac{3}{16} + 2\cdot\tfrac{1}{16}\ln\tfrac{1}{16}\Big) = 1.667462\text{ nats} = 2.405639\text{ bits}.$$
   - Mutual information & NMI:
     $$I(A; B) = 1.386294 + 1.370502 - 1.667462 = 1.089335\text{ nats} = 1.571578\text{ bits},$$
     $$\mathrm{NMI}(A, B) = \frac{1.386294 + 1.370502}{1.667462} = 1.653289 = \frac{2.000000 + 1.977217}{2.405639}.$$
   *(For comparison, removing the 2 noise flips yields a perfect bijection: $H(A) = H(B) = H(A,B) = I(A;B) = 1.386294\text{ nats} = 2.0\text{ bits}$ and $\mathrm{NMI} = 2.000000$.)*

2. **Misaligned pair $(I_F, I_M^{\mathrm{mis}})$:**
   - Joint counts spread across 9 bins instead of 6: $(0,2)\!:\!1,\; (0,3)\!:\!3,\; (1,0)\!:\!2,\; (1,1)\!:\!2,\; (2,2)\!:\!2,\; (2,3)\!:\!2,\; (3,0)\!:\!1,\; (3,1)\!:\!2,\; (3,2)\!:\!1$.
   - Marginals $H(A)$ and $H(B)$ are unchanged, while $H(A,B)$ jumps to $2.133382\text{ nats}$ ($3.077820\text{ bits}$).
   - Thus $I(A;B) = 0.623415\text{ nats}$ ($0.899397\text{ bits}$) and $\mathrm{NMI} = 1.292219$ — both clearly prefer the aligned pair.

3. **Effect of appending 16 air/background pixels $(0, 0)$ ($N_{\mathrm{ov}} = 32$):**

| Configuration | $N_{\mathrm{ov}}$ | $H(A)$ [nats] | $H(B)$ [nats] | $H(A,B)$ [nats] | $I(A;B)$ [nats] | $I_2(A;B)$ [bits] | $\mathrm{NMI}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned (no pad) | 16 | 1.386294 | 1.370502 | 1.667462 | 1.089335 | 1.571578 | **1.653289** |
| Misaligned (no pad) | 16 | 1.386294 | 1.370502 | 2.133382 | 0.623415 | 0.899397 | **1.292219** |
| Aligned + 16 bg $(0,0)$ | 32 | 1.073543 | 1.119427 | 1.526878 | 0.666092 | 0.960967 | **1.436244** |
| Misaligned + 16 bg $(0,0)$ | 32 | 1.073543 | 1.119427 | 1.759838 | 0.433132 | 0.624877 | **1.246120** |

Notice how raw $I(A;B)$ for the *padded aligned* pair ($0.666\text{ nats}$) drops dramatically relative to its unpadded counterpart ($1.089\text{ nats}$, a $38.9\%$ fall) and nearly collides with the *unpadded misaligned* pair ($0.623\text{ nats}$), while $\mathrm{NMI}$ separates them much more cleanly ($1.436$ vs. $1.292$, and drops only $13.1\%$ from $1.653$).

---

## `26.1` Push vs. Pull Resampling, Interpolation Kernels & Similarity Metrics (SSD/MSD/NCC/MI/NMI) across CT/MR

### 1. Image Coordinate Conventions & Homogeneous Affine Transforms

When loading a 2D medical image via `skimage.io.imread`, NumPy stores matrix (`'ij'`) indexing `(row, col) = (y, x)` with $y = 0$ at the **top** row. In `ipmi-registration` Workshops 1–3, `'standard orientation'` places $x$ along axis 0 (left $\to$ right) and $y$ along axis 1 (bottom $\to$ top):
```python
img = np.flipud(img).T  # flip axis 0 (rows: top->bottom becomes bottom->top), then swap axes
```
*(Erratum note: `workshop_1` Cell 8 prose erroneously says `np.flipud` flips the "second dimension"; it flips **axis 0**, the first dimension. Also, `defFieldFromAffineMatrix` and `resampImageWithDefFieldPushInterp` use `np.meshgrid(range(num_pix_x), range(num_pix_y))` with default `indexing='xy'`, which only agrees with `(num_pix_x, num_pix_y)` for square images — always pass `indexing='ij'`!)*

**Homogeneous 2D rotation about an arbitrary point $\mathbf{p} = (p_x, p_y)^\top$:** Represent pixel coordinates as $\tilde{\mathbf{x}} = (x, y, 1)^\top \in \mathbb{R}^3$. An anticlockwise rotation by $\theta$ around $\mathbf{p}$ is the three-matrix composition
$$\mathbf{M}(\theta, \mathbf{p}) = \mathbf{T}_2\,\mathbf{R}(\theta)\,\mathbf{T}_1 =
\begin{bmatrix}1&0&p_x\\0&1&p_y\\0&0&1\end{bmatrix}
\begin{bmatrix}\cos\theta&-\sin\theta&0\\\sin\theta&\cos\theta&0\\0&0&1\end{bmatrix}
\begin{bmatrix}1&0&-p_x\\0&1&-p_y\\0&0&1\end{bmatrix}
= \begin{bmatrix}\cos\theta & -\sin\theta & p_x(1-\cos\theta)+p_y\sin\theta \\ \sin\theta & \cos\theta & p_y(1-\cos\theta)-p_x\sin\theta \\ 0 & 0 & 1\end{bmatrix}.$$
Because an image of width $N_x$ and height $N_y$ has pixel centers at $0, 1, \dots, N_x-1$ and $0, 1, \dots, N_y-1$, its exact geometric center is
$$\mathbf{p}_c = \left(\frac{N_x - 1}{2},\; \frac{N_y - 1}{2}\right)^\top.$$
For `lung_MRI_slice.png` (`(256, 256)`), $\mathbf{p}_c = (127.5, 127.5)^\top$ — midway between pixels 127 and 128.

**Matrix composition vs. repeated resampling:** Applying a $5^\circ$ rotation 72 times ($72 \times 5^\circ = 360^\circ$) illustrates two critical numerical phenomena in `workshop_1`:
1. **Repeated resampling destroys high frequencies and domain corners:**
   - With `NaN` padding, any bilinear sample touching a single `NaN` evaluates to `NaN`, eroding the valid image inward step by step.
   - Replacing `NaN` with `0` stops inward `NaN` erosion, but every pixel outside the inscribed circle of radius $\min(N_x, N_y)/2$ leaves the image square at some intermediate angle and gets permanently overwritten with `0`, rounding the square into a **circle** by $90^\circ$!
   - Repeated bilinear interpolation acts as a cascaded low-pass filter, severely blurring edges (exact frequency-response attenuation $|H(\omega)| = \mathrm{sinc}^2(\omega/2)$ per pass raises to the 72nd power!).
2. **Exact algebraic composition avoids cumulative loss:** Accumulate $\mathbf{M}_{\mathrm{comp}}^{(n)} = \mathbf{M}^n$ in homogeneous coordinates and resample **once** from the original image $I_M$. Since $\mathbf{M}^{72} = \mathbf{I}_3$ up to float64 rounding ($\sim 10^{-13}$), frame 72 recovers the original image without blur or corner loss. *(Minor upstream note: `workshop_1_example_solution.ipynb` Cells 31, 33, 35, and 42 compute `index * int(72./16) = index * 4`, showing frames `0..60` = `0°..300°` and omitting `320°–355°`.)*

---

### 2. Pull-Back vs. Push-Forward Resampling

Given a forward geometric mapping $\mathcal{T}_{\mathrm{push}} : \Omega_M \to \Omega_F$ sending moving coordinates to fixed coordinates, there are two ways to construct the resampled image $I_M^{\mathrm{warp}}$ on the regular fixed grid $\Omega_F$:

| Property | **Push-Forward** (`griddata`) | **Pull-Back** (`interpn` / `F.grid_sample`) |
|---|---|---|
| Mapping direction | Forward: $\mathbf{x}_M \in \Omega_M \mapsto \mathcal{T}_{\mathrm{push}}(\mathbf{x}_M)$ | Inverse: $\mathbf{x}_F \in \Omega_F \mapsto \mathcal{T}(\mathbf{x}_F) = \mathcal{T}_{\mathrm{push}}^{-1}(\mathbf{x}_F)$ |
| Query pattern | Scattered points pushed onto irregular coords $\to$ must scatter-interpolate onto regular $\Omega_F$ | Every regular output pixel $\mathbf{x}_F$ pulls from a known local stencil in regular $\Omega_M$ |
| Holes / overlaps | Can leave unvisited holes (under expansion) or collisions (under compression) | **Guaranteed hole-free** — every output pixel is visited exactly once |
| Computational complexity | $\mathcal{O}(N \log N)$ Delaunay triangulation (`scipy.interpolate.griddata`) | **$\mathcal{O}(N)$** direct array indexing per pixel |
| Rotation sign convention | $\mathbf{M}(+\theta)$ rotates image **anticlockwise** by $\theta$ | Passing $\mathbf{M}(+\theta)$ pulls source pixels from $+\theta$, so the displayed image rotates **clockwise** by $\theta$ (use $\mathbf{M}^{-1} = \mathbf{M}(-\theta)$ to match push!) |
| Boundary handling | Points outside convex hull become `NaN` | `bounds_error=False, fill_value=np.nan` (or `border`/`zeros` padding in PyTorch) |

Throughout this chapter (and `02_NOTATION_AND_ANNOTATIONS.md` §1.7), we standardize on the **pull-back convention**:
$$I_M^{\mathrm{warp}}(\mathbf{x}) = I_M\big(\mathcal{T}(\mathbf{x})\big) = I_M\big(\mathbf{x} + \mathbf{u}(\mathbf{x})\big).$$

---

### 3. Interpolation Kernels: Nearest, Bilinear & Cubic B-Spline

When $\mathcal{T}(\mathbf{x}) = (x, y)^\top$ lands between integer grid locations, we evaluate $I_M(x, y) \approx \sum_{k,\ell} I_M(k, \ell)\,\psi(x - k)\,\psi(y - \ell)$ using a separable 1D interpolation kernel $\psi$:

1. **Nearest-Neighbor (`method='nearest'`):**
   $$\psi_{\mathrm{NN}}(t) = \begin{cases} 1, & -\tfrac{1}{2} \le t < \tfrac{1}{2}, \\ 0, & \text{otherwise.} \end{cases}$$
   Preserves original discrete intensity labels (essential for **segmentation masks**!) and creates zero new values, but is piecewise constant (zero gradient almost everywhere, discontinuous jumps $\to$ useless for gradient-based optimization).

2. **Bilinear Interpolation (`method='linear'`, `F.grid_sample`, `tf.gather_nd`):**
   $$\psi_{\mathrm{lin}}(t) = \max(0, 1 - |t|).$$
   Let $i_0 = \lfloor x \rfloor$, $j_0 = \lfloor y \rfloor$, $i_1 = i_0 + 1$, $j_1 = j_0 + 1$, and fractional offsets $f_x = x - i_0 \in [0, 1)$, $f_y = y - j_0 \in [0, 1)$. With corner values $q_{ab} = I_M(i_a, j_b)$:
   $$I_M(x, y) \approx (1 - f_x)(1 - f_y)\,q_{00} + (1 - f_x)f_y\,q_{01} + f_x(1 - f_y)\,q_{10} + f_x f_y\,q_{11}.$$
   Bilinear interpolation is $C^0$ continuous and piecewise differentiable (with exact partial derivatives derived in §26.4), mildly attenuating high frequencies.

3. **Cubic B-Spline Interpolation (`method='splinef2d'`):**
   The centered cubic B-spline basis function is $C^2$ continuous with compact support $[-2, 2]$:
   $$\beta^3(t) = \begin{cases}
   \tfrac{2}{3} - |t|^2 + \tfrac{1}{2}|t|^3, & 0 \le |t| < 1, \\
   \tfrac{1}{6}(2 - |t|)^3, & 1 \le |t| < 2, \\
   0, & |t| \ge 2.
   \end{cases}$$
   Because $\beta^3(0) = \tfrac{2}{3} \neq 1$, $\beta^3$ is *approximating* rather than directly *interpolating*. SciPy's `interpn(..., method='splinef2d')` first solves the separable tridiagonal linear system for spline coefficients $c_{k,\ell}$ satisfying $\sum_{k,\ell} c_{k,\ell}\,\beta^3(m - k)\,\beta^3(n - \ell) = I_M(m, n)$ at all integer knots, then evaluates $\sum c_{k,\ell}\,\beta^3(x - k)\,\beta^3(y - \ell)$. It satisfies the partition of unity ($\sum_k \beta^3(t - k) = 1$), preserves sharp edges better than bilinear, and yields continuous second derivatives (at the cost of mild Gibbs ringing near sharp step edges). *(Erratum note: `workshop_1_example_solution.ipynb` Cell 34 prose asks for `'cubic'` interpolation, whereas SciPy `interpn` requires `'splinef2d'` for 2D spline interpolation.)*

---

### 4. Similarity Metrics Across Mono-Modal & Multi-Modal CT/MR Pairs

For two images $A = I_F$ and $B = I_M \circ \mathcal{T}$ sharing joint finite overlap mask $\Omega_{\mathrm{ov}}$ ($N_{\mathrm{ov}} = |\Omega_{\mathrm{ov}}|$):

| Metric | Formula (strictly on $\Omega_{\mathrm{ov}}$) | Optimum | Intensity Invariance | Typical Modality Pair |
|---|---|---|---|---|
| **SSD** | $\mathrm{SSD}(A,B) = \sum_{\mathbf{x}\in\Omega_{\mathrm{ov}}} (A(\mathbf{x}) - B(\mathbf{x}))^2$ | Min ($0$) | None (sensitive to scale, shift & $N_{\mathrm{ov}}$) | Same scanner/protocol, fixed FoV |
| **MSD** | $\mathrm{MSD}(A,B) = \frac{1}{N_{\mathrm{ov}}}\sum_{\mathbf{x}\in\Omega_{\mathrm{ov}}} (A(\mathbf{x}) - B(\mathbf{x}))^2$ | Min ($0$) | None (invariant to $N_{\mathrm{ov}}$ for uniform error) | Same protocol (e.g., cine-MR) |
| **NCC** | $\mathrm{NCC}(A,B) = \frac{\sum_{\mathbf{x}\in\Omega_{\mathrm{ov}}}(A(\mathbf{x})-\mu_A)(B(\mathbf{x})-\mu_B)}{(N_{\mathrm{ov}}-1)\,\sigma_A\,\sigma_B}$ | Max ($+1$) | **Affine:** $B = aA + b$ ($a > 0$) | Mono-modal with gain/offset drift (CT16 vs. CT8!) |
| **Joint Entropy** $H(A,B)$ | $-\sum p_{AB}\ln p_{AB}$ (**nats**) | Min | Arbitrary bijection (sensitive to overlap) | Multi-modal (with overlap care) |
| **MI** $I(A;B)$ | $H(A) + H(B) - H(A,B)$ (**nats**) | Max | Arbitrary nonlinear bijection (overlap-sensitive) | Multi-modal (CT $\leftrightarrow$ MR) |
| **NMI** | $\frac{H(A)+H(B)}{H(A,B)} \in [1, 2]$ (unitless) | Max ($2$) | Arbitrary nonlinear bijection + overlap-robust | Multi-modal (clinical gold standard) |

*(Note on `ddof`: Whether sample variance uses $N_{\mathrm{ov}} - 1$ (`ddof=1`) or $N_{\mathrm{ov}}$ (`ddof=0`), the exact Pearson identity holds: $(N_{\mathrm{ov}}-1)s_A s_B = N_{\mathrm{ov}}\sigma_A\sigma_B$, so the resulting NCC is mathematically identical — **provided** $\mu_A, \mu_B, \sigma_A, \sigma_B$ and the divisor all come from the **exact same overlap mask $\Omega_{\mathrm{ov}}$**!)*

**Explaining all 4 cases in `ipmi-registration` Workshop 2 (`theta = -90°..+90°` about `(10, 10)`):**
In `workshop_2`, 16-bit CT stores $\mathrm{HU} + 1000$ (so air $\approx 0$, soft tissue $\approx 1000$, bone $\approx 2000\text{–}3000$; note the filenames `ct_slice_int8.png`/`ct_slice_int16.png` actually hold *unsigned* `uint8`/`uint16` pixels), while 8-bit CT linearly rescales intensities into $[0, 255]$.
1. **Case 1 (CT16 vs. CT16) & Case 4 (CT8 vs. CT8):**
   - **SSD** reaches $0$ at $\theta = 0^\circ$, but **drops back down as $|\theta|$ grows toward $90^\circ$** because rotation around corner `(10, 10)` pushes tissue out of frame, shrinking $N_{\mathrm{ov}}$!
   - **MSD** divides by $N_{\mathrm{ov}}$, removing the overlap drop-off.
   - Because $A_8 \approx c\,A_{16}$ ($c \approx 255 / 2500 \approx 0.1$), $\mathrm{SSD}_{16}/\mathrm{SSD}_8 = \mathrm{MSD}_{16}/\mathrm{MSD}_8 = c^{-2} \approx 10^2$ (**two orders of magnitude** difference, identical curve shape!).
2. **Case 2 (CT16 vs. CT8):** Even at $\theta = 0^\circ$, $A_{16} - A_8 \approx (1 - c)A_{16} \gg 0$! Rotating away ($\theta > 0$ vs. $\theta < 0$) replaces high-intensity anatomy with lower-intensity air/edge regions asymmetrically about `(10, 10)`, making SSD/MSD **asymmetric** and failing to place a minimum at $\theta = 0^\circ$. By contrast, **NCC = +1** sharply at $\theta = 0^\circ$ because NCC is invariant to positive affine scaling!
3. **Case 3 (CT16 vs. MR16):** Intensity correspondence is **non-monotonic** (bone is bright in CT, dark in MR; fat/soft tissue differ in both). SSD, MSD, and NCC all fail to yield a reliable global optimum at $\theta = 0^\circ$, whereas **MI** and **NMI** peak cleanly at $\theta = 0^\circ$ (with NMI avoiding false peaks from shrinking overlap).

---

### Worked Example `26.1` — Rotation Matrix, Bilinear Evaluation & Diagnosing the `calcNCC` Bug (`E-P0-43`)

1. **Rotation matrix about image center $(127.5, 127.5)$ for $\theta = +5^\circ$:**
   With $\cos 5^\circ = 0.996195$ and $\sin 5^\circ = 0.087156$:
   $$\mathbf{M}(5^\circ, \mathbf{p}_c) = \begin{bmatrix}0.996195 & -0.087156 & 11.597533 \\ 0.087156 & 0.996195 & -10.627181 \\ 0 & 0 & 1\end{bmatrix}.$$
   Applying $\mathbf{M}$ to $\tilde{\mathbf{x}} = (100, 150, 1)^\top$ gives $(98.143642, 147.517598, 1)^\top$ (push), whereas pulling via $\mathbf{M}^{-1} = \mathbf{M}(-5^\circ, \mathbf{p}_c)$ gives $(102.065650, 152.311164, 1)^\top$. Numerically, $\|\mathbf{M}\mathbf{M}^{-1} - \mathbf{I}_3\|_{\max} = 8.438 \times 10^{-15}$ and $\|\mathbf{M}^{72} - \mathbf{I}_3\|_{\max} = 2.178 \times 10^{-13}$.

2. **Bilinear interpolation at $(x, y) = (1.3, 2.4)$:**
   On the $4\times 4$ grid
   $$I_M = \begin{bmatrix}10&20&30&40\\15&25&45&60\\20&35&70&90\\25&50&80&100\end{bmatrix},$$
   we have $i_0 = 1, j_0 = 2, f_x = 0.3, f_y = 0.4$, and corners $q_{00} = 45,\; q_{01} = 60,\; q_{10} = 70,\; q_{11} = 90$:
   $$I_M(1.3, 2.4) = (0.7)(0.6)(45) + (0.7)(0.4)(60) + (0.3)(0.6)(70) + (0.3)(0.4)(90) = 18.9 + 16.8 + 12.6 + 10.8 = 59.1.$$

3. **Overlap-masked `calcNCC` vs. buggy `ipmi-registration` `calcNCC` (`E-P0-43`):**
   Take a $4\times 4$ image $A$ whose first 12 pixels are $[10, 20, 30, 40, 15, 25, 35, 45, 20, 30, 40, 50]$ and whose 4 out-of-field border pixels are $200$ (e.g., bright CT table/bone), and let $B = 8A + 100$ on the 12 overlap pixels and `NaN` on the 4 border pixels.
   - **Intensity-scaling check:** $\mathrm{SSD} = 1{,}236{,}500.0$, $\mathrm{MSD} = 103{,}041.6667$. Rescaling both by $1/10$ divides SSD and MSD by exactly $10^2 = 100$ ($\mathrm{SSD}_{/10} = 12{,}365.0$, $\mathrm{MSD}_{/10} = 1{,}030.4167$).
   - **Fixed overlap-masked `calcNCC` ($N_{\mathrm{ov}} = 12$):**
     $\mu_A = 30.0$, $\mu_B = 340.0$, $\sigma_A = 12.431631$, $\sigma_B = 99.453050$, numerator $= 13{,}600.0$, denominator $= 11 \times 12.431631 \times 99.453050 = 13{,}600.0 \implies \mathrm{NCC} = \mathbf{+1.000000}$.
   - **Buggy `ipmi-registration` `calcNCC` (`w2/utils.py:57-62`, `w3/utils.py:57-62`):**
     Computes unmasked $\mu_A^{\mathrm{bug}} = 72.5$, $\sigma_A^{\mathrm{bug}} = 76.768049$ over all 16 pixels of $A$ (polluted by the 4 border pixels!) and divides by `A.size = 16` instead of $N_{\mathrm{ov}} - 1 = 11$:
     $$\mathrm{NCC}_{\mathrm{bug}} = \frac{\sum_{\mathbf{x}\in\Omega_{\mathrm{ov}}}(A - 72.5)(B - 340.0)}{16 \times 76.768049 \times 99.453050} = \mathbf{0.111332}$$
     — catastrophically misreporting a *perfect* affine match ($+1.0$) as near-zero correlation! (In `w3/utils.py:62`, it additionally throws `NameError: name 'muA' is not defined`.)

---

## `26.2` Non-Parametric Additive & Diffeomorphic Demons Derivation, Fluid/Elastic Regularization & Multi-Resolution Pyramids

### 1. From Optical Flow to Thirion's Demons Force

Assume mono-modal brightness constancy between fixed image $I_F$ and warped moving image $I_M \circ \mathcal{T}$:
$$I_M\big(\mathcal{T}(\mathbf{x}) + \delta\mathbf{u}(\mathbf{x})\big) \approx I_F(\mathbf{x}).$$
First-order Taylor expansion gives the **optical flow equation**:
$$\mathbf{g}(\mathbf{x})^\top \delta\mathbf{u}(\mathbf{x}) \approx I_F(\mathbf{x}) - I_M(\mathcal{T}(\mathbf{x})) =: d(\mathbf{x}),$$
where $\mathbf{g}(\mathbf{x}) = \nabla I_F(\mathbf{x})$ (passive) or $\nabla(I_M \circ \mathcal{T})(\mathbf{x})$ (active). Because this is **one scalar equation in two unknowns** ($\delta u_x, \delta u_y$), the component of $\delta\mathbf{u}$ tangent to iso-intensity contours is completely unconstrained — the **aperture problem**.

---

### 2. Variational Derivation & Sherman–Morrison Proof

Following Cachier et al. (2003) and Vercauteren et al. (2009), decouple similarity optimization from spatial smoothness via an auxiliary hidden transformation $\mathcal{C} \approx \mathcal{T}$ in the split energy functional:
$$E(\mathcal{C}, \mathcal{T}) = \frac{1}{\sigma_i^2}\int_\Omega \big\|I_F(\mathbf{x}) - I_M(\mathcal{C}(\mathbf{x}))\big\|_2^2\,\mathrm{d}\mathbf{x} + \frac{1}{\sigma_x^2}\int_\Omega \big\|\mathcal{C}(\mathbf{x}) - \mathcal{T}(\mathbf{x})\big\|_2^2\,\mathrm{d}\mathbf{x} + \frac{1}{\sigma_T^2}\mathcal{R}(\mathcal{T}).$$
Alternating minimization performs two tractable steps per iteration:

**Step A (Local update — fix $\mathcal{T}$, solve for $\mathcal{C} = \mathcal{T} + \delta\mathbf{u}$ pointwise):**
Linearizing $I_M(\mathcal{T}(\mathbf{x}) + \delta\mathbf{u}) \approx I_M(\mathcal{T}(\mathbf{x})) + \mathbf{g}^\top \delta\mathbf{u}$ and setting $\alpha(\mathbf{x}) := \sigma_i(\mathbf{x}) / \sigma_x$ (using local residual estimate $\sigma_i(\mathbf{x}) = |d(\mathbf{x})|$ so step size adapts automatically to noise!), we minimize pointwise:
$$\min_{\delta\mathbf{u}\in\mathbb{R}^2}\; \big(d(\mathbf{x}) - \mathbf{g}^\top \delta\mathbf{u}\big)^2 + \alpha^2 d(\mathbf{x})^2\,\|\delta\mathbf{u}\|_2^2.$$
Differentiating with respect to $\delta\mathbf{u}$ and setting to $\mathbf{0}$ yields the $2\times 2$ normal equation:
$$\big(\mathbf{g}\mathbf{g}^\top + \alpha^2 d^2 \mathbf{I}_2\big)\,\delta\mathbf{u} = d\,\mathbf{g}.$$

**Sherman–Morrison rank-1 inverse proof:** For invertible $\mathbf{A}$ and vectors $\mathbf{a}, \mathbf{b}$, $(\mathbf{A} + \mathbf{a}\mathbf{b}^\top)^{-1} = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{a}\mathbf{b}^\top\mathbf{A}^{-1}}{1 + \mathbf{b}^\top\mathbf{A}^{-1}\mathbf{a}}$. Setting $\mathbf{A} = c\mathbf{I}_2$ (with $c = \alpha^2 d^2 > 0$) and $\mathbf{a} = \mathbf{b} = \mathbf{g}$:
$$\big(\mathbf{g}\mathbf{g}^\top + c\mathbf{I}_2\big)^{-1}\mathbf{g} = \frac{1}{c}\left(\mathbf{I}_2 - \frac{\mathbf{g}\mathbf{g}^\top}{c + \|\mathbf{g}\|_2^2}\right)\mathbf{g} = \frac{1}{c}\left(1 - \frac{\|\mathbf{g}\|_2^2}{c + \|\mathbf{g}\|_2^2}\right)\mathbf{g} = \frac{\mathbf{g}}{\|\mathbf{g}\|_2^2 + c}.$$
Multiplying by $d$ recovers **Thirion's classic Demons update** (for $\alpha = 1$, matching `ipmi-registration/workshop_2/demons.py:118-126`):
$$\boxed{\delta\mathbf{u}(\mathbf{x}) = \frac{d(\mathbf{x})\,\mathbf{g}(\mathbf{x})}{\|\mathbf{g}(\mathbf{x})\|_2^2 + \alpha^2\,d(\mathbf{x})^2}, \qquad d(\mathbf{x}) = I_F(\mathbf{x}) - I_M(\mathcal{T}(\mathbf{x})).}$$
*(Notice that in flat regions where $\|\mathbf{g}\|_2 = 0$ and $d = 0$, the ratio is $0/0 = \mathrm{NaN}$ — code must guard with `denom > 0` or zero out non-finite values!)*

**Proof of uniform step-size bound:** By AM–GM, $\|\mathbf{g}\|_2^2 + \alpha^2 d^2 \ge 2\alpha |d|\,\|\mathbf{g}\|_2$, with equality iff $\|\mathbf{g}\|_2 = \alpha |d|$. Therefore, for every pixel:
$$\|\delta\mathbf{u}(\mathbf{x})\|_2 = \frac{|d|\,\|\mathbf{g}\|_2}{\|\mathbf{g}\|_2^2 + \alpha^2 d^2} \le \frac{1}{2\alpha}.$$
When $\alpha = 1$ (standard Thirion), every unsmoothed update step is strictly bounded by **$0.5$ pixels** — preventing catastrophic blow-up at weak edges without requiring a line search.

**Step B (Global regularization — fix $\mathcal{C}$, solve for $\mathcal{T}$):** For quadratic diffusion penalty $\mathcal{R}(\mathcal{T}) = \|\nabla(\mathcal{T} - \mathrm{Id})\|_F^2$ (elastic) or $\|\nabla\delta\mathbf{u}\|_F^2$ (fluid), the Euler–Lagrange optimality condition reduces to convolution with a Gaussian kernel $K_\sigma$ (the Green's function of the heat/diffusion PDE)!

---

### 3. Force Variants & Fluid vs. Elastic Regularization

- **Passive force (`use_target_grad = True`):** $\mathbf{g} = \nabla I_F$ (original Thirion 1998; fixed gradient precomputed once, fast, but can stall where target is flat even when moving boundary is nearby).
- **Active force (`use_target_grad = False`):** $\mathbf{g} = \nabla(I_M \circ \mathcal{T})$ (default in `ipmi-registration`; tracks moving edges; note `demons.py:114-115` approximates this by pulling the precomputed source gradient $\nabla I_M \circ \mathcal{T}$, which omits the Jacobian factor $\mathbf{J}_{\mathcal{T}}^\top$ of the chain rule $\nabla(I_M\circ\mathcal{T}) = \mathbf{J}_{\mathcal{T}}^\top (\nabla I_M \circ \mathcal{T})$).
- **Symmetric force (Wang et al. 2005):** $\mathbf{g} = \tfrac{1}{2}\big(\nabla I_F + \nabla(I_M\circ\mathcal{T})\big)$ (better convergence and reduced inverse-consistency bias).

**Two Gaussian smoothing parameters control mechanical behavior:**
1. **Fluid-like regularization ($\sigma_{\mathrm{fluid}} > 0$):** Smooths the *incremental update* $\delta\mathbf{u} \leftarrow K_{\sigma_{\mathrm{fluid}}} * \delta\mathbf{u}$ *before* updating $\mathcal{T}$. Allows **large, localized deformations** (since past deformations are not continually re-smoothed), mimicking viscous fluid flow.
2. **Elastic-like regularization ($\sigma_{\mathrm{elastic}} > 0$):** Smooths the *cumulative displacement field* $\mathbf{u} \leftarrow K_{\sigma_{\mathrm{elastic}}} * \mathbf{u}$ *after* updating $\mathcal{T}$. Enforces **global smoothness** and pulls extreme displacements back like an elastic membrane, but damps large displacements if $\sigma_{\mathrm{elastic}}$ is too high.

> **Sliding motion pitfall (`cine_MR_1..3`):** Between end-exhalation and deep inhalation, the lung/liver slides tangentially along the ribcage/chest wall — a **discontinuous shear** in $\mathbf{u}$. Both isotropic Gaussian fluid and elastic smoothing blur tangential velocities across this boundary, either under-recovering sliding or dragging the ribcage inward. Anisotropic or boundary-aware regularizers (outside `M26` scope) are required to preserve true anatomical sliding.

---

### 4. Additive vs. Compositive vs. Exponential-Map Diffeomorphic Demons

Let $\mathrm{Id}(\mathbf{x}) = \mathbf{x}$ denote the identity warp.

1. **Additive Demons (`workshop_2/demons.py`):**
   $$\mathbf{u}^{(k+1)} = K_{\sigma_{\mathrm{el}}} * \Big(\mathbf{u}^{(k)} + K_{\sigma_{\mathrm{fl}}} * \delta\mathbf{u}^{(k)}\Big), \qquad \mathcal{T}^{(k+1)} = \mathrm{Id} + \mathbf{u}^{(k+1)}.$$
   Adding displacement vectors does **not** preserve invertibility: even if $\mathcal{T}^{(k)}$ and $\mathrm{Id} + \delta\mathbf{u}^{(k)}$ are both diffeomorphisms, their *sum* of displacements easily folds space ($\det(\mathbf{J}_{\mathcal{T}}) \le 0$ — observed in Workshop 3 across hundreds of pixels on `cine_MR_1` vs. `cine_MR_2`!).

2. **Compositive Demons (`workshop_3` 5-step modification):**
   $$\mathcal{T}^{(k+1)} = \mathcal{T}^{(k)} \circ \big(\mathrm{Id} + K_{\sigma_{\mathrm{fl}}} * \delta\mathbf{u}^{(k)}\big), \qquad \mathbf{u}^{(k+1)} = K_{\sigma_{\mathrm{el}}} * \big(\mathcal{T}^{(k+1)} - \mathrm{Id}\big).$$
   In discrete arrays, composing $\mathcal{T}_{\mathrm{curr}}(\mathcal{T}_{\mathrm{up}}(\mathbf{x}))$ means **resampling each component** $\mathcal{T}_{\mathrm{curr},x}$ and $\mathcal{T}_{\mathrm{curr},y}$ *separately* using $\mathcal{T}_{\mathrm{up}} = \mathrm{Id} + \delta\mathbf{u}$ as the pull-back deformation field, then zeroing out `NaN` boundary displacements (`disp_field_x[np.isnan(disp_field_x)] = 0`).
   - *Critical bug fix (`E-P0-43`):* `workshop_3` Cell 13 Step 2 instructs students to write `up_def_field = np.zeros_like(disp_field_x)` (a **2D** `(H, W)` array!) and then index `up_def_field[:, :, 0]`, causing an immediate `IndexError`. The correct allocation is **`np.zeros_like(def_field)`** (`(H, W, 2)`).
   - *Subtle caveat:* Compositive Demons guarantees $\mathcal{T}^{(k+1)}$ is a diffeomorphism **only if** $\mathrm{Id} + \delta\mathbf{u}$ is itself a diffeomorphism (small update norm) and elastic smoothing does not introduce folding.

3. **Exponential-Map Diffeomorphic Demons (Vercauteren et al. 2009):**
   Treat the smoothed update $\mathbf{v} = K_{\sigma_{\mathrm{fl}}} * \delta\mathbf{u}$ as a **stationary velocity field (SVF)** and compose with its Lie-group exponential map:
   $$\mathcal{T}^{(k+1)} = \mathcal{T}^{(k)} \circ \exp(\mathbf{v}).$$
   Because $\exp(\mathbf{v})$ is the $t = 1$ flow of the ODE $\dot{\boldsymbol{\phi}}(t) = \mathbf{v}(\boldsymbol{\phi}(t))$ with $\boldsymbol{\phi}(0) = \mathrm{Id}$, it is mathematically **guaranteed** to be an orientation-preserving diffeomorphism for *any* smooth velocity field $\mathbf{v}$ (even very large velocities!). It is computed efficiently via **Scaling and Squaring** in just $S$ compositions:
   1. Choose integer $S \ge 0$ such that $\max_{\mathbf{x}} \|\mathbf{v}(\mathbf{x})\|_2 / 2^S < 0.5\text{ pixels}$ (making $\boldsymbol{\phi}_0$ guaranteed fold-free).
   2. Initialize $\boldsymbol{\phi}_0(\mathbf{x}) = \mathbf{x} + 2^{-S}\mathbf{v}(\mathbf{x})$.
   3. Repeat for $s = 0, \dots, S-1$: $\boldsymbol{\phi}_{s+1} = \boldsymbol{\phi}_s \circ \boldsymbol{\phi}_s$ (so $\boldsymbol{\phi}_S = \exp(\mathbf{v})$).

---

### 5. Multi-Resolution Gaussian Pyramids & the `E-P0-43` Coarse-Warp Discard Bug

Demons uses a first-order Taylor expansion valid only for displacements on the order of **1–2 pixels**. For large organ motion (e.g., $10\text{–}20\text{ px}$ diaphragm excursion in `cine_MR_3`), we construct a coarse-to-fine pyramid of `num_lev` levels:
- At level $\ell \in \{1, \dots, L\}$, downsample both $I_F$ and $I_M$ by factor $r_\ell = 2^{L - \ell}$ (with anti-aliasing Gaussian pre-filtering so Nyquist holds!).
- When advancing from level $\ell$ (shape $(H_\ell, W_\ell)$) to level $\ell + 1$ (shape $(H_{\ell+1}, W_{\ell+1}) \approx (2H_\ell, 2W_\ell)$), a displacement of $1\text{ pixel}$ on level $\ell$ spans **$2\text{ pixels}$** on level $\ell + 1$. Thus the exact upsampling law is:
  $$\mathbf{u}^{(\ell+1)} = 2\,\mathrm{Up}_2\!\big(\mathbf{u}^{(\ell)}\big), \qquad \mathcal{T}^{(\ell+1)}(\mathbf{x}) = \mathbf{x} + \mathbf{u}^{(\ell+1)}(\mathbf{x}).$$
  *(Note: If image dimensions are odd, pass exact `output_shape=target.shape` to `skimage.transform.resize` rather than factor `2` in `rescale`, and scale `disp_field_x` by `target.shape[0] / prev_shape[0]`.)*

> **Critical bug in `ipmi-registration` (`E-P0-43`):** Both `workshop_2/demons.py:51-59` and `workshop_3/demonsV2.py:57-65` correctly compute the upsampled `disp_field_x` and `disp_field_y`, and then immediately write:
> ```python
> def_field = np.zeros((X.shape[0], X.shape[1], 2))
> def_field[:, :, 0] = X  # BUG: forgets "+ disp_field_x"!
> def_field[:, :, 1] = Y  # BUG: forgets "+ disp_field_y"!
> ```
> resetting `def_field` to the **identity** at every pyramid level and silently discarding the entire coarse-level registration! Moreover, when `check_MSD` triggers on `MSD > prev_MSD`, `demons.py:192-198` restores `def_field = def_field_prev` without restoring `disp_field_x/y`, corrupting the displacement handed to the next level. Both bugs are fixed in `L33_solutions.py`.

---

### Worked Example `26.2` — Sherman–Morrison Verification, Step Bound & 1D Additive vs. Compositive Update

1. **Sherman–Morrison check:** Let $\mathbf{g} = (3, 4)^\top$ ($\|\mathbf{g}\|_2 = 5$), $\alpha = 1$, and $d = 5$. Then $c = \alpha^2 d^2 = 25$ and the normal-equation matrix is:
   $$\mathbf{H} = \mathbf{g}\mathbf{g}^\top + 25\mathbf{I}_2 = \begin{bmatrix}9&12\\12&16\end{bmatrix} + \begin{bmatrix}25&0\\0&25\end{bmatrix} = \begin{bmatrix}34&12\\12&41\end{bmatrix}, \qquad \det(\mathbf{H}) = 34(41) - 144 = 1{,}250.$$
   Directly inverting gives:
   $$\delta\mathbf{u} = \frac{1}{1{,}250}\begin{bmatrix}41&-12\\-12&34\end{bmatrix}\begin{bmatrix}15\\20\end{bmatrix} = \frac{1}{1{,}250}\begin{bmatrix}375\\500\end{bmatrix} = \begin{bmatrix}0.30\\0.40\end{bmatrix}.$$
   The closed-form Demons formula matches identically: $\delta\mathbf{u} = \frac{5}{25 + 25}(3, 4)^\top = (0.30, 0.40)^\top$, with $\|\delta\mathbf{u}\|_2 = 0.50 = \frac{1}{2\alpha}$ (the exact worst-case bound because $\|\mathbf{g}\|_2 = \alpha|d|$!). For larger mismatch $d = 20$, the step *shrinks* to $\delta\mathbf{u} = \frac{20}{25 + 400}(3, 4)^\top = (0.141176, 0.188235)^\top$ ($\|\delta\mathbf{u}\|_2 = 0.235294 < 0.50$); for $d = 1$, $\delta\mathbf{u} = \frac{1}{26}(3,4)^\top = (0.115385, 0.153846)^\top$ ($\|\delta\mathbf{u}\|_2 = 0.192308$). Halving $\alpha = 0.5$ at $d = 10$ hits the new bound $\|\delta\mathbf{u}\|_2 = 1.00 = 1/(2\cdot 0.5)$.

2. **1D Additive vs. Compositive update:** On $x \in \{0, 1, 2, 3\}$ with $\mathbf{u}_{\mathrm{curr}} = [0.0, 0.4, 0.8, 0.2]$ (so $\mathcal{T}_{\mathrm{curr}} = [0.0, 1.4, 2.8, 3.2]$) and update $\delta\mathbf{u} = [0.0, -0.3, -0.5, 0.0]$ (so $\mathcal{T}_{\mathrm{up}} = [0.0, 0.7, 1.5, 3.0]$):
   - **Additive:** $\mathcal{T}_{\mathrm{add}} = \mathcal{T}_{\mathrm{curr}} + \delta\mathbf{u} = [0.0, 1.1, 2.3, 3.2]$ ($\mathbf{u}_{\mathrm{add}} = [0.0, 0.1, 0.3, 0.2]$).
   - **Compositive (linear pull-back):** $\mathcal{T}_{\mathrm{comp}}(1) = \mathcal{T}_{\mathrm{curr}}(0.7) = 0.3(0.0) + 0.7(1.4) = 0.98$, and $\mathcal{T}_{\mathrm{comp}}(2) = \mathcal{T}_{\mathrm{curr}}(1.5) = 0.5(1.4) + 0.5(2.8) = 2.10$, giving $\mathcal{T}_{\mathrm{comp}} = [0.0, 0.98, 2.10, 3.2]$ ($\mathbf{u}_{\mathrm{comp}} = [0.0, -0.02, 0.10, 0.20]$).

3. **Scaling-and-squaring intuition:** Take the 1D velocity $v(x) = -2\sin(\pi x / 4)$. Adding directly yields $\mathcal{T}'(0) = 1 - \frac{\pi}{2} = -0.570796 < 0$ (**folding!**). With $S = 3$ ($2^S = 8$), the initial displacement $v(x)/8$ has derivative $1 - \frac{\pi}{16} = +0.803650 > 0$ (strictly increasing!). Squaring 3 times gives $\phi_3'(0) = (1 - \pi/16)^8 = 0.173995 > 0$, closely approximating the exact Lie-group flow derivative $e^{-\pi/2} = 0.207880 > 0$.

---

## `26.3` $2\times 2$ Jacobian Determinant $\det(\mathbf{J}_{\mathcal{T}})\le 0$ Folding Diagnostics & Topology Preservation

### 1. The Deformation Jacobian Matrix & Area Interpretation

For a 2D transformation $\mathcal{T}(x, y) = \big(\mathcal{T}_x(x, y),\; \mathcal{T}_y(x, y)\big)^\top = (x + u_x(x, y),\; y + u_y(x, y))^\top$, the **$2\times 2$ Jacobian matrix** measures local linear stretch, shear, and rotation:
$$\mathbf{J}_{\mathcal{T}}(\mathbf{x}) = \begin{bmatrix}
\dfrac{\partial \mathcal{T}_x}{\partial x} & \dfrac{\partial \mathcal{T}_x}{\partial y} \\[8pt]
\dfrac{\partial \mathcal{T}_y}{\partial x} & \dfrac{\partial \mathcal{T}_y}{\partial y}
\end{bmatrix}
= \mathbf{I}_2 + \begin{bmatrix}
\dfrac{\partial u_x}{\partial x} & \dfrac{\partial u_x}{\partial y} \\[8pt]
\dfrac{\partial u_y}{\partial x} & \dfrac{\partial u_y}{\partial y}
\end{bmatrix}.$$
Its scalar **Jacobian determinant** is
$$\det\!\big(\mathbf{J}_{\mathcal{T}}(\mathbf{x})\big) = \frac{\partial \mathcal{T}_x}{\partial x}\frac{\partial \mathcal{T}_y}{\partial y} - \frac{\partial \mathcal{T}_x}{\partial y}\frac{\partial \mathcal{T}_y}{\partial x}.$$

Under the **pull-back convention** ($\mathcal{T} : \Omega_F \to \Omega_M$), an infinitesimal area element $\mathrm{d}A_F$ in the fixed image pulls back from area $\mathrm{d}A_M = |\det(\mathbf{J}_{\mathcal{T}})|\,\mathrm{d}A_F$ in the moving image:

| Value of $\det(\mathbf{J}_{\mathcal{T}}(\mathbf{x}))$ | Moving $\to$ Fixed Geometric Meaning | Topological Status |
|---|---|---|
| $> 1$ | Fixed region samples a **larger** moving region $\implies$ organ **contracted / compressed** moving $\to$ fixed | Valid, orientation-preserving |
| $= 1$ | **Incompressible / area-preserving** (identity, rigid rotation, pure shear) | Valid, orientation-preserving |
| $0 < \det(\mathbf{J}_{\mathcal{T}}) < 1$ | Fixed region samples a **smaller** moving region $\implies$ organ **expanded / stretched** moving $\to$ fixed | Valid, orientation-preserving |
| $= 0$ | Degenerate **collapse** (area mapped to a line or point; non-invertible) | **Singular / Folding** |
| $< 0$ | Local **inversion / tearing / self-intersection** (space folds over itself) | **Invalid / Folding** |

*(Watch the direction! In **pull-back** convention, $\det(\mathbf{J}_{\mathcal{T}}) > 1$ means fixed pixels pull from a wider moving region — so the anatomy looks **shrunk** in the fixed frame compared to the moving frame. In push-forward convention, the interpretation reverses!)*

---

### 2. Chain-Rule Proof of Topology Preservation

A smooth map $\mathcal{T} : \Omega \to \Omega$ is a **diffeomorphism** if it is bijective, continuously differentiable ($C^1$), and has a $C^1$ inverse. By the Inverse Function Theorem, local invertibility and orientation preservation hold everywhere iff $\det(\mathbf{J}_{\mathcal{T}}(\mathbf{x})) > 0$ for all $\mathbf{x} \in \Omega$.

**Theorem (Closure under Composition):** If $\mathcal{T}_1$ and $\mathcal{T}_2$ are orientation-preserving diffeomorphisms, then their composition $\mathcal{T}_{\mathrm{comp}} = \mathcal{T}_1 \circ \mathcal{T}_2$ is also an orientation-preserving diffeomorphism.

**Proof:** By the multivariable chain rule and multiplicativity of determinants,
$$\mathbf{J}_{\mathcal{T}_1 \circ \mathcal{T}_2}(\mathbf{x}) = \mathbf{J}_{\mathcal{T}_1}\!\big(\mathcal{T}_2(\mathbf{x})\big)\,\mathbf{J}_{\mathcal{T}_2}(\mathbf{x}) \implies \det\!\big(\mathbf{J}_{\mathcal{T}_1 \circ \mathcal{T}_2}(\mathbf{x})\big) = \underbrace{\det\!\big(\mathbf{J}_{\mathcal{T}_1}(\mathcal{T}_2(\mathbf{x}))\big)}_{>\,0}\,\underbrace{\det\!\big(\mathbf{J}_{\mathcal{T}_2}(\mathbf{x})\big)}_{>\,0} > 0.$$
This is the exact mathematical reason **Diffeomorphic Demons** eliminates folding: composing small positive-determinant updates preserves $\det(\mathbf{J}_{\mathcal{T}}) > 0$ across arbitrarily many iterations (up to discrete resampling approximation error).

---

### 3. Practical Folding Diagnostics & Log-Jacobian Maps

For any 2D deformation field `def_field` of shape `(H, W, 2)` (`(x, y)` channels), replace `workshop_3/utils.py`'s slow double `for`-loop with vectorized NumPy slicing:
```python
grad_tx_x, grad_tx_y = np.gradient(def_field[:, :, 0])
grad_ty_x, grad_ty_y = np.gradient(def_field[:, :, 1])
det_J = grad_tx_x * grad_ty_y - grad_tx_y * grad_ty_x
```
Always report **four complementary metrics**:
1. **Folding count & percentage:** `n_fold = int(np.sum(det_J <= 0.0))` and `100.0 * n_fold / det_J.size` (target: `0` / `0.00%`).
2. **Minimum & maximum determinant:** `det_J.min()` and `det_J.max()` (check for implausible spikes such as `> 3.5` noted in `workshop_3` Cell 9).
3. **Standard deviation of log-Jacobian** (evaluated on valid positive pixels): $\mathrm{Std}\big[\ln\det(\mathbf{J}_{\mathcal{T}})\big]$ — symmetric around $0$ because contraction by $2\times$ ($\ln 2 = +0.693$) and expansion by $2\times$ ($\ln 0.5 = -0.693$) receive equal magnitude!
4. **Visual map:** Plot $\det(\mathbf{J}_{\mathcal{T}})^\top$ (in `'standard orientation'`) with a diverging colormap centered at $1.0$ (or log-Jacobian centered at $0.0$) and overlay contours at $\det(\mathbf{J}_{\mathcal{T}}) = 0$.

---

### Worked Example `26.3` — Analytical vs. Finite-Difference Jacobians & Chain Rule

1. **Rigid rotation ($\theta = 30^\circ$):** $\mathbf{J}_{\mathcal{T}} = \begin{bmatrix}\cos 30^\circ & -\sin 30^\circ \\ \sin 30^\circ & \cos 30^\circ\end{bmatrix} \implies \det(\mathbf{J}_{\mathcal{T}}) = \cos^2 30^\circ + \sin^2 30^\circ = \mathbf{1.000000}$ (zero folding, area-preserving).
2. **Anisotropic scaling ($s_x = 1.2,\; s_y = 0.8$):** $\det(\mathbf{J}_{\mathcal{T}}) = 1.2 \times 0.8 = \mathbf{0.960000}$ (valid slight area expansion moving $\to$ fixed).
3. **Folding sinusoidal warp:** Let $u_x(x, y) = -1.5\sin(\pi x / 4)$, $u_y(x, y) = 0$. Then $\mathbf{J}_{\mathcal{T}} = \mathrm{diag}\!\big(1 - \frac{3\pi}{8}\cos(\pi x/4),\; 1\big)$, so:
   - At $x = 0$: $\partial_x u_x = -\frac{3\pi}{8} = -1.178097 \implies \det(\mathbf{J}_{\mathcal{T}}) = \mathbf{-0.178097 < 0}$ (**FOLDING!**). Central finite difference with $h = 1$ gives $\frac{u_x(1) - u_x(-1)}{2} = -1.060660 \implies \det_{\mathrm{FD}} = \mathbf{-0.060660 < 0}$ (still flags the fold, though finite-difference smoothing underestimates the peak severity slightly).
   - At $x = 1$: $\det(\mathbf{J}_{\mathcal{T}}) = +0.166959$ (valid severe stretch).
   - At $x = 2$: $\det(\mathbf{J}_{\mathcal{T}}) = +1.000000$.
   - At $x = 4$: $\det(\mathbf{J}_{\mathcal{T}}) = +2.178097$ (valid compression).
4. **Multiplicative chain rule:** Take $\mathcal{T}_2(x, y) = (x + 0.3\sin y,\; y + 0.2x)$ and $\mathcal{T}_1(u, v) = (1.1u + 0.2\sin v,\; 0.9v)$. At $(x, y) = (1.0, 0.5)$, $\mathcal{T}_2(1.0, 0.5) = (1.143828, 0.700000)$. Computing each determinant:
   $$\det(\mathbf{J}_{\mathcal{T}_1}(\mathcal{T}_2)) = 1.1 \times 0.9 = 0.990000, \qquad \det(\mathbf{J}_{\mathcal{T}_2}(1.0, 0.5)) = 1 - 0.06\cos(0.5) = 0.947345,$$
   $$\det(\mathbf{J}_{\mathcal{T}_1\circ\mathcal{T}_2}(1.0, 0.5)) = 0.937872 = 0.990000 \times 0.947345 > 0.$$

---

## `26.4` Deep Registration: Unsupervised 2D Deformable U-Net DDF (`grid_sample` / `gather_nd`, Bending Energy) & MONAI `GlobalNet` Affine

### 1. Amortized Unsupervised Registration Objective

Classical Demons optimizes a separate deformation field $\mathbf{u}$ *from scratch* for every new image pair $(I_F, I_M)$, requiring seconds to minutes per pair. **Unsupervised deep registration** (Balakrishnan et al., VoxelMorph 2019; `MPHY0041`, `MPHY0043`) trains a neural network $f_{\boldsymbol{\theta}}$ across a dataset $\mathcal{D} = \{(I_F^{(n)}, I_M^{(n)})\}_{n=1}^N$ to predict the warp **in a single forward pass** — no ground-truth deformation fields needed!
$$\hat{\boldsymbol{\theta}} = \arg\min_{\boldsymbol{\theta}}\; \frac{1}{N}\sum_{n=1}^N \Big[\mathcal{L}_{\mathrm{sim}}\!\big(I_F^{(n)},\; I_M^{(n)} \circ (\mathrm{Id} + f_{\boldsymbol{\theta}}(I_M^{(n)}, I_F^{(n)}))\big) + \lambda_{\mathrm{reg}}\,\mathcal{R}\!\big(f_{\boldsymbol{\theta}}(I_M^{(n)}, I_F^{(n)})\big)\Big].$$
Here the network takes the channel-concatenated pair $[I_M, I_F]$ and outputs a dense displacement field (DDF) $\mathbf{u} = f_{\boldsymbol{\theta}}(I_M, I_F)$ (or global affine parameters converted into a DDF in `GlobalNet`).

---

### 2. Differentiable Bilinear Spatial Transformer & Backpropagation Gradients

For $\nabla_{\boldsymbol{\theta}} \mathcal{L}_{\mathrm{sim}}$ to flow back into $f_{\boldsymbol{\theta}}$, the image-warping operator $W(I_M, \mathcal{T})(\mathbf{x}) = I_M(\mathcal{T}(\mathbf{x}))$ must be differentiable with respect to the sampling coordinates $\mathcal{T}(\mathbf{x}) = (x, y)^\top$. Using bilinear interpolation (§26.1.3) with $i_0 = \lfloor x \rfloor$, $j_0 = \lfloor y \rfloor$, $f_x = x - i_0$, $f_y = y - j_0$:
$$\frac{\partial W}{\partial x} = (1 - f_y)\,(q_{10} - q_{00}) + f_y\,(q_{11} - q_{01}), \qquad \frac{\partial W}{\partial y} = (1 - f_x)\,(q_{01} - q_{00}) + f_x\,(q_{11} - q_{10}).$$
These sub-gradients are exact everywhere except on integer grid lines (where `floor`/`ceil` jump, assigned zero sub-gradient by autograd), enabling end-to-end training via `loss.backward()` (PyTorch) or `tf.GradientTape` (TF 2.x).

**Exact PyTorch vs. TensorFlow 2.x coordinate-system comparison (`MPHY0041`):**

| Detail | PyTorch (`pt_utils.py`) | TensorFlow 2.x (`tf_utils.py`) |
|---|---|---|
| Image tensor shape | `(B, C, H, W)` (channels-first) | `(B, H, W, C)` (channels-last) |
| DDF tensor shape | `(B, 2, H, W)` | `(B, H, W, 2)` |
| Reference grid domain | **`[-1, 1]`** normalized (`torch.linspace(-1, 1, H)`) | **Pixel coords** `[0, H-1]` × `[0, W-1]` (`tf.range`) |
| `F.grid_sample` axis swap | Last dim must be **`(x, y) = (col, row)`**! So `permute(0, 2, 3, 1)[..., [1, 0]]` | `tf.gather_nd` indexes **`(row, col) = (i, j)`** directly |
| `align_corners` semantics | `False`: $x_{\mathrm{norm}} = \frac{2(i + 0.5)}{H} - 1$ (pixel centers inside $(-1, 1)$); `True`: $\frac{2i}{H-1} - 1$ | Exact integer grid corners $i \in \{0, \dots, H-1\}$ |
| Default boundary padding | `padding_mode='zeros'` (default) | Clipped replicate: `tf.clip_by_value(..., 0, H-1)` |
| Latent bugs in upstream code (`E-P0-41`) | `ref_grids` created on CPU if `None`; `torch.squeeze` drops `B=1` dim; `hub` UNet final **sigmoid** squashes 32 intermediate channels into $(0,1)$! | `self.up_stack` has **3** layers vs. **2** `skips` (`up_stack[2]` dead!); extensionless `.save()` fails in Keras 3 (use `.keras`) |

---

### 3. Regularizers: Diffusion Norm, Bending Energy & Coordinate-Scale Mismatch (`E-P0-41`)

1. **First-order diffusion gradient norm (`gradient_norm`):**
   $$\mathcal{R}_{\mathrm{grad},2}(\mathbf{u}) = \frac{1}{2|\Omega'|}\sum_{\mathbf{x}\in\Omega'}\sum_{c\in\{x,y\}}\!\left[\left(\frac{\partial u_c}{\partial x}\right)^2 + \left(\frac{\partial u_c}{\partial y}\right)^2\right] \quad (\text{or } L_1\text{ total variation: } |\partial_x u_c| + |\partial_y u_c|).$$
   Penalizes local displacement variation, pushing $\mathbf{u}$ toward a **constant translation** ($\mathcal{R}_{\mathrm{grad},2} = 0$ iff $\mathbf{u}$ is constant).

2. **Second-order Bending Energy (`bending_energy`):**
   $$\mathcal{R}_{\mathrm{BE}}(\mathbf{u}) = \frac{1}{2|\Omega''|}\sum_{\mathbf{x}\in\Omega''}\sum_{c\in\{x,y\}}\!\left[\left(\frac{\partial^2 u_c}{\partial x^2}\right)^2 + \left(\frac{\partial^2 u_c}{\partial y^2}\right)^2 + 2\left(\frac{\partial^2 u_c}{\partial x\,\partial y}\right)^2\right].$$
   The factor $2$ reflects the symmetry of the Hessian ($\partial_{xy} = \partial_{yx}$), so the integrand is literally the squared **Frobenius norm** $\|\nabla^2 u_c\|_F^2$! Consequently, **every pure affine transformation** ($\mathbf{u}(\mathbf{x}) = \mathbf{A}\mathbf{x} + \mathbf{t}$) has **zero bending energy** ($\mathcal{R}_{\mathrm{BE}} = 0$), allowing global scaling/rotation/shear without penalty while suppressing unphysical high-curvature ripples.

3. **Exact derivation of the `[-1, 1]` vs. pixel-coordinate regularizer scale mismatch (`E-P0-41`):**
   Both `MPHY0041/pt_train.py:23` and `MPHY0041/tf_train.py:21` set `weight_regulariser = 0.01`, **even though** PyTorch outputs $\mathbf{u}_{\mathrm{norm}}$ in `[-1, 1]` units while TensorFlow outputs $\mathbf{u}_{\mathrm{px}}$ in pixel units `[0..H-1]`!
   Let $\mathbf{u}_{\mathrm{px}} = s\,\mathbf{u}_{\mathrm{norm}}$, where for a square image of size $H \times H$:
   $$s = \begin{cases} H / 2, & \text{PyTorch } \texttt{align\_corners=False}\text{ (step } \Delta = 2/H\text{)}, \\ (H - 1) / 2, & \text{PyTorch } \texttt{align\_corners=True}\text{ (step } \Delta = 2/(H-1)\text{)}. \end{cases}$$
   - When the discrete derivative `gradient_dx`/`gradient_dy` is taken **with respect to pixel index** (ignoring $\Delta$, as in both `pt_utils.py` and `tf_utils.py`):
     $$\frac{\mathcal{R}_{\mathrm{grad},2}(\mathbf{u}_{\mathrm{px}})}{\mathcal{R}_{\mathrm{grad},2}(\mathbf{u}_{\mathrm{norm}})} = s^2, \qquad \frac{\mathcal{R}_{\mathrm{BE}}(\mathbf{u}_{\mathrm{px}})}{\mathcal{R}_{\mathrm{BE}}(\mathbf{u}_{\mathrm{norm}})} = s^2.$$
     For $H = 128$ (`align_corners=False`), $s = 64 \implies s^2 = \mathbf{4{,}096\times}$! Identical physical deformations are penalized **$4{,}096$ times more weakly** in PyTorch than in TensorFlow — effectively turning off regularization in PyTorch (or over-smoothing in TF)!
   - If physical normalized spacing $\Delta = 1/s$ *were* also placed in the denominator of $\partial_x$ (so $\partial / \partial x_{\mathrm{norm}} = s\,\partial/\partial i$), then $\mathcal{R}_{\mathrm{grad},2}$ scales as $s^4$ (for $\mathbf{u}_{\mathrm{px}}$ vs $\mathbf{u}_{\mathrm{norm}}$) and $\mathcal{R}_{\mathrm{BE}}$ scales as **$s^6 = 64^6 = 68{,}719{,}476{,}736$**!
   - **Remediation:** Always convert displacements into a single canonical coordinate unit (either pixel units or `[0, 1]`/`[-1, 1]` normalized units) *before* computing $\mathcal{R}_{\mathrm{grad},2}$ or $\mathcal{R}_{\mathrm{BE}}$.

4. **Fixing the commented-out differentiable NCC losses in `tf_utils.py:155-168` (`E-P0-41`):**
   - `normalised_cross_correlation` computes `tf.reduce_mean(ps, axis=[1, 2, 3])` **without `keepdims=True`**, crashing broadcast subtraction on `(B, H, W, C)`.
   - `normalised_cross_correlation2` computes `tf.sqrt(tf.square(mean_t) - tf.reduce_mean(tf.square(ts), ...))`, which reverses the variance identity $\mathrm{Var}[X] = \mathbb{E}[X^2] - \mathbb{E}[X]^2$, taking the square root of a **negative number** $\to$ **`NaN`**!
   - **Corrected batch-safe NCC loss (minimize $1 - \mathrm{NCC} \in [0, 2]$):**
     ```python
     def ncc_loss_tf(y_true, y_pred, eps=1e-6):
         dt = y_true - tf.reduce_mean(y_true, axis=[1, 2, 3], keepdims=True)
         dp = y_pred - tf.reduce_mean(y_pred, axis=[1, 2, 3], keepdims=True)
         num = tf.reduce_sum(dt * dp, axis=[1, 2, 3])
         den = tf.sqrt(tf.reduce_sum(dt ** 2, axis=[1, 2, 3]) *
                       tf.reduce_sum(dp ** 2, axis=[1, 2, 3]) + eps)
         return 1.0 - num / den  # shape: (B,)
     ```

---

### 4. MONAI `GlobalNet` Affine Registration & Coarse-to-Fine Cascades (`MPHY0043`)

For large initial global misalignment (rotations up to $\pm 45^\circ$, scaling $0.9\text{–}1.1$), a dense deformable U-Net easily gets trapped in local minima. **Parametric global affine registration** constrains the output space to 6 degrees of freedom in 2D (or 12 DoF in 3D):
$$\mathbf{u}_{\mathrm{aff}}(\mathbf{x}) = (\mathbf{A} - \mathbf{I}_2)\mathbf{x} + \mathbf{t}, \qquad \mathbf{A} \in \mathbb{R}^{2\times 2},\; \mathbf{t} \in \mathbb{R}^2.$$
In `MPHY0043/tutorials/registration/registration_mednist.ipynb`:
- `MedNISTDataset` (label `4`: X-ray hands, `(64, 64)`, scaled to `[0, 1]`) generates synthetic moving/fixed pairs via `RandRotateD(range_x=np.pi/4)` and `RandZoomD(0.9, 1.1)`.
- **`GlobalNet`** (`in_channels=2`, `image_size=(64, 64)`, `num_channel_initial=16`, `depth=3`) uses an encoder–decoder backbone with an affine regression head initialized near identity ($\mathbf{A}_0 = \mathbf{I}_2, \mathbf{t}_0 = \mathbf{0}$) to directly output the dense affine DDF `(B, 2, 64, 64)`.
- **`Warp()`** applies the predicted DDF to `moving` via a C++/CUDA differentiable bilinear resampler, returning `(B, 1, 64, 64)`.
- **Loss discrepancy (`E-P2-14`):** `MPHY0043/tutorials/registration/readme.md:7` states *"mean square errors"*, whereas the notebook actually trains with **`torch.nn.L1Loss()`** (MAE). $L_1$ loss is strictly more robust to intensity outliers/borders than $L_2$ MSE (linear vs. quadratic gradient penalty for large errors). Always state the exact implemented loss explicitly!
- **Evaluation hygiene (`E-P1-06`):** Upstream Cell 11 hardcodes `device = torch.device("cpu")` and Cell 16 validates without `model.eval()` or `torch.no_grad()`, computing zero quantitative metrics (e.g., before- vs. after-registration `L1Loss`, `MSE`, and `NCC`). Both are corrected in **Lab `L34`**.

In clinical pipelines, affine and deformable stages form a **cascade**:
$$\mathcal{T}_{\mathrm{total}}(\mathbf{x}) = \mathcal{T}_{\mathrm{deform}}\!\big(\mathcal{T}_{\mathrm{aff}}(\mathbf{x})\big),$$
first removing global pose/scale, then resolving local soft-tissue elasticity with a bending-energy-regularized U-Net DDF.

---

### Worked Example `26.4` — Bilinear Gradients, Affine-Invariant Bending Energy & PT/TF Scale Factor

1. **Analytical bilinear gradient at $(x, y) = (1.3, 2.4)$** (same $4\times 4$ grid as Example `26.1`: $q_{00}=45, q_{01}=60, q_{10}=70, q_{11}=90$, $f_x=0.3, f_y=0.4$):
   $$\frac{\partial W}{\partial x} = (0.6)(70 - 45) + (0.4)(90 - 60) = 15.0 + 12.0 = \mathbf{27.0},$$
   $$\frac{\partial W}{\partial y} = (0.7)(60 - 45) + (0.3)(90 - 70) = 10.5 + 6.0 = \mathbf{16.5}.$$
   Central finite differences ($\epsilon = 10^{-6}$) give $\partial_x W = 27.000000$ and $\partial_y W = 16.500000$ (error $< 10^{-8}$).

2. **Diffusion norm vs. Bending Energy on a $7\times 7$ grid:**
   - **(a) Pure affine DDF** $u_x = 0.1x - 0.05y + 2,\; u_y = 0.05x + 0.1y - 1$:
     $$\mathcal{R}_{\mathrm{grad},2}(\mathbf{u}) = \frac{(0.1^2 + (-0.05)^2) + (0.05^2 + 0.1^2)}{2} = \mathbf{0.012500}, \qquad \mathcal{R}_{\mathrm{BE}}(\mathbf{u}) = \mathbf{1.00 \times 10^{-32} \approx 0}.$$
     Bending energy vanishes identically for *every* affine warp, whereas first-order diffusion unfairly penalizes rotation/scaling!
   - **(b) Quadratic bending DDF** $u_x = 0.02x^2 + 0.01xy,\; u_y = 0.01y^2$:
     Exact second derivatives are $\partial_{xx}u_x = 0.04, \partial_{yy}u_x = 0, \partial_{xy}u_x = 0.01$ and $\partial_{xx}u_y = 0, \partial_{yy}u_y = 0.02, \partial_{xy}u_y = 0$. Hence:
     $$\mathcal{R}_{\mathrm{BE}}(\mathbf{u}) = \frac{\big(0.04^2 + 0^2 + 2\cdot 0.01^2\big) + \big(0^2 + 0.02^2 + 0^2\big)}{2} = \frac{0.0018 + 0.0004}{2} = \mathbf{0.001100},$$
     matching the central-difference operator identically ($\mathcal{R}_{\mathrm{grad},2} = 0.015700$).

3. **Exact PT vs. TF regularizer mismatch for $H = W = 128$:**
   With `u_px = (H/2) * u_norm = 64 * u_norm` (`align_corners=False`):
   - An affine dilation $\mathbf{u}_{\mathrm{px}} = (0.05x, -0.05y)$ yields $\mathcal{R}_{\mathrm{grad},2}(\mathbf{u}_{\mathrm{px}}) = 0.0025$, vs. $\mathcal{R}_{\mathrm{grad},2}(\mathbf{u}_{\mathrm{norm}}) = 6.1035 \times 10^{-7}$ — a factor of **$64^2 = 4{,}096\times$**!
   - At `weight_regulariser = 0.01`, TF adds $2.50 \times 10^{-5}$ to the loss, whereas PT adds only $6.10 \times 10^{-9}$! For `align_corners=True`, the ratio is $63.5^2 = 4{,}032.25\times$.
   - For the quadratic field above, unscaled pixel-index bending energy also differs by $64^2 = \mathbf{4{,}096\times}$; if physical normalized grid spacing $\Delta = 2/H$ is included in the second derivatives, the ratio explodes to **$64^6 = 68{,}719{,}476{,}736\times$**.

---

## `26.Q` Worked Q&A & "Watch Out!" Pitfall Box

> [!WARNING]
> **Watch Out! — Six High-Frequency Registration Exam & Lab Pitfalls**
> 1. **`[-1, 1]` vs. pixel-coordinate regularizer scale (`E-P0-41`):** Using the same `weight_regulariser = 0.01` in PyTorch (`grid_sample`, `[-1, 1]`) and TF (`gather_nd`, `[0..H-1]`) silently changes the effective regularization strength by $(H/2)^2 = 4{,}096\times$ for $128\times 128$ images! Convert displacements to a shared coordinate unit before regularizing.
> 2. **`calcNCC` overlap mask & divisor (`E-P0-43`):** Never compute $\mu_A, \sigma_A$ on all finite pixels of $A$ independently of $B$'s `NaN`s, and never divide by `A.size`. Restrict $\mu_A, \mu_B, \sigma_A, \sigma_B$ and the divisor $(N_{\mathrm{ov}} - 1)$ strictly to the **joint** finite mask $\Omega_{\mathrm{ov}}$.
> 3. **Multi-resolution coarse-warp discard (`E-P0-43`):** After upsampling `disp_field_x/y` by $2\times$ at the start of level $\ell + 1$, you **must** initialize `def_field[:, :, 0] = X + disp_field_x` (NOT `= X`!). Also keep `disp_field_x/y` synchronized with `def_field_prev` when `check_MSD` reverts a bad step.
> 4. **Reversed variance sign in NCC (`E-P0-41`):** `sqrt(mean^2 - mean(x^2))` yields `NaN` on every non-constant image; always write `sqrt(mean(x^2) - mean^2 + eps)` (or sum squared centered deviations `dp = x - mean(x)`).
> 5. **`F.grid_sample` `(x, y)` axis order & `squeeze`:** `torch.meshgrid(..., indexing='ij')` produces `(row, col)` order, whereas `F.grid_sample` expects `(col, row)` = `(x, y)` in its last dimension. Never use bare `torch.squeeze(warped)` (it kills batch dim `B = 1`); use `warped.squeeze(1)`.
> 6. **Entropy units & `NaN` masking:** Always state **nats** ($\ln$) vs. **bits** ($\log_2$); mask non-finite pixels *before* `np.histogram2d`, and guard $0 \ln 0 = 0$ via boolean indexing `p > 0` instead of relying on `np.nansum` warnings.

---

### End-of-Chapter Questions with Worked Answers

**`Q1` (Entropy units & bounds).** A 256-bin 8-bit image has a perfectly flat histogram. What is its entropy in **nats** and in **bits**? If a second image is a strict invertible nonlinear function of the first, what are $I(A;B)$ and $\mathrm{NMI}(A,B)$?

**Answer `Q1`:** Each bin has $p_a = 1/256$.
$$H(A) = \ln 256 = \mathbf{5.545177\text{ nats}}, \qquad H_2(A) = \log_2 256 = \mathbf{8.0\text{ bits}}.$$
Because $B = f(A)$ is bijective, $H(B) = H(A,B) = H(A)$, so $I(A;B) = H(A) = 5.545177\text{ nats} = 8.0\text{ bits}$ and $\mathrm{NMI}(A,B) = (H(A)+H(B))/H(A,B) = \mathbf{2.0}$ (exact maximum, unit-invariant).

**`Q2` (Composition of rotations about a non-origin center).** Prove algebraically and verify numerically that rotating by $\theta_1 = 15^\circ$ and then $\theta_2 = 25^\circ$ about $\mathbf{p} = (50, 80)^\top$ equals a single $40^\circ$ rotation about $\mathbf{p}$, and give the resulting translation vector $(t_x, t_y)^\top$.

**Answer `Q2`:** Since $\mathbf{T}_1\mathbf{T}_2 = \mathbf{I}_3$,
$$\mathbf{M}(\theta_2, \mathbf{p})\,\mathbf{M}(\theta_1, \mathbf{p}) = \mathbf{T}_2\mathbf{R}(\theta_2)\underbrace{\mathbf{T}_1\mathbf{T}_2}_{\mathbf{I}_3}\mathbf{R}(\theta_1)\mathbf{T}_1 = \mathbf{T}_2\mathbf{R}(\theta_1 + \theta_2)\mathbf{T}_1 = \mathbf{M}(40^\circ, \mathbf{p}).$$
With $\cos 40^\circ = 0.766044$ and $\sin 40^\circ = 0.642788$:
$$t_x = 50(1 - 0.766044) + 80(0.642788) = \mathbf{63.1208}, \qquad t_y = 80(1 - 0.766044) - 50(0.642788) = \mathbf{-13.4229}.$$

**`Q3` (Pull-back rotation direction & segmentation labels).** Why does passing $\mathbf{M}(+30^\circ)$ to `interpn` pull-back resampling make the image appear rotated **clockwise**? Which interpolation kernel must be used when warping a binary segmentation mask?

**Answer `Q3`:** Pull-back sets $I_{\mathrm{out}}(\mathbf{x}_F) = I_M(\mathbf{M}(+30^\circ)\mathbf{x}_F)$. A feature originally at $\mathbf{x}_M = \mathbf{M}(+30^\circ)\mathbf{x}_F$ moves to $\mathbf{x}_F = \mathbf{M}(-30^\circ)\mathbf{x}_M$, i.e., **clockwise** by $30^\circ$. For binary/integer segmentation masks, always use **nearest-neighbor** (`method='nearest'`) so discrete class IDs are never averaged into invalid fractional labels.

**`Q4` (Cubic B-spline partition of unity).** Evaluate $\beta^3(0.3 - k)$ for $k \in \{-1, 0, 1, 2\}$ and verify that the four weights sum to $1$.

**Answer `Q4`:** Distances $|t|$ are $1.3, 0.3, 0.7, 1.7$:
- $\beta^3(1.3) = \frac{(2-1.3)^3}{6} = \frac{0.343}{6} = 0.057167$,
- $\beta^3(0.3) = \frac{2}{3} - 0.09 + 0.5(0.027) = 0.590167$,
- $\beta^3(-0.7) = \frac{2}{3} - 0.49 + 0.5(0.343) = 0.348167$,
- $\beta^3(-1.7) = \frac{(2-1.7)^3}{6} = \frac{0.027}{6} = 0.004500$.
Sum $= 0.057167 + 0.590167 + 0.348167 + 0.004500 = \mathbf{1.000000}$.

**`Q5` (Demons peak step condition).** For $\mathbf{g} = (3, 4)^\top$ and $\alpha = 1$, at what intensity difference $|d|$ does Thirion's Demons step reach its global maximum magnitude? Prove it.

**Answer `Q5`:** By AM–GM, $\|\delta\mathbf{u}\|_2 = \frac{|d|\|\mathbf{g}\|_2}{\|\mathbf{g}\|_2^2 + \alpha^2 d^2} \le \frac{1}{2\alpha}$, with equality iff $\alpha |d| = \|\mathbf{g}\|_2$. For $\|\mathbf{g}\|_2 = 5$ and $\alpha = 1$, the maximum occurs at $|d| = \mathbf{5}$, giving $\|\delta\mathbf{u}\|_2 = \frac{25}{25 + 25} = \mathbf{0.5000\text{ pixels}}$.

**`Q6` (Buggy `calcNCC` divisor isolation).** Suppose $A$ and $B = 8A + 100$ are both $4\times 4$ with `NaN` in the **exact same 4 pixels** (so unmasked means/stds match masked ones), yet the code divides by `A.size = 16` instead of $N_{\mathrm{ov}} - 1 = 11$. What NCC value does it erroneously return?

**Answer `Q6`:** The true numerator equals $(N_{\mathrm{ov}} - 1)\sigma_A\sigma_B = 11\sigma_A\sigma_B$. Dividing by `A.size = 16` returns $\frac{11}{16} = \mathbf{0.6875}$ instead of $+1.0000$.

**`Q7` (Scaling-and-squaring step budget).** A stationary velocity field has $\max_{\mathbf{x}}\|\mathbf{v}(\mathbf{x})\|_2 = 4.0\text{ px}$. What is the smallest integer $S$ so the initial scaled displacement satisfies $\max_{\mathbf{x}} \|\mathbf{v}(\mathbf{x})\|_2 / 2^S < 0.5\text{ px}$?

**Answer `Q7`:** Testing $S = 1, 2, 3, 4$: $4/2 = 2.0$, $4/4 = 1.0$, $4/8 = 0.5$ (not strictly $< 0.5$), $4/16 = \mathbf{0.25 < 0.5}$. Thus **$S = 4$** (1 initial map + 4 compositions).

**`Q8` (Jacobian folding detection).** A pixel has deformation Jacobian $\mathbf{J}_{\mathcal{T}} = \begin{bmatrix}0.8 & 0.5 \\ 0.7 & 0.3\end{bmatrix}$. Does folding occur? What if $\mathbf{J}_{\mathcal{T}} = \begin{bmatrix}0.8 & -0.5 \\ 0.7 & 0.3\end{bmatrix}$?

**Answer `Q8`:** First matrix: $\det(\mathbf{J}_{\mathcal{T}}) = (0.8)(0.3) - (0.5)(0.7) = 0.24 - 0.35 = \mathbf{-0.11 < 0} \implies$ **yes, folding occurs** (orientation reversed). Second matrix: $\det = 0.24 + 0.35 = +0.59 > 0$ (valid local expansion, no folding).

**`Q9` (`F.grid_sample` `align_corners` coordinates).** For $H = 128$, compute the normalized coordinate of pixel indices $i = 0, 31, 63, 127$ under `align_corners=False` and `align_corners=True`.

**Answer `Q9`:**
- `align_corners=False` ($x = 2(i+0.5)/128 - 1$): $i=0 \mapsto \mathbf{-0.992188}$, $i=31 \mapsto \mathbf{-0.507812}$, $i=63 \mapsto \mathbf{-0.007812}$, $i=127 \mapsto \mathbf{+0.992188}$.
- `align_corners=True` ($x = 2i/127 - 1$): $i=0 \mapsto \mathbf{-1.000000}$, $i=31 \mapsto \mathbf{-0.511811}$, $i=63 \mapsto \mathbf{-0.007874}$, $i=127 \mapsto \mathbf{+1.000000}$.

**`Q10` (`L1Loss` vs. `MSE` on `GlobalNet`).** Compare the per-pixel loss and gradient magnitude $|{\partial \ell}/{\partial e}|$ for `L1Loss` vs. `MSELoss` at a typical intensity residual $e = 0.05$ and an outlier border residual $e = 0.50$.

**Answer `Q10`:**
- At $e = 0.05$: $L_1 = 0.0500$ ($|\partial L_1/\partial e| = 1.0$) vs. $L_2 = 0.0025$ ($|\partial L_2/\partial e| = 2e = 0.10$).
- At $e = 0.50$: $L_1 = 0.5000$ ($|\partial L_1/\partial e| = 1.0$) vs. $L_2 = 0.2500$ ($|\partial L_2/\partial e| = 1.0$).
$L_1$ maintains constant gradient influence rather than scaling $10\times$ with error magnitude, explaining its robustness to misaligned background borders and X-ray exposure shifts in MedNIST (`MPHY0043`).

---

## Companion Lab `L33` — Classical Registration Workshops 1–3 (Python 3 Modernized)

> **Source repos:** `ipmi-registration/workshop_{1,2,3}/` (`utils.py`, `demons.py`, `demonsV2.py`, 4 `.ipynb`).
> **Modernized stack:** Python 3.12, `numpy>=2.0`, `scipy>=1.10`, `scikit-image>=0.20`, `matplotlib`.
> **Errata fixed here:** `E-P0-43` (live `NameError: muA`, `calcNCC` overlap mask & divisor, `calcEntropies` NaN mask, multi-res coarse-warp discard, W3 C13 Step 2 `IndexError`, `if`/`if`/`else` bug, `check_MSD` rollback sync, zero-grad guard), `E-P1-03` (Python 2 kernelspec/`xrange`), `E-P1-04` (`np.NAN` $\to$ `np.nan`, `np.matrix` $\to$ `ndarray` `@`), `E-P1-05` (`multichannel=False` $\to$ `channel_axis=None`, `scipy.ndimage.filters` $\to$ `scipy.ndimage`), `E-P1-07` (self-contained W2/W3 verification suite).
> **Verification status:** Syntax verified via `ast.parse`/`py_compile`. Third-party runtime execution: **`[RUNTIME UNVERIFIED — offline VM]`**.

### Guided Milestones (Attempt Before Reading Solutions!)

1. **Milestone 1 — Workshop 1 Affine & Pull/Push Resampling:**
   - Load `lung_MRI_slice.png`, cast to `np.float64`, and orient via `np.flipud(img).T` (`shape (256, 256)` `(x, y)`).
   - Implement `affine_rotation_about_point(theta_deg, p_coords)` using plain `float64` `ndarray` and `@` (no `np.matrix`).
   - Implement `def_field_from_affine(aff_mat, nx, ny)` with **`indexing='ij'`** (test on a non-square `(64, 48)` array!). Output shape: `(nx, ny, 2)`.
   - Run 72 frames of $+5^\circ$ rotation about `(127.5, 127.5)` (all frames `0..71`, not stopping at frame 60): compare repeated resampling (`NaN` vs. `0` pad) against algebraic composition $\mathbf{M}^n$ using `'nearest'`, `'linear'`, and `'splinef2d'`.
   - **Hint:** Verify `np.max(np.abs(M_comp_72 - np.eye(3))) < 1e-12` and push vs. pull agreement with `M_inv = np.linalg.inv(M)`.

2. **Milestone 2 — Workshop 2 Overlap-Masked Similarity & Multi-Res Additive Demons:**
   - Implement `calc_msd`, overlap-masked `calc_ncc` (compute `mu_a, mu_b, sig_a, sig_b` and divisor `n_valid - 1` strictly on `mask = np.isfinite(a) & np.isfinite(b)`), and NaN-safe `calc_entropies` (mask before `np.histogram2d`, guard `p > 0` before `np.log`, return **nats**). Compute `mi = h_a + h_b - h_ab` and `nmi = (h_a + h_b) / h_ab`.
   - Sweep $\theta \in [-90^\circ, 90^\circ]$ about `(10, 10)` across all 4 CT/MR cases (`ct16` vs `ct16`, `ct16` vs `ct8`, `ct16` vs `mr16`, `ct8` vs `ct8`). Confirm `ncc == 1.0` at $\theta = 0^\circ$ for Case 2 (`ct16` vs `ct8`) and `nmi` peaks cleanly for Case 3 (`ct16` vs `mr16`).
   - Modernize `DemonsAlgorithm` to Python 3 (`range`, `channel_axis=None`, `scipy.ndimage.gaussian_filter`), add zero-denominator guard, **fix the multi-resolution bug** (`def_field[..., 0] = X + disp_x`), and restore `disp_x`/`disp_y` on `check_MSD` rollback.

3. **Milestone 3 — Workshop 3 Vectorized Jacobian Diagnostics & Diffeomorphic Demons:**
   - Implement vectorized `calc_jacobian(def_field)` returning `(det_J, J_mat)` with shapes `(H, W)` and `(H, W, 2, 2)`. Fix `disp_def_field` `if`/`elif`/`else`.
   - Add `mode='compositive'` (allocating `up_def_field = np.zeros_like(def_field)` — fixing the W3 C13 Step 2 `IndexError`!) and `mode='exp'` (scaling-and-squaring SVF exponential map).
   - Compare Additive vs. Compositive vs. Exponential-Map Demons on `cine_MR_1` $\to$ `cine_MR_2` and `cine_MR_1` $\to$ `cine_MR_3` (`sigma_elastic=0.5, sigma_fluid=1.0, num_lev=3`). Log `MSD`, `min(det_J)`, `max(det_J)`, and `fold_count = int(np.sum(det_J <= 0))`.
   - **Hint:** For smooth diffeomorphic maps, verify `fold_count == 0` and strict coarse-to-fine MSD decrease.

---

### `L33` Reference Solutions & Verification Suite (`L33_solutions.py`)

> **Runtime tag:** `[RUNTIME UNVERIFIED — offline VM]` (syntax-checked via `ast.parse` and `py_compile`; pure-Python math verified in `/tmp/m26_verify/verify_m26.py`).

```python
"""L33_solutions.py — Modernized Classical Registration (Python 3, NumPy >= 2, skimage >= 0.20)."""
from __future__ import annotations

import math
import numpy as np
from scipy.interpolate import griddata, interpn
from scipy.ndimage import gaussian_filter
from skimage.transform import resize


def load_standard_orientation(img_raw: np.ndarray) -> np.ndarray:
    """Convert 'ij' image (row=top->bottom, col) to standard (x=axis0, y=axis1, origin=bottom-left)."""
    return np.flipud(np.asarray(img_raw, dtype=np.float64)).T


def affine_rotation_about_point(theta_deg: float, p_coords: tuple[float, float]) -> np.ndarray:
    """Return 3x3 float64 homogeneous matrix for anticlockwise rotation about (px, py)."""
    px, py = float(p_coords[0]), float(p_coords[1])
    th = math.radians(float(theta_deg))
    c, s = math.cos(th), math.sin(th)
    t1 = np.array([[1.0, 0.0, -px], [0.0, 1.0, -py], [0.0, 0.0, 1.0]], dtype=np.float64)
    t2 = np.array([[1.0, 0.0, px], [0.0, 1.0, py], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return t2 @ rot @ t1


def def_field_from_affine(aff_mat: np.ndarray, num_pix_x: int, num_pix_y: int) -> np.ndarray:
    """Build (num_pix_x, num_pix_y, 2) pull/push grid with indexing='ij' (safe for non-square images)."""
    gx, gy = np.meshgrid(
        np.arange(num_pix_x, dtype=np.float64),
        np.arange(num_pix_y, dtype=np.float64),
        indexing="ij",
    )
    coords = np.vstack([gx.ravel(), gy.ravel(), np.ones(num_pix_x * num_pix_y, dtype=np.float64)])
    transformed = np.asarray(aff_mat, dtype=np.float64) @ coords
    def_field = np.empty((num_pix_x, num_pix_y, 2), dtype=np.float64)
    def_field[:, :, 0] = transformed[0].reshape(num_pix_x, num_pix_y)
    def_field[:, :, 1] = transformed[1].reshape(num_pix_x, num_pix_y)
    return def_field


def resample_pull(source_img: np.ndarray, def_field: np.ndarray, method: str = "linear") -> np.ndarray:
    """Pull-back 2D resampling using interpn ('nearest', 'linear', or 'splinef2d')."""
    nx, ny = source_img.shape
    axes = (np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    return interpn(
        axes,
        np.asarray(source_img, dtype=np.float64),
        np.asarray(def_field, dtype=np.float64),
        method=method,
        bounds_error=False,
        fill_value=np.nan,
    )


def resample_push(source_img: np.ndarray, def_field: np.ndarray, method: str = "linear") -> np.ndarray:
    """Push-forward 2D resampling using Delaunay griddata (indexing='ij')."""
    nx, ny = source_img.shape
    gx, gy = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        indexing="ij",
    )
    dst_pts = np.column_stack([def_field[:, :, 0].ravel(), def_field[:, :, 1].ravel()])
    query_pts = np.column_stack([gx.ravel(), gy.ravel()])
    warped = griddata(dst_pts, source_img.ravel(), query_pts, method=method)
    return warped.reshape(nx, ny)


def calc_ssd(img_f: np.ndarray, img_m: np.ndarray) -> float:
    mask = np.isfinite(img_f) & np.isfinite(img_m)
    if not np.any(mask):
        return float("nan")
    diff = img_f[mask] - img_m[mask]
    return float(np.sum(diff * diff))


def calc_msd(img_f: np.ndarray, img_m: np.ndarray) -> float:
    mask = np.isfinite(img_f) & np.isfinite(img_m)
    if not np.any(mask):
        return float("nan")
    diff = img_f[mask] - img_m[mask]
    return float(np.mean(diff * diff))


def calc_ncc(img_f: np.ndarray, img_m: np.ndarray) -> float:
    """Overlap-masked NCC fixing E-P0-43 (NameError muA, unmasked stats, A.size divisor)."""
    mask = np.isfinite(img_f) & np.isfinite(img_m)
    n_valid = int(np.sum(mask))
    if n_valid < 2:
        return float("nan")
    a = img_f[mask].astype(np.float64, copy=False)
    b = img_m[mask].astype(np.float64, copy=False)
    mu_a, mu_b = float(np.mean(a)), float(np.mean(b))
    sig_a, sig_b = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    if sig_a == 0.0 or sig_b == 0.0:
        return 0.0
    return float(np.sum((a - mu_a) * (b - mu_b)) / ((n_valid - 1) * sig_a * sig_b))


def calc_entropies(
    img_f: np.ndarray, img_m: np.ndarray, num_bins: tuple[int, int] = (32, 32)
) -> tuple[float, float, float, float, float]:
    """NaN-safe joint/marginal entropies (nats), MI (nats), and unit-invariant NMI (fixes E-P0-43)."""
    mask = np.isfinite(img_f) & np.isfinite(img_m)
    if not np.any(mask):
        return (float("nan"),) * 5
    joint_hist, _, _ = np.histogram2d(img_f[mask], img_m[mask], bins=list(num_bins))
    total = float(np.sum(joint_hist))
    if total == 0.0:
        return (float("nan"),) * 5
    p_ab = joint_hist / total
    p_a = np.sum(p_ab, axis=1)
    p_b = np.sum(p_ab, axis=0)

    def _entropy_nats(p: np.ndarray) -> float:
        pos = p[p > 0.0]
        return float(-np.sum(pos * np.log(pos)))

    h_ab = _entropy_nats(p_ab)
    h_a = _entropy_nats(p_a)
    h_b = _entropy_nats(p_b)
    mi = h_a + h_b - h_ab
    nmi = (h_a + h_b) / h_ab if h_ab > 0.0 else float("nan")
    return h_ab, h_a, h_b, mi, nmi


def calc_jacobian(def_field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2x2 deformation Jacobian matrix (H, W, 2, 2) and determinant (H, W)."""
    grad_tx_x, grad_tx_y = np.gradient(def_field[:, :, 0])
    grad_ty_x, grad_ty_y = np.gradient(def_field[:, :, 1])
    det_j = grad_tx_x * grad_ty_y - grad_tx_y * grad_ty_x
    j_mat = np.empty((def_field.shape[0], def_field.shape[1], 2, 2), dtype=np.float64)
    j_mat[:, :, 0, 0] = grad_tx_x
    j_mat[:, :, 0, 1] = grad_tx_y
    j_mat[:, :, 1, 0] = grad_ty_x
    j_mat[:, :, 1, 1] = grad_ty_y
    return det_j, j_mat


def _compose_fields(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Compute outer(inner(x)) via separate pull-back resampling with zero-displacement OOB."""
    gx, gy = np.mgrid[0 : outer.shape[0], 0 : outer.shape[1]].astype(np.float64)
    out = np.empty_like(outer)
    out[:, :, 0] = resample_pull(outer[:, :, 0], inner, method="linear")
    out[:, :, 1] = resample_pull(outer[:, :, 1], inner, method="linear")
    oob_x = np.isnan(out[:, :, 0])
    oob_y = np.isnan(out[:, :, 1])
    out[:, :, 0][oob_x] = gx[oob_x]
    out[:, :, 1][oob_y] = gy[oob_y]
    return out


def exp_svf_scaling_squaring(vel_x: np.ndarray, vel_y: np.ndarray) -> np.ndarray:
    """Compute exp(v) for a 2D stationary velocity field via scaling and squaring."""
    gx, gy = np.mgrid[0 : vel_x.shape[0], 0 : vel_x.shape[1]].astype(np.float64)
    max_norm = float(np.max(np.hypot(vel_x, vel_y)))
    n_squarings = max(0, int(math.ceil(math.log2(max_norm / 0.25)))) if max_norm >= 0.5 else 0
    scale = float(2**n_squarings)
    phi = np.empty((vel_x.shape[0], vel_x.shape[1], 2), dtype=np.float64)
    phi[:, :, 0] = gx + vel_x / scale
    phi[:, :, 1] = gy + vel_y / scale
    for _ in range(n_squarings):
        phi = _compose_fields(phi, phi)
    return phi


class DemonsAlgorithmModern:
    """Modernized Additive / Compositive / Exponential-Map Multi-Resolution Demons (fixes E-P0-43)."""

    def __init__(self, target: np.ndarray, source: np.ndarray, **opts) -> None:
        self.target_full = np.asarray(target, dtype=np.float64)
        self.source_full = np.asarray(source, dtype=np.float64)
        self.sigma_elastic = float(opts.get("sigma_elastic", 0.5))
        self.sigma_fluid = float(opts.get("sigma_fluid", 1.0))
        self.alpha = float(opts.get("alpha", 1.0))
        self.use_target_grad = bool(opts.get("use_target_grad", False))
        self.num_lev = int(opts.get("num_lev", 3))
        self.max_it = int(opts.get("max_it", 200))
        self.df_thresh = float(opts.get("df_thresh", 1e-3))
        self.check_msd = bool(opts.get("check_msd", True))
        self.mode = str(opts.get("mode", "compositive"))  # 'additive' | 'compositive' | 'exp'
        if self.mode not in {"additive", "compositive", "exp"}:
            raise ValueError(f"Unknown mode: {self.mode}")
        self.def_field: np.ndarray | None = None
        self.trans_image: np.ndarray | None = None
        self.history: list[dict[str, float]] = []

    def run(self) -> tuple[np.ndarray, np.ndarray]:
        disp_x = disp_y = None
        for lev in range(1, self.num_lev + 1):
            if lev == self.num_lev:
                target, source = self.target_full, self.source_full
            else:
                factor = 2 ** (self.num_lev - lev)
                out_shape = (
                    max(8, int(round(self.target_full.shape[0] / factor))),
                    max(8, int(round(self.target_full.shape[1] / factor))),
                )
                target = resize(
                    self.target_full, out_shape, order=3, mode="reflect",
                    anti_aliasing=True, preserve_range=True,
                )
                source = resize(
                    self.source_full, out_shape, order=3, mode="reflect",
                    anti_aliasing=True, preserve_range=True,
                )

            gx, gy = np.mgrid[0 : target.shape[0], 0 : target.shape[1]].astype(np.float64)
            if lev == 1:
                disp_x = np.zeros_like(target)
                disp_y = np.zeros_like(target)
            else:
                sx = target.shape[0] / disp_x.shape[0]
                sy = target.shape[1] / disp_y.shape[1]
                disp_x = sx * resize(
                    disp_x, target.shape, order=3, mode="reflect",
                    anti_aliasing=False, preserve_range=True,
                )
                disp_y = sy * resize(
                    disp_y, target.shape, order=3, mode="reflect",
                    anti_aliasing=False, preserve_range=True,
                )

            # FIX (E-P0-43): keep upsampled coarse displacement instead of resetting to identity!
            def_field = np.empty((target.shape[0], target.shape[1], 2), dtype=np.float64)
            def_field[:, :, 0] = gx + disp_x
            def_field[:, :, 1] = gy + disp_y

            trans_img = resample_pull(source, def_field, method="linear")
            prev_msd = calc_msd(target, trans_img)
            def_field_prev = def_field.copy()
            disp_x_prev, disp_y_prev = disp_x.copy(), disp_y.copy()

            if self.use_target_grad:
                grad_fx, grad_fy = np.gradient(target)
            else:
                grad_mx, grad_my = np.gradient(source)

            for it in range(self.max_it):
                if self.use_target_grad:
                    igx, igy = grad_fx, grad_fy
                else:
                    igx = resample_pull(grad_mx, def_field, method="linear")
                    igy = resample_pull(grad_my, def_field, method="linear")

                diff = target - trans_img
                denom = igx * igx + igy * igy + (self.alpha * diff) ** 2
                valid = np.isfinite(denom) & np.isfinite(diff) & (denom > 1e-12)
                upd_x = np.zeros_like(target)
                upd_y = np.zeros_like(target)
                upd_x[valid] = (diff[valid] * igx[valid]) / denom[valid]
                upd_y[valid] = (diff[valid] * igy[valid]) / denom[valid]

                if self.sigma_fluid > 0.0:
                    upd_x = gaussian_filter(upd_x, sigma=self.sigma_fluid, mode="nearest")
                    upd_y = gaussian_filter(upd_y, sigma=self.sigma_fluid, mode="nearest")

                if self.mode == "additive":
                    disp_x = disp_x + upd_x
                    disp_y = disp_y + upd_y
                elif self.mode == "compositive":
                    up_def = np.zeros_like(def_field)  # FIX (E-P0-43): 3D (H,W,2), NOT 2D disp_x!
                    up_def[:, :, 0] = gx + upd_x
                    up_def[:, :, 1] = gy + upd_y
                    def_field = _compose_fields(def_field, up_def)
                    disp_x = def_field[:, :, 0] - gx
                    disp_y = def_field[:, :, 1] - gy
                else:  # 'exp'
                    up_def = exp_svf_scaling_squaring(upd_x, upd_y)
                    def_field = _compose_fields(def_field, up_def)
                    disp_x = def_field[:, :, 0] - gx
                    disp_y = def_field[:, :, 1] - gy

                if self.sigma_elastic > 0.0:
                    disp_x = gaussian_filter(disp_x, sigma=self.sigma_elastic, mode="nearest")
                    disp_y = gaussian_filter(disp_y, sigma=self.sigma_elastic, mode="nearest")

                def_field[:, :, 0] = gx + disp_x
                def_field[:, :, 1] = gy + disp_y
                trans_img = resample_pull(source, def_field, method="linear")
                msd = calc_msd(target, trans_img)
                max_df = float(np.max(np.abs(def_field - def_field_prev)))

                if self.check_msd and msd > prev_msd:
                    # FIX (E-P0-43): revert BOTH def_field and disp_x/disp_y
                    def_field = def_field_prev
                    disp_x, disp_y = disp_x_prev, disp_y_prev
                    trans_img = resample_pull(source, def_field, method="linear")
                    break

                def_field_prev = def_field.copy()
                disp_x_prev, disp_y_prev = disp_x.copy(), disp_y.copy()
                prev_msd = msd
                self.history.append({"lev": float(lev), "it": float(it), "msd": msd, "max_df": max_df})
                if max_df < self.df_thresh:
                    break

        self.def_field = def_field
        self.trans_image = trans_img
        return def_field, trans_img


def run_l33_checks() -> None:
    """Self-contained W1/W2/W3 verification suite (resolves E-P1-07)."""
    # Check 1: Non-square affine field shape & M^72 == I
    m5 = affine_rotation_about_point(5.0, (127.5, 127.5))
    m_pow = np.linalg.matrix_power(m5, 72)
    assert np.max(np.abs(m_pow - np.eye(3))) < 1e-12
    df_rect = def_field_from_affine(np.eye(3), 40, 24)
    assert df_rect.shape == (40, 24, 2)

    # Check 2: Overlap-masked NCC == +1 on exact affine map with NaNs
    a = np.arange(16, dtype=np.float64).reshape(4, 4)
    b = 8.0 * a + 100.0
    a[3, :] = 999.0
    b[3, :] = np.nan
    assert abs(calc_ncc(a, b) - 1.0) < 1e-12

    # Check 3: NaN-safe MI/NMI bijection == 2.0
    x = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, np.nan]], dtype=np.float64)
    y = np.array([[3, 0, 2, 1], [3, 0, 2, 1], [3, 0, 2, 1]], dtype=np.float64)
    _, _, _, mi, nmi = calc_entropies(x, y, num_bins=(4, 4))
    assert abs(nmi - 2.0) < 1e-9 and mi > 0.0

    # Check 4: Diffeomorphic Demons recovers smooth Gaussian shift with zero folding
    gx, gy = np.mgrid[0:48, 0:48].astype(np.float64)
    target = np.exp(-((gx - 24.0) ** 2 + (gy - 24.0) ** 2) / 50.0)
    source = np.exp(-((gx - 22.0) ** 2 + (gy - 25.0) ** 2) / 50.0)
    init_msd = calc_msd(target, source)
    algo = DemonsAlgorithmModern(target, source, num_lev=2, max_it=80, mode="exp", sigma_elastic=1.0, sigma_fluid=1.0)
    df, warped = algo.run()
    det_j, _ = calc_jacobian(df)
    assert calc_msd(target, warped) < init_msd
    assert int(np.sum(det_j <= 0.0)) == 0, f"Unexpected folding: min det_J={det_j.min()}"
    print("L33 verification checks passed.")
```

---

## Companion Lab `L34` — Deep Deformable (PT + TF 2.x) & MONAI Affine Registration

> **Source repos:** `MPHY0041/tutorials/registration/*` (8 files) & `MPHY0043/tutorials/registration/registration_mednist.ipynb`.
> **Modernized stack:** Python 3.12, `torch>=2.2`, `tensorflow==2.16` (Keras 3), `monai`, `numpy>=2.0`, `matplotlib`.
> **Errata fixed here:** `E-P0-41` (TF dead `up_stack[2]`, commented `ncc2` $\sqrt{-\mathrm{Var}}$ `NaN`, `ncc` missing `keepdims=True`, PT/TF `[-1,1]` vs. pixel regularizer scale mismatch, hub UNet sigmoid squash, CPU `ref_grids`, `squeeze` dropping `B=1`, missing `eval()`/`no_grad()`), `E-P1-06` (Keras 3 `.keras` save), `E-P2-14` (`readme.md` MSE vs. notebook `L1Loss`).
> **Verification status:** Syntax verified via `ast.parse`/`py_compile`. Third-party runtime execution: **`[RUNTIME UNVERIFIED — offline VM]`**.

### Guided Milestones (Attempt Before Reading Solutions!)

1. **Milestone 1 — Head-and-Neck CT 2D Unsupervised Deformable U-Net (PyTorch & TF 2.x):**
   - Load normalized 2D slices `(N, H, W)` in `[0, 1]`. (If `hn2dct.zip` is unavailable offline, generate synthetic warped Gaussian-ellipse pairs.)
   - **PyTorch (`pt`):** Build a clean 2D U-Net outputting **unbounded linear** DDF `(B, 2, H, W)` in normalized `[-1, 1]` coordinates (do *not* wrap an external hub UNet whose final `sigmoid` squashes features into `(0, 1)`!). Create `ref_grids` on `ddfs.device`/`ddfs.dtype`, swap axes `[1, 0]` for `F.grid_sample(..., align_corners=False)`, and use `.squeeze(1)` (never bare `.squeeze()`).
   - **TensorFlow 2.x (`tf`):** Fix `UNet` so `len(up_stack) == len(skips)` (remove the dead 3rd upsample block!) and save checkpoints with **`.keras`** extension.
   - **Unified Regularization & NCC Check:** Scale TF pixel-coordinate DDFs by `2.0 / H` (or scale PT DDFs by `H / 2.0`) before computing `bending_energy` and `gradient_norm`. Verify that identical physical warps produce matching `bending_energy` values and gradient norms across PyTorch and TensorFlow! Add batch-safe `ncc_loss_tf` / `ncc_loss_pt` (`1 - NCC`).

2. **Milestone 2 — MedNIST 2D Affine Registration (`MONAI GlobalNet + Warp`):**
   - Build `Compose` transforms scaling `[0, 255] -> [0, 1]` and synthesizing pairs with `RandRotateD(±π/4)` + `RandZoomD(0.9, 1.1)`.
   - Instantiate `GlobalNet(image_size=(64, 64), spatial_dims=2, in_channels=2, num_channel_initial=16, depth=3)` and `Warp()` on auto-detected `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
   - Train with explicit `torch.nn.L1Loss()` (documenting why it differs from `readme.md`'s `"mean square errors"` note, `E-P2-14`) and evaluate on a **strictly held-out validation slice** inside `model.eval()` + `torch.no_grad()`, reporting **before vs. after** `L1Loss`, `MSE`, and `NCC`.

---

### `L34` Reference Solutions & Verification Suite (`L34_solutions.py`)

> **Runtime tag:** `[RUNTIME UNVERIFIED — offline VM]` (syntax-checked via `ast.parse` and `py_compile`).

```python
"""L34_solutions.py — Modernized Deep Deformable (PT + TF 2.x) & MONAI Affine Registration."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# PyTorch 2D Unsupervised Deformable Registration (fixes E-P0-41)
# ---------------------------------------------------------------------------
def build_pt_registration_components():
    """Return PyTorch U-Net, warper, coordinate-normalized bending energy, and NCC loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBlock2d(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.InstanceNorm2d(c_out),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.InstanceNorm2d(c_out),
                nn.LeakyReLU(0.2, inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class RegUNet2d(nn.Module):
        """Clean 2D U-Net with unbounded linear DDF head (no external sigmoid squash)."""

        def __init__(self, in_ch: int = 2, base: int = 32) -> None:
            super().__init__()
            self.enc1 = ConvBlock2d(in_ch, base)
            self.enc2 = ConvBlock2d(base, base * 2)
            self.bot = ConvBlock2d(base * 2, base * 4)
            self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.dec2 = ConvBlock2d(base * 4, base * 2)
            self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.dec1 = ConvBlock2d(base * 2, base)
            self.ddf_head = nn.Conv2d(base, 2, kernel_size=1)
            nn.init.zeros_(self.ddf_head.weight)
            nn.init.zeros_(self.ddf_head.bias)

        def forward(self, moving: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
            # moving, fixed: (B, 1, H, W) -> ddf: (B, 2, H, W) in normalized [-1, 1] units
            e1 = self.enc1(torch.cat([moving, fixed], dim=1))
            e2 = self.enc2(F.max_pool2d(e1, 2))
            b = self.bot(F.max_pool2d(e2, 2))
            d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.ddf_head(d1)

    def get_ref_grid(height: int, width: int, device, dtype) -> torch.Tensor:
        # align_corners=False pixel-center normalized coordinates in (-1, 1)
        ys = (2.0 * (torch.arange(height, device=device, dtype=dtype) + 0.5) / height) - 1.0
        xs = (2.0 * (torch.arange(width, device=device, dtype=dtype) + 0.5) / width) - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([gy, gx], dim=0).unsqueeze(0)  # (1, 2, H, W) in (row, col)

    def warp_images_pt(images: torch.Tensor, ddfs: torch.Tensor) -> torch.Tensor:
        """Warp (B, 1, H, W) with (B, 2, H, W) ddfs in [-1, 1] (device-safe, keeps B=1!)."""
        _, _, h, w = images.shape
        ref = get_ref_grid(h, w, images.device, images.dtype)
        # Swap (row, col) -> (x=col, y=row) for F.grid_sample
        grid = (ref + ddfs).permute(0, 2, 3, 1)[..., [1, 0]]
        return F.grid_sample(
            images, grid, mode="bilinear", padding_mode="border", align_corners=False
        )  # (B, 1, H, W)

    def _cdiff_x(t: torch.Tensor) -> torch.Tensor:
        return 0.5 * (t[:, :, 2:, 1:-1] - t[:, :, :-2, 1:-1])

    def _cdiff_y(t: torch.Tensor) -> torch.Tensor:
        return 0.5 * (t[:, :, 1:-1, 2:] - t[:, :, 1:-1, :-2])

    def bending_energy_px_pt(ddfs_norm: torch.Tensor) -> torch.Tensor:
        """Convert [-1,1] DDF to pixel units before bending energy (matches TF scale, E-P0-41)."""
        _, _, h, w = ddfs_norm.shape
        scale = torch.tensor([h / 2.0, w / 2.0], device=ddfs_norm.device, dtype=ddfs_norm.dtype)
        u_px = ddfs_norm * scale.view(1, 2, 1, 1)
        dx = _cdiff_x(u_px)
        dy = _cdiff_y(u_px)
        dxx = _cdiff_x(dx)
        dyy = _cdiff_y(dy)
        dxy = _cdiff_y(dx)
        return torch.mean(dxx**2 + dyy**2 + 2.0 * dxy**2)

    def ncc_loss_pt(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        dt = y_true - y_true.mean(dim=(1, 2, 3), keepdim=True)
        dp = y_pred - y_pred.mean(dim=(1, 2, 3), keepdim=True)
        num = (dt * dp).sum(dim=(1, 2, 3))
        den = torch.sqrt((dt**2).sum(dim=(1, 2, 3)) * (dp**2).sum(dim=(1, 2, 3)) + eps)
        return (1.0 - num / den).mean()

    return RegUNet2d, warp_images_pt, bending_energy_px_pt, ncc_loss_pt


# ---------------------------------------------------------------------------
# TensorFlow 2.16+ / Keras 3 Deformable Registration (fixes E-P0-41, E-P1-06)
# ---------------------------------------------------------------------------
def build_tf_registration_components():
    """Return fixed TF 2.x UNet (no dead up_stack[2]), bending energy, and fixed NCC loss."""
    import tensorflow as tf

    class FixedRegUNetTF(tf.keras.Model):
        """Balanced 2D U-Net: 2 down+skip + bottleneck + 2 up+concat -> linear DDF (B,H,W,2)."""

        def __init__(self, base: int = 32, out_channels: int = 2) -> None:
            super().__init__()
            def _block(ch: int):
                return tf.keras.Sequential([
                    tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
                    tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
                ])
            self.enc1, self.enc2 = _block(base), _block(base * 2)
            self.bot = _block(base * 4)
            self.pool = tf.keras.layers.MaxPool2D(2)
            self.up2 = tf.keras.layers.UpSampling2D(2)
            self.up1 = tf.keras.layers.UpSampling2D(2)
            self.dec2, self.dec1 = _block(base * 2), _block(base)
            self.out_ddf = tf.keras.layers.Conv2D(
                out_channels, 1, activation=None, kernel_initializer="zeros", bias_initializer="zeros"
            )

        def call(self, inputs, training=False):
            e1 = self.enc1(inputs, training=training)
            e2 = self.enc2(self.pool(e1), training=training)
            b = self.bot(self.pool(e2), training=training)
            d2 = self.dec2(tf.concat([self.up2(b), e2], axis=-1), training=training)
            d1 = self.dec1(tf.concat([self.up1(d2), e1], axis=-1), training=training)
            return self.out_ddf(d1)  # pixel-unit DDF: (B, H, W, 2)

    def _cdiff_x_tf(t):
        return 0.5 * (t[:, 2:, 1:-1, :] - t[:, :-2, 1:-1, :])

    def _cdiff_y_tf(t):
        return 0.5 * (t[:, 1:-1, 2:, :] - t[:, 1:-1, :-2, :])

    def bending_energy_px_tf(u_px):
        dx = _cdiff_x_tf(u_px)
        dy = _cdiff_y_tf(u_px)
        dxx = _cdiff_x_tf(dx)
        dyy = _cdiff_y_tf(dy)
        dxy = _cdiff_y_tf(dx)
        return tf.reduce_mean(dxx**2 + dyy**2 + 2.0 * dxy**2)

    def ncc_loss_tf(y_true, y_pred, eps: float = 1e-6):
        """Batch-safe 1 - NCC fixing keepdims=True & reversed variance sign (E-P0-41)."""
        dt = y_true - tf.reduce_mean(y_true, axis=[1, 2, 3], keepdims=True)
        dp = y_pred - tf.reduce_mean(y_pred, axis=[1, 2, 3], keepdims=True)
        num = tf.reduce_sum(dt * dp, axis=[1, 2, 3])
        den = tf.sqrt(
            tf.reduce_sum(tf.square(dt), axis=[1, 2, 3])
            * tf.reduce_sum(tf.square(dp), axis=[1, 2, 3])
            + eps
        )
        return tf.reduce_mean(1.0 - num / den)

    return FixedRegUNetTF, bending_energy_px_tf, ncc_loss_tf


# ---------------------------------------------------------------------------
# MONAI GlobalNet + Warp Affine Registration Eval Helper (fixes E-P1-06, E-P2-14)
# ---------------------------------------------------------------------------
def evaluate_monai_globalnet(model, warp_layer, val_loader, device) -> dict[str, float]:
    """Held-out evaluation inside model.eval() + torch.no_grad() reporting L1, MSE, and NCC."""
    import torch
    import torch.nn.functional as F

    model.eval()
    l1_before = l1_after = mse_after = ncc_after = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            moving = batch["moving_hand"].to(device)
            fixed = batch["fixed_hand"].to(device)
            ddf = model(torch.cat([moving, fixed], dim=1))
            warped = warp_layer(moving, ddf)

            l1_before += float(F.l1_loss(moving, fixed).item())
            l1_after += float(F.l1_loss(warped, fixed).item())
            mse_after += float(F.mse_loss(warped, fixed).item())

            dt = fixed - fixed.mean(dim=(1, 2, 3), keepdim=True)
            dp = warped - warped.mean(dim=(1, 2, 3), keepdim=True)
            ncc = (dt * dp).sum(dim=(1, 2, 3)) / torch.sqrt(
                (dt**2).sum(dim=(1, 2, 3)) * (dp**2).sum(dim=(1, 2, 3)) + 1e-6
            )
            ncc_after += float(ncc.mean().item())
            n_batches += 1

    denom = max(n_batches, 1)
    return {
        "l1_before": l1_before / denom,
        "l1_after": l1_after / denom,
        "mse_after": mse_after / denom,
        "ncc_after": ncc_after / denom,
    }


def run_l34_checks() -> None:
    """Self-contained PyTorch/TF parity check (requires torch & tensorflow installed)."""
    import torch
    import tensorflow as tf

    _, _, be_pt, ncc_pt = build_pt_registration_components()
    _, be_tf, ncc_tf = build_tf_registration_components()

    rng = np.random.default_rng(0)
    h = w = 64
    u_px_np = rng.normal(0.0, 1.5, size=(2, h, w, 2)).astype(np.float32)
    u_norm_pt = torch.from_numpy(u_px_np.transpose(0, 3, 1, 2) / (h / 2.0))
    val_pt = float(be_pt(u_norm_pt).item())
    val_tf = float(be_tf(tf.constant(u_px_np)).numpy())
    assert abs(val_pt - val_tf) < 1e-5, f"BE parity mismatch: PT={val_pt}, TF={val_tf}"

    a = rng.random((2, h, w, 1)).astype(np.float32)
    b = 3.0 * a + 2.0
    assert abs(float(ncc_pt(torch.from_numpy(a.transpose(0, 3, 1, 2)),
                            torch.from_numpy(b.transpose(0, 3, 1, 2))).item())) < 1e-4
    assert abs(float(ncc_tf(tf.constant(a), tf.constant(b)).numpy())) < 1e-4
    print("L34 parity checks passed (matched bending energy & NCC).")
```

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Path | Readable Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `ipmi-registration/` (MPHY0025) | **10 unique readable files:** `README.md`, `workshop_1/{utils.py, registration_workshop_1.ipynb, registration_workshop_1_example_solution.ipynb}`, `workshop_2/{utils.py, demons.py, registration_workshop_2.ipynb}`, `workshop_3/{utils.py, demonsV2.py, registration_workshop_3.ipynb}` | **1 byte-identical checkpoint** excluded (`workshop_2/.ipynb_checkpoints/registration_workshop_2-checkpoint.ipynb`, SHA-256 `00b81b38...f9fc`); **14 raster images skipped** (`.png`/`.PNG` slices & plot screenshots) |
| `MPHY0041/tutorials/registration/` | **8 readable files:** `readme.md`, `data.py`, `pt_train.py`, `pt_utils.py`, `tf_train.py`, `tf_utils.py`, `utils.py`, `visualise.py` | External dataset `datasets-hn2dct.zip` & `docs/media/registration.jpg` (not present locally) |
| `MPHY0043/tutorials/registration/` | **2 readable files:** `readme.md`, `registration_mednist.ipynb` | External `MedNISTDataset` download & `docs/media/hands.png` (not present locally) |
| **TOTAL** | **20 unique readable files** | **1 checkpoint + 14 local images + external datasets/docs media** |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 26 |
|---|---|---|
| `E-P0-41` | `MPHY0041/tutorials/registration/{pt_train,pt_utils,tf_train,tf_utils}.py` | Fixed TF dead `up_stack[2]`, commented `ncc` missing `keepdims=True`, commented `ncc2` $\sqrt{-\mathrm{Var}}$ `NaN`, PT/TF `[-1,1]` vs. pixel regularizer mismatch ($4{,}096\times$ at $H=128$), hub UNet sigmoid squash, CPU `ref_grids`, `squeeze` dropping `B=1`, and missing `eval()`/`no_grad()` (**§26.4**, **Watch Out! #1, #4, #5**, **Lab `L34`**). |
| `E-P0-43` | `ipmi-registration/workshop_{2,3}/` (`utils.py`, `demons.py`, `demonsV2.py`, `w3` C13) | Fixed live `NameError: muA` (`w3/utils.py:62`), overlap-masked `calcNCC` & `N_ov - 1` divisor, NaN-safe `calcEntropies`, multi-res coarse-warp discard (`demons.py:56-59`, `demonsV2.py:62-65`), W3 C13 Step 2 `zeros_like(def_field)`, `disp_field` `if`/`elif`/`else` (`w3/utils.py:304-323`), `check_MSD` rollback sync, and zero-grad guard (**§26.1–§26.3**, **Watch Out! #2, #3, #6**, **Lab `L33`**). |
| `E-P1-03` | `ipmi-registration/` (all 4 `.ipynb`, `demons.py:27`, `demonsV2.py:33`) | Ported Python 2 kernelspec & `xrange` calls to Python 3 `range()` (**Lab `L33`**). |
| `E-P1-04` | `ipmi-registration/` (`utils.py`, W1–W3 notebooks) | Replaced removed NumPy 2.x APIs `np.NAN` $\to$ `np.nan` and `np.matrix` $\to$ `ndarray` `@` (**Lab `L33`**). |
| `E-P1-05` | `ipmi-registration/{w2/demons,w3/demonsV2}.py` | Replaced `multichannel=False` $\to$ `channel_axis=None` (or `resize` for odd shapes) and `scipy.ndimage.filters` $\to$ `scipy.ndimage` (**Lab `L33`**). |
| `E-P1-06` | `MPHY0041/tutorials/registration/tf_train.py:93`; `MPHY0043/registration_mednist.ipynb` C11, C16 | Noted Keras 3 `.keras` extension requirement; added auto-device detection, `model.eval()`/`torch.no_grad()`, and quantitative val metrics (**Lab `L34`**). |
| `E-P1-07` | `ipmi-registration/workshop_{2,3}/` (missing upstream lectures/solutions) | Authored self-contained derivations for entropy/MI/NMI, Demons (Sherman–Morrison, step bound, SVF exp map), and cubic B-splines (**§26.0–§26.2**), plus `run_l33_checks()` (**Lab `L33`**). |
| `E-P2-14` | `MPHY0043/tutorials/registration/readme.md:7` | Flagged doc-vs-code mismatch (`"mean square errors"` in `readme.md` vs. actual `torch.nn.L1Loss()` in notebook) and justified $L_1$ vs. $L_2$ (**§26.4.4**, **`Q10`**). |

### C. Additional Inline Source Bugs & Typos Verified Directly
- `ipmi-registration/workshop_1/registration_workshop_1.ipynb` Cell 8: states `np.flipud` flips the *"second dimension"* (actually **axis 0**).
- `ipmi-registration/workshop_1/registration_workshop_1_example_solution.ipynb`: Cells 31/33/35/42 stop at frame 60 ($300^\circ$, omitting frames 64–71); Cell 34 asks for `'cubic'` (SciPy `interpn` uses `'splinef2d'`); Cell 42 silently switches to $-10^\circ$ about `(100, 100)`.
- `ipmi-registration/workshop_1..3/utils.py`: `defFieldFromAffineMatrix` and `resampImageWithDefFieldPushInterp` use `np.meshgrid` default `indexing='xy'`, breaking non-square images.
- `ipmi-registration/workshop_2/registration_workshop_2.ipynb`: Cell 0 writes `check_msd` (actual key is `check_MSD`); `ct_slice_int8/16.png` filenames hold *unsigned* `uint8`/`uint16` pixels.
- `ipmi-registration/workshop_3/registration_workshop_3.ipynb`: Cell 0 writes `"2018/2011"`; Cell 6 calls lowercase `demonsAlgorithm` (`NameError`); Cell 9 misses closing `)` on `print(...)`; Cell 18 asks for *"image 1 and image 4"* (no `cine_MR_4.png` exists).
- `MPHY0041/tutorials/registration/readme.md:33`: typo `"MMONAI tutorials"`.
- `MPHY0041/tutorials/registration/pt_train.py:96`: saves full pickled module (`torch.save(reg_net, ...)`) instead of `state_dict()`.

### D. Verification Environment Note
- **Offline VM constraint:** Third-party scientific packages (`numpy`, `scipy`, `skimage`, `torch`, `tensorflow`, `monai`) are not installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples `26.0`–`26.4` and `Q1`–`Q10` was independently computed and asserted in pure Python 3.12 stdlib (`/tmp/m26_verify/verify_m26.py`). All embedded Python blocks in this chapter (including `L33_solutions.py` and `L34_solutions.py`) were checked via `ast.parse` and `py_compile`. Third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
