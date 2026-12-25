# Chapter 27 — Deep Learning for Medical Imaging & Surgical AI

> **Module:** `M27` (Part VII — Medical Image Analysis & Healthcare Data Science) | **Difficulty:** Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 6.5 h | **Companion Labs:** `L35` (*Fetal US Classification, DCGAN & 3D PROMISE12*), `L36` (*MONAI Spleen CT, JIGSAWS 3D CNN & Keras 3 PointNet*), `L37` (*Dual Capstones: 3D TRUS & 13-Organ Abdominal CT*)

### Prerequisites
- **Chapter 14 (`M14`):** convolutional neural networks, residual connections, batch normalization, Xavier/He initialization, dropout, backpropagation, and Adam optimization.
- **Chapter 15 (`M15`):** generative adversarial networks (minimax and non-saturating objectives), transposed convolutions, and training stability diagnostics.
- **Chapter 17 (`M17`):** modern visual backbones (VGG, ResNet, FCN, DeepLabv3, U-Net), semantic segmentation IoU/F1 metrics, and transfer learning.
- **Chapter 25 (`M25`):** medical imaging physics (CT Hounsfield Units, MRI, ultrasound, X-ray), NIfTI/NRRD/GIPL headers, voxel spacing, `RAS` vs. array `(z, y, x)` axis ordering, and prostate finite-element statistical motion models.
- **Chapter 26 (`M26`):** deformable spatial transforms, pull-back resampling, `[-1, 1]` vs. pixel coordinate conventions, and deep medical image registration.
- Everything additional — HU linear windowing, anisotropic resampling (`bilinear` vs. `nearest`), balanced positive/negative 3D patch sampling, sliding-window inference, **Soft Dice vs. BCE** gradient analysis, compound `DiceCE`, physical-millimetre $\mathrm{HD}_{95}$, paired PyTorch / TensorFlow 2.x 3D U-Net & ResUNet design, **MONAI** dictionary pipelines, 3D video skill classification (**JIGSAWS**), permutation-invariant **PointNet** with T-Nets and orthogonal regularization, and self-contained capstone briefs for **3D TRUS** and **13-organ abdominal CT** — is developed self-contained in **§27.0–§27.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Apply CT Hounsfield Unit windowing, `RAS` orientation canonicalization, anisotropic spatial resampling, positive/negative 3D patch sampling, and sliding-window inference while maintaining exact tensor axis-order invariants across NumPy, PyTorch (`(B, C, D, H, W)`), and TensorFlow/Keras 3 (`(B, D, H, W, C)`).
2. Derive the **Soft Dice loss** and its exact voxel-wise gradient, prove why background inclusion masks foreground collapse under severe class imbalance, relate hard `DSC` to `IoU`, and evaluate physical-mm surface accuracy via $\mathrm{HD}_{95}$.
3. Compare and debug paired PyTorch and TensorFlow 2.x implementations of 2D fetal ultrasound classification (`VGGNet` vs. ResNet), unconditional fetal ultrasound **DCGAN** synthesis (eliminating `tanh` range mismatch and iterator bugs), and 3D prostate MRI segmentation (**PROMISE12** 3D U-Net vs. low-level TF 2.x 3D ResUNet).
4. Engineer end-to-end clinical and surgical AI pipelines: **MONAI** 3D spleen CT segmentation (`Task09_Spleen`), **JIGSAWS** 3D CNN surgical skill classification (`N`/`I`/`E`) with leakage-free splits, and **Keras 3 PointNet** prostate motion classification (fixing cross-batch `OrthogonalRegularizer` and non-affine least-squares bugs).
5. Execute **Companion Labs `L35`–`L37`**, including the self-contained **3D TRUS prostate** and **13-organ abdominal CT** segmentation capstones, passing all syntax, tensor-shape, and mathematical verification checks.

---

## `27.0` Prerequisite Bridge: HU Windowing, `RAS` Orientation, Anisotropic Patch Sampling & Soft Dice vs. CE

### Unified Notation Bridge

`M27` integrates three UCL medical imaging and surgical AI repositories: `MPHY0041` (paired PyTorch 2.7 / TensorFlow 2.16 tutorials and 13-organ CT coursework data), `MPHY0043` (MONAI 3D spleen CT, JIGSAWS 3D CNN, and Keras 3 / TF 2.17 PointNet), and `MPHY0030` (2D LGG brain-tumor baseline and 3D TRUS coursework data). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.8, the canonical conventions below apply throughout Chapter 27:

| Concept | Canonical Symbol (Ch. 27) | Source Variants Replaced | Scope / Convention |
|---|---|---|---|
| Scalars, vectors, matrices | Italic $a, x, n$; bold lowercase $\mathbf{x}, \mathbf{p}, \mathbf{t}$; bold uppercase $\mathbf{T}, \mathbf{X}, \mathbf{I}$ | Plain/mixed matrix symbols | Transpose $\top$; fixed uppercase $B, C, D, H, W, K, N, P$ for sizes/counts |
| Array axis order vs. physical `RAS` | Array `(D, H, W)` = `(z, y, x)` vs. NIfTI `RAS` `(x, y, z)` mm | Implicit swaps across `nibabel`/`SimpleITK`/PyTorch/TF | Always print layout tuple: PT `(B, C, D, H, W)`, TF `(B, D, H, W, C)` |
| Ground-truth & predicted masks | $y_i \in \{0, 1\}$, $\hat{y}_i \in [0, 1]$ (binary); $y_{ic}, \hat{y}_{ic}$ ($K$-class) | `msk`, `label`, `pred`, `logits_output` | Reserve $\mathbf{z}$ for GAN latent noise ($\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$) and `logits` for pre-activation scores |
| Segmentation losses & metrics | $\mathcal{L}_{\mathrm{Dice}}, \mathcal{L}_{\mathrm{BCE}}, \mathcal{L}_{\mathrm{CE}}, \mathcal{L}_{\mathrm{DiceCE}}$, $\mathrm{DSC}, \mathrm{IoU}, \mathrm{HD}_{95}$ | Unspecified `loss_dice` / `binary_dice` | Always declare `include_background` explicitly for both loss and metric |
| Regularization weights | $\lambda_{\mathrm{orth}}$ (PointNet), $\lambda_{\mathrm{wd}}$ (L2 weight decay) | `l2reg`, `alpha`, `gamma` | Reserves $\gamma$ for RL discount (`02_NOTATION` §1.4, §1.6) |
| Learning rate & Adam moments | $\eta$ (learning rate), $\beta_1, \beta_2$ (Adam decay rates) | `lr`, `beta1` | Canonical Kingma & Ba notation ($\beta_1 = 0.5$ for DCGAN, $0.9$ standard) |
| Entropy / KL / cross-entropy units | Natural log $\ln$ (**nats**) | Unspecified `log` | Base-$e$ throughout BCE, CE, and GAN objectives |

---

### 1. CT Hounsfield Unit (HU) Linear Windowing

Computed tomography (CT) voxel intensities measure calibrated X-ray linear attenuation $\mu$ relative to water at standard temperature and pressure:
$$\mathrm{HU} = 1000 \times \frac{\mu - \mu_{\text{water}}}{\mu_{\text{water}} - \mu_{\text{air}}}.$$
By definition, water is $0\text{ HU}$ and air is $-1000\text{ HU}$. Soft tissues occupy a narrow band around $[+20, +80]\text{ HU}$, whereas cortical bone spans $[+700, +3000]\text{ HU}$ and metal implants can exceed $+3000\text{ HU}$. Feeding raw unwindowed HU values (spanning $\approx 4000$ units) directly into a CNN forces the first convolutional layer to waste dynamic range separating air cavities from dental fillings instead of subtle parenchyma boundaries.

**Linear windowing (clip-and-rescale)** maps an organ-specific intensity window $[a_{\min}, a_{\max}]$ onto $[b_{\min}, b_{\max}]$ (typically $[0, 1]$):
$$x_i = b_{\min} + (b_{\max} - b_{\min})\,\operatorname{clip}\!\left(\frac{I_i - a_{\min}}{a_{\max} - a_{\min}},\, 0,\, 1\right).$$
In terms of the radiology **window level** $W_L$ (center) and **window width** $W_W$:
$$a_{\min} = W_L - \frac{W_W}{2}, \qquad a_{\max} = W_L + \frac{W_W}{2}.$$
For abdominal spleen CT (`MPHY0043/tutorials/segmentation`), MONAI's `ScaleIntensityRanged` uses $a_{\min} = -57\text{ HU}$, $a_{\max} = 164\text{ HU}$ ($W_L = 53.5\text{ HU}$, $W_W = 221\text{ HU}$), mapping to $[0.0, 1.0]$.

Unlike CT, **MRI** (T1/T2, PROMISE12, LGG) and **ultrasound** (fetal US, TRUS) intensities are *uncalibrated* and vary across scanners, coils, gain settings, and patient acoustic impedance. For these modalities, per-volume or per-frame normalization (e.g., `/ 255.0` for 8-bit US, z-score standardization $(I - \mu_{\text{fg}})/(\sigma_{\text{fg}} + \varepsilon)$ on foreground voxels, or robust percentile clipping $[p_{0.5}, p_{99.5}]$) replaces fixed HU windowing.

---

### 2. NIfTI `RAS` Canonicalization, Tensor Layouts & Anisotropic Resampling

A 3D medical volume pairs an integer-indexed voxel array with a $4\times 4$ **homogeneous voxel-to-world affine** $\mathbf{A} \in \mathbb{R}^{4\times 4}$:
$$\begin{bmatrix} x_{\text{mm}} \\ y_{\text{mm}} \\ z_{\text{mm}} \\ 1 \end{bmatrix} = \mathbf{A} \begin{bmatrix} i \\ j \\ k \\ 1 \end{bmatrix}, \qquad \mathbf{A} = \begin{bmatrix} \mathbf{R}\,\mathbf{S} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix},$$
where $\mathbf{S} = \operatorname{diag}(s_x, s_y, s_z)$ encodes physical voxel spacings in millimetres. Two bugs arise repeatedly when ignoring $\mathbf{A}$:
1. **Orientation mismatch:** Different scanners store axes in `LPS`, `LAS`, `RPS`, or oblique orders. Applying `Orientationd(axcodes="RAS")` permutes and flips axes (updating $\mathbf{A}$ simultaneously) so increasing $(x, y, z)$ consistently points toward **Right, Anterior, Superior**.
2. **Axis-order & framework layout mismatch:**
   - **NIfTI / `nibabel`:** `img.get_fdata()` returns `(W, H, D)` = `(x, y, z)` matching `img.header.get_zooms()`.
   - **`SimpleITK`:** `GetSpacing()` returns `(sx, sy, sz)`, whereas `GetArrayFromImage()` returns `(D, H, W)` = `(z, y, x)` (reversed — see Ch. 25, `E-P0-36`).
   - **PyTorch `Conv3d`:** expects **channels-first** `(B, C, D, H, W)` (note MONAI typically preserves `(B, C, X, Y, Z)` after `LoadImaged` + `EnsureChannelFirstd` — spatial axes stay symmetric under isotropic kernels, but *spacing tuples and slice indices* must always match the loaded axis order!).
   - **TensorFlow / Keras 3 `Conv3D`:** expects **channels-last** `(B, D, H, W, C)`.

**Anisotropic resampling:** Clinical CT protocols commonly acquire fine in-plane resolution (e.g., $s_x = s_y = 0.75\text{ mm}$) with thick axial slices ($s_z = 5.0\text{ mm}$). Resampling from original shape $(N_0, N_1, N_2)$ with spacing $(s_0, s_1, s_2)$ to target spacing $(s'_0, s'_1, s'_2)$ produces target array dimensions:
$$N'_a = \operatorname{round}\!\left(N_a \cdot \frac{s_a}{s'_a}\right), \qquad a \in \{0, 1, 2\}.$$
Interpolation modes **must** differ by tensor type:
- **Continuous images ($I$):** `bilinear` / `trilinear` (or cubic B-spline) interpolation preserves smooth intensity gradients.
- **Discrete segmentation masks ($y$):** **`nearest`**-neighbour interpolation is mandatory! Linear interpolation between label `1` (liver) and label `3` (kidney) fabricates nonexistent intermediate label `2` (spleen).

---

### 3. Balanced Positive/Negative Patch Sampling & Sliding-Window Inference

Full-resolution 3D CT volumes (e.g., $512 \times 512 \times 225$) exceed single-GPU VRAM once intermediate 3D feature maps are stored for backpropagation. Two complementary strategies resolve the memory bottleneck:
1. **Training — balanced patch cropping (`RandCropByPosNegLabeld`):** Sample `num_samples` patches of fixed size $(P_x, P_y, P_z)$ (e.g., $96^3$) whose center voxel is chosen from foreground ($y > 0$) with probability $p_+ = \frac{n_{\text{pos}}}{n_{\text{pos}} + n_{\text{neg}}}$ and from valid background ($y = 0$ and $I > I_{\text{thresh}}$) with probability $p_- = 1 - p_+$. With `pos=1, neg=1`, half of all crops focus on the organ boundary and half supply hard negatives (suppressing false positives elsewhere in the abdomen).
2. **Inference — overlapping sliding windows (`sliding_window_inference`):** Partition a full volume of shape $(L_x, L_y, L_z)$ into tiles of size $(R_x, R_y, R_z)$ (e.g., $160^3$) advancing by stride $\Delta_a = \lfloor R_a(1 - \omega)\rfloor$ for fractional overlap $\omega \in [0, 1)$. Along axis $a$ (assuming $L_a > R_a$), if the last regular start index $s_{\text{last}}$ satisfies $s_{\text{last}} + R_a < L_a$, append a flush final tile at $L_a - R_a$ so no boundary voxels are dropped. Overlapping predictions are blended via uniform or Gaussian weighting (down-weighting tile borders where zero-padding degrades accuracy).

---

### 4. Binary Cross-Entropy, Soft Dice Loss & Exact Gradient Derivation

Let $\Omega = \{1, \dots, V\}$ index the $V$ voxels in a volume (or patch), with binary ground truth $y_i \in \{0, 1\}$ and predicted foreground probability $\hat{y}_i = \sigma(\ell_i) \in (0, 1)$ produced from logit $\ell_i$.

#### Binary Cross-Entropy (BCE)
$$\mathcal{L}_{\mathrm{BCE}}(\hat{\mathbf{y}}, \mathbf{y}) = -\frac{1}{V} \sum_{i=1}^{V} \Big[ y_i \ln \hat{y}_i + (1 - y_i) \ln(1 - \hat{y}_i) \Big] \quad (\text{nats}).$$
Its derivative with respect to logit $\ell_i$ is $\partial \mathcal{L}_{\mathrm{BCE}}/\partial \ell_i = \frac{1}{V}(\hat{y}_i - y_i)$. When foreground occupies only fraction $\pi_+ = \frac{1}{V}\sum_i y_i \ll 1$, a trivial all-background predictor yields low average BCE and receives weak total gradient from the minority class. **Class-weighted BCE** compensates via positive weight $w_+ = (1 - \pi_+)/\pi_+$ (implemented numerically stably as `BCEWithLogitsLoss(pos_weight=w_+)`).

#### Soft Dice Loss (Differentiable Sørensen–Dice)
Define the soft intersection and denominator (with smoothing $\varepsilon > 0$ preventing $0/0$ on empty masks):
$$I = \sum_{i=1}^{V} y_i \hat{y}_i, \qquad S = \sum_{i=1}^{V} y_i + \sum_{i=1}^{V} \hat{y}_i + \varepsilon.$$
The **binary (foreground-only) Soft Dice loss** is:
$$\mathcal{L}_{\mathrm{Dice}}(\hat{\mathbf{y}}, \mathbf{y}) = 1 - \frac{2I}{S}.$$
**Exact gradient derivation (quotient rule):** Since $\partial I/\partial \hat{y}_j = y_j$ and $\partial S/\partial \hat{y}_j = 1$ for any voxel $j \in \Omega$,
$$\frac{\partial \mathcal{L}_{\mathrm{Dice}}}{\partial \hat{y}_j} = -2\,\frac{(\partial I/\partial \hat{y}_j)\,S - I\,(\partial S/\partial \hat{y}_j)}{S^2} = -\frac{2\,(y_j S - I)}{S^2}.$$
Evaluating by ground-truth class reveals the self-normalizing behavior of Soft Dice:
$$\frac{\partial \mathcal{L}_{\mathrm{Dice}}}{\partial \hat{y}_j} = \begin{cases} -\dfrac{2(S - I)}{S^2} < 0 & \text{if } y_j = 1 \text{ (pushes } \hat{y}_j \to 1\text{)}, \\[10pt] +\dfrac{2I}{S^2} \ge 0 & \text{if } y_j = 0 \text{ (pushes } \hat{y}_j \to 0\text{)}. \end{cases}$$
Notice two crucial properties:
1. **Automatic foreground weighting:** Because $S$ scales with the *foreground size* (plus total predicted mass) rather than the total volume $V$, Soft Dice is inherently invariant to huge empty backgrounds.
2. **Gradient vanishing at zero overlap ($I \approx 0$):** For a background voxel ($y_j = 0$), the repulsive gradient $2I/S^2$ vanishes if initial predictions have zero overlap with the target; meanwhile, for a tiny organ, $S^{-2}$ can explode early in training, causing noisy steps.

#### Multi-Class Soft Dice & Compound `DiceCE`
For $K$ classes (class $0 =$ background, classes $1,\dots,K-1 =$ organs) with one-hot targets $y_{ic} \in \{0, 1\}$ and softmax probabilities $\hat{y}_{ic}$ ($\sum_{c=0}^{K-1} \hat{y}_{ic} = 1$):
$$\mathcal{L}_{\mathrm{Dice}}^{(K)} = 1 - \frac{1}{|C_{\text{eval}}|} \sum_{c \in C_{\text{eval}}} \frac{2\sum_{i} y_{ic}\hat{y}_{ic} + \varepsilon_{\text{num}}}{\sum_i y_{ic} + \sum_i \hat{y}_{ic} + \varepsilon_{\text{den}}}.$$
**Background-inclusion trap (`include_background`):** When $C_{\text{eval}} = \{0, 1\}$ (background included in binary/2-class Dice), the background Dice is almost always $\approx 0.98$, **halving the apparent loss** even when the foreground organ completely fails ($\mathrm{DSC}_1 \approx 0$). Best practice:
- In the **loss** (e.g., MONAI `DiceLoss(to_onehot_y=True, softmax=True)`), including background can stabilize empty-patch gradients when combined with cross-entropy; however,
- In the **validation/test metric** (e.g., `DiceMetric(include_background=False)`), **always exclude background** so reported organ overlap is honest.

Adding cross-entropy creates the **compound `DiceCE` loss** (the default in nnU-Net and strong multi-organ baselines):
$$\mathcal{L}_{\mathrm{DiceCE}} = w_{\mathrm{Dice}}\,\mathcal{L}_{\mathrm{Dice}} + w_{\mathrm{CE}}\,\mathcal{L}_{\mathrm{CE}}, \qquad \text{typically } w_{\mathrm{Dice}} = w_{\mathrm{CE}} = 1.$$
$\mathcal{L}_{\mathrm{CE}}$ supplies well-behaved, voxel-wise calibration gradients even when $I = 0$, while $\mathcal{L}_{\mathrm{Dice}}$ directly optimizes region overlap.

*(Variant note: `MPHY0030/legacy/pytorch_parallel_computing/loss.py` adds `self.smooth = 1.0` to **both** numerator and denominator: $\frac{2I + s}{\sum y + \sum \hat{y} + s}$, yielding exact $\mathrm{DSC} = 1.0$ on empty-empty pairs, whereas `MPHY0041` puts $\varepsilon = 10^{-6}$ only in the denominator, yielding $0.0$ on empty-empty pairs.)*

---

### 5. Hard Evaluation Metrics: `DSC`, `IoU` & Physical-mm $\mathrm{HD}_{95}$

After thresholding binary probabilities at $\tau = 0.5$ (or taking $\arg\max_c \hat{y}_{ic}$), define counts $\mathrm{TP}, \mathrm{FP}, \mathrm{FN}$:
$$\mathrm{DSC} = \frac{2\mathrm{TP}}{2\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}, \qquad \mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}.$$
They satisfy the exact monotonic bijection:
$$\mathrm{IoU} = \frac{\mathrm{DSC}}{2 - \mathrm{DSC}}, \qquad \mathrm{DSC} = \frac{2\,\mathrm{IoU}}{1 + \mathrm{IoU}}.$$

Because overlap metrics are insensitive to thin boundary spikes on large organs, clinical reporting pairs `DSC` with a **surface-distance metric** computed in **physical millimetres** using the volume's voxel spacing $(s_x, s_y, s_z)$. Let $\partial A$ and $\partial B$ be the surface voxel coordinate sets (in mm) of the ground-truth and predicted masks. Define the directed distance from a point $\mathbf{a} \in \partial A$ to $\partial B$:
$$d(\mathbf{a}, \partial B) = \min_{\mathbf{b} \in \partial B} \|\mathbf{a} - \mathbf{b}\|_2.$$
The **symmetric Hausdorff Distance ($\mathrm{HD}$)** is $\max\!\big(\max_{\mathbf{a}\in\partial A} d(\mathbf{a}, \partial B),\; \max_{\mathbf{b}\in\partial B} d(\mathbf{b}, \partial A)\big)$, which is dominated by a single stray outlier voxel. The **95th-percentile Hausdorff Distance ($\mathrm{HD}_{95}$)** replaces the maximum with the 95th percentile of the pooled directed boundary distances (note: some toolkits compute $\max(P_{95}(A\!\to\!B), P_{95}(B\!\to\!A))$ or their mean — always state the aggregation convention when reporting benchmarks!).

---

### Worked Example `27.0` — HU Windowing, Resampling, Dice Gradient & $\mathrm{HD}_{95}$

1. **CT HU Windowing ($a_{\min} = -57$, $a_{\max} = 164$, width $= 221\text{ HU}$, target $[0, 1]$):**
   - Air ($-1000\text{ HU}$): $\operatorname{clip}(-943/221, 0, 1) = 0.000000$.
   - Fat ($-100\text{ HU}$): $\operatorname{clip}(-43/221, 0, 1) = 0.000000$.
   - Water ($0\text{ HU}$): $57/221 = 0.257919$.
   - Normal spleen ($+50\text{ HU}$): $107/221 = 0.484163$.
   - Contrast-enhanced spleen ($+120\text{ HU}$): $177/221 = 0.800905$.
   - Cortical bone ($+700\text{ HU}$): $\operatorname{clip}(757/221, 0, 1) = 1.000000$.

2. **Anisotropic Resampling Shape:**
   - Input CT: $(512, 512, 90)$ at $(0.75, 0.75, 5.0)\text{ mm}$ ($23{,}592{,}960$ voxels).
   - Target spacing: $(1.5, 1.5, 2.0)\text{ mm}$ (`Task09_Spleen`).
   - Output shape: $(512 \times 0.75/1.5,\; 512 \times 0.75/1.5,\; 90 \times 5.0/2.0) = (256, 256, 225)$ ($14{,}745{,}600$ voxels; ratio $= 0.625000$, i.e., $37.5\%$ fewer voxels overall despite $2.5\times$ finer $z$-sampling).

3. **Imbalanced $10 \times 10$ Mask ($4$ foreground, $96$ background voxels; $\varepsilon = 10^{-6}$):**

   | Predictor | $\mathcal{L}_{\mathrm{BCE}}$ (nats) | FG Soft Dice ($\mathcal{L}_{\text{FG}}$) | BG Soft Dice ($\mathcal{L}_{\text{BG}}$) | 2-Class Mean Loss |
   |---|---:|---:|---:|---:|
   | All-background collapse ($\hat{y}=0.01$ everywhere) | `0.193855` | `0.016000` (`0.984000`) | `0.974769` (`0.025231`) | `0.504615` |
   | Balanced ($3\times 0.8$ TP, $1\times 0.2$ FN, $2\times 0.1$ FP, $94\times 0.01$ TN) | `0.034343` | `0.671835` (`0.328165`) | `0.986789` (`0.013211`) | `0.170688` |

   Even when foreground completely collapses ($\mathrm{DSC}_{\text{FG}} = 0.016$), including background cuts the 2-class mean loss nearly in half (`0.984` $\to$ `0.505`).

4. **Analytical vs. Central Finite-Difference Soft Dice Gradient ($h = 10^{-7}$):**
   For the balanced predictor, $I = 3(0.8) + 1(0.2) = 2.6$, $\sum y = 4$, $\sum \hat{y} = 3(0.8) + 0.2 + 2(0.1) + 94(0.01) = 3.74$, so $S = 7.740001$:
   - Every foreground voxel ($y_j = 1$): $\partial \mathcal{L}_{\mathrm{Dice}}/\partial \hat{y}_j = -2(S - I)/S^2 = -0.171597583$ (FD error $= 1.380 \times 10^{-10}$).
   - Every background voxel ($y_j = 0$): $\partial \mathcal{L}_{\mathrm{Dice}}/\partial \hat{y}_j = +2I/S^2 = +0.086800317$ (FD error $= 3.810 \times 10^{-10}$).
   Thresholding at $\tau = 0.5$ gives $\mathrm{TP} = 3, \mathrm{FP} = 0, \mathrm{FN} = 1$, hence $\mathrm{DSC} = 6/7 = 0.857143$ and $\mathrm{IoU} = 3/4 = 0.750000 = \mathrm{DSC}/(2-\mathrm{DSC})$.

5. **Anisotropic 2D Physical $\mathrm{HD}_{95}$ ($s_x = 1.5\text{ mm}, s_y = 2.0\text{ mm}$):**
   Take $\partial A = \{(1,1),(2,1),(3,1),(1,2),(3,2),(1,3),(2,3),(3,3)\}$ and $\partial B = (\partial A \setminus \{(3,3)\}) \cup \{(4,4)\}$.
   - $d(\partial A \to \partial B) = [0, 0, 0, 0, 0, 0, 0, 1.5]\text{ mm}$ (nearest point in $\partial B$ to $(3,3)$ is $(2,3)$, distance $1.5\text{ mm}$).
   - $d(\partial B \to \partial A) = [0, 0, 0, 0, 0, 0, 0, 2.5]\text{ mm}$ (nearest point in $\partial A$ to $(4,4)$ is $(3,3)$, distance $\sqrt{1.5^2 + 2.0^2} = 2.5\text{ mm}$).
   - Pooled sorted distances (16 values): fourteen `0.0`, then `1.5`, `2.5`.
   - Symmetric $\mathrm{HD} = 2.5000\text{ mm}$ (vs. naive pixel distance $\sqrt{1^2+1^2} = 1.4142\text{ px}$ — a $43\%$ underestimate of physical error!), pooled $\mathrm{HD}_{95} = 1.7500\text{ mm}$ (linear interpolation at index $15\times 0.95 = 14.25$), and mean-of-directed $P_{95} = \frac{1}{2}(0.975 + 1.625) = 1.3000\text{ mm}$.

---

## `27.1` 2D Fetal Ultrasound Classification (PT VGG-Style vs. TF 2.x ResNet) & DCGAN Synthesis

### `27.1.1` 4-Class Fetal Ultrasound Plane Classification (`MPHY0041/tutorials/classification`)

Clinical obstetric ultrasound requires identifying standard anatomical scan planes from noisy, speckle-dominated 2D B-mode frames. `MPHY0041` frames this as 4-class classification (`head`, `abdomen`, `heart`, `other`) stored in HDF5 (`fetal.h5`) with datasets `/num_subjects`, `/frame_size`, `/num_classes`, `/subject%06d_num_frames`, `/subject%06d_frame%08d`, and `/subject%06d_label%08d`.

**Subject-level stochastic sampling:** To prevent subjects with long video sweeps from dominating gradient updates, both trainers treat *one subject* as one dataset item and uniformly draw a single random frame per subject per epoch. In PyTorch (`pt_train.py`), note two critical engineering details:
1. **Input normalization bug:** `tf_train.py:70` normalizes unsigned 8-bit frames via `/ 255` (and transposes `(W, H) -> (H, W)`), whereas `pt_train.py:50` casts to `float32` **without `/ 255.0`**, pushing `[0, 255]` activations into the first `Conv2d` and hurting gradient conditioning. Always normalize to `[0, 1]` (or standardize).
2. **`h5py` multiprocessing safety:** Opening `h5py.File` inside `Dataset.__init__` and passing `num_workers=8` forks the open HDF5 file handle across worker processes, risking intermittent `HDF5` corruption or deadlocks. Open the handle lazily inside `__getitem__` (per worker process) or use `num_workers=0`.

#### Architectural Comparison: PT `VGGNet` vs. TF 2.x Residual CNN

| Feature | PyTorch `pt_train.py` (`VGGNet`) | TensorFlow 2.x `tf_train.py` (ResNet-like) |
|---|---|---|
| Depth & blocks | 10 `Conv2d(3x3, pad=1)`-`ReLU`-`BN` layers (`[64,-64,128,-128,256,256,-256,512,512,512]`, negative = `MaxPool2d(2)`) — *misnamed `"vgg-16"` at L14* | `Conv2D(32, 7x7)` stem + `MaxPool2D(3)` + 2×`64`-ch res blocks + `MaxPool2D(3)` + 4×`128`-ch res blocks + `Conv2D(128, 3x3)` |
| Skip connections | None (pure sequential chain) | Additive identity shortcuts (`features + features_block_k`) |
| Head & output | Global average pool (`mean(dim=[2,3])`) $\to$ `Linear(512, 4)` **logits** | `GlobalAveragePooling2D` $\to$ `Dense(256, relu)` $\to$ `Dropout(0.5)` $\to$ `Dense(4, softmax)` **probabilities** *(misnamed `logits_output` at L50)* |
| Loss & optimizer | `CrossEntropyLoss()` (log-softmax fused), Adam $\eta = 10^{-4}$, $B=8$, 200 epochs | `sparse_categorical_crossentropy`, Adam $\eta = 10^{-3}$, $B=32$, 1000 epochs |
| Key API / bug fixes (`E-P1-06`) | Add `/ 255.0`; lazy HDF5 handle; save `state_dict()` not pickled `model` | Replace deprecated `output_types`/`output_shapes` (L75–77) with `output_signature=`; save as `saved_model_tf.keras` (extensionless `.save()` fails in Keras 3 / TF 2.16.1); use `from_logits=True` with linear head for numerical stability |

**Receptive-field & gradient-flow analysis:** At layer $l$ with kernel size $k_l$ and cumulative stride $j_{l-1} = \prod_{m=1}^{l-1} s_m$, the theoretical receptive field obeys the recurrence:
$$\mathrm{RF}_l = \mathrm{RF}_{l-1} + (k_l - 1)\,j_{l-1}, \qquad j_l = j_{l-1}\,s_l, \qquad \mathrm{RF}_0 = 1,\; j_0 = 1.$$
Replacing two `Conv2d` layers with a residual block $\mathbf{h}_{l+1} = \mathbf{h}_l + \mathcal{F}(\mathbf{h}_l)$ adds an identity path to the Jacobian:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{h}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_{l+1}}\left(\mathbf{I} + \frac{\partial \mathcal{F}(\mathbf{h}_l)}{\partial \mathbf{h}_l}\right),$$
mitigating vanishing gradients (cf. Ch. 14) and letting `tf_train.py` train reliably at a $10\times$ higher learning rate ($\eta = 10^{-3}$).

**Formative ablation checklist (`MPHY0041/docs/formative.md`):**
1. *Validation split:* hold out *subjects* (not random frames — splitting frames from the same fetus leaks scan background/anatomy into validation!).
2. *Dilated convolutions:* dilation rate $d$ expands a $3\times 3$ kernel's effective footprint to $(2d+1)\times(2d+1)$ without extra parameters or pooling loss.
3. *Padding:* `same` vs. `valid` alters boundary receptive coverage and spatial downsampling.
4. *Regularization:* compare L2 weight decay $\lambda_{\mathrm{wd}}$, BatchNorm placement, SGD vs. Adam, and dropout placement (all layers vs. conv layers vs. final head only).

---

### `27.1.2` Unconditional Fetal Ultrasound DCGAN Synthesis (`MPHY0041/tutorials/synthesis`)

Deep Convolutional GANs (DCGAN; Radford et al., 2015) synthesize realistic $80\times 60$ phantom fetal ultrasound frames (`fetusphan.h5`) from latent Gaussian noise $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{100})$. Recall from **Ch. 15** the minimax objective and non-saturating generator loss (implemented via `BCE`):
$$\min_G \max_D \; V(D, G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{data}}}[\ln D(\mathbf{x})] + \mathbb{E}_{\mathbf{z}\sim p_{\mathbf{z}}}[\ln(1 - D(G(\mathbf{z})))] \quad (\text{nats}),$$
$$\mathcal{L}_G^{\text{NS}} = -\mathbb{E}_{\mathbf{z}\sim p_{\mathbf{z}}}[\ln D(G(\mathbf{z}))].$$
At optimality for fixed $G$, the Bayes-optimal discriminator is:
$$D^*(\mathbf{x}) = \frac{p_{\text{data}}(\mathbf{x})}{p_{\text{data}}(\mathbf{x}) + p_G(\mathbf{x})}.$$

#### Transposed Convolution Spatial Arithmetic
For input size $h_{\text{in}}$, kernel size $k$, stride $s$, symmetric zero-padding $p$, dilation $d$, and output padding $o_p$:
$$h_{\text{out}} = (h_{\text{in}} - 1)s - 2p + d(k - 1) + o_p + 1.$$
Standard `Conv2d` obeys:
$$h_{\text{out}} = \left\lfloor \frac{h_{\text{in}} + 2p - d(k - 1) - 1}{s} \right\rfloor + 1.$$

#### Critical Erratum `E-P0-40` — Three Compounding Bugs in `MPHY0041/tutorials/synthesis`
1. **Real vs. fake intensity support mismatch (most severe):**
   - `utils.py:27` divides each real ultrasound frame by its per-frame max:
     $$\mathbf{x}_{\text{real}} = \frac{\mathbf{x}}{\max_{h,w} x_{hw}} \in [0, 1].$$
   - **Both** generators (`pt_train.py:45` `nn.Tanh()` and `tf_train.py:31` `activation='tanh'`) output values in **`[-1, 1]`**!
   - **Mathematical consequence:** For every negative intensity $x < 0$, $p_{\text{data}}(x) = 0 \implies D^*(x) = 0$, giving the discriminator a trivial decision boundary on sign alone. Simultaneously, matching bright real tissue near $+0.98$ drives generator pre-activations to $u = \operatorname{arctanh}(0.98) \approx 2.2976$, where $\tanh'(u) = 1 - \tanh^2(u) = 0.0396$ — a **$25.25\times$ gradient attenuation** relative to $u = 0$!
   - **Fix:** Rescale real frames linearly to **`[-1, 1]`** (with division-by-zero guard for blank frames):
     $$\mathbf{x}_{\text{real}} = 2\,\frac{\mathbf{x}}{\max(\max_{h,w} x_{hw},\, \varepsilon)} - 1 \in [-1, 1].$$
2. **Off-by-one batch skip (`utils.py:16–25`):** `H5FrameIterator.__next__` executes `self.batch_idx += 1` *before* slicing `self.frame_ids[self.batch_idx*B : (self.batch_idx+1)*B]`, silently discarding batch 0 (and the remainder) every epoch! Fix: check `if self.batch_idx >= self.num_batches: raise StopIteration`, slice using `self.batch_idx`, and increment *after* slicing.
3. **Transposed visualization tiles (`visualise.py:22–23`):** Reshaping `(N, 80, 60)` to `(-1, 80*nn, 60)` and transposing axes `[0, 2, 1]` swaps height and width so each $80\times 60$ ultrasound frame displays rotated/squashed as **$60\times 80$**! Fix: reshape `(r, c, H, W)` $\to$ `transpose(0, 2, 1, 3)` $\to$ `reshape(r*H, c*W)`.
4. **Keras 3 / saving hygiene (`E-P1-06`):** `tf_train.py:18,37` passes deprecated `input_shape=` directly to layers (use `keras.Input(...)` first); L114 calls extensionless `generator.save(...)` (add `.keras`); `pt_train.py:142` pickles full `netG` (save `state_dict()`). In `pt_train.py:104–125`, replace in-place `label.fill_()` mutation with separate `real_label` and `fake_label` tensors for clarity.

---

### Worked Example `27.1` — `VGGNet` Parameter Count, DCGAN Shape Trace & `tanh` Saturation

1. **Exact `MPHY0041` PT `VGGNet` Trainable Parameter Count on `(B, 1, 224, 288)`:**
   Each `Conv2d(c_in, c_out, 3, pad=1)` + `BatchNorm2d(c_out)` contributes $9\,c_{\text{in}}\,c_{\text{out}} + c_{\text{out}} + 2\,c_{\text{out}}$ trainable parameters (running mean/var buffers are non-trainable):

   | Block | $c_{\text{in}} \to c_{\text{out}}$ | Pool? | Output Shape `(C, H, W)` | Trainable Params |
   |---|---:|:---:|---|---:|
   | 1 | `1 -> 64` | No | `(64, 224, 288)` | `768` |
   | 2 | `64 -> 64` | Yes | `(64, 112, 144)` | `37,056` |
   | 3 | `64 -> 128` | No | `(128, 112, 144)` | `74,112` |
   | 4 | `128 -> 128` | Yes | `(128, 56, 72)` | `147,840` |
   | 5 | `128 -> 256` | No | `(256, 56, 72)` | `295,680` |
   | 6 | `256 -> 256` | No | `(256, 56, 72)` | `590,592` |
   | 7 | `256 -> 256` | Yes | `(256, 28, 36)` | `590,592` |
   | 8 | `256 -> 512` | No | `(512, 28, 36)` | `1,181,184` |
   | 9 | `512 -> 512` | No | `(512, 28, 36)` | `2,360,832` |
   | 10 | `512 -> 512` | No | `(512, 28, 36)` | `2,360,832` |
   | Head | `Linear(512, 4)` | — | `(4,)` (after GAP) | `2,052` |
   | **Total** | | | | **`7,641,540`** |

   *(Compare VGG-16's $\approx 138\text{M}$ params: GAP removes the massive flattened FC layers, cutting parameter count by $\sim 18\times$!)*

2. **Exact DCGAN Shape Traces (PT vs. TF 2.x):**
   - **PT Generator:** `(B, 100)` $\xrightarrow{\text{Linear+reshape}}$ `(B, 256, 20, 15)` $\xrightarrow{\text{ConvT}(k=4,s=1,p=1)}$ `(B, 128, 21, 16)` $\xrightarrow{\text{ConvT}(k=4,s=2,p=2)}$ `(B, 64, 40, 30)` $\xrightarrow{\text{ConvT}(k=4,s=2,p=1)}$ `(B, 1, 80, 60)`.
     Check `ConvT2` height: $(21-1)\cdot 2 - 2(2) + 4 = 40$; width: $(16-1)\cdot 2 - 4 + 4 = 30$.
   - **PT Discriminator:** `(B, 1, 80, 60)` $\xrightarrow{k=4,s=2,p=1}$ `(B, 64, 40, 30)` $\to$ `(B, 128, 20, 15)` $\to$ `(B, 256, 10, 7)` $\xrightarrow{k=4,s=2,p=0}$ `(B, 1, 4, 2)` $\xrightarrow{\text{mean}}$ `(B,)`.
     *(Notice `pt_train.py`'s discriminator averages over a $4\times 2$ PatchGAN grid rather than flattening to a single linear head!)*
   - **TF Generator (`padding='same'`):** `(B, 20, 15, 256)` $\xrightarrow{s=1}$ `(B, 20, 15, 128)` $\xrightarrow{s=2}$ `(B, 40, 30, 64)` $\xrightarrow{s=2}$ `(B, 80, 60, 1)`.
   - **TF Discriminator (`padding='same'`):** `(B, 80, 60, 1)` $\xrightarrow{s=2}$ `(B, 40, 30, 64)` $\xrightarrow{s=2}$ `(B, 20, 15, 128)` $\xrightarrow{\text{Flatten}}$ `(B, 38400)` $\xrightarrow{\text{Dense(1)}}$ `(B, 1)`.

3. **`tanh` Gradient Attenuation Table (`E-P0-40`):**

   | Pre-activation $u$ | $\tanh(u)$ | $\tanh'(u) = 1 - \tanh^2(u)$ | Slowdown vs. $u=0$ |
   |---:|---:|---:|---:|
   | `0.0000` | `0.000000` | `1.000000` | `1.00×` |
   | `1.0000` | `0.761594` | `0.419974` | `2.38×` |
   | `2.0000` | `0.964028` | `0.070651` | `14.15×` |
   | `2.2976` | `0.980000` | `0.039600` | `25.25×` |
   | `3.0000` | `0.995055` | `0.009866` | `101.36×` |

---

## `27.2` 2D/3D Medical Segmentation: LGG Brain MRI, PROMISE12 & MSD `Task09_Spleen`

### `27.2.1` 2D LGG Brain MRI Baseline (`MPHY0030/tutorials/legacy/pytorch_parallel_computing`)

This baseline segments 2D FLAIR/RGB brain-tumor slices (Kaggle LGG `kaggle_3m`, external download not bundled) comparing three architectures:
1. **Custom 2D `UNet(in_channels=3, out_channels=1)`** (`networks.py`): 4 pooling stages (`features=32` $\to$ bottleneck `512`), `ConvTranspose2d`, concatenation skips, final `torch.sigmoid`.
2. **`torchvision.models.segmentation.deeplabv3_resnet50(num_classes=2)`**: dilated/atrous spatial pyramid pooling (ASPP) captures multi-scale tumor context without aggressive spatial shrinking.
3. **`torchvision.models.segmentation.fcn_resnet50(num_classes=2)`**: fully convolutional ResNet-50 decoder.

#### Complete Bug Resolution (`E-P0-39`, `E-P1-06`)
- **`train.py:23` GPU env ordering:** `os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu` executes *after* `import torch`, which is ineffective once CUDA initializes (parse args and set env var **before** importing `torch`, or use `torch.device(f"cuda:{args.gpu}")`).
- **`train.py:31,33,45–49` `num_classes=2` + deprecated `functional.sigmoid`:** Slicing channel `[:, 1:2]` and applying deprecated `torch.nn.functional.sigmoid` ignores class-0 background logits. Fix: use `torch.softmax(logits, dim=1)[:, 1:2]` (or configure `num_classes=1` with `torch.sigmoid`).
- **`train.py:103–104` crash & unsafe load:** If validation Dice never exceeds `best = 0`, `best_epoch`/`best_model_path` raise `UnboundLocalError`; `torch.load(...)` omits `map_location` and `weights_only=True`. Fix: initialize `best = -1.0`, save `model.state_dict()`, and reload with `torch.load(path, map_location=device, weights_only=True)`.
- **`loss.py:11–12` channel-0 slice:** `DiceLoss.forward` silently discards all channels except `[:, 0]`; generalize across all channels or assert `C == 1`.
- **`preprocessing.py:18,30`:** `glob()` order is OS-dependent (sort deterministically before splitting patients `90/10/rest`), and filtering `if has_tumor(i)` drops all healthy slices — inflating false-positive rates if deployed on full clinical MRI stacks containing normal slices.

---

### `27.2.2` 3D Prostate MRI Segmentation — PROMISE12 (`MPHY0041/tutorials/segmentation`)

PROMISE12 comprises 50 labeled training and 30 unlabeled test 3D T2-weighted prostate MRI volumes (stored as `.npy` and downsampled `[::2, ::2, ::2]` for CPU/educational feasibility). `MPHY0041` provides a **paired framework comparison**:

| Design Choice | PyTorch `pt_train.py` (3D U-Net) | Low-Level TF 2.x `tf_train.py` (3D ResUNet) |
|---|---|---|
| API level | `torch.nn.Module`, `DataLoader` | Raw `tf.nn.conv3d`, `tf.Variable`, `@tf.function`, `tf.GradientTape` (**no Keras**) |
| Tensor layout | `(B, 1, D, H, W)` | `(B, D, H, W, 1)` |
| Pool levels & channels | 4 pools: `[32, 64, 128, 256, 512]` | 3 pools: `[32, 64, 128, 256]` (stem `5x5x5` + res blocks) |
| Skip fusion | **Channel concatenation** (`torch.cat`, doubles conv input channels) | **Additive summation** (`deconv3d(...) + skip`, fixed channel count) |
| Exact parameter count | **`22,578,273`** (`86.13 MiB` fp32) | **`18,169,600`** (`69.31 MiB` fp32, 26 weight tensors) |
| Loss | Soft Dice ($\varepsilon = 10^{-6}$, foreground only) | Soft Dice ($\varepsilon = 10^{-6}$, foreground only) |

#### Critical Bug Resolution (`E-P0-41`)
1. **`tf_train.py:15,19,23,26,33,35` parameter shadowing:** Functions `conv3d`, `resnet_block`, and `deconv3d` declare boolean keyword arg `batch_norm=False` — **shadowing** module-level function `def batch_norm(...)` (L38–40, itself a stub returning `inputs`!). Calling with `batch_norm=True` raises `TypeError: 'bool' object is not callable`. **Fix:** rename parameter to `use_bn=False` and implement real batch/instance normalization.
2. **`tf_train.py:42–48` `add_variable` indentation bug:** `var_list.append(...)` is nested inside `if var_name is None:`, silently dropping *every* named variable from `GradientTape` optimization! **Fix:** unindent `var_list.append(...)` outside the `if` block.
3. **`tf_train.py:120,124,128` static batch-size assumption:** Passing `skip_layers[k].shape` to `tf.nn.conv3d_transpose(..., output_shape=...)` breaks when the final minibatch has size $< B$! **Fix:** pass dynamic `tf.shape(skip_layers[k])`.
4. **`tf_train.py:175` dropped volumes:** `num_minibatch = int(50 / 4) = 12` slices `48` volumes and drops 2 training prostates per epoch! **Fix:** use `math.ceil(n / B)` or include a trailing partial batch.
5. **`pt_train.py:130,161,171` eval hygiene:** Set `shuffle=False` on `test_loader`, wrap inference in `model.eval()` and `with torch.no_grad():` (so `BatchNorm3d` uses running stats, not noisy test-batch stats!), restore `model.train()` afterward, and save `model.state_dict()`.

*(Note on `MPHY0041` validation: PROMISE12 test volumes lack labels in the tutorial download, so `pt_train.py`/`tf_train.py` visually inspect test predictions — in practice, always split the 50 labeled volumes into e.g. 40 train / 10 val for quantitative checkpointing.)*

---

### `27.2.3` MSD `Task09_Spleen` 3D CT — End-to-End MONAI Pipeline (`MPHY0043/tutorials/segmentation`)

The Medical Segmentation Decathlon `Task09_Spleen` dataset contains 41 labeled portal-venous CT volumes (split `32 train / 9 val` via sorted glob). `MPHY0043` demonstrates a canonical **MONAI** dictionary-transform pipeline:

```text
LoadImaged -> EnsureChannelFirstd -> ScaleIntensityRanged(-57, 164 -> 0, 1, clip=True)
  -> CropForegroundd(source_key="image", allow_smaller=True)
  -> Orientationd(axcodes="RAS")
  -> Spacingd(pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest"))
  -> [train only] RandCropByPosNegLabeld((96,96,96), pos=1, neg=1, num_samples=4)
```

- **Caching (`CacheDataset`):** Deterministically executes all transforms up to the last deterministic transform (`Spacingd`) once in RAM, keeping only random cropping per epoch.
- **Model:** 3D residual `UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16,32,64,128,256), strides=(2,2,2,2), num_res_units=2, norm=Norm.BATCH)`.
- **Loss vs. Metric separation:**
  - Training loss: `DiceLoss(to_onehot_y=True, softmax=True)` (**background included** by default).
  - Validation metric: `DiceMetric(include_background=False, reduction="mean")` (**background excluded**).
  - Validation inference: `sliding_window_inference(val_inputs, roi_size=(160,160,160), sw_batch_size=4, predictor=model)`.
- **Errata fixes (`E-P2-07`):** Remove unused `from_engine` import; replace hardcoded `torch.device("cpu")` (C17) with auto-detection (`cuda` $\to$ `mps` $\to$ `cpu`); replace hardcoded slice `[:, :, 80]` (C13/C24) with the slice containing the largest foreground mask area (`label.sum(axis=(0,1)).argmax()`); and **never** delete `root_dir` containing `best_metric_model.pth` in C26 when `MONAI_DATA_DIRECTORY` is unset!

---

### Worked Example `27.2` — 3D U-Net Activation VRAM & Sliding-Window Tile Count

1. **PROMISE12 PT 3D U-Net (`B=4, base=32, input=(D=32, H=64, W=64)`, 2 conv outputs stored per stage, fp32 = 4 B):**
   - `Enc 0`: `(4, 32, 32, 64, 64)` $\times 2 \to$ `128.00 MiB`
   - `Enc 1`: `(4, 64, 16, 32, 32)` $\times 2 \to$ `32.00 MiB`
   - `Enc 2`: `(4, 128, 8, 16, 16)` $\times 2 \to$ `8.00 MiB`
   - `Enc 3`: `(4, 256, 4, 8, 8)` $\times 2 \to$ `2.00 MiB`
   - `Bot`: `(4, 512, 2, 4, 4)` $\times 2 \to$ `0.50 MiB`
   - Decoder stages mirror encoder (`2.00 + 8.00 + 32.00 + 128.00 MiB`).
   - **Total stored conv outputs:** **`340.50 MiB` (`0.333 GiB`)** — notice the **full-resolution stages (`Enc 0` + `Dec 0`) dominate $75.2\%$ of activation VRAM**, while `Bot` takes just $0.15\%$! (Weights + Adam $m, v$ + grads add $\approx 4\times 86.13 = 344.5\text{ MiB}$, before BN/ReLU/upconv buffers.)

2. **MONAI `Task09_Spleen` Effective Batch (`B_eff = 2 × 4 = 8` patches of `96³`):**
   Single-tensor fp32 activation footprints per level:
   - Level 0 `(8, 16, 96, 96, 96)`: **`432.00 MiB`**
   - Level 1 `(8, 32, 48, 48, 48)`: **`108.00 MiB`**
   - Level 2 `(8, 64, 24, 24, 24)`: **`27.00 MiB`**
   - Level 3 `(8, 128, 12, 12, 12)`: **`6.75 MiB`**
   - Level 4 `(8, 256, 6, 6, 6)`: **`1.69 MiB`**
   *(Halving all 3 spatial axes shrinks voxel count by $8\times$ while doubling channels multiplies by $2\times$, yielding a $4\times$ VRAM reduction per downsampling stage!)*

3. **Sliding-Window Tile Count:**
   Resampled CT volume `(256, 256, 180)`, `roi_size=(160, 160, 160)`, fractional overlap $\omega = 0.25$ $\implies$ stride $\Delta = 160 \times 0.75 = 120$:
   - Axis $X$ ($256$): start indices `[0, 96]` (2 tiles; $96 + 160 = 256$).
   - Axis $Y$ ($256$): start indices `[0, 96]` (2 tiles).
   - Axis $Z$ ($180$): start indices `[0, 20]` (2 tiles; $20 + 160 = 180$).
   - Total tiles $= 2 \times 2 \times 2 = \mathbf{8}$ tiles $\implies \lceil 8 / 4 \rceil = \mathbf{2}$ forward passes at `sw_batch_size=4`.

---

## `27.3` Surgical AI: JIGSAWS Video Skill 3D CNN & Keras 3 PointNet

### `27.3.1` Surgical Skill Classification with 3D CNN (`MPHY0043/tutorials/gesture`)

The **JIGSAWS** benchmark provides robotic suturing/knot-tying/needle-passing trials annotated with global skill labels: **Novice (`N` $\to 0$)**, **Intermediate (`I` $\to 1$)**, and **Expert (`E` $\to 2$)**. *(Scope note: `MPHY0043` downloads **video `.avi` + metadata `.txt` only** — zero kinematic trajectory files exist in the repository.)*

A 3D convolution aggregates spatial features and short-range temporal motion simultaneously:
$$Y_{c_{\text{out}}, t, h, w} = \sum_{c=1}^{C_{\text{in}}} \sum_{\delta_t, \delta_h, \delta_w} W_{c_{\text{out}}, c, \delta_t, \delta_h, \delta_w}\,X_{c, t+\delta_t, h+\delta_h, w+\delta_w}.$$
`CNN3D` (`network.py`) stacks 4 `Conv3d-BN-ReLU` double-blocks with `MaxPool3d(2, stride=2)` (`[32, 64, 128, 256]` $\to$ bottleneck `512`), spatiotemporal global average pooling (`torch.mean(bottleneck, dim=[2,3,4])`), and `Linear(512, 3)`.

**Clinical validation pitfall — leakage across trials/views:** `video_classification.py:34–36` splits trials randomly (`random_split`). Because JIGSAWS has only a handful of surgeons each performing multiple trials, random trial splitting leaks surgeon-specific camera/background/glove cues into the test set. Standard clinical reporting uses **Leave-One-User-Out (LOUO)** cross-validation (and groups stereo `capture1`/`capture2` views strictly inside the same split!).

#### Bug Resolution (`E-P0-42`, `E-P2-10`)
1. **`loader.py:21` Python 3 crash:** `raise('Inconsistent video and meta files.')` raises `TypeError: exceptions must derive from BaseException`! Fix: `raise ValueError('Inconsistent video and meta files.')`.
2. **`loader.py:13` nondeterminism:** `self.ids = list({...})` converts an unsorted `set`; wrap in `sorted({...})`.
3. **`loader.py:44` axis-order mismatch:** `video` returned by `_read_video_to_images` has shape `(D, H, W, C)` (`PIL` `Image` yields `(H, W, 3)`). `np.transpose(video, [3, 0, 2, 1])` outputs **`[C, D, W, H]`** (contradicting comment `# [C,D,H,W]`, which requires `[3, 0, 1, 2]`). Fix both `loader.py:44` and `video_classification.py:30` consistently.
4. **`loader.py:62` `IndexError` on short clips:** Computing `frame_indices = [round(T / N * i) for i in range(N)]` reaches `i = N - 1`, where $T(N-1)/N = T - T/N$. Because Python 3 `round()` rounds half-to-even, this returns **`T` (out of bounds!)** whenever $T/N < 0.5$ (or $T/N = 0.5$ with even $T$). **Fix:** `np.linspace(0, total_num_frames - 1, num_frames).round().astype(int)`.
5. **`video_classification.py:11,85`:** Set `CUDA_VISIBLE_DEVICES` before `import torch`; save `state_dict()`; uncomment `test_loader` and wrap evaluation in `model.eval()` / `torch.no_grad()`.

---

### `27.3.2` Prostate Mesh Motion Classification with Keras 3 PointNet (`MPHY0043/tutorials/pointset`)

Point clouds $\mathcal{P} = \{\mathbf{p}_1, \dots, \mathbf{p}_N\} \subset \mathbb{R}^3$ ($N = 642$ finite-element prostate surface nodes pulled directly from `MPHY0030/tutorials/statistical_motion_model/data/`!) are **unordered sets** — permuting rows changes the matrix representation $\mathbf{X} \in \mathbb{R}^{N\times 3}$ without changing the anatomy.

**PointNet symmetric-function architecture (Qi et al., 2017):** Any continuous permutation-invariant set function can be approximated by:
$$f(\{\mathbf{p}_1, \dots, \mathbf{p}_N\}) \approx \gamma\!\left(\max_{i=1,\dots,N} \mathbf{h}(\mathbf{p}_i)\right),$$
where $\mathbf{h}: \mathbb{R}^3 \to \mathbb{R}^{512}$ is a **shared per-point MLP** (implemented via `Conv1D(kernel_size=1)`), `max` is `GlobalMaxPooling1D`, and $\gamma$ is a classification MLP head (`256 -> Dropout(0.3) -> 128 -> Dropout(0.3) -> Dense(3, softmax)`).

**T-Net alignment & orthogonal regularization:** Two mini-PointNets (**T-Nets**) predict canonical alignment matrices $\mathbf{T}_{\text{in}} \in \mathbb{R}^{3\times 3}$ (input space) and $\mathbf{T}_{\text{feat}} \in \mathbb{R}^{32\times 32}$ (feature space), initialized near identity ($\mathbf{W}=0, \mathbf{b}=\operatorname{vec}(\mathbf{I}_F)$). To keep high-dimensional feature transforms well-conditioned (near-orthogonal), PointNet adds the batch-summed penalty:
$$\mathcal{R}_{\mathrm{orth}}(\mathbf{T}) = \lambda_{\mathrm{orth}} \sum_{b=1}^{B} \left\|\mathbf{T}_b \mathbf{T}_b^\top - \mathbf{I}_F\right\|_F^2.$$
*(Notation: $\lambda_{\mathrm{orth}} = 0.001$ replaces `l2reg`.)*

The three synthetic/clinical prostate classes in `motion_classification.py` are:
- **`0: motion`** — real finite-element biomechanical deformations from `nodes_train.npy` / `nodes_test.npy` (`ref_id = 0` removed from train to avoid leakage into the affine/noise classes).
- **`1: affine`** — random global transformations applied to `nodes_ref`.
- **`2: noise`** — i.i.d. Gaussian vertex jitter $\mathcal{N}(0, 0.005^2)$ added to `nodes_ref`.

#### Critical Bug Resolution (`E-P0-42` — Three Bugs in `MPHY0043/tutorials/pointset`)
1. **Cross-batch `OrthogonalRegularizer` bug (`networks.py:45–46`):**
   ```python
   xxt = ops.tensordot(x, x, axes=(2, 2))          # BUG: shape (B, F, B, F)!!
   xxt = ops.reshape(xxt, (-1, F, F))              # BUG: mixes batch b1 with b2!
   ```
   `tensordot` over *only* axis `2` does **not** preserve batch alignment — it computes the cross-batch inner products $\sum_k T_{b_1, i, k}\, T_{b_2, j, k}$ for *all* pairs $(b_1, b_2)$, creating a 4D tensor `(B, F, B, F)` that reshapes into $B^2$ matrices where $B(B-1)$ off-diagonal blocks compare **different patients' transforms**!
   - **Fix:** Replace with batched matrix multiplication + implement `get_config()` for Keras 3 serialization:
     ```python
     xxt = ops.matmul(x, ops.transpose(x, (0, 2, 1)))  # (B, F, F)
     ```
2. **Non-affine `random_affine_transform` (`utils.py:8–11`):**
   `corners` has shape `(1, 8, 3)` (no trailing homogeneous column of `1`s!), so `tf.linalg.lstsq(corners, corners_new)` fits only a **$3\times 3$ linear map** (rotation/shear/scale pinned at the origin) with **zero translation**.
   - **Fix:** Augment `corners` with a column of ones $\mathbf{C}_{\text{hom}} \in \mathbb{R}^{8\times 4}$ so least squares solves for the full $4\times 3$ matrix $\begin{bmatrix}\mathbf{M} \\ \mathbf{t}^\top\end{bmatrix}$ and apply `tf.matmul(ps_hom, transforms)`.
3. **Frozen/forgotten `BatchNormalization(momentum=0.0)` (`networks.py:17,23`):**
   Keras updates running statistics via $\hat{\mu} \leftarrow m\,\hat{\mu} + (1 - m)\,\mu_{\text{batch}}$. Setting `momentum=0.0` completely **erases** historical running mean/variance on every step, leaving test-time inference dependent solely on the very last training minibatch! **Fix:** Use default `momentum=0.99`.

*(Minor doc bug: `networks.py:30–32` says feature T-Net is `(n, 3)` instead of `32`; L81 mentions `"10 class ModelNet"`.)*

---

### `27.3.3` Endoscopic Video Workflow (`MPHY0043/tutorials/scopic`) — `[STUB ONLY]`

> **`E-P1-10` — Upstream Empty Stub:** Although `MPHY0043/README.md:59–62` lists a Keras/TensorFlow endoscopic video classification tutorial (referencing Synapse `syn25147789`), the directory `tutorials/scopic/readme.md` contains only a 4-line placeholder (*"This space is reserved with details that will be discussed in the lecture."*). Per `AGENTS.md`, **no endoscopic code or results are fabricated here**.

---

### Worked Example `27.3` — JIGSAWS `CNN3D` Shapes, `loader.py` Bug, `OrthogonalRegularizer` & Affine Cube

1. **JIGSAWS `CNN3D` Shape Trace** on `(B=2, C=3, D=50, H=60, W=80)` (fixed `[C, D, H, W]` order):
   - `enc1` + `pool1`: `(2, 32, 25, 30, 40)`
   - `enc2` + `pool2`: `(2, 64, 12, 15, 20)` *(integer floor `25//2 = 12`)*
   - `enc3` + `pool3`: `(2, 128, 6, 7, 10)` *(integer floor `15//2 = 7`)*
   - `enc4` + `pool4`: `(2, 256, 3, 3, 5)` *(integer floor `7//2 = 3`)*
   - `bottleneck`: `(2, 512, 3, 3, 5)` $\xrightarrow{\text{GAP } [2,3,4]}$ `(2, 512)` $\xrightarrow{\text{Linear(512,3)}}$ `(2, 3)`.

2. **`loader.py:62` `IndexError` Reproduction:**
   - For $T = 24$ decoded frames and target $N = 50$ ($T/N = 0.48 < 0.5$): last 3 buggy indices are `[23, 23, 24]` $\implies$ `frames[24]` raises **`IndexError`**!
   - Also hits banker's rounding at exact half-integer $T = 50, N = 100$ (`round(49.5) = 50`).
   - Safe `linspace`: last 3 indices for $T=24, N=50$ are `[22, 23, 23]` (max `23 = T - 1`).

3. **Concrete `OrthogonalRegularizer` Discrepancy ($B = 2, F = 2, \lambda_{\mathrm{orth}} = 0.001$):**
   Take two **exact orthogonal rotations**: $\mathbf{T}_0 = \mathbf{I}_2$ and $\mathbf{T}_1 = \begin{bmatrix}0 & -1 \\ 1 & 0\end{bmatrix}$ ($\theta = \pi/2$).
   - **Correct batched `matmul`:** $\mathbf{T}_0\mathbf{T}_0^\top = \mathbf{I}_2$, $\mathbf{T}_1\mathbf{T}_1^\top = \mathbf{I}_2 \implies \mathcal{R}_{\mathrm{orth}} = \mathbf{0.000000}$.
   - **Buggy `tensordot(..., axes=(2,2))` reshaped to `(4, 2, 2)`:** produces 4 blocks:
     $$\text{blk}_0 = \begin{bmatrix}1&0\\0&1\end{bmatrix},\quad \text{blk}_1 = \begin{bmatrix}0&1\\-1&0\end{bmatrix},\quad \text{blk}_2 = \begin{bmatrix}0&-1\\1&0\end{bmatrix},\quad \text{blk}_3 = \begin{bmatrix}1&0\\0&1\end{bmatrix}.$$
     Each cross-batch block contributes $\|(0-1)^2 + (1-0)^2 + (-1-0)^2 + (0-1)^2\| = 4$, giving total spurious penalty $0.001 \times (0 + 4 + 4 + 0) = \mathbf{0.008000}$ — **purely from comparing two unrelated samples!**

4. **Unit-Cube Least Squares under Pure Translation $\mathbf{t} = (0.1, -0.05, 0.2)^\top$:**
   Fit the 8 unit-cube corners $\{0, 1\}^3$ to their shifted counterparts:
   - **Buggy $3\times 3$ linear fit:** $\operatorname{diag}(\mathbf{W}_{\text{lin}}) = [1.05, 0.975, 1.1]$, **$\mathrm{RSS} = 0.105000$** (distorts scale to absorb missing translation!).
   - **Fixed $4\times 3$ homogeneous affine fit:** recovers $\mathbf{M} = \mathbf{I}_3$, $\mathbf{t} = [0.1, -0.05, 0.2]$, **$\mathrm{RSS} = 3.533 \times 10^{-31}$** (machine precision).

---

## `27.4` Guided Capstones (Self-Contained Briefs)

> **`[MISSING BRIEF — SELF-CONTAINED]`** Neither `MPHY0030/cw/` nor `MPHY0041/cw/` contains an upstream coursework specification or training script (instructions were hosted externally on UCL Moodle). Both self-contained briefs below are authored strictly from the verified files on disk (`E-P1-08`, `E-P1-09`).

### `27.4.1` Capstone A — 3D TRUS Prostate Segmentation (`MPHY0030/cw/`, `E-P1-08`)

**Verified repository assets (read-only header inspection):**
- `cw/data/case001_trus.zip` (`3,127,282 B`): single volume `case001_trus.gipl` (`5,473,310 B` uncompressed).
- `cw/data/image_train00.npy`: dtype `<i2` (signed 16-bit int), shape **`(32, 128, 128)`** (`(D, H, W)`), range **`[-970, 10099]`**, mean **`258.770`**, `3,328` unique values.
- `cw/data/label_train00.npy`: dtype `|i1` (signed 8-bit int), shape **`(32, 128, 128)`**, binary `{0, 1}`, **`18,050 / 524,288 = 3.4428%`** foreground voxels.

**Clinical & engineering specification:**
1. **Preprocessing:** Because the sample volume spans `[-970, 10099]` (uncalibrated/rescaled ultrasound/phantom range), apply per-volume robust percentile clipping (`[p1, p99]`) followed by z-score normalization (or min-max `[0, 1]`) in `float32`. For multi-case GIPL volumes, verify spacing with `SimpleITK` and reverse `(sx, sy, sz)` to `(sz, sy, sx)` before metric computation.
2. **Baseline model & loss:** 3-level or 4-level 3D residual U-Net (`init_n_feat=16` or `32`, `InstanceNorm3d` or `BatchNorm3d`) trained with compound `DiceCE` loss. Given $\pi_+ = 0.034428$, the inverse-prevalence BCE positive weight is $w_+ = (1 - \pi_+)/\pi_+ = \mathbf{28.0464}$.
3. **Validation & ablation protocol:** Deterministic **patient-level** $k$-fold or holdout split; mild 3D augmentations (random horizontal flip along $W$, small in-plane rotation, multiplicative speckle noise — avoid flipping anatomy inconsistently with directional probe artifacts).
4. **Evaluation rubric (mandatory metrics):** Mean $\pm$ std **foreground-only** hard `DSC`, `IoU`, physical-mm $\mathrm{HD}_{95}$ (using GIPL/NIfTI spacing), plus a **worst-case** quartile failure analysis (apex/base slice drop-off).

---

### `27.4.2` Capstone B — 13-Organ Abdominal CT Segmentation (`MPHY0041/cw/`, `E-P1-09`)

**Verified repository assets:**
- `cw/data.py`: fetches `ucl-candi/datasets_deepreg_demo/archive/abdct.zip`, splits **`0.75 / 0.10 / 0.15`** (`train / val / test`), and converts integer labels `range(1, 14)` (13 organs; label `0` is implicit background) into 4D one-hot `int8` NIfTI volumes `(X, Y, Z, 13)` preserving `img.affine`.
- **Bugs fixed (`E-P2-06`, `E-P2-10`):**
  1. `cw/data.py:7` imports `tensorflow.keras.utils.get_file` even though `cw/env.md` omits `tensorflow` from `mphy0041cw2-pt` — replace with pure-stdlib `urllib.request.urlretrieve` so data prep works in *both* PyTorch and TF environments.
  2. `cw/data.py:25–28` uses `is not` on `int` (`SyntaxWarning` in Python 3.8+) — replace with `!=`.
  3. `cw/data.py:25–27` converts an unsorted `set` to `list`, producing non-reproducible splits — replace with `sorted(...)` and a fixed-seed shuffle.

**Clinical & engineering specification:**
1. **Target representation:** Reconstruct **14-channel** mutually exclusive labels (channel `0` = background $= 1 - \sum_{c=1}^{13} y_c$, channels `1..13` = organs). **Storage insight:** storing `(512, 512, 120)` as `uint8` class indices takes only `30.00 MiB`, vs. `390.00 MiB` for 13-ch `int8` one-hot and `1,680.00 MiB` for 14-ch `float32` logits/probabilities — convert to one-hot on-the-fly inside the loss function on GPU!
2. **Preprocessing:** Canonicalize to `RAS`, clip soft-tissue CT window (e.g., `[-175, 250] HU` or `[-200, 300] HU` $\to$ `[0, 1]`), resample anisotropically (`bilinear` for CT, `nearest` for integer labels), and train with balanced multi-organ patch crops (`RandCropByPosNegLabeld` or class-balanced organ sampling).
3. **Loss & inference:** 14-class `softmax` + compound **`DiceCE`** (`w_Dice = 1, w_CE = 1`), validated with `sliding_window_inference` on full CT volumes.
4. **Evaluation rubric:** Report (i) **per-organ** `DSC` and physical-mm $\mathrm{HD}_{95}$ across all 13 organs (especially small organs like gallbladder/adrenals vs. large liver), (ii) **macro Dice** (excluding organs absent in both GT and prediction — never silently zero-filling `NaN`s!), and (iii) **micro (pooled) Dice** to reveal size dominance.

---

### Worked Example `27.4` — TRUS Imbalance Weight & Macro vs. Micro Abdominal CT Dice

1. **TRUS `label_train00.npy` (`(32, 128, 128)`):**
   - Total voxels $= 32 \times 128 \times 128 = 524{,}288$.
   - Positive voxels $= 18{,}050$ ($\pi_+ = 0.034428$, i.e. $3.4428\%$).
   - Negative voxels $= 524{,}288 - 18{,}050 = 506{,}238$.
   - Inverse-prevalence BCE positive weight: $w_+ = 506{,}238 / 18{,}050 = \mathbf{28.0464}$.

2. **4-Organ Synthetic Abdominal CT Aggregation (Missing Organ Handling):**

   | Organ | $\mathrm{TP}$ | $\mathrm{FP}$ | $\mathrm{FN}$ | Per-Organ $\mathrm{DSC}$ |
   |---|---:|---:|---:|---:|
   | Liver | `1000` | `100` | `100` | `0.909091` |
   | Spleen | `200` | `20` | `20` | `0.909091` |
   | Gallbladder | `10` | `5` | `5` | `0.666667` |
   | Missing Organ | `0` | `0` | `0` | `NaN` ($0/0$) |

   - **Macro Dice (present organs only, $n=3$):** $(0.909091 + 0.909091 + 0.666667)/3 = \mathbf{0.828283}$.
   - **Macro Dice (erroneously zero-filling missing organ, $n=4$):** $\mathbf{0.621212}$ (artificially drops by $0.207$!).
   - **Micro Dice (pooled across all voxels):** $\frac{2(1210)}{2(1210) + 125 + 125} = \frac{2420}{2670} = \mathbf{0.906367}$ — almost identical to the liver score, completely hiding poor gallbladder accuracy (`0.667`)!

---

## `27.Q` Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! — Top Exam & Implementation Pitfalls in `M27`**
> 1. **DCGAN `[0, 1]` vs. `[-1, 1]` mismatch (`E-P0-40`):** Pairing a `tanh` generator (`[-1, 1]`) with `[0, 1]` real frames gives the discriminator a trivial sign boundary and attenuates generator gradients by **$25\times$** near white tissue (`0.98`). Always match ranges (`2*x - 1`).
> 2. **Background included in `DiceMetric`:** Including background in a binary metric turns an organ collapse ($\mathrm{DSC}_{\text{FG}} = 0.016$) into a misleading $0.495$ mean Dice (`0.505` loss). Always exclude background in evaluation metrics.
> 3. **PointNet `tensordot` cross-batch bug (`E-P0-42`):** `ops.tensordot(x, x, axes=(2, 2))` creates a `(B, F, B, F)` tensor mixing unrelated patients, giving non-zero penalty (`0.008`) even for exact orthogonal rotations! Always use `ops.matmul(x, ops.transpose(x, (0, 2, 1)))`.
> 4. **Linear interpolation on label masks:** Interpolating integer masks with `bilinear` invents fake organ IDs between existing labels. Always use `nearest` for masks.
> 5. **Frame-level / trial-level data leakage:** Splitting fetal US *frames* or JIGSAWS *trials* randomly leaks patient/surgeon identity across train and test. Always split by **subject / surgeon (LOUO)**.
> 6. **Shadowed functions & dropped variables (`E-P0-41`):** Never name a boolean parameter `batch_norm` inside a module that defines `def batch_norm(...)`, and always verify `len(var_list)` matches expected trainable tensors!
> 7. **HDF5 + `num_workers > 0`:** Open `h5py.File` lazily per worker, not inside `Dataset.__init__`.
> 8. **Module pickling & destructive cleanup:** Save `state_dict()` + load with `weights_only=True`, and never `shutil.rmtree(root_dir)` when `root_dir` stores `best_metric_model.pth` (`E-P2-07`).

### End-of-Chapter Questions & Fully Worked Solutions

**Q1. (HU Windowing)** A soft-tissue CT window is set to $[-100, +200]\text{ HU}$ ($W_L = 50, W_W = 300$) and mapped linearly to $[0, 1]$. Compute the normalized intensities for air ($-1000$), liver ($+50$), and cortical bone ($+1200$).
- **Answer:** Using $x = \operatorname{clip}((I + 100)/300, 0, 1)$: air $\to \operatorname{clip}(-900/300, 0, 1) = \mathbf{0.0}$; liver $\to 150/300 = \mathbf{0.500000}$; bone $\to \operatorname{clip}(1300/300, 0, 1) = \mathbf{1.0}$.

**Q2. (Soft Dice Gradient Sign & Symmetry)** Prove that for binary Soft Dice loss $\mathcal{L}_{\mathrm{Dice}} = 1 - 2I/S$ with $I = \sum y_i \hat{y}_i$ and $S = \sum y_i + \sum \hat{y}_i + \varepsilon$, (a) all foreground voxels receive the exact same gradient regardless of their own probability $\hat{y}_i$, and (b) all background voxels receive the exact same positive gradient.
- **Answer:** From §27.0.4, $\partial \mathcal{L}_{\mathrm{Dice}}/\partial \hat{y}_j = -2(y_j S - I)/S^2$. Because $I$ and $S$ are global sums over the entire volume, the right-hand side depends on $j$ *only* through $y_j \in \{0, 1\}$:
  - When $y_j = 1$: $-2(S - I)/S^2 < 0$ (identical for every foreground voxel, since $S > I$).
  - When $y_j = 0$: $+2I/S^2 \ge 0$ (identical for every background voxel).
  *(By contrast, BCE's logit gradient $(\hat{y}_j - y_j)/V$ scales individually with each voxel's error!)*

**Q3. (`DSC`–`IoU` Conversion)** A prostate segmentation achieves $\mathrm{DSC} = 0.857143$ ($6/7$). Derive the exact corresponding $\mathrm{IoU}$.
- **Answer:** Substitute $\mathrm{DSC} = 6/7$ into $\mathrm{IoU} = \mathrm{DSC}/(2 - \mathrm{DSC})$:
  $$\mathrm{IoU} = \frac{6/7}{14/7 - 6/7} = \frac{6}{8} = \mathbf{0.750000}.$$

**Q4. (3D Receptive Field & Parameter Efficiency)** Compare the receptive field and parameter count (ignoring biases) of (a) three stacked `3×3×3` `Conv3d` layers ($C_{\text{in}} = C_{\text{out}} = 32$, stride 1) versus (b) one `7×7×7` `Conv3d` layer.
- **Answer:** Three `3×3×3` layers reach $\mathrm{RF} = 1 + 2 + 2 + 2 = \mathbf{7^3}$ — identical to a single `7×7×7` kernel. Parameters:
  - Three `3×3×3`: $3 \times 32 \times 32 \times 27 = \mathbf{82{,}944}$.
  - One `7×7×7`: $32 \times 32 \times 343 = \mathbf{351{,}232}$ (**$4.23\times$ more parameters** and lacks two intermediate nonlinearities!).

**Q5. (Anisotropic Label Interpolation)** Why does `Spacingd(mode=("bilinear", "nearest"))` use different modes for `image` and `label` in `Task09_Spleen` (and multi-organ CT)?
- **Answer:** Continuous CT attenuation varies smoothly in space, so bilinear/trilinear interpolation preserves anatomy without staircase aliasing. Label masks encode *nominal categorical IDs* (e.g., `0=bg, 1=spleen, 2=right kidney, 3=left kidney`). Linearly averaging `1` and `3` yields `2` — fabricating a false organ class at the interface! `nearest` guarantees output labels remain strictly in the original integer set.

**Q6. (PT `VGGNet` Receptive Field)** Compute the theoretical receptive field (in pixels) of the final `Conv2d` layer in `MPHY0041` `VGGNet` (`[64,-64,128,-128,256,256,-256,512,512,512]`, `k=3`, `MaxPool2d(2)` after negative entries) prior to Global Average Pooling.
- **Answer:** Apply $\mathrm{RF}_l = \mathrm{RF}_{l-1} + 2j_{l-1}$ (doubling $j$ on each negative entry):
  1. $1 + 2(1) = 3$ ($j=1$)
  2. $3 + 2(1) = 5$, pool $\to j=2$
  3. $5 + 2(2) = 9$ ($j=2$)
  4. $9 + 2(2) = 13$, pool $\to j=4$
  5. $13 + 2(4) = 21$ ($j=4$)
  6. $21 + 2(4) = 29$ ($j=4$)
  7. $29 + 2(4) = 37$, pool $\to j=8$
  8. $37 + 2(8) = 53$ ($j=8$)
  9. $53 + 2(8) = 69$ ($j=8$)
  10. $69 + 2(8) = \mathbf{85 \times 85\text{ px}}$ (output stride $j = 8$).

**Q7. (13-Organ One-Hot Storage Budget)** An abdominal CT volume has shape $(512, 512, 120)$. Compute its memory footprint as (a) `uint8` class-index mask, (b) 13-channel `int8` one-hot (`MPHY0041/cw/data.py`), and (c) 14-channel `float32` softmax probability tensor.
- **Answer:** Voxel count $V = 512 \times 512 \times 120 = 31{,}457{,}280 = 30.00\text{ MiB}$ (at 1 B/voxel).
  - (a) `uint8` indices: **`30.00 MiB`**.
  - (b) 13-ch `int8` one-hot: $13 \times 30 = \mathbf{390.00\text{ MiB}}$.
  - (c) 14-ch `float32` probabilities: $14 \times 4 \times 30 = \mathbf{1{,}680.00\text{ MiB}}$ (**$1.64\text{ GiB}$** per single full-resolution volume!).

**Q8. (DCGAN `tanh` Support Diagnosis)** If you accidentally train a `tanh` DCGAN generator on `[0, 1]` real ultrasound frames, explain mathematically (a) why the discriminator reaches near-zero loss instantly, and (b) what happens to $\tanh'(u)$ at $G(\mathbf{z}) = 0.98$.
- **Answer:** (a) Any negative generated pixel $x < 0$ has $p_{\text{data}}(x) = 0$, so the optimal discriminator assigns $D^*(x) = 0$ purely from pixel sign, collapsing overlap between real and fake distributions. (b) At $\tanh(u) = 0.98$, $u = \operatorname{arctanh}(0.98) \approx 2.2976$ and $\tanh'(u) = 1 - 0.98^2 = \mathbf{0.0396}$ ($25.25\times$ smaller than at $u = 0$), starving the generator of gradient signal.

**Q9. (PointNet `BatchNormalization(momentum=0.0)`)** Describe what happens at inference time when `MPHY0043/tutorials/pointset/networks.py` sets `momentum=0.0` in Keras `BatchNormalization`.
- **Answer:** In Keras, running statistics update via $\hat{\mu} \leftarrow m\,\hat{\mu} + (1 - m)\,\mu_{\text{batch}}$. With $m = 0.0$, $\hat{\mu} = \mu_{\text{last\_batch}}$ and $\hat{\sigma}^2 = \sigma^2_{\text{last\_batch}}$ — every prior epoch's statistics are discarded! If the final batch is small or class-skewed, test accuracy degrades severely.

**Q10. (JIGSAWS Validation Protocol)** Why is `random_split` across video trials invalid for claiming generalizable surgical skill assessment on JIGSAWS, and what split protocol should replace it?
- **Answer:** JIGSAWS records multiple trials (and two stereo camera views `capture1`/`capture2`) from the same small set of surgeons. Random trial splitting puts the same surgeon (and potentially the opposite stereo view of the exact same trial!) in both train and test, letting the 3D CNN memorize surgeon attire, lighting, or background rather than surgical skill. Replace with **Leave-One-User-Out (LOUO)** cross-validation grouping both stereo views strictly with their surgeon.

---

## Companion Labs (`L35`, `L36`, `L37`)

> **Environment Note:** Third-party deep learning libraries (`torch==2.7`, `tensorflow==2.16` / `2.17`, `keras 3`, `monai`, `h5py`, `nibabel`, `SimpleITK`, `av`, `matplotlib`) are **not installed** in the offline verification VM. All solution scripts below are syntax-verified via `ast.parse` and `py_compile`; third-party framework execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**. Pure-Python shape, metric, and bug-regression assertions are runnable standalone with Python 3 stdlib / NumPy.

---

### Companion Lab `L35` — Fetal US Classification, DCGAN & 3D PROMISE12 Segmentation (PT + TF 2.x)

- **Primary Sources:** `MPHY0041/tutorials/{classification,segmentation,synthesis}/`
- **Target Stack:** Python 3.12 (`torch==2.7.1`, `tensorflow==2.16.1`, `h5py`, `numpy`, `matplotlib`)
- **Errata Resolved:** `E-P0-40` (DCGAN `[-1,1]` real scaling, batch-0 skip, `(80,60)` tile reshape), `E-P0-41` (TF `use_bn` shadowing, `add_variable` indent, dynamic `tf.shape`, trailing partial batch, PT `shuffle=False`/`eval()`/`no_grad()`/`state_dict`), `E-P1-06` (`/255.0`, `output_signature`, `.keras` extension, `keras.Input`).

#### Step-by-Step Milestones
1. **Milestone 1 — Fetal US 4-Class Classification (`VGGNet` PT & ResNet TF 2.x):**
   - Implement lazy worker-safe `h5py` loading with `/ 255.0` intensity normalization in PyTorch.
   - Expected batch shapes: PT `(B=8, 1, H, W)` $\to$ logits `(8, 4)`; TF `(B=32, H, W, 1)` $\to$ probabilities `(32, 4)` (or logits with `from_logits=True`).
   - *Hint:* Replace `output_types`/`output_shapes` in `tf.data.Dataset.from_generator` with `output_signature=(tf.TensorSpec(...), tf.TensorSpec(...))`, and save as `saved_model_tf.keras`.
2. **Milestone 2 — Fixed Ultrasound DCGAN (`80×60`):**
   - Implement `FixedH5FrameIterator` that slices batch `0` first, increments *after* slicing, and scales real frames to **`[-1, 1]`** matching `tanh`.
   - Fix tile visualization using `(rows, cols, H, W)` $\to$ `transpose(0, 2, 1, 3)` $\to$ `reshape(rows*H, cols*W)` so `(80, 60)` frames never flip to `(60, 80)`.
   - *Expected check:* `real.min() >= -1.0`, `real.max() <= 1.0`, tile grid for 64 frames of `(80, 60)` has shape `(640, 480)`.
3. **Milestone 3 — PROMISE12 3D Prostate MRI Segmentation (PT 3D U-Net + Low-Level TF 2.x 3D ResUNet):**
   - Verify PT `(B, 1, D, H, W)` input/output shapes (`(4, 1, 32, 64, 64)` after `[::2, ::2, ::2]`).
   - In TF 2.x low-level ResUNet: rename `batch_norm` boolean parameter to `use_bn`, unindent `var_list.append(...)` so **all 26 weight tensors** are tracked, pass dynamic `tf.shape(skip_layers[k])` to `conv3d_transpose`, and iterate over `math.ceil(n / B)` minibatches so zero volumes are dropped!
   - *Hint:* In PT evaluation, set `shuffle=False`, `model.eval()`, `with torch.no_grad():`, and save `model.state_dict()`.

#### `L35` Verification & `SOLUTIONS` Check `[RUNTIME UNVERIFIED — offline VM]`

```python
"""L35 Reference Solutions & Fixes — MPHY0041 (PT 2.7 + TF 2.16 / Keras 3).

Fixes: E-P0-40, E-P0-41, E-P1-06.
Runtime execution against torch/tensorflow/h5py: [RUNTIME UNVERIFIED — offline VM].
"""

import math
import os
import random
from typing import Iterator, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Milestone 2: Fixed DCGAN H5 Iterator (E-P0-40) + Tile Grid Formatter
# ---------------------------------------------------------------------------
class FixedH5FrameIterator:
    """Iterates ALL complete batches starting at batch 0, scaling frames to [-1, 1]."""

    def __init__(self, filename: str, batch_size: int, eps: float = 1e-6) -> None:
        import h5py

        self.filename = filename
        self.h5_file = h5py.File(filename, "r")
        self.num_frames = len(self.h5_file)
        self.batch_size = batch_size
        self.eps = eps
        self.num_batches = self.num_frames // self.batch_size
        self.frame_ids = list(range(self.num_frames))
        self.batch_idx = 0

    def __iter__(self) -> "FixedH5FrameIterator":
        self.batch_idx = 0
        random.shuffle(self.frame_ids)
        return self

    def __next__(self) -> np.ndarray:
        if self.batch_idx >= self.num_batches:
            raise StopIteration
        start = self.batch_idx * self.batch_size
        end = start + self.batch_size
        self.batch_idx += 1  # Increment AFTER slicing so batch 0 is never skipped (E-P0-40)
        batch_ids = self.frame_ids[start:end]
        frames = np.stack(
            [self.h5_file[f"/frame{idx:06d}"][()] for idx in batch_ids],
            axis=0,
        ).astype(np.float32)
        denom = np.maximum(frames.max(axis=(1, 2), keepdims=True), self.eps)
        return 2.0 * (frames / denom) - 1.0  # Match Generator tanh range [-1, 1] (E-P0-40)

    def close(self) -> None:
        self.h5_file.close()


def tile_images_grid(images: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Tile (N, H, W) images into (rows*H, cols*W) without transposing H and W (E-P0-40)."""
    assert images.ndim == 3, f"Expected (N, H, W), got {images.shape}"
    n, h, w = images.shape
    assert n == rows * cols, f"Cannot tile {n} images into {rows}x{cols}"
    return images.reshape(rows, cols, h, w).transpose(0, 2, 1, 3).reshape(rows * h, cols * w)


# ---------------------------------------------------------------------------
# Milestone 1: Fixed PyTorch Fetal US Dataset & Training Helpers (E-P1-06)
# ---------------------------------------------------------------------------
def make_fetal_pt_dataset_class():
    """Return worker-safe PyTorch HDF5 Dataset normalized to [0, 1]."""
    import h5py
    import torch

    class FetalH5Dataset(torch.utils.data.Dataset):
        def __init__(self, file_path: str) -> None:
            self.file_path = file_path
            self._h5 = None  # Lazy open per worker avoids fork-safety corruption
            with h5py.File(file_path, "r") as fh:
                self.num_subjects = int(fh["/num_subjects"][0][0])
                self.num_frames = [
                    int(fh[f"/subject{idx:06d}_num_frames"][0][0])
                    for idx in range(self.num_subjects)
                ]

        def __len__(self) -> int:
            return self.num_subjects

        def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
            if self._h5 is None:
                self._h5 = h5py.File(self.file_path, "r")
            idx_frame = random.randint(0, self.num_frames[index] - 1)
            raw = self._h5[f"/subject{index:06d}_frame{idx_frame:08d}"][()].astype(np.float32)
            frame = torch.from_numpy(raw / 255.0).unsqueeze(0)  # Normalize to [0, 1] (E-P1-06)
            label_val = int(self._h5[f"/subject{index:06d}_label{idx_frame:08d}"][0][0])
            return frame, torch.tensor(label_val, dtype=torch.int64)

    return FetalH5Dataset


def build_tf_fetal_dataset(filename: str, frame_size: List[int], batch_size: int = 32):
    """Build TF 2.16 Dataset using output_signature (replaces output_types/shapes, E-P1-06)."""
    import h5py
    import tensorflow as tf

    h5_file = h5py.File(filename, "r")
    num_subjects = int(h5_file["/num_subjects"][0][0])

    def gen() -> Iterator[Tuple[np.ndarray, np.int32]]:
        for sbj in range(num_subjects):
            n_frm = int(h5_file[f"/subject{sbj:06d}_num_frames"][0][0])
            idx_frm = random.randrange(n_frm)
            frame = h5_file[f"/subject{sbj:06d}_frame{idx_frm:08d}"][()].astype(np.float32).T / 255.0
            label = np.int32(h5_file[f"/subject{sbj:06d}_label{idx_frm:08d}"][0][0])
            yield np.expand_dims(frame, axis=-1), label

    sig = (
        tf.TensorSpec(shape=(frame_size[0], frame_size[1], 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    return ds.shuffle(buffer_size=1024).batch(batch_size)


def build_tf_dcgan_models(noise_dim: int = 100):
    """Keras 3 DCGAN using explicit Input() layers (no layer input_shape= warning, E-P1-06)."""
    import keras
    from keras import layers

    gen = keras.Sequential(
        [
            layers.Input(shape=(noise_dim,)),
            layers.Dense(20 * 15 * 256, use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Reshape((20, 15, 256)),
            layers.Conv2DTranspose(128, 5, strides=1, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Conv2DTranspose(1, 5, strides=2, padding="same", use_bias=False, activation="tanh"),
        ],
        name="dcgan_generator",
    )
    disc = keras.Sequential(
        [
            layers.Input(shape=(80, 60, 1)),
            layers.Conv2D(64, 5, strides=2, padding="same"),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            layers.Conv2D(128, 5, strides=2, padding="same"),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            layers.Flatten(),
            layers.Dense(1),  # Raw logits for BinaryCrossentropy(from_logits=True)
        ],
        name="dcgan_discriminator",
    )
    return gen, disc  # Save via gen.save("saved_generator_tf.keras")


# ---------------------------------------------------------------------------
# Milestone 3: Fixed Low-Level TF 2.x 3D ResUNet Primitives (E-P0-41)
# ---------------------------------------------------------------------------
def apply_batch_norm_placeholder(inputs, is_training: bool = True, decay: float = 0.999):
    """Separate helper name so conv3d/resnet_block/deconv3d never shadow it (E-P0-41)."""
    return inputs  # Insert tf.keras.layers.BatchNormalization or manual EMA moments


def tf_add_variable_fixed(var_shape, var_list: list, var_name=None, initialiser=None):
    """Always append trainable variables whether named or unnamed (E-P0-41)."""
    import tensorflow as tf

    if initialiser is None:
        initialiser = tf.initializers.glorot_normal()
    if var_name is None:
        var_name = f"var{len(var_list)}"
    var_list.append(tf.Variable(initialiser(var_shape), name=var_name, trainable=True))
    return var_list


def tf_conv3d_fixed(inputs, filters, downsample: bool = False, activation: bool = True, use_bn: bool = False, is_training: bool = True):
    """Uses use_bn (never shadows batch_norm function, E-P0-41)."""
    import tensorflow as tf

    strides = [1, 2, 2, 2, 1] if downsample else [1, 1, 1, 1, 1]
    y = tf.nn.conv3d(inputs, filters, strides=strides, padding="SAME")
    if use_bn:
        y = apply_batch_norm_placeholder(y, is_training=is_training)
    if activation:
        y = tf.nn.relu(y)
    return y


def tf_deconv3d_dynamic(inputs, filters, target_tensor, use_bn: bool = False, is_training: bool = True):
    """Uses dynamic tf.shape(target_tensor) to handle trailing partial batches (E-P0-41)."""
    import tensorflow as tf

    y = tf.nn.conv3d_transpose(
        inputs, filters, output_shape=tf.shape(target_tensor), strides=[1, 2, 2, 2, 1], padding="SAME"
    )
    if use_bn:
        y = apply_batch_norm_placeholder(y, is_training=is_training)
    return tf.nn.relu(y)


def iter_epoch_minibatches(n_samples: int, batch_size: int, seed: int = 0) -> List[List[int]]:
    """Yield ceil(n/B) batches so zero PROMISE12 volumes are dropped (E-P0-41)."""
    rng = random.Random(seed)
    indices = list(range(n_samples))
    rng.shuffle(indices)
    return [indices[i : i + batch_size] for i in range(0, n_samples, batch_size)]


def pt_save_state_dict(model, path: str) -> None:
    """Save weights safely without pickling module classes (E-P0-41)."""
    import torch

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def run_l35_shape_checks() -> None:
    """Pure-NumPy sanity checks for L35 fixes (no GPU/DL runtime required)."""
    dummy = np.zeros((64, 80, 60), dtype=np.float32)
    grid = tile_images_grid(dummy, rows=8, cols=8)
    assert grid.shape == (640, 480), f"Unexpected tile shape {grid.shape}"
    batches = iter_epoch_minibatches(50, batch_size=4, seed=42)
    assert len(batches) == math.ceil(50 / 4) == 13
    assert sorted(idx for b in batches for idx in b) == list(range(50))
    print("L35 shape & batch-coverage checks passed.")
```

---

### Companion Lab `L36` — MONAI 3D Spleen CT, JIGSAWS 3D CNN & Keras 3 PointNet

- **Primary Sources:** `MPHY0043/tutorials/{segmentation,gesture,pointset}/`
- **Target Stack:** Python 3.11 (`monai`, `torch`, `av`, `tensorflow==2.17.0`, `keras 3`, `numpy`, `matplotlib`)
- **Errata Resolved:** `E-P0-42` (PointNet `ops.matmul` batched `OrthogonalRegularizer` + `get_config()`, `BatchNormalization(momentum=0.99)`, homogeneous $4\times 3$ `random_affine_transform`, `gesture/loader.py` `raise ValueError`, sorted IDs, `[C,D,H,W]` transpose, safe `linspace` indices), `E-P2-07` (device auto-detect, dynamic max-area slice, safe checkpoint dir), `E-P2-10` (deterministic sorting).

#### Step-by-Step Milestones
1. **Milestone 1 — MONAI `Task09_Spleen` 3D CT Pipeline:**
   - Apply `ScaleIntensityRanged(-57, 164 -> 0, 1, clip=True)` $\to$ `CropForegroundd` $\to$ `Orientationd("RAS")` $\to$ `Spacingd((1.5, 1.5, 2.0), mode=("bilinear", "nearest"))` $\to$ `RandCropByPosNegLabeld((96,96,96), pos=1, neg=1, num_samples=4)`.
   - Train 3D residual `UNet(channels=(16,32,64,128,256))` with `DiceLoss(to_onehot_y=True, softmax=True)` and evaluate with `DiceMetric(include_background=False)` + `sliding_window_inference((160,160,160))`.
   - *Fix (`E-P2-07`):* Auto-select device, plot the largest-area spleen slice instead of `[:, :, 80]`, and save checkpoints in a persistent directory (`./checkpoints`).
2. **Milestone 2 — JIGSAWS Surgical Skill 3D CNN (`N`/`I`/`E`):**
   - Decode `.avi` clips via PyAV with safe `linspace` frame sampling (no `IndexError` when $T/N < 0.5$!) and exact `[C, D, H, W]` transpose (`[3, 0, 1, 2]`).
   - Group trials by **surgeon ID (LOUO)** so stereo views and surgeon identity never leak across train/val/test.
   - Expected shape: `(B=2, C=3, D=50, H=60, W=80)` $\to$ bottleneck `(2, 512, 3, 3, 5)` $\to$ logits `(2, 3)`.
3. **Milestone 3 — Prostate Motion Keras 3 PointNet:**
   - Pull `nodes_train.npy`, `nodes_test.npy`, `tris.npy` from `MPHY0030` SMM data.
   - Replace buggy `ops.tensordot` with batched `ops.matmul(x, ops.transpose(x, (0, 2, 1)))` (`xxt.shape == (B, F, F)`!), restore `BatchNormalization(momentum=0.99)`, and upgrade `random_affine_transform` to $4\times 3$ homogeneous least squares.
   - *Expected check:* `OrthogonalRegularizer` returns exact `0.0` on a batch of orthogonal rotation matrices!

#### `L36` Verification & `SOLUTIONS` Check `[RUNTIME UNVERIFIED — offline VM]`

```python
"""L36 Reference Solutions & Fixes — MPHY0043 (MONAI + PyTorch + Keras 3 / TF 2.17).

Fixes: E-P0-42, E-P2-07, E-P2-10.
Runtime execution against monai/torch/av/tensorflow/keras: [RUNTIME UNVERIFIED — offline VM].
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Milestone 1 Helpers: Device Auto-Detect, Max-Area Slice & Safe Checkpoints (E-P2-07)
# ---------------------------------------------------------------------------
def select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def best_axial_slice(label_vol: np.ndarray) -> int:
    """Return Z-index with maximum foreground area (replaces hardcoded [:,:,80], E-P2-07)."""
    assert label_vol.ndim == 3, f"Expected (X, Y, Z), got {label_vol.shape}"
    areas = (label_vol > 0).sum(axis=(0, 1))
    return int(np.argmax(areas)) if areas.max() > 0 else label_vol.shape[2] // 2


# ---------------------------------------------------------------------------
# Milestone 2: Fixed JIGSAWS Video Loader (E-P0-42, E-P2-10)
# ---------------------------------------------------------------------------
def safe_frame_indices(total_num_frames: int, num_frames: Optional[int]) -> np.ndarray:
    """Uniform frame indices guaranteed in [0, total_num_frames - 1] (fixes loader.py:62)."""
    if total_num_frames <= 0:
        raise ValueError(f"Video has no decodable frames: total_num_frames={total_num_frames}")
    if num_frames is None:
        return np.arange(total_num_frames, dtype=int)
    if num_frames < 0:
        count = min(-num_frames, total_num_frames)
        return np.arange(count, dtype=int)
    return np.linspace(0, total_num_frames - 1, num_frames).round().astype(int)


class FixedVideoDataset:
    """JIGSAWS video-only dataset returning [C, D, H, W] float32 clips in [0, 1]."""

    SKILL_DICT: Dict[str, int] = {"N": 0, "I": 1, "E": 2}

    def __init__(
        self,
        video_dir: str,
        num_frames: int = 50,
        frame_size: Tuple[int, int] = (80, 60),
        capture_type: int = 1,
        meta_file: Optional[str] = None,
    ) -> None:
        self.num_frames = num_frames
        self.frame_size = frame_size
        filenames = sorted(f for f in os.listdir(video_dir) if f.endswith(".avi"))
        self.ids: List[str] = sorted({f.split("_")[-2] for f in filenames})  # Deterministic (E-P2-10)
        self.labels: Dict[str, int] = {}
        if meta_file is not None:
            with open(meta_file, "r", encoding="utf-8") as fid:
                self.labels = {
                    line.split("\t")[0].split("_")[-1]: self.SKILL_DICT[line.split("\t")[2]]
                    for line in fid
                    if len(line.strip()) > 2
                }
            if set(self.ids) != set(self.labels.keys()):
                raise ValueError("Inconsistent video and meta files.")  # Fixed (E-P0-42)
        tag = {0: "_capture", 1: "_capture1", 2: "_capture2"}[capture_type]
        self.video_filenames = {
            vid: [os.path.join(video_dir, fn) for fn in filenames if f"{vid}{tag}" in fn]
            for vid in self.ids
        }

    def __len__(self) -> int:
        return len(self.ids)

    def _read_video(self, filename: str) -> np.ndarray:
        import av

        with av.open(filename, mode="r") as container:
            frames = list(container.decode(video=0))
        indices = safe_frame_indices(len(frames), self.num_frames)
        images = [frames[i].to_image().resize(self.frame_size) for i in indices]
        return np.stack([np.asarray(im) for im in images], axis=0)  # (D, H, W, C)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        vid = self.ids[idx]
        clip = np.concatenate([self._read_video(fn) for fn in self.video_filenames[vid]], axis=3)
        # True [C, D, H, W] layout (fixes [3, 0, 2, 1] swap at loader.py:44)
        return np.transpose(clip, (3, 0, 1, 2)).astype(np.float32) / 255.0, self.labels[vid]


# ---------------------------------------------------------------------------
# Milestone 3: Fixed Keras 3 PointNet Regularizer, BN & Affine Aug (E-P0-42)
# ---------------------------------------------------------------------------
def build_fixed_orthogonal_regularizer_class():
    """Batched OrthogonalRegularizer with get_config() for Keras 3 (E-P0-42)."""
    import keras
    from keras import ops

    @keras.saving.register_keras_serializable(package="m27")
    class OrthogonalRegularizer(keras.regularizers.Regularizer):
        def __init__(self, num_features: int, l2reg: float = 0.001) -> None:
            self.num_features = int(num_features)
            self.l2reg = float(l2reg)

        def __call__(self, x):
            x = ops.reshape(x, (-1, self.num_features, self.num_features))
            xxt = ops.matmul(x, ops.transpose(x, (0, 2, 1)))  # (B, F, F) — fixes (B, F, B, F) bug!
            eye = ops.eye(self.num_features, dtype=xxt.dtype)
            return self.l2reg * ops.sum(ops.square(xxt - eye))

        def get_config(self) -> Dict[str, object]:
            return {"num_features": self.num_features, "l2reg": self.l2reg}

    return OrthogonalRegularizer


def build_fixed_pointnet(num_points: int, num_classes: int = 3):
    """Keras 3 PointNet with batched OrthogonalRegularizer and momentum=0.99 BN (E-P0-42)."""
    import keras
    from keras import layers

    OrthReg = build_fixed_orthogonal_regularizer_class()

    def conv_bn(x, filters: int):
        x = layers.Conv1D(filters, kernel_size=1, padding="valid")(x)
        x = layers.BatchNormalization(momentum=0.99)(x)  # Never 0.0 (E-P0-42)
        return layers.Activation("relu")(x)

    def dense_bn(x, units: int):
        x = layers.Dense(units)(x)
        x = layers.BatchNormalization(momentum=0.99)(x)
        return layers.Activation("relu")(x)

    def tnet(inputs, num_features: int):
        bias = keras.initializers.Constant(np.eye(num_features, dtype=np.float32).flatten())
        x = conv_bn(inputs, 32)
        x = conv_bn(x, 64)
        x = conv_bn(x, 512)
        x = layers.GlobalMaxPooling1D()(x)
        x = dense_bn(x, 256)
        x = dense_bn(x, 128)
        x = layers.Dense(
            num_features * num_features,
            kernel_initializer="zeros",
            bias_initializer=bias,
            activity_regularizer=OrthReg(num_features),
        )(x)
        feat_t = layers.Reshape((num_features, num_features))(x)
        return layers.Dot(axes=(2, 1))([inputs, feat_t])

    inputs = keras.Input(shape=(num_points, 3))
    x = tnet(inputs, 3)
    x = conv_bn(x, 32)
    x = conv_bn(x, 32)
    x = tnet(x, 32)
    x = conv_bn(x, 32)
    x = conv_bn(x, 64)
    x = conv_bn(x, 512)
    x = layers.GlobalMaxPooling1D()(x)
    x = dense_bn(x, 256)
    x = layers.Dropout(0.3)(x)
    x = dense_bn(x, 128)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="pointnet_fixed")


def random_affine_transform_np(num: int = 1, scale: float = 0.1, seed: int = 0) -> np.ndarray:
    """True 4x3 homogeneous affine least-squares transform (includes translation, E-P0-42)."""
    rng = np.random.default_rng(seed)
    grid = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)], dtype=np.float32)
    c_hom = np.concatenate([grid, np.ones((8, 1), dtype=np.float32)], axis=1)  # (8, 4)
    out = np.zeros((num, 4, 3), dtype=np.float32)
    for b in range(num):
        target = grid + rng.uniform(-1.0, 1.0, size=(8, 3)).astype(np.float32) * scale
        out[b], *_ = np.linalg.lstsq(c_hom, target, rcond=None)
    return out


def apply_affine_pointset_np(ps: np.ndarray, transforms: np.ndarray) -> np.ndarray:
    """Apply batched (B, 4, 3) homogeneous transforms to (B, N, 3) points."""
    ones = np.ones((ps.shape[0], ps.shape[1], 1), dtype=ps.dtype)
    ps_hom = np.concatenate([ps, ones], axis=2)  # (B, N, 4)
    return np.matmul(ps_hom, transforms)  # (B, N, 3)


def run_l36_checks() -> None:
    """Pure-NumPy sanity checks for L36 bug fixes."""
    idx = safe_frame_indices(24, 50)
    assert idx.shape == (50,) and idx.min() == 0 and idx.max() == 23
    # Batched orthogonality penalty == 0 on exact rotations
    r0 = np.eye(2, dtype=np.float32)
    r1 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float32)
    batch = np.stack([r0, r1], axis=0)
    xxt = np.matmul(batch, np.transpose(batch, (0, 2, 1)))
    assert xxt.shape == (2, 2, 2)
    assert float(np.sum((xxt - np.eye(2)) ** 2)) < 1e-12
    print("L36 frame-index & batched-orthogonality checks passed.")
```

---

### Companion Lab `L37` — Dual Coursework Capstones: 3D TRUS & 13-Organ Abdominal CT

- **Primary Sources:** `MPHY0030/cw/data/` (`case001_trus.zip`, `image_train00.npy`, `label_train00.npy`), `MPHY0030/tutorials/legacy/pytorch_parallel_computing/`, `MPHY0041/cw/data.py`
- **Target Stack:** Python 3.12 (`torch`, `monai`, `nibabel`, `SimpleITK`, `numpy`)
- **Errata Resolved:** `E-P0-39` (`CUDA_VISIBLE_DEVICES` ordering, `num_classes=2` softmax vs. deprecated `functional.sigmoid`, `DiceLoss` multi-channel support, `UnboundLocalError`/`weights_only=True`), `E-P1-08` (self-contained TRUS brief), `E-P1-09` (self-contained 13-organ CT brief), `E-P2-06` (stdlib download replacing TF import in PT env), `E-P2-10` (`!=` replacing `is not`, sorted IDs).

#### Step-by-Step Milestones
1. **Milestone 1 — Fixed 2D/3D Dice Loss & Safe `train.py` Baseline (`MPHY0030`):**
   - Repair `CUDA_VISIBLE_DEVICES` ordering, generalize `DiceLoss` across all foreground channels (no silent `[:, 0]` truncation), replace `functional.sigmoid` on `num_classes=2` with `torch.softmax(..., dim=1)[:, 1:2]`, initialize `best_dice = -1.0`, and load checkpoints via `weights_only=True`.
2. **Milestone 2 — Self-Contained 3D TRUS Prostate Segmentation (`case001_trus.gipl`, `(32, 128, 128)`):**
   - Normalize `int16` ultrasound volumes via `[p1, p99]` percentile clipping + z-score standardization in `float32`.
   - Train 3D U-Net with compound `DiceCE` (`pos_weight = 28.0464` as class-balance reference from `label_train00.npy`); evaluate hard `DSC`, `IoU`, and physical-mm $\mathrm{HD}_{95}$ (remember `(sz, sy, sx)` reversal!).
3. **Milestone 3 — Deterministic 13-Organ Abdominal CT Prep & Multi-Class Rubric (`abdct.zip`):**
   - Replace `tensorflow.keras.utils.get_file` with `urllib.request.urlretrieve`; replace `is not` with `!=`; sort IDs deterministically before fixed-seed `0.75 / 0.10 / 0.15` splitting.
   - Train 14-class softmax `DiceCE` using `uint8` class indices on disk (saving $13\times$ disk/RAM vs. one-hot!).
   - Produce per-organ `DSC` / $\mathrm{HD}_{95}$ table, **present-only macro Dice** (`NaN`-safe), and pooled **micro Dice**. Zero split overlap asserted!

#### `L37` Verification & `SOLUTIONS` Check `[RUNTIME UNVERIFIED — offline VM]`

```python
"""L37 Reference Solutions — Dual Capstones (3D TRUS + 13-Organ Abdominal CT).

Fixes: E-P0-39, E-P1-08, E-P1-09, E-P2-06, E-P2-10.
Runtime execution against torch/nibabel/SimpleITK/monai: [RUNTIME UNVERIFIED — offline VM].
"""

import os
import random
import shutil
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Milestone 1: Fixed Multi-Channel Soft Dice Loss & Safe Model Output (E-P0-39)
# ---------------------------------------------------------------------------
def build_fixed_dice_loss():
    """General PyTorch Soft Dice loss over ALL channels (fixes loss.py:11-12 [:,0] bug)."""
    import torch
    import torch.nn as nn

    class MultiChannelDiceLoss(nn.Module):
        def __init__(self, include_background: bool = False, smooth: float = 1.0) -> None:
            super().__init__()
            self.include_background = include_background
            self.smooth = smooth

        def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
            if y_pred.shape != y_true.shape:
                raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y_true.shape}")
            if not self.include_background and y_pred.shape[1] > 1:
                y_pred = y_pred[:, 1:]
                y_true = y_true[:, 1:]
            spatial_dims = tuple(range(2, y_pred.ndim))
            inter = torch.sum(y_pred * y_true, dim=spatial_dims)
            denom = torch.sum(y_pred, dim=spatial_dims) + torch.sum(y_true, dim=spatial_dims)
            dsc = (2.0 * inter + self.smooth) / (denom + self.smooth)
            return 1.0 - torch.mean(dsc)

    return MultiChannelDiceLoss


def get_binary_fg_prob(model_name: str, logits_or_dict):
    """Consistent foreground probability for UNet (1-ch) or DeepLabv3/FCN (2-ch softmax, E-P0-39)."""
    import torch

    if model_name == "unet":
        return torch.sigmoid(logits_or_dict)
    if model_name in ("deeplabv3_resnet50", "fcn_resnet50"):
        return torch.softmax(logits_or_dict["out"], dim=1)[:, 1:2]
    raise ValueError(f"Unknown model_name={model_name!r}")


# ---------------------------------------------------------------------------
# Milestone 2: Robust Ultrasound Normalization for 3D TRUS Capstone (E-P1-08)
# ---------------------------------------------------------------------------
def normalize_trus_volume(vol: np.ndarray, p_low: float = 1.0, p_high: float = 99.0, eps: float = 1e-6) -> np.ndarray:
    """Robust percentile-clip + z-score normalization for int16 TRUS volumes."""
    v = vol.astype(np.float32)
    lo, hi = np.percentile(v, [p_low, p_high])
    v = np.clip(v, lo, hi)
    return (v - float(v.mean())) / (float(v.std()) + eps)


# ---------------------------------------------------------------------------
# Milestone 3: Framework-Free Deterministic 13-Organ CT Prep (E-P1-09, E-P2-06, E-P2-10)
# ---------------------------------------------------------------------------
def prepare_abdct_splits(
    data_path: str = "dataset",
    ratio_val: float = 0.10,
    ratio_test: float = 0.15,
    seed: int = 42,
    save_index_mask: bool = True,
) -> Dict[str, List[int]]:
    """Download & split abdct.zip deterministically with zero TF dependency (fixes cw/data.py)."""
    import nibabel as nib

    origin = "https://github.com/ucl-candi/datasets_deepreg_demo/archive/abdct.zip"
    zip_path = os.path.abspath("abdct.zip")
    if not os.path.exists(zip_path):
        urllib.request.urlretrieve(origin, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        gz_files = sorted(fn for fn in zf.namelist() if fn.endswith(".gz"))
        num_data = len(gz_files) // 2
        ids = sorted({int(fn.split("/")[-1].split(".")[0]) for fn in gz_files})
        if len(ids) != num_data:  # Fixed `!=` replacing `is not` (E-P2-10)
            raise ValueError("Images and labels are not in pairs.")

        rng = random.Random(seed)
        rng.shuffle(ids)  # Deterministic seeded split (E-P2-10)
        n_val = int(num_data * ratio_val)
        n_test = int(num_data * ratio_test)
        n_train = num_data - n_val - n_test
        splits = {
            "train": sorted(ids[:n_train]),
            "val": sorted(ids[n_train : n_train + n_val]),
            "test": sorted(ids[n_train + n_val :]),
        }
        assert set(splits["train"]).isdisjoint(splits["val"])
        assert set(splits["train"]).isdisjoint(splits["test"])
        assert set(splits["val"]).isdisjoint(splits["test"])

        if os.path.exists(data_path):
            shutil.rmtree(data_path)
        for sp in ("train", "val", "test"):
            os.makedirs(os.path.join(data_path, sp, "images"), exist_ok=True)
            os.makedirs(os.path.join(data_path, sp, "labels"), exist_ok=True)

        id_to_split = {i: sp for sp, sp_ids in splits.items() for i in sp_ids}
        for fn in gz_files:
            if "dataset/images/" in fn:
                kind = "images"
            elif "dataset/labels/" in fn:
                kind = "labels"
            else:
                continue
            case_id = int(fn.split("/")[-1].split(".")[0])
            dst = os.path.join(data_path, id_to_split[case_id], kind, os.path.basename(fn))
            with zf.open(fn) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            if kind == "labels" and not save_index_mask:
                img = nib.load(dst)
                arr = np.asarray(img.dataobj)
                oh = np.stack([arr == c for c in range(1, 14)], axis=3).astype(np.int8)
                nib.Nifti1Image(oh, img.affine).to_filename(dst)
    return splits


def macro_micro_multiclass_dice(
    y_true: np.ndarray, y_pred: np.ndarray, num_organs: int = 13
) -> Tuple[Dict[int, Optional[float]], float, float]:
    """NaN-safe per-organ, present-only macro Dice, and pooled micro Dice (bg=0 excluded)."""
    assert y_true.shape == y_pred.shape
    per_organ: Dict[int, Optional[float]] = {}
    present_scores: List[float] = []
    tp_tot = fp_tot = fn_tot = 0
    for c in range(1, num_organs + 1):
        gt = y_true == c
        pr = y_pred == c
        tp = int(np.sum(gt & pr))
        fp = int(np.sum(~gt & pr))
        fn = int(np.sum(gt & ~pr))
        denom = 2 * tp + fp + fn
        if denom == 0:
            per_organ[c] = None  # Absent in both GT & prediction -> exclude from macro
        else:
            dsc = 2.0 * tp / denom
            per_organ[c] = dsc
            present_scores.append(dsc)
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
    macro = float(np.mean(present_scores)) if present_scores else float("nan")
    micro_denom = 2 * tp_tot + fp_tot + fn_tot
    micro = (2.0 * tp_tot / micro_denom) if micro_denom > 0 else float("nan")
    return per_organ, macro, micro


def run_l37_checks() -> None:
    """Pure-NumPy verification of NaN-safe macro vs. micro Dice aggregation."""
    gt = np.array([1, 1, 2, 0, 0], dtype=np.uint8)
    pr = np.array([1, 0, 2, 0, 0], dtype=np.uint8)
    per_org, macro, micro = macro_micro_multiclass_dice(gt, pr, num_organs=3)
    assert abs(per_org[1] - (2.0 / 3.0)) < 1e-12
    assert abs(per_org[2] - 1.0) < 1e-12
    assert per_org[3] is None
    assert abs(macro - (5.0 / 6.0)) < 1e-12
    assert abs(micro - 0.8) < 1e-12
    print("L37 macro/micro Dice & missing-organ checks passed.")
```

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository | `M27` Files Read (Exact Counts) | Skipped / Excluded (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MPHY0041` (40 files total) | **23 readable read:** `README.md`, `docs/{env,formative,reading,tensorflow}.md`, `cw/{data.py,env.md}`, `tutorials/classification/{readme.md,data.py,pt_train.py,tf_train.py,visualise.py}`, `tutorials/segmentation/{readme.md,data.py,pt_train.py,tf_train.py,visualise.py}`, `tutorials/synthesis/{readme.md,data.py,pt_train.py,tf_train.py,utils.py,visualise.py}` | **17 skipped:** 5 media files (`docs/media/*`) + 12 non-`M27` files (`LICENSE`, `docs/{medicss,python_ml,pytorch}.md`, 8 files in `tutorials/registration/`) |
| `MPHY0043` (30 files total) | **16 readable read** (incl. 1 stub): `README.md`, `docs/{dev_tools,reading}.md`, `tutorials/gesture/{readme.md,download_data.py,loader.py,network.py,video_classification.py}`, `tutorials/segmentation/{readme.md,spleen_segmentation_3d.ipynb}`, `tutorials/pointset/{readme.md,download_data.py,utils.py,networks.py,motion_classification.py}`, `tutorials/scopic/readme.md` (`[STUB ONLY]`) | **14 skipped:** 5 media files (`docs/media/*`) + 9 non-`M27` files (`LICENSE`, `docs/dev_gpu.md`, 5 in `tutorials/regression/`, 2 in `tutorials/registration/`) |
| `MPHY0030` (117 files total) | **11 readable read + 3 binary headers inspected read-only:** `tutorials/legacy/pytorch_parallel_computing/{readme.md,config.py,data.py,loss.py,networks.py,preprocessing.py,train.py,utils.py,scripts/*.sh}` + read-only metadata of `cw/data/{case001_trus.zip,image_train00.npy,label_train00.npy}` | **103 non-`M27` files skipped** (covered in `Ch. 25` / optional warm-up) |
| **Total (`M27`)** | **50 readable files + 3 binary headers inspected read-only** | **134 skipped across 3 repos** (0 missing mapped files) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 27 |
|---|---|---|
| `E-P0-39` | `MPHY0030/tutorials/legacy/pytorch_parallel_computing/{train.py:23,31,33,45-49,103-104; loss.py:11-12; preprocessing.py:18,30}` | Fixed `CUDA_VISIBLE_DEVICES` ordering, replaced `num_classes=2` + deprecated `functional.sigmoid` with `softmax` `[:,1:2]`, generalized `DiceLoss` across all channels, initialized `best=-1.0`, loaded with `weights_only=True`, deterministic sorting (**§27.2.1**, **`L37`**). |
| `E-P0-40` | `MPHY0041/tutorials/synthesis/{utils.py:16-27; visualise.py:22-23; pt_train.py:45; tf_train.py:31}` | Quantified `tanh` gradient attenuation ($25.25\times$ at `0.98`), rescaled real frames to `[-1, 1]`, fixed off-by-one batch-0 skip, repaired `(80,60)->(60,80)` tile transpose (**§27.1.2**, **`L35`**). |
| `E-P0-41` | `MPHY0041/tutorials/segmentation/{tf_train.py:15,19,23,26,33-35,42-48,120,124,128,175,212; pt_train.py:130,161,171}` | Renamed `batch_norm` arg to `use_bn`, unindented `var_list.append(...)`, replaced static shapes with `tf.shape(...)`, covered all `ceil(50/4)=13` minibatches, set `shuffle=False`/`eval()`/`no_grad()`/`state_dict` (**§27.2.2**, **`L35`**). |
| `E-P0-42` | `MPHY0043/tutorials/{pointset/networks.py:17,23,43-47; pointset/utils.py:8-11; gesture/loader.py:13,21,44,62}` | Replaced `tensordot` `(B,F,B,F)` bug with batched `ops.matmul` + `get_config()`, restored `BatchNormalization(momentum=0.99)`, upgraded affine aug to $4\times 3$ homogeneous least squares; fixed `raise ValueError`, sorted IDs, `[C,D,H,W]` transpose, and `linspace` indices (**§27.3.1–27.3.2**, **`L36`**). |
| `E-P1-06` | `MPHY0041/{classification/pt_train.py:50,95; classification/tf_train.py:50,75-77,86; synthesis/tf_train.py:18,37,114}`, `MPHY0030` `functional.sigmoid` | Added `/ 255.0`, `output_signature`, Keras 3 `Input()` + `.keras` extension, `state_dict()` saving (**§27.1**, **`L35`**, **`L37`**). |
| `E-P1-08` | `MPHY0030/cw/` (no brief/starter) | Authored self-contained **3D TRUS prostate segmentation** brief from verified `.zip`/`.npy` metadata (**§27.4.1**, **`L37`**). |
| `E-P1-09` | `MPHY0041/cw/` (no brief/training script) | Authored self-contained **13-organ abdominal CT** brief + deterministic prep script (**§27.4.2**, **`L37`**). |
| `E-P1-10` | `MPHY0043/tutorials/scopic/readme.md` (4-line stub) | Explicitly tagged **`[STUB ONLY]`**; zero endoscopic code fabricated (**§27.3.3**). |
| `E-P2-06` | `MPHY0041/{cw/env.md, docs/env.md}` | Removed `tensorflow` import dependency from `abdct` prep via `urllib.request`; noted `h5py` requirement in `mphy0041-tf` (**§27.4.2**, **`L37`**). |
| `E-P2-07` | `MPHY0043/tutorials/segmentation/spleen_segmentation_3d.ipynb` C13, C17, C24, C26 | Auto-detected device, replaced hardcoded `[:, :, 80]` with `best_axial_slice`, warned against deleting `root_dir` storing `best_metric_model.pth` (**§27.2.3**, **`L36`**). |
| `E-P2-08` | `MPHY0041/docs/tensorflow.md:14` | Flagged legacy `NifTK/NiftyNet` link (superseded by MONAI in §27.2.3). |
| `E-P2-10` | `MPHY0041/cw/data.py:25-28`, `MPHY0043/tutorials/gesture/loader.py:13` | Replaced `is not` on `int` with `!=` and unsorted `set`→`list` with `sorted(...)` (**§27.3.1**, **§27.4.2**, **`L36`**, **`L37`**). |

### C. Additional Inline Bugs & Typos Verified Directly
- `MPHY0041/tutorials/classification/pt_train.py`: L14 `"vgg-16"` (10 conv layers); L48–52 opens `h5py.File` inside `__init__` with `num_workers=8` (fork-safety fix in `L35`); L68 legacy `dataiter.next()` comment; L87 prints every 10 mini-batches vs. comment `"every 20"`; L89 dead `moving_loss = 0.0`.
- `MPHY0041/tutorials/classification/tf_train.py`: L50 names `softmax` output `logits_output`.
- `MPHY0041/tutorials/synthesis/pt_train.py`: L1 comment says `"TensorFlow tutorial"` while linking PyTorch DCGAN; L104–125 mutates `label` in-place via `fill_()`.
- `MPHY0041/tutorials/segmentation/tf_train.py`: L212 typo `"residule_net"`.
- `MPHY0041/docs/tensorflow.md`: L13 `"segmnetation"`, L14 `"classfiication"`.
- `MPHY0043/tutorials/gesture/video_classification.py`: L11 `CUDA_VISIBLE_DEVICES` after `import torch`; L78 comment `"every 20"` vs. `freq_print = 10`; L85 saves pickled model.
- `MPHY0043/tutorials/pointset/networks.py`: L30–32 docstring says `(n, 3)` for feature T-Net (`32`); L81 says `"10 class ModelNet"`.
- `MPHY0043/tutorials/segmentation/spleen_segmentation_3d.ipynb`: C1 unused `from_engine` import.

### D. Verification Environment Note
- **Offline VM constraint:** Third-party packages (`numpy`, `torch`, `tensorflow`, `keras`, `monai`, `h5py`, `nibabel`, `SimpleITK`, `av`, `matplotlib`) are not installed (`pip`/`apt` disabled). Every numerical value in Worked Examples `27.0`–`27.4` and `Q1`–`Q10` (plus the read-only header/statistics inspection of `MPHY0030/cw/data/*`) was computed and asserted in pure Python 3.12 stdlib (`/tmp/m27_verify/verify_m27.py`). All Python code blocks in `chapters/27_deep_learning_medical_imaging_surgical_ai.md` were syntax-verified via `ast.parse` and `py_compile`, with zero deprecated APIs or buggy patterns in solution blocks; third-party framework runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
