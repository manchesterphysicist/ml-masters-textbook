# Chapter 17 — Deep Computer Vision, Self-Supervised & Multimodal Vision

> **Module:** `M17` (Part IV — Deep Learning, CV & NLP) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 3.5 h | **Companion Labs:** `L22` (*Modern Visual DL Demos: CNN → Grad-CAM → FaceNet → ViT → CLIP → DINOv2*) & `L23` (*ResNet-50 MixUp, SSL Patch-Rotation U-Net & Semi-Supervised Segmentation*)

### Prerequisites
- **Chapter 14 (`M14`):** matrix backpropagation, reverse-mode autodiff (VJPs), Xavier/He initialization, BatchNorm vs. LayerNorm, Dropout, AdamW, residual skip connections, and MixUp intuition.
- **Chapter 15 (`M15`):** variational autoencoders (ELBO, reparameterization trick), KL divergence, and encoder–decoder architectures.
- **Chapter 16 (`M16`):** classical 2D linear filtering, Gaussian/LoG filter banks, subsampling/scale space, PCA, $k$-means clustering, and projective camera geometry (contrasted with feed-forward 3D transformers such as VGGT).
- Everything specific to deep computer vision — `im2col` GEMM lowering, receptive-field recursion, transposed convolution duality, IoU/Dice/masked cross-entropy padding math, hyperspherical triplet geometry, Grad-CAM, YOLO detection, ViT patchification and `[CLS]` attention, OpenCLIP symmetric InfoNCE, DINOv2 self-distillation ($\mathcal{L}_{\mathrm{DINO}}, \mathcal{L}_{\mathrm{iBOT}}$), imbalanced transfer learning, and SSL patch-rotation pretraining — is derived self-contained in **§17.0–§17.3**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Lower multi-channel 2D cross-correlation into a single GEMM via `im2col`/`col2im`, compute exact receptive fields and output shapes for strided and transposed convolutions, verify convolution–transpose inner-product duality, and explain why zeroing masked cross-entropy logits induces a constant $\ln C$ floor on padded pixels.
2. Derive and count parameters for CNNs, pooling layers, $1\times 1$ Network-in-Network (NiN) / FCNs, ResNet bottleneck blocks, and Grad-CAM attribution maps; formulate YOLO single-stage grid detection with NMS, FaceNet semi-hard triplet mining on $\mathbb{S}^{d-1}$, and iterative $L_2$-regularized targeted adversarial attacks.
3. Construct 1D/2D Fourier positional encodings for implicit neural representations (INRs), assemble a Vision Transformer (ViT) with `[CLS]` attention, exact LayerNorm, and GELU, analyze CNN vs. ViT inductive bias and parameter scaling, formulate OpenCLIP's symmetric InfoNCE objective and zero-shot classification, derive DINOv2's EMA teacher centering/sharpening objectives ($\mathcal{L}_{\mathrm{DINO}}, \mathcal{L}_{\mathrm{iBOT}}$), and place feed-forward 3D transformers (VGGT) relative to classical bundle adjustment.
4. Diagnose class imbalance and split leakage on camera-trap transfer learning (CCT20), prove the $\mathrm{Beta}(1,1) \equiv \mathcal{U}(0,1)$ MixUp experimental flaw, derive the exact quadratic patch-size lower bound for self-supervised $90^\circ$ patch-rotation pretraining, and build masked multi-task segmentation pipelines on Oxford-IIIT Pet.
5. Complete **Companion Labs `L22` and `L23`**, resolving every upstream bug and deprecated API flagged in `02_NOTATION_AND_ANNOTATIONS.md`.

---

## `17.0` Prerequisite Bridge: `im2col` GEMM, Transposed Conv Arithmetic, IoU & Metric Triplet Geometry

### Unified Notation Bridge

`M17` synthesizes Cambridge `MLMI/4F12/05`, Cambridge Part IIB `dl_for_computer_vision` (`lecture_notes_1/2.ipynb` and companion `.py` modules), UCL `COMP0197` (*Applied Deep Learning* Task 2/3 & Oxford-IIIT Pet Group Project), and UCL `comp0137` (`09_CNN` Caltech Camera Traps lab). It enforces `02_NOTATION_AND_ANNOTATIONS.md` strictly:

| Concept | Canonical Symbol (This Textbook) | Source Variants Resolved |
|---|---|---|
| Vectors, matrices, transpose | Bold lowercase column vectors $\mathbf{x}, \mathbf{z}, \mathbf{w}, \mathbf{g}$; bold uppercase matrices $\mathbf{W}, \mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{A}$; transpose $\top$ | `MLMI/4F12/05`: $x$ for neuron output, $z$ for input; `dl_for_cv`: $A^T$ |
| Dataset, targets & batch tensors | $\mathcal{D} = \{(\mathbf{x}_n, y_n)\}_{n=1}^N$; batch size $B$; spatial image tensor shape **`(B, C, H, W)`** (channel-first in PyTorch) | `MLMI/4F12/05`: $t^{(n)}$ target; `COMP0197`: `X` images, `Y` masks; PIL/NumPy `(H, W, C)` explicitly flagged |
| Regularization vs. MixUp vs. triplet margin | Regularization weight **$\lambda$**; MixUp coefficient **$\lambda_{\mathrm{mix}}$**; triplet margin **$m$**; softmax/CLIP/DINO temperatures **$\tau, \tau_t, \tau_s$** | `MLMI/4F12/05`: $\alpha$ for weight decay; `facenet.py`: `alpha` for triplet margin; `COMP0197`: `lam` for MixUp |
| Learning rate & losses | Learning rate **$\eta_t$**; cross-entropy / InfoNCE / DINO / iBOT losses $\mathcal{L}_{\mathrm{CE}}, \mathcal{L}_{\mathrm{CLIP}}, \mathcal{L}_{\mathrm{DINO}}, \mathcal{L}_{\mathrm{iBOT}}$ (all in **nats** using $\ln$) | `MLMI/4F12/05`: $G(\mathbf{w})$, $M(\mathbf{w})$; `dl_for_cv`: $\log$ unspecified (here always natural log $\ln$ = nats) |
| Norms & segmentation metrics | $\|\mathbf{z}\|_2, \|\mathbf{W}\|_F$; $\mathrm{IoU} = \frac{|A\cap B|}{|A\cup B|}$, soft Dice $\mathcal{L}_{\mathrm{Dice}} = 1 - \frac{2\sum y\hat{y}}{\sum y + \sum\hat{y} + \varepsilon}$ | `facenet.py`: unsquared $\|\mathbf{z}_a-\mathbf{z}_p\|_2$ vs. `lecture_notes_1`: squared $\|\mathbf{z}_a-\mathbf{z}_p\|_2^2$ |
| Probability & entropy | $P(A)$, $p(\mathbf{x})$, $H(P) = -\sum_k P_k \ln P_k$ (**nats**), $D_{\mathrm{KL}}(p\|q)$ | `dl_for_cv`: mixed $\log$/$H$ without units |

> **Convention Note:** In `MLMI/4F12/05`, the author writes $\mathbf{z}$ for the neuron *input* and $x$ for the *output*. Throughout this chapter, we follow `02_NOTATION_AND_ANNOTATIONS.md`: **$\mathbf{x}$** is the observed input/image (or $I$ for 2D pixel arrays), **$y$** is the target class or segmentation label, **$\hat{y}$** (or $\mathbf{p}$) is the predicted output/probability, and **$\mathbf{z}$** is the learned latent representation / embedding vector.

### 1. 2D Cross-Correlation, `im2col` GEMM Lowering, Receptive Field & Pooling Bounds

Deep learning libraries implement `Conv2d` as **2D cross-correlation** (no kernel flip; mathematically equivalent to convolution with a $180^\circ$-rotated kernel $\tilde{\mathbf{W}}_{k,l} = \mathbf{W}_{K_H-1-k,\, K_W-1-l}$). For an input tensor $\mathbf{X} \in \mathbb{R}^{C_{\mathrm{in}} \times H_{\mathrm{in}} \times W_{\mathrm{in}}}$, kernel tensor $\mathbf{W} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times K_H \times K_W}$, bias $\mathbf{b} \in \mathbb{R}^{C_{\mathrm{out}}}$, stride $(s_h, s_w)$, zero-padding $(p_h, p_w)$, and dilation $(d_h, d_w)$:

$$O_{c_{\mathrm{out}},\, r,\, c} = b_{c_{\mathrm{out}}} + \sum_{c_{\mathrm{in}}=0}^{C_{\mathrm{in}}-1} \sum_{u=0}^{K_H-1} \sum_{v=0}^{K_W-1} W_{c_{\mathrm{out}},\, c_{\mathrm{in}},\, u,\, v}\; \tilde{X}_{c_{\mathrm{in}},\, r s_h + u d_h,\, c s_w + v d_w},$$

where $\tilde{\mathbf{X}}$ is zero-padded by $(p_h, p_w)$ on each spatial border. The spatial output dimensions are:

$$H_{\mathrm{out}} = \left\lfloor \frac{H_{\mathrm{in}} + 2p_h - d_h(K_H - 1) - 1}{s_h} \right\rfloor + 1, \qquad W_{\mathrm{out}} = \left\lfloor \frac{W_{\mathrm{in}} + 2p_w - d_w(K_W - 1) - 1}{s_w} \right\rfloor + 1.$$

**`im2col` Lowering to BLAS GEMM:** Direct 6-nested loops have poor cache locality and under-utilize SIMD/Tensor Core hardware (`Ch. 01` §01.5). The `im2col` operator (`dl_for_computer_vision/lecture_notes_1.ipynb` C19–C20) unrolls every sliding $C_{\mathrm{in}} \times K_H \times K_W$ patch into a column of a Toeplitz-like matrix:

$$\mathbf{X}_{\mathrm{col}} \in \mathbb{R}^{(C_{\mathrm{in}} K_H K_W) \times (H_{\mathrm{out}} W_{\mathrm{out}})}, \qquad \mathbf{W}_{\mathrm{mat}} \in \mathbb{R}^{C_{\mathrm{out}} \times (C_{\mathrm{in}} K_H K_W)}.$$

The entire convolutional layer collapses into a **single dense matrix multiplication** (GEMM):

$$\mathbf{O}_{\mathrm{mat}} = \mathbf{W}_{\mathrm{mat}} \mathbf{X}_{\mathrm{col}} + \mathbf{b}\mathbf{1}_{H_{\mathrm{out}} W_{\mathrm{out}}}^\top \in \mathbb{R}^{C_{\mathrm{out}} \times (H_{\mathrm{out}} W_{\mathrm{out}})},$$

followed by reshaping $\mathbf{O}_{\mathrm{mat}}$ to **`(C_out, H_out, W_out)`**. The trade-off is **memory amplification**: each interior input pixel is duplicated up to $K_H K_W$ times (for stride 1, a $3\times 3$ kernel uses $9\times$ more activation buffer memory than $\mathbf{X}$), which modern cuDNN kernels avoid by computing patch indices on-the-fly ("implicit GEMM").

**Backward pass (`col2im`):** Given upstream gradient $\mathbf{G} = \partial \mathcal{L} / \partial \mathbf{O}_{\mathrm{mat}} \in \mathbb{R}^{C_{\mathrm{out}} \times (H_{\mathrm{out}} W_{\mathrm{out}})}$, reverse-mode differentiation (`Ch. 14`) yields:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_{\mathrm{mat}}} = \mathbf{G}\mathbf{X}_{\mathrm{col}}^\top, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{X}_{\mathrm{col}}} = \mathbf{W}_{\mathrm{mat}}^\top \mathbf{G}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{b}} = \mathbf{G}\mathbf{1}_{H_{\mathrm{out}} W_{\mathrm{out}}}.$$

Because overlapping patches map back to the same input pixel, $\partial \mathcal{L}/\partial \mathbf{X} = \operatorname{col2im}(\partial \mathcal{L}/\partial \mathbf{X}_{\mathrm{col}})$ **accumulates (sums)** contributions from every patch that contained pixel $(r, c)$.

**Effective Receptive Field (ERF) Recursion:** For a stack of convolutional/pooling layers indexed $\ell = 1, \dots, L$ with kernel size $k_\ell$, stride $s_\ell$, and dilation $d_\ell$, define effective kernel size $k_\ell^{\mathrm{eff}} = d_\ell(k_\ell - 1) + 1$. Starting from receptive field $r_0 = 1$ and jump (accumulated stride) $j_0 = 1$:

$$r_\ell = r_{\ell-1} + (k_\ell^{\mathrm{eff}} - 1)\, j_{\ell-1}, \qquad j_\ell = j_{\ell-1} s_\ell.$$

Notice that two stacked $3\times 3$ ($s=1, d=1$) layers yield $r_2 = 1 + 2(1) + 2(1) = 5$ (matching a single $5\times 5$ kernel) using only $2 \times 9 C^2 = 18 C^2$ weights instead of $25 C^2$ ($28\%$ fewer parameters) with an extra nonlinearity in between.

**Average Pooling Indexing (`E-P0-22`):** For a $K \times K$ average pooling window with stride $s$ and padding $p$, the sum runs over **$K^2$** terms ($u, v \in \{0, \dots, K-1\}$):

$$O_{r,c} = \frac{1}{K^2} \sum_{u=0}^{K-1} \sum_{v=0}^{K-1} \tilde{X}_{rs + u - p,\, cs + v - p}.$$

For $K=3, s=2, p=1$, the upper index limit is $K-1 = 2$ (giving $3\times 3 = 9$ terms). `dl_for_computer_vision/lecture_notes_1.ipynb` Cell 32 erroneously writes $\sum_{k=0}^{3}\sum_{l=0}^{3}$ (16 terms!) divided by $9$, which systematically scales constant patches by $16/9 \approx 1.778$.

### 2. Transposed Convolution Matrix Duality & Output Arithmetic

Strided convolutions ($\text{stride } s > 1$) downsample spatial resolution while expanding channels. Decoder architectures (autoencoders, U-Nets, FCNs) invert this shape mapping using **transposed convolution** (`nn.ConvTranspose2d`, sometimes miscalled "deconvolution"—note it is *not* an inverse filter in the Fourier sense!).

Represent a standard convolution $\mathbf{y} = \mathbf{C}\mathbf{x}$ as a sparse banded matrix $\mathbf{C} \in \mathbb{R}^{M \times N}$ acting on flattened input $\mathbf{x} \in \mathbb{R}^N$. Its **transpose** $\mathbf{C}^\top \in \mathbb{R}^{N \times M}$ satisfies exact Euclidean inner-product duality for all $\mathbf{x}\in\mathbb{R}^N, \mathbf{u}\in\mathbb{R}^M$:

$$\langle \mathbf{C}\mathbf{x},\, \mathbf{u} \rangle = \mathbf{x}^\top (\mathbf{C}^\top \mathbf{u}) = \langle \mathbf{x},\, \mathbf{C}^\top \mathbf{u} \rangle.$$

Operationally, each input scalar $u_j$ multiplies the entire kernel $\mathbf{W}$ and **adds (scatters)** the scaled patch onto the output canvas spaced by stride $s$. Equivalently, for forward parameters $(K, s, p)$, the exact spatial output size of `ConvTranspose2d` with optional `output_padding` $p_{\mathrm{out}} \in \{0, \dots, s-1\}$ (which resolves the floor ambiguity in $H_{\mathrm{out}}$ when multiple input sizes map to the same downsampled size) and dilation $d$ is:

$$H_{\mathrm{out}}^{\mathrm{T}} = (H_{\mathrm{in}} - 1)s - 2p + d(K - 1) + p_{\mathrm{out}} + 1.$$

> **Checkerboard Artifacts:** Whenever $K$ is *not* divisible by $s$ (e.g., $K=3, s=2$), adjacent scattered patches overlap unevenly—some output pixels receive sums of $4$ input contributions while neighbours receive only $1$ or $2$. This creates periodic high-frequency grid artifacts. Standard remedies are either choosing $K$ divisible by $s$ (e.g., $K=4, s=2, p=1$) or replacing transposed convolution with **bilinear/nearest upsampling followed by a stride-1 `Conv2d`**.

### 3. Semantic Segmentation Metrics: IoU, Dice, Precision/Recall/F1 & Masked CE Padding Bias

For a binary class mask with ground-truth pixel set $A = \{i : y_i = c\}$ and predicted set $B = \{i : \hat{y}_i = c\}$ (with counts $\mathrm{TP}=|A\cap B|$, $\mathrm{FP}=|B\setminus A|$, $\mathrm{FN}=|A\setminus B|$):

$$\mathrm{IoU}_c = \frac{|A\cap B|}{|A\cup B|} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}, \qquad \mathrm{Dice}_c = \mathrm{F1}_c = \frac{2|A\cap B|}{|A|+|B|} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}.$$

They are strictly monotonic transforms of each other: $\mathrm{Dice}_c = \frac{2\,\mathrm{IoU}_c}{1 + \mathrm{IoU}_c}$ and $\mathrm{IoU}_c = \frac{\mathrm{Dice}_c}{2 - \mathrm{Dice}_c}$, with $\mathrm{IoU}_c \le \mathrm{Dice}_c$ everywhere (equality at $0$ and $1$). For multi-class segmentation with $C$ classes (always state explicitly whether **background** is included!), **mIoU** averages $\mathrm{IoU}_c$ equally across classes, whereas **weighted IoU** (`sklearn.metrics.jaccard_score(..., average="weighted")`) weights each class by its pixel frequency $|A_c|/\sum_{c'} |A_{c'}|$—which can hide catastrophic failure on small foreground classes.

**Soft Dice Loss** (differentiable surrogate; see `02_NOTATION_AND_ANNOTATIONS.md` §1.8):
$$\mathcal{L}_{\mathrm{Dice}} = 1 - \frac{2\sum_i y_i \hat{p}_i}{\sum_i y_i + \sum_i \hat{p}_i + \varepsilon}.$$

**Masked Cross-Entropy Padding Floor (`E-P0-34`):** When images of varying aspect ratios are padded to a fixed `(H, W)` canvas with a binary validity mask $M_i \in \{0, 1\}$, a tempting shortcut in PyTorch is:
```python
loss = nn.CrossEntropyLoss()(logits * mask.unsqueeze(1), (target * mask).long())
```
This is **mathematically wrong**! On every padded pixel ($M_i = 0$), multiplying logits by $0$ forces the logit vector to $\mathbf{0}_C \in \mathbb{R}^C$. Softmax maps $\mathbf{0}_C$ to the uniform distribution $(1/C, \dots, 1/C)$, yielding a **constant non-zero loss of $\ln C$ nats per padded pixel** (regardless of predictions!). If a fraction $\rho_{\mathrm{pad}}$ of pixels are padded, the batch-averaged loss acquires an irreducible floor:
$$\mathcal{L}_{\mathrm{bug}} = (1 - \rho_{\mathrm{pad}})\,\mathcal{L}_{\mathrm{valid}} + \rho_{\mathrm{pad}}\ln C.$$
Even though the zero-multiplied logits receive zero gradient on padded pixels, $\mathcal{L}_{\mathrm{bug}}$ corrupts loss curves, validation early stopping, and learning-rate schedulers whenever $\rho_{\mathrm{pad}}$ varies across images. **Always** set padded target pixels to an ignored sentinel (e.g., `ignore_index=255`) in `nn.CrossEntropyLoss(ignore_index=255)` (and **exclude** padded pixels from metric evaluation as well).

### 4. Hyperspherical Metric Triplet Geometry

Metric learning maps images $\mathbf{x}$ into an embedding space $\mathbf{z} = f_{\boldsymbol{\theta}}(\mathbf{x}) \in \mathbb{R}^d$ normalized onto the unit hypersphere $\mathbb{S}^{d-1} = \{\mathbf{z}\in\mathbb{R}^d : \|\mathbf{z}\|_2 = 1\}$. On $\mathbb{S}^{d-1}$, squared Euclidean distance and cosine similarity are exact affine complements:

$$\|\mathbf{z}_a - \mathbf{z}_b\|_2^2 = \|\mathbf{z}_a\|_2^2 + \|\mathbf{z}_b\|_2^2 - 2\mathbf{z}_a^\top \mathbf{z}_b = 2\bigl(1 - \mathbf{z}_a^\top \mathbf{z}_b\bigr) = 2\bigl(1 - \cos\theta_{ab}\bigr).$$

Given a triplet $(a, p, n)$ where anchor $\mathbf{x}_a$ and positive $\mathbf{x}_p$ share the same identity while negative $\mathbf{x}_n$ belongs to a different identity, the **squared-$L_2$ triplet loss** with margin $m > 0$ is:

$$\mathcal{L}_{\mathrm{triplet}}(a, p, n) = \bigl[\|\mathbf{z}_a - \mathbf{z}_p\|_2^2 - \|\mathbf{z}_a - \mathbf{z}_n\|_2^2 + m\bigr]_+ = \bigl[2(\cos\theta_{an} - \cos\theta_{ap}) + m\bigr]_+,$$

where $[u]_+ = \max(0, u)$. Thus imposing squared-$L_2$ margin $m$ on $\mathbb{S}^{d-1}$ is identical to imposing a **cosine-similarity margin of $m/2$**: $\cos\theta_{ap} - \cos\theta_{an} \ge m/2$. Note the distinction from **unsquared-$L_2$** triplet loss $[\|\mathbf{z}_a-\mathbf{z}_p\|_2 - \|\mathbf{z}_a-\mathbf{z}_n\|_2 + m]_+$ (used in `facenet.py`; see §17.1.6): unsquared distances lie in $[0, 2]$ on $\mathbb{S}^{d-1}$ (vs. $[0, 4]$ for squared), so a fixed numeric margin $m$ enforces a strictly tighter separation when unsquared!

---

### Worked Example 17.1 — `im2col`, AvgPool Bug (`E-P0-22`), ConvTranspose Duality, Masked CE Floor & Unit-Sphere Triplets

1. **`im2col` GEMM vs. direct 2D cross-correlation:** Consider the $5\times 5$ image $\mathbf{I}$ and $3\times 3$ vertical Sobel kernel $\mathbf{K}$:
   $$\mathbf{I} = \begin{bmatrix} 1&2&0&1&3\\ 4&1&2&0&2\\ 0&3&1&2&1\\ 2&0&4&1&0\\ 1&2&1&3&2 \end{bmatrix}, \qquad \mathbf{K} = \begin{bmatrix} 1&0&-1\\ 2&0&-2\\ 1&0&-1 \end{bmatrix}.$$
   Valid cross-correlation ($s=1, p=0$) produces a $3\times 3$ output. Lowering into $\mathbf{W}_{\mathrm{mat}} = [1,0,-1,2,0,-2,1,0,-1] \in \mathbb{R}^{1\times 9}$ and $\mathbf{X}_{\mathrm{col}} \in \mathbb{R}^{9\times 9}$ yields the exact same output matrix with maximum absolute error **`0`**:
   $$\mathbf{O} = \begin{bmatrix} 4 & 4 & -3 \\ -2 & 2 & 4 \\ -5 & -2 & 7 \end{bmatrix}.$$
   Check top-left entry: $1(1)+0(2)+(-1)(0)+2(4)+0(1)+(-2)(2)+1(0)+0(3)+(-1)(1) = 1+8-4-1 = 4$.

2. **AvgPool 9-term vs. buggy 16-term sum (`E-P0-22`):** On a constant-1 patch ($4\times 4$), the true $3\times 3$ mean is $9/9 = 1.000000$, whereas `lecture_notes_1` C32's $\frac{1}{9}\sum_{k=0}^{3}\sum_{l=0}^{3}$ gives $16/9 = 1.777778$ (an exact $1.7778\times$ overestimate). On the gradient patch $I_{k,l} = k + l + 1$ ($k,l\in\{0,1,2,3\}$), the true sum over $k,l\in\{0,1,2\}$ is $27$ (mean **$3.000000$**), whereas the buggy 16-term sum is $64$ ($64/9 =$ **`7.111111`**).

3. **Transposed convolution arithmetic & duality:**
   - $2\times 2$ input, $K=2, s=1, p=0, p_{\mathrm{out}}=0 \implies H_{\mathrm{out}}^{\mathrm{T}} = (2-1)(1) - 0 + 2 + 0 = 3$ ($3\times 3$ output).
   - $7\times 7$ input, $K=3, s=2, p=1, p_{\mathrm{out}}=1 \implies H_{\mathrm{out}}^{\mathrm{T}} = (7-1)(2) - 2 + 3 + 1 = 14$ ($14\times 14$ output).
   - Exact 1D matrix duality with $\mathbf{C} = \begin{bmatrix}2&-1&3&0\\0&2&-1&3\end{bmatrix}$, $\mathbf{x} = (1, 4, -2, 5)^\top$, $\mathbf{u} = (0.5, -1.5)^\top$:
     $$\mathbf{C}\mathbf{x} = \begin{bmatrix}-8.0\\25.0\end{bmatrix}, \quad \mathbf{C}^\top\mathbf{u} = \begin{bmatrix}1.0\\-3.5\\3.0\\-4.5\end{bmatrix}, \quad \langle \mathbf{C}\mathbf{x}, \mathbf{u}\rangle = \langle \mathbf{x}, \mathbf{C}^\top\mathbf{u}\rangle = -41.500000.$$

4. **Masked CE padding floor (`E-P0-34`):** A $256\times 256$ Oxford-IIIT Pet canvas ($65{,}536$ pixels) holding a resized $256\times 192$ image ($49{,}152$ valid pixels, $75\%$; $16{,}384$ padded pixels, $\rho_{\mathrm{pad}} = 0.25$) with $C=3$ trimap classes incurs a constant floor of $0.25 \ln 3 = 0.25 \times 1.098612 =$ **`0.274653` nats** under `logits * mask` even if every valid pixel is predicted with probability $1.0$. Using `ignore_index=255` eliminates the floor completely (`0.000000`).

5. **Unit-circle triplet distance identity:** For $\mathbf{z}_a = (1, 0)^\top$, $\mathbf{z}_p = (\cos 0.3, \sin 0.3)^\top$, $\mathbf{z}_n = (\cos 0.9, \sin 0.9)^\top$:
   $$\|\mathbf{z}_a-\mathbf{z}_p\|_2^2 = 2(1-\cos 0.3) = 0.089327, \qquad \|\mathbf{z}_a-\mathbf{z}_n\|_2^2 = 2(1-\cos 0.9) = 0.756780.$$

---

## `17.1` CNNs, ResNet, FCN-ResNet50, Grad-CAM Salience, YOLO Detection & FaceNet Semi-Hard Triplet Loss

### 1. From Single Neuron MAP to Convolutional Neural Networks (`MLMI/4F12/05` Spine)

**Single sigmoid neuron & probabilistic interpretation:** Given input vector $\mathbf{x}_n \in \mathbb{R}^{D+1}$ (with bias term $x_{n,0} = 1$) and weights $\mathbf{w}\in\mathbb{R}^{D+1}$, the logit $a_n = \mathbf{w}^\top \mathbf{x}_n$ passes through $\sigma(a_n) = (1 + e^{-a_n})^{-1}$, giving Bernoulli likelihood $P(y_n \mid \mathbf{w}, \mathbf{x}_n) = \hat{y}_n^{y_n}(1-\hat{y}_n)^{1-y_n}$. The unit vector $\hat{\mathbf{w}} = \mathbf{w}/\|\mathbf{w}\|_2$ sets the hyperplane normal, and $\|\mathbf{w}\|_2$ sets its boundary steepness. Placing an isotropic Gaussian prior $p(\mathbf{w}\mid\lambda) \propto \exp(-\frac{\lambda}{2}\|\mathbf{w}\|_2^2)$ turns regularized binary cross-entropy minimization into exact **MAP estimation**:

$$\mathcal{M}(\mathbf{w}) = \underbrace{-\sum_{n=1}^N \bigl[y_n \ln \hat{y}_n + (1-y_n)\ln(1-\hat{y}_n)\bigr]}_{\mathcal{L}_{\mathrm{CE}}(\mathbf{w})} + \underbrace{\frac{\lambda}{2}\|\mathbf{w}\|_2^2}_{\text{weight decay}}, \qquad \nabla_{\mathbf{w}}\mathcal{M}(\mathbf{w}) = \sum_{n=1}^N (\hat{y}_n - y_n)\mathbf{x}_n + \lambda\mathbf{w}.$$

In a single-hidden-layer MLP with hidden activations $h_{n,i} = f(a_{n,i})$ ($a_{n,i} = \sum_j W_{ij} x_{n,j}$), the chain rule backpropagates error signals $\frac{\partial \mathcal{L}_{\mathrm{CE}}}{\partial W_{ij}} = \sum_n \frac{\partial \mathcal{L}_{\mathrm{CE}}}{\partial \hat{y}_n}\frac{\partial \hat{y}_n}{\partial a_n}\frac{\partial a_n}{\partial h_{n,i}}\frac{\partial h_{n,i}}{\partial a_{n,i}} x_{n,j}$.

**Why CNNs replace dense MLPs on images (`MLMI/4F12/05` §5.3–5.4):** Visual scenes are compositional and hierarchical, mirroring the mammalian visual cortex (V1 oriented edge/bar/blob cells resembling the **Leung–Malik filter bank**). CNNs encode three structural inductive biases that drastically cut parameter count:
1. **Local connectivity:** low-level features are local, so each hidden unit connects only to a $K\times K$ patch rather than all $H\times W$ pixels.
2. **Weight tying (translation equivariance):** natural image statistics are approximately stationary in space, so the same filter weights scan every location. Applying operator $\mathcal{T}_{\Delta}$ (spatial shift) yields $f(\mathcal{T}_{\Delta} I) = \mathcal{T}_{\Delta} f(I)$.
3. **Subsampling / pooling:** pooling over local neighbourhoods builds coarse, abstract representations that gain approximate invariance to small shifts, rotations, and lighting variations.

**Training Hygiene, 10-Crop TTA & BatchNorm:** Standard CNN training (`lecture_notes_1` C47–C50) splits data into train/val/test, normalizes images using **training-set-only** channel mean and standard deviation, applies stochastic spatial/photometric augmentation (random crop, horizontal flip, color jitter), and optionally performs **10-crop test-time augmentation (TTA)** (4 corners + center, plus horizontal flips), aggregating predictions across augmented views $\mathbf{x}_a$. **Batch Normalization** stabilizes deep activations by normalizing across the batch (and spatial dims `(B, H, W)` per channel in `BatchNorm2d`):

$$\mu_B = \frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}} x_i, \qquad \sigma_B^2 = \frac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}}(x_i - \mu_B)^2, \qquad \hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma\hat{x}_i + \beta.$$

> **Source Typo Fixed:** `dl_for_computer_vision/lecture_notes_1.ipynb` C50 places $+\epsilon$ *outside* the square root ($\sqrt{\sigma^2}+\epsilon$). PyTorch and Ioffe & Szegedy (2015) place $\epsilon$ **inside** the square root ($\sqrt{\sigma_B^2 + \epsilon}$) so the gradient $\partial \hat{x}/\partial \sigma_B^2$ stays bounded as $\sigma_B^2 \to 0$. At test time, running exponential moving averages $(\hat{\mu}, \hat{\sigma}^2)$ are frozen (`model.eval()`).

### 2. AlexNet & ResNet: Identity Skip Connections and Bottleneck Efficiency

**AlexNet (2012)** demonstrated that GPU-accelerated matrix multiplications (`im2col` GEMM), ReLU activations, overlapping pooling, Dropout, and data augmentation scaled CNNs to ImageNet (14M+ images, ~20k synsets; ILSVRC 1,000 classes), cutting top-5 error to $15.3\%$ (a $10.8$ percentage-point drop).

**Degradation & Residual Networks (He et al., 2015):** Even with BatchNorm, plain CNNs beyond ~20 layers suffer *training* error degradation (not merely overfitting). A **residual block** reparameterizes a stack of layers $\mathcal{F}(\mathbf{x}; \mathbf{W})$ to learn a *residual* perturbation around the identity mapping:

$$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + \mathcal{F}(\mathbf{x}_\ell; \mathbf{W}_\ell)$$

(with a $1\times 1$ projection shortcut $\mathbf{W}_s \mathbf{x}_\ell$ only when channel count or spatial stride changes). Unrolling across $L - \ell$ blocks gives $\mathbf{x}_L = \mathbf{x}_\ell + \sum_{k=\ell}^{L-1}\mathcal{F}(\mathbf{x}_k; \mathbf{W}_k)$, so the gradient flows directly backward through an unimpeded identity highway:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}_\ell} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L}\left(\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_\ell}\sum_{k=\ell}^{L-1}\mathcal{F}(\mathbf{x}_k; \mathbf{W}_k)\right).$$

Even if the Jacobian products inside the sum vanish or shrink, the additive $\mathbf{I}$ term preserves gradient magnitude back to early layers. **ResNet-50/101/152** achieve deep scale efficiently with **bottleneck blocks**: a $1\times 1$ conv compresses channels $4C \to C$, a $3\times 3$ conv filters in the narrow $C$-channel space, and a final $1\times 1$ conv expands $C \to 4C$ (saving $>16\times$ weights vs. two dense $3\times 3$ convs at width $4C$; see Worked Ex. 17.2).

*(Runtime note `E-P0-22` — `resnet.py:48`: calling `np.stack` over raw COCO JPEGs crashes with `ValueError` because the 32 demo images have 20 distinct resolutions! Always preprocess/resize each PIL image individually to a fixed size before batching with `torch.stack`.)*

### 3. Network in Network ($1\times 1$ Convs), Global Average Pooling & FCN-ResNet50

In classic CNNs (e.g., `SimpleCNN` / `CifarCNN`), flattening the final spatial tensor `(B, C, H, W)` into a dense `nn.Linear(C*H*W, K)` concentrates the majority of parameters in the classifier head and locks the network to a fixed input resolution. **Network in Network (NiN)** replaces flattened fully-connected layers with **$1\times 1$ convolutions**, which act as a shared per-pixel MLP across the channel vector $\mathbf{h}_{:,r,c} \in \mathbb{R}^{C}$:

$$\mathbf{o}_{:,r,c} = \mathbf{W}_{1\times 1}\mathbf{h}_{:,r,c} + \mathbf{b}, \qquad \mathbf{W}_{1\times 1} \in \mathbb{R}^{C_{\mathrm{out}}\times C_{\mathrm{in}}}.$$

**Global Average Pooling (GAP)** then averages each class-specific spatial feature map $F^c \in \mathbb{R}^{H\times W}$ to a single logit $s_c = \frac{1}{HW}\sum_{r,c'} F^c_{r,c'}$—zero trainable classifier parameters, arbitrary spatial input size, and inherent spatial class heatmaps (visualized in `FCNSimple`).

**FCN-ResNet50 Semantic Segmentation:** To upgrade a classification backbone (`ResNet-50`) into a dense per-pixel segmenter (`torchvision.models.segmentation.fcn_resnet50`), remove downsampling strides in stages `layer3`/`layer4` and replace them with **dilated (atrous) convolutions** (dilation $d=2, 4$) to preserve both a large receptive field and an output stride of $8$ (instead of $32$). A $1\times 1$ classifier head outputs per-pixel class logits `(B, C, H/8, W/8)`, which **bilinear interpolation** upsamples back to `(B, C, H, W)` (trained on the 21-class Pascal VOC + background subset overlapping COCO).

### 4. Grad-CAM Salience Attribution

Given a trained CNN with final convolutional feature maps $\mathbf{A}^k \in \mathbb{R}^{H_f \times W_f}$ ($k=1,\dots,K$) and a target class score $s_c$ (pre-softmax logit for class $c$), **Grad-CAM** (Selvaraju et al., 2017) computes the importance weight $\alpha_k^c$ for feature map $k$ by spatially global-average-pooling the gradient:

$$\alpha_k^c = \frac{1}{H_f W_f} \sum_{i=1}^{H_f}\sum_{j=1}^{W_f} \frac{\partial s_c}{\partial A^k_{ij}}, \qquad L_{\mathrm{Grad\text{-}CAM}}^c = \operatorname{ReLU}\!\left(\sum_{k=1}^K \alpha_k^c \mathbf{A}^k\right).$$

The ReLU discards features that *decrease* the target score (i.e., evidence for competing classes). The low-resolution map $L_{\mathrm{Grad\text{-}CAM}}^c$ is normalized to $[0, 1]$ and bilinearly upsampled to the input resolution.

**Special case — GAP linear head:** When $s_c = \sum_k w_k^c \cdot \frac{1}{H_f W_f}\sum_{i,j} A^k_{ij}$, we have $\frac{\partial s_c}{\partial A^k_{ij}} = \frac{w_k^c}{H_f W_f}$, so $\alpha_k^c = \frac{w_k^c}{H_f W_f} \propto w_k^c$ (recovering Class Activation Mapping, **CAM**, exactly).

> **Source Note — `salience.py` uses $-\mathcal{L}_{\mathrm{CE}}$ instead of $s_c$:** `dl_for_computer_vision/salience.py` backpropagates `loss = F.cross_entropy(out, t)` and multiplies feature maps by **`-pooled_grads[i]`**. Since $-\mathcal{L}_{\mathrm{CE}} = \ln p_t = s_t - \ln\sum_{j} e^{s_j}$, differentiating gives $\frac{\partial (-\mathcal{L}_{\mathrm{CE}})}{\partial s_j} = \delta_{jt} - p_j$, which pushes *down* competing classes $j \neq t$ in addition to pushing *up* class $t$ (scaling the target-class term by $1 - p_t$ in a linear head). For standard Grad-CAM, differentiate the **raw target logit $s_c$** directly (so confident predictions with $p_t \to 1$ do not produce vanishing gradients!).

### 5. Detection Taxonomy & YOLO Single-Stage Object Detection

Dense scene understanding splits into four progressively richer tasks:
- **Classification:** one label vector for the entire image.
- **Semantic segmentation:** per-pixel class label (merges distinct instances of the same class into one blob).
- **Object detection / Instance segmentation:** separate bounding box (or pixel mask) + class label + confidence score per object *instance*.
- **Panoptic segmentation:** unified labeling assigning every pixel either a semantic *"stuff"* class (sky, road) or a distinct *"thing"* instance ID (person #1, person #2).

**YOLO (You Only Look Once):** Instead of generating region proposals in two stages, YOLO divides the image into an $S \times S$ spatial grid and runs a single convolutional pass (`ResNet`/CSP backbone + neck) where each grid cell predicts $B_{\mathrm{box}}$ bounding boxes $(x, y, w, h, c_{\mathrm{obj}})$ and $C$ class probabilities. Training minimizes a multi-task loss combining bounding-box localization error (CIoU / MSE on box centers and $\sqrt{w}, \sqrt{h}$ so small boxes are penalized more heavily than large ones), objectness loss (BCE, down-weighted on empty cells), and classification cross-entropy. At inference, boxes below confidence threshold `conf` are filtered, and **Non-Maximum Suppression (NMS)** greedily retains the highest-scoring box while suppressing overlapping boxes of the same class whose $\mathrm{IoU} > \tau_{\mathrm{nms}}$. Modern **YOLO11n** (`ultralytics`) replaces fixed anchor boxes with anchor-free decoupled detection heads and fast GPU/edge inference.

### 6. FaceNet Semi-Hard Triplet Loss & Targeted $L_2$ Adversarial Attacks

**FaceNet & Open-Set Recognition (`facenet.py`):** Classification predicts a fixed closed set of classes; face recognition is an *open-set* metric problem ("are these two photos the same identity?"). `FaceNet` freezes a pretrained `ResNet-50` backbone and trains a lightweight MLP head projecting onto $\mathbb{S}^{d-1}$ (`F.normalize(out, dim=1)`).

Using Euclidean distance $d_{ap} = \|\mathbf{z}_a - \mathbf{z}_p\|_2$ and $d_{an} = \|\mathbf{z}_a - \mathbf{z}_n\|_2$ with margin $m > 0$, every triplet $(a, p, n)$ falls into one of three regimes:
1. **Easy triplet:** $d_{an} > d_{ap} + m \implies \mathcal{L} = 0$ (zero gradient; wastes compute).
2. **Semi-hard triplet:** $d_{ap} < d_{an} < d_{ap} + m$ (negative is *further* than positive, yet still inside the margin violation band $\mathcal{L} > 0$). Stable, informative gradients!
3. **Hard triplet:** $d_{an} < d_{ap}$ (negative is *closer* than positive; early in training, hard triplets often correspond to mislabeled/occluded faces and cause **embedding collapse** to a single point $\mathbf{z}\equiv \mathbf{c}$).

> **CRITICAL BUG FIXED (`E-P0-22` — `facenet.py:164`):** The upstream code writes:
> ```python
> metric = ap - an + alpha
> valid = (metric > 0 & (ap < an))   # BUG!
> ```
> In Python, bitwise `&` has **higher operator precedence** than comparison `>`! Thus Python parses this as `metric > (0 & (ap < an))`, which simplifies to **`metric > 0`** because `0 & anything == 0`. That completely **disables semi-hard negative filtering** and feeds all hard triplets into training. The required fix adds explicit parentheses:
> ```python
> valid = (metric > 0) & (ap < an)   # FIXED: true semi-hard regime
> ```
> Also note the source mismatch: `lecture_notes_1.ipynb` C81 writes *squared* $L_2$ ($\|\mathbf{z}_a-\mathbf{z}_p\|_2^2 - \|\mathbf{z}_a-\mathbf{z}_n\|_2^2 + m$), while `facenet.py:161–162` computes *unsquared* `torch.linalg.norm(..., dim=1)`. Whichever variant you choose, document it explicitly and tune $m$ accordingly (e.g., $m=0.2$ squared vs. $m=0.7$ unsquared).

**Targeted Iterative $L_2$ Adversarial Attacks (`adversarial.py`):** Treating a trained classifier $f_{\boldsymbol{\theta}}$ as fixed and optimizing the *input image* $\mathbf{x} \in [x_{\min}, x_{\max}]^{C\times H\times W}$ toward a wrong target class $t_{\mathrm{adv}}$ solves the constrained objective:

$$\min_{\mathbf{x}\in[x_{\min}, x_{\max}]^{CHW}} \; \mathcal{L}_{\mathrm{CE}}\!\bigl(f_{\boldsymbol{\theta}}(\mathbf{x}),\, t_{\mathrm{adv}}\bigr) + \lambda_{\mathrm{adv}}\|\mathbf{x} - \mathbf{x}_0\|_2^2,$$

updated by projected gradient descent (SGD on MNIST with $\lambda_{\mathrm{adv}}=0.01, \eta=0.01$; Adam on ResNet-50 `panda -> soccer ball` with $\lambda_{\mathrm{adv}}=0.4$). *(Doc mismatch note: `dl_for_computer_vision`'s `README.md`/`Plan.md` describe `adversarial.py` as FGSM, which takes a single $L_\infty$ sign step $\mathbf{x}_0 \pm \varepsilon\operatorname{sign}(\nabla_{\mathbf{x}}\mathcal{L})$; the actual code implements **iterative $L_2$-regularized targeted PGD/Adam**.)*

---

### Worked Example 17.2 — Exact Parameter Counts, Grad-CAM, Semi-Hard Bug (`E-P0-22`) & Adversarial Step

1. **Parameter counts (`cnn.py` exact architectures):**
   - `SimpleCNN` (`Conv2d(1,9,5)` + `Linear(9*24*24, 10)`): conv $= 9(1\cdot 25) + 9 = 234$; FC $= 5{,}184\cdot 10 + 10 = 51{,}850$; **total $= 52{,}084$** ($99.5\%$ in FC!).
   - `PoolingCNN` (`Conv2d(1,9,5)` + `MaxPool2d(2,2)` + `Linear(9*12*12, 10)`): conv $= 234$; FC $= 1{,}296\cdot 10 + 10 = 12{,}970$; **total $= 13{,}204$** (**$4.00\times$** FC weight reduction).
   - `CifarCNN` (`3→32→32→64` $5\times 5$ convs + `Linear(1024,64)` + `Linear(64,10)`): convs $= 2{,}432 + 25{,}632 + 51{,}264 = 79{,}328$; FC $= 65{,}600 + 650 = 66{,}250$; **total $= 145{,}578$**.
   - `FCNSimple` (replaces FC with $1\times 1$ convs `64→128→10` + GAP): `c1=2,432`, `c3=25,632`, `c5=51,264`, `c7=8,320`, `c9=1,290`; **total $= 88{,}938$** (matches `lecture_notes_2` C41 exactly!).
   - **ResNet-50 bottleneck** (`256→64→64→256`, bias-free): $256\cdot 64 + 64^2\cdot 9 + 64\cdot 256 = 16{,}384 + 36{,}864 + 16{,}384 =$ **$69{,}632$** weights vs. two $3\times 3$ convs at width $256$: $2\cdot 256^2\cdot 9 =$ **$1{,}179{,}648$** weights (**$16.94\times$** fewer weights!).

2. **Grad-CAM ($2\times 2$, 2-channel GAP head):** Let $\mathbf{A}^1 = \begin{bmatrix}2&0\\1&1\end{bmatrix}$ (GAP $=1.0$), $\mathbf{A}^2 = \begin{bmatrix}0&3\\1&0\end{bmatrix}$ (GAP $=1.0$), class-0 weights $\mathbf{w}^0 = (2, -1)^\top$, and class-1 logit $s_1 = 0$. Then $s_0 = 1.0$, $p_0 = e/(e+1) = 0.731059$, $1-p_0 = 0.268941$.
   - Raw-logit Grad-CAM weights: $\boldsymbol{\alpha}^{\mathrm{logit}} = \mathbf{w}^0/4 = (0.5, -0.25) \implies \sum_k \alpha_k \mathbf{A}^k = \begin{bmatrix}1.0&-0.75\\0.25&0.5\end{bmatrix} \xrightarrow{\mathrm{ReLU}} \begin{bmatrix}1.0&0.0\\0.25&0.5\end{bmatrix}$ (max-normalized: same matrix).
   - $-\mathcal{L}_{\mathrm{CE}}$ weights (`salience.py`): $\boldsymbol{\alpha}^{\mathrm{CE}} = (1-p_0)\boldsymbol{\alpha}^{\mathrm{logit}} = (0.134471, -0.067235)$. Although the normalized map happens to match for a single-layer linear head, the raw gradient magnitude shrinks by $1-p_0 \to 0$ as the network becomes confident.

3. **FaceNet semi-hard mining bug (`E-P0-22`, unit circle, unsquared $L_2$, $m = 0.7$):**

   | Regime | Angles $(\theta_a, \theta_p, \theta_n)$ | $d_{ap}$ | $d_{an}$ | $d_{ap}-d_{an}+0.7$ | Loss (unsquared) | Loss (squared) | Bug `m > 0 & (ap<an)` | Fixed `(m>0) & (ap<an)` |
   |---|---:|---:|---:|---:|---:|---:|---|---|
   | Easy | $(0, 0.2, 1.5)$ | $0.199667$ | $1.363278$ | $-0.463611$ | $0.000000$ | $0.000000$ | `False` | `False` |
   | Semi-hard | $(0, 0.3, 0.8)$ | $0.298876$ | $0.778837$ | $+0.220040$ | $0.220040$ | $0.182740$ | `True` | **`True`** |
   | Hard | $(0, 0.8, 0.3)$ | $0.778837$ | $0.298876$ | $+1.179960$ | $1.179960$ | $1.217260$ | **`True` (BUG!)** | **`False`** |

4. **One-step targeted $L_2$ adversarial update:** Linear 2-class model $z_0 = x_1$, $z_1 = -x_1 + 2x_2$ starting at $\mathbf{x}_0 = (1, 0)^\top$ ($\mathbf{p}_{\mathrm{init}} = [0.880797, 0.119203]$, predicting class $0$). Targeting $t_{\mathrm{adv}}=1$ with $\lambda_{\mathrm{adv}}=0.4, \eta=0.25$:
   $$\nabla_{\mathbf{x}}\mathcal{L}_{\mathrm{CE}}(\mathbf{x}_0) = \begin{bmatrix}p_0 + (p_1-1)(-1)\\ 2(p_1-1)\end{bmatrix} = \begin{bmatrix}1.761594\\-1.761594\end{bmatrix}, \qquad \mathbf{x}_1 = \mathbf{x}_0 - 0.25\nabla_{\mathbf{x}}\mathcal{L}_{\mathrm{CE}} = \begin{bmatrix}0.559601\\0.440399\end{bmatrix}.$$
   With tiny perturbation $\|\mathbf{x}_1 - \mathbf{x}_0\|_2 = 0.622818$, target probability jumps from $11.9\%$ to $44.1\%$ ($\mathbf{p}_{\mathrm{after}} = [0.559321, 0.440679]$) and total objective drops from $2.126928$ to $0.974599$.

---

## `17.2` 2D Fourier INRs, Vision Transformers (`[CLS]` Attention), OpenCLIP & DINOv2 ($\mathcal{L}_{\mathrm{DINO}}, \mathcal{L}_{\mathrm{iBOT}}$)

### 1. 1D & 2D Fourier Positional Encodings and Implicit Neural Representations (INRs)

Standard coordinate-based ReLU MLPs exhibit **spectral bias**: they converge rapidly to low-frequency smooth functions and fail to fit sharp edges or high-frequency oscillations (e.g., fitting $y = 2 + \sin(\pi x) + \frac{1}{2}\sin(2\pi x) - \frac{1}{5}\cos(5\pi x)$ or mapping pixel coordinates $(x, y) \mapsto (R, G, B)$ for an image `cat.jpg`). Augmenting coordinates with **Fourier features** maps low-dimensional coordinates into a high-frequency harmonic basis so an MLP acts as an **Implicit Neural Representation (INR)**:

- **1D Fourier encoding (`transformers_model.py:28–33`):**
  $$\gamma_{1\mathrm{D}}(x) = \bigl[\tfrac{1}{1}\cos(\pi x),\, \dots,\, \tfrac{1}{D}\cos(D\pi x),\; \tfrac{1}{1}\sin(\pi x),\, \dots,\, \tfrac{1}{D}\sin(D\pi x)\bigr]^\top \in \mathbb{R}^{2D}.$$
- **2D Fourier encoding (`transformers_model.py:36–48`):** For log-spaced frequencies $b_i = 2^{i\sigma_{\max}/(E-1)}$ ($i=0,\dots,E-1$, where $E = P/2$ for axis-aligned $\mathbf{B} \in \mathbb{R}^{2\times 2E}$),
  $$\gamma_{2\mathrm{D}}(x, y) = \bigl[\cos(\pi \mathbf{B}^\top\mathbf{x}),\; \sin(\pi \mathbf{B}^\top\mathbf{x})\bigr]^\top, \qquad \mathbf{x} = (x, y)^\top.$$
  *(Source note: `lecture_notes_2.ipynb` C30 writes $f_i = 2^{i\sigma/D}-1$, whereas `transformers_model.py:41` actually uses `2. ** torch.linspace(0, max_log_scale, embedding_size)` — without `-1`, so lowest frequency is $1$ rather than $0$ DC.)*

For sequence tokens at discrete index $i$, the sinusoidal positional encoding (`SequencePosition`) uses geometric wavelengths $\omega_k = 10000^{-2k/D}$: $\mathrm{PE}(i) = [\sin(i\omega_k), \cos(i\omega_k)]$, enabling linear relative-shift transformations.

### 2. Vision Transformers (ViT), `[CLS]` Attention, LayerNorm (`E-P0-22`), GELU & Patch Quantization

**Patchification & `[CLS]` Token:** Unlike CNNs, a **Vision Transformer (ViT)** (Dosovitskiy et al., 2021) processes an image $I \in \mathbb{R}^{C \times H \times W}$ by splitting it into $T = (H/P)(W/P)$ non-overlapping $P\times P$ patches flattened to $\mathbf{x}_p \in \mathbb{R}^{P^2 C}$. A linear projection $\mathbf{E} \in \mathbb{R}^{D \times P^2 C}$ maps each patch to a $D$-dimensional token; a learnable **`[CLS]` token** $\mathbf{z}_{\mathrm{cls}} \in \mathbb{R}^D$ is prepended, and positional encodings $\mathbf{P}_{\mathrm{pos}} \in \mathbb{R}^{(T+1)\times D}$ are added:

$$\mathbf{Z}_0 = \bigl[\mathbf{z}_{\mathrm{cls}};\; \mathbf{E}\mathbf{x}_1;\; \dots;\; \mathbf{E}\mathbf{x}_T\bigr] + \mathbf{P}_{\mathrm{pos}} \in \mathbb{R}^{(T+1)\times D}.$$

**Scaled Dot-Product Attention (SDPA) & Multi-Head Self-Attention (MHSA):** Given token matrix $\mathbf{Z} \in \mathbb{R}^{(T+1)\times D}$ and $h$ heads with head dimension $d_k = D/h$, each head projects $\mathbf{Q} = \mathbf{Z}\mathbf{W}_Q$, $\mathbf{K} = \mathbf{Z}\mathbf{W}_K$, $\mathbf{V} = \mathbf{Z}\mathbf{W}_V \in \mathbb{R}^{(T+1)\times d_k}$ and computes:

$$\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \underbrace{\operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)}_{\mathbf{A} \in \mathbb{R}^{(T+1)\times (T+1)}} \mathbf{V}.$$

Dividing by $\sqrt{d_k}$ keeps pre-softmax dot products at $\mathcal{O}(1)$ variance (for unit-variance independent entries of $\mathbf{q}, \mathbf{k}$, $\mathrm{Var}(\mathbf{q}^\top\mathbf{k}) = d_k$), preventing softmax saturation and vanishing gradients. Heads are concatenated and linearly projected back to $\mathbb{R}^D$. The first row of $\mathbf{A}$ excluding self-attention, $\mathbf{A}_{:,0,1:} \in \mathbb{R}^{h \times T}$, forms the **`[CLS]` attention map**, revealing which spatial patches the transformer queries for classification.

**Encoder Block, LayerNorm (`E-P0-22`) & GELU:** Each `TransformerBlock` pairs MHSA and a 2-layer position-wise MLP (expansion factor `mlp_ratio=4`) with residual connections and **Layer Normalization** across the $D$ feature channels *independently per token*:

$$\mu_t = \frac{1}{D}\sum_{d=1}^D y_{t,d}, \qquad \sigma_t = \sqrt{\frac{1}{D}\sum_{d=1}^D (y_{t,d} - \mu_t)^2}, \qquad \hat{y}_{t,d} = \gamma_d \frac{y_{t,d} - \mu_t}{\sqrt{\sigma_t^2 + \epsilon}} + \beta_d.$$

> **CRITICAL MATH ERRATUM FIXED (`E-P0-22` — `lecture_notes_2.ipynb` C35):** The upstream notebook writes $\sigma_d = \sqrt{\frac{1}{N}(\sum_i y_d^i - \mu_d)^2}$, placing the square **outside** the summation (and averaging over $N$ instead of channel dim $D$). Putting the square outside the sum computes either $\sqrt{(N-1)^2\mu^2/N}$ or literally $0$ (if parentheses wrap $y_d^i - \mu_d$, since centered deviations always sum to zero!), destroying normalization.

Transformers typically use the **GELU** activation (Hendrycks & Gimpel, 2016), weighting each input $x$ by its standard normal CDF:

$$\operatorname{GELU}(x) = x\,P(X \le x) = x\,\Phi(x) = \frac{x}{2}\left[1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right].$$

**Post-LN vs. Pre-LN:** `transformers_model.py` uses Post-LN ($\mathrm{LN}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$), matching the original 2017 Transformer. Modern large ViTs (and DINOv2) prefer **Pre-LN** ($\mathbf{x} + \operatorname{Sublayer}(\mathrm{LN}(\mathbf{x}))$) for smoother residual gradient flow without aggressive learning-rate warmup.

**Inductive Bias & Scaling (`CIFAR-10` CNN vs. ViT):** CNNs hard-code locality and translation equivariance, so on small datasets (e.g., CIFAR-10 without heavy augmentation), `FCNSimple` (**$88{,}938$** params) outperforms a from-scratch 6-layer, 4-head, $D=128$ ViT (**$1{,}197{,}322$** params — $13.46\times$ larger!). However, because self-attention has global receptive field from layer 1 and minimal geometric constraints, ViT **scales dramatically better with massive pretraining data**: fine-tuning an ImageNet-21k (14.2M images, 21,841 classes) pretrained ViT reaches ~$98.5\%$ on CIFAR-10 (`lecture_notes_2` C41).

**Discrete Patch Quantization (`patch_clustering.py`):** While encoder-only ViTs use continuous linear patch embeddings, decoder-only generative vision models (image GPTs) benefit from a discrete vocabulary built via $k$-means clustering (e.g., $200{,}000$ random $4\times 4$ patches clustered into $K=128$ tokens), evaluated by Peak Signal-to-Noise Ratio:

$$\mathrm{PSNR} = -10\log_{10}(\mathrm{MSE}) \quad [\text{dB}] \qquad (\text{for pixels scaled to } [0, 1]).$$

### 3. OpenCLIP: Dual-Encoder Contrastive Pretraining & Zero-Shot Classification

**CLIP** (Contrastive Language–Image Pre-training; OpenCLIP open-source reproduction) trains an **image encoder** $f_I$ (e.g., ViT-B/32) and a **text encoder** $f_T$ (causal/encoder Transformer) jointly on $N$ paired image–caption examples $\{(\mathbf{x}_i, \mathbf{t}_i)\}$ (400M pairs in OpenAI CLIP; LAION-2B in OpenCLIP `laion2b_s34b_b79k`).

Both encoders project into a shared $D$-dimensional embedding space and $L_2$-normalize:

$$\mathbf{u}_i = \frac{f_I(\mathbf{x}_i)}{\|f_I(\mathbf{x}_i)\|_2}, \qquad \mathbf{v}_j = \frac{f_T(\mathbf{t}_j)}{\|f_T(\mathbf{t}_j)\|_2}, \qquad S_{ij} = \mathbf{u}_i^\top \mathbf{v}_j \in [-1, 1].$$

For a batch of $B$ matched pairs with learnable temperature $\tau > 0$ (logit scale $1/\tau$, typically initialized around $14.3$ and capped at $100$), CLIP minimizes the **symmetric InfoNCE loss** (average of image-to-text and text-to-image cross-entropy over the $B$ candidates, in **nats**):

$$\mathcal{L}_{\mathrm{CLIP}} = \frac{1}{2B}\sum_{i=1}^B \left[ -\ln\frac{\exp(S_{ii}/\tau)}{\sum_{j=1}^B \exp(S_{ij}/\tau)} - \ln\frac{\exp(S_{ii}/\tau)}{\sum_{j=1}^B \exp(S_{ji}/\tau)} \right].$$

At random initialization with unaligned encoders ($S_{ij} \approx 0$), $\mathcal{L}_{\mathrm{CLIP}} \approx \ln B$, which explains why contrastive pretraining benefits strongly from huge batch sizes ($B = 32{,}768$ in OpenAI CLIP $\implies \ln B \approx 10.40$ nats of negative contrast).

**Zero-Shot Classification:** To classify an unseen image $\mathbf{x}$ across arbitrary text labels $\{c_1, \dots, c_K\}$ without fine-tuning, embed prompt templates (e.g., `"a photo of a {label}"`) into $\{\mathbf{v}_k\}_{k=1}^K$ and compute:

$$P(y = k \mid \mathbf{x}) = \frac{\exp(\mathbf{u}^\top \mathbf{v}_k / \tau)}{\sum_{j=1}^K \exp(\mathbf{u}^\top \mathbf{v}_j / \tau)}.$$

> **Factual Erratum Fixed (`E-P0-22` — `lecture_notes_2.ipynb` C60):** The upstream notebook states *"CLIP is a state of the art VLM which is able to produce images from text prompts and vice versa."* **False!** CLIP is a **discriminative dual-encoder contrastive representation model** that only outputs normalized embeddings and cosine similarity scores—it contains **no image decoder and no text decoder**, so it *cannot* generate images or free-form captions (though frozen CLIP encoders are commonly used to *condition* separate generative models such as diffusion models).

### 4. DINOv2: Self-Supervised Distillation ($\mathcal{L}_{\mathrm{DINO}}$ & $\mathcal{L}_{\mathrm{iBOT}}$)

**DINOv2** (Oquab et al., 2023) learns general-purpose dense and global visual features from **pure unlabelled images** using a **student–teacher self-distillation** architecture. The student ($\boldsymbol{\theta}_s$) is updated by SGD, while the teacher ($\boldsymbol{\theta}_t$) receives no gradients and tracks an **exponential moving average (EMA)** of student weights:

$$\boldsymbol{\theta}_t \leftarrow \mu_{\mathrm{ema}}\,\boldsymbol{\theta}_t + (1 - \mu_{\mathrm{ema}})\,\boldsymbol{\theta}_s \qquad (\mu_{\mathrm{ema}} \approx 0.996 \to 1).$$

**Preventing trivial collapse:** Without constraints, student and teacher could collapse to identical uniform or constant one-hot outputs. DINO prevents both failure modes via **centering** (subtracting a running EMA mean vector $\mathbf{c}$ from teacher logits, preventing one prototype from dominating) and **sharpening** (setting a low teacher temperature $\tau_t \ll \tau_s$, e.g., $\tau_t = 0.04$ vs. $\tau_s = 0.1$, preventing uniform collapse):

$$p_t^{(k)} = \frac{\exp\!\bigl((g_{\boldsymbol{\theta}_t}(\mathbf{x})_k - c_k)/\tau_t\bigr)}{\sum_{j=1}^K \exp\!\bigl((g_{\boldsymbol{\theta}_t}(\mathbf{x})_j - c_j)/\tau_t\bigr)}, \qquad p_s^{(k)} = \frac{\exp\!\bigl(g_{\boldsymbol{\theta}_s}(\mathbf{x}')_k / \tau_s\bigr)}{\sum_{j=1}^K \exp\!\bigl(g_{\boldsymbol{\theta}_s}(\mathbf{x}')_j / \tau_s\bigr)}.$$

DINOv2 trains with **multi-crop augmentations** (2 global crops visible to teacher & student + several smaller distorted local crops seen *only* by the student) using two complementary cross-entropy losses (in **nats**):

1. **Image-level DINO loss** (matches global `[CLS]` prototype distributions across distinct views):
   $$\mathcal{L}_{\mathrm{DINO}} = -\sum_{k=1}^K p_t^{(k)} \ln p_s^{(k)} = H(p_t) + D_{\mathrm{KL}}(p_t \| p_s).$$
2. **Patch-level iBOT loss** (masks random patch positions $i \in \mathcal{M}$ in the student while keeping them visible to the teacher; forces spatial token alignment for dense tasks like segmentation and depth, adding ~3% dense accuracy):
   $$\mathcal{L}_{\mathrm{iBOT}} = -\frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\sum_{k=1}^K p_{t,i}^{(k)} \ln p_{s,i}^{(k)}.$$

*(A KoLeo uniform-sphere regularizer is additionally used in the full DINOv2 paper to spread embeddings evenly.)* **Emergent semantic part correspondence:** Running a two-stage PCA on frozen DINOv2 patch tokens (`x_norm_patchtokens`) — first PCA + 2-cluster $k$-means to separate foreground from background, then 3-component PCA on foreground patches only mapped to RGB — reveals consistent object parts (ears, snout, legs) aligned across distinct images without any pixel labels! *(API version note: `dino.py` uses `torchvision.io.decode_image`, introduced in `torchvision>=0.19`, contradicting `requirements.txt`'s `>=0.15`.)*

### 5. Feed-Forward 3D Vision Survey: VGGT (2025)

Connecting back to **Chapter 16 (`M16`)**: classical Structure-from-Motion (SfM) chains local feature extraction (Harris/SIFT), 8-point $\mathbf{E}/\mathbf{F}$ estimation, triangulation, and iterative bundle adjustment. The **Visual Geometry Grounded Transformer (VGGT)** (Wang et al., 2025; surveyed in `lecture_notes_2` C58–C59) replaces that multi-stage pipeline with a single feed-forward forward pass:
1. Input views are patchified using a frozen/pretrained **DINOv2** backbone; a learnable camera token is appended per view.
2. **24 alternating-attention layers** alternate *frame-wise self-attention* (within each image) and *global self-attention* (across all images).
3. Lightweight heads decode **over-complete** 3D outputs jointly supervised during training: camera intrinsics/extrinsics (`4` self-attention layers + linear head), per-pixel depth maps, dense 3D point maps, and tracking features via a **Dense Prediction Transformer (DPT)** head. Multi-view predictions finish in under one second without iterative bundle adjustment.

*(Responsible AI note from `lecture_notes_2` C74: OpenAI CLIP's 400M-pair pretraining consumed 30 days on 592 V100 GPUs — roughly \$1M of cloud compute — contrasting sharply with the ~12 W human visual system and motivating efficient transfer learning and self-supervised fine-tuning.)*

---

### Worked Example 17.3 — ViT Exact Parameter Count, LayerNorm Bug (`E-P0-22`), GELU, OpenCLIP & DINOv2

1. **Exact CIFAR-10 ViT parameter count (`transformers_model.py`, $P=4\Rightarrow T=64$, $D=128$, $L=6$, $h=4$, `mlp_ratio=4`, $C=10$):**
   - Patch projection `Linear(48, 128)`: $48\cdot 128 + 128 = 6{,}272$; `[CLS]` token: $128$.
   - Per `TransformerBlock`: MHSA (`q, k, v, out` = $4(128^2 + 128) = 66{,}048$) + MLP ($128\cdot 512 + 512 + 512\cdot 128 + 128 = 131{,}712$) + 2 LayerNorms ($2\cdot 2\cdot 128 = 512$) $= 198{,}272$.
   - 6 blocks: $6 \times 198{,}272 = 1{,}189{,}632$; classification head `Linear(128, 10)`: $1{,}290$.
   - **Total:** $6{,}272 + 128 + 1{,}189{,}632 + 1{,}290 =$ **`1,197,322`** — matching `lecture_notes_2` C41 *to the exact integer* (**$13.46\times$** larger than `FCNSimple`'s `88,938`!).

2. **LayerNorm bug (`E-P0-22`) on $\mathbf{y} = (1, 2, 3, 4)^\top$ ($\mu = 2.5$):**
   - True variance: $\sigma^2 = \frac{1}{4}[(-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2] = 1.250000 \implies \sigma = \mathbf{1.118034}$, normalized $\hat{\mathbf{y}} = [-1.341641, -0.447214, +0.447214, +1.341641]$.
   - Buggy $\sqrt{\frac{1}{N}(\sum_i y_i - \mu)^2} = \sqrt{(10-2.5)^2/4} =$ **`3.750000`**; or if parenthesized as $\sqrt{\frac{1}{N}(\sum_i (y_i - \mu))^2} =$ **`0.000000`** (division by $\epsilon$!).

3. **Exact GELU values:**
   | $x$ | $-2.0$ | $-1.0$ | $0.0$ | $+1.0$ | $+2.0$ |
   |---|---:|---:|---:|---:|---:|
   | $\Phi(x)$ | $0.022750$ | $0.158655$ | $0.500000$ | $0.841345$ | $0.977250$ |
   | $\operatorname{GELU}(x)$ | $-0.045500$ | $-0.158655$ | $0.000000$ | $+0.841345$ | $+1.954500$ |

4. **OpenCLIP $3\times 3$ batch similarity matrix:**
   $$\mathbf{S} = \begin{bmatrix} 0.32 & 0.10 & 0.05 \\ 0.08 & 0.28 & 0.12 \\ 0.04 & 0.09 & 0.35 \end{bmatrix}.$$
   - At $1/\tau = 10$: $\mathcal{L}_{I\to T} = 0.189050$, $\mathcal{L}_{T\to I} = 0.184876$, **$\mathcal{L}_{\mathrm{CLIP}} = 0.186963$ nats**; row 0 zero-shot probabilities $[0.848890, 0.094060, 0.057050]$.
   - At $1/\tau = 100$ (sharper CLIP inference scale): row 0 probabilities become $[1.000000, 2.79\times 10^{-10}, 1.88\times 10^{-12}]$, and **$\mathcal{L}_{\mathrm{CLIP}} = 2.26\times 10^{-8}$ nats** (showing how strongly $1/\tau = 100$ sharpens small cosine differences!).

5. **DINOv2 centering + sharpening ($K=4$ prototypes, $\tau_t = 0.04$, $\tau_s = 0.1$, center $\mathbf{c} = [0.10, 0.10, 0.05, 0.05]$):**
   - Global/`[CLS]` (and masked patch 1): teacher $\mathbf{g}_t = [0.18, 0.14, 0.08, 0.04]$, student $\mathbf{g}_s = [0.25, 0.10, -0.05, -0.15]$:
     $$p_t = [0.568252,\, 0.209048,\, 0.162807,\, 0.059893], \qquad p_s = [0.774454,\, 0.172804,\, 0.038558,\, 0.014185].$$
     $$\mathcal{L}_{\mathrm{DINO}} = -\sum_k p_t^{(k)}\ln p_s^{(k)} = \mathbf{1.297163\text{ nats}} = \underbrace{1.112507}_{H(p_t)} + \underbrace{0.184656}_{D_{\mathrm{KL}}(p_t\|p_s)}.$$
   - Second masked patch: $\mathbf{g}_{t,2} = [0.06, 0.20, 0.15, 0.03]$, $\mathbf{g}_{s,2} = [-0.05, 0.30, 0.10, -0.10]$ gives $p_{t,2} = [0.014518, 0.480773, 0.480773, 0.023936]$, $p_{s,2} = [0.025508, 0.844703, 0.114318, 0.015471]$, $\mathcal{L}_{\mathrm{iBOT},2} = 1.276874$ nats, and mean **$\mathcal{L}_{\mathrm{iBOT}} = 1.287019$ nats**.

---

## `17.3` Transfer Learning on Imbalanced Data & Semi-Supervised Patch-Rotation Pretraining (Oxford-IIIT Pet)

### 1. Transfer Learning & Geographic Split Leakage on Imbalanced Data (CCT20)

The Caltech Camera Traps (`CCT20`) benchmark (`comp0137/cs-labs/09_CNN/Practical10.ipynb`) classifies 15 wildlife species under **severe class imbalance** (e.g., *badger* and *deer* are heavily underrepresented) and **domain shift**:
- **Geographic vs. random split (`Task 2C`):** When images from the *same camera location* appear in both train and test (`cct20_labels_random.json`), a deep CNN achieves artificially high accuracy by memorizing static backgrounds (rocks, branches) rather than animals. Evaluating on *unseen camera locations* (`cct20_labels.json`) exposes true generalization.
- **Scratch vs. ImageNet transfer learning:** Replacing `model.fc = nn.Linear(num_ftrs, 15)` on an ImageNet-pretrained `ResNet18(weights=ResNet18_Weights.DEFAULT)` *(replaces deprecated `pretrained=True`, `E-P1-06`)* reuses low-/mid-level edge, texture, and shape filters, dramatically outperforming random initialization on small/low-resolution (`32×32` or `128×128`) wildlife splits.
- **Micro vs. macro accuracy:** Overall Top-1 (**micro**) accuracy weights every image equally, so dominating species mask collapse on rare species. Always report **per-class accuracy** and **macro-averaged** accuracy/F1 (equal weight per class) or class-weighted cross-entropy.
- **DataLoader safety (`E-P0-27`):** `dataset.py` sets `op['img'] = None` when an image fails to open, which crashes PyTorch's default `default_collate` with `TypeError`. Either skip unreadable paths during `__init__` or pass a custom `collate_fn` filtering `None` entries.

### 2. ResNet-50 MixUp & the $\mathrm{Beta}(1,1) \equiv \mathcal{U}(0,1)$ Experimental Flaw (`E-P0-34`)

**MixUp** (Zhang et al., 2018) regularizes deep classifiers by constructing convex combinations of random sample pairs $(\mathbf{x}_i, y_i)$ and $(\mathbf{x}_{\pi(i)}, y_{\pi(i)})$ within a mini-batch using mixing coefficient $\lambda_{\mathrm{mix}} \in [0, 1]$:

$$\tilde{\mathbf{x}}_i = \lambda_{\mathrm{mix}}\,\mathbf{x}_i + (1 - \lambda_{\mathrm{mix}})\,\mathbf{x}_{\pi(i)}, \qquad \mathcal{L}_{\mathrm{MixUp}} = \lambda_{\mathrm{mix}}\,\mathcal{L}_{\mathrm{CE}}\!\bigl(f(\tilde{\mathbf{x}}_i), y_i\bigr) + (1 - \lambda_{\mathrm{mix}})\,\mathcal{L}_{\mathrm{CE}}\!\bigl(f(\tilde{\mathbf{x}}_i), y_{\pi(i)}\bigr).$$

Because cross-entropy is linear in the one-hot target vector, interpolating the losses equals cross-entropy against the soft mixed target $\lambda_{\mathrm{mix}}\mathbf{y}_i + (1-\lambda_{\mathrm{mix}})\mathbf{y}_{\pi(i)}$.

**Symmetric Beta vs. Uniform distribution:** The symmetric $\mathrm{Beta}(\alpha_{\mathrm{mix}}, \alpha_{\mathrm{mix}})$ PDF on $(0, 1)$ is:

$$p(\lambda_{\mathrm{mix}}) = \frac{\lambda_{\mathrm{mix}}^{\alpha_{\mathrm{mix}}-1}(1-\lambda_{\mathrm{mix}})^{\alpha_{\mathrm{mix}}-1}}{B(\alpha_{\mathrm{mix}}, \alpha_{\mathrm{mix}})}, \qquad \mathbb{E}[\lambda_{\mathrm{mix}}] = \frac{1}{2}, \qquad \mathrm{Var}[\lambda_{\mathrm{mix}}] = \frac{1}{4(2\alpha_{\mathrm{mix}} + 1)}.$$

- For $\alpha_{\mathrm{mix}} < 1$ (e.g., $\alpha_{\mathrm{mix}} = 0.4$ or $0.2$), the PDF is **U-shaped**, concentrating mass near $0$ and $1$ so mixed images stay close to real data points with occasional strong interpolation.
- For **$\alpha_{\mathrm{mix}} = 1$**, the exponents vanish: $p(\lambda_{\mathrm{mix}}) = 1/B(1,1) = 1$, i.e., **$\mathrm{Beta}(1, 1) \equiv \mathcal{U}(0, 1)$ identically!**

> **CRITICAL EXPERIMENTAL FLAW FIXED (`E-P0-34` — `COMP0197` `Task 2/task.py` & `Task 3/task.py`):** Both upstream scripts set `mixup_params = {'alpha': 1., 'low': 0, 'high': 1}` to "compare Beta vs. Uniform MixUp" — accidentally comparing **the exact same distribution against itself**! Always pair `alpha=0.4` (or `0.2`) against `Uniform(0, 1)`. Also fix `running_loss / len(trainloader.dataset)` (replacing `len(trainloader) * batch_size`, which biases the final partial batch), replace deprecated `torch.has_mps` with `torch.backends.mps.is_available()` (`E-P1-06`), and fix the duplicate `"Model 1:"` print label in `Task 3`.

### 3. Self-Supervised Patch-Rotation U-Net & Multi-Task Segmentation (Oxford-IIIT Pet)

The `COMP0197` Group Project tackles **semi-supervised 3-class trimap segmentation** on Oxford-IIIT Pet (1: foreground/pet, 2: background, 3: boundary — remapped to `{0, 1, 2}`):

1. **Aspect-preserving resize + 4-channel valid mask (`padding.py`):** Rescaling heterogeneous aspect ratios directly to `256×256` distorts geometry. Instead, scale the longer side to `256` (using modern `Image.Resampling.LANCZOS` for RGB and `Image.Resampling.NEAREST` for integer label masks — replacing removed `Image.ANTIALIAS`, `E-P1-05`), pad the right/bottom with edge/background fill, and append a **4th binary input channel** $M \in \{0, 1\}^{H\times W}$ marking valid pixels ($1$) vs. padded pixels ($0$).
   - **Critical bug fixed (`E-P0-34` — `Results_Analysis.ipynb` C10):** Upstream initializes `test_mask = np.ones_like(...)` instead of **`np.zeros_like(...)`**, turning the entire padded region into valid pixels (`1` everywhere) at test time!
   - **Shape convention trap:** `padding.py` returns `(padded_array, new_height, new_width)` but unpacks into variables named `width, height`, so stored `size[i] = [new_height, new_width]` (row-major `(H, W)`). Keep names consistent!

2. **Pretext Task — Random Patch $90^\circ$ Rotation Restoration (`pretrain.ipynb` C18):** Draw $N \in \{8,\dots,12\}$ random square patches of side length $L \sim \mathcal{U}(a, a+b)$ ($b=10$) inside the valid image area $A = H_{\mathrm{val}} W_{\mathrm{val}}$, rotate each patch by $\theta \in \{90^\circ, 180^\circ, 270^\circ\}$, and train a 4-channel `smp.Unet(encoder_name="resnet34", in_channels=4, classes=3)` to restore the original image via **masked MSE** on valid pixels using `AdamW` + linear warmup.

   **Exact quadratic derivation for lower bound $a$:** For $L \sim \mathcal{U}(a, a+b)$, the mean squared side length (expected single-patch area) is:
   $$\mathbb{E}[L^2] = \frac{1}{b}\int_a^{a+b} \ell^2\,d\ell = \frac{(a+b)^3 - a^3}{3b} = a^2 + ab + \frac{b^2}{3}.$$
   Setting total expected rotated area $N\,\mathbb{E}[L^2] = p_{\mathrm{target}} A$ gives the quadratic:
   $$a^2 + ba + \left(\frac{b^2}{3} - \frac{p_{\mathrm{target}} A}{N}\right) = 0 \implies a = \frac{-b + \sqrt{b^2 - 4\!\left(\frac{b^2}{3} - \frac{p_{\mathrm{target}} A}{N}\right)}}{2} = \frac{-3b + \sqrt{9b^2 - 12\!\left(b^2 - \frac{3p_{\mathrm{target}} A}{N}\right)}}{\mathbf{6}}.$$

   > **CRITICAL BUGS FIXED (`E-P0-34` — `pretrain.ipynb` C18):**
   > - Divides the quadratic formula by **`b`** (`10`) instead of **`6`**, shrinking patch area coverage by more than $2\times$!
   > - Calls `torch.randint_like(length, high=3)`, which samples only `k ∈ {0, 1, 2}` ($\{0^\circ, 90^\circ, 180^\circ\}$) — **never sampling $270^\circ$** and leaving $1/3$ of patches completely unrotated! Fix: `torch.randint(1, 4, size=length.shape)` (`{1, 2, 3} → {90°, 180°, 270°}`).

3. **Downstream Semi-Supervised, OEQ & Multi-Task Regimes:** Load pretrained `encoder` and `decoder` weights into a fresh 3-class segmentation head and fine-tune across three experimental controls: **Baseline** (32% labelled, scratch), **Semi-Supervised** (92% SSL pretrain → 32% labelled fine-tune), and **Upper Bound** (92% labelled), plus labelled-fraction (`0.5%..90%`) OEQ curves. Additional upstream fixes (`E-P0-34`):
   - `Masked Modeling.ipynb` C19/C28: feed **`X_masked`** as input and compute MSE against clean **`X`** (upstream reversed input/target!).
   - `Multi-Task Learning.ipynb`: resize **both** `X` and `Y` to `(256, 256)` (upstream resized `X` to `256` and `Y` to `512`!), replace dummy `[1]*N` classification labels with real breed/species labels from `list.txt`, and threshold raw logits at `>= 0.0` (or apply `torch.sigmoid(logits) >= 0.5`).
   - `Multi-Task Fine-Tune.ipynb` & `Fine-Tuning.ipynb`: fix `jinplt` → `plt`, pass `dim=1` to `torch.softmax`, uncomment pretrained weight loading when claiming transfer, use a flag to break out of the outer `while True:` early-stop loop, and always wrap test evaluation in `model.eval()` + `torch.no_grad()` with `ignore_index=255`.

---

### Worked Example 17.4 — MixUp Variance (`E-P0-34`), Patch-Rotation Quadratic & CCT20 Imbalance

1. **MixUp distribution comparison (`E-P0-34`):**
   - $\mathrm{Beta}(1.0, 1.0) \equiv \mathcal{U}(0, 1)$: mean $0.5000$, variance $\frac{1}{4(3)} = \mathbf{0.083333}$ (std $0.288675$).
   - $\mathrm{Beta}(0.4, 0.4)$: mean $0.5000$, variance $\frac{1}{4(1.8)} = \mathbf{0.138889}$ (std $0.372678$ — $67\%$ higher variance, concentrating mass near the endpoints).
   - $\mathrm{Beta}(0.2, 0.2)$: mean $0.5000$, variance $\frac{1}{4(1.4)} = \mathbf{0.178571}$ (std $0.422577$).
   - **MixUp CE loss:** For logits $\mathbf{z} = [2.0, 0.5, -1.0]$, softmax probabilities are $[0.785597, 0.175290, 0.039113]$. With $y_a = 0$ ($\mathrm{CE}_a = 0.241311$), $y_b = 1$ ($\mathrm{CE}_b = 1.741311$), and $\lambda_{\mathrm{mix}} = 0.3$:
     $$\mathcal{L}_{\mathrm{MixUp}} = 0.3(0.241311) + 0.7(1.741311) = \mathbf{1.291311\text{ nats}}.$$

2. **Patch-rotation quadratic (`pretrain.ipynb` C18, `E-P0-34`):** On valid area $A = 256\times 192 = 49{,}152$, $N=10$ patches, $b=10$, target fraction $p_{\mathrm{target}}=0.5$:
   $$\Delta = 9(10^2) - 12\!\left(10^2 - \frac{3(0.5)(49152)}{10}\right) = 88{,}173.60.$$
   - **Fixed (`/6`):** $a_{\mathrm{exact}} = \frac{-30 + \sqrt{88173.60}}{6} = 44.490066$ (continuous coverage $= \mathbf{0.500000}$); flooring to `44` gives $10(44^2 + 440 + 100/3)/49152 =$ **`0.490180`** ($49.0\%$ coverage, right on target).
   - **Buggy (`/b = /10`):** $a_{\mathrm{bug}} = \lfloor (-30 + \sqrt{88173.60})/10 \rfloor = 26$, yielding coverage **`0.197211`** (only $19.7\%$ — less than $40\%$ of the target!).

3. **CCT20 micro vs. macro accuracy:** Across 3 species — Common ($n=1{,}000$, acc $=95\%$), Badger ($n=20$, acc $=10\%$), Deer ($n=10$, acc $=0\%$):
   - **Micro accuracy:** $(950 + 2 + 0)/1{,}030 = \mathbf{92.43\%}$ (looks great!).
   - **Macro accuracy:** $(95\% + 10\% + 0\%)/3 = \mathbf{35.00\%}$ (reveals total collapse on rare species!).

---
## Companion Lab `L22` — Modern Visual DL Demos (`CNN → Grad-CAM → FaceNet → ViT → CLIP → DINOv2`)

> **Sources:** `dl_for_computer_vision/{lecture_notes_1,lecture_notes_2}.ipynb` + companion `.py` modules (MIT License, 2024; `E-P2-04`) & `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/09_CNN/` (`dataset.py`, `training_utils.py`, `Practical10.ipynb`).  
> **Stack:** Python 3, `torch`, `torchvision>=0.19` (required for `decode_image`; `E-P2-06`), `open_clip_torch`, `ultralytics`, `scikit-learn`, `scikit-image`, `Pillow`, `matplotlib`, `numpy`.  
> **Execution Status:** **`[RUNTIME UNVERIFIED — offline VM]`** (third-party packages unavailable; all blocks checked via `ast.parse` and `py_compile`).

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — `im2col` Lowering, `FCNSimple` (`forward()`) & Raw-Logit Grad-CAM:**
   - Implement `im2col_2d(x, k_h, k_w, stride=1, padding=0)` for `(C_in, H, W)` tensors and verify max abs error `< 1e-6` vs. `F.conv2d`.
   - Rewrite `FCNSimple` overriding `forward()` (not `__call__()`, `E-P1-06`) and check its exact trainable parameter count (`88,938`).
   - Implement `grad_cam(model, x, class_idx)` registering forward/backward hooks on `layer4` and differentiating the **raw class logit** `out[0, class_idx]` (plus a helper `preprocess_variable_size_images` replacing `resnet.py`'s crashing `np.stack`, `E-P0-22`).
   - *Expected shapes:* `X_col` → `(C_in * K_H * K_W, H_out * W_out)`; `FCNSimple` output → `(B, 10)`; Grad-CAM heatmap → `(H, W)` in `[0, 1]`.

2. **Milestone 2 — Fixed Semi-Hard Triplet FaceNet:**
   - Build `FaceNet(dim=2)` with frozen `resnet50(weights=ResNet50_Weights.DEFAULT)` and L2-normalized head (`(B, 2)` on $\mathbb{S}^1$).
   - Implement `get_valid_triplets(embeddings, triplets, margin=0.7, squared=False)` using **parenthesized** semi-hard filtering `(metric > 0) & (ap < an)` (`E-P0-22`).
   - *Hint:* Assert `valid_count > 0` on synthetic clustered embeddings where one negative lies inside the margin band and one hard negative violates `an < ap` (confirming the hard negative is excluded).

3. **Milestone 3 — 2D Fourier INR & ViT `[CLS]` Attention (CIFAR-10 / EMNIST):**
   - Implement `generate_2d_frequencies(max_log_scale, pos_dim)` and `PositionalMLP` mapping `(B, 2)` coordinates → `(B, 3)` RGB.
   - Implement `MultiHeadSelfAttention`, Post-LN `TransformerBlock`, and `VisionTransformer` returning logits `(B, num_classes)` and storing per-layer `[CLS]` attention maps `(B, num_heads, T)`.
   - *Expected check:* With `input_size=48, token_size=128, num_blocks=6, num_heads=4, num_classes=10`, verify `sum(p.numel() for p in vit.parameters()) == 1_197_322`.

4. **Milestone 4 — OpenCLIP Zero-Shot & DINOv2 PCA Foreground Correspondence:**
   - Implement `clip_zero_shot(image_paths, text_labels)` returning normalized cosine similarity matrix `(N_img, N_txt)` and softmax probabilities (`scale=100.0`).
   - Implement `safe_load_image_tensor(path)` with a `torchvision` version gate for `decode_image` (falling back to `PIL.Image` on `< 0.19`).
   - Run two-stage PCA + 2-cluster $k$-means on DINOv2 `x_norm_patchtokens` `(N_img, 256, 768)` to separate foreground from background and color-code corresponding parts in RGB `(N_img, 16, 16, 3)`.

5. **Milestone 5 — CCT20 `ResNet18` Transfer Learning (Relative Paths & Safe Collation):**
   - Replace hardcoded Windows paths (`E-P2-07`) with `os.environ.get("CCT20_DIR", "./data/cct20")` + a synthetic fallback dataset generator for offline/quick smoke testing.
   - Fix `CTDataset` + add `collate_skip_none` so unreadable images (`None`) never crash `DataLoader` (`E-P0-27`).
   - Load `models.resnet18(weights=models.ResNet18_Weights.DEFAULT)` (`E-P1-06`), replace `fc` for 15 classes, and report **both** micro Top-1 and macro per-species accuracy.

---

### Verification & Reference `SOLUTIONS` — Lab `L22`

```python
# Lab L22 Reference Solution — [RUNTIME UNVERIFIED — offline VM]
import os
import math
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import models, transforms as T


# ---------------------------------------------------------------------------
# Milestone 1: im2col lowering, FCNSimple (forward), ResNet prep & Grad-CAM
# ---------------------------------------------------------------------------
def im2col_2d(
    x: torch.Tensor, k_h: int, k_w: int, stride: int = 1, padding: int = 0
) -> Tuple[torch.Tensor, int, int]:
    """Lower single-image (C_in, H, W) tensor into (C_in*k_h*k_w, H_out*W_out)."""
    c_in, h, w = x.shape
    x_pad = F.pad(x, (padding, padding, padding, padding))
    h_out = (h + 2 * padding - k_h) // stride + 1
    w_out = (w + 2 * padding - k_w) // stride + 1
    patches = []
    for r in range(h_out):
        for c in range(w_out):
            patch = x_pad[:, r * stride : r * stride + k_h, c * stride : c * stride + k_w]
            patches.append(patch.reshape(-1))
    return torch.stack(patches, dim=1), h_out, w_out


class FCNSimple(nn.Module):
    """Fully-convolutional CIFAR-10 classifier (88,938 params). Overrides forward()."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 5, stride=1, padding=2)
        self.c3 = nn.Conv2d(32, 32, 5, stride=1, padding=2)
        self.c5 = nn.Conv2d(32, 64, 5, stride=1, padding=2)
        self.c7 = nn.Conv2d(64, 128, 1)
        self.d8 = nn.Dropout(0.5)
        self.c9 = nn.Conv2d(128, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.max_pool2d(self.c1(x), 3, stride=2).relu()
        h = self.c3(h).relu()
        h = F.avg_pool2d(h, 3, stride=2, padding=1)
        h = self.c5(h).relu()
        h = F.avg_pool2d(h, 3, stride=2, padding=1)
        h = self.d8(self.c7(h)).relu()
        h = self.c9(h)  # (B, num_classes, H_f, W_f)
        return h.mean(dim=(-2, -1))  # Global Average Pooling -> (B, num_classes)


def load_and_preprocess_variable_images(
    image_paths: List[str], preprocess
) -> torch.Tensor:
    """Fix for resnet.py np.stack crash (E-P0-22): resize each image before stacking."""
    tensors = []
    for p in image_paths:
        with Image.open(p) as im:
            tensors.append(preprocess(im.convert("RGB")))
    return torch.stack(tensors, dim=0)


class GradCAM:
    """Standard Grad-CAM differentiating the raw target logit s_c."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_act)

    def _save_act(self, _module, _inp, out: torch.Tensor) -> None:
        self.activations = out
        out.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self.gradients = grad

    def compute(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)  # (1, C)
        score = logits[0, class_idx]  # raw pre-softmax logit s_c
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H_f, W_f)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

    def remove(self) -> None:
        self._fwd_handle.remove()


# ---------------------------------------------------------------------------
# Milestone 2: FaceNet + Fixed Semi-Hard Triplet Mining (E-P0-22)
# ---------------------------------------------------------------------------
class FaceNet(nn.Module):
    def __init__(self, emb_dim: int = 2) -> None:
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.fc = nn.Sequential(
            nn.Linear(2048, 128),
            nn.SiLU(),
            nn.Dropout(0.5),
            nn.Linear(128, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), p=2, dim=1)


def get_valid_triplets(
    embeddings: torch.Tensor,
    triplets: torch.LongTensor,
    margin: float = 0.7,
    squared: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select semi-hard triplets: d_ap < d_an < d_ap + margin."""
    tri_emb = embeddings[triplets]  # (N_tri, 3, D)
    diff_ap = tri_emb[:, 0] - tri_emb[:, 1]
    diff_an = tri_emb[:, 0] - tri_emb[:, 2]
    if squared:
        ap = (diff_ap ** 2).sum(dim=1)
        an = (diff_an ** 2).sum(dim=1)
    else:
        ap = torch.linalg.norm(diff_ap, dim=1)
        an = torch.linalg.norm(diff_an, dim=1)
    metric = ap - an + margin
    valid = (metric > 0) & (ap < an)  # FIXED precedence (E-P0-22)
    return torch.where(valid)[0], F.relu(metric).sum()


# ---------------------------------------------------------------------------
# Milestone 3: 2D Fourier INR & Vision Transformer (1,197,322 params on CIFAR)
# ---------------------------------------------------------------------------
def generate_2d_frequencies(max_log_scale: float, position_size: int):
    if position_size % 2 != 0:
        raise ValueError(f"position_size ({position_size}) must be even.")
    emb = position_size // 2
    freqs = 2.0 ** torch.linspace(0.0, max_log_scale, emb)
    b = (torch.eye(2).unsqueeze(0) * freqs.view(-1, 1, 1)).reshape(-1, 2).T  # (2, 2*emb)
    a = torch.ones(b.shape[1])
    return a, b


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.q_fc = nn.Linear(hidden_size, hidden_size)
        self.k_fc = nn.Linear(hidden_size, hidden_size)
        self.v_fc = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.attention: Optional[torch.Tensor] = None

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.reshape(b, t, self.num_heads, self.head_size).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self._split(self.q_fc(x)), self._split(self.k_fc(x)), self._split(self.v_fc(x))
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
        self.attention = F.softmax(logits, dim=-1)  # (B, H, T, T)
        out = (self.attention @ v).transpose(1, 2).reshape(x.size(0), x.size(1), self.hidden_size)
        return self.output(out)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads)
        self.norm0 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.attention: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.mhsa(x)
        self.attention = self.mhsa.attention
        x = self.norm0(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.mlp(x)))
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self, max_length: int, input_size: int, token_size: int = 128,
        num_blocks: int = 6, num_heads: int = 4, num_classes: int = 10,
        mlp_ratio: int = 4, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_to_token = nn.Linear(input_size, token_size)
        self.class_token = nn.Parameter(torch.randn(1, 1, token_size))
        b_vals = 1.0 / (10000.0 ** np.linspace(0.0, 1.0, token_size // 2, endpoint=False))
        pos = torch.stack([
            torch.cat([
                torch.sin(torch.tensor(i * b_vals, dtype=torch.float32)),
                torch.cos(torch.tensor(i * b_vals, dtype=torch.float32)),
            ])
            for i in range(max_length + 1)
        ]).unsqueeze(0)
        self.register_buffer("position_encoding", pos)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(token_size, num_heads, mlp_ratio, dropout)
            for _ in range(num_blocks)
        ])
        self.class_output = nn.Linear(token_size, num_classes)
        self.class_attention: List[np.ndarray] = []

    def forward(self, x: torch.Tensor, capture_attn: bool = False) -> torch.Tensor:
        tokens = self.input_to_token(x)  # (B, T, D)
        cls = self.class_token.expand(x.size(0), -1, -1)
        tokens = self.drop(torch.cat([cls, tokens], dim=1) + self.position_encoding[:, : x.size(1) + 1])
        if capture_attn:
            self.class_attention.clear()
        for blk in self.blocks:
            tokens = blk(tokens)  # sequential reassignment
            if capture_attn and blk.attention is not None:
                self.class_attention.append(blk.attention[:, :, 0, 1:].detach().cpu().numpy())
        return self.class_output(tokens[:, 0])


# ---------------------------------------------------------------------------
# Milestone 4: Version-gated image decoding, OpenCLIP & DINOv2 PCA mask
# ---------------------------------------------------------------------------
def safe_load_image_uint8(path: str) -> torch.Tensor:
    """Version gate for torchvision.io.decode_image (>= 0.19) with PIL fallback."""
    tv_parts = torchvision.__version__.split("+")[0].split(".")
    major, minor = int(tv_parts[0]), int(tv_parts[1])
    if (major, minor) >= (0, 19) and hasattr(torchvision.io, "decode_image"):
        return torchvision.io.decode_image(path)  # (C, H, W) uint8
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def dinov2_pca_foreground_rgb(patch_tokens: np.ndarray) -> np.ndarray:
    """Two-stage PCA + 2-cluster k-means foreground map from (N_img, N_p, D)."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    n_img, n_p, d = patch_tokens.shape
    grid = int(round(math.sqrt(n_p)))
    flat = patch_tokens.reshape(-1, d)

    pca_bg = PCA(n_components=3).fit_transform(flat)
    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(pca_bg[:, :1])
    fg_label = int(np.argmin([np.sum(labels == 0), np.sum(labels == 1)]))
    fg_mask = labels == fg_label

    fg_rgb = PCA(n_components=3).fit_transform(flat[fg_mask])
    for c in range(3):
        lo, hi = fg_rgb[:, c].min(), fg_rgb[:, c].max()
        fg_rgb[:, c] = (fg_rgb[:, c] - lo) / (hi - lo + 1e-8)

    out = np.zeros((flat.shape[0], 3), dtype=np.float32)
    out[fg_mask] = fg_rgb
    return out.reshape(n_img, grid, grid, 3)


def clip_zero_shot_probs(image_features: torch.Tensor, text_features: torch.Tensor, scale: float = 100.0):
    """Compute cosine similarity (N_img, K) and zero-shot softmax probabilities."""
    u = F.normalize(image_features, dim=-1)
    v = F.normalize(text_features, dim=-1)
    sim = u @ v.T
    probs = F.softmax(sim * scale, dim=-1)
    return sim, probs


# ---------------------------------------------------------------------------
# Milestone 5: CCT20 safe dataset, collate_fn & ResNet-18 transfer learning
# ---------------------------------------------------------------------------
class CTDataset(Dataset):
    """Relative-path CCT20 Dataset fixing hardcoded Windows paths (E-P2-07)."""

    def __init__(self, rows: List[Tuple[str, int, str]], base_path: str, transform=None) -> None:
        self.base_path = base_path
        self.transform = transform
        self.img_paths = [os.path.join(base_path, r[0]) for r in rows]
        self.targets = [int(r[1]) for r in rows]
        self.species = [str(r[2]) for r in rows]

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Optional[dict]:
        path = self.img_paths[idx]
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
        except (OSError, ValueError):
            return None
        if self.transform is not None:
            img = self.transform(img)
        return {"img": img, "target": self.targets[idx], "species": self.species[idx], "img_path": path}


def collate_skip_none(batch: List[Optional[dict]]) -> Optional[dict]:
    """Skip unreadable samples instead of crashing default_collate (E-P0-27)."""
    clean = [b for b in batch if b is not None]
    if not clean:
        return None
    return {
        "img": torch.stack([b["img"] for b in clean], dim=0),
        "target": torch.tensor([b["target"] for b in clean], dtype=torch.long),
        "species": [b["species"] for b in clean],
        "img_path": [b["img_path"] for b in clean],
    }


def build_cct20_resnet18(num_classes: int = 15, use_pretrained: bool = True) -> nn.Module:
    """Modern torchvision weights= API replacing deprecated pretrained=True (E-P1-06)."""
    weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def macro_and_micro_accuracy(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> Tuple[float, float]:
    micro = float(np.mean(targets == preds) * 100.0)
    per_class = []
    for c in range(num_classes):
        mask = targets == c
        if np.any(mask):
            per_class.append(float(np.mean(preds[mask] == c) * 100.0))
    macro = float(np.mean(per_class)) if per_class else 0.0
    return micro, macro


# ---------------------------------------------------------------------------
# Separate Verification Check
# ---------------------------------------------------------------------------
def verify_l22() -> None:
    torch.manual_seed(0)
    # 1. im2col vs F.conv2d
    x = torch.randn(3, 10, 10)
    w = torch.randn(4, 3, 3, 3)
    x_col, h_out, w_out = im2col_2d(x, 3, 3, stride=1, padding=1)
    y_gemm = (w.reshape(4, -1) @ x_col).reshape(4, h_out, w_out)
    y_ref = F.conv2d(x.unsqueeze(0), w, padding=1).squeeze(0)
    assert torch.allclose(y_gemm, y_ref, atol=1e-5), "im2col mismatch!"

    # 2. Exact parameter counts
    fcn = FCNSimple(num_classes=10)
    assert sum(p.numel() for p in fcn.parameters()) == 88_938
    vit = VisionTransformer(max_length=64, input_size=48, token_size=128, num_blocks=6, num_heads=4, num_classes=10)
    assert sum(p.numel() for p in vit.parameters()) == 1_197_322

    # 3. Semi-hard triplet filtering excludes hard negative (E-P0-22)
    emb = torch.tensor([
        [1.0, 0.0],
        [math.cos(0.3), math.sin(0.3)],  # p (d_ap = 0.299)
        [math.cos(0.8), math.sin(0.8)],  # n1 semi-hard (d_an = 0.779)
        [math.cos(0.1), math.sin(0.1)],  # n2 hard (d_an = 0.100)
    ])
    tris = torch.tensor([[0, 1, 2], [0, 1, 3]], dtype=torch.long)
    valid_idx, _ = get_valid_triplets(emb, tris, margin=0.7, squared=False)
    assert valid_idx.tolist() == [0], f"Expected only semi-hard [0], got {valid_idx.tolist()}"
    assert len(valid_idx) > 0

    # 4. Macro vs micro check
    t = np.array([0] * 10 + [1] * 2)
    p = np.array([0] * 10 + [0] * 2)
    micro, macro = macro_and_micro_accuracy(t, p, num_classes=2)
    assert abs(micro - 83.3333) < 0.01 and abs(macro - 50.0) < 0.01
    print("L22 verification checks passed.")
```

---

## Companion Lab `L23` — ResNet-50 MixUp, SSL Patch-Rotation U-Net & Semi-Supervised Segmentation

> **Sources:** `UCL-MSc-Data-Science-and-Machine-Learning/COMP0197 Applied Deep Learning/` (`Coursework/Task 2/task.py`, `Task 3/task.py`, `Group Project/{padding.py, pretrain.ipynb, baseline.ipynb, semi_supervised.ipynb, upperbound.ipynb, Results_Analysis.ipynb, Masked Modeling.ipynb, Multi-Task Learning.ipynb, Multi-Task Fine-Tune.ipynb}`).  
> **Stack:** Python 3, `torch`, `torchvision`, `segmentation_models_pytorch`, `Pillow`, `scikit-learn`, `numpy`, `matplotlib`.  
> **Execution Status:** **`[RUNTIME UNVERIFIED — offline VM]`** (third-party packages unavailable; all blocks checked via `ast.parse` and `py_compile`).

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — Distinct `Beta(0.4, 0.4)` vs. `Uniform(0, 1)` MixUp on ResNet-50:**
   - Replace upstream `alpha=1.0` with `alpha=0.4` so the Beta and Uniform distributions are genuinely distinct (`E-P0-34`).
   - Add a clean device selector using `torch.backends.mps.is_available()` (`E-P1-06`).
   - Compute epoch loss as `running_loss / len(loader.dataset)` (weighted by batch size) and fix duplicate `"Model 1:"` report labels in Task 3.

2. **Milestone 2 — Aspect-Preserving Padding & Zero-Initialized 4th-Channel Mask:**
   - Replace removed `Image.ANTIALIAS` with `Image.Resampling.LANCZOS` (RGB) and `Image.Resampling.NEAREST` (labels) (`E-P1-05`).
   - Return `(padded_array, new_height, new_width)` and store `size = [new_height, new_width]` consistently (fixing `width, height` unpack swap).
   - Build `valid_mask = np.zeros_like(imgs[:, :, :, 0], dtype=np.float32)` (NOT `np.ones_like`, `E-P0-34`!) and fill only `[i, :h, :w] = 1.0`.

3. **Milestone 3 — Fixed 4-Rotation SSL Patch-Rotation Pretraining & Masked Modeling Direction:**
   - Fix `perturb(x, size, target_frac=0.5, b=10)` with exact quadratic denominator **`6.0`** (not `b`) and rotation count `torch.randint(1, 4, ...)` covering $\{90^\circ, 180^\circ, 270^\circ\}$ (`E-P0-34`).
   - Fix Masked Modeling input/target reversal (`E-P0-34`): feed **`X_masked`** into the model and compute masked MSE against clean **`X`**.

4. **Milestone 4 — Downstream Trimap Segmentation (`ignore_index=255`) & Fixed Multi-Task Head:**
   - Map padded pixels in target trimaps to `ignore_index=255` (eliminating the $\ln 3$ floor in `CrossEntropyLoss`).
   - Unify Multi-Task image & label resizing to `(256, 256)` (fixing `256` vs. `512` crash), pass `dim=1` to `softmax`, threshold raw binary logits at `>= 0.0`, wrap evaluation in `model.eval()` + `torch.no_grad()`, use real species/breed labels, and break cleanly out of outer `while True:` early-stop loops (`E-P0-34`).

---

### Verification & Reference `SOLUTIONS` — Lab `L23`

```python
# Lab L23 Reference Solution — [RUNTIME UNVERIFIED — offline VM]
import math
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def select_device() -> torch.device:
    """Modern device check replacing deprecated torch.has_mps (E-P1-06)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Milestone 1: Distinct Beta(0.4, 0.4) vs Uniform(0, 1) MixUp (E-P0-34)
# ---------------------------------------------------------------------------
class MixUp:
    def __init__(
        self, mode: str = "beta", alpha: float = 0.4, low: float = 0.0, high: float = 1.0,
        seed: int = 42,
    ) -> None:
        if mode == "beta" and abs(alpha - 1.0) < 1e-12:
            raise ValueError("Beta(1, 1) is identical to Uniform(0, 1); choose alpha != 1 (e.g., 0.4).")
        self.mode = mode
        self.alpha = alpha
        self.low = low
        self.high = high
        self.rng = np.random.default_rng(seed)

    def transform(self, x: torch.Tensor, y: torch.Tensor):
        if self.mode == "beta":
            lam_mix = float(self.rng.beta(self.alpha, self.alpha)) if self.alpha > 0 else 1.0
        elif self.mode == "uniform":
            lam_mix = float(self.rng.uniform(self.low, self.high))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        perm = torch.randperm(x.size(0), device=x.device)
        x_mix = lam_mix * x + (1.0 - lam_mix) * x[perm]
        return x_mix, y, y[perm], lam_mix


def mixup_loss(criterion: nn.Module, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam_mix: float):
    return lam_mix * criterion(logits, y_a) + (1.0 - lam_mix) * criterion(logits, y_b)


def build_resnet50_classifier(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


# ---------------------------------------------------------------------------
# Milestone 2: Aspect-preserving padding & zero-init 4th-channel mask
# ---------------------------------------------------------------------------
def pad_and_resize_image(
    image: Image.Image, target_size: int = 256, kind: str = "image", ignore_index: int = 255
) -> Tuple[np.ndarray, int, int]:
    """Return (padded_array, new_height, new_width) using Pillow 10+ Resampling API."""
    orig_w, orig_h = image.size
    if orig_w >= orig_h:
        new_w = target_size
        new_h = max(1, int(round(orig_h * (target_size / orig_w))))
    else:
        new_h = target_size
        new_w = max(1, int(round(orig_w * (target_size / orig_h))))

    resample = Image.Resampling.LANCZOS if kind == "image" else Image.Resampling.NEAREST
    resized = image.resize((new_w, new_h), resample)
    padding = (0, 0, target_size - new_w, target_size - new_h)  # (left, top, right, bottom)

    if kind == "image":
        fill = resized.getpixel((max(0, new_w - 1), max(0, new_h - 1)))
        padded = ImageOps.expand(resized, padding, fill=fill)
    elif kind == "label":
        padded = ImageOps.expand(resized, padding, fill=ignore_index)
    else:
        raise ValueError(f"Unsupported kind: {kind}")
    return np.asarray(padded), new_h, new_w


def build_valid_mask(imgs_nhwc: np.ndarray, sizes_hw: np.ndarray) -> np.ndarray:
    """FIXED (E-P0-34): zeros_like (NOT ones_like) so padded regions stay 0."""
    mask = np.zeros_like(imgs_nhwc[:, :, :, 0], dtype=np.float32)
    for i, (h_val, w_val) in enumerate(sizes_hw):
        mask[i, : int(h_val), : int(w_val)] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Milestone 3: Fixed SSL patch-rotation perturbation (quadratic /6, {90,180,270})
# ---------------------------------------------------------------------------
def compute_patch_lower_bound(area: float, n_patches: int, b: float = 10.0, target_frac: float = 0.5) -> int:
    """Exact quadratic root solving N * E[L^2] = target_frac * area for L ~ U(a, a+b)."""
    disc = 9.0 * b * b - 12.0 * (b * b - 3.0 * target_frac * area / n_patches)
    if disc < 0.0:
        raise ValueError("Negative discriminant: increase n_patches or reduce target_frac.")
    return max(1, int(math.floor((-3.0 * b + math.sqrt(disc)) / 6.0)))  # FIXED divisor 6.0


def perturb_patch_rotations(
    x: torch.Tensor, sizes_hw: torch.Tensor, target_frac: float = 0.5, b: int = 10
) -> torch.Tensor:
    """Rotate N in {8..12} random square patches by {90, 180, 270} deg inside valid bounds."""
    out = x.clone()
    bsz = out.size(0)
    n_patches = int(torch.randint(low=8, high=13, size=(1,)).item())
    for i in range(bsz):
        h_val = int(sizes_hw[i, 0].item())
        w_val = int(sizes_hw[i, 1].item())
        area = float(h_val * w_val)
        lower = compute_patch_lower_bound(area, n_patches, float(b), target_frac)
        lower = min(lower, max(1, min(h_val, w_val) - 1))
        for _ in range(n_patches):
            side = int(lower + torch.rand(1).item() * b)
            side = max(1, min(side, h_val, w_val))
            r0 = int(torch.randint(0, h_val - side + 1, (1,)).item())
            c0 = int(torch.randint(0, w_val - side + 1, (1,)).item())
            k_rot = int(torch.randint(1, 4, (1,)).item())  # FIXED: {1,2,3} -> {90,180,270} deg
            patch = out[i, :, r0 : r0 + side, c0 : c0 + side]
            out[i, :, r0 : r0 + side, c0 : c0 + side] = torch.rot90(patch, k=k_rot, dims=(1, 2))
    return out


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute MSE strictly over valid (unpadded) pixels; mask shape (B, 1, H, W)."""
    m = mask.expand_as(target)
    sq_err = ((pred - target) ** 2) * m
    return sq_err.sum() / (m.sum() + 1e-8)


# ---------------------------------------------------------------------------
# Milestone 4: Masked Trimap CE (ignore_index=255) & Safe Multi-Task Step
# ---------------------------------------------------------------------------
def build_multitask_trimap_loss(ignore_index: int = 255, w_seg: float = 1.0, w_clf: float = 0.5):
    seg_crit = nn.CrossEntropyLoss(ignore_index=ignore_index)
    clf_crit = nn.CrossEntropyLoss()

    def loss_fn(seg_logits: torch.Tensor, seg_target: torch.Tensor,
                clf_logits: torch.Tensor, clf_target: torch.Tensor) -> torch.Tensor:
        return w_seg * seg_crit(seg_logits, seg_target) + w_clf * clf_crit(clf_logits, clf_target)

    return loss_fn


@torch.no_grad()
def evaluate_segmentation(model: nn.Module, loader, device: torch.device, ignore_index: int = 255):
    """Evaluate strictly in eval() + no_grad(), masking ignore_index pixels out."""
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=ignore_index)
    losses, inters, unions = [], np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    for img, label, mask in loader:
        img, label, mask = img.to(device), label.long().to(device), mask.to(device)
        concated = torch.cat([img, mask.unsqueeze(1)], dim=1)  # (B, 4, H, W)
        logits = model(concated)  # (B, 3, H, W)
        losses.append(float(crit(logits, label).item()))
        pred = torch.argmax(logits, dim=1)
        valid = label != ignore_index
        for c in range(3):
            gt_c = (label == c) & valid
            pr_c = (pred == c) & valid
            inters[c] += float((gt_c & pr_c).sum().item())
            unions[c] += float((gt_c | pr_c).sum().item())
    per_class_iou = inters / np.maximum(unions, 1.0)
    return float(np.mean(losses)), float(np.mean(per_class_iou)), per_class_iou


def train_with_early_stopping(
    model: nn.Module, train_loader, val_loader, optimizer, device: torch.device,
    max_steps: int = 5000, eval_every: int = 50, patience: int = 10, ignore_index: int = 255,
) -> float:
    """Cleanly exits BOTH loops on max_steps or early stopping (fixes Fine-Tuning break bug)."""
    crit = nn.CrossEntropyLoss(ignore_index=ignore_index)
    best_val, stale, step, stop = float("inf"), 0, 0, False
    while not stop:
        for img, label, mask in train_loader:
            model.train()
            img, label, mask = img.to(device), label.long().to(device), mask.to(device)
            logits = model(torch.cat([img, mask.unsqueeze(1)], dim=1))
            loss = crit(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1

            if step % eval_every == 0:
                val_loss, _, _ = evaluate_segmentation(model, val_loader, device, ignore_index)
                if val_loss < best_val:
                    best_val, stale = val_loss, 0
                else:
                    stale += 1
                    if stale >= patience:
                        stop = True
                        break
            if step >= max_steps:
                stop = True
                break
    return best_val


# ---------------------------------------------------------------------------
# Separate Verification Check
# ---------------------------------------------------------------------------
def verify_l23() -> None:
    # 1. Distinct MixUp variances
    m_beta = MixUp(mode="beta", alpha=0.4, seed=0)
    m_unif = MixUp(mode="uniform", low=0.0, high=1.0, seed=0)
    x_dummy = torch.zeros(4, 3, 8, 8)
    y_dummy = torch.arange(4)
    vb = np.var([m_beta.transform(x_dummy, y_dummy)[3] for _ in range(5000)])
    vu = np.var([m_unif.transform(x_dummy, y_dummy)[3] for _ in range(5000)])
    assert vb > vu + 0.03, f"Expected Var(Beta(0.4,0.4)) > Var(U(0,1)), got {vb:.4f} vs {vu:.4f}"

    # 2. Mask zeroes strictly match padded region
    imgs = np.zeros((2, 256, 256, 3), dtype=np.uint8)
    sizes = np.array([[256, 192], [180, 256]])
    mask = build_valid_mask(imgs, sizes)
    assert np.all(mask[0, :, 192:] == 0.0) and np.all(mask[0, :, :192] == 1.0)
    assert np.all(mask[1, 180:, :] == 0.0) and np.all(mask[1, :180, :] == 1.0)

    # 3. Exact quadratic patch lower bound check
    a = compute_patch_lower_bound(256.0 * 192.0, n_patches=10, b=10.0, target_frac=0.5)
    assert a == 44, f"Expected a=44, got {a}"

    # 4. ignore_index=255 gives exact 0 loss on padded region
    logits = torch.zeros(1, 3, 4, 4)
    target = torch.full((1, 4, 4), 255, dtype=torch.long)
    target[0, :2, :2] = 0
    logits[0, 0, :2, :2] = 50.0  # near-100% confident on valid pixels
    loss_ign = nn.CrossEntropyLoss(ignore_index=255)(logits, target)
    assert float(loss_ign.item()) < 1e-6, f"Expected ~0 loss, got {loss_ign.item()}"
    print("L23 verification checks passed.")
```

---

## `17.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! — Top Exam & Debugging Pitfalls in Deep Computer Vision**
> 1. **Bitwise precedence in triplet mining (`E-P0-22`):** `metric > 0 & (ap < an)` silently evaluates to `metric > 0`, letting hard negatives destroy embeddings via collapse. Always parenthesize: `(metric > 0) & (ap < an)`.
> 2. **All-ones padded mask (`E-P0-34`):** Initializing `test_mask = np.ones_like(...)` feeds `1` over padded border pixels at test time, breaking the 4-channel U-Net contract. Always use `np.zeros_like(...)`!
> 3. **Zeroing CE logits on padded pixels (`E-P0-34`):** `CE(logits * mask, target * mask)` adds an irreducible **$\rho_{\mathrm{pad}}\ln C$** floor from softmax of $\mathbf{0}_C$. Use `ignore_index=255`.
> 4. **LayerNorm square outside sum (`E-P0-22`):** $(\sum(y_i - \mu))^2 \equiv 0$, dividing by $\epsilon$. Square *each* deviation inside the sum.
> 5. **$\mathrm{Beta}(1, 1) \equiv \mathcal{U}(0, 1)$ (`E-P0-34`):** Comparing them in MixUp compares a distribution against itself. Use $\alpha_{\mathrm{mix}} < 1$ (e.g., $0.4$ or $0.2$).
> 6. **CLIP is NOT generative (`E-P0-22`):** CLIP encodes and scores image–text similarity; it cannot synthesize pixels or text.
> 7. **Random splits on camera traps:** Mixing frames from the same static background across train and test causes massive background memorization leakage. Always split by camera location and report **macro** (per-species) accuracy alongside micro accuracy.

### Q1 *(Receptive Field & Jump Recursion)*
Compute the effective receptive field $r_4$ and jump $j_4$ after the stack `Conv(3×3, s=1) → MaxPool(2×2, s=2) → Conv(3×3, s=1) → Conv(3×3, s=1)`.

**Solution:** Using $r_\ell = r_{\ell-1} + (k_\ell - 1)j_{\ell-1}$ and $j_\ell = j_{\ell-1} s_\ell$ from $(r_0, j_0) = (1, 1)$:
- Layer 1 (`Conv 3, s=1`): $r_1 = 1 + 2(1) = 3$, $j_1 = 1$.
- Layer 2 (`Pool 2, s=2`): $r_2 = 3 + 1(1) = 4$, $j_2 = 2$.
- Layer 3 (`Conv 3, s=1`): $r_3 = 4 + 2(2) = 8$, $j_3 = 2$.
- Layer 4 (`Conv 3, s=1`): **$r_4 = 8 + 2(2) = 12$**, **$j_4 = 2$**.

### Q2 *(Transposed Convolution Output Shapes)*
Compute $H_{\mathrm{out}}^{\mathrm{T}}$ for: (a) `H=16, K=4, s=2, p=1, p_out=0`; (b) `H=15, K=3, s=2, p=1, p_out=1`. Why is `p_out=1` required in (b)?

**Solution:** Using $H_{\mathrm{out}}^{\mathrm{T}} = (H_{\mathrm{in}} - 1)s - 2p + K + p_{\mathrm{out}}$ (dilation $d=1$):
- (a) $(16-1)(2) - 2(1) + 4 + 0 = \mathbf{32}$.
- (b) $(15-1)(2) - 2(1) + 3 + 1 = \mathbf{30}$. Without `p_out=1`, the output is $29$, because a forward `Conv(3, s=2, p=1)` maps *both* $29$ and $30$ to $\lfloor (30+2-3)/2\rfloor + 1 = \mathbf{15}$.

### Q3 *(IoU vs. Dice Exact Relation)*
For a binary mask with $|A| = 120$, $|B| = 100$, and $|A \cap B| = 80$, compute $\mathrm{IoU}$, $\mathrm{Dice}$, and verify $\mathrm{Dice} = \frac{2\,\mathrm{IoU}}{1 + \mathrm{IoU}}$.

**Solution:** $|A \cup B| = 120 + 100 - 80 = 140$.
$$\mathrm{IoU} = \frac{80}{140} = \mathbf{0.571429}, \qquad \mathrm{Dice} = \frac{2(80)}{120 + 100} = \frac{160}{220} = \mathbf{0.727273}.$$
Check: $\frac{2(80/140)}{1 + 80/140} = \frac{160}{220} = 0.727273$.

### Q4 *(ResNet Bottleneck Parameter Savings)*
Compare trainable weights (excluding biases/BN) of a ResNet bottleneck block `512 → 128 → 128 → 512` (`1×1, 3×3, 1×1`) against two dense `3×3` convolutions at width `512`.

**Solution:**
- Bottleneck: $512\cdot 128 + 128\cdot 128\cdot 9 + 128\cdot 512 = 65{,}536 + 147{,}456 + 65{,}536 = \mathbf{278{,}528}$.
- Two `3×3` blocks: $2 \times 512^2 \times 9 = \mathbf{4{,}718{,}592}$.
- Reduction ratio: $4{,}718{,}592 / 278{,}528 = \mathbf{16.94\times}$ (identical to `256 → 64 → 256` because every term scales by $4$).

### Q5 *(Masked CE Padding Floor)*
A batch of 4-class segmentation masks has $40\%$ padded pixels ($\rho_{\mathrm{pad}} = 0.4$). If `CE(logits * mask, target * mask)` is used, what is the minimum possible loss (in nats) even when valid-pixel accuracy is $100\%$?

**Solution:** At $\mathcal{L}_{\mathrm{valid}} = 0$, every padded pixel contributes $-\ln(1/4) = \ln 4 = 1.386294$ nats, yielding irreducible floor $0.4 \times 1.386294 = \mathbf{0.554518\text{ nats}}$.

### Q6 *(Hyperspherical Triplet Loss vs. Cosine Margin)*
On $\mathbb{S}^{d-1}$, an anchor has $\cos\theta_{ap} = 0.85$ and $\cos\theta_{an} = 0.55$. Compute the squared-$L_2$ triplet loss for margin $m = 0.5$, and state whether the triplet is easy, semi-hard, or hard.

**Solution:** $d_{ap}^2 = 2(1 - 0.85) = 0.3000$, $d_{an}^2 = 2(1 - 0.55) = 0.9000$. Then $d_{ap}^2 - d_{an}^2 + 0.5 = -0.1000 \implies \mathcal{L} = [-0.1000]_+ = \mathbf{0.0000}$. Equivalently, cosine margin is $0.85 - 0.55 = 0.3000 > m/2 = 0.25$, so this is an **easy** triplet.

### Q7 *(ViT Attention Matrix Memory Scaling)*
For a `224×224` image, `12` attention heads, and `float32` (4 bytes), compute the memory of the raw attention matrix $\mathbf{A}$ (per image, all heads) for patch size $P = 16$ vs. $P = 14$.

**Solution:**
- $P = 16$: $T = (224/16)^2 + 1 = 197 \implies 12 \times 197^2 = 465{,}708$ floats $= \mathbf{1.777\text{ MiB}}$.
- $P = 14$: $T = (224/14)^2 + 1 = 257 \implies 12 \times 257^2 = 792{,}588$ floats $= \mathbf{3.023\text{ MiB}}$.
Notice the quadratic $\mathcal{O}(T^2) = \mathcal{O}(P^{-4})$ growth in attention memory as patches shrink.

### Q8 *(OpenCLIP Batch Size & Random-Init Contrast)*
What is the expected symmetric InfoNCE loss $\mathcal{L}_{\mathrm{CLIP}}$ (in nats) at random initialization ($S_{ij} \approx 0$) for batch sizes $B = 64$, $256$, and $32{,}768$?

**Solution:** When all logits are equal, softmax assigns $1/B$ to every pair, so $\mathcal{L}_{\mathrm{CLIP}} = \ln B$:
- $B = 64$: $\ln 64 = \mathbf{4.158883\text{ nats}}$.
- $B = 256$: $\ln 256 = \mathbf{5.545177\text{ nats}}$.
- $B = 32{,}768$: $\ln 32{,}768 = \mathbf{10.397208\text{ nats}}$.

### Q9 *(Patch Quantization PSNR)*
An EMNIST $4\times 4$ patch quantizer reduces validation MSE (pixels in $[0, 1]$) from $0.015$ to $0.008$ when increasing codebook size from $K = 64$ to $K = 128$. Compute the PSNR gain in dB.

**Solution:**
- $\mathrm{PSNR}_{64} = -10\log_{10}(0.015) = \mathbf{18.2391\text{ dB}}$.
- $\mathrm{PSNR}_{128} = -10\log_{10}(0.008) = \mathbf{20.9691\text{ dB}}$.
- Gain: $\mathbf{+2.7300\text{ dB}}$.

### Q10 *(Patch-Rotation Quadratic Lower Bound)*
For a square `256×256` valid image ($A = 65{,}536$), $N = 8$ patches, $b = 10$, and target fraction $p_{\mathrm{target}} = 0.4$, compute the exact lower bound $a$, its floor $\lfloor a\rfloor$, and the resulting expected coverage fraction.

**Solution:** Discriminant $\Delta = 9(10^2) - 12(10^2 - 3(0.4)(65536)/8) = 117{,}664.80$.
$$a_{\mathrm{exact}} = \frac{-30 + \sqrt{117664.80}}{6} = \mathbf{52.170505} \implies \lfloor a\rfloor = \mathbf{52}.$$
Actual coverage: $\frac{8(52^2 + 52\cdot 10 + 100/3)}{65536} = \mathbf{0.397624}$ ($39.76\%$, matching the $40\%$ target within $0.24\%$).

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository & Scope | Read / Verified | `[UNVERIFIED / SKIPPED]` & Notes |
|---|---|---|
| `MLMI/4F12_Computer_Vision/` | 1 `.ipynb` (`05_Neural_Networks_for_Computer_Vision.ipynb`) | 9 other `.ipynb`s (out of M17 scope; covered in Ch. 16 / M04); 20 `.png`s skipped (`image17.png`, `image19.png` referenced in `05` are `[IMAGE-TRAPPED]`). |
| `dl_for_computer_vision/` (MIT 2024) | 2 `.ipynb`s (`lecture_notes_1.ipynb`, `lecture_notes_2.ipynb`), 12 `.py` modules inspected (`filters`, `pooling`, `cnn`, `resnet`, `salience`, `yolo`, `facenet`, `adversarial`, `patch_clustering`, `clip`, `dino`, `transformers_model`) + `datasets.py` excerpt, `requirements.txt`, `LICENSE` | **Security:** `api_key.txt` **never opened/read** (`E-P0-01`). Remaining 9 `.py` (`nb0`/helper modules, plus `datasets.py` remainder), `26` `.json` schemas, `47` `.jpg`, `17` `.png`, `27` `.svg`, `1` `.mp4` skipped (`im2col.svg`, `conv_mult.svg`, `mhsa_lookahead.svg`, `triplet_loss.png`, `dino_loss.png`, `ibot_loss.png`, `transposed_convolution.png` flagged `[IMAGE-TRAPPED]`). |
| `UCL-MSc-DSML/COMP0197 Applied Deep Learning/` | 3 `.py` (`Coursework/Task 2/task.py`, `Task 3/task.py`, `Group Project/padding.py`), 10 `.ipynb`s inspected (`pretrain`, `baseline`, `semi_supervised`, `upperbound`, `Results_Analysis`, `Masked Modeling`, `Multi-Task Learning`, `Multi-Task Fine-Tune`, `Fine-Tuning`, `Semantic Segmentation`) + 2 `*_OEQ.ipynb` scoped from inventory, `Group Project/README.md` | 10 `.pdf`s (3 GP PDFs + 7 Notes PDFs), 2 `.png`s (`mixup.png`, `result.png`), and Task 1 `.py` (2 files, covered in Ch. 14) skipped `[UNVERIFIED / SKIPPED]`. |
| `ucl-machine-learning-msc/comp0137-machine-vision/` | `cs-labs/09_CNN/`: 3 files read (`dataset.py`, `training_utils.py`, `Practical10.ipynb`) | Official PPTX decks **`21` (6), `22` (26), `23` (13), `24` (13), `25` (8) = `66` `.emf`/`.wmf` formulas** confirmed via `git ls-tree` and tagged **`[IMAGE-TRAPPED / UNVERIFIED]`** (locked decision #5; Ch. 16 holds the 67th `.emf` in Deck `07`). |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Resolution in Chapter 17 |
|---|---|---|
| `E-P0-01` | `dl_for_computer_vision/api_key.txt` | Secret **never read, printed, or copied**; Azure Vision demo excluded (already addressed in Ch. 14). |
| `E-P0-22` | `dl_for_computer_vision/` (`facenet.py:164`, `resnet.py:48`, `nb1` C32, `nb2` C35 & C60) | Fixed `&` precedence `(metric > 0) & (ap < an)` (§17.1.6, Worked Ex. 17.2, `L22`); fixed `np.stack` size crash via per-image preprocessing (`L22`); corrected AvgPool 9-vs-16 sum (§17.0.1, Worked Ex. 17.1); corrected LayerNorm variance square inside sum (§17.2.2, Worked Ex. 17.3); refuted false generative CLIP claim (§17.2.3). *(LSTM/`vae.py` items belong to Ch. 15/18.)* |
| `E-P0-27` | `comp0137/cs-labs/09_CNN/` (`dataset.py`, `Practical10.ipynb`) | Added `collate_skip_none` to handle unreadable `img=None` samples safely (`L22`). |
| `E-P0-34` | `UCL-MSc-DSML/COMP0197/` (`Task 2/3`, `Results_Analysis`, `pretrain`, `Masked Modeling`, `Multi-Task*`, `Fine-Tuning`, `baseline/semi/upperbound`) | Replaced `Beta(1,1)≡U(0,1)` with `Beta(0.4,0.4)` vs. `Uniform(0,1)` and fixed `Task 3` duplicate `"Model 1"` + epoch loss denominator (§17.3.2, Worked Ex. 17.4, `L23`); fixed `test_mask = np.zeros_like(...)` (`L23`); fixed quadratic `/6` & `randint(1,4)` (§17.3.3, Worked Ex. 17.4, `L23`); reversed `Masked Modeling` to `X_masked → X`; unified `256×256` Multi-Task resize, `dim=1`, `>=0.0` threshold, `jinplt→plt`, outer-loop early-stop exit, `eval()`/`no_grad()`, and `ignore_index=255` (`L23`). |
| `E-P1-05` | `COMP0197/Group Project/padding.py:25` | Replaced removed `Image.ANTIALIAS` with `Image.Resampling.LANCZOS` / `NEAREST` (`L23`). |
| `E-P1-06` | `comp0137/09_CNN` (`pretrained=True`), `COMP0197` (`torch.has_mps`), `dl_for_cv` (`__call__`, `decode_image`) | Updated to `weights=...Weights.DEFAULT`, `torch.backends.mps.is_available()`, `forward()` on `FCNSimple`, and version-gated `decode_image` (`torchvision>=0.19`) (`L22`, `L23`). |
| `E-P1-14` | `comp0137` decks `21`–`25` | Flagged 66 `.emf`/`.wmf` formulas `[IMAGE-TRAPPED / UNVERIFIED]`. |
| `E-P1-15` | `COMP0197` 10 PDFs | Flagged `[UNVERIFIED / SKIPPED]`. |
| `E-P1-17` | `dl_for_cv` SVGs/PNGs (`im2col`, `conv_mult`, `mhsa_lookahead`, `triplet_loss`, `dino_loss`, `ibot_loss`) | Cleanly transcribed into LaTeX equations & tables in §17.0–§17.2. |
| `E-P2-04` | `dl_for_computer_vision/LICENSE` | MIT License (2024) attributed in `L22` header. |
| `E-P2-06` | `dl_for_cv/requirements.txt` | Flagged `torchvision>=0.19` mismatch vs. `>=0.15` for `decode_image` (`L22`). |
| `E-P2-07` | `comp0137/09_CNN/Practical10.ipynb` C21 | Replaced hardcoded Windows path with relative/env path (`L22`). |
| `E-P2-09` | `Part-IIB-Notes/4F12.tex` (`cnn.png`/`CNN.png`) | Logged cross-reference from Ch. 16. |
| `E-P2-14` | `dl_for_cv` `README`/`Plan.md` | Noted `adversarial.py` is iterative $L_2$ PGD/Adam, not FGSM (§17.1.6). |

### C. Additional Inline Mathematical & Code Discrepancies Corrected Directly from Source
- **`dl_for_computer_vision/lecture_notes_1.ipynb` C50 (BatchNorm):** Places $+\epsilon$ outside $\sqrt{\sigma^2}+\epsilon$; corrected to $\sqrt{\sigma_B^2 + \epsilon}$.
- **`dl_for_computer_vision/lecture_notes_1.ipynb` C61 (`IntSlider`):** Uses `max=32` on a 32-element demo list (off-by-one `IndexError` at index 32; should be `max=31` / `len(segs)-1`).
- **`dl_for_computer_vision/salience.py`:** Backpropagates `-F.cross_entropy(out, t)` (scales target gradients by $1 - p_t$ and pushes down competing classes); `L22` differentiates the raw target logit `out[0, class_idx]` directly.
- **`dl_for_computer_vision/lecture_notes_2.ipynb` C30 vs. `transformers_model.py:41`:** Markdown writes $f_i = 2^{i\sigma/D}-1$, whereas code uses `2. ** torch.linspace(0, max_log_scale, embedding_size)` (no `-1`).
- **`COMP0197/Group Project/padding.py:66`:** Unpacks `pad_and_resize_image` return `(padded_array, new_height, new_width)` into `_, width, height` and appends `[width, height]` — accidentally keeping row-major `(H, W)` ordering matching `test_mask[i, :size[i,0], :size[i,1]]`. Fixed variable naming in `L23`.

### D. Verification Environment Note
- **Offline VM constraint:** Third-party packages (`torch`, `torchvision`, `numpy`, `scipy`, `PIL`, `sklearn`, `skimage`, `open_clip`, `ultralytics`, `segmentation_models_pytorch`, `matplotlib`) are not installed on this VM (no `pip`/`apt`). Every numerical figure in Worked Examples 17.1–17.4 and Q1–Q10 was verified with pure Python 3.12 stdlib (`/tmp/m17_verify/verify_m17_math.py`, exact agreement). All Python reference code blocks in Labs `L22` and `L23` were checked via `ast.parse` and `py_compile` and audited for deprecated/buggy APIs; runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
