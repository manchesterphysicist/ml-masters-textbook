# Chapter 25 — Medical Imaging Physics, Classical Computing & Geometric Modeling

> **Module:** `M25` (Part VII — Medical Image Analysis & Healthcare Data Science) | **Difficulty:** Intermediate | **Estimated Reading Time:** 3.5 h | **Lab Time:** 4.5 h | **Companion Labs:** `L31` (*Medical Filtering, MIP/DRR & Marching Cubes AR Meshes*) & `L32` (*2D Spatial Transforms, Rigid 3D ICP & Prostate SMM Fusion*)

### Prerequisites
- **Chapter 01 (`M01`):** matrix norms ($\|\cdot\|_2, \|\cdot\|_F$), orthogonal matrices ($SO(3)$), SVD, and symmetric eigendecomposition.
- **Chapter 04 (`M04`):** 1D/2D discrete convolution, the 2D Discrete Fourier Transform (DFT), `fftshift`/`ifftshift`, and the Convolution Theorem.
- **Chapter 08 (`M08`):** principal component analysis (PCA), sample covariance matrices, and mean centering.
- Everything domain-specific — **CT Hounsfield Units (HU) & windowing**, **MRI (T1/T2/cine-MR)**, **ultrasound (TRUS/fetal US)**, **X-ray cone-beam DRR**, **NIfTI/NRRD/GIPL headers** and `RAS` vs. `(z, y, x)` axis order, **Marching Cubes**, **2D homogeneous pull-back resampling**, **Kabsch/Procrustes $SO(3)$ SVD ICP**, and **dual Gram-matrix PCA Statistical Motion Models (SMMs)** — is developed self-contained in **§25.0–§25.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Convert CT linear attenuation coefficients to **Hounsfield Units (HU)**, apply diagnostic window/level mappings, distinguish CT, MRI, ultrasound, and X-ray DRR physics, and map between NIfTI **`RAS` mm** `(x, y, z)` physical coordinates and NumPy/SimpleITK **`(D, H, W) = (z, y, x)`** array indices without axis-order bugs.
2. Apply numerical hygiene for medical data (IEEE 754 `float16` HU quantization cliff, NumPy 2.x/Pillow 10+ compatibility, views vs. copies, clinician measurement QA, and offline metadata hygiene).
3. Implement signed `float32` 2D spatial/edge/Laplacian filters (avoiding modulo-256 `uint8` wrap-around), non-square 2D FFT filtering (`indexing='ij'` and `ifftshift`), and separable 3D Gaussian smoothing preserving `SimpleITK` spatial metadata (`CopyInformation`).
4. Derive **cone-beam MIP/DRR** spherical raycasting geometry, extract anisotropy-corrected **Marching Cubes** `.stl` surface meshes (`spacing=(sz, sy, sx)`), and navigate 3D SlicerJupyter MRML/CLI workflows.
5. Derive and implement 2D homogeneous transform composition and pull-back `interpn(..., 'splinef2d')` resampling, prove and implement the **Kabsch/Procrustes $SO(3)$ SVD** solution for rigid 3D **ICP** (with reflection guard), and derive **dual Gram-matrix PCA** plus partial-observation OLS/MAP reconstruction for prostate **Statistical Motion Models (SMMs)**.
6. Complete **Companion Labs `L31` and `L32`**, passing all numerical, geometric, and metadata verification checks (`E-P0-35` through `E-P0-39`, `E-P1-04`, `E-P1-05`, `E-P2-07`, `E-P2-08`, `E-P2-13`).

---

## `25.0` Medical Imaging Physics & Formats Bridge

### Unified Notation Bridge

`M25` synthesizes UCL `MPHY0030` (*Programming Foundations for Medical Image Analysis*: classical image filtering, cone-beam MIP, Marching Cubes AR, 3D SlicerJupyter, 2D spatial transforms, rigid 3D ICP, prostate SMM, and scientific Python hygiene). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.7, the table below resolves every notation difference across scripts and notebooks:

| Concept | Canonical Symbol (Ch. 25) | Source Variants Replaced | Scope / Disambiguation |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, x, s$; bold lowercase $\mathbf{x}, \mathbf{y}, \mathbf{t}, \mathbf{u}, \mathbf{b}$; bold uppercase $\mathbf{A}, \mathbf{M}, \mathbf{R}, \mathbf{G}, \mathbf{S}, \mathbf{U}, \mathbf{V}$ | `icp.py`: `x, y, rot`; `transformations.ipynb`: plain $M, A$ | Transpose $\top$; fixed uppercase $N, D, K, P$ for sample/dim/mode/node counts |
| Medical array vs. physical coords | Array index `(D, H, W)` = `(z, y, x)` vs. NIfTI **`RAS` mm** `(x, y, z)` | `script_ar.py`: `GetSpacing()` `(sx,sy,sz)` passed to `(z,y,x)` array | Always print the axis-order tuple next to every tensor shape and spacing vector |
| Resampling / registration warp | $I_{\mathrm{out}}(\mathbf{x}) = I_{\mathrm{in}}(\mathcal{T}(\mathbf{x}))$, $\mathcal{T}(\mathbf{x}) = \mathbf{x} + \mathbf{u}(\mathbf{x})$ | `transformations.ipynb`: $\phi(X,Y) = (X+F_x, Y+F_y)$ | Pull-back convention (matches Ch. 26 `M26` registration) |
| Homogeneous coordinates | $\tilde{\mathbf{x}} = [x, y, 1]^\top \in \mathbb{R}^3$ or $[x, y, z, 1]^\top \in \mathbb{R}^4$ | Unmarked `[x, y, 1]` | Tilde denotes homogeneous lift |
| Point-cloud layout in ICP | Column: $\mathbf{R}_{\mathrm{col}}\mathbf{y}_i + \mathbf{t} \approx \mathbf{x}_i$; Row: $\mathbf{Y}\mathbf{R}_{\mathrm{row}} + \mathbf{1}\mathbf{t}^\top \approx \mathbf{X}$ | `icp.py`: `Y @ rot + t` | Explicitly related by $\mathbf{R}_{\mathrm{row}} = \mathbf{R}_{\mathrm{col}}^\top \in SO(3)$ |
| Norms | $\|\mathbf{x}\|_2$ (Euclidean), $\|\mathbf{A}\|_F$ (Frobenius) | `IterativeClosestPoint.m`: `|...|^2` | Reserve `|\cdot|` for determinant / absolute value / cardinality |
| Regularization & noise variance | $\lambda$ (MAP penalty), $\sigma_n^2$ (measurement noise variance), $\sigma$ (Gaussian filter std) | `02-pca.ipynb`: `lambdas` (eigenvalues) | Subscript $\sigma_{\mathrm{mm}}, \sigma_{\mathrm{vox}}$ for filter width; $\lambda_k$ for Gram/cov eigenvalues inside §25.4 only |
| Spherical angles (DRR) | $\theta_{\mathrm{az}}$ (azimuth), $\theta_{\mathrm{el}}$ (elevation), $r$ (radius) | `script_mip.py`: `az`, `el`, `r` | Avoids clash with general parameter vector $\boldsymbol{\theta}$ |

---

### 1. Imaging Modalities & Signal Physics

Unlike natural RGB photographs (`uint8` in `[0, 255]`, approximately isotropic pixels), clinical images measure physical properties over calibrated 3D/4D volumes.

#### A. Computed Tomography (CT) & Hounsfield Units (HU)
An X-ray beam traversing tissue with spatially varying linear attenuation coefficient $\mu(\mathbf{x})$ (units $\text{cm}^{-1}$ or $\text{mm}^{-1}$) obeys the **Beer–Lambert law**:
$$I_{\mathrm{det}} = I_0 \exp\!\left(-\int_{\mathrm{ray}} \mu(\mathbf{x}(s))\,\mathrm{d}s\right),$$
where $I_0$ is the unattenuated incident photon intensity and $I_{\mathrm{det}}$ is the transmitted intensity at the detector. Filtered back-projection or iterative reconstruction recovers $\mu(\mathbf{x})$, which is standardized relative to water ($\mu_{\mathrm{water}}$) and air ($\mu_{\mathrm{air}} \approx 0$) in **Hounsfield Units (HU)**:
$$\mathrm{HU}(\mathbf{x}) = 1000 \cdot \frac{\mu(\mathbf{x}) - \mu_{\mathrm{water}}}{\mu_{\mathrm{water}} - \mu_{\mathrm{air}}} \approx 1000 \cdot \frac{\mu(\mathbf{x}) - \mu_{\mathrm{water}}}{\mu_{\mathrm{water}}}.$$
By definition, $\mathrm{HU}(\text{water}) = 0$ and $\mathrm{HU}(\text{air}) = -1000$ (with the exact denominator $\mu_{\mathrm{water}} - \mu_{\mathrm{air}}$). Some legacy scanners store unsigned integers (`uint16`) shifted by $+1024$ (or $+1000$); rescaling uses $\mathrm{HU} = \mathrm{slope} \cdot I_{\mathrm{raw}} + \mathrm{intercept}$. Typical ranges: air $\approx -1000$, lung $\approx -700$ to $-500$, fat $\approx -120$ to $-50$, water $\approx 0$, soft tissue/muscle $\approx +20$ to $+60$, spleen/liver $\approx +40$ to $+70$, cortical bone $\approx +700$ to $+3000$, metal implants $> +3000$.

**Windowing (Window Width $W$ and Level $L$):** A human observer (or an 8-bit display) cannot distinguish $4{,}000+$ HU levels simultaneously. A linear window centered at level $L$ with width $W > 0$ clips intensities to $[I_{\min}, I_{\max}] = [L - W/2,\, L + W/2]$ and maps them to $[0, 1]$:
$$I_{\mathrm{win}}(\mathbf{x}) = \operatorname{clip}\!\left(\frac{I_{\mathrm{HU}}(\mathbf{x}) - (L - W/2)}{W},\, 0,\, 1\right).$$
Common presets include **soft tissue** ($W=400, L=40 \implies [-160, 240]\,\text{HU}$), **lung** ($W=1500, L=-600 \implies [-1350, 150]\,\text{HU}$), **bone** ($W=2000, L=400 \implies [-600, 1400]\,\text{HU}$), and **spleen** ($W=221, L=53.5 \implies [-57, 164]\,\text{HU}$, used later in `M27`).

#### B. Magnetic Resonance Imaging (MRI)
MRI measures transverse magnetization of hydrogen protons (${}^{1}\mathrm{H}$) in strong static magnetic fields ($1.5\,\text{T}$ or $3\,\text{T}$). Unlike CT HU, raw MRI intensities are **qualitative and uncalibrated** — scaling arbitrarily across scanners, coils, and acquisitions:
- **$\mathbf{T_1}$-weighted (e.g., `MNI152_T1_1mm.nii.gz`):** short TR/TE; fat and white matter appear bright, water/CSF appears dark. Ideal for anatomical detail.
- **$\mathbf{T_2}$-weighted (e.g., `cardiac_t2.nii.gz`):** long TR/TE; fluids, edema, and CSF appear bright; cortical bone appears dark (signal void).
- **Cine-MR:** time-resolved 2D/3D cardiac or respiratory MRI capturing periodic organ motion (used in `M26`).

#### C. Ultrasound (US) & Transrectal Ultrasound (TRUS)
Ultrasound transmits MHz acoustic pulses and records echoes reflected at boundaries with differing acoustic impedance $Z = \rho c$ (density $\times$ sound speed). The normal-incidence power reflection coefficient is
$$R_{\mathrm{ac}} = \left(\frac{Z_2 - Z_1}{Z_2 + Z_1}\right)^2.$$
Coherent interference of sub-wavelength scatterers produces multiplicative **speckle**, while bone/air interfaces ($R_{\mathrm{ac}} \approx 1$) cause strong acoustic shadowing. **TRUS** (`MPHY0030/cw/`, deferred to `M27`) guides prostate biopsy; **fetal US** (`MPHY0041`, `M27`) images prenatal anatomy.

#### D. X-Ray & Digitally Reconstructed Radiography (DRR)
A planar X-ray is a 2D cone-beam perspective projection of 3D attenuation. Given a 3D CT volume, a **DRR** synthesizes a virtual X-ray by casting rays from a point source $\mathbf{x}_0$ through each detector pixel and accumulating attenuation (via Beer–Lambert line integral) or taking the **Maximum Intensity Projection (MIP)** along each ray (§25.3).

| Modality | Physical Quantity | Quantitative Scale? | Typical Raw Dtype | Dominant Artifact / Noise |
|---|---|---|---|---|
| **CT** | X-ray attenuation $\mu$ | Yes (HU) | `int16` (signed) | Beam hardening, metal streak |
| **MRI (T1/T2/cine)** | ${}^1\mathrm{H}$ relaxation ($T_1, T_2$) | No (relative) | `uint8` / `uint16` / `int16` | Bias field, motion, Rician noise |
| **Ultrasound (TRUS/fetal)** | Acoustic impedance echo | No (log-compressed) | `uint8` / `int16` | Speckle, acoustic shadowing |
| **X-Ray / DRR** | Integrated / max $\mu$ | Relative / HU (MIP) | `uint16` / `float32` | Projective superposition, magnification |

---

### 2. Medical Volume File Formats, Headers & Axis Conventions

Clinical image formats bundle a dense N-D intensity array with spatial metadata (voxel spacing, origin, direction cosines / affine matrix, units):
- **NIfTI-1 (`.nii`, `.nii.gz`):** 348-byte header containing `dim[0..7]` (dimensions), `datatype`/`bitpix`, `pixdim[1..7]` (voxel spacing, mm), and two voxel-to-world transforms: **`qform`** (quaternion rigid + spacing) and **`sform`** (full $4\times 4$ affine $\mathbf{A}_{\mathrm{RAS}}$).
- **NRRD (`.nrrd`):** plain-text key–value header plus raw/gzipped payload (used in `3d_slicer_jupyter/tutorial_data/MRBrainTumor1.nrrd`).
- **GIPL (`.gipl`):** Guy's Image Processing Lab format (used in `MPHY0030/cw/data/case001_trus.zip`, deferred to `M27`).
- **Raw / MATLAB / NumPy (`.dat`, `.mat`, `.npy`):** **no** standardized spatial header — voxel spacing must be stored separately (e.g., `voxdims` in `test_lung_ct.mat`).

> **Note:** Zero DICOM (`.dcm`) files exist on disk in `MPHY0030`; clinical DICOM-to-NIfTI conversion (`dcm2niix`) produces the NIfTI-1 headers examined here.

#### The `RAS` Physical Frame vs. Array `(D, H, W) = (z, y, x)` Order
NIfTI stores physical coordinates in **`RAS+`** (millimeters): **$+x$ = Right**, **$+y$ = Anterior**, **$+z$ = Superior**. A voxel index $\mathbf{i} = [i, j, k]^\top$ maps to physical world coordinates $\mathbf{p}_{\mathrm{RAS}} = [x, y, z]^\top$ via the $4\times 4$ homogeneous affine matrix (`sform` / `qform`):
$$\begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix} = \mathbf{A}_{\mathrm{RAS}} \begin{bmatrix} i \\ j \\ k \\ 1 \end{bmatrix} = \begin{bmatrix} \mathbf{D} \operatorname{diag}(s_x, s_y, s_z) & \mathbf{o} \\ \mathbf{0}^\top & 1 \end{bmatrix} \begin{bmatrix} i \\ j \\ k \\ 1 \end{bmatrix},$$
where $\mathbf{D} \in O(3)$ holds the direction cosines and $\mathbf{o} \in \mathbb{R}^3$ is the origin (center of voxel $(0, 0, 0)$ in mm).

**Critical library convention difference (axis reversal):**
- **`nibabel`:** `vol.get_fdata()` / `vol.dataobj` keeps NIfTI's disk order **`(x, y, z)`** (and `(x, y, z, t)` for 4D); `vol.header.get_zooms()` returns `(sx, sy, sz, ...)`; `vol.affine` is $\mathbf{A}_{\mathrm{RAS}}$.
- **`SimpleITK`:** `img.GetSize()` and `img.GetSpacing()` return **`(x, y, z)`** (or `(x, y, z, t)` for 4D), whereas **`sitk.GetArrayFromImage(img)`** returns a NumPy array in **C-contiguous reversed order `(z, y, x)`** (and `(t, z, y, x)` for 4D)! Always reverse `spacing[:3][::-1] == (sz, sy, sx)` before passing to NumPy/scikit-image functions.

**Verified headers from `MPHY0030` datasets (read-only NIfTI-1 inspection):**

| File | `ndim` | Disk `shape` `(x,y,z[,t])` | `SimpleITK` array shape | `pixdim` `(sx,sy,sz[,dt])` mm | NIfTI `datatype` | `sform` / `qform` |
|---|---|---|---|---|---|---|
| `augmented_reality/data/image.nii.gz` | 3 | `(192, 160, 256)` | `(256, 160, 192)` `(z,y,x)` | `(2.0, 2.0, 2.0)` | `4` (`int16`) | `sform=2`, diag `(2, 2, 2)` |
| `augmented_reality/data/masks.nii.gz` | 4 | `(192, 160, 256, 13)` | `(13, 256, 160, 192)` `(t,z,y,x)` | `(2.0, 2.0, 2.0, 1.0)` | `256` (`int8`) | `sform=2`, diag `(2, 2, 2)` |
| `image_filtering_3d/data/cardiac_t2.nii.gz` | 3 | `(230, 229, 47)` | `(47, 229, 230)` `(z,y,x)` | `(1.0, 1.0, 1.0)` | `2` (`uint8`) | `sform=2`, diag `(1, 1, 1)` |
| `spatial_transformations/data/MNI152_T1_1mm.nii.gz` | 3 | `(182, 218, 182)` | `(182, 218, 182)` `(z,y,x)` | `(1.0, 1.0, 1.0)` | `4` (`int16`) | `qform=sform=4` (see below) |

---

### Worked Example 25.0 — CT HU, Windowing & MNI152 `RAS` Mapping

1. **Linear attenuation to HU.** Using $\mu_{\mathrm{water}} = 0.206\,\text{cm}^{-1}$ and $\mu_{\mathrm{air}} = 0.00024\,\text{cm}^{-1}$:
   $$\begin{aligned}
   \mathrm{HU}_{\mathrm{air}} &= 1000\cdot\frac{0.00024 - 0.206}{0.206} = -998.83, \\
   \mathrm{HU}_{\mathrm{lung}} &= 1000\cdot\frac{0.055 - 0.206}{0.206} = -733.01, \\
   \mathrm{HU}_{\mathrm{water}} &= 1000\cdot\frac{0.206 - 0.206}{0.206} = 0.00, \\
   \mathrm{HU}_{\mathrm{soft}} &= 1000\cdot\frac{0.214 - 0.206}{0.206} = +38.83, \\
   \mathrm{HU}_{\mathrm{bone}} &= 1000\cdot\frac{0.430 - 0.206}{0.206} = +1087.38.
   \end{aligned}$$
   *(Using the exact denominator $\mu_{\mathrm{water}}-\mu_{\mathrm{air}}$ sets $\mathrm{HU}_{\mathrm{air}} \equiv -1000.00$ exactly.)*

2. **Windowing.** Under the **soft-tissue** window ($W=400, L=40 \implies [-160, 240]\,\text{HU}$):
   - $\mathrm{HU}=-1000$ (air) $\to 0.0000$ (`uint8` `0`).
   - $\mathrm{HU}=0$ (water) $\to (0 - (-160))/400 = 0.4000$ (`uint8` `102`).
   - $\mathrm{HU}=40$ (soft tissue) $\to 0.5000$ (`uint8` `128`).
   - $\mathrm{HU}=120$ (enhanced vessel) $\to 0.7000$ (`uint8` `178`).
   - $\mathrm{HU}=1000$ (bone) $\to 1.0000$ (`uint8` `255`).

   Under the **spleen** window ($W=221, L=53.5 \implies [-57, 164]\,\text{HU}$):
   - $\mathrm{HU}=-100 \to 0.0000$, $\mathrm{HU}=53.5 \to 0.5000$, $\mathrm{HU}=100 \to (100+57)/221 = 0.7104$ (`uint8` `181`), $\mathrm{HU}=300 \to 1.0000$.

3. **MNI152 `RAS` voxel-to-world transform.** From the verified NIfTI-1 header of `MNI152_T1_1mm.nii.gz`:
   $$\mathbf{A}_{\mathrm{RAS}} = \begin{bmatrix} -1 & 0 & 0 & 90 \\ 0 & 1 & 0 & -126 \\ 0 & 0 & 1 & -72 \\ 0 & 0 & 0 & 1 \end{bmatrix}.$$
   Notice $\det(\mathbf{A}_{3\times 3}) = -1.0$ (left-handed/neurological flip along $x$: increasing index $i$ moves Right $\to$ Left). Evaluating key voxels:
   - Anterior commissure origin $(i, j, k) = (90, 126, 72)$: $(-90+90,\, 126-126,\, 72-72)^\top = (0.0, 0.0, 0.0)^\top\,\text{mm}$.
   - Voxel $(45, 109, 100)$: $(-45+90,\, 109-126,\, 100-72)^\top = (45.0, -17.0, 28.0)^\top\,\text{mm}$ ($45\,\text{mm}$ Right, $17\,\text{mm}$ Posterior, $28\,\text{mm}$ Superior).
   - Corner $(0, 0, 0)$: $(90.0, -126.0, -72.0)^\top\,\text{mm}$.

---

## `25.1` Python Scientific Hygiene Refresher

This section consolidates the essential numerical and data-hygiene foundations from `MPHY0030/tutorials/{intro_to_python_exercises,scientific_computing_exercises,legacy/scientific_computing,legacy/scientific_computing_2022}/` (which also serve as the optional Python setup refresher cross-referenced from `Ch. 01`).

### 1. IEEE 754 Floating-Point Precision & The `float16` HU Cliff

IEEE 754 binary floating point represents numbers as $(-1)^s \cdot (1 + f) \cdot 2^{e - b}$:

| Dtype | Total Bits | Exponent Bits ($e$, bias $b$) | Significand Bits ($p$, incl. implicit 1) | Unit Roundoff $u = 2^{-p}$ | Range (finite max) | Exact Integer Limit ($2^p$) |
|---|---:|---:|---:|---:|---:|---:|
| **`float16`** | 16 | 5 ($b=15$) | 11 | $2^{-11} \approx 4.88\times 10^{-4}$ | $65{,}504$ | $2{,}048$ |
| **`float32`** | 32 | 8 ($b=127$) | 24 | $2^{-24} \approx 5.96\times 10^{-8}$ | $3.40\times 10^{38}$ | $16{,}777{,}216$ |
| **`float64`** | 64 | 11 ($b=1023$) | 53 | $2^{-53} \approx 1.11\times 10^{-16}$ | $1.80\times 10^{308}$ | $9.01\times 10^{15}$ |

For any normal interval $[2^k, 2^{k+1})$, the spacing between adjacent representable numbers (one **ULP**, unit in the last place) is $2^{k-(p-1)}$. In **`float16`** ($p=11$):
- On $[1024, 2048)$ ($k=10$): $\mathrm{ULP} = 2^{10-10} = \mathbf{1.0}$ (integer resolution only — half-HU values like `1024.5` round to even `1024.0`).
- On $[2048, 4096)$ ($k=11$): $\mathrm{ULP} = 2^{11-10} = \mathbf{2.0}$ (every odd HU is unrepresentable: `2049.0 -> 2048.0`, `3071.0 -> 3072.0` under round-to-nearest-even).
- On $[4096, 8192)$ ($k=12$): $\mathrm{ULP} = \mathbf{4.0}$ (`4098.0 -> 4096.0`).

Because CT metal implants and dense cortical bone exceed $2048\,\text{HU}$ (and raw unsigned CT volumes with $+1024$ offset shift normal bone into $[1700, 4000]$), casting a CT volume to `float16` (as in `script_mip.py:14`, **`E-P2-13`**) destroys integer HU precision. **Rule:** Always cast raw medical images (`uint8`, `uint16`, `int16`) to **`float32`** for filtering/DRR/deep learning and **`float64`** for geometric solvers (ICP, PCA, matrix inversions).

### 2. Integer Overflow, Views vs. Copies & Banker's Rounding
- **Unsigned wrap-around (`E-P1-04`):** In NumPy 2.0+, out-of-bounds integer casts like `np.array(-1, dtype=np.uint16)` or `np.array(65536, dtype=np.uint16)` raise `OverflowError` instead of silently wrapping (`legacy/scientific_computing/3-Numerical-Python.ipynb` C23–24). Subtracting two `uint8` images still wraps modulo $256$ unless cast to signed `int16` or `float32` first!
- **Views vs. copies:** Basic slices `b = a[1:5, :]` return a **view** sharing memory (`np.shares_memory(a, b) is True`); mutating `b` silently mutates `a`. Fancy indexing `a[idx]` or calling `.copy()` allocates an independent array.
- **Banker's rounding:** Python 3's `round()` and `np.round()` use **round-half-to-even** (`round(2.5) == 2`, `round(3.5) == 4`) to eliminate systematic upward bias across large sample aggregates.
- **Modernized APIs (`E-P1-04`, `E-P1-05`):**
  - Replace removed NumPy aliases `np.bool`, `np.int`, `np.float`, `np.NAN`, `np.matrix`, `np.trapz` with `bool`, `int`, `float`, `np.nan`, `@`, `np.trapezoid` (note `3-Numerical-Python.ipynb` C8 mentions `np.bool`).
  - Replace removed Pillow 10+ constants `Image.NEAREST`, `Image.LANCZOS`, `Image.ANTIALIAS` with `Image.Resampling.NEAREST` and `Image.Resampling.LANCZOS` (note `6-Images.ipynb` C41–44).

### 3. Clinical Tabular Hygiene: `clinician_*.txt` & `IXI.xls` Metadata
- **Compiled vs. interpreted refresher:** `legacy/scientific_computing/bad_sum.c` intentionally demonstrates compile-time errors (undeclared variable `c`, `print` instead of `printf`), whereas `bad_sum.py` runs until the dynamic error line.
- **Inter-pupillary distance (PD) dataset (`clinician_1.txt`, `clinician_2.txt`, 100 measurements each in cm):**
  - `clinician_1.txt`: $n=100$, $\min=2.0000\,\text{cm}$, $\max=13.3681\,\text{cm}$, mean $= 6.3470\,\text{cm}$, std (`ddof=0`) $= 2.3910\,\text{cm}$, std (`ddof=1`) $= 2.4031\,\text{cm}$.
  - `clinician_2.txt`: $n=100$, $\min=2.0000\,\text{cm}$, $\max=14.3903\,\text{cm}$, mean $= 5.9404\,\text{cm}$, std (`ddof=0`) $= 2.3299\,\text{cm}$, std (`ddof=1`) $= 2.3416\,\text{cm}$.
  - Mean absolute inter-clinician disagreement: $0.4270\,\text{cm}$; **8 anomalous cases** with $|\mathrm{PD}_1 - \mathrm{PD}_2| > 1.0\,\text{cm}$ (0-based indices `[87, 88, 92, 93, 94, 95, 98, 99]`).
- **Bugs fixed from `scientific_computing_exercises.py` (`E-P0-39`, `E-P2-07`):**
  1. L166–167, L308–309, L362 hardcode author desktop paths `/home/s-sd/Desktop/...` (retina JPEGs are absent `[UNVERIFIED / SKIPPED]`; clinician files reside at `tutorials/legacy/scientific_computing_2022/clinician_{1,2}.txt`).
  2. L169–173 compute `np.mean(a)` / `np.std(b)` on **`np.eye(4)` identity arrays** instead of `clin_a` / `clin_b`!
  3. L334 **swaps `curve_fit` arguments**: calls `curve_fit(my_gaussian, n_clin_a[:], bins_clin_a[:-1])` instead of `curve_fit(my_gaussian, bin_centers, n_clin_a)`. Note also `bin_centers = 0.5 * (edges[:-1] + edges[1:])` avoids the manual half-bin shift hack on L343.
  4. L348 titles Clinician 1's fitted curve `'Clinician 2'`; L377 ignores the `popt` parameter; L385–386 runs `np.argmin(np.abs(clin_a[index] - bins))` on `n_bins + 1` edges, risking `IndexError` when the point lies closest to the rightmost edge (use `np.clip(np.searchsorted(edges, val, side='right') - 1, 0, n_bins - 1)`).
  5. L185–186 `np.random.randint(0, 9, ...)` excludes `9` (upper bound is exclusive; use `rng.integers(0, 10, size=20)`).
  6. L256–286 picks polynomial degree by lowest *training* MSE (always selects maximum degree — must use validation/CV error, see `Ch. 06`).
- **Pandas & offline metadata hygiene (`5-Tables.ipynb`, `E-P2-08`):** `IXI.xls` (plain-HTTP `http://biomedic.doc.ic.ac.uk/...`) and `6-Images.ipynb` C14 (`https://thispersondoesnotexist.com/image`) rely on live external URLs and are **absent on disk `[UNVERIFIED / SKIPPED]`**. When filtering clinical metadata (`HEIGHT`, `WEIGHT`), filter strictly positive plausible bounds (`(df['HEIGHT'] > 0) & (df['HEIGHT'] < 300)`) and use `.copy()` or `.loc[...]` to prevent pandas `SettingWithCopyWarning`.
- **Minor `intro_to_python_exercises` fixes (`E-P2-13`):**
  - `calorie_tracker.py:6` comments `"Harris–Benedict equation"` while L14–18 implement **Mifflin–St Jeor** ($10w + 6.25h - 5a + \{+5\text{ (m)},\, -161\text{ (f)}\}$).
  - `folder_declutter.py:17` omits a comma between `'gif' 'ico'`, creating Python implicit string concatenation `'gifico'` (misclassifying both `.gif` and `.ico`).
  - `intro_to_python_lecture_exercises.py:27` writes `(4 % 0)` (modulo-by-zero error; meant `4 % 2`).

### Worked Example 25.1 — Clinician PD 8-Bin Histogram & `float16` Error

Using the 100 values from `clinician_1.txt` ($\min=2.0000$, $\max=13.3681$), the 8 equal-width bin edges (width $\Delta = 1.4210\,\text{cm}$) are:
$$[2.0000,\, 3.4210,\, 4.8420,\, 6.2630,\, 7.6841,\, 9.1051,\, 10.5261,\, 11.9471,\, 13.3681],$$
with bin centers `[2.7105, 4.1315, 5.5525, 6.9736, 8.3946, 9.8156, 11.2366, 12.6576]` and counts `[13, 14, 20, 26, 14, 8, 3, 2]` (sum $= 100$; modal bin center $= 6.9736\,\text{cm}$). Fitting a Gaussian via `curve_fit(my_gaussian, bin_centers, counts, p0=[26.0, 6.35, 2.40, 0.0])` ensures `xdata` (cm) and `ydata` (counts) are correctly ordered.

In `float16`, converting exact HU values verifies the ULP doubling staircase: `1024.5 -> 1024.0` (err `-0.5`), `2049.0 -> 2048.0` (err `-1.0`), `3071.0 -> 3072.0` (err `+1.0`), and `4098.0 -> 4096.0` (err `-2.0`).

---

## `25.2` 2D Spatial/Edge/FFT Filtering & Separable 3D Gaussian Smoothing

### 1. 2D Spatial Filtering: Smoothing & Edge/Derivative Operators

For a 2D discrete image $I[r, c]$ and kernel $H[p, q]$ of size $(2a+1)\times(2b+1)$, **2D discrete convolution** is
$$(I * H)[r, c] = \sum_{p=-a}^{a}\sum_{q=-b}^{b} I[r - p,\, c - q]\, H[p, q].$$
(Correlation replaces $r-p, c-q$ with $r+p, c+q$; for symmetric kernels like box and Gaussian, convolution and correlation coincide. For antisymmetric edge kernels like Sobel, convolution negates the correlation sign.)

- **Box filter** ($K\times K$, entries $1/K^2$): uniform smoothing; attenuates noise variance by $1/K^2$ for i.i.d. noise, but causes boxy ringing in frequency space (sinc transfer function).
- **Gaussian filter** $g_\sigma(x, y) = \frac{1}{2\pi\sigma^2}\exp\!\big(-(x^2+y^2)/(2\sigma^2)\big)$: isotropic, non-negative, minimum time–frequency uncertainty, no ringing.
- **Median filter** ($K\times K$): **nonlinear** rank-order filter replacing $I[r, c]$ with the window median. Preserves sharp step edges while rejecting impulse ("salt-and-pepper") noise.

#### Directional Derivatives, Sobel, Prewitt, DoG & True Laplacian
First-order edge detectors approximate $\nabla I = [\partial_r I,\, \partial_c I]^\top$:
$$\mathbf{S}_c = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad \mathbf{S}_r = \mathbf{S}_c^\top, \qquad \mathbf{P}_c = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \qquad \mathbf{P}_r = \mathbf{P}_c^\top.$$
Sobel weights the center row by $2$ (a separable product of $[1, 2, 1]^\top$ smoothing and $[-1, 0, 1]$ central difference), giving slightly better rotational isotropy than Prewitt. Gradient magnitude and orientation are $\|\nabla I\|_2 = \sqrt{G_r^2 + G_c^2}$ and $\theta = \operatorname{atan2}(G_r, G_c)$.

For noise-robust differentiation, convolve with derivatives of a 1D Gaussian (using the identity $(I * g_\sigma)' = I * g_\sigma'$):
$$g_\sigma'(x) = -\frac{x}{\sigma^2} g_\sigma(x), \qquad g_\sigma''(x) = \left(\frac{x^2}{\sigma^4} - \frac{1}{\sigma^2}\right) g_\sigma(x).$$
The **Laplacian** (isotropic second-order operator) and **Laplacian of Gaussian (LoG)** **must sum** the pure second partial derivatives across all spatial axes:
$$\nabla^2 I = \frac{\partial^2 I}{\partial r^2} + \frac{\partial^2 I}{\partial c^2} \approx I * \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}, \qquad \mathrm{LoG}_\sigma(I) = \frac{\partial^2 (I * g_\sigma)}{\partial r^2} + \frac{\partial^2 (I * g_\sigma)}{\partial c^2}.$$

> **Erratum Resolved (`E-P0-37`, `script_filtering.py:51-79`):** The upstream script commits three bugs: (1) casts signed `float32` derivatives directly via `.astype('uint8')`, wrapping every negative gradient modulo $256$ (e.g., $-120 \mapsto 136$, destroying zero-crossings and edge polarity); (2) saves **single-axis** 1D second derivatives (`gaussian_filter1d(..., order=2, axis=0/1)`) mislabeled as `laplacian_s*_d*.png`, omitting the sum $\partial_{rr} + \partial_{cc}$; (3) duplicates the `ones_3by3.png` block on L33–35. **Fix:** Save signed derivatives after linear rescaling (or zero-centered mapping `127.5 + 127.5 * img / max_abs`) or keep raw `float32` arrays, and compute `lap = d2r + d2c` (or `scipy.ndimage.gaussian_laplace`).

---

### 2. 2D Frequency-Domain (FFT) Filtering

By the 2D Convolution Theorem (`Ch. 04` §04.5), circular spatial convolution corresponds to pointwise multiplication in the 2D DFT domain:
$$\mathcal{F}\{I * h\}[u, v] = \mathcal{F}\{I\}[u, v] \cdot H[u, v].$$
For a non-square image $I \in \mathbb{R}^{M \times N}$:
1. Build centered frequency-index grids using **`indexing='ij'`** so `grid_u.shape == grid_v.shape == (M, N)`:
   ```python
   u = np.arange(M) - M // 2
   v = np.arange(N) - N // 2
   grid_u, grid_v = np.meshgrid(u, v, indexing="ij")
   H = np.exp(-s * (grid_u**2 + grid_v**2))  # DC weight H[M//2, N//2] == 1.0
   ```
   *(Default `indexing='xy'` returns `(N, M)`, crashing on non-square images!)*
2. Notice the **DC normalization distinction**: to preserve mean image intensity in the frequency domain, the transfer function must satisfy **$H(0, 0) = 1$** (not $\sum H[u,v] = 1$, which scales the filtered image by $1/(MN)$ — `script_fft.py:15` divides by `kernel.sum()` then masks the scaling factor via min-max normalization on L25!).
3. Apply `fftshift` before multiplying by the centered $H$, then **`ifftshift` before `ifft2`**:
   $$I_{\mathrm{filt}} = \operatorname{Re}\!\Big(\mathcal{F}^{-1}\!\big(\operatorname{ifftshift}(\operatorname{fftshift}(\mathcal{F}\{I\}) \odot H)\big)\Big).$$

**Proof of the missing-`ifftshift` artifact:** Omitting `ifftshift` leaves the spectrum shifted by $(M/2, N/2)$ (for even $M, N$). By the DFT modulation property,
$$\mathcal{F}^{-1}\!\big\{G[(u - M/2)\bmod M,\, (v - N/2)\bmod N]\big\}[m, n] = (-1)^{m+n}\, g[m, n].$$
Every checkerboard pixel flips sign! Taking `np.abs(img1)` hides the sign flips for strictly positive images, but breaks signed filtering (high-pass / band-pass / edge filters) and zero-mean residuals.

> **Erratum Resolved (`E-P0-37`, `script_fft.py:13,21-22`):** Fixed `meshgrid(..., indexing='ij')`, added `np.fft.ifftshift(...)` before `ifft2`, replaced the miscommented `np.abs(img1) # real part` with `np.real(...)`, and set DC gain $H(0,0)=1$.

---

### 3. Separable 3D Gaussian Smoothing & Metadata Preservation

A 3D isotropic Gaussian kernel of width $\sigma$ factors into a product of three 1D Gaussians:
$$G_\sigma(z, y, x) = \frac{1}{(2\pi\sigma^2)^{3/2}} \exp\!\left(-\frac{z^2 + y^2 + x^2}{2\sigma^2}\right) = g_\sigma(z)\, g_\sigma(y)\, g_\sigma(x), \qquad g_\sigma(t) = \frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{t^2}{2\sigma^2}\right).$$
Therefore, by associativity of linear convolution,
$$(V * G_\sigma)[z, y, x] = \Big(\big((V * g_\sigma^{(x)}) * g_\sigma^{(y)}\big) * g_\sigma^{(z)}\Big)[z, y, x].$$
**Computational complexity (truncation at $\pm 3\sigma$, odd tap length $K = 2\lfloor 3\sigma \rfloor + 1$):**
- Direct 3D convolution on $N_{\mathrm{vox}} = D H W$ voxels: **$N_{\mathrm{vox}} K^3$** multiply–accumulates (MACs).
- Separable 3-pass 1D convolution: **$3 N_{\mathrm{vox}} K$** MACs — a speedup of **$K^2 / 3$**.

**Anisotropic physical smoothing:** Medical volumes often have thick slices (e.g., $s_z = 3.0\,\text{mm}$, $s_y = s_x = 0.75\,\text{mm}$). For an isotropic physical blur of $\sigma_{\mathrm{mm}}$ mm, each axis needs a **different** voxel-space standard deviation:
$$\sigma_{\mathrm{vox}} = \left(\frac{\sigma_{\mathrm{mm}}}{s_z},\; \frac{\sigma_{\mathrm{mm}}}{s_y},\; \frac{\sigma_{\mathrm{mm}}}{s_x}\right).$$
When writing the filtered volume back with `SimpleITK`, **always call `out_img.CopyInformation(in_img)`** so origin, spacing, and direction cosines are preserved — otherwise the viewer resets the volume to $(0, 0, 0)$ with unit $(1, 1, 1)\,\text{mm}$ spacing!

> **Erratum Resolved (`E-P0-37`, `script_if3.py:29-30`):** Clip `np.clip(image, 0, 255).astype(np.uint8)` (or save as `np.float32`) instead of unclipped `image.astype(np.uint8)`, and fix typo `"filtred"`. Note Python uses `int(sigma*3)` vs. MATLAB `round(sigma*3)` (identical for integer `sigma`).

---

### Worked Example 25.2 — 2D Sobel/Laplacian, Non-Square 2D DFT & 3D Separability

1. **2D edge operators & `uint8` wrap-around.** Consider the $5\times 5$ vertical step image (every row is `[10, 10, 50, 90, 90]`):
   - At $(r, c) = (2, 1)$: $G_c = 1\cdot(-10) + 2\cdot(-10) + 1\cdot(-10) + 1\cdot 50 + 2\cdot 50 + 1\cdot 50 = \mathbf{+160}$; $\nabla^2 I = 10 + 10 + 10 + 50 - 4(10) = \mathbf{+40}$.
   - At $(2, 2)$: $G_c = 4(90 - 10) = \mathbf{+320}$; $\nabla^2 I = 50 + 50 + 10 + 90 - 4(50) = \mathbf{0}$ (zero-crossing!).
   - At $(2, 3)$: $G_c = \mathbf{+160}$; $\nabla^2 I = 90 + 90 + 50 + 90 - 4(90) = \mathbf{-40}$.
   - For the **reversed** step edge (`[90, 90, 50, 10, 10]`), $G_c = [-160, -320, -160]$. Casting directly to `uint8` wraps $-160 \bmod 256 = \mathbf{96}$, $-320 \bmod 256 = \mathbf{192}$, and $-40 \bmod 256 = \mathbf{216}$ — fabricating bright false edges! (And `-120 % 256 = 136`.)

2. **Non-square $(4, 6)$ 2D DFT with `ifftshift`.** On the synthetic $(4, 6)$ array $I[m, n] = m + 2n + 5\big((mn)\bmod 3\big)$:
   - Parseval's theorem holds exactly: $\sum |I[m, n]|^2 = \frac{1}{MN}\sum |\hat{I}[u, v]|^2 = \mathbf{2724.000000}$ (diff $= 4.55\times 10^{-13}$).
   - With `indexing='ij'`, the centered Gaussian mask ($s = 0.35$) has shape `(4, 6)` and DC weight $H[2, 3] = 1.0000$, preserving the exact mean intensity ($9.0000 \to 9.0000$).
   - With `ifftshift`: $\max|\operatorname{Im}(g)| = 6.44\times 10^{-15}$, $g[0, 0] = 4.2828$, $g[0, 1] = 3.5842$.
   - Without `ifftshift`: $\max\big|g_{\mathrm{bad}}[m, n] - (-1)^{m+n} g_{\mathrm{good}}[m, n]\big| = 1.85\times 10^{-14}$, confirming the exact checkerboard sign flip!

3. **3D separable Gaussian on `cardiac_t2.nii.gz` `(47, 229, 230)` (`z, y, x`).** For $\sigma = 3$, `tail = 9`, $K = 19$:
   - Raw 1D sum $= 7.508861$ (continuous $\sqrt{2\pi}\sigma = 7.519885$; continuous $[-3\sigma, 3\sigma]$ mass $= \operatorname{erf}(3/\sqrt{2}) = 0.997300$).
   - Normalized endpoint $k[0] = 0.001479$, center $k[9] = 0.133176$, $\sum k = 1.000000000000$.
   - Per-voxel MACs: direct $19^3 = \mathbf{6{,}859}$ vs. separable $3\times 19 = \mathbf{57}$ (**$120.33\times$ speedup**).
   - Total MACs over $N_{\mathrm{vox}} = 47\times 229\times 230 = 2{,}475{,}490$: direct **$16{,}979{,}385{,}910$** vs. separable **$141{,}102{,}930$**.

---

## `25.3` Cone-Beam MIP/DRR Raycasting, Marching Cubes STL Export & 3D SlicerJupyter Interop

### 1. Cone-Beam Geometry & Spherical Raycasting (MIP vs. Beer–Lambert DRR)

In the `MPHY0030` cone-beam geometry (`script_mip.py`), the X-ray point source sits at the origin $\mathbf{x}_0 = [0, 0, 0]^\top$, and a flat detector plane sits at source-to-detector distance $d_{\mathrm{SD}} = 1000\,\text{mm}$ along the $+x_{\mathrm{ray}}$ (anterior $\to$ posterior) axis.

For detector pixel center $(u, v)$ in millimeters (right–left and superior–caudal offsets relative to the principal ray), the detector point in the source frame is $(d_{\mathrm{SD}}, u, v)$. Using the `script_mip.py` spherical parameterization:
$$\theta_{\mathrm{az}} = \operatorname{atan2}(u, v), \qquad \theta_{\mathrm{el}} = \operatorname{atan2}\!\left(d_{\mathrm{SD}},\, \sqrt{u^2 + v^2}\right).$$
Sampling radial distances $r \in [r_{\min}, r_{\max}]$ with step $\Delta r \le \frac{2}{3}\,\text{mm}$ ($n_{\mathrm{samples}} = \lceil 1.5\,(r_{\max} - r_{\min})\rceil$) recovers the Cartesian ray points:
$$\begin{aligned}
x_s(r) &= r \sin(\theta_{\mathrm{el}}), \\
y_s(r) &= r \cos(\theta_{\mathrm{el}})\sin(\theta_{\mathrm{az}}), \\
z_s(r) &= r \cos(\theta_{\mathrm{el}})\cos(\theta_{\mathrm{az}}).
\end{aligned}$$
Verification of unit direction: $x_s^2 + y_s^2 + z_s^2 = r^2\big(\sin^2\theta_{\mathrm{el}} + \cos^2\theta_{\mathrm{el}}(\sin^2\theta_{\mathrm{az}} + \cos^2\theta_{\mathrm{az}})\big) = r^2$, and
$$\frac{x_s}{d_{\mathrm{SD}}} = \frac{y_s}{u} = \frac{z_s}{v} = \frac{r}{\sqrt{d_{\mathrm{SD}}^2 + u^2 + v^2}}.$$
An object at source-to-object distance $d_{\mathrm{SO}} < d_{\mathrm{SD}}$ experiences **perspective magnification** $M = d_{\mathrm{SD}} / d_{\mathrm{SO}} > 1$.

Along each ray, volume intensities are evaluated via **trilinear interpolation** (`scipy.interpolate.interpn(..., method='linear', bounds_error=False, fill_value=0.0)`):
- **MIP (Maximum Intensity Projection):** $\mathrm{DRR}_{\mathrm{MIP}}(u, v) = \max_{r \in [r_{\min}, r_{\max}]} V(\mathbf{p}(r))$. Highlights high-attenuation structures (bone, contrast vessels, lung nodules).
- **Physical Beer–Lambert DRR (attenuation integral):** $\mathrm{DRR}_{\mathrm{att}}(u, v) = \sum_k \mu\big(V(\mathbf{p}(r_k))\big)\,\Delta r$ (or $I_0 \exp(-\sum_k \mu_k \Delta r)$ for realistic radiograph polarity).

> **Erratum Resolved (`E-P2-13`, `script_mip.py:14,19,22` & `readme.md:11`):**
> 1. `script_mip.py:14` casts the CT volume to **`float16`** (precision cliff above $2048\,\text{HU}$; §25.1) — use **`float32`**.
> 2. `script_mip.py:19` and `script_mip.m:14` comment `"drr_size cm^2 detector"` despite `d_x2d = 1000` (mm), pixel count `(200, 120)`, and `drr_voxdims = (0.8, 0.8)` **mm** (Python) vs. `[1, 1]` mm (MATLAB), giving physical detector extents $160\times 96\,\text{mm}^2$ (Python) vs. $200\times 120\,\text{mm}^2$ (MATLAB).
> 3. `readme.md:11` instructs students to complete `script_mip.py`, though it is already fully implemented. Typos `"spehrical"` and `"DDR"` fixed here.

---

### 2. Marching Cubes Iso-Surface Extraction & STL Export

To render segmented 3D anatomy (e.g., `masks.nii.gz` with 13 binary ROI masks) inside AR/VR viewers or 3D Slicer, **Marching Cubes** (Lorensen & Cline, 1987) extracts a closed triangular iso-surface $\{ \mathbf{p} \in \mathbb{R}^3 : V(\mathbf{p}) = c_{\mathrm{iso}} \}$ (typically $c_{\mathrm{iso}} = 0.5$ for binary masks):

1. Consider each $2\times 2\times 2$ cell of 8 corner voxels with binary inside/outside labels ($V \ge c_{\mathrm{iso}}$). There are $2^8 = \mathbf{256}$ possible sign configurations, reducing to **15 canonical topological cases** under rotational and complement symmetry (modern implementations such as Lewiner's method in `skimage.measure.marching_cubes` resolve ambiguous face cases to guarantee watertight meshes).
2. For every cube edge connecting corners $\mathbf{p}_0, \mathbf{p}_1$ that straddles the iso-level ($V(\mathbf{p}_0) < c_{\mathrm{iso}} \le V(\mathbf{p}_1)$ or vice versa), linearly interpolate the surface vertex:
   $$\mathbf{p}_{\mathrm{vert}} = \mathbf{p}_0 + t\,(\mathbf{p}_1 - \mathbf{p}_0), \qquad t = \frac{c_{\mathrm{iso}} - V(\mathbf{p}_0)}{V(\mathbf{p}_1) - V(\mathbf{p}_0)} \in [0, 1].$$
3. Connect interpolated edge vertices into triangles according to the lookup table and scale by physical voxel spacing.

#### Fixing the Anisotropic Voxel-Spacing & Scanner-Affine Bug (`E-P0-36`)
In `script_ar.py:11-24`:
```python
mask_id = sitk.ReadImage("data/masks.nii.gz", imageIO="NiftiImageIO")
masks = sitk.GetArrayFromImage(mask_id)   # shape: (13, Z, Y, X) = (t, z, y, x)
vox_dims = mask_id.GetSpacing()           # tuple: (sx, sy, sz, dt) — REVERSED vs masks!
# BUGGY: marching_cubes(masks[ii], spacing=vox_dims[0:3], step_size=2)
```
On `masks.nii.gz`, spacing happens to be isotropic `(2.0, 2.0, 2.0)` mm, masking the bug. On any anisotropic clinical CT (e.g., `(sx, sy, sz) = (0.5, 0.5, 3.0)` mm), passing `(sx, sy, sz)` to a `(z, y, x)` array shrinks $z$ by $6\times$ and stretches $x$ by $6\times$!

**Exact fix (spacing + full scanner affine):**
1. Reverse spacing to match `(z, y, x)`: `spacing_zyx = vox_dims[:3][::-1]`.
2. After `verts_zyx, faces, _, _ = marching_cubes(masks[ii], level=0.5, spacing=spacing_zyx, step_size=2)`, convert physical-scaled `(z, y, x)` vertices to unscaled voxel `(i, j, k)` indices (or pass `spacing=(1.0, 1.0, 1.0)`), and apply the **full $4\times 4$ scanner affine** $\mathbf{A}_{\mathrm{RAS}}$:
   $$\tilde{\mathbf{p}}_{\mathrm{RAS}} = \mathbf{A}_{\mathrm{RAS}} \begin{bmatrix} x_{\mathrm{vox}} \\ y_{\mathrm{vox}} \\ z_{\mathrm{vox}} \\ 1 \end{bmatrix},$$
   where $(x_{\mathrm{vox}}, y_{\mathrm{vox}}, z_{\mathrm{vox}}) = (\text{verts}_{:,2},\, \text{verts}_{:,1},\, \text{verts}_{:,0})$! This handles both anisotropic spacing and oblique gantry/direction-cosine rotations and non-zero origins.
3. Pack each triangle's 3 vertices into an `stl.mesh.Mesh` object and write `roiXX.stl`.

*(MATLAB note: `matlab/script_ar.m:21` processes only mask indices `[3, 6, 8]`, whereas Python extracts all `masks.shape[0] = 13` masks.)*

---

### 3. 3D SlicerJupyter Interoperability

`tutorials/legacy/3d_slicer_jupyter/MPHY0030-SlicerNotebookTutorial.ipynb` runs a **3D Slicer kernel** inside Jupyter via `slicer`, `JupyterNotebooksLib` (`slicernb`), and `sitkUtils` (`su`):
- **MRML Scene & CLI Modules:** Clinical volumes reside as `vtkMRMLScalarVolumeNode` objects inside `slicer.mrmlScene`; built-in C++ CLI filters (`thresholdscalarvolume`, `gaussianblurimagefilter`, `grayscalemodelmaker`) execute synchronously via `slicer.cli.runSync(...)` (or `cliRunSync` with progress reporting) and render interactively with `ipywidgets` (`FloatSlider`, `interact_manual`).
- **SimpleITK Bridge:** `su.PushVolumeToSlicer(sitk_img, targetNode=...)` transfers `SimpleITK` volumes (e.g., `MRBrainTumor1.nrrd` filtered by `SmoothingRecursiveGaussianImageFilter(sigma=3.0)` or edge-preserving `CurvatureFlowImageFilter(iters=5, timeStep=0.25)`) directly into Slicer's 3D/slice views with `SetAutoWindowLevel(False)` to preserve fair intensity comparisons.
- **Notebook errata noted:** C18 text says `"abdominal CT"` while C20 calls `SampleDataLogic().downloadCTChest()`; C20 and C23 both create duplicate `"Filtered"` MRML nodes; slider default values differ from function defaults (`lower=250` vs. `-20`, `sigma=5` vs. `1`).

---

### Worked Example 25.3 — Cone-Beam Ray, Marching Cubes Edge & Anisotropy Distortion

1. **Cone-beam ray coordinates.** Detector pixel $(u, v) = (40.0, -24.0)\,\text{mm}$ at $d_{\mathrm{SD}} = 1000.0\,\text{mm}$:
   $$\theta_{\mathrm{az}} = \operatorname{atan2}(40.0, -24.0) = 2.111216\,\text{rad}\;(120.96^\circ), \qquad \theta_{\mathrm{el}} = \operatorname{atan2}(1000.0, \sqrt{40^2 + 24^2}) = 1.524183\,\text{rad}\;(87.33^\circ).$$
   Distance to detector pixel: $d_{\mathrm{det}} = \sqrt{40^2 + (-24)^2 + 1000^2} = 1001.0874\,\text{mm}$. At ray depth $r = 800.0\,\text{mm}$:
   $$(x_s, y_s, z_s) = (799.1310,\; 31.9652,\; -19.1791)\,\text{mm}, \qquad \|\mathbf{p}\|_2 = 800.0000\,\text{mm}.$$
   Collinearity check: $x_s/1000 = y_s/40 = z_s/(-24) = 0.799131$. An object at $d_{\mathrm{SO}} = 650\,\text{mm}$ is magnified by $M = 1000/650 = 1.5385\times$. For $r \in [500, 1100]\,\text{mm}$, $n_{\mathrm{samples}} = \lceil 1.5\times 600\rceil = 900$.

2. **Marching Cubes edge interpolation.** On an edge with $V(\mathbf{p}_0) = 0.2$, $V(\mathbf{p}_1) = 0.9$, and $c_{\mathrm{iso}} = 0.5$:
   $$t = \frac{0.5 - 0.2}{0.9 - 0.2} = \frac{0.3}{0.7} = 0.4286\;(42.86\%\text{ from }\mathbf{p}_0\text{ toward }\mathbf{p}_1).$$

3. **Anisotropic voxel-spacing bug (`E-P0-36`).** Consider a segmented box of `(10, 20, 20)` voxels in `(z, y, x)` with `GetSpacing() = (0.5, 0.5, 3.0)` mm (`sx, sy, sz`):
   - **Correct** (`spacing = (3.0, 0.5, 0.5)`): physical size `(30.0, 10.0, 10.0)` mm, volume $= 3000.0\,\text{mm}^3$, surface area $= 1400.0\,\text{mm}^2$, diagonal $= 33.17\,\text{mm}$.
   - **Buggy** (`spacing = (0.5, 0.5, 3.0)`): physical size `(5.0, 10.0, 60.0)` mm, **volume $= 3000.0\,\text{mm}^3$** (unchanged!), but surface area $= 1900.0\,\text{mm}^2$ ($+35.7\%$), diagonal $= 61.03\,\text{mm}$, and aspect ratio distorted by $(3.0/0.5)^2 = \mathbf{36\times}$! *A simple volume check does NOT catch this axis swap!*

---

## `25.4` 2D Homogeneous Transforms, Rigid 3D SVD ICP & Prostate Gram-PCA SMM

### 1. 2D Homogeneous Transforms & Pull-Back Resampling (MNI152 MRI)

Using homogeneous coordinates $\tilde{\mathbf{x}} = [x, y, 1]^\top$, all 2D linear-plus-translation transforms form subgroups of $\mathrm{Aff}(2)$ encoded as $3\times 3$ matrices:

| Transform | DoF | Matrix $\mathbf{M}$ | Preserved Geometry |
|---|---:|---|---|
| **Translation** | 2 | $\begin{bmatrix} 1 & 0 & t_x \\ 0 & 1 & t_y \\ 0 & 0 & 1 \end{bmatrix}$ | Orientation, lengths, angles, area |
| **Rotation** (about origin) | 1 | $\begin{bmatrix} \cos\alpha & -\sin\alpha & 0 \\ \sin\alpha & \cos\alpha & 0 \\ 0 & 0 & 1 \end{bmatrix}$ | Origin, lengths, angles, area |
| **Rigid** ($SE(2)$) | 3 | $\mathbf{M}_{\mathrm{trans}}\mathbf{M}_{\mathrm{rot}} = \begin{bmatrix} \cos\alpha & -\sin\alpha & t_x \\ \sin\alpha & \cos\alpha & t_y \\ 0 & 0 & 1 \end{bmatrix}$ | Lengths, angles, area, orientation |
| **Similarity** | 4 | $\begin{bmatrix} s\cos\alpha & -s\sin\alpha & s t_x \\ s\sin\alpha & s\cos\alpha & s t_y \\ 0 & 0 & 1 \end{bmatrix}$ ($s>0$) | Angles, shape ratios (scales area by $s^2$) |
| **Affine** ($\mathrm{Aff}(2)$) | 6 | $\begin{bmatrix} a & b & c \\ d & e & f \\ 0 & 0 & 1 \end{bmatrix}$ ($\det\ne 0$) | Parallelism, straight lines, ratios of areas |

**Non-commutativity proof (`E-P0-39`, `transformations.ipynb` C22):**
$$\mathbf{M}_{\mathrm{trans}}\mathbf{M}_{\mathrm{rot}} = \begin{bmatrix} \mathbf{I} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}\begin{bmatrix} \mathbf{R} & \mathbf{0} \\ \mathbf{0}^\top & 1 \end{bmatrix} = \begin{bmatrix} \mathbf{R} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix} \;\ne\; \begin{bmatrix} \mathbf{R} & \mathbf{R}\mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix} = \mathbf{M}_{\mathrm{rot}}\mathbf{M}_{\mathrm{trans}}.$$
*Note:* Cell 22 writes $\mathbf{M}_{\mathrm{rot}}\mathbf{M}_{\mathrm{trans}} = \begin{bmatrix} \mathbf{R} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}$ — the RHS is actually $\mathbf{M}_{\mathrm{trans}}\mathbf{M}_{\mathrm{rot}}$ (rotate first, then translate).

**Centered rotation:** Rotating about image center $\mathbf{c} = (c_x, c_y)$ conjugates $\mathbf{M}_{\mathrm{rot}}$ by the centering shift $\mathbf{M}_c$ (translation by $-\mathbf{c}$):
$$\mathbf{M}_{\mathrm{centered}} = \mathbf{M}_c^{-1}\, \mathbf{M}_{\mathrm{rot}}\, \mathbf{M}_c = \begin{bmatrix} \mathbf{R} & \mathbf{c} - \mathbf{R}\mathbf{c} \\ \mathbf{0}^\top & 1 \end{bmatrix}.$$
Check: $\mathbf{M}_{\mathrm{centered}} \tilde{\mathbf{c}} = [\mathbf{R}\mathbf{c} + \mathbf{c} - \mathbf{R}\mathbf{c};\, 1] = \tilde{\mathbf{c}}$ (fixed point).

**Pull-back resampling & FOV padding:** To avoid holes/gaps produced by forward ("push") mapping, evaluate the output image on its regular grid $\mathbf{x}$ by **pulling** intensities from input coordinates $\xi = \mathcal{T}(\mathbf{x})$:
$$I_{\mathrm{out}}(\mathbf{x}) = I_{\mathrm{in}}(\mathcal{T}(\mathbf{x})),$$
via `scipy.interpolate.interpn((points_i, points_j), image, xi, method='splinef2d', bounds_error=False, fill_value=0.0)` (full comparison of pull vs. push resampling continues in `Ch. 26`). Applying $\mathbf{M}$ then $\mathbf{M}^{-1}$ incurs non-zero MSE only from (a) interpolation smoothing and (b) boundary cropping where warped pixels exit the FOV — mitigated by zero-padding before resampling.

**Dense control-point warps:** The most general 2D transform assigns a displacement vector to every pixel, $\mathcal{T}(X, Y) = (X + F_x(X, Y),\, Y + F_y(X, Y))$. Regularizing smoothness via interpolation from a coarse $5\times 5$ control-point grid produces plausible smooth deformations (precursor to B-spline FFDs and Demons in `Ch. 26`).

> **Errata Resolved (`E-P0-39`, `transformations.ipynb`):** C1 wrong `header` class; C5 `(0,2)` matrix typo; C7 `'spline2d'` $\to$ **`'splinef2d'`**; C11 labels translation $M_{\mathrm{rot}}$; C21 duplicate `2.2`; C22 **`M_rot @ M_trans` $\to$ `M_trans @ M_rot`**; C24 `st_y` $\to$ `t_y`; C27 length-1 arrays assigned to matrix elements (use `.item()` or `rng.normal()` scalars for NumPy 2.x). Also note the MNI152 coronal slice `volume.dataobj[:, 109, :]` appears rotated because `(x, z)` array axes must be transposed (`np.transpose(..., (1, 0))`) for vertical display with `origin='lower'`.

---

### 2. Rigid 3D Iterative Closest Point (ICP) & Kabsch/Procrustes SVD Proof

Given a fixed target point cloud $\mathbf{X} \in \mathbb{R}^{N_x \times 3}$ and a moving source point cloud $\mathbf{Y} \in \mathbb{R}^{N_y \times 3}$ (in `MPHY0030`, prostate surfaces `points_x.csv`, `points_y.csv`, shape `(642, 3)`, triangles `(1280, 3)` 1-indexed), ICP alternates two steps to minimize the rigid alignment error:
$$\min_{\mathbf{R} \in SO(3),\; \mathbf{t} \in \mathbb{R}^3,\; c:[N_y]\to[N_x]} \sum_{i=1}^{N_y} \big\|\mathbf{R}_{\mathrm{col}}\mathbf{y}_i + \mathbf{t} - \mathbf{x}_{c(i)}\big\|_2^2.$$
In the **row-vector layout** used by `MPHY0030/tutorials/iterative_closest_point/icp.py` (`Y @ R_row + t_row ≈ X`, where $\mathbf{R}_{\mathrm{row}} = \mathbf{R}_{\mathrm{col}}^\top \in SO(3)$):
1. **Correspondence step (k-d tree):** For each transformed source point $\hat{\mathbf{y}}_i = \mathbf{y}_i^\top \mathbf{R}_{\mathrm{row}}^{(k)} + \mathbf{t}^{(k)\top}$, find the nearest target point $c^{(k)}(i) = \arg\min_{j} \|\hat{\mathbf{y}}_i - \mathbf{x}_j\|_2$ via `scipy.spatial.cKDTree(X).query(Y_hat, k=1)` in $\mathcal{O}(N_y \log N_x)$ time.
2. **Closed-form Kabsch / Procrustes update:** Holding correspondences $\tilde{\mathbf{X}} = \mathbf{X}_{c^{(k)},:} \in \mathbb{R}^{N_y \times 3}$ fixed, solve:
   $$\min_{\mathbf{R}_{\mathrm{row}} \in SO(3),\; \mathbf{t} \in \mathbb{R}^3} \big\|\mathbf{Y}\mathbf{R}_{\mathrm{row}} + \mathbf{1}\mathbf{t}^\top - \tilde{\mathbf{X}}\big\|_F^2.$$

#### Complete Derivation of the Kabsch / Procrustes Solution
1. **Eliminate translation $\mathbf{t}$:** Differentiating with respect to $\mathbf{t}$ and setting to zero gives
   $$\mathbf{t}^* = \bar{\mathbf{x}} - \mathbf{R}_{\mathrm{row}}^\top \bar{\mathbf{y}} \quad \Longleftrightarrow \quad \mathbf{t}^{*\top} = \bar{\mathbf{x}}^\top - \bar{\mathbf{y}}^\top \mathbf{R}_{\mathrm{row}},$$
   where $\bar{\mathbf{x}} = \frac{1}{N}\sum_i \tilde{\mathbf{x}}_i$ and $\bar{\mathbf{y}} = \frac{1}{N}\sum_i \mathbf{y}_i$ are the centroids. Let $\mathbf{X}_c = \tilde{\mathbf{X}} - \mathbf{1}\bar{\mathbf{x}}^\top$ and $\mathbf{Y}_c = \mathbf{Y} - \mathbf{1}\bar{\mathbf{y}}^\top$.
2. **Reduce to trace maximization:** Expanding the Frobenius norm and using $\mathbf{R}_{\mathrm{row}}\mathbf{R}_{\mathrm{row}}^\top = \mathbf{I}_3$:
   $$\|\mathbf{Y}_c \mathbf{R}_{\mathrm{row}} - \mathbf{X}_c\|_F^2 = \|\mathbf{Y}_c\|_F^2 + \|\mathbf{X}_c\|_F^2 - 2\operatorname{tr}\!\big(\mathbf{X}_c^\top \mathbf{Y}_c \mathbf{R}_{\mathrm{row}}\big).$$
   Define the cross-covariance matrix $\mathbf{H} = \mathbf{X}_c^\top \mathbf{Y}_c \in \mathbb{R}^{3\times 3}$ and compute its SVD:
   $$\mathbf{H} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top, \qquad \boldsymbol{\Sigma} = \operatorname{diag}(\sigma_1, \sigma_2, \sigma_3), \quad \sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0.$$
   By cyclicity of trace:
   $$\operatorname{tr}(\mathbf{H}\mathbf{R}_{\mathrm{row}}) = \operatorname{tr}(\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \mathbf{R}_{\mathrm{row}}) = \operatorname{tr}(\boldsymbol{\Sigma}\,\mathbf{W}), \qquad \mathbf{W} := \mathbf{V}^\top \mathbf{R}_{\mathrm{row}} \mathbf{U} \in O(3).$$
3. **Optimal orthogonal matrix with $SO(3)$ reflection guard:**
   - Unconstrained over $O(3)$: since $|W_{ii}| \le 1$ and $\sigma_i \ge 0$, $\operatorname{tr}(\boldsymbol{\Sigma}\mathbf{W}) = \sum_i \sigma_i W_{ii} \le \sum_i \sigma_i$, achieved uniquely (when $\sigma_3 > 0$) by $\mathbf{W} = \mathbf{I}_3 \implies \mathbf{R}_{\mathrm{row}} = \mathbf{V}\mathbf{U}^\top$.
   - Constrained to proper rotations $SO(3)$ ($\det(\mathbf{R}_{\mathrm{row}}) = +1$): we need $\det(\mathbf{W}) = \det(\mathbf{V}^\top \mathbf{U}) = \det(\mathbf{V}\mathbf{U}^\top)$. If $\det(\mathbf{V}\mathbf{U}^\top) = -1$ (a reflection), the maximum trace over $\det(\mathbf{W}) = +1$ flips the sign of the **smallest** singular value $\sigma_3$ (Kabsch, 1976):
     $$\mathbf{D} = \operatorname{diag}\!\big(1,\, 1,\, \det(\mathbf{V}\mathbf{U}^\top)\big), \qquad \mathbf{R}_{\mathrm{row}}^* = \mathbf{V}\,\mathbf{D}\,\mathbf{U}^\top \in SO(3).$$
   *(Equivalently, in column-vector notation $\mathbf{R}_{\mathrm{col}}^* = (\mathbf{R}_{\mathrm{row}}^*)^\top = \mathbf{U}\,\mathbf{D}\,\mathbf{V}^\top$.)*

**Convergence guarantee:** Both Step 1 (nearest neighbor) and Step 2 (exact global Procrustes minimum) can only decrease or preserve the non-negative sum-of-squares objective $J \ge 0$. Hence $J^{(0)} \ge J^{(1)} \ge \dots \ge 0$ is monotonically non-increasing and guaranteed to converge to a **local minimum** (sensitive to initialization; centroid initialization handles pure translation offsets).

> **CRITICAL Erratum Resolved (`E-P0-35`, `icp.py:12,19,48-57`):**
> 1. **`icp.py:12,19`:** `self.transform = np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]])` defaults to **`int64`**, silently truncating the initial float centroid translation `x_mean - y_mean` to integers! **Fix:** pass `dtype=np.float64`.
> 2. **`icp.py:48-57`:** `v, _, u = np.linalg.svd(nx.T @ ny)` assigns **`v = U`** and **`u = V^T`**! Computing `v @ u.T` actually evaluates **$\mathbf{U}\mathbf{V}$** instead of **$\mathbf{V}\mathbf{U}^\top$**, producing a completely wrong rotation (RMSE $= 8.42$ vs. $2.83\times 10^{-15}$ below!). **Fix:** unpack as `u, _, vt = np.linalg.svd(nx.T @ ny)`, then compute `R_row = vt.T @ diag(1, 1, sign) @ u.T` (using `sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0`).
> 3. **MATLAB read-only note (`E-P2-13`, `IterativeClosestPoint.m:54,89`):** Line 101–103 SVD IS correct, but L54 passes `DTriX` (triangulation of `X`) for `tmpPointSetY` (masked only because both clouds have 642 rows), and L89 `if nargin<4` on a 3-arg function always overrides `correct_reflect=false`.

---

### 3. Prostate Statistical Motion Models (SMMs) & Dual Gram-Matrix PCA

In transperineal prostate biopsy (`MPHY0030/tutorials/statistical_motion_model/`), finite-element biomechanical simulations generate $N = 200$ training (and $100$ test) prostate meshes, each with $P = 642$ corresponding 3D surface nodes (`nodes_train.npy`: `float64`, `(642, 3, 200)`; `nodes_test.npy`: `(642, 3, 100)`; `tris.npy`: `uint16`, `(1280, 3)` 0-indexed).

Flattening each mesh in Fortran order gives $\mathbf{x}_n \in \mathbb{R}^D$ with $D = 3P = 1926$ coordinates. Define the mean shape $\bar{\mathbf{x}} = \frac{1}{N}\sum_{n=1}^N \mathbf{x}_n \in \mathbb{R}^D$ and centered data matrix $\tilde{\mathbf{X}} = [\mathbf{x}_1 - \bar{\mathbf{x}}, \dots, \mathbf{x}_N - \bar{\mathbf{x}}] \in \mathbb{R}^{D \times N}$.

#### Dual Gram-Matrix PCA Theorem (High-$D$, Small-$N$)
Directly eigendecomposing the $D\times D$ sample covariance matrix $\mathbf{S} = \frac{1}{N-1}\tilde{\mathbf{X}}\tilde{\mathbf{X}}^\top \in \mathbb{R}^{1926\times 1926}$ costs $\mathcal{O}(D^3)$ time and $\mathcal{O}(D^2)$ memory. Instead, form the much smaller **$N\times N$ symmetric PSD Gram matrix**:
$$\mathbf{G} = \frac{1}{N-1}\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}} \in \mathbb{R}^{200 \times 200}.$$
**Proof:** Suppose $\mathbf{G}\mathbf{v}_k = \lambda_k \mathbf{v}_k$ with unit $\|\mathbf{v}_k\|_2 = 1$ and **$\lambda_k > 0$**. Left-multiply both sides by $\tilde{\mathbf{X}}$:
$$\left(\frac{1}{N-1}\tilde{\mathbf{X}}\tilde{\mathbf{X}}^\top\right)(\tilde{\mathbf{X}}\mathbf{v}_k) = \lambda_k\,(\tilde{\mathbf{X}}\mathbf{v}_k) \quad \Longleftrightarrow \quad \mathbf{S}\,(\tilde{\mathbf{X}}\mathbf{v}_k) = \lambda_k\,(\tilde{\mathbf{X}}\mathbf{v}_k).$$
Thus every nonzero eigenvalue $\lambda_k > 0$ of $\mathbf{G}$ is an eigenvalue of $\mathbf{S}$, with corresponding normalized eigenvector (principal mode of shape variation):
$$\mathbf{u}_k = \frac{\tilde{\mathbf{X}}\mathbf{v}_k}{\|\tilde{\mathbf{X}}\mathbf{v}_k\|_2} = \frac{\tilde{\mathbf{X}}\mathbf{v}_k}{\sqrt{(N-1)\lambda_k}},$$
since $\|\tilde{\mathbf{X}}\mathbf{v}_k\|_2^2 = \mathbf{v}_k^\top (\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})\mathbf{v}_k = (N-1)\mathbf{v}_k^\top \mathbf{G}\mathbf{v}_k = (N-1)\lambda_k$. Orthonormality holds because $\mathbf{u}_j^\top \mathbf{u}_k = \frac{\mathbf{v}_j^\top (N-1)\mathbf{G}\mathbf{v}_k}{(N-1)\sqrt{\lambda_j\lambda_k}} = \delta_{jk}$.

**Exact rank deficit:** Because every row of $\tilde{\mathbf{X}}$ sums to zero ($\tilde{\mathbf{X}}\mathbf{1}_N = \mathbf{0}$), $\mathbf{1}_N$ lies in $\ker(\mathbf{G})$. Therefore $\operatorname{rank}(\mathbf{G}) \le N - 1$ (**at least one eigenvalue is identically zero** — $\lambda_{200} = 0$!).

**Linear generative shape model:** Keeping the top $K \le N - 1$ modes $\mathbf{U}_K = [\mathbf{u}_1, \dots, \mathbf{u}_K] \in \mathbb{R}^{D\times K}$:
$$\mathbf{x}(\mathbf{b}) = \bar{\mathbf{x}} + \mathbf{U}_K \mathbf{b}, \qquad b_k \in \big[-3\sqrt{\lambda_k},\; +3\sqrt{\lambda_k}\big] \quad (\text{Gaussian prior } \mathbf{b} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Lambda}_K)).$$

#### Intraoperative Partial-Observation TRUS Fusion (OLS & Bayesian MAP)
During biopsy, only a subset $\Omega \subset \{1, \dots, P\}$ of surface nodes (and their $3|\Omega|$ coordinate rows) are observed with additive isotropic noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I})$:
$$\mathbf{y}_\Omega = \bar{\mathbf{x}}_\Omega + \mathbf{U}_{\Omega, K}\,\mathbf{b} + \boldsymbol{\epsilon}.$$
Letting $\tilde{\mathbf{y}}_\Omega = \mathbf{y}_\Omega - \bar{\mathbf{x}}_\Omega$ (mean subtraction on the **sub-indexed** rows is mandatory!):
- **Unregularized OLS fit:** $\hat{\mathbf{b}}_{\mathrm{OLS}} = (\mathbf{U}_{\Omega, K}^\top \mathbf{U}_{\Omega, K})^{-1} \mathbf{U}_{\Omega, K}^\top \tilde{\mathbf{y}}_\Omega$ (via `np.linalg.lstsq`).
- **Bayesian MAP fit** (with Gaussian shape prior $\mathbf{b} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Lambda}_K)$, preventing noisy overfitting when $|\Omega|$ is small):
  $$\hat{\mathbf{b}}_{\mathrm{MAP}} = \big(\mathbf{U}_{\Omega, K}^\top \mathbf{U}_{\Omega, K} + \sigma_n^2 \boldsymbol{\Lambda}_K^{-1}\big)^{-1} \mathbf{U}_{\Omega, K}^\top \tilde{\mathbf{y}}_\Omega.$$
The full reconstructed mesh (including occluded regions) is $\hat{\mathbf{x}} = \bar{\mathbf{x}} + \mathbf{U}_K \hat{\mathbf{b}}$.

**Error metric distinction (3D Euclidean vs. per-coordinate RMS):** For $P$ 3D nodes,
$$\mathrm{RMSE}_{\mathrm{3D}} = \sqrt{\frac{1}{P}\sum_{p=1}^P \|\hat{\mathbf{p}}_p - \mathbf{p}_p\|_2^2} = \sqrt{3}\,\sqrt{\frac{1}{3P}\sum_{i=1}^{3P}(\hat{x}_i - x_i)^2} = \sqrt{3}\;\mathrm{RMSE}_{\mathrm{coord}}.$$

> **Errata Resolved (`E-P0-38`, `02-pca.ipynb`, `03-fusion.ipynb`, `.m`):**
> 1. `02-pca.ipynb` C6 uses `np.linalg.eig(G)` instead of **`np.linalg.eigh(G)`** (which guarantees real eigenvalues and orthonormal eigenvectors sorted ascending for symmetric $\mathbf{G}$).
> 2. `02-pca.ipynb` C6 runs `np.clip(lambdas, 1e-6, None)`, clipping the true zero eigenvalue ($\lambda_N = 0$) and dividing roundoff $\|\tilde{\mathbf{X}}\mathbf{v}_N\|_2$ by $\sqrt{199\times 10^{-6}}$, amplifying noise by $1/\sqrt{199\times 10^{-6}} \approx 70.9\times$! **Fix:** drop modes with $\lambda_k \le \tau$ (e.g., $\tau = 10^{-10}\lambda_{\max}$) before dividing.
> 3. `02-pca.ipynb` C13 prints per-coordinate RMSE (`sqrt(mean(diff**2))`), which is $\sqrt{3}\approx 1.732\times$ smaller than the true 3D Euclidean point error in mm.
> 4. `03-fusion.ipynb` C14 generates noisy sub-indexed test data **without subtracting `mX[idx_valid]`**!
> 5. `%matplotlib notebook` in `01-data` C7 / `03-fusion` C11 breaks in JupyterLab/Notebook 7+ (use `%matplotlib inline` or `ipympl` `%matplotlib widget`).
> 6. MATLAB read-only notes: `PCA_eig.m:39` lacks zero-eigenvalue guard; `PCA_reconstruction.m:11` references undefined `y`; `script_smm.m` has wrong relative path and undefined `WriteMovie`.

*(Cross-chapter link: `MPHY0043/tutorials/pointset/download_data.py` in `Ch. 27` pulls these exact `nodes_train.npy`, `nodes_test.npy`, and `tris.npy` arrays to train a Keras 3 PointNet motion classifier.)*

---

### Worked Example 25.4 — 2D Rigid Order, 3D Kabsch SVD & Dual Gram-PCA SMM

1. **2D matrix order ($\alpha = 45^\circ$, $t_x = 40$, $t_y = -60$).**
   $$\mathbf{M}_{\mathrm{trans}}\mathbf{M}_{\mathrm{rot}} = \begin{bmatrix} 0.7071 & -0.7071 & \mathbf{40.0000} \\ 0.7071 & 0.7071 & \mathbf{-60.0000} \\ 0 & 0 & 1 \end{bmatrix}, \qquad \mathbf{M}_{\mathrm{rot}}\mathbf{M}_{\mathrm{trans}} = \begin{bmatrix} 0.7071 & -0.7071 & \mathbf{70.7107} \\ 0.7071 & 0.7071 & \mathbf{-14.1421} \\ 0 & 0 & 1 \end{bmatrix},$$
   where $(50\sqrt{2},\, -10\sqrt{2})^\top = (70.7107, -14.1421)^\top$. For a centered $45^\circ$ rotation about $(91, 91)$ on a $(182, 182)$ MNI152 slice:
   $$\mathbf{M}_{\mathrm{centered}} = \begin{bmatrix} 0.7071 & -0.7071 & 91.0000 \\ 0.7071 & 0.7071 & -37.6934 \\ 0 & 0 & 1 \end{bmatrix}, \qquad \mathbf{M}_{\mathrm{centered}}\begin{bmatrix} 91 \\ 91 \\ 1 \end{bmatrix} = \begin{bmatrix} 91.0 \\ 91.0 \\ 1.0 \end{bmatrix}.$$

2. **3D Kabsch SVD (`E-P0-35`).** Four source points $\mathbf{Y} = \{[0,0,0],[10,0,0],[0,8,0],[2,3,6]\}$ are rotated by $35^\circ$ about axis $[1, 2, -1]^\top$ and translated by $\mathbf{t}_{\mathrm{true}} = [10.4, -5.7, 3.2]^\top$:
   - Centroid shift $\bar{\mathbf{x}} - \bar{\mathbf{y}} = [11.4149, -6.8291, 1.9567]$ (note `int64` truncation corrupts this to `[11, -6, 1]`!).
   - **Fixed** $\mathbf{R}_{\mathrm{row}} = \mathbf{V}\mathbf{D}\mathbf{U}^\top$: $\det(\mathbf{V}\mathbf{U}^\top) = +1.000000$, recovers $\mathbf{t} = [10.4, -5.7, 3.2]$, **RMS $= 2.826\times 10^{-15}$**.
   - **Buggy `icp.py`** (`v @ u.T` $= \mathbf{U}\mathbf{V}$): **RMS $= 8.419382$**!
   - **Mirror reflection test** ($z \to -z$): $\det(\mathbf{V}\mathbf{U}^\top) = -1.000000$. Unguarded $\mathbf{V}\mathbf{U}^\top$ achieves RMS $= 1.957\times 10^{-15}$ with improper $\det(\mathbf{R}) = -1.0$. With reflection guard $\mathbf{D} = \operatorname{diag}(1, 1, -1)$, $\det(\mathbf{R}) = +1.000000$ (physically valid $SO(3)$ rotation, minimum achievable proper RMS $= 4.899$).

3. **Dual Gram-PCA & TRUS fusion (`E-P0-38`).** On $D=6$ ($P=2$ nodes), $N=4$ shapes:
   $$\mathbf{X} = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 0 & 1 & 0 & 1 \\ 2 & 2 & 4 & 4 \\ 5 & 6 & 7 & 8 \\ 1 & 0 & 1 & 0 \\ 0 & 1 & 2 & 3 \end{bmatrix}, \qquad \bar{\mathbf{x}} = \begin{bmatrix} 2.5 \\ 0.5 \\ 3.0 \\ 6.5 \\ 0.5 \\ 1.5 \end{bmatrix}.$$
   - Gram eigenvalues ($4\times 4$): **`[6.213137, 0.786863, 0.0, -0.0]`**; exact match to covariance eigenvalues ($6\times 6$): **`[6.213137, 0.786863, 0, 0, 0, 0]`**; total variance $\sum \lambda_k = \operatorname{tr}(\mathbf{S}) = 7.000000$.
   - Retained unit PCs satisfy $\|\mathbf{u}_k\|_2 = 1.000000$ and $|\mathbf{u}_k^\top \mathbf{s}_k^{\mathrm{cov}}| = 1.000000$ for $k=1,2$.
   - **Zero-mode clipping artifact:** $\|\tilde{\mathbf{X}}\mathbf{v}_4\|_2 = 2.824\times 10^{-16}$; dividing by $\sqrt{3\times 10^{-6}} = 1.732\times 10^{-3}$ amplifies roundoff by **$577.4\times$** (for $N=200$, $1/\sqrt{199\times 10^{-6}} = 70.9\times$).
   - **Partial observation (only node 0 observed, noisy $\mathbf{y}_\Omega = [2.7, 0.4, 3.15]^\top$ vs. true $\mathbf{x}_{\mathrm{test}} = [2.5, 0.5, 3.0, 6.5, 0.5, 1.5]^\top$, $K=2$):**

| Method | Estimated $\hat{\mathbf{b}}$ | $\mathrm{RMSE}_{\mathrm{coord}}$ | $\mathrm{RMSE}_{\mathrm{3D}}$ | Ratio ($\mathrm{3D}/\mathrm{coord}$) |
|---|---|---:|---:|---:|
| **OLS (mean-subtracted)** | `[-0.3083, -0.1322]` | `0.1369` | `0.2372` | `1.732051` ($\sqrt{3}$) |
| **MAP ($\sigma_n = 0.2$)** | `[-0.3066, -0.1227]` | **`0.1348`** | **`0.2335`** | `1.732051` ($\sqrt{3}$) |
| **BUG (no mean subtraction)** | `[-5.8672, -0.7227]` | `2.4134` | `4.1801` | `1.732051` ($\sqrt{3}$) |

---

## `25.Q` Worked Q&A & "Watch Out!" Boxes

### Watch Out! Exam & Implementation Pitfalls
1. **`uint8` wrap-around on derivatives (`E-P0-37`):** Never cast Sobel/Prewitt/LoG outputs directly to `uint8`. Negative gradients wrap modulo 256 (e.g., $-160 \mapsto 96$). Keep signed `float32` for math, and shift/scale only for PNG display.
2. **`GetSpacing()` vs. `GetArrayFromImage()` axis order (`E-P0-36`):** `SimpleITK` metadata uses `(x, y, z)`, while NumPy arrays use `(z, y, x)`. Always pass `spacing=vox_dims[:3][::-1]` to `marching_cubes`. A volume check does **not** detect this swap on a box!
3. **`np.linalg.svd` Kabsch unpacking (`E-P0-35`):** `np.linalg.svd(H)` returns `(U, S, Vt)`, **not** `(V, S, U)`. Writing `v, _, u = svd(H); v @ u.T` computes $\mathbf{U}\mathbf{V}$, not $\mathbf{V}\mathbf{U}^\top$. Always use `u, _, vt = svd(H)` and include the `det(vt.T @ u.T)` reflection guard in `float64`.
4. **Non-square 2D FFT (`E-P0-37`):** Always use `np.meshgrid(u, v, indexing='ij')`, normalize DC gain $H(0,0)=1$, and call **`ifftshift` before `ifft2`** (omitting it applies a $(-1)^{m+n}$ checkerboard flip).
5. **`float16` CT precision cliff (`E-P2-13`):** Above $2048\,\text{HU}$ (bone/metal), `float16` drops every odd integer (`2049 -> 2048`). Use `float32` for CT volumes and DRRs.
6. **SMM Gram-matrix zero mode & mean subtraction (`E-P0-38`):** Use `eigh`, drop zero eigenvalues (never `clip` to `1e-6`), subtract `mX[obs_idx]` during partial-observation fusion, and multiply per-coordinate RMSE by $\sqrt{3}$ for 3D Euclidean point error in mm.
7. **Rigid matrix order (`E-P0-39`):** $\mathbf{M}_{\mathrm{trans}}\mathbf{M}_{\mathrm{rot}} = \begin{bmatrix}\mathbf{R}&\mathbf{t}\\\mathbf{0}^\top&1\end{bmatrix} \ne \mathbf{M}_{\mathrm{rot}}\mathbf{M}_{\mathrm{trans}} = \begin{bmatrix}\mathbf{R}&\mathbf{R}\mathbf{t}\\\mathbf{0}^\top&1\end{bmatrix}$.

---

### End-of-Chapter Worked Q&A

**Q1. Memory footprint of clinical CT:** A chest CT volume has shape `(300, 512, 512)` `(z, y, x)`. How many MiB does it occupy as `int16`, `float32`, and `float64`?
- **Answer:** Total voxels $N_{\mathrm{vox}} = 300 \times 512 \times 512 = 78{,}643{,}200$.
  - `int16` (2 B): $78{,}643{,}200 \times 2 / 1024^2 = \mathbf{150.00\,\text{MiB}}$.
  - `float32` (4 B): $\mathbf{300.00\,\text{MiB}}$.
  - `float64` (8 B): $\mathbf{600.00\,\text{MiB}}$.

**Q2. Windowing a lung nodule & metal implant:** Under the soft-tissue window ($W=400, L=40$), what normalized intensities do lung ($\mathrm{HU}=-733$), soft tissue ($\mathrm{HU}=+38.8$), and bone ($\mathrm{HU}=+1087$) map to?
- **Answer:** Clip bounds are $[L - W/2, L + W/2] = [-160, +240]\,\text{HU}$.
  - Lung ($-733 < -160$) clips to $\mathbf{0.0000}$ (pure black — switch to lung window $W=1500, L=-600$ to see parenchyma!).
  - Soft tissue: $(38.8 - (-160))/400 = \mathbf{0.4970}$.
  - Bone ($1087 > 240$) clips to $\mathbf{1.0000}$ (pure white — switch to bone window $W=2000, L=400$).

**Q3. Why does a 2D separable Gaussian outperform direct convolution?** Compute the MAC speedup for a $K=19$ kernel on a `(256, 256)` prostate MRI slice and compare with 3D ($K=19$).
- **Answer:** In 2D, direct convolution uses $K^2 = 361$ MACs/pixel vs. separable $2K = 38$ MACs/pixel (**$9.50\times$ speedup**). In 3D, $K^3 = 6{,}859$ vs. $3K = 57$ (**$120.33\times$ speedup**).

**Q4. Anisotropic 3D Gaussian sigma:** You need an isotropic physical blur of $\sigma_{\mathrm{mm}} = 3.0\,\text{mm}$ on a volume whose `SimpleITK` `GetSpacing()` is `(0.75, 0.75, 3.0)` mm. What `sigma` tuple do you pass to `scipy.ndimage.gaussian_filter` on the NumPy array?
- **Answer:** `GetArrayFromImage` reverses axes to `(z, y, x)`, so `spacing_zyx = (3.0, 0.75, 0.75)` mm. Dividing gives `sigma_vox_zyx = (3.0/3.0, 3.0/0.75, 3.0/0.75) = (1.00, 4.00, 4.00)` voxels! Passing `(4.0, 4.0, 1.0)` would blur $12\,\text{mm}$ through-plane and only $0.75\,\text{mm}$ in-plane.

**Q5. `uint8` gradient wrap-around:** A pixel's true vertical Sobel derivative is $-160$. What value does `np.array([-160], dtype=np.float32).astype(np.uint8)` produce, and how should it be saved as a PNG?
- **Answer:** $-160 \bmod 256 = \mathbf{96}$. To visualize signed derivatives safely, map linearly around mid-gray (`127.5 + 127.5 * g / max(abs(g).max(), 1e-8)`) before clipping to `[0, 255]` and casting to `uint8`.

**Q6. Cone-beam magnification:** A chest tumor sits at $d_{\mathrm{SO}} = 650\,\text{mm}$ from the X-ray source, with detector at $d_{\mathrm{SD}} = 1000\,\text{mm}$. If its true diameter is $20\,\text{mm}$, how wide is its DRR shadow?
- **Answer:** Perspective magnification $M = d_{\mathrm{SD}}/d_{\mathrm{SO}} = 1000/650 = 1.5385\times$, so shadow width $= 20 \times 1.5385 = \mathbf{30.77\,\text{mm}}$.

**Q7. Why does Kabsch SVD need a determinant check?** Suppose target $\mathbf{X}$ is an exact mirror reflection of $\mathbf{Y}$ ($z \to -z$). Compare `R = V @ U.T` against `R = V @ diag(1,1,det(V@U.T)) @ U.T`.
- **Answer:** Mirroring yields $\det(\mathbf{V}\mathbf{U}^\top) = -1$. Unconstrained `V @ U.T` matches $\mathbf{X}$ exactly ($\mathrm{RMS} \approx 0$) by turning the rigid organ **inside out** (physically impossible reflection). Multiplying the third column of $\mathbf{V}$ by $-1$ flips the sign of the smallest singular value $\sigma_3$, returning the globally optimal **proper rotation** in $SO(3)$ with $\det(\mathbf{R}) = +1$.

**Q8. Dual Gram-matrix PCA speedup & rank:** For $P = 642$ nodes ($D = 1926$) and $N = 200$ meshes, compare the matrix sizes and maximum possible rank of $\mathbf{S}$ vs. $\mathbf{G}$.
- **Answer:** $\mathbf{S} \in \mathbb{R}^{1926 \times 1926}$ ($3{,}709{,}476$ entries) vs. $\mathbf{G} \in \mathbb{R}^{200 \times 200}$ ($40{,}000$ entries, **$92.7\times$ smaller**; $\sim 893\times$ fewer $\mathcal{O}(n^3)$ eigendecomp flops). Because $\tilde{\mathbf{X}}\mathbf{1}_N = \mathbf{0}$, both matrices have **rank $\le N - 1 = 199$**, so $\lambda_{200} = 0$ identically and must be discarded rather than clipped to `1e-6`.

---

## Companion Lab `L31` — Medical Filtering, MIP/DRR & Marching Cubes AR Meshes

> **Source Modules:** `MPHY0030/tutorials/{image_filtering,image_filtering_3d,maximum_intensity_projection,augmented_reality}/`  
> **Stack:** Python 3.12 (`numpy`, `scipy`, `SimpleITK`, `scikit-image`, `numpy-stl`, `matplotlib`, `PIL`).  
> **Errata Resolved:** `E-P0-36`, `E-P0-37`, `E-P2-13` (plus `E-P1-04`, `E-P1-05`).  
> **Runtime Status:** Third-party packages are absent on this offline VM — code below is syntax-verified (`ast.parse` / `py_compile`) and tagged **`[RUNTIME UNVERIFIED — offline VM]`**.

### Guided Milestones

1. **Milestone 1 — Signed 2D Filtering & Non-Square 2D FFT (`script_filtering.py`, `script_fft.py`)**
   - Load `mri_prostate.dat` `(256, 256)` (or a non-square synthetic crop `(192, 256)` to stress-test `indexing='ij'`). Cast immediately to `np.float32`.
   - Compute Sobel, Prewitt, DoG (`order=1`), and **true 2D LoG** (`d2r + d2c`, NOT single-axis!). Save visualizations via zero-centered scaling (`127.5 + 127.5 * x / max_abs`) so negative edges never wrap modulo 256.
   - Build a frequency-domain Gaussian low-pass mask using `np.meshgrid(u, v, indexing='ij')` with $H(0,0)=1$. Apply `fftshift -> multiply -> ifftshift -> ifft2 -> np.real`.
   - *Expected check:* `H.shape == img.shape`, `np.max(np.abs(np.imag(out))) < 1e-6` (or `1e-10` in `float64`), Parseval energy matches to `<1e-10`, and zero modulo-256 wrap artifacts.

2. **Milestone 2 — Separable 3D Gaussian with `SimpleITK` Metadata (`script_if3.py`)**
   - Load `cardiac_t2.nii.gz` via `SimpleITK`; convert to `np.float32` array with shape `(47, 229, 230)` **`(z, y, x)`**.
   - Implement a normalized 1D Gaussian kernel ($\sigma = 3$, `tail = round(3*sigma)` $\implies K=19$) and apply sequentially along axes `2`, `1`, `0` (vectorized via `scipy.ndimage.convolve1d` or pure `np.convolve` loops).
   - Wrap the clipped `uint8` (or `float32`) output with `sitk.GetImageFromArray`, call **`out.CopyInformation(in_img)`**, and verify spacing, origin, and direction round-trip identically.

3. **Milestone 3 — `float32` Cone-Beam MIP DRR (`script_mip.py`)**
   - Load `test_lung_ct.mat` and cast `vol` to **`np.float32`** (NOT `float16`!). Keep all detector units explicitly in **mm** (`d_sd = 1000.0`, `drr_size = (200, 120)`, `drr_voxdims = (0.8, 0.8)`).
   - Compute spherical rays `(az, el, r)` and Cartesian sample points `(sample_y, sample_x, sample_z)` of shape `(200, 120, n_samples)`. Interpolate with `scipy.interpolate.interpn(..., method='linear', bounds_error=False, fill_value=0.0)` and take `np.amax(samples, axis=2)`.
   - *Hint:* Verify ray collinearity `sample_x / d_sd == sample_y / u == sample_z / v` on a sample pixel before interpolating.

4. **Milestone 4 — Anisotropy-Corrected Marching Cubes STL Export (`script_ar.py`)**
   - Load `masks.nii.gz`: `masks` has shape `(13, 256, 160, 192)` **`(t, z, y, x)`**; `mask_id.GetSpacing()` returns `(sx, sy, sz, dt)`.
   - Pass **`spacing=mask_id.GetSpacing()[:3][::-1]`** (or `spacing=(1.0, 1.0, 1.0)` followed by the full $4\times 4$ scanner affine `A_RAS @ [x_vox, y_vox, z_vox, 1].T`) to `skimage.measure.marching_cubes(..., level=0.5, step_size=2)`.
   - Export watertight `roi00.stl` .. `roi12.stl` via `stl.mesh.Mesh`.
   - *Expected check:* Test on a synthetic anisotropic `(10, 20, 20)` box with `GetSpacing() = (0.5, 0.5, 3.0)` mm and assert bounding-box extents equal `(30.0, 10.0, 10.0)` mm in `(z, y, x)` (not `(5.0, 10.0, 60.0)`!).

---

### `L31` Verification & Solutions (`L31_solutions.py`)

*`[RUNTIME UNVERIFIED — offline VM]` — syntax-checked via `ast.parse` and `py_compile`.*

```python
"""Companion Lab L31 reference solution (resolves E-P0-36, E-P0-37, E-P2-13).
[RUNTIME UNVERIFIED — offline VM]
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interpn
from scipy.ndimage import convolve1d, gaussian_filter1d, sobel


def signed_to_uint8_display(arr: np.ndarray) -> np.ndarray:
    """Map signed float derivatives to mid-gray uint8 without modulo-256 wrap (E-P0-37)."""
    arr_f = np.asarray(arr, dtype=np.float32)
    max_abs = float(np.max(np.abs(arr_f)))
    if max_abs < 1e-12:
        return np.full(arr_f.shape, 128, dtype=np.uint8)
    scaled = 127.5 + 127.5 * (arr_f / max_abs)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def compute_log_2d(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """True 2D Laplacian of Gaussian: d^2/dr^2 + d^2/dc^2 (fixes E-P0-37 mislabel)."""
    img_f = np.asarray(img, dtype=np.float32)
    d2r = gaussian_filter1d(
        gaussian_filter1d(img_f, sigma=sigma, order=2, axis=0),
        sigma=sigma,
        order=0,
        axis=1,
    )
    d2c = gaussian_filter1d(
        gaussian_filter1d(img_f, sigma=sigma, order=0, axis=0),
        sigma=sigma,
        order=2,
        axis=1,
    )
    return d2r + d2c


def fft_gaussian_lowpass_2d(img: np.ndarray, scale_s: float = 0.01) -> np.ndarray:
    """Non-square-safe 2D FFT Gaussian low-pass with indexing='ij' & ifftshift (E-P0-37)."""
    img_f = np.asarray(img, dtype=np.float64)
    m, n = img_f.shape  # (H, W)
    u = np.arange(m, dtype=np.float64) - m // 2
    v = np.arange(n, dtype=np.float64) - n // 2
    grid_u, grid_v = np.meshgrid(u, v, indexing="ij")
    h_mask = np.exp(-scale_s * (grid_u**2 + grid_v**2))  # DC weight H[m//2, n//2] == 1.0
    spec_shifted = np.fft.fftshift(np.fft.fft2(img_f))
    filtered_shifted = spec_shifted * h_mask
    out_complex = np.fft.ifft2(np.fft.ifftshift(filtered_shifted))
    assert float(np.max(np.abs(np.imag(out_complex)))) < 1e-10
    return np.real(out_complex)


def separable_gaussian_3d(vol: np.ndarray, sigma_vox: float | tuple[float, float, float]) -> np.ndarray:
    """Separable 3D Gaussian over (z, y, x) array supporting anisotropic sigma_vox (E-P0-37)."""
    out = np.asarray(vol, dtype=np.float32).copy()
    sigmas = (sigma_vox, sigma_vox, sigma_vox) if np.isscalar(sigma_vox) else tuple(sigma_vox)
    for axis, sig in enumerate(sigmas):
        tail = max(1, int(round(3.0 * float(sig))))
        coords = np.arange(-tail, tail + 1, dtype=np.float32)
        kern = np.exp(-0.5 * (coords / float(sig)) ** 2).astype(np.float32)
        kern /= np.sum(kern)
        out = convolve1d(out, kern, axis=axis, mode="nearest")
    return out


def compute_conebeam_mip_drr(
    vol_hu: np.ndarray,
    voxdims_mm: tuple[float, float, float],
    d_sd_mm: float = 1000.0,
    drr_size_px: tuple[int, int] = (200, 120),
    drr_voxdims_mm: tuple[float, float] = (0.8, 0.8),
) -> np.ndarray:
    """float32 cone-beam MIP DRR in mm units (resolves E-P2-13 float16 & cm^2 errors)."""
    vol = np.asarray(vol_hu, dtype=np.float32)
    ni, nj, nk = vol.shape
    vol_i = np.linspace(-ni / 2 + 0.5, ni / 2 - 0.5, ni) * voxdims_mm[0]
    vol_j = d_sd_mm - np.linspace(nj - 0.5, 0.5, nj) * voxdims_mm[1]
    vol_k = np.linspace(-nk / 2 + 0.5, nk / 2 - 0.5, nk) * voxdims_mm[2]

    drr_i, drr_j = np.meshgrid(
        np.linspace(-drr_size_px[0] / 2 + 0.5, drr_size_px[0] / 2 - 0.5, drr_size_px[0]) * drr_voxdims_mm[0],
        np.linspace(-drr_size_px[1] / 2 + 0.5, drr_size_px[1] / 2 - 0.5, drr_size_px[1]) * drr_voxdims_mm[1],
        indexing="ij",
    )
    gi, gj, gk = np.meshgrid(vol_i, vol_j, vol_k, indexing="ij")
    vol_r = np.sqrt(gi**2 + gj**2 + gk**2)
    drr_r = np.sqrt(drr_i**2 + drr_j**2 + d_sd_mm**2)
    r_min, r_max = float(min(vol_r.min(), drr_r.min())), float(max(vol_r.max(), drr_r.max()))
    n_samples = int(np.ceil(1.5 * (r_max - r_min)))

    az = np.arctan2(drr_i, drr_j)[..., np.newaxis]
    el = np.arctan2(d_sd_mm, np.sqrt(drr_i**2 + drr_j**2))[..., np.newaxis]
    r = np.linspace(r_min, r_max, n_samples, dtype=np.float32).reshape(1, 1, n_samples)

    sample_x = r * np.sin(el)
    sample_y = r * np.cos(el) * np.sin(az)
    sample_z = r * np.cos(el) * np.cos(az)
    pts = np.stack([sample_y, sample_x, sample_z], axis=3)
    samples = interpn((vol_i, vol_j, vol_k), vol, pts, method="linear", bounds_error=False, fill_value=0.0)
    return np.amax(samples, axis=2).astype(np.float32)


def extract_surface_ras(
    mask_zyx: np.ndarray,
    affine_ras: np.ndarray,
    level: float = 0.5,
    step_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Marching Cubes on (z, y, x) mask mapped via full 4x4 RAS affine (resolves E-P0-36)."""
    from skimage.measure import marching_cubes

    verts_zyx, faces, _, _ = marching_cubes(mask_zyx, level=level, spacing=(1.0, 1.0, 1.0), step_size=step_size)
    verts_xyz = verts_zyx[:, [2, 1, 0]]
    verts_hom = np.concatenate([verts_xyz, np.ones((verts_xyz.shape[0], 1), dtype=np.float64)], axis=1)
    verts_ras = (affine_ras @ verts_hom.T).T[:, :3]
    return verts_ras, faces


def run_l31_checks() -> None:
    """Self-contained synthetic verification suite for L31."""
    # 1. Signed derivative display & no wrap
    g = np.array([[-160.0, 0.0, 160.0]], dtype=np.float32)
    disp = signed_to_uint8_display(g)
    assert int(disp[0, 0]) == 0 and int(disp[0, 1]) == 128 and int(disp[0, 2]) == 255

    # 2. Non-square FFT Parseval & mean preservation
    rng = np.random.default_rng(0)
    img_ns = rng.normal(100.0, 15.0, size=(32, 48))
    out_ns = fft_gaussian_lowpass_2d(img_ns, scale_s=0.02)
    assert out_ns.shape == img_ns.shape
    assert abs(float(out_ns.mean()) - float(img_ns.mean())) < 1e-10
    _ = sobel(img_ns.astype(np.float32), axis=1)
    _ = compute_log_2d(img_ns, sigma=1.0)

    # 3. 3D separable Gaussian constant preservation
    vol = np.full((12, 16, 20), 42.0, dtype=np.float32)
    vol_s = separable_gaussian_3d(vol, sigma_vox=(1.0, 2.0, 2.0))
    assert np.allclose(vol_s, 42.0, atol=1e-5)

    # 4. Anisotropic spacing (sx, sy, sz) -> (z, y, x) check
    spacing_xyz = (0.5, 0.5, 3.0)
    aff = np.diag([spacing_xyz[0], spacing_xyz[1], spacing_xyz[2], 1.0])
    mask = np.zeros((20, 30, 30), dtype=np.uint8)
    mask[5:15, 5:25, 5:25] = 1
    verts_ras, _ = extract_surface_ras(mask, aff, level=0.5, step_size=1)
    extents_xyz = verts_ras.max(axis=0) - verts_ras.min(axis=0)
    assert np.allclose(extents_xyz, [10.0, 10.0, 30.0], atol=1.5), f"Got {extents_xyz}"
    print("L31 verification checks passed.")
```

---

## Companion Lab `L32` — 2D Spatial Transforms, Rigid 3D ICP & Prostate SMM Fusion

> **Source Modules:** `MPHY0030/tutorials/{legacy/spatial_transformations,iterative_closest_point,statistical_motion_model}/`  
> **Stack:** Python 3.12 (`numpy`, `scipy`, `nibabel`, `matplotlib`).  
> **Errata Resolved:** `E-P0-35`, `E-P0-38`, `E-P0-39`, `E-P1-04`, `E-P2-07`, `E-P2-13`.  
> **Runtime Status:** Third-party packages are absent on this offline VM — code below is syntax-verified (`ast.parse` / `py_compile`) and tagged **`[RUNTIME UNVERIFIED — offline VM]`**.

### Guided Milestones

1. **Milestone 1 — 2D Homogeneous Transforms & Pull-Back Resampling on MNI152 (`transformations.ipynb`)**
   - Load `MNI152_T1_1mm.nii.gz` via `nibabel`, extract coronal slice `[:, 109, :]`, transpose `(1, 0)`, normalize to `[0, 1]`.
   - Implement rigid (`M_trans @ M_rot` — NOT `M_rot @ M_trans`!), similarity, affine (using scalar floats, NumPy 2.x safe), centered rotation (`M_c_inv @ M_rot @ M_c`), zero-padded inverse check, and $5\times 5$ dense control-point warp using `interpn(..., method='splinef2d', bounds_error=False, fill_value=0.0)`.
   - *Expected check:* Identity resample MSE `<1e-12`; `M_centered @ [c_x, c_y, 1] == [c_x, c_y, 1]`.

2. **Milestone 2 — Fixed `float64` Rigid 3D SVD ICP (`icp.py`, `script_icp.py`)**
   - Load prostate clouds `points_x.csv`, `points_y.csv` `(642, 3)` and `tris_{x,y}.csv - 1` `(1280, 3)` (0-indexed for Matplotlib).
   - Rewrite `IterativeClosestPoint` with `dtype=np.float64` transform matrix, `u, _, vt = np.linalg.svd(nx.T @ ny)`, **`R_row = vt.T @ D @ u.T`** with reflection guard `D = diag(1, 1, +1/-1)`, and monotonic tolerance stop `|d_curr - d_prev| < 1e-5`.
   - *Expected check:* `np.allclose(R.T @ R, np.eye(3), atol=1e-12)`, `np.isclose(np.linalg.det(R), 1.0)`, synthetic rigid recovery RMS `<1e-12` (and `<1e-4` with nearest-neighbor correspondence on identical clouds).

3. **Milestone 3 — Dual Gram-Matrix PCA SMM & Noisy Partial TRUS Fusion (`02-pca.ipynb`, `03-fusion.ipynb`)**
   - Load `nodes_train.npy` `(642, 3, 200)` and reshape in Fortran order to `(1926, 200)`. Subtract `mX = X.mean(axis=1, keepdims=True)`.
   - Eigendecompose `G = (X_c.T @ X_c) / (N - 1)` using **`np.linalg.eigh(G)`**, reverse to descending order, **drop modes with `lam <= 1e-10 * lam_max`** (never clip zero modes to `1e-6`!), recover unit PCs `U = X_c @ V / sqrt((N - 1) * lam)`, and save `my_smm.npz` with named keys (`mX`, `PCs`, `lambdas`).
   - Simulate sparse/noisy intraoperative TRUS points (`purge_rate=0.5`, `noise_level=0.1` mm). **Subtract `mX[obs_rows]`** before solving both OLS (`np.linalg.lstsq`) and MAP (`+ sigma_n^2 * diag(1/lambdas_K)`) for $\hat{\mathbf{b}}$. Report **3D Euclidean point RMSE** ($\sqrt{3}\times \mathrm{RMSE}_{\mathrm{coord}}$) in mm.

---

### `L32` Verification & Solutions (`L32_solutions.py`)

*`[RUNTIME UNVERIFIED — offline VM]` — syntax-checked via `ast.parse` and `py_compile`.*

```python
"""Companion Lab L32 reference solution (resolves E-P0-35, E-P0-38, E-P0-39).
[RUNTIME UNVERIFIED — offline VM]
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interpn
from scipy.spatial import cKDTree


def build_rigid_2d(alpha_rad: float, tx: float, ty: float) -> np.ndarray:
    """Correct M_trans @ M_rot 3x3 rigid matrix (resolves E-P0-39)."""
    c, s = float(np.cos(alpha_rad)), float(np.sin(alpha_rad))
    m_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    m_trans = np.array([[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]], dtype=np.float64)
    return m_trans @ m_rot


def resample_2d_pullback(image: np.ndarray, mat_3x3: np.ndarray, method: str = "splinef2d") -> np.ndarray:
    """Pull-back 2D resampling with indexing='ij' and splinef2d (resolves E-P0-39)."""
    h, w = image.shape
    pi = np.arange(h, dtype=np.float64)
    pj = np.arange(w, dtype=np.float64)
    ii, jj = np.meshgrid(pi, pj, indexing="ij")
    coords = np.stack([ii.ravel(), jj.ravel(), np.ones(h * w, dtype=np.float64)], axis=0)
    xi = (mat_3x3 @ coords)[:2].T
    warped = interpn((pi, pj), image.astype(np.float64), xi, method=method, bounds_error=False, fill_value=0.0)
    return warped.reshape(h, w)


class FixedICP:
    """Rigid 3D ICP with float64 transform & corrected Kabsch SVD V @ D @ U^T (E-P0-35)."""

    def __init__(self, px: np.ndarray, py: np.ndarray, max_iter: int = 1000, tol_d: float = 1e-5) -> None:
        self.px = np.asarray(px, dtype=np.float64)
        self.py = np.asarray(py, dtype=np.float64)
        self.max_iter = int(max_iter)
        self.tol_d = float(tol_d)
        self.transform = np.vstack([np.eye(3, dtype=np.float64), np.zeros((1, 3), dtype=np.float64)])
        self.tree = cKDTree(self.px)

    @staticmethod
    def apply_transform(y: np.ndarray, tform: np.ndarray) -> np.ndarray:
        return y @ tform[:3, :] + tform[3:4, :]

    @staticmethod
    def compute_transform(x: np.ndarray, y: np.ndarray, correct_reflect: bool = True) -> tuple[np.ndarray, float]:
        x_mean = np.mean(x, axis=0, keepdims=True)
        y_mean = np.mean(y, axis=0, keepdims=True)
        nx = x - x_mean
        ny = y - y_mean
        # SVD of H = nx^T ny = U @ diag(S) @ Vt  (row-vector layout Y @ R_row + t_row ≈ X)
        u, _, vt = np.linalg.svd(nx.T @ ny)
        v = vt.T
        if correct_reflect:
            d_sign = 1.0 if float(np.linalg.det(v @ u.T)) >= 0.0 else -1.0
            rot = v @ np.diag([1.0, 1.0, d_sign]) @ u.T
        else:
            rot = v @ u.T
        t_row = x_mean - y_mean @ rot
        tform = np.vstack([rot, t_row])
        rms = float(np.sqrt(np.mean(np.sum((y @ rot + t_row - x) ** 2, axis=1))))
        return tform, rms

    def register(self) -> float:
        self.transform[3, :] = np.mean(self.px, axis=0) - np.mean(self.py, axis=0)
        prev_d = np.inf
        dist = np.inf
        for _ in range(self.max_iter):
            y_curr = self.apply_transform(self.py, self.transform)
            _, idx = self.tree.query(y_curr, k=1)
            self.transform, dist = self.compute_transform(self.px[idx, :], self.py, correct_reflect=True)
            if abs(dist - prev_d) < self.tol_d:
                break
            prev_d = dist
        return dist


def fit_dual_gram_pca(nodes_train: np.ndarray, rel_tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dual Gram-matrix eigh PCA dropping zero/rank-deficient modes (resolves E-P0-38)."""
    num_nodes, dims, n_shapes = nodes_train.shape
    x = np.reshape(nodes_train, (num_nodes * dims, n_shapes), order="F").astype(np.float64)
    m_x = np.mean(x, axis=1, keepdims=True)
    x_c = x - m_x
    gram = (x_c.T @ x_c) / float(n_shapes - 1)
    lambdas_asc, vecs_asc = np.linalg.eigh(gram)
    lambdas = lambdas_asc[::-1]
    vecs = vecs_asc[:, ::-1]
    keep = lambdas > rel_tol * float(lambdas[0])
    lambdas = lambdas[keep]
    vecs = vecs[:, keep]
    pcs = (x_c @ vecs) / np.sqrt((n_shapes - 1.0) * lambdas)[np.newaxis, :]
    return m_x, pcs, lambdas


def fuse_partial_smm(
    m_x: np.ndarray,
    pcs: np.ndarray,
    lambdas: np.ndarray,
    obs_nodes_xyz: np.ndarray,
    valid_node_idx: np.ndarray,
    n_pcs: int,
    sigma_n: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit partial/noisy TRUS observations with proper mean subtraction (E-P0-38)."""
    num_nodes = m_x.shape[0] // 3
    # Fortran-order row indices for (x, y, z) of each observed node
    obs_rows = np.concatenate([valid_node_idx, valid_node_idx + num_nodes, valid_node_idx + 2 * num_nodes])
    y_obs = np.reshape(obs_nodes_xyz, (-1, 1), order="F").astype(np.float64)
    dy_obs = y_obs - m_x[obs_rows]  # mandatory sub-indexed mean subtraction
    u_obs = pcs[obs_rows, :n_pcs]
    if sigma_n > 0.0:
        lhs = u_obs.T @ u_obs + np.diag((sigma_n**2) / lambdas[:n_pcs])
        rhs = u_obs.T @ dy_obs
        b_hat = np.linalg.solve(lhs, rhs)
    else:
        b_hat, *_ = np.linalg.lstsq(u_obs, dy_obs, rcond=None)
    x_recon = m_x + pcs[:, :n_pcs] @ b_hat
    return np.reshape(x_recon, (num_nodes, 3), order="F"), b_hat


def rmse_3d_points(pred_xyz: np.ndarray, true_xyz: np.ndarray) -> float:
    """True 3D Euclidean point-wise RMSE in mm (= sqrt(3) * coord RMSE, E-P0-38)."""
    return float(np.sqrt(np.mean(np.sum((pred_xyz - true_xyz) ** 2, axis=1))))


def run_l32_checks() -> None:
    """Self-contained synthetic verification suite for L32."""
    # 1. Rigid 2D non-commutativity check
    m_tr = build_rigid_2d(np.pi / 4.0, 40.0, -60.0)
    assert np.allclose(m_tr[:2, 2], [40.0, -60.0])

    # 2. ICP Kabsch exact recovery + reflection guard
    rng = np.random.default_rng(7)
    y_pts = rng.normal(0.0, 10.0, size=(120, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, -1] *= -1.0
    t_true = np.array([10.4, -5.7, 3.2], dtype=np.float64)
    x_pts = y_pts @ q + t_true
    tform, rms = FixedICP.compute_transform(x_pts, y_pts, correct_reflect=True)
    assert rms < 1e-12
    assert np.allclose(tform[:3, :].T @ tform[:3, :], np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(tform[:3, :]), 1.0)
    # Reflection case
    x_refl = y_pts.copy()
    x_refl[:, 2] *= -1.0
    tform_r, _ = FixedICP.compute_transform(x_refl, y_pts, correct_reflect=True)
    assert np.isclose(np.linalg.det(tform_r[:3, :]), 1.0)

    # 3. Dual Gram PCA rank & 3D RMSE = sqrt(3) * coord RMSE
    nodes_train = rng.normal(0.0, 5.0, size=(20, 3, 8))
    m_x, pcs, lambdas = fit_dual_gram_pca(nodes_train)
    assert pcs.shape == (60, 7)  # exact rank N - 1 = 7
    assert np.allclose(pcs.T @ pcs, np.eye(7), atol=1e-12)
    test_shape = nodes_train[:, :, 0]
    valid = np.arange(0, 20, 2)
    pred_shape, _ = fuse_partial_smm(m_x, pcs, lambdas, test_shape[valid], valid, n_pcs=7, sigma_n=0.0)
    assert rmse_3d_points(pred_shape, test_shape) < 1e-10
    print("L32 verification checks passed.")
```

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

Exact file accounting across `YipengHu/MPHY0030` (**117 total files** excluding `.git/`):

| Category | Exact Count | Breakdown / Notes |
|---|---:|---|
| **M25 readable primary sources** | **54** | `18` `.md`, `16` `.py`, `14` `.ipynb`, `3` `.txt` (`requirements.txt`, `clinician_1.txt`, `clinician_2.txt`), `1` `.sh`, `1` `.c` (`bad_sum.c`), `1` `.gitignore` |
| **M25 MATLAB read-only cross-references** | **11** | `.m` scripts across `augmented_reality`, `image_filtering_3d`, `maximum_intensity_projection`, `iterative_closest_point`, `statistical_motion_model` (kept read-only; Python standardized as primary) |
| **M25 medical/binary skipped (`[UNVERIFIED / SKIPPED]`)** | **12** | `5` `.nii.gz` (NIfTI-1 headers inspected read-only), `1` `.nrrd`, `2` `.mat`, `3` `.npy` (headers inspected read-only), `1` `.dat` (dimensions/range inspected read-only) |
| **M25 tabular skipped (`[UNVERIFIED / SKIPPED]`)** | **5** | `4` `.csv` (`points_{x,y}.csv`, `tris_{x,y}.csv` dimensions/row0 checked read-only), `1` `.tsv` (`dozen_datasets.tsv`) |
| **M25 media skipped (`[UNVERIFIED / SKIPPED]`)** | **19** | `.gif`, `.jpg`, `.png` (zero equations trapped in PNGs per `inventories/cluster3_medical.md`) |
| **M25 checkpoint skipped** | **1** | `legacy/spatial_transformations/python/.ipynb_checkpoints/transformations-checkpoint.ipynb` (older 31-cell draft) |
| **Other skipped** | **1** | `legacy/scientific_computing_2022/.gitkeep` |
| **Out-of-scope for M25 (deferred to `Ch. 27` / `M27`)** | **14** | `cw/data/` (`3` binaries: `case001_trus.zip`, `image_train00.npy`, `label_train00.npy`) + `legacy/pytorch_parallel_computing/` (`11` readable: `7` `.py`, `3` `.sh`, `1` `.md`) |
| **TOTAL** | **117** | `54 + 11 + 12 + 5 + 19 + 1 + 1 + 14 = 117` (100% reconciled) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 25 |
|---|---|---|
| `E-P0-35` | `tutorials/iterative_closest_point/icp.py:12,19,48-57` | Cast `self.transform` to `np.float64`; fixed SVD rotation `v @ u.T` ($\mathbf{U}\mathbf{V}$) $\to$ `vt.T @ diag(1,1,sign) @ u.T` ($\mathbf{V}\mathbf{D}\mathbf{U}^\top$) with reflection guard (**§25.4.2**, **Lab `L32`**). |
| `E-P0-36` | `tutorials/augmented_reality/script_ar.py:23-24` | Fixed anisotropic axis-order swap by reversing `GetSpacing()[:3][::-1]` to `(sz, sy, sx)` and applying full $4\times 4$ `affine_ras` (**§25.3.2**, **Lab `L31`**). |
| `E-P0-37` | `tutorials/{image_filtering,image_filtering_3d}/` (`script_filtering.py:51-79`, `script_fft.py:13,21-22`, `script_if3.py:29-30`) | Zero-centered display scaling preventing `uint8` wrap-around; summed `d2r + d2c` for true LoG; non-square `meshgrid(..., indexing='ij')`, `ifftshift`, `np.real`, DC gain `1.0`; clipped 3D save (**§25.2**, **Lab `L31`**). |
| `E-P0-38` | `tutorials/statistical_motion_model/` (`02-pca.ipynb` C6/C13, `03-fusion.ipynb` C14, `.m`) | Switched `eig` $\to$ `eigh`; dropped zero rank-deficient mode instead of `1e-6` clipping; added mandatory `mX[obs_rows]` mean subtraction; reported 3D Euclidean RMSE ($\sqrt{3}\times$ coord RMSE) (**§25.4.3**, **Lab `L32`**). |
| `E-P0-39` | `transformations.ipynb` C22 (+ `scientific_computing_exercises.py:166-173,308-309,334,348,362,377,385-386`) | Fixed rigid order `M_trans @ M_rot` vs. `M_rot @ M_trans`; flagged `mean(a/b)` on `np.eye(4)`, swapped `curve_fit` args, wrong title, ignored `popt`, `argmin` edge risk, `randint(0,9)`, train-MSE degree selection (**§25.1.3**, **§25.4.1**, **Lab `L32`**). |
| `E-P1-04` | `legacy/scientific_computing/3-Numerical-Python.ipynb` C8, C23–24 | Replaced deprecated `np.bool` $\to$ `bool` and noted NumPy 2.0+ `OverflowError` on out-of-range `uint16` casts (**§25.1.2**). |
| `E-P1-05` | `legacy/scientific_computing/6-Images.ipynb` C41–44 | Replaced removed Pillow 10+ `Image.NEAREST`/`Image.LANCZOS` with `Image.Resampling.*` (**§25.1.2**). |
| `E-P1-18` | External retina JPEGs / `IXI.xls` | Logged `[UNVERIFIED / SKIPPED]` with offline synthetic fallback recommendations (**§25.1.3**). |
| `E-P2-06` | `MPHY0030/README.md:59` | Noted missing Python dependency names (`SimpleITK`, `nibabel`, `scikit-image`, `numpy-stl`, etc.) in Lab `L31`/`L32` stack headers. |
| `E-P2-07` | `scientific_computing_exercises.py:166-167,308-309,362` | Replaced hardcoded `/home/s-sd/Desktop/...` paths with relative repo paths (**§25.1.3**). |
| `E-P2-08` | `5-Tables.ipynb` C4 (`IXI.xls`), `6-Images.ipynb` C14 (`thispersondoesnotexist.com`), `docs/dev_env_git.md:18` | Flagged live HTTP/external URLs as offline `[UNVERIFIED / SKIPPED]`; noted case-sensitive `cd mphy0030` vs. `MPHY0030`. |
| `E-P2-13` | `script_mip.py:14,19,22`, `IterativeClosestPoint.m:54,89`, `calorie_tracker.py:6`, `folder_declutter.py:17`, `intro_to_python_lecture_exercises.py:27` | Upgraded CT DRR `float16` $\to$ `float32` and fixed `cm^2` comment; logged MATLAB `DTriX`/`nargin<4` read-only notes; corrected Mifflin–St Jeor label, `'gifico'` missing comma, and `(4 % 0)` typo (**§25.1.3**, **§25.3.1**, **§25.4.2**). |

### C. Additional Inline Source Typos Verified Directly
- `tutorials/legacy/spatial_transformations/python/transformations.ipynb`: C1 wrong `header` class; C5 `(0,2)` matrix typo; C7 `'spline2d'` (SciPy uses `'splinef2d'`); C11 labels translation $M_{\mathrm{rot}}$; C21 duplicate heading `2.2`; C24 `st_y` instead of `t_y`; C27 length-1 arrays assigned to matrix elements.
- `tutorials/image_filtering/script_filtering.py`: L33–35 duplicates L21–23 (`ones_3by3.png`).
- `tutorials/image_filtering_3d/script_if3.py`: L29 typo `"filtred"`.
- `tutorials/maximum_intensity_projection/`: `script_mip.py` typos `"spehrical"`, `"DDR"`; `readme.md:11` requests completing an already-complete script.
- `tutorials/legacy/3d_slicer_jupyter/MPHY0030-SlicerNotebookTutorial.ipynb`: C18 says `"abdominal CT"` while C20 downloads `downloadCTChest()`; duplicate `"Filtered"` MRML node (C20/C23); mismatched slider defaults.
- `README.md:59`: typo `"3d medical imges"`; `docs/dev_env_git.md:18`: lowercase `cd mphy0030`.
- `tutorials/statistical_motion_model/`: `01-data.ipynb` C7 & `03-fusion.ipynb` C11 use `%matplotlib notebook`; `matlab/PCA_reconstruction.m:11` undefined `y`.

### D. Verification Environment Note
- **Offline VM constraint:** Third-party packages (`numpy`, `scipy`, `SimpleITK`, `nibabel`, `skimage`, `numpy-stl`, `matplotlib`, `PIL`) are not installed on this VM (no `pip`/`apt`). All numerical results in Worked Examples `25.0`–`25.4` and `Q1`–`Q8` (CT HU, windowing, MNI152 `RAS` mapping, IEEE 754 `float16` ULP cliff via `struct`, `clinician_{1,2}.txt` stats & 8-bin histogram, 2D Sobel/Laplacian/`uint8` wrap, non-square `(4, 6)` 2D DFT/Parseval/`ifftshift`, 3D Gaussian separability, cone-beam spherical rays, Marching Cubes edge interpolation & anisotropy distortion, 2D rigid non-commutativity, pure-Python Jacobi SVD 3D Kabsch ICP + reflection test, dual Gram-PCA + zero-mode clipping + partial OLS/MAP fusion, memory footprints) were independently verified in pure Python 3.12 stdlib (`/tmp/m25_verify/verify_m25.py`). All Python code blocks in `L31_solutions.py` and `L32_solutions.py` were syntax-verified via `ast.parse` and `py_compile`; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
