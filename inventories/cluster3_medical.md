# Cluster 3 Deep Content Inventory: Medical Image Analysis & Healthcare Data Science Repositories

> **Scope:** Read-only deep content audit of 6 Cluster 3 repositories (`MPHY0030`, `MPHY0041`, `MPHY0043`, `ipmi-registration`, `MSt-Healthcare-Data-Science`, `rap_wearables`).  
> **Policy Compliance (`AGENTS.md`):** No textbook chapters drafted here. Zero fabricated coverage of skipped binaries/media/datasets. PDF text extraction performed via `pypdf 7.4.2` (1 PDF total, 0 scanned/image-only pages); `python-pptx 1.0.2` installed (0 `.pptx` files exist). Every live code bug, mathematical typo, corrupted file, license contradiction, and deprecation is explicitly flagged with exact file paths and line/cell numbers for remediation before chapter/lab drafting.

---

## 1. Master File-Count Audit (Read vs. Skipped)

Across all 6 repositories (excluding `.git/`), there are **287 files**. Every file is accounted for below in mutually exclusive categories:

| Repository | Total Files | Readable Read\* | HTML Audited | PDFs Extracted (`pypdf`) | PPTXs | Medical / Binary Skipped | Tabular Skipped | Media / Images Skipped | `.ipynb_checkpoints` Diffed | Other Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MPHY0030` | 117 | 76 | 0 | 0 | 0 | 15† | 5‡ | 19§ | 1 | 1 (`.gitkeep`) |
| `MPHY0041` | 40 | 35 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| `MPHY0043` | 30 | 25 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| `ipmi-registration` | 25 | 10 | 0 | 0 | 0 | 0 | 0 | 14§ | 1 | 0 |
| `MSt-Healthcare-Data-Science` | 64 | 28‖ | 2 | 1¶ | 0 | 0 | 33‡ | 0 | 0 | 0 |
| `rap_wearables` | 11 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **TOTAL** | **287** | **185** | **2** | **1** | **0** | **15** | **38** | **43** | **2** | **1** |

\* **100% of readable source/doc files (185/185)** were read completely, plus both knitted `.html` files were verified against their `.Rmd` sources, both `.ipynb_checkpoints` notebooks were diffed against their main counterparts, and the sole `.pdf` was extracted and read in full.  
† `MPHY0030/cw/data/case001_trus.zip` was inspected read-only via `ZipFile.namelist()` without extracting: contains **1 file** (`case001_trus.gipl`, `.gipl` ultrasound volume). `.npy` array headers (shapes/dtypes) were also checked read-only.  
‡ 5 tabular schemas in `MSt-Healthcare-Data-Science` (`GDSI_OpenDataset_Final.csv`, `artificial_hes_ae_1516.csv`, `artificial_hes_apc_0102.csv`, `CVD dataset.xlsx`, `heart attack.xlsx`) and row/col counts in `MPHY0030` CSVs were inspected read-only; the remaining 28 HES artificial CSVs were skipped for content.  
§ **Visual PNG inspection for trapped equations:** 8 PNGs/attachments were visually inspected (`ipmi-registration/workshop_3/figure1.PNG`, `figure2.PNG`, `workshop_2/msd_results.png`, `ssd_results.png`; `MPHY0030/tutorials/legacy/spatial_transformations/data/MPHYS0020.png` [byte-identical to `transformations.ipynb` Cell 5 attachment]; `MPHY0030/tutorials/legacy/3d_slicer_jupyter/MPHY0030-SlicerNotebookTutorial.ipynb` Cell 0 attachments `image-2.png`, `image-3.png`; `MPHY0043/docs/media/linear.png`). **Zero equations trapped in PNGs** were found across all 6 repositories.  
‖ In `MSt-Healthcare-Data-Science`, all 8 `C4M3 syntax/*.Rmd` files have **trailing binary ZIP archive bytes** appended after the UTF-8 RMarkdown source (see Section 7 & Section 9 Priority 0); the complete text portions were read and exact byte split offsets logged.  
¶ `MSt-Healthcare-Data-Science/RMarkdown cheat sheets/rmarkdown-cheatsheet.pdf`: **2 pages, 6,340 extracted characters** (Page 1: 2,973 chars; Page 2: 3,367 chars). **0 scanned/image-only pages.**

### Exact Extension Breakdown (All 287 Files)
`.py` (57), `.md` (54), `.csv` (35), `.ipynb` (27 = 25 main + 2 checkpoints), `.png`/`.PNG` (22), `.Rmd` (15), `.txt` (14), `.gif` (12), `.m` (11), `.jpg` (9), `.npy` (5), `.nii.gz` (5), `.sh` (4), `.gitignore` (2), `.mat` (2), `(no_ext)` `LICENSE` (2), `.xlsx` (2), `.html` (2), `.zip` (1), `.dat` (1), `.nrrd` (1), `.c` (1), `.tsv` (1), `.gitkeep` (1), `.pdf` (1).

### Ground-Truth Technology & Format Inventory (Zero Fabrication Check)
- **`.tex` files:** **0** across all 6 repositories.
- **`.pptx` files:** **0** across all 6 repositories.
- **Plain `.R` files:** **0** across all 6 repositories — all R code lives in **15 `.Rmd` files** (`12` in `MSt-Healthcare-Data-Science`, `3` in `rap_wearables`).
- **DICOM (`.dcm`) files:** **0** on disk (medical volumes are `.nii.gz`, `.nrrd`, `.mat`, `.npy`, `.dat`, and 1 `.gipl` inside `.zip`).
- **TensorFlow version check:** **100% TensorFlow 2.x** (`tf.keras`, `tf.GradientTape`, `@tf.function`, Keras 3 `from keras import ops`). **Zero TensorFlow 1.x** (`tf.Session`, `tf.placeholder`, `tf.contrib`, `tf.compat.v1`) anywhere in Cluster 3.
- **Actual languages & libraries present:**
  - **Python 3** (plus **Python 2 kernelspec / `xrange`** in `ipmi-registration`): `numpy`, `scipy`, `matplotlib`, `seaborn`, `pandas`, `scikit-image` (`skimage`), `PIL` (`pillow`), `SimpleITK`, `nibabel`, `numpy-stl` (`stl.mesh`), `h5py`, `requests`, `torch` (PyTorch 2.7.1 in `MPHY0041` env), `torchvision`, `monai`, `av` (PyAV), `tensorflow` (2.16.1 in `MPHY0041` / 2.17.0 in `MPHY0043`), `keras` (Keras 3), `tensorflow_examples` (`pix2pix`), `ipywidgets`, `tqdm`, `pyautogui`, `slicer`/`slicernb`/`sitkUtils` (3D Slicer kernel), `dxpy`, `dxdata`, `pyspark`.
  - **R (via `.Rmd` only):** `tidyverse`, `dplyr`, `ggplot2`, `tidyr`, `readr`, `readxl`, `knitr`, `kableExtra`, `DT`, `plotly`, `crosstalk`, `gapminder`, `ggalluvial`, `viridis`, `gganimate` (unused), `pracma` (unused), `rmdformats`, `data.table`, `plyr`, `reshape2`, `survival`, `table1`, `IRdisplay` (unused).
  - **MATLAB (`.m`):** **11** files (all in `MPHY0030`).
  - **C (`.c`):** **1** file (`MPHY0030/tutorials/legacy/scientific_computing/bad_sum.c`, intentional syntax-error teaching demo).
  - **Shell (`.sh`):** **4** files (all in `MPHY0030/tutorials/legacy/`).
  - **Python syntax check:** **0 genuine Python `SyntaxError`s** across all 57 `.py` files and 25 main `.ipynb` notebooks (initial AST hits in `MPHY0030` and `rap_wearables` were verified as valid `%%bash` cell magics and a trailing `?` comment). `ipmi-registration` contains Python 2 `xrange` calls (runtime `NameError` in Python 3) and `workshop_3/utils.py:62` has a live `NameError` (`muA`).

---

## 2. Cross-Repository Overlap, Unique Material & Prerequisite Bridges

Per `AGENTS.md`, Cambridge MLMI remains the textbook spine. Cluster 3 adds clinical/medical imaging, classical & deep registration, surgical AI, and healthcare epidemiology/biostatistics — domains largely absent from MLMI and Cluster 2:

| Overlap / Unique Axis | Details |
|---|---|
| **Classical vs. Deep Registration (`MPHY0030` vs. `ipmi-registration` vs. `MPHY0041` vs. `MPHY0043`)** | `MPHY0030/legacy/spatial_transformations` introduces 2D homogeneous affine transforms & pull-back `interpn` resampling on MNI152 MRI; `ipmi-registration` deepens this into Workshops 1–3 (push vs. pull, SSD/MSD/NCC/MI/NMI, additive & **Diffeomorphic Demons**, Jacobian determinant folding diagnostics); `MPHY0041/tutorials/registration` adds unsupervised 2D deformable **U-Net DDF** registration (PyTorch `grid_sample` + TF `gather_nd`, bending energy/NCC commented out); `MPHY0043/tutorials/registration` adds MONAI `GlobalNet` + `Warp` affine registration on MedNIST X-ray hands. |
| **3D Medical Segmentation (`MPHY0030` vs. `MPHY0041` vs. `MPHY0043`)** | `MPHY0030/legacy/pytorch_parallel_computing` has a 2D brain-tumor MRI U-Net/DeepLabv3/FCN baseline (soft Dice). `MPHY0041/tutorials/segmentation` upgrades to 3D prostate MR (PROMISE12) with PyTorch 3D U-Net and low-level TF 2.x 3D Residual U-Net. `MPHY0043/tutorials/segmentation` adds an end-to-end **MONAI** 3D spleen CT pipeline (HU windowing, `RAS` orientation, anisotropic resampling, pos/neg patch cropping, sliding-window inference). |
| **Prostate SSM → PointNet (`MPHY0030` → `MPHY0043`)** | `MPHY0043/tutorials/pointset/download_data.py` directly pulls the finite-element prostate mesh arrays (`nodes_train.npy`, `nodes_test.npy`, `tris.npy`) hosted in `MPHY0030/tutorials/statistical_motion_model/data/`. |
| **Healthcare Data Standards & CVD (`MSt-Healthcare-Data-Science` vs. `rap_wearables`)** | Both work with **ICD-10 ischaemic heart disease codes `I20`–`I25`** and **NHS HES** structures (`MSt` uses synthetic `artificial_hes_apc`/`artificial_hes_ae` CSVs + Kaggle CVD/Heart Attack spreadsheets + COVID-MS; `rap_wearables` uses real UK Biobank RAP `hesin`/`hesin_diag`/`death`/`death_cause` schemas + Axivity AX3 accelerometry). Both are **100% `.Rmd`** on the R side (plus PySpark in `rap_wearables`). |
| **Unique Non-Spine Contributions in Cluster 3** | (1) **Classical medical image computing** (`MPHY0030`: Marching Cubes STL/AR overlay, separable 3D Gaussian filtering, 2D FFT filtering, cone-beam MIP/DRR, SVD ICP rigid alignment, Gram-matrix PCA Statistical Motion Models, 3D Slicer); (2) **Non-parametric Demons & Diffeomorphic Registration + Jacobian folding** (`ipmi-registration`); (3) **Ultrasound synthesis DCGAN & multi-framework PT/TF 2.x pairs** (`MPHY0041`); (4) **Surgical AI: 3D video skill classification (JIGSAWS) & 3D PointNet motion classification** (`MPHY0043`); (5) **Biostatistics, RMarkdown literate programming & clinical data hygiene** (`MSt-Healthcare-Data-Science`: Welch's *t*-test, χ²/Fisher exact, OR vs. RR, NHS HES caveats, de-identification); (6) **UK Biobank cloud epidemiology & survival analysis** (`rap_wearables`: PySpark/DNAnexus extraction, accelerometer QC, **Cox PH**, Schoenfeld residuals, age-as-timescale, stratified `strata(sex)`). |

### Recommended Prerequisite Bridges (Per `AGENTS.md`)
Before drafting Cluster 3 chapters, insert plain-English prerequisite bridge boxes (pulling from `Maths-for-ML` / `Part-IIA-Notes` where applicable, plus new medical-domain bridges):
1. **Medical Imaging Physics & File Formats:** CT Hounsfield Units (`HU`, air ≈ −1000, windowing e.g. `[-57, 164]` for spleen, `+1000`/`+1024` unsigned shift), MRI qualitative intensities (T1/T2, cine-MR), ultrasound (TRUS / fetal frames, speckle), X-ray/DRR cone-beam geometry; bit-depth casting (`uint8`/`uint16` → `float32`/`float64`); NIfTI/NRRD/GIPL headers, voxel spacing, and `RAS` vs. array `(z, y, x)` axis order.
2. **Spatial Geometry & Interpolation:** Homogeneous 3×3/4×4 matrices & composition order ($T_2 R T_1$ vs. $M_{\text{trans}} M_{\text{rot}}$), `ij` vs. `xy` coordinates, pull-back vs. push resampling, `[-1, 1]` normalized vs. pixel coords, trilinear/spline interpolation, spherical coordinates (`az`, `el`, `r`).
3. **Multivariable Calculus for Registration & Filtering:** 2D/3D discrete convolution, FFT shift theorem, image gradients $\nabla I$, Hessian/2nd derivatives (Laplacian, bending energy), Jacobian matrix & $\det(J) \le 0$ folding criterion, SVD Procrustes/Kabsch alignment on $SO(3)$ with reflection check.
4. **Information Theory & Similarity Metrics:** Empirical joint histograms, discrete marginal/joint probabilities, Shannon entropy $H(A), H(B), H(A,B)$ (nats vs. bits), MI & NMI (missing from `ipmi-registration` notebooks!).
5. **Epidemiology, Biostatistics & Survival Analysis:** Welch's *t*-test vs. Mann–Whitney U, Pearson's χ² vs. Fisher's exact test, Odds Ratio vs. Risk Ratio (non-collapsibility / high-prevalence pitfall), censoring & left truncation, Cox proportional hazards, Schoenfeld residuals, confounding vs. mediation, NHS HES/ICD-9/ICD-10 coding & UK Biobank selection bias.
6. **R & Tidyverse Primer:** `<-`, `%>%`, factors, `cut(..., right=...)` interval boundaries, `data.table`, `ggplot2`, RMarkdown chunk options.

---

## 3. Repository 1: `MPHY0030` (UCL Programming Foundations for Medical Image Analysis)

- **Scope:** Term 1 UCL module (Yipeng Hu & Wen Yan; Python refresher by Shaheer Saeed).
- **Totals:** **117 files** (76 readable read + 1 checkpoint diffed + 15 medical/binary skipped + 5 tabular skipped + 19 media skipped + 1 `.gitkeep`).
- **Breakdown of readable files (76):** 19 `.md`, 23 `.py`, 14 main `.ipynb`, 11 `.m`, 4 `.sh`, 3 `.txt`, 1 `.c`, 1 `.gitignore`. All 23 `.py` files pass `ast.parse()`.

### 3.1 Root & `docs/` (5 readable: `README.md`, `docs/dev_env_{git,matlab,os,python}.md`)
- **Core Concepts:** Module overview, `venv`/`pip` setup (`numpy scipy matplotlib notebook`), Git/GitHub basics, VS Code + WSL, obsolete MATLAB note.
- **Errata:** `README.md:59` typo `"3d medical imges"` and omits `pillow`, `pandas`, `seaborn`, `tqdm`, `xlrd`, `requests`, `pyautogui`, `nibabel`, `simpleitk`, `scikit-image`, `numpy-stl`, `torch` from base install instructions. `docs/dev_env_git.md:13,18` clones `MPHY0030.git` then runs `cd mphy0030` (case-sensitive failure on Linux); line 30 `"Record you progress"`. `docs/dev_env_os.md:3` claims `"Python-only"` while MATLAB tutorials remain. `docs/dev_env_python.md:5` `"an Linux Terminal"`. `docs/dev_env_matlab.md:1` marked obsolete.

### 3.2 `cw/` (0 readable; 3 binary skipped)
- **Skipped Binaries:** `cw/data/case001_trus.zip` (verified read-only: contains 1 file `case001_trus.gipl`), `cw/data/image_train00.npy` (`<i2`, shape `(32, 128, 128)`), `cw/data/label_train00.npy` (`|i1`, shape `(32, 128, 128)`).
- **Gap:** **Zero coursework brief, markdown, or starter code** exists inside `cw/` (instructions hosted externally on Moodle). Domain: 3D transrectal ultrasound (TRUS) segmentation.

### 3.3 `tutorials/augmented_reality/` (4 readable: `readme.md`, `script_ar.py`, `matlab/{readme.md,script_ar.m}`; 3 skipped)
- **Core Concepts:** Load 3D/4D NIfTI images & binary segmentation masks → Marching Cubes iso-surface extraction (`step_size=2` in Python; `smooth3` + `isosurface(..., 0.5)` + `reducepatch(..., nnz^(2/3))` in MATLAB) → export `.stl` meshes for 3D Slicer overlay vs. MATLAB translucent `slice`/`patch` display.
- **Prerequisites:** NIfTI headers, voxel spacing, voxel-to-scanner affine matrices (assumed identity here), Marching Cubes.
- **Libraries & Task:** Demo scripts (no student stubs). Python: `numpy`, `SimpleITK`, `skimage.measure.marching_cubes`, `stl.mesh` (`numpy-stl`). MATLAB: `niftiread`, `niftiinfo`, `smooth3`, `isosurface`, `reducepatch`, `slice`, `patch`.
- **Errata:**
  - `script_ar.py:23-24`: **Axis-order voxel-spacing bug** — `sitk.GetArrayFromImage` returns `(z, y, x)` (or `(t, z, y, x)`), whereas `GetSpacing()` returns `(sx, sy, sz, ...)`; passing `vox_dims[0:3]` directly mis-applies spacing on anisotropic volumes! Line 20 explicitly assumes identity scanner affine.
  - `readme.md:5`: omits `numpy-stl` in prose (present in L7 `pip install`).
  - `matlab/script_ar.m:21`: extracts only 3 masks `[3, 6, 8]` (Python extracts all `masks.shape[0]`).

### 3.4 `tutorials/image_filtering/` (3 readable: `readme.md`, `script_fft.py`, `script_filtering.py`; 1 skipped: `data/mri_prostate.dat` `(256, 256)`)
- **Core Concepts:** Spatial smoothing (`3×3`, `7×7`, `9×9` box kernels via `convolve2d(..., mode='same')`, Gaussian `σ=3, 15`, median `3×3, 7×7`), directional edge detectors (Sobel, Prewitt, 1st/2nd derivative of Gaussian `gaussian_filter1d` `order=1, 2`, `σ=1, 3`), and 2D frequency-domain Gaussian filtering (`fft2` → `fftshift` → multiply → `ifft2` → `abs`).
- **Prerequisites:** 2D discrete convolution, separable Gaussian derivatives, 2D DFT/FFT & `fftshift`, prostate MRI slice intensities.
- **Libraries & Task:** Demo scripts. `numpy`, `PIL.Image`, `scipy.signal.convolve2d`, `scipy.ndimage`.
- **Errata:**
  - `script_fft.py:13`: `np.meshgrid(x, y)` defaults to `indexing='xy'` — masked only because `mri_prostate.dat` is square (`256×256`); crashes on non-square images.
  - `script_fft.py:21-22`: omits `np.fft.ifftshift` before `ifft2` (phase artifact masked by `np.abs`); comment `# real part` contradicts `np.abs(img1)`.
  - `script_filtering.py:51-79`: casts signed `float32` derivatives directly to `uint8` (**negative gradients wrap modulo 256**!).
  - `script_filtering.py:71-79`: mislabels 1D second partial derivatives (`order=2, axis=0/1`) as `laplacian_s*_d*.png` (missing sum $\partial_{xx}+\partial_{yy}$).
  - `script_filtering.py:33-35`: duplicate of lines 21–23 (`ones_3by3.png`).

### 3.5 `tutorials/image_filtering_3d/` (4 readable: `readme.md`, `script_if3.py`, `matlab/{readme.md,script_if3.m}`; 3 skipped)
- **Core Concepts:** Separable 3D Gaussian convolution ($g(x)=\exp(-0.5x^2/\sigma^2)$, truncated at `±3σ`, normalized to sum 1) applied sequentially along all 3 axes (`np.convolve` nested loops vs. MATLAB `convn`), preserving NIfTI metadata (`CopyInformation` / `niftiinfo`).
- **Prerequisites:** Separability of isotropic 3D Gaussians, cardiac T2-weighted MRI, NIfTI headers.
- **Libraries & Task:** Demo scripts. `numpy`, `SimpleITK`; MATLAB `niftiread`/`niftiinfo`/`niftiwrite`/`convn`.
- **Errata:** `script_if3.py:29` typo `"filtred"`; L30 casts `float32` directly to `np.uint8` without clipping; Python uses `int(sigma*3)` vs. MATLAB `round(sigma*3)`.

### 3.6 `tutorials/maximum_intensity_projection/` (4 readable: `readme.md`, `script_mip.py`, `matlab/{readme.md,script_mip.m}`; 2 skipped)
- **Core Concepts:** Cone-beam Digitally Reconstructed Radiography (DRR) via Maximum Intensity Projection (MIP) from a 3D lung CT volume (point source `[0,0,0]`, detector at `d_x2d = 1000` mm). Converts detector pixels to spherical coords (`az = arctan2(drr_i, drr_j)`, `el = arctan2(d_x2d, sqrt(drr_i^2 + drr_j^2))`), samples `n_samples = ceil(1.5*(r_max - r_min))` along rays, trilinearly interpolates (`interpn`/`interp3`), takes `max`.
- **Prerequisites:** Cone-beam X-ray/CT geometry, Cartesian ↔ spherical coordinates, trilinear interpolation, anisotropic voxel spacing.
- **Task & Discrepancy:** `readme.md:11` asks students to `"Complete the Python script for MIP as done in the MATLAB code"`, **but `script_mip.py` is already completely implemented**.
- **Libraries:** `scipy.io.loadmat`, `scipy.interpolate.interpn`, `numpy`, `matplotlib`; MATLAB `meshgrid`, `cart2sph`, `sph2cart`, `interp3`.
- **Errata:** `script_mip.py:19` & `script_mip.m:14` comment `"drr_size cm^2 detector"` contradicts `d_x2d = 1000` (mm) and pixel count `(200, 120)`. `script_mip.py:14` casts CT volume to `float16` (precision loss above 2048 HU). `drr_voxdims = (0.8, 0.8)` (Python) vs. `[1, 1]` (MATLAB). Typos `"spehrical"`, `"DDR"`. MATLAB uses legacy `'*linear'` flag.

### 3.7 `tutorials/iterative_closest_point/` (6 readable: `readme.md`, `icp.py`, `script_icp.py`, `matlab/{readme.md,IterativeClosestPoint.m,script_icp.m}`; 5 skipped incl. 4 CSVs `642×3` / `1280×3`)
- **Core Concepts:** Feature-based rigid 3D ICP alignment of prostate point clouds (`tY = Y R + t`): centroid init → nearest neighbors (`scipy.spatial.cKDTree` vs. `delaunay`+`dsearchn`) → closed-form SVD Procrustes/Kabsch alignment with reflection check → iterate until `|Δd| < tolD = 1e-5` or `maxIter = 1000`.
- **Prerequisites:** $SO(3)\times\mathbb{R}^3$ rigid transforms, SVD/Kabsch alignment, k-d trees / Delaunay triangulation, RMS distance.
- **Libraries & Task:** OOP demo (`numpy`, `scipy.spatial.cKDTree`, `matplotlib`; MATLAB `delaunay`, `dsearchn`, `svd`, `csvread`, `patch`).
- **CRITICAL Errata (verified directly):**
  - `icp.py:12,19`: `self.transform = np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]])` has **`int64` dtype**, silently truncating initial centroid translation to integers!
  - `icp.py:48-57`: **MAJOR SVD BUG** — `v, _, u = np.linalg.svd(nx.T @ ny)` returns `v=U, u=V^T`. Minimizing $\|n_y R - n_x\|_F^2$ requires $R = V U^T$ (`u.T @ v.T`, with reflection guard `diag(1, 1, det(u.T @ v.T))`). Code instead computes `v @ u.T` ($= U V$), producing a completely wrong rotation! (MATLAB `IterativeClosestPoint.m:101-103` IS correct.)
  - `matlab/IterativeClosestPoint.m:54`: `dsearchn(tmpPointSetY, obj.DTriX, obj.PointSetX)` passes **`DTriX`** (triangulation of `X`) for `tmpPointSetY` and indexes `PointSetX(idx,:)` — masked only because both clouds have 642 rows! Line 89 `if nargin<4` on a **3-arg** function always overrides `correct_reflect=false`. Docstring L87 typo `(1:3,;)` and L112 omits `/np`.

### 3.8 `tutorials/statistical_motion_model/` (11 readable: `README.md`, 4 `.ipynb`, 6 `.m`; 15 skipped incl. 10 `.gif`, `transperineal_prostate_biopsy_CRUK.png`, `.mat`/`.npy` meshes)
- **Core Concepts:** Finite-element prostate meshes (`642` nodes × `3` coords × `200` train / `100` test shapes), reshaped to `X` (`1926 × 200`, Fortran order). Dual Gram-matrix PCA trick: $G = \frac{1}{N-1} X^T X$, eigendecompose $Gv = \lambda v$, recover unit PCs $U = X V \operatorname{diag}(1/\sqrt{(N-1)\lambda})$, truncate to `nPCs`, save `my_smm.npz` (`02-pca.ipynb`). `03-fusion.ipynb` simulates sparse/noisy intraoperative TRUS points (`purge_rate=0.5`, `noise_level=0.1`).
- **Prerequisites:** PCA / dual Gram trick, Statistical Shape/Motion Models ($x = \bar{x} + U b$, $b_i \in [-3\sqrt{\lambda_i}, 3\sqrt{\lambda_i}]$), transperineal prostate biopsy / FE deformation, point correspondence.
- **Tasks:** Open-ended DIY in `02-pca.ipynb` C16 and `03-fusion.ipynb` C15 (no solution key). `03-fusion` depends on `02-pca` generating `my_smm.npz`.
- **Libraries:** `numpy`, `matplotlib`, `scipy.io.loadmat`; MATLAB `eig`, `patch`.
- **Errata:**
  - `02-pca.ipynb` C6: uses `np.linalg.eig(G)` instead of `eigh(G)` on symmetric Gram matrix; `np.clip(lambdas, 1e-6, None)` clips the true zero eigenvalue (rank ≤ 199), amplifying noise in the last PC when dividing by $\sqrt{199 \times 10^{-6}}$. C13 computes per-coordinate RMS ($\sqrt{3}\times$ smaller than 3D Euclidean point error).
  - `03-fusion.ipynb` C14: corrupted test `X` omits subtracting sub-indexed mean `mX`. `%matplotlib notebook` in `01-data` C7 & `03-fusion` C11 breaks in JupyterLab/Notebook 7+.
  - `matlab/PCA_eig.m:39`: unguarded divide by `sqrt((N-1)*sigma)`. `matlab/PCA_reconstruction.m:11`: undefined variable `y`. `script_{data,shape,smm}.m`: wrong path `load('data_shapes')` (in `../data/`); call undefined `WriteMovie(...)`; `script_smm.m:15,19` perturbs all 20 modes simultaneously. Extensive typos across `README.md` and notebooks.

### 3.9 `tutorials/intro_to_python_exercises/` (5 readable `.py`)
- **Content:** Pure Python refresher (`intro_to_python_lecture_exercises.py`) + 4 worked group exercises (`calorie_tracker.py`, `folder_declutter.py`, `productivity.py`, `programmers_timer.py`).
- **Errata:** `calorie_tracker.py:6` names Harris–Benedict but implements **Mifflin–St Jeor**; `calories.csv` setup commented out (`FileNotFoundError`). `folder_declutter.py:17` missing comma `'gif' 'ico'` → `'gifico'` (misclassifies `.gif`/`.ico`). `productivity.py:85-100,123-125` missing `productivity.csv`, `index=None` `TypeError`, `NameError: shortcut_urls`. `programmers_timer.py` swaps `tic`/`toc`. `intro_to_python_lecture_exercises.py:27` `(4 % 0)` typo.

### 3.10 `tutorials/scientific_computing_exercises/` (2 readable `.py`)
- **Content:** Worked NumPy/SciPy/Matplotlib exercises (views vs. copies, banker's rounding, clinician inter-pupillary distance stats, `polyfit`/`curve_fit`, Gaussian histogram fit, retina viewer) + `pyautogui` Chrome Dino bot.
- **CRITICAL Errata:** `scientific_computing_exercises.py:166-167,308-309,362` hardcode author paths `/home/s-sd/Desktop/scientific_computing_lectures/...` (missing retina JPEGs; clinician files live in `tutorials/legacy/scientific_computing_2022/`). L169–173 compute mean/std of **`a`/`b` (`np.eye(4)`)** instead of `clin_a`/`clin_b`! L334 **swaps `curve_fit` `(xdata, ydata)`** (`curve_fit(my_gaussian, n_clin_a[:], bins_clin_a[:-1])`). L348 wrong title `'Clinician 2'`. L377 ignores `popt` arg. L385–386 `argmin` on `n_bins+1` edges risks `IndexError`. L185–186 `randint(0, 9)` excludes `9`. L256–286 picks poly degree by lowest *training* MSE.

### 3.11 `tutorials/legacy/` (35 readable across 4 subdirs)
1. **`3d_slicer_jupyter/`** (2 readable: `readme.md`, `MPHY0030-SlicerNotebookTutorial.ipynb`; 1 `.nrrd` skipped): Guest lecture on SlicerJupyter kernel (`slicernb`, `ipywidgets`, CLI `thresholdscalarvolume`/`gaussianblurimagefilter`/`grayscalemodelmaker`, `SimpleITK` `CurvatureFlowImageFilter`). *Errata:* C18 says `"abdominal CT"` while C20 downloads `downloadCTChest()`; duplicate `"Filtered"` MRML node (C20/C23); mismatched slider defaults. Attachments `image-2.png`, `image-3.png` verified as UI screenshots.
2. **`pytorch_parallel_computing/`** (11 readable: `readme.md`, 7 `.py`, 3 `.sh`): 2D brain-tumor MRI (Kaggle LGG `kaggle_3m`, not included) U-Net, `torchvision` DeepLabv3-ResNet50 & FCN-ResNet50, soft `DiceLoss` & hard `binary_dice`. *Errata:* `train.py:23` sets `CUDA_VISIBLE_DEVICES` **after** `import torch`; L46/49 deprecated `functional.sigmoid`; L31/33/45/48 builds `num_classes=2` then slices `[:,1:2]` with `sigmoid` instead of `softmax`; L103–105 `UnboundLocalError` if best Dice never > 0 + `torch.load` without `map_location`/`weights_only`; `loss.py:11-12` slices channel 0 only; `preprocessing.py:16,18,30` missing `archive.zip`, nondeterministic `glob()`, drops tumor-free slices; `scripts/*.sh` lack shebang.
3. **`scientific_computing/` & `scientific_computing_2022/`** (15 readable: `README.md`, `.gitignore`, `bad_sum.{c,py}`, `stars.py`, 8 `.ipynb`, 2 `clinician_*.txt`; 5 skipped): Fernando Pérez-García's scientific Python mini-course (compilation vs. interpretation, Jupyter/Git/PEP 8, IEEE 754, Pandas on live-downloaded `IXI.xls`, colormaps, Pillow, Anscombe/Datasaurus exercises + particle gravity GIFs). Intentional teaching bugs in `bad_sum.c`, `bad_sum.py`, `stars.py`, and `2-Development-tools.ipynb` C35. *Real errata:* `2-Development-tools.ipynb` C60 reads global `patients_inflammations`; `8-Exercises-Solution.ipynb` C32 reads global `fps` + unclipped slice indices; `3-Numerical-Python.ipynb` C8 removed `np.bool`, C23–24 `uint16` overflow errors in NumPy 2.0+; `4-Plotting.ipynb` C5 `ax.grid('minor')` bug + dup C7/C8; `5-Tables.ipynb` plain-HTTP `IXI.xls` + `SettingWithCopyWarning`; `6-Images.ipynb` live `thispersondoesnotexist.com` + removed `Image.NEAREST`/`Image.LANCZOS` (Pillow 10+).
4. **`spatial_transformations/`** (5 readable: `README.md`, `activate_environment.sh`, `requirements.txt`, `python/transformations.ipynb` [33 cells], `python/.ipynb_checkpoints/transformations-checkpoint.ipynb` [older **31-cell draft**, NOT identical!]; 2 skipped: `MNI152_T1_1mm.nii.gz`, verified `MPHYS0020.png`): 2D pull-back resampling (`nibabel` `RAS` affine + `scipy.interpolate.interpn`), homogeneous $3\times 3$ translation (2 DoF), centered rotation (1 DoF), rigid (3 DoF), similarity (4 DoF), affine (6 DoF), and $5\times 5$ dense control-point warp. *Errata:* wrong env `env-mphys0020`; EOL 2020 `requirements.txt`; C1 wrong `header` class; C5 matrix typo `(0,2)` repeated; C7 `'spline2d'` (should be `'splinef2d'`); C11 labels translation `M_{rot}`; C21 duplicate `2.2`; C22 writes $M_{\text{rig}} = M_{\text{rot}} M_{\text{trans}} = \begin{bmatrix}R & t\\0 & 1\end{bmatrix}$ (RHS is actually $M_{\text{trans}} M_{\text{rot}}$!); C24 writes `st_y` instead of `t_y`; C27 assigns length-1 arrays to scalars (NumPy 2.x error).

---

## 4. Repository 2: `MPHY0041` (UCL Machine Learning in Medical Imaging)

- **Scope:** Complete paired **PyTorch + TensorFlow 2.x** reference tutorials across 4 medical imaging tasks (classification, segmentation, registration, synthesis), plus coursework data downloader. **No student TODO blanks** in tutorials; open-ended experiments live in `docs/formative.md`.
- **Totals:** **40 files** (35 readable read: 13 `.md`, 21 `.py`, 1 `LICENSE`; 5 media skipped in `docs/media/`). **0 `.ipynb`, 0 TF 1.x.**

### 4.1 Root, `docs/` & `cw/` (9 readable)
- **Envs (`docs/env.md`, `cw/env.md`):** Python 3.12 micromamba (`torch==2.7.1`, `tensorflow==2.16.1`, `h5py`, `nibabel`).
- **`cw/data.py`:** Downloads abdominal CT NIfTI dataset (`ucl-candi/datasets_deepreg_demo/archive/abdct.zip`), splits `0.75/0.10/0.15`, converts labels `range(1, 14)` (13 organs) into 4D one-hot `int8` NIfTI volumes preserving `img.affine`. **No coursework brief or training script exists in `cw/`.**
- **Docs:** `formative.md` (validation, dilated/residual convs, weight decay, BN, SGD vs. Adam, augmentation, dropout placement); `medicss.md` (2022 summer school wrapper); `reading.md` (Goodfellow, ESL, Bishop, Litjens 2017, U-Net, Dense V-Net, VoxelMorph, De Fauw 2018, nnU-Net).
- **Errata:** `cw/env.md` omits `tensorflow` from `mphy0041cw2-pt`, yet `cw/data.py:7` imports `tensorflow.keras.utils.get_file`. `docs/env.md` omits `h5py` from `mphy0041-tf`, yet `classification/tf_train.py:6` and `synthesis/utils.py:4` import it. `cw/data.py:25-28` uses `is not` on integers (`SyntaxWarning`) and converts unsorted `set`→`list` (non-reproducible splits). `docs/tensorflow.md:14` links legacy `NifTK/NiftyNet`. Multiple markdown typos (`sementation`, `segmnetation`, `classfiication`, `expeirment`, `majoirty`, `MMONAI`, `totualrial`, `ephoch`).

### 4.2 `tutorials/classification/` (5 readable: `readme.md`, `data.py`, `pt_train.py`, `tf_train.py`, `visualise.py`)
- **Task & Modality:** 4-class 2D **fetal ultrasound** frame classification (`head`, `abdomen`, `heart`, `other`) from HDF5 `fetal.h5` (`YipengHu/datasets/fetal.zip`).
- **Models & Losses:**
  - `pt_train.py`: Custom 10-conv `VGGNet` (`n_config=[64,-64,128,-128,256,256,-256,512,512,512]`, Conv-ReLU-BN, GAP, `Linear(512,4)` logits), `CrossEntropyLoss`, Adam `1e-4`, batch 8, 200 epochs.
  - `tf_train.py`: TF 2.x Keras Functional **ResNet-like** CNN (7×7 stem, 2+4 res blocks, GAP, Dense 256, Dropout 0.5, Dense `softmax`), `sparse_categorical_crossentropy`, Adam `1e-3`, batch 32, 1000 epochs.
- **Errata:** `pt_train.py:50` omits `/255` scaling (unlike `tf_train.py:70`); comment L14 mislabels 10-conv net `"vgg-16"`. `tf_train.py:50` names softmax probabilities `logits_output`; L75–77 deprecated `output_types`/`output_shapes`; L86 Keras 3 `.save()` without `.keras`/`.h5` extension fails on TF 2.16.1.

### 4.3 `tutorials/segmentation/` (5 readable: `readme.md`, `data.py`, `pt_train.py`, `tf_train.py`, `visualise.py`)
- **Task & Modality:** Binary 3D **prostate MRI** segmentation (**PROMISE12**: 50 labeled train, 30 unlabeled test `.npy`, downsampled `[::2, ::2, ::2]`).
- **Models & Losses:**
  - `pt_train.py`: 3D **U-Net** (`init_n_feat=32`, 4 pool levels → 512, `ConvTranspose3d`, concat skips, `sigmoid`), soft Dice loss $1 - \frac{2\sum y\hat{y}}{\sum y + \sum\hat{y} + 10^{-6}}$, Adam `1e-4`, batch 4, `2e5` steps.
  - `tf_train.py`: Low-level TF 2.x (`@tf.function`, `tf.GradientTape`, `tf.nn.conv3d`, **no Keras**) **3D Residual U-Net** (3 pool levels `[32,64,128,256]`, additive skips, `sigmoid`, Glorot init), soft Dice loss.
- **CRITICAL Errata (verified directly):**
  - `tf_train.py:15,19,23,26,33-35`: boolean arg `batch_norm=False` **shadows** module function `def batch_norm(...)` (L38–40, itself a no-op stub returning `inputs`); passing `batch_norm=True` raises `TypeError: 'bool' object is not callable`.
  - `tf_train.py:42-48` (`add_variable`): `var_list.append(...)` indented inside `if var_name is None:`, silently dropping named variables!
  - `tf_train.py:175`: `int(50/4) = 12` drops 2 volumes every epoch; L120/124/128 assume static batch size; L212 doesn't save model (`residule_net` typo).
  - `pt_train.py:130,161`: `shuffle=True` on `test_loader`, runs eval inside training loop without `model.eval()` or `torch.no_grad()`, saves full pickled module (`torch.save(model, ...)`).

### 4.4 `tutorials/registration/` (8 readable: `readme.md`, `data.py`, `pt_train.py`, `pt_utils.py`, `tf_train.py`, `tf_utils.py`, `utils.py`, `visualise.py`)
- **Task & Modality:** Unsupervised 2D deformable registration of head-and-neck CT slices (`hn2dct.zip`, `.png`, right-padded 1 col, min-max `[0, 1]`).
- **Models & Losses:**
  - `pt_train.py`/`pt_utils.py`: `torch.hub.load('mateuszbuda/brain-segmentation-pytorch', 'unet', ...)` + `Conv2d(32,2,1)` → 2-ch DDF → `F.grid_sample(..., align_corners=False)` on `[-1, 1]` grid; loss = MSE + `0.01 * L2_grad_norm(DDF)`.
  - `tf_train.py`/`tf_utils.py`: TF 2.x `UNet` wrapping `tensorflow_examples.models.pix2pix` (`instancenorm`) + custom `tf.gather_nd` bilinear resampler in **pixel coordinates** `[0..H-1, 0..W-1]`; commented-out `bending_energy` ($d_{xx}^2+d_{yy}^2+2d_{xy}^2$), homography/affine generator, and 2 NCC functions.
- **Errata:**
  - `tf_utils.py:19-37`: `self.up_stack` has **3** layers, `skips` has **2** — `zip(...)` leaves `self.up_stack[2]` dead/unused!
  - **Cross-framework scale mismatch:** `pt_utils.py` uses `[-1, 1]` coords while `tf_utils.py` uses pixel coords `[0..H-1, 0..W-1]`, yet both use `weight_regulariser = 0.01`.
  - `pt_utils.py:16,21`: `ref_grids` created on CPU when `None`; `torch.squeeze` drops batch dim if `B==1`. `pt_train.py:31-33` wraps external hub UNet whose default final sigmoid squashes the 32 intermediate channels into `(0,1)`. No `model.eval()`/`torch.no_grad()` during val/test.
  - **Commented-out `tf_utils.py:155-168`:** `normalised_cross_correlation` omits `keepdims=True`; `normalised_cross_correlation2` flips variance sign (`sqrt(mean^2 - mean(x^2))` → **`NaN`**!).
  - `tf_train.py:93`: Keras 3 `.save()` without extension fails on TF 2.16.1.

### 4.5 `tutorials/synthesis/` (6 readable: `readme.md`, `data.py`, `pt_train.py`, `tf_train.py`, `utils.py`, `visualise.py`)
- **Task & Modality:** Unconditional **DCGAN** synthesizing `80×60` fetal phantom **ultrasound** frames (`fetusphan.h5`, arXiv:1707.05392).
- **Models & Losses:** PyTorch (`ConvTranspose2d` + BN + ReLU + `Tanh`; 4-conv Discriminator + `Sigmoid`, `BCELoss`, Adam `2e-4`, `beta1=0.5`) and TF 2.x Keras `Sequential` (`Conv2DTranspose` + `tanh`; 2-conv + Dropout(0.3) logits Discriminator, `BinaryCrossentropy(from_logits=True)`, Adam `1e-4`).
- **CRITICAL Errata (verified directly):**
  - **Real vs. fake range mismatch:** `utils.py:27` normalizes real frames to **`[0, 1]`** (`frames / frames.max(...)`), while BOTH `pt_train.py:45` and `tf_train.py:31` end generators with **`tanh` (`[-1, 1]`)**!
  - **Off-by-one batch skip:** `utils.py:16-25` increments `self.batch_idx += 1` **before** slicing in `__next__`, silently skipping batch 0 (and remainder) every epoch!
  - **`visualise.py:22-23`:** reshapes/transposes tiles turning each `(80, 60)` US frame into `(60, 80)`.
  - `tf_train.py:18,37,114`: Keras 3 `input_shape=` warning & extensionless `generator.save()`.

---

## 5. Repository 3: `MPHY0043` (UCL Artificial Intelligence for Surgery and Intervention)

- **Scope:** UCL surgical AI tutorials across regression, surgical video skill classification, MONAI 3D segmentation & registration, and 3D PointNet motion classification.
- **Totals:** **30 files** (25 readable read: 10 `.md`, 8 `.py`, 6 `.ipynb`, 1 `LICENSE`; 5 media skipped). **0 TF 1.x** (uses TF 2.17 / Keras 3 + PyTorch + MONAI).

### 5.1 Root & `docs/` (5 readable)
- Python 3.11 envs (`mphy0043-pt`: `monai[nibabel,gdown,ignite]`, `av`, `pillow`; `mphy0043-tf`: `tensorflow==2.17.0`), Colab/HPC note, surgical DS reading list (Vercauteren 2019, Maier-Hein 2020, Budd 2021, Haskins 2020, Wang & Fey 2018). Minor typos (`Devlopement`, `PyTorcch`, `GPU-enbaled`).

### 5.2 `tutorials/regression/` (5 readable: `readme.md`, `01`–`04*.ipynb`)
- **Content:** (01) NumPy quadratic `np.linalg.lstsq`, SR/RMSE/residuals; (02) polynomial basis degrees `1..30` under-/overfitting + **5-fold CV** + holdout; (03) TF 2.x `tf.linalg.lstsq` vs. manual `tf.GradientTape` SGD; (04) PyTorch 3-input OR truth table (`pinv` no-bias vs. bias vs. `Linear+Sigmoid+BCELoss`).
- **Errata:** `01` C1 says `[0,1]` (code `[-1, 0.9]`), C5 uses `\begin{vmatrix}`, C6 reverses weight order. `02` C1 omits `t` arg, C3 says degree 4 above cubic, dup `## 2.3`, C15 hardcodes `deg=4`. `03` C6 cycles `index = step % n` without shuffling (loss oscillates `0.037→0.154`). `04` C5 contradicts `a[2]=0.1250`, C9 uses `Sigmoid+BCELoss` instead of `BCEWithLogitsLoss`, evaluates MSE on train set (weights explode to `~15.8`), shadows `iter`.

### 5.3 `tutorials/gesture/` (5 readable: `readme.md`, `download_data.py`, `loader.py`, `network.py`, `video_classification.py`)
- **Task & Modality:** 3-class surgical skill (`N`/`I`/`E`) on **JIGSAWS** robot video (`.avi` stereo capture, `Knot_Tying`, 50 frames @ `80×60` via PyAV; **video only — NO kinematics files exist**). `CNN3D` (4 `MaxPool3d` stages `[32..512]`, GAP, `Linear(512,3)`), `CrossEntropyLoss`, Adam `1e-4`, batch 2, 200 epochs. Eval left as open Q (`test_loader` commented out).
- **Errata:** `loader.py:21` **`raise('Inconsistent video and meta files.')`** crashes Python 3 (`TypeError`); L61–62 `round()` upsampling risks `IndexError`; L44 transposes `[C,D,W,H]` (comment says `[C,D,H,W]`); L13 unsorted `set`→`list`. `video_classification.py` saves full pickled model; `download_data.py` uses `jigsaw.zip` & `shutil.rmtree(DATA_PATH)`.

### 5.4 `tutorials/segmentation/` (2 readable: `readme.md`, `spleen_segmentation_3d.ipynb`)
- **Task & Modality:** Binary 3D **spleen segmentation** on **MSD `Task09_Spleen` CT** (41 NIfTI volumes: 32 train / 9 val). Complete **MONAI** pipeline: `ScaleIntensityRanged(-57, 164 → 0, 1, clip=True)` (HU windowing), `CropForegroundd`, `Orientationd("RAS")`, `Spacingd((1.5,1.5,2.0))`, `RandCropByPosNegLabeld(96³)`, `CacheDataset`, 3D residual `UNet(channels=(16,32,64,128,256))`, `DiceLoss(to_onehot_y=True, softmax=True)` (bg included), `DiceMetric(include_background=False)` (bg excluded), `sliding_window_inference(160³)`.
- **Errata:** Unused `from_engine`; hardcoded slice `[:, :, 80]` (C13/24); hardcoded `cpu` device (C17); C26 deletes `root_dir` containing `best_metric_model.pth` when `MONAI_DATA_DIRECTORY` is unset.

### 5.5 `tutorials/registration/` (2 readable: `readme.md`, `registration_mednist.ipynb`)
- **Task & Modality:** Unsupervised 2D affine registration on **MedNIST X-ray hands** (`64×64`, synthetic `RandRotateD(±π/4)` + `RandZoomD(0.9–1.1)`), MONAI `GlobalNet` + `Warp`, **`L1Loss()`**, Adam `1e-5`, 200 epochs.
- **Errata:** `readme.md:7` states `"mean square errors"` while notebook uses **`L1Loss()`**; hardcoded `cpu`; C16 validates without `model.eval()`/`torch.no_grad()`, slices `training_datadict[2000:2500]`, computes no metric.

### 5.6 `tutorials/pointset/` (5 readable: `readme.md`, `download_data.py`, `motion_classification.py`, `networks.py`, `utils.py`)
- **Task & Modality:** 3-class 3D point-cloud classification (`motion`, `affine`, `noise`) on MPHY0030 prostate meshes using **Keras 3 PointNet** (input `tnet(3)` + feature `tnet(32)`, shared 1D convs, `GlobalMaxPooling1D`, `OrthogonalRegularizer`, `sparse_categorical_crossentropy`).
- **CRITICAL Errata (verified directly):**
  - `networks.py:43-47` (`OrthogonalRegularizer`): `xxt = ops.tensordot(x, x, axes=(2, 2))` on `(B, F, F)` computes a **4D cross-batch outer product `(B, F, B, F)`** instead of batched $XX^T$ `(B, F, F)`! Fix: `ops.matmul(x, ops.transpose(x, (0, 2, 1)))`. Also lacks `get_config()`.
  - `utils.py:8-11`: `random_affine_transform` lacks homogeneous `1` column → **3×3 linear transform only (zero translation)**.
  - `networks.py:17,23`: `BatchNormalization(momentum=0.0)` discards running mean/var every step. Stale docstrings (`(n,3)` vs `32`, `"10 class ModelNet"`).

### 5.7 `tutorials/scopic/readme.md` (1 readable — **4-LINE STUB**)
- Placeholder only (`"This space is reserved..."`). Despite `MPHY0043/README.md:59-62` describing TF/Keras endoscopic video classification (`syn25147789`), **zero code or notebooks exist**.

---

## 6. Repository 4: `ipmi-registration` (UCL MPHY0025 IPMI Registration Workshops)

- **Scope:** 2018/2019 Python port of Dr Jamie McClelland's MATLAB labs (3 workshops, lab-only — almost all theory derivations are left to external lectures; only `workshop_3` C12 has LaTeX math).
- **Totals:** **25 files** (10 unique readable read: 1 `.md`, 4 `.ipynb`, 5 `.py`; 1 byte-identical checkpoint diffed; 14 `.png`/`.PNG` images). **No solution notebooks** exist for Workshops 2 or 3. **Python 2 kernelspec** on all 4 notebooks.
- **Libraries:** `numpy`, `scipy` (`interpn`, `griddata`, `gaussian_filter`), `scikit-image` (`io.imread`, `transform.rescale`), `matplotlib`. **No PyTorch, TensorFlow, or R.**

### 6.1 Workshop 1 — Transforms, Resampling & Interpolation (`workshop_1/`)
- **Files:** `registration_workshop_1.ipynb`, `registration_workshop_1_example_solution.ipynb`, `utils.py`. Data: `lung_MRI_slice.png` (`256×256`, 8-bit).
- **Concepts:** 2D homogeneous 3×3 affine matrices, rotation about point $T_2 R(\theta) T_1$, matrix composition vs. repeated resampling blur/rounding, dense `(nx, ny, 2)` `def_field`, **pull** (`interpn`, `bounds_error=False, fill_value=NaN`) vs. **push** (`griddata`) interpolation, `'nearest'`/`'linear'`/`'splinef2d'`, `NaN` vs. `0` padding, `ij` vs. Cartesian `(x, y)` via `flipud`+transpose.
- **Errata:** `w1` & `w1_sol` C8 say `np.flipud` flips `"second dimension"` (it flips **axis 0**, first dimension). `w1_sol` C0 broken Colab URL; C1 `os.chdir` missing `/workshop_1`; C31/33/35/42 stop at frame 60 (300°, omitting 64–71); C34 asks `'cubic'` (SciPy uses `'splinef2d'`); C42 changes to `-10°` about `(100,100)`. Function name typos (`resampleImageWithDefField`, `dispImg`).

### 6.2 Workshop 2 — Similarity Metrics & Demons Registration (`workshop_2/`)
- **Files:** `registration_workshop_2.ipynb`, `utils.py`, `demons.py` (+ identical `.ipynb_checkpoints/registration_workshop_2-checkpoint.ipynb`). Data: `ct_slice_int8/16.png`, `mr_slice_int16.png` (`256×256`), `cine_MR_1/2/3.png` (`128×128`), `ssd_results.png`, `msd_results.png` (visually verified as pure line-plot grids).
- **Concepts:** Evaluating **SSD**, **MSD** (student stub), **NCC**, joint/marginal Shannon entropies (`32×32` histogram, nats), **MI** & **NMI** (formulas NOT given in repo!) over $\theta \in [-90^\circ, 90^\circ]$ across 8-bit/16-bit CT & MR pairs. Non-rigid **Demons** (`DemonsAlgorithm`): $\mathbf{u} = \frac{(T - S_{\text{trans}})\nabla I}{\|\nabla I\|^2 + (T - S_{\text{trans}})^2}$, `use_target_grad` toggle, fluid (`sigma_fluid` on update) & elastic (`sigma_elastic` on displacement) Gaussian smoothing, multi-resolution pyramid (`num_lev`), `check_MSD` / `df_thresh`.
- **Note on absent concepts:** No FFD/B-splines, no optical flow derivation, no gradient-descent/Gauss-Newton/Powell optimizers, no 3D transforms.

### 6.3 Workshop 3 — Jacobian Diagnostics & Diffeomorphic Demons (`workshop_3/`)
- **Files:** `registration_workshop_3.ipynb`, `utils.py`, `demonsV2.py`. Data: `cine_MR_1/2/3.png`, `figure1.PNG`, `figure2.PNG` (visually verified as deformation grid/quiver & Jacobian heatmap — no trapped equations).
- **Concepts:** Grid/quiver display (`dispDefField`), $2\times 2$ Jacobian matrix & $\det(J)$ via `np.gradient` (`calcJacobian`, folding at $J \le 0$), and student 5-step conversion to **Diffeomorphic Demons**: $T_{\text{comp}}(x) = T_{\text{current}}(T_{\text{update}}(x))$ where $T_{\text{update}}(x) = \mathbf{u}_{\text{disp}}(x) + x$, resampling `def_field[:,:,0/1]` separately and zeroing NaNs in `disp_field`.

### 6.4 CRITICAL Errata & Live Bugs (`ipmi-registration`)
1. **Live `NameError` (`workshop_3/utils.py:62`):** `calcNCC` defines `mu_A` (L57) but uses **`muA`** (fixed in `w2/utils.py` by commit `6a982a9`, missed in `w3`!).
2. **Math/NaN bug in `calcNCC` (`w2/utils.py:57-62`, `w3/utils.py:57-62`):** computes `mu`/`sig` over each image's own non-NaN pixels instead of the joint overlap mask, and divides by `A.size` (incl. NaNs!) rather than `(N_valid - 1)`.
3. **NaN bug in `calcEntropies` (`w2/utils.py:25-37`, `w3/utils.py:25-37`):** `np.histogram2d` has **no NaN masking** (crashes on NumPy versions rejecting non-finite ranges); unguarded `np.log(0)` warnings; base *e* nats undocumented.
4. **CRITICAL Multi-Resolution Bug (`w2/demons.py:50-65`, `w3/demonsV2.py:56-71`, verified directly):** upsamples `disp_field_x/y` then **forgets to add them** when rebuilding `def_field` (resets to identity `X, Y`!). Silently discards the entire coarse-level warp in Workshop 3 Diffeomorphic Demons!
5. **CRITICAL `IndexError` in W3 Diffeomorphic Demons instructions (`w3` C13, Step 2):** tells students to write `up_def_field = np.zeros_like(disp_field_x)` (2D!) then `up_def_field[:,:,0] = ...` (should be `np.zeros_like(def_field)`).
6. **Non-square bug (`defFieldFromAffineMatrix`, `resampImageWithDefFieldPushInterp`):** `np.meshgrid` default `'xy'` breaks non-square images; relies on deprecated `np.matrix` multiplication.
7. **`if` / `if` / `else` bug (`w3/utils.py:304-323`, verified directly):** `disptype == 'grid'` prints `'Display type must be grid or arrows'` every call!
8. **Python 2/Legacy:** `xrange` (`w2/demons.py:27`, `w3/demonsV2.py:33`), `np.NAN` (removed NumPy 2.0), `np.matrix`, `scipy.ndimage.filters`, `rescale(..., multichannel=False)` (removed scikit-image 0.20+).
9. **Other live W3/Demons bugs:** W3 C6 `demonsAlgorithm` (lowercase `d` `NameError`); W3 C9 missing closing `)`; `check_MSD` break restores `def_field` but not `disp_field_x/y`; repeated `ax[1,1].imshow` overlay stacking; zero-grad divide-by-zero; W3 C18 `"image 1 and image 4"` (no image 4); W3 C0 `"2018/2011"`; W2 `int8`/`int16` filenames hold **unsigned** `uint8`/`uint16` pixels; uppercase `.PNG` filenames; W2 C24 calls target/source overlay `"difference image"` and writes `check_msd` (actual `check_MSD`).

---

## 7. Repository 5: `MSt-Healthcare-Data-Science` (Cambridge ICE)

- **Scope:** Literate programming (RMarkdown), tidyverse data wrangling/visualization, clinical EDA, inferential stats, NHS HES/ICD-10 standards, and portfolio templates.
- **Totals:** **64 files** (28 readable read: 12 `.Rmd`, 8 `.md`, 8 `.txt`; 2 `.html` audited as confirmed knitted pandoc outputs of `R Intro.Rmd` & `MSt HealthCare Data - Cambridge ICE.Rmd`; 1 `.pdf` text-extracted; 33 tabular datasets: 31 `.csv` + 2 `.xlsx` [5 schemas inspected]). **0 `.R`, 0 `.ipynb`, 0 Python/PyTorch/TF.**
- **PDF Check:** `RMarkdown cheat sheets/rmarkdown-cheatsheet.pdf` (2 pages, 6,340 chars, **0 scanned pages**, legacy `rmarkdown 0.2.50 Updated: 8/14`).

### 7.1 Modules & Files Read
- **`C4M3 syntax/ICE_Health_C4_M3_5.2`–`5.9*.Rmd` (8 `.Rmd`):** Code chunks, inline R text & `h^2_g` SNP heritability snippet, logistic regression (`glm(cardio ~ age + gender + smoke + alco + active, family="binomial")`), setup, packages, tidy code rules, loading NHS HES `artificial_hes_apc_0102.csv`, age bucketing & ICD-10 `I20`–`I25` CHD episode summary.
- **`Introduction to R/{README.Rmd, R Intro.Rmd, README.md, R-Intro.html}`:** `tidyverse`, `ggplot2`, `plotly` + `crosstalk`, `DT`, `gapminder`, `ggalluvial`, `viridis`, `rmdformats::material`.
- **`M2 practical/CVD_Practical.Rmd`:** Guided **already-filled-in** practical (students run chunks & write reflections) on Kaggle `CVD dataset.xlsx` (`70,000 × 13`): plausibility bounds (`weight` 30–300, `ap_hi` 70–250, `ap_lo` 40–150, `ap_hi > ap_lo`), Welch's *t*-test (`var.equal=FALSE`), QQ plots, Pearson χ² vs. Fisher's exact test, crude sample OR vs. conditional MLE OR + exact 95% CI.
- **`RMarkdown template/MSt HealthCare Data - Cambridge ICE.{Rmd,html}`:** Portfolio scaffold (`rmdformats::readthedown`, `DT`, `.infobox` divs).
- **Datasets & READMEs (`Datasets/`):**
  - `CDV dataset/CVD dataset.xlsx` (`70,000 × 13`, sheets `Dictionary`, `cardio_train`).
  - `Heart Attack/heart attack.xlsx` (`303 × 14`, sheets `Dictionarry` [typo], `heart`, `cp` values `0..3`).
  - `COVID-MS/GDSI_OpenDataset_Final.csv` (`1,141 × 47`, MS phenotypes, EDSS, DMTs, de-identification notes: k-anonymity, ℓ-diversity, ±15d shift).
  - `HES artificial data/`: 9 A&E CSVs (`0708`–`1516`, `10,000 × 165`) + 21 APC CSVs (`0102`–`2122`, `10,000 × 193`, incl. `STARTAGE` infant codes `>= 7000`, `DIAG_3_*` 3-char ICD-10, OGL v3.0).

### 7.2 CRITICAL Errata, File Corruption & Statistical Pitfalls (`MSt-Healthcare-Data-Science`)
1. **FILE CORRUPTION — ALL 8 `C4M3 syntax/*.Rmd` files** contain **trailing binary ZIP archive bytes** (`PK\x07\x08...`, verified directly: e.g., `5.2`: 1,116 text + 3,791 tail; `5.3`: 671 + 7,181; `5.4`: 1,541 + 5,551; `5.5`: 472 + 1,982; `5.6`: 279 + 1,624; `5.7`: 827 + 700; `5.8`: 482 + 4,989; `5.9`: 1,177 + 2,531), making them non-UTF-8!
2. **OR-as-RR statistical pitfall (`C4M3 5.4_Document_as_you_go.Rmd:18-37`):** extracts odds ratio `exp(coef)` from binomial `glm` and reports `(1 - active_OR)*100` as `"lower cardiovascular risk"` on a ~50% prevalence outcome (conflates OR with RR!). Uses Wald `confint.default()`.
3. **`cut()` boundary & infant-code bug (`C4M3 5.9_Data_summary.Rmd:22-28`):** default `right=TRUE` puts age `55` (116 rows) into `"< 55"`, age `65` (133 rows) into `"55-64"`, drops age `0`, and silently drops **839 infant rows (`STARTAGE >= 7000`)** as `NA`. Deduplicates `PSEUDO_HESID` without date sorting.
4. **Copy-paste install bug (4 files):** `if(!require(DT)) install.packages("knitr", repos="http://cran.us.r-project.org")` (checks `DT`, installs `knitr`! Uses `http://`); duplicate `ggplot2` install; missing `viridis`/`crosstalk` checks.
5. **Other `.Rmd` bugs:** `C4M3 5.6:13` curly quotes `#install.packages(“tidyverse”)`; `C4M3 5.5:17` unused `pracma`; `Introduction to R` `# Animated graphs` never calls `gganimate` (renders static facet); `geom_point(size = airquality$Wind)` outside `aes()` makes `scale_size` a no-op; `CVD_Practical.Rmd:153-155` `print(kable(...))` inside loop lacks `results='asis'`, empty `## d)` heading, `inner_join` drops `height`; portfolio template loads unused `readr` and uses undefined `.infobox .caution` CSS; live-URL downloads required.
6. **Checksums, Licenses & Metadata Errors:**
   - **ALL 3 `Datasets/COVID-MS/SHA256SUMS.txt` hashes fail** (`GDSI_OpenDataset_Final.csv`, `LICENSE.txt`, `README.txt`).
   - **License contradictions:** `CDV dataset/LICENSE.txt` & `Heart Attack/LICENSE.txt` say `CC0` on L1 followed by full **CC BY-SA 4.0** text; `COVID-MS/README.txt` says **CC BY 4.0** vs. `LICENSE.txt` **CC BY-SA 4.0**; `HES/README.md` wrongly says `"creative common licence"` (actual: OGL v3.0 in `apc` subdir, `# LISENCE` typo; `ae` subdir has no LICENSE/README).
   - Folder/sheet typos (`CDV dataset/`, `'Dictionarry'`); `Heart Attack/README.md` says `cp` is `1..4` (actual `0..3`), `sex` coded `yes/no`; `COVID-MS/README.md` labels BMI > 30 `"overweight"`, broken old GitHub link, percentages sum to `100.09%`, missing `56.62%` smoker breakdown, column name mismatch `duration_treatment_cat` vs. `cat2`.

---

## 8. Repository 6: `rap_wearables` (UK Biobank RAP Wearables Pipeline)

- **Scope:** End-to-end Oxford OxWearables / CDT **worked example pipeline** on the UK Biobank Research Analysis Platform (DNAnexus). Not blank homework stubs — users replace `<user_name>` and adapt for CDT Data Challenge.
- **Totals:** **11 files** (11 readable read: 1 `.ipynb`, 3 `.Rmd`, 3 `.md`, 3 `.txt`, 1 `.gitignore`). **0 `.R`, 0 PyTorch/TF/scikit-learn.**
- **Key gap check:** **ENMO** formula and **MVPA** cut-points are **NOT** computed from raw triaxial waveforms here — notebook 3 explores precomputed UKB tabular summaries (5-s epoch fractions `1`–`300` mg).

### 8.1 Pipeline Stages & Methods
1. **`1_Extract_Data.ipynb` (57 cells, PySpark + `dxdata` + `dxpy` + 4 `%%bash` cells):** Connects to `app*.dataset`, parses `candidate_field_list.txt` UKB Field IDs, resolves `p<id>_i<inst>_a<arr>`, joins `hesin`+`hesin_diag` on `["eid","ins_index","dnx_hesin_id"]`, filters `death` & `death_cause`, exports CSVs via HDFS `coalesce(1)` → `hdfs dfs -copyToLocal` → `dx upload`.
2. **`2_Further_Prep_in_R.Rmd` (580 lines; `data.table`, `plyr`):** UKB special-code recoding, first-occurrence CVD phenotyping (ICD-10 `I20`–`I25`, `I60`–`I69`; ICD-9 `410`–`414`, `430`–`438`), Doherty et al. (2017) accelerometer QC (calibration, `<1%` clipping before/after cal, `>=3` days + full 24h coverage, `<100` mg), prevalent CVD & complete-case exclusions, country-specific censoring dates (`England 2021-09-30`, `Wales 2018-02-28`, `Scotland 2021-07-31`), dual timescales (`fu_time` & `age_exit_days`).
3. **`3_Explore_Accelerometer_Data.Rmd` (407 lines; `data.table`, `plyr`, `ggplot2`, `reshape2`, `dplyr`):** Axivity AX3 protocol (dominant wrist, 100 Hz, ±8 *g*, 7 days, 5-s epochs), fraction-of-week → hours/week (`* 24 * 7`), wear-time percentiles, boxplots by age/sex/day/weekday vs. weekend/season, hourly diurnal curves, cumulative acceleration distributions.
4. **`4_Disease_Association_Analysis.Rmd` (290 lines; `data.table`, `ggplot2`, `survival`, `table1`):** `table1` baseline table by `overall_activity_quarters`, multivariable **Cox PH** (`Surv(fu_time, ind_inc_cvd)` & left-truncated age-as-timescale `Surv(age_entry_days, age_exit_days, ind_inc_cvd)`), scaled **Schoenfeld residuals** (`cox.zph`), **`strata(sex)`** stratified Cox model, log-scale forest plot (SVG), BMI sensitivity analysis (confounder vs. mediator).

### 8.2 Errata, Bugs & Contradictions (`rap_wearables`)
- **`1_Extract_Data.ipynb`:** Cells 33, 46, 54, 56 are valid **`%%bash` magics** (not Python syntax errors), all using unanchored placeholder `users/<user_name>/` (missing leading `/`) and non-idempotent `copyToLocal`. **Cell 56 path contradiction:** `dx upload -r ../rap_wearables --dest users/<user_name>/` fails under `cdt_instructions.md:35-36` (`cd ..`) AND recursively uploads large local CSV folders ignoring `.gitignore`! Cell 14 imports removed-in-3.12 `distutils.version.LooseVersion` and checks `instance in f` without `_` boundary. Cell 20 lacks `None` guard on `find_field`. **Cell 42 Spark anti-pattern:** `.collect()`s ~100k `eid`s to driver for `.isin()` instead of a `semi` join. Cell 38 `dateepiimp` omits `admidate`/`epiend` fallback (acknowledged in C37).
- **`2_Further_Prep_in_R.Rmd`:** **L150 LIVE LOGIC BUG:** `aggregate(dat_hes_rel$date_hes, list(dat_hes_rel$eid), min)` omits **`na.rm = TRUE`** (any `NA` date flips a participant's first CVD date to `NA`, misclassifying them as non-CVD!). L480 `pmin(...)` also omits `na.rm = TRUE`. L143/507 `icd10_codes <- "I2[0-5]|I6"` missing `^` anchor. L216/224/232/241/470 `dat[dat$cond, ]` creates all-`NA` phantom rows when `cond` is `NA`. L291–293 `%B` locale-dependent month parsing. L366–378 `alcohol` omits `"Do not know"`. L506–510 matches secondary `cause_icd10` (not `level==1`). L476 stray `\#` comment in prose; L424 malformed markdown link.
- **`3_Explore_Accelerometer_Data.Rmd`:** **L302 LIVE CRASH on `dplyr >= 1.1.0`** (`summarise_at(..., funs(mean(...)))` — `funs()` removed!). **L178–180 `cut()` boundary bug:** default `right=TRUE` with `breaks=c(45,55,65,75,80)` turns exact age `45.0` into **`NA`** (contradicts `2_Further_Prep_in_R.Rmd:308` `right=FALSE`). **L188/201/213/231/250/274:** `scale_y_continuous(limits=...)` drops outliers *before* boxplot stats (should use `coord_cartesian`). L356/365/374/383 copy-paste wrong titles (`"Acceleration by Time of Day"` on cumulative plots); typo `"Cummulative"`; L332 promises helper functions that don't exist.
- **`4_Disease_Association_Analysis.Rmd`:** L11 vs. `cdt_instructions.md:56` contradiction (JupyterLab R kernel vs. RStudio). L19 stray `#` comment rendered as H1 heading. L62 assigns unit `"mg"` to categorical quarter labels. L108 garbled `"±2σ±2 band"`. L200/201/204 deprecated `ggplot2` `size=` for lines (`linewidth`). L263 hardcoded HRs `"0.64 to 0.72"`. Unused `IRdisplay`/`dplyr`.
- **Supporting files:** `requirements-notebooks-2-to-4.txt` is misleadingly a **Python** freeze (`dxdata`, `pyspark`, `pandas==0.25.3`, `numpy==1.18.5`), NOT R packages! `LICENCE.md` is Oxford **Academic Use Licence** (non-commercial, attribution required). `.gitignore:246` typo `**/.xlsx`.

---

## 9. Master Remediation Register (Fix Before Drafting Chapters/Labs)

### Priority 0 — Corrupted Source Files, Checksums & Licensing
1. **`MSt-Healthcare-Data-Science/C4M3 syntax/*.Rmd` (8 files):** Strip trailing binary ZIP archive bytes (`PK\x07\x08...`) before adapting or citing.
2. **`MSt-Healthcare-Data-Science/Datasets/COVID-MS/SHA256SUMS.txt`:** All 3 hashes fail; re-verify provenance before relying on checksums.
3. **License & metadata reconciliation:** Resolve `CC0` vs. `CC BY-SA 4.0` (`CDV`/`Heart Attack`), `CC BY 4.0` vs. `CC BY-SA 4.0` (`COVID-MS`), `OGL v3.0` (`HES`), and Oxford **Academic Use Licence** (`rap_wearables`) before republishing any dataset examples.

### Priority 1 — Broken Math, Statistical & Medical Imaging Formulas
1. **`MPHY0030/tutorials/iterative_closest_point/icp.py:48-57`:** Wrong SVD rotation `v @ u.T` ($= UV$) instead of $V U^T$ (`u.T @ v.T`).
2. **`MPHY0030/tutorials/augmented_reality/script_ar.py:23-24`:** Anisotropic voxel spacing axis swap (`(sx,sy,sz)` passed to `(z,y,x)` array).
3. **`MPHY0030/tutorials/legacy/spatial_transformations/python/transformations.ipynb`:** Rigid matrix $M_{\text{rot}} M_{\text{trans}}$ error (C22), `st_y` typo (C24), `M_{rot}` label (C11), `(0,2)` matrix typo (C5).
4. **`MPHY0030/tutorials/image_filtering/script_filtering.py:51-79`:** `uint8` wrap-around on signed derivatives & mislabeled 1D second derivatives as `laplacian`.
5. **`MPHY0030/tutorials/statistical_motion_model/02-pca.ipynb`:** `eig` vs. `eigh`, zero-eigenvalue `1e-6` clipping inflating noise PC, per-coord RMS vs. 3D Euclidean error; `03-fusion.ipynb` missing mean subtraction.
6. **`MPHY0041/tutorials/synthesis/`:** Real frames `[0, 1]` vs. generator `tanh` `[-1, 1]` range mismatch.
7. **`MPHY0041/tutorials/registration/tf_utils.py:155-168`:** Commented `normalised_cross_correlation2` computes $\sqrt{-\mathrm{Var}}$ (`NaN`); cross-framework `[-1,1]` vs. pixel regularizer scale mismatch.
8. **`MPHY0043/tutorials/pointset/networks.py:43-47`:** `OrthogonalRegularizer` `ops.tensordot` computes cross-batch `(B,F,B,F)` outer product instead of batched $XX^T$. `utils.py:8-11` is linear, not affine.
9. **`ipmi-registration`:** `calcNCC` divides by `A.size` & unmasked means (`w2`/`w3`); `calcEntropies` lacks NaN masking (`w2`/`w3`); missing MI/NMI formulas in notebook text.
10. **`MSt-Healthcare-Data-Science`:** `C4M3 5.4` conflates OR with RR (~50% prevalence outcome); `C4M3 5.9` `cut()` boundary & `STARTAGE >= 7000` drop.
11. **`rap_wearables`:** `NB2` `aggregate(..., min)` & `pmin` missing `na.rm=TRUE`; `NB3` `cut()` drops exact age 45 & `scale_y_continuous(limits=...)` distorts boxplot whiskers.

### Priority 2 — Live Runtime Crashes, Broken Reference Code & Deprecations
1. **`ipmi-registration`:** `w3/utils.py:62` `NameError: muA`; `w2/demons.py` & `w3/demonsV2.py` multi-resolution bug discarding upsampled `disp_field`; `w3` C13 Step 2 `IndexError`; `w3/utils.py:304-323` `if`/`if`/`else`; Python 2 `xrange`, `np.NAN`, `np.matrix`, `multichannel=False`; W3 C6 `demonsAlgorithm` & C9 syntax.
2. **`MPHY0030`:** `icp.py:12` `int64` truncation; `IterativeClosestPoint.m:54,89` `DTriX`/`nargin<4`; `script_fft.py` `meshgrid` `'xy'` + missing `ifftshift`; `scientific_computing_exercises.py` hardcoded paths + `mean(a/b)` + swapped `curve_fit` args; `folder_declutter.py` `'gifico'`; `pytorch_parallel_computing` `CUDA_VISIBLE_DEVICES` after import & deprecated `functional.sigmoid`; NumPy 2.0 / Pillow 10+ breakages (`np.bool`, `uint16`, `Image.NEAREST`, array-to-scalar).
3. **`MPHY0041`:** `segmentation/tf_train.py` `batch_norm` param shadowing & dropped named variables; `synthesis/utils.py` off-by-one batch skip; `synthesis/visualise.py` transposed tiles; `registration/tf_utils.py` dead `up_stack[2]`; Keras 3 extensionless `.save()` (TF 2.16.1); `cw/env.md` missing TF; `docs/env.md` missing `h5py`.
4. **`MPHY0043`:** `gesture/loader.py:21` `raise(str)` + upsampling `IndexError`; `pointset/networks.py` `BN(momentum=0.0)`; `registration/readme.md` MSE vs. `L1Loss`; `spleen_segmentation_3d.ipynb` C26 deleting `best_metric_model.pth`.
5. **`MSt-Healthcare-Data-Science`:** 4× `DT`→`knitr` install bug; `C4M3 5.6` curly quotes; `Introduction to R` missing `gganimate` call; `CVD_Practical.Rmd` `kable` loop missing `results='asis'`.
6. **`rap_wearables`:** `NB3:302` defunct `dplyr::funs()`; `NB1` C56 `../rap_wearables` path & `.gitignore` bypass; `NB1` C14 removed `distutils` & C42 Spark `.collect().isin()`; `NB2` unanchored `icd10_codes` & `[` NA-row pitfall.

### Priority 3 — Missing / Stub Content & External Dependencies
- **Zero coursework briefs/starter code in repo:** `MPHY0030/cw/` (data only: `.zip` + `.npy`), `MPHY0041/cw/` (`data.py` + `env.md` only), `MPHY0043/tutorials/scopic/` (4-line stub despite README description), `ipmi-registration` Workshops 2 & 3 (no solution notebooks).
- **Missing upstream theory in `ipmi-registration`:** MI/NMI formulas, Shannon entropy, Demons derivation, and spline interpolation are referenced as "in the lectures" (not in repo).
- **Missing raw-signal wearables math in `rap_wearables`:** ENMO and MVPA cut-points are not computed (uses precomputed UKB tabular summaries).
- **External data downloads:** `MPHY0030` (`IXI.xls`, `thispersondoesnotexist.com`, missing Kaggle `kaggle_3m` & retina JPEGs), `MPHY0041` (`abdct.zip`, `fetal.zip`, `promise12`, `hn2dct.zip`, `fetusphan.zip`), `MPHY0043` (`jigsaw.zip`, `Task09_Spleen.tar`, MedNIST, MPHY0030 `.npy`), `MSt` (live GitHub Excel fetch), `rap_wearables` (requires authorized UK Biobank RAP account).
