# 01 — Master Textbook Table of Contents (`ml-masters-textbook`)

> **1:1 Module Alignment:** Every chapter maps strictly 1:1 to `M01`–`M28` (+ optional **Appendix A [`A01`]**) in `00_SYLLABUS.md`. Every coding chapter specifies a step-by-step milestone lab guide (hints, expected tensor shapes/outputs, separate verification/`SOLUTIONS` check) per `AGENTS.md`. Theory-only chapters are explicitly marked (`No companion lab`). Errata IDs (`E-P0-xx`, `E-P1-xx`, `E-P2-xx`) reference `02_NOTATION_AND_ANNOTATIONS.md`.

## Rollup Summary

| Part | Chapters | Reading Time | Lab Time | Companion Labs | Actual Languages / Frameworks |
|---|---:|---:|---:|---:|---|
| Part I — Maths & Stats Foundations | Ch. 01–05 (`M01`–`M05`) | 18.0 h | 10.0 h | 5 (`L01`–`L05`) | Python (`numpy`, `scipy`, `matplotlib`, `plotly`, `statsmodels`, `torch`) |
| Part II — Classical ML & Optimization | Ch. 06–08 (`M06`–`M08`) | 11.5 h | 10.5 h | 5 (`L06`–`L10`) | Python (`numpy`, `scipy`, `pandas`, `PIL`, `sklearn`) |
| Part III — Bayesian Inference & Probabilistic Models | Ch. 09–13 (`M09`–`M13`) | 20.5 h | 15.0 h | 6 (`L11`–`L16`) | Python (`numpy`, `scipy`, `torch`, `gpytorch`, `jax`); ref `.m` read-only |
| Part IV — Deep Learning, CV & NLP | Ch. 14–19 (`M14`–`M19`) | 24.0 h | 21.5 h | 10 (`L17`–`L26`) | Python (`torch`, `torchvision`, `smp`, `transformers`, `open_clip`, `ultralytics`, `nltk`, `gensim`, `cv2`, `librosa`, `mplfinance`) |
| Part V — Sequential Decision Making, RL & Causal Inference | Ch. 20–22 (`M20`–`M22`) | 11.5 h | 6.0 h | 2 (`L27`–`L28`) | Python (`numpy`, `scipy.optimize`, `nashpy`, `gymnasium`) |
| Part VI — Physical & Scientific ML | Ch. 23–24 (`M23`–`M24`) | 9.0 h | 8.0 h | 2 (`L29`–`L30`) | Python (`gpytorch`, `botorch`, `scipy.stats.qmc`, `scipy.integrate`, `camb`, `healpy`, `gymnasium`) |
| Part VII — Medical Image Analysis & Healthcare Data Science | Ch. 25–28 (`M25`–`M28`) | 15.5 h | 21.0 h | 8 (`L31`–`L38`) | Python (`SimpleITK`, `nibabel`, `skimage`, `numpy-stl`, `torch`, `monai`, `tensorflow 2.16–2.17`, `keras 3`, `av`, `pyspark`) + **R (`.Rmd` in JupyterLab R kernel)** |
| Appendix A — Quantitative & Digital Finance Capstone *(optional)* | App. A (`A01`) | 1.0 h | 1.0 h | 1 (`LA1`) | Python (`numpy`, `numpy_financial`, `pandas`, `scipy.stats`, `sympy`, `yfinance`, `pypfopt`) |
| **TOTAL** | **28 Chapters + 1 Appendix** | **111.0 h** | **93.0 h** | **39 Labs** | **Zero `.R`/TF labs in C1–C2; zero TF 1.x anywhere** |

*Gap Tag Legend:* `[UNVERIFIED / SKIPPED]` = unread PDF/PPTX/binary; `[IMAGE-TRAPPED]` = formulas inside PNG/SVG/EMF/WMF; `[PARTIAL OCR]` = degraded handwritten OCR; `[MISSING BRIEF — SELF-CONTAINED]` = brief/solution absent upstream, authored here; `[CORRUPTED SOURCE]` = binary/HTML corruption handled per locked decisions; `[STUB ONLY]` = upstream placeholder with zero code.

---

## Part I — Maths & Stats Foundations

### Ch. 01 [`M01`] — Numerical Linear Algebra, Matrix Calculus & Compute Systems Bridge
- **Difficulty:** Foundation | **Read:** 3.0 h | **Lab:** 0 h
- **Sections:**
  - `01.0` Baseline Check: Vectors, Matrices, Eigenvalues & Matrix Derivatives *(bridge)*
  - `01.1` Norms, Operator Norm Derivation ($\|\mathbf{A}\|_2^2=\lambda_{\max}(\mathbf{A}^H\mathbf{A})$) & Conditioning ($\kappa(\mathbf{A})$, Vandermonde/Runge)
  - `01.2` Orthogonal Polynomials (Legendre, Chebyshev) & Rayleigh Quotient
  - `01.3` Iterative Solvers (Jacobi, Gauss–Seidel, Conjugate Gradient) & Convergence Bounds
  - `01.4` Full/Reduced SVD, Rank-Deficient Least Squares, PCA & Leibniz Integral Rule
  - `01.5` Hardware Context Box: CPU Performance Equation, Amdahl's Law, Cache/TLB & SIMD/GPU Parallelism (`4F14.tex`)
  - `01.Q` CGP Worked Q&A + "Watch Out!" Box (squaring $\kappa$ in normal equations)
- **Companion Lab:** *No companion lab — theory/worked Q&A only* (optional Python/NumPy setup refresher from `MPHY0030` covered in `Ch. 25`).
- **Editorial Gap Flags:** `E-P0-12` (`3M1` transpose/PCA fixes); `[UNVERIFIED / SKIPPED]` `Part-IIA-Notes` `3C6`/`3G2` PDF-only stubs (excluded).

### Ch. 02 [`M02`] — Probability, Measure Theory & Stochastic Processes
- **Difficulty:** Foundation → Advanced (§02.5) | **Read:** 4.0 h | **Lab:** 2.0 h
- **Sections:**
  - `02.0` Prerequisite Bridge: Calculus, Jacobians & Complex Exponentials
  - `02.1` Probability Spaces, Sum/Product/Bayes Rules, Canonical Distributions & Affine Gaussians
  - `02.2` Change-of-Variables Theorem (1D proof & $d$D Jacobian), Tower Rule, PGF & Characteristic Functions
  - `02.3` Markov Chains, Chapman–Kolmogorov, Birth–Death, Brownian Fokker–Planck PDE & WSS/ARMA
  - `02.4` Elementary Monte Carlo, Inverse Transform, Rejection, IS & MH Detailed-Balance Proof
  - `02.5` *Advanced Track:* Pointwise vs Uniform Convergence, Cauchy Completeness, Lebesgue Integral, Radon–Nikodym, Banach/Hilbert & Sobolev Spaces (`4M24`)
  - `02.Q` Worked Q&A (Monty Hall, Gaussian marginals, Riemann counterexample) + "Watch Out!" Box
- **Companion Lab (`L01`):** *Probability & Convergence Lab* — Source: `Maths-for-ML/tutorials/probability.ipynb`, `4M24/Lecture_{03,07}.ipynb`. Stack: Python (`numpy`, `scipy.stats`, `scipy.special`, `matplotlib`). Milestones: (1) $\mathcal{U}(0,1)$ histogram convergence → (2) Box–Muller 2D Gaussian `(N,2)` scatter → (3) $\chi^2_k$ empirical vs analytic PDF → (4) MC $\pi$ + Riemann upper/lower sum check → (5) Open-disk Cauchy sequence demo. Separate check: `assert` means/vars within $3\sigma/\sqrt{N}$ & exact $\sigma^2$ bounds. **Fixes:** `E-P0-11` (`U`/`V` length mismatch), `E-P0-18` (`Lecture_07` distance formula), `E-P1-04` (`np.int` in `Lecture_03`).
- **Editorial Gap Flags:** `E-P0-18` (open disk ≠ vector space); `[UNVERIFIED / SKIPPED]` `4M24` `img/sm.png`.

### Ch. 03 [`M03`] — Frequentist Statistics, Estimation & Hypothesis Testing
- **Difficulty:** Foundation → Intermediate | **Read:** 3.5 h | **Lab:** 3.0 h
- **Sections:**
  - `03.0` Prerequisite Bridge: LLN, CLT, Order Statistics & ECDFs
  - `03.1` Parametric Families, Sufficiency, Bessel Correction Proof & Bias–Variance Decomposition
  - `03.2` OLS, Gauss–Markov BLUE Proof & Bayesian Linear MMSE
  - `03.3` MLE Derivations (Gaussian, Bernoulli, Uniform boundary), Asymptotics, Fisher Info & Cramér–Rao Bound
  - `03.4` Hypothesis Testing: Neyman–Pearson, Stein's Lemma, Welch *t*, ANOVA, $\chi^2$, Two-Sample K–S & Power
  - `03.5` Bootstrap (Normal, Pivotal, Percentile, Studentized) & Boundary Failure on $\mathcal{U}(0,\theta)$
  - `03.Q` Worked Q&A (6 `Maths-for-ML` exercises) + "Watch Out!" Box (Wald vs permutation vs paired bootstrap)
- **Companion Lab (`L02`):** *Estimation, K–S & Bootstrap Lab* — Source: `UCL-MSc-DSML/STAT0032/*`, `Maths-for-ML/tutorials/statistics.ipynb` (part 1). Stack: Python (`numpy`, `pandas`, `scipy.stats`, `statsmodels`, `wquantiles`, `seaborn`). Milestones: (1) MLE & Bessel bias MC sweep → (2) Two-sample K–S asymptotic vs $B=500$ permutation test → (3) Paired bioequivalence bootstrap (Normal/Pivotal/Percentile/Studentized) → (4) Power curve $\beta(\mu_0)$ & $\mathcal{U}(0,\theta)$ failure check. Separate check: verify Type-I error $\approx 0.05$ on null simulations. **Fixes:** `E-P0-34` (`np.log(alpha/2)`, `1-alpha` quantile, `np.std(..., ddof=1)` not `stats.sem`, paired row resampling), `E-P1-06` (`expon` `scale=`, `binomtest`, `pd.concat`), `E-P2-07` (remove Windows paths).
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `STAT0032` 11 PDFs (incl. `Warsseman Book.pdf`); `[IMAGE-TRAPPED]` 2 inline PNGs (`Basics Statistical Tools` C29, `Hypothesis Testing` C3 — transcribe cleanly).

### Ch. 04 [`M04`] — Information Theory, Coding & Signal Processing Foundations
- **Difficulty:** Intermediate → Advanced | **Read:** 4.0 h | **Lab:** 2.0 h
- **Sections:**
  - `04.0` Prerequisite Bridge: Complex Numbers, $z$-Transform, Finite Fields & Polar Integrals
  - `04.1` Entropy, AEP/Typicality, Kraft, Huffman & Arithmetic Coding
  - `04.2` KL, Mutual Info, Pinsker's Inequality, Shannon Channel Coding (Achievability + Converse) & AWGN Capacity
  - `04.3` Linear Block Codes, LDPC Density Evolution, Sum–Product BP, $\mathrm{GF}(p^k)$, MacWilliams, Reed–Solomon & DH/RSA
  - `04.4` 1D Discrete Systems, DFT/Cooley–Tukey FFT, Butterworth/FIR Filters & Wiener/Matched Filters
  - `04.5` 2D Fourier Transform, 2D Nyquist/Diamond Sampling, `fftshift` & Circular Bessel FIR Windows (`4F8`)
  - `04.Q` Worked Q&A + "Watch Out!" Box (nats vs bits, zero-phase symmetry)
- **Companion Lab (`L03`):** *2D FFT, Filtering & Wiener Signal Lab* — Source: `MLMI/4F8` (concepts) + `MPHY0030/tutorials/image_filtering/script_fft.py` (2D DFT core; full medical filtering in `L31`). Stack: Python (`numpy`, `scipy.signal`, `matplotlib`). Milestones: (1) 1D Cooley–Tukey FFT vs `np.fft.fft` (`N=256`) → (2) Non-square 2D FFT Gaussian low-pass with `indexing='ij'` & `ifftshift` → (3) Discrete FIR Wiener filter SNR recovery. Separate check: Parseval energy equality `<1e-10`. **Fixes:** `E-P0-37` (`meshgrid('ij')`, `ifftshift`).
- **Editorial Gap Flags:** `E-P0-13` (`4F8/part1` factor-2 DFT fix); `[UNVERIFIED / SKIPPED]` `3F1/L16_handout.pdf`.

### Ch. 05 [`M05`] — Continuous, Constrained & Convex Optimization
- **Difficulty:** Foundation → Intermediate | **Read:** 3.5 h | **Lab:** 3.0 h
- **Sections:**
  - `05.0` Prerequisite Bridge: Gradients, Hessians, Directional Derivatives & Taylor Expansions
  - `05.1` Optimality Conditions, Convex Sets/Epigraphs & Hessian Convexity Proof (1D & $d$D)
  - `05.2` Line Search (Golden Section), Steepest Descent, Momentum, Newton, Barzilai–Borwein, CG & Gauss–Newton
  - `05.3` Stochastic & Adaptive Optimization: SGD Convergence, Adagrad, RMSProp & Adam (Bias Correction)
  - `05.4` Constrained Optimization: LP/Simplex, Lagrange Multipliers, KKT Conditions, Dual Lower Bound & Barrier Methods
  - `05.Q` Worked Q&A (4 `Maths-for-ML` exercises + KKT dual check) + "Watch Out!" Box (Newton saddle attraction)
- **Companion Lab (`L04`):** *Optimization Dynamics & Mini-Batch SGD Lab* (`Maths-for-ML` CW2 + Tutorial) — Source: `Maths-for-ML/tutorials/optimisation.ipynb`, `Courseworks/2026/coursework2/m4ml_coursework2_questions.tex`. Stack: Python (`numpy`, `matplotlib`, `plotly`, `torch`). Milestones: (1) Critical-point classifier + quiver plot → (2) GD ($\eta=0.1$) vs Newton ($\eta=1$) from 20 ellipse starts on $\frac{x^3}{3}+xy^2-x$ → (3) Build $\mathbf{\Phi}\in\mathbb{R}^{240\times 8}$ damped-harmonic matrix; compare 6 batch sizes vs `lstsq` (grad evals & wall time) → (4) Hand-implement bias-corrected Adam vs PyTorch optimisers. Separate check: `lstsq` gap `<1e-6` & 4 exact stationary points. **Fixes:** `E-P0-11` (Adam bias correction & $\sin x\cos y$ consistency).
- **Editorial Gap Flags:** `Maths-for-ML/optimisation.tex` lacks KKT (sourced from `3M1` + `IIB-Notes/4F10-notes`). *(Note: optional mini-lab `L05` = `comp0137/cs-labs/04_Classification` Rosenbrock ternary/Newton search with `E-P0-27` NLL/Hessian/integer-diff fixes.)*

**Lab `L05` (included in Part I rollup):** *Numerical Differentiation & Newton Logistic Classifier* — Source: `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/04_Classification/` (`PartA–D`, `functions.py`, `numerical.py`, `optimisation.py`). Stack: Python (`numpy`, `matplotlib`). Milestones: (1) 1D ternary search → (2) Finite-diff Jacobian (`float64`) check vs analytical Rosenbrock → (3) Steepest descent vs Newton trajectories → (4) 2D & 24×24 face Newton logistic regression. **Fixes:** `E-P0-27` (sign, `np.sum`, 1D diagonal Hessian, `float64` `zeros_like`).

---

## Part II — Classical ML & Optimization (`M06`–`M08`)

### Ch. 06 [`M06`] — Linear Models, Classification & Basis Functions
- **Difficulty:** Foundation → Intermediate | **Read:** 3.5 h | **Lab:** 3.5 h
- **Sections:**
  - `06.0` Prerequisite Bridge: Matrix Normal Equations, Nested $k$-Fold CV & Overfitting
  - `06.1` OLS = Gaussian MLE, Noise Variance MLE & Basis Expansion (Poly, Fourier-Sine, RBF)
  - `06.2` Bias–Variance, Regularization (Ridge = Gaussian MAP) & Student-$t$ Outlier Robustness
  - `06.3` $k$-NN Consistency, Bayes Risk under Label Noise & Sparse Concept Sample Complexity (Winnow vs Perceptron vs LS vs 1-NN)
  - `06.4` Logistic & Softmax Regression (Gradient Ascent, Concavity Hessian, Probit & Asymmetric Loss)
  - `06.Q` Worked Q&A (10 `mphil-intro-module` regression + 8 classification problems) + "Watch Out!" Box
- **Companion Lab (`L06`):** *Interactive Regression, Classification & Basis Sweep* — Source: `mphil-intro-module/{regression,classification}/*`. Stack: Python (`numpy`, `scipy.stats`, `pandas`, `matplotlib`). Milestones: (1) Normal eqs via `np.linalg.solve` (`(N,D)`) → (2) Poly/RBF/Fourier-sine basis sweep on train/val → (3) Custom $L_p$ `kNN` + 15-fold CV on Iris `(150,4)` → (4) Binary & 3-class softmax gradient ascent + crescent $7\times 7$ RBF. Separate check: Iris test accuracy & `assert_allclose` vs `sklearn`. **Fixes:** `E-P0-09` (remove global `y_train`/`y_test`, fix Q2 log-odds sign).
- **Companion Lab (`L07`):** *Supervised Scaling, $k$-NN & Winnow Sample Complexity* — Source: `ucl-machine-learning-msc/comp0078/coursework-1/{1.1,1.2,2.1}.ipynb`, `UCL-MSc-DSML/COMP0078/Coursework 2/Part 3 - Sparse Learning.ipynb`. Stack: Python (`numpy`, `pandas`, `scipy.optimize`, `matplotlib`). Milestones: (1) Monomial vs sine OLS across $k=1..18$ (100 runs; QR/SVD instead of `pinv(X.T@X)`) → (2) Boston Housing 20-split baseline → (3) 3-NN $k^*(m)$ scaling & Bayes risk $=0.10$ → (4) Sparse target $y=x_1$ $m(n)$ curves (LS, Perceptron, Winnow, 1-NN) + Hoeffding bound + working `curve_fit`. **Fixes:** `E-P0-24` (broadcasting `(N,1)`/`(N,)`, legend, `pinv`), `E-P0-31` (`exponential_F` uses `a1`).
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `comp0078` 27 PDFs & `UCL-MSc-DSML/COMP0078` 14 PDFs; missing linked `classification_regularisation.ipynb`.

### Ch. 07 [`M07`] — Kernel Methods, RKHS, SVMs & Ensembles
- **Difficulty:** Intermediate → Advanced | **Read:** 4.0 h | **Lab:** 4.0 h
- **Sections:**
  - `07.0` Prerequisite Bridge: Convex Duality, PSD Gram Matrices & Kronecker Products
  - `07.1` Hard/Soft-Margin SVM Primal & Dual QPs, Support/Margin Vectors & Kesler Multiclass SVM
  - `07.2` Mercer's Condition, RKHS, Representer Theorem, Dual KRR & Sobolev Error Rate ($n^{-2s/d}$)
  - `07.3` Multiclass Kernel Perceptron (OvA, OvO) & Random Fourier Features (Rahimi & Recht)
  - `07.4` Structured Data Kernels: String, Collins–Duffy Tree, Random-Walk/WL Graph & Fisher Kernels
  - `07.5` Decision Trees ($O(n\log n)$ CART), Bagging/Random Forests & AdaBoost Exponential Bound
  - `07.Q` Worked Q&A + "Watch Out!" Box (support vs margin vectors; $\ell\gamma$ KRR scaling)
- **Companion Lab (`L08`):** *Dual KRR, RKHS & Multiclass Kernel Perceptron* — Source: `4M24/Lecture_08.ipynb`, `ucl-machine-learning-msc/comp0078/{coursework-1/1.3,coursework-2/OvA,OvO}*.ipynb`. Stack: Python (`numpy`, `scipy.spatial.distance`, `matplotlib`). Milestones: (1) RKHS KRR `(K+N*lam*I)alpha=y` → (2) Paired 5-fold CV KRR grid on Boston Housing → (3) USPS `(9298,256)` OvA (RBF & poly) & fixed OvO (45 pairs, arbitrary class labels) + confusion matrix. Separate check: paired CV fold IDs identical; std reported in `%`. **Fixes:** `E-P0-18` (RKHS vs $L_2$ norm), `E-P0-24` (`SyntaxError`/`TypeError`, OvO pair update rule, std×100, tail folds), `E-P0-31` (`polynomial_kernel` inhomogeneity).
- **Companion Lab (`L09`):** *CART, Bagging, AdaBoost & Random Kitchen Sinks* — Source: `UCL-MSc-DSML/COMP0081/{Coursework 1/Decision Trees & Ensemble Methods.ipynb,Lecture Notes/Linear-Model-Nonlinear-Features.ipynb}`. Stack: Python (`numpy`, `pandas`, `scipy.io`, `sklearn`, `matplotlib`). Milestones: (1) $O(n\log n)$ `sqsplit` with tie handling → (2) Vectorized tree & bootstrap forest → (3) AdaBoost on 2D spirals (`error==0` guard) → (4) $K=80$ Random Fourier Features vs degree-3 poly. Separate check: `evalforest` beats single `evaltree` variance. **Fixes:** `E-P0-32` (AdaBoost stop & minus sign, `sqsplit` tie-skip, `evalforest`, `onclick_cart`), `E-P1-04`.
- **Editorial Gap Flags:** `[IMAGE-TRAPPED]` 2 inline PNGs (`DSML/COMP0078` OvA C11 & OvO C13 pseudocode); `[STUB ONLY]` `DSML/COMP0081/Coursework 2/` (0 code); `[UNVERIFIED / SKIPPED]` 21 `COMP0081` lecture PDFs.

### Ch. 08 [`M08`] — Unsupervised Learning, Dimensionality Reduction & Network Models
- **Difficulty:** Intermediate → Advanced | **Read:** 4.0 h | **Lab:** 3.0 h
- **Sections:**
  - `08.0` Prerequisite Bridge: Matrix Calculus ($\partial\log|\boldsymbol{\Sigma}|$), Spectral Graph Theory & PGFs
  - `08.1` $K$-Means Coordinate Descent, Lyapunov Proof, $K$-Means++ & Color Quantization
  - `08.2` Multivariate GMMs, Calculus-of-Variations KL Proof, Free-Energy EM & Exact M-Step
  - `08.3` Nonlinear DR: ISOMAP (Dijkstra + Classical MDS), pPCA, GP-LVM & Unified $4\times 3$ Taxonomy
  - `08.4` Network Science: Centralities, PageRank, Laplacian/Matrix-Tree, Fiedler Clustering, ER/WS/BA/Config & SBM
  - `08.5` Semi-Supervised Graph Learning: Harmonic Laplacian Interpolation (LI) vs LKI
  - `08.Q` Worked Q&A + "Watch Out!" Box (anisotropic K-means pathology, label permutation)
- **Companion Lab (`L10`):** *Clustering, Multivariate MoG EM & Laplacian Interpolation* — Source: `mphil-intro-module/clustering_and_em/*`, `UCL-MSc-DSML/COMP0078/Coursework 2/Part 2 - Laplacian Interpolation.ipynb`. Stack: Python (`numpy`, `scipy.linalg`, `PIL`, `matplotlib`). Milestones: (1) Vectorized K-means + RGB compression bit-rate check → (2) Full `np.einsum` MoG EM + monotonic Free Energy check → (3) Symmetrized $k$-NN graph Laplacian `L=D-W`, solve $\mathbf{L}_{UU}\mathbf{v}_U=-\mathbf{L}_{UL}\mathbf{y}_L$ (LI) & `L^+` basis-vector LKI on USPS 1 vs 3. Separate check: $\mathcal{F}^{(t+1)} \ge \mathcal{F}^{(t)} - 10^{-8}$. **Fixes:** `E-P0-07` (`free_energy` normalizer), `E-P0-31` (`k` hardcode, 1-pass GS, `E` vs $\mathbf{e}_i$).
- **Editorial Gap Flags:** `E-P0-13` (`MLMI1/04` $d^2$, `MLMI4/1` $\sigma_{\text{ML}}^2$); `[UNVERIFIED / SKIPPED]` `comp0086` 6 non-lecture PDFs & `comp0137` `MoGCribSheet` dup noted.

---

## Part III — Bayesian Inference & Probabilistic Models (`M09`–`M13`)

### Ch. 09 [`M09`] — Bayesian Decision Theory, Conjugacy & Model Evidence
- **Difficulty:** Intermediate | **Read:** 3.5 h | **Lab:** 2.0 h
- **Sections:**
  - `09.0` Prerequisite Bridge: Gamma/Beta Integrals, Completing the Square & Schur Complement Inverse
  - `09.1` Cox–Jaynes Foundations, Sequential Updating, Base-Rate Fallacy & Decision-Theory Point Estimates ($L_2/L_1/0\text{-}1$)
  - `09.2` Conjugate Families: Beta–Bernoulli, Dirichlet–Multinomial, Normal–Normal, NIG & NIW
  - `09.3` Multivariate Gaussian Identities (Whitening, Marginal, Conditional) & Bayesian Linear Regression Evidence
  - `09.4` Model Comparison & Bayesian Occam's Razor ($3\times 3$ Binary Grid Evidence)
  - `09.Q` Worked Q&A (depth sensor, coin, 4-door Monty Hall, $L_2/L_1$ proofs) + "Watch Out!" Box
- **Companion Lab (`L11`):** *Grid Bayes, Conjugate Updating & Online Bayesian Linear Regression* — Source: `mphil-intro-module/intro_to_inference/*`, `regression_bayesian*.ipynb`, `Maths-for-ML/tutorials/statistics.ipynb` (part 2). Stack: Python (`numpy`, `scipy.stats`, `matplotlib`). Milestones: (1) Truncated exponential grid posterior, sampling & 2D meshgrid predictive → (2) Dirichlet 3-simplex posterior concentration ($n=0..10^5$) → (3) Exact conjugate Bayesian linear regression + streaming $O(1)$ updates & 2D log-contour animation. Separate check: `assert_allclose` streaming vs batch posterior. **Fixes:** `E-P0-06`, `E-P0-08`.
- **Editorial Gap Flags:** `E-P0-19` (`mlphysical/notes/01_introduction.pdf` Schur/Gaussian/whitening errata); `comp0137/01_FittingProbDistribs/prac1_{b,c}` unimplemented NIG stubs (worked example added in §09.2).

### Ch. 10 [`M10`] — Probabilistic Graphical Models, Message Passing & Structured Sequences
- **Difficulty:** Intermediate → Advanced | **Read:** 4.5 h | **Lab:** 3.0 h
- **Sections:**
  - `10.0` Prerequisite Bridge: Conditional Independence, Factor Graphs & Dynamic Programming
  - `10.1` Bayesian Networks (DAGs, d-Separation), Markov Networks (Cliques, Sparse Gaussian Precision) & Ising Model
  - `10.2` Factor Graphs, Sum–Product Belief Propagation & Mean-Field VB / ICM on Ising Denoising
  - `10.3` HMMs: Log-Domain Forward–Backward, Viterbi Decoding, MEMMs & Linear-Chain/General CRFs
  - `10.4` Linear-Gaussian State-Space Models: Exact Kalman Filter, RTS Smoother & Lag-One Covariance (for EM)
  - `10.Q` Worked Q&A + "Watch Out!" Box (log-sum-exp underflow, state vs obs notation swap)
- **Companion Lab (`L12`):** *LGSSM Kalman/RTS Smoother & Viterbi Stereo MRF* — Source: `ucl-machine-learning-msc/comp0086/summative/ssm_kalman.{py,m}` (MATLAB read-only), `comp0137/cs-labs/05_GraphicalModels/` (`functions.py`, `practical5{a,b}.ipynb`). Stack: Python (`numpy`, `scipy`, `matplotlib`). Milestones: (1) Load & transpose `ssm_spins.txt` `(5,1000)` → (2) Run Kalman filter + RTS smoother + lag-one covariance check (symmetrized PSD `V_t^T`) → (3) Implement chain-MRF Viterbi forward DP + backward trace for stereo disparity map. Separate check: smoother log-likelihood & PSD eigenvalues $\ge 0$. **Fixes:** `E-P0-27` (premature `return` inside loop), `E-P2-13` (`ssm_kalman.py` assert/padding/transpose).
- **Editorial Gap Flags:** `E-P0-03` (`comp0168/message-passing-tutorial/*` 6 corrupted HTML files — excluded); `E-P0-19` (`02_evidence.pdf` Eq. 64 duplicate `q_i(x_i=1)`).

### Ch. 11 [`M11`] — Gaussian Processes: Theory, Kernels & Scalable Approximations
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 3.5 h
- **Sections:**
  - `11.0` Prerequisite Bridge: PSD Matrices, Spectral Theorem, Cholesky Factorisation & Bessel $K_\nu$
  - `11.1` Function-Space GPs, Marginal Consistency, Weight-Space Equivalence & Noise-Free/Noisy Predictive
  - `11.2` Kernel Zoo (SE/RBF, ARD, Matérn 3/2 & 5/2, RQ, Periodic, Linear, White) & Sum/Product Closure
  - `11.3` Type-II ML Log Marginal Likelihood (3-Term Cholesky Decomposition, Jitter & Triangular Solves)
  - `11.4` Sparse Approximate GPs: Inducing Points $Z\in\mathbb{R}^{M\times D}$, Nyström & Titsias (2009) ELBO ($\mathcal{O}(NM^2)$)
  - `11.5` Infinite-Width Neural Networks: NN-GP Kernel & Empirical NTK Bridge (`comp0171` + `week-9-gp`)
  - `11.Q` Worked Q&A (10 `mlphysical` GP conceptual questions) + "Watch Out!" Box (`predict` vs `predict_noiseless`)
- **Companion Lab (`L13`):** *Modernized `GPyTorch` GP Regression, Cholesky LML & NTK* — Source: `4f13-courseworks/2627/cw1/{coursework1.ipynb,gp.py}`, `mlphysical/{assessment/gaussianprocess-notebook,_notebooks/02-02-practical-gaussian-processes}.ipynb`, `comp0171/7. GPs and NNs.ipynb`. Stack: **Modernized** Python (`torch`, `gpytorch`, `jax`, `numpy`, `scipy`, `matplotlib`; replaces `GPy`). Milestones: (1) Exact GP from scratch via Cholesky (`slogdet`, `solve_triangular`, jitter) & verify `jax.grad` w/ `jnp` distances → (2) Composite `Periodic×SE` & `SE-ARD+SE-ARD` multi-start L-BFGS/`Adam` on `cw1a.mat`/`cw1e.mat` + 3-term LML bar chart → (3) `GPyTorch` `ExactGP` + inducing-point `VariationalGP` → (4) Width-scaled empirical NN-GP & NTK. Separate check: `var_y = var_f + sigma_n^2` without double-counting! **Fixes:** `E-P0-10`, `E-P0-19`, `E-P0-20`, `E-P0-29` (NTK avg-before-outer bug, $1/\sqrt{H}$), `E-P1-01`.
- **Editorial Gap Flags:** `[IMAGE-TRAPPED]` `MLMI/4F13/02` `image2_01`–`2_18` GP formulas (cross-verified via `mlphysical` rendered PDFs); `[PARTIAL OCR]` `comp0171/week-9-gaussian-process-notes.pdf` (10 pp).

### Ch. 12 [`M12`] — Approximate Inference: Laplace, Variational Bayes & Expectation Propagation
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 3.0 h
- **Sections:**
  - `12.0` Prerequisite Bridge: Hessian Approximations, Forward vs Reverse KL & Truncated Normal Moments
  - `12.1` Laplace Approximation (1D Cauchy, MVN Logistic Regression, Model Evidence & Scaled-Probit Predictive)
  - `12.2` Variational Inference (ELBO, Mean-Field, Score-Function/REINFORCE vs Reparameterization, Discrete Latents)
  - `12.3` Expectation Propagation (TrueSkill Natural Params, Inverse Mills Ratio Moment Matching)
  - `12.4` Bayesian Deep Learning: Bayes by Backprop, Deep Ensembles, Temperature Scaling, ECE & Total-Variance UQ
  - `12.Q` Worked Q&A (past-paper style: base-rate, autodiff grads, UQ decomposition) + "Watch Out!" Box
- **Companion Lab (`L14`):** *Laplace Bayesian Classifier & BNN Uncertainty Decomposition* — Source: `mphil-intro-module/classification/classification_bayesian.ipynb`, `comp0171/coursework-1/(Part 2) Bayesian classifiers.ipynb`, `comp0171/coursework-2/(Part 1) Uncertainty quantification.ipynb`. Stack: Python (`torch`, `numpy`, `scipy.stats`, `matplotlib`). Milestones: (1) Fixed MAP + inverted Hessian covariance `Sigma_Lap` on synthetic 2D + scaled-probit bands → (2) Linear/quadratic/cubic Bayesian logistic Laplace log-evidence comparison → (3) Cyclic cosine SGLD sampling *both* weights and biases on `two_moons.pt` → (4) Reliability diagram, ECE & Total/Epistemic/Aleatoric variance split. Separate check: `torch.logdet` on tensor; monotonic epistemic growth OOD. **Fixes:** `E-P0-05`, `E-P0-29` (`torch.logdet(np.ndarray)`, frozen biases, missing `net[4].bias`).
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `comp0171` W3–5/8–10 exercise NBs absent; `data.pt`/`two_moons.pt` skipped binaries (include synthetic fallback generator).

### Ch. 13 [`M13`] — Monte Carlo, MCMC, Infinite-Dimensional Samplers & Sequential Filtering
- **Difficulty:** Advanced → Research | **Read:** 4.5 h | **Lab:** 3.5 h
- **Sections:**
  - `13.0` Prerequisite Bridge: Detailed Balance, Hilbert Trace-Class Operators, SDEs & Fokker–Planck
  - `13.1` MC CLT Proof, Optimal IS, SNIS Asymptotic Variance & Control Variates
  - `13.2` Finite/Continuous MH, Gibbs (Bivariate & Albert–Chib Probit), Collapsed Gibbs (LDA) & Seven Scientists
  - `13.3` Infinite-Dimensional Measures: Kakutani Dichotomy, Cameron–Martin Space, Hilbert Bayes & **pCN vs GRW**
  - `13.4` Langevin MCMC (**ULA** Bias vs **MALA**, $W_2$ Convergence) & **Parallel Tempering**
  - `13.5` Continuous-Time Linear SDE Discretisation, OU Process, EKF, PED & Particle Filter ($O(T)$ Variance Bound, Fisher's Identity)
  - `13.Q` Worked Q&A + "Watch Out!" Box (asymmetric Hastings ratio, missing `exp()`, `NA`/mesh collapse)
- **Companion Lab (`L15`):** *MCMC, pCN, MALA, Parallel Tempering & Hierarchical MH* — Source: `4M24/Lecture_{01,02,05,06_gibbs,06_probit,10,11,12,14}.ipynb`, `comp0171/{2. Bent-Coins-Demo,CW1 Part 1 Seven scientists}.ipynb`. Stack: Python (`numpy`, `scipy.stats`, `torch`, `matplotlib`). Milestones: (1) Rare-event IS & SNIS log-sum-exp → (2) Fixed Seven Scientists MH (symmetric + LogNormal Hastings ratio) → (3) Fixed Albert–Chib probit Gibbs → (4) Kakutani $d\nu/d\mu$ & pCN vs GRW mesh-refinement sweep ($d=10,40,160$) → (5) ULA bias vs MALA & Parallel Tempering swap schedule. Separate check: stationary variance matches analytic formula; pCN acceptance stays constant with $d$. **Fixes:** `E-P0-16`, `E-P0-17`, `E-P0-18`, `E-P0-29` (`0.15` vs `0.1`, Hastings ratio), `E-P1-04`.
- **Companion Lab (`L16`):** *Collapsed Gibbs LDA Topic Model (Full Rewrite)* — Source: `ucl-machine-learning-msc/comp0086/summative/gibbs_sampler.py` + `binarydigits.txt`/`geyser.txt`. Stack: Python (`numpy`, `scipy.special`, `matplotlib`). Milestones: (1) Synthetic toy corpus generator (replacing missing `./toyexample.data`) → (2) Blocked Gibbs LDA with seeded RNG → (3) Collapsed Gibbs LDA with correct `gammaln` log-likelihood (`K*alpha`, `W*beta`, signs) → (4) Optional `war_and_peace.txt` MCMC cipher bonus. Separate check: posterior predictive perplexity drops & log-joint is exact vs brute-force small corpus. **Fixes:** `E-P0-25` (all 9 bugs).
- **Editorial Gap Flags:** `E-P0-14` (`4F7_inference` PED, `4M24.tex` Fokker–Planck sign); `4M24` L4/9/13 confirmed absent.

---

## Part IV — Deep Learning, CV & NLP (`M14`–`M19`)

### Ch. 14 [`M14`] — Deep Neural Networks, Autodiff, Optimization & Architectures
- **Difficulty:** Intermediate | **Read:** 4.0 h | **Lab:** 4.0 h
- **Sections:**
  - `14.0` Prerequisite Bridge: Tensor Jacobians, Chain Rule & Variance of Independent Sums
  - `14.1` From Perceptron to Deep MLP: UAT, 3D XOR Geometry, Activations, Loss Surfaces & Vanishing Gradients
  - `14.2` Algorithmic Differentiation: Forward-Mode Dual Numbers, Reverse-Mode **VJPs** & Matrix Backprop
  - `14.3` Training Dynamics: Xavier/He Init, BatchNorm vs LayerNorm, Dropout, QuickProp/LM, ResNet, Lottery Ticket & **MoE**
  - `14.4` Random-Feature ELMs, Differentiable Order Selection, MixUp & Metric Meta-Learning (Prototypical Networks)
  - `14.Q` Worked Q&A + "Watch Out!" Box (LayerNorm vs BatchNorm, weight decay on gating logits)
- **Companion Lab (`L17`):** *From-Scratch Backprop, Modular NumPy MLP & PyTorch Verification* — Source: `Maths-for-ML/tutorials/backprop.ipynb`, `comp0137/cs-labs/08_NeuralNets/`, `dl_for_computer_vision/lecture_notes_0.ipynb`. Stack: Python (`numpy`, `torch`, `matplotlib`). Milestones: (1) 4-hidden `tanh` batched backprop matched to `autograd` via `torch.testing.assert_close` → (2) Fixed modular NumPy layers (`Affine` He/LeCun, `ReLU`, `Sigmoid`, `CrossEntropySoftmax` w/ `1/B` & upstream `dLdy`) → (3) 20-layer vanishing-grad demo ($\sigma$ vs ReLU). Separate check: finite-diff gradient check `<1e-6`. **Fixes:** `E-P0-22`, `E-P0-27` (`sigmoid(dLdy)` bug, `tests.py`), `E-P1-06` (`forward` vs `__call__`).
- **Companion Lab (`L18`):** *Order-Selection Mixture, Conv-ELM & Prototypical Networks* — Source: `comp0197/{task1,task2}/*`, `comp0168/prototypical-network-tutorial.ipynb`. Stack: Python (`torch`, `torchvision`, `numpy`, `sklearn`). Milestones: (1) `SingleOrderChooser` (no weight decay on `theta`, `sqrt(x+1e-8)`) → (2) Conv-ELM + MixUp + 3-model ensemble with proper **val split** (no CIFAR test leakage!) → (3) Fixed Prototypical Net & `MetaLogisticRegression` (raw logits, query-only eval). Separate check: zero test-set tuning; query accuracy > random. **Fixes:** `E-P0-28`, `E-P0-30`.
- **Editorial Gap Flags:** `E-P0-01` (`dl_for_computer_vision/api_key.txt` security — Azure Vision demo **removed**); `E-P0-14` (`4F10.tex` Newton $\frac{1}{2}$).

### Ch. 15 [`M15`] — Deep Generative Models: VAEs, EBMs, Score Matching, GANs & Flows
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 2.5 h
- **Sections:**
  - `15.0` Prerequisite Bridge: Matrix Trace, Integration by Parts & Jacobian Change of Variables
  - `15.1` Probabilistic PCA, Amortized Gaussian VAEs, Reparameterization Trick & Semi-Supervised M2 VAE
  - `15.2` Energy-Based Models (EBMs), Contrastive Divergence (CD-$k$) & Langevin Generative Sampling
  - `15.3` Score-Based Models: Fisher Divergence, **Hyvärinen Score Matching** & **Sliced Score Matching**
  - `15.4` Likelihood-Free & Exact-Density Alternatives: Wake–Sleep / RWS, GANs & Normalizing Flows
  - `15.Q` Worked Q&A + "Watch Out!" Box (double-sigmoid Bernoulli likelihood, ignored `kld_weight`)
- **Companion Lab (`L19`):** *Convolutional VAE on Binarized MNIST* — Source: `comp0171/coursework-2/(Part 2) Variational auto-encoder.ipynb`, `dl_for_computer_vision/vae.py`. Stack: Python (`torch`, `torchvision`, `numpy`, `matplotlib`). Milestones: (1) Encoder/Decoder `Conv2d`/`ConvTranspose2d` (`D_z=10`, `<10k` params/net, shape trace) → (2) Reparameterized `q.rsample()` single-sample ELBO w/ `Bernoulli(logits=...)` & active `kld_weight` → (3) 2D SVD/spiral latent traversal & reconstruction grid. Separate check: ELBO improves monotonically; param budget `<10k`. **Fixes:** `E-P0-22` (`kld_weight`), `E-P0-29` (missing `ReLU`, `logits=`, `plt.show()`).
- **Editorial Gap Flags:** `E-P0-14` (`4M24.tex` EBM double-negation); `[IMAGE-TRAPPED]` `dl_for_computer_vision` `transposed_convolution.png`.

### Ch. 16 [`M16`] — Classical & Projective Computer Vision
- **Difficulty:** Intermediate → Advanced | **Read:** 4.0 h | **Lab:** 4.0 h
- **Sections:**
  - `16.0` Prerequisite Bridge: Homogeneous $\mathbb{P}^2/\mathbb{P}^3$, Skew-Symmetric Cross Products & $SO(3)$ Procrustes
  - `16.1` Local Features: Canny/LoG, Harris Structure Tensor (Rayleigh Quotient), Scale Space/DoG & SIFT
  - `16.2` Pinhole Camera ($\mathbf{K}[\mathbf{R}|\mathbf{t}]$), Conic Projection, Planar Homographies, DLT, QR & RANSAC Mosaicing
  - `16.3` Epipolar Geometry: Essential ($\mathbf{E}$) & Fundamental ($\mathbf{F}$) 8-Point, Metric SVD Reconstruction, Cheirality & Bundle Adjustment
  - `16.4` Generative RGB Segmentation (MoG) & Sequential Monte Carlo Tracking (Condensation Particle Filter)
  - `16.Q` Worked Q&A + "Watch Out!" Box (`det(R)<0` last-column reflection flip, `interp2d` removal)
- **Companion Lab (`L20`):** *RGB MoG Apple Segmentation & ROC/AUC* — Source: `comp0137/cs-labs/02_PracticalMixGauss/` & `coursework-1/practicalMixGauss_Apples.ipynb`. Stack: Python (`numpy`, `scipy`, `cv2`, `matplotlib`). Milestones: (1) Skin RGB Gaussian Bayes classifier → (2) Multi-component (`K>=3`) MoG EM foreground/background apple segmentation → (3) Sorted-FPR ROC curve & `np.trapezoid` AUC. Separate check: `0.0 <= AUC <= 1.0`, normalized weight convergence. **Fixes:** `E-P0-27` (EM norm, `np.trapz` negative/removed), `E-P1-04`.
- **Companion Lab (`L21`):** *DLT Homographies, Panorama, Planar AR Pose & Condensation Tracking* — Source: `comp0137/cs-labs/{06_Homographies,07_Condensation}` & `coursework-2/*`. Stack: Python (`numpy`, `scipy.interpolate.RegularGridInterpolator`, `cv2`, `matplotlib`). Milestones: (1) SVD nullspace DLT $\mathbf{H}$ + 3-image backward-warped panorama → (2) `estimatePlanePose` with `R[:, -1] *= -1` + 3D cube projection → (3) 4D constant-velocity Condensation particle filter + 4-corner planar AR tracking (151 frames). Separate check: `det(R) == +1`, `R.T@R ≈ I`. **Fixes:** `E-P0-27` (`R[:,-2]`, double-pad), `E-P1-05` (`interp2d`).
- **Editorial Gap Flags:** `E-P0-13` (`4F12/02` Harris `(tr A)^2`); `[IMAGE-TRAPPED]` `comp0137` Deck `07` (1 `.emf`).

### Ch. 17 [`M17`] — Deep Computer Vision, Self-Supervised & Multimodal Vision
- **Difficulty:** Intermediate → Advanced | **Read:** 4.0 h | **Lab:** 3.5 h
- **Sections:**
  - `17.0` Prerequisite Bridge: `im2col` GEMM, Transposed Conv Arithmetic, IoU & Metric Triplet Geometry
  - `17.1` CNNs, ResNet, FCN-ResNet50, Grad-CAM Salience, YOLO Detection & FaceNet Semi-Hard Triplet Loss
  - `17.2` 2D Fourier INRs, Vision Transformers (`[CLS]` Attention), OpenCLIP & DINOv2 ($\mathcal{L}_{\text{DINO}}, \mathcal{L}_{\text{iBOT}}$)
  - `17.3` Transfer Learning on Imbalanced Data & Semi-Supervised Patch-Rotation Pretraining (Oxford-IIIT Pet)
  - `17.Q` Worked Q&A + "Watch Out!" Box (`metric > 0 & ...` precedence, all-ones padded mask)
- **Companion Lab (`L22`):** *Modern Visual DL Demos (`CNN → Grad-CAM → FaceNet → ViT → CLIP → DINOv2`)* — Source: `dl_for_computer_vision/{lecture_notes_1,lecture_notes_2}.ipynb` + `.py` modules, `comp0137/cs-labs/09_CNN/`. Stack: Python (`torch`, `torchvision>=0.19`, `open_clip`, `ultralytics`, `skimage`, `matplotlib`). Milestones: (1) `im2col` conv check & ResNet-50 Grad-CAM → (2) Fixed semi-hard triplet FaceNet → (3) ViT CIFAR-10/EMNIST patch attention → (4) Zero-shot OpenCLIP & DINOv2 PCA foreground correspondence → (5) CCT20 `ResNet18(weights=...)` transfer learning (relative paths, safe collation). Separate check: `decode_image` version gate; valid triplet count `>0`. **Fixes:** `E-P0-22` (`facenet` `&`, `resnet` `np.stack`, AvgPool, CLIP claim), `E-P0-27` (Windows paths, `pretrained=True`), `E-P2-07`.
- **Companion Lab (`L23`):** *SSL Patch-Rotation U-Net & Semi-Supervised Segmentation* — Source: `UCL-MSc-DSML/COMP0197/{Coursework/Task 2,Task 3,Group Project}/*`. Stack: Python (`torch`, `torchvision`, `segmentation_models_pytorch`, `PIL`, `sklearn`). Milestones: (1) ResNet-50 MixUp with **distinct** `Beta(0.4,0.4)` vs `Uniform(0,1)` → (2) Aspect-preserving padding + 4th-channel mask (`zeros_like` padded region!) → (3) 4-rotation `{0,90,180,270}` SSL U-Net pretraining → (4) Downstream 3-class trimap segmentation (`ignore_index`) & multi-task head. Separate check: `test_mask` zeroes match pad region; `eval()`/`no_grad()`. **Fixes:** `E-P0-34` (`Beta(1,1)` flaw, `test_mask`, `Masked Modeling` swap, 256/512 crash, `high=3`, `jinplt`, `eval()`/`no_grad()`), `E-P1-05` (`Image.ANTIALIAS`).
- **Editorial Gap Flags:** `[IMAGE-TRAPPED]` **`comp0137` decks `21` (6), `22` (26), `23` (13), `24` (13), `25` (8) = 66 `.emf`/`.wmf` formulas** + `dl_for_computer_vision` `im2col.svg`/`conv_mult.svg`/`mhsa_lookahead.svg`/`triplet_loss.png`/`dino_loss.png`/`ibot_loss.png`.

### Ch. 18 [`M18`] — Sequence Models, Transformers, Statistical NLP & Information Retrieval
- **Difficulty:** Intermediate → Advanced | **Read:** 4.5 h | **Lab:** 4.0 h
- **Sections:**
  - `18.0` Prerequisite Bridge: BPTT, Scaled Dot-Product Attention & Dirichlet–Multinomial Smoothing
  - `18.1` Classical IR: Zipf's Law, Positional Inverted Index, TF-IDF Cosine, Okapi BM25 & Query Likelihood LMs
  - `18.2` Sentiment Analysis: Lexicon, Smoothed Multinomial NB, $n$-grams/POS, SVM, Doc2Vec & Exact Sign Test
  - `18.3` RNN/GRU/LSTM, Attention, Stacked **Transformer**, Causal GPT, Top-K/Top-P/Beam Search & OCR VLM
  - `18.4` Statistical & Neural Machine Translation: IBM 1/2/4 EM, BLEU/METEOR/HyTER, Bahdanau/Luong & `QuantHaLL` Hallucination Eval
  - `18.Q` Worked Q&A + "Watch Out!" Box (BM25 double-counting, LSTM gate swap, double-slicing target shift)
- **Companion Lab (`L24`):** *IR Search Engine (BM25 + Dirichlet QL) & MLMI13 Sentiment Practical* — Source: `UCL-MSc-DSML/COMP0084/Coursework 1/task{1..4}.py`, `MLMI13/*`. Stack: Python (`numpy`, `pandas`, `nltk`, `sklearn`, `gensim`, `scipy.special`, `decimal`). Milestones: (1) Regex tokenizer preserving words + positional index → (2) Fixed unique-term BM25 & OOV-safe Dirichlet QL → (3) MLMI13 Q0–Q8: Lexicon, NB + add-1, 10-fold CV, stemming, **fixed** bigram/trigram `SVMText`, Doc2Vec + Sign Test. Separate check: `p_value` matches exact binomial; zero `-inf` collapse on OOV query. **Fixes:** `E-P0-23` (`append(term)`→`bigram`/`trigram`, `Lexicon` docstring order), `E-P0-32` (`isalpha()`, BM25, Dirichlet OOV).
- **Companion Lab (`L25`):** *Stacked Transformer, Causal GPT & Postcode OCR VLM* — Source: `dl_for_computer_vision/{lecture_notes_2.ipynb,rnn.py,transformers_model.py}`. Stack: Python (`torch`, `numpy`, `matplotlib`). Milestones: (1) Elman RNN char LM & LSTM gate impl (missing upstream) → (2) Fixed 6-layer **sequentially reassigned** `TransformerBlock` stack → (3) Causal GPT on $K=128$ EMNIST patches + temp/Top-K/Top-P/Beam → (4) Single-slice `[:,:-1]` postcode OCR VLM. Separate check: postcode max accuracy reaches `100%` (not capped at `87.5%`). **Fixes:** `E-P0-21` (encoder loop, double slice, `GridPosition`, `start_token`), `E-P0-22` (LSTM gates, LayerNorm formula).
- **Editorial Gap Flags:** **`[UNVERIFIED / SKIPPED]` `ucl-machine-learning-msc/comp0087/lecture-notes-official/week1-nlp-basics.pdf` (47 pp scanned, 0 chars)**; `[STUB ONLY]` `DSML/COMP0084/Coursework 2/` (1B README); `[UNVERIFIED / SKIPPED]` 13 `COMP0084` PDFs & 4,005 `MLMI13` corpus files.

### Ch. 19 [`M19`] — Speech Processing, Weighted Automata & Multimodal Sequence Applications
- **Difficulty:** Advanced | **Read:** 3.5 h | **Lab:** 3.5 h
- **Sections:**
  - `19.0` Prerequisite Bridge: Toeplitz Recursion, Semiring Algebra & 16 kHz Audio Framing
  - `19.1` Speech Signal Processing (LPC/Yule–Walker/Levinson–Durbin, MFCC/PLP) & HMM ASR Token Passing
  - `19.2` Weighted Finite-State Transducers: Semirings, Composition ($A\circ B\circ S\circ C\circ L\circ G$), **Expectation Semiring** & MBR Training
  - `19.3` Multimodal Sequence Fusion: Cross-Attention & Statistical Pooling (Speech Emotion & Financial Time Series)
  - `19.Q` Worked Q&A + "Watch Out!" Box (audio sr mismatch, test-MCC cherry-picking, dead `mha_tv`)
- **Companion Lab (`L26`):** *Multimodal Fusion Lab (IEMOCAP SER & StockNet)* — Source: `UCL-MSc-DSML/COMP0087/*`, `COMP0162/*`. Stack: Python (`torch`, `transformers`, `librosa`, `mplfinance`, `sklearn`). Milestones: (1) Deterministic ID-aligned 16 kHz Wav2Vec 2.0 + RoBERTa feature extractor → (2) Fixed `SSE_Cross` (real `mha_tv` + `<CLS>` option) & Statistical Pooling w/ 5-fold CV (WA/UWA/WF1/UWF1) → (3) StockNet multimodal Transformer w/ **val-only** early stopping & test-once MCC. Separate check: `mha_tv` gradient non-zero; train-only normalization. **Fixes:** `E-P0-33` (sr 22050/16000, `os.listdir`, 768→1024, WA/UWA, test-MCC leak, dead `mha_tv`, early-stop bug), `E-P2-11`. *(Quantitative finance capstone moved to **Appendix A [`A01` / `LA1`]**.)*
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `COMP0087` 18 PDFs & `COMP0162` 6 PDFs.

---

## Part V — Sequential Decision Making, RL & Causal Inference (`M20`–`M22`)

### Ch. 20 [`M20`] — Optimal Control, LQR/$\mathcal{H}_2$/$\mathcal{H}_\infty$, LMIs & Model Predictive Control
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 0 h
- **Sections:**
  - `20.0` Prerequisite Bridge: Cayley–Hamilton, Laplace/Parseval & Hardy $\mathcal{H}_2/\mathcal{H}_\infty$ Norms
  - `20.1` Linearisation, $e^{At}$, Controllability/Observability Gramians, Luenberger & Separation Principle
  - `20.2` Discrete DP, Continuous **HJB PDE**, Differential Riccati, CARE/DARE & Block Quadratic Lemma
  - `20.3` $\mathcal{H}_2$ & $\mathcal{H}_\infty$ Control: LFTs, Dual Plants, Bounded Real Lemma & $3\times 3$ Synthesis **LMIs**
  - `20.4` Dense & Sparse Constrained **MPC**, Invariant Admissible Sets & Discrete Lyapunov Stability
  - `20.Q` Worked Q&A + "Watch Out!" Box (Schur congruence $Y=X^{-1}$, CARE vs Lyapunov transpose)
- **Companion Lab:** *No companion lab — theory/worked Q&A only* (`Part-IIA-Notes/3F2` & `IIB-Notes/4F3` contain zero executable code; optional Python `scipy.linalg.solve_continuous_are` check embedded in Q&A only).
- **Editorial Gap Flags:** `E-P0-12` (`3F2` L12 left-null space), `E-P0-15` (`4F3` $AL$ vs $A^\top L$, `F^F` vs $F^\top F$, unincluded proof ref).

### Ch. 21 [`M21`] — Reinforcement Learning & Neurocomputational Decision Making
- **Difficulty:** Intermediate → Advanced | **Read:** 4.0 h | **Lab:** 2.0 h
- **Sections:**
  - `21.0` Prerequisite Bridge: Geometric Series, Conditional Expectations & Euler–Maruyama SDEs
  - `21.1` MDPs, Bellman Expectation & Optimality Equations, Policy/Value Iteration & GPI
  - `21.2` Model-Free RL: Monte Carlo, TD(0), SARSA, Q-Learning, Expected SARSA, Dyna-Q & Prioritised Sweeping
  - `21.3` Deep RL Overview: DQN (Replay Buffer, Target Network) & Continuous-Action Actor–Critic (`4F3`)
  - `21.4` Computational Neuroscience Bridge: Marr's Levels, Rescorla–Wagner, Dopamine TD RPE, Hodgkin–Huxley, SDT/ROC & Drift-Diffusion SDE (`3G3`, `4G3`)
  - `21.Q` Worked Q&A + "Watch Out!" Box (*in vivo* vs *in vitro*, off-policy bootstrap bias)
- **Companion Lab (`L27`):** *Tabular RL & Continuous Control (`gymnasium` Mountain Car)* — Source: `mlphysical/_notebooks/06-02-multifidelity.ipynb` (Mountain Car section), `MLMI/MLMI7` (algorithm specs). Stack: **Modernized** Python (`gymnasium`, `numpy`, `matplotlib`; replaces `gym`). Milestones: (1) Gridworld PI/VI/SARSA/Q-learning sanity check matching `MLMI7` pseudocode → (2) `MountainCarContinuous-v0` in `gymnasium` comparing random vs heuristic policy rollout (`terminated, truncated` API). Separate check: Bellman residual `<1e-6`. *(Emulator BO comparison completes in `L30`.)* **Fixes:** `E-P1-02` (`gym`→`gymnasium`), `E-P0-20` (stale model).
- **Editorial Gap Flags:** `[IMAGE-TRAPPED]` `MLMI/MLMI7` `image03`–`12` hold algorithm pseudocode; `E-P0-12` (`3G3` *in vivo*/*in vitro* swap).

### Ch. 22 [`M22`] — Game Theory, Multi-Agent Equilibria & Causal Inference
- **Difficulty:** Intermediate → Advanced | **Read:** 3.5 h | **Lab:** 4.0 h
- **Sections:**
  - `22.0` Prerequisite Bridge: First-Order Conditions, Discrete Markov Chains & Linear Programming
  - `22.1` Normal-Form Games, Mixed NE, Cournot/Stackelberg Duopoly & Best-Response Dynamics
  - `22.2` Repeated Games & Markovian IPD ($P_0(I-\delta P)^{-1}r_i$, Grim Trigger, Limited Punishment, Tit-for-Tat)
  - `22.3` Zero-Sum Minimax LP, Support/Vertex Enumeration & **Lemke–Howson** Complementary Pivoting
  - `22.4` Causal Inference Foundations: Regression vs Causation, Simpson's & Berkson's Paradoxes, Confounders vs Mediators & ATE (`07-01-causal-inference.pdf`, `rap_wearables`)
  - `22.Q` Worked Q&A + "Watch Out!" Box (payoff row typos, unnormalized polyhedron vertices, collider bias)
- **Companion Lab (`L28`):** *Equilibrium Computation & Lemke–Howson Lab* — Source: `ucl-machine-learning-msc/comp0124/computer-practicals/MAAI-lab{1..4}*.ipynb`. Stack: Python (`numpy`, `scipy.optimize.linprog`, `nashpy`, `pandas`, `seaborn`, `matplotlib`). Milestones: (1) Cournot/Stackelberg & 3D saddle plot (`meshgrid` indexing fixed) → (2) IPD analytical return vs 300 MC rollouts (`k=0..10`) → (3) Zero-sum minimax LP via `scipy.optimize.linprog` → (4) Fixed Lemke–Howson DFS (non-mutating `basis_indices`) + probability normalization. Separate check: verify `x @ A @ y` indifference conditions & `sum(x)==sum(y)==1`. **Fixes:** `E-P0-26` (5× `np.float`, DFS mutation, payoff table, `14/5`, unnormalized output, `range(0,11)`).
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `comp0124` 7 PDFs; `[IMAGE-TRAPPED]` `MAAI-lab2` C14 base64 PNG trajectory.

---

## Part VI — Physical & Scientific ML (`M23`–`M24`)

### Ch. 23 [`M23`] — Bayesian Optimization, Active Experimental Design & Probabilistic Numerics
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 4.0 h
- **Sections:**
  - `23.0` Prerequisite Bridge: Truncated Normal Expectations, Matérn Kernels & Linear Functionals of GPs
  - `23.1` Sequential Black-Box BO: Thompson Sampling, UCB, PI, **Expected Improvement** & Simple Regret
  - `23.2` Compound-Kernel BO, Active Experimental Design (LHS, **Uncertainty Sampling**, **IVR**) & **BALD** Active Learning
  - `23.3` Probabilistic Numerics: Aleatoric/Epistemic/Computational Uncertainty & **Bayesian Quadrature** (Bayes–Hermite)
  - `23.Q` Worked Q&A (9 `mlphysical` BO conceptual questions) + "Watch Out!" Box (var vs std in EI, removing evaluated $x'$)
- **Companion Lab (`L29`):** *Modernized `BoTorch`/`GPyTorch` BayesOpt, Active ED & Bayesian Quadrature* — Source: `mlphysical/{assessment/bayesopt-notebook,_notebooks/01-practical-one,_notebooks/05-02-emukit-and-experimental-design}.ipynb`, `comp0168/bayesian-optimization-tutorial.ipynb`. Stack: **Modernized** Python (`torch`, `gpytorch`, `botorch`, `scipy.stats.qmc`, `matplotlib`; replaces `GPy`/`GPyOpt`/`emukit`/`pyDOE`). Milestones: (1) Exact closed-form EI & TS on 1D Forrester & 2D Rosenbrock (`var==0` safe) → (2) Regret vs init size/noise/lengthscale sweep → (3) `scipy.stats.qmc.LatinHypercube` + Branin UQ (`P(f>200)`) → (4) US vs IVR active ED → (5) 1D Bayesian Quadrature on $\int_{-3}^3 e^{-\sin^2(3x)-x^2}dx$. Separate check: EI matches finite-sample MC $\mathbb{E}[\max(0,f_*-f)]$. **Fixes:** `E-P0-19`, `E-P0-20`, `E-P0-28`, `E-P1-01`.
- **Editorial Gap Flags:** `[PARTIAL OCR]` `comp0171/week-9-active-learning.pdf` (8 pp); `mlphysical/_lectures/05-01-probabilistic-numerics.html` hidden inside HTML comment (`E-P2-12`).

### Ch. 24 [`M24`] — Scientific Simulation, Emulation, Sensitivity Analysis, Multi-Fidelity GPs & Bioinformatics
- **Difficulty:** Advanced → Research | **Read:** 5.0 h | **Lab:** 4.0 h
- **Sections:**
  - `24.0` Prerequisite Bridge: Coupled ODEs/RK45, Law of Total Variance & $L^2$ Orthogonality
  - `24.1` Multi-Scale Simulation, ABC, Spherical GP (CMB $C_\ell$) & 6-Compartment **SEIR ODE** Emulation (`Dormand–Prince`)
  - `24.2` Global Variance-Based Sensitivity Analysis: **Hoeffding–Sobol ANOVA** ($S_i, S_{T_i}$), Ishigami & TTI Explorer
  - `24.3` Multi-Fidelity GPs (**Kennedy–O'Hagan** Linear, **Perdikaris** Nonlinear, Ice-Sheet Continuous ED) & **Deep GPs**
  - `24.4` Case Studies: ML Multiverse BED, Secondmind Motor Calibration & **Bioinformatics** (NW/SW DP, Profile HMMs, SICE/PSICOV, AlphaFold2 Evoformer)
  - `24.Q` Worked Q&A + "Watch Out!" Box (Ishigami centering, $S_{T_i}$ subscript, CMB $3{,}000\text{ K}$)
- **Companion Lab (`L30`):** *SEIR Emulation, Sobol Sensitivity & Multi-Fidelity `BoTorch` / `gymnasium`* — Source: `mlphysical/_notebooks/{03-01-simulation,03-02-emulation,06-01-sensitivity-analysis,06-02-multifidelity}.ipynb`. Stack: **Modernized** Python (`torch`, `gpytorch`, `botorch`, `scipy.integrate`, `gymnasium`, `camb`, `healpy`, `matplotlib`; replaces `GPy`/`emukit`/`deepgp`/`gym`). Milestones: (1) `solve_ivp('RK45')` 6-compartment SEIR + GP emulator → (2) Analytic vs MC vs GP-emulated Ishigami Sobol indices ($S_i, S_{T_i}$) + 4D Catapult → (3) Linear KO multi-fidelity GP on Forrester → (4) Dynamics-emulated `MountainCarContinuous-v0` BO using **fresh** emulator model! Separate check: $\sum S_i \le 1$, exact Ishigami match, fresh model ID assertion. **Fixes:** `E-P0-20` (stale `model_emukit`, `ells=0`, `IPython.html.widgets`), `E-P1-01`, `E-P1-02`.
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `comp0082` 16 non-lecture PDFs & `mlphysical` Beamer visual slides/294 imgs; `2022-11-17_ice-sheet.pptx` OMML equations verified.

---

## Part VII — Medical Image Analysis & Healthcare Data Science (`M25`–`M28`)

### Ch. 25 [`M25`] — Medical Imaging Physics, Classical Computing & Geometric Modeling
- **Difficulty:** Intermediate | **Read:** 3.5 h | **Lab:** 4.5 h
- **Sections:**
  - `25.0` **Medical Imaging Physics & Formats Bridge:** CT HU/Windowing, T1/T2/Cine-MR, US, X-Ray DRR, NIfTI/NRRD/GIPL, `RAS` vs `(z,y,x)`
  - `25.1` Python Scientific Hygiene Refresher (IEEE 754, Views vs Copies, `clinician_*.txt`, `IXI.xls` metadata)
  - `25.2` 2D Spatial/Edge/FFT Filtering & Separable 3D Gaussian Smoothing (`SimpleITK` Metadata Preservation)
  - `25.3` Cone-Beam MIP/DRR Raycasting, Marching Cubes STL Export & 3D SlicerJupyter Interop
  - `25.4` 2D Homogeneous Transforms & Pull-Back Resampling (MNI152 MRI), Rigid 3D **SVD ICP** & Prostate **Gram-PCA SSM**
  - `25.Q` Worked Q&A + "Watch Out!" Box (`uint8` wrap-around, `GetSpacing()` axis order, $VU^\top$ Kabsch reflection check)
- **Companion Lab (`L31`):** *Medical Filtering, MIP/DRR & Marching Cubes AR Meshes* — Source: `MPHY0030/tutorials/{image_filtering,image_filtering_3d,maximum_intensity_projection,augmented_reality}/`. Stack: Python (`numpy`, `scipy`, `SimpleITK`, `skimage`, `numpy-stl`, `matplotlib`). Milestones: (1) Signed `float32` Sobel/LoG/Laplacian + non-square FFT → (2) Separable 3D Gaussian preserving `CopyInformation` → (3) `float32` cone-beam MIP DRR (`mm` units) → (4) Anisotropy-corrected `(sz,sy,sx)` Marching Cubes `.stl` export. Separate check: `det` & spacing round-trip check; zero modulo-256 wrap. **Fixes:** `E-P0-36`, `E-P0-37`, `E-P2-13`.
- **Companion Lab (`L32`):** *2D Spatial Transforms, Rigid 3D ICP & Prostate SMM Fusion* — Source: `MPHY0030/tutorials/{legacy/spatial_transformations,iterative_closest_point,statistical_motion_model}/`. Stack: Python (`numpy`, `scipy`, `nibabel`, `matplotlib`). Milestones: (1) MNI152 `interpn(..., 'splinef2d')` rigid/sim/affine/control-point warps ($M_{\text{trans}} M_{\text{rot}}$) → (2) Fixed `float64` SVD ICP (`u.T @ v.T` + reflection guard) on prostate clouds `(642,3)` → (3) Dual Gram-matrix `eigh` PCA (dropping rank-deficient zero mode), save `my_smm.npz`, noisy sub-indexed TRUS fusion (`3D` Euclidean error). Separate check: `R.T@R ≈ I`, `det(R)==+1`, ICP RMS `<1e-4`. **Fixes:** `E-P0-35`, `E-P0-38`, `E-P0-39`.
- **Editorial Gap Flags:** Optional `3d_slicer_jupyter` kernel demo noted; `MPHY0030` MATLAB `.m` scripts kept read-only; `[UNVERIFIED / SKIPPED]` `IXI.xls`/external retina JPEGs absent (`E-P2-08`).

### Ch. 26 [`M26`] — Classical & Deep Medical Image Registration
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 5.0 h
- **Sections:**
  - `26.0` Prerequisite Bridge: Image Gradients, Joint Histograms, Shannon Entropy (nats vs bits), **MI & NMI Derivations** *(self-contained — missing upstream)*
  - `26.1` Push vs Pull Resampling, Interpolation Kernels & Similarity Metrics (SSD/MSD/NCC/MI/NMI) across CT/MR
  - `26.2` Non-Parametric **Additive & Diffeomorphic Demons** Derivation, Fluid/Elastic Regularization & Multi-Resolution Pyramids *(self-contained)*
  - `26.3` $2\times 2$ Jacobian Determinant $\det(\mathbf{J}_{\mathcal{T}})\le 0$ Folding Diagnostics & Topology Preservation
  - `26.4` Deep Registration: Unsupervised 2D Deformable **U-Net DDF** (`grid_sample` / `gather_nd`, Bending Energy) & **MONAI** `GlobalNet` Affine
  - `26.Q` Worked Q&A + "Watch Out!" Box (`[-1,1]` vs pixel coord regularizer scale, `calcNCC` overlap mask)
- **Companion Lab (`L33`):** *Classical Registration Workshops 1–3 (Python 3 Modernized)* — Source: `ipmi-registration/workshop_{1,2,3}/`. Stack: **Modernized** Python 3 (`numpy>=2`, `scipy`, `skimage>=0.20`, `matplotlib`; replaces Python 2/`xrange`/`np.NAN`/`np.matrix`/`multichannel=False`). Milestones: (1) W1 pull/push affine rotation (all 72 frames, `indexing='ij'`) → (2) W2 overlap-masked `calcNCC`, NaN-safe `calcEntropies`/MI/NMI, fixed multi-res `DemonsAlgorithm` → (3) W3 **Diffeomorphic Demons** + Jacobian folding map + **self-contained W2/W3 verification checks** (locked decision #3). Separate check: coarse-level warp persists across pyramid; `min(det J)` & MSD strictly tracked. **Fixes:** `E-P0-43`, `E-P1-03`, `E-P1-04`, `E-P1-05`, `E-P1-07`.
- **Companion Lab (`L34`):** *Deep Deformable (PT + TF 2.x) & MONAI Affine Registration* — Source: `MPHY0041/tutorials/registration/*`, `MPHY0043/tutorials/registration/registration_mednist.ipynb`. Stack: Python (`torch`, `tensorflow 2.16`, `monai`, `matplotlib`). Milestones: (1) Head-neck CT 2D U-Net DDF in PyTorch (`[-1,1]` `align_corners=False`, intermediate feature head without sigmoid squash) & TF 2.x (fixed `up_stack`, `.keras` save, matched coordinate-normalized bending energy & fixed NCC) → (2) MedNIST `GlobalNet`+`Warp` with explicit `L1Loss` & `eval()`/`no_grad()` val metric. Separate check: matched bending-energy gradient norm across PT & TF. **Fixes:** `E-P0-41`, `E-P1-06`, `E-P2-14`.
- **Editorial Gap Flags:** `[MISSING BRIEF — SELF-CONTAINED]` `ipmi-registration` W2/W3 solutions & MI/NMI/Demons theory authored directly here.

### Ch. 27 [`M27`] — Deep Learning for Medical Imaging & Surgical AI
- **Difficulty:** Advanced | **Read:** 4.0 h | **Lab:** 6.5 h
- **Sections:**
  - `27.0` Prerequisite Bridge: HU Windowing, `RAS` Orientation, Anisotropic Patch Sampling & Soft Dice vs CE
  - `27.1` 2D Fetal Ultrasound Classification (PT VGG-style vs TF 2.x ResNet) & Fetal Ultrasound **DCGAN** Synthesis
  - `27.2` 2D/3D Medical Segmentation: LGG Brain MRI Baseline, PROMISE12 **3D U-Net (PT) & 3D ResUNet (TF 2.x)**, and MSD `Task09_Spleen` **MONAI** Pipeline
  - `27.3` Surgical AI: JIGSAWS Video Skill **3D CNN** (`N`/`I`/`E`) & **Keras 3 PointNet** Prostate Motion Classification
  - `27.4` Guided Capstones (Self-Contained Briefs): **3D TRUS Prostate Segmentation** (`MPHY0030/cw/`) & **13-Organ Abdominal CT Segmentation** (`MPHY0041/cw/`)
  - `27.Q` Worked Q&A + "Watch Out!" Box (DCGAN `[0,1]` vs `[-1,1]`, `CrossEntropy` vs `Dice` bg inclusion, PointNet `(B,F,B,F)` bug)
- **Companion Lab (`L35`):** *Fetal US Classification, DCGAN & 3D PROMISE12 Segmentation (PT + TF 2.x)* — Source: `MPHY0041/tutorials/{classification,segmentation,synthesis}/`. Stack: Python (`torch==2.7`, `tensorflow==2.16`, `h5py`, `matplotlib`). Milestones: (1) Fetal US `/255`-normalized PT `VGGNet` + TF ResNet (`.keras` save) → (2) Fixed DCGAN (`[-1,1]` real frames, batch 0 included, `(80,60)` tiles) → (3) PROMISE12 3D U-Net (PT `eval()`/`no_grad()`, `state_dict`) & low-level TF 2.x 3D ResUNet (`use_bn` non-shadowed, all named vars tracked). Separate check: shape assertions `(B,1,D,H,W)` & zero dropped volumes. **Fixes:** `E-P0-40`, `E-P0-41`, `E-P1-06`.
- **Companion Lab (`L36`):** *MONAI 3D Spleen CT, JIGSAWS 3D CNN & Keras 3 PointNet* — Source: `MPHY0043/tutorials/{segmentation,gesture,pointset}/`. Stack: Python (`monai`, `torch`, `av`, `tensorflow==2.17`, `keras 3`). Milestones: (1) `Task09_Spleen` HU-windowed `RAS` `96^3` crop → `sliding_window_inference(160^3)` (device auto-detect, safe checkpoint dir) → (2) JIGSAWS 50-frame `[C,D,H,W]` `CNN3D` + held-out eval → (3) Prostate PointNet w/ fixed **batched** `ops.matmul` `OrthogonalRegularizer`, `4×4` homogeneous affine aug & default BN momentum. Separate check: `xxt.shape == (B, F, F)`. **Fixes:** `E-P0-42`, `E-P2-07`.
- **Companion Lab (`L37`):** *Dual Coursework Capstones: 3D TRUS & 13-Organ Abdominal CT* (`[MISSING BRIEF — SELF-CONTAINED]`) — Source: `MPHY0030/cw/data/` (`case001_trus.zip`, `image/label_train00.npy` `<i2`/`|i1` `(32,128,128)`), `MPHY0030/legacy/pytorch_parallel_computing/`, `MPHY0041/cw/data.py` (`abdct.zip` 13 organs). Stack: Python (`torch`, `nibabel`, `SimpleITK`, `monai`). Milestones: (1) Self-contained TRUS 3D Dice baseline (fixing `CUDA_VISIBLE_DEVICES`, channel slice & `weights_only=True`) → (2) Deterministic 13-organ one-hot `abdct` split (`!=` not `is not`, sorted IDs) + multi-class Dice/HD95 rubric. Separate check: macro organ Dice table & zero split overlap. **Fixes:** `E-P0-39`, `E-P1-08`, `E-P1-09`.
- **Editorial Gap Flags:** `[MISSING BRIEF — SELF-CONTAINED]` `MPHY0030/cw/` & `MPHY0041/cw/`; `[STUB ONLY]` `MPHY0043/tutorials/scopic/` (endoscopic classification — zero code).

### Ch. 28 [`M28`] — Clinical Biostatistics, Literate R Workflows & Population-Scale Wearables Epidemiology
- **Difficulty:** Intermediate → Research | **Read:** 4.0 h | **Lab:** 5.0 h
- **Sections:**
  - `28.0` **R/Tidyverse & Clinical Epidemiology Bridge:** `<-`, `%>%`, `cut(..., right=...)`, `data.table`, `ggplot2`, Welch's *t* vs Mann–Whitney, χ² vs Fisher, **OR vs RR**, Censoring/Left Truncation, NHS HES/ICD-9/10 & UKB Bias
  - `28.1` Literate RMarkdown Reporting, Tidy Hygiene, Data Visualisation & De-Identification (`k`-Anonymity, `ℓ`-Diversity, Date Shift)
  - `28.2` Clinical EDA & Hypothesis Testing: Plausibility Bounds, QQ Plots, Welch *t*, χ²/Fisher Exact & Conditional MLE OR (`CVD_Practical`)
  - `28.3` Cloud Extraction & Accelerometry QC: PySpark/`dxdata` Joins, Axivity AX3 Protocol (100 Hz, ±8 *g*, 5-s epochs), Doherty et al. (2017) QC & *Bridge Box: ENMO / MVPA Definitions*
  - `28.4` Time-to-Event Survival Analysis: Dual Timescales (`fu_time`, left-truncated age), **Cox PH**, Scaled **Schoenfeld Residuals**, `strata(sex)` & BMI Confounder vs Mediator Sensitivity
  - `28.Q` Worked Q&A + "Watch Out!" Box (OR≠RR at 50% prevalence, `STARTAGE>=7000` infants, `na.rm=TRUE` in `aggregate`/`pmin`)
- **Companion Lab (`L38`):** *Clinical RMarkdown & UKB Wearables Survival Pipeline (**JupyterLab R Kernel**)* — Source: `MSt-Healthcare-Data-Science/{C4M3 syntax,Introduction to R,M2 practical,RMarkdown template}/*`, `rap_wearables/{1..4}*`. Stack: **PySpark/`dxdata` (Step 1 only) + R in JupyterLab (R kernel)** (`tidyverse`, `data.table`, `ggplot2`, `survival`, `table1`, `knitr`, `DT`, `plotly`). Milestones: (1) Strip ZIP tails from `C4M3/*.Rmd` & run clean tidyverse/HES summary (`right=FALSE`, explicit infant handling `STARTAGE>=7000`, `RR` or clear `OR` phrasing) → (2) `CVD_Practical` plausibility filter + `results='asis'` tables + Welch/χ²/Fisher/MLE-OR → (3) PySpark `semi`-join extraction (or synthetic UKB-schema CSV fallback for non-RAP readers) → (4) `2_Further_Prep` (`na.rm=TRUE`, `^I2[0-5]|^I6`, `level==1`) → (5) `3_Explore` (`across()` replacing `funs()`, `right=FALSE`, `coord_cartesian`) → (6) `4_Disease_Association` Cox PH + `cox.zph` + `strata(sex)` forest plot. Separate check: `nrow` retains infant/age-45 rows; zero `NA` misclassification. **Fixes:** `E-P0-02`, `E-P0-44`, `E-P0-45`, `E-P1-06`, `E-P2-05`.
- **Editorial Gap Flags:** `[CORRUPTED SOURCE]` 8 `C4M3/*.Rmd` ZIP tails stripped & `COVID-MS/SHA256SUMS.txt` failed (`E-P0-04`); `[UNVERIFIED / SKIPPED]` 28 of 33 HES CSVs skipped for content; license footers required (`E-P2-01`..`04`); raw ENMO/MVPA code absent (`E-P1-12`).

---

## Appendix A — Quantitative & Digital Finance Capstone *(optional)*

### App. A [`A01`] — Quantitative & Digital Finance Capstone
- **Difficulty:** Intermediate | **Read:** 1.0 h | **Lab:** 1.0 h
- **Sections:**
  - `A.0` Prerequisite Bridge: Discounting, Root Finding, Normal CDF & Risk-Neutral Pricing
  - `A.1` Corporate Valuation & Fixed Income: WACC/CAPM, Hamada $\beta$, FCF/NPV/IRR, 2-Stage DDM & Binomial Bond Trees
  - `A.2` Derivatives: Futures No-Arbitrage, **Black–Scholes–Merton** & **Cox–Ross–Rubinstein** Binomial Tree ($n=10,50,100$)
  - `A.3` Portfolio Optimization & Actuarial Tables: Markowitz MPT / Max Sharpe (`PyPortfolioOpt`) & `2015 VBT` Survival Probabilities
  - `A.Q` Worked Q&A + "Watch Out!" Box (long vs short replicating shares, 252 vs 250 trading days, log vs simple returns)
- **Companion Lab (`LA1`):** *Quantitative Finance & Option Pricing Verification* — Source: `UCL-MSc-DSML/COMP0164 Digital Finance/Group Project/Solution.ipynb`. Stack: Python (`numpy`, `numpy_financial`, `pandas`, `scipy.stats`, `sympy`, `yfinance`, `pypfopt`, `matplotlib`). Milestones: (1) WACC/NPV/IRR & spot-rate bootstrapping → (2) BSM European call/put vs CRR binomial convergence ($n=10,50,100$) & replicating portfolio sanity check → (3) Markowitz Max Sharpe frontier (consistent 252-day annualization, `ddof=1`, `yfinance` replacing broken `pandas_datareader` Yahoo call). Separate check: CRR converges to BSM price as $n\to\infty$; put-call parity residual `<1e-8`. **Fixes:** `E-P0-34` (`$102-$95=$7`, long $N(d_1)$ shares, `exp(r*T)` with $T=0.25$ not $\sigma=0.32$, unrounded `norm.cdf`), `E-P2-11` (252 vs 250 days, `ddof=0`).
- **Editorial Gap Flags:** `[UNVERIFIED / SKIPPED]` `COMP0164` 11 PDFs (GP brief, 8 lecture PDFs, 2 Take Home Exams) & missing `2015-vbt-unismoke-alb-anb.xlsx` data file.
