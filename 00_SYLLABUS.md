# 00 — Master Deduplicated Syllabus (`ml-masters-textbook`)

> **Spine & Pedagogy (`AGENTS.md`):** Cambridge `MLMI` (with `4F10`/`4F12`/`4F13`/`4F8`/`4G3`) is the primary spine. Prerequisite bridges pull first from `Maths-for-ML` and `Part-IIA-Notes`. Every chapter follows CGP A-level style (intuition first → plain-English symbol breakdown → worked numerical examples → "Watch out!" boxes → end-of-section Q&A with worked answers). Coding assignments get milestone lab guides + separate `SOLUTIONS`/verification checks.
> **Coverage & Grounding:** Synthesized strictly from `AGENTS.md`, `inventories/cluster1_cambridge.md` (7 repos, 174 text/code files), `inventories/cluster2_ucl_cl.md` (6 repos, 5,470 files: 484 read/audited, 4,986 skipped), and `inventories/cluster3_medical.md` (6 repos, 287 files: 185 read + 2 HTML + 1 PDF + 2 checkpoints). Unread/skipped sources are marked `[UNVERIFIED / SKIPPED]`. Zero `.R`/TensorFlow labs are fabricated for Clusters 1–2.

---

## Locked-In Editorial Decisions Applied
1. **Modernize deprecated/broken labs:** Replace `GPy`, `GPyOpt`, `emukit`, `deepgp`, `pyDOE`, `pods`, `gym`, Python 2 `print`/`xrange`, NumPy 2.x removals, Pillow 10+, scikit-image `multichannel=False`, Keras 3 extensionless `.save()`, and `dplyr::funs()` with `GPyTorch`/`BoTorch`/`GPJax`/`scipy.stats.qmc`/`gymnasium`, PyTorch 2.x, TF 2.16–2.17, and modern R tidyverse.
2. **Strip binary tails & attribute licenses:** Strip trailing ZIP archive bytes (`PK\x07\x08...`) from all 8 `MSt-Healthcare-Data-Science/C4M3 syntax/*.Rmd` files; record license conflicts (`CC0` vs `CC BY-SA 4.0`, `CC BY 4.0` vs `CC BY-SA 4.0`, `OGL v3.0`, Oxford Academic Use Licence) as attribution footers; note `COVID-MS/SHA256SUMS.txt` checksum failures.
3. **Fill missing briefs & theory self-contained:** Author prerequisite/derivation sections and guided lab specs where upstream briefs/solutions are absent (`ipmi-registration` W2–W3 + MI/NMI/Demons/spline theory; `MPHY0030/cw/` TRUS; `MPHY0041/cw/` 13-organ abdominal CT; stubs `MPHY0043/tutorials/scopic/`, `COMP0081/CW2`, `COMP0084/CW2`).
4. **Standardize `rap_wearables`:** Deliver all RMarkdown labs standardized on **JupyterLab (R kernel)**.
5. **Defer flagged PDFs/formulas:** Keep `ucl-machine-learning-msc/comp0087-statistical-natural-language-processing/lecture-notes-official/week1-nlp-basics.pdf`, the 67 `.emf`/`.wmf` formulas in `comp0137` (`07` [1], `21` [6], `22` [26], `23` [13], `24` [13], `25` [8]), and Cluster 2's 178 out-of-scope PDFs tagged `[UNVERIFIED / SKIPPED]` for chapter-time lookup.

---

## Module Architecture Overview

| Part | Domain | Modules | Core Focus |
|---|---|---|---|
| **Part I** | Maths & Stats Foundations | `M01`–`M05` | Numerical LA, Probability/Measure, Frequentist Stats, Info Theory & Signal Processing, Optimization |
| **Part II** | Classical ML & Optimization | `M06`–`M08` | Linear Models & Basis Functions, Kernels/SVMs/Ensembles, Clustering/DR/Networks |
| **Part III** | Bayesian Inference & Probabilistic Models | `M09`–`M13` | Decision Theory & Evidence, PGMs/Sequences, GPs, Approximate Inference, MCMC & Filtering |
| **Part IV** | Deep Learning, CV & NLP | `M14`–`M19` | DNNs/Autodiff, Deep Gen Models, Classical & Deep CV, Transformers/NLP/IR, Speech/WFST/Multimodal |
| **Part V** | Sequential Decision Making, RL & Causal Inference | `M20`–`M22` | Optimal Control/LQR/MPC, RL & Neurocomputation, Game Theory & Causal Inference |
| **Part VI** | Physical & Scientific ML | `M23`–`M24` | BayesOpt/Active ED/Prob. Numerics, Simulation/Emulation/Sensitivity/Multi-Fidelity/Bioinformatics |
| **Part VII** | Medical Image Analysis & Healthcare Data Science | `M25`–`M28` | Classical MedImg & Geometry, Registration, Deep MedImg & Surgical AI, Clinical Stats & Wearables |
| **Appendix A** | Quantitative & Digital Finance Capstone *(optional)* | `A01` | WACC/CAPM, BSM, CRR Binomial Tree, Markowitz MPT & Actuarial Survival Tables (`COMP0164`) |

---

## Part I — Maths & Stats Foundations (`M01`–`M05`)

### `M01` — Numerical Linear Algebra, Matrix Calculus & Compute Systems Bridge
- **Primary Sources:**
  - `Part-IIA-Notes/3M1-Mathematical Methods/Linear Algebra.md` (norms, condition number, Vandermonde/Runge, Legendre/Chebyshev, pseudoinverse, Power/Jacobi/GS/CG, SVD LS, PCA)
  - `MLMI/Mathematics_Review.ipynb` (Leibniz integral rule, Rayleigh quotient)
  - `Part-IIB-Notes/4F14.tex` (concise hardware context box: CPU perf equation, Amdahl's law, pipelines, cache/TLB, DMA, Flynn/SIMD/NUMA/SMT)
- **Prerequisites:** Basic linear algebra (vectors, matrices, eigenvalues). Bridge adds Hermitian inner products, operator/Frobenius norms, spectral conditioning, differentiation under the integral sign.
- **Pruned / Merged Duplicates:** `Part-IIA-Notes/3C6-Vibration/` and `3G2-Mathematical Physiology/` PDF-only stubs excluded as out-of-scope (`[UNVERIFIED / SKIPPED]`). `Part-IIB-Notes/4F14.tex` MIPS/ALU gate-delay detail compressed to a hardware appendix box. `MPHY0030/tutorials/intro_to_python_exercises/` & `legacy/scientific_computing/` absorbed as optional Python setup appendix rather than separate theory module.

### `M02` — Probability, Measure Theory & Stochastic Processes
- **Primary Sources:**
  - `Maths-for-ML/chapters/probability.tex` + `tutorials/probability.ipynb` (axioms, discrete/continuous RVs, CVT, affine Gaussian closure, MC/IS/MH intro, Box–Muller)
  - `Part-IIA-Notes/3F3-Statistical Signal Processing/Probability.md` & `Random Processes.md` (Tower rule proof, PGF, characteristic functions, WSS/AR/MA/ARMA/PSD)
  - `Part-IIA-Notes/3M1-Mathematical Methods/Stochastic Processes.md` (Chapman–Kolmogorov, birth–death, Brownian Fokker–Planck PDE, MH detailed-balance proof)
  - `Part-IIB-Notes/4M24.tex` (measure spaces, Lebesgue integral, Radon–Nikodym, Banach/Hilbert/Sobolev spaces)
  - `4M24/Lecture_03.ipynb` (pointwise vs uniform convergence, Riemann sums) & `4M24/Lecture_07.ipynb` (completeness, Cauchy sequences)
- **Prerequisites:** `M01` + single/multivariable calculus (FTC, Jacobians, improper integrals, Taylor PDE expansions, complex exponentials).
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0137-machine-vision/lecture-notes-official/{02_Introduction_To_Probability,05_Normal_Distribution}.pptx` merged into `M02` (Prince's notation logged in `02_NOTATION_AND_ANNOTATIONS.md`). `comp0171/lectures-notes-official/week-2-parameter-estimation.pdf` probability basics superseded by `Maths-for-ML`.

### `M03` — Frequentist Statistics, Estimation & Hypothesis Testing
- **Primary Sources:**
  - `Maths-for-ML/chapters/statistics.tex` (§3.1–3.5) + `tutorials/statistics.ipynb` (parametric families, sufficiency, Bessel bias proof, bias–variance decomposition, MLE asymptotics)
  - `Part-IIA-Notes/3F3-Statistical Signal Processing/Estimation Theory and Inference.md` (OLS, Gauss–Markov BLUE proof, Bayesian linear MMSE, Wiener–Khinchin)
  - `IIB-Notes/4F5-notes/main.tex` (Ch. 1: Stein's lemma, Neyman–Pearson, Fisher Information via 2nd-order KL Taylor, Cramér–Rao bound proof)
  - `UCL-MSc-Data-Science-and-Machine-Learning/STAT0032 Introduction to Statistical Data Science/` (`Group Project/Two-Sample K-S Test.ipynb`, `Statistical Modelling in Python/{Basics Statistical Tools,Confidence Intervals and Bootstrap,Hypothesis Testing}.ipynb`)
- **Prerequisites:** `M01`, `M02` + convergence in probability/distribution, LLN/CLT, order statistics, ECDF.
- **Pruned / Merged Duplicates:** `STAT0032` 11 PDFs (incl. `Warsseman Book.pdf`) left `[UNVERIFIED / SKIPPED]`. `comp0171/week-2-parameter-estimation.pdf` frequentist MLE overlaps `Maths-for-ML/statistics.tex` (kept primary for worked proofs).

### `M04` — Information Theory, Coding & Signal Processing Foundations
- **Primary Sources:**
  - `Part-IIA-Notes/3F7-Information Theory and Coding/` (`Information Theory Fundamentals and Source Coding.md`, `Channel Coding.md`, `Error-Correcting Codes.md`) — entropy, AEP/typicality, Kraft, Huffman, Arithmetic coding, Shannon achievability + converse (Fano/DPI), AWGN capacity, LDPC density evolution & BP
  - `IIB-Notes/4F5-notes/main.tex` (Ch. 1–4: Pinsker's inequality, Poisson approx, Euclid/CRT/Euler/Lagrange, $\mathrm{GF}(p^k)$, MacWilliams identity, finite-field DFT, Blahut's theorem, Reed–Solomon, Diffie–Hellman, RSA)
  - `Part-IIA-Notes/3F1-Signals and Systems/` (`Discrete-time Systems.md`, `Discrete Fourier Transform.md`, `Digital Filtering.md`, `Discrete and Continuous Random Processes.md`)
  - `Part-IIA-Notes/3F3-Statistical Signal Processing/Statistical Signal Processing.md` (non-causal & FIR Wiener filter, rank-1 Matched filter)
  - `MLMI/4F8_Image_Processing_and_Image_Coding/1_Image_Processing_part{1,2}.ipynb` (2D FT/convolution/Nyquist/diamond sampling, `fftshift`, zero-phase & circularly symmetric Bessel FIR filters)
- **Prerequisites:** `M01`, `M02` + complex analysis ($z$-transform, roots of unity, Argument Principle), modular arithmetic/finite fields, polar integrals, Bessel $J_0/J_1/I_0$.
- **Pruned / Merged Duplicates:** `Part-IIA-Notes/3F1/Course Summary.md` (`L16_handout.pdf`) `[UNVERIFIED / SKIPPED]`. `Part-IIA-Notes/3F3/Random Processes.md` Wiener–Khinchin merged with `3F1`. Overlap on basic entropy/KL in `MLMI/4F10/03` deferred to `M04` with cross-references.

### `M05` — Continuous, Constrained & Convex Optimization
- **Primary Sources:**
  - `Maths-for-ML/chapters/optimisation.tex` (§1.1–1.5, §1.7) + `tutorials/optimisation.ipynb` + `Courseworks/2026/coursework2/m4ml_coursework2_questions.tex` (Hessian convexity proof, steepest ascent, momentum, Newton, Adagrad/RMSProp/Adam, SGD convergence, saddle analysis)
  - `Part-IIA-Notes/3M1-Mathematical Methods/Optimization.md` (Golden section, Barzilai–Borwein, Conjugate Gradient, Gauss–Newton, LP/Simplex, Lagrange multipliers, KKT, penalty/barrier)
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/04_SVM_and_Kernels.ipynb` & `IIB-Notes/4F10-notes/main.tex` (standalone KKT & Lagrange dual lower-bound derivation)
  - `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/comp0086-lecture-slides.pdf` (pp. 232–287: interior-point barrier methods, SGD convergence conditions)
- **Prerequisites:** `M01`, `M02` + multivariable gradients/Hessians, 1st/2nd-order Taylor, Cauchy–Schwarz, constraint tangent geometry.
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0171/lectures-notes-official/week-4-optimization.pdf` (Adam/RMSProp/Newton) deduplicated against `Maths-for-ML` + `3M1`. `comp0137/cs-labs/04_Classification/` (ternary search, Rosenbrock Newton) merged into `M05`/`M06` lab option (fixes in `02_NOTATION_AND_ANNOTATIONS.md`).

---

## Part II — Classical ML & Optimization (`M06`–`M08`)

### `M06` — Linear Models, Classification & Basis Functions
- **Primary Sources:**
  - `MLMI/MLMI1_Introduction_to_Machine_Learning/02_Regression.ipynb` & `03_Classification.ipynb` (spine: OLS=MLE, Ridge=MAP, logistic gradient ascent, kNN, softmax, overfitting)
  - `mphil-intro-module/regression/` (`regression_{linear,non_linear,overfitting,regularisation}.ipynb`, legacy `regression.ipynb` noise-variance MLE) & `mphil-intro-module/classification/` (`classification_{intro,datasets,kNN,logistic_regression_model,logistic_regression_ML_fitting,gradient_case_study,multiclass,non-linear,overfitting}.ipynb`)
  - `ucl-machine-learning-msc/comp0078-supervised-learning/coursework-1/{1.1-linear-regression,1.2-filtered-boston-housing-and-kernels,2.1-k-nearest-neighbors}.ipynb` (monomial vs Fourier-sine OLS, Boston Housing, 3-NN $k(m)$ consistency & Bayes risk)
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0078 Supervised Learning/Coursework 2/Part 3 - Sparse Learning.ipynb` (Winnow vs Perceptron vs LS vs 1-NN sample complexity + Hoeffding bound)
- **Prerequisites:** `M01`, `M02`, `M03`, `M05` + nested $k$-fold CV, Student-$t$ outlier motivation, Kronecker-delta gradients.
- **Pruned / Merged Duplicates:** `Part-IIA-Notes/3F8-Inference/Supervised Learning.md` absorbed as bridge summary (redundant with `MLMI1/02–03`). `UCL-MSc-DSML/COMP0078` CW1 (`1.1`, `1.2`, `2.1`) deduplicated in favor of `ucl-machine-learning-msc/comp0078` (newer 2024–25 cohort; unique CW2 Parts 2–3 kept from `DSML`). `MPHY0043/tutorials/regression/` (basic polynomial/5-fold CV/OR-gate) pruned as redundant for theory (kept lightly as medical-track warm-up link in `M27`). `comp0137/cs-labs/03_PracticalRegress_Pose/Regress1–3` & `04_Classification` merged as CV examples.

### `M07` — Kernel Methods, RKHS, SVMs & Ensembles
- **Primary Sources:**
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/04_SVM_and_Kernels.ipynb` (spine: Hard/Soft-Margin SVM primal/dual QP, Mercer, KRR, OvA/Crammer–Singer, String/Subset-Tree/Random-Walk/WL/Fisher kernels)
  - `Part-IIB-Notes/4F10.tex` (Kesler multiclass SVM, primal & kernelized Perceptron)
  - `Part-IIB-Notes/4M24.tex` + `4M24/Lecture_08.ipynb` (RKHS reproducing property, Representer Theorem, Sobolev $n^{-2s/d}$ error bound)
  - `ucl-machine-learning-msc/comp0078-supervised-learning/coursework-1/1.3-kernelised-ridge-regression.ipynb` & `coursework-2/{OvA-gaussian-kernel,OvA-polynomial-kernel,OvO-polynomial-kernel}.ipynb` (USPS digits dual KRR & multiclass Kernel Perceptron)
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0081 Applied Machine Learning/` (`Coursework 1/Decision Trees & Ensemble Methods.ipynb`, `Lecture Notes/Linear-Model-Nonlinear-Features.ipynb`) — $O(n\log n)$ CART, Bagging/RF, AdaBoost exponential bound, Random Fourier Features (Rahimi & Recht)
- **Prerequisites:** `M02`, `M05`, `M06` + convex QP/KKT duality, PSD Gram matrices, Kronecker products, Neumann series, Bochner/RFF intuition.
- **Pruned / Merged Duplicates:** `IIB-Notes/4F10-notes/main.tex` SVM/kernel body deduplicated against `MLMI/4F10/04` (KKT standalone section kept in `M05`). `UCL-MSc-DSML/COMP0078` CW2 Part 1 (`OvA`/`OvO`) deduplicated in favor of `ucl-machine-learning-msc/comp0078` (noting `DSML` inline PNG pseudocode flag). `COMP0081/Coursework 2/` has README only (zero code; stub flagged).

### `M08` — Unsupervised Learning, Dimensionality Reduction & Network Models
- **Primary Sources:**
  - `MLMI/MLMI1_Introduction_to_Machine_Learning/{04_Clustering,05_EM_Algorithm}.ipynb` (spine: K-means, K-means++, Free-Energy EM proof, 1D GMM)
  - `MLMI/MLMI4_Advanced_Machine_Learning/1_Non_Linear_Dimensionality_Reduction.ipynb` (ISOMAP, Dijkstra, classical MDS, pPCA, GP-LVM, back-constrained GP-LVM, $4\times 3$ latent DR taxonomy)
  - `mphil-intro-module/clustering_and_em/{clustering_intro,clustering_k_means,clustering_k_means_images,clust_mog}.ipynb` (RGB compression, calculus-of-variations KL proof, full multivariate MoG M-step via `np.einsum`)
  - `Part-IIB-Notes/4F7_networks.tex` (centralities, PageRank, assortativity, modularity, Graph Laplacian, Kirchhoff Matrix-Tree, Fiedler spectral clustering, ER/WS/BA/Configuration model/Molloy–Reed, SBM cavity/EM)
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0078 Supervised Learning/Coursework 2/Part 2 - Laplacian Interpolation.ipynb` (semi-supervised Harmonic LI vs LKI on USPS 1 vs 3)
  - `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/comp0086-lecture-slides.pdf` (pp. 65–132: PPCA, FA, exponential-family EM, MAP EM, fixed-point theorems)
- **Prerequisites:** `M01`, `M02`, `M04`, `M05` + Lagrange multipliers, matrix calculus ($\partial\log|\Sigma|$, $\partial\Sigma^{-1}$), spectral graph theory, PGFs.
- **Pruned / Merged Duplicates:** `Part-IIA-Notes/3F8-Inference/Unsupervised Learning.md` absorbed into `MLMI1/04–05`. `comp0137/cs-labs/02_PracticalMixGauss/` duplicated MoG EM theory pruned here (retained in `M16` for RGB skin/apple segmentation lab). `comp0137/lecture-notes-official/MoGCribSheet.pdf` SHA-256 duplicate noted.

---

## Part III — Bayesian Inference & Probabilistic Models (`M09`–`M13`)

### `M09` — Bayesian Decision Theory, Conjugacy & Model Evidence
- **Primary Sources:**
  - `MLMI/MLMI1_Introduction_to_Machine_Learning/01_Inference.ipynb` & `mphil-intro-module/intro_to_inference/{radioactive_heuristic_methods,radioactive,medical_example}.ipynb` (truncated exponential, Cox/Jaynes, grid Bayes, posterior predictive, base-rate fallacy, decision theory)
  - `Maths-for-ML/chapters/statistics.tex` (§3.6–3.8) + `tutorials/statistics.ipynb` (Beta–Bernoulli, Dirichlet–Multinomial, Normal–Normal, Bayesian risk→MAP/mean/median, MAP=Ridge)
  - `MLMI/4F13_Probabilistic_Machine_Learning/01_Introduction.ipynb` & `04_Modelling_Document_Collections.ipynb` (Bayesian linear regression marginal likelihood; Zipf, MoC)
  - `mlphysical/notes/01_introduction.pdf` (Gaussian identities, whitening, Schur complement) & `mlphysical/notes/02_evidence.pdf` Part I (pp. 1–9: Murray et al. Bayesian Occam's Razor on $3\times 3$ grid)
  - `ucl-machine-learning-msc/comp0137-machine-vision/lecture-notes-official/{03_Probability_Distributions,04_Fitting_Probability_Models}.pptx` (Normal-Inverse-Gamma & Normal-Inverse-Wishart conjugate priors)
- **Prerequisites:** `M01`, `M02`, `M03` + Gamma/Beta functions, completing the square, Schur complement block inverse, Leibniz rule.
- **Pruned / Merged Duplicates:** `Part-IIA-Notes/3F8-Inference/Introduction to Inference.md` (51 lines) absorbed into `MLMI1/01`. `comp0171/lectures-notes-official/week-5-model-comparison.pdf` Occam's Razor merged with `mlphysical/notes/02_evidence.pdf`. `comp0137/cs-labs/01_FittingProbDistribs/prac1_{b,c}` (unimplemented NIG stubs) replaced by self-contained worked exercise.

### `M10` — Probabilistic Graphical Models, Message Passing & Structured Sequences
- **Primary Sources:**
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/01_Probability_Theory_and_Graphical_Models.ipynb` (spine: BN/DAG, MN/clique potentials, Gaussian precision sparsity, HMM Viterbi & Forward–Backward, MEMM, linear-chain & general CRF)
  - `MLMI/4F13_Probabilistic_Machine_Learning/03_Probabilistic_Ranking.ipynb` (Factor graphs & Sum–Product algorithm)
  - `MLMI/MLMI1_Introduction_to_Machine_Learning/06_Sequence_Modelling.ipynb` (AR(1), discrete HMM, 2-step LGSSM Kalman recursion)
  - `ucl-machine-learning-msc/comp0086-probabilistic-unsupervised-learning/summative/ssm_kalman.{py,m}` + `comp0086-lecture-slides.pdf` (pp. 133–185: LGSSM exact Kalman filter, RTS smoother, lag-one covariance for EM)
  - `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/05_GraphicalModels/` (`functions.py`, `practical5{a,b}.ipynb` — Viterbi stereo disparity MRF)
  - `mlphysical/notes/02_evidence.pdf` Part II (pp. 10–27: binary Ising model, ICM, local Markov blanket Gibbs, mean-field VB)
- **Prerequisites:** `M02`, `M08`, `M09` + conditional independence/d-separation, dynamic programming, log-sum-exp, multivariate Gaussian conditioning.
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0168/tutorial-notebooks/message-passing-tutorial/*` (6 corrupted HTML files) excluded and flagged `E-P0-03`; Sum–Product / Belief Propagation sourced cleanly from `MLMI/4F13/03` + `Part-IIA-Notes/3F7/Error-Correcting Codes.md` + `comp0137/11_Models_For_Chains_And_Trees.pptx`. `Part-IIA-Notes/3F8/Sequence modelling.md` & `comp0171/week-3-graphical-models.pdf` absorbed as concise recaps.

### `M11` — Gaussian Processes: Theory, Kernels & Scalable Approximations
- **Primary Sources:**
  - `MLMI/4F13_Probabilistic_Machine_Learning/02_Gaussian_Process.ipynb` (spine: marginal consistency, weight-space vs function-space, SE/ARD/RQ/Matérn/Periodic kernels, LML, Occam's Razor)
  - `4f13-courseworks/{2526,2627}/cw1/{coursework1.ipynb,gp.py}` (Cholesky 3-term LML decomposition, composite `Periodic × SE` & `SE-ARD + SE-ARD` multi-start lab — modernized to `GPyTorch`)
  - `mlphysical/notes/{02_gaussianprocesses,practical-gaussian-processes}.pdf` + `_notebooks/02-02-practical-gaussian-processes.ipynb` + `assessment/gaussianprocess-notebook.ipynb` (Cholesky stability, jitter, Sparse GP / Nyström / Titsias 2009 inducing-point ELBO, `GPyTorch` `ExactGP`)
  - `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/weekly-exercises/7. GPs and NNs.ipynb` + `lectures-notes-official/week-9-gaussian-process-notes.pdf` `[PARTIAL OCR]` (infinite-width NN-GP & empirical NTK)
- **Prerequisites:** `M01`, `M07`, `M09` + Schur complement, Cholesky factorization & triangular solves, modified Bessel $K_\nu$, Jensen/ELBO.
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0168/tutorial-notebooks/gaussian-process-tutorial.ipynb` (legacy GPSS 2015 `GPy`/Python 2) pruned as redundant against `4f13-courseworks` + `mlphysical` (Olympic marathon dataset idea retained as optional exercise). `4f13-courseworks/2526` and `2627` share byte-identical `gp.py` — deduplicated into one lab. `comp0137/cs-labs/03_PracticalRegress_Pose/practicalRegress4.ipynb` (dual GP head-pose) kept as optional CV application link.

### `M12` — Approximate Inference: Laplace, Variational Bayes & Expectation Propagation
- **Primary Sources:**
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/03_VAE_and_Ensemble_Methods.ipynb` (spine: KL non-negativity, MVN KL, Variational EM / ELBO, mean-field)
  - `MLMI/4F13_Probabilistic_Machine_Learning/03_Probabilistic_Ranking.ipynb` (TrueSkill probit, 6-step Expectation Propagation in natural params $(r,\lambda)$, inverse Mills ratio moment matching)
  - `MLMI/MLMI1_Introduction_to_Machine_Learning/03_Classification.ipynb` + `mphil-intro-module/classification/classification_bayesian.ipynb` (1D/MVN Laplace, Bayesian logistic scaled-probit predictive)
  - `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/lectures-notes-official/{week-4-laplace-and-vb,week-5-more-variational-inference,week-7-deep-learning-inference,week-7-uncertainty-quantification}.pdf` + `coursework-1/(Part 2) Bayesian classifiers.ipynb` + `coursework-2/(Part 1) Uncertainty quantification.ipynb` (score-function vs reparameterization gradients, forward vs reverse KL, discrete latents, Bayes by Backprop, deep ensembles, temperature scaling, ECE, Law of Total Variance epistemic/aleatoric decomposition)
- **Prerequisites:** `M05`, `M09`, `M10`, `M11` + 2nd-order Taylor/Hessians, truncated Gaussians, variational calculus/Jensen, Langevin/SGLD preview.
- **Pruned / Merged Duplicates:** `comp0171/lectures-notes-mine/comp0171-lec-notes-melodie-v1.pdf` (161 pp) used only for cross-checking derivations; official slides + `MLMI` stay primary. `mlphysical/notes/02_evidence.pdf` Part II Ising MF-VB cross-referenced from `M10`.

### `M13` — Monte Carlo, MCMC, Infinite-Dimensional Samplers & Sequential Filtering
- **Primary Sources:**
  - `Part-IIB-Notes/4M24.tex` + `4M24/Lecture_{01,02,05,06_gibbs,06_probit,10,11,12,14}.ipynb` (MC CLT proof, optimal IS, control variates, measure-theoretic MH/Gibbs invariance proofs, Albert–Chib probit data augmentation, Kakutani Gaussian measure dichotomy, Cameron–Martin space, infinite-dim Bayes, **pCN vs GRW**, overdamped **Langevin SDE / Fokker–Planck / $W_2$**, **ULA vs MALA**, **Parallel Tempering**)
  - `Part-IIB-Notes/4F7_inference.tex` (continuous-time linear SDE exact Laplace discretisation, OU process, Euler–Maruyama, Kalman PED, EKF Jacobians, General Particle Filter)
  - `IIB-Notes/4F7-notes/main.tex` (Innovations scalar Kalman proof, Stochastic Volatility HMM, SNIS CLT efficiency loss, SISR $O(T)$ variance bound, **Fisher's Identity**, exponential-family HMM EM)
  - `MLMI/4F13_Probabilistic_Machine_Learning/04_Modelling_Document_Collections.ipynb` + `ucl-machine-learning-msc/comp0086/summative/gibbs_sampler.py` (LDA blocked & collapsed Gibbs + `war_and_peace.txt` cipher note)
  - `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/{weekly-exercises/2. Bent-Coins-Demo.ipynb,coursework-1/(Part 1) Seven scientists.ipynb}` (SNIS, log-sum-exp, Seven Scientists hierarchical MH)
- **Prerequisites:** `M02`, `M09`, `M10` + Radon–Nikodym, Hilbert spaces/trace-class operators, Laplace transform, SDEs & Fokker–Planck PDE, 2-Wasserstein distance, detailed balance.
- **Pruned / Merged Duplicates:** `Part-IIA-Notes/3M1/Stochastic Processes.md` basic MH & `Maths-for-ML/probability.tex` MC/IS intro covered in `M02` (referenced forward). `comp0171/lectures-notes-official/{week-2-monte-carlo,week-2-more-monte-carlo,week-3-mcmc-intro}.pdf` merged as intuition bridges behind `4M24`. `4M24` Lectures 4, 9, 13 confirmed absent in repo & checkpoints.

---

## Part IV — Deep Learning, CV & NLP (`M14`–`M19`)

### `M14` — Deep Neural Networks, Autodiff, Optimization & Architectures
- **Primary Sources:**
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/02_Neural_Networks.ipynb` (spine: activations, pooling, MDNs, matrix backprop, Newton/LM/QuickProp, Dropout, Xavier, BatchNorm, ResNet/Highway)
  - `Part-IIB-Notes/4F10.tex` (UAT, **reverse-mode autodiff VJPs**, He init, LayerNorm, Lottery Ticket Hypothesis, **MoE / Switch Transformer**)
  - `Maths-for-ML/chapters/optimisation.tex` (§1.6) + `tutorials/backprop.ipynb` (batched matrix backprop verified against PyTorch `autograd`)
  - `ucl-machine-learning-msc/comp0171/lectures-notes-official/week-4-autodiff.pdf` (forward-mode dual numbers vs reverse-mode computation graphs)
  - `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/08_NeuralNets/` (from-scratch NumPy modular MLP layers + MNIST autoencoder)
  - `ucl-machine-learning-msc/comp0197-applied-deep-learning/{task1,task2}/*` (differentiable polynomial-order mixture `SingleOrderChooser`, Convolutional ELM + MixUp + Ridge LS)
  - `ucl-machine-learning-msc/comp0168-machine-learning-seminar/tutorial-notebooks/prototypical-network-tutorial.ipynb` (Prototypical Networks & amortized `MetaLogisticRegression`)
  - `dl_for_computer_vision/lecture_notes_0.ipynb` (+ `activations,perceptron,gradient_descent,multiperceptron,mlp,datasets.py`: McCulloch–Pitts→MLP, 3D XOR latent geometry, vanishing gradients, targeted L2 adversarial attack)
- **Prerequisites:** `M01`, `M04`, `M05`, `M06` + tensor Jacobians, variance of sums, Hadamard product, Beta distribution (MixUp).
- **Pruned / Merged Duplicates:** `UCL-MSc-DSML/COMP0197/Coursework/Task 1` deduplicated in favor of `ucl-machine-learning-msc/comp0197/task1` (adds `task1a` differentiable order chooser). `IIB-Notes/4F10-notes/main.tex` MLP/QuickProp/BatchNorm deduplicated against `MLMI/4F10/02` + `Part-IIB/4F10.tex`. `comp0171/week-6-deep-learning-intro.pdf` overlaps `MLMI/4F10/02` (Bayesian multimodal weight posteriors cross-ref'd to `M12`).

### `M15` — Deep Generative Models: VAEs, EBMs, Score Matching, GANs & Flows
- **Primary Sources:**
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/03_VAE_and_Ensemble_Methods.ipynb` & `MLMI/MLMI4/1_Non_Linear_Dimensionality_Reduction.ipynb` (spine: amortized Gaussian VAE, reparameterization trick, VI-as-AE unification)
  - `Part-IIB-Notes/4M24.tex` (Boltzmann **EBMs**, **Contrastive Divergence CD-$k$**, **Hyvärinen Score Matching**, **Sliced Score Matching**, Langevin generative sampling)
  - `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/lectures-notes-official/{week-8-deep-generative-models,week-10-deep-generative-models-part-two}.pdf` + `coursework-2/(Part 2) Variational auto-encoder.ipynb` (semi-supervised M2 VAE, Wake-Sleep / RWS, **GANs**, **Normalizing Flows**, Conv2d/ConvTranspose2d MNIST VAE)
  - `dl_for_computer_vision/vae.py` (conv VAE, transposed conv, 2D latent spiral)
- **Prerequisites:** `M12`, `M13`, `M14` + matrix trace, integration by parts (score matching), change-of-variables Jacobian (flows), Fisher divergence.
- **Pruned / Merged Duplicates:** Ultrasound DCGAN implementation (`MPHY0041/tutorials/synthesis/`) placed in `M27` (cross-referenced from `M15` GAN theory).

### `M16` — Classical & Projective Computer Vision
- **Primary Sources:**
  - `MLMI/4F12_Computer_Vision/{01_Introduction,02_Feature_Extraction_and_Description,03_Projection,04_Stereo_Vision_and_Multiview_Geometry}.ipynb` (spine: Canny/LoG, Harris Rayleigh quotient, scale space/SIFT, textons, pinhole $\mathbf{K}[\mathbf{R}|\mathbf{t}]$, homographies, QR calibration, cross-ratio, Essential/Fundamental 8-point, metric SVD reconstruction, cheirality)
  - `Part-IIB-Notes/4F12.tex` (conic projection, RANSAC 5-step mosaicing, bundle adjustment)
  - `ucl-machine-learning-msc/comp0137-machine-vision/` (`cs-labs/{02_PracticalMixGauss,06_Homographies,07_Condensation}`, `coursework-{1,2}/*`, `lecture-notes-official/{14..19}_*.pptx`) — RGB skin/apple MoG segmentation + ROC/AUC, DLT homography panorama, planar camera pose AR cube, 2D/4D Condensation particle filter + 4-corner tracking
- **Prerequisites:** `M01`, `M04`, `M10`, `M13` + skew-symmetric cross products, QR/SVD nullspace & $SO(3)$ Procrustes projection, projective $\mathbb{P}^2/\mathbb{P}^3$.
- **Pruned / Merged Duplicates:** `comp0137/coursework-{1,2}/` contain 10 byte-identical duplicate notebooks of `cs-labs/` — deduplicated into single clean lab specs. `comp0137/lecture-notes-official/{07_Modeling_Complex_Densities..11_Models_For_Chains_And_Trees}.pptx` & `melodie-v1/v2.pdf` merged behind `MLMI/4F12` (`07` has 1 `.emf` flagged).

### `M17` — Deep Computer Vision, Self-Supervised & Multimodal Vision
- **Primary Sources:**
  - `MLMI/4F12_Computer_Vision/05_Neural_Networks_for_Computer_Vision.ipynb` (spine: CNN weight tying, pooling, augmentation)
  - `dl_for_computer_vision/{lecture_notes_1,lecture_notes_2}.ipynb` (+ `filters,pooling,cnn,resnet,salience,yolo,facenet,adversarial,patch_clustering,clip,dino.py`) — `im2col`, AlexNet/ResNet/FCN-ResNet50, Grad-CAM, YOLO11n, FaceNet triplet loss, 2D Fourier INR, **ViT**, **OpenCLIP**, **DINOv2** ($\mathcal{L}_{\text{DINO}}, \mathcal{L}_{\text{iBOT}}$), VGGT survey
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0197 Applied Deep Learning/` (`Coursework/Task 2`, `Task 3` [ResNet-50 + MixUp on CIFAR-10], `Group Project/` [Oxford-IIIT Pet SSL patch-rotation U-Net pretraining + semi-supervised & multi-task segmentation])
  - `ucl-machine-learning-msc/comp0137-machine-vision/cs-labs/09_CNN/` (`Practical10.ipynb`, `ResNet18` transfer learning on Caltech Camera Traps)
- **Prerequisites:** `M14`, `M15`, `M16` + discrete 2D conv/`im2col`, metric triplet geometry, cosine similarity, ASPP/U-Net, IoU/F1.
- **Pruned / Merged Duplicates:** `comp0137/lecture-notes-official/{21..25}_*.pptx` (66 `.emf`/`.wmf` trapped equations) flagged `[IMAGE-TRAPPED / UNVERIFIED]` for chapter-time lookup; theory sourced from `dl_for_computer_vision` & `MLMI/4F12/05`. `dl_for_computer_vision` `networks/*.json` + `network_diagram.py` used only as figure-generation tooling note.

### `M18` — Sequence Models, Transformers, Statistical NLP & Information Retrieval
- **Primary Sources:**
  - `MLMI/4F10_Deep_Learning_and_Structured_Data/02_Neural_Networks.ipynb` & `Part-IIB-Notes/4F10.tex` (spine: RNN/GRU/LSTM/Highway, Dot/Additive Attention, **Transformer** MHSA/masked/cross-attention, teacher-forcing exposure bias)
  - `MLMI/MLMI8_Statistical_Machine_Translation/{1..4}_*.ipynb` (noisy-channel SMT, BLEU/METEOR/TER/HyTER, self-normalized softmax NMT, Bahdanau/Luong attention, Beam Search, IBM Models 1/2/4 & HMM EM word alignment)
  - `MLMI13/` (`Analysis,Classifiers,Corpora,Extensions,Lexicon,Statistics.py`, `practical.{py,ipynb}` — IMDB sentiment lexicon, smoothed NB, n-grams/POS, SVM, Doc2Vec, exact **Sign Test**)
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0084 Information Retrieval and Data Mining/Coursework 1/task{1..4}.py` (Zipf's Law, positional inverted index, TF-IDF cosine VSM, **Okapi BM25**, Dirichlet/Lidstone/Laplace Query Likelihood LMs)
  - `dl_for_computer_vision/lecture_notes_2.ipynb` + `rnn.py` + `transformers_model.py` (causal GPT, temperature/Top-K/Top-P/Beam Search, postcode OCR VLM)
  - `ucl-machine-learning-msc/comp0087-statistical-natural-language-processing/lecture-notes-official/week2-mt.pdf` (`QuantHaLL` MT hallucination evaluation guide)
- **Prerequisites:** `M03`, `M04`, `M10`, `M14` + scaled dot-product attention, Dirichlet–Multinomial smoothing, power laws, binomial Sign Test, BPTT.
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0087/lecture-notes-official/week1-nlp-basics.pdf` (47 pp scanned, 0 chars) flagged **`[UNVERIFIED / SKIPPED]`**. `comp0171/week-8-sequence-models.pdf` deduplicated behind `MLMI/4F10/02` + `Part-IIB/4F10.tex`. `UCL-MSc-DSML/COMP0084/Coursework 2/` empty 1B README (stub flagged).

### `M19` — Speech Processing, Weighted Automata & Multimodal Sequence Applications
- **Primary Sources:**
  - `MLMI/MLMI2_Speech_Recognition/{01_Introduction,02_Speech_Signal_Processing,03_HMM_Based_Speech_Recognition}.ipynb` (spine: WER, noisy-channel ASR, LPC/Yule–Walker/Levinson–Durbin, Mel/MFCC/PLP, HMM token passing & Viterbi training)
  - `MLMI/MLMI3_Weighted_Automata/Lecture_Summary.ipynb` (Chomsky hierarchy, WFSAs/WFSTs, semirings, weight pushing, composition $A\circ B\circ S\circ C\circ L\circ G$, **Expectation Semiring**, MBR training, Tropical matrix powers, Few Inference Functions theorem)
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0087 Statistical Natural Language Processing/` (IEMOCAP Multimodal Speech Emotion Recognition: frozen RoBERTa-large + Wav2Vec 2.0 + Self/Cross-Attention + Statistical Pooling)
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0162 Advanced Machine Learning in Finance/` (StockNet multimodal candlestick CNN/ResNet-50 + FinBERT tweets + Cross-Attention/Transformer/Hadamard fusion + MCC)
- **Prerequisites:** `M04`, `M10`, `M18` + Toeplitz recursion, semiring algebra, shortest-path DP, 16 kHz audio framing, MCC, temporal walk-forward splits.
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0087/README.md` (no code) deduplicated in favor of `UCL-MSc-DSML/COMP0087` 14-file PyTorch project. (`COMP0164` split to optional **Appendix A [`A01`]**.)

---

## Part V — Sequential Decision Making, RL & Causal Inference (`M20`–`M22`)

### `M20` — Optimal Control, LQR/$\mathcal{H}_2$/$\mathcal{H}_\infty$, LMIs & Model Predictive Control
- **Primary Sources:**
  - `Part-IIA-Notes/3F2-System and Control/` (`State-Space Models`, `Controllability and State Feedback`, `Observers`, `Root-Locus Analysis`, `Discrete-time Model.md`) — Jacobian linearisation, $e^{At}$, controllability/observability Gramians, Luenberger, Separation Principle, LQR/LQE AREs, Routh–Hurwitz, ZOH
  - `IIB-Notes/4F3-notes/detailed.tex` (primary for derivations; `main.tex` summary) — discrete/continuous DP, **HJB PDE**, CARE/DARE, $\mathcal{H}_2$/$\mathcal{H}_\infty$ via LFTs & dual plants, Bounded Real Lemma, synthesis **LMIs** (Schur complement), dense/sparse **MPC** with invariant sets & Lyapunov stability
- **Prerequisites:** `M01`, `M04`, `M05` + Cayley–Hamilton, Laplace/Parseval, Hardy $\mathcal{H}_2/\mathcal{H}_\infty$ norms, Schur complement/congruence, QP, Lyapunov stability.
- **Pruned / Merged Duplicates:** `IIB-Notes/4F3-notes/main.tex` duplicates `detailed.tex` (lacks 9 derivations + 2 appendix lemmas); `detailed.tex` chosen primary except RL chapter (identical, moved to `M21`).

### `M21` — Reinforcement Learning & Neurocomputational Decision Making
- **Primary Sources:**
  - `MLMI/MLMI7_Reinforcement_Learning_and_Decision_Making/Lecture_Summary.ipynb` (spine: MDPs, Bellman expectation/optimality, PI/VI, MC, TD(0), SARSA, Q-learning, Expected SARSA, Dyna-Q, Prioritised Sweeping)
  - `MLMI/4G3_Computational_Neuroscience/{0_Introduction,1_Reinforcement_Learning}.ipynb` (Marr's 3 levels, GPI, dopamine TD RPE, model-based vs habitual arbitration)
  - `IIB-Notes/4F3-notes/main.tex` (RL chapter: DQN w/ replay & target network, continuous-action Actor–Critic)
  - `Part-IIA-Notes/3G3-Introduction to Neuroscience/{Learning and Memory,Perception and Action}.md` (Rescorla–Wagner SGD, TD, Hodgkin–Huxley ODEs, Bayesian cue integration, SDT/ROC, Drift-Diffusion SDE)
  - `mlphysical/slides/l48-mlpw-08.pdf` + `_notebooks/06-02-multifidelity.ipynb` (Mountain Car direct vs dynamics-emulator BO vs RL framing)
- **Prerequisites:** `M02`, `M13`, `M20` + geometric series, conditional expectations, Euler–Maruyama SDEs, function approximation/SGD.
- **Pruned / Merged Duplicates:** `mlphysical/_lectures/04-02-reinforcement-learning.html` stub superseded by `l48-mlpw-08.pdf` + `MLMI7`. Mountain Car lab modernized from `gym` to `gymnasium`.

### `M22` — Game Theory, Multi-Agent Equilibria & Causal Inference
- **Primary Sources:**
  - `ucl-machine-learning-msc/comp0124-multi-agent-artificial-intelligence/computer-practicals/MAAI-lab{1..4}*.ipynb` (normal-form pure/mixed NE, Cournot/Stackelberg/BR dynamics, repeated IPD Markov chains & $P_0(I-\delta P)^{-1}r_i$, zero-sum minimax LP, support/vertex enumeration, **Lemke–Howson** complementary pivoting)
  - `mlphysical/slides/07-01-causal-inference.pdf` (regression vs causation, Simpson's paradox, confounders, Berkson's paradox, Average Treatment Effect)
  - `rap_wearables/4_Disease_Association_Analysis.Rmd` (applied epidemiology bridge: confounder vs mediator BMI sensitivity)
- **Prerequisites:** `M01`, `M02`, `M05`, `M21` + partial FOCs, backward induction, discrete Markov chains/Neumann series, LP/simplex pivoting, convex polyhedra.
- **Pruned / Merged Duplicates:** `comp0124` 7 official PDFs left `[UNVERIFIED / SKIPPED]` (labs contain rich embedded theory; `MAAI-lab2.ipynb` Cell 24 partial Lab 3 spoil stripped in guided guide).

---

## Part VI — Physical & Scientific ML (`M23`–`M24`)

### `M23` — Bayesian Optimization, Active Experimental Design & Probabilistic Numerics
- **Primary Sources:**
  - `mlphysical/notes/03_sequentialdecisionmaking.pdf` + `slides/l48-mlpw-06.pdf` (spine: EI closed form, TS, UCB, PI, Forrester & compound-kernel BO)
  - `mlphysical/_lectures/05-01-probabilistic-numerics.html` (lines 37–414 HTML comment!) + `slides/l48-mlpw-{07,09}.pdf` (aleatoric/epistemic/computational uncertainty, **Bayesian Quadrature** / Bayes–Hermite, GPLVM/Factor Analysis recap)
  - `mlphysical/assessment/bayesopt-notebook.ipynb`, `_notebooks/01-practical-one.ipynb`, `_notebooks/05-02-emukit-and-experimental-design.ipynb` (simple regret, Branin UQ, LHS DoE, **Uncertainty Sampling** & **IVR** — modernized to `GPyTorch`/`BoTorch`/`scipy.stats.qmc`)
  - `ucl-machine-learning-msc/comp0171-bayesian-deep-learning/lectures-notes-official/week-9-active-learning.pdf` `[PARTIAL OCR]` (entropy/mutual info/BALD `[Gal et al., 2017]`)
- **Prerequisites:** `M11`, `M12`, `M21` + truncated normal expectations ($\Phi,\phi$), Matérn differentiability, L-BFGS-B, Schur-complement variance reduction, linear functionals of GPs.
- **Pruned / Merged Duplicates:** `ucl-machine-learning-msc/comp0168/tutorial-notebooks/bayesian-optimization-tutorial.ipynb` (GPSS 2018 `GPy` skeleton) & `mlphysical/_notebooks/bayesopt-notebook.ipynb` (older org export) pruned against `01-practical-one` + `assessment/bayesopt-notebook.ipynb` (retaining dropped lengthscale-sweep cell idea). `comp0171/week-10-bayesian-optimization.pdf` (sparse visual cartoon deck) pruned. `l48-mlpw-09.pdf` substantially duplicates `07.pdf`.

### `M24` — Scientific Simulation, Emulation, Sensitivity Analysis, Multi-Fidelity GPs & Bioinformatics
- **Primary Sources:**
  - `mlphysical/_notebooks/{03-01-simulation,03-02-emulation,06-01-sensitivity-analysis,06-02-multifidelity}.ipynb` (cellular automata, ABC, CMB spherical GP `camb`/`healpy`, **6-compartment SEIR ODE** `solve_ivp`, **Hoeffding–Sobol ANOVA** $S_i/S_{T_i}$ on Ishigami & 4D Catapult, **Kennedy–O'Hagan** linear & **Perdikaris** nonlinear multi-fidelity GPs, **Deep GPs**, Mountain Car emulator BO)
  - `mlphysical/slides/{06-01-tti-explorer.pdf,2020-11-12-tti-explorer.pptx,2022-11-17_ice-sheet.pptx,2022-11-22_machine-learning-multiverse.pdf,2022-11-24_active-learning-in-the-real-world.pdf}` (TTI COVID-19 SA, 28-OMML-eq ice-sheet continuous multi-fidelity ED, ML multiverse BED, Secondmind motor calibration)
  - `ucl-machine-learning-msc/comp0082-bioinformatics/lecture-notes-official/{lec1..lec9,multisequence,protein-structure-prediction}.pdf` (bioinformatics/omics overview, PAM250/BLOSUM62, **Needleman–Wunsch / Smith–Waterman DP**, BLAST, **Profile HMMs / HMMER Plan 7**, protein LMs, **SICE/PSICOV**, AlphaFold1 vs AlphaFold2 **Evoformer**)
- **Prerequisites:** `M02`, `M10`, `M11`, `M18`, `M23` + coupled ODEs/RK45, Law of Total Variance/$L^2$ orthogonality, block multi-output GPs, Markov compositions, DP alignment & precision matrices.
- **Pruned / Merged Duplicates:** `mlphysical/_notebooks/02-practical-two.ipynb` (exact mirror of `06-01-sensitivity-analysis.ipynb`) and `04-01-emulation.ipynb` (legacy superset of `03-02` $\cup$ `05-02`) pruned. `mlphysical/_casestudies/*.html` (metadata/links only) folded into references. `comp0082` `lec6` pp. 1–45 overlaps `lec4`; 16 non-lecture PDFs (12 papers, 3 past papers, 1 CW) left `[UNVERIFIED / SKIPPED]`.

---

## Part VII — Medical Image Analysis & Healthcare Data Science (`M25`–`M28`)

### `M25` — Medical Imaging Physics, Classical Computing & Geometric Modeling
- **Primary Sources:**
  - `MPHY0030/tutorials/{augmented_reality,image_filtering,image_filtering_3d,maximum_intensity_projection,iterative_closest_point,statistical_motion_model}/` (Marching Cubes STL/AR, 2D spatial/edge/FFT filtering, separable 3D Gaussian, cone-beam MIP/DRR spherical rays, SVD **ICP** Kabsch/Procrustes alignment, Gram-matrix PCA **Statistical Motion Model** + TRUS fusion)
  - `MPHY0030/tutorials/legacy/{spatial_transformations,3d_slicer_jupyter}/` (2D homogeneous affine transforms & pull-back `interpn` on MNI152 MRI, 3D SlicerJupyter kernel)
  - `MPHY0030/tutorials/{intro_to_python_exercises,scientific_computing_exercises,legacy/scientific_computing,legacy/scientific_computing_2022}/` (compact NumPy/SciPy/medical-data hygiene warm-up)
- **Prerequisites:** `M01`, `M04`, `M08` + **new Medical Imaging Physics Bridge** (CT Hounsfield Units, windowing, T1/T2/cine-MR, TRUS/fetal ultrasound, X-ray DRR, `uint8`/`uint16`→`float32`, NIfTI/NRRD/GIPL headers, `RAS` vs `(z,y,x)` voxel spacing, spherical coords, $SO(3)$ SVD Procrustes).
- **Pruned / Merged Duplicates:** MATLAB `.m` duplicates (`script_ar.m`, `script_if3.m`, `script_mip.m`, `IterativeClosestPoint.m`, `statistical_motion_model/*.m`) kept only as read-only cross-reference (Python standardized as primary). `spatial_transformations/python/.ipynb_checkpoints/transformations-checkpoint.ipynb` (older 31-cell draft) excluded.

### `M26` — Classical & Deep Medical Image Registration
- **Primary Sources:**
  - `ipmi-registration/workshop_{1,2,3}/` (self-contained theory written for missing lectures: homogeneous composition, pull vs push resampling, SSD/MSD/NCC/entropy/**MI**/**NMI**, additive & **Diffeomorphic Demons**, $2\times 2$ Jacobian determinant $\det(J)\le 0$ folding diagnostics)
  - `MPHY0041/tutorials/registration/` (unsupervised 2D deformable **U-Net DDF** registration on head-and-neck CT, paired PyTorch `grid_sample` + TF 2.x `gather_nd`, bending energy & NCC)
  - `MPHY0043/tutorials/registration/registration_mednist.ipynb` (unsupervised 2D affine registration on MedNIST X-ray hands with **MONAI** `GlobalNet` + `Warp`)
- **Prerequisites:** `M04`, `M14`, `M17`, `M25` + multivariable calculus (image gradients $\nabla I$, Hessian/bending energy, Jacobian folding), information theory (joint histograms, Shannon entropy nats vs bits, MI/NMI), `[-1,1]` vs pixel coordinates.
- **Pruned / Merged Duplicates:** `MPHY0030/legacy/spatial_transformations` affine basics taught once in `M25` (cross-referenced, not duplicated). `ipmi-registration/workshop_2/.ipynb_checkpoints/registration_workshop_2-checkpoint.ipynb` (byte-identical) excluded. Self-contained W2–W3 solution checks authored (locked decision #3).

### `M27` — Deep Learning for Medical Imaging & Surgical AI
- **Primary Sources:**
  - `MPHY0041/tutorials/{classification,segmentation,synthesis}/` + `cw/data.py` (4-class 2D fetal US CNN/ResNet, **3D prostate MRI U-Net & TF 2.x 3D Residual U-Net** on PROMISE12 w/ soft Dice, unconditional fetal US **DCGAN**, self-contained **13-organ abdominal CT** segmentation coursework brief for `abdct.zip`)
  - `MPHY0043/tutorials/{gesture,segmentation,pointset}/` (JIGSAWS 3-class surgical skill **3D CNN** video-only, MSD `Task09_Spleen` CT end-to-end **MONAI** 3D residual U-Net pipeline w/ HU windowing & sliding-window inference, **Keras 3 PointNet** 3-class prostate mesh motion classification pulling `MPHY0030` meshes)
  - `MPHY0030/tutorials/legacy/pytorch_parallel_computing/` + `cw/` (2D brain-tumor MRI U-Net/DeepLabv3/FCN baseline + self-contained **3D TRUS prostate segmentation** coursework brief for `case001_trus.zip` & `image/label_train00.npy`)
- **Prerequisites:** `M14`, `M15`, `M17`, `M25`, `M26` + HU windowing, `RAS` orientation, anisotropic resampling, soft Dice vs CE, 3D video tensors, PointNet orthogonal regularizer, PyTorch 2.x & TF 2.16–2.17/Keras 3.
- **Pruned / Merged Duplicates:** `MPHY0043/tutorials/regression/` (intro polynomial/OR-gate) pruned as redundant with `M06`. `MPHY0043/tutorials/scopic/readme.md` (4-line stub; zero code) flagged `[MISSING CODE — STUB ONLY]`. Both PyTorch and TF 2.x variants retained in `MPHY0041` labs for multi-framework parity.

### `M28` — Clinical Biostatistics, Literate R Workflows & Population-Scale Wearables Epidemiology
- **Primary Sources:**
  - `MSt-Healthcare-Data-Science/` (`C4M3 syntax/ICE_Health_C4_M3_5.2–5.9*.Rmd` [ZIP tails stripped!], `Introduction to R/`, `M2 practical/CVD_Practical.Rmd`, `RMarkdown template/`, `Datasets/` schemas: Kaggle CVD/Heart Attack, COVID-MS, NHS HES artificial APC/A&E)
  - `rap_wearables/` (`1_Extract_Data.ipynb` PySpark/`dxdata`/`dxpy`, `2_Further_Prep_in_R.Rmd`, `3_Explore_Accelerometer_Data.Rmd`, `4_Disease_Association_Analysis.Rmd`) — UK Biobank RAP extraction, ICD-9/ICD-10 (`I20`–`I25`, `I60`–`I69`, `410`–`414`, `430`–`438`), Doherty et al. (2017) QC, Axivity AX3 5-s epochs, **Cox PH** (dual timescales, left truncation), **Schoenfeld residuals** (`cox.zph`), `strata(sex)`, BMI confounder/mediator sensitivity
- **Prerequisites:** `M03`, `M22` + **new R/Tidyverse & Epidemiology Bridge** (`<-`, `%>%`, `cut(..., right=...)`, `data.table`, `ggplot2`, RMarkdown; Welch's *t*-test vs Mann–Whitney U, χ² vs Fisher exact, **OR vs RR non-collapsibility pitfall**, censoring/left truncation, Cox PH, NHS HES/ICD coding, UKB selection bias, k-anonymity/ℓ-diversity).
- **Pruned / Merged Duplicates:** Duplicate knitted HTMLs (`R-Intro.html`, `MSt HealthCare Data - Cambridge ICE.html`) verified as pandoc outputs of `.Rmd` sources and not duplicated. Raw triaxial ENMO/MVPA formulas noted as absent (bridge equation added). All R labs standardized on **JupyterLab (R kernel)** (locked decision #4).

---

## Appendix A — Quantitative & Digital Finance Capstone *(optional)* (`A01`)

### `A01` — Quantitative & Digital Finance Capstone
- **Primary Sources:**
  - `UCL-MSc-Data-Science-and-Machine-Learning/COMP0164 Digital Finance/Group Project/Solution.ipynb` (WACC/CAPM, Hamada unlevering/relevering, FCF/NPV/IRR, 2-stage DDM/PVGO, spot-rate bootstrapping, callable/putable binomial bond tree, futures no-arbitrage, **Black–Scholes–Merton**, **Cox–Ross–Rubinstein** binomial tree, butterfly spread, Markowitz MPT / Max Sharpe via `PyPortfolioOpt`, actuarial mortality tables `2015 VBT`)
- **Prerequisites:** `M02`, `M03`, `M05` + discounting/root finding, normal CDF, discrete risk-neutral pricing, quadratic portfolio optimization, actuarial survival probabilities.
- **Pruned / Merged Duplicates:** `COMP0164` FinTech/InsurTech essays pruned; 11 PDFs (GP brief, 8 weekly lecture PDFs, 2 Take Home Exams) left `[UNVERIFIED / SKIPPED]`; missing `2015-vbt-unismoke-alb-anb.xlsx` noted.

---

## 19-Repo Reconciliation Table (Zero Orphaned Topics Check)

| # | Repository | Cluster | Primary Mapped `Mxx` Modules | Pruned / Merged Disposition | `[UNVERIFIED / SKIPPED]` & Flags | Status |
|---:|---|---:|---|---|---|---|
| 1 | `Maths-for-ML` | C1 | `M02`, `M03`, `M05`, `M09`, `M14` | Primary prerequisite bridge (`optimisation`, `probability`, `statistics`, `backprop`, CW2) | 36 assets (2 PDFs, 31 figs, 1 `.csv`, `.bib`, `.gitignore`); LA/Geom/Calc deferred to 2027 upstream | Mapped (0 orphans) |
| 2 | `Part-IIA-Notes` | C1 | `M01`, `M02`, `M03`, `M04`, `M05`, `M20`, `M21` | Primary bridge (`3M1`, `3F1`, `3F2`, `3F3`, `3F7`, `3G3`); `3F8` folded into `M06/M08/M09/M10` | `3C6`, `3G2`, `3F1/L16_handout.pdf` (7 PDF-only stubs, ~140 MB) + 133 PNGs | Mapped (0 orphans) |
| 3 | `MLMI` | C1 | `M01`, `M04`, `M05`, `M06`–`M19`, `M21` | **Primary textbook spine** (all 11 modules + `Mathematics_Review.ipynb`) | 161 PNGs (core eqs/algos in `4F13/02` & `MLMI7`), 6 PPTX (incl. 2 `~$` locks); 0 executable cells | Mapped (0 orphans) |
| 4 | `mphil-intro-module` | C1 | `M06`, `M08`, `M09`, `M12` | Interactive intro labs (`intro_to_inference`, `regression`, `classification`, `clustering_and_em`) | 110 binary/img/data/PDF assets; 2 broken links (`classification_regularisation`, `dimension_intro`) | Mapped (0 orphans) |
| 5 | `4f13-courseworks` | C1 | `M11` | `2627/cw1` GP lab (modernized to `GPyTorch`); `2526/cw1` byte-identical `gp.py` deduped | Runtime `cw1a.mat`, `cw1e.mat` fetched via `wget` | Mapped (0 orphans) |
| 6 | `Part-IIB-Notes` | C1 | `M01`, `M02`, `M07`, `M08`, `M13`, `M14`, `M15`, `M16`, `M18` | Advanced non-redundant theory (`4F7_inference`, `4F7_networks`, `4F10`, `4F12`, `4F14`, `4M24`) | 6 compiled PDFs, 50 PNGs (all `.tex` read in full) | Mapped (0 orphans) |
| 7 | `IIB-Notes` | C1 | `M03`, `M04`, `M05`, `M13`, `M20`, `M21` | Advanced non-redundant theory (`4F3/detailed`, `4F5`, `4F7`, KKT from `4F10`); `4F3/main` & `4F10` body deduped | 9 PDFs (incl. 4 mirrors), 31 PNGs, 0-B `Icon` | Mapped (0 orphans) |
| 8 | `ucl-machine-learning-msc` | C2 | `M05`, `M06`, `M07`, `M10`, `M11`, `M12`, `M13`, `M14`, `M15`, `M16`, `M17`, `M18`, `M22`, `M23`, `M24` | Non-redundant labs/theory (`comp0078` 24–25, `comp0082`, `comp0086`, `comp0087` w2, `comp0124`, `comp0137`, `comp0168` proto, `comp0171`, `comp0197`); 6 corrupted `comp0168` HTML excluded | **`comp0087/week1-nlp-basics.pdf` (47 pp scanned, 0 chars)**; **67 `.emf`/`.wmf` in `comp0137` (`07,21–25`)**; `comp0171` W9 partial OCR (2 PDFs); 74 out-of-scope PDFs; 196 imgs; 65 bins; 96 `__MACOSX` | Mapped (0 orphans) |
| 9 | `UCL-MSc-Data-Science-and-Machine-Learning` | C2 | `M03`, `M06`, `M07`, `M08`, `M17`, `M18`, `M19`, `A01` | Unique projects/modules (`COMP0078` CW2 P2–3, `COMP0081`, `COMP0084`, `COMP0087` SER, `COMP0162`, `COMP0164` → App. A, `COMP0197` T2/T3/GP, `STAT0032`); CW1/T1 deduped | **104 out-of-scope PDFs**; 4 inline PNGs (`COMP0078`×2, `STAT0032`×2); 2 CIFAR PNGs; 5 datasets; `COMP0081`/`COMP0084` CW2 missing code | Mapped (0 orphans) |
| 10 | `mlphysical` | C2 | `M09`, `M10`, `M11`, `M21`, `M22`, `M23`, `M24` | Primary SciML/GP/BO/SA/Multi-fidelity source (`02-practical-two`, `04-01-emulation`, `_notebooks/bayesopt` deduped) | 294 imgs/media, 20 bins; Beamer overlay visual decks; `05-01-probabilistic-numerics.html` hidden in HTML comment | Mapped (0 orphans) |
| 11 | `dl_for_computer_vision` | C2 | `M14`, `M15`, `M17`, `M18` | Modern visual DL demos (`lecture_notes_0..2`, 22 `.py` modules) | 92 imgs (incl. `im2col.svg`, `conv_mult.svg`, `mhsa_lookahead.svg`); **`api_key.txt` secret skipped** | Mapped (0 orphans) |
| 12 | `MLMI13` | C2 | `M18` | Cambridge MLMI13 sentiment analysis practical (Q0–Q8 + exact Sign Test) | 4,005 corpus files (`data/reviews`, `sent_lexicon`, archives) + 6 checkpoints | Mapped (0 orphans) |
| 13 | `4M24` | C2 | `M02`, `M07`, `M13` | Companion computational-stats MCMC/pCN/MALA/PT demos (`L1–3,5–8,10–12,14`) | 24 checkpoints (checked: no `L4/9/13`), 1 PNG (`img/sm.png`) | Mapped (0 orphans) |
| 14 | `MPHY0030` | C3 | `M25`, `M27` (warm-up refs `M01`/`M06`) | Classical med-imaging, ICP, SMM, Slicer, 2D brain-tumor U-Net & TRUS CW; MATLAB `.m` kept read-only | 15 medical/bin (incl. `case001_trus.zip`→`.gipl`), 5 CSV/tabs, 19 media, 1 old ckpt, 1 `.gitkeep`; **`cw/` missing brief** | Mapped (0 orphans) |
| 15 | `MPHY0041` | C3 | `M26`, `M27` (DCGAN ref from `M15`) | Paired PT+TF 2.x med-imaging tutorials (fetal US, PROMISE12 3D U-Net, CT DDF reg, US DCGAN) + 13-organ CT CW | 5 media in `docs/media/`; **`cw/` missing brief** | Mapped (0 orphans) |
| 16 | `MPHY0043` | C3 | `M26`, `M27` | Surgical AI tutorials (JIGSAWS 3D CNN, MONAI spleen CT & MedNIST reg, Keras 3 PointNet); `regression/` deduped to `M06` | 5 media; **`tutorials/scopic/` 4-line stub (no code)** | Mapped (0 orphans) |
| 17 | `ipmi-registration` | C3 | `M26` | Classical registration W1–W3 (transforms, metrics, Demons, Diffeomorphic Demons, Jacobian) | 14 images (8 visually checked: 0 eqs trapped), 1 identical ckpt; **W2–W3 solutions & theory missing** | Mapped (0 orphans) |
| 18 | `MSt-Healthcare-Data-Science` | C3 | `M28` | Literate RMarkdown, tidyverse, CVD practical, NHS HES/ICD-10/COVID-MS schemas; HTML mirrors deduped | 33 tabular (5 schemas checked, 28 HES skipped); **8 `C4M3/*.Rmd` ZIP tails**; **`COVID-MS` SHA-256 fail** | Mapped (0 orphans) |
| 19 | `rap_wearables` | C3 | `M22` (confounding), `M28` | UKB RAP PySpark + R Axivity AX3 accelerometry & Cox PH survival pipeline (JupyterLab R kernel) | 0 skipped (11/11 read); raw ENMO/MVPA formulas absent; Oxford Academic Use Licence | Mapped (0 orphans) |

**Totals Verified:** `7 (C1) + 6 (C2) + 6 (C3) = 19 repositories` · `28 modules (M01–M28) + 1 Appendix (A01)` · `0 orphaned topics`.
