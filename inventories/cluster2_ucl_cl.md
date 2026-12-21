# Cluster 2 Deep Content Inventory: UCL MSc & Cambridge Computer Lab / Engineering Repositories

> **Scope:** Read-only deep content audit of 6 Cluster 2 repositories (`ucl-machine-learning-msc`, `UCL-MSc-Data-Science-and-Machine-Learning`, `mlphysical`, `dl_for_computer_vision`, `MLMI13`, `4M24`).  
> **Policy Compliance (`AGENTS.md`):** No textbook chapters drafted here. Zero fabricated coverage of skipped PDFs/PPTXs/images/binaries. Every live code bug, mathematical typo, corrupted file, and image-trapped equation is explicitly flagged for remediation before chapter/lab drafting.

---

## 1. Master File-Count Audit (Read vs. Skipped)

Across all 6 repositories (excluding `.git/`), there are **5,470 files**. Every file is accounted for below:

| Repository | Total Files | Readable Read | Corrupted HTML Read | JSON Audited | PDFs Skipped | PPTXs Skipped | Images / Media Skipped | Datasets / Binaries / Other Skipped | `.ipynb_checkpoints` Skipped | `__MACOSX` Forks Skipped | Secret Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ucl-machine-learning-msc` | 613 | 110* | 6 | 0 | 120 | 20 | 196 | 65 | 0 | 96 | 0 |
| `UCL-MSc-Data-Science-and-Machine-Learning` | 211 | 100 | 0 | 0 | 104 | 0 | 2† | 5 | 0 | 0 | 0 |
| `mlphysical` | 438 | 100‡ | 0 | 0 | 22 | 2 | 294 | 20 | 0 | 0 | 0 |
| `dl_for_computer_vision` | 150 | 31 | 0 | 26 | 0 | 0 | 92 | 0 | 0 | 0 | 1 (`api_key.txt`) |
| `MLMI13` | 4,020 | 9 | 0 | 0 | 0 | 0 | 0 | 4,005 | 6 | 0 | 0 |
| `4M24` | 38 | 13 | 0 | 0 | 0 | 0 | 1 | 0 | 24§ | 0 | 0 |
| **TOTAL** | **5,470** | **363** | **6** | **26** | **246** | **22** | **585** | **4,095** | **30** | **96** | **1** |

\* In `ucl-machine-learning-msc`, 10 of the 110 readable files are byte-identical duplicates of `comp0137/cs-labs/` notebooks copied into `comp0137/coursework-1/` and `coursework-2/`. The 96 `__MACOSX`/`._*` AppleDouble forks all reside in `comp0137/cs-labs/` (1 of which has a `.pdf` suffix, explaining 120 real PDFs vs. 121 raw `.pdf` paths).  
† The 2 standalone `.png` files in `UCL-MSc-Data-Science-and-Machine-Learning` (`COMP0197/Coursework/Task 2/mixup.png`, `result.png`) were also inspected to confirm they are pure CIFAR-10 image grids with no trapped equations.  
‡ Plus `_lamd/lectures.csv` and `_lamd/worksheets.csv` verified directly.  
§ All 24 `.ipynb_checkpoints` in `4M24` were checked for metadata: all are older drafts of the 12 top-level notebooks plus 3 figure/convergence scratch notebooks (`Figure_IS`, `Figure_MC`, `Lecture_3_convergence`); no missing lectures (Lectures 4, 9, 13) exist in checkpoints.

### Ground-Truth Technology & Format Inventory (Zero Fabrication Check)
- **`.tex` files:** **0** across all 6 repositories.
- **`.R` / `.Rmd` files:** **0** across all 6 repositories (even `STAT0032` is 100% Python).
- **TensorFlow / Keras code:** **0** across all 6 repositories.
- **Actual languages & libraries present:**
  - **Python 3** (and legacy Python 2 `print` statements in `comp0168/gaussian-process-tutorial.ipynb`): `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`, `torch`, `torchvision`, `torchnet`, `gpytorch`, `segmentation_models_pytorch`, `transformers` (HuggingFace), `open_clip`, `ultralytics` (YOLO), `jax`, `GPy`, `emukit`, `deepgp`, `pyDOE`, `gym`, `camb`, `healpy`, `nltk`, `gensim`, `librosa`, `cv2` (OpenCV), `PIL` (Pillow), `skimage`, `nashpy`, `sympy`, `numpy_financial`, `yfinance`, `pandas_datareader`, `pypfopt`, `mplfinance`, `wquantiles`, `drawsvg`, `ipywidgets`.
  - **MATLAB (`.m`):** **2** files only (`ucl-machine-learning-msc/comp0086/summative/ssm_kalman.m` and `comp0137/coursework-1/apple_photos/LoadApplesScript.m`).
  - **HTML/Jekyll/Org/Shell:** `mlphysical` site & `lamd` build pipeline.

---

## 2. Cross-Repository Overlap & De-Duplication Map

Per `AGENTS.md`, Cambridge MLMI serves as the textbook spine. Cluster 2 contributes the following **unique (non-redundant) material** and contains the following **internal overlaps**:

| Overlap / Unique Axis | Details |
|---|---|
| **UCL `COMP0078` (in both UCL repos)** | Both contain CW1 (polynomial/sine OLS, Boston Housing KRR, synthetic 3-NN $k(m)$ scaling) and CW2 Part 1 (OvA & OvO Kernel Perceptron on USPS digits). **`UCL-MSc-DSML` uniquely adds** CW2 Part 2 (Graph Laplacian Interpolation / LKI) and Part 3 (Sparse Concept Sample Complexity: LS vs Perceptron vs Winnow vs 1-NN + Hoeffding bound). |
| **UCL `COMP0087` (in both UCL repos)** | `ucl-machine-learning-msc` has only a README + 2 PDFs. **`UCL-MSc-DSML` uniquely provides** a complete 14-file PyTorch multimodal Speech Emotion Recognition project (RoBERTa-large + Wav2Vec 2.0 + Self/Cross-Attention + Statistical Pooling on IEMOCAP). |
| **UCL `COMP0197` (in both UCL repos)** | Both have Task 1 (polynomial regression in PyTorch). **`ucl-machine-learning-msc` (2024–25) uniquely has** Task 1a (differentiable order-selection mixture) and Task 2 (Convolutional Extreme Learning Machines + MixUp + Ensembles + incremental Ridge LS on CIFAR-10). **`UCL-MSc-DSML` (2022–23) uniquely has** Task 2/3 (ResNet-50 + MixUp on CIFAR-10) and a 15-file Group Project (Oxford-IIIT Pet SSL patch-rotation U-Net pretraining + semi-supervised/multi-task segmentation). |
| **GP & Bayesian Optimization (`mlphysical` vs `comp0168` vs `comp0171` vs `comp0137`)** | `mlphysical` (Cambridge L48) is the primary deep source for GP emulation, Cholesky/GPyTorch practical GPs, Bayesian Optimization (Thompson Sampling, EI, Matérn kernels, regret), Active Experimental Design (US, IVR), Hoeffding–Sobol sensitivity analysis, Multi-Fidelity GPs (Kennedy–O'Hagan & Perdikaris), Deep GPs, and Probabilistic Numerics (Bayesian Quadrature). `comp0168` overlaps heavily on GPSS GPy/BO tutorials (and adds Prototypical Networks + Meta-Logistic Regression). `comp0171` adds NN-GP & NTK connections plus SGLD/Laplace/VAE Bayesian DL. |
| **Unique non-MLMI-spine domains in Cluster 2** | (1) **Measure-theoretic & infinite-dimensional MCMC** (`4M24`: Lebesgue/Riemann, Kakutani Gaussian measure dichotomy, pCN vs GRW in function space, ULA bias vs MALA, Parallel Tempering); (2) **Game Theory & Algorithmic Equilibria** (`comp0124`: Cournot/Stackelberg, IPD Markov chains, zero-sum LP, support/vertex enumeration, Lemke–Howson); (3) **Probabilistic Computer Vision & Projective Geometry** (`comp0137`: Prince's generative vision, MoG EM, Viterbi stereo MRF, DLT homographies, planar camera pose, Condensation AR particle filter); (4) **Modern Visual Deep Learning Demos** (`dl_for_computer_vision`: interactive MLP→CNN→FCN→VAE→Grad-CAM→YOLO→FaceNet→ViT→GPT→OCR VLM→CLIP→DINOv2); (5) **Classical IR, Financial ML & Frequentist Stats** (`COMP0084`, `COMP0162`, `COMP0164`, `STAT0032`); (6) **Cambridge MLMI13 Sentiment Practical** (lexicon, smoothed NB, n-grams, POS, SVM, Doc2Vec, Sign Test). |

---

## 3. Repository 1: `ucl-machine-learning-msc`

- **Cohort:** UCL MSc Machine Learning (2024–25).
- **Root `README.md`:** Module index linking UCL catalogue pages (typo L33: `"screne analysis"`).

### 3.1 `comp0078-supervised-learning` (8 readable: 1 `.md`, 7 `.ipynb`; 31 skipped: 27 `.pdf`, 1 `.csv`, 3 `.dat`)
- **Files Read (all completed student CW solutions):**
  - `coursework-1/1.1-linear-regression.ipynb`
  - `coursework-1/1.2-filtered-boston-housing-and-kernels.ipynb`
  - `coursework-1/1.3-kernelised-ridge-regression.ipynb`
  - `coursework-1/2.1-k-nearest-neighbors.ipynb`
  - `coursework-2/OvA-gaussian-kernel.ipynb`
  - `coursework-2/OvA-polynomial-kernel.ipynb`
  - `coursework-2/OvO-polynomial-kernel.ipynb`
- **Core Concepts & Derivations Present:**
  - **Primal OLS & Basis Expansion (`1.1`):** Normal equations $\mathbf{\Phi}^\top \mathbf{\Phi}\mathbf{w} = \mathbf{\Phi}^\top \mathbf{y}$ and pseudoinverse $(\mathbf{\Phi}^\top\mathbf{\Phi})^+\mathbf{\Phi}^\top\mathbf{y}$; monomial basis $\phi_d(x)=x^d$ ($d=0\dots k-1$) vs. Fourier-sine basis $\phi_n(x)=\sin(n\pi x)$ ($n=1\dots k$) on $g_\sigma(x)=\sin^2(2\pi x)+\epsilon$, $\epsilon\sim\mathcal{N}(0,0.07^2)$, $|S|=30, |T|=1000$, comparing $\ln(\text{MSE})$ over $k\in\{1\dots 18\}$ across 100 runs.
  - **Linear Baselines & Dual Kernel Ridge Regression (`1.2`, `1.3`):** Naive constant, univariate, and full 12-feature OLS on `Boston-filtered.csv` (20 random 2/3–1/3 splits); RBF kernel $K(x_i,x_j)=\exp(-\|x_i-x_j\|_2^2/(2\sigma^2))$ via $\|x_i\|^2+\|x_j\|^2-2x_i^\top x_j$; dual KRR $(K_{\text{train}}+\gamma I)\alpha = y_{\text{train}}$ with 5-fold CV grid over $\gamma\in\{2^{-40}\dots 2^{-26}\}$, $\sigma\in\{2^7, 2^{7.5}\dots 2^{13}\}$.
  - **$k$-NN Consistency & Bayes Risk (`2.1`):** Random 3-NN concept $h_{S,3}$ over 100 uniform centers in $[0,1]^2$, 20% uniform label flip (Bayes risk $=0.10$); Protocol A (generalization error vs. $k\in\{1\dots 49\}$ at $m=4000$) and Protocol B (optimal $k^*(m)$ vs. $m\in\{100, 500\dots 4000\}$).
  - **Multiclass Kernel Perceptron — OvA & OvO (`OvA-*`, `OvO-*`):** Dual mistake-driven perceptron $\alpha \in \mathbb{R}^{C\times N}$ on USPS 16×16 digits (`zipcombo.dat`, 9,298 × 256) with Gaussian kernel $\exp(-c\|x-y\|^2)$, homogeneous polynomial $(x^\top y)^d$ (OvA), and inhomogeneous polynomial $(x^\top y+1)^d$ (OvO, 45 pairwise classifiers + majority vote); 20 outer 80/20 splits with inner 5-fold CV, 10×10 confusion matrix, and 5 hardest-to-classify digits.
- **Math Prerequisites:** Pseudoinverse & Vandermonde conditioning, dual Representer Theorem / Mercer kernels, ridge regularization, $k$-fold / nested cross-validation, order statistics, Bayes risk under label noise.
- **Key Notation:** $\Phi, w, k, g_\sigma(x), \epsilon, K_{\text{train}}, K_{\text{test}}, \alpha, \gamma, \sigma, h_{S,v}, m, c, c^*, d, d^*$.
- **Coursework/Libraries:** Completed Python solutions (`numpy`, `pandas`, `matplotlib`, `scipy.spatial.distance`, `tqdm`, `tabulate`).
- **Source Errata & Live Bugs:**
  - **`OvA-polynomial-kernel.ipynb` (CRITICAL — UNRUNNABLE):** Live `SyntaxError` (`keyword argument repeated: kernel_param`) in Cells 9, 13, 15 (should be `kernel_type='p', kernel_param=...`) AND live `TypeError` in Cells 9, 13, 15 passing wrong kwargs (`training_ratio`, `ratio`, `random_ratio`, `seed`) to `train_test_split`.
  - **`OvO-polynomial-kernel.ipynb`:** Live `TypeError` in Cell 8 (`seed=` vs `random_seed=`); **algorithmic bug** in Cell 2 `train()` updating all 9 pairwise classifiers involving `label` whenever majority vote fails (even correct pairs) and none when majority vote succeeds; class-index assumption `0..C-1` crashes on `{1,2,3}`; `np.random.seed(None)` resets RNG.
  - **`OvA-gaussian-kernel.ipynb` & `OvA-polynomial-kernel.ipynb`:** Reporting bug multiplies mean error by `100` (to `%`) without multiplying std by `100` (reports `± 0.0045` instead of `± 0.45%`); `cross_validation_splits` drops `N % folds` tail samples.
  - **`1.3-kernelised-ridge-regression.ipynb`:** Unpaired CV bug (re-shuffles 5 folds inside every `(gamma, sigma)` iteration); uses $(K+\gamma I)\alpha=y$ rather than $(K+\ell\gamma I)\alpha=y$; duplicates `naive_regression` `(N,1)` vs `(N,)` broadcasting bug from `1.2` (`1.2` filename also falsely says `and-kernels`).
  - **`1.1-linear-regression.ipynb`:** `pinv(X.T @ X)` squares Vandermonde condition number.
  - **`2.1-k-nearest-neighbors.ipynb`:** Legend labels `y==1` as `'label 0 (Blue)'`; Protocol A stdout stops at `k=7`, Protocol B has 0 outputs; unused `prob_heads` parameter.
- **Skipped Files (31):** 4 datasets (`Boston-filtered.csv`, `zipcombo.dat`, `dtrain123.dat`, `dtest123.dat`) + 27 PDFs (4 CW questions/reports, 2 personal notes/cheatsheet, 9 official lecture notes [Week 9 missing], 3 past papers 2022–24, 9 weekly exercise PDFs).

### 3.2 `comp0082-bioinformatics` (1 readable: `README.md`; 27 skipped: 27 `.pdf`)
- **Readable Content:** `README.md` only (links to external GitHub repo for protein subcellular localization coursework). **Zero readable code, notebooks, or derivations.**
- **Errata:** `README.md` L18 filename mismatch (`lec4-genomes-and-biological-data.pdf` vs actual `...database.pdf`); omits `lec7`–`lec9`, `multisequence.pdf`, `protein-structure-prediction.pdf`, 12 papers, and 3 past papers.
- **Skipped Files (27 PDFs):** 1 CW brief, 11 lecture PDFs, 12 research papers, 3 past papers (2022–24).

### 3.3 `comp0086-probabilistic-unsupervised-learning` (11 readable: 3 `.py`, 1 `.m`, 7 `.txt` datasets; 7 skipped: 7 `.pdf`)
- **Files Read:**
  - `summative/bindigit.py` (starter visualization for `binarydigits.txt`, $100 \times 64$ binary $8\times 8$ digits).
  - `summative/ssm_kalman.py` & `summative/ssm_kalman.m` (official Python & MATLAB LGSSM Kalman filter + Rauch–Tung–Striebel smoother + lag-one covariance).
  - `summative/gibbs_sampler.py` (partially-attempted broken student LDA Gibbs / Collapsed Gibbs sampler).
  - 7 `.txt` datasets: `binarydigits.txt` (100×64), `geyser.txt` (295×2 Old Faithful), `ssm_spins.txt` & `ssm_spins_test.txt` (1000×5), `symbols.txt` (53 chars), `message.txt` (1,445B Great Gatsby substitution ciphertext), `war_and_peace.txt` (3.29 MB English corpus for MCMC decryption).
- **Core Concepts & Derivations Present:**
  - **LGSSM Exact Inference (`ssm_kalman.py/.m`):** Latent state $y_t = A y_{t-1} + \eta_t$ ($\eta_t\sim\mathcal{N}(0,Q)$), observation $x_t = C y_t + \epsilon_t$ ($\epsilon_t\sim\mathcal{N}(0,R)$). Forward Kalman filter: innovation $e_t = x_t - C\hat{y}_t^{t-1}$, $S_t = C V_t^{t-1} C^\top + R$, log-likelihood $-\frac{1}{2}(\log|2\pi S_t| + e_t^\top S_t^{-1}e_t)$, gain $K_t = V_t^{t-1}C^\top S_t^{-1}$, symmetrized $V_t^t$. Backward RTS smoother: $J_t = V_t^t A^\top(A V_t^t A^\top+Q)^{-1}$, smoothed $(\hat{y}_t^T, V_t^T)$, and lag-one cross-covariance $V_{t+1,t}^T$ for EM E-step.
  - **LDA Blocked & Collapsed Gibbs (`gibbs_sampler.py`):** $\theta_d\sim\mathrm{Dir}(\alpha)$, $\phi_k\sim\mathrm{Dir}(\beta)$, $p(z_{id}=k|x_{id}=w,\theta,\phi)\propto \theta_{dk}\phi_{kw}$ (collapsed `update_params`/`update_loglike` left as `pass`).
- **Math Prerequisites:** Multivariate Gaussian conditioning/marginalization, Cholesky / `slogdet`, state-space graphical models, EM sufficient statistics, Dirichlet–Multinomial conjugacy, Gamma function $\ln\Gamma$, blocked vs. collapsed Gibbs MCMC.
- **Key Notation:** $A, Q, C, R, y_0, Q_0, \hat{y}_t^t, V_t^t, \hat{y}_t^T, V_t^T, K_t, J_t, V_{\text{joint}}$; $A_{dk}, B_{kw}, \theta_{dk}, \phi_{kw}, \alpha, \beta$.
- **Coursework/Libraries:** Python (`numpy`, `pandas`, `scipy.special.gammaln`, `matplotlib`, `seaborn`) + MATLAB (`ssm_kalman.m`).
- **Source Errata & Live Bugs:**
  - **`gibbs_sampler.py` (UNRUNNABLE — 9 bugs):** (1–2) Undefined `self.doc_topic_counts`, `self.topic_word_counts`, `self.doc_lengths`, `self.documents`, `self.z`; (3) `A_dk_test`/`B_kw_test` incremented from train data; (4) `def get_loglike` indented *inside* `update_loglike`; (5) undefined `self.loglike_history`; (6) **math bug** in `update_loglike`: wrong sign (`+ gammaln`) and missing $K, W$ multipliers (`alpha` instead of `K*alpha`, `beta` instead of `W*beta`); (7) ignores `self.rand_gen`; (8) `GibbsSamplerCollapsed` unimplemented (`pass`); (9) missing `./toyexample.data` and broken mask `phi * [phi > 1e-2]`.
  - **`ssm_kalman.py`:** Assert message L42 prints `(d, k)` instead of `(d, d)`; `V_joint[-1]` permanently zero-padded; typo `"innovariations"`; `ssm_spins.txt` requires transpose before calling.
  - **`bindigit.py`:** Misspells `"Zoubin Gahramani"`.
- **Skipped Files (7 PDFs):** `comp0086-lecture-slides.pdf`, 4 past exams (2018–21), `comp0086-summative-questions.pdf`, `comp0086-summative-report.pdf`.

### 3.4 `comp0087-statistical-natural-language-processing` (1 readable: `README.md`; 2 skipped: 2 `.pdf`)
- **Readable Content:** `README.md` only (links external RAG-biomedical-QnA repo). **Zero readable code or derivations.**
- **Skipped Files (2 PDFs):** `week1-nlp-basics.pdf`, `week2-mt.pdf`.

### 3.5 `comp0124-multi-agent-artificial-intelligence` (5 readable: 1 `.md`, 4 `.ipynb`; 7 skipped: 7 `.pdf`)
- **Files Read (official skeleton/practical notebooks with rich embedded theory):**
  - `computer-practicals/MAAI-lab1-game-theory.ipynb`
  - `computer-practicals/MAAI-lab2.ipynb` (graded coursework template with `[X Marks]`)
  - `computer-practicals/MAAI-lab3-repeated-games.ipynb`
  - `computer-practicals/MAAI-lab4-nash-equilibria.ipynb`
- **Core Concepts & Derivations Present:**
  - **Normal-Form Games & Equilibrium Computation (`lab1`, `lab2`):** Expected payoff $V^i(\alpha,\beta)$; pure & mixed NE via upper-envelope indifference (*Watching Movies*), 3D saddle surfaces (*Matching Pennies*), best-response intersection (*Hawk–Dove*), and `nashpy.Game.support_enumeration()`; continuous Cournot duopoly ($\partial u_1/\partial q_1 = 0 \implies q_1^* = 75 - 0.5q_2$, NE $(50,50)$), $N$-firm Cournot competitive limit, Stackelberg leader–follower backward induction, Cournot best-response dynamics (alternating, simultaneous, average-history), and $3\times 3$ non-potential BR cycling.
  - **Repeated Games & Markovian IPD (`lab2`, `lab3`):** Infinite discounted utility $\sum_{k=0}^\infty \delta^k u_i(a^k)$; memory-1 Markov strategies $(\theta_1\dots\theta_4, \beta_1\dots\beta_4)$ with $4\times 4$ transition matrix $P(\theta,\beta)$ and exact analytical return $P_0(I - \delta P)^{-1} r_i$ validated against 300 MC rollouts; Grim Trigger, Limited Punishment($k$) (NE condition $\delta^{k+1}-2\delta+1 \le 0$), and Tit-for-Tat ($\delta \ge 0.5$).
  - **LP, Support/Vertex Enumeration & Lemke–Howson (`lab4`):** Minimax-to-LP epigraph reduction for zero-sum games ($\min w_{\max}$ s.t. $R\nu \le \mathbf{1}w_{\max}, \mathbf{1}^\top\nu=1, \nu\ge 0$) via `scipy.optimize.linprog`; bimatrix indifference principle & support enumeration; best-response polyhedra normalization $P=\{x\ge 0: B^\top x \le \mathbf{1}\}, Q=\{y\ge 0: Ay\le \mathbf{1}\}$ and complete vertex labeling; halfspace vertex enumeration; Lemke–Howson complementary pivoting (graph traversal, simplex tableau minimum-ratio pivoting, and division-free integer pivoting).
- **Math Prerequisites:** Partial derivatives & first-order conditions, backward induction, discrete-time Markov chains & Neumann series $(I-\delta P)^{-1}$, geometric series & polynomial inequalities, linear programming & slack variables, convex polyhedra / halfspaces, simplex pivoting.
- **Key Notation:** $\mathbf{R}^1, \mathbf{R}^2, A, B, \alpha/\beta, \mu/\nu, V^i, q_i, \delta, P_0, P, \Delta_{\mathcal{A}}, I, J, \bar{P}, \bar{Q}, P, Q, P_{\text{slack}}, Q_{\text{slack}}$.
- **Coursework/Libraries:** Skeleton labs (`numpy`, `scipy.optimize.linprog`, `matplotlib`, `seaborn`, `pandas`, `nashpy`).
- **Source Errata & Live Bugs:**
  - **`MAAI-lab4-nash-equilibria.ipynb` (CRITICAL MATH & RUNTIME BUGS):**
    - Live `AttributeError` on NumPy ≥ 1.24 in **5 cells** (Cells 53, 55, 58, 60, 62): `np.finfo(np.float).max` (removed `np.float`).
    - Cell 53 `pivoting()` mutates `basis_indices` in place across DFS branches without restoring (corrupts traversal).
    - Cell 25 payoff table misprints Rows 2–3 (`(2,5),(2,6)` and `(0,6),(3,1)` instead of `(2,2),(5,6)` and `(0,3),(6,1)`).
    - Cell 27 arithmetic error: computes $3(4/5)+2(1/5) = 14/3$ instead of **`14/5 = 2.8`**, plus swapped summation indices $\sum_{i\in I} y_i$ / $\sum_{j\in J} x_j$ and `0u` typo.
    - Cell 36 labels vertex `(0,6)` as `(col 2)` instead of `(col 1)`; Cell 39 writes $x_2=2/3$ instead of $x_3=2/3$; Cell 0 mis-titled `"Lab 3"`; Cell 13 asks for `cvxopt` while Cell 16 uses `scipy.optimize.linprog`; Cells 55 & 62 print unnormalized polyhedron vertices instead of probability distributions.
  - **`MAAI-lab1-game-theory.ipynb`:** Cell 24 `allSaddles` swaps `sp[0]`/`sp[1]` (`meshgrid` row/col mismatch); Cell 13 swaps Alice/Bob indifference labels; orphaned Cell 36.
  - **`MAAI-lab2.ipynb`:** Contains 1 inline base64 PNG trajectory diagram (Cell 14, not an equation); Cell 24 gives completed Lab 3 Step 1/3 code.
  - **`MAAI-lab3-repeated-games.ipynb`:** Markdown asks $k=0\dots 10$ while code iterates `range(1,10)`.
- **Skipped Files (7 PDFs):** 7 official lecture PDFs (`week1`–`week5b` + `lemke-howson-algo-note.pdf`; 3 filename mismatches in README).

### 3.6 `comp0137-machine-vision` (64 readable: 39 `.ipynb` [29 unique], 20 `.py`, 2 `.md`, 2 `.txt`, 1 `.m`; 276 real skipped + 96 `__MACOSX`)
- **Pedagogical Basis:** Simon J.D. Prince, *Computer Vision: Models, Learning, and Inference*.
- **Core Concepts & Derivations Present across 9 Labs + 2 Courseworks:**
  - **Lab 01 (`01_FittingProbDistribs/`):** Univariate Gaussian MLE ($\hat{\mu}, \hat{\sigma}$), likelihood vs. log-likelihood 2D grid visualization (`normal.py`, `log_normal.py`, `prac1_a.ipynb`). MAP / Normal-Inverse-Gamma (`prac1_b/c.ipynb`, `normal_inv_gamma.py`) are **unimplemented stubs**.
  - **Lab 02 & CW1 (`02_PracticalMixGauss/`, `coursework-1/`):** Generative RGB Gaussian skin segmentation via Bayes' rule (`MixGaussA`); 1D & 2D Mixture of Gaussians EM with explicit ELBO tracking after both E- and M-steps (`MixGaussB/C`); RGB apple segmentation + ROC/AUC (`practicalMixGauss_Apples.ipynb`).
  - **Lab 03 (`03_PracticalRegress_Pose/`):** Linear regression MLE (`Regress1`), Bayesian linear regression with Type-II ML $\sigma^2$ via Nelder-Mead (`Regress2`), 6-RBF nonlinear regression (`Regress3`), dual GP regression for face head-pose estimation with SVD `logDet` (`Regress4`).
  - **Lab 04 (`04_Classification/`):** 1D ternary line search (`PartA`); 2D Rosenbrock analytical gradient/Hessian, finite-difference Jacobian, steepest descent & Newton's method (`PartB`, `functions.py`, `numerical.py`, `optimisation.py`); binary logistic regression via Newton's method on 2D clusters & 24×24 face detection (`PartC/D`).
  - **Lab 05 (`05_GraphicalModels/`):** Chain-structured MRF / Viterbi dynamic programming for stereo disparity estimation (`practical5a/5b.ipynb`, `functions.py`).
  - **Lab 06 (`06_Homographies/`):** DLT homography estimation via SVD nullspace (`1A`), 3-image backward-warped panorama stitching (`1B`), pinhole camera projection $\tilde{\mathbf{x}}=\mathbf{K}[\mathbf{R}\ \mathbf{t}]\tilde{\mathbf{X}}$ and planar camera extrinsic pose estimation via SVD projection onto $SO(3)$ + 3D wireframe cube AR (`2A`, `2B`).
  - **Lab 07 & CW2 (`07_Condensation/`, `coursework-2/`):** 2D Brownian & 4D constant-velocity Condensation particle filter (factored inverse-CDF resampling + `cv.matchTemplate` `TM_CCOEFF` likelihood) (`labA/B`), extended in CW2 (`HW2_Practical7c`, `HW2_TrackingAndHomographies`) to 4-corner planar tracking + per-frame `estimatePlanePose` 3D AR cube over 151 frames.
  - **Lab 08 (`08_NeuralNets/`):** From-scratch NumPy modular MLP (`Affine`, `ReLU`, `Crossentropy_softmax`, `Sigmoid`, `Softmax`, `Softplus`, `tests.py`, `Practical10a`); pre-trained 784–500–500–500–784 MNIST autoencoder 2D random vs. PCA latent traversal (`Practical10b`).
  - **Lab 09 (`09_CNN/`):** PyTorch `ResNet18` (scratch vs. pretrained transfer learning) on imbalanced 15-species Caltech Camera Traps (`dataset.py`, `training_utils.py`, `Practical10.ipynb`).
- **Math Prerequisites:** Multivariate Gaussians, NIG conjugate prior, EM / ELBO, Type-II ML, Woodbury identity, Jacobians/Hessians/Newton's method, Viterbi DP / chain MRFs, SVD (nullspace, $SO(3)$ Procrustes projection, PCA, log-det), homogeneous projective geometry $\mathbb{P}^2/\mathbb{P}^3$ & $SE(3)$, sequential Monte Carlo / particle filtering, backpropagation.
- **Key Notation (Prince convention — inverted from standard ML!):** $\mathbf{x}$ = observed data/image, $w$ = world state/target/label, $\boldsymbol{\phi}$ = parameters, $\sigma_p^2$ = prior variance, $\mathbf{A}$ = posterior precision, $\mathbf{H}, \mathbf{K}, \mathbf{R}, \mathbf{t}, \mathbf{T}$.
- **Coursework/Libraries:** Mostly completed student solutions + 6 skeletons (`01/prac1_b,c`, `01/normal_inv_gamma.py`, `02/MixGaussD`, `05/functions.py`, `05/practical5b`). Libs: NumPy, SciPy, Matplotlib, OpenCV (`cv2`), PIL, PyTorch/Torchvision (Lab 09 only), MATLAB (`LoadApplesScript.m`).
- **Source Errata & Live Bugs (HIGH DENSITY):**
  1. `05_GraphicalModels/functions.py` L53, 74: `return minimumCost, parents` is **inside** the column loop, terminating after column 1 and leaving the entire backward pass dead code with no `return bestPath`.
  2. `04_Classification/functions.py` L70, 83 (`LogisticRegressionNLL`): Wrong sign AND scalar-collapsing `np.sum(self.x @ error.T)` crashes shape assertion; `np.diag(probability * (1 - probability))` on 2D `(1,m)` array returns 1-element diagonal, crashing Hessian matmul.
  3. `04_Classification/numerical.py` L17: `zeros_like(x)` truncates finite differences to integers on integer inputs.
  4. `08_NeuralNets/layers/sigmoid_layer.py` L24–26 (**bug in official starter**): computes `sigmoid(dLdy)` instead of using `self.y`! `crossentropy_softmax_layer.py` + `tests.py` ignore both `1/batch_size` and upstream `dLdy` in backward; `affine_layer.py` mislabels LeCun init as He init.
  5. `03_PracticalRegress_Pose/practicalRegress2.ipynb` Cells 5, 9, 10: Woodbury $D>N$ branch crashes (`X @ X.T` shape mismatch + unassigned `A`); `XStar` used before definition; `predVar` uses ground-truth `noiseActual`.
  6. `06_Homographies/practical2A/2B` & `HW2_TrackingAndHomographies`: `if det(R) < 0: R[:, -2] *= -1` flips the **second** column instead of the last (`-1`).
  7. `coursework-1/practicalMixGauss_Apples.ipynb`: EM convergence compares normalized weights (sum 1) to unnormalized counts (sum $n$); `np.trapz(tpr, fpr)` gives **negative** AUC (decreasing `fpr`) and uses removed NumPy 2.0 `np.trapz`; runs `n_components=1` (single Gaussian).
  8. `02_PracticalMixGauss/practicalMixGaussC.ipynb` Cell 17: missing parentheses adds `2.5` to off-diagonal covariance entries.
  9. `07_Condensation/labA.ipynb`: uses removed `scipy.interpolate.interp2d`; `labB.ipynb` double-pads likelihood shifting coordinates.
  10. `09_CNN/Practical10.ipynb` & `dataset.py`: hardcoded Windows paths (`C:\Users\44774\...`), missing CCT20 dataset, deprecated `pretrained=True`, `op['img']=None` breaks DataLoader collation.
  11. Broken relative asset paths in duplicated `coursework-1/` & `coursework-2/` notebooks and `LoadApplesScript.m`; `prac1_a.ipynb` runs `!pip install normal` (unrelated PyPI package) and transposes `llfun[mu_idx, sigma_idx]`.
- **Skipped Files (276 real + 96 `__MACOSX`):** 7 PDFs (2 CW briefs, MoG crib sheet ×2, personal cheatsheet + v1/v2 notes), **20 official PPTX slide decks** (02–11, 14–17, 19, 21–25), 196 images, 21 `.mat`/`.npy`/`.npz` datasets, 32 `.pyc`/`.DS_Store`/`.mplstyle`.

### 3.7 `comp0168-machine-learning-seminar` (10 readable: 1 `.md`, 3 valid `.ipynb`, 6 corrupted HTML; 8 skipped: 8 `.pdf`)
- **Files Read:** `README.md`, `tutorial-notebooks/gaussian-process-tutorial.ipynb` (skeleton, GPSS 2015), `bayesian-optimization-tutorial.ipynb` (skeleton, GPSS 2018), `prototypical-network-tutorial.ipynb` (complete demo), plus 6 corrupted files in `message-passing-tutorial/`.
- **Core Concepts & Derivations Present:**
  - `GPy` kernel algebra (RBF, Matérn 3/2 & 5/2, Brownian, Linear, Bias, Exponential), PSD check, GP prior/posterior sampling & Olympic marathon pace optimization (`gaussian-process-tutorial.ipynb`).
  - GP-based BO on 1D Forrester & `humps` with $\gamma(x) = \frac{f(x_{\text{best}})-\mu(x)-\xi}{\sigma(x)}$, PI $\Phi(\gamma)$, EI $\sigma(\gamma\Phi(\gamma)+\mathcal{N}(\gamma|0,1))$, and LCB $-(\mu-\kappa\sigma)$ (`bayesian-optimization-tutorial.ipynb`).
  - Prototypical Networks (class prototypes $\mathbf{c}_k$, negative squared Euclidean logits) and DeepSets-style amortized `MetaLogisticRegression` on 500 synthetic 6-component GMM binary tasks (`prototypical-network-tutorial.ipynb`).
- **Math Prerequisites:** PSD kernels, GP conditioning & marginal likelihood, normal CDF/PDF, black-box acquisition functions, metric & amortized meta-learning.
- **Coursework/Libraries:** `GPy`, NumPy, SciPy, Matplotlib, PyTorch, scikit-learn.
- **Source Errata & Live Bugs:**
  1. **ALL 6 files in `tutorial-notebooks/message-passing-tutorial/` (`algorithms.py`, `models.py`, `belief-propagation.ipynb`, `cora.ipynb`, `loopy-bp.ipynb`, `max-product-bp.ipynb`) are CORRUPTED GitHub HTML pages (`<!DOCTYPE html>`)** — zero usable code/notebooks!
  2. **`prototypical-network-tutorial.ipynb` (CRITICAL MATH BUG):** `PrototypeNetwork.fit()` outputs log-probability `z[:,1] - logsumexp(z)` ($\le 0$), then passes it as `logits=` to `dist.Bernoulli`, applying sigmoid twice ($\frac{p}{1+p} \le 0.5$)! Also evaluates on support points (label leakage), never applies `idx = permutation(len(y))`, and uses removed `np.int`.
  3. **`bayesian-optimization-tutorial.ipynb`:** `Objective.rastrigrin` implements Forrester and raises `NameError` (`rastgrin` vs `rastrigrin`); `init_points` subtracts `a` instead of adding `a`; `AquisitionBase.__call__` missing `self`; `GPy.predict` variance unpacked as `sigma_x`; `seaborn-colorblind` fails on Matplotlib ≥ 3.6; pseudocode Step 5 says "largest $f(x)$" (wrong sign); Cell 39 typo $\Phi(x)$ vs $\Phi(\gamma(x))$.
  4. **`gaussian-process-tutorial.ipynb`:** Python 2 `print` `SyntaxError`s in 6 cells; legacy 4-tuple `m.predict()` unpacking; Exercise 3 depends on 6 remote Sheffield PNGs (`figa.png`..`figf.png`).
- **Skipped Files (8 PDFs):** 5 official weekly PDFs (Weeks 1–5; Week 3 Numerical Integration has no notebook), personal notes v1, group & individual paper reviews.

### 3.8 `comp0171-bayesian-deep-learning` (9 readable: 1 `.md`, 8 `.ipynb`; 27 skipped: 25 `.pdf`, 2 `.pt`)
- **Files Read:**
  - Weekly exercises/demos (4): `1. Jupyter-introduction.ipynb`, `2. Bent-Coins-Demo.ipynb`, `6. MNIST-Classification-Examples.ipynb`, `7. GPs and NNs.ipynb`.
  - Completed CW submissions (4): `coursework-1/(Part 1) Seven scientists.ipynb`, `(Part 2) Bayesian classifiers.ipynb`, `coursework-2/(Part 1) Uncertainty quantification.ipynb`, `(Part 2) Variational auto-encoder.ipynb`.
- **Core Concepts & Derivations Present:**
  - **Monte Carlo & MCMC (`2. Bent-Coins`, `CW1 Part 1`):** Self-normalized Importance Sampling + log-sum-exp trick + marginal likelihood $\hat{Z}$; Random-Walk Metropolis; Seven Scientists hierarchical outlier model ($x_i\sim\mathcal{N}(\mu,\sigma_i^2)$, $\mu\sim\mathcal{N}(0,\alpha^2)$, $\sigma_i\sim\mathrm{Exp}(\beta)$) with Normal/LogNormal Metropolis-Hastings and hierarchical Gamma hyperprior extension.
  - **Laplace Approximation & Model Evidence (`CW1 Part 2`):** Bayesian logistic regression with linear/quadratic/cubic features; MAP via SGD+momentum; Hessian covariance $\boldsymbol{\Sigma}_{\text{Lap}} = (\sigma^{-2}\mathbf{I} + \sum_i \hat{y}_i(1-\hat{y}_i)\boldsymbol{\phi}_i\boldsymbol{\phi}_i^\top)^{-1}$; MC posterior predictive ($S=10{,}000$); Laplace log-evidence $\log p(\mathbf{y}|\mathbf{\Phi}) \approx \log p(\mathbf{y},\mathbf{w}_{\text{MAP}}) - \frac{1}{2}\log|\boldsymbol{\Sigma}^{-1}| + \frac{D}{2}\log(2\pi)$.
  - **GPs, NN-GP & NTK (`7. GPs and NNs`):** Feature-map GP kernels, eigendecomposition sampling, exact GP conditioning, empirical infinite-width NN-GP kernel and NTK demo.
  - **BNNs, SGLD & Uncertainty Decomposition (`CW2 Part 1`):** Unbiased minibatch log-joint $\log p(\theta) + \frac{N}{B}\sum_{i\in\mathcal{B}}\log p(y_i|x_i,\theta)$; Stochastic Gradient Langevin Dynamics $\theta' = \theta + \frac{\epsilon_t^2}{2}\nabla_\theta \widehat{\log p} + \epsilon_t z$ with cyclic cosine step-size $\epsilon_t$; Reliability diagrams & Expected Calibration Error (ECE); Law of Total Variance splitting Total ($\bar{p}(1-\bar{p})$), Epistemic ($\mathrm{Var}_\theta[f_\theta(x)]$), and Aleatoric uncertainty.
  - **Convolutional VAE (`CW2 Part 2`):** Binarized MNIST Conv2d/ConvTranspose2d VAE ($D_{\text{latent}}=10$, $<10\text{k}$ params/net), reparameterized single-sample ELBO $\log p(x_i|z_i) + \log p(z_i) - \log q(z_i|x_i)$ via `q.rsample()`, 2D SVD latent traversal.
- **Math Prerequisites:** Importance sampling, log-sum-exp, Metropolis-Hastings detailed balance (asymmetric Hastings correction), 2nd-order Taylor / Laplace approximation, Langevin SDE / SGLD, Law of Total Variance, ECE, variational ELBO & reparameterization trick, eigendecomposition, NN-GP/NTK limits.
- **Key Notation:** $\mu, \sigma_i, \alpha, \beta, W_i, \hat{Z}, \mathbf{\Phi}, \mathbf{w}_{\text{MAP}}, \boldsymbol{\Sigma}_{\text{Lap}}, \theta, f_\theta(x), \epsilon_t, q_\phi(z|x), p_\theta(x|z), \mathrm{ELBO}$.
- **Coursework/Libraries:** PyTorch (`torch`, `torch.nn`, `torch.distributions`, `torchvision`), NumPy, Matplotlib.
- **Source Errata & Live Bugs (CRITICAL):**
  1. `CW1 Part 1 (Seven scientists)`: Cell 16 `mcmc_step` uses **`scale=0.15`** for reverse proposals vs `scale=0.1` in forward `get_mcmc_proposal` (violates detailed balance!); Cell 39 (`mcmc_step_hyperparams`) uses asymmetric `LogNormal` proposals **without a Hastings ratio**; Cell 42 saved `KeyboardInterrupt`; Cell 43 plots stale `mu_chain`.
  2. `CW1 Part 2 (Bayesian classifiers)`: Cell 35 `torch.logdet(np.linalg.inv(Cov))` passes NumPy array to PyTorch → live `TypeError` (Cell 36 output is stale).
  3. `CW2 Part 1 (Uncertainty quantification)`: Cell 29 `SGLD_step` updates **only `layer.weight`**, freezing all biases at MAP; Cell 38 `predict_from_samples` omits `net[4].bias` and mutates `network` in-place.
  4. `7. GPs and NNs.ipynb` (**official demo math bug**): Cell 27 `make_ntk_features` averages Jacobians *before* outer product ($\mathbb{E}[\nabla f(a)]^\top \mathbb{E}[\nabla f(b)] \approx 0$) instead of averaging inner products $\frac{1}{K}\sum_k \nabla f_k(a)^\top\nabla f_k(b)$; Cell 15 omits $1/\sqrt{H}$ width scaling.
  5. `CW2 Part 2 (VAE)`: Cell 9 misses `nn.ReLU()` after final Conv+BN; Cell 10 uses `Bernoulli(sigmoid(...))` instead of `logits=`; Cell 24 starter calls `plt.show()` before plotting.
- **Skipped Files (27):** 25 PDFs (21 official slide decks Weeks 2–10, personal notes v1, 3 past papers 2022–24) + 2 `.pt` datasets (`data.pt`, `two_moons.pt`). Weeks 3–5, 8–10 exercise notebooks absent.

### 3.9 `comp0197-applied-deep-learning` (6 readable: 1 `.md`, 5 `.py`; 16 skipped: 10 `.pdf`, 2 `.pt`, 4 `.pyc`)
- **Files Read (all completed student CW solutions):** `task1/task.py`, `task1/task1a.py`, `task2/models.py`, `task2/task.py`, `task2/task2a.py`.
- **Core Concepts & Derivations Present:**
  - **Multivariate Polynomial Logistic Regression (`task1/task.py`, `task1a.py`):** Degree-$M$ monomials ($p = \sum_{m=0}^M \binom{D+m-1}{m}$); custom `MyCrossEntropy` vs. `MyRootMeanSquare` with SGD + L2 weight decay; differentiable polynomial-order selection `SingleOrderChooser` via softmax mixture $\sum_{m=1}^{M_{\max}}\mathrm{softmax}(\boldsymbol{\theta})_m \sigma(\mathbf{\Phi}_m \mathbf{w}_m)$.
  - **Convolutional Extreme Learning Machines (ELM), MixUp, Ensembles & Ridge LS (`task2/*`):** Frozen random `Conv2d` ($\mathcal{N}(0,\sigma_{\text{init}}^2)$) → `ReLU` → flatten → trainable linear head on CIFAR-10; MixUp ($\lambda\sim\mathrm{Beta}(\alpha,\alpha)$); 3-ELM logit-averaging ensemble; incremental normal-equation Ridge solver $(\mathbf{H}^\top\mathbf{H}+\lambda\mathbf{I})\mathbf{W}=\mathbf{H}^\top\mathbf{Y}$ (`fit_elm_ls`) vs. SGD.
- **Math Prerequisites:** Combinatorics $\binom{D+m-1}{m}$, SGD & weight decay, Ridge normal equations, Beta distribution, BCE vs RMSE, macro-F1, random-feature/ELM theory.
- **Coursework/Libraries:** PyTorch, Torchvision, NumPy, scikit-learn (`f1_score`), PIL.
- **Source Errata & Live Bugs:**
  - `task2/task2a.py`: **Test-set data leakage** (selects `best_params` directly on CIFAR-10 `test_loader`); mislabels exhaustive 18-combo grid search as "Random Hyperparameter Search"; zeroes linear bias instead of augmenting $\mathbf{H}$; comments claim `hidden_channels=256`/LBFGS/GAP while code solves dense $16384\times 16384$ normal equations (~1 GB, 585s); stale pasted stdout.
  - `task2/models.py`: `MyMixUp.__init__` resets global RNG seeds mid-run; hardcodes $32\times 32$ flatten; `torch.randperm` lacks `device=x.device`.
  - `task1/task.py` & `task1a.py`: `MyRootMeanSquare` lacks $\epsilon$ inside `sqrt` (`NaN` grad at 0); unused `LogisticRegressionModel`; `weight_decay` applied to `theta` biases order selection toward uniform; `README.md` points to wrong CW PDF path.
- **Skipped Files (16):** 10 PDFs (CW brief + 9 official lecture PDFs), 2 `.pt` weights, 4 `.pyc`.

---

## 4. Repository 2: `UCL-MSc-Data-Science-and-Machine-Learning`

- **Cohort:** UCL MSc Data Science & Machine Learning (2022–23). Root `README.md` (typo `relavent`).

### 4.1 `COMP0078 Supervised Learning` (12 readable: 4 `.md`, 8 `.ipynb`; 14 skipped: 14 `.pdf`)
- **Overlap with Repo 1:** CW1 (`1.1`, `1.2 & 1.3`, `2.1`) and CW2 Part 1 (`1. One-vs-All`, `2. One-vs-One`) cover the same core problems (OLS, KRR with $\boldsymbol{\alpha}^* = (\mathbf{K}+\gamma\ell\mathbf{I})^{-1}\mathbf{y}$, 3-NN $k(m)$, USPS Kernel Perceptron), plus `Converting dat files into csv.ipynb`.
- **Unique Additions Here:**
  - **`Coursework 2/Part 2 - Laplacian Interpolation.ipynb`:** Graph-based semi-supervised learning on USPS digits 1 vs 3 (`dtrain13_{50..400}.dat`): symmetrized $k$-NN adjacency $\mathbf{W}$, degree $\mathbf{D}$, unnormalized Laplacian $\mathbf{L}=\mathbf{D}-\mathbf{W}$, pseudoinverse $\mathbf{L}^+$, intended Harmonic Laplacian Interpolation (LI) vs. Laplacian Kernel Interpolation (LKI).
  - **`Coursework 2/Part 3 - Sparse Learning.ipynb`:** Empirical sample complexity $m(n)$ for sparse target $y=x_1$ across 4 learners: min-norm Least Squares ($\mathbf{X}^+\mathbf{y}$, $O(n)$), Perceptron ($O(n)$), **Winnow** ($w_j \leftarrow w_j 2^{(y_i-\hat{y}_i)x_{ij}}$, $O(\log n)$), and 1-NN ($O(e^n)$), with one-sided Hoeffding test-error threshold $\hat{\epsilon}_{\max} = \epsilon - \sqrt{\frac{\ln(1/\delta)}{2 m_{\text{test}}}}$ and `scipy.optimize.curve_fit`.
- **Math Prerequisites (unique):** Spectral graph theory ($\mathbf{L}=\mathbf{D}-\mathbf{W}$, $\mathbf{L}^+$, harmonic functions), Hoeffding's inequality, multiplicative-weight updates (Winnow), sample-complexity asymptotics.
- **Coursework/Libraries:** Completed Python solutions (`numpy`, `pandas`, `scipy.optimize`, `sklearn.metrics.pairwise`, `matplotlib`, `seaborn`, `tqdm`, `tabulate`).
- **Source Errata, Live Bugs & Trapped Images:**
  - **2 inline PNG attachments (`attachment:image.png`):** OvA notebook MD Cell 11 & OvO notebook MD Cell 13 (pseudocode trapped in PNG).
  - **`Part 2 - Laplacian Interpolation.ipynb` (3 CRITICAL BUGS):** `compute_weight_KNN` ignores `k` (hardcoded `1:4`); `LI` computes `L` and never uses it, running only **1 single Gauss-Seidel pass** instead of solving $\mathbf{L}_{UU}\mathbf{v}_U=-\mathbf{L}_{UL}\mathbf{y}_L$; `LKI` uses upper-triangular half-adjacency `E` instead of basis vectors $\mathbf{e}_i$, completely breaking LKI!
  - **`Part 3 - Sparse Learning.ipynb`:** `exponential_F(x, a0, a1)` ignores `a1` (singular Jacobian in `curve_fit`).
  - **CW1 & CW2 Part 1:** `cv_tunning` does repeated random subsampling instead of disjoint $k$-fold; `fast_polynomial` calls `sklearn.metrics.pairwise.polynomial_kernel` with default `gamma=1/d, coef0=1` (inhomogeneous), contradicting manual homogeneous `polynomial`; `if seed:` ignores `seed=0`; `2.1` filename typo `Neareast` and redraws hypothesis per $k$; OvA implements Crammer-Singer updates; OvO shadows loop var `i` and over-updates pairs.
- **Skipped Files (14 PDFs):** 3 CW PDFs + 11 Notes PDFs (` Online learning II.pdf` has leading space). Referenced `.dat` datasets not committed.

### 4.2 `COMP0081 Applied Machine Learning` (6 readable: 4 `.md`, 2 `.ipynb`; 21 skipped: 21 `.pdf`) *(Unique to Repo 2)*
- **Files Read:** `Coursework 1/Decision Trees & Ensemble Methods.ipynb` (completed solution, Cornell CS4780-derived), `Lecture Notes/Linear-Model-Nonlinear-Features.ipynb` (official demo), 4 READMEs (`Coursework 2/` has README claiming PyTorch SVMs but **zero code**).
- **Core Concepts & Derivations Present:**
  - **$O(n\log n)$ CART Regression Tree (`Decision Trees & Ensemble Methods.ipynb`):** Algebraic sufficient-statistic derivation $\mathcal{L}(S) = (Q_L - P_L^2/W_L) + (Q_R - P_R^2/W_R)$ with running $W_L, P_L, Q_L$; recursive `cart`, vectorized `traverse`; Bootstrap Bagging / Random Forest (`forest`, `evalforest`, without feature subsampling); **AdaBoost** ($\epsilon_t$, $\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$, $Z_t = 2\sqrt{\epsilon_t(1-\epsilon_t)}$, exponential loss upper bound $\exp(-2\sum\gamma_t^2)$) on 2D spiral data.
  - **Random Fourier Features (`Linear-Model-Nonlinear-Features.ipynb`):** Degree-1/3 polynomial OLS + Rahimi & Recht (2007/08) Random Kitchen Sinks $\phi(\mathbf{x}) = \cos(\mathbf{A}\mathbf{x}+\mathbf{b})$ ($K=80$) + `LogisticRegressionCV` on 2D spirals.
- **Math Prerequisites:** Variance reduction / bootstrapping, exponential surrogate bounds, Bochner/RFF intuition, $O(n\log n)$ sorting.
- **Coursework/Libraries:** `numpy`, `pandas`, `scipy.io`, `matplotlib`, `sklearn.linear_model.LogisticRegressionCV`.
- **Source Errata & Live Bugs:**
  - `Decision Trees & Ensemble Methods.ipynb`:
    - **MD Cell 35 (AdaBoost math errors):** Indexes $w_0\dots w_m$ ($m+1$ weights); **reverses stopping condition** ($\epsilon_t < 1/2$ instead of $\ge 1/2$); **omits minus sign** in weight update $e^{\alpha_t y h_t(x)}/Z_t$.
    - **Cell 10 (`sqsplit`) subtle tie bug:** `continue` on tied feature values skips accumulating `W_L, P_L, Q_L, W_R, P_R, Q_R`, permanently dropping tied points from left sums! Also mutable `weights=[]` and `weights == []` fails on NumPy ≥ 1.24.
    - **Cell 31:** Prints single CART `evaltree(tree, ...)` instead of `evalforest(trees, ...)`.
    - **Cell 23–24 (`onclick_cart`):** `xTraining[labels == c, 0]` compares Python `list` to scalar (plots nothing); shift-click label sign inverted.
    - **Cell 36 (`boosttree`):** Division by zero when `error == 0`.
  - **Missing CW2 code** (`Coursework 2/` contains only `README.md`).
- **Skipped Files (21 PDFs):** All 21 official lecture PDFs in `Lecture Notes/`.

### 4.3 `COMP0084 Information Retrieval and Data Mining` (9 readable: 4 `.md`, 4 `.py`, 1 `.txt`; 13 skipped: 13 `.pdf`) *(Unique to Repo 2)*
- **Files Read:** `Coursework 1/task1.py`–`task4.py` (completed solutions), `requirements.txt`, 4 READMEs (`Coursework 2/` empty 1B README).
- **Core Concepts & Derivations Present:**
  - Text preprocessing & **Zipf's Law** $F(k; s, V) = k^{-s}/\sum_{i=1}^V i^{-s}$ (`task1.py`).
  - Positional inverted index (`task2.py`).
  - **TF-IDF Cosine VSM** ($\text{idf} = \log_{10}(N/n_t)$) & **Okapi BM25** ($k_1=1.2, k_2=100, b=0.75$, $K=k_1((1-b)+b\cdot dl/\text{avdl})$) (`task3.py`).
  - **Query Likelihood Language Models** (`task4.py`): Laplace (add-1), Lidstone ($\epsilon=0.1$), and Dirichlet prior ($\mu=50$, $\frac{m + \mu c_t/N}{D+\mu}$).
- **Math Prerequisites:** Discrete unigram multinomials, Dirichlet-Multinomial smoothing, power laws / harmonic sums, cosine inner product.
- **Coursework/Libraries:** Python (`numpy`, `pandas`, `nltk`, `matplotlib`, `tqdm`).
- **Source Errata & Live Bugs:**
  - `task1.py`: `token.isalpha()` after whitespace split silently **drops all words touching punctuation**; duplicate `import pickle`.
  - `task2.py`: $O(|V|)$ list membership check; `passages.index(term)` records only first occurrence.
  - `task3.py`: `BM25_model` double-counts repeated query terms (loops over raw `query` while already multiplying by `qf_i`) and references global `inverted_index` instead of parameter `p_inverted_index`.
  - `task4.py`: Any OOV query term in Dirichlet sets `score = -inf` and `break`s, collapsing all passage scores to `-inf`; references global `candidate_passages`; typos `laplaced`, `lidstone correlation`.
- **Skipped Files (13 PDFs):** 2 CW1 PDFs + 11 lecture PDFs. Raw TSV/TXT passage datasets not committed; CW2 missing.

### 4.4 `COMP0087 Statistical Natural Language Processing` (16 readable: 3 `.md`, 1 `.txt`, 6 `.py`, 6 `.ipynb`; 18 skipped: 18 `.pdf`) *(Major unique project vs Repo 1)*
- **Files Read:** Complete IEMOCAP Multimodal Speech Emotion Recognition (SER) Group Project (`extract_auido_features.py`, `extract_text_features.py`, `models*.py`, `Framework.ipynb`, `Training*.ipynb`, `Training Results Analysis.ipynb`).
- **Core Concepts & Derivations Present:** Frozen RoBERTa-large (1024D) + Wav2Vec 2.0 (768D, 16 kHz 10s waveforms); Multi-Head Self-Attention (`SSE_Self`) & Bidirectional Cross-Attention (`SSE_Cross`) + Statistical Pooling (`torch.std_mean`) vs. `<CLS>` vs. no-SP vs. unimodal baselines (`SSE_Text`, `SSE_Audio`); 5-fold CV evaluated with WA, UWA, WF1, UWF1, 7×7 confusion matrices.
- **Math Prerequisites:** Scaled dot-product self/cross-attention, categorical CE, Adam + `ReduceLROnPlateau`, macro/weighted classification metrics, 16 kHz audio framing.
- **Coursework/Libraries:** PyTorch, HuggingFace `transformers`, `torchnet`, `librosa`, `scikit-learn`, NumPy, Pandas, Matplotlib.
- **Source Errata & Live Bugs:**
  - `extract_auido_features.py` (typo in filename!): loads audio at `sr=22050` then passes `sampling_rate=16000`; iterates `os.listdir` in arbitrary order **misaligning audio features with labels/text**; never moves `wav2vec.to(device)` (GPU crash).
  - `Training (single modality).ipynb` Cell 22: passes 768D `audio_features` loader into 1024D `SSE_Text` & `SSE_Text_CLS` (guaranteed shape crash).
  - `models_cls.py`: `SSE_Cross.forward` still mean-pools instead of using `<CLS>`.
  - `Framework.ipynb` & `Training*.ipynb`: inference without `eval()`/`no_grad()`; `unweighted_accuracy` hits `ZeroDivisionError` on missing classes and swaps `wa`/`uwa` variable names; epoch loss divides batch-mean CE sum by `len(dataset)` (shrunk by `batch_size`); early stopping checks previous epoch instead of best; bare `pip install` syntax errors; `Training Results Analysis.ipynb` swaps WA/UWA table headers and prints validation metrics for `Cross-CLS`.
- **Skipped Files (18 PDFs):** 2 Group Project PDFs + 16 lecture PDFs.

### 4.5 `COMP0162 Advanced Machine Learning in Finance` (19 readable: 3 `.md`, 1 `.txt`, 4 `.py`, 11 `.ipynb`; 6 skipped: 6 `.pdf`) *(Unique to Repo 2)*
- **Files Read:** Complete StockNet Multimodal Stock Movement Prediction project (`preprocess_tweets.py`, `generate_candlestick_charts.py`, `load_images_and labels.py`, `models.py`, 11 Colab notebooks).
- **Core Concepts & Derivations Present:** 5-day OHLCV candlestick chart PNGs (2-layer `Image_CNN` or frozen ResNet-50 2048D) + 5-day concatenated tweets (frozen `ProsusAI/finbert`, 768D); StockNet dead-zone binary target ($\le -0.5\%$ vs $\ge +0.55\%$); bimodal fusion via Self-Attention, Cross-Attention, Transformer blocks (Residual + LayerNorm + FFN), Statistical Pooling (LSP), and Early/Late Hadamard Products (EHP/LHP); evaluated by Accuracy, F1, and **Matthews Correlation Coefficient (MCC)**.
- **Math Prerequisites:** CNN spatial pooling arithmetic, Residual+LayerNorm+Cross-Attention Transformers, Hadamard product, BCE loss, MCC, temporal walk-forward splits.
- **Coursework/Libraries:** PyTorch, `torchvision`, HuggingFace `transformers`, `torchnet`, `mplfinance`, NLTK, scikit-learn.
- **Source Errata & Live Bugs (SEVERE):**
  1. **Systemic Test-Set Leakage** in ALL 6 `Training*.ipynb` + `Training Results Analysis.ipynb` Cell 23: selects best epoch via `np.argmax(test_metrics['mcc'])` (cherry-picking test set!).
  2. **Dead `self.mha_tv` layer** in ALL 7 bidirectional cross-attention models (`CA2, CA3, CA6`, `Transformer2, 3, 4`, `Framework`): instantiates `self.mha_tv` but calls `self.mha_vt` twice in `forward()`.
  3. **Impossible Early Stopping** in ALL 6 training notebooks: appends `valid_loss_i` *before* comparing `valid_loss_i <= valid_loss[-1]`, resetting `stop = 0` every epoch!
  4. `Training (Image_CNN)`: normalizes channel mean/std across train+val+test before splitting.
  5. `Training Results Analysis.ipynb`: calls `load_results` before definition; circular list append bug; drops Run 0 via `cm[1:]`; hardcodes table numbers (incl. unimplemented `ARIMA`); `Framework.ipynb` divides CM by columns instead of rows; loss scaled by `1/batch_size`; filename has space (`load_images_and labels.py`).
- **Skipped Files (6 PDFs):** `Week 1..5 Notes.pdf`, `FML Report.pdf`.

### 4.6 `COMP0164 Digital Finance` (5 readable: 4 `.md`, 1 `.ipynb`; 11 skipped: 11 `.pdf`) *(Unique to Repo 2)*
- **Files Read:** `Group Project/Solution.ipynb` (147 cells) + 4 READMEs.
- **Core Concepts & Derivations Present:** WACC, CAPM, Hamada unlevering/relevering $\beta$, FCF/NPV/IRR (`sympy`), 2-stage DDM & PVGO; spot-rate bootstrapping, implied forward rates, YTM, binomial interest-rate tree for callable/putable bonds; futures no-arbitrage, **Black-Scholes-Merton** European call/put, **Cox-Ross-Rubinstein (CRR)** binomial tree ($n=10,50,100$), butterfly spread; Markowitz MPT & Max Sharpe (`PyPortfolioOpt`) + 10k MC frontier on bank equities; life-insurance mortality tables (`2015 VBT`), ${}_n p_x$, net level premium; FinTech/InsurTech essays.
- **Math Prerequisites:** Discounting/root finding, normal CDF, BSM formula & CRR discrete risk-neutral pricing, quadratic portfolio optimization, actuarial survival probabilities.
- **Coursework/Libraries:** Python (`numpy`, `numpy_financial`, `pandas`, `scipy.stats`, `sympy`, `yfinance`, `pandas_datareader`, `pypfopt`, `matplotlib`, `seaborn`).
- **Source Errata & Live Bugs:**
  - Q3c MD Cell 39 arithmetic error: `$102 - $95 = $8` (should be **`$7`**).
  - Q3e MD Cell 45 & Cells 44/46: Replicating portfolio says **short** $S N(d_1)$ instead of **long** $N(d_1)$ shares; Cell 44 computes `c * exp(r * sigma)` using volatility `0.32` instead of $T=0.25$; Cell 46 plugs rounded `0.31`/`0.15` into `norm.cdf`.
  - Q4c/Q4e: mixes 252 vs 250 trading days, `ddof=0`, log-return covariance vs simple-return means, and broken `pandas_datareader` Yahoo call; bare `pip install`.
  - Missing `2015-vbt-unismoke-alb-anb.xlsx` data file; print typos (`ud node` for `du node`, `annal`, `42` for `44`).
- **Skipped Files (11 PDFs):** 1 GP brief, 8 weekly lecture PDFs, 2 Take Home Exam PDFs.

### 4.7 `COMP0197 Applied Deep Learning` (24 readable: 6 `.md`, 5 `.py`, 13 `.ipynb`; 12 skipped: 10 `.pdf`, 2 `.png`) *(Distinct 2022–23 cohort vs Repo 1)*
- **Files Read:** `Coursework/Task 1/task.py`, `task1a.py`; `Task 2/task.py`; `Task 3/task.py`; `Group Project/padding.py` + 13 `.ipynb` notebooks.
- **Core Concepts & Derivations Present:**
  - **CW Task 1:** Vandermonde polynomial regression in PyTorch (`torch.linalg.lstsq` vs. minibatch SGD) + degree sweep $M\in\{1\dots 10\}$.
  - **CW Task 2 & 3:** ResNet-50 from scratch on CIFAR-10 with **MixUp** comparing $\text{Beta}(\alpha,\alpha)$ vs. $\mathcal{U}(\text{low},\text{high})$ + 80/20 & 90/10 split timing.
  - **Group Project (Oxford-IIIT Pet SSL + Semi-Supervised Segmentation):** Aspect-preserving resize + edge padding + 4th-channel valid mask (`padding.py`); **pretext random-patch $90^\circ$ rotation restoration** via ResNet34 `smp.Unet` (`pretrain.ipynb`, masked MSE, `AdamW` + linear warmup); downstream 3-class trimap segmentation comparing Baseline (32% labelled), Semi-Supervised (92% SSL → 32% labelled), Upper Bound (92%), and OEQ labelled-fraction curves (`0.5%..90%`); Multi-Task U-Net/DeepLabV3+ (`w_seg L_seg + w_clf L_clf`); weighted IoU/Precision/Recall/F1 (`Results_Analysis.ipynb`).
- **Math Prerequisites:** Vandermonde least squares, Beta vs Uniform MixUp, U-Net / DeepLabV3+ ASPP architectures, masked pixel-wise MSE & CE, Jaccard/IoU.
- **Coursework/Libraries:** PyTorch, `torchvision`, `segmentation_models_pytorch`, `transformers`, `torchnet`, `torchinfo`, scikit-learn, PIL, NumPy, Matplotlib.
- **Source Errata & Live Bugs (HIGH SEVERITY):**
  1. `Task 2/task.py` & `Task 3/task.py`: **Experimental flaw** sets `alpha=1.0` and `low=0, high=1` — since $\text{Beta}(1,1) \equiv \mathcal{U}(0,1)$, both models sample the identical distribution! Plus `1/batch_size` loss scaling, deprecated `torch.has_mps`, and `Task 3` prints `"Model 1"` twice.
  2. `Task 1/task.py`: **Swaps `RMSE_w` and `RMSE_y` print labels** (L110–111); `loss_i += l` leaks autograd graph; `task1a.py` selects `best_M` on training RMSE.
  3. `Group Project/Results_Analysis.ipynb` Cell 10 (**CRITICAL**): Initializes `test_mask = np.ones_like(...)` instead of `zeros_like(...)`, making the 4th-channel attention mask all-ones everywhere at test time!
  4. `Masked Modeling.ipynb` Cells 19, 28: Reverses input/target (feeds unmasked `X`, computes MSE against masked `X_masked`).
  5. `Multi-Task Learning.ipynb`: Resizes `X` to 256 and `Y` to 512 (shape crash); dummy `[1]*N` labels; thresholds raw logits at `>= 0.5` instead of `0.0`.
  6. `Multi-Task Fine-Tune.ipynb`: `NameError` `jinplt.figure` & `test_loss_list`; `torch.softmax(clf_output)` missing `dim`; early-stop block has no `break`.
  7. `Fine-Tuning.ipynb`: Comments out pretrained weight load yet prints loaded; `break` only exits inner `for` loop, not outer `while True`.
  8. `pretrain.ipynb` Cell 18: `randint_like(..., high=3)` samples only $\{0^\circ,90^\circ,180^\circ\}$ (no $270^\circ$, 1/3 unrotated); quadratic formula divides by `b` ($10$) instead of `6`.
  9. `baseline/semi_supervised/upperbound*.ipynb`: Test loops lack `eval()` & `no_grad()`; masked CE leaves constant $\ln 3$ padded-pixel loss instead of `ignore_index`; stale `size[1]`. `padding.py` uses removed `Image.ANTIALIAS`.
- **Skipped Files (12):** 10 PDFs (3 GP PDFs + 7 Notes PDFs; Week 3 & Individual Project absent) + 2 PNGs (`mixup.png`, `result.png` — pure CIFAR-10 image strips, no equations).

### 4.8 `STAT0032 Introduction to Statistical Data Science` (8 readable: 4 `.md`, 4 `.ipynb`; 16 skipped: 11 `.pdf`, 2 `.csv`, 3 `.dat`) *(Unique to Repo 2)*
- **Files Read:** `Group Project/Two-Sample K-S Test.ipynb`, `Statistical Modelling in Python/Basics Statistical Tools.ipynb`, `Confidence Intervals and Bootstrap.ipynb`, `Hypothesis Testing.ipynb`.
- **Core Concepts & Derivations Present:**
  - Two-sample Kolmogorov–Smirnov test $D_{n,m}=\sup_x|\hat{F}_A(x)-\hat{F}_B(x)|$ (asymptotic vs. $B=500$ permutation test on bike-sharing `day.csv`).
  - Descriptive stats, 7 parametric distributions, $t$-tests, Welch $t$-test, one-way ANOVA, $\chi^2$ independence, exact Binomial, sample-size/power formulas (`statsmodels`).
  - Wald CI (`newcomb.dat`), boundary-parameter & post-selection inference pitfalls, non-parametric Bootstrap (Normal, Pivotal, Percentile, nested Studentized Pivotal) on bioequivalence ratio (`placebo.dat`), and non-parametric bootstrap failure for $\max_i X_i$ on $\mathcal{U}(0,\theta)$ (mass $1-e^{-1}\approx 0.632$ at $\hat{\theta}$).
  - Wald Type-I error on $\mathrm{Poisson}(1)$, binary permutation test, empirical power curve $\beta(\mu_0)$, Welch $t$-test (`lead.dat`).
- **Math Prerequisites:** ECDFs & KS asymptotics, order statistics, CLT/Slutsky, Wald/permutation/ANOVA/$t$/$\chi^2$ tests, statistical power, bootstrap theory (pivotal/percentile/studentized).
- **Coursework/Libraries:** Completed Python notebooks (`numpy`, `pandas`, `scipy.stats`, `statsmodels`, `wquantiles`, `seaborn`, `matplotlib`, `tqdm`). **Zero R code.**
- **Source Errata, Live Bugs & Trapped Images:**
  - **2 inline PNG attachments (`attachment:image.png`):** `Basics Statistical Tools.ipynb` MD Cell 29 (test-selection table) & `Hypothesis Testing.ipynb` MD Cell 3 (Wald test prompt).
  - **`Two-Sample K-S Test.ipynb` (2 CRITICAL STATISTICAL BUGS):** Cell 18 `continuous_KS` uses `np.log(alpha)` instead of **`np.log(alpha/2)`** for two-sided KS critical value; Cell 20 `discrete_KS` takes the `1 - alpha/2` (97.5%) permutation quantile instead of **`1 - alpha` (95%)** for the already two-sided non-negative statistic $D \ge 0$!
  - **`Confidence Intervals and Bootstrap.ipynb` (2 CRITICAL STATISTICAL BUGS):** Cells 10 & 14 use `stats.sem(theta)` (dividing by $\sqrt{B}=\sqrt{1000}\approx 31.6$) instead of `np.std(theta, ddof=1)` — **shrinking normal and studentized CIs by $31.6\times$!** Also resamples `placebo`, `old`, `new` columns **independently** instead of resampling paired subject rows! Hardcodes non-existent `data/` prefix for `.dat` files.
  - **`Basics Statistical Tools.ipynb`:** Hardcoded Windows paths `C:\Users\ryanl\...`; `expon.rvs(0.2, ...)` passes `0.2` as `loc` instead of `scale`; deprecated `Series.append` & `binom_test`; 1-sample vs 2-sample power factor-of-2 error.
- **Skipped Files (16):** 2 CSVs (`day.csv`, `hour.csv`), 3 DATs (`lead.dat`, `newcomb.dat`, `placebo.dat`), 11 PDFs (2 GP PDFs, `Warsseman Book.pdf` [typo], `Week 1..8 Notes.pdf`).

---

## 5. Repository 3: `mlphysical` (Cambridge L48 — Machine Learning and the Physical World)

- **Lecturers:** Neil D. Lawrence & Carl Henrik Ek (University of Cambridge, 2020–24).
- **Repository Architecture & De-Duplication:**
  - `gh-pages` is an **empty 0-byte file** (not a directory).
  - `_lamd/*.md` templates compile via `lamd`/Pandoc (pulling external `$HOME/lawrennd/snippets`) into `_lectures/*.html`, `_notebooks/*.ipynb`, `slides/*.slides.html`, `_practicals/*.html`, and `_casestudies/*.html`.
  - **Exact Mirrors / Duplicates:** `_notebooks/02-practical-two.ipynb` duplicates `06-01-sensitivity-analysis.ipynb`; `_notebooks/04-01-emulation.ipynb` is a legacy superset of `03-02` $\cup$ `05-02`; `_notebooks/bayesopt-notebook.ipynb` is an older org-mode export of `01-practical-one.ipynb` (retaining a dropped lengthscale-sweep cell); 8 `slides/diagrams/uq/mountain*car*.html` files are auto-generated matplotlib JS animation wrappers.
  - **Unique Assessment Notebooks (NOT duplicated elsewhere):** `assessment/gaussianprocess-notebook.ipynb` (26 cells) and `assessment/bayesopt-notebook.ipynb` (31 cells).
  - **PDF-Only Lecture Stubs:** `01-02-beliefs`, `02-01-gaussian-processes`, `04-01-bayesian-optimisation`, `04-02-reinforcement-learning` are short stubs whose full derivations live in skipped PDFs (`notes/*.pdf`, `slides/l48-mlpw-*.pdf`).
  - **Hidden Lecture in HTML Comment:** `_lectures/05-01-probabilistic-numerics.html` (lines 37–414) contains the full Probabilistic Numerics / Bayesian Quadrature lecture trapped inside `<!-- ... -->`!

### Module-by-Module Content (100 readable files read + `_lamd/*.csv`)
1. **Week 1.1 Introduction (`01-01-introduction.*`):** `model + data --compute--> prediction`; Titius–Bode & Ceres; Laplace's slack variables converting overdetermined ($n>p$) linear systems into Gaussian likelihood $\epsilon_i\sim\mathcal{N}(0,\sigma^2)$; underdetermined priors; kinetic theory / Maxwell–Boltzmann / entropy billiards; Brownian motion & Wiener process origins of GPs.
   - *Prereqs:* Univariate Gaussian PDF, over/underdetermined systems, elementary entropy & SDE intuition.
2. **Week 2.1 GP Assessment Lab (`assessment/gaussianprocess-notebook.ipynb`):** Observation model $p(\mathbf{y}|\mathbf{f}) = \prod_i p(y_i|f_i)$; GP prior $\mathcal{N}(\mu(\mathbf{x}), k(\mathbf{x},\mathbf{x}))$; 4 kernels (`rbf`, `lin`, `white`, `periodic`) + sum/product closure; noise-free & noisy ($\beta$ precision) predictive posterior $\mu_{\mathbf{x}_*|\mathbf{x}}, K_{\mathbf{x}_*|\mathbf{x}}$; explaining away; Type-II ML via `jax.grad` on 1D sin+poly & 2D Himmelblau; 10 conceptual questions.
   - *Prereqs:* Multivariate Gaussian conditioning, PSD kernels, matrix calculus / autodiff.
3. **Week 2.2 Practical GPs (`02-02-practical-gaussian-processes.*`):** GP log marginal likelihood; **Cholesky decomposition** ($K=LL^\top$, $\log\det K = 2\sum_i \log\ell_{ii}$, forward/backward triangular solves `solve_triangular`); multivariate Gaussian KL divergence; **Jensen's inequality → ELBO**; **Sparse GP** inducing points $Z\in\mathbb{R}^{M\times D}$ and Nyström $Q_{ff} = K_{fu}K_{uu}^{-1}K_{uf}$; `GPyTorch` `ExactGP` + `ScaleKernel(RBFKernel)` + `Adam`.
   - *Prereqs:* Cholesky & triangular solves ($\mathcal{O}(N^3)$), convexity/Jensen, KL divergence, variational ELBO, PyTorch/GPyTorch.
4. **Week 3.1 Simulation (`03-01-simulation.*`):** 1D Wolfram automata (Rule 1, Rule 30 chaos), 2D Conway's Game of Life, Erich Friedman square packing, Bayesian inference as rejection sampling / ABC, **CMB as a spherical GP** ($\Lambda$CDM, $C_\ell = D_\ell \frac{2\pi}{\ell(\ell+1)}$, `camb` + `healpy.synfast`), multi-scale simulation (Met Office, V-ATPase MD, FermiNet).
   - *Prereqs:* Discrete dynamical systems, rejection sampling, spherical harmonics $C_\ell$ (high-level).
5. **Week 3.2 Emulation (`03-02-emulation.*`):** Probabilistic programming / ABC / causal inference overview; ODE vs discrete-event (Gillespie) vs software simulation; **Thomas House's 6-compartment SEIR ODE** ($S, E_1, E_2, I_1, I_2, R$ for Erlang sojourn times, time-windowed $\beta(t)$, `scipy.integrate.solve_ivp` `'RK45'`); microservice software emulation, Data-Oriented Architecture, Intellectual Debt.
   - *Prereqs:* Coupled nonlinear 1st-order ODEs, Runge–Kutta integration, Erlang sojourn times.
6. **Week 4.1 BayesOpt Labs (`assessment/bayesopt-notebook.ipynb`, `01-practical-one.*`, `_notebooks/bayesopt-notebook.ipynb`):** **Matérn-3/2 & Matérn-5/2** kernels; sequential BO loop; empirical distribution over $\arg\min f$; **Thompson Sampling** vs. **Expected Improvement** $\alpha_{\text{EI}}(x) = (f_*-\mu)\Phi(\frac{f_*-\mu}{\sigma}) + \sigma^2\mathcal{N}(f_*|\mu,\sigma^2)$; **simple regret** analysis across restarts, lengthscales, initial sizes (1–6), and observation noise on 1D $f(x)$ & 2D Rosenbrock (`scipy.optimize.rosen`); 9 conceptual questions.
   - *Prereqs:* Truncated normal expectations ($\Phi, \phi$), GP conditioning, Matérn differentiability.
7. **Week 5.1 Probabilistic Numerics (`_lectures/05-01-probabilistic-numerics.html`, commented out!):** Aleatoric vs. Epistemic vs. Computational uncertainty; **Bayesian Quadrature** (O'Hagan 1991) $p(F|Y)=\mathcal{N}(\mu_F, k_F)$ for $F=\int f(x)\,d\nu(x)$; integrand-variance vs. integral-variance-reduction design rules; $F=\int_{-3}^3 e^{-\sin^2(3x)-x^2}dx < \sqrt{\pi}$.
   - *Prereqs:* Measure notation $d\nu$, Dirac delta functionals, Gaussian integrals, linear functionals of GPs.
8. **Week 5.2 Emukit & Experimental Design (`05-02-emukit-and-experimental-design.*`):** GPy tutorial (RBF, Matérn-5/2, Bias, ARD, L-BFGS-B); GP emulation of Friedman packing & 2D **Branin** function for UQ ($\langle f(U)\rangle$ and $P(f(U)>200)$); DoE & Latin hypercube (`pyDOE`); Emukit modular loop; Active Experimental Design on Forrester function via **Uncertainty Sampling** ($a_{\text{US}}=\sigma^2$) and **Integrated Variance Reduction** ($a_{\text{IVR}}(\mathbf{x}) = \int[\sigma^2(\mathbf{x}')-\sigma^2(\mathbf{x}';\mathbf{x})]d\mathbf{x}'$); 4 inline exercises (incl. `scikit-learn` GP wrapper).
   - *Prereqs:* Multivariable MC integration, L-BFGS-B, Schur-complement GP posterior variance updates.
9. **Week 6.1 Sensitivity Analysis & Practical 2 (`06-01-sensitivity-analysis.*`, `02-practical-two.ipynb`):** Local Jacobian vs. global variance-based sensitivity; **Hoeffding–Sobol (ANOVA) decomposition** $g(\mathbf{x}) = g_0 + \sum g_i + \sum g_{ij} + \dots$; orthogonal variance decomposition; first-order $S_i$ & total-effect $S_{T_i}$ Sobol indices; **Ishigami** benchmark (analytic vs. MC vs. GP-emulated MC); 4D **Catapult** active experimental design + Sobol sensitivity.
   - *Prereqs:* Law of total variance, $L^2$ orthogonality of conditional expectations, MC integration.
10. **Week 6.2 Multifidelity, Deep GPs & Mountain Car (`06-02-multifidelity.*`):** **Kennedy & O'Hagan (2000)** linear multi-fidelity block-GP $f_{\text{high}} = f_{\text{err}} + \rho f_{\text{low}}$ (Forrester); **Perdikaris et al. (2017)** nonlinear multi-fidelity $f_{\text{high}} = \rho(f_{\text{low}})+\delta(x)$; **Deep GPs** (Damianou & Lawrence 2013, Markov chain composition, `deepgp` on Olympic marathon); **Mountain Car** (`MountainCarContinuous-v0`) comparing direct BO (37,500 calls) vs. dynamics-emulator BO (500 calls) vs. multi-fidelity setup (exercise dropped from compiled HTML/ipynb, present only in `_lamd/multifidelity.md:145`).
    - *Prereqs:* Block-matrix multi-output GPs, Markov chain factorization, Deep GP VI, discrete-time control.
11. **Weeks 6–8 Guest Case Studies (`_casestudies/*.html`, 10 files):** Metadata + external links only (TTI Explorer, Causal Inference, Climate Downscaling, Protein Data, MiniSCOT, Elasticity, Ice Sheet PDEs, ML Multiverse, Active Learning).

### Key Source Errata, Live Code Bugs & Ecosystem Deprecations (`mlphysical`)
- **Critical Live Code Bugs:**
  1. `assessment/gaussianprocess-notebook.ipynb`: Cell 6 `rbf_kernel` indents `K = ...` inside `else:` (`UnboundLocalError` when `x2=None`) and divides by `lengthscale` not `2*lengthscale**2`; `white_kernel` misses tuple parens in `np.zeros(a, b)` (`TypeError`); Cell 16 `gp_prediction` passes 5 swapped args to 4-arg `rbf_kernel` (`TypeError`); Cell 22 JAX block calls non-differentiable `scipy.spatial.distance.cdist` inside `jax.grad`, uses `x2 == None`, undefined global `x`, out-of-bounds `argnums=3`, and 1-arg `dLdtheta(theta)`.
  2. `assessment/bayesopt-notebook.ipynb`: Cell 3 `Rosenbrock2D` uses `meshgrid` ($N^2$ grid) and broadcasts `(N^2,)+(N^2,1)` into `(N^2,N^2)`; Cell 19 `expected_improvement` loops over global `X` and divides by `0` when `varSigma==0`; Cell 23 `np.linspace(, 10)` is a `SyntaxError`.
  3. `01-practical-one.*`: Swaps `theta[0]`/`theta[1]` mid-file; same `cdist`-in-`jax.grad` bug + undefined `w` + gradient descent instead of ascent.
  4. `02-02-practical-gaussian-processes.*`: `sparse_gp` mixes whitened `AAT` with unwhitened `Kuu`, double-inverts `Kuu`, and omits `1/noise_var` on predictive mean; `kl_divergence` uses `np.linalg.det` right after warning against it.
  5. `05-02-emukit-and-experimental-design.*`: Cell 197 swaps `'true function'`/`'estimated function'` legend; Cell 196 clobbers `x, y`.
  6. `06-02-multifidelity.*`: Cells 255 & 258 pass **wrong stale model** (`model_emukit` from direct BO) into `ExpectedImprovement` for the dynamics-emulated BO loop! Cell 234 imports removed `IPython.html.widgets`.
  7. `03-01-simulation.*`: Divides by `ells = 0` before zeroing `Cells[0:2]`.
- **Mathematical / Factual Errata (12 flagged):** GP marginal likelihood integrates $d\theta$ instead of $df$ and drops $\log$; Cholesky log-det writes $2\sum \ell_{ii}$ (missing $\log$); Jensen omits $p(x)$; Titius–Bode uses `0.5` not `0.4`; Game of Life loneliness rule wrong ("two or fewer"); CMB recombination states $3\times 10^8\text{ K}$ (actually $\sim 3{,}000\text{ K}$); calls SciPy `'RK45'` Runge-Kutta-Fehlberg (actually Dormand–Prince); RBF kernel missing $\ell^2$; Branin typo `s(1-t cos(x1))`; IVR labeled $a_{\text{LCB}}$; Ishigami omits ANOVA mean-centering and total-effect formula uses wrong subscript $p(\mathbf{x}_{\sim i})$ instead of $p(x_i)$; multi-fidelity $T$-level writes $f_t = f_t + \rho f_{t-1}$ instead of $\delta_t$.
- **Broken Compilation / Legacy Stack:** `_lectures/05-01-probabilistic-numerics.html` commented out; unclosed Liquid `{%-if-%}` in `_includes/module_summary.html`; first-word stripping bug across `_casestudies/*.html`; unexpanded `\expectationDist` and 28 `\...Picture` macros; relies heavily on deprecated **`GPy`**, **`deepgp`**, **`emukit`**, **`pyDOE`**, **`pods`**, and legacy **`gym`** (migrate textbook labs to `GPyTorch` / `BoTorch` / `GPJax` / `scipy.stats.qmc` / `gymnasium`).
- **Skipped Files (338):** **22 PDFs** (5 in `notes/`, 2 in `_practicals/bin/`, 15 in `slides/` — containing all core theory for Ek's 5 sessions + case studies), 2 PPTXs, 134 SVGs (many mathematical schematics & GP/Deep-GP diagrams), 113 PNGs, 36 JPGs, 11 GIFs, 12 JS (`ballworld`), 4 CSS/SCSS, 2 CSV, 1 `.el`, 1 `.url`.

---

## 6. Repository 4: `dl_for_computer_vision` (Cambridge 4F12)

- **Lecturer:** Matthew A. Johnson (University of Cambridge Engineering Part IIB 4F12, MIT 2024).
- **Pedagogical Role:** Interactive teaching demos & lecture notebooks (**0 graded coursework assignments**).
- **Files Read:** 31 readable files (`lecture_notes_0/1/2.ipynb`, 22 `.py` modules, `README.md`, `Plan.md`, `requirements.txt`, `.flake8`, `.gitignore`, `LICENSE`) + 26 JSON schemas audited (`data/language_6.json`: 3 languages × 8,391 6-char words; 25 `networks/*.json` architecture specs).

### Core Concepts & Derivations Present Across the 3 Notebooks & 22 Modules
- **Notebook 0 (`lecture_notes_0.ipynb` + `activations.py`, `perceptron.py`, `gradient_descent.py`, `multiperceptron.py`, `mlp.py`, `datasets.py`):**
  - McCulloch–Pitts → Rosenblatt binary perceptron ($E_P(\mathbf{w})=-\sum_{n\in\mathcal{M}}\mathbf{w}^\top\mathbf{x}_n t_n$, online update); multiclass `linear -> tanh -> softmax` from-scratch NumPy backprop; Shannon entropy $H(P)$, KL divergence $D_{\mathrm{KL}}(P\|Q)$, cross-entropy $H(P,Q)$, softmax-CE gradient $\partial L/\partial y_i = s_i - t_i$; SGD, train/val/test splits; XOR/Bullseye manual feature maps vs. 1-hidden-layer PyTorch MLP & 3D latent hyperplane visualization; input-space L2-regularized targeted MNIST adversarial attack; Momentum, step/inverse LR decay, Adam; 20-layer vanishing gradients ($\sigma$ vs. ReLU).
- **Notebook 1 (`lecture_notes_1.ipynb` + `filters.py`, `pooling.py`, `cnn.py`, `resnet.py`, `vae.py`, `salience.py`, `yolo.py`, `facenet.py`, `adversarial.py`):**
  - 2D convolution & hand-crafted filter banks (blur, edge, bar, LoG blob), `im2col` GEMM unrolling; Avg/Max pooling; `SimpleCNN`, `PoolingCNN`, `CifarCNN`, `NIN`, `FCNSimple` (GAP spatial class heatmaps); 10-crop augmentation & BatchNorm; AlexNet, ResNet-34/50, pretrained `FCN-ResNet50` COCO semantic segmentation; **Convolutional VAE** (reparameterization, BCE + Gaussian KL ELBO, 2D latent spiral) & stride-2 transposed convolution; **Grad-CAM** salience on ResNet-50; **YOLO11n** detection; **FaceNet** (frozen ResNet-50 + unit-circle head) with **Triplet Loss** $[\|z_a-z_p\|^2 - \|z_a-z_n\|^2 + \alpha]_+$; targeted ResNet-50 adversarial attack (`panda -> soccer ball`).
- **Notebook 2 (`lecture_notes_2.ipynb` + `rnn.py`, `patch_clustering.py`, `transformers_model.py`, `clip.py`, `dino.py`):**
  - **Elman RNN**, BPTT vanishing gradient, causal next-token self-supervision, 3-language char modeling & $7\times 7$ EMNIST $4\times 4$ patch sequences; Bernoulli & 4-component **Bernoulli Mixture** pixel decoder; transfer learning; LSTM gate equations *(markdown only — no LSTM code!)*.
  - 1D & 2D **Fourier Positional Encodings** (1D periodic regression & 2D `cat.jpg` implicit neural representation); from-scratch **SDPA** $\text{softmax}(QK^\top/\sqrt{d_k})V$, **MHSA**, Post-LN `TransformerBlock` (GELU); **ViT** (`[CLS]` attention on EMNIST/Language/CIFAR-10); **Decoder-only GPT** (causal $-\infty$ mask + K-means $K=128$ quantized EMNIST patches); temperature, Top-K, Top-P (nucleus), and **Beam Search** decoding; **Encoder-Decoder Transformer VLM** for handwritten UK postcode OCR; SOTA survey: VGGT (2025), **OpenCLIP** zero-shot & cosine similarity heatmap, **DINOv2** ($\mathcal{L}_{\text{DINO}}, \mathcal{L}_{\text{iBOT}}$, PCA+KMeans foreground patch correspondence).
- **Tooling:** `network_diagram.py` (1,718-line `drawsvg` SVG generator from `networks/*.json`), `download_results.py` (downloads 25 pre-computed `.results` + `yolo11n.pt`).
- **Math Prerequisites:** Multivariable chain rule & matrix gradients, entropy/KL/cross-entropy, momentum/Adam, 2D discrete convolution & `im2col`, Gaussian KL / VAE ELBO, metric triplet geometry, Fourier bases, Hadamard product, $\mathrm{erf}$/GELU, K-means, beam search, cosine similarity, PCA.
- **Libraries:** PyTorch, Torchvision, `open_clip`, `ultralytics`, `scikit-learn`, `scikit-image`, NumPy, SciPy, Matplotlib, PIL, `ipywidgets`, `drawsvg` (missing from `requirements.txt`).

### Critical Security, Live Code & Math Errata (`dl_for_computer_vision`)
1. **SECURITY ISSUE:** `api_key.txt` (115 bytes) is **tracked in git** and absent from `.gitignore` (not read/printed; called by broken Azure Vision v2.1 demo in `lecture_notes_0.ipynb` Cell 5 which also sends invalid single-quoted JSON and a local path as `"url"`).
2. **`transformers_model.py` (`Transformer.forward`, L522–524 — CRITICAL ARCHITECTURE BUG):** Encoder stack never reassigns `input_tokens = enc(input_tokens)` — runs 6 parallel 1-layer encoders on raw input instead of a 6-layer stacked encoder!
3. **`transformers_model.py` (`train_transformer`, L585–587, L617, L642 — CRITICAL ACCURACY BUG):** Double `[:, :-1]` slicing drops last postcode char AND batch-size division caps reported postcode accuracy at $7/8 = 87.5\%$. Also `GridPosition.__init__` (L788) tuple-unpacking `TypeError`, `postcodes_slider_data` (L1628) omits `start_token`, `SupervisionKind` trailing-comma tuples.
4. **`facenet.py` L164 (`get_valid_triplets` — CRITICAL PRECEDENCE BUG):** `metric > 0 & (ap < an)` parses as `metric > (0 & (ap < an))` = `metric > 0`, **disabling semi-hard negative mining**! Also uses unsquared L2 norm vs. notebook's squared L2 norm.
5. **`vae.py` L129–135:** Accepts `kld_weight=0.00025` and ignores it (`loss = bce_loss + kl_loss`).
6. **`resnet.py` L48:** `np.stack` over 32 `data/coco/*.jpg` (20 distinct sizes) crashes with `ValueError` standalone.
7. **`datasets.py`:** `MetricDataset.to_torch()` (L613–615) completely broken; `cluster_patches()` crashes on duplicate centroid merges; `MulticlassDataset.save()` misses `ax`.
8. **Notebook Runtime Bugs:** `lecture_notes_0` Cell 49 `NameError` (`forward`, `Snapshot`); `lecture_notes_1` Cell 61 `IntSlider(max=32)` `IndexError` on 32 images; `lecture_notes_2` lacks cached `periodic_*.results`; `dino.py` uses `torchvision.io.decode_image` (needs `>=0.19`, contradicting `requirements.txt` `>=0.15`).
9. **PyTorch Hygiene:** 5 model classes (`MultiLayerPerceptron`, `SimpleCNN`, `PoolingCNN`, `CifarCNN`, `FCNSimple`) override `__call__` instead of `forward`; 6 modules omit `torch.no_grad()` in validation/eval.
10. **Math Errata in Notebooks:** `lecture_notes_0` Cells 42/46 (softmax chain rule $\partial y_k$ vs $\partial y_i$, transposed $\mathbf{x}\delta^\top$, scalar bias grad $\sum_i\delta_i$); `lecture_notes_1` Cell 32 (AvgPool sums 16 terms $0..3$ instead of 9 terms $0..2$); `lecture_notes_2` Cell 13 ($2^{24}$ bit error for 16-px patch), Cell 22 (**swapped LSTM gate activations** $\mathbf{i}_t=\tanh$, $\mathbf{c}_t=\sigma$), Cell 35 (**LayerNorm variance squares outside the sum**), Cell 60 (falsely states CLIP generates images from text); `adversarial.py` misdescribed as FGSM in README/Plan (actually iterative L2 GD); no LSTM code exists in `rnn.py`.
11. **`network_diagram.py` bugs:** `Transition.create` overwrites `"Sigmoid"` to `Linear`; `ResBlock.layout` omits `addOutput()`; wrong `ConvolutionalTranspose` output-size formula; `layoutGELU` copy-pastes `layoutSiLU`.
- **Equations/Diagrams Trapped in Media (92 skipped: 47 `.jpg`, 17 `.png`, 27 `.svg`, 1 `.mp4`):** Matrix/attention equations live inside `images/im2col.svg`, `images/conv_mult.svg`, `images/mhsa_lookahead.svg`, plus 24 architecture SVGs and 17 conceptual PNGs (`triplet_loss.png`, `dino_loss.png`, `ibot_loss.png`, `convolutionExample.png`, `transposed_convolution.png`, etc.).

---

## 7. Repository 5: `MLMI13` (Cambridge Sentiment Analysis Practical)

- **Course:** Cambridge MLMI13 (Dr. Kate Knill, Adian Liusie; based on Pang, Lee & Vaithyanathan 2002 and MLSALT13).
- **Files Read (9):** `README.md`, `Analysis.py`, `Classifiers.py`, `Corpora.py`, `Extensions.py`, `Lexicon.py`, `Statistics.py`, `practical.py`, `practical.ipynb`.
- **Core Concepts & Coursework Progression (Official Starter Skeleton with `#TODO` Q0–Q8):**
  - **Q0 (`Corpora.py`, `Lexicon.py`):** Parse 2,000 IMDB movie reviews (`data/reviews`, 1000 POS / 1000 NEG, `.tag` POS-tagged vs `.txt` raw, 10 CV folds `cv0..cv9`, optional Porter stemming & POS tags); build lexicon sentiment classifier from `data/sent_lexicon` (`weaksubj`/`strongsubj` × polarity) with bias-offset `threshold=8` (binary vs. magnitude-weighted).
  - **Q1–Q2 (`Classifiers.py` `NaiveBayesText`):** Multinomial Naive Bayes text classifier (log-space priors & word conditionals) without vs. with Laplace (add-1) smoothing.
  - **Q3 (`Analysis.py` `Evaluation`):** 10-fold cross-validation (`crossValidate`), accuracy (`getAccuracy`), and fold standard deviation (`getStdDeviation`).
  - **Q4–Q5 (`practical.py`/`.ipynb`):** Ablations on Porter stemming (feature-count reduction) and n-gram features (`bigrams`, `trigrams`).
  - **Q6–Q7 (`Classifiers.py` `SVMText`):** Support Vector Machine (`sklearn.svm.SVC`) on bag-of-n-grams, word+POS tuples, and open-class-only filtering (`NN`, `JJ`, `RB`, `VB`).
  - **Q8 (`Extensions.py` `SVMDoc2Vec`):** Pre-trained `gensim.models.Doc2Vec` document embeddings normalized to $[-1, 1]$ fed to SVM.
  - **Statistical Significance (`Statistics.py` `SignTest` — pre-implemented):** Exact two-tailed **Sign Test** with tie-splitting ($n = 2\lceil t/2\rceil + n_+ + n_-$, $k = \lceil t/2\rceil + \min(n_+, n_-)$, $p = 2\cdot 0.5^n \sum_{i=0}^k \binom{n}{i}$ using `decimal.Decimal` + `scipy.special.comb(..., exact=True)`).
- **Math Prerequisites:** Discrete Bayes' rule & conditional independence (Multinomial NB), add-1 smoothing, $k$-fold CV variance, margin classification (SVM), exact binomial Sign Test, distributed document embeddings (Doc2Vec).
- **Key Notation:** `prior`, `condProb`, `vocabulary`, `ties`/`plus`/`minus`, $n, k$, `p_value` ($\alpha=0.05$).
- **Libraries:** Python 3 (`nltk`, `scikit-learn`, `scipy.special`, `gensim`, `numpy`, `decimal`).
- **Source Errata & Live Bugs (CRITICAL IN OFFICIAL STARTER CODE!):**
  1. **`Classifiers.py` L161–164 (`SVMText.extractReviewTokens` — CRITICAL LIVE BUG):**
     ```python
     if self.bigrams:
         for bigram in ngrams(review,2): text.append(term)
     if self.trigrams:
         for trigram in ngrams(review,3): text.append(term)
     ```
     Appends `term` (the last unigram token from the preceding loop!) instead of `bigram` / `trigram`! (And raises `UnboundLocalError` on empty reviews.)
  2. **`Lexicon.py` L19 vs L25 (CRITICAL DOCSTRING/CODE MISMATCH):** `get_lexicon_dict()` stores `lexicon_dict[word] = [magnitude, polarity]` (e.g. `["weaksubj", "negative"]`), whereas `classify()`'s docstring states `[polarity_info, magnitude_info]` (`["negative", "strongsubj"]`) — **reversed indices**! Also duplicate `from Analysis import Evaluation` on L1–2.
  3. **`README.md`:** Calls `Analysis.py` `"Evaluation.py"`; lists `scikit` instead of `scikit-learn`; typos (`partialy`, `compelte`, `classifcation`, `compatabile`). `practical.py`/`.ipynb` typo `signifance`; `SVMText.__init__` has stale `svmlight_dir` docstrings (duplicated twice); `Evaluation.getStdDeviation()` iterates 11 times if `len(predictions) % 10 != 0`.
- **Skipped Files (4,011):** 6 `.ipynb_checkpoints` + 4,005 corpus files (`data/reviews`: 2,000 `.tag`, 2,000 `.txt`; 2 `.tar.gz`, 2 `.zip`, `data/sent_lexicon`).

---

## 8. Repository 6: `4M24` (Cambridge Computational Statistics and Machine Learning)

- **Course:** University of Cambridge Engineering Part IIB / MPhil `4M24` (interactive lecture-companion demos, **0 graded coursework skeletons**).
- **Files Read (13):** `README.md` + 12 lecture notebooks (`Lecture_01`, `02`, `03`, `05`, `06_gibbs`, `06_probit`, `07`, `08`, `10`, `11`, `12`, `14`). (Note: Lectures 4, 9, 13 do not exist in repo or checkpoints.)

### Notebook-by-Notebook Concepts, Prerequisites & Notation
1. **`Lecture_01.ipynb` (Monte Carlo Integration & CLT):** Approximating $A=\int_0^1 e^{-x}dx = 1-e^{-1}$ via $A^* = \frac{1}{N}\sum f(X^i)$, CLT $\frac{1}{N}\sum f(X^i)\sim\mathcal{N}(\mathbb{E}[f], \sigma_f^2/N)$ with exact $\sigma_f^2 = -\frac{1}{2}+\frac{2}{e}-\frac{3}{2e^2}$, $\sigma_f/\sqrt{N}$ decay, smooth vs. spiky integrand convergence ($s=0.1$ vs $10^{-5}$).
2. **`Lecture_02.ipynb` (Importance Sampling):** Rare-event estimation $I = P(T_{\text{life}} \ge 25) = e^{-25}$ for $\mathrm{Exp}(1)$ vs. shifted Gaussian proposal $q(x)=\mathcal{N}(25,1)$, $I^* = \frac{1}{N}\sum f(X^{(i)})p(X^{(i)})/q(X^{(i)})$, acceptance timing comparison.
3. **`Lecture_03.ipynb` (Pointwise vs. Uniform Convergence & Riemann Integration):** $f_n(x)=x^n$ (pointwise, discontinuous limit) vs. $g_n(x)=x/n$ (uniform); counterexample to swapping limit and integral $f_n(x)=2n^2 x e^{-n^2 x^2}$ ($\lim\int = 1 \neq \int\lim = 0$); upper/lower Riemann sums ($\sup/\inf$) converging on a 2-Gaussian mixture.
4. **`Lecture_05.ipynb` (Metropolis–Hastings MCMC):** Symmetric Gaussian random-walk MH targeting $\mathcal{N}(0,1)$, acceptance ratio $\alpha(x,y) = \min(1, \frac{\pi(y)q(y,x)}{\pi(x)q(x,y)})$, mixing & burn-in experiments ($\sigma=0.05$, `initial=15`).
5. **`Lecture_06_gibbs.ipynb` (Gibbs Sampling):** Exact conditionals $y_1|x_2 \sim \mathcal{N}(\rho x_2, 1-\rho^2)$ for bivariate Gaussian $\mathcal{N}(0, \mathbf{C})$, demonstrating slow mixing as $\rho \to 0.995$.
6. **`Lecture_06_probit.ipynb` (Bayesian Probit Regression via Data-Augmentation Gibbs vs. MLE):** Probit model $p(t=1|\mathbf{x},\boldsymbol{\beta})=\Phi(\boldsymbol{\beta}^\top\mathbf{x})$; MLE log-likelihood gradient $\sum_i \frac{t_i-\Phi_i}{\Phi_i(1-\Phi_i)}\phi_i \mathbf{x}^{(i)}$ via gradient ascent; **Albert & Chib data-augmentation Gibbs sampler** ($\boldsymbol{\beta}|\mathbf{y}\sim\mathcal{N}((\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}, (\mathbf{X}^\top\mathbf{X})^{-1})$, $y_i|\boldsymbol{\beta},t_i \sim \mathrm{TN}_{(0,\infty)}$ or $\mathrm{TN}_{(-\infty,0)}$); MC posterior predictive $\frac{1}{n}\sum \Phi(\boldsymbol{\beta}^{(i)\top}\mathbf{x}^*)$.
7. **`Lecture_07.ipynb` (Completeness & Cauchy Sequences):** Incompleteness of the open unit disk $V=\{v\in\mathbb{R}^2:\|v\|_2<1\}$ via Cauchy sequence $v_n = [\sqrt{\frac{1}{2}(1-\frac{1}{n})}, \sqrt{\frac{1}{2}(1-\frac{1}{n})}]^\top \to [\frac{1}{\sqrt{2}},\frac{1}{\sqrt{2}}]^\top \notin V$.
8. **`Lecture_08.ipynb` (RKHS & Representer Theorem):** Regularized empirical risk $\frac{1}{N}\sum|f(x_i)-y_i|^2 + \lambda\|f\|_{\mathcal{H}}^2$, $\hat{f}(\cdot)=\sum\alpha_n k(\cdot, x_n)$, $\|f\|_{\mathcal{H}}^2=\alpha^\top K\alpha$, linear system $(K+\lambda N I)\alpha = y$ solved with RBF kernel (`scipy.spatial.distance_matrix`, `np.linalg.lstsq`).
9. **`Lecture_10.ipynb` (Gaussian Measures in Hilbert Space & Curse of Dimensionality):** Mutually singular measures ($\nu\perp\mu$, illustrated by `img/sm.png`); **Kakutani's Theorem** for infinite Gaussian product measures ($\sum_k (\frac{\sigma_k^\nu-\sigma_k^\mu}{\sigma_k^\mu})^2 < \infty$), Feldman–Hájek dichotomy ($\mathcal{N}(0,\sigma)$ vs $\mathcal{N}(0,\alpha\sigma)$); Radon–Nikodym derivative convergence for $\beta_k = 2^{-k}$ vs divergence for $\beta_k=1$; dimension-dependent MH acceptance decay ($d=1\dots 39$).
10. **`Lecture_11.ipynb` (Infinite-Dimensional MCMC: pCN vs. GRW):** Non-parametric log-density estimation via truncated Fourier series with Karhunen–Loève Gaussian prior $\mathcal{N}(0,C)$; **Gaussian Random Walk (GRW)** ($v=u+\beta\eta$, $\alpha=\min(1, e^{I(u)-I(v)})$) vs. **Preconditioned Crank–Nicolson (pCN)** ($v=\sqrt{1-\beta^2}u + \beta\eta$, $\alpha=\min(1, e^{\Phi(u)-\Phi(v)})$); mesh-refinement robustness test ($d\in\{10,40,160\}$) on bimodal likelihood $\exp(-4(x_0^2-1)^2)$ with trace-class prior $\mathrm{Var}(x_k)=(k+1)^{-2}$.
11. **`Lecture_12.ipynb` (Langevin MCMC: ULA vs. MALA):** Overdamped Langevin SDE $d\mathbf{X}_t = -\nabla U(\mathbf{X}_t)dt + \sqrt{2}d\mathbf{B}_t$; Euler–Maruyama **Unadjusted Langevin Algorithm (ULA)** exact stationary covariance bias $\Sigma(I - \frac{\gamma}{2}\Sigma^{-1})^{-1}$ for Gaussian targets; **Metropolis-Adjusted Langevin Algorithm (MALA)** asymmetric proposal $q(X_{k+1}|X_k)=\mathcal{N}(X_k+\gamma\nabla\log\pi(X_k), 2\gamma I)$ eliminating bias vs. vanilla MH.
12. **`Lecture_14.ipynb` (Parallel Tempering MCMC):** Tempered multimodal Gaussian mixture $\pi_\beta(x) = \pi(x)^\beta$ ($\beta\in\{1, 0.5, 0.2, 0.05\}$); deterministic **even-odd swap schedule** with swap acceptance $\min(1, \frac{\pi_a(x_b)\pi_b(x_a)}{\pi_a(x_a)\pi_b(x_b)})$.

- **Math Prerequisites (beyond basic linear algebra):** Probability & CLT, real analysis (pointwise/uniform convergence, Cauchy sequences, completeness, Riemann/Lebesgue integration), measure theory (singular measures, absolute continuity, Radon–Nikodym derivative, Kakutani's theorem), Hilbert spaces & RKHS, Karhunen–Loève expansion, Markov chains & detailed balance, stochastic differential equations (Langevin SDE, Brownian motion, Euler–Maruyama discretization).
- **Libraries:** `numpy`, `scipy.stats`, `scipy.spatial`, `scipy.integrate`, `matplotlib`.

### CRITICAL Mathematical & Live Code Errata (`4M24`)
1. **`Lecture_10.ipynb` (3 MAJOR MATH ERRORS):**
   - Cell 5 (**Kakutani's Theorem wrong criterion**): Writes `If H(ν, μ) < ∞, ν << μ`! Every Hellinger factor $\le 1$, so $H\le 1 < \infty$ ALWAYS! True Kakutani dichotomy is **$H(\nu,\mu) > 0 \iff \nu \sim \mu$** vs. **$H(\nu,\mu) = 0 \iff \nu \perp \mu$**.
   - Cell 5 Gaussian Hellinger affinity omits the square on $(m_k^\nu - m_k^\mu)^2$.
   - Cell 6 Radon–Nikodym derivative $\frac{d\nu}{d\mu}$ omits the square root on $1/\sqrt{1+\beta_k}$ AND has the **inverted ratio/sign** (actually writes an un-rooted $\frac{d\mu}{d\nu}$); Cell 9 code computes `f2/f1` ($\frac{d\mu}{d\nu}$) starting at $i=0$ ($\beta_0=1$) and labels plot $d\mu/d\nu$, contradicting Cell 6!
2. **`Lecture_11.ipynb` (2 CRITICAL MATH/CODE BUGS + 3 SUBTLE BUGS):**
   - Cells 9 & 12 (**MISSING `exp(...)`**): Write $\alpha(u,v) = \min(1, I(u)-I(v))$ and $\min(1, \Phi(u)-\Phi(v))$ instead of $\min(1, \exp(\dots))$ (Python code in Cells 13–14 DOES include `np.exp`).
   - Cell 7 (`u(x,xi)` — **Fourier frequency bug**): Odd-index branch computes `i+1/2` ($1.5, 3.5, \dots$) instead of `(i+1)/2` ($1, 2, \dots$), and `i=0` uses `a_0` not `a_0/2`.
   - Cell 2 & 17 prior $C_{ii} = 1/(i+1)$ is NOT trace-class ($\sum 1/(i+1)=\infty$); Cells 21–22 average Fourier coefficients before normalizing (Jensen bias); Cell 31 hardcodes `/0.609`.
3. **`Lecture_07.ipynb` (2 MATH ERRORS):**
   - Cell 5 claims $\|v_n - v_m\| = |\frac{1}{m}-\frac{1}{n}|$; true norm is $\left|\sqrt{1-\frac{1}{n}} - \sqrt{1-\frac{1}{m}}\right|$.
   - Calls the open unit disk $V$ a `"Vector space"` (it is a metric subspace, NOT closed under addition or scalar multiplication).
4. **`Lecture_06_probit.ipynb` (LIVE CRASH + MATH TYPO):**
   - Cells 12–13: `initial = [1, 1, 1]` (Python `list`) with `beta += nu * g` (`np.ndarray`) invokes `list.__iadd__`, extending `beta` from length 3 to 6 on step 1 and crashing `np.dot(X, beta)` on step 2!
   - Cell 20: writes $\textit{TN}_{(\infty, 0)}$ missing the minus sign $(-\infty, 0)$; Cell 21 naive rejection loop can hang on extreme tails; Cell 26 `b0[np.where(...)]` crashes on histogram ties.
5. **`Lecture_01.ipynb` Cell 23:** Hardcodes `np.arange(1, 1001)` instead of `np.arange(1, n+1)` (crashes if `n != 1000`).
6. **`Lecture_03.ipynb` Cell 26 & `Lecture_14.ipynb` Cell 18:** Use removed **`np.int`** and **`np.float`** (`AttributeError` on NumPy ≥ 1.24). `Lecture_03` MD Cell 20 is truncated mid-word (`"Riemann inegr"`).
7. **`Lecture_05.ipynb` Cell 3:** Acceptance formula omits $\min(1, \cdot)$ (code includes it).
8. **`Lecture_08.ipynb` Cell 2:** Calls RKHS norm $\|f\|_{\mathcal{H}}^2$ `"the L_2 norm"`, writes reproducing property as `f = <f, k>`, drops factor of 2 in intermediate derivative.
9. **`Lecture_12.ipynb`:** Cell 17 MALA proposal omits dimension $d$ in $(4\pi\gamma)^{-d/2}$; Cell 10 `draw_arrows` scales arrows by eigenvalues $w$ (variance) instead of $\sqrt{w}$ (std dev); unescaped `\gamma` strings.
10. **Widespread minor bug:** `density="probability"` string passed to `plt.hist` in Lectures 5, 6, 11, 14 (should be `density=True`).
- **Skipped Files (25):** 24 `.ipynb_checkpoints` + 1 PNG (`img/sm.png`, singular-measures Venn diagram, not an equation).

---

## 9. Master Remediation Register (Fix Before Drafting Chapters/Labs)

### Priority 0 — Security & Corrupted Source Files
1. **`dl_for_computer_vision/api_key.txt`:** Tracked secret in upstream repo — never copy/reference; replace Azure Vision demo with a clean local example.
2. **`ucl-machine-learning-msc/comp0168/tutorial-notebooks/message-passing-tutorial/*` (6 files):** All 6 are corrupted GitHub HTML pages; source message-passing / belief-propagation theory & labs from Cambridge MLMI or rewrite cleanly.

### Priority 1 — Broken Math & Statistical Formulas to Correct in Textbook Text
1. **`4M24`:** Kakutani criterion ($H>0$ vs $H<\infty$, L10), Radon–Nikodym ratio & $\sqrt{1+\beta_k}$ (L10), missing `exp()` in GRW/pCN $\alpha$ (L11), $\|v_n-v_m\|$ and "open ball is a vector space" (L7), $\mathrm{TN}_{(-\infty,0)}$ (L6), MALA $(4\pi\gamma)^{-d/2}$ (L12), RKHS vs $L_2$ norm (L8).
2. **`dl_for_computer_vision`:** Swapped LSTM $\mathbf{i}_t/\mathbf{c}_t$ activations (`nb2` C22), LayerNorm squared outside sum (`nb2` C35), softmax/weight/bias backprop gradients (`nb0` C42/46), AvgPool $4\times 4$ vs $3\times 3$ limits (`nb1` C32), CLIP generative claim (`nb2` C60).
3. **`mlphysical`:** GP marginal likelihood $df$ vs $d\theta$ & missing $\log$, Cholesky $2\sum\log\ell_{ii}$, Jensen $p(x)$, Ishigami ANOVA centering & $S_{T_i}$ inner subscript $p(x_i)$, multi-fidelity $f_t=\delta_t+\rho f_{t-1}$, CMB recombination temperature ($3{,}000\text{ K}$).
4. **`UCL-MSc-DSML`:** AdaBoost reversed stopping condition & missing minus sign (`COMP0081`), KS critical value $\ln(\alpha/2)$ and $1-\alpha$ permutation quantile (`STAT0032`), BSM replicating portfolio long vs. short stock & `$102-$95=$7` (`COMP0164`).
5. **`ucl-machine-learning-msc`:** MAAI Lab 4 arithmetic $v=14/5$ (not $14/3$) and payoff table rows (`comp0124`).

### Priority 2 — Broken Starter/Reference Code to Rewrite Before Adapting into Companion Labs
1. **`MLMI13`:** Fix `SVMText.extractReviewTokens` appending `term` instead of `bigram`/`trigram`, and fix `Lexicon.py` reversed `[magnitude, polarity]` docstring.
2. **`comp0086` (`gibbs_sampler.py`):** Complete rewrite required (9 bugs incl. wrong Gamma signs/multipliers).
3. **`comp0137`:** Fix `05/functions.py` premature `return`, `04/functions.py` NLL/Hessian crashes, official `08/layers/sigmoid_layer.py` `sigmoid(dLdy)` bug, `06/practical2A/2B` `R[:, -2]` sign flip, and `03/Regress2` Woodbury branch.
4. **`comp0171`:** Fix `Seven scientists` reverse proposal scale (`0.15` vs `0.1`) & missing Hastings ratio, `CW1 Part 2` `torch.logdet(np.ndarray)`, `CW2 Part 1` frozen biases in SGLD & missing `net[4].bias`, and `7. GPs and NNs` NTK expectation-before-outer-product bug.
5. **`comp0168`:** Fix `PrototypeNetwork` double-sigmoid log-prob-as-logit bug, Python 2 `print`s, and `BO` tutorial bugs.
6. **`dl_for_computer_vision`:** Fix `Transformer.forward` non-stacking encoder, `train_transformer` double-slice 87.5% accuracy bug, `facenet.py` operator precedence (`&`), `vae.py` ignored `kld_weight`, `resnet.py` `np.stack` crash.
7. **`mlphysical`:** Fix `assessment/gaussianprocess-notebook.ipynb` (`rbf_kernel` indent, `white_kernel` tuple, `gp_prediction` args, `cdist` in `jax.grad`), `assessment/bayesopt-notebook.ipynb` (`Rosenbrock2D` meshgrid/broadcast, `linspace` syntax), `sparse_gp` double-inversion, Mountain Car stale `model_emukit`, and modernize away from deprecated `GPy`/`emukit`/`deepgp`/`gym`.
8. **`UCL-MSc-DSML`:** Fix `COMP0078` Laplacian LI/LKI, `COMP0081` `sqsplit` tie-skipping, `COMP0162` test-MCC leakage + dead `mha_tv` + broken early stopping, `COMP0197` `Beta(1,1)==Uniform(0,1)` + all-ones `test_mask`, `STAT0032` `stats.sem` $31.6\times$ bootstrap shrinkage + unpaired resampling.
9. **`comp0078` (Repo 1) & `comp0124` & `4M24`:** Fix `OvA-polynomial-kernel` `SyntaxError`/`TypeError`, `OvO` update bug, `MAAI-lab4` `np.float` & DFS mutation, `4M24` `list += ndarray` (`L6`), `np.int`/`np.float` (`L3/L14`), and Fourier `i+1/2` (`L11`).

### Priority 3 — Content Trapped in Images / PDFs / PPTXs
- **Inline PNG Attachments (4 total):** `UCL-MSc-DSML/COMP0078` OvA & OvO Kernel Perceptron pseudocode (2); `UCL-MSc-DSML/STAT0032` significance-test table & Wald test prompt (2).
- **SVGs with Matrix/Attention Equations (`dl_for_computer_vision`):** `images/im2col.svg`, `images/conv_mult.svg`, `images/mhsa_lookahead.svg` + 24 architecture SVGs.
- **Major PDF/PPTX-Only Theory Gaps (246 PDFs + 22 PPTXs skipped):**
  - `mlphysical`: Carl Henrik Ek's 5 core theoretical sessions (Beliefs, GP foundations, BayesOpt theory, RL, Probabilistic Numerics/Evidence) live in `notes/*.pdf` & `slides/l48-mlpw-*.pdf` (plus hidden HTML comment for PN).
  - `ucl-machine-learning-msc`: All lecture theory for `comp0078` (9 PDFs), `comp0082` (27 PDFs, 0 code), `comp0086` (7 PDFs), `comp0087` (2 PDFs, 0 code), `comp0124` (7 PDFs), `comp0137` (20 PPTXs + 7 PDFs), `comp0168` (8 PDFs, incl. Week 3 Numerical Integration), `comp0171` (25 PDFs), `comp0197` (10 PDFs).
  - `UCL-MSc-Data-Science-and-Machine-Learning`: 104 lecture/coursework/report PDFs across all 8 modules (notably `COMP0081` CW2 & `COMP0084` CW2 have no code at all).

---

## 10. [PDF/PPTX] Lecture-Slide Extraction Pass — STATUS: BLOCKED (no content extracted)

**Attempted:** targeted text extraction of mlphysical (22 PDFs + 2 PPTX), comp0171 (25 PDFs), comp0137 (20 PPTX + 7 PDFs), comp0082 (27 PDFs), comp0086 (7 PDFs), comp0087 (2 PDFs) ≈ 112 files.

**Blocker:** the sandbox has no network route to PyPI or the Ubuntu apt mirrors (`pip install pypdf pdfplumber python-pptx` → `No matching distribution`; `apt-get install poppler-utils` → `Temporary failure resolving`). No `pdftotext`, `mutool`, `qpdf`, `tesseract`, PyMuPDF or PyPDF2 present. A stdlib-only fallback (zipfile/XML for PPTX; zlib + text-operator parsing for PDFs) was started but was too slow and was stopped at the user's instruction before producing any validated output.

**Counts for this pass:** read **0** / skipped **~112** (all remain "present, not text-extracted" exactly as in Section 1). No scanned/image-only PDF classification was possible, and **no [PDF/PPTX]-tagged content is claimed**. Section 9 "Priority 3" gaps (Ek's 5 PDF-only sessions, comp0171 slides, comp0137 PPTX, etc.) therefore remain open.

### Self-Review & Audit Summary (updated)
- **File boundaries:** only `inventories/cluster2_ucl_cl.md` is modified in `ml-masters-textbook`.
- **Read vs skipped:** unchanged from Section 1 (PDFs 246 and PPTXs 22 still skipped); this pass added 0 reads.
- **No fabrication:** nothing in this file is derived from PDF/PPTX bodies.
- **Decision needed:** provide PDF-capable tooling (allow PyPI/apt, or supply pre-extracted text) to unblock.
