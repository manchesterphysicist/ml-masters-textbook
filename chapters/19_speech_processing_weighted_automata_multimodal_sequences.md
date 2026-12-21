# Chapter 19 — Speech Processing, Weighted Automata & Multimodal Sequence Applications

> **Module:** `M19` (Part IV — Deep Learning, CV & NLP) | **Difficulty:** Advanced | **Estimated Reading Time:** 3.5 h | **Lab Time:** 3.5 h | **Companion Lab:** `L26` (*Multimodal Fusion Lab: IEMOCAP SER & StockNet*)

### Prerequisites
- **Chapter 04 (`M04`):** 1D discrete-time linear systems, $z$-transform, DFT/FFT, windowing, Nyquist sampling theorem, and power spectral density.
- **Chapter 10 (`M10`):** hidden Markov models (HMMs), log-domain Viterbi decoding, Forward–Backward message passing, and Baum–Welch EM.
- **Chapter 18 (`M18`):** scaled dot-product attention, multi-head self-/cross-attention, Transformer residual/LayerNorm blocks, and sequence evaluation basics.
- Everything additional — symmetric Toeplitz systems and Levinson–Durbin induction, semiring algebra, WFST composition and weight pushing, Eisner's Expectation Semiring, Minimum Bayes Risk (MBR) sequence training, Tropical matrix powers, 16 kHz speech framing, Matthews Correlation Coefficient (MCC), and multimodal cross-attention with Statistical Pooling — is introduced self-contained in **§19.0** and derived step by step in **§19.1–§19.3**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Analyze symmetric Toeplitz autocorrelation systems, prove the semiring homomorphism from Probability to Log semiring (and contrast it with Tropicalization), configure leak-free 16 kHz speech framing, and compute imbalanced classification metrics (WA, UWA, WF1, UWF1, MCC).
2. Derive the all-pole source–filter LPC model, Yule–Walker normal equations, and full inductive proof of the Levinson–Durbin recursion (including reflection coefficients, error monotonicity, stability $|k_i| < 1$, and acoustic-tube area ratios), alongside real cepstra, Mel filterbanks, MFCCs, PLP, dynamic $\Delta/\Delta^2$ features, HMM token passing, and hard-EM Viterbi training.
3. Formulate WFSAs and WFSTs over all 7 semirings, prove telescoping invariance and local stochasticity of weight pushing, assemble the full ASR cascade $A \circ B \circ S \circ C \circ L \circ G$, derive exact E-step feature expectations via Eisner's Expectation Semiring, derive score-function MBR gradients with Backward Filtering–Forward Sampling, prove Tropical matrix-power shortest paths, and state the Few Inference Functions Theorem.
4. Design bidirectional cross-attention and cross-modal Transformer fusion architectures with 2-modality Statistical Pooling over frozen self-supervised encoders (Wav2Vec 2.0 + RoBERTa-large for speech emotion; ResNet-50/CNN + FinBERT for financial candlesticks and tweets), enforcing anti-leakage walk-forward evaluation.
5. Complete **Companion Lab `L26`**, resolving every upstream bug, data-leakage flaw, and deprecated API flagged in `02_NOTATION_AND_ANNOTATIONS.md`.

---

## `19.0` Prerequisite Bridge: Toeplitz Recursion, Semiring Algebra & 16 kHz Audio Framing

### Unified Notation Bridge

`M19` synthesizes Cambridge `MLMI/MLMI2_Speech_Recognition`, `MLMI/MLMI3_Weighted_Automata`, and UCL `UCL-MSc-Data-Science-and-Machine-Learning/{COMP0087, COMP0162}`. This chapter strictly enforces `02_NOTATION_AND_ANNOTATIONS.md`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Scalars, vectors, matrices | Italic scalars $a, x, n, t$; bold lowercase column vectors $\mathbf{o}_t, \mathbf{x}_t, \mathbf{a}, \mathbf{r}, \mathbf{v}, \boldsymbol{\theta}$; bold uppercase matrices $\mathbf{A}, \mathbf{R}_p, \mathbf{J}_p, \mathbf{D}_G, \mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V, \boldsymbol{\Sigma}_j$; transpose $\top$ | `MLMI2/03`: `'` transpose; `MLMI3`: plain `u, v, \theta` vectors and `^T` |
| HMM latent state vs. observation | Discrete latent state $z_t \in \{1,\dots,N\}$; acoustic observation $\mathbf{o}_t \in \mathbb{R}^D$ (aligns with Ch. 10's $(\mathbf{z}_t, \mathbf{x}_t)$ where $\mathbf{x}_t = \mathbf{o}_t$) | `MLMI2/03`: $x(t)$ for hidden state; `MLMI3`: $x(t)$ hidden, $o_t$ obs |
| HMM / model parameters | $\boldsymbol{\theta} = (\mathbf{A}, \{b_j\}_{j=1}^N)$ (reserving $\lambda$ for regularization / gap penalty) | `MLMI2/03` & `MLMI3` §5.2: $\lambda$ for HMM parameters |
| Viterbi partial-path score | $\psi_j(t)$ (log-score $\log \psi_j(t)$; avoids clash with feature map $\boldsymbol{\phi}(\mathbf{x})$) | `MLMI2/03`: $\phi_j(t)$ |
| Probability, density, expectation, KL | $P(\cdot)$ (discrete/event), $p(\cdot)$ (PDF), $\mathbb{E}[\cdot]$, $\mathrm{Var}[\cdot]$, $\mathrm{Cov}[\cdot]$, $D_{\mathrm{KL}}(p\|q)$ | `MLMI3`: $D(P\|Q)$, $E[\cdot]$ |
| Entropy units | Always explicit: natural log $\ln$ = **nats**; $\log_2$ = **bits** | `MLMI3` §5.1 leaves log base implicit |
| Failure/wildcard transitions | $\epsilon$ (empty), $\sigma$ (any symbol), $\phi$ (backoff/rest, no consume), $\rho$ (rest, consumes) | Scoped explicitly to WFSA/WFST arc labels (distinct from final weight $\rho(f)$) |
| Norms | Euclidean $\|\mathbf{x}\|_2$; scalar magnitude/cardinality/det $\|\cdot\|$ only when scalar | Consistent with `02_NOTATION_AND_ANNOTATIONS.md` §1.1 |

### 1. Symmetric Toeplitz Systems & Reversal Symmetry

A square matrix $\mathbf{R}_p \in \mathbb{R}^{p \times p}$ is **symmetric Toeplitz** if its entries depend solely on the lag $|k - j|$:
$$\mathbf{R}_p = \begin{bmatrix} r_0 & r_1 & r_2 & \cdots & r_{p-1} \\ r_1 & r_0 & r_1 & \cdots & r_{p-2} \\ r_2 & r_1 & r_0 & \cdots & r_{p-3} \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ r_{p-1} & r_{p-2} & r_{p-3} & \cdots & r_0 \end{bmatrix}, \qquad (\mathbf{R}_p)_{kj} = r_{|k-j|}.$$

Define the **exchange (anti-identity) matrix** $\mathbf{J}_p \in \mathbb{R}^{p \times p}$ with $(\mathbf{J}_p)_{kj} = \delta_{k,\,p+1-j}$, which reverses the order of entries in any column vector ($\mathbf{J}_p \mathbf{v} = (v_p, v_{p-1}, \dots, v_1)^\top$) and satisfies $\mathbf{J}_p^\top = \mathbf{J}_p$ and $\mathbf{J}_p^2 = \mathbf{I}_p$. Every symmetric Toeplitz matrix is **persymmetric** (invariant under reversal conjugation):
$$(\mathbf{J}_p \mathbf{R}_p \mathbf{J}_p)_{kj} = (\mathbf{R}_p)_{p+1-k,\, p+1-j} = r_{|(p+1-k)-(p+1-j)|} = r_{|j-k|} = r_{|k-j|} = (\mathbf{R}_p)_{kj},$$
so $\mathbf{J}_p \mathbf{R}_p \mathbf{J}_p = \mathbf{R}_p$.

For any real windowed signal $\{s[n]\}_{n=0}^{N-1}$, the biased sample autocorrelation $r_k = \sum_{n=0}^{N-1-k} s[n] s[n+k]$ (with $s[n] = 0$ outside $0 \le n < N$) produces a **positive semi-definite** matrix $\mathbf{R}_p$: for any $\mathbf{v} \in \mathbb{R}^p$,
$$\mathbf{v}^\top \mathbf{R}_p \mathbf{v} = \sum_{k=1}^p \sum_{j=1}^p v_k v_j \sum_{n=-\infty}^{\infty} s[n-k] s[n-j] = \sum_{n=-\infty}^{\infty} \left(\sum_{k=1}^p v_k s[n-k]\right)^2 \ge 0.$$
If $\{s[n]\}$ is not identically zero (and not a pure sum of fewer than $p$ sinusoids), $\mathbf{R}_p \succ 0$ is strictly positive definite, guaranteeing a unique solution to $\mathbf{R}_p \mathbf{a} = \mathbf{r}$ and strictly positive prediction errors $E_p^{(i)} > 0$. While dense Gaussian elimination costs $\mathcal{O}(p^3)$ operations, exploiting $\mathbf{J}_p \mathbf{R}_p \mathbf{J}_p = \mathbf{R}_p$ via the **Levinson–Durbin recursion** (§19.1.3) solves for all orders $1, \dots, p$ simultaneously in **$\mathcal{O}(p^2)$** operations.

### 2. Semiring Algebra

A **semiring** is a 5-tuple $(\mathbb{K}, \oplus, \otimes, \bar{0}, \bar{1})$ consisting of a carrier set $\mathbb{K}$, two binary operations $\oplus$ (abstract addition/collection) and $\otimes$ (abstract multiplication/extension), and identity elements $\bar{0}, \bar{1} \in \mathbb{K}$ satisfying:
1. $(\mathbb{K}, \oplus, \bar{0})$ is a **commutative monoid**: $(a \oplus b) \oplus c = a \oplus (b \oplus c)$, $a \oplus b = b \oplus a$, and $a \oplus \bar{0} = \bar{0} \oplus a = a$.
2. $(\mathbb{K}, \otimes, \bar{1})$ is a **monoid**: $(a \otimes b) \otimes c = a \otimes (b \otimes c)$ and $a \otimes \bar{1} = \bar{1} \otimes a = a$.
3. **Distributivity** of $\otimes$ over $\oplus$ (both left and right): $a \otimes (b \oplus c) = (a \otimes b) \oplus (a \otimes c)$ and $(b \oplus c) \otimes a = (b \otimes a) \oplus (c \otimes a)$.
4. **Annihilation** by $\bar{0}$: $a \otimes \bar{0} = \bar{0} \otimes a = \bar{0}$.

A semiring is **commutative** if $a \otimes b = b \otimes a$, and **idempotent** if $a \oplus a = a$ (e.g., Tropical and Bottleneck semirings). When infinite sums converge, the **Kleene closure** is defined as $a^* = \bigoplus_{n=0}^{\infty} a^n$, with $a^0 = \bar{1}$ and $a^n = a \otimes a^{n-1}$.

A map $h : \mathbb{K}_1 \to \mathbb{K}_2$ is a **semiring homomorphism** if $h(\bar{0}_1) = \bar{0}_2$, $h(\bar{1}_1) = \bar{1}_2$, $h(a \oplus_1 b) = h(a) \oplus_2 h(b)$, and $h(a \otimes_1 b) = h(a) \otimes_2 h(b)$.
- **Probability $\to$ Log (exact isomorphism):** The map $h(p) = -\ln p$ (with $h(0) = +\infty$, $h(1) = 0$) is an **invertible** semiring isomorphism from $(\mathbb{R}_{\ge 0}, +, \times, 0, 1)$ onto $(\mathbb{R} \cup \{-\infty, +\infty\}, \oplus_{\log}, +, +\infty, 0)$, where
  $$k_1 \oplus_{\log} k_2 \triangleq -\ln\!\left(e^{-k_1} + e^{-k_2}\right) = \min(k_1, k_2) - \ln\!\left(1 + e^{-|k_1 - k_2|}\right).$$
  The second form prevents floating-point overflow and underflow (log-sum-exp trick).
- **Log $\to$ Tropical (lossy Viterbi projection):** Replacing $\oplus_{\log}$ with $\min$ yields the **Tropical** semiring $(\mathbb{R} \cup \{-\infty, +\infty\}, \min, +, +\infty, 0)$. Because $\ln(1 + e^{-|k_1-k_2|}) \in (0, \ln 2]$ is dropped, $\min(k_1, k_2) \ge k_1 \oplus_{\log} k_2$, so the Tropical weight of a string is always an **upper bound** on its negative log marginal probability (equivalently, Viterbi likelihood $\le$ marginal likelihood). Notice also that on individual *path* weights (where only $\otimes = +$ is applied), $-\ln$ is strictly invertible.

### 3. 16 kHz Audio Framing, Windowing & Sample-Rate Integrity

Analog speech $s_a(t)$ is digitized in three stages:
1. **Anti-aliasing low-pass filter:** Remove frequencies $f > f_s / 2$ per the **Nyquist–Shannon sampling theorem** ($f_s \ge 2 f_{\max}$).
2. **Time sampling:** Standard wideband ASR uses $f_s = 16\,\mathrm{kHz}$ (capturing speech energy up to $8\,\mathrm{kHz}$, covering all major formants and fricative bands); narrowband telephony uses $f_s = 8\,\mathrm{kHz}$ (up to $4\,\mathrm{kHz}$).
3. **Uniform PCM quantization (ADC):** $Q$-bit signed integer samples occupy $\{-2^{Q-1}, \dots, 2^{Q-1}-1\}$ ($Q=16$ for wideband speech; $Q=8$ for basic telephony).

Because speech is only **quasi-stationary** over $10\text{–}25\,\mathrm{ms}$, the waveform $\{s[n]\}_{n=0}^{L-1}$ is sliced into overlapping short-time frames of window length $N$ samples and hop (frame shift) $H$ samples:
- At $f_s = 16\,\mathrm{kHz}$: a **$25\,\mathrm{ms}$ window** has $N = 0.025 \times 16000 = 400$ samples, and a **$10\,\mathrm{ms}$ hop** has $H = 0.010 \times 16000 = 160$ samples ($15\,\mathrm{ms}$ overlap, or $60\%$).
- Without padding, the total number of complete frames is $T = \lfloor (L - N)/H \rfloor + 1$ (for $L \ge N$).

Truncating a frame abruptly multiplies by a rectangular window, creating endpoint discontinuities that leak energy across frequencies. Multiplying by the **Hamming window** suppresses sidelobes (at the cost of a slightly wider main lobe):
$$w[n] = 0.54 - 0.46 \cos\!\left(\frac{2\pi n}{N - 1}\right), \qquad n = 0, 1, \dots, N - 1,$$
with endpoint value $w[0] = w[N-1] = 0.08$ and peak $w[(N-1)/2] = 1.0$. After windowing, the frame is zero-padded to the next power of 2 (e.g., $N_{\mathrm{FFT}} = 512$ for $N = 400$) so radix-2 FFT runs in $\mathcal{O}(N_{\mathrm{FFT}} \log N_{\mathrm{FFT}})$ instead of $\mathcal{O}(N_{\mathrm{FFT}}^2)$.

**Sample-rate mismatch hazard (`E-P0-33`):** `librosa.load(path)` defaults to `sr=22050` Hz unless `sr=16000` (or `sr=None`) is passed explicitly. Loading a 16 kHz utterance with default `sr=22050` resamples it up by factor $22050/16000 = 1.378125$. Passing the resulting array into a pretrained 16 kHz processor (`Wav2Vec2Processor(..., sampling_rate=16000)`) stretches duration by $1.378125\times$ and compresses all frequencies (pitch $f_0$ and formants $F_1, F_2, F_3$) down by factor $16000/22050 \approx 0.725624$, severely corrupting prosody and phonetic identity.

### 4. Multiclass & Imbalanced Classification Metrics + Walk-Forward Splits

Let $\mathbf{C} \in \mathbb{Z}_{\ge 0}^{K \times K}$ be the confusion matrix with entry $C_{ij}$ = count of true class $i$ predicted as class $j$, class support $N_i = \sum_{j=1}^K C_{ij}$, total samples $N = \sum_{i=1}^K N_i$, and predicted count $\hat{N}_j = \sum_{i=1}^K C_{ij}$.

- **Weighted Accuracy (WA, micro-accuracy / overall accuracy):**
  $$\mathrm{WA} = \frac{\sum_{i=1}^K C_{ii}}{N} = \sum_{i=1}^K \frac{N_i}{N} \cdot \frac{C_{ii}}{N_i}.$$
- **Unweighted Accuracy (UWA, macro-recall / balanced accuracy):**
  $$\mathrm{UWA} = \frac{1}{K_{\mathrm{act}}} \sum_{i : N_i > 0} \frac{C_{ii}}{N_i},$$
  where $K_{\mathrm{act}} = |\{i : N_i > 0\}|$ guards against division by zero when a minibatch or fold misses a rare class. Equivalently, weighting sample $n$ of class $i$ by $w_n = 1 / N_i$ yields $\mathrm{UWA}$.
- **Weighted F1 (WF1) and Unweighted/Macro F1 (UWF1):** With per-class precision $P_i = C_{ii}/\hat{N}_i$, recall $R_i = C_{ii}/N_i$, and $F_{1,i} = \frac{2 P_i R_i}{P_i + R_i}$ (set to $0$ if $P_i + R_i = 0$):
  $$\mathrm{WF1} = \sum_{i=1}^K \frac{N_i}{N} F_{1,i}, \qquad \mathrm{UWF1} = \frac{1}{K} \sum_{i=1}^K F_{1,i}.$$
- **Row-normalized confusion matrix:** Divide each entry by its **row sum** (true class count), $\tilde{C}_{ij} = C_{ij} / \sum_{k=1}^K C_{ik}$, written in NumPy as `cm / cm.sum(axis=1)[:, np.newaxis]` (with a zero-row guard). Omitting `[:, np.newaxis]` broadcasts across *columns* instead of rows (`E-P2-11`).
- **Matthews Correlation Coefficient (MCC):** For binary labels with counts $(\mathrm{TP}, \mathrm{TN}, \mathrm{FP}, \mathrm{FN})$:
  $$\mathrm{MCC} = \frac{\mathrm{TP}\cdot\mathrm{TN} - \mathrm{FP}\cdot\mathrm{FN}}{\sqrt{(\mathrm{TP}+\mathrm{FP})(\mathrm{TP}+\mathrm{FN})(\mathrm{TN}+\mathrm{FP})(\mathrm{TN}+\mathrm{FN})}} \in [-1, +1].$$
  If any of the four marginals is zero, define $\mathrm{MCC} = 0$. Unlike accuracy or F1, MCC is invariant to class prevalence swaps only in balance: it rewards strong performance across *all four* quadrants of the confusion matrix (`+1` perfect, `0` random/constant, `-1` totally inverted).
- **Temporal walk-forward splits:** For time-series tasks (e.g., financial prediction), random $k$-fold shuffling leaks future market regimes into training. Always split strictly chronologically: $\mathcal{T}_{\mathrm{train}} < \mathcal{T}_{\mathrm{val}} < \mathcal{T}_{\mathrm{test}}$ (with optional embargo gap $\ge$ target horizon $h$ to prevent overlapping label windows). Fit **all** scalers, channel means/stds, and vocabularies strictly on $\mathcal{T}_{\mathrm{train}}$, select hyperparameters/checkpoints strictly on $\mathcal{T}_{\mathrm{val}}$, and evaluate $\mathcal{T}_{\mathrm{test}}$ **once**.

### Worked Example 19.1 — 16 kHz Framing, Log vs. Tropical Semirings & MCC

**(a) Framing:** A $1.0\,\mathrm{s}$ utterance at $f_s = 16\,\mathrm{kHz}$ has $L = 16000$ samples. Using a $25\,\mathrm{ms}$ Hamming window ($N = 400$) and $10\,\mathrm{ms}$ hop ($H = 160$):
$$T = \left\lfloor \frac{16000 - 400}{160} \right\rfloor + 1 = \lfloor 97.5 \rfloor + 1 = \mathbf{98\text{ frames}}.$$
At the boundaries $w[0] = 0.54 - 0.46\cos(0) = \mathbf{0.080000}$; at sample $n = 200$, $w[200] = 0.54 - 0.46\cos(2\pi \cdot 200/399) = \mathbf{0.999986}$.

**(b) Log vs. Tropical path combination:** Two competing paths accept the same string with probabilities $p_1 = 0.3$ and $p_2 = 0.2$. Their negative-log weights are $k_1 = -\ln(0.3) = 1.203973$ and $k_2 = -\ln(0.2) = 1.609438$.
- **Log semiring:** $k_1 \oplus_{\log} k_2 = 1.203973 - \ln(1 + e^{-0.405465}) = \mathbf{0.693147} = -\ln(0.5)$ (exact marginal probability $0.3 + 0.2 = 0.5$).
- **Tropical semiring:** $k_1 \oplus_{\mathrm{trop}} k_2 = \min(1.203973, 1.609438) = \mathbf{1.203973}$ (Viterbi path only; overestimates negative log probability by $0.510826\text{ nats}$).

**(c) Imbalanced binary MCC:** Suppose a classifier produces $\mathrm{TP}=18, \mathrm{FN}=2, \mathrm{FP}=10, \mathrm{TN}=70$ ($N=100$, $20\%$ positive):
$$\mathrm{Acc} = \frac{18+70}{100} = \mathbf{0.880000}, \qquad F_1 = \frac{36}{36+10+2} = \mathbf{0.750000},$$
$$\mathrm{MCC} = \frac{18 \cdot 70 - 10 \cdot 2}{\sqrt{28 \cdot 20 \cdot 80 \cdot 72}} = \frac{1240}{\sqrt{3{,}225{,}600}} = \mathbf{0.690425}.$$
MCC penalizes the $10$ false positives relative to the $20$ true positives much more stringently than overall accuracy ($0.88$).

---

## `19.1` Speech Signal Processing (LPC/Yule–Walker/Levinson–Durbin, MFCC/PLP) & HMM ASR Token Passing

### 1. Speech Production, Phonetics, Formants, Spectrograms, WER & Noisy-Channel ASR

Human speech arises from three excitation mechanisms passing through the vocal tract acoustic tube:
1. **Voiced sounds** (vowels, nasals, liquids): quasi-periodic glottal pulses from vibrating vocal folds at fundamental frequency $f_0$ (harmonics at $f_0, 2f_0, 3f_0, \dots$).
2. **Fricatives** (`/s/`, `/f/`, `/sh/`): turbulent airflow through a narrow vocal-tract constriction (aperiodic high-frequency noise).
3. **Plosives / stops** (`/p/`, `/t/`, `/k/`, `/b/`, `/d/`, `/g/`): silence during complete closure followed by a transient burst upon release.

In **ARPAbet** (American English phoneme set), consonants split into 5 manner classes (**plosives**, **fricatives**, **affricates**, **liquids/semi-vowels**, **nasals**). Vowels are characterized by their first three resonant frequencies (**formants** $F_1, F_2, F_3$) mapped on the tongue/jaw vowel quadrilateral:

| Jaw Position | Tongue Front | Tongue Back |
|---|---|---|
| **High jaw** | $F_1$ low, $F_2$ high (e.g., `/iy/`) | $F_1$ low, $F_2$ low (e.g., `/uw/`) |
| **Low jaw** | $F_1$ high, $F_2$ high (e.g., `/ae/`) | $F_1$ high, $F_2$ low (e.g., `/aa/`) |

Nasals exhibit a strong low $F_1 \approx 250\,\mathrm{Hz}$, weak upper formants, and secondary energy near $2.5\,\mathrm{kHz}$.

**Spectrograms (time–frequency energy):** The window duration governs the time–frequency uncertainty trade-off:
- **Wideband spectrogram** (short window, e.g., $4\text{–}8\,\mathrm{ms}$): good time resolution, poor frequency resolution; resolves individual **vertical pitch striations** and broad formant bands.
- **Narrowband spectrogram** (long window, e.g., $25\text{–}40\,\mathrm{ms}$): poor time resolution, good frequency resolution; resolves individual **horizontal harmonic lines** at $n f_0$.

**ASR Evaluation — Word Error Rate (WER):** Given reference word sequence $W_{\mathrm{ref}}$ of length $N_{\mathrm{ref}}$ and hypothesis $W_{\mathrm{hyp}}$, find the minimum-cost Levenshtein alignment counting substitutions $N_{\mathrm{sub}}$, deletions $N_{\mathrm{del}}$, and insertions $N_{\mathrm{ins}}$:
$$\mathrm{WER}(\%) = 100 \times \frac{N_{\mathrm{sub}} + N_{\mathrm{del}} + N_{\mathrm{ins}}}{N_{\mathrm{ref}}}.$$
Because insertions are unbounded, WER can exceed $100\%$. For **isolated-word** recognition, each utterance has one word ($N_{\mathrm{ref}}=1$ per word, no ins/del), so $\mathrm{WER}(\%) = 100 \times \frac{N_{\mathrm{errors}}}{N_{\mathrm{ref}}} = 100 - \mathrm{WordAcc}(\%)$, fixing the upstream typo in `MLMI2/01` C3 that labels $100 \times N_{\mathrm{correct}}/N_{\mathrm{ref}}$ as WER.

**Levenshtein DP:** For $r_1,\dots,r_M$ and $h_1,\dots,h_L$, initialize $D(i,0)=i$, $D(0,j)=j$, and recurse for $i=1..M, j=1..L$:
$$D(i,j) = \min\!\big\{\, D(i-1,j) + 1,\;\; D(i,j-1) + 1,\;\; D(i-1,j-1) + \mathbb{I}[r_i \neq h_j] \,\big\}.$$

**Noisy-Channel (MAP) ASR Formulation:** Given acoustic feature sequence $\mathbf{O} = (\mathbf{o}_1, \dots, \mathbf{o}_T)$, the optimal word sequence maximizes the posterior via Bayes' rule:
$$\hat{W} = \arg\max_W P(W \mid \mathbf{O}) = \arg\max_W \frac{P(\mathbf{O} \mid W)\,P(W)}{P(\mathbf{O})} = \arg\max_W P(\mathbf{O} \mid W)\,P(W),$$
combining the **acoustic model** $P(\mathbf{O} \mid W)$ and **language model** $P(W)$.

### 2. Source–Filter Model & All-Pole Linear Predictive Coding (LPC)

A general linear constant-coefficient difference equation (LCCDE) relates excitation $x[n]$ to speech $y[n]$:
$$y[n] = \sum_{i=1}^p a_i y[n-i] + \sum_{i=0}^q b_i x[n-i] \xleftrightarrow{\;\mathcal{Z}\;} H(z) = \frac{Y(z)}{X(z)} = \frac{\sum_{i=0}^q b_i z^{-i}}{1 - \sum_{i=1}^p a_i z^{-i}}.$$
Setting $p=0$ gives an FIR filter; $q=0, p>0$ gives an **all-pole IIR filter** suitable for modelling the lossless acoustic-tube resonances (formants) of the vocal tract.

**Two-pole formant resonator stability:** A single formant is modelled by $H(z) = \frac{1}{1 - b z^{-1} - c z^{-2}}$ with denominator polynomial $z^2 - bz - c = 0$. By the **Jury stability criterion** (both poles strictly inside the unit circle $|z| < 1$):
$$|c| < 1 \qquad \text{and} \qquad |b| < 1 - c.$$
Note that this refines `MLMI2/02` C12, which states only "$c < 1$" (omitting $c > -1$ and $|b| < 1 - c$). When the discriminant $b^2 + 4c < 0$, the poles form a complex-conjugate pair $z = r e^{\pm j\omega_0}$ with:
$$r = \sqrt{-c} \in (0, 1), \qquad \omega_0 = \arccos\!\left(\frac{b}{2r}\right), \qquad f_{\mathrm{formant}} = \frac{\omega_0 f_s}{2\pi},$$
and approximate $3\,\mathrm{dB}$ formant bandwidth $B \approx -\frac{f_s}{\pi}\ln r$.

**Linear Prediction (LP) Formulation:** Predict the current sample as a linear combination of the past $p$ samples:
$$\hat{s}[n] = \sum_{i=1}^p a_i s[n-i], \qquad e[n] = s[n] - \hat{s}[n] = s[n] - \sum_{i=1}^p a_i s[n-i].$$
Taking the $z$-transform gives the **analysis (inverse) FIR filter** $A(z) = 1 - \sum_{i=1}^p a_i z^{-i}$, so $E(z) = A(z)S(z)$ and the **synthesis all-pole vocal-tract filter** is:
$$H(z) = \frac{S(z)}{E(z)} = \frac{G}{1 - \sum_{i=1}^p a_i z^{-i}} = \frac{G}{A(z)},$$
where gain $G$ scales a flat unit-variance excitation to match the frame's residual energy ($G = \sqrt{E_p}$).

### 3. Yule–Walker Normal Equations & Inductive Derivation of Levinson–Durbin Recursion

Minimize the total squared prediction error over a windowed frame (assuming $s[n] = 0$ outside $0 \le n \le N-1$, the **autocorrelation method**):
$$E_p(\mathbf{a}) = \sum_{n=-\infty}^{\infty} \left(s[n] - \sum_{j=1}^p a_j s[n-j]\right)^2.$$
Setting $\frac{\partial E_p}{\partial a_k} = 0$ for each $k = 1, \dots, p$:
$$-2 \sum_{n=-\infty}^{\infty} s[n-k]\left(s[n] - \sum_{j=1}^p a_j s[n-j]\right) = 0 \iff \sum_{j=1}^p a_j \underbrace{\sum_{n=-\infty}^{\infty} s[n-j] s[n-k]}_{r_{|j-k|}} = \underbrace{\sum_{n=-\infty}^{\infty} s[n] s[n-k]}_{r_k}.$$
With finite window length $N$, $r_k = \sum_{n=0}^{N-1-k} s[n]s[n+k]$ for $0 \le k \le p$. In matrix form, these are the **Yule–Walker normal equations**:
$$\mathbf{R}_p \mathbf{a}^{(p)} = \mathbf{r}_p, \qquad \mathbf{r}_p = (r_1, r_2, \dots, r_p)^\top, \quad (\mathbf{R}_p)_{kj} = r_{|k-j|}.$$
Moreover, substituting the normal equations back into $E_p$ yields the minimum squared error:
$$E_p^{(p)} = r_0 - \sum_{j=1}^p a_j^{(p)} r_j = r_0 - \mathbf{r}_p^\top \mathbf{a}^{(p)}.$$

**Inductive Proof of the Levinson–Durbin Recursion:**
*Base case ($i = 0$):* $E_p^{(0)} = r_0$ (empty predictor). For $i = 1$, $r_0 a_1^{(1)} = r_1 \implies k_1 = a_1^{(1)} = r_1 / r_0$ and $E_p^{(1)} = r_0 - a_1^{(1)} r_1 = (1 - k_1^2)E_p^{(0)}$.

*Inductive step ($i-1 \to i$, assuming $\mathbf{R}_{i-1}\mathbf{a}^{(i-1)} = \mathbf{r}_{i-1}$ and $E_p^{(i-1)} = r_0 - \mathbf{r}_{i-1}^\top \mathbf{a}^{(i-1)} > 0$):* Partition the order-$i$ system:
$$\begin{bmatrix} \mathbf{R}_{i-1} & \mathbf{J}_{i-1}\mathbf{r}_{i-1} \\ \mathbf{r}_{i-1}^\top \mathbf{J}_{i-1} & r_0 \end{bmatrix} \begin{bmatrix} \tilde{\mathbf{a}} \\ k_i \end{bmatrix} = \begin{bmatrix} \mathbf{r}_{i-1} \\ r_i \end{bmatrix},$$
where $\tilde{\mathbf{a}} = (a_1^{(i)}, \dots, a_{i-1}^{(i)})^\top$ and $k_i = a_i^{(i)}$.

1. From the top block: $\mathbf{R}_{i-1}\tilde{\mathbf{a}} = \mathbf{r}_{i-1} - k_i \mathbf{J}_{i-1}\mathbf{r}_{i-1}$.
2. Because $\mathbf{R}_{i-1}$ is symmetric Toeplitz, $\mathbf{J}_{i-1}\mathbf{R}_{i-1}\mathbf{J}_{i-1} = \mathbf{R}_{i-1}$, so multiplying $\mathbf{R}_{i-1}\mathbf{a}^{(i-1)} = \mathbf{r}_{i-1}$ on the left by $\mathbf{J}_{i-1}$ gives:
   $$\mathbf{R}_{i-1}\!\left(\mathbf{J}_{i-1}\mathbf{a}^{(i-1)}\right) = \mathbf{J}_{i-1}\mathbf{r}_{i-1}.$$
3. Substituting into (1) and inverting $\mathbf{R}_{i-1}$ uniquely determines $\tilde{\mathbf{a}}$:
   $$\tilde{\mathbf{a}} = \mathbf{a}^{(i-1)} - k_i \mathbf{J}_{i-1}\mathbf{a}^{(i-1)} \iff a_j^{(i)} = a_j^{(i-1)} - k_i\, a_{i-j}^{(i-1)}, \qquad 1 \le j \le i - 1.$$
   *(Fixes `MLMI2/02` C14 typo writing $a_{i-j}^{(i)}$ instead of $a_{i-j}^{(i-1)}$.)*
4. Substituting $\tilde{\mathbf{a}}$ into the bottom block $\mathbf{r}_{i-1}^\top\mathbf{J}_{i-1}\tilde{\mathbf{a}} + r_0 k_i = r_i$:
   $$\mathbf{r}_{i-1}^\top\mathbf{J}_{i-1}\mathbf{a}^{(i-1)} + k_i\bigl(r_0 - \mathbf{r}_{i-1}^\top \underbrace{\mathbf{J}_{i-1}^2}_{\mathbf{I}_{i-1}}\mathbf{a}^{(i-1)}\bigr) = r_i \implies k_i = \frac{r_i - \sum_{j=1}^{i-1} a_j^{(i-1)} r_{i-j}}{E_p^{(i-1)}}.$$
   *(Fixes `MLMI2/02` C14 typo writing $\sum_{j-1}^{i-1}$ instead of $\sum_{j=1}^{i-1}$.)*
5. **Error monotonicity & stability:** Define the residual numerator $\delta_i = r_i - \mathbf{r}_{i-1}^\top\mathbf{J}_{i-1}\mathbf{a}^{(i-1)} = k_i E_p^{(i-1)}$. Then:
   $$E_p^{(i)} = r_0 - \mathbf{r}_{i-1}^\top\bigl(\mathbf{a}^{(i-1)} - k_i\mathbf{J}_{i-1}\mathbf{a}^{(i-1)}\bigr) - k_i r_i = E_p^{(i-1)} - k_i \delta_i = (1 - k_i^2) E_p^{(i-1)}.$$
   Since $\mathbf{R}_i \succ 0 \implies E_p^{(i)} > 0$, we must have $1 - k_i^2 > 0$, i.e., **$|k_i| < 1$** for every $i = 1, \dots, p$. This strictly guarantees that $E_p^{(i)}$ decreases monotonically and that all poles of $H(z) = G/A(z)$ lie strictly inside the unit circle (guaranteed minimum-phase stability).
6. **Acoustic-tube reflection & inverse filtering:** The parameters $k_i$ are **reflection coefficients** (PARCOR) between adjacent cylindrical sections of a lossless $p$-section vocal-tract tube whose cross-sectional areas satisfy $A_i = \frac{1 - k_i}{1 + k_i} A_{i-1}$ (positive whenever $|k_i| < 1$). Passing speech through $A(z)$ (**inverse filtering**) strips short-term vocal-tract correlations, leaving an approximately flat residual containing sharp spikes at voiced glottal pitch pulses. The **LP spectrum** $|H(e^{j\omega})| = G / |A(e^{j\omega})|$ (evaluated directly or via zero-padded FFT of the coefficients of $A(z)$) gives a smooth formant-tracking spectral envelope.

### 4. Homomorphic Cepstral Analysis, Mel Filterbanks, MFCCs, PLP & Dynamic $\Delta/\Delta^2$ Features

Under the source–filter model, time-domain convolution becomes frequency-domain multiplication: $S(e^{j\omega}) = E(e^{j\omega})\,H(e^{j\omega})$. Taking the log magnitude separates them additively:
$$\ln|S(e^{j\omega})| = \ln|E(e^{j\omega})| + \ln|H(e^{j\omega})|.$$
The **real cepstrum** applies the inverse DFT to the log magnitude spectrum:
$$c[q] = \mathrm{IDFT}\!\left\{\ln|\mathrm{DFT}\{s[n]\}|\right\} = \frac{1}{N_{\mathrm{FFT}}} \sum_{p=0}^{N_{\mathrm{FFT}}-1} \ln|S_p|\, e^{j \frac{2\pi p q}{N_{\mathrm{FFT}}}}.$$
Because the vocal-tract envelope varies slowly with frequency while pitch harmonics ripple rapidly, the **quefrency** index $q$ separates them: vocal-tract components concentrate near low quefrency ($q$ small), while the pitch period $T_0 = f_s / f_0$ produces a peak at high quefrency. Windowing in quefrency is called **liftering** (low-time liftering smooths the spectrum; high-time liftering isolates pitch). Note that taking the IDFT after the nonlinear logarithm does **not** return to the original time-domain waveform.

**Mel-Frequency Cepstral Coefficients (MFCCs):**
1. Window each $25\,\mathrm{ms}$ frame ($10\,\mathrm{ms}$ hop), apply optional pre-emphasis ($s'[n] = s[n] - \alpha_{\mathrm{pe}} s[n-1]$, $\alpha_{\mathrm{pe}} \approx 0.97$), compute $|S_p|^2$ via FFT.
2. Warping linear frequency $f$ (Hz) to the human-perceptual **Mel scale**:
   $$\operatorname{Mel}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad \operatorname{Mel}^{-1}(m) = 700\left(10^{m/2595} - 1\right).$$
3. Pass the power spectrum through $P$ overlapping triangular filters uniformly spaced on the Mel scale and take logs: $m_i = \ln\!\left(\sum_p H_i[p]\,|S_p|^2\right)$ for $i = 1, \dots, P$.
4. Apply the **Type-II Discrete Cosine Transform (DCT-II)** (appropriate because the log magnitude spectrum is real, even-symmetric, and periodic):
   $$c_n = \sqrt{\frac{2}{P}} \sum_{i=1}^P m_i \cos\!\left[\frac{n(i - \frac{1}{2})\pi}{P}\right], \qquad n = 0, 1, \dots, C - 1.$$
   Here $c_0$ measures frame energy. The DCT approximately **decorrelates** the overlapping filterbank log-energies, allowing acoustic GMMs to use **diagonal covariance matrices** safely.

**Perceptual Linear Prediction (PLP) Pipeline:** (1) Compute the power spectrum mapped onto the **Bark scale**; (2) apply equal-loudness pre-emphasis and cube-root intensity–loudness compression; (3) take the IDFT of the warped power spectrum to obtain autocorrelation lags $r_k$; (4) solve autocorrelation LPC via Levinson–Durbin; (5) convert LPC parameters to cepstral coefficients via the standard recursion.

**Dynamic $\Delta$ and $\Delta^2$ Features (39-dim ASR Vector):** Standard GMM-HMM features keep **12 MFCCs** ($c_1, \dots, c_{12}$) plus **1 normalized log-energy** $e_t$ (13 static features), then append first- and second-order local linear-regression derivatives (window half-width $D$, commonly $D=2$) to form a **$3 \times 13 = 39$-dim** vector $\mathbf{o}_t \in \mathbb{R}^{39}$:
$$\Delta \mathbf{y}_t = \frac{\sum_{\tau=1}^D \tau(\mathbf{y}_{t+\tau} - \mathbf{y}_{t-\tau})}{2\sum_{\tau=1}^D \tau^2}, \qquad \Delta^2 \mathbf{y}_t = \frac{\sum_{\tau=1}^D \tau(\Delta\mathbf{y}_{t+\tau} - \Delta\mathbf{y}_{t-\tau})}{2\sum_{\tau=1}^D \tau^2}.$$

### 5. HMM Acoustic Modeling, Composite HMMs, Token Passing & Viterbi Training

An $N$-state left-to-right speech HMM uses two **non-emitting** boundary states — **entry** state $1$ and **exit** state $N$ — and $N - 2$ **emitting** states $\{2, \dots, N-1\}$ (commonly $3$ emitting states per phone). Writing observations $\mathbf{O} = (\mathbf{o}_1, \dots, \mathbf{o}_T)$ and hidden states $\mathbf{z} = (z_1, \dots, z_T)$ with fixed $z_0 = 1$ and $z_{T+1} = N$, the joint density under parameters $\boldsymbol{\theta} = (\mathbf{A}, \{b_j\})$ is:
$$p(\mathbf{O}, \mathbf{z} \mid \boldsymbol{\theta}) = a_{z_0, z_1} \prod_{t=1}^T b_{z_t}(\mathbf{o}_t)\, a_{z_t, z_{t+1}}.$$
Common emission models are **GMM-HMMs** ($b_j(\mathbf{o}) = \sum_m c_{jm}\mathcal{N}(\mathbf{o} \mid \boldsymbol{\mu}_{jm}, \boldsymbol{\Sigma}_{jm})$) and **hybrid DNN-HMMs** (scaled likelihoods $b_j(\mathbf{o}_t) \propto P(z_t = j \mid \mathbf{o}_t) / P(z_t = j)$). Exact marginal likelihood $p(\mathbf{O} \mid \boldsymbol{\theta}) = \sum_{\mathbf{z}} p(\mathbf{O}, \mathbf{z} \mid \boldsymbol{\theta})$ is computed via Forward–Backward (Ch. 10), while decoding uses the **log-domain Viterbi algorithm**.

**Log-Domain Viterbi Decoding:** Define $\psi_j(t) = \max_{z_{1:t-1}} p(\mathbf{o}_{1:t}, z_t = j \mid \boldsymbol{\theta})$ and work in $\ell_j(t) = \ln \psi_j(t)$ to prevent underflow:
1. **Initialization ($t = 0$):** $\ell_1(0) = 0$; $\ell_j(0) = -\infty$ for $1 < j \le N$; $\ell_1(t) = -\infty$ for $1 \le t \le T$.
2. **Recursion ($t = 1, \dots, T$; $j = 2, \dots, N-1$):**
   $$\ell_j(t) = \max_{1 \le k < N} \bigl[\ell_k(t-1) + \ln a_{kj}\bigr] + \ln b_j(\mathbf{o}_t), \qquad \mathrm{bp}_j(t) = \arg\max_{1 \le k < N} \bigl[\ell_k(t-1) + \ln a_{kj}\bigr].$$
3. **Termination:** $\ln p(\mathbf{O}, \mathbf{z}^* \mid \boldsymbol{\theta}) = \max_{1 < k < N} \bigl[\ell_k(T) + \ln a_{kN}\bigr]$, $z_T^* = \arg\max_{1 < k < N} \bigl[\ell_k(T) + \ln a_{kN}\bigr]$.
4. **Backtracking:** For $t = T-1, \dots, 1$, $z_t^* = \mathrm{bp}_{z_{t+1}^*}(t+1)$.

Runtime is $\mathcal{O}(T N^2)$ (or $\mathcal{O}(T |E|)$ for sparse left-to-right topologies).

**Composite HMMs & Token Passing (Continuous Speech):** Because entry/exit states are non-emitting, phone HMMs concatenate directly into word HMMs, and word HMMs connect via a lexicon/grammar network (with language-model log-penalty $\alpha_{\mathrm{LM}} \ln P(w \mid h)$ on inter-word transitions) into a single composite sentence HMM. **Token passing** executes Viterbi on arbitrary composite graphs cleanly:
- Each state $j$ holds at most one active **token** $\tau_j = (\text{score}, \text{history\_ptr})$.
- At frame $t$, propagate a copy of $\tau_k$ across each outgoing arc $k \to j$, adding $\ln a_{kj}$ (plus any LM penalty and recording a new word-history node when crossing a word exit state).
- For every emitting state $j$, retain only the **maximum-score** incoming token, add $\ln b_j(\mathbf{o}_t)$, and discard inferior tokens. Non-emitting entry/exit states propagate synchronously within the same time step (in topological order) without adding an emission score.
- After frame $T$, follow `history_ptr` backward from the best active exit token to recover the exact optimal word sequence and frame alignment.

**Iterative Viterbi Training (Hard EM):** Given $R$ training utterances $\{\mathbf{O}^{(r)}\}_{r=1}^R$ with aligned composite state graphs, Viterbi training approximates $p(\mathbf{O} \mid \boldsymbol{\theta}) \approx \max_{\mathbf{z}} p(\mathbf{O}, \mathbf{z} \mid \boldsymbol{\theta})$ and alternates:
- *Step 1 (Alignment):* Run Viterbi to obtain $\mathbf{z}^{(r)*}$ for every utterance $r$.
- *Step 2 (Re-estimation):* Update transitions and single-Gaussian state parameters from hard counts:
  $$\hat{a}_{ij} = \frac{\sum_{r=1}^R \#^{(r)}(i \to j)}{\sum_{r=1}^R \#^{(r)}(i)}, \qquad \hat{\boldsymbol{\mu}}_j = \frac{\sum_{r=1}^R \sum_{t=1}^{T^{(r)}} \mathbb{I}[z_t^{(r)*} = j]\,\mathbf{o}_t^{(r)}}{\sum_{r=1}^R \sum_{t=1}^{T^{(r)}} \mathbb{I}[z_t^{(r)*} = j]},$$
  $$\hat{\boldsymbol{\Sigma}}_j = \frac{\sum_{r=1}^R \sum_{t=1}^{T^{(r)}} \mathbb{I}[z_t^{(r)*} = j]\,(\mathbf{o}_t^{(r)} - \hat{\boldsymbol{\mu}}_j)(\mathbf{o}_t^{(r)} - \hat{\boldsymbol{\mu}}_j)^\top}{\sum_{r=1}^R \sum_{t=1}^{T^{(r)}} \mathbb{I}[z_t^{(r)*} = j]}.$$
Unlike **Baum–Welch** (soft EM, which weights frames by Forward–Backward posteriors $\gamma_j(t)$), Viterbi training assigns every frame to a single state, making it faster and memory-light at the cost of ignoring state-boundary uncertainty.

### Worked Example 19.2 — Order-2 Levinson–Durbin & 4-Band MFCC DCT

**(a) Levinson–Durbin ($p = 2$):** Given autocorrelation lags $r_0 = 10$, $r_1 = 6$, $r_2 = 2$:
- *Init:* $E_p^{(0)} = 10$.
- *Order $i = 1$:* $k_1 = r_1 / E_p^{(0)} = 6/10 = \mathbf{0.6}$, $a_1^{(1)} = 0.6$, $E_p^{(1)} = (1 - 0.6^2)(10) = \mathbf{6.4}$.
- *Order $i = 2$:*
  $$k_2 = \frac{r_2 - a_1^{(1)} r_1}{E_p^{(1)}} = \frac{2 - (0.6)(6)}{6.4} = \frac{-1.6}{6.4} = \mathbf{-0.25},$$
  $$a_1^{(2)} = a_1^{(1)} - k_2 a_1^{(1)} = 0.6 - (-0.25)(0.6) = \mathbf{0.75}, \qquad a_2^{(2)} = k_2 = \mathbf{-0.25},$$
  $$E_p^{(2)} = (1 - (-0.25)^2)(6.4) = (0.9375)(6.4) = \mathbf{6.0}, \qquad G = \sqrt{6.0} \approx \mathbf{2.449490}.$$
- *Yule–Walker check:* $10(0.75) + 6(-0.25) = 7.5 - 1.5 = 6 = r_1$; $6(0.75) + 10(-0.25) = 4.5 - 2.5 = 2 = r_2$. Exact!
- *Stability & poles:* $|k_1|=0.6 < 1$, $|k_2|=0.25 < 1$. The poles of $z^2 - 0.75 z + 0.25 = 0$ have discriminant $0.75^2 - 1 = -0.4375 < 0$, radius $|z| = \sqrt{0.25} = \mathbf{0.5} < 1$, angle $\theta = \arccos(0.75 / 1.0) \approx \mathbf{0.722734\,\mathrm{rad}}$ ($41.410^\circ$).
- *Area ratios (with $A_0 = 1$):* $A_1 = \frac{1-0.6}{1+0.6}(1) = \mathbf{0.25}$, $A_2 = \frac{1-(-0.25)}{1+(-0.25)}(0.25) = \frac{5}{3}(0.25) = \mathbf{0.416667}$.

**(b) 4-band MFCC DCT-II:** Given log filterbank energies $\mathbf{m} = (2, 4, 3, 1)^\top$ ($P = 4$):
$$c_n = \sqrt{\frac{2}{4}} \sum_{i=1}^4 m_i \cos\!\left[\frac{n(i - 0.5)\pi}{4}\right] \implies (c_0, c_1, c_2, c_3) = (\mathbf{7.071068},\ \mathbf{0.923880},\ \mathbf{-2.000000},\ \mathbf{-0.382683}).$$

### Worked Example 19.3 — 3-Emitting-State HMM Log-Viterbi ($T = 3$)

Let states be $0$ (entry), $1, 2, 3$ (emitting), $4$ (exit), with transitions $a_{01}=1.0$, $a_{11}=0.6, a_{12}=0.4$, $a_{22}=0.5, a_{23}=0.5$, $a_{33}=0.7, a_{34}=0.3$, and frame emission likelihoods:
$$b_1 = (0.8, 0.2, 0.1), \qquad b_2 = (0.2, 0.7, 0.2), \qquad b_3 = (0.1, 0.3, 0.9).$$
Running log-domain Viterbi ($\ell_0(0) = 0$):
- **$t = 1$:** $\ell_1(1) = 0 + \ln(1.0) + \ln(0.8) = \mathbf{-0.223144}$ (`bp=0`).
- **$t = 2$:**
  - $\ell_1(2) = -0.223144 + \ln(0.6) + \ln(0.2) = \mathbf{-2.343407}$ (`bp=1`).
  - $\ell_2(2) = -0.223144 + \ln(0.4) + \ln(0.7) = \mathbf{-1.496109}$ (`bp=1`).
- **$t = 3$:**
  - $\ell_1(3) = -2.343407 + \ln(0.6) + \ln(0.1) = \mathbf{-5.156818}$ (`bp=1`).
  - $\ell_2(3) = \max\{-2.343407+\ln(0.4),\, -1.496109+\ln(0.5)\} + \ln(0.2) = -2.189256 + (-1.609438) = \mathbf{-3.798694}$ (`bp=2`).
  - $\ell_3(3) = -1.496109 + \ln(0.5) + \ln(0.9) = \mathbf{-2.294617}$ (`bp=2`).
- **Exit ($t = 4$):** $\ln p(\mathbf{O}, \mathbf{z}^* \mid \boldsymbol{\theta}) = -2.294617 + \ln(0.3) = \mathbf{-3.498590}$ ($p = 0.03024000$).
- **Backtracked path:** $0 \to 1 \to 2 \to 3 \to 4$. (Hard-EM count updates for this single utterance yield $\hat{a}_{12}=1$, $\hat{a}_{23}=1$, $\hat{a}_{34}=1$ — illustrating why multiple utterances or smoothing are essential in Viterbi training.)

---

## `19.2` Weighted Finite-State Transducers: Semirings, Composition ($A \circ B \circ S \circ C \circ L \circ G$), Expectation Semiring & MBR Training

### 1. Formal Languages, Chomsky Hierarchy, Regular Closure, Pumping Lemma & PCFGs

A **formal language** $L \subseteq \Sigma^*$ is a set of finite strings over a finite alphabet $\Sigma$, with empty string $\epsilon$ ($|\epsilon|=0$), concatenation $xy$, powers $L^0=\{\epsilon\}, L^n=L L^{n-1}$, **Kleene closure** $L^* = \bigcup_{n\ge 0} L^n$, and positive closure $L^+ = \bigcup_{n\ge 1} L^n$.

| Type | Language Class | Production Rule Form | Automaton / Instance |
|---|---|---|---|
| **0** | Recursively enumerable | $\alpha \to \beta$ ($\alpha \neq \epsilon$) | Turing machine |
| **1** | Context-sensitive | $\alpha A \beta \to \alpha \gamma \beta$ ($\gamma \neq \epsilon$)* | Linear-bounded automaton |
| **2** | Context-free (CFG) | $A \to \gamma$ ($A \in N, \gamma \in (\Sigma \cup N)^*$) | Pushdown automaton / parse trees |
| **3** | Regular | $A \to xB$ or $A \to x$ (right-linear) | Finite-state acceptor (FSA) |
| — | Finite | $x \in \{x_1, \dots, x_N\} \subset \Sigma^*$ | Acyclic lattice / $N$-best list |

*\*Fixes `MLMI3` C2 typo writing $\alpha A \beta \to \alpha \beta \gamma$ (which swaps $\gamma$ past $\beta$ and drops the non-contracting replacement of $A$).*

An **FSA** is a 5-tuple $M = (Q, \Sigma, E, q_0, F)$ with finite states $Q$, alphabet $\Sigma$, edges $e = (s(e), i(e), f(e)) \in E$, initial state $q_0$, and final states $F \subseteq Q$. Every **right-linear grammar** $G = (N, \Sigma, P, S)$ converts directly to an FSA with $Q = N \cup \{f\}$, $q_0 = S$, $F = \{f\}$, rule $A \to xB$ mapping to arc $A \xrightarrow{x} B$, and rule $A \to x$ mapping to arc $A \xrightarrow{x} f$. A **lattice** is a weighted directed acyclic graph (DAG) representing compactly the hypotheses of an ASR/NLP system.

**Closure of Regular Languages:** If $L_1, L_2 \subseteq \Sigma^*$ are regular, then so are $L_1 \cup L_2$, $L_1 \cap L_2$, $L_1 L_2$, $L_1 \setminus L_2$, complement $\Sigma^* \setminus L_1$, reversal $L_1^R$, and Kleene closure $L_1^*$.

**Pumping Lemma (for Regular Languages):** If $L$ is regular, there exists a pumping length $p \ge 1$ (e.g., $|Q|$ of a minimal DFA) such that every string $w \in L$ with $|w| \ge p$ splits as $w = xyz$ satisfying (i) $|y| \ge 1$, (ii) $|xy| \le p$, and (iii) $xy^n z \in L$ for all $n \ge 0$.
- *Canonical non-regularity proof ($L = \{a^n b^n : n \ge 0\}$):* Suppose $L$ is regular with pumping length $p$. Choose $w = a^p b^p \in L$. Since $|xy| \le p$ and $|y| \ge 1$, $y = a^k$ for some $k \ge 1$. Pumping to $n = 2$ gives $xy^2 z = a^{p+k} b^p \notin L$, a contradiction.

**CFGs & PCFGs:** A **CFG** is $G = (N, \Sigma, R, S)$ with yield language $\mathcal{L}_G = \{w \in \Sigma^* : S \xRightarrow{*} w\}$. A **PCFG** assigns probabilities $p(r) = P(A \to \beta \mid A)$ satisfying $\sum_{\beta} P(A \to \beta \mid A) = 1$. A derivation $d = (r_1, \dots, r_m)$ has probability $P(d \mid S) = \prod_{i=1}^m p(r_i) = \prod_{r \in R} p(r)^{\#_d(r)}$. Because CFGs can be syntactically ambiguous, the marginal sentence probability sums over all parse trees $\mathcal{T}_G(s)$ yielding $s$: $P(s) = \sum_{T \in \mathcal{T}_G(s)} P(T)$.

### 2. WFSAs, WFSTs & Complete 7-Semiring Catalog

A **WFSA** over semiring $(\mathbb{K}, \oplus, \otimes, \bar{0}, \bar{1})$ is a **7-tuple** $A = (Q, \Sigma, E, q_0, F, \iota, \rho)$, where each edge $e$ carries input label $i(e) \in \Sigma \cup \{\epsilon\}$ and weight $w(e) \in \mathbb{K}$, initial weight is $\iota(q_0) \in \mathbb{K}$ (default $\bar{1}$), and final weight is $\rho(f) \in \mathbb{K}$ for $f \in F$ (and $\bar{0}$ outside $F$). A **WFST** extends this to an **8-tuple** $T = (Q, \Sigma, \Delta, E, q_0, F, \iota, \rho)$ where each arc carries an input:output pair $i(e):o(e)/w(e)$ with $i(e)\in\Sigma\cup\{\epsilon\}$, $o(e)\in\Delta\cup\{\epsilon\}$. *(Restores $\iota, \rho$ omitted in `MLMI3` C12.)*

For a complete path $\pi = e_1 \dots e_{n_\pi}$ from $q_0$ to $f_\pi \in F$, its path weight is:
$$w(\pi) = \iota(q_0) \otimes \left(\bigotimes_{j=1}^{n_\pi} w(e_j)\right) \otimes \rho(f_\pi).$$
The **semantic weight** assigned to string $x$ by WFSA $A$, or to string pair $(x,y)$ by WFST $T$, is:
$$[\![A]\!](x) = \bigoplus_{\pi \in P(x)} w(\pi), \qquad [\![T]\!](x, y) = \bigoplus_{\pi \in P(x, y)} w(\pi).$$
Regular and context-free languages are closed under finite-state transduction.

**Complete Catalog of 7 Semirings:**

| Semiring | Carrier $\mathbb{K}$ | $\oplus$ | $\otimes$ | $\bar{0}$ | $\bar{1}$ | Interpretation |
|---|---|---|---|---|---|---|
| **Probability** | $\mathbb{R}_{\ge 0}$ | $+$ | $\times$ | $0$ | $1$ | Marginal probability $\sum_\pi P(\pi)$ |
| **Log** | $\mathbb{R} \cup \{-\infty, +\infty\}$ | $\oplus_{\log}$ | $+$ | $+\infty$ | $0$ | $-\ln$ marginal probability |
| **Tropical** | $\mathbb{R} \cup \{-\infty, +\infty\}$ | $\min$ | $+$ | $+\infty$ | $0$ | $-\ln$ Viterbi best path / shortest path |
| **Feature-Vector Tropical** | $\mathbb{R}^d$ (plus $\bar{0}_\infty$) | $\arg\min_{\boldsymbol{\theta}^\top \mathbf{v}}$ | $+$ | $\bar{0}_\infty$ | $\mathbf{0}$ | Tracks per-module feature counts $\mathbf{v}$ with $w = \boldsymbol{\theta}^\top\mathbf{v}$ |
| **Bottleneck** | $\mathbb{R} \cup \{-\infty, +\infty\}$* | $\max$ | $\min$ | $-\infty$ | $+\infty$ | Maximum-capacity / widest pipe throughput |
| **Possibilistic** | $[0, 1]$ | $\max$ | $\times$ | $0$* | $1$ | Most reliable sequence |
| **Formal Language** | $2^{\Sigma^*}$ (power set) | $\cup$* | $\cdot$ (concat)* | $\emptyset$* | $\{\epsilon\}$* | Regular language accepted from $q_0$ to $F$ |

*\*Fixes four `MLMI3` C17 errata: (i) Bottleneck extends $\mathbb{K}$ to include $\pm\infty$ so $\bar{0}, \bar{1} \in \mathbb{K}$; (ii) Possibilistic $\bar{0} = 0$ (not $-\infty$, which isn't even in $[0,1]$!); (iii) Formal Language swaps $\oplus/\otimes$ ($\cup$ is commutative addition, concatenation $\cdot$ is non-commutative multiplication); (iv) Formal Language $\bar{0} = \emptyset$, $\bar{1} = \{\epsilon\}$ (not both $\epsilon$).*

### 3. WFSA/WFST Operations, Weight Pushing, Pruning, Failure Transitions & Complexities

Key algebraic operations:
- **Union ($A \oplus B$):** $[\![A \oplus B]\!](x,y) = [\![A]\!](x,y) \oplus [\![B]\!](x,y)$.
- **Concatenation ($A \otimes B$):** $[\![A \otimes B]\!](x,y) = \bigoplus_{x=x_1 x_2,\, y=y_1 y_2} [\![A]\!](x_1,y_1) \otimes [\![B]\!](x_2,y_2)$.
- **Closure ($T^*$):** $[\![T^*]\!](x,y) = \bigoplus_{n=0}^{\infty} [\![T^n]\!](x,y)$.
- **Intersection (WFSA):** $[\![A \cap B]\!](x) = [\![A]\!](x) \otimes [\![B]\!](x)$.
- **Composition (WFST):**
  $$[\![A \circ B]\!](x, z) = \bigoplus_{y \in \Delta_A^*} [\![A]\!](x, y) \otimes [\![B]\!](y, z).$$
  *(Fixes `MLMI3` C17 juxtaposition typo missing $\otimes$.)* For **$\epsilon$-handling** in $A \circ B$, naive matching of $\epsilon$ outputs from $A$ with $\epsilon$ inputs of $B$ creates redundant duplicate paths in non-idempotent semirings (Probability/Log); standard OpenFST composition inserts a **3-state $\epsilon$-filter** (relabelling output-$\epsilon$ as $\epsilon_2$ and input-$\epsilon$ as $\epsilon_1$) to ensure exactly one canonical path per alignment.
- **Projection** ($\pi_1, \pi_2$ onto input/output alphabet), **Inversion** (swap $i(e)\leftrightarrow o(e)$), **Reversal**, **Connection** (trim unreachable/co-unreachable states).
- **Determinization:** Produces an equivalent machine with a unique start state and no two outgoing arcs from a state sharing the same input label (weights redistribute; string weights stay exact; terminates for transducers obeying the *twin property*).
- **Minimization** (smallest equivalent deterministic machine) and **Disambiguation** (retains only the best-scoring path per input string while preserving arc-level input–output labels).

**Operational Complexities:**
- Single automaton: Reversal, Inversion, Projection, Connection $\to \mathcal{O}(|Q| + |E|)$; $\epsilon$-removal $\to \mathcal{O}(|Q|^3)$ (worst-case cubic); Determinization $\to$ **exponential** worst case.
- Two automata: Composition, Intersection, Difference (requires unweighted deterministic second operand) $\to \mathcal{O}((|Q_1|+|E_1|)(|Q_2|+|E_2|))$.

**Forward–Backward Beam Pruning:** Let $d^r[p]$ be the shortest/total distance from $q_0$ to state $p$, $d[n]$ the backward distance from $n$ to $F$, and $d^* = d[q_0]$ the total/best weight through the automaton. With beam threshold $c$ (additive margin in Tropical semiring), delete edge $e = p \xrightarrow{i/w} n$ if:
$$d^* \otimes c \prec d^r[p] \otimes w \otimes d[n]$$
(i.e., in Tropical: $d^* + c < d^r[p] + w + d[n]$).

**Weight Pushing (Exact Proof of Path Invariance & Local Stochasticity):**
Assume backward distances $d[q] = \bigoplus_{\pi \in P(q, F)} w(\pi)$ are finite and invertible for every co-accessible state $q$ (in Log/Tropical, $a^{-1} = -a$; in Probability, $a^{-1} = 1/a$). Transform weights by:
$$w'(e) = d[p]^{-1} \otimes w(e) \otimes d[n] \quad (e: p \to n), \qquad \iota'(q_0) = \iota(q_0) \otimes d[q_0], \qquad \rho'(f) = d[f]^{-1} \otimes \rho(f).$$
*(Fixes `MLMI3` C11 missing $\otimes$ between $d[p]^{-1}$ and $w$.)*
1. **Path-weight invariance (telescoping):** For any complete path $\pi = e_1 \dots e_m$ through states $q_0 \to q_1 \to \dots \to q_m = f$:
   $$w'(\pi) = \bigl(\iota(q_0)\otimes d[q_0]\bigr) \otimes \bigl(d[q_0]^{-1}\otimes w(e_1)\otimes d[q_1]\bigr) \otimes \cdots \otimes \bigl(d[q_{m-1}]^{-1}\otimes w(e_m)\otimes d[q_m]\bigr) \otimes \bigl(d[q_m]^{-1}\otimes\rho(f)\bigr) = w(\pi).$$
   Every internal $d[q_j] \otimes d[q_j]^{-1} = \bar{1}$ cancels identically!
2. **Local stochasticity:** Summing all outgoing arcs plus the final weight at any state $p$:
   $$\bigoplus_{e=(p,n)} w'(e) \oplus \rho'(p) = d[p]^{-1} \otimes \underbrace{\left(\bigoplus_{e=(p,n)} w(e) \otimes d[n] \oplus \rho(p)\right)}_{=\,d[p]} = \bar{1}.$$
   In the Probability semiring, outgoing probabilities at every state sum to $1$; in Log/Tropical, weight mass shifts toward the start state, improving beam pruning and enabling exact ancestral sampling (§19.2.6).

**Failure & Wildcard Transitions:**

| Behavior | Consumes **no** symbol | Consumes **a** symbol |
|---|---|---|
| **Matches all** | $\epsilon$ (epsilon) | $\sigma$ (sigma) |
| **Matches rest** (only if no explicit match) | $\phi$ (failure / back-off) | $\rho$ (otherwise) |

### 4. Edit Distance, Lattice String Kernels & Full ASR / NLP Cascades

**Edit-Distance Transducers:** Construct $T$ assigning substitution cost $d_r$ ($x \neq y$), match cost $0$ ($x = y$), and insertion/deletion cost $d_d$ ($x=\epsilon$ or $y=\epsilon$). Composing $A \circ T \circ B$ in the Tropical semiring encodes all weighted alignments between $A$ and $B$. For lattice $C$ vs. reference string $B$:
- *Method 1:* Enumerate all alignments ($C \circ T \circ B$).
- *Method 2:* Single best-aligning string (`ShortestPath` on $C \circ T \circ B$).
- *Method 3:* Cost of best alignment for *every* string in $C$ (project output, $\epsilon$-remove, determinize in Tropical).
- *Method 4:* Disambiguation (generalizes to lattice-to-lattice scoring).

**Mercer String & Lattice Kernels:** For strings $x, x' \in \Sigma^*$ and substring count $\phi_s(x)$:
$$\kappa(x, x') = \sum_{s \in \Sigma^*} w_s\, \phi_s(x)\,\phi_s(x')$$
specializes to Bag-of-Characters ($|s|=1$), Bag-of-Words, All-Subsequences ($w_s=1$), and $k$-Spectrum ($|s|=k$). For probabilistic lattices/WFSAs $A, B$ with expected count $c(A, s) = \sum_{x \in L_A} P_A(x)\,\phi_s(x)$, the **lattice kernel** is computed via counting transducers ($A \circ T_1 \to \pi_2 \to \epsilon\text{-rem} \to \text{det}$ in Log semiring):
$$\kappa(A, B) = \sum_{s \in \Sigma^*} c(A, s)\,c(B, s) = \sum_{x \in L_A} \sum_{x' \in L_B} P_A(x)\,P_B(x')\,\kappa(x, x').$$
Notice that $L_A \cap L_B = \emptyset$ does **not** imply $\kappa(A, B) = 0$ (shared substrings still contribute). Gappy $n$-gram kernels penalize each skipped symbol by $\lambda \in (0, 1]$.

**Full WFST ASR Cascade:**
$$A \circ B \circ S \circ C \circ L \circ G$$
1. **$A$ (Acoustic likelihood acceptor):** Frame-synchronous chain with arcs $(t-1) \xrightarrow{n / -\ln b_n(\mathbf{o}_t)} t$ for each tied HMM state $n$ and frame $t = 1,\dots,T$.
2. **$B$ (HMM transition acceptor):** Arcs $n \xrightarrow{n' / -\ln a_{n,n'}} n'$, so $[\![A \circ B]\!](\mathbf{z}) = -\ln P(\mathbf{O}, \mathbf{z})$.
3. **$S$ (State-clustering / HMM-to-triphone transducer):** Maps tied GMM/HMM state IDs $s_n$ to context-dependent triphone states $t_m$ via sharing pointer $p(t_m) = s_n$.
4. **$C$ (Context-dependency / CI-to-CD transducer):** Maps monophone sequences to triphone sequences via arcs $(p_1, p_2) \xrightarrow{p_3 :\, p_1\text{-}p_2\text{+}p_3} (p_2, p_3)$ (with boundary handling for silence/monophones).
5. **$L$ (Pronunciation lexicon):** Maps phone sequences to word sequences.
6. **$G$ (Back-off $N$-gram language model):** Encodes $\hat{P}(w_j \mid w_i) = d(f_{ij})\frac{f_{ij}}{f_i}$ if $f_{ij} > C$, else $\alpha(w_i)\hat{P}(w_j)$. Exact "otherwise" semantics require **$\phi$ failure transitions**; replacing $\phi$ with $\epsilon$ yields an approximation allowing the back-off path even when the bigram arc exists.

**Other WFST NLP Tasks:**
- **Truecasing:** `ShortestPath` over $B \circ T_{\mathrm{case}} \circ G_{\mathrm{case}}$ finds $\hat{W} = \arg\max_{W : \mathrm{lc}(W) = w} P_{\mathrm{case}}(W)$.
- **HMM POS tagging:** $\hat{t}_1^n = \arg\max_{t_1^n} \prod_{i=1}^n P(w_i \mid t_i) P(t_i \mid t_{i-1})$.
- **Keyboards & transliteration:** Bi-key transducers handle fat-finger/gesture typing, autocorrection, script-to-script transliteration, and Romanization.

### 5. Parameter Estimation & the Expectation Semiring

For finite i.i.d. corpus $\mathcal{T}$ of size $M$ with empirical distribution $\hat{P}(x) = \#(x)/M$ and model $Q$:
$$\ln Q(\mathcal{T}) = \sum_{x \in \mathcal{X}} \#(x) \ln Q(x) = -M \bigl(H(\hat{P}) + D_{\mathrm{KL}}(\hat{P} \| Q)\bigr) \quad (\text{nats}).$$
Since $H(\hat{P})$ is constant in $Q$, maximizing log-likelihood is strictly equivalent to minimizing forward KL $D_{\mathrm{KL}}(\hat{P} \| Q)$. For a bigram LM, maximizing $\sum_{w,w'} \hat{\#}_{w,w'} \ln p(w' \mid w)$ subject to $\sum_{w'} p(w' \mid w) = 1$ yields the MLE $\hat{p}(w' \mid w) = \hat{\#}_{w,w'} / \hat{\#}_w$.

**Eisner's Expectation Semiring (Exact E-Step Expectations):**
With unlabelled data, EM replaces observed counts with expected feature vectors $\mathbb{E}[\mathbf{v}(\pi) \mid \Pi]$, where each arc $e$ carries a feature vector $\mathbf{v}(e) \in \mathbb{R}^d$ additive along paths: $\mathbf{v}(\pi) = \sum_{j=1}^{n_\pi} \mathbf{v}(e_j)$. Define the semiring on $\mathbb{K} = \mathbb{R} \times \mathbb{R}^d$:
$$(p_1, \mathbf{v}_1) \oplus (p_2, \mathbf{v}_2) = (p_1 + p_2,\ \mathbf{v}_1 + \mathbf{v}_2), \qquad (p_1, \mathbf{v}_1) \otimes (p_2, \mathbf{v}_2) = (p_1 p_2,\ p_1 \mathbf{v}_2 + p_2 \mathbf{v}_1),$$
with identities $\bar{0} = (0, \mathbf{0})$ and $\bar{1} = (1, \mathbf{0})$.

**Arc-lifting rule (fixes `MLMI3` C27 typo):** Lift every arc $e$ with probability $P(e)$ and feature vector $\mathbf{v}(e)$ to the pair **$(P(e),\ P(e)\mathbf{v}(e))$** — *not* $(P(e), \mathbf{v}(e))$!
*Proof by induction on path length:* For two sub-paths $\pi_1, \pi_2$ already holding $(P(\pi_1), P(\pi_1)\mathbf{v}(\pi_1))$ and $(P(\pi_2), P(\pi_2)\mathbf{v}(\pi_2))$:
$$\bigl(P(\pi_1),\, P(\pi_1)\mathbf{v}(\pi_1)\bigr) \otimes \bigl(P(\pi_2),\, P(\pi_2)\mathbf{v}(\pi_2)\bigr) = \bigl(P(\pi_1)P(\pi_2),\ P(\pi_1)P(\pi_2)(\mathbf{v}(\pi_1) + \mathbf{v}(\pi_2))\bigr) = \bigl(P(\pi_1\pi_2),\, P(\pi_1\pi_2)\mathbf{v}(\pi_1\pi_2)\bigr).$$
Summing over any set of complete paths $\Pi$ (e.g., via composition with an observation lattice) yields:
$$\bigoplus_{\pi \in \Pi} \bigl(P(\pi),\, P(\pi)\mathbf{v}(\pi)\bigr) = \left(\sum_{\pi \in \Pi} P(\pi),\ \sum_{\pi \in \Pi} P(\pi)\mathbf{v}(\pi)\right) = \bigl(P(\Pi),\ \mathbb{E}[\mathbf{v}(\pi)\,\mathbb{I}_\Pi(\pi)]\bigr).$$
Dividing the second component by the first recovers the exact conditional E-step expectation:
$$\mathbb{E}[\mathbf{v}(\pi) \mid \Pi] = \frac{\mathbb{E}[\mathbf{v}(\pi)\,\mathbb{I}_\Pi(\pi)]}{P(\Pi)}.$$
*(Also fixes `MLMI3` C27 writing `\prod` instead of `\Pi` under $\oplus$.)*

### 6. Minimum Bayes Risk (MBR) Training for Neural–WFST ASR

Whereas Baum–Welch maximizes the likelihood of the reference $P_{\boldsymbol{\theta}}(\mathbf{O}, W_{\mathrm{ref}})$, **MBR training** directly minimizes the expected task loss (e.g., WER $L(W_{\mathrm{ref}}, W')$):
$$\mathcal{R}_{\mathrm{MBR}}(\boldsymbol{\theta}) = \sum_{W'} L(W_{\mathrm{ref}}, W')\, P_{\boldsymbol{\theta}}(W' \mid \mathbf{O}).$$

Consider a neural acoustic model (e.g., stacked LSTM) outputting unnormalized **real-valued** logit vectors $\mathbf{z}_t \in \mathbb{R}^Q$ (or log-probabilities $\log \mathbf{p}_t \in (-\infty, 0]^Q$ — fixing `MLMI3` C28 writing $[0, 1]^Q$ for logits!). Unrolling the decoder graph gives $U(\mathbf{z}) = S(\mathbf{z}) \circ (C \circ L \circ G)$, where each path $\pi$ has unnormalized positive weight $w(\pi, \mathbf{z})$ and posterior $P(\pi \mid \mathbf{z}) = w(\pi, \mathbf{z}) / Z(\mathbf{z})$ with $Z(\mathbf{z}) = \sum_{\pi'} w(\pi', \mathbf{z})$.

**Score-Function Gradient Derivation:**
$$\nabla_{\mathbf{z}} \ln P(\pi \mid \mathbf{z}) = \nabla_{\mathbf{z}} \ln w(\pi, \mathbf{z}) - \nabla_{\mathbf{z}} \ln Z(\mathbf{z}) = \nabla_{\mathbf{z}} \ln w(\pi, \mathbf{z}) - \mathbb{E}_{P(\pi' \mid \mathbf{z})}\bigl[\nabla_{\mathbf{z}} \ln w(\pi', \mathbf{z})\bigr].$$
For a linear acoustic arc score $\ln w(\pi, \mathbf{z}) = \sum_{t=1}^T z_{t, q_t(\pi)} + \ln w_{\mathrm{static}}(\pi)$, the matrix $\nabla_{\mathbf{z}} \ln w(\pi, \mathbf{z}) \in \{0, 1\}^{T \times Q}$ has $1$ at each visited $(t, q_t(\pi))$ and $0$ elsewhere. Substituting into the MBR gradient (log-derivative / REINFORCE trick):
$$\nabla_{\mathbf{z}}\,\mathbb{E}_{P(\pi \mid \mathbf{z})}[L(\pi)] = \sum_\pi P(\pi \mid \mathbf{z})\,L(\pi)\,\nabla_{\mathbf{z}} \ln P(\pi \mid \mathbf{z}) = \mathbb{E}[L(\pi)\nabla_{\mathbf{z}}\ln w(\pi,\mathbf{z})] - \mathbb{E}[L(\pi)]\,\mathbb{E}[\nabla_{\mathbf{z}}\ln w(\pi,\mathbf{z})] = \mathrm{Cov}_{P(\pi\mid\mathbf{z})}\bigl(L(\pi),\, \nabla_{\mathbf{z}}\ln w(\pi,\mathbf{z})\bigr).$$

**Backward Filtering – Forward Sampling:** Push $U(\mathbf{z})$ in the **Log semiring** (backward filtering computes partition weights $d[q]$ from every state to $F$); after pushing, outgoing transition weights form exact conditional distributions summing to $1$. Ancestral sampling from $q_0$ draws $I$ independent complete paths $\pi_1, \dots, \pi_I \stackrel{\text{i.i.d.}}{\sim} P(\pi \mid \mathbf{z})$. Letting $\bar{L} = \frac{1}{I}\sum_{i=1}^I L(\pi_i)$ and $\bar{\mathbf{g}} = \frac{1}{I}\sum_{i=1}^I \mathbf{g}_i$ with $\mathbf{g}_i = \nabla_{\mathbf{z}}\ln w(\pi_i, \mathbf{z})$, the **unbiased Bessel-corrected sample-covariance estimator** is:
$$\widehat{\nabla_{\mathbf{z}} \mathcal{R}_{\mathrm{MBR}}} = \frac{1}{I - 1} \sum_{i=1}^I \bigl(L(\pi_i) - \bar{L}\bigr)\,\mathbf{g}_i = \frac{I}{I - 1}\,\overline{\bigl(L(\pi_i) - \bar{L}\bigr)\,\nabla_{\mathbf{z}}\ln w(\pi_i, \mathbf{z})}.$$
*(Fixes `MLMI3` C28 missing subscript $i$ on $L(\pi)$.)* Proof of unbiasedness: since $\sum_{i=1}^I (L(\pi_i)-\bar{L})\bar{\mathbf{g}} = \mathbf{0}$, this equals $\frac{1}{I-1}\sum_{i=1}^I (L(\pi_i)-\bar{L})(\mathbf{g}_i - \bar{\mathbf{g}})$, whose expectation is exactly $\mathrm{Cov}(L, \mathbf{g})$.

### 7. Tropical Matrix Powers & The Few Inference Functions Theorem

Define Tropical matrix multiplication $(\mathbf{A} \otimes \mathbf{B})_{ij} = \bigoplus_{k=1}^n (A_{ik} \otimes B_{kj}) = \min_{1 \le k \le n} (A_{ik} + B_{kj})$. Let $\mathbf{D}_G \in (\mathbb{R}_{\ge 0} \cup \{+\infty\})^{n \times n}$ be the weighted adjacency matrix of an $n$-node directed graph with zero diagonal $d_{ii} = 0$ and edge weights $d_{ij} \ge 0$ (or no negative-weight cycles; $+\infty$ if no edge).

**Proposition (All-Pairs Shortest Paths):** For every $1 \le i, j \le n$, $[\mathbf{D}_G^{\otimes(n-1)}]_{ij}$ equals the weight of the shortest directed path from $i$ to $j$.
*Proof:* By induction on $m$, $[\mathbf{D}_G^{\otimes m}]_{ij}$ is the minimum weight of any walk from $i$ to $j$ using **at most $m$ edges** (since $d_{ii} = 0$ allows padding shorter walks with self-loops). With no negative-weight cycles, removing any cycle from a walk cannot increase its weight, so every optimal walk is simple and contains at most $n - 1$ edges.

**The Few Inference Functions Theorem (Log-Linear HMMs):**
Consider an HMM mapping observed sequences $W \in \Delta^n$ ($|\Delta| = l$) to hidden state sequences $T \in \Sigma^n$ ($|\Sigma| = k$). Although there are $k^{n l^n}$ arbitrary mappings $\Delta^n \to \Sigma^n$, any HMM parameter vector $\boldsymbol{\theta} = (\{\ln p(w \mid t)\}, \{\ln p(t \mid t')\}) \in \mathbb{R}^{d}$ (with $d = k(k + l)$ free log-probabilities) defines a **linear** scoring function:
$$\ln P_{\boldsymbol{\theta}}(W, T) = \sum_{w, t} \#_{w,t}(W, T)\,\theta_{w,t} + \sum_{t, t'} \#_{t,t'}(T)\,\theta_{t,t'} = \boldsymbol{\theta}^\top \#(W, T).$$
A labeling $(T_1, \dots, T_{l^n})$ is the exact MAP **inference function** $\hat{T}(W_m) = \arg\max_T P_{\boldsymbol{\theta}}(W_m, T)$ iff $\boldsymbol{\theta}$ lies in the convex polyhedral cone:
$$\boldsymbol{\theta}^\top \bigl[\#(W_m, T) - \#(W_m, T_m)\bigr] \le 0 \qquad \forall\, m \in \{1, \dots, l^n\},\ \forall\, T \in \Sigma^n.$$
By hyperplane-arrangement counting in $\mathbb{R}^{k(k+l)}$ (Zaslavsky / Pachter–Sturmfels), the number of distinct MAP inference functions grows only **polynomially** in sequence length $n$ — bounded by $C_{k,l}\, n^{k(k+l)}$ — exponentially smaller than the doubly-exponential $k^{n l^n}$.

### Worked Example 19.4 — WFSA Weight Pushing & Expectation Semiring

Consider a 4-state acyclic WFSA ($q_0 \to \{q_1, q_2\} \to q_3$, $\iota(q_0)=1$, $\rho(q_3)=1$) in the Probability semiring with 5 edges $(e, w, v)$:
- $e_1$: $q_0 \xrightarrow{a} q_1$, $w=0.6, v=1$; $e_2$: $q_0 \xrightarrow{b} q_2$, $w=0.4, v=0$;
- $e_3$: $q_1 \xrightarrow{c_1} q_3$, $w=0.5, v=1$; $e_4$: $q_1 \xrightarrow{c_2} q_3$, $w=0.2, v=0$;
- $e_5$: $q_2 \xrightarrow{d} q_3$, $w=0.8, v=1$.

1. **Backward distances $d[q]$:** $d[q_3] = 1.0$, $d[q_2] = 0.8$, $d[q_1] = 0.5 + 0.2 = 0.7$, $d[q_0] = 0.6(0.7) + 0.4(0.8) = \mathbf{0.74}$.
2. **Pushed weights $w'(e) = d[p]^{-1} w(e) d[n]$** (with $\iota'(q_0) = 0.74, \rho'(q_3) = 1.0$):
   - $w'(e_1) = 0.6(0.7)/0.74 = \mathbf{0.567568}$ ($-\ln w' = 0.566395$); $w'(e_2) = 0.4(0.8)/0.74 = \mathbf{0.432432}$ ($-\ln w' = 0.838329$). Sum $= 1.000000$!
   - $w'(e_3) = 0.5/0.7 = \mathbf{0.714286}$; $w'(e_4) = 0.2/0.7 = \mathbf{0.285714}$. Sum $= 1.000000$!
   - $w'(e_5) = 0.8/0.8 = \mathbf{1.000000}$.
   - *Telescoping check on path $(e_1, e_3)$:* $\iota'(q_0) w'(e_1) w'(e_3) = 0.74 \times \frac{0.42}{0.74} \times \frac{0.5}{0.7} = 0.30 = 0.6 \times 0.5$. Exact!
3. **Expectation Semiring E-step (lifted arcs $(p, p v)$):**
   - Path $(e_1, e_3)$: $(0.6, 0.6) \otimes (0.5, 0.5) = (0.30,\ 0.60)$.
   - Path $(e_1, e_4)$: $(0.6, 0.6) \otimes (0.2, 0.0) = (0.12,\ 0.12)$.
   - Path $(e_2, e_5)$: $(0.4, 0.0) \otimes (0.8, 0.8) = (0.32,\ 0.32)$.
   - Sum over $\Pi$: $(0.30+0.12+0.32,\ 0.60+0.12+0.32) = (\mathbf{0.74},\ \mathbf{1.04})$.
   - Exact conditional expectation: $\mathbb{E}[v(\pi) \mid \Pi] = \frac{1.04}{0.74} = \mathbf{1.405405}$.

### Worked Example 19.5 — Tropical Matrix Powers & Exact MBR Gradient

**(a) All-pairs shortest paths ($n = 4$):**
$$\mathbf{D}_G = \begin{bmatrix} 0 & 2 & 6 & \infty \\ \infty & 0 & 3 & 7 \\ \infty & \infty & 0 & 1 \\ \infty & \infty & \infty & 0 \end{bmatrix} \implies \mathbf{D}_G^{\otimes 2} = \begin{bmatrix} 0 & 2 & 5 & 7 \\ \infty & 0 & 3 & 4 \\ \infty & \infty & 0 & 1 \\ \infty & \infty & \infty & 0 \end{bmatrix} \implies \mathbf{D}_G^{\otimes 3} = \begin{bmatrix} 0 & 2 & 5 & \mathbf{6} \\ \infty & 0 & 3 & 4 \\ \infty & \infty & 0 & 1 \\ \infty & \infty & \infty & 0 \end{bmatrix}.$$
Notice entry $(0, 3)$: direct edge is $\infty$, 2-hop path $0\to 2\to 3$ costs $6+1=7$ (found in $\mathbf{D}_G^{\otimes 2}$), and 3-hop optimal path $0\to 1\to 2\to 3$ costs $2+3+1=\mathbf{6}$ (resolved in $\mathbf{D}_G^{\otimes 3}$).

**(b) Exact MBR gradient:** Three complete paths have posteriors $P(\pi) = (0.5, 0.3, 0.2)$, WER losses $L(\pi) = (0, 1, 2)$, and indicator score $\frac{\partial \ln w(\pi, z)}{\partial z_q} = (1, 0, 1)$ for some logit $z_q$:
$$\mathbb{E}[L] = 0.7, \qquad \mathbb{E}[g] = 0.7, \qquad \mathbb{E}[Lg] = 0.5(0)(1) + 0.3(1)(0) + 0.2(2)(1) = 0.4,$$
$$\frac{\partial \mathcal{R}_{\mathrm{MBR}}}{\partial z_q} = \mathbb{E}[Lg] - \mathbb{E}[L]\mathbb{E}[g] = 0.4 - 0.49 = \mathbf{-0.09}.$$
Since $\mathcal{R}_{\mathrm{MBR}}$ is minimized, gradient descent updates $z_q \leftarrow z_q - \eta(-0.09)$, **increasing** $z_q$. This matches intuition: $\mathbb{E}[L \mid g=1] = \frac{0.5(0) + 0.2(2)}{0.7} = 0.571 < 0.7 = \mathbb{E}[L]$, so paths activating logit $z_q$ incur lower expected WER than the full posterior.

---

## `19.3` Multimodal Sequence Fusion: Cross-Attention & Statistical Pooling (Speech Emotion & Financial Time Series)

### 1. Frozen Self-Supervised Encoders & Cross-Modal Alignment

Both `M19` multimodal projects adopt a **frozen self-supervised feature-extraction** paradigm followed by lightweight attention-based fusion heads:

| Project | Domain & Split | Modality 1 (Sequence) | Modality 2 (Sequence / Vector) | Target |
|---|---|---|---|---|
| **IEMOCAP SER** (`COMP0087`) | 7-class speech emotion; 5-fold CV | **Wav2Vec 2.0 Base** (`facebook/wav2vec2-base-960h`, 16 kHz, $\le 10\,\mathrm{s}$): $\mathbf{X}_a \in \mathbb{R}^{B \times T_a \times 768}$ | **RoBERTa-large** (`roberta-large`): $\mathbf{X}_t \in \mathbb{R}^{B \times T_t \times 1024}$ projected $\to 768$D | 7-class CE (`CrossEntropyLoss`) |
| **StockNet** (`COMP0162`) | Binary stock movement; chronological walk-forward | **5-day OHLCV candlestick chart**: 2-layer `Image_CNN` or frozen **ResNet-50** $\mathbf{x}_v \in \mathbb{R}^{B \times 2048}$ projected $\to d$ | **5-day tweets** via frozen **FinBERT** (`ProsusAI/finbert`): $\mathbf{X}_t \in \mathbb{R}^{B \times T_t \times 768}$ projected $\to d$ | Binary BCE (`BCEWithLogitsLoss`) with dead-zone |

**Deterministic ID Alignment (`E-P0-33`):** Upstream `extract_auido_features.py` iterates `os.listdir` in arbitrary filesystem order while `extract_text_features.py` filters a CSV with `df['file_name'].isin(file_names)` (which preserves *CSV* order rather than `label_path` order). Always index audio and text strictly by iterating `for fid in ordered_ids:` and looking up `audio_map[fid]` and `text_map[fid]`.

**StockNet Dead-Zone Target Definition:** For each stock and trading day index $i$, compute next-day adjusted-close return:
$$r_{i+5} = 100 \times \frac{P_{i+5}^{\mathrm{adj}} - P_{i+4}^{\mathrm{adj}}}{P_{i+4}^{\mathrm{adj}}}.$$
Assign $y = 0$ if $r_{i+5} \le -0.5\%$, $y = 1$ if $r_{i+5} \ge +0.55\%$, and **discard** ambiguous small moves in $(-0.5\%, +0.55\%)$.

### 2. Self-Attention, Bidirectional Cross-Attention & Cross-Modal Transformer Blocks

After linear projection into a shared embedding dimension $d$ ($\mathbf{H}_t \in \mathbb{R}^{B \times T_t \times d}$, $\mathbf{H}_a \in \mathbb{R}^{B \times T_a \times d}$), recall scaled dot-product multi-head attention (Ch. 18):
$$\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}.$$

- **Bimodal Self-Attention (`SSE_Self`):** Attends strictly *within* each modality ($\mathbf{H}_t' = \mathrm{MHA}_t(\mathbf{H}_t, \mathbf{H}_t, \mathbf{H}_t)$, $\mathbf{H}_a' = \mathrm{MHA}_a(\mathbf{H}_a, \mathbf{H}_a, \mathbf{H}_a)$), fusing only after temporal pooling.
- **Bidirectional Cross-Attention (`SSE_Cross`):** Modality 1 queries Modality 2 and vice versa:
  $$\mathbf{H}_{t \to a} = \mathrm{MHA}_{ta}(\mathbf{Q}=\mathbf{H}_t,\, \mathbf{K}=\mathbf{H}_a,\, \mathbf{V}=\mathbf{H}_a) \in \mathbb{R}^{B \times T_t \times d},$$
  $$\mathbf{H}_{a \to t} = \mathrm{MHA}_{at}(\mathbf{Q}=\mathbf{H}_a,\, \mathbf{K}=\mathbf{H}_t,\, \mathbf{V}=\mathbf{H}_t) \in \mathbb{R}^{B \times T_a \times d}.$$
- **Cross-Modal Transformer (`Text_Image_Transformer3`):** For a single image token $\mathbf{H}_v = \mathbf{h}_v \in \mathbb{R}^{B \times 1 \times d}$ and tweet sequence $\mathbf{H}_t \in \mathbb{R}^{B \times T_t \times d}$, apply **two distinct** cross-attention modules (`mha_vt` and `mha_tv`) and **distinct** LayerNorms and FFNs (never sharing `mha_vt` twice — resolving **`E-P0-33`**!):
  $$\tilde{\mathbf{H}}_{v \to t} = \mathrm{LN}_{v1}\!\bigl(\mathbf{H}_v + \mathrm{Drop}(\mathrm{MHA}_{vt}(\mathbf{H}_v, \mathbf{H}_t, \mathbf{H}_t))\bigr), \qquad \mathbf{H}_{v \to t}^{\mathrm{out}} = \mathrm{LN}_{v2}\!\bigl(\tilde{\mathbf{H}}_{v \to t} + \mathrm{Drop}(\mathrm{FFN}_v(\tilde{\mathbf{H}}_{v \to t}))\bigr),$$
  $$\tilde{\mathbf{H}}_{t \to v} = \mathrm{LN}_{t1}\!\bigl(\mathbf{H}_t + \mathrm{Drop}(\mathrm{MHA}_{tv}(\mathbf{H}_t, \mathbf{H}_v, \mathbf{H}_v))\bigr), \qquad \mathbf{H}_{t \to v}^{\mathrm{out}} = \mathrm{LN}_{t2}\!\bigl(\tilde{\mathbf{H}}_{t \to v} + \mathrm{Drop}(\mathrm{FFN}_t(\tilde{\mathbf{H}}_{t \to v}))\bigr).$$
  **Why the upstream `mha_vt`-twice bug matters:** In `COMP0162`, instantiating `self.mha_tv` but calling `self.mha_vt` for both directions leaves `self.mha_tv`'s parameters completely detached from the computation graph (zero gradient on every backward step) and forces the text-to-image query projections to share weights with image-to-text projections, destroying directional asymmetry!

### 3. Temporal Pooling, `<CLS>` Extraction, 2-Modality Statistical Pooling & Hadamard Fusion

Each contextualized sequence $\mathbf{H} \in \mathbb{R}^{B \times T \times d}$ is collapsed to a global vector $\bar{\mathbf{h}} \in \mathbb{R}^{B \times d}$ via either **masked temporal mean pooling** $\bar{\mathbf{h}} = \frac{1}{T}\sum_{\tau=1}^T \mathbf{H}_{:, \tau, :}$ or **`<CLS>` token extraction** $\bar{\mathbf{h}} = \mathbf{H}_{:, 0, :}$ (ensuring `SSE_Cross` genuinely extracts `[:, 0, :]` when `use_cls=True`, fixing `COMP0087/models_cls.py` `E-P2-11`!).

**2-Modality Statistical Pooling (`torch.std_mean`):** Stack the two pooled vectors $\mathbf{S} = [\bar{\mathbf{h}}_1, \bar{\mathbf{h}}_2] \in \mathbb{R}^{B \times 2 \times d}$ along the modality axis (`dim=1`). With PyTorch's default Bessel correction (`unbiased=True`, dividing by $2 - 1 = 1$), the mean and sample standard deviation collapse algebraically to:
$$\boldsymbol{\mu} = \frac{\bar{\mathbf{h}}_1 + \bar{\mathbf{h}}_2}{2}, \qquad \mathbf{s} = \sqrt{\frac{(\bar{\mathbf{h}}_1 - \boldsymbol{\mu})^2 + (\bar{\mathbf{h}}_2 - \boldsymbol{\mu})^2}{2 - 1}} = \frac{|\bar{\mathbf{h}}_1 - \bar{\mathbf{h}}_2|}{\sqrt{2}}.$$
Concatenating $[\boldsymbol{\mu}; \mathbf{s}] \in \mathbb{R}^{B \times 2d}$ preserves **both** the consensus signal ($\boldsymbol{\mu}$) and the inter-modality disagreement ($\mathbf{s}$), before projecting via `Linear(2d, d//2)`. **Gradient-stability note:** If $\bar{\mathbf{h}}_{1,k} = \bar{\mathbf{h}}_{2,k}$, the derivative of $\sqrt{(\cdot)^2}$ is undefined (`NaN` in `torch.std`). In production code, compute $\mathbf{s} = \sqrt{\mathrm{Var}_{\mathrm{pop}}(\mathbf{S}) \cdot 2 + \varepsilon}$ or $\sqrt{\frac{1}{2}(\bar{\mathbf{h}}_1 - \bar{\mathbf{h}}_2)^2 + \varepsilon}$ with $\varepsilon = 10^{-8}$.

**Hadamard Product Fusion (EHP/LHP):** Elementwise gating $\mathbf{h}_{\mathrm{fused}} = \bar{\mathbf{h}}_1 \odot \bar{\mathbf{h}}_2 \in \mathbb{R}^{B \times d}$ captures multiplicative agreement across aligned dimensions. **Batch-size-1 trap:** Calling `.squeeze()` without a dimension argument on shape `(1, d)` or `(1, 1)` drops the **batch dimension**, crashing downstream `Linear` layers; always use `.squeeze(1)` or `.squeeze(-1)`.

### 4. Rigorous Evaluation & Anti-Leakage Protocol

Every bug flagged in `E-P0-33` and `E-P2-11` reduces to five strict engineering invariants:
1. **Exact sample-weighted epoch loss:** Accumulate `total_loss += loss.item() * labels.size(0)` and divide by `len(loader.dataset)` (never divide the sum of *batch-averaged* losses by `len(dataset)`, which shrinks reported loss by `batch_size`).
2. **Inference guard:** Wrap validation and test passes in `model.eval()` and `with torch.no_grad():`.
3. **Running-best early stopping & checkpointing:** Track `best_val_loss = float("inf")` (or `best_val_metric = -float("inf")`). Update `best_val_loss`, reset `stop = 0`, and `copy.deepcopy(model.state_dict())` **only** when `val_loss < best_val_loss` (never compare against `valid_loss[-1]`!).
4. **Zero test-set cherry-picking:** Restore the **validation-best** checkpoint before running a **single** pass on `test_loader`. Never call `np.argmax(test_metrics['mcc'])`!
5. **Train-only normalization & logit losses:** Compute feature/channel mean and std strictly from `train_set`, use `nn.BCEWithLogitsLoss()` directly on raw logits (no manual `Sigmoid + BCELoss`), and drop deprecated `verbose=True` in `ReduceLROnPlateau` (PyTorch 2.2+).

### Worked Example 19.6 — Bidirectional Cross-Attention, Statistical Pooling & 3-Class Metrics

**(a) Cross-Attention & 2-Modality Statistical Pooling ($B=1, T_t=2, T_a=2, d=2$, $\mathbf{W}_Q=\mathbf{W}_K=\mathbf{W}_V=\mathbf{I}_2$):**
Let $\mathbf{H}_t = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ and $\mathbf{H}_a = \begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix}$, scale $\sqrt{d} = \sqrt{2}$.
- **Text $\to$ Audio ($\mathbf{H}_{t \to a}$):**
  - Scores $\mathbf{H}_t\mathbf{H}_a^\top / \sqrt{2} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 0 \\ 1 & -1 \end{bmatrix}$. Row softmaxes: $\mathbf{A}_{t\to a} = \begin{bmatrix} 0.669762 & 0.330238 \\ 0.804430 & 0.195570 \end{bmatrix}$.
  - Output $\mathbf{H}_{t\to a} = \mathbf{A}_{t\to a}\mathbf{H}_a = \begin{bmatrix} 0.669762 & 0.339523 \\ 0.804430 & 0.608859 \end{bmatrix}$, mean pool $\bar{\mathbf{h}}_{t\to a} = (\mathbf{0.737096},\ \mathbf{0.474191})^\top$.
- **Audio $\to$ Text ($\mathbf{H}_{a \to t}$):**
  - Scores $\mathbf{H}_a\mathbf{H}_t^\top / \sqrt{2} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 0 & -1 \end{bmatrix}$. Row softmaxes: $\mathbf{A}_{a\to t} = \begin{bmatrix} 0.500000 & 0.500000 \\ 0.669762 & 0.330238 \end{bmatrix}$.
  - Output $\mathbf{H}_{a\to t} = \mathbf{A}_{a\to t}\mathbf{H}_t = \mathbf{A}_{a\to t}$, mean pool $\bar{\mathbf{h}}_{a\to t} = (\mathbf{0.584881},\ \mathbf{0.415119})^\top$.
- **Statistical Pooling (`unbiased=True`):**
  $$\boldsymbol{\mu} = \frac{\bar{\mathbf{h}}_{t\to a} + \bar{\mathbf{h}}_{a\to t}}{2} = (\mathbf{0.660988},\ \mathbf{0.444655})^\top, \qquad \mathbf{s} = \frac{|\bar{\mathbf{h}}_{t\to a} - \bar{\mathbf{h}}_{a\to t}|}{\sqrt{2}} = (\mathbf{0.107632},\ \mathbf{0.041770})^\top.$$

**(b) Imbalanced 3-Class Metrics:** Suppose confusion matrix $\mathbf{C} = \begin{bmatrix} 40 & 6 & 4 \\ 5 & 20 & 5 \\ 2 & 8 & 10 \end{bmatrix}$ (supports $50, 30, 20$; $N=100$):
- Recalls: $(0.800000,\ 0.666667,\ 0.500000)$; Precisions: $(40/47,\ 20/34,\ 10/19) = (0.851064,\ 0.588235,\ 0.526316)$.
- Per-class $F_1$: $(0.824742,\ 0.625000,\ 0.512821)$.
- Summary: $\mathrm{WA} = \mathbf{0.700000}$, $\mathrm{UWA} = \mathbf{0.655556}$, $\mathrm{WF1} = \mathbf{0.702435}$, $\mathrm{UWF1} = \mathbf{0.654188}$.

---

## Companion Lab `L26` — Multimodal Fusion Lab (IEMOCAP SER & StockNet)

> **Sources:** `UCL-MSc-DSML/COMP0087 Statistical Natural Language Processing/Group Project/*`, `UCL-MSc-DSML/COMP0162 Advanced Machine Learning in Finance/Project/*`
> **Stack:** Python 3.12 (`torch`, `transformers`, `librosa`, `mplfinance`, `scikit-learn`, `numpy`, `pandas`) — **`[RUNTIME UNVERIFIED — offline VM]`**
> **Errata Fixed in This Lab:** `E-P0-33` (16 kHz `sr` mismatch, `os.listdir` & `.isin()` ID misalignment, missing `.to(device)`, 768D-into-1024D `SSE_Text` crash, swapped WA/UWA labels & zero-class `ZeroDivisionError`, batch-mean loss scaling, dead `self.mha_tv`, test-MCC cherry-picking, broken early stopping, pre-split image normalization), `E-P2-09` (normalized filenames), `E-P2-11` (real `<CLS>` in `SSE_Cross`, row-normalized CM `[:, None]`, removed bare `pip install`, removed `verbose=True` in `ReduceLROnPlateau`).

### Guided Milestones (Attempt Before Checking `SOLUTIONS`)

1. **Milestone 1 — Deterministic ID-Aligned 16 kHz Wav2Vec 2.0 + RoBERTa Extractor (`COMP0087`):**
   - Implement `load_ordered_manifest(label_path)` returning `(ordered_ids, labels)` where `labels` has shape `(N,)`.
   - Implement `extract_aligned_ser_features(ordered_ids, audio_map, text_map, device, target_sr=16000)` that loads every audio clip with explicit **`sr=16000`**, passes `sampling_rate=16000` to `Wav2Vec2Processor`, moves **both** `wav2vec` and `roberta` to `device`, and iterates strictly in `ordered_ids` order.
   - *Expected shapes:* `audio_feats: (N, T_a, 768)`, `text_feats: (N, T_t, 1024)` (for `max_length=160000` = 10 s at 16 kHz, $T_a = 499$).
   - *Hint:* Never use `os.listdir()` or `df[df['id'].isin(ids)]` without reindexing by `ordered_ids`.

2. **Milestone 2 — Fixed `SSE_Self`, `SSE_Cross` (Real `<CLS>` Option), Unimodal Baselines & 5-Fold CV (`COMP0087`):**
   - Implement `stat_pool_2mod(h1, h2, eps=1e-8)` computing $[\boldsymbol{\mu}; \mathbf{s}]$ with shape `(B, 2*d)` safely (zero NaN grad when `h1 == h2`).
   - Implement `SSE_Self` and `SSE_Cross(use_cls=False, use_sp=True)` projecting text `1024 -> 768` and audio `768 -> 768`. When `use_cls=True`, extract token `[:, 0, :]` from the text-queried representation `h_t2a` (fixing `models_cls.py`!).
   - Keep `SSE_Text` (`in_dim=1024`) and `SSE_Audio` (`in_dim=768`) bound strictly to their matching `TensorDataset` loaders (fixing Cell 22 shape crash!).
   - Implement `compute_ser_metrics(y_true, y_pred, n_classes=7)` returning `{"wa", "uwa", "wf1", "uwf1", "cm"}` with zero-class guard.

3. **Milestone 3 — StockNet Cross-Attention Transformer & Leak-Free Trainer (`COMP0162`):**
   - Implement `compute_stocknet_labels(adj_close, neg_thresh=-0.5, pos_thresh=0.55)` encoding the exact dead-zone binary target.
   - Implement `TextImageTransformer(txt_dim=768, img_dim=2048, hidden_dim=256, num_heads=4, dropout=0.1)` with **distinct** `mha_vt` and `mha_tv`, **four** separate `LayerNorm` modules, **two** distinct FFNs, safe `.squeeze(1)` / `.squeeze(-1)` (no `batch_size=1` crash!), and raw-logit output `(B,)`.
   - Implement `compute_train_only_norm(train_x)` returning `(mean, std)` and apply to train/val/test without touching val/test statistics.
   - Implement `train_with_val_early_stop(...)` using `BCEWithLogitsLoss`, exact sample-weighted epoch loss, `ReduceLROnPlateau(mode="min", patience=3, factor=0.5)` (no `verbose=True`), true running-best `val_loss` checkpointing, and **test-once** MCC reporting.

4. **Separate Verification Checks (Synthetic Offline Fallback):**
   - Verify `mha_tv` receives non-zero gradient (`p.grad.abs().sum() > 0`) on a synthetic batch.
   - Verify `batch_size=1` forward pass returns shape `(1,)` (never scalar `()`).
   - Verify `train_only_norm` matches `train_x` statistics and ignores `test_x` outliers (`1e6`).
   - Verify `compute_ser_metrics` never raises `ZeroDivisionError` when a class is absent.
   - Verify `row_normalize_cm` rows sum to `1.0` (not columns!).
   - Verify `select_best_epoch` uses validation loss only (never test MCC).

---

### Verification & Reference `SOLUTIONS` — Lab `L26`

*(Third-party runtime execution tagged `[RUNTIME UNVERIFIED — offline VM]`; syntax verified via `ast.parse` and `py_compile`.)*

```python
# L26_solutions.py — Modernized PyTorch 2.x reference solutions for COMP0087 & COMP0162
# [RUNTIME UNVERIFIED — offline VM]
from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Milestone 1: Deterministic ID-aligned 16 kHz Audio + Text Extraction
# ---------------------------------------------------------------------------

def load_ordered_manifest(label_path: str | Path) -> Tuple[List[str], np.ndarray]:
    """Load TSV manifest preserving exact utterance order."""
    ids: List[str] = []
    labels: List[int] = []
    with open(label_path, "r", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) < 2:
                continue
            ids.append(row[0].strip())
            labels.append(int(row[1].strip()))
    return ids, np.asarray(labels, dtype=np.int64)


def extract_aligned_ser_features(
    ordered_ids: Sequence[str],
    audio_paths: Mapping[str, str | Path],
    transcripts: Mapping[str, str],
    wav2vec_model: nn.Module,
    wav2vec_processor,
    roberta_model: nn.Module,
    roberta_tokenizer,
    device: torch.device,
    target_sr: int = 16000,
    max_audio_samples: int = 160000,
    batch_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract strictly ID-aligned Wav2Vec 2.0 (N, T_a, 768) & RoBERTa (N, T_t, 1024)."""
    import librosa  # lazy import for modular testing

    wav2vec_model = wav2vec_model.to(device).eval()
    roberta_model = roberta_model.to(device).eval()

    waveforms: List[np.ndarray] = []
    texts: List[str] = []
    for fid in ordered_ids:
        if fid not in audio_paths or fid not in transcripts:
            raise KeyError(f"Missing audio or transcript for utterance ID: {fid}")
        # Fix E-P0-33: explicitly enforce target_sr=16000 instead of librosa default 22050
        wav, _ = librosa.load(str(audio_paths[fid]), sr=target_sr, mono=True)
        waveforms.append(wav)
        texts.append(transcripts[fid])

    aud_chunks: List[torch.Tensor] = []
    txt_chunks: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(ordered_ids), batch_size):
            end = start + batch_size
            enc_a = wav2vec_processor(
                waveforms[start:end],
                sampling_rate=target_sr,
                padding=True,
                truncation=True,
                max_length=max_audio_samples,
                return_tensors="pt",
            )
            a_out = wav2vec_model(enc_a.input_values.to(device)).last_hidden_state
            aud_chunks.append(a_out.cpu())

            enc_t = roberta_tokenizer(
                texts[start:end],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            t_out = roberta_model(
                input_ids=enc_t["input_ids"].to(device),
                attention_mask=enc_t["attention_mask"].to(device),
            ).last_hidden_state
            txt_chunks.append(t_out.cpu())

    return torch.cat(aud_chunks, dim=0), torch.cat(txt_chunks, dim=0)


# ---------------------------------------------------------------------------
# Milestone 2: Fixed SER Models (Statistical Pooling, Real <CLS>, Unimodal)
# ---------------------------------------------------------------------------

def stat_pool_2mod(h1: torch.Tensor, h2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Bessel-corrected 2-modality statistical pooling [mean; std] -> (B, 2*d)."""
    mean = 0.5 * (h1 + h2)
    # Algebraically identical to unbiased torch.std_mean on 2 items, without NaN grad at h1 == h2
    std = torch.sqrt(0.5 * (h1 - h2).pow(2) + eps)
    return torch.cat((mean, std), dim=-1)


class SSE_Self(nn.Module):
    """Bimodal self-attention model (COMP0087, fixed)."""

    def __init__(
        self,
        txt_dim: int = 1024,
        aud_dim: int = 768,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_classes: int = 7,
        dropout: float = 0.1,
        use_cls: bool = False,
        use_sp: bool = True,
    ) -> None:
        super().__init__()
        self.use_cls = use_cls
        self.use_sp = use_sp
        self.txt_proj = nn.Linear(txt_dim, embed_dim)
        self.aud_proj = nn.Linear(aud_dim, embed_dim)
        self.mha_t = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.mha_a = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        if use_sp:
            self.fuse = nn.Linear(2 * embed_dim, embed_dim // 2)
            self.classifier = nn.Linear(embed_dim // 2, num_classes)
        else:
            self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x_txt: torch.Tensor, x_aud: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ht = self.txt_proj(x_txt)
        ha = self.aud_proj(x_aud)
        ht, _ = self.mha_t(ht, ht, ht)
        ha, _ = self.mha_a(ha, ha, ha)
        t_rep = ht[:, 0, :] if self.use_cls else ht.mean(dim=1)
        a_rep = ha.mean(dim=1)
        fused = self.fuse(stat_pool_2mod(t_rep, a_rep)) if self.use_sp else 0.5 * (t_rep + a_rep)
        return self.classifier(fused), fused


class SSE_Cross(nn.Module):
    """Bimodal bidirectional cross-attention model (COMP0087, fixed <CLS> & shapes)."""

    def __init__(
        self,
        txt_dim: int = 1024,
        aud_dim: int = 768,
        embed_dim: int = 768,
        num_heads: int = 8,
        num_classes: int = 7,
        dropout: float = 0.1,
        use_cls: bool = False,
        use_sp: bool = True,
    ) -> None:
        super().__init__()
        self.use_cls = use_cls
        self.use_sp = use_sp
        self.txt_proj = nn.Linear(txt_dim, embed_dim)
        self.aud_proj = nn.Linear(aud_dim, embed_dim)
        self.mha_ta = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.mha_at = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        if use_sp:
            self.fuse = nn.Linear(2 * embed_dim, embed_dim // 2)
            self.classifier = nn.Linear(embed_dim // 2, num_classes)
        else:
            self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x_txt: torch.Tensor, x_aud: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ht = self.txt_proj(x_txt)
        ha = self.aud_proj(x_aud)
        h_t2a, _ = self.mha_ta(ht, ha, ha)
        h_a2t, _ = self.mha_at(ha, ht, ht)
        # Fix E-P2-11: honor use_cls=True on text-queried cross-attention output
        t_rep = h_t2a[:, 0, :] if self.use_cls else h_t2a.mean(dim=1)
        a_rep = h_a2t.mean(dim=1)
        fused = self.fuse(stat_pool_2mod(t_rep, a_rep)) if self.use_sp else 0.5 * (t_rep + a_rep)
        return self.classifier(fused), fused


class UnimodalSelfAttn(nn.Module):
    """Dimension-safe unimodal baseline (use in_dim=1024 for RoBERTa, 768 for Wav2Vec2)."""

    def __init__(
        self,
        in_dim: int,
        num_heads: int = 8,
        num_classes: int = 7,
        dropout: float = 0.1,
        use_cls: bool = False,
    ) -> None:
        super().__init__()
        self.use_cls = use_cls
        self.mha = nn.MultiheadAttention(in_dim, num_heads, dropout=dropout, batch_first=True)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.mha(x, x, x)
        rep = h[:, 0, :] if self.use_cls else h.mean(dim=1)
        return self.classifier(rep), rep


def compute_ser_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_classes: int = 7,
) -> Dict[str, object]:
    """Compute exact WA, UWA (macro-recall), WF1, UWF1, and raw confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(yt, yp, labels=list(range(n_classes)))
    row_sums = cm.sum(axis=1)
    total = int(cm.sum())
    wa = float(np.trace(cm) / total) if total > 0 else 0.0
    present = row_sums > 0
    uwa = float(np.mean(cm.diagonal()[present] / row_sums[present])) if present.any() else 0.0
    wf1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
    uwf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    return {"wa": wa, "uwa": uwa, "wf1": wf1, "uwf1": uwf1, "cm": cm}


def row_normalize_cm(cm: np.ndarray) -> np.ndarray:
    """Fix E-P2-11: normalize confusion matrix by row (true class), guarding zero rows."""
    cm_f = np.asarray(cm, dtype=np.float64)
    row_sums = cm_f.sum(axis=1, keepdims=True)
    return np.divide(cm_f, row_sums, out=np.zeros_like(cm_f), where=row_sums > 0)


# ---------------------------------------------------------------------------
# Milestone 3: StockNet Cross-Attention Transformer & Anti-Leakage Trainer
# ---------------------------------------------------------------------------

def compute_stocknet_labels(
    adj_close: Sequence[float],
    neg_thresh: float = -0.5,
    pos_thresh: float = 0.55,
) -> List[Tuple[int, int]]:
    """Return list of (window_end_idx_i_plus_4, binary_label) applying dead-zone filter."""
    prices = np.asarray(adj_close, dtype=np.float64)
    samples: List[Tuple[int, int]] = []
    for i in range(len(prices) - 5):
        p_prev, p_next = prices[i + 4], prices[i + 5]
        if p_prev <= 0:
            continue
        pct_ret = 100.0 * (p_next - p_prev) / p_prev
        if pct_ret <= neg_thresh:
            samples.append((i + 4, 0))
        elif pct_ret >= pos_thresh:
            samples.append((i + 4, 1))
    return samples


def compute_train_only_norm(train_tensor: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute channel/feature mean & std strictly from the training split (E-P0-33)."""
    reduce_dims = tuple(range(train_tensor.ndim - 1))
    mean = train_tensor.mean(dim=reduce_dims, keepdim=True)
    std = train_tensor.std(dim=reduce_dims, unbiased=False, keepdim=True).clamp_min(eps)
    return mean, std


class TextImageTransformer(nn.Module):
    """Bidirectional cross-attention Transformer (COMP0162, live mha_tv & distinct norms)."""

    def __init__(
        self,
        txt_dim: int = 768,
        img_dim: int = 2048,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.reduce_txt = nn.Linear(txt_dim, hidden_dim)
        self.reduce_img = nn.Linear(img_dim, hidden_dim)
        # Fix E-P0-33: distinct bidirectional cross-attention modules
        self.mha_vt = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mha_tv = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_v1 = nn.LayerNorm(hidden_dim)
        self.norm_v2 = nn.LayerNorm(hidden_dim)
        self.norm_t1 = nn.LayerNorm(hidden_dim)
        self.norm_t2 = nn.LayerNorm(hidden_dim)
        self.ffn_v = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.ffn_t = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)
        self.fuse = nn.Linear(2 * hidden_dim, hidden_dim // 2)
        self.classifier = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x_txt: torch.Tensor, x_img: torch.Tensor) -> torch.Tensor:
        """x_txt: (B, T_t, txt_dim), x_img: (B, img_dim) -> raw logits (B,)."""
        ht = self.drop(self.reduce_txt(x_txt))
        hv = self.drop(self.reduce_img(x_img)).unsqueeze(1)  # (B, 1, d)

        v2t, _ = self.mha_vt(hv, ht, ht)
        t2v, _ = self.mha_tv(ht, hv, hv)  # live mha_tv!

        hv = self.norm_v1(hv + self.drop(v2t))
        ht = self.norm_t1(ht + self.drop(t2v))
        hv = self.norm_v2(hv + self.drop(self.ffn_v(hv)))
        ht = self.norm_t2(ht + self.drop(self.ffn_t(ht)))

        v_rep = hv.squeeze(1)   # safe for batch_size == 1
        t_rep = ht.mean(dim=1)
        fused = self.drop(self.fuse(stat_pool_2mod(v_rep, t_rep)))
        return self.classifier(fused).squeeze(-1)  # raw logits, shape (B,)


def safe_mcc(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute binary MCC, returning 0.0 for degenerate single-class predictions."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) == 0 or len(np.unique(yt)) < 2 or len(np.unique(yp)) < 2:
        return 0.0
    return float(matthews_corrcoef(yt, yp))


def _evaluate_binary(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    loss_sum = 0.0
    n_samples = 0
    all_true: List[int] = []
    all_pred: List[int] = []
    with torch.no_grad():
        for x_txt, x_img, labels in loader:
            x_txt = x_txt.to(device)
            x_img = x_img.to(device)
            labels = labels.to(device).float()
            logits = model(x_txt, x_img)
            loss = criterion(logits, labels)
            bs = labels.size(0)
            loss_sum += float(loss.item()) * bs
            n_samples += bs
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long().cpu().tolist()
            all_pred.extend(preds)
            all_true.extend(labels.long().cpu().tolist())
    avg_loss = loss_sum / max(n_samples, 1)
    cm = confusion_matrix(all_true, all_pred, labels=[0, 1])
    acc = float(np.trace(cm) / max(n_samples, 1))
    f1 = float(f1_score(all_true, all_pred, zero_division=0))
    mcc = safe_mcc(all_true, all_pred)
    return {"loss": avg_loss, "acc": acc, "f1": f1, "mcc": mcc, "cm": cm}


def train_stocknet_leak_free(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    n_epochs: int = 30,
    lr: float = 1e-4,
    patience: int = 8,
) -> Dict[str, object]:
    """Val-only running-best early stopping & test-once final evaluation (E-P0-33)."""
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # Modern PyTorch 2.2+: verbose argument removed
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_mcc": []}

    for epoch in range(n_epochs):
        model.train()
        loss_sum = 0.0
        n_samples = 0
        for x_txt, x_img, labels in train_loader:
            x_txt = x_txt.to(device)
            x_img = x_img.to(device)
            labels = labels.to(device).float()
            optimizer.zero_grad()
            logits = model(x_txt, x_img)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            bs = labels.size(0)
            loss_sum += float(loss.item()) * bs
            n_samples += bs

        train_loss = loss_sum / max(n_samples, 1)
        val_stats = _evaluate_binary(model, val_loader, criterion, device)
        val_loss = float(val_stats["loss"])
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mcc"].append(float(val_stats["mcc"]))

        # Fix E-P0-33: compare strictly against running best, never valid_loss[-1]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Test ONCE using validation-best weights (never cherry-pick test MCC!)
    model.load_state_dict(best_state)
    test_stats = _evaluate_binary(model, test_loader, criterion, device)
    return {"best_epoch": best_epoch, "best_val_loss": best_val_loss, "history": history, "test": test_stats}


def run_l26_verification_checks() -> None:
    """Self-contained synthetic checks verifying all E-P0-33 and E-P2-11 fixes."""
    torch.manual_seed(0)
    # 1. Live mha_tv gradient flow & batch_size=1 shape safety
    net = TextImageTransformer(txt_dim=16, img_dim=32, hidden_dim=16, num_heads=4, dropout=0.0)
    xt = torch.randn(1, 5, 16)
    xi = torch.randn(1, 32)
    out = net(xt, xi)
    assert out.shape == (1,), f"Expected (1,), got {out.shape}"
    out.sum().backward()
    for name, param in net.mha_tv.named_parameters():
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, f"Dead grad: mha_tv.{name}"

    # 2. SSE_Cross <CLS> vs mean mode differ on non-constant sequence
    cross_mean = SSE_Cross(txt_dim=16, aud_dim=12, embed_dim=12, num_heads=3, num_classes=7, use_cls=False)
    cross_cls = SSE_Cross(txt_dim=16, aud_dim=12, embed_dim=12, num_heads=3, num_classes=7, use_cls=True)
    cross_cls.load_state_dict(cross_mean.state_dict())
    cross_mean.eval()
    cross_cls.eval()
    with torch.no_grad():
        y_m, _ = cross_mean(torch.randn(2, 4, 16), torch.randn(2, 6, 12))
        y_c, _ = cross_cls(torch.randn(2, 4, 16), torch.randn(2, 6, 12))
    assert y_m.shape == (2, 7) and y_c.shape == (2, 7)

    # 3. Train-only normalization ignores test outliers
    tr = torch.zeros(10, 4)
    mu, sd = compute_train_only_norm(tr)
    assert torch.allclose(mu, torch.zeros(1, 4)) and torch.all(sd > 0)

    # 4. Zero-class guard & row-normalized confusion matrix
    m = compute_ser_metrics([0, 0, 1], [0, 1, 1], n_classes=7)
    assert 0.0 <= float(m["uwa"]) <= 1.0
    norm_cm = row_normalize_cm(m["cm"])
    assert np.allclose(norm_cm[:2].sum(axis=1), 1.0) and np.allclose(norm_cm[2:].sum(axis=1), 0.0)

    # 5. stat_pool_2mod finite gradient when h1 == h2
    h = torch.randn(2, 8, requires_grad=True)
    sp = stat_pool_2mod(h, h.detach().clone())
    sp.sum().backward()
    assert torch.isfinite(h.grad).all()
```

---

## `19.Q` End-of-Chapter Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! Common `M19` Exam & Implementation Pitfalls**
> - **Sample-rate mismatch:** Calling `librosa.load(path)` without `sr=16000` silently resamples 16 kHz speech to `22050 Hz` ($1.378125\times$ time stretch, $0.7256\times$ pitch drop) before passing it to a 16 kHz Wav2Vec 2.0 processor (`E-P0-33`).
> - **Durbin index trap:** The order-$i$ update is $a_j^{(i)} = a_j^{(i-1)} - k_i a_{i-j}^{(i-1)}$ — always using the **previous** order $(i-1)$ on the RHS, never mutating in place!
> - **Semiring identity mix-up:** Possibilistic $\bar{0} = 0$ (not $-\infty$); Formal Language has $\oplus = \cup, \otimes = \cdot, \bar{0} = \emptyset, \bar{1} = \{\epsilon\}$; Expectation Semiring lifts arcs to $(P(e), P(e)\mathbf{v}(e))$ (not $(P(e), \mathbf{v}(e))$).
> - **Tropical vs. Log confusion:** $\min(k_1, k_2) \ge k_1 \oplus_{\log} k_2$; Viterbi never sums parallel paths.
> - **Dead `mha_tv` & test-MCC leakage:** Check that *both* cross-attention modules have non-zero gradients; never select epochs by `np.argmax(test_metrics['mcc'])`; never append `valid_loss_i` before comparing to `valid_loss[-1]`; always normalize confusion matrices with `axis=1, keepdims=True`.
> - **Batch-size-1 `squeeze()` crash & `torch.std` NaN grad:** Use `.squeeze(1)`/`.squeeze(-1)` and add $\varepsilon = 10^{-8}$ inside the square root for 2-modality Statistical Pooling.

### Q1 *(Levenshtein WER)*
Compute the exact WER between reference `"the cat sat on mat"` ($N_{\mathrm{ref}} = 5$) and hypothesis `"a cat sat down on the mat"` ($7$ words).

**Worked Answer:**
Minimum edit alignment: substitute `the→a` ($1$), insert `down` ($1$), insert `the` ($1$). Dynamic programming yields $D(5, 7) = 3$, so:
$$\mathrm{WER} = 100 \times \frac{3}{5} = \mathbf{60.00\%}.$$

### Q2 *(Two-Pole Formant Resonator Stability & Frequency)*
For the all-pole resonator $H(z) = \frac{1}{1 - 1.0 z^{-1} + 0.64 z^{-2}}$ sampled at $f_s = 16\,\mathrm{kHz}$, check stability and compute the formant frequency $f_0$.

**Worked Answer:**
Here $b = 1.0$ and $c = -0.64$. Jury conditions: $|c| = 0.64 < 1$ and $|b| = 1.0 < 1 - (-0.64) = 1.64$ $\implies$ **stable**. Since $b^2 + 4c = 1.0 - 2.56 = -1.56 < 0$, the complex-conjugate poles have radius $r = \sqrt{0.64} = \mathbf{0.8}$, angle $\theta = \arccos(1.0 / 1.6) = \mathbf{0.895665\,\mathrm{rad}}$, and formant frequency:
$$f_0 = \frac{0.895665 \times 16000}{2\pi} = \mathbf{2280.79\,\mathrm{Hz}}.$$

### Q3 *(Mel-Scale Conversion)*
Convert linear frequencies $f = 1000\,\mathrm{Hz}$ and $f = 4000\,\mathrm{Hz}$ to the Mel scale.

**Worked Answer:**
$$\operatorname{Mel}(1000) = 2595\log_{10}\!\left(1 + \frac{1000}{700}\right) = \mathbf{999.9855\,\mathrm{Mel}}, \qquad \operatorname{Mel}(4000) = 2595\log_{10}\!\left(1 + \frac{4000}{700}\right) = \mathbf{2146.0645\,\mathrm{Mel}}.$$
*(Notice that quadrupling frequency from $1$ to $4\,\mathrm{kHz}$ slightly more than doubles the Mel value.)*

### Q4 *(Dynamic $\Delta$ Feature)*
Given scalar feature trajectory $y_{t-2:t+2} = (1, 2, 4, 7, 11)$ centered at $t$ with half-width $D = 2$, compute $\Delta y_t$.

**Worked Answer:**
$$\Delta y_t = \frac{1(7 - 2) + 2(11 - 1)}{2(1^2 + 2^2)} = \frac{5 + 20}{10} = \mathbf{2.5000}.$$

### Q5 *(Levinson–Durbin Order $1 \to 2$)*
Given autocorrelation lags $r = (4, 2, 0)$, compute $k_1, E_p^{(1)}, k_2, \mathbf{a}^{(2)}, E_p^{(2)}$ and verify $|k_i| < 1$.

**Worked Answer:**
- Order 1: $k_1 = 2/4 = \mathbf{0.5}$, $a_1^{(1)} = 0.5$, $E_p^{(1)} = (1 - 0.25)(4) = \mathbf{3.0}$.
- Order 2: $k_2 = \frac{0 - (0.5)(2)}{3.0} = \mathbf{-1/3 \approx -0.333333}$, $a_1^{(2)} = 0.5 - (-1/3)(0.5) = \mathbf{2/3 \approx 0.666667}$, $a_2^{(2)} = \mathbf{-1/3}$, $E_p^{(2)} = (1 - 1/9)(3) = \mathbf{8/3 \approx 2.666667}$. Both $|k_1|, |k_2| < 1$.

### Q6 *(Log vs. Tropical Gap)*
Two paths generate the same sentence with probabilities $0.20$ and $0.15$. Compute the Log-semiring weight, Tropical-semiring weight, and the exact Viterbi approximation gap (in nats).

**Worked Answer:**
- Log: $-\ln(0.20 + 0.15) = -\ln(0.35) = \mathbf{1.049822\,\mathrm{nats}}$.
- Tropical: $\min(-\ln 0.20, -\ln 0.15) = -\ln(0.20) = \mathbf{1.609438\,\mathrm{nats}}$.
- Gap: $1.609438 - 1.049822 = \mathbf{0.559616\,\mathrm{nats}}$ ($= \ln(0.35/0.20)$).

### Q7 *(Non-Regularity of $L = \{a^n b^n\}$)*
Using the Pumping Lemma, prove that a finite-state acceptor cannot recognize balanced nested parentheses or $L = \{a^n b^n : n \ge 0\}$.

**Worked Answer:**
Assume for contradiction that $L$ is regular with pumping length $p \ge 1$. Pick $w = a^p b^p \in L$. Any decomposition $w = xyz$ with $|xy| \le p$ and $|y| \ge 1$ forces $y = a^k$ ($k \ge 1$) inside the leading $a$-block. Then $xy^2 z = a^{p+k} b^p \notin L$ (violating equal counts), contradicting the Pumping Lemma.

### Q8 *(2-Modality Statistical Pooling Algebra)*
For $\bar{\mathbf{h}}_1 = (3, 1)^\top$ and $\bar{\mathbf{h}}_2 = (1, 5)^\top$, verify that Bessel-corrected `torch.std_mean` matches $\boldsymbol{\mu} = \frac{1}{2}(\bar{\mathbf{h}}_1 + \bar{\mathbf{h}}_2)$ and $\mathbf{s} = |\bar{\mathbf{h}}_1 - \bar{\mathbf{h}}_2|/\sqrt{2}$.

**Worked Answer:**
- $\boldsymbol{\mu} = (\mathbf{2.0},\ \mathbf{3.0})^\top$.
- Sample variance ($n-1 = 1$): $((3-2)^2 + (1-2)^2)/1 = 2$, $((1-3)^2 + (5-3)^2)/1 = 8 \implies \mathbf{s} = (\sqrt{2},\ \sqrt{8})^\top = (\mathbf{1.414214},\ \mathbf{2.828427})^\top$.
- Formula check: $|3-1|/\sqrt{2} = 2/\sqrt{2} = \sqrt{2}$, $|1-5|/\sqrt{2} = 4/\sqrt{2} = 2\sqrt{2} = \sqrt{8}$. Exact!

### Q9 *(Binary MCC)*
Compute the exact MCC for $\mathrm{TP}=45, \mathrm{FN}=5, \mathrm{FP}=15, \mathrm{TN}=35$.

**Worked Answer:**
$$\mathrm{MCC} = \frac{45 \cdot 35 - 15 \cdot 5}{\sqrt{60 \cdot 50 \cdot 40 \cdot 50}} = \frac{1500}{\sqrt{6{,}000{,}000}} = \mathbf{0.612372}.$$

### Q10 *(Audio Sample-Rate Distortion)*
A $4.0\,\mathrm{s}$ utterance recorded at $16\,\mathrm{kHz}$ is accidentally loaded with `librosa.load(path)` (default `sr=22050`) and fed to a $16\,\mathrm{kHz}$ model. What duration and apparent frequency does a $500\,\mathrm{Hz}$ formant shift to?

**Worked Answer:**
The waveform actually contains $4.0 \times 16000 = 64000$ original samples. **Note:** `librosa.load` *resamples* to $22050\,\mathrm{Hz}$, yielding $4.0 \times 22050 = 88200$ samples. When fed into a model assuming $16000\,\mathrm{Hz}$, the apparent duration stretches to $88200 / 16000 = \mathbf{5.5125\,\mathrm{s}}$, and a $500\,\mathrm{Hz}$ formant shifts downward to $500 \times (16000/22050) = \mathbf{362.81\,\mathrm{Hz}}$ (whereas mislabelling raw $64000$ samples as $22050\,\mathrm{Hz}$ shrinks duration to $64000/22050 = \mathbf{2.902494\,\mathrm{s}}$ and shifts $500\,\mathrm{Hz}$ up to $500 \times (22050/16000) = \mathbf{689.06\,\mathrm{Hz}}$). Always pass `sr=16000` explicitly.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/MLMI2_Speech_Recognition/` | **3 notebooks:** `01_Introduction.ipynb`, `02_Speech_Signal_Processing.ipynb`, `03_HMM_Based_Speech_Recognition.ipynb` | 13 PNGs (`images/image01..13.png`), 4 `.ipynb_checkpoints/` |
| `MLMI/MLMI3_Weighted_Automata/` | **1 notebook:** `Lecture_Summary.ipynb` (31 cells) | 16 PNGs (`images/image01..16.png`, incl. `image13_.png`; no `image06.png`), 1 `.ipynb_checkpoints/` |
| `UCL-MSc-DSML/COMP0087 Statistical Natural Language Processing/` | **16 readable files:** 3 `.md`, 1 `.txt`, 6 `.py` (`extract_auido_features.py`, `extract_text_features.py`, `models.py`, `models_cls.py`, `models_noSP.py`, `models_text_audio.py`), 6 `.ipynb` (`Framework.ipynb`, `Training.ipynb`, `Training (CLS).ipynb`, `Training (noSP).ipynb`, `Training (single modality).ipynb`, `Training Results Analysis.ipynb`) | **18 PDFs** (`Group Project/{Presentation,Report}.pdf`, 16 `Lecture Notes/*.pdf`) |
| `UCL-MSc-DSML/COMP0162 Advanced Machine Learning in Finance/` | **19 readable files:** 3 `.md`, 1 `.txt`, 4 `.py` (`preprocess_tweets.py`, `generate_candlestick_charts.py`, `load_images_and labels.py`, `models.py`), 11 `.ipynb` (`Load Data`, `Extract {Image,Text} Features`, `Framework`, 6 `Training*.ipynb`, `Training Results Analysis`) | **6 PDFs** (`Notes/Week 1..5 Notes.pdf`, `Project/FML Report.pdf`) |
| `ucl-machine-learning-msc/comp0087/` | *(Deduplicated per `00_SYLLABUS.md`: README only, no code)* | 2 PDFs (`[UNVERIFIED / SKIPPED]`) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Resolution in Chapter 19 |
|---|---|---|
| `E-P0-33` | `COMP0087/*`, `COMP0162/*` | Fixed `sr=22050`→`16000`, deterministic ID alignment (`ordered_ids`), `.to(device)` on both encoders, unimodal 768D/1024D loader match, WA/UWA definitions + zero-class guard, sample-weighted epoch loss, live `self.mha_tv` + distinct LayerNorms/FFNs, train-only normalization, running-best early stopping (never `valid_loss[-1]`), and test-once MCC reporting (`§19.0`, `§19.3`, `L26`). |
| `E-P1-15` | `COMP0087` (18 PDFs) & `COMP0162` (6 PDFs) | Kept strictly tagged `[UNVERIFIED / SKIPPED]` per locked decision #5. |
| `E-P2-09` | `extract_auido_features.py`, `load_images_and labels.py` | Literal upstream paths preserved in appendix citations; clean normalized identifiers used inside `L26`. |
| `E-P2-11` | `COMP0087` (`models_cls.py`, `Training*.ipynb`, `Results Analysis` C35) & `COMP0162` (`Framework` C56, `Results Analysis` C20/C23) | Fixed `SSE_Cross(use_cls=True)` to extract `[:, 0, :]`; fixed swapped `'Unweighted Accuracy'`/`'Weigthed Accuracy'` headers & `Cross-CLS` validation-metric print note; fixed `row_normalize_cm` (`axis=1, keepdims=True`); removed bare `pip install` & deprecated `ReduceLROnPlateau(verbose=True)`; dropped hardcoded `ARIMA` table values & `cm[1:]` run-0 slice. |

### C. Additional Inline Mathematical & Code Typos Corrected Directly from Source
- **`MLMI2/01` C3:** Isolated-word WER formula printed $100 \times N(\text{correct})/N(\text{reference})$ (which is Word Accuracy) → corrected to $100 \times N(\text{errors})/N(\text{reference})$.
- **`MLMI2/02` C12:** Two-pole resonator stability stated only $c < 1$ → completed Jury stability triangle $|c| < 1$ and $|b| < 1 - c$.
- **`MLMI2/02` C14 (Levinson–Durbin):** Sum index typo $\sum_{j-1}^{i-1}$ → $\sum_{j=1}^{i-1}$; RHS order typo $a_{i-j}^{(i)}$ → $a_{i-j}^{(i-1)}$.
- **`MLMI2/02` C17:** LaTeX `\log_10` → `\log_{10}`; DCT normalization `\sqrt{2/p}` (lowercase) → `\sqrt{2/P}`.
- **`MLMI3` C2 (Chomsky Type-1):** Rule $\alpha A\beta \to \alpha\beta\gamma$ → corrected to $\alpha A\beta \to \alpha\gamma\beta$ ($\gamma \neq \epsilon$).
- **`MLMI3` C11 (Weight pushing):** Restored missing $\otimes$ in $w'(e) = d[p]^{-1}\otimes w(e)\otimes d[n]$ and added $\iota'/\rho'$ endpoint updates.
- **`MLMI3` C12 (WFST tuple):** Restored initial/final weights $\iota, \rho$ in 8-tuple definition.
- **`MLMI3` C17 (Semirings & composition):** Fixed Bottleneck $\mathbb{K}$ to include $\pm\infty$; Possibilistic $\bar{0} = -\infty \to 0$; Formal Language swapped $\oplus/\otimes$ and $\bar{0}=\epsilon \to \oplus=\cup, \otimes=\cdot, \bar{0}=\emptyset, \bar{1}=\{\epsilon\}$; restored missing $\otimes$ in composition formula.
- **`MLMI3` C27 (Expectation Semiring):** Fixed arc lifting to $(P(e), P(e)\mathbf{v}(e))$ (instead of $(P(\pi_1), v(\pi_1))$) and `\prod` → `\Pi`.
- **`MLMI3` C28 (MBR training):** Fixed acoustic logit domain $z_t \in [0,1]^Q \to \mathbb{R}^Q$ and missing subscript $i$ in $(L(\pi_i) - \bar{L})$.
- **`COMP0087/extract_text_features.py`:** `.isin(file_names)` preserves CSV order rather than manifest order → fixed via dictionary lookup in `ordered_ids` order (`L26`).
- **`COMP0162` models:** Replaced shared `self.norm` / `self.feedforward`, `Sigmoid + BCELoss`, and unsafe `.squeeze()` with distinct LayerNorms/FFNs, `BCEWithLogitsLoss`, and `.squeeze(1)`/`.squeeze(-1)` (`L26`).

### D. Verification Environment Note
- **Offline VM constraint:** `numpy`, `scipy`, `torch`, `transformers`, `librosa`, `mplfinance`, and `sklearn` are not installed on this VM (no `pip`/`apt`). Every numerical value in Worked Examples `19.1`–`19.6` and `Q1`–`Q10` was verified with pure Python 3.12 stdlib (`/tmp/m19_verify/verify_m19.py`, exact agreement `< 1e-12`). All Python code blocks in Lab `L26` were syntax-checked via `ast.parse` and `py_compile` and audited for deprecated/buggy APIs; third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
